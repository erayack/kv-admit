use crate::model::ModelConfig;
use crate::policy::PolicyKind;
use crate::sim::{run_simulation, SimOptions, SummaryMetric};
use crate::trace::{self, TraceConfig, TraceRequest};
use pyo3::conversion::FromPyObjectBound;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence, PyString};
use std::path::PathBuf;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

const SIM_OPTION_KEYS: &[&str] = &[
    "budget_bytes",
    "alpha",
    "prior_decode_len",
    "prior_decode_stddev",
    "quantile_mean_floor",
    "quantile_stddev_floor",
    "quantile_k",
    "max_ticks",
];

const SWEEP_GRID_KEYS: &[&str] = &[
    "model",
    "k",
    "budget_bytes",
    "alpha",
    "prior_decode_len",
    "prior_decode_stddev",
    "quantile_mean_floor",
    "quantile_stddev_floor",
    "quantile_k",
    "max_ticks",
];

fn parse_policy(raw: &str) -> PyResult<PolicyKind> {
    match raw {
        "naive" => Ok(PolicyKind::Naive),
        "ewma" => Ok(PolicyKind::Ewma),
        "ewma-quantile" => Ok(PolicyKind::EwmaQuantile),
        "prompt-bucket-quantile" => Ok(PolicyKind::PromptBucketQuantile),
        "ewma-preempt" => Ok(PolicyKind::EwmaPreempt),
        other => Err(PyValueError::new_err(format!(
            "unknown policy '{other}'; expected one of: naive, ewma, ewma-quantile, prompt-bucket-quantile, ewma-preempt"
        ))),
    }
}

fn policy_to_str(policy: PolicyKind) -> &'static str {
    match policy {
        PolicyKind::Naive => "naive",
        PolicyKind::Ewma => "ewma",
        PolicyKind::EwmaQuantile => "ewma-quantile",
        PolicyKind::PromptBucketQuantile => "prompt-bucket-quantile",
        PolicyKind::EwmaPreempt => "ewma-preempt",
    }
}

fn get_required_u64(dict: &Bound<'_, PyDict>, row: usize, key: &str) -> PyResult<u64> {
    let value = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("trace row {row} missing key '{key}'")))?;
    value.extract::<u64>().map_err(value_error)
}

fn trace_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Vec<TraceRequest>> {
    // TODO: add a future fast path accepting four NumPy uint64 arrays zero-copy for large traces.
    let seq = obj.downcast::<PySequence>().map_err(value_error)?;
    let mut out = Vec::with_capacity(seq.len()? as usize);
    for i in 0..seq.len()? {
        let item = seq.get_item(i)?;
        let dict = item.downcast::<PyDict>().map_err(|_| {
            PyValueError::new_err(format!("trace row {i} must be a dict with trace fields"))
        })?;
        let req = TraceRequest {
            arrival_tick: get_required_u64(dict, i as usize, "arrival_tick")?,
            prompt_len: get_required_u64(dict, i as usize, "prompt_len")?,
            true_decode_len: get_required_u64(dict, i as usize, "true_decode_len")?,
            max_tokens: get_required_u64(dict, i as usize, "max_tokens")?,
        };
        if req.prompt_len == 0 {
            return Err(PyValueError::new_err(format!(
                "trace row {i}: prompt_len must be > 0"
            )));
        }
        if req.max_tokens == 0 {
            return Err(PyValueError::new_err(format!(
                "trace row {i}: max_tokens must be > 0"
            )));
        }
        out.push(req);
    }
    Ok(out)
}

fn request_to_dict<'py>(py: Python<'py>, req: &TraceRequest) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("arrival_tick", req.arrival_tick)?;
    dict.set_item("prompt_len", req.prompt_len)?;
    dict.set_item("true_decode_len", req.true_decode_len)?;
    dict.set_item("max_tokens", req.max_tokens)?;
    Ok(dict)
}

fn trace_to_py(py: Python<'_>, trace: &[TraceRequest]) -> PyResult<PyObject> {
    let list = PyList::empty_bound(py);
    for req in trace {
        list.append(request_to_dict(py, req)?)?;
    }
    Ok(list.into_py(py))
}

fn model_from_py(obj: &Bound<'_, PyAny>) -> PyResult<ModelConfig> {
    let dict = obj.downcast::<PyDict>().map_err(|_| {
        PyValueError::new_err("model must be a dict with layers, kv_heads, head_dim, dtype_bytes")
    })?;
    let required = |key: &str| -> PyResult<u64> {
        dict.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("model missing key '{key}'")))?
            .extract::<u64>()
            .map_err(value_error)
    };
    ModelConfig::try_new(
        required("layers")?,
        required("kv_heads")?,
        required("head_dim")?,
        required("dtype_bytes")?,
    )
    .map_err(value_error)
}

fn kw_extract<T>(kwargs: Option<&Bound<'_, PyDict>>, key: &str, default: T) -> PyResult<T>
where
    T: for<'py> FromPyObjectBound<'py, 'py>,
{
    match kwargs
        .and_then(|kw| kw.get_item(key).transpose())
        .transpose()?
    {
        Some(value) => value.extract::<T>().map_err(value_error),
        None => Ok(default),
    }
}

fn kw_extract_option_f64(kwargs: Option<&Bound<'_, PyDict>>, key: &str) -> PyResult<Option<f64>> {
    match kwargs
        .and_then(|kw| kw.get_item(key).transpose())
        .transpose()?
    {
        Some(value) if value.is_none() => Ok(None),
        Some(value) => value.extract::<f64>().map(Some).map_err(value_error),
        None => Ok(None),
    }
}

fn reject_unknown_kwargs(kwargs: Option<&Bound<'_, PyDict>>, allowed: &[&str]) -> PyResult<()> {
    let Some(kwargs) = kwargs else {
        return Ok(());
    };
    for key in kwargs.keys() {
        let key = key.extract::<String>().map_err(value_error)?;
        if !allowed.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!("unknown option '{key}'")));
        }
    }
    Ok(())
}

fn sim_options_from_kwargs(
    model: ModelConfig,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<SimOptions> {
    reject_unknown_kwargs(kwargs, SIM_OPTION_KEYS)?;
    let opts = SimOptions {
        model,
        budget_bytes: kw_extract(kwargs, "budget_bytes", 1_073_741_824_u64)?,
        alpha: kw_extract(kwargs, "alpha", 0.3_f64)?,
        prior_decode_len: kw_extract(kwargs, "prior_decode_len", 128.0_f64)?,
        prior_decode_stddev: kw_extract(kwargs, "prior_decode_stddev", 64.0_f64)?,
        quantile_mean_floor: kw_extract_option_f64(kwargs, "quantile_mean_floor")?,
        quantile_stddev_floor: kw_extract_option_f64(kwargs, "quantile_stddev_floor")?,
        quantile_k: kw_extract(kwargs, "quantile_k", 1.0_f64)?,
        max_ticks: kw_extract(kwargs, "max_ticks", 100_000_u64)?,
    };
    opts.validate().map_err(value_error)?;
    Ok(opts)
}

fn summary_to_dict<'py>(py: Python<'py>, summary: &SummaryMetric) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("policy", policy_to_str(summary.policy))?;
    dict.set_item("admitted_requests", summary.admitted_requests)?;
    dict.set_item("completed_requests", summary.completed_requests)?;
    dict.set_item("rejected_requests", summary.rejected_requests)?;
    dict.set_item("preemptions", summary.preemptions)?;
    dict.set_item("generated_tokens", summary.generated_tokens)?;
    dict.set_item("wasted_tokens", summary.wasted_tokens)?;
    dict.set_item("completed_tokens", summary.completed_tokens)?;
    dict.set_item("net_completed_tokens", summary.net_completed_tokens)?;
    dict.set_item("peak_bytes", summary.peak_bytes)?;
    dict.set_item("budget_violations", summary.budget_violations)?;
    dict.set_item("budget_respected", summary.budget_respected)?;
    dict.set_item("goodput_tokens_per_tick", summary.goodput_tokens_per_tick)?;
    dict.set_item("makespan_ticks", summary.makespan_ticks)?;
    dict.set_item("completion_rate", summary.completion_rate)?;
    Ok(dict)
}

fn normalize_sweep_traces(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u64, Vec<TraceRequest>)>> {
    let seq = obj.downcast::<PySequence>().map_err(value_error)?;
    let mut out = Vec::with_capacity(seq.len()? as usize);
    for i in 0..seq.len()? {
        let item = seq.get_item(i)?;
        if let Ok(dict) = item.downcast::<PyDict>() {
            if let Some(trace_obj) = dict.get_item("trace")? {
                let seed = dict
                    .get_item("seed")?
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("sweep trace row {i} missing key 'seed'"))
                    })?
                    .extract::<u64>()
                    .map_err(value_error)?;
                out.push((seed, trace_from_py(&trace_obj)?));
                continue;
            }
        }
        out.push((i as u64, trace_from_py(&item)?));
    }
    Ok(out)
}

fn parse_policies(obj: &Bound<'_, PyAny>) -> PyResult<Vec<PolicyKind>> {
    let seq = obj.downcast::<PySequence>().map_err(value_error)?;
    let mut out = Vec::with_capacity(seq.len()? as usize);
    for i in 0..seq.len()? {
        let item = seq.get_item(i)?;
        let raw = item
            .extract::<String>()
            .map_err(|_| PyValueError::new_err(format!("policy row {i} must be a string")))?;
        out.push(parse_policy(&raw)?);
    }
    Ok(out)
}

fn k_values_from_grid(kwargs: &Bound<'_, PyDict>) -> PyResult<Vec<f64>> {
    let has_k = kwargs.contains("k")?;
    let has_quantile_k = kwargs.contains("quantile_k")?;
    if has_k && has_quantile_k {
        return Err(PyValueError::new_err(
            "use either 'k' or 'quantile_k', not both",
        ));
    }
    let Some(value) = kwargs.get_item(if has_k { "k" } else { "quantile_k" })? else {
        return Ok(vec![1.0]);
    };
    if let Ok(v) = value.extract::<f64>() {
        return Ok(vec![v]);
    }
    if value.downcast::<PyString>().is_ok() {
        return Err(PyValueError::new_err(
            "k must be a float or a sequence of floats",
        ));
    }
    let seq = value
        .downcast::<PySequence>()
        .map_err(|_| PyValueError::new_err("k must be a float or a sequence of floats"))?;
    let mut out = Vec::with_capacity(seq.len()? as usize);
    for i in 0..seq.len()? {
        out.push(seq.get_item(i)?.extract::<f64>().map_err(value_error)?);
    }
    Ok(out)
}

fn sweep_options_kwargs<'py>(
    py: Python<'py>,
    kwargs: &Bound<'py, PyDict>,
    k: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let filtered = PyDict::new_bound(py);
    for (key, value) in kwargs.iter() {
        let key_str = key.extract::<String>().map_err(value_error)?;
        if key_str != "model" && key_str != "k" && key_str != "quantile_k" {
            filtered.set_item(key, value)?;
        }
    }
    filtered.set_item("quantile_k", k)?;
    Ok(filtered)
}

#[pyfunction(signature = (trace, policy, model, **kwargs))]
fn run(
    py: Python<'_>,
    trace: &Bound<'_, PyAny>,
    policy: &str,
    model: &Bound<'_, PyAny>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyObject> {
    let trace = trace_from_py(trace)?;
    let policy = parse_policy(policy)?;
    let model = model_from_py(model)?;
    let opts = sim_options_from_kwargs(model, kwargs)?;
    let artifact = py
        .allow_threads(|| run_simulation(&trace, policy, &opts))
        .map_err(value_error)?;
    Ok(summary_to_dict(py, &artifact.summary)?.into_py(py))
}

#[pyfunction]
fn synthetic_trace(py: Python<'_>, seed: u64, count: usize) -> PyResult<PyObject> {
    let trace = trace::synthetic_trace(TraceConfig { seed, count });
    trace_to_py(py, &trace)
}

#[pyfunction]
fn read_csv(py: Python<'_>, path: PathBuf) -> PyResult<PyObject> {
    let trace = trace::read_csv(path).map_err(value_error)?;
    trace_to_py(py, &trace)
}

#[pyfunction]
fn write_csv(path: PathBuf, trace: &Bound<'_, PyAny>) -> PyResult<()> {
    let trace = trace_from_py(trace)?;
    trace::write_csv(path, &trace).map_err(value_error)
}

#[pyfunction(signature = (traces, policies, **grid))]
fn sweep(
    py: Python<'_>,
    traces: &Bound<'_, PyAny>,
    policies: &Bound<'_, PyAny>,
    grid: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyObject> {
    let grid = grid.ok_or_else(|| PyValueError::new_err("sweep requires model in grid"))?;
    let model_obj = grid
        .get_item("model")?
        .ok_or_else(|| PyValueError::new_err("sweep requires model in grid"))?;
    let model = model_from_py(&model_obj)?;
    let traces = normalize_sweep_traces(traces)?;
    let policies = parse_policies(policies)?;
    let k_values = k_values_from_grid(grid)?;

    reject_unknown_kwargs(Some(grid), SWEEP_GRID_KEYS)?;

    let option_sets = k_values
        .into_iter()
        .map(|k| {
            let option_kwargs = sweep_options_kwargs(py, grid, k)?;
            let opts = sim_options_from_kwargs(model, Some(&option_kwargs))?;
            Ok((k, opts))
        })
        .collect::<PyResult<Vec<_>>>()?;

    let rows = PyList::empty_bound(py);
    for (seed, trace) in traces {
        for policy in &policies {
            for (k, opts) in &option_sets {
                let artifact = py
                    .allow_threads(|| run_simulation(&trace, *policy, opts))
                    .map_err(value_error)?;
                let row = summary_to_dict(py, &artifact.summary)?;
                row.set_item("seed", seed)?;
                row.set_item("k", *k)?;
                rows.append(row)?;
            }
        }
    }
    Ok(rows.into_py(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_strings_roundtrip_through_python_parser() {
        let policies = [
            PolicyKind::Naive,
            PolicyKind::Ewma,
            PolicyKind::EwmaQuantile,
            PolicyKind::PromptBucketQuantile,
            PolicyKind::EwmaPreempt,
        ];

        for policy in policies {
            let raw = policy_to_str(policy);
            let parsed = parse_policy(raw).expect("policy string should parse");
            assert_eq!(parsed, policy);
        }
    }
}

#[pymodule]
fn kv_admit(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(synthetic_trace, m)?)?;
    m.add_function(wrap_pyfunction!(read_csv, m)?)?;
    m.add_function(wrap_pyfunction!(write_csv, m)?)?;
    m.add_function(wrap_pyfunction!(sweep, m)?)?;
    Ok(())
}

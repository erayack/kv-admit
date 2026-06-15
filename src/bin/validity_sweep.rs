use anyhow::{Context, Result};
use kv_admit::model::ModelConfig;
use kv_admit::policy::PolicyKind;
use kv_admit::sim::{run_simulation, SimOptions};
use kv_admit::trace::TraceRequest;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, LogNormal};
use serde::Serialize;
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::Write;

const SEEDS: std::ops::Range<u64> = 0..50;
const COUNT: usize = 200;
const BUDGET_BYTES: u64 = 1_073_741_824;
const MAX_TICKS: u64 = 100_000;
const K_VALUES: [f64; 9] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];

fn prior_stddev() -> Result<f64> {
    parse_env_f64("PRIOR_DECODE_STDDEV", 64.0)
}

#[cfg(test)]
fn csv_header_for_tests() -> Result<String> {
    let mut w = csv::Writer::from_writer(Vec::new());
    let row = Row {
        shape: DecodeShape::DemoLogNormal,
        seed: 0,
        k: 0.0,
        quantile_goodput: 0.0,
        naive_goodput: 0.0,
        goodput_ratio: 0.0,
        violations: 0,
        peak_bytes: 0,
        completed_requests: 0,
        prior_decode_len: 1536.0,
        prior_decode_stddev: 56.0,
        quantile_mean_floor: Some(1536.0),
        quantile_stddev_floor: Some(56.0),
        alpha: 0.3,
        budget_bytes: BUDGET_BYTES,
        request_count: COUNT,
    };
    w.serialize(row)?;
    let bytes = w.into_inner().context("finish csv writer")?;
    let text = String::from_utf8(bytes).context("csv is utf8")?;
    Ok(text.lines().next().unwrap_or_default().to_string())
}

fn parse_env_f64(name: &str, default: f64) -> Result<f64> {
    match env::var(name) {
        Ok(raw) => raw
            .parse()
            .with_context(|| format!("parse {name}={raw:?} as f64")),
        Err(env::VarError::NotPresent) => Ok(default),
        Err(err) => Err(err).with_context(|| format!("read {name}")),
    }
}

fn prior_len() -> Result<f64> {
    parse_env_f64("PRIOR_DECODE_LEN", 128.0)
}

fn quantile_mean_floor() -> Result<Option<f64>> {
    Ok(Some(parse_env_f64("QUANTILE_MEAN_FLOOR", prior_len()?)?))
}

fn quantile_stddev_floor() -> Result<Option<f64>> {
    Ok(Some(parse_env_f64(
        "QUANTILE_STDDEV_FLOOR",
        prior_stddev()?,
    )?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
enum DecodeShape {
    DemoLogNormal,
    HeavyLogNormal,
    SpikyLongTail,
}

#[derive(Debug, Serialize)]
struct Row {
    shape: DecodeShape,
    seed: u64,
    k: f64,
    quantile_goodput: f64,
    naive_goodput: f64,
    goodput_ratio: f64,
    violations: u64,
    peak_bytes: u64,
    completed_requests: u64,
    prior_decode_len: f64,
    prior_decode_stddev: f64,
    quantile_mean_floor: Option<f64>,
    quantile_stddev_floor: Option<f64>,
    alpha: f64,
    budget_bytes: u64,
    request_count: usize,
}

fn trace(seed: u64, shape: DecodeShape) -> Vec<TraceRequest> {
    let mut rng = StdRng::seed_from_u64(seed ^ ((shape as u64) << 32));
    let prompt_dist = LogNormal::new(6.0, 0.8).unwrap();
    let (decode_mu, decode_sigma) = match shape {
        DecodeShape::DemoLogNormal => (4.0, 0.9),
        DecodeShape::HeavyLogNormal => (4.0, 1.45),
        DecodeShape::SpikyLongTail => (3.6, 0.75),
    };
    let decode_dist = LogNormal::new(decode_mu, decode_sigma).unwrap();
    let mut arrival = 0;
    (0..COUNT)
        .map(|_| {
            arrival += rng.gen_range(0..=2);
            let prompt_sample: f64 = prompt_dist.sample(&mut rng);
            let decode_sample: f64 = decode_dist.sample(&mut rng);
            let prompt_len = prompt_sample.round().clamp(16.0, 8192.0) as u64;
            let mut decode = decode_sample.round().clamp(1.0, 2048.0) as u64;
            if shape == DecodeShape::SpikyLongTail && rng.gen_bool(0.04) {
                decode = rng.gen_range(768..=2048);
            }
            let slack = rng.gen_range(32..=256);
            TraceRequest {
                arrival_tick: arrival,
                prompt_len,
                true_decode_len: decode,
                max_tokens: (decode + slack).min(4096),
            }
        })
        .collect()
}

fn main() -> Result<()> {
    fs::create_dir_all(".auto/results")?;
    let model = ModelConfig::try_new(32, 8, 128, 2)?;
    let mut rows = Vec::new();
    let shapes = [
        DecodeShape::DemoLogNormal,
        DecodeShape::HeavyLogNormal,
        DecodeShape::SpikyLongTail,
    ];

    for shape in shapes {
        for seed in SEEDS {
            let tr = trace(seed, shape);
            let base_opts = SimOptions {
                model,
                budget_bytes: BUDGET_BYTES,
                alpha: 0.3,
                prior_decode_len: prior_len()?,
                prior_decode_stddev: prior_stddev()?,
                quantile_mean_floor: quantile_mean_floor()?,
                quantile_stddev_floor: quantile_stddev_floor()?,
                quantile_k: 0.0,
                max_ticks: MAX_TICKS,
            };
            let naive = run_simulation(&tr, PolicyKind::Naive, &base_opts)?;
            let naive_goodput = naive.summary.goodput_tokens_per_tick;
            for k in K_VALUES {
                let opts = SimOptions {
                    quantile_k: k,
                    ..base_opts.clone()
                };
                let q = run_simulation(&tr, PolicyKind::EwmaQuantile, &opts)?;
                rows.push(Row {
                    shape,
                    seed,
                    k,
                    quantile_goodput: q.summary.goodput_tokens_per_tick,
                    naive_goodput,
                    goodput_ratio: q.summary.goodput_tokens_per_tick
                        / naive_goodput.max(f64::EPSILON),
                    violations: q.summary.budget_violations,
                    peak_bytes: q.summary.peak_bytes,
                    completed_requests: q.summary.completed_requests,
                    prior_decode_len: base_opts.prior_decode_len,
                    prior_decode_stddev: base_opts.prior_decode_stddev,
                    quantile_mean_floor: base_opts.quantile_mean_floor,
                    quantile_stddev_floor: base_opts.quantile_stddev_floor,
                    alpha: base_opts.alpha,
                    budget_bytes: base_opts.budget_bytes,
                    request_count: COUNT,
                });
            }
        }
    }

    write_csv(&rows)?;
    write_svg(&rows)?;
    emit_metrics(&rows);
    Ok(())
}

fn write_csv(rows: &[Row]) -> Result<()> {
    let mut w = csv::Writer::from_path(".auto/results/validity_sweep.csv")?;
    for row in rows {
        w.serialize(row)?;
    }
    w.flush()?;
    Ok(())
}

fn emit_metrics(rows: &[Row]) {
    let mut by_k: BTreeMap<i32, Vec<&Row>> = BTreeMap::new();
    for row in rows {
        by_k.entry((row.k * 10.0).round() as i32)
            .or_default()
            .push(row);
    }
    let mut minimal = 9.0;
    let mut safe_count = 0;
    for (ki, rs) in &by_k {
        let violations: u64 = rs.iter().map(|r| r.violations).sum();
        let mean_goodput: f64 =
            rs.iter().map(|r| r.quantile_goodput).sum::<f64>() / rs.len() as f64;
        let mean_ratio: f64 = rs.iter().map(|r| r.goodput_ratio).sum::<f64>() / rs.len() as f64;
        println!(
            "k={:.1} seeds={} total_violations={} mean_goodput={:.6} mean_ratio={:.6}",
            *ki as f64 / 10.0,
            rs.len(),
            violations,
            mean_goodput,
            mean_ratio
        );
        if violations == 0 {
            safe_count += 1;
            if minimal == 9.0 {
                minimal = *ki as f64 / 10.0;
            }
        }
    }
    let all_violations: u64 = rows.iter().map(|r| r.violations).sum();
    let mean_goodput: f64 =
        rows.iter().map(|r| r.quantile_goodput).sum::<f64>() / rows.len() as f64;
    println!(
        "prior_decode_len={}",
        prior_len().expect("validated prior len")
    );
    println!(
        "prior_decode_stddev={}",
        prior_stddev().expect("validated prior stddev")
    );
    println!("METRIC minimal_zero_violation_k={minimal}");
    println!("METRIC total_violations={all_violations}");
    println!("METRIC mean_goodput={mean_goodput}");
    println!("METRIC safe_k_count={safe_count}");
}

fn write_svg(rows: &[Row]) -> Result<()> {
    let mut points = Vec::new();
    for k in K_VALUES {
        let rs: Vec<_> = rows.iter().filter(|r| (r.k - k).abs() < 1e-9).collect();
        let v: u64 = rs.iter().map(|r| r.violations).sum();
        let g = rs.iter().map(|r| r.quantile_goodput).sum::<f64>() / rs.len() as f64;
        points.push((k, v as f64, g));
    }
    let max_v = points.iter().map(|p| p.1).fold(1.0, f64::max);
    let max_g = points.iter().map(|p| p.2).fold(1.0, f64::max);
    let mut f = File::create(".auto/results/pareto.svg").context("create SVG")?;
    writeln!(f, "<svg xmlns='http://www.w3.org/2000/svg' width='800' height='480'><rect width='100%' height='100%' fill='white'/><text x='40' y='30'>Pareto: ewma-quantile k sweep (violations vs goodput)</text>")?;
    writeln!(f, "<line x1='60' y1='420' x2='740' y2='420' stroke='black'/><line x1='60' y1='420' x2='60' y2='60' stroke='black'/>")?;
    for (k, v, g) in points {
        let x = 60.0 + (v / max_v) * 660.0;
        let y = 420.0 - (g / max_g) * 340.0;
        writeln!(f, "<circle cx='{x:.1}' cy='{y:.1}' r='5' fill='steelblue'/><text x='{:.1}' y='{:.1}' font-size='12'>k={k:.1}, v={v:.0}</text>", x + 7.0, y - 7.0)?;
    }
    writeln!(f, "<text x='320' y='465'>total budget violations (lower is left)</text><text x='5' y='250' transform='rotate(-90 15 250)'>mean goodput (higher is up)</text></svg>")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_rows_include_sweep_provenance_columns() {
        let header = csv_header_for_tests().unwrap();

        for column in [
            "prior_decode_len",
            "prior_decode_stddev",
            "quantile_mean_floor",
            "quantile_stddev_floor",
            "alpha",
            "budget_bytes",
            "request_count",
        ] {
            assert!(
                header.split(',').any(|actual| actual == column),
                "missing {column} in {header}"
            );
        }
    }

    #[test]
    fn invalid_prior_env_value_fails_fast() {
        std::env::set_var("PRIOR_DECODE_LEN", "not-a-number");
        let parsed = prior_len();
        std::env::remove_var("PRIOR_DECODE_LEN");

        assert!(parsed.is_err());
    }
}

use anyhow::Result;
use clap::{Parser, ValueEnum};
use kv_admit::model::ModelConfig;
use kv_admit::output::write_outputs;
use kv_admit::plot::write_plot;
use kv_admit::policy::PolicyKind;
use kv_admit::sim::{run_simulation, SimOptions};
use kv_admit::trace::{read_csv, synthetic_trace, TraceConfig};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PlotFormat {
    Png,
}

#[derive(Debug, Parser)]
#[command(
    author,
    version,
    about = "KV-cache admission/budget simulator for LLM serving"
)]
struct Args {
    #[arg(long)]
    trace: Option<PathBuf>,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    #[arg(long, default_value_t = 100)]
    count: usize,
    #[arg(long, default_value_t = 32)]
    layers: u64,
    #[arg(long, default_value_t = 8)]
    kv_heads: u64,
    #[arg(long, default_value_t = 128)]
    head_dim: u64,
    #[arg(long, default_value_t = 2)]
    dtype_bytes: u64,
    #[arg(long, default_value_t = 1_073_741_824)]
    budget_bytes: u64,
    #[arg(long, value_enum)]
    policy: Option<PolicyKind>,
    #[arg(long, default_value_t = 0.3)]
    alpha: f64,
    #[arg(long, default_value_t = 128.0)]
    prior_decode_len: f64,
    #[arg(long, default_value_t = 64.0)]
    prior_decode_stddev: f64,
    /// Optional lower bound for ewma-quantile's adaptive mean. Defaults to no floor.
    #[arg(long)]
    quantile_mean_floor: Option<f64>,
    /// Optional lower bound for ewma-quantile's adaptive stddev. Defaults to no floor.
    #[arg(long)]
    quantile_stddev_floor: Option<f64>,
    #[arg(long, default_value_t = 1.0)]
    quantile_k: f64,
    #[arg(long, default_value_t = 100_000)]
    max_ticks: u64,
    #[arg(long, default_value = "out")]
    out_dir: PathBuf,
    #[arg(long, default_value_t = true)]
    plot: bool,
    #[arg(long, value_enum, default_value_t = PlotFormat::Png)]
    plot_format: PlotFormat,
}

fn default_policies() -> Vec<PolicyKind> {
    vec![
        PolicyKind::Naive,
        PolicyKind::Ewma,
        PolicyKind::EwmaQuantile,
        PolicyKind::EwmaPreempt,
    ]
}

fn main() -> Result<()> {
    let args = Args::parse();
    let trace = if let Some(path) = &args.trace {
        read_csv(path)?
    } else {
        synthetic_trace(TraceConfig {
            seed: args.seed,
            count: args.count,
        })
    };
    let model = ModelConfig::try_new(args.layers, args.kv_heads, args.head_dim, args.dtype_bytes)?;
    let opts = SimOptions {
        model,
        budget_bytes: args.budget_bytes,
        alpha: args.alpha,
        prior_decode_len: args.prior_decode_len,
        prior_decode_stddev: args.prior_decode_stddev,
        quantile_mean_floor: args.quantile_mean_floor,
        quantile_stddev_floor: args.quantile_stddev_floor,
        quantile_k: args.quantile_k,
        max_ticks: args.max_ticks,
    };
    opts.validate()?;
    let policies: Vec<_> = args
        .policy
        .map(|p| vec![p])
        .unwrap_or_else(default_policies);
    let runs: Vec<_> = policies
        .into_iter()
        .map(|p| run_simulation(&trace, p, &opts))
        .collect::<Result<Vec<_>>>()?;
    write_outputs(&args.out_dir, &runs)?;
    if args.plot {
        let plot_name = match args.plot_format {
            PlotFormat::Png => "plot.png",
        };
        write_plot(args.out_dir.join(plot_name), args.budget_bytes, &runs)?;
    }
    println!("wrote results to {}", args.out_dir.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_run_includes_all_four_policy_rows() {
        assert_eq!(
            default_policies(),
            vec![
                PolicyKind::Naive,
                PolicyKind::Ewma,
                PolicyKind::EwmaQuantile,
                PolicyKind::EwmaPreempt,
            ]
        );
    }
}

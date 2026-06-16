use anyhow::{Context, Result};
use kv_admit::{
    model::ModelConfig,
    policy::PolicyKind,
    sim::{run_simulation, SimOptions},
    trace::TraceRequest,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::{Distribution, LogNormal};
use serde::Serialize;
use std::{collections::BTreeMap, fs};
const SEEDS: std::ops::Range<u64> = 0..50;
const COUNT: usize = 200;
const BUDGET_BYTES: u64 = 1_073_741_824;
const MAX_TICKS: u64 = 100_000;
const K_VALUES: [f64; 8] = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 32.0];
const CAPS: [u64; 4] = [512, 1024, 2048, 4096];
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
    bucket_goodput: f64,
    naive_goodput: f64,
    goodput_ratio: f64,
    violations: u64,
    peak_bytes: u64,
    completed_requests: u64,
}
fn trace(seed: u64, shape: DecodeShape) -> Vec<TraceRequest> {
    let mut rng = StdRng::seed_from_u64(seed ^ ((shape as u64) << 32));
    let prompt_dist = LogNormal::new(6.0, 0.8).unwrap();
    let (mu, sigma) = match shape {
        DecodeShape::DemoLogNormal => (4.0, 0.9),
        DecodeShape::HeavyLogNormal => (4.0, 1.45),
        DecodeShape::SpikyLongTail => (3.6, 0.75),
    };
    let decode_dist = LogNormal::new(mu, sigma).unwrap();
    let mut arrival = 0;
    (0..COUNT)
        .map(|_| {
            arrival += rng.gen_range(0..=2);
            let prompt_len = (prompt_dist.sample(&mut rng) as f64)
                .round()
                .clamp(16.0, 8192.0) as u64;
            let prompt_scale = ((prompt_len as f64) / 768.0).powf(0.85).clamp(0.20, 3.0);
            let mut decode = ((decode_dist.sample(&mut rng) as f64) * prompt_scale)
                .round()
                .clamp(1.0, 4096.0) as u64;
            if shape == DecodeShape::SpikyLongTail && prompt_len > 512 && rng.gen_bool(0.04) {
                decode = rng.gen_range(768..=4096);
            }
            let max_tokens = CAPS[rng.gen_range(0..CAPS.len())];
            TraceRequest {
                arrival_tick: arrival,
                prompt_len,
                true_decode_len: decode.min(max_tokens),
                max_tokens,
            }
        })
        .collect()
}
fn main() -> Result<()> {
    fs::create_dir_all(".auto/results")?;
    let model = ModelConfig::try_new(32, 8, 128, 2)?;
    let shapes = [
        DecodeShape::DemoLogNormal,
        DecodeShape::HeavyLogNormal,
        DecodeShape::SpikyLongTail,
    ];
    let mut rows = Vec::new();
    for shape in shapes {
        for seed in SEEDS {
            let tr = trace(seed, shape);
            let base = SimOptions {
                model,
                budget_bytes: BUDGET_BYTES,
                alpha: 0.3,
                prior_decode_len: 256.0,
                prior_decode_stddev: 256.0,
                quantile_mean_floor: Some(64.0),
                quantile_stddev_floor: Some(128.0),
                quantile_k: 0.0,
                max_ticks: MAX_TICKS,
            };
            let naive = run_simulation(&tr, PolicyKind::Naive, &base)?;
            let naive_goodput = naive.summary.goodput_tokens_per_tick;
            for k in K_VALUES {
                let opts = SimOptions {
                    quantile_k: k,
                    ..base.clone()
                };
                let run = run_simulation(&tr, PolicyKind::PromptBucketQuantile, &opts)?;
                rows.push(Row {
                    shape,
                    seed,
                    k,
                    bucket_goodput: run.summary.goodput_tokens_per_tick,
                    naive_goodput,
                    goodput_ratio: run.summary.goodput_tokens_per_tick
                        / naive_goodput.max(f64::EPSILON),
                    violations: run.summary.budget_violations,
                    peak_bytes: run.summary.peak_bytes,
                    completed_requests: run.summary.completed_requests,
                });
            }
        }
    }
    write_csv(&rows)?;
    emit_metrics(&rows);
    Ok(())
}
fn write_csv(rows: &[Row]) -> Result<()> {
    let mut w = csv::Writer::from_path(".auto/results/prompt_cond_sweep.csv")?;
    for r in rows {
        w.serialize(r)?;
    }
    w.flush().context("flush csv")
}
fn emit_metrics(rows: &[Row]) {
    let mut by_k: BTreeMap<i32, Vec<&Row>> = BTreeMap::new();
    for r in rows {
        by_k.entry((r.k * 10.0).round() as i32).or_default().push(r);
    }
    let (mut best, mut best_worst, mut best_k) = (0.0, 0.0, -1.0);
    let mut safe = 0;
    let mut all_v = 0;
    for (ki, rs) in &by_k {
        let v: u64 = rs.iter().map(|r| r.violations).sum();
        all_v += v;
        let mean = rs.iter().map(|r| r.goodput_ratio).sum::<f64>() / rs.len() as f64;
        let mut worst = f64::INFINITY;
        for shape in [
            DecodeShape::DemoLogNormal,
            DecodeShape::HeavyLogNormal,
            DecodeShape::SpikyLongTail,
        ] {
            let s: Vec<_> = rs.iter().filter(|r| r.shape == shape).collect();
            let ratio = s.iter().map(|r| r.goodput_ratio).sum::<f64>() / s.len() as f64;
            worst = worst.min(ratio);
            println!(
                "distribution={shape:?} k={:.1} mean_ratio={ratio:.6}",
                *ki as f64 / 10.0
            );
        }
        println!("k={:.1} seeds={} total_violations={} mean_ratio={mean:.6} worst_distribution_ratio={worst:.6}",*ki as f64/10.0,rs.len(),v);
        if v == 0 {
            safe += 1;
            if mean > best {
                best = mean;
                best_worst = worst;
                best_k = *ki as f64 / 10.0;
            }
        }
    }
    println!("METRIC safe_mean_goodput_ratio={best}");
    println!("METRIC worst_distribution_ratio={best_worst}");
    println!(
        "METRIC total_violations={}",
        if best > 0.0 { 0 } else { all_v }
    );
    println!("METRIC safe_config_count={safe}");
    println!("METRIC best_k={best_k}");
}

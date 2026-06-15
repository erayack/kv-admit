use anyhow::{Context, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, LogNormal};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TraceRequest {
    pub arrival_tick: u64,
    pub prompt_len: u64,
    pub true_decode_len: u64,
    pub max_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct TraceConfig {
    pub seed: u64,
    pub count: usize,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            count: 100,
        }
    }
}

pub fn synthetic_trace(config: TraceConfig) -> Vec<TraceRequest> {
    let mut rng = StdRng::seed_from_u64(config.seed);
    let prompt_dist = LogNormal::new(6.0, 0.8).expect("valid prompt distribution");
    let decode_dist = LogNormal::new(4.0, 0.9).expect("valid decode distribution");
    let mut arrival = 0;
    (0..config.count)
        .map(|_| {
            arrival += rng.gen_range(0..=2);
            let prompt_sample: f64 = prompt_dist.sample(&mut rng);
            let decode_sample: f64 = decode_dist.sample(&mut rng);
            let prompt_len = prompt_sample.round().clamp(16.0, 8192.0) as u64;
            let true_decode_len = decode_sample.round().clamp(1.0, 2048.0) as u64;
            let slack = rng.gen_range(32..=256);
            TraceRequest {
                arrival_tick: arrival,
                prompt_len,
                true_decode_len,
                max_tokens: true_decode_len + slack,
            }
        })
        .collect()
}

pub fn read_csv(path: impl AsRef<Path>) -> Result<Vec<TraceRequest>> {
    let mut rdr = csv::Reader::from_path(path.as_ref())
        .with_context(|| format!("open trace CSV {}", path.as_ref().display()))?;
    let mut out = Vec::new();
    for row in rdr.deserialize() {
        let req: TraceRequest = row.context("parse trace row")?;
        anyhow::ensure!(req.prompt_len > 0, "prompt_len must be > 0");
        anyhow::ensure!(req.max_tokens > 0, "max_tokens must be > 0");
        out.push(req);
    }
    out.sort_by_key(|r| r.arrival_tick);
    Ok(out)
}

pub fn write_csv(path: impl AsRef<Path>, trace: &[TraceRequest]) -> Result<()> {
    let mut wtr = csv::Writer::from_path(path.as_ref())
        .with_context(|| format!("create trace CSV {}", path.as_ref().display()))?;
    for req in trace {
        wtr.serialize(req)?;
    }
    wtr.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_is_deterministic() {
        assert_eq!(
            synthetic_trace(TraceConfig { seed: 1, count: 3 }),
            synthetic_trace(TraceConfig { seed: 1, count: 3 })
        );
    }
}

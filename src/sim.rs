use crate::model::{ByteSize, ModelConfig};
use crate::policy::{PolicyKind, PolicyState};
use crate::trace::TraceRequest;
use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct SimOptions {
    pub model: ModelConfig,
    pub budget_bytes: ByteSize,
    pub alpha: f64,
    pub prior_decode_len: f64,
    pub prior_decode_stddev: f64,
    pub quantile_mean_floor: Option<f64>,
    pub quantile_stddev_floor: Option<f64>,
    pub quantile_k: f64,
    pub max_ticks: u64,
}

impl SimOptions {
    pub fn validate(&self) -> Result<()> {
        self.model.checked_bytes_per_token()?;
        if self.budget_bytes == 0 {
            bail!("budget_bytes must be > 0");
        }
        if !(0.0..=1.0).contains(&self.alpha) || !self.alpha.is_finite() {
            bail!("alpha must be finite and between 0 and 1");
        }
        if !self.prior_decode_len.is_finite() || self.prior_decode_len <= 0.0 {
            bail!("prior_decode_len must be finite and > 0");
        }
        if !self.prior_decode_stddev.is_finite() || self.prior_decode_stddev < 0.0 {
            bail!("prior_decode_stddev must be finite and >= 0");
        }
        if self
            .quantile_mean_floor
            .is_some_and(|v| !v.is_finite() || v < 1.0)
        {
            bail!("quantile_mean_floor must be finite and >= 1 when set");
        }
        if self
            .quantile_stddev_floor
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            bail!("quantile_stddev_floor must be finite and >= 0 when set");
        }
        if !self.quantile_k.is_finite() || self.quantile_k < 0.0 {
            bail!("quantile_k must be finite and >= 0");
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct WaitingRequest {
    pub id: u64,
    pub arrival_tick: u64,
    pub prompt_len: u64,
    pub true_decode_len: u64,
    pub max_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct RunningRequest {
    pub id: u64,
    pub prompt_len: u64,
    pub true_decode_len: u64,
    pub decoded: u64,
    pub reserved_tokens: u64,
    pub predicted_remaining_tokens: u64,
}

impl RunningRequest {
    fn live_tokens(&self) -> u64 {
        self.prompt_len + self.decoded
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TickMetric {
    pub policy: PolicyKind,
    pub tick: u64,
    pub live_bytes: ByteSize,
    pub running: usize,
    pub queued: usize,
    pub admitted_total: u64,
    pub rejected_total: u64,
    pub completed_total: u64,
    pub preempted_total: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SummaryMetric {
    pub policy: PolicyKind,
    pub admitted_requests: u64,
    pub completed_requests: u64,
    pub rejected_requests: u64,
    pub preemptions: u64,
    pub generated_tokens: u64,
    pub wasted_tokens: u64,
    pub completed_tokens: u64,
    pub net_completed_tokens: u64,
    pub peak_bytes: ByteSize,
    pub budget_violations: u64,
    pub budget_respected: bool,
    pub goodput_tokens_per_tick: f64,
    pub makespan_ticks: u64,
    pub completion_rate: f64,
}

#[derive(Debug, Clone)]
pub struct RunArtifact {
    pub policy: PolicyKind,
    pub ticks: Vec<TickMetric>,
    pub summary: SummaryMetric,
}

#[derive(Default)]
struct Counters {
    admitted: u64,
    rejected: u64,
    completed: u64,
    preempted: u64,
    generated: u64,
    completed_tokens: u64,
    wasted: u64,
    peak_bytes: ByteSize,
    budget_violations: u64,
}

pub fn run_simulation(
    trace: &[TraceRequest],
    kind: PolicyKind,
    options: &SimOptions,
) -> Result<RunArtifact> {
    options.validate()?;
    validate_trace_for_model(trace, options.model)?;
    let mut policy = PolicyState::new(
        kind,
        options.alpha,
        options.prior_decode_len,
        options.prior_decode_stddev,
        options.quantile_mean_floor,
        options.quantile_stddev_floor,
        options.quantile_k,
    );
    let mut arrivals_vec: Vec<_> = trace
        .iter()
        .enumerate()
        .map(|(i, r)| WaitingRequest {
            id: i as u64,
            arrival_tick: r.arrival_tick,
            prompt_len: r.prompt_len,
            true_decode_len: r.true_decode_len,
            max_tokens: r.max_tokens,
        })
        .collect();
    arrivals_vec.sort_by_key(|r| (r.arrival_tick, r.id));
    let bytes_per_token = options.model.bytes_per_token();
    let mut arrivals: VecDeque<_> = arrivals_vec.into();
    let mut waiting = VecDeque::new();
    let mut running: Vec<RunningRequest> = Vec::new();
    let mut live_total: ByteSize = 0;
    let mut reserved_total: ByteSize = 0;
    let mut metrics = Vec::new();
    let mut c = Counters::default();
    let mut tick = 0;

    while tick <= options.max_ticks
        && (!arrivals.is_empty() || !waiting.is_empty() || !running.is_empty())
    {
        while arrivals.front().is_some_and(|r| r.arrival_tick <= tick) {
            waiting.push_back(arrivals.pop_front().expect("front exists"));
        }

        let mut remaining_wait = VecDeque::new();
        while let Some(req) = waiting.pop_front() {
            let reserved_tokens = policy.reserved_tokens(&req);
            let reservation = bytes_per_token * reserved_tokens;
            if reservation > options.budget_bytes {
                c.rejected += 1;
                continue;
            }
            if reserved_total + reservation <= options.budget_bytes {
                reserved_total += reservation;
                live_total += bytes_per_token * req.prompt_len;
                running.push(RunningRequest {
                    id: req.id,
                    prompt_len: req.prompt_len,
                    true_decode_len: req.true_decode_len,
                    decoded: 0,
                    reserved_tokens,
                    predicted_remaining_tokens: reserved_tokens.saturating_sub(req.prompt_len),
                });
                c.admitted += 1;
            } else {
                remaining_wait.push_back(req);
            }
        }
        waiting = remaining_wait;

        for r in &mut running {
            if r.decoded < r.true_decode_len {
                r.decoded += 1;
                live_total += bytes_per_token;
                r.predicted_remaining_tokens =
                    r.reserved_tokens.saturating_sub(r.prompt_len + r.decoded);
                c.generated += 1;
            }
        }

        let mut i = 0;
        while i < running.len() {
            if running[i].decoded >= running[i].true_decode_len {
                let done = running.swap_remove(i);
                reserved_total -= bytes_per_token * done.reserved_tokens;
                live_total -= bytes_per_token * done.live_tokens();
                policy.observe_completion(done.prompt_len, done.true_decode_len);
                c.completed_tokens += done.true_decode_len;
                c.completed += 1;
            } else {
                i += 1;
            }
        }

        let exceeded_budget_this_tick = live_total > options.budget_bytes;
        while live_total > options.budget_bytes {
            if !policy.should_preempt() {
                break;
            }
            let Some(id) = policy.choose_preemption(&running) else {
                break;
            };
            if let Some(pos) = running.iter().position(|r| r.id == id) {
                let dropped = running.swap_remove(pos);
                reserved_total -= bytes_per_token * dropped.reserved_tokens;
                live_total -= bytes_per_token * dropped.live_tokens();
                c.wasted += dropped.decoded;
                c.preempted += 1;
            } else {
                break;
            }
        }

        let live = live_total;
        c.peak_bytes = c.peak_bytes.max(live);
        if exceeded_budget_this_tick {
            c.budget_violations += 1;
        }
        metrics.push(TickMetric {
            policy: kind,
            tick,
            live_bytes: live,
            running: running.len(),
            queued: waiting.len(),
            admitted_total: c.admitted,
            rejected_total: c.rejected,
            completed_total: c.completed,
            preempted_total: c.preempted,
        });
        tick += 1;
    }

    let ticks = tick.max(1);
    let net_completed_tokens = c.completed_tokens.saturating_sub(c.wasted);
    let budget_respected = c.budget_violations == 0 && c.peak_bytes <= options.budget_bytes;
    let completion_rate = if c.admitted == 0 {
        0.0
    } else {
        c.completed as f64 / c.admitted as f64
    };
    Ok(RunArtifact {
        policy: kind,
        ticks: metrics,
        summary: SummaryMetric {
            policy: kind,
            admitted_requests: c.admitted,
            completed_requests: c.completed,
            rejected_requests: c.rejected,
            preemptions: c.preempted,
            generated_tokens: c.generated,
            wasted_tokens: c.wasted,
            completed_tokens: c.completed_tokens,
            net_completed_tokens,
            peak_bytes: c.peak_bytes,
            budget_violations: c.budget_violations,
            budget_respected,
            goodput_tokens_per_tick: net_completed_tokens as f64 / ticks as f64,
            makespan_ticks: ticks,
            completion_rate,
        },
    })
}

fn validate_trace_for_model(trace: &[TraceRequest], model: ModelConfig) -> Result<()> {
    for req in trace {
        let worst_case_tokens = req
            .prompt_len
            .checked_add(req.max_tokens.max(req.true_decode_len))
            .ok_or_else(|| anyhow::anyhow!("request sequence length overflows u64"))?;
        model.checked_kv_bytes(worst_case_tokens)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model() -> ModelConfig {
        ModelConfig {
            layers: 1,
            kv_heads: 1,
            head_dim: 1,
            dtype_bytes: 1,
        }
    }

    #[test]
    fn simulation_rejects_trace_lengths_that_overflow_kv_bytes() {
        let trace = vec![TraceRequest {
            arrival_tick: 0,
            prompt_len: u64::MAX,
            true_decode_len: 1,
            max_tokens: 1,
        }];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };

        assert!(run_simulation(&trace, PolicyKind::Naive, &opts).is_err());
    }

    #[test]
    fn simulation_rejects_invalid_options_at_public_seam() {
        let trace = vec![TraceRequest {
            arrival_tick: 0,
            prompt_len: 1,
            true_decode_len: 1,
            max_tokens: 1,
        }];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 0,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };

        assert!(run_simulation(&trace, PolicyKind::Naive, &opts).is_err());
    }

    #[test]
    fn validates_quantile_parameters_at_sim_options_boundary() {
        let bad_stddev = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: -1.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };
        assert!(bad_stddev.validate().is_err());

        let bad_k = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: f64::NAN,
            max_ticks: 1,
        };
        assert!(bad_k.validate().is_err());
    }

    #[test]
    fn validates_quantile_floor_parameters_at_sim_options_boundary() {
        let bad_mean_floor = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: Some(0.0),
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };
        assert!(bad_mean_floor.validate().is_err());

        let bad_stddev_floor = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: Some(f64::INFINITY),
            quantile_k: 1.0,
            max_ticks: 1,
        };
        assert!(bad_stddev_floor.validate().is_err());
    }

    #[test]
    fn validates_ewma_parameters_at_sim_options_boundary() {
        let bad_alpha = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 1.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };
        assert!(bad_alpha.validate().is_err());

        let bad_prior = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: f64::NAN,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };
        assert!(bad_prior.validate().is_err());
    }

    #[test]
    fn ewma_quantile_reservation_is_more_conservative_than_ewma() {
        let trace = vec![
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 10,
                true_decode_len: 1,
                max_tokens: 100,
            },
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 10,
                true_decode_len: 1,
                max_tokens: 100,
            },
        ];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 260,
            alpha: 0.5,
            prior_decode_len: 50.0,
            prior_decode_stddev: 50.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 1,
        };

        let ewma = run_simulation(&trace, PolicyKind::Ewma, &opts).unwrap();
        let quantile = run_simulation(&trace, PolicyKind::EwmaQuantile, &opts).unwrap();

        assert_eq!(ewma.ticks[0].admitted_total, 2);
        assert_eq!(quantile.ticks[0].admitted_total, 1);
    }

    #[test]
    fn ewma_quantile_variance_observation_affects_later_admission() {
        let trace = vec![
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 1,
                true_decode_len: 1,
                max_tokens: 100,
            },
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 1,
                true_decode_len: 99,
                max_tokens: 100,
            },
            TraceRequest {
                arrival_tick: 100,
                prompt_len: 10,
                true_decode_len: 1,
                max_tokens: 100,
            },
            TraceRequest {
                arrival_tick: 100,
                prompt_len: 10,
                true_decode_len: 1,
                max_tokens: 100,
            },
        ];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 300,
            alpha: 0.5,
            prior_decode_len: 50.0,
            prior_decode_stddev: 0.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 100,
        };

        let ewma = run_simulation(&trace, PolicyKind::Ewma, &opts).unwrap();
        let quantile = run_simulation(&trace, PolicyKind::EwmaQuantile, &opts).unwrap();

        let ewma_tick = ewma.ticks.iter().find(|t| t.tick == 100).unwrap();
        let quantile_tick = quantile.ticks.iter().find(|t| t.tick == 100).unwrap();
        assert!(ewma_tick.admitted_total > quantile_tick.admitted_total);
    }

    #[test]
    fn naive_admission_uses_aggregate_reserved_footprint() {
        let trace = vec![
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 10,
                true_decode_len: 2,
                max_tokens: 40,
            },
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 10,
                true_decode_len: 2,
                max_tokens: 40,
            },
        ];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 120,
            alpha: 0.5,
            prior_decode_len: 10.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 10,
        };

        let run = run_simulation(&trace, PolicyKind::Naive, &opts).unwrap();

        assert_eq!(run.ticks[0].admitted_total, 1);
        assert_eq!(run.ticks[0].queued, 1);
    }

    #[test]
    fn preemption_waste_reduces_net_completed_goodput() {
        let trace = vec![
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 1,
                true_decode_len: 10,
                max_tokens: 10,
            },
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 1,
                true_decode_len: 10,
                max_tokens: 10,
            },
        ];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 8,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 0.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 20,
        };

        let run = run_simulation(&trace, PolicyKind::EwmaPreempt, &opts).unwrap();

        assert!(run.summary.wasted_tokens > 0);
        assert_eq!(
            run.summary.net_completed_tokens,
            run.summary
                .completed_tokens
                .saturating_sub(run.summary.wasted_tokens)
        );
        assert!(run.summary.makespan_ticks > 0);
        assert_eq!(
            run.summary.goodput_tokens_per_tick,
            run.summary.net_completed_tokens as f64 / run.summary.makespan_ticks as f64
        );
    }

    #[test]
    fn counts_at_most_one_budget_violation_per_tick() {
        let trace = vec![TraceRequest {
            arrival_tick: 0,
            prompt_len: 1,
            true_decode_len: 10,
            max_tokens: 10,
        }];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 6,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 2,
        };

        let run = run_simulation(&trace, PolicyKind::Ewma, &opts).unwrap();

        assert_eq!(run.summary.budget_violations, 1);
    }

    #[test]
    fn goodput_counts_only_completed_decode_tokens() {
        let trace = vec![TraceRequest {
            arrival_tick: 0,
            prompt_len: 1,
            true_decode_len: 10,
            max_tokens: 10,
        }];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 10.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 0,
        };

        let run = run_simulation(&trace, PolicyKind::Naive, &opts).unwrap();

        assert_eq!(run.summary.completed_requests, 0);
        assert_eq!(run.summary.completed_tokens, 0);
        assert_eq!(run.summary.net_completed_tokens, 0);
        assert_eq!(run.summary.goodput_tokens_per_tick, 0.0);
    }

    #[test]
    fn simulation_sorts_trace_by_arrival_tick() {
        let trace = vec![
            TraceRequest {
                arrival_tick: 10,
                prompt_len: 1,
                true_decode_len: 1,
                max_tokens: 1,
            },
            TraceRequest {
                arrival_tick: 0,
                prompt_len: 1,
                true_decode_len: 1,
                max_tokens: 1,
            },
        ];
        let opts = SimOptions {
            model: tiny_model(),
            budget_bytes: 1_000,
            alpha: 0.5,
            prior_decode_len: 1.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 0,
        };

        let run = run_simulation(&trace, PolicyKind::Naive, &opts).unwrap();

        assert_eq!(run.summary.admitted_requests, 1);
    }

    #[test]
    fn rejects_never_fit_request() {
        let trace = vec![TraceRequest {
            arrival_tick: 0,
            prompt_len: 100,
            true_decode_len: 10,
            max_tokens: 10,
        }];
        let opts = SimOptions {
            model: ModelConfig {
                layers: 1,
                kv_heads: 1,
                head_dim: 1,
                dtype_bytes: 1,
            },
            budget_bytes: 10,
            alpha: 0.5,
            prior_decode_len: 10.0,
            prior_decode_stddev: 64.0,
            quantile_mean_floor: None,
            quantile_stddev_floor: None,
            quantile_k: 1.0,
            max_ticks: 100,
        };
        let run = run_simulation(&trace, PolicyKind::Naive, &opts).unwrap();
        assert_eq!(run.summary.rejected_requests, 1);
    }
}

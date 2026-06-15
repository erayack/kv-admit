use crate::sim::{RunningRequest, WaitingRequest};
use clap::ValueEnum;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyKind {
    Naive,
    Ewma,
    EwmaQuantile,
    EwmaPreempt,
}

#[derive(Debug, Clone)]
pub struct PolicyState {
    kind: PolicyKind,
    alpha: f64,
    mean: f64,
    variance: f64,
    quantile_k: f64,
}

impl PolicyState {
    pub fn new(
        kind: PolicyKind,
        alpha: f64,
        prior_decode_len: f64,
        prior_decode_stddev: f64,
        quantile_k: f64,
    ) -> Self {
        Self {
            kind,
            alpha,
            mean: prior_decode_len.max(1.0),
            variance: prior_decode_stddev.powi(2).max(0.0),
            quantile_k,
        }
    }

    pub fn reserved_tokens(&self, req: &WaitingRequest) -> u64 {
        let decode = match self.kind {
            PolicyKind::Naive => req.max_tokens,
            PolicyKind::Ewma | PolicyKind::EwmaPreempt => self.predicted_decode_tokens(req),
            PolicyKind::EwmaQuantile => {
                let estimate = self.mean + self.quantile_k * self.variance.sqrt();
                estimate.ceil().max(1.0) as u64
            }
        };
        let decode = if self.kind == PolicyKind::Naive {
            decode.max(1)
        } else {
            decode.clamp(1, req.max_tokens.max(1))
        };
        req.prompt_len.saturating_add(decode)
    }

    fn predicted_decode_tokens(&self, req: &WaitingRequest) -> u64 {
        (self.mean.ceil().max(1.0) as u64).clamp(1, req.max_tokens.max(1))
    }

    pub fn observe_completion(&mut self, true_decode_len: u64) {
        if matches!(
            self.kind,
            PolicyKind::Ewma | PolicyKind::EwmaQuantile | PolicyKind::EwmaPreempt
        ) {
            let observed = true_decode_len as f64;
            let old_mean = self.mean;
            self.mean = self.alpha * observed + (1.0 - self.alpha) * old_mean;
            self.variance = ((1.0 - self.alpha)
                * (self.variance + self.alpha * (observed - old_mean).powi(2)))
            .max(0.0);
        }
    }

    pub fn should_preempt(&self) -> bool {
        self.kind == PolicyKind::EwmaPreempt
    }

    pub fn choose_preemption(&self, running: &[RunningRequest]) -> Option<u64> {
        running
            .iter()
            .max_by_key(|r| (r.predicted_remaining_tokens, std::cmp::Reverse(r.id)))
            .map(|r| r.id)
    }
}

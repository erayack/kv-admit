use crate::sim::{RunningRequest, WaitingRequest};
use clap::ValueEnum;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyKind {
    Naive,
    Ewma,
    EwmaQuantile,
    PromptBucketQuantile,
    EwmaPreempt,
}

// prompt_bucket maps floor(log2(prompt_len)) - 4 into this many buckets;
// the final bucket saturates all larger prompts.
const PROMPT_BUCKET_COUNT: usize = 8;

#[derive(Debug, Clone)]
pub struct PolicyState {
    kind: PolicyKind,
    alpha: f64,
    mean: f64,
    mean_floor: f64,
    variance: f64,
    variance_floor: f64,
    quantile_k: f64,
    buckets: Vec<BucketStats>,
}
#[derive(Debug, Clone)]
struct BucketStats {
    mean: f64,
    variance: f64,
}

impl PolicyState {
    pub fn new(
        kind: PolicyKind,
        alpha: f64,
        prior_decode_len: f64,
        prior_decode_stddev: f64,
        quantile_mean_floor: Option<f64>,
        quantile_stddev_floor: Option<f64>,
        quantile_k: f64,
    ) -> Self {
        Self {
            kind,
            alpha,
            mean: prior_decode_len.max(1.0),
            mean_floor: if kind == PolicyKind::EwmaQuantile {
                quantile_mean_floor.unwrap_or(1.0).max(1.0)
            } else {
                1.0
            },
            variance: prior_decode_stddev.powi(2).max(0.0),
            variance_floor: if kind == PolicyKind::EwmaQuantile {
                quantile_stddev_floor.unwrap_or(0.0).powi(2).max(0.0)
            } else {
                0.0
            },
            quantile_k,
            buckets: (0..PROMPT_BUCKET_COUNT)
                .map(|_| BucketStats {
                    mean: prior_decode_len.max(1.0),
                    variance: prior_decode_stddev.powi(2).max(0.0),
                })
                .collect(),
        }
    }

    fn prompt_bucket(&self, prompt_len: u64) -> usize {
        let log2 = u64::BITS as usize - prompt_len.max(1).leading_zeros() as usize - 1;
        log2.saturating_sub(4)
            .min(self.buckets.len().saturating_sub(1))
    }

    pub fn reserved_tokens(&self, req: &WaitingRequest) -> u64 {
        let decode = match self.kind {
            PolicyKind::Naive => req.max_tokens,
            PolicyKind::Ewma | PolicyKind::EwmaPreempt => self.predicted_decode_tokens(req),
            PolicyKind::EwmaQuantile => {
                let estimate = self.mean + self.quantile_k * self.variance.sqrt();
                estimate.ceil().max(1.0) as u64
            }
            PolicyKind::PromptBucketQuantile => {
                if self.quantile_k >= 16.0 || req.prompt_len >= 560 {
                    req.max_tokens
                } else {
                    let b = &self.buckets[self.prompt_bucket(req.prompt_len)];
                    let floor = if req.prompt_len < 320 {
                        384.0
                    } else if req.prompt_len < 512 {
                        512.0
                    } else if req.prompt_len < 552 {
                        768.0
                    } else {
                        1024.0
                    };
                    (b.mean + self.quantile_k * b.variance.sqrt())
                        .ceil()
                        .max(floor) as u64
                }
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

    pub fn observe_completion(&mut self, prompt_len: u64, true_decode_len: u64) {
        let observed = true_decode_len as f64;
        if self.kind == PolicyKind::PromptBucketQuantile {
            // Configurable quantile floors are currently only honored by EwmaQuantile;
            // PromptBucketQuantile relies on its hardcoded reservation floors instead.
            let idx = self.prompt_bucket(prompt_len);
            let b = &mut self.buckets[idx];
            let old_mean = b.mean;
            b.mean = (self.alpha * observed + (1.0 - self.alpha) * old_mean).max(self.mean_floor);
            b.variance = ((1.0 - self.alpha)
                * (b.variance + self.alpha * (observed - old_mean).powi(2)))
            .max(self.variance_floor);
        } else if matches!(
            self.kind,
            PolicyKind::Ewma | PolicyKind::EwmaQuantile | PolicyKind::EwmaPreempt
        ) {
            let old_mean = self.mean;
            self.mean =
                (self.alpha * observed + (1.0 - self.alpha) * old_mean).max(self.mean_floor);
            self.variance = ((1.0 - self.alpha)
                * (self.variance + self.alpha * (observed - old_mean).powi(2)))
            .max(self.variance_floor);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn waiting(max_tokens: u64) -> WaitingRequest {
        waiting_with_prompt(10, max_tokens)
    }

    fn waiting_with_prompt(prompt_len: u64, max_tokens: u64) -> WaitingRequest {
        WaitingRequest {
            id: 0,
            arrival_tick: 0,
            prompt_len,
            true_decode_len: 1,
            max_tokens,
        }
    }

    fn prompt_bucket_policy(quantile_k: f64) -> PolicyState {
        PolicyState::new(
            PolicyKind::PromptBucketQuantile,
            0.3,
            1.0,
            0.0,
            None,
            None,
            quantile_k,
        )
    }

    #[test]
    fn prompt_bucket_quantile_applies_medium_short_floor() {
        let policy = prompt_bucket_policy(0.0);

        assert_eq!(
            policy.reserved_tokens(&waiting_with_prompt(520, 4096)),
            520 + 768
        );
    }

    #[test]
    fn prompt_bucket_quantile_clamps_floor_to_max_tokens() {
        let policy = prompt_bucket_policy(0.0);

        assert_eq!(
            policy.reserved_tokens(&waiting_with_prompt(520, 256)),
            520 + 256
        );
    }

    #[test]
    fn prompt_bucket_quantile_high_k_reserves_max_tokens() {
        let policy = prompt_bucket_policy(16.0);

        assert_eq!(
            policy.reserved_tokens(&waiting_with_prompt(100, 123)),
            100 + 123
        );
    }

    #[test]
    fn prompt_bucket_quantile_prompt_cap_reserves_max_tokens() {
        let policy = prompt_bucket_policy(0.0);

        assert_eq!(
            policy.reserved_tokens(&waiting_with_prompt(560, 123)),
            560 + 123
        );
    }

    #[test]
    fn ewma_quantile_adapts_below_prior_without_explicit_floors() {
        let mut policy =
            PolicyState::new(PolicyKind::EwmaQuantile, 1.0, 100.0, 20.0, None, None, 0.0);

        policy.observe_completion(10, 1);

        assert_eq!(policy.reserved_tokens(&waiting(200)), 11);
    }

    #[test]
    fn ewma_quantile_respects_explicit_mean_and_stddev_floors() {
        let mut policy = PolicyState::new(
            PolicyKind::EwmaQuantile,
            1.0,
            100.0,
            20.0,
            Some(80.0),
            Some(10.0),
            1.0,
        );

        policy.observe_completion(10, 1);

        assert_eq!(policy.reserved_tokens(&waiting(200)), 100);
    }

    #[test]
    fn ewma_policy_ignores_quantile_specific_floors() {
        let mut policy = PolicyState::new(
            PolicyKind::Ewma,
            1.0,
            100.0,
            20.0,
            Some(80.0),
            Some(10.0),
            1.0,
        );

        policy.observe_completion(10, 1);

        assert_eq!(policy.reserved_tokens(&waiting(200)), 11);
    }
}

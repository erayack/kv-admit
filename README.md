# kv-admit

`kv-admit` is a framework-agnostic Rust simulator for LLM-serving KV-cache admission under a fixed memory budget. It models request traces, per-token KV growth, and policy choices without requiring a GPU.

KV bytes per token are modeled as:

```text
2 × layers × kv_heads × head_dim × dtype_bytes
```

The factor of `2` accounts for key and value tensors. A live request consumes that value times `prompt_len + decoded_tokens`.

## Policies

- `naive`: reserves `prompt_len + max_tokens` before admission.
- `ewma`: reserves `prompt_len + predicted_decode_len`, where predictions are updated from completed requests.
- `ewma-quantile`: reserves `prompt_len + ceil(EWMA mean + k·EWMA stddev)`, capped at `max_tokens`. Optional quantile-only floors can keep the adaptive mean/stddev from decaying below configured safety margins.
- `prompt-bucket-quantile`: reserves `prompt_len + ceil(bucket mean + k·bucket stddev)` from prompt-length buckets, capped at `max_tokens`. It also applies hardcoded decode floors by prompt length: `<320 => 384`, `320..512 => 512`, `512..552 => 768`, and `552..560 => 1024`; `prompt_len >= 560` or `quantile_k >= 16` reserves `max_tokens`.
- `ewma-preempt`: uses EWMA reservation and terminates running requests under memory pressure, recording wasted decoded tokens.

Prediction knobs:

- `--prior-decode-stddev`: initial uncertainty for the quantile predictor.
- `--quantile-k`: safety margin multiplier. Higher values reserve more memory, usually reducing budget violations at the cost of concurrency.
- `--quantile-mean-floor`: optional lower bound for the `ewma-quantile` adaptive mean. Leave unset for the original fully adaptive predictor.
- `--quantile-stddev-floor`: optional lower bound for the `ewma-quantile` adaptive stddev. Leave unset for the original fully adaptive predictor.

## Demo

Run all policies on a deterministic synthetic trace:

```sh
cargo run -- --seed 7 --count 200 --budget-bytes 1073741824 --quantile-k 2.0 --out-dir out
```

On the checked demo seed, `ewma-quantile` is the safe predicted policy: it completes all 200 requests with zero budget violations, peaks below 1 GiB, and improves net completed-token goodput versus `naive` while bare `ewma` overcommits. `ewma-preempt` can show a high per-tick rate only because it ends early and drops work; read it with `completion_rate` and `net_completed_tokens`, not goodput alone.

Outputs:

- `out/memory_timeseries.csv` — per-tick live memory and queue/run counters.
- `out/summary.csv` — completed requests/tokens, net completed tokens, makespan, completion rate, preemptions, wasted tokens, peak bytes, budget violations, `budget_respected`, and goodput.
- `out/plot.png` — memory-over-time curves plus net completed-token comparison; budget-violating policies are marked with `!` in the lower chart.

Goodput is `net_completed_tokens / makespan_ticks`, where `net_completed_tokens = completed_tokens - wasted_tokens`. This keeps preempted work from making a policy look faster than it is.

The quantile predictor updates both decode-length mean and uncertainty online: after each completion it applies EWMA to the mean and the standard exponentially-weighted incremental variance, `(1-α) * (variance + α * (observed - old_mean)^2)`. That adaptive variance is what turns bare EWMA into a safety-margin reservation. When `--quantile-mean-floor` or `--quantile-stddev-floor` is set, only `ewma-quantile` applies those floors after each update; `ewma` and `ewma-preempt` remain fully adaptive.

CSV traces can be supplied with:

```sh
cargo run -- --trace examples/traces/example.csv --out-dir out
```

Expected trace columns: `arrival_tick,prompt_len,true_decode_len,max_tokens`.

## Architecture note

The simulation harness is the deep module. It owns tick ordering, request lifecycle, byte accounting, predictor observation timing, and metric emission. Policy modules stay narrow: they inspect snapshots and choose constrained actions.

## Limitations

This is a pure simulator. It intentionally does not model paged KV allocators, prefix caching, CUDA kernels, or real scheduler overheads.

The current `prompt-bucket-quantile` constants are tuned against the synthetic generator used by `src/bin/prompt_cond_sweep.rs`, including its assumed prompt/decode correlation and long-tail behavior. Real traces may need re-tuning or future configurability, so validate on representative serving traces before treating zero-violation synthetic results as general.

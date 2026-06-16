"""Notebook-style goodput table for the kv_admit Python extension."""

from __future__ import annotations

import kv_admit

MODEL = {
    "layers": 32,
    "kv_heads": 8,
    "head_dim": 128,
    "dtype_bytes": 2,
}

POLICIES = ["naive", "ewma", "ewma-quantile", "ewma-preempt"]


def main() -> None:
    traces = [
        {"seed": seed, "trace": kv_admit.synthetic_trace(seed, 200)}
        for seed in range(50)
    ]
    rows = kv_admit.sweep(
        traces,
        POLICIES,
        model=MODEL,
        budget_bytes=1_073_741_824,
        k=[1.0],
    )

    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError:
        by_policy: dict[str, list[float]] = {}
        for row in rows:
            by_policy.setdefault(row["policy"], []).append(row["goodput_tokens_per_tick"])
        for policy in POLICIES:
            values = by_policy.get(policy, [])
            if values:
                print(f"{policy}: {sum(values) / len(values):.6f}")
    else:
        df = pd.DataFrame(rows)
        print(df.groupby("policy")["goodput_tokens_per_tick"].mean())


if __name__ == "__main__":
    main()

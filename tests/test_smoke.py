from concurrent.futures import ThreadPoolExecutor

import pytest

import kv_admit


TINY_MODEL = {"layers": 1, "kv_heads": 1, "head_dim": 1, "dtype_bytes": 1}


def test_run_naive_respects_budget_for_safe_trace():
    trace = [
        {"arrival_tick": 0, "prompt_len": 1, "true_decode_len": 2, "max_tokens": 2},
        {"arrival_tick": 1, "prompt_len": 1, "true_decode_len": 2, "max_tokens": 2},
    ]

    summary = kv_admit.run(trace, "naive", TINY_MODEL, budget_bytes=1_000)

    assert summary["budget_respected"] is True
    assert isinstance(summary, dict)


def test_ewma_can_violate_budget_when_under_predicting():
    trace = [
        {"arrival_tick": 0, "prompt_len": 1, "true_decode_len": 10, "max_tokens": 10},
        {"arrival_tick": 0, "prompt_len": 1, "true_decode_len": 10, "max_tokens": 10},
    ]

    summary = kv_admit.run(
        trace,
        "ewma",
        TINY_MODEL,
        budget_bytes=8,
        prior_decode_len=1.0,
        max_ticks=20,
    )

    assert summary["budget_respected"] is False
    assert summary["budget_violations"] > 0


def test_bad_model_dimensions_raise_value_error():
    trace = [{"arrival_tick": 0, "prompt_len": 1, "true_decode_len": 1, "max_tokens": 1}]
    bad_model = {"layers": 0, "kv_heads": 1, "head_dim": 1, "dtype_bytes": 1}

    with pytest.raises(ValueError):
        kv_admit.run(trace, "naive", bad_model)


def test_zero_budget_raises_value_error():
    trace = [{"arrival_tick": 0, "prompt_len": 1, "true_decode_len": 1, "max_tokens": 1}]

    with pytest.raises(ValueError):
        kv_admit.run(trace, "naive", TINY_MODEL, budget_bytes=0)


def test_sweep_returns_dataframeable_rows_for_50_seeds_and_5_policies():
    model = {"layers": 32, "kv_heads": 8, "head_dim": 128, "dtype_bytes": 2}
    traces = [
        {"seed": seed, "trace": kv_admit.synthetic_trace(seed, 5)}
        for seed in range(50)
    ]

    rows = kv_admit.sweep(
        traces,
        ["naive", "ewma", "ewma-quantile", "prompt-bucket-quantile", "ewma-preempt"],
        model=model,
    )

    assert len(rows) == 50 * 5
    assert all(isinstance(row, dict) for row in rows)
    assert {"seed", "k", "policy", "budget_respected"}.issubset(rows[0].keys())
    assert {row["policy"] for row in rows} == {
        "naive",
        "ewma",
        "ewma-quantile",
        "prompt-bucket-quantile",
        "ewma-preempt",
    }


def test_csv_helpers_roundtrip_trace(tmp_path):
    trace = kv_admit.synthetic_trace(7, 3)
    path = tmp_path / "trace.csv"

    kv_admit.write_csv(path, trace)
    loaded = kv_admit.read_csv(path)

    assert loaded == trace


def test_sweep_requires_model():
    traces = [{"seed": 0, "trace": kv_admit.synthetic_trace(0, 1)}]

    with pytest.raises(ValueError, match="requires model"):
        kv_admit.sweep(traces, ["naive"])


def test_sweep_rejects_ambiguous_k_grid():
    traces = [{"seed": 0, "trace": kv_admit.synthetic_trace(0, 1)}]

    with pytest.raises(ValueError, match="either 'k' or 'quantile_k'"):
        kv_admit.sweep(
            traces,
            ["naive"],
            model=TINY_MODEL,
            k=[1.0],
            quantile_k=1.0,
        )


def test_sweep_rejects_unknown_option():
    traces = [{"seed": 0, "trace": kv_admit.synthetic_trace(0, 1)}]

    with pytest.raises(ValueError, match="unknown option 'bogus'"):
        kv_admit.sweep(traces, ["naive"], model=TINY_MODEL, bogus=True)


def test_run_is_usable_from_thread_pool():
    trace = kv_admit.synthetic_trace(7, 10)

    def run_one(seed: int) -> bool:
        local_trace = kv_admit.synthetic_trace(seed, 10) if seed else trace
        return kv_admit.run(local_trace, "naive", TINY_MODEL, budget_bytes=1_000)[
            "budget_respected"
        ]

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run_one, range(8)))

    assert all(results)

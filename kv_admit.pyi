from typing import Any, Sequence, TypedDict


class TraceRequest(TypedDict):
    arrival_tick: int
    prompt_len: int
    true_decode_len: int
    max_tokens: int


class ModelConfig(TypedDict):
    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int


class SummaryMetric(TypedDict):
    policy: str
    admitted_requests: int
    completed_requests: int
    rejected_requests: int
    preemptions: int
    generated_tokens: int
    wasted_tokens: int
    completed_tokens: int
    net_completed_tokens: int
    peak_bytes: int
    budget_violations: int
    budget_respected: bool
    goodput_tokens_per_tick: float
    makespan_ticks: int
    completion_rate: float


def run(
    trace: Sequence[TraceRequest],
    policy: str,
    model: ModelConfig,
    **opts: Any,
) -> SummaryMetric: ...


def synthetic_trace(seed: int, count: int) -> list[TraceRequest]: ...


def read_csv(path: str) -> list[TraceRequest]: ...


def write_csv(path: str, trace: Sequence[TraceRequest]) -> None: ...


def sweep(
    traces: Sequence[Any],
    policies: Sequence[str],
    **grid: Any,
) -> list[dict[str, Any]]: ...

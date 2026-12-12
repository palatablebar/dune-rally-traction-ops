"""Data contracts for six-mode parity audits, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModeRunSummary:
    """Deterministic summary captured from executing one batching/sharding mode."""

    mode: str
    total_scored: int
    total_score_sum: str
    mean_score: str
    top_k_skus: tuple[str, ...]
    board_digest: str
    step_digest: str
    updated_w_flotation: str
    updated_w_slip: str
    updated_w_bias: str


@dataclass(frozen=True)
class ParityAuditReport:
    """Six-mode execution parity and large-offset invariance verification result."""

    all_match: bool
    reference_digest: str
    offset_invariance_ok: bool
    modes: tuple[ModeRunSummary, ...] = field(default_factory=tuple)
    mismatches: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end fault injection and multi-module rollback fencing verification."""

    all_passed: bool
    parity_ok: bool
    retraction_ok: bool
    rollback_fencing_ok: bool
    conflict_guard_ok: bool
    quarantine_ok: bool
    bogdown_screen_ok: bool = False
    details: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, tail latency, and tracemalloc bounded-memory benchmark metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_bytes_per_item: float
    linear_memory_ok: bool

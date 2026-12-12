"""Data contracts for SQLite WAL rally checkpoint and commit persistence."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RallyVersionRecord:
    """Committed version snapshot stored in rally_versions."""

    version_epoch: int
    parent_version: int
    weights_json: str
    board_digest: str
    baseline_json: str
    status: str
    created_seq: int


@dataclass(frozen=True)
class TractionCommitRecord:
    """Batch commit record stored in traction_commits."""

    batch_key: str
    version_epoch: int
    payload_hash: str
    item_count: int
    board_digest: str
    retracted: bool
    commit_seq: int


@dataclass(frozen=True)
class RevokedSetupRecord:
    """Late-revoked candidate setup stored in revoked_setups."""

    candidate_key: str
    revoked_at_version: int
    reason: str


@dataclass(frozen=True)
class CommitOutcome:
    """Result of an idempotent optimistic-concurrency batch commit."""

    status: str
    version_epoch: int
    batch_key: str
    board_digest: str
    detail: str
    commit_seq: int = 0


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling back the ledger to a prior committed rally version."""

    restored_version: int
    previous_version: int
    rolled_back_versions: tuple[int, ...] = field(default_factory=tuple)
    retracted_batches: int = 0
    restored_weights_json: str = "{}"
    restored_baseline_json: str = "{}"
    restored_board_digest: str = ""

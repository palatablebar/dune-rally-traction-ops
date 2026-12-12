"""Data contracts for soft-sand bogdown drift detection and shard quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds for cross-batch bogdown drift, softmax temperature, and quarantine."""

    max_slip_shift: str = "2.25"
    max_outlier_z: str = "4.50"
    softmax_temperature: str = "1.0"
    quarantine_score_floor: str = "-50.0"
    max_quarantine_ratio: str = "0.5"
    candidate_bogdown_z: str = "3.00"
    candidate_flotation_floor: str = "4.0"

    def validate(self) -> None:
        """Ensure drift and quarantine thresholds are valid."""
        if float(self.max_slip_shift) <= 0.0:
            raise ValueError("max_slip_shift must be positive")
        if float(self.max_outlier_z) <= 0.0:
            raise ValueError("max_outlier_z must be positive")
        if float(self.softmax_temperature) <= 0.0:
            raise ValueError("softmax_temperature must be positive")
        ratio = float(self.max_quarantine_ratio)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError("max_quarantine_ratio must be in [0, 1]")
        if float(self.candidate_bogdown_z) <= 0.0:
            raise ValueError("candidate_bogdown_z must be positive")
        float(self.candidate_flotation_floor)


@dataclass(frozen=True)
class SectorAttentionWeight:
    """Overflow-safe shifted softmax weighting for a single dune sector."""

    stage_sector: str
    raw_logit: str
    shifted_weight: str
    sample_count: int


@dataclass(frozen=True)
class ShardHealthStatus:
    """Outlier and bogdown quarantine evaluation for one candidate shard."""

    shard_id: int
    item_count: int
    max_abs_z: str
    mean_score: str
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class CandidateQuarantineRecord:
    """Per-candidate bogdown screen verdict kept as audit evidence."""

    candidate_key: str
    stage_sector: str
    kit_sku: str
    req_seq: int
    shard_id: int
    flotation_raw: str
    z_flotation: str
    score: str
    reason: str


@dataclass(frozen=True)
class DriftGateDecision:
    """Consolidated drift, softmax weighting, and shard quarantine verdict."""

    version_epoch: int
    drift_detected: bool
    drift_magnitude: str
    drifted_sectors: tuple[str, ...] = field(default_factory=tuple)
    sector_weights: tuple[SectorAttentionWeight, ...] = field(default_factory=tuple)
    shard_statuses: tuple[ShardHealthStatus, ...] = field(default_factory=tuple)
    quarantined_shards: tuple[int, ...] = field(default_factory=tuple)
    quarantined_candidates: tuple[CandidateQuarantineRecord, ...] = field(default_factory=tuple)
    gate_digest: str = ""

    @property
    def quarantined_candidate_keys(self) -> tuple[str, ...]:
        """Return quarantined candidate keys in canonical sorted order."""
        return tuple(sorted(rec.candidate_key for rec in self.quarantined_candidates))

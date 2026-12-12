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
class DriftGateDecision:
    """Consolidated drift, softmax weighting, and shard quarantine verdict."""

    version_epoch: int
    drift_detected: bool
    drift_magnitude: str
    drifted_sectors: tuple[str, ...] = field(default_factory=tuple)
    sector_weights: tuple[SectorAttentionWeight, ...] = field(default_factory=tuple)
    shard_statuses: tuple[ShardHealthStatus, ...] = field(default_factory=tuple)
    quarantined_shards: tuple[int, ...] = field(default_factory=tuple)
    gate_digest: str = ""

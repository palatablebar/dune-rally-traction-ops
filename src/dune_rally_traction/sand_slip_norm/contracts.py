"""Data contracts for anchor-shifted sector traction normalization."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SectorPartialMoment:
    """Associative anchor-shifted sufficient statistics for one dune sector."""

    stage_sector: str
    sample_count: int
    anchor_key: tuple[str, str, int]
    anchor_flotation: str
    anchor_slip: str
    sum_df: str
    sum_df2: str
    sum_ds: str
    sum_ds2: str


@dataclass(frozen=True)
class SectorNormStats:
    """Finalized offset-invariant statistics for a single stage sector."""

    stage_sector: str
    version_epoch: int
    sample_count: int
    anchor_flotation: str
    anchor_slip: str
    mean_flotation: str
    std_flotation: str
    mean_slip: str
    std_slip: str
    zero_var_flotation: bool
    zero_var_slip: bool
    empty_sector: bool = False


@dataclass(frozen=True)
class NormalizedCandidate:
    """Candidate carrying offset-invariant standardized traction features."""

    stage_sector: str
    kit_sku: str
    req_seq: int
    candidate_key: str
    shard_id: int
    z_flotation: str
    z_slip: str
    flotation_raw: str
    slip_raw: str
    telemetry_label: str
    version_epoch: int

    def sort_tuple(self) -> tuple[str, str, int]:
        """Return canonical ordering tuple."""
        return (self.stage_sector, self.kit_sku, self.req_seq)


@dataclass(frozen=True)
class NormSnapshot:
    """Normalized batch output with per-sector statistics and digest."""

    version_epoch: int
    sector_stats: dict[str, SectorNormStats] = field(default_factory=dict)
    normalized: tuple[NormalizedCandidate, ...] = field(default_factory=tuple)
    global_digest: str = ""

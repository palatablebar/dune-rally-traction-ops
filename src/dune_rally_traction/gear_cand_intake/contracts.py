"""Data contracts for desert rally traction candidate intake."""

from __future__ import annotations

from dataclasses import dataclass, field


def canonical_candidate_key(stage_sector: str, kit_sku: str, req_seq: int) -> str:
    """Build a canonical string key uniquely identifying a candidate setup."""
    return f"{stage_sector.strip()}|{kit_sku.strip()}|{int(req_seq)}"


@dataclass(frozen=True)
class IntakePolicy:
    """Validation, causal cutoff, and sharding settings for candidate intake."""

    stage_brief_cutoff_ts: int = 1735689600
    shard_count: int = 4
    min_psi: float = 6.0
    max_psi: float = 42.0
    max_axle_load_kg: float = 4500.0
    min_sand_temp_c: float = -20.0
    max_sand_temp_c: float = 95.0

    def validate(self) -> None:
        """Ensure intake policy bounds are internally consistent."""
        if self.shard_count < 1:
            raise ValueError("shard_count must be at least 1")
        if self.min_psi <= 0.0 or self.max_psi < self.min_psi:
            raise ValueError("invalid tire PSI bounds")
        if self.max_axle_load_kg <= 0.0:
            raise ValueError("max_axle_load_kg must be positive")
        if self.max_sand_temp_c < self.min_sand_temp_c:
            raise ValueError("invalid sand temperature bounds")


@dataclass(frozen=True)
class DuneKitCandidate:
    """Raw candidate tire-pressure and recovery-board setup record."""

    stage_sector: str
    kit_sku: str
    req_seq: int
    tire_psi: float
    sand_shear_kpa: float
    axle_load_kg: float
    cleat_depth_mm: float
    sand_temp_c: float
    observed_ts: int
    telemetry_label: float
    is_padded: bool = False
    slot_damaged: bool = False
    kit_tag: str = "standard"


@dataclass(frozen=True)
class SanitizedCandidate:
    """Validated, causally vetted, and sharded rally traction candidate."""

    stage_sector: str
    kit_sku: str
    req_seq: int
    candidate_key: str
    shard_id: int
    tire_psi: str
    sand_shear_kpa: str
    axle_load_kg: str
    cleat_depth_mm: str
    sand_temp_c: str
    observed_ts: int
    telemetry_label: str
    flotation_raw: str
    slip_raw: str
    kit_tag: str = "standard"

    def sort_tuple(self) -> tuple[str, str, int]:
        """Return the canonical ordering key independent of arrival order."""
        return (self.stage_sector, self.kit_sku, self.req_seq)


@dataclass(frozen=True)
class IntakeBatchReport:
    """Summary of sanitized candidates and rejection counters."""

    accepted: tuple[SanitizedCandidate, ...] = field(default_factory=tuple)
    dropped_padding: int = 0
    dropped_non_finite: int = 0
    dropped_future_leak: int = 0
    dropped_out_of_range: int = 0
    dropped_duplicate_key: int = 0
    canonical_digest: str = ""

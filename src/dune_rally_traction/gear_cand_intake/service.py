"""Causal candidate intake, non-finite/padding isolation, and canonical sharding."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import math
from typing import Iterable, Mapping, Any

from dune_rally_traction.gear_cand_intake.contracts import (
    DuneKitCandidate,
    IntakeBatchReport,
    IntakePolicy,
    SanitizedCandidate,
    canonical_candidate_key,
)

DECIMAL_PREC = 32
_QUANT = Decimal("1e-18")


def _to_dec(value: float | int | str | Decimal) -> Decimal:
    """Convert a validated finite value into a canonical Decimal."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _fmt_dec(value: Decimal) -> str:
    """Format a Decimal with deterministic quantized string representation."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        quantized = value.quantize(_QUANT)
        normalized = quantized.normalize()
        if normalized == Decimal("-0"):
            return "0"
        return format(normalized, "f")


def assign_shard_id(stage_sector: str, kit_sku: str, req_seq: int, shard_count: int) -> int:
    """Deterministically map canonical candidate key to a shard index."""
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    key_bytes = canonical_candidate_key(stage_sector, kit_sku, req_seq).encode("utf-8")
    digest = hashlib.sha256(key_bytes).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def compute_raw_traction_indicators(
    tire_psi: float,
    sand_shear_kpa: float,
    axle_load_kg: float,
    cleat_depth_mm: float,
    sand_temp_c: float,
) -> tuple[str, str]:
    """Derive exact high-precision flotation ratio and slip-resistance index."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        psi = _to_dec(tire_psi)
        shear = _to_dec(sand_shear_kpa)
        load_tons = _to_dec(axle_load_kg) / Decimal("1000")
        cleat = _to_dec(cleat_depth_mm)
        temp = _to_dec(sand_temp_c)

        flotation = (shear * (cleat + Decimal("12"))) / (psi * load_tons) + (
            temp * Decimal("0.0025")
        )
        slip_index = (
            (cleat * Decimal("0.45") + shear * Decimal("0.30"))
            - (psi * Decimal("0.18"))
            - (temp * Decimal("0.015"))
        )
        return _fmt_dec(flotation), _fmt_dec(slip_index)


class GearCandIntakeService:
    """Validates, filters, deduplicates, and partitions rally setup candidates."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()
        self._policy.validate()

    @property
    def policy(self) -> IntakePolicy:
        """Return active intake policy."""
        return self._policy

    def update_cutoff(self, new_cutoff_ts: int) -> None:
        """Advance or reset the causal stage-brief timestamp cutoff."""
        self._policy = IntakePolicy(
            stage_brief_cutoff_ts=int(new_cutoff_ts),
            shard_count=self._policy.shard_count,
            min_psi=self._policy.min_psi,
            max_psi=self._policy.max_psi,
            max_axle_load_kg=self._policy.max_axle_load_kg,
            min_sand_temp_c=self._policy.min_sand_temp_c,
            max_sand_temp_c=self._policy.max_sand_temp_c,
        )

    @staticmethod
    def candidate_from_mapping(payload: Mapping[str, Any]) -> DuneKitCandidate:
        """Construct a DuneKitCandidate from a JSON-compatible dictionary."""
        return DuneKitCandidate(
            stage_sector=str(payload["stage_sector"]),
            kit_sku=str(payload["kit_sku"]),
            req_seq=int(payload["req_seq"]),
            tire_psi=float(payload["tire_psi"]),
            sand_shear_kpa=float(payload["sand_shear_kpa"]),
            axle_load_kg=float(payload["axle_load_kg"]),
            cleat_depth_mm=float(payload["cleat_depth_mm"]),
            sand_temp_c=float(payload["sand_temp_c"]),
            observed_ts=int(payload["observed_ts"]),
            telemetry_label=float(payload["telemetry_label"]),
            is_padded=bool(payload.get("is_padded", False)),
            slot_damaged=bool(payload.get("slot_damaged", False)),
            kit_tag=str(payload.get("kit_tag", "standard")),
        )

    def _is_all_finite(self, item: DuneKitCandidate) -> bool:
        numeric_fields = (
            item.tire_psi,
            item.sand_shear_kpa,
            item.axle_load_kg,
            item.cleat_depth_mm,
            item.sand_temp_c,
            item.telemetry_label,
        )
        return all(
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
            for val in numeric_fields
        )

    def _is_within_physical_bounds(self, item: DuneKitCandidate) -> bool:
        p = self._policy
        if not item.stage_sector.strip() or not item.kit_sku.strip():
            return False
        if item.req_seq < 0:
            return False
        if not (p.min_psi <= item.tire_psi <= p.max_psi):
            return False
        if item.sand_shear_kpa <= 0.0:
            return False
        if not (0.0 < item.axle_load_kg <= p.max_axle_load_kg):
            return False
        if item.cleat_depth_mm < 0.0:
            return False
        if not (p.min_sand_temp_c <= item.sand_temp_c <= p.max_sand_temp_c):
            return False
        return True

    def ingest(
        self,
        candidates: Iterable[DuneKitCandidate],
        cutoff_override: int | None = None,
    ) -> IntakeBatchReport:
        """Filter, validate, sort, and shard raw candidates deterministically."""
        cutoff_ts = (
            self._policy.stage_brief_cutoff_ts
            if cutoff_override is None
            else int(cutoff_override)
        )
        dropped_padding = 0
        dropped_non_finite = 0
        dropped_future_leak = 0
        dropped_out_of_range = 0
        dropped_duplicate_key = 0
        seen_keys: dict[str, SanitizedCandidate] = {}

        for raw in candidates:
            if raw.is_padded or raw.slot_damaged:
                dropped_padding += 1
                continue
            if not self._is_all_finite(raw):
                dropped_non_finite += 1
                continue
            if raw.observed_ts > cutoff_ts:
                dropped_future_leak += 1
                continue
            if not self._is_within_physical_bounds(raw):
                dropped_out_of_range += 1
                continue

            sector = raw.stage_sector.strip()
            sku = raw.kit_sku.strip()
            key = canonical_candidate_key(sector, sku, raw.req_seq)
            if key in seen_keys:
                dropped_duplicate_key += 1
                continue

            flotation_raw, slip_raw = compute_raw_traction_indicators(
                tire_psi=raw.tire_psi,
                sand_shear_kpa=raw.sand_shear_kpa,
                axle_load_kg=raw.axle_load_kg,
                cleat_depth_mm=raw.cleat_depth_mm,
                sand_temp_c=raw.sand_temp_c,
            )
            shard_id = assign_shard_id(
                sector, sku, raw.req_seq, self._policy.shard_count
            )
            seen_keys[key] = SanitizedCandidate(
                stage_sector=sector,
                kit_sku=sku,
                req_seq=int(raw.req_seq),
                candidate_key=key,
                shard_id=shard_id,
                tire_psi=_fmt_dec(_to_dec(raw.tire_psi)),
                sand_shear_kpa=_fmt_dec(_to_dec(raw.sand_shear_kpa)),
                axle_load_kg=_fmt_dec(_to_dec(raw.axle_load_kg)),
                cleat_depth_mm=_fmt_dec(_to_dec(raw.cleat_depth_mm)),
                sand_temp_c=_fmt_dec(_to_dec(raw.sand_temp_c)),
                observed_ts=int(raw.observed_ts),
                telemetry_label=_fmt_dec(_to_dec(raw.telemetry_label)),
                flotation_raw=flotation_raw,
                slip_raw=slip_raw,
                kit_tag=raw.kit_tag.strip() or "standard",
            )

        ordered = tuple(sorted(seen_keys.values(), key=lambda c: c.sort_tuple()))
        hasher = hashlib.sha256()
        for item in ordered:
            row = (
                f"{item.candidate_key}|{item.shard_id}|{item.flotation_raw}|"
                f"{item.slip_raw}|{item.telemetry_label}\n"
            )
            hasher.update(row.encode("utf-8"))

        return IntakeBatchReport(
            accepted=ordered,
            dropped_padding=dropped_padding,
            dropped_non_finite=dropped_non_finite,
            dropped_future_leak=dropped_future_leak,
            dropped_out_of_range=dropped_out_of_range,
            dropped_duplicate_key=dropped_duplicate_key,
            canonical_digest=hasher.hexdigest()[:24],
        )

    def partition_by_shard(
        self, candidates: Iterable[SanitizedCandidate]
    ) -> dict[int, tuple[SanitizedCandidate, ...]]:
        """Group sanitized candidates by deterministic shard_id in canonical order."""
        buckets: dict[int, list[SanitizedCandidate]] = {
            sid: [] for sid in range(self._policy.shard_count)
        }
        for item in sorted(candidates, key=lambda c: c.sort_tuple()):
            buckets.setdefault(item.shard_id, []).append(item)
        return {sid: tuple(items) for sid, items in sorted(buckets.items())}

"""First-valid-sector shifted offset-invariant normalization service."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Iterable, Mapping, Sequence

from dune_rally_traction.gear_cand_intake.contracts import SanitizedCandidate
from dune_rally_traction.sand_slip_norm.contracts import (
    NormSnapshot,
    NormalizedCandidate,
    SectorNormStats,
    SectorPartialMoment,
)

DECIMAL_PREC = 32
_ZERO = Decimal("0")
_VAR_EPS = Decimal("1e-24")
_OUT_QUANT = Decimal("1e-16")


def _fmt_out(value: Decimal) -> str:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        norm = value.quantize(_OUT_QUANT).normalize()
        return "0" if norm == Decimal("-0") else format(norm, "f")


def _fmt_exact(value: Decimal) -> str:
    return "0" if value == Decimal("-0") else format(value, "f")


def _rebase_sums(
    count: int, old_anchor: Decimal, new_anchor: Decimal, sum_dx: Decimal, sum_dx2: Decimal
) -> tuple[Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        shift = old_anchor - new_anchor
        n_dec = Decimal(count)
        new_dx = sum_dx + n_dec * shift
        new_dx2 = sum_dx2 + (Decimal("2") * shift * sum_dx) + (n_dec * shift * shift)
        return new_dx, new_dx2


def merge_sector_moments(partials: Sequence[SectorPartialMoment]) -> SectorPartialMoment | None:
    """Associatively combine sector partial moments onto the canonical first anchor."""
    non_empty = [p for p in partials if p.sample_count > 0]
    if not non_empty:
        return None
    ordered = sorted(non_empty, key=lambda p: p.anchor_key)
    base = ordered[0]
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        anchor_f, anchor_s = Decimal(base.anchor_flotation), Decimal(base.anchor_slip)
        total_n = base.sample_count
        total_df, total_df2 = Decimal(base.sum_df), Decimal(base.sum_df2)
        total_ds, total_ds2 = Decimal(base.sum_ds), Decimal(base.sum_ds2)
        for part in ordered[1:]:
            if part.stage_sector != base.stage_sector:
                raise ValueError("cannot merge moments from different sectors")
            df_r, df2_r = _rebase_sums(
                part.sample_count, Decimal(part.anchor_flotation), anchor_f,
                Decimal(part.sum_df), Decimal(part.sum_df2),
            )
            ds_r, ds2_r = _rebase_sums(
                part.sample_count, Decimal(part.anchor_slip), anchor_s,
                Decimal(part.sum_ds), Decimal(part.sum_ds2),
            )
            total_n += part.sample_count
            total_df += df_r
            total_df2 += df2_r
            total_ds += ds_r
            total_ds2 += ds2_r
        return SectorPartialMoment(
            stage_sector=base.stage_sector, sample_count=total_n, anchor_key=base.anchor_key,
            anchor_flotation=_fmt_exact(anchor_f), anchor_slip=_fmt_exact(anchor_s),
            sum_df=_fmt_exact(total_df), sum_df2=_fmt_exact(total_df2),
            sum_ds=_fmt_exact(total_ds), sum_ds2=_fmt_exact(total_ds2),
        )


class SandSlipNormService:
    """Computes offset-invariant sector statistics and standardized traction features."""

    def __init__(self, version_epoch: int = 0) -> None:
        self._version_epoch = int(version_epoch)
        self._cached_moments: dict[str, SectorPartialMoment] = {}
        self._cached_stats: dict[str, SectorNormStats] = {}

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    def reset_for_version(self, new_version_epoch: int) -> None:
        """Atomically clear cached sector moments and fence to new_version_epoch."""
        self._version_epoch = int(new_version_epoch)
        self._cached_moments.clear()
        self._cached_stats.clear()

    def build_partial_moments(
        self, candidates: Iterable[SanitizedCandidate]
    ) -> dict[str, SectorPartialMoment]:
        """Extract anchor-shifted partial moments per sector from a micro-batch or shard."""
        grouped: dict[str, list[SanitizedCandidate]] = {}
        for item in candidates:
            grouped.setdefault(item.stage_sector, []).append(item)
        results: dict[str, SectorPartialMoment] = {}
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            for sector, items in sorted(grouped.items()):
                ordered = sorted(items, key=lambda c: c.sort_tuple())
                first = ordered[0]
                anchor_f, anchor_s = Decimal(first.flotation_raw), Decimal(first.slip_raw)
                sum_df = sum_df2 = sum_ds = sum_ds2 = _ZERO
                for item in ordered:
                    df = Decimal(item.flotation_raw) - anchor_f
                    ds = Decimal(item.slip_raw) - anchor_s
                    sum_df += df
                    sum_df2 += df * df
                    sum_ds += ds
                    sum_ds2 += ds * ds
                results[sector] = SectorPartialMoment(
                    stage_sector=sector, sample_count=len(ordered), anchor_key=first.sort_tuple(),
                    anchor_flotation=_fmt_exact(anchor_f), anchor_slip=_fmt_exact(anchor_s),
                    sum_df=_fmt_exact(sum_df), sum_df2=_fmt_exact(sum_df2),
                    sum_ds=_fmt_exact(sum_ds), sum_ds2=_fmt_exact(sum_ds2),
                )
        return results

    def finalize_sector_stats(
        self, stage_sector: str, moment: SectorPartialMoment | None, version_epoch: int | None = None
    ) -> SectorNormStats:
        """Derive zero-variance and empty-sector safe statistics from a merged moment."""
        ver = self._version_epoch if version_epoch is None else int(version_epoch)
        if moment is None or moment.sample_count <= 0:
            return SectorNormStats(
                stage_sector=stage_sector, version_epoch=ver, sample_count=0,
                anchor_flotation="0", anchor_slip="0", mean_flotation="0", std_flotation="0",
                mean_slip="0", std_slip="0", zero_var_flotation=True, zero_var_slip=True,
                empty_sector=True,
            )
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            n_dec = Decimal(moment.sample_count)
            anchor_f, anchor_s = Decimal(moment.anchor_flotation), Decimal(moment.anchor_slip)
            mean_df, mean_ds = Decimal(moment.sum_df) / n_dec, Decimal(moment.sum_ds) / n_dec
            var_f = (Decimal(moment.sum_df2) / n_dec) - (mean_df * mean_df)
            var_s = (Decimal(moment.sum_ds2) / n_dec) - (mean_ds * mean_ds)
            zero_var_f = var_f <= _VAR_EPS or moment.sample_count <= 1
            zero_var_s = var_s <= _VAR_EPS or moment.sample_count <= 1
            std_f = _ZERO if zero_var_f else var_f.sqrt()
            std_s = _ZERO if zero_var_s else var_s.sqrt()
            return SectorNormStats(
                stage_sector=stage_sector, version_epoch=ver, sample_count=moment.sample_count,
                anchor_flotation=_fmt_out(anchor_f), anchor_slip=_fmt_out(anchor_s),
                mean_flotation=_fmt_out(anchor_f + mean_df), std_flotation=_fmt_out(std_f),
                mean_slip=_fmt_out(anchor_s + mean_ds), std_slip=_fmt_out(std_s),
                zero_var_flotation=zero_var_f, zero_var_slip=zero_var_s, empty_sector=False,
            )

    def normalize_with_moments(
        self,
        candidates: Iterable[SanitizedCandidate],
        sector_moments: Mapping[str, SectorPartialMoment],
        version_epoch: int | None = None,
    ) -> NormSnapshot:
        """Standardize candidates using externally merged sector moments."""
        ver = self._version_epoch if version_epoch is None else int(version_epoch)
        ordered = tuple(sorted(candidates, key=lambda c: c.sort_tuple()))
        stats_map = {
            sec: self.finalize_sector_stats(sec, sector_moments[sec], version_epoch=ver)
            for sec in sorted(sector_moments.keys())
        }
        normalized_items: list[NormalizedCandidate] = []
        hasher = hashlib.sha256()
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            for item in ordered:
                st = stats_map.get(item.stage_sector)
                if st is None:
                    st = self.finalize_sector_stats(item.stage_sector, None, version_epoch=ver)
                    stats_map[item.stage_sector] = st
                z_f = (
                    _ZERO if (st.zero_var_flotation or Decimal(st.std_flotation) == _ZERO)
                    else (Decimal(item.flotation_raw) - Decimal(st.mean_flotation)) / Decimal(st.std_flotation)
                )
                z_s = (
                    _ZERO if (st.zero_var_slip or Decimal(st.std_slip) == _ZERO)
                    else (Decimal(item.slip_raw) - Decimal(st.mean_slip)) / Decimal(st.std_slip)
                )
                norm_cand = NormalizedCandidate(
                    stage_sector=item.stage_sector, kit_sku=item.kit_sku, req_seq=item.req_seq,
                    candidate_key=item.candidate_key, shard_id=item.shard_id,
                    z_flotation=_fmt_out(z_f), z_slip=_fmt_out(z_s),
                    flotation_raw=item.flotation_raw, slip_raw=item.slip_raw,
                    telemetry_label=item.telemetry_label, version_epoch=ver,
                )
                normalized_items.append(norm_cand)
                hasher.update(f"{norm_cand.candidate_key}|{norm_cand.z_flotation}|{norm_cand.z_slip}\n".encode())
        self._cached_moments = dict(sector_moments)
        self._cached_stats = dict(stats_map)
        return NormSnapshot(
            version_epoch=ver, sector_stats=stats_map,
            normalized=tuple(normalized_items), global_digest=hasher.hexdigest()[:24],
        )

    def normalize_batches(
        self, micro_batches: Sequence[Sequence[SanitizedCandidate]], version_epoch: int | None = None
    ) -> NormSnapshot:
        """Compute exact batch-invariant normalization across one or more micro-batches."""
        per_sector: dict[str, list[SectorPartialMoment]] = {}
        all_candidates: list[SanitizedCandidate] = []
        for batch in micro_batches:
            all_candidates.extend(batch)
            for sector, moment in self.build_partial_moments(batch).items():
                per_sector.setdefault(sector, []).append(moment)
        merged = {
            sec: m for sec, plist in sorted(per_sector.items())
            if (m := merge_sector_moments(plist)) is not None
        }
        return self.normalize_with_moments(all_candidates, merged, version_epoch=version_epoch)

    def cached_sector_means(self) -> dict[str, str]:
        """Return cached sector slip means for drift baseline persistence."""
        return {
            sec: st.mean_slip for sec, st in sorted(self._cached_stats.items()) if not st.empty_sector
        }

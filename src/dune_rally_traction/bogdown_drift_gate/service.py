"""Cross-batch soft-sand bogdown drift gate, shifted softmax, and shard quarantine."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Mapping, Sequence

from dune_rally_traction.bogdown_drift_gate.contracts import (
    DriftGateDecision,
    DriftPolicy,
    SectorAttentionWeight,
    ShardHealthStatus,
)
from dune_rally_traction.dune_shard_reduce.contracts import ShardReductionNode
from dune_rally_traction.sand_slip_norm.contracts import (
    NormalizedCandidate,
    SectorNormStats,
)

DECIMAL_PREC = 32
_ZERO = Decimal("0")
_MIN_SHIFTED_EXP = Decimal("-60")
_OUT_QUANT = Decimal("1e-16")


def _fmt_out(value: Decimal) -> str:
    """Format Decimal output deterministically."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        q = value.quantize(_OUT_QUANT)
        norm = q.normalize()
        if norm == Decimal("-0"):
            return "0"
        return format(norm, "f")


def safe_shifted_softmax(
    logits: Mapping[str, Decimal],
    temperature: Decimal = Decimal("1.0"),
) -> dict[str, str]:
    """Compute max-shifted overflow/underflow-safe softmax weights in Decimal(prec=32)."""
    if not logits:
        return {}
    if temperature <= _ZERO:
        raise ValueError("softmax temperature must be positive")

    keys = sorted(logits.keys())
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        scaled = {k: logits[k] / temperature for k in keys}
        max_logit = max(scaled.values())
        exp_terms: dict[str, Decimal] = {}
        total_exp = _ZERO
        for k in keys:
            shifted = scaled[k] - max_logit
            if shifted < _MIN_SHIFTED_EXP:
                shifted = _MIN_SHIFTED_EXP
            val = shifted.exp()
            exp_terms[k] = val
            total_exp += val

        if total_exp <= _ZERO:
            uniform = Decimal("1") / Decimal(len(keys))
            return {k: _fmt_out(uniform) for k in keys}
        return {k: _fmt_out(exp_terms[k] / total_exp) for k in keys}


class BogdownDriftGateService:
    """Monitors fesh-fesh bogdown drift, computes sector weights, and quarantines outliers."""

    def __init__(
        self,
        policy: DriftPolicy | None = None,
        version_epoch: int = 0,
    ) -> None:
        self._policy = policy or DriftPolicy()
        self._policy.validate()
        self._active_version = int(version_epoch)
        self._baseline_sector_means: dict[str, str] = {}
        self._quarantined_shards: set[int] = set()
        self._last_decision: DriftGateDecision | None = None

    @property
    def active_version(self) -> int:
        """Return currently fenced drift-gate rally version epoch."""
        return self._active_version

    @property
    def baseline_sector_means(self) -> dict[str, str]:
        """Return active committed sector baseline slip means."""
        return dict(self._baseline_sector_means)

    @property
    def quarantined_shards(self) -> tuple[int, ...]:
        """Return currently quarantined shard IDs in sorted order."""
        return tuple(sorted(self._quarantined_shards))

    @property
    def last_decision(self) -> DriftGateDecision | None:
        """Return most recent drift gate decision."""
        return self._last_decision

    def fence_and_reset(
        self,
        target_version: int,
        restored_baseline_means: Mapping[str, str] | None = None,
    ) -> None:
        """Atomically reset drift baseline and quarantine set to target_version."""
        self._active_version = int(target_version)
        self._baseline_sector_means = {
            str(k): str(v) for k, v in (restored_baseline_means or {}).items()
        }
        self._quarantined_shards.clear()
        self._last_decision = None

    def commit_baseline(
        self,
        new_version: int,
        sector_stats: Mapping[str, SectorNormStats],
    ) -> dict[str, str]:
        """Advance fenced version and record committed sector slip baselines."""
        self._active_version = int(new_version)
        for sector, st in sorted(sector_stats.items()):
            if not st.empty_sector:
                self._baseline_sector_means[sector] = st.mean_slip
        return dict(self._baseline_sector_means)

    def evaluate(
        self,
        version_epoch: int,
        sector_stats: Mapping[str, SectorNormStats],
        normalized_candidates: Sequence[NormalizedCandidate],
        shard_nodes: Sequence[ShardReductionNode],
    ) -> DriftGateDecision:
        """Evaluate cross-batch bogdown drift, sector softmax weights, and shard health."""
        if int(version_epoch) != self._active_version:
            raise ValueError(
                f"stale_drift_version: expected={version_epoch}, active={self._active_version}"
            )

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            max_shift_limit = Decimal(self._policy.max_slip_shift)
            max_z_limit = Decimal(self._policy.max_outlier_z)
            score_floor = Decimal(self._policy.quarantine_score_floor)
            temp = Decimal(self._policy.softmax_temperature)

            max_drift = _ZERO
            drifted_sectors: list[str] = []
            sector_logits: dict[str, Decimal] = {}
            sector_counts: dict[str, int] = {}

            for sector, st in sorted(sector_stats.items()):
                if st.empty_sector:
                    continue
                curr_slip = Decimal(st.mean_slip)
                sector_logits[sector] = curr_slip + Decimal(st.mean_flotation) * Decimal("0.25")
                sector_counts[sector] = st.sample_count
                if sector in self._baseline_sector_means:
                    base_slip = Decimal(self._baseline_sector_means[sector])
                    diff = abs(curr_slip - base_slip)
                    if diff > max_drift:
                        max_drift = diff
                    if diff > max_shift_limit:
                        drifted_sectors.append(sector)

            softmax_map = safe_shifted_softmax(sector_logits, temperature=temp)
            sector_weights = tuple(
                SectorAttentionWeight(
                    stage_sector=sector,
                    raw_logit=_fmt_out(sector_logits[sector]),
                    shifted_weight=softmax_map[sector],
                    sample_count=sector_counts[sector],
                )
                for sector in sorted(sector_logits.keys())
            )

            shard_max_z: dict[int, Decimal] = {}
            for cand in normalized_candidates:
                abs_z = max(abs(Decimal(cand.z_flotation)), abs(Decimal(cand.z_slip)))
                prev = shard_max_z.get(cand.shard_id, _ZERO)
                if abs_z > prev:
                    shard_max_z[cand.shard_id] = abs_z

            statuses: list[ShardHealthStatus] = []
            newly_quarantined: list[int] = []
            for node in sorted(shard_nodes, key=lambda n: n.shard_id):
                if node.item_count <= 0:
                    statuses.append(
                        ShardHealthStatus(
                            shard_id=node.shard_id,
                            item_count=0,
                            max_abs_z="0",
                            mean_score="0",
                            quarantined=False,
                            reason="empty_shard",
                        )
                    )
                    continue
                m_score = Decimal(node.score_sum) / Decimal(node.item_count)
                m_z = shard_max_z.get(node.shard_id, _ZERO)
                reason = "healthy"
                is_bad = False
                if m_z > max_z_limit:
                    is_bad = True
                    reason = "outlier_z_breach"
                elif m_score < score_floor:
                    is_bad = True
                    reason = "bogdown_score_floor"
                if is_bad:
                    newly_quarantined.append(node.shard_id)
                statuses.append(
                    ShardHealthStatus(
                        shard_id=node.shard_id,
                        item_count=node.item_count,
                        max_abs_z=_fmt_out(m_z),
                        mean_score=_fmt_out(m_score),
                        quarantined=is_bad,
                        reason=reason,
                    )
                )

            self._quarantined_shards = set(newly_quarantined)
            drift_detected = len(drifted_sectors) > 0
            digest_seed = (
                f"v={self._active_version}|drift={drift_detected}|mag={_fmt_out(max_drift)}|"
                f"q={sorted(self._quarantined_shards)}|w={[(w.stage_sector, w.shifted_weight) for w in sector_weights]}"
            )
            decision = DriftGateDecision(
                version_epoch=self._active_version,
                drift_detected=drift_detected,
                drift_magnitude=_fmt_out(max_drift),
                drifted_sectors=tuple(sorted(drifted_sectors)),
                sector_weights=sector_weights,
                shard_statuses=tuple(statuses),
                quarantined_shards=tuple(sorted(self._quarantined_shards)),
                gate_digest=hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:24],
            )
            self._last_decision = decision
            return decision

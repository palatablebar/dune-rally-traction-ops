"""Huber-loss micro-batch ranking-weight gradient accumulator and optimizer step."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Iterable

from dune_rally_traction.dune_shard_reduce.contracts import (
    KitRankEntry,
    RankingWeights,
)
from dune_rally_traction.traction_rank_step.contracts import (
    RankStepResult,
    StagedGradient,
    StepConfig,
)

DECIMAL_PREC = 32
_ZERO = Decimal("0")
_HALF = Decimal("0.5")
_OUT_QUANT = Decimal("1e-16")


def _fmt_out(value: Decimal) -> str:
    """Format finalized scalar to canonical quantized decimal string."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        q = value.quantize(_OUT_QUANT)
        norm = q.normalize()
        if norm == Decimal("-0"):
            return "0"
        return format(norm, "f")


def _fmt_exact(value: Decimal) -> str:
    """Format full-precision staged accumulator string."""
    if value == Decimal("-0"):
        return "0"
    return format(value, "f")


def huber_loss_and_deriv(residual: Decimal, delta: Decimal) -> tuple[Decimal, Decimal]:
    """Compute piecewise quadratic-linear loss and derivative for one residual."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        abs_r = abs(residual)
        if abs_r <= delta:
            return _HALF * residual * residual, residual
        loss = delta * (abs_r - (_HALF * delta))
        deriv = delta if residual > _ZERO else -delta
        return loss, deriv


class TractionRankStepService:
    """Stages version-fenced Huber gradients, clips L2 norm, and updates weights."""

    def __init__(
        self,
        initial_weights: RankingWeights | None = None,
        config: StepConfig | None = None,
    ) -> None:
        self._config = config or StepConfig()
        self._config.validate()
        self._weights = initial_weights or RankingWeights()
        self._active_version = int(self._weights.version_epoch)
        self._step_index = 0
        self._staged: dict[str, StagedGradient] = {}

    @property
    def active_version(self) -> int:
        """Return currently fenced rally version epoch."""
        return self._active_version

    @property
    def current_weights(self) -> RankingWeights:
        """Return active ranking weights."""
        return self._weights

    @property
    def step_index(self) -> int:
        """Return current stage-decay step counter."""
        return self._step_index

    @property
    def staged_count(self) -> int:
        """Return number of staged micro-batches awaiting application."""
        return len(self._staged)

    def staged_item_total(self) -> int:
        """Return total candidate items across all staged micro-batches."""
        return sum(item.item_count for item in self._staged.values())

    def stage_entries(
        self,
        batch_key: str,
        entries: Iterable[KitRankEntry],
        expected_version: int,
    ) -> StagedGradient:
        """Accumulate Huber gradients for a micro-batch under strict version fencing."""
        if int(expected_version) != self._active_version:
            raise ValueError(
                f"stale_version_fenced: expected={expected_version}, active={self._active_version}"
            )
        clean_key = batch_key.strip()
        if not clean_key:
            raise ValueError("batch_key must be non-empty")

        ordered = sorted(entries, key=lambda e: e.canonical_tuple())
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            delta = Decimal(self._config.huber_delta)
            g_f_sum = _ZERO
            g_s_sum = _ZERO
            g_b_sum = _ZERO
            loss_sum = _ZERO

            for entry in ordered:
                resid = Decimal(entry.residual)
                loss, d_r = huber_loss_and_deriv(resid, delta)
                loss_sum += loss
                g_f_sum += d_r * Decimal(entry.z_flotation)
                g_s_sum += d_r * Decimal(entry.z_slip)
                g_b_sum += d_r

        staged = StagedGradient(
            batch_key=clean_key,
            version_epoch=self._active_version,
            item_count=len(ordered),
            grad_flotation_sum=_fmt_exact(g_f_sum),
            grad_slip_sum=_fmt_exact(g_s_sum),
            grad_bias_sum=_fmt_exact(g_b_sum),
            huber_loss_sum=_fmt_exact(loss_sum),
        )
        self._staged[clean_key] = staged
        return staged

    def compute_effective_lr(self, step_idx: int | None = None) -> Decimal:
        """Evaluate rally stage-decay learning rate schedule."""
        idx = self._step_index if step_idx is None else int(step_idx)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            base = Decimal(self._config.base_lr)
            decay = Decimal(self._config.decay_rate)
            return base / (Decimal("1") + (decay * Decimal(idx)))

    def apply_staged_step(
        self,
        expected_version: int,
        next_version: int | None = None,
    ) -> RankStepResult:
        """Average staged Huber gradients, apply L2 clipping, and advance weights."""
        if int(expected_version) != self._active_version:
            raise ValueError(
                f"stale_version_fenced: expected={expected_version}, active={self._active_version}"
            )
        total_items = self.staged_item_total()
        if total_items < self._config.min_batch_items:
            raise ValueError(
                f"insufficient_staged_items: have={total_items}, min={self._config.min_batch_items}"
            )

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            sum_gf = _ZERO
            sum_gs = _ZERO
            sum_gb = _ZERO
            sum_loss = _ZERO
            for key in sorted(self._staged.keys()):
                st = self._staged[key]
                sum_gf += Decimal(st.grad_flotation_sum)
                sum_gs += Decimal(st.grad_slip_sum)
                sum_gb += Decimal(st.grad_bias_sum)
                sum_loss += Decimal(st.huber_loss_sum)

            n_dec = Decimal(total_items)
            mean_gf = sum_gf / n_dec
            mean_gs = sum_gs / n_dec
            mean_gb = sum_gb / n_dec
            mean_loss = sum_loss / n_dec

            raw_norm = (mean_gf * mean_gf + mean_gs * mean_gs + mean_gb * mean_gb).sqrt()
            max_norm = Decimal(self._config.max_grad_norm)
            if raw_norm > max_norm and raw_norm > _ZERO:
                scale = max_norm / raw_norm
                clip_gf = mean_gf * scale
                clip_gs = mean_gs * scale
                clip_gb = mean_gb * scale
                clipped_norm = max_norm
                was_clipped = True
            else:
                clip_gf = mean_gf
                clip_gs = mean_gs
                clip_gb = mean_gb
                clipped_norm = raw_norm
                was_clipped = False

            eff_lr = self.compute_effective_lr(self._step_index)
            new_wf = Decimal(self._weights.w_flotation) - (eff_lr * clip_gf)
            new_ws = Decimal(self._weights.w_slip) - (eff_lr * clip_gs)
            new_wb = Decimal(self._weights.w_bias) - (eff_lr * clip_gb)

        old_ver = self._active_version
        target_ver = old_ver + 1 if next_version is None else int(next_version)
        updated = RankingWeights(
            version_epoch=target_ver,
            w_flotation=_fmt_out(new_wf),
            w_slip=_fmt_out(new_ws),
            w_bias=_fmt_out(new_wb),
            top_k=self._weights.top_k,
        )
        step_idx_used = self._step_index
        self._weights = updated
        self._active_version = target_ver
        self._step_index += 1
        self._staged.clear()

        digest_payload = (
            f"v={old_ver}->{target_ver}|n={total_items}|lr={_fmt_out(eff_lr)}|"
            f"gf={_fmt_out(clip_gf)}|gs={_fmt_out(clip_gs)}|gb={_fmt_out(clip_gb)}|"
            f"wf={updated.w_flotation}|ws={updated.w_slip}|wb={updated.w_bias}"
        )
        return RankStepResult(
            old_version=old_ver,
            new_version=target_ver,
            step_index=step_idx_used,
            applied_items=total_items,
            effective_lr=_fmt_out(eff_lr),
            raw_grad_norm=_fmt_out(raw_norm),
            clipped_grad_norm=_fmt_out(clipped_norm),
            was_clipped=was_clipped,
            mean_huber_loss=_fmt_out(mean_loss),
            mean_grad_flotation=_fmt_out(clip_gf),
            mean_grad_slip=_fmt_out(clip_gs),
            mean_grad_bias=_fmt_out(clip_gb),
            updated_weights=updated,
            step_digest=hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:24],
        )

    def rollback_to_version(
        self,
        target_version: int,
        restored_weights: RankingWeights,
        restored_step_index: int | None = None,
    ) -> int:
        """Atomically wipe all staged buffers and restore weights to target_version."""
        wiped = len(self._staged)
        self._staged.clear()
        self._active_version = int(target_version)
        self._weights = RankingWeights(
            version_epoch=int(target_version),
            w_flotation=restored_weights.w_flotation,
            w_slip=restored_weights.w_slip,
            w_bias=restored_weights.w_bias,
            top_k=restored_weights.top_k,
        )
        if restored_step_index is not None:
            self._step_index = max(0, int(restored_step_index))
        else:
            self._step_index = max(0, int(target_version))
        return wiped

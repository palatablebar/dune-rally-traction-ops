"""Unit tests for traction_rank_step Huber gradients, clipping, and rollback wipe."""

from __future__ import annotations

from decimal import Decimal
import unittest

from dune_rally_traction.dune_shard_reduce import KitRankEntry, RankingWeights
from dune_rally_traction.traction_rank_step import (
    StepConfig,
    TractionRankStepService,
    huber_loss_and_deriv,
)


def _entry(seq: int, zf: str, zs: str, residual: str) -> KitRankEntry:
    return KitRankEntry(
        rank=seq,
        stage_sector="erg",
        kit_sku=f"kit_{seq}",
        req_seq=seq,
        candidate_key=f"erg|kit_{seq}|{seq}",
        shard_id=seq % 4,
        score="1.0",
        residual=residual,
        telemetry_label="0.5",
        z_flotation=zf,
        z_slip=zs,
    )


class TestTractionRankStep(unittest.TestCase):
    """Tests Huber loss regimes, micro-batch invariance, clipping, and fencing."""

    def test_huber_quadratic_and_linear_regimes(self) -> None:
        delta = Decimal("1.25")
        loss_q, deriv_q = huber_loss_and_deriv(Decimal("0.8"), delta)
        self.assertEqual(loss_q, Decimal("0.32"))
        self.assertEqual(deriv_q, Decimal("0.8"))

        loss_l, deriv_l = huber_loss_and_deriv(Decimal("-3.0"), delta)
        self.assertEqual(deriv_l, Decimal("-1.25"))
        self.assertGreater(loss_l, Decimal("2.0"))

    def test_micro_batch_staging_matches_full_batch_step_identically(self) -> None:
        entries = [
            _entry(1, "0.9", "-0.4", "0.5"),
            _entry(2, "-0.6", "1.1", "-1.8"),
            _entry(3, "1.3", "0.2", "2.1"),
            _entry(4, "-0.2", "-0.9", "-0.3"),
        ]
        cfg = StepConfig(huber_delta="1.25", base_lr="0.1", decay_rate="0.05", max_grad_norm="5.0")
        w0 = RankingWeights(version_epoch=0, w_flotation="0.6", w_slip="0.4", w_bias="0.1")

        full = TractionRankStepService(w0, cfg)
        full.stage_entries("all", entries, expected_version=0)
        res_full = full.apply_staged_step(expected_version=0)

        micro = TractionRankStepService(w0, cfg)
        for idx, item in enumerate(entries):
            micro.stage_entries(f"item_{idx}", [item], expected_version=0)
        res_micro = micro.apply_staged_step(expected_version=0)

        self.assertEqual(res_full.step_digest, res_micro.step_digest)
        self.assertEqual(res_full.updated_weights, res_micro.updated_weights)

    def test_l2_gradient_norm_clipping_enforced(self) -> None:
        entries = [_entry(1, "8.0", "6.0", "5.0")]
        cfg = StepConfig(huber_delta="2.0", base_lr="0.1", max_grad_norm="1.0")
        svc = TractionRankStepService(RankingWeights(version_epoch=0), cfg)
        svc.stage_entries("big", entries, expected_version=0)
        res = svc.apply_staged_step(expected_version=0)
        self.assertTrue(res.was_clipped)
        self.assertEqual(res.clipped_grad_norm, "1")
        self.assertGreater(Decimal(res.raw_grad_norm), Decimal("1"))

    def test_stage_decay_learning_rate_decreases_monotonically(self) -> None:
        svc = TractionRankStepService(
            RankingWeights(version_epoch=0),
            StepConfig(base_lr="0.10", decay_rate="0.25"),
        )
        lr0 = svc.compute_effective_lr(0)
        lr1 = svc.compute_effective_lr(1)
        lr4 = svc.compute_effective_lr(4)
        self.assertEqual(lr0, Decimal("0.10"))
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr4)

    def test_stale_version_fencing_blocks_stage_and_apply(self) -> None:
        svc = TractionRankStepService(RankingWeights(version_epoch=2))
        with self.assertRaises(ValueError):
            svc.stage_entries("old", [_entry(1, "0.1", "0.2", "0.3")], expected_version=1)
        svc.stage_entries("ok", [_entry(1, "0.1", "0.2", "0.3")], expected_version=2)
        with self.assertRaises(ValueError):
            svc.apply_staged_step(expected_version=1)

    def test_rollback_atomically_wipes_staged_buffers_and_restores_weights(self) -> None:
        w0 = RankingWeights(version_epoch=0, w_flotation="0.62", w_slip="0.38", w_bias="0.10")
        svc = TractionRankStepService(w0)
        svc.stage_entries("b1", [_entry(1, "1.0", "0.5", "0.7")], expected_version=0)
        svc.apply_staged_step(expected_version=0)
        svc.stage_entries("dirty_v1", [_entry(2, "2.0", "-1.0", "1.4")], expected_version=1)
        self.assertEqual(svc.staged_count, 1)

        wiped = svc.rollback_to_version(0, w0)
        self.assertEqual(wiped, 1)
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.active_version, 0)
        self.assertEqual(svc.current_weights, w0)


if __name__ == "__main__":
    unittest.main()

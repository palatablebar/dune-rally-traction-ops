"""Unit tests for bogdown_drift_gate softmax stability, drift detection, and quarantine."""

from __future__ import annotations

from decimal import Decimal
import unittest

from dune_rally_traction.bogdown_drift_gate import (
    BogdownDriftGateService,
    DriftPolicy,
    safe_shifted_softmax,
)
from dune_rally_traction.dune_shard_reduce import ShardReductionNode
from dune_rally_traction.sand_slip_norm import NormalizedCandidate, SectorNormStats


def _stats(sector: str, mean_slip: str, mean_flot: str = "10.0") -> SectorNormStats:
    return SectorNormStats(
        stage_sector=sector,
        version_epoch=0,
        sample_count=4,
        anchor_flotation=mean_flot,
        anchor_slip=mean_slip,
        mean_flotation=mean_flot,
        std_flotation="1.0",
        mean_slip=mean_slip,
        std_slip="1.0",
        zero_var_flotation=False,
        zero_var_slip=False,
    )


def _nc(shard: int, zf: str, zs: str, seq: int = 1) -> NormalizedCandidate:
    return NormalizedCandidate(
        stage_sector="fesh_fesh_basin",
        kit_sku=f"k{seq}",
        req_seq=seq,
        candidate_key=f"fesh_fesh_basin|k{seq}|{seq}",
        shard_id=shard,
        z_flotation=zf,
        z_slip=zs,
        flotation_raw="10",
        slip_raw="5",
        telemetry_label="0.5",
        version_epoch=0,
    )


class TestBogdownDriftGate(unittest.TestCase):
    """Tests extreme-logit softmax safety, bogdown drift detection, and quarantine."""

    def test_safe_shifted_softmax_handles_extreme_positive_and_negative_logits(self) -> None:
        pos = safe_shifted_softmax(
            {"sec_a": Decimal("10000"), "sec_b": Decimal("9999"), "sec_c": Decimal("9995")}
        )
        neg = safe_shifted_softmax(
            {"sec_a": Decimal("-10000"), "sec_b": Decimal("-10001"), "sec_c": Decimal("-10005")}
        )
        self.assertEqual(pos, neg)
        total = sum(Decimal(v) for v in pos.values())
        self.assertAlmostEqual(float(total), 1.0, places=10)

    def test_bogdown_drift_detected_when_slip_shift_exceeds_policy(self) -> None:
        svc = BogdownDriftGateService(DriftPolicy(max_slip_shift="1.50"), version_epoch=0)
        svc.commit_baseline(1, {"fesh_fesh_basin": _stats("fesh_fesh_basin", "8.0")})
        node = ShardReductionNode(0, 2, "1.6", "0.2", "0.9")
        dec = svc.evaluate(
            1,
            {"fesh_fesh_basin": _stats("fesh_fesh_basin", "5.2")},
            [_nc(0, "0.4", "0.5", 1)],
            [node],
        )
        self.assertTrue(dec.drift_detected)
        self.assertEqual(dec.drifted_sectors, ("fesh_fesh_basin",))
        self.assertGreater(Decimal(dec.drift_magnitude), Decimal("1.50"))

    def test_outlier_shard_quarantined_on_z_spike_or_score_floor(self) -> None:
        svc = BogdownDriftGateService(
            DriftPolicy(max_outlier_z="3.0", quarantine_score_floor="-10.0"),
            version_epoch=0,
        )
        nodes = [
            ShardReductionNode(0, 2, "1.2", "0.1", "0.7"),
            ShardReductionNode(1, 2, "0.8", "0.2", "0.5"),
            ShardReductionNode(2, 2, "-30.0", "-31.0", "-12.0"),
        ]
        cands = [_nc(0, "0.5", "0.3", 1), _nc(1, "4.8", "0.2", 2), _nc(2, "0.1", "0.1", 3)]
        dec = svc.evaluate(0, {"fesh_fesh_basin": _stats("fesh_fesh_basin", "6.0")}, cands, nodes)
        self.assertEqual(dec.quarantined_shards, (1, 2))
        reasons = {s.shard_id: s.reason for s in dec.shard_statuses}
        self.assertEqual(reasons[0], "healthy")
        self.assertEqual(reasons[1], "outlier_z_breach")
        self.assertEqual(reasons[2], "bogdown_score_floor")

    def test_stale_version_rejected_by_drift_gate(self) -> None:
        svc = BogdownDriftGateService(DriftPolicy(), version_epoch=3)
        with self.assertRaises(ValueError):
            svc.evaluate(2, {}, [], [])

    def test_fence_and_reset_clears_quarantines_and_restores_baseline(self) -> None:
        svc = BogdownDriftGateService(DriftPolicy(max_outlier_z="1.0"), version_epoch=1)
        node = ShardReductionNode(0, 1, "0.5", "0.1", "0.5")
        svc.evaluate(1, {"fesh_fesh_basin": _stats("fesh_fesh_basin", "6.0")}, [_nc(0, "2.5", "0.1")], [node])
        self.assertEqual(svc.quarantined_shards, (0,))

        svc.fence_and_reset(0, {"erg_chebbi_north": "9.5"})
        self.assertEqual(svc.active_version, 0)
        self.assertEqual(svc.quarantined_shards, ())
        self.assertEqual(svc.baseline_sector_means, {"erg_chebbi_north": "9.5"})

    def test_invalid_policy_and_empty_softmax_handled(self) -> None:
        self.assertEqual(safe_shifted_softmax({}), {})
        with self.assertRaises(ValueError):
            DriftPolicy(softmax_temperature="0").validate()


if __name__ == "__main__":
    unittest.main()

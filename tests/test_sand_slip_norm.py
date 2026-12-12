"""Unit tests for sand_slip_norm anchor-shifted offset-invariant normalization."""

from __future__ import annotations

from decimal import Decimal
import unittest

from dune_rally_traction.gear_cand_intake import SanitizedCandidate
from dune_rally_traction.sand_slip_norm import (
    SandSlipNormService,
    merge_sector_moments,
)


def _san(
    sector: str,
    sku: str,
    seq: int,
    flotation: str,
    slip: str,
    shard: int = 0,
) -> SanitizedCandidate:
    return SanitizedCandidate(
        stage_sector=sector,
        kit_sku=sku,
        req_seq=seq,
        candidate_key=f"{sector}|{sku}|{seq}",
        shard_id=shard,
        tire_psi="14",
        sand_shear_kpa="25",
        axle_load_kg="2100",
        cleat_depth_mm="20",
        sand_temp_c="40",
        observed_ts=1735689000,
        telemetry_label="0.8",
        flotation_raw=flotation,
        slip_raw=slip,
    )


class TestSandSlipNorm(unittest.TestCase):
    """Tests anchor shift invariance, batch-split parity, and zero/empty guards."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_vals = [("1.25", "2.10"), ("1.75", "2.90"), ("2.50", "3.40"), ("3.10", "4.20")]
        base_items = [
            _san("erg_a", f"k{i}", i, f, s) for i, (f, s) in enumerate(base_vals, start=1)
        ]
        offset = Decimal("1000000000000")
        shifted_items = [
            _san(
                "erg_a",
                f"k{i}",
                i,
                format(Decimal(f) + offset, "f"),
                format(Decimal(s) + offset, "f"),
            )
            for i, (f, s) in enumerate(base_vals, start=1)
        ]
        s1 = SandSlipNormService(0).normalize_batches([base_items], version_epoch=0)
        s2 = SandSlipNormService(0).normalize_batches([shifted_items], version_epoch=0)
        self.assertEqual(s1.global_digest, s2.global_digest)
        self.assertEqual(
            s1.sector_stats["erg_a"].std_flotation,
            s2.sector_stats["erg_a"].std_flotation,
        )

    def test_single_micro_full_and_reversed_batches_exact_match(self) -> None:
        items = [
            _san("erg_a", f"k{i}", i, str(10.0 + i * 0.7), str(5.0 + i * 1.1))
            for i in range(1, 9)
        ]
        full = SandSlipNormService(0).normalize_batches([items], version_epoch=0)
        single = SandSlipNormService(0).normalize_batches([[x] for x in items], version_epoch=0)
        micro = SandSlipNormService(0).normalize_batches(
            [items[:3], items[3:6], items[6:]], version_epoch=0
        )
        rev = SandSlipNormService(0).normalize_batches(
            [list(reversed(items[4:])), list(reversed(items[:4]))], version_epoch=0
        )
        self.assertEqual(full.global_digest, single.global_digest)
        self.assertEqual(full.global_digest, micro.global_digest)
        self.assertEqual(full.global_digest, rev.global_digest)

    def test_zero_variance_sector_guarded_without_nan(self) -> None:
        items = [_san("flat_pan", f"k{i}", i, "18.5", "7.25") for i in range(1, 5)]
        snap = SandSlipNormService(0).normalize_batches([items], version_epoch=0)
        st = snap.sector_stats["flat_pan"]
        self.assertTrue(st.zero_var_flotation)
        self.assertTrue(st.zero_var_slip)
        self.assertEqual(st.std_flotation, "0")
        for cand in snap.normalized:
            self.assertEqual(cand.z_flotation, "0")
            self.assertEqual(cand.z_slip, "0")

    def test_empty_sector_and_single_sample_safe_guard(self) -> None:
        svc = SandSlipNormService(version_epoch=2)
        empty_st = svc.finalize_sector_stats("empty_erg", None, version_epoch=2)
        self.assertTrue(empty_st.empty_sector)
        self.assertEqual(empty_st.sample_count, 0)
        self.assertEqual(empty_st.mean_flotation, "0")

        one_snap = svc.normalize_batches([[_san("solo_erg", "k1", 1, "12.0", "4.0")]])
        self.assertTrue(one_snap.sector_stats["solo_erg"].zero_var_flotation)
        self.assertEqual(one_snap.normalized[0].z_slip, "0")

    def test_merge_sector_moments_rejects_mismatched_sectors(self) -> None:
        svc = SandSlipNormService(0)
        m1 = svc.build_partial_moments([_san("sec_a", "k1", 1, "10", "5")])["sec_a"]
        m2 = svc.build_partial_moments([_san("sec_b", "k2", 2, "12", "6")])["sec_b"]
        with self.assertRaises(ValueError):
            merge_sector_moments([m1, m2])

    def test_reset_for_version_clears_cached_sector_means(self) -> None:
        svc = SandSlipNormService(version_epoch=1)
        svc.normalize_batches([[_san("erg_a", "k1", 1, "10", "5"), _san("erg_a", "k2", 2, "14", "9")]])
        self.assertIn("erg_a", svc.cached_sector_means())
        svc.reset_for_version(0)
        self.assertEqual(svc.version_epoch, 0)
        self.assertEqual(svc.cached_sector_means(), {})


if __name__ == "__main__":
    unittest.main()

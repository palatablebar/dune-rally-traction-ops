"""Unit tests for gear_cand_intake causal filtering, isolation, and sharding."""

from __future__ import annotations

import math
import unittest

from dune_rally_traction.gear_cand_intake import (
    DuneKitCandidate,
    GearCandIntakeService,
    IntakePolicy,
    assign_shard_id,
)


def _cand(
    sector: str = "erg_chebbi_north",
    sku: str = "psi14_cleat22_kevlar",
    seq: int = 1,
    psi: float = 14.0,
    shear: float = 28.0,
    load: float = 2200.0,
    cleat: float = 22.0,
    temp: float = 42.0,
    ts: int = 1735689000,
    label: float = 1.2,
    is_padded: bool = False,
    slot_damaged: bool = False,
) -> DuneKitCandidate:
    return DuneKitCandidate(
        stage_sector=sector,
        kit_sku=sku,
        req_seq=seq,
        tire_psi=psi,
        sand_shear_kpa=shear,
        axle_load_kg=load,
        cleat_depth_mm=cleat,
        sand_temp_c=temp,
        observed_ts=ts,
        telemetry_label=label,
        is_padded=is_padded,
        slot_damaged=slot_damaged,
    )


class TestGearCandIntake(unittest.TestCase):
    """Tests candidate telemetry validation, causal cutoff, and canonical sharding."""

    def setUp(self) -> None:
        self.svc = GearCandIntakeService(
            IntakePolicy(stage_brief_cutoff_ts=1735689600, shard_count=4)
        )

    def test_padding_and_damaged_slots_isolated(self) -> None:
        items = [
            _cand(seq=1),
            _cand(seq=2, is_padded=True, psi=999.0),
            _cand(seq=3, slot_damaged=True, shear=-50.0),
        ]
        rep = self.svc.ingest(items)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_padding, 2)
        self.assertEqual(rep.accepted[0].req_seq, 1)

    def test_non_finite_values_rejected(self) -> None:
        items = [
            _cand(seq=1, psi=math.nan),
            _cand(seq=2, shear=math.inf),
            _cand(seq=3, label=-math.inf),
            _cand(seq=4),
        ]
        rep = self.svc.ingest(items)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_non_finite, 3)
        self.assertEqual(rep.accepted[0].req_seq, 4)

    def test_causal_stage_brief_cutoff_blocks_future_leak(self) -> None:
        items = [
            _cand(seq=1, ts=1735689600),
            _cand(seq=2, ts=1735689601),
            _cand(seq=3, ts=1735699999),
        ]
        rep = self.svc.ingest(items)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_future_leak, 2)
        self.assertEqual(rep.accepted[0].observed_ts, 1735689600)

    def test_physical_bounds_and_duplicate_keys_filtered(self) -> None:
        items = [
            _cand(seq=1, psi=4.0),
            _cand(seq=2, load=6000.0),
            _cand(seq=3, cleat=-2.0),
            _cand(seq=4, psi=15.0),
            _cand(seq=4, psi=18.0),
        ]
        rep = self.svc.ingest(items)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_out_of_range, 3)
        self.assertEqual(rep.dropped_duplicate_key, 1)

    def test_order_invariant_canonical_digest_and_sorting(self) -> None:
        a = _cand(sector="s_b", sku="k2", seq=2)
        b = _cand(sector="s_a", sku="k1", seq=1)
        c = _cand(sector="s_a", sku="k1", seq=3)
        rep1 = self.svc.ingest([a, b, c])
        rep2 = self.svc.ingest([c, a, b])
        self.assertEqual(rep1.canonical_digest, rep2.canonical_digest)
        self.assertEqual(
            [x.sort_tuple() for x in rep1.accepted],
            [("s_a", "k1", 1), ("s_a", "k1", 3), ("s_b", "k2", 2)],
        )

    def test_deterministic_shard_assignment_and_partitioning(self) -> None:
        items = [_cand(sector="erg", sku=f"sku_{i}", seq=i) for i in range(1, 13)]
        rep = self.svc.ingest(items)
        parts = self.svc.partition_by_shard(rep.accepted)
        self.assertEqual(sorted(parts.keys()), [0, 1, 2, 3])
        total = sum(len(v) for v in parts.values())
        self.assertEqual(total, 12)
        for item in rep.accepted:
            expected_sid = assign_shard_id(item.stage_sector, item.kit_sku, item.req_seq, 4)
            self.assertEqual(item.shard_id, expected_sid)


if __name__ == "__main__":
    unittest.main()

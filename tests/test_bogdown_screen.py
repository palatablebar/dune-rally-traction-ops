"""Tests for candidate-level bogdown screening, ratio caps, and rollback reconciliation."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import unittest

from dune_rally_traction.bogdown_drift_gate import (
    BogdownDriftGateService,
    DriftPolicy,
)
from dune_rally_traction.dune_shard_reduce import DuneShardReduceService, RankingWeights
from dune_rally_traction.gear_cand_intake import (
    DuneKitCandidate,
    GearCandIntakeService,
    IntakePolicy,
)
from dune_rally_traction.pipeline import DuneRallyPipeline
from dune_rally_traction.sand_slip_norm import SandSlipNormService
from dune_rally_traction.traction_parity_probe import generate_rally_candidates
from dune_rally_traction.traction_parity_probe.service import SECTORS
from dune_rally_traction.traction_rank_step import StepConfig, TractionRankStepService

CUTOFF = 1735689600
WEIGHTS = RankingWeights(version_epoch=0)


def _offenders(count: int, seq0: int = 500, psi: float = 40.0) -> list[DuneKitCandidate]:
    """High-PSI low-flotation combos that physically sink into soft sand."""
    return [
        DuneKitCandidate(
            stage_sector=SECTORS[i % len(SECTORS)],
            kit_sku=f"psi{int(psi)}_bogdown_{i}",
            req_seq=seq0 + i,
            tire_psi=psi,
            sand_shear_kpa=12.0,
            axle_load_kg=3000.0,
            cleat_depth_mm=8.0,
            sand_temp_c=58.0,
            observed_ts=CUTOFF - 60,
            telemetry_label=-1.5,
        )
        for i in range(count)
    ]


def _screen(items, sharded: bool = False, policy: DriftPolicy | None = None):
    intake = GearCandIntakeService(IntakePolicy())
    accepted = intake.ingest(items).accepted
    if sharded:
        batches = [list(v) for v in intake.partition_by_shard(accepted).values() if v]
    else:
        batches = [list(accepted)]
    snap = SandSlipNormService(0).normalize_batches(batches, version_epoch=0)
    reducer = DuneShardReduceService()
    nodes, _ = reducer.reduce_all(snap.normalized, WEIGHTS)
    gate = BogdownDriftGateService(policy or DriftPolicy(), version_epoch=0)
    dec = gate.evaluate(0, snap.sector_stats, snap.normalized, nodes)
    board = reducer.merge_shard_nodes(
        nodes,
        WEIGHTS,
        quarantined_shards=set(dec.quarantined_shards),
        quarantined_keys=set(dec.quarantined_candidate_keys),
    )
    return accepted, snap, nodes, dec, board


class TestCandidateBogdownScreen(unittest.TestCase):
    """Candidate-level screen: high-PSI offenders isolated, pool never drained."""

    def test_high_psi_offenders_quarantined_low_psi_kept(self) -> None:
        good = list(generate_rally_candidates(count=12, seed=1553, cutoff_ts=CUTOFF))
        bad = _offenders(3)
        _, _, _, dec, board = _screen(good + bad)
        self.assertEqual(len(dec.quarantined_candidates), 3)
        self.assertEqual(
            {r.reason for r in dec.quarantined_candidates}, {"bogdown_flotation_floor"}
        )
        bad_keys = {c.candidate_key for c in GearCandIntakeService(IntakePolicy()).ingest(bad).accepted}
        self.assertEqual(set(dec.quarantined_candidate_keys), bad_keys)
        self.assertEqual(board.total_scored, 12)
        self.assertFalse(bad_keys & {e.candidate_key for e in board.all_entries})
        self.assertEqual(len(board.top_k_entries), 5)

    def test_sharded_board_matches_whole_batch_under_screen(self) -> None:
        good = list(generate_rally_candidates(count=12, seed=1553, cutoff_ts=CUTOFF))
        mixed = good + _offenders(3)
        _, _, _, dec_full, board_full = _screen(mixed)
        _, _, _, dec_shard, board_shard = _screen(mixed, sharded=True)
        self.assertEqual(
            dec_full.quarantined_candidate_keys, dec_shard.quarantined_candidate_keys
        )
        self.assertEqual(board_full.board_digest, board_shard.board_digest)
        self.assertEqual(board_full.top_k_entries, board_shard.top_k_entries)

    def test_ratio_cap_bounds_quarantine_and_never_halts_batch(self) -> None:
        good = list(generate_rally_candidates(count=4, seed=977, cutoff_ts=CUTOFF))
        mixed = good + _offenders(8, seq0=600, psi=41.0)
        accepted, _, _, dec, board = _screen(mixed)
        cap = int(len(accepted) * 0.5)
        self.assertEqual(len(dec.quarantined_candidates), cap)
        self.assertEqual(board.total_scored, len(accepted) - cap)
        self.assertGreater(board.total_scored, 0)

    def test_uniformly_bad_batch_capped_not_halted(self) -> None:
        _, _, _, dec, board = _screen(_offenders(10, seq0=700, psi=42.0))
        self.assertEqual(len(dec.quarantined_candidates), 5)
        self.assertEqual(board.total_scored, 5)

    def test_z_outlier_rule_catches_extreme_relative_sinkers(self) -> None:
        from dune_rally_traction.sand_slip_norm import NormalizedCandidate

        def nc(seq: int, zf: str, flot: str) -> NormalizedCandidate:
            return NormalizedCandidate(
                stage_sector="fesh_fesh_basin", kit_sku=f"k{seq}", req_seq=seq,
                candidate_key=f"fesh_fesh_basin|k{seq}|{seq}", shard_id=0,
                z_flotation=zf, z_slip="0.1", flotation_raw=flot, slip_raw="5",
                telemetry_label="0.5", version_epoch=0,
            )

        # z_f = -3.5 breaches the directional candidate rule (3.0) but not the
        # shard-level abs-z gate (4.5), so the shard survives and only the
        # sinking candidate is screened out.
        cands = [nc(i, "0.2", "30") for i in range(1, 5)] + [nc(9, "-3.5", "28")]
        reducer = DuneShardReduceService()
        nodes, _ = reducer.reduce_all(cands, WEIGHTS)
        gate = BogdownDriftGateService(DriftPolicy(), version_epoch=0)
        dec = gate.evaluate(0, {}, cands, nodes)
        self.assertEqual(dec.quarantined_shards, ())
        self.assertEqual(dec.quarantined_candidate_keys, ("fesh_fesh_basin|k9|9",))
        rec = dec.quarantined_candidates[0]
        self.assertEqual(rec.reason, "bogdown_low_flotation_z")
        self.assertEqual(rec.flotation_raw, "28")

    def test_fence_and_reset_clears_candidate_quarantine(self) -> None:
        intake = GearCandIntakeService(IntakePolicy())
        mixed = list(generate_rally_candidates(count=6, seed=41, cutoff_ts=CUTOFF)) + _offenders(2)
        accepted = intake.ingest(mixed).accepted
        snap = SandSlipNormService(1).normalize_batches([list(accepted)], version_epoch=1)
        reducer = DuneShardReduceService()
        nodes, _ = reducer.reduce_all(snap.normalized, RankingWeights(version_epoch=1))
        gate = BogdownDriftGateService(DriftPolicy(), version_epoch=1)
        dec = gate.evaluate(1, snap.sector_stats, snap.normalized, nodes)
        self.assertEqual(len(dec.quarantined_candidates), 2)
        self.assertEqual(len(gate.quarantined_candidates), 2)

        gate.fence_and_reset(0, {"erg_chebbi_north": "9.5"})
        self.assertEqual(gate.active_version, 0)
        self.assertEqual(gate.quarantined_candidates, ())
        self.assertEqual(gate.quarantined_candidate_keys, ())
        self.assertEqual(gate.baseline_sector_means, {"erg_chebbi_north": "9.5"})

    def test_policy_validation_rejects_bad_screen_knobs(self) -> None:
        with self.assertRaises(ValueError):
            DriftPolicy(candidate_bogdown_z="0").validate()
        with self.assertRaises(ValueError):
            DriftPolicy(candidate_flotation_floor="abc").validate()


class TestScreenParityEdgeConditions(unittest.TestCase):
    """Sharded==whole under temp offset, constant axle load, and zero variance."""

    def test_constant_axle_load_sharded_matches_whole(self) -> None:
        rng_items = []
        base = list(generate_rally_candidates(count=12, seed=5150, cutoff_ts=CUTOFF))
        for item in base:
            rng_items.append(replace(item, axle_load_kg=2400.0))
        mixed = rng_items + _offenders(3)
        _, _, _, dec_f, board_f = _screen(mixed)
        _, _, _, dec_s, board_s = _screen(mixed, sharded=True)
        self.assertEqual(dec_f.quarantined_candidate_keys, dec_s.quarantined_candidate_keys)
        self.assertEqual(board_f.board_digest, board_s.board_digest)
        self.assertEqual(len(dec_f.quarantined_candidates), 3)

    def test_large_temp_offset_sharded_matches_whole(self) -> None:
        intake = GearCandIntakeService(IntakePolicy())
        mixed = list(generate_rally_candidates(count=12, seed=606, cutoff_ts=CUTOFF)) + _offenders(3)
        accepted = intake.ingest(mixed).accepted
        offset = Decimal("1000000000")
        shifted = [
            replace(
                c,
                sand_temp_c=format(Decimal(c.sand_temp_c) + offset, "f"),
                flotation_raw=format(Decimal(c.flotation_raw) + offset * Decimal("0.0025"), "f"),
                slip_raw=format(Decimal(c.slip_raw) - offset * Decimal("0.015"), "f"),
            )
            for c in accepted
        ]

        def run(items, sharded: bool):
            batches = (
                [list(v) for v in intake.partition_by_shard(items).values() if v]
                if sharded
                else [list(items)]
            )
            snap = SandSlipNormService(0).normalize_batches(batches, version_epoch=0)
            reducer = DuneShardReduceService()
            nodes, _ = reducer.reduce_all(snap.normalized, WEIGHTS)
            gate = BogdownDriftGateService(DriftPolicy(), version_epoch=0)
            dec = gate.evaluate(0, snap.sector_stats, snap.normalized, nodes)
            board = reducer.merge_shard_nodes(
                nodes, WEIGHTS,
                quarantined_shards=set(dec.quarantined_shards),
                quarantined_keys=set(dec.quarantined_candidate_keys),
            )
            return dec, board

        dec_f, board_f = run(shifted, False)
        dec_s, board_s = run(shifted, True)
        self.assertEqual(dec_f.quarantined_candidate_keys, dec_s.quarantined_candidate_keys)
        self.assertEqual(board_f.board_digest, board_s.board_digest)

    def test_zero_variance_batch_no_quarantine_stable_board(self) -> None:
        items = [
            DuneKitCandidate(
                stage_sector="flat_pan", kit_sku=f"uniform_{i}", req_seq=i,
                tire_psi=16.0, sand_shear_kpa=30.0, axle_load_kg=2400.0,
                cleat_depth_mm=20.0, sand_temp_c=45.0, observed_ts=CUTOFF - 10,
                telemetry_label=0.9,
            )
            for i in range(1, 9)
        ]
        _, _, _, dec_f, board_f = _screen(items)
        _, _, _, dec_s, board_s = _screen(items, sharded=True)
        self.assertEqual(dec_f.quarantined_candidates, ())
        self.assertEqual(board_f.total_scored, 8)
        self.assertEqual(board_f.board_digest, board_s.board_digest)


class TestPipelineBogdownProtection(unittest.TestCase):
    """End-to-end: bad high-PSI plans cannot skew weights; rollback reconciles."""

    def setUp(self) -> None:
        self.pipeline = DuneRallyPipeline(db_path=":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def _mixed_batch(self):
        good = list(generate_rally_candidates(count=12, seed=1553, cutoff_ts=CUTOFF))
        return good + _offenders(3)

    def test_quarantined_offenders_do_not_move_weights_and_leave_evidence(self) -> None:
        res = self.pipeline.rank_and_commit("soft_sand_stage", self._mixed_batch())
        self.assertEqual(res["commit"]["status"], "committed")
        q_keys = {r["candidate_key"] for r in res["drift"]["quarantined_candidates"]}
        self.assertEqual(len(q_keys), 3)
        self.assertTrue(all("bogdown" in k for k in q_keys))
        self.assertEqual(res["board"]["total_scored"], 12)
        self.assertEqual(res["step"]["applied_items"], 12)

        # Independent reference: gradients staged from kept entries only.
        accepted, snap, nodes, dec, board = _screen(self._mixed_batch())
        ref_stepper = TractionRankStepService(WEIGHTS, StepConfig())
        ref_stepper.stage_entries("ref", board.all_entries, 0)
        ref_res = ref_stepper.apply_staged_step(0)
        self.assertEqual(res["step"]["step_digest"], ref_res.step_digest)
        self.assertEqual(res["step"]["updated_weights"]["w_flotation"], ref_res.updated_weights.w_flotation)

        # Threat is real: unscreened staging would have produced different weights.
        all_entries = [e for n in nodes for e in n.entries]
        dirty_stepper = TractionRankStepService(WEIGHTS, StepConfig())
        dirty_stepper.stage_entries("dirty", all_entries, 0)
        self.assertNotEqual(dirty_stepper.apply_staged_step(0).step_digest, ref_res.step_digest)

        state = self.pipeline.inspect_state()
        self.assertEqual(len(state["quarantined_candidates"]), 3)
        self.assertEqual(
            {r["candidate_key"] for r in state["quarantined_candidates"]}, q_keys
        )

    def test_rollback_reconciliation_reproduces_identical_outcome(self) -> None:
        clean = list(generate_rally_candidates(count=12, seed=1522, cutoff_ts=CUTOFF))
        mixed = self._mixed_batch()
        res_a = self.pipeline.rank_and_commit("stage_a", clean)
        res_b = self.pipeline.rank_and_commit("stage_b", mixed)
        digest_b = res_b["board"]["board_digest"]
        weights_b = res_b["step"]["updated_weights"]
        q_b = [r["candidate_key"] for r in res_b["drift"]["quarantined_candidates"]]

        rb = self.pipeline.rollback_version(res_a["commit"]["version_epoch"])
        self.assertEqual(rb["rollback"]["restored_version"], 1)
        self.assertTrue(rb["fenced_modules"]["quarantined_shards_cleared"])
        state = self.pipeline.inspect_state()
        self.assertEqual(state["quarantined_candidates"], [])
        self.assertEqual(state["active_version"], 1)

        res_retry = self.pipeline.rank_and_commit("stage_b_retry", mixed)
        self.assertEqual(res_retry["commit"]["status"], "committed")
        self.assertEqual(res_retry["board"]["board_digest"], digest_b)
        self.assertEqual(
            [r["candidate_key"] for r in res_retry["drift"]["quarantined_candidates"]], q_b
        )
        for key in ("w_flotation", "w_slip", "w_bias"):
            self.assertEqual(res_retry["step"]["updated_weights"][key], weights_b[key])

    def test_constant_axle_load_batch_commits_through_pipeline(self) -> None:
        base = list(generate_rally_candidates(count=12, seed=5150, cutoff_ts=CUTOFF))
        mixed = [replace(item, axle_load_kg=2400.0) for item in base] + _offenders(3)
        res = self.pipeline.rank_and_commit("const_axle", mixed)
        self.assertEqual(res["commit"]["status"], "committed")
        self.assertEqual(len(res["drift"]["quarantined_candidates"]), 3)
        self.assertEqual(res["board"]["total_scored"], 12)


class TestSelectionPerformanceEnvelope(unittest.TestCase):
    """1000-set selection stays within the existing latency/memory envelope."""

    def test_bench_1000_items_within_existing_limits(self) -> None:
        probe_pipeline = DuneRallyPipeline(db_path=":memory:")
        try:
            metrics = probe_pipeline.run_benchmark(items=1000, batches=10)
        finally:
            probe_pipeline.close()
        self.assertEqual(metrics["items"], 1000)
        self.assertTrue(metrics["linear_memory_ok"])
        self.assertLess(metrics["memory_bytes_per_item"], 4096.0)
        self.assertLess(metrics["peak_memory_kib"], 6000.0)
        self.assertLess(metrics["elapsed_ms"], 30000.0)
        self.assertLess(metrics["p95_batch_ms"], 10000.0)


if __name__ == "__main__":
    unittest.main()

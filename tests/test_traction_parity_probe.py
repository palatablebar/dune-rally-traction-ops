"""Unit tests for traction_parity_probe six-mode parity, fault replay, and bench."""

from __future__ import annotations

import unittest

from dune_rally_traction.traction_parity_probe import (
    TractionParityProbeService,
    generate_rally_candidates,
)


class TestTractionParityProbe(unittest.TestCase):
    """Tests deterministic synthetic generation, 6-mode parity, fault replay, and bench."""

    def setUp(self) -> None:
        self.probe = TractionParityProbeService()

    def test_seeded_candidate_generator_is_deterministic(self) -> None:
        a = generate_rally_candidates(count=12, seed=1522)
        b = generate_rally_candidates(count=12, seed=1522)
        c = generate_rally_candidates(count=12, seed=1523)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 12)
        self.assertEqual([x.req_seq for x in a], list(range(1, 13)))

    def test_six_mode_parity_matches_bit_for_bit(self) -> None:
        report = self.probe.verify_six_mode_parity(seed=1522)
        self.assertTrue(report.all_match, msg=f"mismatches={report.mismatches}")
        self.assertEqual(report.mismatches, ())
        self.assertEqual(len(report.modes), 6)
        mode_names = [m.mode for m in report.modes]
        self.assertEqual(
            mode_names, ["single", "micro", "full", "shuffled", "sharded", "padded"]
        )
        ref = report.modes[0]
        self.assertEqual(report.reference_digest, ref.board_digest)
        for m in report.modes[1:]:
            self.assertEqual(m.board_digest, ref.board_digest)
            self.assertEqual(m.step_digest, ref.step_digest)
            self.assertEqual(m.total_score_sum, ref.total_score_sum)
            self.assertEqual(m.mean_score, ref.mean_score)
            self.assertEqual(m.top_k_skus, ref.top_k_skus)
            self.assertEqual(m.updated_w_flotation, ref.updated_w_flotation)
            self.assertEqual(m.updated_w_slip, ref.updated_w_slip)
            self.assertEqual(m.updated_w_bias, ref.updated_w_bias)

    def test_large_offset_invariance_reported_true(self) -> None:
        report = self.probe.verify_six_mode_parity(seed=99)
        self.assertTrue(report.offset_invariance_ok)
        self.assertTrue(report.all_match)

    def test_fault_replay_passes_all_five_resilience_checks(self) -> None:
        rep = self.probe.run_fault_replay(seed=1522)
        self.assertTrue(rep.all_passed)
        self.assertTrue(rep.parity_ok)
        self.assertTrue(rep.retraction_ok)
        self.assertTrue(rep.rollback_fencing_ok)
        self.assertTrue(rep.conflict_guard_ok)
        self.assertTrue(rep.quarantine_ok)
        self.assertIn("reference_digest", rep.details)
        self.assertIn("retracted_key", rep.details)
        self.assertTrue(len(rep.details["quarantined_shards"]) > 0)

    def test_memory_benchmark_reports_bounded_linear_memory(self) -> None:
        metrics = self.probe.run_memory_benchmark(items=60, batches=4, seed=1522)
        self.assertEqual(metrics.items, 60)
        self.assertEqual(metrics.batches, 4)
        self.assertGreater(metrics.elapsed_ms, 0.0)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertGreater(metrics.memory_bytes_per_item, 0.0)
        self.assertTrue(metrics.linear_memory_ok)

    def test_custom_candidate_subset_parity_audit(self) -> None:
        cands = generate_rally_candidates(count=9, seed=77)
        report = self.probe.verify_six_mode_parity(candidates=cands, seed=77)
        self.assertTrue(report.all_match)
        self.assertEqual(report.modes[0].total_scored, 9)
        self.assertEqual(len(report.modes[0].top_k_skus), 5)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for dune_shard_reduce pairwise decimal tree reducer and Top-K ranking."""

from __future__ import annotations

from decimal import Decimal
import unittest

from dune_rally_traction.dune_shard_reduce import (
    DuneShardReduceService,
    RankingWeights,
    pairwise_decimal_sum,
)
from dune_rally_traction.sand_slip_norm import NormalizedCandidate


def _norm(
    sector: str,
    sku: str,
    seq: int,
    shard: int,
    zf: str,
    zs: str,
    label: str = "0.5",
) -> NormalizedCandidate:
    return NormalizedCandidate(
        stage_sector=sector,
        kit_sku=sku,
        req_seq=seq,
        candidate_key=f"{sector}|{sku}|{seq}",
        shard_id=shard,
        z_flotation=zf,
        z_slip=zs,
        flotation_raw="10",
        slip_raw="5",
        telemetry_label=label,
        version_epoch=0,
    )


class TestDuneShardReduce(unittest.TestCase):
    """Tests pairwise tree summation, deterministic tie-breaking, and retraction."""

    def setUp(self) -> None:
        self.svc = DuneShardReduceService()
        self.weights = RankingWeights(
            version_epoch=0, w_flotation="0.6", w_slip="0.4", w_bias="0.1", top_k=3
        )

    def test_pairwise_decimal_sum_handles_empty_odd_and_large_lists(self) -> None:
        self.assertEqual(pairwise_decimal_sum([]), Decimal("0"))
        vals = [Decimal("0.1"), Decimal("0.2"), Decimal("0.3"), Decimal("0.4"), Decimal("0.5")]
        self.assertEqual(pairwise_decimal_sum(vals), Decimal("1.5"))

    def test_canonical_tie_breaking_deterministic_regardless_of_input_order(self) -> None:
        c1 = _norm("sec_b", "kit_a", 2, 0, "1.0", "1.0")
        c2 = _norm("sec_a", "kit_b", 1, 1, "1.0", "1.0")
        c3 = _norm("sec_a", "kit_a", 5, 2, "1.0", "1.0")
        _, b1 = self.svc.reduce_all([c1, c2, c3], self.weights)
        _, b2 = self.svc.reduce_all([c3, c1, c2], self.weights)
        self.assertEqual(b1.board_digest, b2.board_digest)
        self.assertEqual(
            [e.candidate_key for e in b1.top_k_entries],
            ["sec_a|kit_a|5", "sec_a|kit_b|1", "sec_b|kit_a|2"],
        )

    def test_shard_merge_matches_single_shard_reduction(self) -> None:
        cands = [
            _norm("erg", f"kit_{i}", i, i % 4, str(i * 0.25), str(1.5 - i * 0.1))
            for i in range(1, 11)
        ]
        _, multi_board = self.svc.reduce_all(cands, self.weights)
        single_shard_cands = [
            _norm("erg", f"kit_{i}", i, 0, str(i * 0.25), str(1.5 - i * 0.1))
            for i in range(1, 11)
        ]
        _, single_board = self.svc.reduce_all(single_shard_cands, self.weights)
        self.assertEqual(multi_board.total_score_sum, single_board.total_score_sum)
        self.assertEqual(multi_board.mean_score, single_board.mean_score)
        self.assertEqual(
            [e.candidate_key for e in multi_board.top_k_entries],
            [e.candidate_key for e in single_board.top_k_entries],
        )

    def test_quarantined_shard_excluded_from_global_board(self) -> None:
        cands = [
            _norm("erg", "good_a", 1, 0, "0.5", "0.5"),
            _norm("erg", "bad_spike", 2, 1, "9.9", "9.9"),
            _norm("erg", "good_b", 3, 2, "0.4", "0.2"),
        ]
        nodes, full_board = self.svc.reduce_all(cands, self.weights)
        clean_board = self.svc.merge_shard_nodes(
            nodes, self.weights, quarantined_shards={1}
        )
        self.assertEqual(full_board.total_scored, 3)
        self.assertEqual(clean_board.total_scored, 2)
        self.assertEqual(clean_board.quarantined_shards, (1,))
        self.assertNotIn("bad_spike", [e.kit_sku for e in clean_board.all_entries])

    def test_late_kit_retraction_removes_candidate_and_updates_totals(self) -> None:
        cands = [
            _norm("erg", "k1", 1, 0, "1.5", "1.0"),
            _norm("erg", "k2", 2, 1, "0.8", "0.6"),
            _norm("erg", "k3", 3, 2, "0.2", "0.1"),
        ]
        _, board = self.svc.reduce_all(cands, self.weights)
        top_key = board.top_k_entries[0].candidate_key
        rebuilt = self.svc.retract_keys(board, self.weights, [top_key])
        self.assertEqual(rebuilt.total_scored, 2)
        self.assertNotEqual(rebuilt.total_score_sum, board.total_score_sum)
        self.assertEqual(rebuilt.top_k_entries[0].kit_sku, "k2")

    def test_empty_reduction_returns_safe_zeroed_board(self) -> None:
        nodes, board = self.svc.reduce_all([], self.weights)
        self.assertEqual(nodes, ())
        self.assertEqual(board.total_scored, 0)
        self.assertEqual(board.total_score_sum, "0")
        self.assertEqual(board.mean_score, "0")


if __name__ == "__main__":
    unittest.main()

"""Balanced pairwise Decimal(prec=32) tree score reducer and Top-K ranker."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import AbstractSet, Iterable, Sequence

from dune_rally_traction.dune_shard_reduce.contracts import (
    GlobalRankBoard,
    KitRankEntry,
    RankingWeights,
    ShardReductionNode,
)
from dune_rally_traction.sand_slip_norm.contracts import NormalizedCandidate

DECIMAL_PREC = 32
_ZERO = Decimal("0")
_QUANT = Decimal("1e-16")


def _fmt_dec(value: Decimal) -> str:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        norm = value.quantize(_QUANT).normalize()
        return "0" if norm == Decimal("-0") else format(norm, "f")


def pairwise_decimal_sum(values: Sequence[Decimal]) -> Decimal:
    """Reduce a sequence of Decimals via a balanced binary pairwise tree."""
    if not values:
        return _ZERO
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        level = list(values)
        while len(level) > 1:
            next_level: list[Decimal] = []
            for idx in range(0, len(level), 2):
                next_level.append(level[idx] + level[idx + 1] if idx + 1 < len(level) else level[idx])
            level = next_level
        return level[0]


def _rank_sort_key(entry: KitRankEntry) -> tuple[Decimal, str, str, int]:
    return (-Decimal(entry.score), entry.stage_sector, entry.kit_sku, entry.req_seq)


def _assign_ranks(entries: Sequence[KitRankEntry]) -> tuple[KitRankEntry, ...]:
    return tuple(
        KitRankEntry(
            rank=idx + 1, stage_sector=e.stage_sector, kit_sku=e.kit_sku, req_seq=e.req_seq,
            candidate_key=e.candidate_key, shard_id=e.shard_id, score=e.score, residual=e.residual,
            telemetry_label=e.telemetry_label, z_flotation=e.z_flotation, z_slip=e.z_slip,
        )
        for idx, e in enumerate(sorted(entries, key=_rank_sort_key))
    )


class DuneShardReduceService:
    """Scores normalized candidates, builds shard reduction trees, and ranks Top-K kits."""

    def score_candidate(
        self, candidate: NormalizedCandidate, weights: RankingWeights
    ) -> KitRankEntry:
        """Compute deterministic traction score and residual for one candidate."""
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            score = (
                Decimal(weights.w_flotation) * Decimal(candidate.z_flotation)
                + Decimal(weights.w_slip) * Decimal(candidate.z_slip)
                + Decimal(weights.w_bias)
            )
            residual = score - Decimal(candidate.telemetry_label)
            return KitRankEntry(
                rank=0, stage_sector=candidate.stage_sector, kit_sku=candidate.kit_sku,
                req_seq=candidate.req_seq, candidate_key=candidate.candidate_key,
                shard_id=candidate.shard_id, score=_fmt_dec(score), residual=_fmt_dec(residual),
                telemetry_label=candidate.telemetry_label, z_flotation=candidate.z_flotation,
                z_slip=candidate.z_slip,
            )

    def reduce_shard(
        self,
        shard_id: int,
        candidates: Iterable[NormalizedCandidate],
        weights: RankingWeights,
        revoked_keys: AbstractSet[str] | None = None,
    ) -> ShardReductionNode:
        """Score and pairwise-reduce candidates belonging to a single shard."""
        revoked = revoked_keys or frozenset()
        ordered = sorted(
            (c for c in candidates if c.candidate_key not in revoked),
            key=lambda c: c.sort_tuple(),
        )
        scored = [self.score_candidate(c, weights) for c in ordered]
        if not scored:
            return ShardReductionNode(
                shard_id=int(shard_id), item_count=0, score_sum="0", residual_sum="0",
                max_score="0", entries=(),
                node_digest=hashlib.sha256(f"empty|{shard_id}".encode()).hexdigest()[:24],
            )
        score_vals = [Decimal(e.score) for e in scored]
        resid_vals = [Decimal(e.residual) for e in scored]
        s_sum, r_sum = pairwise_decimal_sum(score_vals), pairwise_decimal_sum(resid_vals)
        ranked_shard = _assign_ranks(scored)
        hasher = hashlib.sha256()
        hasher.update(f"{shard_id}|{_fmt_dec(s_sum)}|{_fmt_dec(r_sum)}\n".encode())
        for entry in ranked_shard:
            hasher.update(f"{entry.rank}|{entry.candidate_key}|{entry.score}\n".encode())
        return ShardReductionNode(
            shard_id=int(shard_id), item_count=len(ranked_shard), score_sum=_fmt_dec(s_sum),
            residual_sum=_fmt_dec(r_sum), max_score=_fmt_dec(max(score_vals)),
            entries=ranked_shard, node_digest=hasher.hexdigest()[:24],
        )

    def merge_shard_nodes(
        self,
        nodes: Iterable[ShardReductionNode],
        weights: RankingWeights,
        quarantined_shards: AbstractSet[int] | None = None,
        revoked_keys: AbstractSet[str] | None = None,
        quarantined_keys: AbstractSet[str] | None = None,
    ) -> GlobalRankBoard:
        """Merge shard reduction nodes into a canonical batch-invariant Top-K board."""
        quarantined = frozenset(int(s) for s in (quarantined_shards or ()))
        revoked = frozenset(revoked_keys or ())
        screened = frozenset(quarantined_keys or ())
        active_shard_ids: list[int] = []
        collected: dict[str, KitRankEntry] = {}

        for node in sorted(nodes, key=lambda n: n.shard_id):
            if node.shard_id in quarantined:
                continue
            if node.item_count > 0:
                active_shard_ids.append(node.shard_id)
            for entry in node.entries:
                if entry.candidate_key not in revoked and entry.candidate_key not in screened:
                    collected[entry.candidate_key] = entry

        canonical_entries = sorted(collected.values(), key=lambda e: e.canonical_tuple())
        if not canonical_entries:
            seed = (
                f"v={weights.version_epoch}|empty|q={sorted(quarantined)}|"
                f"r={sorted(revoked)}|k={sorted(screened)}"
            )
            return GlobalRankBoard(
                version_epoch=weights.version_epoch, total_scored=0,
                active_shards=tuple(sorted(active_shard_ids)),
                quarantined_shards=tuple(sorted(quarantined)),
                revoked_keys=tuple(sorted(revoked)),
                quarantined_keys=tuple(sorted(screened)),
                board_digest=hashlib.sha256(seed.encode()).hexdigest()[:24],
            )
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            total_score = pairwise_decimal_sum([Decimal(e.score) for e in canonical_entries])
            total_residual = pairwise_decimal_sum([Decimal(e.residual) for e in canonical_entries])
            mean_score = total_score / Decimal(len(canonical_entries))

        ranked_all = _assign_ranks(canonical_entries)
        top_k_entries = ranked_all[: max(1, int(weights.top_k))]
        hasher = hashlib.sha256()
        hasher.update(
            f"v={weights.version_epoch}|n={len(ranked_all)}|sum={_fmt_dec(total_score)}|"
            f"mean={_fmt_dec(mean_score)}|res={_fmt_dec(total_residual)}|"
            f"q={sorted(quarantined)}|k={sorted(screened)}\n".encode()
        )
        for entry in ranked_all:
            hasher.update(f"{entry.rank}|{entry.candidate_key}|{entry.score}|{entry.residual}\n".encode())
        return GlobalRankBoard(
            version_epoch=weights.version_epoch, total_scored=len(ranked_all),
            active_shards=tuple(sorted(active_shard_ids)),
            quarantined_shards=tuple(sorted(quarantined)),
            revoked_keys=tuple(sorted(revoked)),
            quarantined_keys=tuple(sorted(screened)),
            total_score_sum=_fmt_dec(total_score), mean_score=_fmt_dec(mean_score),
            total_residual_sum=_fmt_dec(total_residual),
            top_k_entries=top_k_entries, all_entries=ranked_all,
            board_digest=hasher.hexdigest()[:24],
        )

    def reduce_all(
        self,
        candidates: Iterable[NormalizedCandidate],
        weights: RankingWeights,
        quarantined_shards: AbstractSet[int] | None = None,
        revoked_keys: AbstractSet[str] | None = None,
        quarantined_keys: AbstractSet[str] | None = None,
    ) -> tuple[tuple[ShardReductionNode, ...], GlobalRankBoard]:
        """Group candidates by shard, reduce each shard, and return global board."""
        by_shard: dict[int, list[NormalizedCandidate]] = {}
        for item in candidates:
            by_shard.setdefault(item.shard_id, []).append(item)
        nodes = tuple(
            self.reduce_shard(sid, items, weights, revoked_keys=revoked_keys)
            for sid, items in sorted(by_shard.items())
        )
        board = self.merge_shard_nodes(
            nodes, weights=weights, quarantined_shards=quarantined_shards,
            revoked_keys=revoked_keys, quarantined_keys=quarantined_keys,
        )
        return nodes, board

    def retract_keys(
        self, board: GlobalRankBoard, weights: RankingWeights, extra_revoked_keys: Iterable[str]
    ) -> GlobalRankBoard:
        """Retract late-revoked candidate keys from an existing board cleanly."""
        merged_revoked = set(board.revoked_keys) | {k.strip() for k in extra_revoked_keys if k.strip()}
        remaining: dict[int, list[KitRankEntry]] = {}
        for entry in board.all_entries:
            if entry.candidate_key not in merged_revoked:
                remaining.setdefault(entry.shard_id, []).append(entry)
        rebuilt_nodes = [
            ShardReductionNode(
                shard_id=sid, item_count=len(items),
                score_sum=_fmt_dec(pairwise_decimal_sum([Decimal(e.score) for e in items])),
                residual_sum=_fmt_dec(pairwise_decimal_sum([Decimal(e.residual) for e in items])),
                max_score=_fmt_dec(max(Decimal(e.score) for e in items)),
                entries=tuple(sorted(items, key=lambda e: e.canonical_tuple())),
                node_digest="retracted_rebuild",
            )
            for sid, items in sorted(remaining.items())
        ]
        return self.merge_shard_nodes(
            rebuilt_nodes, weights=weights,
            quarantined_shards=set(board.quarantined_shards), revoked_keys=merged_revoked,
            quarantined_keys=set(board.quarantined_keys),
        )

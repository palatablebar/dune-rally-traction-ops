"""Data contracts for sharded decimal tree reduction and Top-K kit ranking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankingWeights:
    """Linear traction preference weights and Top-K cutoff for a rally epoch."""

    version_epoch: int = 0
    w_flotation: str = "0.62"
    w_slip: str = "0.38"
    w_bias: str = "0.10"
    top_k: int = 5

    def to_dict(self) -> dict[str, str | int]:
        """Serialize weights into a JSON-compatible dictionary."""
        return {
            "version_epoch": self.version_epoch,
            "w_flotation": self.w_flotation,
            "w_slip": self.w_slip,
            "w_bias": self.w_bias,
            "top_k": self.top_k,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "RankingWeights":
        """Reconstruct RankingWeights from a serialized dictionary."""
        return cls(
            version_epoch=int(data.get("version_epoch", 0)),
            w_flotation=str(data.get("w_flotation", "0.62")),
            w_slip=str(data.get("w_slip", "0.38")),
            w_bias=str(data.get("w_bias", "0.10")),
            top_k=int(data.get("top_k", 5)),
        )


@dataclass(frozen=True)
class KitRankEntry:
    """Scored candidate kit entry participating in shard and global ranking."""

    rank: int
    stage_sector: str
    kit_sku: str
    req_seq: int
    candidate_key: str
    shard_id: int
    score: str
    residual: str
    telemetry_label: str
    z_flotation: str
    z_slip: str

    def canonical_tuple(self) -> tuple[str, str, int]:
        """Return canonical candidate identity tuple."""
        return (self.stage_sector, self.kit_sku, self.req_seq)


@dataclass(frozen=True)
class ShardReductionNode:
    """Balanced pairwise tree reduction summary for a single candidate shard."""

    shard_id: int
    item_count: int
    score_sum: str
    residual_sum: str
    max_score: str
    entries: tuple[KitRankEntry, ...] = field(default_factory=tuple)
    node_digest: str = ""


@dataclass(frozen=True)
class GlobalRankBoard:
    """Deterministic global rally traction Top-K ranking board and aggregates."""

    version_epoch: int
    total_scored: int
    active_shards: tuple[int, ...] = field(default_factory=tuple)
    quarantined_shards: tuple[int, ...] = field(default_factory=tuple)
    revoked_keys: tuple[str, ...] = field(default_factory=tuple)
    quarantined_keys: tuple[str, ...] = field(default_factory=tuple)
    total_score_sum: str = "0"
    mean_score: str = "0"
    total_residual_sum: str = "0"
    top_k_entries: tuple[KitRankEntry, ...] = field(default_factory=tuple)
    all_entries: tuple[KitRankEntry, ...] = field(default_factory=tuple)
    board_digest: str = ""

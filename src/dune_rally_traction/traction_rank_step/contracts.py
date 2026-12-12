"""Data contracts for Huber-loss ranking gradient accumulation and weight steps."""

from __future__ import annotations

from dataclasses import dataclass

from dune_rally_traction.dune_shard_reduce.contracts import RankingWeights


@dataclass(frozen=True)
class StepConfig:
    """Hyperparameters for Huber-loss ranking steps and L2 gradient clipping."""

    huber_delta: str = "1.25"
    base_lr: str = "0.08"
    decay_rate: str = "0.05"
    max_grad_norm: str = "2.0"
    min_batch_items: int = 1

    def validate(self) -> None:
        """Ensure step hyperparameters are positive and well-formed."""
        if float(self.huber_delta) <= 0.0:
            raise ValueError("huber_delta must be positive")
        if float(self.base_lr) <= 0.0:
            raise ValueError("base_lr must be positive")
        if float(self.decay_rate) < 0.0:
            raise ValueError("decay_rate must be non-negative")
        if float(self.max_grad_norm) <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.min_batch_items < 1:
            raise ValueError("min_batch_items must be >= 1")


@dataclass(frozen=True)
class StagedGradient:
    """Version-fenced accumulated micro-batch gradient contribution."""

    batch_key: str
    version_epoch: int
    item_count: int
    grad_flotation_sum: str
    grad_slip_sum: str
    grad_bias_sum: str
    huber_loss_sum: str


@dataclass(frozen=True)
class RankStepResult:
    """Outcome of applying clipped staged Huber gradients to ranking weights."""

    old_version: int
    new_version: int
    step_index: int
    applied_items: int
    effective_lr: str
    raw_grad_norm: str
    clipped_grad_norm: str
    was_clipped: bool
    mean_huber_loss: str
    mean_grad_flotation: str
    mean_grad_slip: str
    mean_grad_bias: str
    updated_weights: RankingWeights
    step_digest: str

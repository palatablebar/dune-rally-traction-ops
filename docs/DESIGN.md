# Dune Rally Traction Design Document

## 1. System Purpose

In desert off-road rallies, crews select combinations of tire inflation pressure (PSI) and recovery-board cleat geometry for each dune sector before committing vehicles into soft fesh-fesh silt or steep slip faces. Telemetry candidates arrive from scout trucks, tire sensors, and stage marshals in arbitrary micro-batch sizes, sharded streams, or padded fixed-size transport frames.

`dune_rally_traction` guarantees that the ranked Top-K setup recommendation board, normalized traction statistics, and ranking-weight gradient updates remain bit-for-bit identical regardless of batch slicing, arrival permutation, shard distribution, or masked padding records.

## 2. Acyclic Module Topology

All domain logic resides in seven isolated subpackages under `src/dune_rally_traction/`, each exposing `contracts.py` (immutable dataclasses and enums) and `service.py` (domain logic). Cross-package imports strictly follow a directed acyclic graph:

- Layer 0: `gear_cand_intake`, `rally_ckpt_store`
- Layer 1: `sand_slip_norm` (reads `gear_cand_intake.contracts`)
- Layer 2: `dune_shard_reduce` (reads `gear_cand_intake.contracts`, `sand_slip_norm.contracts`)
- Layer 3: `traction_rank_step` (reads `dune_shard_reduce.contracts`), `bogdown_drift_gate` (reads `sand_slip_norm.contracts`, `dune_shard_reduce.contracts`)
- Layer 4: `traction_parity_probe` (exercises Layers 0-3 for parity, fault replay, and memory benchmarking)
- Layer 5: `pipeline.py`, `http_api.py`, `cli.py`, `__main__.py`

## 3. Core Numerical & State Invariants

### 3.1 Causal Intake & Slot Isolation

`gear_cand_intake` rejects `is_padded=True`, `slot_damaged=True`, non-finite floats (`NaN`, `+Inf`, `-Inf`), out-of-range physical parameters, and any telemetry whose `observed_ts` exceeds `stage_brief_cutoff_ts`. Accepted items are deduplicated and sorted by canonical key `(stage_sector, kit_sku, req_seq)` and mapped deterministically to shards via SHA-256 hashing of the canonical key.

### 3.2 Anchor-Shifted Sector Normalization

`sand_slip_norm` executes in a 32-digit decimal context. For each `stage_sector`, the first valid canonical candidate defines the sector shift anchor `(anchor_flotation, anchor_slip)`. All sample deviations are computed relative to that anchor before combining sums and squared deviations across micro-batches or shards. When two partial accumulators with different anchors are merged, the secondary accumulator is algebraically rebased to the canonical anchor before summing. Constant features (zero variance) and empty sectors return well-defined zeroed outputs without raising arithmetic exceptions.

### 3.3 Balanced Pairwise Tree Reduction & Tie-Breaking

`dune_shard_reduce` scores each candidate in 32-digit decimal arithmetic and filters out revoked candidate keys and quarantined shards. Score sums and residual sums are reduced over canonical-key-sorted arrays using a balanced binary pairwise tree so floating/decimal rounding paths are completely independent of how micro-batches were chunked. Top-K boards sort by `(-score, stage_sector, kit_sku, req_seq)`.

### 3.4 Piecewise Quadratic-Linear Ranking Step & Rollback Fencing

`traction_rank_step` evaluates piecewise quadratic-linear residuals per candidate, stages micro-batch gradient sums tagged with `version_epoch`, clips the L2 gradient norm at `max_grad_norm`, and updates `(w_flotation, w_slip, w_bias)` using a stage-decay learning rate schedule. Any attempt to stage or apply gradients from a stale version is rejected. On rollback, all staged buffers are wiped atomically before the version epoch is restored.

### 3.5 Drift Gating, Shifted Softmax & Quarantine

`bogdown_drift_gate` computes sector attention weights by subtracting the maximum sector logit prior to exponentiation and clamping extreme negative exponents, preventing overflow or zero-denominator underflow on extreme scores. Shards whose normalized deviation exceeds `max_outlier_z` or whose mean score drops below `quarantine_score_floor` are quarantined from the active board.

On top of shard-level health, a candidate-level bogdown screen isolates individual high-PSI sinking-risk setups without halting the whole batch: any scored candidate whose absolute flotation ratio falls below `candidate_flotation_floor`, or whose flotation z-score drops below `-candidate_bogdown_z`, is quarantined from the board and from the gradient step. The screen is bounded by `floor(max_quarantine_ratio x surviving_candidates)` taken worst-first by `(flotation_raw, candidate_key)`, so a bad batch can never drain the candidate pool or stop the convoy, and the verdict is deterministic across single, micro, sharded, and whole-batch executions. Quarantined candidate keys are folded into the board digest and returned as per-candidate evidence records; the set is fenced and cleared by `fence_and_reset` on rollback.

### 3.6 SQLite WAL Checkpoint Ledger & Atomic Multi-Module Rollback

`rally_ckpt_store` stores committed epochs (`rally_versions`), batch commits (`traction_commits`), and late setup revocations (`revoked_setups`) inside `BEGIN IMMEDIATE` transactions. Optimistic version checks reject stale writers; duplicate `batch_key` submissions replay idempotently if `payload_hash` matches and fail with a conflict status if `payload_hash` differs.

During `DuneRallyPipeline.rollback_version(target_version)`, the ledger rolls back first and returns the exact checkpoint weights and sector baseline. The pipeline then atomically fences and resets `sand_slip_norm`, `traction_rank_step`, and `bogdown_drift_gate` to the restored epoch so no stale running moments, staged gradients, or quarantine masks survive rollback.

## 4. Phase-2 Evolution Boundaries

The following capabilities are scoped outside Phase-1 and reserved for Phase-2:
- Asynchronous streaming ingestion over external message brokers.
- Cross-process distributed lock leasing for multi-writer deployments.
- Automated SQLite snapshot compaction and cold archive export.

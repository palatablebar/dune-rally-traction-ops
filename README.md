> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Dune Rally Traction (`dune_rally_traction`)

Deterministic micro-batch sharded ranking and batch-invariant aggregation engine for desert off-road rally tire-pressure and recovery-board extrication setup selection. Built strictly on the Python 3.11 standard library with zero external runtime dependencies.

## Quick Start (Pure Python 3.11)

Run the full unit test suite directly from the repository root:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, you may also run:

```bash
PYTHONPATH=src pytest -q
```

Execute the built-in CLI workflows (`demo`, `bench`, and `fault-replay`):

```bash
PYTHONPATH=src python3 -m dune_rally_traction demo
PYTHONPATH=src python3 -m dune_rally_traction bench --items 240 --batches 8
PYTHONPATH=src python3 -m dune_rally_traction fault-replay --seed 1522
```

Start the local HTTP API server using the Python standard library server:

```bash
PYTHONPATH=src python3 -m dune_rally_traction serve --host 127.0.0.1 --port 8000
```

## Architecture & Domain Modules

The codebase is organized as seven physically isolated subpackages under `src/dune_rally_traction/`, linked in a strict directed acyclic graph:

- `gear_cand_intake`: Validates candidate tire-pressure and recovery-board telemetry (tire PSI, sand shear modulus in kPa, axle load in kg, board cleat depth in mm, ambient sand temperature in °C), enforces causal stage-brief timestamp cutoffs, strips damaged or padded slots and non-finite inputs, and partitions records deterministically by `(stage_sector, kit_sku, req_seq)`.
- `sand_slip_norm`: Computes first-valid-sector anchored flotation ratio and slip-resistance normalization so large constant offsets do not lose precision, with zero-variance and empty-sector protection plus version-scoped state reset.
- `dune_shard_reduce`: Performs balanced pairwise 32-digit decimal tree reduction across shards, produces canonical tie-broken Top-K setup boards identical across single-item, micro-batch, full-batch, shuffled, sharded, and padded modes, and supports late kit retraction.
- `traction_rank_step`: Accumulates piecewise quadratic-linear ranking gradients for flotation, slip, and bias weights across micro-batches with L2 norm clipping, stage-decay step scheduling, version fencing, and atomic buffer clearing on rollback.
- `bogdown_drift_gate`: Detects cross-batch soft-sand bogdown shifts, computes max-shifted overflow-safe sector attention weights, quarantines outlier shards, screens individual high-PSI bogdown-risk candidates (absolute flotation floor plus directional z-rule, capped by `max_quarantine_ratio` so the pool is never drained), and fences drift state by rally version epoch.
- `rally_ckpt_store`: Persists `rally_versions`, `traction_commits`, and `revoked_setups` in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic version checks, idempotent batch-key replay vs. payload conflict guards, late revocation, and atomic version rollback.
- `traction_parity_probe`: Verifies six-mode ranking and gradient parity, executes end-to-end fault-replay (retraction, rollback fencing, conflict rejection, shard quarantine), and runs `tracemalloc`-instrumented O(N) memory benchmarks.

## HTTP Service Endpoints

When running `serve`, `http_api.py` exposes a multi-threaded JSON API:

- `GET /healthz`: Service liveness and active rally version epoch.
- `GET /routes`: Machine-readable list of supported HTTP routes.
- `POST /api/v1/rally/rank`: Ingests a candidate micro-batch, computes normalized scores and drift checks, updates ranking weights, and commits to the SQLite WAL ledger.
- `GET /api/v1/rally/state`: Returns current active version epoch, ranking weights, active revoked kits, quarantined shards, and recent commits.
- `POST /api/v1/rally/rollback`: Atomically rolls back the ledger to a target version epoch and resets downstream normalization, gradient, and drift-gate state.
- `POST /api/v1/rally/parity`: Runs an on-demand six-mode parity verification across a synthetic or supplied dune-stage batch.

## Configuration & Ledger Persistence

Default runtime thresholds live in `config/defaults.json` (`intake`, `ranking`, `step`, `drift`, and `server` sections). Pass `--config /path/to/config.json` and `--db /path/to/ledger.sqlite3` to the CLI `serve` command, or leave `--db :memory:` for ephemeral testing. SQLite connections enable WAL journaling, foreign keys, and busy timeouts automatically.

## Phase-2 Extension Roadmap

The current delivery focuses on single-node deterministic ranking and ledger correctness. Three extension points are intentionally left for Phase-2 iteration:

1. Multi-stage terrain feedback adapter: Plug live GPS wheel-spin telemetry streams into `gear_cand_intake` for rolling stage-brief cutoff advancement.
2. Distributed coordinator RPC transport: Expose `dune_shard_reduce` partial tree nodes over gRPC or HTTP/2 for cross-host shard merging.
3. Checkpoint compaction & archival: Add background snapshot pruning in `rally_ckpt_store` for long multi-week desert rally seasons.

## Optional Container Deployment

To launch the HTTP service in a container mapped to host port `18591`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18591/healthz
```

# Dune Rally Traction Technical Specification

## 1. Candidate Telemetry Schema

Each candidate submitted to `gear_cand_intake` carries:

| Field | Type | Constraints |
| --- | --- | --- |
| `stage_sector` | `str` | Non-empty dune sector identifier (e.g. `erg_chebbi_north`) |
| `kit_sku` | `str` | Non-empty tire/board setup SKU (e.g. `psi14_cleat22_kevlar`) |
| `req_seq` | `int` | Non-negative request sequence integer |
| `tire_psi` | `float` | Finite, within `[min_psi, max_psi]` (default `[6.0, 42.0]`) |
| `sand_shear_kpa` | `float` | Finite, strictly `> 0.0` |
| `axle_load_kg` | `float` | Finite, within `(0.0, max_axle_load_kg]` (default `4500.0`) |
| `cleat_depth_mm` | `float` | Finite, `>= 0.0` |
| `sand_temp_c` | `float` | Finite, within `[-20.0, 95.0]` |
| `observed_ts` | `int` | Must satisfy `observed_ts <= stage_brief_cutoff_ts` |
| `telemetry_label` | `float` | Finite target extrication score |
| `is_padded` | `bool` | Default `False`; masked out if `True` |
| `slot_damaged` | `bool` | Default `False`; masked out if `True` |

Derived physical indicators (computed in 32-digit decimal precision):
- `flotation_ratio`: `(sand_shear_kpa * (cleat_depth_mm + 12)) / (tire_psi * (axle_load_kg / 1000)) + sand_temp_c * 0.0025`
- `slip_resistance_index`: `(cleat_depth_mm * 0.45 + sand_shear_kpa * 0.30) - (tire_psi * 0.18) - (sand_temp_c * 0.015)`

## 2. Deterministic Parity Requirements

Across all six execution modes (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`):
1. `GlobalRankBoard.board_digest` MUST be identical.
2. `GlobalRankBoard.total_score_sum` and `mean_score` MUST match identically.
3. Ordered `top_k_entries` SKU lists MUST match identically, including tie-broken items.
4. Accumulated ranking gradients and updated `RankingWeights` MUST match identically.
5. Shifting all sector inputs by a large constant offset (e.g., `+1e9`) MUST preserve standardized z-scores to high decimal accuracy without catastrophic cancellation.
6. The candidate-level bogdown screen (Section 2.1) MUST produce identical quarantine sets and board digests for sharded and whole-batch executions, including under large sand-temperature offsets and batch-wide constant axle load.

### 2.1 Candidate-Level Bogdown Screen

`bogdown_drift_gate` screens every scored candidate that survives shard quarantine and revocation:

- Quarantine when `flotation_raw < candidate_flotation_floor` (absolute physical sinking risk; default `4.0`).
- Quarantine when `z_flotation <= -candidate_bogdown_z` (directional statistical outlier; default `3.00`, below the shard-level `max_outlier_z` so fine-grained screening pre-empts whole-shard quarantine).
- The number of quarantined candidates per batch is capped at `floor(max_quarantine_ratio * surviving_candidates)`, taken worst-first by `(flotation_raw, candidate_key)`; the screen therefore never empties the board.

Quarantined candidates are excluded from `GlobalRankBoard` and from gradient staging (so they cannot move `RankingWeights`), recorded in `GlobalRankBoard.quarantined_keys`, folded into `board_digest` and `gate_digest`, and returned as `CandidateQuarantineRecord` evidence in rank/state responses. The set is cleared by `fence_and_reset` on rollback.

## 3. Ledger & HTTP Contract

### 3.1 SQLite Tables

- `rally_versions(version_epoch PRIMARY KEY, parent_version, weights_json, board_digest, baseline_json, status, created_seq)`
- `traction_commits(batch_key PRIMARY KEY, version_epoch, payload_hash, item_count, board_digest, retracted, commit_seq)`
- `revoked_setups(candidate_key PRIMARY KEY, revoked_at_version, reason)`
- `ledger_meta(meta_key PRIMARY KEY, meta_value)`

### 3.2 HTTP Routes

- `GET /healthz` -> `200 {"status": "ok", "active_version": int, "top_k": int}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/v1/rally/rank` -> `200` on commit/replay, `409` on payload conflict or stale expected version, `400` on invalid payload.
- `GET /api/v1/rally/state` -> `200` with active version, weights, revoked count, quarantined shards, and recent commits.
- `POST /api/v1/rally/rollback` -> `200` with restored epoch and fenced module report, `404`/`400` if target epoch is invalid.
- `POST /api/v1/rally/parity` -> `200` with six-mode parity audit report.

## 4. CLI Contract

- `python3 -m dune_rally_traction demo` -> JSON summary of ranking, late retraction, and rollback verification.
- `python3 -m dune_rally_traction bench --items N --batches B` -> JSON with `elapsed_ms`, `throughput_items_per_sec`, `p95_batch_ms`, `peak_memory_kib`, `memory_bytes_per_item`, `linear_memory_ok`.
- `python3 -m dune_rally_traction fault-replay --seed S` -> JSON verifying 6-mode parity, retraction, rollback fencing, conflict guard, and shard quarantine.
- `python3 -m dune_rally_traction serve --host H --port P [--db PATH] [--config PATH]` -> Starts multi-threaded HTTP server.

## 5. Phase-2 Extension Notes

Future specifications may define binary checkpoint export formats, multi-region consensus leases, and online telemetry adapter schemas without breaking the Phase-1 HTTP or CLI JSON contracts.

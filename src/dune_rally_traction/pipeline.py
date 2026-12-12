"""Top-level orchestration pipeline coordinating all seven rally traction modules."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from dune_rally_traction.bogdown_drift_gate import BogdownDriftGateService, DriftPolicy
from dune_rally_traction.dune_shard_reduce import DuneShardReduceService, RankingWeights
from dune_rally_traction.gear_cand_intake import (
    DuneKitCandidate,
    GearCandIntakeService,
    IntakePolicy,
)
from dune_rally_traction.rally_ckpt_store import RallyCkptStoreService, compute_payload_hash
from dune_rally_traction.sand_slip_norm import SandSlipNormService
from dune_rally_traction.traction_parity_probe import (
    TractionParityProbeService,
    generate_rally_candidates,
)
from dune_rally_traction.traction_rank_step import StepConfig, TractionRankStepService

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "defaults.json"


def load_runtime_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime configuration JSON with safe built-in fallbacks."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"intake": {}, "ranking": {}, "step": {}, "drift": {}, "server": {"host": "127.0.0.1", "port": 8000}}


class DuneRallyPipeline:
    """Coordinates intake, normalization, sharded reduction, optimization, drift, and ledger."""

    def __init__(self, db_path: str = ":memory:", config_path: str | Path | None = None) -> None:
        cfg = load_runtime_config(config_path)
        ic, rc, sc, dc = cfg.get("intake", {}), cfg.get("ranking", {}), cfg.get("step", {}), cfg.get("drift", {})
        self._intake = GearCandIntakeService(
            IntakePolicy(
                stage_brief_cutoff_ts=int(ic.get("stage_brief_cutoff_ts", 1735689600)),
                shard_count=int(ic.get("shard_count", 4)),
                min_psi=float(ic.get("min_psi", 6.0)),
                max_psi=float(ic.get("max_psi", 42.0)),
                max_axle_load_kg=float(ic.get("max_axle_load_kg", 4500.0)),
            )
        )
        init_w = RankingWeights(
            version_epoch=0,
            w_flotation=str(rc.get("w_flotation", "0.62")),
            w_slip=str(rc.get("w_slip", "0.38")),
            w_bias=str(rc.get("w_bias", "0.10")),
            top_k=int(rc.get("top_k", 5)),
        )
        self._step_config = StepConfig(
            huber_delta=str(sc.get("huber_delta", "1.25")),
            base_lr=str(sc.get("base_lr", "0.08")),
            decay_rate=str(sc.get("decay_rate", "0.05")),
            max_grad_norm=str(sc.get("max_grad_norm", "2.0")),
            min_batch_items=int(sc.get("min_batch_items", 1)),
        )
        self._drift_policy = DriftPolicy(
            max_slip_shift=str(dc.get("max_slip_shift", "2.25")),
            max_outlier_z=str(dc.get("max_outlier_z", "4.50")),
            softmax_temperature=str(dc.get("softmax_temperature", "1.0")),
            quarantine_score_floor=str(dc.get("quarantine_score_floor", "-50.0")),
            max_quarantine_ratio=str(dc.get("max_quarantine_ratio", "0.5")),
            candidate_bogdown_z=str(dc.get("candidate_bogdown_z", "3.00")),
            candidate_flotation_floor=str(dc.get("candidate_flotation_floor", "4.0")),
        )
        self._store = RallyCkptStoreService(db_path=db_path)
        self._store.ensure_genesis(json.dumps(init_w.to_dict(), sort_keys=True), "{}", "genesis")
        active = self._store.get_active_version()
        restored_w = RankingWeights.from_dict(json.loads(active.weights_json))
        self._norm = SandSlipNormService(version_epoch=active.version_epoch)
        self._reducer = DuneShardReduceService()
        self._stepper = TractionRankStepService(initial_weights=restored_w, config=self._step_config)
        self._drift = BogdownDriftGateService(policy=self._drift_policy, version_epoch=active.version_epoch)
        self._drift.fence_and_reset(active.version_epoch, json.loads(active.baseline_json))
        self._probe = TractionParityProbeService(
            self._intake.policy, restored_w, self._step_config, drift_policy=self._drift_policy
        )

    def close(self) -> None:
        self._store.close()

    def _parse_candidates(
        self, raw_items: Sequence[DuneKitCandidate | Mapping[str, Any]]
    ) -> list[DuneKitCandidate]:
        return [
            item if isinstance(item, DuneKitCandidate) else self._intake.candidate_from_mapping(item)
            for item in raw_items
        ]

    def rank_and_commit(
        self,
        batch_key: str,
        raw_candidates: Sequence[DuneKitCandidate | Mapping[str, Any]],
        expected_version: int | None = None,
        apply_step: bool = True,
    ) -> dict[str, Any]:
        """Ingest, normalize, reduce, drift-gate, update weights, and commit to ledger."""
        candidates = self._parse_candidates(raw_candidates)
        active_ver = self._store.get_active_version().version_epoch
        exp_ver = active_ver if expected_version is None else int(expected_version)
        payload_hash = compute_payload_hash({"apply_step": apply_step, "items": [asdict(c) for c in candidates]})

        intake_report = self._intake.ingest(candidates)
        if not intake_report.accepted:
            raise ValueError("no_valid_candidates_accepted")

        revoked = set(self._store.list_revoked_keys())
        norm_snap = self._norm.normalize_batches([list(intake_report.accepted)], version_epoch=active_ver)
        w_before = self._stepper.current_weights
        nodes, _ = self._reducer.reduce_all(norm_snap.normalized, w_before, revoked_keys=revoked)
        drift_dec = self._drift.evaluate(active_ver, norm_snap.sector_stats, norm_snap.normalized, nodes)
        board = self._reducer.merge_shard_nodes(
            nodes, w_before, quarantined_shards=set(drift_dec.quarantined_shards),
            revoked_keys=revoked, quarantined_keys=set(drift_dec.quarantined_candidate_keys),
        )

        temp_step = TractionRankStepService(w_before, self._step_config)
        temp_step.rollback_to_version(active_ver, w_before, restored_step_index=self._stepper.step_index)
        step_summary: dict[str, Any] | None = None
        next_w = w_before
        if apply_step and board.all_entries:
            temp_step.stage_entries(batch_key, board.all_entries, active_ver)
            step_res = temp_step.apply_staged_step(active_ver)
            next_w = step_res.updated_weights
            step_summary = asdict(step_res)

        merged_base = dict(self._drift.baseline_sector_means)
        for sec, st in norm_snap.sector_stats.items():
            if not st.empty_sector:
                merged_base[sec] = st.mean_slip

        outcome = self._store.commit_batch(
            batch_key=batch_key, expected_version=exp_ver, payload_hash=payload_hash,
            item_count=board.total_scored, weights_json=json.dumps(next_w.to_dict(), sort_keys=True),
            board_digest=board.board_digest, baseline_json=json.dumps(merged_base, sort_keys=True),
        )
        if outcome.status == "committed":
            synced_w = RankingWeights(
                outcome.version_epoch, next_w.w_flotation, next_w.w_slip, next_w.w_bias, next_w.top_k
            )
            self._stepper.rollback_to_version(
                outcome.version_epoch, synced_w, self._stepper.step_index + (1 if apply_step else 0)
            )
            self._drift.commit_baseline(outcome.version_epoch, norm_snap.sector_stats)
            self._norm.reset_for_version(outcome.version_epoch)

        return {
            "commit": asdict(outcome),
            "intake": {
                "accepted": len(intake_report.accepted), "dropped_padding": intake_report.dropped_padding,
                "dropped_non_finite": intake_report.dropped_non_finite,
                "dropped_future_leak": intake_report.dropped_future_leak,
                "dropped_out_of_range": intake_report.dropped_out_of_range,
                "canonical_digest": intake_report.canonical_digest,
            },
            "board": {
                "version_epoch": board.version_epoch, "total_scored": board.total_scored,
                "total_score_sum": board.total_score_sum, "mean_score": board.mean_score,
                "board_digest": board.board_digest, "quarantined_shards": list(board.quarantined_shards),
                "quarantined_keys": list(board.quarantined_keys),
                "top_k": [asdict(e) for e in board.top_k_entries],
            },
            "drift": {
                "drift_detected": drift_dec.drift_detected, "drift_magnitude": drift_dec.drift_magnitude,
                "quarantined_shards": list(drift_dec.quarantined_shards),
                "quarantined_candidates": [asdict(rec) for rec in drift_dec.quarantined_candidates],
                "sector_weights": [asdict(w) for w in drift_dec.sector_weights],
                "gate_digest": drift_dec.gate_digest,
            },
            "step": step_summary,
        }

    def retract_kits(
        self, candidate_keys: Sequence[str], reason: str = "late_retraction",
        retract_batch_key: str | None = None,
    ) -> dict[str, Any]:
        records = self._store.revoke_setups(candidate_keys, reason=reason, retract_batch_key=retract_batch_key)
        return {"revoked_now": [asdict(r) for r in records], "total_revoked": len(self._store.list_revoked_keys())}

    def rollback_version(self, target_version: int) -> dict[str, Any]:
        """Atomically roll back ledger and fence/reset norm, optimizer, and drift modules."""
        rb = self._store.rollback_to_version(target_version)
        restored_w = RankingWeights.from_dict(json.loads(rb.restored_weights_json))
        wiped = self._stepper.rollback_to_version(rb.restored_version, restored_w)
        self._norm.reset_for_version(rb.restored_version)
        self._drift.fence_and_reset(rb.restored_version, json.loads(rb.restored_baseline_json))
        return {
            "rollback": asdict(rb),
            "fenced_modules": {
                "sand_slip_norm_version": self._norm.version_epoch,
                "traction_rank_step_version": self._stepper.active_version,
                "traction_rank_step_wiped_buffers": wiped,
                "bogdown_drift_gate_version": self._drift.active_version,
                "quarantined_shards_cleared": len(self._drift.quarantined_shards) == 0,
            },
            "active_weights": self._stepper.current_weights.to_dict(),
        }

    def inspect_state(self) -> dict[str, Any]:
        active = self._store.get_active_version()
        return {
            "active_version": active.version_epoch, "status": active.status,
            "board_digest": active.board_digest, "journal_mode": self._store.journal_mode,
            "weights": self._stepper.current_weights.to_dict(),
            "staged_gradients": self._stepper.staged_count,
            "quarantined_shards": list(self._drift.quarantined_shards),
            "quarantined_candidates": [asdict(rec) for rec in self._drift.quarantined_candidates],
            "baseline_sector_means": self._drift.baseline_sector_means,
            "revoked_keys": list(self._store.list_revoked_keys()),
            "recent_commits": [asdict(c) for c in self._store.list_commits(limit=10)],
        }

    def run_parity_audit(
        self, raw_candidates: Sequence[DuneKitCandidate | Mapping[str, Any]] | None = None, seed: int = 1522
    ) -> dict[str, Any]:
        cands = self._parse_candidates(raw_candidates) if raw_candidates is not None else None
        return asdict(self._probe.verify_six_mode_parity(candidates=cands, seed=seed))

    def run_fault_replay(self, seed: int = 1522) -> dict[str, Any]:
        return asdict(self._probe.run_fault_replay(seed=seed))

    def run_benchmark(self, items: int = 240, batches: int = 8, seed: int = 1522) -> dict[str, Any]:
        return asdict(self._probe.run_memory_benchmark(items=items, batches=batches, seed=seed))

    def run_demo(self, seed: int = 1522) -> dict[str, Any]:
        res_a = self.rank_and_commit("demo_stage_1", generate_rally_candidates(count=12, seed=seed))
        res_b = self.rank_and_commit("demo_stage_2", generate_rally_candidates(count=12, seed=seed + 11))
        top_key = res_b["board"]["top_k"][0]["candidate_key"]
        retract = self.retract_kits([top_key], reason="damaged_cleat_after_stage2")
        rollback = self.rollback_version(res_a["commit"]["version_epoch"])
        parity = self.run_parity_audit(seed=seed)
        return {
            "stage_1_version": res_a["commit"]["version_epoch"],
            "stage_2_version": res_b["commit"]["version_epoch"],
            "stage_1_top_sku": res_a["board"]["top_k"][0]["kit_sku"],
            "retracted_before_rollback": retract["revoked_now"][0]["candidate_key"],
            "rolled_back_to": rollback["rollback"]["restored_version"],
            "parity_all_match": parity["all_match"],
            "offset_invariance_ok": parity["offset_invariance_ok"],
            "active_state": self.inspect_state(),
        }

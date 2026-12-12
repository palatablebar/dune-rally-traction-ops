"""Six-mode parity probe, fault-replay runner, and tracemalloc O(N) benchmark."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
import math
import random
import time
import tracemalloc
from typing import Sequence

from dune_rally_traction.bogdown_drift_gate import BogdownDriftGateService, DriftPolicy
from dune_rally_traction.dune_shard_reduce import DuneShardReduceService, RankingWeights
from dune_rally_traction.gear_cand_intake import (
    DuneKitCandidate,
    GearCandIntakeService,
    IntakePolicy,
    SanitizedCandidate,
)
from dune_rally_traction.rally_ckpt_store import RallyCkptStoreService, compute_payload_hash
from dune_rally_traction.sand_slip_norm import SandSlipNormService
from dune_rally_traction.traction_parity_probe.contracts import (
    BenchMetrics,
    FaultReplayReport,
    ModeRunSummary,
    ParityAuditReport,
)
from dune_rally_traction.traction_rank_step import StepConfig, TractionRankStepService

SECTORS = ("erg_chebbi_north", "fesh_fesh_basin", "slip_face_ridge")
KIT_SKUS = (
    "psi12_cleat24_kevlar", "psi14_cleat20_nylon", "psi16_cleat18_alloy",
    "psi10_cleat28_carbon", "psi18_cleat14_steel", "psi13_cleat22_hybrid",
)


def generate_rally_candidates(
    count: int = 24, seed: int = 1522, cutoff_ts: int = 1735689600
) -> tuple[DuneKitCandidate, ...]:
    """Generate a deterministic synthetic batch of desert rally setup candidates."""
    rng = random.Random(seed)
    return tuple(
        DuneKitCandidate(
            stage_sector=SECTORS[i % len(SECTORS)],
            kit_sku=KIT_SKUS[i % len(KIT_SKUS)],
            req_seq=i + 1,
            tire_psi=round(rng.uniform(10.0, 26.0), 3),
            sand_shear_kpa=round(rng.uniform(14.0, 48.0), 3),
            axle_load_kg=round(rng.uniform(1650.0, 3100.0), 2),
            cleat_depth_mm=round(rng.uniform(12.0, 30.0), 2),
            sand_temp_c=round(rng.uniform(28.0, 56.0), 2),
            observed_ts=cutoff_ts - rng.randint(10, 3600),
            telemetry_label=round(rng.uniform(-0.8, 1.8), 4),
        )
        for i in range(count)
    )


class TractionParityProbeService:
    """Audits six-mode parity, executes fault replays, and benchmarks O(N) memory."""

    def __init__(
        self,
        intake_policy: IntakePolicy | None = None,
        weights: RankingWeights | None = None,
        step_config: StepConfig | None = None,
        drift_policy: DriftPolicy | None = None,
    ) -> None:
        self._intake = GearCandIntakeService(intake_policy or IntakePolicy())
        self._weights = weights or RankingWeights()
        self._step_config = step_config or StepConfig()
        self._drift_policy = drift_policy or DriftPolicy()
        self._reducer = DuneShardReduceService()

    def _run_mode(
        self, mode: str, raw_items: Sequence[DuneKitCandidate],
        batch_size: int | None, sharded_mode: bool = False,
    ) -> ModeRunSummary:
        accepted = self._intake.ingest(raw_items).accepted
        norm_svc = SandSlipNormService(version_epoch=self._weights.version_epoch)
        if sharded_mode:
            batches = [list(v) for v in self._intake.partition_by_shard(accepted).values() if v]
        elif batch_size is None:
            batches = [list(accepted)]
        else:
            batches = [list(accepted[i : i + batch_size]) for i in range(0, len(accepted), max(1, batch_size))]

        snap = norm_svc.normalize_batches(batches, version_epoch=self._weights.version_epoch)
        nodes, _ = self._reducer.reduce_all(snap.normalized, self._weights)
        drift = BogdownDriftGateService(self._drift_policy, version_epoch=self._weights.version_epoch)
        dec = drift.evaluate(
            self._weights.version_epoch, snap.sector_stats, snap.normalized, nodes
        )
        board = self._reducer.merge_shard_nodes(
            nodes, self._weights,
            quarantined_shards=set(dec.quarantined_shards),
            quarantined_keys=set(dec.quarantined_candidate_keys),
        )
        stepper = TractionRankStepService(self._weights, self._step_config)
        if sharded_mode:
            by_shard: dict[int, list] = {}
            for entry in board.all_entries:
                by_shard.setdefault(entry.shard_id, []).append(entry)
            for sid in sorted(by_shard):
                stepper.stage_entries(f"shard_{sid}", by_shard[sid], self._weights.version_epoch)
        elif batch_size is not None:
            by_key = {e.candidate_key: e for e in board.all_entries}
            for idx, batch in enumerate(batches):
                entries = [by_key[c.candidate_key] for c in batch if c.candidate_key in by_key]
                if entries:
                    stepper.stage_entries(f"mb_{idx}", entries, self._weights.version_epoch)
        else:
            stepper.stage_entries("full_0", board.all_entries, self._weights.version_epoch)

        step_res = stepper.apply_staged_step(self._weights.version_epoch)
        return ModeRunSummary(
            mode=mode, total_scored=board.total_scored, total_score_sum=board.total_score_sum,
            mean_score=board.mean_score, top_k_skus=tuple(e.kit_sku for e in board.top_k_entries),
            board_digest=board.board_digest, step_digest=step_res.step_digest,
            updated_w_flotation=step_res.updated_weights.w_flotation,
            updated_w_slip=step_res.updated_weights.w_slip,
            updated_w_bias=step_res.updated_weights.w_bias,
        )

    def _check_large_offset_invariance(self, accepted: Sequence[SanitizedCandidate]) -> bool:
        offset = Decimal("1000000000")
        snap_base = SandSlipNormService(0).normalize_batches([list(accepted)], version_epoch=0)
        shifted = [
            replace(
                c,
                flotation_raw=format(Decimal(c.flotation_raw) + offset, "f"),
                slip_raw=format(Decimal(c.slip_raw) + offset, "f"),
            )
            for c in accepted
        ]
        snap_shift = SandSlipNormService(0).normalize_batches([shifted], version_epoch=0)
        return snap_base.global_digest == snap_shift.global_digest

    def verify_six_mode_parity(
        self, candidates: Sequence[DuneKitCandidate] | None = None, seed: int = 1522
    ) -> ParityAuditReport:
        """Verify identical board, score sum, Top-K, and gradients across 6 modes."""
        cutoff = self._intake.policy.stage_brief_cutoff_ts
        base_items = list(
            candidates if candidates is not None
            else generate_rally_candidates(count=18, seed=seed, cutoff_ts=cutoff)
        )
        rng = random.Random(seed + 7)
        shuffled = list(base_items)
        rng.shuffle(shuffled)
        noise = [
            DuneKitCandidate("erg_chebbi_north", "pad_0", 9001, 14.0, 20.0, 2000.0, 18.0, 40.0, cutoff - 5, 0.5, is_padded=True),
            DuneKitCandidate("fesh_fesh_basin", "dmg_1", 9002, 14.0, 20.0, 2000.0, 18.0, 40.0, cutoff - 5, 0.5, slot_damaged=True),
            DuneKitCandidate("slip_face_ridge", "nan_2", 9003, math.nan, 20.0, 2000.0, 18.0, 40.0, cutoff - 5, 0.5),
            DuneKitCandidate("slip_face_ridge", "fut_3", 9004, 15.0, 20.0, 2000.0, 18.0, 40.0, cutoff + 999, 0.5),
        ]
        padded = list(base_items) + noise
        rng.shuffle(padded)

        summaries = (
            self._run_mode("single", base_items, batch_size=1),
            self._run_mode("micro", base_items, batch_size=3),
            self._run_mode("full", base_items, batch_size=None),
            self._run_mode("shuffled", shuffled, batch_size=4),
            self._run_mode("sharded", base_items, batch_size=None, sharded_mode=True),
            self._run_mode("padded", padded, batch_size=5),
        )
        ref = summaries[0]
        mismatches = tuple(
            f"{s.mode}:board={s.board_digest},step={s.step_digest}"
            for s in summaries[1:]
            if (s.board_digest, s.step_digest, s.top_k_skus, s.total_score_sum)
            != (ref.board_digest, ref.step_digest, ref.top_k_skus, ref.total_score_sum)
        )
        accepted = self._intake.ingest(base_items).accepted
        offset_ok = self._check_large_offset_invariance(accepted) if accepted else True
        return ParityAuditReport(
            all_match=(not mismatches and offset_ok), reference_digest=ref.board_digest,
            offset_invariance_ok=offset_ok, modes=summaries, mismatches=mismatches,
        )

    def run_fault_replay(self, seed: int = 1522) -> FaultReplayReport:
        """Exercise 6-mode parity, late retraction, rollback fencing, conflicts, and quarantine."""
        parity = self.verify_six_mode_parity(seed=seed)
        sanitized = self._intake.ingest(generate_rally_candidates(count=15, seed=seed)).accepted
        norm_svc = SandSlipNormService(0)
        snap = norm_svc.normalize_batches([list(sanitized)], version_epoch=0)
        nodes, board = self._reducer.reduce_all(snap.normalized, self._weights)
        top_key = board.top_k_entries[0].candidate_key
        retracted = self._reducer.retract_keys(board, self._weights, [top_key])
        retraction_ok = (
            retracted.total_scored == board.total_scored - 1
            and all(e.candidate_key != top_key for e in retracted.all_entries)
        )

        store = RallyCkptStoreService(":memory:")
        try:
            store.ensure_genesis(json.dumps(self._weights.to_dict(), sort_keys=True), "{}")
            stepper = TractionRankStepService(self._weights, self._step_config)
            drift = BogdownDriftGateService(DriftPolicy(), version_epoch=0)
            stepper.stage_entries("b1", board.all_entries[:6], expected_version=0)
            step1 = stepper.apply_staged_step(expected_version=0, next_version=1)
            base1 = json.dumps(drift.commit_baseline(1, snap.sector_stats), sort_keys=True)
            w1_json = json.dumps(step1.updated_weights.to_dict(), sort_keys=True)
            h_ok, h_bad = compute_payload_hash(["b1", 1]), compute_payload_hash(["b1", 999])
            c1 = store.commit_batch("b1", 0, h_ok, 6, w1_json, board.board_digest, base1)
            c1_rep = store.commit_batch("b1", 0, h_ok, 6, w1_json, board.board_digest, base1)
            c1_bad = store.commit_batch("b1", 0, h_bad, 6, w1_json, board.board_digest, base1)
            conflict_guard_ok = (c1.status, c1_rep.status, c1_bad.status) == ("committed", "replayed", "conflict")

            stepper.stage_entries("b2_dirty", board.all_entries[6:], expected_version=1)
            rb = store.rollback_to_version(0)
            wiped = stepper.rollback_to_version(0, RankingWeights.from_dict(json.loads(rb.restored_weights_json)))
            norm_svc.reset_for_version(0)
            drift.fence_and_reset(0, json.loads(rb.restored_baseline_json))
            stale_blocked = False
            try:
                stepper.stage_entries("stale_v1", board.all_entries[:2], expected_version=1)
            except ValueError:
                stale_blocked = True
            rollback_fencing_ok = (
                rb.restored_version == 0 and wiped == 1 and stepper.staged_count == 0
                and norm_svc.version_epoch == 0 and drift.active_version == 0 and stale_blocked
            )
        finally:
            store.close()

        strict_drift = BogdownDriftGateService(DriftPolicy(max_outlier_z="1.10"), version_epoch=0)
        dec = strict_drift.evaluate(0, snap.sector_stats, snap.normalized, nodes)
        q_board = self._reducer.merge_shard_nodes(nodes, self._weights, quarantined_shards=set(dec.quarantined_shards))
        quarantine_ok = len(dec.quarantined_shards) > 0 and q_board.total_scored < board.total_scored
        bogdown_screen_ok, bogdown_evidence = self._replay_bogdown_screen(seed)
        all_passed = all((
            parity.all_match, retraction_ok, rollback_fencing_ok, conflict_guard_ok,
            quarantine_ok, bogdown_screen_ok,
        ))
        return FaultReplayReport(
            all_passed=all_passed, parity_ok=parity.all_match, retraction_ok=retraction_ok,
            rollback_fencing_ok=rollback_fencing_ok, conflict_guard_ok=conflict_guard_ok,
            quarantine_ok=quarantine_ok, bogdown_screen_ok=bogdown_screen_ok,
            details={
                "reference_digest": parity.reference_digest, "retracted_key": top_key,
                "quarantined_shards": ",".join(str(s) for s in dec.quarantined_shards),
                **bogdown_evidence,
            },
        )

    def _replay_bogdown_screen(self, seed: int) -> tuple[bool, dict[str, str]]:
        """Replay a soft-sand batch with high-PSI bogdown offenders end to end.

        Verifies that the candidate-level screen quarantines exactly the
        high-PSI offenders, that sharded and whole-batch executions agree
        bit-for-bit under the screen, that the ratio cap bounds quarantine
        without draining the candidate pool, and that quarantined offenders
        cannot move the ranking weights through the gradient step.
        """
        cutoff = self._intake.policy.stage_brief_cutoff_ts
        good = list(generate_rally_candidates(count=12, seed=seed + 31, cutoff_ts=cutoff))
        bad = [
            DuneKitCandidate(
                stage_sector=SECTORS[i % len(SECTORS)], kit_sku=f"psi40_bogdown_{i}",
                req_seq=500 + i, tire_psi=40.0, sand_shear_kpa=12.0, axle_load_kg=3000.0,
                cleat_depth_mm=8.0, sand_temp_c=58.0, observed_ts=cutoff - 60,
                telemetry_label=-1.5,
            )
            for i in range(3)
        ]
        accepted = self._intake.ingest(good + bad).accepted

        def _screen(batches: list[list[SanitizedCandidate]]):
            snap = SandSlipNormService(0).normalize_batches(batches, version_epoch=0)
            nodes, _ = self._reducer.reduce_all(snap.normalized, self._weights)
            gate = BogdownDriftGateService(self._drift_policy, version_epoch=0)
            dec = gate.evaluate(0, snap.sector_stats, snap.normalized, nodes)
            board = self._reducer.merge_shard_nodes(
                nodes, self._weights,
                quarantined_shards=set(dec.quarantined_shards),
                quarantined_keys=set(dec.quarantined_candidate_keys),
            )
            return nodes, dec, board

        nodes_full, dec_full, board_full = _screen([list(accepted)])
        shard_batches = [list(v) for v in self._intake.partition_by_shard(accepted).values() if v]
        _, dec_shard, board_shard = _screen(shard_batches)

        expected_bad = {
            f"{SECTORS[i % len(SECTORS)]}|psi40_bogdown_{i}|{500 + i}" for i in range(3)
        }
        screened_keys = set(dec_full.quarantined_candidate_keys)
        board_keys = {e.candidate_key for e in board_full.all_entries}

        kept_stepper = TractionRankStepService(self._weights, self._step_config)
        kept_stepper.stage_entries("kept", board_full.all_entries, 0)
        kept_digest = kept_stepper.apply_staged_step(0).step_digest
        all_entries = [e for n in nodes_full for e in n.entries]
        all_stepper = TractionRankStepService(self._weights, self._step_config)
        all_stepper.stage_entries("all", all_entries, 0)
        all_digest = all_stepper.apply_staged_step(0).step_digest

        cap_good = list(generate_rally_candidates(count=4, seed=seed + 77, cutoff_ts=cutoff))
        cap_bad = [
            DuneKitCandidate(
                stage_sector=SECTORS[i % len(SECTORS)], kit_sku=f"psi41_sink_{i}",
                req_seq=600 + i, tire_psi=41.0, sand_shear_kpa=11.0, axle_load_kg=3100.0,
                cleat_depth_mm=7.0, sand_temp_c=59.0, observed_ts=cutoff - 30,
                telemetry_label=-1.2,
            )
            for i in range(8)
        ]
        cap_accepted = self._intake.ingest(cap_good + cap_bad).accepted
        _, dec_cap, board_cap = _screen([list(cap_accepted)])
        cap_limit = int(len(cap_accepted) * float(self._drift_policy.max_quarantine_ratio))

        ok = (
            screened_keys == expected_bad
            and dec_full.quarantined_candidate_keys == dec_shard.quarantined_candidate_keys
            and board_full.board_digest == board_shard.board_digest
            and not (board_keys & expected_bad)
            and len(board_full.top_k_entries) == min(self._weights.top_k, len(board_full.all_entries))
            and kept_digest != all_digest
            and len(dec_cap.quarantined_candidates) == cap_limit
            and 0 < board_cap.total_scored == len(cap_accepted) - cap_limit
        )
        evidence = {
            "bogdown_quarantined_keys": ",".join(dec_full.quarantined_candidate_keys),
            "bogdown_screen_board_digest": board_full.board_digest,
            "bogdown_cap_quarantined": str(len(dec_cap.quarantined_candidates)),
        }
        return ok, evidence

    def run_memory_benchmark(
        self, items: int = 240, batches: int = 8, seed: int = 1522
    ) -> BenchMetrics:
        """Benchmark throughput, P95 batch latency, and tracemalloc O(N) peak memory."""
        total_items = max(1, int(items))
        total_batches = max(1, min(int(batches), total_items))
        dataset = generate_rally_candidates(count=total_items, seed=seed)
        per_batch = max(1, (total_items + total_batches - 1) // total_batches)
        chunks = [dataset[i : i + per_batch] for i in range(0, total_items, per_batch)]

        latencies: list[float] = []
        drift_gate = BogdownDriftGateService(self._drift_policy, version_epoch=0)
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            for chunk in chunks:
                bt0 = time.perf_counter()
                rep = self._intake.ingest(chunk)
                snap = SandSlipNormService(0).normalize_batches([list(rep.accepted)], version_epoch=0)
                nodes, _ = self._reducer.reduce_all(snap.normalized, self._weights)
                dec = drift_gate.evaluate(0, snap.sector_stats, snap.normalized, nodes)
                self._reducer.merge_shard_nodes(
                    nodes, self._weights,
                    quarantined_shards=set(dec.quarantined_shards),
                    quarantined_keys=set(dec.quarantined_candidate_keys),
                )
                latencies.append((time.perf_counter() - bt0) * 1000.0)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        sorted_lat = sorted(latencies)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]
        peak_kib = peak_bytes / 1024.0
        return BenchMetrics(
            items=total_items, batches=len(chunks), elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(total_items / (elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95_ms, 3), peak_memory_kib=round(peak_kib, 2),
            memory_bytes_per_item=round(peak_bytes / float(total_items), 2),
            linear_memory_ok=peak_kib < max(512.0, total_items * 6.0),
        )

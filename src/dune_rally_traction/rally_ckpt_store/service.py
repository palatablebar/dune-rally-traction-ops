"""SQLite WAL checkpoint ledger with optimistic concurrency and rollback."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Sequence

from dune_rally_traction.rally_ckpt_store.contracts import (
    CommitOutcome,
    RallyVersionRecord,
    RevokedSetupRecord,
    RollbackOutcome,
    TractionCommitRecord,
)

_SCHEMA_SQL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS rally_versions ("
    "version_epoch INTEGER PRIMARY KEY, parent_version INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, board_digest TEXT NOT NULL, "
    "baseline_json TEXT NOT NULL, status TEXT NOT NULL, created_seq INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS traction_commits ("
    "batch_key TEXT PRIMARY KEY, version_epoch INTEGER NOT NULL, "
    "payload_hash TEXT NOT NULL, item_count INTEGER NOT NULL, "
    "board_digest TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, commit_seq INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS revoked_setups ("
    "candidate_key TEXT PRIMARY KEY, revoked_at_version INTEGER NOT NULL, reason TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL)",
)


def compute_payload_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 digest of a JSON-serializable payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class RallyCkptStoreService:
    """Transactional SQLite WAL store for rally_versions, traction_commits, and revocations."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            yield cur
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
        finally:
            cur.close()

    def _init_schema(self) -> str:
        cur = self._conn.cursor()
        try:
            mode_row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row else "unknown"
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=5000")
        finally:
            cur.close()
        with self._immediate_tx() as tx:
            for stmt in _SCHEMA_SQL:
                tx.execute(stmt)
        return mode

    def ensure_genesis(
        self, weights_json: str, baseline_json: str = "{}", board_digest: str = "genesis"
    ) -> RallyVersionRecord:
        """Initialize epoch 0 in rally_versions if the ledger is empty."""
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT * FROM rally_versions WHERE version_epoch = 0").fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO rally_versions VALUES (0, 0, ?, ?, ?, 'active', 0)",
                    (weights_json, board_digest, baseline_json),
                )
                cur.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_version', '0')")
                cur.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('next_seq', '1')")
                row = cur.execute("SELECT * FROM rally_versions WHERE version_epoch = 0").fetchone()
        return self._row_to_version(row)

    def _active_ver_tx(self, cur: sqlite3.Cursor) -> int:
        row = cur.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'active_version'").fetchone()
        if row is None:
            raise RuntimeError("ledger genesis not initialized")
        return int(row["meta_value"])

    def _next_seq_tx(self, cur: sqlite3.Cursor) -> int:
        row = cur.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'next_seq'").fetchone()
        seq = int(row["meta_value"]) if row else 1
        cur.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('next_seq', ?)", (str(seq + 1),))
        return seq

    def get_active_version(self) -> RallyVersionRecord:
        """Return the currently active rally version record."""
        row = self._conn.execute(
            "SELECT rv.* FROM rally_versions rv JOIN ledger_meta lm "
            "ON lm.meta_key = 'active_version' WHERE rv.version_epoch = CAST(lm.meta_value AS INTEGER)"
        ).fetchone()
        if row is None:
            raise RuntimeError("active rally version not found")
        return self._row_to_version(row)

    def get_version(self, version_epoch: int) -> RallyVersionRecord | None:
        row = self._conn.execute(
            "SELECT * FROM rally_versions WHERE version_epoch = ?", (int(version_epoch),)
        ).fetchone()
        return self._row_to_version(row) if row is not None else None

    def commit_batch(
        self, batch_key: str, expected_version: int, payload_hash: str,
        item_count: int, weights_json: str, board_digest: str, baseline_json: str,
    ) -> CommitOutcome:
        """Atomically commit a ranking batch with idempotency and optimistic locking."""
        clean_key = batch_key.strip()
        if not clean_key:
            raise ValueError("batch_key must be non-empty")
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM traction_commits WHERE batch_key = ?", (clean_key,)
            ).fetchone()
            if existing is not None:
                same = existing["payload_hash"] == payload_hash
                return CommitOutcome(
                    status="replayed" if same else "conflict",
                    version_epoch=int(existing["version_epoch"]),
                    batch_key=clean_key,
                    board_digest=str(existing["board_digest"]),
                    detail="idempotent_replay" if same else "payload_hash_mismatch",
                    commit_seq=int(existing["commit_seq"]),
                )
            active_ver = self._active_ver_tx(cur)
            if int(expected_version) != active_ver:
                return CommitOutcome(
                    status="stale_version", version_epoch=active_ver, batch_key=clean_key,
                    board_digest="", detail=f"expected_{expected_version}_actual_{active_ver}",
                )
            mx = cur.execute("SELECT MAX(version_epoch) AS mx FROM rally_versions").fetchone()["mx"]
            new_ver = int(mx) + 1 if mx is not None else 1
            seq = self._next_seq_tx(cur)
            cur.execute("UPDATE rally_versions SET status = 'committed' WHERE version_epoch = ?", (active_ver,))
            cur.execute(
                "INSERT INTO rally_versions VALUES (?, ?, ?, ?, ?, 'active', ?)",
                (new_ver, active_ver, weights_json, board_digest, baseline_json, seq),
            )
            cur.execute(
                "INSERT INTO traction_commits VALUES (?, ?, ?, ?, ?, 0, ?)",
                (clean_key, new_ver, payload_hash, int(item_count), board_digest, seq),
            )
            cur.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_version', ?)", (str(new_ver),))
            return CommitOutcome(
                status="committed", version_epoch=new_ver, batch_key=clean_key,
                board_digest=board_digest, detail="committed_ok", commit_seq=seq,
            )

    def revoke_setups(
        self, candidate_keys: Sequence[str], reason: str = "late_retraction",
        retract_batch_key: str | None = None,
    ) -> tuple[RevokedSetupRecord, ...]:
        """Persist late setup revocations and optionally flag a batch commit retracted."""
        with self._immediate_tx() as cur:
            active_ver = self._active_ver_tx(cur)
            inserted: list[RevokedSetupRecord] = []
            for key in sorted({k.strip() for k in candidate_keys if k.strip()}):
                cur.execute("INSERT OR REPLACE INTO revoked_setups VALUES (?, ?, ?)", (key, active_ver, reason))
                inserted.append(RevokedSetupRecord(candidate_key=key, revoked_at_version=active_ver, reason=reason))
            if retract_batch_key:
                cur.execute("UPDATE traction_commits SET retracted = 1 WHERE batch_key = ?", (retract_batch_key.strip(),))
            return tuple(inserted)

    def rollback_to_version(self, target_version: int) -> RollbackOutcome:
        """Atomically roll back active version pointer and mark superseded epochs."""
        t_ver = int(target_version)
        with self._immediate_tx() as cur:
            target = cur.execute("SELECT * FROM rally_versions WHERE version_epoch = ?", (t_ver,)).fetchone()
            if target is None:
                raise KeyError(f"target version {t_ver} does not exist")
            if str(target["status"]) == "rolled_back":
                raise ValueError(f"target version {t_ver} was already rolled back")
            prev_active = self._active_ver_tx(cur)
            if t_ver > prev_active:
                raise ValueError("cannot roll forward to a newer version")
            later = cur.execute(
                "SELECT version_epoch FROM rally_versions WHERE version_epoch > ? ORDER BY version_epoch ASC",
                (t_ver,),
            ).fetchall()
            cur.execute("UPDATE rally_versions SET status = 'rolled_back' WHERE version_epoch > ?", (t_ver,))
            cur.execute("UPDATE rally_versions SET status = 'active' WHERE version_epoch = ?", (t_ver,))
            cur.execute("UPDATE traction_commits SET retracted = 1 WHERE version_epoch > ?", (t_ver,))
            retracted = cur.execute(
                "SELECT COUNT(*) AS cnt FROM traction_commits WHERE version_epoch > ?", (t_ver,)
            ).fetchone()["cnt"]
            cur.execute("DELETE FROM revoked_setups WHERE revoked_at_version > ?", (t_ver,))
            cur.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('active_version', ?)", (str(t_ver),))
            return RollbackOutcome(
                restored_version=t_ver, previous_version=prev_active,
                rolled_back_versions=tuple(int(r["version_epoch"]) for r in later),
                retracted_batches=int(retracted),
                restored_weights_json=str(target["weights_json"]),
                restored_baseline_json=str(target["baseline_json"]),
                restored_board_digest=str(target["board_digest"]),
            )

    def list_revoked_keys(self) -> tuple[str, ...]:
        rows = self._conn.execute("SELECT candidate_key FROM revoked_setups ORDER BY candidate_key ASC").fetchall()
        return tuple(str(r["candidate_key"]) for r in rows)

    def list_commits(self, limit: int = 20) -> tuple[TractionCommitRecord, ...]:
        rows = self._conn.execute(
            "SELECT * FROM traction_commits ORDER BY commit_seq DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return tuple(
            TractionCommitRecord(
                batch_key=str(r["batch_key"]), version_epoch=int(r["version_epoch"]),
                payload_hash=str(r["payload_hash"]), item_count=int(r["item_count"]),
                board_digest=str(r["board_digest"]), retracted=bool(r["retracted"]),
                commit_seq=int(r["commit_seq"]),
            )
            for r in rows
        )

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> RallyVersionRecord:
        return RallyVersionRecord(
            version_epoch=int(row["version_epoch"]), parent_version=int(row["parent_version"]),
            weights_json=str(row["weights_json"]), board_digest=str(row["board_digest"]),
            baseline_json=str(row["baseline_json"]), status=str(row["status"]),
            created_seq=int(row["created_seq"]),
        )

"""Unit tests for rally_ckpt_store SQLite WAL ledger, concurrency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from dune_rally_traction.rally_ckpt_store import (
    RallyCkptStoreService,
    compute_payload_hash,
)


class TestRallyCkptStore(unittest.TestCase):
    """Tests SQLite WAL persistence, optimistic locking, idempotency, and rollback."""

    def test_file_backed_ledger_enables_wal_and_genesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "rally.sqlite3")
            store = RallyCkptStoreService(db_path)
            try:
                self.assertEqual(store.journal_mode, "wal")
                g = store.ensure_genesis('{"w_bias":"0.1"}', "{}")
                self.assertEqual(g.version_epoch, 0)
                self.assertEqual(store.get_active_version().version_epoch, 0)
            finally:
                store.close()

    def test_idempotent_replay_and_payload_conflict_detection(self) -> None:
        store = RallyCkptStoreService(":memory:")
        try:
            store.ensure_genesis('{"w":0}', "{}")
            h1 = compute_payload_hash({"items": [1, 2]})
            h2 = compute_payload_hash({"items": [1, 3]})

            c1 = store.commit_batch("batch_a", 0, h1, 2, '{"w":1}', "dig_1", '{"s":"1"}')
            self.assertEqual(c1.status, "committed")
            self.assertEqual(c1.version_epoch, 1)

            c_replay = store.commit_batch("batch_a", 0, h1, 2, '{"w":1}', "dig_1", '{"s":"1"}')
            self.assertEqual(c_replay.status, "replayed")
            self.assertEqual(c_replay.version_epoch, 1)

            c_conflict = store.commit_batch("batch_a", 0, h2, 2, '{"w":9}', "dig_9", '{"s":"9"}')
            self.assertEqual(c_conflict.status, "conflict")
            self.assertEqual(store.get_active_version().version_epoch, 1)
        finally:
            store.close()

    def test_optimistic_version_concurrency_rejects_stale_writer(self) -> None:
        store = RallyCkptStoreService(":memory:")
        try:
            store.ensure_genesis('{"w":0}', "{}")
            ok = store.commit_batch("b1", 0, "h1", 4, '{"w":1}', "d1", "{}")
            self.assertEqual(ok.status, "committed")
            stale = store.commit_batch("b2", 0, "h2", 4, '{"w":2}', "d2", "{}")
            self.assertEqual(stale.status, "stale_version")
            self.assertEqual(store.get_active_version().version_epoch, 1)
        finally:
            store.close()

    def test_late_revocation_persists_and_marks_batch_retracted(self) -> None:
        store = RallyCkptStoreService(":memory:")
        try:
            store.ensure_genesis('{"w":0}', "{}")
            store.commit_batch("b1", 0, "h1", 3, '{"w":1}', "d1", "{}")
            rev = store.revoke_setups(
                ["erg|k1|1", "erg|k2|2"],
                reason="cleat_fracture",
                retract_batch_key="b1",
            )
            self.assertEqual(len(rev), 2)
            self.assertEqual(store.list_revoked_keys(), ("erg|k1|1", "erg|k2|2"))
            commits = store.list_commits()
            self.assertTrue(commits[0].retracted)
        finally:
            store.close()

    def test_rollback_restores_target_version_and_clears_newer_revocations(self) -> None:
        store = RallyCkptStoreService(":memory:")
        try:
            store.ensure_genesis('{"w":0}', '{"s":"0"}')
            store.commit_batch("b1", 0, "h1", 3, '{"w":1}', "d1", '{"s":"1"}')
            store.commit_batch("b2", 1, "h2", 3, '{"w":2}', "d2", '{"s":"2"}')
            store.revoke_setups(["erg|late|9"], reason="after_v2")

            rb = store.rollback_to_version(1)
            self.assertEqual(rb.restored_version, 1)
            self.assertEqual(rb.rolled_back_versions, (2,))
            self.assertEqual(rb.restored_weights_json, '{"w":1}')
            self.assertEqual(store.get_active_version().version_epoch, 1)
            self.assertEqual(store.list_revoked_keys(), ())
            self.assertEqual(store.get_version(2).status, "rolled_back")
        finally:
            store.close()

    def test_rollback_invalid_or_already_rolled_back_version_raises(self) -> None:
        store = RallyCkptStoreService(":memory:")
        try:
            store.ensure_genesis('{"w":0}', "{}")
            store.commit_batch("b1", 0, "h1", 2, '{"w":1}', "d1", "{}")
            with self.assertRaises(KeyError):
                store.rollback_to_version(99)
            store.rollback_to_version(0)
            with self.assertRaises(ValueError):
                store.rollback_to_version(1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()

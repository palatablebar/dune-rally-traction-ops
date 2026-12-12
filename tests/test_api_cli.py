"""Unit tests for top-level pipeline, HTTP API dispatcher, ephemeral HTTP, and CLI."""

from __future__ import annotations

from dataclasses import asdict
import json
import threading
import unittest
from urllib.request import urlopen

from dune_rally_traction.cli import run_cli_command
from dune_rally_traction.http_api import RallyApiDispatcher, create_http_server
from dune_rally_traction.pipeline import DuneRallyPipeline
from dune_rally_traction.traction_parity_probe import generate_rally_candidates


class TestApiAndCli(unittest.TestCase):
    """Tests direct HTTP routing, live ephemeral-port smoke, and CLI commands."""

    def setUp(self) -> None:
        self.pipeline = DuneRallyPipeline(db_path=":memory:")
        self.dispatcher = RallyApiDispatcher(self.pipeline)
        self.sample_dicts = [
            asdict(c) for c in generate_rally_candidates(count=8, seed=1522)
        ]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        status_h, health = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_version"], 0)

        status_r, routes = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = [r["path"] for r in routes["routes"]]
        self.assertIn("/api/v1/rally/rank", paths)
        self.assertIn("/api/v1/rally/rollback", paths)

    def test_rank_replay_conflict_and_state_dispatch(self) -> None:
        body = json.dumps({"batch_key": "stage_1", "candidates": self.sample_dicts}).encode("utf-8")
        st1, res1 = self.dispatcher.dispatch("POST", "/api/v1/rally/rank", body)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["commit"]["status"], "committed")
        self.assertEqual(res1["commit"]["version_epoch"], 1)

        st_rep, res_rep = self.dispatcher.dispatch("POST", "/api/v1/rally/rank", body)
        self.assertEqual(st_rep, 200)
        self.assertEqual(res_rep["commit"]["status"], "replayed")

        bad_body = json.dumps(
            {"batch_key": "stage_1", "candidates": self.sample_dicts[:4]}
        ).encode("utf-8")
        st_conf, res_conf = self.dispatcher.dispatch("POST", "/api/v1/rally/rank", bad_body)
        self.assertEqual(st_conf, 409)
        self.assertEqual(res_conf["commit"]["status"], "conflict")

        st_state, state = self.dispatcher.dispatch("GET", "/api/v1/rally/state")
        self.assertEqual(st_state, 200)
        self.assertEqual(state["active_version"], 1)

    def test_rollback_and_parity_endpoints(self) -> None:
        b1 = json.dumps({"batch_key": "rb_1", "candidates": self.sample_dicts}).encode("utf-8")
        self.dispatcher.dispatch("POST", "/api/v1/rally/rank", b1)

        rb_body = json.dumps({"target_version": 0}).encode("utf-8")
        st_rb, rb = self.dispatcher.dispatch("POST", "/api/v1/rally/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["rollback"]["restored_version"], 0)
        self.assertEqual(rb["fenced_modules"]["sand_slip_norm_version"], 0)
        self.assertEqual(rb["fenced_modules"]["traction_rank_step_version"], 0)
        self.assertEqual(rb["fenced_modules"]["bogdown_drift_gate_version"], 0)

        st_par, par = self.dispatcher.dispatch(
            "POST", "/api/v1/rally/parity", json.dumps({"seed": 1522}).encode("utf-8")
        )
        self.assertEqual(st_par, 200)
        self.assertTrue(par["all_match"])

    def test_invalid_route_and_bad_payload_return_4xx(self) -> None:
        st_404, _ = self.dispatcher.dispatch("GET", "/does/not/exist")
        self.assertEqual(st_404, 404)
        st_400, _ = self.dispatcher.dispatch("POST", "/api/v1/rally/rank", b"{bad json")
        self.assertEqual(st_400, 400)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            server.dispatcher.pipeline.close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_fault_replay(self) -> None:
        code_d, out_d = run_cli_command(["demo", "--seed", "1522"])
        self.assertEqual(code_d, 0)
        self.assertTrue(out_d["parity_all_match"])
        self.assertEqual(out_d["rolled_back_to"], 1)

        code_f, out_f = run_cli_command(["fault-replay", "--seed", "1522"])
        self.assertEqual(code_f, 0)
        self.assertTrue(out_f["all_passed"])

    def test_cli_bench_subcommand(self) -> None:
        code_b, out_b = run_cli_command(["bench", "--items", "48", "--batches", "4"])
        self.assertEqual(code_b, 0)
        self.assertEqual(out_b["items"], 48)
        self.assertTrue(out_b["linear_memory_ok"])


if __name__ == "__main__":
    unittest.main()

"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from dune_rally_traction.http_api import create_http_server
from dune_rally_traction.pipeline import DuneRallyPipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for dune_rally_traction."""
    parser = argparse.ArgumentParser(
        prog="dune_rally_traction",
        description="Desert rally tire-pressure and recovery-board micro-batch ranking engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run ranking, retraction, rollback, and parity demo.")
    p_demo.add_argument("--seed", type=int, default=1522, help="Deterministic dataset seed.")
    p_demo.add_argument("--db", type=str, default=":memory:", help="SQLite ledger path.")
    p_demo.add_argument("--config", type=str, default=None, help="Optional config JSON path.")

    p_bench = sub.add_parser("bench", help="Run O(N) tracemalloc memory and latency benchmark.")
    p_bench.add_argument("--items", type=int, default=240, help="Total candidate items.")
    p_bench.add_argument("--batches", type=int, default=8, help="Number of micro-batches.")
    p_bench.add_argument("--seed", type=int, default=1522, help="Deterministic dataset seed.")
    p_bench.add_argument("--config", type=str, default=None, help="Optional config JSON path.")

    p_fault = sub.add_parser(
        "fault-replay",
        help="Verify six-mode parity, retraction, rollback fencing, conflicts, and quarantine.",
    )
    p_fault.add_argument("--seed", type=int, default=1522, help="Deterministic dataset seed.")
    p_fault.add_argument("--config", type=str, default=None, help="Optional config JSON path.")

    p_serve = sub.add_parser("serve", help="Start standard-library multi-threaded HTTP server.")
    p_serve.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    p_serve.add_argument(
        "--db",
        type=str,
        default=os.environ.get("DUNE_RALLY_DB", ":memory:"),
        help="SQLite ledger file path.",
    )
    p_serve.add_argument("--config", type=str, default=None, help="Optional config JSON path.")
    return parser


def _emit_json(payload: dict[str, object]) -> None:
    """Write deterministic indented JSON to stdout."""
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    sys.stdout.flush()


def run_cli_command(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object]]:
    """Execute a CLI subcommand and return (exit_code, output_payload)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = DuneRallyPipeline(db_path=args.db, config_path=args.config)
        try:
            result = pipe.run_demo(seed=args.seed)
        finally:
            pipe.close()
        return 0, result

    if args.command == "bench":
        pipe = DuneRallyPipeline(db_path=":memory:", config_path=args.config)
        try:
            result = pipe.run_benchmark(
                items=args.items, batches=args.batches, seed=args.seed
            )
        finally:
            pipe.close()
        return 0, result

    if args.command == "fault-replay":
        pipe = DuneRallyPipeline(db_path=":memory:", config_path=args.config)
        try:
            result = pipe.run_fault_replay(seed=args.seed)
        finally:
            pipe.close()
        code = 0 if bool(result.get("all_passed", False)) else 1
        return code, result

    if args.command == "serve":
        server = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            config_path=args.config,
        )
        host_bound, port_bound = server.server_address[:2]
        banner = {
            "status": "listening",
            "host": str(host_bound),
            "port": int(port_bound),
            "db_path": str(args.db),
        }
        _emit_json(banner)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.dispatcher.pipeline.close()
        return 0, banner

    return 2, {"error": f"unsupported_command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point returning POSIX exit code."""
    code, payload = run_cli_command(argv)
    if payload.get("status") != "listening":
        _emit_json(payload)
    return code

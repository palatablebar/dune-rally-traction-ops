"""Standard-library multi-threaded HTTP API and testable request dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any
from urllib.parse import urlparse

from dune_rally_traction.pipeline import DuneRallyPipeline

ROUTES_SPEC: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rally version"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {"method": "POST", "path": "/api/v1/rally/rank", "summary": "Rank and commit traction batch"},
    {"method": "GET", "path": "/api/v1/rally/state", "summary": "Inspect ledger and model state"},
    {"method": "POST", "path": "/api/v1/rally/rollback", "summary": "Rollback rally version atomically"},
    {"method": "POST", "path": "/api/v1/rally/parity", "summary": "Execute six-mode parity audit"},
)


class RallyApiDispatcher:
    """In-process JSON HTTP request router testable without opening sockets."""

    def __init__(self, pipeline: DuneRallyPipeline) -> None:
        self._pipeline = pipeline
        self._lock = threading.Lock()

    @property
    def pipeline(self) -> DuneRallyPipeline:
        """Return underlying pipeline instance."""
        return self._pipeline

    def _decode_json(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body:
            return {}
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid_json_body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("json_body_must_be_object")
        return parsed

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, response_dict)."""
        verb = method.upper().strip()
        path = urlparse(raw_path).path.rstrip("/") or "/"

        with self._lock:
            try:
                if verb == "GET" and path == "/healthz":
                    st = self._pipeline.inspect_state()
                    return HTTPStatus.OK, {
                        "status": "ok",
                        "service": "dune_rally_traction",
                        "active_version": st["active_version"],
                        "top_k": st["weights"]["top_k"],
                    }

                if verb == "GET" and path == "/routes":
                    return HTTPStatus.OK, {"routes": list(ROUTES_SPEC)}

                if verb == "GET" and path == "/api/v1/rally/state":
                    return HTTPStatus.OK, self._pipeline.inspect_state()

                if verb == "POST" and path == "/api/v1/rally/rank":
                    payload = self._decode_json(body)
                    batch_key = str(payload.get("batch_key", "")).strip()
                    candidates = payload.get("candidates")
                    if not batch_key or not isinstance(candidates, list):
                        return HTTPStatus.BAD_REQUEST, {
                            "error": "batch_key and candidates list are required"
                        }
                    exp_ver = payload.get("expected_version")
                    apply_step = bool(payload.get("apply_step", True))
                    result = self._pipeline.rank_and_commit(
                        batch_key=batch_key,
                        raw_candidates=candidates,
                        expected_version=int(exp_ver) if exp_ver is not None else None,
                        apply_step=apply_step,
                    )
                    commit_status = result["commit"]["status"]
                    if commit_status in ("conflict", "stale_version"):
                        return HTTPStatus.CONFLICT, result
                    return HTTPStatus.OK, result

                if verb == "POST" and path == "/api/v1/rally/rollback":
                    payload = self._decode_json(body)
                    if "target_version" not in payload:
                        return HTTPStatus.BAD_REQUEST, {"error": "target_version is required"}
                    target = int(payload["target_version"])
                    result = self._pipeline.rollback_version(target)
                    return HTTPStatus.OK, result

                if verb == "POST" and path == "/api/v1/rally/parity":
                    payload = self._decode_json(body)
                    seed = int(payload.get("seed", 1522))
                    candidates = payload.get("candidates")
                    result = self._pipeline.run_parity_audit(
                        raw_candidates=candidates if isinstance(candidates, list) else None,
                        seed=seed,
                    )
                    return HTTPStatus.OK, result

                return HTTPStatus.NOT_FOUND, {"error": f"route_not_found: {verb} {path}"}
            except KeyError as exc:
                return HTTPStatus.NOT_FOUND, {"error": str(exc)}
            except (ValueError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}


class RallyHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared RallyApiDispatcher."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        dispatcher: RallyApiDispatcher,
    ) -> None:
        self.dispatcher = dispatcher
        super().__init__(server_address, _RallyRequestHandler)


class _RallyRequestHandler(BaseHTTPRequestHandler):
    """Minimal JSON HTTP request handler delegating to RallyApiDispatcher."""

    server: RallyHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        status, payload = self.server.dispatcher.dispatch(method, self.path, body)
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = ":memory:",
    config_path: str | None = None,
) -> RallyHTTPServer:
    """Instantiate a configured RallyHTTPServer ready for serve_forever()."""
    pipeline = DuneRallyPipeline(db_path=db_path, config_path=config_path)
    dispatcher = RallyApiDispatcher(pipeline)
    return RallyHTTPServer((host, int(port)), dispatcher)

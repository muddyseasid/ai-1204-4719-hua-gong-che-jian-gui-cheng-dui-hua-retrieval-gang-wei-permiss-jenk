"""Pure-stdlib ThreadingHTTPServer API for chemical workshop SOP retrieval and governance."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from sop_rag_sentinel.cli import ensure_seeded, open_service, resolve_config_path, resolve_sample_dir
from sop_rag_sentinel.core.sop_ledger import OptimisticLockConflictError
from sop_rag_sentinel.safety_transcript.contracts import ShiftQueryRequest
from sop_rag_sentinel.safety_transcript.service import SafetyTranscriptService
from sop_rag_sentinel.superseded_prune.contracts import EffectiveWindowOverlapError

ROUTE_TABLE: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness, SQLite WAL status, and policy epoch digest"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "POST", "path": "/api/ask", "summary": "Execute multi-turn shift SOP query with ACL & verification"},
    {"method": "POST", "path": "/api/supersede", "summary": "Supersede an SOP revision with optimistic locking"},
    {"method": "POST", "path": "/api/roles", "summary": "Update operator role/clearance/suspension with optimistic lock"},
    {"method": "GET", "path": "/api/revisions", "summary": "Inspect SOP revisions, tombstones, and overlap conflicts"},
    {"method": "GET", "path": "/api/transcripts", "summary": "Inspect persisted safety transcripts and hash chain status"},
]


def dispatch_request(
    service: SafetyTranscriptService,
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure request router shared by the HTTP handler and unit/integration tests."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query_params = parse_qs(parsed.query)
    verb = method.upper()
    payload = body if isinstance(body, dict) else {}

    if verb == "GET" and path == "/healthz":
        return (
            HTTPStatus.OK,
            {
                "status": "ok",
                "journal_mode": service.ledger.journal_mode(),
                "policy_epoch_digest": service.ledger.compute_policy_epoch_digest(),
                "cache_stats": service.ledger.cache_stats(),
            },
        )

    if verb == "GET" and path == "/routes":
        return HTTPStatus.OK, {"routes": ROUTE_TABLE}

    if verb == "GET" and path == "/api/revisions":
        doc_id = query_params.get("doc_id", [None])[0]
        revisions = service.ledger.list_revisions(doc_id=doc_id)
        tombstones = service.ledger.list_tombstones()
        conflicts = [c.to_dict() for c in service.pruner.detect_conflicts()]
        return (
            HTTPStatus.OK,
            {
                "policy_epoch_digest": service.ledger.compute_policy_epoch_digest(),
                "revisions": revisions,
                "tombstones": tombstones,
                "window_conflicts": conflicts,
            },
        )

    if verb == "GET" and path == "/api/transcripts":
        limit = int(query_params.get("limit", ["30"])[0])
        session_id = query_params.get("session_id", [None])[0]
        entries = service.list_transcripts(limit=limit, session_id=session_id)
        chain = service.verify_audit_chain()
        return (
            HTTPStatus.OK,
            {
                "count": len(entries),
                "chain_verification": chain.to_dict(),
                "transcripts": [e.to_dict() for e in entries],
            },
        )

    if verb == "POST" and path == "/api/ask":
        if "operator_id" not in payload or "query" not in payload:
            return HTTPStatus.BAD_REQUEST, {"error": "Fields 'operator_id' and 'query' are required"}
        try:
            req = ShiftQueryRequest.from_dict(payload)
            resp = service.ask_shift_question(req)
            return HTTPStatus.OK, resp.to_dict()
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}

    if verb == "POST" and path == "/api/supersede":
        required = ("old_rev_id", "expected_lock_version", "reason")
        missing = [k for k in required if k not in payload]
        if missing:
            return HTTPStatus.BAD_REQUEST, {"error": f"Missing required fields: {', '.join(missing)}"}
        try:
            receipt = service.pruner.supersede_revision(
                old_rev_id=str(payload["old_rev_id"]),
                expected_lock_version=int(payload["expected_lock_version"]),
                reason=str(payload["reason"]),
                new_revision=payload.get("new_revision"),
                superseded_at=payload.get("superseded_at"),
            )
            return HTTPStatus.OK, receipt.to_dict()
        except OptimisticLockConflictError as exc:
            return (
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "conflict_type": "OPTIMISTIC_LOCK_CONFLICT",
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except EffectiveWindowOverlapError as exc:
            return (
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "conflict_type": "EFFECTIVE_WINDOW_OVERLAP",
                    "conflicts": [c.to_dict() for c in exc.conflicts],
                },
            )

    if verb == "POST" and path == "/api/roles":
        required = ("operator_id", "expected_lock_version")
        missing = [k for k in required if k not in payload]
        if missing:
            return HTTPStatus.BAD_REQUEST, {"error": f"Missing required fields: {', '.join(missing)}"}
        try:
            updated = service.gatekeeper.update_operator_clearance(
                operator_id=str(payload["operator_id"]),
                expected_lock_version=int(payload["expected_lock_version"]),
                role=payload.get("role"),
                clearance_level=payload.get("clearance_level"),
                authorized_units=payload.get("authorized_units"),
                certifications=payload.get("certifications"),
                temporary_suspended=payload.get("temporary_suspended"),
            )
            return HTTPStatus.OK, updated
        except OptimisticLockConflictError as exc:
            return (
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "conflict_type": "OPTIMISTIC_LOCK_CONFLICT",
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )

    return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}


def make_handler(service: SafetyTranscriptService) -> type[BaseHTTPRequestHandler]:
    class SopSentinelHandler(BaseHTTPRequestHandler):
        def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatch_request(service, "GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            except json.JSONDecodeError as exc:
                self._write_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return
            status, payload = dispatch_request(service, "POST", self.path, body=body)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return SopSentinelHandler


def create_server(
    host: str,
    port: int,
    service: SafetyTranscriptService,
) -> ThreadingHTTPServer:
    handler_cls = make_handler(service)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SOP RAG Sentinel HTTP API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--sample-dir", default=None)
    args = parser.parse_args(argv)

    sample_dir = resolve_sample_dir(args.sample_dir)
    config_path = resolve_config_path(args.config)
    db_path = Path(
        args.db
        or os.environ.get("SOP_SENTINEL_DB")
        or str(Path(__file__).resolve().parents[2] / "data" / "sop_sentinel.sqlite3")
    )
    service = open_service(db_path, config_path)
    ensure_seeded(service, sample_dir)
    httpd = create_server(args.host, args.port, service)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

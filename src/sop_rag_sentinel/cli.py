"""Command-line interface for the chemical workshop SOP conversational retrieval engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from sop_rag_sentinel.core.sop_ledger import (
    OptimisticLockConflictError,
    SopLedger,
    load_policy_config,
)
from sop_rag_sentinel.manual_splitter.contracts import SopDocument
from sop_rag_sentinel.manual_splitter.service import ManualSplitterService
from sop_rag_sentinel.safety_transcript.contracts import ShiftQueryRequest
from sop_rag_sentinel.safety_transcript.service import SafetyTranscriptService
from sop_rag_sentinel.superseded_prune.contracts import EffectiveWindowOverlapError


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_sample_dir(sample_dir: str | None = None) -> Path:
    if sample_dir:
        return Path(sample_dir)
    env_dir = os.environ.get("SOP_SENTINEL_SAMPLE_DIR")
    if env_dir:
        return Path(env_dir)
    return default_project_root() / "sample_data"


def resolve_config_path(config_path: str | None = None) -> Path:
    if config_path:
        return Path(config_path)
    env_cfg = os.environ.get("SOP_SENTINEL_CONFIG")
    if env_cfg:
        return Path(env_cfg)
    return default_project_root() / "configs" / "sop_policy.json"


def open_service(db_path: str | Path, config_path: str | Path | None = None) -> SafetyTranscriptService:
    config = load_policy_config(resolve_config_path(str(config_path) if config_path else None))
    ledger = SopLedger(db_path=db_path, config=config)
    return SafetyTranscriptService(ledger=ledger)


def ensure_seeded(service: SafetyTranscriptService, sample_dir: Path) -> dict[str, Any]:
    if service.ledger.list_revisions():
        return {
            "already_seeded": True,
            "policy_epoch_digest": service.ledger.compute_policy_epoch_digest(),
        }
    baseline_path = sample_dir / "workshop_sop_baseline.json"
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    summary = service.ledger.seed_from_baseline(baseline_data)
    summary["already_seeded"] = False
    return summary


def run_demo_scenario(db_path: Path, sample_dir: Path, config_path: Path) -> dict[str, Any]:
    service = open_service(db_path, config_path)
    baseline = json.loads((sample_dir / "workshop_sop_baseline.json").read_text(encoding="utf-8"))
    notices = json.loads((sample_dir / "sop_revision_notices.json").read_text(encoding="utf-8"))
    seed_info = service.ledger.seed_from_baseline(baseline)

    dialogue_0 = baseline["baseline_dialogues"][0]
    req_v1 = ShiftQueryRequest.from_dict(dialogue_0)
    resp_v1_miss = service.ask_shift_question(req_v1)
    resp_v1_hit = service.ask_shift_question(req_v1)

    notice = notices["superseding_notices"][0]
    receipt = service.pruner.supersede_revision(
        old_rev_id=notice["superseded_rev_id"],
        expected_lock_version=int(notice["expected_lock_version"]),
        reason=notice["supersede_reason"],
        new_revision=notice["new_revision"],
    )

    req_v2 = ShiftQueryRequest(
        session_id=dialogue_0["session_id"],
        operator_id=dialogue_0["operator_id"],
        query=dialogue_0["query"],
        query_time="2026-11-26T09:15:00Z",
        history=tuple(dialogue_0["history"]),
    )
    resp_v2_recomputed = service.ask_shift_question(req_v2)

    dialogue_1 = baseline["baseline_dialogues"][1]
    resp_nitration = service.ask_shift_question(ShiftQueryRequest.from_dict(dialogue_1))

    return {
        "scenario": "demo",
        "seed": seed_info,
        "journal_mode": service.ledger.journal_mode(),
        "step_1_v1_query": resp_v1_miss.to_dict(),
        "step_2_v1_cached": {
            "transcript_id": resp_v1_hit.transcript_id,
            "cache_hit": resp_v1_hit.cache_hit,
            "cited_rev_ids": list(resp_v1_hit.cited_rev_ids),
        },
        "step_3_supersede_receipt": receipt.to_dict(),
        "step_4_v2_recomputed": resp_v2_recomputed.to_dict(),
        "step_5_nitration_lead": resp_nitration.to_dict(),
        "audit_summary": service.audit_summary(),
    }


def run_degraded_scenario(db_path: Path, sample_dir: Path, config_path: Path) -> dict[str, Any]:
    service = open_service(db_path, config_path)
    baseline = json.loads((sample_dir / "workshop_sop_baseline.json").read_text(encoding="utf-8"))
    notices = json.loads((sample_dir / "sop_revision_notices.json").read_text(encoding="utf-8"))
    degraded = json.loads((sample_dir / "degraded_shift_queries.json").read_text(encoding="utf-8"))

    service.ledger.seed_from_baseline(baseline)
    notice = notices["superseding_notices"][0]
    service.pruner.supersede_revision(
        old_rev_id=notice["superseded_rev_id"],
        expected_lock_version=int(notice["expected_lock_version"]),
        reason=notice["supersede_reason"],
        new_revision=notice["new_revision"],
    )

    results: list[dict[str, Any]] = []
    for case in degraded["cases"]:
        cid = case["case_id"]
        if cid in {"DEG-EX-UNAUTH", "DEG-TEMP-SUSPEND", "DEG-HAZARD-OOD", "DEG-LOOP-COREF"}:
            req = ShiftQueryRequest(
                session_id=f"DEG-{cid}",
                operator_id=case["operator_id"],
                query=case["query"],
                query_time=case["query_time"],
                history=tuple(case.get("history", [])),
            )
            resp = service.ask_shift_question(req)
            results.append(
                {
                    "case_id": cid,
                    "trap": case["trap"],
                    "verdict": resp.verdict,
                    "reason_code": resp.reason_code,
                    "refused": resp.refused,
                    "rewritten_query": resp.rewritten_query,
                    "cited_rev_ids": list(resp.cited_rev_ids),
                }
            )
        elif cid == "DEG-OVERLAP-WINDOW":
            try:
                service.pruner.register_revision(case["conflict_revision"], allow_overlap=False)
                results.append({"case_id": cid, "trap": case["trap"], "blocked": False})
            except EffectiveWindowOverlapError as exc:
                results.append(
                    {
                        "case_id": cid,
                        "trap": case["trap"],
                        "blocked": True,
                        "conflict_count": len(exc.conflicts),
                        "conflicts": [c.to_dict() for c in exc.conflicts],
                    }
                )
        elif cid == "DEG-STALE-LOCK":
            try:
                service.pruner.supersede_revision(
                    old_rev_id=case["rev_id"],
                    expected_lock_version=int(case["stale_lock_version"]),
                    reason="stale concurrent supersede test",
                )
                results.append({"case_id": cid, "trap": case["trap"], "rejected": False})
            except OptimisticLockConflictError as exc:
                results.append(
                    {
                        "case_id": cid,
                        "trap": case["trap"],
                        "rejected": True,
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    }
                )
        elif cid == "DEG-FULLWIDTH-CHEMICAL":
            splitter = ManualSplitterService.from_config(service.ledger.config)
            doc = SopDocument(
                doc_id="SOP-FW-CHECK",
                rev_id="SOP-FW-CHECK@v1",
                title="全角与化学式混排检测",
                workshop_unit="chlorination_unit_a",
                ex_zone="zone_1",
                min_clearance=2,
                effective_from="2026-01-01T00:00:00Z",
                effective_to=None,
                status="ACTIVE",
                lock_version=1,
                body=case["raw_sop_text"],
            )
            rep = splitter.split_document(doc)
            results.append(
                {
                    "case_id": cid,
                    "trap": case["trap"],
                    "chunk_count": rep.chunk_count,
                    "offset_verified": rep.offset_verified,
                    "exact_slices": [
                        {
                            "chunk_id": c.chunk_id,
                            "char_start": c.char_start,
                            "char_end": c.char_end,
                            "chemicals": list(c.chemical_formulas),
                        }
                        for c in rep.chunks
                    ],
                }
            )

    return {
        "scenario": "degraded",
        "cases_evaluated": len(results),
        "results": results,
        "audit_summary": service.audit_summary(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sop-rag-sentinel",
        description="Chemical workshop SOP conversational retrieval with clearance & revision invalidation.",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite WAL database file")
    parser.add_argument("--config", default=None, help="Path to sop_policy.json")
    parser.add_argument("--sample-dir", default=None, help="Directory holding sample_data JSON packs")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run baseline + revision superseding + cache invalidation walkthrough")
    sub.add_parser("degraded", help="Run dirty/degraded safety, ACL, overlap, and OOD refusal walkthrough")

    p_ask = sub.add_parser("ask", help="Execute a shift SOP query")
    p_ask.add_argument("--operator", required=True, help="Operator ID (e.g. OP-101, OP-204, OP-309)")
    p_ask.add_argument("--query", required=True, help="Shift query text")
    p_ask.add_argument("--session-id", default="CLI-SHIFT", help="Conversation session ID")
    p_ask.add_argument("--query-time", default="2026-11-26T12:00:00Z", help="ISO-8601 UTC timestamp")
    p_ask.add_argument("--history-json", default="[]", help="JSON list of prior dialogue turns")

    p_sup = sub.add_parser("supersede", help="Supersede an SOP revision with optimistic locking")
    p_sup.add_argument("--old-rev-id", required=True, help="Existing revision ID to supersede")
    p_sup.add_argument("--expected-lock-version", required=True, type=int, help="Expected lock_version")
    p_sup.add_argument("--reason", required=True, help="Superseding reason")
    p_sup.add_argument("--new-revision-json", default=None, help="Optional JSON string for replacement revision")

    p_role = sub.add_parser("set-role", help="Update operator role/clearance/suspension with optimistic lock")
    p_role.add_argument("--operator-id", required=True, help="Operator ID")
    p_role.add_argument("--expected-lock-version", required=True, type=int, help="Expected lock_version")
    p_role.add_argument("--role", default=None, help="New role name")
    p_role.add_argument("--clearance-level", type=int, default=None, help="New clearance level")
    p_role.add_argument(
        "--suspended",
        choices=("true", "false"),
        default=None,
        help="Set temporary suspension flag",
    )

    p_tr = sub.add_parser("transcript", help="Inspect safety transcripts and verify hash chain")
    p_tr.add_argument("--limit", type=int, default=20, help="Maximum transcripts to return")
    p_tr.add_argument("--session-id", default=None, help="Filter by session ID")
    p_tr.add_argument("--verify-chain", action="store_true", help="Include hash chain verification report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sample_dir = resolve_sample_dir(args.sample_dir)
    config_path = resolve_config_path(args.config)

    if args.command == "demo":
        if args.db:
            payload = run_demo_scenario(Path(args.db), sample_dir, config_path)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                payload = run_demo_scenario(Path(tmp) / "demo.sqlite3", sample_dir, config_path)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        if args.db:
            payload = run_degraded_scenario(Path(args.db), sample_dir, config_path)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                payload = run_degraded_scenario(Path(tmp) / "degraded.sqlite3", sample_dir, config_path)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    db_path = Path(args.db) if args.db else Path(
        os.environ.get("SOP_SENTINEL_DB", str(default_project_root() / "data" / "sop_sentinel.sqlite3"))
    )
    service = open_service(db_path, config_path)
    ensure_seeded(service, sample_dir)

    if args.command == "ask":
        history = json.loads(args.history_json)
        req = ShiftQueryRequest(
            session_id=args.session_id,
            operator_id=args.operator,
            query=args.query,
            query_time=args.query_time,
            history=tuple(history),
        )
        resp = service.ask_shift_question(req)
        print(json.dumps(resp.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "supersede":
        new_rev = json.loads(args.new_revision_json) if args.new_revision_json else None
        try:
            receipt = service.pruner.supersede_revision(
                old_rev_id=args.old_rev_id,
                expected_lock_version=args.expected_lock_version,
                reason=args.reason,
                new_revision=new_rev,
            )
            print(json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2))
            return 0
        except (OptimisticLockConflictError, EffectiveWindowOverlapError) as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2

    if args.command == "set-role":
        susp = None if args.suspended is None else (args.suspended == "true")
        try:
            res = service.gatekeeper.update_operator_clearance(
                operator_id=args.operator_id,
                expected_lock_version=args.expected_lock_version,
                role=args.role,
                clearance_level=args.clearance_level,
                temporary_suspended=susp,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        except OptimisticLockConflictError as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2

    if args.command == "transcript":
        entries = service.list_transcripts(limit=args.limit, session_id=args.session_id)
        out: dict[str, Any] = {
            "count": len(entries),
            "transcripts": [e.to_dict() for e in entries],
        }
        if args.verify_chain:
            out["chain_verification"] = service.verify_audit_chain().to_dict()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

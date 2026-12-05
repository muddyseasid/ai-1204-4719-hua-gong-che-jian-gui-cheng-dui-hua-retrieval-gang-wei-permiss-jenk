"""SQLite WAL state store for SOP revisions, ACL rules, tombstones, cache, and transcripts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class OptimisticLockConflictError(RuntimeError):
    """Raised when a state transition uses a stale optimistic lock version."""

    def __init__(
        self,
        entity_type: str,
        entity_id: str,
        expected_version: int,
        actual_version: int | None,
    ) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on {entity_type} '{entity_id}': "
            f"expected version {expected_version}, actual version {actual_version}"
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def default_policy_config() -> dict[str, Any]:
    return {
        "policy_version": "2026.12.01",
        "chunking": {"max_chars": 220, "overlap_chars": 36, "preserve_exact_offsets": True},
        "coref_beam": {
            "beam_width": 4,
            "max_steps": 6,
            "length_penalty_alpha": 0.75,
            "no_repeat_ngram_size": 2,
            "history_window": 4,
        },
        "retrieval": {
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "fusion_method": "rrf",
            "rrf_k": 60,
            "lexical_weight": 0.52,
            "dense_weight": 0.48,
            "top_k": 5,
            "feature_dim": 64,
        },
        "verification": {
            "default_temperature": 1.85,
            "abstain_threshold": 0.62,
            "min_clause_support": 0.55,
            "ece_bins": 10,
            "hazard_verbs": [
                "短接联锁",
                "旁路急停",
                "强行开阀",
                "关闭泄压阀",
                "超温运行",
                "超压投料",
                "拆除防爆罩",
                "直接混合",
                "解除SIS",
                "屏蔽报警",
            ],
        },
        "acl_priority_table": {
            "TEMP_SUSPEND_DENY": 1000,
            "EX_ZONE_DENY": 900,
            "CLEARANCE_DENY": 800,
            "UNIT_ALLOW": 500,
            "DEFAULT_DENY": 0,
        },
    }


def load_policy_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        return default_policy_config()
    path = Path(config_path)
    if not path.is_file():
        return default_policy_config()
    return json.loads(path.read_text(encoding="utf-8"))


def policy_config_digest(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sop_revisions (
    rev_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    workshop_unit TEXT NOT NULL,
    ex_zone TEXT NOT NULL,
    min_clearance INTEGER NOT NULL,
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    status TEXT NOT NULL,
    lock_version INTEGER NOT NULL DEFAULT 1,
    body TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS superseded_tombstones (
    rev_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    replaced_by_rev_id TEXT,
    reason TEXT NOT NULL,
    superseded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS operators (
    operator_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    clearance_level INTEGER NOT NULL,
    authorized_units_json TEXT NOT NULL,
    certifications_json TEXT NOT NULL,
    temporary_suspended INTEGER NOT NULL DEFAULT 0,
    lock_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS acl_rules (
    rule_id TEXT PRIMARY KEY,
    rule_kind TEXT NOT NULL,
    effect TEXT NOT NULL,
    priority INTEGER NOT NULL,
    role TEXT NOT NULL,
    workshop_unit TEXT NOT NULL,
    ex_zone TEXT NOT NULL,
    min_clearance INTEGER NOT NULL,
    required_cert TEXT,
    reason_code TEXT NOT NULL,
    lock_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS retrieval_cache (
    cache_key TEXT PRIMARY KEY,
    normalized_query TEXT NOT NULL,
    operator_id TEXT NOT NULL,
    policy_epoch_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    invalidated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS safety_transcripts (
    transcript_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    operator_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    rewritten_query TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    policy_epoch_digest TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    calibrated_confidence REAL NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    record_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS epoch_metadata (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class SopLedger:
    """Thread-safe SQLite WAL persistence ledger for workshop SOP governance."""

    def __init__(self, db_path: str | Path, config: dict[str, Any] | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config if config is not None else default_policy_config()
        self.config_digest = policy_config_digest(self.config)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def upsert_revision(self, manual: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO sop_revisions (
                        rev_id, doc_id, title, workshop_unit, ex_zone,
                        min_clearance, effective_from, effective_to, status,
                        lock_version, body, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rev_id) DO UPDATE SET
                        doc_id = excluded.doc_id,
                        title = excluded.title,
                        workshop_unit = excluded.workshop_unit,
                        ex_zone = excluded.ex_zone,
                        min_clearance = excluded.min_clearance,
                        effective_from = excluded.effective_from,
                        effective_to = excluded.effective_to,
                        status = excluded.status,
                        lock_version = excluded.lock_version,
                        body = excluded.body,
                        updated_at = excluded.updated_at
                    """,
                    (
                        manual["rev_id"],
                        manual["doc_id"],
                        manual["title"],
                        manual["workshop_unit"],
                        manual["ex_zone"],
                        int(manual["min_clearance"]),
                        manual["effective_from"],
                        manual.get("effective_to"),
                        manual.get("status", "ACTIVE"),
                        int(manual.get("lock_version", 1)),
                        manual["body"],
                        now,
                    ),
                )
                conn.execute("UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_revisions(self, doc_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if doc_id is None:
                rows = conn.execute(
                    "SELECT * FROM sop_revisions ORDER BY doc_id ASC, effective_from ASC, rev_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sop_revisions WHERE doc_id = ? "
                    "ORDER BY effective_from ASC, rev_id ASC",
                    (doc_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_revision(self, rev_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sop_revisions WHERE rev_id = ?", (rev_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_tombstones(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM superseded_tombstones ORDER BY superseded_at ASC, rev_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def supersede_revision_tx(
        self,
        old_rev_id: str,
        expected_lock_version: int,
        reason: str,
        new_revision: dict[str, Any] | None = None,
        superseded_at: str | None = None,
    ) -> dict[str, Any]:
        ts = superseded_at or utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT doc_id, lock_version, status FROM sop_revisions WHERE rev_id = ?",
                    (old_rev_id,),
                ).fetchone()
                if row is None:
                    raise OptimisticLockConflictError("sop_revision", old_rev_id, expected_lock_version, None)
                actual_ver = int(row["lock_version"])
                if actual_ver != expected_lock_version:
                    raise OptimisticLockConflictError(
                        "sop_revision", old_rev_id, expected_lock_version, actual_ver
                    )
                cur = conn.execute(
                    """
                    UPDATE sop_revisions
                    SET status = 'SUPERSEDED',
                        effective_to = COALESCE(?, effective_to),
                        lock_version = lock_version + 1,
                        updated_at = ?
                    WHERE rev_id = ? AND lock_version = ?
                    """,
                    (ts, ts, old_rev_id, expected_lock_version),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockConflictError(
                        "sop_revision", old_rev_id, expected_lock_version, actual_ver
                    )
                replaced_by = new_revision["rev_id"] if new_revision else None
                conn.execute(
                    """
                    INSERT OR REPLACE INTO superseded_tombstones (
                        rev_id, doc_id, replaced_by_rev_id, reason, superseded_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (old_rev_id, row["doc_id"], replaced_by, reason, ts),
                )
                if new_revision is not None:
                    conn.execute(
                        """
                        INSERT INTO sop_revisions (
                            rev_id, doc_id, title, workshop_unit, ex_zone,
                            min_clearance, effective_from, effective_to, status,
                            lock_version, body, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_revision["rev_id"],
                            new_revision["doc_id"],
                            new_revision["title"],
                            new_revision["workshop_unit"],
                            new_revision["ex_zone"],
                            int(new_revision["min_clearance"]),
                            new_revision["effective_from"],
                            new_revision.get("effective_to"),
                            new_revision.get("status", "ACTIVE"),
                            int(new_revision.get("lock_version", 1)),
                            new_revision["body"],
                            ts,
                        ),
                    )
                inv_cur = conn.execute(
                    "UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0"
                )
                invalidated_count = int(inv_cur.rowcount)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        epoch_digest = self.compute_policy_epoch_digest()
        self._store_epoch(epoch_digest, ts)
        return {
            "superseded_rev_id": old_rev_id,
            "new_lock_version": expected_lock_version + 1,
            "replaced_by_rev_id": new_revision["rev_id"] if new_revision else None,
            "invalidated_cache_entries": invalidated_count,
            "policy_epoch_digest": epoch_digest,
        }

    def upsert_operator(self, operator: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO operators (
                        operator_id, name, role, clearance_level,
                        authorized_units_json, certifications_json,
                        temporary_suspended, lock_version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(operator_id) DO UPDATE SET
                        name = excluded.name,
                        role = excluded.role,
                        clearance_level = excluded.clearance_level,
                        authorized_units_json = excluded.authorized_units_json,
                        certifications_json = excluded.certifications_json,
                        temporary_suspended = excluded.temporary_suspended,
                        lock_version = excluded.lock_version,
                        updated_at = excluded.updated_at
                    """,
                    (
                        operator["operator_id"],
                        operator["name"],
                        operator["role"],
                        int(operator["clearance_level"]),
                        json.dumps(sorted(operator.get("authorized_units", [])), ensure_ascii=False),
                        json.dumps(sorted(operator.get("certifications", [])), ensure_ascii=False),
                        1 if operator.get("temporary_suspended") else 0,
                        int(operator.get("lock_version", 1)),
                        now,
                    ),
                )
                conn.execute("UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_operator(self, operator_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM operators WHERE operator_id = ?", (operator_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "operator_id": row["operator_id"],
                "name": row["name"],
                "role": row["role"],
                "clearance_level": int(row["clearance_level"]),
                "authorized_units": json.loads(row["authorized_units_json"]),
                "certifications": json.loads(row["certifications_json"]),
                "temporary_suspended": bool(row["temporary_suspended"]),
                "lock_version": int(row["lock_version"]),
                "updated_at": row["updated_at"],
            }

    def list_operators(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM operators ORDER BY operator_id ASC").fetchall()
            result = []
            for row in rows:
                result.append(
                    {
                        "operator_id": row["operator_id"],
                        "name": row["name"],
                        "role": row["role"],
                        "clearance_level": int(row["clearance_level"]),
                        "authorized_units": json.loads(row["authorized_units_json"]),
                        "certifications": json.loads(row["certifications_json"]),
                        "temporary_suspended": bool(row["temporary_suspended"]),
                        "lock_version": int(row["lock_version"]),
                        "updated_at": row["updated_at"],
                    }
                )
            return result

    def update_operator_tx(
        self,
        operator_id: str,
        expected_lock_version: int,
        role: str | None = None,
        clearance_level: int | None = None,
        authorized_units: list[str] | None = None,
        certifications: list[str] | None = None,
        temporary_suspended: bool | None = None,
    ) -> dict[str, Any]:
        ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM operators WHERE operator_id = ?", (operator_id,)
                ).fetchone()
                if row is None:
                    raise OptimisticLockConflictError("operator", operator_id, expected_lock_version, None)
                actual_ver = int(row["lock_version"])
                if actual_ver != expected_lock_version:
                    raise OptimisticLockConflictError(
                        "operator", operator_id, expected_lock_version, actual_ver
                    )
                next_role = role if role is not None else row["role"]
                next_clearance = int(clearance_level) if clearance_level is not None else int(row["clearance_level"])
                next_units = (
                    json.dumps(sorted(authorized_units), ensure_ascii=False)
                    if authorized_units is not None
                    else row["authorized_units_json"]
                )
                next_certs = (
                    json.dumps(sorted(certifications), ensure_ascii=False)
                    if certifications is not None
                    else row["certifications_json"]
                )
                next_susp = (
                    (1 if temporary_suspended else 0)
                    if temporary_suspended is not None
                    else int(row["temporary_suspended"])
                )
                cur = conn.execute(
                    """
                    UPDATE operators
                    SET role = ?, clearance_level = ?, authorized_units_json = ?,
                        certifications_json = ?, temporary_suspended = ?,
                        lock_version = lock_version + 1, updated_at = ?
                    WHERE operator_id = ? AND lock_version = ?
                    """,
                    (
                        next_role,
                        next_clearance,
                        next_units,
                        next_certs,
                        next_susp,
                        ts,
                        operator_id,
                        expected_lock_version,
                    ),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockConflictError(
                        "operator", operator_id, expected_lock_version, actual_ver
                    )
                inv_cur = conn.execute(
                    "UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0"
                )
                invalidated_count = int(inv_cur.rowcount)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        epoch_digest = self.compute_policy_epoch_digest()
        self._store_epoch(epoch_digest, ts)
        return {
            "operator_id": operator_id,
            "new_lock_version": expected_lock_version + 1,
            "invalidated_cache_entries": invalidated_count,
            "policy_epoch_digest": epoch_digest,
        }

    def upsert_acl_rule(self, rule: dict[str, Any], expected_lock_version: int | None = None) -> dict[str, Any]:
        ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT lock_version FROM acl_rules WHERE rule_id = ?", (rule["rule_id"],)
                ).fetchone()
                if existing is not None and expected_lock_version is not None:
                    actual_ver = int(existing["lock_version"])
                    if actual_ver != expected_lock_version:
                        raise OptimisticLockConflictError(
                            "acl_rule", rule["rule_id"], expected_lock_version, actual_ver
                        )
                    next_ver = actual_ver + 1
                elif existing is not None:
                    next_ver = int(existing["lock_version"])
                else:
                    next_ver = int(rule.get("lock_version", 1))
                conn.execute(
                    """
                    INSERT INTO acl_rules (
                        rule_id, rule_kind, effect, priority, role, workshop_unit,
                        ex_zone, min_clearance, required_cert, reason_code, lock_version, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rule_id) DO UPDATE SET
                        rule_kind = excluded.rule_kind,
                        effect = excluded.effect,
                        priority = excluded.priority,
                        role = excluded.role,
                        workshop_unit = excluded.workshop_unit,
                        ex_zone = excluded.ex_zone,
                        min_clearance = excluded.min_clearance,
                        required_cert = excluded.required_cert,
                        reason_code = excluded.reason_code,
                        lock_version = excluded.lock_version,
                        updated_at = excluded.updated_at
                    """,
                    (
                        rule["rule_id"],
                        rule["rule_kind"],
                        rule["effect"],
                        int(rule["priority"]),
                        rule["role"],
                        rule["workshop_unit"],
                        rule["ex_zone"],
                        int(rule.get("min_clearance", 0)),
                        rule.get("required_cert"),
                        rule["reason_code"],
                        next_ver,
                        ts,
                    ),
                )
                inv_cur = conn.execute(
                    "UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0"
                )
                invalidated_count = int(inv_cur.rowcount)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        epoch_digest = self.compute_policy_epoch_digest()
        self._store_epoch(epoch_digest, ts)
        return {
            "rule_id": rule["rule_id"],
            "lock_version": next_ver,
            "invalidated_cache_entries": invalidated_count,
            "policy_epoch_digest": epoch_digest,
        }

    def list_acl_rules(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM acl_rules ORDER BY rule_id ASC").fetchall()
            return [dict(r) for r in rows]

    def compute_policy_epoch_digest(self) -> str:
        with self._connect() as conn:
            revs = [
                tuple(r)
                for r in conn.execute(
                    "SELECT rev_id, doc_id, status, effective_from, COALESCE(effective_to, ''), lock_version "
                    "FROM sop_revisions ORDER BY rev_id ASC"
                ).fetchall()
            ]
            tombs = [
                tuple(r)
                for r in conn.execute(
                    "SELECT rev_id, doc_id, COALESCE(replaced_by_rev_id, '') "
                    "FROM superseded_tombstones ORDER BY rev_id ASC"
                ).fetchall()
            ]
            ops = [
                tuple(r)
                for r in conn.execute(
                    "SELECT operator_id, role, clearance_level, authorized_units_json, "
                    "certifications_json, temporary_suspended, lock_version "
                    "FROM operators ORDER BY operator_id ASC"
                ).fetchall()
            ]
            rules = [
                tuple(r)
                for r in conn.execute(
                    "SELECT rule_id, rule_kind, effect, priority, role, workshop_unit, ex_zone, "
                    "min_clearance, COALESCE(required_cert, ''), lock_version "
                    "FROM acl_rules ORDER BY rule_id ASC"
                ).fetchall()
            ]
        blob = json.dumps(
            {
                "config_digest": self.config_digest,
                "revisions": revs,
                "tombstones": tombs,
                "operators": ops,
                "acl_rules": rules,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    def _store_epoch(self, epoch_digest: str, ts: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO epoch_metadata (meta_key, meta_value, updated_at)
                VALUES ('policy_epoch_digest', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at = excluded.updated_at
                """,
                (epoch_digest, ts),
            )

    def get_cache_entry(self, cache_key: str, expected_epoch: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json, policy_epoch_digest, invalidated
                FROM retrieval_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if int(row["invalidated"]) != 0 or row["policy_epoch_digest"] != expected_epoch:
                return None
            return json.loads(row["payload_json"])

    def put_cache_entry(
        self,
        cache_key: str,
        normalized_query: str,
        operator_id: str,
        policy_epoch_digest: str,
        payload: dict[str, Any],
    ) -> None:
        ts = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO retrieval_cache (
                    cache_key, normalized_query, operator_id,
                    policy_epoch_digest, payload_json, invalidated, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    policy_epoch_digest = excluded.policy_epoch_digest,
                    payload_json = excluded.payload_json,
                    invalidated = 0,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    normalized_query,
                    operator_id,
                    policy_epoch_digest,
                    json.dumps(payload, ensure_ascii=False),
                    ts,
                ),
            )

    def cache_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM retrieval_cache").fetchone()[0])
            active = int(
                conn.execute("SELECT COUNT(*) FROM retrieval_cache WHERE invalidated = 0").fetchone()[0]
            )
            return {"total": total, "active": active, "invalidated": total - active}

    def append_transcript(self, record: dict[str, Any]) -> dict[str, Any]:
        ts = record.get("created_at") or utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                last = conn.execute(
                    "SELECT record_hash FROM safety_transcripts ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(last["record_hash"]) if last else "GENESIS"
                payload_json = json.dumps(record["payload"], sort_keys=True, ensure_ascii=False)
                hash_input = "|".join(
                    [
                        prev_hash,
                        record["transcript_id"],
                        record["session_id"],
                        record["operator_id"],
                        record["verdict"],
                        record["reason_code"],
                        record["policy_epoch_digest"],
                        payload_json,
                    ]
                )
                record_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:32]
                conn.execute(
                    """
                    INSERT INTO safety_transcripts (
                        transcript_id, session_id, operator_id, query_text,
                        rewritten_query, verdict, reason_code, policy_epoch_digest,
                        cache_hit, calibrated_confidence, payload_json,
                        prev_hash, record_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["transcript_id"],
                        record["session_id"],
                        record["operator_id"],
                        record["query_text"],
                        record["rewritten_query"],
                        record["verdict"],
                        record["reason_code"],
                        record["policy_epoch_digest"],
                        1 if record.get("cache_hit") else 0,
                        float(record.get("calibrated_confidence", 0.0)),
                        payload_json,
                        prev_hash,
                        record_hash,
                        ts,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {**record, "prev_hash": prev_hash, "record_hash": record_hash, "created_at": ts}

    def list_transcripts(self, limit: int = 50, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if session_id is None:
                rows = conn.execute(
                    "SELECT * FROM safety_transcripts ORDER BY rowid DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM safety_transcripts WHERE session_id = ? ORDER BY rowid DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            items = []
            for r in rows:
                item = dict(r)
                item["cache_hit"] = bool(item["cache_hit"])
                item["payload"] = json.loads(item.pop("payload_json"))
                items.append(item)
            return items

    def seed_from_baseline(self, baseline_data: dict[str, Any]) -> dict[str, Any]:
        for manual in baseline_data.get("manuals", []):
            self.upsert_revision(manual)
        for operator in baseline_data.get("operators", []):
            self.upsert_operator(operator)
        for rule in baseline_data.get("acl_rules", []):
            self.upsert_acl_rule(rule)
        digest = self.compute_policy_epoch_digest()
        self._store_epoch(digest, utc_now_iso())
        return {
            "manuals_loaded": len(baseline_data.get("manuals", [])),
            "operators_loaded": len(baseline_data.get("operators", [])),
            "acl_rules_loaded": len(baseline_data.get("acl_rules", [])),
            "policy_epoch_digest": digest,
        }

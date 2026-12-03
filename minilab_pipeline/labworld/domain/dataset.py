"""SQLite-backed DatasetStore for experiment runs, pending/completed measurements, CSV import, and audit logs."""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .spec import DomainSpecV2

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "labworld.db"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class DatasetStore:
    """Thread-safe SQLite store for experiments, CSV ingestion, audit logs, and project snapshots."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    run_id TEXT PRIMARY KEY,
                    domain_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    conditions_json TEXT NOT NULL,
                    outcomes_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    source TEXT NOT NULL DEFAULT 'human',
                    predicted_json TEXT NOT NULL DEFAULT '{}',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_exp_domain ON experiments(domain_id, step);

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_audit_domain ON audit_logs(domain_id, id);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def next_step(self, domain_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(step), 0) AS m FROM experiments WHERE domain_id = ?",
                (domain_id,),
            ).fetchone()
            return int(row["m"]) + 1 if row else 1

    def add_run(
        self,
        domain_id: str,
        conditions: Dict[str, Any],
        outcomes: Optional[Dict[str, float]] = None,
        status: Optional[str] = None,
        source: str = "human",
        predicted: Optional[Dict[str, Any]] = None,
        notes: str = "",
        run_id: Optional[str] = None,
    ) -> str:
        with self._lock:
            rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
            step = self.next_step(domain_id)
            resolved_status = status or ("completed" if outcomes else "pending")
            now = _utc_now()
            self._conn.execute(
                """
                INSERT INTO experiments (
                    run_id, domain_id, step, conditions_json, outcomes_json,
                    status, source, predicted_json, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    domain_id,
                    step,
                    json.dumps(conditions, ensure_ascii=False),
                    json.dumps(outcomes or {}, ensure_ascii=False),
                    resolved_status,
                    source,
                    json.dumps(predicted or {}, ensure_ascii=False),
                    notes,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return rid

    def record_result(
        self,
        run_id: str,
        outcomes: Dict[str, float],
        source: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM experiments WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Run '{run_id}' not found.")
            clean_out = {str(k): float(v) for k, v in outcomes.items()}
            now = _utc_now()
            new_source = source or row["source"]
            new_notes = notes if notes is not None else row["notes"]
            self._conn.execute(
                """
                UPDATE experiments
                SET outcomes_json = ?, status = 'completed', source = ?, notes = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (json.dumps(clean_out, ensure_ascii=False), new_source, new_notes, now, run_id),
            )
            self._conn.commit()
            return self.get_run(run_id)

    def get_run(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM experiments WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Run '{run_id}' not found.")
            return self._row_to_dict(row)

    def list_runs(
        self, domain_id: str, status: Optional[str] = None, limit: int = 500
    ) -> List[Dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM experiments WHERE domain_id = ? AND status = ? ORDER BY step ASC LIMIT ?",
                    (domain_id, status, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM experiments WHERE domain_id = ? ORDER BY step ASC LIMIT ?",
                    (domain_id, limit),
                ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_completed_xy(self, domain_id: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, float]]]:
        runs = self.list_runs(domain_id, status="completed")
        X = [r["conditions"] for r in runs]
        Y = [r["outcomes"] for r in runs]
        return X, Y

    def clear_domain_runs(self, domain_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM experiments WHERE domain_id = ?", (domain_id,))
            self._conn.commit()
            return int(cur.rowcount)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "domain_id": row["domain_id"],
            "step": int(row["step"]),
            "conditions": json.loads(row["conditions_json"]),
            "outcomes": json.loads(row["outcomes_json"]),
            "status": row["status"],
            "source": row["source"],
            "predicted": json.loads(row["predicted_json"]),
            "notes": row["notes"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ---- CSV Import & Auto-Mapping ----
    @staticmethod
    def _read_csv_rows(csv_text_or_path: str) -> Tuple[List[str], List[Dict[str, str]]]:
        p = Path(csv_text_or_path)
        if "\n" not in csv_text_or_path and p.exists() and p.is_file():
            text = p.read_text(encoding="utf-8-sig")
        else:
            text = csv_text_or_path.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(text))
        headers = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
        return headers, rows

    def suggest_csv_mapping(
        self, csv_text_or_path: str, domain: DomainSpecV2
    ) -> Dict[str, Any]:
        """Suggest column mapping from CSV headers to domain variables and objectives."""
        headers, rows = self._read_csv_rows(csv_text_or_path)
        lower_headers = {h.strip().lower(): h for h in headers}

        def _match(target: str) -> Optional[str]:
            t_low = target.strip().lower()
            if t_low in lower_headers:
                return lower_headers[t_low]
            t_norm = t_low.replace("_", "").replace(" ", "")
            for h_low, h_orig in lower_headers.items():
                h_norm = h_low.replace("_", "").replace(" ", "")
                if t_norm == h_norm or t_norm in h_norm or h_norm in t_norm:
                    return h_orig
            return None

        var_map: Dict[str, Optional[str]] = {v.name: _match(v.name) for v in domain.variables}
        obj_map: Dict[str, Optional[str]] = {o.name: _match(o.name) for o in domain.objectives}
        return {
            "headers": headers,
            "row_count": len(rows),
            "preview_rows": rows[:5],
            "variables": var_map,
            "objectives": obj_map,
        }

    def import_csv(
        self,
        csv_text_or_path: str,
        domain: DomainSpecV2,
        mapping: Optional[Dict[str, Any]] = None,
        source: str = "import",
    ) -> Dict[str, Any]:
        """Import CSV observations into SQLite using confirmed or suggested column mapping."""
        headers, rows = self._read_csv_rows(csv_text_or_path)
        if not rows:
            return {"imported": 0, "skipped": 0, "errors": ["CSV has no data rows."], "run_ids": []}

        if mapping is None:
            suggested = self.suggest_csv_mapping(csv_text_or_path, domain)
            var_map = suggested["variables"]
            obj_map = suggested["objectives"]
        else:
            var_map = dict(mapping.get("variables") or {})
            obj_map = dict(mapping.get("objectives") or {})

        imported = 0
        skipped = 0
        errors: List[str] = []
        run_ids: List[str] = []

        for idx, row in enumerate(rows, start=1):
            cond: Dict[str, Any] = {}
            for v in domain.variables:
                col = var_map.get(v.name)
                if col and col in row and row[col] != "":
                    cond[v.name] = row[col]
            cleaned, errs = domain.validate_record(cond, coerce=True, strict_keys=False)
            if errs:
                skipped += 1
                if len(errors) < 10:
                    errors.append(f"Row {idx}: {'; '.join(errs)}")
                continue

            outcomes: Dict[str, float] = {}
            for o in domain.objectives:
                col = obj_map.get(o.name)
                if col and col in row and str(row[col]).strip() != "":
                    try:
                        outcomes[o.name] = float(row[col])
                    except ValueError:
                        pass

            status = "completed" if outcomes else "pending"
            rid = self.add_run(
                domain_id=domain.domain_id,
                conditions=cleaned,
                outcomes=outcomes if outcomes else None,
                status=status,
                source=source,
                notes=f"CSV import row {idx}",
            )
            run_ids.append(rid)
            imported += 1

        self.log_audit(
            domain.domain_id,
            actor="user",
            action="import_csv",
            details={"imported": imported, "skipped": skipped, "source": source},
        )
        return {"imported": imported, "skipped": skipped, "errors": errors, "run_ids": run_ids}

    # ---- Audit & Project Snapshot ----
    def log_audit(
        self, domain_id: str, actor: str, action: str, details: Optional[Dict[str, Any]] = None
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_logs (domain_id, timestamp, actor, action, details_json) VALUES (?, ?, ?, ?, ?)",
                (domain_id, _utc_now(), actor, action, json.dumps(details or {}, ensure_ascii=False)),
            )
            self._conn.commit()

    def list_audit_logs(self, domain_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            if domain_id:
                rows = self._conn.execute(
                    "SELECT * FROM audit_logs WHERE domain_id = ? ORDER BY id DESC LIMIT ?",
                    (domain_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "domain_id": r["domain_id"],
                    "timestamp": r["timestamp"],
                    "actor": r["actor"],
                    "action": r["action"],
                    "details": json.loads(r["details_json"]),
                }
                for r in rows
            ]

    def export_project(self, domain: DomainSpecV2) -> Dict[str, Any]:
        return {
            "schema_version": "4.0",
            "exported_at": _utc_now(),
            "domain": domain.to_dict(),
            "runs": self.list_runs(domain.domain_id, limit=10000),
            "audit_logs": self.list_audit_logs(domain.domain_id, limit=500),
        }

    def import_project(self, payload: Dict[str, Any]) -> Tuple[DomainSpecV2, int]:
        domain = DomainSpecV2.from_dict(payload["domain"])
        runs = payload.get("runs", [])
        self.clear_domain_runs(domain.domain_id)
        count = 0
        for r in runs:
            self.add_run(
                domain_id=domain.domain_id,
                conditions=r["conditions"],
                outcomes=r.get("outcomes") or None,
                status=r.get("status"),
                source=r.get("source", "import"),
                predicted=r.get("predicted"),
                notes=r.get("notes", ""),
                run_id=r.get("run_id"),
            )
            count += 1
        self.log_audit(domain.domain_id, "user", "import_project", {"runs_restored": count})
        return domain, count

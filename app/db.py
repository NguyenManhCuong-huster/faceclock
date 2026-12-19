"""
Employees and attendance (SQLite).

    employees   emp_id (primary key, = folder name in raw/ = model class), name
    attendance  one row per check-in: emp_id, name at that time, UTC time,
                model + version that recognised the person, confidence

The models predict employee ids; names live only here, so renaming a person
never needs retraining. Both blue and green app containers open the same file
(a Docker volume), so the cooldown check and the insert run in one
"BEGIN IMMEDIATE" transaction: two check-ins of the same person within the
cooldown cannot both be written, whichever container handles them.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(os.environ.get("APP_DB", Path(__file__).resolve().parents[1] / "appdata" / "fmf.db"))
COOLDOWN_S = float(os.environ.get("CHECKIN_COOLDOWN_S", 10))

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    emp_id      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id         TEXT NOT NULL,
    name           TEXT NOT NULL,
    ts             TEXT NOT NULL,          -- UTC, ISO 8601
    model          TEXT NOT NULL,
    model_version  TEXT,
    confidence     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS attendance_emp_ts ON attendance (emp_id, ts);
CREATE INDEX IF NOT EXISTS attendance_ts ON attendance (ts);
"""

_local = threading.local()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def conn() -> sqlite3.Connection:
    c = getattr(_local, "conn", None)
    if c is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)   # autocommit; explicit BEGIN
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=10000")
        c.executescript(SCHEMA)
        _local.conn = c
    return c


# ---------------------------------------------------------------- employees
def employees() -> dict[str, dict]:
    return {r["emp_id"]: dict(r) for r in conn().execute("SELECT * FROM employees ORDER BY emp_id")}


def get_employee(emp_id: str) -> dict | None:
    r = conn().execute("SELECT * FROM employees WHERE emp_id = ?", (emp_id,)).fetchone()
    return dict(r) if r else None


def add_employee(emp_id: str, name: str):
    conn().execute("INSERT INTO employees (emp_id, name, created_at) VALUES (?, ?, ?)",
                   (emp_id, name, now_utc()))


def rename_employee(emp_id: str, name: str):
    conn().execute("UPDATE employees SET name = ? WHERE emp_id = ?", (name, emp_id))


def change_employee_id(old: str, new: str):
    """New id for the same person: the history moves with them."""
    c = conn()
    c.execute("BEGIN IMMEDIATE")
    try:
        c.execute("UPDATE employees SET emp_id = ? WHERE emp_id = ?", (new, old))
        c.execute("UPDATE attendance SET emp_id = ? WHERE emp_id = ?", (new, old))
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise


def delete_employee(emp_id: str):
    """The person is removed; their past check-ins stay (with the name they had)."""
    conn().execute("DELETE FROM employees WHERE emp_id = ?", (emp_id,))


# ---------------------------------------------------------------- attendance
def check_in(emp_id: str, model: str, version: str | None, confidence: float) -> dict:
    """Write a check-in unless this person already has one in the last COOLDOWN_S seconds."""
    c = conn()
    c.execute("BEGIN IMMEDIATE")              # serialises writers across containers
    try:
        emp = c.execute("SELECT * FROM employees WHERE emp_id = ?", (emp_id,)).fetchone()
        if emp is None:
            c.execute("ROLLBACK")
            return {"status": "not_employee", "emp_id": emp_id}
        now = datetime.now(timezone.utc)
        last = c.execute("SELECT ts FROM attendance WHERE emp_id = ? ORDER BY ts DESC LIMIT 1",
                         (emp_id,)).fetchone()
        if last:
            age = (now - datetime.fromisoformat(last["ts"])).total_seconds()
            if age < COOLDOWN_S:
                c.execute("ROLLBACK")
                return {"status": "cooldown", "emp_id": emp_id, "name": emp["name"],
                        "last": last["ts"], "wait_s": round(COOLDOWN_S - age, 1)}
        ts = now.isoformat(timespec="milliseconds")
        cur = c.execute("INSERT INTO attendance (emp_id, name, ts, model, model_version, confidence) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (emp_id, emp["name"], ts, model, version, round(confidence, 4)))
        c.execute("COMMIT")
        return {"status": "recorded", "id": cur.lastrowid, "emp_id": emp_id, "name": emp["name"],
                "ts": ts, "model": model, "confidence": round(confidence, 4)}
    except Exception:
        c.execute("ROLLBACK")
        raise


def attendance(since: str | None = None, until: str | None = None, emp_id: str | None = None,
               limit: int = 500) -> list[dict]:
    q, args = "SELECT * FROM attendance WHERE 1=1", []
    if since:
        q += " AND ts >= ?"
        args.append(since)
    if until:
        q += " AND ts < ?"
        args.append(until)
    if emp_id:
        q += " AND emp_id = ?"
        args.append(emp_id)
    q += " ORDER BY ts DESC LIMIT ?"
    args.append(limit)
    return [dict(r) for r in conn().execute(q, args)]


def utc_day_bounds(day: str, tz_offset_min: int) -> tuple[str, str]:
    """Local calendar day (YYYY-MM-DD, browser offset in minutes) -> UTC [start, end)."""
    local_start = datetime.fromisoformat(day).replace(tzinfo=timezone(timedelta(minutes=-tz_offset_min)))
    start = local_start.astimezone(timezone.utc)
    end = start + timedelta(days=1)
    return start.isoformat(timespec="milliseconds"), end.isoformat(timespec="milliseconds")

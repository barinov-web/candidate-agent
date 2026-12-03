"""SQLite storage (stdlib only). One connection, guarded by a lock; queries are tiny."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

# A claim link stays open this long (recipients may read the email days later).
CLAIM_LINK_DAYS = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS codes (
    id TEXT PRIMARY KEY,
    code_hash TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    per_day INTEGER NOT NULL,
    per_min INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS claims (
    token_hash TEXT PRIMARY KEY,
    code_id TEXT NOT NULL,
    plain_code TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT,
    ts REAL NOT NULL,
    code_id TEXT,
    ip_hash TEXT,
    channel TEXT,
    question TEXT,
    answer_chars INTEGER DEFAULT 0,
    model TEXT,
    latency_ms INTEGER DEFAULT 0,
    status TEXT NOT NULL,
    llm INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
CREATE INDEX IF NOT EXISTS idx_requests_code_ts ON requests(code_id, ts);
"""


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def day_start(now: float | None = None) -> float:
    """Start of the current UTC day (daily caps reset at 00:00 UTC)."""
    now = time.time() if now is None else now
    return now - (now % 86400)


class Database:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=3000")
            self._conn.executescript(SCHEMA)
        self.salt = self._get_or_create_salt()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def _x(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, args)

    def _get_or_create_salt(self) -> str:
        rows = self._q("SELECT value FROM meta WHERE key='ip_salt'")
        if rows:
            return rows[0]["value"]
        salt = secrets.token_hex(16)
        self._x("INSERT INTO meta(key,value) VALUES('ip_salt',?)", (salt,))
        return salt

    def ip_hash(self, ip: str) -> str:
        return sha256(self.salt + ip)[:24]

    # ---- codes -------------------------------------------------------------
    def create_code(self, label: str, days_valid: int, per_day: int, per_min: int) -> tuple[str, str]:
        """Returns (code_id, plain_code). Only the hash is stored."""
        plain = "rk_" + secrets.token_urlsafe(24)
        code_id = secrets.token_hex(4)
        now = time.time()
        self._x(
            "INSERT INTO codes(id,code_hash,label,created_at,expires_at,per_day,per_min) VALUES(?,?,?,?,?,?,?)",
            (code_id, sha256(plain), label, now, now + days_valid * 86400, per_day, per_min),
        )
        return code_id, plain

    def find_code(self, plain: str) -> sqlite3.Row | None:
        """Valid = exists, not revoked, not expired."""
        rows = self._q("SELECT * FROM codes WHERE code_hash=?", (sha256(plain),))
        if not rows:
            return None
        row = rows[0]
        if row["revoked"] or row["expires_at"] <= time.time():
            return None
        return row

    def get_code(self, code_id: str) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM codes WHERE id=?", (code_id,))
        return rows[0] if rows else None

    def list_codes(self) -> list[dict[str, Any]]:
        start = day_start()
        out = []
        for r in self._q("SELECT * FROM codes ORDER BY created_at DESC"):
            used = self._q(
                "SELECT COUNT(*) c FROM requests WHERE code_id=? AND (llm=1 OR status IN ('refused','private')) AND ts>=?", (r["id"], start)
            )[0]["c"]
            out.append(
                {
                    "code_id": r["id"],
                    "label": r["label"],
                    "created_at": r["created_at"],
                    "expires_at": r["expires_at"],
                    "revoked": bool(r["revoked"]),
                    "expired": r["expires_at"] <= time.time(),
                    "per_day": r["per_day"],
                    "per_min": r["per_min"],
                    "used_today": used,
                }
            )
        return out

    def revoke_code(self, code_id: str) -> bool:
        with self._lock:
            cur = self._x("UPDATE codes SET revoked=1 WHERE id=?", (code_id,))
            # An unclaimed link for a revoked code must never reveal it: wipe the plain copy now.
            self._x("UPDATE claims SET plain_code=NULL WHERE code_id=?", (code_id,))
        return cur.rowcount > 0

    # ---- claim links -------------------------------------------------------
    def create_claim(self, code_id: str, plain_code: str, hours_valid: int = CLAIM_LINK_DAYS * 24) -> str:
        token = secrets.token_urlsafe(24)
        now = time.time()
        self._x(
            "INSERT INTO claims(token_hash,code_id,plain_code,created_at,expires_at) VALUES(?,?,?,?,?)",
            (sha256(token), code_id, plain_code, now, now + hours_valid * 3600),
        )
        return token

    def claim_status(self, token: str) -> str:
        """'open' | 'used' | 'expired' | 'unknown' (does not consume anything).

        A link whose code was revoked (for example rotated by `claim-link`) or has expired counts as used.
        """
        rows = self._q(
            "SELECT cl.used_at, cl.plain_code, cl.expires_at, c.revoked code_revoked, c.expires_at code_expires "
            "FROM claims cl LEFT JOIN codes c ON c.id=cl.code_id WHERE cl.token_hash=?",
            (sha256(token),),
        )
        if not rows:
            return "unknown"
        r = rows[0]
        code_dead = r["code_revoked"] is None or r["code_revoked"] or r["code_expires"] <= time.time()
        if r["used_at"] is not None or r["plain_code"] is None or code_dead:
            return "used"
        if r["expires_at"] <= time.time():
            return "expired"
        return "open"

    def consume_claim(self, token: str) -> str | None:
        """Atomically reveal and wipe the plain code. None if used/expired/unknown."""
        with self._lock:
            now = time.time()
            rows = self._q(
                "SELECT cl.plain_code FROM claims cl JOIN codes c ON c.id=cl.code_id "
                "WHERE cl.token_hash=? AND cl.used_at IS NULL AND cl.plain_code IS NOT NULL AND cl.expires_at>? "
                "AND c.revoked=0 AND c.expires_at>?",
                (sha256(token), now, now),
            )
            if not rows:
                return None
            plain = rows[0]["plain_code"]
            self._x(
                "UPDATE claims SET used_at=?, plain_code=NULL WHERE token_hash=?", (now, sha256(token))
            )
            return plain

    # ---- request log / counters -------------------------------------------
    def reserve_request(
        self,
        *,
        request_id: str,
        code_id: str,
        ip_hash: str,
        channel: str,
        question: str,
        per_min: int,
        per_day: int,
        global_cap: int,
    ) -> tuple[int | None, dict | None]:
        """Atomically check the three caps and insert a pending row that counts toward them.

        Returns (row_id, None) on success or (None, {"scope","retry_after"}) when a cap is hit.
        """
        with self._lock:
            now = time.time()
            start = day_start(now)
            glob = self._q("SELECT COUNT(*) c FROM requests WHERE llm=1 AND ts>=?", (start,))[0]["c"]
            if glob >= global_cap:
                return None, {"scope": "global_daily_cap", "retry_after": int(start + 86400 - now) + 1}
            day = self._q(
                "SELECT COUNT(*) c FROM requests WHERE code_id=? AND (llm=1 OR status IN ('refused','private')) AND ts>=?", (code_id, start)
            )[0]["c"]
            if day >= per_day:
                return None, {"scope": "code_daily_limit", "retry_after": int(start + 86400 - now) + 1}
            recent = self._q(
                "SELECT MIN(ts) m, COUNT(*) c FROM requests WHERE code_id=? AND (llm=1 OR status IN ('refused','private')) AND ts>=?",
                (code_id, now - 60),
            )[0]
            if recent["c"] >= per_min:
                return None, {"scope": "code_per_minute", "retry_after": max(1, int(recent["m"] + 60 - now) + 1)}
            cur = self._x(
                "INSERT INTO requests(request_id,ts,code_id,ip_hash,channel,question,status,llm) "
                "VALUES(?,?,?,?,?,?,'pending',1)",
                (request_id, now, code_id, ip_hash, channel, question),
            )
            return cur.lastrowid, None

    def code_usage(self, code_id: str) -> dict[str, float | int]:
        """Questions this code used today (UTC) and in the last minute: the same count the caps use."""
        now = time.time()
        start = day_start(now)
        q = "SELECT COUNT(*) c FROM requests WHERE code_id=? AND (llm=1 OR status IN ('refused','private')) AND ts>=?"
        return {
            "today": self._q(q, (code_id, start))[0]["c"],
            "last_minute": self._q(q, (code_id, now - 60))[0]["c"],
            "resets_at": start + 86400,
        }

    def quota_precheck(self, code_id: str, per_min: int, per_day: int, global_cap: int) -> dict | None:
        """Cheap look (no insert) so we do not spend a classifier call when the caller is capped."""
        with self._lock:
            now = time.time()
            start = day_start(now)
            if self._q("SELECT COUNT(*) c FROM requests WHERE llm=1 AND ts>=?", (start,))[0]["c"] >= global_cap:
                return {"scope": "global_daily_cap", "retry_after": int(start + 86400 - now) + 1}
            if (
                self._q("SELECT COUNT(*) c FROM requests WHERE code_id=? AND (llm=1 OR status IN ('refused','private')) AND ts>=?", (code_id, start))[0]["c"]
                >= per_day
            ):
                return {"scope": "code_daily_limit", "retry_after": int(start + 86400 - now) + 1}
            r = self._q(
                "SELECT MIN(ts) m, COUNT(*) c FROM requests WHERE code_id=? AND (llm=1 OR status IN ('refused','private')) AND ts>=?",
                (code_id, now - 60),
            )[0]
            if r["c"] >= per_min:
                return {"scope": "code_per_minute", "retry_after": max(1, int(r["m"] + 60 - now) + 1)}
            return None

    def finish_request(
        self, row_id: int, *, status: str, model: str | None, latency_ms: int, answer_chars: int, llm: bool
    ) -> None:
        self._x(
            "UPDATE requests SET status=?, model=?, latency_ms=?, answer_chars=?, llm=? WHERE id=?",
            (status, model, latency_ms, answer_chars, 1 if llm else 0, row_id),
        )

    def log_request(
        self,
        *,
        request_id: str,
        code_id: str | None,
        ip_hash: str,
        channel: str,
        question: str,
        status: str,
        model: str | None = None,
        latency_ms: int = 0,
        answer_chars: int = 0,
    ) -> None:
        """Log a request that did not use the main model (refused by the guard, bad input...)."""
        self._x(
            "INSERT INTO requests(request_id,ts,code_id,ip_hash,channel,question,answer_chars,model,latency_ms,status,llm) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,0)",
            (request_id, time.time(), code_id, ip_hash, channel, question, answer_chars, model, latency_ms, status),
        )

    def usage_today(self) -> dict[str, Any]:
        start = day_start()
        total = self._q("SELECT COUNT(*) c FROM requests WHERE ts>=?", (start,))[0]["c"]
        llm = self._q("SELECT COUNT(*) c FROM requests WHERE llm=1 AND ts>=?", (start,))[0]["c"]
        by_status = {
            r["status"]: r["c"]
            for r in self._q("SELECT status, COUNT(*) c FROM requests WHERE ts>=? GROUP BY status", (start,))
        }
        per_code = [
            {"code_id": r["code_id"], "label": r["label"], "llm_answers": r["c"]}
            for r in self._q(
                "SELECT r.code_id code_id, COALESCE(c.label,'?') label, COUNT(*) c FROM requests r "
                "LEFT JOIN codes c ON c.id=r.code_id WHERE r.llm=1 AND r.ts>=? GROUP BY r.code_id ORDER BY c DESC",
                (start,),
            )
        ]
        per_model = {
            r["model"]: r["c"]
            for r in self._q(
                "SELECT model, COUNT(*) c FROM requests WHERE llm=1 AND ts>=? AND model IS NOT NULL GROUP BY model",
                (start,),
            )
        }
        return {
            "day_utc": time.strftime("%Y-%m-%d", time.gmtime(start)),
            "requests_total": total,
            "llm_answers": llm,
            "by_status": by_status,
            "per_code": per_code,
            "per_model": per_model,
        }

    # ---- retention ---------------------------------------------------------
    def purge(self, retention_days: int) -> dict[str, int]:
        now = time.time()
        cur = self._x("DELETE FROM requests WHERE ts<?", (now - retention_days * 86400,))
        removed = cur.rowcount
        # Never keep a plain code for an expired claim link.
        self._x("UPDATE claims SET plain_code=NULL WHERE plain_code IS NOT NULL AND expires_at<=?", (now,))
        # Drop claim records a week after they expire (an open link is never deleted early).
        old = self._x("DELETE FROM claims WHERE expires_at<?", (now - 7 * 86400,))
        return {"requests_removed": removed, "claims_removed": old.rowcount}

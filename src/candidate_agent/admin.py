"""CLI for SSH use. Works directly on the SQLite database, e.g.:

    uv run python -m candidate_agent.admin create-code --label "Acme recruiter" --claim-link
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

from .codes import issue_code, rotate_with_claim_link
from .config import Settings, load_dotenv
from .db import Database


def _fmt(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="candidate_agent.admin", description="Manage access codes.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create-code", help="create an access code (printed once)")
    c.add_argument("--label", required=True)
    c.add_argument("--days", type=int, default=60)
    c.add_argument("--per-day", type=int)
    c.add_argument("--per-min", type=int)
    c.add_argument("--claim-link", action="store_true", help="also create a one-time claim link (30 days)")

    sub.add_parser("list-codes", help="list codes with today's usage")
    r = sub.add_parser("revoke", help="revoke a code")
    r.add_argument("code_id")
    k = sub.add_parser("claim-link", help="rotate a code and print a claim link for the replacement")
    k.add_argument("code_id")
    sub.add_parser("usage", help="today's counters")
    p = sub.add_parser("purge", help="delete log rows older than the retention period")
    p.add_argument("--days", type=int, default=settings.log_retention_days)

    args = parser.parse_args(argv)
    db = Database(settings.db_path)
    try:
        if args.cmd == "create-code":
            res = issue_code(
                db, settings, label=args.label, days_valid=args.days,
                per_day=args.per_day, per_min=args.per_min, with_claim_link=args.claim_link,
            )
            print(f"code_id:    {res['code_id']}")
            print(f"access code: {res['code']}   (shown only once, store it now)")
            if "claim_url" in res:
                print(f"claim link:  {res['claim_url']}   (valid up to 30 days, single use)")
        elif args.cmd == "list-codes":
            for row in db.list_codes():
                state = "revoked" if row["revoked"] else "expired" if row["expired"] else "active"
                print(
                    f"{row['code_id']}  {state:8} {row['label']!r:30} expires {_fmt(row['expires_at'])}  "
                    f"today {row['used_today']}/{row['per_day']} (max {row['per_min']}/min)"
                )
        elif args.cmd == "revoke":
            print("revoked" if db.revoke_code(args.code_id) else "no such code", file=sys.stdout)
        elif args.cmd == "claim-link":
            res = rotate_with_claim_link(db, settings, args.code_id)
            print(json.dumps(res, indent=2) if res else "no such code")
        elif args.cmd == "usage":
            print(json.dumps(db.usage_today(), indent=2))
        elif args.cmd == "purge":
            print(json.dumps(db.purge(args.days)))
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Access-code lifecycle helpers shared by the admin API and the CLI."""

from __future__ import annotations

import time

from .config import Settings
from .db import CLAIM_LINK_DAYS, Database


def issue_code(
    db: Database,
    settings: Settings,
    *,
    label: str,
    days_valid: int = 60,
    per_day: int | None = None,
    per_min: int | None = None,
    with_claim_link: bool = False,
) -> dict:
    code_id, plain = db.create_code(
        label,
        days_valid,
        per_day if per_day is not None else settings.default_code_per_day,
        per_min if per_min is not None else settings.default_code_per_min,
    )
    result = {"code_id": code_id, "code": plain}
    if with_claim_link:
        # The link never outlives the code it reveals.
        token = db.create_claim(code_id, plain, hours_valid=min(CLAIM_LINK_DAYS, days_valid) * 24)
        result["claim_url"] = f"{settings.public_base_url}/claim/{token}"
    return result


def rotate_with_claim_link(db: Database, settings: Settings, code_id: str) -> dict | None:
    """Plain codes are never stored (only a hash), so a new claim link needs a fresh code.

    Issues a replacement with the same label, limits and remaining validity, revokes the old one and
    returns a claim link for the new one. The plain code is held only inside the claim record until claimed.
    """
    old = db.get_code(code_id)
    if old is None:
        return None
    remaining_days = max(1, int((old["expires_at"] - time.time()) // 86400))
    new = issue_code(
        db, settings, label=old["label"], days_valid=remaining_days,
        per_day=old["per_day"], per_min=old["per_min"], with_claim_link=True,
    )
    db.revoke_code(code_id)
    return {"code_id": new["code_id"], "rotated_from": code_id, "claim_url": new["claim_url"]}

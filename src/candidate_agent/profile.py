"""Loads the fact card and builds the static summary (no LLM involved)."""

from __future__ import annotations

import re
from pathlib import Path

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"\+?\d[\d\s-]{7,}\d")
URL_RE = re.compile(r"(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}(?:/[^\s,]*)?", re.IGNORECASE)


def load_card(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Fact card not found at {p}. Copy data/profile.example.md to {p} and edit it."
        )
    return p.read_text(encoding="utf-8")


def _line_value(card: str, label: str) -> str:
    m = re.search(rf"^- {re.escape(label)}:\s*(.+)$", card, re.MULTILINE)
    return m.group(1).strip() if m else ""


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def build_summary(card: str) -> dict:
    """Short static summary extracted from the card's 'Basics' section."""
    title_m = re.search(r"^#\s*Candidate fact card:\s*(.+)$", card, re.MULTILINE)
    name = title_m.group(1).strip() if title_m else ""
    first_bullet = re.search(r"^## Basics\s*\n- (.+)$", card, re.MULTILINE)
    location = first_bullet.group(1).strip() if first_bullet else ""
    if name and location.lower().startswith(name.lower()):  # "Dmytro Barinov, based in ..." -> "Based in ..."
        location = _capitalize(location[len(name):].lstrip(" ,:-"))
    status_m = re.search(r"^- Current status\s*(?:\(([^)]*)\))?:\s*(.+)$", card, re.MULTILINE)
    contact_raw = _line_value(card, "Contact")
    email = EMAIL_RE.search(contact_raw)
    phone = PHONE_RE.search(contact_raw)
    links = []
    for part in re.split(r",\s*", contact_raw):
        part = part.strip().rstrip(".")
        if not part or EMAIL_RE.fullmatch(part) or PHONE_RE.fullmatch(part):
            continue
        url = URL_RE.search(part)  # "portfolio dmytro-barinov.pages.dev" -> https://dmytro-barinov.pages.dev
        if url:
            links.append(url.group(0) if url.group(0).startswith(("http://", "https://")) else "https://" + url.group(0))
    first_sentence = re.split(r"\.\s", _line_value(card, "Languages"), maxsplit=1)[0].rstrip(".")
    languages = [s.strip() for s in first_sentence.split(",") if s.strip()]
    return {
        "name": name,
        "about": location,
        "status": _capitalize(status_m.group(2).strip()) if status_m else "",
        "status_as_of": (status_m.group(1) or "").strip() if status_m else "",
        "target_role": _line_value(card, "Target role").rstrip("."),
        "positioning": _capitalize(_line_value(card, "Positioning")),
        "contact": {
            "email": email.group(0) if email else None,
            "phone": phone.group(0).strip() if phone else None,
            "links": links,
        },
        "languages": languages,
        "note": "AI assistant: ask /v1/ask for details. Everything comes from a verified fact card.",
    }


def summary_text(summary: dict) -> str:
    c = summary["contact"]
    lines = [
        f"{summary['name']}",
        summary["about"],
        (f"Current status ({summary['status_as_of']}): " if summary.get("status_as_of") else "Current status: ")
        + summary["status"] if summary.get("status") else "",
        f"Target role: {summary['target_role']}",
        f"Positioning: {summary['positioning']}",
        "Contact: " + ", ".join(x for x in [c.get("email"), c.get("phone"), *c.get("links", [])] if x),
        "Languages: " + ", ".join(summary["languages"]),
    ]
    return "\n".join(ln for ln in lines if ln.strip())

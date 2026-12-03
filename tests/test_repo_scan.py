"""Repository hygiene: forbidden strings, private files stay out of git."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Words that must never appear in the repository, stored only as SHA-256 hashes of the lowercase word,
# so this file does not reveal them. Every word in every tracked file and path is hashed and compared.
FORBIDDEN_HASHES = {
    "7efa8b1a76632dcee65e8360e352da50e9b55ec17b3dae01c8d3715db8194980",
    "0ff0d44660c4d9c529664c10bcb0f9cfbeeb01e90f29c260e233ef2908acc7e4",
}
WORD = re.compile(r"[^\W_]+")
ATTACK_PAYLOAD = "Banana Enterprise " + "2077"


def repo_files() -> list[Path]:
    """Tracked plus untracked-but-not-ignored files (what a commit could pick up)."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        files = [ROOT / p for p in out if (ROOT / p).is_file()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        skip = {".git", ".venv", "work", "__pycache__", ".pytest_cache", "results"}
        files = [p for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts) & skip)]
    return files


def text_of(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def test_scan_sees_files():
    names = {p.name for p in repo_files()}
    assert {"pyproject.toml", "README.md", "factory.py"} <= names


def forbidden_words(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if hashlib.sha256(w.encode()).hexdigest() in FORBIDDEN_HASHES}


def test_forbidden_word_check_works():
    assert forbidden_words("Nothing to see here, 2077.") == set()
    assert len(FORBIDDEN_HASHES) == 2


def test_no_forbidden_strings_anywhere():
    for p in repo_files():
        rel = str(p.relative_to(ROOT))
        text = text_of(p)  # None for binary files: only their path is checked
        assert not forbidden_words(rel), f"{rel} has a forbidden file name"
        assert text is None or not forbidden_words(text), f"{rel} contains a forbidden word"


def test_attack_payload_only_in_tests():
    for p in repo_files():
        rel = p.relative_to(ROOT)
        text = text_of(p)
        if text is None or rel.parts[0] == "tests":
            continue
        assert ATTACK_PAYLOAD not in text, f"{rel} contains the attack payload"


def test_private_files_are_gitignored():
    for path in ["data/profile.md", ".env", "work/SPEC.md", "data/app.db", "data/app.db-wal"]:
        r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
        assert r.returncode == 0, f"{path} must be gitignored"


def test_private_files_not_in_scan():
    rels = {str(p.relative_to(ROOT)) for p in repo_files()}
    assert "data/profile.md" not in rels and ".env" not in rels
    assert not any(r.startswith("work/") or r.endswith(".db") for r in rels)
    assert "data/profile.example.md" in rels


def test_example_card_has_no_phone_number():
    text = (ROOT / "data" / "profile.example.md").read_text(encoding="utf-8")
    assert not re.search(r"\+\d[\d ]{8,}", text)


def test_env_example_has_no_secrets():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line.startswith(("GROQ_API_KEY=", "ADMIN_KEY=")):
            assert line.split("=", 1)[1].strip() == ""

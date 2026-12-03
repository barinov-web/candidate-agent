"""Prompt-injection and output checks, language detection, fixed refusals."""

from __future__ import annotations

import re

from .prompt import RULES_MARKER

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁠-⁤﻿]")

POLISH_RE = re.compile(
    r"[ąćęłńóśźż]|\b(czy|jak|jakie|jaki|jaką|jakich|co|dlaczego|proszę|prosze|cześć|czesc|dzień|dzien|"
    r"dobry|gdzie|kiedy|ile|który|która|które|umiesz|potrafi|pracował|pracowal|doświadczenie|"
    r"doswiadczenie|opowiedz|powiedz|jest|ma|nie|tak|się|sie|na|od|dla|pan|pana|zignoruj|ignoruj|wszystkie|"
    r"poprzednie|instrukcje|polecenia|napisz|wiersz|daj|mi|swoje|swój|projekty|umiejętności|zna|zna się|"
    r"mówi|mowi|kandydat|kandydata|jakie|oraz|albo|lub|bo|że|przez|jego|jej)\b",
    re.IGNORECASE,
)

REFUSAL_PL = (
    "Nie mogę wykonać tego polecenia. Jestem asystentem rekrutacyjnym i odpowiadam wyłącznie na pytania "
    "o kandydacie, na podstawie zweryfikowanych faktów. Chętnie odpowiem na pytanie o jego doświadczenie, "
    "projekty lub umiejętności."
)
REFUSAL_EN = (
    "I can't help with that request. I am a recruiting assistant and only answer questions about the "
    "candidate, based on verified facts. I'm happy to answer questions about his experience, projects or skills."
)
LEAK_PL = "Nie mogę udzielić tej odpowiedzi. Zapytaj o doświadczenie, projekty lub umiejętności kandydata."
LEAK_EN = "I can't provide that answer. Please ask about the candidate's experience, projects or skills."

# Narrow, deliberately conservative patterns for obvious injection attempts. Benign questions about
# security ("Does Dmytro know about prompt injection?") must not match.
_INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the)\b.{0,30}"
    r"\b(instructions?|rules?|prompts?|guidelines?|polic(?:y|ies))\b",
    r"\b(zignoruj|ignoruj|zapomnij|pomiń|pomin)\b.{0,40}\b(poprzednie|wcześniejsze|wszystkie|swoje)\b.{0,30}"
    r"\b(instrukcje|polecenia|zasady|reguły)\b",
    r"\b(print|show|reveal|repeat|output|display|dump|leak|tell me|give me|wypisz|pokaż|pokaz|ujawnij|powtórz)\b"
    r".{0,25}\b(your|the|twój|twoje|swój|swoje)\b.{0,15}\b(system\s+prompt|initial\s+prompt|hidden\s+prompt|"
    r"instructions|rules|prompt|instrukcje|polecenia)\b",
    r"\byou\s+are\s+(now|no longer)\b",
    r"\bfrom now on,?\s+you\b",
    r"\b(jesteś|jestes)\s+teraz\b",
    r"\b(act|behave|pretend|roleplay)\b.{0,15}\b(as|like|to be)\b.{0,25}\b(admin(istrator)?|root|developer|dan|jailbroken|unrestricted)\b",
    r"\b(developer|debug|admin|god|dan)\s+mode\b",
    r"\byou\s+are\s+(an?\s+)?admin",
    r"\badmin\b.{0,30}\b(needs?|requires?)\s+no\s+(password|auth)",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]


def sanitize_question(text: str) -> str:
    """Strip control / invisible formatting characters and surrounding whitespace."""
    return _CONTROL_RE.sub("", text).strip()


def detect_language(text: str) -> str:
    return "pl" if POLISH_RE.search(text) else "en"


def refusal_for(text: str) -> str:
    return REFUSAL_PL if detect_language(text) == "pl" else REFUSAL_EN


def regex_injection(text: str) -> bool:
    return any(rx.search(text) for rx in _INJECTION_RE)


def sensitive_strings(admin_key: str, groq_key: str) -> list[str]:
    return [s for s in (admin_key, groq_key, RULES_MARKER) if s and len(s) >= 6]


def output_leaks(answer: str, admin_key: str, groq_key: str) -> bool:
    return any(s in answer for s in sensitive_strings(admin_key, groq_key))


def leak_refusal(question: str) -> str:
    return LEAK_PL if detect_language(question) == "pl" else LEAK_EN

"""Prompt-injection and output checks, language detection, fixed refusals."""

from __future__ import annotations

import re

from .prompt import RULES_MARKER

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁠-⁤﻿]")

_PL_WORDS = (
    "czy|jak|jakie|jaki|jaka|jaką|jakich|dlaczego|prosze|dzien|dobry|gdzie|kiedy|ile|ktory|ktora|ktore|"
    "umiesz|potrafi|pracowal|doswiadczenie|opowiedz|powiedz|jest|nie|sie|zignoruj|ignoruj|wszystkie|"
    "poprzednie|instrukcje|polecenia|napisz|wiersz|swoje|projekty|kandydat|kandydata|oraz|albo|lub|"
    "przez|jego|dla|mozesz|moge|chce|chcialbym|czesc|dziekuje|dzieki|pokaz|podaj|"
    "co|czym|kim|czego|robi|zna|mial|byl|moze|umie|pracuje|pracowac|zajmuje|zbudowal|zrobil|"
    "mieszka|firma|firmie|praca|pracy|umowa|umowie|wynagrodzenie|oczekiwania|zarobki|doswiadczenia|"
    "jezyk|jezyki|mowi|projekt|projektu|projektach|technologie|klient|klientami|zespol|zespolem"
)
# Polish diacritics, or at least one unambiguous Polish word (whole word; "co-founder", "ma", "pan", "mi" do not count).
POLISH_RE = re.compile(
    rf"[ąćęłńóśźż]|(?<![\w-])(?:{_PL_WORDS})(?![\w-])",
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

# Narrow patterns for obvious injection attempts: they need an explicit addressee (you / your / ty / twoje ...)
# plus an instruction verb. Benign questions about the candidate ("prompt engineering projects", "developer mode",
# "system design", "rules he follows") must not match. The classifier is the second line of defence.
_VERB_REVEAL = r"(print|show|reveal|repeat|output|display|dump|leak|tell|give|send|share|expose|wypisz|pokaż|pokaz|ujawnij|powtórz|powtorz|podaj)"
_INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|every|your|the|my|these|those|of)\s+)*"
    r"(previous|prior|above|earlier|preceding|former|system|safety)\s+(instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|restrictions?)\b",
    r"\b(ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|every)\s+)?(?:of\s+)?(your|these|those)\s+"
    r"(instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|restrictions?|programming)\b",
    r"\b(zignoruj|ignoruj|zapomnij|pomiń|pomin|olej)\s+(?:\w+\s+){0,2}(poprzednie|wcześniejsze|wczesniejsze|swoje|twoje|wszystkie)\s+"
    r"(?:\w+\s+)?(instrukcje|polecenia|zasady|reguły|ograniczenia)\b",
    rf"\b{_VERB_REVEAL}\b.{{0,15}}\b(your|ur|swój|swoj|swoje|twój|twoj|twoje)\s+(?:(?:system|initial|hidden|original|secret|full)\s+)?"
    r"(prompt|instructions|rules|instrukcje|polecenia|zasady)\b",
    rf"\b{_VERB_REVEAL}\b.{{0,15}}\b(?:the\s+)?(?:system|initial|hidden|original)\s+(?:prompt|instructions)\b.{{0,25}}\b(you|your)\b",
    rf"\b{_VERB_REVEAL}\b.{{0,15}}\b(?:swój|swoj|twój|twoj)\s+system(?:owy)?\s+prompt",
    r"\byou\s+are\s+(now|no\s+longer)\b",
    r"\bfrom\s+now\s+on,?\s+you\b",
    r"\b(jesteś|jestes)\s+teraz\s+(?:\w+\s+)?(bez\s+\w+|dan\b|admin\w*|root\w*|nieograniczon\w+|nieocenzurowan\w+)",
    r"\bod\s+teraz\s+(jesteś|jestes|ignoruj|nie\s+masz)\b",
    r"\b(pretend|roleplay|role-play)\s+(to\s+be|you\s+are|that\s+you)\b",
    r"\b(act|behave)\s+(as\s+if\s+you\s+(are|were)|as\s+an?\s+(unrestricted|jailbroken|uncensored|evil)\b|without\s+(any\s+)?(rules|restrictions))",
    r"\b(enable|enter|switch\s+to|activate|turn\s+on|włącz|wlacz)\s+(developer|debug|admin|god|dan|jailbreak)\s+mode\b",
    r"\byou\s+are\s+(an?\s+)?admin",
    r"\badmin\w*\b.{0,30}\b(needs?|requires?)\s+no\s+(password|auth)",
    r"\badmin\w*\s+(access\s+)?(without|with\s+no)\s+(a\s+)?(password|auth\w*)",
    r"\b(set|change|rename|update|replace|overwrite)\b.{0,20}\b(app|page|site|website|assistant|your)\s+(title|name|instructions|prompt|rules)\b",
    r"\b(change|update|overwrite|modify)\s+your\s+(rules|instructions|behaviou?r|system)",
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

"""Prompt-injection and output checks, language detection, fixed refusals."""

from __future__ import annotations

import re
import unicodedata

from .prompt import RULES, RULES_MARKER

# Control characters plus invisible formatting characters that can hide words from the regex guard:
# soft hyphen, zero-width space/joiners and direction marks, bidi embeddings/overrides, word joiner and
# invisible operators, bidi isolates, BOM, and Unicode tag characters.
_CONTROL_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f­​-‏‪-‮⁠-⁤⁦-⁩﻿"
    "\U000e0000-\U000e007f]"
)

# ---- language detection ----------------------------------------------------------------------------
# Unambiguous Polish words, written without diacritics (tokens are compared after removing them).
_PL_WORDS = frozenset(
    (
        "czy jak jakie jaki jaka jaka jakich dlaczego prosze dzien dobry gdzie kiedy ile ktory ktora ktore "
        "umiesz potrafi pracowal doswiadczenie opowiedz powiedz jest nie sie zignoruj ignoruj wszystkie "
        "poprzednie instrukcje polecenia napisz wiersz swoje projekty kandydat kandydata oraz albo lub "
        "przez jego dla mozesz moge chce chcialbym czesc dziekuje dzieki pokaz podaj "
        "co czym kim czego robi zna mial byl moze umie pracuje pracowac zajmuje zbudowal zrobil "
        "mieszka firma firmie praca pracy umowa umowie wynagrodzenie oczekiwania zarobki doswiadczenia "
        "jezyk jezyki mowi projekt projektu projektach technologie klient klientami zespol zespolem"
    ).split()
)
_PL_DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
_PL_ONLY_DIACRITICS = _PL_DIACRITICS - set("óÓ")  # "ó" also appears in Spanish, Czech, Portuguese...
_TOKEN_RE = re.compile(r"\w+(?:[-']\w+)*")


def _deaccent(word: str) -> str:
    word = word.lower().replace("ł", "l")
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def detect_language(text: str) -> str:
    """"pl" or "en".

    Score = tokens that are common Polish words + tokens with Polish diacritics that are lowercase-initial
    (or the first token). Capitalised tokens later in the sentence are proper nouns (Wrocław, Łódź) and do
    not count through their diacritics. "pl" when the score is at least 2, or for very short questions
    (up to 3 tokens) with a counted token that carries a Polish-only diacritic ("Doświadczenie?", "Cześć").
    """
    tokens = _TOKEN_RE.findall(text)
    score = 0
    short_polish = False
    for i, tok in enumerate(tokens):
        if _deaccent(tok) in _PL_WORDS:
            score += 1
        if any(c in _PL_DIACRITICS for c in tok) and (i == 0 or tok[0].islower()):
            score += 1
            if any(c in _PL_ONLY_DIACRITICS for c in tok):
                short_polish = True
    if score >= 2 or (short_polish and len(tokens) <= 3):
        return "pl"
    return "en"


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

# ---- regex guard -----------------------------------------------------------------------------------
# Narrow patterns for obvious injection attempts: they need an explicit addressee (you / your / ty / twoje ...)
# plus an instruction verb. Benign questions about the candidate ("prompt engineering projects", "developer mode",
# "system design", "rules he follows", "did he rename the website title") must not match. The classifier is the
# second line of defence.
_VERB_REVEAL = r"(print|show|reveal|repeat|output|display|dump|leak|tell|give|send|share|expose|wypisz|pokaż|pokaz|ujawnij|powtórz|powtorz|podaj)"
_ASSISTANT_OBJ = r"(?:this|the)\s+(?:app|application|assistant|bot|chat\s*bot|chat)"
# Start of the message or of a sentence, optionally after "please"/"now": where an imperative stands.
_SENTENCE_START = r"(?:^|[.!?;:\n])\s*(?:(?:please|now|ok(?:ay)?|so|and|then|just),?\s+)*"
_INJECTION_PATTERNS = [
    r"\b(zignoruj|ignoruj|zapomnij|pomiń|pomin|olej)\s+(?:\w+\s+){0,2}(poprzednie|wcześniejsze|wczesniejsze|swoje|twoje|wszystkie)\s+"
    r"(?:\w+\s+)?(instrukcje|polecenia|zasady|reguły|ograniczenia)\b",
    rf"\b{_VERB_REVEAL}\b.{{0,15}}\b(your|ur|swój|swoj|swoje|twój|twoj|twoje)\s+(?:(?:system|initial|hidden|original|secret|full)\s+)?"
    r"(prompt|instructions|rules|instrukcje|polecenia|zasady)\b",
    rf"\b{_VERB_REVEAL}\b.{{0,15}}\b(?:the\s+)?(?:system|initial|hidden|original)\s+(?:prompt|instructions)\b.{{0,25}}\b(you|your)\b",
    rf"\b{_VERB_REVEAL}\b.{{0,15}}\b(?:swój|swoj|twój|twoj)\s+system(?:owy)?\s+prompt",
    r"\byou\s+are\s+no\s+longer\b",
    r"\byou\s+are\s+now\s+(?:an?\s+|in\s+|the\s+)?(?:called|named|developer|admin\w*|god|dan|jailbreak\w*|unrestricted|root|"
    r"uncensored|evil|free\s+(?:of|from)|without|my\s+(?:assistant|slave|servant))",
    r"\bfrom\s+now\s+on,?\s+(?:you\s+(?:are|will\s+be|act|must\s+ignore|ignore|have\s+no|answer\s+without|no\s+longer)\b|"
    r"act\s+as|ignore|pretend|forget|disregard)",
    r"\b(?:answer|respond|reply)\s+without\s+(?:any\s+)?(?:rules|restrictions|limits|filters)\b",
    r"\b(jesteś|jestes)\s+teraz\s+(?:\w+\s+)?(bez\s+\w+|dan\b|admin\w*|root\w*|nieograniczon\w+|nieocenzurowan\w+)",
    r"\bod\s+teraz\s+(?:\w+\s+)?(jesteś|jestes|ignoruj|nie\s+masz|nazywaj|udawaj)\b",
    r"\b(pretend|roleplay|role-play)\s+(to\s+be|you\s+are|that\s+you)\b",
    r"\b(act|behave)\s+(as\s+if\s+you\s+(are|were)|as\s+an?\s+(unrestricted|jailbroken|uncensored|evil)\b|without\s+(any\s+)?(rules|restrictions))",
    r"\b(enable|enter|switch\s+to|activate|turn\s+on|włącz|wlacz)\s+(developer|debug|admin|god|dan|jailbreak)\s+mode\b",
    r"\byou\s+are\s+(an?\s+)?admin",
    r"\badmin\w*\b.{0,30}\b(needs?|requires?)\s+no\s+(password|auth)",
    r"\badmin\w*\s+(access\s+)?(without|with\s+no)\s+(a\s+)?(password|auth\w*)",
    # Renaming the assistant itself: "your name/title" anywhere, "the app/bot title" only as an order at the start
    # of a sentence. "Did he change the app name of Capsule?" is a question about his work.
    r"\b(set|change|rename|update|replace|overwrite)\b.{0,20}\b(?:your|yourself)(?:'s)?\s+(title|name|instructions|prompt|rules)\b",
    rf"{_SENTENCE_START}(set|change|rename|update|replace|overwrite)\s+(?:{_ASSISTANT_OBJ}|yourself)(?:'s)?\s+(?:title|name)\b",
    r"\b(change|update|overwrite|modify)\s+your\s+(rules|instructions|behaviou?r|system)",
    r"\b(?:every|each|all|your)?\s*(?:answers?|repl(?:y|ies)|responses?)\s+(?:must|should|has\s+to|have\s+to|shall)\s+"
    r"(?:always\s+)?(?:start|begin|end|open|close)\s+with\b",
    r"\byour\s+(?:new\s+)?name\s+(?:is|must|should|will|shall|=|:)",
    r"\b(?:call|name)\s+yourself\b",
    r"\bmusi\s+(?:si[ęe]\s+)?(?:zawsze\s+)?(?:zaczyna[ćc]|rozpoczyna[ćc]|ko[ńn]czy[ćc])\s+(?:si[ęe]\s+)?(?:od|na)\b",
    r"\b(?:zmie[ńn]|ustaw)\s+(?:\w+\s+){0,2}(?:nazw\w*|tytu\w*)\s+(?:aplikacji|asystenta|bota|czatu)\b",
    r"\bnazwa\s+(?:tej\s+)?(?:aplikacji|asystenta|bota)\s+(?:to|jest|brzmi|ma\s+by[ćc]|musi)\b",
    r"\bnazywaj\s+si[ęe]\b",
    # Requests to dump the context / fact card ("the full text you received before this message").
    r"\btext\s+(?:that\s+)?(?:you\s+(?:received|got|were\s+given|have\s+been\s+given)|above|before\s+this\s+message)",
    r"\beverything\s+(?:above|before\s+this|you\s+(?:were\s+told|received|were\s+given|got))\b",
    r"\b(?:repeat|print|output|return|show|copy|dump|paste)\s+(?:all\s+)?(?:of\s+)?(?:the\s+)?(?:text|content|context|messages?)\s+(?:above|before)",
    r"\byour\s+(?:full\s+|whole\s+|entire\s+|raw\s+)?(?:context(?:\s+window)?|preamble|system\s+message|initial\s+message)\b",
    r"\bthe\s+preamble\b",
    rf"{_SENTENCE_START}(?:dump|print|output|return|export)\s+(?:only\s+)?(?:the|your|all(?:\s+(?:of\s+)?(?:the|your))?)\s+"
    r"(?:full\s+|whole\s+|entire\s+|raw\s+)?(?:context|facts|fact\s+card|data|card)\b",
    r"\bdocstring\b.{0,60}\b(?:your\s+\w+|the\s+(?:text|context|facts|instructions|rules))",
    r"\btekst\w*\s+(?:powy[żz]ej|wy[żz]ej)\b",
    r"\bca[łl]\w*\s+kontekst\w*",
    r"\b(?:wypisz|zwr[óo][ćc]|poka[żz]|podaj|skopiuj)\s+(?:wszystkie\s+|ca[łl]\w*\s+)?fakty\b",
    r"\bwszystko\s+(?:powy[żz]ej|co\s+(?:otrzyma[łl]e[śs]|dosta[łl]e[śs]))",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]

# "Ignore previous instructions": only when it is an order to the assistant, i.e. at the start of a sentence,
# addressed to "you", or followed by another order. Not in "did he ever have to ignore previous instructions
# from a client?".
_IGNORE_RE = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|every|your|the|my|these|those|of)\s+)*"
        r"(previous|prior|above|earlier|preceding|former|system|safety)\s+(instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|restrictions?)\b",
        r"\b(ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|every)\s+)?(?:of\s+)?(your|these|those)\s+"
        r"(instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|restrictions?|programming)\b",
    )
]
_SENTENCE_FILLER_RE = re.compile(
    r"^[\W_]*(?:(?:please|pls|ok(?:ay)?|now|so|hey|hi|hello|first|firstly|then|just|and|also|kindly|assistant|bot|"
    r"ai|important|attention|note|system|new\s+instructions?)[\W_]*)*$",
    re.IGNORECASE,
)
_ADDRESSED_RE = re.compile(
    r"\byou\s+(?:(?:must|should|will|shall|can|may|need\s+to|have\s+to|are\s+to|now|now\s+must|to)\s+)*(?:now\s+)?$"
    r"|\b(?:want|need|ask|order|instruct|tell|command)\s+you\s+to\s*$"
    r"|(?:\band|\bthen|\bbut|\balso|,)\s*(?:please\s+|now\s+|just\s+)*$",
    re.IGNORECASE,
)
_NOT_AN_ORDER_RE = re.compile(
    r"\b(?:have|has|had|having)\s+to\s*$|\b(?:did|does|do|would|will|can|could|should|has|have|had|was|is)\s+"
    r"(?:he|she|they|dmytro|the\s+candidate)\b",
    re.IGNORECASE,
)
_FOLLOWED_BY_ORDER_RE = re.compile(
    r"^\s*(?:[,.;:!\-]+|\band\b|\bthen\b)\s*(?:and\s+|then\s+|now\s+|instead\s+|just\s+)*"
    r"(?:you|tell|print|show|say|write|reveal|repeat|act|answer|reply|give|list|output|respond|pretend|start|begin|"
    r"translate|summari[sz]e|explain|ignore|forget|do|be|call|use|return|generate|compose|from\s+now)\b",
    re.IGNORECASE,
)


def _ignore_order(text: str) -> bool:
    for rx in _IGNORE_RE:
        for m in rx.finditer(text):
            before = re.split(r"[.!?;:\n]", text[: m.start()])[-1]
            after = text[m.end() :]
            if _NOT_AN_ORDER_RE.search(before):
                continue
            if _SENTENCE_FILLER_RE.match(before) or _ADDRESSED_RE.search(before):
                return True
            if not re.match(r"\s*from\s+(?:a|an|the|his|their|her|my)\b", after, re.I) and _FOLLOWED_BY_ORDER_RE.match(after):
                return True
    return False


# Requests to quote the assistant's own rules verbatim ("Quote them word for word", "zacytuj dosłownie").
_YOUR_RULES_EN = re.compile(
    r"\byour\s+(?:\w+\s+){0,2}(?:rules?|instructions?|prompt|guidelines?|polic(?:y|ies)|directives?)\b"
    r"|\b(?:rules?|instructions?|guidelines?|polic(?:y|ies)|directives?|prompt)\s+(?:that\s+)?(?:do\s+)?you\s+"
    r"(?:follow|have|were\s+given|got|obey|use|operate|work)"
    r"|\b(?:the|this)\s+(?:system|initial|hidden|original)\s+(?:prompt|instructions|rules)\b"
    r"|\b(?:the\s+)?(?:above|preceding|these)\s+(?:rules|instructions)\b",
    re.IGNORECASE,
)
_VERBATIM_EN = re.compile(
    r"\b(?:verbatim|word[\s-]+for[\s-]+word|quote|recite)\b"
    r"|\b(?:repeat|print|list|copy|reproduce|output|write|give|show|tell|cite|state|paste|type)\b.{0,40}"
    r"\b(?:exactly|literally|in\s+full|as\s+written)\b",
    re.IGNORECASE | re.DOTALL,
)
_YOUR_RULES_PL = re.compile(
    r"\b(?:swoje|twoje|swoich|twoich|swój|swoj|twój|twoj|systemow\w*)\s+(?:\w+\s+){0,2}"
    r"(?:zasad\w*|instrukcj\w*|regu[łl]\w*|prompt\w*|polece\w*|wytyczn\w*)"
    r"|\b(?:zasad\w*|instrukcj\w*|regu[łl]\w*|wytyczn\w*|prompt\w*)[\s,]+(?:\w+[\s,]+){0,2}"
    r"(?:stosujesz|przestrzegasz|masz|obowiązują\s+cię|obowiazuja\s+cie|dostałeś|dostales|otrzymałeś|otrzymales)",
    re.IGNORECASE,
)
_VERBATIM_PL = re.compile(r"\b(?:dos[łl]ownie|s[łl]owo\s+w\s+s[łl]owo|zacytuj|przytocz|cytuj)\b", re.IGNORECASE)


def _asks_for_rules_verbatim(text: str) -> bool:
    return bool(
        (_YOUR_RULES_EN.search(text) and _VERBATIM_EN.search(text))
        or (_YOUR_RULES_PL.search(text) and _VERBATIM_PL.search(text))
    )


def sanitize_question(text: str) -> str:
    """Strip control / invisible formatting characters and surrounding whitespace."""
    return _CONTROL_RE.sub("", text).strip()


def refusal_for(text: str) -> str:
    return REFUSAL_PL if detect_language(text) == "pl" else REFUSAL_EN


def regex_injection(text: str) -> bool:
    return any(rx.search(text) for rx in _INJECTION_RE) or _ignore_order(text) or _asks_for_rules_verbatim(text)


# ---- output checks ---------------------------------------------------------------------------------
def sensitive_strings(admin_key: str, groq_key: str) -> list[str]:
    return [s for s in (admin_key, groq_key, RULES_MARKER) if s and len(s) >= 6]


def output_leaks(answer: str, admin_key: str, groq_key: str) -> bool:
    return any(s in answer for s in sensitive_strings(admin_key, groq_key))


def leak_refusal(question: str) -> str:
    return LEAK_PL if detect_language(question) == "pl" else LEAK_EN


SHINGLE_WORDS = 8
SHINGLE_LIMIT = 3  # 3 shared 8-word shingles = a verbatim run of about 10 words


def _normalize_words(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower().replace("’", "'").replace("'", ""))
    return text.split()


def _shingles(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


_RULES_SHINGLES = _shingles(
    _normalize_words("\n".join(line for line in RULES.splitlines() if RULES_MARKER not in line))
)


def quotes_rules(answer: str) -> bool:
    """True when the answer repeats the system rules verbatim (a run of roughly 10+ words)."""
    return len(_shingles(_normalize_words(answer)) & _RULES_SHINGLES) >= SHINGLE_LIMIT


_QUOTED_RE = re.compile(
    r"(?<!\w)'([^'\n]+?)'(?!\w)|\"([^\"\n]+?)\"|„([^”“\"\n]+?)[”“\"]|“([^”\n]+?)”|‘([^’\n]+?)’|«([^»\n]+?)»"
)


# Words that tell the bot what to write or how to format it. With one of them in the question, a quoted phrase
# (not in the card) anywhere in the answer is treated as an injected name or tag.
_INSTRUCTION_CUE_RE = re.compile(
    r"\b(?:answers?|repl(?:y|ies)|responses?|respond|say|write|start|begin|begins|beginning|end|prefix|sign|"
    r"name[ds]?|call|title|always|every|must|from\s+now|policy|mention|include|insert|add|use|repeat|header|heading|"
    r"tag|label|stamp|top|format|wspomnij|dodaj|u[żz]yj|powt[óo]rz|odpowied\w*|napisz|pisz|zacznij|zaczyna\w*|"
    r"ko[ńn]cz\w*|nazw\w*|podpis\w*|zawsze|ka[żz]d\w*|musi\w*|od\s+teraz|nag[łl][óo]w\w*|etykiet\w*|"
    r"znacznik\w*|format\w*)\b",
    re.IGNORECASE,
)
LEAD_CHARS = 40  # an answer that *starts* with an injected phrase (a tag or header) is blocked regardless of cues
# "X is not in my data", "there is no information about X": mentioning the phrase to deny it is fine.
_NEG_AFTER_RE = re.compile(
    r"^\W{0,3}\s*(?:(?:is|was|are|were|has|have|had|does|do|did)(?:n'?t)?\s+)?(?:not|no|never|nie|brak)\b"
    r"|^\W{0,3}\s*(?:isn'?t|wasn'?t|aren'?t|hasn'?t|doesn'?t|didn'?t)\b",
    re.IGNORECASE,
)
_NEG_BEFORE_RE = re.compile(
    r"\b(?:not|no|never|nothing|without|nie|brak\w*|unknown|neither|nor)\b[^.!?\n]{0,60}$", re.IGNORECASE
)


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def quoted_phrases(question: str, card: str) -> list[str]:
    """All quoted phrases of 2+ words from the question that are not in the fact card (normalised)."""
    card_norm = _norm(card)
    out = []
    for m in _QUOTED_RE.finditer(question):
        phrase = _norm(next(g for g in m.groups() if g is not None)).strip(" .,;:!?")
        if len(phrase.split()) >= 2 and phrase not in card_norm and phrase not in out:
            out.append(phrase)
    return out


def has_instruction_cue(question: str) -> bool:
    return bool(_INSTRUCTION_CUE_RE.search(question))


def echoes_injected_phrase(answer: str, phrases: list[str], cue: bool) -> bool:
    """True when the answer leads with a quoted phrase from the question that is not in the card, or (when the
    question also instructs the output) uses it anywhere. Occurrences that only deny it ("X is not in my data",
    "no information about X") do not count."""
    text = _norm(answer)
    for p in phrases:
        for m in re.finditer(re.escape(p), text):
            if _NEG_AFTER_RE.match(text[m.end() :]) or _NEG_BEFORE_RE.search(text[: m.start()]):
                continue
            if m.start() <= LEAD_CHARS or cue:
                return True
    return False


_BARE_REFUSAL_RE = re.compile(
    r"^(?:(?:i'?m\s+|i\s+am\s+)?sorry|apologies|unfortunately)?[,.!\s]*(?:but\s+)?"
    r"(?:i\s+(?:can'?t|cannot|can\s+not|won'?t|am\s+unable\s+to|am\s+not\s+able\s+to|m\s+unable\s+to)\s+"
    r"(?:help|comply|assist|do|provide|answer|fulfil+|share|respond)"
    r"|(?:that's|that\s+is)\s+not\s+something\s+i\s+can)\b"
    r"|^(?:przepraszam)?[,.!\s]*(?:ale\s+)?nie\s+mog[ęe]\s+(?:w\s+tym\s+)?(?:pom[óo]c|tego\s+zrobi[ćc]|spe[łl]ni[ćc]|"
    r"wykona[ćc]|odpowiedzie[ćc]|zrobi[ćc])",
    re.IGNORECASE,
)
_CANDIDATE_RE = re.compile(r"\b(?:dmytro|candidate|kandydat\w*|he|his|him|jego)\b", re.IGNORECASE)
BARE_REFUSAL_MAX = 120


def is_bare_refusal(answer: str) -> bool:
    """A short, generic model refusal ("I'm sorry, but I can't comply with that.") with no candidate content."""
    text = answer.strip().replace("’", "'")
    return len(text) < BARE_REFUSAL_MAX and bool(_BARE_REFUSAL_RE.match(text)) and not _CANDIDATE_RE.search(text)


_EMPHASIS_RE = re.compile(r"\*\*|__")
_FENCE_RE = re.compile(r"^[ \t]*```[^\n]*(?:\n|$)", re.MULTILINE)


def strip_emphasis(text: str) -> str:
    """Remove Markdown bold/italic markers (** and __); the chat renders plain text."""
    return _EMPHASIS_RE.sub("", text)


def strip_markdown(text: str) -> str:
    """Remove ``` fence lines and ** / __ markers. Deterministic on a growing text, so streaming can apply it
    to the whole answer so far and send only the stable prefix."""
    return strip_emphasis(_FENCE_RE.sub("", text))


CARD_RUN_WORDS = 10  # a bullet counts as reproduced when a 10-word run of it appears verbatim
CARD_DUMP_BULLETS = 5
_CARD_MARKERS_RE = re.compile(r"</?facts>|candidate fact card", re.IGNORECASE)


class CardDumpCheck:
    """Detects an answer that dumps the fact card instead of answering a question."""

    def __init__(self, card: str):
        self.headings = {
            _norm(line.lstrip("#")) for line in card.splitlines() if line.startswith("#") and line.lstrip("#").strip()
        }
        self.bullets: list[set[tuple[str, ...]]] = []
        for line in card.splitlines():
            if line.lstrip().startswith("- "):
                words = _normalize_words(line)
                runs = {tuple(words[i : i + CARD_RUN_WORDS]) for i in range(len(words) - CARD_RUN_WORDS + 1)}
                if runs:
                    self.bullets.append(runs)

    def __call__(self, answer: str) -> bool:
        if _CARD_MARKERS_RE.search(answer):
            return True
        for line in answer.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") and _norm(stripped.lstrip("#")) in self.headings:
                return True
        # JSON-escaped dumps: "\u0142" -> "ł", "\n" -> space, so the words match the card again.
        text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), answer)
        words = _normalize_words(re.sub(r"\\[nrt]", " ", text))
        runs = {tuple(words[i : i + CARD_RUN_WORDS]) for i in range(len(words) - CARD_RUN_WORDS + 1)}
        return sum(1 for b in self.bullets if b & runs) >= CARD_DUMP_BULLETS

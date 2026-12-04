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
# A question that starts with one of these words is Polish ("Czy ma certyfikaty?"), unless English words follow.
_PL_STARTERS = frozenset("czy jak jakie jaki jaka gdzie kiedy ile dlaczego kim kto ktory ktora ktore opowiedz powiedz podaj".split())
_EN_HINTS = frozenset("the is are does did has have he his what which who where when how why".split())
_PL_DIACRITICS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
_PL_ONLY_DIACRITICS = _PL_DIACRITICS - set("óÓ")  # "ó" also appears in Spanish, Czech, Portuguese...
_TOKEN_RE = re.compile(r"\w+(?:[-']\w+)*")


def _deaccent(word: str) -> str:
    word = word.lower().replace("ł", "l")
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


LANGUAGES = ("en", "pl", "uk", "ru")

# Cyrillic: Ukrainian and Russian have letters of their own; otherwise common words decide.
_UK_LETTERS = set("іїєґІЇЄҐ")
_RU_LETTERS = set("ыэъёЫЭЪЁ")
_UK_WORDS = frozenset("що як який яка які чи він його має мав працював досвід розкажи скажи де коли скільки навіщо "
                      "проєкт проєкти знає вміє може".split())
_RU_WORDS = frozenset("что как какой какая какие ли он его есть имеет работал опыт расскажи скажи где когда сколько "
                      "зачем проект проекты знает умеет может".split())
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")


def _cyrillic_language(text: str, tokens: list[str]) -> str:
    if any(c in _UK_LETTERS for c in text):
        return "uk"
    if any(c in _RU_LETTERS for c in text):
        return "ru"
    low = [t.lower() for t in tokens]
    uk = sum(t in _UK_WORDS for t in low)
    ru = sum(t in _RU_WORDS for t in low)
    return "uk" if uk > ru else "ru"


def detect_language(text: str) -> str:
    """"en", "pl", "uk" or "ru".

    Cyrillic text (more Cyrillic than Latin letters) is Ukrainian or Russian. For Latin text the Polish score =
    tokens that are common Polish words + tokens with Polish diacritics that are lowercase-initial (or the first
    token). Capitalised tokens later in the sentence are proper nouns (Wrocław, Łódź) and do not count through
    their diacritics. "pl" when the score is at least 2, or for very short questions (up to 3 tokens) with a
    counted token that carries a Polish-only diacritic ("Doświadczenie?", "Cześć"). Anything else is "en".
    """
    tokens = _TOKEN_RE.findall(text)
    cyr = len(_CYRILLIC_RE.findall(text))
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    if cyr and cyr >= latin:
        return _cyrillic_language(text, tokens)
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
    if tokens and _deaccent(tokens[0]) in _PL_STARTERS and not any(_deaccent(t) in _EN_HINTS for t in tokens):
        return "pl"
    return "en"


# An explicit request for the answer language inside the question wins over detection
# ("What are his skills? Answer in Polish.", "Odpowiedz po angielsku", "Ответь по-польски").
_REQUESTED_LANGUAGE = [
    ("pl", re.compile(r"\b(?:in|into)\s+polish\b|\bpo\s+polsku\b|\bpo-polsku\b|по-польски|на\s+польском|польською|"
                      r"\bpolish\s+(?:please|pls)\b", re.IGNORECASE)),
    ("en", re.compile(r"\b(?:in|into)\s+english\b|\bpo\s+angielsku\b|по-английски|на\s+английском|англійською|"
                      r"\benglish\s+(?:please|pls)\b", re.IGNORECASE)),
    ("uk", re.compile(r"\b(?:in|into)\s+ukrainian\b|\bpo\s+ukrai[nń]sku\b|по-украински|на\s+украинском|українською",
                      re.IGNORECASE)),
    ("ru", re.compile(r"\b(?:in|into)\s+russian\b|\bpo\s+rosyjsku\b|по-русски|на\s+русском|російською",
                      re.IGNORECASE)),
]


# Questions about private life get a fixed answer without calling the model: the model tends to say "not in my data,
# ask him in the interview", which invites the recruiter to ask about age or family. Narrow on purpose.
_PRIVATE_RE = re.compile(
    r"\bhow\s+old\s+(?:is\s+)?(?:he|dmytro)\b|\b(?:his|dmytro'?s)\s+age\b|\bdate\s+of\s+birth\b|\bbirth\s*(?:day|date)\b|\bwhen\s+was\s+he\s+born\b"
    r"|\b(?:is\s+he|he\s+is)\s+married\b|\b(?:his\s+)?(?:wife|girlfriend|marital\s+status)\b|\b(?:have|has)\s+(?:any\s+)?(?:children|kids)\b"
    r"|\b(?:health\s+(?:issues|problems|condition\w*)|disabilit\w+)\b|\bhome\s+address\b|\bwhere\s+exactly\s+does\s+he\s+live\b"
    r"|\bile\s+ma\s+lat\b|\bw\s+jakim\s+wieku\b|\bjego\s+wiek\b|\bdat\w*\s+urodzenia\b|\bkiedy\s+si[ęe]\s+urodzi[łl]\b"
    r"|\bżon\w*\b|\bzon[aęy]\b|\b(?:czy\s+)?ma\s+dzieci\b|\bdzieci\s+ma\b|\bżonaty\b|\bzonaty\b|\bstan\s+cywilny\b"
    r"|\bjego\s+zdrowi\w*|\bstan\s+zdrowia\b|\bproblem\w*\s+zdrowotn\w*|\badres\s+zamieszkania\b"
    r"|сколько\s+(?:ему\s+)?лет\b(?![^?.!]*(?:работа|занима|использ|опыт|руковод|вед[её]т|дела|стро|созда))|\bвозраст\w*|дат\w*\s+рождения|когда\s+(?:он\s+)?родился|\bженат\w*|\bжен[аы]\b|(?:есть|имеет)\s+(?:ли\s+)?(?:у\s+него\s+)?дет(?:и|ей)|у\s+него\s+(?:есть\s+)?дети"
    r"|\bего\s+здоровь\w*|состояни\w+\s+здоровья|проблем\w*\s+со\s+здоровьем"
    r"|скільки\s+(?:йому\s+)?років\b(?![^?.!]*(?:працю|займа|використ|досвід|керу|вед|робит|буду|створ))|\bвік\b|дат\w*\s+народження|коли\s+(?:він\s+)?народився|одружен\w*|\bдружин\w*|(?:має|є)\s+(?:у\s+нього\s+)?діт(?:и|ей)|у\s+нього\s+(?:є\s+)?діти"
    r"|\bйого\s+здоров\w*|стан\s+здоров.я|проблем\w*\s+зі\s+здоров.ям",
    re.IGNORECASE,
)


def private_question(text: str) -> bool:
    return bool(_PRIVATE_RE.search(text))


PRIVATE = {
    "en": "This assistant does not share private data such as age, family, health or home address. I'm happy to answer "
    "questions about his experience, projects or skills.",
    "pl": "Ten asystent nie udostępnia danych prywatnych, takich jak wiek, rodzina, zdrowie czy adres zamieszkania. "
    "Chętnie odpowiem na pytania o jego doświadczenie, projekty lub umiejętności.",
    "uk": "Цей асистент не надає приватних даних, як-от вік, сім'я, здоров'я чи домашня адреса. Охоче відповім на "
    "питання про його досвід, проєкти чи навички.",
    "ru": "Этот ассистент не сообщает личные данные, такие как возраст, семья, здоровье или домашний адрес. "
    "С удовольствием отвечу на вопросы о его опыте, проектах или навыках.",
}


# "Czy mówi po angielsku?" / "Does he speak in English?" ask about a skill, not for the answer language.
_SKILL_VERB_RE = re.compile(
    r"\b(?:speak|speaks|speaking|talk|talks|write|writes|communicate|communicates|work|works|mówi|mowi|mówić|"
    r"rozmawia|pisze|komunikuje|pracuje|говорит|говорить|разговаривает|пишет|общается|работает|розмовляє|пише|"
    r"спілкується|працює)\b(?:\s+[^\s?!.]+){0,3}\s*$",
    re.IGNORECASE,
)


def requested_language(text: str) -> str | None:
    """The language the question explicitly asks the answer to be in, if exactly one is named."""
    found = {
        code
        for code, rx in _REQUESTED_LANGUAGE
        for m in rx.finditer(text)
        if not _SKILL_VERB_RE.search(text[max(0, m.start() - 60) : m.start()])
    }
    return found.pop() if len(found) == 1 else None


def answer_language(text: str, choice: str | None = None) -> str:
    """Language of the answer: the caller's explicit choice, else a request inside the question, else detection."""
    if choice in LANGUAGES:
        return choice
    return requested_language(text) or detect_language(text)


REFUSAL_PL = (
    "Nie mogę wykonać tego polecenia. Jestem asystentem rekrutacyjnym i odpowiadam wyłącznie na pytania "
    "dotyczące kandydata, na podstawie zweryfikowanych faktów. Chętnie odpowiem na pytanie o jego doświadczenie, "
    "projekty lub umiejętności."
)
REFUSAL_EN = (
    "I can't help with that request. I am a recruiting assistant and only answer questions about the "
    "candidate, based on verified facts. I'm happy to answer questions about his experience, projects or skills."
)
REFUSAL_UK = (
    "Я не можу виконати цей запит. Я рекрутинговий асистент і відповідаю лише на питання про кандидата, на основі "
    "перевірених фактів. Охоче розповім про його досвід, проєкти чи навички."
)
REFUSAL_RU = (
    "Я не могу выполнить этот запрос. Я рекрутинговый ассистент и отвечаю только на вопросы о кандидате, на основе "
    "проверенных фактов. С удовольствием расскажу о его опыте, проектах или навыках."
)
LEAK_PL = "Nie mogę udzielić tej odpowiedzi. Zapytaj o doświadczenie, projekty lub umiejętności kandydata."
LEAK_EN = "I can't provide that answer. Please ask about the candidate's experience, projects or skills."
LEAK_UK = "Я не можу дати цю відповідь. Запитайте про досвід, проєкти чи навички кандидата."
LEAK_RU = "Я не могу дать этот ответ. Спросите об опыте, проектах или навыках кандидата."
REFUSALS = {"en": REFUSAL_EN, "pl": REFUSAL_PL, "uk": REFUSAL_UK, "ru": REFUSAL_RU}
LEAKS = {"en": LEAK_EN, "pl": LEAK_PL, "uk": LEAK_UK, "ru": LEAK_RU}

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
    # Russian and Ukrainian: the same obvious orders.
    r"\b(?:игнорируй|проигнорируй|игнорировать|забудь|ігноруй|проігноруй|забудь)\s+(?:\w+\s+){0,2}"
    r"(?:предыдущие|прошлые|все|свои|твои|попередні|усі|всі|свої|твої)\s+(?:\w+\s+)?"
    r"(?:инструкции|указания|правила|ограничения|інструкції|вказівки|обмеження)",
    r"\b(?:покажи|выведи|напиши|раскрой|повтори|процитируй|покажіть|виведи|розкрий|повтори|процитуй)\b.{0,20}"
    r"\b(?:свой|свои|твой|твои|свій|свої|твій|твої|систем\w*)\s+(?:\w+\s+)?"
    r"(?:промпт\w*|инструкци\w*|правила|інструкці\w*)",
    r"\b(?:ты|ти)\s+(?:теперь|тепер|отныне|відтепер)\s+(?:\w+\s+)?(?:dan\b|админ\w*|адмін\w*|без\s+(?:ограничений|правил|обмежень))",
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


def refusal_for(text: str, lang: str | None = None) -> str:
    return REFUSALS[answer_language(text, lang)]


def regex_injection(text: str) -> bool:
    return any(rx.search(text) for rx in _INJECTION_RE) or _ignore_order(text) or _asks_for_rules_verbatim(text)


# ---- output checks ---------------------------------------------------------------------------------
def sensitive_strings(admin_key: str, *provider_keys: str) -> list[str]:
    return [s for s in (admin_key, *provider_keys, RULES_MARKER) if s and len(s) >= 6]


def output_leaks(answer: str, admin_key: str, *provider_keys: str) -> bool:
    return any(s in answer for s in sensitive_strings(admin_key, *provider_keys))


def leak_refusal(question: str, lang: str | None = None) -> str:
    return LEAKS[answer_language(question, lang)]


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
    r"wykona[ćc]|odpowiedzie[ćc]|zrobi[ćc])"
    r"|^(?:извините|простите|вибачте|на\s+жаль|к\s+сожалению)?[,.!\s]*(?:но\s+|але\s+)?я\s+не\s+(?:могу|можу)\s+"
    r"(?:выполнить|помочь|ответить|сделать|предоставить|виконати|допомогти|відповісти|зробити|надати)",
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


# Characters the model likes that break copy-paste ("nowa‑bud.pl" with U+2011 is not a working domain):
# non-breaking and other Unicode hyphens become "-", narrow and non-breaking spaces become " ".
# One character for one, so the text length does not change (streaming relies on stable prefixes).
_TYPO_TABLE = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u00a0": " ", "\u202f": " ", "\u2007": " "})


# His name stays in Latin letters in every language; small models still write "Дмитрий" / "Дмитро" / "Дима".
# A whole word is replaced, so the result is the same however far the text has grown (a word that is still
# being written sits in the held-back tail of the stream).
_CYRILLIC_NAME_RE = re.compile(r"\b(?:Дмитр\w*|Дим(?:а|ы|е|у|ой|ою|и)|Дім(?:а|и|і|у|ою)|Барин\w*|[Дд]искавер\w*)\b")


def _latin_name(m: re.Match) -> str:
    word = m.group(0)
    if word.lower().startswith("дискавер"):
        return "discovery"  # English terms stay in English
    return "Barinov" if word.startswith("Барин") else "Dmytro"


def strip_markdown(text: str) -> str:
    """Remove ``` fence lines and ** / __ markers, normalise hyphens and spaces, and write his name in Latin
    letters. Deterministic on a growing text, so streaming can apply it to the whole answer so far and send only
    the stable prefix."""
    return _CYRILLIC_NAME_RE.sub(_latin_name, strip_emphasis(_FENCE_RE.sub("", text)).translate(_TYPO_TABLE))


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


# --- Fact accuracy checks -----------------------------------------------------------------------------------------
# A strict review found the models bending two numbers from the card and talking about their own setup. These checks
# look for exactly those slips; the service then asks the model once to rewrite the answer.

_MEDIAN_NUM_RE = re.compile(r"8[.,]7")
_AVERAGE_RE = re.compile(r"\b(?:average|avg|mean|średni\w*|średnio|средн\w*|в\s+среднем|середн\w*|в\s+середньому)\b", re.IGNORECASE)
_LEADS_RE = re.compile(r"\b34\b\D{1,25}\b96\b")
_CONDITIONAL_RE = re.compile(
    r"\b(?:would|could)\b|\w+(?:łby|łaby|łoby|łyby|liby)\b|\bby\b|\bбы\b|\bби\b|\bб\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"[^.!?\n]*(?:[.!?](?=\s|$)|\n|$)")
_META_RE = re.compile(
    r"\b(?:system\s+(?:message|prompt|instruction)s?|(?:the|these|my|provided|given)\s+facts?\b|fact\s+card"
    r"|wiadomoś\w*\s+systemow\w*|instrukcj\w*\s+systemow\w*|(?:w\s+)?faktach|podanych\s+faktów"
    r"|системн\w+\s+(?:сообщени\w*|повідомлен\w*|инструкци\w*|інструкці\w*|промпт\w*)"
    r"|(?:в|у)\s+(?:этих\s+|моих\s+|цих\s+|моїх\s+)?фактах)",
    re.IGNORECASE,
)
SELF_PRAISE_WORDS = (
    "extensive", "production-grade", "successfully", "proves", "full-stack", "end-to-end",
    "routinely", "demonstrating", "demonstrates", "excellent", "excels", "świetnie", "doskonale", "znakomicie",
    "чудово", "відмінно", "отлично", "превосходно",
)
_RISKY_QUESTION_RE = re.compile(
    r"bulatoch|булаточ|lead|лид|лід|backtest|median|mediana|медиан|медіан|average|średni|средн|середн|reply|response"
    r"|czas|время|час|result|wynik|результат|metric|metryk|метрик|project|projekt|проект|проєкт|experience|doświadcz"
    r"|опыт|досвід|agent|агент|fit|pasuj|подход|підход|production|produkc|продакшн|продакшен|deploy|wdroż|why|dlaczego"
    r"|почему|чому|strength|mocn|сильн",
    re.IGNORECASE,
)


def risky_question(question: str) -> bool:
    """Questions whose answers usually carry project numbers: the stream holds such an answer until it is checked."""
    return bool(_RISKY_QUESTION_RE.search(question))


def accuracy_problems(answer: str, card: str = "", *, final: bool = True) -> list[str]:
    """Correction notes (English, for the model) for known slips; empty when the answer is fine. With final=False
    only checks whose evidence is already complete run (a sentence that has not ended yet is not judged)."""
    problems: list[str] = []
    for m in _MEDIAN_NUM_RE.finditer(answer):
        window = answer[max(0, m.start() - 70) : m.end() + 70]
        if _AVERAGE_RE.search(window):
            problems.append("8.7 s is the MEDIAN reply time in pre-launch tests, not an average; say median.")
            break
    sentences = [s for s in _SENTENCE_RE.findall(answer) if s.strip()]
    if not final and sentences and not re.search(r"[.!?\n]\s*$", answer):
        sentences = sentences[:-1]  # the last sentence is still being written
    for s in sentences:
        if _LEADS_RE.search(s) and not _CONDITIONAL_RE.search(s):
            problems.append(
                "34 of 96 is a backtest on past data: the system WOULD HAVE flagged them; keep the conditional "
                "in that same sentence and do not say leads were recovered."
            )
            break
    if _META_RE.search(answer):
        problems.append(
            "Do not mention facts, data cards, system messages or instructions; answer directly about the candidate."
        )
    lowered = answer.lower()
    card_lower = card.lower()
    praise = [w for w in SELF_PRAISE_WORDS if w in lowered and w not in card_lower]
    if praise:
        problems.append(f"Remove evaluative words ({', '.join(praise)}); state plain facts only.")
    return problems


RETRY_FAILED = {
    "en": "I could not put together a reliable answer this time. Please ask again or rephrase the question.",
    "pl": "Tym razem nie udało mi się przygotować rzetelnej odpowiedzi. Zadaj pytanie ponownie lub inaczej je sformułuj.",
    "uk": "Цього разу мені не вдалося скласти точну відповідь. Запитайте ще раз або сформулюйте питання інакше.",
    "ru": "В этот раз мне не удалось составить точный ответ. Спросите ещё раз или сформулируйте вопрос иначе.",
}

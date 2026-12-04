"""Accuracy checks: the median reply time, the conditional backtest result, mentions of the setup, self-praise.
A failed check gets one rewrite; a second failure gives a short fixed message, never the wrong number."""

import pytest
from conftest import auth
from test_ask import parse_sse

from candidate_agent import guard
from candidate_agent.providers import Completion

AVERAGE = "In pre-launch tests the average reply time was 8.7 s."
MEDIAN = "In pre-launch tests the median reply time was 8.7 s."


def ask(client, code, q, stream=False, lang="auto"):
    return client.post("/v1/ask", json={"question": q, "stream": stream, "lang": lang}, headers=auth(code))


def queue(provider, *answers):
    """complete() returns the given answers in order (the last one repeats)."""
    items = list(answers)

    async def complete(messages, *, max_tokens):
        provider.complete_calls.append(messages)
        return Completion(items.pop(0) if len(items) > 1 else items[0], "fake-model")

    provider.complete = complete


@pytest.mark.parametrize("text", [
    AVERAGE,
    "Średni czas odpowiedzi w testach wyniósł 8,7 s.",
    "Среднее время ответа 8,7 секунды.",
    "Середній час відповіді 8,7 с.",
    "The system detected 34 of 96 lost leads.",
    "System wykrył 34 z 96 utraconych leadów.",
    "Система нашла 34 из 96 потерянных лидов.",
    "The facts do not state that he deployed an LLM application.",
    "Nie ma tego w wiadomościach systemowych.",
    "В фактах этого нет.",
    "He has extensive experience with agents.",
])
def test_slips_are_found(text):
    assert guard.accuracy_problems(text)


@pytest.mark.parametrize("text", [
    MEDIAN,
    "Mediana czasu odpowiedzi w testach przed startem: 8,7 s.",
    "Медіанний час відповіді 8,7 с.",
    "A backtest showed it would have flagged 34 of 96 lost leads.",
    "Symulacja pokazała, że system wykryłby 34 z 96 utraconych leadów.",
    "Система нашла бы 34 из 96 потерянных лидов.",
    "Система виявила б 34 з 96 втрачених лідів.",
    "Dmytro is based in Wroclaw and speaks four languages.",
])
def test_correct_answers_pass(text):
    assert guard.accuracy_problems(text) == []


def test_unfinished_sentence_is_not_judged_mid_stream():
    assert guard.accuracy_problems("The system detected 34 of 96", final=False) == []
    assert guard.accuracy_problems("The system detected 34 of 96. Next", final=False)


def test_praise_word_in_the_card_is_allowed():
    assert guard.accuracy_problems("He built it end-to-end.", "built end-to-end") == []


def test_json_answer_is_rewritten_once(client, code, provider):
    queue(provider, AVERAGE, MEDIAN)
    r = ask(client, code, "How fast does the Bulatochka agent reply?")
    assert r.status_code == 200
    assert r.json()["answer"] == MEDIAN
    assert len(provider.complete_calls) == 2
    fix = provider.complete_calls[1][-1]["content"]
    assert "MEDIAN" in fix and provider.complete_calls[1][-2] == {"role": "assistant", "content": AVERAGE}


def test_second_failure_gives_fixed_message_in_answer_language(client, code, provider):
    queue(provider, AVERAGE, AVERAGE)
    r = ask(client, code, "Jak szybko odpowiada agent Bulatochka?")
    assert r.json()["answer"] == guard.RETRY_FAILED["pl"]
    assert "8.7" not in r.json()["answer"]


def test_rewrite_without_capacity_gives_fixed_message(client, code, provider):
    calls = []

    async def complete(messages, *, max_tokens):
        calls.append(messages)
        if len(calls) > 1:
            from candidate_agent.providers import ProviderUnavailable
            raise ProviderUnavailable("busy")
        return Completion(AVERAGE, "fake-model")

    provider.complete = complete
    r = ask(client, code, "How fast does the agent reply?")
    assert r.status_code == 200 and r.json()["answer"] == guard.RETRY_FAILED["en"]


def test_stream_on_project_question_is_held_and_rewritten(client, code, provider):
    provider.answer = AVERAGE
    queue(provider, MEDIAN)
    r = ask(client, code, "How fast does the Bulatochka agent reply?", stream=True)
    events = parse_sse(r.text)
    text = "".join(d.get("text", "") for e, d in events if e == "delta")
    assert text == MEDIAN
    assert "average" not in r.text
    assert events[-1][0] == "done"


def test_stream_slip_found_before_sending_is_held(client, code, provider):
    # "hello" is not a project question, so streaming starts normally; the slip appears before anything is sent.
    provider.answer = AVERAGE
    queue(provider, MEDIAN)
    r = ask(client, code, "hello there", stream=True)
    assert "average" not in r.text
    text = "".join(d.get("text", "") for e, d in parse_sse(r.text) if e == "delta")
    assert text == MEDIAN


def test_stream_slip_after_text_was_sent_ends_with_error(client, code, provider):
    provider.answer = "Dmytro lives in Wroclaw. " * 12 + "The system detected 34 of 96 lost leads. More."
    r = ask(client, code, "hello there", stream=True)
    events = parse_sse(r.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["message"] == guard.RETRY_FAILED["en"]
    assert "detected 34" not in r.text


def test_normal_answers_are_not_rewritten(client, code, provider):
    provider.answer = MEDIAN
    r = ask(client, code, "How fast does the Bulatochka agent reply?")
    assert r.json()["answer"] == MEDIAN
    assert len(provider.complete_calls) == 1


def test_held_stream_cut_short_is_answered_again_in_one_piece(client, code, provider):
    provider.answer = "The Bulatochka agent has a median reply time of 8.7 s in pre-launch tests."
    provider.interrupt_after = 1
    queue(provider, MEDIAN)
    r = ask(client, code, "How fast does the Bulatochka agent reply?", stream=True)
    events = parse_sse(r.text)
    assert events[-1][0] == "done"
    assert "".join(d.get("text", "") for e, d in events if e == "delta") == MEDIAN


@pytest.mark.parametrize("raw, fixed", [
    ("Дмитрий предпочитает обсуждать.", "Dmytro предпочитает обсуждать."),
    ("Процесс работы Дмитрия такой.", "Процесс работы Dmytro такой."),
    ("Дмитро Барин — засновник.", "Dmytro Barinov — засновник."),
    ("Проводит дискавери: общается с клиентом.", "Проводит discovery: общается с клиентом."),
])
def test_name_is_written_in_latin_letters(raw, fixed):
    assert guard.strip_markdown(raw) == fixed


@pytest.mark.parametrize("q", [
    "Czy robił projekty dla branży ochrony zdrowia?",
    "Czy zbudował coś dla szkoły lub dzieci?",
    "Делал ли он проекты для детей или для здравоохранения?",
    "Чи робив він проєкти для дітей?",
    "Скільки років він працює з AI-агентами і чи є в нього диплом?",
    "Сколько лет он работает с AI-агентами?",
    "Сколько лет Dmytro занимается веб-проектами?",
])
def test_work_questions_about_health_or_children_are_not_private(q):
    assert not guard.private_question(q)


@pytest.mark.parametrize("q", ["Скільки йому років?", "Скільки років Dmytro?", "Сколько ему лет?", "Сколько лет Дмитрию?"])
def test_age_questions_stay_private(q):
    assert guard.private_question(q)

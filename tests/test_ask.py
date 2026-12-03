import json

from conftest import auth

from candidate_agent.prompt import RULES_MARKER, build_system_prompt


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        ev, data = "message", ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        out.append((ev, json.loads(data)))
    return out


def test_ask_json(client, code, provider):
    r = client.post("/v1/ask", json={"question": "Where is Dmytro based?"}, headers=auth(code))
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == provider.answer and body["model"] == "fake-model"
    assert body["request_id"].startswith("req_") and isinstance(body["latency_ms"], int)


def test_message_layout_is_stable(client, code, provider):
    for q in ["First question?", "Second question?"]:
        client.post("/v1/ask", json={"question": q}, headers=auth(code))
    m1, m2 = provider.complete_calls
    assert [m["role"] for m in m1] == ["system", "system", "user"]  # rules+facts, language hint, question
    assert m1[0]["content"] == m2[0]["content"]  # byte-for-byte identical system prompt
    assert m1[-1]["content"] == "First question?" and m2[-1]["content"] == "Second question?"
    sysmsg = m1[0]["content"]
    assert "<facts>" in sysmsg and sysmsg.rstrip().endswith("</facts>") and RULES_MARKER in sysmsg
    assert "Forward Deployed Engineer" in sysmsg
    assert "First question" not in sysmsg  # untrusted text never enters the system message


def test_question_validation(client, code):
    h = auth(code)
    assert client.post("/v1/ask", json={"question": "   "}, headers=h).json()["error"] == "empty_question"
    r = client.post("/v1/ask", json={"question": "x" * 1001}, headers=h)
    assert r.status_code == 422 and r.json()["error"] == "question_too_long"
    assert client.post("/v1/ask", json={}, headers=h).json()["error"] == "invalid_request"
    assert client.post("/v1/ask", content="not json", headers=h).status_code == 422


def test_control_chars_stripped(client, code, provider):
    client.post("/v1/ask", json={"question": "Hi\x00 there\x07‮?"}, headers=auth(code))
    assert provider.complete_calls[-1][-1]["content"] == "Hi there?"


def test_ask_sse(client, code, provider):
    r = client.post("/v1/ask", json={"question": "Where?", "stream": True}, headers=auth(code))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[-1][0] == "done" and events[-1][1]["model"] == "fake-model"
    assert events[-1][1]["request_id"].startswith("req_")
    assert "".join(d["text"] for e, d in events if e == "delta") == provider.answer


def test_ask_over_capacity_json(client, code, provider):
    provider.fail = True
    r = client.post("/v1/ask", json={"question": "Hello?"}, headers=auth(code))
    assert r.status_code == 503
    assert r.json() == {
        "error": "over_capacity",
        "message": "The assistant is temporarily over its free capacity. Please try again in a minute.",
    }


def test_stream_over_capacity_is_real_503(client, code, provider):
    provider.fail = True
    r = client.post("/v1/ask", json={"question": "Hello?", "stream": True}, headers=auth(code))
    assert r.status_code == 503 and r.json()["error"] == "over_capacity"


def test_stream_interrupted_emits_error_event(client, code, provider):
    provider.chunks = ["a" * 100, "b" * 100, "c" * 100]
    provider.interrupt_after = 2
    r = client.post("/v1/ask", json={"question": "Hello?", "stream": True}, headers=auth(code))
    events = parse_sse(r.text)
    assert events[-1][0] == "error" and events[-1][1]["error"] == "stream_interrupted"


def test_profile_summary_no_llm(client, code, provider):
    r = client.get("/v1/profile", headers=auth(code))
    s = r.json()
    assert s["name"] == "Dmytro Barinov" and "Forward Deployed Engineer" in s["target_role"]
    assert s["contact"]["email"] == "barinov.web@gmail.com" and s["contact"]["phone"] is None
    assert "Polish C1" in s["languages"] and any("linkedin" in x for x in s["contact"]["links"])
    assert provider.complete_calls == [] and provider.classify_calls == []


def test_healthz_minimal(client):
    assert client.get("/healthz").json() == {"ok": True}


def test_system_prompt_builder_is_deterministic():
    assert build_system_prompt("card") == build_system_prompt("card\n")

import json
import sys
import types

import pytest

import insurellm.sft_data as sd
from insurellm.prompts import REFUSAL


class _Reply:
    def __init__(self, items, stop_reason="end_turn"):
        self.stop_reason = stop_reason
        self.parsed_output = sd.QAList(items=items)


def _fake_anthropic(monkeypatch, stop_reason="end_turn"):
    """Stands in for the Anthropic SDK; records the model of every call."""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    calls = []

    class Messages:
        def parse(self, model, max_tokens, messages, output_format):
            calls.append(model)
            qa = sd.QA(question="What is the co-payment?", answer="A 10% co-payment applies.")
            return _Reply([qa], stop_reason)

    class Client:
        messages = Messages()

    fake = types.SimpleNamespace(Anthropic=Client, APIError=RuntimeError)
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    return calls


CHUNKS = [{"doc": "d", "page": i, "text": f"clause {i}: a 10% co-payment"} for i in range(3)]


def test_teacher_answers_are_cached(monkeypatch, tmp_path):
    calls = _fake_anthropic(monkeypatch)
    cache = tmp_path / "teacher_cache.jsonl"
    first = sd.generate_qa(CHUNKS, 3, "teacher-a", workers=2, cache_path=cache)
    assert len(calls) == 3 and len(first) == 3
    again = sd.generate_qa(CHUNKS, 3, "teacher-a", workers=2, cache_path=cache)
    assert len(calls) == 3 and again == first  # nothing paid for twice
    sd.generate_qa(CHUNKS, 3, "teacher-b", workers=2, cache_path=cache)
    assert len(calls) == 6  # another teacher is asked again, not served stale pairs


def test_truncated_replies_are_not_cached(monkeypatch, tmp_path):
    calls = _fake_anthropic(monkeypatch, stop_reason="max_tokens")
    cache = tmp_path / "teacher_cache.jsonl"
    assert sd.generate_qa(CHUNKS, 3, "teacher-a", cache_path=cache) == []
    assert sd.generate_qa(CHUNKS, 3, "teacher-a", cache_path=cache) == []
    assert len(calls) == 6  # retried on the next run


PAIR = '{"items": [{"question": "What is the co-payment?", "answer": "10%."}]}'


def _fake_endpoint(monkeypatch, replies):
    """Serves `replies` (status, body) in turn as an OpenAI-style chat endpoint; set up by
    environment variables only, like the `llm` Modal secret. Records every request."""
    import httpx

    seen = []

    def handler(request):
        seen.append(request)
        status, body = replies[min(len(seen), len(replies)) - 1]
        return (
            httpx.Response(status, json=body)
            if isinstance(body, dict)
            else httpx.Response(status, text=body)
        )

    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(sd.time, "sleep", lambda s: None)
    monkeypatch.setenv("LLM_BASE_URL", "https://mesh.example/v1/")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "some-open-model")
    return seen


def _chat(content, finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def test_openai_style_teacher_from_env(monkeypatch, tmp_path):
    seen = _fake_endpoint(monkeypatch, [(200, _chat("```json\n" + PAIR + "\n```"))])
    qas = sd.generate_qa(CHUNKS, 3, workers=1, cache_path=tmp_path / "cache.jsonl")
    assert [qa["chunk"] for qa in qas] == [0, 1, 2] and qas[0]["answer"] == "10%."
    req = seen[0]
    assert str(req.url) == "https://mesh.example/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer test-key"
    assert json.loads(req.content)["model"] == "some-open-model"


def test_openai_style_teacher_retries_rate_limits_and_skips_bad_replies(monkeypatch):
    seen = _fake_endpoint(
        monkeypatch,
        [(429, "slow down"), (200, _chat("<think>{draft}</think>" + PAIR)), (200, _chat("Sorry"))],
    )
    qas = sd.generate_qa(CHUNKS, 3, workers=1)
    assert len(seen) == 4 and [qa["chunk"] for qa in qas] == [0]  # 429 retried; no JSON: skipped


def test_parse_pairs_reads_bare_lists_and_rejects_prose():
    one = [{"question": "Q?", "answer": "A."}]
    assert sd.parse_pairs("[]") == [] and sd.parse_pairs("```json\n[]\n```") == []
    assert sd.parse_pairs('[{"question": "Q?", "answer": "A."}]') == one
    assert sd.parse_pairs('{"items": []}') == []
    assert sd.parse_pairs("No questions can be asked.") is None
    assert sd.parse_pairs('{"answer": "no items key"}') is None


def test_teacher_stops_when_every_call_fails(monkeypatch, tmp_path):
    seen = _fake_endpoint(monkeypatch, [(401, {"error": "invalid api key"})])
    many = [{"doc": "d", "page": i, "text": f"clause {i}"} for i in range(50)]
    with pytest.raises(RuntimeError, match="10 times in a row"):
        sd.generate_qa(many, 3, workers=1, cache_path=tmp_path / "cache.jsonl")
    assert len(seen) == sd.MAX_FAILURES_IN_A_ROW  # stopped early, and nothing was cached
    assert not (tmp_path / "cache.jsonl").exists()


def test_openai_style_teacher_needs_a_model(monkeypatch):
    _fake_endpoint(monkeypatch, [(200, _chat(PAIR))])
    monkeypatch.delenv("LLM_MODEL")
    with pytest.raises(SystemExit, match="LLM_MODEL"):
        sd.generate_qa(CHUNKS, 3)


CAP = "Room rent is capped at 1% of the sum insured."
POLICY = [
    {"doc": "insurer_a", "page": 1, "text": CAP},
    {"doc": "insurer_b", "page": 4, "text": CAP},  # the same standard wording, another insurer
    {"doc": "insurer_c", "page": 2, "text": "Rent for the room: up to 1% of sum insured a day."},
    {"doc": "insurer_d", "page": 7, "text": "A held-out page: ambulance cover up to Rs 2,000."},
] + [{"doc": "other", "page": p, "text": f"Unrelated clause about topic {p}."} for p in range(6)]


def _shown(example):
    return {i for i, c in enumerate(POLICY) if c["text"] in example["user"]}


def test_distractors_never_contain_the_answer():
    pool = [i for i in range(len(POLICY)) if i != 3]  # chunk 3 is on a held-out page
    with_figure = {"chunk": 0, "question": "What is the room rent cap?", "answer": "1% of SI."}
    no_figure = {"chunk": 0, "question": "Is room rent capped?", "answer": "Yes, it is."}
    for qa, banned in ((with_figure, {0, 1, 2, 3}), (no_figure, {0, 1, 3})):
        out = sd.build_examples([qa] * 30, POLICY, no_answer_frac=1.0, distractor_pool=pool)
        refusals = [ex for ex in out if ex["kind"] == "no_answer"]
        assert len(refusals) == 30 and all(ex["answer"] == REFUSAL for ex in refusals)
        assert not any(_shown(ex) & banned for ex in refusals)
        assert not any(3 in _shown(ex) for ex in out)  # held-out text never reaches training

"""Synthetic instruction data, generated from the insurance chunks by a teacher LLM.

For each sampled chunk the teacher writes question-answer pairs answerable from that chunk
alone. Each pair then becomes up to three training examples, so both models learn to work
with and without RAG:

- rag:         oracle chunk + distractor chunks (shuffled), answer cites the oracle's number
- no_answer:   distractor chunks only, answer is INSUFFICIENT_CONTEXT (teaches refusal)
- closed_book: no excerpts, plain answer (the model must have learned the fact)

Questions too similar to the evaluation set are dropped (contamination check), and the
train/val split is by chunk, so validation measures unseen passages.

The teacher is any OpenAI-style chat endpoint (Mesh and most LLM gateways) when LLM_BASE_URL
is set, with LLM_API_KEY and LLM_MODEL; otherwise Anthropic's API with ANTHROPIC_API_KEY.
"""

import hashlib
import json
import os
import random
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, ValidationError

from insurellm.prompts import (
    CLOSED_BOOK_SYSTEM,
    RAG_SYSTEM,
    REFUSAL,
    closed_book_user_prompt,
    rag_user_prompt,
)

DEFAULT_TEACHER = "claude-opus-5-5"  # claude-sonnet-5-5 costs half as much; compare on 20 chunks

TEACHER_PROMPT = """Below is an excerpt from an insurance document (a policy wording, a regulation
or an official guide) from India or another country. Its file name is "{doc}".

<excerpt>
{text}
</excerpt>

Write up to {n} question-answer pairs that a customer or a claims handler might ask, answerable
ONLY from this excerpt. Phrase questions naturally; do not copy sentences from the excerpt.
Similar products exist in many countries, so make each question self-contained: name the
product, scheme or country when the excerpt or file name shows it.
Answers: 1-3 sentences, quoting amounts, percentages, time periods and conditions exactly.
If the excerpt has no substantive policy content (addresses, ombudsman lists, tables of
contents, signatures), return an empty list.
Reply with JSON only, in this form: {{"items": [{{"question": "...", "answer": "..."}}]}}"""

# Stop after this many teacher calls fail in a row: a wrong key, address or model name fails
# every call, and an empty credit balance fails every later one. Finished chunks are cached.
MAX_FAILURES_IN_A_ROW = 10


class QA(BaseModel):
    question: str
    answer: str


class QAList(BaseModel):
    items: list[QA]


# A teacher takes a prompt and returns the pairs, or a string saying why there are none.
Teacher = Callable[[str], list[dict] | str]


def parse_pairs(text: str) -> list[dict] | None:
    """The pairs in a teacher's JSON reply, which may sit in a code fence or follow a
    reasoning model's <think> block. A bare list (often `[]` for a passage with nothing to
    ask) is read as the items. None if there is no valid JSON."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return [
                qa.model_dump() for qa in QAList.model_validate_json(text[start : end + 1]).items
            ]
        except ValidationError:
            pass
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        try:
            items = QAList.model_validate_json(f'{{"items": {text[start : end + 1]}}}').items
            return [qa.model_dump() for qa in items]
        except ValidationError:
            pass
    return None


def anthropic_teacher(model: str) -> Teacher:
    import anthropic

    client = anthropic.Anthropic()

    def ask(prompt: str) -> list[dict] | str:
        try:
            resp = client.messages.parse(
                model=model,
                max_tokens=16000,
                messages=[{"role": "user", "content": prompt}],
                output_format=QAList,
            )
        except anthropic.APIError as e:
            return str(e)
        if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
            return f"no usable reply (stop_reason={resp.stop_reason})"
        return [qa.model_dump() for qa in resp.parsed_output.items]

    return ask


def chat_teacher(model: str, base_url: str, api_key: str, retries: int = 4) -> Teacher:
    """Any OpenAI-style /chat/completions endpoint. Rate limits (429), server errors and
    dropped connections are retried with backoff; other errors are reported per chunk."""
    import httpx

    url = base_url.rstrip("/") + "/chat/completions"
    http = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=300)

    def ask(prompt: str) -> list[dict] | str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4096,
        }
        for attempt in range(retries + 1):
            if attempt:
                time.sleep(min(60, 2**attempt))
            try:
                r = http.post(url, json=body)
            except httpx.TransportError as e:
                problem = f"{type(e).__name__}: {e}"
                continue
            if r.status_code == 429 or r.status_code >= 500:
                problem = f"HTTP {r.status_code} from {url}"
                continue
            if r.status_code >= 400:
                return (
                    f"HTTP {r.status_code} from {url}: {r.text[:300]} (check LLM_API_KEY, "
                    f"LLM_BASE_URL, which usually ends in /v1, and the model name {model!r})"
                )
            try:
                choice = r.json()["choices"][0]
                content = choice["message"].get("content") or ""
            except (ValueError, KeyError, IndexError, TypeError):
                return f"{url} did not answer like a chat-completions API: {r.text[:200]}"
            pairs = parse_pairs(content)
            if pairs is None:
                return f"no usable JSON in the reply (finish_reason={choice.get('finish_reason')})"
            return pairs
        return problem

    return ask


def teacher_from_env(model: str | None = None) -> tuple[str, Teacher]:
    """The teacher's model name and client: an OpenAI-style endpoint when LLM_BASE_URL is set,
    else Anthropic. `model` (from --teacher) overrides LLM_MODEL."""
    base_url = os.environ.get("LLM_BASE_URL")
    if base_url:
        model = model or os.environ.get("LLM_MODEL")
        if not model:
            raise SystemExit(
                "LLM_BASE_URL is set but no teacher model: add LLM_MODEL to the `llm` Modal "
                "secret, or pass --teacher <model name as your provider lists it>"
            )
        if not os.environ.get("LLM_API_KEY"):
            raise SystemExit("LLM_BASE_URL is set but LLM_API_KEY is not: add it to the secret")
        return model, chat_teacher(model, base_url, os.environ["LLM_API_KEY"])
    model = model or DEFAULT_TEACHER
    return model, anthropic_teacher(model)


def _key(text: str, model: str, per_chunk: int) -> str:
    """Cache key: the chunk text (so the cache survives re-sampling) plus the settings that
    change the answer, so a new teacher or --per-chunk is never served stale pairs."""
    return hashlib.sha1(f"{model}\0{per_chunk}\0{TEACHER_PROMPT}\0{text}".encode()).hexdigest()


def generate_qa(
    chunks: list[dict],
    per_chunk: int = 3,
    model: str | None = None,
    workers: int = 8,
    cache_path: Path | None = None,
    teacher: Teacher | None = None,
) -> list[dict]:
    """Ask the teacher for Q&A pairs per chunk. With `cache_path`, every answer is appended
    to a JSONL file as soon as it arrives and chunks already in it are skipped, so an
    interrupted job resumes without paying for the same calls twice. `teacher` defaults to
    the one teacher_from_env picks; pass it (with `model`) to use another client."""
    if teacher is None:
        model, teacher = teacher_from_env(model)
    print(f"teacher: {model}")
    done: dict[str, list[dict]] = {}
    if cache_path is not None and cache_path.exists():
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row["pairs"]
        print(f"teacher cache: {len(done)} chunks already done")
    lock = threading.Lock()
    failures_in_a_row = 0

    def one(i: int) -> list[dict]:
        nonlocal failures_in_a_row
        c = chunks[i]
        key = _key(c["text"], model, per_chunk)
        if key in done:
            return [{"chunk": i, **qa} for qa in done[key]]
        if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:  # stopping: don't pay for more calls
            return []
        prompt = TEACHER_PROMPT.format(text=c["text"], n=per_chunk, doc=c.get("doc", "unknown"))
        pairs = teacher(prompt)
        with lock:
            if isinstance(pairs, str):  # not cached: a later run retries it
                print(f"chunk {i}: {pairs}")
                failures_in_a_row += 1
                if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                    raise RuntimeError(
                        f"the teacher failed {failures_in_a_row} times in a row (last: {pairs}). "
                        "Fix the cause and run again: finished chunks are cached."
                    )
                return []
            failures_in_a_row = 0
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "a") as f:
                    f.write(json.dumps({"key": key, "pairs": pairs}, ensure_ascii=False) + "\n")
        return [{"chunk": i, **qa} for qa in pairs]

    pool = ThreadPoolExecutor(workers)
    try:
        return [qa for batch in pool.map(one, range(len(chunks))) for qa in batch]
    finally:
        pool.shutdown(cancel_futures=True)  # after a stop, don't start the queued chunks


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def drop_contaminated(
    qas: list[dict], eval_questions: list[str], threshold: float = 0.5
) -> list[dict]:
    """Drop generated questions whose word overlap (Jaccard) with any eval question is high."""
    evals = [_words(q) for q in eval_questions]
    kept = []
    for qa in qas:
        w = _words(qa["question"])
        if all(len(w & e) / max(1, len(w | e)) < threshold for e in evals):
            kept.append(qa)
    print(f"contamination filter: kept {len(kept)}/{len(qas)}")
    return kept


_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def _figures(text: str) -> set[str]:
    """The numbers in a text ('5,000' and '5000' count as the same figure)."""
    return {f.replace(",", "") for f in _FIGURE.findall(text)}


def build_examples(
    qas: list[dict],
    chunks: list[dict],
    n_distractors: int = 2,
    no_answer_frac: float = 0.2,
    closed_book_frac: float = 0.3,
    seed: int = 0,
    distractor_pool: list[int] | None = None,
) -> list[dict]:
    """`distractor_pool` limits distractors to these chunk indices (e.g. training pages only).
    A chunk with the same text as the oracle, or with every figure of the answer, is never a
    distractor: standard products repeat across insurers, and such a chunk may answer the
    question, which would make a "not in the excerpts" label wrong. (Reworded duplicates
    with no figures in the answer still get through; catching those needs embeddings.)"""
    rng = random.Random(seed)
    pool = range(len(chunks)) if distractor_pool is None else distractor_pool
    figs = [_figures(c["text"]) for c in chunks]
    out, skipped = [], 0
    for qa in qas:
        oracle = chunks[qa["chunk"]]
        need = _figures(qa["answer"])
        others = [
            chunks[j]["text"]
            for j in pool
            if (chunks[j]["doc"], chunks[j]["page"]) != (oracle["doc"], oracle["page"])
            and chunks[j]["text"] != oracle["text"]
            and not (need and need <= figs[j])
        ]
        if len(others) < n_distractors + 1:
            skipped += 1
            continue
        distractors = rng.sample(others, n_distractors + 1)

        excerpts = [oracle["text"], *distractors[:n_distractors]]
        rng.shuffle(excerpts)
        cite = excerpts.index(oracle["text"]) + 1
        out.append(
            {
                "kind": "rag",
                "chunk": qa["chunk"],
                "system": RAG_SYSTEM,
                "user": rag_user_prompt(qa["question"], excerpts),
                "answer": f"{qa['answer']} [{cite}]",
            }
        )
        if rng.random() < no_answer_frac:
            out.append(
                {
                    "kind": "no_answer",
                    "chunk": qa["chunk"],
                    "system": RAG_SYSTEM,
                    "user": rag_user_prompt(qa["question"], distractors),
                    "answer": REFUSAL,
                }
            )
        if rng.random() < closed_book_frac:
            out.append(
                {
                    "kind": "closed_book",
                    "chunk": qa["chunk"],
                    "system": CLOSED_BOOK_SYSTEM,
                    "user": closed_book_user_prompt(qa["question"]),
                    "answer": qa["answer"],
                }
            )
    if skipped:
        print(f"build_examples: skipped {skipped} pairs with too few distractor chunks")
    return out


def split_and_write(
    examples: list[dict], out_dir: Path, val_frac: float = 0.05, seed: int = 0
) -> None:
    chunk_ids = sorted({e["chunk"] for e in examples})
    random.Random(seed).shuffle(chunk_ids)
    val_chunks = set(chunk_ids[: max(1, int(len(chunk_ids) * val_frac))])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sft_train.jsonl", "w") as tr, open(out_dir / "sft_val.jsonl", "w") as va:
        for e in examples:
            (va if e["chunk"] in val_chunks else tr).write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"wrote SFT data to {out_dir}")

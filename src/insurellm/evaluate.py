"""Evaluation.

1. Perplexity on held-out insurance pages (did domain training work?) and on held-out
   general text (did the model forget English?). Perplexity is per token, so it only compares
   models that share a tokenizer; bits per byte compares any two models.
2. QA on data/eval.jsonl, with and without RAG: keyword recall (share of the expected facts,
   e.g. "2%", "5,000", that appear in the answer as whole tokens) and refusals. An item with
   "answerable": false scores 1 only when the model refuses. Crude but free and
   deterministic; add an LLM grader once the numbers are worth arguing about.
"""

import json
import math
import re

import torch

from insurellm.config import DATA_DIR
from insurellm.prompts import REFUSAL
from insurellm.rag import Retriever, answer

LAKH, CRORE = 100_000, 10_000_000


def load_eval() -> list[dict]:
    return [json.loads(line) for line in (DATA_DIR / "eval.jsonl").read_text().splitlines() if line]


def _numbers(text: str) -> str:
    """Normalise amounts so equal values match: '10 lakh', 'Rs 10,00,000' and '1,000,000'
    all become plain digits. Currency signs are removed only right before a number, so words
    such as 'years' and 'hours' are untouched."""
    t = re.sub(r"(?:₹|\brs\.?|\binr)\s*(?=\d)", " ", text.lower())

    def words(m: re.Match) -> str:
        n = float(m.group(1).replace(",", ""))
        return str(int(n * (LAKH if m.group(2).startswith("lakh") else CRORE)))

    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|crores?)\b", words, t)
    return re.sub(r"(?<=\d),(?=\d)", "", t)  # digit-group commas, Indian or Western


def keyword_recall(text: str, keywords: list[str]) -> float:
    """Share of keywords found as whole tokens: '5%' no longer matches inside '25%', '45'
    no longer matches inside '450', and '5' no longer matches inside '5.5'."""
    t = _numbers(text)
    hits = 0
    for k in keywords:
        k = _numbers(k).strip()
        hits += bool(re.search(r"(?<![\w.])" + re.escape(k) + r"(?!\w|\.\d)", t))
    return hits / len(keywords)


def qa_eval(llm, retriever: Retriever | None, k: int) -> dict:
    rows = []
    for item in load_eval():
        out = answer(llm, item["question"], retriever, k)
        refused = REFUSAL in out["answer"]
        if item.get("answerable", True):
            score = keyword_recall(out["answer"], item["keywords"])
        else:
            score = float(refused)
        rows.append({**item, **out, "recall": score, "refused": refused})
    answerable = [r for r in rows if r.get("answerable", True)]
    unanswerable = [r for r in rows if not r.get("answerable", True)]
    return {
        "keyword_recall": sum(r["recall"] for r in answerable) / max(1, len(answerable)),
        "refusals": sum(r["refused"] for r in answerable),  # refusing an answerable question
        "correct_refusals": sum(r["refused"] for r in unanswerable),
        "unanswerable": len(unanswerable),
        "rows": rows,
    }


@torch.no_grad()
def slm_perplexity(model, bin_path: str, seq_len: int = 1024, batches: int = 50) -> float:
    from insurellm.slm.train import MixtureLoader, device_setup

    device, ctx = device_setup()
    loader = MixtureLoader({bin_path: 1.0}, seq_len, 8, device, seed=123)
    losses = []
    for _ in range(batches):
        x, y = loader.next()
        with ctx:
            losses.append(model(x, y)[1].item())
    return math.exp(sum(losses) / len(losses))


@torch.no_grad()
def slm_bits_per_byte(model, tok, bin_path: str, seq_len: int = 1024, batches: int = 50) -> float:
    """Total loss in bits divided by the bytes of the text scored: comparable across tokenizers."""
    from insurellm.slm.train import MixtureLoader, device_setup

    device, ctx = device_setup()
    loader = MixtureLoader({bin_path: 1.0}, seq_len, 8, device, seed=123)
    nats, nbytes = 0.0, 0
    for _ in range(batches):
        x, y = loader.next()
        with ctx:
            nats += model(x, y)[1].item() * y.numel()
        nbytes += sum(len(tok.decode(row.tolist()).encode()) for row in y.cpu())
    return nats / (math.log(2) * nbytes)


@torch.no_grad()
def hf_perplexity(model, tok, texts: list[str], max_len: int = 1024) -> float:
    total, count = 0.0, 0
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"]
        ids = ids.to(model.device)
        if ids.shape[1] < 2:
            continue
        loss = model(ids, labels=ids).loss.item()
        total += loss * (ids.shape[1] - 1)
        count += ids.shape[1] - 1
    return math.exp(total / count)


@torch.no_grad()
def hf_bits_per_byte(model, tok, texts: list[str], max_len: int = 1024) -> float:
    """Total loss in bits divided by the bytes of the text scored: comparable across tokenizers."""
    nats, nbytes = 0.0, 0
    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"]
        ids = ids.to(model.device)
        if ids.shape[1] < 2:
            continue
        nats += model(ids, labels=ids).loss.item() * (ids.shape[1] - 1)
        nbytes += len(tok.decode(ids[0, 1:]).encode())  # bytes of the tokens actually scored
    return nats / (math.log(2) * nbytes)

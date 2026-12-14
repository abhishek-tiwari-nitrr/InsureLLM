"""Retrieval-augmented answering, shared by both models.

Dense retrieval with bge-small (cosine similarity over normalised embeddings, brute force:
a few thousand chunks don't need a vector database). Both models get the same excerpts and
the same prompt they were fine-tuned on (prompts.py).
"""

import hashlib
import json

import numpy as np

from insurellm.config import CORPUS_DIR
from insurellm.data_prep import load_chunks
from insurellm.prompts import (
    CLOSED_BOOK_SYSTEM,
    RAG_SYSTEM,
    closed_book_user_prompt,
    rag_user_prompt,
)

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE: queries only


def _fingerprint(chunks: list[dict]) -> str:
    """Changes whenever any chunk text, the chunk order or the embedding model changes."""
    h = hashlib.sha256(EMBED_MODEL.encode())
    for c in chunks:
        h.update(c["text"].encode() + b"\0")
    return h.hexdigest()


class Retriever:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.chunks = load_chunks()
        self.encoder = SentenceTransformer(EMBED_MODEL)
        vec, meta = CORPUS_DIR / "embeddings.npy", CORPUS_DIR / "embeddings.json"
        fp = _fingerprint(self.chunks)
        if vec.exists() and meta.exists() and json.loads(meta.read_text()).get("fingerprint") == fp:
            self.emb = np.load(vec)
        else:  # first run, or `prepare` changed the chunks since the cache was written
            texts = [c["text"] for c in self.chunks]
            self.emb = self.encoder.encode(texts, normalize_embeddings=True, batch_size=64)
            np.save(vec, self.emb)
            # written last: if the job dies before this line, the next run rebuilds
            meta.write_text(
                json.dumps({"fingerprint": fp, "model": EMBED_MODEL, "chunks": len(texts)})
            )

    def search(self, question: str, k: int) -> list[dict]:
        q = self.encoder.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


def answer(llm, question: str, retriever: Retriever | None, k: int) -> dict:
    """`llm` is SLMChat or HFChat (anything with complete(system, user) -> str).
    Pass retriever=None for a closed-book answer."""
    if retriever is None:
        return {
            "answer": llm.complete(CLOSED_BOOK_SYSTEM, closed_book_user_prompt(question)),
            "sources": [],
        }
    hits = retriever.search(question, k)
    text = llm.complete(RAG_SYSTEM, rag_user_prompt(question, [h["text"] for h in hits]))
    return {
        "answer": text,
        "sources": [f"{h['doc']} p.{h['page']}" for h in hits],
        "scores": [round(h["score"], 4) for h in hits],  # low scores = retrieval likely missed
    }

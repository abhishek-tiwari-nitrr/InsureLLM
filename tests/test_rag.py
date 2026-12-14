import json
import sys
import types
import zlib

import numpy as np

import insurellm.data_prep as dp
import insurellm.rag as rag


class _FakeEncoder:
    """Bag-of-words hashing instead of bge-small, so the test downloads nothing.
    Records how many texts each encode() call received."""

    calls: list[int] = []

    def __init__(self, name):
        pass

    def encode(self, texts, normalize_embeddings=True, batch_size=64):
        self.calls.append(len(texts))
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, zlib.crc32(w.encode()) % 512] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def test_retriever_rebuilds_its_cache_only_when_chunks_change(monkeypatch, tmp_path):
    fake = types.SimpleNamespace(SentenceTransformer=_FakeEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.setattr(_FakeEncoder, "calls", [])
    monkeypatch.setattr(dp, "CORPUS_DIR", tmp_path)
    monkeypatch.setattr(rag, "CORPUS_DIR", tmp_path)

    def write_chunks(n):
        rows = [
            {"doc": "d", "page": i, "text": f"clause {i} waiting period {i * 7} months"}
            for i in range(n)
        ]
        (tmp_path / "chunks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    write_chunks(10)
    assert rag.Retriever().emb.shape[0] == 10
    rag.Retriever()  # same chunks: the cached embeddings are reused
    write_chunks(15)  # e.g. `prepare` re-run after adding a PDF
    r = rag.Retriever()
    assert _FakeEncoder.calls == [10, 15]
    assert r.emb.shape[0] == 15

    hits = r.search(r.chunks[12]["text"], 3)
    assert hits[0]["text"] == r.chunks[12]["text"]
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]

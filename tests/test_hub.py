import json
import sys
import types

import pytest
from huggingface_hub import ModelCardData

import insurellm.hub as hub
from insurellm.prompts import RAG_SYSTEM

SOURCES = [("arogya", "https://x.in/a.pdf"), ("medicare", "https://x.gov/m.pdf")]
REPORT = {
    "rag": {"keyword_recall": 0.75},
    "closed_book": {"keyword_recall": 0.25},
    "perplexity": {"insurance_val": 5.5},
}


def test_card_metadata_usage_and_eval(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "CORPUS_DIR", tmp_path)  # no corpus: documents from sources.txt
    card = hub.model_card("hf", "me/m", hub.DEFAULT_BASE, "full", SOURCES, REPORT)
    meta = card.split("---")[1]
    assert "license: apache-2.0" in meta and f"base_model: {hub.DEFAULT_BASE}" in meta
    assert RAG_SYSTEM in card  # the exact training prompt, so users prompt it correctly
    assert "[medicare](https://x.gov/m.pdf)" in card
    assert "| QA keyword recall, rag | 0.75 |" in card
    slm = hub.model_card("slm", "me/s", None, None, SOURCES)
    assert "base_model" not in slm.split("---")[1] and "Not evaluated yet" in slm
    other = hub.model_card("hf", "me/o", "some/other-model", "lora", SOURCES)
    assert "license: other" in other.split("---")[1]


def test_card_lists_the_documents_actually_used(monkeypatch, tmp_path):
    rows = [{"doc": "arogya"}, {"doc": "my_own"}, {"doc": "arogya"}]
    (tmp_path / "pages.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(hub, "CORPUS_DIR", tmp_path)
    card = hub.model_card("hf", "me/m", hub.DEFAULT_BASE, "full", SOURCES)
    assert "[arogya](https://x.in/a.pdf)" in card and "- my_own (local PDF)" in card
    assert "medicare" not in card  # listed but not in the corpus


def test_push_is_private_by_default_and_skips_training_files(monkeypatch, tmp_path):
    calls = {}

    class FakeApi:
        def whoami(self):
            return {"name": "me"}

        def create_repo(self, repo_id, private, exist_ok):
            calls["create"] = (repo_id, private)

        def upload_folder(self, folder_path, repo_id, ignore_patterns, commit_message):
            calls["upload"] = (repo_id, ignore_patterns)

    fake = types.SimpleNamespace(HfApi=FakeApi, ModelCardData=ModelCardData)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setattr(hub, "CORPUS_DIR", tmp_path)
    model = tmp_path / "hf_sft"
    model.mkdir()
    with pytest.raises(SystemExit, match="holds no model"):
        hub.push(model, "hf", None, SOURCES)
    (model / "config.json").write_text("{}")
    (model / "run.json").write_text(json.dumps({"base": hub.DEFAULT_BASE, "method": "full"}))
    url = hub.push(model, "hf", None, SOURCES)
    assert url == "https://huggingface.co/me/insurellm-qwen2.5-1.5b-instruct"
    assert calls["create"] == ("me/insurellm-qwen2.5-1.5b-instruct", True)
    assert "training_args.bin" in calls["upload"][1]
    assert "base_model: Qwen/Qwen2.5-1.5B-Instruct" in (model / "README.md").read_text()

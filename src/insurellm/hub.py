"""Publish a trained model folder to the Hugging Face Hub, with a model card.

The token comes from the HF_TOKEN environment variable (on Modal: the `huggingface` secret)
and needs write access. Repositories are created private unless `public=True`.
"""

import json
from pathlib import Path

from insurellm.config import CORPUS_DIR
from insurellm.prompts import RAG_SYSTEM

# Files that only matter while training.
IGNORE = ["checkpoint-*/**", "training_args.bin", "run.json", "adapter/**"]
DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"  # Apache-2.0 (finetune.DEFAULT_BASE; no torch import)


def _license(track: str, base: str | None) -> str:
    """The SLM is ours; a fine-tune inherits its base model's license. Only the default base
    is known here, so any other gets "other": check it, then pass --license."""
    if track == "slm":
        return "apache-2.0"
    return "apache-2.0" if base == DEFAULT_BASE else "other"


def _documents(sources: list[tuple[str, str]]) -> list[str]:
    """Markdown lines for the documents the corpus was built from (pages.jsonl), with links
    for those listed in sources.txt. Falls back to sources.txt if there is no corpus yet."""
    # Parentheses in a URL would end the Markdown link early.
    urls = {n: u.replace("(", "%28").replace(")", "%29") for n, u in sources}
    pages = CORPUS_DIR / "pages.jsonl"
    if pages.exists():
        names = sorted({json.loads(line)["doc"] for line in pages.read_text().splitlines()})
    else:
        names = [name for name, _ in sources]
    return [f"- [{n}]({urls[n]})" if n in urls else f"- {n} (local PDF)" for n in names]


def _eval_lines(report: dict | None) -> list[str]:
    if not report:
        return ["Not evaluated yet: run `eval` before pushing to include the numbers here."]
    lines = [
        "Keyword recall on the project's small QA set (`data/eval.jsonl`); a smoke test, not "
        "a benchmark.",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for mode in ("rag", "closed_book"):
        if mode in report:
            lines.append(
                f"| QA keyword recall, {mode.replace('_', ' ')} | "
                f"{report[mode]['keyword_recall']:.2f} |"
            )
    for metric in ("perplexity", "bits_per_byte"):
        for split, value in report.get(metric, {}).items():
            lines.append(f"| {metric.replace('_', ' ')}, {split} | {value:.3f} |")
    return lines


def model_card(
    track: str,
    repo_id: str,
    base: str | None,
    method: str | None,
    sources: list[tuple[str, str]],
    report: dict | None = None,
    license: str | None = None,
) -> str:
    from huggingface_hub import ModelCardData

    data = ModelCardData(
        license=license or _license(track, base),
        language=["en"],
        library_name="transformers",
        pipeline_tag="text-generation",
        base_model=base if track == "hf" else None,
        tags=["insurance", "india", "irdai", "rag", "finance"],
    )
    if track == "hf":
        what = (
            f"`{base}` fine-tuned ({method or 'full'}) for insurance questions about India and "
            "other countries: domain-adaptive pretraining on policy wordings, regulations and "
            "official guides (with general-text replay against forgetting), then instruction "
            "tuning to answer from retrieved excerpts, cite them as `[n]`, and reply "
            "`INSUFFICIENT_CONTEXT` when the excerpts don't hold the answer."
        )
    else:
        what = (
            "A ~100M-parameter Llama-architecture model trained from scratch: general English "
            "pretraining on FineWeb-Edu, continued pretraining on insurance documents from India "
            "and other countries, then instruction tuning for answering from retrieved excerpts. "
            "Small and fast, but far weaker than a fine-tuned open model; mainly educational."
        )
    usage = f'''```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo_id}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto")

system = """{RAG_SYSTEM}"""
# Put the passages your retriever found here, numbered from 1.
user = "Excerpts:\\n[1] <first excerpt>\\n\\n[2] <second excerpt>\\n\\nQuestion: <your question>"
messages = [{{"role": "system", "content": system}}, {{"role": "user", "content": user}}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt", add_special_tokens=False)
out = model.generate(**enc, max_new_tokens=300, do_sample=False, repetition_penalty=1.0)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```'''
    body = [
        f"# {repo_id.split('/')[-1]}",
        "",
        what,
        "",
        "## How to use",
        "",
        "The model was trained to answer **from excerpts you retrieve** (RAG) and to cite them. "
        "Use exactly this system prompt and layout; it is the format it was trained on.",
        "",
        usage,
        "",
        "## Training data",
        "",
        "Insurance documents (public policy wordings, regulations and government guides):",
        "",
        *_documents(sources),
        "",
        "- General-text replay: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/"
        "fineweb-edu) (ODC-By).",
        "- Instruction data: synthetic question-answer pairs written by an LLM teacher from the "
        "training pages, each turned into RAG examples with distractor excerpts, refusal "
        "examples and closed-book examples.",
        "",
        "## Evaluation",
        "",
        *_eval_lines(report),
        "",
        "## Limitations",
        "",
        "- Not legal, financial or medical advice. Always check the actual policy document and "
        "the insurer; wordings differ between insurers and change over time.",
        "- Trained on a small set of documents in English, mostly from India and the United "
        "States. Without retrieved excerpts it can state wrong amounts or conditions confidently.",
        "- Built with the InsureLLM training pipeline.",
    ]
    return f"---\n{data.to_yaml()}\n---\n\n" + "\n".join(body) + "\n"


def push(
    folder: Path,
    track: str,
    repo_id: str | None,
    sources: list[tuple[str, str]],
    report: dict | None = None,
    public: bool = False,
    license: str | None = None,
) -> str:
    """Write README.md (the model card) into `folder` and upload the folder. Returns the URL."""
    from huggingface_hub import HfApi

    if not (folder / "config.json").exists():
        raise SystemExit(f"{folder} holds no model; train (and for the SLM, slm-export) first")
    info_file = folder / "run.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    api = HfApi()  # reads HF_TOKEN
    if not repo_id:
        name = (
            "insurellm-slm-100m"
            if track == "slm"
            else ("insurellm-" + (info.get("base") or "model").split("/")[-1].lower())
        )
        repo_id = f"{api.whoami()['name']}/{name}"
    card = model_card(
        track, repo_id, info.get("base"), info.get("method"), sources, report, license
    )
    (folder / "README.md").write_text(card, encoding="utf-8")
    api.create_repo(repo_id, private=not public, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        ignore_patterns=IGNORE,
        commit_message="Upload InsureLLM model",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"pushed {folder} -> {url} ({'public' if public else 'private'})")
    return url

# Architecture

InsureLLM turns a folder of insurance PDFs into a domain language model that answers from the documents, cites them, and declines when they don't contain the answer. This page covers how the parts fit together; [design decisions](design-decisions.md) has the reasoning behind each choice.

## Pipeline

![Pipeline: both tracks share the chunks, the instruction data, the retriever and the evaluation](images/pipeline.png)

Two tracks share one corpus, one instruction dataset, one retriever and one evaluation, so their results are directly comparable:

- **Track A** trains a ~100M-parameter Llama-style decoder from random weights: tokenizer, pretraining on 2.5B tokens of general English, continued pretraining on insurance text, instruction tuning.
- **Track B** starts from `Qwen/Qwen2.5-1.5B-Instruct` and trains every weight (LoRA and QLoRA are options): domain-adaptive pretraining with general-text replay, then instruction tuning. This is the track the [results](results.md) report.

## Stages

| Stage | Command | Reads | Writes | Compute |
|---|---|---|---|---|
| Prepare | `prepare` | PDFs, FineWeb-Edu | pages, 200-word chunks, train/held-out split, tokenizer, token files | 16 CPUs |
| Instruction data | `sft-data` | chunks, eval questions | Q&A pairs from a teacher LLM, cached per passage | CPU + teacher API |
| Domain pretraining | `hf-dapt` | insurance pages + equal general replay | `runs/hf_dapt` (fp32) | H100 |
| Instruction tuning | `hf-sft` | instruction data | `runs/hf_sft` (bf16, best epoch) | H100 |
| Evaluation | `eval` | eval set, held-out pages | keyword recall, refusals, perplexity, bits per byte | L4 |
| Serving | `ask`, `scripts/chat_app.py` | model, retrieval index | answers with sources | local CPU / GPU |

Every stage is one function in `src/insurellm/cli.py`. The same function runs locally (`insurellm <command>`) or on Modal (`modal_app.py`), where all outputs live on one Volume so stages hand off to each other and an interrupted stage resumes from its last checkpoint.

## Instruction data

The teacher LLM reads a passage and writes question-answer pairs answerable from that passage alone. Each pair becomes up to three training examples, so the model learns three behaviours:

| Kind | Prompt contains | Target answer | Teaches |
|---|---|---|---|
| `rag` | the right passage and two others, shuffled | the answer plus a citation, e.g. `[2]` | answer from the passages, quote figures exactly, cite |
| `no_answer` | unrelated passages only | `INSUFFICIENT_CONTEXT` | decline instead of guessing |
| `closed_book` | no passages | the plain answer | recall from training |

The loss is on the answer tokens only. Questions too similar to the evaluation set are dropped, the validation split is by passage, and a passage is never used as a "distractor" if it contains the answer's figures (standard products repeat across insurers).

## Answering a question

1. **Retrieve:** `bge-small-en-v1.5` embeds the question and returns the closest passages (cosine similarity over normalised embeddings; a few thousand chunks need no vector database). The index is rebuilt automatically when the chunks change.
2. **Generate:** the model receives the same system prompt and passage format it was fine-tuned on (`prompts.py` is the single source for training and serving), and decodes greedily with no repetition penalty, which would otherwise discourage copying figures.
3. **Route (chat page):** greetings and messages that match no passage well go to the model without passages, with a conversational system prompt.

## Code map

```
src/insurellm/
├── cli.py          one function per stage; the only entry point
├── config.py       every path under INSURELLM_HOME (./artifacts locally, the Volume on Modal)
├── data_prep.py    PDF download and extraction, chunking, held-out split, tokenizer, token files
├── sft_data.py     teacher calls (Anthropic or any OpenAI-style API), caching, example building
├── prompts.py      system prompts and prompt templates shared by training and serving
├── finetune.py     Track B: DAPT and SFT with full / LoRA / QLoRA, inference wrapper
├── rag.py          retriever and answer()
├── evaluate.py     keyword recall, refusals, perplexity, bits per byte
├── hub.py          Hugging Face upload with a generated model card
└── slm/            Track A: model, training loop, SFT, export to a Hugging Face Llama folder
modal_app.py        Modal functions, pinned image, per-stage time limits
scripts/
├── chat_app.py     local chat page (Ollama on a GPU, else PyTorch)
└── smoke_offline.py both tracks end to end through the CLI, offline, on CPU
ollama/Modelfile    8-bit Ollama build of the tuned model
```

## Reliability and cost controls

- **Reproducible environments:** `uv.lock` pins every dependency; the Modal image pins the same versions, and a test fails if they drift.
- **Bounded spend:** each Modal stage has a time limit sized to its job; training stops at the first non-finite gradient norm; the teacher step stops after 10 consecutive failed calls and caches every answer, so a rerun never pays twice.
- **Resumable stages:** checkpoints are committed to the Volume as they are written, and a restarted stage continues from the last one if its settings match.
- **Honest evaluation:** held-out pages are excluded from both training and distractors, amounts are normalised before keyword matching ("$2,400" matches "2400"), and the baseline is the exact model that was fine-tuned.
- **Tests:** 48 CPU tests (`make test`, under a minute, no downloads) run on every push and pull request via GitHub Actions, plus an offline end-to-end run of both tracks through the CLI (`make smoke`, about 15 minutes).

## Path to production

The current system is a research pipeline with a local serving path. A production deployment would add the pieces below; the evaluation gate and the feedback loop are the ones that keep quality from drifting.

![Target production architecture: every answer grounded, checked and traced](images/production_architecture.png)

| Component | Today | Production |
|---|---|---|
| Ingestion | PyMuPDF text extraction | OCR, table extraction, deduplication, PII removal |
| Retrieval | dense, top-k | hybrid (BM25 + dense), reranker, date and product filters |
| Serving | Ollama / PyTorch, one request at a time | vLLM with batching behind an authenticated API |
| Guardrails | `INSUFFICIENT_CONTEXT` refusals | citation and number checks against the passages |
| Evaluation | 17 questions, run by hand | a golden set of 100+ questions gating every model release |
| Monitoring | none | latency, cost and refusal rate; bad answers become test cases |

# InsureLLM

**A domain language model for insurance policy questions, trained from public Indian and US policy documents. It answers from the source text, cites the page, and declines when the documents don't say.**

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c)
[![uv](https://img.shields.io/badge/deps-uv-6340ac)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/lint-ruff-d7ff64)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Demo video](https://img.shields.io/badge/demo-YouTube-ff0000)](https://youtu.be/8GIsiTyYdJI)

InsureLLM fine-tunes `Qwen2.5-1.5B-Instruct` on 18 insurance documents (Indian standard products and insurer wordings, US federal flood, crop and Medicare publications) in two stages, domain-adaptive pretraining and instruction tuning, then serves it with retrieval-augmented generation. The whole pipeline runs on serverless GPUs ([Modal](https://modal.com)) for about $1 of compute and runs locally on a 4 GB consumer GPU.

```text
Q: How long is the waiting period for pre-existing diseases in Arogya Sanjeevani?
A: The waiting period for pre-existing diseases is 48 months after the date of
   inception of the first policy with the insurer. [2]
   Sources: arogya_sanjeevani_tataaig p.7, p.11                         (2.5 s, GTX 1050)

Q: What is the excess for a windscreen claim under a UK comprehensive car policy?
A: INSUFFICIENT_CONTEXT                                  (no UK document in the corpus)
```

## Demo

[![InsureLLM demo: answering policy questions with citations, running locally](https://img.youtube.com/vi/8GIsiTyYdJI/maxresdefault.jpg)](https://youtu.be/8GIsiTyYdJI)

The local chat page answering insurance policy questions with cited sources, and declining a question no document covers.

## Results

Evaluated against the untouched base model on the same 17 questions, passages and decoding settings ([full results](docs/results.md)):

| Metric | Base model | InsureLLM |
|---|---|---|
| Keyword recall with retrieved passages | 0.375 | **0.781** (2.1×) |
| Perplexity on held-out insurance pages | 8.56 | **6.79** (−21%) |
| Perplexity on general English | 9.79 | 9.88 (no forgetting) |
| Unanswerable question declined | yes | yes |

## Models

Both trained models are on the Hugging Face Hub, each with a model card covering usage, training data, evaluation and limitations.

| Model | What it is | Keyword recall with passages | Size |
|---|---|---|---|
| [insurellm-qwen2.5-1.5b-instruct](https://huggingface.co/abhishek-tiwari-nitrr/insurellm-qwen2.5-1.5b-instruct) | Track B: `Qwen2.5-1.5B-Instruct`, full fine-tune (recommended) | **0.781** | 3.1 GB |
| [insurellm-slm-100m](https://huggingface.co/abhishek-tiwari-nitrr/insurellm-slm-100m) | Track A: 100M-parameter Llama-style model trained from scratch, for comparison | 0.156 | 400 MB |

## How it works

![Pipeline](docs/images/pipeline.png)

1. **Prepare:** extract and chunk the PDFs, hold out 10% of pages for evaluation, sample general English (FineWeb-Edu) for replay.
2. **Generate instruction data:** a teacher LLM writes question-answer pairs from each passage. Each pair becomes a grounded answer with a citation, a refusal (`INSUFFICIENT_CONTEXT`) when only unrelated passages are shown, and a closed-book answer.
3. **Domain-adaptive pretraining:** continue next-token training on the insurance pages mixed 1:1 with general text, so the model learns the domain without forgetting English.
4. **Instruction tuning:** train on the instruction data with loss on the answer only; keep the epoch with the best validation loss.
5. **Serve with retrieval:** `bge-small` finds the best-matching passages; the model answers from them in the exact prompt format it was trained on.

A second track trains a ~100M-parameter Llama-style model **from scratch** (own tokenizer, pretraining, continued pretraining, instruction tuning) on the same data and evaluation, for comparison. See [architecture](docs/architecture.md).

## Quick start

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). GNU make is optional (Windows: `winget install ezwinports.make`); every target is a plain `uv` command.

```bash
git clone https://github.com/abhishek-tiwari-nitrr/InsureLLM.git
cd InsureLLM
uv sync --locked
make check          # lint, format check and 48 tests (CPU, under a minute, no downloads)
```

**Train** (Modal account and a teacher LLM API key; [training guide](docs/training-guide.md)):

```bash
make fetch                  # download the policy PDFs listed in data/sources.txt
make modal-setup            # log in to Modal; then create the `llm` and `huggingface` secrets
make modal-track-b          # prepare → instruction data → DAPT → SFT → evaluation
```

**Run locally** (GPU through [Ollama](https://ollama.com), else CPU):

```bash
uv run hf download abhishek-tiwari-nitrr/insurellm-qwen2.5-1.5b-instruct --local-dir artifacts/runs/hf_sft
uv run hf download abhishek-tiwari-nitrr/insurellm-slm-100m --local-dir artifacts/runs/slm_hf   # optional: Track A
make ollama-model           # 8-bit build of the model, 1.6 GB
make chat                   # chat page at http://127.0.0.1:7860; pick Track A or B per question
uv run insurellm ask "What co-payment applies under Arogya Sanjeevani?" --backend hf
```

## Repository layout

```
├── src/insurellm/        library and CLI: data prep, teacher data, fine-tuning, RAG, evaluation
│   └── slm/              the from-scratch model (Track A): model, training loop, SFT, export
├── modal_app.py          one Modal function per stage, pinned image, per-stage cost limits
├── scripts/              local chat page, offline end-to-end smoke test
├── ollama/Modelfile      local GPU/CPU serving through Ollama
├── data/                 document sources and the evaluation set (PDFs are downloaded, not committed)
├── tests/                48 unit and integration tests
└── docs/                 architecture, training guide, results, design decisions, concepts
```

## Engineering

- **Reproducible:** every dependency is locked (`uv.lock`) and the cloud image installs the same versions, enforced by a test.
- **Cost-bounded:** per-stage time limits, a teacher-call circuit breaker, a cache that never pays for the same passage twice, and a guard that stops training at the first NaN gradient. A full Track B run costs about $1 of compute.
- **Resumable:** checkpoints are committed as they are written; an interrupted stage resumes where it stopped.
- **Measured, not assumed:** held-out pages never reach training, evaluation questions are filtered out of the training data, and the baseline is the exact model that was fine-tuned.
- **Debugged to root cause:** a NaN in H100 training was traced to cuDNN's attention backward pass on padded batches, and garbage after Ollama conversion to a RoPE config key ([engineering notes](docs/results.md#engineering-notes)).
- **Tested:** 48 CPU tests in CI on every push, plus an offline run of both tracks through the CLI.

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Pipeline, stages, data flow, code map, reliability controls, path to production |
| [Training guide](docs/training-guide.md) | Setup, training, evaluation, local serving and publishing, with measured times and costs |
| [Results](docs/results.md) | Evaluation, training curves, engineering notes, cost |
| [Design decisions](docs/design-decisions.md) | Every assumption and design choice, with its reasoning |

## Limitations

- Answers come from 18 documents; it does not know policies outside them, and amounts and rules change between policy versions.
- It is a research project, not insurance, legal or financial advice. Always check the cited policy text.
- The evaluation set has 17 questions: enough to show direction, not to certify accuracy.
- Without retrieved passages the 1.5B model is unreliable on exact figures; use it with retrieval.

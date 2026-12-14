# Training guide

How to train InsureLLM (Track B: a full fine-tune of `Qwen/Qwen2.5-1.5B-Instruct`) on Modal, evaluate it, and run it on your own machine. Track A (the 100M-parameter model from scratch) is at the end.

Run every command from the repository root. Every step is also a make target (`make help` lists them).

| Stage | Make target | Runs on | Measured time | Measured cost |
|---|---|---|---|---|
| Corpus, tokenizer, retrieval index | `make modal-prepare` | 16 CPUs | 3 min | $0.05 |
| Teacher check (20 passages) | `make modal-sft-data CHUNKS=20` | CPU + teacher API | 2 min | < $0.01 |
| Training questions (600 passages) | `make modal-sft-data` | CPU + teacher API | 13 min | ~$0.20 (teacher) |
| Domain-adaptive pretraining | `make modal-dapt` | H100 | 4 min | $0.27 |
| Instruction tuning | `make modal-sft` | H100 | 6 min | ~$0.45 |
| Evaluation (baseline and tuned) | `make modal-eval-base`, `make modal-eval` | L4 | 3 min each | $0.06 |

Measured on the 18-document corpus in December 2026 (Modal list prices: H100 about $3.95/h, L4 about $0.80/h). The whole Track B run costs about $1 of Modal compute plus about $0.20 of teacher API calls.

## 1. One-time setup

1. Install the locked dependencies:
   ```powershell
   uv sync --locked
   ```
2. Log in to Modal (opens your browser):
   ```powershell
   uv run modal setup
   ```
3. Choose a **teacher**, the LLM that writes the training questions: any provider with an OpenAI-style API (for example Mesh, OpenRouter or a vLLM server), or Anthropic. A large non-reasoning instruct model works best; the reference run used `qwen/qwen3-235b-a22b-2507` (Apache-2.0).
4. Create the Modal secrets on modal.com under **Secrets → Custom**, so keys never appear in shell history. Modal checks every secret before any stage starts, so create both before the first run.

   | Secret | Keys |
   |---|---|
   | `llm` | `LLM_BASE_URL` (the provider's API address, usually ending in `/v1`), `LLM_API_KEY`, `LLM_MODEL` (the model name exactly as the provider lists it). For Claude instead: only `ANTHROPIC_API_KEY`. |
   | `huggingface` | `HF_TOKEN`. Needed only to publish (step 5); any placeholder value works until then. |

## 2. Download the documents

Some publishers block cloud IP ranges, so the 18 PDFs listed in `data/sources.txt` (13 Indian, 5 US federal; about 17 MB) are downloaded on your machine and uploaded to Modal with the code:

```powershell
uv run insurellm fetch
```

To add documents, add a `name url` line to `data/sources.txt`, or save any PDF into `data/pdfs/`. The PDFs are git-ignored: they belong to their publishers.

## 3. Train

Run the stages in order; each waits until the previous one has finished. `--detach` keeps a long stage running if the terminal closes, and a stage stopped by its time limit resumes from its last checkpoint.

```powershell
uv run modal run --detach modal_app.py::prepare --general-tokens 20000000
uv run modal run modal_app.py::sft_data --chunks 20
uv run modal volume get insurellm artifacts/sft/sft_train.jsonl tmp/
uv run modal run modal_app.py::sft_data --chunks 600
uv run modal run --detach modal_app.py::hf_dapt
uv run modal run --detach modal_app.py::hf_sft
```

- **Read the 20-passage sample before the full run.** Teacher answers are cached by passage, model and prompt, so the full run never pays for the same passage twice.
- **`--general-tokens 20000000`** keeps `prepare` small: Track B streams its general-text replay itself and does not need the 2.5B-token file Track A pretrains on.
- **Cost guard rails** live in `modal_app.py`: each stage has a time limit (one hour on the H100 for pretraining, 1.5 hours for instruction tuning), and training stops at the first NaN gradient. Even if every stage ran into its limit, a Track B run would cost about $17.

## 4. Evaluate

```powershell
uv run modal run modal_app.py::evaluate --backend base
uv run modal run modal_app.py::evaluate --backend hf
```

Both models answer the 17 questions in `data/eval.jsonl` with and without retrieved passages, and both are scored for perplexity on held-out pages. Reports are written to `artifacts/eval_base.json` and `artifacts/eval_hf.json` on the volume. See [results](results.md) for the reference run.

## 5. Run it locally, or publish it

**Download the model** (about 3 GB) and the retrieval index:

```powershell
uv run modal volume get insurellm artifacts/runs/hf_sft artifacts/runs/
uv run modal volume get insurellm artifacts/corpus/chunks.jsonl artifacts/corpus/
uv run modal volume get insurellm artifacts/corpus/embeddings.npy artifacts/corpus/
uv run modal volume get insurellm artifacts/corpus/embeddings.json artifacts/corpus/
```

**Ask a question** in a terminal (PyTorch on the CPU: one to a few minutes per answer):

```powershell
uv run insurellm ask "What co-payment applies to every claim under Arogya Sanjeevani?" --backend hf
```

**Chat in the browser, on a GPU** with [Ollama](https://ollama.com) (about 2 seconds per answer on a 4 GB GTX 1050):

1. Add the RoPE base in the layout Ollama's converter reads (transformers 5 writes it only under `rope_parameters`; without it the converted model produces garbage):
   ```powershell
   uv run python -c "import json, pathlib; p = pathlib.Path('artifacts/runs/hf_sft/config.json'); c = json.loads(p.read_text()); c['rope_theta'] = c['rope_parameters']['rope_theta']; p.write_text(json.dumps(c, indent=2))"
   ```
2. Build the 8-bit Ollama model (1.6 GB) and start the chat page at http://127.0.0.1:7860:
   ```powershell
   make ollama-model
   make chat
   ```

The chat page sends insurance questions to the model with the three best-matching passages and shows the sources; greetings and other messages go to the model without passages. Without Ollama it falls back to PyTorch on the CPU.

**Publish to Hugging Face** (optional; private unless `--public`):

```powershell
uv run modal run modal_app.py::push_to_hub
```

This uploads the model with a generated model card (usage code, training documents, evaluation scores, limitations). Before making it public, check:

- **Teacher terms:** the training questions are written by the teacher model; check its licence and the provider's terms on training with its outputs ([design decisions](design-decisions.md), A5).
- **Document rights:** the US documents are federal publications (public domain); the Indian ones are published openly but copyrighted by their authors (A3).
- **Base model licence:** Qwen2.5-1.5B-Instruct is Apache-2.0. A different `--base` gets `license: other` until you pass `--license`.

## Track A: the 100M-parameter model from scratch

```powershell
uv run modal run --detach modal_app.py::prepare
```

Run without `--general-tokens` to write the 2.5B-token general corpus (everything else is reused), then `make modal-pretrain` (about 2 hours on an H100), `make modal-cpt`, `make modal-slm-sft`, `make modal-slm-export` and `make modal-eval-slm`. Expect an estimated $15–40 of Modal compute (not yet measured). See [design decisions](design-decisions.md).

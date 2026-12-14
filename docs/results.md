# Results

The reference Track B run (December 2026): `Qwen/Qwen2.5-1.5B-Instruct`, full fine-tune, trained on Modal and evaluated against the untouched base model on the same questions, passages and decoding settings.

## Summary

| Metric | Qwen2.5-1.5B-Instruct | InsureLLM |
|---|---|---|
| Keyword recall, with retrieved passages | 0.375 | **0.781** |
| Keyword recall, without passages | 0.281 | 0.156 |
| Unanswerable question correctly declined | 1 / 1 | 1 / 1 |
| Answerable questions wrongly declined | 0 / 16 | 1 / 16 |
| Perplexity, held-out insurance pages | 8.56 | **6.79** |
| Perplexity, general English (FineWeb-Edu) | 9.79 | 9.88 |

- **Grounded answering doubled** (0.375 → 0.781). With passages, 12 of the 16 answerable questions are fully correct and one is half correct, quoting the exact figures: a 5% co-payment, a 48-month pre-existing disease waiting period, a 60-day proof-of-loss deadline, a $2,400 Medicare drug cap.
- **The model learned the domain without forgetting general English.** Perplexity on insurance pages it never trained on fell 21%; general-English perplexity is unchanged within noise.
- **Closed-book recall fell** (0.281 → 0.156). The instruction data teaches the model to answer from passages and cite them; a 1.5B model does not reliably memorise exact figures from 626 pages. The intended use is with retrieval, which is what the chat page and `insurellm ask` do by default.
- **Caveat:** 17 evaluation questions measure direction, not a precise score. A golden set of 100+ questions is the next step.

## Setup

| | |
|---|---|
| Corpus | 18 PDFs, 626 pages with text (62 held out): 13 Indian (IRDAI standard products, insurer wordings, the 2024 health master circular) and 5 US federal (flood and crop insurance policy forms, Medicare & You 2027, an FEHB brochure) |
| Instruction data | 600 passages sampled from the training pages; teacher `qwen/qwen3-235b-a22b-2507` via an OpenAI-style API; 1,614 Q&A pairs (4 removed for overlap with the evaluation set) → 2,312 training and 110 validation examples |
| Domain pretraining | 420 blocks of 2,048 tokens (insurance pages plus an equal amount of general text), 2 epochs, LR 1e-5, H100, 4 minutes |
| Instruction tuning | 2 epochs, LR 1e-5, effective batch 32, answer-only loss, best epoch kept, H100, 6 minutes |
| Evaluation | 17 questions (16 answerable, 1 unanswerable); top-5 passages from `bge-small-en-v1.5`; greedy decoding; L4 |

## Training curves

**Domain pretraining:** loss on held-out text, evaluated five times per run.

| Epoch | 0.38 | 0.76 | 1.08 | 1.46 | 1.84 | 2.00 |
|---|---|---|---|---|---|---|
| Insurance (held out) | 2.114 | 2.022 | 1.971 | 1.945 | 1.934 | 1.934 |
| General English | 2.346 | 2.332 | 2.327 | 2.326 | 2.326 | 2.326 |

**Instruction tuning:** training loss fell from 0.93 to about 0.35. Validation loss was **0.618 after epoch 1** and 0.668 after epoch 2: the second epoch began to memorise the training answers, so the run kept the epoch-1 weights (`load_best_model_at_end`). One epoch is enough at this data size.

## Engineering notes

Two issues found during the run, each diagnosed to a root cause before it was fixed.

### NaN gradients in instruction tuning on H100

**Symptom.** The first instruction-tuning run logged a loss of 68 and a NaN gradient norm at step 10; every later step logged a loss of 0. Domain pretraining on the same GPU and image was healthy.

**Diagnosis**, cheapest test first:

1. The domain-pretrained checkpoint loaded with no missing keys, tied embeddings intact and all weights finite, and gave normal losses on CPU, with and without bf16 autocast: the model and data were fine.
2. A single forward and backward pass on the longest real batches was finite on the H100 with every attention kernel.
3. Replaying the real `Trainer` loop and checking gradients after every micro-batch found the first failure at step 5: the forward pass and the loss (0.11) were finite, but the gradients of 184 tensors were NaN, starting in layer 15's query projection.
4. On that batch, the memory-efficient kernel, the math kernel, eager attention and unpadded single examples all gave finite gradients; only **cuDNN attention** (PyTorch's default on an H100 for a masked batch) did not. Disabling gradient checkpointing or bf16 did not help.

**Cause.** cuDNN's scaled-dot-product-attention backward pass returns NaN for some padded batches. Domain pretraining never hit it because its blocks are unpadded, so no attention mask is passed.

**Fix.** Training disables cuDNN attention (`finetune._safe_attention`), so PyTorch uses the memory-efficient kernel at similar speed, and a callback stops training at the first non-finite gradient norm instead of training on a broken model. The rerun trained cleanly. Cost of the investigation: about $0.35 of GPU time in short targeted jobs.

### Garbage output after Ollama conversion

**Symptom.** The model converted to Ollama (8-bit and 16-bit alike, on GPU and CPU) produced only `@@@@`.

**Cause.** transformers 5 writes the RoPE base frequency only as `rope_parameters.rope_theta`; Ollama's converter reads the older top-level `rope_theta` and, finding none, fell back to a default 100 times smaller, scrambling positional information.

**Fix.** Add `"rope_theta": 1000000.0` (the same value) to `config.json` before converting; transformers reads both layouts. The converted model then gave the same answers as the PyTorch model on the questions tested, at about 35 tokens/s on a 4 GB GTX 1050.

## Cost

| | Spent |
|---|---|
| Modal compute | $1.62 in total: $0.97 for the training and evaluation stages, $0.65 for the failed first instruction-tuning run and the diagnostic jobs |
| Teacher API | about $0.20 (≈620 calls) |

## Sample answers

From the chat page, served by Ollama on a GTX 1050:

| Question | Answer | Sources | Time |
|---|---|---|---|
| How long is the waiting period for pre-existing diseases in Arogya Sanjeevani? | The waiting period for pre-existing diseases is 48 months after the date of inception of the first policy with the insurer. [2] | Tata AIG Arogya Sanjeevani, pp. 7, 11 | 2.5 s |
| Under the US flood insurance policy, how many days do I have to send proof of loss? | You must send the proof of loss within 60 days after the loss occurs. [2] | NFIP General Property Form, p. 11 | 2.0 s |
| What is the excess for a windscreen claim under a UK comprehensive car policy? | INSUFFICIENT_CONTEXT | (no UK document in the corpus) | 1.5 s |
| hi | Hello! I'm InsureLLM, your friendly assistant. I can help with Indian policies like Arogya Sanjeevani, Saral Jeevan Bima, and Saral Pension, as well as US policies like flood insurance and crop insurance. What can I assist you with today? | (chat mode, no passages) | 4.2 s |

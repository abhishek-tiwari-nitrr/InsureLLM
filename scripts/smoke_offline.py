"""Both tracks end to end through the project's own CLI, on CPU, with no downloads.

    uv run python scripts/smoke_offline.py        # about 10-15 minutes, 4 GB of RAM

Stand-ins replace what needs the internet or a GPU: synthetic policy PDFs (irdai.gov.in),
paragraphs from the project's own docs (FineWeb-Edu), a word-hashing encoder (bge-small),
a rule-based teacher (Claude) and a tiny ChatML Llama with Qwen's sampling defaults
(Qwen2.5-1.5B-Instruct). Everything else is the real code, so the 29 checks below cover the
plumbing, resume, the data guards, the export and the Track B fixes. The answers are nonsense:
the models are tiny and barely trained. Outputs go to artifacts/smoke_offline/.
"""

import contextlib
import dataclasses
import io
import json
import os
import random
import re
import shutil
import sys
import time
import types
import zlib
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT / "artifacts" / "smoke_offline"
shutil.rmtree(WORK, ignore_errors=True)
(WORK / "data").mkdir(parents=True)
os.environ["INSURELLM_HOME"] = str(WORK / "artifacts")  # read when insurellm is imported
os.environ["INSURELLM_DATA"] = str(WORK / "data")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(PROJECT / "src"))

# The project's eval set plus two questions no policy answers: the model should refuse them.
EXTRA = ["Does the policy cover injuries suffered during space travel?", "What is the premium?"]
evals = (PROJECT / "data/eval.jsonl").read_text().splitlines()
evals += [json.dumps({"question": q, "answerable": False}) for q in EXTRA]
N_UNANSWERABLE = sum(not json.loads(e).get("answerable", True) for e in evals)
(WORK / "data/eval.jsonl").write_text("\n".join(evals) + "\n")

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
import torch  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)
from transformers import logging as hf_logging  # noqa: E402

import insurellm.config as config  # noqa: E402
import insurellm.data_prep as dp  # noqa: E402
import insurellm.finetune as ft  # noqa: E402
import insurellm.slm.sft as slm_sft  # noqa: E402
from insurellm import cli  # noqa: E402
from insurellm.config import HOME, RUNS_DIR  # noqa: E402

hf_logging.set_verbosity_error()
# The tiny preset with the 100m preset's 2,048 context, so RAG prompts fit, and SLM SFT
# batches of 2 instead of 16, so 2,048 x 32,000 logits fit in a laptop's memory.
config.PRESETS["tiny"] = dataclasses.replace(config.PRESETS["tiny"], max_seq_len=2048)
_SFTConfig = slm_sft.SFTConfig
slm_sft.SFTConfig = lambda **kw: _SFTConfig(**{"batch_size": 2, **kw})
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def run(*argv, capture=False):
    """Run one CLI command; with capture=True, return what it printed."""
    args = cli.parser().parse_args([str(a) for a in argv])
    t = time.time()
    if not capture:
        args.func(args)
        print(f"   -> `{argv[0]}` took {time.time() - t:.0f}s", flush=True)
        return None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        args.func(args)
    print(buf.getvalue()[-3000:], flush=True)
    return buf.getvalue()


# ---- stand-ins --------------------------------------------------------------------------
CLAUSES = [
    "a co-payment of {c}% applies to each admissible claim",
    "the waiting period for pre-existing diseases is {w} months",
    "room rent is limited to {r}% of the sum insured, up to Rs {d} per day",
    "cataract treatment is covered up to {k}% of the sum insured",
    "the free look period is {f} days from receipt of the policy",
]


def page_text(r, name, p):
    s = [f"{name} policy wording, section {p}."]
    for k in range(r.randint(14, 18)):
        clause = r.choice(CLAUSES).format(
            c=r.choice([5, 10, 20]),
            w=r.choice([24, 36, 48]),
            r=r.choice([1, 2]),
            d=r.choice([5000, 10000]),
            k=r.choice([25, 40]),
            f=r.choice([15, 30]),
        )
        s.append(f"Clause {p}.{k}: {clause}.")
    return " ".join(s)


def make_pdf(path, name, n_pages, seed):
    r = random.Random(seed)
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), f"{name} - cover page")  # < 30 words: skipped
    for p in range(1, n_pages + 1):
        box = pymupdf.Rect(40, 40, 555, 800)
        assert doc.new_page().insert_textbox(box, page_text(r, name, p), fontsize=8) >= 0
    doc.save(path)
    return Path(path)


PDFS = [
    make_pdf(WORK / "a.pdf", "Alpha Health", 25, 1),
    make_pdf(WORK / "b.pdf", "Beta Motor", 25, 2),
]
dp.download_pdfs = lambda sources_file=None: list(PDFS)

DOCS = sorted((PROJECT / "docs").glob("*.md"))
PARAS = [
    " ".join(para.split())
    for p in DOCS
    for para in re.split(r"\n\s*\n", p.read_text(errors="ignore"))
    if len(para.split()) >= 20
]


def fake_general_texts(skip_docs=0):
    i = skip_docs
    while True:  # an endless stream of distinct documents, like FineWeb-Edu
        yield f"[doc {i}] " + PARAS[i % len(PARAS)]
        i += 1


dp.general_texts = fake_general_texts


class FakeEncoder:
    def __init__(self, name):
        pass

    def encode(self, texts, normalize_embeddings=True, batch_size=64):
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for row, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[row, zlib.crc32(w.encode()) % 512] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=FakeEncoder)
TEACHER_CALLS = []


class FakeMessages:
    """Turns each clause of the excerpt into a question-answer pair."""

    def parse(self, model, max_tokens, messages, output_format):
        from insurellm.sft_data import QA, QAList

        TEACHER_CALLS.append(model)
        prompt = messages[0]["content"]
        text = re.search(r"<excerpt>\n(.*)\n</excerpt>", prompt, re.S).group(1)
        n = int(re.search(r"Write up to (\d+)", prompt).group(1))
        items = [
            QA(question=f"What does clause {num} say?", answer=f"Clause {num}: {body}.")
            for num, body in re.findall(r"Clause ([\d.]+): ([^.]+)\.", text)[:n]
        ]
        return types.SimpleNamespace(stop_reason="end_turn", parsed_output=QAList(items=items))


class FakeAnthropic:
    def __init__(self):
        self.messages = FakeMessages()


sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=FakeAnthropic, APIError=RuntimeError)

# Track A
print("\n==== prepare")
PREP = ("prepare", "--general-tokens", 300_000, "--tokenizer-docs", 3000)
run(*PREP, "--split-digits")
chunks = dp.load_chunks()
val_texts = {c["text"] for c in chunks if c["split"] == "insurance_val"}
check(
    "chunks carry their page's split",
    {c["split"] for c in chunks} == {"insurance_train", "insurance_val"},
    f"{len(chunks)} chunks, {len(val_texts)} held out",
)
tok = dp.load_tokenizer()
check("--split-digits gives one token per digit", len(tok.encode("40001").ids) == 5)
sha0 = dp.tokenizer_fingerprint()

print("\n==== pretrain 40 steps, then resume to 60")
SMALL = ("--seq-len", 128, "--micro-batch", 8, "--grad-accum", 1)
run("pretrain", "--max-steps", 40, "--preset", "tiny", *SMALL)
ck = torch.load(RUNS_DIR / "slm_pretrain/ckpt.pt", weights_only=True)
check("pretrain checkpoint loads with weights_only=True", ck["step"] == 40)
check("checkpoint records the tokenizer", ck["tokenizer_sha"] == sha0)
run("pretrain", "--max-steps", 60, "--preset", "tiny", *SMALL)
prev = torch.load(RUNS_DIR / "slm_pretrain/ckpt.prev.pt", weights_only=True)
check("the previous checkpoint is kept as ckpt.prev.pt", prev["step"] == 40)
log = [json.loads(line) for line in (RUNS_DIR / "slm_pretrain/log.jsonl").read_text().splitlines()]
steps = [r["step"] for r in log if "loss" in r]
last = torch.load(RUNS_DIR / "slm_pretrain/ckpt.pt", weights_only=True)["step"]
check("resume continues from step 40", last == 60 and steps.count(40) == 1 and 50 in steps)
losses = [r["loss"] for r in log if "loss" in r]
check("pretraining loss falls", losses[-1] < losses[0] - 1, f"{losses[0]} -> {losses[-1]}")

print("\n==== cpt")
out = run("cpt", *SMALL, capture=True)
m = re.search(r"-> (\d+) steps, ([\d.]+) passes", out)
check("cpt makes about 4 passes", m and abs(float(m.group(2)) - 4) < 0.6, m and m.group(0))

print("\n==== sft-data (rule-based teacher)")
run("sft-data", "--chunks", 30, "--per-chunk", 2, "--workers", 4)
calls = len(TEACHER_CALLS)
sft_files = [HOME / "sft/sft_train.jsonl", HOME / "sft/sft_val.jsonl"]
sft_rows = [json.loads(x) for f in sft_files for x in f.read_text().splitlines()]
leaked = sum(any(v in r["user"] for v in val_texts) for r in sft_rows)
check("no held-out page reaches the SFT data", leaked == 0, f"{len(sft_rows)} examples")
check("teacher was called once per sampled chunk", calls == 30, f"{calls} calls")
run("sft-data", "--chunks", 30, "--per-chunk", 2, "--workers", 4)
new_calls = len(TEACHER_CALLS) - calls
check("re-running sft-data reuses the teacher cache", new_calls == 0, f"{new_calls} new calls")

print("\n==== slm-sft, slm-export")
run("slm-sft", "--epochs", 1)
run("slm-export")
chat = slm_sft.SLMChat(str(RUNS_DIR / "slm_sft/best.pt"), tok)
hf = AutoModelForCausalLM.from_pretrained(RUNS_DIR / "slm_hf").eval()
hf_tok = AutoTokenizer.from_pretrained(RUNS_DIR / "slm_hf")
x = torch.tensor([tok.encode(slm_sft.prompt_text("sys", "Question: co-payment?")).ids])
with torch.no_grad():
    diff = (chat.model(x, targets=torch.zeros_like(x))[0] - hf(x).logits).abs().max().item()
check("exported Llama gives the SLM's logits", diff < 1e-4, f"max diff {diff:.2e}")
msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Question: co-payment?"}]
ids = hf_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
ids = ids["input_ids"] if hasattr(ids, "keys") else ids
check("exported chat template tokenizes like prompt_text()", list(ids) == x[0].tolist())

print("\n==== ask / eval (SLM)")
out = run("ask", "What is the co-payment in Alpha Health?", "--backend", "slm", capture=True)
reply = json.loads(out[out.index("{") :])
check(
    "ask returns sources with retrieval scores", len(reply["scores"]) == len(reply["sources"]) == 3
)
run("eval", "--backend", "slm")
rep = json.loads((HOME / "eval_slm.json").read_text())
bpb = rep["bits_per_byte"]
check("eval reports bits per byte", all(0 < v < 20 for v in bpb.values()), str(bpb))
check(
    "eval scores the unanswerable questions",
    rep["rag"]["unanswerable"] == N_UNANSWERABLE,
    f"correct refusals {rep['rag']['correct_refusals']}/{N_UNANSWERABLE}",
)

print("\n==== prepare again: same options, other options, a new PDF, a forced retrain")
run(*PREP, "--split-digits")
check("re-running prepare keeps the tokenizer", dp.tokenizer_fingerprint() == sha0)
try:
    run(*PREP)
    check("changing tokenizer options needs --force-tokenizer", False)
except SystemExit as e:
    check("changing tokenizer options needs --force-tokenizer", True, str(e)[-60:])
from insurellm.rag import Retriever  # noqa: E402

n_before = len(Retriever().emb)
PDFS.append(make_pdf(WORK / "c.pdf", "Gamma Home", 12, 3))
run(*PREP, "--split-digits")
r = Retriever()
hits = sum(r.search(c["text"], 1)[0]["text"] == c["text"] for c in r.chunks[-20:])
check(
    "RAG cache rebuilt after adding a PDF",
    len(r.emb) == len(r.chunks) > n_before,
    f"{n_before} -> {len(r.emb)} vectors, new chunks found {hits}/20",
)
check("SLM checkpoint still loads", slm_sft.SLMChat(str(RUNS_DIR / "slm_sft/best.pt"), tok))
run(*PREP, "--force-tokenizer")
try:
    slm_sft.SLMChat(str(RUNS_DIR / "slm_sft/best.pt"), dp.load_tokenizer())
    check("a checkpoint refuses a retrained tokenizer", False)
except ValueError as e:
    check("a checkpoint refuses a retrained tokenizer", True, str(e)[-60:])

# Track B
print("\n==== a tiny 'Qwen': ChatML tokenizer, 2-layer Llama, Qwen's sampling defaults")
BASE = str(WORK / "tiny_base")
CHATML = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content']"
    " + '<|im_end|>' + '\\n' }}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
bt = Tokenizer(models.BPE())
bt.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
bt.decoder = decoders.ByteLevel()
bt.train_from_iterator(
    iter(PARAS + [p["text"] for p in dp.load_pages("insurance_train")]),
    trainers.BpeTrainer(
        vocab_size=2000,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    ),
)
qtok = PreTrainedTokenizerFast(
    tokenizer_object=bt, eos_token="<|im_end|>", pad_token="<|endoftext|>"
)
qtok.chat_template = CHATML
torch.manual_seed(0)
base = LlamaForCausalLM(
    LlamaConfig(
        vocab_size=len(qtok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        pad_token_id=qtok.pad_token_id,
        eos_token_id=qtok.eos_token_id,
    )
)
qwen_defaults = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1)
for k, v in qwen_defaults.items():
    setattr(base.generation_config, k, v)
base.save_pretrained(BASE)
qtok.save_pretrained(BASE)

print("\n==== hf-dapt")
out = run("hf-dapt", "--base", BASE, "--epochs", 1, "--lr", 1e-3, capture=True)
check(
    "DAPT scores insurance and general text while training",
    "eval_insurance_loss" in out and "eval_general_loss" in out,
)
info = json.loads((RUNS_DIR / "hf_dapt/run.json").read_text())
check("DAPT records its base model", info["base"] == BASE)

print("\n==== hf-sft")
try:
    run("hf-sft", "--base", "Qwen/Qwen2.5-7B-Instruct", "--epochs", 1)
    check("hf-sft refuses a --base that DAPT didn't start from", False)
except SystemExit as e:
    check("hf-sft refuses a --base that DAPT didn't start from", True, str(e)[-60:])
run("hf-sft", "--base", BASE, "--epochs", 1, "--lr", 1e-3)
sft_info = json.loads((RUNS_DIR / "hf_sft/run.json").read_text())
check(
    "SFT continued from the DAPT folder and records the hub base",
    sft_info["init"] == str(RUNS_DIR / "hf_dapt") and sft_info["base"] == BASE,
)
saved = AutoModelForCausalLM.from_pretrained(RUNS_DIR / "hf_sft", dtype="auto")
check("the final SFT model is saved in bf16", saved.dtype == torch.bfloat16)

print("\n==== eval (hf), ask (base)")
run("eval", "--backend", "hf")
rep = json.loads((HOME / "eval_hf.json").read_text())
check(
    "hf eval reports bits per byte",
    set(rep["bits_per_byte"]) == {"insurance_val", "general_val"},
    str(rep["bits_per_byte"]),
)
loaded = []
_init = ft.HFChat.__init__


def spy_init(self, path):
    loaded.append(path)
    _init(self, path)


ft.HFChat.__init__ = spy_init
run("ask", "What is the co-payment?", "--backend", "base", "--no-rag", capture=True)
check("--backend base loads the model that was fine-tuned", loaded == [BASE], str(loaded))

print("\n==== hf-sft --method lora --skip-dapt")
shutil.rmtree(RUNS_DIR / "hf_sft")
run("hf-sft", "--base", BASE, "--epochs", 1, "--method", "lora", "--skip-dapt")
lora_info = json.loads((RUNS_DIR / "hf_sft/run.json").read_text())
check(
    "LoRA SFT writes a merged model folder",
    (RUNS_DIR / "hf_sft/config.json").exists()
    and lora_info == {"method": "lora", "base": BASE, "init": BASE},
)

print("\n==== summary")
failed = [n for n, ok in RESULTS if not ok]
print(
    f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed"
    + (f"; FAILED: {failed}" if failed else "")
)
sys.exit(1 if failed else 0)

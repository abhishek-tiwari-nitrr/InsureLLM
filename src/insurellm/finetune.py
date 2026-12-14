"""Fine-tuning of an existing open LLM (default: Qwen2.5-1.5B-Instruct): full, LoRA or QLoRA.

Stage 1 - DAPT (domain-adaptive pretraining): next-token prediction on insurance text,
          mixed with general text so the model keeps its general ability.
Stage 2 - SFT: the same instruction data as the SLM, formatted with the model's own chat
          template, loss on the answer only.

Three methods (--method):
- full:  every weight is trained. Memory is about 16 bytes/parameter (fp32 weights 4 + fp32
         grads 4 + AdamW states 8) plus activations: ~25 GB for 1.5B, so one 80 GB GPU is enough.
- lora:  the base weights are frozen (bf16); small low-rank adapters are trained, then merged in.
- qlora: like lora, but the frozen base is stored in 4-bit NF4, cutting its memory by ~4x.
Every method saves a normal, merged model folder, so the next stage and inference don't care
which one was used. See docs/design-decisions.md for larger models.
"""

import inspect
import json
import math
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
)
from transformers.trainer_utils import get_last_checkpoint

DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"
METHODS = ("full", "lora", "qlora")
# Adapters start from zero and have few parameters, so they need a much higher learning rate
# than full fine-tuning, which must not move good weights far.
DEFAULT_LR = {"full": 1e-5, "lora": 2e-4, "qlora": 2e-4}
BATCH, ACCUM = 4, 8  # 32 sequences per optimizer step


def _load(model_name_or_path: str, method: str = "full"):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if method == "full":
        # fp32 master weights; the Trainer runs forward/backward in bf16 autocast (bf16=True).
        # Pure-bf16 weights would silently drop updates at fine-tuning learning rates (~1e-5).
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=torch.float32)
    elif method == "lora":
        # Frozen weights are never updated, so bf16 loses nothing and halves their memory.
        dtype = torch.bfloat16 if cuda else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype)
    else:  # qlora
        if not cuda:
            raise RuntimeError("qlora needs a CUDA GPU (bitsandbytes 4-bit kernels)")
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # 4-bit levels spaced for normally distributed weights
            bnb_4bit_use_double_quant=True,  # also quantize the scaling constants
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, quantization_config=quant, dtype=torch.bfloat16
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False  # incompatible with gradient checkpointing
    if method != "full":
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=16,  # rank of each adapter: 16 is the common sweet spot for 1-8B models
            lora_alpha=32,  # adapter output is scaled by alpha / r = 2
            lora_dropout=0.05,
            target_modules="all-linear",  # every projection in attention and MLP (QLoRA paper)
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    return tok, model


def _save(trainer, tok, out_dir: str, method: str, base_path: str, save_dtype=None) -> None:
    """Save a plain Hugging Face model folder, whatever the method."""
    if method == "full":
        if save_dtype is not None:  # the fp32 master copy is only needed while training
            trainer.model.to(save_dtype)
        trainer.save_model(out_dir)
    else:
        from peft import PeftModel

        adapter_dir = f"{out_dir}/adapter"
        trainer.model.save_pretrained(adapter_dir)  # the adapters only: a few tens of MB
        # Merge the adapters into a fresh 16-bit copy of the base (for qlora too: merging into
        # 4-bit weights would round the result), so the output loads like any model.
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype)
        merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
        merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    for ckpt in Path(out_dir).glob("checkpoint-*"):  # finished: resume points no longer needed
        shutil.rmtree(ckpt)


def _safe_attention() -> None:
    """Turn off cuDNN attention for training. On an H100 (torch 2.14) its backward pass gave
    NaN gradients for some padded SFT batches although the forward pass and loss were finite,
    which turned every weight into NaN within a few steps. The memory-efficient kernel, the
    math kernel and eager attention give finite gradients on the same batch. DAPT never saw
    it: its blocks are unpadded."""
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)


class _StopOnNonFinite(TrainerCallback):
    """Stop at the first logged NaN or inf gradient norm: after that every weight is NaN, so
    the rest of the run would only bill the GPU. (The Trainer hides a NaN loss by default;
    the gradient norm is logged as is.)"""

    def on_log(self, args, state, control, logs=None, **kwargs):
        norm = (logs or {}).get("grad_norm")
        if norm is not None and not math.isfinite(norm):
            raise RuntimeError(
                f"non-finite gradient norm ({norm}) at step {state.global_step}: training "
                "stopped; the weights are no longer usable. Delete the output folder before "
                "running again, or it resumes from a broken checkpoint."
            )


class _OnSave(TrainerCallback):
    """Calls on_save() after every Trainer checkpoint (on Modal: commit the Volume)."""

    def __init__(self, fn):
        self.fn = fn  # not self.on_save: that name is the Trainer hook below

    def on_save(self, args, state, control, **kwargs):
        if self.fn:
            self.fn()


def read_run_info(out_dir) -> dict:
    """What a stage folder was trained from: {"method", "base", "init"} (empty if unknown)."""
    marker = Path(out_dir) / "run.json"
    return json.loads(marker.read_text()) if marker.exists() else {}


def _resume_from(out_dir: str, info: dict) -> str | None:
    """The last checkpoint of an interrupted run with the same settings, else None."""
    out = Path(out_dir)
    last = get_last_checkpoint(out_dir) if out.is_dir() else None
    if last and read_run_info(out_dir) == info:
        print(f"resuming from {last}")
        return last
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(info))  # so a later run knows what it resumes
    return None


def _warmup(ratio: float = 0.05) -> dict:
    """Warm up over a share of the run, not a fixed step count: a 5-PDF DAPT run has only
    ~8 optimizer steps, so a fixed 20 warmup steps never reached the target learning rate.
    transformers 5 reads a float below 1 in warmup_steps as a ratio; 4.x has warmup_ratio."""
    params = inspect.signature(TrainingArguments.__init__).parameters
    return {"warmup_ratio": ratio} if "warmup_ratio" in params else {"warmup_steps": ratio}


def _args(
    out_dir: str, lr: float, epochs: float, batch: int, accum: int, **kw
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=out_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum,
        lr_scheduler_type="cosine",
        **_warmup(),
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,  # trade ~30% compute for a large activation-memory cut
        gradient_checkpointing_kwargs={"use_reentrant": False},  # works with frozen weights
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        logging_steps=10,
        report_to="none",
        **kw,
    )


def _blocks(tok, texts: list[str], block_size: int) -> list[list[int]]:
    """Documents joined with EOS and cut into fixed-length blocks (the tail is dropped)."""
    ids: list[int] = []
    for text in texts:
        ids.extend(tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
    return [ids[i : i + block_size] for i in range(0, len(ids) - block_size + 1, block_size)]


def dapt(
    base_model: str,
    insurance_texts: list[str],
    general_texts: list[str],
    out_dir: str,
    block_size: int = 2048,
    epochs: float = 2,
    method: str = "full",
    lr: float | None = None,
    eval_texts: dict[str, list[str]] | None = None,
    on_save=None,
) -> str:
    """Continued pretraining. `eval_texts` ({"insurance": [...], "general": [...]}) is scored
    during training, so forgetting shows up while you can still stop the run."""
    _safe_attention()
    tok, model = _load(base_model, method)
    blocks = _blocks(tok, insurance_texts + general_texts, block_size)
    print(f"DAPT: {len(blocks)} blocks of {block_size} tokens")
    # Labels are a copy of the inputs. Every block is full length, so nothing is padded and,
    # unlike DataCollatorForLanguageModeling, no EOS label is masked when pad == eos.
    ds = Dataset.from_dict({"input_ids": blocks, "labels": blocks}).shuffle(seed=0)
    evals = {}
    for name, texts in (eval_texts or {}).items():
        size = block_size
        eb = _blocks(tok, texts, size)
        if not eb:  # under one block of held-out text (a small corpus): score shorter blocks
            size = 256
            eb = _blocks(tok, texts, size)
        if eb:
            evals[name] = Dataset.from_dict({"input_ids": eb, "labels": eb})
        print(f"DAPT eval set {name!r}: {len(eb)} blocks of {size} tokens")
    steps = math.ceil(epochs * max(1, math.ceil(math.ceil(len(blocks) / BATCH) / ACCUM)))
    eval_kw = {"eval_strategy": "steps", "eval_steps": max(1, steps // 5)} if evals else {}

    trainer = Trainer(
        model=model,
        args=_args(
            out_dir,
            lr or DEFAULT_LR[method],
            epochs,
            batch=BATCH,
            accum=ACCUM,
            save_strategy="steps",
            save_steps=100,  # a long DAPT run loses at most 100 steps if it is interrupted
            save_total_limit=1,
            **eval_kw,
        ),
        train_dataset=ds,
        eval_dataset=evals or None,
        data_collator=default_data_collator,
        callbacks=[_OnSave(on_save), _StopOnNonFinite()],
    )
    info = {"method": method, "base": base_model, "init": base_model}
    trainer.train(resume_from_checkpoint=_resume_from(out_dir, info))
    _save(trainer, tok, out_dir, method, base_model)  # kept in fp32: SFT continues from it
    return out_dir


def encode_chat(tok, ex: dict, max_len: int) -> dict | None:
    """Tokenise with the model's chat template; mask the prompt so only the answer is learned."""
    messages = [
        {"role": "system", "content": ex["system"]},
        {"role": "user", "content": ex["user"]},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        messages + [{"role": "assistant", "content": ex["answer"]}], tokenize=False
    )
    assert full.startswith(prompt), (
        "chat template is not prefix-stable; build the prompt differently"
    )
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    if len(p) + len(a) > max_len:
        return None
    return {
        "input_ids": p + a,
        "attention_mask": [1] * (len(p) + len(a)),
        "labels": [-100] * len(p) + a,
    }


def sft(
    model_path: str,
    train_file: str,
    val_file: str,
    out_dir: str,
    epochs: float = 2,
    method: str = "full",
    lr: float | None = None,
    max_len: int = 4096,
    base_name: str | None = None,
    on_save=None,
) -> str:
    """`model_path` is the model to start from (the DAPT folder or a hub name); `base_name`
    is the original hub model, recorded so `eval --backend base` compares like with like."""
    _safe_attention()
    tok, model = _load(model_path, method)

    def load(path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        enc = [e for e in (encode_chat(tok, r, max_len) for r in rows) if e]
        print(f"{path}: {len(enc)}/{len(rows)} examples")
        return Dataset.from_list(enc)

    trainer = Trainer(
        model=model,
        args=_args(
            out_dir,
            lr or DEFAULT_LR[method],
            epochs,
            batch=BATCH,
            accum=ACCUM,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,  # the best epoch and the latest (to resume from)
            load_best_model_at_end=True,  # later epochs may overfit: keep the best one
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        ),
        train_dataset=load(train_file),
        eval_dataset=load(val_file),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        callbacks=[_OnSave(on_save), _StopOnNonFinite()],
    )
    info = {"method": method, "base": base_name or model_path, "init": model_path}
    trainer.train(resume_from_checkpoint=_resume_from(out_dir, info))
    _save(trainer, tok, out_dir, method, model_path, save_dtype=torch.bfloat16)  # for serving
    return out_dir


class HFChat:
    """Greedy chat inference for a base or fine-tuned Hugging Face model."""

    def __init__(self, model_path: str, dtype: torch.dtype | None = None):
        """`dtype` defaults to bf16 on a GPU and fp32 on a CPU (fastest there); bf16 on a CPU
        halves the memory (a 1.5B model: ~3 GB instead of ~6 GB) at some cost in speed."""
        self.tok = AutoTokenizer.from_pretrained(model_path)
        dtype = dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    @torch.no_grad()
    def complete(self, system: str, user: str, max_new_tokens: int = 300) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"].to(self.model.device)
        # Plain greedy decoding. Models ship sampling defaults in generation_config.json
        # (Qwen2.5-Instruct: temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1);
        # the repetition penalty would still apply in greedy mode and discourage copying
        # figures from the excerpts, so every one of them is switched off here.
        out = self.model.generate(
            ids,
            attention_mask=enc["attention_mask"].to(self.model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        return self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

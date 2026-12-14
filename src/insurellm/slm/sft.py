"""Supervised fine-tuning (instruction tuning) of the SLM, plus chat inference.

Chat template (special tokens are single tokens in our tokenizer):
    <|bos|><|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>{answer}<|end|><|eos|>
Loss is computed on the answer tokens only; the prompt is context, not something to imitate.
"""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from insurellm.slm.train import (
    device_setup,
    load_checkpoint,
    lr_at,
    make_optimizer,
    save_checkpoint,
)


def prompt_text(system: str, user: str) -> str:
    return f"<|bos|><|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>"


def encode_example(tok: Tokenizer, ex: dict, max_len: int) -> tuple[list[int], list[int]] | None:
    p = tok.encode(prompt_text(ex["system"], ex["user"])).ids
    a = tok.encode(ex["answer"] + "<|end|><|eos|>").ids
    ids, labels = p + a, [-100] * len(p) + a
    if len(ids) > max_len + 1:
        return None  # too long for the context window; dropped (counted by the caller)
    return ids[:-1], labels[1:]  # inputs and next-token targets


@dataclass
class SFTConfig:
    init_from: str  # continued-pretraining checkpoint
    train_file: str
    val_file: str
    out_dir: str
    epochs: int = 3
    batch_size: int = 16
    lr: float = 5e-5
    min_lr: float = 5e-6
    warmup_steps: int = 50
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seed: int = 0


def _batches(examples, batch_size, pad_id, device, shuffle, rng):
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [examples[j] for j in order[i : i + batch_size]]
        width = max(len(x) for x, _ in chunk)
        x = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        y = torch.full((len(chunk), width), -100, dtype=torch.long)
        for r, (ids, labels) in enumerate(chunk):
            x[r, : len(ids)] = torch.tensor(ids)
            y[r, : len(labels)] = torch.tensor(labels)
        yield x.to(device), y.to(device)


def sft(cfg: SFTConfig, tok: Tokenizer, on_save=None) -> Path:
    """Returns the best checkpoint (lowest validation loss), which may be an earlier epoch."""
    device, ctx = device_setup()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path, best_path = out / "ckpt.pt", out / "best.pt"  # latest (to resume) and best
    resume = ckpt_path.exists()
    model, ckpt = load_checkpoint(ckpt_path if resume else cfg.init_from, device)
    max_len = model.config.max_seq_len

    def load(path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        enc = [encode_example(tok, r, max_len) for r in rows]
        kept = [e for e in enc if e is not None]
        print(f"{path}: {len(kept)}/{len(rows)} examples fit in {max_len} tokens")
        return kept

    train_ex, val_ex = load(cfg.train_file), load(cfg.val_file)
    pad_id = tok.token_to_id("<|pad|>")
    steps_per_epoch = math.ceil(len(train_ex) / cfg.batch_size)
    steps = cfg.epochs * steps_per_epoch
    optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay, device)
    start_epoch, best_val = 0, math.inf
    if resume:  # continue after the last finished epoch (Modal preemption, timeout)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_val = ckpt["epoch"], ckpt["best_val"]
        print(f"resumed after epoch {start_epoch}")

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, cfg.epochs):
        rng = random.Random(cfg.seed + epoch)  # the same order per epoch, even after a resume
        for x, y in _batches(train_ex, cfg.batch_size, pad_id, device, True, rng):
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step, cfg.warmup_steps, steps, cfg.lr, cfg.min_lr)
            with ctx:
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step % 20 == 0:
                print({"epoch": epoch, "step": step, "loss": round(loss.item(), 4)}, flush=True)
            step += 1

        model.eval()
        with torch.no_grad(), ctx:
            losses = [
                model(x, y)[1].item()
                for x, y in _batches(val_ex, cfg.batch_size, pad_id, device, False, rng)
            ]
        model.train()
        val = sum(losses) / len(losses) if losses else math.inf
        print({"epoch": epoch, "val_loss": round(val, 4)}, flush=True)
        state = {"epoch": epoch + 1, "best_val": min(val, best_val)}
        if val <= best_val:  # keep the best epoch: later ones may overfit
            best_val = val
            save_checkpoint(best_path, model, optimizer, step, cfg, **state)
        save_checkpoint(ckpt_path, model, optimizer, step, cfg, **state)
        if on_save:
            on_save()
    return best_path


class SLMChat:
    """Loads an SFT checkpoint and answers (system, user) prompts."""

    def __init__(self, ckpt_path: str, tok: Tokenizer):
        self.device, self.ctx = device_setup()
        self.model, _ = load_checkpoint(ckpt_path, self.device)
        self.model.eval()
        self.tok = tok
        self.stop = (tok.token_to_id("<|end|>"), tok.token_to_id("<|eos|>"))

    def complete(self, system: str, user: str, max_new_tokens: int = 256) -> str:
        ids = self.tok.encode(prompt_text(system, user)).ids
        room = self.model.config.max_seq_len - max_new_tokens
        if len(ids) > room:
            raise ValueError(f"prompt is {len(ids)} tokens; the SLM has room for {room}")
        x = torch.tensor([ids], device=self.device)
        with self.ctx:
            out = self.model.generate(x, max_new_tokens, temperature=0.0, stop_ids=self.stop)
        new = [t for t in out[0, len(ids) :].tolist() if t not in self.stop]
        return self.tok.decode(new).strip()

"""Pretraining loop for the SLM. The same loop does both stages:

- pretrain: from scratch on general English (FineWeb-Edu), ~2.5B tokens
- cpt (continued pretraining): start from the pretrain checkpoint, train on a mixture of   insurance text and general text (replay, so the model doesn't forget English)
"""

import json
import math
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from insurellm.config import PRESETS, SLMConfig
from insurellm.slm.model import SLM


@dataclass
class TrainConfig:
    out_dir: str
    train_data: dict[str, float]  # .bin path -> sampling weight
    val_data: dict[str, float] = field(default_factory=dict)
    preset: str = "100m"
    init_from: str | None = None  # checkpoint to start from (weights only)
    seq_len: int = 2048
    micro_batch: int = 16
    grad_accum: int = 16  # 16 x 16 x 2048 = 524k tokens per optimizer step
    max_steps: int = 4800  # 4800 x 524k = 2.5B tokens
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 20
    save_interval: int = 500
    compile: bool = True
    seed: int = 0


def _to_device(x: torch.Tensor, y: torch.Tensor, device: str):
    if device == "cuda":
        return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to(
            "cuda", non_blocking=True
        )
    return x, y


class MixtureLoader:
    """Random windows of seq_len+1 tokens, the source of each row picked by weight. Used for
    mixtures (CPT), where repeating the small domain corpus is the point."""

    def __init__(self, sources: dict[str, float], seq_len: int, batch: int, device: str, seed):
        self.arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in sources]
        w = np.array(list(sources.values()), dtype=float)
        self.weights = w / w.sum()
        self.seq_len, self.batch, self.device = seq_len, batch, device
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        """Back to the first window: validation sees the same windows at every evaluation."""
        self.rng = np.random.default_rng(self.seed)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for s in self.rng.choice(len(self.arrays), size=self.batch, p=self.weights):
            a = self.arrays[s]
            i = self.rng.integers(0, len(a) - self.seq_len - 1)
            rows.append(torch.from_numpy(a[i : i + self.seq_len + 1].astype(np.int64)))
        batch = torch.stack(rows)
        return _to_device(batch[:, :-1], batch[:, 1:], self.device)


class EpochLoader:
    """Every token once per pass: the file is cut into non-overlapping windows, which are
    visited in a shuffled order. Random windows (MixtureLoader) would leave ~37% of a
    single-pass corpus unseen and repeat ~26% of it. `start_window` resumes mid-pass."""

    def __init__(self, path: str, seq_len: int, batch: int, device: str, seed: int, start_window=0):
        self.a = np.memmap(path, dtype=np.uint16, mode="r")
        self.T, self.batch, self.device = seq_len, batch, device
        n_windows = (len(self.a) - 1) // seq_len
        if n_windows < 1:
            raise ValueError(f"{path} holds {len(self.a)} tokens, fewer than seq_len + 1")
        self.order = np.random.default_rng(seed).permutation(n_windows)
        self.pos = start_window  # = steps_done * grad_accum * micro_batch when resuming

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for _ in range(self.batch):
            i = int(self.order[self.pos % len(self.order)]) * self.T
            rows.append(torch.from_numpy(self.a[i : i + self.T + 1].astype(np.int64)))
            self.pos += 1
        batch = torch.stack(rows)
        return _to_device(batch[:, :-1], batch[:, 1:], self.device)


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, device: str):
    """No weight decay on norms (1-D params); fused AdamW kernel on GPU."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda")


def lr_at(step: int, warmup: int, max_steps: int, lr: float, min_lr: float) -> float:
    """Linear warmup, then cosine decay to min_lr."""
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (lr - min_lr)


def device_setup() -> tuple[str, torch.autocast]:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return "cuda", torch.autocast("cuda", dtype=torch.bfloat16)
    return "cpu", torch.autocast("cpu", enabled=False)


def check_tokenizer(ckpt: dict, path) -> None:
    """Refuse a checkpoint trained with a different tokenizer than the one on disk."""
    from insurellm.data_prep import tokenizer_fingerprint

    want, have = ckpt.get("tokenizer_sha"), tokenizer_fingerprint()
    if want and have and want != have:
        raise ValueError(
            f"{path} was trained with tokenizer {want}, but tokenizer.json is now {have}. "
            "Every token id differs; retrain from `pretrain`, or restore the old tokenizer."
        )


def load_checkpoint(path: str | Path, device: str) -> tuple[SLM, dict]:
    # weights_only: tensors and plain Python values only, never pickled code
    ckpt = torch.load(path, map_location=device, weights_only=True)
    check_tokenizer(ckpt, path)
    model = SLM(SLMConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def save_checkpoint(
    path: Path, model: SLM, optimizer, step: int, cfg, keep_previous: bool = False, **extra
) -> None:
    from insurellm.data_prep import tokenizer_fingerprint

    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "model_config": asdict(model.config),
            "train_config": asdict(cfg),
            "tokenizer_sha": tokenizer_fingerprint(),
            **extra,  # e.g. SFT stores its epoch and best validation loss
        },
        tmp,
    )
    if keep_previous and path.exists():  # the last good checkpoint survives as *.prev.pt
        prev = path.with_name(f"{path.stem}.prev{path.suffix}")
        shutil.copy2(path, prev.with_suffix(".copying"))
        os.replace(prev.with_suffix(".copying"), prev)
    os.replace(tmp, path)  # never leave a half-written checkpoint


@torch.no_grad()
def evaluate(model, loaders: dict[str, MixtureLoader], batches: int, ctx) -> dict[str, float]:
    model.eval()
    out = {}
    for name, loader in loaders.items():
        loader.reset()  # the same windows every time, so the numbers are comparable
        losses = []
        for _ in range(batches):
            x, y = loader.next()
            with ctx:
                losses.append(model(x, y)[1].item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def _log(out: Path, record: dict) -> None:
    with open(out / "log.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


def train(cfg: TrainConfig, on_save: Callable[[], None] | None = None) -> Path:
    device, ctx = device_setup()
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"

    start_step = 0
    if ckpt_path.exists():  # resume an interrupted run (Modal preemption, timeout)
        model, ckpt = load_checkpoint(ckpt_path, device)
        if not cfg.init_from and SLMConfig(**ckpt["model_config"]) != PRESETS[cfg.preset]:
            raise ValueError(f"{ckpt_path} is a different model size; delete {out} to start over")
        optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay, device)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"resumed from step {start_step}")
    else:
        if cfg.init_from:
            model, _ = load_checkpoint(cfg.init_from, device)
        else:
            model = SLM(PRESETS[cfg.preset]).to(device)
        optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay, device)
    assert cfg.seq_len <= model.config.max_seq_len
    print(f"parameters: {model.num_params() / 1e6:.1f}M on {device}")

    fwd = torch.compile(model) if cfg.compile and device == "cuda" else model
    if len(cfg.train_data) == 1:  # pretraining: each token once, resuming where it stopped
        (path,) = cfg.train_data
        done = start_step * cfg.grad_accum * cfg.micro_batch
        train_loader = EpochLoader(path, cfg.seq_len, cfg.micro_batch, device, cfg.seed, done)
    else:  # a weighted mixture; reseeded on resume, so it doesn't replay the same batches
        seed = [cfg.seed, start_step]
        train_loader = MixtureLoader(cfg.train_data, cfg.seq_len, cfg.micro_batch, device, seed)
    val_loaders = {
        Path(p).stem: MixtureLoader({p: 1.0}, cfg.seq_len, cfg.micro_batch, device, cfg.seed + 1)
        for p in cfg.val_data
    }
    tokens_per_step = cfg.micro_batch * cfg.grad_accum * cfg.seq_len

    t0, last_log = time.time(), start_step - 1
    for step in range(start_step, cfg.max_steps):
        lr = lr_at(step, cfg.warmup_steps, cfg.max_steps, cfg.lr, cfg.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_acc = torch.zeros((), device=device)  # stays on the GPU: no sync per micro-step
        for _ in range(cfg.grad_accum):
            x, y = train_loader.next()
            with ctx:
                _, loss = fwd(x, y)
            (loss / cfg.grad_accum).backward()
            loss_acc += loss.detach() / cfg.grad_accum
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        log_now = step % 10 == 0
        save_now = (step + 1) % cfg.save_interval == 0 or step == cfg.max_steps - 1
        if log_now or save_now:  # the only GPU-to-CPU syncs: logging and saving steps
            loss_val, norm_val = loss_acc.item(), grad_norm.item()
            if not (math.isfinite(loss_val) and math.isfinite(norm_val)):
                raise FloatingPointError(
                    f"step {step}: loss={loss_val}, grad_norm={norm_val}. Nothing was saved; "
                    "lower the learning rate or check the data, then rerun to resume from "
                    "the last good checkpoint."
                )
        if log_now:
            dt, t0 = time.time() - t0, time.time()
            rec = {
                "step": step,
                "loss": round(loss_val, 4),
                "lr": lr,
                "grad_norm": round(norm_val, 3),
                "tok_per_s": int(tokens_per_step * (step - last_log) / dt),
            }
            last_log = step
            print(rec, flush=True)
            _log(out, rec)
        if val_loaders and (step % cfg.eval_interval == 0 or step == cfg.max_steps - 1):
            rec = {"step": step, "val": evaluate(model, val_loaders, cfg.eval_batches, ctx)}
            print(rec, flush=True)
            _log(out, rec)
        if save_now:
            save_checkpoint(ckpt_path, model, optimizer, step + 1, cfg, keep_previous=True)
            if on_save:
                on_save()  # e.g. commit the Modal Volume
    return ckpt_path

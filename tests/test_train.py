import pickle
from dataclasses import asdict

import numpy as np
import pytest
import torch

import insurellm.slm.train as tr
from insurellm.config import PRESETS
from insurellm.slm.model import SLM


class _Smuggled:
    """Stands in for any object a pickle could carry; loading one can run arbitrary code."""


def test_checkpoints_load_without_unpickling_objects(tmp_path):
    model = SLM(PRESETS["tiny"])
    path = tmp_path / "ckpt.pt"
    ckpt = {"model": model.state_dict(), "model_config": asdict(model.config), "x": _Smuggled()}
    torch.save(ckpt, path)
    with pytest.raises(pickle.UnpicklingError):
        tr.load_checkpoint(path, "cpu")


def _bin(path, n=20_001, vocab=500, seed=0) -> str:
    np.random.default_rng(seed).integers(0, vocab, n, dtype=np.uint16).tofile(path)
    return str(path)


def _cfg(tmp_path, data, **kw):
    base = dict(
        out_dir=str(tmp_path / "run"),
        train_data=data,
        preset="tiny",
        seq_len=32,
        micro_batch=2,
        grad_accum=2,
        max_steps=4,
        warmup_steps=1,
        eval_interval=100,
        save_interval=2,
        compile=False,
    )
    return tr.TrainConfig(**{**base, **kw})


def test_epoch_loader_uses_every_token_once_and_resumes(tmp_path):
    p = tmp_path / "x.bin"
    np.arange(10_001, dtype=np.uint16).tofile(p)
    loader = tr.EpochLoader(str(p), seq_len=100, batch=4, device="cpu", seed=0)
    seen = np.zeros(10_001, int)
    for _ in range(25):  # 100 windows = one full pass
        x, y = loader.next()
        assert torch.equal(y[:, :-1], x[:, 1:])
        for row in y:
            seen[row.numpy()] += 1
    assert (seen[1:] == 1).all()
    resumed = tr.EpochLoader(str(p), 100, 4, "cpu", 0, start_window=40)
    fresh = tr.EpochLoader(str(p), 100, 4, "cpu", 0)
    for _ in range(10):
        fresh.next()
    assert torch.equal(resumed.next()[0], fresh.next()[0])


def test_validation_windows_repeat_after_reset(tmp_path):
    loader = tr.MixtureLoader({_bin(tmp_path / "v.bin"): 1.0}, 64, 2, "cpu", seed=1)
    first = loader.next()[0]
    loader.next()
    loader.reset()
    assert torch.equal(loader.next()[0], first)


def test_train_resumes_and_keeps_the_previous_checkpoint(tmp_path):
    data = {_bin(tmp_path / "t.bin"): 1.0}
    tr.train(_cfg(tmp_path, data))
    run = tmp_path / "run"
    assert (run / "ckpt.pt").exists() and (run / "ckpt.prev.pt").exists()
    assert torch.load(run / "ckpt.pt", weights_only=True)["step"] == 4
    tr.train(_cfg(tmp_path, data, max_steps=6))  # resumes at step 4
    assert torch.load(run / "ckpt.pt", weights_only=True)["step"] == 6
    assert torch.load(run / "ckpt.prev.pt", weights_only=True)["step"] == 4


def test_mixture_training_runs(tmp_path):
    data = {_bin(tmp_path / "a.bin", seed=1): 0.5, _bin(tmp_path / "b.bin", seed=2): 0.5}
    tr.train(
        _cfg(tmp_path, data, val_data={_bin(tmp_path / "v.bin", seed=3): 1.0}, eval_interval=2)
    )
    assert (tmp_path / "run" / "ckpt.pt").exists()


def test_a_non_finite_loss_stops_the_run_without_saving(tmp_path, monkeypatch):
    class Exploding(SLM):
        def forward(self, idx, targets=None):
            logits, loss = super().forward(idx, targets)
            return logits, loss * float("nan")

    monkeypatch.setattr(tr, "SLM", Exploding)
    with pytest.raises(FloatingPointError):
        tr.train(_cfg(tmp_path, {_bin(tmp_path / "t.bin"): 1.0}))
    assert not (tmp_path / "run" / "ckpt.pt").exists()

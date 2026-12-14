import math

import torch

from insurellm.config import PRESETS
from insurellm.slm.model import SLM, apply_rope, rope_tables


def test_100m_preset_has_100_1m_parameters_with_tied_embeddings():
    model = SLM(PRESETS["100m"])
    assert model.num_params() == 100_092_672
    assert model.lm_head.weight is model.tok_emb.weight


def test_untrained_loss_is_about_ln_vocab():
    torch.manual_seed(0)
    model = SLM(PRESETS["tiny"])
    x = torch.randint(0, 32000, (2, 32))
    _, loss = model(x, torch.randint(0, 32000, (2, 32)))
    loss.backward()
    assert abs(loss.item() - math.log(32000)) < 0.2


def test_rope_score_depends_only_on_distance():
    hd = 64
    cos, sin = rope_tables(hd, 128, 10000.0)
    q, k = torch.randn(hd), torch.randn(hd)

    def rot(v, pos):
        seq = torch.zeros(1, 1, pos + 1, hd)
        seq[0, 0, pos] = v
        return apply_rope(seq, cos, sin)[0, 0, pos]

    near = torch.dot(rot(q, 10), rot(k, 7))
    far = torch.dot(rot(q, 90), rot(k, 87))
    assert torch.allclose(near, far, atol=1e-4)

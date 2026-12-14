"""A ~100M-parameter Llama-style decoder, written from scratch.

Components (and why): RMSNorm (cheaper than LayerNorm, same quality), rotary position embeddings (no learned position table, extrapolates better), SwiGLU MLP (better than GELU at equal parameters), grouped-query attention (smaller KV cache at inference), tied input and output embeddings
(saves 24.6M parameters - a quarter of this model).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from insurellm.config import SLMConfig


def rope_tables(head_dim: int, seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len).float(), inv_freq)  # (T, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim). Rotates pairs (x1, x2) by a position-dependent angle."""
    t, half = x.shape[-2], x.shape[-1] // 2
    cos, sin = cos[:t].to(x.dtype), sin[:t].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, c: SLMConfig):
        super().__init__()
        self.n_head, self.n_kv, self.hd = c.n_head, c.n_kv_head, c.d_model // c.n_head
        self.wq = nn.Linear(c.d_model, c.n_head * self.hd, bias=False)
        self.wk = nn.Linear(c.d_model, c.n_kv_head * self.hd, bias=False)
        self.wv = nn.Linear(c.d_model, c.n_kv_head * self.hd, bias=False)
        self.wo = nn.Linear(c.n_head * self.hd, c.d_model, bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_head, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.n_kv != self.n_head:
            rep = self.n_head // self.n_kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # FlashAttention on GPU
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


class SwiGLU(nn.Module):
    def __init__(self, c: SLMConfig):
        super().__init__()
        self.w1 = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.w3 = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.w2 = nn.Linear(c.ffn_hidden, c.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c: SLMConfig):
        super().__init__()
        self.attn_norm, self.mlp_norm = (
            nn.RMSNorm(c.d_model, eps=1e-6),
            nn.RMSNorm(c.d_model, eps=1e-6),
        )
        self.attn, self.mlp = Attention(c), SwiGLU(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)  # pre-norm residual blocks
        return x + self.mlp(self.mlp_norm(x))


class SLM(nn.Module):
    def __init__(self, c: SLMConfig):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = nn.RMSNorm(c.d_model, eps=1e-6)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        cos, sin = rope_tables(c.d_model // c.n_head, c.max_seq_len, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init)
        # GPT-2 trick: scale down the projections that write into the residual stream so its
        # variance doesn't grow with depth.
        for name, p in self.named_parameters():
            if name.endswith(("wo.weight", "w2.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied weights counted once

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm(x)
        if targets is None:  # inference: only the last position is needed
            return self.lm_head(x[:, [-1], :]), None
        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
        )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=256, temperature=0.0, top_p=0.9, stop_ids=()):
        """Plain sampling loop. No KV cache: at 100M parameters it isn't worth the code."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.config.max_seq_len :])
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                p_sorted, i_sorted = probs.sort(descending=True)
                p_sorted[p_sorted.cumsum(-1) - p_sorted > top_p] = 0  # nucleus sampling
                nxt = i_sorted.gather(-1, torch.multinomial(p_sorted / p_sorted.sum(), 1))
            idx = torch.cat([idx, nxt], dim=1)
            if idx.size(0) == 1 and nxt.item() in stop_ids:  # early stop for single-prompt chat
                break
        return idx

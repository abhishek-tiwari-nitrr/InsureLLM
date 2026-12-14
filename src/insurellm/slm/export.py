"""Export an SLM checkpoint as a standard Hugging Face Llama folder.

The SLM is architecturally a Llama (RMSNorm, rotary embeddings in the rotate-half layout, SwiGLU, grouped-query attention, tied embeddings, no biases), so its weights load into `LlamaForCausalLM` unchanged: the logits match exactly. 
The exported folder loads in transformers (with a KV cache), and the architecture is the Llama one that serving engines such as vLLM support; test a server with it before relying on it. llama.cpp's GGUF converter must be taught this custom tokenizer before it will convert the folder.
"""

import json
from pathlib import Path

from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from insurellm.config import TOKENIZER_PATH
from insurellm.slm.train import load_checkpoint

# Reproduces slm/sft.py's prompt_text() token for token.
CHAT_TEMPLATE = (
    "<|bos|>{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>"
    "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def export_llama(ckpt_path: str, out_dir: str) -> None:
    slm, _ = load_checkpoint(ckpt_path, "cpu")  # also checks the tokenizer matches
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER_PATH),
        bos_token="<|bos|>",
        eos_token="<|end|>",
        pad_token="<|pad|>",
        unk_token="<|unk|>",
        model_max_length=slm.config.max_seq_len,  # so pipelines truncate to the context
    )
    tok.chat_template = CHAT_TEMPLATE
    end, eos = tok.convert_tokens_to_ids(["<|end|>", "<|eos|>"])
    c = slm.config
    cfg = LlamaConfig(
        vocab_size=c.vocab_size,
        hidden_size=c.d_model,
        intermediate_size=c.ffn_hidden,
        num_hidden_layers=c.n_layer,
        num_attention_heads=c.n_head,
        num_key_value_heads=c.n_kv_head,
        max_position_embeddings=c.max_seq_len,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta},  # transformers 5
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=[end, eos],  # generation stops on either
    )
    hf = LlamaForCausalLM(cfg)
    sd = {"model.embed_tokens.weight": slm.tok_emb.weight, "model.norm.weight": slm.norm.weight}
    for i, b in enumerate(slm.blocks):
        p = f"model.layers.{i}."
        sd |= {
            p + "self_attn.q_proj.weight": b.attn.wq.weight,
            p + "self_attn.k_proj.weight": b.attn.wk.weight,
            p + "self_attn.v_proj.weight": b.attn.wv.weight,
            p + "self_attn.o_proj.weight": b.attn.wo.weight,
            p + "mlp.gate_proj.weight": b.mlp.w1.weight,
            p + "mlp.up_proj.weight": b.mlp.w3.weight,
            p + "mlp.down_proj.weight": b.mlp.w2.weight,
            p + "input_layernorm.weight": b.attn_norm.weight,
            p + "post_attention_layernorm.weight": b.mlp_norm.weight,
        }
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied to embed_tokens
    if missing or unexpected:
        raise RuntimeError(f"weight mapping failed: missing={missing} unexpected={unexpected}")
    hf.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    # transformers 5 records the class as "TokenizersBackend", which transformers 4 can't
    # load. "PreTrainedTokenizerFast" is the same generic tokenizer in both versions.
    meta_path = Path(out_dir) / "tokenizer_config.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["tokenizer_class"] = "PreTrainedTokenizerFast"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

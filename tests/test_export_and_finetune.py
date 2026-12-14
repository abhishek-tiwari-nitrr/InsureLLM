import json

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    TrainingArguments,
    default_data_collator,
)

import insurellm.finetune as ft
import insurellm.slm.export as ex
from insurellm.config import SLMConfig
from insurellm.slm.model import SLM
from insurellm.slm.train import TrainConfig, make_optimizer, save_checkpoint

CHATML = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content']"
    " + '<|im_end|>' + '\\n' }}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def test_exported_llama_matches_the_slm(tmp_path, monkeypatch, tiny_tokenizer):
    _, tok_path = tiny_tokenizer
    monkeypatch.setattr(ex, "TOKENIZER_PATH", tok_path)
    torch.manual_seed(0)
    cfg = SLMConfig(
        vocab_size=1000,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        ffn_hidden=128,
        max_seq_len=128,
    )
    slm = SLM(cfg).eval()
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, slm, make_optimizer(slm, 1e-3, 0.0, "cpu"), 0, TrainConfig("x", {}))
    ex.export_llama(str(ckpt), str(tmp_path / "hf"))

    hf = AutoModelForCausalLM.from_pretrained(tmp_path / "hf").eval()
    x = torch.randint(0, 1000, (1, 40))
    with torch.no_grad():
        diff = (slm(x, targets=torch.zeros_like(x))[0] - hf(x).logits).abs().max().item()
        assert diff < 1e-4
        # Greedy decoding agrees too (transformers uses a KV cache; the SLM recomputes).
        # transformers stops at <|end|> or <|eos|>; the SLM is run without stop tokens.
        theirs = hf.generate(x[:, :10], max_new_tokens=15, do_sample=False)[0, 10:]
        ours = slm.generate(x[:, :10], 15)[0, 10:]
    assert len(theirs) > 0 and torch.equal(ours[: len(theirs)], theirs)
    assert set(hf.generation_config.eos_token_id) == {6, 2}  # <|end|> and <|eos|>
    tok = AutoTokenizer.from_pretrained(tmp_path / "hf")
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert text == "<|bos|><|system|>s<|end|><|user|>q<|end|><|assistant|>"
    assert tok.model_max_length == 128  # the SLM's context, not transformers' 1e30 default
    meta = json.loads((tmp_path / "hf" / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert meta["tokenizer_class"] == "PreTrainedTokenizerFast"  # transformers 4 can load it


def _tiny_chat_model(path, tiny_tokenizer):
    raw, _ = tiny_tokenizer
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|end|>", pad_token="<|pad|>")
    tok.chat_template = CHATML
    cfg = LlamaConfig(
        vocab_size=1000,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(cfg)
    model.generation_config.repetition_penalty = 1.1  # what Qwen2.5-Instruct ships with
    model.save_pretrained(path)
    tok.save_pretrained(path)


def test_hfchat_switches_off_shipped_sampling_defaults(tmp_path, monkeypatch, tiny_tokenizer):
    _tiny_chat_model(tmp_path, tiny_tokenizer)
    chat = ft.HFChat(str(tmp_path))
    seen = {}
    real = chat.model.generate

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(chat.model, "generate", spy)
    chat.complete("system", "Question: co-payment?", max_new_tokens=3)
    assert seen["do_sample"] is False and seen["repetition_penalty"] == 1.0


def test_warmup_is_a_share_of_the_run(tmp_path):
    args = TrainingArguments(output_dir=str(tmp_path), report_to=[], **ft._warmup(0.05))
    assert args.get_warmup_steps(8) == 1  # a tiny DAPT run still warms up, then trains
    assert args.get_warmup_steps(2000) == 100


def test_dapt_labels_keep_end_of_document_when_pad_is_eos(tiny_tokenizer):
    raw, _ = tiny_tokenizer
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|eos|>", pad_token="<|eos|>")
    blocks = ft._blocks(tok, ["co-payment of 5% applies", "the free look period is 15 days"] * 4, 8)
    batch = default_data_collator([{"input_ids": b, "labels": b} for b in blocks])
    assert (batch["labels"] == tok.eos_token_id).any()  # the old collator turned these into -100
    assert (batch["labels"] != -100).all()


def test_encode_chat_trains_on_the_answer_only(tmp_path, tiny_tokenizer):
    _tiny_chat_model(tmp_path, tiny_tokenizer)
    tok = AutoTokenizer.from_pretrained(tmp_path)
    enc = ft.encode_chat(tok, {"system": "S", "user": "Q", "answer": "A 5% co-payment."}, 512)
    learned = tok.decode([t for t in enc["labels"] if t != -100])
    assert learned.startswith("A 5% co-payment.") and "<|im_start|>" not in learned


def test_training_stops_at_the_first_non_finite_gradient_norm():
    from types import SimpleNamespace

    import pytest

    guard, state = ft._StopOnNonFinite(), SimpleNamespace(global_step=10)
    guard.on_log(None, state, None, logs={"loss": 1.2, "grad_norm": 15.9})  # healthy: no stop
    guard.on_log(None, state, None, logs={"eval_loss": 0.5})  # no gradient norm logged
    for bad in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="non-finite gradient norm"):
            guard.on_log(None, state, None, logs={"loss": 0.0, "grad_norm": bad})

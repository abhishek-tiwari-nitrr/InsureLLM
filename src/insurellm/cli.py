"""insurellm <command>. Run locally, or on Modal GPUs through modal_app.py (same functions)."""

import argparse
import json
import os

from insurellm.config import CORPUS_DIR, HOME, RUNS_DIR

SLM_PRETRAIN = RUNS_DIR / "slm_pretrain"
SLM_CPT = RUNS_DIR / "slm_cpt"
SLM_SFT = RUNS_DIR / "slm_sft"
SLM_HF = RUNS_DIR / "slm_hf"  # the SLM exported as a standard Llama folder (slm-export)
HF_DAPT = RUNS_DIR / "hf_dapt"
HF_SFT = RUNS_DIR / "hf_sft"
SFT_DIR = HOME / "sft"
# The first N FineWeb-Edu documents are held out to measure forgetting; DAPT replay skips them.
GENERAL_EVAL_DOCS = 200


def cmd_prepare(a, on_save=None):
    from insurellm.data_prep import prepare

    prepare(
        general_tokens=a.general_tokens,
        tokenizer_docs=a.tokenizer_docs,
        tokenizer=a.tokenizer,
        split_digits=a.split_digits,
        force_tokenizer=a.force_tokenizer,
    )


def cmd_fetch(a, on_save=None):
    """Download every source into data/pdfs on this machine (some sites block cloud IPs)."""
    from insurellm.data_prep import LOCAL_PDF_DIR, download_pdfs

    paths = download_pdfs(dest=LOCAL_PDF_DIR)
    print(f"{len(paths)} PDFs in {LOCAL_PDF_DIR}")


def cmd_push(a, on_save=None):
    from insurellm.data_prep import read_sources
    from insurellm.hub import push

    folder = HF_SFT if a.track == "hf" else SLM_HF
    report_file = HOME / f"eval_{a.track}.json"
    report = json.loads(report_file.read_text()) if report_file.exists() else None
    push(folder, a.track, a.repo_id, read_sources(), report, a.public, a.license)


def cmd_pretrain(a, on_save=None):
    from insurellm.slm.train import TrainConfig, train

    cfg = TrainConfig(
        out_dir=str(SLM_PRETRAIN),
        train_data={str(CORPUS_DIR / "general_train.bin"): 1.0},
        val_data={
            str(CORPUS_DIR / "general_val.bin"): 1.0,
            str(CORPUS_DIR / "insurance_val.bin"): 1.0,
        },
        preset=a.preset,
        seq_len=a.seq_len,
        micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,
        max_steps=a.max_steps,
        warmup_steps=min(500, a.max_steps // 10),
    )
    train(cfg, on_save)


def cmd_cpt(a, on_save=None):
    """Continued pretraining on insurance text mixed with general replay. The number of steps
    is derived from the insurance corpus size so it's seen about `epochs` times."""
    from insurellm.slm.train import TrainConfig, train

    ins = CORPUS_DIR / "insurance_train.bin"
    ins_tokens = os.path.getsize(ins) // 2
    tokens_per_step = a.micro_batch * a.grad_accum * a.seq_len
    steps = max(1, round(a.epochs * ins_tokens / (tokens_per_step * a.insurance_weight)))
    passes = steps * tokens_per_step * a.insurance_weight / ins_tokens
    print(f"insurance corpus {ins_tokens:,} tokens -> {steps} steps, {passes:.1f} passes")
    if steps < 20:
        print(
            "note: so little domain text gives very few steps; add documents "
            "(docs/design-decisions.md, A2)"
        )
    cfg = TrainConfig(
        out_dir=str(SLM_CPT),
        init_from=str(SLM_PRETRAIN / "ckpt.pt"),
        train_data={
            str(ins): a.insurance_weight,
            str(CORPUS_DIR / "general_train.bin"): 1 - a.insurance_weight,
        },
        val_data={
            str(CORPUS_DIR / "general_val.bin"): 1.0,
            str(CORPUS_DIR / "insurance_val.bin"): 1.0,
        },
        seq_len=a.seq_len,
        micro_batch=a.micro_batch,
        grad_accum=a.grad_accum,
        max_steps=steps,
        lr=3e-4,
        min_lr=3e-5,
        warmup_steps=max(1, steps // 20),
        eval_interval=max(1, steps // 10),
        save_interval=max(1, steps // 5),
    )
    train(cfg, on_save)


def cmd_sft_data(a, on_save=None):
    import random

    from insurellm.data_prep import load_chunks
    from insurellm.evaluate import load_eval
    from insurellm.sft_data import build_examples, drop_contaminated, generate_qa, split_and_write

    chunks = load_chunks()
    # Training pages only, for the questions and the distractors alike: held-out pages must
    # stay unseen, or the domain perplexity measured on them after SFT is inflated.
    pool = [
        i for i, c in enumerate(chunks) if c.get("split", "insurance_train") == "insurance_train"
    ]
    idx = sorted(random.Random(0).sample(pool, min(a.chunks, len(pool))))
    sample = [chunks[i] for i in idx]
    qas = generate_qa(
        sample,
        a.per_chunk,
        a.teacher,
        workers=a.workers,
        cache_path=SFT_DIR / "teacher_cache.jsonl",
    )
    for qa in qas:  # map back to the global chunk index
        qa["chunk"] = idx[qa["chunk"]]
    qas = drop_contaminated(qas, [e["question"] for e in load_eval()])
    split_and_write(build_examples(qas, chunks, distractor_pool=pool), SFT_DIR)


def cmd_slm_sft(a, on_save=None):
    from insurellm.data_prep import load_tokenizer
    from insurellm.slm.sft import SFTConfig, sft

    cfg = SFTConfig(
        init_from=str(SLM_CPT / "ckpt.pt"),
        train_file=str(SFT_DIR / "sft_train.jsonl"),
        val_file=str(SFT_DIR / "sft_val.jsonl"),
        out_dir=str(SLM_SFT),
        epochs=a.epochs,
    )
    sft(cfg, load_tokenizer(), on_save)


def cmd_slm_export(a, on_save=None):
    from insurellm.slm.export import export_llama

    src = a.checkpoint or str(SLM_SFT / "best.pt")
    export_llama(src, str(SLM_HF))
    print(f"exported {src} -> {SLM_HF} (a Hugging Face Llama folder)")


def cmd_hf_dapt(a, on_save=None):
    from itertools import islice

    from insurellm.data_prep import general_texts, load_pages
    from insurellm.finetune import dapt

    ins = [p["text"] for p in load_pages("insurance_train")]
    target, general, chars = sum(map(len, ins)) * a.replay_ratio, [], 0
    for t in general_texts(skip_docs=GENERAL_EVAL_DOCS):  # replay against forgetting
        if chars >= target:
            break
        general.append(t)
        chars += len(t)
    evals = {  # scored during training: domain loss should fall, general loss stay flat
        "insurance": [p["text"] for p in load_pages("insurance_val")],
        "general": list(islice(general_texts(), GENERAL_EVAL_DOCS)),
    }
    dapt(
        a.base,
        ins,
        general,
        str(HF_DAPT),
        epochs=a.epochs,
        method=a.method,
        lr=a.lr,
        eval_texts=evals,
        on_save=on_save,
    )


def cmd_hf_sft(a, on_save=None):
    from insurellm.finetune import read_run_info, sft

    start = a.base
    if (HF_DAPT / "config.json").exists() and not a.skip_dapt:
        dapt_base = read_run_info(HF_DAPT).get("base")
        if dapt_base is None:
            print(f"warning: can't tell which base model {HF_DAPT} came from; using it anyway")
        elif dapt_base != a.base:
            raise SystemExit(
                f"{HF_DAPT} was trained from {dapt_base}, but --base is {a.base}. Pass "
                f"--base {dapt_base}, pass --skip-dapt, or delete {HF_DAPT}."
            )
        start = str(HF_DAPT)
    sft(
        start,
        str(SFT_DIR / "sft_train.jsonl"),
        str(SFT_DIR / "sft_val.jsonl"),
        str(HF_SFT),
        epochs=a.epochs,
        method=a.method,
        lr=a.lr,
        base_name=a.base,
        on_save=on_save,
    )


def _llm(backend: str, base: str | None = None):
    if backend == "slm":
        from insurellm.data_prep import load_tokenizer
        from insurellm.slm.sft import SLMChat

        return SLMChat(str(SLM_SFT / "best.pt"), load_tokenizer()), 3  # 2k context: 3 excerpts
    from insurellm.finetune import DEFAULT_BASE, HFChat, read_run_info

    if backend == "hf":
        return HFChat(str(HF_SFT)), 5
    # The baseline is the model that was fine-tuned, unless --base names another one.
    return HFChat(base or read_run_info(HF_SFT).get("base") or DEFAULT_BASE), 5


def cmd_ask(a, on_save=None):
    from insurellm.rag import Retriever, answer

    llm, k = _llm(a.backend, a.base)
    print(json.dumps(answer(llm, a.question, None if a.no_rag else Retriever(), k), indent=2))


def cmd_eval(a, on_save=None):
    from insurellm.evaluate import qa_eval
    from insurellm.rag import Retriever

    llm, k = _llm(a.backend, a.base)
    retriever = Retriever()
    report = {
        "backend": a.backend,
        "rag": qa_eval(llm, retriever, k),
        "closed_book": qa_eval(llm, None, k),
    }
    names = ("insurance_val", "general_val")
    if a.backend == "slm":
        from insurellm.evaluate import slm_bits_per_byte, slm_perplexity

        bins = {n: str(CORPUS_DIR / f"{n}.bin") for n in names}
        report["perplexity"] = {n: slm_perplexity(llm.model, b) for n, b in bins.items()}
        report["bits_per_byte"] = {
            n: slm_bits_per_byte(llm.model, llm.tok, b) for n, b in bins.items()
        }
    else:
        from itertools import islice

        from insurellm.data_prep import general_texts, load_pages
        from insurellm.evaluate import hf_bits_per_byte, hf_perplexity

        texts = {
            "insurance_val": [p["text"] for p in load_pages("insurance_val")],
            "general_val": list(islice(general_texts(), GENERAL_EVAL_DOCS)),
        }
        report["perplexity"] = {n: hf_perplexity(llm.model, llm.tok, t) for n, t in texts.items()}
        report["bits_per_byte"] = {
            n: hf_bits_per_byte(llm.model, llm.tok, t) for n, t in texts.items()
        }
    out = HOME / f"eval_{a.backend}.json"
    out.write_text(json.dumps(report, indent=2))
    print(
        {
            k2: v["keyword_recall"] if isinstance(v, dict) and "keyword_recall" in v else v
            for k2, v in report.items()
        }
    )
    print(f"full report: {out}")


def parser() -> argparse.ArgumentParser:
    from insurellm.finetune import DEFAULT_BASE
    from insurellm.sft_data import DEFAULT_TEACHER

    p = argparse.ArgumentParser(prog="insurellm")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("fetch", help="download the PDFs in sources.txt into data/pdfs (local)")
    s.set_defaults(func=cmd_fetch)

    s = sub.add_parser("push", help="upload a trained model to the Hugging Face Hub")
    s.add_argument("--track", default="hf", choices=["hf", "slm"], help="slm needs slm-export")
    s.add_argument("--repo-id", default=None, help="default: <your HF user>/insurellm-<model>")
    s.add_argument("--public", action="store_true", help="default: a private repository")
    s.add_argument("--license", default=None, help="default: the base model's, if known")
    s.set_defaults(func=cmd_push)

    s = sub.add_parser("prepare", help="download PDFs, general corpus, train tokenizer, tokenize")
    s.add_argument("--general-tokens", type=int, default=2_500_000_000)
    s.add_argument("--tokenizer-docs", type=int, default=300_000)
    s.add_argument("--tokenizer", default="bpe", choices=["bpe", "unigram", "wordpiece"])
    s.add_argument(
        "--split-digits", action="store_true", help="one token per digit (recommended for finance)"
    )
    s.add_argument(
        "--force-tokenizer",
        action="store_true",
        help="retrain an existing tokenizer (makes existing SLM checkpoints unusable)",
    )
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("pretrain", help="SLM stage 1: pretrain from scratch on general text")
    s.add_argument("--preset", default="100m", choices=["100m", "tiny"])
    s.add_argument("--max-steps", type=int, default=4800)
    s.add_argument("--seq-len", type=int, default=2048)
    s.add_argument("--micro-batch", type=int, default=16)
    s.add_argument("--grad-accum", type=int, default=16)
    s.set_defaults(func=cmd_pretrain)

    s = sub.add_parser("cpt", help="SLM stage 2: continued pretraining on insurance + replay")
    s.add_argument("--epochs", type=float, default=4)
    s.add_argument("--insurance-weight", type=float, default=0.5)
    s.add_argument("--seq-len", type=int, default=2048)
    s.add_argument("--micro-batch", type=int, default=16)
    s.add_argument("--grad-accum", type=int, default=4)
    s.set_defaults(func=cmd_cpt)

    s = sub.add_parser("sft-data", help="generate instruction data with a teacher model")
    s.add_argument("--chunks", type=int, default=400)
    s.add_argument("--per-chunk", type=int, default=3)
    s.add_argument(
        "--teacher",
        default=None,
        help=f"model name; default: LLM_MODEL with LLM_BASE_URL, else {DEFAULT_TEACHER}",
    )
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(func=cmd_sft_data)

    s = sub.add_parser("slm-sft", help="SLM stage 3: instruction tuning")
    s.add_argument("--epochs", type=int, default=3)
    s.set_defaults(func=cmd_slm_sft)

    s = sub.add_parser("slm-export", help="export the SLM as a Hugging Face Llama folder")
    s.add_argument("--checkpoint", default=None, help="default: runs/slm_sft/best.pt")
    s.set_defaults(func=cmd_slm_export)

    s = sub.add_parser("hf-dapt", help="open LLM stage 1: domain pretraining (full, LoRA or QLoRA)")
    s.add_argument("--base", default=DEFAULT_BASE)
    s.add_argument("--epochs", type=float, default=2)
    s.add_argument(
        "--replay-ratio", type=float, default=1.0, help="general text per insurance char"
    )
    s.add_argument("--method", default="full", choices=["full", "lora", "qlora"])
    s.add_argument("--lr", type=float, default=None, help="default: 1e-5 full, 2e-4 lora/qlora")
    s.set_defaults(func=cmd_hf_dapt)

    s = sub.add_parser("hf-sft", help="open LLM stage 2: instruction tuning (full, LoRA or QLoRA)")
    s.add_argument("--base", default=DEFAULT_BASE)
    s.add_argument("--epochs", type=float, default=2)
    s.add_argument("--skip-dapt", action="store_true", help="fine-tune the base model directly")
    s.add_argument("--method", default="full", choices=["full", "lora", "qlora"])
    s.add_argument("--lr", type=float, default=None, help="default: 1e-5 full, 2e-4 lora/qlora")
    s.set_defaults(func=cmd_hf_sft)

    s = sub.add_parser("ask", help="answer one question")
    s.add_argument("question")
    s.add_argument("--backend", default="slm", choices=["slm", "hf", "base"])
    s.add_argument("--base", default=None, help="for --backend base: default is the tuned model's")
    s.add_argument("--no-rag", action="store_true")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("eval", help="QA (with/without RAG), perplexity and bits per byte")
    s.add_argument("--backend", default="slm", choices=["slm", "hf", "base"])
    s.add_argument("--base", default=None, help="for --backend base: default is the tuned model's")
    s.set_defaults(func=cmd_eval)
    return p


def main() -> None:
    args = parser().parse_args()
    args.func(args)

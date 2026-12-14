"""Run every stage on Modal. All outputs live on one Volume (/vol), so stages hand off to
each other and a restarted container resumes from its last checkpoint.

    modal run modal_app.py::prepare
    modal run modal_app.py::pretrain
    modal run modal_app.py::cpt
    modal run modal_app.py::sft_data          # needs the `llm` Modal secret (the teacher)
    modal run modal_app.py::slm_sft
    modal run modal_app.py::slm_export        # SLM -> Hugging Face Llama folder
    modal run modal_app.py::hf_dapt
    modal run modal_app.py::hf_sft
    modal run modal_app.py::evaluate --backend slm
    modal run modal_app.py::ask --question "What is the co-payment?" --backend hf
    modal run modal_app.py::push_to_hub       # needs the `huggingface` Modal secret (HF_TOKEN)

Long runs: add --detach so the job survives closing your terminal.
Modal looks up every function's secrets at startup, so create both secrets (`llm` and
`huggingface`) before the first run; a placeholder value is fine until the stage needs it.
The `llm` secret holds LLM_BASE_URL, LLM_API_KEY and LLM_MODEL for an OpenAI-style provider
(e.g. Mesh), or ANTHROPIC_API_KEY for Anthropic's API.

Spending: each function's timeout caps one run. With the Track B caps below, every stage
together costs at most about $17 at Modal's list prices (H100 ~$3.95/h, L4 ~$0.80/h), even if
each one runs into its limit; typical runs take a fraction of that. A stage stopped by its
timeout resumes from its last checkpoint when you run it again. The Track A stages (prepare
with the full general corpus, pretrain, cpt, slm_sft, slm_export, evaluate) together cost at
most about $21 even if each one runs into its limit.
"""

from types import SimpleNamespace

import modal

app = modal.App("insurellm")
volume = modal.Volume.from_name("insurellm", create_if_missing=True)
VOL = "/vol"

# Exact versions from uv.lock (Python 3.11), so the cloud runs what was tested locally.
# Update both together: `uv lock --upgrade`, then copy the new versions here.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.14.0",  # CUDA build from PyPI
        "transformers==5.17.0",
        "huggingface-hub==1.33.0",  # model download and push_to_hub
        "accelerate==1.15.0",
        "peft==0.21.0",  # LoRA / QLoRA adapters
        "bitsandbytes==0.50.2",  # 4-bit weights for QLoRA
        "datasets==5.0.1",
        "tokenizers==0.23.2",
        "sentence-transformers==6.1.0",
        "pymupdf==1.28.2",
        "anthropic==1.8.0",
        "httpx==0.28.1",  # OpenAI-style teacher endpoints (sft_data)
        "pydantic==2.13.5",
        "numpy==2.4.6",
    )
    .env(
        {
            "INSURELLM_HOME": f"{VOL}/artifacts",
            "INSURELLM_DATA": "/root/data",
            "HF_HOME": f"{VOL}/hf",
        }
    )
    .add_local_dir("data", "/root/data")
    .add_local_python_source("insurellm")
)

GPU = "H100"
HOUR = 60 * 60


def _run(command: str, cuda: bool = False, **kwargs) -> None:
    """Build the same argparse namespace the CLI would, with CLI defaults filled in.
    GPU functions pass cuda=True: if torch can't see the GPU, stop now instead of letting
    the stage fall back to the CPU and bill the GPU until the timeout."""
    if cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"{command}: torch {torch.__version__} sees no CUDA GPU")
    from insurellm import cli

    p = cli.parser()
    defaults = vars(p.parse_args([command] + (["x"] if command == "ask" else [])))
    args = SimpleNamespace(**{**defaults, **{k: v for k, v in kwargs.items() if v is not None}})
    args.func(args, on_save=volume.commit)
    volume.commit()


# 16 cores + 64 GiB ~ $1.30/h. Track B's small corpus takes minutes. The token files are
# rewritten from the start on every run (no resume), so Track A's 2.5B-token file must be
# written within one run's limit.
@app.function(image=image, volumes={VOL: volume}, cpu=16, memory=65536, timeout=3 * HOUR)
def prepare(
    general_tokens: int = 2_500_000_000,
    tokenizer: str = "bpe",
    split_digits: bool = False,
    force_tokenizer: bool = False,
):
    _run(
        "prepare",
        general_tokens=general_tokens,
        tokenizer=tokenizer,
        split_digits=split_digits,
        force_tokenizer=force_tokenizer,
    )


# Track A only (~2 h on an H100).
@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=3 * HOUR)
def pretrain(max_steps: int = 4800, preset: str = "100m"):
    _run("pretrain", cuda=True, max_steps=max_steps, preset=preset)


# Track A: minutes on the 18-document corpus; 30 minutes caps a stuck run at about $2.
@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=HOUR // 2)
def cpt(epochs: float = 4.0):
    _run("cpt", cuda=True, epochs=epochs)


@app.function(
    image=image,
    volumes={VOL: volume},
    timeout=4 * HOUR,  # waits on the teacher's API; the container itself costs ~1 cent an hour
    secrets=[modal.Secret.from_name("llm")],  # the teacher LLM's address, key and model
)
def sft_data(chunks: int = 400, per_chunk: int = 3, teacher: str = ""):
    _run("sft-data", chunks=chunks, per_chunk=per_chunk, teacher=teacher or None)


# Track A: minutes for a 100M model; 30 minutes caps a stuck run at about $2.
@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=HOUR // 2)
def slm_sft(epochs: int = 3):
    _run("slm-sft", cuda=True, epochs=epochs)


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=16384, timeout=HOUR)
def slm_export():
    _run("slm-export")


# Track B on an H100: dapt typically 10-30 min (cap $3.95), sft 15-40 min (cap ~$5.90).
@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=HOUR)
def hf_dapt(base: str = "Qwen/Qwen2.5-1.5B-Instruct", epochs: float = 2.0, method: str = "full"):
    _run("hf-dapt", cuda=True, base=base, epochs=epochs, method=method)


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=HOUR + HOUR // 2)
def hf_sft(
    base: str = "Qwen/Qwen2.5-1.5B-Instruct",
    epochs: float = 2.0,
    skip_dapt: bool = False,
    method: str = "full",
):
    _run("hf-sft", cuda=True, base=base, epochs=epochs, skip_dapt=skip_dapt, method=method)


@app.function(image=image, volumes={VOL: volume}, gpu="L4", timeout=HOUR)
def evaluate(backend: str = "slm", base: str = ""):
    _run("eval", cuda=True, backend=backend, base=base or None)


@app.function(image=image, volumes={VOL: volume}, gpu="L4", timeout=30 * 60)
def ask(question: str, backend: str = "slm", no_rag: bool = False, base: str = ""):
    _run("ask", cuda=True, question=question, backend=backend, no_rag=no_rag, base=base or None)


@app.function(
    image=image,
    volumes={VOL: volume},
    cpu=2,
    memory=8192,
    timeout=HOUR,
    secrets=[modal.Secret.from_name("huggingface")],  # HF_TOKEN with write access
)
def push_to_hub(repo_id: str = "", track: str = "hf", public: bool = False, license: str = ""):
    """Upload runs/hf_sft (track hf) or runs/slm_hf (track slm, after slm_export) with a model
    card. Private unless --public; repo_id defaults to <your HF user>/insurellm-<model>."""
    _run("push", repo_id=repo_id or None, track=track, public=public, license=license or None)

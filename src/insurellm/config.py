"""Model and path configuration. Every path lives under INSURELLM_HOME (a Modal Volume in
the cloud, ./artifacts locally), so the same code runs in both places."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("INSURELLM_HOME", PROJECT_ROOT / "artifacts"))
DATA_DIR = Path(os.environ.get("INSURELLM_DATA", PROJECT_ROOT / "data"))  # sources, eval set

RAW_PDF_DIR = HOME / "raw_pdfs"
CORPUS_DIR = HOME / "corpus"  # insurance pages, chunks, token .bin files
TOKENIZER_PATH = HOME / "tokenizer" / "tokenizer.json"
RUNS_DIR = HOME / "runs"  # checkpoints


@dataclass
class SLMConfig:
    """Llama-style decoder. The "100m" preset has ~100.1M parameters (embedding tied)."""

    vocab_size: int = 32000
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4  # grouped-query attention: 3 query heads share each K/V head
    d_model: int = 768
    ffn_hidden: int = 2048  # SwiGLU hidden size
    max_seq_len: int = 2048
    rope_theta: float = 10000.0


PRESETS = {
    "100m": SLMConfig(),
    # For a quick CPU smoke run of the whole pipeline.
    "tiny": SLMConfig(
        n_layer=2, n_head=4, n_kv_head=2, d_model=128, ffn_hidden=384, max_seq_len=512
    ),
}

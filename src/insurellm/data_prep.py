"""Corpus preparation.

1. Download insurance PDFs listed in data/sources.txt and extract text per page.
2. Chunk the pages (for RAG and for synthetic SFT data).
3. Stream a general English corpus (FineWeb-Edu) - the SLM must learn English first.
4. Train a byte-level BPE tokenizer on both (once: later runs reuse it, see `prepare`).
5. Tokenize everything into flat uint16 .bin files that the trainer memory-maps.
"""

import hashlib
import json
import random
import urllib.request
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np
import pymupdf
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from insurellm.config import CORPUS_DIR, DATA_DIR, RAW_PDF_DIR, TOKENIZER_PATH

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|unk|>",  # only Unigram and WordPiece need an unknown token; byte-level BPE never uses it
]
TOKENIZERS = ("bpe", "unigram", "wordpiece")
GENERAL_DATASET = ("HuggingFaceFW/fineweb-edu", "sample-10BT")
TOKENIZER_META = TOKENIZER_PATH.parent / "tokenizer_meta.json"
# PDFs saved here are used instead of downloading, and every PDF here is used even if
# sources.txt doesn't list it. Some sites block cloud IPs: `insurellm fetch` fills this folder
# from your own machine, and Modal ships the folder with the code.
LOCAL_PDF_DIR = DATA_DIR / "pdfs"


# 1. Insurance documents


def read_sources(sources_file: Path = DATA_DIR / "sources.txt") -> list[tuple[str, str]]:
    """(name, url) for every line of sources.txt that isn't blank or a comment."""
    rows = []
    for line in sources_file.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, url = line.split(maxsplit=1)
            rows.append((name, url))
    return rows


def download_pdfs(
    sources_file: Path = DATA_DIR / "sources.txt", dest: Path | None = None
) -> list[Path]:
    """Every source as a local PDF: a copy in LOCAL_PDF_DIR if there is one, else downloaded
    into `dest` (default: the run's raw_pdfs folder). Then any other PDF in LOCAL_PDF_DIR."""
    dest = dest or RAW_PDF_DIR
    paths = []
    for name, url in read_sources(sources_file):
        own = LOCAL_PDF_DIR / f"{name}.pdf"
        path = own if own.exists() else dest / f"{name}.pdf"
        if not path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
            except OSError as e:  # HTTP errors, timeouts, DNS failures
                raise RuntimeError(
                    f"{name}: could not download {url} ({e}). Run `insurellm fetch` on your "
                    f"own machine, or save the PDF as data/pdfs/{name}.pdf, then run again."
                ) from e
            # e.g. an HTML error page served with status 200. Readers accept the PDF header
            # anywhere in the first 1,024 bytes, so this check does too.
            if b"%PDF" not in data[:1024]:
                raise ValueError(f"{name}: {url} did not return a PDF (starts {data[:20]!r})")
            dest.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(path)  # a half-finished download never looks like a finished PDF
        paths.append(path)
    listed = {p.stem for p in paths}
    paths += [p for p in sorted(LOCAL_PDF_DIR.glob("*.pdf")) if p.stem not in listed]
    return paths


def extract_pages(pdf_paths: list[Path]) -> list[dict]:
    """PyMuPDF clips text to each page's crop box (pypdf doesn't, which breaks some PDFs)."""
    pages = []
    for path in pdf_paths:
        kept = 0
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                text = " ".join(page.get_text().split())
                if len(text.split()) >= 30:  # skip covers, blank pages
                    pages.append({"doc": path.stem, "page": i, "text": text})
                    kept += 1
            total = doc.page_count
        print(f"{path.stem}: {kept}/{total} pages with text")
        if kept == 0:
            print(
                f"WARNING: {path.stem} has no extractable text; it is probably scanned (needs OCR)"
            )
    return pages


def chunk_pages(pages: list[dict], words: int = 200, overlap: int = 40) -> list[dict]:
    chunks = []
    for p in pages:
        w = p["text"].split()
        for start in range(0, max(len(w) - overlap, 1), words - overlap):
            chunk = {"doc": p["doc"], "page": p["page"], "text": " ".join(w[start : start + words])}
            if "split" in p:  # lets sft-data use training pages only
                chunk["split"] = p["split"]
            chunks.append(chunk)
    return chunks


# 2. General corpus


def general_texts(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(*GENERAL_DATASET, split="train", streaming=True)
    for i, row in enumerate(ds):
        if i >= skip_docs:
            yield row["text"]


# 3. Tokenizer


def train_tokenizer(
    texts: Iterator[str], vocab_size: int = 32000, kind: str = "bpe", split_digits: bool = False
) -> Tokenizer:
    """Train a tokenizer of the given kind. All three share the byte-level pre-tokenizer, so
    any text (₹, Hindi, emoji) can be encoded and decoded back exactly. `split_digits` makes
    every digit its own token, so nearby amounts (40000, 40001) are split the same way."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if kind == "bpe":  # GPT-2 / Llama 3 / Qwen: merge the most frequent pair, repeat
        tok = Tokenizer(models.BPE())
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=alphabet,
            min_frequency=2,
        )
        decoder = decoders.ByteLevel()
    elif kind == "unigram":  # T5 / SentencePiece: start big, prune pieces that add least
        tok = Tokenizer(models.Unigram())
        trainer = trainers.UnigramTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=alphabet,
            unk_token="<|unk|>",
        )
        decoder = decoders.ByteLevel()
    elif kind == "wordpiece":  # BERT: merge the pair that most raises the likelihood
        # "▁" can never occur in byte-level text, so it is a safe continuation marker.
        tok = Tokenizer(
            models.WordPiece(
                unk_token="<|unk|>", continuing_subword_prefix="▁", max_input_chars_per_word=1000
            )
        )
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size - 2 * len(alphabet),  # room for the byte pieces added below
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=alphabet,
            min_frequency=2,
            continuing_subword_prefix="▁",
        )
        decoder = decoders.Sequence([decoders.Replace("▁", ""), decoders.ByteLevel()])
    else:
        raise ValueError(f"unknown tokenizer {kind!r}; choose one of {TOKENIZERS}")
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.pre_tokenizer = (
        pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte_level])
        if split_digits
        else byte_level
    )
    tok.decoder = decoder
    tok.train_from_iterator(texts, trainer=trainer)
    if kind == "wordpiece":
        # WordPiece turns a whole word into <|unk|> if any piece is missing, so add every byte
        # both as a word start and as a continuation: then nothing is ever unknown.
        vocab = tok.get_vocab(with_added_tokens=False)
        for piece in [*alphabet, *("▁" + c for c in alphabet)]:
            vocab.setdefault(piece, len(vocab))
        tok.model = models.WordPiece(
            vocab, unk_token="<|unk|>", continuing_subword_prefix="▁", max_input_chars_per_word=1000
        )
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(TOKENIZER_PATH))
    meta = {"kind": kind, "vocab_size": vocab_size, "split_digits": split_digits}
    TOKENIZER_META.write_text(json.dumps(meta))
    return tok


def load_tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def tokenizer_fingerprint() -> str | None:
    """Short hash of tokenizer.json. Checkpoints store it, so a model is never paired with a
    tokenizer it was not trained with (every token id would mean something else)."""
    if not TOKENIZER_PATH.exists():
        return None
    return hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()[:16]


# 4. Token files


def write_bin(
    texts: Iterator[str],
    tok: Tokenizer,
    out: Path,
    max_tokens: int | None = None,
    batch: int = 1000,
) -> int:
    """Concatenate documents as <|bos|> doc <|eos|> into one flat uint16 array on disk."""
    bos, eos = tok.token_to_id("<|bos|>"), tok.token_to_id("<|eos|>")
    out.parent.mkdir(parents=True, exist_ok=True)
    written, buf = 0, []
    with open(out, "wb") as f:

        def flush():
            nonlocal written
            for enc in tok.encode_batch(buf):
                ids = np.array([bos, *enc.ids, eos], dtype=np.uint16)
                f.write(ids.tobytes())
                written += len(ids)
            buf.clear()

        for text in texts:
            buf.append(text)
            if len(buf) == batch:
                flush()
                if max_tokens and written >= max_tokens:
                    break
        if buf:
            flush()
    return written


def prepare(
    general_tokens: int = 2_500_000_000,
    general_val_docs: int = 5000,
    tokenizer_docs: int = 300_000,
    vocab_size: int = 32000,
    tokenizer: str = "bpe",
    split_digits: bool = False,
    force_tokenizer: bool = False,
) -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    pages = extract_pages(download_pdfs())
    rng = random.Random(0)
    rng.shuffle(pages)
    n_val = max(1, len(pages) // 10)
    splits = {"insurance_val": pages[:n_val], "insurance_train": pages[n_val:]}
    with open(CORPUS_DIR / "pages.jsonl", "w") as f:
        for split, rows in splits.items():
            for p in rows:
                f.write(json.dumps({**p, "split": split}) + "\n")
    split_of = {(p["doc"], p["page"]): s for s, rows in splits.items() for p in rows}
    with open(CORPUS_DIR / "chunks.jsonl", "w") as f:
        for c in chunk_pages([{**p, "split": split_of[(p["doc"], p["page"])]} for p in pages]):
            f.write(json.dumps(c) + "\n")
    print(f"insurance: {len(pages)} pages ({n_val} held out)")

    # The tokenizer is trained once. Retraining changes every token id, which silently breaks
    # every SLM checkpoint trained so far, so it takes an explicit --force-tokenizer.
    wanted = {"kind": tokenizer, "vocab_size": vocab_size, "split_digits": split_digits}
    if TOKENIZER_PATH.exists() and not force_tokenizer:
        have = json.loads(TOKENIZER_META.read_text()) if TOKENIZER_META.exists() else None
        if have is not None and have != wanted:
            raise SystemExit(
                f"{TOKENIZER_PATH} was trained with {have}, but this run asks for {wanted}. "
                "Pass the same options, or --force-tokenizer to retrain (old SLM checkpoints "
                "then become unusable)."
            )
        tok = load_tokenizer()
        print(f"tokenizer: reusing {TOKENIZER_PATH} ({tok.get_vocab_size():,} tokens)")
        if have is None:  # written by v0.1.0, which kept no record of its options
            print("  (no tokenizer_meta.json, so the options can't be checked against this run)")
    else:
        # General text plus the insurance text repeated 5x, so domain words ("co-payment",
        # "IRDAI", "sum insured") get their own tokens. The general validation documents
        # are skipped, so not even the tokenizer has seen them.
        def tokenizer_texts():
            yield from islice(general_texts(skip_docs=general_val_docs), tokenizer_docs)
            for _ in range(5):
                yield from (p["text"] for p in splits["insurance_train"])

        tok = train_tokenizer(tokenizer_texts(), vocab_size, tokenizer, split_digits)
        print(f"tokenizer: {tokenizer}, {tok.get_vocab_size():,} tokens")

    for split, rows in splits.items():
        n = write_bin((p["text"] for p in rows), tok, CORPUS_DIR / f"{split}.bin")
        print(f"{split}: {n:,} tokens")
    # Exactly the first `general_val_docs` documents are held out, and training starts right
    # after them, so the two sets can never overlap, however short the documents are.
    n = write_bin(islice(general_texts(), general_val_docs), tok, CORPUS_DIR / "general_val.bin")
    print(f"general_val: {n:,} tokens")
    n = write_bin(
        general_texts(skip_docs=general_val_docs),
        tok,
        CORPUS_DIR / "general_train.bin",
        max_tokens=general_tokens,
    )
    print(f"general_train: {n:,} tokens")


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in (CORPUS_DIR / "chunks.jsonl").read_text().splitlines()]


def load_pages(split: str) -> list[dict]:
    rows = [json.loads(line) for line in (CORPUS_DIR / "pages.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == split]

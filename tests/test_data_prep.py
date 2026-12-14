import io

import pytest

import insurellm.data_prep as dp


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_download_refuses_an_html_page(monkeypatch, tmp_path):
    sources = tmp_path / "sources.txt"
    sources.write_text("# name url\ngood https://x.in/a.pdf\nbad https://x.in/b.pdf\n")
    served = {"https://x.in/a.pdf": b"\n%PDF-1.7 body", "https://x.in/b.pdf": b"<html>404</html>"}
    monkeypatch.setattr(dp, "RAW_PDF_DIR", tmp_path / "raw")
    monkeypatch.setattr(dp, "LOCAL_PDF_DIR", tmp_path / "pdfs")
    monkeypatch.setattr(
        dp.urllib.request, "urlopen", lambda req, timeout: _Response(served[req.full_url])
    )
    with pytest.raises(ValueError, match="did not return a PDF"):
        dp.download_pdfs(sources)
    assert (tmp_path / "raw/good.pdf").exists()  # a header after a newline is still a PDF
    assert not list((tmp_path / "raw").glob("bad*"))  # nothing left that looks downloaded


def test_download_prefers_local_copies_and_adds_unlisted_local_pdfs(monkeypatch, tmp_path):
    local = tmp_path / "pdfs"
    local.mkdir()
    (local / "listed.pdf").write_bytes(b"%PDF local")
    (local / "extra.pdf").write_bytes(b"%PDF extra")
    sources = tmp_path / "sources.txt"
    sources.write_text("listed https://x.in/a.pdf\nremote https://x.in/b.pdf\n")
    monkeypatch.setattr(dp, "RAW_PDF_DIR", tmp_path / "raw")
    monkeypatch.setattr(dp, "LOCAL_PDF_DIR", local)
    fetched = []

    def urlopen(req, timeout):
        fetched.append(req.full_url)
        return _Response(b"%PDF remote")

    monkeypatch.setattr(dp.urllib.request, "urlopen", urlopen)
    paths = dp.download_pdfs(sources)
    assert [p.stem for p in paths] == ["listed", "remote", "extra"]
    assert paths[0].parent == local and paths[1].parent == tmp_path / "raw"
    assert fetched == ["https://x.in/b.pdf"]  # the local copy was not downloaded again


def test_download_failure_says_how_to_fix_it(monkeypatch, tmp_path):
    sources = tmp_path / "sources.txt"
    sources.write_text("blocked https://x.in/a.pdf\n")
    monkeypatch.setattr(dp, "RAW_PDF_DIR", tmp_path / "raw")
    monkeypatch.setattr(dp, "LOCAL_PDF_DIR", tmp_path / "pdfs")

    def urlopen(req, timeout):
        raise dp.urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(dp.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="data/pdfs/blocked.pdf"):
        dp.download_pdfs(sources)


def test_chunk_pages_overlap_and_split_tag():
    page = {
        "doc": "d",
        "page": 1,
        "text": " ".join(f"w{i}" for i in range(360)),
        "split": "insurance_val",
    }
    chunks = dp.chunk_pages([page])
    assert [len(c["text"].split()) for c in chunks] == [200, 200]
    assert chunks[1]["text"].split()[0] == "w160"  # 40 words shared with the previous chunk
    assert {c["split"] for c in chunks} == {"insurance_val"}
    short = dp.chunk_pages([{"doc": "d", "page": 2, "text": "only a few words"}])
    assert len(short) == 1 and "split" not in short[0]


@pytest.fixture
def fake_sources(monkeypatch, tmp_path):
    """prepare() without the network: fixed pages and an endless stream of short documents.
    Returns the document indices each general_texts() call yielded, call by call."""
    monkeypatch.setattr(dp, "CORPUS_DIR", tmp_path / "corpus")
    monkeypatch.setattr(dp, "TOKENIZER_PATH", tmp_path / "tokenizer" / "tokenizer.json")
    monkeypatch.setattr(dp, "TOKENIZER_META", tmp_path / "tokenizer" / "tokenizer_meta.json")
    pages = [
        {"doc": f"doc{d}", "page": p, "text": f"page {p} of doc {d}: co-payment 5% applies " * 20}
        for d in range(2)
        for p in range(1, 11)
    ]
    monkeypatch.setattr(dp, "download_pdfs", lambda *a, **k: [])
    monkeypatch.setattr(dp, "extract_pages", lambda paths: [dict(p) for p in pages])
    calls = []

    def general_texts(skip_docs=0):
        calls.append([])
        i = skip_docs
        while True:
            calls[-1].append(i)
            yield f"general document {i}, a short one"
            i += 1

    monkeypatch.setattr(dp, "general_texts", general_texts)
    return calls


def test_prepare_keeps_validation_out_and_reuses_the_tokenizer(fake_sources):
    kw = dict(general_tokens=5_000, general_val_docs=50, tokenizer_docs=300, vocab_size=500)
    dp.prepare(**kw)
    tokenizer_docs, val_docs, train_docs = (set(c) for c in fake_sources)
    assert val_docs == set(range(50))
    assert not val_docs & train_docs  # short documents used to make these overlap
    assert not val_docs & tokenizer_docs
    assert {c["split"] for c in dp.load_chunks()} == {"insurance_train", "insurance_val"}

    sha = dp.tokenizer_fingerprint()
    dp.prepare(**kw)  # a re-run must not retrain the tokenizer
    assert dp.tokenizer_fingerprint() == sha
    with pytest.raises(SystemExit):  # different tokenizer options must be asked for explicitly
        dp.prepare(**kw, split_digits=True)
    dp.prepare(**kw, split_digits=True, force_tokenizer=True)
    assert dp.tokenizer_fingerprint() != sha


def test_split_digits_gives_one_token_per_digit(fake_sources):
    dp.prepare(
        general_tokens=5_000,
        general_val_docs=50,
        tokenizer_docs=300,
        vocab_size=500,
        split_digits=True,
        force_tokenizer=True,
    )
    tok = dp.load_tokenizer()
    pieces = [tok.decode([i]) for i in tok.encode("40001").ids]
    assert pieces == ["4", "0", "0", "0", "1"]
    text = "₹2,00,000 बीमा राशि"
    assert tok.decode(tok.encode(text).ids) == text

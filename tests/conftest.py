"""Shared test setup. Paths come from environment variables read when `insurellm.config` is
first imported, so they are set here, before any test module imports the package. Every
test runs on CPU in seconds and downloads nothing."""

import os
import random
import tempfile

os.environ["INSURELLM_HOME"] = tempfile.mkdtemp(prefix="insurellm-test-")

import pytest  # noqa: E402


def _policy_text(rng: random.Random, n: int = 400) -> list[str]:
    out = []
    for _ in range(n):
        amount = rng.choice([5000, 10000, 25000, 40000, 100000])
        out.append(
            f"The sum insured is Rs {amount:,} and a co-payment of {rng.choice([5, 10, 20])}% "
            f"applies to each claim. The waiting period for pre-existing diseases is "
            f"{rng.choice([24, 36, 48])} months, and the free look period is 15 days."
        )
    return out


@pytest.fixture(scope="session")
def tiny_tokenizer(tmp_path_factory):
    """A small BPE tokenizer trained with the project's own train_tokenizer()."""
    import insurellm.data_prep as dp

    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    old = dp.TOKENIZER_PATH, dp.TOKENIZER_META
    dp.TOKENIZER_PATH, dp.TOKENIZER_META = path, path.with_name("tokenizer_meta.json")
    try:
        tok = dp.train_tokenizer(iter(_policy_text(random.Random(0))), vocab_size=1000)
    finally:
        dp.TOKENIZER_PATH, dp.TOKENIZER_META = old
    return tok, path

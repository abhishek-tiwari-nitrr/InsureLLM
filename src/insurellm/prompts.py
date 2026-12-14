"""Prompts shared by data generation, both trainers and inference. Training and serving
must use exactly the same format, so it is defined once, here."""

REFUSAL = "INSUFFICIENT_CONTEXT"

RAG_SYSTEM = f"""You answer questions about insurance in India and other countries: policy \
wordings, regulations and official guides. You are given numbered excerpts from these documents.
Answer only from the excerpts and cite the excerpt number in square brackets, e.g. [2].
If the excerpts do not contain the answer, reply with exactly {REFUSAL}.
Quote amounts, time periods and conditions exactly as written."""

CLOSED_BOOK_SYSTEM = """You answer questions about insurance in India and other countries \
from what you know. Be concise and quote amounts and time periods exactly."""


def clean(text: str) -> str:
    """Stop user questions and document text from opening chat turns.

    Both chat formats use control strings that start with "<|" (`<|end|>`, `<|assistant|>`,
    Qwen's `<|im_start|>`). Tokenizers turn those strings into real control tokens wherever
    they appear, so a question containing "<|end|><|assistant|>" could forge a model turn.
    A zero-width space (U+200B) after "<" breaks every such string and changes nothing visible.
    """
    return text.replace("<|", "<​|")


def rag_user_prompt(question: str, excerpts: list[str]) -> str:
    body = "\n\n".join(f"[{i}] {clean(text)}" for i, text in enumerate(excerpts, start=1))
    return f"Excerpts:\n{body}\n\nQuestion: {clean(question)}"


def closed_book_user_prompt(question: str) -> str:
    return f"Question: {clean(question)}"

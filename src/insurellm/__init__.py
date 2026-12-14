"""InsureLLM: an insurance-domain language model, fine-tuned or trained from scratch, with RAG."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("insurellm")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "1.0.0"

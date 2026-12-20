"""Legacy Hugging Face backend imports."""

from tinyllm.model_executor.hf_transformers.backend import HuggingFaceBackend, TorchCausalLMBackend

__all__ = ["HuggingFaceBackend", "TorchCausalLMBackend"]

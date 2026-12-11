"""Expose the original HuggingFaceBackend name for the PyTorch backend."""

from ..torch_backend import TorchCausalLMBackend

HuggingFaceBackend = TorchCausalLMBackend

__all__ = ["HuggingFaceBackend", "TorchCausalLMBackend"]

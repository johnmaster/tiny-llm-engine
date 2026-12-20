"""Expose the original HuggingFaceBackend name for the PyTorch backend."""

from tinyllm.model_executor.torch_backend import TorchCausalLMBackend

HuggingFaceBackend = TorchCausalLMBackend

__all__ = ["HuggingFaceBackend", "TorchCausalLMBackend"]

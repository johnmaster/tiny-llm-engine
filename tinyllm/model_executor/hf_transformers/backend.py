"""Compatibility imports for the original backend module."""

from ..torch_backend import TorchCausalLMBackend

HuggingFaceBackend = TorchCausalLMBackend

__all__ = ["HuggingFaceBackend", "TorchCausalLMBackend"]

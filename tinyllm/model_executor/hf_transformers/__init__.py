"""Compatibility imports for the original backend package."""

from .backend import HuggingFaceBackend, TorchCausalLMBackend

__all__ = ["HuggingFaceBackend", "TorchCausalLMBackend"]

"""Model execution contracts and the deterministic mock backend."""

from .interfaces import BatchInput, ModelBackend
from .mock import MockBackend

__all__ = ["BatchInput", "ModelBackend", "MockBackend"]

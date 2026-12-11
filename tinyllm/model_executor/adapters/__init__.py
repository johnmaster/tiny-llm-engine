"""Architecture adapters and registration for paged attention."""

from .base import ModelAdapter
from .registry import (
    register_model_adapter,
    registered_model_adapters,
    resolve_model_adapter,
)

__all__ = [
    "ModelAdapter",
    "register_model_adapter",
    "registered_model_adapters",
    "resolve_model_adapter",
]

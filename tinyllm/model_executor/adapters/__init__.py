"""Architecture adapters and registration for paged attention."""

from tinyllm.model_executor.adapters.base import ModelAdapter
from tinyllm.model_executor.adapters.registry import (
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

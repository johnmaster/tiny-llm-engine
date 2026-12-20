"""Request data and lifecycle states shared by the engine and scheduler."""

from tinyllm.core.request import Request
from tinyllm.core.request_status import RequestStatus

__all__ = ["Request", "RequestStatus"]

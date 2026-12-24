"""Encryption support for StateLens.

HE encryption is optional. Import errors are caught gracefully.
"""

from .backend import PlaintextBackend, InferenceBackend

try:
    from .heongpu_backend import HEonGPUBackend
    HE_AVAILABLE = True
except ImportError:
    HE_AVAILABLE = False
    HEonGPUBackend = None

__all__ = ["PlaintextBackend", "InferenceBackend", "HE_AVAILABLE"]

if HE_AVAILABLE:
    __all__.append("HEonGPUBackend")

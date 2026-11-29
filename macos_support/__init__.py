"""macOS / Apple Silicon adaptations for ExMR.

All of the MPS port lives in this package. ``enable_mps_support`` patches
ExMR and its third-party libraries at runtime, so ``exmr/`` and
``third_party/`` stay unmodified.
"""

from .device import empty_cache, inference_device, resolve_device

__all__ = ["empty_cache", "enable_mps_support", "inference_device", "resolve_device"]


def enable_mps_support(*args, **kwargs):
    from .mps_patch import enable_mps_support as _enable

    return _enable(*args, **kwargs)

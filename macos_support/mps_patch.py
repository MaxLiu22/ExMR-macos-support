"""Runtime MPS patches. ExMR and ``third_party/`` stay unmodified.

``enable_mps_support()`` redirects CUDA calls onto MPS, runs the float64
math MPS cannot do on the CPU, and covers SAM 3D Body's TorchScript MHR
model (its graph calls ``.double()``).
"""

from __future__ import annotations

import functools
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .device import inference_device, resolve_device

_ENABLED = False
_SAM_PATCHED = False

_SAM_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "sam-3d-body"


def _move_tree(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        # MPS cannot hold float64. The MHR graph produces some float64 outputs;
        # the rest of SAM consumes them as float32.
        if obj.dtype == torch.float64 and device.type == "mps":
            obj = obj.to(dtype=torch.float32)
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def _find_first_device(args: tuple, kwargs: dict) -> torch.device | None:
    def _scan(obj: Any) -> torch.device | None:
        if torch.is_tensor(obj):
            return obj.device
        if isinstance(obj, (list, tuple)):
            for item in obj:
                found = _scan(item)
                if found is not None:
                    return found
        elif isinstance(obj, dict):
            for item in obj.values():
                found = _scan(item)
                if found is not None:
                    return found
        return None

    return _scan(args) or _scan(kwargs)


class CpuPinnedModule(nn.Module):
    """Keep a module on CPU when a parent ``.to("mps")`` would move it.

    SAM 3D Body's ``mhr_model.pt`` is a TorchScript graph that calls
    ``.double()``. MPS rejects float64, so the module stays on CPU and only
    the inputs and outputs cross the device.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module.to("cpu")

    def _apply(self, fn, recurse=True):
        return self

    def forward(self, *args, **kwargs):
        src = _find_first_device(args, kwargs)
        cpu = torch.device("cpu")
        out = self.module(*_move_tree(args, cpu), **_move_tree(kwargs, cpu))
        if src is not None and src.type != "cpu":
            out = _move_tree(out, src)
        return out


def _ensure_sam_on_path() -> None:
    root = str(_SAM_ROOT)
    if _SAM_ROOT.is_dir() and root not in sys.path:
        sys.path.insert(0, root)


def _patch_dinov3_hub() -> None:
    if getattr(torch.hub.load, "_exmr_local_dinov3", False):
        return
    local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov3_main")
    if not os.path.isdir(local):
        return
    orig = torch.hub.load

    def _hub_load(repo_or_dir, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov3":
            repo_or_dir = local
            kwargs["source"] = "local"
            kwargs["skip_validation"] = True
        return orig(repo_or_dir, *args, **kwargs)

    _hub_load._exmr_local_dinov3 = True
    torch.hub.load = _hub_load


def _patch_sam3d() -> None:
    global _SAM_PATCHED
    if _SAM_PATCHED:
        return
    _ensure_sam_on_path()
    _patch_dinov3_hub()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Momentum is (not )?enabled")
        from sam_3d_body.models.heads.mhr_head import MHRHead
        from sam_3d_body.models.meta_arch.sam3d_body import SAM3DBody

    orig_init = MHRHead.__init__

    @functools.wraps(orig_init)
    def _mhr_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not torch.cuda.is_available() and not isinstance(self.mhr, CpuPinnedModule):
            self.mhr = CpuPinnedModule(self.mhr)

    MHRHead.__init__ = _mhr_init

    def _get_ray_condition(self, batch):
        # Upstream builds the pixel grid on the default device and calls
        # .cuda(). Use the image's device so MPS batches stay on MPS.
        batch_size, num_person, _, height, width = batch["img"].shape
        device = batch["img"].device
        meshgrid_xy = (
            torch.stack(
                torch.meshgrid(
                    torch.arange(height, device=device),
                    torch.arange(width, device=device),
                    indexing="xy",
                ),
                dim=2,
            )[None, None, :, :, :]
            .repeat(batch_size, num_person, 1, 1, 1)
        )
        meshgrid_xy = meshgrid_xy / batch["affine_trans"][:, :, None, None, [0, 1], [0, 1]]
        meshgrid_xy = (
            meshgrid_xy
            - batch["affine_trans"][:, :, None, None, [0, 1], [2, 2]]
            / batch["affine_trans"][:, :, None, None, [0, 1], [0, 1]]
        )
        meshgrid_xy = meshgrid_xy - batch["cam_int"][:, None, None, None, [0, 1], [2, 2]]
        meshgrid_xy = meshgrid_xy / batch["cam_int"][:, None, None, None, [0, 1], [0, 1]]
        return meshgrid_xy.permute(0, 1, 4, 2, 3).to(batch["img"].dtype)

    SAM3DBody.get_ray_condition = _get_ray_condition
    _SAM_PATCHED = True


def _use_inference_device(fn):
    """Pass the platform GPU as ``device`` when the caller left the CUDA default."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = resolve_device(kwargs["device"])
        else:
            kwargs["device"] = inference_device()
        return fn(*args, **kwargs)

    return wrapped


def _patch_tensor_and_module_cuda() -> None:
    def _tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        return self.to(inference_device(), memory_format=memory_format)

    def _module_cuda(self, device=None):
        return self.to(inference_device())

    torch.Tensor.cuda = _tensor_cuda
    nn.Module.cuda = _module_cuda
    torch.cuda.empty_cache = torch.mps.empty_cache


def _patch_dataloader_pin_memory() -> None:
    from torch.utils.data import DataLoader

    orig = DataLoader.__init__

    @functools.wraps(orig)
    def _init(self, *args, **kwargs):
        # MPS has no pinned host memory. The upstream loaders pass pin_memory=True.
        if kwargs.get("pin_memory"):
            kwargs["pin_memory"] = False
        return orig(self, *args, **kwargs)

    DataLoader.__init__ = _init


def _patch_yolo_track() -> None:
    from ultralytics.engine.model import Model

    orig = Model.track

    @functools.wraps(orig)
    def _track(self, source=None, stream=False, persist=False, **kwargs):
        device = kwargs.get("device")
        if isinstance(device, str) and device.startswith("cuda"):
            kwargs["device"] = inference_device()
        return orig(self, source, stream=stream, persist=persist, **kwargs)

    Model.track = _track


def _patch_exmr_modules() -> None:
    from exmr.geometry.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle
    from exmr.geometry import smoothing
    from exmr.preprocessing.keypoints import sapiens2

    from .device import project_to_so3

    def _smooth_rotations(aa, sigma, dim=-2):
        mats = axis_angle_to_matrix(aa.unflatten(-1, (-1, 3)))
        mats = smoothing.gaussian_smooth(mats.flatten(-3), sigma, dim).unflatten(-1, mats.shape[-3:])
        return matrix_to_axis_angle(project_to_so3(mats)).flatten(-2)

    # Replace the function before exmr.model imports it by name.
    smoothing.gaussian_smooth_rotations = _smooth_rotations
    from exmr.model.exmr import ExMR
    from exmr.preprocessing.body_features import SamBodyFeatures

    prepare_hamer_import()
    from exmr.preprocessing.hand_features import HamerHandFeatures

    orig_decode = sapiens2._decode_udp

    def _decode_udp(encoded, codec):
        # The UDP correction inverts a float64 Hessian. MPS cannot build that
        # dtype, so the small heatmaps are decoded on the CPU.
        if encoded.device.type == "mps":
            return orig_decode(encoded.detach().cpu(), codec)
        return orig_decode(encoded, codec)

    sapiens2._decode_udp = _decode_udp

    HamerHandFeatures.__init__ = _use_inference_device(HamerHandFeatures.__init__)
    sapiens2.Sapiens2Keypoints.__init__ = _use_inference_device(sapiens2.Sapiens2Keypoints.__init__)

    orig_sam_init = SamBodyFeatures.__init__

    def _sam_init(self, *args, **kwargs):
        _patch_sam3d()
        return _use_inference_device(orig_sam_init)(self, *args, **kwargs)

    SamBodyFeatures.__init__ = _sam_init

    raw_from_pretrained = ExMR.from_pretrained.__func__
    ExMR.from_pretrained = classmethod(_use_inference_device(raw_from_pretrained))


def prepare_hamer_import() -> None:
    """Let HaMeR import on macOS.

    ``hamer.utils.renderer`` sets ``PYOPENGL_PLATFORM=egl`` before importing
    pyrender. macOS has no EGL. ExMR never constructs that renderer
    (``init_renderer=False``); the Darwin OpenGL platform only has to load.
    """
    if sys.platform == "darwin" and "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "darwin"


def enable_mps_support(*, force: bool = False, verbose: bool = True) -> bool:
    """Install the third-party MPS patches. No-op without MPS unless ``force``."""
    global _ENABLED
    if _ENABLED:
        return True
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if not force and not (sys.platform == "darwin" and mps and not torch.cuda.is_available()):
        return False
    _patch_tensor_and_module_cuda()
    _patch_dataloader_pin_memory()
    _patch_yolo_track()
    _patch_exmr_modules()
    _ENABLED = True
    if verbose:
        print(
            "[macos_support] MPS patches on (ExMR CUDA calls, float64 on CPU, SAM MHR on CPU)",
            flush=True,
        )
    return True

"""Inference device and the float64 math MPS cannot run.

On CUDA the helpers stay on the GPU and match the original float64 path.
Apple MPS has no float64 kernels, so that math runs on the CPU and the
result comes back in the input dtype and device.
"""

from __future__ import annotations

import sys

import torch


def inference_device() -> str:
    """GPU for this machine: CUDA, else MPS on Apple Silicon, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform == "darwin" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str | torch.device | None) -> str:
    """Use ``device``, sending CUDA requests to MPS when CUDA is absent.

    Upstream defaults are ``"cuda"``. On a Mac those mean the GPU, which is
    MPS. An explicit ``"cpu"``, or a real CUDA device, is left unchanged.
    """
    if device is None:
        return inference_device()
    text = str(device)
    if text.startswith("cuda") and not torch.cuda.is_available():
        return inference_device()
    return text


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _float64_work(tensor: torch.Tensor) -> torch.Tensor:
    """float64 copy. Cast on CPU when the tensor lives on MPS."""
    if tensor.device.type == "mps":
        # .to(cpu, float64) still casts on MPS and fails. Move first, then cast.
        return tensor.detach().cpu().double()
    return tensor.to(dtype=torch.float64)


def project_to_so3(mats: torch.Tensor) -> torch.Tensor:
    """Nearest rotation matrices to ``mats`` (..., 3, 3), via a float64 SVD.

    Same construction as ``gaussian_smooth_rotations``: flip the last column
    when the orthogonal factor has determinant -1, so the result is a
    rotation and not a reflection.
    """
    work = _float64_work(mats)
    u, _, vh = torch.linalg.svd(work)
    flip = torch.ones_like(u[..., 0, :])
    flip[..., -1] = torch.linalg.det(u @ vh).sign()
    rot = (u * flip.unsqueeze(-2)) @ vh
    return rot.to(device=mats.device, dtype=mats.dtype)


def solve_float64(matrix: torch.Tensor, rhs: torch.Tensor, eps: float) -> torch.Tensor:
    """``(matrix + eps I)^{-1} @ rhs`` in float64, returned float32 on ``matrix``'s device.

    ``matrix`` is (..., M, M) and ``rhs`` is (..., M, 1). Used by the Sapiens2
    UDP heatmap correction, which matches OpenCV's float64 inverse.
    """
    work = _float64_work(matrix)
    vec = _float64_work(rhs)
    eye = torch.eye(work.shape[-1], dtype=torch.float64, device=work.device)
    solved = (torch.linalg.inv(work + eps * eye) @ vec).squeeze(-1)
    return solved.to(device=matrix.device, dtype=torch.float32)

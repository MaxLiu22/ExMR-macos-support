"""Optional ToyXYZ / RGB MoCap foot lock, run after ExMR and before preview.

The contact schedule, floor, and root shift are the RGB MoCap Motion Correction
sources in ``macos_support/vendor/mocap``. Those sources call a compiled leg
solver that is SSE-only. On Apple Silicon the same anatomical leg step is the
Python solver shipped next to that code (``anatomical_ik.solve_legs``). Hand
locks stay off. The original ``results.pt`` is left unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path(__file__).resolve().parent / "vendor"


class _AnatomicalSolver:
    """Stand-in for the Windows ``_motion_correction`` module.

    RGB MoCap passes explicit ankle targets and anatomical axes. In that mode
    the native module restores the source pose and solves the legs only, which
    is what ``solve_legs`` does.
    """

    rgb_mocap_anatomical_version = 1

    def correct_motion(
        self,
        root_translations,
        joint_rotations,
        _root_target,
        _rotation_target,
        _full_pose_mask,
        _left_hand_mask,
        _right_hand_mask,
        _left_foot_mask,
        _right_foot_mask,
        _root_mask,
        contacts,
        parents,
        rest_offsets,
        _rest_rotations,
        _left_hand,
        _right_hand,
        _left_foot,
        _right_foot,
        contact_threshold,
        _root_margin,
        _double_ankle,
        contact_targets,
        _axes,
    ):
        from mocap.anatomical_ik import solve_legs
        from mocap.correction import fk

        parents = [int(p) for p in parents]
        offsets = np.asarray(rest_offsets, np.float64)
        rest = np.zeros_like(offsets)
        rest[0] = offsets[0]
        for joint in range(1, len(parents)):
            rest[joint] = rest[parents[joint]] + offsets[joint]
        quats = np.asarray(joint_rotations, np.float32).reshape(-1, len(parents), 4)
        roots = np.asarray(root_translations, np.float32).reshape(-1, 3)
        contacts = np.asarray(contacts, np.float32).reshape(-1, 4)
        targets = np.asarray(contact_targets, np.float32).reshape(-1, 2, 3)
        active = np.stack(
            (contacts[:, 0] > contact_threshold, contacts[:, 2] > contact_threshold),
            axis=1,
        )
        positions, world = fk(rest, roots, quats)
        local, metrics = solve_legs(rest, positions, world, roots, targets, active)
        written = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
        quats[:] = written.reshape(quats.shape).astype(np.float32)
        return metrics


def _install_solver():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import mocap.correction as correction

    correction.backend = lambda: _AnatomicalSolver()
    return correction


def _ranges_to_active(ranges, n_frames: int) -> np.ndarray:
    active = np.zeros((n_frames, 2), dtype=bool)
    for foot, intervals in enumerate(ranges[:2]):
        for start, end in intervals:
            s, e = int(start), int(end)
            if e > s:
                active[max(0, s) : min(n_frames, e), foot] = True
    return active


def _numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, np.float32)


def lock_feet(params, static_conf_logits, fps: float, smplx_path, preset: str = "normal"):
    """Lock feet on one ExMR world-frame SMPL-X take.

    ``params`` uses ExMR's axis-angle layout. Returns corrected parameters as
    float32 tensors, a ``(frames, 2)`` left/right lock mask, and the correction
    report.
    """
    correction = _install_solver()
    from mocap.correction import SoleGeometry, correct_arrays

    body_pose = _numpy(params["body_pose"])
    global_orient = _numpy(params["global_orient"])
    transl = _numpy(params["transl"])
    betas = _numpy(params["betas"])
    n_frames = body_pose.shape[0]
    logits = _numpy(static_conf_logits)
    if logits.shape != (n_frames, 6):
        raise ValueError(f"static_conf_logits must be {(n_frames, 6)}, got {logits.shape}")
    probabilities = 1.0 / (1.0 + np.exp(-logits[:, :4]))

    import smplx

    body = smplx.SMPLX(
        str(smplx_path),
        gender="neutral",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=False,
        batch_size=1,
    )
    geometry = SoleGeometry(body, betas[0].astype(np.float64))
    pose = np.concatenate(
        [global_orient[:, None, :], body_pose.reshape(n_frames, 21, 3)],
        axis=1,
    )
    quats = (
        Rotation.from_rotvec(pose.reshape(-1, 3))
        .as_quat()
        .reshape(n_frames, 22, 4)[..., [3, 0, 1, 2]]
        .astype(np.float32)
    )
    roots = (transl + geometry.rest[0].astype(np.float32)).astype(np.float32)
    probes = geometry.sample(roots, quats)[0].astype(np.float32)
    out_roots = np.empty_like(roots)
    out_quats = np.empty_like(quats)
    _, _, report = correct_arrays(
        geometry.rest[:22],
        roots,
        quats,
        probes,
        probabilities.astype(np.float32),
        fps=float(fps),
        preset=preset,
        output=(out_roots, out_quats),
        foot_enabled=True,
    )
    corrected_pose = (
        Rotation.from_quat(out_quats[..., [1, 2, 3, 0]].reshape(-1, 4))
        .as_rotvec()
        .reshape(n_frames, 22, 3)
        .astype(np.float32)
    )
    corrected = {
        "global_orient": torch.from_numpy(corrected_pose[:, 0]),
        "body_pose": torch.from_numpy(corrected_pose[:, 1:].reshape(n_frames, 63)),
        "transl": torch.from_numpy((out_roots - geometry.rest[0].astype(np.float32)).astype(np.float32)),
        "betas": torch.from_numpy(np.repeat(betas[:1], n_frames, axis=0)),
        "left_hand_pose": params["left_hand_pose"].detach().float().cpu()
        if torch.is_tensor(params["left_hand_pose"])
        else torch.from_numpy(_numpy(params["left_hand_pose"])),
        "right_hand_pose": params["right_hand_pose"].detach().float().cpu()
        if torch.is_tensor(params["right_hand_pose"])
        else torch.from_numpy(_numpy(params["right_hand_pose"])),
    }
    active = _ranges_to_active(report.get("automatic_ranges") or [[], []], n_frames)
    return corrected, active, report


def main():
    parser = argparse.ArgumentParser(description="RGB MoCap foot lock on an ExMR results.pt")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default=None, help="Default: <results dir>/foot_lock.pt")
    parser.add_argument("--preset", default="normal", choices=("weak", "normal", "strong"))
    args = parser.parse_args()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from exmr.assets import Assets

    results_path = Path(args.results)
    results = torch.load(results_path, map_location="cpu", weights_only=False)
    params = {key: results["smplx_global"][key] for key in (
        "body_pose", "betas", "global_orient", "transl", "left_hand_pose", "right_hand_pose",
    )}
    corrected, active, report = lock_feet(
        params, results["static_conf_logits"], float(results.get("fps", 30.0)), Assets().smplx, args.preset
    )
    out = Path(args.out) if args.out else results_path.parent / "foot_lock.pt"
    torch.save(
        {"smplx_global": corrected, "foot_lock": torch.from_numpy(active), "report": report, "fps": results.get("fps", 30.0)},
        out,
    )
    print(
        f"[foot_lock] v{report.get('version')} floor={report.get('floor'):.3f}m "
        f"L={int(active[:, 0].sum())} R={int(active[:, 1].sum())} -> {out}"
    )
    if report.get("warning"):
        print(f"[foot_lock] {report['warning']}")


if __name__ == "__main__":
    main()

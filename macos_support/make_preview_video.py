"""Three-panel preview: input | ExMR (camera) | ToyXYZ foot lock.

Same studio chrome as the FlowHMR macOS preview: lavender page, orange progress
bar, grey shaded mesh, orange skeleton, floor grid, and lock discs under feet
that ExMR marks as touching the ground. The mesh is SMPL-X from ``results.pt``.
nvdiffrast is not used.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# First 22 SMPL-X joints match SMPL. Same chains as the FlowHMR preview.
SMPLX_BODY_CHAINS = [
    [0, 1, 4, 7, 10],
    [0, 2, 5, 8, 11],
    [0, 3, 6, 9, 12, 15],
    [9, 13, 16, 18, 20],
    [9, 14, 17, 19, 21],
]
FOOT_JOINTS = (7, 8, 10, 11)

# Preview chrome + studio palette (OpenCV BGR), matched to the FlowHMR layout.
ACCENT_ORANGE_BGR = (74, 107, 255)
PAGE_BG_BGR = (245, 240, 236)
PANEL_GAP = 10
PROGRESS_H = 10
FOOTER_H = 56
MARGIN_X = 28
MARGIN_Y = 18
FOOT_LOCK_BGR = (ACCENT_ORANGE_BGR, ACCENT_ORANGE_BGR)
FOOT_LOCK_RADIUS_M = 0.14
MESH_BASE_BGR = np.array([168.0, 168.0, 172.0], np.float32)
SKELETON_BGR = ACCENT_ORANGE_BGR
JOINT_BGR = (255, 255, 255)
FLOOR_BGR = (228, 222, 218)
FLOOR_GRID_BGR = (198, 190, 186)
SKY_TOP_BGR = np.array([248.0, 244.0, 240.0], np.float32)
SKY_BOT_BGR = np.array([236.0, 230.0, 226.0], np.float32)
TEXT_DARK_BGR = (48, 48, 52)
TEXT_MUTED_BGR = (96, 96, 102)
PROGRESS_TRACK_BGR = (226, 218, 214)


def opencv_to_y_up(points: np.ndarray) -> np.ndarray:
    """OpenCV camera frame (y down, z forward) to the studio's y-up frame."""
    out = np.array(points, dtype=np.float32, copy=True)
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


def project(xyz: np.ndarray, w2c: np.ndarray, fx, fy, cx, cy):
    homo = np.concatenate([xyz, np.ones((len(xyz), 1), np.float32)], 1)
    cam = (w2c @ homo.T).T[:, :3]
    z = np.maximum(cam[:, 2], 1e-4)
    uv = np.empty((len(xyz), 2), np.float32)
    uv[:, 0] = fx * (cam[:, 0] / z) + cx
    uv[:, 1] = fy * (cam[:, 1] / z) + cy
    return uv, cam


def fit_uv(uv_list, width, height, margin=0.08):
    all_uv = np.concatenate(uv_list, 0)
    mins, maxs = all_uv.min(0), all_uv.max(0)
    span = np.maximum(maxs - mins, 1e-3)
    scale = (1.0 - 2 * margin) * min(width / span[0], height / span[1])
    offset = np.array([width, height], np.float32) * 0.5 - scale * (mins + maxs) * 0.5
    return [scale * uv + offset for uv in uv_list], float(scale), offset.astype(np.float32)


def studio_backdrop(width, height):
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    col = SKY_TOP_BGR[None, :] * (1.0 - t) + SKY_BOT_BGR[None, :] * t
    return np.repeat(col[:, None, :], width, axis=1).astype(np.uint8)


def ground_grid_points(center_xz, floor_y, half=4.0, step=0.35):
    xs = np.arange(-half, half + 1e-6, step, dtype=np.float32) + center_xz[0]
    zs = np.arange(-half, half + 1e-6, step, dtype=np.float32) + center_xz[1]
    corners = np.array(
        [
            [center_xz[0] - half, floor_y, center_xz[1] - half],
            [center_xz[0] + half, floor_y, center_xz[1] - half],
            [center_xz[0] + half, floor_y, center_xz[1] + half],
            [center_xz[0] - half, floor_y, center_xz[1] + half],
        ],
        np.float32,
    )
    lines = []
    for x in xs:
        lines.append([[x, floor_y, center_xz[1] - half], [x, floor_y, center_xz[1] + half]])
    for z in zs:
        lines.append([[center_xz[0] - half, floor_y, z], [center_xz[0] + half, floor_y, z]])
    return corners, np.asarray(lines, np.float32)


def draw_ground_plane(canvas, corners_uv, lines_uv):
    height, width = canvas.shape[:2]
    pts = np.round(corners_uv).astype(np.int32)
    near_y = int(np.clip(pts[:, 1].min(), 0, height - 1))
    canvas[near_y:, :] = FLOOR_BGR
    cv2.fillConvexPoly(canvas, pts, FLOOR_BGR, lineType=cv2.LINE_AA)
    for seg in lines_uv:
        a, b = np.round(seg[0]).astype(int), np.round(seg[1]).astype(int)
        cv2.line(canvas, tuple(a), tuple(b), FLOOR_GRID_BGR, 1, cv2.LINE_AA)


def draw_mesh_and_skeleton(canvas, verts_uv, verts_cam, faces, joints_uv):
    """Painter's-algorithm grey mesh + orange skeleton overlay."""
    height, width = canvas.shape[:2]
    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    cam_dir = np.array([0.0, 0.0, -1.0], np.float32)
    key = np.array([0.35, -0.55, -0.75], np.float32)
    key /= np.linalg.norm(key)
    ndot = 0.65 * np.abs(normals @ cam_dir) + 0.35 * np.abs(normals @ key)
    depth = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    ambient = 0.42
    colors = np.clip(MESH_BASE_BGR * (ambient + (1.0 - ambient) * ndot[:, None]), 0, 255).astype(np.uint8)

    order = np.argsort(-depth)
    tris = np.round(verts_uv[faces]).astype(np.int32)
    for fi in order:
        tri = tris[fi]
        if (
            (tri[:, 0] < -2).all()
            or (tri[:, 0] > width + 2).all()
            or (tri[:, 1] < -2).all()
            or (tri[:, 1] > height + 2).all()
        ):
            continue
        cv2.fillConvexPoly(canvas, tri, tuple(int(c) for c in colors[fi]), lineType=cv2.LINE_AA)

    j2d = np.round(joints_uv).astype(np.int32)
    for chain in SMPLX_BODY_CHAINS:
        for a, b in zip(chain[:-1], chain[1:]):
            if a >= len(j2d) or b >= len(j2d):
                continue
            cv2.line(canvas, tuple(j2d[a]), tuple(j2d[b]), SKELETON_BGR, 2, cv2.LINE_AA)
    for j in range(min(22, len(j2d))):
        p = tuple(int(v) for v in j2d[j])
        if 0 <= p[0] < width and 0 <= p[1] < height:
            cv2.circle(canvas, p, 3, JOINT_BGR, -1, cv2.LINE_AA)


def draw_foot_lock_discs(canvas, joints, active, floor_y, w2c, fx, fy, cx, cy, uv_scale, uv_offset):
    """Ground contact pad under planted feet, clipped above the toe."""
    angles = np.arange(64, dtype=np.float32) * (2.0 * math.pi / 64.0)
    unit = np.column_stack((np.cos(angles), np.zeros(64, np.float32), np.sin(angles)))
    height = canvas.shape[0]
    for foot, locked in enumerate(active[:2]):
        if not locked:
            continue
        ankle, toe = 7 + foot, 10 + foot
        if ankle >= len(joints) or toe >= len(joints):
            continue
        mid = 0.5 * (joints[ankle] + joints[toe])
        center = np.array([float(mid[0]), float(floor_y) + 0.002, float(mid[2])], np.float32)
        if not np.all(np.isfinite(center)):
            continue
        ring = unit * FOOT_LOCK_RADIUS_M + center
        uv, _ = project(ring, w2c, fx, fy, cx, cy)
        uv = uv_scale * uv + uv_offset
        pts = np.round(uv).astype(np.int32)
        toe_uv = (uv_scale * project(joints[toe][None, :], w2c, fx, fy, cx, cy)[0] + uv_offset)[0]
        clip_y = int(np.clip(round(float(toe_uv[1]) - 2), 0, height - 1))

        layer = np.zeros_like(canvas)
        color = FOOT_LOCK_BGR[foot]
        cv2.fillConvexPoly(layer, pts, color, lineType=cv2.LINE_AA)
        cv2.polylines(layer, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
        layer[:clip_y, :] = 0
        mask = layer.any(axis=2)
        if not mask.any():
            continue
        canvas[mask] = (
            0.35 * canvas[mask].astype(np.float32) + 0.65 * layer[mask].astype(np.float32)
        ).astype(np.uint8)


def shared_face_forward(verts_all, joints_all):
    """Average the body's facing direction so the studio camera stays put."""
    up = np.array([0.0, 1.0, 0.0], np.float32)
    face_sum = np.zeros(3, np.float32)
    prev = None
    step = max(1, len(verts_all) // 48)
    for i in range(0, len(verts_all), step):
        joints = joints_all[i]
        if len(joints) > 17:
            right = joints[17] - joints[16]
            right[1] = 0.0
            right = right / (np.linalg.norm(right) + 1e-8)
            forward = np.cross(up, right)
            forward = forward / (np.linalg.norm(forward) + 1e-8)
        else:
            center = verts_all[i].mean(0)
            xy = verts_all[i] - center
            cov = xy[:, [0, 2]].T @ xy[:, [0, 2]] / max(len(xy), 1)
            forward_xz = np.linalg.eigh(cov)[1][:, 0]
            forward = np.array([forward_xz[0], 0.0, forward_xz[1]], np.float32)
            forward /= np.linalg.norm(forward) + 1e-8
        if prev is not None and float(np.dot(forward, prev)) < 0.0:
            forward = -forward
        face_sum += forward
        prev = forward
    return face_sum / (np.linalg.norm(face_sum) + 1e-8)


def render_motion_panel(
    verts,
    joints,
    faces,
    face_forward,
    cam_dist,
    panel_w,
    panel_h,
    fx,
    fy,
    cx,
    cy,
    title,
    subtitle=None,
    foot_active=None,
    floor_y=0.0,
):
    center = verts.mean(0).astype(np.float32)
    up = np.array([0.0, 1.0, 0.0], np.float32)
    # Stand on the ground the feet are using. The clip floor can sit far under
    # a camera-frame body, which put the old shin-height camera underground.
    planted = float(min(joints[index][1] for index in FOOT_JOINTS))
    ground = planted - 0.01 if planted - float(floor_y) > 0.35 else float(floor_y)
    look = center.copy()
    look[1] = float(np.clip(center[1], ground + 0.85, ground + 1.15))
    dist = max(cam_dist, 2.6)
    eye = center + face_forward * dist
    eye[1] = ground + 1.25
    z_axis = (look - eye).astype(np.float32)
    z_axis /= np.linalg.norm(z_axis) + 1e-8
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis) + 1e-8
    y_axis = np.cross(z_axis, x_axis)
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, :3] = x_axis
    w2c[1, :3] = y_axis
    w2c[2, :3] = z_axis
    w2c[:3, 3] = -(w2c[:3, :3] @ eye)

    corners, lines = ground_grid_points(np.array([center[0], center[2]], np.float32), ground)
    v_uv_raw, v_cam = project(verts, w2c, fx, fy, cx, cy)
    j_uv_raw, _ = project(joints, w2c, fx, fy, cx, cy)
    c_uv_raw, _ = project(corners, w2c, fx, fy, cx, cy)
    _, uv_scale, uv_offset = fit_uv([v_uv_raw, j_uv_raw], panel_w, panel_h, margin=0.07)
    v_uv = uv_scale * v_uv_raw + uv_offset
    j_uv = uv_scale * j_uv_raw + uv_offset
    c_uv = uv_scale * c_uv_raw + uv_offset

    lines_uv = []
    for seg in lines:
        seg_uv, _ = project(seg, w2c, fx, fy, cx, cy)
        lines_uv.append(uv_scale * seg_uv + uv_offset)

    panel = studio_backdrop(panel_w, panel_h)
    draw_ground_plane(panel, c_uv, lines_uv)
    if foot_active is not None:
        draw_foot_lock_discs(
            panel, joints, foot_active, ground, w2c, fx, fy, cx, cy, uv_scale, uv_offset
        )
    draw_mesh_and_skeleton(panel, v_uv, v_cam, faces, j_uv)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, title, (16, 40), font, 0.62, TEXT_DARK_BGR, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(panel, subtitle, (16, 78), font, 0.55, TEXT_MUTED_BGR, 2, cv2.LINE_AA)
    return panel


def _format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


def compose_preview_frame(left, mid, right, frame_idx: int, total_frames: int, fps: float):
    """Page chrome: progress bar + three panels + footer."""
    panel_h, panel_w = left.shape[:2]
    content_w = panel_w * 3 + PANEL_GAP * 2
    canvas_w = content_w + MARGIN_X * 2
    canvas_h = PROGRESS_H + MARGIN_Y + panel_h + FOOTER_H + MARGIN_Y
    # yuv420 wants even sizes.
    if canvas_w % 2:
        canvas_w += 1
    if canvas_h % 2:
        canvas_h += 1
    page = np.full((canvas_h, canvas_w, 3), PAGE_BG_BGR, dtype=np.uint8)

    page[:PROGRESS_H, :] = PROGRESS_TRACK_BGR
    progress = 0.0 if total_frames <= 1 else frame_idx / float(total_frames - 1)
    fill_w = int(round(canvas_w * np.clip(progress, 0.0, 1.0)))
    if fill_w > 0:
        page[:PROGRESS_H, :fill_w] = ACCENT_ORANGE_BGR

    y0 = PROGRESS_H + MARGIN_Y
    x = MARGIN_X
    for panel in (left, mid, right):
        page[y0 : y0 + panel_h, x : x + panel_w] = panel
        x += panel_w + PANEL_GAP

    footer_y = y0 + panel_h
    font = cv2.FONT_HERSHEY_SIMPLEX
    left_label = "ExMR unofficial macOS support"
    cur_t = _format_timestamp(frame_idx / max(fps, 1e-6))
    tot_t = _format_timestamp((total_frames - 1) / max(fps, 1e-6))
    right_label = f"{cur_t} / {tot_t}    {frame_idx} / {total_frames - 1} frames"
    text_y = footer_y + FOOTER_H // 2 + 8
    cv2.putText(page, left_label, (MARGIN_X, text_y), font, 0.55, TEXT_MUTED_BGR, 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(right_label, font, 0.55, 1)
    cv2.putText(
        page,
        right_label,
        (canvas_w - MARGIN_X - tw, text_y),
        font,
        0.55,
        TEXT_MUTED_BGR,
        1,
        cv2.LINE_AA,
    )
    return page


def encode_h264(src: Path, dst: Path, audio: Path | None = None):
    tmp = dst.with_suffix(".h264tmp.mp4")
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if audio is not None and audio.is_file() and _has_audio(audio):
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", str(tmp),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.replace(dst)


def _has_audio(path: Path) -> bool:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        text=True,
    )
    return bool(probe.stdout.strip())


def resolve_video(results_path: Path, explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"video not found: {path}")
        return path
    run_json = results_path.parent / "run.json"
    if run_json.is_file():
        video = json.loads(run_json.read_text()).get("video")
        if video and Path(video).is_file():
            return Path(video)
    raise FileNotFoundError("pass --video; run.json has no usable video path")


def panel_intrinsics(K, img_w, img_h, panel_w, panel_h):
    if K is None:
        focal = 1.15 * panel_h
        return focal, focal, panel_w / 2.0, panel_h / 2.0
    sx = panel_w / float(max(img_w, 1))
    sy = panel_h / float(max(img_h, 1))
    return (
        float(K[0, 0] * sx),
        float(K[1, 1] * sy),
        float(K[0, 2] * sx),
        float(K[1, 2] * sy),
    )


def _as_f32(value) -> torch.Tensor:
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().float().cpu()


def load_motion(results_path: Path, start: int, max_frames: int):
    results = torch.load(results_path, map_location="cpu", weights_only=False)
    if "smplx_global" not in results or "smplx_incam" not in results:
        raise KeyError(f"{results_path} is missing smplx_global / smplx_incam")
    n = int(results["smplx_global"]["transl"].shape[0])
    start = max(0, start)
    end = n if max_frames <= 0 else min(n, start + max_frames)
    if start >= end:
        raise ValueError(f"empty frame range start={start} length={n}")

    def take(group):
        return {key: _as_f32(group[key][start:end]) for key in (
            "body_pose", "betas", "global_orient", "transl", "left_hand_pose", "right_hand_pose",
        )}

    logits = results.get("static_conf_logits")
    if logits is None:
        raise KeyError(f"{results_path} is missing static_conf_logits, so foot lock cannot run")
    K = results.get("K_fullimg")
    K0 = None if K is None else _as_f32(K[start]).numpy()
    fps = float(results.get("fps", 30.0))
    return (
        take(results["smplx_incam"]),
        take(results["smplx_global"]),
        _as_f32(logits[start:end]),
        K0,
        fps,
        start,
        end,
        n,
    )


def drive_smplx(model, params, device, batch_size=16):
    tensors = {key: value.to(device) for key, value in params.items()}
    n = tensors["body_pose"].shape[0]
    verts, joints = [], []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            batch = {key: value[s:e] for key, value in tensors.items()}
            out = model._output(**batch)
            verts.append(out.vertices.float().cpu().numpy())
            joints.append(out.joints[:, :76].float().cpu().numpy())
    return (
        np.concatenate(verts, 0).astype(np.float32),
        np.concatenate(joints, 0).astype(np.float32),
    )


def display_floor(joints: np.ndarray) -> float:
    return float(joints[:, list(FOOT_JOINTS), 1].min()) - 0.02


def main():
    parser = argparse.ArgumentParser(
        description="Three-panel preview: input | ExMR camera | ToyXYZ foot lock.",
    )
    parser.add_argument("--results", required=True, help="ExMR results.pt")
    parser.add_argument("--video", default=None, help="Left-panel source. Default: path in run.json")
    parser.add_argument("--out", default=None, help="Output mp4. Default: <results dir>/preview.mp4")
    parser.add_argument(
        "--audio",
        default=None,
        help="Audio source. Default: the input video when it has an audio stream",
    )
    parser.add_argument("--smplx", default=None, help="SMPLX_NEUTRAL.npz. Default: checkpoints layout")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.is_file():
        raise FileNotFoundError(results_path)
    video_path = resolve_video(results_path, args.video)
    out_path = Path(args.out) if args.out else results_path.parent / "preview.mp4"
    audio_path = Path(args.audio) if args.audio else video_path

    if args.smplx:
        smplx_path = Path(args.smplx)
    else:
        from exmr.assets import Assets

        smplx_path = Assets().smplx

    device_name = args.device
    if device_name == "mps" and not torch.backends.mps.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    incam, world, logits, K, fps, start, end, total = load_motion(
        results_path, args.start, args.max_frames
    )
    print(f"[preview] {results_path.name}: frames {start}:{end} of {total}, fps={fps:.2f}")
    from macos_support.foot_lock import lock_feet

    print("[preview] ToyXYZ foot lock on the world motion…")
    corrected, foot_active, report = lock_feet(world, logits, fps, smplx_path)
    print(
        f"[preview] foot lock v{report.get('version')} floor={float(report.get('floor', 0.0)):.3f}m "
        f"L={int(foot_active[:, 0].sum())} R={int(foot_active[:, 1].sum())}"
    )
    if report.get("warning"):
        print(f"[preview] foot lock: {report['warning']}")

    from exmr.body_models.smplx_model import SmplxModel

    model = SmplxModel(smplx_path).to(device).eval()
    faces = model.faces.cpu().numpy().astype(np.int32)
    print(f"[preview] driving SMPL-X on {device}…")
    try:
        verts_cam, joints_cam = drive_smplx(model, incam, device)
        verts_world, joints_world = drive_smplx(model, corrected, device)
    except RuntimeError as exc:
        if device.type != "mps":
            raise
        print(f"[preview] MPS mesh failed ({exc}); retrying on CPU")
        model = model.to("cpu")
        verts_cam, joints_cam = drive_smplx(model, incam, torch.device("cpu"))
        verts_world, joints_world = drive_smplx(model, corrected, torch.device("cpu"))

    verts_cam = opencv_to_y_up(verts_cam)
    joints_cam = opencv_to_y_up(joints_cam)
    floor_cam = display_floor(joints_cam)
    floor_world = display_floor(joints_world)
    face_cam = shared_face_forward(verts_cam, joints_cam)
    face_world = shared_face_forward(verts_world, joints_world)
    extent = float(np.linalg.norm(verts_world[0].max(0) - verts_world[0].min(0)))
    cam_dist = max(2.6, extent * 1.85)
    print(f"[preview] display floor camera={floor_cam:.3f}m world={floor_world:.3f}m")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    panel_h = 960 if src_h >= src_w else 720
    panel_w = int(round(src_w * (panel_h / float(src_h))))
    stride = max(args.stride, 1)
    out_fps = float(src_fps) / stride
    fx, fy, cx, cy = panel_intrinsics(K, src_w, src_h, panel_w, panel_h)

    n_out = int(np.ceil((end - start) / stride))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out = out_path.with_suffix(".raw.mp4")
    probe = compose_preview_frame(
        np.zeros((panel_h, panel_w, 3), np.uint8),
        np.zeros((panel_h, panel_w, 3), np.uint8),
        np.zeros((panel_h, panel_w, 3), np.uint8),
        0,
        max(n_out, 2),
        out_fps,
    )
    out_h, out_w = probe.shape[:2]
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer: {raw_out}")

    font = cv2.FONT_HERSHEY_SIMPLEX
    written = 0
    local = 0
    while local < end - start:
        ok, frame = cap.read()
        if not ok:
            break
        if local % stride != 0:
            local += 1
            continue
        left = cv2.resize(frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        cv2.putText(left, "Input video", (16, 40), font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        mid = render_motion_panel(
            verts_cam[local],
            joints_cam[local],
            faces,
            face_cam,
            cam_dist,
            panel_w,
            panel_h,
            fx,
            fy,
            cx,
            cy,
            "ExMR (camera)",
            floor_y=floor_cam,
        )
        locked = foot_active[local]
        right = render_motion_panel(
            verts_world[local],
            joints_world[local],
            faces,
            face_world,
            cam_dist,
            panel_w,
            panel_h,
            fx,
            fy,
            cx,
            cy,
            "toyxyz Correction v9",
            subtitle=f"L : {'LOCK' if locked[0] else '-'}    R : {'LOCK' if locked[1] else '-'}",
            foot_active=locked,
            floor_y=floor_world,
        )
        page = compose_preview_frame(left, mid, right, written, n_out, out_fps)
        if page.shape[1] != out_w or page.shape[0] != out_h:
            page = cv2.resize(page, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(page)
        written += 1
        if written % 10 == 0 or written == 1:
            print(f"  wrote {written}/{n_out}", flush=True)
        local += 1

    cap.release()
    writer.release()
    if written == 0:
        raw_out.unlink(missing_ok=True)
        raise RuntimeError("no frames written; the video is shorter than the results")
    print(f"[preview] encoding H.264 -> {out_path}")
    encode_h264(raw_out, out_path, audio=audio_path if _has_audio(audio_path) else None)
    raw_out.unlink(missing_ok=True)
    print(f"[preview] done: {written} frames -> {out_path}")


if __name__ == "__main__":
    main()

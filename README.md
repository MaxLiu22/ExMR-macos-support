![ExMR teaser](assets/teaser.jpg)

# ExMR-macos-support

**Unofficial macOS / Apple Silicon (MPS) support for [ExMR](https://github.com/twehrbein/ExMR).**

This repository runs the ExMR demo on a Mac with PyTorch MPS. It reconstructs the main person in a video and writes the same motion files as the official demo. The mesh preview is a separate macOS script.

> Upstream project: **[ExMR](https://github.com/twehrbein/ExMR)** — see the [official README](https://github.com/twehrbein/ExMR/blob/main/README.md) for the method, the CUDA install, and training plans.  
> Project page: [twehrbein.github.io/exmr-website](https://twehrbein.github.io/exmr-website/) · Paper: [arXiv:2610.26213](https://arxiv.org/abs/2610.26213)  
> When this repository was pinned, the upstream commit was [`eac72e4`](https://github.com/twehrbein/ExMR/commit/eac72e47339b404c0443f5fb323412e2ce432410) (`README, INSTALL: the RGB MoCap app for Windows`).

## What this fork adds

All macOS-specific logic lives under [`macos_support/`](macos_support/). `exmr/` and `third_party/` stay unmodified. The only upstream edit is the Darwin hook at the start of [`tools/demo.py`](tools/demo.py), which calls `enable_mps_support()` before the demo runs. There is no `--device` flag. On a Mac without CUDA, the demo uses MPS itself.

This pass covers inference in the default `balanced` mode (YOLO11m + Sapiens2-1B at 448×336) with a static camera. It does not cover training, `--mode fast` (RTMW / ONNX Runtime), `--mode accurate` (DPVO), or a moving camera.

For the patch list, the environment, and the exact commands, see **[macos_support/README.md](macos_support/README.md)**.

## Preview

The three-panel preview (input, camera-frame mesh, world-frame mesh after foot lock) comes from [`macos_support/make_preview_video.py`](macos_support/make_preview_video.py). Upstream ExMR draws `*_incam.mp4`, `*_global.mp4`, and `*_incam_global.mp4` with nvdiffrast, which is CUDA-only, so this port always passes `--no_render`. The preview does not use nvdiffrast. Foot lock is applied only while building that video; `results.pt` stays as ExMR wrote it.

**Runtime note:** on the [Tested on](#tested-on) machine, a 5-second static clip (125 frames, 1080×1920) finished the demo in about 2 minutes. A longer clip scales with the frame count. The upstream README's RTX 4090 time for a 37-second clip is about 1 minute 17 seconds; MPS is much slower. The preview for a 586-frame clip took about 3 minutes.

## Quick start (macOS)

Model files and registrations are the same as upstream. Follow [docs/INSTALL.md](docs/INSTALL.md) for SMPL-X, MANO, and SAM 3D Body, then use the macOS environment in [macos_support/README.md](macos_support/README.md). Do not install the CUDA torch wheel, the nvdiffrast wheel, or DPVO.

Put your own video in the repo, for example `assets/video/your_clip.mp4`. `*.mp4` is gitignored.

```bash
source .venv/bin/activate

# Static camera. Writes the motion files, not the nvdiffrast videos.
python tools/demo.py --video assets/video/your_clip.mp4 -s --no_render

# Three-panel preview next to results.pt
python macos_support/make_preview_video.py \
  --results outputs/your_clip/results.pt
```

A first check can be the opening five seconds. That run writes `outputs/your_clip_0-5s/` instead of `outputs/your_clip/`:

```bash
python tools/demo.py --video assets/video/your_clip.mp4 -s --no_render --start 0 --end 5
python macos_support/make_preview_video.py \
  --results outputs/your_clip_0-5s/results.pt
```

The demo writes `results.pt`, `results.npz`, `<video name>_amass.npz`, and `<video name>.bvh` under `outputs/<video name>/`. What each file contains is described in [docs/OUTPUTS.md](docs/OUTPUTS.md). The preview is `preview.mp4` in that same directory.

## Tested on

Verified on a **MacBook Pro (Apple M5 Pro, 48 GB)** running **macOS 26.5** (build 25F71), with Python 3.12 and PyTorch 2.8.0 / torchvision 0.23.0 on MPS.

## Relationship to upstream

| | Official ExMR | This repository |
|---|---|---|
| Target platform | CUDA GPU (Linux) | macOS Apple Silicon via MPS |
| Primary docs | [Official README](https://github.com/twehrbein/ExMR/blob/main/README.md) | This file + [`macos_support/README.md`](macos_support/README.md) |
| Scope | Demo now; evaluation and training to follow | Inference demo on MPS, static camera, `balanced` mode |
| Result videos | nvdiffrast (`*_incam.mp4`, `*_global.mp4`, `*_incam_global.mp4`) | `--no_render`, then `macos_support/make_preview_video.py` |
| Upstream at pin | — | [`eac72e4`](https://github.com/twehrbein/ExMR/commit/eac72e47339b404c0443f5fb323412e2ce432410) |

If you are not on macOS, use the [official repository](https://github.com/twehrbein/ExMR).

## Contact / Collaboration

Questions, collaboration ideas, and commercial inquiries are welcome. If you need help with commercial software deployment, integration, or technical support—whether related to this project or similar work—feel free to reach out:

**Email:** [maxliu2022sz@gmail.com](mailto:maxliu2022sz@gmail.com)

## License & credit

This repository keeps the upstream terms in [LICENSE](LICENSE): educational, research, and non-profit use, with commercial use requiring permission from the upstream copyright holders.

Upstream [ExMR](https://github.com/twehrbein/ExMR) is by [Tom Wehrbein](https://www.tnt.uni-hannover.de/en/staff/wehrbein/) and [Bodo Rosenhahn](https://www.tnt.uni-hannover.de/en/staff/rosenhahn/). Third-party dependencies keep their own licenses.

The foot-lock sources in `macos_support/vendor/mocap/` are adapted from [RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap) (ToyXYZ). On Apple Silicon the leg step uses the Python solver shipped with that code. Hand locks are left off.

# macOS / Apple Silicon (MPS) Support for ExMR

All macOS-specific adaptations live in this folder. Upstream ExMR sources and
`third_party/` stay unmodified. The one entry hook is in `tools/demo.py`: on
Darwin it calls `enable_mps_support()` before the argument parser runs.

Inference only. The verified path is the default `balanced` mode with a static
camera and `--no_render`.

## What is patched at runtime

When `enable_mps_support()` runs (automatic on macOS via `tools/demo.py`, and a
no-op when CUDA is present):

| Component | Adaptation |
|---|---|
| `Tensor.cuda` / `Module.cuda` | Send the call to MPS when CUDA is absent |
| `torch.cuda.empty_cache` | `torch.mps.empty_cache` |
| DataLoader | Drop `pin_memory=True` (MPS has no pinned host memory) |
| YOLO `track` | A `device="cuda"` request uses MPS |
| ExMR, Sapiens2, HaMeR, SAM 3D Body constructors | A CUDA default device becomes MPS |
| Rotation smoothing | float64 SVD runs on the CPU, then the rotation returns to MPS |
| Sapiens2 UDP decode | The float64 Hessian inverse runs on the CPU |
| SAM `mhr_model.pt` | TorchScript MHR stays on CPU (its graph calls `.double()`); inputs and outputs cross the device, and float64 outputs come back as float32 |
| SAM `get_ray_condition` | The pixel grid is built on the image's device |
| DINOv3 hub load | If `facebookresearch_dinov3_main` is already in the Torch Hub cache, that checkout is used |
| HaMeR import | `PYOPENGL_PLATFORM=darwin` so the package can load. ExMR does not construct that renderer |

## Environment setup (repo-local only)

Upstream install is [docs/INSTALL.md](../docs/INSTALL.md). On macOS, skip the
CUDA torch index, the nvdiffrast wheel, and the DPVO build. `ffmpeg` must be
on `PATH` (the demo extracts frames with it). This venv has no `pip`; use
`uv pip`.

```bash
# From repository root
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.8.0 torchvision==0.23.0
uv pip install -r requirements.txt -c constraints.txt
uv pip install --no-deps \
    "git+https://github.com/geopavlakos/hamer.git@3a01849f4148352e9260b69bf28b65d1671a4905" \
    "git+https://github.com/facebookresearch/sapiens2.git@7e5bae88456ac418ff0e58e74106c9fe192055d4"
uv pip install -e .
```

`pip check` will report HaMeR and Sapiens2 training dependencies as missing.
Those are not needed for the demo.

Check out `third_party/sam-3d-body`. Leave `third_party/DPVO` empty.

## Model files

Same registrations and download as [docs/INSTALL.md](../docs/INSTALL.md#3-model-files):
SMPL-X, MANO, and gated SAM 3D Body. Do not pass `--dpvo`.

```bash
python tools/download_models.py --smplx_zip models_smplx_v1_1.zip --mano_zip mano_v1_2.zip
python tools/download_models.py --verify
```

Files land in `checkpoints/` (or `$EXMR_CHECKPOINT_DIR`). The download script
also stores the DINOv3 code that SAM 3D Body loads through `torch.hub`.

## Run

Put the input video in the repo, for example `assets/video/your_clip.mp4`.
`*.mp4` is gitignored.

```bash
source .venv/bin/activate
python tools/demo.py --video assets/video/your_clip.mp4 -s --no_render
```

`-s` skips visual odometry. `--no_render` skips nvdiffrast. Outputs go to
`outputs/your_clip/`:

| File | Content |
|---|---|
| `results.pt`, `results.npz` | SMPL-X parameters and joints, camera frame and world frame |
| `your_clip_amass.npz` | World-frame motion as an AMASS SMPL-X file |
| `your_clip.bvh` | The same motion as a BVH skeleton |
| `run.json` | Video path and options. The preview reads the video path from here |
| `cache/` | Preprocessing cache for a rerun with the same settings |

`--start` and `--end` limit the clip. Seconds (`5` or `83.5`) or `mm:ss`
(`1:23.5`) both work. The directory is then
`outputs/<video name>_<start>-<end>s/`, for example:

```bash
python tools/demo.py --video assets/video/your_clip.mp4 -s --no_render --start 0 --end 5
```

That writes `outputs/your_clip_0-5s/`. The AMASS and BVH names still use the
video stem (`your_clip_amass.npz`, `your_clip.bvh`).

## Preview

Three panels: the input frame, the ExMR mesh in the camera frame, and the
world-frame mesh after foot lock. Foot lock uses the RGB MoCap contact
correction in `vendor/mocap/`. The Windows build of that code calls a compiled
SSE leg solver; here the leg step is `vendor/mocap/anatomical_ik.py`. Hand
locks stay off. `results.pt` is not rewritten.

```bash
python macos_support/make_preview_video.py \
  --results outputs/your_clip/results.pt
```

The video is `outputs/your_clip/preview.mp4`. Pass `--video` if the file in
`run.json` has moved. `--device` defaults to `mps`.

## Outside this pass

- `--mode fast` needs ONNX Runtime. It is not installed here.
- `--mode accurate` and `--vo dpvo` need DPVO. It is not built here.
- A moving camera (SimpleVO, the upstream default without `-s`) is not part of this pass. Use `-s`.
- The official `*_incam.mp4`, `*_global.mp4`, and `*_incam_global.mp4` renders need nvdiffrast. Keep `--no_render` and use the preview script above.

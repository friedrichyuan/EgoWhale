<div align="center">

<img alt="EgoWhale" src="assets/logo.jpg" width="140" />

# EgoWhale

[Installation](docs/installation.md) | [How EgoWhale Works](#how-egowhale-works) | [Quick Start](#quick-start) | [Single-Stage Execution](#run-individual-stages) | [Run a Corpus](#run-a-corpus)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](environment.yml)
[![Rendering: MuJoCo EGL](https://img.shields.io/badge/Rendering-MuJoCo%20EGL-6842C2)](egowhale/visual/render.py)
[![Batch: Ray](https://img.shields.io/badge/Scaling-Ray-028CF0?logo=ray&logoColor=white)](egowhale/batch)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

</div>

**EgoWhale** is a modular, multi-embodiment synthesis pipeline that transforms egocentric human manipulation videos into physically consistent dual-arm robot demonstrations—from a single local clip to large-scale video corpora across multi-GPU clusters.

<p align="center">
  <img alt="EgoWhale multi-embodiment synthesis across Dual-Piper, ARX ACone, Dual-Franka, and Dual-UR5e" src="docs/preview.png" width="100%" />
</p>

<p align="center">
  <em>Egocentric human manipulation videos (center) synthesized into demonstrations across four dual-arm embodiments: <b>Dual-Piper</b>, <b>ARX ACone</b>, <b>Dual-Franka</b>, and <b>Dual-UR5e</b>.</em>
</p>

---

## How EgoWhale Works

<p align="center">
  <img alt="EgoWhale usage, parallel GPU/CPU architecture, and end-to-end throughput" src="docs/overview.png" width="100%" />
</p>

---

## Quick Start

Follow the [Installation Guide](docs/installation.md) to set up Conda, CUDA 12.8, third-party vision weights, and robot assets on Linux.

```bash
git clone https://github.com/friedrichyuan/EgoWhale.git
cd EgoWhale
```

Run the end-to-end synthesis pipeline on an annotated episode (`episode.hdf5` paired with a same-stem `episode.mp4` of identical frame count):

```bash
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/demo
```

The synthesized video is written to `outputs/demo/visual/composite.mp4` (defaulting to `outputs/<task>/<episode>/` when the output path is omitted), with all intermediate artifacts preserved for inspection and stage-level resumption.

> [!NOTE]
> 1. **Embodiments.** `arx` (ARX ACone) is the default robot. With the corresponding MJCF assets installed, switch embodiments via `--robot piper`, `--robot franka`, or `--robot ur5e`.
> 2. **Video Inpainting.** `sttn` is the fast default inpainter. Use `--inpaint-model propainter` (or `nodes.inpaint.model: propainter` in YAML) for optical-flow-guided crop completion.
> 3. **Optional Approach.** Pass `--no-approach` (or `approach: false` in YAML) to start directly at frame 0 without generating a home-to-start prefix trajectory.

---

## Run Individual Stages

Every stage reads and writes self-contained files in the episode output directory and automatically skips completed outputs. Run any subset of stages via `--steps` or the wrapper scripts in [`scripts/`](scripts/):

```bash
# Run a single stage on an episode output directory containing upstream artifacts
bash scripts/retarget.sh path/to/episode.hdf5 outputs/demo
bash scripts/base_ik.sh  path/to/episode.hdf5 outputs/demo

# Or select specific stages directly through the Python CLI
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/demo --steps render composite
```



| Stage | Script | Main output |
| --- | --- | --- |
| Hand reconstruction (optional) | `scripts/hand_reconstruction.sh` | `final_videos/*.mp4`, per-video `hands_wilor.hdf5` |
| Gripper retargeting | `scripts/retarget.sh` | `action/gripper.npz` |
| Person segmentation | `scripts/segment.sh` | `visual/masks.npz` |
| Video inpainting | `scripts/inpaint.sh` | `visual/inpaint.mp4` |
| Depth estimation | `scripts/depth.sh` | `visual/depth.npz` |
| Robot base + IK | `scripts/base_ik.sh` | `action/base.json`, `action/ik.npz` |
| Approach trajectory | `scripts/approach.sh` | `action/prefix.npz` |
| Rendering + compositing | `scripts/composite.sh` | `visual/render.npz`, `visual/composite.mp4` |
| Quality curation | `scripts/curate.sh` | `action/quality.json` |


### Hand reconstruction from unlabeled video (Optional)

Hand reconstruction is an optional, standalone stage for MP4 videos without hand annotations. It uses DA3 to estimate camera intrinsics and AnyHand/WiLoR to predict 3D hand keypoints. For annotated episodes, start with Retarget.

Set the input MP4 directory, output directory, GPU roles, and temporal refinement in [`hand_reconstruction.yaml`](egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml). Use the following command to run the batch:

```bash
bash scripts/hand_reconstruction.sh
```

> [!TIP]
> Edit [`hand_reconstruction.yaml`](egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml) to configure hand reconstruction.
>
> - **Batch paths** are configured with `split.input_dir` and `split.output_root` (defaults to `outputs/wilor_output`). Set `split.max_videos` to limit the run to the first N videos, or use `0` to process all videos.
> - **Multi-GPU scheduling** uses physical GPU indices. With refinement off, `split.profiles.basic` assigns `camera_gpus` to DA3 and `wilor_gpus` to WiLoR. With refinement on, `split.profiles.refined` also assigns `mask_gpus` to SAM 3 and `optimizer_gpus` to DynHaMR/HMP. GPU lists must be disjoint within each profile. DA3 and WiLoR can process the same video concurrently.
> - **Temporal refinement** defaults to off. Set `dynhamr_enabled: true` to enable SAM 3 hand masking and DynHaMR/HMP refinement, and ensure `sam3_checkpoint` and `dynhamr_root` point to valid local paths.
> - **Minimum per-hand frame coverage** is controlled by `min_hand_detection_rate` in basic mode. Each hand must meet the threshold independently before and after filtering. The default `0.10` requires detections in at least 10% of the clip's frames. Set `0.20` to require 20%.




## Run a Corpus

For dataset-scale synthesis, [`egowhale.batch`](egowhale/batch) keeps vision and kinematics models resident on configurable Ray GPU/CPU pools:

```bash
bash scripts/batch.sh cfgs/8gpu_balanced.yaml \
  --name my_corpus_run \
  --episodes path/to/episodes \
  --out outputs
```

Or launch the default 8-GPU pipeline with full GPU telemetry (`gpu.csv`) and TensorBoard logging (`tb/`) via [`start.sh`](start.sh):

```bash
bash start.sh 0 path/to/episodes.txt outputs/my_corpus_run
```

- **Flexible inputs:** `--episodes` accepts a single `.hdf5`, a dataset directory, or a `.txt` manifest of episode paths (`--limit N` caps the run to the first `N` episodes; `0` processes all).
- **GPU Configs:** [`cfgs/8gpu_balanced.yaml`](cfgs/8gpu_balanced.yaml) (default 8-GPU streaming-IK layout), [`cfgs/8gpu_standard.yaml`](cfgs/8gpu_standard.yaml) (8-GPU ARX full-episode layout), and [`cfgs/4gpu_balanced.yaml`](cfgs/4gpu_balanced.yaml) (4-GPU streaming-IK layout). Adapt I/O queues and Ray object-store limits automatically to your host's RAM and CPU cores with:
  ```bash
  python tools/fit_config.py cfgs/8gpu_balanced.yaml cfgs/my_host.yaml
  ```
- **Diagnostics & profiling:** Verify multi-GPU headless EGL with `bash scripts/check_egl.sh`, inspect live Ray workers with `bash scripts/diagnose.sh`, summarize completed runs with `python tools/batch_summary.py`, or benchmark isolated stage throughput via [Single-Node Benchmarks](docs/node_bench.md) and [System Hardware Metrics](docs/system_metrics.md).

---



## Acknowledgments

EgoWhale builds on [Ego2Robot](https://arxiv.org/abs/2608.02580) for egocentric-to-robot demonstration synthesis, and integrates [SAM 3](https://github.com/facebookresearch/sam3), [Cutie](https://github.com/hkchengrex/Cutie), [STTN](https://github.com/researchmm/STTN), [ProPainter](https://github.com/sczhou/ProPainter), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [cuRobo](https://curobo.org/), [MuJoCo](https://mujoco.org/), and [AnyHand](https://github.com/chen-si-cs/AnyHand) / [WiLoR](https://github.com/rolpotamias/WiLoR). Thanks to their authors for open-sourcing their work.

## License

EgoWhale is released under the [MIT License](LICENSE). Third-party repositories, model checkpoints, datasets, and robot assets retain their respective licenses.

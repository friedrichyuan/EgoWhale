# Single-Episode & Single Stage Execution

This guide covers running EgoWhale end-to-end on a single annotated episode and executing or resuming individual pipeline stages.

> [!NOTE]
> If your source videos are raw `.mp4` files without 3D hand annotations, run the optional [Hand Reconstruction](hand_reconstruction.md) pre-stage first to generate Retarget-ready `hands_wilor.hdf5` files.

## End-to-End Single Episode

Place `episode.hdf5` and its same-stem `episode.mp4` (with identical frame count) in the same directory, then run:

```bash
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/demo
```

The final synthesized video is written to `outputs/demo/visual/composite.mp4` (defaulting to `outputs/<task>/<episode>/` when `out_dir` is omitted). All intermediate artifacts are preserved under `action/` and `visual/`, and re-running skips any stage whose outputs already exist.

### Common CLI Options

Append any of these optional flags to `python -m egowhale <episode.hdf5> [out_dir]` (single-stage wrappers in `scripts/*.sh` also forward extra flags directly to this CLI):

| Flag | Default | Description |
| --- | --- | --- |
| `--robot NAME` | `arx` | Switch the target robot embodiment (`arx`, `piper` / `dual_piper`, `franka`, or `ur5e`; requires matching MJCF assets from [Installation](installation.md)). |
| `--inpaint-model NAME` | `sttn` | Select the background video inpainter: `sttn` (fast, memory-light default) or `propainter` (optical-flow-guided crop completion for higher visual detail). |
| `--no-approach` | off | Skip generating the smooth home-to-start `Approach` prefix trajectory and begin rendering directly at IK frame 0. |
| `--steps NAME [...]` | all stages | Run only the listed stages in pipeline order (`retarget`, `segment`, `inpaint`, `depth`, `base_ik`, `approach`, `render`, `composite`, `curate`), reusing existing upstream outputs. |
| `--config PATH` | none | Inherit default `robot` and `nodes.action` IK settings (such as streaming `base_ik_seq`) from a batch YAML preset. An explicit `--robot` flag overrides the YAML value. |

#### Examples

```bash
# 1. Synthesize a Dual-Piper demonstration using ProPainter for background removal
#    and starting directly at frame 0 (no home-to-start approach prefix):
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/piper_demo \
  --robot piper --inpaint-model propainter --no-approach

# 2. Load Base IK settings (e.g., streaming base_ik_seq) from a batch YAML preset,
#    while overriding the embodiment via --robot:
MUJOCO_GL=egl python -m egowhale path/to/episode.hdf5 outputs/arx_seq_demo \
  --config cfgs/8gpu_balanced.yaml --robot arx


```

---

## Run Individual Stages

Every stage reads its upstream artifacts from the episode output directory and writes self-contained outputs. Run any stage directly via [`scripts/`](../scripts/) or `--steps`:

```bash
# Run individual stages on an episode output directory containing upstream artifacts
bash scripts/retarget.sh path/to/episode.hdf5 outputs/demo
bash scripts/base_ik.sh  path/to/episode.hdf5 outputs/demo


```

### Pipeline Stages & Artifacts

| Stage | Script | Main output |
| --- | --- | --- |
| [Hand reconstruction (optional)](hand_reconstruction.md) | `scripts/hand_reconstruction.sh` | `final_videos/*.mp4`, per-video `hands_wilor.hdf5` |
| Gripper retargeting | `scripts/retarget.sh` | `action/gripper.npz` |
| Person segmentation | `scripts/segment.sh` | `visual/masks.npz` |
| Video inpainting | `scripts/inpaint.sh` | `visual/inpaint.mp4` |
| Depth estimation | `scripts/depth.sh` | `visual/depth.npz` |
| Robot base + IK | `scripts/base_ik.sh` | `action/base.json`, `action/ik.npz` |
| Approach trajectory | `scripts/approach.sh` | `action/prefix.npz` |
| Rendering + compositing | `scripts/composite.sh` | `visual/render.npz`, `visual/composite.mp4` |
| [Quality curation](quality.md) | `scripts/curate.sh` | `action/quality.json` |

> [!TIP]
> `scripts/composite.sh` runs both `render` and `composite`. If you only want to re-render MuJoCo frames without compositing, use `bash scripts/render.sh path/to/episode.hdf5 outputs/demo`.

# Hand Reconstruction from Unlabeled Video (Optional)

Hand reconstruction is an optional, standalone pre-stage for raw `.mp4` videos without 3D hand annotations. It uses **DA3** to estimate camera intrinsics and **AnyHand / WiLoR** (with optional **SAM 3 + DynHaMR/HMP** temporal refinement) to predict 3D hand keypoints and export Retarget-ready HDF5 files.

> [!NOTE]
> For episodes that already include 3D hand annotations (`<episode>.hdf5` paired with `<episode>.mp4`), skip this stage and start directly with [Single Episode & Stages](stages.md) or [Multi-GPU Corpus Batching](batch.md).

## Prerequisites

Complete **Steps 1–3** and **Step 5** of the [Installation Guide](installation.md) to install `DA3-GIANT`, `AnyHand`, and `MANO` assets (and `Dyn-HaMR` if enabling temporal refinement).

---

## Run the Batch

Set the input MP4 directory, output directory, GPU roles, and temporal refinement in [`hand_reconstruction.yaml`](../egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml). Use the following command to run the batch (or append `--dry-run` first to validate the config and preview the video list without loading models):

```bash
bash scripts/hand_reconstruction.sh
```

By default, each run writes to `outputs/wilor_output/parallel_<run_id>/`:

- `final_videos/` contains annotated overlay MP4s for visual inspection.
- Each video has a folder such as `00001_task_clip/` containing `hands_wilor.hdf5` and a matching `hands_wilor.mp4` symlink to the source video. Pass `hands_wilor.hdf5` directly to `python -m egowhale` or `scripts/retarget.sh`.
- `results.csv` and `throughput.json` list per-video processing status, output paths, and aggregate throughput.

---

## Configuration Guide

> [!TIP]
> Edit [`hand_reconstruction.yaml`](../egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml) to configure hand reconstruction.
>
> - **Batch paths** are configured with `split.input_dir` and `split.output_root` (defaults to `outputs/wilor_output`). Set `split.max_videos` to limit the run to the first N videos, or use `0` to process all videos.
> - **Multi-GPU scheduling** uses physical GPU indices. With refinement off, `split.profiles.basic` assigns `camera_gpus` to DA3 and `wilor_gpus` to WiLoR. With refinement on, `split.profiles.refined` also assigns `mask_gpus` to SAM 3 and `optimizer_gpus` to DynHaMR/HMP. GPU lists must be disjoint within each profile. DA3 and WiLoR can process the same video concurrently.
> - **Temporal refinement** defaults to off. Set `dynhamr_enabled: true` to enable SAM 3 hand masking and DynHaMR/HMP refinement, and ensure `sam3_checkpoint` and `dynhamr_root` point to valid local paths.
> - **Minimum per-hand frame coverage** is controlled by `min_hand_detection_rate` in basic mode. Each hand must meet the threshold independently before and after filtering. The default `0.10` requires detections in at least 10% of the clip's frames. Set `0.20` to require 20%.

# EgoWhale Evaluation & Benchmark Summary

EgoWhale is evaluated across three manipulation datasets—**EgoDex**, **TACO**, and **ViTRA**—on **500 episodes per dataset** clipped to **48 frames** at a standardized **30 FPS**. System benchmarks compare parallel EgoWhale against a serial **Ego2Robot** baseline under matched GPU budgets (`4× L20`, `4× RTX 4090`, and `8× RTX 4090`), while single-node benchmarks isolate each optimized module on **1× RTX 4090**. Reproducible cluster sweeps and node micro-benchmarks are implemented in [`scripts/bench.sh`](../scripts/bench.sh) and [`scripts/node_bench.sh`](../scripts/node_bench.sh) (see [Single-Node Stage Benchmarks](node_bench.md) and [Quality Curation](quality.md)).

---

## 1. End-to-End System Throughput & Quality

### System Throughput (`EgoWhale` vs. Serial `Ego2Robot`)

| Hardware Setup | Ego2Robot (Baseline) | EgoWhale | Speedup vs. Baseline |
|---|---|---|---|
| **4× NVIDIA L20** | ~2–3 FPS | **~42–45 FPS** | **~15×** |
| **4× NVIDIA RTX 4090** | ~7–10 FPS | **~57–61 FPS** | **>6×** |
| **8× NVIDIA RTX 4090** | ~11–16 FPS | **~125–127 FPS** (`>100 FPS`) | **>6×** (near-linear `4→8` GPU scaling) |

<p align="center">
  <img alt="End-to-end synthesis throughput across 4x L20, 4x RTX 4090, and 8x RTX 4090 on EgoDex, TACO, and ViTRA" src="assets/system_fps.png" width="100%" />
</p>

### Quality Curation Pass Rates (`L1` / `L2` / `L3`)

Demonstrations are scored with Ego2Robot's three-tier curation protocol on **dual Piper**:

| Tier | Criterion | Ego2Robot (Overall) | EgoWhale (Overall) |
|---|---|---|---|
| **L1** | Geometric validity (end-effector tracking within `0.05 m`, contact & `≤70%` mask coverage, `<60%` invalid frames) | 98.2% | **98.8%** |
| **L2** | Statistical motion smoothness (raw actions & 1st–3rd finite differences normalized to `18 FPS`, calibrated on 400 EgoDex clips) | 97.7% | **98.8%** |
| **L3** | Semantic alignment (`Qwen3.5-4B` at `4 FPS` against source task instructions, audited via human spot checks) | 86.5% | **88.0%** |

<p align="center">
  <img alt="Quality-check pass rates for L1, L2, and L3 across EgoDex, TACO, and ViTRA" src="assets/quality.png" width="100%" />
</p>

**Key Findings:**
- **GPU residency + asynchronous branches unlock near-linear scaling:** Moving kinematics and rendering onto the GPU and executing Depth, Segment→Inpaint, and Retarget→Base+IK→Render concurrently eliminates serial inter-stage stalls, scaling from **~60 FPS** on `4× RTX 4090` to **~120+ FPS** on `8× RTX 4090`.
- **Throughput gains preserve synthesis quality:** Across EgoDex, TACO, and ViTRA, EgoWhale matches serial Ego2Robot on geometric validity (`L1`), motion smoothness (`L2`), and semantic consistency (`L3`).

To reproduce the cluster throughput benchmark and quality checks locally:

```bash
# Multi-GPU throughput sweep (logs gpu.csv and tb/ TensorBoard telemetry)
bash scripts/bench.sh outputs/bench_run --episodes path/to/episodes.txt --limit 500

# L1 + L2 geometric & motion curation on dual Piper outputs (see docs/quality.md)
MUJOCO_GL=egl bash scripts/curate.sh path/to/episode.hdf5 outputs/demo
```

---

## 2. Node-Level Optimization Benchmarks (`1× RTX 4090`)

| Pipeline Stage | Baseline Method | EgoWhale Default | Key Improvement Summary |
|---|---|---|---|
| **Segmentation** | Full-frame `SAM 3` (`bf16` / `fp32`) | `SAM 3` (`bf16`, stride 10) + `Cutie` (`480p`) | **~4×** throughput while retaining spatial IoU & temporal consistency |
| **Inpainting** | Full-frame `ProPainter` | `STTN` (default) / `ROI-ProPainter` | `STTN` reaches **34.96–37.46 FPS**; `ROI-ProPainter` achieves lowest **LPIPS** & **FID** |
| **Base + IK** | `MuJoCo`-based solver | Batched GPU `cuRobo` solver | On EgoDex: **~50 → 350 FPS (`7×`)**, pos RMSE **~55 → 7 mm**, smoothness **~0.065 → 0.013 rad²** |
| **Depth** | `DA3` scale / precision sweep | `DA3-GIANT` (`fp32`) | Best accuracy/spread (`0.096` mad at `19.94 FPS`); lighter presets reach `42.76 FPS` |

### 2.1 Segmentation (`SAM 3` + `Cutie`)

<p align="center">
  <img alt="Segmentation throughput, Reference IoU, Boundary F-score, and Temporal Consistency IoU" src="assets/segment.png" width="100%" />
</p>

- Running `SAM 3` (`bf16`) sparsely every 10 frames to refresh `Cutie` propagation delivers **~4×** higher FPS than full-frame `SAM 3` video inference (`~35 FPS` vs. `~10 FPS`), while preserving reference IoU and cross-frame temporal consistency.
- Comparing `bf16` vs. `fp32` `SAM 3` inside the hybrid setup yields nearly identical mask scores at higher throughput.

### 2.2 Video Inpainting (`STTN` vs. `ROI-ProPainter` vs. `ProPainter`)

<p align="center">
  <img alt="Inpainting throughput, PSNR, LPIPS, and FID across EgoDex, TACO, and ViTRA" src="assets/inpaint.png" width="100%" />
</p>

- **`STTN` (default)** eliminates explicit optical flow and reaches **34.96–37.46 FPS** across EgoDex, TACO, and ViTRA for maximum pipeline throughput.
- **`ROI-ProPainter`** restricts ProPainter to a union mask bounding box with margin, accelerating execution over full-frame ProPainter while matching PSNR and achieving the **lowest LPIPS and FID** across all three datasets.

### 2.3 Robot Base Search & IK (`cuRobo` vs. `MuJoCo`)

<p align="center">
  <img alt="Base IK throughput, position RMSE, orientation RMSE, and action smoothness" src="assets/base_ik.png" width="100%" />
</p>

- Batching multi-episode IK queries on the GPU and warm-starting consecutive frames with the previous joint configuration raises EgoDex throughput from **~50 FPS to 350 FPS (`7×`)**.
- Position tracking RMSE on EgoDex drops from **~55 mm to 7 mm** and action smoothness improves from **~0.065 to 0.013 rad²** (with consistent gains across EgoDex, TACO, and ViTRA; TACO orientation RMSE drops from **~25° to 21°**).

### 2.4 Depth Estimation (`Depth Anything 3` Scale & Precision Sweep)

| Model Scale | `FP32` Throughput | `FP32` Hand-Joint Dispersion (`mad`) | `BF16` Throughput | `BF16` Hand-Joint Dispersion (`mad`) |
|---|---|---|---|---|
| **DA3-GIANT** *(default)* | **19.94 FPS** | **0.096** | 28.20 FPS | 0.098 |
| **DA3-LARGE** | 31.43 FPS | 0.103 | 35.64 FPS | 0.102 |
| **DA3-BASE** | 39.77 FPS | 0.109 | 42.76 FPS | 0.109 |

<p align="center">
  <img alt="Depth Anything 3 throughput and hand-joint dispersion across Giant, Large, and Base in FP32 and BF16" src="assets/depth.png" width="90%" />
</p>

- Larger models and `fp32` precision lower 3D hand-joint dispersion at the cost of FPS; EgoWhale selects **`DA3-GIANT` (`fp32`)** by default for end-to-end fidelity.
- See [Single-Node Stage Benchmarks](node_bench.md) to benchmark any single stage (`segment`, `inpaint`, `base_ik`, `depth`, etc.) with `scripts/node_bench.sh` or profile cold runtime and peak VRAM via `tools/stage_timing.py`.

---

## 3. Hardware Allocation & Hyper-Parameters

Evaluated on dual-socket/96-core **Intel Xeon Platinum 8457C** (`96C / 192T`, `503 GiB` RAM) hosts with `4×` and `8× RTX 4090` (`48 GB` VRAM per card). Each `Feed` actor reserves 2 logical CPUs; all other actors reserve 1 CPU.

### Per-Module Ray Actor Allocation

| Module | Hardware Config | `4× RTX 4090` | `8× RTX 4090` |
|---|---|---|---|
| **Segment** | GPUs / Actors (`GPU Share`) | `1 / 4` (`0.25`) | `2 / 6` (`0.33`) |
| **Inpaint** | GPUs / Actors (`GPU Share`) | `1 / 1` (`1.00`) | `2 / 2` (`0.80`) |
| **Depth** | GPUs / Actors (`GPU Share`) | `2 / 2` (`0.90`) | `4 / 4` (`1.00`) |
| **Action (IK)** | Shared GPUs / Actors (`GPU Share`) | `2 (Depth) / 2` (`0.10`) | `2 (Inpaint) / 4` (`0.10`) |
| **Render** | EGL Host GPUs · Actors / CPUs | `Depth (2)` · `8 / 8` | `Inpaint (2)` · `8 / 8` |
| **Composite** | Actors / CPUs | `8 / 8` | `8 / 8` |
| **I/O Pools** | Visual Feed / Write · Action Read / Write | `21 / 7` · `2 / 2` | `36 / 12` · `4 / 4` |
| **Total** | GPUs / Actors / CPUs | `4 / 57 / 78` | `8 / 88 / 124` |

### System Benchmark Hyper-Parameters

| Module | Parameter | `4× RTX 4090` | `8× RTX 4090` |
|---|---|---|---|
| **Data** | Piece frames · Tested episodes | `48` (also swept `25`/`60`) · `500` | `48` (also swept `25`/`60`) · `500` |
| **Depth** | Frames per forward · Window | `96` · `1` | `144` · `1` |
| **Action (IK)** | Base candidates · Batch size (`Piper`, 2 bases) | `81` (`3×3×3×3`) · `5184` | `135` (`5×3×3×3`) · `8640` |
| **I/O & Memory** | Queue per lane · Max inflight episodes | `8` · `192` | `8` · `192` |

Matching preset YAML templates are available in [`cfgs/4gpu_balanced.yaml`](../cfgs/4gpu_balanced.yaml) and [`cfgs/8gpu_balanced.yaml`](../cfgs/8gpu_balanced.yaml) (see [Corpus Batch Guide](batch.md)).

# Single-Node Stage Benchmarks

[`scripts/node_bench.sh`](../scripts/node_bench.sh) measures the isolated throughput of a single persistent pipeline stage—either serially on one GPU or in parallel across multiple GPUs/workers—without launching Ray or recomputing upstream stages.

## Quick Examples

### 1. Single-GPU Serial Benchmark

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/node_bench.sh base_ik \
  --robot arx \
  --episodes path/to/episodes.txt --limit 20 \
  --inputs-root /path/to/existing/run \
  --out outputs/bench/base_ik_arx
```

### 2. Multi-GPU Parallel & Streaming IK (`--config` / `--workers`)

Pass `--config` to inherit `robot`, `episodes`, `limit`, `piece_frames`, `inpaint_model`, `window`, and `ik_method` (such as streaming `base_ik_seq`) directly from a batch YAML:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/node_bench.sh base_ik \
  --config cfgs/4gpu_balanced.yaml \
  --episodes path/to/episodes.txt \
  --workers 4 \
  --inputs-root /path/to/existing/run \
  --out outputs/bench/base_ik_seq_4gpu
```

### 3. Merging Multiple Upstream Roots

`--inputs-root` accepts multiple run directories when upstream action and visual artifacts live in separate folders (mismatched `pieces.json` layouts or conflicting artifacts raise an explicit error):

```bash
bash scripts/node_bench.sh composite \
  --episodes path/to/episodes.txt --limit 20 \
  --inputs-root outputs/bench/visual_run outputs/bench/render_run \
  --out outputs/bench/composite_cpu
```

---

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `stage` *(positional)* | *(required)* | One of `retarget`, `segment`, `inpaint`, `depth`, `base_ik`, `approach`, `render`, `composite`, `curate`. |
| `--config PATH` | none | Batch or benchmark YAML supplying defaults (including `nodes.action.ik_method: base_ik_seq`). Explicit CLI flags override YAML values. |
| `--episodes PATH [...]` | from `--config` | One or more `.hdf5` files, dataset directories, or `.txt` manifests. |
| `--out DIR` | `<out>/<name>` from `--config` | Fresh output directory (`<task>/<episode>/` layout). Existing directories are rejected so prior files are never skipped or overwritten. |
| `--inputs-root DIR [...]` | none | Upstream run root(s) providing prerequisite artifacts. Omit for root stages (`retarget`, `segment`, `depth`). |
| `--robot NAME` | `arx` | Embodiment adapter: `arx`, `piper` (or `dual_piper`), `franka`, or `ur5e`. |
| `--workers N` | 1 per visible GPU (`1` for `composite`) | Number of persistent worker processes (`spawn`). Assigned round-robin across `CUDA_VISIBLE_DEVICES`. |
| `--limit N` | `0` *(all)* | Maximum number of episodes to process. |
| `--warmup N` | `1` | Number of initial successful episodes **per worker** excluded from `after_warmup` throughput. |
| `--piece-frames N` | `600` | Piece frame length used when no upstream `pieces.json` exists. |
| `--inpaint-model NAME` | `sttn` | Inpainting backend (`sttn` or `propainter`). |
| `--window N` | `1` | DA3 views per forward pass for `depth`. |

### GPU & Upstream Artifact Handling

- **GPU binding:** Expose physical GPU indices via `CUDA_VISIBLE_DEVICES` (e.g., `0` or `0,1,2,3`). If `CUDA_VISIBLE_DEVICES` is unset, `scripts/node_bench.sh` auto-detects all GPUs via `nvidia-smi` (or sets `-1` for CPU-only `composite`). `render` and `curate` bind MuJoCo EGL to each worker's assigned physical card.
- **Chaining benchmarks:** Known upstream artifacts are symlinked into the fresh `--out` directory while excluding previous outputs of the benchmarked stage, so each benchmark's `--out` can directly feed the next downstream benchmark.
- **Exit code:** Episodes missing prerequisites or throwing errors are recorded and skipped so remaining episodes finish; the process exits with code `1` if any episode fails.

---

## Output Files & Metrics

Each benchmark writes three summary files at the root of `--out`:

- **`results.jsonl`** — one JSON line per episode with `status` (`ok`, `failed`, or `rejected` when `base_ik` finds no valid base candidate), `frames`, `frame_basis`, `node_s`, `episode_wall_s`, `warmup`, `fps`, plus `read_s` / `compute_s` / `save_s` for action stages.
- **`summary.json`** — updated atomically after each episode with `ok`, `failed`, `rejected`, `load_s`, `wall_s`, `overall_fps`, and aggregate `all_successful` / `after_warmup` blocks.
- **`run_config.json`** — resolved arguments, `episodes_resolved`, `mode` (`serial_persistent_node` or `parallel_persistent_nodes`), `workers`, and `worker_devices`.

| Metric | Definition |
| --- | --- |
| `node_fps` | `sum(frames) / sum(node_s)` across successful episodes (per-worker rate including input reads, compute, and writes; explicit `step.load()` time is reported separately in `load_s`). |
| `compute_fps` | Available for action stages exposing `read` / `compute` / `save`; `sum(frames) / sum(compute_s)` covering host–device transfers and solver setup. |
| `overall_fps` | `sum(successful frames) / wall_s` across all workers combined (includes model loading, input symlinking, failures, and teardown). |

> [!NOTE]
> Frame denominators follow each stage's unit of work: `approach` counts generated prefix frames (`output_prefix_frames`), `render` and `composite` count output video frames including any approach prefix (`N + P - 1`, `output_video_frames`), and all other stages count source episode frames `N` (`episode_frames`). Aggregates always divide summed frames by summed seconds rather than averaging per-episode FPS.

---

## Optional Approach Alignment

`action/prefix.npz` is optional for downstream stages:

- **Without `prefix.npz`** (`--no-approach` or `approach: false`): `render` renders all `N` IK frames starting at frame 0, and `composite` / `curate` use zero prefix offset.
- **With an `approach` prefix of `P` frames**: `render` splices `prefix + IK[1:]` (`N + P - 1` frames), and `composite` holds background frame 0 across the approach prefix before advancing from frame 1.

---

## All-Stage Cold Timing & Peak VRAM (`tools/stage_timing.py`)

To profile **every stage end-to-end on a single GPU** (separating model load time, runtime, FPS, and peak PyTorch VRAM per stage with GPU memory released between stages), run:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python tools/stage_timing.py \
  --episodes path/to/episodes.txt \
  --out outputs/stage_timing \
  --inpaint-model sttn
```

This prints a live table to stdout and appends per-stage JSON lines (`load_s`, `run_s`, `fps`, `peak_gb`, `status`) to `outputs/stage_timing/timing.jsonl`.

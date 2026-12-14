# Multi-GPU Corpus Batching

For dataset-scale synthesis, [`egowhale.batch`](../egowhale/batch) keeps vision models and cuRobo solvers resident across Ray GPU/CPU actor pools while streaming episode pieces with host-memory backpressure.



## 1. Choose a Cluster Preset (`cfgs/`)

Every batch run **requires** a YAML preset from [`cfgs/`](../cfgs/). Each preset defines three things:
- **`nodes`:** How physical GPUs and Ray actors are partitioned across `segment`, `inpaint`, `depth`, `action`, `render`, and `cpu`.
- **`io`:** Async CPU reader/writer queue depths (`readers_per_lane`, `queue_per_lane`, `queue_frames`).
- **`memory`:** Host-RAM guardrails (`inflight`, `reserve_gb`, `object_store_gb`).



| Preset | GPUs | Default Robot | IK Mode | Piece Frames | Approach | Best For |
| --- | --- | --- | --- | --- | --- | --- |
| [`cfgs/8gpu_balanced.yaml`](../cfgs/8gpu_balanced.yaml) *(default)* | 8 | `piper` | `base_ik_seq` (streaming) | `48` | `false` | Maximum 8-GPU throughput (`segment: 2`, `inpaint+action: 2`, `depth: 4`) |
| [`cfgs/8gpu_standard.yaml`](../cfgs/8gpu_standard.yaml) | 8 | `arx` | `base_ik` (full episode) | `600` | `true` | Long-clip ARX ACone synthesis with approach prefixes (`segment: 3`, `inpaint: 2`, `depth+action: 3`) |
| [`cfgs/4gpu_balanced.yaml`](../cfgs/4gpu_balanced.yaml) | 4 | `piper` | `base_ik_seq` (streaming) | `48` | `false` | High-throughput 4-GPU servers (`segment: 1`, `inpaint: 1`, `depth+action: 2`) |

If your server has different host RAM or CPU core counts than the default presets, generate an auto-sized config before launching:

```bash
python tools/fit_config.py cfgs/8gpu_balanced.yaml cfgs/my_host.yaml
```

---

## 2. Launch the Batch Run

EgoWhale provides two launchers depending on whether you want resumable production runs or fresh throughput runs with `nvidia-smi` telemetry:

### Option A: General & Resumable Launcher (`scripts/batch.sh`)

Use [`scripts/batch.sh`](../scripts/batch.sh) for day-to-day corpus runs and resuming partially finished directories (completed stages are skipped automatically):

```bash
bash scripts/batch.sh cfgs/8gpu_balanced.yaml \
  --name my_corpus_run \
  --episodes path/to/episodes \
  --out outputs
```

### Option B: Default 8-GPU Launcher with GPU Telemetry (`start.sh`)

[`start.sh`](../start.sh) wraps [`scripts/bench.sh`](../scripts/bench.sh) on `cfgs/8gpu_balanced.yaml` (override via `EGOWHALE_BENCH_CONFIG`). In addition to launching Ray, it automatically registers `libEGL_nvidia` in container environments and logs 500 ms `nvidia-smi` samples to `gpu.csv`:

```bash
# Usage: bash start.sh [limit] [episodes.txt|episode.hdf5|dataset_dir] [out_dir]
bash start.sh 0 path/to/episodes.txt outputs/my_corpus_run
```

> [!IMPORTANT]
> `start.sh` and `scripts/bench.sh` require a **fresh** `out_dir` and exit if it already exists, so finished stages are never skipped during throughput runs. Use `scripts/batch.sh` to resume an existing directory.

### CLI Overrides (`scripts/batch.sh` / `python -m egowhale.batch`)

Append any of the flags below to override top-level keys in your chosen `cfgs/*.yaml` at launch time without modifying the file:

| Flag | Description |
| --- | --- |
| `config` *(positional)* | Path to the batch YAML preset (e.g., `cfgs/8gpu_balanced.yaml`). |
| `--name NAME` | Experiment folder name; results are written under `<out>/<name>/`. |
| `--episodes PATH [...]` | Override the preset's `episodes` entry with `.hdf5` files, dataset directories, or `.txt` manifests. |
| `--out DIR` | Override the output root directory. |
| `--limit N` | Cap execution to the first `N` episodes (`0` processes all discovered episodes). |
| `--robot NAME` | Override the target embodiment (`arx`, `piper` / `dual_piper`, `franka`, `ur5e`). |
| `--no-approach` | Override `approach` to `false` (skip home-to-start approach prefix generation). |

---



## 3. Monitor, Summarize & Tune Performance

Once a batch is running (or when adapting presets to new hardware), use the built-in diagnostics and companion guides below:

- **Inspect live Ray actors (`scripts/diagnose.sh`):** Run in a second terminal on the same node to see which actors are still loading models, inspect worker log tails, and check GPU memory:
  ```bash
  bash scripts/diagnose.sh
  ```
- **Track live FPS & diagnose bottlenecks ([Monitoring & System Metrics](system_metrics.md)):** Every run streams end-to-end FPS (`system/fps`, `system/fps_5m`), per-stage pool throughput (`node/<stage>/fps`), and host CPU/RAM/swap/GPU curves to `tb/`. Follow the monitoring guide to launch TensorBoard and distinguish compute limits from RAM or disk I/O bottlenecks.
- **Summarize a completed run (`tools/batch_summary.py`):** Print a terminal digest of episode pass/fail counts, median/p90 latency, top stage errors, TensorBoard peaks, and per-GPU utilization:
  ```bash
  python tools/batch_summary.py outputs/my_corpus_run --gpu outputs/my_corpus_run/gpu.csv
  ```
- **Re-balance GPU allocation for new hardware ([Single-Node Stage Benchmarks](node_bench.md)):** When switching GPUs, embodiments, or models (e.g., `propainter` instead of `sttn`), measure isolated single-stage throughput and peak VRAM with `scripts/node_bench.sh` and `tools/stage_timing.py`, then adjust `cards` and `actors_per_card` in your `cfgs/*.yaml` preset.

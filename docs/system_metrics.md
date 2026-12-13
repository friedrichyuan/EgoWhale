# Monitoring & System Metrics

Every Ray batch run (`scripts/batch.sh`, `scripts/bench.sh`, or `start.sh`) records pipeline throughput and physical host/GPU telemetry automatically with minimal overhead—no extra CLI flags or external profiling agents are required.

## Telemetry Artifacts

Each run writes its telemetry directly inside the run directory (`<run_dir>`):

| File / Directory | Producer | Contents |
| --- | --- | --- |
| `tb/` | `egowhale.batch` (`Report`) | TensorBoard event files containing throughput (`system/*`, `node/*`), hardware (`system/*`), and comparison video previews (`compare/*`). Flushed at least every 5 seconds. |
| `batch.jsonl` | `egowhale.batch` (`Report`) | One JSON line per finished episode (`episode`, `ok`, `error`, `frames`, `pieces`, `seconds`). |
| `config.yaml` | `egowhale.batch` | Resolved YAML snapshot used for the run. |
| `gpu.csv` | `start.sh` / `scripts/bench.sh` | 500 ms `nvidia-smi` samples (`timestamp, index, utilization.gpu, memory.used`) across all visible GPUs. |
| `batch.log` | `start.sh` / `scripts/bench.sh` | Full stdout/stderr log including the actor boot table. |

---

## Viewing Live Metrics in TensorBoard

Point TensorBoard at the run's `tb/` directory (or a parent `outputs/` folder to compare multiple runs side by side):

```bash
tensorboard --logdir outputs/my_corpus_run/tb --port 6006
```

Open **Scalars** and filter by `system/` (end-to-end throughput + host/GPU telemetry) or `node/` (per-stage pool throughput). All scalar x-axes share the same elapsed wall-clock seconds since actor boot, so throughput drops line up directly with CPU, RAM, I/O, or GPU changes.

---

## Pipeline Throughput Scalars

Recorded by [`egowhale/batch/report.py`](../egowhale/batch/report.py) every 30 seconds and on every finished episode:

| Tag | Meaning |
| --- | --- |
| `system/ok`, `system/failed` | Cumulative count of succeeded and failed episodes. |
| `system/fps` | Cumulative end-to-end throughput (`total frames / elapsed seconds since boot`). |
| `system/fps_5m` | Rolling 5-minute end-to-end throughput, useful for tracking steady-state FPS after warm-up. |
| `node/<stage>/fps` | Pool-level capacity rate for `segment`, `inpaint`, `depth`, `base_ik`, `render`, and `composite`: `(stage frames / cumulative stage compute seconds) * pool actor count`. |

---

## Host & Physical GPU Scalars

Sampled every 2 seconds in a single background thread by [`egowhale/batch/monitor.py`](../egowhale/batch/monitor.py) (starts after Ray actors finish initializing; requires `psutil` and `nvidia-ml-py`, both installed by `environment.yml`):

| Tag | Meaning |
| --- | --- |
| `system/cpu_used_cores` | Busy logical core equivalents across the host, excluding I/O wait. |
| `system/cpu_utilization_pct` | Busy CPU percentage (`100 - idle - iowait`). |
| `system/cpu_iowait_pct` | Host CPU percentage spent waiting on storage I/O. |
| `system/memory_used_gb` | `(MemTotal - MemAvailable)` in GiB. |
| `system/memory_used_pct` | Host memory usage as a percentage of total RAM. |
| `system/memory_available_gb` | OS estimate of RAM available for new allocations without swapping. |
| `system/memory_shared_gb` | Shared memory in GiB, including Ray Plasma object store (`/dev/shm`) pages. |
| `system/memory_cached_gb` | OS page/file cache in GiB. |
| `system/swap_used_gb`, `system/swap_out_gb` | Current swap occupancy and cumulative swapped-out bytes in GiB. |
| `system/cpu_pressure_pct` | Linux PSI (`/proc/pressure/cpu`) `some avg10`, when supported by the kernel. |
| `system/memory_pressure_pct` | Linux PSI (`/proc/pressure/memory`) `some avg10` (time tasks stalled on memory). |
| `system/io_pressure_pct` | Linux PSI (`/proc/pressure/io`) `some avg10` (time tasks stalled on I/O). |
| `system/gpuN/memory_used_gb` | Physical GPU `N`'s used VRAM in GiB (NVML index). |
| `system/gpuN/utilization_pct` | Physical GPU `N`'s compute-active percentage from NVML. |

> [!NOTE]
> `SystemMonitor` reads host-wide `/proc` counters and physical NVML indices across **all** GPUs installed on the machine (including processes belonging to other users). Use these curves alongside `node/<stage>/fps` rather than attributing host totals to a single actor in isolation.

---

## Post-Run Summaries (`tools/batch_summary.py`)

Print a compact terminal report combining `batch.jsonl`, TensorBoard scalars, and optional `gpu.csv` utilization statistics:

```bash
python tools/batch_summary.py outputs/my_corpus_run \
  --gpu outputs/my_corpus_run/gpu.csv
```

This reports episode pass/fail counts, median/p90/max episode wall time, top failure reasons by stage, final and peak TensorBoard scalar values, and per-GPU mean/median utilization, low-utilization fraction (`< 30%`), and mean/peak VRAM.

---

## Diagnosing Bottlenecks

- **Identifying the slowest stage:** Compare `node/<stage>/fps` curves against `system/fps_5m`. The stage with the lowest pool FPS is typically the throughput ceiling; adjust its `cards` or `actors_per_card` in `cfgs/*.yaml`.
- **Host RAM & Ray object-store pressure:** High `memory_used_gb` alone is normal due to Linux file caching (`memory_cached_gb`). Real memory pressure shows up as low `memory_available_gb` (near `memory.reserve_gb`), rising `memory_pressure_pct`, or non-zero `swap_out_gb`. If `memory_shared_gb` approaches `memory.object_store_gb`, reduce `io.queue_frames` or `memory.inflight`, or run `python tools/fit_config.py` to auto-size memory budgets for the host.
- **Storage I/O starvation:** Low `gpuN/utilization_pct` combined with high `cpu_iowait_pct` or `io_pressure_pct` indicates disk read/write saturation rather than GPU compute saturation; tune `io.readers_per_lane` and `io.write_slots_per_lane`.
- **Live Ray inspection:** While a batch is running, inspect active actors and pending tasks via `bash scripts/diagnose.sh`.

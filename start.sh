#!/usr/bin/env bash
# Run EgoWhale batch on the downloaded EgoDex Test Set.
# Usage: ./start.sh [limit] [episodes.txt|episode.hdf5|dataset_dir] [out_dir]
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"

limit="${1:-0}" # 0 means no limit, run all episodes
episodes="${2:-/path/to/your/episodes.txt}"
out="${3:-/path/to/your/output/dir}"

if [[ ! "$limit" =~ ^[0-9]+$ ]]; then
    echo "limit must be a nonnegative integer: $limit" >&2
    exit 2
fi
if [ -n "$episodes" ] && [ ! -f "$episodes" ] && [ ! -d "$episodes" ]; then
    echo "episodes source missing: $episodes" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"

export RAY_PROFILING=0
# Large NumPy frame arrays otherwise trigger costly THP compaction on this host.
export NUMPY_MADVISE_HUGEPAGE=0
export EGOWHALE_BENCH_CONFIG="${EGOWHALE_BENCH_CONFIG:-cfgs/8gpu_balanced.yaml}"

args=(--limit "$limit")
if [ -n "$episodes" ]; then
    args+=(--episodes "$episodes")
fi
bash scripts/bench.sh "$out" "${args[@]}"

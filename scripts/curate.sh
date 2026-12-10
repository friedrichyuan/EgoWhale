#!/usr/bin/env bash
# Score a completed dual-Piper episode against its original annotations.
# Usage: bash scripts/curate.sh path/to/episode.hdf5 outputs/demo
# See docs/quality.md for setup and report fields.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m egowhale --robot piper "$@" --steps curate

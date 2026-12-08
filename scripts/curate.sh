#!/usr/bin/env bash
# Score a completed dual-Piper episode against its original annotations.
# Usage: bash scripts/curate.sh path/to/episode.hdf5 outputs/demo
# An explicitly configured video endpoint enables L3. See docs/quality.md.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m egowhale --robot piper "$@" --steps curate

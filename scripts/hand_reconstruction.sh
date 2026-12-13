#!/usr/bin/env bash
# Launch split-GPU 3D hand reconstruction configured in egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml.
# Usage: bash scripts/hand_reconstruction.sh [--dry-run]
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$ROOT/egowhale/hand_reconstruction/cfgs/hand_reconstruction.yaml"

if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    echo "Usage: bash scripts/hand_reconstruction.sh [--dry-run]"
    echo "Configuration: $CONFIG"
    exit 0
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--dry-run" ) ]]; then
    echo "Usage: bash scripts/hand_reconstruction.sh [--dry-run]. Edit runtime parameters in $CONFIG" >&2
    exit 2
fi

DEFAULT_CONDA_PYTHON="$ROOT/../.conda-egohand/bin/python"
if [[ -n "${EGOWHALE_PYTHON:-}" ]]; then
    PYTHON="$EGOWHALE_PYTHON"
elif [[ -n "${MAIN_PYTHON:-}" ]]; then
    PYTHON="$MAIN_PYTHON"
elif [[ -x "$DEFAULT_CONDA_PYTHON" ]]; then
    PYTHON="$DEFAULT_CONDA_PYTHON"
elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
else
    PYTHON="$(command -v python3)"
fi

cd "$ROOT"
export PYTHONUNBUFFERED=1
exec "$PYTHON" -u -m egowhale.hand_reconstruction.pipeline.split_batch --config "$CONFIG" --python "$PYTHON" "$@"

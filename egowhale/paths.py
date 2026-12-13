"""Repository layout and per-episode artifact path contracts.

Every pipeline stage declares its inputs (`needs`) and outputs (`makes`) using the relative
constants defined here. Episode-level files live directly under `<episode_out>/`, whereas
visual artifacts listed in `PER_PIECE` live at `<episode_out>/` for single-piece clips and
under `<episode_out>/pieces/<NN>/` when an episode is split into multiple pieces.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Third-party model repositories and checkpoints (untracked by git; see docs/installation.md).
THIRDPARTY = ROOT / "thirdparty"
ASSETS = ROOT / "assets"
OUTPUTS = ROOT / "outputs"

# Relative artifact paths within an episode output directory:
# - action/hands_wilor.{npz,json}: Optional 3D hand predictions exported from raw MP4 via WiLoR.
# - action/gripper.npz           : Smoothed camera-frame parallel-jaw poses, opening widths, and intrinsics.
# - visual/masks.npz             : Bit-packed boolean person masks at full source resolution (per piece).
# - visual/inpaint.mp4           : Person-removed background video at 0.5x resolution (per piece).
# - visual/depth.npz             : Hand-calibrated metric scene depth in meters at 0.5x resolution (per piece).
# - action/base.json             : Optimized robot base transform(s) (camera or world frame) and IK loss summary.
# - action/ik.npz                : Named joint trajectory `(T, J)` aligned with the source video timeline.
# - action/prefix.npz            : Optional smooth approach trajectory `(P, J)` from home pose to IK frame 0.
# - visual/render.npz            : MuJoCo RGB, part mask (1=arm, 2=gripper), and gripper depth at 0.5x (per piece).
# - visual/composite.mp4         : Final depth-aware composited demonstration video across all pieces.
# - action/quality.json          : Trajectory replay and motion curation report (dual-Piper L1/L2 protocol).
# - pieces.json                  : Frame count and `[start, stop)` piece boundaries fixed on first read.
HANDS_WILOR = "action/hands_wilor.npz"
HANDS_WILOR_META = "action/hands_wilor.json"
GRIPPER = "action/gripper.npz"
MASKS = "visual/masks.npz"
INPAINT = "visual/inpaint.mp4"
DEPTH = "visual/depth.npz"
BASE = "action/base.json"
IK = "action/ik.npz"
PREFIX = "action/prefix.npz"
RENDER = "visual/render.npz"
COMPOSITE = "visual/composite.mp4"
QUALITY = "action/quality.json"
PIECES = "pieces.json"
PER_PIECE = (MASKS, INPAINT, DEPTH, RENDER)


def default_out(src: Path) -> Path:
    """outputs/<task>/<episode> for an EgoDex episode at <task>/<episode>.hdf5."""
    return OUTPUTS / src.parent.name / src.stem

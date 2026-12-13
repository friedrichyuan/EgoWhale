"""EgoWhale: multi-embodiment dual-arm robot demonstration synthesis from egocentric video.

Pipeline DAG overview:
  - Action branch (per episode): Retarget -> BaseIK -> Approach (optional)
  - Visual branch (per piece)  : Segment -> Inpaint, and Depth in parallel
  - Synthesis & evaluation     : Render (per piece) -> Composite -> Curate
"""

import os

# MuJoCo locks in its OpenGL backend on first import; default to headless EGL before any submodule imports mujoco.
os.environ.setdefault("MUJOCO_GL", "egl")

from .step import Result, Step, run  # noqa: E402

__all__ = ["Result", "Step", "run"]

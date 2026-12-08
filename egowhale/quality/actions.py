"""Frozen, per-dimension motion limits for a bimanual Piper replay."""

import json
from importlib.resources import files

import numpy as np
from scipy.spatial.transform import Rotation

REFERENCE_FPS = 18.0


def episode_pass(valid):
    """Exactly 60 percent invalid rejects an episode; compare integer counts at the boundary."""
    return bool(5 * np.count_nonzero(~valid) < 3 * len(valid))


def motion_flags(position, site_rotation, width, camera_rotation, valid, fps):
    """Score every contiguous L1-valid window. Attribute violations to its final source frame."""
    limits = json.loads(files(__package__).joinpath("piper_limits.json").read_text(encoding="utf-8"))
    count = len(valid)
    rate = fps / REFERENCE_FPS
    # Convert the attachment site axes to the exported end-effector convention used in calibration.
    orientation = site_rotation[..., [2, 0, 1]] * [1, -1, -1]
    orientation = np.where(valid[:, None, None, None], orientation, np.eye(3))
    quat = Rotation.from_matrix(orientation.reshape(-1, 3, 3)).as_quat().reshape(count, 2, 4)
    flips = (quat[1:] * quat[:-1]).sum(axis=-1) < 0
    quat[1:] *= np.where(np.logical_xor.accumulate(flips, axis=0), -1, 1)[..., None]
    state = np.concatenate((position, quat, width[..., None]), axis=2).reshape(count, 16)

    # Translation and rotation increments use the previous camera axes. Opening is an absolute width in metres.
    cam = camera_rotation[:-1, None]
    cam_inv = cam.swapaxes(-1, -2)
    dp = (cam_inv @ np.diff(position, axis=0)[..., None])[..., 0]
    dr = cam_inv @ orientation[1:] @ orientation[:-1].swapaxes(-1, -2) @ cam
    rotvec = (Rotation.from_matrix(dr.reshape(-1, 3, 3)).as_rotvec().reshape(count - 1, 2, 3)
              if count > 1 else np.empty((0, 2, 3)))
    action = np.concatenate((dp * rate, rotvec * rate, width[1:, :, None]), axis=2).reshape(count - 1, 14)
    flags = {}
    for name, values, first, lag in (("state", state, 1, 0), ("action", action, 0, 1)):
        for order in range(first, 4):
            key = f"{name}_{order}"
            flagged = np.zeros(count, dtype=bool)
            span = order + lag + 1
            if count >= span:
                starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid, span).all(axis=1))
                differences = np.diff(values, n=order, axis=0)[starts] * rate**order
                if not np.isfinite(differences).all():
                    raise ValueError(f"Non-finite {key} on an L1-valid window")
                if order:
                    violations = np.abs(differences) > limits[key]["high"]
                else:
                    violations = (differences < limits[key]["low"]) | (differences > limits[key]["high"])
                flagged[starts + span - 1] = violations.any(axis=1)
            flags[key] = flagged
    return flags

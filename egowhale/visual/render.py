"""Per-piece headless MuJoCo EGL rendering of the synthesized robot motion.

Reads `action/ik.npz`, `action/base.json`, `action/gripper.npz`, and optional `action/prefix.npz`
(prepended only to piece 0, replacing IK frame 0 to yield `N_piece + P - 1` frames).

Output artifact (`visual/render.npz` at 0.5x source resolution):
  - `rgb`  : `(T_out, H/2, W/2, 3)` uint8 robot appearance masked to zero outside the robot silhouette.
  - `part` : `(T_out, H/2, W/2)` uint8 semantic label (`0` = background, `1` = arm/body, `2` = gripper jaws).
  - `depth`: `(T_out, H/2, W/2)` float32 metric depth in meters, retained only on gripper pixels (`part == 2`).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from egowhale.media import SCALE, data_fps, video_shape
from egowhale.paths import BASE, GRIPPER, IK, PREFIX, RENDER
from egowhale.robots import load_robot
from egowhale.robots.motion import read_base_placement, read_camera_to_world, read_motion
from egowhale.step import Step

GRIPPER_PART = 2


class Render(Step):
    name = "render"
    needs = (IK, BASE, GRIPPER)
    makes = (RENDER,)
    per_piece = True

    def __init__(self, robot="arx"):
        super().__init__()
        self.robot = load_robot(robot)

    def run_piece(self, src: Path, dst: Path, index: int) -> None:
        """Render one piece. The approach leads the first piece only."""
        dst = Path(dst)
        _, source_h, source_w, fps = video_shape(Path(src).with_suffix(".mp4"))
        height, width = int(source_h * SCALE), int(source_w * SCALE)
        motion = read_motion(dst / IK)
        if not np.isclose(data_fps(motion), fps, rtol=1e-5):
            raise ValueError("IK/video FPS mismatch; regenerate upstream outputs for this dataset")
        qpos = self.robot.qpos(motion)
        with np.load(dst / GRIPPER) as data:
            if not np.isclose(data_fps(data), fps, rtol=1e-5):
                raise ValueError("gripper/video FPS mismatch")
            intrinsic = np.asarray(data["intrinsic"], dtype=np.float64)
        intrinsic = intrinsic.copy()
        intrinsic[:2] *= height / source_h
        base, frame = read_base_placement(dst / BASE)
        where, start, stop = self.piece(dst, index)
        camera = read_camera_to_world(src, start, stop) if frame == "world" else None
        if index == 0 and (dst / PREFIX).is_file():
            prefix = read_motion(dst / PREFIX)
            if not np.isclose(data_fps(prefix), fps, rtol=1e-5):
                raise ValueError("approach/video FPS mismatch")
            rows = np.concatenate((self.robot.qpos(prefix), qpos[1:stop]), axis=0)
            if camera is not None:
                camera = np.concatenate((np.repeat(camera[:1], len(rows) - len(camera) + 1, axis=0), camera[1:]))
        else:
            rows = qpos[start:stop]
        rgb, robot_mask, gripper_mask, depth = _render(rows, base, intrinsic, height, width, self.robot, camera)
        part = _postprocess(rgb, robot_mask, gripper_mask, depth)
        path = where / RENDER
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, rgb=rgb, part=part, depth=depth)


def _postprocess(rgb: np.ndarray, robot_mask: np.ndarray, gripper_mask: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Keep the same pixels while avoiding full-frame int64 temporaries and boolean RGB indexing."""
    part = robot_mask.astype(np.uint8)
    np.copyto(part, 2, where=gripper_mask)
    np.multiply(rgb, robot_mask[..., None], out=rgb)
    depth[~gripper_mask] = 0
    return part


def load_render(path: Path):
    """rgb, robot mask, gripper mask, depth. rgb is kept on the robot, depth on the gripper."""
    with np.load(path) as data:
        part = data["part"]
        return data["rgb"], part > 0, part == GRIPPER_PART, data["depth"]


def _scene(height: int, width: int, robot):
    """One model and GL context per image size, kept for the life of the process."""
    scenes = robot.__dict__.setdefault("_render_scenes", {})
    if (height, width) not in scenes:
        model = robot.scene_spec().compile()
        robot.hide(model)
        gripper_ids = np.array([
            geom_id
            for geom_id in range(model.ngeom)
            if robot.is_gripper(model, geom_id)
        ])
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        renderer = mujoco.Renderer(model, height=height, width=width)
        scenes[(height, width)] = (model, mujoco.MjData(model), renderer, gripper_ids)
    return scenes[(height, width)]


def _render(qpos, base, intrinsic, height, width, robot=None, camera_to_world=None):
    robot = load_robot() if robot is None else robot
    model, data, renderer, gripper_ids = _scene(height, width, robot)
    robot.place_bases(model, base)
    robot.place_camera(model, intrinsic, height)
    count = len(qpos)
    track = None if camera_to_world is None else robot.camera_track(camera_to_world)
    if track is not None and len(track[0]) != count:
        raise ValueError("Render camera/IK frame count mismatch")
    camera = model.camera(robot.camera)
    rgb = np.zeros((count, height, width, 3), dtype=np.uint8)
    robot_mask = np.zeros((count, height, width), dtype=bool)
    gripper_mask = np.zeros((count, height, width), dtype=bool)
    depth = np.zeros((count, height, width), dtype=np.float32)
    for index in range(count):
        if track is not None:
            camera.pos[:], camera.quat[:] = track[0][index], track[1][index]
        data.qpos[:] = qpos[index]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=robot.camera)
        rgb[index] = renderer.render()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=robot.camera)
        geom = renderer.render()[:, :, 0]
        renderer.disable_segmentation_rendering()
        robot_mask[index] = geom >= 0
        gripper_mask[index] = np.isin(geom, gripper_ids)
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=robot.camera)
        depth[index] = renderer.render()
        renderer.disable_depth_rendering()
    return rgb, robot_mask, gripper_mask, depth

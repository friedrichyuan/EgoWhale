"""Replay saved Piper joints in the reference scene and reproduce its frame validity rules."""

from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .reference import HEIGHT, SIDES, WIDTH

TRACKING_LIMIT_M = 0.05
COVERAGE_LIMIT = 0.70


def stable_runs(valid, fps):
    """Remove short passing runs next to a failure, including at either end of a clip."""
    limit = max(1, round(0.3 * fps))
    result = valid.copy()
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in boundaries.reshape(-1, 2):
        if stop - start < limit and (start > 0 or stop < len(valid)):
            result[start:stop] = False
    return result


def frame_validity(errors, observed, present, contacts, coverage, fps):
    # Absent arms are parked. The reference evaluator assigns their fallback target zero error.
    tracked = (errors <= TRACKING_LIMIT_M) | ~present
    stable = np.column_stack([stable_runs(side, fps) for side in tracked.T])
    # A brief gap in both annotations can pass if the replay still follows both carried targets.
    reference_ok = (observed & tracked).any(axis=1) | (~observed.any(axis=1) & tracked.all(axis=1))
    valid = stable.any(axis=1) & reference_ok & (contacts <= 1) & (coverage <= COVERAGE_LIMIT)
    return stable_runs(valid, fps)


def replay(joints, bases, camera, intrinsic):
    """Measure FK, projected robot coverage and contact counts on the complete source timeline."""
    from ego2robot.processors.robot_inpaint.mujoco_bimanual import MujocoTwinBimanualRobot, _build_bimanual_scene_xml

    count = len(camera)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    params = SimpleNamespace(name="zed", pos=np.zeros(3), ori_wxyz=[1, 0, 0, 0],
                             fov=np.degrees(2 * np.arctan(HEIGHT / (2 * fy))), resolution=(HEIGHT, WIDTH),
                             focalpixel=(fx, fy), principalpixel=(WIDTH / 2 - cx, cy - HEIGHT / 2))
    model = mujoco.MjModel.from_xml_string(_build_bimanual_scene_xml("Piper", np.zeros(3), np.zeros(3),
                                                                      camera_params=params))
    MujocoTwinBimanualRobot._apply_intrinsics(SimpleNamespace(model=model), model.camera("zed").id, params)
    model.vis.global_.offwidth = max(WIDTH, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(HEIGHT, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    # In Ego2Robot's shoulders configuration robot1 is the left arm and robot0 is the right.
    prefixes = ("robot1_", "robot0_")
    sites = [model.site(prefix + "attachment_site").id for prefix in prefixes]
    mounts = [model.body(prefix + "mount") for prefix in prefixes]
    qpos = np.zeros((count, model.nq))
    for side, prefix in enumerate(prefixes):
        addresses = [model.joint(prefix + f"joint{k}").qposadr[0] for k in range(1, 9)]
        qpos[:, addresses] = joints[:, side]

    # Only geoms attached to either robot contribute to coverage or cross-arm contacts.
    geom_side = np.full(model.ngeom, -1, dtype=int)
    for geom, body in enumerate(model.geom_bodyid):
        name = model.body(int(body)).name or ""
        for side, prefix in enumerate(prefixes):
            if name.startswith(prefix):
                geom_side[geom] = side
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:3], scene_option.geomgroup[3:] = 1, 0
    scene_option.sitegroup[:] = 0
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    position = np.empty((count, 2, 3))
    orientation = np.empty((count, 2, 3, 3))
    coverage = np.empty(count)
    contacts = np.zeros(count, dtype=int)
    # C2W uses optical camera axes. MuJoCo looks along -Z with +Y up.
    camera_quat = Rotation.from_matrix(camera[:, :3, :3] * [1, -1, -1]).as_quat()[:, [3, 0, 1, 2]]
    base_quat = {s: Rotation.from_matrix(bases[s][:, :3, :3]).as_quat()[:, [3, 0, 1, 2]] for s in SIDES}
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        renderer.enable_segmentation_rendering()
        for i in range(count):
            for mount, side in zip(mounts, SIDES, strict=True):
                mount.pos[:], mount.quat[:] = bases[side][i, :3, 3], base_quat[side][i]
            model.camera("zed").pos[:], model.camera("zed").quat[:] = camera[i, :3, 3], camera_quat[i]
            data.qpos[:] = qpos[i]
            mujoco.mj_forward(model, data)
            position[i] = data.site_xpos[sites]
            orientation[i] = data.site_xmat[sites].reshape(2, 3, 3)
            pairs = geom_side[data.contact.geom]
            contacts[i] = np.count_nonzero((pairs >= 0).all(axis=1) & (pairs[:, 0] != pairs[:, 1]))
            renderer.update_scene(data, camera="zed", scene_option=scene_option)
            seg = renderer.render()
            pixels = seg[:, :, 0][seg[:, :, 1] == geom_type]
            coverage[i] = np.count_nonzero(geom_side[pixels] >= 0) / (HEIGHT * WIDTH)
    return position, orientation, contacts, coverage

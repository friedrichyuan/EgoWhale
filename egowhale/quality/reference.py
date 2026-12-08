"""Build the pre-IK hand reference in the source world frame, as in the paired evaluation."""

from types import SimpleNamespace

import numpy as np

SIDES = ("left", "right")
FINGERS = ("IndexFinger", "MiddleFinger", "RingFinger", "LittleFinger")
JOINTS = ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")
WIDTH, HEIGHT = 426, 240
BASELINE_REVISION = "244a4ee02f02b2e93e94a81f27963597e0815ce6"


def annotation_layout(source):
    """Use the mask layout of the converted HDF5, independent of its parent directory name."""
    if "vitra/valid" in source:
        return "vitra"
    if "valid_hands" in source:
        return "taco"
    label = source.attrs.get("source_dataset", "")
    if isinstance(label, bytes):
        label = label.decode()
    label = str(label).strip().lower()
    return label if label in ("taco", "vitra") else "egodex"


def hand_reference(source, dataset, camera, intrinsic, fps):
    """Return smoothed grasp centers, filtered observations, and the arms present in this clip."""
    from ego2robot.processors.action_processor import ActionProcessor
    from ego2robot.processors.smoothing_processor import SmoothingProcessor

    # The upstream constructor scans a dataset. Replay needs only its per-hand numerical routines.
    action = ActionProcessor.__new__(ActionProcessor)
    action.bimanual_setup = "shoulders"
    action.grasp_finger_mode = "index_middle"
    action.fps = fps
    action._K = intrinsic
    action._img_w, action._img_h = WIDTH, HEIGHT
    fingers = ("Thumb", *FINGERS) if dataset == "vitra" else (*FINGERS, "Thumb")
    action.KPT_THUMB_TIP, action.KPT_INDEX_TIP, action.KPT_MIDDLE_TIP = (
        (4, 8, 12) if dataset == "vitra" else (20, 4, 8)
    )
    names = ["Hand", *(finger + joint for finger in fingers for joint in JOINTS)]
    world_to_camera = np.linalg.inv(camera)
    extrinsics = {
        "R_c2w": camera[:, :3, :3], "t_c2w": camera[:, :3, 3],
        "R_w2c": world_to_camera[:, :3, :3], "t_w2c": world_to_camera[:, :3, 3],
    }
    count = len(camera)
    targets = np.zeros((count, 2, 3))
    observed = np.zeros((count, 2), dtype=bool)
    indices = np.arange(count)
    flag_key = {"taco": "valid_hands", "vitra": "vitra/valid"}.get(dataset)
    flags = source.get(flag_key) if flag_key else None
    if flags is not None and flags.shape != (count, 2):
        raise ValueError(f"{flag_key} must have one left/right pair per frame")

    for arm, side in enumerate(SIDES):
        paths = [f"transforms/{side}{name}" for name in names]
        if not any(path in source for path in paths):
            continue
        for path in paths:
            if path not in source or source[path].shape != (count, 4, 4):
                raise ValueError(f"Expected one 4x4 hand transform per frame at {path}")
        world = np.stack([source[path][:, :3, 3] for path in paths], axis=1)
        detected = np.isfinite(world).all(axis=(1, 2))
        confidence = source.get(f"confidences/{side}Hand")
        if confidence is not None:
            values = confidence[:].reshape(-1)
            if values.shape != (count,):
                raise ValueError(f"{side}Hand confidence and camera lengths differ")
            detected &= values > 0
        if flags is not None:
            detected &= flags[:, arm].astype(bool)
        if not detected.any():
            continue
        points = np.einsum("nij,nkj->nki", extrinsics["R_w2c"], world) + extrinsics["t_w2c"][:, None, :]
        sequence = SimpleNamespace(kpts_3d=np.where(detected[:, None, None], points, 0.0), hand_detected=detected)
        raw, valid = action._process_hand_sequence_with_extrinsics(sequence, extrinsics, is_left=side == "left")
        refined = action._refine_actions(sequence, raw, indices, side, hand_valid_world=valid)
        targets[:, arm] = SmoothingProcessor.gaussian_process_smoothing(refined.ee_pts)
        observed[:, arm] = detected & valid

    present = (observed.sum(axis=0) >= 3) & np.any(np.abs(targets) > 1e-5, axis=(0, 2))
    return targets, observed, present

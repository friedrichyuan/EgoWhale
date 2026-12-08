"""Curate a synthesized episode using the calibrated dual-Piper replay protocol."""

import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from egowhale.media import video_shape
from egowhale.paths import BASE, COMPOSITE, IK, PREFIX, QUALITY
from egowhale.quality.actions import episode_pass, motion_flags
from egowhale.quality.checks import frame_validity, replay
from egowhale.quality.reference import BASELINE_REVISION, HEIGHT, SIDES, WIDTH, annotation_layout, hand_reference
from egowhale.quality.vlm import audit_video, source_instruction
from egowhale.robots import load_robot
from egowhale.robots.motion import prefix_length, read_base_placement
from egowhale.step import Step

PROTOCOL = "paper-dual-piper-v1"


def l3_enabled():
    return bool(os.environ.get("EGOWHALE_VLM_BASE_URL", "").strip().rstrip("/"))


class Curate(Step):
    name = "curate"
    needs = (IK, BASE, COMPOSITE)
    makes = (QUALITY,)

    def __init__(self, robot="arx"):
        super().__init__()
        self.robot = load_robot(robot)

    def reusable(self, src, dst):
        return self.report_current(src, dst, self.robot.name)

    @staticmethod
    def report_current(src, dst, robot):
        # Older reports use episode-local L2 limits. They must be recomputed on resume.
        try:
            report = json.loads((dst / QUALITY).read_text(encoding="utf-8"))
            if (not isinstance(report, dict) or report.get("protocol") != PROTOCOL
                    or report.get("robot") != robot or report.get("inputs") != input_signature(src, dst)):
                return False
            if robot != "piper":
                return report.get("status") == "unsupported_robot"
            if report.get("status") not in ("measured", "unscorable") or "keep" not in report:
                return False
            requested = l3_enabled()
            if report.get("l3_requested") is not requested:
                return False
            if requested and report.get("description"):
                return report.get("vlm", {}).get("status") == "ok"
            return True
        except (OSError, ValueError, AttributeError):
            return False

    def run(self, src, dst):
        src, dst = Path(src), Path(dst)
        inputs = input_signature(src, dst)
        if self.robot.name == "piper":
            requested = l3_enabled()
            report = assess(src, dst, run_l3=requested)
            report["l3_requested"] = requested
        else:
            report = {"status": "unsupported_robot", "reason": "This replay and calibration cover dual Piper",
                      "l1_pass": None, "l1_l2_pass": None, "l3_pass": None, "l1_l2_l3_pass": None,
                      "keep": None, "vlm": {"status": "skipped", "reason": "Unsupported robot"}}
        report.update(protocol=PROTOCOL, robot=self.robot.name, inputs=inputs)
        output = dst / QUALITY
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
            stage = Path(stream.name)
        try:
            stage.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(stage, output)
        finally:
            stage.unlink(missing_ok=True)
        print(f"  {report['status']}: L1={report['l1_pass']}, L1+L2={report['l1_l2_pass']}, L3={report['l3_pass']}")


def input_signature(src, dst):
    paths = [src, src.with_suffix(".mp4"), dst / IK, dst / BASE, dst / COMPOSITE]
    if (dst / PREFIX).is_file():
        paths.append(dst / PREFIX)
    return [[p.name, stat.st_size, stat.st_mtime_ns] for p in paths for stat in (p.stat(),)]


def load_joints(path, count, fps):
    with np.load(path) as motion:
        names = motion["joint_names"].astype(str).tolist()
        if len(names) != len(set(names)):
            raise ValueError("IK joint names must be unique")
        # Name-based indexing also accepts a different serialization order.
        columns = [[names.index(f"{side}_joint{n}") for n in range(1, 9)] for side in SIDES]
        positions = motion["joint_positions"]
        if positions.shape != (count, len(names)) or not np.isfinite(positions).all():
            raise ValueError("Expected one finite, named Piper joint vector per source frame")
        if "fps" in motion and not np.isclose(float(motion["fps"]), fps, rtol=1e-5):
            raise ValueError("IK and source FPS differ")
        return positions[:, columns]


def assess(source, directory, run_l3=False):
    source_video = source.with_suffix(".mp4")
    frames, src_h, src_w, fps = video_shape(source_video)
    if min(frames, src_h, src_w) <= 0:
        raise ValueError("Empty source video or invalid dimensions")
    composite = directory / COMPOSITE
    rendered, _, _, render_fps = video_shape(composite)
    if rendered != frames + prefix_length(directory) - 1 or not np.isclose(render_fps, fps, rtol=1e-5):
        raise ValueError("Composite and source timelines differ after accounting for the approach prefix")
    joints = load_joints(directory / IK, frames, fps)
    bases, frame = read_base_placement(directory / BASE)
    if not isinstance(bases, dict) or set(bases) != set(SIDES):
        raise ValueError("Expected the left and right Piper base transforms")
    with h5py.File(source) as h5:
        camera = np.asarray(h5["transforms/camera"], dtype=np.float64)
        intrinsic = np.asarray(h5["camera/intrinsic"], dtype=np.float64)
        if camera.shape != (frames, 4, 4) or not np.isfinite(camera).all():
            raise ValueError("Expected one finite camera-to-world transform per source frame")
        if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
                or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0):
            raise ValueError("Expected a finite 3x3 intrinsic matrix with positive focal lengths")
        if "egowhale_fps" in h5.attrs and not np.isclose(float(h5.attrs["egowhale_fps"]), fps, rtol=1e-5):
            raise ValueError("Annotation and source video FPS differ")
        intrinsic[:2] *= np.array([[WIDTH / src_w], [HEIGHT / src_h]])
        dataset = annotation_layout(h5)
        target, observed, present = hand_reference(h5, dataset, camera, intrinsic, fps)
        instruction = source_instruction(h5.attrs, dataset)
    for side in SIDES:
        base = bases[side]
        if base.shape != (4, 4) or not np.isfinite(base).all():
            raise ValueError(f"Invalid {side} base transform")
        bases[side] = camera @ base if frame == "camera" else np.broadcast_to(base, camera.shape)

    report = {
        "reference_revision": BASELINE_REVISION, "dataset": dataset,
        "episode": source.stem, "frames": frames, "fps": fps, "description": instruction,
        "observed_frames": dict(zip(SIDES, observed.sum(axis=0).tolist(), strict=True)),
        "l1_pass": None, "l1_l2_pass": None, "l3_pass": None, "l1_l2_l3_pass": None,
    }
    if present.any():
        position, rotation, contacts, coverage = replay(joints, bases, camera, intrinsic)
        errors = np.linalg.norm(position - target, axis=-1)
        if not np.isfinite(errors[:, present]).all():
            raise ValueError("Non-finite tracking error for a present arm")
        valid = frame_validity(errors, observed, present, contacts, coverage, fps)
        flags = motion_flags(position, rotation, joints[..., 6] - joints[..., 7], camera[:, :3, :3], valid, fps)
        kept = valid & ~np.logical_or.reduce(list(flags.values()))
        report.update(
            status="measured", l1_pass=episode_pass(valid), l1_l2_pass=episode_pass(kept),
            l1_valid_frames=int(valid.sum()), l1_l2_valid_frames=int(kept.sum()),
            l1=valid.tolist(), valid=kept.tolist(), cross_arm_contacts=contacts.tolist(),
            invalid_ratio=float((~kept).mean()), hand_valid=observed.tolist(),
            mean_tracking_error_m=float(errors[:, present].mean()),
            robot_coverage=coverage.tolist(),
            tracking_error_m={side: errors[:, i].tolist() if present[i] else None for i, side in enumerate(SIDES)},
            l2_flagged_frames={key: np.flatnonzero(mask).tolist() for key, mask in flags.items()},
        )
    else:
        report.update(status="unscorable", reason="Neither arm has a usable source hand reference")
    audit = audit_video(composite, instruction) if run_l3 else {"status": "skipped", "reason": "L3 not requested"}
    report["vlm"] = audit
    if audit["status"] == "ok":
        report["l3_pass"] = audit["is_consistent"]
    if report["l1_l2_pass"] is not None and report["l3_pass"] is not None:
        report["l1_l2_l3_pass"] = report["l1_l2_pass"] and report["l3_pass"]
    report["keep"] = report["l1_l2_pass"]
    if run_l3 and report["keep"] is True:
        report["keep"] = report["l3_pass"]
    return report

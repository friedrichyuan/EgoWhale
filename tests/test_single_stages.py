"""Offline single-stage unit and data-contract tests for Retarget, Segment, Inpaint, Depth, Render, and Composite.

All tests use synthetic HDF5/MP4 fixtures and lightweight model mocks so every stage's I/O schema,
coordinate/geometry math, piece resumption, and depth-aware compositing run on CPU without GPUs,
model checkpoints, or external datasets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from egowhale import paths
from egowhale.action import retarget
from egowhale.media import load_masks, read_rgb, save_depth, save_masks, video_shape, write_rgb
from egowhale.pieces import piece_dir, plan
from egowhale.step import Result, execute
from egowhale.visual import composite, depth, inpaint, paint, render, segment, sttn
from tests import reference_retarget as reference


def _make_annotated_episode(
    root: Path,
    frames: int = 25,
    height: int = 64,
    width: int = 96,
    fps: float = 24.0,
) -> Path:
    """Create a synthetic `<task>/<episode>.{hdf5,mp4}` pair with valid 3D left/right hand trajectories."""
    src = root / "demo_task" / "0.hdf5"
    src.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, 1.0, frames, dtype=np.float64)

    intrinsic = np.array([[80.0, 0.0, width / 2.0], [0.0, 80.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    camera = np.repeat(np.eye(4, dtype=np.float64)[None], frames, axis=0)
    # Smooth camera translation along X so world-to-camera projection is nontrivial.
    camera[:, 0, 3] = 0.05 * t

    def pose_track(xyz: np.ndarray) -> np.ndarray:
        mats = np.repeat(np.eye(4, dtype=np.float64)[None], frames, axis=0)
        mats[:, :3, 3] = xyz
        return mats

    with h5py.File(src, "w") as h5:
        h5.create_dataset("camera/intrinsic", data=intrinsic)
        h5.create_dataset("transforms/camera", data=camera)
        for side, x_base in (("left", -0.15), ("right", 0.15)):
            motion_x = x_base + 0.03 * np.sin(2.0 * np.pi * t)
            z_depth = np.full(frames, 0.60)
            # Non-collinear wrist, thumb, index, and middle tips forming a valid parallel-jaw frame.
            joints = {
                "Hand": np.stack([motion_x, np.full(frames, 0.10), z_depth], axis=1),
                "ThumbTip": np.stack([motion_x + 0.03, np.full(frames, 0.00), z_depth], axis=1),
                "IndexFingerTip": np.stack([motion_x - 0.03, np.full(frames, -0.01), z_depth], axis=1),
                "MiddleFingerTip": np.stack([motion_x - 0.03, np.full(frames, 0.01), z_depth], axis=1),
                # Additional finger joints so Depth._hand_points sees >= 10 visible joints per frame.
                "IndexFingerIntermediateTip": np.stack([motion_x - 0.02, np.full(frames, 0.02), z_depth], axis=1),
                "MiddleFingerIntermediateTip": np.stack([motion_x - 0.02, np.full(frames, 0.03), z_depth], axis=1),
                "RingFingerTip": np.stack([motion_x - 0.02, np.full(frames, 0.04), z_depth], axis=1),
                "LittleFingerTip": np.stack([motion_x - 0.01, np.full(frames, 0.05), z_depth], axis=1),
            }
            for suffix, coords in joints.items():
                h5.create_dataset(f"transforms/{side}{suffix}", data=pose_track(coords))

    # Deterministic patterned RGB video matching frame count and FPS.
    grid_y = np.linspace(20, 220, height, dtype=np.uint8)[None, :, None, None]
    grid_x = np.linspace(10, 200, width, dtype=np.uint8)[None, None, :, None]
    time_c = (np.arange(frames, dtype=np.uint8) * 3)[:, None, None, None]
    rgb = np.broadcast_to(grid_y, (frames, height, width, 1))
    rgb = np.concatenate(
        [
            rgb,
            np.broadcast_to(grid_x, (frames, height, width, 1)),
            np.broadcast_to(time_c, (frames, height, width, 1)),
        ],
        axis=-1,
    ).copy()
    write_rgb(src.with_suffix(".mp4"), rgb, fps)
    return src


# ---------------------------------------------------------------------------
# 1. Retarget stage: geometry, CPU/GPU parity, Savitzky-Golay/SLERP, schema
# ---------------------------------------------------------------------------


def test_retarget_stage_matches_reference_and_handles_missing_spans(tmp_path, monkeypatch):
    src = _make_annotated_episode(tmp_path, frames=25, fps=24.0)
    # Inject a degenerate/missing 3-frame gap on the left hand (thumb == index == middle -> opening == 0).
    with h5py.File(src, "a") as h5:
        for tip in ("ThumbTip", "IndexFingerTip", "MiddleFingerTip"):
            h5[f"transforms/left{tip}"][10:13, :3, 3] = h5["transforms/leftHand"][10:13, :3, 3]

    for fn_name in ("tensor", "full", "zeros", "ones", "arange"):
        orig_fn = getattr(torch, fn_name)
        monkeypatch.setattr(
            retarget.torch,
            fn_name,
            lambda *args, _fn=orig_fn, **kwargs: _fn(*args, **{k: v for k, v in kwargs.items() if k != "device"}),
        )

    dst = tmp_path / "out"
    stage = retarget.Retarget()
    stage.run(src, dst)

    out_file = dst / paths.GRIPPER
    assert out_file.is_file()
    with np.load(out_file) as saved:
        assert set(saved.files) == {"position", "rotation", "width", "valid", "intrinsic", "fps"}
        pos = saved["position"]
        rot = saved["rotation"]
        wid = saved["width"]
        val = saved["valid"]
        assert pos.shape == (25, 2, 3) and pos.dtype == np.float32
        assert rot.shape == (25, 2, 3, 3) and rot.dtype == np.float32
        assert wid.shape == (25, 2) and wid.dtype == np.float32
        assert val.shape == (25, 2) and val.dtype == bool
        assert float(saved["fps"]) == pytest.approx(24.0)

    # Gap frames [10, 13) on left hand must be marked invalid with NaN geometry; right hand stays valid throughout.
    assert not val[10:13, 0].any()
    assert val[:10, 0].all() and val[13:, 0].all() and val[:, 1].all()
    assert np.isnan(pos[10:13, 0]).all() and np.isnan(rot[10:13, 0]).all() and np.isnan(wid[10:13, 0]).all()

    # All valid rotation matrices must be right-handed orthonormal frames (det == +1).
    valid_rots = rot[val]
    np.testing.assert_allclose(
        valid_rots @ np.swapaxes(valid_rots, -1, -2),
        np.broadcast_to(np.eye(3), valid_rots.shape),
        atol=1e-5,
    )
    np.testing.assert_allclose(np.linalg.det(valid_rots), np.ones(len(valid_rots)), atol=1e-5)

    # Exact parity against the frame-by-frame CPU reference implementation.
    cpu_pos, cpu_rot, cpu_wid, cpu_val, _ = reference.episode(src)
    exp_pos, exp_rot, exp_wid = reference.smooth(cpu_pos, cpu_rot, cpu_wid, cpu_val)
    np.testing.assert_array_equal(val, cpu_val)
    np.testing.assert_allclose(pos[val], exp_pos[val], atol=1e-5)
    np.testing.assert_allclose(rot[val], exp_rot[val], atol=1e-5)
    np.testing.assert_allclose(wid[val], exp_wid[val], atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Segment stage: bit-packed masks, aspect resize, per-piece & batch consume
# ---------------------------------------------------------------------------


def test_masks_bitpack_roundtrip_non_byte_aligned(tmp_path):
    rng = np.random.default_rng(7)
    masks = rng.random((5, 23, 37)) > 0.65
    target = tmp_path / "visual" / "masks.npz"
    save_masks(target, masks)
    restored = load_masks(target)
    assert restored.dtype == bool and restored.shape == masks.shape
    np.testing.assert_array_equal(restored, masks)


def test_segment_stage_piece_execution_and_batch_consume(tmp_path, monkeypatch):
    src = _make_annotated_episode(tmp_path, frames=6, height=48, width=64)
    dst = tmp_path / "out"
    spans = plan(src, dst, limit=3)
    assert spans == [(0, 3), (3, 6)]

    # Test _fit downsampling when short side exceeds _SHORT (480).
    big_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    big_mask = np.ones((720, 1280), dtype=np.uint8)
    small_f, small_m, orig_wh = segment._fit(big_frame, big_mask)
    assert orig_wh == (1280, 720)
    assert small_f.shape[0] == 480 and small_f.shape[1] % 16 == 0
    assert small_m.shape == small_f.shape[:2]

    # Mock SAM3 + Cutie tracker so Segment runs deterministically offline.
    monkeypatch.setattr(segment, "load_tracker", lambda: ("mock_sam3", "mock_cutie"))

    def fake_segment_video(proc, cutie, frames):
        assert proc == "mock_sam3" and cutie == "mock_cutie"
        out = np.zeros(frames.shape[:3], dtype=bool)
        out[:, 12:36, 16:48] = True
        return out

    monkeypatch.setattr(segment, "segment_video", fake_segment_video)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=lambda obj: obj))

    node = segment.Segment()
    # Run piece 0 serially via execute(), then verify second call skips completed output.
    first = execute(node, src, dst, index=0)
    assert first.ran and first.error == ""
    assert execute(node, src, dst, index=0) == Result(False)

    # Run piece 1 through the Ray batch prepare -> consume -> store path, alongside a failed item.
    where_1, start_1, stop_1 = node.piece(dst, 1)
    prepared = node.prepare(src, where_1, start_1, stop_1)
    prepared["ok"] = True
    bad_item = {"ok": False, "error": "corrupt clip"}
    batch_out = node.consume({"items": [bad_item, prepared]}, budget=None)
    assert not batch_out["results"][0].ran and batch_out["results"][0].error == "corrupt clip"
    assert batch_out["results"][1].ran
    assert len(batch_out["save_ref"]) == 1
    node.store(batch_out["save_ref"][0])

    for idx in (0, 1):
        loaded = load_masks(piece_dir(dst, idx, 2) / paths.MASKS)
        assert loaded.shape == (3, 48, 64)
        assert loaded[:, 12:36, 16:48].all()
        assert not loaded[:, :10, :10].any()


# ---------------------------------------------------------------------------
# 3. Inpaint stage: 16px crop box, paste-back fidelity, STTN & ProPainter paths
# ---------------------------------------------------------------------------


def test_inpaint_crop_box_and_sttn_propainter_stage_contracts(tmp_path, monkeypatch):
    src = _make_annotated_episode(tmp_path, frames=4, height=64, width=96, fps=20.0)
    dst = tmp_path / "out"
    plan(src, dst, limit=10)

    # Empty mask falls back to full frame; active mask snaps to 16-pixel boundaries with margin.
    empty = np.zeros((4, 64, 96), dtype=bool)
    assert paint.crop_box(empty) == (0, 64, 0, 96)

    masks = np.zeros((4, 64, 96), dtype=bool)
    masks[:, 20:30, 36:52] = True
    y0, y1, x0, x1 = paint.crop_box(masks)
    assert (y0 % 16 == 0) and (x0 % 16 == 0)
    assert (y1 == 64 or y1 % 16 == 0) and (x1 == 96 or x1 % 16 == 0)
    assert y0 <= 20 and y1 >= 30 and x0 <= 36 and x1 >= 52
    save_masks(dst / paths.MASKS, masks)

    # Verify ProPainter crop-and-paste path writes half-resolution video and pastes into the crop box.
    monkeypatch.setattr(
        paint,
        "load_models",
        lambda weight_dir, device=None: {"device": "cpu"},
    )
    monkeypatch.setattr(
        paint,
        "paint_clips",
        lambda held, clips: [np.full((len(c["frames"][0]), c["out_size"][1], c["out_size"][0], 3), 250, dtype=np.uint8) for c in clips],
    )
    pp_node = inpaint.Inpaint("propainter")
    pp_node.run_piece(src, dst, 0)
    painted_frames, out_fps = read_rgb(dst / paths.INPAINT)
    assert painted_frames.shape == (4, 32, 48, 3)
    assert out_fps == pytest.approx(20.0)

    # Verify STTN full-frame batch consume path + OOM budget halving.
    (dst / paths.INPAINT).unlink()
    monkeypatch.setattr(sttn, "load_model", lambda device="cpu": {"device": "cpu"})
    calls = []

    def fake_sttn_paint(held, clips):
        calls.append(len(clips))
        if len(clips) > 1:
            raise RuntimeError("CUDA out of memory")
        c = clips[0]
        return [np.full((c["frames"].shape[1], c["out_size"][1], c["out_size"][0], 3), 128, dtype=np.uint8)]

    monkeypatch.setattr(sttn, "paint_clips", fake_sttn_paint)
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=lambda obj: obj))

    sttn_node = inpaint.Inpaint("sttn")
    clip_a = {**sttn_node.prepare(src, dst, 0, 4), "ok": True}
    clip_b = {**sttn_node.prepare(src, dst, 0, 4), "ok": True, "dst": str(tmp_path / "second_inpaint.mp4")}
    res = sttn_node.consume({"items": [clip_a, clip_b]}, budget=8)
    assert calls[0] == 2  # First tried both together, then halved on OOM.
    assert all(r.ran for r in res["results"])
    assert res["budget"] == 4
    sttn_node.store(res["save_ref"][0])
    assert video_shape(dst / paths.INPAINT)[:3] == (4, 32, 48)


# ---------------------------------------------------------------------------
# 4. Depth stage: 3D hand scale calibration, outlier rejection, 3-tier fallback
# ---------------------------------------------------------------------------


def test_depth_hand_scale_and_three_tier_calibration_hierarchy(tmp_path, monkeypatch):
    src = _make_annotated_episode(tmp_path, frames=4, height=64, width=96)
    dst = tmp_path / "out"
    plan(src, dst, limit=10)

    # Verify _hand_points projects synthetic joints (at Z = 0.60 m) into half-size image bounds.
    pts = depth._hand_points(src, start=0, count=4)
    assert len(pts) >= 40  # 16 hand/finger joints per frame x 4 frames
    np.testing.assert_allclose(pts[:, 3], 0.60, atol=1e-5)

    # _hand_scale recovers exact 2.0x scale from unscaled 0.30 depth, and ignores <20% occluded outliers.
    rel_depth = np.full((4, 32, 48), 0.30, dtype=np.float32)
    pts_with_outliers = pts.copy()
    pts_with_outliers[:3, 3] = 0.12  # Simulated foreground occluder on 3 joints
    assert depth._hand_scale(rel_depth, pts_with_outliers) == pytest.approx(2.0, rel=1e-4)
    # Too few joints (< _HAND_MIN = 10) must return None instead of a noisy scale.
    assert depth._hand_scale(rel_depth, pts[:5]) is None

    # Exercise Depth.estimate across 2 windows (window=2 on 4 frames):
    #   - Piece A: window 0 has rich hand joints (scale = 2.0), window 1 has no hands -> borrows piece median 2.0!
    #   - Piece B: neither window has hands -> falls back to camera trajectory scale (3.5)!
    monkeypatch.setattr(depth, "load_model", lambda: "mock_da3")
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=lambda obj: obj))

    def fake_forward_ready(views, model):
        assert model == "mock_da3"
        outputs = []
        for view in views:
            raw = np.ones((len(view["images"]), *view["size"]), dtype=np.float32) * 0.30
            outputs.append((raw, depth._hand_scale(raw, view["hand"]), 3.5))
        return outputs

    monkeypatch.setattr(depth, "_forward_ready", fake_forward_ready)

    hand_window0_only = pts[pts[:, 0] < 2].copy()
    piece_a = {
        "ok": True,
        "images": np.zeros((4, 3, 28, 42), dtype=np.float32),
        "extrinsics": np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0),
        "intrinsics": np.repeat(np.eye(3, dtype=np.float32)[None], 4, axis=0),
        "size": (32, 48),
        "hand": hand_window0_only,
        "dst": str(dst / paths.DEPTH),
    }
    piece_b = {
        **piece_a,
        "hand": np.zeros((0, 4), dtype=np.float64),
        "dst": str(tmp_path / "fallback_depth.npz"),
    }

    node = depth.Depth(window=2)
    results, saves, _ = node.estimate([piece_a, piece_b], budget=16)
    assert all(r.ran for r in results)
    # Piece A: window 0 directly calibrated to 0.30 * 2.0 = 0.60 m; window 1 borrowed 2.0 -> also 0.60 m!
    np.testing.assert_allclose(saves[0]["depth"], 0.60, atol=1e-5)
    # Piece B: no hand joints anywhere in piece -> used camera trajectory scale 0.30 * 3.5 = 1.05 m!
    np.testing.assert_allclose(saves[1]["depth"], 1.05, atol=1e-5)

    node.store(saves[0])
    with np.load(dst / paths.DEPTH) as saved_depth:
        assert saved_depth["depth"].shape == (4, 32, 48)
        assert saved_depth["depth"].dtype == np.float32


# ---------------------------------------------------------------------------
# 5. Render & Composite: render.npz contract and depth-aware gripper occlusion
# ---------------------------------------------------------------------------


def test_render_serialization_and_composite_depth_occlusion_rules(tmp_path):
    dst = tmp_path / "episode_out"
    spans = [(0, 2), (2, 4)]
    dst.mkdir(parents=True)
    (dst / paths.PIECES).write_text(json.dumps({"frames": 4, "limit": 2, "pieces": spans}))
    # Approach prefix of P = 3 frames -> piece 0 renders 3 + (2 - 1) = 4 frames; total composite = 4 + 2 = 6 frames.
    (dst / "action").mkdir()
    np.savez_compressed(dst / paths.PREFIX, joint_names=np.array(["j1"]), joint_positions=np.zeros((3, 1), np.float32))

    h, w = 16, 16
    bg_color = np.array([30, 40, 50], dtype=np.uint8)
    robot_color = np.array([220, 100, 20], dtype=np.uint8)

    for idx, (start, stop) in enumerate(spans):
        where = piece_dir(dst, idx, len(spans))
        (where / "visual").mkdir(parents=True, exist_ok=True)
        n_bg = stop - start
        n_render = (3 + n_bg - 1) if idx == 0 else n_bg

        # Save inpainted background video (used via monkeypatched lossless reader below to avoid mp4v YUV drift).
        bg = np.broadcast_to(bg_color, (n_bg, h, w, 3)).copy()
        write_rgb(where / paths.INPAINT, bg, fps=24.0)

        # Construct synthetic render output covering all 4 compositing cases:
        #   - Quadrant (2:6, 2:6)  : Arm (robot=True, gripper=False), robot_depth=0.80, scene_depth=0.40 -> ARM ALWAYS VISIBLE
        #   - Quadrant (2:6, 10:14): Gripper behind real object (scene=0.40 < robot=0.80, hand=False) -> OCCLUDED (background)
        #   - Quadrant (10:14, 2:6): Gripper in front of scene (scene=0.90 > robot=0.50, hand=False) -> VISIBLE (robot)
        #   - Quadrant (10:14, 10:14): Gripper where human hand was removed (scene=0.40 < robot=0.80, hand=True) -> VISIBLE (robot)
        rgb = np.broadcast_to(robot_color, (n_render, h, w, 3)).copy()
        robot_mask = np.zeros((n_render, h, w), dtype=bool)
        gripper_mask = np.zeros((n_render, h, w), dtype=bool)
        robot_depth = np.full((n_render, h, w), 0.80, dtype=np.float32)

        robot_mask[:, 2:6, 2:6] = True  # Arm only
        robot_mask[:, 2:6, 10:14] = True
        gripper_mask[:, 2:6, 10:14] = True  # Gripper behind real object
        robot_mask[:, 10:14, 2:6] = True
        gripper_mask[:, 10:14, 2:6] = True  # Gripper in front of scene
        robot_depth[:, 10:14, 2:6] = 0.50
        robot_mask[:, 10:14, 10:14] = True
        gripper_mask[:, 10:14, 10:14] = True  # Gripper overlapping removed human hand

        part = render._postprocess(rgb, robot_mask, gripper_mask, robot_depth)
        np.savez_compressed(where / paths.RENDER, rgb=rgb, part=part, depth=robot_depth)

        # Verify load_render contract: background RGB & non-gripper depth were zeroed by _postprocess.
        r_rgb, r_mask, g_mask, r_depth = render.load_render(where / paths.RENDER)
        assert not r_rgb[:, 0, 0].any()
        assert (r_depth[~g_mask] == 0).all()
        np.testing.assert_array_equal(r_mask, robot_mask)
        np.testing.assert_array_equal(g_mask, gripper_mask)

        scene_depth = np.full((n_bg, h, w), 0.40, dtype=np.float32)
        scene_depth[:, 10:14, 2:6] = 0.90
        save_depth(where / paths.DEPTH, scene_depth)

        hand_masks = np.zeros((n_bg, h, w), dtype=bool)
        hand_masks[:, 10:14, 10:14] = True
        save_masks(where / paths.MASKS, hand_masks)

    # Test pixel-exact _composite rules directly before MP4 lossy compression.
    bg_direct = np.broadcast_to(bg_color, (1, h, w, 3)).copy()
    r_rgb, r_mask, g_mask, r_depth = render.load_render(piece_dir(dst, 1, 2) / paths.RENDER)
    s_depth = np.load(piece_dir(dst, 1, 2) / paths.DEPTH)["depth"][:1]
    h_mask = load_masks(piece_dir(dst, 1, 2) / paths.MASKS)[:1]
    out_frame = composite._composite(bg_direct, r_rgb[:1], r_mask[:1], g_mask[:1], r_depth[:1], s_depth, h_mask)[0]

    np.testing.assert_array_equal(out_frame[0, 0], bg_color)        # Unmasked background
    np.testing.assert_array_equal(out_frame[4, 4], robot_color)     # Arm ignores depth and pastes over background
    np.testing.assert_array_equal(out_frame[4, 12], bg_color)       # Gripper occluded by closer real object
    np.testing.assert_array_equal(out_frame[12, 4], robot_color)    # Gripper closer than scene object -> visible
    np.testing.assert_array_equal(out_frame[12, 12], robot_color)   # Gripper inside dilated hand mask -> visible

    # Run full Composite stage across both pieces + 3-frame prefix and verify output video timeline (4 + 3 - 1 = 6).
    composite.Composite().run(tmp_path / "unused.hdf5", dst)
    final_path = dst / paths.COMPOSITE
    assert final_path.is_file()
    count, out_h, out_w, out_fps = video_shape(final_path)
    assert (count, out_h, out_w) == (6, h, w)
    assert out_fps == pytest.approx(24.0)

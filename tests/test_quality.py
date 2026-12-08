"""Quality levels that need no scene: run erosion, action statistics, and report reuse."""

from __future__ import annotations

import json

import numpy as np

from egowhale.paths import QUALITY

from egowhale.quality import actions, checks
from egowhale.quality.curate import PROTOCOL, Curate


def test_stabilization_removes_short_runs_next_to_invalid_frames():
    valid = np.array([True] * 3 + [False] + [True] * 8 + [False] + [True] * 20)
    out = checks.stable_runs(valid, fps=30)
    assert not out[:13].any()
    assert out[-20:].all()
    assert checks.stable_runs(np.ones(3, dtype=bool), fps=30).all()


def test_l2_flags_only_at_the_end_of_valid_windows():
    frames = 6
    position = np.zeros((frames, 2, 3))
    position[2:, 0, 0] = 10
    rotation = np.broadcast_to(np.eye(3), (frames, 2, 3, 3))
    camera = np.broadcast_to(np.eye(3), (frames, 3, 3))
    width = np.full((frames, 2), 0.05)
    valid = np.ones(frames, dtype=bool)
    flags = actions.motion_flags(position, rotation, width, camera, valid, 18)
    np.testing.assert_array_equal(np.flatnonzero(flags["action_0"]), [2])
    valid[1] = False
    flags = actions.motion_flags(position, rotation, width, camera, valid, 18)
    assert not flags["action_0"].any()


def test_episode_fails_at_exactly_sixty_percent_invalid():
    assert not actions.episode_pass(np.array([True, True, False, False, False]))
    assert actions.episode_pass(np.array([True, True, True, False, False]))


def test_report_reuse_requires_current_protocol_and_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr("egowhale.quality.curate.input_signature", lambda *_: [])
    report_path = tmp_path / QUALITY
    report_path.parent.mkdir()
    report = {"protocol": "paper-dual-piper-v1", "robot": "piper", "inputs": [],
              "status": "measured", "keep": True}
    report_path.write_text(json.dumps(report))
    assert not Curate.report_current(tmp_path, tmp_path, "piper")
    report["protocol"] = PROTOCOL
    report_path.write_text(json.dumps(report))
    assert Curate.report_current(tmp_path, tmp_path, "piper")
    report["inputs"] = ["stale"]
    report_path.write_text(json.dumps(report))
    assert not Curate.report_current(tmp_path, tmp_path, "piper")

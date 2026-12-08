"""Quality levels that need no scene: run erosion, action statistics, and parsing the VLM's reply."""

from __future__ import annotations

import numpy as np

from egowhale.quality import actions, checks, vlm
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


def test_verdict_reads_json_inside_text_and_tolerates_garbage():
    reply = 'Sure. {"is consistent": false, "confidence": 0.8, "reasoning": "wrong object"} done'
    assert vlm._verdict(reply) == {"status": "ok", "is_consistent": False, "confidence": 0.8, "reasoning": "wrong object"}
    assert vlm._verdict("no json here")["status"] == "error"
    assert vlm._verdict("{not: json}")["status"] == "error"


def test_audit_without_an_endpoint_is_skipped(monkeypatch, tmp_path):
    monkeypatch.delenv("EGOWHALE_VLM_BASE_URL", raising=False)
    assert vlm.audit_video(tmp_path / "none.mp4", "task")["status"] == "skipped"


def test_source_instruction_uses_dataset_policy():
    attrs = {"task": "fold or unfold", "llm_type": "reversible", "llm_description": "fold",
             "llm_description2": "unfold", "which_llm_description": 2}
    assert vlm.source_instruction(attrs, "egodex") == "unfold"
    assert vlm.source_instruction(attrs, "taco") == "fold or unfold"
    assert vlm.source_instruction(attrs, "vitra") == "fold or unfold"
    del attrs["which_llm_description"]
    assert vlm.source_instruction(attrs, "egodex") is None


def test_report_reuse_tracks_l3_mode_and_retries_errors(monkeypatch, tmp_path):
    import json

    from egowhale.paths import QUALITY

    monkeypatch.setattr("egowhale.quality.curate.input_signature", lambda *_: [])
    report_path = tmp_path / QUALITY
    report_path.parent.mkdir()
    report = {"protocol": PROTOCOL, "robot": "piper", "inputs": [], "status": "measured",
              "description": "fold", "keep": True}
    report_path.write_text(json.dumps(report))
    monkeypatch.delenv("EGOWHALE_VLM_BASE_URL", raising=False)
    assert not Curate.report_current(tmp_path, tmp_path, "piper")
    report.update(l3_requested=False, vlm={"status": "skipped"})
    report_path.write_text(json.dumps(report))
    assert Curate.report_current(tmp_path, tmp_path, "piper")
    monkeypatch.setenv("EGOWHALE_VLM_BASE_URL", "http://127.0.0.1:8046/v1")
    assert not Curate.report_current(tmp_path, tmp_path, "piper")
    report.update(l3_requested=True, vlm={"status": "error"})
    report_path.write_text(json.dumps(report))
    assert not Curate.report_current(tmp_path, tmp_path, "piper")
    report.update(vlm={"status": "ok"})
    report_path.write_text(json.dumps(report))
    assert Curate.report_current(tmp_path, tmp_path, "piper")

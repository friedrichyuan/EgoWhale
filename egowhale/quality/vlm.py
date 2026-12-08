"""Optional Appendix A video audit against the original task instruction."""

import base64
import json
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

PROMPT = """You are evaluating whether a manipulation video matches its text description.
This is a ROBOT manipulation dataset. "Hand" refers to the robot's gripper/end-effector.
Many tasks use FAKE or SIMULATED objects as stand-ins for real objects. This is EXPECTED.
Task Description: {description}
Determine if the robot's actions match the described task.
Flag MAJOR MISMATCHES: wrong action type, wrong object category, wrong target location, or failed execution.
Be tolerant of: fake/toy objects, minor appearance variations, small spatial deviations, different grasping approaches.
Respond in JSON: {"is_consistent": true/false, "confidence": 0.0-1.0, "reasoning": "..."}
"""

MODEL = "Qwen/Qwen3.5-4B"


def audit_video(video, instruction):
    """Send a full, 4 fps composite to the explicitly configured video-capable local or hosted endpoint."""
    if not instruction:
        return {"status": "skipped", "reason": "No unambiguous source task instruction"}
    endpoint = os.environ.get("EGOWHALE_VLM_BASE_URL", "").strip().rstrip("/")
    if not endpoint:
        return {"status": "skipped", "reason": "Set EGOWHALE_VLM_BASE_URL to a video-capable endpoint"}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "sample.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-an", "-vf",
                "fps=4,scale=426:240:force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(clip),
            ], check=True, capture_output=True, timeout=120)
            encoded = base64.b64encode(clip.read_bytes()).decode("ascii")
        content = [
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + encoded}},
            {"type": "text", "text": PROMPT.replace("{description}", instruction)},
        ]
        headers = {"Content-Type": "application/json"}
        if token := os.environ.get("EGOWHALE_VLM_API_KEY", "").strip():
            headers["Authorization"] = f"Bearer {token}"
        body = {"model": MODEL, "temperature": 0, "max_tokens": 768,
                "messages": [{"role": "user", "content": content}]}
        request = urllib.request.Request(endpoint + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=300) as response:
            reply = json.load(response)
        choice = reply["choices"][0]
        if reply.get("model") != MODEL or choice.get("finish_reason") != "stop":
            raise ValueError("Unexpected model or incomplete response")
        verdict = _verdict(choice["message"]["content"])
        confidence = verdict.get("confidence")
        if (verdict["status"] != "ok" or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                or not isinstance(verdict.get("reasoning"), str)):
            raise ValueError("Missing or invalid semantic verdict, confidence or reasoning")
        return {**verdict, "model": MODEL, "fps": 4}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as error:
        return {"status": "error", "model": MODEL, "reason": f"{type(error).__name__}: {error}"[:300]}


def _verdict(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        return {"status": "error", "raw": text}
    try:
        payload = json.loads(match.group(0))
    except ValueError:
        return {"status": "error", "raw": text}
    if not isinstance(payload, dict):
        return {"status": "error", "raw": text}
    consistent = payload.get("is_consistent", payload.get("is consistent", payload.get("is_consistency")))
    if not isinstance(consistent, bool):
        return {"status": "error", "raw": text}
    return {
        "status": "ok",
        "is_consistent": consistent,
        "confidence": payload.get("confidence"),
        "reasoning": payload.get("reasoning"),
    }


def source_instruction(attrs, dataset="egodex") -> str | None:
    """Select the annotated direction for reversible tasks and preserve the source wording."""
    def field(key):
        value = attrs.get(key, "")
        if isinstance(value, bytes):
            value = value.decode()
        text = str(value).strip()
        return text if text and text.lower() != "none" else None

    if dataset in ("taco", "vitra"):
        return field("task")
    if field("llm_type") == "reversible":
        direction = field("which_llm_description")
        key = {"1": "llm_description", "2": "llm_description2"}.get(direction)
        return field(key) if key else None
    return field("llm_description") or field("task")

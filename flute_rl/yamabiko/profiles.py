"""The steps of the performer that live side by side (models/<step>/profile.json), any of them runnable.

Each step folder holds its trained runtime and a profile:

    {"name": "step1", "title": "...", "runtime": "nn_f80_02_runtime.npz", "ear": "yin", "fan": 0.8,
     "low_cents": -10, "high_cents": 1200, "valve_us": [1560, 1820], "doc": "docs/step1.md"}

Optional: "ear": "nn" with "ear_runtime" (the ear network instead of YIN, step3), "valve_runtime" (a separate valve network run beside the actuator runtime; without it the valve
follows the score) and "whistle" (options of whistle.clean_track, e.g. {"max_gap_steps": 2} to keep short
tongued gaps).  "shift": false: the calibration's offset of the home note is not added to the score (the
actuator network hears the flute's offset and plays through it; the calibration still checks the rig).  "graph": the
whole step8 as one ONNX graph (scripts/export_step8_run_onnx.py), which the server runs (step8_onnx.Step8Graph) in
place of the NumPy step8 built from the other files (they stay: the simulator and the tests use them).

The code is shared: the runtime file says which performer it is (residual_numpy.runtime_for), the profile
says how to run it.  No NumPy or torch here, so the UNO Q's web page can read the profiles.
"""
from __future__ import annotations

import json
import pathlib

MODELS = pathlib.Path(__file__).resolve().parents[2] / "models"


def load_profiles(root: pathlib.Path | str = MODELS) -> dict:
    """{name: profile}, sorted by name, with ``runtime_path`` resolved to the file in the step's folder."""
    out = {}
    for path in sorted(pathlib.Path(root).glob("*/profile.json")):
        profile = json.loads(path.read_text(encoding="utf-8"))
        profile.setdefault("name", path.parent.name)
        profile["runtime_path"] = str(path.parent / profile["runtime"])
        if profile.get("valve_runtime"):
            profile["valve_runtime_path"] = str(path.parent / profile["valve_runtime"])
        if profile.get("ear_runtime"):
            profile["ear_runtime_path"] = str(path.parent / profile["ear_runtime"])
        if profile.get("memory_runtime"):                  # step6: the score kept in weights
            profile["memory_runtime_path"] = str(path.parent / profile["memory_runtime"])
        if profile.get("key_practice"):                    # step8p3: the key moved by practice
            profile["key_practice_path"] = str(path.parent / profile["key_practice"])
        if profile.get("heads"):                           # step8: the conductor and end networks
            profile["heads_path"] = str(path.parent / profile["heads"])
        if profile.get("graph"):                           # step8p8: the whole step8 as one ONNX graph
            profile["graph_path"] = str(path.parent / profile["graph"])
        if profile.get("twin_runtime"):                    # the rig to play on, when it is not the actuator's own
            profile["twin_runtime_path"] = str(path.parent / profile["twin_runtime"])   # (a motor change)
        profile.setdefault("whistle", {})
        profile.setdefault("ear", "yin")
        out[profile["name"]] = profile
    return out


def latest(profiles: dict) -> str | None:
    """The newest step (the last name in order)."""
    return list(profiles)[-1] if profiles else None

"""PC: a step8 model folder from a base one with parts replaced, written twin-free and played from sound only.

    python scripts/yamabiko_step8_assemble.py step8r1 --base step8p9 --actuator runs/step8r/nn_f80_t20_ear_01.pt \\
        --valve runs/step8r/valve_t20_ear_01.pt --title "..."

models/<name>/ gets the base's ear, memory and heads, the actuator and the valve of the given checkpoints (their
runtimes written now: a twin-free actuator's file holds no twin, only its feature range), a profile that says
``sound_only`` (the graph's inputs are the microphone's frame and the buttons, nothing handed in) and
``top_cut: false`` (every pitch the ear hears reaches the actuator), ``soft_voice`` with ``--soft-voice`` (the
actuator reads the memory's voice probability), ``twin_runtime`` naming the twin the simulator's rigs are drawn
around (an independent file, the networks never read it), and the whole as one ONNX graph
(scripts/export_step8_run_onnx.py).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.nn_performer import NNTwinPerformer  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.residual_numpy import export_nn, export_valve  # noqa: E402
from flute_rl.yamabiko.valve_nn import ValveNN  # noqa: E402
from yamabiko_twin_finetune import load_twin  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--base", default="step8p9")
    ap.add_argument("--actuator", default=None, help="NNTwinPerformer checkpoint (.pt); default: the base's runtime")
    ap.add_argument("--valve", default=None, help="ValveNN checkpoint (.pt); default: the base's runtime")
    ap.add_argument("--memory-runtime", default=None, help="a memory runtime .npz; default: the base's")
    ap.add_argument("--ear-runtime", default=None, help="an ear runtime .npz; default: the base's")
    ap.add_argument("--heads", default=None, help="the end and conductor heads' .npz; default: the base's")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_04.json", help="the twin the parts were trained around")
    ap.add_argument("--twin-runtime", default="runs/real/twin_y1f80_04_runtime.npz",
                    help="the simulator's rigs' twin, copied beside (the networks never read it)")
    ap.add_argument("--soft-voice", action="store_true")
    ap.add_argument("--soft-hearing", action="store_true", help="the networks read the ear's voicing probability (step8r4)")
    ap.add_argument("--soft-valve", action="store_true", help="the valve reads the memory's voice probability (step8r4)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()
    src, dst = ROOT / "models" / args.base, ROOT / "models" / args.name
    dst.mkdir(parents=True, exist_ok=True)
    prof = json.loads((src / "profile.json").read_text(encoding="utf-8"))
    for key in ("ear_runtime", "memory_runtime", "heads", "runtime", "valve_runtime"):
        if prof.get(key):
            shutil.copy(src / prof[key], dst / prof[key])
    twin, temp_c, plant_name = load_twin(args.twin, "cpu")
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **({"temp_c": temp_c} if temp_c else {})))
    if args.actuator:
        act = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location="cpu", weights_only=False), plant, "cpu")
        name = pathlib.Path(args.actuator).stem + "_runtime.npz"
        (dst / prof["runtime"]).unlink(missing_ok=True)
        np.savez(dst / name, **export_nn(act, twin, 0))
        prof["runtime"] = name
    if args.valve:
        valve = ValveNN.from_checkpoint(torch.load(args.valve, map_location="cpu", weights_only=False),
                                        plant.config.normalize, "cpu")
        name = pathlib.Path(args.valve).stem + "_runtime.npz"
        (dst / prof["valve_runtime"]).unlink(missing_ok=True)
        np.savez(dst / name, **export_valve(valve))
        prof["valve_runtime"] = name
    for key, given in (("ear_runtime", args.ear_runtime), ("heads", args.heads)):
        if given:
            (dst / prof[key]).unlink(missing_ok=True)
            shutil.copy(given, dst / pathlib.Path(given).name)
            prof[key] = pathlib.Path(given).name
    if args.memory_runtime:
        (dst / prof["memory_runtime"]).unlink(missing_ok=True)
        shutil.copy(args.memory_runtime, dst / pathlib.Path(args.memory_runtime).name)
        prof["memory_runtime"] = pathlib.Path(args.memory_runtime).name
    shutil.copy(args.twin_runtime, dst / pathlib.Path(args.twin_runtime).name)
    prof.update(name=args.name, title=args.title or f"{args.name}: {args.base} with parts replaced",
                twin_runtime=pathlib.Path(args.twin_runtime).name, sound_only=True, top_cut=False,
                soft_voice=bool(args.soft_voice) or bool(prof.get("soft_voice")))
    for key, on in (("soft_hearing", args.soft_hearing), ("soft_valve", args.soft_valve)):
        if on:
            prof[key] = True
    prof.pop("graph", None)
    if not args.no_graph:
        prof["graph"] = "onnx/step8_run.onnx"
    (dst / "profile.json").write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.no_graph:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_step8_run_onnx.py"), "--step", args.name], check=True)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()

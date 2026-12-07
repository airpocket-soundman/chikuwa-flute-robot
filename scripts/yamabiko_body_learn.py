"""PC: L1's learning on a body (docs/layers-lab.md): play on a rig the networks did not learn on, refit the twin
from what was recorded, fine-tune the actuator on that twin, play again.  The simulator's rigs stand for the
real one (simulated and real bodies are treated alike); the loop is the one the designer ran by hand for
twin_y1f80_05 (record on the rig -> scripts/yamabiko_twin_fit.py -> scripts/yamabiko_nn_train.py --init).

    python scripts/yamabiko_body_learn.py --rig-seed 1 --rounds 3 --out runs/body/r1

Per round: record every song once on the rig (a fresh play, no practice record), fit one twin to the
calibration run and all records so far (side by side, every record from home), fine-tune the actuator from its current weights on
rigs drawn closely around that twin, and score every song on the rig (``--eval-plays`` fresh plays each).
Writes ``<out>/log.json`` and the runtimes of every round.  The knobs an L2 part could set are the arguments:
which songs to record, how many fine-tuning steps, the learning rate, the spread around the refitted twin.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

torch.set_num_threads(8)
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.device import PlayLog  # noqa: E402
from flute_rl.yamabiko.fitting import FITTED, TwinFitter, calibration_pwm  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.residual_numpy import WithValve, runtime_for  # noqa: E402
from flute_rl.yamabiko.sim_numpy import play, rig_arrays, rigs_around  # noqa: E402
from yamabiko_compare_sim import load_target, take_metrics  # noqa: E402
from yamabiko_twin_fit import concatenate  # noqa: E402

SONGS = ["f80_doremi", "f80_scale", "f80_leaps"]


def maker(actuator_npz, valve):
    actuator = dict(np.load(actuator_npz))

    def make():
        return WithValve(runtime_for(actuator), valve) if valve is not None else runtime_for(actuator)
    return make


def as_log(cents, voice, out, device):
    t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)[None]
    return PlayLog(t(cents), t(voice, torch.bool), t(out["pwm"]), t(out["valve"]), t(out["heard"]), t(out["valid"], torch.bool))


def calibrate(rig, device):
    """The calibration run on the rig, from home (as the real rig's calibration)."""
    pwm = calibration_pwm(1, "cpu")[0].numpy()
    rig.reset(0.0)
    for _ in range(rig.imp.homing_steps):
        rig.step(-1.0, False)
    heard, valid = [], []
    for p in pwm:
        _, _, h, v = rig.step(float(p), True)
        heard.append(h if v else 0.0); valid.append(v)
    z = np.zeros_like(pwm)
    return as_log(z, z.astype(bool), {"pwm": pwm, "valve": np.ones_like(pwm), "heard": heard, "valid": valid}, device)


def score(make, rig, songs, plays):
    per = {}
    for name in songs:
        cents, voice = load_target(name)
        per[name] = float(np.mean([take_metrics(play(make(), rig, cents, voice), cents, voice)["hit"] for _ in range(plays)]))
    per["mean"] = float(np.mean([per[s] for s in songs]))
    return per


def fit_shared(plant, log, delays=(0, 1, 2, 3), steps=300, lr=.05, start=None):
    """One twin for all records of the rig (each record a batch row from home, computed side by side), one fit
    per candidate hearing delay; the candidate with the smallest heard error wins (TwinFitter.fit, with the
    values tied across rows instead of one rig per row)."""
    fitter = TwinFitter(plant)
    B, L = log.pwm.shape
    device = log.pwm.device
    k = len(delays)
    nominal = plant.parameters(k * B, device)
    raw = {n: torch.zeros(k, device=device, requires_grad=True) for n in FITTED}
    with torch.no_grad():
        raw["deadband"].fill_(float(torch.logit(torch.tensor(max(plant.config.deadband, .02) / .6))))
        if start is not None:                      # warm start: from the twin the rig was last fitted to
            for n in FITTED:
                base = float(getattr(nominal, n)[0])
                if n in ("torque_gain", "torque_tau_s", "coulomb_friction", "viscous_friction", "max_velocity_strokes_s"):
                    raw[n].fill_(math.log(start[n] / base))
                elif n == "deadband":
                    raw[n].fill_(float(torch.logit(torch.tensor(min(max(start[n], .01), .59) / .6))))
                else:
                    raw[n].fill_((start[n] - base) / {"tube_offset_m": .01, "temp_offset_c": 8.0, "flute_offset_cents": 20.0}[n])
    opt = torch.optim.Adam(raw.values(), lr=lr)
    pwm, heard, valid = (x.repeat(k, 1) for x in (log.pwm, log.heard, log.valid.float()))

    def predict(upto):
        params = fitter._unpack({n: v.repeat_interleave(B) for n, v in raw.items()}, nominal)
        emitted = fitter.predict(params, pwm[:, :upto], 0)
        parts = []
        for j, d in enumerate(delays):
            part = emitted[j * B:(j + 1) * B]
            if d:
                part = torch.cat([part[:, :1].expand(-1, d), part[:, :upto - d]], 1)
            parts.append(part)
        return params, torch.cat(parts, 0)

    for step in range(steps):
        horizon = min(L, 40 + (L - 40) * step // max(1, int(steps * .6)))
        _, pred = predict(horizon)
        m = valid[:, :horizon]
        e = F.smooth_l1_loss((pred - heard[:, :horizon]) / 100, torch.zeros_like(pred), beta=.2, reduction="none") * m
        loss = (e.sum(1) / m.sum(1).clamp_min(1)).view(k, B).mean(1).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        params, pred = predict(L)
        err = ((pred - heard).abs() * valid).sum(1) / valid.sum(1).clamp_min(1)
        err = err.view(k, B).mean(1)
    j = int(err.argmin())
    values = {n: float(v[j * B]) for n, v in vars(params).items() if torch.is_tensor(v) and v.dim() == 1}
    values["hearing_delay_steps"] = float(delays[j])
    return values, float(err[j])


def fit_twin(logs, plant_name, path, device, steps, start=None, lr=.05):
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name))
    values, mae = fit_shared(plant, concatenate([PlayLog(*(getattr(l, k).to(device) for k in
                             ("target_cents", "target_voice", "pwm", "valve", "heard", "valid"))) for l in logs]),
                             steps=steps, lr=lr, start=start)
    path.write_text(json.dumps({"twin": values, "heard_mae_cents_per_record": [mae],
                                "delay_steps": int(values["hearing_delay_steps"]), "plant": plant_name, "temp_c": 25.0},
                               indent=1))
    return values, mae


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="step7_practice")
    ap.add_argument("--rig-seed", type=int, default=1)
    ap.add_argument("--spread", type=float, default=.40, help="how far the rig is from the networks' twin")
    ap.add_argument("--body", nargs="*", default=[],
                    help="the rig outside the networks' range: name=factor multiplies a twin value (torque_gain=1.8), "
                         "name+=amount adds to it (flute_offset_cents+=60); applied after --spread")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--songs", nargs="+", default=SONGS, help="songs recorded and scored")
    ap.add_argument("--ft-steps", type=int, default=40)
    ap.add_argument("--ft-lr", type=float, default=5e-4)
    ap.add_argument("--ft-spread", type=float, default=.05, help="rigs around the refitted twin while fine-tuning")
    ap.add_argument("--fit-steps", type=int, default=60)
    ap.add_argument("--eval-plays", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    prof = load_profiles()[args.profile]
    folder = pathlib.Path(prof["runtime_path"]).parent
    valve = dict(np.load(prof["valve_runtime_path"])) if prof.get("valve_runtime_path") else None
    ckpt = str(pathlib.Path(prof["runtime_path"]).with_name(pathlib.Path(prof["runtime_path"]).name.replace("_runtime.npz", ".pt")))
    meta = json.loads(pathlib.Path(ckpt).with_suffix(".json").read_text())
    plant_name = json.loads((ROOT / meta["twin"]).read_text()).get("plant", "yamabiko1_fan80")
    constants, twin = rig_arrays(prof["runtime_path"])
    rig = rigs_around(constants, twin, 1, args.spread, 9000 + args.rig_seed)[0]
    for item in args.body:
        if "+=" in item:
            name, amount = item.split("+="); rig.t[name] = rig.t[name] + float(amount)
        else:
            name, factor = item.split("="); rig.t[name] = rig.t[name] * float(factor)
    rig.delay = int(max(rig.t["hearing_delay_steps"], 0))
    runtime_npz = prof["runtime_path"]
    t0 = time.time()
    log = {"args": vars(args), "rig": rig.t, "rounds": []}
    first = score(maker(runtime_npz, valve), rig, args.songs, args.eval_plays)
    log["rounds"].append({"round": 0, "score": first, "seconds": 0})
    print(json.dumps(log["rounds"][-1]), flush=True)
    logs = [calibrate(rig, "cpu")]
    current = dict(twin)                       # the twin the networks learnt on: where the refit starts
    for r in range(1, args.rounds + 1):
        make = maker(runtime_npz, valve)
        for name in args.songs:
            cents, voice = load_target(name)
            logs.append(as_log(cents, voice, play(make(), rig, cents, voice), "cpu"))
        twin_json = out / f"twin_r{r}.json"
        values, mae = fit_twin(logs, plant_name, twin_json, "cpu", args.fit_steps, start=current)
        current = values
        new = out / f"nn_r{r}"
        cmd = [sys.executable, str(ROOT / "scripts/yamabiko_nn_train.py"), str(twin_json), "--teacher", meta["teacher"],
               "--init", ckpt, "--out", str(new), "--steps", str(args.ft_steps), "--lr", str(args.ft_lr),
               "--spread", str(args.ft_spread), "--soft-deadband", str(meta.get("soft_deadband", .05)),
               "--smooth", str(meta.get("smooth", .6)), "--batch", str(meta.get("batch", 32)), "--no-dump",
               "--eval-every", str(max(args.ft_steps, 1))]
        if meta.get("prev_play"):
            cmd += ["--prev-play", "--plays", str(meta.get("plays", 4)), "--eval-plays", str(meta.get("eval_plays", 5))]
        if meta.get("twin_free"):
            cmd += ["--twin-free"]
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        ckpt, runtime_npz = str(new) + ".pt", str(new) + "_runtime.npz"
        s = score(maker(runtime_npz, valve), rig, args.songs, args.eval_plays)
        log["rounds"].append({"round": r, "score": s, "twin_mae": mae, "twin": values, "seconds": round(time.time() - t0)})
        print(json.dumps({k: v for k, v in log["rounds"][-1].items() if k != "twin"}), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()

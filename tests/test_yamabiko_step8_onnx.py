"""step8 as ONE ONNX graph (scripts/export_step8_run_onnx.py, run by step8_onnx.Step8Graph) does what the NumPy step8
does, call by call: listen to a whistle, play it on a simulated rig, play it again (practice)."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402

GRAPHS = [name for name, p in load_profiles().items() if p.get("graph_path")]
pytestmark = pytest.mark.skipif(not GRAPHS, reason="no step with a graph (models/*/profile.json \"graph\")")


@pytest.mark.parametrize("step", GRAPHS)
def test_the_graph_plays_as_the_numpy_step8(step):
    from flute_rl.yamabiko.ear_nn import FRAME
    from flute_rl.yamabiko.ear_synth import phrase
    from flute_rl.yamabiko.sim_numpy import rig_arrays, rigs_around
    from flute_rl.yamabiko.step8 import Step8
    from flute_rl.yamabiko.step8_onnx import Step8Graph
    p = load_profiles()[step]
    a, b = Step8.from_profile(p), Step8Graph(p["graph_path"])
    x, _, _ = phrase(np.random.default_rng(3), 6.0)
    x = np.round(np.asarray(x, np.float64) * 32767) / 32768.0
    frames = [x[e - FRAME:e] for e in range(FRAME, len(x) + 1, 160)]
    constants, twin = rig_arrays(p["runtime_path"])
    rig = rigs_around(constants, twin, 1, seed=900)[0]
    rig.reset(.3)
    room = np.random.default_rng(0)
    rows, heard = [], None

    def both(frame, button=0, double=0, use_heard=False):
        h = heard if use_heard else None
        oa, ob = a.tick(frame, button=button, double=double, heard=h), b.tick(frame, button=button, double=double, heard=h)
        rows.append((oa, ob))
        return oa

    for _ in range(20):
        both(room.normal(0, 3e-4, FRAME))
    for i, f in enumerate(frames):
        both(f, button=int(i == 0))
    for play in range(2):
        for _ in range(30 if play else 0):
            both(room.normal(0, 3e-4, FRAME))
        for k in range(4000):
            out = both(None, button=int(k == 0 and play == 0), double=int(k == 0 and play == 1), use_heard=True)
            if out["mode"] != "play" and k > 0:
                break
            _, _, h, v = rig.step(out["pwm"], out["valve"])
            heard = (h, v)
    assert all(oa["mode"] == ob["mode"] for oa, ob in rows)
    assert all(oa.get("t") == ob.get("t") for oa, ob in rows)
    valve = np.mean([oa["valve"] != ob["valve"] for oa, ob in rows])
    pwm = max(abs(oa["pwm"] - ob["pwm"]) for oa, ob in rows)
    assert valve < .01 and pwm < .05, (valve, pwm)          # float32 against float64: the same play

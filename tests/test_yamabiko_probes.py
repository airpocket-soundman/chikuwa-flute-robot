"""step9's measuring tools (flute_rl/yamabiko/probes.py)."""
import numpy as np
import pytest

from flute_rl.yamabiko import probes as P


def test_cka_and_ridge():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    assert P.cka(X, 3 * X @ Q) == pytest.approx(1.0, abs=1e-6)          # rotation and scale: the same
    assert P.cka(X, rng.normal(size=(400, 6))) < .2
    assert P.ridge_r2(X, X @ rng.normal(size=(6, 2))) > .99
    assert P.ridge_r2(X, rng.normal(size=(400, 1))) < .1


def test_timing_error():
    ref = np.zeros(100, bool); ref[10:30] = True; ref[50:80] = True
    cmd = np.roll(ref, 2)
    e = P.timing_error(cmd, ref, 20)
    assert e["onset_ms"] == pytest.approx(40) and e["offset_ms"] == pytest.approx(40)
    assert e["onset_found"] == 1.0


@pytest.fixture(scope="module")
def model():
    try:
        return P.Model("step8r4")
    except (KeyError, FileNotFoundError):
        pytest.skip("models/step8r4 not here")


def test_listen_and_play(model):
    name, x, cents = P.synthetic_songs(1, (4.0, 4.0), seed=3)[0]
    L = P.listen_song(model, x, cents)
    n = L["n"]
    assert L["V"].shape[0] == n and L["R"].shape[0] == n and len(L["raw"]) == n and len(L["held"]) == n
    # the ear codes recorded are the ones the memory wrote (its encoder of them gives the values)
    enc = np.stack([L["memory"]._mlp("enc", c.astype(np.float32)) for c in L["codes"]])
    assert np.abs(enc - L["V"][:, :-1]).max() < 1e-4
    sel = P.holo_selectivity(L)
    assert sel["signal_to_crosstalk"] > 0 and np.isfinite(sel["cos_read_written"])
    rv = np.asarray(L["rule_v"], bool)
    sc = np.repeat(np.where(np.isfinite(L["rule_c"]), L["rule_c"], 600.0), model.k)
    play = P.play_score(model, sc, np.repeat(rv, model.k))
    assert len(play["pwm"]) == len(play["act_h"]) == len(sc[::model.k])
    assert np.isfinite(play["emitted"]).all()

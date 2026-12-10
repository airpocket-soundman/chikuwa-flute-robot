"""step9 research B': the plastic key and hold (flute_rl/yamabiko/plastic.py)."""
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from flute_rl.yamabiko.plastic import PlasticHold, PlasticKey, plastic_recall  # noqa: E402


def song(batch=3, length=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    raw = 600 + 400 * torch.rand(batch, length, generator=g)
    p = torch.rand(batch, length, generator=g)
    mask = torch.ones(batch, length)
    mask[1, 25:] = 0
    return raw, p, mask


def test_key_shapes_mask_and_gradient():
    torch.manual_seed(0)
    key = PlasticKey(mid=595.0)
    raw, p, mask = song()
    shift, attention = key(raw, p, mask)
    assert shift.shape == (3,) and attention.shape == (3, 40)
    assert torch.allclose(attention.sum(1), torch.ones(3), atol=1e-5)
    assert float(attention[1, 25:].detach().abs().max()) == 0.0            # nothing outside the listened instants
    raw2 = raw.clone(); raw2[1, 25:] += 500.0                      # ... and what is there does not matter
    assert torch.allclose(key(raw2, p, mask)[0], shift, atol=1e-4)
    shift.sum().backward()
    assert all(q.grad is not None and float(q.grad.abs().sum()) > 0 for q in key.parameters())


def test_hold_starts_at_the_recalled_pitch_and_learns():
    torch.manual_seed(0)
    hold = PlasticHold(mid=595.0)
    raw, p, _ = song()
    held, states = hold(raw, p)
    assert held.shape == raw.shape and states.shape == (3, 40, 16)
    assert torch.allclose(held, raw)                               # the last layer starts at zero
    nn.init.normal_(hold.out.weight, std=.1)                       # once it moved, every weight gets a gradient
    hold(raw, p)[0].sum().backward()
    assert all(q.grad is not None and float(q.grad.abs().sum()) > 0 for q in hold.parameters())


class Memory(nn.Module):
    """A stand-in memory: the "ear" already holds (pitch, voice logit)."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))

    def write(self, ear, mask):
        return ear, mask

    def read_raw(self, W, G, at):
        return W[..., 0] * self.gain, W[..., 1]


class Recall(nn.Module):
    """As scripts/yamabiko_step8_e2e.py's Recall, reduced to what plastic_recall uses."""

    def __init__(self):
        super().__init__()
        self.memory = Memory()
        self.keynet = nn.Linear(1, 1)
        self.hold = nn.Linear(2, 1)
        self.low, self.high = -10.0, 1200.0

    def key(self, raw, p):
        return 600.0 - (raw * p).sum() / p.sum()

    def held(self, raw, p):
        return raw


@pytest.mark.parametrize("plastic", [["key"], ["hold"], ["key", "hold"]])
def test_recall_with_plastic_parts(plastic):
    raw, p, mask = song()
    ear = torch.stack([raw, torch.logit(p.clamp(.01, .99))], -1)
    recall = plastic_recall(Recall(), plastic, seed=1)
    cents, prob, raw_out, vlog = recall(ear, mask)
    assert cents.shape == raw.shape and prob.shape == raw.shape
    assert float(cents.min()) >= -10.0 and float(cents.max()) <= 1200.0
    assert ("key_old" in recall.last) == ("key" in plastic) and ("held_old" in recall.last) == ("hold" in plastic)
    names = {n.split(".")[0] for n in recall.state_dict()}
    assert ("pkey" in names) == ("key" in plastic) and ("phold" in names) == ("hold" in plastic)
    if "key" in plastic:                                           # the gradient of every instant reaches the key
        (held, _) = (recall.phold(raw, p) if recall.phold is not None else (raw, None))
        shift, _ = recall.pkey(raw, p, mask)
        (held + shift[:, None])[:, 7].sum().backward()             # one instant's pitch alone
        assert all(q.grad is not None for q in recall.pkey.parameters())
        assert float(sum(q.grad.abs().sum() for q in recall.pkey.parameters())) > 0

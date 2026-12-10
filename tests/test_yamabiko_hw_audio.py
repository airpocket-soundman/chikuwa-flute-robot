"""hw.Audio: the 16 kHz ring kept by sample index survives a full buffer, gaps and jumps of the index."""
import numpy as np

from flute_rl.yamabiko.hw import Audio, SR


def piece(first, n=480):
    return first, (np.arange(first, first + n) % 30000).astype(np.int16)


def test_fills_and_keeps_newest():
    a = Audio(seconds=1.0)            # 16000 samples
    for k in range(100):
        a.add(*piece(k * 480))
    assert a.end == 100 * 480
    assert a.end - a.base <= len(a.buf)
    got = a.span(a.end - 480, a.end)
    assert np.array_equal(got, piece(99 * 480)[1])


def test_small_gap_is_zeros():
    a = Audio(seconds=1.0)
    a.add(*piece(0))
    a.add(*piece(1000))
    assert a.gaps == 1
    assert not a.span(480, 1000).any()
    assert np.array_equal(a.span(1000, 1480), piece(1000)[1])


def test_jump_past_the_buffer_does_not_break():
    a = Audio(seconds=1.0)
    for k in range(20):
        a.add(*piece(k * 480))
    a.add(10 ** 9, np.zeros(0, np.int16))       # an empty piece far ahead: ignored
    a.add(*piece(20 * 480))
    a.add(*piece(10 ** 7))                     # a jump further than the buffer: starts again there
    for k in range(1, 60):
        a.add(*piece(10 ** 7 + k * 480))
    assert a.end == 10 ** 7 + 60 * 480
    assert np.array_equal(a.span(a.end - 480, a.end), piece(a.end - 480)[1])
    assert len(a.latest(SR // 2)) == SR // 2


def test_gap_across_the_end_of_the_buffer():
    a = Audio(seconds=1.0)
    for k in range(30):
        a.add(*piece(k * 480))               # 14400 samples
    a.add(*piece(14400 + 5000))              # a gap that runs past the end of the buffer
    assert np.array_equal(a.span(19400, 19880), piece(19400)[1])
    assert a.end - a.base <= len(a.buf)

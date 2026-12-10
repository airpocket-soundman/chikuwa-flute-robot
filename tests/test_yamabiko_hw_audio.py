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


# ---- hw.Link: status packets that slipped through the one-byte checksum

from flute_rl.yamabiko.hw import Link, Status  # noqa: E402


def bare_link():
    link = Link.__new__(Link)          # no serial port: only what _take_status uses
    link.status, link.status_bad = None, 0
    link._btn_stable, link._btn_cand, link._btn_n, link._st_rejects = None, None, 0, 0
    return link


def status(ms, buttons, t):
    return Status(ms, 0, 0, 0, 0, buttons, 0, 0, 0, 0, t)


def test_a_lone_corrupt_press_count_is_not_a_press():
    link = bare_link()
    for k in range(10):
        link._take_status(status(1000 + 10 * k, 5, k * .01))
    link._take_status(status(1100, 9, .10))     # a corrupt packet with a plausible clock
    for k in range(11, 20):
        link._take_status(status(1000 + 10 * k, 5, k * .01))
    assert link.status.buttons == 5


def test_a_real_press_counts_after_three_packets():
    link = bare_link()
    link._take_status(status(1000, 5, 0.0))
    for k in range(1, 6):
        link._take_status(status(1000 + 10 * k, 6, k * .01))
        assert link.status.buttons == (6 if k >= 3 else 5)


def test_a_status_with_a_wrong_clock_is_dropped():
    link = bare_link()
    link._take_status(status(1000, 5, 0.0))
    link._take_status(status(987654321, 200, .01))
    assert link.status.ms == 1000 and link.status_bad == 1
    link._take_status(status(1020, 5, .02))
    assert link.status.ms == 1020


def test_a_restarted_mcu_is_taken_after_a_while():
    link = bare_link()
    link._take_status(status(50000, 5, 0.0))
    for k in range(1, 60):
        link._take_status(status(10 * k, 0, k * .01))   # the clock started again from 0
    assert link.status.ms < 1000


def test_a_corrupt_audio_index_is_dropped_not_a_restart():
    link = bare_link()
    link.audio, link.audio_bad, link._au_rejects = Audio(seconds=2.0), 0, 0
    for k in range(10):
        link._take_audio(*piece(k * 160, 160))
    link._take_audio(*piece(10 * 160 + (1 << 31), 160))   # the index's top bit flipped
    for k in range(11, 20):
        link._take_audio(*piece(k * 160, 160))
    assert link.audio_bad == 1 and link.audio.base == 0 and link.audio.end == 20 * 160


def test_a_new_stream_after_start_is_taken_at_once():
    link = bare_link()
    link.audio, link.audio_bad, link._au_rejects = Audio(seconds=2.0), 0, 0
    for k in range(5):
        link._take_audio(*piece(5_000_000 + k * 160, 160))   # the old stream, still on its way
    for k in range(5):
        link._take_audio(*piece(k * 160, 160))               # the new one from 0
    assert link.audio_bad == 0 and link.audio.base == 0 and link.audio.end == 5 * 160


# ---- the link's packets: the old 8-bit sum and the CRC-16 (firmware from 2026-12-10)

import binascii  # noqa: E402
import struct  # noqa: E402

from flute_rl.yamabiko.hw import next_packet  # noqa: E402


def crc16_fw(data):          # the firmware's loop (yamabiko_fw.ino crc16), bit by bit
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def pkt_sum(typ, payload):
    body = bytes([ord(typ)]) + struct.pack("<H", len(payload)) + payload
    return b"\xa5\x5a" + body + bytes([sum(body) & 0xFF])


def pkt_crc(typ, payload):
    body = bytes([ord(typ)]) + struct.pack("<H", len(payload)) + payload
    return b"\xa5\x5b" + body + struct.pack("<H", crc16_fw(body))


def test_the_firmware_crc_is_crc_hqx():
    for data in (b"", b"Y", bytes(range(256)), b"\xa5\x5b" * 40):
        assert crc16_fw(data) == binascii.crc_hqx(data, 0xFFFF)


def test_both_kinds_parse_and_the_crc_kind_is_seen():
    buf = bytearray(b"\x00\x01" + pkt_sum("Y", b"abc") + pkt_crc("A", b"\x01\x02\x03\x04"))
    p, used, bad, crc = next_packet(buf)
    assert p == ("Y", b"abc") and bad == 2 and not crc
    del buf[:used]
    p, used, bad, crc = next_packet(buf)
    assert p == ("A", b"\x01\x02\x03\x04") and bad == 0 and crc
    del buf[:used]
    assert next_packet(buf)[0] is None and not buf


def test_two_bit7_flips_pass_the_sum_but_not_the_crc():
    payload = bytearray(b"\x10\x20\x30\x40")
    for make in (pkt_sum, pkt_crc):
        raw = bytearray(make("Y", bytes(payload)))
        raw[5] ^= 0x80
        raw[6] ^= 0x80
        got = next_packet(raw)[0]
        if make is pkt_sum:
            assert got is not None          # the old check lets it through (what happened on the rig)
        else:
            assert got is None


def test_a_partial_packet_waits():
    raw = pkt_crc("A", bytes(166))
    buf = bytearray(raw[:50])
    p, used, bad, _ = next_packet(buf)
    assert p is None and used == 0 and bad == 0
    buf += raw[50:]
    assert next_packet(buf)[0][0] == "A"

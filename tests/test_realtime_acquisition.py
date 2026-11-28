"""Tests for realtime/acquisition.py: I-1 packets, gaps, the ring buffer and file replay."""

import numpy as np
import pytest

from realtime.acquisition import (DEFAULT_MONTAGE, PACKET_SIZE, ArraySource, CounterTracker,
                                  DeviceProfile, FileReplaySource, RingBuffer, counts_to_uv,
                                  decode_packet, encode_packet, packets_to_chunks,
                                  pick_channels)

EMOTIV = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]


def test_packet_round_trip_and_counts_to_uv():
    counts = [0, 1, -1, 2 ** 23 - 1, -2 ** 23, 1000, -1000, 42]
    data = encode_packet(7, counts, status=0x80 | 55)
    assert len(data) == PACKET_SIZE == 29
    packet = decode_packet(data)
    assert packet.counter == 7
    assert list(packet.counts) == counts          # signed 24-bit survives the trip
    assert packet.lead_off and packet.battery == 55

    device = DeviceProfile(gain=24, vref=4.5)
    # One count = 2 * 4.5 V / 24 / 2^24 = 0.02235 uV, so full scale is +-187500 uV.
    uv = counts_to_uv(packet.counts, device)
    assert uv[1] == pytest.approx(0.0223517, rel=1e-5)
    assert uv[3] == pytest.approx(device.rail_uv, rel=1e-6)
    assert uv[4] == pytest.approx(-device.rail_uv, rel=1e-6)


def test_counter_tracker_finds_gaps_and_wraparound():
    tracker = CounterTracker()
    assert tracker.check(100) == (0, 0, False)
    assert tracker.check(101) == (1, 0, False)
    assert tracker.check(105) == (5, 3, True)       # 102, 103, 104 lost
    # The 32-bit counter wraps around: 2^32 - 1 -> 0 is not a gap.
    tracker = CounterTracker()
    tracker.check(2 ** 32 - 1)
    assert tracker.check(0) == (1, 0, False)


def test_packets_to_chunks_flags_gap_and_never_fills_it():
    device = DeviceProfile()
    counters = list(range(0, 50)) + list(range(60, 110))     # 10 samples lost
    packets = [encode_packet(c, [c] * 8) for c in counters]
    chunks = list(packets_to_chunks(packets, device=device, chunk_samples=25))
    assert [c.first_index for c in chunks] == [0, 25, 60, 85]
    assert [c.gap for c in chunks] == [False, False, True, False]
    assert chunks[2].n_missing == 10
    assert sum(c.n_samples for c in chunks) == 100          # nothing made up
    # Values are in uV and the chunk carries the right sample at the right index.
    assert chunks[2].data[0, 0] == pytest.approx(60 * device.uv_per_count)
    assert chunks[2].first_time == pytest.approx(60 / 250)


def test_ring_buffer_keeps_last_samples_and_spots_holes():
    buf = RingBuffer(n_columns=1, capacity=10)
    buf.push(0, np.arange(6.0)[:, None])
    buf.push(6, np.arange(6.0, 12.0)[:, None])             # samples 0, 1 fall out
    data, _ = buf.get(4, 5)
    assert data[:, 0].tolist() == [4, 5, 6, 7, 8]
    assert buf.get(0, 3) is None                           # too old
    buf.push(15, np.zeros((2, 1)))                         # 12-14 missing
    assert buf.get(11, 5) is None


def test_pick_channels_exact_case_insensitive():
    names = ["FP1", "fp2", "F3", "F4", "FZ", "PZ", "o1", "O2", "Cz"]
    assert list(pick_channels(names).values()) == ["FP1", "fp2", "F3", "F4", "FZ", "PZ", "o1", "O2"]


def test_pick_channels_falls_back_to_nearby_scalp_sites():
    picked = pick_channels(EMOTIV)
    assert picked["Fp1"] == "AF3" and picked["Fp2"] == "AF4"      # nearest frontal sites
    assert picked["O1"] == "O1" and picked["O2"] == "O2"
    assert len(set(picked.values())) == 8                         # no channel used twice
    # A mastoid reference is never picked, even when it is nearer than anything else.
    picked = pick_channels(["M2", "F3", "F4", "C3", "C4", "O1", "O2", "Oz", "P3"])
    assert "M2" not in picked.values()


def test_file_replay_picks_8_channels_and_resamples(tmp_path, raw_factory):
    raw = raw_factory([10.0] * 14, seconds=12, sfreq=256.0, ch_names=EMOTIV)
    path = tmp_path / "emotiv_raw.fif"
    raw.save(path, verbose="error")

    source = FileReplaySource(path)
    assert len(source.ch_names) == 8
    assert source.slot_map["Fp1"] == "AF3"
    assert source.sfreq == 250 and source.orig_sfreq == 256
    assert source.duration_s == pytest.approx(12, abs=0.01)

    chunks = list(source.chunks())
    assert all(c.n_samples == 25 for c in chunks[:-1])
    assert [c.first_index for c in chunks[:4]] == [0, 25, 50, 75]   # counters count up
    assert not any(c.gap for c in chunks)
    # volts -> microvolts: the 20 uV sine is still about 20 uV.
    data = np.concatenate([c.data for c in chunks])
    assert 15 < np.abs(data[500:-500]).max() < 30


def test_dropped_chunks_become_gaps():
    data = np.zeros((1000, 8))
    source = ArraySource(data, DEFAULT_MONTAGE, drop_chunks={3, 4})
    chunks = list(source.chunks())
    assert len(chunks) == 38
    gap_chunk = next(c for c in chunks if c.gap)
    assert gap_chunk.first_index == 125 and gap_chunk.n_missing == 50
    # A random drop rate works too, and is repeatable with the same seed.
    lost = [len(list(ArraySource(data, DEFAULT_MONTAGE, drop_prob=0.2, seed=1).chunks()))
            for _ in range(2)]
    assert lost[0] == lost[1] < 40


def test_losing_the_very_first_chunk_is_a_gap_not_a_shift():
    # If chunk 0 is lost, the first chunk we get still sits 25 samples (0.1 s)
    # into the recording. Treating it as sample 0 would shift every window
    # (and every label) early by 0.1 s for the whole replay.
    source = ArraySource(np.zeros((1000, 8)), DEFAULT_MONTAGE, drop_chunks={0})
    first = next(iter(source.chunks()))
    assert first.first_index == 25 and first.first_time == pytest.approx(0.1)
    assert first.gap and first.n_missing == 25


def test_segment_keeps_sample_counters_from_file_start():
    source = ArraySource(np.zeros((2500, 8)), DEFAULT_MONTAGE)
    first = next(iter(source.chunks(start_s=4.0)))
    assert first.first_index == 1000 and first.first_time == pytest.approx(4.0)
    assert sum(c.n_samples for c in source.chunks(stop_s=2.0)) == 500

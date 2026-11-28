"""Tests for realtime/rtsp.py: causal filters, the window grid, the quality gate, band power."""

import numpy as np
import pandas as pd

import clean_eeg
from realtime.acquisition import DEFAULT_MONTAGE, ArraySource
from realtime.interfaces import I3_COLUMNS
from realtime.rtsp import (ArtifactLimits, CausalFilter, RealtimeSignalProcessor, band_powers,
                           design_filter)

FS = 250


def sines(freq_hz, seconds, amp_uv=20.0, noise_uv=2.0, seed=0, n_ch=8):
    """samples x channels: a sine on every channel (random phase) plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    phases = rng.uniform(0, 2 * np.pi, n_ch)
    data = amp_uv * np.sin(2 * np.pi * freq_hz * t[:, None] + phases)
    return data + noise_uv * rng.standard_normal(data.shape)


def run(rtsp, data, **chunk_args):
    source = ArraySource(data, rtsp.ch_names)
    return [w for chunk in source.chunks(**chunk_args) for w in rtsp.process(chunk)]


def flat_limits(n=8, ptp=200.0, blink=60.0):
    """Hand-made limits: generous ptp, and a blink threshold on the frontal channels."""
    return ArtifactLimits(ptp_uv=np.full(n, ptp), flat_uv=np.full(n, 1.0),
                          blink_uv=np.array([blink, blink] + [np.nan] * (n - 2)))


def test_alpha_sine_gives_alpha_power():
    windows = run(RealtimeSignalProcessor(DEFAULT_MONTAGE), sines(10.0, 10))
    ok = pd.concat([w.rows for w in windows if w.quality == "ok"])
    assert len(ok) > 0
    assert (ok["alpha"] > 10 * ok["theta"]).all()
    assert (ok["alpha"] > 10 * ok["beta"]).all()


def test_windows_on_the_half_second_grid_with_exact_columns():
    windows = run(RealtimeSignalProcessor(DEFAULT_MONTAGE), sines(10.0, 10))
    starts = [w.window_start for w in windows]
    assert starts == [round(0.5 * i, 3) for i in range(len(starts))]
    assert starts[-1] == 8.0                                 # last full 2 s window of 10 s
    rows = windows[5].rows
    assert list(rows.columns) == I3_COLUMNS
    assert I3_COLUMNS[:5] == ["window_start", "channel", "theta", "alpha", "beta"]
    assert list(rows["channel"]) == DEFAULT_MONTAGE
    # The filters need a moment to settle: the first windows say so.
    assert [w.quality for w in windows[:3]] == ["warmup", "warmup", "ok"]
    assert windows[0].rows["theta"].isna().all()             # skipped rows carry NaN


def test_grid_matches_clean_eeg(raw_factory):
    raw = raw_factory([10.0] * 8, seconds=10, sfreq=FS)
    offline = [start for start, _ in clean_eeg.make_windows(raw)]
    online = [w.window_start for w in run(RealtimeSignalProcessor(raw.ch_names),
                                          raw.get_data().T * 1e6)]
    assert online == [round(s, 3) for s in offline]


def test_chunked_filtering_equals_one_shot():
    data = sines(10.0, 8) + 500.0          # a DC offset like a real electrode
    sos = design_filter(FS, line_freq=50)
    one_shot = CausalFilter(sos)(data)
    chunked = CausalFilter(sos)
    pieces = [chunked(data[i:i + 25]) for i in range(0, len(data), 25)]
    np.testing.assert_allclose(np.concatenate(pieces), one_shot, atol=1e-9)
    # Starting from the first sample's steady state means no 500 uV ring-in.
    assert np.abs(one_shot[:250]).max() < 60


def test_band_power_matches_clean_eeg_method(raw_factory):
    raw = raw_factory([6.0, 10.0, 20.0], seconds=2.0, sfreq=FS)
    offline = clean_eeg.band_power_table(raw, reject=False)
    online = band_powers(raw.get_data().T * 1e6, FS)
    np.testing.assert_allclose(online, offline[["theta", "alpha", "beta"]].to_numpy(), rtol=1e-9)


def test_frontal_spike_is_skipped_as_blink():
    data = sines(10.0, 20, amp_uv=10.0)
    t = np.arange(int(0.3 * FS)) / FS
    blink = 200 * np.sin(np.pi * t / 0.3)                  # a 0.3 s, 200 uV bump
    spike_at = 10 * FS
    data[spike_at:spike_at + len(t), :2] += blink[:, None]  # on Fp1 and Fp2
    rtsp = RealtimeSignalProcessor(DEFAULT_MONTAGE, limits=flat_limits())
    windows = {w.window_start: w for w in run(rtsp, data)}
    assert windows[9.0].quality == "blink" and windows[9.0].blinks == 1
    assert windows[9.0].rows["blinks"].eq(1).all()
    assert windows[5.0].quality == "ok" and windows[14.0].quality == "ok"
    assert rtsp.total_blinks == 1                          # one blink, seen in 4-5 windows


def test_big_spike_without_blink_limits_is_ptp():
    data = sines(10.0, 20, amp_uv=10.0)
    data[10 * FS:10 * FS + 20, 6] += 150                   # O1 jumps, not a frontal channel
    rtsp = RealtimeSignalProcessor(DEFAULT_MONTAGE, limits=flat_limits(ptp=80.0))
    windows = {w.window_start: w for w in run(rtsp, data)}
    assert windows[9.0].quality == "ptp"
    assert windows[5.0].quality == "ok"


def test_flat_channel_is_skipped():
    data = sines(10.0, 10)
    data[:, 3] = 7.0                                       # F4 disconnected
    windows = run(RealtimeSignalProcessor(DEFAULT_MONTAGE, limits=flat_limits()), data)
    assert {w.quality for w in windows[2:]} == {"flat"}


def test_lead_off_flag_is_off_scale():
    rtsp = RealtimeSignalProcessor(DEFAULT_MONTAGE, limits=flat_limits())
    windows = []
    for chunk in ArraySource(sines(10.0, 10), DEFAULT_MONTAGE).chunks():
        chunk.lead_off = chunk.first_index == 5 * FS       # the board says: electrode off
        windows += rtsp.process(chunk)
    quality = {w.window_start: w.quality for w in windows}
    assert quality[4.0] == quality[5.0] == "off_scale"
    assert quality[2.5] == quality[5.5] == "ok"


def test_windows_after_buzz_are_skipped():
    rtsp = RealtimeSignalProcessor(DEFAULT_MONTAGE)
    source = ArraySource(sines(10.0, 20), DEFAULT_MONTAGE)
    windows = []
    for chunk in source.chunks():
        if chunk.first_index == 10 * FS:
            rtsp.mark_buzz(10.0)                           # buzz at 10.0 s
        windows += rtsp.process(chunk)
    quality = {w.window_start: w.quality for w in windows}
    # Every window overlapping 10.0-12.0 s is shaken; the ones either side are fine.
    assert [quality[s] for s in (8.0, 8.5, 11.5, 12.0)] == ["ok", "after_buzz", "after_buzz", "ok"]


def test_gap_window_is_skipped_and_filters_restart():
    data = sines(10.0, 20)
    source = ArraySource(data, DEFAULT_MONTAGE, drop_chunks={40})   # 4.0-4.1 s lost
    rtsp = RealtimeSignalProcessor(DEFAULT_MONTAGE)
    windows = {w.window_start: w.quality for c in source.chunks() for w in rtsp.process(c)}
    assert windows[2.0] == "ok"                                  # ends just before the hole
    assert windows[2.5] == windows[4.0] == "gap"                 # both contain it
    assert windows[4.5] == "warmup"                              # filters settling again
    assert windows[5.5] == "ok"

"""Tests for signal_processing/clean_eeg.py, which turns raw EEG into the band power table.

Detection trains and scores everything on that table. If a cleaning step quietly
breaks (a filter that stops filtering, windows that drift off the 0.5 s grid, a
10 Hz rhythm counted as beta), every result downstream is wrong and nothing
crashes to warn you. So these tests feed in fake recordings where we know the
right answer (see conftest.py) and check that each step gives it.

All recordings here are synthetic, 250 Hz, at most 30 s and a few channels, so
the whole file runs in seconds.
"""

import mne
import numpy as np
import pytest

import clean_eeg as ce

CONTRACT = ["window_start", "channel", "theta", "alpha", "beta"]
BAND_NAMES = ["theta", "alpha", "beta"]


def amplitude_at(raw, freq_hz, start_s=5.0, stop_s=25.0):
    """Amplitude in uV of the freq_hz sine wave in each channel.

    Measured on the middle of the recording only, so the filter's start-up at
    the edges doesn't count. (Multiplying by a complex sine and averaging picks
    out just that one frequency, like tuning a radio.)
    """
    sfreq = raw.info["sfreq"]
    seg = raw.get_data()[:, int(start_s * sfreq):int(stop_s * sfreq)] * 1e6
    t = np.arange(seg.shape[1]) / sfreq
    return 2 * np.abs((seg * np.exp(-2j * np.pi * freq_hz * t)).mean(axis=1))


def power_kept(raw, clean, freqs_hz):
    """For channel k (a sine at freqs_hz[k]): power after cleaning / power before."""
    return np.array([(amplitude_at(clean, f)[k] / amplitude_at(raw, f)[k]) ** 2
                     for k, f in enumerate(freqs_hz)])


def with_spike(raw, at_s=15.0, channel=1, spike_uv=500.0, n_samples=5):
    """Copy of raw with a short, huge jump on one channel (like a cable tug)."""
    data = raw.get_data()
    i = int(at_s * raw.info["sfreq"])
    data[channel, i:i + n_samples] += spike_uv * 1e-6
    return mne.io.RawArray(data, raw.info, verbose="error")


# A window [s, s + 2) contains the spike at t = 15 s for these start times.
SPIKED_WINDOWS = [13.5, 14.0, 14.5, 15.0]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def test_load_eeg_keeps_only_eeg_channels(tmp_path):
    info = mne.create_info(["Fz", "Cz", "EOG1", "STI 014"], 250.0,
                           ["eeg", "eeg", "eog", "stim"])
    data = np.random.default_rng(0).standard_normal((4, 2500)) * 1e-5
    data[3] = 0  # stim channel
    path = tmp_path / "recording_raw.fif"
    mne.io.RawArray(data, info, verbose="error").save(path, verbose="error")

    raw = ce.load_eeg(path)

    assert raw.ch_names == ["Fz", "Cz"]
    assert raw.info["sfreq"] == 250.0
    np.testing.assert_allclose(raw.get_data(), data[:2], rtol=1e-6)


# ---------------------------------------------------------------------------
# Windows: 2 s long, a new one every 0.5 s, starting at 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seconds, sfreq, n_windows", [
    (30.0, 250.0, 57),   # (30 - 2) / 0.5 + 1
    (10.25, 250.0, 17),  # the last 0.25 s can't fill a whole window, so it's dropped
    (12.0, 256.0, 21),   # other headsets' sampling rate
])
def test_window_grid(raw_factory, seconds, sfreq, n_windows):
    raw = raw_factory([10, 20], seconds=seconds, sfreq=sfreq)

    windows = list(ce.make_windows(raw))
    starts = [start for start, _ in windows]

    assert len(windows) == n_windows
    assert starts[0] == 0.0
    assert starts == pytest.approx(0.5 * np.arange(n_windows))
    for _, window in windows:
        assert window.shape == (2, int(2 * sfreq))


def test_windows_are_in_microvolts(raw_factory):
    raw = raw_factory([10], seconds=10, amp_uv=20.0, noise_uv=1.0)
    _, window = next(ce.make_windows(raw))
    # a 20 uV sine: in volts this would be 0.00002
    assert 18 < np.abs(window).max() < 25


def test_recording_shorter_than_one_window_gives_empty_table(raw_factory):
    raw = raw_factory([10], seconds=1.5)
    table = ce.band_power_table(raw, reject=False)
    assert list(table.columns) == CONTRACT
    assert len(table) == 0


# ---------------------------------------------------------------------------
# The band power table
# ---------------------------------------------------------------------------
def test_table_columns_are_the_contract():
    assert ce.TABLE_COLUMNS == CONTRACT
    assert ce.BANDS == {"theta": (4, 8), "alpha": (8, 12), "beta": (13, 30)}


def test_table_has_one_row_per_window_per_channel(raw_factory):
    raw = raw_factory([6, 10, 20], seconds=30)

    table = ce.band_power_table(raw, reject=False)

    assert list(table.columns) == CONTRACT
    assert len(table) == 57 * 3
    assert sorted(table["window_start"].unique()) == pytest.approx(0.5 * np.arange(57))
    channels_per_window = table.groupby("window_start")["channel"].apply(list)
    assert all(chs == raw.ch_names for chs in channels_per_window)
    assert (table[BAND_NAMES] > 0).all().all()


@pytest.mark.parametrize("freq_hz, band", [(6, "theta"), (10, "alpha"), (20, "beta")])
def test_sine_shows_up_in_the_right_band(raw_factory, freq_hz, band):
    raw = raw_factory([freq_hz], seconds=20)

    table = ce.band_power_table(raw, reject=False)

    biggest = table[BAND_NAMES].idxmax(axis=1)
    assert (biggest == band).all()


# ---------------------------------------------------------------------------
# Filters: bandpass 1-40 Hz and the power-line notch
# ---------------------------------------------------------------------------
def test_bandpass_keeps_the_brain_bands_untouched(raw_factory):
    freqs = [2, 6, 10, 20, 30, 38]
    raw = raw_factory(freqs, seconds=30, noise_uv=0.5)

    clean = ce.clean_eeg(raw, line_freq=60, method="none")

    assert clean.info["highpass"] == 1.0
    assert clean.info["lowpass"] == 40.0
    np.testing.assert_allclose(power_kept(raw, clean, freqs), 1.0, atol=0.05)


def test_bandpass_removes_slow_drift(raw_factory):
    raw = raw_factory([0.3], seconds=30, noise_uv=0.5)  # sweat / movement drift

    clean = ce.clean_eeg(raw, line_freq=60, method="none")

    assert power_kept(raw, clean, [0.3])[0] < 0.1  # at least 90% gone (measured ~97%)


def test_bandpass_removes_high_frequencies(raw_factory):
    freqs = [45, 50, 55, 60]
    raw = raw_factory(freqs, seconds=30, noise_uv=0.5)

    clean = ce.clean_eeg(raw, line_freq=60, method="none")
    kept = power_kept(raw, clean, freqs)

    # MNE's "1-40 Hz" leaves everything up to 40 Hz alone and fully blocks from
    # 50 Hz up. 45 Hz is halfway down that slope, so it comes out at half its
    # amplitude (a quarter of its power), not zero.
    assert kept[0] < 0.3
    # 50 and 60 Hz (power-line noise) and anything above are gone
    assert (kept[1:] < 1e-3).all()


@pytest.mark.parametrize("line_freq", [50, 60])
def test_notch_removes_the_requested_line_frequency(raw_factory, monkeypatch, line_freq):
    # With the normal 40 Hz low-pass, 50 and 60 Hz are already gone before the
    # notch runs. Widen the bandpass so only the notch can remove them (this is
    # the "if anyone widens the bandpass later" case clean_eeg keeps the notch for).
    monkeypatch.setattr(ce, "BANDPASS_HZ", (1.0, 100.0))
    raw = raw_factory([50, 60, 10], seconds=30, noise_uv=0.5)

    clean = ce.clean_eeg(raw, line_freq=line_freq, method="none")
    kept = dict(zip([50, 60, 10], power_kept(raw, clean, [50, 60, 10])))

    other = 60 if line_freq == 50 else 50
    assert kept[line_freq] < 1e-3  # notched out
    assert kept[other] > 0.9       # the other one is left alone
    assert kept[10] > 0.9          # and so is alpha


@pytest.mark.parametrize("in_file, argument, expected", [
    (50, None, 50),    # no --line-freq: use the frequency stored in the file
    (None, None, 60),  # nothing anywhere: 60 Hz, Canada
    (50, 60, 60),      # --line-freq wins over the file
])
def test_notch_frequency_choice(raw_factory, monkeypatch, in_file, argument, expected):
    monkeypatch.setattr(ce, "BANDPASS_HZ", (1.0, 100.0))
    raw = raw_factory([50, 60], seconds=30, noise_uv=0.5)
    raw.info["line_freq"] = in_file

    clean = ce.clean_eeg(raw, line_freq=argument, method="none")
    kept = dict(zip([50, 60], power_kept(raw, clean, [50, 60])))

    other = 60 if expected == 50 else 50
    assert kept[expected] < 1e-3
    assert kept[other] > 0.9


@pytest.mark.parametrize("method", ["none", "ica"])
def test_clean_eeg_returns_a_copy(raw_factory, monkeypatch, tmp_path, method):
    monkeypatch.chdir(tmp_path)  # ICA may save a plot under outputs/
    raw = raw_factory([6, 10, 20, 12], seconds=20, ch_names=["Fp1", "Cz", "Pz", "Oz"])
    before = raw.get_data().copy()

    clean = ce.clean_eeg(raw, line_freq=50, method=method)

    assert clean is not raw
    np.testing.assert_array_equal(raw.get_data(), before)
    assert raw.info["highpass"] == 0.0  # the input wasn't marked as filtered either
    assert not np.array_equal(clean.get_data(), before)


# ---------------------------------------------------------------------------
# Artifact method A: peak-to-peak threshold
# ---------------------------------------------------------------------------
def test_threshold_flags_spiked_windows_only(raw_factory):
    raw = with_spike(raw_factory([6, 10, 20], seconds=30))

    limits = ce.ptp_limits(raw)
    flagged = [start for start, window in ce.make_windows(raw)
               if ce.is_bad_window(window, limits)]

    assert limits.shape == (3,)
    assert (limits > 0).all()
    assert flagged == SPIKED_WINDOWS


def test_fixed_threshold_option(raw_factory, monkeypatch):
    monkeypatch.setattr(ce, "PTP_LIMIT_UV", 150)
    raw = raw_factory([10, 10], seconds=10)  # 20 uV sine: about 45 uV peak to peak

    limits = ce.ptp_limits(raw)
    window = next(ce.make_windows(raw))[1]
    spiked = window.copy()
    spiked[0, 100] += 500

    np.testing.assert_array_equal(limits, [150.0, 150.0])
    assert ce.is_bad_window(window, limits) is False
    assert ce.is_bad_window(spiked, limits) is True


def test_band_power_table_drops_spiked_windows(raw_factory):
    raw = with_spike(raw_factory([6, 10, 20], seconds=30))

    everything = ce.band_power_table(raw, reject=False)
    kept = ce.band_power_table(raw, reject=True)

    assert len(everything) == 57 * 3
    assert len(kept) == (57 - len(SPIKED_WINDOWS)) * 3
    dropped = set(everything["window_start"]) - set(kept["window_start"])
    assert sorted(dropped) == SPIKED_WINDOWS


# ---------------------------------------------------------------------------
# Artifact method B: ICA
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_channels", [3, 8, 14])
# Plain sine waves aren't what ICA is built for, so it may not fully converge on
# them. That's fine: this test only checks that it runs.
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_ica_runs_on_small_headsets(raw_factory, monkeypatch, tmp_path, n_channels):
    # ICA can find at most (channels - 1) components; asking for 15 on a
    # 14-channel headset used to crash.
    monkeypatch.chdir(tmp_path)
    names = ["Fp1"] + [f"EEG{k:02d}" for k in range(1, n_channels)]  # Fp1: run the blink search
    raw = raw_factory(np.linspace(5, 25, n_channels), seconds=30, ch_names=names)
    filtered = ce.clean_eeg(raw, method="none")

    out = ce.remove_artifacts_ica(filtered, plot_path=None)

    assert out.get_data().shape == (n_channels, raw.n_times)
    assert np.isfinite(out.get_data()).all()


def test_ica_on_two_channels_skips_instead_of_crashing(raw_factory, monkeypatch, tmp_path):
    # 2 channels leave room for only 1 ICA component, which MNE rejects. A board
    # bench-tested with a couple of electrodes must still get through the
    # default `--artifact both`, so ICA is skipped and the data comes back as is.
    monkeypatch.chdir(tmp_path)
    raw = raw_factory([6, 10], seconds=30, ch_names=["Fp1", "O1"])
    filtered = ce.clean_eeg(raw, method="none")
    before = filtered.get_data().copy()

    out = ce.remove_artifacts_ica(filtered, plot_path=None)

    assert out.get_data().shape == (2, raw.n_times)
    np.testing.assert_array_equal(out.get_data(), before)


def test_ica_without_frontal_channels_changes_nothing(raw_factory, monkeypatch, tmp_path):
    # Blinks are found through the Fp/AF channels nearest the eyes. Without
    # any, ICA must leave the recording exactly as it was.
    monkeypatch.chdir(tmp_path)
    names = ["C3", "C4", "P3", "P4", "O1", "O2"]
    raw = raw_factory([6, 8, 10, 12, 20, 25], seconds=30, ch_names=names)
    filtered = ce.clean_eeg(raw, method="none")
    before = filtered.get_data().copy()

    out = ce.remove_artifacts_ica(filtered, plot_path=None)

    np.testing.assert_array_equal(out.get_data(), before)


def test_ica_saves_component_maps_next_to_where_it_runs(raw_factory, monkeypatch, tmp_path):
    # With electrode positions known, clean_eeg saves outputs/ica_components.png
    # (relative to the folder you run it from) so a person can check the pick.
    monkeypatch.chdir(tmp_path)
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]
    raw = raw_factory([5, 7, 9, 11, 13, 15, 10, 10], seconds=30, ch_names=names)
    raw.set_montage("standard_1020")

    clean = ce.clean_eeg(raw, method="ica")

    assert clean.get_data().shape == raw.get_data().shape
    assert (tmp_path / "outputs" / "ica_components.png").is_file()


# ---------------------------------------------------------------------------
# compare_artifacts.py reuses clean_eeg's functions; make sure they still fit
# ---------------------------------------------------------------------------
def test_compare_artifacts_still_runs(raw_factory, monkeypatch, tmp_path):
    import compare_artifacts as ca

    monkeypatch.chdir(tmp_path)
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]
    raw = raw_factory([5, 7, 9, 11, 13, 15, 10, 10], seconds=30, ch_names=names)

    rows, _, _ = ca.compare(raw, line_freq=50, plot_path=None)
    ca.notch_effect(raw, line_freq=50)

    assert set(rows) == set(ca.METHODS)
    for dropped_pct, front_delta_pct, back_alpha_pct in rows.values():
        assert 0 <= dropped_pct <= 100
        assert np.isfinite(front_delta_pct)
        assert np.isfinite(back_alpha_pct)

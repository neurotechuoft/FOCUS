"""Shared test helpers: small synthetic EEG recordings, so no test needs real data.

Real EEG never goes in the repo (and CI can't download it), so every test
builds its own fake recording here. A fake channel is a sine wave at a chosen
frequency plus a little noise, which makes the right answer obvious: a 10 Hz
sine must show up as alpha power, a 6 Hz sine as theta, and so on.
"""

import matplotlib

matplotlib.use("Agg")  # never open plot windows during tests

import mne
import numpy as np
import pytest

SFREQ = 250.0  # the headset's sampling rate


def make_raw(freqs_hz, seconds=30.0, sfreq=SFREQ, amp_uv=20.0, noise_uv=2.0,
             ch_names=None, seed=0):
    """Fake recording: channel k is a sine at freqs_hz[k] plus white noise.

    Amplitudes are in microvolts; the returned MNE Raw holds volts, like a
    real file would.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * sfreq)
    t = np.arange(n) / sfreq
    data_uv = np.array([amp_uv * np.sin(2 * np.pi * f * t) for f in freqs_hz])
    data_uv += noise_uv * rng.standard_normal(data_uv.shape)
    if ch_names is None:
        ch_names = [f"EEG{k:02d}" for k in range(len(freqs_hz))]
    info = mne.create_info(list(ch_names), sfreq, ch_types="eeg")
    return mne.io.RawArray(data_uv * 1e-6, info, verbose="error")


@pytest.fixture
def raw_factory():
    """Lets a test build its own synthetic recording: raw_factory([10, 6], seconds=20)."""
    return make_raw

"""Tests for the blink policy: the fixed unmixing matrix fitted at calibration (unmix.py).

The fake recording has an independent rhythm on every channel (its own sine
plus its own noise) and one big, slow "blink" source mixed in: strongly at
Fp1/Fp2, weakly at F3/F4/Fz, barely at Pz/O1/O2, about every 2 s. Blinking
that often would skip most windows, so calibration should choose "unmix".
"""

import numpy as np
import pandas as pd
import pytest

from realtime.acquisition import DEFAULT_MONTAGE, ArraySource
from realtime.calibration import calibrate
from realtime.rtsp import RealtimeSignalProcessor

FS = 250
RHYTHM_HZ = [5.5, 6.5, 7.0, 13.0, 17.0, 9.0, 10.0, 11.0]    # one per channel
RHYTHM_UV = [6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 12.0, 12.0]      # O1/O2 carry big alpha
BLINK_WEIGHT = [1.0, 0.9, 0.3, 0.3, 0.35, 0.05, 0.03, 0.03]  # Fp1 Fp2 F3 F4 Fz Pz O1 O2
O1_O2 = [6, 7]


def recording(seconds, blinks=True, seed=0):
    """samples x 8 channels in uV."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    phases = rng.uniform(0, 2 * np.pi, 8)
    data = np.array(RHYTHM_UV) * np.sin(2 * np.pi * np.array(RHYTHM_HZ) * t[:, None] + phases)
    data += 3.0 * rng.standard_normal(data.shape)
    if blinks:
        bump = 200 * np.sin(np.pi * np.arange(int(0.3 * FS)) / (0.3 * FS))   # 0.3 s, 200 uV
        source = np.zeros(len(t))
        at = 1.0
        while at < seconds - 1:
            i = int(at * FS)
            source[i:i + len(bump)] += bump
            at += rng.uniform(1.5, 2.5)
        data += source[:, None] * np.array(BLINK_WEIGHT)
    return data


def windows_of(profile, data, chunk_samples=25, use_matrix=True):
    rtsp = RealtimeSignalProcessor(profile.channels, line_freq=profile.line_freq,
                                   limits=profile.limits(),
                                   unmix=profile.unmix_matrix() if use_matrix else None)
    source = ArraySource(data, DEFAULT_MONTAGE, chunk_samples=chunk_samples)
    return [w for chunk in source.chunks() for w in rtsp.process(chunk)]


def share(windows, reason):
    usable = [w for w in windows if w.quality not in ("warmup", "gap")]
    return np.mean([w.quality == reason for w in usable])


@pytest.fixture(scope="module")
def unmix_profile():
    data = recording(90, seed=1)
    return calibrate(ArraySource(data, DEFAULT_MONTAGE).chunks(), DEFAULT_MONTAGE, "u-blink",
                     line_freq=60, blink_policy="auto")


def test_auto_policy_fits_an_8x8_matrix_when_blinks_skip_too_much(unmix_profile):
    settings = unmix_profile.artifact_settings
    assert settings["blink_skip_share"]["before"] > 0.30
    assert settings["blink_policy"] == "unmix"
    assert unmix_profile.unmix_matrix().shape == (8, 8)
    assert settings["unmix"]["removed"]                       # at least one eye component
    assert settings["unmix"]["fit_residual"] < 1e-6           # M reproduces ica.apply()
    assert settings["blink_skip_share"]["after"] < 0.10


def test_matrix_stops_blink_skips_and_keeps_posterior_alpha(unmix_profile):
    live = recording(60, seed=2)
    with_matrix = windows_of(unmix_profile, live)
    without = windows_of(unmix_profile, live, use_matrix=False)
    assert share(without, "blink") > 0.5                      # skipping would lose most windows
    assert share(with_matrix, "blink") < 0.10                 # the matrix removed the blinks
    assert sum(w.blinks for w in with_matrix) > 10            # still counted (the feature)

    # O1/O2 alpha with the matrix, against the same recording with no blinks at all.
    truth = windows_of(unmix_profile, recording(60, blinks=False, seed=2), use_matrix=False)

    def alpha(windows):
        rows = pd.concat([w.rows for w in windows if w.quality == "ok"])
        return rows[rows["channel"].isin(["O1", "O2"])]["alpha"].mean()

    assert alpha(with_matrix) == pytest.approx(alpha(truth), rel=0.10)


def test_matrix_is_applied_causally_chunk_by_chunk(unmix_profile):
    live = recording(20, seed=3)
    small = windows_of(unmix_profile, live, chunk_samples=25)
    big = windows_of(unmix_profile, live, chunk_samples=250)
    assert [w.window_start for w in small] == [w.window_start for w in big]
    for a, b in zip(small, big):
        assert a.quality == b.quality
        np.testing.assert_allclose(a.rows[["theta", "alpha", "beta"]].to_numpy(),
                                   b.rows[["theta", "alpha", "beta"]].to_numpy(), rtol=1e-9)


def test_skip_policy_and_no_blinks_mean_no_matrix():
    data = recording(90, seed=4)
    forced = calibrate(ArraySource(data, DEFAULT_MONTAGE).chunks(), DEFAULT_MONTAGE, "u-skip",
                       line_freq=60, blink_policy="skip")
    assert forced.artifact_settings["blink_policy"] == "skip"
    assert forced.unmix_matrix() is None

    # Asked to unmix a recording with no blinks: Fp1's own 5.5 Hz rhythm (a
    # stand-in for frontal theta) passes clean_eeg's eye rule, because that rule
    # never looks at frequency. Only the below-4 Hz check stops it being
    # removed. With nothing left, it falls back to skipping and says why.
    quiet = recording(90, blinks=False, seed=4)
    fallback = calibrate(ArraySource(quiet, DEFAULT_MONTAGE).chunks(), DEFAULT_MONTAGE,
                         "u-quiet", line_freq=60, blink_policy="unmix")
    info = fallback.artifact_settings["unmix"]
    assert fallback.artifact_settings["blink_policy"] == "skip"
    assert fallback.unmix_matrix() is None
    assert info["passed_clean_eeg_rule"] and info["rejected_by_low_freq"]
    assert "no ICA component" in info["note"]

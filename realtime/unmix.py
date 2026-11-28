"""
Blink removal for the real-time path: one fixed matrix, fitted at calibration.

The design (Artifacts row): count blinks as a feature and log the share of
windows skipped. If it goes above about 30%, apply an unmixing matrix fitted
during calibration: one 8 x 8 multiply per sample, with no live fitting.

    M, info = fit_unmixing(filtered_uv, ch_names)    # calibration (calibration.py)
    cleaned = M @ x                                   # live, for every sample x (rtsp.py)

How M is made:
 1. ICA on the calibration recording, after the same causal filters the live
    path uses, so M sees the same kind of signal it will clean.
 2. Eye components are picked with clean_eeg.py's rule (same settings,
    imported from it): the component must correlate with the Fp/AF channels
    (ICA_EYE_CORRELATION) AND its map must be at least ICA_FRONTAL_RATIO times
    stronger at Fp/AF than on the rest of the head. One extra check of our
    own: most of its power must sit below 4 Hz (see EYE_LOW_FREQ_SHARE).
 3. Removing components with ica.apply() is a linear map of the channels, so
    M is fitted by least squares from (filtered, ica.apply(filtered)) on the
    calibration data. The leftover error ("fit_residual") should be ~0: if it
    is, M does exactly what ICA would have done, sample by sample.
If no component passes, there is no matrix and the session skips blink
windows as before (the caller logs why).
"""

import inspect
import logging

import numpy as np
from scipy.signal import welch

from clean_eeg import ICA_EYE_CORRELATION, ICA_FRONTAL_RATIO, ICA_MAX_COMPONENTS

from .interfaces import SFREQ
from .rtsp import FRONTAL_PREFIXES

log = logging.getLogger(__name__)

BLINK_SKIP_LIMIT = 0.30   # "auto" unmixes when blinks would skip more than this share of windows
EYE_MAX_FREQ_HZ = 4.0     # blinks and eye movements are slow ...
EYE_LOW_FREQ_SHARE = 0.5  # ... so an eye component needs > 50% of its 1-40 Hz power below
                          # EYE_MAX_FREQ_HZ. None turns this extra check off (clean_eeg's rule only).
MAX_FIT_RESIDUAL = 1e-6   # M must reproduce ica.apply() this closely


def eye_components(ica, raw, frontal, sfreq=SFREQ):
    """Which ICA components are eye artifacts. Returns (removed, details).

    The first two tests are clean_eeg.remove_artifacts_ica()'s rule, written
    out here because that function also plots and applies, and needs a Raw
    with a montage.
    """
    # Plain correlation with the frontal channels (clean_eeg explains why not z-scores).
    candidates, _ = ica.find_bads_eog(raw, ch_name=frontal, measure="correlation",
                                      threshold=ICA_EYE_CORRELATION, verbose="error")
    candidates = sorted(int(k) for k in candidates)
    # A real eye component is concentrated at the front of the head.
    maps = np.abs(ica.get_components())          # channels x components
    is_front = np.isin(raw.ch_names, frontal)
    if is_front.all():
        front_ratio = np.full(maps.shape[1], np.inf)
    else:
        front_ratio = maps[is_front].mean(axis=0) / maps[~is_front].mean(axis=0)
    passed = [k for k in candidates if front_ratio[k] >= ICA_FRONTAL_RATIO]

    # KNOWN RISK, and why the extra check exists: the eye rule above never
    # looks at frequency. Frontal theta (4-8 Hz, one of the team's key focus
    # features) is also strongest at the front of the head, so a frontal theta
    # source could pass it and be removed from every sample of the session.
    # Blinks and eye movements put most of their power below 4 Hz; frontal
    # theta doesn't. So we also require that.
    sources = ica.get_sources(raw).get_data()
    freqs, psd = welch(sources, fs=sfreq, nperseg=int(2 * sfreq))
    in_band = (freqs >= 1) & (freqs <= 40)
    low = (freqs >= 1) & (freqs < EYE_MAX_FREQ_HZ)
    low_share = psd[:, low].sum(axis=1) / psd[:, in_band].sum(axis=1)
    if EYE_LOW_FREQ_SHARE is None:
        removed = passed
    else:
        removed = [k for k in passed if low_share[k] > EYE_LOW_FREQ_SHARE]

    details = {
        "candidates": candidates,
        "frontal_ratio": {k: float(front_ratio[k]) for k in candidates},
        "passed_clean_eeg_rule": passed,
        "low_freq_share": {k: float(low_share[k]) for k in candidates},
        "rejected_by_low_freq": [k for k in passed if k not in removed],
        "removed": removed,
    }
    return removed, details


def fit_unmixing(filtered_uv, ch_names, sfreq=SFREQ):
    """Fit the cleaning matrix M from filtered calibration data (samples x channels).

    Returns (M, info). M is channels x channels, or None if no eye component
    was found (info["note"] says why).
    """
    import mne

    ch_names = list(ch_names)
    frontal = [ch for ch in ch_names if ch.upper().startswith(FRONTAL_PREFIXES)]
    info = {"method": "ica", "frontal_channels": frontal,
            "eye_correlation": ICA_EYE_CORRELATION, "frontal_ratio_min": ICA_FRONTAL_RATIO,
            "eye_low_freq_share_min": EYE_LOW_FREQ_SHARE, "eye_max_freq_hz": EYE_MAX_FREQ_HZ}
    if not frontal:
        info["note"] = "no Fp/AF channel to find blinks with"
        return None, info

    # Centre each channel, so ICA's mean removal is ~0 and M is a pure matrix
    # (the live signal is band-passed, so its mean is ~0 too).
    x = filtered_uv - filtered_uv.mean(axis=0)
    raw = mne.io.RawArray(x.T * 1e-6, mne.create_info(ch_names, sfreq, ch_types="eeg"),
                          verbose="error")
    # Same component count as clean_eeg: ICA can't use more than channels - 1.
    n_components = min(ICA_MAX_COMPONENTS, len(ch_names) - 1)
    # A fixed seed, so the same calibration always gives the same matrix.
    # (MNE 1.13 renamed random_state to rng; older versions only know random_state.)
    seed = {"rng": 0} if "rng" in inspect.signature(mne.preprocessing.ICA).parameters else {"random_state": 0}
    ica = mne.preprocessing.ICA(n_components=n_components, max_iter="auto", **seed)
    ica.fit(raw, verbose="error")
    removed, details = eye_components(ica, raw, frontal, sfreq)
    info.update(n_components=n_components, **details)
    if not removed:
        info["note"] = ("no ICA component passed the eye rule"
                        + (" (some failed the below-4 Hz check)" if details["rejected_by_low_freq"] else ""))
        return None, info

    ica.exclude = removed
    cleaned = ica.apply(raw.copy(), verbose="error").get_data().T * 1e6
    # cleaned ~= x @ B for one matrix B; then for one sample, x_clean = B.T @ x.
    B, *_ = np.linalg.lstsq(x, cleaned, rcond=None)
    residual = float(np.linalg.norm(cleaned - x @ B) / np.linalg.norm(cleaned))
    info["fit_residual"] = residual
    if residual > MAX_FIT_RESIDUAL:
        log.warning("unmixing matrix reproduces ICA only to %.2g (expected ~0)", residual)
    return B.T, info

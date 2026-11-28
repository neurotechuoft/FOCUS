"""
Project FOCUS · Signal Processing · Week 2

Takes a raw EEG recording, cleans it, cuts it into 2-second windows and
writes the band power table that Detection & ML reads.

    python signal_processing/clean_eeg.py path/to/your_file.edf

Options:
    --line-freq 50      power-line frequency for the notch (default: read from
                        the file, else 60 Hz for Canada). ds008496 needs 50.
    --artifact METHOD   threshold, ica, both or none (default: ARTIFACT_METHOD)
    --out PATH          where to write the table (default: outputs/band_power_table.csv)

Output: outputs/band_power_table.csv with one row per window per channel:

    window_start, channel, theta, alpha, beta

Detection's code depends on those exact column names, so don't rename them.
If you want to add a column (for example delta, or a "bad" flag), add it to
the end and tell Detection in the chat.

Cleaning steps (each one is marked "TODO n (done)" in the code below):
    1. bandpass filter 1-40 Hz      in clean_eeg()
    2. notch at the power line      in clean_eeg()
    3. artifact method A            in is_bad_window()   (peak-to-peak threshold)
    4. artifact method B            in remove_artifacts_ica()
To compare methods A and B on a recording and make the before/after plot:
    python signal_processing/compare_artifacts.py path/to/file.fif --line-freq 50
"""

import argparse
import inspect
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files instead of opening windows
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

# ---------------------------------------------------------------------------
# Settings everyone agreed on. Change these only after talking to Detection.
# ---------------------------------------------------------------------------
WINDOW_SECONDS = 2.0   # each window is 2 s long
STEP_SECONDS = 0.5     # a new window starts every 0.5 s
BANDS = {
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (13, 30),
}
TABLE_COLUMNS = ["window_start", "channel"] + list(BANDS)
OUT_DIR = Path("outputs")

# ---------------------------------------------------------------------------
# Cleaning settings (Signal Processing's choices, see compare_artifacts.py)
# ---------------------------------------------------------------------------
BANDPASS_HZ = (1.0, 40.0)
DEFAULT_LINE_HZ = 60       # Canada. Use --line-freq 50 for data recorded at 50 Hz
ARTIFACT_METHOD = "both"   # "threshold", "ica", "both" (ICA, then threshold) or "none"
PTP_LIMIT_UV = None        # threshold method: a fixed limit in uV, e.g. 150, or
PTP_FACTOR = 3.0           # None = per channel, PTP_FACTOR x that channel's median
ICA_MAX_COMPONENTS = 15
ICA_EYE_CORRELATION = 0.5  # ICA removes a component only if it correlates this
ICA_FRONTAL_RATIO = 2.0    # much with Fp/AF channels AND its map is at least this
                           # many times stronger at Fp/AF than on the rest of the head


# ---------------------------------------------------------------------------
# Step 1: load
# ---------------------------------------------------------------------------
def load_eeg(path):
    print(f"Loading {path}")
    raw = mne.io.read_raw(path, preload=True, verbose="error")
    raw.pick("eeg")  # keep only EEG channels
    print(f"  {len(raw.ch_names)} channels, {raw.info['sfreq']:.0f} Hz, "
          f"{raw.times[-1] / 60:.1f} minutes")
    return raw


# ---------------------------------------------------------------------------
# Step 2: clean
# ---------------------------------------------------------------------------
def clean_eeg(raw, line_freq=None, method=ARTIFACT_METHOD):
    """Return a cleaned copy of the recording."""
    raw = raw.copy()

    # TODO 1 (done): bandpass 1-40 Hz. Removes slow drift (sweat, movement)
    # and high-frequency muscle noise. The 1 Hz high-pass is also what ICA
    # needs to fit well.
    lo, hi = BANDPASS_HZ
    raw.filter(l_freq=lo, h_freq=hi, verbose="error")

    # TODO 2 (done): notch at the power-line frequency (60 Hz in Canada,
    # 50 Hz in Europe and most of Asia). Finding: once the bandpass stops at
    # 40 Hz, the notch barely changes theta, alpha or beta (compare_artifacts.py
    # prints by how much). We keep it so line noise stays out if anyone
    # widens the bandpass later.
    line_freq = line_freq or raw.info["line_freq"] or DEFAULT_LINE_HZ
    raw.notch_filter(freqs=line_freq, verbose="error")
    print(f"  bandpass {lo:g}-{hi:g} Hz, notch {line_freq:g} Hz")

    if method in ("ica", "both"):
        raw = remove_artifacts_ica(raw)
    return raw


def remove_artifacts_ica(raw, plot_path=OUT_DIR / "ica_components.png"):
    """Artifact method B: ICA to remove blinks and eye movements.

    Changes raw in place and returns it.
    """
    # TODO 4 (done). ICA can't find more components than channels minus one
    # (the starter's 15 crashes on a 14-channel headset).
    n_components = min(ICA_MAX_COMPONENTS, len(raw.ch_names) - 1)
    # With 1 or 2 channels that leaves at most 1 component, which MNE refuses,
    # and there is nothing to unmix anyway (e.g. bench-testing a board with
    # only a couple of electrodes wired). Skip ICA; the threshold still runs.
    if n_components < 2:
        print(f"  ICA: needs at least 3 channels, this recording has "
              f"{len(raw.ch_names)}, nothing removed")
        return raw
    # A fixed seed, so the same file always gives the same components. MNE
    # 1.13 renamed random_state to rng (and will drop the old name); older
    # versions only know random_state, so use whichever this MNE has.
    seed = ({"rng": 0} if "rng" in inspect.signature(mne.preprocessing.ICA).parameters
            else {"random_state": 0})
    ica = mne.preprocessing.ICA(n_components=n_components, max_iter="auto", **seed)
    ica.fit(raw, verbose="error")

    # Consumer headsets have no EOG channel (and load_eeg drops EOG anyway),
    # so the electrodes closest to the eyes stand in for one.
    frontal = [ch for ch in raw.ch_names if ch.upper().startswith(("FP", "AF"))]
    if not frontal:
        print("  ICA: no Fp/AF channel to find blinks with, nothing removed")
        return raw
    # Plain correlation, not MNE's default z-score: with only ~13 components a
    # z-score above 3 is nearly impossible, so blinks would never be caught.
    candidates, _ = ica.find_bads_eog(raw, ch_name=frontal, measure="correlation",
                                      threshold=ICA_EYE_CORRELATION, verbose="error")

    # Correlation alone isn't enough. On ds008496 it also picks a component
    # spread evenly over the whole head (blinks mixed with signal every
    # channel shares). Removing that one cut occipital alpha by 60%. A real
    # eye component is concentrated at the front of the head, so keep only those.
    maps = np.abs(ica.get_components())  # channels x components
    is_front = np.isin(raw.ch_names, frontal)
    if is_front.all():
        front_ratio = np.full(maps.shape[1], np.inf)
    else:
        front_ratio = maps[is_front].mean(axis=0) / maps[~is_front].mean(axis=0)
    eyes = [int(k) for k in candidates if front_ratio[k] >= ICA_FRONTAL_RATIO]
    spared = [int(k) for k in candidates if front_ratio[k] < ICA_FRONTAL_RATIO]
    ica.exclude = eyes
    print(f"  ICA: {n_components} components, removed {eyes} (eye components "
          f"matched to {', '.join(frontal)})"
          + (f", kept whole-head {spared}" if spared else ""))

    # Save the component maps so a person can check the pick: a blink
    # component is strong at the front of the head and weak at the back.
    if plot_path and raw.get_montage() is not None:
        Path(plot_path).parent.mkdir(exist_ok=True)
        figs = ica.plot_components(show=False)
        (figs[0] if isinstance(figs, list) else figs).savefig(plot_path, dpi=120)
    return ica.apply(raw, verbose="error")


# ---------------------------------------------------------------------------
# Step 3: cut into windows
# ---------------------------------------------------------------------------
def make_windows(raw):
    """Yield (start time in seconds, data array of shape channels x samples)."""
    sfreq = raw.info["sfreq"]
    win = int(WINDOW_SECONDS * sfreq)
    step = int(STEP_SECONDS * sfreq)
    data = raw.get_data() * 1e6  # volts -> microvolts
    for start in range(0, data.shape[1] - win + 1, step):
        yield start / sfreq, data[:, start:start + win]


def ptp_limits(raw):
    """Per-channel peak-to-peak limit in uV for is_bad_window()."""
    if PTP_LIMIT_UV is not None:
        return np.full(len(raw.ch_names), float(PTP_LIMIT_UV))
    ptps = np.array([w.max(axis=1) - w.min(axis=1) for _, w in make_windows(raw)])
    return PTP_FACTOR * np.median(ptps, axis=0)


def is_bad_window(window_uv, limits_uv):
    """Artifact method A: flag a window that is too noisy to trust."""
    # TODO 3 (done): bad if any channel's peak-to-peak amplitude is over its
    # limit. A fixed 150 uV threw out 85% of windows on the Emotiv EPOC X
    # (ds008496), because typical amplitude differs a lot between headsets
    # and channels (frontal channels run about 2-3x higher than occipital).
    # So by default each channel's limit is PTP_FACTOR x its own median.
    ptp = window_uv.max(axis=1) - window_uv.min(axis=1)
    return bool((ptp > limits_uv).any())


# ---------------------------------------------------------------------------
# Step 4: band power per window
# ---------------------------------------------------------------------------
def band_power_table(raw, reject=True):
    sfreq = raw.info["sfreq"]
    limits = ptp_limits(raw) if reject else None
    rows, n_total, n_bad = [], 0, 0
    for start, window in make_windows(raw):
        n_total += 1
        if reject and is_bad_window(window, limits):
            n_bad += 1
            continue
        freqs, psd = welch(window, fs=sfreq, nperseg=window.shape[1])
        for ch_idx, ch_name in enumerate(raw.ch_names):
            row = {"window_start": round(start, 3), "channel": ch_name}
            for band, (lo, hi) in BANDS.items():
                in_band = (freqs >= lo) & (freqs < hi)
                row[band] = psd[ch_idx, in_band].mean()  # uV^2/Hz
            rows.append(row)

    print(f"  {n_total} windows, {n_bad} thrown out as bad "
          f"({100 * n_bad / max(n_total, 1):.0f}%)")
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Clean an EEG recording and write the band power table.")
    parser.add_argument("file", help="EEG file (.fif, .edf, .bdf, .set or .vhdr)")
    parser.add_argument("--line-freq", type=float,
                        help="power-line frequency in Hz (default: from the file, else 60)")
    parser.add_argument("--artifact", choices=["threshold", "ica", "both", "none"],
                        default=ARTIFACT_METHOD,
                        help=f"artifact method (default: {ARTIFACT_METHOD})")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "band_power_table.csv",
                        help="output CSV (default: outputs/band_power_table.csv)")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = load_eeg(args.file)
    print(f"Cleaning (artifact method: {args.artifact})")
    clean = clean_eeg(raw, line_freq=args.line_freq, method=args.artifact)
    print("Building band power table")
    table = band_power_table(clean, reject=args.artifact in ("threshold", "both"))

    table.to_csv(args.out, index=False)
    print(f"\nSaved {len(table)} rows -> {args.out}")
    print(table.head())


if __name__ == "__main__":
    main()

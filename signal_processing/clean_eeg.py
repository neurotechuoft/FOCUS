"""
Project FOCUS · Signal Processing · Week 2

Takes a raw EEG recording, cleans it, cuts it into 2-second windows and
writes the band power table that Detection & ML reads.

    python signal_processing/clean_eeg.py path/to/your_file.edf

Output: outputs/band_power_table.csv with one row per window per channel:

    window_start, channel, theta, alpha, beta

Detection's code depends on those exact column names, so don't rename them.
If you want to add a column (for example delta, or a "bad" flag), add it to
the end and tell Detection in the chat.

What's already done for you:
    loading, windowing (2 s windows that move every 0.5 s), band power,
    writing the table. So the script runs end to end from day one.

Your tasks (search for "TODO" in this file):
    1. bandpass filter              in clean_eeg()
    2. 50 Hz notch filter           in clean_eeg()
    3. artifact method A            in is_bad_window()   (simple threshold)
    4. artifact method B            in remove_artifacts_ica()
    Then compare A and B and write down what worked in the Week 2 doc.

Until a TODO is done, that step just passes the data through unchanged and
prints a reminder, so nothing crashes.
"""

import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis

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
BANDPASS_LOW_HZ = 1.0    # removes slow drift (sweat, movement)
BANDPASS_HIGH_HZ = 40.0  # removes high-frequency muscle noise
NOTCH_HZ = 50.0
BAD_WINDOW_PTP_UV = 210.0  # artifact method A: reject if any channel's peak-to-peak exceeds this
ARTIFACT_METHODS = ("both", "threshold", "ica", "none")
ICA_COMPONENTS = 15
ICA_FRONTAL_CHANNELS = ("Fp1", "Fp2")  # sit above the eyes, so blinks show up here first
ICA_MIN_FRONTAL_RATIO = 3.0  # blink component: weights on the forehead >= 3x the average channel
ICA_MIN_KURTOSIS = 10.0      # blink component: spiky (blinks are short and sharp)
TABLE_COLUMNS = ["window_start", "channel"] + list(BANDS)
OUT_DIR = Path("outputs")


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
# Step 2: clean (YOUR CODE)
# ---------------------------------------------------------------------------
def clean_eeg(raw, use_ica=True):
    """Return a cleaned copy of the recording."""
    raw = raw.copy()

    # TODO 1: bandpass filter. Keep roughly 1 to 40 Hz.
    # Hint: raw.filter(l_freq=..., h_freq=..., verbose="error")
    # Why: removes slow drift (sweat, movement) and high-frequency muscle noise.
    raw.filter(l_freq=BANDPASS_LOW_HZ, h_freq=BANDPASS_HIGH_HZ, verbose="error")
    print(f"  bandpass filter {BANDPASS_LOW_HZ}-{BANDPASS_HIGH_HZ} Hz applied")

    # TODO 2: notch filter at 50 Hz (dots dataset was recorded in Australia, 50 Hz mains).
    # Hint: raw.notch_filter(freqs=..., verbose="error")
    # Check: if your bandpass already stops at 40 Hz, does the notch still
    # change anything? Write down what you find.
    raw.notch_filter(freqs=NOTCH_HZ, verbose="error")
    print(f"  notch filter {NOTCH_HZ} Hz applied")

    if use_ica:
        raw = remove_artifacts_ica(raw)
    return raw


def remove_artifacts_ica(raw):
    """Artifact method B: ICA to remove blinks (and maybe jaw clenches)."""
    # TODO 4: use ICA to find and remove the blink component.
    # Hints:
    #   ica = mne.preprocessing.ICA(n_components=15, random_state=0)
    #   ica.fit(raw)
    #   ica.plot_components()   # look for the one that's strong at the front
    #   ica.exclude = [...]     # the blink component number(s)
    #   raw = ica.apply(raw)
    # If the dataset has EOG channels, ica.find_bads_eog(raw) can pick them for you.
    # MNE tutorial: search "mne repairing artifacts with ICA".
    # This dataset has no separate eye (EOG) channels, so find_bads_eog finds
    # nothing. Instead we pick components that are both strongest at the front
    # of the head and spiky, which is what a blink looks like.
    ica = mne.preprocessing.ICA(n_components=ICA_COMPONENTS, random_state=0, max_iter="auto")
    ica.fit(raw, verbose="error")

    frontal = [raw.ch_names.index(ch) for ch in ICA_FRONTAL_CHANNELS if ch in raw.ch_names]
    if not frontal:
        print("  ICA skipped: no frontal channels found to identify blinks")
        return raw

    weights = np.abs(ica.get_components())  # channels x components
    frontal_ratio = weights[frontal].mean(axis=0) / weights.mean(axis=0)
    spikiness = kurtosis(ica.get_sources(raw).get_data(), axis=1)

    ica.exclude = [
        int(i) for i in range(ICA_COMPONENTS)
        if frontal_ratio[i] >= ICA_MIN_FRONTAL_RATIO and spikiness[i] >= ICA_MIN_KURTOSIS
    ]
    print(f"  ICA removed components {ica.exclude} (blinks)")
    return ica.apply(raw, verbose="error")


# ---------------------------------------------------------------------------
# Step 3: cut into windows (done for you)
# ---------------------------------------------------------------------------
def make_windows(raw):
    """Yield (start time in seconds, data array of shape channels x samples)."""
    sfreq = raw.info["sfreq"]
    win = int(WINDOW_SECONDS * sfreq)
    step = int(STEP_SECONDS * sfreq)
    data = raw.get_data() * 1e6  # volts -> microvolts
    for start in range(0, data.shape[1] - win + 1, step):
        yield start / sfreq, data[:, start:start + win]


def is_bad_window(window_uv):
    """Artifact method A: flag a window that is too noisy to trust."""
    # TODO 3: return True if this window has a blink or jaw clench in it.
    # Simple first try: peak-to-peak amplitude on any channel above a limit.
    #   ptp = window_uv.max(axis=1) - window_uv.min(axis=1)
    #   return bool((ptp > 150).any())
    # 150 microvolts is a common starting point. Try a few values and see how
    # many windows get thrown out. Losing more than about 20% is too strict.
    ptp = window_uv.max(axis=1) - window_uv.min(axis=1)
    return bool((ptp > BAD_WINDOW_PTP_UV).any())


# ---------------------------------------------------------------------------
# Step 4: band power per window (done for you)
# ---------------------------------------------------------------------------
def band_power_table(raw, use_threshold=True):
    sfreq = raw.info["sfreq"]
    rows, n_total, n_bad = [], 0, 0
    for start, window in make_windows(raw):
        n_total += 1
        if use_threshold and is_bad_window(window):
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
    if len(sys.argv) < 2:
        print("Usage: python signal_processing/clean_eeg.py path/to/file.edf "
              "[--artifact both|threshold|ica|none]")
        sys.exit(1)

    method = "both"
    if "--artifact" in sys.argv:
        method = sys.argv[sys.argv.index("--artifact") + 1]
    if method not in ARTIFACT_METHODS:
        print(f"Unknown --artifact '{method}'. Choose from: {', '.join(ARTIFACT_METHODS)}")
        sys.exit(1)

    OUT_DIR.mkdir(exist_ok=True)
    raw = load_eeg(sys.argv[1])
    print(f"Cleaning (artifact method: {method})")
    clean = clean_eeg(raw, use_ica=method in ("ica", "both"))
    print("Building band power table")
    table = band_power_table(clean, use_threshold=method in ("threshold", "both"))

    out = OUT_DIR / ("band_power_table.csv" if method == "both"
                     else f"band_power_table_{method}.csv")
    table.to_csv(out, index=False)
    print(f"\nSaved {len(table)} rows -> {out}")
    print(table.head())


if __name__ == "__main__":
    main()

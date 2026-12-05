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
    2. 60 Hz notch filter           in clean_eeg()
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
# Step 1: load
# ---------------------------------------------------------------------------
def load_eeg(path):
    print(f"Loading {path}")
    raw = mne.io.read_raw(path, preload=True, verbose="error")
    raw.pick("eeg")  # keep only EEG channels
    if "PPG" in raw.ch_names: # PPG sensor was attached in this study. PPG is an unused device slot that holds no signal so i removed it.
        raw.drop_channels("PPG")
    # set the positions of each electrode to be able to plot in ica.plot_components() 
    # i used the standardized one since no specification was given in the dataset.
    # however, the cap that they used to collect the data justifies choosing the standard setting
    raw.set_montage("standard_1005", match_case=False, on_missing="ignore", verbose="error")
    print(f"  {len(raw.ch_names)} channels, {raw.info['sfreq']:.0f} Hz, "
          f"{raw.times[-1] / 60:.1f} minutes")
    return raw


# ---------------------------------------------------------------------------
# Step 2: clean (YOUR CODE)
# ---------------------------------------------------------------------------
def clean_eeg(raw):
    """Return a cleaned copy of the recording."""
    raw = raw.copy()

    # TODO 1: bandpass filter. Keep roughly 1 to 40 Hz.
    # Hint: raw.filter(l_freq=..., h_freq=..., verbose="error")
    # Why: removes slow drift (sweat, movement) and high-frequency muscle noise.
    raw = raw.filter(l_freq=1, h_freq=40, verbose="error")

    # TODO 2: notch filter at 60 Hz (power lines in Canada are 60 Hz).
    # Hint: raw.notch_filter(freqs=..., verbose="error")
    # Check: if your bandpass already stops at 40 Hz, does the notch still
    # change anything? Write down what you find.
    raw = raw.notch_filter(freqs=60, verbose="error")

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
    ica = mne.preprocessing.ICA(n_components=15, random_state=0)
    ica.fit(raw)
    # # look for the one that's strong at the front
    # figs = ica.plot_components(show=False)
    # figs = figs if isinstance(figs, list) else [figs]
    # OUT_DIR.mkdir(exist_ok=True)
    # for i, fig in enumerate(figs):
    #     fig.savefig(OUT_DIR / f"ica_components_{i}.png", dpi=150)
    ica.exclude = [11,14]     # the blink component number(s)
    raw = ica.apply(raw)
    return raw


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
    return bool((ptp > 125).any())


# ---------------------------------------------------------------------------
# Step 4: band power per window (done for you)
# ---------------------------------------------------------------------------
def band_power_table(raw):
    sfreq = raw.info["sfreq"]
    rows, n_total, n_bad = [], 0, 0
    for start, window in make_windows(raw):
        n_total += 1
        if is_bad_window(window):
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
        print("Usage: python signal_processing/clean_eeg.py path/to/file.edf")
        sys.exit(1)

    OUT_DIR.mkdir(exist_ok=True)
    raw = load_eeg(sys.argv[1])
    print("Cleaning")
    clean = clean_eeg(raw)
    print("Building band power table")
    table = band_power_table(clean)

    out = OUT_DIR / "band_power_table.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved {len(table)} rows -> {out}")
    print(table.head())


if __name__ == "__main__":
    main()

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
#Estimate the frequency power spectrum
from scipy.signal import welch
import matplotlib.pyplot as plt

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

    raw = mne.io.read_raw(
        path,
        preload=True, #load to RAM to be processable through filtering
        verbose="error" #prints only errors
    )
#change cuz previously heart signals are included and reject everything in method a
    if "ECG" in raw.ch_names:
        raw.set_channel_types({"ECG": "ecg"})
    print("Channel names:", raw.ch_names)
    print("Channel types:", raw.get_channel_types())
    raw.pick("eeg")

    print(f"  {len(raw.ch_names)} channels, "
          f"{raw.info['sfreq']:.0f} Hz, "
          f"{raw.times[-1] / 60:.1f} minutes")

    return raw


# ---------------------------------------------------------------------------
# Step 2: clean (YOUR CODE)
# ---------------------------------------------------------------------------
def clean_eeg(raw):
    """Return a filtered and downsampled copy."""
    raw = raw.copy() #need to create copy to not directly change the raw

    # TODO 2: Remove 50 Hz power line interference in Australia
    if raw.info["sfreq"] / 2 > 50:
        raw.notch_filter(
            freqs=[50],
            verbose="error"
        )
        print("  Applied 50 Hz notch filter")

    # TODO 1: Keep frequencies between 1 and 40 Hz
    raw.filter(
        l_freq=1.0,
        h_freq=40.0,
        verbose="error"
    )
    print("  Applied 1-40 Hz bandpass filter")

    # Downsample to reduce computational cost
    if raw.info["sfreq"] > 250:
        raw.resample(250)
        print("  Downsampled to 250 Hz")

    return raw #filtered and downsampled copy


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
    raw = raw.copy()

    # Create the ICA model
    #estimate 15 independent components in a reduced-dimensional representation
    #not random so we can get back to this
    n_components = min(15, len(raw.ch_names)) #either 15 or max channel numbers
    if n_components < 2:
        print("  Not enough EEG channels for ICA; skipping artifact removal")
        return raw

    ica = mne.preprocessing.ICA(
        n_components=n_components,
        random_state=0,
        max_iter="auto" #Lets MNE choose the optimization iteration limit
    )

    # Decompose the EEG into independent components
    raw.set_montage(#describes where the EEG electrodes are physically positioned on the scalp.
    "standard_1020", #Standardized electrode coordinates
    match_case=False, # Case nonsensitive
    on_missing="warn" #warn if an electrode can't be matched
    )
    ica.fit(raw)
    ica.plot_components() #produces 15 scalp topographic maps

    # Find a frontal EEG channel as an eye-blink reference
    frontal = next(
        (ch for ch in raw.ch_names
         if ch.lower() in ["fp1", "fp2", "fpz"]), #we know that frontal channels are prone to blinkings, use them to help identify
        None
    )

    if frontal is not None:
        blink_indices, scores = ica.find_bads_eog(
    #usually eog is electrooculography, which measures electrical activity associated with the eyes
    #we don't have that so we use the frontal to use as reference for ica to see which has a high similarity with it
    #closer = higher scores
        raw,
        ch_name=frontal,
        measure="correlation",
        threshold=0.5
    )

        print("  Frontal reference:", frontal)
        print("  Candidate blink components:", blink_indices)

        ica.plot_scores(scores)
        #plot correlation with frontal reference
        ica.plot_sources(raw)
        #plot component waveforms over time
        # Inspect the suggested components before removal
        selected = input(
            "Enter confirmed blink component numbers "
            "(comma separated, blank for none): "
        ).strip()

        ica.exclude = (
            [int(i.strip()) for i in selected.split(",")]
            if selected else []
        )

    else:
        print("  No frontal reference channel found.")

        ica.plot_sources(raw)

        selected = input(
            "Enter artifact component numbers "
            "(comma separated, blank for none): "
        ).strip()

        ica.exclude = (
            [int(i.strip()) for i in selected.split(",")]
            if selected else []
        )

    print("  Removing ICA components:", ica.exclude)

    # Reconstruct EEG without the selected components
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
    #calculate peak to peak
    #each 2s windows contain 63 eeg channels, and 500 periods at 250hz
    return bool((ptp > 150).any())
    #if any false, entire is disregarded

#changing the threshold for bad windows, not rly used in the new dataset
def analyze_threshold(raw):

    thresholds = [100, 150, 200, 250, 300, 400, 500]

    bad_counts = np.zeros(len(raw.ch_names), dtype=int)
    all_ptp = []

    for _, window in make_windows(raw):

        ptp = window.max(axis=1) - window.min(axis=1)

        all_ptp.append(ptp)

        bad_counts += (ptp > 150)

    all_ptp = np.array(all_ptp)
    n_windows = len(all_ptp)

    print("\nChannel rejection statistics:")

    for i in np.argsort(bad_counts)[::-1]:

        print(f"{raw.ch_names[i]}: "
              f"{bad_counts[i]}/{n_windows} "
              f"({100 * bad_counts[i] / n_windows:.1f}%)")

    print("\nThreshold comparison:")

    for threshold in thresholds:

        rejected = np.any(all_ptp > threshold, axis=1).sum()

        print(f"{threshold} uV: "
              f"{rejected}/{n_windows} rejected "
              f"({100 * rejected / n_windows:.1f}%)")

# ---------------------------------------------------------------------------
# Step 4: band power per window (done for you)
# ---------------------------------------------------------------------------
def band_power_table(raw, reject_bad=True):
    sfreq = raw.info["sfreq"]
    rows, n_total, n_bad = [], 0, 0
    for start, window in make_windows(raw):
        n_total += 1
        if reject_bad and is_bad_window(window):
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
        print("Usage: python signal_processing/clean_eeg.py path/to/file")
        sys.exit(1) #if u didn't include filename

    OUT_DIR.mkdir(exist_ok=True)

    raw = load_eeg(sys.argv[1])

    print("Cleaning")
    #loads cleaned downsampled eeg
    clean = clean_eeg(raw)


    print("Showing EEG after the notch and bandpass filters. Close the plot to continue.")
    clean.plot(
        duration=10,
        n_channels=8,
        title="After 50 Hz notch and 1-40 Hz bandpass filters",
        block=True
        #wait to continue after closing
    )

    # Baseline: no additional artifact removal
    print("\nBaseline")
    baseline = band_power_table(clean, False)
    baseline.to_csv(OUT_DIR / "baseline.csv", index=False)

    # Method A: threshold rejection
    print("\nMethod A: Threshold")
    table_a = band_power_table(clean, True)
    table_a.to_csv(OUT_DIR / "threshold.csv", index=False)
    analyze_threshold(clean)

    # Method B: ICA
    print("\nMethod B: ICA")
    ica_clean = remove_artifacts_ica(clean)
    print("\nThreshold comparison after ICA:")
    analyze_threshold(ica_clean)
    table_b = band_power_table(ica_clean, False)
    table_b.to_csv(OUT_DIR / "ica.csv", index=False)

    # Compare the number of windows retained
    print("\nComparison:")
    print("Baseline windows:", baseline["window_start"].nunique())
    print("Method A windows:", table_a["window_start"].nunique())
    print("Method B windows:", table_b["window_start"].nunique())

    # Compare artifacts before and after ICA
    bad_before = sum(
        is_bad_window(w) for _, w in make_windows(clean)
    )

    bad_after = sum(
        is_bad_window(w) for _, w in make_windows(ica_clean)
    )

    print("Noisy windows before ICA:", bad_before)
    print("Noisy windows after ICA:", bad_after)

    # Combined method: ICA + threshold rejection
    print("\nMethod C: ICA + Threshold")

    table_c = band_power_table(
        ica_clean,
        reject_bad=True
    )

    table_c.to_csv(
        OUT_DIR / "band_power_table.csv",
        index=False
    )

    print(
        "Final clean windows:",
        table_c["window_start"].nunique()
    )

    # Visual comparison
    clean.plot(
        duration=10,
        n_channels=8,
        title="Before ICA",
        block=True
    )

    ica_clean.plot(
        duration=10,
        n_channels=8,
        title="After ICA",
        block=True
    )


    def plot_before_after(before, after, channel="Fp1", start=0):
        duration = 10
        sfreq = before.info["sfreq"]

        start_idx = int(start * sfreq)
        end_idx = int((start + duration) * sfreq)

        before_data = before.get_data(
            picks=[channel],
            start=start_idx,
            stop=end_idx
        )[0] * 1e6

        after_data = after.get_data(
            picks=[channel],
            start=start_idx,
            stop=end_idx
        )[0] * 1e6

        times = np.arange(len(before_data)) / sfreq + start

        fig, ax = plt.subplots(
            2, 1, figsize=(12, 6),
            sharex=True, sharey=True
        )

        ax[0].plot(times, before_data)
        ax[0].set_title(f"{channel} - Before ICA")
        ax[0].set_ylabel("Amplitude (uV)")

        ax[1].plot(times, after_data)
        ax[1].set_title(f"{channel} - After ICA")
        ax[1].set_ylabel("Amplitude (uV)")
        ax[1].set_xlabel("Time (s)")

        plt.tight_layout()
        plt.savefig(
            OUT_DIR / "before_after_ica.png",
            dpi=200
        )
        plt.show()

    plot_before_after(clean, ica_clean)


if __name__ == "__main__":
    main()

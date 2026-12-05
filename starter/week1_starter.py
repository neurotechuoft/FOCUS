"""
Project FOCUS · Software · Week 1 starter script

What this does (starter tasks 2 and 3):
  1. Loads an EEG recording
  2. Prints the info you need for your Week 1 doc (sampling rate, channels, length)
  3. Plots 10 seconds of raw EEG
  4. Filters the signal and calculates theta, alpha and beta power
  5. Saves all plots into a folder called week1_outputs/

How to run it:
  Option A, use your own OpenNeuro file (.edf, .bdf, .set, .vhdr or .fif):
      python week1_starter.py path/to/your_file.edf

  Option B, no file yet? Run it with nothing after the name and it downloads
  a small free example recording (PhysioNet EEG, person resting with eyes open):
      python week1_starter.py

Setup (starter task 1):
      pip install mne numpy scipy matplotlib
"""

'''
notes for myself
a .set file holds the recordings metadata (channel names, sampling rate, number of samples, event list).
its the file i open.

a .fdt file has the The raw EEG numbers (voltage and timepoint for every channel).
'''
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne # an open-source Python package designed for exploring, visualizing, and analyzing human neurophysiological data
import numpy as np

# Brain wave bands we care about (in Hz). Slow -> fast.
BANDS = {
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (13, 30),
}

PLOT_SECONDS = 10          # how much raw EEG to plot
MAX_CHANNELS_TO_PLOT = 8   # plotting 64 channels at once is unreadable
OUT_DIR = Path("week1_outputs")


# ---------------------------------------------------------------------------
# Step 1: load the data
# ---------------------------------------------------------------------------
def load_eeg(path=None):
    if path:
        print(f"Loading your file: {path}")
        raw = mne.io.read_raw(path, preload=True, verbose="error") # verbose is what will be printed. this means it will print errors and warnings only.
        source = Path(path).name
    else:
        print("No file given, downloading the example recording (only the first time)...")
        files = mne.datasets.eegbci.load_data(1, [1], update_path=True)
        raw = mne.io.read_raw_edf(files[0], preload=True, verbose="error")
        mne.datasets.eegbci.standardize(raw)  # cleans up channel names
        source = "PhysioNet EEG Motor Movement/Imagery dataset, subject 1, run 1 (eyes open rest)"

    # Keep only EEG channels (drops things like stim/trigger channels)
    raw.pick("eeg")
    return raw, source


# ---------------------------------------------------------------------------
# Step 2: print the basics for your Week 1 doc
# ---------------------------------------------------------------------------
def describe(raw, source):
    sfreq = raw.info["sfreq"]
    n_ch = len(raw.ch_names)
    minutes = raw.times[-1] / 60
    print("\n===== Copy this into your Week 1 doc =====")
    print(f"Dataset / source : {source}")
    print(f"Sampling rate    : {sfreq:.0f} Hz ({sfreq:.0f} readings per second)")
    print(f"Channels         : {n_ch}")
    print(f"Recording length : {minutes:.1f} minutes")
    print(f"Channel names    : {', '.join(raw.ch_names[:10])}{' ...' if n_ch > 10 else ''}")
    print("==========================================\n")


# ---------------------------------------------------------------------------
# Step 3: plot 10 seconds of raw EEG
# ---------------------------------------------------------------------------
def plot_raw(raw, filename):
    sfreq = raw.info["sfreq"]
    n_samples = int(min(PLOT_SECONDS, raw.times[-1]) * sfreq)
    picks = raw.ch_names[:MAX_CHANNELS_TO_PLOT]
    data = raw.get_data(picks=picks)[:, :n_samples] * 1e6  # volts -> microvolts
    t = np.arange(n_samples) / sfreq

    # Stack channels on top of each other so they don't overlap
    spacing = np.percentile(np.abs(data), 99) * 2.5
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, name in enumerate(picks):
        ax.plot(t, data[i] - i * spacing, linewidth=0.7)
    ax.set_yticks([-i * spacing for i in range(len(picks))])
    ax.set_yticklabels(picks)
    ax.set_xlabel("Time (seconds)")
    ax.set_title(f"Raw EEG, first {PLOT_SECONDS} seconds")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print(f"Saved raw EEG plot -> {filename}")


# ---------------------------------------------------------------------------
# Step 4: filter, then work out how strong each brain wave band is
# ---------------------------------------------------------------------------
def band_power(raw):
    # Bandpass filter: keep 1-40 Hz, drop slow drift and high-frequency noise
    filtered = raw.copy().filter(l_freq=1.0, h_freq=40.0, verbose="error")

    # Power spectrum: how much signal there is at each frequency.
    # Welch's method chops the signal into 2-second pieces and averages them.
    sfreq = filtered.info["sfreq"]
    spectrum = filtered.compute_psd(
        method="welch", fmin=1, fmax=40, n_fft=int(2 * sfreq), verbose="error"
    )
    psds, freqs = spectrum.get_data(return_freqs=True)  # psds: channels x freqs
    psds_uv = psds * 1e12                               # V^2/Hz -> uV^2/Hz

    # Average power inside each band, then average across channels
    powers = {}
    for name, (lo, hi) in BANDS.items():
        in_band = (freqs >= lo) & (freqs < hi)
        powers[name] = psds_uv[:, in_band].mean(axis=1).mean()

    total = sum(powers.values())
    print("Band power (averaged over all channels):")
    for name, p in powers.items():
        lo, hi = BANDS[name]
        print(f"  {name:<5} ({lo}-{hi} Hz): {p:8.2f} uV^2/Hz  ({100 * p / total:4.1f}% of the three)")
    print()
    return freqs, psds_uv.mean(axis=0), powers


def plot_bands(freqs, mean_psd, powers, filename):
    colors = {"theta": "#7B4FD6", "alpha": "#F25CC6", "beta": "#3B1670"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: the full spectrum with the three bands shaded
    ax1.semilogy(freqs, mean_psd, color="black", linewidth=1)
    for name, (lo, hi) in BANDS.items():
        ax1.axvspan(lo, hi, color=colors[name], alpha=0.2, label=f"{name} {lo}-{hi} Hz")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Power (uV^2/Hz, log scale)")
    ax1.set_title("Power spectrum, averaged over channels")
    ax1.legend()

    # Right: one bar per band
    names = list(powers)
    ax2.bar(names, [powers[n] for n in names], color=[colors[n] for n in names])
    ax2.set_ylabel("Average power (uV^2/Hz)")
    ax2.set_title("Theta vs alpha vs beta")

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print(f"Saved band power plot -> {filename}")


# ---------------------------------------------------------------------------
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    OUT_DIR.mkdir(exist_ok=True)

    raw, source = load_eeg(path)
    describe(raw, source)
    plot_raw(raw, OUT_DIR / "raw_eeg_10s.png")
    freqs, mean_psd, powers = band_power(raw)
    plot_bands(freqs, mean_psd, powers, OUT_DIR / "band_power.png")

    print("\nDone. Put both plots and the printed info in your Week 1 Google Doc.")
    plt.show()


if __name__ == "__main__":
    main()

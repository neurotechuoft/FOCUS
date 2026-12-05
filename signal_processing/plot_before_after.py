"""
Project FOCUS · Signal · before vs after cleaning plot

Shows one frontal channel (where blinks are biggest) raw vs cleaned, plus the
power spectrum of both, so you can see the drift, the 50 Hz line and the
blinks disappear.

    python signal_processing/plot_before_after.py path/to/file.edf [channel]

Output: outputs/before_after.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

import clean_eeg as ce

DEFAULT_CHANNEL = "Fp1"
SEGMENT_START_S = 60.0
SEGMENT_LENGTH_S = 20.0
OUT_PATH = Path("outputs") / "before_after.png"


def plot_before_after(raw, clean, channel):
    sfreq = raw.info["sfreq"]
    idx = raw.ch_names.index(channel)
    lo = int(SEGMENT_START_S * sfreq)
    hi = lo + int(SEGMENT_LENGTH_S * sfreq)
    t = raw.times[lo:hi]

    before = raw.get_data(picks=[idx])[0] * 1e6
    after = clean.get_data(picks=[idx])[0] * 1e6

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    # Raw EEG sits on a large constant offset (tens of mV), so centre the
    # segment on its own average to see the actual wiggles.
    axes[0].plot(t, before[lo:hi] - before[lo:hi].mean(), color="tab:red", linewidth=0.7)
    axes[0].set_title(f"Before cleaning ({channel}, raw, centred on its average)")
    axes[1].plot(t, after[lo:hi] - after[lo:hi].mean(), color="tab:blue", linewidth=0.7)
    axes[1].set_title(f"After cleaning ({channel}: 1-40 Hz bandpass, 50 Hz notch, ICA blink removal)")
    for ax in axes[:2]:
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude (uV)")
        ax.set_ylim(-300, 300)

    freqs, psd_before = welch(before, fs=sfreq, nperseg=4096)
    _, psd_after = welch(after, fs=sfreq, nperseg=4096)
    keep = freqs <= 100
    axes[2].semilogy(freqs[keep], psd_before[keep], color="tab:red", label="before")
    axes[2].semilogy(freqs[keep], psd_after[keep], color="tab:blue", label="after")
    axes[2].axvline(50, color="gray", linestyle="--", linewidth=0.8, label="50 Hz mains")
    axes[2].set_title("Power spectrum")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Power (uV^2/Hz)")
    axes[2].legend()

    fig.tight_layout()
    OUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python signal_processing/plot_before_after.py path/to/file.edf [channel]")
        sys.exit(1)
    channel = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_CHANNEL
    raw = ce.load_eeg(sys.argv[1])
    plot_before_after(raw, ce.clean_eeg(raw), channel)


if __name__ == "__main__":
    main()

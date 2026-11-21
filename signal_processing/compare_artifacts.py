"""
Project FOCUS · Signal Processing · compare the artifact methods

Runs recordings through every artifact method in clean_eeg.py and prints what
each one costs and what it buys, so we pick one with numbers, not by eye:

    python signal_processing/compare_artifacts.py path/to/file.fif [more files] --line-freq 50

For each file and method (none, threshold, ica, both) it prints:
    dropped      % of 2 s windows thrown out (more than about 20% is too many)
    front delta  1-4 Hz power at the Fp/AF channels left in the table, as % of
                 filtering only. Blinks are slow and sit at the front, so
                 lower = more of them removed.
    back alpha   8-12 Hz power at the O/P channels, as % of the SAME windows
                 with filtering only, so it shows only what the method itself
                 took out of the signal. That's brain signal Detection needs,
                 so it should stay near 100%.

It also answers the TODO 2 question (does the notch still change anything once
the 40 Hz low-pass is in?) and saves, from the first file:
    outputs/before_after.png     raw vs cleaned EEG + spectrum, for the slides
    outputs/ica_components.png   ICA maps, to check which ones were removed
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

import clean_eeg as ce

METHODS = ["none", "threshold", "ica", "both"]


def channel_groups(ch_names):
    upper = [ch.upper() for ch in ch_names]
    front = np.array([ch.startswith(("FP", "AF")) for ch in upper])
    back = np.array([ch.startswith(("O", "P")) for ch in upper])
    return front, back


def mean_psd(raw, reject):
    """Power spectrum averaged over the windows a method keeps.

    Returns freqs, psd (channels x freqs), fraction of windows dropped.
    """
    sfreq = raw.info["sfreq"]
    limits = ce.ptp_limits(raw) if reject else None
    n_total, kept = 0, []
    for _, window in ce.make_windows(raw):
        n_total += 1
        if reject and ce.is_bad_window(window, limits):
            continue
        freqs, psd = welch(window, fs=sfreq, nperseg=window.shape[1])
        kept.append(psd)
    return freqs, np.mean(kept, axis=0), 1 - len(kept) / n_total


def band(freqs, psd, channels, lo, hi):
    in_band = (freqs >= lo) & (freqs < hi)
    return psd[np.ix_(channels, in_band)].mean()


def notch_effect(raw, line_freq):
    """TODO 2 check: what the notch changes after the bandpass."""
    bandpassed = raw.copy().filter(*ce.BANDPASS_HZ, verbose="error")
    notched = bandpassed.copy().notch_filter(line_freq, verbose="error")
    everything = np.ones(len(raw.ch_names), bool)
    psds = [mean_psd(r, reject=False) for r in (raw, bandpassed, notched)]
    freqs = psds[0][0]
    at_line = [band(freqs, p, everything, line_freq - 1, line_freq + 1) for _, p, _ in psds]
    band_change = max(
        abs(band(freqs, psds[2][1], everything, lo, hi)
            / band(freqs, psds[1][1], everything, lo, hi) - 1)
        for lo, hi in ce.BANDS.values())
    print(f"\n  Notch at {line_freq:g} Hz (TODO 2):")
    print(f"    power at {line_freq:g} Hz: raw {at_line[0]:.3g}, after bandpass "
          f"{at_line[1]:.3g}, after bandpass + notch {at_line[2]:.3g} uV^2/Hz")
    print(f"    biggest change the notch makes to theta/alpha/beta: {100 * band_change:.2f}%")


def window_measures(raw, front, back):
    """Per window: front delta power, back alpha power, threshold says bad."""
    sfreq = raw.info["sfreq"]
    limits = ce.ptp_limits(raw)
    measures = []
    for _, window in ce.make_windows(raw):
        freqs, psd = welch(window, fs=sfreq, nperseg=window.shape[1])
        measures.append((band(freqs, psd, front, 1, 4), band(freqs, psd, back, 8, 12),
                         ce.is_bad_window(window, limits)))
    delta, alpha, bad = (np.array(m) for m in zip(*measures))
    return delta, alpha, bad


def compare(raw, line_freq, plot_path):
    filtered = ce.clean_eeg(raw, line_freq=line_freq, method="none")
    with_ica = ce.remove_artifacts_ica(filtered.copy(), plot_path=plot_path)

    front, back = channel_groups(raw.ch_names)
    f_delta, f_alpha, f_bad = window_measures(filtered, front, back)
    i_delta, i_alpha, i_bad = window_measures(with_ica, front, back)
    every = np.ones(len(f_bad), bool)
    # method: (delta, alpha, windows kept), same pairing as clean_eeg.main()
    methods = {"none": (f_delta, f_alpha, every),
               "threshold": (f_delta, f_alpha, ~f_bad),
               "ica": (i_delta, i_alpha, every),
               "both": (i_delta, i_alpha, ~i_bad)}

    limit = (f"{ce.PTP_LIMIT_UV} uV" if ce.PTP_LIMIT_UV is not None
             else f"{ce.PTP_FACTOR:g}x each channel's median peak-to-peak")
    print(f"\n  threshold limit: {limit}")
    print(f"  {'method':<10} {'dropped':>8} {'front delta':>12} {'back alpha':>11}")
    rows = {}
    for method, (delta, alpha, keep) in methods.items():
        rows[method] = (100 * (1 - keep.mean()),
                        100 * delta[keep].mean() / f_delta.mean(),
                        100 * alpha[keep].mean() / f_alpha[keep].mean())
        print(f"  {method:<10} {rows[method][0]:7.0f}% {rows[method][1]:11.0f}% "
              f"{rows[method][2]:10.0f}%")
    return rows, filtered, with_ica


def pick_segment(before, after, front, sfreq, seconds=10):
    """Start sample of a 10 s stretch with a typical (90th percentile) blink."""
    diff = ((before[front] - after[front]) ** 2).sum(axis=0)
    if not diff.any():  # ICA removed nothing: use frontal amplitude instead
        diff = (before[front] ** 2).sum(axis=0)
    n = int(seconds * sfreq)
    starts = np.arange(0, before.shape[1] - n, n)
    energy = np.array([diff[s:s + n].sum() for s in starts])
    return starts[np.argsort(energy)[int(0.9 * (len(energy) - 1))]], n


def plot_before_after(raw, filtered, clean, line_freq, path):
    sfreq = raw.info["sfreq"]
    front, back = channel_groups(raw.ch_names)
    show = (list(np.flatnonzero(front)) + list(np.flatnonzero(back)))[:8]
    before = raw.get_data() * 1e6
    after = clean.get_data() * 1e6
    # Find blinks where ICA changed the filtered signal the most.
    start, n = pick_segment(filtered.get_data() * 1e6, after, front, sfreq)
    t = start / sfreq + np.arange(n) / sfreq

    fig, axes = plt.subplots(3, 1, figsize=(12, 10),
                             gridspec_kw={"height_ratios": [3, 3, 2]})
    seg_before = before[show, start:start + n]
    seg_before = seg_before - seg_before.mean(axis=1, keepdims=True)
    seg_after = after[show, start:start + n]
    spacing = np.percentile(np.ptp(seg_before, axis=1), 75)
    for ax, seg, title in [
            (axes[0], seg_before, "Before: raw EEG"),
            (axes[1], seg_after, f"After: bandpass {ce.BANDPASS_HZ[0]:g}-"
                                 f"{ce.BANDPASS_HZ[1]:g} Hz, {line_freq:g} Hz notch, "
                                 "ICA eye components removed")]:
        for k, ch in enumerate(show):
            ax.plot(t, seg[k] - k * spacing, lw=0.7)
        ax.set_yticks([-k * spacing for k in range(len(show))])
        ax.set_yticklabels([raw.ch_names[ch] for ch in show])
        ax.set_title(title, loc="left")
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-(len(show) - 0.3) * spacing, 1.2 * spacing)
    axes[1].set_xlabel("time in recording (s)")
    axes[0].text(1.0, 1.02, f"same scale in both: rows {spacing:.0f} uV apart",
                 transform=axes[0].transAxes, ha="right", fontsize=9)

    for data, label in [(before, "raw"), (after, "cleaned")]:
        freqs, psd = welch(data, fs=sfreq, nperseg=int(4 * sfreq))
        keep = (freqs >= 0.5) & (freqs <= 60)
        axes[2].semilogy(freqs[keep], psd[:, keep].mean(axis=0), label=label)
    for f in (*ce.BANDPASS_HZ, line_freq):
        axes[2].axvline(f, color="grey", ls=":", lw=0.8)
    axes[2].set_ylim(bottom=1e-4)
    axes[2].set_xlabel("frequency (Hz)")
    axes[2].set_ylabel("power (uV^2/Hz)")
    axes[2].set_title("Spectrum, all channels averaged", loc="left")
    axes[2].legend()

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {path}")


def main():
    parser = argparse.ArgumentParser(description="Compare artifact methods.")
    parser.add_argument("files", nargs="+", help="EEG files to compare on")
    parser.add_argument("--line-freq", type=float,
                        help="power-line frequency in Hz (default: from the file, else 60)")
    args = parser.parse_args()

    all_rows = []
    for i, path in enumerate(args.files):
        raw = ce.load_eeg(path)
        line_freq = args.line_freq or raw.info["line_freq"] or ce.DEFAULT_LINE_HZ
        first = i == 0
        rows, filtered, with_ica = compare(
            raw, line_freq, plot_path=ce.OUT_DIR / "ica_components.png" if first else None)
        all_rows.append(rows)
        if first:
            notch_effect(raw, line_freq)
            plot_before_after(raw, filtered, with_ica, line_freq,
                              ce.OUT_DIR / "before_after.png")
        print()

    if len(all_rows) > 1:
        print(f"Average over {len(all_rows)} files")
        print(f"  {'method':<10} {'dropped':>8} {'front delta':>12} {'back alpha':>11}")
        for method in METHODS:
            mean = np.mean([rows[method] for rows in all_rows], axis=0)
            worst = max(rows[method][0] for rows in all_rows)
            print(f"  {method:<10} {mean[0]:7.0f}% {mean[1]:11.0f}% {mean[2]:10.0f}%"
                  f"   (most dropped in one file: {worst:.0f}%)")


if __name__ == "__main__":
    main()

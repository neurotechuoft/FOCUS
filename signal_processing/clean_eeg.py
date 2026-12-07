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
    # Drop the last 2 s: the final second has a huge artifact (~26,000 uV on sub-09 run-01)
    # from the recording being stopped. Left in, it takes over ICA (99.8% of the variance).
    # The extra second is margin, since filtering smears the spike backwards.
    raw.crop(tmax=raw.times[-1] - 2)
    print(f"  {len(raw.ch_names)} channels, {raw.info['sfreq']:.0f} Hz, "
          f"{raw.times[-1] / 60:.1f} minutes")
    return raw


# ---------------------------------------------------------------------------
# Step 2: clean (YOUR CODE)
# ---------------------------------------------------------------------------
def clean_eeg(raw, use_ica=True):
    """Return a cleaned copy of the recording (filters always, ICA only if use_ica)."""
    raw = raw.copy()

    # TODO 1: bandpass filter. Keep roughly 1 to 40 Hz.
    # Hint: raw.filter(l_freq=..., h_freq=..., verbose="error")
    # Why: removes slow drift (sweat, movement) and high-frequency muscle noise.
    raw = raw.filter(l_freq=1, h_freq=40, verbose="error")

    # TODO 2: notch filter at 60 Hz (power lines in Canada are 60 Hz).
    # but slect notch based on which country did the recording
    # Hint: raw.notch_filter(freqs=..., verbose="error")
    # Check: if your bandpass already stops at 40 Hz, does the notch still
    # change anything? Write down what you find.
    raw = raw.notch_filter(freqs=50, verbose="error") #australia power lines is 50 Hz

    if use_ica:
        raw = remove_artifacts_ica(raw)
    return raw


def remove_artifacts_ica(raw, eyetracking_path=None):
    """Artifact method B: ICA to remove blinks (and maybe jaw clenches).

    If eyetracking_path is given, the components are also checked against the
    eye tracker (see check_eye_components) before they are removed.
    """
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
    eog_idx, scores = ica.find_bads_eog(raw, ch_name=["Fp1", "Fp2"], verbose="error")
    print("ICA suggests eye components:", eog_idx)
    fig = ica.plot_sources(raw, picks=[0, 7], start=20, stop=50, show=False)
    fig.savefig(OUT_DIR / "ica_sources.png", dpi=150)
    # look for the one that's strong at the front
    figs = ica.plot_components(show=False)
    figs = figs if isinstance(figs, list) else [figs]
    OUT_DIR.mkdir(exist_ok=True)
    for i, fig in enumerate(figs):
        fig.savefig(OUT_DIR / f"ica_components_{i}.png", dpi=150)
    # sub-09 run-01 (after cropping): 0 = blink, 7 = sideways eye movement.
    # These numbers change for every recording, so recheck them each time.
    ica.exclude = [0, 7]
    if eyetracking_path is not None:
        check_eye_components(raw, ica, eyetracking_path)
    raw = ica.apply(raw.copy())  # copy, so the filtered-only recording stays untouched
    return raw


# ---------------------------------------------------------------------------
# Check the eye components against the eye tracker
# ---------------------------------------------------------------------------
def eyetracking_path_for(edf_path):
    """The Dots eye-tracking file that sits next to an EEG file, or None."""
    path = Path(str(edf_path).replace("_eeg.edf", "_recording-eyetracking_physio.tsv.gz"))
    return path if path.exists() else None


def load_gaze(path, raw):
    """Left-eye gaze on the EEG's time axis.

    The file has no header: x position, y position, pupil size (pixels, pixels,
    a.u.), sampled at 1000 Hz and starting at the same moment as the EEG
    (task-MOM_recording-eyetracking_physio.json). When the tracker loses the
    pupil, mostly during blinks, the row is n/a.
    Returns (x position with gaps filled in, True where the pupil was lost).
    """
    gaze = pd.read_csv(path, sep="\t", header=None, names=["x", "y", "pupil"], na_values="n/a")
    gaze_times = np.arange(len(gaze)) / 1000.0
    lost = gaze["x"].isna().to_numpy()
    x = gaze["x"].interpolate(limit_direction="both").to_numpy()
    # Put both on the EEG's time axis (the EEG was trimmed, so it is a bit shorter)
    x = np.interp(raw.times, gaze_times, x)
    lost = np.interp(raw.times, gaze_times, lost.astype(float)) > 0.5
    return x, lost


def check_eye_components(raw, ica, eyetracking_path, start=20, duration=30):
    """Score every ICA component against the eye tracker, print it, save a plot.

    blink r : how closely the component follows the moments the tracker lost
              the pupil (blinks). A blink component should score highest.
    gaze r  : how closely it follows horizontal eye position, leaving out the
              blinks. A sideways-eye-movement component should score highest.
    Both signals get the same 1-40 Hz filter as the EEG, so they're compared
    like for like.
    """
    import matplotlib.pyplot as plt

    sfreq = raw.info["sfreq"]
    x, lost = load_gaze(eyetracking_path, raw)
    x_f = mne.filter.filter_data(x, sfreq, 1, 40, verbose="error")
    blink_f = mne.filter.filter_data(lost.astype(float), sfreq, 1, 40, verbose="error")

    # Leave out the gaze samples near a blink: the filled-in gaps there aren't real eye movement
    near_blink = np.convolve(lost, np.ones(int(0.2 * sfreq)), mode="same") > 0
    sources = ica.get_sources(raw).get_data()

    print(f"\nEye-tracker check ({eyetracking_path.name}), "
          f"pupil lost {100 * lost.mean():.1f}% of the time")
    print("  component   blink r   gaze r")
    scores = []
    for i, s in enumerate(sources):
        blink_r = np.corrcoef(s, blink_f)[0, 1]
        gaze_r = np.corrcoef(s[~near_blink], x_f[~near_blink])[0, 1]
        scores.append((blink_r, gaze_r))
        mark = "  <- excluded" if i in ica.exclude else ""
        print(f"  ICA{i:03d}    {blink_r:+.2f}     {gaze_r:+.2f}{mark}")
    blink_best = int(np.argmax([abs(b) for b, _ in scores]))
    gaze_best = int(np.argmax([abs(g) for _, g in scores]))
    print(f"  Best match for blinks: ICA{blink_best:03d}. "
          f"Best match for sideways gaze: ICA{gaze_best:03d}.")

    # Plot: the blink component over the blinks, the gaze component over eye position
    a, b = int(start * sfreq), int((start + duration) * sfreq)
    t = raw.times[a:b]
    z = lambda v: (v - v.mean()) / v.std()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, comp, label in ((axes[0], blink_best, "blinks"), (axes[1], gaze_best, "gaze")):
        r = scores[comp][0] if label == "blinks" else scores[comp][1]
        sign = np.sign(r) or 1  # ICA's sign is arbitrary, so flip it to line up
        ax.plot(t, sign * z(sources[comp, a:b]), color="tab:blue", lw=0.8,
                label=f"ICA{comp:03d} (r = {abs(r):.2f})")
        if label == "blinks":
            ymin, ymax = ax.get_ylim()
            ax.fill_between(t, ymin, ymax, where=lost[a:b], color="tab:red", alpha=0.2,
                            lw=0, label="eye tracker lost the pupil")
            ax.set_title("Blink component vs moments the eye tracker lost the pupil")
        else:
            ax.plot(t, z(x[a:b]), color="tab:orange", lw=1, label="horizontal eye position")
            ax.set_title("Sideways-eye component vs horizontal eye position")
        ax.set_ylabel("z-score")
        ax.legend(loc="upper right")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "ica_vs_eyetracking.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved plot -> {out}")
    return scores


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
    return bool((ptp > 200).any())


# ---------------------------------------------------------------------------
# Step 4: band power per window (done for you)
# ---------------------------------------------------------------------------
def band_power_table(raw, use_threshold=True):
    """Return (table, list of start times of the windows thrown out)."""
    sfreq = raw.info["sfreq"]
    rows, n_total, n_bad = [], 0, 0
    rejected = []
    for start, window in make_windows(raw):
        n_total += 1
        if use_threshold and is_bad_window(window):
            n_bad += 1
            rejected.append(start)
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
    return pd.DataFrame(rows, columns=TABLE_COLUMNS), rejected


def merge_spans(starts, length=WINDOW_SECONDS):
    """Turn overlapping rejected windows into a few (start, end) stretches."""
    spans = []
    for s in sorted(starts):
        if spans and s <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], s + length)
        else:
            spans.append([s, s + length])
    return spans


def plot_before_after(raw, clean, rejected, method, channel="Fp1", start=30, duration=10):
    """Save one figure: a stretch of one channel and the average spectrum, before vs after.

    Red shading = windows the threshold threw out. The "after" spectrum uses only
    the windows that were kept.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    sfreq = raw.info["sfreq"]
    a, b = int(start * sfreq), int((start + duration) * sfreq)
    t = raw.times[a:b]
    before = raw.get_data(picks=channel)[0, a:b] * 1e6   # volts -> microvolts
    after = clean.get_data(picks=channel)[0, a:b] * 1e6
    before = before - before.mean()   # raw has slow drift; centre it so both fit on one axis

    spans = merge_spans(rejected)

    fig, (ax_time, ax_psd) = plt.subplots(2, 1, figsize=(12, 8))

    for s, e in spans:
        if e > start and s < start + duration:
            ax_time.axvspan(max(s, start), min(e, start + duration),
                            color="tab:red", alpha=0.15, lw=0)
    ax_time.plot(t, before, color="0.6", lw=0.8, label="before")
    ax_time.plot(t, after, color="tab:blue", lw=0.8, label="after")
    handles, labels = ax_time.get_legend_handles_labels()
    if spans:
        handles.append(Patch(color="tab:red", alpha=0.15))
        labels.append("thrown out")
    ax_time.set(title=f"[{method}] {channel}, {start}-{start + duration} s",
                xlabel="time (s)", ylabel="µV")
    ax_time.legend(handles, labels, loc="upper right")

    # Mark thrown-out stretches so the "after" spectrum skips them
    kept = clean.copy()
    if spans:
        kept.set_annotations(mne.Annotations(
            onset=[s for s, _ in spans],
            duration=[e - s for s, e in spans],
            description=["BAD_window"] * len(spans)))

    psd_before = raw.compute_psd(fmax=70, verbose="error")
    psd_after = kept.compute_psd(fmax=70, reject_by_annotation=True, verbose="error")
    ax_psd.semilogy(psd_before.freqs, psd_before.get_data().mean(axis=0) * 1e12,
                    color="0.6", label="before")
    ax_psd.semilogy(psd_after.freqs, psd_after.get_data().mean(axis=0) * 1e12,
                    color="tab:blue", label="after")
    for f in (1, 40, 50):
        ax_psd.axvline(f, color="0.85", ls="--", lw=0.8)
    ax_psd.set(title=f"[{method}] Power spectrum, average of all channels",
               xlabel="frequency (Hz)", ylabel="power (µV²/Hz, log scale)")
    ax_psd.legend(loc="upper right")

    fig.tight_layout()
    out = OUT_DIR / f"before_after_{method}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved plot -> {out}")

# ---------------------------------------------------------------------------
# Which artifact method(s) to run:
#   ica       = ICA only, keep every window
#   threshold = no ICA, throw out windows over the limit
#   both      = ICA, then throw out windows still over the limit
#   all       = run all three, one after the other
METHODS = ["ica", "threshold", "both"]


def main():
    if len(sys.argv) < 2:
        print("Usage: python signal_processing/clean_eeg.py path/to/file.edf [ica|threshold|both|all]")
        sys.exit(1)

    choice = sys.argv[2] if len(sys.argv) > 2 else "all"
    if choice not in METHODS + ["all"]:
        print(f"Unknown method '{choice}'. Use one of: ica, threshold, both, all")
        sys.exit(1)
    methods = METHODS if choice == "all" else [choice]

    OUT_DIR.mkdir(exist_ok=True)
    raw = load_eeg(sys.argv[1])

    print("Filtering")
    filtered = clean_eeg(raw, use_ica=False)
    with_ica = None
    if any(m in ("ica", "both") for m in methods):
        print("Running ICA")
        with_ica = remove_artifacts_ica(filtered, eyetracking_path_for(sys.argv[1]))

    for method in methods:
        print(f"\n=== {method} ===")
        clean = with_ica if method in ("ica", "both") else filtered
        use_threshold = method in ("threshold", "both")
        table, rejected = band_power_table(clean, use_threshold=use_threshold)
        plot_before_after(raw, clean, rejected, method)

        out = OUT_DIR / f"band_power_table_{method}.csv"
        table.to_csv(out, index=False)
        print(f"  Saved {len(table)} rows -> {out}")

    # Detection reads band_power_table.csv: give it the last method that ran
    table.to_csv(OUT_DIR / "band_power_table.csv", index=False)
    print(f"\nAlso saved the '{methods[-1]}' table as {OUT_DIR / 'band_power_table.csv'} for Detection")


if __name__ == "__main__":
    main()

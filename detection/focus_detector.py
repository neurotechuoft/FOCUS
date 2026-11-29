"""
Project FOCUS · Detection & ML

Reads Signal's band power table, turns it into one row of features per
window, then compares a rules-based focus score against two ML models
(logistic regression and LDA). Everything is scored against chance.

    python detection/focus_detector.py outputs/band_power_table.csv labels.csv

No labels yet? Leave labels.csv off and it runs with random labels so you
can check the pipeline works. Every score should then sit right around
chance and no p-value should be small. If not, something is leaking.

Labels file format (one row per window, same window_start values as the table):

    window_start, label        label: 1 = focused, 0 = distracted

Options (all optional, the defaults are the team's design):
    --rule-feature engagement   what the rules score looks at: engagement
                                (beta / (alpha + theta), higher = focused),
                                theta_beta or alpha_beta (higher = less focused)
    --threshold 0               rules threshold, in baseline spreads, fixed in advance
    --baseline-seconds 60       personal baseline: the first 60 s of clean windows
                                (120 at the 0.5 s step), even if some were dropped
    --debounce 3                K: say "distracted" only after K distracted updates
                                in a row, like the wristband will (1 = off)
    --channels mean             ML features: mean (average every channel), regions
                                (frontal / central / temporal / parietal / occipital)
                                or each (every channel separately, small headsets only)
    --smooth 1                  ML features: average each one over the last N windows
    --folds 5                   contiguous cross-validation blocks
    --permutations 200          time-shifted label copies for the chance test (0 = skip)
    --seed 0                    random seed (random labels and the label shifts)
    --out-dir outputs           where the results files go

What it prints and saves:
    a results table to paste in the doc or slides:
        model | balanced acc | caught focused | caught distracted | chance | p | n windows
    which features did the work (the models' biggest weights, in plain English)
    outputs/detector_results.csv   the same results table
    outputs/predictions.csv        one row per scored window: its label and every
                                   model's call (out-of-fold for LR and LDA, with
                                   P(focused)), to line the output up with the labels
    outputs/rules_threshold.png    rules accuracy vs threshold (a diagnostic only)

Work areas (search for "TODO"):
    Labels : TODO 1, labels.csv from the dataset's task events (detection/make_labels.py)
    Rules  : TODO 2 (done), personal baseline score, debounce, threshold sweep
    ML     : TODO 3 (done), region features, smoothing, purged blocked CV, chance test

Getting the band power table:
    python signal_processing/clean_eeg.py your_file.edf
Or do the whole first run (download, clean, label, detect) in one go:
    python pipeline/first_run.py --help
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TABLE_COLUMNS = ["window_start", "channel", "theta", "alpha", "beta"]
FEATURE_COLUMNS = ["log_theta", "log_alpha", "log_beta",
                   "theta_beta", "alpha_beta", "engagement"]

# These two must match signal_processing/clean_eeg.py.
WINDOW_SECONDS = 2.0   # each window is 2 s long
STEP_SECONDS = 0.5     # a new window starts every 0.5 s

BASELINE_SECONDS = 60  # first minute of clean windows = personal baseline for the rules
MIN_BASELINE_WINDOWS = 5  # a baseline smaller than this uses the whole recording instead
DEBOUNCE_K = 3         # wristband design: buzz after 3 distracted updates in a row
N_FOLDS = 5
N_PERMUTATIONS = 200
OUT_DIR = Path("outputs")

# Rules score features, and which way is "focused":
#   +1 = higher value means more focused, -1 = higher value means less focused
RULE_FEATURES = {
    "engagement": +1,   # beta / (alpha + theta), Pope et al. 1995 engagement index
    "theta_beta": -1,   # theta/beta ratio goes up when attention drifts
    "alpha_beta": -1,   # more alpha (idling) relative to beta = less engaged
}

# Head regions by the letters at the start of a 10-20 channel name
# (F3 -> "F", FC5 -> "FC", POz -> "PO"). Change these if Neuroscience prefers
# a different grouping. Channels that match nothing (A1, M2, EEG00) go to "other".
REGION_OF_PREFIX = {
    "FP": "frontal", "AF": "frontal", "F": "frontal",
    "FC": "central", "C": "central", "CP": "central",
    "FT": "temporal", "T": "temporal", "TP": "temporal",
    "P": "parietal", "PO": "parietal",
    "O": "occipital", "I": "occipital",
}
REGION_ORDER = ["frontal", "central", "temporal", "parietal", "occipital", "other"]


# ---------------------------------------------------------------------------
# Step 1: load Signal's table and make one row per window
# ---------------------------------------------------------------------------
def load_table(path):
    table = pd.read_csv(path)
    missing = [c for c in TABLE_COLUMNS if c not in table.columns]
    if missing:
        sys.exit(f"Band power table is missing columns {missing}. Ask Signal.")
    if table.empty:
        sys.exit(f"Band power table {path} has no rows (were all windows thrown out?).")
    return table


def to_features(table, channels="mean", smooth=1):
    """One row of features per window (index = window_start).

    channels="mean"     average band power over all channels first. Gives
                        exactly FEATURE_COLUMNS (the default, used by realtime/).
    channels="regions"  average within each head region instead, so frontal
                        and parietal stay separate. Columns look like
                        "frontal_log_theta". Keeps 64-channel caps manageable:
                        at most 6 regions x 6 features.
    channels="each"     every channel separately ("O1_log_alpha"). Fine for a
                        14-channel headset; with 64 channels it's 384 features
                        and the models will overfit, so use regions there.
    smooth=N            average each feature over the last N windows (this one
                        and the N-1 before it). Only looks back, like a live
                        system would.
    """
    bands = ["theta", "alpha", "beta"]
    if channels == "mean":
        feats = band_features(table.groupby("window_start")[bands].mean())
    elif channels in ("regions", "each"):
        if channels == "regions":
            group = table["channel"].map(channel_region)
            names = [r for r in REGION_ORDER if r in set(group)]
        else:
            group = table["channel"].astype(str)
            names = list(pd.unique(group))
            if len(names) > 16:
                print(f"  Note: {len(names)} channels x 6 features is a lot for "
                      "the models. Try --channels regions.")
        per_group = (table.assign(group=group.to_numpy())
                     .groupby(["window_start", "group"])[bands].mean())
        parts = [band_features(per_group.xs(name, level="group")).add_prefix(f"{name}_")
                 for name in names]
        feats = pd.concat(parts, axis=1).dropna()
    else:
        raise ValueError(f"channels must be 'mean', 'regions' or 'each', not {channels!r}")

    if smooth and smooth > 1:
        feats = smooth_features(feats, smooth)
    return feats


def band_features(power):
    """Six features from a table of theta, alpha, beta power (one row per window)."""
    # A flat (disconnected) channel has zero power, and log(0) breaks the models.
    power = power.clip(lower=1e-12)
    feats = np.log10(power).add_prefix("log_")        # log makes power less skewed
    feats["theta_beta"] = power["theta"] / power["beta"]
    feats["alpha_beta"] = power["alpha"] / power["beta"]
    feats["engagement"] = power["beta"] / (power["alpha"] + power["theta"])
    return feats[FEATURE_COLUMNS]


def channel_region(name):
    """Head region of a channel from its 10-20 name: "FC5" -> "central"."""
    label = str(name).upper().replace("EEG", "").strip(" -_")  # "EEG Fp1-REF" -> "FP1-REF"
    label = label.split("-")[0]
    letters = re.match(r"[A-Z]*", label).group()
    if len(letters) > 1 and letters.endswith("Z"):              # midline: Fz, Cz, POz, Fpz
        letters = letters[:-1]
    if len(letters) > 4:                                        # a word, not a 10-20 name
        return "other"
    # Longest known prefix wins, so high-density names like AFF1h or FFC1h
    # still land somewhere sensible (AF -> frontal, F -> frontal)
    for length in range(len(letters), 0, -1):
        if letters[:length] in REGION_OF_PREFIX:
            return REGION_OF_PREFIX[letters[:length]]
    return "other"


def smooth_features(feats, n, step=None):
    """Average each feature over the last n windows, without crossing time gaps.

    Uses a time window rather than "the last n rows": when the artifact step
    has dropped windows, the rows before a gap are seconds older, and mixing
    them in would smear unrelated moments together.
    """
    step = step or window_step(feats.index)
    feats = feats.sort_index()
    as_time = feats.set_axis(pd.to_timedelta(feats.index.to_numpy(float), unit="s"))
    # (n - 0.5) steps back so exactly n on-grid windows fit, whatever the rounding
    smoothed = as_time.rolling(pd.Timedelta(seconds=(n - 0.5) * step), min_periods=1).mean()
    return smoothed.set_axis(feats.index)


def window_step(times):
    """Seconds between window starts (usually 0.5), read from the data."""
    diffs = np.diff(np.sort(np.asarray(times, dtype=float)))
    diffs = diffs[diffs > 0]
    return float(np.median(diffs)) if len(diffs) else STEP_SECONDS


# ---------------------------------------------------------------------------
# Step 2: labels
# ---------------------------------------------------------------------------
def load_labels(path, feats):
    labels = pd.read_csv(path)
    missing = [c for c in ("window_start", "label") if c not in labels.columns]
    if missing:
        sys.exit(f"Labels file {path} is missing columns {missing}. "
                 "It needs window_start,label (1 = focused, 0 = distracted).")
    labels = labels.dropna(subset=["label"])  # blank label = not labelled, skip it
    if not labels["label"].isin([0, 1]).all():
        sys.exit(f"Labels in {path} must be 0 (distracted) or 1 (focused).")
    # clean_eeg.py rounds window_start to 3 decimals, so match on the same rounding
    labels = (labels.assign(window_start=labels["window_start"].round(3))
              .drop_duplicates("window_start").set_index("window_start")["label"])
    matched = labels.reindex(np.round(feats.index.to_numpy(dtype=float), 3)).to_numpy()
    keep = ~pd.isna(matched)
    print(f"Matched {keep.sum()} of {len(feats)} windows to a label")
    if keep.sum() == 0:
        sys.exit("No window_start in the labels file matches the band power table. "
                 "Were they made from the same recording?")
    X = feats[keep]
    return X, pd.Series(matched[keep].astype(int), index=X.index, name="label")


def make_labels_from_events():
    # TODO 1 (labels pair): labels.csv for our shared dataset lives in
    # detection/make_labels.py (one function per dataset, registered in its
    # LABEL_MAKERS dict, which pipeline/first_run.py calls).
    # Steps:
    #   1. Find the task events (raw.annotations in MNE, or the events.tsv
    #      file that comes with OpenNeuro datasets).
    #   2. Decide what counts as distracted: an error, a slow reaction time
    #      (for example slower than the person's own 75th percentile), or
    #      a "mind wandering" probe answer if the dataset has one.
    #   3. Give each 2 s window the label of the trial it overlaps most.
    #   4. Save window_start,label to labels.csv.
    # Write down your rule in the doc. Everyone needs to know it.
    raise NotImplementedError("See detection/make_labels.py")


# ---------------------------------------------------------------------------
# Step 3: rules-based focus score (TODO 2, done)
# ---------------------------------------------------------------------------
def rules_score(feats, feature="engagement", baseline_seconds=BASELINE_SECONDS):
    """Personal focus score per window: how far above this person's own
    baseline the window is, in baseline spreads. Higher = more focused.

    The baseline is the first `baseline_seconds` of clean windows in the
    recording (see baseline_windows()), so the score is personal, not one
    number for everyone (per-person models worked better in the papers we read).
    """
    centre, spread = rule_baseline(feats, feature, baseline_seconds)
    return rules_score_from_baseline(feats, feature, centre, spread)


def _log_rule_feature(feats, feature):
    if feature not in RULE_FEATURES:
        raise ValueError(f"rule feature must be one of {list(RULE_FEATURES)}, not {feature!r}")
    if feature not in feats.columns:
        raise KeyError(f"The features have no {feature!r} column. The rules score "
                       "needs the channel-averaged features: to_features(table).")
    # Ratios are skewed (a few huge values), the log evens them out
    return np.log10(feats[feature].clip(lower=1e-12))


def baseline_windows(times, baseline_seconds=BASELINE_SECONDS, step=None):
    """Which windows are the personal baseline: True/False for each window start.

    The baseline is the first `baseline_seconds` worth of clean windows, in
    time order: 120 windows at the 0.5 s step, wherever they fall. When the
    artifact step threw out part of the first minute (an amplifier still
    settling, a burst of movement), the baseline carries on past it until it
    has a full minute of clean data, instead of making do with whatever
    scraps of the first 60 s are left. With nothing dropped, it is exactly
    the first 60 s.

    A recording with fewer clean windows than that uses all of them, and so
    does baseline_seconds=np.inf (realtime/ calibration: every clean window).
    """
    times = np.asarray(times, dtype=float)
    keep = np.zeros(len(times), dtype=bool)
    wanted = _baseline_count(times, baseline_seconds, step)
    keep[np.argsort(times, kind="stable")[:wanted]] = True
    return keep


def _baseline_count(times, baseline_seconds, step=None):
    """How many clean windows make `baseline_seconds` of baseline (len(times) if np.inf)."""
    if not np.isfinite(baseline_seconds):
        return len(times)
    step = step or window_step(times)
    # ceil, so that with nothing dropped this is exactly the windows starting
    # in the first baseline_seconds; the 1e-9 keeps 60 / 0.5 at 120, not 121
    return max(int(np.ceil(baseline_seconds / step - 1e-9)), 0)


def describe_baseline(times, baseline_seconds=BASELINE_SECONDS):
    """Which windows the baseline is, in words, for the printed reports.

    "the first 60 s of clean windows (120 windows, 2.5 to 133.5 s; ...)"
    """
    times = np.asarray(times, dtype=float)
    if len(times) == 0:
        return "no windows"
    used = np.sort(times[baseline_windows(times, baseline_seconds)])
    if len(used) < MIN_BASELINE_WINDOWS:
        return (f"the whole recording ({len(times)} windows, since a {baseline_seconds:g} s "
                f"baseline would have fewer than {MIN_BASELINE_WINDOWS})")
    span = f"{len(used)} windows, {used[0]:g} to {used[-1]:g} s"
    if not np.isfinite(baseline_seconds):
        return f"every clean window ({span})"
    if len(times) < _baseline_count(times, baseline_seconds):
        return (f"the whole recording ({span}), which has less than "
                f"{baseline_seconds:g} s of clean windows")
    if used[-1] >= times.min() + baseline_seconds - 1e-9:
        # Some windows in the first baseline_seconds were dropped, so it went on past them
        span += (f"; windows were dropped early on, so it runs past the first "
                 f"{baseline_seconds:g} s")
    return f"the first {baseline_seconds:g} s of clean windows ({span})"


def rule_baseline(feats, feature="engagement", baseline_seconds=BASELINE_SECONDS):
    """The (centre, spread) of the rules score's baseline: the first
    `baseline_seconds` worth of clean windows in feats (see baseline_windows()).
    realtime/ calls this once, at calibration, with baseline_seconds=np.inf."""
    score = _log_rule_feature(feats, feature)
    times = feats.index.to_numpy(dtype=float)
    baseline = score[baseline_windows(times, baseline_seconds)]
    if len(baseline) < MIN_BASELINE_WINDOWS:
        print(f"  Note: fewer than {MIN_BASELINE_WINDOWS} windows in a {baseline_seconds:g} s "
              "baseline, using the whole recording as the baseline.")
        baseline = score
    elif len(score) < _baseline_count(times, baseline_seconds):
        print(f"  Note: only {len(score)} clean windows in the whole recording, fewer than "
              f"a {baseline_seconds:g} s baseline needs, so all of them are the baseline.")
    # Median and MAD instead of mean and std: one bad window in the baseline
    # can't drag them around. 1.4826 x MAD equals the std for normal data.
    centre = baseline.median()
    spread = 1.4826 * (baseline - centre).abs().median()
    if not spread > 0:
        spread = baseline.std() if baseline.std() > 0 else 1.0
    return centre, spread


def rules_score_from_baseline(feats, feature, centre, spread):
    """The rules score of each window against a baseline found earlier by
    rule_baseline(). realtime/ calls this for every new window, so the live
    score is computed exactly like the offline one."""
    score = _log_rule_feature(feats, feature)
    return RULE_FEATURES[feature] * (score - centre) / spread


def rules_predict(feats, feature="engagement", threshold=0.0,
                  baseline_seconds=BASELINE_SECONDS):
    """Return 1 (focused) or 0 (distracted) for each window.

    Focused = the window is above `threshold` baseline spreads on the focus
    score. The threshold is fixed in advance (0 = "better than your own
    typical baseline"). Don't tune it on the data you score; see
    threshold_sweep().
    """
    z = rules_score(feats, feature, baseline_seconds)
    return (z > threshold).astype(int)


def debounce(pred, k=DEBOUNCE_K, step=None):
    """Turn per-window calls into wristband calls.

    A window counts as distracted (0) only when it ends a streak of k
    distracted windows in a row. This is the wristband rule: buzz only when
    drift lasts K updates (K = 3 at 0.5 s = 1.5 s), so one noisy window can't
    buzz. It only looks back, so it's what a live system could do, at the
    cost of noticing drift (k - 1) updates late.

    pred is a 0/1 Series indexed by window_start. Windows dropped by the
    artifact step leave gaps in time; a streak never bridges a gap of more
    than one step, because we don't know what happened in between.
    """
    if not isinstance(pred, pd.Series):
        pred = pd.Series(np.asarray(pred))
    if k <= 1:
        return pred.astype(int)
    step = step or window_step(pred.index)
    order = np.argsort(pred.index.to_numpy(dtype=float), kind="stable")
    times = pred.index.to_numpy(dtype=float)[order]
    calls = pred.to_numpy()[order]

    out = np.ones(len(calls), dtype=int)
    streak, previous = 0, None
    for i, (t, call) in enumerate(zip(times, calls)):
        if previous is not None and t - previous > 1.5 * step:  # windows missing here
            streak = 0
        streak = streak + 1 if call == 0 else 0
        if streak >= k:
            out[i] = 0
        previous = t

    result = np.empty_like(out)
    result[order] = out
    return pd.Series(result, index=pred.index)


def threshold_sweep(feats, y, feature="engagement", baseline_seconds=BASELINE_SECONDS,
                    k=DEBOUNCE_K, thresholds=None):
    """Balanced accuracy of the rules at many thresholds. DIAGNOSTIC ONLY.

    Picking the best threshold here and reporting its accuracy would be
    cheating: you'd be choosing the rule using the answers you then grade it
    on. It shows how sensitive the rule is to the threshold, nothing more.
    """
    if thresholds is None:
        thresholds = np.round(np.linspace(-2, 2, 81), 2)
    z = rules_score(feats, feature, baseline_seconds)
    rows = []
    for thr in thresholds:
        pred = (z > thr).astype(int)
        raw = score_predictions(y, pred.reindex(y.index))[0]
        deb = score_predictions(y, debounce(pred, k).reindex(y.index))[0]
        rows.append((thr, raw, deb))
    return pd.DataFrame(rows, columns=["threshold", "rules", "rules_debounced"])


def plot_threshold_sweep(sweep, fixed_threshold, k, path):
    # Figure() rather than pyplot, so importing this file never changes the
    # plotting backend of a program that uses it (like the realtime app).
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 4), facecolor="#fcfcfb")
    ax = fig.subplots()
    ax.set_facecolor("#fcfcfb")
    ax.plot(sweep["threshold"], 100 * sweep["rules"], color="#2a78d6", lw=2, label="Rules")
    ax.plot(sweep["threshold"], 100 * sweep["rules_debounced"], color="#eb6834", lw=2,
            label=f"Rules + debounce (k={k})")
    ax.axhline(50, color="#52514e", lw=1, ls=":")
    ax.text(sweep["threshold"].iloc[0], 50.5, "chance", color="#52514e", fontsize=8)
    ax.axvline(fixed_threshold, color="#52514e", lw=1, ls="--")
    ax.text(fixed_threshold, ax.get_ylim()[1], " fixed threshold (reported)",
            color="#52514e", fontsize=8, va="top")
    ax.set_xlabel("threshold (baseline spreads above the person's baseline)")
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_title("Rules vs threshold: diagnostic only, don't pick the threshold from this",
                 fontsize=10, color="#0b0b0b")
    ax.grid(color="#e6e5e1", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


# ---------------------------------------------------------------------------
# Step 4: ML models and cross-validation (TODO 3, done)
# ---------------------------------------------------------------------------
def make_models():
    """The two ML models, each behind a StandardScaler.

    We score balanced accuracy, so both models are told to care about both
    classes equally (class_weight / equal priors). Otherwise, with 75% focused
    windows, "always say focused" already scores 75% plain accuracy and the
    model learns to do exactly that.

    LDA uses shrinkage (the usual choice for EEG): our features overlap a lot
    (theta/beta is built from theta and beta), and plain LDA then gives huge,
    unstable weights.
    """
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "LDA": make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                                         priors=[0.5, 0.5])),
    }


def blocked_splits(times, n_splits=N_FOLDS, purge_seconds=WINDOW_SECONDS):
    """Cross-validation folds: contiguous blocks of time, never shuffled, purged.

    Windows overlap (2 s long, a new one every 0.5 s), so neighbours are near
    copies of each other. Shuffling would put copies of the test windows in
    training and make accuracy look better than it is. So each test fold is
    one stretch of time, and training also leaves out every window within
    purge_seconds of that stretch's edges, because those share samples with it.

    Returns a list of (train positions, test positions).
    """
    times = np.asarray(times, dtype=float)
    order = np.argsort(times, kind="stable")
    splits = []
    for block in np.array_split(order, n_splits):
        if len(block) == 0:
            continue
        start, end = times[block].min(), times[block].max()
        near = (times >= start - purge_seconds) & (times <= end + purge_seconds)
        splits.append((np.flatnonzero(~near), block))
    return splits


def cv_predict(model, X, y, splits, return_proba=False):
    """Out-of-fold predictions: each window is predicted by a model that never
    saw it or the windows overlapping it. Returns (predictions, number of
    folds whose training part had only one class).

    return_proba=True adds a third item: each window's out-of-fold P(focused),
    from the same fitted models as the predictions. It is NaN in a fold that
    had only one class to train on (no model was fitted there, only a guess).
    The chance test calls this hundreds of times, so it skips the
    probabilities unless asked.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    pred = np.ones(len(y), dtype=int)
    proba = np.full(len(y), np.nan)
    one_class = 0
    for train, test in splits:
        classes = np.unique(y[train])
        if len(classes) < 2:
            # This training stretch only has one kind of window, so there's
            # nothing to learn from. Guess the one class it saw (a guess that
            # can't beat chance). Fix it with fewer --folds or longer data.
            pred[test] = classes[0] if len(classes) else 1
            one_class += 1
            continue
        fitted = clone(model).fit(X[train], y[train])
        pred[test] = fitted.predict(X[test])
        if return_proba:
            focused_column = list(fitted.classes_).index(1)
            proba[test] = fitted.predict_proba(X[test])[:, focused_column]
    if return_proba:
        return pred, one_class, proba
    return pred, one_class


# ---------------------------------------------------------------------------
# Step 5: score everything against chance
# ---------------------------------------------------------------------------
def score_predictions(y_true, y_pred):
    """(balanced accuracy, caught focused, caught distracted).

    caught focused    = share of truly focused windows called focused (recall of 1)
    caught distracted = share of truly distracted windows called distracted
    balanced accuracy = the average of the two, so "always say focused" gets 50%
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    is_f, is_d = y_true == 1, y_true == 0
    focused = float((y_pred[is_f] == 1).mean()) if is_f.any() else np.nan
    distracted = float((y_pred[is_d] == 0).mean()) if is_d.any() else np.nan
    both = [v for v in (focused, distracted) if not np.isnan(v)]
    return (float(np.mean(both)) if both else np.nan), focused, distracted


def report(name, y_true, y_pred, chance=None):
    """Print one line of scores and return them as a dict.

    chance (optional) is a dict from permutation_null(): the null means
    and the p-value, printed after the scores.
    """
    bal, focused, distracted = score_predictions(y_true, y_pred)
    line = (f"  {name:<26} balanced acc {bal:5.1%}   "
            f"caught focused {focused:5.1%}   caught distracted {distracted:5.1%}")
    if chance:
        p = chance.get("p_value", np.nan)
        line += f"   chance {chance['chance_balanced_acc']:5.1%}" + (
            f", p = {p:.3f}" if not np.isnan(p) else "")
    print(line)
    return {"model": name, "balanced_acc": bal, "caught_focused": focused,
            "caught_distracted": distracted, "n_windows": int(len(y_true))}


def shift_offsets(n, n_shifts, min_shift, rng):
    """Random circular shifts for the chance test, at least min_shift windows
    away from zero in both directions (a shift of 1 would barely change anything)."""
    lo, hi = min_shift, n - min_shift
    if hi < lo:                      # tiny recording: allow any non-zero shift
        lo, hi = 1, n - 1
    if n_shifts <= 0 or hi < lo:
        return np.array([], dtype=int)
    candidates = np.arange(lo, hi + 1)
    return rng.choice(candidates, size=n_shifts, replace=n_shifts > len(candidates))


def permutation_null(y, observed, offsets, predict=None, fixed_pred=None):
    """Chance level that respects time structure.

    Shuffling labels window by window would be too easy to beat: real labels
    come in long runs (a whole trial or block), and EEG drifts slowly, so
    even meaningless features "predict" runs a bit. Instead we slide the
    whole label sequence around in time by a random offset (wrapping the end
    to the start). The runs stay runs, but they no longer line up with the
    EEG. Then we re-score (and for ML re-train) exactly as for the real labels.

    predict(y_shifted) -> predictions   for models that learn from the labels
    fixed_pred                           for the rules, which don't learn

    Returns the null means (balanced acc and each class's recall) and a
    p-value: the share of shifts that did at least as well as the real labels.

    The null mean can sit above 50%: that's how much the timing of the labels
    alone is worth (e.g. slow drift that happens to line up with blocks), and
    it's the number to beat. If the task repeats on a fixed schedule, some
    shifts line the blocks up again, which makes this test stricter, never easier.
    """
    y = np.asarray(y, dtype=int)
    bal, focused, distracted = observed
    if len(offsets) == 0:
        # No shifts: use the textbook chance level instead. A guess that
        # ignores the EEG catches each class as often as it says that class.
        pred = np.asarray(fixed_pred if fixed_pred is not None else predict(y))
        return {"chance_balanced_acc": 0.5, "chance_focused": float((pred == 1).mean()),
                "chance_distracted": float((pred == 0).mean()), "p_value": np.nan,
                "n_permutations": 0}
    null = []
    for offset in offsets:
        y_shift = np.roll(y, offset)
        pred = fixed_pred if fixed_pred is not None else predict(y_shift)
        null.append(score_predictions(y_shift, pred))
    null = np.array(null, dtype=float)
    p = (1 + np.sum(null[:, 0] >= bal - 1e-12)) / (1 + len(null))
    return {"chance_balanced_acc": float(np.nanmean(null[:, 0])),
            "chance_focused": float(np.nanmean(null[:, 1])),
            "chance_distracted": float(np.nanmean(null[:, 2])),
            "p_value": float(p), "n_permutations": int(len(null)),
            "null_p05": float(np.nanpercentile(null[:, 0], 5))}


RESULT_COLUMNS = ["model", "balanced_acc", "caught_focused", "caught_distracted",
                  "chance_balanced_acc", "chance_focused", "chance_distracted",
                  "p_value", "n_windows", "n_permutations"]

# predictions.csv: one row per scored window, the predictions the results table
# is computed from (out-of-fold for LR and LDA). Probabilities are P(focused).
# rules_z is the rules score in baseline spreads; rules = rules_z > threshold.
PREDICTION_COLUMNS = ["window_start", "label", "rules_z", "rules", "rules_debounced",
                      "lr_prob", "lr", "lda_prob", "lda"]
MODEL_KEYS = {"Logistic regression": "lr", "LDA": "lda"}  # model name -> column prefix


def results_markdown(results):
    """The results table as markdown, with each class's chance in brackets."""
    def pct(v):
        return "n/a" if pd.isna(v) else f"{v:.1%}"

    lines = ["| model | balanced acc | caught focused | caught distracted "
             "| chance (null mean) | p | n windows |",
             "|---|---|---|---|---|---|---|"]
    for _, r in results.iterrows():
        p = "n/a" if pd.isna(r["p_value"]) else f"{r['p_value']:.3f}"
        lines.append(
            f"| {r['model']} | {pct(r['balanced_acc'])} "
            f"| {pct(r['caught_focused'])} (chance {pct(r['chance_focused'])}) "
            f"| {pct(r['caught_distracted'])} (chance {pct(r['chance_distracted'])}) "
            f"| {pct(r['chance_balanced_acc'])} | {p} | {int(r['n_windows'])} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 6: which features did the work
# ---------------------------------------------------------------------------
FEATURE_WORDS = {
    "log_theta": "theta power", "log_alpha": "alpha power", "log_beta": "beta power",
    "theta_beta": "theta/beta ratio", "alpha_beta": "alpha/beta ratio",
    "engagement": "engagement index beta/(alpha+theta)",
}


def describe_feature(name):
    """Plain-English name: "frontal_theta_beta" -> "frontal theta/beta ratio"."""
    for base, words in FEATURE_WORDS.items():
        if name == base:
            return words
        if name.endswith("_" + base):
            return f"{name[:-len(base) - 1]} {words}"
    return name


def feature_weights(X, y):
    """Standardized weights of each model, fitted on all labelled windows.

    Features are scaled to standard deviation 1 first, so a weight means
    "change in the model's vote per 1 SD of this feature" and weights can be
    compared with each other. Positive = pushes toward focused.
    """
    weights = {}
    for name, model in make_models().items():
        fitted = model.fit(X.to_numpy(dtype=float), np.asarray(y, dtype=int))
        weights[name] = pd.Series(fitted[-1].coef_.ravel(), index=X.columns)
    return pd.DataFrame(weights)


def print_feature_report(X, y, splits, top=5):
    weights = feature_weights(X, y)
    top_feats = {name: weights[name].abs().sort_values(ascending=False).index[:top]
                 for name in weights}
    # "On its own": cross-validated logistic regression on that one feature.
    # The features are built from the same three bands, so a model can split
    # credit between them or even flip a sign. If a feature scores well on its
    # own, it really carries signal by itself.
    alone = {}
    lr = make_models()["Logistic regression"]
    labels = np.asarray(y, dtype=int)
    for feat in sorted(set().union(*top_feats.values())):
        pred, _ = cv_predict(lr, X[[feat]], y, splits)
        values = X[feat].to_numpy(dtype=float)
        higher_is_focused = values[labels == 1].mean() > values[labels == 0].mean()
        alone[feat] = (score_predictions(y, pred)[0],
                       "focused" if higher_is_focused else "distracted")

    print("\nWhich features did the work (fitted on all labelled windows; features "
          "standardized,\nso a weight is per 1 standard deviation and bigger = "
          "mattered more):")
    for name in weights:
        print(f"\n{name}, top {min(top, len(X.columns))} of {len(X.columns)} features")
        print("| rank | feature | weight | what it means | on its own (CV bal acc) |")
        print("|---|---|---|---|---|")
        for rank, feat in enumerate(top_feats[name], start=1):
            w = weights.loc[feat, name]
            way = "focused" if w > 0 else "distracted"
            acc, own_way = alone[feat]
            flag = "" if own_way == way else " (sign flipped vs on its own)"
            print(f"| {rank} | {feat} | {w:+.2f} | higher {describe_feature(feat)} "
                  f"-> more likely {way}{flag} | {acc:.1%}, higher -> {own_way} |")
    print("\n  'On its own' near 50% = no signal by itself: the model may only be using it")
    print("  to correct a feature it overlaps with. A flipped sign usually means that too.")
    return weights


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------
def evaluate(X, y, rules_feats=None, rule_feature="engagement", threshold=0.0,
             baseline_seconds=BASELINE_SECONDS, k=DEBOUNCE_K, n_splits=N_FOLDS,
             permutations=N_PERMUTATIONS, smooth=1, seed=0, out_dir=None,
             random_labels=False):
    """Score Rules, Rules + debounce, LR and LDA against chance.

    X, y         features and labels (from load_labels), one row per window
    rules_feats  channel-averaged features for the rules score, covering the
                 whole recording (so the baseline is the recording's real
                 first minute of clean windows, even when labels start
                 later). Default: X.
    smooth       the --smooth used to build X; widens the CV purge to match
    out_dir      if given, saves detector_results.csv, predictions.csv (one row
                 per scored window, see PREDICTION_COLUMNS) and rules_threshold.png

    Returns the results table as a DataFrame.
    """
    started = time.perf_counter()
    y = pd.Series(np.asarray(y, dtype=int), index=X.index, name="label")
    rng = np.random.default_rng(seed)
    n = len(y)
    print(f"\n{n} windows, {y.mean():.0%} labelled focused")
    if y.nunique() < 2:
        print("  Only one class in the labels, so there's nothing to tell apart. "
              "Need both focused (1) and distracted (0) windows.")
        return pd.DataFrame(columns=RESULT_COLUMNS)
    print("  Chance = 50% balanced accuracy; each class's chance depends on how "
          "often a model says it.")

    step = window_step(X.index)
    purge = WINDOW_SECONDS + (max(smooth, 1) - 1) * step
    splits = blocked_splits(X.index, n_splits, purge)
    # Shift labels by at least one CV block, so a shifted copy never lines up
    # with its own stretch of EEG
    min_shift = max(int(np.ceil(n / max(n_splits, 1))), int(np.ceil(purge / step)) + 1)
    offsets = shift_offsets(n, permutations, min_shift, rng)
    rows = []

    # --- Rules --------------------------------------------------------------
    rf = X if rules_feats is None else rules_feats
    missing = X.index.difference(rf.index)
    if len(missing):
        raise ValueError(f"{len(missing)} labelled windows are missing from rules_feats")
    # The same as rules_predict(), but keeping the score itself for predictions.csv
    rules_z_full = rules_score(rf, rule_feature, baseline_seconds)
    rules_full = (rules_z_full > threshold).astype(int)
    rules_debounced_full = debounce(rules_full, k)  # over the whole recording, like live
    # One row per scored window, filled in as each model runs (saved as predictions.csv)
    predictions = pd.DataFrame({
        "window_start": np.round(X.index.to_numpy(dtype=float), 3),
        "label": y.to_numpy(),
        "rules_z": rules_z_full.reindex(X.index).to_numpy(dtype=float),
        "rules": rules_full.reindex(X.index).to_numpy(),
        "rules_debounced": rules_debounced_full.reindex(X.index).to_numpy(),
    })
    print(f"\nRules: {rule_feature} vs this person's baseline, focused if above "
          f"{threshold:+g} baseline spreads.")
    print(f"  Baseline: {describe_baseline(rf.index, baseline_seconds)}.")
    print(f"  Debounce: 'distracted' only after {k} distracted windows in a row "
          f"({k * step:g} s), never across a gap.")

    for name, full in ((f"Rules ({rule_feature})", rules_full),
                       (f"Rules + debounce (k={k})", rules_debounced_full)):
        pred = full.reindex(X.index).to_numpy()
        observed = score_predictions(y, pred)
        chance = permutation_null(y, observed, offsets, fixed_pred=pred)
        rows.append({**report(name, y, pred, chance), **chance})

    # Threshold sweep: a diagnostic, never the headline number
    sweep = threshold_sweep(rf, y, rule_feature, baseline_seconds, k)
    best = sweep.loc[sweep["rules"].idxmax()]
    print(f"\n  Threshold sweep (diagnostic only): on this same data the best threshold "
          f"would be {best['threshold']:+.2f}\n  ({best['rules']:.1%}) vs "
          f"{rows[0]['balanced_acc']:.1%} at the fixed {threshold:+g}. Picking the threshold "
          "on the data you\n  score is cheating (it's tuned to the answers), so the table "
          "uses the fixed baseline threshold.")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_threshold_sweep(sweep, threshold, k, out_dir / "rules_threshold.png")
        print(f"  Plot -> {out_dir / 'rules_threshold.png'}")

    # --- ML -----------------------------------------------------------------
    print(f"\nML: {X.shape[1]} features, {len(splits)} contiguous CV blocks (no shuffle); "
          f"training skips windows within\n  {purge:g} s of each test block, since they "
          "overlap it (purge).")
    if len(offsets):
        print(f"  Chance test: re-running each model on {len(offsets)} copies of the labels "
              f"shifted in time by at least {min_shift} windows.")
    Xv = X.to_numpy(dtype=float)
    for name, model in make_models().items():
        t0 = time.perf_counter()
        pred, one_class, proba = cv_predict(model, Xv, y, splits, return_proba=True)
        key = MODEL_KEYS.get(name, name)
        predictions[f"{key}_prob"], predictions[key] = proba, pred
        if one_class:
            print(f"  Note: {one_class} of {len(splits)} {name} folds had only one class "
                  "in training, so they guessed that class.")
        observed = score_predictions(y, pred)
        chance = permutation_null(
            y, observed, offsets, predict=lambda ys, m=model: cv_predict(m, Xv, ys, splits)[0])
        rows.append({**report(name, y, pred, chance), **chance})
        if len(offsets):
            print(f"  ({name} chance test took {time.perf_counter() - t0:.0f} s)")

    results = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    print("\nResults (each class's chance in brackets; chance = the same model scored on "
          "time-shifted labels;\np = share of shifts that did at least as well, "
          "p < 0.05 = better than chance):\n")
    print(results_markdown(results))
    below = [r["model"] for r in rows
             if r.get("null_p05") is not None and r["balanced_acc"] < r["null_p05"]]
    # With random labels, one of the four models lands below the 5% line about
    # one run in five by luck alone, so the warning would only mislead there.
    if below and not random_labels:
        print(f"\n  Below chance (worse than 95% of the shifted labels): {', '.join(below)}. "
              "If that holds up on\n  other recordings, it points the wrong way (check the "
              "rule direction, or 0/1 swapped).")

    print_feature_report(X, y, splits)

    if out_dir is not None:
        results.to_csv(out_dir / "detector_results.csv", index=False, float_format="%.4f")
        print(f"\nSaved results table -> {out_dir / 'detector_results.csv'}")
        # Every scored window with its label and each model's call, so anyone
        # can line the detector's output up against the labels over time
        # (the dashboard's timeline reads this file)
        predictions.reindex(columns=PREDICTION_COLUMNS).to_csv(
            out_dir / "predictions.csv", index=False, float_format="%.4f")
        print(f"Saved per-window predictions -> {out_dir / 'predictions.csv'}")
    print(f"Detector finished in {time.perf_counter() - started:.0f} s")
    return results


def run_detector(table, labels_path=None, channels="mean", smooth=1, seed=0, **options):
    """Features, labels (or random ones), then evaluate(). Used by main() and
    pipeline/first_run.py. options go to evaluate()."""
    feats = to_features(table, channels=channels, smooth=smooth)
    rules_feats = to_features(table)  # rules always use the plain channel average
    shown = ", ".join(feats.columns[:12]) + (" ..." if len(feats.columns) > 12 else "")
    print(f"Features per window ({len(feats.columns)}): {shown}")
    if smooth > 1:
        print(f"  ML features smoothed over the last {smooth} windows")

    if labels_path:
        X, y = load_labels(labels_path, feats)
    else:
        print("\nNo labels file given, using RANDOM labels to test the pipeline.")
        print("Every score below should be close to 50% and no p-value should be small.")
        rng = np.random.default_rng(seed)
        X, y = feats, pd.Series(rng.integers(0, 2, len(feats)), index=feats.index)
        options.setdefault("random_labels", True)
    return evaluate(X, y, rules_feats=rules_feats, smooth=smooth, seed=seed, **options)


# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="Rules score vs logistic regression vs LDA on a band power table, "
                    "all scored against chance.")
    parser.add_argument("table", help="band power table from clean_eeg.py")
    parser.add_argument("labels", nargs="?",
                        help="labels.csv (window_start,label). Missing = random labels")
    add_detector_arguments(parser)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR,
                        help="folder for detector_results.csv and rules_threshold.png "
                             "(default: outputs)")
    return parser


def add_detector_arguments(parser):
    """The detector's options (shared with pipeline/first_run.py)."""
    parser.add_argument("--rule-feature", choices=list(RULE_FEATURES), default="engagement",
                        help="feature for the rules score (default: engagement)")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="rules threshold in baseline spreads, fixed in advance (default: 0)")
    parser.add_argument("--baseline-seconds", type=float, default=BASELINE_SECONDS,
                        help="personal baseline: this many seconds of clean windows from "
                             f"the start (default: {BASELINE_SECONDS})")
    parser.add_argument("--debounce", type=int, default=DEBOUNCE_K, metavar="K",
                        help=f"distracted only after K in a row (default: {DEBOUNCE_K})")
    parser.add_argument("--channels", choices=["mean", "regions", "each"], default="mean",
                        help="ML features per window (default: mean of all channels)")
    parser.add_argument("--smooth", type=int, default=1, metavar="N",
                        help="average ML features over the last N windows (default: 1 = off)")
    parser.add_argument("--folds", type=int, default=N_FOLDS,
                        help=f"contiguous CV blocks (default: {N_FOLDS})")
    parser.add_argument("--permutations", type=int, default=N_PERMUTATIONS,
                        help=f"label shifts for the chance test, 0 = skip (default: {N_PERMUTATIONS})")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    return parser


def detector_options(args):
    """The evaluate() options from parsed arguments (shared with first_run.py)."""
    return dict(rule_feature=args.rule_feature, threshold=args.threshold,
                baseline_seconds=args.baseline_seconds, k=args.debounce,
                n_splits=args.folds, permutations=args.permutations)


def main(argv=None):
    args = build_parser().parse_args(argv)
    table = load_table(args.table)
    run_detector(table, args.labels, channels=args.channels, smooth=args.smooth,
                 seed=args.seed, out_dir=args.out_dir, **detector_options(args))


if __name__ == "__main__":
    main()

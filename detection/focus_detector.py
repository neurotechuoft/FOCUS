"""
Project FOCUS · Detection & ML · Week 2

Reads Signal's band power table, turns it into one row of features per
window, then compares a simple rules-based focus score against two ML
models. Everything is scored against chance.

    python detection/focus_detector.py outputs/band_power_table.csv labels.csv

No labels yet? Leave labels.csv off and it runs with random labels so you
can check the pipeline works. Accuracy should then sit right around chance.
If it doesn't, something is leaking.

Labels file format (one row per window, same window_start values as the table):

    window_start, label        label: 1 = focused, 0 = distracted

Split into pairs (search for "TODO"):
    Labels pair : TODO 1, make labels.csv from the dataset's task events
    Rules pair  : TODO 2, improve the rules score and its threshold
    ML pair     : TODO 3, try better features and compare models

Getting the band power table:
    Before Signal's clean table is ready, run their script anyway:
        python signal_processing/clean_eeg.py your_file.edf
    It already works on uncleaned data, and the columns won't change.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TABLE_COLUMNS = ["window_start", "channel", "theta", "alpha", "beta"]
BASELINE_SECONDS = 60  # first minute = personal baseline for the rules score


# ---------------------------------------------------------------------------
# Step 1: load Signal's table and make one row per window
# ---------------------------------------------------------------------------
def load_table(path):
    table = pd.read_csv(path)
    missing = [c for c in TABLE_COLUMNS if c not in table.columns]
    if missing:
        sys.exit(f"Band power table is missing columns {missing}. Ask Signal.")
    return table


def to_features(table):
    """Average over channels, then add ratios. One row per window."""
    per_window = table.groupby("window_start")[["theta", "alpha", "beta"]].mean()
    feats = np.log10(per_window).add_prefix("log_")       # log makes power less skewed
    feats["theta_beta"] = per_window["theta"] / per_window["beta"]
    feats["alpha_beta"] = per_window["alpha"] / per_window["beta"]
    feats["engagement"] = per_window["beta"] / (per_window["alpha"] + per_window["theta"])

    # TODO 3 (ML pair): ideas to try, one at a time, and log what changes:
    #   - keep channels separate instead of averaging (frontal vs parietal)
    #   - add delta power (ask Signal to add a column)
    #   - smooth each feature over the last few windows
    return feats


# ---------------------------------------------------------------------------
# Step 2: labels
# ---------------------------------------------------------------------------
def load_labels(path, feats):
    labels = pd.read_csv(path).set_index("window_start")["label"]
    joined = feats.join(labels, how="inner")
    print(f"Matched {len(joined)} of {len(feats)} windows to a label")
    return joined.drop(columns="label"), joined["label"].astype(int)


def make_labels_from_events(events_path, out_path="labels.csv",
                            duration_s=None, window_s=2.0, step_s=0.5):
    """Write labels.csv (window_start, label) from a MOM events.tsv.

    Rule (dots task, ds006768):
      focused    (1) = a hit whose reaction time is at or under the person's
                       own 75th percentile of hit times (a fast hit)
      distracted (0) = miss, late_response, or false_alarm
      skipped        = correct_rejection (no response, no information) and
                       slow hits (too ambiguous)
    Each window gets the label of the trial it overlaps most. Windows that
    overlap no labelled trial by at least half a window are left out.
    """
    ev = pd.read_csv(events_path, sep="\t", na_values="n/a")
    rt = ev["response_time"]
    fast_cutoff = rt[ev["outcome"] == "hit"].quantile(0.75)

    focused = (ev["outcome"] == "hit") & (rt <= fast_cutoff)
    distracted = ev["outcome"].isin(["miss", "late_response", "false_alarm"])
    trials = ev[focused | distracted].assign(
        label=focused[focused | distracted].astype(int),
        end=lambda d: d["onset"] + d["duration"],
    )

    if duration_s is None:
        duration_s = ev["onset"].max() + ev["duration"].iloc[-1]
    starts = np.arange(0, duration_s - window_s + 1e-9, step_s)

    rows = []
    for t in starts:
        overlap = (np.minimum(trials["end"], t + window_s)
                   - np.maximum(trials["onset"], t)).clip(lower=0)
        if overlap.max() >= window_s / 2:
            rows.append({"window_start": round(float(t), 3),
                         "label": int(trials["label"].iloc[overlap.values.argmax()])})

    out = pd.DataFrame(rows, columns=["window_start", "label"])
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} labelled windows to {out_path} "
          f"({out['label'].sum()} focused, {(1 - out['label']).sum()} distracted)")
    return out


# ---------------------------------------------------------------------------
# Step 3: rules-based focus score
# ---------------------------------------------------------------------------
def rules_predict(feats):
    """Return 1 (focused) or 0 (distracted) for each window."""
    # Starting point: the engagement index, beta / (alpha + theta).
    # Higher = more engaged. Compare each window to the person's own first
    # minute, so the score is personal, not one number for everyone.
    score = feats["engagement"]
    baseline = score[score.index < BASELINE_SECONDS]
    if len(baseline) < 5:
        baseline = score
    z = (score - baseline.mean()) / baseline.std()

    # TODO 2 (rules pair):
    #   - Is 0 the right threshold? Try a few and plot accuracy vs threshold.
    #   - Try theta/beta instead (higher theta/beta usually means less focused).
    #   - Only call "distracted" if it lasts a few windows in a row
    #     (this is what the wristband buzz will need).
    return (z > 0).astype(int)


# ---------------------------------------------------------------------------
# Step 4: score everything against chance
# ---------------------------------------------------------------------------
def report(name, y_true, y_pred):
    focused = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    distracted = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    print(f"  {name:<22} balanced acc {bal:5.1%}   "
          f"caught focused {focused:5.1%}   caught distracted {distracted:5.1%}")


def evaluate(X, y):
    print(f"\n{len(y)} windows, {y.mean():.0%} labelled focused")
    print("  Chance                 balanced acc 50.0%  (anything near this means no signal)\n")

    report("Rules (engagement)", y, rules_predict(X))

    # Windows overlap (2 s long, every 0.5 s), so neighbours are near copies.
    # shuffle=False keeps each test fold a separate stretch of time.
    # Shuffling would leak and make accuracy look better than it is.
    cv = KFold(n_splits=5, shuffle=False)
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "LDA": LinearDiscriminantAnalysis(),
    }
    for name, model in models.items():
        pipe = make_pipeline(StandardScaler(), model)
        y_pred = cross_val_predict(pipe, X, y, cv=cv)
        report(name, y, y_pred)


# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--make-labels":
        # python detection/focus_detector.py --make-labels events.tsv [labels.csv]
        make_labels_from_events(sys.argv[2], *(sys.argv[3:4]))
        return
    if len(sys.argv) < 2:
        print("Usage: python detection/focus_detector.py band_power_table.csv [labels.csv]")
        sys.exit(1)

    feats = to_features(load_table(sys.argv[1]))
    print(f"Features per window: {', '.join(feats.columns)}")

    if len(sys.argv) > 2:
        X, y = load_labels(sys.argv[2], feats)
    else:
        print("\nNo labels file given, using RANDOM labels to test the pipeline.")
        print("Every score below should be close to 50%.")
        rng = np.random.default_rng(0)
        X, y = feats, pd.Series(rng.integers(0, 2, len(feats)), index=feats.index)

    evaluate(X, y)


if __name__ == "__main__":
    main()

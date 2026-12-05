"""Score one MOM run using its target-window band power table and labels."""

import argparse

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detection.focus_detector import load_labels, load_table, report, rules_predict, to_features
from signal_processing.clean_eeg import WINDOW_SECONDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band_power")
    parser.add_argument("labels")
    args = parser.parse_args()

    features = to_features(load_table(args.band_power))
    print(f"Features per window: {', '.join(features.columns)}")
    X, y = load_labels(args.labels, features)
    starts = X.index.to_numpy(dtype=float)
    ends = starts + WINDOW_SECONDS
    folds = []
    for train, test in KFold(n_splits=5, shuffle=False).split(X):
        # Drop any training window that shares samples with the test fold.
        train = train[(ends[train] <= starts[test[0]]) | (starts[train] >= ends[test[-1]])]
        if y.iloc[train].nunique() < 2:
            parser.error("Each training fold needs both labels after purging overlapping windows.")
        folds.append((train, test))

    print(f"\n{len(y)} windows, {y.mean():.0%} labelled focused")
    print("  Chance                 balanced acc 50.0%  (anything near this means no signal)\n")
    report("Rules (engagement)", y, rules_predict(X))
    print("  Logistic regression and LDA use five time-ordered folds with overlap purged.")
    for name, model in [("Logistic regression", LogisticRegression(max_iter=1000)),
                        ("LDA", LinearDiscriminantAnalysis())]:
        predicted = cross_val_predict(make_pipeline(StandardScaler(), model), X, y, cv=folds)
        report(name, y, predicted)


if __name__ == "__main__":
    main()

"""
Project FOCUS · Detection · per-person, held-out-run evaluation

focus_detector.py tests on stretches of the same recording it trained on.
This asks the harder, more honest question for a wristband: trained on some
of a person's recordings, how well does it do on a recording it has never
seen? Leave-one-run-out: each run takes a turn as the test run, and the
models train on all the person's other runs.

    python detection/cross_run_eval.py outputs/ds006768_sub-24

The folder holds one subfolder per run (what pipeline/first_run.py makes),
each with band_power_table.csv and labels.csv. You can also list run
folders one by one.

Options:
    --lapse-only           use each run's lapse-only/labels.csv
    --labels-name NAME     labels file inside each run folder (default: labels.csv)
    --normalize baseline   ML features: z-score each run against its own first
                           minute (no labels needed, like a live calibration),
                           or none
    --rule-feature, --threshold, --baseline-seconds, --debounce, --channels,
    --smooth, --permutations, --seed   as in focus_detector.py
    --out-dir DIR          where the result CSVs go (default: the folder given)

How each model is tested on a held-out run:
    Rules             the run's own first minute of clean windows is the
                      baseline (as in focus_detector.py), nothing is trained
    Rules + debounce  the same, K distracted windows in a row
    LR, LDA           trained on every other run, then predict this one

Chance: each held-out run's labels are slid around in time (as in
focus_detector.py) and the same predictions re-scored, many times. The
"chance" column is the mean of that, and p is the share of slides that did
at least as well. The mean over runs gets its own chance and p the same way.
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import focus_detector as fd


def run_folders(paths, labels_name):
    """Run folders from the arguments: a run folder itself, or a folder of them."""
    folders = []
    for path in map(Path, paths):
        if (path / "band_power_table.csv").exists():
            folders.append(path)
        else:
            folders += sorted(p for p in path.iterdir()
                              if p.is_dir() and (p / "band_power_table.csv").exists())
    folders = [f for f in folders if (f / labels_name).exists()]
    if len(folders) < 2:
        sys.exit(f"Need at least 2 run folders with band_power_table.csv and {labels_name}; "
                 f"found {len(folders)}. Make them with pipeline/first_run.py.")
    return folders


def baseline_z(feats, seconds):
    """Each feature as baseline spreads from this run's own first `seconds`.

    Power levels shift between recordings (electrode contact, how long the
    cap has been on), so a model trained on one run reads another run's raw
    numbers as all-focused or all-distracted. Calibrating each run against its
    own start removes that, using no labels, so a live session could do it too.
    """
    t = feats.index.to_numpy(dtype=float)
    base = feats[t < t.min() + seconds]
    if len(base) < 5:
        base = feats
    sd = base.std()
    return (feats - base.mean()) / sd.where(sd > 0, 1.0)


def load_run(folder, args):
    print(f"{folder.name}:")
    table = fd.load_table(folder / "band_power_table.csv")
    feats = fd.to_features(table, channels=args.channels, smooth=args.smooth)
    rules_feats = fd.to_features(table)
    print(f"  Rules baseline: {fd.describe_baseline(rules_feats.index, args.baseline_seconds)}")
    t = feats.index.to_numpy(dtype=float)
    if args.normalize == "baseline":
        if (t < t.min() + args.baseline_seconds).sum() < 5:
            print(f"  ML z-scoring: fewer than 5 clean windows in its first "
                  f"{args.baseline_seconds:g} s, so it uses the whole run")
        feats = baseline_z(feats, args.baseline_seconds)
    print("  ", end="")
    X, y = fd.load_labels(folder / args.labels_name, feats)
    return {"name": folder.name, "X": X, "y": y, "rules_feats": rules_feats}


def main():
    parser = argparse.ArgumentParser(description="Leave-one-run-out: Rules vs LR vs LDA "
                                                 "on a person's held-out runs.")
    parser.add_argument("folders", nargs="+", help="run folders, or one folder of run folders")
    parser.add_argument("--labels-name", default="labels.csv",
                        help="labels file inside each run folder (default: labels.csv)")
    parser.add_argument("--lapse-only", action="store_true",
                        help="use lapse-only/labels.csv in each run folder")
    parser.add_argument("--normalize", choices=["baseline", "none"], default="baseline",
                        help="ML features: z-score each run vs its own first minute (default)")
    parser.add_argument("--rule-feature", choices=list(fd.RULE_FEATURES), default="engagement")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--baseline-seconds", type=float, default=fd.BASELINE_SECONDS)
    parser.add_argument("--debounce", type=int, default=fd.DEBOUNCE_K, metavar="K")
    parser.add_argument("--channels", choices=["mean", "regions", "each"], default="mean")
    parser.add_argument("--smooth", type=int, default=1, metavar="N")
    parser.add_argument("--permutations", type=int, default=fd.N_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, help="where the CSVs go (default: first folder)")
    args = parser.parse_args()
    if args.lapse_only:
        args.labels_name = "lapse-only/labels.csv"

    runs = [load_run(f, args) for f in run_folders(args.folders, args.labels_name)]
    runs = [r for r in runs if r["y"].nunique() == 2]  # a run needs both classes to score
    rng = np.random.default_rng(args.seed)
    model_names = [f"Rules ({args.rule_feature})", f"Rules + debounce (k={args.debounce})",
                   *fd.make_models()]

    # All runs stacked into one table; "leave one run out" is then just a list of
    # (train rows, test rows), which fd.cv_predict already knows how to use
    X_all = pd.concat([r["X"] for r in runs], ignore_index=True)
    y_all = np.concatenate([r["y"].to_numpy() for r in runs])
    run_of = np.concatenate([np.full(len(r["y"]), i) for i, r in enumerate(runs)])
    splits = [(np.flatnonzero(run_of != i), np.flatnonzero(run_of == i)) for i in range(len(runs))]
    ml_pred = {name: fd.cv_predict(model, X_all, y_all, splits)[0]
               for name, model in fd.make_models().items()}

    print(f"\n{len(runs)} runs, {len(y_all)} labelled windows, {y_all.mean():.0%} focused. "
          f"ML features: {X_all.shape[1]} ({args.channels}"
          f"{', baseline z-scored per run' if args.normalize == 'baseline' else ''}).")
    rows, null_bal = [], {m: [] for m in model_names}
    for i, run in enumerate(runs):
        y = run["y"]
        with contextlib.redirect_stdout(io.StringIO()):  # its baseline note is printed above
            rules = fd.rules_predict(run["rules_feats"], args.rule_feature, args.threshold,
                                     args.baseline_seconds)
        preds = {model_names[0]: rules.reindex(y.index).to_numpy(),
                 model_names[1]: fd.debounce(rules, args.debounce).reindex(y.index).to_numpy()}
        preds.update({name: p[run_of == i] for name, p in ml_pred.items()})
        offsets = fd.shift_offsets(len(y), args.permutations, int(np.ceil(len(y) / 5)), rng)
        for name, pred in preds.items():
            observed = fd.score_predictions(y, pred)
            null = np.array([fd.score_predictions(np.roll(y.to_numpy(), o), pred)
                             for o in offsets]).reshape(-1, 3)
            null_bal[name].append(null[:, 0])
            p = (1 + np.sum(null[:, 0] >= observed[0] - 1e-12)) / (1 + len(null)) \
                if len(null) else np.nan
            rows.append({"run": run["name"], "model": name, "balanced_acc": observed[0],
                         "caught_focused": observed[1], "caught_distracted": observed[2],
                         "chance_balanced_acc": null[:, 0].mean() if len(null) else 0.5,
                         "p_value": p, "n_windows": len(y), "share_focused": y.mean()})
    per_run = pd.DataFrame(rows)

    # Per-run balanced accuracy, one column per model
    wide = per_run.pivot(index="run", columns="model", values="balanced_acc")[model_names]
    info = per_run.groupby("run")[["n_windows", "share_focused"]].first()
    print("\nBalanced accuracy on each held-out run:\n")
    print("| held-out run | windows | focused | " + " | ".join(model_names) + " |")
    print("|---|---|---|" + "---|" * len(model_names))
    for run, accs in wide.iterrows():
        print(f"| {run} | {int(info.loc[run, 'n_windows'])} | {info.loc[run, 'share_focused']:.0%} | "
              + " | ".join(f"{a:.1%}" for a in accs) + " |")

    # Mean over runs, against the mean of the time-shifted copies
    summary = []
    for name in model_names:
        r = per_run[per_run["model"] == name]
        mean = r["balanced_acc"].mean()
        if args.permutations > 0:
            null_mean = np.mean(np.vstack(null_bal[name]), axis=0)
            chance, p = null_mean.mean(), (1 + np.sum(null_mean >= mean - 1e-12)) / (1 + len(null_mean))
        else:
            chance, p = 0.5, np.nan
        summary.append({"model": name, "mean_balanced_acc": mean,
                        "caught_focused": r["caught_focused"].mean(),
                        "caught_distracted": r["caught_distracted"].mean(),
                        "chance_balanced_acc": chance, "p_value": p,
                        "runs_above_chance_p05": int((r["p_value"] < 0.05).sum()),
                        "n_runs": len(r), "n_windows": int(r["n_windows"].sum())})
    summary = pd.DataFrame(summary)
    print("\nMean over held-out runs (chance = same predictions on time-shifted labels):\n")
    print("| model | mean balanced acc | caught focused | caught distracted | chance | p "
          "| runs with p < 0.05 |")
    print("|---|---|---|---|---|---|---|")
    for _, s in summary.iterrows():
        p = "n/a" if pd.isna(s["p_value"]) else f"{s['p_value']:.3f}"
        print(f"| {s['model']} | {s['mean_balanced_acc']:.1%} | {s['caught_focused']:.1%} "
              f"| {s['caught_distracted']:.1%} | {s['chance_balanced_acc']:.1%} | {p} "
              f"| {s['runs_above_chance_p05']} of {s['n_runs']} |")

    # Which features did the work, with "on its own" also scored leave-one-run-out
    fd.print_feature_report(X_all, pd.Series(y_all), splits)

    out_dir = args.out_dir or Path(args.folders[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_lapse-only" if args.lapse_only else ""
    per_run.to_csv(out_dir / f"cross_run_per_run{tag}.csv", index=False, float_format="%.4f")
    summary.to_csv(out_dir / f"cross_run_results{tag}.csv", index=False, float_format="%.4f")
    print(f"\nSaved -> {out_dir / f'cross_run_results{tag}.csv'} and cross_run_per_run{tag}.csv")


if __name__ == "__main__":
    main()

"""
Project FOCUS · Pipeline · the first run together, in one command

The meeting's four steps, end to end:
    1. get one recording       download it from OpenNeuro (fetch_openneuro.py),
                               or use files already on disk
    2. band power table        clean_eeg.py's own functions, after bids_adapter.py
                               fills in the line frequency, channel types and
                               electrode positions from the dataset's sidecar files
    3. labels.csv              detection/make_labels.py, this dataset's rule
    4. detector                focus_detector.py: rules vs LR vs LDA, each class
                               vs chance -> one real number on screen

    python pipeline/first_run.py --dataset ds006768 --subject 24 --run 04
        downloads that run (about 31 MB) into data/ first

    python pipeline/first_run.py --dataset ds006768 --subject 24 --run 04 --bids-root path/to/ds006768
        uses the copy already on your disk

Other options:
    --eeg FILE          use this recording file directly
    --labels FILE       use an existing labels.csv instead of making one
    --random-labels     no labels: random ones, to test the pipeline (all ~50%)
    --lapse-only        the stricter labels rule (see detection/make_labels.py)
    --line-freq 50      override the power-line frequency from the sidecar
    --artifact both     clean_eeg.py's artifact method: threshold, ica, both or none
    --reuse             skip step 2 if this recording's table is already made
    --keep-fif          keep the prepared .fif copy (deleted by default, ~60 MB a run)
    --task / --session  pick the recording when there's more than one
    plus every focus_detector.py option (--channels, --smooth, --permutations ...)

Everything goes in outputs/<dataset>_sub-<id>/<recording>/ (git ignores outputs/):
    <recording>_eeg.fif        the prepared copy clean_eeg.py reads (with --keep-fif)
    recording_info.json        line frequency, channel types, event timing check
    band_power_table.csv       Signal's table
    dropped_windows.csv        windows the artifact step threw out, and which channels did it
    ica_components.png         ICA maps (when ICA runs)
    labels.csv                 the answer key
    detector_results.csv       the results table
    predictions.csv            every scored window: label, each model's call and P(focused)
    rules_threshold.png        the rules threshold diagnostic
With --lapse-only the labels and detector files go in a lapse-only/ subfolder.
"""

import argparse
import functools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
for folder in ("pipeline", "signal_processing", "detection"):
    if str(REPO / folder) not in sys.path:
        sys.path.insert(0, str(REPO / folder))

import bids_adapter  # noqa: E402  (needs the path set up above)
import clean_eeg as ce  # noqa: E402
import fetch_openneuro as fo  # noqa: E402
import focus_detector as fd  # noqa: E402

OUT_ROOT = Path("outputs")
HEADLINE_MODEL = "Logistic regression"


# ---------------------------------------------------------------------------
# Step 1: one recording
# ---------------------------------------------------------------------------
def find_recording(root, subject, task=None, run=None, session=None):
    """The subject's recording on disk that matches the filters."""
    subject_dir = Path(root) / f"sub-{subject}"
    if not subject_dir.is_dir():
        sys.exit(f"No sub-{subject} folder in {root}")
    found = sorted(p for p in subject_dir.rglob(f"sub-{subject}_*")
                   if fo.is_recording(p.name)
                   and fo.matches(p.relative_to(root).as_posix(), task, run, session))
    if not found:
        sys.exit(f"No recording for sub-{subject} (task={task}, run={run}, session={session}) "
                 f"in {root}")
    if len(found) > 1:
        print(f"{len(found)} recordings match; using {found[0].name}. "
              "Use --task / --run / --session to pick another.")
    return found[0]


def get_recording(args):
    """Step 1. Returns (recording path, BIDS root or None)."""
    if args.eeg:
        return args.eeg, bids_adapter.dataset_root(args.eeg)
    if args.bids_root:
        return find_recording(args.bids_root, args.subject, args.task, args.run, args.session), \
            args.bids_root
    paths = fo.fetch(args.dataset, args.subject, args.task, args.run, args.session,
                     dest=args.dest, one_recording=True)
    # Labels can depend on the person's other runs too (ds006768's slow-hit
    # cutoff pools all of their hits). Fetch every run's small events/sidecar
    # files (no EEG, a few hundred KB), so the labels are the same whether you
    # downloaded one run or all of them.
    print("Also fetching this person's other runs' events files (text only) for the labels")
    fo.fetch(args.dataset, args.subject, args.task, None, args.session,
             dest=args.dest, metadata_only=True)
    recordings = fo.recordings_in(paths)
    if not recordings:
        sys.exit("Downloaded files include no EEG recording MNE can open.")
    return recordings[0], Path(args.dest) / args.dataset


# ---------------------------------------------------------------------------
# Step 2: band power table (Signal's code)
# ---------------------------------------------------------------------------
def make_table(fif, run_dir, line_freq, artifact):
    raw = ce.load_eeg(fif)
    print(f"Cleaning (artifact method: {artifact})")
    # clean_eeg() saves its ICA plot to outputs/ica_components.png. Send it to
    # this run's folder instead, so runs don't overwrite each other's plots.
    original = ce.remove_artifacts_ica
    ce.remove_artifacts_ica = functools.partial(original, plot_path=run_dir / "ica_components.png")
    try:
        clean = ce.clean_eeg(raw, line_freq=line_freq, method=artifact)
    finally:
        ce.remove_artifacts_ica = original
    print("Building band power table")
    reject = artifact in ("threshold", "both")
    table = ce.band_power_table(clean, reject=reject)
    table.to_csv(run_dir / "band_power_table.csv", index=False)
    if reject:
        explain_dropped(clean, run_dir)
    return table


def explain_dropped(clean, run_dir):
    """Which windows the artifact threshold threw out, and which channels did it."""
    limits = ce.ptp_limits(clean)
    rows, blame = [], Counter()
    for start, window in ce.make_windows(clean):
        over = (window.max(axis=1) - window.min(axis=1)) > limits
        if over.any():
            names = [clean.ch_names[i] for i in np.flatnonzero(over)]
            blame.update(names)
            rows.append({"window_start": round(start, 3), "channels_over_limit": " ".join(names)})
    pd.DataFrame(rows, columns=["window_start", "channels_over_limit"]).to_csv(
        run_dir / "dropped_windows.csv", index=False)
    if rows:
        top = ", ".join(f"{ch} ({n})" for ch, n in blame.most_common(6))
        print(f"  Why: peak-to-peak over {ce.PTP_FACTOR:g}x that channel's median in at least "
              f"one channel. Most often: {top}")


# ---------------------------------------------------------------------------
# Step 3: labels
# ---------------------------------------------------------------------------
def labels_maker(dataset):
    """This dataset's labels function from detection/make_labels.py, or None."""
    try:
        import make_labels
    except ImportError:
        return None
    return getattr(make_labels, "LABEL_MAKERS", {}).get(dataset)


def make_labels_file(args, info, recording, out_dir):
    out = out_dir / "labels.csv"
    maker = labels_maker(args.dataset)
    if maker is None:
        sys.exit(f"No labels rule for {args.dataset} yet. Either pass --labels path/to/labels.csv "
                 "(columns window_start,label), use --random-labels to test the pipeline, or "
                 f"add a function for {args.dataset} to LABEL_MAKERS in detection/make_labels.py.")
    events = recording.with_name(info["events"]) if info.get("events") else None
    if events is None or not events.exists():
        sys.exit(f"No events.tsv next to {recording.name}, so there's nothing to make labels from.")
    fix = (info.get("alignment") or {}).get("onset_fix")
    print(f"Labels from {events.name}"
          + (" (onsets moved onto the EEG clock, see the timing check)" if fix else ""))
    grid = window_grid(info["duration_s"])
    labels = maker(events, grid, lapse_only=args.lapse_only, onset_fix=fix)
    labels.to_csv(out, index=False)
    print(f"  saved -> {out}")
    return out, grid


def window_grid(duration_s):
    """Every window clean_eeg.py cuts from a recording this long."""
    return np.round(np.arange(0, duration_s - ce.WINDOW_SECONDS + 1e-9, ce.STEP_SECONDS), 3)


def window_accounting(grid, table, labels_path):
    in_table = set(np.round(table["window_start"].unique(), 3))
    labels = pd.read_csv(labels_path)
    labelled = set(np.round(labels["window_start"], 3))
    n = len(grid)
    artifact = [w for w in grid if w not in in_table]
    unlabelled = [w for w in grid if w not in labelled]
    both = [w for w in artifact if w not in labelled]
    scored = [w for w in grid if w in in_table and w in labelled]
    print(f"\nWindows: {n} in the recording (2 s every 0.5 s)")
    print(f"  {len(artifact)} thrown out by the artifact step ({len(artifact) / n:.0%})")
    print(f"  {len(unlabelled)} with no label (pre-task, block break, gaps; {len(unlabelled) / n:.0%})"
          f", {len(both)} of them also artifacts")
    print(f"  {len(scored)} scored by the detector")


# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description="First run together: one recording -> band power -> labels -> detector.")
    parser.add_argument("--dataset", required=True, help="OpenNeuro ID, e.g. ds006768")
    parser.add_argument("--subject", required=True, help="subject ID, e.g. 24")
    parser.add_argument("--task", help="task name (if the subject has several)")
    parser.add_argument("--run", help="run number, e.g. 04")
    parser.add_argument("--session", help="session (if the dataset has sessions)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--bids-root", type=Path, help="dataset folder already on disk")
    source.add_argument("--eeg", type=Path, help="use this recording file")
    parser.add_argument("--dest", type=Path, default=fo.DEFAULT_DEST,
                        help="download folder when fetching (default: data/)")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--labels", type=Path, help="existing labels.csv to use")
    labels.add_argument("--random-labels", action="store_true",
                        help="random labels, to test the pipeline (everything ~50%%)")
    parser.add_argument("--lapse-only", action="store_true",
                        help="stricter labels: only missed/late targets are distracted")
    parser.add_argument("--line-freq", type=float,
                        help="power-line frequency (default: from the dataset's sidecar)")
    parser.add_argument("--artifact", choices=["threshold", "ica", "both", "none"],
                        default=ce.ARTIFACT_METHOD,
                        help=f"clean_eeg.py artifact method (default: {ce.ARTIFACT_METHOD})")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse this recording's band power table if it exists")
    parser.add_argument("--keep-fif", action="store_true",
                        help="keep the prepared .fif copy (about 60 MB per run)")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT,
                        help="results folder (default: outputs/)")
    fd.add_detector_arguments(parser)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.dataset, args.subject = fo.clean_ids(args.dataset, args.subject)
    started = time.perf_counter()

    # Step 1
    print("=== Step 1: one recording ===")
    recording, root = get_recording(args)
    stem = recording.name.rsplit("_", 1)[0]                    # sub-24_task-MOM_run-04
    run_name = stem.split("_", 1)[1] if "_" in stem else stem  # task-MOM_run-04
    run_dir = args.out_root / f"{args.dataset}_sub-{args.subject}" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Recording: {recording.name}\nResults:   {run_dir}")

    # Step 2
    print("\n=== Step 2: band power table ===")
    table_path, info_path = run_dir / "band_power_table.csv", run_dir / "recording_info.json"
    if args.reuse and table_path.exists() and info_path.exists():
        print(f"Reusing {table_path} (--reuse)")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        table = fd.load_table(table_path)
    else:
        fif = run_dir / f"{stem}_eeg.fif"
        info = bids_adapter.prepare_recording(recording, fif, root)
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        table = make_table(fif, run_dir, args.line_freq, args.artifact)
        print(f"Saved {len(table)} rows -> {table_path}")
        if not args.keep_fif:
            fif.unlink()  # ~60 MB per run, and the table is all the later steps need
            print(f"  (deleted the prepared {fif.name}; --keep-fif keeps it)")

    # Step 3
    print("\n=== Step 3: labels ===")
    detector_dir = run_dir / "lapse-only" if args.lapse_only else run_dir
    detector_dir.mkdir(parents=True, exist_ok=True)
    if args.random_labels:
        labels_path = None
        print("Random labels (--random-labels): a pipeline test, every score should be ~50%.")
    elif args.labels:
        labels_path = args.labels
        print(f"Using {labels_path}")
        window_accounting(window_grid(info["duration_s"]), table, labels_path)
    else:
        labels_path, grid = make_labels_file(args, info, recording, detector_dir)
        window_accounting(grid, table, labels_path)

    # Step 4
    print("\n=== Step 4: detector ===")
    results = fd.run_detector(table, labels_path, channels=args.channels, smooth=args.smooth,
                              seed=args.seed, out_dir=detector_dir, **fd.detector_options(args))
    if len(results):
        # The headline model is fixed in advance. Quoting whichever of the four
        # scored best would be picking the winner after seeing the answers.
        row = results.set_index("model").loc[HEADLINE_MODEL]
        p = "" if pd.isna(row["p_value"]) else f", p = {row['p_value']:.3f}"
        print(f"\nOne real number: {HEADLINE_MODEL} balanced accuracy {row['balanced_acc']:.1%} "
              f"(chance {row['chance_balanced_acc']:.1%}{p}) on {int(row['n_windows'])} windows "
              f"of {recording.name}. All four models are in the table above.")
    print(f"First run finished in {time.perf_counter() - started:.0f} s. Files in {run_dir}")


if __name__ == "__main__":
    main()

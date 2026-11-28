"""
Project FOCUS · Detection · TODO 1: labels.csv from the task events

Turns a recording's events.tsv into labels.csv, the "answer key" that
focus_detector.py and the real-time replay score against:

    python detection/make_labels.py path/to/sub-24_task-MOM_run-04_events.tsv --out labels.csv

Options:
    --table PATH     label exactly the windows in this band power table
                     (default: every 2 s window on the 0, 0.5, 1.0 ... grid)
    --duration S     recording length in seconds, for the default grid
                     (default: up to the end of the last trial)
    --lapse-only     the stricter variant of the rule (see below)
    --dataset ID     which dataset's rule to use (default: ds006768)

Output: labels.csv with one row per labelled window

    window_start, label        label: 1 = focused, 0 = distracted

Windows with no label are left out (focus_detector.py only scores windows
that have one).

=============================================================================
OUR RULE for ds006768, Multiple Object Monitoring (MOM)
=============================================================================
The task: dots move toward a line. Dots of the task colour that cross the
line ("targets") need a key press; ones that bounce off before it ("events")
must be left alone. Dots of the other colour don't matter.

Only dots of the task colour count (task_relevant is true; some files write
TRUE/True/true, so we compare without caring about case). The other-colour
dots are ignored completely.

    distracted (0)
        a target that was missed, answered late (late_response), or pressed
            too early (false_alarm, response time below 0)
        an event dot that got a press anyway (false_alarm)
        a hit slower than this person's own mean + 1 SD of hit reaction times
            (pooled over all their runs we have; about 0.289 s for sub-24)
    focused (1)
        a hit at or faster than that cutoff
        an event dot correctly left alone (correct_rejection)

--lapse-only (stricter): only missed and late targets are distracted, only
hits at or under the cutoff are focused, everything else gets no label. Most
distracted labels in the default rule come from event false alarms, which
may be hard decisions rather than attention lapses, so this variant checks
whether the results hold with only the clearest lapses.

From trials to 2 s windows: each window [start, start + 2 s) takes the label
of the labelled trial it overlaps most (a trial lasts from its onset to
onset + duration). Trials overlap each other (a new dot every ~1 s, each on
screen ~2 s), so we measure the overlap with every trial and take the
biggest. If that biggest overlap is under 1 s, the window gets no label:
that drops the time before the task starts, the break between blocks, and
gaps with no task-colour dots.

Event timing: pipeline/first_run.py checks events.tsv against the EEG's
Trigger channel. On ds006768 the events.tsv clock drifts about 4.4 ms per
minute against the EEG (up to ~17 ms by the end of a run), so first_run
passes a small correction (onset_fix) that lines the trials up with the EEG.
=============================================================================
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_SECONDS = 2.0       # must match signal_processing/clean_eeg.py
STEP_SECONDS = 0.5
MIN_OVERLAP_SECONDS = 1.0  # a window needs at least this much of one trial


# ---------------------------------------------------------------------------
# Shared helpers (any dataset)
# ---------------------------------------------------------------------------
def window_grid(duration_s, window_s=WINDOW_SECONDS, step_s=STEP_SECONDS):
    """Window starts 0, 0.5, 1.0 ... for a recording this long, the same
    windows clean_eeg.py cuts (before it throws any out)."""
    return np.round(np.arange(0, duration_s - window_s + 1e-9, step_s), 3)


def window_labels(trials, window_starts, window_s=WINDOW_SECONDS,
                  min_overlap=MIN_OVERLAP_SECONDS):
    """Label each window with the labelled trial it overlaps most.

    trials: a table with onset, duration and label (1, 0, or NaN = no label).
    Returns an array of 1 / 0 / NaN, one per window.
    """
    trials = trials.dropna(subset=["label"])
    starts = np.asarray(window_starts, dtype=float)
    out = np.full(len(starts), np.nan)
    if trials.empty:
        return out
    t_on = trials["onset"].to_numpy(dtype=float)
    t_off = t_on + trials["duration"].to_numpy(dtype=float)
    labels = trials["label"].to_numpy(dtype=float)
    # Windows x trials overlap in seconds, a chunk of windows at a time so a
    # long recording doesn't need a giant table in memory
    for lo in range(0, len(starts), 2000):
        ws = starts[lo:lo + 2000, None]
        overlap = np.minimum(ws + window_s, t_off) - np.maximum(ws, t_on)
        best = overlap.argmax(axis=1)
        best_overlap = overlap[np.arange(len(ws)), best]
        out[lo:lo + 2000] = np.where(best_overlap >= min_overlap - 1e-9, labels[best], np.nan)
    return out


def corrected_onsets(onsets, onset_fix=None):
    """Move events.tsv onsets onto the EEG's clock.

    onset_fix = (offset_s, drift): eeg_time = onset + offset_s + drift * onset,
    measured by pipeline/bids_adapter.py from the Trigger channel. None = no change.
    """
    onsets = np.asarray(onsets, dtype=float)
    if not onset_fix:
        return onsets
    offset_s, drift = onset_fix
    return onsets + offset_s + drift * onsets


# ---------------------------------------------------------------------------
# ds006768: Multiple Object Monitoring
# ---------------------------------------------------------------------------
MOM_COLUMNS = ["onset", "duration", "trial_type", "task_relevant", "outcome", "response_time"]


def read_mom_events(path):
    events = pd.read_csv(path, sep="\t", na_values=["n/a"])
    missing = [c for c in MOM_COLUMNS if c not in events.columns]
    if missing:
        sys.exit(f"{path} is missing columns {missing}; is it a ds006768 events.tsv?")
    # Some runs write TRUE/FALSE, others True/False
    events["task_relevant"] = events["task_relevant"].astype(str).str.strip().str.lower() == "true"
    events["outcome"] = events["outcome"].astype(str).str.strip().str.lower()
    events["trial_type"] = events["trial_type"].astype(str).str.strip().str.lower()
    events["response_time"] = pd.to_numeric(events["response_time"], errors="coerce")
    return events


def slow_hit_cutoff(event_tables):
    """This person's slow-hit cutoff: mean + 1 SD of their hit reaction times."""
    rts = pd.concat([e.loc[e["task_relevant"] & (e["outcome"] == "hit"), "response_time"]
                     for e in event_tables]).dropna()
    if rts.empty:
        sys.exit("No hits with a reaction time, so there's no slow-hit cutoff.")
    return float(rts.mean() + rts.std(ddof=0)), len(rts)


def mom_trial_reasons(events, cutoff, lapse_only=False):
    """Why each trial is focused or distracted (or "" = no label).

    Returns a Series of reasons; mom_trial_labels() turns them into 1 / 0.
    """
    relevant = events["task_relevant"]
    target = relevant & (events["trial_type"] == "target")
    event = relevant & (events["trial_type"] == "event")
    outcome, rt = events["outcome"], events["response_time"]
    hit = target & (outcome == "hit")

    reason = pd.Series("", index=events.index)
    reason[hit & (rt <= cutoff)] = "fast hit"
    reason[target & (outcome == "miss")] = "missed target"
    reason[target & (outcome == "late_response")] = "late response"
    if lapse_only:
        return reason
    reason[hit & (rt > cutoff)] = "slow hit"
    reason[target & (outcome == "false_alarm")] = "early press"
    reason[event & (outcome == "false_alarm")] = "event false alarm"
    reason[event & (outcome == "correct_rejection")] = "correct rejection"
    return reason


FOCUSED_REASONS = {"fast hit", "correct rejection"}


def mom_trial_labels(reasons):
    labels = pd.Series(np.nan, index=reasons.index)
    labels[reasons.isin(FOCUSED_REASONS)] = 1
    labels[(reasons != "") & ~reasons.isin(FOCUSED_REASONS)] = 0
    return labels


def subject_event_files(events_path):
    """All of this person's events.tsv files for the same task that are on disk."""
    events_path = Path(events_path)
    parts = events_path.name.split("_")
    subject = parts[0]                                       # "sub-24"
    task = next((p for p in parts if p.startswith("task-")), "")
    subject_dir = next((d for d in events_path.parents if d.name == subject), events_path.parent)
    files = sorted(subject_dir.rglob(f"{subject}_*{task}*_events.tsv"))
    return files if events_path.resolve() in [f.resolve() for f in files] else [events_path] + files


def ds006768_labels(events_path, window_starts, lapse_only=False, onset_fix=None):
    """labels.csv rows for one ds006768 run. See the rule at the top of this file."""
    runs = subject_event_files(events_path)
    cutoff, n_hits = slow_hit_cutoff([read_mom_events(p) for p in runs])
    print(f"  Slow-hit cutoff: mean + 1 SD of {n_hits} hit reaction times over "
          f"{len(runs)} run(s) on disk = {cutoff:.3f} s")

    events = read_mom_events(events_path)
    events["onset"] = corrected_onsets(events["onset"], onset_fix)
    reasons = mom_trial_reasons(events, cutoff, lapse_only)
    events["label"] = mom_trial_labels(reasons)

    rule = "lapse-only" if lapse_only else "default"
    counts = reasons[reasons != ""].value_counts()
    print(f"  Trials ({rule} rule): "
          + ", ".join(f"{n} {r} ({'focused' if r in FOCUSED_REASONS else 'distracted'})"
                      for r, n in counts.items()))
    print(f"  {int((reasons == '').sum())} trials get no label "
          "(other-colour dots" + (", event dots, early presses, slow hits)" if lapse_only else ")"))

    labels = window_labels(events, window_starts)
    table = pd.DataFrame({"window_start": np.round(np.asarray(window_starts, float), 3),
                          "label": labels})
    n_f, n_d = int((labels == 1).sum()), int((labels == 0).sum())
    print(f"  Windows: {n_f} focused, {n_d} distracted, {len(labels) - n_f - n_d} of "
          f"{len(labels)} with no label (under {MIN_OVERLAP_SECONDS:g} s of a labelled trial)")
    return table.dropna().astype({"label": int}).reset_index(drop=True)


# Dataset ID -> labels function(events_path, window_starts, lapse_only, onset_fix).
# pipeline/first_run.py looks the dataset up here. Add new datasets the same way.
LABEL_MAKERS = {
    "ds006768": ds006768_labels,
}


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Make labels.csv from a run's events.tsv.")
    parser.add_argument("events", type=Path, help="the run's *_events.tsv")
    parser.add_argument("--out", type=Path, default=Path("labels.csv"),
                        help="output file (default: labels.csv)")
    parser.add_argument("--table", type=Path,
                        help="band power table: label exactly its windows")
    parser.add_argument("--duration", type=float,
                        help="recording length in seconds (default: end of the last trial)")
    parser.add_argument("--lapse-only", action="store_true",
                        help="only missed/late targets distracted, fast hits focused")
    parser.add_argument("--dataset", default="ds006768", choices=sorted(LABEL_MAKERS),
                        help="whose rule to use (default: ds006768)")
    args = parser.parse_args()

    if args.table:
        starts = np.sort(pd.read_csv(args.table)["window_start"].unique())
    else:
        if args.duration is None:
            events = pd.read_csv(args.events, sep="\t", na_values=["n/a"])
            args.duration = float((events["onset"] + events["duration"]).max())
            print(f"  No --duration or --table: labelling windows up to the last trial "
                  f"({args.duration:.1f} s)")
        starts = window_grid(args.duration)

    labels = LABEL_MAKERS[args.dataset](args.events, starts, lapse_only=args.lapse_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.out, index=False)
    print(f"Saved {len(labels)} labelled windows -> {args.out}")


if __name__ == "__main__":
    main()

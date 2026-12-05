"""Build ROAMM reading labels and score the corresponding band power table."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from detection.focus_detector import evaluate, load_labels, load_table, to_features
from signal_processing.clean_eeg import WINDOW_SECONDS


def make_labels_from_events(band_power_path, events_path):
    """Label complete reading windows using the ROAMM event intervals."""
    starts = pd.read_csv(band_power_path, usecols=["window_start"])["window_start"]
    starts = np.unique(starts.to_numpy(dtype=float))
    if not np.isfinite(starts).all() or (starts < 0).any():
        raise ValueError("Band power window starts must be finite, nonnegative seconds.")

    events = pd.read_csv(events_path, sep="\t", usecols=["onset", "duration", "trial_type"])
    is_page = events["trial_type"].str.fullmatch(r"page_num_\d+", na=False)
    is_wandering = events["trial_type"].eq("mind_wandering")
    if not is_page.any():
        raise ValueError("No ROAMM page_num_* events found. Use the TSV in the run's beh folder.")
    intervals = events.loc[is_page | is_wandering].copy()
    intervals[["onset", "duration"]] = intervals[["onset", "duration"]].astype(float)
    if not np.isfinite(intervals[["onset", "duration"]]).to_numpy().all():
        raise ValueError("ROAMM page and mind-wandering intervals must have finite timing.")
    if (intervals["onset"] < 0).any() or (intervals["duration"] <= 0).any():
        raise ValueError("ROAMM intervals require nonnegative onsets and positive durations.")

    ends = starts + WINDOW_SECONDS
    within_page = np.zeros(len(starts), dtype=bool)
    within_wandering = np.zeros(len(starts), dtype=bool)
    overlaps_wandering = np.zeros(len(starts), dtype=bool)
    for onset, duration, trial_type in intervals[["onset", "duration", "trial_type"]].itertuples(index=False, name=None):
        end = onset + duration
        within_event = (starts >= onset) & (ends <= end)
        if trial_type == "mind_wandering":
            within_wandering |= within_event
            overlaps_wandering |= (starts < end) & (ends > onset)
        else:
            within_page |= within_event

    # Treat reading outside reported spans as an on-task proxy. Drop windows
    # that straddle page boundaries or only partly overlap mind-wandering.
    keep = within_page & (within_wandering | ~overlaps_wandering)
    if not keep.any():
        raise ValueError("No complete band power windows matched ROAMM reading intervals.")
    return pd.DataFrame({"window_start": starts[keep], "label": (~within_wandering[keep]).astype(int)})


def write_labels(args):
    parser = argparse.ArgumentParser(
        prog="python -m detection.focus_detector_roamm make-labels",
        description="Make labels.csv for one ROAMM reading run.",
    )
    parser.add_argument("band_power", type=Path, help="band_power_table.csv for the recording")
    parser.add_argument("events", type=Path, help="matching ROAMM events.tsv from the run's beh folder")
    parser.add_argument("--output", type=Path, help="defaults to labels.csv beside the band power table")
    options = parser.parse_args(args)
    output = options.output or options.band_power.with_name("labels.csv")
    if output.resolve() in {options.band_power.resolve(), options.events.resolve()}:
        parser.error("--output must differ from all input files")
    try:
        labels = make_labels_from_events(options.band_power, options.events)
        labels.to_csv(output, index=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    focused = int(labels["label"].sum())
    print(f"Saved {len(labels)} labels to {output} ({focused} focused, {len(labels) - focused} distracted)")

def main():
    if sys.argv[1:2] == ["make-labels"]:
        write_labels(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band_power")
    parser.add_argument("labels")
    args = parser.parse_args()
    X, y = load_labels(args.labels, to_features(load_table(args.band_power)))
    evaluate(X, y)


if __name__ == "__main__":
    main()

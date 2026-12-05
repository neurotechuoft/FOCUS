"""Extract a 60-second EEG example per eligible ATTLAPSE thought probe."""

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from signal_processing.extract_spectrum import WINDOW_SECONDS, bucket_power, eeg_channels


BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "low_gamma": (30, 45)}
HISTORY_WINDOWS = 60 // WINDOW_SECONDS
MIN_BASELINE_WINDOWS = 5
STIMULUS_CODES = {"stimulus_go": 1, "stimulus_no_go": 2}


def read_probes(recording, behavior_path):
    stem = recording.stem.removesuffix("_eeg")
    events = pd.read_csv(recording.with_name(stem + "_events.tsv"), sep="\t")
    behavior = pd.read_csv(behavior_path, sep="\t").sort_values("trial_number")
    stimuli = events[events.trial_type.isin(STIMULUS_CODES)].sort_values("onset")
    eeg_codes = stimuli.trial_type.map(STIMULUS_CODES).to_numpy()
    behavior_codes = behavior.trial_type.to_numpy()
    trial_times = stimuli.onset.to_numpy()
    start = np.sort(events.loc[events.trial_type.eq("start_probe"), "onset"].to_numpy())
    end = np.sort(events.loc[events.trial_type.eq("end_probe"), "onset"].to_numpy())
    if (not len(start) or len(start) != len(end) or not np.isfinite(np.r_[start, end]).all()
            or (start >= end).any() or (end[:-1] >= start[1:]).any()):
        raise ValueError("Could not pair start_probe and end_probe events")
    after = np.searchsorted(trial_times, start, side="right")
    scores = behavior.att_state_score.to_numpy(dtype=float)
    rated = np.flatnonzero(np.isfinite(scores) & (scores != 0))
    if np.array_equal(eeg_codes, behavior_codes):
        if after[-1] >= len(scores) or not np.isin(rated, after).all():
            raise ValueError("Behavioral ratings do not match the EEG probe rows")
        probe_scores = scores[after]
    else:
        # Some exports omit one trial from either the EEG events or behavior.
        # Accept ordinal probe matching only when the streams agree after that
        # one deletion and every rated row is within one trial of its marker.
        shorter, longer = sorted((eeg_codes, behavior_codes), key=len)
        aligned = (len(longer) == len(shorter) + 1
                   and any(np.array_equal(np.delete(longer, i), shorter) for i in range(len(longer))))
        if not aligned or len(rated) != len(start) or (np.abs(rated - after) > 1).any():
            raise ValueError("Could not reconcile EEG stimulus events and behavioral trial rows")
        probe_scores = scores[rated]
    first_trial = trial_times[np.searchsorted(trial_times, np.r_[0, end[:-1]], side="left")]
    return first_trial, start, probe_scores


def extract_subject(recording, behavior_path, channels=None):
    raw = mne.io.read_raw_brainvision(recording, preload=False, verbose="error")
    available = eeg_channels(raw, recording)
    if channels is None:
        channels = available
    if not channels or set(channels) != set(available) or len(channels) != len(available):
        raise ValueError("The EEG channel set differs across recordings")
    hz = raw.info["sfreq"]
    size = round(WINDOW_SECONDS * hz)
    if hz < 90 or size != WINDOW_SECONDS * hz:
        raise ValueError("Expected an integral two-second window and Nyquist of at least 45 Hz")
    first_trials, onsets, scores = read_probes(recording, behavior_path)
    baseline_sum = np.zeros((len(channels), len(BANDS)), dtype=np.float64)
    baseline_count = 0
    rows = []
    skipped = {"short_task_block": 0, "missing_report": 0, "short_baseline": 0}
    for probe, (first_trial, onset, score) in enumerate(zip(first_trials, onsets, scores), 1):
        stop = int(np.floor(onset * hz + 1e-7))
        first = int(np.ceil(first_trial * hz - 1e-7))
        windows = (stop - first) // size
        if windows <= 0 or stop > raw.n_times:
            raise ValueError(f"Probe {probe} falls outside the task EEG")
        # Align the last sample window to probe onset and exclude the question itself.
        eeg = raw.get_data(picks=channels, start=stop - size * windows, stop=stop)
        segments = eeg.reshape(len(channels), windows, size).transpose(1, 0, 2)
        buckets = bucket_power(segments * 1e6, hz, 45)
        power = np.stack([buckets[..., low:high].sum(axis=-1)
                          for low, high in BANDS.values()], axis=-1)
        log_power = np.log10(np.maximum(power, 1e-12))
        if not np.isfinite(log_power).all():
            raise ValueError(f"Non-finite band power before probe {probe}")
        if len(log_power) >= HISTORY_WINDOWS:
            earlier = log_power[:-HISTORY_WINDOWS]
            count = baseline_count + len(earlier)
            if not np.isfinite(score) or score == 0:
                skipped["missing_report"] += 1
            elif count < MIN_BASELINE_WINDOWS:
                skipped["short_baseline"] += 1
            else:
                mean = (baseline_sum + earlier.sum(axis=0, dtype=np.float64)) / count
                report = "on_task" if score < 43 else "deliberate" if score <= 52 else "spontaneous"
                features = (log_power[-HISTORY_WINDOWS:] - mean).astype(np.float32)
                rows.append((probe, onset, (stop - HISTORY_WINDOWS * size) / hz, stop / hz,
                             score, report, features))
        else:
            skipped["short_task_block"] += 1
        baseline_sum += log_power.sum(axis=0, dtype=np.float64)
        baseline_count += len(log_power)
    return channels, rows, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bids", type=Path, help="Extracted ATTLAPSE BIDS directory")
    parser.add_argument("output", type=Path, help="Destination .npz file")
    parser.add_argument("--subjects", nargs="+", help="Subset of subject IDs for a smoke test")
    args = parser.parse_args()
    source = args.bids / "sourcedata"
    subjects = args.subjects or sorted(path.name for path in source.glob("sub-*") if path.is_dir())
    if not subjects or len(set(subjects)) != len(subjects):
        parser.error("Specify a nonempty list of distinct subjects")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    channels, all_rows = None, []
    try:
        for subject in subjects:
            stem = f"{subject}_task-sart"
            try:
                channels, rows, skipped = extract_subject(
                    source / subject / "eeg" / f"{stem}_eeg.vhdr",
                    source / subject / "beh" / f"{stem}_beh.tsv",
                    channels,
                )
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(f"{subject}: {error}") from error
            all_rows.extend((subject, *row) for row in rows)
            print(f"{subject}: {len(rows)} usable probes, skipped {skipped}", flush=True)
        if not all_rows:
            raise ValueError("No eligible probe sequences")
        participant, probe, onset, start, end, score, report, features = zip(*all_rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, features=np.stack(features), channels=channels, bands=list(BANDS),
                                participant=participant, probe=probe, onset=onset, start=start, end=end,
                                score=score, report=report, label=np.asarray(report) != "on_task",
                                window_seconds=WINDOW_SECONDS)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Saved {len(all_rows)} probes from {len(set(participant))} subjects to {args.output}")


if __name__ == "__main__":
    main()

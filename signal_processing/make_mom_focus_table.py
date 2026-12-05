"""Build a focus_detector.py band-power table and labels for one MOM run."""

import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from signal_processing.clean_eeg import BANDS, TABLE_COLUMNS, WINDOW_SECONDS
from signal_processing.extract_mom_sequences import ELECTRODES, LEAD_SECONDS
from signal_processing.extract_spectrum import bucket_power


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    events = pd.read_csv(args.events, sep="\t").sort_values("onset")
    targets = events.loc[events["trial_type"].eq("target") & events["outcome"].isin(["hit", "miss"])]
    cutoffs = targets["onset"] + targets["critical_time"] - LEAD_SECONDS
    if not np.isfinite(cutoffs).all():
        parser.error("Target onset and critical time must be finite.")

    with mne.io.read_raw_edf(args.recording, verbose="error") as raw:
        rate = raw.info["sfreq"]
        size = round(WINDOW_SECONDS * rate)
        stops = np.floor(cutoffs.to_numpy() * rate).astype(int)
        keep = (stops >= size) & (stops <= raw.n_times)
        starts = stops[keep] - size
        labels = targets.loc[keep, "outcome"].eq("hit").to_numpy(dtype=int)
        if len(np.unique(labels)) != 2 or len(np.unique(starts)) != len(starts):
            parser.error("Expected both outcomes and a distinct EEG window for each retained target.")
        names = {name.strip().lower(): name for name in raw.ch_names}
        eeg = raw.get_data(picks=[names[name.lower()] for name in ELECTRODES]) * 1e6

    windows = np.stack([eeg[:, start:start + size] for start in starts])
    buckets = bucket_power(windows, rate, max(high for _, high in BANDS.values()))
    power = {band: buckets[..., low:high].mean(axis=-1).ravel() for band, (low, high) in BANDS.items()}
    if not np.isfinite(list(power.values())).all() or np.min(list(power.values())) <= 0:
        parser.error("Band powers must be finite and positive for the detector's log and ratio features.")
    starts_seconds = starts / rate
    table = pd.DataFrame({"window_start": np.repeat(starts_seconds, len(ELECTRODES)),
                          "channel": np.tile(ELECTRODES, len(starts)), **power}, columns=TABLE_COLUMNS)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "band_power_table.csv", index=False)
    pd.DataFrame({"window_start": starts_seconds, "label": labels}).to_csv(args.output / "labels.csv", index=False)
    print(f"Saved {len(table)} band-power rows and {len(labels)} labels "
          f"({labels.sum()} hits, {(labels == 0).sum()} misses) to {args.output}")


if __name__ == "__main__":
    main()

"""Extract pre-target EEG for MOM hits and misses using the NEMAR manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import urlopen

import mne
import numpy as np
import pandas as pd

from signal_processing.extract_probe_sequences import BANDS
from signal_processing.extract_spectrum import WINDOW_SECONDS, bucket_power


ELECTRODES = ("F3", "F4", "Fz", "Cz", "P3", "P4", "O1", "O2")
HISTORY_SECONDS = 10
LEAD_SECONDS = 0.2
MANIFEST = "https://data.nemar.org/on006768/v1.0.0/manifest.json"
RECORDING = re.compile(r"(sub-\d+)/eeg/\1_task-MOM_run-(\d+)_eeg\.edf")


def download(entry, destination):
    """Stream and verify one file. Return bytes only for the small event TSV."""
    for attempt in range(3):
        try:
            algo = entry["checksum_algorithm"]
            digest = hashlib.sha1() if algo == "git" else hashlib.sha256()
            if algo == "git":
                digest.update(f"blob {entry['size']}\0".encode())
            with urlopen(entry["url"], timeout=45) as response:
                stream = BytesIO() if destination is None else destination.open("wb")
                with stream:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        digest.update(chunk)
                    if stream.tell() != entry["size"] or digest.hexdigest() != entry["checksum"]:
                        raise OSError(f"Size or checksum mismatch for {entry['path']}")
                    return stream.getvalue() if destination is None else None
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def extract(recording, events):
    events = events.sort_values("onset")
    targets = events.loc[events["trial_type"].eq("target")
                         & events["outcome"].isin(["hit", "miss"])].copy()
    targets["critical"] = targets["onset"] + targets["critical_time"]
    targets["cutoff"] = targets["critical"] - LEAD_SECONDS
    raw = mne.io.read_raw_edf(recording, preload=False, verbose="error")
    try:
        rate = raw.info["sfreq"]
        size = round(WINDOW_SECONDS * rate)
        windows = HISTORY_SECONDS // WINDOW_SECONDS
        names = {name.strip().lower(): name for name in raw.ch_names}
        eeg = raw.get_data(picks=[names[name.lower()] for name in ELECTRODES]) * 1e6
    finally:
        raw.close()
    stops = np.floor(targets["cutoff"].to_numpy() * rate).astype(int)
    keep = (stops >= size * windows) & (stops <= eeg.shape[-1])
    if not keep.any():
        raise ValueError(f"No targets have a complete history in {recording.name}")
    targets = targets.loc[keep].reset_index(drop=True)
    clips = np.stack([eeg[:, stop - size * windows:stop] for stop in stops[keep]])
    segments = clips.reshape(-1, len(ELECTRODES), windows, size).transpose(0, 2, 1, 3)
    buckets = bucket_power(segments, rate, max(high for _, high in BANDS.values()))
    band_power = np.stack([buckets[..., low:high].sum(axis=-1)
                           for low, high in BANDS.values()], axis=-1)
    features = np.log10(np.maximum(band_power, 1e-12))
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite EEG features in {recording.name}")

    # An earlier target's outcome is available once its response window closes.
    ends = targets["onset"].to_numpy() + targets["duration"].to_numpy()
    labels = targets["outcome"].eq("miss").to_numpy(dtype=np.uint8)
    recent_misses = []
    for t in targets["cutoff"]:
        past = np.flatnonzero(ends <= t)[-5:]
        recent_misses.append(labels[past].mean() if len(past) else np.nan)
    return dict(features=features, labels=labels, onset=targets["onset"].to_numpy(),
                critical=targets["critical"].to_numpy(), cutoff=targets["cutoff"].to_numpy(),
                critical_time=targets["critical_time"].to_numpy(),
                colour=targets["colour"].to_numpy(dtype=str),
                direction=targets["direction_of_approach"].to_numpy(dtype=str),
                recent_miss_rate=np.asarray(recent_misses))


def prepare_pair(output, entry, events):
    match = RECORDING.fullmatch(entry["path"])
    participant, run = match.groups()
    destination = output / f"{participant}_run-{run}.npz"
    if destination.is_file():
        return destination.name
    table = pd.read_csv(BytesIO(download(events, None)), sep="\t")
    # Keep only one raw recording per worker on disk; retain the compact features.
    with TemporaryDirectory(dir=output) as scratch:
        recording = Path(scratch) / Path(entry["path"]).name
        download(entry, recording)
        features = extract(recording, table)
    partial = destination.with_suffix(".part")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **features)
    partial.replace(destination)
    return f"{destination.name}: {len(features['labels'])} targets, {features['labels'].sum()} misses"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, help="Optional local copy of the pinned NEMAR manifest")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.manifest:
        entries = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    else:
        with urlopen(MANIFEST, timeout=30) as response:
            entries = json.load(response)
    by_path = {entry["path"]: entry for entry in entries}
    pairs = [(entry, by_path[entry["path"].removesuffix("_eeg.edf") + "_events.tsv"])
             for entry in entries if RECORDING.fullmatch(entry["path"])]
    if not pairs:
        raise ValueError("No matching MOM runs in the manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(prepare_pair, args.output, eeg, events): eeg["path"]
                   for eeg, events in pairs}
        for index, job in enumerate(as_completed(pending), 1):
            try:
                print(f"{index}/{len(pairs)} {job.result()}", flush=True)
            except Exception as exc:
                failures.append(f"{pending[job]}: {exc}")
                print(f"{index}/{len(pairs)} {failures[-1]}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} runs failed. Rerun to retry unfinished runs.")


if __name__ == "__main__":
    main()

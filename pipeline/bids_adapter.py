"""
Project FOCUS · Pipeline · get a BIDS recording ready for clean_eeg.py

OpenNeuro recordings come in BIDS layout: the EEG file plus small "sidecar"
files that say how it was recorded. clean_eeg.py only sees the EEG file, so
this fills in what it can't know on its own, then saves a .fif copy for it:

  - power-line frequency, from the *_eeg.json sidecar (PowerLineFrequency).
    ds006768 was recorded in Australia at 50 Hz; without this the notch
    would default to Canada's 60 Hz.
  - channel types: channels.tsv if the dataset has one, otherwise by name.
    Mastoid/ear channels (M1, M2, A1, A2), EOG, ECG and EMG are not scalp
    EEG, and the trigger channel is not EEG at all. clean_eeg.py keeps only
    "eeg" channels, so these drop out there.
  - electrode positions (standard_1005), so the ICA component plot works.
  - a check that events.tsv lines up with the Trigger channel in the EEG:
    the median and largest gap between each event and its trigger pulse.
    If they're off by more than 10 ms, it measures the offset (a fixed
    delay plus a steady drift) so the labels can be moved onto the EEG clock.

Used by pipeline/first_run.py. To run it on its own:

    python pipeline/bids_adapter.py path/to/sub-24_task-MOM_run-04_eeg.edf --out prepared_eeg.fif
"""

import argparse
import json
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ALIGN_TOLERANCE_S = 0.010  # events within 10 ms of their trigger count as lined up
MATCH_WINDOW_S = 0.2       # a trigger further than this from an event isn't its trigger

# BIDS channels.tsv type -> MNE channel type
BIDS_TO_MNE = {
    "EEG": "eeg", "EOG": "eog", "HEOG": "eog", "VEOG": "eog", "ECG": "ecg", "EMG": "emg",
    "TRIG": "stim", "MISC": "misc", "REF": "misc", "RESP": "resp", "GSR": "gsr",
}
NOT_SCALP = re.compile(r"^(M|A)[12]$|^MASTOID", re.IGNORECASE)  # mastoids and ear lobes
NAME_TYPES = [  # (name starts with, MNE type)
    (("HEOG", "VEOG", "EOG"), "eog"), (("ECG", "EKG"), "ecg"), (("EMG",), "emg"),
    (("TRIG", "STATUS", "STI"), "stim"),
]


# ---------------------------------------------------------------------------
# BIDS files
# ---------------------------------------------------------------------------
def dataset_root(path):
    """The BIDS dataset folder: the nearest parent with dataset_description.json."""
    for folder in Path(path).resolve().parents:
        if (folder / "dataset_description.json").exists():
            return folder
    return None


def bids_entities(name):
    """{"sub": "24", "task": "MOM", "run": "04"} from "sub-24_task-MOM_run-04_eeg.edf"."""
    return dict(re.findall(r"([a-zA-Z]+)-([a-zA-Z0-9]+)(?=_)", name))


def sidecar_files(recording, pattern, root=None):
    """Sidecar files that apply to this recording, most general first.

    BIDS lets a file at the top (task-MOM_eeg.json) apply to every recording
    of that task, and a file next to the recording override it. A sidecar
    applies if every entity in its name (task, run, ...) matches the recording.
    """
    recording = Path(recording).resolve()
    root = Path(root).resolve() if root else (dataset_root(recording) or recording.parent)
    wanted = bids_entities(recording.name)
    folders = [root]
    try:
        for part in recording.parent.relative_to(root).parts:
            folders.append(folders[-1] / part)
    except ValueError:  # the recording isn't inside root
        folders = [recording.parent]
    found = []
    for depth, folder in enumerate(folders):
        for f in sorted(folder.glob(pattern)):
            ents = bids_entities(f.name)
            if all(wanted.get(k) == v for k, v in ents.items()):
                found.append((depth, len(ents), f))
    return [f for _, _, f in sorted(found)]


def read_eeg_sidecar(recording, root=None):
    """All *_eeg.json settings for this recording, merged (closest file wins)."""
    merged = {}
    for f in sidecar_files(recording, "*_eeg.json", root):
        merged.update(json.loads(f.read_text(encoding="utf-8")))
    return merged


def events_file(recording):
    """The recording's events.tsv (same name, _events.tsv instead of _eeg.edf)."""
    recording = Path(recording)
    path = recording.with_name(recording.name.rsplit("_", 1)[0] + "_events.tsv")
    return path if path.exists() else None


# ---------------------------------------------------------------------------
# Fixing up the recording
# ---------------------------------------------------------------------------
def read_recording(path):
    path = Path(path)
    if path.suffix.lower() == ".edf":
        # MNE's EDF reader turns a trigger stored as a tiny analog signal
        # into all zeros when it treats it as a stim channel (ds006768 does
        # this), so read every channel as data and set the types ourselves.
        return mne.io.read_raw_edf(path, preload=True, stim_channel=None, verbose="error")
    return mne.io.read_raw(path, preload=True, verbose="error")


def set_channel_types(raw, recording, root=None, reference=None):
    """Mark non-scalp channels so clean_eeg's pick("eeg") drops them."""
    changes = {}
    tsvs = sidecar_files(recording, "*_channels.tsv", root)
    if tsvs:
        channels = pd.read_csv(tsvs[-1], sep="\t")
        for name, kind in zip(channels["name"], channels["type"].astype(str).str.upper()):
            if name in raw.ch_names and kind in BIDS_TO_MNE:
                changes[name] = BIDS_TO_MNE[kind]
    else:
        for name in raw.ch_names:
            upper = name.upper()
            if NOT_SCALP.match(upper) or (reference and upper == str(reference).upper()):
                changes[name] = "misc"
            for prefixes, kind in NAME_TYPES:
                if upper.startswith(prefixes):
                    changes[name] = kind
    current = dict(zip(raw.ch_names, raw.get_channel_types()))
    changes = {ch: kind for ch, kind in changes.items() if current[ch] != kind}
    if changes:
        raw.set_channel_types(changes, on_unit_change="ignore", verbose="error")
    return changes


def trigger_times(raw):
    """Start time (s) of every trigger pulse, or None if there's no trigger channel."""
    stim = [ch for ch, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "stim"]
    if not stim:
        return None
    sfreq = raw.info["sfreq"]
    x = raw.get_data(picks=[stim[0]])[0]
    values = np.unique(x)
    if len(values) <= 256 and np.allclose(values, np.round(values)):
        # A normal digital trigger channel: integer codes
        events = mne.find_events(raw, stim_channel=stim[0], shortest_event=1,
                                 initial_event=True, verbose="error")
        return (events[:, 0] - raw.first_samp) / sfreq
    # An analog trigger (ds006768: short pulses on a tiny scale): find where
    # it rises above half the pulse height
    base, top = np.median(x), np.percentile(x, 99.5)
    if top <= base:
        return np.array([])
    z = (x - base) / (top - base)
    above = z > 0.5
    rises = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    # A real pulse stays up for ~10 ms; this skips one-sample spikes and the
    # amplifier's start-up junk
    hold = max(int(0.010 * sfreq), 1)
    rises = [i for i in rises if 0.5 < np.median(z[i:i + hold]) < 2]
    times = np.array(rises, dtype=float) / sfreq
    if len(times):
        times = times[np.r_[True, np.diff(times) > 0.05]]
    return times


def check_event_alignment(onsets, triggers, tolerance=ALIGN_TOLERANCE_S):
    """Compare events.tsv onsets with the trigger pulses in the EEG.

    Returns a dict with the median and largest offset (trigger minus event,
    in ms), whether they line up within `tolerance`, and, if not, the
    correction onset_fix = (offset_s, drift) for eeg_time = onset + offset_s
    + drift * onset.
    """
    onsets = np.asarray(onsets, dtype=float)
    triggers = np.sort(np.asarray(triggers, dtype=float))
    result = {"n_events": int(len(onsets)), "n_triggers": int(len(triggers)), "onset_fix": None}
    if len(triggers) == 0 or len(onsets) == 0:
        result["status"] = "no trigger pulses found, timing not checked"
        return result
    idx = np.clip(np.searchsorted(triggers, onsets), 1, len(triggers) - 1)
    nearest = np.where(np.abs(triggers[idx - 1] - onsets) <= np.abs(triggers[idx] - onsets),
                       triggers[idx - 1], triggers[idx])
    offsets = nearest - onsets
    matched = np.abs(offsets) <= MATCH_WINDOW_S
    result["n_matched"] = int(matched.sum())
    if matched.sum() < 3:
        result["status"] = "events and triggers don't match up at all, timing not checked"
        return result
    off = offsets[matched]
    result.update(median_ms=float(np.median(off) * 1000), max_ms=float(np.abs(off).max() * 1000))
    result["aligned"] = bool(np.abs(off).max() <= tolerance)
    if result["aligned"]:
        result["status"] = f"events.tsv lines up with the triggers within {tolerance * 1000:g} ms"
        return result
    # Fit offset = a + b * onset: a fixed delay plus a drift (the two
    # computers' clocks run at slightly different speeds)
    drift, offset_s = np.polyfit(onsets[matched], off, 1)
    residual = off - (offset_s + drift * onsets[matched])
    result.update(onset_fix=(float(offset_s), float(drift)),
                  drift_ms_per_min=float(drift * 60_000),
                  residual_max_ms=float(np.abs(residual).max() * 1000))
    result["status"] = (f"events.tsv is off by up to {result['max_ms']:.1f} ms; corrected with "
                        f"{offset_s * 1000:+.1f} ms + {drift * 60_000:.2f} ms per minute, after "
                        f"which the largest gap is {result['residual_max_ms']:.1f} ms")
    return result


def prepare_recording(recording, out_fif, root=None):
    """Read a BIDS recording, fix it up, save it as .fif. Returns an info dict."""
    recording = Path(recording)
    root = root or dataset_root(recording)
    print(f"Preparing {recording.name}")
    sidecar = read_eeg_sidecar(recording, root)
    raw = read_recording(recording)
    sfreq = raw.info["sfreq"]

    changes = set_channel_types(raw, recording, root, sidecar.get("EEGReference"))
    if changes:
        print("  channel types: " + ", ".join(f"{ch} -> {k}" for ch, k in changes.items()))

    line = sidecar.get("PowerLineFrequency")
    if isinstance(line, (int, float)) and line > 0:
        raw.info["line_freq"] = float(line)
        print(f"  power line: {line:g} Hz (from the _eeg.json sidecar)")
    else:
        print("  power line: not in the sidecar, clean_eeg.py will use --line-freq or 60 Hz")

    raw.set_montage("standard_1005", match_case=False, on_missing="ignore", verbose="error")
    eeg = mne.pick_types(raw.info, eeg=True)
    no_pos = [raw.ch_names[i] for i in eeg
              if not np.isfinite(raw.info["chs"][i]["loc"][:3]).all()
              or not np.any(raw.info["chs"][i]["loc"][:3])]
    print(f"  {len(eeg)} EEG channels, {sfreq:g} Hz, {raw.n_times / sfreq:.0f} s"
          + (f"; no standard position for {', '.join(no_pos)}" if no_pos else
             "; all have standard_1005 positions"))

    alignment = None
    events_path = events_file(recording)
    triggers = trigger_times(raw)
    if events_path is not None and triggers is not None:
        onsets = pd.read_csv(events_path, sep="\t", na_values=["n/a"])["onset"]
        alignment = check_event_alignment(onsets, triggers)
        if "median_ms" in alignment:
            print(f"  timing: {alignment['n_events']} events, {alignment['n_triggers']} trigger "
                  f"pulses, {alignment['n_matched']} matched; trigger minus event: median "
                  f"{alignment['median_ms']:+.1f} ms, largest {alignment['max_ms']:.1f} ms")
        print(f"  timing: {alignment['status']}")
    elif events_path is None:
        print("  timing: no events.tsv next to the recording")
    else:
        print("  timing: no trigger channel, events.tsv timing not checked")

    out_fif = Path(out_fif)
    out_fif.parent.mkdir(parents=True, exist_ok=True)
    raw.save(out_fif, overwrite=True, verbose="error")
    print(f"  saved -> {out_fif}")
    return {
        "recording": recording.name,
        "events": events_path.name if events_path else None,
        "duration_s": raw.n_times / sfreq,
        "sfreq": sfreq,
        "line_freq": raw.info["line_freq"],
        "n_eeg": len(eeg),
        "channel_types_changed": changes,
        "alignment": alignment,
    }


def main():
    parser = argparse.ArgumentParser(description="Get a BIDS EEG recording ready for clean_eeg.py")
    parser.add_argument("recording", type=Path, help="the *_eeg.edf / .bdf / .set / .vhdr file")
    parser.add_argument("--out", type=Path, required=True, help="where to save the .fif copy")
    parser.add_argument("--bids-root", type=Path, help="dataset folder (default: found automatically)")
    args = parser.parse_args()
    info = prepare_recording(args.recording, args.out, args.bids_root)
    print(json.dumps({k: v for k, v in info.items() if k != "channel_types_changed"}, indent=2))


if __name__ == "__main__":
    main()

"""Extract unlabeled 1 Hz power buckets from a BIDS EEG recording."""

import argparse
import base64
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import hann


WINDOW_SECONDS = 2


def eeg_channels(raw, recording):
    stem = recording.stem
    sidecar = recording.with_name(stem.removesuffix("_eeg") + "_channels.tsv")
    if not sidecar.is_file():
        return [raw.ch_names[index] for index in mne.pick_types(raw.info, eeg=True, exclude=[])]
    channels = pd.read_csv(sidecar, sep="\t", usecols=["name", "type"])
    return channels.loc[channels["type"].str.upper().eq("EEG"), "name"].tolist()


def bucket_power(windows_uv, sample_rate, max_hz):
    """Return integrated one-sided power in µV² for [0, 1), [1, 2), etc."""
    size = windows_uv.shape[-1]
    taper = hann(size, sym=False)
    centered = windows_uv - windows_uv.mean(axis=-1, keepdims=True)
    fft = rfft(centered * taper, axis=-1)
    # PSD normalization times the FFT frequency spacing (sample_rate / size).
    power = np.abs(fft) ** 2 / (size * np.sum(taper**2))
    power[..., 1:(-1 if size % 2 == 0 else None)] *= 2
    frequencies = rfftfreq(size, d=1 / sample_rate)
    edges = np.searchsorted(frequencies, np.arange(max_hz + 1))
    buckets = [power[..., low:high].sum(axis=-1) for low, high in zip(edges, edges[1:])]
    return np.stack(buckets, axis=-1).astype("<f4")


def extract(recording, max_hz):
    raw = mne.io.read_raw(recording, preload=False, verbose="error")
    sample_rate = raw.info["sfreq"]
    if not 1 <= max_hz <= sample_rate / 2:
        raise ValueError(f"--max-hz must be between 1 and Nyquist ({sample_rate / 2:g} Hz).")
    channels = eeg_channels(raw, recording)
    if not channels:
        raise ValueError("The recording has no channels marked as EEG.")
    missing = set(channels) - set(raw.ch_names)
    if missing:
        raise ValueError(f"BIDS channel names missing from recording: {', '.join(sorted(missing))}")
    samples = round(WINDOW_SECONDS * sample_rate)
    count = int(raw.n_times // samples)
    if not count:
        raise ValueError("The recording is shorter than one 2 second window.")

    result = np.empty((count, len(channels), max_hz), dtype="<f4")
    for first in range(0, count, 32):
        last = min(first + 32, count)
        signal = raw.get_data(picks=channels, start=first * samples, stop=last * samples)
        windows = signal.reshape(len(channels), last - first, samples).transpose(1, 0, 2)
        result[first:last] = bucket_power(windows * 1e6, sample_rate, max_hz)
    if not np.isfinite(result).all():
        raise ValueError("The recording produced non-finite power values.")
    return {
        "format": "focus-spectrum-v1",
        "recording": recording.name,
        "sampleRate": sample_rate,
        "windowSeconds": samples / sample_rate,
        "windows": count,
        "channels": channels,
        "maxHz": max_hz,
        "power": base64.b64encode(result.tobytes()).decode("ascii"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="BIDS EEG recording (use the .vhdr header for BrainVision)")
    parser.add_argument("output", type=Path, help="Destination JSON file, separate from the viewer")
    parser.add_argument("--max-hz", type=int, default=45, help="Exclusive upper edge in Hz (default: 45)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        spectra = extract(args.recording, args.max_hz)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(spectra, output, separators=(",", ":"))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Wrote {spectra['windows']} windows × {len(spectra['channels'])} channels "
          f"× {spectra['maxHz']} frequency buckets to {args.output}")


if __name__ == "__main__":
    main()

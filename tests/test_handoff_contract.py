"""The handoff between Signal Processing and Detection & ML.

Signal's clean_eeg.py writes the band power table and Detection's
focus_detector.py reads it. Different people work on the two scripts, so this
file checks the agreement between them: both sides use the same column names,
and the real scripts run one after the other on a fake recording, exactly as a
team member would run them from the command line.

If a test here fails, the table changed on one side only. Fix that before
merging, and tell the other team in the chat.

The scripts run in a temporary folder, so nothing they save (outputs/...)
ends up in the repo.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import clean_eeg as ce
import focus_detector as fd
from conftest import make_raw

REPO = Path(__file__).resolve().parents[1]
CLEAN_SCRIPT = REPO / "signal_processing" / "clean_eeg.py"
DETECT_SCRIPT = REPO / "detection" / "focus_detector.py"
CONTRACT = ["window_start", "channel", "theta", "alpha", "beta"]

# channel name: frequency of its fake rhythm, and the band it should land in
CHANNELS = {"Fz": (6, "theta"), "Cz": (10, "alpha"), "Pz": (20, "beta"), "Oz": (10, "alpha")}
SECONDS = 30.0
N_WINDOWS = 57  # (30 s - 2 s) / 0.5 s + 1


def run_script(*args, cwd):
    """Run a Python script the way a person would, and fail with its output if it crashes."""
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env,
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=600)
    assert result.returncode == 0, (
        f"{Path(str(args[0])).name} exited with {result.returncode}\n"
        f"--- stdout ---\n{result.stdout[-3000:]}\n--- stderr ---\n{result.stderr[-3000:]}")
    return result


def fake_recording(seconds=SECONDS):
    """Fake 4-channel recording with 50 Hz power-line hum on every channel."""
    names = list(CHANNELS)
    raw = make_raw([f for f, _ in CHANNELS.values()], seconds=seconds, ch_names=names)
    hum = 5e-6 * np.sin(2 * np.pi * 50 * raw.times)  # 5 uV of 50 Hz, in volts
    return raw.apply_function(lambda channel: channel + hum, picks="all")


@pytest.fixture(scope="module")
def cli_table(tmp_path_factory):
    """Save a fake recording as .fif and run clean_eeg.py on it from the command line."""
    work = tmp_path_factory.mktemp("handoff")
    fif = work / "synthetic_raw.fif"
    fake_recording().save(fif, verbose="error")
    out = work / "band_power_table.csv"
    run_script(CLEAN_SCRIPT, fif, "--out", out, "--artifact", "threshold", "--line-freq", "50",
               cwd=work)
    return work, out


def test_both_sides_use_the_same_columns():
    assert ce.TABLE_COLUMNS == fd.TABLE_COLUMNS == CONTRACT


def test_cli_table_header_is_exactly_the_contract(cli_table):
    _, out = cli_table
    header = out.read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(CONTRACT)


def test_cli_table_rows_make_sense(cli_table):
    _, out = cli_table
    table = pd.read_csv(out)

    starts = np.sort(table["window_start"].unique())
    # the threshold may drop a few windows, but not most of a clean recording
    assert 0.8 * N_WINDOWS <= len(starts) <= N_WINDOWS
    assert len(table) == len(starts) * len(CHANNELS)
    # every window start is on the 0.5 s grid, inside the recording
    assert starts.min() >= 0 and starts.max() <= SECONDS - 2
    np.testing.assert_allclose(starts * 2, np.round(starts * 2))
    # every window lists every channel once, in the recording's order
    channels_per_window = table.groupby("window_start")["channel"].apply(list)
    assert all(chs == list(CHANNELS) for chs in channels_per_window)
    # power is a real, positive number
    powers = table[["theta", "alpha", "beta"]].to_numpy()
    assert np.isfinite(powers).all() and (powers > 0).all()
    # each channel's rhythm survived cleaning and landed in the right band
    biggest = table.set_index("channel")[["theta", "alpha", "beta"]].idxmax(axis=1)
    for channel, (_, band) in CHANNELS.items():
        assert (biggest.loc[channel] == band).all(), f"{channel} should be mostly {band}"


def test_detector_runs_on_the_cli_table(cli_table):
    work, out = cli_table
    run_script(DETECT_SCRIPT, out, cwd=work)


def test_readme_command_with_default_settings(tmp_path):
    # README: "python signal_processing/clean_eeg.py path/to/your_file.edf".
    # Default settings run ICA too, which needs electrode positions to save its plot.
    raw = make_raw([5, 7, 9, 11, 13, 15, 10, 10], seconds=SECONDS,
                   ch_names=["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"])
    raw.set_montage("standard_1020")
    fif = tmp_path / "recording_raw.fif"
    raw.save(fif, verbose="error")

    run_script(CLEAN_SCRIPT, fif, cwd=tmp_path)

    out = tmp_path / "outputs" / "band_power_table.csv"
    assert out.is_file()
    assert out.read_text(encoding="utf-8").splitlines()[0] == ",".join(CONTRACT)

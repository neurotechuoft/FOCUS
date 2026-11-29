"""End-to-end tests: a synthetic recording through calibration, the session and the replay report.

The fake recording has "focused" stretches (beta-rich: big 20 Hz, small 6 Hz)
and "drifting" stretches (theta-rich: big 6 Hz, small 20 Hz), so the right
answer is known: exactly one buzz, shortly after the drifting stretch starts.
"""

import json

import mne
import numpy as np
import pandas as pd
import pytest

from realtime.acquisition import DEFAULT_MONTAGE
from realtime.interfaces import I3_COLUMNS, I4_COLUMNS, LATENCY_COLUMNS
from realtime.profile import Profile, ProfileStore
from realtime.replay import parse_args, run_replay

FS = 250
AMPS = {"F": (4.0, 6.0, 12.0), "D": (12.0, 6.0, 4.0)}  # theta 6 Hz, alpha 10 Hz, beta 20 Hz (uV)


def make_recording(blocks, seed=0):
    """blocks: [(seconds, "F" or "D"), ...] -> samples x 8 channels in uV."""
    rng = np.random.default_rng(seed)
    parts = []
    for seconds, kind in blocks:
        t = np.arange(int(seconds * FS)) / FS
        theta, alpha, beta = AMPS[kind]
        phase = rng.uniform(0, 2 * np.pi, (3, 8))
        x = (theta * np.sin(2 * np.pi * 6 * t[:, None] + phase[0])
             + alpha * np.sin(2 * np.pi * 10 * t[:, None] + phase[1])
             + beta * np.sin(2 * np.pi * 20 * t[:, None] + phase[2]))
        parts.append(x + 2.0 * rng.standard_normal(x.shape))
    return np.vstack(parts)


def save_fif(data_uv, path):
    info = mne.create_info(DEFAULT_MONTAGE, FS, ch_types="eeg")
    mne.io.RawArray(data_uv.T * 1e-6, info, verbose="error").save(path, verbose="error")
    return path


def write_labels(blocks, path, offset_s=0.0):
    """Each window gets the label of the block its centre falls in (1 = focused)."""
    edges, kinds, t = [], [], offset_s
    for seconds, kind in blocks:
        edges.append(t + seconds)
        kinds.append(kind)
        t += seconds
    starts = np.arange(offset_s, t - 2.0 + 1e-9, 0.5)
    labels = [int(kinds[np.searchsorted(edges, s + 1.0, side="right")] == "F") for s in starts]
    pd.DataFrame({"window_start": np.round(starts, 3), "label": labels}).to_csv(path, index=False)
    return path


CALIBRATION = [(10, "F"), (10, "D")] * 3                  # 60 s, both states
LIVE = [(50, "F"), (55, "D"), (15, "F")]                  # drift starts 50 s in


def test_end_to_end_session_buzzes_once_with_full_latency_row(tmp_path):
    blocks = CALIBRATION + LIVE
    path = save_fif(make_recording(blocks), tmp_path / "synthetic_raw.fif")
    labels = write_labels(blocks, tmp_path / "labels.csv")
    args = parse_args([str(path), "--calib-seconds", "60", "--labels", str(labels),
                       "--user-id", "test-user", "--sessions-dir", str(tmp_path / "sessions"),
                       "--profiles-dir", str(tmp_path / "profiles")])
    result, report = run_replay(args)

    # Exactly one buzz, decided by a window near the start of the drift (110 s).
    assert len(result.buzzes) == 1
    assert 109.0 <= result.buzzes[0]["window_start"] <= 111.0

    folder = result.folder
    assert folder.parent.name == "test-user"
    for name in ("features.csv", "scores.csv", "events.csv", "latency.csv",
                 "meta.json", "report.json", "summary.png"):
        assert (folder / name).exists(), name
    assert not (folder / "raw.fif").exists()             # raw is opt-in only

    features = pd.read_csv(folder / "features.csv")
    scores = pd.read_csv(folder / "scores.csv")
    assert list(features.columns) == I3_COLUMNS
    assert list(scores.columns) == I4_COLUMNS
    assert len(features) == 8 * len(scores) == 8 * report["windows"]
    assert set(scores["state"]) <= {"focused", "drifting", "unknown"}

    latency = pd.read_csv(folder / "latency.csv")
    assert list(latency.columns) == LATENCY_COLUMNS and len(latency) == 1
    t = latency.loc[0, ["t0", "t1", "t2", "t3", "t4", "t5"]].to_numpy(dtype=float)
    assert np.isfinite(t).all() and (np.diff(t) >= 0).all()   # t0 <= t1 <= ... <= t5
    assert 0 < latency.loc[0, "t0_t5_ms"] < 1000

    events = pd.read_csv(folder / "events.csv")
    assert {"buzz", "ack", "skip", "session"} <= set(events["event"])
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["profile"]["version"] == 1 and meta["counts"]["bus_dropped"] == 0

    lab = report["labelled"]
    assert lab["balanced_accuracy"] > 0.9
    assert lab["false_alarms"] == 0
    assert lab["stretches_buzzed"] == lab["distracted_stretches"] == 1
    assert 0 < lab["drift_to_buzz_s"]["median"] < 3.0
    assert report["latency_t1_t4_per_buzz"]["n"] == 1


def test_calibrate_on_one_file_replay_another_with_lr(tmp_path):
    cal = save_fif(make_recording(CALIBRATION * 2, seed=1), tmp_path / "run1_raw.fif")
    live = save_fif(make_recording(LIVE, seed=2), tmp_path / "run2_raw.fif")
    cal_labels = write_labels(CALIBRATION * 2, tmp_path / "run1_labels.csv")
    args = parse_args([str(live), "--calib-file", str(cal), "--calib-seconds", "0",
                       "--calib-labels", str(cal_labels), "--scorer", "lr",
                       "--user-id", "test-user", "--sessions-dir", str(tmp_path / "s"),
                       "--profiles-dir", str(tmp_path / "p")])
    result, report = run_replay(args)
    assert result.profile.scorer == "lr"
    assert (tmp_path / "p" / "test-user" / "v1" / "model.joblib").exists()
    assert result.profile.test_scores["balanced_accuracy"] > 0.9
    assert len(result.buzzes) == 1
    assert 49.0 <= result.buzzes[0]["window_start"] <= 51.0  # drift starts at 50 s


def test_profile_store_keeps_every_version(tmp_path):
    store = ProfileStore(tmp_path)
    assert store.latest("u123") is None
    first = store.save(Profile("u123", channels=["Fp1"], artifact_settings={
        "ptp_uv": {"Fp1": 90.0}, "flat_uv": {"Fp1": 1.0}, "blink_uv": {"Fp1": float("nan")}}))
    second = store.save(Profile("u123", channels=["Fp1"], threshold=0.4))
    assert (first.version, second.version) == (1, 2)
    assert store.versions("u123") == [1, 2]
    assert store.latest("u123").threshold == 0.4
    limits = store.load("u123", 1).limits()
    assert limits.ptp_uv[0] == 90.0 and np.isnan(limits.blink_uv[0])
    with pytest.raises(ValueError):
        store.save(Profile("Jane Doe"))                     # ids must be pseudonyms, no spaces


def test_gaps_are_logged_and_raw_is_saved_only_when_asked(tmp_path):
    from realtime.acquisition import ArraySource
    from realtime.calibration import calibrate
    from realtime.session import Session

    data = make_recording(CALIBRATION + [(30, "F")])
    store = ProfileStore(tmp_path / "profiles")
    cal = ArraySource(data, DEFAULT_MONTAGE)
    profile = calibrate(cal.chunks(stop_s=60), cal.ch_names, "u-gap", store=store)
    live = ArraySource(data, DEFAULT_MONTAGE, drop_chunks={700, 701})   # 70.0-70.2 s lost
    result = Session(store.load("u-gap"), live, sessions_dir=tmp_path / "sessions",
                     save_raw=True, chunk_args={"start_s": 60}).run()

    assert result.gaps == 1 and result.missing_samples == 50
    events = pd.read_csv(result.folder / "events.csv")
    assert (events["event"] == "gap").sum() == 1
    quality = result.windows.set_index("window_start")["quality"]
    assert quality[69.0] == quality[70.0] == "gap"
    raw = mne.io.read_raw(result.folder / "raw.fif", verbose="error")
    assert raw.n_times == 30 * FS - 50                         # lost samples not filled in
    assert any(d.startswith("BAD_gap") for d in raw.annotations.description)
    assert profile.version == 1


def test_realtime_pacing_keeps_up_with_the_clock():
    import time

    from realtime.acquisition import ArraySource
    source = ArraySource(np.zeros((250, 8)), DEFAULT_MONTAGE)        # 1 s of data
    start = time.perf_counter()
    chunks = list(source.chunks(realtime=True, speed=2.0))           # 2x real time
    assert 0.45 < time.perf_counter() - start < 2.0   # never early; slow CI may be late
    assert len(chunks) == 10


def test_recorder_puts_rows_on_disk_while_the_session_runs(tmp_path):
    """The dashboard's live monitor reads scores.csv during a session, so the
    recorder must flush at least once a second, not only at stop()."""
    import time

    from realtime.bus import EventBus
    from realtime.interfaces import FocusScore
    from realtime.recorder import FLUSH_SECONDS, SessionRecorder

    bus = EventBus()
    recorder = SessionRecorder(bus, tmp_path / "session")
    recorder.start()
    try:
        bus.publish("score", FocusScore(1.5, 0.8, 0.6, "focused", "u1/v1/rules"))
        deadline = time.monotonic() + 3 * FLUSH_SECONDS + 2.0     # generous for slow CI
        lines = []
        scores = tmp_path / "session" / "scores.csv"   # the recorder's thread creates it
        while time.monotonic() < deadline:
            lines = scores.read_text().splitlines() if scores.exists() else []
            if len(lines) == 2:
                break
            time.sleep(0.05)
        assert len(lines) == 2 and lines[1].startswith("1.5,0.8,")   # before stop()
    finally:
        recorder.stop()
    assert len(pd.read_csv(tmp_path / "session" / "scores.csv")) == 1


def test_replay_speed_option_paces_the_replay():
    from realtime.replay import pacing

    assert pacing(parse_args(["x.edf"])) == (False, 1.0)                 # as fast as possible
    assert pacing(parse_args(["x.edf", "--realtime"])) == (True, 1.0)    # 1x, as before
    assert pacing(parse_args(["x.edf", "--speed", "4"])) == (True, 4.0)
    assert pacing(parse_args(["x.edf", "--realtime", "--speed", "2"])) == (True, 2.0)
    with pytest.raises(SystemExit):
        pacing(parse_args(["x.edf", "--speed", "0"]))

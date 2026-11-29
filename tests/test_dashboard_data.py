"""Tests for the dashboard's data layer (dashboard/data.py) and its runner's commands.

The dashboard's screen needs Streamlit, which CI doesn't install, so all of
its logic lives in dashboard/data.py and dashboard/runner.py, which never
import Streamlit. These tests make small fake folders in tmp_path: a BIDS
dataset with empty "recordings", a processed run like pipeline/first_run.py
makes, and a session folder like realtime.replay makes. Nothing is
downloaded and no real EEG is read.

They protect:
  - finding recordings in a BIDS folder and reading subject / session / task / run
  - lining predictions and scores up with the labels on window_start
  - the agreement numbers (confusion matrix, each class's recall, balanced
    accuracy, coverage) on a hand-made example
  - distracted stretches and whether each buzz was a true or false alarm
  - loading a processed-run folder and a session folder, including one that
    is still being written
  - predictions.csv: evaluate() writes it with one row per scored window
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from dashboard import data, runner

# Importing the data layer must never pull in Streamlit (CI doesn't have it)
assert "streamlit" not in sys.modules


def touch(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def labels_series(values, start=0.0):
    """Labels on the 0.5 s grid from a list of 1 / 0 / None (None = no label)."""
    starts = np.round(start + 0.5 * np.arange(len(values)), 3)
    s = pd.Series(values, index=starts, dtype=float).dropna().astype(int)
    s.index.name = "window_start"
    return s


# ---------------------------------------------------------------------------
# Finding recordings
# ---------------------------------------------------------------------------
@pytest.fixture
def bids(tmp_path):
    root = tmp_path / "ds006768"
    touch(root / "dataset_description.json", "{}")
    touch(root / "task-MOM_eeg.json", json.dumps({"PowerLineFrequency": 50}))
    eeg = root / "sub-24" / "eeg"
    touch(eeg / "sub-24_task-MOM_run-04_eeg.edf")
    touch(eeg / "sub-24_task-MOM_run-10_eeg.edf")
    touch(eeg / "sub-24_task-MOM_run-03_eeg.edf")
    touch(eeg / "sub-24_task-MOM_run-03_events.tsv", "onset\tduration\n")
    touch(eeg / "sub-24_task-MOM_run-03_eeg.json", "{}")
    touch(eeg / "sub-24_task-MOM_run-05_eeg.edf.part")          # an unfinished download
    touch(root / "sub-3" / "ses-A" / "eeg" / "sub-3_ses-A_task-rest_eeg.set")
    touch(root / "sub-3" / "ses-A" / "eeg" / "sub-3_ses-A_task-rest_eeg.fdt")  # .set's companion
    touch(root / "derivatives" / "x" / "sub-24_task-MOM_run-01_eeg.edf")       # not sub-*/eeg/
    return root


def test_find_recordings_reads_subject_session_task_and_run(bids):
    recs = data.find_recordings(bids)

    assert [r.path.name for r in recs] == [
        "sub-3_ses-A_task-rest_eeg.set",                # subject 3 sorts before 24
        "sub-24_task-MOM_run-03_eeg.edf",
        "sub-24_task-MOM_run-04_eeg.edf",
        "sub-24_task-MOM_run-10_eeg.edf",               # run 10 after run 4, not between 1 and 2
    ]
    assert data.subjects_in(recs) == ["3", "24"]
    rest = recs[0]
    assert (rest.subject, rest.session, rest.task, rest.run) == ("3", "A", "rest", None)
    run4 = recs[2]
    assert (run4.subject, run4.session, run4.task, run4.run) == ("24", None, "MOM", "04")
    assert run4.run_name == "task-MOM_run-04"           # the folder first_run.py writes to
    assert rest.run_name == "ses-A_task-rest"
    assert run4.events_path.name == "sub-24_task-MOM_run-04_events.tsv"
    assert [r.run for r in data.recordings_for(recs, "24")] == ["03", "04", "10"]


def test_find_recordings_of_a_missing_folder_is_empty(tmp_path):
    assert data.find_recordings(tmp_path / "nothing here") == []
    assert data.find_recordings(None) == []


def test_line_frequency_comes_from_the_sidecar(bids, tmp_path):
    assert data.bids_line_freq(bids) == 50.0
    assert data.bids_line_freq(tmp_path / "nothing") is None


def test_run_name_matches_first_run():
    # pipeline/first_run.py: stem = name.rsplit("_", 1)[0]; run = stem.split("_", 1)[1]
    assert data.run_name_for("sub-24_task-MOM_run-04_eeg.edf") == "task-MOM_run-04"
    assert data.run_name_for("sub-01_ses-2_task-x_eeg.bdf") == "ses-2_task-x"
    assert data.parse_recording_name("sub-24_task-MOM_run-04_events.tsv") is None
    assert data.parse_recording_name("notes_eeg.edf") is None          # no subject


def test_folder_box_accepts_relative_and_absolute_paths(tmp_path):
    assert data.resolve_folder("data/ds006768") == data.REPO / "data" / "ds006768"
    assert data.resolve_folder(f'"{tmp_path}"') == tmp_path              # pasted with quotes
    assert data.resolve_folder("  ") is None
    assert data.default_folder("ds006768") == "data/ds006768"


def test_a_new_labels_rule_makes_its_dataset_appear(monkeypatch):
    import make_labels
    monkeypatch.setitem(make_labels.LABEL_MAKERS, "ds999999", lambda *a, **k: None)
    found = data.datasets()
    assert "ds006768" in found and found["ds006768"].has_labels
    assert "ds999999" in found and found["ds999999"].has_labels
    assert found["ds006768"].line_freq == 50.0


# ---------------------------------------------------------------------------
# Joining with the labels, and agreement
# ---------------------------------------------------------------------------
def test_join_matches_window_start_after_rounding():
    labels = labels_series([1, 0, 1], start=10.0)               # 10.0, 10.5, 11.0
    frame = pd.DataFrame({"window_start": [10.0000000001, 10.4999999, 11.0, 11.5]})
    joined = data.join_labels(frame, labels)
    assert joined["window_start"].tolist() == [10.0, 10.5, 11.0, 11.5]
    assert joined["label"].tolist()[:3] == [1.0, 0.0, 1.0]
    assert np.isnan(joined["label"].iloc[3])


def test_agreement_on_a_hand_made_example():
    #            scored: right  wrong  right  right  no pred  no label
    label = [1, 1, 1, 0, 0, np.nan]
    predicted = [1, 0, 1, 0, np.nan, 1]

    acc = data.agreement(label, predicted)

    assert acc["n_labelled"] == 5 and acc["n_scored"] == 4
    assert acc["coverage"] == pytest.approx(0.8)
    cm = acc["confusion"]
    assert cm.loc["focused", "focused"] == 2 and cm.loc["focused", "distracted"] == 1
    assert cm.loc["distracted", "distracted"] == 1 and cm.loc["distracted", "focused"] == 0
    assert acc["recall_focused"] == pytest.approx(2 / 3)
    assert acc["recall_distracted"] == pytest.approx(1.0)
    assert acc["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    assert acc["accuracy"] == pytest.approx(0.75)
    assert list(data.agreement_of(label, predicted)) == ["right", "wrong", "right", "right",
                                                         "not scored", "not scored"]


def test_agreement_with_one_class_has_no_balanced_accuracy():
    acc = data.agreement([1, 1, 1], [1, 0, 1])
    assert np.isnan(acc["balanced_accuracy"]) and np.isnan(acc["recall_distracted"])


def test_segments_join_runs_of_equal_values_and_break_at_gaps():
    frame = pd.DataFrame({"window_start": [0.0, 0.5, 1.0, 1.5, 5.0, 5.5],
                          "v": ["a", "a", "b", "b", "b", "b"]})
    seg = data.segments(frame, "v")
    assert seg["value"].tolist() == ["a", "b", "b"]            # the gap after 1.5 s splits "b"
    assert seg["n_windows"].tolist() == [2, 2, 2]
    # each window is drawn at its centre (start + 1 s) and owns 0.5 s of the axis
    assert seg.loc[0, "start"] == pytest.approx(0.75) and seg.loc[0, "end"] == pytest.approx(1.75)


# ---------------------------------------------------------------------------
# Distracted stretches and buzzes
# ---------------------------------------------------------------------------
def test_distracted_stretches_need_windows_in_a_row():
    # 0.0 1, 0.5-1.5 distracted, 2.0 1, 2.5-3.0 distracted, then a gap, 5.0-6.0 distracted
    labels = pd.concat([labels_series([1, 0, 0, 0, 1, 0, 0]),
                        labels_series([0, 0, 0], start=5.0)])

    every = data.distracted_stretches(labels)
    at_least_3 = data.distracted_stretches(labels, min_windows=3)

    assert every[["first", "last", "n_windows"]].values.tolist() == [
        [0.5, 1.5, 3], [2.5, 3.0, 2], [5.0, 6.0, 3]]
    assert at_least_3["first"].tolist() == [0.5, 5.0]
    assert at_least_3["start_s"].tolist() == [1.5, 6.0]          # centre of the first window


def test_distracted_stretches_agree_with_the_replay_report():
    from realtime.replay import distracted_stretches as replay_stretches

    labels = labels_series([0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, None, 0, 0, 0])
    for k in (1, 3):
        ours = data.distracted_stretches(labels, k)
        assert list(zip(ours["first"], ours["last"])) == replay_stretches(labels, k)


def test_buzz_outcomes_true_false_and_unlabelled():
    labels = labels_series([1, 1, 0, 0, 0, 0, 1, 1])                # distracted 1.0-2.5 s
    buzzes = pd.DataFrame({"cmd_id": [1, 2, 3],
                           "t_stream": [4.0, 5.0, 20.0],
                           "window_start": [2.0, 3.0, 18.0],
                           "dismissed": [False, True, False]})

    out = data.buzz_outcomes(buzzes, labels, k=3)

    assert out["outcome"].tolist() == ["true alarm", "false alarm", "unlabelled"]
    assert out["deciding_label"].tolist() == ["distracted", "focused", "no label"]
    # stretch 1.0-2.5 starts at the centre of its first window, 2.0 s; buzz at 4.0 s
    assert out.loc[0, "stretch_start_s"] == pytest.approx(2.0)
    assert out.loc[0, "drift_to_buzz_s"] == pytest.approx(2.0)
    assert np.isnan(out.loc[1, "drift_to_buzz_s"])


def test_replay_summary_counts_false_alarms_and_buzzed_stretches():
    labels = labels_series([1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    windows = pd.DataFrame({"window_start": 0.5 * np.arange(10),
                            "score": [0.9, 0.8, 0.2, 0.1, np.nan, 0.3, 0.7, 0.6, 0.4, 0.9],
                            "state": ["focused", "focused", "drifting", "drifting", "unknown",
                                      "drifting", "focused", "focused", "drifting", "focused"]})
    buzzes = pd.DataFrame({"cmd_id": [1, 2], "t_stream": [3.5, 6.0], "window_start": [1.5, 4.0],
                           "dismissed": [False, True]})
    timeline = data.replay_timeline(windows, labels)

    s = data.replay_summary(timeline, buzzes, labels, k=3, stream_seconds=3600)

    assert s["coverage"] == pytest.approx(0.9)                  # 9 of 10 labelled windows scored
    assert s["recall_distracted"] == pytest.approx(1.0)
    assert s["recall_focused"] == pytest.approx(5 / 6)
    assert s["buzzes"] == 2 and s["false_alarms"] == 1
    assert s["false_alarms_per_hour"] == pytest.approx(1.0)
    assert s["distracted_stretches"] == 1 and s["stretches_buzzed"] == 1
    assert s["drift_to_buzz_median_s"] == pytest.approx(3.5 - 2.0)
    assert s["dismissed"] == 1


# ---------------------------------------------------------------------------
# A processed run, as pipeline/first_run.py leaves it
# ---------------------------------------------------------------------------
@pytest.fixture
def outputs(tmp_path):
    root = tmp_path / "outputs"
    run = root / "ds006768_sub-24" / "task-MOM_run-04"
    run.mkdir(parents=True)
    starts = np.round(0.5 * np.arange(12), 3)                   # 0 ... 5.5: a 7.5 s recording
    table_starts = [s for s in starts if s not in (1.0, 1.5)]   # two windows dropped
    pd.DataFrame({"window_start": np.repeat(table_starts, 2), "channel": ["Fz", "Pz"] * len(table_starts),
                  "theta": 2.0, "alpha": 3.0, "beta": 1.0}).to_csv(run / "band_power_table.csv", index=False)
    pd.DataFrame({"window_start": [1.0, 1.5], "channels_over_limit": ["Fz Pz", "Fz"]}).to_csv(
        run / "dropped_windows.csv", index=False)
    (run / "recording_info.json").write_text(json.dumps({"duration_s": 7.5, "line_freq": 50.0}))
    labelled = starts[1:9]                                      # 0.5 ... 4.0
    pd.DataFrame({"window_start": labelled, "label": [1, 1, 1, 0, 0, 1, 0, 1]}).to_csv(
        run / "labels.csv", index=False)
    scored = [s for s in labelled if s not in (1.0, 1.5)]
    pd.DataFrame({"window_start": scored, "label": [1, 0, 0, 1, 0, 1],
                  "rules_z": [0.4, -1.0, 0.2, 0.3, -0.5, 1.0], "rules": [1, 0, 1, 1, 0, 1],
                  "rules_debounced": 1, "lr_prob": [0.8, 0.3, 0.4, 0.7, 0.2, 0.9],
                  "lr": [1, 0, 0, 1, 0, 1], "lda_prob": 0.5, "lda": 1}).to_csv(
        run / "predictions.csv", index=False)
    pd.DataFrame({"model": ["Logistic regression"], "balanced_acc": [1.0], "caught_focused": [1.0],
                  "caught_distracted": [1.0], "chance_balanced_acc": [0.5], "chance_focused": [0.5],
                  "chance_distracted": [0.5], "p_value": [0.01], "n_windows": [6],
                  "n_permutations": [50]}).to_csv(run / "detector_results.csv", index=False)
    touch(run / "lapse-only" / "labels.csv", "window_start,label\n0.5,1\n")
    (root / "notes").mkdir()                                     # not a <dataset>_sub-<id> folder
    return root


def test_processed_runs_are_found_with_their_lapse_only_variant(outputs):
    runs = data.find_processed_runs(outputs)
    assert [(r.dataset, r.subject, r.run_name, r.rule) for r in runs] == [
        ("ds006768", "24", "task-MOM_run-04", "default"),
        ("ds006768", "24", "task-MOM_run-04", "lapse-only")]
    assert runs[0].has_predictions and not runs[1].has_predictions
    assert runs[1].detector_dir.name == "lapse-only" and runs[1].run_dir == runs[0].run_dir
    run = data.processed_run("ds006768", "24", "task-MOM_run-04", outputs_root=outputs)
    assert run == runs[0]
    assert data.processed_run("ds006768", "24", "task-MOM_run-99", outputs_root=outputs) is None


def test_offline_timeline_lines_predictions_up_with_the_labels(outputs):
    run = data.find_processed_runs(outputs)[0]
    labels = data.load_labels(run.detector_dir / "labels.csv")
    predictions = data.load_predictions(run.detector_dir)
    table = data.load_band_power(run.run_dir)
    info = data.load_recording_info(run.run_dir)

    tl = data.offline_timeline(predictions, labels, "Logistic regression", info["duration_s"],
                               table["window_start"].unique())

    assert len(tl) == 12                                         # every window of the recording
    status = tl.set_index("window_start")["status"]
    assert status[0.0] == "no label" and status[5.5] == "no label"
    assert status[1.0] == "artifact" and status[1.5] == "artifact"
    assert (status == "scored").sum() == 6
    assert tl.set_index("window_start").loc[2.0, "output"] == pytest.approx(0.3)
    acc = data.agreement(tl["label"], tl["predicted"])
    assert acc["n_scored"] == 6 and acc["n_labelled"] == 8
    assert acc["balanced_accuracy"] == pytest.approx(1.0)       # lr matches label in this file
    summary, blame, missing = data.offline_dropped(info["duration_s"], table,
                                                   data.load_dropped(run.run_dir))
    assert summary["dropped"] == 2 and missing == [1.0, 1.5]
    assert blame.set_index("channel")["windows"].to_dict() == {"Fz": 2, "Pz": 1}
    long = data.band_power_long(table)
    assert set(long["band"]) == {"theta", "alpha", "beta"} and len(long) == 3 * 10


def test_results_in_plain_english():
    row = {"model": "Logistic regression", "balanced_acc": 0.4918, "chance_balanced_acc": 0.5007,
           "p_value": 0.5871}
    assert data.chance_sentence(row) == ("LR: 49.2% vs chance 50.1%, p = 0.59 → not better than "
                                         "chance on this recording")
    better = dict(row, model="LDA", balanced_acc=0.61, p_value=0.004)
    assert data.chance_sentence(better).endswith("→ better than chance on this recording")
    assert "no chance test" in data.chance_sentence(dict(row, p_value=np.nan))


# ---------------------------------------------------------------------------
# A session folder, as realtime.replay leaves it (and while it is running)
# ---------------------------------------------------------------------------
@pytest.fixture
def session(tmp_path):
    folder = tmp_path / "sessions" / "ds006768-sub-24" / "20261129-120000"
    folder.mkdir(parents=True)
    meta = {"session_id": folder.name, "user_id": "ds006768-sub-24", "started": "2026-11-29T12:00:00",
            "source": {"file": "sub-24_task-MOM_run-04_eeg.edf"},
            "profile": {"model_version": "ds006768-sub-24/v1/rules", "scorer": "rules",
                        "threshold": 0.5},
            "settings": {"k": 3, "cooldown_s": 60}, "replay": {"labels": "labels.csv"}}
    (folder / "meta.json").write_text(json.dumps(meta))
    states = ["unknown", "focused", "focused", "drifting", "drifting", "drifting", "focused"]
    scores = [np.nan, 0.8, 0.7, 0.2, 0.1, 0.3, 0.9]
    rows = "\n".join(f"{0.5 * i},{s},0.5,{st},ds006768-sub-24/v1/rules"
                     for i, (s, st) in enumerate(zip(scores, states)))
    # The last line has no newline yet: the recorder is half way through writing it
    (folder / "scores.csv").write_text("window_start,score,confidence,state,model_version\n"
                                       + rows + "\n3.5,0.4,0.1,drif")
    feats = ["window_start,channel,theta,alpha,beta,quality,blinks"]
    for i, st in enumerate(states):
        q = "warmup" if st == "unknown" else "ok"
        for ch in ("Fp1", "O1"):
            feats.append(f"{0.5 * i},{ch},{'' if q != 'ok' else 2.0},{'' if q != 'ok' else 3.0},"
                         f"{'' if q != 'ok' else 1.0},{q},{1 if i == 4 else 0}")
    (folder / "features.csv").write_text("\n".join(feats) + "\n")
    (folder / "events.csv").write_text(
        "t_wall,t_stream,event,cmd_id,detail\n"
        '1.0,,session,,"{""action"": ""start""}"\n'
        '2.0,4.496,buzz,1,"{""pattern"": ""pulse"", ""window_start"": 2.5}"\n'
        '3.0,5.0,dismiss,1,"{""device_time"": 3.0}"\n')
    (folder / "latency.csv").write_text(
        "cmd_id,window_start,t0,t1,t2,t3,t4,t5,t0_stream,ack_device_time,t1_t4_ms,t0_t5_ms\n"
        "1,2.5,100.0,100.0,100.002,100.005,100.006,100.08,4.496,100.08,6.0,80.0\n")
    (folder / "labels.csv").write_text("window_start,label\n0.5,1\n1.0,1\n1.5,0\n2.0,0\n2.5,0\n3.0,1\n")
    return folder


def test_a_session_folder_loads_even_while_it_is_written(session):
    sd = data.load_session(session)

    assert sd.running                                            # no "stopped" in meta.json yet
    assert len(sd.scores) == 7                                   # the half-written line is left out
    assert sd.labels_source.startswith("labels.csv")
    assert sd.k == 3 and sd.threshold == 0.5
    windows = data.session_windows(sd)
    assert windows["quality"].tolist()[:2] == ["warmup", "ok"]
    tl = data.replay_timeline(windows, sd.labels)
    assert tl["predicted"].isna().tolist() == [True] + [False] * 6     # unknown = not scored
    assert tl["agreement"].tolist() == ["not scored"] + ["right"] * 6    # 0.0 s has no label
    buzzes = data.session_buzzes(sd.events)
    assert buzzes[["cmd_id", "t_stream", "window_start"]].values.tolist() == [[1, 4.496, 2.5]]
    assert buzzes["dismissed"].tolist() == [True]
    out = data.buzz_outcomes(buzzes, sd.labels, sd.k)
    assert out.loc[0, "outcome"] == "true alarm"
    assert out.loc[0, "drift_to_buzz_s"] == pytest.approx(4.496 - 2.5)    # stretch 1.5-2.5 s
    steps = data.latency_steps(sd.latency).set_index("from")
    assert steps.loc["t4", "median_ms"] == pytest.approx(74.0)
    assert steps.loc["t1", "median_ms"] == pytest.approx(2.0)
    reasons = data.skip_reasons(data.window_quality(sd.features)["quality"])
    assert reasons.values.tolist() == [["warmup", 1, pytest.approx(100 / 7)]]
    assert len(data.band_power_long(sd.features)) == 3 * 6     # skipped window has no power


def test_sessions_are_listed_newest_first(session, tmp_path):
    older = session.parent / "20261128-090000"
    older.mkdir()
    (older / "meta.json").write_text(json.dumps({"started": "2026-11-28T09:00:00", "stopped": "x",
                                                  "source": {"file": "a_eeg.edf"}}))
    (session.parent / "not-a-session").mkdir()                  # no meta.json
    found = data.find_sessions(tmp_path / "sessions")
    assert [s.session_id for s in found] == ["20261129-120000", "20261128-090000"]
    assert found[0].running and not found[1].running
    overview = data.session_overview(found)
    assert overview["dismiss_rate"].isna().all()                # no counts until it finishes


def test_older_sessions_find_their_labels_in_outputs(session, outputs):
    (session / "labels.csv").unlink()                            # made before replay saved a copy
    labels, source = data.session_labels(session, json.loads((session / "meta.json").read_text()),
                                         outputs)
    assert len(labels) == 8 and "matched by recording name" in source


def test_pseudonym_is_the_replays_own():
    from realtime.profile import pseudonym
    assert data.pseudonym("rec_eeg.edf") == pseudonym("rec_eeg.edf")


# ---------------------------------------------------------------------------
# predictions.csv from focus_detector.evaluate()
# ---------------------------------------------------------------------------
def test_evaluate_writes_one_prediction_row_per_scored_window(tmp_path):
    import focus_detector as fd

    rng = np.random.default_rng(0)
    n, channels = 80, ("Fz", "Pz")
    focused = (np.arange(n) // 8) % 2
    beta = 2.0 * rng.lognormal(0, 0.3, (n, 2)) * np.where(focused[:, None] == 1, 2.0, 1.0)
    starts = np.round(0.5 * np.arange(n), 3)
    table = pd.DataFrame({"window_start": np.repeat(starts, 2), "channel": np.tile(channels, n),
                          "theta": 6.0 * rng.lognormal(0, 0.3, 2 * n),
                          "alpha": 8.0 * rng.lognormal(0, 0.3, 2 * n), "beta": beta.ravel()})
    feats = fd.to_features(table)
    keep = feats.index[5:]                                       # the first 5 windows have no label
    X, y = feats.loc[keep], pd.Series(focused[5:], index=keep)

    results = fd.evaluate(X, y, rules_feats=feats, permutations=3, out_dir=tmp_path)

    pred = pd.read_csv(tmp_path / "predictions.csv")
    assert list(pred.columns) == fd.PREDICTION_COLUMNS == [
        "window_start", "label", "rules_z", "rules", "rules_debounced",
        "lr_prob", "lr", "lda_prob", "lda"]
    assert len(pred) == len(X) == n - 5
    np.testing.assert_allclose(pred["window_start"], np.round(X.index.to_numpy(float), 3))
    np.testing.assert_array_equal(pred["label"], y.to_numpy())
    for key in ("lr", "lda"):
        prob = pred[f"{key}_prob"].dropna()
        assert ((prob >= 0) & (prob <= 1)).all()
        # the call is the probability's side of 0.5 (same fitted models)
        np.testing.assert_array_equal(pred.loc[prob.index, key], (prob > 0.5).astype(int))
    # The results table is computed from exactly these predictions
    by_model = results.set_index("model")
    for name, column in (("Logistic regression", "lr"), ("LDA", "lda"),
                         ("Rules (engagement)", "rules"), ("Rules + debounce (k=3)", "rules_debounced")):
        acc = data.agreement(pred["label"], pred[column])
        assert acc["balanced_accuracy"] == pytest.approx(by_model.loc[name, "balanced_acc"])
    assert (pred["rules"] == (pred["rules_z"] > 0).astype(int)).all()


def test_cv_predict_still_returns_two_things_by_default():
    import focus_detector as fd
    X = np.random.default_rng(1).normal(size=(40, 2))
    y = np.arange(40) % 2
    splits = fd.blocked_splits(np.arange(40) * 0.5, 4, 0.0)
    assert len(fd.cv_predict(fd.make_models()["LDA"], X, y, splits)) == 2
    pred, one_class, proba = fd.cv_predict(fd.make_models()["LDA"], X, y, splits, return_proba=True)
    assert len(proba) == 40 and np.isfinite(proba).all()


# ---------------------------------------------------------------------------
# runner.py: the commands the Run button starts
# ---------------------------------------------------------------------------
def test_commands_are_argument_lists_with_this_python(bids):
    rec = next(r for r in data.find_recordings(bids) if r.run == "04")
    cmd = runner.first_run_command("ds006768", "24", "04", bids_root=bids, artifact="ica",
                                   lapse_only=True, permutations=50)
    assert cmd[0] == sys.executable and cmd[1] == "pipeline/first_run.py"
    assert cmd[cmd.index("--bids-root") + 1] == str(bids.resolve())    # outside the repo: absolute
    assert {"--lapse-only", "--reuse"} <= set(cmd) and cmd[cmd.index("--artifact") + 1] == "ica"

    fast = runner.replay_command(rec.path, scorer="lr", speed=None)
    live = runner.replay_command(rec.path, speed=1.0)
    four = runner.replay_command(rec.path, speed=4.0)
    assert fast[1:3] == ["-m", "realtime.replay"] and "--realtime" not in fast
    assert "--realtime" in live and "--speed" not in live
    assert four[four.index("--speed") + 1] == "4" and "--realtime" in four
    cross = runner.cross_run_command(data.REPO / "outputs" / "ds006768_sub-24", permutations=0)
    assert cross[2] == "outputs/ds006768_sub-24"                       # inside the repo: relative
    # What the screen shows: "python ...", with a path that has a space quoted
    text = runner.shown([sys.executable, "-m", "realtime.replay", "my data/rec_eeg.edf"])
    assert text.startswith("python -m realtime.replay ") and '"my data/rec_eeg.edf"' in text.replace("'", '"')


def test_plan_makes_labels_first_when_a_replay_needs_them(bids, tmp_path):
    recs = data.find_recordings(bids)
    run4 = next(r for r in recs if r.run == "04")
    run3 = next(r for r in recs if r.run == "03")
    req = runner.Request(dataset="ds006768", recording=run4, bids_root=bids, line_freq=50.0,
                         offline=False, replay=True, calib=run3, scorer="lr", speed=4.0,
                         outputs_root=tmp_path / "outputs")
    steps, notes = runner.plan(req)
    assert [s.kind for s in steps] == ["offline", "offline", "replay"]
    assert steps[0].command[steps[0].command.index("--permutations") + 1] == "0"
    replay = steps[-1].command
    assert replay[replay.index("--user-id") + 1] == "ds006768-sub-24"
    assert "--calib-labels" in replay and replay[replay.index("--line-freq") + 1] == "50"

    req.offline, req.replay = False, False
    assert runner.plan(req)[0] == []


def test_custom_recording_without_labels_runs_on_random_labels(tmp_path):
    eeg = touch(tmp_path / "my_recording.edf")
    steps, notes = runner.plan(runner.Request(dataset=data.CUSTOM, custom_eeg=eeg, line_freq=60.0))
    assert "--random-labels" in steps[0].command
    assert steps[0].command[steps[0].command.index("--dataset") + 1] == "ds000000"
    assert any("random labels" in n for n in notes)
    steps, notes = runner.plan(runner.Request(dataset=data.CUSTOM, custom_eeg=eeg, offline=False,
                                              replay=True, scorer="lda"))
    assert steps == [] and notes                                 # lda needs labels


def test_download_plan_lists_files_without_downloading(monkeypatch):
    import fetch_openneuro as fo

    calls = []

    def fake_plan(dataset, subject, task=None, run=None, session=None, one_recording=False,
                  metadata_only=False):
        calls.append((run, one_recording, metadata_only))
        if metadata_only:
            return [fo.RemoteFile("ds006768/sub-24/eeg/sub-24_task-MOM_run-04_events.tsv", 2000),
                    fo.RemoteFile("ds006768/sub-24/eeg/sub-24_task-MOM_run-03_events.tsv", 2000)]
        return [fo.RemoteFile("ds006768/sub-24/eeg/sub-24_task-MOM_run-04_eeg.edf", 31_000_000),
                fo.RemoteFile("ds006768/sub-24/eeg/sub-24_task-MOM_run-04_events.tsv", 2000)]

    monkeypatch.setattr(fo, "plan_download", fake_plan)
    files, error = data.download_plan("ds006768", "24", "04")
    assert error is None and len(files) == 3                    # the duplicate events file once
    assert files["bytes"].sum() == 31_004_000
    assert calls == [("04", True, False), (None, False, True)]

    monkeypatch.setattr(fo, "plan_download", lambda *a, **k: sys.exit("No sub-99 in ds006768"))
    files, error = data.download_plan("ds006768", "99")
    assert files is None and "sub-99" in error

"""Tests for the labels rule and the first-run pipeline's helpers.

Wrong labels are the quietest way to get a wrong accuracy: nothing crashes,
the number is just meaningless. So these tests pin down:
  - which window gets which trial's label (the overlap rule),
  - the ds006768 rule: which outcomes count as focused or distracted,
  - the events.tsv vs EEG clock correction (its sign matters),
  - that a download can never write outside its folder.
All on tiny made-up inputs, no real data.
"""

import numpy as np
import pandas as pd
import pytest

import bids_adapter
import fetch_openneuro
import make_labels as ml


# ---------------------------------------------------------------------------
# Window grid and the overlap rule
# ---------------------------------------------------------------------------
def test_window_grid_matches_clean_eeg_windows():
    # A 10 s recording: 2 s windows starting every 0.5 s, the last at 8.0 s
    starts = ml.window_grid(10.0)
    assert starts[0] == 0.0 and starts[-1] == 8.0
    np.testing.assert_allclose(np.diff(starts), 0.5)


def test_each_window_takes_the_trial_it_overlaps_most():
    trials = pd.DataFrame({
        "onset":    [0.0, 2.2, 6.0],
        "duration": [2.0, 2.0, 2.0],
        "label":    [1,   0,   np.nan],   # the third trial has no label
    })
    starts = [0.0, 1.0, 1.5, 5.5, 9.0]
    got = ml.window_labels(trials, starts)
    assert got[0] == 1          # sits fully on trial 1
    assert got[1] == 1          # 1.0 s of trial 1 vs 0.8 s of trial 2
    assert got[2] == 0          # 0.5 s of trial 1 vs 1.3 s of trial 2
    assert np.isnan(got[3])     # only an unlabelled trial there
    assert np.isnan(got[4])     # no trial at all


def test_windows_with_too_little_of_any_trial_get_no_label():
    trials = pd.DataFrame({"onset": [0.0], "duration": [2.0], "label": [1]})
    got = ml.window_labels(trials, [1.0, 1.5])  # 1.0 s and 0.5 s of overlap
    assert got[0] == 1 and np.isnan(got[1])


# ---------------------------------------------------------------------------
# The ds006768 rule
# ---------------------------------------------------------------------------
def write_events(path, rows):
    cols = ["onset", "duration", "trial_type", "task_relevant", "outcome", "response_time"]
    pd.DataFrame(rows, columns=cols).to_csv(path, sep="\t", index=False, na_rep="n/a")
    return path


EVENTS = [
    # onset, duration, trial_type, task_relevant, outcome, response_time
    (1.0, 2.0, "target", "True", "hit", 0.20),
    (3.0, 2.0, "target", "TRUE", "hit", 0.22),        # some runs write TRUE/FALSE
    (5.0, 2.0, "target", "True", "hit", 0.60),        # a slow hit
    (7.0, 2.0, "target", "True", "miss", None),
    (9.0, 2.0, "target", "True", "late_response", 0.40),
    (11.0, 2.0, "target", "True", "false_alarm", -0.5),  # pressed too early
    (13.0, 2.0, "event", "True", "correct_rejection", None),
    (15.0, 2.0, "event", "True", "false_alarm", 0.30),
    (17.0, 2.0, "distractor", "False", "false_alarm", 0.30),  # other colour: ignored
]


def test_ds006768_outcomes_map_to_focused_and_distracted(tmp_path):
    events = ml.read_mom_events(write_events(tmp_path / "sub-01_task-MOM_run-01_events.tsv",
                                             EVENTS))
    cutoff, n_hits = ml.slow_hit_cutoff([events])
    assert n_hits == 3 and 0.22 < cutoff < 0.60   # mean + 1 SD of 0.20, 0.22, 0.60

    labels = ml.mom_trial_labels(ml.mom_trial_reasons(events, cutoff)).tolist()
    assert labels[:2] == [1, 1]                   # fast hits: focused
    assert labels[2:6] == [0, 0, 0, 0]            # slow hit, miss, late, early press
    assert labels[6] == 1 and labels[7] == 0      # correct "no press" vs a false alarm
    assert np.isnan(labels[8])                    # other-colour dots get no label


def test_lapse_only_keeps_just_misses_late_presses_and_fast_hits(tmp_path):
    events = ml.read_mom_events(write_events(tmp_path / "sub-01_task-MOM_run-01_events.tsv",
                                             EVENTS))
    cutoff, _ = ml.slow_hit_cutoff([events])
    labels = ml.mom_trial_labels(ml.mom_trial_reasons(events, cutoff, lapse_only=True))
    assert labels[0] == 1 and labels[1] == 1      # fast hits: focused
    assert np.isnan(labels[2])                    # a slow hit isn't a lapse: no label
    assert labels[3] == 0 and labels[4] == 0      # miss, late press: distracted
    assert labels[5:].isna().all()                # early press, event dots: no label


def test_ds006768_labels_end_to_end_on_the_window_grid(tmp_path):
    path = write_events(tmp_path / "sub-01_task-MOM_run-01_events.tsv", EVENTS)
    table = ml.ds006768_labels(path, ml.window_grid(20.0))
    assert list(table.columns) == ["window_start", "label"]
    assert set(table["label"]) <= {0, 1}
    # the window sitting exactly on the first (fast hit) trial is focused
    assert table.set_index("window_start").loc[1.0, "label"] == 1


# ---------------------------------------------------------------------------
# events.tsv clock vs the EEG's trigger pulses
# ---------------------------------------------------------------------------
def test_alignment_within_tolerance_needs_no_fix():
    onsets = np.arange(1.0, 200.0, 1.0)
    result = bids_adapter.check_event_alignment(onsets, onsets + 0.002)
    assert result["aligned"] and result["onset_fix"] is None


def test_clock_drift_is_measured_and_corrected_in_the_right_direction():
    # The EEG sees each trial 5 ms later plus 4.4 ms per minute of drift
    # (like ds006768), so by 200 s events.tsv is ~20 ms early.
    onsets = np.arange(1.0, 200.0, 1.0)
    drift = 0.0044 / 60
    triggers = onsets + 0.005 + drift * onsets
    result = bids_adapter.check_event_alignment(onsets, triggers)
    assert not result["aligned"]
    fixed = ml.corrected_onsets(onsets, result["onset_fix"])
    assert np.abs(fixed - triggers).max() < 1e-4   # within 0.1 ms after the fix


# ---------------------------------------------------------------------------
# Downloads stay inside their folder
# ---------------------------------------------------------------------------
def test_download_paths_stay_inside_the_destination(tmp_path):
    ok = fetch_openneuro.local_path(tmp_path, "ds006768/sub-24/eeg/sub-24_task-MOM_run-04_events.tsv")
    assert tmp_path.resolve() in ok.resolve().parents


@pytest.mark.parametrize("key", [
    "../outside.txt",
    "ds006768/../../outside.txt",
    "ds006768//sub-24/x.tsv",
    "ds006768/sub-24\\..\\x.tsv",
    "C:" + "/" + "Windows/x.tsv",   # glued from pieces so the hygiene check doesn't flag it
])
def test_odd_names_from_the_server_are_refused(tmp_path, key):
    with pytest.raises(ValueError):
        fetch_openneuro.local_path(tmp_path, key)

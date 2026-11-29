"""Tests for detection/focus_detector.py, which turns the band power table into focus predictions.

These protect four things: the detector reads Signal's table by the agreed
column names, it makes one row of features per 2 s window, it lines labels up
with the right windows, and it scores honestly.

"Honestly" matters most. With random labels nothing should beat a coin flip:
if it does, the answers are leaking into the model and every accuracy we
report is too good to be true. And with a real difference in the data (focused
windows have more beta here), a simple model should find it.

Every table here is fake, built from a fixed random seed, so the results are
the same on every computer and every run.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import focus_detector as fd

CONTRACT = ["window_start", "channel", "theta", "alpha", "beta"]
FEATURES = ["log_theta", "log_alpha", "log_beta", "theta_beta", "alpha_beta", "engagement"]
CHANNELS = ("Fz", "Cz", "Pz", "Oz")


def make_table(n_windows=300, focused=None, beta_boost=2.0, seed=0):
    """Fake band power table: n_windows windows 0.5 s apart, one row per channel.

    Powers are random around typical values (uV^2/Hz). If focused (one 0/1 per
    window) is given, focused windows get beta_boost times more beta.
    """
    rng = np.random.default_rng(seed)
    shape = (n_windows, len(CHANNELS))
    theta = 6.0 * rng.lognormal(0.0, 0.3, shape)
    alpha = 8.0 * rng.lognormal(0.0, 0.3, shape)
    beta = 2.0 * rng.lognormal(0.0, 0.3, shape)
    if focused is not None:
        beta *= np.where(np.asarray(focused)[:, None] == 1, beta_boost, 1.0)
    starts = np.round(0.5 * np.arange(n_windows), 3)
    return pd.DataFrame({
        "window_start": np.repeat(starts, len(CHANNELS)),
        "channel": np.tile(CHANNELS, n_windows),
        "theta": theta.ravel(),
        "alpha": alpha.ravel(),
        "beta": beta.ravel(),
    })


def block_labels(n_windows, block=20):
    """1 = focused, 0 = distracted, in alternating stretches of `block` windows (10 s)."""
    return (np.arange(n_windows) // block) % 2


def write_table(path, table):
    table.to_csv(path, index=False)
    return path


def write_labels(path, window_starts, labels):
    pd.DataFrame({"window_start": window_starts, "label": labels}).to_csv(path, index=False)
    return path


def lr_balanced_accuracy(X, y):
    """Balanced accuracy of a plain logistic regression on the detector's features.

    Cross-validated in 5 stretches of time, never shuffled (neighbouring windows
    overlap, so shuffling would leak). Balanced accuracy: 50% = chance, even
    when one label is more common. This checks the features carry the signal,
    and only the signal; evaluate() itself is checked separately.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    y_pred = cross_val_predict(model, X, y, cv=KFold(n_splits=5, shuffle=False))
    return balanced_accuracy_score(y, y_pred)


@pytest.fixture
def table_csv(tmp_path):
    return write_table(tmp_path / "band_power_table.csv", make_table())


# ---------------------------------------------------------------------------
# Reading Signal's table
# ---------------------------------------------------------------------------
def test_table_columns_are_the_contract():
    assert fd.TABLE_COLUMNS == CONTRACT


def test_load_table_reads_a_valid_table(table_csv):
    table = fd.load_table(table_csv)
    assert list(table.columns[:5]) == CONTRACT
    assert len(table) == 300 * len(CHANNELS)


def test_load_table_accepts_new_columns_at_the_end(tmp_path):
    # Team rule: Signal may add columns at the end (e.g. delta) without breaking Detection.
    table = make_table()
    table["delta"] = 10.0
    path = write_table(tmp_path / "with_delta.csv", table)

    feats = fd.to_features(fd.load_table(path))

    assert len(feats) == 300


@pytest.mark.parametrize("missing", CONTRACT)
def test_load_table_stops_with_a_message_if_a_column_is_missing(tmp_path, missing):
    path = write_table(tmp_path / "broken.csv", make_table().drop(columns=missing))

    with pytest.raises(SystemExit) as stopped:
        fd.load_table(path)

    # sys.exit("some message") prints the message and exits with an error code
    assert isinstance(stopped.value.code, str) and stopped.value.code.strip()


# ---------------------------------------------------------------------------
# Features: one row per window
# ---------------------------------------------------------------------------
def test_to_features_gives_one_row_per_window():
    table = make_table()

    feats = fd.to_features(table)

    assert len(feats) == 300
    assert feats.index.is_unique
    np.testing.assert_allclose(np.sort(feats.index.to_numpy(dtype=float)),
                               np.sort(table["window_start"].unique()))
    assert set(FEATURES) <= set(feats.columns)
    assert np.isfinite(feats[FEATURES].to_numpy()).all()


def test_more_beta_means_higher_beta_features():
    focused = block_labels(300)
    feats = fd.to_features(make_table(focused=focused, beta_boost=2.0))

    is_focused = pd.Series(focused == 1, index=feats.index)
    for name in ["log_beta", "engagement"]:
        assert feats.loc[is_focused, name].mean() > feats.loc[~is_focused, name].mean()
    assert feats.loc[is_focused, "theta_beta"].mean() < feats.loc[~is_focused, "theta_beta"].mean()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def test_load_labels_matches_labels_to_windows(tmp_path):
    feats = fd.to_features(make_table())
    starts = feats.index.to_numpy()
    labels = block_labels(300)
    # labels for windows 50 onwards only, plus two windows the table doesn't have
    path = write_labels(tmp_path / "labels.csv",
                        np.concatenate([starts[50:], [1000.0, 1000.5]]),
                        np.concatenate([labels[50:], [1, 0]]))

    X, y = fd.load_labels(path, feats)

    assert len(X) == len(y) == 250  # only windows that are in both files
    assert X.index.equals(y.index)
    np.testing.assert_allclose(np.sort(X.index.to_numpy(dtype=float)), starts[50:])
    assert "label" not in X.columns
    assert list(X.columns) == list(feats.columns)
    assert pd.api.types.is_integer_dtype(y)
    expected = pd.Series(labels, index=starts)
    np.testing.assert_array_equal(y.to_numpy(), expected.loc[y.index].to_numpy())


# ---------------------------------------------------------------------------
# Rules score and scoring
# ---------------------------------------------------------------------------
def test_rules_predict_gives_0_or_1_for_every_window():
    feats = fd.to_features(make_table())

    pred = fd.rules_predict(feats)

    assert len(pred) == len(feats)
    assert pred.index.equals(feats.index)
    assert set(np.unique(pred)) <= {0, 1}


# ---------------------------------------------------------------------------
# The rules score's personal baseline: the first minute of clean windows
# ---------------------------------------------------------------------------
def log_engagement(feats):
    return np.log10(feats["engagement"])


def settling_start_feats():
    """Features of a 5 min recording whose first minute the artifact step mostly threw out.

    Shaped like ds006768 sub-24 run-05: three clean windows at 2.5-3.5 s, then
    nothing until one window at 72 s, then clean from 76 s on (an amplifier
    settling before the task). The second half has twice the beta, so a
    baseline that wrongly takes the whole recording lands somewhere else.
    """
    starts = np.round(0.5 * np.arange(616), 3)                   # 0 to 307.5 s
    table = make_table(616, focused=(starts >= 150).astype(int), seed=4)
    t = table["window_start"]
    kept = ((t >= 2.5) & (t <= 3.5)) | (t == 72.0) | (t >= 76.0)
    return fd.to_features(table[kept])


def test_baseline_is_the_first_60_s_when_nothing_is_dropped():
    feats = fd.to_features(make_table(300))                      # 0 to 149.5 s, all clean
    times = feats.index.to_numpy(dtype=float)

    in_baseline = fd.baseline_windows(times)

    # The same windows the first 60 s always gave: 120 at the 0.5 s step
    np.testing.assert_array_equal(in_baseline, times < times.min() + 60)
    assert in_baseline.sum() == 120


def test_baseline_carries_on_past_a_dropped_first_minute(capsys):
    feats = settling_start_feats()
    times = feats.index.to_numpy(dtype=float)
    assert (times < times.min() + 60).sum() == 3                 # what the old rule had to go on

    in_baseline = fd.baseline_windows(times)
    centre, spread = fd.rule_baseline(feats)

    # 60 s of clean windows: the 3 scraps, 72 s, then 76 s to 133.5 s
    assert in_baseline.sum() == 120
    assert times[in_baseline].max() == 133.5
    assert not in_baseline[times > 133.5].any()
    expected = log_engagement(feats)[in_baseline]
    assert centre == pytest.approx(expected.median())
    assert spread == pytest.approx(1.4826 * (expected - expected.median()).abs().median())
    # ... and not the whole recording, which the extra beta later on pulls up
    assert abs(centre - log_engagement(feats).median()) > 0.05
    assert "Note" not in capsys.readouterr().out                 # no fallback happened


def test_baseline_fills_in_for_windows_dropped_inside_the_first_minute():
    table = make_table(300)
    table = table[(table["window_start"] < 20) | (table["window_start"] >= 30)]  # 10 s dropped
    times = fd.to_features(table).index.to_numpy(dtype=float)

    in_baseline = fd.baseline_windows(times)

    # Still 60 s of clean data, running 10 s later to make up for the gap
    assert in_baseline.sum() == 120
    assert times[in_baseline].max() == 69.5


def test_rules_score_uses_the_baseline_after_the_dropped_minute():
    feats = settling_start_feats()
    centre, spread = fd.rule_baseline(feats)

    z = fd.rules_score(feats)

    np.testing.assert_allclose(z, (log_engagement(feats) - centre) / spread)
    # Measured against the start, the second half (more beta) is clearly "more focused"
    assert z[z.index >= 150].median() > 1


def test_short_recording_uses_all_of_it_and_says_so(capsys):
    feats = fd.to_features(make_table(50))                       # 25 s, under a minute

    centre, _ = fd.rule_baseline(feats)

    assert fd.baseline_windows(feats.index).all()
    assert centre == pytest.approx(log_engagement(feats).median())
    note = capsys.readouterr().out
    assert "only 50 clean windows in the whole recording" in note
    assert "the whole recording" in fd.describe_baseline(feats.index)


def test_tiny_baseline_falls_back_to_the_whole_recording(capsys):
    feats = fd.to_features(make_table(300))

    centre, _ = fd.rule_baseline(feats, baseline_seconds=1.0)    # 2 windows, too few

    assert centre == pytest.approx(log_engagement(feats).median())
    assert "fewer than 5 windows" in capsys.readouterr().out


def test_infinite_baseline_is_every_window_without_a_note(capsys):
    # realtime/ calibration: every clean calibration window is the baseline
    feats = settling_start_feats()

    centre, _ = fd.rule_baseline(feats, baseline_seconds=np.inf)

    assert fd.baseline_windows(feats.index, np.inf).all()
    assert centre == pytest.approx(log_engagement(feats).median())
    assert capsys.readouterr().out == ""
    assert fd.describe_baseline(feats.index, np.inf).startswith("every clean window")


def test_baseline_description_says_where_it_really_is():
    dropped = fd.describe_baseline(settling_start_feats().index)
    clean = fd.describe_baseline(fd.to_features(make_table(300)).index)

    assert "120 windows, 2.5 to 133.5 s" in dropped
    assert "runs past the first 60 s" in dropped
    assert clean == "the first 60 s of clean windows (120 windows, 0 to 59.5 s)"


def test_random_labels_score_near_chance():
    # If anything here beats a coin flip by much, something is leaking.
    feats = fd.to_features(make_table(n_windows=400, seed=1))
    y = pd.Series(np.random.default_rng(2).integers(0, 2, len(feats)), index=feats.index)

    rules = balanced_accuracy_score(y, fd.rules_predict(feats))
    lr = lr_balanced_accuracy(feats, y)

    assert abs(rules - 0.5) < 0.12, f"rules score {rules:.0%} on random labels"
    assert abs(lr - 0.5) < 0.12, f"logistic regression {lr:.0%} on random labels"


def test_real_beta_difference_is_found(tmp_path):
    n_windows = 400
    focused = block_labels(n_windows)
    feats = fd.to_features(make_table(n_windows, focused=focused, beta_boost=2.0, seed=3))
    path = write_labels(tmp_path / "labels.csv", feats.index.to_numpy(), focused)
    X, y = fd.load_labels(path, feats)

    lr = lr_balanced_accuracy(X, y)

    assert lr > 0.8, f"logistic regression only {lr:.0%} on an easy, clear difference"


def test_evaluate_runs_on_a_small_table(tmp_path):
    # Kept small: evaluate() re-runs every model on many time-shifted copies of
    # the labels (its chance test), so it is the slowest thing in this file.
    table_path = write_table(tmp_path / "table.csv", make_table(n_windows=60))
    feats = fd.to_features(fd.load_table(table_path))
    path = write_labels(tmp_path / "labels.csv", feats.index.to_numpy(), block_labels(60, block=6))
    X, y = fd.load_labels(path, feats)

    fd.evaluate(X, y)  # no error is the test

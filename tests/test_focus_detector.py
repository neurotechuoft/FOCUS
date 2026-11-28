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

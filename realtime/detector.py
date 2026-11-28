"""
Focus detector (I-3 in, I-4 out): a focus score for every 0.5 s window.

    detector = FocusDetector(profile)        # the scorer comes from the profile
    score = detector.update(window)          # window = RT-SP output (BandPowerWindow)
    score.state                              # "focused", "drifting" or "unknown"

For each window:
 1. A window that failed RT-SP's quality gate gives state "unknown" (score
    NaN, confidence 0). We never guess on bad data.
 2. Features come from focus_detector.to_features(), the exact function
    Detection uses offline, so online and offline features can't drift apart.
 3. A scorer compares them with this user's baseline (from calibration) and
    turns them into a score from 0 (distracted) to 1 (focused). All scorers
    share one interface (score_many / score), so they are easy to swap, and
    each one reuses Detection's offline code, so live and offline score the
    same way:
        RulesScorer  focus_detector.rules_score_from_baseline(): log of the
                     rule feature (engagement), minus the baseline median,
                     over 1.4826 x baseline MAD, signed. That z then goes
                     through a logistic squash (ours): z = 0 gives 0.5, the
                     same "z > 0 = focused" rule as focus_detector.rules_predict.
        ModelScorer  a pipeline from focus_detector.make_models() (LR or LDA)
                     trained at calibration; the score is its predict_proba of
                     "focused".
 4. state = "focused" if score > the profile's threshold, else "drifting".
    confidence = how far the score is from the threshold: 0 right on it,
    1 as far as it can go (score 0 or 1).
"""

import numpy as np
import pandas as pd

import focus_detector

from .interfaces import FocusScore, now

TABLE_COLUMNS = focus_detector.TABLE_COLUMNS
RULES_FEATURE = "engagement"   # beta / (alpha + theta), higher = more engaged
RULES_GAIN = 1.0               # how steep the squash is: z = 1 gives 0.73
MODEL_NAMES = {"lr": "Logistic regression", "lda": "LDA"}   # keys of make_models()


def window_features(rows):
    """I-3 rows of one or more windows -> features, one row per window_start."""
    return focus_detector.to_features(rows[TABLE_COLUMNS])


class Scorer:
    """The swappable part of the detector: features -> score 0..1 (1 = focused)."""
    name = "base"

    def score_many(self, feats):
        """feats: to_features() rows (one per window). Returns a Series of scores."""
        raise NotImplementedError

    def score(self, feats):
        """The score of a single window (feats has one row)."""
        return float(self.score_many(feats).iloc[0])


class RulesScorer(Scorer):
    name = "rules"

    def __init__(self, feature, centre, spread, gain=RULES_GAIN):
        self.feature, self.centre, self.spread, self.gain = feature, centre, spread, gain

    def rule_z(self, feats):
        """Baseline spreads above this user's baseline, exactly as offline."""
        return focus_detector.rules_score_from_baseline(feats, self.feature,
                                                        self.centre, self.spread)

    def score_many(self, feats):
        return 1 / (1 + np.exp(-self.gain * self.rule_z(feats)))


class ModelScorer(Scorer):
    """A trained scikit-learn pipeline; label 1 = focused."""

    def __init__(self, pipeline, feature_names, name="lr"):
        self.pipeline = pipeline
        self.feature_names = list(feature_names)
        self.name = name
        self.focused_column = list(pipeline.classes_).index(1)

    def score_many(self, feats):
        x = feats[self.feature_names].to_numpy(dtype=float)
        return pd.Series(self.pipeline.predict_proba(x)[:, self.focused_column],
                         index=feats.index)


def make_model(kind):
    """An untrained LR or LDA pipeline, exactly the one Detection uses offline."""
    if kind not in MODEL_NAMES:
        raise ValueError(f"unknown model {kind!r}, expected one of {list(MODEL_NAMES)}")
    return focus_detector.make_models()[MODEL_NAMES[kind]]


def scorer_for(profile):
    """The scorer a profile asks for."""
    if profile.scorer == "rules":
        rule = profile.rule_baseline
        if not rule:
            raise ValueError(f"profile {profile.model_version} has no rules baseline; "
                             "calibrate again")
        return RulesScorer(rule["feature"], rule["centre"], rule["spread"])
    if profile.model is None:
        raise ValueError(f"profile {profile.model_version} has no trained model")
    return ModelScorer(profile.model, list(profile.baseline_mean), profile.scorer)


class FocusDetector:
    def __init__(self, profile, scorer=None):
        self.profile = profile
        self.scorer = scorer or scorer_for(profile)
        self.threshold = profile.threshold
        self.model_version = profile.model_version

    def update(self, window):
        """One BandPowerWindow (I-3) -> one FocusScore (I-4)."""
        if window.quality != "ok":
            return self._unknown(window)
        feats = window_features(window.rows)
        if not np.isfinite(feats.to_numpy(dtype=float)).all():
            return self._unknown(window)
        score = self.scorer.score(feats)
        thr = self.threshold
        if score > thr:  # strictly above, like focus_detector.rules_predict (z > threshold)
            state, confidence = "focused", (score - thr) / max(1 - thr, 1e-9)
        else:
            state, confidence = "drifting", (thr - score) / max(thr, 1e-9)
        return FocusScore(window.window_start, score, float(np.clip(confidence, 0, 1)),
                          state, self.model_version, now())

    def _unknown(self, window):
        return FocusScore(window.window_start, float("nan"), 0.0, "unknown",
                          self.model_version, now())

"""
Calibration (offline): build a new profile (I-7) from a calibration recording.

    source = FileReplaySource("calibration_recording.edf")
    profile = calibrate(source.chunks(stop_s=120), source.ch_names, "u1a2b3c4d5",
                        line_freq=50, scorer="rules", store=ProfileStore("profiles"))

Steps:
 1. Run the calibration chunks through the same RT-SP code as a live session,
    but with no personal limits yet (only the fixed sanity checks).
 2. Signal's part, per-channel artifact limits:
        ptp    PTP_FACTOR (3) x the channel's median peak-to-peak, the same
               rule as clean_eeg.ptp_limits(), on the causally filtered windows
        flat   FLAT_FRACTION x that median (never below rtsp.FLAT_UV)
        blink  BLINK_FACTOR x the channel's typical robust SD, frontal (Fp/AF)
               channels only. Robust SD (from the median absolute deviation)
               ignores the blinks themselves, so they can't raise their own limit.
 3. Judge every calibration window with those limits. The share skipped for
    blinks decides the blink policy (--blink-policy, default "auto"):
        skip   windows with a blink are skipped (fine when blinks are rare)
        unmix  blinks would skip more than BLINK_SKIP_LIMIT (30%) of windows,
               so fit a fixed cleaning matrix M from ICA (unmix.py) and run
               the calibration again through RT-SP with M. The ptp limits
               are then refitted on the cleaned signal; flat and blink limits
               stay from the signal before unmixing (they judge electrodes,
               and count blinks). If no eye component is found it falls back
               to skip and says so.
    Keep the windows that pass.
 4. Detection's part, over the clean windows (cleaned by M when the policy
    is unmix, exactly like the live session will see them): features from
    focus_detector.to_features(), their mean and SD, and the rules score's
    baseline from focus_detector.rule_baseline() (all clean calibration
    windows are the baseline).
 5. Scorer and threshold. With labels (window_start,label; 1 = focused) for
    the calibration windows: train LR or LDA if that scorer was asked for
    (the same pipelines as focus_detector.make_models()), and pick the
    threshold with the best balanced accuracy on those windows.
    Without labels the threshold stays 0.5 (for the rules scorer that means
    "above this person's baseline average = focused", like focus_detector.rules_predict).
 6. Save it as a new profile version (every version is kept).

The scores saved in test_scores are measured on the calibration windows
themselves, so they are optimistic. The replay report is the honest test.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from clean_eeg import DEFAULT_LINE_HZ, PTP_FACTOR

import focus_detector

from .detector import RULES_FEATURE, ModelScorer, RulesScorer, make_model, window_features
from .profile import DEFAULT_COOLDOWN_S, DEFAULT_K, DEFAULT_SNOOZE_S, Profile
from .rtsp import (FLAT_UV, OFFSCALE_UV, ArtifactLimits, RealtimeSignalProcessor,
                   artifact_reason, frontal_channels)
from .unmix import BLINK_SKIP_LIMIT, fit_unmixing

log = logging.getLogger(__name__)

FLAT_FRACTION = 0.05   # a channel moving less than 5% of its usual peak-to-peak is flat
BLINK_FACTOR = 6.0     # blink = a swing over 6 robust SDs on a frontal channel
MIN_CLEAN_WINDOWS = 20  # 10 s of clean data is the least we'll build a baseline on
MIN_PER_CLASS = 10     # labelled windows needed per class to train a model


def fit_artifact_limits(windows, ch_names, rail_uv=None):
    """Per-channel limits from calibration windows that have their samples kept."""
    filtered = [w.filtered for w in windows]
    ptp = np.array([f.max(axis=0) - f.min(axis=0) for f in filtered])
    median_ptp = np.median(ptp, axis=0)
    # Robust SD of each window: 1.4826 x median absolute deviation equals the
    # SD for normal data, but a few big blinks barely move it.
    robust_sd = np.median([1.4826 * np.median(np.abs(f - np.median(f, axis=0)), axis=0)
                           for f in filtered], axis=0)
    blink = np.full(len(ch_names), np.nan)
    frontal = frontal_channels(ch_names)
    blink[frontal] = BLINK_FACTOR * robust_sd[frontal]
    if not frontal:
        log.warning("no Fp/AF channel: blinks can't be detected")
    flat_channels = [ch for ch, p in zip(ch_names, median_ptp) if p < FLAT_UV]
    if flat_channels:
        log.warning("channels %s were flat during calibration (disconnected?)", flat_channels)
    return ArtifactLimits(ptp_uv=PTP_FACTOR * median_ptp,
                          flat_uv=np.maximum(FLAT_UV, FLAT_FRACTION * median_ptp),
                          blink_uv=blink, offscale_uv=OFFSCALE_UV, rail_uv=rail_uv)


def best_threshold(scores, y):
    """The threshold with the best balanced accuracy (ties go to the one nearest 0.5)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    accs = [balanced_accuracy_score(y, (scores >= t).astype(int)) for t in grid]
    best = max(accs)
    return float(min((t for t, a in zip(grid, accs) if a == best), key=lambda t: abs(t - 0.5)))


def _run_rtsp(chunks, ch_names, line_freq, unmix=None):
    """Calibration chunks through RT-SP with no limits. Returns (windows, filtered recording)."""
    rtsp = RealtimeSignalProcessor(ch_names, line_freq=line_freq, limits=None, unmix=unmix,
                                   keep_samples=True)
    windows = [w for chunk in chunks for w in rtsp.process(chunk)]
    return windows, np.concatenate(rtsp.kept_filtered)


def _judge(windows, limits, frontal):
    """The quality of each window under these limits (as RT-SP would judge it live)."""
    return pd.Series([artifact_reason(w.samples, w.filtered, limits, frontal,
                                      cleaned_uv=w.cleaned)[0] if w.quality == "ok"
                      else w.quality for w in windows])


def _blink_share(reasons, windows):
    usable = [w.quality == "ok" for w in windows]   # not gap / warmup / electrode problems
    return float((reasons[usable] == "blink").mean()) if any(usable) else 0.0


def calibrate(chunks, ch_names, user_id, *, line_freq=DEFAULT_LINE_HZ, scorer="rules",
              labels=None, blink_policy="auto", k=DEFAULT_K, cooldown_s=DEFAULT_COOLDOWN_S,
              snooze_s=DEFAULT_SNOOZE_S, rail_uv=None, source_info=None, store=None):
    """Build (and, with a store, save) a new Profile from calibration chunks.

    labels: optional DataFrame or Series with window_start and label (1 = focused).
    blink_policy: "auto" (unmix if blinks would skip > 30% of windows), "skip" or "unmix".
    """
    if blink_policy not in ("auto", "skip", "unmix"):
        raise ValueError(f"blink_policy must be auto, skip or unmix, not {blink_policy!r}")
    ch_names = list(ch_names)
    chunks = list(chunks)            # calibration may need two passes over the same data
    windows, filtered = _run_rtsp(chunks, ch_names, line_freq)
    usable = [w for w in windows if w.quality == "ok"]
    if len(usable) < MIN_CLEAN_WINDOWS:
        raise ValueError(f"calibration has only {len(usable)} usable windows of "
                         f"{len(windows)}; record longer or check the electrodes")

    limits = fit_artifact_limits(usable, ch_names, rail_uv)
    frontal = frontal_channels(ch_names)
    reasons = _judge(windows, limits, frontal)
    share_before = _blink_share(reasons, windows)

    # Blink policy: skip blink windows, or clean them with a fixed matrix.
    want_unmix = blink_policy == "unmix" or (blink_policy == "auto"
                                             and share_before > BLINK_SKIP_LIMIT)
    matrix, unmix_info, share_after = None, {}, None
    if want_unmix:
        matrix, unmix_info = fit_unmixing(filtered, ch_names)
        if matrix is None:
            log.warning("blink policy: wanted to unmix (blinks skip %.0f%% of calibration "
                        "windows) but %s; skipping blink windows instead",
                        100 * share_before, unmix_info.get("note"))
    if matrix is not None:
        windows, _ = _run_rtsp(chunks, ch_names, line_freq, unmix=matrix)
        cleaned = [w for w in windows if w.quality == "ok"]
        # The gate's ptp check now looks at the cleaned signal, so its limit
        # comes from the cleaned signal too.
        limits.ptp_uv = PTP_FACTOR * np.median(
            [w.cleaned.max(axis=0) - w.cleaned.min(axis=0) for w in cleaned], axis=0)
        reasons = _judge(windows, limits, frontal)
        share_after = _blink_share(reasons, windows)
    policy = "unmix" if matrix is not None else "skip"

    clean = [w for w, r in zip(windows, reasons) if r == "ok"]
    if len(clean) < MIN_CLEAN_WINDOWS:
        raise ValueError(f"only {len(clean)} clean calibration windows after the "
                         f"artifact limits; too noisy to build a baseline")

    feats = window_features(pd.concat([w.rows for w in clean], ignore_index=True))
    mean, sd = feats.mean(), feats.std()          # pandas SD (ddof=1)
    # The rules baseline: every clean calibration window (baseline_seconds = all).
    centre, spread = focus_detector.rule_baseline(feats, RULES_FEATURE, np.inf)

    y = _labels_for(feats.index, labels)
    model, chosen = None, scorer
    if scorer in ("lr", "lda"):
        if y is None or y.value_counts().reindex([0, 1], fill_value=0).min() < MIN_PER_CLASS:
            log.warning("scorer %s needs at least %d clean labelled calibration windows of "
                        "each class; using the rules scorer instead", scorer, MIN_PER_CLASS)
            chosen = "rules"
        else:
            # The same features and pipeline as Detection's offline models.
            model = make_model(scorer).fit(feats.loc[y.index].to_numpy(dtype=float),
                                           y.to_numpy())
    scorer_obj = (ModelScorer(model, list(feats.columns), chosen) if model is not None
                  else RulesScorer(RULES_FEATURE, centre, spread))
    scores = scorer_obj.score_many(feats)

    threshold, test_scores = 0.5, {}
    if y is not None and y.nunique() == 2:
        threshold = best_threshold(scores.loc[y.index].to_numpy(), y.to_numpy())
        pred = (scores.loc[y.index] >= threshold).astype(int)
        test_scores = {
            "labelled_windows": int(len(y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "recall_focused": float(recall_score(y, pred, pos_label=1, zero_division=0)),
            "recall_distracted": float(recall_score(y, pred, pos_label=0, zero_division=0)),
            "note": "in-sample on the calibration windows, so optimistic",
        }

    profile = Profile(
        user_id=user_id, channels=ch_names, line_freq=line_freq,
        artifact_settings={
            "ptp_uv": dict(zip(ch_names, limits.ptp_uv)),
            "flat_uv": dict(zip(ch_names, limits.flat_uv)),
            "blink_uv": dict(zip(ch_names, limits.blink_uv)),
            "offscale_uv": limits.offscale_uv, "rail_uv": limits.rail_uv,
            "blink_policy": policy,
            "blink_policy_requested": blink_policy,
            "blink_skip_share": {"before": share_before, "after": share_after,
                                 "limit": BLINK_SKIP_LIMIT},
            "unmix_matrix": None if matrix is None else matrix.tolist(),
            "unmix": unmix_info,
        },
        baseline_mean=mean.to_dict(), baseline_sd=sd.to_dict(),
        rule_baseline={"feature": RULES_FEATURE, "centre": float(centre), "spread": float(spread),
                       "method": "focus_detector.rule_baseline, all clean calibration windows"},
        scorer=chosen, threshold=threshold, k=k, cooldown_s=cooldown_s, snooze_s=snooze_s,
        calibration={
            "source": source_info or {},
            "windows": len(windows), "clean_windows": len(clean),
            "skipped": {r: int(n) for r, n in reasons[reasons != "ok"].value_counts().items()},
            "seconds": [windows[0].window_start, windows[-1].window_start + 2.0],
            "ptp_factor": PTP_FACTOR, "blink_factor": BLINK_FACTOR,
            "flat_fraction": FLAT_FRACTION, "scorer_requested": scorer,
        },
        test_scores=test_scores, model=model)
    return store.save(profile) if store is not None else profile


def _labels_for(window_starts, labels):
    """The labels (0/1) of these windows, or None if there are none."""
    if labels is None:
        return None
    if isinstance(labels, pd.DataFrame):
        labels = labels.set_index("window_start")["label"]
    labels = labels.copy()
    labels.index = np.round(labels.index.astype(float), 3)
    y = labels.reindex(window_starts).dropna().astype(int)
    return y if len(y) else None

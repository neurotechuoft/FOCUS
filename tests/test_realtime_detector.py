"""The live detector must score exactly like Detection's offline code (focus_detector.py)."""

import numpy as np
import pandas as pd

import focus_detector
from realtime.acquisition import DEFAULT_MONTAGE, ArraySource
from realtime.calibration import calibrate
from realtime.detector import FocusDetector, make_model, window_features
from realtime.rtsp import RealtimeSignalProcessor
from test_realtime_session import CALIBRATION, LIVE, make_recording

CAL_END = 60.0


def ok_windows(profile, source, **segment):
    rtsp = RealtimeSignalProcessor(profile.channels, line_freq=profile.line_freq,
                                   limits=profile.limits(), unmix=profile.unmix_matrix())
    return [w for chunk in source.chunks(**segment) for w in rtsp.process(chunk)
            if w.quality == "ok"]


def test_live_rules_score_equals_offline_rules_score():
    source = ArraySource(make_recording(CALIBRATION + LIVE), DEFAULT_MONTAGE)
    profile = calibrate(source.chunks(stop_s=CAL_END), DEFAULT_MONTAGE, "u-rules", line_freq=60)
    calibration = ok_windows(profile, source, stop_s=CAL_END)
    live = ok_windows(profile, source, start_s=CAL_END)

    # Offline: Detection's own rules_score over the same I-3 rows, with the
    # calibration windows as its baseline. The offline baseline is the first
    # baseline_seconds worth of clean windows, so ask for exactly as many
    # windows as calibration kept: they come first, so those are the ones.
    table = pd.concat([w.rows for w in calibration + live])
    feats = focus_detector.to_features(table[focus_detector.TABLE_COLUMNS])
    step = focus_detector.window_step(feats.index)
    baseline_seconds = len(calibration) * step
    in_baseline = focus_detector.baseline_windows(feats.index, baseline_seconds)
    assert sorted(feats.index[in_baseline]) == sorted(w.window_start for w in calibration)
    offline = focus_detector.rules_score(feats, "engagement", baseline_seconds=baseline_seconds)

    # Live: one window at a time, against the baseline saved in the profile.
    detector = FocusDetector(profile)
    online = pd.Series({w.window_start: detector.scorer.rule_z(window_features(w.rows)).iloc[0]
                        for w in live})
    assert len(online) > 100
    np.testing.assert_allclose(online.to_numpy(), offline.loc[online.index].to_numpy(),
                               rtol=0, atol=1e-9)

    # The 0-1 score is the logistic squash of that z, and z > 0 means focused.
    first = live[len(live) // 2]
    z = online[first.window_start]
    assert detector.update(first).score == np.float64(1 / (1 + np.exp(-z)))


def test_models_are_detections_pipelines():
    offline = focus_detector.make_models()
    for kind, name in (("lr", "Logistic regression"), ("lda", "LDA")):
        live = make_model(kind)
        assert live.get_params(deep=False).keys() == offline[name].get_params(deep=False).keys()
        assert repr(live) == repr(offline[name])

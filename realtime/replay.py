"""
Replay a recorded EEG file through the real-time code, then score how it did.

    python -m realtime.replay path/to/recording.edf --line-freq 50
    python -m realtime.replay run-04.edf --calib-file run-03.edf --line-freq 50
    python -m realtime.replay run-04.edf --labels labels.csv --scorer lr

What it does:
 1. Opens the file as if it were the headset (FileReplaySource: 8 channels,
    uV, 250 Hz, chunks of 0.1 s).
 2. Calibrates on the first --calib-seconds (default 120): artifact limits,
    blink policy, baseline, threshold and, with --labels and --scorer lr/lda,
    a first model.
    With --calib-file it calibrates on that recording instead (a calibration
    session, then a "live" one, as the design intends) and replays all of FILE.
    Every run saves a new profile version in profiles/<user_id>/.
 3. Replays the rest through RT-SP -> detector -> controller -> simulated
    wristband, faster than real time (--realtime paces it at 1x; then you can
    type d + Enter to dismiss a buzz).
 4. Prints a report and saves report.json and summary.png next to the CSVs
    in sessions/<user_id>/<session_id>/, with a copy of --labels as labels.csv
    so the session can be scored again later. The dashboard
    (streamlit run dashboard/app.py) reads these folders.

Options:
    --labels CSV          window_start,label (1 = focused, 0 = distracted) for FILE
    --calib-seconds N     calibrate on the first N s (default 120; 0 = all of --calib-file)
    --calib-file FILE2    calibrate on FILE2 instead of the start of FILE
    --calib-labels CSV    labels for FILE2 (to train lr/lda with --calib-file)
    --scorer rules|lr|lda (default rules; lr/lda need labels for the calibration windows)
    --blink-policy auto|skip|unmix   blink windows: skip them, or clean them with a
                          fixed matrix fitted at calibration (default auto: unmix
                          if blinks would skip more than 30% of calibration windows)
    --line-freq 50        power-line frequency (default: from the file, else 60)
    --k 3 --cooldown 60 --snooze 300   feedback settings
    --realtime            pace the replay at 1x instead of as fast as possible
    --speed 4             pace it at 4x real time instead (implies --realtime pacing;
                          handy for watching a session live in the dashboard)
    --user-id ID          pseudonymous user id (default: made from the file name)
    --channels A,B,...    8 channel names to use (default Fp1,Fp2,F3,F4,Fz,Pz,O1,O2)
    --drop-prob 0.01      lose this share of chunks on purpose, to test gaps
    --save-raw            also save raw.fif (only for recordings with consent)

Report (labelled numbers need --labels):
    the blink policy calibration chose and why (blink-skip share of the
    calibration windows before/after, eye components removed); windows
    processed and % skipped by reason; balanced accuracy and recall of
    each class on labelled windows that weren't "unknown" (coverage = share of
    labelled windows that weren't unknown); buzzes; false alarms per hour
    (buzzes whose deciding window is labelled focused); drift-to-buzz latency
    in stream time (for each labelled distracted stretch of at least K windows:
    from the centre of its first window to the first buzz decided inside it);
    and processing latency t1 -> t4 in ms (median, p95).
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from clean_eeg import DEFAULT_LINE_HZ, STEP_SECONDS, WINDOW_SECONDS

from .acquisition import DEFAULT_MONTAGE, FileReplaySource
from .profile import (DEFAULT_COOLDOWN_S, DEFAULT_K, DEFAULT_SNOOZE_S, ProfileStore,
                      json_safe, pseudonym)
from .session import open_session
from .wristband import KeyboardDismiss, SimulatedWristband

REASONS = ["gap", "warmup", "after_buzz", "off_scale", "flat", "blink", "ptp"]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def load_labels(path):
    """labels.csv (window_start,label) -> Series of 0/1 indexed by window_start."""
    table = pd.read_csv(path)
    missing = {"window_start", "label"} - set(table.columns)
    if missing:
        sys.exit(f"{path} is missing columns {sorted(missing)} (needs window_start,label)")
    labels = table.set_index("window_start")["label"].astype(int)
    labels.index = np.round(labels.index.astype(float), 3)
    return labels[~labels.index.duplicated()]


def distracted_stretches(labels, k):
    """Runs of at least k windows in a row labelled 0: (first, last window_start)."""
    stretches, run = [], []
    for ws, label in labels.sort_index().items():
        if label == 0 and run and abs(ws - run[-1] - STEP_SECONDS) < 1e-6:
            run.append(ws)
        else:
            if len(run) >= k:
                stretches.append((run[0], run[-1]))
            run = [ws] if label == 0 else []
    if len(run) >= k:
        stretches.append((run[0], run[-1]))
    return stretches


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _ms_stats(values_s):
    values = np.asarray(values_s, dtype=float) * 1000
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "median_ms": None, "p95_ms": None}
    return {"n": int(len(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


def evaluate(result, labels=None, k=DEFAULT_K):
    """The replay report as a dict (see the module docstring)."""
    w = result.windows
    n = len(w)
    counts = w["quality"].value_counts()
    report = {
        "stream_seconds": result.stream_seconds,
        "wall_seconds": result.wall_seconds,
        "windows": n,
        "skipped_pct": 100 * float((w["quality"] != "ok").mean()) if n else 0.0,
        "skipped_by_reason_pct": {r: 100 * int(counts.get(r, 0)) / max(n, 1)
                                  for r in REASONS if counts.get(r, 0)},
        "states": {s: int(c) for s, c in w["state"].value_counts().items()},
        "blinks_distinct": result.total_blinks,
        "blinks_per_min": 60 * result.total_blinks / max(result.stream_seconds, 1e-9),
        "gaps": result.gaps, "missing_samples": result.missing_samples,
        "buzzes": len(result.buzzes),
        "buzz_window_starts": [b["window_start"] for b in result.buzzes],
        "dismisses": len(result.false_alarms),
        "latency_t1_t3_per_window": _ms_stats(w["t3"] - w["t1"]),
        "latency_t1_t4_per_buzz": _ms_stats(result.latency["t4"] - result.latency["t1"]),
        "latency_t0_t5_per_buzz": _ms_stats(result.latency["t5"] - result.latency["t0"]),
        "bus_dropped": result.bus_dropped,
        "labelled": None,
    }
    if labels is not None:
        report["labelled"] = evaluate_labels(result, labels, k)
    return report


def evaluate_labels(result, labels, k):
    w = result.windows.set_index("window_start")
    joined = w.join(labels.rename("label"), how="inner")
    out = {"labelled_windows": int(len(joined))}
    if not len(joined):
        out["note"] = "no label matched a replayed window_start"
        return out
    known = joined[joined["state"] != "unknown"]
    out["coverage"] = float(len(known) / len(joined))
    out["labelled_focused_share"] = float(joined["label"].mean())
    if len(known):
        y, pred = known["label"].astype(int), (known["state"] == "focused").astype(int)
        out["windows_scored"] = int(len(known))
        out["recall_focused"] = float(recall_score(y, pred, pos_label=1, zero_division=0))
        out["recall_distracted"] = float(recall_score(y, pred, pos_label=0, zero_division=0))
        out["balanced_accuracy"] = (float(balanced_accuracy_score(y, pred))
                                    if y.nunique() == 2 else None)

    # False alarms: buzzes decided by a window labelled focused.
    false_alarms = [b for b in result.buzzes if labels.get(b["window_start"]) == 1]
    hours = result.stream_seconds / 3600
    out["false_alarms"] = len(false_alarms)
    out["false_alarms_per_hour"] = len(false_alarms) / hours if hours else None

    # Drift-to-buzz latency, in stream time.
    in_replay = labels[(labels.index >= w.index.min()) & (labels.index <= w.index.max())]
    stretches = distracted_stretches(in_replay, k)
    latencies = []
    for first, last in stretches:
        start = first + WINDOW_SECONDS / 2   # the centre of its first window
        buzzes = [b["t_stream"] for b in result.buzzes if first <= b["window_start"] <= last]
        if buzzes:
            latencies.append(min(buzzes) - start)
    out["distracted_stretches"] = len(stretches)
    out["stretches_buzzed"] = len(latencies)
    out["drift_to_buzz_s"] = {
        "median": float(np.median(latencies)) if latencies else None,
        "mean": float(np.mean(latencies)) if latencies else None,
        "max": float(np.max(latencies)) if latencies else None}
    return out


def _fmt(value, spec=".1f", unit=""):
    return "n/a" if value is None else f"{value:{spec}}{unit}"


def _list_times(times, most=8):
    shown = ", ".join(f"{t:g}" for t in times[:most])
    return shown + (f" ... +{len(times) - most} more" if len(times) > most else "")


def blink_policy_summary(profile):
    """How calibration decided to handle blinks, for the report."""
    s = profile.artifact_settings
    info = s.get("unmix") or {}
    return {
        "policy": s.get("blink_policy"),
        "requested": s.get("blink_policy_requested"),
        "calibration_blink_skip_share": s.get("blink_skip_share", {}),
        "candidates": info.get("candidates", []),
        "passed_clean_eeg_rule": info.get("passed_clean_eeg_rule", []),
        "rejected_by_low_freq": info.get("rejected_by_low_freq", []),
        "removed": info.get("removed", []),
        "frontal_ratio": info.get("frontal_ratio", {}),
        "low_freq_share": info.get("low_freq_share", {}),
        "fit_residual": info.get("fit_residual"),
        "note": info.get("note"),
    }


def blink_policy_lines(b):
    """The blink policy in two or three report lines."""
    share = b["calibration_blink_skip_share"]
    before, after = share.get("before"), share.get("after")
    limit = share.get("limit", 0.30)
    why = (f"blinks would skip {_fmt(before, '.1%')} of calibration windows"
           + (f", {'above' if before > limit else 'not above'} {limit:.0%}"
              if b["requested"] == "auto" and before is not None else ""))
    lines = [f"blink policy      {b['policy']} (asked {b['requested']}: {why}"
             + (f"; {_fmt(after, '.1%')} after unmixing)" if after is not None else ")")]
    if b["candidates"] or b["note"]:
        def comps(ks):
            return "[" + ", ".join(str(k) for k in ks) + "]"
        parts = [f"removed {comps(b['removed'])} of candidates {comps(b['candidates'])}"]
        if b["rejected_by_low_freq"]:
            parts.append(f"kept by the below-4 Hz check {comps(b['rejected_by_low_freq'])}")
        if b["fit_residual"] is not None:
            parts.append(f"fit residual {b['fit_residual']:.1e}")
        lines.append("eye components    " + "; ".join(parts))
        for k in b["candidates"]:
            k = str(k) if str(k) in b["frontal_ratio"] else k     # JSON keys are strings
            lines.append(f"  component {k}     frontal ratio {b['frontal_ratio'][k]:.2f}, "
                         f"below-4 Hz share {b['low_freq_share'][k]:.2f}")
        if b["note"]:
            lines.append(f"  note            {b['note']}; blink windows are skipped")
    return lines


def print_report(report, header):
    r = report
    speed = r["stream_seconds"] / max(r["wall_seconds"], 1e-9)
    print("\n=== FOCUS real-time replay ===")
    for line in header:
        print(f"  {line}")
    print(f"  stream            {r['stream_seconds']:.1f} s replayed in {r['wall_seconds']:.1f} s "
          f"({speed:.0f}x real time)")
    for line in blink_policy_lines(r["profile"]["blink_policy"]):
        print(f"  {line}")
    print(f"  windows           {r['windows']} processed, {r['skipped_pct']:.1f}% skipped")
    if r["skipped_by_reason_pct"]:
        reasons = ", ".join(f"{k} {round(v * r['windows'] / 100)} ({v:.1f}%)"
                            for k, v in r["skipped_by_reason_pct"].items())
        print(f"    by reason       {reasons}")
    print(f"  blinks            {r['blinks_distinct']} distinct ({r['blinks_per_min']:.1f} per min)")
    print(f"  gaps              {r['gaps']} ({r['missing_samples']} samples lost, never filled in)")
    print(f"  buzzes            {r['buzzes']}"
          + (f" (deciding windows at {_list_times(r['buzz_window_starts'])} s)"
             if r["buzzes"] else ""))
    lab = r["labelled"]
    if lab is None:
        print("  labels            none given: accuracy, false alarms and drift-to-buzz need --labels")
    elif "coverage" not in lab:
        print(f"  labels            {lab['note']}")
    else:
        print(f"  labelled          {lab['labelled_windows']} windows, coverage "
              f"{100 * lab['coverage']:.1f}% (not unknown), "
              f"{100 * lab['labelled_focused_share']:.0f}% labelled focused")
        print(f"  accuracy          balanced {_fmt(lab.get('balanced_accuracy'), '.1%')} "
              f"(chance 50.0%), caught focused {_fmt(lab.get('recall_focused'), '.1%')}, "
              f"caught distracted {_fmt(lab.get('recall_distracted'), '.1%')}")
        print(f"  false alarms      {lab['false_alarms']} "
              f"({_fmt(lab['false_alarms_per_hour'], '.1f')} per hour)")
        d = lab["drift_to_buzz_s"]
        print(f"  drift -> buzz     {lab['stretches_buzzed']} of {lab['distracted_stretches']} "
              f"distracted stretches buzzed; median {_fmt(d['median'], '.2f', ' s')}, "
              f"max {_fmt(d['max'], '.2f', ' s')} (stream time)")
    for key, name in (("latency_t1_t3_per_window", "t1->t3 per window"),
                      ("latency_t1_t4_per_buzz", "t1->t4 per buzz"),
                      ("latency_t0_t5_per_buzz", "t0->t5 per buzz")):
        s = r[key]
        print(f"  {name:<18}median {_fmt(s['median_ms'], '.2f', ' ms')}, "
              f"p95 {_fmt(s['p95_ms'], '.2f', ' ms')} (n={s['n']})")
    print(f"  bus               {r['bus_dropped']} events dropped")


# ---------------------------------------------------------------------------
# Summary plot
# ---------------------------------------------------------------------------
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SURFACE, SCORE_BLUE, SCORE_LIGHT, BUZZ_ORANGE = "#fcfcfb", "#2a78d6", "#9ec5f4", "#eb6834"


def plot_summary(result, labels, path, title):
    """summary.png: focus score over time, buzzes, skipped windows, labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = result.windows
    minutes = (w["window_start"] + WINDOW_SECONDS) / 60   # when each score was ready
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True, facecolor=SURFACE,
                                    gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.08})
    for a in (ax, strip):
        a.set_facecolor(SURFACE)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(MUTED)
        a.tick_params(colors=INK_2, labelsize=8)

    if labels is not None:
        lab = labels[(labels.index >= w["window_start"].min()) & (labels.index <= w["window_start"].max())]
        half_step = STEP_SECONDS / 2   # each window's score owns 0.5 s of the time axis
        for first, last in distracted_stretches(lab, 1):
            ax.axvspan((first + WINDOW_SECONDS - half_step) / 60,
                       (last + WINDOW_SECONDS + half_step) / 60,
                       color=BUZZ_ORANGE, alpha=0.10, lw=0,
                       label="labelled distracted" if first == lab[lab == 0].index.min() else None)
    ax.plot(minutes, w["score"], color=SCORE_LIGHT, lw=0.8, label="focus score (every 0.5 s)")
    # The raw score jumps around; a 30 s average (past windows only) shows the trend.
    trend = w["score"].rolling(60, min_periods=10).mean()
    ax.plot(minutes, trend, color=SCORE_BLUE, lw=1.8, label="30 s average")
    ax.axhline(result.profile.threshold, color=MUTED, lw=1, ls="--", label="threshold")
    for i, b in enumerate(result.buzzes):
        ax.axvline(b["t_stream"] / 60, color=BUZZ_ORANGE, lw=1.5,
                   label="buzz" if i == 0 else None)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("score (1 = focused)", color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8,
              labelcolor=INK_2)
    ax.set_title(title, loc="left", color=INK, fontsize=10)

    # One row per skip reason, so the reason is read from the row, not a colour.
    present = [r for r in REASONS if (w["quality"] == r).any()]
    for row, reason in enumerate(present):
        t = minutes[w["quality"] == reason]
        strip.scatter(t, np.full(len(t), row), marker="|", s=40, color=INK_2, lw=1)
    strip.set_yticks(range(len(present)), present)
    strip.set_ylim(-0.7, max(len(present), 1) - 0.3)
    strip.set_ylabel("skipped", color=INK_2, fontsize=9)
    strip.set_xlabel("stream time (min)", color=INK_2, fontsize=9)
    strip.grid(axis="x", color=GRID, lw=0.6)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m realtime.replay",
                                description="Replay an EEG file through the real-time path.")
    p.add_argument("file", type=Path, help="EEG file (.fif .edf .bdf .set .vhdr)")
    p.add_argument("--labels", type=Path, help="window_start,label CSV for FILE")
    p.add_argument("--calib-seconds", type=float, default=120.0,
                   help="calibrate on the first N seconds (default 120; 0 = all of --calib-file)")
    p.add_argument("--calib-file", type=Path, help="calibrate on this recording instead")
    p.add_argument("--calib-labels", type=Path, help="labels CSV for --calib-file")
    p.add_argument("--scorer", choices=["rules", "lr", "lda"], default="rules")
    p.add_argument("--blink-policy", choices=["auto", "skip", "unmix"], default="auto",
                   help="skip blink windows, or clean them with a matrix fitted at "
                        "calibration (default auto: unmix if blinks skip > 30%%)")
    p.add_argument("--line-freq", type=float, help="power-line Hz (default: from file, else 60)")
    p.add_argument("--k", type=int, default=DEFAULT_K, help="drifting updates in a row to buzz")
    p.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN_S, help="seconds")
    p.add_argument("--snooze", type=float, default=DEFAULT_SNOOZE_S, help="seconds")
    p.add_argument("--realtime", action="store_true", help="pace at 1x real time")
    p.add_argument("--speed", type=float,
                   help="pace at this many times real time, e.g. 4 (implies paced replay)")
    p.add_argument("--user-id", help="pseudonymous user id (default: made from the file name)")
    p.add_argument("--channels", help="comma-separated montage (default: "
                   + ",".join(DEFAULT_MONTAGE) + ")")
    p.add_argument("--drop-prob", type=float, default=0.0, help="share of chunks to lose")
    p.add_argument("--save-raw", action="store_true", help="also save raw.fif (consented data only)")
    p.add_argument("--sessions-dir", type=Path, default=Path("sessions"))
    p.add_argument("--profiles-dir", type=Path, default=Path("profiles"))
    return p.parse_args(argv)


def pacing(args):
    """(paced, speed) from --realtime and --speed: --realtime alone is 1x,
    --speed X is X times real time (with or without --realtime), neither is
    as fast as possible."""
    speed = getattr(args, "speed", None)
    if speed is not None and not speed > 0:
        sys.exit(f"--speed must be above 0 (got {speed:g}); leave it out for as fast as possible")
    paced = bool(args.realtime or speed is not None)
    return paced, (speed or 1.0)


def run_replay(args):
    """Calibrate, replay, evaluate and save. Returns (SessionResult, report dict)."""
    channels = args.channels.split(",") if args.channels else None
    paced, speed = pacing(args)
    print(f"Loading {args.file.name}")
    source = FileReplaySource(args.file, channels=channels, drop_prob=args.drop_prob)
    line_freq = args.line_freq or source.line_freq or DEFAULT_LINE_HZ
    print(f"  channels {', '.join(f'{slot}->{ch}' if slot.upper() != ch.upper() else ch for slot, ch in source.slot_map.items())}"
          f" | {source.orig_sfreq:g} Hz -> 250 Hz | {source.duration_s:.0f} s | notch {line_freq:g} Hz")
    labels = load_labels(args.labels) if args.labels else None

    if args.calib_file:
        cal_source = FileReplaySource(args.calib_file, channels=channels)
        cal_stop = args.calib_seconds or None
        cal_labels = load_labels(args.calib_labels) if args.calib_labels else None
        start_s = 0.0
    else:
        cal_source, cal_stop, cal_labels = source, args.calib_seconds, labels
        start_s = args.calib_seconds
        if start_s <= 0:
            sys.exit("--calib-seconds 0 means 'all of --calib-file', so it needs "
                     "--calib-file. Without one, calibrate on the first N s, e.g. "
                     "--calib-seconds 120.")
        if start_s > source.duration_s - 10:
            sys.exit(f"the file is {source.duration_s:.0f} s long: nothing left to replay "
                     f"after {start_s:g} s of calibration (use --calib-file?)")
    user_id = args.user_id or pseudonym((args.calib_file or args.file).name)
    cal_info = {**cal_source.describe(), "stop_s": cal_stop}
    print(f"Calibrating user {user_id} on {cal_source.path.name} "
          f"({'all of it' if cal_stop is None else f'first {cal_stop:g} s'}, {args.scorer} scorer)")

    band = SimulatedWristband()
    chunk_args = {"start_s": start_s, "realtime": paced}
    if getattr(args, "speed", None) is not None:
        chunk_args["speed"] = speed       # the existing pacing code, at X times real time
    session = open_session(
        user_id, source, store=ProfileStore(args.profiles_dir), recalibrate=True,
        calibration=dict(chunks=cal_source.chunks(stop_s=cal_stop), ch_names=cal_source.ch_names,
                         line_freq=line_freq, scorer=args.scorer, labels=cal_labels,
                         blink_policy=args.blink_policy, k=args.k, cooldown_s=args.cooldown, snooze_s=args.snooze,
                         source_info=cal_info),
        wristband=band, sessions_dir=args.sessions_dir, save_raw=args.save_raw,
        chunk_args=chunk_args,
        extra_meta={"replay": {"labels": args.labels.name if args.labels else None,
                               "calibration": cal_info}})
    if args.labels:
        # Keep the answer key with the session, so it can be scored again
        # later (the dashboard's History view) even if outputs/ is cleaned up
        shutil.copyfile(args.labels, session.folder / "labels.csv")
    profile = session.profile
    blink = blink_policy_summary(profile)
    print(f"  profile {profile.model_version}: threshold {profile.threshold:.2f}, "
          f"{profile.calibration['clean_windows']} of {profile.calibration['windows']} "
          f"calibration windows clean")
    for line in blink_policy_lines(blink):
        print(f"  {line}")
    how = f"{speed:g}x real time, type d + Enter to dismiss" if paced else "as fast as possible"
    print(f"Replaying from {start_s:g} s ({how})")
    print(f"  session folder    {session.folder}", flush=True)   # the dashboard watches this
    if paced:
        KeyboardDismiss(band)
    result = session.run()

    report = evaluate(result, labels, profile.k)
    report["file"] = args.file.name
    report["profile"] = {"model_version": profile.model_version, "threshold": profile.threshold,
                         "k": profile.k, "cooldown_s": profile.cooldown_s,
                         "channels": profile.channels, "line_freq": profile.line_freq,
                         "scorer": profile.scorer, "blink_policy": blink,
                         "calibration": profile.calibration, "test_scores": profile.test_scores}
    (result.folder / "report.json").write_text(json.dumps(json_safe(report), indent=2),
                                               encoding="utf-8")
    plot_summary(result, labels, result.folder / "summary.png",
                 f"{args.file.name}: focus score ({profile.scorer} scorer, {profile.model_version})")
    cal_part = "all" if cal_stop is None else f"first {cal_stop:g} s"
    header = [f"file              {args.file.name} (calibrated on "
              f"{cal_source.path.name if args.calib_file else 'this file'}, {cal_part})",
              f"profile           {profile.model_version}, threshold {profile.threshold:.2f}, "
              f"K {profile.k}, cooldown {profile.cooldown_s:g} s, notch {profile.line_freq:g} Hz"]
    print_report(report, header)
    print(f"  saved             {result.folder} (report.json, summary.png, "
          f"features/scores/events/latency.csv, meta.json)")
    return result, report


def main(argv=None):
    logging.basicConfig(level=logging.WARNING, format="  %(levelname)s %(name)s: %(message)s")
    run_replay(parse_args(argv))


if __name__ == "__main__":
    main()

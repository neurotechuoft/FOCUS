"""
Project FOCUS · Dashboard: run the pipeline, then compare it with the real labels

    pip install -r dashboard/requirements.txt
    streamlit run dashboard/app.py          (then open http://localhost:8501)

Sidebar
    1 · Data       pick a dataset (or any EEG file), the folder it is in, a
                   subject and a run. No recordings there yet? Download them
                   from OpenNeuro: it lists the files and sizes first, and only
                   downloads when you confirm.
    2 · Pipeline   the offline detector (pipeline/first_run.py) and/or the
                   real-time replay (python -m realtime.replay), with their
                   options, and a Run button.

Main area
    Summary vs chance       the results table, each model next to its chance level
    Timeline                the detector's output against the true labels, window
                            by window (the core view)
    Signal                  θ/α/β band power, windows dropped and why, blinks, saved plots
    Real-time session       buzzes, latency t0..t5, skip reasons, blink policy, profile
    Across runs             trained on some runs, tested on a run it never saw
    History                 any processed run or past session, viewed in these tabs

While a replay runs at live speed (1x or 4x) the panel at the top reads its
session folder every second: that is the software design's "Live monitor".
The History tab is its "History & profile".

The dashboard only reads the data folders. Everything new is written by the
pipeline scripts it runs (dashboard/runner.py) into outputs/, data/, sessions/
and profiles/, which git ignores. All the logic is in dashboard/data.py, so
it is tested without Streamlit (tests/test_dashboard_data.py).
"""

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:        # so "dashboard" imports as a package
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import charts, data, runner  # noqa: E402

st.set_page_config(page_title="FOCUS dashboard", layout="wide")

FIRST_120 = "first 120 s of this run"
REPLAY_CHOICE = "Real-time replay (focus score)"


def theme_mode():
    """"light" or "dark", so the charts use the palette steps made for it."""
    try:
        return st.context.theme.type or "light"
    except AttributeError:
        return "light"


MODE = theme_mode()


# ---------------------------------------------------------------------------
# Cached loading: keyed on the file's modification time, so a file the
# pipeline rewrites is read again, and an unchanged one is not
# ---------------------------------------------------------------------------
def mtime(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return 0


@st.cache_data(show_spinner=False, ttl=10)
def cached_recordings(root):
    return data.find_recordings(root)


@st.cache_data(show_spinner=False, ttl=5)
def cached_runs(outputs_root):
    return data.find_processed_runs(outputs_root)


@st.cache_data(show_spinner=False, max_entries=16)
def _band_power(folder, name, stamp):
    return data.load_band_power(folder, name)


def band_power(folder, name="band_power_table.csv"):
    return _band_power(str(folder), name, mtime(Path(folder) / name))


@st.cache_data(show_spinner=False, max_entries=64)
def _small(kind, path, stamp):
    loaders = {"labels": data.load_labels, "predictions": data.load_predictions,
               "results": data.load_results, "dropped": data.load_dropped,
               "info": data.load_recording_info}
    return loaders[kind](path)


def load(kind, folder, name):
    path = Path(folder) / name
    target = path if kind == "labels" else Path(folder)
    return _small(kind, str(target), mtime(path))


def run_files(run):
    """Everything the tabs need from one processed run (None where missing)."""
    if run is None:
        return {}
    return {
        "results": load("results", run.detector_dir, "detector_results.csv"),
        "predictions": load("predictions", run.detector_dir, "predictions.csv"),
        "labels": load("labels", run.detector_dir, "labels.csv"),
        "info": load("info", run.run_dir, "recording_info.json"),
        "dropped": load("dropped", run.run_dir, "dropped_windows.csv"),
        "table": band_power(run.run_dir),
    }


# ---------------------------------------------------------------------------
# State that lives across reruns
# ---------------------------------------------------------------------------
state = st.session_state
state.setdefault("folders", {})          # dataset id -> the folder last typed for it
state.setdefault("job", None)            # the runner.Job running (or last run)
state.setdefault("job_handled", True)    # its finish has been dealt with
state.setdefault("after_job", None)      # what to do when it finishes
state.setdefault("view_override", None)  # {"run": ProcessedRun, "session": Path} from History
state.setdefault("download_plan", None)


def job_running():
    job = state.job
    return job is not None and not job.done


def start_job(steps, after=None):
    state.job = runner.Job(steps).start()
    state.job_handled = False
    state.after_job = after


# A job that has just finished: refresh what's on disk, then apply its follow-up
if state.job is not None and state.job.done and not state.job_handled:
    state.job_handled = True
    st.cache_data.clear()
    after = state.after_job or {}
    if after.get("set_folder") and not state.job.failed:
        dataset_id, folder = after["set_folder"]
        state.folders[dataset_id] = folder
        state[f"folder_{dataset_id}"] = folder
        state.download_plan = None


# ---------------------------------------------------------------------------
# Sidebar 1 · Data
# ---------------------------------------------------------------------------
sb = st.sidebar
sb.title("FOCUS dashboard")
sb.header("1 · Data")
DATASETS = data.datasets()
dataset_id = sb.selectbox(
    "Dataset", [*DATASETS, data.CUSTOM], key="dataset",
    format_func=lambda d: "Custom recording (any EEG file)" if d == data.CUSTOM
    else f"{d} · {DATASETS[d].title}")

recording, root, line_freq = None, None, None
custom_eeg = custom_labels = None
if dataset_id == data.CUSTOM:
    sb.caption("Any EEG file MNE can open (.edf .bdf .set .vhdr .fif). With no labels file the "
               "offline detector uses random labels, a pipeline test where every score should be "
               "near 50%.")
    custom_eeg = data.resolve_folder(sb.text_input("EEG file", key="custom_eeg",
                                                   help="An absolute path, or relative to the repo folder"))
    custom_labels = data.resolve_folder(sb.text_input(
        "labels.csv (optional)", key="custom_labels",
        help="window_start,label with 1 = focused, 0 = distracted, on the 2 s / 0.5 s window grid"))
    line_freq = sb.number_input("Power-line frequency (Hz)", min_value=1.0, max_value=100.0,
                                value=60.0, step=10.0, key="custom_line_freq",
                                help="50 Hz in Europe, Asia and Australia, 60 Hz in the Americas")
    if custom_eeg is not None and not custom_eeg.is_file():
        sb.error("That EEG file doesn't exist.")
else:
    ds = DATASETS[dataset_id]
    sb.caption(ds.description)
    if not ds.has_labels:
        sb.warning("No labels rule for this dataset in detection/make_labels.py yet.")
    folder_key = f"folder_{dataset_id}"
    if folder_key not in state:
        state[folder_key] = state.folders.get(dataset_id, data.default_folder(dataset_id))
    folder_text = sb.text_input(
        "Dataset folder", key=folder_key,
        help="Relative to the repo folder (data/ is ignored by git), or the absolute path of a "
             "copy you already have. Only read, never changed.")
    state.folders[dataset_id] = folder_text
    root = data.resolve_folder(folder_text)
    recordings = cached_recordings(str(root)) if root is not None else []
    line_freq = data.bids_line_freq(root) or ds.line_freq
    if recordings:
        subjects = data.subjects_in(recordings)
        subject = sb.selectbox("Subject", subjects, key=f"subject_{dataset_id}",
                               format_func=lambda s: f"sub-{s}")
        recs = data.recordings_for(recordings, subject)
        names = [r.path.name for r in recs]
        default_run = next((i for i, r in enumerate(recs) if r.run in ("04", "4")), 0)
        # format_func is a dict lookup, not a lambda over `names`, which is reused further down
        picked = sb.selectbox("Run", names, index=default_run, key=f"run_{dataset_id}_{subject}",
                              format_func={r.path.name: r.label for r in recs}.get)
        recording = recs[names.index(picked)]
        sb.caption(f"{len(recordings)} recordings, {len(subjects)} subjects in this folder. "
                   f"Notch {line_freq:g} Hz." if line_freq else "")
    else:
        sb.warning(f"No EEG recordings in {data.short_path(root) if root else 'that folder'} "
                   "(looked for sub-*/[ses-*/]eeg/*_eeg.edf/.bdf/.set/.vhdr/.fif).")
        with sb.expander("Download from OpenNeuro", expanded=True):
            st.caption(f"Files go to {data.default_folder(dataset_id)} in the repo (git ignores "
                       "data/). First you see the file list and the total size; nothing is "
                       "downloaded until you confirm.")
            dl_subject = st.text_input("Subject", value=ds.example_subject, key=f"dl_sub_{dataset_id}")
            dl_run = st.text_input("Run (blank = every run of this subject)", value="04",
                                   key=f"dl_run_{dataset_id}")
            if st.button("List the files (dry run)", disabled=not dl_subject or job_running()):
                with st.spinner("Asking OpenNeuro for the file list"):
                    files, error = data.download_plan(dataset_id, dl_subject, dl_run.strip() or None)
                state.download_plan = {"dataset": dataset_id, "subject": dl_subject,
                                       "run": dl_run.strip() or None, "files": files, "error": error}
            plan_dl = state.download_plan
            if plan_dl and plan_dl["dataset"] == dataset_id:
                if plan_dl["error"]:
                    st.error(plan_dl["error"])
                else:
                    files = plan_dl["files"]
                    total = files["bytes"].sum()
                    st.dataframe(files[["file", "MB"]], hide_index=True, height=180,
                                 column_config={"MB": st.column_config.NumberColumn(format="%.2f")})
                    st.write(f"**{len(files)} files, {total / 1e6:.1f} MB in total.**")
                    if st.button(f"Download {len(files)} files ({total / 1e6:.1f} MB)", type="primary",
                                 disabled=job_running()):
                        steps = [runner.Step("Download from OpenNeuro", runner.fetch_command(
                            dataset_id, plan_dl["subject"], plan_dl["run"]), "fetch")]
                        if plan_dl["run"]:
                            steps.append(runner.Step("Every run's events files (for the labels)",
                                                     runner.fetch_command(dataset_id, plan_dl["subject"],
                                                                          metadata_only=True), "fetch"))
                        start_job(steps, {"set_folder": (dataset_id, data.default_folder(dataset_id))})
                        st.rerun()

# ---------------------------------------------------------------------------
# Sidebar 2 · Pipeline
# ---------------------------------------------------------------------------
sb.header("2 · Pipeline")
do_offline = sb.checkbox("Offline detector (first run)", value=True, key="do_offline",
                         help="pipeline/first_run.py: clean -> band power -> labels -> Rules vs LR "
                              "vs LDA, each against chance")
with sb.container(border=True):
    artifact = st.selectbox("Artifact method", ["both", "threshold", "ica", "none"], key="artifact",
                            disabled=not do_offline,
                            help="clean_eeg.py: ICA for blinks, then drop windows over the "
                                 "peak-to-peak threshold (both), one of them, or none")
    rule = st.radio("Labels rule", ["default", "lapse-only"], horizontal=True, key="rule",
                    help="lapse-only: only missed and late targets count as distracted. Also used "
                         "to score the replay.")
    permutations = st.radio("Chance test permutations", [0, 50, 200], index=2, horizontal=True,
                            key="permutations", disabled=not do_offline,
                            help="Labels slid in time and the models re-run this many times. "
                                 "0 skips it (fast, no p-values).")
    reuse = st.checkbox("Reuse this run's band power table if it is already made", value=True,
                        key="reuse", disabled=not do_offline,
                        help="Skips the cleaning step. Untick it after changing the artifact method.")

do_replay = sb.checkbox("Real-time replay", value=False, key="do_replay",
                        help="python -m realtime.replay: calibrate, then play the run through the "
                             "live code (8 channels, 250 Hz, a result every 0.5 s, buzz after K)")
calib_options = [FIRST_120]
if recording is not None:
    others = [r for r in data.recordings_for(cached_recordings(str(root)), recording.subject)
              if r.path != recording.path and r.task == recording.task]
    calib_options = [r.path.name for r in others] + [FIRST_120]
    before = [r.path.name for r in others if data.natural_key(r.run) < data.natural_key(recording.run)]
    calib_default = calib_options.index(before[-1]) if before else len(calib_options) - 1
else:
    others, calib_default = [], 0
with sb.container(border=True):
    calib_name = st.selectbox("Calibrate on", calib_options, index=calib_default,
                              key=f"calib_{recording.path.name if recording else 'none'}",
                              disabled=not do_replay,
                              format_func={FIRST_120: FIRST_120,
                                           **{r.path.name: r.label for r in others}}.get)
    scorer = st.radio("Scorer", ["rules", "lr", "lda"], horizontal=True, key="scorer",
                      disabled=not do_replay,
                      help="lr / lda are trained on the labelled calibration windows")
    c1, c2 = st.columns(2)
    k = c1.number_input("K (updates in a row)", 1, 20, 3, key="k", disabled=not do_replay)
    cooldown = c2.number_input("Cooldown (s)", 0, 600, 60, step=10, key="cooldown",
                               disabled=not do_replay)
    blink_policy = st.radio("Blink policy", ["auto", "skip", "unmix"], horizontal=True,
                            key="blink_policy", disabled=not do_replay,
                            help="auto: clean blinks with a fixed matrix if skipping them would "
                                 "throw away more than 30% of calibration windows")
    speed_name = st.radio("Speed", list(runner.SPEEDS), horizontal=True, key="speed",
                          disabled=not do_replay,
                          help="Live speeds update the charts every second while it runs")

request = runner.Request(
    dataset=dataset_id, recording=recording, bids_root=root, custom_eeg=custom_eeg,
    custom_labels=custom_labels, line_freq=line_freq, offline=do_offline, artifact=artifact,
    lapse_only=rule == "lapse-only", permutations=permutations, reuse=reuse, replay=do_replay,
    calib=None if calib_name == FIRST_120 else next(r for r in others if r.path.name == calib_name),
    scorer=scorer, k=int(k), cooldown=float(cooldown), blink_policy=blink_policy,
    speed=runner.SPEEDS[speed_name])
steps, notes = runner.plan(request)
for note in notes:
    sb.info(note)
if sb.button("Run", type="primary", disabled=job_running() or not steps, width="stretch"):
    state.view_override = None     # show what this run makes
    start_job(steps)
    st.rerun()
if steps:
    with sb.expander("Commands that will run"):
        for s in steps:
            st.code(runner.shown(s.command), language="bash", wrap_lines=True)


# ---------------------------------------------------------------------------
# What the tabs show: the sidebar's recording, or something picked in History
# ---------------------------------------------------------------------------
ALL_RUNS = cached_runs(str(data.OUTPUTS))
lapse_only = rule == "lapse-only"


def sidebar_view():
    """The processed run and newest session for the sidebar's recording."""
    if dataset_id == data.CUSTOM:
        if custom_eeg is None:
            return None, None
        ds_id, subject = runner.custom_ids(custom_eeg)
        run = data.processed_run(ds_id, subject, data.run_name_for(custom_eeg))
        user, file_name = data.pseudonym(custom_eeg.name), custom_eeg.name
    else:
        if recording is None:
            return None, None
        run = data.processed_run(dataset_id, recording.subject, recording.run_name, lapse_only)
        user, file_name = f"{dataset_id}-sub-{recording.subject}", recording.path.name
    sessions = [s for s in data.find_sessions(data.SESSIONS, user) if s.file == file_name]
    return run, (sessions[0].folder if sessions else None)


if state.view_override:
    VIEW_RUN, VIEW_SESSION = state.view_override["run"], state.view_override["session"]
else:
    VIEW_RUN, VIEW_SESSION = sidebar_view()
RUN = run_files(VIEW_RUN)
SESSION = data.load_session(VIEW_SESSION) if VIEW_SESSION else None


# ---------------------------------------------------------------------------
# Shared pieces of the tabs
# ---------------------------------------------------------------------------
def pct(value, digits=1):
    return "n/a" if value is None or pd.isna(value) else f"{100 * value:.{digits}f}%"


def results_display(results):
    """The results table with percentages, as in the README."""
    f = results.copy()
    out = pd.DataFrame({
        "model": f["model"],
        "balanced acc": 100 * f["balanced_acc"],
        "caught focused": 100 * f["caught_focused"],
        "caught distracted": 100 * f["caught_distracted"],
        "chance (null mean)": 100 * f["chance_balanced_acc"],
        "p": f["p_value"],
        "windows": f["n_windows"],
    })
    config = {c: st.column_config.NumberColumn(format="%.1f%%") for c in
              ("balanced acc", "caught focused", "caught distracted", "chance (null mean)")}
    config["p"] = st.column_config.NumberColumn(format="%.3f")
    return out, config


def session_parts(session):
    """(timeline, buzz outcomes, summary) of a session, computed from its files."""
    windows = data.session_windows(session)
    timeline = data.replay_timeline(windows, session.labels)
    buzzes = data.buzz_outcomes(data.session_buzzes(session.events), session.labels, session.k)
    summary = data.replay_summary(timeline, data.session_buzzes(session.events), session.labels,
                                  session.k, session.stream_seconds)
    return timeline, buzzes, summary


def replay_metrics(summary, session):
    cols = st.columns(5)
    cols[0].metric("Coverage", pct(summary["coverage"]),
                   help="Share of labelled windows the replay scored (not skipped as unknown)")
    cols[1].metric("Balanced accuracy", pct(summary["balanced_accuracy"]),
                   help="Mean of caught focused and caught distracted, on scored windows. Chance = 50%")
    cols[2].metric("Buzzes", f"{summary['buzzes']}")
    cols[3].metric("False alarms / hour",
                   "n/a" if pd.isna(summary["false_alarms_per_hour"]) else
                   f"{summary['false_alarms_per_hour']:.1f}",
                   help="Buzzes whose deciding window is labelled focused, per hour of recording")
    cols[4].metric("Drift → buzz (median)",
                   "n/a" if pd.isna(summary["drift_to_buzz_median_s"]) else
                   f"{summary['drift_to_buzz_median_s']:.2f} s",
                   help=f"For each labelled distracted stretch of at least K = {session.k} windows: "
                        "from the centre of its first window to the first buzz inside it (stream time)")
    if session.labels is None:
        st.caption(f"No labels for this session ({session.labels_source}), so only the buzzes are known.")
    else:
        st.caption(f"{summary['stretches_buzzed']} of {summary['distracted_stretches']} labelled "
                   f"distracted stretches (≥ K = {session.k} windows) got a buzz. "
                   f"{summary['n_scored']} of {summary['n_labelled']} labelled windows scored; "
                   f"{summary['skipped_pct']:.0f}% of all windows skipped. Labels: {session.labels_source}.")


def session_title(session):
    meta = session.meta
    prof = meta.get("profile") or {}
    cal = ((meta.get("replay") or {}).get("calibration") or {})
    cal_text = cal.get("file") or "?"
    if cal.get("stop_s"):
        cal_text += f", first {cal['stop_s']:g} s"
    running = " · **running**" if session.running else ""
    return (f"Replay of **{session.info.file}** · session {session.info.session_id} "
            f"({session.info.user_id}) · {prof.get('scorer')} scorer, profile "
            f"{prof.get('model_version')} · calibrated on {cal_text}{running}")


def timeline_view(timeline, *, kind, threshold, title, buzzes=None, skipped_column=None, key="tl"):
    """The timeline chart plus its agreement numbers and table view."""
    domain = (0, 1) if kind in ("probability", "score") else None
    th_text = "threshold (fixed in advance)" if kind == "z" else "threshold"
    chart = charts.timeline_chart(timeline, mode=MODE, output_title=title, output_domain=domain,
                                  threshold=threshold, threshold_text=th_text, buzzes=buzzes,
                                  skipped_column=skipped_column)
    st.altair_chart(chart, width="stretch", key=key)
    st.caption("Drag to pan, scroll to zoom (all rows move together), double-click to reset. "
               "Hover the middle row for each window's numbers.")
    acc = data.agreement(timeline["label"], timeline["predicted"])
    cols = st.columns(5)
    cols[0].metric("Balanced accuracy", pct(acc["balanced_accuracy"]))
    cols[1].metric("Caught focused", pct(acc["recall_focused"]))
    cols[2].metric("Caught distracted", pct(acc["recall_distracted"]))
    cols[3].metric("Coverage", pct(acc["coverage"]),
                   help="Scored share of the labelled windows")
    cols[4].metric("Windows scored", f"{acc['n_scored']} / {acc['n_labelled']}",
                   help="Windows the detector scored / windows that have a label")
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Confusion matrix** (windows; rows = true label)")
        st.dataframe(acc["confusion"], width="stretch")
    with right, st.expander("Table view: every window"):
        cols_shown = [c for c in ("window_start", "t", "label_name", "output", "predicted_name",
                                  "agreement", "status", "quality") if c in timeline.columns]
        st.dataframe(timeline[cols_shown], hide_index=True, height=300, width="stretch")


# ---------------------------------------------------------------------------
# Live monitor: while a job runs, read its output and session folder every second
# ---------------------------------------------------------------------------
@st.fragment(run_every=1.0)
def live_panel():
    job = state.job
    if job is None:
        return
    if job.done:
        st.rerun(scope="app")     # finished: redraw everything with the new files
    step_no = job.steps.index(job.current) + 1 if job.current in job.steps else 1
    elapsed = time.time() - (job.started_at or time.time())
    with st.status(f"Running {job.current.name if job.current else '...'} (step {step_no} of "
                   f"{len(job.steps)}, {elapsed:.0f} s)", state="running", expanded=True):
        st.code("\n".join(job.lines[-14:]) or "starting ...", language="text")
        if st.button("Stop", key="stop_job"):
            job.stop()
    if job.session_folder and Path(job.session_folder).is_dir():
        live = data.load_session(job.session_folder)
        if live.scores is None or not len(live.scores):
            st.caption("Live monitor: waiting for the first windows ...")
            return
        timeline, buzzes, summary = session_parts(live)
        st.subheader("Live monitor")
        newest = timeline.iloc[-1]
        cols = st.columns(6)
        cols[0].metric("Stream time", f"{newest['window_start'] + data.WINDOW_SECONDS:.0f} s")
        now = {data.FOCUSED: "focused", data.DISTRACTED: "drifting"}.get(newest["predicted_name"], "skipped")
        cols[1].metric("Now", now, help="The detector's state for the newest window (skipped: "
                                        f"{newest.get('quality', '')})" if now == "skipped" else
                       "The detector's state for the newest window")
        cols[2].metric("Focus score", "n/a" if pd.isna(newest["output"]) else f"{newest['output']:.2f}")
        cols[3].metric("Windows skipped", f"{summary['skipped_pct']:.0f}%")
        cols[4].metric("Buzzes", f"{summary['buzzes']}")
        cols[5].metric("Balanced acc so far", pct(summary["balanced_accuracy"]))
        timeline_view(timeline, kind="score", threshold=live.threshold,
                      title="focus score (1 = focused)", buzzes=buzzes, skipped_column="quality",
                      key="live_tl")
        long = data.band_power_long(live.features)
        if len(long):
            st.altair_chart(charts.band_power_chart(long, mode=MODE), width="stretch", key="live_bp")
        steps_ms = data.latency_steps(live.latency)
        if len(steps_ms) and steps_ms["n"].max() > 0:
            st.dataframe(steps_ms, hide_index=True)


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("Project FOCUS: detector vs labels")
job = state.job
if job_running():
    live_panel()
elif job is not None:
    ok = not job.failed and not job.stopped
    took = (job.finished_at or time.time()) - (job.started_at or time.time())
    message = (f"Finished {len(job.steps)} step(s) in {took:.0f} s." if ok else
               "Stopped." if job.stopped else "A step failed: see the log.")
    (st.success if ok else st.error)(message)
    with st.expander("Log of the last run", expanded=not ok):
        st.code("\n".join(job.lines[-400:]), language="text")

where = []
if VIEW_RUN is not None:
    where.append(f"offline run `{data.short_path(VIEW_RUN.detector_dir)}`")
if VIEW_SESSION is not None:
    where.append(f"replay session `{data.short_path(VIEW_SESSION)}`")
if where:
    st.caption("Showing " + " and ".join(where)
               + (" (picked in History)." if state.view_override else "."))
else:
    st.info("Nothing processed for this recording yet. Pick the options in the sidebar and press "
            "**Run**, or open a past result in the History tab.")
if state.view_override and st.button("Back to the sidebar's recording"):
    state.view_override = None
    st.rerun()

tab_summary, tab_timeline, tab_signal, tab_session, tab_cross, tab_history = st.tabs(
    ["Summary vs chance", "Timeline: detector vs labels", "Signal", "Real-time session",
     "Across runs", "History"])

# --- a. Summary vs chance --------------------------------------------------
with tab_summary:
    results = RUN.get("results")
    if VIEW_RUN is not None and results is not None and len(results):
        st.subheader(f"Offline detector · {VIEW_RUN.label}")
        table, config = results_display(results)
        st.dataframe(table, hide_index=True, column_config=config, width="stretch")
        st.altair_chart(charts.accuracy_chart(results, mode=MODE), width="stretch", key="acc")
        for _, row in results.iterrows():
            st.markdown(f"- {data.chance_sentence(row)}")
        n_perm = int(results["n_permutations"].max()) if "n_permutations" in results else 0
        st.caption(f"Chance is measured, not assumed: each model is re-scored on {n_perm} copies "
                   "of the labels slid in time (runs of labels stay runs, but no longer line up "
                   "with the EEG). p = the share of slides that did at least as well. "
                   "Cross-validation uses contiguous blocks of time, never shuffled.")
    elif VIEW_RUN is not None:
        st.info("This run has a band power table but no detector results yet: run the offline "
                "detector.")
    if SESSION is not None:
        st.subheader("Real-time replay")
        st.markdown(session_title(SESSION))
        _, _, summary = session_parts(SESSION)
        replay_metrics(summary, SESSION)
        if not pd.isna(summary["balanced_accuracy"]):
            verdict = "above" if summary["balanced_accuracy"] > 0.5 else "not above"
            st.markdown(f"- Replay: {pct(summary['balanced_accuracy'])} balanced accuracy on "
                        f"{summary['n_scored']} scored windows vs chance 50% → {verdict} 50%. "
                        "The replay has no chance test of its own, so treat a few points either "
                        "side of 50% as chance.")
    if VIEW_RUN is None and SESSION is None:
        st.write("No results to show yet.")

# --- b. Timeline -------------------------------------------------------------
with tab_timeline:
    options = []
    if VIEW_RUN is not None and RUN.get("predictions") is not None:
        options += list(data.MODELS)
    if SESSION is not None:
        options.append(REPLAY_CHOICE)
    if not options:
        if VIEW_RUN is not None:
            st.info("This run has no predictions.csv: it was made before the detector saved one. "
                    "Run the offline detector again (keep 'Reuse this run's band power table' "
                    "ticked, so only the detector runs).")
        else:
            st.write("Run the pipeline, or pick a past result in History.")
    else:
        choice = st.radio("Model", options, horizontal=True, key="timeline_model")
        if choice == REPLAY_CHOICE:
            st.markdown(session_title(SESSION))
            timeline, buzzes, _ = session_parts(SESSION)
            timeline_view(timeline, kind="score", threshold=SESSION.threshold,
                          title="focus score (1 = focused)", buzzes=buzzes,
                          skipped_column="quality", key="tl_replay")
            st.caption("The I-4 focus score of every replayed window against the dataset's "
                       "labels. Skipped windows (state unknown) have no score and count as not "
                       "scored. Buzz lines are at the stream time the buzz was sent.")
        else:
            info = RUN.get("info") or {}
            table = RUN.get("table")
            timeline = data.offline_timeline(
                RUN["predictions"], RUN.get("labels"), choice, duration_s=info.get("duration_s"),
                table_windows=None if table is None else table["window_start"].unique())
            kind = data.MODELS[choice][2]
            title = "P(focused)" if kind == "probability" else "rules score (baseline spreads)"
            st.markdown(f"**{VIEW_RUN.label}** · {choice}")
            timeline_view(timeline, kind=kind, threshold=0.5 if kind == "probability" else 0.0,
                          title=title, skipped_column="status", key="tl_offline")
            st.caption("Out-of-fold predictions from predictions.csv: each window is predicted by "
                       "a model that never saw it or the windows overlapping it, so these are the "
                       "same calls the results table is computed from. Windows with no label, or "
                       "thrown out by the artifact step, are not scored.")

# --- c. Signal ---------------------------------------------------------------
with tab_signal:
    sources = []
    if VIEW_RUN is not None and RUN.get("table") is not None:
        sources.append("Offline band power table (every channel, cleaned)")
    if SESSION is not None and SESSION.features is not None:
        sources.append("Real-time replay features (8 channels)")
    if not sources:
        st.write("No band power to show yet.")
    else:
        source = st.radio("Source", sources, horizontal=True, key="signal_source")
        offline = source.startswith("Offline")
        table = RUN["table"] if offline else SESSION.features
        channel = st.selectbox("Channel", ["mean of all channels", *data.channels_in(table)],
                               key="signal_channel")
        long = data.band_power_long(table, None if channel.startswith("mean") else channel)
        if offline:
            info = RUN.get("info") or {}
            summary, blame, missing = data.offline_dropped(info.get("duration_s"), table,
                                                           RUN.get("dropped"))
            st.altair_chart(charts.band_power_chart(long, mode=MODE, dropped=missing,
                                                    dropped_title="dropped (artifact)"),
                            width="stretch", key="bp_offline")
            cols = st.columns(3)
            cols[0].metric("Windows in the recording", f"{summary['windows']}")
            cols[1].metric("Dropped by the artifact step",
                           f"{summary['dropped']} ({summary['dropped_pct']:.1f}%)")
            cols[2].metric("Line frequency (notch)", f"{info.get('line_freq', 'n/a')} Hz")
            if len(blame):
                st.markdown("**Why:** peak-to-peak over 3× that channel's median in at least one "
                            "channel. How often each channel was over its limit:")
                st.altair_chart(charts.hbar_chart(blame.head(15), "channel", "windows", mode=MODE,
                                                  title="dropped windows it was over the limit in",
                                                  fmt="d"), width="stretch", key="blame")
            st.caption("Blinks are counted only by the real-time path (run a replay to see them "
                       "per minute). Offline, ICA removes eye components before the threshold step.")
        else:
            quality = data.window_quality(SESSION.features)
            skipped_ws = quality.loc[quality["quality"] != "ok", "window_start"]
            st.altair_chart(charts.band_power_chart(long, mode=MODE, dropped=skipped_ws,
                                                    dropped_title="skipped"),
                            width="stretch", key="bp_session")
            reasons = data.skip_reasons(quality["quality"])
            left, right = st.columns(2)
            with left:
                st.markdown(f"**Windows skipped, by reason** ({len(quality)} windows)")
                if len(reasons):
                    st.altair_chart(charts.hbar_chart(reasons, "reason", "pct", mode=MODE,
                                                      title="% of all windows", fmt=".1f"),
                                    width="stretch", key="skips_signal")
                else:
                    st.write("None skipped.")
            with right:
                blinks = data.blinks_per_minute(quality)
                st.markdown("**Blinks per minute** (frontal channels)")
                if len(blinks):
                    st.altair_chart(charts.blinks_chart(blinks, mode=MODE), width="stretch",
                                    key="blinks")
    images = data.images_of(VIEW_RUN.run_dir if VIEW_RUN else None,
                            VIEW_RUN.detector_dir if VIEW_RUN else None, VIEW_SESSION)
    for name, path in images.items():
        with st.expander(f"Saved plot: {name}"):
            st.image(str(path), width="stretch")

# --- d. Real-time session ----------------------------------------------------
with tab_session:
    if SESSION is None:
        st.write("No replay for this recording yet. Tick **Real-time replay** in the sidebar and "
                 "press Run, or pick a past session in History.")
    else:
        st.markdown(session_title(SESSION))
        timeline, buzzes, summary = session_parts(SESSION)
        replay_metrics(summary, SESSION)
        st.markdown("**Buzzes**, judged by the label of the window that decided each one")
        if len(buzzes):
            shown = buzzes.rename(columns={"t_stream": "buzz at (s)", "window_start": "deciding window_start (s)",
                                           "deciding_label": "its label",
                                           "drift_to_buzz_s": "drift → buzz (s)"})
            st.dataframe(shown[["cmd_id", "buzz at (s)", "deciding window_start (s)", "its label",
                                "outcome", "drift → buzz (s)", "dismissed"]],
                         hide_index=True, width="stretch")
        else:
            st.write("No buzzes in this session.")
        left, right = st.columns(2)
        with left:
            st.markdown("**Latency per buzz, step by step** (median, ms)")
            steps_ms = data.latency_steps(SESSION.latency)
            if len(steps_ms) and steps_ms["n"].max() > 0:
                st.altair_chart(charts.hbar_chart(steps_ms, "step", "median_ms", mode=MODE,
                                                  title="median (ms)", fmt=".2f",
                                                  sort=list(steps_ms["step"])),
                                width="stretch", key="latency")
                st.dataframe(steps_ms, hide_index=True, width="stretch",
                             column_config={"median_ms": st.column_config.NumberColumn(format="%.2f"),
                                            "p95_ms": st.column_config.NumberColumn(format="%.2f")})
                st.caption("t0 newest sample of the deciding window · t1 laptop received it · "
                           "t2 band power ready · t3 decision · t4 buzz sent · t5 wristband ACK. "
                           "In a fast replay the 'board' runs ahead, so t0 = t1.")
            else:
                st.write("No buzzes, so no latency rows.")
        with right:
            st.markdown("**Windows skipped, by reason**")
            quality = data.window_quality(SESSION.features)
            reasons = data.skip_reasons(quality["quality"]) if len(quality) else pd.DataFrame()
            if len(reasons):
                st.altair_chart(charts.hbar_chart(reasons, "reason", "pct", mode=MODE,
                                                  title="% of all windows", fmt=".1f"),
                                width="stretch", key="skips_session")
                st.dataframe(reasons, hide_index=True, width="stretch",
                             column_config={"pct": st.column_config.NumberColumn(format="%.1f%%")})
        report = SESSION.report or {}
        profile = report.get("profile") or {}
        blink = profile.get("blink_policy") or {}
        meta_profile = SESSION.meta.get("profile") or {}
        settings = SESSION.meta.get("settings") or {}
        rows = {
            "profile": meta_profile.get("model_version"),
            "scorer": meta_profile.get("scorer"),
            "threshold": meta_profile.get("threshold"),
            "K / cooldown / snooze": f"{settings.get('k')} / {settings.get('cooldown_s')} s / "
                                     f"{settings.get('snooze_s')} s",
            "notch": f"{settings.get('line_freq')} Hz",
            "blink policy": f"{blink.get('policy', meta_profile.get('blink_policy'))} "
                            f"(asked: {blink.get('requested', 'n/a')})",
            "blinks would skip (calibration)":
                pct((blink.get("calibration_blink_skip_share") or {}).get("before")),
            "after unmixing": pct((blink.get("calibration_blink_skip_share") or {}).get("after")),
            "eye components removed": ", ".join(map(str, blink.get("removed") or [])) or "none",
            "blinks per minute": f"{report.get('blinks_per_min', float('nan')):.1f}"
                                 if report else "n/a (still running)",
            "calibration windows clean": f"{(profile.get('calibration') or {}).get('clean_windows')} of "
                                         f"{(profile.get('calibration') or {}).get('windows')}"
                                         if profile else "n/a",
            "calibration test balanced acc": pct((profile.get("test_scores") or {}).get("balanced_accuracy")),
        }
        st.markdown("**Blink policy and profile**")
        st.dataframe(pd.DataFrame({"setting": list(rows), "value": [str(v) for v in rows.values()]}),
                     hide_index=True, width="stretch")
        if (VIEW_SESSION / "summary.png").exists():
            with st.expander("summary.png (saved by the replay)"):
                st.image(str(VIEW_SESSION / "summary.png"), width="stretch")

# --- e. Across runs ----------------------------------------------------------
with tab_cross:
    if VIEW_RUN is not None:
        cr_dataset, cr_subject = VIEW_RUN.dataset, VIEW_RUN.subject
        cr_lapse = VIEW_RUN.rule == "lapse-only"
    elif recording is not None:
        cr_dataset, cr_subject, cr_lapse = dataset_id, recording.subject, lapse_only
    else:
        cr_dataset = cr_subject = None
        cr_lapse = False
    if cr_dataset is None:
        st.write("Pick a subject first.")
    else:
        subject_dir = data.subject_output_dir(cr_dataset, cr_subject)
        rule_name = "lapse-only" if cr_lapse else "default"
        runs = [r for r in data.runs_of_subject(ALL_RUNS, cr_dataset, cr_subject, rule_name)
                if (r.detector_dir / "labels.csv").exists()]
        st.markdown(f"**{cr_dataset} sub-{cr_subject}** · {rule_name} labels · "
                    f"{len(runs)} processed run(s) with labels")
        if len(runs) < 2:
            st.info("Leave-one-run-out needs at least 2 processed runs of this subject. Run the "
                    "offline detector on more runs first.")
        else:
            if st.button(f"Run cross-run evaluation ({len(runs)} runs, {permutations} permutations)",
                         disabled=job_running()):
                start_job([runner.Step("Cross-run evaluation", runner.cross_run_command(
                    subject_dir, lapse_only=cr_lapse, permutations=permutations), "cross_run")])
                st.rerun()
        summary_cr, per_run = data.load_cross_run(subject_dir, cr_lapse)
        if summary_cr is not None:
            st.markdown("Each run takes a turn as the test run; LR and LDA train on all the other "
                        "runs, the rules use the run's own first minute of clean windows "
                        "as baseline.")
            shown = summary_cr.rename(columns={"mean_balanced_acc": "balanced_acc"})
            table, config = results_display(shown.assign(n_permutations=0))
            table["runs with p < 0.05"] = summary_cr["runs_above_chance_p05"].astype(str) + \
                " of " + summary_cr["n_runs"].astype(str)
            st.dataframe(table, hide_index=True, column_config=config, width="stretch")
            for _, row in shown.iterrows():
                st.markdown(f"- {data.chance_sentence(row).replace('this recording', 'held-out runs (mean)')}")
            if per_run is not None and len(per_run):
                st.altair_chart(charts.cross_run_chart(per_run, mode=MODE), key="cross")
                with st.expander("Table view: every held-out run"):
                    st.dataframe(per_run, hide_index=True, width="stretch")
            st.caption(f"Files: {data.short_path(subject_dir)}/cross_run_results"
                       f"{'_lapse-only' if cr_lapse else ''}.csv and cross_run_per_run*.csv")
        elif len(runs) >= 2:
            st.write("No cross-run results yet: press the button above.")

# --- f. History & profile ----------------------------------------------------
with tab_history:
    st.markdown("Open any processed run or past session in the tabs above, without re-running "
                "anything.")

    def show(run, session_folder):
        state.view_override = {"run": run, "session": session_folder}

    st.subheader("Processed runs (outputs/)")
    if not ALL_RUNS:
        st.write("None yet.")
    else:
        rows = []
        for r in ALL_RUNS:
            res = data.load_results(r.detector_dir)
            lr = res.set_index("model").loc["Logistic regression"] if res is not None and \
                "Logistic regression" in set(res["model"]) else None
            rows.append({"run": r.label, "predictions.csv": "yes" if r.has_predictions else "no",
                         "LR balanced acc": np.nan if lr is None else 100 * lr["balanced_acc"],
                         "LR p": np.nan if lr is None else lr["p_value"],
                         "windows": np.nan if lr is None else lr["n_windows"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=240,
                     column_config={"LR balanced acc": st.column_config.NumberColumn(format="%.1f%%"),
                                    "LR p": st.column_config.NumberColumn(format="%.3f")})
        labels_ = [r.label for r in ALL_RUNS]
        picked_run = st.selectbox("Processed run", labels_, key="history_run")
        st.button("Show this run in the tabs", key="show_run", on_click=show,
                  args=(ALL_RUNS[labels_.index(picked_run)], None))

    st.subheader("Real-time sessions (sessions/)")
    all_sessions = data.find_sessions(data.SESSIONS)
    if not all_sessions:
        st.write("None yet.")
    else:
        users = sorted({s.user_id for s in all_sessions})
        default_user = f"{dataset_id}-sub-{recording.subject}" if recording is not None else users[0]
        user = st.selectbox("User (a pseudonym, never a name)", users,
                            index=users.index(default_user) if default_user in users else 0,
                            key="history_user")
        sessions = [s for s in all_sessions if s.user_id == user]
        overview = data.session_overview(sessions)
        shown = overview.drop(columns=["folder", "user"]).copy()
        for c in ("balanced_accuracy", "coverage", "dismiss_rate"):
            shown[c] = 100 * shown[c]
        st.dataframe(shown, hide_index=True, width="stretch", height=240, column_config={
            "balanced_accuracy": st.column_config.NumberColumn("balanced acc", format="%.1f%%"),
            "coverage": st.column_config.NumberColumn(format="%.1f%%"),
            "dismiss_rate": st.column_config.NumberColumn("dismiss rate", format="%.0f%%"),
            "skipped_pct": st.column_config.NumberColumn("skipped", format="%.1f%%"),
            "minutes": st.column_config.NumberColumn(format="%.1f"),
            "false_alarms_per_hour": st.column_config.NumberColumn("false alarms / h", format="%.1f"),
            "started": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")})
        if len(overview) >= 2:
            st.markdown("**Trends across this user's sessions** (one point per session)")
            st.altair_chart(charts.trend_chart(overview, mode=MODE), width="stretch", key="trend")
        names = [s.label for s in sessions]
        picked = st.selectbox("Session", names, key="history_session")
        chosen = sessions[names.index(picked)]
        # Show the offline run of the same recording next to it, when there is one
        st.button("Show this session in the tabs", key="show_session", on_click=show,
                  args=(data.session_run(chosen), chosen.folder))
        preview = data.load_session(chosen.folder)
        if preview.scores is not None and len(preview.scores):
            st.markdown("**Focus curve** of this session (score every 0.5 s, and its 30 s average)")
            tl = data.replay_timeline(data.session_windows(preview), preview.labels)
            st.altair_chart(charts.focus_curve_chart(tl, mode=MODE, threshold=preview.threshold),
                            width="stretch", key="curve")
        versions = data.profile_versions(user)
        if len(versions) > 1 or "created" in versions.columns:
            st.markdown(f"**Profile versions of {user}** (profiles/{user}/vN, a new one per calibration)")
            st.dataframe(versions, hide_index=True, width="stretch")

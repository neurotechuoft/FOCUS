"""
Project FOCUS · Dashboard · running the pipeline from the dashboard

The dashboard never does the pipeline's work itself. It runs the same
scripts you would type in a terminal, as subprocesses, and shows their output:

    python pipeline/first_run.py ...          the offline detector
    python -m realtime.replay ...             the real-time replay
    python detection/cross_run_eval.py ...    train on some runs, test on another
    python pipeline/fetch_openneuro.py ...    download from OpenNeuro

Each one runs with this Python (sys.executable, so the same virtual
environment), from the repo folder, with its arguments as a list (never one
shell string, so a folder name with spaces or symbols can't turn into a
command). Their output streams back line by line, so the screen can show
progress while they run, and everything they write lands where it always
does: outputs/, data/, sessions/ and profiles/ (all ignored by git).

    steps, notes = plan(request)     # which commands, in which order
    job = Job(steps).start()         # runs them one by one on a background thread
    job.lines, job.done, job.failed  # read these from the screen every second
    job.session_folder               # the replay's session folder, once it exists

No Streamlit in here either, so the command builders are tested in CI.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import data

PYTHON = sys.executable
REPO = data.REPO
CALIBRATION_SECONDS = 120      # "first 120 s of this run" calibration
SPEEDS = {"fast as possible": None, "live 1x": 1.0, "live 4x": 4.0}


def arg_path(path, repo=REPO):
    """A path for a command line: relative to the repo when it is inside it
    (shorter, and the same on everyone's computer), absolute otherwise."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(repo).resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def shown(command):
    """A command as you would type it in a terminal ("python ..." instead of
    the full path to this Python, quotes around paths with spaces). Only for
    showing; the dashboard always runs the argument list itself."""
    args = ["python", *command[1:]]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


# ---------------------------------------------------------------------------
# Command builders: each returns an argument list
# ---------------------------------------------------------------------------
def first_run_command(dataset, subject, run=None, *, bids_root=None, eeg=None, labels=None,
                      random_labels=False, task=None, session=None, artifact="both",
                      lapse_only=False, permutations=200, reuse=True, line_freq=None):
    cmd = [PYTHON, "pipeline/first_run.py", "--dataset", dataset, "--subject", str(subject)]
    if run:
        cmd += ["--run", str(run)]
    if task:
        cmd += ["--task", str(task)]
    if session:
        cmd += ["--session", str(session)]
    if eeg:
        cmd += ["--eeg", arg_path(eeg)]
    elif bids_root:
        cmd += ["--bids-root", arg_path(bids_root)]
    if labels:
        cmd += ["--labels", arg_path(labels)]
    elif random_labels:
        cmd += ["--random-labels"]
    if lapse_only:
        cmd += ["--lapse-only"]
    if line_freq:
        cmd += ["--line-freq", f"{float(line_freq):g}"]
    cmd += ["--artifact", artifact, "--permutations", str(int(permutations))]
    if reuse:
        cmd += ["--reuse"]
    return cmd


def replay_command(eeg, *, labels=None, calib_file=None, calib_labels=None,
                   calib_seconds=CALIBRATION_SECONDS, scorer="rules", k=3, cooldown=60.0,
                   blink_policy="auto", speed=None, line_freq=None, user_id=None):
    """speed None = as fast as possible, 1 = live 1x (--realtime), X = --speed X."""
    cmd = [PYTHON, "-m", "realtime.replay", arg_path(eeg)]
    if calib_file:
        # Calibrate on all of another run, then replay all of this one
        cmd += ["--calib-file", arg_path(calib_file), "--calib-seconds", "0"]
        if calib_labels:
            cmd += ["--calib-labels", arg_path(calib_labels)]
    else:
        cmd += ["--calib-seconds", f"{float(calib_seconds):g}"]
    if labels:
        cmd += ["--labels", arg_path(labels)]
    cmd += ["--scorer", scorer, "--k", str(int(k)), "--cooldown", f"{float(cooldown):g}",
            "--blink-policy", blink_policy]
    if line_freq:
        cmd += ["--line-freq", f"{float(line_freq):g}"]
    if user_id:
        cmd += ["--user-id", user_id]
    if speed is not None:
        cmd += ["--realtime"]
        if float(speed) != 1.0:
            cmd += ["--speed", f"{float(speed):g}"]
    return cmd


def cross_run_command(subject_dir, *, lapse_only=False, permutations=200):
    cmd = [PYTHON, "detection/cross_run_eval.py", arg_path(subject_dir),
           "--permutations", str(int(permutations))]
    if lapse_only:
        cmd += ["--lapse-only"]
    return cmd


def fetch_command(dataset, subject, run=None, *, metadata_only=False, dest=None):
    cmd = [PYTHON, "pipeline/fetch_openneuro.py", dataset, str(subject),
           "--dest", arg_path(dest or data.DATA)]
    if run:
        cmd += ["--run", str(run), "--one-recording"]
    if metadata_only:
        cmd += ["--metadata-only"]
    return cmd


# ---------------------------------------------------------------------------
# What to run for the sidebar's choices
# ---------------------------------------------------------------------------
@dataclass
class Step:
    name: str                  # shown on screen
    command: list
    kind: str                  # "offline", "replay", "cross_run" or "fetch"


@dataclass
class Request:
    """Everything the sidebar chose."""
    dataset: str                         # an OpenNeuro id, or data.CUSTOM
    recording: data.Recording | None = None
    bids_root: Path | None = None
    custom_eeg: Path | None = None       # "Custom recording"
    custom_labels: Path | None = None
    line_freq: float | None = None
    offline: bool = True
    artifact: str = "both"
    lapse_only: bool = False
    permutations: int = 200
    reuse: bool = True
    replay: bool = False
    calib: data.Recording | None = None  # None = the first 120 s of this run
    scorer: str = "rules"
    k: int = 3
    cooldown: float = 60.0
    blink_policy: str = "auto"
    speed: float | None = None
    outputs_root: Path = field(default=data.OUTPUTS)

    @property
    def custom(self):
        return self.dataset == data.CUSTOM


def custom_ids(eeg):
    """(dataset, subject) for first_run.py when the file isn't from a known
    dataset: its BIDS dataset id and sub- entity when it has them, otherwise
    ds000000 (not a real OpenNeuro dataset) and "custom"."""
    entities = data.parse_recording_name(Path(eeg).name) or {}
    return data.dataset_id_of(Path(eeg).parent) or "ds000000", entities.get("sub", "custom")


def labels_path(dataset, subject, run_name, lapse_only, outputs_root):
    run_dir = data.subject_output_dir(dataset, subject, outputs_root) / run_name
    return (run_dir / "lapse-only" if lapse_only else run_dir) / "labels.csv"


def plan(req):
    """(steps, notes): the commands for this request, in order, and anything
    the screen should tell the user (empty steps + a note = can't run)."""
    steps, notes = [], []
    if req.custom:
        if not req.custom_eeg or not Path(req.custom_eeg).is_file():
            return [], ["Pick an EEG file that exists for the custom recording."]
        dataset, subject = custom_ids(req.custom_eeg)
        labels = Path(req.custom_labels) if req.custom_labels else None
        if labels is not None and not labels.is_file():
            return [], [f"The labels file {labels} doesn't exist."]
        if req.offline:
            steps.append(Step("Offline detector (first run)", first_run_command(
                dataset, subject, eeg=req.custom_eeg, labels=labels, random_labels=labels is None,
                artifact=req.artifact, permutations=req.permutations, reuse=req.reuse,
                line_freq=req.line_freq), "offline"))
            if labels is None:
                notes.append("No labels file: the offline detector runs on random labels "
                             "(a pipeline test, every score should be near 50%).")
        if req.replay:
            if req.scorer != "rules" and labels is None:
                return [], ["The lr and lda scorers learn from labelled calibration windows: "
                            "give a labels file, or use the rules scorer."]
            steps.append(Step("Real-time replay", replay_command(
                req.custom_eeg, labels=labels, scorer=req.scorer, k=req.k, cooldown=req.cooldown,
                blink_policy=req.blink_policy, speed=req.speed, line_freq=req.line_freq),
                "replay"))
        return steps, notes

    rec = req.recording
    if rec is None:
        return [], ["Pick a subject and run first."]
    has_maker = data.datasets().get(req.dataset, data.Dataset(req.dataset, "", "")).has_labels
    if not has_maker:
        notes.append(f"No labels rule for {req.dataset} in detection/make_labels.py, so "
                     "first_run.py stops at the labels step. Use Custom recording with a labels.csv.")

    def first_run_step(recording, permutations, name):
        return Step(name, first_run_command(
            req.dataset, recording.subject, recording.run, bids_root=req.bids_root,
            task=recording.task, session=recording.session, artifact=req.artifact,
            lapse_only=req.lapse_only, permutations=permutations, reuse=req.reuse,
            line_freq=req.line_freq), "offline")

    if req.offline:
        steps.append(first_run_step(rec, req.permutations, "Offline detector (first run)"))
    if req.replay:
        run_labels = labels_path(req.dataset, rec.subject, rec.run_name, req.lapse_only,
                                 req.outputs_root)
        if not req.offline and not run_labels.exists() and has_maker:
            # The replay is scored against this run's labels, which first_run
            # makes (with the events-vs-EEG clock fix). No chance test needed.
            steps.append(first_run_step(rec, 0, f"Labels for {rec.run_name} (first run, no chance test)"))
        calib_labels = None
        if req.calib is not None:
            calib_labels = labels_path(req.dataset, req.calib.subject, req.calib.run_name,
                                       req.lapse_only, req.outputs_root)
            if req.scorer != "rules" and not calib_labels.exists():
                if has_maker:
                    steps.append(first_run_step(req.calib, 0, f"Labels for the calibration run "
                                                              f"{req.calib.run_name}"))
                else:
                    return [], ["The lr and lda scorers need labels for the calibration run."]
        will_have_labels = run_labels.exists() or any(s.kind == "offline" for s in steps)
        steps.append(Step("Real-time replay", replay_command(
            rec.path, labels=run_labels if (will_have_labels and has_maker) else None,
            calib_file=req.calib.path if req.calib is not None else None,
            calib_labels=calib_labels if (req.calib is not None and req.scorer != "rules") else None,
            scorer=req.scorer, k=req.k, cooldown=req.cooldown, blink_policy=req.blink_policy,
            speed=req.speed, line_freq=req.line_freq,
            user_id=f"{req.dataset}-sub-{rec.subject}"), "replay"))
    if not steps:
        notes.append("Tick at least one of the two pipelines.")
    return steps, notes


# ---------------------------------------------------------------------------
# Running: synchronously, or as a background Job the screen polls
# ---------------------------------------------------------------------------
def child_env():
    """The environment for the scripts: unbuffered UTF-8 output (so lines
    arrive as they are printed, on any Windows code page) and plots drawn to
    files, never windows."""
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    return env


def start_process(command, cwd=REPO):
    return subprocess.Popen(
        command, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,   # no keyboard: the replay's "d + Enter" dismiss stays off
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=child_env())


def run_streaming(command, on_line=print, cwd=REPO):
    """Run one command, passing each output line to on_line. Returns the exit code."""
    process = start_process(command, cwd)
    for line in process.stdout:
        on_line(line.rstrip("\n"))
    return process.wait()


_SESSION_LINE = re.compile(r"session folder\s+(?P<path>\S.*?)\s*$")
_RESULTS_LINE = re.compile(r"^Results:\s+(?P<path>\S.*?)\s*$")


class Job:
    """Runs a list of Steps one after another on a background thread.

    The screen reads lines / done / failed / session_folder every second;
    nothing here waits for the screen. stop() ends the running step.
    """

    def __init__(self, steps, cwd=REPO):
        self.steps = list(steps)
        self.cwd = Path(cwd)
        self.lines = []               # every output line so far (list.append is thread-safe)
        self.current = None           # the Step running now
        self.done = False
        self.failed = False
        self.stopped = False
        self.returncodes = []
        self.session_folder = None    # set as soon as the replay prints it
        self.result_folders = []      # first_run's "Results:" folders
        self.started_at = None
        self.finished_at = None
        self._process = None
        self._thread = threading.Thread(target=self._run, name="dashboard-job", daemon=True)

    def start(self):
        self.started_at = time.time()
        self._thread.start()
        return self

    def stop(self):
        self.stopped = True
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()

    @property
    def running(self):
        return self._thread.is_alive()

    def _run(self):
        try:
            for step in self.steps:
                if self.stopped:
                    break
                self.current = step
                self.lines.append(f"$ {shown(step.command)}")
                self.lines.append(f"=== {step.name} ===")
                try:
                    self._process = start_process(step.command, self.cwd)
                except OSError as err:
                    self.lines.append(f"Could not start: {err}")
                    self.failed = True
                    break
                for line in self._process.stdout:
                    self._read(line.rstrip("\n"))
                code = self._process.wait()
                self.returncodes.append(code)
                if code != 0:
                    self.lines.append(f"{step.name} stopped with exit code {code}.")
                    self.failed = True
                    break
        finally:
            self.done = True
            self.finished_at = time.time()

    def _read(self, line):
        self.lines.append(line)
        match = _SESSION_LINE.search(line)
        if match:
            folder = Path(match["path"])
            self.session_folder = folder if folder.is_absolute() else self.cwd / folder
        match = _RESULTS_LINE.match(line)
        if match:
            folder = Path(match["path"])
            self.result_folders.append(folder if folder.is_absolute() else self.cwd / folder)

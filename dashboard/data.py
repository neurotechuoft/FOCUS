"""
Project FOCUS · Dashboard · the data layer

Everything the dashboard knows about datasets, recordings and results lives
here, and none of it needs Streamlit, so the tests run in CI without it:

    python -m pytest tests/test_dashboard_data.py

The screen itself is dashboard/app.py (streamlit run dashboard/app.py).

What is in here:
    DATASETS / datasets()     the datasets the dashboard offers. A dataset with a
                              labels rule in detection/make_labels.py
                              (LABEL_MAKERS) shows up on its own.
    find_recordings()         EEG recordings in a BIDS folder, with subject /
                              session / task / run read from the file names
    find_processed_runs()     what pipeline/first_run.py left in outputs/
    find_sessions()           what realtime.replay left in sessions/
    load_*()                  one loader per result file. A missing file gives
                              None, never an error, because a half-finished run
                              is normal. CSVs being written right now (a live
                              session) are read up to their last complete line.
    offline_timeline()        detector output lined up with the labels, window
    replay_timeline()         by window (window_start on the 0.5 s grid, 3 decimals)
    agreement()               confusion matrix, each class's recall, balanced
                              accuracy and coverage
    distracted_stretches()    runs of windows in a row labelled distracted
    buzz_outcomes()           each buzz: was its deciding window really distracted?

Everything here only reads. The dashboard writes nothing itself: new files
come from the pipeline scripts (see runner.py), into the gitignored outputs/,
data/, sessions/ and profiles/ folders.

Data folders hold data, never code: this file only reads CSV, TSV and JSON
from them, and never imports or runs anything found there.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
# make_labels.py (the labels rules) and fetch_openneuro.py are plain scripts in
# their own folders, like everywhere else in this repo
for _folder in ("detection", "pipeline"):
    if str(REPO / _folder) not in sys.path:
        sys.path.insert(0, str(REPO / _folder))

import make_labels  # noqa: E402  (needs the path set up above)

WINDOW_SECONDS = make_labels.WINDOW_SECONDS   # 2 s windows ...
STEP_SECONDS = make_labels.STEP_SECONDS       # ... a new one every 0.5 s
OUTPUTS = REPO / "outputs"
SESSIONS = REPO / "sessions"
PROFILES = REPO / "profiles"
DATA = REPO / "data"

FOCUSED, DISTRACTED, NO_LABEL = "focused", "distracted", "no label"
RIGHT, WRONG, NOT_SCORED = "right", "wrong", "not scored"
TRUE_ALARM, FALSE_ALARM, UNLABELLED = "true alarm", "false alarm", "unlabelled"
SKIP_REASONS = ["gap", "warmup", "after_buzz", "off_scale", "flat", "blink", "ptp"]  # realtime/replay.py


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Dataset:
    id: str
    title: str
    description: str               # one line: the task, and what the labels mean
    line_freq: float | None = None  # power-line Hz it was recorded at (None = read the sidecar)
    example_subject: str = ""       # a subject to try first in the download box

    @property
    def has_labels(self):
        """True when detection/make_labels.py has a labels rule for this dataset."""
        return self.id in getattr(make_labels, "LABEL_MAKERS", {})


# Datasets we know something about. Add a labels rule to make_labels.LABEL_MAKERS
# and the dataset appears in the dashboard even without an entry here.
KNOWN_DATASETS = {
    "ds006768": Dataset(
        "ds006768", "Multiple Object Monitoring (MOM)",
        "Dots move toward a line; press when a target crosses it. Focused = a fast hit or a "
        "correct no-press; distracted = a miss, a late or early press, a false alarm, or a "
        "hit slower than the person's own mean + 1 SD (detection/make_labels.py).",
        line_freq=50.0, example_subject="24"),
}
CUSTOM = "custom"   # "Custom recording": any EEG file, labels optional


def datasets():
    """{id: Dataset} for the dropdown: the known ones, then any other dataset
    that has a labels rule in make_labels.LABEL_MAKERS."""
    out = dict(KNOWN_DATASETS)
    for dataset_id in getattr(make_labels, "LABEL_MAKERS", {}):
        out.setdefault(dataset_id, Dataset(
            dataset_id, dataset_id, "Labels rule in detection/make_labels.py "
            f"(LABEL_MAKERS['{dataset_id}']). Add a description in dashboard/data.py."))
    return out


DATASETS = datasets()


def default_folder(dataset_id):
    """Where a dataset goes by default: data/<id>, relative to the repo (git ignores data/)."""
    return f"data/{dataset_id}"


def resolve_folder(text, repo=REPO):
    """The folder the user typed: absolute as given, relative = inside the repo.
    Returns None for an empty box."""
    text = (text or "").strip().strip('"').strip("'")
    if not text:
        return None
    path = Path(text).expanduser()
    return path if path.is_absolute() else Path(repo) / path


def short_path(path, repo=REPO):
    """A path to show on screen: relative to the repo when it is inside it."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(repo).resolve()).as_posix()
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Recordings in a BIDS folder
# ---------------------------------------------------------------------------
RECORDING_EXTENSIONS = (".edf", ".bdf", ".set", ".vhdr", ".fif")
_ENTITY = re.compile(r"([a-zA-Z]+)-([a-zA-Z0-9]+)(?=_)")


@dataclass(frozen=True)
class Recording:
    path: Path
    subject: str
    session: str | None = None
    task: str | None = None
    run: str | None = None

    @property
    def stem(self):
        """sub-24_task-MOM_run-04 (what every file of this recording starts with)."""
        return self.path.name.rsplit("_", 1)[0]

    @property
    def run_name(self):
        """task-MOM_run-04: the results folder name pipeline/first_run.py uses."""
        return run_name_for(self.path)

    @property
    def events_path(self):
        return self.path.with_name(f"{self.stem}_events.tsv")

    @property
    def label(self):
        parts = [f"ses-{self.session}" if self.session else None,
                 f"run-{self.run}" if self.run else None,
                 f"task-{self.task}" if self.task else None]
        return " · ".join(p for p in parts if p) or self.path.name


def run_name_for(path):
    """The results folder name pipeline/first_run.py gives a recording:
    "sub-24_task-MOM_run-04_eeg.edf" -> "task-MOM_run-04". Kept identical to
    first_run.main() so the dashboard finds what first_run made."""
    stem = Path(path).name.rsplit("_", 1)[0]
    return stem.split("_", 1)[1] if "_" in stem else stem


def parse_recording_name(name):
    """{"sub": "24", "task": "MOM", "run": "04"} for a BIDS EEG file name, or
    None if it isn't one (it must end in _eeg.<an MNE format>)."""
    lower = name.lower()
    if "_eeg." not in lower or not lower.endswith(RECORDING_EXTENSIONS):
        return None
    entities = dict(_ENTITY.findall(name))
    return entities if "sub" in entities else None


def find_recordings(root):
    """Every EEG recording in a BIDS folder: sub-*/eeg/*_eeg.* and
    sub-*/ses-*/eeg/*_eeg.* (.edf .bdf .set .vhdr .fif). Sorted by subject,
    session, task and run. An empty list if the folder doesn't exist."""
    root = Path(root) if root else None
    if root is None or not root.is_dir():
        return []
    found = []
    for pattern in ("sub-*/eeg/*_eeg.*", "sub-*/ses-*/eeg/*_eeg.*"):
        for path in root.glob(pattern):
            entities = parse_recording_name(path.name)
            if entities is None or not path.is_file():
                continue
            found.append(Recording(path, entities["sub"], entities.get("ses"),
                                   entities.get("task"), entities.get("run")))
    return sorted(set(found), key=lambda r: (natural_key(r.subject), natural_key(r.session),
                                             natural_key(r.task), natural_key(r.run)))


def natural_key(value):
    """Sort "2" before "10", and text after numbers."""
    if value is None:
        return (0, 0, "")
    value = str(value)
    return (1, int(value), "") if value.isdigit() else (2, 0, value)


def subjects_in(recordings):
    return sorted({r.subject for r in recordings}, key=natural_key)


def recordings_for(recordings, subject):
    return [r for r in recordings if r.subject == subject]


def bids_line_freq(root):
    """PowerLineFrequency from the dataset's top-level *_eeg.json sidecar, or None."""
    root = Path(root) if root else None
    if root is None or not root.is_dir():
        return None
    for path in sorted(root.glob("*_eeg.json")):
        info = read_json(path) or {}
        value = info.get("PowerLineFrequency")
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def dataset_id_of(root):
    """ds006768 when the folder (or the one above an EEG file's BIDS tree) is
    named like an OpenNeuro dataset, else None."""
    for part in [Path(root).name, *[p.name for p in Path(root).parents]]:
        if re.fullmatch(r"ds\d{6}", part):
            return part
    return None


# ---------------------------------------------------------------------------
# Processed runs (pipeline/first_run.py) and sessions (realtime.replay)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProcessedRun:
    """One recording's folder in outputs/<dataset>_sub-<id>/<run_name>/.

    run_dir       Signal's files: band_power_table.csv, recording_info.json,
                  dropped_windows.csv, ica_components.png
    detector_dir  Detection's files: labels.csv, predictions.csv,
                  detector_results.csv, rules_threshold.png. The same folder,
                  or its lapse-only/ subfolder for the stricter labels rule.
    """
    run_dir: Path
    detector_dir: Path
    dataset: str
    subject: str
    run_name: str
    rule: str = "default"          # "default" or "lapse-only"

    @property
    def subject_dir(self):
        return self.run_dir.parent

    @property
    def label(self):
        rule = " (lapse-only labels)" if self.rule == "lapse-only" else ""
        return f"{self.dataset} sub-{self.subject} {self.run_name}{rule}"

    @property
    def has_predictions(self):
        return (self.detector_dir / "predictions.csv").exists()


_SUBJECT_DIR = re.compile(r"^(?P<dataset>[A-Za-z0-9]+)_sub-(?P<subject>[A-Za-z0-9]+)$")
_DETECTOR_FILES = ("labels.csv", "predictions.csv", "detector_results.csv")


def subject_output_dir(dataset, subject, outputs_root=OUTPUTS):
    return Path(outputs_root) / f"{dataset}_sub-{subject}"


def processed_run(dataset, subject, run_name, lapse_only=False, outputs_root=OUTPUTS):
    """The ProcessedRun first_run.py would have made for these settings, or
    None if its band power table isn't there yet."""
    run_dir = subject_output_dir(dataset, subject, outputs_root) / run_name
    if not (run_dir / "band_power_table.csv").exists():
        return None
    return ProcessedRun(run_dir, run_dir / "lapse-only" if lapse_only else run_dir,
                        dataset, subject, run_name, "lapse-only" if lapse_only else "default")


def find_processed_runs(outputs_root=OUTPUTS):
    """Every run folder first_run.py made (it has a band_power_table.csv),
    sorted by dataset, subject and run. A lapse-only/ subfolder with detector
    files is listed as its own entry."""
    outputs_root = Path(outputs_root)
    if not outputs_root.is_dir():
        return []
    runs = []
    for sub_dir in outputs_root.iterdir():
        match = _SUBJECT_DIR.match(sub_dir.name)
        if not (sub_dir.is_dir() and match):
            continue
        for run_dir in sub_dir.iterdir():
            if not (run_dir / "band_power_table.csv").exists():
                continue
            runs.append(ProcessedRun(run_dir, run_dir, match["dataset"], match["subject"],
                                     run_dir.name))
            lapse = run_dir / "lapse-only"
            if any((lapse / name).exists() for name in _DETECTOR_FILES):
                runs.append(ProcessedRun(run_dir, lapse, match["dataset"], match["subject"],
                                         run_dir.name, "lapse-only"))
    return sorted(runs, key=lambda r: (r.dataset, natural_key(r.subject),
                                       natural_key(r.run_name), r.rule))


def runs_of_subject(runs, dataset, subject, rule="default"):
    return [r for r in runs if r.dataset == dataset and r.subject == subject and r.rule == rule]


@dataclass(frozen=True)
class SessionInfo:
    """One session folder: sessions/<user_id>/<session_id>/."""
    folder: Path
    user_id: str
    session_id: str
    meta: dict

    @property
    def file(self):
        return (self.meta.get("source") or {}).get("file") or ""

    @property
    def scorer(self):
        return (self.meta.get("profile") or {}).get("scorer") or ""

    @property
    def running(self):
        """meta.json gets "stopped" only when the session ends."""
        return "stopped" not in self.meta

    @property
    def label(self):
        state = " (running)" if self.running else ""
        return f"{self.user_id} {self.session_id} · {self.file} · {self.scorer}{state}"


def find_sessions(sessions_root=SESSIONS, user_id=None):
    """Session folders (they have a meta.json), newest first."""
    sessions_root = Path(sessions_root)
    if not sessions_root.is_dir():
        return []
    users = [sessions_root / user_id] if user_id else sorted(sessions_root.iterdir())
    found = []
    for user in users:
        if not user.is_dir():
            continue
        for folder in user.iterdir():
            meta = read_json(folder / "meta.json")
            if folder.is_dir() and meta is not None:
                found.append(SessionInfo(folder, user.name, folder.name, meta))
    return sorted(found, key=lambda s: (s.meta.get("started") or "", s.session_id), reverse=True)


def pseudonym(text):
    """The user id realtime.replay makes from a file name when it gets no
    --user-id (the same formula as realtime.profile.pseudonym)."""
    return "u" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def session_run(info, outputs_root=OUTPUTS):
    """The processed run a session replayed, matched by its user id
    (<dataset>-sub-<id>, what the dashboard uses) and recording file name, or None."""
    match = re.fullmatch(r"(?P<dataset>ds\d{6})-sub-(?P<subject>[A-Za-z0-9]+)", info.user_id)
    if not (match and info.file):
        return None
    return processed_run(match["dataset"], match["subject"], run_name_for(info.file),
                         outputs_root=outputs_root)


def session_folders(sessions_root, user_id):
    """The names of a user's session folders right now (to spot the new one a replay makes)."""
    folder = Path(sessions_root) / user_id
    return {p.name for p in folder.iterdir() if p.is_dir()} if folder.is_dir() else set()


# ---------------------------------------------------------------------------
# Loaders: one per result file. Missing file -> None.
# ---------------------------------------------------------------------------
def read_json(path):
    """A JSON file as a dict, or None if it is missing or half-written."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_csv_complete(path, **kwargs):
    """A CSV as a DataFrame, or None if it is missing or empty.

    A live session's files are still being written, so the last line may be
    cut off half way. Only lines that end in a newline are read.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    if not text.strip():
        return None
    try:
        return pd.read_csv(io.StringIO(text), **kwargs)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None


def round_ws(values):
    """window_start values on the shared grid: floats rounded to 3 decimals
    (clean_eeg.py and the labels both round this way)."""
    return np.round(np.asarray(values, dtype=float), 3)


def _rounded(frame, column="window_start"):
    if frame is not None and column in frame.columns:
        frame = frame.copy()
        frame[column] = round_ws(frame[column])
    return frame


def load_labels(path):
    """labels.csv -> Series of 1 (focused) / 0 (distracted) indexed by window_start."""
    table = read_csv_complete(path)
    if table is None or not {"window_start", "label"} <= set(table.columns):
        return None
    table = table.dropna(subset=["window_start", "label"])
    table = table[table["label"].isin([0, 1])]
    labels = pd.Series(table["label"].astype(int).to_numpy(), index=round_ws(table["window_start"]),
                       name="label")
    labels.index.name = "window_start"
    return labels[~labels.index.duplicated()].sort_index()


def load_predictions(detector_dir):
    return _rounded(read_csv_complete(Path(detector_dir) / "predictions.csv"))


def load_results(detector_dir):
    return read_csv_complete(Path(detector_dir) / "detector_results.csv")


def load_band_power(folder, name="band_power_table.csv"):
    return _rounded(read_csv_complete(Path(folder) / name))


def load_dropped(run_dir):
    return _rounded(read_csv_complete(Path(run_dir) / "dropped_windows.csv"))


def load_recording_info(run_dir):
    return read_json(Path(run_dir) / "recording_info.json")


def load_cross_run(subject_dir, lapse_only=False):
    """(summary, per run) from detection/cross_run_eval.py, or (None, None)."""
    tag = "_lapse-only" if lapse_only else ""
    subject_dir = Path(subject_dir)
    return (read_csv_complete(subject_dir / f"cross_run_results{tag}.csv"),
            read_csv_complete(subject_dir / f"cross_run_per_run{tag}.csv"))


def images_of(*folders):
    """The saved plots in these folders, {file name: path}, in a fixed order."""
    names = ("before_after.png", "ica_components.png", "rules_threshold.png", "summary.png")
    out = {}
    for folder in folders:
        for name in names:
            if folder is not None and (Path(folder) / name).exists() and name not in out:
                out[name] = Path(folder) / name
    return out


@dataclass
class SessionData:
    info: SessionInfo
    meta: dict
    report: dict | None            # report.json: only once the replay has finished
    scores: pd.DataFrame | None    # I-4
    features: pd.DataFrame | None  # I-3 (+ quality, blinks)
    events: pd.DataFrame | None
    latency: pd.DataFrame | None
    labels: pd.Series | None
    labels_source: str             # where the labels came from, for the screen

    @property
    def running(self):
        return self.info.running

    @property
    def k(self):
        return int((self.meta.get("settings") or {}).get("k") or 3)

    @property
    def threshold(self):
        return (self.meta.get("profile") or {}).get("threshold")

    @property
    def stream_seconds(self):
        counts = self.meta.get("counts") or {}
        return counts.get("stream_seconds")


def load_session(folder, outputs_root=OUTPUTS):
    """Everything in one session folder. Works while the session is running."""
    folder = Path(folder)
    meta = read_json(folder / "meta.json") or {}
    info = SessionInfo(folder, folder.parent.name, folder.name, meta)
    labels, source = session_labels(folder, meta, outputs_root)
    return SessionData(
        info=info, meta=meta, report=read_json(folder / "report.json"),
        scores=_rounded(read_csv_complete(folder / "scores.csv")),
        features=_rounded(read_csv_complete(folder / "features.csv")),
        events=read_csv_complete(folder / "events.csv"),
        latency=read_csv_complete(folder / "latency.csv"),
        labels=labels, labels_source=source)


def session_labels(folder, meta, outputs_root=OUTPUTS):
    """(labels, where they came from) for a session, or (None, reason).

    1. labels.csv in the session folder (realtime.replay saves a copy there)
    2. older sessions: the processed run that matches the session's user
       (<dataset>-sub-<id>) and recording file, in outputs/
    """
    own = Path(folder) / "labels.csv"
    if own.exists():
        return load_labels(own), "labels.csv saved with the session"
    replay = meta.get("replay") or {}
    if not replay.get("labels"):
        return None, "the replay was run without labels"
    match = re.fullmatch(r"(?P<dataset>ds\d{6})-sub-(?P<subject>[A-Za-z0-9]+)",
                         Path(folder).parent.name)
    source_file = (meta.get("source") or {}).get("file")
    if match and source_file:
        run = processed_run(match["dataset"], match["subject"], run_name_for(source_file),
                            outputs_root=outputs_root)
        if run is not None and (run.detector_dir / "labels.csv").exists():
            return (load_labels(run.detector_dir / "labels.csv"),
                    f"{short_path(run.detector_dir / 'labels.csv')} (matched by recording name)")
    return None, "no labels found for this session"


# ---------------------------------------------------------------------------
# Lining results up with the labels
# ---------------------------------------------------------------------------
# Offline models in predictions.csv: name -> (output column, call column, kind)
MODELS = {
    "Logistic regression": ("lr_prob", "lr", "probability"),
    "LDA": ("lda_prob", "lda", "probability"),
    "Rules": ("rules_z", "rules", "z"),
    "Rules + debounce": ("rules_z", "rules_debounced", "z"),
}


def window_grid(duration_s):
    """Every 2 s window a recording this long has (0, 0.5, 1.0 ...)."""
    return make_labels.window_grid(duration_s)


def join_labels(frame, labels, on="window_start"):
    """frame with a "label" column added (1, 0 or NaN), matched on window_start
    rounded to 3 decimals, so 12.5 from one file meets 12.500000001 from another."""
    out = frame.copy()
    out[on] = round_ws(out[on])
    if labels is None or not len(labels):
        out["label"] = np.nan
        return out
    lab = pd.Series(np.asarray(labels, dtype=float), index=round_ws(labels.index))
    lab = lab[~lab.index.duplicated()]
    out["label"] = lab.reindex(out[on].to_numpy()).to_numpy()
    return out


def label_name(values):
    """1 / 0 / NaN -> "focused" / "distracted" / "no label"."""
    values = pd.Series(values, dtype=float)
    return np.where(values == 1, FOCUSED, np.where(values == 0, DISTRACTED, NO_LABEL))


def agreement_of(label, predicted):
    """Per window: "right", "wrong", or "not scored" (no label, or no prediction)."""
    label = pd.Series(label, dtype=float).to_numpy()
    predicted = pd.Series(predicted, dtype=float).to_numpy()
    scored = ~np.isnan(label) & ~np.isnan(predicted)
    return np.where(~scored, NOT_SCORED, np.where(label == predicted, RIGHT, WRONG))


def offline_timeline(predictions, labels, model="Logistic regression", duration_s=None,
                     table_windows=None):
    """One row per window of the recording, for the timeline:

        window_start, t (the window's centre, s), label, label_name,
        output (P(focused) or the rules z), predicted (1/0/NaN),
        predicted_name, agreement, status

    status says why a window wasn't scored: "artifact" (thrown out by the
    artifact step, so not in the band power table), "no label", or "scored".
    """
    output_col, call_col, _ = MODELS[model]
    windows = set()
    if duration_s:
        windows |= set(window_grid(duration_s))
    if labels is not None:
        windows |= set(round_ws(labels.index))
    if predictions is not None:
        windows |= set(round_ws(predictions["window_start"]))
    frame = pd.DataFrame({"window_start": sorted(windows)})
    frame = join_labels(frame, labels)
    if predictions is not None and len(predictions):
        pred = predictions.assign(window_start=round_ws(predictions["window_start"]))
        pred = pred.drop_duplicates("window_start").set_index("window_start")
        frame["output"] = pred[output_col].reindex(frame["window_start"]).to_numpy(dtype=float)
        frame["predicted"] = pred[call_col].reindex(frame["window_start"]).to_numpy(dtype=float)
    else:
        frame["output"], frame["predicted"] = np.nan, np.nan
    return _finish_timeline(frame, table_windows)


def replay_timeline(windows, labels):
    """One row per replayed window: the I-4 score, the state as 1 (focused) /
    0 (drifting) / NaN (unknown = skipped), the label and the agreement.

    windows needs window_start, score and state (scores.csv), and may have
    quality and blinks (from features.csv)."""
    frame = join_labels(windows, labels)
    frame["output"] = pd.to_numeric(frame["score"], errors="coerce")
    state = frame["state"].astype(str)
    frame["predicted"] = np.where(state == "focused", 1.0,
                                  np.where(state == "drifting", 0.0, np.nan))
    return _finish_timeline(frame)


def _finish_timeline(frame, table_windows=None):
    frame["t"] = frame["window_start"] + WINDOW_SECONDS / 2
    frame["label_name"] = label_name(frame["label"])
    frame["predicted_name"] = np.where(frame["predicted"] == 1, FOCUSED,
                                       np.where(frame["predicted"] == 0, DISTRACTED, ""))
    frame["agreement"] = agreement_of(frame["label"], frame["predicted"])
    status = np.where(frame["label"].isna(), NO_LABEL, "scored")
    if table_windows is not None:
        in_table = np.isin(frame["window_start"], round_ws(list(table_windows)))
        status = np.where(~in_table, "artifact", status)
    frame["status"] = np.where((status == "scored") & frame["predicted"].isna(), NOT_SCORED, status)
    return frame.sort_values("window_start").reset_index(drop=True)


def segments(frame, column, t_column="window_start", step=STEP_SECONDS):
    """Runs of windows in a row with the same value, for drawing bands:
    start, end (s, on the window-centre axis), value, n_windows. A gap in the
    grid ends a run."""
    if frame is None or not len(frame):
        return pd.DataFrame(columns=["start", "end", "value", "n_windows"])
    f = frame.sort_values(t_column)
    t = f[t_column].to_numpy(dtype=float)
    values = f[column].astype(str).to_numpy()
    new = np.ones(len(f), dtype=bool)
    new[1:] = (values[1:] != values[:-1]) | (np.diff(t) > 1.5 * step)
    run_id = np.cumsum(new)
    centre = t + WINDOW_SECONDS / 2
    out = pd.DataFrame({"run": run_id, "c": centre, "value": values})
    seg = out.groupby("run").agg(start=("c", "min"), end=("c", "max"), value=("value", "first"),
                                 n_windows=("c", "size")).reset_index(drop=True)
    seg["start"] -= step / 2   # each window owns 0.5 s of the axis, centred on it
    seg["end"] += step / 2
    return seg


# ---------------------------------------------------------------------------
# Agreement metrics
# ---------------------------------------------------------------------------
def agreement(label, predicted):
    """How well the predictions match the labels.

    label      1 / 0 / NaN (no label) per window
    predicted  1 / 0 / NaN (not scored: skipped, unknown, artifact) per window

    Returns a dict:
        n_labelled, n_scored, coverage   (scored share of the labelled windows)
        confusion   2x2 DataFrame, rows = true label, columns = predicted
        recall_focused, recall_distracted  ("caught focused", "caught distracted")
        balanced_accuracy                  (their mean; NaN if a class has no windows)
        accuracy                           (plain share right; misleading when one class dominates)
    """
    label = pd.Series(label, dtype=float).to_numpy()
    predicted = pd.Series(predicted, dtype=float).to_numpy()
    labelled = ~np.isnan(label)
    scored = labelled & ~np.isnan(predicted)
    y, p = label[scored].astype(int), predicted[scored].astype(int)
    confusion = pd.DataFrame(
        [[int(((y == 1) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())],
         [int(((y == 0) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum())]],
        index=pd.Index([FOCUSED, DISTRACTED], name="true label"),
        columns=pd.Index([FOCUSED, DISTRACTED], name="predicted"))
    n_f, n_d = int((y == 1).sum()), int((y == 0).sum())
    recall_f = confusion.loc[FOCUSED, FOCUSED] / n_f if n_f else np.nan
    recall_d = confusion.loc[DISTRACTED, DISTRACTED] / n_d if n_d else np.nan
    n_labelled = int(labelled.sum())
    return {
        "n_labelled": n_labelled, "n_scored": int(scored.sum()),
        "coverage": scored.sum() / n_labelled if n_labelled else np.nan,
        "confusion": confusion,
        "recall_focused": float(recall_f), "recall_distracted": float(recall_d),
        "balanced_accuracy": float((recall_f + recall_d) / 2) if n_f and n_d else np.nan,
        "accuracy": float((y == p).mean()) if len(y) else np.nan,
    }


# ---------------------------------------------------------------------------
# Distracted stretches and buzzes
# ---------------------------------------------------------------------------
def distracted_stretches(labels, min_windows=1, step=STEP_SECONDS):
    """Runs of windows in a row labelled distracted (0), at least min_windows long.

    Windows must be exactly one step apart to be "in a row" (the same rule as
    realtime/replay.py). Columns: first, last (window_start of the first and
    last window), n_windows, start_s and end_s (centres of those windows,
    i.e. when the stretch starts and ends on the timeline).
    """
    columns = ["first", "last", "n_windows", "start_s", "end_s"]
    if labels is None or not len(labels):
        return pd.DataFrame(columns=columns)
    rows, run = [], []
    for ws, label in labels.sort_index().items():
        if label == 0 and run and abs(ws - run[-1] - step) < 1e-6:
            run.append(ws)
        else:
            if len(run) >= min_windows:
                rows.append(run)
            run = [ws] if label == 0 else []
    if run and len(run) >= min_windows:
        rows.append(run)
    half = WINDOW_SECONDS / 2
    return pd.DataFrame([(r[0], r[-1], len(r), r[0] + half, r[-1] + half) for r in rows],
                        columns=columns)


def session_buzzes(events):
    """Buzzes from a session's events.csv: cmd_id, t_stream (s), window_start
    (the window that decided it) and dismissed (the user pressed dismiss)."""
    columns = ["cmd_id", "t_stream", "window_start", "dismissed"]
    if events is None or not len(events) or "event" not in events.columns:
        return pd.DataFrame(columns=columns)
    buzz = events[events["event"] == "buzz"]
    rows = []
    for _, row in buzz.iterrows():
        detail = _json_detail(row.get("detail"))
        rows.append((row.get("cmd_id"), float(row["t_stream"]),
                     detail.get("window_start", np.nan)))
    out = pd.DataFrame(rows, columns=columns[:3])
    dismissed = pd.to_numeric(events.loc[events["event"] == "dismiss", "cmd_id"], errors="coerce")
    out["cmd_id"] = pd.to_numeric(out["cmd_id"], errors="coerce")
    out["window_start"] = round_ws(out["window_start"])
    out["dismissed"] = out["cmd_id"].isin(set(dismissed.dropna()))
    return out


def _json_detail(text):
    if not isinstance(text, str) or not text:
        return {}
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def buzz_outcomes(buzzes, labels, k=3):
    """Each buzz, judged by the label of the window that decided it:

        distracted -> "true alarm"   focused -> "false alarm"   none -> "unlabelled"

    stretch_start_s / drift_to_buzz_s: if the deciding window is inside a
    labelled distracted stretch of at least k windows, when that stretch
    started (centre of its first window) and how long the buzz took after it,
    in stream time. (realtime/replay.py's drift -> buzz latency uses the first
    buzz in each stretch.)
    """
    out = pd.DataFrame(buzzes).copy()
    for column in ("cmd_id", "t_stream", "window_start"):
        if column not in out.columns:
            out[column] = np.nan
    out["window_start"] = round_ws(out["window_start"])
    lab = pd.Series(dtype=float) if labels is None else labels
    lab = pd.Series(np.asarray(lab, dtype=float), index=round_ws(lab.index))
    lab = lab[~lab.index.duplicated()]
    deciding = lab.reindex(out["window_start"].to_numpy()).to_numpy()
    out["deciding_label"] = label_name(deciding)
    out["outcome"] = np.where(deciding == 0, TRUE_ALARM,
                              np.where(deciding == 1, FALSE_ALARM, UNLABELLED))
    stretches = distracted_stretches(labels, k)
    start, latency = [], []
    for ws, t in zip(out["window_start"], out["t_stream"]):
        inside = stretches[(stretches["first"] <= ws + 1e-9) & (stretches["last"] >= ws - 1e-9)]
        if len(inside):
            s = float(inside["start_s"].iloc[0])
            start.append(s)
            latency.append(float(t) - s)
        else:
            start.append(np.nan)
            latency.append(np.nan)
    out["stretch_start_s"], out["drift_to_buzz_s"] = start, latency
    return out.reset_index(drop=True)


def replay_summary(timeline, buzzes, labels, k=3, stream_seconds=None):
    """The replay's headline numbers, computed from the session files (so it
    works while the session is still running, before report.json exists).
    Same definitions as realtime/replay.py's report."""
    out = {"windows": int(len(timeline)),
           "skipped_pct": float(100 * timeline["predicted"].isna().mean()) if len(timeline) else np.nan}
    if stream_seconds is None and len(timeline):
        stream_seconds = float(timeline["window_start"].max() + WINDOW_SECONDS
                               - timeline["window_start"].min())
    out["stream_seconds"] = stream_seconds
    acc = agreement(timeline["label"], timeline["predicted"])
    out.update({key: acc[key] for key in ("n_labelled", "n_scored", "coverage", "recall_focused",
                                          "recall_distracted", "balanced_accuracy")})
    out["buzzes"] = int(len(buzzes))
    outcomes = buzz_outcomes(buzzes, labels, k)
    hours = (stream_seconds or 0) / 3600
    out["false_alarms"] = int((outcomes["outcome"] == FALSE_ALARM).sum())
    out["false_alarms_per_hour"] = out["false_alarms"] / hours if hours else np.nan
    out["dismissed"] = int(pd.Series(buzzes.get("dismissed", []), dtype=bool).sum()) if len(buzzes) else 0
    # Drift -> buzz: labelled distracted stretches (>= k windows) inside the
    # replayed part, and the first buzz decided inside each
    if labels is not None and len(timeline):
        lo, hi = timeline["window_start"].min(), timeline["window_start"].max()
        in_replay = labels[(labels.index >= lo) & (labels.index <= hi)]
    else:
        in_replay = None
    stretches = distracted_stretches(in_replay, k)
    firsts = []
    for _, s in stretches.iterrows():
        inside = outcomes[(outcomes["window_start"] >= s["first"] - 1e-9)
                          & (outcomes["window_start"] <= s["last"] + 1e-9)]
        if len(inside):
            firsts.append(float(inside["t_stream"].min()) - s["start_s"])
    out["distracted_stretches"] = int(len(stretches))
    out["stretches_buzzed"] = len(firsts)
    out["drift_to_buzz_median_s"] = float(np.median(firsts)) if firsts else np.nan
    out["drift_to_buzz_max_s"] = float(np.max(firsts)) if firsts else np.nan
    return out


# ---------------------------------------------------------------------------
# Session details: windows, skips, blinks, latency
# ---------------------------------------------------------------------------
def session_windows(data):
    """One row per replayed window: scores.csv plus quality and blinks from
    features.csv (the first channel row of each window carries them)."""
    scores = data.scores
    if scores is None or not len(scores):
        return pd.DataFrame(columns=["window_start", "score", "confidence", "state",
                                     "quality", "blinks"])
    quality = window_quality(data.features)
    return scores.merge(quality, on="window_start", how="left")


def window_quality(features):
    if features is None or not len(features) or "quality" not in features.columns:
        return pd.DataFrame(columns=["window_start", "quality", "blinks"])
    first = features.drop_duplicates("window_start")
    keep = [c for c in ("window_start", "quality", "blinks") if c in first.columns]
    return first[keep].reset_index(drop=True)


def skip_reasons(quality):
    """Windows skipped, by reason: reason, windows, pct (of every window)."""
    quality = pd.Series(quality, dtype=object).dropna().astype(str)
    n = len(quality)
    counts = quality[quality != "ok"].value_counts()
    order = [r for r in SKIP_REASONS if r in counts.index] + \
            [r for r in counts.index if r not in SKIP_REASONS]
    return pd.DataFrame({"reason": order, "windows": [int(counts[r]) for r in order],
                         "pct": [100 * counts[r] / n for r in order]})


def blinks_per_minute(quality, bin_seconds=60.0):
    """Blinks per minute over time, from the per-window blink counts.

    Windows overlap (a new one every 0.5 s, each 2 s long), so adding up every
    window would count each blink about four times. Only windows that don't
    overlap (one every 2 s) are added up. Columns: t (start of the minute, s),
    blinks_per_min.
    """
    if quality is None or not len(quality) or "blinks" not in quality.columns:
        return pd.DataFrame(columns=["t", "blinks_per_min"])
    q = quality.dropna(subset=["blinks"])
    ws = q["window_start"].to_numpy(dtype=float)
    every = int(round(WINDOW_SECONDS / STEP_SECONDS))
    steps = np.round((ws - ws.min()) / STEP_SECONDS).astype(int)
    q = q[steps % every == 0]
    bins = np.floor(q["window_start"].to_numpy(dtype=float) / bin_seconds) * bin_seconds
    grouped = q.assign(bin=bins).groupby("bin").agg(blinks=("blinks", "sum"), n=("blinks", "size"))
    return pd.DataFrame({"t": grouped.index.to_numpy(),
                         "blinks_per_min": (grouped["blinks"] / (grouped["n"] * WINDOW_SECONDS)
                                            * 60).to_numpy()})


LATENCY_STEPS = [("t0", "t1", "sample to laptop"), ("t1", "t2", "band power"),
                 ("t2", "t3", "decision"), ("t3", "t4", "buzz sent"),
                 ("t4", "t5", "wristband ACK")]


def latency_steps(latency):
    """Median and 95th percentile of each step t0 -> t5 (ms), over every buzz."""
    columns = ["step", "from", "to", "median_ms", "p95_ms", "n"]
    if latency is None or not len(latency):
        return pd.DataFrame(columns=columns)
    rows = []
    for a, b, name in LATENCY_STEPS:
        d = 1000 * (pd.to_numeric(latency[b], errors="coerce")
                    - pd.to_numeric(latency[a], errors="coerce")).dropna()
        rows.append((name, a, b, float(d.median()) if len(d) else np.nan,
                     float(np.percentile(d, 95)) if len(d) else np.nan, int(len(d))))
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Signal: band power and dropped windows
# ---------------------------------------------------------------------------
BANDS = ["theta", "alpha", "beta"]
BAND_LABELS = {"theta": "θ theta 4–8 Hz", "alpha": "α alpha 8–12 Hz", "beta": "β beta 13–30 Hz"}


def channels_in(table):
    return [] if table is None else list(pd.unique(table["channel"].astype(str)))


def band_power_long(table, channel=None):
    """Band power over time, long format: window_start, t (window centre, s),
    band, power (µV²/Hz). The mean over channels, or one channel. Skipped
    windows (NaN power, in a session's features.csv) are left out."""
    if table is None or not len(table):
        return pd.DataFrame(columns=["window_start", "t", "band", "power"])
    t = table if channel is None else table[table["channel"].astype(str) == channel]
    wide = t.groupby("window_start")[BANDS].mean().dropna(how="all").reset_index()
    long = wide.melt(id_vars="window_start", value_vars=BANDS, var_name="band", value_name="power")
    long = long.dropna(subset=["power"])
    long["t"] = long["window_start"] + WINDOW_SECONDS / 2
    return long.reset_index(drop=True)


def offline_dropped(duration_s, table, dropped=None):
    """Windows the artifact step threw out: a summary dict and a per-channel
    "blame" table (how often each channel was over its limit)."""
    grid = window_grid(duration_s) if duration_s else np.array([])
    in_table = set(round_ws(table["window_start"].unique())) if table is not None else set()
    n = len(grid)
    missing = [w for w in grid if w not in in_table]
    summary = {"windows": n, "dropped": len(missing),
               "dropped_pct": 100 * len(missing) / n if n else np.nan}
    blame = pd.DataFrame(columns=["channel", "windows"])
    if dropped is not None and len(dropped) and "channels_over_limit" in dropped.columns:
        names = dropped["channels_over_limit"].dropna().astype(str).str.split()
        counts = pd.Series([c for row in names for c in row]).value_counts()
        blame = pd.DataFrame({"channel": counts.index, "windows": counts.to_numpy()})
    return summary, blame, missing


# ---------------------------------------------------------------------------
# Results in words
# ---------------------------------------------------------------------------
SHORT_NAMES = {"Logistic regression": "LR"}


def chance_sentence(row, alpha=0.05):
    """One plain-English line for a results row, e.g.
    "LR: 49.2% vs chance 50.1%, p = 0.59 → not better than chance on this recording"."""
    name = SHORT_NAMES.get(row["model"], row["model"])
    bal, chance, p = row.get("balanced_acc"), row.get("chance_balanced_acc"), row.get("p_value")
    if pd.isna(bal):
        return f"{name}: no score (only one class in the labels?)"
    text = f"{name}: {bal:.1%} vs chance {chance:.1%}"
    if pd.isna(p):
        return text + " (no chance test: permutations was 0) → compare it with chance yourself"
    text += f", p = {p:.2g}"
    if p < alpha and bal > chance:
        return text + " → better than chance on this recording"
    return text + " → not better than chance on this recording"


# ---------------------------------------------------------------------------
# History & profile
# ---------------------------------------------------------------------------
def session_overview(sessions):
    """One row per session, for the History view: when, which file, scorer,
    and (once finished) the report's numbers."""
    rows = []
    for s in sessions:
        report = read_json(s.folder / "report.json") or {}
        lab = report.get("labelled") or {}
        counts = s.meta.get("counts") or {}
        buzzes = counts.get("buzzes", report.get("buzzes"))
        dismisses = report.get("dismisses", counts.get("false_alarms"))
        rows.append({
            "session": s.session_id, "user": s.user_id, "started": s.meta.get("started"),
            "file": s.file, "scorer": s.scorer,
            "profile": (s.meta.get("profile") or {}).get("model_version"),
            "minutes": (counts.get("stream_seconds") or report.get("stream_seconds") or np.nan) / 60,
            "skipped_pct": report.get("skipped_pct", np.nan),
            "buzzes": buzzes, "dismisses": dismisses,
            "dismiss_rate": (dismisses / buzzes) if buzzes else np.nan,
            "balanced_accuracy": lab.get("balanced_accuracy", np.nan),
            "coverage": lab.get("coverage", np.nan),
            "false_alarms_per_hour": lab.get("false_alarms_per_hour", np.nan),
            "running": s.running, "folder": str(s.folder),
        })
    frame = pd.DataFrame(rows)
    if len(frame):
        frame["started"] = pd.to_datetime(frame["started"], errors="coerce")
        for column in ("balanced_accuracy", "coverage", "false_alarms_per_hour", "skipped_pct",
                       "dismiss_rate", "minutes"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def profile_versions(user_id, profiles_root=PROFILES):
    """One row per saved profile version of a user (profiles/<user>/vN/profile.json)."""
    folder = Path(profiles_root) / user_id
    rows = []
    if folder.is_dir():
        for version in folder.iterdir():
            data = read_json(version / "profile.json")
            if not (re.fullmatch(r"v\d+", version.name) and data):
                continue
            artifact = data.get("artifact_settings") or {}
            calibration = data.get("calibration") or {}
            tests = data.get("test_scores") or {}
            rows.append({
                "version": int(version.name[1:]), "created": data.get("created"),
                "scorer": data.get("scorer"), "threshold": data.get("threshold"),
                "k": data.get("k"), "cooldown_s": data.get("cooldown_s"),
                "blink_policy": artifact.get("blink_policy"),
                "calibrated_on": (calibration.get("source") or {}).get("file"),
                "clean_windows": calibration.get("clean_windows"),
                "calibration_windows": calibration.get("windows"),
                "calibration_balanced_accuracy": tests.get("balanced_accuracy"),
            })
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True) if rows else \
        pd.DataFrame(columns=["version"])


# ---------------------------------------------------------------------------
# OpenNeuro: what a download would fetch (nothing is downloaded here)
# ---------------------------------------------------------------------------
def download_plan(dataset, subject, run=None):
    """The files pipeline/fetch_openneuro.py would download, as a DataFrame
    (file, MB, bytes), plus an error message (or None).

    With a run: that one recording and its sidecars, plus every run's small
    events/sidecar files (the labels rule pools all of a person's runs). With
    no run: every run of that subject. This only lists files; downloading is
    runner.py's job, after the user confirms.
    """
    import fetch_openneuro as fo  # standard library only; it talks to OpenNeuro's S3 bucket

    try:
        if run:
            files = fo.plan_download(dataset, subject, run=run, one_recording=True)
            files += fo.plan_download(dataset, subject, metadata_only=True)
        else:
            files = fo.plan_download(dataset, subject)
    except SystemExit as stop:     # fetch_openneuro explains bad IDs with sys.exit(message)
        return None, str(stop.code)
    except OSError as err:          # no connection, timeouts
        return None, f"Could not reach OpenNeuro: {err}"
    seen, rows = set(), []
    for f in files:
        if f.key not in seen:
            seen.add(f.key)
            rows.append({"file": f.key, "MB": f.size / 1e6, "bytes": f.size})
    return pd.DataFrame(rows), None

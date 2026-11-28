"""
Session recorder: listens to the event bus and writes the session folder.

    recorder = SessionRecorder(bus, "sessions/u1a2b3c4d5/20261129-153000")
    recorder.start()      # a background thread, so the real-time path never waits for the disk
    ...
    recorder.stop()       # writes whatever is left and closes the files

Files in the session folder:
    features.csv   I-3 rows: window_start, channel, theta, alpha, beta, quality, blinks
    scores.csv     I-4 rows: window_start, score, confidence, state, model_version
    events.csv     buzz, ack, dismiss, false_alarm, marker, gap, skip, session start/stop
    latency.csv    t0 ... t5 for every buzz (see interfaces.LATENCY_COLUMNS)
    meta.json      written by the session: source, profile version, settings
    raw.fif        the raw uV samples, ONLY with save_raw=True. Use it only for
                   recordings the person agreed to have kept. Lost samples are
                   not filled in: the samples are joined end to end and each
                   gap is marked with a BAD_gap annotation.

sessions/ is gitignored. Session data is personal data: never commit it.
"""

import csv
import json
import threading
from pathlib import Path

import numpy as np

from .interfaces import I3_COLUMNS, I4_COLUMNS, LATENCY_COLUMNS

EVENT_COLUMNS = ["t_wall", "t_stream", "event", "cmd_id", "detail"]
EVENT_TOPICS = ("buzz", "ack", "dismiss", "false_alarm", "marker", "gap", "skip",
                "session", "no_ack")
_STOP = object()


class SessionRecorder:
    def __init__(self, bus, folder, save_raw=False):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.save_raw = save_raw
        topics = ["bandpower", "score", "latency", *EVENT_TOPICS]
        if save_raw:
            topics.append("chunk")   # raw samples go on the bus only to this listener
        self.inbox = bus.subscribe(topics)
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._raw_chunks = []
        self.rows_written = {"features": 0, "scores": 0, "events": 0, "latency": 0}

    def start(self):
        self._thread.start()

    def stop(self, timeout=30.0):
        # Blocking here is fine: the real-time path has already stopped.
        self.inbox.queue.put(_STOP)
        self._thread.join(timeout)
        if self.save_raw and self._raw_chunks:
            self._write_raw()

    def _run(self):
        files, writers = {}, {}
        for name, columns in (("features", I3_COLUMNS), ("scores", I4_COLUMNS),
                              ("events", EVENT_COLUMNS), ("latency", LATENCY_COLUMNS)):
            files[name] = open(self.folder / f"{name}.csv", "w", newline="", encoding="utf-8")
            writers[name] = csv.DictWriter(files[name], fieldnames=columns)
            writers[name].writeheader()
        try:
            while True:
                event = self.inbox.get()
                if event is _STOP:
                    break
                self._write(event, writers)
        finally:
            for f in files.values():
                f.close()

    def _write(self, event, writers):
        topic, payload = event.topic, event.payload
        if topic == "bandpower":
            records = payload.rows.to_dict("records")
            writers["features"].writerows(records)
            self.rows_written["features"] += len(records)
        elif topic == "score":
            writers["scores"].writerow(payload.as_row())
            self.rows_written["scores"] += 1
        elif topic == "latency":
            writers["latency"].writerow({k: payload.get(k) for k in LATENCY_COLUMNS})
            self.rows_written["latency"] += 1
        elif topic == "chunk":
            self._raw_chunks.append(payload)
        else:
            detail = dict(payload or {})
            cmd_id = detail.pop("cmd_id", None)
            writers["events"].writerow({
                "t_wall": f"{event.t_wall:.6f}",
                "t_stream": "" if event.t_stream is None else f"{event.t_stream:.3f}",
                "event": topic, "cmd_id": "" if cmd_id is None else cmd_id,
                "detail": json.dumps(detail, default=str) if detail else ""})
            self.rows_written["events"] += 1

    def _write_raw(self):
        import mne
        chunks = self._raw_chunks
        data = np.concatenate([c.data for c in chunks])        # samples x channels, uV
        info = mne.create_info(list(chunks[0].ch_names), chunks[0].sfreq, ch_types="eeg")
        raw = mne.io.RawArray(data.T * 1e-6, info, verbose="error")
        # Mark each gap where the joined samples meet (the time axis of this
        # file skips the lost samples, the annotation says how many).
        onsets, descriptions, position = [], [], 0
        for c in chunks:
            if c.gap and position > 0:
                onsets.append(position / c.sfreq)
                descriptions.append(f"BAD_gap n_missing={c.n_missing}")
            position += c.n_samples
        if onsets:
            raw.set_annotations(mne.Annotations(onsets, [0.0] * len(onsets), descriptions))
        raw.save(self.folder / "raw.fif", overwrite=True, verbose="error")

"""
Session manager: one user, one session, the whole real-time path wired up.

    store = ProfileStore("profiles")
    session = open_session("u1a2b3c4d5", source, store=store,
                           calibration=dict(chunks=cal_source.chunks(), ch_names=cal_source.ch_names))
    result = session.run()          # until the source runs out, or Ctrl+C / session.stop_soon()

open_session() picks the user's newest profile, or runs calibration first if
they don't have one yet. Session.run() then wires

    source -> RT-SP -> detector -> controller -> wristband

Each stage calls the next directly, and everything is also published to the
event bus, where the recorder writes sessions/<user_id>/<session_id>/ in the
background. The profile is loaded once at the start and never swapped
mid-session, so every score in a session comes from one profile version.

Where the parts that aren't written yet would plug in:
    live monitor GUI   bus.subscribe(["score", "buzz", "skip"]) and draw on its own thread
    Learning & policy  between sessions: read sessions/<user_id>/*/ (features,
                       scores, dismisses), retrain, ProfileStore.save() a new version
"""

import json
import logging
import queue
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from clean_eeg import BANDPASS_HZ, BANDS, STEP_SECONDS, WINDOW_SECONDS

from .bus import EventBus
from .calibration import calibrate
from .controller import FeedbackController
from .detector import FocusDetector
from .interfaces import LATENCY_COLUMNS, SFREQ, now
from .profile import check_user_id, json_safe
from .recorder import SessionRecorder
from .rtsp import BUZZ_BLANK_SECONDS, WARMUP_SECONDS, RealtimeSignalProcessor
from .wristband import SimulatedWristband

log = logging.getLogger(__name__)

WINDOW_LOG_COLUMNS = ["window_start", "score", "confidence", "state", "quality", "blinks",
                      "t0_stream", "t1", "t2", "t3"]


class StreamClock:
    """Maps stream time (from the board's counter) onto the laptop clock.

    offset = received time - sample time. The smallest offset seen so far is
    the best guess, because that chunk had the least transport delay. (The
    board's clock drifting against the laptop's is ignored for now.)
    In a fast replay the "board" runs ahead, so the newest chunk always wins
    and t0 comes out equal to its received time.
    """

    def __init__(self):
        self.offset = None

    def update(self, chunk):
        offset = chunk.received_at - chunk.last_time
        if self.offset is None or offset < self.offset:
            self.offset = offset

    def to_wall(self, t_stream):
        return t_stream + self.offset


@dataclass
class SessionResult:
    folder: Path
    profile: object
    windows: pd.DataFrame          # one row per window: WINDOW_LOG_COLUMNS
    buzzes: list                   # dicts: cmd_id, t_stream, window_start
    latency: pd.DataFrame          # LATENCY_COLUMNS, one row per buzz
    false_alarms: list             # (cmd_id, stream time) of each dismiss
    stream_seconds: float
    wall_seconds: float
    total_blinks: int
    gaps: int
    missing_samples: int
    bus_dropped: int
    meta: dict = field(default_factory=dict)


def new_session_folder(root, user_id, session_id=None):
    """sessions/<user_id>/<session_id>/, with a date-time id that isn't taken yet."""
    base = Path(root) / check_user_id(user_id)
    session_id = session_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    folder, n = base / session_id, 2
    while folder.exists():
        folder, n = base / f"{session_id}-{n}", n + 1
    folder.mkdir(parents=True)
    return folder


class Session:
    def __init__(self, profile, source, wristband=None, *, sessions_dir="sessions",
                 session_id=None, save_raw=False, chunk_args=None, bus=None, extra_meta=None):
        if list(source.ch_names) != list(profile.channels):
            raise ValueError(f"source channels {source.ch_names} don't match the profile's "
                             f"{profile.channels}; calibrate with the same montage")
        self.profile = profile          # fixed for the whole session
        self.source = source
        self.chunk_args = dict(chunk_args or {})   # start_s / stop_s / realtime for replays
        self.bus = bus or EventBus()
        self.rtsp = RealtimeSignalProcessor(profile.channels, profile.sfreq,
                                            profile.line_freq, profile.limits(),
                                            unmix=profile.unmix_matrix())
        self.detector = FocusDetector(profile)
        self.controller = FeedbackController.from_profile(profile)
        self.wristband = wristband or SimulatedWristband()
        self.wristband.on_ack = self._on_ack            # called from the wristband's thread
        self.wristband.on_dismiss = self._on_dismiss
        self.folder = new_session_folder(sessions_dir, profile.user_id, session_id)
        self.recorder = SessionRecorder(self.bus, self.folder, save_raw)
        self.save_raw = save_raw
        self.extra_meta = extra_meta or {}

        self.clock = StreamClock()
        self.stream_now = None          # stream time of the newest sample so far
        self._first_stream = None
        self._dismisses = queue.SimpleQueue()   # filled by the wristband thread
        self._pending = {}              # cmd_id -> latency row waiting for its ACK
        self._window_log = []
        self._latency_rows = []
        self._buzzes = []
        self._gaps, self._missing = 0, 0
        self._markers = [m for m in source.markers if m[0] >= self.chunk_args.get("start_s", 0.0)]
        self._stopping = False
        self._started_at = None

    # -- start / run / stop --------------------------------------------------
    def run(self):
        """Run until the source runs out (or stop_soon() / Ctrl+C). Returns a SessionResult."""
        self.start()
        try:
            for chunk in self.source.chunks(**self.chunk_args):
                self.handle_chunk(chunk)
                if self._stopping:
                    break
        except KeyboardInterrupt:
            log.warning("stopped by Ctrl+C")
        finally:
            result = self.stop()
        return result

    def start(self):
        self._started_at = now()
        self.recorder.start()
        self._write_meta()
        self.bus.publish("session", {"action": "start", "profile": self.profile.model_version})

    def stop_soon(self):
        self._stopping = True

    def stop(self):
        stop_source = getattr(self.source, "stop", None)
        if stop_source:
            stop_source()
        self.wristband.close()           # wait for ACKs still on their way
        self._apply_dismisses()
        for cmd_id in list(self._pending):   # buzzes that never got an ACK
            row = self._pending.pop(cmd_id)
            self.bus.publish("no_ack", {"cmd_id": cmd_id}, t_stream=row["t0_stream"])
            self._finish_latency(row)
        self.bus.publish("session", {"action": "stop"}, t_stream=self.stream_now)
        self.recorder.stop()
        result = self._result()
        self._write_meta(result)
        return result

    # -- the real-time path ---------------------------------------------------
    def handle_chunk(self, chunk):
        """Everything that happens when one I-2 chunk arrives."""
        self.clock.update(chunk)
        self.stream_now = chunk.last_time
        if self._first_stream is None:
            self._first_stream = chunk.first_time
        self.bus.publish("chunk", chunk, t_stream=chunk.first_time)
        if chunk.gap:
            self._gaps += 1
            self._missing += chunk.n_missing
            self.bus.publish("gap", {"n_missing": chunk.n_missing, "index": chunk.first_index},
                             t_stream=chunk.first_time)
        self._publish_markers()
        self._apply_dismisses()

        for window in self.rtsp.process(chunk):
            self.bus.publish("bandpower", window, t_stream=window.window_start)
            score = self.detector.update(window)
            self.bus.publish("score", score, t_stream=window.window_start)
            if score.state == "unknown":
                self.bus.publish("skip", {"reason": window.quality, "window_start": window.window_start},
                                 t_stream=window.window_start)
            self._window_log.append((window.window_start, score.score, score.confidence,
                                     score.state, window.quality, window.blinks,
                                     window.t0_stream, window.received_at, window.ready_at,
                                     score.decided_at))
            cmd = self.controller.update(score, window.t0_stream)
            if cmd is not None:
                self._buzz(cmd, window, score)

    def _buzz(self, cmd, window, score):
        row = {"cmd_id": cmd.cmd_id, "window_start": window.window_start,
               "t0": self.clock.to_wall(window.t0_stream), "t1": window.received_at,
               "t2": window.ready_at, "t3": score.decided_at, "t0_stream": window.t0_stream}
        self._pending[cmd.cmd_id] = row
        row["t4"] = now()                 # handed to the wristband link
        self.wristband.send(cmd)
        self.rtsp.mark_buzz(self.stream_now)   # the motor will shake the electrodes
        self._buzzes.append({"cmd_id": cmd.cmd_id, "t_stream": window.t0_stream,
                             "window_start": window.window_start})
        self.bus.publish("buzz", {"cmd_id": cmd.cmd_id, "pattern": cmd.pattern,
                                  "duration_ms": cmd.duration_ms,
                                  "window_start": window.window_start, "score": score.score},
                         t_stream=window.t0_stream)

    # -- called from the wristband's thread -----------------------------------
    def _on_ack(self, ack):
        t5 = now()
        self.bus.publish("ack", {"cmd_id": ack.cmd_id, "device_time": ack.device_time},
                         t_stream=self.stream_now)
        row = self._pending.pop(ack.cmd_id, None)
        if row is not None:
            row.update(t5=t5, ack_device_time=ack.device_time)
            self._finish_latency(row)

    def _on_dismiss(self, dismiss):
        # Don't touch the controller from this thread: queue it for the
        # real-time loop, which applies it before the next window.
        self._dismisses.put(dismiss)

    # -- helpers ----------------------------------------------------------------
    def _apply_dismisses(self):
        while True:
            try:
                dismiss = self._dismisses.get_nowait()
            except queue.Empty:
                return
            t = self.stream_now if self.stream_now is not None else 0.0
            cmd_id = self.controller.dismiss(t, dismiss.last_cmd_id)
            self.bus.publish("dismiss", {"cmd_id": cmd_id, "device_time": dismiss.time}, t_stream=t)
            self.bus.publish("false_alarm", {"cmd_id": cmd_id,
                                             "snooze_until": self.controller.quiet_until},
                             t_stream=t)

    def _publish_markers(self):
        while self._markers and self._markers[0][0] <= self.stream_now:
            onset, description = self._markers.pop(0)
            self.bus.publish("marker", {"description": description}, t_stream=onset)

    def _finish_latency(self, row):
        t5 = row.get("t5")
        row["t1_t4_ms"] = 1000 * (row["t4"] - row["t1"])
        row["t0_t5_ms"] = None if t5 is None else 1000 * (t5 - row["t0"])
        row = {k: row.get(k) for k in LATENCY_COLUMNS}
        self._latency_rows.append(row)
        self.bus.publish("latency", row, t_stream=row["t0_stream"])

    def _result(self):
        windows = pd.DataFrame(self._window_log, columns=WINDOW_LOG_COLUMNS)
        stream_seconds = 0.0
        if self._first_stream is not None:
            stream_seconds = self.stream_now - self._first_stream + 1 / SFREQ
        return SessionResult(
            folder=self.folder, profile=self.profile, windows=windows,
            buzzes=list(self._buzzes),
            latency=pd.DataFrame(self._latency_rows, columns=LATENCY_COLUMNS),
            false_alarms=list(self.controller.false_alarms),
            stream_seconds=stream_seconds, wall_seconds=now() - self._started_at,
            total_blinks=self.rtsp.total_blinks, gaps=self._gaps,
            missing_samples=self._missing, bus_dropped=self.bus.dropped)

    def _write_meta(self, result=None):
        p = self.profile
        meta = {
            "session_id": self.folder.name, "user_id": p.user_id,
            "started": datetime.fromtimestamp(self._started_at).isoformat(timespec="seconds"),
            "source": self.source.describe(),
            "segment": self.chunk_args,
            "profile": {"version": p.version, "model_version": p.model_version,
                        "scorer": p.scorer, "threshold": p.threshold, "created": p.created,
                        "blink_policy": p.artifact_settings.get("blink_policy", "skip")},
            "settings": {"sfreq": p.sfreq, "window_s": WINDOW_SECONDS, "step_s": STEP_SECONDS,
                         "bands": BANDS, "bandpass_hz": BANDPASS_HZ, "line_freq": p.line_freq,
                         "k": p.k, "cooldown_s": p.cooldown_s, "snooze_s": p.snooze_s,
                         "warmup_s": WARMUP_SECONDS, "buzz_blank_s": BUZZ_BLANK_SECONDS,
                         "save_raw": self.save_raw},
            **self.extra_meta,
        }
        if result is not None:
            meta["stopped"] = datetime.now().isoformat(timespec="seconds")
            meta["counts"] = {
                "windows": len(result.windows), "buzzes": len(result.buzzes),
                "false_alarms": len(result.false_alarms), "gaps": result.gaps,
                "missing_samples": result.missing_samples, "blinks": result.total_blinks,
                "stream_seconds": result.stream_seconds, "wall_seconds": result.wall_seconds,
                "bus_events": self.bus.published, "bus_dropped": result.bus_dropped,
                "rows_written": self.recorder.rows_written,
            }
            result.meta = meta
        (self.folder / "meta.json").write_text(json.dumps(json_safe(meta), indent=2),
                                               encoding="utf-8")


def open_session(user_id, source, *, store, calibration=None, recalibrate=False, **session_args):
    """The session manager: get the user's profile, then build their Session.

    Uses the newest saved profile. If there is none (or recalibrate=True), it
    calibrates first: calibration is a dict of calibrate() arguments, at
    least chunks= and ch_names=. The new profile is then loaded back from
    disk, exactly as a later live session would load it.
    """
    check_user_id(user_id)
    profile = None if recalibrate else store.latest(user_id)
    if profile is None:
        if calibration is None:
            raise LookupError(f"user {user_id} has no profile yet: give a calibration recording")
        new = calibrate(user_id=user_id, store=store, **calibration)
        profile = store.load(user_id, new.version)
    log.info("profile %s loaded", profile.model_version)
    return Session(profile, source, **session_args)

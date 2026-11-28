"""
The messages passed between the stages of the real-time path (I-2 ... I-6).

Each interface is a small dataclass, so you can see every field in one place.
I-1 (the raw packet from the EEG board) lives in acquisition.py next to its
decoder, and I-7 (the profile bundle) lives in profile.py next to its store.

Two clocks are used everywhere, and the names say which one:

    stream time  seconds from the start of the recording, worked out from the
                 board's sample counter (sample index / 250). window_start,
                 labels and buzz timing use this clock. In a file replay it
                 runs much faster than the wall clock.
    wall time    the laptop's clock (now(), seconds since 1970). Latency is
                 measured on this clock (received, processed, sent, ACK).
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

import clean_eeg

SFREQ = 250.0       # every stage after acquisition works at 250 Hz
N_CHANNELS = 8      # the headset's planned channel count

# I-3: one row per channel per window. The first five columns are the team's
# Signal -> Detection handoff contract: never rename or reorder them. New
# columns only ever go on the end.
I3_COLUMNS = clean_eeg.TABLE_COLUMNS + ["quality", "blinks"]

# I-4: one row per window.
I4_COLUMNS = ["window_start", "score", "confidence", "state", "model_version"]
STATES = ("focused", "drifting", "unknown")

# latency.csv: six timestamps per buzz on the wall clock, then helpers.
#   t0 newest sample of the deciding window (board counter, mapped to wall time)
#   t1 the laptop received that sample     t2 band power ready
#   t3 decision made                       t4 buzz command sent
#   t5 wristband ACK received
LATENCY_COLUMNS = ["cmd_id", "window_start", "t0", "t1", "t2", "t3", "t4", "t5",
                   "t0_stream", "ack_device_time", "t1_t4_ms", "t0_t5_ms"]


# time.time() only ticks every ~16 ms on Windows before Python 3.13, too
# coarse for latencies in milliseconds. perf_counter() is precise but has no
# fixed zero, so pin it to time.time() once, when this module loads.
_WALL_AT_PERF_ZERO = time.time() - time.perf_counter()


def now():
    """Wall time in seconds (since 1970), precise to microseconds.

    One function, so every stage reads the same clock.
    """
    return _WALL_AT_PERF_ZERO + time.perf_counter()


@dataclass
class Chunk:
    """I-2: a short run of samples from acquisition (25 samples = 0.1 s by default).

    Sample k of the chunk has the sample counter first_index + k, so its
    stream time is (first_index + k) / sfreq. That is how every sample gets a
    timestamp without storing one per sample.
    """
    first_index: int          # sample counter of the first sample
    first_time: float         # its stream time in seconds
    sfreq: float              # always 250 after acquisition
    data: np.ndarray          # samples x channels, in microvolts
    ch_names: list
    gap: bool = False         # samples were lost just before this chunk
    n_missing: int = 0        # how many were lost (0 = unknown, e.g. board restart)
    received_at: float = 0.0  # wall time the laptop received the chunk
    lead_off: bool = False    # the board flagged an electrode off the scalp

    @property
    def n_samples(self):
        return self.data.shape[0]

    @property
    def last_index(self):
        return self.first_index + self.n_samples - 1

    @property
    def last_time(self):
        """Stream time of the newest sample in the chunk."""
        return self.last_index / self.sfreq


@dataclass
class BandPowerWindow:
    """I-3 for one 2 s window: band power rows (one per channel) plus timing.

    rows has the columns I3_COLUMNS. A skipped window still has its rows, with
    NaN band powers, so the skip is visible downstream.
    """
    window_start: float       # stream time of the window's first sample, 3 decimals
    rows: pd.DataFrame
    quality: str              # "ok", or the reason the window was skipped
    blinks: int               # blinks seen in this window (frontal channels)
    t0_stream: float          # stream time of the newest sample in the window
    received_at: float        # t1: wall time that newest sample arrived
    ready_at: float           # t2: wall time the band power was ready
    samples: np.ndarray = None   # raw uV (samples x channels), kept only for calibration
    filtered: np.ndarray = None  # filtered uV, kept only for calibration
    cleaned: np.ndarray = None   # filtered and unmixed uV (only with a matrix), same


@dataclass
class FocusScore:
    """I-4: the focus estimate for one window."""
    window_start: float
    score: float              # 0-1, high = focused. NaN when the state is unknown
    confidence: float         # 0-1, how far the score is from the threshold
    state: str                # "focused", "drifting" or "unknown"
    model_version: str        # e.g. "u1a2b3c4d5/v3/rules"
    decided_at: float = 0.0   # t3, wall time (not written to scores.csv)

    def as_row(self):
        return {name: getattr(self, name) for name in I4_COLUMNS}


@dataclass
class BuzzCommand:
    """I-5: laptop -> wristband. BUZZ {cmd_id, pattern, duration_ms}."""
    cmd_id: int
    pattern: str = "pulse"
    duration_ms: int = 300


@dataclass
class Ack:
    """I-5 answer: wristband -> laptop. ACK {cmd_id, the wristband's own time}."""
    cmd_id: int
    device_time: float


@dataclass
class Dismiss:
    """I-6: wristband -> laptop. DISMISS {time, last cmd_id}.

    The user pressed the button because the buzz was wrong (they were focused).
    """
    time: float               # the wristband's clock, or the laptop's for the hotkey
    last_cmd_id: int

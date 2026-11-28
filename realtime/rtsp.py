"""
RT-SP, real-time signal processing (I-2 chunks in, I-3 band power rows out).

    rtsp = RealtimeSignalProcessor(ch_names, line_freq=50, limits=profile.limits(),
                                   unmix=profile.unmix_matrix())
    for chunk in source.chunks():
        for window in rtsp.process(chunk):    # a new 2 s window every 0.5 s
            window.rows       # I-3: one row per channel
            window.quality    # "ok", or why the window was skipped

What happens to each chunk:
 1. Filter it as it arrives: band-pass 1-40 Hz and a notch at the power line
    (60 Hz in Canada, 50 Hz for many public datasets). The filters are causal
    (they only use samples that already happened, as any live system must),
    and their state carries over from chunk to chunk. So filtering in chunks
    gives exactly the same output as filtering the whole recording in one go.
 2. Blink removal, only if the user's profile has an unmixing matrix M
    (calibration fits one when blinks would skip more than ~30% of windows,
    see unmix.py): every filtered sample x becomes M @ x. That is one 8 x 8
    multiply per sample, with no state and no fitting during the session.
 3. Every 0.5 s, cut the newest 2 s window. Windows sit on the same grid as
    clean_eeg.py: 0, 0.5, 1.0 ... s from the start of the recording, so a
    labels file made for the offline table also fits these windows.
 4. Quality gate (the first reason that applies is reported):
        gap         samples are missing inside the window
        warmup      the filters were still settling (just after the start or a gap)
        after_buzz  the window overlaps the 2 s after a buzz (the motor shakes
                    the electrodes)
        off_scale   an electrode is off the scalp (the board's lead-off flag),
                    the ADC saturated, or the swing is far too big for brain signal
        flat        a channel barely moves (disconnected electrode)
        blink       a blink on a frontal (Fp/AF) channel
        ptp         peak-to-peak over this user's per-channel limit
    The limits (ptp, flat, blink) come from calibration (calibration.py).
    Blinks are counted in every window, skipped or not, on the signal BEFORE
    unmixing: that count is the "blinks" feature column. With a matrix, the
    blink and ptp checks look at the cleaned signal, so a window is skipped
    only for a blink the matrix didn't remove. The off_scale and flat checks
    always look at the signal before unmixing: M mixes channels, so a dead
    electrode would no longer look flat after it.
 5. Band power for theta, alpha and beta per channel (from the cleaned signal
    when there is a matrix), the same way clean_eeg.py
    does it: one Welch periodogram over the whole 2 s window, mean PSD inside
    each band, in uV^2/Hz. Skipped windows still get rows, with NaN band
    power, so the skip is visible downstream.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos, welch

from clean_eeg import BANDPASS_HZ, BANDS, DEFAULT_LINE_HZ, STEP_SECONDS, WINDOW_SECONDS

from .acquisition import BUFFER_SECONDS, RingBuffer
from .interfaces import I3_COLUMNS, SFREQ, BandPowerWindow, now

FILTER_ORDER = 4          # Butterworth band-pass, order 4 per edge
NOTCH_Q = 30              # notch width = line_freq / Q (2 Hz at 60 Hz)
WARMUP_SECONDS = 1.0      # windows that start this soon after (re)starting the filters are skipped
BUZZ_BLANK_SECONDS = 2.0  # skip windows that overlap this long after a buzz
OFFSCALE_UV = 1000.0      # a 1 mV peak-to-peak swing after filtering is not brain signal
FLAT_UV = 0.5             # below this peak-to-peak (uV) a channel is flat, whatever the profile says
BLINK_MERGE_SECONDS = 0.3  # threshold crossings closer than this are the same blink

FRONTAL_PREFIXES = ("FP", "AF")  # the electrodes closest to the eyes see blinks best


@dataclass
class ArtifactLimits:
    """The per-user thresholds for the quality gate, one value per channel."""
    ptp_uv: np.ndarray            # peak-to-peak limit (PTP_FACTOR x calibration median)
    flat_uv: np.ndarray           # below this peak-to-peak the channel counts as flat
    blink_uv: np.ndarray          # blink threshold (NaN on non-frontal channels)
    offscale_uv: float = OFFSCALE_UV
    rail_uv: float = None         # |raw sample| at or above this = ADC saturated (None = unknown)


def frontal_channels(ch_names):
    """Indices of the Fp/AF channels, the ones used to find blinks."""
    return [i for i, ch in enumerate(ch_names) if ch.upper().startswith(FRONTAL_PREFIXES)]


def design_filter(sfreq=SFREQ, line_freq=DEFAULT_LINE_HZ, band=BANDPASS_HZ):
    """Band-pass + notch as second-order sections (numerically safer for IIR filters)."""
    lo, hi = band
    sections = [butter(FILTER_ORDER, [lo, hi], btype="bandpass", fs=sfreq, output="sos")]
    if line_freq and line_freq < sfreq / 2:
        b, a = iirnotch(line_freq, NOTCH_Q, fs=sfreq)
        sections.append(tf2sos(b, a))
    return np.vstack(sections)


class CausalFilter:
    """Filters chunk after chunk, keeping the filter's memory (state) in between."""

    def __init__(self, sos):
        self.sos = sos
        self.zi = None

    def reset(self, first_sample):
        # Start as if the signal had always sat at its first value. Without
        # this the filter sees a jump from 0 to the electrode's DC offset
        # (often thousands of uV) and rings for seconds.
        first_sample = np.asarray(first_sample, dtype=float)
        self.zi = sosfilt_zi(self.sos)[:, :, None] * first_sample[None, None, :]

    def __call__(self, block):
        """block: samples x channels. Returns the filtered block, same shape."""
        if self.zi is None:
            self.reset(block[0])
        out, self.zi = sosfilt(self.sos, block, axis=0, zi=self.zi)
        return out


def band_powers(window_uv, sfreq=SFREQ):
    """theta/alpha/beta for each channel of one window (samples x channels).

    Same method as clean_eeg.band_power_table: one Welch periodogram over the
    whole window, then the mean PSD inside each band, in uV^2/Hz.
    Returns an array of channels x bands, bands in the order of BANDS.
    """
    freqs, psd = welch(window_uv, fs=sfreq, nperseg=window_uv.shape[0], axis=0)
    return np.column_stack([psd[(freqs >= lo) & (freqs < hi)].mean(axis=0)
                            for lo, hi in BANDS.values()])


def find_blinks(frontal_uv, thresholds_uv, sfreq=SFREQ):
    """Blinks in one window: (first sample, last sample) of each one.

    frontal_uv: samples x frontal channels. A blink is a swing away from the
    window's median bigger than the channel's threshold, on any frontal
    channel. Crossings close together are one blink (it shows on Fp1 and Fp2).
    """
    if frontal_uv.shape[1] == 0:
        return []
    deviation = np.abs(frontal_uv - np.median(frontal_uv, axis=0))
    above = np.flatnonzero((deviation > thresholds_uv).any(axis=1))
    if above.size == 0:
        return []
    merge = int(BLINK_MERGE_SECONDS * sfreq)
    breaks = np.flatnonzero(np.diff(above) > merge)
    starts = np.r_[above[0], above[breaks + 1]]
    ends = np.r_[above[breaks], above[-1]]
    return list(zip(starts, ends))


def artifact_reason(raw_uv, filtered_uv, limits, frontal, lead_off=False, sfreq=SFREQ,
                    cleaned_uv=None):
    """The artifact part of the quality gate, for one window.

    raw_uv / filtered_uv: the window before / after the filters.
    cleaned_uv: after the unmixing matrix too (None when there is no matrix).
    Returns (reason, blinks): reason is "ok", "off_scale", "flat", "blink" or
    "ptp"; blinks lists (first, last) sample of each blink seen BEFORE
    unmixing (the feature count). limits=None (during calibration, before
    there are any limits) checks only the fixed sanity limits. Calibration
    calls this too, so calibration and live windows are judged the same way.
    """
    # Electrode problems: judged before unmixing.
    ptp = filtered_uv.max(axis=0) - filtered_uv.min(axis=0)
    rail = limits.rail_uv if limits is not None else None
    offscale = limits.offscale_uv if limits is not None else OFFSCALE_UV
    blinks = []
    if limits is not None and frontal:
        blinks = find_blinks(filtered_uv[:, frontal], limits.blink_uv[frontal], sfreq)
    if lead_off or (ptp > offscale).any() or (
            rail is not None and (np.abs(raw_uv) >= rail).any()):
        return "off_scale", blinks
    flat = np.maximum(limits.flat_uv, FLAT_UV) if limits is not None else FLAT_UV
    if (ptp < flat).any():
        return "flat", blinks
    if limits is None:
        return "ok", blinks

    # Artifacts: judged on the signal band power will be computed from.
    judged = filtered_uv if cleaned_uv is None else cleaned_uv
    left = blinks
    if cleaned_uv is not None and frontal:
        left = find_blinks(cleaned_uv[:, frontal], limits.blink_uv[frontal], sfreq)
    if left:
        return "blink", blinks
    if (judged.max(axis=0) - judged.min(axis=0) > limits.ptp_uv).any():
        return "ptp", blinks
    return "ok", blinks


class RealtimeSignalProcessor:
    """RT-SP for one session. Feed it every chunk in order with process()."""

    def __init__(self, ch_names, sfreq=SFREQ, line_freq=DEFAULT_LINE_HZ, limits=None,
                 unmix=None, keep_samples=False):
        self.ch_names = list(ch_names)
        self.sfreq = sfreq
        self.win = int(round(WINDOW_SECONDS * sfreq))
        self.step = int(round(STEP_SECONDS * sfreq))
        self.filter = CausalFilter(design_filter(sfreq, line_freq))
        n = len(self.ch_names)
        self.unmix = None if unmix is None else np.asarray(unmix, dtype=float)
        if self.unmix is not None and self.unmix.shape != (n, n):
            raise ValueError(f"unmixing matrix is {self.unmix.shape}, expected {(n, n)}")
        # Raw, filtered (and cleaned) samples side by side, so one lookup gets all.
        n_parts = 2 if self.unmix is None else 3
        self.buffer = RingBuffer(n_parts * n, int(BUFFER_SECONDS * sfreq))
        self.limits = limits
        self.frontal = frontal_channels(self.ch_names)
        self.keep_samples = keep_samples   # calibration needs the samples of every window
        self.kept_filtered = []            # ... and the whole filtered recording (for ICA)
        self.next_start = None    # sample index where the next window starts
        self.settled_from = None  # windows starting before this index are "warmup"
        self.buzz_times = []      # stream times of recent buzzes
        self.total_blinks = 0     # distinct blinks so far (each window overlaps the last)
        self._last_blink_end = -np.inf

    def mark_buzz(self, t_stream):
        """The controller buzzed at this stream time: skip the windows it shakes."""
        self.buzz_times.append(t_stream)

    def process(self, chunk):
        """Take one I-2 chunk, return the windows (BandPowerWindow) it completed."""
        if list(chunk.ch_names) != self.ch_names:
            raise ValueError(f"chunk has channels {chunk.ch_names}, expected {self.ch_names}")
        windows = []
        # Feed the chunk in pieces of at most one step, so no window's samples
        # get pushed out of the 4 s buffer before that window is cut.
        for offset in range(0, chunk.n_samples, self.step):
            block = chunk.data[offset:offset + self.step]
            first = chunk.first_index + offset
            if self.next_start is None or (offset == 0 and chunk.gap):
                self._restart(first, block[0])
            filtered = self.filter(block)
            parts = [block, filtered]
            if self.unmix is not None:
                parts.append(filtered @ self.unmix.T)   # x_clean = M @ x, for every sample
            if self.keep_samples:
                self.kept_filtered.append(filtered)
            self.buffer.push(first, np.hstack(parts), flag=chunk.lead_off)
            newest = first + len(block) - 1
            while self.next_start + self.win - 1 <= newest:
                windows.append(self._cut_window(self.next_start, chunk.received_at))
                self.next_start += self.step
        return windows

    def _restart(self, first_index, first_sample):
        """Start (or, after a gap, restart) the filters."""
        # A gap is a jump in the signal, so the filters start over instead of
        # ringing across it, and the next second counts as warmup again.
        self.filter.reset(first_sample)
        self.settled_from = first_index + int(round(WARMUP_SECONDS * self.sfreq))
        if self.next_start is None:
            # First window: the next point on the grid 0, 0.5, 1.0 ... s.
            self.next_start = -(-first_index // self.step) * self.step

    def _cut_window(self, start, received_at):
        n = len(self.ch_names)
        window_start = round(start / self.sfreq, 3)
        t0 = (start + self.win - 1) / self.sfreq          # newest sample in the window
        found = self.buffer.get(start, self.win)
        raw = filtered = cleaned = None
        blinks = []
        if found is None:
            reason = "gap"
        else:
            parts, lead_off = found
            raw, filtered = parts[:, :n], parts[:, n:2 * n]
            if self.unmix is not None:
                cleaned = parts[:, 2 * n:]
            if start < self.settled_from:
                reason = "warmup"
            else:
                reason, blinks = artifact_reason(raw, filtered, self.limits, self.frontal,
                                                 bool(lead_off.any()), self.sfreq, cleaned)
                self._count_distinct_blinks(start, blinks)
                if self._shaken_by_buzz(window_start):
                    reason = "after_buzz"

        if reason == "ok":
            powers = band_powers(filtered if cleaned is None else cleaned, self.sfreq)
        else:
            powers = np.full((n, len(BANDS)), np.nan)
        rows = pd.DataFrame({"window_start": window_start, "channel": self.ch_names,
                             **{band: powers[:, i] for i, band in enumerate(BANDS)},
                             "quality": reason, "blinks": len(blinks)}, columns=I3_COLUMNS)
        keep = self.keep_samples and found is not None
        return BandPowerWindow(window_start, rows, reason, len(blinks), t0, received_at, now(),
                               samples=raw if keep else None,
                               filtered=filtered if keep else None,
                               cleaned=cleaned if keep else None)

    def _shaken_by_buzz(self, window_start):
        # The window [start, start + 2 s) overlaps [buzz, buzz + 2 s).
        self.buzz_times = [b for b in self.buzz_times
                           if b + BUZZ_BLANK_SECONDS > window_start]  # forget old ones
        return any(b - WINDOW_SECONDS < window_start < b + BUZZ_BLANK_SECONDS
                   for b in self.buzz_times)

    def _count_distinct_blinks(self, start, blinks):
        """Keep a running count of distinct blinks. Windows overlap, so each
        blink shows up in up to four of them: count it only the first time."""
        for first, last in blinks:
            if start + first > self._last_blink_end + BLINK_MERGE_SECONDS * self.sfreq:
                self.total_blinks += 1
            self._last_blink_end = max(self._last_blink_end, start + last)

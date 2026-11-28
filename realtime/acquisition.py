"""
Acquisition (I-1 in, I-2 out): get samples from the headset, or from a file.

Every source has a chunks() method that yields I-2 chunks (interfaces.Chunk):
a short run of samples in microvolts at 250 Hz, the sample counter of the
first sample, a gap flag and the wall time the laptop received it.

    source = FileReplaySource("path/to/recording.edf")
    for chunk in source.chunks():          # 25 samples (0.1 s) per chunk
        ...

Sources:
    FileReplaySource  any file MNE can read (.fif .edf .bdf .set .vhdr). Used
                      for tests and public datasets. Picks 8 channels,
                      converts to uV, resamples to 250 Hz, and can drop
                      chunks on purpose to test gap handling.
    ArraySource       a numpy array already in uV at 250 Hz (synthetic tests).
    SerialSource      the EEG board over USB serial. Needs pyserial, which is
                      imported only when you actually use this source.
    BLE               not written yet. It would decode the same I-1 packets
                      through packets_to_chunks(), just read from a Bluetooth
                      characteristic instead of a serial port.

Rules every source follows:
    - Check the sample counter and log gaps, but never fill them in. Made-up
      samples would look like real brain data to everything downstream.
    - Every sample has a timestamp: sample k of a chunk is at
      (first_index + k) / 250 s of stream time.

The I-1 packet layout below is a PLACEHOLDER until Hardware confirms it.
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .interfaces import N_CHANNELS, SFREQ, Chunk, now

log = logging.getLogger(__name__)

CHUNK_SAMPLES = 25          # 0.1 s per chunk at 250 Hz
BUFFER_SECONDS = 4.0        # the ring buffer keeps the newest 4 s

# ---------------------------------------------------------------------------
# I-1: the raw packet from the board (PLACEHOLDER, Hardware hasn't confirmed)
#   4 bytes      sample counter, unsigned 32-bit, big-endian
#   8 x 3 bytes  one sample per channel, signed 24-bit (two's complement), big-endian
#   1 byte       status: bit 7 = lead-off (an electrode is off the scalp),
#                bits 0-6 = battery percent
# = 29 bytes per sample time, 250 packets per second.
# A real serial stream also needs a way to find where a packet starts (a sync
# byte, or framing like COBS). That isn't in the placeholder yet: ask Hardware.
# ---------------------------------------------------------------------------
PACKET_SIZE = 4 + N_CHANNELS * 3 + 1
COUNTER_MODULO = 2 ** 32
LEAD_OFF_BIT = 0x80
BATTERY_MASK = 0x7F
MAX_GAP_SECONDS = 60.0      # a counter jump bigger than this means the board restarted

# The placeholder montage: a frontal + posterior mix. Frontal sites see focus
# (theta, beta) and blinks; posterior sites see alpha.
DEFAULT_MONTAGE = ["Fp1", "Fp2", "F3", "F4", "Fz", "Pz", "O1", "O2"]

# Electrodes that are not scalp sites, so never picked as a fallback:
# mastoid / earlobe references, and eye, heart and muscle channels.
NOT_SCALP_NAMES = {"M1", "M2", "A1", "A2", "REF", "GND"}
NOT_SCALP_PREFIXES = ("EOG", "VEOG", "HEOG", "ECG", "EKG", "EMG")


@dataclass
class Packet:
    """I-1: one sample time from the board, as it arrives on the wire."""
    counter: int
    counts: np.ndarray     # one signed ADC reading per channel
    status: int

    @property
    def lead_off(self):
        return bool(self.status & LEAD_OFF_BIT)

    @property
    def battery(self):
        return self.status & BATTERY_MASK


@dataclass
class DeviceProfile:
    """How to turn the board's ADC counts into microvolts.

    The numbers are a placeholder for an ADS1299-style 24-bit EEG chip until
    Hardware tells us theirs.
    """
    name: str = "placeholder-ads1299"
    sfreq: float = SFREQ
    gain: float = 24.0
    vref: float = 4.5        # volts
    adc_bits: int = 24

    @property
    def uv_per_count(self):
        # A signed ADC spans -Vref/gain ... +Vref/gain in 2^bits steps.
        return 2 * self.vref / self.gain / 2 ** self.adc_bits * 1e6

    @property
    def rail_uv(self):
        """The biggest value the ADC can report. A sample here means it saturated."""
        return self.vref / self.gain * 1e6


def decode_packet(data):
    """Bytes from the wire -> Packet. Raises ValueError on a wrong-sized packet."""
    if len(data) != PACKET_SIZE:
        raise ValueError(f"packet is {len(data)} bytes, expected {PACKET_SIZE}")
    counter = int.from_bytes(data[0:4], "big")
    raw = np.frombuffer(bytes(data[4:4 + 3 * N_CHANNELS]), dtype=np.uint8)
    raw = raw.reshape(N_CHANNELS, 3).astype(np.int32)
    counts = (raw[:, 0] << 16) | (raw[:, 1] << 8) | raw[:, 2]
    counts = np.where(counts >= 2 ** 23, counts - 2 ** 24, counts)  # two's complement
    return Packet(counter, counts, data[-1])


def encode_packet(counter, counts, status=0):
    """Packet fields -> bytes, the reverse of decode_packet (for tests and simulators)."""
    out = bytearray((counter % COUNTER_MODULO).to_bytes(4, "big"))
    for value in counts:
        out += int(value).to_bytes(3, "big", signed=True)
    out.append(status)
    return bytes(out)


def counts_to_uv(counts, device=None):
    device = device or DeviceProfile()
    return np.asarray(counts, dtype=float) * device.uv_per_count


class CounterTracker:
    """Checks the board's sample counter and turns it into a sample index.

    A jump forward means packets were lost: that's a gap. We log it and carry
    on, and the lost samples stay lost (the index jumps too, so every later
    sample keeps its true time). A jump backward, or a huge jump, means the
    board restarted. We can't know how much was lost, so the index just
    continues and the gap is logged with n_missing = 0 ("unknown").
    """

    def __init__(self, first_index=0, sfreq=SFREQ):
        self.first_index = first_index
        self.max_gap = int(MAX_GAP_SECONDS * sfreq)
        self.next_counter = None
        self.next_index = None
        self.gaps = []          # (index where data resumes, n_missing)

    def check(self, counter, n=1):
        """Return (index, n_missing, gap) for a run of n samples starting at counter."""
        if self.next_counter is None:     # the very first packet
            self.next_counter, self.next_index = counter, self.first_index
        jump = (counter - self.next_counter) % COUNTER_MODULO
        gap = jump != 0
        if jump > self.max_gap:           # went backwards or jumped absurdly far
            log.warning("sample counter jumped from %d to %d: board restart?",
                        self.next_counter, counter)
            jump = 0
        index = self.next_index + jump
        if gap:
            self.gaps.append((index, jump))
            log.info("gap: %d samples missing before sample %d", jump, index)
        self.next_counter = (counter + n) % COUNTER_MODULO
        self.next_index = index + n
        return index, jump, gap


class RingBuffer:
    """Keeps the newest samples (4 s by default) with their sample indices.

    Because each sample keeps its index, a window can be looked up by index and
    we can tell when samples inside it are missing (a gap).
    """

    def __init__(self, n_columns, capacity=int(BUFFER_SECONDS * SFREQ)):
        self.capacity = capacity
        self.data = np.zeros((capacity, n_columns))
        self.index = np.full(capacity, -1, dtype=np.int64)
        self.flags = np.zeros(capacity, dtype=bool)
        self.pos = 0       # where the next sample goes
        self.count = 0     # how many slots hold real samples

    def push(self, first_index, block, flag=False):
        n = len(block)
        if n > self.capacity:
            raise ValueError("block is bigger than the ring buffer")
        slots = (self.pos + np.arange(n)) % self.capacity
        self.data[slots] = block
        self.index[slots] = first_index + np.arange(n)
        self.flags[slots] = flag
        self.pos = (self.pos + n) % self.capacity
        self.count = min(self.capacity, self.count + n)

    def get(self, start_index, n):
        """Samples start_index ... start_index + n - 1 as (data, flags), or None if any are missing."""
        slots = (self.pos - self.count + np.arange(self.count)) % self.capacity  # oldest first
        indices = self.index[slots]
        wanted = slots[(indices >= start_index) & (indices < start_index + n)]
        if len(wanted) != n:
            return None
        return self.data[wanted], self.flags[wanted]


# ---------------------------------------------------------------------------
# Headset sources
# ---------------------------------------------------------------------------
def packets_to_chunks(packets, ch_names=None, device=None, chunk_samples=CHUNK_SAMPLES):
    """Turn a stream of raw I-1 packets (bytes) into I-2 chunks.

    A gap ends the current chunk early, so no chunk ever spans missing samples.
    """
    device = device or DeviceProfile()
    if device.sfreq != SFREQ:
        # Our placeholder board samples at 250 Hz. A board at another rate
        # needs a streaming resampler here before anything downstream.
        raise ValueError(f"device samples at {device.sfreq} Hz, expected {SFREQ:g}")
    ch_names = list(ch_names or DEFAULT_MONTAGE)
    tracker = CounterTracker(sfreq=device.sfreq)
    rows, first_index, gap, n_missing, lead_off = [], None, False, 0, False

    def finish():
        return Chunk(first_index, first_index / device.sfreq, device.sfreq,
                     np.array(rows), ch_names, gap, n_missing, now(), lead_off)

    for data in packets:
        packet = decode_packet(data)
        index, missing, is_gap = tracker.check(packet.counter)
        if is_gap and rows:
            yield finish()
            rows, gap, n_missing, lead_off = [], False, 0, False
        if is_gap:
            gap, n_missing = True, n_missing + missing
        if not rows:
            first_index = index
        rows.append(counts_to_uv(packet.counts, device))
        lead_off = lead_off or packet.lead_off
        if len(rows) == chunk_samples:
            yield finish()
            rows, gap, n_missing, lead_off = [], False, 0, False
    if rows:
        yield finish()


class SerialSource:
    """The EEG board over USB serial (I-1 packets in, I-2 chunks out).

        source = SerialSource("COM5")             # or "/dev/ttyUSB0" on Linux/macOS
        for chunk in source.chunks(): ...

    Needs pyserial (pip install pyserial). It's imported only here, so nobody
    has to install it until there's hardware. Untested until the board exists.
    """

    def __init__(self, port, baudrate=115200, device=None, ch_names=None,
                 chunk_samples=CHUNK_SAMPLES):
        self.port, self.baudrate = port, baudrate
        self.device = device or DeviceProfile()
        self.ch_names = list(ch_names or DEFAULT_MONTAGE)
        self.chunk_samples = chunk_samples
        self.markers = []
        self._stop = False

    def describe(self):
        return {"type": "serial", "port": self.port, "device": self.device.name,
                "channels": self.ch_names}

    def stop(self):
        self._stop = True

    def _packets(self):
        try:
            import serial  # pyserial, optional
        except ImportError:
            raise ImportError("SerialSource needs pyserial: pip install pyserial") from None
        buffer = bytearray()
        with serial.Serial(self.port, self.baudrate, timeout=1) as port:
            while not self._stop:
                # Read whatever has arrived and cut it into whole packets. A
                # read can stop in the middle of a packet, so keep the rest.
                buffer += port.read(max(PACKET_SIZE, port.in_waiting))
                while len(buffer) >= PACKET_SIZE:
                    yield bytes(buffer[:PACKET_SIZE])
                    del buffer[:PACKET_SIZE]

    def chunks(self, **_ignored):
        return packets_to_chunks(self._packets(), self.ch_names, self.device,
                                 self.chunk_samples)


# ---------------------------------------------------------------------------
# Replay sources (for tests and public datasets)
# ---------------------------------------------------------------------------
class ArraySource:
    """Replays a uV array (samples x channels, already at 250 Hz) as I-2 chunks.

    Sample counters are positions in the array, so window_start values line
    up with the start of the recording.
    drop_chunks: chunk numbers to lose on purpose (chunk n = samples
                 n*chunk_samples onwards). drop_prob: chance to lose each chunk.
    """

    def __init__(self, data_uv, ch_names, sfreq=SFREQ, chunk_samples=CHUNK_SAMPLES,
                 drop_chunks=(), drop_prob=0.0, seed=0, markers=()):
        if sfreq != SFREQ:
            raise ValueError(f"ArraySource needs {SFREQ:g} Hz data, got {sfreq}")
        self.data = np.asarray(data_uv, dtype=float)
        self.ch_names = list(ch_names)
        if self.data.shape[1] != len(self.ch_names):
            raise ValueError("data must be samples x channels, one column per name")
        self.sfreq = sfreq
        self.chunk_samples = chunk_samples
        self.drop_chunks = set(drop_chunks)
        self.drop_prob = drop_prob
        self.seed = seed
        self.markers = sorted(markers)   # (stream time, description)

    @property
    def duration_s(self):
        return len(self.data) / self.sfreq

    def describe(self):
        return {"type": "array", "channels": self.ch_names, "seconds": self.duration_s,
                "drop_prob": self.drop_prob, "drop_chunks": sorted(self.drop_chunks)}

    def chunks(self, start_s=0.0, stop_s=None, realtime=False, speed=1.0):
        """Yield chunks for the part of the recording from start_s to stop_s.

        realtime=True paces the chunks to the wall clock (speed 1 = 1x),
        otherwise they come as fast as the code can take them.
        """
        start = int(round(start_s * self.sfreq))
        stop = len(self.data) if stop_s is None else min(len(self.data), int(round(stop_s * self.sfreq)))
        tracker = CounterTracker(first_index=start, sfreq=self.sfreq)
        # Here the counter is the position in the file, so we know where the
        # stream starts even if its very first chunk is lost. Without this, a
        # lost first chunk would shift every later sample (and window_start)
        # early by one chunk, with no gap logged.
        tracker.next_counter, tracker.next_index = start, start
        rng = np.random.default_rng(self.seed)
        clock_start = None
        for first in range(start, stop, self.chunk_samples):
            block = self.data[first:min(first + self.chunk_samples, stop)]
            if realtime:
                # A chunk exists only once its last sample has been recorded.
                if clock_start is None:
                    clock_start = now()
                due = clock_start + (first + len(block) - start) / self.sfreq / speed
                _sleep_until(due)
            lost = (first // self.chunk_samples in self.drop_chunks
                    or (self.drop_prob > 0 and rng.random() < self.drop_prob))
            if lost:
                continue  # lost in transit: the next chunk's counter will jump
            index, n_missing, gap = tracker.check(first, n=len(block))
            yield Chunk(index, index / self.sfreq, self.sfreq, block.copy(),
                        self.ch_names, gap, n_missing, now())


def _sleep_until(t_wall):
    delay = t_wall - now()
    if delay > 0:
        time.sleep(delay)


class FileReplaySource(ArraySource):
    """Replays an EEG file as if it were the headset.

        source = FileReplaySource("recording.edf")                  # placeholder montage
        source = FileReplaySource("recording.fif", channels=["AF3", "AF4", ...])
        for chunk in source.chunks(start_s=120): ...

    Loads the file with MNE, keeps 8 EEG channels (see pick_channels), converts
    volts to uV and resamples to 250 Hz. Task markers come from the file's
    annotations, or from a BIDS *_events.tsv file next to it.
    """

    def __init__(self, path, channels=None, n_channels=N_CHANNELS, **kwargs):
        import mne
        self.path = Path(path)
        raw = mne.io.read_raw(self.path, preload=True, verbose="error")
        raw.pick("eeg")
        self.orig_sfreq = raw.info["sfreq"]
        self.line_freq = raw.info["line_freq"]
        self.slot_map = pick_channels(raw.ch_names, channels or DEFAULT_MONTAGE, n_channels)
        picked = list(self.slot_map.values())
        raw.pick(picked)
        raw.reorder_channels(picked)
        markers = _read_markers(raw, self.path)
        if raw.info["sfreq"] != SFREQ:
            raw.resample(SFREQ, verbose="error")
        super().__init__(raw.get_data().T * 1e6, picked, SFREQ, markers=markers, **kwargs)

    def describe(self):
        info = super().describe()
        info.update(type="file", file=self.path.name, orig_sfreq=self.orig_sfreq,
                    channel_map=self.slot_map)
        return info


def _plain_name(name):
    """'EEG Fp1-REF' -> 'FP1', so names from different systems can be compared."""
    name = name.strip()
    if name.upper().startswith("EEG"):
        name = name[3:]
    return name.strip(" _").split("-")[0].strip().upper()


def pick_channels(available, wanted=DEFAULT_MONTAGE, n_channels=N_CHANNELS):
    """Choose which channels in a file fill the montage slots.

    Returns {slot name: channel name in the file}, in slot order.
    1. A slot whose name is in the file (any upper/lower case) gets that channel.
    2. An empty slot gets the nearest unused scalp electrode on the standard
       10-05 cap (e.g. Fp1 -> AF3 on an Emotiv headset), so the frontal +
       posterior mix survives. Reference electrodes (M1/M2, A1/A2) are never used.
    3. Anything still empty gets the next unused channel in file order.
    Files with fewer channels than slots give fewer channels (with a warning).
    """
    plain = {_plain_name(ch): ch for ch in available}
    usable = [ch for ch in available if _is_scalp(ch)]
    slots = list(wanted)[:n_channels]
    chosen = {slot: plain.get(_plain_name(slot)) for slot in slots}

    positions = _standard_positions()
    for slot in slots:
        if chosen[slot] is not None:
            continue
        unused = [ch for ch in usable if ch not in chosen.values()]
        target = positions.get(_plain_name(slot))
        placed = [ch for ch in unused if _plain_name(ch) in positions]
        if target is not None and placed:
            chosen[slot] = min(placed, key=lambda ch: np.linalg.norm(
                positions[_plain_name(ch)] - target))
        elif unused:
            chosen[slot] = unused[0]

    missing = [slot for slot, ch in chosen.items() if ch is None]
    if missing:
        log.warning("only %d channels available, montage slots %s left empty",
                    len(slots) - len(missing), missing)
    substitutes = {s: ch for s, ch in chosen.items() if ch and _plain_name(ch) != _plain_name(s)}
    if substitutes:
        log.info("channel fallbacks: %s", substitutes)
    return {slot: ch for slot, ch in chosen.items() if ch is not None}


def _is_scalp(name):
    name = _plain_name(name)
    return name not in NOT_SCALP_NAMES and not name.startswith(NOT_SCALP_PREFIXES)


def _standard_positions():
    """Electrode name (upper case) -> 3D position on the standard 10-05 cap."""
    import mne
    # MNE 1.13 renamed "standard_1005" to "colin27_1005" (same positions).
    name = ("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages()
            else "standard_1005")
    montage = mne.channels.make_standard_montage(name)
    return {name.upper(): np.asarray(pos)
            for name, pos in montage.get_positions()["ch_pos"].items()}


def _read_markers(raw, path):
    """Task markers as (stream time, description): annotations, else a BIDS events.tsv."""
    import mne
    markers = []
    if len(raw.annotations):
        events, ids = mne.events_from_annotations(raw, verbose="error")
        names = {code: desc for desc, code in ids.items()}
        markers = [((sample - raw.first_samp) / raw.info["sfreq"], names[code])
                   for sample, _, code in events]
    else:
        stem = path.name.split(".")[0]
        events_tsv = path.with_name(stem.removesuffix("_eeg") + "_events.tsv")
        if stem.endswith("_eeg") and events_tsv.exists():
            import pandas as pd
            table = pd.read_csv(events_tsv, sep="\t")
            column = next((c for c in ("trial_type", "value") if c in table), None)
            for _, row in table.iterrows():
                markers.append((float(row["onset"]),
                                str(row[column]) if column else "event"))
    return sorted(markers)

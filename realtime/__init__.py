"""
Project FOCUS · Software · Real-time path

The live loop: EEG headset -> laptop -> wristband buzz when focus drifts.
One process per user session, and a new focus result every 0.5 s.

    acquisition.py   source of I-2 chunks (headset, or a recorded file)
    rtsp.py          I-2 chunks -> I-3 band power rows per 2 s window
    detector.py      I-3 rows   -> I-4 focus score
    controller.py    I-4 scores -> I-5 buzz command (and takes I-6 dismisses)
    wristband.py     sends the buzz and gets the ACK back
    bus.py           in-process event bus that every stage publishes to
    recorder.py      writes the session folder from the bus, in the background
    profile.py       I-7 profile bundle (limits, baseline, model) and its store
    calibration.py   builds a new profile from a calibration recording
    session.py       wires it all together for one user and one session
    replay.py        runs a recorded file through all of it and scores the result

Each stage calls the next one directly. Each one also publishes what it made
to the event bus. The hardware doesn't exist yet, so this runs on recorded EEG:

    python -m realtime.replay path/to/recording.fif --line-freq 50

Tests (synthetic data only):

    python -m pytest tests -k realtime
"""

import sys
from pathlib import Path

# clean_eeg.py and focus_detector.py are plain scripts in their own folders,
# not packages. Put those folders on the import path so this package can reuse
# their settings and feature code instead of copying them (pytest does the
# same thing, see pyproject.toml).
_REPO = Path(__file__).resolve().parent.parent
for _folder in ("signal_processing", "detection"):
    _path = str(_REPO / _folder)
    if _path not in sys.path:
        sys.path.append(_path)

"""
I-7 profile bundle: everything the real-time path needs to know about one user.

    store = ProfileStore("profiles")
    profile = store.latest("u1a2b3c4d5")       # None if this user has no profile yet
    profile = store.save(new_profile)          # always a NEW version, never overwrites

On disk, every version is kept:

    profiles/<user_id>/v1/profile.json         artifact settings, baseline, threshold, K ...
    profiles/<user_id>/v1/model.joblib         the trained LR/LDA model (only for those scorers)
    profiles/<user_id>/v2/...

user_id must be a pseudonym (letters, digits, - and _), never a real name.
pseudonym("anything") makes a stable one. The profiles/ folder is gitignored:
a profile is personal data and must never be committed.

The session loads one profile when it starts and never swaps it mid-session,
so every score in a session comes from one profile version.
Learning & policy (retraining between sessions from past session folders) is
not written yet. It would build a new Profile and store.save() it, nothing else.
"""

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from clean_eeg import DEFAULT_LINE_HZ

from .interfaces import SFREQ
from .rtsp import OFFSCALE_UV, ArtifactLimits

log = logging.getLogger(__name__)

PROFILE_FILE = "profile.json"
MODEL_FILE = "model.joblib"
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Feedback defaults (the design's starting values)
DEFAULT_K = 3              # buzz only after this many drifting updates in a row
DEFAULT_COOLDOWN_S = 60.0  # no second buzz within this long
DEFAULT_SNOOZE_S = 300.0   # a dismiss silences the wristband this long


def pseudonym(text):
    """A stable pseudonymous user id made from any text (e.g. a file name)."""
    return "u" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def check_user_id(user_id):
    if not USER_ID_PATTERN.match(user_id or ""):
        raise ValueError(f"user id {user_id!r} must be 1-64 letters, digits, - or _ "
                         "(and a pseudonym, never a real name)")
    return user_id


@dataclass
class Profile:
    """I-7. Saved as profile.json (plus model.joblib for an LR/LDA scorer)."""
    user_id: str
    version: int = 0                  # set by ProfileStore.save
    created: str = ""
    channels: list = field(default_factory=list)
    sfreq: float = SFREQ
    line_freq: float = DEFAULT_LINE_HZ
    # Signal's part: per-channel limits for the quality gate ({name: {channel: uV}}),
    # the blink policy ("skip" or "unmix") and, for unmix, the 8 x 8 cleaning
    # matrix with how it was made (see calibration.py and unmix.py).
    artifact_settings: dict = field(default_factory=dict)
    # Detection's part: baseline of each feature, and how to score.
    # baseline_mean/sd describe every feature over the clean calibration
    # windows (their keys are also the model's input features). The rules
    # scorer uses rule_baseline instead: {"feature", "centre", "spread"} of
    # the log rule feature, from focus_detector.rule_baseline() (median and
    # 1.4826 x MAD), so it scores exactly like focus_detector.rules_score().
    baseline_mean: dict = field(default_factory=dict)
    baseline_sd: dict = field(default_factory=dict)
    rule_baseline: dict = field(default_factory=dict)
    scorer: str = "rules"             # "rules", "lr" or "lda"
    model_file: str = None
    threshold: float = 0.5            # score >= threshold = focused
    # Feedback's part
    k: int = DEFAULT_K
    cooldown_s: float = DEFAULT_COOLDOWN_S
    snooze_s: float = DEFAULT_SNOOZE_S
    # How it was made, and how well it did on its own calibration data
    calibration: dict = field(default_factory=dict)
    test_scores: dict = field(default_factory=dict)
    model: object = field(default=None, repr=False, compare=False)  # not in the JSON

    @property
    def model_version(self):
        return f"{self.user_id}/v{self.version}/{self.scorer}"

    def limits(self):
        """The artifact limits as arrays in channel order, for RT-SP."""
        lim = self.artifact_settings

        def per_channel(name):
            values = lim.get(name, {})
            return np.array([values.get(ch, np.nan) for ch in self.channels], dtype=float)

        return ArtifactLimits(ptp_uv=per_channel("ptp_uv"), flat_uv=per_channel("flat_uv"),
                              blink_uv=per_channel("blink_uv"),
                              offscale_uv=lim.get("offscale_uv", OFFSCALE_UV),
                              rail_uv=lim.get("rail_uv"))

    def unmix_matrix(self):
        """The blink-cleaning matrix M (x_clean = M @ x), or None for the skip policy."""
        matrix = self.artifact_settings.get("unmix_matrix")
        return None if matrix is None else np.array(matrix, dtype=float)

    def to_json(self):
        data = asdict(self)
        data.pop("model")
        return json.dumps(json_safe(data), indent=2)


def json_safe(value):
    """numpy numbers and NaN -> things json can write (NaN becomes null)."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


class ProfileStore:
    def __init__(self, root="profiles"):
        self.root = Path(root)

    def versions(self, user_id):
        folder = self.root / check_user_id(user_id)
        if not folder.exists():
            return []
        return sorted(int(p.name[1:]) for p in folder.iterdir()
                      if p.is_dir() and re.fullmatch(r"v\d+", p.name)
                      and (p / PROFILE_FILE).exists())

    def latest(self, user_id):
        """The newest profile of this user, or None if there is none yet."""
        versions = self.versions(user_id)
        return self.load(user_id, versions[-1]) if versions else None

    def load(self, user_id, version=None):
        if version is None:
            versions = self.versions(user_id)
            if not versions:
                raise FileNotFoundError(f"no profile for user {user_id}")
            version = versions[-1]
        folder = self.root / check_user_id(user_id) / f"v{version}"
        data = json.loads((folder / PROFILE_FILE).read_text(encoding="utf-8"))
        known = {f.name for f in fields(Profile)}
        unknown = sorted(set(data) - known)
        if unknown:   # saved by an older or newer version of this code
            log.warning("profile %s/v%s: ignoring unknown fields %s", user_id, version, unknown)
        profile = Profile(**{k: v for k, v in data.items() if k in known})
        if profile.model_file:
            import joblib
            # joblib files can run code when loaded: only load profiles you made.
            profile.model = joblib.load(folder / profile.model_file)
        return profile

    def save(self, profile):
        """Save as the next version (v1, v2 ...). Returns the profile with its version set."""
        user_folder = self.root / check_user_id(profile.user_id)
        user_folder.mkdir(parents=True, exist_ok=True)
        version = (self.versions(profile.user_id) or [0])[-1] + 1
        while True:   # mkdir without exist_ok, so two saves can't share a version
            folder = user_folder / f"v{version}"
            try:
                folder.mkdir()
                break
            except FileExistsError:
                version += 1
        profile.version = version
        profile.created = profile.created or datetime.now(timezone.utc).isoformat(timespec="seconds")
        if profile.model is not None:
            import joblib
            profile.model_file = MODEL_FILE
            joblib.dump(profile.model, folder / MODEL_FILE)
        else:
            profile.model_file = None
        (folder / PROFILE_FILE).write_text(profile.to_json(), encoding="utf-8")
        return profile

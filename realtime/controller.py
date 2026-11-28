"""
Feedback controller (I-4 in, I-5 out, I-6 in): decides when to buzz.

    controller = FeedbackController(k=3, cooldown_s=60, snooze_s=300)
    cmd = controller.update(score, t_stream)     # a BuzzCommand, or None
    controller.dismiss(t_stream, cmd_id)         # the user pressed "wrong buzz"

Rules (K, cooldown and snooze come from the user's profile):
    - Buzz only after K "drifting" updates in a row (K = 3 is 1.5 s), so one
      noisy window can't set it off.
    - "unknown" never buzzes, and it breaks the streak: we don't know what
      happened during a bad window, so we don't count it either way.
    - After a buzz, no new buzz for the cooldown (60 s).
    - A dismiss means the buzz was wrong: snooze for 5 minutes and log a
      false alarm.

All times are stream time (seconds of recording), so the rules behave the
same in a fast file replay as live.
"""

from .interfaces import BuzzCommand
from .profile import DEFAULT_COOLDOWN_S, DEFAULT_K, DEFAULT_SNOOZE_S

BUZZ_PATTERN = "pulse"
BUZZ_DURATION_MS = 300


class FeedbackController:
    def __init__(self, k=DEFAULT_K, cooldown_s=DEFAULT_COOLDOWN_S, snooze_s=DEFAULT_SNOOZE_S,
                 pattern=BUZZ_PATTERN, duration_ms=BUZZ_DURATION_MS):
        self.k = k
        self.cooldown_s = cooldown_s
        self.snooze_s = snooze_s
        self.pattern = pattern
        self.duration_ms = duration_ms
        self.streak = 0                 # drifting updates in a row
        self.quiet_until = float("-inf")  # no buzz before this stream time (cooldown or snooze)
        self.next_cmd_id = 1
        self.last_cmd_id = None
        self.buzzes = []                # (cmd_id, stream time, window_start)
        self.false_alarms = []          # (cmd_id, stream time of the dismiss)

    @classmethod
    def from_profile(cls, profile):
        return cls(k=profile.k, cooldown_s=profile.cooldown_s, snooze_s=profile.snooze_s)

    def update(self, score, t_stream):
        """Feed one I-4 score. Returns a BuzzCommand (I-5) when it is time to buzz."""
        if score.state == "drifting":
            self.streak += 1
        else:                     # focused, or unknown
            self.streak = 0
        if self.streak < self.k or t_stream < self.quiet_until:
            return None
        cmd = BuzzCommand(self.next_cmd_id, self.pattern, self.duration_ms)
        self.next_cmd_id += 1
        self.last_cmd_id = cmd.cmd_id
        self.streak = 0           # those K updates have been used up
        self.quiet_until = t_stream + self.cooldown_s
        self.buzzes.append((cmd.cmd_id, t_stream, score.window_start))
        return cmd

    def dismiss(self, t_stream, cmd_id=None):
        """I-6: the user says the last buzz was wrong. Snooze and log a false alarm."""
        cmd_id = self.last_cmd_id if cmd_id is None else cmd_id
        self.quiet_until = max(self.quiet_until, t_stream + self.snooze_s)
        self.streak = 0
        self.false_alarms.append((cmd_id, t_stream))
        return cmd_id

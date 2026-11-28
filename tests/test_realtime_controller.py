"""Tests for the feedback controller, the simulated wristband and the event bus."""

import threading

from realtime.bus import EventBus
from realtime.controller import FeedbackController
from realtime.interfaces import BuzzCommand, FocusScore
from realtime.wristband import SimulatedWristband


def feed(controller, states, t0=100.0, step=0.5):
    """Feed a list of states, one update every 0.5 s. Returns the stream times of buzzes."""
    buzzed = []
    for i, state in enumerate(states):
        t = t0 + i * step
        score = FocusScore(t - 2.0, 0.2 if state == "drifting" else 0.8, 0.5, state, "test")
        if controller.update(score, t) is not None:
            buzzed.append(t)
    return buzzed


D, F, U = "drifting", "focused", "unknown"


def test_buzz_only_after_k_drifting_in_a_row():
    c = FeedbackController(k=3)
    assert feed(c, [D, D, F, D, D, F]) == []                  # never 3 in a row
    c = FeedbackController(k=3)
    assert feed(c, [F, D, D, D]) == [101.5]                   # buzzes on the third
    assert c.buzzes[0][0] == 1                                # cmd_id 1


def test_unknown_never_buzzes_and_breaks_the_streak():
    c = FeedbackController(k=3)
    assert feed(c, [D, D, U, D, D, U, U, U, U]) == []
    assert feed(FeedbackController(k=3), [U] * 20) == []


def test_cooldown_after_a_buzz():
    c = FeedbackController(k=3, cooldown_s=60)
    buzzed = feed(c, [D] * 200)                               # 100 s of drifting
    assert buzzed[0] == 101.0
    assert buzzed[1] - buzzed[0] == 60.0                      # nothing in between
    assert len(buzzed) == 2


def test_dismiss_snoozes_and_logs_a_false_alarm():
    c = FeedbackController(k=3, cooldown_s=60, snooze_s=300)
    assert feed(c, [D, D, D]) == [101.0]
    assert c.dismiss(t_stream=102.0) == 1                     # last cmd_id
    assert c.false_alarms == [(1, 102.0)]
    # Still drifting long after the 60 s cooldown, but snoozed until 402 s.
    later = feed(c, [D] * 700, t0=103.0)
    assert later[0] >= 402.0


def test_simulated_wristband_acks_with_its_own_clock_and_dismisses():
    band = SimulatedWristband(link_delay_ms=5, motor_delay_ms=5, clock_offset_s=1000.0,
                              dismiss_cmd_ids={7}, dismiss_after_s=0.01)
    acks, dismisses, done = [], [], threading.Event()
    band.on_ack = acks.append

    def on_dismiss(d):
        dismisses.append(d)
        done.set()

    band.on_dismiss = on_dismiss
    band.send(BuzzCommand(7))           # returns at once
    assert acks == []
    done.wait(2.0)
    band.close()
    assert [a.cmd_id for a in acks] == [7]
    assert acks[0].device_time > 1000.0                       # the band's own clock
    assert dismisses[0].last_cmd_id == 7


def test_bus_drops_instead_of_blocking():
    bus = EventBus()
    slow = bus.subscribe(["score"], maxsize=2)
    everything = bus.subscribe()
    for i in range(5):
        bus.publish("score", i)                               # never blocks
    bus.publish("buzz", {"cmd_id": 1})
    assert slow.dropped == 3 and slow.queue.qsize() == 2
    assert everything.queue.qsize() == 6 and everything.dropped == 0
    assert bus.dropped == 3

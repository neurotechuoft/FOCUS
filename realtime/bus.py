"""
In-process event bus: stages publish what they made, listeners read it later.

    bus = EventBus()
    inbox = bus.subscribe(["score", "buzz"])       # None = every topic
    bus.publish("score", focus_score, t_stream=12.5)
    event = inbox.get(timeout=1)                    # on the listener's own thread

The real-time path must never wait for a listener (a slow disk, a plot, a
future live monitor). So publish() uses put_nowait, and if a listener's queue
is full it drops the event and counts it instead of blocking. Each listener
has its own queue, so one slow listener can't make another one lose events.
Check bus.dropped at the end of a session: it should be 0.

Topics used by the session (payload in brackets):
    chunk [Chunk]  bandpower [BandPowerWindow]  score [FocusScore]
    latency [dict] buzz ack dismiss false_alarm gap skip marker session [dict]
"""

import queue
from dataclasses import dataclass

from .interfaces import now

DEFAULT_QUEUE_SIZE = 100_000  # events per listener. A 40 min replay makes ~25,000.


@dataclass
class Event:
    topic: str
    payload: object
    t_wall: float              # when it was published (laptop clock)
    t_stream: float = None     # the stream time it is about, if any


class Subscription:
    """One listener's inbox. Read it with get() on the listener's own thread."""

    def __init__(self, topics, maxsize):
        self.topics = set(topics) if topics else None  # None = everything
        self.queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0

    def wants(self, topic):
        return self.topics is None or topic in self.topics

    def get(self, timeout=None):
        return self.queue.get(timeout=timeout)


class EventBus:
    def __init__(self, maxsize=DEFAULT_QUEUE_SIZE):
        self.maxsize = maxsize
        self._subscriptions = ()   # a tuple, replaced (never edited) when someone subscribes
        self.published = 0

    def subscribe(self, topics=None, maxsize=None):
        sub = Subscription(topics, maxsize or self.maxsize)
        # Build a new tuple instead of appending, so a publish running on
        # another thread at the same moment never sees a half-changed list.
        self._subscriptions = self._subscriptions + (sub,)
        return sub

    def publish(self, topic, payload=None, t_stream=None, t_wall=None):
        """Hand the event to every interested listener. Never blocks."""
        event = Event(topic, payload, now() if t_wall is None else t_wall, t_stream)
        self.published += 1
        for sub in self._subscriptions:
            if not sub.wants(topic):
                continue
            try:
                sub.queue.put_nowait(event)
            except queue.Full:
                sub.dropped += 1   # losing a log line beats delaying a buzz

    @property
    def dropped(self):
        return sum(sub.dropped for sub in self._subscriptions)

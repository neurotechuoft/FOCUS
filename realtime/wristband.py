"""
Wristband adapters: send I-5 BUZZ commands, get ACKs and I-6 DISMISSes back.

    band = SimulatedWristband(link_delay_ms=20, motor_delay_ms=30)
    band.on_ack = lambda ack: ...           # the session sets these two
    band.on_dismiss = lambda dismiss: ...
    band.send(BuzzCommand(cmd_id=1))         # returns at once, the ACK comes later

send() never waits for the wristband, so a slow link can't hold up the
real-time path. ACKs and dismisses arrive on another thread, through the
callbacks.

Adapters:
    SimulatedWristband  for replays and tests. Waits link + motor + link
                        delay, then ACKs with its own clock. Can press its
                        dismiss button for chosen commands.
    SerialWristband     a stub for real hardware. The link isn't chosen yet
                        (serial, BLE ...), so its wire format is a placeholder.
    KeyboardDismiss     type d + Enter on the laptop to stand in for the
                        wristband's dismiss button (for --realtime replays).
"""

import sys
import threading

from .interfaces import Ack, Dismiss, now


class Wristband:
    """What the session needs from any wristband."""

    def __init__(self):
        self.on_ack = None        # called with an Ack
        self.on_dismiss = None    # called with a Dismiss
        self.last_cmd_id = None

    def clock(self):
        """The wristband's own clock (seconds)."""
        return now()

    def send(self, cmd):
        raise NotImplementedError

    def press_button(self):
        """The user pressed dismiss: "that buzz was wrong"."""
        if self.on_dismiss and self.last_cmd_id is not None:
            self.on_dismiss(Dismiss(self.clock(), self.last_cmd_id))

    def close(self):
        pass


class SimulatedWristband(Wristband):
    def __init__(self, link_delay_ms=20.0, motor_delay_ms=30.0, clock_offset_s=0.0,
                 dismiss_cmd_ids=(), dismiss_after_s=1.0):
        super().__init__()
        self.link_delay_ms = link_delay_ms
        self.motor_delay_ms = motor_delay_ms
        self.clock_offset_s = clock_offset_s     # its clock isn't the laptop's
        self.dismiss_cmd_ids = set(dismiss_cmd_ids)
        self.dismiss_after_s = dismiss_after_s
        self.received = []                       # every command it got
        self._timers = []

    def clock(self):
        return now() + self.clock_offset_s

    def send(self, cmd):
        self.last_cmd_id = cmd.cmd_id
        # The command travels to the band, the motor starts, the ACK travels back.
        delay = (2 * self.link_delay_ms + self.motor_delay_ms) / 1000
        self._later(delay, self._buzz, cmd)

    def _buzz(self, cmd):
        self.received.append(cmd)
        if self.on_ack:
            self.on_ack(Ack(cmd.cmd_id, self.clock()))
        if cmd.cmd_id in self.dismiss_cmd_ids:
            self._later(self.dismiss_after_s, self.press_button)

    def _later(self, delay, func, *args):
        timer = threading.Timer(delay, func, args=args)
        timer.daemon = True
        timer.start()
        self._timers.append(timer)

    def close(self, timeout=5.0):
        """Wait for ACKs (and simulated dismisses) still on their way."""
        # An ACK can start a dismiss timer while we wait, so look again until none are left.
        while any(timer.is_alive() for timer in self._timers):
            for timer in list(self._timers):
                timer.join(timeout)


class SerialWristband(Wristband):
    """Stub for a wristband on a serial port. Needs pyserial (imported only here).

    Placeholder wire format (Hardware hasn't chosen the link yet), one text line each:
        laptop -> band:  BUZZ <cmd_id> <pattern> <duration_ms>
        band -> laptop:  ACK <cmd_id> <band_time>
                         DISMISS <band_time> <last_cmd_id>
    """

    def __init__(self, port, baudrate=115200):
        super().__init__()
        try:
            import serial  # pyserial, optional
        except ImportError:
            raise ImportError("SerialWristband needs pyserial: pip install pyserial") from None
        self._port = serial.Serial(port, baudrate, timeout=0.5)
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def send(self, cmd):
        self.last_cmd_id = cmd.cmd_id
        self._port.write(f"BUZZ {cmd.cmd_id} {cmd.pattern} {cmd.duration_ms}\n".encode())

    def _read_loop(self):
        while self._running:
            parts = self._port.readline().decode(errors="replace").split()
            try:
                if parts[:1] == ["ACK"] and self.on_ack:
                    self.on_ack(Ack(int(parts[1]), float(parts[2])))
                elif parts[:1] == ["DISMISS"] and self.on_dismiss:
                    self.on_dismiss(Dismiss(float(parts[1]), int(parts[2])))
            except (IndexError, ValueError):
                pass  # a garbled line: ignore it rather than crash the reader

    def close(self):
        self._running = False
        self._reader.join(1.0)
        self._port.close()


class KeyboardDismiss:
    """Type d and Enter in the terminal to press the wristband's dismiss button.

    Reads stdin on a background thread, so it only makes sense in a paced
    (--realtime) replay. If stdin isn't a terminal it does nothing.
    """

    def __init__(self, wristband):
        self.wristband = wristband
        if sys.stdin is not None and sys.stdin.isatty():
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        for line in sys.stdin:
            if line.strip().lower() == "d":
                self.wristband.press_button()

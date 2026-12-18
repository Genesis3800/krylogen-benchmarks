"""Clock helpers for the driver.

On macOS, time.monotonic() does not advance while the machine sleeps, but time.time() does.
Comparing the two detects a sleep, which would silently stretch an idle gap. v0.5 [S15] also
reports the opposite: the wall clock stepping back (an NTP correction), which shortens a gap
measured in wall time. Both are logged as deviations and flag the affected episodes.

Standard library (and `constants`) only: this module runs in the key-holding process
(ARCHITECTURE principle 5).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import math
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from s2zbench import constants


def utc_iso(ts: float | None = None) -> str:
    """ISO-8601 UTC with milliseconds, e.g. 2026-12-10T09:30:01.123Z."""
    t = time.time() if ts is None else ts
    return _dt.datetime.fromtimestamp(t, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_utc_iso(s: str) -> float:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return _dt.datetime.fromisoformat(s).timestamp()


@dataclass(frozen=True)
class Jump:
    """How the wall clock moved against the monotonic clock since the last reading [S15].

    `slept_s`: wall time ran ahead (the host slept, or the wall clock stepped forward).
    `stepped_back_s`: wall time fell back (a backward step), as a positive number of seconds.
    Readings add up with `+`, and a Jump is true when either part is above 0, so the driver can
    carry everything detected during an episode's last job into the next gap event.
    """

    slept_s: float = 0.0
    stepped_back_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("slept_s", "stepped_back_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0")
            object.__setattr__(self, name, float(value))

    def __add__(self, other: object) -> Jump:
        if not isinstance(other, Jump):
            return NotImplemented
        return Jump(self.slept_s + other.slept_s, self.stepped_back_s + other.stepped_back_s)

    def __radd__(self, other: object) -> Jump:
        if other == 0:  # sum() starts from 0
            return self
        return NotImplemented

    def __bool__(self) -> bool:
        return self.slept_s > 0 or self.stepped_back_s > 0


@dataclass
class SleepDetector:
    """Flags when wall-clock time moved against monotonic time by more than `threshold_s`.

    Pass `clock` (RealClock or FakeClock) so dry runs detect simulated host sleeps and wall steps;
    without it the real clocks are used. The default threshold is PROTOCOL 6's CLOCK_SLACK_S.
    """

    threshold_s: float = constants.CLOCK_SLACK_S
    clock: object | None = None
    _wall: float = field(default=0.0, init=False, repr=False)
    _mono: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._wall, self._mono = self._now()

    def _now(self) -> tuple[float, float]:
        if self.clock is None:
            return time.time(), time.monotonic()
        return self.clock.time(), self.clock.monotonic()  # type: ignore[attr-defined]

    def check_jump(self) -> Jump:
        """The change of (wall − monotonic) since the last reading, then a new reading [S15].

        A rise above threshold_s is `slept_s` (host sleep, or a forward step); a fall below
        −threshold_s is `stepped_back_s`. Smaller changes (scheduling noise) are no jump.
        """
        wall, mono = self._now()
        drift = (wall - self._wall) - (mono - self._mono)
        self._wall, self._mono = wall, mono
        if drift > self.threshold_s:
            return Jump(slept_s=drift)
        if drift < -self.threshold_s:
            return Jump(stepped_back_s=-drift)
        return Jump()

    def check(self) -> float:
        """Seconds of detected sleep since the last reading (0.0 if none), then a new reading.

        The v0.4 call: like check_jump, it consumes the reading, so a backward step it does not
        report is not reported later either; v0.5 callers use check_jump.
        """
        return self.check_jump().slept_s


def sleep_until(
    target_wall: float,
    detector: SleepDetector | None = None,
    step_s: float = 1.0,
    clock: object | None = None,
) -> float:
    """Sleep until the clock's wall time >= target_wall. Returns seconds of host sleep detected.

    `clock` defaults to the real clocks; pass the driver's clock so FakeClock runs instantly.
    """
    now = time.time if clock is None else clock.time  # type: ignore[attr-defined]
    nap = time.sleep if clock is None else clock.sleep  # type: ignore[attr-defined]
    slept_total = 0.0
    while True:
        remaining = target_wall - now()
        if remaining <= 0:
            return slept_total
        nap(min(step_s, remaining))
        if detector is not None:
            slept_total += detector.check()


def sleep_until_jump(
    target_wall: float,
    detector: SleepDetector | None = None,
    step_s: float = 1.0,
    clock: object | None = None,
) -> Jump:
    """Like sleep_until, but returns every jump detected while waiting: host sleep and backward
    wall steps [S15]. A backward step makes the wait longer in monotonic time, because the target
    is a wall time."""
    now = time.time if clock is None else clock.time  # type: ignore[attr-defined]
    nap = time.sleep if clock is None else clock.sleep  # type: ignore[attr-defined]
    total = Jump()
    while True:
        remaining = target_wall - now()
        if remaining <= 0:
            return total
        nap(min(step_s, remaining))
        if detector is not None:
            total = total + detector.check_jump()


class RealClock:
    """The clock the driver uses in real runs."""

    def time(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class FakeClock:
    """A simulated clock for dry runs and tests: sleeping advances time instantly.

    Listeners (for example the fake RunPod simulator) are called after every advance, so
    simulated workers can start, finish jobs and scale down as simulated time passes.
    """

    def __init__(self, start: float = 1_765_360_800.0) -> None:  # 2025-12-10T10:00:00Z
        self._t = start
        self._mono = 1000.0
        self._listeners: list = []

    def time(self) -> float:
        return self._t

    def monotonic(self) -> float:
        return self._mono

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.advance(seconds)

    def advance(self, seconds: float) -> None:
        self._t += seconds
        self._mono += seconds
        for fn in list(self._listeners):
            fn(self._t)

    def host_sleep(self, seconds: float) -> None:
        """Simulate the laptop sleeping: wall time jumps, monotonic time does not (as on macOS)."""
        if seconds > 0:
            self._t += seconds
            for fn in list(self._listeners):
                fn(self._t)

    def step_wall(self, seconds: float) -> None:
        """Move wall time only, by `seconds` (negative: a backward step, as an NTP correction can
        make), then notify listeners [S15]. Monotonic time does not move."""
        if seconds:
            self._t += seconds
            for fn in list(self._listeners):
                fn(self._t)

    def on_advance(self, fn) -> None:
        self._listeners.append(fn)


CAFFEINATE = "/usr/bin/caffeinate"


class KeepAwake:
    """Runs `/usr/bin/caffeinate -i -w <pid>` so idle sleep cannot pause a run [T7].

    `-w <pid>` makes caffeinate exit with this process, even after a crash, and
    `start_new_session=True` keeps a Ctrl-C at the terminal from killing it before the run's own
    teardown has finished. The absolute path never depends on PATH. It does nothing when that file
    is missing, and a failure to start it never stops a run (the sleep detector still flags a host
    sleep). It cannot stop the sleep that closing the lid causes. Use it as a context manager
    around a run, `teardown --run` and `bills`.
    """

    def __init__(self, *, executable: str = CAFFEINATE, popen: Callable[..., Any] = subprocess.Popen) -> None:
        self._executable = executable
        self._popen = popen
        self._proc: Any = None

    @property
    def running(self) -> bool:
        return self._proc is not None

    def start(self) -> KeepAwake:
        if self._proc is None and os.path.exists(self._executable):
            with contextlib.suppress(OSError):
                self._proc = self._popen([self._executable, "-i", "-w", str(os.getpid())], start_new_session=True)
        return self

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def __enter__(self) -> KeepAwake:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

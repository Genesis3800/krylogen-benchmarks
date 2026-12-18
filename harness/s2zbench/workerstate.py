"""Worker-row semantics: the one place that says what a row of a worker poll means.

PROTOCOL 3.2 and ARCHITECTURE "workerstate.py" [S1-S3, AD3, AD7, AD9, AD35, AD36, AD41]. Every
module that classifies a worker row (guards, driver, labeller, costmodel, analysis) uses these
functions and nothing else, so the spend bound, the stop rules, the labels and the report cannot
drift apart. Standard library and `constants` only: the keyed process imports this module.

The words, with one meaning everywhere:

- **container clock** [S1]: a row with a parseable `startedAt` and a finite `uptimeSeconds` >= 0
  has container time = startedAt + uptimeSeconds; a row with only one of the two has none.
- **up** [S1]: container time >= t_poll - UPTIME_LAG_S, where t_poll is the client receipt time of
  the poll. The lag covers the platform's refresh lag and the bounded clock offset.
- **possibly billing** [S2, AD35] (spend rules): listed RUNNING or UNHEALTHY, or in a status
  outside the known set (none included), or up; a row listed INITIALIZING counts only when it is
  up and the run's `bill_initializing` is true. A THROTTLED row counts whenever it is up, although
  it is never awake, so the spend bound stays conservative.
- **advancing** [AD7]: the row's container time is greater than at the latest usable poll at least
  ADVANCE_WINDOW_S earlier that listed its id (ClockHistory).
- **awake** [AD35] (stop rules): listed RUNNING or UNHEALTHY, or in a status outside the known set
  (none included), or listed IDLE with an advancing clock. INITIALIZING and THROTTLED rows are never
  awake: a THROTTLED row waits for a GPU, so a clock on it is the frozen value of a stopped
  container.
- **confirmed awake** [AD35]: the same worker id awake at two usable polls at least
  ADVANCE_WINDOW_S apart, with no usable poll between them listing it not awake or not listing it
  (confirmed_awake, AwakeFlags). A frozen clock on a row still listed IDLE reads as advancing only
  at polls less than ADVANCE_WINDOW_S after the first poll that shows its frozen value (up to
  ADVANCE_WINDOW_S plus one poll interval after its last refresh), so those polls alone never form
  a pair: the two-poll confirmation absorbs them.
- **usable poll** [S3]: a successful poll (a workers list was read) that is not status-unreliable
  (it does not list more RUNNING rows than workers_max).

A row is any mapping; a value that is not a mapping is a row with no fields (no id, no status, no
clock).

Poll times are client wall times (t_recv), and PROTOCOL 6 expects backward wall steps (`clock_step`
deviations). Callers pass polls in time order; a poll earlier than the last one recorded is taken as
such a step, and never crashes a run. The stop rules' helpers then restart (ClockHistory, AwakeFlags;
confirmed_awake treats the step as a break), because "40 s apart" cannot be measured across it and a
restart can only delay a stop. The stretch helpers keep a stretch going across it, so a step cannot
split a pull into shorter stretches that keep their credit; it shortens a span by the step at most.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from s2zbench import constants

__all__ = [
    "real_number",
    "UP",
    "NOT_UP",
    "NO_CLOCK",
    "DECISION_KEPT_ALIVE",
    "DECISION_SCALED_DOWN",
    "status_of",
    "parse_started_at",
    "container_time",
    "clock_state",
    "possibly_billing",
    "advancing",
    "awake",
    "ClockHistory",
    "confirmed_awake",
    "AwakeFlags",
    "window_decision",
    "status_unreliable",
    "row_of",
    "PollView",
    "view",
    "InitializingStretch",
    "initializing_stretches",
    "sustained_initializing",
]

# clock_state results [S1].
UP, NOT_UP, NO_CLOCK = "up", "not_up", "no_clock"

# window_decision's first value besides None [AD3]. The labeller's labels are upper-case words
# (KEPT_ALIVE, RESUMED); these are a single poll's decisions, so they carry their own prefix.
DECISION_KEPT_ALIVE = "kept_alive"
DECISION_SCALED_DOWN = "scaled_down"

# AwakeFlags keeps at least this much history per worker id [AD35]. Only the current unbroken run
# of awake entries matters for confirmed_awake; the extra history makes flags() useful to readers
# and bounds how long a worker that is no longer listed is remembered.
_AWAKE_KEEP_S = 120.0

_EPOCH = datetime(1970, 1, 1)

# RFC 3339 date-time in the extended ISO 8601 form: date, "T", "t" or a space, hh:mm with
# optional :ss and an optional fraction ("." or ","), then "Z", "z", +hh:mm, +hhmm, +hh or nothing
# (UTC). ASCII digits only. A date alone is not a time and does not match.
_RFC3339 = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})[Tt ]"
    r"(?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:[.,](?P<fraction>\d+))?)?"
    r"(?:(?P<utc>[Zz])|(?P<sign>[+-])(?P<off_h>\d{2})(?::?(?P<off_m>\d{2}))?)?",
    re.ASCII,
)


# ---------------------------------------------------------------------------------------------
# Argument checks


def real_number(value: Any) -> float | None:
    """A finite float from an int or float (never a bool), else None: a JSON value that is not a
    plain number must never be read as a time or a duration. An int too large for a float (a JSON
    integer of 310+ digits) is no number either, never an OverflowError. costmodel, reconcile and
    analysis read event values with this same rule [AD148]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


_real = real_number


def _finite(name: str, value: Any) -> float:
    """A caller's time or duration: a finite number, else an error, because a NaN would make
    every comparison below silently false."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = _real(value)
    if number is None:
        raise ValueError(f"{name} must be finite")
    return number


def _non_negative(name: str, value: Any) -> float:
    number = _finite(name, value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _workers_max(value: Any) -> int:
    """workers_max as an int >= 1 (an integral float such as a JSON 1.0 is accepted): a poll is
    status-unreliable when it lists more RUNNING rows than this, so 0 would make any RUNNING row
    unreliable."""
    number = _finite("workers_max", value)
    if not number.is_integer() or number < 1:
        raise ValueError("workers_max must be a whole number >= 1")
    return int(number)


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _rows_of(rows: Any) -> Sequence[Any] | None:
    """The rows of one poll: a list (or tuple) of rows, or a /workers mapping's `workers` list;
    None stands for a failed poll. Anything else is a caller bug, never a poll with no rows."""
    if rows is None:
        return None
    if isinstance(rows, Mapping):
        inner = rows.get("workers")
        if isinstance(inner, (list, tuple)):
            return inner
        raise ValueError("a /workers mapping must hold a 'workers' list")
    if isinstance(rows, (list, tuple)):
        return rows
    raise ValueError("expected a list of worker rows, a /workers mapping, or None for a failed poll")


def _field(row: Any, key: str) -> Any:
    return row.get(key) if isinstance(row, Mapping) else None


def _row_id(row: Any) -> str | None:
    """The row's id when it is a string; rows without one are counted but never listed by id."""
    value = _field(row, "id")
    return value if isinstance(value, str) else None


def _listed_ids(rows: Iterable[Any]) -> list[str]:
    """The string ids of a poll's rows, first occurrence first, each once."""
    seen: dict[str, None] = {}
    for row in rows:
        rid = _row_id(row)
        if rid is not None:
            seen.setdefault(rid, None)
    return list(seen)


# ---------------------------------------------------------------------------------------------
# Status and container clock [S1, S2]


def status_of(row: Any) -> str | None:
    """The row's status, stripped and upper-cased, so " running " and "RUNNING" are one status;
    None when missing or not a string (a status outside the known set, like any unknown word)."""
    value = _field(row, "status")
    return value.strip().upper() if isinstance(value, str) else None


def parse_started_at(value: Any) -> float | None:
    """Epoch seconds from an RFC 3339 / ISO 8601 date-time string, else None.

    Accepted: YYYY-MM-DD, then "T", "t" or one space, then hh:mm[:ss[.fraction]] (the fraction may
    have any number of digits and may use a comma), then "Z", "z", an offset (+hh:mm, +hhmm or
    +hh), or nothing, which is read as UTC (RunPod's times are UTC; reading a bare time as the
    laptop's local time would shift every container clock). Surrounding whitespace is ignored.
    None for null, numbers, booleans, a date without a time and every string that does not parse
    or names an impossible moment (month 13, 24:00, a leap second): such a row has no container
    clock, and the pilot's calibration lists show whether the platform sends that.
    """
    if not isinstance(value, str):
        return None
    match = _RFC3339.fullmatch(value.strip())
    if match is None:
        return None
    parts = match.groupdict()
    try:
        moment = datetime(
            int(parts["year"]),
            int(parts["month"]),
            int(parts["day"]),
            int(parts["hour"]),
            int(parts["minute"]),
            int(parts["second"] or 0),
        )
    except ValueError:
        return None
    seconds = (moment - _EPOCH).total_seconds()
    if parts["fraction"]:
        seconds += float("0." + parts["fraction"])
    if parts["sign"]:
        off_h, off_m = int(parts["off_h"]), int(parts["off_m"] or 0)
        if off_h > 23 or off_m > 59:
            return None
        offset = off_h * 3600 + off_m * 60
        seconds -= offset if parts["sign"] == "+" else -offset
    return seconds


def container_time(row: Any) -> float | None:
    """startedAt + uptimeSeconds [S1], or None when the row has no container clock.

    Both fields must be present: a row with only one of them has no clock (parked rows report no
    uptime, so they are never up). uptimeSeconds must be a finite int or float >= 0 and not a bool,
    so a malformed value never invents a running container."""
    started = parse_started_at(_field(row, "startedAt"))
    if started is None:
        return None
    uptime = _real(_field(row, "uptimeSeconds"))
    if uptime is None or uptime < 0:
        return None
    return started + uptime


def clock_ahead(row: Any, t_poll: float) -> bool:
    """Whether the row's container time lies more than CLOCK_SLACK_S after the poll [AD160]: a
    container that a FlashBoot resume woke. The resume resets startedAt, while uptimeSeconds keeps
    counting from the container's first start, so their sum lies in the future by the container's
    age at the resume (E1, 2026-12-10: 103 s, 2 s after a resume). Such a reading still shows a
    container with a clock (up, for the spend bound), and its differences still show whether it
    advances, but it does not say when the clock was last refreshed: no rule may read a time, an
    age or a late stop from it."""
    t = _finite("t_poll", t_poll)
    ct = container_time(row)
    return ct is not None and ct > t + constants.CLOCK_SLACK_S


def clock_state(row: Any, t_poll: float, *, lag_s: float = constants.UPTIME_LAG_S) -> str:
    """UP when container_time(row) >= t_poll - lag_s, NOT_UP when the clock is known and older,
    NO_CLOCK otherwise [S1]. t_poll is the client receipt time of the poll; the lag absorbs the
    platform's refresh lag (about 35 s seen) and the clock offset, so a running container is never
    read as stopped between two refreshes."""
    t = _finite("t_poll", t_poll)
    lag = _non_negative("lag_s", lag_s)
    ct = container_time(row)
    if ct is None:
        return NO_CLOCK
    return UP if ct >= t - lag else NOT_UP


def possibly_billing(
    row: Any, t_poll: float, *, bill_initializing: bool, lag_s: float = constants.UPTIME_LAG_S
) -> bool:
    """Whether the spend bound must count this row as a billing worker [S2, AD35].

    RUNNING and UNHEALTHY bill whatever the clock says; a status outside the known set (or none)
    is never assumed free. Any other row bills when it is up, except that a row listed
    INITIALIZING counts only when `bill_initializing` is true (a pilot-calibrated setting: pulls
    and pre-staging may be unbilled). A THROTTLED row counts whenever it is up, although the stop
    rules never call it awake, because the spend bound must stay an upper bound."""
    _flag("bill_initializing", bill_initializing)
    status = status_of(row)
    up = clock_state(row, t_poll, lag_s=lag_s) == UP
    if status == "INITIALIZING":
        return bill_initializing and up
    if status in constants.BILLED_STATUSES or status not in constants.KNOWN_WORKER_STATUSES:
        return True
    return up


# ---------------------------------------------------------------------------------------------
# Advancing clocks and awake rows [AD7, AD35]


def advancing(row: Any, earlier_container_time: float | None) -> bool:
    """The row's container time is known and greater than `earlier_container_time` [AD7], its
    value at the latest usable poll at least ADVANCE_WINDOW_S earlier (ClockHistory.earlier).
    Unlike "up", this does not trust a value that merely looks recent: a clock that stopped
    refreshing stops advancing once the comparison poll is newer than its last refresh."""
    current = container_time(row)
    earlier = _real(earlier_container_time)
    return current is not None and earlier is not None and current > earlier


def awake(row: Any, *, earlier_container_time: float | None) -> bool:
    """Whether a stop rule may treat the row as a worker that runs [S2, AD7, AD35].

    RUNNING, UNHEALTHY, a status outside the known set (none included), or IDLE with an advancing
    clock. INITIALIZING rows (pulls, pre-staging) and THROTTLED rows (waiting for a GPU; a clock on
    them is a stopped container's frozen value) are never awake, even when up or advancing, so
    neither can fire the scale-down rule or start the pickup-stall clock."""
    status = status_of(row)
    if status in constants.BILLED_STATUSES or status not in constants.KNOWN_WORKER_STATUSES:
        return True
    return status == "IDLE" and advancing(row, earlier_container_time)


class ClockHistory:
    """Per row id, the container times seen at recent usable polls [AD7].

    `earlier(id, t)` gives the comparison value for `advancing`. SpendGuard owns the run's history;
    the caller records each usable poll after building its view, so a poll never compares with
    itself. Only polls that list an id are entries for it. Per id the history keeps at least the
    last MAX_POLL_GAP_S of entries plus the latest older one, which keeps `earlier` exact for every
    poll at or after the latest recorded one while memory stays small. A poll recorded earlier than
    the latest one (a backward wall step) restarts the history: no value from before the step is
    ever compared with one after it, so for ADVANCE_WINDOW_S nothing is advancing.
    """

    def __init__(self) -> None:
        self._entries: dict[str, list[tuple[float, float | None]]] = {}
        self._last_t: float | None = None

    def record(self, t_poll: float, rows: Any) -> None:
        """Store each listed row's container time (None without a clock) at t_poll.

        Pass every usable poll, in time order (a backward wall step restarts the history); a
        failed poll (None) is refused because it is never an entry. Rows without a string id are
        skipped; of two rows with one id, the first counts (the rule row_of uses)."""
        t = _finite("t_poll", t_poll)
        listed = _rows_of(rows)
        if listed is None:
            raise ValueError("a failed poll is never recorded in a ClockHistory: pass usable polls only")
        if self._last_t is not None and t < self._last_t:
            self._entries.clear()
        self._last_t = t
        seen: set[str] = set()
        for row in listed:
            rid = _row_id(row)
            if rid is None or rid in seen:
                continue
            seen.add(rid)
            entries = self._entries.setdefault(rid, [])
            entries.append((t, container_time(row)))
            self._prune(entries, t)

    def earlier(self, row_id: str | None, t_poll: float) -> float | None:
        """The container time stored for `row_id` at the latest recorded poll with
        t <= t_poll - ADVANCE_WINDOW_S; None when there is none, or when that poll showed the
        row without a clock (then nothing can be advancing against it)."""
        t = _finite("t_poll", t_poll)
        entries = self._entries.get(row_id) if isinstance(row_id, str) else None
        if not entries:
            return None
        index = bisect_right(entries, t - constants.ADVANCE_WINDOW_S, key=_entry_time)
        return entries[index - 1][1] if index else None

    @staticmethod
    def _prune(entries: list[tuple[float, float | None]], now: float) -> None:
        """Drop entries older than the latest one at or before now - MAX_POLL_GAP_S: a later
        query never needs them, since that entry is at least as recent and still old enough."""
        index = bisect_right(entries, now - constants.MAX_POLL_GAP_S, key=_entry_time)
        if index > 1:
            del entries[: index - 1]


def _entry_time(entry: tuple[float, Any]) -> float:
    return entry[0]


# ---------------------------------------------------------------------------------------------
# Confirmed awake [AD35]


def _flag_entries(flags: Iterable[Any]) -> list[tuple[float, bool]]:
    """flags as checked (t, awake) pairs: a malformed entry would confirm the wrong poll."""
    entries: list[tuple[float, bool]] = []
    for entry in flags:
        t, flag = entry
        entries.append((_finite("flag time", t), _flag("awake flag", flag)))
    return entries


def confirmed_awake(
    flags: Iterable[tuple[float, bool]],
    *,
    after: float | None = None,
    window_s: float = constants.ADVANCE_WINDOW_S,
) -> tuple[bool, float | None]:
    """The pair test for one worker id [AD35]: (True, p0) when it is confirmed awake at the last
    entry P, else (False, None).

    `flags` holds the id's (t, awake) at usable polls in time order, P last; a usable poll that
    does not list the id is an entry with awake False. P must be awake, and p0 is the time of the
    earliest entry of P's unbroken run of awake entries with t > `after` (any t when `after` is
    None); it must lie at least `window_s` before P. One awake poll proves nothing: a frozen clock
    on a row still listed IDLE reads as advancing only at polls less than ADVANCE_WINDOW_S after the
    first poll that shows the frozen value, and the end of pre-staging is listed IDLE with an
    advancing clock for only a few seconds. Failed and status-unreliable polls are
    never entries, so they neither confirm nor break a pair. The pickup stall passes the submit as
    `after`, so a pair that started before the job cannot start its clock. An entry earlier than
    the one before it (a backward wall step) breaks the run like a not-awake entry: the 40 s
    cannot be measured across the step."""
    entries = _flag_entries(flags)
    limit = None if after is None else _finite("after", after)
    window = _non_negative("window_s", window_s)
    if not entries or not entries[-1][1]:
        return False, None
    start = len(entries) - 1
    while start > 0 and entries[start - 1][1] and entries[start - 1][0] <= entries[start][0]:
        start -= 1
    run = entries[start:]
    if limit is not None:
        run = [entry for entry in run if entry[0] > limit]
    if not run:
        return False, None
    p0 = run[0][0]
    if entries[-1][0] - p0 >= window:
        return True, p0
    return False, None


class AwakeFlags:
    """Per worker id, the awake flags of recent usable polls, for `confirmed_awake` [AD35].

    SpendGuard keeps one for the scale-down rule and the driver keeps its own for the pickup
    stall. Per id it keeps at least the entries of the last 120 s and every entry back to the first
    of the id's current unbroken run of awake entries, so `confirmed_awake` stays exact; an id that
    the latest poll did not list, whose kept entries are all False and span 120 s, is dropped. A
    view earlier than the latest recorded one (a backward wall step) restarts every id, so no pair
    spans the step.
    """

    def __init__(self) -> None:
        self._flags: dict[str, list[tuple[float, bool]]] = {}
        self._last_t: float | None = None

    def record(self, view: PollView) -> None:
        """Add one poll: each listed row with a string id gets (view.t, id in view.awake_ids),
        and every id already kept that the poll does not list gets (view.t, False), because a
        worker that drops out of the list breaks its pair.

        Pass usable views in time order (a backward wall step restarts every id). A view that is
        not usable is ignored: failed and status-unreliable polls are never entries, so they
        neither confirm nor break a pair."""
        if not isinstance(view, PollView):
            raise TypeError("AwakeFlags.record takes a PollView")
        if not view.usable:
            return
        t = view.t
        if self._last_t is not None and t < self._last_t:
            self._flags.clear()
        self._last_t = t
        awake_now = set(view.awake_ids)
        listed = _listed_ids(view.rows)
        for wid in listed:
            self._flags.setdefault(wid, []).append((t, wid in awake_now))
        listed_set = set(listed)
        for wid in list(self._flags):
            entries = self._flags[wid]
            if wid not in listed_set:
                entries.append((t, False))
            self._prune(entries, t)
            if wid not in listed_set and self._stale(entries):
                del self._flags[wid]

    def flags(self, worker_id: str) -> tuple[tuple[float, bool], ...]:
        """The kept (t, awake) entries of one worker id, oldest first; () for an unknown id."""
        return tuple(self._flags.get(worker_id, ())) if isinstance(worker_id, str) else ()

    def confirmed_ids(self, *, after: float | None = None) -> dict[str, float]:
        """The ids confirmed awake at the latest recorded poll, each with its p0 [AD35]. Every kept
        id has an entry at every recorded poll, so its last entry is that poll."""
        confirmed: dict[str, float] = {}
        for wid, entries in self._flags.items():
            ok, p0 = confirmed_awake(entries, after=after)
            if ok and p0 is not None:
                confirmed[wid] = p0
        return confirmed

    @staticmethod
    def _prune(entries: list[tuple[float, bool]], now: float) -> None:
        """Keep the current awake run whole, plus the last 120 s and the latest older entry (so
        `_stale` can tell when the falses span 120 s)."""
        run_start = len(entries)
        while run_start and entries[run_start - 1][1]:
            run_start -= 1
        index = bisect_right(entries, now - _AWAKE_KEEP_S, key=_entry_time)
        keep_from = min(max(index - 1, 0), run_start)
        if keep_from:
            del entries[:keep_from]

    @staticmethod
    def _stale(entries: list[tuple[float, bool]]) -> bool:
        return not any(flag for _, flag in entries) and entries[-1][0] - entries[0][0] >= _AWAKE_KEEP_S


# ---------------------------------------------------------------------------------------------
# Window decisions (labeller rules 2 and 3) [AD3, AD36]


def window_decision(
    row: Any,
    t_recv: float,
    *,
    due_stop: float,
    prev_end_plus_idle: float,
    had_clock_since_prev_pickup: bool,
    lag_s: float,
    after_submit: bool,
) -> tuple[str | None, float | None]:
    """What one window poll decides for the serving worker's row [AD3, AD36]: a pair
    (decision, late_stop_s), where decision is DECISION_KEPT_ALIVE, DECISION_SCALED_DOWN or None
    and late_stop_s a number or None.

    `row` is None when the worker is not listed. The first step that applies decides:

    1. The row has a container clock ct. Listed THROTTLED, or frozen (t_recv - ct > lag_s):
       scaled down, with late_stop_s = ct - prev_end_plus_idle when ct is later than that (the
       stop came late; descriptive only). A stopped worker stays listed THROTTLED with its frozen
       clock for 40-50 s, and that clock reads as fresh for lag_s, so without the THROTTLED clause
       a stop 10-40 s late could read as kept alive. Otherwise (a fresh clock, not THROTTLED):
       ct > due_stop is kept alive, ct <= due_stop decides nothing. A clock ahead of the poll
       (clock_ahead: a resumed container) gives no time: THROTTLED is scaled down without a
       late_stop_s, any other status decides by step 3 [AD160].
    2. No container clock, and the same worker had one at an earlier usable poll since the
       previous job's pickup: scaled down (a running container keeps its clock).
    3. By status: RUNNING is kept alive; THROTTLED, INITIALIZING, UNHEALTHY or not listed is
       scaled down; IDLE or a status outside the known set (none included) decides nothing
       (RunPod's documents give IDLE both meanings).

    With `after_submit` (the poll arrived after the client submit, when a resumed worker wakes
    for the job) a kept-alive result becomes None; scaled down stands. The spend and stop rules
    never use this.
    """
    t = _finite("t_recv", t_recv)
    due = _finite("due_stop", due_stop)
    prev_end = _finite("prev_end_plus_idle", prev_end_plus_idle)
    lag = _non_negative("lag_s", lag_s)
    had_clock = _flag("had_clock_since_prev_pickup", had_clock_since_prev_pickup)
    late_submit = _flag("after_submit", after_submit)
    decision, late_stop_s = _window_step(row, t, due, prev_end, had_clock, lag)
    if late_submit and decision == DECISION_KEPT_ALIVE:
        return None, None
    return decision, late_stop_s


def _window_step(
    row: Any, t: float, due: float, prev_end: float, had_clock: bool, lag: float
) -> tuple[str | None, float | None]:
    status = status_of(row)
    ct = container_time(row)
    if ct is not None and not clock_ahead(row, t):
        if status == "THROTTLED" or t - ct > lag:
            return DECISION_SCALED_DOWN, (ct - prev_end if ct > prev_end else None)
        return (DECISION_KEPT_ALIVE if ct > due else None), None
    if ct is None and had_clock:
        return DECISION_SCALED_DOWN, None
    if row is None or status in ("THROTTLED", "INITIALIZING", "UNHEALTHY"):
        return DECISION_SCALED_DOWN, None
    if status == "RUNNING":
        return DECISION_KEPT_ALIVE, None
    return None, None


# ---------------------------------------------------------------------------------------------
# Polls [S3]


def status_unreliable(rows: Any, workers_max: int) -> bool:
    """More rows listed RUNNING than workers_max [S3]: RunPod documents that worker status falls
    back to the pod lifecycle alone when its job-queue view is unavailable, so such a poll says
    nothing reliable about which worker runs. A failed poll (None) is not status-unreliable."""
    limit = _workers_max(workers_max)
    listed = _rows_of(rows)
    if listed is None:
        return False
    return sum(1 for row in listed if status_of(row) == "RUNNING") > limit


def row_of(rows: Any, worker_id: str | None) -> Mapping[str, Any] | None:
    """The first row whose id equals `worker_id`; None for a None (or non-string) id, a failed
    poll, or a worker that is not listed."""
    listed = _rows_of(rows)
    if listed is None or not isinstance(worker_id, str):
        return None
    for row in listed:
        if _row_id(row) == worker_id:
            return row
    return None


def _id_tuple(name: str, value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        raise TypeError(f"{name} must be a collection of ids, not a string")
    ids = tuple(value)
    if not all(isinstance(item, str) for item in ids):
        raise TypeError(f"{name} must hold string ids")
    return ids


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


@dataclass(frozen=True)
class PollView:
    """One worker poll, classified once [S1-S3, AD7, AD9].

    `ok`: a workers list was read; `reliable`: ok and not status-unreliable; `usable` = both.
    `rows` are the poll's rows (a value that is not a mapping becomes an empty dict, a row with no
    fields). `n_running` counts rows listed RUNNING and `n_billing` possibly-billing rows, not capped
    at workers_max. The id tuples list string ids in row order, each once; rows without a string id
    are counted but not listed. `initializing_started_ids` [AD9] are this poll's rows listed
    INITIALIZING with a parseable startedAt, whatever uptimeSeconds says: candidates only, since a
    pull is told from a flapping parked row only through a stretch of at least
    INITIALIZING_STRETCH_S (sustained_initializing) [AD41]. A failed poll has no rows and every count
    0. Counts and ids are computed for a status-unreliable poll too; the rules read them only from
    usable views.
    """

    t: float
    ok: bool
    reliable: bool
    rows: tuple[Mapping[str, Any], ...] = ()
    n_running: int = 0
    n_billing: int = 0
    billing_ids: tuple[str, ...] = ()
    awake_ids: tuple[str, ...] = ()
    initializing_ids: tuple[str, ...] = ()
    initializing_started_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "t", _finite("t", self.t))
        _flag("ok", self.ok)
        _flag("reliable", self.reliable)
        if self.reliable and not self.ok:
            raise ValueError("a failed poll cannot be reliable")
        if isinstance(self.rows, (str, bytes, Mapping)):
            raise TypeError("rows must be a sequence of rows")
        set_(self, "rows", tuple(row if isinstance(row, Mapping) else {} for row in self.rows))
        set_(self, "n_running", _count("n_running", self.n_running))
        set_(self, "n_billing", _count("n_billing", self.n_billing))
        for name in ("billing_ids", "awake_ids", "initializing_ids", "initializing_started_ids"):
            set_(self, name, _id_tuple(name, getattr(self, name)))
        if not self.ok and (
            self.rows or self.n_running or self.n_billing or self.billing_ids or self.awake_ids
            or self.initializing_ids or self.initializing_started_ids
        ):
            raise ValueError("a failed poll has no rows and every count 0")

    @property
    def usable(self) -> bool:
        """Successful and not status-unreliable: the only polls the rules learn from [S3]."""
        return self.ok and self.reliable


def view(
    rows: Any,
    t_poll: float,
    *,
    workers_max: int,
    bill_initializing: bool,
    lag_s: float = constants.UPTIME_LAG_S,
    history: ClockHistory | None = None,
) -> PollView:
    """Classify one poll [S1-S3, AD7, AD9].

    `rows` is a list of rows, a /workers mapping (its `workers` list), or None for a failed poll
    (ok False, every count 0); any other value raises ValueError. `awake_ids` compares each row's
    clock with `history.earlier(id, t_poll)`; without a history no row is advancing, so only its
    status can make it awake [AD7]. The view never records: the caller records a usable poll in its
    ClockHistory (and AwakeFlags) after building the view, so the poll is not compared with itself.
    """
    t = _finite("t_poll", t_poll)
    limit = _workers_max(workers_max)
    _flag("bill_initializing", bill_initializing)
    lag = _non_negative("lag_s", lag_s)
    if history is not None and not callable(getattr(history, "earlier", None)):
        raise TypeError("history must be a ClockHistory")
    listed = _rows_of(rows)
    if listed is None:
        return PollView(t=t, ok=False, reliable=False)
    normal = tuple(row if isinstance(row, Mapping) else {} for row in listed)
    billing: dict[str, None] = {}
    awake_now: dict[str, None] = {}
    initializing: dict[str, None] = {}
    initializing_started: dict[str, None] = {}
    n_running = n_billing = 0
    for row in normal:
        rid = _row_id(row)
        status = status_of(row)
        if status == "RUNNING":
            n_running += 1
        if possibly_billing(row, t, bill_initializing=bill_initializing, lag_s=lag):
            n_billing += 1
            _note(billing, rid)
        earlier = history.earlier(rid, t) if history is not None and rid is not None else None
        if awake(row, earlier_container_time=earlier):
            _note(awake_now, rid)
        if status == "INITIALIZING":
            _note(initializing, rid)
            if parse_started_at(row.get("startedAt")) is not None:
                _note(initializing_started, rid)
    return PollView(
        t=t,
        ok=True,
        reliable=not status_unreliable(normal, limit),
        rows=normal,
        n_running=n_running,
        n_billing=n_billing,
        billing_ids=tuple(billing),
        awake_ids=tuple(awake_now),
        initializing_ids=tuple(initializing),
        initializing_started_ids=tuple(initializing_started),
    )


def _note(ids: dict[str, None], rid: str | None) -> None:
    if rid is not None:
        ids.setdefault(rid, None)


# ---------------------------------------------------------------------------------------------
# Sustained INITIALIZING stretches [AD41, AD78]


@dataclass(frozen=True)
class InitializingStretch:
    """One maximal run of consecutive usable polls that each list `worker_id` INITIALIZING with
    a parseable startedAt (it is in each poll's initializing_started_ids) [AD41, AD78].

    `first_index` and `last_index` are positions in the polls passed in; failed and
    status-unreliable polls between them are skipped, not part of the stretch. `first_t` and
    `last_t` are the times of its first and last poll."""

    worker_id: str
    first_t: float
    last_t: float
    polls: int
    first_index: int
    last_index: int

    @property
    def span_s(self) -> float:
        """last_t - first_t: what AD41 compares with INITIALIZING_STRETCH_S."""
        return self.last_t - self.first_t


def _stretch_polls(polls: Iterable[Any]) -> list[tuple[float, bool, tuple[str, ...]]]:
    """(t, usable, initializing_started_ids) per poll, from PollViews or (t, usable, ids)
    triples, in the order given (poll order)."""
    out: list[tuple[float, bool, tuple[str, ...]]] = []
    for poll in polls:
        if isinstance(poll, PollView):
            out.append((poll.t, poll.usable, poll.initializing_started_ids))
        else:
            t, usable, ids = poll
            out.append((_finite("poll time", t), _flag("usable", usable), _id_tuple("ids", ids)))
    return out


def initializing_stretches(polls: Iterable[Any]) -> tuple[InitializingStretch, ...]:
    """Every maximal INITIALIZING-with-startedAt stretch of every worker id, by first poll then id.

    Each poll is a PollView or a (t, usable, ids) triple, in poll order, where ids are that poll's
    initializing_started_ids. Failed and status-unreliable polls are skipped: they neither extend
    nor break a stretch [AD41]. A usable poll that does not list the id ends its stretch. A
    backward wall step does not end one (its span is last_t - first_t as recorded), so a step can
    only shorten a pull's span by the step, never split it. The analysis's `initializing_started`
    list takes each id's longest stretch from here [AD78]."""
    open_: dict[str, InitializingStretch] = {}
    done: list[InitializingStretch] = []
    for index, (t, usable, ids) in enumerate(_stretch_polls(polls)):
        if not usable:
            continue
        present = dict.fromkeys(ids)
        done.extend(open_.pop(wid) for wid in [w for w in open_ if w not in present])
        for wid in present:
            stretch = open_.get(wid)
            open_[wid] = (
                InitializingStretch(wid, t, t, 1, index, index)
                if stretch is None
                else replace(stretch, last_t=t, polls=stretch.polls + 1, last_index=index)
            )
    done.extend(open_.values())
    done.sort(key=lambda s: (s.first_index, s.worker_id))
    return tuple(done)


def sustained_initializing(
    polls: Iterable[Any], *, min_span_s: float = constants.INITIALIZING_STRETCH_S
) -> tuple[bool, ...]:
    """Per poll, in the order given: True for a usable poll that lies inside a stretch of one
    worker id spanning at least `min_span_s` [AD41].

    This is the close-out credit test for a job that /status named no worker for: such a poll
    fails credit condition (1) as a pull. Parked rows flap through INITIALIZING about every 10 s,
    and the slow polls are drawn 20-40 s apart [AD61], so a parked row that carries startedAt
    rarely holds a 120 s stretch, while a pull of several minutes does. Failed and
    status-unreliable polls are never inside (they are not usable) and never break a stretch."""
    items = _stretch_polls(polls)
    span = _non_negative("min_span_s", min_span_s)
    inside = [False] * len(items)
    for stretch in initializing_stretches(items):
        if stretch.span_s >= span:
            for index in range(stretch.first_index, stretch.last_index + 1):
                if items[index][1]:
                    inside[index] = True
    return tuple(inside)

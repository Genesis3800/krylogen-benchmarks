"""Start-regime labels and wait evidence for benchmark jobs (PROTOCOL 3.6), from raw events.

Why evidence and not delayTime: the platform's delayTime mixes queue wait, image pulls,
throttling and the billed cold start, so it cannot say what kind of start a job got. Every label
here comes from what the harness observed itself: the handler's process identity and job
counter, the worker list polled between submit and pickup, and the client's submit time.
`delay_ms` never chooses a label or a modifier. It only ends the wait window when the in-worker
pickup time is unknown (ARCHITECTURE), and it gives the reported clock residual (PROTOCOL 3.1).

v0.5 (ARCHITECTURE "labeller.py" [M1-M4, M9, M2, HD2, AD3, AD4, AD36, AD40]). What a worker row
means comes only from s2zbench.workerstate: its status, its container clock, "up", the window
decision of rules 2 and 3, and whether a poll is status-unreliable. The labels, the spend bound
and the report therefore read a row the same way.

Inputs. One call covers one run's events, and callers pass jsonl.before_marker(events) [M14].
Events are still grouped by run_id, and each run is also cut at its own first recovery_start
here, so a caller that passes a whole events file gets the same labels: what follows the marker
comes from the recovery process, not from the run. Per run the labeller reads
run_start.rule_constants.uptime_lag_s (else constants.UPTIME_LAG_S) and run_start.workers_max
(else endpoint_verified.workers.max, else 1).

Polls. A `workers` event is a poll at t_recv (else t_wall). It is usable when http_status is 200,
`workers` is a list, and it is not status-unreliable (the event says status_unreliable, or
workerstate.status_unreliable(rows, workers_max)). Only usable polls are evidence: failed and
status-unreliable polls are unobserved time everywhere, for the rules and for the waits [M2]. A
throttled worker poll is a `workers` event answered 429; `throttled` events are not read.

Rules, in order; the first that matches wins:
  - never picked up    no output.job.pickup_wall, no failure.pickup_wall and no status event
                       showing IN_PROGRESS or RUNNING (nor job_done.pickup_seen, the driver's
                       record of the same rule): UNLABELLED, reason constants.NO_PICKUP.
                       Checked first, and delay_ms is not used [M9].
  1 WARM               the process had served a job, and the gap since that job ended is
                       <= idle_timeout_s + tolerance_s
  2 KEPT_ALIVE         the gap is longer, no window poll decides scaled down, and at least one
                       window poll before this job's submit decides kept alive [M1, AD3]
  3 RESUMED            the gap is longer and at least one window poll decides scaled down
  4 PRE_STARTED        a new process that started more than tolerance_s before submit
  5 COLD_PULL          a new process whose serving worker was INITIALIZING in at least
                       COLD_PULL_MIN_POLLS consecutive usable polls that span at least
                       COLD_PULL_INITIALIZING_S, all at or after submit and at or before the
                       process start - CLOCK_SLACK_S, the last at most MAX_POLL_GAP_S before the
                       process start [M3, AD4, AD40]
  6 UNHEALTHY_RESTART  the serving worker was seen UNHEALTHY, or restarted, before pickup
  7 COLD_CACHED        a new process started after submit, with no pull evidence under rule 5
  8 UNLABELLED         required evidence is missing; `evidence["reason"]` says which
A rule that cannot be evaluated stops the walk and the job is UNLABELLED: once an earlier rule
might have matched, no later match can be trusted. Rules 5 to 7 first need negative evidence (a
usable poll between submit and pickup, the serving worker listed at least once, and no stretch of
more than MAX_POLL_GAP_S without a usable poll): COLD_PULL is never assigned without it [M3]. v0.4's
system-log clause of rule 5, and the `syslog` events it read, are gone.

Rules 2 and 3 [M1, AD3, AD36]. The gap runs from the previous job's in-worker end e (this pickup
minus the handler's since_prev_job_end_s, else the previous job's end_wall from the log) to this
pickup. Why polls and not the gap alone: a worker that never scales down keeps serving from the
same process, exactly like a FlashBoot resume, so only the worker list can tell the two apart. The
window polls are the usable polls strictly inside the scale-down window (e + idle timeout +
tolerance, pickup); polls in the first idle timeout + tolerance decide nothing, because a worker
that scales down on time still runs there. Each window poll decides through
workerstate.window_decision with due_stop = e + idle + tolerance + CLOCK_SLACK_S,
prev_end_plus_idle = e + idle, the run's uptime lag, after_submit = the poll came after this job's
submit (a resumed worker wakes for the job, so kept alive there proves nothing), and
had_clock_since_prev_pickup = a usable poll at or after the previous job's pickup and before this
poll listed the serving worker with a container clock (a running container keeps its clock).
KEPT_ALIVE: no window poll decides scaled down, and one before the submit decides kept alive;
polls that decide nothing do not block it. RESUMED: a window poll decides scaled down. Otherwise
UNLABELLED (constants.SCALE_DOWN_UNOBSERVED). An unknown serving worker never decides. A clock
that decides scaled down later than e + idle (a frozen clock, or any clock on a row listed
THROTTLED) records late_stop_s, descriptive only: the billing model does not add it.

Status-unreliable reason [M2]. A job whose deciding rule lacked evidence (rules 2-3 undecided, or
rules 5-7 without their negative evidence) is UNLABELLED with reason constants.STATUS_UNRELIABLE
instead of the rule's own reason when that rule's window (the scale-down window; submit to pickup)
held a status-unreliable poll. The check trail keeps the rule's own reason as `rule_reason`.

Wait accounting, `evidence["waits"]`: ARCHITECTURE makes this the only definition of the waits.
- The window runs from submit to the in-worker pickup (else submit + delay_ms / 1000), except for
  a new process that started after the submit: then it ends at the process start, so no wait
  counts the boot and the model load [M4].
- Only usable polls count; failed and status-unreliable polls are skipped.
- At each poll the serving worker is THROTTLED, INITIALIZING, UNHEALTHY, in another listed
  status, or not listed (an empty list, or only other workers). If its id is unknown (a job never
  picked up), an empty list still counts as not listed (no worker exists) and any other poll is
  unobserved.
- capacity = THROTTLED or not listed. unexplained = listed in any status but THROTTLED,
  INITIALIZING or UNHEALTHY, counted only up to the process start. UNHEALTHY is left out because
  it is the crash-restart back-off, which UNHEALTHY_RESTART already explains. pre_start = not
  listed RUNNING or UNHEALTHY and not up (workerstate.clock_state), from submit to the process
  start (a new process) or the pickup (a process that had served a job) [M4]: definition (a) of
  the billed start uses it.
- mid: a poll's state holds out to the midpoints with its neighbouring polls. lo: only intervals
  between two consecutive polls that both show the state. hi: every interval next to a poll
  that shows it. A poll speaks for at most MAX_POLL_GAP_S / 2 on either side, so time further
  from every poll is unobserved_s.
Modifiers: CAPACITY_WAIT iff capacity_s.lo > constants.CAPACITY_WAIT_S; UNEXPLAINED_DELAY iff
unexplained_s.lo > constants.UNEXPLAINED_DELAY_S. Both use the lower bound, so a modifier means
the polls prove it.

Evidence (v0.5 additions). `container`: the serving worker's last parsed startedAt in a usable
poll from the submit to before pickup, how many of those polls showed its container clock, and
the last one that did (definition (a) of the billed start). `gap_polls` (same-process jobs past
the tolerance): {n, kept_alive, scaled_down, neither, before_submit, unreliable, note,
due_stop_wall, late_stop_s, decisions}, each decision {t_recv, decision, status, clock_age_s,
ct_minus_e_s, late_stop_s} for the Pilot section [AD3, AD36]. `identity.pickup_identity_mismatch`:
the handler's output.job.pickup_identity.mismatch, descriptive only [HD2]. `polls.n_unreliable`
counts the status-unreliable polls between submit and pickup.

Facts come from job_done.output.proc and .job. A handled failure keeps them (its output carries
`failure`), but a failed job whose output was lost would lose its identity. So when the output,
or its proc block, is missing, the facts come from job_done.failure, or from job_done.error when
it is a mapping carrying proc_uuid. Output stored as a JSON string is decoded.

The serving worker is the listed worker whose id equals job_done.worker_id (the pod id, which is
also RUNPOD_POD_ID inside the container), else the worker id the handler or failure reported.

Platform ambiguities that this module must not paper over (from the contracts digest):
- IDLE means "ready and polling" in the OpenAPI but "scaled down, not billed" in the console
  docs, and parked standby workers are listed with no container clock. So IDLE decides nothing
  in a window poll unless a container clock speaks (its own, or one it lost since the previous
  pickup), and it is no evidence for rules 4 to 7. In
  the waits it is a listed status, so before the process starts it counts as unexplained (the
  owner's S4 case: about 70 s IN_QUEUE with the worker listed IDLE).
- Parked workers flap between IDLE, THROTTLED and INITIALIZING about every 10 s, so single
  INITIALIZING polls are no evidence of a pull: rule 5 needs four polls over 60 s that end before
  the process start. `evidence["polls"]["flapping"]` marks the jobs where a flap was seen.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from s2zbench import constants, jsonl, workerstate

# Primary labels, in rule order (PROTOCOL 3.6).
WARM = "WARM"
KEPT_ALIVE = "KEPT_ALIVE"
RESUMED = "RESUMED"
PRE_STARTED = "PRE_STARTED"
COLD_PULL = "COLD_PULL"
UNHEALTHY_RESTART = "UNHEALTHY_RESTART"
COLD_CACHED = "COLD_CACHED"
UNLABELLED = "UNLABELLED"
LABELS = (WARM, KEPT_ALIVE, RESUMED, PRE_STARTED, COLD_PULL, UNHEALTHY_RESTART, COLD_CACHED, UNLABELLED)
RULE_NUMBER = {label: number for number, label in enumerate(LABELS, start=1)}
RULE_TEXT = {
    WARM: "the process had served a job and the gap since it ended is <= idle timeout + tolerance",
    KEPT_ALIVE: "the process had served a job, the gap since it ended exceeds idle timeout + tolerance, no window "
    "poll (a usable poll in the scale-down window: after that end + idle timeout + tolerance, before pickup) "
    "decides scaled down, and at least one window poll before this job's submit decides kept alive "
    "(workerstate.window_decision)",
    RESUMED: "the process had served a job, the gap since it ended exceeds idle timeout + tolerance, and at least "
    "one window poll (a usable poll in the scale-down window: after that end + idle timeout + tolerance, before "
    "pickup) decides scaled down (workerstate.window_decision)",
    PRE_STARTED: "a new process that started more than the tolerance before submit",
    COLD_PULL: "a new process whose serving worker was INITIALIZING in at least COLD_PULL_MIN_POLLS consecutive "
    "usable polls spanning at least COLD_PULL_INITIALIZING_S, at or after submit and at or before the process start "
    "- CLOCK_SLACK_S, the last of them at most MAX_POLL_GAP_S before the process start",
    UNHEALTHY_RESTART: "serving worker seen UNHEALTHY, or restarted, between submit and pickup",
    COLD_CACHED: "a new process started after submit with no pull evidence under rule 5; rules 1-6 did not match",
    UNLABELLED: "required evidence is missing; evidence['reason'] says which ("
    f"{constants.NO_PICKUP}: never picked up; {constants.SCALE_DOWN_UNOBSERVED}: the window polls decide neither "
    f"KEPT_ALIVE nor RESUMED; {constants.STATUS_UNRELIABLE}: the stretch the deciding rule needed held a "
    "status-unreliable poll; otherwise the rule that could not be evaluated)",
}

CAPACITY_WAIT = "CAPACITY_WAIT"
UNEXPLAINED_DELAY = "UNEXPLAINED_DELAY"
MODIFIERS = (CAPACITY_WAIT, UNEXPLAINED_DELAY)

# The bounded waits of evidence["waits"], in ARCHITECTURE order; pre_start_s is v0.5's [M4].
WAIT_KINDS = ("capacity_s", "initializing_s", "unhealthy_s", "unexplained_s", "pre_start_s")

# uptimeSeconds is whole seconds and polls jitter, so a later start estimate must move by more
# than this before it counts as a restart (rule 6). An implementation detail, not pre-registered.
RESTART_SLACK_S = 5.0

# The serving worker's state at one poll, beside the platform's own statuses.
NONE_LISTED = "NONE_LISTED"  # the poll listed no worker at all
ABSENT = "ABSENT"  # other workers listed, not the serving one
SERVING_UNKNOWN = "SERVING_UNKNOWN"  # the serving worker's id is unknown, so the poll is unobserved
_NOT_LISTED = frozenset({NONE_LISTED, ABSENT})
# A listed row whose status is missing or not a string (workerstate.status_of gives None).
_UNKNOWN_STATUS = "UNKNOWN"
# Listed states that explain a wait before the process starts, so they are not unexplained time:
# capacity (THROTTLED), an image pull (INITIALIZING) and the crash-restart back-off (UNHEALTHY).
_EXPLAINING = frozenset({"THROTTLED", "INITIALIZING", "UNHEALTHY"})

_FLAP_STATES = frozenset({"IDLE", "THROTTLED", "INITIALIZING"})
_TERMINAL = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"})
# /status values that mean a worker has the job. RUNNING is undocumented, but the digest records
# that the owner's code meets it, so it counts as started like IN_PROGRESS. The terminal values
# only end the wait window of a job whose pickup is unknown; they are no pickup evidence [M9].
_STARTED = _TERMINAL | {"IN_PROGRESS", "RUNNING"}
_PICKUP_STATUSES = frozenset({"IN_PROGRESS", "RUNNING"})

# A `workers` event with this http_status is a throttled poll (ARCHITECTURE "Events").
_THROTTLED_HTTP = 429

# What a failure (or a platform error object) carries that the rules can use instead of the
# handler's proc and job blocks.
_FALLBACK_PROC_KEYS = ("proc_uuid", "worker_id")
_FALLBACK_JOB_KEYS = ("jobs_served_before", "pickup_wall", "end_wall")

_JOBLABEL_KEYS = ("job_seq", "job_id", "label", "modifiers", "evidence")


@dataclass(frozen=True)
class JobLabel:
    """One label per job_done: {job_seq, job_id, label, modifiers, evidence}.

    Mapping access (`label["label"]`, `dict(label)`) works as well as attributes, because
    ARCHITECTURE describes the record as a dict and consumers may treat it as one. Evidence is
    plain JSON-serialisable data.
    """

    job_seq: int | None
    job_id: str | None
    label: str
    modifiers: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {key: self[key] for key in _JOBLABEL_KEYS}

    def keys(self) -> tuple[str, ...]:
        return _JOBLABEL_KEYS

    def __getitem__(self, key: str) -> Any:
        if key not in _JOBLABEL_KEYS:
            raise KeyError(key)
        value = getattr(self, key)
        return list(value) if key == "modifiers" else value

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in _JOBLABEL_KEYS else default


def label_jobs(
    events: Iterable[Mapping[str, Any]],
    idle_timeout_s: float,
    tolerance_s: float = constants.IDLE_TOLERANCE_S,
) -> list[JobLabel]:
    """One JobLabel per job_done event before its run's first recovery_start, in log order, by
    PROTOCOL 3.6.

    Events from several runs are labelled per run_id, so one run's worker polls never become
    evidence for another run's jobs, and each run is cut at its own first recovery_start [M14].
    Callers take idle_timeout_s from costmodel.idle_timeout_from_events, the one idle rule that
    every consumer shares. tolerance_s is the idle tolerance of rules 1-3 (IDLE_TOLERANCE_S): it
    places the scale-down window and the due stop alike.
    """
    idle = _require_seconds(idle_timeout_s, "idle_timeout_s")
    tol = _require_seconds(tolerance_s, "tolerance_s")
    all_events = [e for e in events if isinstance(e, Mapping)]
    grouped: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for event in all_events:
        grouped[event.get("run_id")].append(event)
    runs = {run_id: _Run(jsonl.before_marker(evs)) for run_id, evs in grouped.items()}
    labels = []
    for event in all_events:
        if event.get("type") != "job_done":
            continue
        run = runs[event.get("run_id")]
        facts = run.facts_of(event)
        if facts is not None:  # None: the job_done lies after the run's recovery_start
            labels.append(_label_job(facts, run, idle, tol))
    return labels


# --- small value helpers -------------------------------------------------------------------


def _require_seconds(value: Any, name: str) -> float:
    number = _num(value)
    if number is None or number < 0:
        raise ValueError(f"{name} must be a non-negative number of seconds")
    return number


def _num(value: Any) -> float | None:
    """A finite float, or None. Booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _mapping(value: Any) -> Mapping[str, Any] | None:
    """A dict, or a JSON string holding one (handler output can arrive serialised)."""
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (ValueError, RecursionError):
            return None
        return decoded if isinstance(decoded, Mapping) else None
    return None


def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _first_of(events: Sequence[Mapping[str, Any]], kind: str) -> Mapping[str, Any] | None:
    return next((e for e in events if e.get("type") == kind), None)


# --- run settings ----------------------------------------------------------------------------


def _run_workers_max(events: Sequence[Mapping[str, Any]]) -> int:
    """run_start.workers_max, else endpoint_verified.workers.max, else 1 (ARCHITECTURE).

    A poll is status-unreliable when it lists more RUNNING rows than this, so a value that is not
    a whole number >= 1 is skipped for the next source rather than trusted."""
    start = _first_of(events, "run_start")
    verified = _first_of(events, "endpoint_verified")
    workers = _mapping(verified.get("workers")) if verified is not None else None
    for value in (start.get("workers_max") if start is not None else None, workers.get("max") if workers else None):
        number = _num(value)
        if number is not None and number.is_integer() and number >= 1:
            return int(number)
    return 1


def _run_uptime_lag(events: Sequence[Mapping[str, Any]]) -> float:
    """run_start.rule_constants.uptime_lag_s, else constants.UPTIME_LAG_S: a run is labelled with the
    lag it ran under, which the confirmatory freeze may change for later runs."""
    start = _first_of(events, "run_start")
    rule_constants = _mapping(start.get("rule_constants")) if start is not None else None
    lag = _num(rule_constants.get("uptime_lag_s")) if rule_constants else None
    return lag if lag is not None and lag >= 0 else constants.UPTIME_LAG_S


# --- the serving worker's state at a poll --------------------------------------------------


@dataclass(frozen=True)
class _Poll:
    """One usable worker poll: its time (t_recv, else t_wall) and its rows."""

    t: float
    rows: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class _Seen:
    """The serving worker at one usable poll: its state word, and whether its row is up [S1]."""

    state: str
    up: bool


def _state(rows: Sequence[Mapping[str, Any]], serving_id: str | None) -> str:
    """The serving worker's state at one usable poll (ARCHITECTURE, labeller.py).

    An empty list is NONE_LISTED (capacity) even when the serving id is unknown: no worker
    exists, so none can be serving (a censored start never learns its worker id)."""
    if not rows:
        return NONE_LISTED
    if serving_id is None:
        return SERVING_UNKNOWN
    row = workerstate.row_of(rows, serving_id)
    if row is None:
        return ABSENT
    return workerstate.status_of(row) or _UNKNOWN_STATUS


def _seen(poll: _Poll, serving_id: str | None, lag_s: float) -> _Seen:
    row = workerstate.row_of(poll.rows, serving_id)
    up = row is not None and workerstate.clock_state(row, poll.t, lag_s=lag_s) == workerstate.UP
    return _Seen(_state(poll.rows, serving_id), up)


def _capacity(seen: _Seen) -> bool:
    """Capacity wait: THROTTLED, or not listed (no worker assigned to the job yet)."""
    return seen.state == "THROTTLED" or seen.state in _NOT_LISTED


def _initializing(seen: _Seen) -> bool:
    return seen.state == "INITIALIZING"


def _unhealthy(seen: _Seen) -> bool:
    return seen.state == "UNHEALTHY"


def _unexplained(seen: _Seen) -> bool:
    """Listed, but in a status that explains no wait: anything but THROTTLED, INITIALIZING or
    UNHEALTHY (PROTOCOL 3.6 since v0.3: the UNHEALTHY back-off is what UNHEALTHY_RESTART explains)."""
    return seen.state not in _NOT_LISTED and seen.state != SERVING_UNKNOWN and seen.state not in _EXPLAINING


def _pre_start(seen: _Seen) -> bool:
    """Pre-start time [M4]: the serving worker not listed, or listed in a status other than RUNNING
    or UNHEALTHY with a row that is not up (a worker that is not listed has no row, so it is never
    up). Those two statuses, and an up clock, may mean a container already runs (and bills), so
    they are never pre-start. A poll that cannot show the serving worker says nothing."""
    return seen.state != SERVING_UNKNOWN and seen.state not in constants.BILLED_STATUSES and not seen.up


_WAIT_PREDICATES: dict[str, Callable[[_Seen], bool]] = {
    "capacity_s": _capacity,
    "initializing_s": _initializing,
    "unhealthy_s": _unhealthy,
    "unexplained_s": _unexplained,
    "pre_start_s": _pre_start,
}


# --- cutting the time line at the polls ----------------------------------------------------


@dataclass(frozen=True)
class _Piece:
    """A stretch of time and what the polls around it say about the serving worker.

    owner: the state the point estimate (mid) gives the stretch; None means unobserved.
    pair: the states of the two consecutive polls it lies between (lo needs both).
    touching: the states of the polls whose interval it belongs to (hi needs one).
    """

    start: float
    end: float
    owner: _Seen | None
    pair: tuple[_Seen, _Seen] | None
    touching: tuple[_Seen, ...]


def _pieces(polls: Sequence[tuple[float, _Seen]]) -> list[_Piece]:
    """Cut the time line at successive usable polls, sorted by time.

    Between two polls at most MAX_POLL_GAP_S apart, each half belongs to its nearer poll (mid),
    the whole interval touches both (hi), and it counts for lo when both polls agree. Between
    polls further apart, only MAX_POLL_GAP_S / 2 next to each poll is observed: each poll owns
    its side (mid), both sides still lie in an interval touching both polls (hi) and count for lo
    when both agree, and the middle is unobserved. Before the first poll and after the last, a
    poll also reaches MAX_POLL_GAP_S / 2, but never for lo: there is no poll on the other side.
    """
    reach = constants.MAX_POLL_GAP_S / 2.0
    if not polls:
        return [_Piece(-math.inf, math.inf, None, None, ())]
    first_t, first_s = polls[0]
    out = [
        _Piece(-math.inf, first_t - reach, None, None, ()),
        _Piece(first_t - reach, first_t, first_s, None, (first_s,)),
    ]
    for (ta, sa), (tb, sb) in zip(polls, polls[1:]):
        if tb - ta <= constants.MAX_POLL_GAP_S:
            middle = (ta + tb) / 2.0
            out.append(_Piece(ta, middle, sa, (sa, sb), (sa, sb)))
            out.append(_Piece(middle, tb, sb, (sa, sb), (sa, sb)))
        else:
            out.append(_Piece(ta, ta + reach, sa, (sa, sb), (sa, sb)))
            out.append(_Piece(ta + reach, tb - reach, None, None, ()))
            out.append(_Piece(tb - reach, tb, sb, (sa, sb), (sa, sb)))
    last_t, last_s = polls[-1]
    out.append(_Piece(last_t, last_t + reach, last_s, None, (last_s,)))
    out.append(_Piece(last_t + reach, math.inf, None, None, ()))
    return out


def _clipped(piece: _Piece, start: float, end: float) -> float:
    return max(0.0, min(piece.end, end) - max(piece.start, start))


def _bounded(pieces: Sequence[_Piece], start: float, end: float, predicate: Callable[[_Seen], bool]) -> dict[str, float]:
    """{lo, mid, hi}: seconds inside [start, end] that the polls give a state the predicate accepts."""
    lo: list[float] = []
    mid: list[float] = []
    hi: list[float] = []
    for piece in pieces:
        length = _clipped(piece, start, end)
        if length <= 0:
            continue
        if piece.owner is not None and predicate(piece.owner):
            mid.append(length)
        if piece.pair is not None and all(predicate(seen) for seen in piece.pair):
            lo.append(length)
        if any(predicate(seen) for seen in piece.touching):
            hi.append(length)
    return {"lo": _r(math.fsum(lo)), "mid": _r(math.fsum(mid)), "hi": _r(math.fsum(hi))}


def _unobserved_s(pieces: Sequence[_Piece], start: float, end: float) -> float:
    """Seconds of [start, end] that no usable poll speaks for, or only polls that cannot see the
    serving worker."""
    return math.fsum(
        _clipped(p, start, end) for p in pieces if p.owner is None or p.owner.state == SERVING_UNKNOWN
    )


def _shows_a_running_container(row: Mapping[str, Any]) -> bool:
    """Whether rule 6 may read a container start from this row: listed RUNNING or UNHEALTHY, or in
    a status outside the known set (which workerstate never assumes idle).

    Rule 6 is v0.4's, and v0.4's rows carried startedAt and uptimeSeconds only on RUNNING and
    UNHEALTHY rows. Under v0.5's container clock other rows carry them too, with other meanings: an
    INITIALIZING row's startedAt is a pull's start, reset when the container starts; a THROTTLED
    row's clock is a stopped container's frozen value; an IDLE row's is a parked or kept-alive
    worker's. Reading them would turn every pull that misses rule 5 into a "restart"."""
    status = workerstate.status_of(row)
    return status in constants.BILLED_STATUSES or status not in constants.KNOWN_WORKER_STATUSES


def _start_estimate(row: Mapping[str, Any], poll_wall: float) -> float | None:
    """When the worker's current run started: startedAt (workerstate's parser), else poll time
    minus uptimeSeconds."""
    started = workerstate.parse_started_at(row.get("startedAt"))
    if started is not None:
        return started
    uptime = _num(row.get("uptimeSeconds"))
    return None if uptime is None or uptime < 0 else poll_wall - uptime


@dataclass(frozen=True)
class _Stretch:
    """Consecutive usable polls that all list the serving worker INITIALIZING."""

    first_t: float
    last_t: float
    polls: int

    @property
    def span_s(self) -> float:
        return self.last_t - self.first_t


def _initializing_stretches(seen: Sequence[tuple[float, _Seen]], latest: float | None = None) -> list[_Stretch]:
    """Every stretch of consecutive usable polls listing the serving worker INITIALIZING, in time
    order, using only polls at or before `latest` when it is given.

    A poll in another state ends a stretch, and so does a gap of more than MAX_POLL_GAP_S: the
    time between those two polls is unobserved and cannot show that the worker stayed
    INITIALIZING. Failed and status-unreliable polls are not in `seen`, so they neither extend
    nor break a stretch."""
    out: list[_Stretch] = []
    run: list[float] = []
    for t, state in seen:
        if latest is not None and t > latest:
            break
        if state.state != "INITIALIZING":
            if run:
                out.append(_Stretch(run[0], run[-1], len(run)))
                run = []
            continue
        if run and t - run[-1] > constants.MAX_POLL_GAP_S:
            out.append(_Stretch(run[0], run[-1], len(run)))
            run = []
        run.append(t)
    if run:
        out.append(_Stretch(run[0], run[-1], len(run)))
    return out


@dataclass(frozen=True)
class _Obs:
    """What the usable worker polls say about the serving worker in one window [start, end]."""

    start: float
    end: float
    seen: tuple[tuple[float, _Seen], ...]  # usable polls inside the window
    rows: tuple[tuple[float, Mapping[str, Any] | None], ...]  # the serving worker's row at each
    pieces: tuple[_Piece, ...]  # cut from the window's polls and one neighbour on each side
    n_failed: int
    n_unreliable: int
    max_listed: int

    def times(self, state: str) -> list[float]:
        return [t for t, s in self.seen if s.state == state]

    @property
    def serving_seen(self) -> bool:
        return any(s.state not in (NONE_LISTED, ABSENT, SERVING_UNKNOWN) for _, s in self.seen)

    @property
    def max_gap_s(self) -> float:
        """The longest stretch of the window without a usable poll."""
        marks = [self.start, *(t for t, _ in self.seen), self.end]
        return max((b - a for a, b in zip(marks, marks[1:])), default=0.0)

    def sequence(self) -> list[str]:
        """States in poll order, with repeats collapsed: e.g. ABSENT, INITIALIZING, RUNNING."""
        return _collapsed(s.state for _, s in self.seen)

    def flapping(self) -> bool:
        """A parked-worker state that comes back after another one (the documented ~10 s flap)."""
        runs = Counter(s for s in self.sequence() if s in _FLAP_STATES)
        return any(count >= 2 for count in runs.values())

    def initializing_run(self) -> tuple[float, float | None, int]:
        """The longest INITIALIZING stretch in the window: (span from its first to its last poll,
        first poll's time, number of polls). Descriptive; rule 5 uses _pull_check."""
        best: tuple[float, float | None, int] = (0.0, None, 0)
        for stretch in _initializing_stretches(self.seen):
            if best[1] is None or stretch.span_s > best[0]:
                best = (stretch.span_s, stretch.first_t, stretch.polls)
        return best

    def restart(self, submit_wall: float, tolerance_s: float) -> dict[str, float | None] | None:
        """A second start of the serving worker after submit.

        The first start after submit is the normal cold start, not a restart: only a start
        estimate that moves later again, past one already seen after submit, counts. Estimates
        come only from rows that show a running container (_shows_a_running_container).
        """
        after_submit: float | None = None
        for t, row in self.rows:
            if row is None or not _shows_a_running_container(row):
                continue
            estimate = _start_estimate(row, t)
            if estimate is None:
                continue
            if after_submit is not None and estimate > after_submit + RESTART_SLACK_S:
                return {"first_start_wall": _r(after_submit), "second_start_wall": _r(estimate), "seen_at_wall": _r(t)}
            if estimate >= submit_wall - tolerance_s:
                after_submit = estimate if after_submit is None else max(after_submit, estimate)
        return None


# --- per-job facts ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Facts:
    """Everything the rules read about one job, with where each value came from."""

    job_seq: int | None
    job_id: str | None
    status: str | None
    output: Mapping[str, Any] | None
    proc: Mapping[str, Any] | None
    job: Mapping[str, Any] | None
    facts_source: str | None
    failure_type: str | None
    proc_uuid: str | None
    served_before: int | None
    served_before_source: str | None
    done_worker_id: str | None
    serving_id: str | None
    serving_source: str | None
    submit: Mapping[str, Any] | None
    submit_wall: float | None
    pickup_wall: float | None
    end_wall: float | None
    window_end: float | None
    window_end_source: str | None
    waits_end: float | None
    waits_end_source: str | None
    proc_start_wall: float | None
    delay_ms: float | None
    pickup_evidence: str | None
    statuses_seen: tuple[str, ...]
    pickup_identity_mismatch: tuple[str, ...] | None


_Block = Mapping[str, Any] | None


def _identity_blocks(done: Mapping[str, Any]) -> tuple[_Block, _Block, _Block, str | None]:
    """(output, proc, job, source): the handler's proc and job blocks, or the same facts from a
    failure (or a platform error object) carrying proc_uuid when the output or its proc block is
    missing. A block without proc_uuid names no process, so it cannot stand in for proc."""
    output = _mapping(done.get("output"))
    proc = _mapping(output.get("proc")) if output else None
    job = _mapping(output.get("job")) if output else None
    if proc is not None:
        return output, proc, job, "output"
    candidates = (
        ("job_done.failure", done.get("failure")),
        ("output.failure", output.get("failure") if output else None),
        ("job_done.error", done.get("error")),
    )
    for source, value in candidates:
        block = _mapping(value)
        if block is not None and _str(block.get("proc_uuid")) is not None:
            return (
                output,
                {key: block.get(key) for key in _FALLBACK_PROC_KEYS},
                {key: block.get(key) for key in _FALLBACK_JOB_KEYS},
                source,
            )
    return output, None, job, None


def _failure_type(done: Mapping[str, Any], output: Mapping[str, Any] | None) -> str | None:
    for value in (output.get("failure") if output else None, done.get("failure")):
        block = _mapping(value)
        if block is not None:
            return _str(block.get("type")) or "unknown"
    return None


def _served_before(output: Mapping[str, Any] | None, job: Mapping[str, Any] | None, job_source: str) -> tuple[int | None, str | None]:
    """The process's jobs_served counter before this job, and where it came from."""
    counter = _int(job.get("jobs_served_before")) if job else None
    if counter is not None:
        return counter, f"{job_source}.jobs_served_before"
    if output is not None and output.get("startup") is not None:
        return 0, "output.startup present (only a process's first job carries it)"
    return None, None


def _pickup_evidence(
    done: Mapping[str, Any], output: Mapping[str, Any] | None, run: _Run, job_id: str | None
) -> str | None:
    """Where the job's pickup evidence comes from, or None for a job never picked up [M9].

    The handler's pickup stamp (output.job.pickup_wall, or failure.pickup_wall: output.failure,
    job_done.failure, or an error object carrying proc_uuid, which this module reads as a failure
    block), or a /status answer showing IN_PROGRESS or RUNNING (a `status` event, or
    job_done.pickup_seen: the driver's own record of the same rule, so a status event the log
    lacks cannot make a picked-up job look never picked up). delay_ms is not evidence: the
    platform reports one for jobs it cancelled before any worker took them."""
    output_job = _mapping(output.get("job")) if output else None
    if output_job is not None and _num(output_job.get("pickup_wall")) is not None:
        return "output.job.pickup_wall"
    stamped = (("output.failure", output.get("failure") if output else None), ("job_done.failure", done.get("failure")))
    for where, value in stamped:
        block = _mapping(value)
        if block is not None and _num(block.get("pickup_wall")) is not None:
            return f"{where}.pickup_wall"
    error = _mapping(done.get("error"))
    if error is not None and _str(error.get("proc_uuid")) is not None and _num(error.get("pickup_wall")) is not None:
        return "job_done.error.pickup_wall (an error object carrying proc_uuid)"
    if job_id is not None and job_id in run.pickup_statuses:
        return "a status event showing IN_PROGRESS or RUNNING"
    if done.get("pickup_seen") is True:
        return "job_done.pickup_seen"
    return None


def _pickup_identity_mismatch(output: Mapping[str, Any] | None) -> tuple[str, ...] | None:
    """output.job.pickup_identity.mismatch [HD2]: the names of the identity checks that failed at
    pickup ([] when all agreed), or None (no check could run, the handler predates HD2, or the
    value is malformed). Descriptive only: a non-empty list marks a restore or a clone."""
    job = _mapping(output.get("job")) if output else None
    identity = job.get("pickup_identity") if job else None
    mismatch = identity.get("mismatch") if isinstance(identity, Mapping) else None
    if isinstance(mismatch, list) and all(isinstance(name, str) for name in mismatch):
        return tuple(mismatch)
    return None


def _facts(done: Mapping[str, Any], run: _Run) -> _Facts:
    output, proc, job, source = _identity_blocks(done)
    proc_source = "output.proc" if source in (None, "output") else source
    job_source = "output.job" if source in (None, "output") else source
    job_id, job_seq = _str(done.get("job_id")), _int(done.get("job_seq"))
    served, served_source = _served_before(output, job, job_source)
    done_worker = _str(done.get("worker_id"))
    proc_worker = _str(proc.get("worker_id")) if proc else None
    if done_worker is not None:
        serving, serving_source = done_worker, "job_done.worker_id"
    elif proc_worker is not None:
        serving, serving_source = proc_worker, f"{proc_source}.worker_id (job_done.worker_id missing)"
    else:
        serving, serving_source = None, None
    submit = run.submit_for(job_id, job_seq)
    submit_wall = None
    if submit is not None:
        submit_wall = _num(submit.get("submit_wall"))
        submit_wall = submit_wall if submit_wall is not None else _num(submit.get("t_wall"))
    pickup = _num(job.get("pickup_wall")) if job else None
    delay_ms = _num(done.get("delay_ms"))
    proc_start = _num(proc.get("proc_start_wall")) if proc else None
    window_end, window_end_source = _window_end(pickup, job_source, submit_wall, delay_ms, run, job_id, done)
    waits_end, waits_end_source = _waits_end(served, proc_start, submit_wall, window_end, window_end_source)
    return _Facts(
        job_seq=job_seq,
        job_id=job_id,
        status=_str(done.get("status")),
        output=output,
        proc=proc,
        job=job,
        facts_source=source,
        failure_type=_failure_type(done, output),
        proc_uuid=_str(proc.get("proc_uuid")) if proc else None,
        served_before=served,
        served_before_source=served_source,
        done_worker_id=done_worker,
        serving_id=serving,
        serving_source=serving_source,
        submit=submit,
        submit_wall=submit_wall,
        pickup_wall=pickup,
        end_wall=_num(job.get("end_wall")) if job else None,
        window_end=window_end,
        window_end_source=window_end_source,
        waits_end=waits_end,
        waits_end_source=waits_end_source,
        proc_start_wall=proc_start,
        delay_ms=delay_ms,
        pickup_evidence=_pickup_evidence(done, output, run, job_id),
        statuses_seen=tuple(run.statuses_seen.get(job_id, ())) if job_id is not None else (),
        pickup_identity_mismatch=_pickup_identity_mismatch(output),
    )


def _window_end(
    pickup: float | None,
    job_source: str,
    submit_wall: float | None,
    delay_ms: float | None,
    run: _Run,
    job_id: str | None,
    done: Mapping[str, Any],
) -> tuple[float | None, str | None]:
    """Where the submit-to-pickup window ends: the in-worker pickup, else submit + delayTime
    (ARCHITECTURE). When both are unknown (a job that never reached a worker), the first /status
    that shows the job started or ended, else the client's terminal time: upper bounds on the
    client clock, which still bound the capacity wait of a cancelled start."""
    if pickup is not None:
        return pickup, f"{job_source}.pickup_wall"
    if submit_wall is not None and delay_ms is not None and delay_ms >= 0:
        return submit_wall + delay_ms / 1000.0, "submit_wall + delay_ms / 1000 (in-worker pickup unknown)"
    started = run.started_status.get(job_id) if job_id is not None else None
    if started is not None:
        return started, "first /status showing IN_PROGRESS, RUNNING or a terminal status (client clock, upper bound)"
    for key in ("client_terminal_wall", "t_wall"):
        value = _num(done.get(key))
        if value is not None:
            return value, f"job_done.{key} (client clock, upper bound)"
    return None, None


def _waits_end(
    served: int | None,
    proc_start: float | None,
    submit_wall: float | None,
    window_end: float | None,
    window_end_source: str | None,
) -> tuple[float | None, str | None]:
    """Where the wait window ends [M4]: at the process start for a new process that started after
    the submit, so the boot and the model load never count as capacity, initialising or
    unexplained time; otherwise where the submit-to-pickup window ends."""
    if window_end is None:
        return None, None
    if served == 0 and proc_start is not None and submit_wall is not None and proc_start > submit_wall:
        if proc_start < window_end:
            return proc_start, "output.proc.proc_start_wall (a new process that started after the submit)"
    return window_end, window_end_source


# --- one run's events, indexed ---------------------------------------------------------------


class _Run:
    """One run's events (already cut at its first recovery_start), indexed for the per-job rules."""

    def __init__(self, events: Sequence[Mapping[str, Any]]) -> None:
        self.workers_max = _run_workers_max(events)
        self.uptime_lag_s = _run_uptime_lag(events)
        self.submit_by_id: dict[str, Mapping[str, Any]] = {}
        self.submit_by_seq: dict[int, Mapping[str, Any]] = {}
        self.polls: list[_Poll] = []
        self.failed_polls: list[float] = []  # not 200 with a workers list
        self.throttled_polls: list[float] = []  # the failed polls answered 429
        self.unreliable_polls: list[float] = []  # 200 with a list, but status-unreliable [S3]
        self.started_status: dict[str, float] = {}
        self.pickup_statuses: set[str] = set()
        self.statuses_seen: dict[str, list[str]] = defaultdict(list)
        dones = []
        for event in events:
            kind = event.get("type")
            if kind == "job_done":
                dones.append(event)
            elif kind == "submit":
                self._add_submit(event)
            elif kind == "workers":
                self._add_poll(event)
            elif kind == "status":
                self._add_status(event)
        self.polls.sort(key=lambda poll: poll.t)
        self.poll_times = [poll.t for poll in self.polls]
        for times in (self.failed_polls, self.throttled_polls, self.unreliable_polls):
            times.sort()
        self._clock_times: dict[str, list[float]] = {}
        # Facts need every submit, poll and status first, so they are built after the pass above.
        self._facts = {id(done): _facts(done, self) for done in dones}
        self.by_proc: dict[str, dict[int, _Facts]] = defaultdict(dict)
        for done in dones:
            f = self._facts[id(done)]
            if f.proc_uuid is not None and f.served_before is not None:
                self.by_proc[f.proc_uuid].setdefault(f.served_before, f)

    def facts_of(self, done: Mapping[str, Any]) -> _Facts | None:
        return self._facts.get(id(done))

    def _add_submit(self, event: Mapping[str, Any]) -> None:
        job_id, job_seq = _str(event.get("job_id")), _int(event.get("job_seq"))
        if job_id is not None:
            self.submit_by_id.setdefault(job_id, event)
        if job_seq is not None:
            self.submit_by_seq.setdefault(job_seq, event)

    def _add_poll(self, event: Mapping[str, Any]) -> None:
        """Sort a `workers` event into usable, status-unreliable or failed (ARCHITECTURE "Polls").

        The poll time is t_recv, when the answer or the failure arrived; v0.4's events carry only
        t_wall. Rows that are not mappings are rows with no fields, as workerstate reads them."""
        t = _num(event.get("t_recv"))
        if t is None:
            t = _num(event.get("t_wall"))
        if t is None:
            return
        workers = event.get("workers")
        http_status = _int(event.get("http_status"))
        if http_status != 200 or not isinstance(workers, list):
            self.failed_polls.append(t)
            if http_status == _THROTTLED_HTTP:
                self.throttled_polls.append(t)
            return
        rows = tuple(row if isinstance(row, Mapping) else {} for row in workers)
        if event.get("status_unreliable") is True or workerstate.status_unreliable(rows, self.workers_max):
            self.unreliable_polls.append(t)
            return
        self.polls.append(_Poll(t, rows))

    def _add_status(self, event: Mapping[str, Any]) -> None:
        job_id, t, body = _str(event.get("job_id")), _num(event.get("t_wall")), _mapping(event.get("body"))
        status = _str(body.get("status")) if body else None
        if job_id is None or status is None:
            return
        word = status.strip().upper()
        seen = self.statuses_seen[job_id]
        if not seen or seen[-1] != word:
            seen.append(word)
        if word in _PICKUP_STATUSES:
            self.pickup_statuses.add(job_id)
        if t is not None and word in _STARTED and (job_id not in self.started_status or t < self.started_status[job_id]):
            self.started_status[job_id] = t

    def submit_for(self, job_id: str | None, job_seq: int | None) -> Mapping[str, Any] | None:
        if job_id is not None and job_id in self.submit_by_id:
            return self.submit_by_id[job_id]
        return self.submit_by_seq.get(job_seq) if job_seq is not None else None

    def observe(self, start: float, end: float, serving_id: str | None) -> _Obs:
        """The usable polls with start <= t <= end, and the pieces of time they speak for."""
        end = max(start, end)
        lo, hi = bisect_left(self.poll_times, start), bisect_right(self.poll_times, end)
        # One poll on each side of the window is enough to cut the pieces that reach into it.
        around = [(p.t, _seen(p, serving_id, self.uptime_lag_s)) for p in self.polls[max(0, lo - 1) : hi + 1]]
        inside = self.polls[lo:hi]
        return _Obs(
            start=start,
            end=end,
            seen=tuple((p.t, _seen(p, serving_id, self.uptime_lag_s)) for p in inside),
            rows=tuple((p.t, workerstate.row_of(p.rows, serving_id)) for p in inside),
            pieces=tuple(_pieces(around)),
            n_failed=_count_closed(self.failed_polls, start, end),
            n_unreliable=_count_closed(self.unreliable_polls, start, end),
            max_listed=max((len(p.rows) for p in inside), default=0),
        )

    def usable_inside(self, start: float, end: float) -> list[_Poll]:
        """The usable polls with start < t < end. A poll exactly at either end belongs to neither side."""
        lo, hi = bisect_right(self.poll_times, start), bisect_left(self.poll_times, end)
        return self.polls[lo:hi]

    def usable_from(self, start: float, end: float) -> list[_Poll]:
        """The usable polls with start <= t < end."""
        lo, hi = bisect_left(self.poll_times, start), bisect_left(self.poll_times, end)
        return self.polls[lo:hi]

    def clock_times(self, worker_id: str) -> list[float]:
        """The times of the usable polls that list this worker with a container clock, sorted."""
        times = self._clock_times.get(worker_id)
        if times is None:
            times = [
                p.t for p in self.polls if workerstate.container_time(workerstate.row_of(p.rows, worker_id)) is not None
            ]
            self._clock_times[worker_id] = times
        return times

    def had_clock(self, worker_id: str, since: float, before: float) -> bool:
        """A usable poll with since <= t < before listed this worker with a container clock."""
        times = self.clock_times(worker_id)
        index = bisect_left(times, since)
        return index < len(times) and times[index] < before


def _count_inside(times: Sequence[float], start: float, end: float) -> int:
    """How many of the sorted times lie strictly between start and end."""
    return max(0, bisect_left(times, end) - bisect_right(times, start))


def _count_closed(times: Sequence[float], start: float, end: float) -> int:
    """How many of the sorted times lie in [start, end]."""
    return max(0, bisect_right(times, end) - bisect_left(times, start))


# --- rules 2 and 3: the idle gap -------------------------------------------------------------


@dataclass(frozen=True)
class _Gap:
    """The idle gap before a same-process job, on the worker clock.

    seconds: its length (None when unknown). window: (e, end), from the previous job's in-worker
    end e to this pickup, when either end can be placed. info: what the log says about the
    previous job, for the evidence. previous: that job's facts, when it is in the log.
    """

    seconds: float | None
    source: str | None
    window: tuple[float, float] | None
    info: dict[str, Any]
    previous: _Facts | None


def _gap_since_previous(f: _Facts, run: _Run) -> _Gap:
    """Gap between the end of the process's previous job and this pickup, both on the worker clock.

    The handler's own since_prev_job_end_s is preferred: it measures from the job the process
    really served last, even if that job is missing from the log. Otherwise the previous job of
    the same process in the log gives its end_wall (from its output, or its failure). The window
    is anchored at this pickup when it is known, else at the previous job's end.
    """
    previous = None
    if f.proc_uuid is not None and f.served_before is not None:
        previous = run.by_proc.get(f.proc_uuid, {}).get(f.served_before - 1)
    info = {
        "previous_job_in_log": previous is not None,
        "previous_job_seq": previous.job_seq if previous else None,
        "previous_worker_agrees": (previous.done_worker_id == f.done_worker_id)
        if previous is not None and previous.done_worker_id is not None and f.done_worker_id is not None
        else None,
    }
    previous_end = previous.end_wall if previous is not None else None
    gap = _num(f.job.get("since_prev_job_end_s")) if f.job else None
    source = "output.job.since_prev_job_end_s"
    if gap is None and previous_end is not None and f.pickup_wall is not None:
        gap, source = f.pickup_wall - previous_end, "pickup_wall minus the previous job's end_wall (same proc_uuid)"
    if gap is None:
        return _Gap(None, None, None, info, previous)
    if f.pickup_wall is not None:
        window = (f.pickup_wall - gap, f.pickup_wall)
    elif previous_end is not None:
        window = (previous_end, previous_end + gap)
    else:
        window = None
    return _Gap(gap, source, window, info, previous)


def _previous_pickup(gap: _Gap, e: float) -> tuple[float, str]:
    """Since when a container clock of the serving worker counts for step 2 of window_decision:
    the previous job's pickup_wall, else e (the previous job's end). Starting at e only drops the
    polls made while the previous job ran, so step 2 can decide less, never wrongly."""
    pickup = gap.previous.pickup_wall if gap.previous is not None else None
    if pickup is not None and pickup <= e:
        return pickup, "the previous job's pickup_wall"
    if pickup is not None:
        return e, "the previous job's end (its pickup_wall lies after it)"
    return e, "the previous job's end (its pickup_wall is not in the log)"


@dataclass(frozen=True)
class _WindowPoll:
    """One window poll's decision (workerstate.window_decision) and its evidence entry [AD36]."""

    t: float
    decision: str | None
    late_stop_s: float | None
    entry: dict[str, Any]


@dataclass(frozen=True)
class _Missed:
    """Polls around the scale-down window that could not decide it, for the note.

    early: usable polls in the first idle timeout + tolerance of the gap. failed: window polls
    that failed, throttled: those of them answered 429. unreliable: status-unreliable window polls.
    """

    early: int
    failed: int
    throttled: int
    unreliable: int


@dataclass(frozen=True)
class _GapRead:
    """What the usable worker polls say about the serving worker in one idle gap (rules 2 and 3).

    counts: evidence["gap_polls"]. numbers: the gap details for evidence["numbers"]. verdict:
    KEPT_ALIVE or RESUMED when the window decides, else None, with `reason` the UNLABELLED reason
    (constants.SCALE_DOWN_UNOBSERVED, or constants.STATUS_UNRELIABLE when the window held a
    status-unreliable poll) and counts' `note` saying why.
    """

    counts: dict[str, Any]
    numbers: dict[str, Any]
    verdict: str | None
    reason: str | None


def _read_gap(f: _Facts, run: _Run, gap: _Gap, idle_s: float, tolerance_s: float) -> _GapRead:
    """Rules 2 and 3 for a same-process job whose gap exceeds idle_s + tolerance_s [M1, AD3, AD36].

    Only the window polls speak: the usable polls strictly inside (e + idle + tolerance, pickup).
    Each decides through workerstate.window_decision. The wider numbers describe the whole gap.
    """
    own_reason = constants.SCALE_DOWN_UNOBSERVED
    numbers: dict[str, Any] = {
        "gap_window_wall": None,
        "gap_serving_statuses": [],
        "gap_failed_polls": 0,
        "gap_unreliable_polls": 0,
        "gap_polls_serving_unknown": 0,
        "scale_down_window_wall": None,
        "scale_down_failed_polls": 0,
        "scale_down_throttled_polls": 0,
        "uptime_lag_s": _r(run.uptime_lag_s),
        "prev_pickup_wall": None,
        "prev_pickup_source": None,
    }
    if gap.window is None:
        counts = _gap_counts([], f.submit_wall, unreliable=0, due=None)
        counts["note"] = _undecided_note(
            "the gap cannot be placed on the clock (no pickup_wall and no previous end_wall), so no workers poll "
            "could be read",
            own_reason,
        )
        return _GapRead(counts, numbers, None, own_reason)
    e, end = gap.window
    window_start = e + idle_s + tolerance_s
    due = window_start + constants.CLOCK_SLACK_S
    prev_pickup, prev_source = _previous_pickup(gap, e)
    in_gap = run.usable_inside(e, end)
    in_window = run.usable_inside(window_start, end)
    decided = [_window_poll(poll, f, run, e=e, idle_s=idle_s, due=due, prev_pickup=prev_pickup) for poll in in_window]
    unreliable = _count_inside(run.unreliable_polls, window_start, end)
    failed = _count_inside(run.failed_polls, window_start, end)
    throttled = _count_inside(run.throttled_polls, window_start, end)
    gap_states = [_state(p.rows, f.serving_id) for p in in_gap]
    numbers.update(
        gap_window_wall=[_r(e), _r(end)],
        gap_serving_statuses=_collapsed(gap_states),
        gap_failed_polls=_count_inside(run.failed_polls, e, end),
        gap_unreliable_polls=_count_inside(run.unreliable_polls, e, end),
        gap_polls_serving_unknown=sum(1 for state in gap_states if state == SERVING_UNKNOWN),
        scale_down_window_wall=[_r(window_start), _r(end)],
        scale_down_failed_polls=failed,
        scale_down_throttled_polls=throttled,
        prev_pickup_wall=_r(prev_pickup),
        prev_pickup_source=prev_source,
    )
    counts = _gap_counts(decided, f.submit_wall, unreliable=unreliable, due=due)
    if counts["scaled_down"]:
        return _GapRead(counts, numbers, RESUMED, None)
    if counts["before_submit"]:
        return _GapRead(counts, numbers, KEPT_ALIVE, None)
    reason = constants.STATUS_UNRELIABLE if unreliable else own_reason
    missed = _Missed(early=len(in_gap) - len(in_window), failed=failed, throttled=throttled, unreliable=unreliable)
    counts["note"] = _undecided_note(_why_undecided(f, counts, missed), reason)
    return _GapRead(counts, numbers, None, reason)


def _window_poll(
    poll: _Poll, f: _Facts, run: _Run, *, e: float, idle_s: float, due: float, prev_pickup: float
) -> _WindowPoll:
    """What one window poll decides for the serving worker's row [AD3, AD36].

    `row` is None when the worker is not listed (absent, or an empty list). A poll exactly at the
    submit may still decide kept alive, but only a poll before the submit counts for KEPT_ALIVE.
    With the submit time unknown, every poll counts as after the submit: none can decide kept
    alive, and scaled down still stands. An unknown serving worker never decides."""
    row = workerstate.row_of(poll.rows, f.serving_id)
    decision: str | None = None
    late: float | None = None
    if f.serving_id is not None:
        decision, late = workerstate.window_decision(
            row,
            poll.t,
            due_stop=due,
            prev_end_plus_idle=e + idle_s,
            had_clock_since_prev_pickup=run.had_clock(f.serving_id, prev_pickup, poll.t),
            lag_s=run.uptime_lag_s,
            after_submit=f.submit_wall is None or poll.t > f.submit_wall,
        )
    ct = workerstate.container_time(row)
    entry = {
        "t_recv": _r(poll.t),
        "decision": decision,
        "status": workerstate.status_of(row),
        "clock_age_s": _r(poll.t - ct) if ct is not None else None,
        "ct_minus_e_s": _r(ct - e) if ct is not None else None,
        "late_stop_s": _r(late),
    }
    return _WindowPoll(poll.t, decision, late, entry)


def _gap_counts(
    decided: Sequence[_WindowPoll], submit_wall: float | None, *, unreliable: int, due: float | None
) -> dict[str, Any]:
    """evidence["gap_polls"] without its note: the window polls' decisions, counted [AD3].

    before_submit counts the polls before the client submit that decide kept alive (None when the
    submit time is unknown); late_stop_s is the largest late stop any of them recorded."""
    kept = sum(1 for d in decided if d.decision == workerstate.DECISION_KEPT_ALIVE)
    scaled = sum(1 for d in decided if d.decision == workerstate.DECISION_SCALED_DOWN)
    before = None
    if submit_wall is not None:
        before = sum(1 for d in decided if d.decision == workerstate.DECISION_KEPT_ALIVE and d.t < submit_wall)
    lates = [d.late_stop_s for d in decided if d.late_stop_s is not None]
    return {
        "n": len(decided),
        "kept_alive": kept,
        "scaled_down": scaled,
        "neither": len(decided) - kept - scaled,
        "before_submit": before,
        "unreliable": unreliable,
        "note": None,
        "due_stop_wall": _r(due),
        "late_stop_s": _r(max(lates)) if lates else None,
        "decisions": [d.entry for d in decided],
    }


def _why_undecided(f: _Facts, counts: Mapping[str, Any], missed: _Missed) -> str:
    """Why the window decides neither rule: the human-readable half of evidence["gap_polls"]["note"]."""
    if f.serving_id is None:
        return (
            "the serving worker id is unknown (no job_done.worker_id and no worker_id from the handler), so none of "
            f"the {counts['n']} window polls decides"
        )
    if counts["n"] == 0:
        why = "no usable workers poll fell strictly inside the scale-down window"
        tries = []
        if missed.failed:
            throttled = f", {missed.throttled} of them throttled (429)" if missed.throttled else ""
            tries.append(f"{missed.failed} failed{throttled}")
        if missed.unreliable:
            tries.append(f"{missed.unreliable} status-unreliable")
        if tries:
            why += f" ({'; '.join(tries)})"
        if missed.early:
            why += (
                f"; polls in the first idle timeout + tolerance of the gap ({missed.early} usable) decide nothing, "
                "because a worker that scales down on time still runs there"
            )
        return why
    if counts["kept_alive"]:
        why = (
            f"{counts['kept_alive']} of the {counts['n']} window polls decide kept alive, but none comes before this "
            "job's submit (a poll exactly at the submit does not count)"
        )
    elif f.submit_wall is None:
        why = (
            f"none of the {counts['n']} window polls decides scaled down, and this job's submit time is unknown, so "
            "none can decide kept alive (after the submit a resumed worker wakes for the job)"
        )
    else:
        why = (
            f"none of the {counts['n']} window polls decides (the serving worker listed IDLE or in a status outside "
            "the known set without a container clock, a fresh clock no later than the due stop, or a kept-alive "
            "reading after this job's submit, when a resumed worker wakes for the job)"
        )
    if missed.unreliable:
        why += f"; {missed.unreliable} status-unreliable polls in the window decide nothing"
    return why


def _undecided_note(why: str, reason: str) -> str:
    return f"{why}; the polls decide neither KEPT_ALIVE nor RESUMED ({reason})"


def _collapsed(states: Iterable[str]) -> list[str]:
    """States in poll order with repeats collapsed: e.g. RUNNING, IDLE, RUNNING."""
    out: list[str] = []
    for state in states:
        if not out or out[-1] != state:
            out.append(state)
    return out


# --- the rules -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Decision:
    """The label, the numbers behind it, and evidence["gap_polls"] (same-process jobs past the
    tolerance only: KEPT_ALIVE, RESUMED, or UNLABELLED because the window decided neither)."""

    label: str
    numbers: dict[str, Any]
    reason: str | None
    checks: list[dict[str, Any]]
    gap_polls: dict[str, Any] | None = None


class _Walk:
    """Records each rule tried, in order, so the evidence shows why earlier rules did not match."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def no(self, label: str, **numbers: Any) -> None:
        self.checks.append({"rule": RULE_NUMBER[label], "label": label, "result": "no", **numbers})

    def match(self, label: str, numbers: dict[str, Any], gap_polls: dict[str, Any] | None = None) -> _Decision:
        self.checks.append({"rule": RULE_NUMBER[label], "label": label, "result": "match"})
        return _Decision(label, numbers, None, self.checks, gap_polls)

    def stuck(self, label: str, reason: str, detail: Mapping[str, Any] | None = None, **numbers: Any) -> _Decision:
        """The rule for `label` cannot be evaluated, so no later rule may be trusted. `detail`
        joins the check entry; `numbers` become the decision's numbers."""
        check = {"rule": RULE_NUMBER[label], "label": label, "result": "not evaluable", "reason": reason}
        check.update(detail or {})
        self.checks.append(check)
        return _Decision(UNLABELLED, numbers, reason, self.checks)

    def undecided(self, numbers: dict[str, Any], gap_polls: dict[str, Any], reason: str) -> _Decision:
        """The scale-down window decides neither rule 2 nor rule 3.

        Rule 2 is the one that cannot be evaluated: the polls show neither that the worker kept
        running nor that it scaled down, so the walk stops there. The reason is
        constants.SCALE_DOWN_UNOBSERVED, or constants.STATUS_UNRELIABLE when the window held a
        status-unreliable poll [M2]; then the check keeps the rule's own reason as rule_reason.
        """
        check = {"rule": RULE_NUMBER[KEPT_ALIVE], "label": KEPT_ALIVE, "result": "not evaluable", "reason": reason,
                 "note": gap_polls.get("note")}
        if reason != constants.SCALE_DOWN_UNOBSERVED:
            check["rule_reason"] = constants.SCALE_DOWN_UNOBSERVED
        self.checks.append(check)
        return _Decision(UNLABELLED, numbers, reason, self.checks, gap_polls)


def _classify(f: _Facts, run: _Run, obs: _Obs | None, idle_s: float, tolerance_s: float) -> _Decision:
    walk = _Walk()
    if f.pickup_evidence is None:
        # M9: checked first. Without a pickup no rule has a process or a window to read.
        why = (
            "no output.job.pickup_wall, no failure.pickup_wall and no status event showing IN_PROGRESS or RUNNING: "
            "no worker took the job (delay_ms is not used)"
        )
        return walk.stuck(WARM, constants.NO_PICKUP, detail={"why": why}, statuses_seen=list(f.statuses_seen))
    if f.proc is None:
        suffix = f" (job status {f.status})" if f.status else ""
        return walk.stuck(WARM, "output.proc missing, and no failure or error object carries proc_uuid" + suffix)
    if f.served_before is None:
        where = "output.job" if f.facts_source == "output" else f.facts_source
        return walk.stuck(WARM, f"{where}.jobs_served_before missing")
    if f.served_before >= 1:
        return _old_process(f, run, walk, idle_s, tolerance_s)
    for label in (WARM, KEPT_ALIVE, RESUMED):
        walk.no(label, why="new process (jobs_served_before == 0)")
    return _new_process(f, obs, walk, tolerance_s)


def _old_process(f: _Facts, run: _Run, walk: _Walk, idle_s: float, tolerance_s: float) -> _Decision:
    """Rules 1 to 3: the process had already served a job, so the gap decides WARM, and past the
    tolerance the window polls decide KEPT_ALIVE, RESUMED or neither."""
    limit_s = idle_s + tolerance_s
    gap = _gap_since_previous(f, run)
    numbers = {
        "jobs_served_before": f.served_before,
        "gap_s": _r(gap.seconds),
        "gap_source": gap.source,
        "limit_s": _r(limit_s),
        **gap.info,
    }
    if gap.seconds is None:
        return walk.stuck(WARM, "gap since the process's previous job is unknown", **numbers)
    if gap.seconds <= limit_s:
        # PROTOCOL 3.6 "proven warm": the previous job's process is in the log and the
        # platform workerId agrees with it.
        numbers["proven_warm"] = bool(gap.info["previous_job_in_log"] and gap.info["previous_worker_agrees"])
        return walk.match(WARM, numbers)
    walk.no(WARM, gap_s=_r(gap.seconds), limit_s=_r(limit_s))
    read = _read_gap(f, run, gap, idle_s, tolerance_s)
    numbers.update(read.numbers)
    counts = read.counts
    if read.verdict == KEPT_ALIVE:
        return walk.match(KEPT_ALIVE, numbers, counts)
    if read.verdict == RESUMED:
        why = f"{counts['scaled_down']} of {counts['n']} window polls decide scaled down"
        walk.no(KEPT_ALIVE, why=why, n=counts["n"], kept_alive=counts["kept_alive"],
                scaled_down=counts["scaled_down"], before_submit=counts["before_submit"])
        return walk.match(RESUMED, numbers, counts)
    return walk.undecided(numbers, counts, read.reason or constants.SCALE_DOWN_UNOBSERVED)


def _new_process(f: _Facts, obs: _Obs | None, walk: _Walk, tolerance_s: float) -> _Decision:
    """Rules 4 to 7 for a process whose first job this is."""
    if f.submit_wall is None:
        return walk.stuck(PRE_STARTED, "submit event missing")
    if f.proc_start_wall is None:
        if f.facts_source == "output":
            return walk.stuck(PRE_STARTED, "output.proc.proc_start_wall missing")
        return walk.stuck(PRE_STARTED, f"process start unknown: the facts come from {f.facts_source}, which has no proc_start_wall")
    lead = f.submit_wall - f.proc_start_wall
    timing = {
        "submit_wall": _r(f.submit_wall),
        "proc_start_wall": _r(f.proc_start_wall),
        "lead_s": _r(lead),
        "tolerance_s": _r(tolerance_s),
    }
    if lead > tolerance_s:
        return walk.match(PRE_STARTED, timing)
    walk.no(PRE_STARTED, lead_s=_r(lead), tolerance_s=_r(tolerance_s))

    # The negative evidence of rules 5 to 7 comes first: COLD_PULL is never assigned without it [M3].
    unreliable = obs.n_unreliable if obs is not None else 0
    if f.serving_id is None:
        why = "serving worker id missing (job_done.worker_id and the handler's worker_id)"
        return _lacking(walk, why, unreliable, **timing)
    if obs is None:
        return walk.stuck(COLD_PULL, "no window between submit and pickup", **timing)
    problem = _coverage_problem(obs)
    if problem is not None:
        return _lacking(walk, problem, unreliable, **timing, **_coverage(obs))

    matched, pull = _pull_check(obs, f.proc_start_wall)
    if matched:
        return walk.match(COLD_PULL, {**timing, **pull})
    walk.no(COLD_PULL, **{key: pull[key] for key in _PULL_NO_KEYS})

    unhealthy = obs.times("UNHEALTHY")
    restart = obs.restart(f.submit_wall, tolerance_s)
    if unhealthy or restart:
        return walk.match(
            UNHEALTHY_RESTART,
            {
                **timing,
                "unhealthy_polls": len(unhealthy),
                "first_unhealthy_wall": _r(unhealthy[0]) if unhealthy else None,
                "restart": restart,
            },
        )
    walk.no(UNHEALTHY_RESTART, unhealthy_polls=0, restart=None)
    return walk.match(COLD_CACHED, {**timing, **_coverage(obs), "serving_statuses": obs.sequence()})


def _lacking(walk: _Walk, reason: str, unreliable: int, **numbers: Any) -> _Decision:
    """Rules 5 to 7 lack their negative evidence [M3]. When the submit-to-pickup window held a
    status-unreliable poll, the reason is constants.STATUS_UNRELIABLE [M2], and the check keeps the
    rule's own reason, so nothing is lost."""
    if unreliable:
        detail = {"rule_reason": reason, "status_unreliable_polls": unreliable}
        return walk.stuck(COLD_PULL, constants.STATUS_UNRELIABLE, detail=detail, **numbers)
    return walk.stuck(COLD_PULL, reason, **numbers)


# The keys of _pull_check's numbers that the "no" check of rule 5 repeats.
_PULL_NO_KEYS = ("initializing_run_s", "initializing_run_polls", "proc_start_minus_last_s", "threshold_s", "min_polls",
                 "max_lead_s", "why")


def _pull_check(obs: _Obs, proc_start: float) -> tuple[bool, dict[str, Any]]:
    """Rule 5, COLD_PULL [M3, AD4, AD40]: (matched, numbers).

    A stretch proves a pull when it has at least COLD_PULL_MIN_POLLS polls spanning at least
    COLD_PULL_INITIALIZING_S, all at or after the submit (the window starts there) and at or before
    the process start - CLOCK_SLACK_S (the worker clock is compared with the client clock), and its
    last poll lies at most MAX_POLL_GAP_S before the process start. INITIALIZING after that cut is
    a boot, not a pull; a stretch that ends long before the process start is a parked row's flap,
    not the pull this process waited for. The numbers show the latest stretch that proves a pull,
    else the longest stretch and why it does not."""
    latest = proc_start - constants.CLOCK_SLACK_S
    stretches = _initializing_stretches(obs.seen, latest)
    proving = [s for s in stretches if not _pull_gaps(s, proc_start)]
    chosen = proving[-1] if proving else max(stretches, key=lambda s: (s.span_s, s.last_t), default=None)
    numbers: dict[str, Any] = {
        "initializing_polls": len(obs.times("INITIALIZING")),
        "initializing_run_s": _r(chosen.span_s) if chosen else 0.0,
        "initializing_run_polls": chosen.polls if chosen else 0,
        "initializing_run_from_wall": _r(chosen.first_t) if chosen else None,
        "initializing_run_to_wall": _r(chosen.last_t) if chosen else None,
        "proc_start_minus_last_s": _r(proc_start - chosen.last_t) if chosen else None,
        "latest_poll_wall": _r(latest),
        "threshold_s": constants.COLD_PULL_INITIALIZING_S,
        "min_polls": constants.COLD_PULL_MIN_POLLS,
        "max_lead_s": constants.MAX_POLL_GAP_S,
    }
    if proving:
        return True, numbers
    if chosen is None:
        numbers["why"] = (
            "no usable poll listed the serving worker INITIALIZING from the submit to the process start - "
            f"CLOCK_SLACK_S ({constants.CLOCK_SLACK_S:g} s)"
        )
    else:
        numbers["why"] = "the longest INITIALIZING stretch " + "; ".join(_pull_gaps(chosen, proc_start))
    return False, numbers


def _pull_gaps(stretch: _Stretch, proc_start: float) -> list[str]:
    """What an INITIALIZING stretch lacks to prove a pull under rule 5; empty when it proves one."""
    gaps = []
    if stretch.polls < constants.COLD_PULL_MIN_POLLS:
        gaps.append(f"has {stretch.polls} polls, fewer than COLD_PULL_MIN_POLLS ({constants.COLD_PULL_MIN_POLLS})")
    if stretch.span_s < constants.COLD_PULL_INITIALIZING_S:
        threshold = constants.COLD_PULL_INITIALIZING_S
        gaps.append(f"spans {stretch.span_s:.3f} s, less than COLD_PULL_INITIALIZING_S ({threshold:g} s)")
    lead = proc_start - stretch.last_t
    if lead > constants.MAX_POLL_GAP_S:
        limit = constants.MAX_POLL_GAP_S
        gaps.append(f"ends {lead:.3f} s before the process start, more than MAX_POLL_GAP_S ({limit:g} s)")
    return gaps


def _coverage(obs: _Obs) -> dict[str, Any]:
    return {
        "polls_ok": len(obs.seen),
        "polls_unreliable": obs.n_unreliable,
        "max_poll_gap_s": _r(obs.max_gap_s),
        "serving_seen": obs.serving_seen,
    }


def _coverage_problem(obs: _Obs) -> str | None:
    """Why the polls cannot rule out an INITIALIZING or UNHEALTHY serving worker, if they cannot
    (the negative evidence of rules 5 to 7)."""
    if not obs.seen:
        return "no usable workers poll between submit and pickup"
    if not obs.serving_seen:
        return "serving worker never listed between submit and pickup"
    if obs.max_gap_s > constants.MAX_POLL_GAP_S:
        return f"workers polls leave more than {constants.MAX_POLL_GAP_S:g} s unobserved between submit and pickup"
    return None


# --- waits and modifiers -------------------------------------------------------------------


def _unexplained_until(f: _Facts) -> tuple[float | None, str | None]:
    """Where unexplained time stops counting: the process start. A process that had already
    served a job started before this submit, so its window is empty even without a start time."""
    if f.proc_start_wall is not None:
        return f.proc_start_wall, "process start"
    if f.served_before is not None and f.served_before >= 1 and f.submit_wall is not None:
        return f.submit_wall, "submit (the process had served a job, so it started earlier)"
    return None, None


def _pre_start_end(f: _Facts) -> float | None:
    """Where pre-start time stops counting [M4]: the process start of a new process, the pickup
    of a process that had served a job; None (pre_start_s stays zero) when that time is unknown."""
    if f.served_before is not None and f.served_before >= 1:
        return f.window_end
    if f.served_before == 0:
        return f.proc_start_wall
    return None


def _zero() -> dict[str, float]:
    return {"lo": 0.0, "mid": 0.0, "hi": 0.0}


def _waits(obs: _Obs | None, until: float | None, pre_start_end: float | None) -> dict[str, Any]:
    """evidence["waits"] in the ARCHITECTURE shape. Without a window every value is zero and
    `window` is null; without a process start unexplained_s stays zero (see the modifier check),
    and pre_start_s stays zero when its end is unknown."""
    if obs is None:
        return {"window": None, **{kind: _zero() for kind in WAIT_KINDS}, "unobserved_s": 0.0, "polls": 0}
    out: dict[str, Any] = {"window": [_r(obs.start), _r(obs.end)]}
    stops = {"unexplained_s": until, "pre_start_s": pre_start_end}
    for kind in WAIT_KINDS:
        stop: float | None = obs.end
        if kind in stops:
            limit = stops[kind]
            stop = None if limit is None else min(obs.end, limit)
        out[kind] = _zero() if stop is None else _bounded(obs.pieces, obs.start, stop, _WAIT_PREDICATES[kind])
    out["unobserved_s"] = _r(_unobserved_s(obs.pieces, obs.start, obs.end))
    out["polls"] = len(obs.seen)
    return out


def _not_evaluable(f: _Facts, obs: _Obs | None) -> str | None:
    if obs is None:
        return "submit time or window end unknown"
    if f.serving_id is None:
        return "serving worker id unknown, so every poll is unobserved"
    return None


def _capacity_check(f: _Facts, obs: _Obs | None, waits: Mapping[str, Any]) -> dict[str, Any]:
    """CAPACITY_WAIT needs a window only: with the serving id unknown, empty-list polls still
    prove capacity wait (no worker existed), so a censored start can carry the modifier."""
    base = {"threshold_s": constants.CAPACITY_WAIT_S, "basis": "waits.capacity_s.lo"}
    if obs is None:
        return {"fired": False, "evaluated": False, "reason": "submit time or window end unknown", **base}
    lo = waits["capacity_s"]["lo"]
    out = {"fired": lo > constants.CAPACITY_WAIT_S, "evaluated": True, "lo_s": lo, **base}
    if f.serving_id is None:
        out["note"] = "serving worker id unknown: only polls with an empty worker list count"
    return out


def _unexplained_check(
    f: _Facts, obs: _Obs | None, waits: Mapping[str, Any], until: float | None, until_source: str | None
) -> dict[str, Any]:
    base = {"threshold_s": constants.UNEXPLAINED_DELAY_S, "basis": "waits.unexplained_s.lo (up to the process start)"}
    reason = _not_evaluable(f, obs) or (None if until is not None else "process start unknown")
    if reason is not None:
        return {"fired": False, "evaluated": False, "reason": reason, **base}
    lo = waits["unexplained_s"]["lo"]
    return {
        "fired": lo > constants.UNEXPLAINED_DELAY_S,
        "evaluated": True,
        "lo_s": lo,
        "until_wall": _r(until),
        "until": until_source,
        **base,
    }


# --- assembling one label --------------------------------------------------------------------


def _label_job(f: _Facts, run: _Run, idle_s: float, tolerance_s: float) -> JobLabel:
    rules_obs = waits_obs = None
    if f.submit_wall is not None and f.window_end is not None:
        rules_obs = run.observe(f.submit_wall, f.window_end, f.serving_id)
    if f.submit_wall is not None and f.waits_end is not None:
        waits_obs = rules_obs if f.waits_end == f.window_end else run.observe(f.submit_wall, f.waits_end, f.serving_id)
    decision = _classify(f, run, rules_obs, idle_s, tolerance_s)
    until, until_source = _unexplained_until(f)
    waits = _waits(waits_obs, until, _pre_start_end(f))
    checks = {
        CAPACITY_WAIT: _capacity_check(f, waits_obs, waits),
        UNEXPLAINED_DELAY: _unexplained_check(f, waits_obs, waits, until, until_source),
    }
    modifiers = [name for name in MODIFIERS if checks[name]["fired"]]
    evidence = {
        "rule": RULE_NUMBER[decision.label],
        "rule_text": RULE_TEXT[decision.label],
        "numbers": decision.numbers,
        "reason": decision.reason,
        "checks": decision.checks,
        "identity": _identity(f),
        "times": _times(f),
        "polls": _poll_summary(rules_obs, run),
        "container": _container(f, run),
        # Only a same-process job past the tolerance has a gap to read: KEPT_ALIVE, RESUMED, or
        # UNLABELLED because the window decided neither (its gap_polls carries a note).
        "gap_polls": decision.gap_polls,
        "waits": waits,
        "modifiers": checks,
    }
    return JobLabel(job_seq=f.job_seq, job_id=f.job_id, label=decision.label, modifiers=modifiers, evidence=evidence)


def _identity(f: _Facts) -> dict[str, Any]:
    proc_worker = _str(f.proc.get("worker_id")) if f.proc else None
    agrees = proc_worker == f.done_worker_id if proc_worker is not None and f.done_worker_id is not None else None
    mismatch = f.pickup_identity_mismatch
    return {
        "proc_uuid": f.proc_uuid,
        "jobs_served_before": f.served_before,
        "jobs_served_before_source": f.served_before_source,
        "facts_source": f.facts_source,
        "serving_worker_id": f.serving_id,
        "serving_worker_source": f.serving_source,
        "worker_id_agrees": agrees,
        "job_status": f.status,
        "failure_type": f.failure_type,
        "role": _str(f.submit.get("role")) if f.submit else None,
        "episode": _int(f.submit.get("episode")) if f.submit else None,
        "output_schema": _str(f.output.get("schema")) if f.output else None,
        "pickup_evidence": f.pickup_evidence,
        "pickup_identity_mismatch": list(mismatch) if mismatch is not None else None,
    }


def _container_started(row: Mapping[str, Any], started: float, f: _Facts) -> bool:
    """[AD146, AD161] Whether a row's startedAt may be the start of the serving container's current
    run. A row listed INITIALIZING shows a pull's start, and a parked row (listed IDLE or THROTTLED
    without a container clock) keeps the startedAt of its last run (E1), so on those rows the value
    must also fit this start: at or after the in-worker process start minus CLOCK_SLACK_S for a new
    process, at or after the submit minus CLOCK_SLACK_S for a process that had served a job (its
    resume follows the submit)."""
    status = workerstate.status_of(row)
    parked = status in ("IDLE", "THROTTLED") and workerstate.container_time(row) is None
    if status != "INITIALIZING" and not parked:
        return True
    earliest = f.submit_wall if (f.served_before or 0) >= 1 else f.proc_start_wall
    return earliest is not None and started >= earliest - constants.CLOCK_SLACK_S


def _times(f: _Facts) -> dict[str, Any]:
    residual = None
    if f.pickup_wall is not None and f.submit_wall is not None and f.delay_ms is not None:
        residual = f.pickup_wall - (f.submit_wall + f.delay_ms / 1000.0)
    lead = f.proc_start_wall - f.submit_wall if f.proc_start_wall is not None and f.submit_wall is not None else None
    return {
        "submit_wall": _r(f.submit_wall),
        "pickup_wall": _r(f.pickup_wall),
        "window_end_wall": _r(f.window_end),
        "window_end_source": f.window_end_source,
        "waits_end_wall": _r(f.waits_end),
        "waits_end_source": f.waits_end_source,
        "proc_start_wall": _r(f.proc_start_wall),
        "proc_start_minus_submit_s": _r(lead),
        "delay_ms_reported": f.delay_ms,
        "clock_residual_s": _r(residual),
    }


def _poll_summary(obs: _Obs | None, run: _Run) -> dict[str, Any]:
    """The usable polls between submit and pickup, summarised; n_unreliable counts the
    status-unreliable ones there [M2], which every rule treats as failed polls."""
    if obs is None:
        return {"evaluated": False}
    run_s, _, run_polls = obs.initializing_run()
    return {
        "evaluated": True,
        "n_ok": len(obs.seen),
        "n_failed": obs.n_failed,
        "n_unreliable": obs.n_unreliable,
        "max_gap_s": _r(obs.max_gap_s),
        "serving_seen": obs.serving_seen,
        "serving_statuses": obs.sequence(),
        "flapping": obs.flapping(),
        "max_listed": obs.max_listed,
        "initializing_run_s": _r(run_s),
        "initializing_run_polls": run_polls,
        "workers_max": run.workers_max,
        "uptime_lag_s": _r(run.uptime_lag_s),
    }


def _container(f: _Facts, run: _Run) -> dict[str, Any]:
    """evidence["container"]: the serving worker's last parsed startedAt in a usable poll from the
    submit to before pickup, how many of those polls showed its container clock, and the last one
    that did. Definition (a) of the billed start measures from that startedAt. Polls before the
    submit are left out: the same worker id may show the startedAt of an earlier worker run.

    [AD146] A pulling row shows startedAt from the pull's start, which the container start resets,
    and a parked row keeps the startedAt of its last run, so from a row listed INITIALIZING, or
    IDLE or THROTTLED without a container clock, a startedAt is taken only when it fits this start
    (_container_started) [AD161].
    Without such a value started_at_wall stays None and (a) falls back to delayTime minus the
    pre-start time (costmodel.billed_start_a)."""
    out: dict[str, Any] = {"started_at_wall": None, "clock_polls": 0, "last_clock_poll_wall": None}
    if f.submit_wall is None or f.window_end is None or f.serving_id is None:
        return out
    for poll in run.usable_from(f.submit_wall, f.window_end):
        row = workerstate.row_of(poll.rows, f.serving_id)
        if row is None:
            continue
        started = workerstate.parse_started_at(row.get("startedAt"))
        if started is not None and _container_started(row, started, f):
            out["started_at_wall"] = _r(started)
        if workerstate.container_time(row) is not None:
            out["clock_polls"] += 1
            out["last_clock_poll_wall"] = _r(poll.t)
    return out

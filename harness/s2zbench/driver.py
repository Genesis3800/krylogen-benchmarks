"""The command-line driver: the one entry point that can spend money (ARCHITECTURE.md v0.5, "driver.py").

Why it is shaped this way:

- Keyed commands (preflight, run, teardown, bills, status --live) hold a RunPod key that can do
  anything on the account, so they run only through the launcher bin/s2zb and refuse to start
  unless gates.check_process passes (H4): the pinned interpreter in isolated mode, an empty
  environment, the stock import machinery and nothing loaded from outside the standard library
  and s2zbench. The facts come from an injectable Runtime, so tests exercise every refusal.
- Offline commands never read a key. analysis, figures, labeller and reconcile are imported inside
  them only, so a keyed process never loads them, with one exception: `run` imports analysis for
  its closing summary (this run's throttled_advancing entries), after its teardown and wrap-up,
  best effort [AD84].
- Every request goes through api.RunPodClient and guards.Guard: the deny-list, the run's allow-list
  in its state file, the body policies and the live-name check before every PATCH or DELETE. The
  driver adds nothing that could widen them; its ReadOnlyGuard only narrows.
- `run` follows ARCHITECTURE's run sequence step by step (the comments name the steps): the
  offline gates before any key, the run lock and the signal handlers before the key, preflight
  with no mutation, the typed confirmation before anything is written, the planned state before
  the ledger records the run, and teardown in `finally`, on any stop and on a signal.
- All waiting and sleep detection go through the injected clock, so the same run loop runs in
  real time against RunPod and instantly under clock.FakeClock against a scripted transport.
- No mutation is retried blindly. A lost create is resolved by re-listing the exact name; a lost
  /run answer makes the job's fate unknown and stops the run; a teardown is a loop of "re-read,
  then do the next missing step" whose DELETEs are recorded in the state file before they are
  sent (delete_sent), so a 404 proves a deletion only for an id this run sent a DELETE to.
- One rate rule (costmodel.pool_rates) prices run_start, the projection, every admit check and the
  spend guard, so the bound that stops a run is the one preflight approved.
- Polls the run can skip (workers, /status) may sleep at most POLL_MAX_SLEEP_S inside the client:
  a throttled poll is skipped and logged, never waited out, so it cannot stretch a gap or hide a
  job's end while the stop rules wait. Slow worker polls are drawn at random around their mean
  (seeded per run), so the cadence cannot lock onto a periodic flap of parked rows [AD61].

Exit codes: 0 success; 1 a check failed, a run stopped or errored, teardown is incomplete, or a
bill alarm fired; 2 refused before anything ran (usage, configuration, process checks, approval).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from s2zbench import __version__, api, bodies, config, constants, costmodel, gates, guards, jsonl, keys, payload
from s2zbench import sanitize
from s2zbench import clock as clockmod
from s2zbench import workerstate
from s2zbench.jsonl import JsonlLog, read_jsonl

EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2

# Keyed commands, and plan, run only through the launcher [H4, AD23]; follow-up command lines name it.
LAUNCHER = "bin/s2zb"
KEYED_COMMAND_LINE = LAUNCHER

TERMINAL_JOB_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"})
# A /status answer showing one of these means a worker picked the job up [M9].
PICKED_UP_STATUSES = frozenset({"IN_PROGRESS", "RUNNING"})
WORKER_FIELDS = ("id", "status", "gpuTypeId", "dataCenterId", "startedAt", "uptimeSeconds", "isStale", "version")
WORKERS_MAX = 1  # every bench endpoint has workers.max 1 (PROTOCOL 4)

# ARCHITECTURE v0.5 "All deviation kinds": the driver writes these, except the four that
# SpendGuard.take_deviations queues (GUARD_DEVIATION_KINDS).
DEVIATION_KINDS = constants.DEVIATION_KINDS
GUARD_DEVIATION_KINDS = frozenset({"gpu_outside_allowed", "gpu_unreported", constants.STATUS_UNRELIABLE,
                                   "billing_rows_over_max"})

# endpoint_created.response_form: the endpoint object (a 201, or the GET after a re-list adoption),
# or the re-list row {id, name, workers} when that GET kept failing, answered 404 or answered
# another id.
RESPONSE_OBJECT, RESPONSE_LIST_ROW = "object", "list_row"

# Worker and /status polls (run phase and teardown drain) may sleep this long inside the client at
# most, so a throttled poll is skipped (a `throttled` event) instead of stretching a gap. Mutations,
# the verify read and the teardown reads keep the client's own max_sleep_s.
POLL_MAX_SLEEP_S = 2.0

# PROTOCOL 6 (Failures): after a CUDA fault or CUDA OOM the handler answers, then exits after
# constants.CUDA_FAULT_EXIT_DELAY_S; a job reaching it meanwhile gets process_faulted. The next
# submit after any of the three waits that delay plus CUDA_FAULT_PAUSE_MARGIN_S, so it reaches a
# new process instead of the exiting one [HD1].
CUDA_FAULT_TYPES = frozenset({"cuda_fault", "cuda_oom"})
PAUSE_FAILURE_TYPES = CUDA_FAULT_TYPES | constants.STREAK_EXEMPT_FAILURE_TYPES
CUDA_FAULT_EXIT_DELAY_S = constants.CUDA_FAULT_EXIT_DELAY_S
CUDA_FAULT_PAUSE_S = CUDA_FAULT_EXIT_DELAY_S + constants.CUDA_FAULT_PAUSE_MARGIN_S

THROTTLE_STOP_S = constants.THROTTLE_STOP_S  # worker polls blocked longer than this stop the run [S13]
STATUS_LOG_EVERY_S = 30.0  # ARCHITECTURE events: a status event at least every 30 s
CREATE_SETTLE_S = 30.0  # a create applied late can still appear: "absent" needs two empty re-lists
RELIST_TRIES = 4
TEARDOWN_ATTEMPTS = constants.TEARDOWN_ATTEMPTS
TEARDOWN_RETRY_S = constants.TEARDOWN_RETRY_S  # the spaced waits between teardown attempts [T2]
AWAIT_404_TRIES = 5  # T5: GETs after a DELETE, DELETE_POLL_S apart, until an API 404
DELETE_POLL_S = 2.0
DRAIN_POLL_S = 5.0
RETRY_WAIT_S = 5.0
THROTTLE_WAIT_CAP_S = constants.THROTTLE_WAIT_CAP_S  # the longest single wait the driver accepts
STATUS_404_LIMIT = constants.STATUS_404_LIMIT  # consecutive /status 404s that decide a job's fate
CREATE_THROTTLE_TRIES = 3
# [AD121] status_lost needs at least this much monotonic time of failed /status reads after the
# last host sleep detected while the job was open: the wall time of a sleep is not an outage.
STATUS_LOST_AFTER_WAKE_S = 30.0
SUBMIT_THROTTLE_TRIES = 3
VERIFY_READ_TRIES = 4  # run step 13: the read-back, retried 3 times after 5, 10 and 20 s
VERIFY_RETRY_S = (5.0, 10.0, 20.0)
ADOPT_READ_TRIES = 3  # the GET after a re-list adoption, for endpoint_created
HISTORY_WINDOW_S = 48 * 3600.0  # PROTOCOL 5.2: hourly bills of earlier bench endpoints, last 48 h
BILL_LEAD_S = 3600.0  # ARCHITECTURE bills: from 1 h before the run to now
# [AD82] A bill read made while the account identity does not match is stored for the record in
# this subfolder of <data>/bills/<account>/ (same file name, same document plus "identity_ok":
# false), one level below the <data>/bills/*/*.json that every counting reader globs, and it counts
# for nothing: no ledger record, no preview gate, no settling, no waiver, no commitment change.
IDENTITY_MISMATCH_DIR = "identity_mismatch"
# [AD104] simulate reads each run's bills this long after d + BILL_SETTLE_S (and after its +24 h
# time), so a backward wall step during the read cannot make it look early and shut the preview
# gate. `bills` itself is unchanged.
SIMULATE_READ_MARGIN_S = 60.0
# [AD84] The closing summary's one line of advice after this run's throttled_advancing entries.
THROTTLED_ADVANCING_ADVICE = ("a worker listed THROTTLED kept its clock advancing: read this run's bill before the "
                              "next run")
SIM_PRIVATE = Path("tests") / "fixtures" / "sim_private.toml"
DUMMY_KEY = "SIMULATED-KEY-not-a-real-runpod-key-0000"

# The stop details that make a stop a listed re-attempt cause (PROTOCOL 5.9; constants'
# REATTEMPT_STOP_REASONS comment): `error` only for a lost /run answer [AD76], `create_unknown`
# only when the create was proven absent [AD46]. Both are matched by the detail's end.
LOST_RUN_ANSWER = "the /run answer was lost"
NOTHING_CREATED = "nothing was created"

# AD25: the analysis files whose change after the confirmatory freeze the report lists; a
# freeze_moved deviation names those whose hash differs between the first freeze and this one.
# gates.py counts too: analysis imports it for is_public_export [AD138]. analysis.ANALYSIS_FILES
# is the same list.
ANALYSIS_FILES = tuple(f"s2zbench/{name}.py" for name in (
    "labeller", "workerstate", "costmodel", "reconcile", "analysis", "stats", "figures", "constants", "jsonl", "gates"))

# The gates `simulate` may skip (ARCHITECTURE "simulate"); run_start.gates_skipped names them.
SKIPPABLE_GATES = frozenset({"freeze", "arm_gate", "provenance", "pins", "data_dir"})


# ---------------------------------------------------------------------------------------------
# Errors


class DriverError(Exception):
    """A refusal or failure the CLI reports as one message with an exit code."""

    exit_code = EXIT_REFUSED

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class PreflightFailed(DriverError):
    """One preflight check failed; `passed` lists the checks that passed before it."""

    exit_code = EXIT_FAILED

    def __init__(self, check: str, message: str, passed: Sequence[tuple[str, str]] = ()) -> None:
        self.check = check
        self.passed = list(passed)
        super().__init__(f"preflight check '{check}' failed: {message}")


class SignalReceived(BaseException):
    """Raised by the run's SIGTERM, SIGHUP and SIGINT handlers so that `finally` tears down.

    A BaseException, like KeyboardInterrupt, so that no `except Exception` on the way out can
    swallow it.
    """

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum

    @property
    def name(self) -> str:
        try:
            return signal.Signals(self.signum).name
        except ValueError:
            return f"signal {self.signum}"


class _Stop(Exception):
    """A stop rule fired inside the run loop; reason is one of constants.STOP_REASONS.

    `markers` is set for a `marker` stop: the unacknowledged markers that stopped the run, as
    [{marker_id, reason, run_id}], so a reader can tell whether they all name other runs [AD44].
    """

    def __init__(self, reason: str, detail: str = "", *, markers: Sequence[Mapping[str, Any]] | None = None) -> None:
        if reason not in constants.STOP_REASONS:
            raise ValueError(f"unknown stop reason {reason!r}")
        super().__init__(reason, detail)
        self.reason = reason
        self.detail = detail
        self.markers = None if markers is None else [dict(m) for m in markers]


# ---------------------------------------------------------------------------------------------
# Runtime, paths and output


def repo_root() -> Path:
    """The repository root: the folder that holds the s2zbench package."""
    return Path(__file__).resolve().parents[1]


def _notify_nothing(*args: Any, **kwargs: Any) -> bool:
    return False


@dataclass
class Runtime:
    """Everything the driver takes from the process, injectable for tests.

    process_facts builds the facts the process checks judge (None: gates.read_process_facts of the
    root); flags, modules and environ, when given, replace those fields of whichever facts were
    built. transport_factory defaults to api.UrllibTransport; clock to clock.RealClock;
    keep_awake to clock.KeepAwake; confirm to gates.confirm_on_tty (simulate injects an automatic
    confirmation); notifier to gates.notify; git_runner to subprocess.run inside gates.run_git;
    python310 is the CPython 3.10 interpreter plan's gate uses (tests). root overrides the
    repository root.
    """

    flags: Any = None
    modules: Mapping[str, Any] | None = None
    environ: Mapping[str, str] | None = None
    keychain_runner: Callable[..., Any] = subprocess.run
    transport_factory: Callable[[], Any] | None = None
    clock: Any = field(default_factory=clockmod.RealClock)
    keep_awake: Callable[[], Any] = clockmod.KeepAwake
    install_signals: bool = True
    root: Path | None = None
    out: TextIO | None = None
    err: TextIO | None = None
    confirm: Callable[[gates.ConfirmPrompt], None] | None = None
    process_facts: Callable[[], gates.ProcessFacts] | None = None
    notifier: Callable[..., bool] | None = None
    git_runner: Callable[..., Any] | None = None
    python310: str | None = None

    def facts(self) -> gates.ProcessFacts:
        """The facts of this process for gates.check_process [H4]."""
        facts = self.process_facts() if self.process_facts is not None else gates.read_process_facts(self.root_dir())
        overrides = {name: value for name, value in (("flags", self.flags), ("modules", self.modules),
                                                     ("environ", self.environ)) if value is not None}
        return dataclasses.replace(facts, **overrides) if overrides else facts

    def make_transport(self) -> Any:
        return api.UrllibTransport() if self.transport_factory is None else self.transport_factory()

    def root_dir(self) -> Path:
        return repo_root() if self.root is None else Path(self.root)

    def ask(self, prompt: gates.ConfirmPrompt) -> None:
        """The typed confirmation [H2]; a wrong answer raises GateRefused("confirm")."""
        (gates.confirm_on_tty if self.confirm is None else self.confirm)(prompt)

    def notify(self, event: str, **fields: Any) -> bool:
        """A best-effort notification [L8]; never raises."""
        try:
            return bool((gates.notify if self.notifier is None else self.notifier)(event, **fields))
        except Exception:  # noqa: BLE001 - a notification never stops anything
            return False

    def paths(self, args: argparse.Namespace) -> Paths:
        """Defaults sit under the repository root; paths the user typed are taken as given."""
        root = self.root_dir()
        return Paths(
            root=root,
            data=Path(args.data_dir) if getattr(args, "data_dir", None) else root / "data",
            plan=Path(args.plan) if getattr(args, "plan", None) else root / "config" / "plan.toml",
            private=Path(args.private) if getattr(args, "private", None) else root / "private" / "private.toml",
        )


@dataclass(frozen=True)
class Paths:
    """Where everything lives (ARCHITECTURE "Layout", "Events", "Bills", "State file").

    `private_dir` is where production snapshots go (`<private_dir>/snapshots/<run_id>.json`); it
    defaults to the folder of the private config (private/), and a simulation points it elsewhere.
    """

    root: Path
    data: Path
    plan: Path
    private: Path
    private_dir: Path | None = None

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def bills(self) -> Path:
        return self.data / "bills"

    @property
    def state(self) -> Path:
        return self.data / "state"

    @property
    def ledger(self) -> Path:
        return guards.ledger_path(self.state)

    @property
    def analysis(self) -> Path:
        return self.data / "analysis"

    @property
    def protocol(self) -> Path:
        return self.root / "PROTOCOL.md"

    @property
    def protocol_sha256(self) -> Path:
        return self.data / "PROTOCOL.sha256"

    @property
    def handler(self) -> Path:
        return self.root / "handler" / "bench_handler.py"

    @property
    def template(self) -> Path:
        return self.root / "config" / "private.example.toml"

    @property
    def standing(self) -> Path:
        """The owner's standing approval [AD162], tracked; no option names another file."""
        return self.root / "config" / "standing-approval.toml"

    @property
    def snapshots_root(self) -> Path:
        return self.private.parent if self.private_dir is None else self.private_dir

    def run_dir(self, run_id: str) -> Path:
        guards.state_path(self.state, run_id)  # validates the run id before it names a folder
        return self.raw / run_id

    def events(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "events.jsonl"

    def api_log(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "api.jsonl"

    def state_file(self, run_id: str) -> Path:
        return guards.state_path(self.state, run_id)

    def closed_state_file(self, run_id: str) -> Path:
        """state/runs/closed/<run_id>.json: a planned state closed without a ledger record [T6]."""
        return self.state_file(run_id).parent / "closed" / f"{run_id}.json"


class Console:
    """The CLI's output. Library code never prints; the driver writes through this.

    Output is best effort: after SIGHUP (the terminal closed) a write can fail, and that must
    never interrupt a teardown. The events file, not the terminal, is the record.
    """

    def __init__(self, out: TextIO | None = None, err: TextIO | None = None) -> None:
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr

    def say(self, text: str = "") -> None:
        self._write(self.out, text)

    def warn(self, text: str) -> None:
        self._write(self.err, text)

    @staticmethod
    def _write(stream: TextIO, text: str) -> None:
        with contextlib.suppress(OSError, ValueError):
            stream.write(text + "\n")
            stream.flush()


# ---------------------------------------------------------------------------------------------
# Process checks and keys [H4, AD23]


def check_process(rt: Runtime, command: str, *, live: bool = False, warn: Callable[[str], None] | None = None) -> list[str]:
    """gates.check_process for `command`: keyed commands and plan refuse (GateRefused("process"))
    on any problem; the other offline commands get the problems back and print them as warnings.

    The facts are read when the check runs, so a module loaded since the command started counts.
    """
    problems = gates.check_process(rt.facts(), keyed=gates.process_check_refuses(command, live=live))
    if problems and warn is not None:
        for problem in problems:
            warn(f"warning: process check: {problem}")
    return problems


def read_key(rt: Runtime, private: config.Private, account_label: str, command: str = "run") -> str:
    """The account's key from the Keychain, after the process checks pass once more (run step 7).

    The checks run again right here so that nothing loaded since the command started can be in
    the process when the key arrives. This re-check always refuses on a problem (keyed=True),
    whatever `command` is, `status --live` included: a key is about to be read [AD133]. The key is
    returned, never printed or logged.
    """
    gates.check_process(rt.facts(), keyed=True)
    account = private.accounts.get(account_label)
    if account is None:
        raise DriverError(f"private config has no [accounts.{account_label}] table")
    return keys.keychain_secret(account.keychain_service, account.keychain_account, runner=rt.keychain_runner)


# ---------------------------------------------------------------------------------------------
# Events


def _last_seq(path: Path) -> int:
    """The highest seq already in an events file, so a later process (teardown --run) continues it."""
    last = 0
    for record in read_jsonl(path):
        seq = record.get("seq") if isinstance(record, dict) else None
        if isinstance(seq, int) and not isinstance(seq, bool):
            last = max(last, seq)
    return last


class EventLog:
    """<data>/raw/<run_id>/events.jsonl: one event per line, `seq` rising by 1 within the run.

    Every event carries type, t_wall and t_mono from the injected clock, run_id and seq, then the
    fields of its row in the ARCHITECTURE events table. On an existing file the torn-tail repair
    runs first [L3] (the caller holds the run lock, so no other writer can be appending): a crash
    mid-append can leave a last line without its newline, and the next record would be glued onto
    it. When the repair acted, a `torn_tail` deviation records what it did. The same holds inside
    one process [AD118]: an append that raised may have left part of its line (a short write, then
    ENOSPC), so the log stays dirty, and the next emit runs the repair (and logs torn_tail when it
    acted) before it appends; until a repair succeeds every emit raises. `submit_intent` is
    appended with F_FULLFSYNC (emit(..., durable=True)) [S6, C1x].
    """

    _RESERVED = frozenset({"type", "t_wall", "t_mono", "run_id", "seq"})

    def __init__(self, path: Path, run_id: str, clock: Any) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.clock = clock
        self._log = JsonlLog(self.path)
        self._dirty = False
        self.repair = jsonl.repair_tail(self.path, t_wall=clock.time())
        self.seq = _last_seq(self.path)
        self._log_repair(self.repair, "by a crash")

    def _log_repair(self, repair: jsonl.TailRepair, cause: str) -> None:
        if repair.acted:
            what = "completed with its missing newline" if repair.action == jsonl.REPAIR_TERMINATED else \
                "moved to the .torn sidecar"
            self.emit("deviation", kind="torn_tail",
                      detail=f"the events file's last line ({repair.nbytes} bytes at offset {repair.offset}) was "
                             f"torn {cause} and was {what}")

    def emit(self, type_: str, *, durable: bool = False, **fields: Any) -> dict[str, Any]:
        clash = self._RESERVED & set(fields)
        if clash:
            raise ValueError(f"event fields may not override {sorted(clash)}")
        if self._dirty:  # [AD118] an earlier append failed: complete or move its fragment first
            repair = jsonl.repair_tail(self.path, t_wall=self.clock.time())
            self._dirty = False
            self._log_repair(repair, "by a failed append")
        self.seq += 1
        record = {"type": type_, "t_wall": self.clock.time(), "t_mono": self.clock.monotonic(),
                  "run_id": self.run_id, "seq": self.seq, **fields}
        try:
            self._log.append(record, durable=durable)
        except BaseException:
            self._dirty = True
            raise
        return record


class _UnwritableEvents:
    """[AD120] Stands in for the EventLog when `teardown --run` cannot build one (the torn tail
    could not be repaired, or the events file cannot be written): every emit raises the error
    that stopped it, so _BestEffortEvents prints and counts each lost event, and nothing is ever
    appended after an unrepaired tail."""

    def __init__(self, path: Path, error: BaseException) -> None:
        self.path = Path(path)
        self.error = error

    def emit(self, type_: str, **fields: Any) -> dict[str, Any]:
        raise OSError(f"the events file cannot be written ({describe(self.error)})")


class _BestEffortEvents:
    """An EventLog whose writes never raise [T3]: inside teardown a failed event write is printed
    and counted (event_write_failures), and the DELETE still goes."""

    def __init__(self, events: EventLog, say: Callable[[str], None]) -> None:
        self._events = events
        self._say = say
        self.failures = 0

    def emit(self, type_: str, **fields: Any) -> dict[str, Any] | None:
        try:
            return self._events.emit(type_, **fields)
        except Exception as exc:  # noqa: BLE001 - [T3] an event write never stops a teardown
            self.failures += 1
            self._say(f"could not write a {type_} event: {describe(exc)}")
            return None


# ---------------------------------------------------------------------------------------------
# Small helpers


def sha256_json(obj: Any) -> str:
    """SHA-256 of canonical JSON (sorted keys, compact): the body_sha256 of create events."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes (PROTOCOL.md for the approval token)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_stamp(t: float) -> str:
    """YYYYmmddTHHMMSSZ, for file names."""
    return config.to_utc(t).strftime("%Y%m%dT%H%M%SZ")


def describe(exc: BaseException) -> str:
    """Exception type and message, clipped. API errors are already scrubbed of keys and bodies."""
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= 400 else text[:397] + "..."


def http_status(exc: BaseException) -> int | None:
    """The HTTP status an API exception carries (ApiError, OutcomeUnknown, Throttled), else None."""
    status = getattr(exc, "status", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def _number(value: Any) -> float | None:
    """The driver's one finite-number helper for API bodies and events [AD123]: a finite int or
    float as a float, else None. A bool, a value that is not finite and a JSON integer too large
    for a float (OverflowError) are no number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _is_set(value: Any) -> bool:
    """A failure counts as set unless it is null, false or empty (as costmodel and analysis read it)."""
    if value is None or value is False:
        return False
    if isinstance(value, (Mapping, str, list, tuple)):
        return len(value) > 0
    return True


def slow_poll_seed(run_id: str) -> int:
    """The seed of a run's slow worker-poll intervals [AD61, AD80]: the first 16 hex of the SHA-256
    of the run id's UTF-8 bytes, as an int. It depends only on the run id, so `simulate` is
    reproducible, and run_start records it."""
    return int(hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16], 16)


def project_workers(answer: Any) -> tuple[Any, list[dict[str, Any]]]:
    """(summary, rows) of a /workers answer, each row cut to the fields the events table names.

    Rows also carry the image ref and other fields; keeping only these keeps them out of the log.
    `startedAt` and `uptimeSeconds` are kept as returned: workerstate gives them their meaning.
    """
    if not isinstance(answer, Mapping):
        return None, []
    rows = answer.get("workers")
    rows = rows if isinstance(rows, list) else []
    projected = [{key: row.get(key) for key in WORKER_FIELDS} for row in rows if isinstance(row, Mapping)]
    summary = answer.get("summary")
    return (dict(summary) if isinstance(summary, Mapping) else None), projected


def worker_status(row: Mapping[str, Any]) -> str | None:
    """A worker row's status, upper-cased (workerstate.status_of)."""
    return workerstate.status_of(row)


def normalise_output(value: Any) -> Any:
    """The handler output as an object: a JSON string holding one is decoded; anything else kept."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        return decoded if isinstance(decoded, dict) else value
    return value


def normalise_error(value: Any) -> Any:
    """The platform error: parsed JSON if the string is JSON, else the string, else null."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def status_body(body: Any, terminal: bool) -> Any:
    """The /status body for a status event; `output` is kept only when terminal."""
    if not isinstance(body, Mapping):
        return body
    out = dict(body)
    if not terminal:
        out.pop("output", None)
    return out


def failure_type(value: Any) -> str | None:
    if isinstance(value, Mapping) and isinstance(value.get("type"), str):
        return value["type"]
    return None


def _block(output: Any, name: str) -> Mapping[str, Any]:
    block = output.get(name) if isinstance(output, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def spend_ms(body: Mapping[str, Any], submit_wall: float, terminal_wall: float) -> tuple[float, float]:
    """(delay_ms, exec_ms) for the spend bound; client-observed time stands in for what is missing.

    A guessed zero would undercount, so a missing part is whatever the client saw between submit
    and the terminal status (or the job's close), less the part that was reported.
    """
    delay, execution = _number(body.get("delayTime")), _number(body.get("executionTime"))
    observed = max(0.0, (terminal_wall - submit_wall) * 1000.0)
    delay = None if delay is None or delay < 0 else delay
    execution = None if execution is None or execution < 0 else execution
    if delay is not None and execution is not None:
        return delay, execution
    if delay is None and execution is None:
        return observed, 0.0
    if delay is None:
        return max(0.0, observed - execution), execution  # type: ignore[operator]
    return delay, max(0.0, observed - delay)


def platform_end(body: Any, submit_wall: float) -> float | None:
    """submit_wall + (delayTime + executionTime)/1000 when both platform times were reported."""
    if not isinstance(body, Mapping):
        return None
    delay, execution = _number(body.get("delayTime")), _number(body.get("executionTime"))
    if delay is None or execution is None or delay < 0 or execution < 0:
        return None
    return submit_wall + (delay + execution) / 1000.0


def pickup_evidence(body: Any) -> bool:
    """Whether a job's terminal body proves a pickup [M9]: its output or failure (or a mapping
    error carrying a failure block) holds a pickup_wall. A /status answer showing IN_PROGRESS or
    RUNNING proves it too; the run loop tracks that itself. The labeller applies the same rule."""
    if not isinstance(body, Mapping):
        return False
    output = normalise_output(body.get("output"))
    if _number(_block(output, "job").get("pickup_wall")) is not None:
        return True
    if _number(_block(output, "failure").get("pickup_wall")) is not None:
        return True
    error = normalise_error(body.get("error"))
    return isinstance(error, Mapping) and _number(error.get("pickup_wall")) is not None


def job_facts(job: Any, done: Any) -> guards.JobFacts:
    """What SpendGuard.close_job needs when a job ends, from the /status body and the normalised
    output only (ARCHITECTURE "Data that crosses module boundaries", item 4).

    delay and execution come from spend_ms (client-observed stand-ins for what is missing);
    worker_id is the body's workerId; new_process is output.job.jobs_served_before == 0 (True),
    >= 1 (False), missing (None); pickup_wall and proc_start_wall are the handler's stamps;
    end_wall is submit_wall + (delayTime + executionTime)/1000 when both were reported.
    """
    body = done.body if isinstance(done.body, Mapping) else {}
    delay, execution = spend_ms(body, job.submit_wall, done.terminal_wall)
    worker = body.get("workerId")
    output = normalise_output(body.get("output"))
    served = _block(output, "job").get("jobs_served_before")
    new_process = None
    if isinstance(served, int) and not isinstance(served, bool) and served >= 0:
        new_process = served == 0
    return guards.JobFacts(
        delay_ms=delay, exec_ms=execution,
        worker_id=worker if isinstance(worker, str) and worker else None,
        new_process=new_process,
        pickup_wall=_number(_block(output, "job").get("pickup_wall")),
        proc_start_wall=_number(_block(output, "proc").get("proc_start_wall")),
        end_wall=platform_end(body, job.submit_wall),
    )


def job_ttl_ms(g: config.Global, model: config.Model) -> int:
    """policy.ttl = capacity_censor_s + timeout_ms/1000 + job_ttl_margin_s, in ms (ARCHITECTURE config)."""
    return int(round((g.capacity_censor_s + model.timeout_ms / 1000.0 + g.job_ttl_margin_s) * 1000.0))


def job_policy(g: config.Global, model: config.Model) -> dict[str, int]:
    """The /run policy: a TTL so a job queued by a dead driver expires, and the model's execution timeout."""
    return {"ttl": job_ttl_ms(g, model), "executionTimeout": int(model.timeout_ms)}


def make_client(key: str, transport: Any, guard: Any, clock: Any, api_log_path: Path | None,
                g: config.Global) -> api.RunPodClient:
    """A RunPodClient with the plan's pacing (max_api_sleep_s, management_floor_fraction)."""
    log = JsonlLog(api_log_path) if api_log_path is not None else None
    return api.RunPodClient(
        key, transport, guard, clock, log, max_sleep_s=g.max_api_sleep_s, floor_fraction=g.management_floor_fraction
    )


def _nap(clock: Any, seconds: float, detector: clockmod.SleepDetector | None = None) -> float:
    """Wait through the injected clock; returns any host sleep the detector saw."""
    if seconds <= 0:
        return 0.0
    return clockmod.sleep_until(clock.time() + seconds, detector, step_s=30.0, clock=clock)


def keyed_command(paths: Paths, rest: str) -> str:
    """The exact keyed command line for a follow-up, with --data-dir when it is not the default."""
    extra = "" if paths.data.resolve() == (paths.root / "data").resolve() else f" --data-dir {paths.data}"
    return f"{KEYED_COMMAND_LINE}{extra} {rest}"


# ---------------------------------------------------------------------------------------------
# Guards the driver composes (they only narrow what guards.Guard allows)


def refuse_body(body: Any) -> None:
    """Body validator for commands that never create or PATCH anything."""
    raise guards.NotAllowed("this command sends no create or PATCH bodies")


class ReadOnlyGuard:
    """A guard for commands that only read: account-level reads, and the bills of endpoints that
    earlier runs recorded in their state files. Every write, job, create and body is refused.

    Endpoint reads are delegated to one guards.Guard per earlier run, so the deny-list and each
    run's allow-list decide exactly as they would in that run.
    """

    def __init__(self, run_guards: Iterable[guards.Guard] = ()) -> None:
        self._guards = list(run_guards)

    def check(self, op: str, endpoint_id: str | None = None) -> None:
        if op == "account_read" and endpoint_id is None:
            return
        if op == "endpoint_read" and endpoint_id is not None:
            for guard in self._guards:
                try:
                    guard.check(op, endpoint_id)
                except guards.NotAllowed:
                    continue
                return
            raise guards.NotAllowed("refused endpoint_read: no run state of this account records that endpoint")
        raise guards.NotAllowed(f"refused {op}: this command only reads")

    def check_body(self, op: str, body: Any) -> None:
        raise guards.NotAllowed("refused: this command sends no request bodies")

    def verify_live(self, endpoint_id: str, obj: Any) -> None:
        raise guards.NotAllowed("refused: this command changes no endpoint")


def run_guard(private: config.Private, state: guards.RunState, paths: Paths, *, patch_validator: Any = refuse_body) -> guards.Guard:
    """guards.Guard for an existing run (its state file as loaded), creates always refused."""
    return guards.Guard(
        private.production_ids, state, paths.state_file(state.run_id),
        create_validator=refuse_body, patch_validator=patch_validator,
    )


def patch_validator_for(idle_timeout_s: int) -> Callable[[Any], None]:
    """The only PATCH body policy: scale to zero with the arm's idle timeout (bodies.validate_patch_body)."""

    def validate(body: Any) -> None:
        bodies.validate_patch_body(body, idle_timeout_s)

    return validate


def create_validator_for(plan: config.Plan, private: config.Private, box: dict[str, Any]) -> Callable[[Any], None]:
    """The create body policy, with the live catalog once preflight has read it.

    The create always comes after preflight; a create attempted before is refused rather than
    checked without the catalog's excluded-type and Blackwell rules.
    """

    def validate(body: Any) -> None:
        catalog = box.get("catalog")
        if catalog is None:
            raise guards.NotAllowed("refused create: the catalog has not been read (preflight comes first)")
        bodies.validate_body(body, plan, private, catalog)

    return validate


# ---------------------------------------------------------------------------------------------
# Plan, private and data-folder helpers


def resolve_target(plan: config.Plan, private: config.Private, arm_id: str, model_key: str) -> tuple[config.Arm, config.Model, str]:
    """(arm, model, account label) for one run, with messages that say what to fix."""
    arm = config.resolve_arm(plan, arm_id)
    if model_key not in arm.models:
        raise config.ConfigError(f"arm {arm.id} does not run model {model_key!r}; it runs {', '.join(arm.models)}")
    image = private.images.get(model_key)
    if image is None:
        raise config.ConfigError(f"private config has no [images.{model_key}]; that model cannot be run")
    return arm, plan.models[model_key], image.account


def load_configs(paths: Paths) -> tuple[config.Plan, config.Private]:
    """The plan, then the private config checked against it (image models, registry ids, E0 models)."""
    plan = config.load_plan(paths.plan)
    return plan, config.load_private(paths.private, plan)


def parse_sha_file(path: Path) -> str | None:
    """The SHA-256 in data/PROTOCOL.sha256: its first token, 64 hex (plain, or `shasum` output)."""
    text = path.read_text(encoding="utf-8").strip()
    token = text.split()[0].lower() if text else ""
    return token if re.fullmatch(r"[0-9a-f]{64}", token) else None


def check_protocol_frozen(paths: Paths) -> str:
    """The SHA-256 of PROTOCOL.md, once data/PROTOCOL.sha256 exists and matches it (plan's
    informative freeze line; run judges the confirmatory freeze with gates.check_freeze_files)."""
    if not paths.protocol.is_file():
        raise DriverError("PROTOCOL.md was not found at the repository root")
    actual = file_sha256(paths.protocol)
    marker = paths.protocol_sha256
    if not marker.is_file():
        raise DriverError(
            f"refused: PROTOCOL.md is not frozen ({marker} does not exist). Freeze it first: tag the commit "
            "protocol-v1.0, then write its SHA-256: shasum -a 256 PROTOCOL.md | cut -c1-64 > data/PROTOCOL.sha256"
        )
    recorded = parse_sha_file(marker)
    if recorded is None:
        raise DriverError(f"refused: {marker.name} does not hold a SHA-256 (64 hex characters)")
    if recorded != actual:
        raise DriverError(
            f"refused: PROTOCOL.md changed since it was frozen (its SHA-256 differs from {marker.name}); after the "
            "freeze PROTOCOL.md is never edited (deviations go to DEVIATIONS.md)"
        )
    return actual


def protocol_sha256(paths: Paths) -> str:
    """SHA-256 of the working PROTOCOL.md (the approval token binds it)."""
    if not paths.protocol.is_file():
        raise DriverError("PROTOCOL.md was not found at the repository root; the approval token covers its SHA-256")
    return file_sha256(paths.protocol)


def protocol_confirmatory_sha256(paths: Paths) -> str:
    """gates.protocol_confirmatory_sha256 of the working PROTOCOL.md [AD2]; run_start records it."""
    try:
        text = paths.protocol.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise DriverError("PROTOCOL.md cannot be read as UTF-8 text") from None
    return gates.protocol_confirmatory_sha256(text)


def tos_refusal(private: config.Private) -> str | None:
    """The refusal message while the owner has not recorded reading RunPod's Terms of Service."""
    if private.tos.recorded:
        return None
    return (
        "refused: [tos] read_on is empty in the private config. Read RunPod's Terms of Service yourself, then "
        "record the date you finished reading them as read_on = \"YYYY-MM-DD\""
    )


def deletions_of(states: Iterable[guards.RunState]) -> dict[str, float | None]:
    """run id -> RunState.last_deletion_wall(): the end of each run's worst-case commitment term."""
    return {state.run_id: state.last_deletion_wall() for state in states}


def caps_now(ledger: guards.Ledger, states: Iterable[guards.RunState], plan: config.Plan, arm: config.Arm,
             now: float, exclude_run_id: str | None) -> dict[str, float]:
    """What is left of the arm cap and of the global cap at `now` (Ledger.committed_usd, every other
    run's commitment), and the smaller: the run's cap [L2, L11, AD13, AD16]."""
    deletions = deletions_of(states)
    arm_left = arm.cap_usd - ledger.arm_committed_usd(arm.id, now, deletions, exclude_run_id=exclude_run_id)
    global_left = plan.global_.cap_usd - ledger.global_committed_usd(now, deletions, exclude_run_id=exclude_run_id)
    return {
        "arm_cap_usd": arm.cap_usd,
        "arm_remaining_usd": arm_left,
        "global_remaining_usd": global_left,
        "cap_usd": min(arm_left, global_left),
    }


def run_projections(arm: config.Arm, model: config.Model, plan: config.Plan,
                    worst_rate: float) -> tuple[costmodel.Projection, float]:
    """(projected worst case, expected USD) of one run at the worst rate.

    E0's hold: costmodel.projected_hold, and an expected spend of 0.0 (PROTOCOL 4: E0 expects no
    charge; expected_run raises on its empty schedule). Other arms: costmodel.projected_run with the
    pre-stage term while bill_initializing is true [AD15], because the live bound can then count a
    pre-staging row that is up; the expected spend has no pre-stage term and no margin."""
    g = plan.global_
    if arm.hold_s is not None:
        return costmodel.projected_hold(arm.hold_s, worst_rate, g.projection_margin, WORKERS_MAX), 0.0
    episodes = config.schedule(arm, plan)
    prestage = g.prestage_s if g.bill_initializing else 0.0
    projection = costmodel.projected_run(episodes, model, arm.idle_timeout_s, worst_rate, g.projection_margin,
                                         g.noop_max_s, prestage_s=prestage, workers_max=WORKERS_MAX)
    expected = costmodel.expected_run(episodes, model, arm.idle_timeout_s, worst_rate, 1.0, g.noop_max_s)
    return projection, expected.usd


def run_events(paths: Paths, run_id: str) -> list[dict[str, Any]]:
    """A run's events, or none when its events file does not exist (a run refused before run_start)."""
    try:
        path = paths.events(run_id)
    except ValueError:
        return []
    return [e for e in read_jsonl(path) if isinstance(e, dict)] if path.is_file() else []


def any_completed(events: Iterable[Mapping[str, Any]]) -> bool:
    """Whether the run has a job_done with status COMPLETED (an empty bill read of such a run shows
    only that its charges have not posted yet, so it does not count [A2, AD54])."""
    return any(e.get("type") == "job_done" and e.get("status") == "COMPLETED" for e in events)


def first_run_start(events: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    return next((dict(e) for e in events if e.get("type") == "run_start"), None)


def run_starts_of(paths: Paths, run_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """run id -> its run_start event, for the runs that have one (gates.pilot_repeat_problem)."""
    out: dict[str, dict[str, Any]] = {}
    for run_id in run_ids:
        start = first_run_start(run_events(paths, run_id))
        if start is not None:
            out[run_id] = start
    return out


def _policy_end(event: Mapping[str, Any], idle_timeout_s: float) -> float | None:
    """submit_wall + policy.ttl/1000 + policy.executionTimeout/1000 + idle timeout: the latest a job
    submitted with that policy can still bill."""
    start = _number(event.get("submit_wall"))
    policy = event.get("policy") if isinstance(event.get("policy"), Mapping) else {}
    ttl, execution = _number(policy.get("ttl")), _number(policy.get("executionTimeout"))
    if start is None or ttl is None or execution is None:
        return None
    return start + ttl / 1000.0 + execution / 1000.0 + idle_timeout_s


def job_windows(events: Iterable[Mapping[str, Any]], idle_timeout_s: float) -> list[tuple[float, float]]:
    """The windows in which a run's endpoint may bill for its own reasons, for hour_bucket_alarm
    (collect_bills step 6, preflight's history alarm) [T5, S6, AD19].

    From the events before the run's first recovery_start (jsonl.before_marker):
    - a job's window runs from its submit_wall to min(its job_done.client_terminal_wall + idle
      timeout, submit_wall + policy.ttl/1000 + policy.executionTimeout/1000 + idle timeout), with
      the policy its submit records; a crashed job (no job_done) takes the second term alone, never
      "now", because an open end would explain every later charge and hide a forgotten worker;
    - a submit_intent that no later submit or submit_refused matches (same job_seq and attempt) is
      an unknown-fate job [S6], windowed the same way from the intent's submit_wall and policy; a
      matched submit_refused adds no window;
    - the endpoint's lifecycle window [AD19] (a run creates one endpoint): from its create_pending
      to the submit_wall of the run's first submit_intent, or, when the run submitted no job (E0
      always), to the end of its own teardown: the run's own endpoint_deleted.deleted_wall, else
      the teardown event's t_wall, else the run's last event. A run that `teardown --run` recovered
      (a recovery_start follows its events) ends it at its own endpoint_deleted written before the
      first recovery_start, else at its own last event plus the idle timeout: the recovery period
      never counts as a window, so the hour-bucket alarm stays live for the hours between a hard
      crash and the recovery [AD119].
    """
    whole = [e for e in events if isinstance(e, Mapping)]
    own = jsonl.before_marker(whole)
    last = max((float(e["t_wall"]) for e in own if _number(e.get("t_wall")) is not None), default=None)
    windows: list[tuple[float, float]] = []
    done_at: dict[str, float] = {}
    for event in own:
        if event.get("type") == "job_done" and isinstance(event.get("job_id"), str):
            wall = _number(event.get("client_terminal_wall"))
            if wall is not None:
                done_at[event["job_id"]] = wall
    submits = [e for e in own if e.get("type") == "submit"]
    for event in submits:
        start = _number(event.get("submit_wall"))
        if start is None:
            continue
        ends = [end for end in (_policy_end(event, idle_timeout_s),) if end is not None]
        job_id = event.get("job_id")
        if isinstance(job_id, str) and job_id in done_at:
            ends.append(done_at[job_id] + idle_timeout_s)
        if not ends and last is not None:
            ends.append(last + idle_timeout_s)  # no policy recorded (an old log): the run's last event
        if ends:
            windows.append((start, max(start, min(ends))))
    refused = {(e.get("job_seq"), e.get("attempt")) for e in own if e.get("type") == "submit_refused"}
    accepted = {(e.get("job_seq"), e.get("attempts")) for e in submits}
    intents = [e for e in own if e.get("type") == "submit_intent"]
    for intent in intents:
        key = (intent.get("job_seq"), intent.get("attempt"))
        if key in refused or key in accepted:
            continue
        start, end = _number(intent.get("submit_wall")), _policy_end(intent, idle_timeout_s)
        if start is not None and end is not None:
            windows.append((start, max(start, end)))
    created = next((_number(e.get("t_wall")) for e in own if e.get("type") == "create_pending"), None)
    if created is not None:
        first_intent = next((_number(e.get("submit_wall")) for e in intents if _number(e.get("submit_wall")) is not None),
                            None)
        if first_intent is not None:
            end = first_intent
        else:
            deleted = [w for w in (_number(e.get("deleted_wall")) for e in own if e.get("type") == "endpoint_deleted")
                       if w is not None]
            torn_down = [w for w in (_number(e.get("t_wall")) for e in own if e.get("type") == "teardown") if w is not None]
            if deleted:
                end = max(deleted)
            elif len(own) < len(whole):  # recovered: the window ends with the run's own events [AD119]
                end = None if last is None else last + idle_timeout_s
            else:
                end = max(torn_down) if torn_down else last
        if end is not None:
            windows.append((created, max(created, end)))
    return sorted(windows)


def run_idle_timeout(events: Sequence[Mapping[str, Any]], plan: config.Plan, arm_id: str) -> float:
    """costmodel's one idle rule, else the plan's value for the arm, else 0 (a narrower window alarms sooner)."""
    try:
        return costmodel.idle_timeout_from_events(events)
    except ValueError:
        try:
            return float(config.resolve_arm(plan, arm_id).idle_timeout_s)
        except config.ConfigError:
            return 0.0


def identity_not_ok(doc: Mapping[str, Any], path: Path | None = None) -> bool:
    """[AD82] A stored bill document that a read made under an identity mismatch wrote: it carries
    "identity_ok": false (the driver writes it). A normal read has no such key (or true). Every
    counting reader skips it. Any other value is refused with a ValueError naming the file
    [AD130], as reconcile and sanitize refuse it: a read whose standing is unclear must neither
    count nor vanish silently."""
    if "identity_ok" not in doc:
        return False
    value = doc["identity_ok"]
    if not isinstance(value, bool):
        where = f"{path}: " if path is not None else ""
        raise ValueError(f"{where}identity_ok must be true or false")
    return not value


def counted_bill_files(paths: Paths) -> list[Path]:
    """[AD82] The stored bill reads that may count, for reconcile's inputs: <data>/bills/*/*.json,
    never deeper (so a read stored under identity_mismatch/ is never reached), leaving out any
    document whose identity_ok is not true. A file that does not parse is kept: its reader judges
    it as before; a document whose identity_ok is neither true nor false refuses (ValueError naming
    the file) [AD130]. The same layout holds in a public export (bills/<account pseudonym>/<read>.json)."""
    if not paths.bills.is_dir():
        return []
    files = []
    for path in sorted(paths.bills.glob("*/*.json")):
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, Mapping) and identity_not_ok(doc, path):
            continue
        files.append(path)
    return files


def analysis_bill_files(paths: Paths) -> list[Path]:
    """[AD147] counted_bill_files without the calibration arm's (E0) bills, which the public export
    leaves out by the same rule (sanitize.calibration_bills): reconcile never sees an E0 bill, so
    E0 never enters numbers.json and report over the export reproduces it."""
    left_out = {p.resolve() for p in sanitize.calibration_bills(_run_dirs(paths), paths.bills, paths.state / "runs")}
    return [path for path in counted_bill_files(paths) if path.resolve() not in left_out]


def stored_reads(paths: Paths) -> list[dict[str, Any]]:
    """Every stored bill read under <data>/bills/*/*.json whose sha256 matches its response text,
    as {run_id, read_wall, records} (records: how many the read held). A damaged file is left out,
    so a gate that needs a read stays shut rather than trusting it. So is a read made while the
    account identity did not match [AD82]: it lies one level deeper (identity_mismatch/, which this
    glob never reaches), and a document whose identity_ok is not true is skipped wherever it lies."""
    reads: list[dict[str, Any]] = []
    if not paths.bills.is_dir():
        return reads
    for path in sorted(paths.bills.glob("*/*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, Mapping) or identity_not_ok(doc, path):
            continue
        response, digest = doc.get("response"), doc.get("sha256")
        wall, run_id = _number(doc.get("read_wall")), doc.get("run_id")
        if not isinstance(response, str) or not isinstance(run_id, str) or wall is None:
            continue
        if digest != hashlib.sha256(response.encode("utf-8")).hexdigest():
            continue
        try:
            body = json.loads(response)
        except ValueError:
            continue
        records = body.get("records") if isinstance(body, Mapping) else None
        reads.append({"run_id": run_id, "read_wall": wall, "records": len(records) if isinstance(records, list) else 0})
    return reads


def counted_read_walls(paths: Paths) -> dict[str, list[float]]:
    """run id -> read_wall of every stored read that counts for the preview gate [AD16, AD54]: an
    empty read of a run with a COMPLETED job does not count (its charges had not posted), and a
    read made while the account identity did not match never does (stored_reads leaves it out),
    whatever the run [AD82]."""
    completed: dict[str, bool] = {}
    out: dict[str, list[float]] = {}
    for read in stored_reads(paths):
        run_id = read["run_id"]
        if read["records"] == 0:
            if run_id not in completed:
                completed[run_id] = any_completed(run_events(paths, run_id))
            if completed[run_id]:
                continue
        out.setdefault(run_id, []).append(read["read_wall"])
    return out


# ---------------------------------------------------------------------------------------------
# Stop-everything markers [L8, AD17]


def log_marker_event(paths: Paths, run_id: str, marker: Mapping[str, Any], clock: Any,
                     own: EventLog | None = None) -> bool:
    """A `marker` event in the affected run's events. In another run, only under that run's lock
    taken without blocking; when the lock is held the event is skipped and the ledger marker alone
    records it. Returns whether the event was written. Best effort: it never raises."""
    fields = {"marker_id": marker.get("id"), "reason": marker.get("reason"),
              "account_label": marker.get("account_label"), "detail": marker.get("detail", "")}
    if own is not None and own.run_id == run_id:
        with contextlib.suppress(Exception):
            own.emit("marker", **fields)
            return True
        return False
    lock = gates.RunLock(paths.state, run_id)
    try:
        lock.acquire(blocking=False)
    except (gates.RunLocked, OSError, ValueError):
        return False
    try:
        EventLog(paths.events(run_id), run_id, clock).emit("marker", **fields)
        return True
    except Exception:  # noqa: BLE001 - the ledger marker is the record
        return False
    finally:
        lock.release()


def _bill_marker_detail(reason: str, run: Mapping[str, Any]) -> str:
    bill = run["bill"] or {}
    when = clockmod.utc_iso(bill.get("read_wall", 0.0))
    gpu = float(bill.get("gpu_usd", 0.0))
    if reason == "bound_check_failed":
        return (f"read at {when}: billed GPU ${gpu:.6f} exceeds the observed bound ${run['observed_worst_usd']:.6f} "
                "by more than the bound check's tolerance")
    return f"read at {when}: billed GPU ${gpu:.6f} is below the floor ${float(bill.get('floor_usd', 0.0)):.6f}"


def set_bill_markers(paths: Paths, states: Sequence[guards.RunState], clock: Any,
                     notify: Callable[..., bool]) -> list[dict[str, Any]]:
    """Preflight's share of the bill markers [AD17] (run step 3; `bills` sets them at read time).

    Every ledger run that fails bound_check_ok, or whose latest read came at least BILL_SETTLED_S
    after its last confirmed deletion while unsettled and below the floor (guards.bill_below_floor),
    and that has no marker of that reason yet, gets one through Ledger.bill_marker, all in one
    Ledger.transaction; then a marker event in that run (its lock taken without blocking) and a
    notification. Returns the new markers.
    """
    by_run = {state.run_id: state for state in states}
    new: list[tuple[dict[str, Any], dict[str, Any]]] = []
    now = clock.time()
    with guards.Ledger.transaction(paths.ledger) as ledger:
        for run in ledger.runs:
            reasons = []
            if not ledger.bound_check_ok(run):
                reasons.append("bound_check_failed")
            bill, state = run["bill"], by_run.get(run["run_id"])
            deletion = state.last_deletion_wall() if state is not None else None
            if (bill is not None and deletion is not None and not bill["settled"]
                    and bill["read_wall"] >= deletion + constants.BILL_SETTLED_S
                    and guards.bill_below_floor(bill["gpu_usd"], bill["floor_usd"],
                                                any_completed=any_completed(run_events(paths, run["run_id"])))):
                reasons.append("bill_below_floor")
            for reason in reasons:
                marker = ledger.bill_marker(reason, account_label=run["account_label"], run_id=run["run_id"],
                                            t_wall=now, detail=_bill_marker_detail(reason, run))
                if marker is not None:
                    new.append((marker, dict(run)))
    for marker, run in new:
        log_marker_event(paths, run["run_id"], marker, clock)
        notify("marker", arm=run["arm"], model=run["model"], status=marker["reason"])
    return [marker for marker, _ in new]


def marker_list(markers: Iterable[Mapping[str, Any]]) -> str:
    return ", ".join(f"{m['id']} ({m['reason']}, run {m['run_id']})" for m in markers)


# ---------------------------------------------------------------------------------------------
# Run step 3: the offline gates (no key yet)


@dataclass(frozen=True)
class Approval:
    """What run step 3 established before any key is read: the token's stored approval document
    (None for the standalone preflight), the attempt, and the provenance facts the document binds."""

    token: str | None
    attempt: int
    doc: dict[str, Any] | None
    protocol_sha256: str
    confirmatory_sha256: str
    code: gates.CodeFingerprint
    commit: str
    freeze: dict[str, Any] | None
    cannot_run: tuple[dict[str, str], ...]


def current_commit(paths: Paths, skip: frozenset[str]) -> str:
    """HEAD's commit read from .git with plain file reads (run never starts git); "simulate" when
    the provenance gate is skipped (a simulation binds no commit)."""
    return config.SIMULATE_COMMIT if "provenance" in skip else gates.read_head_commit(paths.root)


def rebuild_document(paths: Paths, plan: config.Plan, arm: config.Arm, model_key: str, private: config.Private,
                     stored: Mapping[str, Any], *, attempt: int, skip: frozenset[str] = frozenset(),
                     handler_sha256: str | None = None) -> tuple[dict[str, Any], list[str]]:
    """Rebuild the approval document from the current files [H3, AD67] and name every field that
    differs from the stored one: the plan, private config, working PROTOCOL.md, handler payload,
    gates.code_fingerprint(root), gates.read_head_commit(root) and the attempt; `freeze` and
    `cannot_run` are copied from the stored document, as the owner's statements are not files."""
    handler = handler_sha256 if handler_sha256 is not None else payload.build_payload(paths.handler).sha256
    if "cannot_run" not in stored:
        raise DriverError("refused: the approval document has no cannot_run; run `plan` again for a new token")
    try:
        rebuilt = config.approval_document(
            plan, arm, model_key, private, protocol_sha256=protocol_sha256(paths), handler_sha256=handler,
            attempt=attempt, code_sha256=gates.code_fingerprint(paths.root).sha256,
            commit=current_commit(paths, skip), freeze=stored.get("freeze"), cannot_run=stored.get("cannot_run") or (),
        )
    except config.ConfigError as exc:
        raise DriverError(f"refused: the approval document cannot be rebuilt from the current files ({exc}); "
                          "run `plan` again") from None
    differ = [key for key in config.APPROVAL_KEYS if stored.get(key) != rebuilt.get(key)]
    return rebuilt, differ


def offline_gates(paths: Paths, plan: config.Plan, private: config.Private, arm: config.Arm, model_key: str,
                  account: str, *, run_payload: payload.Payload, token: str | None, clock: Any,
                  notify: Callable[..., bool], skip: frozenset[str] = frozenset()) -> Approval:
    """Run step 3 (no key yet), in ARCHITECTURE's order; any refusal raises GateRefused or
    DriverError (exit 2). With token None (the standalone preflight) the approval-document checks
    are skipped and a confirmatory arm is checked with check_freeze_files(root, data, None).

    ledger_problems; the bill markers (preflight's share); no unacknowledged marker; no active run;
    attempt = next_attempt; the approval document rebuilt and compared; for E2-E4 the freeze files
    and the ledger's freeze record; the ToS; the arm gates; for E0 and E1 the pilot-repeat check
    [AD47, AD62]; the preview gate [AD16, AD43, AD58].
    """
    now = clock.time()
    ledger = guards.Ledger.load(paths.ledger)
    states = guards.load_all_states(paths.state)
    problems = gates.ledger_problems(paths.data, ledger, states, read_walls=counted_read_walls(paths))  # [AD135]
    if problems:
        raise gates.GateRefused("ledger", "refused: the ledger and the runs' own files disagree: " + "; ".join(problems))
    set_bill_markers(paths, states, clock, notify)
    ledger = guards.Ledger.load(paths.ledger)
    unacked = ledger.unacked_markers()
    if unacked:
        raise gates.GateRefused("ledger", f"refused: unacknowledged stop-everything marker(s): {marker_list(unacked)}; "
                                          "check the console, then `ack --marker ID --reason TEXT`")
    active = guards.active_runs(ledger, states)
    if active:
        raise gates.GateRefused("ledger", f"refused: run(s) {', '.join(active)} are active (one run at a time, on every "
                                          "account); finish them first (teardown --run)")
    try:
        attempt = ledger.next_attempt(arm.id, model_key)
    except guards.NotAllowed as exc:
        raise DriverError(f"refused: {exc}") from None
    protocol = protocol_sha256(paths)
    confirmatory_sha = protocol_confirmatory_sha256(paths)
    code = gates.code_fingerprint(paths.root)
    commit = current_commit(paths, skip)
    doc: dict[str, Any] | None = None
    freeze: dict[str, Any] | None = None
    cannot_run: tuple[dict[str, str], ...] = ()
    normal_token: str | None = None
    if token is not None:
        if ledger.token_used(token):
            raise DriverError("refused: this approval token was already used; each token authorises one run. Run "
                              "`plan` for the next attempt's token")
        try:
            doc = config.load_approval(paths.state, token)
        except config.ConfigError as exc:
            raise DriverError(f"refused: {exc}") from None
        normal_token = config.approval_token_of(doc)
        _rebuilt, differ = rebuild_document(paths, plan, arm, model_key, private, doc, attempt=attempt, skip=skip,
                                            handler_sha256=run_payload.sha256)
        if differ:
            raise DriverError(
                f"refused: the approval token does not match the current files and ledger: {', '.join(differ)} "
                f"differ{'s' if len(differ) == 1 else ''} from what `plan` approved. Run `plan --arm {arm.id} "
                f"--model {model_key}` again")
        freeze = doc["freeze"]
        cannot_run = tuple(dict(entry) for entry in doc["cannot_run"])
    if arm.id in constants.CONFIRMATORY_ARMS and "freeze" not in skip:
        if token is not None:
            if freeze is None:
                raise gates.GateRefused("freeze", f"refused: {arm.id} needs the confirmatory freeze, and the approval "
                                                  "document has none; run `plan` again after the freeze")
            gates.check_freeze_files(paths.root, paths.data, freeze)
            problem = ledger.freeze_problem(freeze)
            if problem is not None:
                raise gates.GateRefused("freeze", f"refused: {problem}")
        else:
            gates.check_freeze_files(paths.root, paths.data, None)
    refusal = tos_refusal(private)
    if refusal:
        raise DriverError(refusal)
    if "arm_gate" not in skip:
        problems = gates.arm_gate_problems(arm.id, account, ledger=ledger, states=states)
        if problems:
            raise gates.GateRefused("arm_gate", f"refused: the arm gates for {arm.id} are shut: " + "; ".join(problems))
    if arm.id in constants.PILOT_ARMS:
        problem = gates.pilot_repeat_problem(
            arm.id, account, ledger=ledger, run_starts=run_starts_of(paths, (r["run_id"] for r in ledger.runs)),
            protocol_sha256=protocol, code_sha256=code.sha256)
        if problem is not None:
            raise gates.GateRefused("arm_gate", problem)
    problems = gates.preview_gate_problems(states, counted_read_walls(paths), now,
                                           waived=gates.standing_waivers(ledger, states))
    if problems:
        raise gates.GateRefused("preview", "refused: the preview gate is shut: " + "; ".join(problems))
    return Approval(token=normal_token, attempt=attempt, doc=doc, protocol_sha256=protocol,
                    confirmatory_sha256=confirmatory_sha, code=code, commit=commit, freeze=freeze, cannot_run=cannot_run)


# ---------------------------------------------------------------------------------------------
# Run step 8: preflight (live, no mutation)


@dataclass(frozen=True)
class PreflightContext:
    plan: config.Plan
    private: config.Private
    arm: config.Arm
    model: config.Model
    account_label: str
    run_id: str
    body: dict[str, Any]
    paths: Paths
    clock: Any
    notify: Callable[..., bool] = _notify_nothing
    say: Callable[[str], None] = lambda text: None


@dataclass
class PreflightResult:
    """What preflight read and decided; run_start and the confirmation record most of it."""

    checks: list[tuple[str, str]]
    account_identity: str  # gates.account_identity_hash of the account id; the id itself is never kept
    inventory: list[dict[str, Any]]
    own_visible: int
    quota: dict[str, Any]
    spend_rate: dict[str, Any]
    catalog: list[dict[str, Any]]
    pool_types: list[str]
    allowed_types: list[str]
    rates: dict[str, float]  # every priced pool type, excluded ones included (costmodel.pool_rates)
    unpriced_types: list[str]  # pool types without a serverless price; only excluded types reach here
    rates_sha256: str
    worst_rate_usd_s: float  # the maximum of rates: projections, admit checks and the spend guard
    projection: costmodel.Projection
    expected_usd: float
    caps: dict[str, float]
    drain_reserve_usd: float
    balance_usd: float | None
    balance_wall: float | None  # when the starting balance was read: the balance-drop rule counts from here
    history_endpoints: int
    clock_offset: tuple[float, float] | None
    snapshot: dict[str, Any]
    price_lines: list[str]


def preflight(client: api.RunPodClient, ctx: PreflightContext, *,
              history_factory: Callable[[Any], api.RunPodClient] | None = None) -> PreflightResult:
    """Run step 8: every live check before anything is created, in ARCHITECTURE's order. No
    mutation, no snapshot saved; any failure raises PreflightFailed naming the check (exit 1).

    ToS; GET /v2/account -> the salted identity hash [T4.5]; list_endpoints; account_guard, refusing
    on leftovers and on ids a state marks deleted that are still listed [T4.3]; no active run [L1];
    the worker quota; the catalog, the body against it and the price plausibility [L7]; the pool
    rates; the spend-rate limit; the projection (pre-stage term while bill_initializing) plus the
    drain reserve within the caps; the balance and the production reserve [L9, AD14]; the 48 h
    hour-bucket history of earlier bench endpoints [L8]; the clock offset [A4]; the production
    snapshot, kept in memory [L10]. history_factory builds a client for the bills of earlier bench
    endpoints from a ReadOnlyGuard (None skips that check, for tests).
    """
    passed: list[tuple[str, str]] = []
    plan, private, arm, model, g, paths = ctx.plan, ctx.private, ctx.arm, ctx.model, ctx.plan.global_, ctx.paths

    def fail(name: str, message: str) -> PreflightFailed:
        return PreflightFailed(name, message, passed)

    refusal = tos_refusal(private)
    if refusal:
        raise fail("tos", refusal)
    passed.append(("tos", f"Terms of Service read on {private.tos.read_on}"))

    try:
        identity = gates.account_identity_hash(private.salt.value, client.account_id())
    except (api.RunPodError, ValueError) as exc:
        raise fail("account_identity", f"GET /v2/account failed ({describe(exc)}); the run must record the account "
                                       "identity before it creates anything (the key needs the account:read scope)") from None
    passed.append(("account_identity", "the account id was read; only its salted hash is kept"))

    states = guards.load_all_states(paths.state)
    try:
        inventory = client.list_endpoints()
        report = guards.account_guard(inventory, private, ctx.account_label, states)
    except guards.NotAllowed as exc:
        raise fail("account_guard", str(exc)) from None
    except api.RunPodError as exc:
        raise fail("account_guard", f"the endpoint list could not be read ({describe(exc)})") from None
    if report.leftovers:
        raise fail("leftovers", _leftover_text(report, paths))
    if report.deleted_but_listed:
        raise fail("deleted_but_listed", _deleted_but_listed_text(report, paths))
    passed.append(("account_guard", f"{report.own_visible} protected endpoint(s) visible among {len(inventory)}; "
                                    "no unknown endpoints, no leftovers, nothing deleted still listed"))

    ledger = guards.Ledger.load(paths.ledger)
    active = guards.active_runs(ledger, states, exclude_run_id=ctx.run_id)
    if active:
        raise fail("active_runs", f"run(s) {', '.join(active)} are active; runs are serial across arms and accounts. "
                                  "Run: " + "; ".join(keyed_command(paths, f"teardown --run {r}") for r in active))
    passed.append(("active_runs", "no other run is active"))

    try:
        limits = client.account_limits()
        quota = guards.quota_check(inventory, limits, new_max=1)
    except guards.NotAllowed as exc:
        raise fail("quota", str(exc)) from None
    except api.RunPodError as exc:
        raise fail("quota", f"the account limits could not be read ({describe(exc)})") from None
    passed.append(("quota", f"{quota['used']} + 1 of {quota['limit']} serverless worker slots"))

    try:
        catalog = client.catalog_gpus()
    except api.RunPodError as exc:
        raise fail("catalog", f"the GPU catalog could not be read ({describe(exc)})") from None
    try:
        bodies.validate_body(ctx.body, plan, private, catalog)
    except bodies.BodyError as exc:
        raise fail("catalog", "; ".join(exc.problems)) from None
    gpu = plan.gpus[arm.gpu]
    pool = bodies.pool_types(gpu, catalog)
    allowed = bodies.allowed_types(gpu, catalog)
    passed.append(("catalog", f"pools {', '.join(gpu.pools)}: allowed {', '.join(allowed)}; "
                              f"excluded types exist; Blackwell types excluded"))
    try:
        listed_rates = costmodel.load_rates(catalog)
    except ValueError:
        listed_rates = {}
    lines = gates.price_lines(listed_rates, allowed)
    for line in lines:
        ctx.say(f"price: {line}")
    problems = gates.price_problems(listed_rates, allowed)
    if problems:
        raise fail("price", "; ".join(problems))
    passed.append(("price", "every allowed type has a plausible serverless price: " + "; ".join(lines)))

    try:
        rates, unpriced, worst = costmodel.pool_rates(catalog, pool, allowed)
    except (KeyError, ValueError) as exc:
        raise fail("rates", f"the pool rates could not be set ({exc}); every allowed GPU type needs a serverless "
                            "price, or the spend bound would not cover where the endpoint may run") from None
    passed.append(("rates", _rates_text(rates, unpriced, worst)))

    try:
        spend_rate = guards.spend_rate_check(limits, worst, new_max=1)
    except guards.NotAllowed as exc:
        raise fail("spend_rate", str(exc)) from None
    passed.append(("spend_rate", "within 80% of the account's spend-rate limit" if spend_rate["checked"]
                   else "the account has no spend-rate limit"))

    projection, expected_usd = run_projections(arm, model, plan, worst)
    caps = caps_now(ledger, states, plan, arm, ctx.clock.time(), exclude_run_id=ctx.run_id)
    budget = budget_guard(caps["cap_usd"], worst, allowed, arm, g, ctx.clock)
    try:
        total = budget.preflight(projection.usd)
    except guards.SpendStop as exc:
        raise fail("budget", exc.detail or str(exc)) from None
    passed.append(("budget", f"projected worst case ${projection.usd:.4f} plus the teardown-drain reserve "
                             f"${budget.drain_reserve_usd:.4f} ({g.teardown_drain_s:g} s at the worst rate) = "
                             f"${total:.4f}, within the cap ${caps['cap_usd']:.4f} (arm left "
                             f"${caps['arm_remaining_usd']:.4f}, global left ${caps['global_remaining_usd']:.4f})"))

    balance, balance_wall = _read_balance(client, ctx.clock)
    account = private.accounts[ctx.account_label]
    problem = gates.reserve_problem(balance, projection.usd, budget.drain_reserve_usd, account.production_reserve_usd,
                                    spend_per_h_usd=account.production_spend_usd_per_h)
    if problem:
        raise fail("reserve", problem)
    passed.append(("reserve", f"balance ${balance:.2f}; the production reserve ${account.production_reserve_usd:.2f} "
                              "stays untouched"))

    checked = _history_alarm(client, ctx, states, history_factory, fail)
    passed.append(("hour_bucket_alarm", f"no charged hour without jobs on {checked} earlier bench endpoint(s), last 48 h"))

    interval = gates.clock_offset_interval(client.last_date)
    problem = gates.clock_offset_problem(interval)
    if problem:
        raise fail("clock", problem)
    passed.append(("clock", f"RunPod's clock minus the client's lies in [{interval[0]:.2f}, {interval[1]:.2f}] s"))

    snapshot = gates.production_snapshot(inventory, private, ctx.account_label, ctx.clock.time())
    if len(snapshot["endpoints"]) < report.own_visible:  # [AD136] the comparison must cover every protected one
        raise fail("snapshot", f"the production snapshot holds {len(snapshot['endpoints'])} protected endpoint(s), "
                               f"fewer than the {report.own_visible} the account guard sees, so the comparison after "
                               "teardown would miss a change to the others")
    passed.append(("snapshot", f"{len(snapshot['endpoints'])} protected endpoint(s) recorded for the comparison "
                               "after teardown"))
    return PreflightResult(
        checks=passed, account_identity=identity, inventory=list(inventory), own_visible=report.own_visible,
        quota=quota, spend_rate=spend_rate, catalog=list(catalog), pool_types=pool, allowed_types=allowed,
        rates=rates, unpriced_types=list(unpriced), rates_sha256=costmodel.rates_sha256(rates), worst_rate_usd_s=worst,
        projection=projection, expected_usd=expected_usd, caps=caps, drain_reserve_usd=budget.drain_reserve_usd,
        balance_usd=balance, balance_wall=balance_wall, history_endpoints=checked, clock_offset=interval,
        snapshot=snapshot, price_lines=lines,
    )


def budget_guard(cap_usd: float, worst_rate_usd_s: float, allowed_types: Sequence[str], arm: config.Arm,
                 g: config.Global, clock: Any) -> guards.SpendGuard:
    """A SpendGuard for preflight's budget check only: the run's caps, rate and drain reserve.

    PROTOCOL 6: preflight refuses a run whose projected worst case plus the teardown-drain reserve
    (teardown_drain_s at the worst rate) exceeds what is left of the caps, the rule admit() applies
    to every job. Without the reserve, a cap between the two passed preflight, the endpoint was
    created, and the first admit refused it: a wasted create. It never sees a poll; the run builds
    its own guard (run step 11)."""
    return guards.SpendGuard(cap_usd, worst_rate_usd_s, allowed_types=allowed_types, workers_max=WORKERS_MAX,
                             idle_timeout_s=arm.idle_timeout_s, clock=clock, drain_reserve_s=g.teardown_drain_s,
                             bill_initializing=g.bill_initializing)


def _rates_text(rates: Mapping[str, float], unpriced: Sequence[str], worst: float) -> str:
    """The rates check line; unpriced excluded types are named, because run_start records them."""
    text = f"worst rate {costmodel.rate_text(worst)} over {len(rates)} priced pool type(s), excluded ones included"
    if unpriced:
        text += f"; excluded type(s) without a serverless price, recorded: {', '.join(unpriced)}"
    return text


def _leftover_text(report: guards.AccountReport, paths: Paths) -> str:
    parts = []
    for row in report.leftovers:
        hint = (f" (pending create of run {row['pending_run_id']}: "
                f"{keyed_command(paths, 'teardown --run ' + row['pending_run_id'])})") if row.get("pending_run_id") else ""
        parts.append(f"{row['name']}{hint}")
    return (f"{len(report.leftovers)} bench endpoint(s) on the account are in no run's state: " + "; ".join(parts)
            + ". Resolve them (teardown --run for a pending create, else delete them in the console) before a run")


def _deleted_but_listed_text(report: guards.AccountReport, paths: Paths) -> str:
    runs = sorted({row["run_id"] for row in report.deleted_but_listed})
    return (f"{len(report.deleted_but_listed)} endpoint(s) that a state file marks deleted are still listed "
            f"(run(s) {', '.join(runs)}); re-open and delete them: "
            + "; ".join(keyed_command(paths, f"teardown --run {run_id}") for run_id in runs))


def _read_balance(client: api.RunPodClient, clock: Any) -> tuple[float | None, float | None]:
    """(balanceAmount, the client time it was read), or (None, None) when it cannot be read."""
    try:
        answer = client.balance()
    except api.RunPodError:
        return None, None
    wall = clock.time()
    amount = _number(answer.get("balanceAmount")) if isinstance(answer, Mapping) else None
    return amount, (wall if amount is not None else None)


def _history_alarm(client: api.RunPodClient, ctx: PreflightContext, states: Sequence[guards.RunState],
                   history_factory: Callable[[Any], api.RunPodClient] | None,
                   fail: Callable[[str, str], PreflightFailed]) -> int:
    """The hour-bucket history alarm [L8]: hour_bucket_alarm over the GPU charges of the last 48 h
    of every endpoint that an earlier run's state lists on this account (live reads, never stored),
    with that run's job_windows. Each alarming bucket's key is <run_id>#<k>/<start> [AD125] (k: the
    endpoint's index in that run's created list). Keys that an hour_bucket_alarm marker already
    lists, acknowledged or not, are skipped (its marker refuses through the marker check while it is
    unacknowledged). New keys set one marker (a marker event in each run they name, a notification)
    and then refuse. Returns how many endpoints were read."""
    now = ctx.clock.time()
    targets = [(state, index, entry["endpoint_id"]) for state in states
               if state.account_label == ctx.account_label and state.run_id != ctx.run_id
               for index, entry in enumerate(state.created)]
    if not targets or history_factory is None:
        return 0
    run_states = {state.run_id: state for state, _, _ in targets}
    reader = history_factory(ReadOnlyGuard(run_guard(ctx.private, s, ctx.paths) for s in run_states.values()))
    keys_found: list[str] = []
    for state, index, endpoint_id in targets:
        try:
            read = reader.billing_serverless(endpoint_id, "hour", start=now - HISTORY_WINDOW_S, end=now)
        except api.RunPodError as exc:
            raise fail("hour_bucket_alarm", f"the bills of an earlier bench endpoint of run {state.run_id} could not "
                                            f"be read ({describe(exc)}); try again later") from None
        events = run_events(ctx.paths, state.run_id)
        windows = job_windows(events, run_idle_timeout(events, ctx.plan, state.arm))
        for alarm in guards.hour_bucket_alarm(read.records, windows):
            keys_found.append(f"{state.run_id}#{index}/{alarm['start']}")  # no "@" in generated text [AD125]
    if not keys_found:
        return len(targets)
    marker: dict[str, Any] | None = None
    with guards.Ledger.transaction(ctx.paths.ledger) as ledger:
        listed = _alarm_keys_listed(ledger)
        new = sorted(set(keys_found) - listed)
        if new:
            marker = ledger.add_marker("hour_bucket_alarm", account_label=ctx.account_label,
                                       run_id=new[0].split("#", 1)[0], t_wall=now, detail=" ".join(new))
    if marker is None:
        return len(targets)
    for run_id in sorted({key.split("#", 1)[0] for key in marker["detail"].split()}):
        log_marker_event(ctx.paths, run_id, marker, ctx.clock)
    ctx.notify("marker", arm=ctx.arm.id, model=ctx.model.key, status="hour_bucket_alarm")
    raise fail("hour_bucket_alarm", f"{len(marker['detail'].split())} hour bucket(s) of earlier bench endpoints carry "
                                    f"GPU charges with no job in or near them (marker {marker['id']}); stop everything "
                                    "and investigate before any run")


def _alarm_keys_listed(ledger: guards.Ledger) -> set[str]:
    """Every bucket key that an hour_bucket_alarm marker lists, acknowledged or not [L8]."""
    return {key for marker in ledger.markers if marker["reason"] == "hour_bucket_alarm"
            for key in str(marker["detail"]).split()}


# ---------------------------------------------------------------------------------------------
# Resolving a create whose answer was lost, or that RunPod refused [A3, AD29]


@dataclass(frozen=True)
class Resolution:
    resolution: str  # adopted, absent (cleared), ambiguous, or unresolved (the re-list itself failed)
    endpoint_id: str | None
    detail: str


def _list_with_retries(client: api.RunPodClient, clock: Any, *,
                       teardown: bool = False) -> tuple[list[dict[str, Any]] | None, BaseException | None]:
    """One complete list_endpoints, tried RELIST_TRIES times (a throttle waits at most
    THROTTLE_WAIT_CAP_S); (rows, None), or (None, the last error) when it kept failing.
    `teardown` skips the client's pre-emptive pause (a 429's hold still applies) [AD116]."""
    error: BaseException | None = None
    for attempt in range(RELIST_TRIES):
        try:
            return client.list_endpoints(teardown=teardown), None
        except (api.Throttled, api.ApiError, api.TransportError) as exc:
            error = exc
            if attempt < RELIST_TRIES - 1:
                wait = min(exc.wait_s, THROTTLE_WAIT_CAP_S) if isinstance(exc, api.Throttled) else RETRY_WAIT_S
                _nap(clock, wait)
    return None, error


def _adopt(client: api.RunPodClient, guard: guards.Guard, events: Any, clock: Any, row: Mapping[str, Any],
           name: str, *, detail: str, body_sha256: str | None) -> Resolution:
    endpoint_id = guard.allow(row, name, clock.time())  # strict: a failure keeps the pending create
    events.emit("create_unknown", name=name, resolution="adopted", detail=detail)
    response, form = _adopted_object(client, clock, endpoint_id, row)
    events.emit("endpoint_created", endpoint_id=endpoint_id, name=name, body_sha256=body_sha256,
                resolved_by="relist", response=response, response_form=form)
    return Resolution("adopted", endpoint_id, detail)


def resolve_pending_create(client: api.RunPodClient, guard: guards.Guard, events: Any, clock: Any, *,
                           body_sha256: str | None = None, settle_s: float = CREATE_SETTLE_S) -> Resolution:
    """Re-list and match the pending name exactly (or plus " -fb", guards.live_name_matches).

    One match is adopted through guard.allow; several are left to the owner; none, in two
    re-lists settle_s apart, proves the create absent and clears it (the detail ends with "nothing
    was created" [AD46]). A re-list that keeps failing logs relist_failed and create_unknown
    (unresolved) and leaves the pending create in the state file for `teardown --run`. The re-lists
    skip the client's pre-emptive pause (a 429's hold still applies) [AD116].
    """
    pending = guard.state.pending_create
    if pending is None:
        raise ValueError("no create is pending")
    name = pending["name"]
    empty_reads = 0
    while True:
        rows, error = _list_with_retries(client, clock, teardown=True)  # [AD116]
        if rows is None:
            detail = (f"the re-list failed ({describe(error) if error else 'no answer'}); the pending create stays in "
                      "the state file for teardown --run")
            events.emit("deviation", kind="relist_failed", detail=detail)
            events.emit("create_unknown", name=name, resolution="unresolved", detail=detail)
            return Resolution("unresolved", None, detail)
        matches = [row for row in rows if guards.live_name_matches(row.get("name"), name)]
        if len(matches) == 1:
            return _adopt(client, guard, events, clock, matches[0], name,
                          detail="exactly one endpoint carries the pending name; adopted", body_sha256=body_sha256)
        if len(matches) > 1:
            detail = (f"{len(matches)} endpoints carry the pending name; resolve them in the RunPod console, "
                      "then run teardown --run")
            events.emit("create_unknown", name=name, resolution="ambiguous", detail=detail)
            return Resolution("ambiguous", None, detail)
        empty_reads += 1
        if empty_reads >= 2:
            guard.clear_pending_create("two re-lists found no endpoint with the pending name")
            detail = f"no endpoint carries the pending name in two re-lists {settle_s:g} s apart; {NOTHING_CREATED}"
            events.emit("create_unknown", name=name, resolution="absent", detail=detail)
            return Resolution("absent", None, detail)
        _nap(clock, settle_s)


def resolve_refused_create(client: api.RunPodClient, guard: guards.Guard, events: Any, clock: Any, *,
                           status: int | None, body_sha256: str | None = None) -> Resolution:
    """A create POST answered 4xx (429 included) [AD29]: RunPod says nothing was created, but the
    pending create is cleared only once one complete list shows no endpoint with the pending name.
    One such endpoint is adopted (so teardown deletes it), several are left to the owner, and a
    list that keeps failing leaves the pending create for `teardown --run`. A clear writes no
    create_unknown (nothing was created); the others do, naming the HTTP status."""
    pending = guard.state.pending_create
    if pending is None:
        raise ValueError("no create is pending")
    name = pending["name"]
    answered = f"HTTP {status}" if status is not None else "a refusal"
    rows, error = _list_with_retries(client, clock)
    if rows is None:
        detail = (f"the create was answered {answered}, and the endpoint list that must show nothing was created "
                  f"failed ({describe(error) if error else 'no answer'}); the pending create stays for teardown --run")
        events.emit("deviation", kind="relist_failed", detail=detail)
        events.emit("create_unknown", name=name, resolution="unresolved", detail=detail)
        return Resolution("unresolved", None, detail)
    matches = [row for row in rows if guards.live_name_matches(row.get("name"), name)]
    if not matches:
        guard.clear_pending_create(f"the create was answered {answered} and a complete list shows no endpoint with the "
                                   "pending name")
        return Resolution("absent", None, f"the create was answered {answered}; {NOTHING_CREATED}")
    if len(matches) == 1:
        return _adopt(client, guard, events, clock, matches[0], name, body_sha256=body_sha256,
                      detail=f"the create was answered {answered}, yet exactly one endpoint carries the pending name; "
                             "adopted, so teardown deletes it")
    detail = (f"the create was answered {answered}, yet {len(matches)} endpoints carry the pending name; resolve them "
              "in the RunPod console, then run teardown --run")
    events.emit("create_unknown", name=name, resolution="ambiguous", detail=detail)
    return Resolution("ambiguous", None, detail)


def _run_throttle_detail(answered: int, held: int) -> str:
    """The `throttled` stop detail of run step 16c after the /run attempts ran out [AD128]: `answered`
    attempts RunPod refused with HTTP 429, `held` the client held for RunPod's rate limit without
    sending them (a Throttled with status None). A held attempt is never called a 429 answer, as
    AD83 words the create's."""
    if not held:
        return f"/run was refused with HTTP 429 {answered} time(s): RunPod refused the job"
    hold = (f"the client held /run for RunPod's rate limit {held} time(s) (its wait did not fit the time one call "
            "may sleep), so nothing was sent")
    if not answered:
        return f"{hold}; the job was not queued"
    return f"RunPod refused /run with HTTP 429 {answered} time(s), and {hold} those times; the job was not queued"


def _create_throttle_detail(answered: int, held: int) -> str:
    """The `throttled` stop detail of run step 12 after CREATE_THROTTLE_TRIES throttled creates:
    `answered` creates RunPod refused with HTTP 429, `held` the client held for RunPod's rate limit
    without sending them (a Throttled with status None [AD83]). A held create is never called a 429
    answer; either way nothing was created."""
    if not held:
        return f"the create was refused with HTTP 429 {answered} time(s): RunPod refused it; {NOTHING_CREATED}"
    hold = (f"the client held the create for RunPod's rate limit {held} time(s) (its wait did not fit the time one "
            "call may sleep), so nothing was sent")
    if not answered:
        return f"{hold}; {NOTHING_CREATED}"
    return f"RunPod refused the create with HTTP 429 {answered} time(s), and {hold} those times; {NOTHING_CREATED}"


def _adopted_object(client: api.RunPodClient, clock: Any, endpoint_id: str,
                    row: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """(response, response_form) for the endpoint_created of a re-list adoption.

    A re-list row carries only {id, name, workers}; the events table wants the same redacted
    object a 201 logs (env values already "<sha256:…>"), so the endpoint is read once more: form
    "object". If that read keeps failing, answers 404 or answers another id, the row is logged
    instead, with form "list_row", so a reader of the event knows the object is missing; the verify
    step reads the endpoint again and stops the run if it is wrong.
    """
    for _attempt in range(ADOPT_READ_TRIES):
        try:
            obj = client.get_endpoint(endpoint_id)
        except api.Throttled as exc:
            _nap(clock, min(exc.wait_s, THROTTLE_WAIT_CAP_S))
            continue
        except (api.ApiError, api.TransportError):
            _nap(clock, RETRY_WAIT_S)
            continue
        if isinstance(obj, Mapping) and obj.get("id") == endpoint_id:
            return dict(obj), RESPONSE_OBJECT
        break  # gone (404) or another id: nothing better than the row to log
    return dict(row), RESPONSE_LIST_ROW


# ---------------------------------------------------------------------------------------------
# Teardown [T1-T5, AD24, AD45]


def _spaced_wait(clock: Any, attempt: int, throttle_s: float | None) -> None:
    """max(TEARDOWN_RETRY_S[k-1], min(throttle wait, THROTTLE_WAIT_CAP_S)): one wait, not two [T2]."""
    spaced = TEARDOWN_RETRY_S[min(attempt, len(TEARDOWN_RETRY_S)) - 1]
    throttle = 0.0 if throttle_s is None else min(max(0.0, throttle_s), THROTTLE_WAIT_CAP_S)
    _nap(clock, max(spaced, throttle))


def final_list(client: api.RunPodClient, clock: Any) -> tuple[list[dict[str, Any]] | None, BaseException | None]:
    """[AD114] The complete list after a teardown (run step 22, teardown --run step 9): up to
    TEARDOWN_ATTEMPTS tries with teardown's spaced waits, skipping the client's pre-emptive pause
    [AD116]. (rows, None), or (None, the last error) when every try failed; an error that is not
    an API error is not retried."""
    error: BaseException | None = None
    for attempt in range(1, TEARDOWN_ATTEMPTS + 1):
        try:
            return client.list_endpoints(teardown=True), None
        except api.RunPodError as exc:
            error = exc
        except Exception as exc:  # noqa: BLE001 - not an API failure: a retry would not help
            return None, exc
        if attempt < TEARDOWN_ATTEMPTS:
            _spaced_wait(clock, attempt, error.wait_s if isinstance(error, api.Throttled) else None)
    return None, error


def write_missing_deletions(state: guards.RunState, events: Iterable[Mapping[str, Any]],
                            emit: Callable[..., Any]) -> int:
    """[AD115] An endpoint_deleted event, from the state's deleted entry (endpoint_id,
    deleted_wall, proof), for every deleted id that has no such event among `events` (the run's
    whole file): a kill or a failed best-effort write between Guard.confirm_deleted and the event
    loses it. Returns how many were written."""
    have = {e.get("endpoint_id") for e in events if isinstance(e, Mapping) and e.get("type") == "endpoint_deleted"}
    written = 0
    for entry in state.deleted:
        if entry["endpoint_id"] not in have:
            emit("endpoint_deleted", endpoint_id=entry["endpoint_id"], deleted_wall=entry["deleted_wall"],
                 proof=entry["proof"])
            written += 1
    return written


def unresolved_create_open(ledger: guards.Ledger, state: guards.RunState) -> bool:
    """[AD113] Whether the run's unresolved create (a 201 whose object the guard refused) still
    awaits the owner: it does until every teardown_incomplete marker of the run set at or after
    the create is acknowledged, and while there is none."""
    entry = state.unresolved_create
    if entry is None:
        return False
    markers = [m for m in ledger.markers
               if m["reason"] == "teardown_incomplete" and m["run_id"] == state.run_id and m["t_wall"] >= entry["t_wall"]]
    return not markers or any(m["ack"] is None for m in markers)


def unresolved_create_text(entry: Mapping[str, Any]) -> str:
    """The owner's instruction for an unresolved create [AD113]."""
    what = f"endpoint {entry['endpoint_id']}" if entry.get("endpoint_id") else "an endpoint (the answer carried no usable id)"
    return (f"an unresolved create: the create was answered 201 with {what}, but the guard refused to adopt it, so it "
            "is never deleted automatically; check it in the RunPod console and delete it there, then acknowledge "
            "this run's teardown_incomplete marker")


def _step(step: str, status: int | None, ok: bool, t_wall: float) -> dict[str, Any]:
    return {"step": step, "http_status": status, "ok": ok, "t_wall": t_wall}


def _workers_max(live: Mapping[str, Any]) -> Any:
    workers = live.get("workers")
    return workers.get("max") if isinstance(workers, Mapping) else None


def _guard_refusal(exc: BaseException) -> bool:
    return isinstance(exc, (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError))


def _identity_mismatch(exc: BaseException) -> bool:
    return isinstance(exc, guards.NotAllowed) and str(exc).startswith("account identity mismatch")


@dataclass
class _EndpointTeardown:
    """One endpoint's teardown: what was answered, the drain (once per teardown [T2]), the outcome."""

    endpoint_id: str
    steps: list[dict[str, Any]]
    patch_answered: bool = False
    drain_started: float | None = None
    drain_done: bool = False
    drain_s: float = 0.0
    attempts: int = 0
    deleted: bool = False
    vanished: bool = False
    proof: str | None = None


# Outcomes of one teardown attempt: done (deleted, vanished, refused or unconfirmed: no further
# attempt helps), retry (wait, then the next attempt), or again (the next attempt at once: nothing
# was sent, as after a pre-read 404).
_DONE, _RETRY, _AGAIN = "done", "retry", "again"


class Teardown:
    """Teardown as a loop of "re-read, then do the next missing step" (ARCHITECTURE "Teardown").

    It first resolves a pending create by exact name (strict state writes; an ambiguous result is
    left for the owner). Then, per alive endpoint (vanished ids included), up to TEARDOWN_ATTEMPTS
    attempts of: T1 a GET (an API 404 proves a deletion only for an id with a delete_sent entry;
    without one the id is marked vanished and left for `teardown --run --accept-vanished`); T2
    PATCH workers max 0 (a refused PATCH is a patch_refused deviation, and the DELETE still
    follows); T3 the drain, once per teardown, until a usable poll lists no possibly-billing row,
    an API 404 or drain_s; T4 the DELETE, whose delete_sent entry is saved by on_send right before
    the request goes out and whose answer is recorded; T5 the proof: GETs until an API 404, then a
    complete list without the id, then Guard.confirm_deleted and an endpoint_deleted event.

    A 404 is trusted only on an account that account_guard proved in this process (the run's
    preflight, or teardown_run's own check), with the account identity the guard was told. Event
    writes are best effort [T3]; the guard's "state file differs" ValueError propagates.
    on_worker_poll, when given, sees every drain poll as soon as it is answered: (rows or None,
    t_recv). The run feeds its spend guard there.
    """

    def __init__(self, client: api.RunPodClient, guard: guards.Guard, events: EventLog, clock: Any, *,
                 idle_timeout_s: int, drain_s: float, say: Callable[[str], None] | None = None,
                 body_sha256: str | None = None, settle_s: float = CREATE_SETTLE_S,
                 on_worker_poll: Callable[[list[dict[str, Any]] | None, float], None] | None = None,
                 bill_initializing: bool = True, uptime_lag_s: float = constants.UPTIME_LAG_S,
                 workers_max: int = WORKERS_MAX, run_id: str | None = None) -> None:
        self.client, self.guard, self.clock = client, guard, clock
        self.say = say or (lambda text: None)
        self.events = _BestEffortEvents(events, self.say)
        self.idle_timeout_s = idle_timeout_s
        self.drain_s = drain_s
        self.body_sha256 = body_sha256
        self.settle_s = settle_s
        self.on_worker_poll = on_worker_poll
        self.bill_initializing = bill_initializing
        self.uptime_lag_s = uptime_lag_s
        self.workers_max = workers_max
        self.run_id = run_id or guard.state.run_id
        self.save_failures = 0
        self.vanished: list[str] = []
        self.unconfirmed: list[str] = []

    @property
    def event_write_failures(self) -> int:
        return self.events.failures + self.save_failures

    def run(self, *, extra_steps: Mapping[str, Sequence[dict[str, Any]]] | None = None,
            resolve_pending: bool = True) -> bool:
        """Resolve a pending create, then tear down every endpoint not yet proven deleted; True when
        every endpoint is confirmed deleted and no create is pending."""
        state = self.guard.state
        if state.pending_create is not None and resolve_pending:
            result = resolve_pending_create(self.client, self.guard, self.events, self.clock,
                                            body_sha256=self.body_sha256, settle_s=self.settle_s)
            if result.resolution not in ("adopted", "absent"):
                self.say(f"pending create not resolved: {result.detail}")
        for endpoint_id in list(state.alive_ids()):
            self.endpoint(endpoint_id, list((extra_steps or {}).get(endpoint_id, ())))
        return not state.alive_ids() and state.pending_create is None

    def endpoint(self, endpoint_id: str, steps: list[dict[str, Any]]) -> bool:
        rec = _EndpointTeardown(endpoint_id, steps)
        while rec.attempts < TEARDOWN_ATTEMPTS:
            rec.attempts += 1
            outcome, wait_s = self._attempt(rec)
            if outcome == _DONE:
                break
            if outcome == _RETRY and rec.attempts < TEARDOWN_ATTEMPTS:
                self._wait(rec.attempts, wait_s)
        self.events.emit("teardown", endpoint_id=endpoint_id, steps=rec.steps, deleted=rec.deleted,
                         vanished=rec.vanished, proof=rec.proof, drain_s=rec.drain_s, attempts=rec.attempts,
                         event_write_failures=self.event_write_failures)
        word = "deleted" if rec.deleted else ("VANISHED (left for --accept-vanished)" if rec.vanished else "NOT finished")
        self.say(f"teardown of {endpoint_id}: {word}")
        return rec.deleted

    def _wait(self, attempt: int, throttle_s: float | None) -> None:
        """max(TEARDOWN_RETRY_S[k-1], min(throttle wait, THROTTLE_WAIT_CAP_S)): one wait, not two [T2]."""
        _spaced_wait(self.clock, attempt, throttle_s)

    def _note(self, rec: _EndpointTeardown, step: str, status: int | None, ok: bool) -> None:
        rec.steps.append(_step(step, status, ok, self.clock.time()))

    def _refused(self, rec: _EndpointTeardown, step: str, exc: BaseException) -> tuple[str, None]:
        self._note(rec, step, None, False)
        self.events.emit("deviation", kind="teardown_refused", endpoint_id=rec.endpoint_id,
                         detail=f"{step} refused by a guard ({type(exc).__name__}); the endpoint is left for the owner")
        return _DONE, None

    def _attempt(self, rec: _EndpointTeardown) -> tuple[str, float | None]:
        eid = rec.endpoint_id
        # T1: re-read.
        try:
            live = self.client.get_endpoint(eid, teardown=True)
        except (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError) as exc:
            return self._refused(rec, "get", exc)
        except api.Throttled as exc:
            self._note(rec, "get", exc.status, False)
            return _RETRY, exc.wait_s
        except (api.ApiError, api.TransportError) as exc:  # an edge 404 (UnexpectedResponse) included
            self._note(rec, "get", http_status(exc), False)
            return _RETRY, None
        if live is None:
            self._note(rec, "get", 404, True)
            if eid in self.guard.state.delete_sent_ids():
                return self._prove(rec, have_404=True)
            return self._vanish(rec)
        self._note(rec, "get", 200, True)
        # T2: scale to zero, unless a PATCH was answered already.
        if _workers_max(live) != 0 and not rec.patch_answered:
            try:
                self.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": self.idle_timeout_s}})
                self._note(rec, "patch", 200, True)
                rec.patch_answered = True
            except (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError) as exc:
                return self._refused(rec, "patch", exc)
            except api.Throttled as exc:
                self._note(rec, "patch", exc.status, False)
                rec.patch_answered = exc.status == 429
                self._patch_refused(rec, f"the PATCH to workers max 0 was throttled ({exc.status or 'not sent'})")
            except api.OutcomeUnknown as exc:
                self._note(rec, "patch", exc.status, False)
                return _RETRY, None
            except api.UnexpectedResponse as exc:  # an edge 404 on the pre-read: nothing was sent
                self._note(rec, "patch", exc.status, False)
                return _RETRY, None
            except api.ApiError as exc:
                self._note(rec, "patch", exc.status, False)
                if exc.status == 404:  # the pre-read's API 404: nothing was sent; T1 decides
                    return _AGAIN, None
                rec.patch_answered = True
                self._patch_refused(rec, f"RunPod refused the PATCH to workers max 0 with HTTP {exc.status}")
            except api.TransportError:
                self._note(rec, "patch", None, False)
                return _RETRY, None
        # T3: drain, once per teardown.
        if not rec.drain_done:
            self._drain(rec)
        # T4: DELETE, recorded in delete_sent right before it is sent.
        sent: list[float] = []

        def on_send() -> None:
            t_send = self.clock.time()
            sent.append(t_send)
            try:
                self.guard.record_delete_sent(eid, t_send)
            except OSError as exc:  # [T3] counted like a failed event write; the DELETE still goes
                self.save_failures += 1
                self.say(f"could not save the delete_sent entry: {describe(exc)}; the DELETE is sent anyway")

        try:
            self.client.delete_endpoint(eid, on_send=on_send)
        except (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError) as exc:
            return self._refused(rec, "delete", exc)
        except api.Throttled as exc:
            self._answered(eid, sent, exc.status)
            self._note(rec, "delete", exc.status, False)
            return _RETRY, exc.wait_s
        except api.OutcomeUnknown as exc:
            self._answered(eid, sent, exc.status)
            self._note(rec, "delete", exc.status, False)
            return _RETRY, None
        except api.UnexpectedResponse as exc:  # an edge 404 on the pre-read: nothing was sent
            self._note(rec, "delete", exc.status, False)
            return _RETRY, None
        except api.ApiError as exc:
            self._note(rec, "delete", exc.status, False)
            if not sent and exc.status == 404:  # the pre-read's API 404: nothing was sent; T1 decides
                return _AGAIN, None
            self._answered(eid, sent, exc.status)
            self.events.emit("deviation", kind="teardown_error", endpoint_id=eid,
                             detail=f"RunPod refused the DELETE with HTTP {exc.status}; it is retried after the "
                                    "spaced wait")
            return _RETRY, None
        except api.TransportError:
            self._note(rec, "delete", None, False)
            return _RETRY, None
        self._answered(eid, sent, 204)
        self._note(rec, "delete", 204, True)
        # T5: the proof.
        return self._prove(rec, have_404=False)

    def _patch_refused(self, rec: _EndpointTeardown, detail: str) -> None:
        self.events.emit("deviation", kind="patch_refused", endpoint_id=rec.endpoint_id,
                         detail=detail + "; teardown goes on to the drain and the DELETE")

    def _answered(self, endpoint_id: str, sent: Sequence[float], status: int | None) -> None:
        """The DELETE's answer into its delete_sent entry [AD45]; nothing when it was never sent or
        no answer arrived. A failed save is counted, as a failed event write is [T3]."""
        if not sent or status is None or not (100 <= status <= 599):
            return
        try:
            self.guard.record_delete_answer(endpoint_id, sent[-1], status)
        except OSError as exc:
            self.save_failures += 1
            self.say(f"could not save the DELETE's answer: {describe(exc)}")

    def _drain(self, rec: _EndpointTeardown) -> None:
        """T3: poll the workers every DRAIN_POLL_S until a usable poll (200, a list, not
        status-unreliable) lists no possibly-billing row, an API 404 (the endpoint is gone), or the
        drain time used reaches drain_s, checked before every poll. Failed and status-unreliable
        polls never end it. Every poll is a `workers` event (phase drain) and goes to on_worker_poll."""
        eid = rec.endpoint_id
        rec.drain_started = self.clock.time() if rec.drain_started is None else rec.drain_started
        status: int | None = None
        while True:
            if self.clock.time() - rec.drain_started >= self.drain_s:
                self._note(rec, "drain", status, False)
                break
            wait = DRAIN_POLL_S
            rows: list[dict[str, Any]] | None = None
            summary: Any = None
            gone = False
            try:
                answer = self.client.list_workers(eid, teardown=True, max_sleep_s=POLL_MAX_SLEEP_S)
            except api.Throttled as exc:
                status = 429
                wait = max(0.0, min(exc.wait_s, self.drain_s - (self.clock.time() - rec.drain_started)))
            except (api.ApiError, api.TransportError) as exc:
                status = http_status(exc)
            else:
                if answer is None:
                    status, gone = 404, True
                else:
                    status = 200
                    summary, rows = project_workers(answer)
            t_recv = self.clock.time()
            unreliable = rows is not None and workerstate.status_unreliable(rows, self.workers_max)
            self.events.emit("workers", endpoint_id=eid, http_status=status, summary=summary, workers=rows,
                             phase=constants.POLL_PHASE_DRAIN, t_recv=t_recv, status_unreliable=unreliable,
                             n_running=None if rows is None else _n_running(rows))
            if self.on_worker_poll is not None:
                self.on_worker_poll(rows, t_recv)
            if gone:
                self._note(rec, "drain", 404, True)
                break
            if rows is not None and not unreliable and not any(
                    workerstate.possibly_billing(row, t_recv, bill_initializing=self.bill_initializing,
                                                 lag_s=self.uptime_lag_s) for row in rows):
                self._note(rec, "drain", 200, True)
                break
            left = self.drain_s - (self.clock.time() - rec.drain_started)
            if left <= 0:
                self._note(rec, "drain", status, False)
                break
            _nap(self.clock, min(wait, left) if wait > 0 else min(DRAIN_POLL_S, left))
        rec.drain_done = True
        rec.drain_s = self.clock.time() - rec.drain_started

    def _prove(self, rec: _EndpointTeardown, *, have_404: bool) -> tuple[str, float | None]:
        """T5: GETs until an API 404 (AWAIT_404_TRIES reads, DELETE_POLL_S apart), then one complete
        list; the id absent -> confirm_deleted (proof delete_404_relist) and endpoint_deleted."""
        eid = rec.endpoint_id
        if not have_404:
            for _ in range(AWAIT_404_TRIES):
                try:
                    live = self.client.get_endpoint(eid, teardown=True)
                except (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError) as exc:
                    return self._refused(rec, "get", exc)
                except api.Throttled as exc:
                    self._note(rec, "get", exc.status, False)
                    _nap(self.clock, max(DELETE_POLL_S, min(exc.wait_s, THROTTLE_WAIT_CAP_S)))
                    continue
                except (api.ApiError, api.TransportError) as exc:
                    self._note(rec, "get", http_status(exc), False)
                    _nap(self.clock, DELETE_POLL_S)
                    continue
                if live is None:
                    self._note(rec, "get", 404, True)
                    break
                self._note(rec, "get", 200, True)
                _nap(self.clock, DELETE_POLL_S)
            else:
                return _RETRY, None
        try:
            rows = self.client.list_endpoints(teardown=True)  # [AD116]
        except api.Throttled as exc:
            self._note(rec, "list", exc.status, False)
            return _RETRY, exc.wait_s
        except (api.ApiError, api.TransportError) as exc:
            self._note(rec, "list", http_status(exc), False)
            return _RETRY, None
        listed = any(isinstance(row, Mapping) and row.get("id") == eid for row in rows)
        self._note(rec, "list", 200, not listed)
        if listed:
            return _RETRY, None
        deleted_wall = self.clock.time()
        try:
            self.guard.confirm_deleted(eid, deleted_wall=deleted_wall, proof="delete_404_relist")
        except guards.NotAllowed as exc:
            if _identity_mismatch(exc):
                self.unconfirmed.append(eid)
                self.events.emit("deviation", kind="account_mismatch", endpoint_id=eid,
                                 detail="the account identity read in this process does not match the one recorded "
                                        "at run start, so the deletion is not confirmed (teardown --run "
                                        "--accept-identity)")
                return _DONE, None
            return self._refused(rec, "confirm", exc)
        except OSError as exc:
            self.unconfirmed.append(eid)
            self.events.emit("deviation", kind="deleted_unconfirmed", endpoint_id=eid,
                             detail=f"the deletion was proven but could not be saved ({describe(exc)}); the next "
                                    "teardown --run proves it again")
            return _DONE, None
        rec.deleted, rec.proof = True, "delete_404_relist"
        self.events.emit("endpoint_deleted", endpoint_id=eid, deleted_wall=deleted_wall, proof="delete_404_relist")
        return _DONE, None

    def _vanish(self, rec: _EndpointTeardown) -> tuple[str, None]:
        """T1: an API 404 for an id with no delete_sent entry proves nothing (RunPod answers 404 for
        an endpoint it lost track of, or that another account holds): mark it vanished [T4.1]."""
        eid = rec.endpoint_id
        try:
            self.guard.mark_vanished(eid, self.clock.time())
        except guards.NotAllowed as exc:
            return self._refused(rec, "vanished", exc)
        except OSError as exc:
            self.save_failures += 1
            self.say(f"could not save the vanished entry: {describe(exc)}")
        rec.vanished = True
        self.vanished.append(eid)
        command = f"teardown --run {self.run_id} --accept-vanished"
        self.events.emit("deviation", kind="vanished", endpoint_id=eid,
                         detail=f"a GET answered 404 although no DELETE was sent to the endpoint; it counts as alive "
                                f"until `{command}` proves it gone")
        return _DONE, None


def _n_running(rows: Iterable[Any]) -> int:
    return sum(1 for row in rows if workerstate.status_of(row) == "RUNNING")


# ---------------------------------------------------------------------------------------------
# Signals


class _SignalGuard:
    """SIGTERM, SIGHUP and SIGINT handlers that raise SignalReceived, and the old handlers restored after.

    defer() makes later signals only record themselves: teardown runs in `finally`, and a second
    Ctrl-C must not abandon a live endpoint halfway (SIGKILL still can).
    """

    def __init__(self, install: bool) -> None:
        self.install = install
        self.deferred = False
        self.received: list[int] = []
        self._previous: dict[int, Any] = {}

    def install_handlers(self) -> None:
        if not self.install:
            return
        for name in ("SIGTERM", "SIGHUP", "SIGINT"):
            signum = getattr(signal, name, None)
            if signum is not None:
                self._previous[signum] = signal.signal(signum, self._handle)

    def _handle(self, signum: int, frame: Any) -> None:
        self.received.append(signum)
        if not self.deferred:
            raise SignalReceived(signum)

    def defer(self) -> None:
        self.deferred = True

    def restore(self) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()


# ---------------------------------------------------------------------------------------------
# The run loop (run steps 11 to 23)


RULE_CONSTANTS = {
    "uptime_lag_s": constants.UPTIME_LAG_S, "start_allowance_s": constants.START_ALLOWANCE_S,
    "steady_idle_s": constants.STEADY_IDLE_S, "pickup_stall_extra_s": constants.PICKUP_STALL_EXTRA_S,
    "status_lost_s": constants.STATUS_LOST_S, "max_poll_gap_s": constants.MAX_POLL_GAP_S,
    "idle_tolerance_s": constants.IDLE_TOLERANCE_S, "clock_slack_s": constants.CLOCK_SLACK_S,
    "cold_pull_initializing_s": constants.COLD_PULL_INITIALIZING_S, "advance_window_s": constants.ADVANCE_WINDOW_S,
    "cold_pull_min_polls": constants.COLD_PULL_MIN_POLLS, "initializing_stretch_s": constants.INITIALIZING_STRETCH_S,
}
FINGERPRINT_BODIES = ("status", "workers", "worker_row", "workers_summary")


@dataclass(frozen=True)
class RunSpec:
    """One approved run: who, what, the exact body and payload it ships, and the provenance its
    approval document binds (run_start records all of it)."""

    arm: str
    model: str
    account_label: str
    run_id: str
    approval_token: str
    token_attempt: int
    payload: payload.Payload
    body: dict[str, Any]
    protocol_sha256: str
    plan_sha256: str
    protocol_confirmatory_sha256: str = ""
    code: gates.CodeFingerprint | None = None
    commit: str = ""
    freeze: dict[str, Any] | None = None
    cannot_run: tuple[dict[str, str], ...] = ()
    approval_doc: dict[str, Any] | None = None
    simulate: bool = False
    gates_skipped: frozenset[str] = frozenset()
    interpreter: dict[str, Any] = field(default_factory=dict)
    confirmation: str = "typed"  # how step 9 was passed: typed, standing or simulate [AD162]
    standing_sha256: str | None = None  # of the standing approval, when that was how


@dataclass
class _Job:
    seq: int
    job_id: str
    role: str
    episode: int
    submit_wall: float
    t_ans: float
    attempts: int
    last_status: str | None = None
    last_200: float | None = None
    not_found: list[str] = field(default_factory=list)  # "api" or "edge" per consecutive /status 404
    pickup_status_seen: bool = False
    stall_from: float | None = None  # P0 of the first confirmed awake pair after the submit [AD35]
    fate_unknown: bool = False
    jump: clockmod.Jump = field(default_factory=clockmod.Jump)
    woke_mono: float | None = None  # monotonic time of the last host sleep detected with the job open [AD121]


@dataclass
class _Done:
    body: dict[str, Any] | None
    status: str | None
    terminal_wall: float  # when the terminal (or cancel, or fifth 404) answer arrived: "seen"
    censored: bool = False
    fate: str = "known"
    note: str | None = None
    pickup_seen: bool = False


@dataclass(frozen=True)
class _StatusRead:
    code: int | None
    body: Any
    api_404: bool | None  # True: an API 404; False: a 404 without the API's error body; None: no 404
    throttle: api.Throttled | None = None


def globals_settings(g: config.Global) -> dict[str, Any]:
    """The plan's [global] in force, without the prompts (run_start.globals)."""
    out = {}
    for item in dataclasses.fields(g):
        if item.name == "prompts":
            continue
        value = getattr(g, item.name)
        out[item.name] = list(value) if isinstance(value, tuple) else value
    return out


class RunLoop:
    """Run steps 11 to 23 for one approved, preflighted run whose planned state is saved
    (ARCHITECTURE "Run sequence"). start() is step 11; run() steps 12 to 23, and returns the final
    status: completed, stopped or error. Teardown always runs, in `finally`.

    It takes (client, guard, clock, plan, private, paths), so tests drive it with a scripted
    transport and clock.FakeClock.
    """

    def __init__(self, client: api.RunPodClient, guard: guards.Guard, clock: Any, plan: config.Plan,
                 private: config.Private, paths: Paths, *, spec: RunSpec, preflight: PreflightResult,
                 say: Callable[[str], None] | None = None, notify: Callable[..., bool] | None = None) -> None:
        self.client, self.guard, self.clock = client, guard, clock
        self.plan, self.private, self.paths = plan, private, paths
        self.spec, self.pre = spec, preflight
        self.say = say or (lambda text: None)
        self.notify = notify or _notify_nothing
        self.arm = config.resolve_arm(plan, spec.arm)
        self.model = plan.models[spec.model]
        self.account = private.accounts[spec.account_label]
        self.g = plan.global_
        self.episodes = config.schedule(self.arm, plan)
        self.policy = job_policy(self.g, self.model)
        self.body_sha256 = sha256_json(spec.body)
        self.spend: guards.SpendGuard | None = None
        self.events: EventLog | None = None
        self.detector = clockmod.SleepDetector(clock=clock)
        self.rng = random.Random(slow_poll_seed(spec.run_id))  # one draw per slow interval, in poll order [AD61]
        self.awake = workerstate.AwakeFlags()  # the driver's own flags, for the pickup stall [AD35]
        self.caps = dict(preflight.caps)
        self.endpoint_id: str | None = None
        self.verified_wall: float | None = None
        self.open_job: _Job | None = None
        self.job_seq = 0
        self.consecutive_failures = 0
        self.censored_starts = 0
        self.pause_until: float | None = None  # no submit before this (a CUDA fault's exiting process)
        self.pause_cause = ""
        self.last_submit_wall: float | None = None
        self.last_poll_t: float | None = None  # t_recv of the previous worker poll (created_wall first)
        self.next_worker_poll = math.inf
        self.fast_gap = False  # a gap of at most fast_window_s between an episode's last job and the next submit
        self.in_hold = False
        self.throttled_since: float | None = None
        self.unhealthy_since: dict[str, float] = {}
        self.pending_ambiguous = False
        self.create_origin: float | None = None  # t_wall of the pending create whose POST made the endpoint [AD112]
        self.balance_warned = False
        self.stop_reason: str | None = None
        self.stop_markers: list[dict[str, Any]] | None = None
        self.status: str | None = None
        self.teardown_ok: bool | None = None
        self.gap_jump = clockmod.Jump()  # host sleep and wall steps the next gap event reports [S15]
        self.scheduled_from: float | None = None
        self.end_source = "verified"
        self.seen_lag: float | None = None
        self.last_picked: tuple[float, float | None] | None = None  # (submit_wall, platform end) [M8]
        self.fingerprints: dict[str, set[str]] = {name: set() for name in FINGERPRINT_BODIES}
        self.worker_statuses: set[str] = set()
        self.novel_seen: set[tuple[str, str]] = set()
        self.event_write_failures = 0
        self.unfinished_reason = ""

    # -- step 11 -------------------------------------------------------------------------------

    def start(self) -> None:
        """Run step 11, inside Ledger.transaction [T6, L1, L8, H2]: the token unused, the attempt,
        the approval document rebuilt again, no unacknowledged marker, no other active run, for E0
        and E1 the pilot-repeat check [AD47, AD62], the caps from committed(now) and
        SpendGuard.preflight; for E2-E4 the freeze record [AD1, AD49]; then add_run. If anything
        refuses, the planned state moves to state/runs/closed/ and DriverError says why (exit 2, or
        1 for the budget). Then run_start [AD2, AD61, AD67], state status running, and a
        freeze_moved deviation when the tag was re-pointed [AD49]. If anything raises after add_run
        (a signal included), the record closes as error with observed_final true: no POST precedes
        run(), so nothing can exist [AD111]."""
        spec, pre, arm, g = self.spec, self.pre, self.arm, self.g
        skip = spec.gates_skipped
        moved: tuple[dict[str, Any], dict[str, Any]] | None = None
        try:
            with guards.Ledger.transaction(self.paths.ledger) as ledger:
                now = self.clock.time()
                if ledger.token_used(spec.approval_token):
                    raise DriverError("refused: the approval token was used by another run meanwhile")
                try:
                    attempt = ledger.next_attempt(arm.id, spec.model)
                except guards.NotAllowed as exc:
                    raise DriverError(f"refused: {exc}") from None
                if attempt != spec.token_attempt:
                    raise DriverError(f"refused: the next attempt of {arm.id} {spec.model} is now {attempt}, not the "
                                      f"token's {spec.token_attempt}; run `plan` again")
                if spec.approval_doc is not None:
                    _rebuilt, differ = rebuild_document(self.paths, self.plan, arm, spec.model, self.private,
                                                        spec.approval_doc, attempt=attempt, skip=skip,
                                                        handler_sha256=spec.payload.sha256)
                    if differ:
                        raise DriverError(f"refused: the approval document no longer matches: {', '.join(differ)}")
                unacked = ledger.unacked_markers()
                if unacked:
                    raise DriverError(f"refused: unacknowledged stop-everything marker(s): {marker_list(unacked)}")
                states = guards.load_all_states(self.paths.state)
                active = guards.active_runs(ledger, states, exclude_run_id=spec.run_id)
                if active:
                    raise DriverError(f"refused: run(s) {', '.join(active)} became active meanwhile")
                if arm.id in constants.PILOT_ARMS:
                    problem = gates.pilot_repeat_problem(
                        arm.id, spec.account_label, ledger=ledger,
                        run_starts=run_starts_of(self.paths, (r["run_id"] for r in ledger.runs)),
                        protocol_sha256=spec.protocol_sha256, code_sha256=spec.code.sha256 if spec.code else "")
                    if problem is not None:
                        raise DriverError(problem)
                self.caps = caps_now(ledger, states, self.plan, arm, now, exclude_run_id=spec.run_id)
                self.spend = guards.SpendGuard(
                    self.caps["cap_usd"], pre.worst_rate_usd_s, allowed_types=pre.allowed_types,
                    workers_max=WORKERS_MAX, idle_timeout_s=arm.idle_timeout_s, clock=self.clock,
                    drain_reserve_s=g.teardown_drain_s, scale_down_stop_s=g.scale_down_stop_s,
                    bill_initializing=g.bill_initializing, uptime_lag_s=constants.UPTIME_LAG_S)
                try:
                    self.spend.preflight(pre.projection.usd)
                except guards.SpendStop as exc:
                    raise DriverError(f"refused: {exc}", EXIT_FAILED) from None
                if arm.id in constants.CONFIRMATORY_ARMS and "freeze" not in skip and spec.freeze is not None:
                    record = ledger.freeze_record()
                    if record is not None and ledger.freeze_moved(spec.freeze):
                        moved = (record, dict(spec.freeze))
                    try:
                        ledger.record_freeze(spec.freeze, run_id=spec.run_id, t_wall=now)
                    except guards.NotAllowed as exc:
                        raise DriverError(f"refused: {exc}") from None
                try:
                    ledger.add_run(spec.run_id, arm.id, spec.model, spec.account_label, spec.approval_token,
                                   pre.projection.usd, worst_rate_usd_s=pre.worst_rate_usd_s,
                                   drain_reserve_usd=self.spend.drain_reserve_usd, observed_wall=now)
                except guards.NotAllowed as exc:
                    raise DriverError(f"refused: {exc}") from None
        except Exception:
            self._close_planned()
            raise
        self.events = EventLog(self.paths.events(spec.run_id), spec.run_id, self.clock)
        try:
            self.events.emit("run_start", **self._run_start_fields())
            self._log_unpriced_types()
            self.guard.set_status("running")
            if moved is not None:
                self._log_freeze_moved(*moved)
        except BaseException:
            with contextlib.suppress(Exception):  # nothing was sent yet: the record is final [AD111]
                self._ledger(status="error", observed_final=True)
            raise
        self.say(f"run {spec.run_id} started ({spec.arm} / {spec.model})")

    def _close_planned(self) -> None:
        """A run refused in step 11 never started: its planned state moves to state/runs/closed/ [T6]."""
        source = self.paths.state_file(self.spec.run_id)
        target = self.paths.closed_state_file(self.spec.run_id)
        try:
            if source.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
        except OSError as exc:
            self.say(f"could not close the planned state ({describe(exc)}); teardown --run closes it")

    def _run_start_fields(self) -> dict[str, Any]:
        spec, pre, model, g = self.spec, self.pre, self.model, self.g
        interval = gates.clock_offset_interval(self.client.last_date)
        return {
            "arm": self.arm.id, "model": spec.model, "account_label": spec.account_label,
            "plan_sha256": spec.plan_sha256, "protocol_sha256": spec.protocol_sha256,
            "handler_sha256": spec.payload.sha256, "approval_token": spec.approval_token,
            "token_attempt": spec.token_attempt, "driver_version": __version__, "simulate": bool(spec.simulate),
            "rates": dict(pre.rates), "unpriced_types": list(pre.unpriced_types), "rates_sha256": pre.rates_sha256,
            "allowed_types": list(pre.allowed_types), "worst_rate_usd_s": pre.worst_rate_usd_s,
            "settings": self.arm.settings(),
            "bounds": {"start_max_s": model.start_max_s, "run_max_s": model.run_max_s,
                       "expected_start_s": model.expected_start_s, "expected_run_s": model.expected_run_s,
                       "noop_max_s": g.noop_max_s, "margin": g.projection_margin},
            "caps": dict(self.caps), "projected_worst_usd": pre.projection.usd, "expected_usd": pre.expected_usd,
            "code_sha256": spec.code.sha256 if spec.code else None,
            "code_files": dict(spec.code.files) if spec.code else {},
            "commit": spec.commit,
            "freeze": None if spec.freeze is None else json.loads(json.dumps(spec.freeze)),
            "clock_offset_s": None if interval is None else [interval[0], interval[1]],
            "interpreter": dict(spec.interpreter),
            "globals": globals_settings(g),
            "rule_constants": dict(RULE_CONSTANTS),
            "workers_max": WORKERS_MAX,
            "gates_skipped": sorted(spec.gates_skipped),
            "protocol_confirmatory_sha256": spec.protocol_confirmatory_sha256,
            "slow_poll_seed": slow_poll_seed(spec.run_id),
            "cannot_run": [dict(entry) for entry in spec.cannot_run],
            "confirmation": spec.confirmation,
            "standing_sha256": spec.standing_sha256,
        }

    def _log_unpriced_types(self) -> None:
        """PROTOCOL 4: an excluded pool type without a serverless price is recorded, once per run.

        It is outside the worst rate, which is safe only because a worker placed on it is
        outside allowed_types and stops the run (SpendGuard, unexpected_gpu).
        """
        for type_id in self.pre.unpriced_types:
            self.events.emit("deviation", kind="unpriced_excluded_type",
                             detail=f"excluded GPU type {type_id} has no serverless price in the catalog; it is left "
                                    "out of the worst rate, and a worker placed on it stops the run")

    def _log_freeze_moved(self, record: Mapping[str, Any], freeze: Mapping[str, Any]) -> None:
        """[AD49] The ledger's freeze record has this tag and PROTOCOL.md hash but another tag commit:
        the run goes on, and the deviation names both commits (12 hex) and the analysis files whose
        hash differs between the first freeze (the run_start of the run the record names) and this one."""
        first = first_run_start(run_events(self.paths, str(record.get("run_id")))) or {}
        first_files = ((first.get("freeze") or {}).get("tag_code_files") or {}) if isinstance(first, Mapping) else {}
        own_files = freeze.get("tag_code_files") or {}
        changed = [path for path in ANALYSIS_FILES if first_files.get(path) != own_files.get(path)]
        self.events.emit(
            "deviation", kind="freeze_moved",
            detail=f"the confirmatory tag {freeze.get('tag')} points at commit {str(freeze.get('tag_commit'))[:12]}, "
                   f"while the ledger's freeze record keeps {str(record.get('tag_commit'))[:12]} (same PROTOCOL.md); "
                   "analysis files changed between them: " + (", ".join(changed) if changed else "none"))

    # -- steps 12 to 23 ----------------------------------------------------------------------

    def run(self, signals: _SignalGuard | None = None) -> str:
        status = "error"
        try:
            self._create()
            self._verify()
            if self.arm.hold_s is not None:
                self._hold()
            else:
                self._episodes()
            status = "completed"
        except (_Stop, guards.SpendStop) as stop:
            status = self._stopped(stop.reason, stop.detail, getattr(stop, "markers", None))
        except SignalReceived as sig:
            status = self._stopped("signal", f"received {sig.name}")
        except KeyboardInterrupt:
            status = self._stopped("signal", "received SIGINT")
        except Exception as exc:
            self._log_stop("error", describe(exc))
            status = "error"
        finally:
            if signals is not None:
                signals.defer()
            status = self._wrap_up(status)
        return status

    def _create(self) -> None:
        """Step 12 [A3, AD29, AD55, AD83]: the pending name saved first (strict), then one POST.

        A lost answer is resolved by re-listing the exact name (adopted: the run goes on). A 4xx
        or a 429 first needs one complete list without the name before the pending create is
        cleared; a cleared 429 is retried after its wait, CREATE_THROTTLE_TRIES times in all.
        A Throttled with status None was raised before sending, because the client's own hold for
        RunPod's rate limit did not fit max_sleep_s: the platform caused it, so it is handled like a
        429 except that nothing needs listing (nothing was sent): clear_pending_create, the same
        retry, then stop throttled, with a detail that says the client held the create and never
        claims a 429 answer [AD83]. Anything else raised before the POST was sent clears the
        pending create and stops (error). W's first interval counts from the pending create's
        t_wall on every path that records the endpoint (201, lost answer, refused but applied)
        [AD112]; a 201 whose object guard.allow refuses is an unresolved create [AD113].
        """
        name = self.spec.body["name"]
        answered = held = 0  # create attempts answered 429 by RunPod / held by the client, nothing sent
        for attempt in range(1, CREATE_THROTTLE_TRIES + 1):
            t_pending = self.clock.time()
            self.guard.record_pending_create(name, t_pending)
            self.create_origin = t_pending  # the endpoint cannot exist earlier: W counts from here [AD112]
            self.events.emit("create_pending", name=name, body_sha256=self.body_sha256)
            try:
                obj = self.client.create_endpoint(self.spec.body)
            except api.OutcomeUnknown as exc:
                self.say(f"the create's answer was lost ({exc.reason}); re-listing by exact name")
                result = resolve_pending_create(self.client, self.guard, self.events, self.clock,
                                                body_sha256=self.body_sha256)
                if result.resolution == "adopted" and result.endpoint_id is not None:
                    self._created(result.endpoint_id, t_pending)  # [AD112]
                    return
                self.pending_ambiguous = result.resolution == "ambiguous"
                raise _Stop("create_unknown", result.detail) from None
            except (api.Throttled, api.ApiError) as exc:
                status = http_status(exc)
                if isinstance(exc, api.Throttled) and exc.status is None:  # [AD83] nothing was sent: no list
                    held += 1
                    self.guard.clear_pending_create("the create was not sent: the client held it for RunPod's rate "
                                                    "limit longer than one call may sleep")
                    result = Resolution("absent", None, f"the create was not sent; {NOTHING_CREATED}")
                else:
                    result = resolve_refused_create(self.client, self.guard, self.events, self.clock, status=status,
                                                    body_sha256=self.body_sha256)
                if result.resolution == "unresolved":
                    raise _Stop("throttled" if status == 429 else "create_unknown", result.detail) from None
                if result.resolution != "absent":
                    self.pending_ambiguous = result.resolution == "ambiguous"
                    if result.resolution == "adopted" and result.endpoint_id is not None:
                        self._created(result.endpoint_id, t_pending)  # W covers it from its creation [AD112]
                    raise _Stop("create_unknown", result.detail) from None
                if not isinstance(exc, api.Throttled):
                    raise _Stop("error", f"RunPod refused the create with HTTP {status} ({exc}); "
                                         f"{NOTHING_CREATED}") from None
                if exc.status is not None:
                    answered += 1
                stop = attempt == CREATE_THROTTLE_TRIES
                self.events.emit("throttled", path=exc.path, wait_s=exc.wait_s, action="stopped" if stop else "waited")
                if stop:
                    raise _Stop("throttled", _create_throttle_detail(answered, held)) from None
                self._log_jump(self._wait_plain(min(exc.wait_s, THROTTLE_WAIT_CAP_S)), None)
                continue
            except Exception as exc:  # raised before the POST was sent: a guard or body rule, encoding
                self.guard.clear_pending_create(f"the create was not sent ({type(exc).__name__})")
                raise _Stop("error", f"the create was not sent: {describe(exc)}; {NOTHING_CREATED}") from None
            created_wall = self.clock.time()
            try:
                endpoint_id = self.guard.allow(obj, name, created_wall)
            except (guards.NotAllowed, guards.ProductionTouch) as exc:
                self._unresolved_create(obj, exc)  # raises _Stop [AD113]
            self.events.emit("endpoint_created", endpoint_id=endpoint_id, name=name, body_sha256=self.body_sha256,
                             resolved_by="201", response=obj, response_form=RESPONSE_OBJECT)
            self._created(endpoint_id, t_pending)  # [AD112]
            return

    def _unresolved_create(self, obj: Any, exc: BaseException) -> None:
        """[AD113] A 201 is proof of creation, whatever name RunPod stored: when guard.allow refuses
        the answered object, the answered id is kept in the state's unresolved_create (strict; the
        pending create moves there, so no re-list by name can later call the create absent), and the
        run stops create_unknown (unresolved), never "nothing was created". Nothing deletes or
        adopts that id; _wrap_up leaves the teardown unfinished with a marker that names it."""
        answered = obj.get("id") if isinstance(obj, Mapping) else None
        self.pending_ambiguous = True  # if the save below fails, no re-list by name may clear the pending create
        entry = self.guard.record_unresolved_create(answered)
        detail = f"{unresolved_create_text(entry)} (the guard said: {describe(exc)})"
        self.events.emit("create_unknown", name=entry["name"], resolution="unresolved", detail=detail)
        raise _Stop("create_unknown", detail)

    def _created(self, endpoint_id: str, created_wall: float) -> None:
        """Record the run's endpoint; created_wall is W's origin, the pending create's t_wall [AD112]."""
        self.endpoint_id = endpoint_id
        self.last_poll_t = created_wall  # the first worker poll's interval counts from the creation
        self.say(f"endpoint {endpoint_id} created")

    def _w_origin(self, t_recv: float) -> float:
        """[AD112] W's origin when no worker poll preceded (an endpoint adopted during the teardown):
        the pending create's t_wall of the POST that made it, else the state's earliest created_wall."""
        if self.create_origin is not None:
            return min(self.create_origin, t_recv)
        walls = [entry["created_wall"] for entry in self.guard.state.created]
        return min(walls + [t_recv])

    def _verify(self) -> None:
        """Step 13 [T4.6, A6]: the plaintext read-back, compared with what was sent; the env values
        are dropped at once. A 404 or failed read is retried 3 times, after 5, 10 and 20 s. Once the
        endpoint is verified, the scale-down rule's idle clock starts (mark_idle)."""
        endpoint_id = self.endpoint_id
        if endpoint_id is None:
            raise _Stop("error", "no endpoint to verify")
        raw: Any = None
        error: BaseException | None = None
        for attempt in range(VERIFY_READ_TRIES):
            wait = VERIFY_RETRY_S[min(attempt, len(VERIFY_RETRY_S) - 1)]
            try:
                raw = self.client.get_endpoint_raw_env(endpoint_id)
                error = None
                if raw is not None:
                    break
            except api.Throttled as exc:
                error = exc
                wait = max(wait, min(exc.wait_s, THROTTLE_WAIT_CAP_S))
            except (api.ApiError, api.TransportError) as exc:
                error = exc
            if attempt < VERIFY_READ_TRIES - 1:
                self._log_jump(self._wait_plain(wait), None)
        if error is not None:
            verified = {key: None for key in bodies.VERIFIED_FIELDS}
            verified.update(ok=False, problems=[f"the read-back failed: {describe(error)}"], cmd_ok=False,
                            payload_ok=False, image_ok=False, scaling_ok=False, type_ok=False, registry_ok=False)
        else:
            verified = bodies.verify_endpoint(raw, self.spec.body, self.spec.payload)
        raw = None  # never logged, printed or kept
        verified = {**verified, "endpoint_id": endpoint_id}
        self.events.emit("endpoint_verified", **verified)
        self.verified_wall = self.clock.time()
        if not verified["ok"]:
            raise _Stop("verify_failed", "; ".join(verified["problems"])[:500] or "the read-back did not match")
        self.spend.mark_idle(self.verified_wall)

    def _hold(self) -> None:
        """Step 14, E0's hold [ST1]: the marker check and the cap update, a balance check, then a
        wait of hold_s after verification while every stop rule applies (fast worker polls for
        fast_window_s after verification, then the drawn slow intervals), and a balance check."""
        self.in_hold = True
        self._marker_check()
        self._cap_update()
        self._balance_check()
        self.next_worker_poll = self.clock.time()
        self._log_jump(self._wait_until(self.verified_wall + float(self.arm.hold_s)), None)
        self._balance_check()

    def _episodes(self) -> None:
        """Step 15 [ST8, M8, AD13, AD16]: per episode, the marker check, the cap update and a balance
        check; the gap wait from the scheduling origin (episode 0: verification; schedule() already
        returns max(gap, prestage_s)); the marker check and the cap update again; then the jobs.
        The next origin is min(seen, platform end) of the episode's last job when it was picked up,
        else seen; the lag seen - platform end goes to the next gap event."""
        if self.verified_wall is None:
            raise _Stop("error", "the endpoint was not verified")
        self.scheduled_from, self.end_source, self.seen_lag = self.verified_wall, "verified", None
        self.next_worker_poll = self.clock.time()
        for index, episode in enumerate(self.episodes):
            self.say(f"episode {episode.episode}: gap {episode.gap_s:g} s, {len(episode.roles)} job(s)")
            self._marker_check()
            self._cap_update()
            self._balance_check()
            self.gap_jump = self.gap_jump + self._wait_until(self.scheduled_from + episode.gap_s)
            self._marker_check()
            self._cap_update()
            job, done = self._run_episode(episode)
            seen = done.terminal_wall
            end = platform_end(done.body, job.submit_wall) if done.pickup_seen else None
            if end is not None and end <= seen:
                self.scheduled_from, self.end_source = end, "platform"
            else:
                self.scheduled_from, self.end_source = seen, "seen"
            self.seen_lag = None if end is None else seen - end
            self.gap_jump = self.gap_jump + job.jump  # a sleep during the last job flags the next gap [S15]
            following = self.episodes[index + 1] if index + 1 < len(self.episodes) else None
            self.fast_gap = following is not None and following.gap_s <= self.g.fast_window_s
            if self.fast_gap:
                self.next_worker_poll = min(self.next_worker_poll, seen + self.g.poll_workers_fast_s)

    def _run_episode(self, episode: config.Episode) -> tuple[_Job, _Done]:
        last: tuple[_Job, _Done] | None = None
        for j, role in enumerate(episode.roles):
            self._cuda_fault_pause(episode, start=j == 0)
            exposure = costmodel.exposure_usd(role, self.model, self.arm.idle_timeout_s, self.pre.worst_rate_usd_s,
                                              self.g.projection_margin, self.g.noop_max_s)
            self._log_spend(exposure)
            self.spend.admit(exposure)
            job = self._submit(episode, j, role)
            done = self._poll_job(job)
            ends_episode = self._finish_job(job, done)
            last = (job, done)
            if ends_episode:
                break  # the worker never started: the episode's warm jobs would be starts
        assert last is not None  # every episode has its start job
        return last

    def _cuda_fault_pause(self, episode: config.Episode, *, start: bool) -> None:
        """Step 16a [HD1]: no submit until CUDA_FAULT_PAUSE_S after a cuda_fault, cuda_oom or
        process_faulted job ended. The handler exits CUDA_FAULT_EXIT_DELAY_S after answering a CUDA
        failure, and a job reaching it meanwhile gets process_faulted, so the next job waits for a
        new process. The wait polls workers and checks spend like any other; a deviation is logged
        only when the pause holds a submit back (a gap that already covered it changes nothing)."""
        until, cause = self.pause_until, self.pause_cause
        self.pause_until, self.pause_cause = None, ""
        if until is None:
            return
        wait = until - self.clock.time()
        if wait <= 0:
            return
        self.events.emit("deviation", kind="cuda_fault_pause", episode=episode.episode,
                         detail=f"episode {episode.episode}: {cause}; the handler exits {CUDA_FAULT_EXIT_DELAY_S:g} s "
                                f"after a CUDA failure, so job {self.job_seq} waits {wait:.1f} s more, until "
                                f"{CUDA_FAULT_PAUSE_S:g} s after that job ended")
        self.say(f"{cause}: pausing {wait:.0f} s before the next submit")
        jump = self._wait_until(until)
        if start:
            self.gap_jump = self.gap_jump + jump  # the start's gap event reports it
        else:
            self._log_jump(jump, episode.episode)

    # -- jobs (step 16) ------------------------------------------------------------------------

    def _job_input(self, role: str, seq: int, prompt_idx: int | None, seed: int | None) -> dict[str, Any]:
        if role == config.ROLE_NOOP:
            return {"kind": "noop", "run_id": self.spec.run_id, "job_seq": seq}
        if prompt_idx is None or seed is None:
            raise _Stop("error", f"job {seq} ({role}) has no prompt in the schedule")
        return {"kind": "generate", "prompt": self.g.prompts[prompt_idx], "prompt_idx": prompt_idx, "seed": seed,
                "run_id": self.spec.run_id, "job_seq": seq}

    def _submit(self, episode: config.Episode, j: int, role: str) -> _Job:
        """Step 16c-d [S6, S15, A3, R6]: before every /run attempt a durable submit_intent; a 429 is
        a submit_refused and waited (worker polls and sleep detection go on), at most
        SUBMIT_THROTTLE_TRIES times or THROTTLE_WAIT_CAP_S; another 4xx and anything raised before
        sending refuse the job and stop (error); a lost answer makes the job's fate unknown and stops
        (error, "the /run answer was lost" [AD76]). An accepted answer gives t_ans, the submit
        event, the start's gap event, open_job and fast worker polling."""
        seq = self.job_seq
        self.job_seq += 1
        prompt_idx, seed = episode.prompt_idx[j], episode.seeds[j]
        job_input = self._job_input(role, seq, prompt_idx, seed)
        gap_target = (None if episode.episode == 0 else episode.gap_s) if j == 0 else 0.0
        answered = held = 0  # /run attempts refused with HTTP 429 / held by the client, nothing sent [AD128]
        for attempt in range(1, SUBMIT_THROTTLE_TRIES + 1):
            submit_wall = self.clock.time()
            self.events.emit("submit_intent", durable=True, job_seq=seq, episode=episode.episode, role=role,
                             attempt=attempt, submit_wall=submit_wall, policy=dict(self.policy))
            try:
                answer = self.client.run(self.endpoint_id, job_input, self.policy)  # type: ignore[arg-type]
            except api.Throttled as exc:
                self.events.emit("submit_refused", job_seq=seq, episode=episode.episode, attempt=attempt,
                                 http_status=exc.status)
                if exc.status is None:
                    held += 1
                else:
                    answered += 1
                stop = attempt == SUBMIT_THROTTLE_TRIES or exc.wait_s > THROTTLE_WAIT_CAP_S
                self.events.emit("throttled", path=exc.path, wait_s=exc.wait_s, action="stopped" if stop else "waited")
                if stop:
                    raise _Stop("throttled", _run_throttle_detail(answered, held)) from None
                jump = self._wait_until(self.clock.time() + exc.wait_s)
                if j == 0:
                    self.gap_jump = self.gap_jump + jump
                else:
                    self._log_jump(jump, episode.episode)
                continue
            except api.OutcomeUnknown as exc:
                self.spend.mark_fate_unknown(LOST_RUN_ANSWER, submit_wall=submit_wall)
                raise _Stop("error", f"POST /run of job {seq}: {exc.reason}; the job may be queued and is of unknown "
                                     f"fate: {LOST_RUN_ANSWER}") from None
            except api.ApiError as exc:
                self.events.emit("submit_refused", job_seq=seq, episode=episode.episode, attempt=attempt,
                                 http_status=exc.status)
                raise _Stop("error", f"job {seq}: the /run request was refused (HTTP {exc.status})") from None
            except Exception as exc:  # raised before the request was sent [A3]: nothing was queued
                self.events.emit("submit_refused", job_seq=seq, episode=episode.episode, attempt=attempt,
                                 http_status=None)
                raise _Stop("error", f"job {seq}: the /run request was not sent ({describe(exc)})") from None
            t_ans = self.clock.time()
            break
        else:  # pragma: no cover - the loop either breaks or raises
            raise _Stop("error", f"job {seq}: no /run attempt was made")
        job = _Job(seq, answer["id"], role, episode.episode, submit_wall, t_ans, attempt,
                   last_status=answer.get("status") if isinstance(answer.get("status"), str) else None)
        self.events.emit("submit", job_seq=seq, episode=episode.episode, role=role, gap_target_s=gap_target,
                         prompt_idx=prompt_idx, seed=seed, job_id=job.job_id, submit_wall=submit_wall, t_ans=t_ans,
                         attempts=attempt, policy=dict(self.policy))
        if j == 0:
            self._log_gap(episode, submit_wall)
        self.spend.open_job(submit_wall, t_ans=t_ans, job_id=job.job_id)
        self.open_job = job
        self.last_submit_wall = submit_wall
        self.fast_gap = False
        self.next_worker_poll = min(self.next_worker_poll, submit_wall + self.g.poll_workers_fast_s)
        return job

    def _log_gap(self, episode: config.Episode, submit_wall: float) -> None:
        """The start's gap event [M8, S15], right after its /run was accepted. actual_s is the idle
        gap since the previous picked-up job's platform end (null without one: a first start); host
        sleep and wall steps since the previous episode's last job flag the episode. When the
        previous picked-up job has no platform end (closed as lost after its pickup, or a terminal
        body without both times), the gap is unknown: actual_s null, within_tolerance false and a
        gap_tolerance deviation saying so, so the episode is flagged [AD122]."""
        previous = self.last_picked
        actual = None if previous is None or previous[1] is None else submit_wall - previous[1]
        unknown = previous is not None and previous[1] is None
        within = False if unknown else (None if actual is None else abs(actual - episode.gap_s) <= self.g.gap_tolerance_s)
        jump, self.gap_jump = self.gap_jump, clockmod.Jump()
        self.events.emit("gap", episode=episode.episode, target_s=episode.gap_s, actual_s=actual,
                         scheduled_from_wall=self.scheduled_from, end_source=self.end_source,
                         seen_lag_s=self.seen_lag, host_sleep_s=jump.slept_s, clock_step_s=jump.stepped_back_s,
                         within_tolerance=within, first_start=previous is None)
        self._log_jump(jump, episode.episode, where="during the gap")
        if within is False and actual is None:
            self.events.emit("deviation", kind="gap_tolerance", episode=episode.episode,
                             detail=f"episode {episode.episode}: the idle gap is unknown (the previous picked-up job "
                                    "has no platform end: it was closed as lost after its pickup, or its terminal "
                                    "body lacked delayTime or executionTime); the start is flagged [AD122]")
        elif within is False:
            self.events.emit("deviation", kind="gap_tolerance", episode=episode.episode,
                             detail=f"episode {episode.episode}: idle gap {actual:.1f} s against a target of "
                                    f"{episode.gap_s:g} s (tolerance {self.g.gap_tolerance_s:g} s)")

    def _poll_job(self, job: _Job) -> _Done:
        """Step 16e-f: /status every poll_status_s and the workers on their schedule until the job
        ends, with the stop rules: 404s [S6], no 200 answer for STATUS_LOST_S or the poll deadline
        (status_lost; after a host sleep seen with the job open, STATUS_LOST_S also needs
        STATUS_LOST_AFTER_WAKE_S of monotonic time since the wake [AD121]), the pickup stall
        [S11, AD35], the capacity censor [S17], spend."""
        g = self.g
        next_status = job.submit_wall + g.poll_status_s
        last_key: tuple[Any, Any] | None = None
        last_logged = -math.inf
        deadline = (job.submit_wall + self.policy["ttl"] / 1000.0 + self.policy["executionTimeout"] / 1000.0
                    + constants.POLL_DEADLINE_MARGIN_S)
        while True:
            now = self.clock.time()
            if now >= next_status:
                read = self._status_once(job)
                seen = self.clock.time()
                body = read.body
                status = body.get("status") if isinstance(body, Mapping) else None
                terminal = status in TERMINAL_JOB_STATUSES
                key = (read.code, status)
                if key != last_key or terminal or seen - last_logged >= STATUS_LOG_EVERY_S:
                    self.events.emit("status", job_id=job.job_id, http_status=read.code,
                                     body=status_body(body, terminal), api_404=read.api_404)
                    last_key, last_logged = key, seen
                wait = 0.0
                if read.code == 200 and isinstance(body, Mapping):
                    job.last_200 = seen
                    job.not_found.clear()
                    self._fingerprint("status", body, constants.STATUS_BODY_KEYS)
                    if isinstance(status, str):
                        job.last_status = status
                        job.pickup_status_seen = job.pickup_status_seen or status in PICKED_UP_STATUSES
                    if terminal:
                        return _Done(dict(body), status, seen,
                                     pickup_seen=job.pickup_status_seen or pickup_evidence(body))
                elif read.api_404 is not None:
                    job.not_found.append("api" if read.api_404 else "edge")
                    if len(job.not_found) >= STATUS_404_LIMIT:
                        if all(kind == "api" for kind in job.not_found):
                            return _Done(None, None, seen, fate="lost", pickup_seen=job.pickup_status_seen,
                                         note=f"/status answered 404 with the API's error body {len(job.not_found)} "
                                              "times in a row: RunPod no longer holds the job (closed as lost)")
                        self._fate_unknown(job, "/status 404s without the API's error body")
                        raise _Stop("status_lost", f"job {job.seq}: {len(job.not_found)} consecutive /status 404s, at "
                                                   "least one without the API's error body; its fate is unknown")
                elif read.throttle is not None:
                    self.events.emit("throttled", path=read.throttle.path, wait_s=read.throttle.wait_s,
                                     action="skipped_poll")
                    wait = min(read.throttle.wait_s, g.poll_workers_slow_s)
                if job.last_status == "IN_QUEUE" and seen - job.submit_wall >= g.capacity_censor_s:
                    return self._censor(job)
                next_status = seen + max(g.poll_status_s, wait)
            self._job_jump(job, self.detector.check_jump())  # a sleep inside the read counts as a wake first
            now = self.clock.time()
            since = max(job.submit_wall, job.last_200 if job.last_200 is not None else job.submit_wall)
            after_wake = job.woke_mono is None or \
                self.clock.monotonic() - job.woke_mono >= STATUS_LOST_AFTER_WAKE_S  # [AD121]
            if (now - since > constants.STATUS_LOST_S and after_wake) or now > deadline:
                self._fate_unknown(job, "no /status answer for too long")
                what = (f"no 200 /status answer for {now - since:.0f} s" if now <= deadline
                        else "the client-side poll deadline passed")
                raise _Stop("status_lost", f"job {job.seq}: {what}; its fate is unknown")
            if now >= self.next_worker_poll:
                self._poll_workers()
            self._stall_check(job, self.clock.time())
            self._job_jump(job, self.detector.check_jump())
            self.spend.check()
            wake = min(next_status, self.next_worker_poll)
            self._job_jump(job, clockmod.sleep_until_jump(wake, self.detector, step_s=g.poll_workers_slow_s,
                                                          clock=self.clock))

    def _status_once(self, job: _Job) -> _StatusRead:
        """One /status read; failures are data, not stops. A throttled read is skipped, not waited
        out inside the client (POLL_MAX_SLEEP_S). A 404 is "api" when status() returned None (the
        API's error body) and "edge" when it raised UnexpectedResponse(404) [S6]."""
        try:
            body = self.client.status(self.endpoint_id, job.job_id,  # type: ignore[arg-type]
                                      max_sleep_s=POLL_MAX_SLEEP_S)
        except api.Throttled as exc:
            return _StatusRead(429, None, None, exc)
        except api.UnexpectedResponse as exc:
            return _StatusRead(exc.status, None, False if exc.status == 404 else None)
        except api.ApiError as exc:
            return _StatusRead(exc.status, None, None)
        except api.TransportError:
            return _StatusRead(None, None, None)
        if body is None:
            return _StatusRead(404, None, True)
        return _StatusRead(200, body, None)

    def _censor(self, job: _Job) -> _Done:
        """A job still IN_QUEUE after capacity_censor_s is cancelled, then read once [S17]: a
        terminal status records it as censored; a failed cancel or a status that is not terminal
        leaves its fate unknown and stops the run (cancel_failed) [S6]."""
        self.say(f"job {job.seq} waited {self.g.capacity_censor_s:g} s in the queue; cancelling it (censored)")
        try:
            self.client.cancel(self.endpoint_id, job.job_id)  # type: ignore[arg-type]
        except (api.RunPodError, guards.NotAllowed, guards.ProductionTouch) as exc:
            self.events.emit("deviation", kind="cancel_failed", episode=job.episode,
                             detail=f"job {job.seq}: the cancel after the capacity censor failed ({describe(exc)})")
            self._fate_unknown(job, "the cancel after the capacity censor failed")
            raise _Stop("cancel_failed", f"job {job.seq}: the cancel after the capacity censor failed") from None
        read = self._status_once(job)
        seen = self.clock.time()
        body = read.body
        status = body.get("status") if isinstance(body, Mapping) else None
        terminal = status in TERMINAL_JOB_STATUSES
        self.events.emit("status", job_id=job.job_id, http_status=read.code, body=status_body(body, terminal),
                         api_404=read.api_404)
        if not terminal:
            self.events.emit("deviation", kind="cancel_failed", episode=job.episode,
                             detail=f"job {job.seq}: after the cancel /status shows {status or 'no status'}")
            self._fate_unknown(job, "the job was not terminal after its cancel")
            raise _Stop("cancel_failed", f"job {job.seq}: still {status or 'unread'} after its cancel; its fate is "
                                         "unknown")
        return _Done(dict(body), status, seen, censored=True,
                     pickup_seen=job.pickup_status_seen or pickup_evidence(body))

    def _fate_unknown(self, job: _Job, reason: str) -> None:
        if not job.fate_unknown:
            self.spend.mark_fate_unknown(reason)
            job.fate_unknown = True

    def _finish_job(self, job: _Job, done: _Done) -> bool:
        """Step 16g; returns whether the job ends its episode (a censored job, or a start lost
        before pickup)."""
        self._log_job_done(job, done)
        ends = self._apply_job_rules(job, done)
        self.spend.check()
        return ends

    def _log_job_done(self, job: _Job, done: _Done) -> None:
        """job_done, a refresh_worker deviation [HD1], then the spend bound: close the open job with
        its JobFacts; the ledger's observed figure and its time; a spend event."""
        body = done.body if isinstance(done.body, Mapping) else {}
        output = normalise_output(body.get("output"))
        failure = output.get("failure") if isinstance(output, Mapping) else None
        error = normalise_error(body.get("error"))
        if error is None and done.note:
            error = done.note
        self.events.emit("job_done", job_seq=job.seq, job_id=job.job_id, status=done.status,
                         delay_ms=body.get("delayTime"), exec_ms=body.get("executionTime"),
                         worker_id=body.get("workerId"), output=output, failure=failure, error=error,
                         client_terminal_wall=done.terminal_wall, censored=done.censored, fate=done.fate,
                         pickup_seen=done.pickup_seen)
        if isinstance(output, Mapping) and "refresh_worker" in output:
            self.events.emit("deviation", kind="refresh_worker", episode=job.episode,
                             detail=f"job {job.seq}'s output carried refresh_worker (failure "
                                    f"{failure_type(failure) or 'none'}): the platform was asked to stop its worker")
        self.spend.close_job(job_facts(job, done))
        self.open_job = None
        if done.pickup_seen:
            self.last_picked = (job.submit_wall, platform_end(body, job.submit_wall))
        self._ledger(observed_worst_usd=self.spend.observed_usd, observed_wall=self.clock.time())
        self._log_spend()

    def _apply_job_rules(self, job: _Job, done: _Done) -> bool:
        """Step 16g's job rules, in order: a COMPLETED output that is not the bench's [S16]; a fatal
        failure type; a censored start, or a start closed as lost before pickup, counts toward the
        two-start limit and ends its episode [S17]; any other job closed as lost counts as a failed
        job [AD12]; the CUDA pause; the consecutive-failure rule (a failure type in
        STREAK_EXEMPT_FAILURE_TYPES neither counts nor resets the streak)."""
        body = done.body if isinstance(done.body, Mapping) else {}
        output = normalise_output(body.get("output"))
        failure = output.get("failure") if isinstance(output, Mapping) else None
        kind = failure_type(failure) or failure_type(normalise_error(body.get("error")))
        if done.status == "COMPLETED":
            schema = output.get("schema") if isinstance(output, Mapping) else None
            handler = _block(output, "proc").get("handler_sha256")
            if schema != constants.JOB_SCHEMA or handler != self.spec.payload.sha256:
                what = (f"schema {schema!r}" if schema != constants.JOB_SCHEMA else
                        f"proc.handler_sha256 {str(handler)[:12]} instead of the payload's {self.spec.payload.sha256[:12]}")
                raise _Stop("handler_mismatch", f"job {job.seq}'s COMPLETED output is not the bench handler's: {what}")
        if kind in constants.FATAL_FAILURE_TYPES:
            raise _Stop("fatal_failure", f"job {job.seq} ({job.role}) failed with type {kind}")
        lost_start = job.role == config.ROLE_START and done.fate == "lost" and not done.pickup_seen
        ends = done.censored or lost_start
        if (done.censored and job.role == config.ROLE_START) or lost_start:
            self.censored_starts += 1
            if self.censored_starts >= 2:
                raise _Stop("censored_twice", f"{self.censored_starts} starts were censored or lost before pickup "
                                              f"(capacity censor {self.g.capacity_censor_s:g} s)")
        if kind in PAUSE_FAILURE_TYPES:
            self.pause_until = done.terminal_wall + CUDA_FAULT_PAUSE_S
            self.pause_cause = f"job {job.seq} ({job.role}) failed with {kind}"
        if kind in constants.STREAK_EXEMPT_FAILURE_TYPES:
            return ends
        failed = done.status != "COMPLETED" or _is_set(failure)
        if not failed:
            self.consecutive_failures = 0
            return ends
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.g.max_consecutive_failures:
            raise _Stop("consecutive_failures", f"{self.consecutive_failures} failed jobs in a row "
                                                f"(last: job {job.seq}, status {done.status}, failure {kind})")
        return ends

    # -- workers (step 18) ----------------------------------------------------------------------

    def _poll_interval(self, t_start: float) -> float:
        """When the poll starts, the next one is scheduled this long after it [AD3, AD61]: fast
        within fast_window_s of the last submit, in E0's hold within fast_window_s of verification,
        and through a gap of at most fast_window_s between an episode's last job and the next
        submit; otherwise a slow interval drawn from U(slow - jitter, slow + jitter) by the run's
        seeded generator, one draw per slow interval in poll order."""
        g = self.g
        if self.last_submit_wall is not None and t_start - self.last_submit_wall < g.fast_window_s:
            return g.poll_workers_fast_s
        if self.in_hold and self.verified_wall is not None and t_start - self.verified_wall < g.fast_window_s:
            return g.poll_workers_fast_s
        if self.fast_gap:
            return g.poll_workers_fast_s
        jitter = g.poll_workers_slow_jitter_s
        return self.rng.uniform(g.poll_workers_slow_s - jitter, g.poll_workers_slow_s + jitter)

    def _poll_workers(self) -> None:
        """Step 18: one run-phase worker poll. The workers event (t_recv, status_unreliable,
        n_running), shape novelty, the poll into the spend bound (its PollView back), then the stop
        rules: the throttle timer [S13], the UNHEALTHY timers [S11], the pickup-stall bookkeeping
        through the driver's own AwakeFlags [AD35], and the spend check."""
        t_start = self.clock.time()
        self.next_worker_poll = t_start + self._poll_interval(t_start)
        summary: Any = None
        rows: list[dict[str, Any]] | None = None
        throttle: api.Throttled | None = None
        try:
            answer = self.client.list_workers(self.endpoint_id, max_sleep_s=POLL_MAX_SLEEP_S)  # type: ignore[arg-type]
        except api.Throttled as exc:
            throttle, code = exc, 429
        except api.ApiError as exc:  # an edge 404 (UnexpectedResponse) and A2's refusals included
            code = exc.status
        except api.TransportError:
            code = None
        else:
            if answer is None:
                code = 404
            else:
                code = 200
                summary, rows = project_workers(answer)
                self._fingerprint_workers(answer)
        t_recv = self.clock.time()
        interval = t_recv - (self.last_poll_t if self.last_poll_t is not None else t_recv)
        self.last_poll_t = t_recv
        unreliable = rows is not None and workerstate.status_unreliable(rows, WORKERS_MAX)
        self.events.emit("workers", endpoint_id=self.endpoint_id, http_status=code, summary=summary, workers=rows,
                         phase=constants.POLL_PHASE_RUN, t_recv=t_recv, status_unreliable=unreliable,
                         n_running=None if rows is None else _n_running(rows))
        try:
            view = self.spend.add_worker_poll(rows, interval, t_poll=t_recv)
        finally:
            self._log_guard_deviations()
        self._throttle_rule(throttle, view, t_recv)
        self._unhealthy_rule(view, t_recv)
        if view.usable:
            self.awake.record(view)
            self._stall_bookkeeping(t_recv)
        self.spend.check()

    def _throttle_rule(self, throttle: api.Throttled | None, view: workerstate.PollView, t_recv: float) -> None:
        """[S13] A throttled poll (RunPod's 429, or the client's own wait raised before sending)
        starts the timer and logs a `throttled` event; only a usable poll clears it; failed and
        status-unreliable polls neither start nor clear it. Blocked longer than THROTTLE_STOP_S,
        the run stops."""
        if throttle is not None and self.throttled_since is None:
            self.throttled_since = t_recv
        elif throttle is None and view.usable:
            self.throttled_since = None
        blocked = None if self.throttled_since is None else t_recv - self.throttled_since
        stop = blocked is not None and blocked > THROTTLE_STOP_S
        if throttle is not None:
            self.events.emit("throttled", path=throttle.path, wait_s=throttle.wait_s,
                             action="stopped" if stop else "skipped_poll")
        if stop:
            raise _Stop("throttled", f"worker polls have had no usable answer since a 429 {blocked:.0f} s ago, more "
                                     f"than {THROTTLE_STOP_S:g} s")

    def _waiting_job(self) -> _Job | None:
        """The open job while it waits for pickup (IN_QUEUE, known fate)."""
        job = self.open_job
        if job is None or job.fate_unknown or job.last_status != "IN_QUEUE":
            return None
        return job

    def _unhealthy_rule(self, view: workerstate.PollView, t_recv: float) -> None:
        """[S11] While a job waits, the first usable poll that lists a worker id UNHEALTHY starts
        its timer, and other states never reset it; every timer clears when no job waits. A timer
        past unhealthy_stop_s stops the run (unhealthy, a listed re-attempt cause [AD65])."""
        if self._waiting_job() is None:
            self.unhealthy_since.clear()
            return
        if view.usable:
            for row in view.rows:
                worker_id = row.get("id")
                if workerstate.status_of(row) == "UNHEALTHY" and isinstance(worker_id, str):
                    self.unhealthy_since.setdefault(worker_id, t_recv)
        if self.unhealthy_since:
            longest = t_recv - min(self.unhealthy_since.values())
            if longest > self.g.unhealthy_stop_s:
                raise _Stop("unhealthy", f"a worker was first listed UNHEALTHY {longest:.0f} s ago while the job waits "
                                         f"for pickup, more than {self.g.unhealthy_stop_s:g} s")

    def _stall_bookkeeping(self, t_recv: float) -> None:
        """[S11, AD35] While the job is IN_QUEUE, the first usable poll at which the driver's
        AwakeFlags confirm a row awake with P0 after the submit sets stall_from to the earliest such
        P0, once per job; the rule never fires before a pair is confirmed."""
        job = self._waiting_job()
        if job is None:
            return
        if job.stall_from is None:
            confirmed = self.awake.confirmed_ids(after=job.submit_wall)
            if confirmed:
                job.stall_from = min(confirmed.values())
        self._stall_check(job, t_recv)

    def _stall_check(self, job: _Job, now: float) -> None:
        if job.stall_from is None or job.fate_unknown or job.last_status != "IN_QUEUE":
            return
        limit = self.model.start_max_s + constants.PICKUP_STALL_EXTRA_S
        if now - job.stall_from > limit:
            raise _Stop("pickup_stall", f"job {job.seq} is still IN_QUEUE {now - job.stall_from:.0f} s after a worker "
                                        f"was confirmed awake, more than start_max_s + {constants.PICKUP_STALL_EXTRA_S:g} "
                                        f"s = {limit:g} s")

    def _fingerprint(self, body_type: str, obj: Mapping[str, Any], documented: Iterable[str]) -> None:
        """Record the keys a body carried (run_end.fingerprints) and log shape_novelty the first time
        per run a key outside the documented set appears [A6]. The key goes into `field`, never
        into the detail."""
        allowed = frozenset(documented)
        for key in obj:
            name = str(key)
            self.fingerprints[body_type].add(name)
            if name not in allowed:
                self._novelty(body_type, name, f"a {body_type} body carried a key outside the documented set")

    def _fingerprint_workers(self, answer: Mapping[str, Any]) -> None:
        self._fingerprint("workers", answer, constants.WORKERS_BODY_KEYS)
        summary = answer.get("summary")
        if isinstance(summary, Mapping):
            self._fingerprint("workers_summary", summary, constants.WORKERS_SUMMARY_KEYS)
        for row in answer.get("workers") or ():
            if not isinstance(row, Mapping):
                continue
            self._fingerprint("worker_row", row, constants.WORKER_ROW_KEYS)
            status = workerstate.status_of(row)
            if status is not None:
                self.worker_statuses.add(status)
                if status not in constants.KNOWN_WORKER_STATUSES:
                    self._novelty("worker_row", status, "a worker row was listed in a status outside the known set")

    def _novelty(self, body_type: str, name: str, detail: str) -> None:
        if (body_type, name) in self.novel_seen:
            return
        self.novel_seen.add((body_type, name))
        self.events.emit("deviation", kind="shape_novelty", body_type=body_type, field=name, detail=detail)

    def _log_guard_deviations(self) -> None:
        """SpendGuard's queued oddities (a parked row on another GPU type, a row without one, a
        status-unreliable poll, more possibly-billing rows than workers_max) as deviation events;
        worker_id stays a field of its own so sanitize can pseudonymise it."""
        take = getattr(self.spend, "take_deviations", None)
        if not callable(take):
            return
        for item in take():
            fields = {"kind": item.get("kind"), "detail": item.get("detail")}
            if item.get("worker_id") is not None:
                fields["worker_id"] = item["worker_id"]
            with contextlib.suppress(Exception):
                self.events.emit("deviation", **fields)

    def _drain_poll(self, rows: list[dict[str, Any]] | None, t_recv: float) -> None:
        """A teardown drain poll into the spend bound (Teardown's on_worker_poll, step 20).

        The worker may bill all through the drain, so its polls count like the run's: each stands
        for the time since the previous poll's t_recv. Nothing here may stop the teardown: a
        SpendStop (a running worker on an excluded GPU type, or the cap) is the run's stop if
        nothing stopped it before, its detail ending "(seen by teardown)"; any other error is a
        teardown_error. The scale-down rule cannot fire here: begin_teardown() switched it off."""
        interval = t_recv - (self.last_poll_t if self.last_poll_t is not None else self._w_origin(t_recv))
        self.last_poll_t = t_recv
        for row in rows or ():
            status = workerstate.status_of(row)
            if status is not None:
                self.worker_statuses.add(status)
        try:
            try:
                self.spend.add_worker_poll(rows, interval, t_poll=t_recv, phase=constants.POLL_PHASE_DRAIN)
            finally:
                self._log_guard_deviations()
            self.spend.check()
        except guards.SpendStop as stop:
            with contextlib.suppress(Exception):  # an unwritable events file must not end the teardown
                self._log_stop(stop.reason, f"{stop.detail} (seen by teardown)")
        except Exception as exc:
            self._deviation("teardown_error", f"a drain poll could not be added to the spend bound: {describe(exc)}")

    # -- markers, caps and the balance (steps 14, 15, 17, 19) ------------------------------------

    def _marker_check(self) -> None:
        """[AD13] Any unacknowledged stop-everything marker stops the run (`marker`); the stop event
        names the markers [AD44]."""
        unacked = guards.Ledger.load(self.paths.ledger).unacked_markers()
        if unacked:
            markers = [{"marker_id": m["id"], "reason": m["reason"], "run_id": m["run_id"]} for m in unacked]
            raise _Stop("marker", f"unacknowledged stop-everything marker(s): {marker_list(unacked)}", markers=markers)

    def _cap_update(self) -> None:
        """[AD13, AD16] The cap from committed(now), both caps excluding this run, then check(): a
        bill read of an earlier run during this run can change that run's commitment."""
        ledger = guards.Ledger.load(self.paths.ledger)
        states = guards.load_all_states(self.paths.state)
        self.caps = caps_now(ledger, states, self.plan, self.arm, self.clock.time(), exclude_run_id=self.spec.run_id)
        self.spend.update_cap(self.caps["cap_usd"])
        self.spend.check()

    def _balance_check(self) -> None:
        """Step 19 [S14, AD14, AD55]: stop everything if the balance dropped by more than the arm
        cap + production_spend_usd_per_h x the hours since preflight's balance read. The stop and
        its marker carry guards.BALANCE_DROP_DETAIL, with no amounts; the drop and the limit are
        printed on the console only [AD126]. An unreadable balance logs balance_unavailable once."""
        pre = self.pre
        if pre.balance_usd is None or pre.balance_wall is None:
            return
        try:
            answer = self.client.balance()
            t_now = self.clock.time()
            per_hour = self.account.production_spend_usd_per_h or 0.0
            cap = self.arm.cap_usd + per_hour * max(0.0, t_now - pre.balance_wall) / 3600.0
            self.spend.balance_drop_check(pre.balance_usd, answer, cap=cap)
        except guards.SpendStop as stop:
            if stop.drop_usd is not None and stop.limit_usd is not None:  # the console only, never a record [AD126]
                self.say(f"balance drop: ${stop.drop_usd:.2f} since preflight's balance read, more than "
                         f"${stop.limit_usd:.2f} (the arm cap plus the production allowance)")
            raise
        except (api.RunPodError, ValueError) as exc:
            if not self.balance_warned:
                self.balance_warned = True
                self.events.emit("deviation", kind="balance_unavailable", detail=describe(exc))

    def _set_marker(self, reason: str, detail: str) -> dict[str, Any] | None:
        """A stop-everything marker for this run (balance_drop, production_changed,
        teardown_incomplete), its marker event and a notification. Best effort: the run's own
        record (events, state, ledger) must still be written."""
        marker = None
        try:
            with guards.Ledger.transaction(self.paths.ledger) as ledger:
                marker = ledger.add_marker(reason, account_label=self.spec.account_label, run_id=self.spec.run_id,
                                           t_wall=self.clock.time(), detail=detail)
        except Exception as exc:  # noqa: BLE001
            self.say(f"could not set the {reason} marker: {describe(exc)}")
            return None
        log_marker_event(self.paths, self.spec.run_id, marker, self.clock, own=self.events)
        self.notify("marker", arm=self.arm.id, model=self.spec.model, status=reason)
        return marker

    # -- waiting --------------------------------------------------------------------------------

    def _wait_until(self, target_wall: float) -> clockmod.Jump:
        """Wait for target_wall, polling workers and checking spend; returns the host sleep and wall
        steps seen meanwhile [S15]."""
        total = clockmod.Jump()
        while True:
            now = self.clock.time()
            if now >= target_wall:
                break
            if now >= self.next_worker_poll:
                self._poll_workers()
            total = total + self.detector.check_jump()
            self.spend.check()
            wake = min(target_wall, self.next_worker_poll)
            total = total + clockmod.sleep_until_jump(wake, self.detector, step_s=self.g.poll_workers_slow_s,
                                                      clock=self.clock)
        return total + self.detector.check_jump()

    def _wait_plain(self, seconds: float) -> clockmod.Jump:
        """A short wait with sleep detection, before any worker poll is due (verify retries, a
        refused create's throttle wait)."""
        if seconds <= 0:
            return clockmod.Jump()
        return clockmod.sleep_until_jump(self.clock.time() + seconds, self.detector, step_s=30.0, clock=self.clock)

    def _job_jump(self, job: _Job, jump: clockmod.Jump) -> None:
        if jump:
            job.jump = job.jump + jump
            if jump.slept_s > 0:
                job.woke_mono = self.clock.monotonic()  # [AD121]
            self._log_jump(jump, job.episode, where="while a job ran")

    def _log_jump(self, jump: clockmod.Jump, episode: int | None, where: str = "") -> None:
        """host_sleep and clock_step deviations [S15], naming the episode they flag."""
        if not jump:
            return
        place = f" {where}" if where else ""
        label = f"episode {episode}" if episode is not None else "the run"
        if jump.slept_s > 0:
            self.events.emit("deviation", kind="host_sleep", episode=episode,
                             detail=f"{label}: the host slept (or the wall clock stepped forward) about "
                                    f"{jump.slept_s:.0f} s{place}; the episode is flagged")
        if jump.stepped_back_s > 0:
            self.events.emit("deviation", kind="clock_step", episode=episode,
                             detail=f"{label}: the wall clock stepped back about {jump.stepped_back_s:.0f} s{place}; "
                                    "the episode is flagged")

    def _nap(self, seconds: float) -> None:
        _nap(self.clock, seconds, self.detector)

    # -- the end (steps 17, 20 to 23) -----------------------------------------------------------

    def _stopped(self, reason: str, detail: str, markers: Sequence[Mapping[str, Any]] | None = None) -> str:
        self._log_stop(reason, detail, markers)
        if reason == "balance_drop":
            self._set_marker("balance_drop", detail)
        return "stopped"

    def _log_stop(self, reason: str, detail: str, markers: Sequence[Mapping[str, Any]] | None = None) -> None:
        """The stop event, once per run (only the first stop is logged); a marker stop names its
        markers [AD44]."""
        if self.stop_reason is not None:
            return
        self.stop_reason = reason
        self.stop_markers = [dict(m) for m in markers] if markers else None
        fields: dict[str, Any] = {"reason": reason, "detail": detail}
        if reason == "marker":
            fields["markers"] = list(self.stop_markers or [])
        with contextlib.suppress(Exception):
            self.events.emit("stop", **fields)
        self.say(f"stop: {reason}: {detail}")

    def _cancel_open_job(self) -> dict[str, Any] | None:
        """Step 20's cancel. An open job of known fate: cancel, then one /status read; terminal ->
        job_done (known) and close_job; otherwise job_done (unknown), mark_fate_unknown and
        cancel_failed. An open unknown-fate job with a job id: one best-effort cancel and a job_done
        (unknown); the guard keeps it open until close_out."""
        job = self.open_job
        if job is None or self.endpoint_id is None:
            return None
        try:
            self.client.cancel(self.endpoint_id, job.job_id)
            step = _step("cancel", 200, True, self.clock.time())
        except Exception as exc:  # noqa: BLE001 - the DELETE that follows cancels it anyway
            step = _step("cancel", http_status(exc), False, self.clock.time())
        if job.fate_unknown:
            self._job_done_unknown(job)
            return step
        read = self._status_once(job)
        body = read.body if isinstance(read.body, Mapping) else None
        status = body.get("status") if body is not None else None
        if status in TERMINAL_JOB_STATUSES:
            self._log_job_done(job, _Done(dict(body), status, self.clock.time(),
                                          pickup_seen=job.pickup_status_seen or pickup_evidence(body)))
            return step
        self._fate_unknown(job, "the job was not terminal after the teardown's cancel")
        self._job_done_unknown(job, status)
        self._deviation("cancel_failed", f"job {job.seq}: after the teardown's cancel /status shows "
                                         f"{status or 'no status'}; its fate is unknown until the endpoint is gone")
        return step

    def _job_done_unknown(self, job: _Job, status: str | None = None) -> None:
        self.events.emit("job_done", job_seq=job.seq, job_id=job.job_id, status=status or job.last_status,
                         delay_ms=None, exec_ms=None, worker_id=None, output=None, failure=None, error=None,
                         client_terminal_wall=self.clock.time(), censored=False, fate="unknown",
                         pickup_seen=job.pickup_status_seen)
        self.open_job = None

    def _wrap_up(self, status: str) -> str:
        """Steps 20 to 23: begin_teardown, the cancel, teardown with drain polls in the bound,
        close_out and the final spend event, the after-teardown list and snapshot comparison, then
        the state, the ledger, run_end and the notifications. Each part survives the others failing."""
        self._begin_teardown()
        extra: dict[str, list[dict[str, Any]]] = {}
        try:
            step = self._cancel_open_job()
            if step is not None and self.endpoint_id is not None:
                extra[self.endpoint_id] = [step]
        except Exception as exc:  # noqa: BLE001
            self._deviation("cancel_failed", describe(exc))
        teardown: Teardown | None = None
        try:
            teardown = Teardown(self.client, self.guard, self.events, self.clock,
                                idle_timeout_s=self.arm.idle_timeout_s, drain_s=self.g.teardown_drain_s,
                                say=self.say, body_sha256=self.body_sha256, on_worker_poll=self._drain_poll,
                                bill_initializing=self.g.bill_initializing, uptime_lag_s=constants.UPTIME_LAG_S,
                                workers_max=WORKERS_MAX, run_id=self.spec.run_id)
            ok = teardown.run(extra_steps=extra, resolve_pending=not self.pending_ambiguous)
        except Exception as exc:  # noqa: BLE001 - the guard's ValueError lands here: the run ends in error
            ok = False
            self._deviation("teardown_error", describe(exc))
        if teardown is not None:
            self.event_write_failures += teardown.event_write_failures
        self._restore_deleted_events()
        self._close_out()
        ok = self._after_teardown(ok)
        unresolved = self.guard.state.unresolved_create
        if unresolved is not None:  # [AD113] a 201 that nothing may delete: the owner must check it
            ok = False
            self._unfinished("an unresolved create")
        self.teardown_ok = ok
        if status == "completed" and self.stop_reason is not None:
            status = "stopped"
        if not ok:
            status = "error"
            command = keyed_command(self.paths, f"teardown --run {self.spec.run_id}")
            why = f" ({self.unfinished_reason})" if self.unfinished_reason else ""
            self._deviation("teardown_incomplete", f"an endpoint or a pending create is left{why}; run: {command}")
            marker = f"run {self.spec.run_id}'s teardown did not finish"
            if unresolved is not None:
                marker += f": {unresolved_create_text(unresolved)}"
            self._set_marker("teardown_incomplete", f"{marker}; run: {command}")
            self.notify("teardown_incomplete", arm=self.arm.id, model=self.spec.model, status=status)
        self._final_records(status, ok)
        self.status = status
        return status

    def _unfinished(self, reason: str) -> None:
        self.unfinished_reason = f"{self.unfinished_reason}; {reason}" if self.unfinished_reason else reason

    def _restore_deleted_events(self) -> None:
        """[AD115] The end of the run's own teardown: an endpoint_deleted event for every confirmed
        deletion whose event is missing (best effort, as every teardown write is [T3])."""
        events = _BestEffortEvents(self.events, self.say)  # type: ignore[arg-type]
        try:
            write_missing_deletions(self.guard.state, run_events(self.paths, self.spec.run_id), events.emit)
        except Exception as exc:  # noqa: BLE001 - an unreadable events file must not stop the wrap-up
            self.say(f"could not check the endpoint_deleted events: {describe(exc)}")
        self.event_write_failures += events.failures

    def _final_records(self, status: str, ok: bool) -> None:
        stop_ids = [m["marker_id"] for m in self.stop_markers] if self.stop_reason == "marker" and self.stop_markers \
            else None
        interval = gates.clock_offset_interval(self.client.last_date)
        for name, action in (
            ("state", lambda: self.guard.set_status(status)),
            ("ledger", lambda: self._ledger(status=status, observed_worst_usd=self.spend.observed_usd,
                                            observed_wall=self.clock.time(), observed_final=ok,
                                            stop_reason=self.stop_reason, stop_marker_ids=stop_ids)),
            ("clock offset", lambda: self._clock_offset_deviation(interval)),
            ("run_end", lambda: self.events.emit(
                "run_end", status=status, stop_reason=self.stop_reason, teardown_ok=ok,
                clock_offset_s=None if interval is None else [interval[0], interval[1]],
                fingerprints={name: sorted(keys_seen) for name, keys_seen in self.fingerprints.items()},
                worker_statuses=sorted(self.worker_statuses), status_unreliable_polls=self.spend.unreliable_polls,
                event_write_failures=self.event_write_failures)),
        ):
            try:
                action()
            except Exception as exc:  # noqa: BLE001 - each part survives the others failing
                hint = ("; the run counts as active until "
                        f"{keyed_command(self.paths, f'teardown --run {self.spec.run_id}')} records it [AD151]"
                        if name == "ledger" else "")
                self.say(f"could not record the final status in the {name}: {describe(exc)}{hint}")
        self.notify("run_end", arm=self.arm.id, model=self.spec.model, status=status)

    def _clock_offset_deviation(self, interval: tuple[float, float] | None) -> None:
        """[A4] The run-end clock-offset interval wholly outside +-CLOCK_OFFSET_LIMIT_S."""
        if interval is None:
            return
        problem = gates.clock_offset_problem(interval)
        if problem:
            self.events.emit("deviation", kind="clock_offset", detail=problem)

    def _begin_teardown(self) -> None:
        """Teardown's first act: switch the scale-down rule and steady IDLE off for good. Nothing may
        keep the teardown from running, so a failure here is a deviation, not an exception."""
        try:
            self.spend.begin_teardown()
        except Exception as exc:  # noqa: BLE001
            self._deviation("teardown_error", f"the scale-down rule could not be switched off: {describe(exc)}")

    def _close_out(self) -> None:
        """Step 21: SpendGuard.close_out(now) adds the time from the last worker poll to now once
        (the bound then covers every second up to the confirmed deletion), the final spend event
        (final: true), and check(): a breach records spend_cap as the run's stop if none yet."""
        try:
            self.spend.close_out(self.clock.time())
            self._log_spend(final=True)
        except Exception as exc:  # noqa: BLE001
            self._deviation("teardown_error", f"the final spend could not be recorded: {describe(exc)}")
            return
        try:
            self.spend.check()
        except guards.SpendStop as stop:
            self._log_stop(stop.reason, f"{stop.detail} (seen by teardown)")

    def _after_teardown(self, ok: bool) -> bool:
        """Step 22 [T8, L10]: one complete list. An id this run confirmed deleted that is listed
        again leaves the teardown unfinished (the next preflight refuses on deleted_but_listed until
        teardown --run re-opens it); a change to the production endpoints since the snapshot sets
        the production_changed marker, with a count-only deviation. A list that fails is tried
        TEARDOWN_ATTEMPTS times with teardown's spaced waits (final_list); if it still fails, the
        state records that the comparison is owed (snapshot_owed), and the teardown counts as
        unfinished, so the run never reads as clean and `teardown --run` compares [AD114]."""
        rows, error = final_list(self.client, self.clock)
        if rows is None:
            self._deviation("teardown_error", f"the final re-list failed {TEARDOWN_ATTEMPTS} times ({describe(error)}"
                                              "); deleted ids were not re-checked and the production-snapshot "
                                              "comparison is owed: teardown --run performs it")
            try:
                self.guard.set_snapshot_owed(True)
            except Exception as exc:  # noqa: BLE001 - the marker below still says the teardown did not finish
                self.say(f"could not record that the production-snapshot comparison is owed: {describe(exc)}")
            self._unfinished("the final endpoint list failed, so the production-snapshot comparison is owed")
            return False
        deleted = self.guard.state.deleted_ids()
        again = [row for row in rows if isinstance(row, Mapping) and row.get("id") in deleted]
        if again:
            ok = False
            self._unfinished(f"{len(again)} endpoint(s) confirmed deleted are listed again")
        try:
            changes = gates.snapshot_changes(self.pre.snapshot, rows, self.private, self.spec.account_label)
        except Exception as exc:  # noqa: BLE001
            self._deviation("teardown_error", f"the production snapshot could not be compared: {describe(exc)}")
            return ok
        if changes > 0:
            detail = f"{changes} change(s) to the account's protected endpoints since the run's snapshot"
            self._deviation("production_changed", detail)
            self._set_marker("production_changed", detail)
        return ok

    def _log_spend(self, exposure_usd: float | None = None, *, final: bool = False) -> None:
        """One `spend` event: SpendGuard.snapshot() plus `final`, true only on the event logged after
        close_out, so a reader never has to guess whether a missing field means false."""
        self.events.emit("spend", **self.spend.snapshot(exposure_usd), final=final)

    def _deviation(self, kind: str, detail: str, **extra: Any) -> None:
        with contextlib.suppress(Exception):
            self.events.emit("deviation", kind=kind, detail=detail, **extra)
        self.say(f"{kind}: {detail}")

    def _ledger(self, **changes: Any) -> None:
        with guards.Ledger.transaction(self.paths.ledger) as ledger:
            if ledger.get_run(self.spec.run_id) is not None:
                ledger.update_run(self.spec.run_id, **changes)


# ---------------------------------------------------------------------------------------------
# Run steps 4 to 24


def interpreter_facts(rt: Runtime) -> dict[str, Any]:
    """run_start.interpreter: the executable, the version and the isolation flags."""
    try:
        facts = rt.facts()
        executable, flags = facts.executable, facts.flags
    except Exception:  # noqa: BLE001 - descriptive only
        executable, flags = sys.executable, sys.flags
    names = ("isolated", "no_site", "safe_path", "ignore_environment")
    return {"executable": str(executable), "version": "%d.%d.%d" % sys.version_info[:3],
            "flags": {name: getattr(flags, name, None) for name in names}}


def execute_run(rt: Runtime, paths: Paths, plan: config.Plan, private: config.Private, arm: config.Arm,
                model_key: str, account: str, approval: Approval, *, run_payload: payload.Payload,
                say: Callable[[str], None], key: str | None = None, transport: Any = None, clock: Any = None,
                simulate: bool = False, skip: frozenset[str] = frozenset(),
                standing: config.StandingApproval | None = None) -> RunLoop:
    """Run steps 4 to 24 of one approved run whose offline gates passed (step 3, `approval`).

    4 the run id; 5 the run lock (held until the process exits); 6 the signal handlers and
    KeepAwake around everything after; 7 the key (process checks again); 8 preflight; 9 the typed
    confirmation, or with `standing` the owner's standing approval [AD162]; 10 the planned state
    (with the account identity) and the production snapshot; 11 RunLoop.start; 12-23 RunLoop.run.
    `key`, `transport` and `clock` are for `simulate`, which injects a dummy key, the fake RunPod
    and a FakeClock; `skip` names the gates it skips.
    """
    clock = rt.clock if clock is None else clock
    g, model = plan.global_, plan.models[model_key]
    now = clock.time()
    run_id = config.make_run_id(arm.id, model_key, now)  # step 4
    if paths.state_file(run_id).exists() or paths.closed_state_file(run_id).exists():
        raise DriverError(f"run {run_id} already has a state file; wait a second and retry")
    lock = gates.RunLock(paths.state, run_id).acquire(blocking=False)  # step 5
    signals = _SignalGuard(rt.install_signals)
    try:
        signals.install_handlers()  # step 6
        with rt.keep_awake():
            if key is None:
                key = read_key(rt, private, account, "run")  # step 7
            transport = rt.make_transport() if transport is None else transport
            body = bodies.build_body(arm, model_key, plan, private, run_payload, run_id, now)
            state = guards.RunState(run_id=run_id, arm=arm.id, model=model_key, account_label=account)
            box: dict[str, Any] = {}
            guard = guards.Guard(private.production_ids, state, paths.state_file(run_id),
                                 create_validator=create_validator_for(plan, private, box),
                                 patch_validator=patch_validator_for(arm.idle_timeout_s))
            log_path = paths.api_log(run_id)
            client = make_client(key, transport, guard, clock, log_path, g)
            ctx = PreflightContext(plan, private, arm, model, account, run_id, body, paths, clock,
                                   notify=rt.notify, say=say)
            pre = preflight(client, ctx, history_factory=lambda read_guard: make_client(  # step 8
                key, transport, read_guard, clock, log_path, g))
            for name, detail in pre.checks:
                say(f"preflight ok  {name}: {detail}")
            box["catalog"] = pre.catalog
            digest = private.images[model_key].digest
            prompt = gates.ConfirmPrompt(  # step 9
                run_id=run_id, arm=arm.id, model=model_key, account_label=account, cap_usd=pre.caps["cap_usd"],
                arm_left_usd=pre.caps["arm_remaining_usd"], global_left_usd=pre.caps["global_remaining_usd"],
                projected_usd=pre.projection.usd, drain_reserve_usd=pre.drain_reserve_usd,
                image_digest_short=digest.split(":", 1)[-1][:12], private_path=str(paths.private),
                commit_short=approval.commit[:12], code_short=approval.code.sha256[:12])
            if standing is None:
                rt.ask(prompt)
            else:  # [AD162]
                gates.confirm_standing(prompt, standing, now=clock.time(), plan_cap_usd=g.cap_usd, say=say)
            state.account_identity = pre.account_identity  # step 10
            guard.save_planned()
            guard.set_account_identity(pre.account_identity)
            gates.save_snapshot(paths.snapshots_root, run_id, pre.snapshot)
            spec = RunSpec(
                arm=arm.id, model=model_key, account_label=account, run_id=run_id,
                approval_token=approval.token or "", token_attempt=approval.attempt, payload=run_payload, body=body,
                protocol_sha256=approval.protocol_sha256, plan_sha256=plan.sha256,
                protocol_confirmatory_sha256=approval.confirmatory_sha256, code=approval.code,
                commit=approval.commit, freeze=approval.freeze, cannot_run=approval.cannot_run,
                approval_doc=approval.doc, simulate=simulate, gates_skipped=frozenset(skip),
                interpreter=interpreter_facts(rt),
                confirmation="simulate" if simulate else "typed" if standing is None else "standing",
                standing_sha256=None if standing is None else standing.sha256)
            loop = RunLoop(client, guard, clock, plan, private, paths, spec=spec, preflight=pre, say=say,
                           notify=rt.notify)
            loop.start()  # step 11
            loop.run(signals)  # steps 12-23
            return loop
    finally:
        signals.restore()
        lock.release()  # step 24 (the process's exit would release it too)




# ---------------------------------------------------------------------------------------------
# Small helpers shared by the commands


def _pending_body_sha(paths: Paths, run_id: str, name: str | None) -> str | None:
    """body_sha256 of the run's create_pending event for that name, for an adoption logged later."""
    found = None
    for event in run_events(paths, run_id):
        if event.get("type") == "create_pending" and event.get("name") == name:
            found = event.get("body_sha256")
    return found


def store_bill(paths: Paths, account_label: str, run_id: str, index: int, endpoint_id: str,
               read: api.BillingRead, read_wall: float, *, identity_ok: bool = True) -> Path:
    """<data>/bills/<account>/<read_id>.json in the private form, written once and never overwritten.

    The response is the exact body text and sha256 the SHA-256 of its UTF-8 bytes, so reconcile
    can prove the file was not edited. The read id carries no endpoint id. A read made while the
    account identity does not match (identity_ok false) is stored for the record under
    <data>/bills/<account>/identity_mismatch/ with the same file name and the same document plus
    "identity_ok": false, where no counting reader takes it for a counted read [AD82].
    """
    folder = paths.bills / account_label
    if not identity_ok:
        folder = folder / IDENTITY_MISMATCH_DIR
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"read_wall": read_wall, "run_id": run_id, "endpoint_ids": [endpoint_id], "query": dict(read.query),
           "response": read.raw_text, "sha256": read.sha256}
    if not identity_ok:
        doc["identity_ok"] = False
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".bill.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        base = f"{run_id}--ep{index}--{utc_stamp(read_wall)}"
        for n in range(1000):
            target = folder / (f"{base}.json" if n == 0 else f"{base}-{n}.json")
            try:
                os.link(tmp_name, target)  # fails if the name exists: a stored read is never replaced
            except FileExistsError:
                continue
            return target
        raise DriverError(f"too many bill reads named {base}")
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)


# ---------------------------------------------------------------------------------------------
# Owner statements, re-attempts and the stop a run recorded [AD44, AD46, AD48, AD65, AD67, AD80]


# The rule every owner reason follows (plan --cannot-run, teardown --accept-identity, bills
# --waive, ack): the commands print it whenever a reason is given [AD43, AD50, AD67, P1], and
# refuse a reason holding "@" when it is typed [AD125].
EXPORT_RULE = ("this reason goes into the public export: it must not name an account, an e-mail address, a person "
               'or an id, and it must not contain "@" (refused when typed)')


def check_owner_reason(option: str, reason: str) -> None:
    """[AD125] Refuse an owner reason holding "@" once compatibility forms are folded (NFKC), with
    the check the export's scan uses (sanitize.has_at_sign). The scan fails every export of a run
    whose events hold such a reason, and events are append-only, so the reason is refused when it
    is typed, before anything is read or written; retyping it without the sign is the way out."""
    if sanitize.has_at_sign(reason):
        raise DriverError(f'refused: the {option} reason must not contain "@" (a full-width or small at sign '
                          "counts too): the public export refuses it, and the events it would go into are "
                          "append-only; type it again without one")

REATTEMPT_RULE = (
    "re-attempt rule (PROTOCOL 5.9): an E2-E4 attempt that stopped for a listed cause is re-attempted once, unless "
    "its projected worst case no longer fits the caps; the decision does not depend on the attempt's results. "
    "Listed causes: a stop reason in " + ", ".join(sorted(constants.REATTEMPT_STOP_REASONS)) + " (censored_twice is "
    f"the capacity stop; error only for a lost /run answer, a stop detail that ends with \"{LOST_RUN_ANSWER}\"; "
    f"create_unknown only when the create was proven absent, a stop detail that ends with \"{NOTHING_CREATED}\"), "
    "a harness defect fixed with a DEVIATIONS.md entry (section 10 before the freeze), or a documented platform "
    "incident. Name the cause in a DEVIATIONS.md entry (section 10 before the freeze); plan cannot verify "
    "documents, so it does not refuse on this ground")


def _same_label(a: Any, b: Any) -> bool:
    return isinstance(a, str) and isinstance(b, str) and a.strip().casefold() == b.strip().casefold()


def listed_cause(reason: Any, detail: Any) -> bool:
    """Whether a stop is a listed re-attempt cause (PROTOCOL 5.9): its reason is in
    REATTEMPT_STOP_REASONS (unhealthy included [AD65]), with `error` only for a lost /run answer
    and `create_unknown` only for a create proven absent, both judged by the detail's end [AD46,
    AD76]. The harness-defect and platform-incident causes live in DEVIATIONS.md, which no code
    can read, so they are never decided here."""
    if reason not in constants.REATTEMPT_STOP_REASONS:
        return False
    text = detail if isinstance(detail, str) else ""
    if reason == "error":
        return text.endswith(LOST_RUN_ANSWER)
    if reason == "create_unknown":
        return text.endswith(NOTHING_CREATED)
    return True


def stop_of(events: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The run's own stop event: the first `stop` before its first recovery_start (only the first
    stop of a run is logged), or None."""
    own = jsonl.before_marker([e for e in events if isinstance(e, Mapping)])
    return next((dict(e) for e in own if e.get("type") == "stop"), None)


def counts_toward_limit(ledger: guards.Ledger, run: Mapping[str, Any]) -> bool:
    """Whether one ledger run counts toward MAX_ATTEMPTS [AD44], decided by Ledger.counted_attempts
    itself (the one rule): a ledger holding only this run and every marker counts it, or not."""
    probe = guards.Ledger(runs=[copy.deepcopy(dict(run))], markers=copy.deepcopy(ledger.markers))
    return probe.counted_attempts(run["arm"], run["model"]) == 1


def _attempts_of(ledger: guards.Ledger, arm_id: str, model_key: str) -> list[dict[str, Any]]:
    """The runs of (arm, model) that consumed a token, in ledger (start) order."""
    return [run for run in ledger.runs if _same_label(run["arm"], arm_id) and _same_label(run["model"], model_key)
            and run["status"] in guards.CONSUMED_STATUSES]


def owed_reattempts(paths: Paths, ledger: guards.Ledger, arm: config.Arm) -> list[tuple[str, str]]:
    """The arm's owed re-attempts [AD48], as (model, the run of its first counted attempt), in the
    order those first counted attempts ran: a model whose only counted attempt stopped for a
    listed cause, with no later counted attempt."""
    owed: list[tuple[int, str, str]] = []
    for model_key in arm.models:
        counted = [run for run in _attempts_of(ledger, arm.id, model_key) if counts_toward_limit(ledger, run)]
        if len(counted) != 1:
            continue
        run = counted[0]
        stop = stop_of(run_events(paths, run["run_id"])) or {}
        reason = run["stop_reason"] or stop.get("reason")
        if listed_cause(reason, stop.get("detail")):
            owed.append((ledger.runs.index(run), model_key, run["run_id"]))
    return [(model_key, run_id) for _, model_key, run_id in sorted(owed)]


def cannot_run_statements(arm: config.Arm, model_key: str, models: Sequence[str] | None,
                          reasons: Sequence[str] | None) -> list[dict[str, str]]:
    """The owner's `--cannot-run M --reason TEXT` statements as {model, reason} [AD48, AD67, AD80].

    The options come in pairs: the n-th --reason belongs to the n-th --cannot-run. Refused (exit 2):
    a --cannot-run without a non-empty --reason of its own (or a --reason without a --cannot-run),
    a reason holding "@" [AD125], one naming a model outside the arm or the model being planned,
    and any statement for E0 or E1, since they exist only to let an E2-E4 re-attempt go ahead of
    a model that cannot run.
    """
    models, reasons = list(models or ()), list(reasons or ())
    if not models and not reasons:
        return []
    if arm.id not in constants.CONFIRMATORY_ARMS:
        raise DriverError(f"refused: --cannot-run orders only the E2-E4 re-attempts (AD48); {arm.id} takes none")
    if len(reasons) != len(models):
        raise DriverError(f"refused: every --cannot-run needs a non-empty --reason of its own (the n-th --reason "
                          f"belongs to the n-th --cannot-run); {len(models)} --cannot-run and {len(reasons)} --reason "
                          "were given")
    statements = []
    for model, reason in zip(models, reasons):
        if not isinstance(reason, str) or not reason.strip():
            raise DriverError(f"refused: --cannot-run {model} needs a non-empty --reason of its own")
        check_owner_reason(f"--cannot-run {model}", reason)
        if model == model_key:
            raise DriverError(f"refused: --cannot-run names {model}, the model being planned")
        if model not in arm.models:
            raise DriverError(f"refused: --cannot-run names {model!r}, which arm {arm.id} does not run "
                              f"(it runs {', '.join(arm.models)})")
        statements.append({"model": model, "reason": reason})
    return statements


def _fits_caps(arm: config.Arm, model: config.Model, plan: config.Plan, worst: float | None,
               caps: Mapping[str, float]) -> bool | None:
    """Whether a run's projected worst case (pre-stage term included [AD15]) plus the drain reserve
    fits what is left of the arm cap and of the global cap, at the worst rate a run recorded; None
    when no rate is recorded (preflight then applies the live test)."""
    if worst is None:
        return None
    projection, _expected = run_projections(arm, model, plan, worst)
    return projection.usd + plan.global_.teardown_drain_s * worst <= caps["cap_usd"]


def plan_attempts(con: Console, paths: Paths, plan: config.Plan, arm: config.Arm, model_key: str,
                  ledger: guards.Ledger, states: Sequence[guards.RunState], now: float, worst: float | None,
                  statements: Sequence[Mapping[str, str]]) -> None:
    """plan step 1's E2-E4 part [AD44, AD48, AD65].

    An attempt after the first prints each earlier attempt (status, stop reason, stop detail from
    its stop event, whether it counts toward MAX_ATTEMPTS) and the re-attempt rule. A re-attempt
    (this arm and model already have a counted attempt) is refused while another model of the arm
    has no counted attempt, unless that model's first attempt no longer fits the caps or the owner
    states that it cannot run; then it is refused when its own projected worst case plus the drain
    reserve no longer fits. The order of the owed re-attempts is printed, never enforced."""
    earlier = _attempts_of(ledger, arm.id, model_key)
    if earlier:
        con.say(f"earlier attempts of {arm.id} {model_key}:")
        for run in earlier:
            stop = stop_of(run_events(paths, run["run_id"])) or {}
            reason = run["stop_reason"] or stop.get("reason")
            detail = stop.get("detail")
            counts = ("counts toward" if counts_toward_limit(ledger, run)
                      else "does not count toward (a marker stop whose markers all name other runs)")
            listed = "; a listed cause" if listed_cause(reason, detail) else ""
            con.say(f"  {run['run_id']}: status {run['status']}, stop reason {reason or 'none'}, stop detail: "
                    f"{detail or 'none'}; {counts} the limit of {constants.MAX_ATTEMPTS} counted attempts{listed}")
        con.say(REATTEMPT_RULE)
    owed = owed_reattempts(paths, ledger, arm)
    if owed:
        con.say(f"owed re-attempts of {arm.id}, in the order their first counted attempts ran (plan does not refuse "
                "another order; each is made as soon as its gates allow): "
                + ", ".join(f"{model} (first attempt {run_id})" for model, run_id in owed))
    if ledger.counted_attempts(arm.id, model_key) >= 1:
        caps = caps_now(ledger, states, plan, arm, now, None)
        stated = {entry["model"]: entry["reason"] for entry in statements}
        waiting = []
        for other in arm.models:
            if other == model_key or ledger.counted_attempts(arm.id, other) >= 1:
                continue
            if other in stated:
                con.say(f"{other} has no counted attempt; the owner states that its first attempt cannot run (plan does "
                        f"not verify this; DEVIATIONS.md records why): {stated[other]}")
                continue
            if _fits_caps(arm, plan.models[other], plan, worst, caps) is False:
                con.say(f"{other} has no counted attempt, and its first attempt no longer fits the caps (projected worst "
                        "case plus the drain reserve, from committed(now)); the re-attempt does not wait for it")
                continue
            waiting.append(other)
        if waiting:
            raise DriverError(
                f"refused: {arm.id} {model_key} already has a counted attempt, so this is a re-attempt, and re-attempts "
                f"come after the arm's first attempts (AD48): {', '.join(waiting)} "
                f"{'has' if len(waiting) == 1 else 'have'} no counted attempt yet. Run the first attempt, or state that "
                "it cannot run with --cannot-run MODEL --reason TEXT (commit its DEVIATIONS.md entry first)")
        fits = _fits_caps(arm, plan.models[model_key], plan, worst, caps)
        if fits is None:
            con.say("cap test of this re-attempt: no worst rate is recorded for this GPU yet; preflight applies it")
        elif not fits:
            raise DriverError(
                f"refused: this re-attempt's projected worst case plus the drain reserve does not fit what is left of "
                f"the arm cap (${caps['arm_remaining_usd']:.4f}) or of the global cap "
                f"(${caps['global_remaining_usd']:.4f}); it is not made, and the report lists it "
                "(numbers.reattempts_not_made)")


# ---------------------------------------------------------------------------------------------
# `plan` (ARCHITECTURE "plan (v0.5)")


def _first_e0_confirmatory(paths: Paths, ledger: guards.Ledger) -> str | None:
    """run_start.protocol_confirmatory_sha256 of the earliest E0 ledger record [AD2], or None."""
    for run in ledger.runs:
        if _same_label(run["arm"], constants.CALIBRATION_ARM):
            start = first_run_start(run_events(paths, run["run_id"])) or {}
            value = start.get("protocol_confirmatory_sha256")
            return value if isinstance(value, str) else None
    return None


def cmd_plan(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`plan`: steps 1 to 5 of ARCHITECTURE "plan (v0.5)". Refusals exit 2; a printed token means
    its approval document is stored in <data>/state/approvals/."""
    check_process(rt, "plan")  # step 1 [AD23]: plan binds the code hash and the commit
    paths = rt.paths(args)
    plan, private = load_configs(paths)
    arm, model, account = resolve_target(plan, private, args.arm, args.model)
    statements = cannot_run_statements(arm, args.model, args.cannot_run, args.reason)
    now = rt.clock.time()
    ledger = guards.Ledger.load(paths.ledger)
    states = guards.load_all_states(paths.state)
    problems = gates.ledger_problems(paths.data, ledger, states, read_walls=counted_read_walls(paths))  # [AD135]
    if problems:
        raise gates.GateRefused("ledger", "refused: the ledger and the runs' own files disagree: " + "; ".join(problems))
    unacked = ledger.unacked_markers()
    if unacked:
        raise gates.GateRefused("ledger", f"refused: unacknowledged stop-everything marker(s): {marker_list(unacked)}; "
                                          "check the console, then `ack --marker ID --reason TEXT`")
    try:
        attempt = ledger.next_attempt(arm.id, args.model)
    except guards.NotAllowed as exc:
        raise DriverError(f"refused: {exc}") from None
    recorded = _recorded_rates(paths, arm.gpu)
    worst = max(recorded[0].values()) if recorded else None
    confirmatory = arm.id in constants.CONFIRMATORY_ARMS
    if confirmatory:
        plan_attempts(con, paths, plan, arm, args.model, ledger, states, now, worst, statements)
    # step 2: hardened-git provenance [H3, ST3], the freeze record [AD1, AD49], pilot repeats [AD47, AD62]
    provenance = gates.git_provenance(paths.root, paths.data, confirmatory=confirmatory,
                                      runner=rt.git_runner if rt.git_runner is not None else subprocess.run)
    moved = False
    if confirmatory:
        problem = ledger.freeze_problem(provenance.freeze)
        if problem is not None:
            raise gates.GateRefused("freeze", f"refused: {problem}")
        moved = ledger.freeze_moved(provenance.freeze)
    protocol = protocol_sha256(paths)
    if arm.id in constants.PILOT_ARMS:
        problem = gates.pilot_repeat_problem(
            arm.id, account, ledger=ledger, run_starts=run_starts_of(paths, (r["run_id"] for r in ledger.runs)),
            protocol_sha256=protocol, code_sha256=provenance.code.sha256)
        if problem is not None:
            raise gates.GateRefused("arm_gate", problem)
    # step 3: the handler compiles under a real CPython 3.10 [H5]
    interpreter = rt.python310 or payload.find_python310(private.tools.python310, os.environ.get("HOME", ""))
    if interpreter is None:
        raise DriverError("refused: no CPython 3.10 interpreter was found for the handler's compile check; install "
                          "one with uv (uv python install 3.10) or set [tools].python310 in the private config")
    payload.check_py310(paths.handler, interpreter)
    # and names no standard-library name that CPython 3.10 lacks: the compile cannot see those [AD134]
    newer = payload.py311_names_in(Path(paths.handler).read_bytes())
    if newer:
        raise payload.PayloadError(
            f"the 3.10 name check: {Path(paths.handler).name} names standard-library names that CPython 3.10 lacks "
            f"({', '.join(newer)}); the schnell image runs 3.10, so every worker would fail on them")
    # step 4: the approval document, stored; the token is its hash [H3, AD67]
    run_payload = payload.build_payload(paths.handler)
    doc = config.approval_document(
        plan, arm, args.model, private, protocol_sha256=protocol, handler_sha256=run_payload.sha256, attempt=attempt,
        code_sha256=provenance.code.sha256, commit=provenance.commit, freeze=provenance.freeze,
        cannot_run=[(entry["model"], entry["reason"]) for entry in statements])
    config.save_approval(paths.state, doc)
    token = config.approval_token_of(doc)
    # step 5: what the token approves
    _plan_report(con, paths, plan, private, arm, model, args.model, account, ledger, states, now, recorded,
                 run_payload, provenance, moved, statements)
    con.say(f"approval token (attempt {attempt}): {token}")
    con.say(f"  {KEYED_COMMAND_LINE} run --arm {arm.id} --model {args.model} --approve {token}")
    return EXIT_OK


def _plan_report(con: Console, paths: Paths, plan: config.Plan, private: config.Private, arm: config.Arm,
                 model: config.Model, model_key: str, account: str, ledger: guards.Ledger,
                 states: Sequence[guards.RunState], now: float, recorded: tuple[dict[str, float], str] | None,
                 run_payload: payload.Payload, provenance: gates.Provenance, moved: bool,
                 statements: Sequence[Mapping[str, str]]) -> None:
    """plan step 5: the schedule (or E0's hold), the redacted body, the projections in GPU-seconds,
    the drain reserve, the budget left, the arm-gate, preview-gate and freeze status, for E2-E4
    whether the Confirmatory subsection differs from the first E0 run's [AD2], the commit and the
    code hash, and the owner's statements with the export rule [AD67]."""
    g = plan.global_
    con.say(f"arm {arm.id} ({arm.title}), model {model_key}, account {account}, GPU {arm.gpu}, "
            f"FlashBoot {arm.flashboot}, idle timeout {arm.idle_timeout_s} s")
    if arm.hold_s is not None:
        con.say(f"E0 hold: create, verify, no job, hold {arm.hold_s:g} s while polling workers, then teardown")
    else:
        con.say("schedule:")
        for ep in config.schedule(arm, plan):
            jobs = ", ".join(role if idx is None else f"{role}(prompt {idx}, seed {seed})"
                             for role, idx, seed in zip(ep.roles, ep.prompt_idx, ep.seeds))
            after = " after verification (at least prestage_s)" if ep.episode == 0 else ""
            con.say(f"  episode {ep.episode}: gap {ep.gap_s:g} s{after}: {jobs}")
    run_id = config.make_run_id(arm.id, model_key, now)  # provisional: it names the printed body only
    body = bodies.build_body(arm, model_key, plan, private, run_payload, run_id, now)
    con.say("endpoint body (env values redacted):")
    con.say(json.dumps(bodies.redact_body(body), indent=2, sort_keys=True))
    projection, expected_s = run_projections(arm, model, plan, 1.0)  # at 1 USD/s: GPU-seconds
    prestage = " (pre-stage term included)" if projection.prestage_s else ""
    con.say(f"projected worst case: {projection.seconds:.0f} GPU-seconds{prestage} (margin {g.projection_margin:g}); "
            f"expected: {expected_s:.0f} GPU-seconds" + (" (E0 expects no charge: 0.0 USD)" if arm.hold_s is not None else ""))
    con.say(f"teardown-drain reserve: {g.teardown_drain_s:g} GPU-seconds; preflight needs the worst case plus the "
            "reserve within the budget left (PROTOCOL 6)")
    if recorded is None:
        con.say("  in USD: needs the live catalog; preflight prints it")
    else:
        rates, source = recorded
        worst = max(rates.values())
        con.say(f"  in USD at the worst rate recorded by run {source} ({costmodel.rate_text(worst)}): worst case "
                f"${projection.seconds * worst:.4f} plus the reserve ${g.teardown_drain_s * worst:.4f}, expected "
                f"${expected_s * worst:.4f}")
    caps = caps_now(ledger, states, plan, arm, now, None)
    con.say(f"budget left (committed now): arm {arm.id} ${caps['arm_remaining_usd']:.4f} of ${arm.cap_usd:.2f}; "
            f"global ${caps['global_remaining_usd']:.4f} of ${g.cap_usd:.2f}")
    gate = gates.arm_gate_problems(arm.id, account, ledger=ledger, states=states)
    con.say("arm gates: open" if not gate else "arm gates: SHUT (run will refuse): " + "; ".join(gate))
    preview = gates.preview_gate_problems(states, counted_read_walls(paths), now,
                                          waived=gates.standing_waivers(ledger, states))
    con.say("preview gate: open" if not preview else "preview gate: SHUT (run will refuse until it opens): "
            + "; ".join(preview))
    freeze = provenance.freeze
    if freeze is None:
        con.say(f"freeze: none needed for the pilot arm {arm.id}")
    else:
        line = (f"freeze: tag {freeze['tag']} at commit {freeze['tag_commit'][:12]}, PROTOCOL.md sha256 "
                f"{freeze['protocol_sha256'][:12]}, tagged code {freeze['tag_code_sha256'][:12]}")
        record = ledger.freeze_record()
        if record is None:
            line += "; the first E2-E4 run records it in the ledger"
        elif moved:
            line += (f"; the tag was re-pointed: the ledger's freeze record keeps commit {record['tag_commit'][:12]}, "
                     "and the run will log a freeze_moved deviation (AD49)")
        else:
            line += "; it matches the ledger's freeze record"
        con.say(line)
        first = _first_e0_confirmatory(paths, ledger)
        here = protocol_confirmatory_sha256(paths)
        verdict = "unknown (no E0 run recorded one)" if first is None else (
            "the same as the first E0 run's" if first == here else "DIFFERENT from the first E0 run's (a deviation the "
                                                                    "report lists; plan does not refuse on it)")
        con.say(f"PROTOCOL section 7, Confirmatory subsection: {verdict}")
    con.say("Terms of Service: " + (f"read on {private.tos.read_on}" if private.tos.recorded
                                    else "not recorded yet; run will refuse"))
    con.say(f"commit {provenance.commit[:12]}, code hash {provenance.code.sha256[:12]}")
    for entry in statements:
        con.say(f"cannot-run statement: the first attempt of {entry['model']} cannot run: {entry['reason']} (the "
                "owner's statement: plan does not verify it; DEVIATIONS.md records why; the token binds it)")
    if statements:
        con.say(f"note: {EXPORT_RULE}")


# ---------------------------------------------------------------------------------------------
# `teardown --run` (ARCHITECTURE "teardown_run (v0.5)") [T1-T8, AD44, AD50, AD71]


@dataclass(frozen=True)
class TeardownOutcome:
    """What `teardown --run` left: ok (every endpoint proven deleted, nothing pending, no own-name
    leftover, no failed step), the vanished ids still alive, and the own-name leftovers' names."""

    ok: bool
    vanished_left: tuple[str, ...]
    own_name_leftovers: tuple[str, ...]


def carries_run_name(name: Any, run_id: str, arm_id: str, model_key: str) -> bool:
    """Whether an endpoint name is this run's: s2zb-<arm lowercase>-<model>-..., ending
    -<endpoint_tag(run_id)> (or that plus RunPod's " -fb")."""
    if not isinstance(name, str):
        return False
    base = name[:-len(guards.FB_SUFFIX)] if name.endswith(guards.FB_SUFFIX) else name
    return (base.startswith(f"{constants.BENCH_PREFIX}{arm_id.lower()}-{model_key}-")
            and base.endswith(f"-{config.endpoint_tag(run_id)}"))


def run_teardown_settings(start: Mapping[str, Any] | None, plan: config.Plan) -> tuple[bool, float, int]:
    """(bill_initializing, uptime_lag_s, workers_max) of a run's own run_start, else the plan's
    global.bill_initializing, constants.UPTIME_LAG_S and 1 [R16]."""
    start = start or {}
    globals_ = start.get("globals") if isinstance(start.get("globals"), Mapping) else {}
    bill_initializing = globals_.get("bill_initializing")
    if not isinstance(bill_initializing, bool):
        bill_initializing = plan.global_.bill_initializing
    rules = start.get("rule_constants") if isinstance(start.get("rule_constants"), Mapping) else {}
    lag = _number(rules.get("uptime_lag_s"))
    workers_max = start.get("workers_max")
    if not (isinstance(workers_max, int) and not isinstance(workers_max, bool) and workers_max >= 1):
        workers_max = WORKERS_MAX
    return bill_initializing, (lag if lag is not None and lag >= 0 else constants.UPTIME_LAG_S), workers_max


def run_idle_timeout_s(start: Mapping[str, Any] | None, plan: config.Plan, arm_id: str) -> int:
    """The integer idle timeout the run's endpoint was created with (run_start.settings), else the
    plan arm's: the only PATCH body teardown may send carries it."""
    settings = (start or {}).get("settings")
    value = settings.get("idle_timeout_s") if isinstance(settings, Mapping) else None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return config.resolve_arm(plan, arm_id).idle_timeout_s


def read_identity(client: api.RunPodClient, private: config.Private) -> tuple[str | None, BaseException | None]:
    """(the salted hash of the account id, None), or (None, the error) when the read raised [T4.5].
    Only the hash leaves this function."""
    try:
        return gates.account_identity_hash(private.salt.value, client.account_id()), None
    except (api.RunPodError, ValueError) as exc:
        return None, exc


def identity_matches(recorded: str | None, now_hash: str | None, error: BaseException | None) -> bool:
    """Whether this process's account-id read matches the state's identity [T4.5, AD50, AD71]: no
    identity recorded; or the read succeeded with the same hash (a hash never equals
    "unreadable"); or the read raised and the state holds "unreadable"."""
    if recorded is None:
        return True
    if error is None:
        return now_hash == recorded
    return recorded == guards.UNREADABLE_IDENTITY


def _mismatch_words(recorded: str | None, error: BaseException | None) -> str:
    if error is not None:
        return "the account id could not be read"
    if recorded == guards.UNREADABLE_IDENTITY:
        return "the state records the identity as unreadable, and this account-id read succeeded"
    return "the account identity read now differs from the one recorded at run start"


def teardown_run(client: api.RunPodClient, guard: guards.Guard, plan: config.Plan, private: config.Private,
                 paths: Paths, clock: Any, say: Callable[[str], None], *, accept_vanished: bool = False,
                 accept_identity_reason: str | None = None,
                 notify: Callable[..., bool] = _notify_nothing) -> TeardownOutcome:
    """`teardown --run` for a run with a state file, steps 3 to 10 (cmd_teardown handles steps 1
    and 2, holds the run lock and keeps the machine awake).

    The account-id read (step 4) and the complete list with account_guard (step 5) come before
    anything is written, so a key for another account, or an --accept-identity that the account
    guard refuses, changes nothing (exit 2) [AD50]. Then recovery_start [T5]; the identity [T4.5,
    AD50, AD71]; own-name leftovers, never adopted [T6]; this run's deleted ids still listed,
    re-opened [T4.4]; with accept_vanished, vanished ids proven gone [T4.1]; Teardown for every
    alive id, with the run's own drain settings [R16]; one complete re-list [T8] and, for a run
    active when the command began or whose comparison is owed, the production snapshot [L10, AD50,
    AD114]; an endpoint_deleted event for each confirmed deletion whose event is missing [AD115];
    then the ledger [L2, AD44, AD111] and, when unfinished, the teardown_incomplete marker.

    Its lists skip the client's pre-emptive pause [AD116]. The EventLog is built best effort
    [AD120]: when the torn tail cannot be repaired or the file cannot be written, the console says
    so and the PATCH, the DELETE and the proof still run, but the outcome is never ok while an
    event could not be written. An unresolved create [AD113] is reported every time until the
    run's teardown_incomplete marker is acknowledged, and keeps the outcome unfinished till then.
    """
    state = guard.state
    run_id = state.run_id
    initial_status = state.status
    record = guards.Ledger.load(paths.ledger).get_run(run_id)
    ledger_status = None if record is None else record["status"]
    was_active = state.is_active_by_state() or ledger_status in guards.ACTIVE_STATUSES
    before = run_events(paths, run_id)
    start = first_run_start(jsonl.before_marker(before))
    now_hash, read_error = read_identity(client, private)  # step 4's read
    inventory = client.list_endpoints(teardown=True)  # step 5's list and account guard: a refusal changes nothing
    report = guards.account_guard(inventory, private, state.account_label, guards.load_all_states(paths.state))
    log: Any
    try:
        log = EventLog(paths.events(run_id), run_id, clock)  # step 3: the tail repaired under the run lock
    except OSError as exc:  # [AD120] the teardown goes on; it cannot report success it cannot record
        say(f"the run's events file could not be repaired or written ({describe(exc)}); the teardown goes on "
            "without writing events and will not report success: run teardown --run again once the disk has room")
        log = _UnwritableEvents(paths.events(run_id), exc)
    events = _BestEffortEvents(log, say)
    events.emit("recovery_start", command="teardown", accept_vanished=bool(accept_vanished),
                accept_identity=accept_identity_reason is not None, state_status=initial_status,
                ledger_status=ledger_status)
    _teardown_identity(guard, events, now_hash, read_error, accept_identity_reason, say)  # step 4
    own = [row for row in report.leftovers  # step 5 [T6]
           if row.get("pending_run_id") != run_id and carries_run_name(row["name"], run_id, state.arm, state.model)]
    if own:
        events.emit("deviation", kind="own_name_leftover",
                    detail=f"{len(own)} bench endpoint(s) carry this run's name but are in no state file; they are "
                           "never adopted: delete them in the console")
        for row in own:
            say(f"own-name leftover {row['name']}: delete it in the console")
    unresolved_open = unresolved_create_open(guards.Ledger.load(paths.ledger), state)  # [AD113]
    if unresolved_open:
        say(f"run {run_id}: {unresolved_create_text(state.unresolved_create or {})}")
    reopen_failed = _reopen_listed(client, guard, events, report, say)  # step 6 [T4.4]
    if accept_vanished:
        _accept_vanished(client, guard, events, clock, say)  # step 7 [T4.1]
    bill_initializing, uptime_lag_s, workers_max = run_teardown_settings(start, plan)  # step 8 [R16]
    teardown = Teardown(client, guard, log, clock, idle_timeout_s=run_idle_timeout_s(start, plan, state.arm),
                        drain_s=plan.global_.teardown_drain_s, say=say,
                        body_sha256=_pending_body_sha(paths, run_id, (state.pending_create or {}).get("name")),
                        bill_initializing=bill_initializing, uptime_lag_s=uptime_lag_s, workers_max=workers_max,
                        run_id=run_id)
    if state.alive_ids() or state.pending_create is not None:
        torn = teardown.run()
    else:
        say(f"run {run_id}: nothing to tear down (every endpoint is proven deleted)")
        torn = True
    torn = _after_recovery(client, private, paths, guard, events, clock, say, notify, was_active) and torn  # step 9
    try:  # [AD115] confirmed deletions whose endpoint_deleted event is missing
        write_missing_deletions(state, run_events(paths, run_id), events.emit)
    except (OSError, ValueError) as exc:
        events.failures += 1
        say(f"could not check the endpoint_deleted events: {describe(exc)}")
    def unrecorded() -> int:
        return events.failures + teardown.event_write_failures + int(isinstance(log, _UnwritableEvents))

    ok = torn and not own and not reopen_failed and not unresolved_open and unrecorded() == 0
    nothing = not state.created and state.pending_create is None and not unresolved_open  # [AD111]
    _recovery_records(paths, guard, events, clock, notify, before, initial_status, was_active, ok,  # step 10
                      gates.clock_offset_interval(client.last_date), say, nothing_created=nothing,
                      marker_detail=unresolved_create_text(state.unresolved_create) if unresolved_open
                      and state.unresolved_create else None)
    if unrecorded():  # [AD120] never report success that could not be recorded
        ok = False
        say(f"{events.failures + teardown.event_write_failures} event(s) of this teardown could not be written; it "
            "does not count as finished: run teardown --run again once the events file is writable, and it "
            "records what is missing")
    return TeardownOutcome(ok=ok, vanished_left=tuple(sorted(state.vanished_ids())),
                           own_name_leftovers=tuple(row["name"] for row in own))


def _teardown_identity(guard: guards.Guard, events: _BestEffortEvents, now_hash: str | None,
                       error: BaseException | None, reason: str | None, say: Callable[[str], None]) -> bool:
    """Step 4 [T4.5, AD50, AD71]: tell the guard the identity read in this process. On a mismatch
    (or an unreadable id) an account_mismatch deviation: PATCH and DELETE still run after the
    live-name check, but nothing is confirmed deleted. With --accept-identity (account_guard has
    already passed in this process) the owner's reason is logged and the current identity (the
    hash, or "unreadable" when the read raised) replaces the recorded one. Returns whether
    deletions can be confirmed."""
    recorded = guard.state.account_identity
    if identity_matches(recorded, now_hash, error):
        if error is None:
            guard.set_account_identity(now_hash)
        elif recorded == guards.UNREADABLE_IDENTITY:
            guard.set_account_identity(guards.UNREADABLE_IDENTITY)
        if reason is not None:
            say("the account identity matches the one recorded at run start: --accept-identity changes nothing")
        return True
    what = _mismatch_words(recorded, error)
    if reason is not None:
        events.emit("deviation", kind="account_mismatch",
                    detail=f"--accept-identity: {what}; the account check passed in this process, and the owner "
                           f"accepted the current identity: {reason}")
        guard.replace_account_identity(now_hash if error is None else guards.UNREADABLE_IDENTITY)
        say("the current account identity is recorded: deletions are proven as usual from now on")
        return True
    detail = "unreadable" if error is not None else (
        f"{what}: PATCH and DELETE still run after the live-name check, but nothing is confirmed deleted; run "
        f"teardown --run {guard.state.run_id} --accept-identity --reason TEXT once you have checked the account")
    events.emit("deviation", kind="account_mismatch", detail=detail)
    if error is None:
        guard.set_account_identity(now_hash)
    say(f"account identity: {what}; nothing will be confirmed deleted (teardown --run --accept-identity)")
    return False


def _reopen_listed(client: api.RunPodClient, guard: guards.Guard, events: _BestEffortEvents,
                   report: guards.AccountReport, say: Callable[[str], None]) -> bool:
    """Step 6 [T4.4]: this run's ids that a state marks deleted but the list still shows are read
    back and re-opened (live-name check), so PATCH, drain and DELETE run again and only a DELETE
    sent after the re-open proves them. Returns whether one could not be re-opened."""
    failed = False
    for row in report.deleted_but_listed:
        if row["run_id"] != guard.state.run_id:
            continue
        endpoint_id = row["id"]
        try:
            live = client.get_endpoint(endpoint_id, teardown=True)
            if live is None:
                say(f"{endpoint_id} was listed, but its read-back is a 404 now; it stays deleted (the re-list checks it)")
                continue
            guard.reopen_deleted(endpoint_id, live)
        except (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError) as exc:
            failed = True
            events.emit("deviation", kind="teardown_refused", endpoint_id=endpoint_id,
                        detail=f"re-opening a deleted endpoint that is still listed was refused by a guard "
                               f"({type(exc).__name__}); the endpoint is left for the owner")
            continue
        except api.RunPodError as exc:
            failed = True
            say(f"could not read {endpoint_id} back to re-open it ({describe(exc)}); run teardown --run again")
            continue
        events.emit("deviation", kind="reopened_deleted", endpoint_id=endpoint_id,
                    detail="an endpoint this run marked deleted is still listed: it is re-opened after a fresh "
                           "read-back and live-name check; PATCH, drain and DELETE follow, and only a DELETE sent "
                           "after the re-open proves it")
    return failed


def _accept_vanished(client: api.RunPodClient, guard: guards.Guard, events: _BestEffortEvents, clock: Any,
                     say: Callable[[str], None]) -> None:
    """Step 7 [T4.1]: a vanished id is accepted as deleted only when a GET is an API 404,
    VANISHED_MIN_LISTS complete lists at t0, t0 + VANISHED_MIN_SPAN_S/2 and t0 + VANISHED_MIN_SPAN_S
    do not show it, and a final GET at least AWAIT_404_STEP_S after the first is an API 404 again.
    A live endpoint goes back to the normal teardown; anything else leaves the id vanished."""
    ids = sorted(guard.state.vanished_ids())
    if not ids:
        say("--accept-vanished: the run has no vanished endpoint")
        return
    if not guard.identity_matches():
        say("--accept-vanished: nothing can be accepted while the account identity does not match")
        return
    first_404: dict[str, float] = {}
    for endpoint_id in ids:
        live = _vanished_read(client, events, endpoint_id, say)
        if live is _UNREAD:
            continue
        if live is not None:
            say(f"vanished endpoint {endpoint_id} answers again: it goes back to the normal teardown")
            continue
        first_404[endpoint_id] = clock.time()
    if not first_404:
        return
    t0 = clock.time()
    listed: set[str] = set()
    for k in range(constants.VANISHED_MIN_LISTS):
        _nap(clock, t0 + constants.VANISHED_MIN_SPAN_S * k / (constants.VANISHED_MIN_LISTS - 1) - clock.time())
        try:
            rows = client.list_endpoints(teardown=True)  # no pre-emptive pause [AD116, AD152]
        except api.RunPodError as exc:
            say(f"--accept-vanished: a complete list failed ({describe(exc)}); the ids stay vanished")
            return
        listed |= {row.get("id") for row in rows if isinstance(row, Mapping)} & set(first_404)
    for endpoint_id, t_first in sorted(first_404.items()):
        if endpoint_id in listed:
            say(f"vanished endpoint {endpoint_id} was listed again: it stays vanished")
            continue
        _nap(clock, t_first + constants.AWAIT_404_STEP_S - clock.time())
        live = _vanished_read(client, events, endpoint_id, say)
        if live is _UNREAD or live is not None:
            say(f"vanished endpoint {endpoint_id}: the second read was not a 404; it stays vanished")
            continue
        events.emit("deviation", kind="vanished_accepted", endpoint_id=endpoint_id,
                    detail=f"{constants.VANISHED_MIN_LISTS} complete lists over {constants.VANISHED_MIN_SPAN_S:g} s and "
                           f"a second API 404 at least {constants.AWAIT_404_STEP_S:g} s after the first show the "
                           "endpoint gone: it is accepted as deleted (teardown --run --accept-vanished)")
        wall = clock.time()
        try:
            guard.confirm_deleted(endpoint_id, deleted_wall=wall, proof="vanished_accepted")
        except guards.NotAllowed as exc:
            say(f"vanished endpoint {endpoint_id}: the acceptance was refused ({exc})")
            continue
        except OSError as exc:
            events.emit("deviation", kind="deleted_unconfirmed", endpoint_id=endpoint_id,
                        detail=f"the vanished endpoint's acceptance could not be saved ({describe(exc)}); the next "
                               "teardown --run --accept-vanished proves it again")
            continue
        events.emit("endpoint_deleted", endpoint_id=endpoint_id, deleted_wall=wall, proof="vanished_accepted")


_UNREAD = object()


def _vanished_read(client: api.RunPodClient, events: _BestEffortEvents, endpoint_id: str,
                   say: Callable[[str], None]) -> Any:
    """One read-back of a vanished id: the object, None (an API 404) or _UNREAD (it failed)."""
    try:
        return client.get_endpoint(endpoint_id, teardown=True)
    except (guards.ProductionTouch, guards.NotAllowed, bodies.BodyError) as exc:
        events.emit("deviation", kind="teardown_refused", endpoint_id=endpoint_id,
                    detail=f"a read of a vanished endpoint was refused by a guard ({type(exc).__name__})")
    except api.RunPodError as exc:
        say(f"vanished endpoint {endpoint_id} could not be read ({describe(exc)}); it stays vanished")
    return _UNREAD


def _after_recovery(client: api.RunPodClient, private: config.Private, paths: Paths, guard: guards.Guard,
                    events: _BestEffortEvents, clock: Any, say: Callable[[str], None], notify: Callable[..., bool],
                    was_active: bool) -> bool:
    """Step 9 [T8, L10, AD50, AD114]: one complete re-list (final_list: spaced retries, no
    pre-emptive pause); an id this run confirmed deleted that is listed again leaves the teardown
    unfinished. The production endpoints are compared with the run's saved snapshot for a run
    that was active when the command began, or whose comparison is owed (state.snapshot_owed: its
    own final list failed); a finished, compared run is not compared again, as its snapshot may
    be days old. When the list keeps failing and a comparison is owed, the flag is set and the
    teardown counts as unfinished; once compared, the flag is cleared."""
    state = guard.state
    owed = was_active or state.snapshot_owed
    rows, error = final_list(client, clock)
    if rows is None:
        detail = f"the final re-list failed ({describe(error) if error else 'no answer'}); deleted ids were not re-checked"
        if owed:
            detail += " and the production-snapshot comparison is still owed (teardown --run performs it)"
            try:
                if not state.snapshot_owed:
                    guard.set_snapshot_owed(True)
            except Exception as exc:  # noqa: BLE001 - the outcome below is unfinished either way
                say(f"could not record that the production-snapshot comparison is owed: {describe(exc)}")
        events.emit("deviation", kind="teardown_error", detail=detail)
        return not owed
    listed = {row.get("id") for row in rows if isinstance(row, Mapping)}
    again = sorted(state.deleted_ids() & listed)
    if again:
        say(f"{len(again)} endpoint(s) confirmed deleted are listed again; run teardown --run again to re-open them")
    if owed:
        try:
            snapshot = gates.load_snapshot(paths.snapshots_root, state.run_id)
            changes = None if snapshot is None else gates.snapshot_changes(snapshot, rows, private, state.account_label)
        except (OSError, ValueError) as exc:
            events.emit("deviation", kind="teardown_error",
                        detail=f"the production snapshot could not be compared ({describe(exc)})")
            changes = None
        else:
            if snapshot is None:
                say("no production snapshot was saved for this run; nothing to compare")
        if changes:
            detail = f"{changes} change(s) to the account's protected endpoints since the run's snapshot"
            events.emit("deviation", kind="production_changed", detail=detail)
            _record_marker(paths, state, "production_changed", detail, events, clock, notify, say)
        if state.snapshot_owed:
            try:
                guard.set_snapshot_owed(False)
            except Exception as exc:  # noqa: BLE001
                say(f"could not record that the production snapshot was compared: {describe(exc)}")
                return False
    return not again


def _record_marker(paths: Paths, state: guards.RunState, reason: str, detail: str, events: _BestEffortEvents,
                   clock: Any, notify: Callable[..., bool], say: Callable[[str], None]) -> dict[str, Any] | None:
    """A stop-everything marker for this run, its marker event (this process holds the run's lock)
    and a notification. Best effort: the run's own records must still be written."""
    try:
        with guards.Ledger.transaction(paths.ledger) as ledger:
            marker = ledger.add_marker(reason, account_label=state.account_label, run_id=state.run_id,
                                       t_wall=clock.time(), detail=detail)
    except Exception as exc:  # noqa: BLE001
        say(f"could not set the {reason} marker: {describe(exc)}")
        return None
    events.emit("marker", marker_id=marker["id"], reason=marker["reason"], account_label=marker["account_label"],
                detail=marker["detail"])
    notify("marker", arm=state.arm, model=state.model, status=reason)
    return marker


def _recovery_records(paths: Paths, guard: guards.Guard, events: _BestEffortEvents, clock: Any,
                      notify: Callable[..., bool], before: Sequence[Mapping[str, Any]], initial_status: str,
                      was_active: bool, ok: bool, interval: tuple[float, float] | None,
                      say: Callable[[str], None], *, nothing_created: bool = False,
                      marker_detail: str | None = None) -> None:
    """Step 10 [L2, AD44, AD111]: a finished teardown of a run that provably created nothing (no
    created id, no pending create, the pending create proven absent by two empty re-lists
    included, and no unresolved create awaiting the owner) finalises the record: observed_final
    true, so its commitment stops growing, as _teardown_without_state does [AD111]; otherwise
    observed_final false for a run that was active or whose teardown is unfinished. The run's own
    stop (from its events before the first recovery_start) is recorded when the ledger has none,
    so counted_attempts agrees with the report; a finished teardown of a planned or running state
    ends the run in error; a finished teardown of a run whose state is terminal while its ledger
    record is still planned or running (the run's own final ledger write failed) copies the
    state's status to the ledger, observed_final staying false [AD151]; and a finished teardown of
    a run whose state is terminal appends a
    run_end when the file has none (one lost to a failed write included [AD120]); an unfinished one
    sets the teardown_incomplete marker (unless this run already has one unacknowledged;
    marker_detail adds what the owner must do) and notifies."""
    state = guard.state
    run_id = state.run_id
    stop = stop_of(before)
    with guards.Ledger.transaction(paths.ledger) as ledger:
        run = ledger.get_run(run_id)
        if run is not None:
            if ok and nothing_created:  # nothing can exist, so nothing more can bill [AD111]
                ledger.update_run(run_id, observed_final=True)
            elif was_active or not ok:
                ledger.update_run(run_id, observed_final=False)
            reason = None if stop is None else stop.get("reason")
            if run["stop_reason"] is None and reason in constants.STOP_REASONS:
                ids = [m.get("marker_id") for m in stop.get("markers") or [] if isinstance(m, Mapping)]
                known = {marker["id"] for marker in ledger.markers}
                usable = reason == "marker" and ids and all(i in known for i in ids)
                ledger.update_run(run_id, stop_reason=reason, stop_marker_ids=ids if usable else None)
            if ok and initial_status in guards.ACTIVE_STATUSES:
                ledger.update_run(run_id, status="error")
            elif ok and initial_status in guards.TERMINAL_STATUSES and run["status"] in guards.ACTIVE_STATUSES:
                ledger.update_run(run_id, status=initial_status)  # the run's own final ledger write failed [AD151]
    if ok and initial_status in guards.ACTIVE_STATUSES:
        guard.set_status("error")
    if ok and state.status in guards.TERMINAL_STATUSES and not any(  # a run_end lost earlier is written too [AD120]
            e.get("type") == "run_end" for e in _readable_events(paths, run_id)):
        events.emit("run_end", status=state.status, stop_reason=None if stop is None else stop.get("reason"),
                    teardown_ok=True, clock_offset_s=None if interval is None else [interval[0], interval[1]],
                    fingerprints={}, worker_statuses=[], status_unreliable_polls=None,
                    event_write_failures=events.failures)
    if not ok:
        unacked = [m for m in guards.Ledger.load(paths.ledger).unacked_markers()
                   if m["reason"] == "teardown_incomplete" and m["run_id"] == run_id]
        command = keyed_command(paths, f"teardown --run {run_id}")
        if not unacked:
            what = f": {marker_detail}" if marker_detail else ""
            _record_marker(paths, state, "teardown_incomplete",
                           f"run {run_id}'s teardown did not finish{what}; run: {command}", events, clock, notify, say)
        notify("teardown_incomplete", arm=state.arm, model=state.model, status="error")


def _readable_events(paths: Paths, run_id: str) -> list[dict[str, Any]]:
    """The run's events, or none when the file cannot be read (it is then reported elsewhere)."""
    try:
        return run_events(paths, run_id)
    except (OSError, ValueError):
        return []


def _close_without_record(paths: Paths, state: guards.RunState, say: Callable[[str], None]) -> None:
    """Step 2 [T6]: a planned state with no ledger record (no endpoint, no pending create) moves to
    state/runs/closed/: its run was refused before it started."""
    source, target = paths.state_file(state.run_id), paths.closed_state_file(state.run_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, target)
    say(f"run {state.run_id} never started (a planned state without a ledger record): moved to {target}")


def _teardown_without_state(rt: Runtime, paths: Paths, plan: config.Plan, private: config.Private, run_id: str,
                            say: Callable[[str], None]) -> int:
    """Step 1 [T6]: no state file. A ledger record with status running whose endpoint name no
    complete list shows is closed as error (observed_final true) with a state file of status error
    and empty lists: no create POST precedes the first state write, so nothing can exist. A listed
    endpoint with the run's name refuses (delete it in the console); no record refuses too."""
    ledger = guards.Ledger.load(paths.ledger)
    record = ledger.get_run(run_id)
    if record is None:
        raise DriverError(f"refused: unknown run {run_id}: it has no state file and no ledger record")
    if record["status"] != "running":
        raise DriverError(f"refused: run {run_id} has no state file and its ledger status is {record['status']}; "
                          "there is nothing teardown --run can recover")
    key = read_key(rt, private, record["account_label"], "teardown")
    client = make_client(key, rt.make_transport(), ReadOnlyGuard(), rt.clock, paths.api_log(run_id), plan.global_)
    inventory = client.list_endpoints(teardown=True)  # [AD116]
    guards.account_guard(inventory, private, record["account_label"], guards.load_all_states(paths.state))
    named = sorted(row["name"] for row in inventory
                   if carries_run_name(row.get("name"), run_id, record["arm"], record["model"]))
    if named:
        raise DriverError(f"refused: run {run_id} has no state file, yet the account lists endpoint(s) with its name: "
                          f"{', '.join(named)}; delete it in the console, then run teardown --run again")
    with guards.Ledger.transaction(paths.ledger) as ledger:
        ledger.update_run(run_id, status="error", observed_final=True)
    guards.RunState(run_id=run_id, arm=record["arm"], model=record["model"], account_label=record["account_label"],
                    status="error").save(paths.state_file(run_id))
    say(f"run {run_id}: no endpoint carries its name; its ledger record is closed as error and an empty state file "
        "is written")
    return EXIT_OK


def cmd_teardown(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`teardown --run RUN_ID [--accept-vanished] [--accept-identity --reason TEXT]`: holds the run
    lock (non-blocking: refused while held) and keeps the machine awake [T6, T7]."""
    check_process(rt, "teardown")
    paths = rt.paths(args)
    gates.check_data_dir(paths.data, paths.root, mode="keyed")
    gates.check_pins(paths.plan, paths.private, paths.root)
    plan, private = load_configs(paths)
    reason = args.reason
    if args.accept_identity:
        if reason is None or not reason.strip():
            raise DriverError("refused: --accept-identity needs --reason TEXT, why the current account identity may be "
                              "accepted")
        check_owner_reason("--accept-identity", reason)
        con.say(f"note: {EXPORT_RULE}")
    elif reason is not None:
        raise DriverError("refused: --reason belongs to --accept-identity")
    try:
        state_file = paths.state_file(args.run)
    except ValueError:
        raise DriverError(f"refused: {args.run!r} is not a run id") from None
    lock = gates.RunLock(paths.state, args.run).acquire(blocking=False)
    try:
        with rt.keep_awake():
            if not state_file.is_file():
                return _teardown_without_state(rt, paths, plan, private, args.run, con.say)
            state = guards.RunState.load(state_file)
            if (state.status == "planned" and guards.Ledger.load(paths.ledger).get_run(state.run_id) is None
                    and not state.created and state.pending_create is None):
                _close_without_record(paths, state, con.say)
                return EXIT_OK
            start = first_run_start(jsonl.before_marker(run_events(paths, state.run_id)))
            key = read_key(rt, private, state.account_label, "teardown")
            guard = run_guard(private, state, paths,
                              patch_validator=patch_validator_for(run_idle_timeout_s(start, plan, state.arm)))
            client = make_client(key, rt.make_transport(), guard, rt.clock, paths.api_log(state.run_id), plan.global_)
            outcome = teardown_run(client, guard, plan, private, paths, rt.clock, con.say,
                                   accept_vanished=args.accept_vanished,
                                   accept_identity_reason=reason if args.accept_identity else None, notify=rt.notify)
    finally:
        lock.release()
    if outcome.vanished_left:
        con.warn(f"vanished endpoint(s) still count as alive: {', '.join(outcome.vanished_left)}; prove them gone with "
                 + keyed_command(paths, f"teardown --run {state.run_id} --accept-vanished"))
    if not outcome.ok:
        con.warn("teardown did not finish; see the teardown and deviation events, then run it again")
        return EXIT_FAILED
    con.say(f"run {state.run_id}: every endpoint is proven deleted")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# `bills` (ARCHITECTURE "collect_bills (v0.5)") [L6, L8, L12, A2, AD17, AD43, AD57-AD59, AD66]


@dataclass
class BillsResult:
    """What one `bills` call did. `failed` lists each failed read ({endpoint, error, http_status});
    `qualifying_empty` is an empty read of a run with a COMPLETED job made at least BILL_SETTLED_S
    after its last confirmed deletion (it counts as failed for --waive [AD59]); `new_markers` the
    markers this call set (bill markers and an hour_bucket_alarm); `listed_keys` the alarming
    buckets an earlier marker already lists, with that marker's id. `identity_ok` false: the
    account identity did not match, so this call's reads were stored for the record under
    identity_mismatch/ and count for nothing (`identity_words` says how it differed; `advice` what
    the owner does next) [AD82]."""

    files: list[Path] = field(default_factory=list)
    amounts: guards.BillAmounts | None = None
    recorded: bool = False
    settled: bool = False
    why: str = ""
    bound_ok: bool | None = None
    observed_usd: float | None = None
    floor_usd: float | None = None
    failed: list[dict[str, Any]] = field(default_factory=list)
    empty: bool = False
    qualifying_empty: bool = False
    new_markers: list[dict[str, Any]] = field(default_factory=list)
    alarm_keys: list[str] = field(default_factory=list)
    listed_keys: list[tuple[str, str]] = field(default_factory=list)
    waiver: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    identity_ok: bool = True
    identity_words: str = ""
    advice: str = ""

    def exit_code(self, waive: bool) -> int:
        """1 for a new marker (an hour alarm included), a failed read (with --waive, a qualifying
        empty read counts as failed) or an account identity that does not match [AD82]; else 0."""
        failed = bool(self.failed) or (waive and self.qualifying_empty)
        return EXIT_FAILED if self.new_markers or failed or not self.identity_ok else EXIT_OK


WAIVER_NOTE = (
    "waiver recorded. It opens the preview gate for this deletion only (an endpoint re-opened and deleted again "
    "needs a new read or waiver). Until a counted read replaces it, the run commits max(projected worst case, "
    "observed bound, billed total) if its own wrap-up finalised it, and otherwise keeps the worst-case formula, so "
    "a waiver never lowers a commitment. The run is not settled, so it cannot open the arm gates")


def waive_problem(paths: Paths, state: guards.RunState, now: float) -> str | None:
    """Why `bills --waive` refuses before any read (exit 2), or None [AD43, AD66, AD80]: the run
    has no last confirmed deletion d, now < d + BILL_SETTLE_S, it has no ledger record, its waiver
    still stands, or a counted read (one Ledger.record_bill recorded) made at least BILL_SETTLE_S
    after d exists (the preview gate is open already). The order of `ack` is not checked: plan,
    preflight and run refuse until the ack, and this call's own read may set the marker."""
    deletion = state.last_deletion_wall()
    if deletion is None:
        return (f"refused: --waive needs every endpoint of run {state.run_id} proven deleted (it has no confirmed "
                "deletion yet); run teardown --run first")
    due = deletion + constants.BILL_SETTLE_S
    if now < due:
        return (f"refused: --waive is accepted from 2 h after the run's last confirmed deletion, at "
                f"{clockmod.utc_iso(due)}")
    ledger = guards.Ledger.load(paths.ledger)
    run = ledger.get_run(state.run_id)
    if run is None:
        return f"refused: the ledger has no record of run {state.run_id}, so no waiver can be recorded"
    if ledger.waiver_stands(run, last_deletion_wall=deletion):
        return "refused: the run already has a waiver that stands; a counted read replaces it, never another waiver"
    bill = run["bill"]
    if bill is not None and bill["read_wall"] >= due:
        return ("refused: a counted read made at least 2 h after the run's last confirmed deletion exists, so the "
                "preview gate is open already")
    return None


def _bill_sum(records: Iterable[Mapping[str, Any]], key: str) -> float:
    return math.fsum(_number(record.get(key)) or 0.0 for record in records)


def _bill_amounts(records: Sequence[Mapping[str, Any]], warnings: list[str]) -> guards.BillAmounts:
    """BillAmounts over the read's records [L12]; a negative sum (never documented) counts 0, and says so."""
    sums = {name: _bill_sum(records, key) for name, key in (
        ("gpu_usd", "gpuAmount"), ("total_usd", "totalAmount"), ("cpu_usd", "cpuAmount"), ("disk_usd", "diskAmount"),
        ("fee_usd", "feeAmount"))}
    negative = sorted(name for name, value in sums.items() if value < 0)
    if negative:
        warnings.append(f"negative bill amounts ({', '.join(negative)}) were counted as 0; check the bill by hand")
    return guards.BillAmounts(**{name: max(0.0, value) for name, value in sums.items()})


def _run_floor(events: Sequence[Mapping[str, Any]]) -> guards.BillFloor:
    """guards.bill_floor over all of a run's events, at the lowest of run_start.rates over its
    allowed types; a run without one (no endpoint was created) has a zero floor."""
    start = first_run_start(events) or {}
    rates = start.get("rates") if isinstance(start.get("rates"), Mapping) else {}
    allowed = start.get("allowed_types") if isinstance(start.get("allowed_types"), list) else []
    lowest = [rates[t] for t in allowed if isinstance(t, str) and _number(rates.get(t)) is not None and rates[t] > 0]
    if not lowest:
        return guards.BillFloor(exec_s=0.0, running_s=0.0, floor_usd=0.0)
    return guards.bill_floor(events, lowest_rate_usd_s=min(lowest))


def _bill_novelty(log: EventLog, read: api.BillingRead, seen: set[tuple[Any, Any]]) -> None:
    """shape_novelty for bill keys outside BILLING_BODY_KEYS, BILLING_RECORD_KEYS or
    BILLING_METADATA_KEYS, first time per run [A6]; the key goes into `field`, never the detail."""
    try:
        body = json.loads(read.raw_text)
    except ValueError:
        return
    if not isinstance(body, Mapping):
        return
    found = [("billing", key) for key in body if key not in constants.BILLING_BODY_KEYS]
    metadata = body.get("metadata")
    if isinstance(metadata, Mapping):
        found += [("billing_metadata", key) for key in metadata if key not in constants.BILLING_METADATA_KEYS]
    for record in body.get("records") or ():
        if isinstance(record, Mapping):
            found += [("billing_record", key) for key in record if key not in constants.BILLING_RECORD_KEYS]
    for body_type, key in found:
        if (body_type, key) in seen:
            continue
        seen.add((body_type, key))
        log.emit("deviation", kind="shape_novelty", body_type=body_type, field=str(key),
                 detail=f"a {body_type} body carried a key outside the documented set")


def _read_marker_detail(reason: str, read_wall: float, gpu_usd: float, limit_usd: float) -> str:
    when = clockmod.utc_iso(read_wall)
    if reason == "bound_check_failed":
        return (f"read at {when}: billed GPU ${gpu_usd:.6f} exceeds the observed bound ${limit_usd:.6f} by more than "
                "the bound check's tolerance")
    return f"read at {when}: billed GPU ${gpu_usd:.6f} is below the floor ${limit_usd:.6f}"


# [AD82] Appended to the detail of a bill marker that a read made under an identity mismatch set.
MISMATCHED_READ_NOTE = " (a read made while the account identity did not match: stored for the record, not counted)"


def _read_bound_check_ok(ledger: guards.Ledger, run_id: str, read_wall: float, amounts: guards.BillAmounts,
                         floor_usd: float) -> bool:
    """[AD82] Ledger.bound_check_ok made on one read's own amounts, never recorded: a scratch copy
    of the ledger records this read alone as the run's bill, and the copy is thrown away. It is the
    guards rule itself, so the comparison is the bound check's (observed bound plus its tolerance)."""
    scratch = copy.deepcopy(ledger)
    record = scratch.get_run(run_id)
    if record is None:
        return True
    record["bill"] = None
    scratch.record_bill(run_id, read_wall=read_wall, amounts=amounts, floor_usd=floor_usd, settled=False)
    return scratch.bound_check_ok(run_id)


def identity_advice(paths: Paths, run_id: str) -> str:
    """[AD82, AD50] What the owner does after an identity mismatch."""
    return ("check the RunPod console, then run "
            + keyed_command(paths, f"teardown --run {run_id} --accept-identity --reason TEXT")
            + " (it records the current identity only while the account guard passes)")


def _identity_mismatch_detail(recorded: str | None, error: BaseException | None) -> str:
    """The account_mismatch deviation of `bills` [T4.5, AD71, AD82]: "unreadable" when the read
    raised (ARCHITECTURE's detail), else how the identity differs and what that means for the reads."""
    if error is not None:
        return "unreadable"
    return (f"{_mismatch_words(recorded, error)}: this call's bill reads are stored for the record but count for "
            "nothing (no ledger record, no preview gate, no settling, no waiver, no commitment change); teardown "
            "--run --accept-identity records the current identity")


def _alarm_key_markers(ledger: guards.Ledger) -> dict[str, str]:
    """Every bucket key an hour_bucket_alarm marker lists (acknowledged or not), with the first such
    marker's id [L8]."""
    out: dict[str, str] = {}
    for marker in ledger.markers:
        if marker["reason"] == "hour_bucket_alarm":
            for key in str(marker["detail"]).split():
                out.setdefault(key, marker["id"])
    return out


def collect_bills(client: api.RunPodClient, state: guards.RunState, plan: config.Plan, private: config.Private,
                  paths: Paths, clock: Any, *, say: Callable[[str], None] = lambda text: None,
                  notify: Callable[..., bool] = _notify_nothing, waive_reason: str | None = None) -> BillsResult:
    """`bills --run`, steps 1 to 7 (the caller holds the run lock and checked --waive's preconditions).

    Never sends a PATCH or a DELETE: the client's guard only reads. 1 the account identity, then
    the events log (its tail repaired); 2 a complete list and account_guard (not refusing on
    deleted_but_listed); 3 one hour-bucket read per created endpoint, stored, with shape novelty;
    4 the amounts; 5 the floor, settlement and record_bill (an empty read of a run with a
    COMPLETED job is stored, not recorded), then the bill markers in the same ledger transaction;
    6 the hour-bucket alarm over the job windows; 7 with waive_reason, the waiver when this call's
    own read failed or was a qualifying empty read [AD59, AD66].

    [AD82] The identity does not match when the hash differs from state.account_identity, when the
    read raised while the state holds a hash, or when it succeeded while the state holds
    "unreadable" (a raising read then matches [AD50, AD71]). Then: with waive_reason, DriverError
    (exit 2) before any other read and before any event, bill or ledger write (the client's api log
    keeps its line for the account-id request), because a waiver opens the preview gate, which
    needs a trusted identity; without it, an account_mismatch deviation, each
    read stored under identity_mismatch/ (store_bill), never Ledger.record_bill (so the read opens
    no preview gate, settles nothing, replaces no waiver and changes no commitment), the markers
    still raised from the read's own amounts (bound_check_failed through Ledger.bound_check_ok on
    the read alone, bill_below_floor on the usual floor and BILL_SETTLED_S conditions, the
    hour-bucket alarm), and the result's identity_ok false (exit 1, with the advice).
    """
    run_id = state.run_id
    result = BillsResult()
    now_hash, identity_error = read_identity(client, private)  # step 1's read: nothing is written before it
    identity_ok = identity_matches(state.account_identity, now_hash, identity_error)
    if not identity_ok:
        result.identity_ok = False
        result.identity_words = _mismatch_words(state.account_identity, identity_error)
        result.advice = identity_advice(paths, run_id)
        if waive_reason is not None:  # step 7's refusal, before any bill read [AD82]
            raise DriverError(
                f"refused: --waive needs a trusted account identity, and {result.identity_words}. A waiver opens the "
                f"preview gate, so it waits until the identity matches or is accepted; no bill was read and nothing "
                f"was recorded. {result.advice[0].upper()}{result.advice[1:]}, then waive again if the bill still "
                "cannot be read",
                EXIT_REFUSED)
    log = EventLog(paths.events(run_id), run_id, clock)  # step 1: the tail repaired under the run lock
    if not identity_ok:
        log.emit("deviation", kind="account_mismatch",
                 detail=_identity_mismatch_detail(state.account_identity, identity_error))
    inventory = client.list_endpoints()  # step 2
    guards.account_guard(inventory, private, state.account_label, guards.load_all_states(paths.state))
    events = run_events(paths, run_id)
    now = clock.time()
    start = first_run_start(events)
    created = [float(entry["created_wall"]) for entry in state.created]
    begin = _number((start or {}).get("t_wall")) or min(created or [now])
    completed = any_completed(events)
    deletion = state.last_deletion_wall()
    if deletion is None:
        result.warnings.append("the run has no confirmed deletion yet (an endpoint not proven deleted, or a create "
                               "pending): bill reads count from the last confirmed deletion; run teardown --run first")
    elif now < deletion + constants.BILL_SETTLE_S:
        result.warnings.append(
            f"only {now - deletion:.0f} s have passed since the run's last confirmed deletion: the preview read counts "
            "from 2 h after it, and the bill settles only from 24 h after it; read it again later")
    elif now < deletion + constants.BILL_SETTLED_S:
        result.notes.append("a preview read (at least 2 h after the last confirmed deletion): it settles nothing; the "
                            "settled read comes at least 24 h after the deletion")
    seen = {(e.get("body_type"), e.get("field")) for e in events
            if e.get("type") == "deviation" and e.get("kind") == "shape_novelty"}
    reads: list[tuple[int, api.BillingRead]] = []
    if not state.created:
        result.notes.append("the run created no endpoint: there is no bill to read")
    for index, entry in enumerate(state.created):  # step 3
        try:
            read = client.billing_serverless(entry["endpoint_id"], "hour", start=begin - BILL_LEAD_S, end=now)
        except api.RunPodError as exc:  # an error answer (A2's refusals included [AD66]) or a transport failure
            result.failed.append({"endpoint": index, "error": type(exc).__name__, "http_status": http_status(exc)})
            say(f"the bill read of endpoint {index} failed: {describe(exc)}")
            continue
        result.files.append(store_bill(paths, state.account_label, run_id, index, entry["endpoint_id"], read, now,
                                       identity_ok=identity_ok))
        reads.append((index, read))
        _bill_novelty(log, read, seen)
    records = [record for _, read in reads for record in read.records]
    floor = _run_floor(events)
    result.floor_usd = floor.floor_usd
    late = deletion is not None and now >= deletion + constants.BILL_SETTLED_S
    below = False
    if reads:  # steps 4 and 5
        amounts = result.amounts = _bill_amounts(records, result.warnings)
        non_gpu = amounts.cpu_usd + amounts.disk_usd + amounts.fee_usd
        if non_gpu > constants.NON_GPU_WARN_USD:
            result.warnings.append(f"non-GPU charges ${non_gpu:.6f} (cpu ${amounts.cpu_usd:.6f}, disk "
                                   f"${amounts.disk_usd:.6f}, fee ${amounts.fee_usd:.6f}) exceed "
                                   f"${constants.NON_GPU_WARN_USD:.2f}; the report lists them")
        result.empty = not records and completed
        result.recorded = identity_ok and not result.empty  # [AD82] a mismatched read is never recorded
        result.qualifying_empty = result.empty and late
        result.settled, result.why = guards.bill_settled(state, gpu_usd=amounts.gpu_usd, read_wall=now,
                                                         floor_usd=floor.floor_usd, any_completed=completed)
        if result.failed:
            result.settled, result.why = False, "a read of this run failed, so the amounts may be incomplete"
        if not identity_ok:
            result.settled, result.why = False, ("the account identity does not match the one recorded at run "
                                                 "start: the read is stored for the record, not counted")
        below = late and guards.bill_below_floor(amounts.gpu_usd, floor.floor_usd, any_completed=completed)
    found = []  # step 6
    windows = job_windows(events, run_idle_timeout(events, plan, state.arm))
    for index, read in reads:
        found += [f"{run_id}#{index}/{alarm['start']}" for alarm in guards.hour_bucket_alarm(read.records, windows)]
    note = "" if identity_ok else MISMATCHED_READ_NOTE
    with guards.Ledger.transaction(paths.ledger) as ledger:
        run = ledger.get_run(run_id)
        if run is None:
            result.notes.append("the ledger has no record of this run: the read is stored but not recorded")
        else:
            if result.recorded and result.amounts is not None:
                ledger.record_bill(run_id, read_wall=now, amounts=result.amounts, floor_usd=floor.floor_usd,
                                   settled=result.settled)
            result.observed_usd = run["observed_worst_usd"]
            ledger_ok = ledger.bound_check_ok(run_id)
            read_ok = True
            if not identity_ok and result.amounts is not None:  # [AD82] the read's own amounts, unrecorded
                read_ok = _read_bound_check_ok(ledger, run_id, now, result.amounts, floor.floor_usd)
            result.bound_ok = ledger_ok and read_ok
            if not result.bound_ok:
                gpu = run["bill"]["gpu_usd"] if read_ok else result.amounts.gpu_usd  # type: ignore[union-attr]
                marker = ledger.bill_marker(
                    "bound_check_failed", account_label=state.account_label, run_id=run_id, t_wall=now,
                    detail=_read_marker_detail("bound_check_failed", now, gpu, run["observed_worst_usd"])
                    + ("" if read_ok else note))
                if marker is not None:
                    result.new_markers.append(marker)
            if below and result.amounts is not None:
                marker = ledger.bill_marker(
                    "bill_below_floor", account_label=state.account_label, run_id=run_id, t_wall=now,
                    detail=_read_marker_detail("bill_below_floor", now, result.amounts.gpu_usd, floor.floor_usd)
                    + (" (an empty read of a run with a COMPLETED job)" if result.empty else "") + note)
                if marker is not None:
                    result.new_markers.append(marker)
        listed = _alarm_key_markers(ledger)
        result.listed_keys = sorted((key, listed[key]) for key in set(found) & set(listed))
        result.alarm_keys = sorted(set(found) - set(listed))
        if result.alarm_keys:
            result.new_markers.append(ledger.add_marker("hour_bucket_alarm", account_label=state.account_label,
                                                        run_id=run_id, t_wall=now, detail=" ".join(result.alarm_keys)))
    for marker in result.new_markers:
        log_marker_event(paths, run_id, marker, clock, own=log)
        notify("marker", arm=state.arm, model=state.model, status=marker["reason"])
    if waive_reason is not None:  # step 7
        result.waiver = _record_waiver(paths, state, log, clock, result, waive_reason, deletion, say)
    return result


def _record_waiver(paths: Paths, state: guards.RunState, log: EventLog, clock: Any, result: BillsResult,
                   reason: str, deletion: float | None, say: Callable[[str], None]) -> dict[str, Any] | None:
    """collect_bills step 7 [AD43, AD57, AD59, AD66]: a waiver only when this call's own read failed
    (an error answer or a transport failure) or was an empty read of a run with a COMPLETED job
    made at least BILL_SETTLED_S after the last confirmed deletion; the bill_waived deviation names
    the reason and each failure's error class and HTTP status ("empty" for the empty read), never a
    body. Never under an identity mismatch: collect_bills refuses --waive before any read then, and
    this check only keeps that rule if the order ever changes [AD82]."""
    if not result.identity_ok:
        say("no waiver recorded: the account identity does not match, and a waiver needs a trusted identity")
        return None
    if result.recorded:
        say("no waiver recorded: this call's read was recorded, so it counts and opens the preview gate itself")
        return None
    failures = [f"{f['error']} (HTTP {f['http_status'] if f['http_status'] is not None else 'none'})"
                for f in result.failed]
    if result.qualifying_empty:
        failures.append("empty")
    if not failures:
        say("no waiver recorded: no read failed, and an empty read made less than 24 h after the last confirmed "
            "deletion is not a failure (its charges may not have posted yet); read it again later")
        return None
    t_wall = clock.time()
    with guards.Ledger.transaction(paths.ledger) as ledger:
        ledger.record_waiver(state.run_id, t_wall=t_wall, reason=reason, last_deletion_wall=deletion)
        log.emit("deviation", kind="bill_waived",
                 detail=f"bill waived by the owner: {reason}; failed read(s): {', '.join(failures)}")
    say(WAIVER_NOTE)
    return {"t_wall": t_wall, "reason": reason}


def _say_bills(con: Console, state: guards.RunState, result: BillsResult) -> None:
    for text in result.warnings:
        con.warn(f"warning: {text}")
    for path in result.files:
        con.say(f"stored {path}")
    for text in result.notes:
        con.say(text)
    if result.amounts is not None:
        a = result.amounts
        if result.recorded:
            what = "recorded in the ledger"
        elif not result.identity_ok:
            what = (f"not recorded: stored for the record under {IDENTITY_MISMATCH_DIR}/, because the account identity "
                    "does not match")
        else:
            what = "not recorded: an empty read of a run with a COMPLETED job shows only that its charges have not posted"
        con.say(f"billed: GPU ${a.gpu_usd:.6f}, total ${a.total_usd:.6f} (cpu ${a.cpu_usd:.6f}, disk ${a.disk_usd:.6f}, "
                f"fee ${a.fee_usd:.6f}); {what}")
        if result.floor_usd is not None:
            con.say(f"floor ${result.floor_usd:.6f}: " + ("settled" if result.settled else f"not settled ({result.why})"))
        if result.why.startswith("the billed GPU USD is below the floor"):
            con.say("not settled: check the bill by hand")
    if result.bound_ok is not None:
        con.say("bound check: ok" if result.bound_ok else
                f"bound check: FAILED (billed GPU above the observed bound ${result.observed_usd:.6f} plus its tolerance)")
    for key, marker_id in result.listed_keys:
        con.say(f"hour bucket {key}: already listed by marker {marker_id}")
    if result.alarm_keys:
        con.warn(f"HOUR-BUCKET ALARM: {len(result.alarm_keys)} charged hour(s) with no job in or near them; stop "
                 "everything and investigate")
    for marker in result.new_markers:
        con.warn(f"new stop-everything marker {marker['id']} ({marker['reason']}) for run {state.run_id}: check the "
                 "console, then `ack --marker ID --reason TEXT`")
    for failure in result.failed:
        con.warn(f"failed read: endpoint {failure['endpoint']}: {failure['error']} (HTTP {failure['http_status']})")
    if not result.identity_ok:  # [AD82] exit 1
        con.warn(f"ACCOUNT IDENTITY DOES NOT MATCH: {result.identity_words}. This call's bill reads are stored for the "
                 f"record (under {IDENTITY_MISMATCH_DIR}/) but are not counted: they open no preview gate, settle "
                 "nothing, replace no waiver and change no commitment (a marker they set still stands). "
                 f"{result.advice[0].upper()}{result.advice[1:]}")


def cmd_bills(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`bills --run RUN_ID [--waive --reason TEXT]`: the run lock (non-blocking) and KeepAwake held
    throughout; --waive's preconditions refuse before any read and before the key [AD66], and an
    identity mismatch refuses --waive right after the account-id read, before any other read
    (collect_bills) [AD82]."""
    check_process(rt, "bills")
    paths = rt.paths(args)
    gates.check_data_dir(paths.data, paths.root, mode="keyed")
    gates.check_pins(paths.plan, paths.private, paths.root)
    plan, private = load_configs(paths)
    if args.waive:
        if args.reason is None or not args.reason.strip():
            raise DriverError("refused: --waive needs --reason TEXT, why the bill cannot be read")
        check_owner_reason("--waive", args.reason)
        con.say(f"note: {EXPORT_RULE}")
    elif args.reason is not None:
        raise DriverError("refused: --reason belongs to --waive")
    try:
        paths.state_file(args.run)
    except ValueError:
        raise DriverError(f"refused: {args.run!r} is not a run id") from None
    lock = gates.RunLock(paths.state, args.run).acquire(blocking=False)
    try:
        with rt.keep_awake():
            state, _ = _load_run_state(paths, args.run)
            if args.waive:
                problem = waive_problem(paths, state, rt.clock.time())
                if problem is not None:
                    raise DriverError(problem)
            key = read_key(rt, private, state.account_label, "bills")
            reader = ReadOnlyGuard([run_guard(private, state, paths)])
            client = make_client(key, rt.make_transport(), reader, rt.clock, paths.api_log(state.run_id), plan.global_)
            result = collect_bills(client, state, plan, private, paths, rt.clock, say=con.say, notify=rt.notify,
                                   waive_reason=args.reason if args.waive else None)
    finally:
        lock.release()
    _say_bills(con, state, result)
    return result.exit_code(bool(args.waive))


# ---------------------------------------------------------------------------------------------
# `ack` [L8, AD17, P1]


def cmd_ack(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`ack --marker ID --reason TEXT`: read the marker; take its run's lock (non-blocking); in one
    ledger transaction acknowledge it; then log marker_acked in that run's events (tail repaired
    first). An unknown id, an acknowledged one, an empty reason or one holding "@" [AD125] refuses
    before anything is written."""
    check_process(rt, "ack", warn=con.warn)
    paths = rt.paths(args)
    reason = args.reason
    if reason is None or not reason.strip():
        raise DriverError("refused: ack needs a non-empty --reason, the record of why it is safe to go on")
    check_owner_reason("ack", reason)
    marker = next((m for m in guards.Ledger.load(paths.ledger).markers if m["id"] == args.marker), None)
    if marker is None:
        raise DriverError(f"refused: the ledger has no marker {args.marker}")
    if marker["ack"] is not None:
        raise DriverError(f"refused: marker {marker['id']} is already acknowledged")
    con.say(f"note: {EXPORT_RULE}")
    if marker["reason"] in guards.BILL_MARKER_REASONS:
        con.say(f"note: for a {marker['reason']} marker the reason should cite the protocol amendment (before the "
                "freeze) or the DEVIATIONS.md entry (after it) that addresses the cause; ack cannot check this")
    run_id = marker["run_id"]
    lock = gates.RunLock(paths.state, run_id).acquire(blocking=False)
    try:
        with guards.Ledger.transaction(paths.ledger) as ledger:
            acked = ledger.ack_marker(marker["id"], reason=reason, t_wall=rt.clock.time())
        EventLog(paths.events(run_id), run_id, rt.clock).emit(
            "deviation", kind="marker_acked",
            detail=f"marker {acked['id']} ({acked['reason']}) acknowledged by the owner: {reason}")
    finally:
        lock.release()
    con.say(f"marker {acked['id']} ({acked['reason']}, run {run_id}) acknowledged")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------
# Reconcile and report, over the data folder or a public export [M6, P1, AD1, AD2, AD20]


def _manifest(paths: Paths) -> dict[str, Any]:
    """manifest.json of a public export (sanitize.export_public), else {}."""
    if not gates.is_public_export(paths.data):
        return {}
    try:
        manifest = json.loads((paths.data / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _run_dirs(paths: Paths, arm: str | None = None) -> list[Path]:
    """Run directories (those with an events.jsonl): <data>/raw/<run_id>, or <data>/runs/<run_id>
    in a public export; optionally of one arm (run_start.arm, case-blind)."""
    base = paths.data / "runs" if gates.is_public_export(paths.data) else paths.raw
    if not base.is_dir():
        return []
    dirs = sorted(p for p in base.iterdir() if (p / "events.jsonl").is_file())
    if arm is None:
        return dirs
    wanted = arm.strip().casefold()
    kept = []
    for directory in dirs:
        start = next((e for e in read_jsonl(directory / "events.jsonl")
                      if isinstance(e, dict) and e.get("type") == "run_start"), None)
        if start is not None and str(start.get("arm", "")).strip().casefold() == wanted:
            kept.append(directory)
    return kept


def refuse_simulate_flags(paths: Paths, run_dirs: Iterable[Path]) -> None:
    """[L4] A simulated run inside the real data folder, or a real one outside it (unless the
    folder is a public export), refuses `reconcile` and `report` (exit 2)."""
    problems = gates.simulate_flag_problems(run_dirs, real=paths.root / "data",
                                            public_export=gates.is_public_export(paths.data))
    if problems:
        raise gates.GateRefused("data_dir", "refused: the runs' simulate flags do not fit where they lie: "
                                            + "; ".join(problems))


def settled_runs(paths: Paths) -> list[str]:
    """[AD20] The runs whose bill is settled: the ledger's bill.settled, or, in a public export,
    the manifest's settled_runs."""
    manifest = _manifest(paths)
    if manifest:
        runs = manifest.get("settled_runs")
        return sorted(r for r in runs if isinstance(r, str)) if isinstance(runs, list) else []
    try:
        ledger = guards.Ledger.load(paths.ledger)
    except (OSError, ValueError):
        return []
    return sorted(run["run_id"] for run in ledger.runs if run["bill"] is not None and run["bill"]["settled"])


def reconcile_scope(arm: str | None) -> str:
    """Report.scope: "all" (the confirmatory reconcile over every E2-E4 run, PROTOCOL 7), else
    "arm:<X>", a single-arm preview ("arm:E1" is a pilot preview). The arm is upper-cased as
    write_reconcile names its file."""
    from s2zbench import reconcile  # offline only: never loaded by a keyed command

    if arm is None:
        return reconcile.SCOPE_ALL
    if not arm.strip():
        raise DriverError("--arm needs an arm id, such as E1")
    return reconcile.SCOPE_ARM_PREFIX + arm.strip().upper()


def run_reconcile(paths: Paths, arm: str | None = None) -> tuple[Any, list[str]]:
    """reconcile.Report over the confirmatory runs (scope all) or one arm's runs, and every stored
    bill read that may count, or (None, notes) without sessions [M6, AD20].

    Labels and sessions come from each run's events before its first recovery_start plus the whole
    file's endpoint_deleted events; arms_ran names the arms with a run_start among the runs kept;
    deleted_walls every endpoint_deleted of those runs; run_meta their arm, model and start time;
    settled_runs the ledger's (or a public export manifest's) settled runs. The bills and reads are
    the files analysis_bill_files names (<data>/bills/*/*.json, a read made under an identity
    mismatch left out, and the calibration arm's bills left out as the export leaves them out),
    passed one by one, so reconcile never recurses into identity_mismatch/ [AD82, AD147]."""
    from s2zbench import labeller, reconcile  # offline only: never loaded by a keyed command

    scope = reconcile_scope(arm)
    dirs = _run_dirs(paths, arm)
    refuse_simulate_flags(paths, dirs)
    notes: list[str] = []
    sessions: list[Any] = []
    starts: list[dict[str, Any]] = []
    deleted: dict[str, float] = {}
    meta: dict[str, dict[str, Any]] = {}
    pilot = 0
    for directory in dirs:
        whole = [e for e in read_jsonl(directory / "events.jsonl") if isinstance(e, dict)]
        events = jsonl.before_marker(whole)
        start = first_run_start(events)
        if start is None:
            notes.append(f"skipped {directory.name}: no run_start event")
            continue
        if arm is None and start.get("arm") not in constants.CONFIRMATORY_ARMS:
            pilot += 1
            continue
        starts.append(start)
        meta[str(start.get("run_id"))] = {"arm": start.get("arm"), "model": start.get("model"),
                                          "start_wall": start.get("t_wall")}
        deleted.update({e["endpoint_id"]: e["deleted_wall"] for e in whole
                        if e.get("type") == "endpoint_deleted" and isinstance(e.get("endpoint_id"), str)
                        and _number(e.get("deleted_wall")) is not None})
        try:
            idle = costmodel.idle_timeout_from_events(events)
        except ValueError as exc:
            notes.append(f"skipped {directory.name}: {exc}")
            continue
        labels = labeller.label_jobs(events, idle)
        tail = [e for e in whole[len(events):] if e.get("type") == "endpoint_deleted"]
        sessions.extend(costmodel.sessions_from_events(events + tail, labels, idle))
    if pilot:
        notes.append(f"{pilot} pilot or calibration run(s) (E0, E1) left out of the confirmatory reconcile")
    if not sessions:
        notes.append("no sessions to reconcile")
        return None, notes
    bill_files = analysis_bill_files(paths)  # [AD82, AD147] without identity-mismatch reads and E0's bills
    report = reconcile.reconcile(
        sessions, reconcile.load_bills(bill_files) if bill_files else [], costmodel.rates_from_events(starts),
        scope=scope, arms_ran=sorted({str(s.get("arm")) for s in starts}), deleted_walls=deleted,
        settled_runs=settled_runs(paths),
        reads=reconcile.load_bills(bill_files, latest_only=False) if bill_files else [], run_meta=meta)
    return report, notes


def write_reconcile(paths: Paths, report: Any, arm: str | None) -> Path:
    paths.analysis.mkdir(parents=True, exist_ok=True)
    out = paths.analysis / (f"reconcile-{arm.strip().upper()}.json" if arm else "reconcile.json")
    out.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out


def plan_pairs_of(plan: config.Plan | None) -> list[tuple[str, str]]:
    """Every (arm, model) of the plan without the calibration arm's (numbers.not_run) [M6]."""
    if plan is None:
        return []
    return [(arm.id, model) for arm in plan.arms.values() if arm.id != constants.CALIBRATION_ARM
            for model in arm.models]


def code_now(paths: Paths) -> dict[str, Any]:
    """{sha256, files} of the code fingerprint at report time, plus deviations_sha256 (the SHA-256
    of DEVIATIONS.md, None when it is absent) [H3, AD1]."""
    fingerprint = gates.code_fingerprint(paths.root)
    return {"sha256": fingerprint.sha256, "files": dict(fingerprint.files),
            "deviations_sha256": gates.deviations_sha256(paths.root)}


def run_report(paths: Paths, report: Any, say: Callable[[str], None], *, calibration: bool = False,
               plan: config.Plan | None = None) -> bool:
    """analysis.summarize (numbers.json, tables.md) over every run directory with a run_start, then
    figures.render; or, with `calibration`, only analysis.calibration_summary over the E0 and E1
    runs. Refuses on the simulate flags [L4]. Returns whether something was written; False means
    nothing to report (exit 1). The bills folder goes to analysis as a folder; by the storage rule
    of [AD82] analysis reads only <bills>/*/*.json and skips a document whose identity_ok is false,
    so a read stored under identity_mismatch/ is never reported. numbers.json also leaves out the
    calibration arm's bills (sanitize.calibration_bills), as the export does [AD147];
    calibration.json reads them."""
    from s2zbench import analysis  # offline only

    dirs = [d for d in _run_dirs(paths)
            if any(isinstance(e, dict) and e.get("type") == "run_start" for e in read_jsonl(d / "events.jsonl"))]
    refuse_simulate_flags(paths, dirs)
    bills_dir = paths.bills if paths.bills.is_dir() else None
    if calibration:
        try:
            summary = analysis.calibration_summary(dirs, bills_dir, out_dir=paths.analysis)
        except ValueError as exc:
            say(f"nothing to report: {exc}")
            return False
        say(analysis.render_calibration(summary))
        say(f"wrote {paths.analysis / 'calibration.json'}")
        return True
    if not dirs:
        say("nothing to report: no run directory with a run_start")
        return False
    manifest = _manifest(paths)
    first_e0 = manifest.get("first_e0_protocol_confirmatory_sha256") if manifest else None
    left_out = sanitize.calibration_bills(_run_dirs(paths), bills_dir, paths.state / "runs")  # [AD147]
    try:
        numbers = analysis.summarize(dirs, bills_dir, report, out_dir=paths.analysis, plan_pairs=plan_pairs_of(plan),
                                     code_now=code_now(paths),
                                     first_e0_confirmatory_sha256=first_e0 if isinstance(first_e0, str) else None,
                                     left_out_bills=left_out)
    except ValueError as exc:
        say(f"nothing to report: {exc}")
        return False
    say(f"wrote {paths.analysis / 'numbers.json'} and {paths.analysis / 'tables.md'}")
    try:
        from s2zbench import figures

        written = figures.render(numbers, paths.analysis / "figures")
    except ImportError as exc:
        say(f"figures skipped: {exc.name or 'matplotlib'} is not installed")
        return True
    say(f"wrote {len(written)} figure file(s) under {paths.analysis / 'figures'}")
    return True


def _say_reconcile(report: Any, say: Callable[[str], None]) -> None:
    """The console C1 summary (PROTOCOL section 7): first which runs the reconcile covers (its
    scope; a single-arm preview says it is one), then one line per start definition.

    Each line gives the verdict and whether C1 is evaluable (and why not), the judged endpoints per
    arm, the in-sample endpoints (reported, not judged), how (b) was fitted, the groups left out for
    crash restarts and for unpriced sessions with what they billed, and the descriptive per-run
    count. The verdicts are reconcile.C1Verdict, read by field name: a renamed field fails here
    rather than printing a default."""
    say(_scope_line(report.scope))
    for start_def, verdict in sorted(report.c1.items()):
        if verdict is None:
            say(f"C1 ({start_def}): not evaluable")
            continue
        say(f"C1 ({start_def}): " + ", ".join(_verdict_parts(verdict)))
    for note in report.notes:
        say(f"note: {note}")


def _scope_line(scope: Any) -> str:
    """Report.scope in words: the confirmatory reconcile, or a single-arm preview."""
    from s2zbench import reconcile  # offline only: never loaded by a keyed command

    if scope == reconcile.SCOPE_ALL:
        return "reconcile scope: all (every run in the data directory: the confirmatory C1, PROTOCOL 7)"
    if isinstance(scope, str) and scope.startswith(reconcile.SCOPE_ARM_PREFIX):
        return (f"reconcile scope: {scope} (a single-arm preview, not the confirmatory C1; "
                "`report` reconciles every run in the data directory)")
    return f"reconcile scope: {scope}"


def _verdict_parts(v: Any) -> list[str]:
    """The pieces of one C1 console line, in reading order."""
    parts = [f"passes={v.passes}",
             "evaluable" if v.evaluable else f"not evaluable ({v.not_evaluable_reason or 'no reason given'})"]
    per_arm = ", ".join(f"{arm}: {int(row.get('judged', 0))}" for arm, row in sorted(v.by_arm.items()))
    parts.append(f"judged endpoints {v.judged_endpoints}" + (f" ({per_arm})" if per_arm else ""))
    parts.append(f"in-sample endpoints {len(v.in_sample_endpoints)} (reported, not judged)")
    parts.append(f"endpoints evaluated {v.endpoints_evaluated}")
    parts.append(f"runs evaluated {v.runs_evaluated} (descriptive)")
    if v.cross_fitted:
        parts.append(f"cross-fitted over {len(v.folds)} fold(s), {v.folds_with_fallback} with a pooled fallback")
    parts.append(f"left out: {v.crash_groups} crash-restart group(s) ({v.crash_sessions} session(s), "
                 f"${v.crash_billed_usd:.4f} billed), {v.unpriced_groups} unpriced group(s) "
                 f"({v.unpriced_sessions} session(s), ${v.unpriced_billed_usd:.4f} billed)")
    return parts


def _load_plan_quietly(paths: Paths, con: Console) -> config.Plan | None:
    """The plan for plan_pairs and the status totals; an offline command still runs without it."""
    try:
        return config.load_plan(paths.plan)
    except (config.ConfigError, OSError) as exc:
        con.warn(f"warning: the plan could not be read ({exc}); the arms it lists are not shown")
        return None


def cmd_reconcile(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`reconcile [--arm X]`: the confirmatory reconcile (scope all: E2-E4), or a single-arm preview
    (scope arm:X) that says so. 1 without sessions; 2 refused on the simulate flags."""
    check_process(rt, "reconcile", warn=con.warn)
    paths = rt.paths(args)
    report, notes = run_reconcile(paths, args.arm)
    for note in notes:
        con.say(note)
    if report is None:
        return EXIT_FAILED
    out = write_reconcile(paths, report, args.arm)  # written first: the summary below only reads it
    _say_reconcile(report, con.say)
    con.say(f"wrote {out}")
    return EXIT_OK


def cmd_report(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`report [--calibration]`: the scope-all reconcile and its C1 summary, then numbers.json,
    tables.md and the figures (E0 left out, E1 in the Pilot section); with --calibration only the
    calibration summary. 1 nothing to report; 2 refused on the simulate flags."""
    check_process(rt, "report", warn=con.warn)
    paths = rt.paths(args)
    if args.calibration:
        return EXIT_OK if run_report(paths, None, con.say, calibration=True) else EXIT_FAILED
    plan = _load_plan_quietly(paths, con)
    report = _reconcile_every_run(paths, con)
    return EXIT_OK if run_report(paths, report, con.say, plan=plan) else EXIT_FAILED


def _reconcile_every_run(paths: Paths, con: Console) -> Any:
    """The scope-all reconcile that `report` and simulate's report step share: prints its notes and
    C1 summary, writes reconcile.json, returns the Report (or None without sessions)."""
    report, notes = run_reconcile(paths)
    for note in notes:
        con.say(note)
    if report is not None:
        out = write_reconcile(paths, report, None)  # written first: the summary below only reads it
        _say_reconcile(report, con.say)
        con.say(f"wrote {out}")
    return report


# ---------------------------------------------------------------------------------------------
# `status` and `init-private`


def cmd_status(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`status [--live]`: runs, each with its commitment now next to its bill and whether that bill is
    settled [AD127]; committed(now) per arm and globally (deletions from the state files);
    active runs; unacknowledged markers; vanished ids per run; the runs whose waiver stands; with
    --live (keyed), per account the account check and the bench endpoints still alive."""
    if args.live:
        check_process(rt, "status", live=True)
    else:
        check_process(rt, "status", warn=con.warn)
    paths = rt.paths(args)
    if args.live:
        gates.check_data_dir(paths.data, paths.root, mode="keyed")
        gates.check_pins(paths.plan, paths.private, paths.root)
    states = guards.load_all_states(paths.state)
    ledger = guards.Ledger.load(paths.ledger)
    now = rt.clock.time()
    plan = _load_plan_quietly(paths, con)
    records = {run["run_id"]: run for run in ledger.runs}
    deletions = deletions_of(states)
    con.say(f"runs ({len(states)}):")
    for s in states:
        record = records.get(s.run_id)
        extra = ", create pending" if s.pending_create else ""
        if s.unresolved_create:
            extra += ", UNRESOLVED CREATE (check the console)"
        extra += f", ledger {record['status']}" if record else ", no ledger record"
        if record and record["stop_reason"]:
            extra += f", stopped: {record['stop_reason']}"
        if record:  # the commitment next to the bill, so README's per-run advice can be followed [AD127]
            committed = ledger.committed_usd(record, now, last_deletion_wall=deletions.get(s.run_id))
            extra += f", committed ${committed:.4f}"
            bill = record["bill"]
            if bill is None:
                extra += ", no bill recorded"
            elif bill["settled"]:
                extra += f", bill ${bill['total_usd']:.4f} (settled)"
            else:
                extra += f", 2 h bill ${bill['total_usd']:.4f} (not settled)"
        con.say(f"  {s.run_id}: {s.arm}/{s.model} on {s.account_label}, {s.status}, {len(s.created)} created, "
                f"{len(s.deleted)} deleted{extra}")
    arms = sorted({run["arm"] for run in ledger.runs} | (set(plan.arms) if plan else set()))
    for arm_id in arms:
        runs = [r for r in ledger.runs if _same_label(r["arm"], arm_id)]
        committed = ledger.arm_committed_usd(arm_id, now, deletions)
        cap = plan.arms[arm_id].cap_usd if plan and arm_id in plan.arms else None
        cap_text = f" of cap ${cap:.2f} (left ${cap - committed:.4f})" if cap is not None else ""
        billed = math.fsum(r["bill"]["total_usd"] for r in runs if r["bill"] is not None)
        con.say(f"arm {arm_id}: {len(runs)} run(s), committed ${committed:.4f}{cap_text}, billed ${billed:.4f}")
    total = ledger.global_committed_usd(now, deletions)
    cap_text = f" of cap ${plan.global_.cap_usd:.2f} (left ${plan.global_.cap_usd - total:.4f})" if plan else ""
    con.say(f"global: committed ${total:.4f}{cap_text}")
    active = guards.active_runs(ledger, states)
    con.say("active runs: " + (", ".join(active) if active else "none"))
    unacked = ledger.unacked_markers()
    con.say("unacknowledged markers: " + ("none" if not unacked else ", ".join(
        f"{m['id']} ({m['reason']}, account {m['account_label']}, run {m['run_id']}, {clockmod.utc_iso(m['t_wall'])})"
        for m in unacked)))
    vanished = [(s.run_id, sorted(s.vanished_ids())) for s in states if s.vanished]
    con.say("vanished ids: " + ("none" if not vanished else "; ".join(
        f"run {run_id}: {', '.join(ids)}" for run_id, ids in vanished)))
    waived = sorted(gates.standing_waivers(ledger, states))
    con.say("waivers standing: " + (", ".join(waived) if waived else "none"))
    if not args.live:
        return EXIT_OK
    if plan is None:
        plan = config.load_plan(paths.plan)
    private = config.load_private(paths.private, plan)
    known = {endpoint_id: s.run_id for s in states for endpoint_id in s.created_ids()}
    exit_code = EXIT_OK
    for label in private.accounts:
        try:
            key = read_key(rt, private, label, "status")
        except keys.KeyMissing as exc:
            con.warn(f"account {label}: {exc}")
            exit_code = EXIT_FAILED
            continue
        client = make_client(key, rt.make_transport(), ReadOnlyGuard(), rt.clock, None, plan.global_)
        try:
            rows = client.list_endpoints()
        except api.RunPodError as exc:
            con.warn(f"account {label}: the endpoint list could not be read ({describe(exc)})")
            exit_code = EXIT_FAILED
            continue
        try:
            report = guards.account_guard(rows, private, label, states)
            con.say(f"account {label}: {report.own_visible} protected endpoint(s) visible, "
                    f"{len(report.leftovers)} leftover(s)")
        except guards.NotAllowed as exc:
            con.warn(f"account {label}: {exc}")
            exit_code = EXIT_FAILED
        bench = [row for row in rows if isinstance(row.get("name"), str) and row["name"].startswith(constants.BENCH_PREFIX)]
        if not bench:
            con.say(f"account {label}: no bench endpoints alive")
        for row in bench:
            owner = known.get(row["id"])
            workers = row.get("workers") if isinstance(row.get("workers"), Mapping) else {}
            con.say(f"  alive: {row['name']} ({row['id']}), workers.max {workers.get('max')}, "
                    + (f"run {owner}" if owner else "LEFTOVER: in no state file"))
    return exit_code


def cmd_init_private(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    check_process(rt, "init-private", warn=con.warn)
    paths = rt.paths(args)
    target = paths.private
    if target.exists():
        raise DriverError(f"refused: {target} exists; init-private never overwrites it")
    text = config.render_private_template(paths.template.read_text(encoding="utf-8"), config.new_salt())
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise DriverError(f"refused: {target} exists; init-private never overwrites it") from None
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(target, 0o600)
    con.say(f"wrote {target} (mode 600) with a fresh salt. Next: record the ToS date after reading RunPod's Terms "
            "of Service, then fill in each account's Keychain item, endpoint deny-list, Docker namespace, registry "
            "ids and production money settings, and each model's image reference.")
    return EXIT_OK


def _recorded_rates(paths: Paths, gpu_name: str) -> tuple[dict[str, float], str] | None:
    """The newest run_start.rates of a run on this GPU, for an offline dollar figure in `plan`."""
    best: tuple[float, dict[str, float], str] | None = None
    for directory in _run_dirs(paths):
        for event in read_jsonl(directory / "events.jsonl"):
            if not isinstance(event, dict) or event.get("type") != "run_start":
                continue
            settings = event.get("settings") if isinstance(event.get("settings"), Mapping) else {}
            rates = event.get("rates")
            if settings.get("gpu") != gpu_name or not isinstance(rates, Mapping) or not rates:
                continue
            try:
                checked = costmodel.check_rates(rates)
            except ValueError:
                continue
            wall = _number(event.get("t_wall")) or 0.0
            if best is None or wall > best[0]:
                best = (wall, checked, str(event.get("run_id")))
    return None if best is None else (best[1], best[2])


def cmd_preflight(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`preflight`: run steps 1 to 3 without the approval-document check (a confirmatory arm is
    checked with check_freeze_files(root, data, None)), including step 3's bill markers [AD17], then
    step 8 with no mutation and no snapshot saved (the production reserve [AD14] among its checks)."""
    paths = rt.paths(args)
    check_process(rt, "preflight")
    gates.check_data_dir(paths.data, paths.root, mode="keyed")
    gates.check_pins(paths.plan, paths.private, paths.root)
    plan, private = load_configs(paths)
    arm, model, account = resolve_target(plan, private, args.arm, args.model)
    run_payload = payload.build_payload(paths.handler)
    offline_gates(paths, plan, private, arm, args.model, account, run_payload=run_payload, token=None,
                  clock=rt.clock, notify=rt.notify)
    key = read_key(rt, private, account, "preflight")
    transport = rt.make_transport()
    clock = rt.clock
    g = plan.global_
    now = clock.time()
    run_id = config.make_run_id(arm.id, args.model, now)  # provisional: names the body only
    body = bodies.build_body(arm, args.model, plan, private, run_payload, run_id, now)
    log_path = paths.state / "api" / "preflight.jsonl"
    client = make_client(key, transport, ReadOnlyGuard(), clock, log_path, g)
    ctx = PreflightContext(plan, private, arm, model, account, run_id, body, paths, clock, notify=rt.notify,
                           say=con.say)
    pre = preflight(client, ctx, history_factory=lambda read_guard: make_client(key, transport, read_guard, clock,
                                                                                 log_path, g))
    for name, detail in pre.checks:
        con.say(f"ok  {name}: {detail}")
    if arm.id in constants.CONFIRMATORY_ARMS:
        con.say("PROTOCOL.md: the confirmatory freeze files are in place")
    con.say(f"expected spend ${pre.expected_usd:.4f}; worst case ${pre.projection.usd:.4f} ({pre.projection.formula})")
    con.say("preflight passed; nothing was changed")
    return EXIT_OK


def cmd_run(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """`run`: the run sequence (ARCHITECTURE "Run sequence (v0.5)"): steps 1 to 3 here, before any
    key; steps 4 to 24 in execute_run. With --standing, the owner's standing approval must cover the
    run here, before any key is read, and again in step 9, where it replaces the typed confirmation
    [AD162]."""
    paths = rt.paths(args)
    check_process(rt, "run")  # step 1
    gates.check_data_dir(paths.data, paths.root, mode="keyed")  # step 2
    gates.check_pins(paths.plan, paths.private, paths.root)
    plan, private = load_configs(paths)
    arm, _model, account = resolve_target(plan, private, args.arm, args.model)
    standing = config.load_standing(paths.standing) if args.standing else None
    problem = None if standing is None else gates.standing_problem(
        standing, arm=arm.id, now=rt.clock.time(), plan_cap_usd=plan.global_.cap_usd)
    if problem is not None:
        raise gates.GateRefused("confirm", f"refused: {problem}")
    run_payload = payload.build_payload(paths.handler)
    approval = offline_gates(paths, plan, private, arm, args.model, account, run_payload=run_payload,  # step 3
                             token=args.approve, clock=rt.clock, notify=rt.notify)
    try:
        loop = execute_run(rt, paths, plan, private, arm, args.model, account, approval, run_payload=run_payload,
                           say=con.say, standing=standing)
    except SignalReceived as sig:
        con.warn(f"interrupted by {sig.name} before the run started: nothing was created (a planned state left "
                 "behind is closed by teardown --run)")
        return EXIT_FAILED
    # The closing summary [AD84]: the run id and its status, the teardown command when the teardown did not
    # finish, then this run's throttled_advancing entries (best effort; never changes the exit code).
    con.say(f"run {loop.spec.run_id} ended: {loop.status}")
    if not loop.teardown_ok:
        con.warn("TEARDOWN DID NOT FINISH. Run: " + keyed_command(paths, f"teardown --run {loop.spec.run_id}"))
    say_throttled_advancing(paths, loop.spec.run_id, con.say)
    return EXIT_OK if loop.status == "completed" and loop.teardown_ok else EXIT_FAILED


def _throttled_advancing_line(entry: Any) -> str:
    """One printed entry of analysis.throttled_advancing_entries: {run_id, worker_id, first_t,
    last_t, advance_s} (calibration_summary's throttled_advancing shape [AD38])."""
    if not isinstance(entry, Mapping):
        raise TypeError(f"a throttled_advancing entry is a {type(entry).__name__}, not a mapping")
    first, last, advance = (_number(entry.get(key)) for key in ("first_t", "last_t", "advance_s"))
    span = (f"from {clockmod.utc_iso(first)} to {clockmod.utc_iso(last)}" if first is not None and last is not None
            else "at polls whose times are unknown")
    clock_moved = f"{advance:.1f} s" if advance is not None else "an unknown time"
    return (f"throttled_advancing: worker {entry.get('worker_id')} stayed listed THROTTLED {span} while its "
            f"container clock advanced {clock_moved}")


def say_throttled_advancing(paths: Paths, run_id: str, say: Callable[[str], None]) -> None:
    """[AD84] The closing summary of `run` (stdout only; no event, no deviation): this run's
    throttled_advancing entries, computed by analysis.throttled_advancing_entries (the function
    behind `report --calibration`'s list), one line each, then one line of advice; "none" when
    there are none. analysis is imported here, after the run's teardown and wrap-up. Best effort:
    any exception prints "throttled_advancing: not computed (<exception class>)" and changes
    neither the run's outcome nor its exit code."""
    try:
        from s2zbench import analysis  # lazily: only after the run has ended

        entries = list(analysis.throttled_advancing_entries(paths.run_dir(run_id)))
        lines = [_throttled_advancing_line(entry) for entry in entries]
    except Exception as exc:  # noqa: BLE001 - a summary line never changes the run's outcome
        say(f"throttled_advancing: not computed ({type(exc).__name__})")
        return
    if not lines:
        say("throttled_advancing: none")
        return
    for line in lines:
        say(line)
    say(f"advice: {THROTTLED_ADVANCING_ADVICE}")


def _load_run_state(paths: Paths, run_id: str) -> tuple[guards.RunState, Path]:
    try:
        state_file = paths.state_file(run_id)
    except ValueError:
        raise DriverError(f"{run_id!r} is not a run id") from None
    if not state_file.is_file():
        raise DriverError(f"no state file for run {run_id} under {paths.state / 'runs'}")
    return guards.RunState.load(state_file), state_file


# ---------------------------------------------------------------------------------------------
# `simulate` (ARCHITECTURE "simulate (v0.5)") [AD56]


SIMULATE_SKIPS = frozenset(SKIPPABLE_GATES)  # freeze (and the ledger's freeze record), arm_gate, provenance, pins, data_dir


def _confirm_automatically(prompt: gates.ConfirmPrompt) -> None:
    """simulate's confirmation: no terminal, no typed answer (the simulator spends nothing)."""


def simulate_arms(plan: config.Plan, text: str) -> list[config.Arm]:
    """`--arm X[,Y...]`: plan arms in the given order; an empty or unknown id, or a repeated one,
    refuses (exit 2)."""
    ids = text.split(",")
    if any(not part.strip() for part in ids):
        raise DriverError(f"refused: --arm {text!r} holds an empty arm id; list them as E1,E2 without spaces")
    arms = []
    for part in ids:
        try:
            arms.append(config.resolve_arm(plan, part.strip()))
        except config.ConfigError as exc:
            raise DriverError(f"refused: {exc}") from None
    repeated = sorted({arm.id for arm in arms if [a.id for a in arms].count(arm.id) > 1})
    if repeated:
        raise DriverError(f"refused: --arm repeats {', '.join(repeated)}")
    return arms


def _use_account(fake: Any, label: str) -> None:
    """Point the simulator at one account (tests.fake_runpod serves one at a time), if it can."""
    use_account = getattr(fake, "use_account", None)
    if callable(use_account):
        use_account(label)


def _simulate_run(rt: Runtime, paths: Paths, plan: config.Plan, private: config.Private, arm: config.Arm,
                  model_key: str, account: str, fake: Any, clock: Any, run_payload: payload.Payload,
                  say: Callable[[str], None]) -> RunLoop:
    """One simulated run: an approval document built in this process (commit "simulate", no git),
    run step 3 and execute_run with the simulator's dummy key, transport and clock, and the
    skippable gates skipped (run_start.gates_skipped names them; the preview gate is not one [AD56])."""
    try:
        attempt = guards.Ledger.load(paths.ledger).next_attempt(arm.id, model_key)
    except guards.NotAllowed as exc:
        raise DriverError(f"refused: {exc}") from None
    doc = config.approval_document(
        plan, arm, model_key, private, protocol_sha256=protocol_sha256(paths), handler_sha256=run_payload.sha256,
        attempt=attempt, code_sha256=gates.code_fingerprint(paths.root).sha256, commit=config.SIMULATE_COMMIT,
        freeze=None)
    config.save_approval(paths.state, doc)
    approval = offline_gates(paths, plan, private, arm, model_key, account, run_payload=run_payload,
                             token=config.approval_token_of(doc), clock=clock, notify=rt.notify, skip=SIMULATE_SKIPS)
    return execute_run(rt, paths, plan, private, arm, model_key, account, approval, run_payload=run_payload, say=say,
                       key=DUMMY_KEY, transport=fake, clock=clock, simulate=True, skip=SIMULATE_SKIPS)


def _simulated_teardown(rt: Runtime, fake: Any, clock: Any, plan: config.Plan, private: config.Private,
                        paths: Paths, run_id: str, say: Callable[[str], None]) -> TeardownOutcome | None:
    """`teardown --run` against the simulator, as the owner would after an interruption."""
    state = guards.RunState.load(paths.state_file(run_id))
    _use_account(fake, state.account_label)
    start = first_run_start(jsonl.before_marker(run_events(paths, run_id)))
    with gates.RunLock(paths.state, run_id):
        guard = run_guard(private, state, paths,
                          patch_validator=patch_validator_for(run_idle_timeout_s(start, plan, state.arm)))
        client = make_client(DUMMY_KEY, fake, guard, clock, paths.api_log(run_id), plan.global_)
        return teardown_run(client, guard, plan, private, paths, clock, say, notify=rt.notify)


def _simulated_bills(rt: Runtime, fake: Any, clock: Any, plan: config.Plan, private: config.Private, paths: Paths,
                     run_id: str, con: Console, when: str) -> BillsResult | None:
    """`bills --run` against the simulator: one stored read per endpoint, as a real call makes it.
    None when the call failed (a throttled list, an account-guard refusal): that is said, and the
    simulation carries on to its other reads and the report, as the owner would."""
    state = guards.RunState.load(paths.state_file(run_id))
    _use_account(fake, state.account_label)
    try:
        with gates.RunLock(paths.state, run_id):
            client = make_client(DUMMY_KEY, fake, ReadOnlyGuard([run_guard(private, state, paths)]), clock,
                                 paths.api_log(run_id), plan.global_)
            result = collect_bills(client, state, plan, private, paths, clock, say=con.say, notify=rt.notify)
    except (api.RunPodError, guards.NotAllowed, guards.ProductionTouch, gates.GateRefused) as exc:
        con.warn(f"bills {when} for {run_id}: the call failed: {describe(exc)}")
        return None
    gpu = f"GPU ${result.amounts.gpu_usd:.6f}" if result.amounts is not None else "no read"
    con.say(f"bills {when} for {run_id}: {gpu}, " + ("recorded" if result.recorded else "not recorded")
            + (", settled" if result.settled else "")
            + (f", new marker(s) {', '.join(m['id'] + ' ' + m['reason'] for m in result.new_markers)}"
               if result.new_markers else ""))
    return result


def _advance_to(clock: Any, target: float) -> None:
    now = clock.time()
    if target > now:
        clock.advance(target - now)


def cmd_simulate(args: argparse.Namespace, rt: Runtime, con: Console) -> int:
    """The whole pipeline against tests.fake_runpod over clock.FakeClock [AD56]: no key, no network,
    no real data folder. The listed arms in the given order, each arm's models in plan order (only
    --model when given), into one fresh or empty folder; one FakeClock and one FakeRunPod for the
    call. After each run: `teardown --run`, then a bills read once the clock is BILL_SETTLE_S +
    SIMULATE_READ_MARGIN_S past its last confirmed deletion, so the next run's preview gate and the
    bill markers act as in real runs (a refused run is recorded, never retried), and a backward wall
    step during the read cannot make it look early [AD104]. After the last run: bills at
    max(last run end, every confirmed deletion) + BILL_SETTLED_S + SIMULATE_READ_MARGIN_S for every
    run, then one report over every run in the folder. 0 when every run completed and no marker was
    set; 1 otherwise; 2 refused (data folder, arm list or model)."""
    check_process(rt, "simulate", warn=con.warn)
    root = rt.root_dir()
    data = Path(args.data_dir) if getattr(args, "data_dir", None) else Path(tempfile.mkdtemp(prefix="s2zb-sim-"))
    gates.check_data_dir(data, root, mode="simulate")
    paths = Paths(root=root, data=data,
                  plan=Path(args.plan) if getattr(args, "plan", None) else root / "config" / "plan.toml",
                  private=Path(args.private) if getattr(args, "private", None) else root / SIM_PRIVATE,
                  private_dir=data / "private")
    plan, private = load_configs(paths)
    targets = []
    for arm in simulate_arms(plan, args.arm):
        if args.model and args.model not in arm.models:
            raise DriverError(f"refused: arm {arm.id} does not run model {args.model!r}; it runs {', '.join(arm.models)}")
        for model_key in ([args.model] if args.model else list(arm.models)):
            targets.append(resolve_target(plan, private, arm.id, model_key) + (model_key,))
    fake_module = importlib.import_module("tests.fake_runpod")  # lazy: the simulator is test code
    clock = clockmod.FakeClock()
    fake = fake_module.FakeRunPod(clock, private=private, plan=plan, scenario=args.scenario, seed=args.seed)
    sim_rt = dataclasses.replace(rt, clock=clock, confirm=_confirm_automatically,
                                 keep_awake=contextlib.nullcontext, notifier=rt.notifier or _notify_nothing)
    run_payload = payload.build_payload(paths.handler)
    con.say(f"simulating {', '.join(f'{a.id} {m}' for a, _m, _acct, m in targets)} in {data}")
    ran: list[str] = []
    ended: list[float] = []  # each run's end on the fake clock
    ok = True
    for arm, _model, account, model_key in targets:
        _use_account(fake, account)
        try:
            loop = _simulate_run(sim_rt, paths, plan, private, arm, model_key, account, fake, clock, run_payload, con.say)
        except SignalReceived:
            con.say(f"simulation interrupted; data so far: {data}")
            return EXIT_FAILED
        except (DriverError, gates.GateRefused, config.ConfigError, guards.NotAllowed) as exc:
            ok = False
            con.say(f"{arm.id} {model_key}: not run (refused): {exc}")
            continue
        except api.RunPodError as exc:  # an API failure the run sequence did not turn into a stop
            ok = False
            con.warn(f"{arm.id} {model_key}: failed: {describe(exc)}")
            continue
        ran.append(loop.spec.run_id)
        ended.append(clock.time())
        ok = ok and loop.status == "completed" and bool(loop.teardown_ok)
        con.say(f"{arm.id} {model_key}: run {loop.spec.run_id} ended {loop.status}")
        try:
            outcome = _simulated_teardown(sim_rt, fake, clock, plan, private, paths, loop.spec.run_id, con.say)
        except Exception as exc:  # noqa: BLE001 - recorded; the next run's gates judge what was left
            ok = False
            con.warn(f"{arm.id} {model_key}: teardown --run failed: {describe(exc)}")
            continue
        if loop.stop_reason == "signal":
            con.say(f"simulation interrupted; data so far: {data}")
            return EXIT_FAILED
        deletion = guards.RunState.load(paths.state_file(loop.spec.run_id)).last_deletion_wall()
        if outcome is None or not outcome.ok or deletion is None:
            ok = False
            con.say(f"{arm.id} {model_key}: the teardown is unfinished, so no bill is read")
            continue
        _advance_to(clock, deletion + constants.BILL_SETTLE_S + SIMULATE_READ_MARGIN_S)  # [AD104]
        result = _simulated_bills(sim_rt, fake, clock, plan, private, paths, loop.spec.run_id, con, "at +2 h")
        ok = ok and result is not None and result.exit_code(False) == EXIT_OK
    deletions = [d for d in (guards.RunState.load(paths.state_file(r)).last_deletion_wall() for r in ran)
                 if d is not None]
    if ran:  # +24 h after the last run ended, and after every run's last confirmed deletion [AD103, AD104]
        _advance_to(clock, max(deletions + ended) + constants.BILL_SETTLED_S + SIMULATE_READ_MARGIN_S)
    for run_id in ran:
        result = _simulated_bills(sim_rt, fake, clock, plan, private, paths, run_id, con, "at +24 h")
        ok = ok and result is not None and result.exit_code(False) == EXIT_OK
    unacked = guards.Ledger.load(paths.ledger).unacked_markers()
    if unacked:
        ok = False
        con.say(f"stop-everything marker(s) set during the simulation: {marker_list(unacked)}")
    if ran:
        report = _reconcile_every_run(paths, con)
        run_report(paths, report, con.say, plan=plan)
    con.say(f"simulation data: {data}")
    return EXIT_OK if ok and ran else EXIT_FAILED


# ---------------------------------------------------------------------------------------------
# The command line


COMMANDS: dict[str, Callable[[argparse.Namespace, Runtime, Console], int]] = {
    "init-private": cmd_init_private,
    "plan": cmd_plan,
    "preflight": cmd_preflight,
    "run": cmd_run,
    "teardown": cmd_teardown,
    "status": cmd_status,
    "bills": cmd_bills,
    "ack": cmd_ack,
    "reconcile": cmd_reconcile,
    "report": cmd_report,
    "simulate": cmd_simulate,
}


def build_parser() -> argparse.ArgumentParser:
    """ARCHITECTURE's driver CLI table. Global options may come before or after the command."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--plan", default=argparse.SUPPRESS, help="plan file (default config/plan.toml)")
    common.add_argument("--private", default=argparse.SUPPRESS, help="private config (default private/private.toml)")
    common.add_argument("--data-dir", dest="data_dir", default=argparse.SUPPRESS, help="data folder (default data)")
    parser = argparse.ArgumentParser(
        prog=LAUNCHER, parents=[common],
        description="scale-to-zero-bench driver. Keyed commands (preflight, run, teardown, bills, status --live) "
                    f"and plan run only through the launcher: {LAUNCHER} <command>.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-private", parents=[common], help="write private/private.toml with a fresh salt")
    p = sub.add_parser("plan", parents=[common], help="schedule, body, projections and the approval token")
    p.add_argument("--arm", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cannot-run", dest="cannot_run", action="append", default=None, metavar="MODEL",
                   help="state that MODEL's first attempt cannot run (E2-E4; repeatable, paired with --reason)")
    p.add_argument("--reason", dest="reason", action="append", default=None, metavar="TEXT",
                   help="the reason of the --cannot-run at the same position (it goes into the public export)")
    p = sub.add_parser("preflight", parents=[common], help="every check run needs; changes nothing (keyed)")
    p.add_argument("--arm", required=True)
    p.add_argument("--model", required=True)
    p = sub.add_parser("run", parents=[common], help="one approved run (keyed)")
    p.add_argument("--arm", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--approve", required=True, metavar="TOKEN")
    p.add_argument("--standing", action="store_true",
                   help="the owner's standing approval (config/standing-approval.toml) replaces the typed confirmation")
    p = sub.add_parser("teardown", parents=[common], help="finish a run's teardown (keyed)")
    p.add_argument("--run", required=True, metavar="RUN_ID")
    p.add_argument("--accept-vanished", dest="accept_vanished", action="store_true")
    p.add_argument("--accept-identity", dest="accept_identity", action="store_true")
    p.add_argument("--reason", default=None, metavar="TEXT", help="why the identity is accepted (public export)")
    p = sub.add_parser("status", parents=[common], help="runs, commitments and markers; --live lists bench endpoints (keyed)")
    p.add_argument("--live", action="store_true")
    p = sub.add_parser("bills", parents=[common], help="store one hourly bill read per endpoint of a run (keyed)")
    p.add_argument("--run", required=True, metavar="RUN_ID")
    p.add_argument("--waive", action="store_true")
    p.add_argument("--reason", default=None, metavar="TEXT", help="why the bill is waived (public export)")
    p = sub.add_parser("ack", parents=[common], help="acknowledge one stop-everything marker")
    p.add_argument("--marker", required=True, metavar="ID")
    p.add_argument("--reason", required=True, metavar="TEXT", help="why it is safe to go on (public export)")
    p = sub.add_parser("reconcile", parents=[common], help="predictions against the stored bills")
    p.add_argument("--arm")
    p = sub.add_parser("report", parents=[common], help="reconcile, numbers.json, tables.md and figures")
    p.add_argument("--calibration", action="store_true", help="only the E0/E1 calibration summary")
    p = sub.add_parser("simulate", parents=[common], help="the whole pipeline against the fake RunPod")
    p.add_argument("--arm", required=True, metavar="X[,Y...]")
    p.add_argument("--model")
    p.add_argument("--scenario")
    p.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None, runtime: Runtime | None = None) -> int:
    rt = runtime if runtime is not None else Runtime()
    con = Console(rt.out, rt.err)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_REFUSED
    try:
        return COMMANDS[args.command](args, rt, con)
    except PreflightFailed as exc:
        for name, detail in exc.passed:
            con.say(f"ok  {name}: {detail}")
        con.warn(str(exc))
        return exc.exit_code
    except DriverError as exc:
        con.warn(str(exc))
        return exc.exit_code
    except gates.GateRefused as exc:
        con.warn(str(exc))
        return EXIT_REFUSED
    except (config.ConfigError, bodies.BodyError) as exc:
        con.warn(f"configuration error: {exc}")
        return EXIT_REFUSED
    except payload.PayloadError as exc:
        con.warn(f"refused: {exc}")
        return EXIT_REFUSED
    except keys.KeyMissing as exc:
        con.warn(str(exc))
        return EXIT_REFUSED
    except (guards.ProductionTouch, guards.NotAllowed) as exc:
        con.warn(f"refused by a guard: {exc}")
        return EXIT_REFUSED
    except api.RunPodError as exc:
        con.warn(f"RunPod API: {exc}")
        return EXIT_FAILED
    except (ValueError, OSError, ArithmeticError) as exc:  # damaged files, unreadable paths; a number too large
        con.warn(f"error: {describe(exc)}")                    # for a float [AD123]
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())

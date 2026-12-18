"""Safety guards for the process that holds the RunPod key (ARCHITECTURE.md v0.5, "guards.py").

Why this exists: the key can do anything on the account, including deleting the owner's
production endpoints, and nothing outside this process checks what a Python driver sends. So the
harness carries its own guards:

- `Guard` runs before every API request. The deny-list of every account's protected endpoints is
  checked first, for every operation, reads included. Endpoint operations are then allowed only
  on endpoints this run recorded in its state file. A create is allowed only after its name is
  recorded there (`pending_create`), and an endpoint is adopted only if the object RunPod
  returned carries that name. Before every PATCH or DELETE the live endpoint's id and name must
  still match the state file (`verify_live`). (v0.5) A deletion is recorded only with its proof:
  a 404 for an id that was sent a DELETE since it was last re-opened (`delete_sent`), or an
  accepted vanished id; and never while the account identity read in this process differs from
  the one recorded at run start [T4, AD45, AD50, AD71].
- `account_guard` proves the key reaches the account the private config describes, refuses while
  the account holds an endpoint that is neither protected nor a bench endpoint (so the deny-list
  cannot go stale silently), lists bench leftovers and (v0.5) ids a state marks deleted that are
  still listed. `quota_check` and `spend_rate_check` keep a new endpoint inside the account's
  limits, so production can still scale. `active_runs` keeps runs serial [L1].
- `Ledger` remembers every run's projected, observed and billed spend, its single-use approval
  token, the stop-everything markers, the confirmatory freeze and bill waivers, under an exclusive
  lock: the arm and global caps span several processes [L2, L5-L8, L11, L12, AD1, AD17, AD43, AD44].
- `SpendGuard` bounds a run's spend from worst-case rates times observed job and worker time,
  never from the billing model under test [S1-S7, S10]. Rows are classified only through
  `workerstate`; a job's open time is credited only under PROTOCOL 6's three conditions; a run
  stops when the bound plus the drain reserve reaches the cap.
- `bill_floor`, `bill_settled` and `bill_below_floor` decide when a bill is settled [L6, AD17];
  `hour_bucket_alarm` finds GPU charges in hours with no job [L8, L12].
- State and ledger files are replaced atomically and flushed with F_FULLFSYNC [C1x], so a crash or
  a power cut cannot tear the allow-list or the memory of the caps.

Refusal messages never repeat an endpoint id or name that is not provably the bench's own: an
unknown id may be a production endpoint missing from the deny-list.

Standard library only (ARCHITECTURE.md, principle 5), plus the package's own stdlib-only modules.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from s2zbench import constants, jsonl, workerstate
from s2zbench.clock import utc_iso

PathLike = str | os.PathLike[str]

BENCH_PREFIX = constants.BENCH_PREFIX
ACCOUNT_OPS = frozenset({"create", "account_read"})
ENDPOINT_OPS = frozenset({"endpoint_read", "endpoint_write", "job"})
OPS = ACCOUNT_OPS | ENDPOINT_OPS
# The words a `stop` event may carry (ARCHITECTURE "Events"); the module copy switched to the
# shared tuple in v0.5.
STOP_REASONS = constants.STOP_REASONS
TERMINAL_STATUSES = frozenset(constants.TERMINAL_RUN_STATUSES)
ACTIVE_STATUSES = frozenset(constants.RUN_STATUSES) - TERMINAL_STATUSES  # planned, running
# A run consumed its approval token once it started; a planned run has not.
CONSUMED_STATUSES = frozenset({"running"}) | TERMINAL_STATUSES
# Kept as names for readers of v0.4; the values are the shared ones (ARCHITECTURE "constants.py").
KNOWN_WORKER_STATUSES = constants.KNOWN_WORKER_STATUSES
BILLED_POSSIBLE_STATUSES = constants.BILLED_STATUSES
# RunPod once appended this to an endpoint's name when FlashBoot was set; the live-name checks
# accept it (ARCHITECTURE.md, "Run ids and names").
FB_SUFFIX = " -fb"
# spend_rate_check leaves a fifth of the account's spend-rate limit for production.
SPEND_RATE_HEADROOM = 0.8
# Every serverless GPU costs far more than this per second. A lower rate means a unit slip (an
# hourly price divided by 3600 twice, a per-millisecond figure) that would loosen every cap by
# orders of magnitude, so it is refused.
MIN_PLAUSIBLE_RATE_USD_S = 1e-5
HOUR_S = 3600.0
# The proofs a confirmed deletion may carry [T4.1, T4.2].
DELETION_PROOFS = ("delete_404_relist", "vanished_accepted")
# The identity teardown --run --accept-identity records when the account id cannot be read [AD50].
UNREADABLE_IDENTITY = "unreadable"
# The markers `bills` and preflight set at most once per run [AD17].
BILL_MARKER_REASONS = ("bound_check_failed", "bill_below_floor")

_ENDPOINT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# Bench names are compared exactly, so they are plain tokens: no spaces, no control characters.
_BENCH_NAME = re.compile(re.escape(BENCH_PREFIX) + r"[A-Za-z0-9][A-Za-z0-9._-]{0,190}")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")
# gates.account_identity_hash gives 64 hex; UNREADABLE_IDENTITY also fits. The value is only ever
# compared for equality, so the rule only keeps damaged or hostile text out of the state file.
_IDENTITY = re.compile(r"[A-Za-z0-9_-]{1,128}")
_MARKER_ID = re.compile(r"M[1-9][0-9]*")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_STATE_KEYS = (
    "run_id", "arm", "model", "account_label", "account_identity", "pending_create", "unresolved_create",
    "created", "deleted", "vanished", "delete_sent", "snapshot_owed", "status",
)
# State keys a file written before AD113/AD114 lacks; such a file loads with their defaults.
_STATE_KEYS_ADDED = {"unresolved_create": None, "snapshot_owed": False}
_CREATED_KEYS = frozenset({"endpoint_id", "name", "created_wall"})
_DELETED_KEYS = frozenset({"endpoint_id", "deleted_wall", "proof"})
_VANISHED_KEYS = frozenset({"endpoint_id", "first_404_wall"})
_DELETE_SENT_KEYS = frozenset({"endpoint_id", "t_wall", "answered_status"})
_PENDING_KEYS = frozenset({"name", "t_wall"})
_UNRESOLVED_KEYS = frozenset({"endpoint_id", "name", "t_wall"})
_LEDGER_KEYS = ("runs", "markers", "freeze")
_RUN_KEYS = (
    "run_id", "arm", "model", "account_label", "approval_token",
    "projected_worst_usd", "worst_rate_usd_s", "drain_reserve_usd",
    "observed_worst_usd", "observed_wall", "observed_final",
    "bill", "waiver", "stop_reason", "stop_marker_ids", "status",
)
_BILL_KEYS = (
    "read_wall", "gpu_usd", "total_usd", "cpu_usd", "disk_usd", "fee_usd", "floor_usd", "settled",
    "settled_read_wall",
)
_BILL_AMOUNTS = ("gpu_usd", "total_usd", "cpu_usd", "disk_usd", "fee_usd")
_MARKER_KEYS = ("id", "reason", "account_label", "run_id", "t_wall", "detail", "ack")
_ACK_KEYS = frozenset({"t_wall", "reason"})
_WAIVER_KEYS = frozenset({"t_wall", "reason"})
_FREEZE_KEYS = ("tag", "tag_commit", "protocol_sha256", "run_id", "t_wall")
_AMOUNT_PARTS = ("gpuAmount", "cpuAmount", "diskAmount", "feeAmount", "gpu_usd", "disk_usd")


class ProductionTouch(Exception):
    """A request named a deny-listed endpoint. The run must stop; never catch this to continue."""


class NotAllowed(Exception):
    """A request, a body, an inventory, a ledger change or the configuration failed a guard rule
    other than the deny-list."""


# [AD126] The detail of every balance_drop stop and marker. The drop is the whole account's, so it
# includes production's spending, and the limit gives away the private production_spend_usd_per_h:
# the amounts go to the console only (SpendStop.drop_usd and limit_usd), never into a record.
# sanitize.BALANCE_DROP_DETAIL repeats this text for the export's own replacement.
BALANCE_DROP_DETAIL = ("the account balance dropped by more than the arm cap plus the production allowance since "
                       "preflight's balance read; stop everything")


class SpendStop(Exception):
    """A stop rule fired (PROTOCOL section 6): cancel queued jobs, then tear down.

    `reason` is one of STOP_REASONS, the word the driver writes into the `stop` event, so it is
    checked here rather than trusted; `detail` is a sentence for the operator with amounts and
    counts, never identifiers. A balance_drop stop's detail is BALANCE_DROP_DETAIL, and its
    amounts ride apart in `drop_usd` and `limit_usd`, for the console only [AD126].
    """

    def __init__(self, reason: str, detail: str = "", *, drop_usd: float | None = None,
                 limit_usd: float | None = None) -> None:
        if reason not in STOP_REASONS:
            raise ValueError(f"unknown stop reason {reason!r}; expected one of {', '.join(STOP_REASONS)}")
        super().__init__(reason, detail)
        self.reason = reason
        self.detail = detail
        self.drop_usd = drop_usd
        self.limit_usd = limit_usd

    def __str__(self) -> str:
        return f"{self.reason}: {self.detail}" if self.detail else self.reason


# ---------------------------------------------------------------------------------------------
# Small validators


def _is_int(value: Any) -> bool:
    """A real int. bool is excluded because True == 1 would pass a quota or worker-count check."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """A finite int or float. NaN must never reach a cap comparison: `NaN >= cap` is always
    False, so a single NaN would switch a spend cap off without any error. An int too large for a
    float (JSON allows 310 digits and more) is no number either: math.isfinite would raise
    OverflowError for it [AD123]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _number(name: str, value: Any, minimum: float | None = None) -> float:
    if not _is_number(value):
        raise ValueError(f"{name} must be a finite number, got {_short(value)}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {_short(value)}")
    return float(value)


def _optional_number(name: str, value: Any, minimum: float | None = None) -> float | None:
    return None if value is None else _number(name, value, minimum)


def _rate(name: str, value: Any) -> float:
    """A worst-case rate in USD per second, refused if implausibly low (see MIN_PLAUSIBLE_RATE_USD_S)."""
    rate = _number(name, value)
    if rate < MIN_PLAUSIBLE_RATE_USD_S:
        raise ValueError(
            f"{name} {rate!r} is implausibly low for a GPU; it must be USD per second "
            f"(at least {MIN_PLAUSIBLE_RATE_USD_S})"
        )
    return rate


def _flag(name: str, value: Any) -> bool:
    """A real bool: a truthy string such as "false" must never switch a rule."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {_short(value)}")
    return value


def _bool_field(name: str, value: Any) -> bool:
    """A bool field of a guard file: anything else means the file is damaged (ValueError, like
    every other schema problem, so loaders report it with the path)."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {_short(value)}")
    return value


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {_short(value)}")
    return value


def _reason_text(what: str, value: Any) -> str:
    """An owner's reason: non-blank text, refused rather than recorded empty, because the reason
    is the only record of why a refusal was lifted (ack, waiver)."""
    if not isinstance(value, str) or not value.strip():
        raise NotAllowed(f"refused {what}: a non-empty reason is required")
    return value


def _valid_endpoint_id(value: Any) -> bool:
    """RunPod ids are short [A-Za-z0-9_-] tokens. Anything else (a slash, a dot, a space) could
    change the URL the id is pasted into, so it is refused rather than escaped."""
    return isinstance(value, str) and _ENDPOINT_ID.fullmatch(value) is not None


def _valid_run_id(value: Any) -> bool:
    """Run ids become file names, so they must not be able to climb out of data/state/runs/."""
    return isinstance(value, str) and _RUN_ID.fullmatch(value) is not None


def _valid_bench_name(value: Any) -> bool:
    return isinstance(value, str) and _BENCH_NAME.fullmatch(value) is not None


def _valid_identity(value: Any) -> bool:
    return isinstance(value, str) and _IDENTITY.fullmatch(value) is not None


def live_name_matches(live_name: Any, expected_name: str) -> bool:
    """The live-name rule: the exact name, or the exact name plus " -fb".

    Public so that the driver's re-list after a lost create answer matches names with the same
    rule that Guard.allow, Guard.verify_live and Guard.reopen_deleted apply.
    """
    return (
        isinstance(live_name, str)
        and isinstance(expected_name, str)
        and live_name in (expected_name, expected_name + FB_SUFFIX)
    )


def _fold(value: str) -> str:
    """Normalise an id for deny-list matching (stripped, case-folded), so a variant spelling of a
    protected id is still refused. The allow-list, by contrast, matches exactly."""
    return value.strip().casefold()


def _production_set(production_ids: Any, what: str = "the production deny-list") -> frozenset[str]:
    """Validate and fold a deny-list.

    A bare string is refused: iterating it would yield single characters and silently turn the
    deny-list into one that matches nothing. An empty list is refused too: without at least one
    protected id the account guard cannot prove which account the key reaches.
    """
    if isinstance(production_ids, (str, bytes)) or not isinstance(production_ids, Iterable):
        raise TypeError(f"{what} must be a collection of endpoint id strings")
    folded = set()
    for value in production_ids:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"every id in {what} must be a non-empty string")
        folded.add(_fold(value))
    if not folded:
        raise NotAllowed(
            f"{what} is empty; list every endpoint the bench must never touch under "
            "production_endpoint_ids in private config before running anything"
        )
    return frozenset(folded)


def _short(value: Any) -> str:
    """repr() for error messages, cut short so a hostile value cannot flood a log line. Never
    used for endpoint ids or names (see the module docstring)."""
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _same_label(a: Any, b: Any) -> bool:
    """Arm and model labels compare case-blind: 'E2' and 'e2' must share one budget, because a
    case slip that split them would hand out the arm cap twice."""
    return isinstance(a, str) and isinstance(b, str) and a.strip().casefold() == b.strip().casefold()


# ---------------------------------------------------------------------------------------------
# Atomic, durable JSON files [C1x]


def write_json_atomic(path: PathLike, obj: Any) -> None:
    """Write JSON so that a crash or a power cut leaves either the old file or the new one.

    The state file is the allow-list and the ledger is the memory of the caps; a half written file
    would lose track of a live endpoint or of money already spent. The text is serialised before
    anything touches the disk, written to a temporary file in the same directory (so the rename
    stays on one filesystem), flushed with jsonl.full_fsync (F_FULLFSYNC on macOS: os.fsync alone
    leaves the data in the drive's volatile cache), moved over the target with os.replace, and
    then the directory is flushed the same way so the rename itself survives a power cut [C1x].
    mkstemp creates the file with mode 0600, and the target keeps that mode.

    Every flush is strict: an error propagates rather than claiming durability PROTOCOL.md
    promises. If this raises before the rename, the target is unchanged; if the final directory
    flush raises, the new text is in place but its rename may not be durable, and callers treat
    the write as failed.
    """
    target = Path(path)
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            jsonl.full_fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    _flush_directory(target.parent)


def _flush_directory(directory: Path) -> None:
    """Make the rename in `directory` durable (jsonl.full_fsync on the directory descriptor)."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        jsonl.full_fsync(fd)
    finally:
        os.close(fd)


def _read_json(path: Path) -> Any:
    """Parse strictly: duplicate keys or NaN in a guard file mean it was hand-edited or damaged,
    and a guard must not guess which of two values was meant."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        raise ValueError(f"not valid JSON: {exc}") from None


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def _exact_keys(what: str, value: Any, keys: Iterable[str]) -> dict[str, Any]:
    """A dict with exactly `keys`: an unknown key is a field some other code may trust, a missing
    one a field this code would invent, so both make the file damaged."""
    wanted = set(keys)
    if not isinstance(value, dict) or set(value) != wanted:
        raise ValueError(f"{what} must be exactly {{{', '.join(sorted(wanted))}}}")
    return value


# ---------------------------------------------------------------------------------------------
# Run state: the allow-list (v0.5 schema)


def _check_created_entry(entry: Any) -> None:
    _exact_keys("each created entry", entry, _CREATED_KEYS)
    if not _valid_endpoint_id(entry["endpoint_id"]):
        raise ValueError("a created entry has a malformed endpoint id")
    if not _valid_bench_name(entry["name"]):
        raise ValueError(f"created endpoint names must be bench names starting with {BENCH_PREFIX!r}")
    _number("created_wall", entry["created_wall"], minimum=0.0)


def _check_deleted_entry(entry: Any) -> None:
    _exact_keys("each deleted entry", entry, _DELETED_KEYS)
    if not _valid_endpoint_id(entry["endpoint_id"]):
        raise ValueError("a deleted entry has a malformed endpoint id")
    _number("deleted_wall", entry["deleted_wall"], minimum=0.0)
    if entry["proof"] not in DELETION_PROOFS:
        raise ValueError(f"a deletion's proof must be one of {', '.join(DELETION_PROOFS)}")


def _check_vanished_entry(entry: Any) -> None:
    _exact_keys("each vanished entry", entry, _VANISHED_KEYS)
    if not _valid_endpoint_id(entry["endpoint_id"]):
        raise ValueError("a vanished entry has a malformed endpoint id")
    _number("first_404_wall", entry["first_404_wall"], minimum=0.0)


def _check_delete_sent_entry(entry: Any) -> None:
    _exact_keys("each delete_sent entry", entry, _DELETE_SENT_KEYS)
    if not _valid_endpoint_id(entry["endpoint_id"]):
        raise ValueError("a delete_sent entry has a malformed endpoint id")
    _number("delete_sent t_wall", entry["t_wall"], minimum=0.0)
    status = entry["answered_status"]
    if status is not None and not (_is_int(status) and 100 <= status <= 599):
        raise ValueError("delete_sent answered_status must be null or an HTTP status")


def _check_pending(pending: Any) -> None:
    if pending is None:
        return
    if not isinstance(pending, dict) or set(pending) != _PENDING_KEYS:
        raise ValueError("pending_create must be null or exactly {name, t_wall}")
    if not _valid_bench_name(pending["name"]):
        raise ValueError(f"pending_create.name must be a bench name starting with {BENCH_PREFIX!r}")
    _number("pending_create.t_wall", pending["t_wall"], minimum=0.0)


def _check_unresolved(entry: Any) -> None:
    """[AD113] null, or the create a 201 answered with an object the guard refused to adopt:
    {endpoint_id (the answered id, or null when the answer carried no usable one), name (the
    pending create's name), t_wall (the pending create's t_wall)}."""
    if entry is None:
        return
    _exact_keys("unresolved_create", entry, _UNRESOLVED_KEYS)
    if entry["endpoint_id"] is not None and not _valid_endpoint_id(entry["endpoint_id"]):
        raise ValueError("unresolved_create.endpoint_id must be null or a well-formed endpoint id")
    if not _valid_bench_name(entry["name"]):
        raise ValueError(f"unresolved_create.name must be a bench name starting with {BENCH_PREFIX!r}")
    _number("unresolved_create.t_wall", entry["t_wall"], minimum=0.0)


def _check_status(status: Any) -> None:
    if status not in constants.RUN_STATUSES:
        raise ValueError(f"status must be one of {', '.join(constants.RUN_STATUSES)}, got {_short(status)}")


def _unique_ids(what: str, entries: list[dict[str, Any]]) -> set[str]:
    ids = [entry["endpoint_id"] for entry in entries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"an endpoint is listed twice in {what}")
    return set(ids)


@dataclass
class RunState:
    """One run's state file, data/state/runs/<run_id>.json (ARCHITECTURE.md, "State file (v0.5)").

    It is the run's allow-list: the create in flight (`pending_create`), the endpoints the run
    created, which of them are proven deleted and how (`deleted`), which answered a 404 that no
    DELETE explains (`vanished`, alive until accepted), every DELETE request sent since each id's
    last re-open (`delete_sent`, the deletion proof's precondition [AD45]) and the account identity
    recorded at run start [T4.5]. Two records sit beside it: `unresolved_create`, a create that a
    201 proved but whose object the guard refused, kept for the owner and never touched [AD113],
    and `snapshot_owed`, true while the production-snapshot comparison is still owed because the
    final endpoint list failed [AD114]. Teardown and the leftover check trust nothing else, so it
    is validated on every load and save. Change it through Guard, which saves every change before
    returning.
    """

    run_id: str
    arm: str
    model: str
    account_label: str
    account_identity: str | None = None
    pending_create: dict[str, Any] | None = None
    unresolved_create: dict[str, Any] | None = None
    created: list[dict[str, Any]] = field(default_factory=list)
    deleted: list[dict[str, Any]] = field(default_factory=list)
    vanished: list[dict[str, Any]] = field(default_factory=list)
    delete_sent: list[dict[str, Any]] = field(default_factory=list)
    snapshot_owed: bool = False
    status: str = "planned"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ValueError unless the state matches the documented schema: exact keys in every
        entry, deleted and vanished and delete_sent ids among the created ones, vanished ids
        disjoint from deleted ones."""
        if not _valid_run_id(self.run_id):
            raise ValueError(f"run_id must match {_RUN_ID.pattern}, got {_short(self.run_id)}")
        for name in ("arm", "model", "account_label"):
            _text(name, getattr(self, name))
        if self.account_identity is not None and not _valid_identity(self.account_identity):
            raise ValueError("account_identity must be null or an identity hash")
        _check_status(self.status)
        _check_pending(self.pending_create)
        _check_unresolved(self.unresolved_create)
        if not isinstance(self.snapshot_owed, bool):
            raise ValueError("snapshot_owed must be true or false")
        for name in ("created", "deleted", "vanished", "delete_sent"):
            if not isinstance(getattr(self, name), list):
                raise ValueError(f"{name} must be a list")
        for entry in self.created:
            _check_created_entry(entry)
        for entry in self.deleted:
            _check_deleted_entry(entry)
        for entry in self.vanished:
            _check_vanished_entry(entry)
        for entry in self.delete_sent:
            _check_delete_sent_entry(entry)
        created = _unique_ids("created", self.created)
        deleted = _unique_ids("deleted", self.deleted)
        vanished = _unique_ids("vanished", self.vanished)
        if not deleted <= created:
            raise ValueError("deleted lists an endpoint that is not in created")
        if not vanished <= created:
            raise ValueError("vanished lists an endpoint that is not in created")
        if vanished & deleted:
            raise ValueError("an endpoint cannot be both vanished and deleted")
        if not {entry["endpoint_id"] for entry in self.delete_sent} <= created:
            raise ValueError("delete_sent lists an endpoint that is not in created")

    @classmethod
    def from_dict(cls, data: Any) -> RunState:
        if not isinstance(data, dict):
            raise ValueError("a state file must hold a JSON object")
        data = {**{key: value for key, value in _STATE_KEYS_ADDED.items() if key not in data}, **data}
        missing = [key for key in _STATE_KEYS if key not in data]
        unknown = sorted(set(data) - set(_STATE_KEYS))
        if missing or unknown:
            raise ValueError(f"state keys are wrong: missing {missing}, unknown {unknown}")
        return cls(**{key: data[key] for key in _STATE_KEYS})

    def to_dict(self) -> dict[str, Any]:
        """The state-file object, keys in the documented order (asdict copies, so the caller may
        change the result freely)."""
        return asdict(self)

    @classmethod
    def load(cls, path: PathLike) -> RunState:
        """Read and validate a state file. A missing file raises FileNotFoundError: a run whose
        allow-list is gone cannot be torn down by id, so the caller has to notice."""
        p = Path(path)
        try:
            return cls.from_dict(_read_json(p))
        except ValueError as exc:
            raise ValueError(f"{p}: {exc}") from None

    def save(self, path: PathLike) -> None:
        """Validate, then replace the file atomically and durably (see write_json_atomic)."""
        self.validate()
        write_json_atomic(path, self.to_dict())

    # -- readers (ARCHITECTURE "Data that crosses module boundaries", item 6; teardown_proven
    # [AD100] is the one gates reads for the arm gates) ----------------------------------------

    def created_ids(self) -> set[str]:
        return {entry["endpoint_id"] for entry in self.created}

    def deleted_ids(self) -> set[str]:
        return {entry["endpoint_id"] for entry in self.deleted}

    def vanished_ids(self) -> set[str]:
        return {entry["endpoint_id"] for entry in self.vanished}

    def delete_sent_ids(self) -> set[str]:
        """Ids that were sent a DELETE (answered or not) since their last re-open [AD24, AD45]:
        only for them does a 404 plus a complete list prove deletion; a 404 for any other id
        marks it vanished."""
        return {entry["endpoint_id"] for entry in self.delete_sent}

    def alive_ids(self) -> list[str]:
        """Created and not proven deleted, in creation order: what teardown still has to do.
        Vanished ids are included, because a 404 that no DELETE explains proves nothing."""
        gone = self.deleted_ids()
        return [entry["endpoint_id"] for entry in self.created if entry["endpoint_id"] not in gone]

    def name_of(self, endpoint_id: str) -> str | None:
        for entry in self.created:
            if entry["endpoint_id"] == endpoint_id:
                return entry["name"]
        return None

    def deleted_wall(self, endpoint_id: str) -> float | None:
        for entry in self.deleted:
            if entry["endpoint_id"] == endpoint_id:
                return entry["deleted_wall"]
        return None

    def last_deletion_wall(self) -> float | None:
        """The run's last confirmed deletion, once every endpoint it created is proven deleted
        and no create is pending; else None.

        Bill reads count from here (the 2 h preview, the 24 h settled read), so a run with one
        endpoint still alive (vanished included) or a create that may have happened has no
        deletion time yet: its charges may still be growing."""
        if self.pending_create is not None or not self.created:
            return None
        if self.deleted_ids() != self.created_ids():
            return None
        return max(entry["deleted_wall"] for entry in self.deleted)

    def is_active_by_state(self) -> bool:
        """An endpoint not proven deleted (vanished included) or a pending create: either may
        bill, so the run counts as active until teardown proves otherwise [L1]."""
        return bool(self.alive_ids()) or self.pending_create is not None

    def teardown_proven(self) -> bool:
        """The run's teardown finished as the protocol requires [AD18, AD100]: at least one
        created id, every created id deleted with proof `delete_404_relist`, no vanished id and no
        pending create.

        `gates.arm_gate_problems` opens the arm gates only on an E0 drill whose state passes this.
        An id deleted with proof `vanished_accepted` does not pass: the owner accepted a 404 that
        no DELETE of the run explains, which proves less than a DELETE followed by a 404 and a
        complete re-list. The vanished test stands on its own, so a state whose lists disagree
        (changed in memory without validate) still fails it."""
        if self.pending_create is not None or self.vanished or not self.created:
            return False
        proven = {entry["endpoint_id"] for entry in self.deleted if entry["proof"] == "delete_404_relist"}
        return self.created_ids() <= proven

    # -- low-level writers (Guard checks the deny-list and saves) ----------------------------

    def add_created(self, endpoint_id: str, name: str, created_wall: float) -> None:
        """Record a new endpoint. Low level: Guard.allow checks the pending name, the deny-list and
        the live name first, and saves."""
        entry = {"endpoint_id": endpoint_id, "name": name, "created_wall": created_wall}
        _check_created_entry(entry)
        if endpoint_id in self.created_ids():
            raise ValueError("the endpoint is already recorded in created")
        self.created.append(entry)

    def mark_deleted(self, endpoint_id: str, *, deleted_wall: float, proof: str) -> None:
        """Record a proven deletion, dropping the id from vanished. Idempotent (an id already
        deleted keeps its first record). Low level: Guard.confirm_deleted also checks the
        deny-list, the proof's precondition and the account identity, and saves."""
        if endpoint_id not in self.created_ids():
            raise ValueError(f"the endpoint was not created by run {self.run_id}")
        if endpoint_id in self.deleted_ids():
            return
        entry = {"endpoint_id": endpoint_id, "deleted_wall": deleted_wall, "proof": proof}
        _check_deleted_entry(entry)
        self.vanished = [v for v in self.vanished if v["endpoint_id"] != endpoint_id]
        self.deleted.append(entry)

    def set_status(self, status: str) -> None:
        _check_status(status)
        self.status = status


def _delete_sent_keys(state: RunState) -> dict[tuple[str, float], list[int | None]]:
    """(endpoint id, t_wall) -> the answered statuses of its delete_sent entries, in order."""
    keys: dict[tuple[str, float], list[int | None]] = {}
    for entry in state.delete_sent:
        keys.setdefault((entry["endpoint_id"], entry["t_wall"]), []).append(entry["answered_status"])
    return keys


def _memory_covers_disk(on_disk: RunState, memory: RunState) -> bool:
    """Whether the in-memory state may overwrite the file without losing anything the file holds.

    Every part that decides what may be touched or what is proven must be equal: the pending
    create, created, deleted, vanished and the account identity (status is not part of it).
    delete_sent alone may be ahead in memory, because a failed delete_sent save inside teardown
    keeps its entry in this process [T3]; but every entry on disk must still be in memory, with
    the same answer once the disk has one, so a stale state never erases a DELETE that was sent.
    """
    exact = ("pending_create", "unresolved_create", "created", "deleted", "vanished", "account_identity")
    if on_disk.run_id != memory.run_id or any(getattr(on_disk, n) != getattr(memory, n) for n in exact):
        return False
    mine = _delete_sent_keys(memory)
    for key, answers in _delete_sent_keys(on_disk).items():
        kept = mine.get(key, [])
        if len(kept) < len(answers):
            return False
        if any(disk is not None and disk != kept[i] for i, disk in enumerate(answers)):
            return False
    return True


def state_path(state_dir: PathLike, run_id: str) -> Path:
    """data/state/runs/<run_id>.json, with the run id checked so it cannot leave the directory."""
    if not _valid_run_id(run_id):
        raise ValueError(f"run_id must match {_RUN_ID.pattern}, got {_short(run_id)}")
    return Path(state_dir) / "runs" / f"{run_id}.json"


def ledger_path(state_dir: PathLike) -> Path:
    return Path(state_dir) / "ledger.json"


def load_all_states(state_dir: PathLike) -> list[RunState]:
    """Every state file directly under <state_dir>/runs/ (not runs/closed/), sorted by run id.

    One damaged or misnamed file fails the whole read: the leftover check must not quietly forget
    which endpoints are ours.
    """
    runs_dir = Path(state_dir) / "runs"
    if not runs_dir.is_dir():
        return []
    states = []
    for path in sorted(runs_dir.glob("*.json")):
        state = RunState.load(path)
        if state.run_id != path.stem:
            raise ValueError(f"{path}: holds run {state.run_id}, not {path.stem}")
        states.append(state)
    return states


def known_endpoint_ids(states: Iterable[RunState]) -> set[str]:
    """Every endpoint id any run has recorded, deleted or not (deleted ⊆ created)."""
    ids: set[str] = set()
    for state in states:
        ids |= state.created_ids()
    return ids


# ---------------------------------------------------------------------------------------------
# Ledger: the memory behind the caps, the approvals, the markers, the freeze and the waivers


@dataclass(frozen=True)
class BillAmounts:
    """The amounts of one bill read: sums of gpuAmount, totalAmount, cpuAmount, diskAmount and
    feeAmount over its records [L12]. Kept apart because the floor, the bound check and the hour
    alarm judge GPU time, while caps and commitments use the total."""

    gpu_usd: float
    total_usd: float
    cpu_usd: float
    disk_usd: float
    fee_usd: float

    def __post_init__(self) -> None:
        for name in _BILL_AMOUNTS:
            object.__setattr__(self, name, _number(name, getattr(self, name), minimum=0.0))


def _check_bill(bill: Any) -> None:
    if bill is None:
        return
    _exact_keys("bill", bill, _BILL_KEYS)
    _number("bill.read_wall", bill["read_wall"], minimum=0.0)
    for name in _BILL_AMOUNTS:
        _number(f"bill.{name}", bill[name], minimum=0.0)
    _number("bill.floor_usd", bill["floor_usd"], minimum=0.0)
    _bool_field("bill.settled", bill["settled"])
    if bill["settled"]:
        _number("bill.settled_read_wall", bill["settled_read_wall"], minimum=0.0)
    elif bill["settled_read_wall"] is not None:
        raise ValueError("an unsettled bill has no settled_read_wall")


def _check_owner_note(what: str, note: Any, keys: frozenset[str]) -> None:
    """An ack or a waiver: {t_wall, reason}, the reason non-blank."""
    if note is None:
        return
    _exact_keys(what, note, keys)
    _number(f"{what}.t_wall", note["t_wall"], minimum=0.0)
    if not isinstance(note["reason"], str) or not note["reason"].strip():
        raise ValueError(f"{what}.reason must be non-empty text")


def _check_ledger_run(run: Any) -> None:
    _exact_keys("each ledger run", run, _RUN_KEYS)
    if not _valid_run_id(run["run_id"]):
        raise ValueError(f"invalid run_id in ledger: {_short(run['run_id'])}")
    for key in ("arm", "model", "account_label"):
        _text(key, run[key])
    if not isinstance(run["approval_token"], str) or _TOKEN.fullmatch(run["approval_token"]) is None:
        raise ValueError(f"approval_token must match {_TOKEN.pattern}")
    _number("projected_worst_usd", run["projected_worst_usd"], minimum=0.0)
    _rate("worst_rate_usd_s", run["worst_rate_usd_s"])
    _number("drain_reserve_usd", run["drain_reserve_usd"], minimum=0.0)
    _number("observed_worst_usd", run["observed_worst_usd"], minimum=0.0)
    _number("observed_wall", run["observed_wall"], minimum=0.0)
    _bool_field("observed_final", run["observed_final"])
    _check_bill(run["bill"])
    _check_owner_note("waiver", run["waiver"], _WAIVER_KEYS)
    if run["stop_reason"] is not None and run["stop_reason"] not in STOP_REASONS:
        raise ValueError(f"stop_reason must be null or one of {', '.join(STOP_REASONS)}")
    ids = run["stop_marker_ids"]
    if ids is not None:
        if run["stop_reason"] != "marker":
            raise ValueError("stop_marker_ids are kept only for a run stopped with reason marker")
        _check_marker_id_list(ids)
    _check_status(run["status"])


def _check_marker_id_list(ids: Any) -> None:
    if not isinstance(ids, list) or not ids:
        raise ValueError("stop_marker_ids must be null or a non-empty list of marker ids")
    if not all(isinstance(i, str) and _MARKER_ID.fullmatch(i) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("stop_marker_ids must list distinct marker ids (M<n>)")


def _check_marker(marker: Any, index: int) -> None:
    _exact_keys("each marker", marker, _MARKER_KEYS)
    if marker["id"] != f"M{index + 1}":
        raise ValueError(f"marker {index + 1} must have id M{index + 1}: markers are numbered in order")
    if marker["reason"] not in constants.MARKER_REASONS:
        raise ValueError(f"marker reason must be one of {', '.join(constants.MARKER_REASONS)}")
    _text("marker account_label", marker["account_label"])
    if not _valid_run_id(marker["run_id"]):
        raise ValueError("a marker must name a valid run id")
    _number("marker t_wall", marker["t_wall"], minimum=0.0)
    if not isinstance(marker["detail"], str):
        raise ValueError("marker detail must be text")
    _check_owner_note("marker ack", marker["ack"], _ACK_KEYS)


def _check_freeze_record(freeze: Any) -> None:
    if freeze is None:
        return
    _exact_keys("freeze", freeze, _FREEZE_KEYS)
    _text("freeze tag", freeze["tag"])
    if not isinstance(freeze["tag_commit"], str) or not _HEX40.fullmatch(freeze["tag_commit"]):
        raise ValueError("freeze tag_commit must be 40 lowercase hex")
    if not isinstance(freeze["protocol_sha256"], str) or not _HEX64.fullmatch(freeze["protocol_sha256"]):
        raise ValueError("freeze protocol_sha256 must be 64 lowercase hex")
    if not _valid_run_id(freeze["run_id"]):
        raise ValueError("freeze run_id must be a valid run id")
    _number("freeze t_wall", freeze["t_wall"], minimum=0.0)


def _freeze_fields(freeze: Any) -> tuple[str, str, str]:
    """(tag, tag_commit, protocol_sha256) of an approval document's freeze, validated."""
    if not isinstance(freeze, Mapping):
        raise ValueError("a freeze must be the approval document's freeze object")
    tag, commit, protocol = freeze.get("tag"), freeze.get("tag_commit"), freeze.get("protocol_sha256")
    _text("freeze tag", tag)
    if not isinstance(commit, str) or not _HEX40.fullmatch(commit):
        raise ValueError("freeze tag_commit must be 40 lowercase hex")
    if not isinstance(protocol, str) or not _HEX64.fullmatch(protocol):
        raise ValueError("freeze protocol_sha256 must be 64 lowercase hex")
    return tag, commit, protocol


def _check_transition(old: str, new: str) -> None:
    """Statuses only move forward. A finished run set back to running would count its projection
    again instead of its bill, and a running run set back to planned would stop counting as an
    attempt, so the next approval token would repeat a used one."""
    if old in TERMINAL_STATUSES and new not in TERMINAL_STATUSES:
        raise ValueError(f"a {old} run cannot become {new}")
    if old == "running" and new == "planned":
        raise ValueError("a running run cannot become planned")


def _token_key(token: Any) -> str:
    """Tokens compare stripped and case-blind, so a token typed in another case is still the
    same, already used, token."""
    return token.strip().casefold() if isinstance(token, str) else ""


def _waiver_unreplaced(record: Mapping[str, Any]) -> bool:
    """A waiver is set and no read was recorded after it (bill null, or its read_wall earlier):
    the next counted read replaces a waiver [AD43]."""
    waiver, bill = record["waiver"], record["bill"]
    return waiver is not None and (bill is None or bill["read_wall"] < waiver["t_wall"])


@dataclass
class Ledger:
    """data/state/ledger.json (ARCHITECTURE.md, "Ledger (v0.5)").

    It is the memory behind the arm caps (shared by an arm's model runs), the $30 global cap and
    the single use of approval tokens, and (v0.5) it holds the stop-everything markers [L8], the
    confirmatory freeze record [AD1, AD49] and each run's bill [L12] and waiver [AD43]. A missing
    file is an empty ledger (the first run); a damaged one is an error, never a fresh start,
    because a fresh start would hand out the budgets a second time, forget which tokens were used
    and drop unacknowledged markers. Change it inside transaction().
    """

    runs: list[dict[str, Any]] = field(default_factory=list)
    markers: list[dict[str, Any]] = field(default_factory=list)
    freeze: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ValueError unless every level has exactly the documented keys and the records
        agree with each other: unique run ids and tokens, markers numbered in order, at most one
        bill marker of each reason per run, stop markers that exist."""
        if not isinstance(self.runs, list) or not isinstance(self.markers, list):
            raise ValueError("ledger runs and markers must be lists")
        seen: set[str] = set()
        tokens: set[str] = set()
        for run in self.runs:
            _check_ledger_run(run)
            if run["run_id"] in seen:
                raise ValueError(f"run {run['run_id']} is listed twice in the ledger")
            if _token_key(run["approval_token"]) in tokens:
                raise ValueError("an approval token is listed twice in the ledger")
            seen.add(run["run_id"])
            tokens.add(_token_key(run["approval_token"]))
        bill_markers: set[tuple[str, str]] = set()
        for index, marker in enumerate(self.markers):
            _check_marker(marker, index)
            if marker["reason"] in BILL_MARKER_REASONS:
                key = (marker["reason"], marker["run_id"])
                if key in bill_markers:
                    raise ValueError(f"run {marker['run_id']} has two {marker['reason']} markers")
                bill_markers.add(key)
        marker_ids = {marker["id"] for marker in self.markers}
        for run in self.runs:
            if run["stop_marker_ids"] is not None and not set(run["stop_marker_ids"]) <= marker_ids:
                raise ValueError(f"run {run['run_id']} names a stop marker the ledger does not hold")
        _check_freeze_record(self.freeze)

    def to_dict(self) -> dict[str, Any]:
        return {"runs": copy.deepcopy(self.runs), "markers": copy.deepcopy(self.markers),
                "freeze": copy.deepcopy(self.freeze)}

    @classmethod
    def load(cls, path: PathLike) -> Ledger:
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            data = _read_json(p)
            _exact_keys("a ledger", data, _LEDGER_KEYS)
            return cls(runs=data["runs"], markers=data["markers"], freeze=data["freeze"])
        except ValueError as exc:
            raise ValueError(f"{p}: {exc}") from None

    def save(self, path: PathLike) -> None:
        self.validate()
        write_json_atomic(path, self.to_dict())

    @classmethod
    @contextlib.contextmanager
    def transaction(cls, path: PathLike) -> Iterator[Ledger]:
        """Load, let the caller change it, then save, all under an exclusive lock.

        Several processes (a run and a later `bills`, `ack` or `plan`) may touch the ledger at
        once. Without the lock one could overwrite the other's update, a cap would forget money
        already spent, a marker could be lost, and two processes could both consume one approval
        token. Nothing is saved if the block raises.
        """
        import fcntl  # POSIX only; imported here so the module still imports without it

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p.with_name(p.name + ".lock"), "a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                ledger = cls.load(p)
                yield ledger
                ledger.save(p)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    # -- runs --------------------------------------------------------------------------------

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        for run in self.runs:
            if run["run_id"] == run_id:
                return run
        return None

    def _get(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"run {run_id} is not in the ledger")
        return run

    def add_run(
        self,
        run_id: str,
        arm: str,
        model: str,
        account_label: str,
        approval_token: str,
        projected_worst_usd: float,
        *,
        worst_rate_usd_s: float,
        drain_reserve_usd: float,
        observed_wall: float,
        status: str = "running",
    ) -> dict[str, Any]:
        """Record a run that consumed its approval token (run step 11: status running).

        Raises NotAllowed if the token is already in the ledger: inside transaction() this is the
        check two racing `run` processes cannot both pass. A run id is never reused (ValueError).
        worst_rate_usd_s, drain_reserve_usd and observed_wall feed the worst-case commitment of a
        run its own process cannot finalise (L2): observed + rate x (T - observed_wall) + reserve.
        """
        if self.get_run(run_id) is not None:
            raise ValueError(f"run {run_id} is already in the ledger")
        if self.token_used(approval_token):
            raise NotAllowed("the approval token was already used by another run; run `plan` for the next attempt")
        run = {
            "run_id": run_id,
            "arm": arm,
            "model": model,
            "account_label": account_label,
            "approval_token": approval_token,
            "projected_worst_usd": projected_worst_usd,
            "worst_rate_usd_s": worst_rate_usd_s,
            "drain_reserve_usd": drain_reserve_usd,
            "observed_worst_usd": 0.0,
            "observed_wall": observed_wall,
            "observed_final": False,
            "bill": None,
            "waiver": None,
            "stop_reason": None,
            "stop_marker_ids": None,
            "status": status,
        }
        _check_ledger_run(run)
        for key in ("projected_worst_usd", "worst_rate_usd_s", "drain_reserve_usd", "observed_wall"):
            run[key] = float(run[key])
        self.runs.append(run)
        return run

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        observed_worst_usd: float | None = None,
        observed_wall: float | None = None,
        observed_final: bool | None = None,
        stop_reason: str | None = None,
        stop_marker_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Update one run; nothing changes if any argument is refused.

        observed_worst_usd never decreases: a restarted process starts its SpendGuard at zero, and
        the bound itself can dip when a credit interval is confirmed, so the ledger keeps the most
        that may have been spent. observed_wall is set to the value passed with the latest
        observed update (only the run's own process passes it): it is t_F of the worst-case
        commitment. Statuses only move forward (see _check_transition). stop_reason is set once
        (the same value again is a no-op, another value is refused); stop_marker_ids likewise, and
        only for a run whose stop reason is `marker` [AD44].
        """
        run = self._get(run_id)
        updated = dict(run)
        if observed_worst_usd is not None:
            observed = _number("observed_worst_usd", observed_worst_usd, minimum=0.0)
            updated["observed_worst_usd"] = max(run["observed_worst_usd"], observed)
        if observed_wall is not None:
            updated["observed_wall"] = _number("observed_wall", observed_wall, minimum=0.0)
        if observed_final is not None:
            updated["observed_final"] = _flag("observed_final", observed_final)
        if status is not None:
            _check_status(status)
            _check_transition(run["status"], status)
            updated["status"] = status
        if stop_reason is not None:
            if stop_reason not in STOP_REASONS:
                raise ValueError(f"stop_reason must be one of {', '.join(STOP_REASONS)}")
            if run["stop_reason"] is not None and run["stop_reason"] != stop_reason:
                raise ValueError(f"run {run_id} already has stop reason {run['stop_reason']}; it is set once")
            updated["stop_reason"] = stop_reason
        if stop_marker_ids is not None:
            if isinstance(stop_marker_ids, (str, bytes)):
                raise ValueError("stop_marker_ids must be a list of marker ids")
            ids = list(stop_marker_ids)
            _check_marker_id_list(ids)
            if updated["stop_reason"] != "marker":
                raise ValueError("stop_marker_ids are set only together with stop reason marker")
            if run["stop_marker_ids"] is not None and run["stop_marker_ids"] != ids:
                raise ValueError(f"run {run_id} already has its stop markers; they are set once")
            known = {marker["id"] for marker in self.markers}
            if not set(ids) <= known:
                raise ValueError("stop_marker_ids name a marker the ledger does not hold")
            updated["stop_marker_ids"] = ids
        _check_ledger_run(updated)
        run.update(updated)
        return run

    def record_bill(
        self, run_id: str, *, read_wall: float, amounts: BillAmounts, floor_usd: float, settled: bool
    ) -> dict[str, Any]:
        """Record one counted bill read [L6, L12]; returns the run's bill.

        Each stored amount becomes max(stored, read), because a later read never lowers billed: a
        partial read must not release a commitment. read_wall becomes the latest read, floor_usd
        the latest evaluation, and settled turns true (with settled_read_wall) the first time a
        settled read arrives and stays true. A recorded read made after a waiver replaces that
        waiver (waiver_stands), so the caller records only counted reads.
        """
        run = self._get(run_id)
        if not isinstance(amounts, BillAmounts):
            raise TypeError("amounts must be a BillAmounts")
        wall = _number("read_wall", read_wall, minimum=0.0)
        floor = _number("floor_usd", floor_usd, minimum=0.0)
        is_settled = _flag("settled", settled)
        old = run["bill"]
        if old is None:
            bill = {"read_wall": wall, **{name: getattr(amounts, name) for name in _BILL_AMOUNTS},
                    "floor_usd": floor, "settled": is_settled, "settled_read_wall": wall if is_settled else None}
        else:
            bill = {"read_wall": max(old["read_wall"], wall),
                    **{name: max(old[name], getattr(amounts, name)) for name in _BILL_AMOUNTS},
                    "floor_usd": floor, "settled": old["settled"] or is_settled,
                    "settled_read_wall": old["settled_read_wall"] if old["settled"] else (wall if is_settled else None)}
        bill = {key: bill[key] for key in _BILL_KEYS}
        _check_bill(bill)
        run["bill"] = bill
        return bill

    def bound_check_ok(self, run: Mapping[str, Any] | str) -> bool:
        """True unless the run has a bill and its GPU USD exceeds the observed bound by more than
        max(BOUND_CHECK_MIN_USD, BOUND_CHECK_FRACTION x observed) [L7, AD17].

        Any stored read counts, the preview included: bills never decrease, so a failing preview
        is already final. A failure refuses nothing here; it sets the run's bound_check_failed
        marker (bill_marker), which refuses until acknowledged.
        """
        record = self._record(run)
        bill = record["bill"]
        if bill is None:
            return True
        observed = record["observed_worst_usd"]
        tolerance = max(constants.BOUND_CHECK_MIN_USD, constants.BOUND_CHECK_FRACTION * observed)
        return not bill["gpu_usd"] > observed + tolerance

    def bound_check_failures(self) -> list[str]:
        """The run ids whose stored bill fails bound_check_ok, in ledger order."""
        return [run["run_id"] for run in self.runs if not self.bound_check_ok(run)]

    def committed_usd(self, run: Mapping[str, Any] | str, now: float, *, last_deletion_wall: float | None) -> float:
        """What one run counts against the caps at time `now` [L2, L11, AD42, AD43, AD57].

        With billed = bill.total_usd (0 without a bill), the first branch that applies:
        1. settled: max(billed + max(RELEASE_MIN_USD, RELEASE_FRACTION x billed), the floor), and
           never less than observed when the bound check fails, whoever finalised the run [AD42];
        2. finalised by its own wrap-up (observed_final) with a waiver that no recorded read has
           replaced: max(projected, observed, billed). A later re-open or deletion does not end
           this branch (waiver_stands' deletion clause is for the preview gate only), and a waived
           run that its own wrap-up did not finalise takes branch 4, so a waiver never lowers a
           commitment [AD43, AD57];
        3. terminal and finalised: max(observed, billed);
        4. every other record, live runs included: max(projected, observed, billed, observed +
           worst_rate x max(0, T - observed_wall) + drain_reserve), with T = last_deletion_wall
           when given, else now: a crashed run may have billed at the worst rate from its last
           recorded bound until its endpoint was proven gone (workers_max is 1 here).
        """
        record = self._record(run)
        t_now = _number("now", now)
        deletion = _optional_number("last_deletion_wall", last_deletion_wall)
        observed = record["observed_worst_usd"]
        projected = record["projected_worst_usd"]
        bill = record["bill"]
        billed = bill["total_usd"] if bill is not None else 0.0
        if bill is not None and bill["settled"]:
            committed = max(billed + max(constants.RELEASE_MIN_USD, constants.RELEASE_FRACTION * billed),
                            bill["floor_usd"])
            return committed if self.bound_check_ok(record) else max(committed, observed)
        if record["observed_final"] and _waiver_unreplaced(record):
            return max(projected, observed, billed)
        if record["status"] in TERMINAL_STATUSES and record["observed_final"]:
            return max(observed, billed)
        end = t_now if deletion is None else deletion
        live = observed + record["worst_rate_usd_s"] * max(0.0, end - record["observed_wall"]) + record["drain_reserve_usd"]
        return max(projected, observed, billed, live)

    def global_committed_usd(
        self, now: float, deletions: Mapping[str, float | None], exclude_run_id: str | None = None
    ) -> float:
        """committed_usd summed over every run. deletions maps run id -> RunState.last_deletion_wall()
        (a missing run counts as None, so its worst-case term runs to now). exclude_run_id lets a
        run compute what the others have committed without counting itself twice."""
        return math.fsum(
            self.committed_usd(run, now, last_deletion_wall=deletions.get(run["run_id"]))
            for run in self.runs
            if run["run_id"] != exclude_run_id
        )

    def arm_committed_usd(
        self, arm: str, now: float, deletions: Mapping[str, float | None], exclude_run_id: str | None = None
    ) -> float:
        """committed_usd summed over one arm's runs, every model included: an arm's cap is shared
        by its model runs (PROTOCOL section 4). The same per-run figure as globally: no commitment
        is released at arm level only [AD60]."""
        return math.fsum(
            self.committed_usd(run, now, last_deletion_wall=deletions.get(run["run_id"]))
            for run in self.runs
            if _same_label(run["arm"], arm) and run["run_id"] != exclude_run_id
        )

    def token_used(self, token: str) -> bool:
        """True if any run in the ledger carries this approval token, whatever its status."""
        key = _token_key(token)
        return bool(key) and any(_token_key(run["approval_token"]) == key for run in self.runs)

    def _consumed(self, arm: str, model: str) -> list[dict[str, Any]]:
        return [
            run for run in self.runs
            if _same_label(run["arm"], arm) and _same_label(run["model"], model) and run["status"] in CONSUMED_STATUSES
        ]

    def attempts(self, arm: str, model: str) -> int:
        """Runs of (arm, model) that consumed a token: running, completed, stopped or error."""
        return len(self._consumed(arm, model))

    def _stopped_by_other_runs(self, run: Mapping[str, Any]) -> bool:
        """A `marker` stop whose stop markers all name other runs: not the attempt's fault [AD44].
        A marker stop without recorded marker ids cannot be shown to be one, so it counts."""
        ids = run["stop_marker_ids"]
        if run["stop_reason"] != "marker" or not ids:
            return False
        by_id = {marker["id"]: marker for marker in self.markers}
        return all(i in by_id and by_id[i]["run_id"] != run["run_id"] for i in ids)

    def counted_attempts(self, arm: str, model: str) -> int:
        """attempts(arm, model), less each run stopped with reason `marker` whose stop markers all
        name markers of other runs [AD44]."""
        return sum(1 for run in self._consumed(arm, model) if not self._stopped_by_other_runs(run))

    def next_attempt(self, arm: str, model: str) -> int:
        """attempts + 1: attempt numbers keep rising, so a token is never planned twice [L5].

        Raises NotAllowed for an arm in CONFIRMATORY_ARMS once counted_attempts reaches
        MAX_ATTEMPTS [ST5, AD18, AD44]; E0 and E1 runs are limited by their caps only.
        """
        if isinstance(arm, str) and arm.strip().upper() in constants.CONFIRMATORY_ARMS:
            counted = self.counted_attempts(arm, model)
            if counted >= constants.MAX_ATTEMPTS:
                raise NotAllowed(
                    f"{arm} {model} already has {counted} counted attempt(s), the limit of "
                    f"{constants.MAX_ATTEMPTS} (PROTOCOL 5.9); no further attempt may be planned"
                )
        return self.attempts(arm, model) + 1

    def _record(self, run: Mapping[str, Any] | str) -> Mapping[str, Any]:
        if isinstance(run, str):
            return self._get(run)
        _check_ledger_run(dict(run))
        return run

    # -- stop-everything markers [L8, AD17] ----------------------------------------------------

    def add_marker(
        self, reason: str, *, account_label: str, run_id: str, t_wall: float, detail: str = ""
    ) -> dict[str, Any]:
        """Add a stop-everything marker and return a copy of it; ids are M1, M2, ... in order.

        A marker refuses plan, preflight and run on every account until acknowledged, and stops a
        running run at its next marker check [AD13]. A second bill marker of one reason for one
        run is refused: bill_marker is the way to set those [AD17].
        """
        if reason not in constants.MARKER_REASONS:
            raise ValueError(f"marker reason must be one of {', '.join(constants.MARKER_REASONS)}")
        if reason in BILL_MARKER_REASONS and self.has_marker(reason, run_id):
            raise NotAllowed(f"run {run_id} already has a {reason} marker; there is one per run")
        marker = {
            "id": f"M{len(self.markers) + 1}",
            "reason": reason,
            "account_label": account_label,
            "run_id": run_id,
            "t_wall": t_wall,
            "detail": detail,
            "ack": None,
        }
        _check_marker(marker, len(self.markers))
        marker["t_wall"] = float(t_wall)
        self.markers.append(marker)
        return dict(marker)

    def unacked_markers(self) -> list[dict[str, Any]]:
        """Copies of the markers not yet acknowledged, in order."""
        return [dict(marker) for marker in self.markers if marker["ack"] is None]

    def ack_marker(self, marker_id: str, *, reason: str, t_wall: float) -> dict[str, Any]:
        """Acknowledge one marker; returns a copy. Refuses (NotAllowed) an unknown id, an id
        already acknowledged and an empty reason, before anything changes: the reason is the
        record of why the owner judged it safe to go on."""
        _reason_text("ack", reason)
        wall = _number("t_wall", t_wall, minimum=0.0)
        for marker in self.markers:
            if marker["id"] == marker_id:
                if marker["ack"] is not None:
                    raise NotAllowed(f"refused ack: marker {marker_id} is already acknowledged")
                marker["ack"] = {"t_wall": wall, "reason": reason}
                return dict(marker)
        raise NotAllowed(f"refused ack: the ledger has no marker {_short(marker_id)}")

    def has_marker(self, reason: str, run_id: str) -> bool:
        """A marker of this reason exists for the run, acknowledged or not."""
        return any(marker["reason"] == reason and marker["run_id"] == run_id for marker in self.markers)

    def bill_marker(
        self, reason: str, *, account_label: str, run_id: str, t_wall: float, detail: str = ""
    ) -> dict[str, Any] | None:
        """Set a bound_check_failed or bill_below_floor marker unless the run already has one of
        that reason (then None) [AD17]. Called inside Ledger.transaction, so two readers of one
        bill cannot both add it."""
        if reason not in BILL_MARKER_REASONS:
            raise ValueError(f"bill markers are {', '.join(BILL_MARKER_REASONS)}, not {_short(reason)}")
        if self.has_marker(reason, run_id):
            return None
        return self.add_marker(reason, account_label=account_label, run_id=run_id, t_wall=t_wall, detail=detail)

    # -- the confirmatory freeze record [AD1, AD49] -------------------------------------------

    def freeze_record(self) -> dict[str, Any] | None:
        """The freeze recorded at the first E2-E4 run start (a copy), or None."""
        return None if self.freeze is None else dict(self.freeze)

    def freeze_problem(self, freeze: Mapping[str, Any] | None) -> str | None:
        """Why an approval document's freeze may not run under the recorded one, or None.

        Only the tag and the PROTOCOL.md hash must agree: a re-pointed tag over the same file (a
        rewritten history) is accepted and logged as freeze_moved [AD49]. The message names the
        recorded tag commit, so a tag that was merely moved can be moved back.
        """
        record = self.freeze
        if record is None:
            return None
        recorded = f"the ledger's freeze record (tag {record['tag']}, tag commit {record['tag_commit']}, " \
                   f"PROTOCOL.md sha256 {record['protocol_sha256'][:12]}...)"
        if freeze is None:
            return f"the approval document has no freeze, but E2-E4 runs follow {recorded}"
        tag, _commit, protocol = _freeze_fields(freeze)
        differs = []
        if tag != record["tag"]:
            differs.append(f"tag {tag}")
        if protocol != record["protocol_sha256"]:
            differs.append(f"PROTOCOL.md sha256 {protocol[:12]}...")
        if not differs:
            return None
        return (f"the approval document's freeze ({', '.join(differs)}) differs from {recorded}; "
                f"the confirmatory freeze is the tag at commit {record['tag_commit']}")

    def freeze_moved(self, freeze: Mapping[str, Any] | None) -> bool:
        """A record exists with the same tag and PROTOCOL.md hash and another tag commit [AD49]."""
        record = self.freeze
        if record is None or freeze is None:
            return False
        tag, commit, protocol = _freeze_fields(freeze)
        return tag == record["tag"] and protocol == record["protocol_sha256"] and commit != record["tag_commit"]

    def record_freeze(self, freeze: Mapping[str, Any], *, run_id: str, t_wall: float) -> None:
        """At an E2-E4 run start, inside _start's transaction: store {tag, tag_commit,
        protocol_sha256, run_id, t_wall} when no record exists; refuse (NotAllowed) a freeze with
        another tag or PROTOCOL.md hash; otherwise do nothing (the record keeps its first commit)."""
        if freeze is None:
            raise ValueError("record_freeze needs the approval document's freeze")
        tag, commit, protocol = _freeze_fields(freeze)
        if self.freeze is None:
            record = {"tag": tag, "tag_commit": commit, "protocol_sha256": protocol, "run_id": run_id,
                      "t_wall": t_wall}
            _check_freeze_record(record)
            record["t_wall"] = float(t_wall)
            self.freeze = record
            return
        problem = self.freeze_problem(freeze)
        if problem is not None:
            raise NotAllowed(problem)

    # -- bill waivers [AD43, AD57, AD58, AD66] -------------------------------------------------

    def record_waiver(self, run_id: str, *, t_wall: float, reason: str, last_deletion_wall: float | None) -> None:
        """Set the run's waiver to {t_wall, reason} (`bills --waive`, collect_bills step 7).

        Refuses (NotAllowed) an empty reason and a run whose waiver still stands [AD66]: a second
        waiver would only hide that the first was never replaced by a read. A waiver that no
        longer stands (a read replaced it, or a later deletion needs its own) is replaced; the
        earlier one stays in its bill_waived deviation.
        """
        run = self._get(run_id)
        wall = _number("t_wall", t_wall, minimum=0.0)
        _reason_text("record_waiver", reason)
        deletion = _optional_number("last_deletion_wall", last_deletion_wall)
        if self.waiver_stands(run, last_deletion_wall=deletion):
            raise NotAllowed(f"refused record_waiver: run {run_id} already has a waiver that stands")
        run["waiver"] = {"t_wall": wall, "reason": reason}

    def waiver_stands(self, run: Mapping[str, Any] | str, *, last_deletion_wall: float | None) -> bool:
        """Whether the run's waiver opens the preview gate [AD43, AD58]: a waiver is set, no read
        was recorded after it, and it was made at least BILL_SETTLE_S after the run's last
        confirmed deletion. A waiver covers only the deletion it was made after: an endpoint
        re-opened and deleted again needs a new read or waiver. (For commitments a waiver counts
        until a recorded read replaces it, whatever deletions follow: committed_usd.)"""
        record = self._record(run)
        deletion = _optional_number("last_deletion_wall", last_deletion_wall)
        if not _waiver_unreplaced(record) or deletion is None:
            return False
        return record["waiver"]["t_wall"] >= deletion + constants.BILL_SETTLE_S


# ---------------------------------------------------------------------------------------------
# Bills: floor, settlement, the below-floor test [L6, AD17]


@dataclass(frozen=True)
class BillFloor:
    """What a settled bill must at least cover: exec_s (COMPLETED execution time), running_s
    (poll-proven RUNNING time) and floor_usd = lowest rate x max(exec_s, running_s)."""

    exec_s: float
    running_s: float
    floor_usd: float


def _event_number(value: Any) -> float | None:
    return float(value) if _is_number(value) else None


def _events_workers_max(events: Sequence[Mapping[str, Any]]) -> int:
    """run_start.workers_max, else endpoint_verified.workers.max, else 1 (the labeller's rule)."""
    for event in events:
        if event.get("type") == "run_start" and _is_int(event.get("workers_max")) and event["workers_max"] >= 1:
            return event["workers_max"]
    for event in events:
        workers = event.get("workers") if event.get("type") == "endpoint_verified" else None
        value = workers.get("max") if isinstance(workers, Mapping) else None
        if _is_int(value) and value >= 1:
            return value
    return 1


def _usable_running_rows(event: Mapping[str, Any], workers_max: int) -> dict[str, Mapping[str, Any]] | None:
    """The rows a usable `workers` event lists RUNNING, by worker id; None for a failed or
    status-unreliable poll."""
    rows = event.get("workers")
    if event.get("http_status") != 200 or not isinstance(rows, list):
        return None
    if event.get("status_unreliable") is True or workerstate.status_unreliable(rows, workers_max):
        return None
    return {
        row["id"]: row for row in rows
        if isinstance(row, Mapping) and isinstance(row.get("id"), str) and workerstate.status_of(row) == "RUNNING"
    }


def _container_clock(row: Mapping[str, Any]) -> tuple[float, float] | None:
    """(container start, container time) of a row with a container clock [S1], else None."""
    started = workerstate.parse_started_at(row.get("startedAt"))
    current = workerstate.container_time(row)
    if started is None or current is None:
        return None
    return started, current


def bill_floor(events: Iterable[Any], *, lowest_rate_usd_s: float) -> BillFloor:
    """The floor a settled bill must meet, from all of a run's events [L6].

    Read the whole events file, `recovery_start` or not: observations can only raise the floor.
    exec_s = sum of exec_ms / 1000 over job_done events with status COMPLETED (a missing or
    malformed value counts 0). running_s is the proven-RUNNING time [AD124]: an interval between
    consecutive `workers` events (all phases, in t_recv order, failed polls included in the
    sequence) counts only when both are usable polls at most MAX_POLL_GAP_S apart that list the
    same worker id RUNNING with a container clock of the same container start (startedAt), its
    container time not going back. Such intervals in a row form a stretch, and a stretch counts
    at most what that container clock advanced across it (its last container time minus its
    first): a container whose clock advanced ran, and was billed, that long. A row listed RUNNING
    without a clock (a parked row, a crash loop's backoff, a pod-lifecycle fallback) and a
    crash-looping row whose clock resets with every restart prove nothing, because RunPod may not
    bill them. Stretches of different worker ids add up. lowest_rate_usd_s is the lowest of
    run_start.rates over the allowed types, so the floor never exceeds a true bill.
    """
    rate = _rate("lowest_rate_usd_s", lowest_rate_usd_s)
    items = [event for event in events if isinstance(event, Mapping)]
    exec_s = math.fsum(
        max(0.0, _event_number(e.get("exec_ms")) or 0.0) / 1000.0
        for e in items if e.get("type") == "job_done" and e.get("status") == "COMPLETED"
    )
    workers_max = _events_workers_max(items)
    polls = []
    for index, event in enumerate(items):
        if event.get("type") != "workers":
            continue
        t = _event_number(event.get("t_recv"))
        t = _event_number(event.get("t_wall")) if t is None else t
        if t is not None:
            polls.append((t, index, event))
    polls.sort(key=lambda item: (item[0], item[1]))
    running_s = 0.0
    previous: tuple[float, dict[str, Mapping[str, Any]] | None] | None = None
    stretches: dict[str, list[float]] = {}  # worker id -> [span_s, first container time, last container time]

    def settle(worker_id: str) -> float:
        span, first, last = stretches.pop(worker_id)
        return min(span, max(0.0, last - first))

    for t, _, event in polls:
        rows = _usable_running_rows(event, workers_max)
        kept: set[str] = set()
        if previous is not None and previous[1] and rows and t - previous[0] <= constants.MAX_POLL_GAP_S:
            for worker_id, row in rows.items():
                before = previous[1].get(worker_id)
                now_clock = _container_clock(row)
                then_clock = None if before is None else _container_clock(before)
                if now_clock is None or then_clock is None:
                    continue
                if now_clock[0] != then_clock[0] or now_clock[1] < then_clock[1]:
                    continue  # a restart (new container start) or a clock that went back
                stretch = stretches.setdefault(worker_id, [0.0, then_clock[1], then_clock[1]])
                stretch[0] += t - previous[0]
                stretch[2] = now_clock[1]
                kept.add(worker_id)
        for worker_id in [w for w in stretches if w not in kept]:
            running_s += settle(worker_id)
        previous = (t, rows)
    for worker_id in list(stretches):
        running_s += settle(worker_id)
    return BillFloor(exec_s=exec_s, running_s=running_s, floor_usd=rate * max(exec_s, running_s))


def bill_below_floor(gpu_usd: float, floor_usd: float, *, any_completed: bool) -> bool:
    """The floor conditions of bill_settled, inverted [L6, AD17]: billed GPU below the floor by
    more than BILL_FLOOR_SLACK_USD, or nothing billed although a job completed. A read made at
    least BILL_SETTLED_S after the run's last confirmed deletion for which this holds sets the
    run's bill_below_floor marker: something billed less than the work the run provably did."""
    gpu = _number("gpu_usd", gpu_usd)
    floor = _number("floor_usd", floor_usd, minimum=0.0)
    return gpu < floor - constants.BILL_FLOOR_SLACK_USD or (_flag("any_completed", any_completed) and gpu <= 0)


def bill_settled(state: RunState, *, gpu_usd: float, read_wall: float, floor_usd: float,
                 any_completed: bool) -> tuple[bool, str]:
    """Whether one bill read settles the run's bill [L6], and if not, why ("" when settled).

    Settled needs every endpoint proven deleted (no vanished id, no pending create), a read made
    at least BILL_SETTLED_S after the run's last confirmed deletion (charges post late, and the
    2 h preview settles nothing), and a bill that meets the floor (bill_below_floor false). Only a
    settled bill releases a commitment and opens the arm gates.
    """
    if not isinstance(state, RunState):
        raise TypeError("state must be a RunState")
    wall = _number("read_wall", read_wall, minimum=0.0)
    below = bill_below_floor(gpu_usd, floor_usd, any_completed=any_completed)
    deletion = state.last_deletion_wall()
    if deletion is None:
        return False, "not every endpoint of the run is proven deleted (or a create is pending)"
    if state.vanished:
        return False, "the run has a vanished endpoint"
    if wall < deletion + constants.BILL_SETTLED_S:
        return False, f"the read came {wall - deletion:.0f} s after the last confirmed deletion, " \
                      f"less than {constants.BILL_SETTLED_S:.0f} s"
    if below:
        return False, "the billed GPU USD is below the floor: check the bill by hand"
    return True, ""


# ---------------------------------------------------------------------------------------------
# Guard: deny-list first, then the run's allow-list


Validator = Callable[[Any], Any]


class Guard:
    """Checks every API request against the deny-list and this run's state file.

    api.RunPodClient calls check(op, endpoint_id) before anything is built or sent,
    check_body(op, body) before a create or PATCH, and verify_live(endpoint_id, obj) on a fresh
    GET before a PATCH or DELETE. The state is read live, so a change made by one method takes
    effect on the very next request. Every change is saved atomically and durably before the
    method returns, and a failed save changes nothing, so the state the guard enforces always
    equals the file a later `teardown --run` reads. The one exception is delete_sent (T3): a
    DELETE about to be sent is remembered in this process even when its entry cannot be saved.
    """

    def __init__(
        self,
        production_ids: Iterable[str],
        state: RunState,
        state_path: PathLike,
        *,
        create_validator: Validator,
        patch_validator: Validator,
    ) -> None:
        """production_ids: the merged deny-list of every account (config.Private.production_ids).
        state_path: the run's state file, named <run_id>.json; if it exists it must hold exactly
        this state's allow-list, so a stale in-memory state cannot overwrite a newer file.
        create_validator / patch_validator: called with each create / PATCH body; they raise to
        refuse (bodies.validate_body and bodies.validate_patch_body, wrapped with their config).
        """
        if not isinstance(state, RunState):
            raise TypeError("state must be a RunState")
        if not isinstance(state_path, (str, os.PathLike)):
            raise TypeError("state_path is required: every change to the state is saved there at once")
        for name, validator in (("create_validator", create_validator), ("patch_validator", patch_validator)):
            if not callable(validator):
                raise TypeError(f"{name} must be callable")
        self._production = _production_set(production_ids)
        state.validate()
        path = Path(state_path)
        if path.name != f"{state.run_id}.json":
            raise ValueError(f"the state file of run {state.run_id} must be named {state.run_id}.json")
        if any(self.is_production(endpoint_id) for endpoint_id in state.created_ids()):
            raise ProductionTouch(
                "the run's state records an endpoint on the production deny-list; fix the state file "
                "or the deny-list before running anything"
            )
        self.state = state
        self.state_path = path
        self._create_validator = create_validator
        self._patch_validator = patch_validator
        # The account identity read in this process [T4.5]; until it is told, nothing recorded
        # with an identity can be confirmed deleted.
        self._identity_told = False
        self._identity_now: str | None = None
        self._refuse_if_file_differs()

    def is_production(self, endpoint_id: Any) -> bool:
        return isinstance(endpoint_id, str) and _fold(endpoint_id) in self._production

    # -- request checks --------------------------------------------------------------------

    def check(self, op: str, endpoint_id: str | None = None) -> None:
        """Raise unless `op` on `endpoint_id` is allowed.

        - A deny-listed id raises ProductionTouch for every op, reads included, before any other
          rule (the message never repeats the id).
        - `create` names no id and needs a recorded pending create (record_pending_create comes
          before the POST, so a lost answer can be resolved by name).
        - `account_read` needs no id; a well-formed id that is not deny-listed is allowed too.
        - `endpoint_read` needs an id this run created; ids it already deleted stay readable, so
          bills can be read and the 404 proven.
        - `endpoint_write` and `job` need an id this run created and has not confirmed deleted. A
          vanished id is not deleted, so it stays writable; reopen_deleted makes a deleted id
          writable again.
        Everything else raises NotAllowed.
        """
        if endpoint_id is not None and self.is_production(endpoint_id):
            raise ProductionTouch(f"refused {_short(op)}: the endpoint id is on the production deny-list")
        if not isinstance(op, str) or op not in OPS:
            raise NotAllowed(f"refused unknown guard operation {_short(op)}; expected one of {sorted(OPS)}")
        if op == "create":
            if endpoint_id is not None:
                raise NotAllowed("refused create: a create names no endpoint id")
            self._require_pending("create")
            return
        if endpoint_id is None:
            if op == "account_read":
                return
            raise NotAllowed(f"refused {op}: an endpoint id is required")
        if not _valid_endpoint_id(endpoint_id):
            raise NotAllowed(f"refused {op}: the endpoint id is malformed")
        if op == "account_read":
            return
        if endpoint_id not in self.state.created_ids():
            raise NotAllowed(f"refused {op}: the endpoint was not created by run {self.state.run_id}")
        if op != "endpoint_read" and endpoint_id in self.state.deleted_ids():
            raise NotAllowed(f"refused {op}: the endpoint is confirmed deleted; only reads are allowed")

    def check_body(self, op: str, body: Any) -> None:
        """Raise unless a request body may be sent.

        `create`: the body's name must be the recorded pending name (so the state file names what
        is sent), then create_validator(body). `endpoint_write`: patch_validator(body). Any other
        op sends no body and is refused. A validator raises to refuse, and its own exception (for
        example bodies.BodyError with its problem list) propagates; one that returns anything but
        None is refused too, because a validator reporting problems by return value would
        otherwise pass every body.
        """
        if op == "create":
            pending = self._require_pending("create")
            if not isinstance(body, Mapping) or body.get("name") != pending["name"]:
                raise NotAllowed("refused create: the body's name is not the recorded pending create's name")
            validator = self._create_validator
        elif op == "endpoint_write":
            validator = self._patch_validator
        else:
            raise NotAllowed(f"refused a request body for {_short(op)}: only create and endpoint_write send bodies")
        outcome = validator(body)
        if outcome is not None:
            raise NotAllowed(
                f"refused the {op} body: its validator returned {type(outcome).__name__} instead of raising or None"
            )

    def verify_live(self, endpoint_id: str, obj: Any) -> None:
        """Raise unless a fresh GET of the endpoint still shows this run's endpoint.

        Called on the GET that precedes every PATCH and DELETE: the live id must equal the
        requested one and the live name must match the state file (exact, or plus " -fb"). A
        production endpoint that somehow entered the state file would fail here before anything
        is changed. The live name is never repeated in the message.
        """
        live_id = obj.get("id") if isinstance(obj, Mapping) else None
        if self.is_production(endpoint_id) or self.is_production(live_id):
            raise ProductionTouch("refused: the live endpoint is on the production deny-list")
        recorded = self.state.name_of(endpoint_id) if isinstance(endpoint_id, str) else None
        if recorded is None:
            raise NotAllowed(f"refused: the endpoint was not created by run {self.state.run_id}")
        if endpoint_id in self.state.deleted_ids():
            raise NotAllowed("refused: the endpoint is already confirmed deleted")
        if not isinstance(obj, Mapping):
            raise NotAllowed("refused: the live read is not an endpoint object")
        if live_id != endpoint_id:
            raise NotAllowed("refused: the live endpoint's id is not the requested id")
        if not live_name_matches(obj.get("name"), recorded):
            raise NotAllowed("refused: the live endpoint's name does not match the run's state file")

    # -- state changes ---------------------------------------------------------------------

    def save_planned(self) -> None:
        """Write the planned state before the ledger records the run [T6]; NotAllowed when a state
        file already exists.

        The planned state exists before add_run, so a run whose process dies between the two is
        still found and closed by `teardown --run`. An existing file may hold a live endpoint of
        another process, so it is never overwritten here. The run lock serialises the processes of
        one run, so the check and the write cannot race.
        """
        if self.state.status != "planned":
            raise NotAllowed(f"refused save_planned: the state's status is {self.state.status}, not planned")
        if self.state_path.exists():
            raise NotAllowed(f"refused save_planned: a state file for run {self.state.run_id} already exists")
        self._save_change(lambda draft: None)

    def record_pending_create(self, name: str, t_wall: float) -> None:
        """Save {name, t_wall} as pending_create just before the create POST (strict: a failed save
        propagates, and then nothing may be sent) [T3].

        If the answer is lost, the state file still names the endpoint that may now exist, so a
        later re-list or `teardown --run` can find it by exact name. Refused unless the name is a
        bench name, no other create is pending, no endpoint of this run is still alive (one live
        endpoint per run; the account's worker quota rarely has room for two) and the run has not
        finished.
        """
        if not _valid_bench_name(name):
            raise NotAllowed(
                f"refused record_pending_create: bench endpoint names start with {BENCH_PREFIX!r} and use "
                "letters, digits, '.', '_' and '-'"
            )
        wall = _number("t_wall", t_wall, minimum=0.0)
        if self.state.pending_create is not None:
            raise NotAllowed("refused record_pending_create: a create is already pending; resolve it first")
        if self.state.status in TERMINAL_STATUSES:
            raise NotAllowed(f"refused record_pending_create: run {self.state.run_id} is {self.state.status}")
        if self.state.alive_ids():
            raise NotAllowed(
                "refused record_pending_create: an endpoint of this run is not yet confirmed deleted"
            )
        if any(entry["name"] == name for entry in self.state.created):
            raise NotAllowed("refused record_pending_create: this run already created an endpoint with that name")
        self._save_change(lambda draft: setattr(draft, "pending_create", {"name": name, "t_wall": wall}))

    def allow(self, obj: Any, expected_name: str, created_wall: float) -> str:
        """Adopt the endpoint a create produced; returns its id (strict save, as for the pending
        create: the allow-list must never be narrower on disk than in memory).

        obj is the endpoint object from the 201 response, or the single re-listed row whose name
        matched after a lost answer. Requires expected_name == pending_create.name, obj["id"]
        well formed and not deny-listed, and obj["name"] equal to expected_name (or plus " -fb").
        Then the id joins created (under expected_name), pending_create is cleared, and the state
        is saved. A wrong adoption is the one way the guard could be talked into touching a
        production endpoint, so nothing the caller merely claims is trusted.
        """
        if not isinstance(obj, Mapping):
            raise NotAllowed("refused allow: expected the endpoint object RunPod returned")
        endpoint_id = obj.get("id")
        if self.is_production(endpoint_id):
            raise ProductionTouch("refused allow: the endpoint id is on the production deny-list")
        if not _valid_endpoint_id(endpoint_id):
            raise NotAllowed("refused allow: the endpoint object has no well-formed id")
        pending = self._require_pending("allow")
        if expected_name != pending["name"]:
            raise NotAllowed("refused allow: expected_name is not the pending create's name")
        if not live_name_matches(obj.get("name"), expected_name):
            raise NotAllowed("refused allow: the endpoint's name is not the pending create's name")
        if endpoint_id in self.state.created_ids():
            raise NotAllowed("refused allow: the endpoint is already recorded")
        wall = _number("created_wall", created_wall, minimum=0.0)
        entry = {"endpoint_id": endpoint_id, "name": expected_name, "created_wall": wall}

        def adopt(draft: RunState) -> None:
            draft.created.append(entry)
            draft.pending_create = None

        self._save_change(adopt)
        return endpoint_id

    def clear_pending_create(self, reason: str) -> dict[str, Any]:
        """Forget the pending create once it is proven absent (a re-list found no endpoint with
        that name, the client raised before sending the POST, or a 4xx answer was followed by a
        complete list without the name [A3, AD29]); returns the cleared {name, t_wall} for the
        `create_unknown` event. The reason is required so that every caller states why; it goes
        into that event, not the state."""
        _text("reason", reason)
        if self.state.pending_create is None:
            raise NotAllowed("refused clear_pending_create: no create is pending")
        cleared = dict(self.state.pending_create)
        self._save_change(lambda draft: setattr(draft, "pending_create", None))
        return cleared

    def record_unresolved_create(self, endpoint_id: Any) -> dict[str, Any]:
        """[AD113] A create answered 201 whose object `allow` refused: the 201 proves that an
        endpoint was created, so no re-list by name may later call it absent. The pending create
        moves to `unresolved_create` with the answered id (null unless it is a well-formed id off
        the deny-list), strictly saved; returns the entry. Nothing ever deletes that id or adopts
        it: the owner checks it in the console. Refused when no create is pending or one is
        already unresolved."""
        pending = self._require_pending("record_unresolved_create")
        if self.state.unresolved_create is not None:
            raise NotAllowed("refused record_unresolved_create: an unresolved create is already recorded")
        kept = endpoint_id if _valid_endpoint_id(endpoint_id) and not self.is_production(endpoint_id) else None
        entry = {"endpoint_id": kept, "name": pending["name"], "t_wall": pending["t_wall"]}

        def move(draft: RunState) -> None:
            draft.unresolved_create = dict(entry)
            draft.pending_create = None

        self._save_change(move)
        return dict(entry)

    def set_snapshot_owed(self, owed: bool) -> None:
        """[AD114] Record whether the production-snapshot comparison is still owed (the final
        endpoint list failed), so `teardown --run` performs it later; saved strictly."""
        value = _flag("owed", owed)
        self._save_change(lambda draft: setattr(draft, "snapshot_owed", value))

    def set_status(self, status: str) -> None:
        """Set the run's status (constants.RUN_STATUSES) and save, so the state file always
        exists after this call."""
        _check_status(status)
        self._save_change(lambda draft: draft.set_status(status))

    def set_account_identity(self, now_hash: str | None) -> None:
        """Tell the guard the account identity read in this process (not saved) [T4.5].

        While the state records an identity and this one differs (or was never told),
        confirm_deleted refuses: RunPod answers 404 for "not yours" too, so a 404 seen through a
        key for another account proves nothing. now_hash is the salted hash of the account id, or
        UNREADABLE_IDENTITY from a process whose account-id read raised, which matches only a
        state holding UNREADABLE_IDENTITY (accepted by replace_account_identity [AD50]). A
        successful read's hash never matches UNREADABLE_IDENTITY: the owner then runs
        --accept-identity again, which records the hash [AD71]. None means unknown.
        """
        if now_hash is not None and not _valid_identity(now_hash):
            raise ValueError("now_hash must be an identity hash, UNREADABLE_IDENTITY or None")
        self._identity_told = True
        self._identity_now = now_hash

    def replace_account_identity(self, value: str) -> None:
        """Record `value` (the current hash, or UNREADABLE_IDENTITY) as the run's account identity,
        save, and tell the guard the same value [AD50].

        Only `teardown --run --accept-identity` calls it, after account_guard passed in the same
        process: the guard cannot see that check, so the caller carries it. From then on a
        deletion is proven as usual and `bills` records `settled` normally.
        """
        if not _valid_identity(value):
            raise ValueError("the account identity must be an identity hash or UNREADABLE_IDENTITY")
        self._save_change(lambda draft: setattr(draft, "account_identity", value))
        self.set_account_identity(value)

    def identity_matches(self) -> bool:
        """Whether confirm_deleted would pass its identity check: the state records no identity,
        or this process was told the same one (UNREADABLE_IDENTITY only matches itself) [AD71]."""
        recorded = self.state.account_identity
        if recorded is None:
            return True
        if not self._identity_told or self._identity_now is None:
            return False
        # Plain equality: a hash (64 hex) can never equal UNREADABLE_IDENTITY, so a successful
        # read never matches a state holding it, and a raising read matches only that state.
        return recorded == self._identity_now

    def mark_vanished(self, endpoint_id: str, first_404_wall: float) -> None:
        """Record an API 404 that no DELETE explains (idempotent; the first time is kept) [T4.1].

        RunPod also answers 404 for an endpoint it lost track of or that another account holds,
        so such an id is not deleted: it stays alive and blocks every run until `teardown --run
        --accept-vanished` proves it gone over several lists. Refused for an id with a delete_sent
        entry [AD24, AD45]: that 404 is the deletion proof's first half instead.
        """
        self._require_own_id("mark_vanished", endpoint_id)
        wall = _number("first_404_wall", first_404_wall, minimum=0.0)
        if endpoint_id in self.state.deleted_ids():
            raise NotAllowed("refused mark_vanished: the endpoint is already confirmed deleted")
        if endpoint_id in self.state.delete_sent_ids():
            raise NotAllowed(
                "refused mark_vanished: a DELETE was sent to this endpoint since its last re-open, so its 404 "
                "goes to the deletion proof"
            )
        if endpoint_id in self.state.vanished_ids():
            return
        self._save_change(lambda draft: draft.vanished.append({"endpoint_id": endpoint_id, "first_404_wall": wall}))

    def record_delete_sent(self, endpoint_id: str, t_wall: float) -> None:
        """Append {endpoint_id, t_wall, answered_status: null} right before a DELETE request is sent,
        and save (F_FULLFSYNC) [AD45].

        A DELETE whose answer is lost may still have deleted the endpoint, so the later 404 must
        count as proof, not mark the id vanished. Refused for deny-listed ids and ids not created
        by the run. If the save fails, the entry is still kept in this process and the save's
        error propagates: teardown counts it like a failed event write and still sends the DELETE
        [T3]; only a later process, which reads the file, cannot use it.
        """
        self._require_own_id("record_delete_sent", endpoint_id)
        wall = _number("t_wall", t_wall, minimum=0.0)
        entry = {"endpoint_id": endpoint_id, "t_wall": wall, "answered_status": None}
        self._save_change(lambda draft: draft.delete_sent.append(entry), keep_on_failure=True)

    def record_delete_answer(self, endpoint_id: str, t_wall: float, status: int) -> None:
        """Set answered_status on the delete_sent entry with this id and t_wall (the last such entry),
        and save the same way as record_delete_sent (the entry keeps the answer in this process if
        the save fails). A missing entry is a caller bug (KeyError)."""
        self._require_own_id("record_delete_answer", endpoint_id)
        wall = _number("t_wall", t_wall, minimum=0.0)
        if not (_is_int(status) and 100 <= status <= 599):
            raise ValueError(f"status must be an HTTP status, got {_short(status)}")
        indexes = [i for i, e in enumerate(self.state.delete_sent) if e["endpoint_id"] == endpoint_id and e["t_wall"] == wall]
        if not indexes:
            raise KeyError("record_delete_answer: no delete_sent entry with that endpoint and time")
        index = indexes[-1]

        def answer(draft: RunState) -> None:
            draft.delete_sent[index] = {**draft.delete_sent[index], "answered_status": status}

        self._save_change(answer, keep_on_failure=True)

    def confirm_deleted(self, endpoint_id: str, *, deleted_wall: float, proof: str) -> None:
        """Record that this run's endpoint is proven gone, then save; from then on only reads are
        allowed on it [T4.1, T4.2]. Idempotent for an id already deleted.

        proof "delete_404_relist": an API 404 plus the id's absence from a complete list, for an id
        with a delete_sent entry (a DELETE sent since its last re-open, answered or not); without
        one the 404 proves nothing and the id is vanished instead [AD45]. proof
        "vanished_accepted": `teardown --run --accept-vanished` proved a vanished id gone. Refused
        for deny-listed ids, ids not created by the run, a proof without its precondition, and
        while the account identity read in this process does not match the recorded one [T4.5,
        AD71]: on a mismatch nothing is confirmed deleted, whatever was deleted before.
        """
        self._require_own_id("confirm_deleted", endpoint_id)
        wall = _number("deleted_wall", deleted_wall, minimum=0.0)
        if proof not in DELETION_PROOFS:
            raise ValueError(f"proof must be one of {', '.join(DELETION_PROOFS)}, got {_short(proof)}")
        if not self.identity_matches():
            raise NotAllowed(
                "account identity mismatch: the account identity read in this process does not match the one "
                "recorded at run start, so no deletion is confirmed (teardown --run --accept-identity)"
            )
        if endpoint_id in self.state.deleted_ids():
            return
        if proof == "delete_404_relist" and endpoint_id not in self.state.delete_sent_ids():
            raise NotAllowed(
                "refused confirm_deleted: no DELETE was sent to this endpoint since its last re-open, so its 404 "
                "marks it vanished instead"
            )
        if proof == "vanished_accepted" and endpoint_id not in self.state.vanished_ids():
            raise NotAllowed("refused confirm_deleted: vanished_accepted applies to vanished endpoints only")
        self._save_change(lambda draft: draft.mark_deleted(endpoint_id, deleted_wall=wall, proof=proof))

    def reopen_deleted(self, endpoint_id: str, live_obj: Any) -> None:
        """Re-open an id this run marked deleted that a complete list still shows [T4.4, AD45].

        Requires the id in deleted, live_obj["id"] equal to it, neither deny-listed, and the live
        name matching the recorded name (exact or plus " -fb"). The id leaves deleted (writes are
        allowed again) and its delete_sent entries are removed, so only a DELETE sent after the
        re-open proves it; a 404 before that marks it vanished. The caller logs reopened_deleted
        and sends PATCH, drain and DELETE.
        """
        live_id = live_obj.get("id") if isinstance(live_obj, Mapping) else None
        if self.is_production(endpoint_id) or self.is_production(live_id):
            raise ProductionTouch("refused reopen_deleted: the endpoint is on the production deny-list")
        recorded = self.state.name_of(endpoint_id) if isinstance(endpoint_id, str) else None
        if recorded is None:
            raise NotAllowed(f"refused reopen_deleted: the endpoint was not created by run {self.state.run_id}")
        if endpoint_id not in self.state.deleted_ids():
            raise NotAllowed("refused reopen_deleted: the endpoint is not marked deleted")
        if not isinstance(live_obj, Mapping) or live_id != endpoint_id:
            raise NotAllowed("refused reopen_deleted: the live read is not this endpoint")
        if not live_name_matches(live_obj.get("name"), recorded):
            raise NotAllowed("refused reopen_deleted: the live endpoint's name does not match the run's state file")

        def reopen(draft: RunState) -> None:
            draft.deleted = [e for e in draft.deleted if e["endpoint_id"] != endpoint_id]
            draft.delete_sent = [e for e in draft.delete_sent if e["endpoint_id"] != endpoint_id]

        self._save_change(reopen)

    # -- helpers -----------------------------------------------------------------------------

    def _require_pending(self, op: str) -> dict[str, Any]:
        pending = self.state.pending_create
        if pending is None:
            raise NotAllowed(
                f"refused {op}: no pending create is recorded for run {self.state.run_id}; "
                "record_pending_create(name, t_wall) comes before the create POST"
            )
        return pending

    def _require_own_id(self, op: str, endpoint_id: Any) -> None:
        """Deny-list first (ProductionTouch), then the run's own created ids (NotAllowed)."""
        if self.is_production(endpoint_id):
            raise ProductionTouch(f"refused {op}: the endpoint id is on the production deny-list")
        if not isinstance(endpoint_id, str) or endpoint_id not in self.state.created_ids():
            raise NotAllowed(f"refused {op}: the endpoint was not created by run {self.state.run_id}")

    def _save_change(self, change: Callable[[RunState], None], *, keep_on_failure: bool = False) -> None:
        """Apply `change` to a copy of the state, save the copy atomically, then adopt it.

        If validation or the write fails, the in-memory state is untouched and still equals the
        file, so the guard never enforces an allow-list that a later process could not read.
        keep_on_failure (delete_sent only) adopts the validated copy first, so a DELETE about to
        be sent is remembered in this process even when its entry cannot be saved [T3].
        """
        self._refuse_if_file_differs()
        draft = copy.deepcopy(self.state)
        change(draft)
        draft.validate()
        if keep_on_failure:
            self._adopt(draft)
            draft.save(self.state_path)
            return
        draft.save(self.state_path)
        self._adopt(draft)

    def _adopt(self, draft: RunState) -> None:
        for item in dataclasses.fields(RunState):
            setattr(self.state, item.name, copy.deepcopy(getattr(draft, item.name)))

    def _refuse_if_file_differs(self) -> None:
        """Refuse when the state file on disk holds something this state would lose.

        Saving replaces the whole file, so a stale state (built fresh instead of loaded) or a
        second process writing the same run would silently erase the record of a live endpoint,
        a proof or a DELETE that was sent (see _memory_covers_disk). This ValueError is never
        swallowed by any caller.
        """
        if not self.state_path.exists():
            return
        on_disk = RunState.load(self.state_path)
        if not _memory_covers_disk(on_disk, self.state):
            raise ValueError(
                f"{self.state_path}: the state file does not match this process's state (stale state, or "
                "another process changed it); stop, then reload it with RunState.load"
            )


# ---------------------------------------------------------------------------------------------
# Account guard, worker quota, spend rate and active runs


def _inventory_rows(inventory: Any) -> list[Mapping[str, Any]]:
    """Validate an endpoint inventory: the list api.list_endpoints returns, or one raw page, which
    must say it is the last one (hasNextPage false, nextCursor null). Protected ids or leftovers
    could hide on a later page, so a page that does not say so is refused."""
    if isinstance(inventory, Mapping):
        pagination = inventory.get("pagination")
        if not (
            isinstance(pagination, Mapping)
            and pagination.get("hasNextPage") is False
            and pagination.get("nextCursor") is None
        ):
            raise NotAllowed(
                "the endpoint inventory may be incomplete (not marked as the last page); read every page first"
            )
        inventory = inventory.get("endpoints")
    if not isinstance(inventory, list):
        raise NotAllowed("the endpoint inventory must be a list of endpoint objects")
    for row in inventory:
        well_formed = (
            isinstance(row, Mapping)
            and _valid_endpoint_id(row.get("id"))
            and isinstance(row.get("name"), str)
        )
        if not well_formed:
            raise NotAllowed("invalid endpoint inventory: every row needs a well-formed id and a string name")
    return inventory


@dataclass(frozen=True)
class AccountReport:
    """What account_guard proved about the account a key reaches.

    own_visible: how many of the account's own protected ids the key can see (at least 1).
    leftovers: bench endpoints ('s2zb-...') that no state file lists in `created`, as
    {"id", "name", "pending_run_id"} sorted by name; pending_run_id names the run whose
    unresolved pending_create has that name (`teardown --run` resolves it), else None. `run`
    refuses while there are any.
    unknown_count: endpoints that are neither protected nor bench endpoints. Always 0 here: any
    such endpoint makes account_guard raise. It is kept so the driver can log the field.
    deleted_but_listed (v0.5) [T4.3]: listed ids that some state lists in `deleted`, as
    {"id", "name", "run_id"} sorted by name. They are no longer silently "known": preflight and
    run refuse on them; teardown_run (which re-opens them) and bills do not.
    """

    own_visible: int
    leftovers: tuple[dict[str, Any], ...]
    unknown_count: int = 0
    deleted_but_listed: tuple[dict[str, Any], ...] = ()


def _accounts_of(private: Any) -> Mapping[str, Any]:
    """private.accounts from config.Private, a look-alike object, or a dict of the same shape."""
    accounts = private.get("accounts") if isinstance(private, Mapping) else getattr(private, "accounts", None)
    if not isinstance(accounts, Mapping) or not accounts:
        raise NotAllowed("private config lists no accounts")
    return accounts


def _account_ids(account: Any, label: str) -> frozenset[str]:
    ids = account.get("production_endpoint_ids") if isinstance(account, Mapping) else getattr(
        account, "production_endpoint_ids", None
    )
    return _production_set(ids, f"accounts.{label}.production_endpoint_ids")


def _own_and_foreign(private: Any, account_label: str) -> tuple[frozenset[str], frozenset[str]]:
    """The expected account's protected ids, and every other configured account's.

    The two are kept apart on purpose: with every account's ids merged, one visible id of
    another account would "prove" the expected account and a key for the wrong account would
    pass. An id configured under two accounts is refused, because then neither can be proven.
    """
    accounts = _accounts_of(private)
    if not isinstance(account_label, str) or account_label not in accounts:
        raise NotAllowed(f"private config has no [accounts.{account_label}] table")
    own = _account_ids(accounts[account_label], account_label)
    foreign: set[str] = set()
    for label, account in accounts.items():
        if label != account_label:
            foreign |= _account_ids(account, str(label))
    if own & foreign:
        raise NotAllowed(
            f"{len(own & foreign)} protected endpoint id(s) are configured under more than one account; "
            "fix production_endpoint_ids in private config"
        )
    return own, frozenset(foreign)


def _states_of(states: Any) -> list[RunState]:
    if states is None:
        return []
    if isinstance(states, (str, bytes, Mapping)) or not isinstance(states, Iterable):
        raise TypeError("states must be a collection of RunState objects (see load_all_states)")
    out = []
    for state in states:
        if isinstance(state, RunState):
            out.append(state)
        elif isinstance(state, Mapping):
            out.append(RunState.from_dict(dict(state)))
        else:
            raise TypeError("states must hold RunState objects or state-file dicts")
    return out


def _pending_runs(states: list[RunState]) -> dict[str, str]:
    """Pending create name -> run id, for naming the run a leftover belongs to."""
    pending: dict[str, str] = {}
    for state in sorted(states, key=lambda s: s.run_id):
        if state.pending_create is not None:
            pending.setdefault(state.pending_create["name"], state.run_id)
    return pending


def _pending_run_for(name: str, pending: Mapping[str, str]) -> str | None:
    for pending_name, run_id in pending.items():
        if live_name_matches(name, pending_name):
            return run_id
    return None


def account_guard(inventory: Any, private: Any, account_label: str, states: Any) -> AccountReport:
    """Prove the key reaches `account_label`, then list bench leftovers and ids marked deleted that
    are still listed. Raises NotAllowed.

    - inventory: api.list_endpoints() rows ({id, name, ...}), or one raw page marked as the last.
    - private: config.Private (or an object or dict with the same accounts shape). Own ids are
      private.accounts[account_label].production_endpoint_ids; foreign ids are every other
      account's.
    - states: every run's RunState (load_all_states), whatever its account.

    Rules, in order: no state may record a protected id; at least one own id must be visible
    (proves the key belongs to this account); no foreign id may be visible (wrong account); every
    endpoint must be an own id or named 's2zb-...' (otherwise the deny-list is stale: "add it to
    production_endpoint_ids"). Bench endpoints that no state lists in `created` are leftovers;
    listed ids that a state lists in `deleted` are deleted_but_listed [T4.3]. Messages carry
    counts, never ids or names.
    """
    rows = _inventory_rows(inventory)
    own, foreign = _own_and_foreign(private, account_label)
    run_states = _states_of(states)
    known = known_endpoint_ids(run_states)
    recorded_protected = {_fold(endpoint_id) for endpoint_id in known} & (own | foreign)
    if recorded_protected:
        raise NotAllowed(
            f"account guard: state files record {len(recorded_protected)} protected endpoint id(s); fix the "
            "state files or production_endpoint_ids before running anything"
        )
    visible = {_fold(row["id"]) for row in rows}
    own_visible = len(visible & own)
    if own_visible == 0:
        raise NotAllowed(
            f"account guard: none of the {len(own)} protected endpoint ids configured for account "
            f"{account_label} is among the {len(rows)} endpoints the key can see, so the key may belong "
            "to another account. Check the Keychain item and the account label."
        )
    foreign_visible = len(visible & foreign)
    if foreign_visible:
        raise NotAllowed(
            f"account guard: the key can see {foreign_visible} protected endpoint(s) of another configured "
            "account; it reaches the wrong account or a shared one. Check the Keychain item and the account label."
        )
    unknown = [row for row in rows if _fold(row["id"]) not in own and not row["name"].startswith(BENCH_PREFIX)]
    if unknown:
        raise NotAllowed(
            f"account guard: {len(unknown)} of the {len(rows)} endpoints on account {account_label} are neither "
            f"protected nor bench endpoints ({BENCH_PREFIX}...); add every endpoint the bench must never touch "
            f"to accounts.{account_label}.production_endpoint_ids in private config"
        )
    pending = _pending_runs(run_states)
    leftovers = sorted(
        (
            {"id": row["id"], "name": row["name"], "pending_run_id": _pending_run_for(row["name"], pending)}
            for row in rows
            if row["name"].startswith(BENCH_PREFIX) and _fold(row["id"]) not in own and row["id"] not in known
        ),
        key=lambda row: (row["name"], row["id"]),
    )
    deleted_by: dict[str, str] = {}
    for state in sorted(run_states, key=lambda s: s.run_id):
        for endpoint_id in state.deleted_ids():
            deleted_by.setdefault(endpoint_id, state.run_id)
    deleted_but_listed = sorted(
        (
            {"id": row["id"], "name": row["name"], "run_id": deleted_by[row["id"]]}
            for row in rows
            if row["id"] in deleted_by
        ),
        key=lambda row: (row["name"], row["id"]),
    )
    return AccountReport(own_visible=own_visible, leftovers=tuple(leftovers), unknown_count=0,
                         deleted_but_listed=tuple(deleted_but_listed))


def _worker_limit(limits: Any, default_limit: int | None) -> tuple[int, str]:
    """serverlessWorkers.limit from /v2/account/limits, else the caller's explicit default."""
    workers = limits.get("serverlessWorkers") if isinstance(limits, Mapping) else None
    limit = workers.get("limit") if isinstance(workers, Mapping) else None
    if limit is not None:
        if not _is_int(limit) or limit < 0:
            raise NotAllowed(f"account limits report an invalid serverlessWorkers.limit: {_short(limit)}")
        return limit, "account"
    if default_limit is None:
        raise NotAllowed(
            "account limits do not report serverlessWorkers.limit, so the worker quota cannot be "
            "checked; read /v2/account/limits again, or pass an explicit default_limit"
        )
    if not _is_int(default_limit) or default_limit < 0:
        raise ValueError(f"default_limit must be an int >= 0, got {_short(default_limit)}")
    return default_limit, "default"


def quota_check(
    inventory: Any, limits: Any, new_max: int, default_limit: int | None = None
) -> dict[str, Any]:
    """Require sum(workers.max) + new_max <= serverlessWorkers.limit before a create.

    The limit caps the sum of workers.max over every endpoint on the account, production
    included. It is read from /v2/account/limits, not hard-coded (a fixed 5 goes stale when the
    limit rises with the balance). A null or missing limit proves nothing, so it is refused unless
    the caller passes default_limit explicitly. Counts are compared type-exactly: True is not a
    worker.

    Returns {used, bench_used, new_max, limit, limit_source, free_after}. Raises NotAllowed.
    """
    rows = _inventory_rows(inventory)
    if not _is_int(new_max) or new_max < 0:
        raise ValueError(f"new_max must be an int >= 0, got {_short(new_max)}")
    used = bench_used = 0
    for row in rows:
        workers = row.get("workers")
        if not isinstance(workers, Mapping) or not _is_int(workers.get("max")) or workers["max"] < 0:
            raise NotAllowed("invalid worker quota inventory: every endpoint needs an integer workers.max >= 0")
        used += workers["max"]
        if row["name"].startswith(BENCH_PREFIX):
            bench_used += workers["max"]
    limit, source = _worker_limit(limits, default_limit)
    if used + new_max > limit:
        raise NotAllowed(
            f"worker quota: the account's {len(rows)} endpoints already hold {used} of {limit} "
            f"serverless worker slots (sum of workers.max, {bench_used} of them on {BENCH_PREFIX} "
            f"endpoints) and the new endpoint needs {new_max} more: {used} + {new_max} > {limit}. "
            f"Tear down leftover {BENCH_PREFIX} endpoints or raise the account limit; never lower "
            "a production endpoint's workers.max to make room."
        )
    return {
        "used": used,
        "bench_used": bench_used,
        "new_max": new_max,
        "limit": limit,
        "limit_source": source,
        "free_after": limit - used - new_max,
    }


def spend_rate_check(limits: Any, worst_rate_usd_s: float, new_max: int = 1) -> dict[str, Any]:
    """Require spendRate.current + worst_rate x 3600 x new_max <= 0.8 x spendRate.limit.

    RunPod refuses worker starts once an account's spend rate reaches its limit (default $80/h),
    and bench workers count toward it, so a bench run near the limit could stop production from
    scaling up. A fifth of the limit is left for production. A null spendRate.limit means the
    account has no limit, and the check passes ("checked": False); a missing spendRate or limit
    key proves nothing and is refused.

    Returns {checked, limit_usd_h, current_usd_h, added_usd_h, ceiling_usd_h, headroom_usd_h}.
    Raises NotAllowed.
    """
    rate = _rate("worst_rate_usd_s", worst_rate_usd_s)
    if not _is_int(new_max) or new_max < 0:
        raise ValueError(f"new_max must be an int >= 0, got {_short(new_max)}")
    spend = limits.get("spendRate") if isinstance(limits, Mapping) else None
    if not isinstance(spend, Mapping) or "limit" not in spend:
        raise NotAllowed(
            "account limits do not report spendRate.limit, so the spend-rate limit cannot be checked; "
            "read /v2/account/limits again"
        )
    added = rate * HOUR_S * new_max
    limit = spend["limit"]
    current = spend.get("current")
    if limit is None:
        return {
            "checked": False,
            "limit_usd_h": None,
            "current_usd_h": current if _is_number(current) else None,
            "added_usd_h": added,
            "ceiling_usd_h": None,
            "headroom_usd_h": None,
        }
    if not _is_number(limit) or limit < 0:
        raise NotAllowed(f"account limits report an invalid spendRate.limit: {_short(limit)}")
    if not _is_number(current) or current < 0:
        raise NotAllowed("account limits report no valid spendRate.current, so the spend-rate limit cannot be checked")
    ceiling = SPEND_RATE_HEADROOM * limit
    if current + added > ceiling:
        raise NotAllowed(
            f"spend rate: the account already spends ${current:.2f}/h of its ${limit:.2f}/h limit, and "
            f"{new_max} bench worker(s) at the worst rate add ${added:.2f}/h: {current:.2f} + {added:.2f} > "
            f"{ceiling:.2f} (80% of the limit, the rest is left for production). Wait for the account's "
            "spend rate to fall, or raise the limit."
        )
    return {
        "checked": True,
        "limit_usd_h": float(limit),
        "current_usd_h": float(current),
        "added_usd_h": added,
        "ceiling_usd_h": ceiling,
        "headroom_usd_h": ceiling - current - added,
    }


def active_runs(ledger: Ledger, states: Any, *, exclude_run_id: str | None = None) -> list[str]:
    """The run ids that are active, sorted [L1]: ledger status planned or running; or a state (any
    account) with an endpoint not proven deleted (vanished included) or a pending create; or a
    planned state without a ledger record (until `teardown --run` closes it).

    Runs are serial across arms and accounts: two live endpoints would share the worker quota and
    the caps, and a crashed run whose endpoint may still bill must be finished first.
    """
    if not isinstance(ledger, Ledger):
        raise TypeError("ledger must be a Ledger")
    recorded = {run["run_id"] for run in ledger.runs}
    active = {run["run_id"] for run in ledger.runs if run["status"] in ACTIVE_STATUSES}
    for state in _states_of(states):
        if state.is_active_by_state() or (state.status == "planned" and state.run_id not in recorded):
            active.add(state.run_id)
    active.discard(exclude_run_id)  # type: ignore[arg-type]
    return sorted(active)


# ---------------------------------------------------------------------------------------------
# Spend guard


def _type_key(gpu_type_id: str) -> str:
    """GPU type ids compare exactly but case-blind with whitespace runs collapsed, the rule
    costmodel.rate_for uses, so the guard and the prices agree on what a type is."""
    return " ".join(gpu_type_id.split()).casefold()


def _type_list(allowed_types: Any) -> tuple[str, ...]:
    if isinstance(allowed_types, (str, bytes)) or not isinstance(allowed_types, Iterable):
        raise TypeError("allowed_types must be a collection of GPU type ids")
    types = tuple(allowed_types)
    if not types or not all(isinstance(t, str) and t.strip() for t in types):
        raise ValueError("allowed_types must list at least one non-empty GPU type id")
    return types


def _balance_usd(name: str, value: Any) -> float:
    """A balance as a number, or the /v2/billing/balance response with its balanceAmount."""
    if isinstance(value, Mapping):
        value = value.get("balanceAmount")
    return _number(name, value)


def _basis(job_part_usd: float, worker_usd: float) -> str:
    if job_part_usd == 0 and worker_usd == 0:
        return "none"
    return "workers" if worker_usd > job_part_usd else "jobs"


@dataclass(frozen=True)
class JobFacts:
    """What the driver knows when a job ends (driver.job_facts), for SpendGuard.close_job.

    delay_ms and exec_ms: the /status times, or the client-observed stand-ins (a guessed zero
    would undercount). worker_id: the /status workerId. new_process: output.job.jobs_served_before
    == 0 (True), >= 1 (False), missing (None). pickup_wall and proc_start_wall: the handler's
    stamps (worker clock). end_wall: submit_wall + (delay_ms + exec_ms)/1000 when both platform
    times were reported.
    """

    delay_ms: float
    exec_ms: float
    worker_id: str | None = None
    new_process: bool | None = None
    pickup_wall: float | None = None
    proc_start_wall: float | None = None
    end_wall: float | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "delay_ms", _number("delay_ms", self.delay_ms, minimum=0.0))
        set_(self, "exec_ms", _number("exec_ms", self.exec_ms, minimum=0.0))
        if self.worker_id is not None and (not isinstance(self.worker_id, str) or not self.worker_id):
            raise ValueError("worker_id must be None or a non-empty string")
        if self.new_process is not None:
            _flag("new_process", self.new_process)
        for name in ("pickup_wall", "proc_start_wall", "end_wall"):
            set_(self, name, _optional_number(name, getattr(self, name)))


@dataclass(frozen=True)
class CreditRecord:
    """One poll in an open job's credit record [S5, AD8, AD9]: its time, whether a workers list
    was read (ok) and whether it was status-reliable, whether it listed a possibly-billing row,
    and the ids it listed INITIALIZING (with a parseable startedAt, for initializing_started_ids)."""

    t: float
    ok: bool
    reliable: bool
    billing: bool
    initializing_ids: tuple[str, ...] = ()
    initializing_started_ids: tuple[str, ...] = ()

    @classmethod
    def from_view(cls, view: workerstate.PollView) -> CreditRecord:
        return cls(view.t, view.ok, view.reliable, view.n_billing > 0, view.initializing_ids,
                   view.initializing_started_ids)


def job_credit(
    records: Sequence[CreditRecord], t_ans: float, *, close_out: bool = False, worker_id: str | None = None
) -> tuple[float, float]:
    """(confirmed, pending) credit seconds of a job: a pure function of its poll records, t_ans and
    the close-out mode (ARCHITECTURE "Credit" [S5, AD8, AD9, AD41]).

    Walk the records with blocked = False, chain = None, pending = [], confirmed = 0:
    1. a failed poll: pending = [], chain = None; a status-unreliable poll also sets blocked, since
       it may list the job's worker RUNNING [AD8];
    2. a usable poll listing a possibly-billing row: blocked (once a worker may have started for
       this job, nothing later is credited);
    3. close-out only: a usable poll listing the serving worker (worker_id) INITIALIZING, or, when
       /status named no worker, a usable poll inside a sustained INITIALIZING stretch
       (workerstate.sustained_initializing): pending = [], chain = None, without blocking;
    4. any other usable poll at t: unless blocked, confirm every pending interval that ended at
       least START_ALLOWANCE_S before t; then, if t >= t_ans, extend the chain with (chain, t) when
       the gap is at most MAX_POLL_GAP_S, and set chain = t; before t_ans, chain = None.
    A record earlier than the one before it (a backward wall step) breaks the chain and drops the
    pending intervals: no interval is measured across the step. Live credit is `confirmed`; the
    pending intervals are reported, never subtracted, and dropped at close-out.
    """
    answer = _number("t_ans", t_ans)
    sustained: Sequence[bool] = ()
    if close_out and worker_id is None:
        sustained = workerstate.sustained_initializing(
            [(r.t, r.ok and r.reliable, r.initializing_started_ids) for r in records]
        )
    blocked = False
    chain: float | None = None
    pending: list[tuple[float, float]] = []
    confirmed = 0.0
    previous_t: float | None = None
    for index, record in enumerate(records):
        t = record.t
        if previous_t is not None and t < previous_t:
            pending, chain = [], None
        previous_t = t
        if not record.ok:
            pending, chain = [], None
            continue
        if not record.reliable:
            blocked, pending, chain = True, [], None
            continue
        if record.billing:
            blocked, pending, chain = True, [], None
            continue
        if close_out and (
            (worker_id is not None and worker_id in record.initializing_ids)
            or (worker_id is None and sustained[index])
        ):
            pending, chain = [], None
            continue
        if blocked:
            continue
        kept = []
        for start, end in pending:
            if t - end >= constants.START_ALLOWANCE_S:
                confirmed += end - start
            else:
                kept.append((start, end))
        pending = kept
        if t >= answer:
            if chain is not None and t - chain <= constants.MAX_POLL_GAP_S:
                pending.append((chain, t))
            chain = t
        else:
            chain = None
    return confirmed, math.fsum(end - start for start, end in pending)


@dataclass(frozen=True)
class _Bound:
    """The spend bound's parts from one clock reading, so that a check, its message and the spend
    event logged with it agree to the last digit."""

    job_usd: float
    open_usd: float
    worker_usd: float
    rounding_usd: float

    @property
    def observed_usd(self) -> float:
        """The larger term plus the rounding. The two terms count the same running seconds, so only
        the larger is kept; neither holds the rounding seconds, so they go on top of both."""
        return max(self.job_usd + self.open_usd, self.worker_usd) + self.rounding_usd

    @property
    def basis(self) -> str:
        return _basis(self.job_usd + self.open_usd, self.worker_usd)


@dataclass
class _OpenJob:
    """The open job. An unknown-fate job opened by mark_fate_unknown has no /run answer: its t_ans
    is its submit_wall, never read, because it keeps no credit."""

    submit_wall: float
    t_ans: float
    job_id: str | None
    unknown_fate: bool = False
    records: list[CreditRecord] = field(default_factory=list)
    confirmed_s: float = 0.0
    pending_s: float = 0.0


@dataclass
class _SteadyIdle:
    """Steady IDLE after one job [S7, AD159]: the serving worker, the job's end, the window
    (job end + idle timeout + IDLE_TOLERANCE_S), the stretch state and the intervals charged
    since the job's end (for the retroactive part)."""

    worker_id: str
    job_end_wall: float
    window: float
    state: str = "waiting"  # waiting -> stretch -> established; any -> off (until the next job)
    t_first: float | None = None
    intervals: list[tuple[float, float, int]] = field(default_factory=list)


class SpendGuard:
    """Caps one run's spend from worst-case rates, independently of the billing model under test
    (ARCHITECTURE "SpendGuard (v0.5)" [S1-S7, S10, S6, AD7-AD10, AD13, AD14, AD35, AD41, AD159]).

    cap_usd = min(arm cap - arm committed, global cap - global committed), both excluding this run
    (Ledger.committed_usd(..., now)); update_cap replaces it as bills of earlier runs change their
    commitments [AD13, AD16]. The bound, priced at worst_rate_usd_s (the projection rate), is a
    strict upper bound on what the run is billed:

        observed_usd = max(J, W) + rounding_usd, basis naming the larger term.

    - W [S4]: every poll charges the interval since the previous poll at max(n_prev, n) workers,
      n = min(possibly-billing rows, workers_max) at a usable poll and workers_max at a failed or
      status-unreliable one [S3]; plus the steady-IDLE adjustment [S7]; plus close_out's tail.
    - J [S5]: each closed job's max(0, delay - credit) + exec + idle timeout; the open job's
      max(0, now - submit - confirmed credit) + idle timeout; an unknown-fate job's
      (now - submit + idle timeout) x workers_max with no credit [S6].
    - rounding: ROUNDING_S per closed job plus one for the open job (unknown fate included).

    Rows are classified only through workerstate.view, with the guard's ClockHistory (advancing
    clocks [AD7]); usable polls are recorded there and in the guard's AwakeFlags, which confirm a
    row awake at two usable polls at least ADVANCE_WINDOW_S apart for the scale-down rule [AD35].

    Calls, in the order the driver makes them: mark_idle(t) after endpoint_verified, update_cap()
    before E0's hold and twice per episode; per job open_job() once the /run answer is accepted,
    add_worker_poll() for every worker poll attempt, close_job(facts) when it ends;
    mark_fate_unknown() when a job's fate cannot be known; begin_teardown(); drain polls with
    phase=POLL_PHASE_DRAIN; close_out(t) once teardown ends, then the final spend event. check()
    after every poll, job, update_cap and close_out; admit() before each submit; preflight() before
    the run.
    """

    def __init__(
        self,
        cap_usd: float,
        worst_rate_usd_s: float,
        *,
        allowed_types: Iterable[str],
        workers_max: int = 1,
        idle_timeout_s: float,
        clock: Any,
        drain_reserve_s: float = 0.0,
        scale_down_stop_s: float | None = None,
        bill_initializing: bool = True,
        uptime_lag_s: float = constants.UPTIME_LAG_S,
    ) -> None:
        """A negative cap_usd (a budget already overspent) is accepted so that preflight refuses
        the run with a clear SpendStop instead of a constructor error. clock is RealClock or
        FakeClock; only clock.time() is read. drain_reserve_s is plan.toml's teardown_drain_s:
        after any stop a worker may keep billing that long while teardown waits for it.
        scale_down_stop_s is the scale-down rule's extra wait (None switches the rule and the
        steady-IDLE stop off). bill_initializing and uptime_lag_s are the run's possibly-billing
        settings [S1, S2]."""
        self.cap_usd = _number("cap_usd", cap_usd)
        self.worst_rate_usd_s = _rate("worst_rate_usd_s", worst_rate_usd_s)
        self.allowed_types = _type_list(allowed_types)
        self._allowed_keys = frozenset(_type_key(t) for t in self.allowed_types)
        if not _is_int(workers_max) or workers_max < 1:
            raise ValueError(f"workers_max must be an int >= 1, got {_short(workers_max)}")
        self.workers_max = workers_max
        self.idle_timeout_s = _number("idle_timeout_s", idle_timeout_s, minimum=0.0)
        if not callable(getattr(clock, "time", None)):
            raise TypeError("clock must have a time() method (clock.RealClock or clock.FakeClock)")
        self.clock = clock
        self.drain_reserve_s = _number("drain_reserve_s", drain_reserve_s, minimum=0.0)
        self.scale_down_stop_s = _optional_number("scale_down_stop_s", scale_down_stop_s, minimum=0.0)
        self.bill_initializing = _flag("bill_initializing", bill_initializing)
        self.uptime_lag_s = _number("uptime_lag_s", uptime_lag_s, minimum=0.0)
        self._history = workerstate.ClockHistory()
        self._awake = workerstate.AwakeFlags()
        self._poll_s = 0.0
        self._steady_s = 0.0
        self._tail_s = 0.0
        self._closed_job_s = 0.0
        self._closed_jobs = 0
        self._open: _OpenJob | None = None
        self._credit_s = 0.0
        self._pending_credit_s = 0.0
        self._last_poll: tuple[float, int] | None = None
        self._last_view: workerstate.PollView | None = None
        self.polls = 0
        self.failed_polls = 0
        self.unreliable_polls = 0
        self.over_max_polls = 0
        self._over_max_logged = False
        self._unreliable_stretch = False
        self._pending_deviations: list[dict[str, Any]] = []
        self._reported: set[tuple[str, str]] = set()
        self._idle_start: float | None = None
        self._teardown_begun = False
        self._closed_out = False
        self._drain_start: float | None = None
        self._steady: _SteadyIdle | None = None
        self._clocked: set[str] = set()  # worker ids a usable poll has listed with a container clock [AD159]
        self._had_unknown_fate = False

    # -- the bound -------------------------------------------------------------------------

    def _bound(self, now: float | None = None) -> _Bound:
        """Every part of the bound from one clock reading."""
        t = self.clock.time() if now is None else now
        rate = self.worst_rate_usd_s
        jobs = self._closed_jobs + (1 if self._open is not None else 0)
        return _Bound(
            job_usd=self._closed_job_s * rate,
            open_usd=self._open_seconds(t) * rate,
            worker_usd=(self._poll_s + self._steady_s + self._tail_s) * rate,
            rounding_usd=jobs * constants.ROUNDING_S * rate,
        )

    def _open_seconds(self, now: float) -> float:
        job = self._open
        if job is None:
            return 0.0
        elapsed = max(0.0, now - job.submit_wall)
        if job.unknown_fate:
            return (elapsed + self.idle_timeout_s) * self.workers_max
        return max(0.0, elapsed - job.confirmed_s) + self.idle_timeout_s

    def _reserve_left(self, now: float) -> float:
        """drain_reserve_usd before teardown; then what is left of the drain allowance since the
        first drain-phase poll, at the worst rate; 0 after close_out [AD10]."""
        if self._closed_out:
            return 0.0
        if not self._teardown_begun:
            return self.drain_reserve_usd
        elapsed = 0.0 if self._drain_start is None else max(0.0, now - self._drain_start)
        return max(0.0, self.drain_reserve_s - elapsed) * self.worst_rate_usd_s

    @property
    def job_usd(self) -> float:
        """The closed jobs' part of J (an unknown-fate job closed by close_out included)."""
        return self._closed_job_s * self.worst_rate_usd_s

    @property
    def open_usd(self) -> float:
        """The open job's part of J (known or unknown fate)."""
        return self._bound().open_usd

    @property
    def worker_usd(self) -> float:
        """W: the poll intervals, the steady-IDLE adjustment and close_out's tail."""
        return (self._poll_s + self._steady_s + self._tail_s) * self.worst_rate_usd_s

    @property
    def rounding_usd(self) -> float:
        """ROUNDING_S x worst rate per closed job, plus one for the open job."""
        return self._bound().rounding_usd

    @property
    def observed_usd(self) -> float:
        """max(job_usd + open_usd, worker_usd) + rounding_usd."""
        return self._bound().observed_usd

    @property
    def basis(self) -> str:
        """Which term observed_usd comes from: 'jobs', 'workers', or 'none' while both are zero."""
        return self._bound().basis

    @property
    def drain_reserve_usd(self) -> float:
        """What admit() and preflight() keep free for the teardown drain: drain_reserve_s x worst rate."""
        return self.drain_reserve_s * self.worst_rate_usd_s

    @property
    def reserve_left_usd(self) -> float:
        """The drain reserve check() adds to the bound now [S10, AD10]."""
        return self._reserve_left(self.clock.time())

    @property
    def steady_idle_usd(self) -> float:
        """What the steady-IDLE adjustment added to W [S7]."""
        return self._steady_s * self.worst_rate_usd_s

    @property
    def credit_s(self) -> float:
        """The open job's confirmed credit, or the last closed job's final credit."""
        return self._credit_s

    @property
    def pending_credit_s(self) -> float:
        """The open job's credit intervals not yet confirmed (reported, never subtracted)."""
        return self._pending_credit_s

    @property
    def scale_down_threshold_s(self) -> float | None:
        """idle_timeout_s + IDLE_TOLERANCE_S + scale_down_stop_s, or None while the rule is off."""
        if self.scale_down_stop_s is None:
            return None
        return self.idle_timeout_s + constants.IDLE_TOLERANCE_S + self.scale_down_stop_s

    @property
    def idle_start(self) -> float | None:
        """The scale-down rule's reference: mark_idle's time before the first job, each job's end
        after it; None while unknown or while a job is open."""
        return self._idle_start

    @property
    def job_open(self) -> bool:
        """A job is open (an unknown-fate job included)."""
        return self._open is not None

    @property
    def teardown_begun(self) -> bool:
        """True once begin_teardown was called: the scale-down rule and steady IDLE are off."""
        return self._teardown_begun

    @property
    def closed_out(self) -> bool:
        """True once close_out ran. The spend event logged after it is the final one."""
        return self._closed_out

    @property
    def unknown_fate(self) -> bool:
        """True once the run has a job of unknown fate (open, or closed into J by close_out) [S6]."""
        return self._had_unknown_fate

    @property
    def last_view(self) -> workerstate.PollView | None:
        """The PollView of the latest add_worker_poll, also when that call raised a SpendStop."""
        return self._last_view

    # -- recording ---------------------------------------------------------------------------

    def mark_idle(self, t_wall: float) -> None:
        """Start the scale-down rule's idle clock at t_wall (the driver calls it right after
        endpoint_verified, so before the first job the rule counts from verification)."""
        self._idle_start = _number("t_wall", t_wall, minimum=0.0)

    def update_cap(self, cap_usd: float) -> None:
        """Replace cap_usd with the driver's fresh min(arm cap - arm committed, global cap - global
        committed) [AD13, AD16]. A bill read of an earlier run during this run can change that
        run's commitment either way, so the cap may rise or fall; the driver calls check() next."""
        self.cap_usd = _number("cap_usd", cap_usd)

    def open_job(self, submit_wall: float, *, t_ans: float, job_id: str) -> None:
        """Start counting the submitted job once its /run answer is accepted [S5].

        The charge counts from submit_wall; credit intervals start no earlier than t_ans (t_ans >=
        submit_wall, else ValueError), because the platform's delayTime starts when it received
        the job and time before the answer arrived cannot be shown unbilled. One job is open at a
        time; opening a second is a driver bug (ValueError). Clears the scale-down rule's idle
        start and the steady-IDLE state: no worker has to scale down while a job is open.
        """
        if self._closed_out:
            raise ValueError("the run is closed out; no job opens after close_out")
        wall = _number("submit_wall", submit_wall, minimum=0.0)
        answer = _number("t_ans", t_ans, minimum=0.0)
        if answer < wall:
            raise ValueError("t_ans must be >= submit_wall: the answer cannot arrive before the request")
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if self._open is not None:
            raise ValueError("a job is already open; close_job() it before opening another")
        self._open = _OpenJob(submit_wall=wall, t_ans=answer, job_id=job_id)
        self._idle_start = None
        self._steady = None
        self._credit_s = 0.0
        self._pending_credit_s = 0.0

    def add_worker_poll(
        self, workers: Any, interval_s: float, *, t_poll: float | None = None, phase: str = constants.POLL_PHASE_RUN
    ) -> workerstate.PollView:
        """Add one worker poll attempt; returns its workerstate.PollView.

        workers: the projected row list or a /workers mapping; None for a failed poll (a transport
        failure, any non-200 answer, 404 and 429 included, or a skipped throttled poll) [S4].
        interval_s: t_poll minus the previous poll's t_poll (endpoint creation for the first; a
        first poll in the drain phase charges it at workers_max [AD154]). A negative interval can only come from a backward wall step (PROTOCOL 6 logs it as
        clock_step and goes on), so it is charged as 0 rather than crashing the run. t_poll
        defaults to clock.time(); the driver passes the workers event's t_recv. A malformed poll
        (ValueError) is no poll and changes nothing.

        The poll is fully added (W, counters, history, flags, credit, steady IDLE, deviations)
        before any stop is raised, so the final spend figure includes it. Stops, usable polls
        only: SpendStop("unexpected_gpu") first, then SpendStop("no_scale_down") (the scale-down
        rule on a row confirmed awake [AD35], or a steady-IDLE stretch longer than
        scale_down_stop_s [S7]).
        """
        if not _is_number(interval_s):
            raise ValueError(f"interval_s must be a finite number, got {_short(interval_s)}")
        interval = max(0.0, float(interval_s))
        t = self.clock.time() if t_poll is None else _number("t_poll", t_poll)
        if phase not in (constants.POLL_PHASE_RUN, constants.POLL_PHASE_DRAIN):
            raise ValueError(f"phase must be {constants.POLL_PHASE_RUN!r} or {constants.POLL_PHASE_DRAIN!r}")
        view = workerstate.view(
            workers, t, workers_max=self.workers_max, bill_initializing=self.bill_initializing,
            lag_s=self.uptime_lag_s, history=self._history,
        )
        n = min(view.n_billing, self.workers_max) if view.usable else self.workers_max
        if self._last_poll is None:
            # The first poll stands for the time since the creation. A first poll from the drain
            # comes after the teardown's PATCH to max 0, which can remove a pre-staging row, so it
            # cannot speak for the time before: that stretch counts at workers_max [AD154].
            charged = self.workers_max if phase == constants.POLL_PHASE_DRAIN else n
        else:
            charged = max(self._last_poll[1], n)
        self._poll_s += charged * interval
        self._last_poll = (t, n)
        self._last_view = view
        if view.usable:
            self._history.record(t, view.rows)
            self._awake.record(view)
            self._clocked.update(
                row["id"] for row in view.rows
                if isinstance(row.get("id"), str) and workerstate.container_time(row) is not None
            )
        if phase == constants.POLL_PHASE_DRAIN and self._drain_start is None:
            self._drain_start = t
        self._count(view)
        self._record_credit(view)
        steady_span = self._steady_idle(view, interval, charged)
        unexpected = self._classify_types(view.rows) if view.usable else []
        awake_idle_s = self._scale_down_idle_s(view)
        if unexpected:
            raise SpendStop(
                "unexpected_gpu",
                f"{len(unexpected)} running worker(s) on GPU type(s) outside the allowed set: "
                + ", ".join(sorted(set(unexpected))),
            )
        if awake_idle_s is not None:
            raise SpendStop(
                "no_scale_down",
                f"a worker was confirmed awake (awake at two usable polls at least {constants.ADVANCE_WINDOW_S:g} s "
                f"apart) with no job open {awake_idle_s:.1f} s after the endpoint went idle, more than the idle "
                f"timeout {self.idle_timeout_s:g} s + {constants.IDLE_TOLERANCE_S:g} s tolerance + "
                f"{self.scale_down_stop_s:g} s = {self.scale_down_threshold_s:g} s; it bills the whole gap, and the "
                "run no longer measures a start regime",
            )
        if steady_span is not None:
            raise SpendStop(
                "no_scale_down",
                f"the last job's serving worker stayed listed IDLE without a container clock at every usable poll "
                f"for {steady_span:.1f} s after its idle timeout + {constants.IDLE_TOLERANCE_S:g} s, more than "
                f"{self.scale_down_stop_s:g} s (steady IDLE); it may bill the whole gap",
            )
        return view

    def close_job(self, facts: JobFacts) -> float:
        """Close the open job when it ends (terminal status, closed as lost, or cancelled); returns
        observed_usd [S5].

        The pending intervals are dropped; the credit is recomputed in close-out mode (the serving
        worker's INITIALIZING polls, or sustained INITIALIZING stretches when /status named no
        worker [AD9, AD41]); then capped by the in-worker facts: a new process with both stamps
        keeps at most delay - (pickup - process start) - START_ALLOWANCE_S (only pre-process time
        can be unbilled), a process that had served a job at most delay - START_ALLOWANCE_S, and
        the result is floored at 0. J gains max(0, delay - credit) + exec + idle timeout. The
        scale-down clock restarts at job_end_wall = min(clock.time(), facts.end_wall when known),
        the serving worker becomes steady IDLE's subject, and credit_s keeps the final credit
        until the next open_job. close_job on an unknown-fate job is a ValueError; with no job
        open it is a no-op that returns observed_usd.
        """
        if not isinstance(facts, JobFacts):
            raise TypeError("facts must be a JobFacts (driver.job_facts)")
        job = self._open
        if job is None:
            return self.observed_usd
        if job.unknown_fate:
            raise ValueError("close_job on an unknown-fate job: it stays open until close_out")
        confirmed, _pending = job_credit(job.records, job.t_ans, close_out=True, worker_id=facts.worker_id)
        delay_s = facts.delay_ms / 1000.0
        exec_s = facts.exec_ms / 1000.0
        credit = confirmed
        if facts.new_process is True and facts.pickup_wall is not None and facts.proc_start_wall is not None:
            credit = min(credit, delay_s - (facts.pickup_wall - facts.proc_start_wall) - constants.START_ALLOWANCE_S)
        elif facts.new_process is False:
            credit = min(credit, delay_s - constants.START_ALLOWANCE_S)
        credit = max(0.0, credit)
        self._closed_job_s += max(0.0, delay_s - credit) + exec_s + self.idle_timeout_s
        self._closed_jobs += 1
        now = self.clock.time()
        job_end = now if facts.end_wall is None else min(now, facts.end_wall)
        self._idle_start = job_end
        self._steady = None if facts.worker_id is None else _SteadyIdle(
            worker_id=facts.worker_id, job_end_wall=job_end,
            window=job_end + self.idle_timeout_s + constants.IDLE_TOLERANCE_S,
        )
        self._open = None
        self._credit_s = credit
        self._pending_credit_s = 0.0
        return self.observed_usd

    def mark_fate_unknown(self, reason: str, *, submit_wall: float | None = None) -> None:
        """Make a job's fate unknown [S6]: with a job open, that job; with none open, a new
        unknown-fate job at submit_wall (required): a lost /run answer, or a submit_intent that no
        later submit or submit_refused matches.

        Such a job may be running with nobody watching, so it keeps no credit, is charged at
        workers_max from submit_wall and stays open until close_out (whose tail then uses
        workers_max). Idempotent per job; a submit_wall naming another job than the open one is a
        ValueError.
        """
        _text("reason", reason)
        if self._closed_out:
            raise ValueError("the run is closed out; mark_fate_unknown comes before close_out")
        wall = _optional_number("submit_wall", submit_wall, minimum=0.0)
        job = self._open
        if job is not None:
            if wall is not None and wall != job.submit_wall:
                raise ValueError("another job is open: its submit_wall differs")
            if not job.unknown_fate:
                job.unknown_fate = True
                job.records = []
                job.confirmed_s = job.pending_s = 0.0
        else:
            if wall is None:
                raise ValueError("submit_wall is required when no job is open")
            self._open = _OpenJob(submit_wall=wall, t_ans=wall, job_id=None, unknown_fate=True)
            self._idle_start = None
            self._steady = None
        self._credit_s = 0.0
        self._pending_credit_s = 0.0
        self._had_unknown_fate = True

    def begin_teardown(self) -> None:
        """Switch the scale-down rule and steady IDLE off for good; the driver calls it as teardown
        starts. Teardown sets workers.max to 0 and waits for the worker to stop, so a running worker
        is expected there. Drain polls still go to add_worker_poll (phase drain), so the bound, the
        spend checks and the unexpected-GPU stop keep working; reserve_left starts counting down at
        the first drain-phase poll [AD10]. Idempotent."""
        self._teardown_begun = True

    def close_out(self, t_wall: float) -> float:
        """Close the bound once teardown ends; returns observed_usd. Later calls are no-ops.

        Every poll charges the interval before it, so W never covers the time after the last poll:
        the tail adds (the last poll's n, or workers_max while an unknown-fate job is open) x
        max(0, t_wall - last poll's t). An open unknown-fate job is closed into J at t_wall
        ((t_wall - submit + idle timeout) x workers_max). A job of known fate still open here (the
        driver closes it in teardown) is closed the same way, which can only raise the bound.
        reserve_left is 0 from here on. A poll added after the close-out still counts in full.
        """
        wall = _number("t_wall", t_wall, minimum=0.0)
        if self._closed_out:
            return self.observed_usd
        job = self._open
        if job is not None and not job.unknown_fate:
            job.unknown_fate = True
            job.records = []
            self._had_unknown_fate = True
        if self._last_poll is not None:
            last_t, last_n = self._last_poll
            n = self.workers_max if job is not None else last_n
            self._tail_s += n * max(0.0, wall - last_t)
        if job is not None:
            self._closed_job_s += (max(0.0, wall - job.submit_wall) + self.idle_timeout_s) * self.workers_max
            self._closed_jobs += 1
            self._open = None
            self._credit_s = 0.0
            self._pending_credit_s = 0.0
        self._closed_out = True
        return self.observed_usd

    # -- per-poll rules ----------------------------------------------------------------------

    def _count(self, view: workerstate.PollView) -> None:
        """Poll counters and the poll-class deviations [S3]: status_unreliable at the first poll of
        each unbroken stretch of status-unreliable polls (only a usable poll ends a stretch; failed
        polls neither continue nor end it), billing_rows_over_max at the run's first usable poll
        with more possibly-billing rows than workers_max (later ones go to over_max_polls)."""
        self.polls += 1
        if not view.ok:
            self.failed_polls += 1
            return
        if not view.reliable:
            self.unreliable_polls += 1
            if not self._unreliable_stretch:
                self._unreliable_stretch = True
                self._queue_deviation(
                    None, "status_unreliable",
                    f"a successful worker poll listed {view.n_running} RUNNING rows, more than workers_max "
                    f"{self.workers_max}: worker status may come from the pod lifecycle alone, so the poll counts "
                    "as failed",
                    once=False,
                )
            return
        self._unreliable_stretch = False
        if view.n_billing > self.workers_max:
            if self._over_max_logged:
                self.over_max_polls += 1
            else:
                self._over_max_logged = True
                self._queue_deviation(
                    None, "billing_rows_over_max",
                    f"a usable worker poll listed {view.n_billing} possibly-billing rows, more than workers_max "
                    f"{self.workers_max}; W counts at most workers_max workers per poll (later such polls are "
                    "counted in spend.over_max_polls)",
                )

    def _record_credit(self, view: workerstate.PollView) -> None:
        """Append the poll to the open job's record and recompute its live credit [S5]."""
        job = self._open
        if job is None or job.unknown_fate:
            return
        job.records.append(CreditRecord.from_view(view))
        job.confirmed_s, job.pending_s = job_credit(job.records, job.t_ans)
        self._credit_s, self._pending_credit_s = job.confirmed_s, job.pending_s

    def _steady_idle(self, view: workerstate.PollView, interval: float, charged: int) -> float | None:
        """Steady IDLE [S7, AD159]; returns the stretch's span when it passes scale_down_stop_s.

        The fallback for a worker whose container clock RunPod never shows. Applies with no job
        open, teardown not begun, a last serving worker known, and no usable poll of the run (this
        one included) that listed that worker with a container clock. A worker that showed its
        clock while it ran and shows none after the window (job end + idle timeout +
        IDLE_TOLERANCE_S) has stopped: RunPod lists a scaled-down worker IDLE without a clock (E1,
        2026-12-10), and labeller step 2 reads the same loss as scaled down. Among usable polls
        after the window the first must list the worker IDLE; the stretch continues while each
        later usable poll does (failed and status-unreliable polls neither continue nor end it).
        Once it spans STEADY_IDLE_S, W gains one worker for the part after the job's end of every
        interval since then that was charged at 0, and every later interval up to and including
        the one that ends the stretch is charged at least one worker.
        """
        s = self._steady
        if s is None or s.state == "off" or self._open is not None or self._teardown_begun:
            return None
        start, end = view.t - interval, view.t
        if s.state != "established" and end > s.job_end_wall:
            s.intervals.append((start, end, charged))
        if s.state == "established" and charged == 0:
            self._steady_s += interval
        if not view.usable or view.t <= s.window:
            return None
        if s.worker_id in self._clocked:
            s.state = "off"
            return None
        row = workerstate.row_of(view.rows, s.worker_id)
        listed_idle = row is not None and workerstate.status_of(row) == "IDLE"
        if s.state == "waiting":
            if not listed_idle:
                s.state = "off"
                return None
            s.state, s.t_first = "stretch", view.t
        elif not listed_idle:
            s.state = "off"
            return None
        span = view.t - (view.t if s.t_first is None else s.t_first)
        if s.state == "stretch" and span >= constants.STEADY_IDLE_S:
            s.state = "established"
            self._steady_s += math.fsum(
                max(0.0, e - max(a, s.job_end_wall)) for a, e, n in s.intervals if n == 0
            )
            s.intervals = []
        if self.scale_down_stop_s is not None and span > self.scale_down_stop_s:
            return span
        return None

    def _scale_down_idle_s(self, view: workerstate.PollView) -> float | None:
        """Seconds since idle_start when this usable poll fires the scale-down rule [S12, AD35]:
        some row confirmed awake (the guard's AwakeFlags, after recording this poll) with no job
        open, teardown not begun, more than the threshold after idle_start. P0 may lie before the
        threshold. The comparison is strict."""
        threshold = self.scale_down_threshold_s
        if threshold is None or not view.usable or self._open is not None or self._teardown_begun:
            return None
        if self._idle_start is None:
            return None
        idle_s = view.t - self._idle_start
        if idle_s <= threshold or not self._awake.confirmed_ids():
            return None
        return idle_s

    def _classify_types(self, rows: Sequence[Any]) -> list[str]:
        """GPU types of RUNNING/UNHEALTHY rows outside the allowed set (a stop); queue the rest
        of the oddities as deviations, once per (worker id, kind). Usable polls only."""
        stop = []
        for row in rows:
            status = workerstate.status_of(row)
            gpu = row.get("gpuTypeId") if isinstance(row, Mapping) else None
            known = isinstance(gpu, str) and bool(gpu.strip())
            outside = known and _type_key(gpu) not in self._allowed_keys
            label = (gpu if len(gpu) <= 60 else gpu[:57] + "...") if known else "unreported"
            if status in constants.BILLED_STATUSES and outside:
                stop.append(label)
            elif status in constants.BILLED_STATUSES and not known:
                self._queue_deviation(row, "gpu_unreported", f"a {status} worker reported no gpuTypeId")
            elif outside:
                self._queue_deviation(
                    row, "gpu_outside_allowed", f"a {status or 'status-less'} worker listed on GPU type {label}"
                )
        return stop

    def _queue_deviation(self, row: Any, kind: str, detail: str, *, once: bool = True) -> None:
        """Queue {kind, detail, worker_id}. With `once`, each (worker id, kind) is queued once per
        run; a row of None names no worker (the poll-class kinds)."""
        raw_id = row.get("id") if isinstance(row, Mapping) else None
        worker_id = raw_id if isinstance(raw_id, str) and raw_id else None
        key = (worker_id or "", kind)
        if once:
            if key in self._reported:
                return
            self._reported.add(key)
        self._pending_deviations.append({"kind": kind, "detail": detail, "worker_id": worker_id})

    def take_deviations(self) -> list[dict[str, Any]]:
        """Pending deviations ({kind, detail, worker_id}) since the last call; the driver logs
        each as a deviation event: gpu_outside_allowed and gpu_unreported (once per worker id and
        kind), status_unreliable (first poll of each unbroken unreliable stretch) and
        billing_rows_over_max (first time in the run). The worker id is kept out of `detail` so
        sanitize can pseudonymise it by field name."""
        pending, self._pending_deviations = self._pending_deviations, []
        return pending

    # -- decisions ---------------------------------------------------------------------------

    def admit(self, exposure_usd: float) -> float:
        """Refuse the next job if observed_usd + its worst case (costmodel.exposure_usd, which
        carries the job's own rounding second) + the drain reserve would exceed the cap:
        SpendStop("admit_denied"). Reaching the cap exactly is admitted. Returns the total
        compared with the cap, reserve included."""
        exposure = _number("exposure_usd", exposure_usd, minimum=0.0)
        observed = self.observed_usd
        reserve = self.drain_reserve_usd
        total = observed + exposure + reserve
        if total > self.cap_usd:
            raise SpendStop(
                "admit_denied",
                f"observed worst case ${observed:.4f} plus the next job's worst case ${exposure:.4f} "
                f"plus the teardown-drain reserve ${reserve:.4f} ({self.drain_reserve_s:g} s at the worst rate) "
                f"= ${total:.4f} would exceed the cap ${self.cap_usd:.4f}",
            )
        return total

    def check(self) -> None:
        """Raise SpendStop("spend_cap") once observed_usd + reserve_left_usd reaches the cap [S10].

        The reserve keeps room for the teardown that follows any stop: a worker may bill while
        teardown drains it, so the run stops while the drain still fits under the cap. During
        teardown the reserve shrinks with the drain time used [AD10]; after close_out it is 0.
        """
        now = self.clock.time()
        bound = self._bound(now)
        reserve = self._reserve_left(now)
        observed = bound.observed_usd
        if observed + reserve >= self.cap_usd:
            raise SpendStop(
                "spend_cap",
                f"observed worst-case spend ${observed:.4f} (basis: {bound.basis}; rounding "
                f"${bound.rounding_usd:.4f} included) plus the drain reserve left ${reserve:.4f} reached the cap "
                f"${self.cap_usd:.4f}",
            )

    def preflight(self, projected_usd: float) -> float:
        """Refuse a run whose projected worst case (costmodel.projected_run or projected_hold) plus
        the drain reserve exceeds the cap: SpendStop("spend_cap"). Returns the total compared.
        Without the reserve, a cap between the projection and projection + reserve would pass
        preflight and then admit() would refuse the first job: a wasted create."""
        projected = _number("projected_usd", projected_usd, minimum=0.0)
        reserve = self.drain_reserve_usd
        total = projected + reserve
        if total > self.cap_usd:
            raise SpendStop(
                "spend_cap",
                f"the projected worst case ${projected:.4f} plus the teardown-drain reserve ${reserve:.4f} "
                f"({self.drain_reserve_s:g} s at the worst rate) = ${total:.4f} exceeds the cap "
                f"${self.cap_usd:.4f} (what is left of the arm cap and of the global cap)",
            )
        return total

    def balance_drop_check(self, start: Any, now: Any, cap: float | None = None) -> float:
        """Raise SpendStop("balance_drop") if the account balance fell by more than `cap`.

        The driver passes cap = arm.cap_usd + production_spend_usd_per_h x (t_now - t_start)/3600,
        where t_start is preflight's balance read, so production's own spending is allowed for
        [S14, AD14]; the default, this guard's cap_usd, is stricter. start and now are balances in
        USD, or /v2/billing/balance responses. This is a backstop, not a meter. Returns the drop.
        The stop's detail is BALANCE_DROP_DETAIL, with no amounts; the drop and the limit ride on
        the exception (drop_usd, limit_usd) for the console only [AD126].
        """
        start_usd = _balance_usd("start", start)
        now_usd = _balance_usd("now", now)
        limit = self.cap_usd if cap is None else _number("cap", cap, minimum=0.0)
        drop = start_usd - now_usd
        if drop > limit:
            raise SpendStop("balance_drop", BALANCE_DROP_DETAIL, drop_usd=drop, limit_usd=limit)  # [AD126]
        return drop

    def snapshot(self, exposure_usd: float | None = None) -> dict[str, Any]:
        """The fields of a `spend` event, from one clock reading, without `final` (the driver adds
        it to the one event it logs after close_out): observed_usd, job_usd, worker_usd, open_usd,
        rounding_usd, cap_usd, basis, exposure_usd (an admit check's worst case, else null),
        credit_s, pending_credit_s, drain_reserve_usd, reserve_left_usd, steady_idle_usd,
        unknown_fate, polls, failed_polls, unreliable_polls, over_max_polls."""
        exposure = None if exposure_usd is None else _number("exposure_usd", exposure_usd, minimum=0.0)
        now = self.clock.time()
        bound = self._bound(now)
        return {
            "observed_usd": bound.observed_usd,
            "job_usd": bound.job_usd,
            "worker_usd": bound.worker_usd,
            "open_usd": bound.open_usd,
            "rounding_usd": bound.rounding_usd,
            "cap_usd": self.cap_usd,
            "basis": bound.basis,
            "exposure_usd": exposure,
            "credit_s": self._credit_s,
            "pending_credit_s": self._pending_credit_s,
            "drain_reserve_usd": self.drain_reserve_usd,
            "reserve_left_usd": self._reserve_left(now),
            "steady_idle_usd": self.steady_idle_usd,
            "unknown_fate": self._had_unknown_fate,
            "polls": self.polls,
            "failed_polls": self.failed_polls,
            "unreliable_polls": self.unreliable_polls,
            "over_max_polls": self.over_max_polls,
        }


# ---------------------------------------------------------------------------------------------
# Hour-bucket alarm [L8, L12]


def _epoch(value: Any) -> float:
    """Seconds since the epoch from a number or an ISO-8601 string. A string without a zone is
    taken as UTC: RunPod's buckets are UTC-aligned, and clock.parse_utc_iso would read such a
    string as local time, shifting every bucket on a laptop outside UTC."""
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"not an ISO-8601 time: {_short(value)}") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    raise ValueError(f"not a time: {_short(value)}")


def _first(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if record.get(key) is not None:
            return record[key]
    return None


def _bill_rows(records: Any) -> list[Mapping[str, Any]]:
    """Records from /v2/billing/serverless: the response itself or its records list."""
    if isinstance(records, Mapping):
        records = records.get("records")
    if not isinstance(records, (list, tuple)):
        raise ValueError("records must be a list of billing records or a response with 'records'")
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("every billing record must be an object")
    return list(records)


def _gpu_charge_usd(record: Mapping[str, Any]) -> float:
    """A bucket's GPU charge [L12]: gpuAmount (gpu_usd in a reconcile-style record). A record
    without it is judged by its total (totalAmount, else the sum of its parts), which can only
    raise more alarms: a charge whose kind is unknown is never assumed free."""
    gpu = _first(record, "gpuAmount", "gpu_usd")
    if gpu is not None:
        return _number("gpuAmount", gpu)
    total = _first(record, "totalAmount", "total_usd")
    if total is not None:
        return _number("totalAmount", total)
    return math.fsum(_number(key, record[key]) for key in _AMOUNT_PARTS if record.get(key) is not None)


def _bucket(record: Mapping[str, Any]) -> tuple[Any, float, float, float]:
    """(endpoint id, start, end, GPU charge) from a raw RunPod record (serverlessId, startTime,
    endTime, gpuAmount) or a reconcile-style one (endpoint_id, start, end, gpu_usd)."""
    start_value = _first(record, "startTime", "start")
    if start_value is None:
        raise ValueError("a billing record has no startTime")
    start = _epoch(start_value)
    end_value = _first(record, "endTime", "end")
    end = start + HOUR_S if end_value is None else _epoch(end_value)
    return _first(record, "serverlessId", "endpoint_id"), start, end, _gpu_charge_usd(record)


def _window(value: Any) -> tuple[float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"a job window must be a (start, end) pair, got {_short(value)}")
    start = _epoch(value[0])
    end = math.inf if value[1] is None else _epoch(value[1])
    if end < start:
        raise ValueError(f"a job window ends before it starts: {_short(value)}")
    return start, end


def _windows_for(job_windows: Any, endpoint_id: Any) -> list[tuple[float, float]]:
    raw = job_windows.get(endpoint_id, ()) if isinstance(job_windows, Mapping) else job_windows
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise ValueError("job windows must be a list of (start, end) pairs")
    return [_window(window) for window in raw]


def hour_bucket_alarm(
    records: Any, job_windows: Any, slack_s: float = constants.BILLING_ATTRIBUTION_SLACK_S
) -> list[dict[str, Any]]:
    """Billing buckets that carry GPU charges although no job of ours ran in or near them.

    PROTOCOL section 6 makes any such bucket a stop condition for everything: something is
    billing outside the benchmark's jobs (a stuck or pre-started worker, a forgotten endpoint).
    (v0.5) The charge is gpuAmount [L12] (v0.4 used totalAmount): disk charges post while an
    endpoint merely exists and are reported apart, never alarmed on.

    records: /v2/billing/serverless records (or the whole response), read per benchmark endpoint;
    never pass production endpoints' records, which bill all day.
    job_windows: (start_wall, end_wall) pairs, one per job (and each endpoint's lifecycle window
    [AD19], from driver.job_windows); an end of None means still open. Either one list for every
    record, or a mapping from endpoint id to such a list, in which case an endpoint with no entry
    has no jobs. slack_s widens each window on both sides; the default is the slack reconcile uses
    for a charge that posts after a session ends (constants.BILLING_ATTRIBUTION_SLACK_S).

    Returns [{"endpoint_id", "start", "end", "amount_usd"}] in time order, with ISO-8601 UTC
    times and the GPU charge. An empty list means no alarm.
    """
    slack = _number("slack_s", slack_s, minimum=0.0)
    alarms = []
    for record in _bill_rows(records):
        endpoint_id, start, end, charge = _bucket(record)
        if charge <= 0:
            continue
        windows = _windows_for(job_windows, endpoint_id)
        if any(w_start - slack < end and w_end + slack > start for w_start, w_end in windows):
            continue
        alarms.append(
            {"endpoint_id": endpoint_id, "start": utc_iso(start), "end": utc_iso(end), "amount_usd": charge}
        )
    return sorted(alarms, key=lambda alarm: (alarm["start"], str(alarm["endpoint_id"])))

"""Load and validate the public experiment plan and the owner's private configuration.

Why so strict: the plan decides what a run does and spends, and the private file holds the
deny-list of production endpoints. A typo must stop the driver with a clear message instead of
falling back to a default, so unknown keys are errors and every value is type-checked.

This module also derives the values that must be computed one way everywhere: the approval
document and token for one run (written by `plan`, read by `run`), run ids and endpoint tags
(ARCHITECTURE.md "Approval document" and "Run ids and names").

Error messages name the file and the key. They never echo private values.

Standard library only (tomllib), like every module in the process that holds API keys, plus
s2zbench.constants (itself standard library only) for the code ceilings the plan may not exceed.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import random
import re
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

from s2zbench import constants


class ConfigError(ValueError):
    """A config file is missing, malformed or inconsistent with the plan."""


# ---- schema constants ------------------------------------------------------------------------

PROMPT_COUNT = 12
PROMPTS_PER_EPISODE = 4  # episode k uses prompts 4k..4k+3 (mod 12): PROTOCOL section 4
FLASHBOOT_MODES = ("OFF", "FLASHBOOT")  # PRIORITY_FLASHBOOT is not part of the protocol
# The lowest CUDA floor each image convention can run on (torch cu124 / cu128 builds).
CUDA_FLOOR = {"v2-nvidia": (12, 4), "v3-venv": (12, 8)}
TIMEOUT_MS_RANGE = (60_000, 1_800_000)
IDLE_TIMEOUT_S_RANGE = (1, 3600)  # RunPod's accepted range for workers.idleTimeout
MAX_SEED = 2**32 - 1  # production accepts seeds 0..2^32-1
ROLE_START, ROLE_WARM, ROLE_NOOP = "start", "warm", "noop"
MIN_SALT_CHARS = 16
SALT_ID_PLACEHOLDER = "SALT-ID-FROM-init-private"
SALT_VALUE_PLACEHOLDER = "SALT-VALUE-FROM-init-private"
INIT_PRIVATE_COMMAND = "uv run python -m s2zbench.driver init-private"
# v2: each model carries its pre-registered bounds. v3 (v0.5): the global settings carry
# prestage_s, bill_initializing and poll_workers_slow_jitter_s, and an arm may be in the hold form.
CANONICAL_FORMAT = "s2zb.plan.v3"
# The approval document [H3, ST3, AD67]: exactly these keys, in this order (ARCHITECTURE "Approval
# document"). The third addendum added cannot_run without changing the format string [AD80].
APPROVAL_FORMAT = "s2zb.approval.v3"
APPROVAL_KEYS = (
    "format", "plan", "model", "image_ref", "account", "protocol_sha256", "handler_sha256", "attempt",
    "code_sha256", "commit", "freeze", "cannot_run",
)
# The confirmatory freeze an E2-E4 document binds (gates.git_provenance builds it) [ST3].
FREEZE_KEYS = ("tag", "tag_commit", "protocol_sha256", "tag_code_sha256", "tag_code_files")
SIMULATE_COMMIT = "simulate"  # the commit a simulated run binds (simulate runs no git)
APPROVALS_DIR = "approvals"  # <data>/state/approvals/<token>.json
APPROVAL_TOKEN_CHARS = 12
ENDPOINT_TAG_CHARS = 6
RUN_ID_TIME_FORMAT = "%Y%m%dT%H%M%SZ"  # run id = <arm lowercase>-<model>-<this, in UTC>
# Pre-registered per-model bounds in seconds (PROTOCOL section 4). The worst cases feed the
# projections and the per-submit spend check; the expected values are descriptive only.
BOUND_KEYS = ("start_max_s", "run_max_s", "expected_start_s", "expected_run_s")
# v0.5 [global] keys that take a default when absent (ARCHITECTURE "Config"). The defaults are
# values in force like any other: canonical_plan_json carries them, so a token binds them whether
# or not the plan file spells them out.
DEFAULT_PRESTAGE_S = 900.0  # [ST8] episode 0 waits max(its scheduled gap, this) after verification
DEFAULT_BILL_INITIALIZING = True  # [S2] the strict default: an up INITIALIZING row is possibly billing
DEFAULT_SLOW_JITTER_S = 10.0  # [AD61, AD80] slow worker polls 20 s to 40 s apart around the 30 s mean
# [ST1] The calibration arm's hold form: create, verify, hold hold_s seconds without a job, tear
# down. Exactly these keys, every one required; it has no episodes.
HOLD_FORM_KEYS = ("title", "models", "gpu", "flashboot", "idle_timeout_s", "cap_usd", "hold_s")

_PATH_PART = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
IMAGE_REF_RE = re.compile(
    r"(?P<registry>[a-z0-9-]+(?:\.[a-z0-9-]+)+(?::\d{1,5})?)"
    rf"/(?P<namespace>{_PATH_PART})/(?P<repo>{_PATH_PART})"
    r":(?P<tag>[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})"
    r"@(?P<digest>sha256:[0-9a-f]{64})"
)
NAMESPACE_RE = re.compile(_PATH_PART)
HF_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
ARM_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{0,15}")  # no '-': endpoint names stay parseable
MODEL_KEY_RE = re.compile(r"[a-z][a-z0-9-]{0,31}")
LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")  # GPU names and account labels
ENDPOINT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
SALT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,63}")
CUDA_RE = re.compile(r"(\d{1,2})\.(\d{1,2})")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
UTC_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")  # a git commit id as gates.read_head_commit returns it
TOKEN_RE = re.compile(rf"[0-9a-f]{{{APPROVAL_TOKEN_CHARS}}}")
_NO_CONTROL_RE = re.compile(r"[^\x00-\x1f\x7f]+")

# Words that put a person in a prompt. The prompts must depict no people (PROTOCOL section 4).
PEOPLE_WORDS = frozenset(
    "person persons people human humans man men woman women child children kid kids boy boys "
    "girl girls baby babies toddler teen teenager adult adults lady ladies gentleman gentlemen "
    "couple family crowd portrait face faces selfie figure figures silhouette body nude naked "
    "hand hands".split()
)

_PLAN_KEYS = frozenset({"global", "gpus", "models", "arms"})
_GLOBAL_KEYS = frozenset(
    {
        "cap_usd", "poll_status_s", "poll_workers_fast_s", "poll_workers_slow_s", "fast_window_s",
        "gap_tolerance_s", "capacity_censor_s", "max_consecutive_failures", "unhealthy_stop_s",
        "scale_down_stop_s", "projection_margin", "noop_max_s", "job_ttl_margin_s", "max_api_sleep_s", "teardown_drain_s",
        "management_floor_fraction", "prompt_seed_base", "prompts",
        # v0.5, each with a default when absent
        "prestage_s", "bill_initializing", "poll_workers_slow_jitter_s",
    }
)
_GPU_KEYS = frozenset({"pools", "excluded_types"})
_MODEL_KEYS = frozenset(
    {"model_id", "convention", "min_cuda", "timeout_ms", "disk_gb", "needs_registry", *BOUND_KEYS}
)
_LEVEL_KEYS = ("gap_levels_s", "episodes_per_level", "order_seed")
# The episodic form (every arm but the calibration arm). v0.5 removed long_gap_s [ST7]: E3's
# optional 13th episode could have been switched on after seeing data, so the key is now refused
# as an unknown key like any other.
_ARM_KEYS = frozenset(
    {"title", "models", "gpu", "flashboot", "idle_timeout_s", "cap_usd", "gaps_s", *_LEVEL_KEYS,
     "warm_per_episode", "noop_jobs"}
)
_HOLD_ARM_KEYS = frozenset(HOLD_FORM_KEYS)
_PRIVATE_KEYS = frozenset({"tos", "salt", "accounts", "images", "tools"})
_ACCOUNT_KEYS = frozenset(
    {"keychain_service", "keychain_account", "production_endpoint_ids", "docker_namespace", "registry",
     "production_reserve_usd", "production_spend_usd_per_h"}
)
_TOOLS_KEYS = frozenset({"python310"})
# [standing] of config/standing-approval.toml [AD162]: exactly these keys, every one required.
_STANDING_KEYS = frozenset({"approved_at", "expires_at", "arms", "cap_usd", "operator"})


# ---- the plan ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Global:
    """[global]: caps, polling cadence, stop thresholds, the spend-projection and API-pacing
    settings, the 12 shared prompts and (v0.5) the pre-stage wait, bill_initializing and the
    slow-poll jitter. All of it enters the approval token, defaults included."""

    cap_usd: float
    poll_status_s: float
    poll_workers_fast_s: float
    poll_workers_slow_s: float
    fast_window_s: float
    gap_tolerance_s: float
    capacity_censor_s: float
    max_consecutive_failures: int
    unhealthy_stop_s: float
    # PROTOCOL 6 scale-down rule: a worker still confirmed awake with no job open longer than the
    # idle timeout + IDLE_TOLERANCE_S + this after the endpoint went idle stops the run (it bills
    # the whole gap, and the run no longer measures a start regime); so does a steady-IDLE stretch
    # longer than this.
    scale_down_stop_s: float
    projection_margin: float  # multiplies projected worst cases and per-job worst cases (>= 1)
    noop_max_s: float  # pre-registered worst case of one no-op job
    job_ttl_margin_s: float  # job policy.ttl = capacity_censor_s + timeout_ms/1000 + this
    max_api_sleep_s: float  # the API client's max_sleep_s: a longer wait raises Throttled
    teardown_drain_s: float  # teardown's wait for workers to stop before the DELETE
    management_floor_fraction: float  # the API client's floor_fraction (0 < value < 1)
    prompt_seed_base: int
    prompts: tuple[str, ...]
    # v0.5. Each key takes its default when absent, so the dataclass defaults are the same values.
    # Episode 0 waits max(its scheduled gap, prestage_s) after verification, so that the image
    # pre-pull after creation (5.5-14 min in the owner's records) stays out of the measured
    # starts [ST8]. A number >= 0.
    prestage_s: float = DEFAULT_PRESTAGE_S
    # Whether an up row listed INITIALIZING is possibly billing [S2]. True is the strict default;
    # the E0 and E1 bills decide its value for E2-E4 at the confirmatory freeze.
    bill_initializing: bool = DEFAULT_BILL_INITIALIZING
    # Each slow worker-poll interval is drawn from U(poll_workers_slow_s - this,
    # poll_workers_slow_s + this), so the slow cadence cannot lock onto a periodic flap of parked
    # rows [AD61]. 0 <= value < poll_workers_slow_s, so every interval stays positive.
    poll_workers_slow_jitter_s: float = DEFAULT_SLOW_JITTER_S


@dataclass(frozen=True)
class Gpu:
    """[gpus.<name>]: serverless pools and the exact catalog type ids subtracted from them."""

    name: str
    pools: tuple[str, ...]
    excluded_types: tuple[str, ...]


@dataclass(frozen=True)
class Model:
    """[models.<key>]: what the production image expects (MODEL_ID, launch convention, CUDA), and
    the model's pre-registered bounds in seconds.

    start_max_s and run_max_s are plausible worst cases: run projections and the per-submit
    spend check use them, never the billing model under test. expected_start_s and
    expected_run_s are descriptive only (the expected-spend line of `plan`). All four enter the
    approval token through canonical_plan_json."""

    key: str
    model_id: str
    convention: str
    min_cuda: str
    timeout_ms: int
    start_max_s: float
    run_max_s: float
    expected_start_s: float
    expected_run_s: float
    disk_gb: int = 80
    needs_registry: bool = False


@dataclass(frozen=True)
class Arm:
    """[arms.<id>]: one arm, in one of two forms.

    The hold form (the calibration arm, constants.CALIBRATION_ARM, only) sets `hold_s`: the run
    creates and verifies an endpoint, holds it that long without a job, and tears it down [ST1].
    It has no episodes, so `warm_per_episode` and `noop_jobs` are 0 and no gap form is set.

    The episodic form (every other arm) leaves `hold_s` None and sets exactly one gap form:
    `gaps_s`, or the three fields `gap_levels_s`, `episodes_per_level` and `order_seed` (a seeded
    shuffle). v0.5 has no long-gap episode [ST7]."""

    id: str
    title: str
    models: tuple[str, ...]
    gpu: str
    flashboot: str
    idle_timeout_s: int
    cap_usd: float
    warm_per_episode: int
    noop_jobs: int
    gaps_s: tuple[float, ...] | None = None
    gap_levels_s: tuple[float, ...] | None = None
    episodes_per_level: int | None = None
    order_seed: int | None = None
    hold_s: float | None = None

    def settings(self) -> dict[str, Any]:
        """A JSON-ready copy, for the run_start event and the canonical plan JSON."""
        return _jsonable(self)


@dataclass(frozen=True)
class Plan:
    """The whole validated plan. `sha256` is the hash of the file's bytes ("" if built in memory).
    The [global] table is `global_` because `global` is a Python keyword."""

    global_: Global
    gpus: dict[str, Gpu]
    models: dict[str, Model]
    arms: dict[str, Arm]
    sha256: str = ""


@dataclass(frozen=True)
class Episode:
    """One start job then warm jobs, submitted `gap_s` after the previous episode's last job ended.

    Episode 0 has no previous job: its gap is the wait after the endpoint was verified, at least
    the plan's prestage_s [ST8], so its start can never be a resume (analysis reports it apart
    from the regime shares).

    `roles`, `prompt_idx` and `seeds` are parallel lists, one entry per job. A no-op job has no
    prompt, so its `prompt_idx` and `seed` are None (never an index that could pick a prompt)."""

    episode: int
    gap_s: float
    roles: list[str]
    prompt_idx: list[int | None]
    seeds: list[int | None]


# ---- the private configuration -----------------------------------------------------------------


@dataclass(frozen=True)
class Tos:
    """[tos]: the day the owner finished reading RunPod's Terms of Service, or None until then."""

    read_on: str | None

    @property
    def recorded(self) -> bool:
        """True once the owner has entered a date; `run` refuses before that."""
        return self.read_on is not None


@dataclass(frozen=True)
class Salt:
    """[salt]: `value` keys the public pseudonyms and stays out of reprs and logs; only `id` goes
    to workers."""

    id: str
    value: str = field(repr=False)


@dataclass(frozen=True)
class Account:
    """[accounts.<label>]: where the key lives, which endpoints must never be touched, and
    (v0.5) production's money on the account.

    `production_reserve_usd` [L9] is preflight's reserve: balance - projected worst case - drain
    reserve must stay at least this. `production_spend_usd_per_h` [AD14] is production's own
    spending allowance per hour, used only by the balance-drop rule. Both are required to spend
    but not to load: an account without one loads with None (offline commands and tests still
    work), and preflight's reserve check (gates.reserve_problem) refuses it, so no run starts on
    that account."""

    label: str
    keychain_service: str
    keychain_account: str
    production_endpoint_ids: tuple[str, ...]
    docker_namespace: str
    registry: dict[str, str] = field(default_factory=dict)
    production_reserve_usd: float | None = None
    production_spend_usd_per_h: float | None = None


@dataclass(frozen=True)
class Image:
    """[images.<model>]: the production image pinned by digest, and the account that runs it."""

    model: str
    ref: str
    account: str

    @property
    def digest(self) -> str:
        """The "sha256:<64 hex>" part of the ref."""
        return self._parts()["digest"]

    @property
    def namespace(self) -> str:
        return self._parts()["namespace"]

    def _parts(self) -> dict[str, str]:
        match = IMAGE_REF_RE.fullmatch(self.ref)
        if match is None:
            raise ConfigError(f"images.{self.model}.ref is not a digest-pinned image reference")
        return match.groupdict()


@dataclass(frozen=True)
class Tools:
    """[tools] (optional, v0.5): local programs the offline gates run.

    `python310` is the absolute path of the CPython 3.10 interpreter for plan's 3.10 gate [H5].
    None means plan searches the uv-managed interpreters itself (payload.find_python310). Config
    only checks the form of the path: whether the file exists and runs CPython 3.10 is checked
    when plan uses it, so loading the private file never runs or inspects a program."""

    python310: str | None = None


@dataclass(frozen=True)
class Private:
    """The validated private file. Images may be partial: a model without one cannot be run.
    `tools` is empty (every field None) when the file has no [tools] table."""

    tos: Tos
    salt: Salt
    accounts: dict[str, Account]
    images: dict[str, Image] = field(default_factory=dict)
    tools: Tools = field(default_factory=Tools)

    @property
    def production_ids(self) -> frozenset[str]:
        """Every account's protected endpoint ids merged: the Guard's deny-list on every run.

        Never pass this as one account's own ids. The account guard must tell the run's own
        account apart from the others (a foreign id in view means the key belongs to another
        account), so it reads `accounts[label].production_endpoint_ids` itself."""
        return frozenset(i for a in self.accounts.values() for i in a.production_endpoint_ids)


@dataclass(frozen=True)
class StandingApproval:
    """config/standing-approval.toml [AD162]: the owner's one approval for many runs, which `run
    --standing` checks in place of the typed confirmation (gates.standing_problem).

    It covers run starts of `arms` from `approved_at` up to, not including, `expires_at` (Unix times
    here, UTC times in the file), while the plan's global cap is at most `cap_usd`: the ledger then
    holds all spend to that amount. `operator` says who starts the runs, in words that may be
    published. `sha256` is the file's own; run_start records it."""

    approved_at: float
    expires_at: float
    arms: tuple[str, ...]
    cap_usd: float
    operator: str
    sha256: str = ""


# ---- typed table reader ------------------------------------------------------------------------

_MISSING: Any = object()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class _Table:
    """One TOML table: rejects unknown keys up front, then reads typed values with clear errors."""

    def __init__(self, data: Any, where: str, allowed: frozenset[str]) -> None:
        if not isinstance(data, dict):
            raise ConfigError(f"{where}: must be a table")
        unknown = sorted(str(k) for k in data if k not in allowed)
        if unknown:
            raise ConfigError(
                f"{where}: unknown key(s) {', '.join(unknown)} (allowed: {', '.join(sorted(allowed))})"
            )
        self.data = data
        self.where = where

    def fail(self, key: str, problem: str) -> ConfigError:
        return ConfigError(f"{self.where}.{key}: {problem}")

    def has(self, key: str) -> bool:
        return key in self.data

    def raw(self, key: str, default: Any = _MISSING) -> Any:
        if key in self.data:
            return self.data[key]
        if default is _MISSING:
            raise self.fail(key, "is required")
        return default

    def string(self, key: str, *, pattern: re.Pattern[str] | None = None, hint: str = "") -> str:
        value = self.raw(key)
        if not isinstance(value, str) or not value.strip() or not _NO_CONTROL_RE.fullmatch(value):
            raise self.fail(key, "must be a non-empty string without control characters")
        if pattern is not None and not pattern.fullmatch(value):
            raise self.fail(key, "has an invalid format" + (f"; expected {hint}" if hint else ""))
        return value

    def integer(self, key: str, *, lo: int | None = None, hi: int | None = None, default: Any = _MISSING) -> int:
        value = self.raw(key, default)
        if not _is_int(value):
            raise self.fail(key, "must be an integer")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise self.fail(key, f"must be {_bounds(lo, hi)}, not {value}")
        return value

    def number(
        self, key: str, *, lo: float = 0.0, positive: bool = False, default: Any = _MISSING, echo: bool = True
    ) -> float:
        """A finite int or float (never a bool) at least `lo` (above 0 with `positive`). Pass
        echo=False for private values: the message then names the rule without the value."""
        value = self.raw(key, default)
        if not _is_number(value):
            raise self.fail(key, "must be a number")
        if value < lo or (positive and value <= 0):
            rule = f"must be {'> 0' if positive else f'>= {lo:g}'}"
            raise self.fail(key, f"{rule}, not {value}" if echo else rule)
        return float(value)

    def optional_number(self, key: str, *, lo: float = 0.0, echo: bool = True) -> float | None:
        """None when the key is absent (TOML has no null, so absence is the only way to leave a
        value unset); otherwise number()'s checks."""
        return self.number(key, lo=lo, echo=echo) if self.has(key) else None

    def boolean(self, key: str, *, default: Any = _MISSING) -> bool:
        value = self.raw(key, default)
        if not isinstance(value, bool):
            raise self.fail(key, "must be true or false")
        return value

    def strings(self, key: str, *, allow_empty: bool = False, pattern: re.Pattern[str] | None = None) -> tuple[str, ...]:
        value = self.raw(key)
        if not isinstance(value, list) or (not value and not allow_empty):
            raise self.fail(key, "must be a non-empty list of strings" if not allow_empty else "must be a list of strings")
        for item in value:
            if not isinstance(item, str) or not item.strip() or not _NO_CONTROL_RE.fullmatch(item):
                raise self.fail(key, "must hold only non-empty strings without control characters")
            if pattern is not None and not pattern.fullmatch(item):
                raise self.fail(key, "holds an entry with an invalid format")
        if len(set(value)) != len(value):
            raise self.fail(key, "must not repeat an entry")
        return tuple(value)

    def numbers(self, key: str, *, positive: bool = False, unique: bool = False) -> tuple[float, ...]:
        value = self.raw(key)
        if not isinstance(value, list) or not value or not all(_is_number(v) for v in value):
            raise self.fail(key, "must be a non-empty list of numbers")
        if any(v < 0 or (positive and v == 0) for v in value):
            raise self.fail(key, "must hold only " + ("positive" if positive else "non-negative") + " numbers")
        if unique and len(set(value)) != len(value):
            raise self.fail(key, "must not repeat a value")
        return tuple(float(v) for v in value)


def _bounds(lo: int | None, hi: int | None) -> str:
    if lo is not None and hi is not None:
        return f"between {lo} and {hi}"
    return f">= {lo}" if lo is not None else f"<= {hi}"


def _subtables(raw: Mapping[str, Any], key: str, source: str, *, required: bool = True) -> dict[str, Any]:
    """A table of named tables, such as [arms.E1], [arms.E2]."""
    value = raw.get(key)
    if value is None:
        if required:
            raise ConfigError(f"{source}: missing [{key}.<name>] tables")
        return {}
    if not isinstance(value, dict) or not all(isinstance(v, dict) for v in value.values()):
        raise ConfigError(f"{source}: [{key}] must hold only [{key}.<name>] tables")
    if required and not value:
        raise ConfigError(f"{source}: needs at least one [{key}.<name>] table")
    return value


def _section(raw: Mapping[str, Any], key: str, source: str) -> Any:
    if key not in raw:
        raise ConfigError(f"{source}: missing [{key}] table")
    return raw[key]


def _check_top_keys(raw: Any, allowed: frozenset[str], source: str) -> None:
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: must be a TOML document")
    unknown = sorted(str(k) for k in raw if k not in allowed)
    if unknown:
        raise ConfigError(f"{source}: unknown table(s) {', '.join(unknown)} (allowed: {', '.join(sorted(allowed))})")


def _read_toml(path: str | Path, missing_hint: str = "") -> tuple[dict[str, Any], bytes, str]:
    """Return (document, file bytes, file name). Messages use the file name, not the full path,
    so they never carry a home-directory path into logs."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except FileNotFoundError:
        raise ConfigError(f"{p.name}: file not found{missing_hint}") from None
    try:
        return tomllib.loads(data.decode("utf-8")), data, p.name
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{p.name}: not valid TOML ({exc})") from None


# ---- plan parsing ------------------------------------------------------------------------------


def load_plan(path: str | Path) -> Plan:
    """Load and validate config/plan.toml."""
    raw, data, name = _read_toml(path)
    return plan_from_dict(raw, source=name, sha256=hashlib.sha256(data).hexdigest())


def plan_sha256(plan_path: str | Path) -> str:
    """SHA-256 of the plan file's bytes, recorded in run_start so a run names its exact plan."""
    return hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()


def plan_from_dict(raw: Any, *, source: str = "plan.toml", sha256: str = "") -> Plan:
    """Validate an already-parsed plan document (load_plan's core; handy in tests)."""
    _check_top_keys(raw, _PLAN_KEYS, source)
    global_ = _parse_global(_section(raw, "global", source), f"{source}: global")
    gpus = {n: _parse_gpu(n, d, f"{source}: gpus.{n}") for n, d in _subtables(raw, "gpus", source).items()}
    models = {k: _parse_model(k, d, f"{source}: models.{k}") for k, d in _subtables(raw, "models", source).items()}
    arms = {
        a: _parse_arm(a, d, f"{source}: arms.{a}", gpus=gpus, models=models, global_cap=global_.cap_usd)
        for a, d in _subtables(raw, "arms", source).items()
    }
    lowered = [a.lower() for a in arms]
    if len(set(lowered)) != len(lowered):
        raise ConfigError(f"{source}: arm ids must differ in more than letter case (endpoint names are lowercase)")
    return Plan(global_=global_, gpus=gpus, models=models, arms=arms, sha256=sha256)


def _parse_global(data: Any, where: str) -> Global:
    t = _Table(data, where, _GLOBAL_KEYS)
    prompts = t.strings("prompts")
    if len(prompts) != PROMPT_COUNT:
        raise t.fail("prompts", f"must hold exactly {PROMPT_COUNT} prompts, not {len(prompts)}")
    for i, prompt in enumerate(prompts):
        if len(prompt) > 500:
            raise t.fail("prompts", f"prompt {i} is longer than 500 characters")
        people = sorted(set(re.findall(r"[a-z]+", prompt.lower())) & PEOPLE_WORDS)
        if people:
            raise t.fail("prompts", f"prompt {i} mentions {', '.join(people)}; prompts must depict no people")
    fast, slow = t.number("poll_workers_fast_s", positive=True), t.number("poll_workers_slow_s", positive=True)
    if fast > slow:
        raise t.fail("poll_workers_fast_s", "must not exceed poll_workers_slow_s")
    floor_fraction = t.number("management_floor_fraction", positive=True)
    if floor_fraction >= 1:
        raise t.fail("management_floor_fraction", f"must be below 1 (a share of each window), not {floor_fraction:g}")
    return Global(
        cap_usd=_global_cap(t),
        poll_status_s=t.number("poll_status_s", positive=True),
        poll_workers_fast_s=fast,
        poll_workers_slow_s=slow,
        fast_window_s=t.number("fast_window_s"),
        gap_tolerance_s=t.number("gap_tolerance_s"),
        capacity_censor_s=t.number("capacity_censor_s", positive=True),
        max_consecutive_failures=t.integer("max_consecutive_failures", lo=1),
        unhealthy_stop_s=t.number("unhealthy_stop_s", positive=True),
        scale_down_stop_s=t.number("scale_down_stop_s", positive=True),
        # A margin below 1 would shrink the worst case it is meant to pad.
        projection_margin=t.number("projection_margin", lo=1.0),
        noop_max_s=t.number("noop_max_s", positive=True),
        job_ttl_margin_s=t.number("job_ttl_margin_s", positive=True),
        max_api_sleep_s=t.number("max_api_sleep_s", positive=True),
        teardown_drain_s=t.number("teardown_drain_s", positive=True),
        management_floor_fraction=floor_fraction,
        prompt_seed_base=t.integer("prompt_seed_base", lo=0, hi=MAX_SEED - (PROMPT_COUNT - 1)),
        prompts=prompts,
        prestage_s=t.number("prestage_s", default=DEFAULT_PRESTAGE_S),
        bill_initializing=t.boolean("bill_initializing", default=DEFAULT_BILL_INITIALIZING),
        poll_workers_slow_jitter_s=_slow_jitter(t, slow),
    )


def _global_cap(t: _Table) -> float:
    """[global].cap_usd, at most the code ceiling constants.GLOBAL_CAP_USD [ST6]: the plan file may
    lower the global cap, never raise it, because the approval covers the plan the owner read and
    the ceiling is the budget PROTOCOL pre-registers."""
    cap = t.number("cap_usd", positive=True)
    if cap > constants.GLOBAL_CAP_USD:
        raise t.fail(
            "cap_usd",
            f"{cap:g} exceeds the code ceiling constants.GLOBAL_CAP_USD = {constants.GLOBAL_CAP_USD:g} "
            "(the plan may lower the cap, never raise it)",
        )
    return cap


def _slow_jitter(t: _Table, slow: float) -> float:
    """[AD61, AD80] poll_workers_slow_jitter_s: 10.0 when the key is absent. Each slow interval is
    drawn from [slow - jitter, slow + jitter], so a jitter below 0 or at the mean or above is
    refused: every interval must stay positive. The default is checked like an explicit value, so
    a plan with a short mean must set the jitter itself."""
    jitter = t.number("poll_workers_slow_jitter_s", default=DEFAULT_SLOW_JITTER_S)
    if jitter >= slow:
        absent = "" if t.has("poll_workers_slow_jitter_s") else " (the default, used because the key is absent)"
        raise t.fail("poll_workers_slow_jitter_s", f"must be below poll_workers_slow_s ({slow:g}), not {jitter:g}{absent}")
    return jitter


def _parse_gpu(name: str, data: Any, where: str) -> Gpu:
    if not LABEL_RE.fullmatch(name):
        raise ConfigError(f"{where}: GPU names use letters, digits, '-' and '_' only")
    t = _Table(data, where, _GPU_KEYS)
    return Gpu(name=name, pools=t.strings("pools"), excluded_types=t.strings("excluded_types", allow_empty=True))


def _parse_model(key: str, data: Any, where: str) -> Model:
    if not MODEL_KEY_RE.fullmatch(key):
        raise ConfigError(f"{where}: model keys use lowercase letters, digits and '-' (they go into endpoint names)")
    t = _Table(data, where, _MODEL_KEYS)
    convention = t.string("convention")
    if convention not in CUDA_FLOOR:
        raise t.fail("convention", f"must be one of {', '.join(CUDA_FLOOR)}, not {convention!r}")
    min_cuda = t.string("min_cuda", pattern=CUDA_RE, hint='"major.minor", such as "12.8"')
    floor = CUDA_FLOOR[convention]
    major, minor = (int(p) for p in min_cuda.split("."))
    if (major, minor) < floor:
        raise t.fail("min_cuda", f"must be at least {floor[0]}.{floor[1]} for {convention} images")
    lo, hi = TIMEOUT_MS_RANGE
    return Model(
        key=key,
        model_id=t.string("model_id", pattern=HF_REPO_RE, hint="a Hugging Face repo id such as org/name"),
        convention=convention,
        min_cuda=min_cuda,
        timeout_ms=t.integer("timeout_ms", lo=lo, hi=hi),
        disk_gb=t.integer("disk_gb", lo=1, default=80),
        needs_registry=t.boolean("needs_registry", default=False),
        **_parse_bounds(t),
    )


def _parse_bounds(t: _Table) -> dict[str, float]:
    """The four pre-registered bounds: required, positive, and each worst case at least its
    expected value (a worst case below the expected value would let the spend guard admit jobs
    that are likely to overrun it)."""
    bounds = {key: t.number(key, positive=True) for key in BOUND_KEYS}
    for worst, expected in (("start_max_s", "expected_start_s"), ("run_max_s", "expected_run_s")):
        if bounds[worst] < bounds[expected]:
            raise t.fail(worst, f"must be at least {expected} ({bounds[expected]:g}), not {bounds[worst]:g}")
    return bounds


def _parse_arm(
    arm_id: str, data: Any, where: str, *, gpus: Mapping[str, Gpu], models: Mapping[str, Model], global_cap: float
) -> Arm:
    """One arm. Its id must be a key of constants.ARM_CAPS_USD, so every arm has a code ceiling
    for its cap [ST6]. The calibration arm takes the hold form [ST1]; every other arm the
    episodic form, which refuses hold_s."""
    if not ARM_ID_RE.fullmatch(arm_id):
        raise ConfigError(f"{where}: arm ids are a letter then letters or digits (they go into endpoint names)")
    if arm_id not in constants.ARM_CAPS_USD:
        raise ConfigError(
            f"{where}: unknown arm id; the arms are the keys of constants.ARM_CAPS_USD "
            f"({', '.join(constants.ARM_CAPS_USD)}), each with its cap ceiling"
        )
    shared = {"gpus": gpus, "models": models, "global_cap": global_cap}
    if arm_id == constants.CALIBRATION_ARM:
        return _parse_hold_arm(arm_id, data, where, **shared)
    if isinstance(data, dict) and "hold_s" in data:
        raise ConfigError(
            f"{where}.hold_s: only {constants.CALIBRATION_ARM}, the calibration arm, uses the hold form; "
            f"{arm_id} runs episodes"
        )
    t = _Table(data, where, _ARM_KEYS)
    return Arm(
        **_arm_common(arm_id, t, **shared),
        # Four prompts per episode, so at most 1 start + 3 warm jobs (burst sizes 1-4).
        warm_per_episode=t.integer("warm_per_episode", lo=0, hi=PROMPTS_PER_EPISODE - 1),
        noop_jobs=t.integer("noop_jobs", lo=0),
        **_parse_gaps(t),
    )


def _parse_hold_arm(
    arm_id: str, data: Any, where: str, *, gpus: Mapping[str, Gpu], models: Mapping[str, Model], global_cap: float
) -> Arm:
    """[ST1] The hold form: exactly HOLD_FORM_KEYS, each required, hold_s > 0. It has no episodes,
    so warm_per_episode and noop_jobs are 0 and an episode key is refused by name, not dropped:
    a hold that silently ignored a schedule would run something other than the plan says."""
    if isinstance(data, dict):
        unknown = sorted(str(k) for k in data if k not in _HOLD_ARM_KEYS)
        if unknown:
            raise ConfigError(
                f"{where}: {arm_id} uses the hold form (no episodes), with exactly {', '.join(HOLD_FORM_KEYS)}; "
                f"unknown key(s) {', '.join(unknown)}"
            )
    t = _Table(data, where, _HOLD_ARM_KEYS)
    if not t.has("hold_s"):
        raise t.fail("hold_s", f"is required: {arm_id} uses the hold form")
    return Arm(
        **_arm_common(arm_id, t, gpus=gpus, models=models, global_cap=global_cap),
        warm_per_episode=0,
        noop_jobs=0,
        hold_s=t.number("hold_s", positive=True),
    )


def _arm_common(
    arm_id: str, t: _Table, *, gpus: Mapping[str, Gpu], models: Mapping[str, Model], global_cap: float
) -> dict[str, Any]:
    """The keys both arm forms share, as Arm keyword arguments. cap_usd is the arm's total across
    all its model runs: at most the global cap and at most the arm's code ceiling,
    constants.ARM_CAPS_USD[arm_id] [ST6, AD15], so the plan file can lower a cap, never raise it."""
    model_keys = t.strings("models")
    unknown = [m for m in model_keys if m not in models]
    if unknown:
        raise t.fail("models", f"unknown model(s) {', '.join(unknown)}; the plan defines {', '.join(models)}")
    gpu = t.string("gpu")
    if gpu not in gpus:
        raise t.fail("gpu", f"unknown GPU {gpu!r}; the plan defines {', '.join(gpus)}")
    flashboot = t.string("flashboot")
    if flashboot not in FLASHBOOT_MODES:
        raise t.fail("flashboot", f"must be OFF or FLASHBOOT, not {flashboot!r}")
    cap = t.number("cap_usd", positive=True)
    if cap > global_cap:
        raise t.fail("cap_usd", f"{cap:g} exceeds the global cap {global_cap:g}")
    ceiling = constants.ARM_CAPS_USD[arm_id]
    if cap > ceiling:
        raise t.fail(
            "cap_usd",
            f"{cap:g} exceeds the code ceiling constants.ARM_CAPS_USD[{arm_id!r}] = {ceiling:g} "
            "(the plan may lower a cap, never raise it)",
        )
    return {
        "id": arm_id,
        "title": t.string("title"),
        "models": model_keys,
        "gpu": gpu,
        "flashboot": flashboot,
        "idle_timeout_s": t.integer("idle_timeout_s", lo=IDLE_TIMEOUT_S_RANGE[0], hi=IDLE_TIMEOUT_S_RANGE[1]),
        "cap_usd": cap,
    }


def _parse_gaps(t: _Table) -> dict[str, Any]:
    """Exactly one gap form: an explicit list, or all three seeded-shuffle fields."""
    present = [k for k in _LEVEL_KEYS if t.has(k)]
    if t.has("gaps_s"):
        if present:
            raise t.fail("gaps_s", f"use either gaps_s or {' + '.join(_LEVEL_KEYS)}, not both")
        return {"gaps_s": t.numbers("gaps_s")}
    if not present:
        raise ConfigError(f"{t.where}: needs gaps_s, or {' + '.join(_LEVEL_KEYS)}")
    missing = [k for k in _LEVEL_KEYS if k not in present]
    if missing:
        raise t.fail(missing[0], f"is required together with {', '.join(present)}")
    return {
        "gap_levels_s": t.numbers("gap_levels_s", positive=True, unique=True),
        "episodes_per_level": t.integer("episodes_per_level", lo=1),
        "order_seed": t.integer("order_seed"),
    }


# ---- schedule and the canonical plan JSON ----------------------------------------------------------


def resolve_arm(plan: Plan, arm: Arm | str) -> Arm:
    """Accept an Arm or an arm id (exact, else case-insensitive, so `--arm e3` works)."""
    if isinstance(arm, Arm):
        return arm
    if isinstance(arm, str):
        if arm in plan.arms:
            return plan.arms[arm]
        matches = [a for a in plan.arms.values() if a.id.lower() == arm.lower()]
        if len(matches) == 1:
            return matches[0]
    raise ConfigError(f"unknown arm {arm!r}; the plan defines {', '.join(plan.arms)}")


def schedule(arm: Arm | str, plan: Plan) -> list[Episode]:
    """The arm's episodes in run order. Deterministic: the same plan always gives the same list.

    Episode k's job j uses prompt (4k + j) mod 12 with seed prompt_seed_base + prompt index, so
    every arm and endpoint sees the same prompt/seed pairs. Episode 0's gap is max(its scheduled
    gap, prestage_s) [ST8]: the image pre-pull after creation (5.5-14 min in the owner's records)
    must not land in a measured start, and the run waits exactly what this list says (run step
    15), so the rule lives here and the token binds it through the canonical plan JSON. There is
    no long-gap episode [ST7]. The no-op jobs, if any, form the final episode with gap 0 (served
    warm). A hold-form arm submits no job, so its schedule is empty [ST1]."""
    arm = resolve_arm(plan, arm)
    if arm.hold_s is not None:
        return []
    gaps = _episode_gaps(arm)
    gaps[0] = max(gaps[0], plan.global_.prestage_s)
    episodes = [_generate_episode(k, gap, arm, plan.global_) for k, gap in enumerate(gaps)]
    if arm.noop_jobs:
        n = arm.noop_jobs
        episodes.append(Episode(len(episodes), 0.0, [ROLE_NOOP] * n, [None] * n, [None] * n))
    return episodes


def _episode_gaps(arm: Arm) -> list[float]:
    """The explicit list, or each level repeated episodes_per_level times (levels in plan order)
    and then shuffled with random.Random(order_seed), which is stable across Python versions."""
    if arm.gaps_s is not None:
        return [float(g) for g in arm.gaps_s]
    if arm.gap_levels_s is None or arm.episodes_per_level is None or arm.order_seed is None:
        raise ConfigError(f"arm {arm.id} has no gap schedule")
    gaps = [float(level) for level in arm.gap_levels_s for _ in range(arm.episodes_per_level)]
    random.Random(arm.order_seed).shuffle(gaps)
    return gaps


def _generate_episode(k: int, gap: float, arm: Arm, g: Global) -> Episode:
    roles = [ROLE_START] + [ROLE_WARM] * arm.warm_per_episode
    idx = [(PROMPTS_PER_EPISODE * k + j) % len(g.prompts) for j in range(len(roles))]
    return Episode(
        episode=k, gap_s=float(gap), roles=roles, prompt_idx=[*idx], seeds=[g.prompt_seed_base + i for i in idx]
    )


def canonical_plan_json(plan: Plan, arm: Arm | str) -> str:
    """Canonical JSON of everything that shapes one arm's runs, for the approval token.

    It covers the arm (hold form included), the global settings (caps, cadence and slow-poll
    jitter, pre-stage wait, bill_initializing, projection and pacing settings, prompts), the
    arm's GPU, the arm's models with their pre-registered bounds, and the derived schedule (empty
    for the hold form), so a change to any of them, or to the scheduling code, needs a new
    approval. Settings left at their default appear with the value in force.
    Other arms, and models the arm does not run, are left out: editing E4 does not void an
    approval for E1. The file hash is left out too, so comments can change without a new token."""
    arm = resolve_arm(plan, arm)
    doc = {
        "format": CANONICAL_FORMAT,
        "arm": arm.settings(),
        "global": _jsonable(plan.global_),
        "gpu": _jsonable(plan.gpus[arm.gpu]),
        "models": {key: _jsonable(plan.models[key]) for key in arm.models},
        "schedule": [_jsonable(ep) for ep in schedule(arm, plan)],
    }
    return _canonical_json(doc)


def _canonical_json(doc: Any) -> str:
    """Sorted keys, no whitespace, ASCII only, no NaN: the same text on every machine."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _jsonable(obj: Any) -> Any:
    """Dataclasses to dicts and tuples to lists, recursively, for deterministic JSON."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


# ---- approval documents and tokens [H3, ST3, AD67, AD80] ------------------------------------------


def approval_document(
    plan: Plan,
    arm: Arm | str,
    model_key: str,
    private: Private,
    *,
    protocol_sha256: str,
    handler_sha256: str,
    attempt: int,
    code_sha256: str,
    commit: str,
    freeze: Mapping[str, Any] | None,
    cannot_run: Iterable[Any] = (),
) -> dict[str, Any]:
    """The approval document of one run (ARCHITECTURE "Approval document"), keys in APPROVAL_KEYS
    order. `plan` stores it and `run` rebuilds it from the current files and compares.

    Why each part: one token must authorise exactly one run of one model, from one pinned image,
    on one account, under the protocol, handler and code (`code_sha256`, the code fingerprint)
    that will run at one git `commit` ("simulate" in simulations, which run no git). `attempt`
    gives every attempt its own token, so a used token can never authorise a second run. `freeze`
    is None for the pilot arms and, for E2-E4, the confirmatory freeze from gates.git_provenance
    (None only where a caller skips the freeze gate, as simulate does; `run` refuses a real E2-E4
    document without one) [ST3]. `cannot_run` holds the owner's `plan --cannot-run M --reason
    TEXT` statements as (model, reason) pairs (or {"model", "reason"} mappings, the stored form),
    kept in the order given, so the token binds them [AD67, AD80]. Every part is validated here,
    so no malformed document can be hashed into a token."""
    arm = resolve_arm(plan, arm)
    if model_key not in arm.models:
        raise ConfigError(f"arm {arm.id} does not run model {model_key!r}; it runs {', '.join(arm.models)}")
    image = private.images.get(model_key)
    if image is None:
        raise ConfigError(f"private config has no [images.{model_key}], so that model cannot be approved")
    if image.account not in private.accounts:
        raise ConfigError(f"images.{model_key}.account names no [accounts.<label>] table")
    for name, value in (
        ("protocol_sha256", protocol_sha256), ("handler_sha256", handler_sha256), ("code_sha256", code_sha256)
    ):
        if not isinstance(value, str) or not SHA256_HEX_RE.fullmatch(value):
            raise ConfigError(f"{name} must be a SHA-256 in 64 lowercase hex characters")
    if not _is_int(attempt) or attempt < 1:
        raise ConfigError("attempt must be an integer >= 1 (the ledger's attempts for this arm and model, plus 1)")
    if not isinstance(commit, str) or not (commit == SIMULATE_COMMIT or COMMIT_RE.fullmatch(commit)):
        raise ConfigError(f"commit must be a git commit id in 40 lowercase hex characters (or {SIMULATE_COMMIT!r})")
    return {
        "format": APPROVAL_FORMAT,
        "plan": canonical_plan_json(plan, arm),
        "model": model_key,
        "image_ref": image.ref,
        "account": image.account,
        "protocol_sha256": protocol_sha256,
        "handler_sha256": handler_sha256,
        "attempt": attempt,
        "code_sha256": code_sha256,
        "commit": commit,
        "freeze": _freeze_entry(arm, freeze),
        "cannot_run": _cannot_run_entries(arm, model_key, cannot_run),
    }


def _freeze_entry(arm: Arm, freeze: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """[ST3] None for the pilot arms, whose runs need no confirmatory freeze; else None or the
    freeze exactly as gates.git_provenance builds it, copied so later changes to the caller's
    object cannot change a document."""
    if freeze is None:
        return None
    if arm.id in constants.PILOT_ARMS:
        raise ConfigError(f"freeze must be None for {arm.id}: the pilot arms run before the confirmatory freeze")
    if not isinstance(freeze, Mapping) or set(freeze) != set(FREEZE_KEYS):
        raise ConfigError(f"freeze must hold exactly {', '.join(FREEZE_KEYS)}")
    if freeze["tag"] != constants.PROTOCOL_TAG:
        raise ConfigError(f"freeze.tag must be {constants.PROTOCOL_TAG!r}, the confirmatory freeze's tag")
    if not isinstance(freeze["tag_commit"], str) or not COMMIT_RE.fullmatch(freeze["tag_commit"]):
        raise ConfigError("freeze.tag_commit must be a git commit id in 40 lowercase hex characters")
    for key in ("protocol_sha256", "tag_code_sha256"):
        if not isinstance(freeze[key], str) or not SHA256_HEX_RE.fullmatch(freeze[key]):
            raise ConfigError(f"freeze.{key} must be a SHA-256 in 64 lowercase hex characters")
    files = freeze["tag_code_files"]
    if not isinstance(files, Mapping) or not all(
        isinstance(path, str) and path and _NO_CONTROL_RE.fullmatch(path)
        and isinstance(sha, str) and SHA256_HEX_RE.fullmatch(sha)
        for path, sha in files.items()
    ):
        raise ConfigError("freeze.tag_code_files must map relative paths to SHA-256s in 64 lowercase hex characters")
    return {key: (dict(files) if key == "tag_code_files" else freeze[key]) for key in FREEZE_KEYS}


def _cannot_run_entries(arm: Arm, model_key: str, cannot_run: Iterable[Any]) -> list[dict[str, str]]:
    """[AD67, AD80] The owner's statements that a model's first attempt cannot run, as the
    document stores them: [{"model", "reason"}, ...] in the order given. They exist only to let an
    E2-E4 re-attempt go ahead of a model that cannot run (AD48), so a statement for E0 or E1, for
    a model the arm does not run, for the planned model itself, or without a reason of its own is
    refused, as `plan` refuses it. `plan` cannot verify the claim; it prints it, and the token
    binds the exact text."""
    if isinstance(cannot_run, (str, bytes, Mapping)) or not isinstance(cannot_run, Iterable):
        raise ConfigError("cannot_run must be a sequence of (model, reason) pairs")
    entries = [_cannot_run_pair(item, n) for n, item in enumerate(cannot_run, start=1)]
    if entries and arm.id not in constants.CONFIRMATORY_ARMS:
        raise ConfigError(
            f"--cannot-run is refused for {arm.id}: it orders only the E2-E4 re-attempts "
            f"({', '.join(constants.CONFIRMATORY_ARMS)})"
        )
    for n, entry in enumerate(entries, start=1):
        model = entry["model"]
        if model == model_key:
            raise ConfigError(f"cannot-run statement {n} names {model!r}, the model being planned")
        if model not in arm.models:
            raise ConfigError(
                f"cannot-run statement {n} names {model!r}, which arm {arm.id} does not run "
                f"(it runs {', '.join(arm.models)})"
            )
    return entries


def _cannot_run_pair(item: Any, n: int) -> dict[str, str]:
    """One statement: a (model, reason) pair, or the stored {"model", "reason"} form that `run`
    copies from the stored document. The reason is kept exactly as the owner typed it."""
    if isinstance(item, Mapping):
        if set(item) != {"model", "reason"}:
            raise ConfigError(f"cannot-run statement {n} must hold exactly model and reason")
        model, reason = item["model"], item["reason"]
    elif isinstance(item, (tuple, list)) and len(item) == 2:
        model, reason = item
    else:
        raise ConfigError(f"cannot-run statement {n} must be a (model, reason) pair")
    if not isinstance(model, str) or not MODEL_KEY_RE.fullmatch(model):
        raise ConfigError(f"cannot-run statement {n} must name a plan model key")
    if not isinstance(reason, str) or not reason.strip() or not _NO_CONTROL_RE.fullmatch(reason):
        raise ConfigError(
            f"cannot-run statement {n} needs a non-empty --reason of its own, without control characters"
        )
    return {"model": model, "reason": reason}


def approval_token_of(doc: Mapping[str, Any]) -> str:
    """The first 12 hex of the SHA-256 of the document's canonical JSON (sorted keys, no
    whitespace, ASCII): the token `plan` prints and the stored document's file name."""
    if not isinstance(doc, Mapping):
        raise ConfigError("an approval document must be a JSON object")
    try:
        text = _canonical_json(dict(doc))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"the approval document is not plain JSON ({exc})") from None
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:APPROVAL_TOKEN_CHARS]


def approval_token(
    plan: Plan,
    arm: Arm | str,
    model_key: str,
    private: Private,
    protocol_sha256: str,
    handler_sha256: str,
    attempt: int,
    *,
    code_sha256: str,
    commit: str,
    freeze: Mapping[str, Any] | None,
    cannot_run: Iterable[Any] = (),
) -> str:
    """approval_token_of(approval_document(...)): the token of one run, from the same inputs."""
    return approval_token_of(
        approval_document(
            plan, arm, model_key, private, protocol_sha256=protocol_sha256, handler_sha256=handler_sha256,
            attempt=attempt, code_sha256=code_sha256, commit=commit, freeze=freeze, cannot_run=cannot_run,
        )
    )


def save_approval(state_dir: str | Path, doc: Mapping[str, Any]) -> Path:
    """Store the document as <state>/approvals/<token>.json (canonical JSON, mode 600), create-only.

    Why create-only: the file is what `run` trusts the token to mean, so it is never replaced. An
    identical existing file (the same `plan` run twice) is accepted; a different one is refused.
    The bytes are written to a temporary file first and linked into place, so a crash never
    leaves a half-written document under a token's name."""
    _check_document(doc, "the approval document")
    token = approval_token_of(doc)
    directory = Path(state_dir) / APPROVALS_DIR
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{token}.json"
    data = (_canonical_json(dict(doc)) + "\n").encode("ascii")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ConfigError(f"approvals/{token}.json exists and is not a regular file; remove it by hand")
    if not _link_new_file(path, data) and path.read_bytes() != data:
        raise ConfigError(
            f"approvals/{token}.json already exists with other content; approval documents are never "
            "replaced (check data/state/approvals/ by hand)"
        )
    return path


def load_approval(state_dir: str | Path, token: str) -> dict[str, Any]:
    """The stored document of `token` (12 hex, as `plan` printed it; case and surrounding spaces
    are ignored). Refuses a missing file, a file whose document does not hash to its name (edited
    or copied), and a document whose keys or format are not this version's: one written before
    the owner's --cannot-run statements existed has no cannot_run, and `plan` must run again
    [AD80]."""
    token = _normal_token(token)
    path = Path(state_dir) / APPROVALS_DIR / f"{token}.json"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise ConfigError(f"no approval document for token {token}: run `plan` for this run first") from None
    except OSError as exc:
        raise ConfigError(f"approvals/{token}.json cannot be read ({type(exc).__name__})") from None
    doc = _parse_document(data, f"approvals/{token}.json")
    if approval_token_of(doc) != token:
        raise ConfigError(f"approvals/{token}.json does not hash to its name (edited or copied); run `plan` again")
    _check_document(doc, f"approvals/{token}.json")
    return doc


def _normal_token(token: Any) -> str:
    """A token as `plan` prints it: 12 lowercase hex characters. Checked before it becomes part of
    a path, because it comes from the command line."""
    text = token.strip().lower() if isinstance(token, str) else ""
    if not TOKEN_RE.fullmatch(text):
        raise ConfigError(f"an approval token is {APPROVAL_TOKEN_CHARS} hex characters, as `plan` prints it")
    return text


def _parse_document(data: bytes, where: str) -> dict[str, Any]:
    """Strict JSON: one object, no repeated key, no NaN or Infinity."""

    def no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _value in pairs]
        if len(set(keys)) != len(keys):
            raise ValueError("a key is repeated")
        return dict(pairs)

    def no_constants(name: str) -> Any:
        raise ValueError(f"{name} is not JSON")

    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=no_repeats, parse_constant=no_constants)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ConfigError(f"{where} is not valid JSON ({type(exc).__name__})") from None
    if not isinstance(doc, dict):
        raise ConfigError(f"{where} must hold a JSON object")
    return doc


def _check_document(doc: Any, where: str) -> None:
    """Exactly APPROVAL_KEYS and this version's format string. Values were validated when the
    document was built; a stored document's values are proved by its hash and by `run`'s rebuild."""
    if not isinstance(doc, Mapping):
        raise ConfigError(f"{where} must be a JSON object")
    keys = set(doc)
    if keys == set(APPROVAL_KEYS) - {"cannot_run"}:
        raise ConfigError(
            f"{where} has no cannot_run: it was written before the owner's --cannot-run statements were "
            "bound into approvals; run `plan` again for a new token"
        )
    if keys != set(APPROVAL_KEYS):
        missing, extra = sorted(set(APPROVAL_KEYS) - keys), sorted(str(k) for k in keys - set(APPROVAL_KEYS))
        parts = [f"missing {', '.join(missing)}" if missing else "", f"unknown {', '.join(extra)}" if extra else ""]
        raise ConfigError(f"{where} is not an approval document ({'; '.join(p for p in parts if p)})")
    if doc["format"] != APPROVAL_FORMAT:
        raise ConfigError(f"{where} is not in format {APPROVAL_FORMAT}; run `plan` again for a new token")


def _link_new_file(path: Path, data: bytes) -> bool:
    """Write `data` to a fresh temporary file beside `path`, flush it, then hard-link it to `path`.
    False when `path` already existed (nothing is changed then); the link either appears whole or
    not at all."""
    tmp = path.with_name(f".{path.stem}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_directory(path.parent)
    return True


def _fsync_directory(directory: Path) -> None:
    """Best effort: the new name survives a power cut. A failure here leaves the file in place."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# ---- run ids and endpoint tags -------------------------------------------------------------------


def make_run_id(arm_id: str, model_key: str, now: float | _dt.datetime) -> str:
    """The run id: <arm lowercase>-<model>-<YYYYmmddTHHMMSSZ>, in UTC.

    The run id names the run's raw-data directory and state file, so it is built from checked
    parts only. `now` is a Unix time or a timezone-aware datetime (see to_utc)."""
    if not isinstance(arm_id, str) or not ARM_ID_RE.fullmatch(arm_id):
        raise ConfigError("arm_id must be a plan arm id: a letter, then letters or digits")
    if not isinstance(model_key, str) or not MODEL_KEY_RE.fullmatch(model_key):
        raise ConfigError("model_key must be a plan model key: lowercase letters, digits and '-'")
    return f"{arm_id.lower()}-{model_key}-{to_utc(now).strftime(RUN_ID_TIME_FORMAT)}"


def endpoint_tag(run_id: str) -> str:
    """sha256(run_id)[:6], the last part of the run's endpoint name.

    Endpoint names have minute resolution; the tag ties a name to one run, so a re-list after a
    lost create answer finds this run's endpoint by its exact name and no other."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ConfigError("run_id must be a non-empty string")
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:ENDPOINT_TAG_CHARS]


def to_utc(now: float | _dt.datetime) -> _dt.datetime:
    """`now` as an aware UTC datetime, from a Unix time or a timezone-aware datetime.

    A naive datetime is refused: guessing its zone could shift run ids and endpoint names by
    hours, and the two must agree with the event timestamps."""
    if isinstance(now, _dt.datetime):
        if now.utcoffset() is None:
            raise ConfigError("now must be a timezone-aware datetime or a Unix time, not a naive datetime")
        return now.astimezone(_dt.timezone.utc)
    if _is_number(now):
        try:
            return _dt.datetime.fromtimestamp(now, tz=_dt.timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ConfigError("now is not a usable Unix time") from None
    raise ConfigError(f"now must be a Unix time or a timezone-aware datetime, not {type(now).__name__}")


# ---- the standing approval ---------------------------------------------------------------------


def load_standing(path: str | Path) -> StandingApproval:
    """Load and validate config/standing-approval.toml [AD162]."""
    raw, data, name = _read_toml(path, missing_hint="; without it, run asks for the typed confirmation")
    return standing_from_dict(raw, source=name, sha256=hashlib.sha256(data).hexdigest())


def standing_from_dict(raw: Any, *, source: str = "standing-approval.toml", sha256: str = "") -> StandingApproval:
    """Validate an already-parsed standing approval (load_standing's core; handy in tests)."""
    _check_top_keys(raw, frozenset({"standing"}), source)
    t = _Table(_section(raw, "standing", source), f"{source}: standing", _STANDING_KEYS)
    approved_at, expires_at = _utc_time(t, "approved_at"), _utc_time(t, "expires_at")
    if expires_at <= approved_at:
        raise t.fail("expires_at", "must be later than approved_at")
    arms = t.strings("arms")
    unknown = [arm for arm in arms if arm not in constants.ARM_CAPS_USD]
    if unknown:
        raise t.fail("arms", f"unknown arm(s) {', '.join(unknown)}; arms are {', '.join(constants.ARM_CAPS_USD)}")
    cap_usd = t.number("cap_usd", positive=True)
    if cap_usd > constants.GLOBAL_CAP_USD:
        raise t.fail("cap_usd", f"{cap_usd:g} exceeds the code ceiling constants.GLOBAL_CAP_USD = "
                                f"{constants.GLOBAL_CAP_USD:g}")
    operator = t.string("operator")
    if "@" in operator:
        raise t.fail("operator", 'must not hold "@": the file is published')
    return StandingApproval(approved_at=approved_at, expires_at=expires_at, arms=arms, cap_usd=cap_usd,
                            operator=operator, sha256=sha256)


def _utc_time(t: _Table, key: str) -> float:
    """A UTC time written "YYYY-MM-DDTHH:MM:SSZ", as a Unix time."""
    value = t.string(key, pattern=UTC_TIME_RE, hint='"YYYY-MM-DDTHH:MM:SSZ"')
    try:
        return _dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp()
    except ValueError:
        raise t.fail(key, "is not a real date and time") from None


# ---- private parsing ---------------------------------------------------------------------------


def load_private(path: str | Path, plan: Plan | None = None, *, today: _dt.date | None = None) -> Private:
    """Load and validate private/private.toml; with `plan`, also check it against the plan.
    `today` (default: the local date) bounds the ToS date and exists for tests."""
    raw, _, name = _read_toml(path, missing_hint=f"; create it with: {INIT_PRIVATE_COMMAND}")
    private = private_from_dict(raw, source=name, today=today)
    if plan is not None:
        check_private_against_plan(private, plan, source=name)
    return private


def private_from_dict(raw: Any, *, source: str = "private.toml", today: _dt.date | None = None) -> Private:
    """Validate an already-parsed private document (load_private's core; handy in tests)."""
    _check_top_keys(raw, _PRIVATE_KEYS, source)
    tos = _parse_tos(_section(raw, "tos", source), f"{source}: tos", today or _dt.date.today())
    salt = _parse_salt(_section(raw, "salt", source), f"{source}: salt")
    accounts = {
        label: _parse_account(label, d, f"{source}: accounts.{label}")
        for label, d in _subtables(raw, "accounts", source).items()
    }
    images = {
        model: _parse_image(model, d, f"{source}: images.{model}", accounts)
        for model, d in _subtables(raw, "images", source, required=False).items()
    }
    tools = _parse_tools(raw["tools"], f"{source}: tools") if "tools" in raw else Tools()
    return Private(tos=tos, salt=salt, accounts=accounts, images=images, tools=tools)


def check_private_against_plan(private: Private, plan: Plan, *, source: str = "private.toml") -> None:
    """Cross-checks that need both files: model keys exist, every private image whose model
    needs a registry credential has one on its account, and (v0.5) the calibration arm lists one
    model per account the study uses [AD28]. `plan` therefore refuses a layout that breaks any of
    them, and so does every other command that loads the private file against the plan."""
    for model, image in private.images.items():
        if model not in plan.models:
            raise ConfigError(f"{source}: images.{model}: the plan has no model {model!r}")
        if plan.models[model].needs_registry and model not in private.accounts[image.account].registry:
            raise ConfigError(
                f"{source}: accounts.{image.account}.registry: needs a credential id for {model!r} "
                "(its image repo is private: needs_registry = true)"
            )
    for account in private.accounts.values():
        unknown = [m for m in account.registry if m not in plan.models]
        if unknown:
            raise ConfigError(
                f"{source}: accounts.{account.label}.registry: the plan has no model(s) {', '.join(unknown)}"
            )
    _check_calibration_models(private, plan, source)


def _check_calibration_models(private: Private, plan: Plan, source: str) -> None:
    """[AD28] E0 runs once per account before any other arm there (PROTOCOL 4), with the body of
    one model that the account runs. So the E0 models' image accounts must be distinct, and every
    account that hosts a model of an E1-E4 arm needs exactly one E0 model. An account is known
    only through a model's private image, so an E0 model without one is refused too. Labels and
    model keys are named; no private value is."""
    cal = constants.CALIBRATION_ARM
    e0 = plan.arms.get(cal)
    e0_account: dict[str, str] = {}
    for model in e0.models if e0 is not None else ():
        image = private.images.get(model)
        if image is None:
            raise ConfigError(
                f"{source}: the plan's {cal} model {model!r} has no [images.{model}], so its account is unknown"
            )
        twin = next((m for m, label in e0_account.items() if label == image.account), None)
        if twin is not None:
            raise ConfigError(
                f"{source}: the plan's {cal} models {twin!r} and {model!r} both run on account {image.account}; "
                f"{cal} lists one model per account"
            )
        e0_account[model] = image.account
    hosted: dict[str, set[str]] = {}
    for arm in plan.arms.values():
        for model in arm.models if arm.id != cal else ():
            if model in private.images:
                hosted.setdefault(private.images[model].account, set()).add(model)
    for label in sorted(hosted):
        if label not in e0_account.values():
            raise ConfigError(
                f"{source}: account {label} hosts E1-E4 model(s) {', '.join(sorted(hosted[label]))}, but the "
                f"plan's [arms.{cal}] lists none of its models; it must list exactly one model per account "
                f"(PROTOCOL 4: {cal} runs on each account before any other arm)"
            )


def _parse_tos(data: Any, where: str, today: _dt.date) -> Tos:
    """An empty read_on means not read yet. A date must be real, YYYY-MM-DD, and not in the future
    (a future date is a typo, and the gate must reflect a reading that has happened)."""
    t = _Table(data, where, frozenset({"read_on"}))
    value = t.raw("read_on")
    if isinstance(value, _dt.datetime) or not isinstance(value, (str, _dt.date)):
        raise t.fail("read_on", 'must be "YYYY-MM-DD", or "" until you have read the Terms of Service')
    if isinstance(value, str):
        if not value.strip():
            return Tos(read_on=None)
        if not DATE_RE.fullmatch(value.strip()):
            raise t.fail("read_on", 'must be "YYYY-MM-DD", or "" until you have read the Terms of Service')
        try:
            value = _dt.date.fromisoformat(value.strip())
        except ValueError:
            raise t.fail("read_on", "is not a real calendar date") from None
    if value > today:
        raise t.fail("read_on", "is in the future")
    return Tos(read_on=value.isoformat())


def _parse_salt(data: Any, where: str) -> Salt:
    """The salt must come from init-private: placeholders and short values are refused, because
    a known salt would let anyone reverse the public pseudonyms."""
    t = _Table(data, where, frozenset({"id", "value"}))
    salt_id, value = t.string("id"), t.string("value")
    for key, text in (("id", salt_id), ("value", value)):
        if "init-private" in text or "REPLACE" in text.upper() or "<" in text or ">" in text:
            raise t.fail(key, f"still holds the template placeholder; run: {INIT_PRIVATE_COMMAND}")
    if len(value) < MIN_SALT_CHARS or any(c.isspace() for c in value):
        raise t.fail("value", f"must be at least {MIN_SALT_CHARS} characters without spaces")
    if not SALT_ID_RE.fullmatch(salt_id):
        raise t.fail("id", "must be 3-64 letters, digits, '.', '_' or '-'")
    if value in salt_id:
        raise t.fail("id", "must not contain the salt value (only the id ever reaches a worker)")
    return Salt(id=salt_id, value=value)


def _parse_account(label: str, data: Any, where: str) -> Account:
    if not LABEL_RE.fullmatch(label):
        raise ConfigError(f"{where}: account labels use letters, digits, '-' and '_' only")
    t = _Table(data, where, _ACCOUNT_KEYS)
    registry = t.raw("registry", {})
    if not isinstance(registry, dict):
        raise t.fail("registry", "must be a table of model key = credential id")
    for model, cred in registry.items():
        if not MODEL_KEY_RE.fullmatch(str(model)) or not isinstance(cred, str) or not ENDPOINT_ID_RE.fullmatch(cred):
            raise t.fail("registry", "must map model keys to credential ids (letters, digits, '-', '_')")
    return Account(
        label=label,
        keychain_service=t.string("keychain_service"),
        keychain_account=t.string("keychain_account"),
        # Never empty: an empty deny-list protects nothing, and the account guard needs one id.
        production_endpoint_ids=_deny_list(t),
        docker_namespace=t.string("docker_namespace", pattern=NAMESPACE_RE, hint="a lowercase Docker namespace"),
        registry=dict(registry),
        # [L9, AD14] Numbers >= 0; None when absent, and preflight then refuses the account. The
        # messages leave the values out: they are the owner's money.
        production_reserve_usd=t.optional_number("production_reserve_usd", echo=False),
        production_spend_usd_per_h=t.optional_number("production_spend_usd_per_h", echo=False),
    )


def _deny_list(t: _Table) -> tuple[str, ...]:
    """production_endpoint_ids: endpoint ids, never empty, and in lower case only [AD136]. RunPod
    lists endpoint ids in lower case and the guards fold case, so one spelling per id keeps the
    production snapshot and the guards on the same endpoints. The message never echoes an id."""
    ids = t.strings("production_endpoint_ids", pattern=ENDPOINT_ID_RE)
    if any(endpoint_id != endpoint_id.lower() for endpoint_id in ids):
        raise t.fail("production_endpoint_ids", "must hold lower-case ids only, as RunPod lists them")
    return ids


def _parse_image(model: str, data: Any, where: str, accounts: Mapping[str, Account]) -> Image:
    if not MODEL_KEY_RE.fullmatch(model):
        raise ConfigError(f"{where}: image tables are named after plan model keys")
    t = _Table(data, where, frozenset({"ref", "account"}))
    ref = t.string("ref", pattern=IMAGE_REF_RE, hint="registry/namespace/repo:tag@sha256:<64 lowercase hex>")
    account = t.string("account")
    if account not in accounts:
        raise t.fail("account", f"names no [accounts.<label>] table; defined: {', '.join(accounts)}")
    return Image(model=model, ref=ref, account=account)


def _parse_tools(data: Any, where: str) -> Tools:
    """[H5] The optional [tools] table. python310, when given, must be an absolute path: plan runs
    it with an empty environment, where no search path or `~` expansion applies, and a relative
    path would resolve against whatever directory plan was started from. The message never echoes
    the path (it names the owner's home directory)."""
    t = _Table(data, where, _TOOLS_KEYS)
    if not t.has("python310"):
        return Tools()
    path = t.string("python310")
    if not PurePosixPath(path).is_absolute():
        raise t.fail("python310", "must be an absolute path to a CPython 3.10 interpreter")
    return Tools(python310=path)


# ---- init-private helpers ----------------------------------------------------------------------


def new_salt() -> Salt:
    """A fresh 256-bit salt for init-private. The id is a hash of the value: it is bound to the
    value but reveals nothing about it."""
    value = secrets.token_hex(32)
    return Salt(id="salt-" + hashlib.sha256(value.encode("ascii")).hexdigest()[:12], value=value)


def render_private_template(template_text: str, salt: Salt) -> str:
    """Fill the [salt] placeholders of config/private.example.toml (for driver init-private)."""
    out = template_text
    for placeholder, value in ((SALT_ID_PLACEHOLDER, salt.id), (SALT_VALUE_PLACEHOLDER, salt.value)):
        quoted = f'"{placeholder}"'
        if out.count(quoted) != 1:
            raise ConfigError(f"private template must contain {quoted} exactly once")
        out = out.replace(quoted, json.dumps(value))
    return out

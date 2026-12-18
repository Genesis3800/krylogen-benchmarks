"""RunPod REST v2 management API and job API client: transport, guard hooks, retries, rate limits.

Why a small hand-written client rather than the RunPod SDK or curl:
- the process that holds the API key imports only the standard library (ARCHITECTURE.md,
  principle 5);
- every request passes the production guard before anything is built or sent, create and
  PATCH bodies pass the guard's body policy, and every PATCH or DELETE is preceded by a fresh
  read of the live endpoint that the guard must accept (principle 1);
- no mutation is ever retried, and once a POST, PATCH or DELETE reached the transport only three
  exceptions can escape: OutcomeUnknown (re-read state before doing anything else), a 4xx
  ApiError and a 429 Throttled (RunPod refused it, nothing changed) (principle 7, A3);
- one call never sleeps longer than ``max_sleep_s`` (the client's, or the call's own for
  list_workers and status): a longer wait raises Throttled, so the driver keeps running its
  stop rules instead of being parked for hours by a Retry-After.

Two hosts share one key, which travels only in ``Authorization: Bearer <key>``:
- management, https://api.runpod.io/v2: endpoints, workers, billing, the account identity, the
  catalog;
- jobs, https://api.runpod.ai/v2/<endpoint id>/...: run, status, cancel, health, purge-queue.

The key never appears in a URL, a request body, a log line, an exception or a repr. RunPod
returns every endpoint's env in plaintext (production ones hold internal URLs and secret
references), so env values never leave this module except through get_endpoint_raw_env, which
the guard limits to endpoints this run created. The account answer also holds the account's
e-mail address: only its ``id`` leaves account_id(), and nothing of it is logged.

Reads fail closed (v0.5): a list is returned only when every page proves it complete (A1), a
per-endpoint read only when every record belongs to the endpoint and the counts agree (A2), and
a 404 means "not found" only when its body is the API's own error object.
"""

from __future__ import annotations

import email.utils
import functools
import hashlib
import http.client
import io
import json
import math
import random
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, TypeGuard, cast

from . import __version__, constants, keys
from .clock import utc_iso
from .jsonl import JsonlLog

__all__ = [
    "MANAGEMENT_BASE",
    "JOBS_BASE",
    "Request",
    "Response",
    "Transport",
    "UrllibTransport",
    "GuardLike",
    "RunPodClient",
    "BillingRead",
    "DateSample",
    "RunPodError",
    "ApiError",
    "UnexpectedResponse",
    "OutcomeUnknown",
    "Throttled",
    "TransportError",
    "TransportTimeout",
    "ResponseTooLarge",
    "TlsVerificationError",
    "parse_ratelimit",
    "parse_ratelimit_policy",
    "parse_retry_after",
    "parse_http_date",
    "strip_env",
]

MANAGEMENT_BASE = "https://api.runpod.io/v2"
JOBS_BASE = "https://api.runpod.ai/v2"
RUNPOD_HOSTS = frozenset({"api.runpod.io", "api.runpod.ai"})
USER_AGENT = f"s2zbench/{__version__}"

DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_SLEEP_S = 60.0  # plan.toml [global] max_api_sleep_s
DEFAULT_FLOOR_FRACTION = 0.2  # plan.toml [global] management_floor_fraction
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_MANAGEMENT_BODY_BYTES = 1_048_576  # RunPod answers 413 above this
MAX_JOB_BODY_BYTES = 10_000_000  # documented /run payload limit (10 MB)
MAX_TRIES = 5
MIN_REMAINING = 3  # absolute floor: a window pauses while r < max(3, ceil(fraction * q))
LIST_PAGE_LIMIT = 100  # A1: list_endpoints asks for pages of 100

# RunPod's documented ranges for a job's policy, in milliseconds.
POLICY_TTL_MS = (10_000, 604_800_000)  # 10 s to 7 days
POLICY_EXECUTION_TIMEOUT_MS = (5_000, 604_800_000)  # 5 s to 7 days

OP_CREATE = "create"
OP_ACCOUNT_READ = "account_read"
OP_ENDPOINT_READ = "endpoint_read"
OP_ENDPOINT_WRITE = "endpoint_write"
OP_JOB = "job"

# The detail of the UnexpectedResponse a 404 without the API's error body raises (ARCHITECTURE
# "404 bodies"); the driver counts such a /status answer as an "edge" 404.
NOT_FOUND_WITHOUT_BODY = "a 404 without the API's error body"

_METHODS = frozenset({"GET", "POST", "PATCH", "DELETE"})
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_BUCKETS = frozenset({"hour", "day", "week", "month", "year"})
_OK = frozenset({200})
_CREATED = frozenset({201})
_NO_CONTENT = frozenset({204})
_RUN_ACCEPTED = frozenset({200, 201})  # documented 200; the repo's keep-alive also saw 201
_POLICY_BOUNDS = {"ttl": POLICY_TTL_MS, "executionTimeout": POLICY_EXECUTION_TIMEOUT_MS}
_PROBLEM_FIELDS = ("detail", "title", "message", "error")
_PAGINATION_KEYS = frozenset({"nextCursor", "hasNextPage"})
_NEXT_PAGE_SIGNALS = frozenset({"pagination", "nextCursor", "hasNextPage"})
_MAX_PAGES = 100
_MAX_WAIT_S = 86_400.0 + 60.0  # no RateLimit window is longer than a day: clamp nonsense
_MAX_DETAIL_CHARS = 500
_MAX_ERROR_BODY_BYTES = 16 * 1024
_READ_CHUNK = 64 * 1024
_LATE_READ_TIMEOUT_S = 0.05  # a read after (or right at) the deadline only collects what is there
_LATE_READ_GRACE_S = 0.25  # how long such reads may go on, so a buffered body is still returned
_FRAGMENT = 12  # partial echoes of the key this long or longer are redacted too

# A module-level reference so tests can drive the transport's deadline without real waiting.
_monotonic = time.monotonic


class GuardLike(Protocol):
    """What the client needs from guards.Guard. Each hook raises to refuse and returns to allow.

    - check(op, endpoint_id): the first step of every public method;
    - check_body(op, body): the create body (op "create") and the PATCH body (op
      "endpoint_write"), before anything is sent;
    - verify_live(endpoint_id, obj): the endpoint as just re-read (env values hashed), before
      every PATCH or DELETE, so a wrong id in the state file cannot reach another endpoint.
    """

    def check(self, op: str, endpoint_id: str | None) -> None: ...

    def check_body(self, op: str, body: dict[str, Any]) -> None: ...

    def verify_live(self, endpoint_id: str, obj: dict[str, Any]) -> None: ...


class ClockLike(Protocol):
    """clock.RealClock or clock.FakeClock. Sleeping through the clock lets tests run instantly."""

    def time(self) -> float: ...

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class _Deadline:
    """A moment on both clocks; a wait for it is over as soon as either clock says so.

    RunPod's windows reset on wall time, and the monotonic clock stops while a Mac sleeps, so
    a pause kept on monotonic time alone would outlast a host sleep and block calls for no
    reason. The wall clock alone could be set back. The smaller remainder handles both.
    """

    mono: float
    wall: float

    @classmethod
    def after(cls, clock: ClockLike, seconds: float) -> _Deadline:
        return cls(clock.monotonic() + seconds, clock.time() + seconds)

    def remaining(self, clock: ClockLike) -> float:
        return max(0.0, min(self.mono - clock.monotonic(), self.wall - clock.time()))


_PASSED = _Deadline(-math.inf, -math.inf)


# --------------------------------------------------------------------------------------------
# Transport types
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class Request:
    """One HTTP request as handed to a Transport.

    The repr shows header names but never their values, so printing a request cannot leak
    the key.
    """

    method: str
    url: str
    headers: dict[str, str]
    body: bytes | None
    timeout_s: float

    def header(self, name: str) -> str | None:
        """Case-insensitive header lookup."""
        return _lookup(self.headers, name)

    def __repr__(self) -> str:
        body = "None" if self.body is None else f"<{len(self.body)} bytes>"
        return (
            f"Request(method={self.method!r}, url={self.url!r}, headers={sorted(self.headers)!r}, "
            f"body={body}, timeout_s={self.timeout_s!r})"
        )


@dataclass(frozen=True, repr=False)
class Response:
    """One HTTP response, for any status.

    The repr omits the body because list responses carry other endpoints' env in plaintext.
    """

    status: int
    headers: dict[str, str]
    body: bytes

    def header(self, name: str) -> str | None:
        """Case-insensitive header lookup; repeated fields are joined with ', '."""
        return _lookup(self.headers, name)

    def __repr__(self) -> str:
        return (
            f"Response(status={self.status!r}, headers={sorted(self.headers)!r}, "
            f"body=<{len(self.body)} bytes>)"
        )


# A Transport sends one request and returns the Response whatever the HTTP status. When no
# response was read it raises TransportError (or an OSError such as TimeoutError).
Transport = Callable[[Request], Response]


@dataclass(frozen=True, repr=False)
class BillingRead:
    """One /v2/billing/serverless read, kept exactly as RunPod sent it.

    The driver stores a bill as ``{query, response: raw_text, sha256}`` (ARCHITECTURE.md,
    "Bills"), and reconcile re-checks the hash, so the raw text must be the exact body:
    ``raw_text`` is the body decoded as UTF-8, ``sha256`` the SHA-256 hex of the raw bytes
    (equal to that of ``raw_text`` encoded as UTF-8), ``query`` the query parameters sent.

    An account-wide read (eid None) lists every endpoint on the account, production included:
    use it for live checks only and never store it.
    """

    records: list[dict[str, Any]]
    raw_text: str
    sha256: str
    query: dict[str, str]

    def __repr__(self) -> str:
        return (
            f"BillingRead(records=<{len(self.records)}>, raw_text=<{len(self.raw_text)} chars>, "
            f"sha256={self.sha256!r}, query={self.query!r})"
        )


@dataclass(frozen=True)
class DateSample:
    """One RunPod answer's Date header with the client times around it (A4).

    PROTOCOL 3.1 bounds the client clock's offset from RunPod's clock by the interval
    [date - t_recv, date + 1 - t_send] (gates.clock_offset_interval): ``t_send`` is the client
    wall clock just before the transport call, ``t_recv`` just after it, and ``date`` the
    header as epoch seconds (whole seconds, so the true send time lies within a second after it).
    """

    t_send: float
    t_recv: float
    date: float


# --------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------


class RunPodError(Exception):
    """Base class for the errors this module raises on purpose."""


class ApiError(RunPodError):
    """RunPod answered with a status the caller did not expect.

    Holds the status, the URL path and a problem detail only: never a raw body, never headers,
    never the key. The client takes the detail from the detail, title, message or error field
    of a JSON body (after strip_env) and scrubs it with keys.redact; the constructor also
    drops any Bearer token as a second line of defence. After a mutation reached the
    transport, an ApiError escapes only with a 4xx status (A3).
    """

    def __init__(self, status: int, path: str, detail: str, method: str | None = None) -> None:
        self.status = int(status)
        self.path = keys.redact(str(path), [])
        self.detail = _clip(keys.redact(str(detail), []), _MAX_DETAIL_CHARS)
        self.method = method
        super().__init__(self.status, self.path, self.detail)

    def __str__(self) -> str:
        where = f"{self.method} {self.path}" if self.method else self.path
        return f"HTTP {self.status} on {where}: {self.detail}"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(status={self.status!r}, path={self.path!r}, "
            f"detail={self.detail!r})"
        )


class UnexpectedResponse(ApiError):
    """An answer whose body lacks the documented shape (bad JSON, missing list, a 404 without
    the API's error body, a page that does not prove the list complete, ...)."""


class OutcomeUnknown(RunPodError):
    """A POST, PATCH or DELETE whose effect is unknown: re-read state before doing anything else.

    Raised when no answer arrived (timeout, dropped connection), when the answer was a 1xx,
    another 2xx, a 3xx or a 5xx (a gateway can give up after the backend applied the change, and
    a 303 follows a processed request), when an expected status came with an unreadable body, or
    when anything failed while the answer was handled. Never retried here: a repeated create
    makes a second endpoint and a repeated /run bills a second job.
    """

    def __init__(self, method: str, path: str, reason: str, status: int | None = None) -> None:
        self.method = method
        self.path = keys.redact(str(path), [])
        self.reason = _clip(keys.redact(str(reason), []), _MAX_DETAIL_CHARS)
        self.status = status
        super().__init__(self.method, self.path, self.reason, self.status)

    def __str__(self) -> str:
        return (
            f"{self.method} {self.path}: outcome unknown ({self.reason}); "
            "re-read state before doing anything else"
        )

    def __repr__(self) -> str:
        return (
            f"OutcomeUnknown(method={self.method!r}, path={self.path!r}, "
            f"reason={self.reason!r}, status={self.status!r})"
        )


class Throttled(RunPodError):
    """RunPod asked for a longer wait than one call may sleep (``max_sleep_s``).

    Raised instead of sleeping, so the driver keeps running its stop rules (spend checks,
    cancels, teardown) and decides itself whether to wait, skip a worker poll or stop
    (ARCHITECTURE.md, "Sleeping"). Nothing was changed, mutations included:
    - ``status`` None: the request was never sent, because a pre-emptive pause or an earlier
      429's Retry-After was still running;
    - ``status`` 429: RunPod refused the request (rate limits apply before any processing).

    ``wait_s`` is how long to wait before trying again: the larger of what RunPod asked for
    (Retry-After, an earlier 429's hold, or the low window's reset) and the client's own
    backoff; ``path`` is the URL path without the query.
    """

    def __init__(
        self, wait_s: float, path: str, *, method: str | None = None, status: int | None = None
    ) -> None:
        self.wait_s = float(wait_s)
        self.path = keys.redact(str(path), [])
        self.method = method
        self.status = status
        super().__init__(self.wait_s, self.path)

    def __str__(self) -> str:
        where = f"{self.method} {self.path}" if self.method else self.path
        what = "refused with HTTP 429" if self.status == 429 else "not sent"
        return (
            f"throttled on {where} ({what}): RunPod asks to wait {self.wait_s:.1f} s, "
            "longer than one call may sleep"
        )

    def __repr__(self) -> str:
        return (
            f"Throttled(wait_s={self.wait_s!r}, path={self.path!r}, method={self.method!r}, "
            f"status={self.status!r})"
        )


class TransportError(RunPodError):
    """No HTTP response was read. ``retryable`` says whether trying a GET again could help."""

    retryable = True

    def __init__(self, message: str) -> None:
        self.message = _clip(keys.redact(str(message), []), _MAX_DETAIL_CHARS)
        super().__init__(self.message)


class TransportTimeout(TransportError):
    """The server did not answer within the timeout."""


class ResponseTooLarge(TransportError):
    """The response exceeded the size cap. Asking again would return the same oversized body."""

    retryable = False


class TlsVerificationError(TransportError):
    """The server's certificate failed verification. Never worked around, never retried."""

    retryable = False


# --------------------------------------------------------------------------------------------
# Header and body helpers (public because guards, gates, the driver and tests use them)
# --------------------------------------------------------------------------------------------


def parse_ratelimit(value: str | None) -> dict[str, dict[str, int | float]]:
    """Parse ``"minute";r=57;t=23, "hour";r=..;t=.., "day";r=..;t=..`` into {window: {r, t}}.

    Only ``r`` (requests remaining) and ``t`` (seconds until the window resets) are kept: they
    are all the pause needs, and dropping other parameters keeps anything key-derived out of
    the api log. Malformed items, and numbers that are not finite as floats (a 400-digit value),
    are skipped, not fatal: a header typo must not stop a run, and the 429 + Retry-After path
    still protects the quota. Never raises.
    """
    return _parse_windows(value, ("r", "t"))


def parse_ratelimit_policy(value: str | None) -> dict[str, dict[str, int | float]]:
    """Parse ``"minute";q=180;w=60, "hour";q=..;w=3600, ...`` into {window: {q, w}}.

    ``q`` is the window's quota and ``w`` its length in seconds. The quota is per user and
    shared with the owner's production tooling on the same account, so the pause keeps
    ``max(3, ceil(floor_fraction * q))`` requests of every window unused. Tolerant like
    parse_ratelimit; never raises.
    """
    return _parse_windows(value, ("q", "w"))


def parse_retry_after(value: str | None, now_wall: float) -> float | None:
    """Seconds to wait from a Retry-After header (delta-seconds or an HTTP-date), or None.

    A value of 0 or less (or an HTTP-date already past by the laptop's clock) counts as absent
    (A3): the retry then backs off instead of resending at once in a burst. Absurd values are
    clamped to a day, and anything unparseable is None. Never raises (a 20-digit year included).
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        seconds = float(text)
    except (ValueError, OverflowError):
        when = parse_http_date(text)
        if when is None:
            return None
        seconds = when - now_wall
    if math.isnan(seconds) or seconds <= 0.0:
        return None
    return min(seconds, _MAX_WAIT_S)


_DAY_NAME = "(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_DAY_NAME_LONG = "(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_MONTH_NAME = "(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_TIME_OF_DAY = "[0-9]{2}:[0-9]{2}:[0-9]{2}"
_HTTP_DATE_RE = re.compile(
    # IMF-fixdate, then the obsolete rfc850-date and asctime-date (RFC 7231 7.1.1.1)
    rf"{_DAY_NAME}, [0-9]{{2}} {_MONTH_NAME} [0-9]{{4}} {_TIME_OF_DAY} GMT"
    rf"|{_DAY_NAME_LONG}, [0-9]{{2}}-{_MONTH_NAME}-[0-9]{{2}} {_TIME_OF_DAY} GMT"
    rf"|{_DAY_NAME} {_MONTH_NAME} (?:[0-9]{{2}}| [0-9]) {_TIME_OF_DAY} [0-9]{{4}}"
)


def parse_http_date(value: object) -> float | None:
    """Epoch seconds from an HTTP date in GMT (RFC 7231 7.1.1.1), else None (A4).

    Accepted: the IMF-fixdate (``Sun, 06 Nov 1994 08:49:37 GMT``) and the two obsolete forms
    (``Sunday, 06-Nov-94 08:49:37 GMT`` and asctime's ``Sun Nov  6 08:49:37 1994``), matched
    exactly and converted with email.utils.parsedate_to_datetime. Anything else, another zone
    included, is None: the clock-offset check must not be fed a date it could misread. asctime
    carries no zone and is read as UTC, never in the laptop's zone. Never raises.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _HTTP_DATE_RE.fullmatch(text) is None:
        return None
    try:
        when = email.utils.parsedate_to_datetime(text)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return when.timestamp()
    except (TypeError, ValueError, IndexError, OverflowError, OSError):
        return None


def strip_env(value: Any) -> Any:
    """A copy of a JSON value with every ``env`` key removed, at any depth.

    GET and list responses return env in plaintext for every endpoint, production included
    (internal URLs, secret references). Stripping at every depth also covers env nested in a
    template or release object. Iterative, so no nesting depth can raise RecursionError.
    """
    return _copy_json(value, None)


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------


class RunPodClient:
    """RunPod management and job API client for the driver.

    Guard: every public method calls ``guard.check(op, endpoint_id)`` as its first step, so a
    refused id raises before any id is validated, any URL is built or any byte is sent. The
    op is one of ``create``, ``account_read``, ``endpoint_read``, ``endpoint_write`` and
    ``job``. Create and PATCH bodies then pass ``guard.check_body``, and every PATCH or DELETE
    first re-reads the endpoint and needs ``guard.verify_live`` to accept it.

    Env: endpoint objects come back with every env value replaced by ``"<sha256:hex>"`` (the
    format of bodies.redact_body), except from get_endpoint_raw_env, which exists only for
    the verify step.

    Retries: GETs are retried on 5xx, 429 and transport failures, at most ``max_tries`` in
    all. The delay is max(Retry-After, exponential backoff with jitter drawn from
    ``random.Random(retry_seed)``, so dry runs are reproducible); a Retry-After of 0 or less
    counts as absent. POST, PATCH and DELETE are sent exactly once.

    Sleeping: one public call sleeps at most ``max_sleep_s`` in total, so no single sleep is
    longer either. A wait that does not fit (a Retry-After, the pre-emptive pause, an earlier
    429's hold) raises Throttled instead. list_workers and status take their own
    ``max_sleep_s`` for one call: the driver passes 2 s for the polls it can skip, so a throttled
    poll is skipped instead of stretching a gap or a job's wait.

    Rate limits (management host only): after each answer, a window whose remaining count
    ``r`` is below ``max(3, ceil(floor_fraction * q))`` (``q`` from RateLimit-Policy; unknown
    ``q``: 3) pauses the next management call until ``t + 1`` s after that answer.
    patch_endpoint, delete_endpoint and calls made with ``teardown=True`` (get_endpoint,
    list_workers, list_endpoints [AD116]) skip this pause;
    every management call still waits out a 429's Retry-After. Job-API calls have separate
    per-endpoint limits and neither set nor wait on either.

    Clock offset: ``last_date`` holds the most recent answer (either host) whose Date header
    parsed, as a DateSample (A4).

    Not thread-safe. The driver is single-threaded, and the rate-limit state assumes one
    caller.
    """

    def __init__(
        self,
        key: str,
        transport: Transport,
        guard: GuardLike,
        clock: ClockLike,
        api_log: JsonlLog | None = None,
        *,
        max_sleep_s: float = DEFAULT_MAX_SLEEP_S,
        floor_fraction: float = DEFAULT_FLOOR_FRACTION,
        retry_seed: int = 0,
        max_tries: int = MAX_TRIES,
        backoff_base_s: float = 1.0,
        backoff_cap_s: float = 30.0,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        _check_key(key)
        _check_guard(guard)
        if not callable(transport):
            raise TypeError("transport must be callable: Request -> Response")
        if not all(callable(getattr(clock, m, None)) for m in ("time", "monotonic", "sleep")):
            raise TypeError("clock needs time(), monotonic() and sleep(), like clock.RealClock")
        if max_tries < 1:
            raise ValueError("max_tries must be at least 1")
        if not _is_number_in(max_sleep_s, 0.0, math.inf):
            raise ValueError("max_sleep_s must be a finite number of seconds, at least 0")
        if not _is_number_in(floor_fraction, 0.0, 1.0):
            raise ValueError("floor_fraction must be a number from 0 to 1")
        self._key = key
        self._secrets = _secret_variants(key)
        self._transport = transport
        self._guard = guard
        self._clock = clock
        self._api_log = api_log
        self._rng = random.Random(retry_seed)
        self._max_tries = max_tries
        self._backoff_base_s = backoff_base_s
        self._backoff_cap_s = backoff_cap_s
        self._timeout_s = timeout_s
        self._max_sleep_s = float(max_sleep_s)
        self._call_max_sleep_s = self._max_sleep_s  # the current public call's budget
        self._floor_fraction = float(floor_fraction)
        # Before these deadlines, management calls must not be sent.
        self._pause_until = _PASSED  # pre-emptive pause from RateLimit (skippable)
        self._hold_until = _PASSED  # a management 429's Retry-After (always honoured)
        self._quota: dict[str, float] = {}  # window name -> q, remembered from RateLimit-Policy
        self._slept_s = 0.0  # sleep used by the current public call
        self.last_ratelimit: dict[str, dict[str, int | float]] | None = None
        self.last_date: DateSample | None = None
        self.api_log_failures = 0

    def __repr__(self) -> str:
        return "RunPodClient(key=<redacted>)"

    # ---- management API ----------------------------------------------------------------

    def list_endpoints(self, *, teardown: bool = False) -> list[dict[str, Any]]:
        """Every endpoint on the account, all pages, as ``{id, name, workers: {min, max,
        idleTimeout}}`` rows (A1, L10).

        ``teardown=True`` skips the pre-emptive rate-limit pause for every page (a 429's hold is
        still honoured) [AD116]: the deletion proof's complete list, the final list after a
        teardown, the re-lists that resolve a pending create and `teardown --run`'s lists must
        not wait behind the floor kept for production tooling, and each sends one walk.

        The list includes production endpoints, whose objects carry env (internal URLs,
        secret references), image refs, registry and template ids and the account's user id.
        The account guard, the quota check and the production snapshot need only these fields,
        so nothing else is returned. The walk is strict: every page must be exactly
        ``{endpoints, pagination}``, it stops only on ``hasNextPage`` false without a cursor,
        follows only a new non-empty cursor, and refuses anything else (a page with nothing new,
        an id seen twice, more than 100 pages, an item without a well-formed id), because a
        protected id or a leftover could hide on a page the walk skipped.
        """
        self._guarded(OP_ACCOUNT_READ, None)
        params = {"limit": str(LIST_PAGE_LIMIT)}
        items = self._paged("/serverless", "endpoints", params, strict=True, pause=not teardown)
        return [_inventory_row(item) for item in items]

    def get_endpoint(self, eid: str, *, teardown: bool = False) -> dict[str, Any] | None:
        """One endpoint with every env value replaced by "<sha256:hex>", or None on an API 404.

        A 404 is part of teardown's deletion proof, so it counts only with the API's error body;
        any other 404 raises UnexpectedResponse. With ``teardown=True`` the call skips the
        pre-emptive rate-limit pause (it still honours a 429): teardown needs only a few
        requests and must not wait behind the floor kept for production tooling.
        """
        self._guarded(OP_ENDPOINT_READ, eid)
        obj = self._read_endpoint(eid, pause=not teardown)
        return None if obj is None else _redact_env(obj)

    def get_endpoint_raw_env(self, eid: str) -> dict[str, Any] | None:
        """The endpoint exactly as RunPod returns it (env in plaintext), or None on an API 404.

        Only for the verify step: bodies.verify_endpoint decodes BENCH_HANDLER_B64 to prove
        the live payload is the handler. Never log, print or store the result. The guard
        limits it to endpoints this run created, whose env holds the run's own values.
        """
        self._guarded(OP_ENDPOINT_READ, eid)
        return self._read_endpoint(eid, pause=True)

    def create_endpoint(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create an endpoint; success is exactly 201 with an endpoint id.

        The body must pass ``guard.check_body("create", body)`` first; the guard gets its own
        JSON copy of exactly what is sent. Returns the new endpoint with env values hashed.
        Anything else that might have created it (timeout, 1xx, 3xx, 5xx, another 2xx, an
        unreadable answer) raises OutcomeUnknown: re-list by the unique name before doing
        anything else.
        """
        self._guarded(OP_CREATE, None)
        body = self._checked_body(OP_CREATE, body)
        return self._mutate(
            "POST", MANAGEMENT_BASE, "/serverless", body=body, expect=_CREATED, require_id=True,
            finish=_redact_env,
        )

    def patch_endpoint(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Change fields of this run's endpoint (200 with the full endpoint, env values hashed).

        Order: the write check, the body policy (``guard.check_body("endpoint_write", body)``),
        a fresh GET that ``guard.verify_live`` must accept, then the PATCH. The GET and the
        PATCH skip the pre-emptive pause (teardown sends max 0 this way) but honour a 429. An
        API 404 on the GET raises ApiError(404) and nothing is sent.
        """
        self._guarded(OP_ENDPOINT_WRITE, eid)
        path = _endpoint_path(eid)
        body = self._checked_body(OP_ENDPOINT_WRITE, body)
        self._verify_live(eid, path, "PATCH")
        return self._mutate(
            "PATCH", MANAGEMENT_BASE, path, body=body, expect=_OK, pause=False, finish=_redact_env
        )

    def delete_endpoint(self, eid: str, *, on_send: Callable[[], None] | None = None) -> None:
        """Delete this run's endpoint (204). Prove it afterwards with get_endpoint() -> None.

        A fresh GET that ``guard.verify_live`` must accept comes first. If that GET is an API
        404 the endpoint is already gone: ApiError(404) and no DELETE is sent. Like the PATCH,
        it skips the pre-emptive pause but honours a 429.

        ``on_send()`` (AD45), when given, is called after the pre-GET and verify_live,
        immediately before the DELETE reaches the transport: teardown records ``delete_sent``
        there with F_FULLFSYNC, so a DELETE whose answer is lost still counts for the deletion
        proof. An exception from it propagates, and then nothing is sent. It is not called
        when anything before it refuses (the guard, the pre-GET, verify_live, a 429 hold that
        does not fit the sleep budget).
        """
        self._guarded(OP_ENDPOINT_WRITE, eid)
        path = _endpoint_path(eid)
        if on_send is not None and not callable(on_send):
            raise TypeError("on_send must be None or a callable taking no arguments")
        self._verify_live(eid, path, "DELETE")
        self._mutate(
            "DELETE", MANAGEMENT_BASE, path, expect=_NO_CONTENT, parse=False, pause=False,
            on_send=on_send,
        )

    def list_workers(
        self, eid: str, *, teardown: bool = False, max_sleep_s: float | None = None
    ) -> dict[str, Any] | None:
        """{endpointVersion, summary, workers}, or None once the endpoint is gone (an API 404).

        A2: the body must hold a ``workers`` list of objects; ``summary.total``, when present,
        must equal the number of rows; and any next-page signal (a ``pagination``,
        ``nextCursor`` or ``hasNextPage`` key) is refused, because the spend guard counts the
        rows of one page as every worker. ``teardown=True`` skips the pre-emptive pause, for the
        drain wait before a DELETE. ``max_sleep_s`` replaces the client's sleep budget for this
        call only (None keeps the client's): a poll the driver can skip passes 2 s, so a long
        Retry-After or pause raises Throttled at once instead of sleeping through a gap.
        """
        self._guarded(OP_ENDPOINT_READ, eid, max_sleep_s=max_sleep_s)
        path = f"{_endpoint_path(eid)}/workers"
        obj = self._get_object(MANAGEMENT_BASE, path, allow_404=True, pause=not teardown)
        if obj is not None:
            _check_workers_body(obj, _url_path(MANAGEMENT_BASE, path))
        return obj

    def billing_serverless(
        self,
        eid: str | None,
        bucket: str = "hour",
        start: float | str | datetime | None = None,
        end: float | str | datetime | None = None,
        last_n: int | None = None,
    ) -> BillingRead:
        """Billing records per bucket, with the exact body and its SHA-256 for storage.

        For one endpoint, or account-wide when eid is None. An account-wide read lists other
        endpoints, production included: use it for checks only and never store it.

        A2: with an eid the read must belong to that endpoint and be complete: every record's
        ``serverlessId`` equals eid; ``metadata.query.serverlessId``, ``metadata.recordCount``
        and ``metadata.totals.totalAmount`` (each when present) agree with the request and the
        records (totals within BILLING_TOTALS_TOLERANCE_USD x max(1, records)). A
        ``pagination`` object follows A1's strict rule; a bill with another page is refused,
        because a stored read holds one exact body. An empty ``records`` list is accepted here;
        `bills` decides what it means. Unknown keys pass through for the driver's
        shape_novelty check.

        start and end are epoch seconds, timezone-aware datetimes or RFC 3339 strings with an
        offset; last_n cannot be combined with them (RunPod refuses that). Billing stays
        readable after an endpoint is deleted, so the guard allows reads of deleted ids.
        """
        self._guarded(OP_ENDPOINT_READ if eid is not None else OP_ACCOUNT_READ, eid)
        query = _billing_query(eid, bucket, start, end, last_n)
        path = "/billing/serverless"
        response = cast(Response, self._get(MANAGEMENT_BASE, path, query=query))  # no 404 allowed
        return _billing_read(response, _url_path(MANAGEMENT_BASE, path), query, eid)

    def balance(self) -> dict[str, Any]:
        """{balanceAmount, billingMode}. A 404 (organisation without billing) raises ApiError."""
        self._guarded(OP_ACCOUNT_READ, None)
        return self._get_object(MANAGEMENT_BASE, "/billing/balance")

    def account_limits(self) -> dict[str, Any]:
        """{spendRate, serverlessWorkers}: the worker quota caps the sum of every workers.max."""
        self._guarded(OP_ACCOUNT_READ, None)
        return self._get_object(MANAGEMENT_BASE, "/account/limits")

    def catalog_gpus(self) -> list[dict[str, Any]]:
        """GPU types ({id, pool, price, ...}), every page (A1).

        The documented body is exactly ``{gpus}``; a body ``{gpus, pagination}`` follows A1's
        strict rule, and anything else (another key, a later page without pagination, a
        repeated id or cursor) is refused, so the rates never come from part of the catalog.
        """
        self._guarded(OP_ACCOUNT_READ, None)
        return self._paged("/catalog/gpus", "gpus", {}, strict=False)

    def account_id(self) -> str:
        """The account (or team) id from ``GET /v2/account`` (A5, T4.5, AD27).

        Scope account:read, operationId getAccount, response ``{id, email}``. Only ``id`` leaves
        this method: the body also holds the account's e-mail address, so it is never logged,
        stored, hashed or put into an exception, and error answers carry their HTTP status only.
        The caller records only gates.account_identity_hash of the id, never the id itself. An
        answer without a non-empty string ``id`` raises UnexpectedResponse.
        """
        self._guarded(OP_ACCOUNT_READ, None)
        path = "/account"
        response = cast(Response, self._get(MANAGEMENT_BASE, path, quiet=True))  # no 404 allowed
        return _account_id_of(response, _url_path(MANAGEMENT_BASE, path))

    # ---- job API -----------------------------------------------------------------------

    def run(
        self, eid: str, input: dict[str, Any], policy: dict[str, int]  # noqa: A002
    ) -> dict[str, Any]:
        """Submit a job; returns {id, status}. Sent once: a repeated /run bills a second job.

        ``policy`` is required and must be exactly ``{"ttl": ms, "executionTimeout": ms}``,
        integers within RunPod's ranges (ttl 10 s to 7 days, executionTimeout 5 s to 7 days).
        RunPod's default TTL is 24 h, so a job queued by a driver that died would otherwise
        still start a worker, and bill, hours later.
        """
        self._guarded(OP_JOB, eid)
        path = f"/{_segment(eid, 'endpoint id')}/run"
        body = {"input": _require_dict(input, "input"), "policy": _job_policy(policy)}
        return self._mutate(
            "POST", JOBS_BASE, path, body=body, expect=_RUN_ACCEPTED, require_id=True
        )

    def status(
        self, eid: str, job_id: str, *, max_sleep_s: float | None = None
    ) -> dict[str, Any] | None:
        """The raw /status body, or None on an API 404 (expired results or TTL).

        A 404 without the API's error body raises UnexpectedResponse(404): the driver counts it
        as an edge 404, which never closes a job as lost (S6). ``max_sleep_s`` replaces the
        client's sleep budget for this call only (None keeps the client's), as for
        list_workers: a throttled status poll then comes back as Throttled at once, and the
        driver keeps polling workers and running its stop rules meanwhile.
        """
        self._guarded(OP_JOB, eid, max_sleep_s=max_sleep_s)
        path = f"/{_segment(eid, 'endpoint id')}/status/{_segment(job_id, 'job id')}"
        return self._get_object(JOBS_BASE, path, allow_404=True)

    def cancel(self, eid: str, job_id: str) -> dict[str, Any]:
        """Cancel one job ({id, status: CANCELLED})."""
        self._guarded(OP_JOB, eid)
        path = f"/{_segment(eid, 'endpoint id')}/cancel/{_segment(job_id, 'job id')}"
        return self._mutate("POST", JOBS_BASE, path, expect=_OK)

    def health(self, eid: str) -> dict[str, Any]:
        """{jobs: {...}, workers: {...}}. Its counters lag the workers list; never cost from it."""
        self._guarded(OP_JOB, eid)
        return self._get_object(JOBS_BASE, f"/{_segment(eid, 'endpoint id')}/health")

    def purge_queue(self, eid: str) -> dict[str, Any]:
        """Remove queued (not running) jobs: {removed, status}."""
        self._guarded(OP_JOB, eid)
        path = f"/{_segment(eid, 'endpoint id')}/purge-queue"
        return self._mutate("POST", JOBS_BASE, path, expect=_OK)

    # ---- rate-limit state --------------------------------------------------------------

    def throttle_remaining_s(self) -> float:
        """Seconds before the next ordinary management call may be sent (pause or 429 hold).

        Lets the driver see a pause coming instead of discovering it as Throttled.
        """
        pause = self._pause_until.remaining(self._clock)
        return max(pause, self._hold_until.remaining(self._clock))

    # ---- internals: requests -----------------------------------------------------------

    def _guarded(
        self, op: str, endpoint_id: str | None, *, max_sleep_s: float | None = None
    ) -> None:
        """guard.check before anything is validated or built; then open the call's sleep budget.

        The budget is the client's max_sleep_s unless the call brings its own (list_workers,
        status). It is set afresh by every public call, so an override never outlives its call.
        """
        self._guard.check(op, endpoint_id)
        self._call_max_sleep_s = self._call_budget(max_sleep_s)
        self._slept_s = 0.0

    def _call_budget(self, max_sleep_s: float | None) -> float:
        """The sleep budget for one call: None means the client's; else finite seconds >= 0."""
        if max_sleep_s is None:
            return self._max_sleep_s
        if not _is_number_in(max_sleep_s, 0.0, math.inf):
            raise ValueError("max_sleep_s must be None or a finite number of seconds, at least 0")
        return float(max_sleep_s)

    def _checked_body(self, op: str, body: object) -> dict[str, Any]:
        """The body to send, after guard.check_body accepted an identical copy of it.

        The guard gets its own copy, so neither a guard that edits its argument nor a caller
        that edits its dict later can make the request differ from what was approved.
        """
        to_send = _json_copy(body, "body")
        self._guard.check_body(op, _json_copy(to_send, "body"))
        return to_send

    def _read_endpoint(self, eid: str, *, pause: bool) -> dict[str, Any] | None:
        return self._get_object(MANAGEMENT_BASE, _endpoint_path(eid), allow_404=True, pause=pause)

    def _verify_live(self, eid: str, path: str, method: str) -> None:
        """Re-read the endpoint and let the guard compare it with the run's state.

        The guard sees the object with env values hashed: it needs only id and name. An API 404
        leaves nothing to change, so the mutation is not sent; a 404 without the API's error
        body raises UnexpectedResponse(404) and sends nothing either. The id comparison after
        the guard is a backstop for a guard that forgot it.
        """
        url_path = _url_path(MANAGEMENT_BASE, path)
        obj = self._read_endpoint(eid, pause=False)
        if obj is None:
            raise ApiError(404, url_path, f"endpoint not found; {method} not sent", method="GET")
        live = _redact_env(obj)
        self._guard.verify_live(eid, live)
        if live.get("id") != eid:
            raise UnexpectedResponse(
                200, url_path, f"the re-read returned another endpoint id; {method} not sent"
            )

    def _paged(
        self, path: str, list_key: str, params: dict[str, str], *, strict: bool, pause: bool = True
    ) -> list[dict[str, Any]]:
        """Walk every page under A1's strict pagination rule (``pause=False``: no page waits for
        the pre-emptive pause; a 429's hold still applies [AD116]).

        ``strict`` (list_endpoints): each page is exactly ``{list_key, pagination}`` and every
        item carries a well-formed id. Otherwise (catalog_gpus) a page may also be exactly
        ``{list_key}``, which is the whole list, but only as the first page. RunPod ignores
        unknown query parameters, so if the cursor parameter were ever renamed the first page
        would come back forever: a repeated cursor or id, or an empty page that claims more,
        raises instead of looping or double counting workers.max.
        """
        url_path = _url_path(MANAGEMENT_BASE, path)
        shapes = ({list_key, "pagination"},) if strict else ({list_key}, {list_key, "pagination"})
        rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        cursors: set[str] = set()
        query = dict(params)
        for page_index in range(_MAX_PAGES):
            page = self._get_object(MANAGEMENT_BASE, path, query=query, pause=pause) or {}  # never None: no 404s
            if set(page) not in shapes:
                names = " or ".join("{" + ", ".join(sorted(shape)) + "}" for shape in shapes)
                raise UnexpectedResponse(200, url_path, f"a page's keys are not {names}")
            items = _page_items(page[list_key], list_key, url_path, require_ids=strict)
            ids = [item["id"] for item in items if isinstance(item.get("id"), str)]
            if len(set(ids)) != len(ids) or not seen_ids.isdisjoint(ids):
                raise UnexpectedResponse(200, url_path, "the same id appears twice in the list")
            rows.extend(items)
            seen_ids.update(ids)
            if "pagination" not in page:
                if page_index > 0:
                    raise UnexpectedResponse(200, url_path, "a later page has no pagination")
                return rows
            cursor = _next_cursor(page["pagination"], cursors, url_path)
            if cursor is None:
                return rows
            if not items:
                detail = "pagination returned a page with nothing new"
                raise UnexpectedResponse(200, url_path, detail)
            cursors.add(cursor)
            query = {**params, "cursor": cursor}
        raise UnexpectedResponse(200, url_path, f"more than {_MAX_PAGES} pages")

    def _get(
        self,
        base: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        allow_404: bool = False,
        pause: bool = True,
        quiet: bool = False,
    ) -> Response | None:
        """GET with retries: the 200 answer, or None on an API 404 when allowed; else ApiError.

        With ``allow_404`` a 404 is "not found" only when its body is the API's error object;
        any other 404 (empty, HTML, plain text, a JSON non-object, ...) raises
        UnexpectedResponse(404), because a router or edge 404 for an endpoint that still exists
        must never prove a deletion or close a job. ``quiet`` keeps the answer's own text out of
        the error (account_id: its body may name the account).
        """
        response = self._exchange("GET", base, path, query=query, pause=pause)
        url_path = _url_path(base, path)
        if allow_404 and response.status == 404:
            if _is_api_not_found(response):
                return None
            raise UnexpectedResponse(404, url_path, NOT_FOUND_WITHOUT_BODY, method="GET")
        if response.status != 200:
            raise self._error(response, "GET", url_path, quiet=quiet)
        return response

    def _get_object(
        self,
        base: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        allow_404: bool = False,
        pause: bool = True,
    ) -> dict[str, Any] | None:
        """GET with retries; 200 gives the JSON object, an API 404 gives None when allowed."""
        response = self._get(base, path, query=query, allow_404=allow_404, pause=pause)
        return None if response is None else _json_object(response, _url_path(base, path))

    def _mutate(
        self,
        method: str,
        base: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        expect: frozenset[int],
        parse: bool = True,
        require_id: bool = False,
        pause: bool = True,
        on_send: Callable[[], None] | None = None,
        finish: Callable[[dict[str, Any]], Any] | None = None,
    ) -> Any:
        """Send a POST, PATCH or DELETE exactly once and classify the answer (A3).

        Once the request reached the transport, exactly three exceptions can escape:
        - OutcomeUnknown: no answer, a 1xx, another 2xx, a 3xx or a 5xx, an expected status
          with an unreadable body, or any error while handling the answer (``finish``
          included), because the change may have been applied;
        - ApiError with a 4xx status: RunPod refused the request and nothing changed;
        - Throttled with status 429 (raised in _exchange): refused too.
        Anything raised earlier (guard refusals, encoding, a Throttled with status None from a
        pre-send wait, ``on_send``) means nothing was sent.
        """
        url_path = _url_path(base, path)
        response = self._exchange(method, base, path, body=body, pause=pause, before_send=on_send)
        try:
            value = self._mutation_result(response, method, url_path, expect, parse, require_id)
            return value if finish is None or value is None else finish(value)
        except (OutcomeUnknown, Throttled):
            raise
        except ApiError as exc:
            if 400 <= exc.status <= 499 and not isinstance(exc, UnexpectedResponse):
                raise
            reason = f"HTTP {_status_text(response)}: the answer could not be classified"
            raise OutcomeUnknown(method, url_path, reason, _status_int(response)) from None
        except Exception as exc:  # noqa: BLE001 - A3: nothing else may escape after an answer
            reason = (
                f"HTTP {_status_text(response)} but the answer could not be handled "
                f"({type(exc).__name__})"
            )
            raise OutcomeUnknown(method, url_path, reason, _status_int(response)) from None

    def _mutation_result(
        self,
        response: Response,
        method: str,
        url_path: str,
        expect: frozenset[int],
        parse: bool,
        require_id: bool,
    ) -> Any:
        """The parsed answer of an expected status; else the error that classifies the answer."""
        status = response.status
        if status in expect:
            if not parse:
                return None
            try:
                value = _json_object(response, url_path)
            except UnexpectedResponse as exc:
                reason = f"HTTP {status} but {exc.detail}"
                raise OutcomeUnknown(method, url_path, reason, status) from None
            if require_id and not _is_id(value.get("id")):
                raise OutcomeUnknown(method, url_path, f"HTTP {status} without a usable id", status)
            return value
        if 400 <= status <= 499:  # a 429 never gets here: _exchange raised Throttled
            raise self._error(response, method, url_path)
        problem = self._problem(response)
        reason = f"HTTP {status}: {problem}" if problem else f"HTTP {status}"
        raise OutcomeUnknown(method, url_path, reason, status)

    def _exchange(
        self,
        method: str,
        base: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        pause: bool = True,
        before_send: Callable[[], None] | None = None,
    ) -> Response:
        """Send one logical request: waits within the budget, transport call, log line, retries.

        ``pause=False`` skips the pre-emptive pause (teardown calls); the 429 hold still
        applies. Every wait comes out of the call's sleep budget; one that does not fit
        raises Throttled instead of sleeping. ``before_send`` runs after the waits, immediately
        before the request reaches the transport (mutations are sent once, so once). For a
        mutation, anything other than OutcomeUnknown or Throttled that fails once the transport
        was reached becomes OutcomeUnknown (A3).
        """
        url = self._url(base, path, query)
        data = self._encode(body, base)
        url_path = _url_path(base, path)
        management = base == MANAGEMENT_BASE
        mutation = method != "GET"
        attempt = 0
        while True:
            attempt += 1
            self._wait_to_send(method, url_path, management, pause)
            request = Request(method, url, self._headers(data is not None), data, self._timeout_s)
            if before_send is not None:
                before_send()
            t_send, t_mono = self._clock.time(), self._clock.monotonic()
            try:
                response = self._transport(request)
            except (TransportError, OSError) as exc:
                self._log(t_send, t_mono, method, url_path, None, None)
                self._after_transport_failure(exc, method, url_path, attempt, management, pause)
                continue
            except Exception as exc:
                if not mutation:
                    raise
                self._log(t_send, t_mono, method, url_path, None, None)
                reason = f"the transport failed ({type(exc).__name__})"
                raise OutcomeUnknown(method, url_path, reason) from None
            try:
                retry = self._answered(response, t_send, t_mono, method, url_path, attempt,
                                       management, pause)
            except (Throttled, OutcomeUnknown):
                raise
            except Exception as exc:
                if not mutation:
                    raise
                reason = f"the answer could not be handled ({type(exc).__name__})"
                raise OutcomeUnknown(method, url_path, reason, _status_int(response)) from None
            if not retry:
                return response

    def _answered(
        self,
        response: Response,
        t_send: float,
        t_mono: float,
        method: str,
        url_path: str,
        attempt: int,
        management: bool,
        pause: bool,
    ) -> bool:
        """Log an answer, learn from its headers, and say whether to send again (after a nap).

        The api log line comes first and the header parsing feeding it never raises, so a
        malformed header can cost neither the log line nor the answer; _observe never raises.
        """
        t_recv = self._clock.time()
        limits = _parse_limits(response)
        windows = _merge_windows(*limits) or None
        self._log(t_send, t_mono, method, url_path, response.status, windows)
        self._observe(response, management, limits, t_send, t_recv)
        return self._retry_after_answer(response, method, url_path, attempt, management, pause)

    def _after_transport_failure(
        self,
        exc: BaseException,
        method: str,
        url_path: str,
        attempt: int,
        management: bool,
        pause: bool,
    ) -> None:
        """Raise for a request that got no answer, unless a GET may try again (after a nap).

        A lost answer to a mutation is OutcomeUnknown: the change may have been applied.
        """
        failure = _as_transport_error(exc)
        reason = self._scrub(str(failure))
        if method != "GET":
            raise OutcomeUnknown(method, url_path, reason) from None
        may_retry = failure.retryable and attempt < self._max_tries
        if not (may_retry and self._nap(self._backoff(attempt), management, pause)):
            message = f"{method} {url_path}: {reason} (after {attempt} tries)"
            raise type(failure)(message) from None

    def _retry_after_answer(
        self,
        response: Response,
        method: str,
        url_path: str,
        attempt: int,
        management: bool,
        pause: bool,
    ) -> bool:
        """True to send again (after a nap), False to hand the answer to the caller.

        - 429: GETs are retried while tries and the sleep budget last; otherwise Throttled,
          for mutations at once (RunPod refused them, so nothing changed and nothing is
          retried here).
        - 5xx: GETs are retried while tries and the budget last; then the caller sees it.
        """
        status = response.status
        get_may_retry = method == "GET" and attempt < self._max_tries
        if status == 429:
            delay = self._retry_delay(response, attempt)
            if get_may_retry and self._nap(delay, management, pause):
                return True
            wait = max(delay, self._blocked_s(management, pause))
            raise Throttled(wait, url_path, method=method, status=429)
        if 500 <= status <= 599 and get_may_retry:
            return self._nap(self._retry_delay(response, attempt), management, pause)
        return False

    # ---- internals: sleeping and rate limits -------------------------------------------

    def _wait_to_send(self, method: str, url_path: str, management: bool, pause: bool) -> None:
        """Wait out a 429 hold and, unless skipped, the pre-emptive pause, within the budget."""
        wait = self._blocked_s(management, pause)
        if wait <= 0.0:
            return
        if wait > self._budget_left():
            raise Throttled(wait, url_path, method=method)
        self._sleep(wait)

    def _nap(self, delay_s: float, management: bool, pause: bool) -> bool:
        """Sleep before a retry if the whole wait (delay, hold, pause) fits the budget."""
        wait = max(delay_s, self._blocked_s(management, pause))
        if wait > self._budget_left():
            return False
        self._sleep(wait)
        return True

    def _blocked_s(self, management: bool, pause: bool) -> float:
        """Seconds until a request may go: the 429 hold, plus the pause unless skipped."""
        if not management:
            return 0.0
        hold = self._hold_until.remaining(self._clock)
        return max(hold, self._pause_until.remaining(self._clock)) if pause else hold

    def _budget_left(self) -> float:
        return max(0.0, self._call_max_sleep_s - self._slept_s)

    def _sleep(self, seconds: float) -> None:
        if seconds > 0:
            self._clock.sleep(seconds)
            self._slept_s += seconds

    def _observe(
        self,
        response: Response,
        management: bool,
        limits: tuple[dict[str, dict[str, int | float]], dict[str, dict[str, int | float]]],
        t_send: float,
        t_recv: float,
    ) -> None:
        """Learn from an answer's headers. Never raises: the answer matters more than its headers.

        - Date (either host): the newest parseable one becomes ``last_date`` (A4).
        - Management host: the pause is recomputed from the newest RateLimit header (the
          freshest view of every window); an answer without one leaves it unchanged, because a
          gateway error may carry no headers. Quotas are remembered, so one answer without
          RateLimit-Policy does not drop the floor to 3. A 429's Retry-After (when above 0)
          holds every management call. Job-API rate-limit headers are only logged.
        """
        try:
            date = parse_http_date(response.header("Date"))
            if date is not None:
                self.last_date = DateSample(t_send, t_recv, date)
        except Exception:  # noqa: BLE001 - a malformed header must not hide an answer
            pass
        if not management:
            return
        try:
            windows, policy = limits
            self.last_ratelimit = _merge_windows(windows, policy) or None
            for name, params in policy.items():
                if "q" in params:
                    self._quota[name] = float(params["q"])
            if windows:
                self._pause_until = self._pause_deadline(windows)
            if response.status == 429:
                retry_after = parse_retry_after(response.header("Retry-After"), self._clock.time())
                if retry_after is not None:
                    self._hold_until = _Deadline.after(self._clock, retry_after)
        except Exception:  # noqa: BLE001 - as above
            pass

    def _pause_deadline(self, windows: dict[str, dict[str, int | float]]) -> _Deadline:
        """t + 1 s of every window below its floor (the latest of them), as a deadline.

        The latest reset wins: pausing only until the earliest would leave the other low
        window still below its floor.
        """
        waits = [
            min(max(float(params["t"]), 0.0) + 1.0, _MAX_WAIT_S)
            for name, params in windows.items()
            if "r" in params and "t" in params and params["r"] < self._floor(name)
        ]
        return _Deadline.after(self._clock, max(waits)) if waits else _PASSED

    def _floor(self, window: str) -> int:
        """max(3, ceil(floor_fraction * q)); 3 while the window's quota is unknown."""
        quota = self._quota.get(window)
        if quota is None:
            return MIN_REMAINING
        # round() first: 0.2 * q can land a hair above an integer and ceil would add one.
        return max(MIN_REMAINING, math.ceil(round(self._floor_fraction * quota, 9)))

    def _retry_delay(self, response: Response, attempt: int) -> float:
        """max(Retry-After, backoff) (A3): a short Retry-After never undercuts the backoff."""
        backoff = self._backoff(attempt)
        retry_after = parse_retry_after(response.header("Retry-After"), self._clock.time())
        return backoff if retry_after is None else max(retry_after, backoff)

    def _backoff(self, attempt: int) -> float:
        """base * 2^(attempt-1), capped, plus up to 25% jitter from the seeded generator."""
        nominal = min(self._backoff_cap_s, self._backoff_base_s * 2 ** (attempt - 1))
        return nominal * (1.0 + 0.25 * self._rng.random())

    # ---- internals: logging, encoding, errors ------------------------------------------

    def _log(
        self,
        t_wall: float,
        t_mono: float,
        method: str,
        url_path: str,
        status: int | None,
        windows: dict[str, dict[str, int | float]] | None,
    ) -> None:
        """Append {t, method, path, status, ms, ratelimit}: never bodies, headers or the key."""
        if self._api_log is None:
            return
        try:
            record = {
                "t": round(t_wall, 3),
                "method": method,
                "path": self._scrub(url_path),
                "status": status,
                "ms": round((self._clock.monotonic() - t_mono) * 1000.0, 1),
                "ratelimit": windows or None,
            }
            self._api_log.append(record)
        except Exception:  # noqa: BLE001
            # A failed diagnostic write must never hide the outcome of a request already sent:
            # raising here after a 201 would lose the id of an endpoint that now exists.
            self.api_log_failures += 1

    def _url(self, base: str, path: str, query: dict[str, str] | None) -> str:
        url = base + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        if self._key in url:
            raise ValueError("refusing to build a URL that contains the API key")
        return url

    def _encode(self, body: dict[str, Any] | None, base: str) -> bytes | None:
        """JSON-encode a body, refusing NaN, oversize bodies and any body holding the key."""
        if body is None:
            return None
        try:
            data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"request body is not plain JSON ({type(exc).__name__})") from None
        limit = MAX_MANAGEMENT_BODY_BYTES if base == MANAGEMENT_BASE else MAX_JOB_BODY_BYTES
        if len(data) > limit:
            raise ValueError(f"request body is {len(data)} bytes; the API accepts at most {limit}")
        if self._key.encode("utf-8") in data:
            # For example the key copied into an endpoint env: RunPod would then echo it in
            # plaintext to every reader of the endpoint list.
            raise ValueError("refusing to send a request body that contains the API key")
        return data

    def _headers(self, has_body: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _error(
        self, response: Response, method: str, url_path: str, *, quiet: bool = False
    ) -> ApiError:
        detail = (None if quiet else self._problem(response)) or f"HTTP {response.status}"
        return ApiError(response.status, url_path, detail, method=method)

    def _problem(self, response: Response) -> str | None:
        """The problem text of an answer, or None: never the raw body.

        Only the first non-empty string among the detail, title, message and error fields of a
        JSON object is used, after strip_env, scrubbed of the key and clipped. Error and
        odd-status bodies can carry endpoint objects with production env, or arrays of
        validation messages quoting the values sent, so nothing else is echoed.
        """
        parsed, value = _loads(response.body[:_MAX_ERROR_BODY_BYTES])
        if not parsed or not isinstance(value, dict):
            return None
        value = strip_env(value)
        for name in _PROBLEM_FIELDS:
            text = value.get(name)
            if isinstance(text, str) and text.strip():
                return _clip(self._scrub(text.strip()), _MAX_DETAIL_CHARS)
        return None

    def _scrub(self, text: str) -> str:
        return keys.redact(text, self._secrets)


# --------------------------------------------------------------------------------------------
# Real transport
# --------------------------------------------------------------------------------------------


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Hand 3xx answers back to the caller instead of following them.

    urllib would resend the Authorization header to whatever host a Location names, and turn
    a redirected POST into a GET. RunPod's API does not redirect, so a 3xx is just an error
    (for a mutation, an unknown outcome: a 303 follows a processed request).
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


_DEADLINE_ATTR = "s2zb_deadline"  # the attribute _send puts on urllib's Request for the handler


class _HeadDeadlineIO(io.RawIOBase):
    """The raw reader under an answer's http.client response [AD117].

    Until http.client has read the status line and the headers (`head` true), every recv waits at
    most the time left before the request's deadline, then at most _LATE_READ_TIMEOUT_S per read
    for at most _LATE_READ_GRACE_S in all (the body's grace): a head already buffered is still
    read, but a trickled status line or header cannot stretch the call. Afterwards it reads with
    whatever timeout UrllibTransport._read set on the socket. `raw` is the socket.SocketIO that
    makefile() built, so _response_socket still finds the socket, and the socket's reference
    count keeps it open until the response is closed.
    """

    def __init__(self, raw: Any, deadline: float) -> None:
        super().__init__()
        self.raw = raw
        self.deadline = deadline
        self.head = True
        self._late_until: float | None = None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int | None:
        if self.head:
            _set_timeout(getattr(self.raw, "_sock", None), self._head_wait())
        return cast(int | None, self.raw.readinto(buffer))

    def _head_wait(self) -> float:
        now = _monotonic()
        if now < self.deadline:
            return max(self.deadline - now, _LATE_READ_TIMEOUT_S)
        if self._late_until is None:
            self._late_until = now + _LATE_READ_GRACE_S
        elif now > self._late_until:
            raise TransportTimeout("the answer's status line and headers were not complete within the timeout")
        return _LATE_READ_TIMEOUT_S

    def fileno(self) -> int:
        return cast(int, self.raw.fileno())

    def close(self) -> None:
        if not self.closed:
            try:
                self.raw.close()
            finally:
                super().close()


class _DeadlineHTTPResponse(http.client.HTTPResponse):
    """http.client's response, its head read under the request's deadline (_HeadDeadlineIO) [AD117]."""

    def __init__(self, sock: Any, *args: Any, deadline: float, **kwargs: Any) -> None:
        super().__init__(sock, *args, **kwargs)
        self._head_io = _HeadDeadlineIO(self.fp.detach(), deadline)
        self.fp = io.BufferedReader(self._head_io)

    def begin(self) -> None:
        try:
            super().begin()
        finally:
            self._head_io.head = False


class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
    """http.client's HTTPS connection under one deadline for the whole exchange [AD117]: the TCP
    connect waits at most the time left, the TLS handshake at most what is left after the
    connect, and the answer's status line and headers are read through _HeadDeadlineIO (the body
    through UrllibTransport._read). Each wait is at least _LATE_READ_TIMEOUT_S. Name resolution
    (getaddrinfo) has no timeout of its own."""

    def __init__(self, host: str, *, deadline: float | None = None, **kwargs: Any) -> None:
        super().__init__(host, **kwargs)
        self._deadline = deadline
        if deadline is not None:
            self.response_class = functools.partial(_DeadlineHTTPResponse, deadline=deadline)  # type: ignore[assignment]
            create = self._create_connection

            def bounded(address: Any, timeout: Any = None, source_address: Any = None) -> socket.socket:
                sock = create(address, self._time_left(), source_address)
                sock.settimeout(self._time_left())  # the TLS handshake gets what is left
                return cast(socket.socket, sock)

            self._create_connection = bounded

    def _time_left(self) -> float:
        deadline = self._deadline if self._deadline is not None else _monotonic()
        return max(deadline - _monotonic(), _LATE_READ_TIMEOUT_S)


class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
    """urllib's HTTPS handler, opening a _DeadlineHTTPSConnection with the deadline that
    UrllibTransport._send puts on the request [AD117]."""

    connection_class: Any = _DeadlineHTTPSConnection

    def https_open(self, req: urllib.request.Request) -> Any:
        factory = functools.partial(self.connection_class, deadline=getattr(req, _DEADLINE_ATTR, None))
        return self.do_open(factory, req, context=self._context)


class UrllibTransport:
    """The real transport: urllib over verified TLS, bounded in time and size.

    - Only https URLs on RunPod's API hosts are sent, so the key cannot go anywhere else.
    - TLS uses a default context (CA and hostname verification on); a context with either
      turned off is refused.
    - Time (A3, AD117): one deadline per request bounds the whole exchange. The TCP connect waits
      at most the time left, the TLS handshake at most what is left after it, and every read of
      the status line, the headers and the body at most the time left (the socket timeout is set
      before every read, and each read makes one system call), so a trickled head or body cannot
      stretch a call; past the deadline a read waits _LATE_READ_TIMEOUT_S, for at most
      _LATE_READ_GRACE_S in all, so an answer already buffered (a head or a body that is complete:
      EOF, or Content-Length bytes) is never discarded at the deadline, because that would turn an
      answered mutation into an unknown outcome. Name resolution has no timeout of its own.
    - A final status below 200 (102 Processing, 103 Early Hints: http.client skips only 100)
      raises TransportError: the real answer behind it was never read.
    - Size: a response over the cap raises ResponseTooLarge instead of filling memory.
    - Redirects are never followed.
    - Proxies: none by default. Environment (HTTPS_PROXY) and macOS system proxies are
      ignored, so a proxy left in the shell cannot see the Bearer key in front of a CA it
      controls. ``use_env_proxies=True`` restores urllib's standard handling.
    """

    def __init__(
        self,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        *,
        context: ssl.SSLContext | None = None,
        use_env_proxies: bool = False,
        allowed_hosts: frozenset[str] = RUNPOD_HOSTS,
    ) -> None:
        ctx = context if context is not None else ssl.create_default_context()
        if ctx.verify_mode != ssl.CERT_REQUIRED or not ctx.check_hostname:
            raise ValueError("TLS certificate and hostname verification must stay on")
        self._timeout_s = float(timeout_s)
        self._max_bytes = int(max_response_bytes)
        self._allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        # An explicit handler list: no file://, ftp://, data: or plain http:// handlers at all.
        self._opener = urllib.request.OpenerDirector()
        for handler in (
            urllib.request.ProxyHandler(None if use_env_proxies else {}),
            urllib.request.UnknownHandler(),
            _DeadlineHTTPSHandler(context=ctx),
            _RefuseRedirects(),
            urllib.request.HTTPDefaultErrorHandler(),
            urllib.request.HTTPErrorProcessor(),
        ):
            self._opener.add_handler(handler)

    def __call__(self, request: Request) -> Response:
        self._check(request)
        timeout = self._timeout_s  # a ceiling: a request may ask for less, never more
        if request.timeout_s > 0:
            timeout = min(request.timeout_s, self._timeout_s)
        try:
            return self._send(request, timeout)
        except TransportError:
            raise
        except urllib.error.URLError as err:
            raise _transport_error_from(err.reason, timeout) from None
        except (http.client.HTTPException, OSError) as err:
            raise _transport_error_from(err, timeout) from None

    def _check(self, request: Request) -> None:
        """Refuse what could leak the key: wrong scheme or host, key in the URL, bad headers."""
        if request.method not in _METHODS:
            raise ValueError(f"unsupported HTTP method {request.method!r}")
        parts = urllib.parse.urlsplit(request.url)
        if parts.scheme != "https":
            raise ValueError("only https:// URLs are allowed")
        if parts.username is not None or parts.password is not None:
            raise ValueError("credentials in URLs are not allowed")
        if (parts.hostname or "").lower() not in self._allowed_hosts:
            raise ValueError("refusing to send a request to a host outside the RunPod API")
        for name, value in request.headers.items():
            strings = isinstance(name, str) and isinstance(value, str)
            if not strings or _has_control(name + value):
                raise ValueError(f"header {name!r} has an invalid name or value")
        token = _bearer_token(request.headers)
        if token and token in request.url:
            raise ValueError("refusing to send the API key in a URL")

    def _send(self, request: Request, timeout: float) -> Response:
        deadline = _monotonic() + timeout
        req = urllib.request.Request(
            request.url, data=request.body, headers=dict(request.headers), method=request.method
        )
        setattr(req, _DEADLINE_ATTR, deadline)  # connect, handshake and head share it [AD117]
        try:
            resp = self._opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as err:
            # An HTTP error status is still an answer; the client decides what it means.
            if err.fp is None:
                _refuse_interim(err.code)
                return Response(err.code, _header_dict(err.headers), b"")
            resp = err
        try:
            status = resp.code if isinstance(resp, urllib.error.HTTPError) else resp.status
            _refuse_interim(status)
            return Response(status, _header_dict(resp.headers), self._read(resp, deadline))
        finally:
            resp.close()

    def _read(self, resp: Any, deadline: float) -> bytes:
        """The body, capped in size; complete answers are kept however late they arrive.

        Before the deadline each read waits at most the time left. Once it has passed, reads
        wait at most _LATE_READ_TIMEOUT_S each, for at most _LATE_READ_GRACE_S in all: enough to
        collect a body that is already in the socket buffer (headers that arrived late, a large
        answer read in several chunks), never enough for a trickle to stretch the call. A
        Content-Length that EOF cuts short is a TransportError, not a shorter body.
        """
        headers = resp.headers if resp.headers is not None else {}
        declared = (headers.get("Content-Length") or "").strip()
        expected = int(declared) if declared.isascii() and declared.isdigit() else None
        if expected is not None and getattr(resp, "chunked", False) is True:
            expected = None  # http.client ignores Content-Length for a chunked body
        if expected is not None and expected > self._max_bytes:
            raise ResponseTooLarge(f"response declares {expected} bytes; cap {self._max_bytes}")
        read = getattr(resp, "read1", None)
        if not callable(read):
            read = resp.read
        sock = _response_socket(resp)
        chunks: list[bytes] = []
        total = 0
        late_until: float | None = None
        while expected is None or total < expected:
            now = _monotonic()
            if now >= deadline:
                if late_until is None:
                    late_until = now + _LATE_READ_GRACE_S
                elif now > late_until:
                    raise TransportTimeout("response body not complete within the timeout")
                wait = _LATE_READ_TIMEOUT_S
            else:
                wait = max(deadline - now, _LATE_READ_TIMEOUT_S)
            _set_timeout(sock, wait)
            try:
                chunk = read(_READ_CHUNK)
            except TimeoutError:
                raise TransportTimeout("response body not complete within the timeout") from None
            if not chunk:
                if expected is not None:
                    raise TransportError(
                        f"the connection closed after {total} of {expected} body bytes"
                    )
                break
            total += len(chunk)
            if total > self._max_bytes:
                raise ResponseTooLarge(f"response exceeds the {self._max_bytes}-byte cap")
            chunks.append(chunk)
        return b"".join(chunks)


def _refuse_interim(status: object) -> None:
    """A final status below 200 means the real answer was never read (A3)."""
    if isinstance(status, int) and status < 200:
        raise TransportError(f"interim HTTP status {status}: the final answer was not read")


def _response_socket(resp: Any) -> socket.socket | None:
    """The socket under an http.client response (or an HTTPError wrapping one), else None.

    urllib's response keeps a BufferedReader in ``fp`` (an HTTPError keeps the response
    there), whose ``raw`` SocketIO keeps the (TLS) socket in ``_sock``. Test doubles have none,
    and then the read keeps whatever timeout the socket had.
    """
    frontier: list[Any] = [resp]
    for _ in range(6):
        found: list[Any] = []
        for obj in frontier:
            for name in ("fp", "raw", "_sock"):
                try:
                    child = getattr(obj, name, None)
                except Exception:  # noqa: BLE001 - a wrapper's __getattr__ may raise anything
                    child = None
                if isinstance(child, socket.socket):
                    return child
                if child is not None:
                    found.append(child)
        frontier = found
        if not frontier:
            break
    return None


def _set_timeout(sock: socket.socket | None, seconds: float) -> None:
    if sock is None:
        return
    try:
        sock.settimeout(seconds)
    except (OSError, ValueError):
        pass  # a closed socket: the read that follows reports it


# --------------------------------------------------------------------------------------------
# Private helpers
# --------------------------------------------------------------------------------------------


def _check_key(key: object) -> None:
    """Refuse keys that would corrupt the Authorization header. Never echoes the value."""
    if not isinstance(key, str) or not key:
        raise ValueError("API key is missing")
    bad_chars = not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)
    if len(key) > 4096 or bad_chars:
        raise ValueError(
            "API key has an invalid format (whitespace, control or non-ASCII characters, "
            "or longer than 4096 characters)"
        )


def _check_guard(guard: object) -> None:
    """Refuse a guard that lacks any of the three hooks: a missing hook would skip a check."""
    hooks = ("check", "check_body", "verify_live")
    if guard is None or not all(callable(getattr(guard, hook, None)) for hook in hooks):
        raise TypeError(
            "RunPodClient needs a guard with check(op, endpoint_id), check_body(op, body) "
            "and verify_live(endpoint_id, obj)"
        )


def _secret_variants(key: str) -> list[str]:
    """The key, then every 12-character slice of it.

    Error bodies sometimes echo a credential truncated or masked; redacting slices as well as
    the whole key keeps such partial echoes out of exceptions and logs. Short keys (tests)
    are redacted whole only, so slices cannot match ordinary text by accident.
    """
    if len(key) < 16:
        return [key]
    return [key] + [key[i : i + _FRAGMENT] for i in range(len(key) - _FRAGMENT + 1)]


def _finite(value: object) -> float | None:
    """A finite int or float (not bool) as a float, else None. Never raises (huge ints too)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _is_number_in(value: object, low: float, high: float) -> bool:
    """A finite int or float (not bool) within [low, high]."""
    number = _finite(value)
    return number is not None and low <= number <= high


def _is_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and _ID_RE.fullmatch(value) is not None


def _segment(value: object, what: str) -> str:
    """An id that is safe as one URL path segment. The value is not echoed: it might be a secret."""
    if not _is_id(value):
        raise ValueError(f"invalid {what}: expected 1-128 characters from [A-Za-z0-9_-]")
    return value


def _endpoint_path(eid: object) -> str:
    return f"/serverless/{_segment(eid, 'endpoint id')}"


def _require_dict(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a JSON object (dict)")
    return value


def _json_copy(value: object, what: str) -> dict[str, Any]:
    """A deep, JSON-normalised copy of a request body.

    Normalising first means the guard judges the same JSON that goes on the wire, and a body
    that is not plain JSON (NaN, sets, objects) is refused before the guard runs.
    """
    obj = _require_dict(value, what)
    try:
        return json.loads(json.dumps(obj, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{what} is not plain JSON ({type(exc).__name__})") from None


def _job_policy(policy: object) -> dict[str, int]:
    """Exactly {"ttl", "executionTimeout"}: integer milliseconds within RunPod's ranges.

    Anything else (a missing key, lowPriority, a float, a bool, a value out of range) is a
    ValueError before sending: a job without a TTL would wait for a worker for 24 h.
    """
    if not isinstance(policy, dict) or set(policy) != set(_POLICY_BOUNDS):
        raise ValueError('policy must be exactly {"ttl": ms, "executionTimeout": ms}')
    for name, (low, high) in _POLICY_BOUNDS.items():
        value = policy[name]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"policy.{name} must be an integer number of ms from {low} to {high}")
    return {name: policy[name] for name in _POLICY_BOUNDS}


def _page_items(
    items: object, list_key: str, url_path: str, *, require_ids: bool
) -> list[dict[str, Any]]:
    """A page's list of objects; with ``require_ids`` each must carry a well-formed id."""
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise UnexpectedResponse(200, url_path, f"response has no '{list_key}' list of objects")
    if require_ids and not all(_is_id(item.get("id")) for item in items):
        raise UnexpectedResponse(200, url_path, f"an item in '{list_key}' has no valid id")
    return items


def _next_cursor(pagination: object, seen: set[str], url_path: str) -> str | None:
    """A1's strict rule for one page's pagination object: None to stop, else the cursor to follow.

    Stop only on ``hasNextPage`` false with ``nextCursor`` null or absent; follow only
    ``hasNextPage`` true with a non-empty string cursor not seen before; refuse anything else
    (another key, a missing or non-bool flag, a last page that names a cursor), because a
    renamed flag or a moved cursor would otherwise end the walk on page 1.
    """
    if not isinstance(pagination, dict) or not set(pagination) <= _PAGINATION_KEYS:
        detail = "pagination is not an object of nextCursor and hasNextPage"
        raise UnexpectedResponse(200, url_path, detail)
    has_next = pagination.get("hasNextPage")
    if not isinstance(has_next, bool):
        raise UnexpectedResponse(200, url_path, "pagination.hasNextPage is missing or not a bool")
    cursor = pagination.get("nextCursor")
    if not has_next:
        if cursor is not None:
            raise UnexpectedResponse(200, url_path, "the last page names a next cursor")
        return None
    if not isinstance(cursor, str) or not cursor:
        raise UnexpectedResponse(200, url_path, "hasNextPage is true without a next cursor")
    if cursor in seen:
        raise UnexpectedResponse(200, url_path, "pagination repeated a cursor")
    return cursor


def _inventory_row(item: dict[str, Any]) -> dict[str, Any]:
    """{id, name, workers: {min, max, idleTimeout}} of one listed endpoint; nothing else.

    Non-scalar values become None, so a malformed row fails the guard's own checks instead of
    carrying a nested object out of the list. idleTimeout feeds the production snapshot (L10).
    """
    workers = item.get("workers")
    workers = workers if isinstance(workers, dict) else {}
    return {
        "id": item["id"],
        "name": _scalar(item.get("name")),
        "workers": {
            "min": _scalar(workers.get("min")),
            "max": _scalar(workers.get("max")),
            "idleTimeout": _scalar(workers.get("idleTimeout")),
        },
    }


def _scalar(value: Any) -> Any:
    return value if value is None or isinstance(value, (str, int, float)) else None


def _check_workers_body(obj: dict[str, Any], url_path: str) -> None:
    """A2 for a /workers answer: one complete page of worker rows."""
    signals = sorted(_NEXT_PAGE_SIGNALS & set(obj))
    if signals:
        detail = f"the worker list signals another page ({signals[0]})"
        raise UnexpectedResponse(200, url_path, detail)
    workers = obj.get("workers")
    if not isinstance(workers, list) or not all(isinstance(row, dict) for row in workers):
        raise UnexpectedResponse(200, url_path, "response has no 'workers' list of objects")
    summary = obj.get("summary")
    has_total = isinstance(summary, dict) and "total" in summary
    if has_total and _finite(summary["total"]) != len(workers):
        detail = "summary.total differs from the number of worker rows"
        raise UnexpectedResponse(200, url_path, detail)


def _redact_env(value: Any) -> Any:
    """A copy of a JSON value with every env value replaced by "<sha256:hex>", at any depth.

    The same format as bodies.redact_body (kept here so the client depends on no other bench
    module): a string value is hashed as its UTF-8 bytes, any other value as its sorted JSON,
    and an env that is not an object is hashed whole, so an odd shape cannot leak values.
    Iterative, so no nesting depth can raise RecursionError.
    """
    return _copy_json(value, _hash_env)


def _copy_json(value: Any, on_env: Callable[[Any], Any] | None) -> Any:
    """A copy of a parsed JSON value whose ``env`` keys are dropped (``on_env`` None) or
    replaced by ``on_env(value)``, at any depth.

    Iterative with an explicit stack: an answer nested a thousand deep parses in C but would
    overflow Python's recursion limit in a recursive walk, after the server had answered.
    """
    holder: list[Any] = [None]
    stack: list[tuple[Any, Any, Any]] = [(value, holder, 0)]
    while stack:
        source, parent, slot = stack.pop()
        if isinstance(source, dict):
            out: dict[Any, Any] = {}
            for key, item in source.items():
                if key == "env":
                    if on_env is not None:
                        out[key] = on_env(item)
                    continue
                out[key] = None  # a placeholder keeps the key order
                stack.append((item, out, key))
            parent[slot] = out
        elif isinstance(source, list):
            items: list[Any] = [None] * len(source)
            for index, item in enumerate(source):
                stack.append((item, items, index))
            parent[slot] = items
        else:
            parent[slot] = source
    return holder[0]


def _hash_env(env: Any) -> Any:
    if env is None:
        return None
    if isinstance(env, dict):
        return {k: _sha256_marker(v) for k, v in env.items()}
    return _sha256_marker(env)


def _sha256_marker(value: Any) -> str:
    """bodies.redact_body's marker. Never raises: a lone surrogate (an echoed ``\\ud800``) is
    hashed with surrogatepass, and a value too deep to serialise gets a fixed marker text."""
    if isinstance(value, str):
        data = value.encode("utf-8", "surrogatepass")
    else:
        try:
            data = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
        except (RecursionError, ValueError, TypeError):
            data = b"<an env value too deep to serialise>"
    return "<sha256:" + hashlib.sha256(data).hexdigest() + ">"


def _url_path(base: str, path: str) -> str:
    return urllib.parse.urlsplit(base).path + path


def _billing_query(
    eid: str | None,
    bucket: str,
    start: float | str | datetime | None,
    end: float | str | datetime | None,
    last_n: int | None,
) -> dict[str, str]:
    if bucket not in _BUCKETS:
        raise ValueError(f"bucket must be one of {sorted(_BUCKETS)}")
    if last_n is not None:
        if start is not None or end is not None:
            raise ValueError("last_n cannot be combined with start or end (RunPod refuses it)")
        if isinstance(last_n, bool) or not isinstance(last_n, int) or last_n < 1:
            raise ValueError("last_n must be an integer of at least 1")
    query: dict[str, str] = {}
    if eid is not None:
        query["serverlessId"] = _segment(eid, "endpoint id")
    query["bucketSize"] = bucket
    if start is not None:
        query["startTime"] = _rfc3339(start, round_up=False)
    if end is not None:
        query["endTime"] = _rfc3339(end, round_up=True)
    if last_n is not None:
        query["lastN"] = str(last_n)
    return query


def _billing_read(
    response: Response, url_path: str, query: dict[str, str], eid: str | None
) -> BillingRead:
    """Check the documented shape (A2), then keep the exact body and the hash of its bytes."""
    obj = _json_object(response, url_path)  # also proves the body is valid UTF-8
    records = obj.get("records")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        detail = "response has no 'records' list of objects"
        raise UnexpectedResponse(response.status, url_path, detail)
    _check_bill_pages(obj, url_path)
    if eid is not None:
        _check_bill_owner(obj, records, eid, url_path)
    return BillingRead(
        records=records,
        raw_text=response.body.decode("utf-8"),
        sha256=hashlib.sha256(response.body).hexdigest(),
        query=dict(query),
    )


def _check_bill_pages(obj: dict[str, Any], url_path: str) -> None:
    """A bill is one page: a pagination object must follow A1's rule and name no next page.

    The documented billing body has no pagination. A stored read keeps one exact body and its
    hash, so a bill with another page cannot be stored whole: it is refused instead of being
    stored short (which would understate the bill).
    """
    if "nextCursor" in obj or "hasNextPage" in obj:
        detail = "the bill signals another page outside a pagination object"
        raise UnexpectedResponse(200, url_path, detail)
    if "pagination" in obj and _next_cursor(obj["pagination"], set(), url_path) is not None:
        detail = "the bill has another page; a stored read holds one body"
        raise UnexpectedResponse(200, url_path, detail)


def _check_bill_owner(
    obj: dict[str, Any], records: list[dict[str, Any]], eid: str, url_path: str
) -> None:
    """A2: a per-endpoint read belongs to that endpoint, and its metadata agrees with it.

    Each check fails closed: a record of another endpoint would be billed to this run, and a
    count or total that disagrees with the records means the read is incomplete.
    """
    if any(record.get("serverlessId") != eid for record in records):
        detail = "a record has no serverlessId or names another endpoint"
        raise UnexpectedResponse(200, url_path, detail)
    if "metadata" not in obj:
        return
    metadata = obj["metadata"]
    if not isinstance(metadata, dict):
        raise UnexpectedResponse(200, url_path, "metadata is not an object")
    if "query" in metadata:
        echoed = metadata["query"]
        if not isinstance(echoed, dict):
            raise UnexpectedResponse(200, url_path, "metadata.query is not an object")
        if "serverlessId" in echoed and echoed["serverlessId"] != eid:
            detail = "metadata.query.serverlessId names another endpoint"
            raise UnexpectedResponse(200, url_path, detail)
    if "recordCount" in metadata and _finite(metadata["recordCount"]) != len(records):
        detail = "metadata.recordCount differs from the number of records"
        raise UnexpectedResponse(200, url_path, detail)
    if "totals" in metadata:
        _check_bill_total(metadata["totals"], records, url_path)


def _check_bill_total(totals: object, records: list[dict[str, Any]], url_path: str) -> None:
    """metadata.totals.totalAmount, when present, equals the records' sum within the tolerance."""
    if not isinstance(totals, dict):
        raise UnexpectedResponse(200, url_path, "metadata.totals is not an object")
    if "totalAmount" not in totals:
        return
    total = _finite(totals["totalAmount"])
    amounts = [_finite(record.get("totalAmount")) for record in records]
    if total is None or any(amount is None for amount in amounts):
        raise UnexpectedResponse(200, url_path, "a totalAmount in the bill is not a finite number")
    tolerance = constants.BILLING_TOTALS_TOLERANCE_USD * max(1, len(records))
    if abs(total - math.fsum(a for a in amounts if a is not None)) > tolerance:
        detail = "metadata.totals.totalAmount differs from the records' sum"
        raise UnexpectedResponse(200, url_path, detail)


def _account_id_of(response: Response, url_path: str) -> str:
    """The ``id`` of the account answer. The rest of the body (the e-mail address) is dropped
    here and never reaches an exception: the details below are fixed texts, and no parse error
    (which would hold the whole body) is chained to them."""
    parsed, value = _loads(response.body)
    if not parsed or not isinstance(value, dict):
        raise UnexpectedResponse(200, url_path, "the account answer is not a JSON object")
    account = value.get("id")
    if not isinstance(account, str) or not account.strip():
        raise UnexpectedResponse(200, url_path, "the account answer has no usable id")
    return account


def _rfc3339(value: float | str | datetime, *, round_up: bool) -> str:
    """UTC, whole seconds, ``Z`` suffix. A time without an offset is refused, not guessed.

    A naive time would silently be read in the laptop's zone and shift the window by hours.
    The start is floored and the (exclusive) end is ceiled, so the window never shrinks.
    """
    if isinstance(value, bool):
        raise ValueError("billing times must be epoch seconds, a datetime or an RFC 3339 string")
    if isinstance(value, (int, float)):
        ts = float(value)
    elif isinstance(value, (str, datetime)):
        try:
            parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.strip())
        except ValueError:
            raise ValueError("billing times must be RFC 3339 with an offset") from None
        if parsed.tzinfo is None:
            raise ValueError("billing times need an explicit UTC offset or Z")
        ts = parsed.timestamp()
    else:
        raise ValueError("billing times must be epoch seconds, a datetime or an RFC 3339 string")
    if not math.isfinite(ts):
        raise ValueError("billing time is not finite")
    whole = math.ceil(ts) if round_up else math.floor(ts)
    return utc_iso(float(whole))[:19] + "Z"


def _json_object(response: Response, url_path: str) -> dict[str, Any]:
    parsed, value = _loads(response.body)
    if not parsed:
        raise UnexpectedResponse(response.status, url_path, "response body is not valid JSON")
    if not isinstance(value, dict):
        raise UnexpectedResponse(response.status, url_path, "response body is not a JSON object")
    return value


def _loads(raw: bytes) -> tuple[bool, Any]:
    """(True, value) for a body _strict_json accepts, else (False, None).

    The parse error is dropped here, so no exception raised afterwards carries it as its
    context: a JSONDecodeError keeps the whole document (other endpoints' env, an e-mail).
    """
    try:
        return True, _strict_json(raw)
    except ValueError:
        return False, None


def _is_api_not_found(response: Response) -> bool:
    """True when a 404's body is the API's error object (ARCHITECTURE "404 bodies", AD31).

    That is a JSON object with a non-empty string in at least one of detail, title, message and
    error, and ``status`` equal to 404 when present: the management API's problem+json and the
    job API's ``{"error": ...}``. An edge or router 404 (empty, HTML, plain text, a JSON
    non-object) is not, so it can never prove a deletion or close a job as lost.
    """
    parsed, value = _loads(response.body)
    if not parsed or not isinstance(value, dict):
        return False
    if "status" in value and _finite(value["status"]) != 404.0:
        return False
    return any(isinstance(value.get(name), str) and value[name].strip() for name in _PROBLEM_FIELDS)


def _strict_json(raw: bytes) -> Any:
    """Parse UTF-8 JSON, rejecting duplicate keys and NaN/Infinity; only ValueError escapes.

    A body with two "id" fields is ambiguous, and different readers might pick different
    ones; the repo's ops tooling refuses both for the same reason. Nesting deeper than the
    parser allows is a ValueError too, never a RecursionError after an answer arrived.
    """

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("duplicate key in JSON object")
            obj[k] = v
        return obj

    def no_constants(name: str) -> Any:
        raise ValueError("non-finite number in JSON")

    try:
        text = raw.decode("utf-8")
        return json.loads(text, object_pairs_hook=unique, parse_constant=no_constants)
    except RecursionError:
        raise ValueError("JSON nested too deeply") from None


def _parse_limits(
    response: Response,
) -> tuple[dict[str, dict[str, int | float]], dict[str, dict[str, int | float]]]:
    """(RateLimit windows, RateLimit-Policy windows) of an answer; empty when unreadable."""
    try:
        return (
            parse_ratelimit(response.header("RateLimit")),
            parse_ratelimit_policy(response.header("RateLimit-Policy")),
        )
    except Exception:  # noqa: BLE001 - a malformed header must not hide an answer
        return {}, {}


def _parse_windows(value: str | None, wanted: tuple[str, ...]) -> dict[str, dict[str, int | float]]:
    """Parse a structured list of named windows, keeping only the ``wanted`` numeric params."""
    windows: dict[str, dict[str, int | float]] = {}
    if not isinstance(value, str) or not value:
        return windows
    for item in _split_outside_quotes(value, ","):
        parts = _split_outside_quotes(item, ";")
        name = parts[0].strip().strip('"').strip()
        if not name or "=" in name:
            continue
        params: dict[str, int | float] = {}
        for part in parts[1:]:
            key, sep, raw = part.partition("=")
            key = key.strip().lower()
            if sep and key in wanted:
                number = _number(raw.strip().strip('"'))
                if number is not None:
                    params[key] = number
        if params:
            windows[name] = params
    return windows


def _merge_windows(
    windows: dict[str, dict[str, int | float]], policy: dict[str, dict[str, int | float]]
) -> dict[str, dict[str, int | float]]:
    """{window: {r, t, q, w}} for the api log: what this one answer said, nothing remembered."""
    names = list(windows) + [name for name in policy if name not in windows]
    return {name: {**windows.get(name, {}), **policy.get(name, {})} for name in names}


def _status_int(response: object) -> int | None:
    status = getattr(response, "status", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def _status_text(response: object) -> str:
    status = _status_int(response)
    return "?" if status is None else str(status)


def _as_transport_error(exc: BaseException) -> TransportError:
    if isinstance(exc, TransportError):
        return exc
    return _transport_error_from(exc, None)


def _transport_error_from(reason: object, timeout: float | None) -> TransportError:
    """Map a low-level failure to a TransportError by type only: its text is never echoed."""
    if isinstance(reason, TimeoutError):
        return TransportTimeout(f"no answer within {timeout:g} s" if timeout else "timed out")
    if isinstance(reason, ssl.SSLCertVerificationError):
        return TlsVerificationError("TLS certificate verification failed")
    return TransportError(f"connection failed ({type(reason).__name__})")


def _lookup(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    values = [v for k, v in headers.items() if k.lower() == wanted]
    return ", ".join(values) if values else None


def _header_dict(message: Any) -> dict[str, str]:
    """Flatten response headers, joining repeated fields with ', ' as RFC 9110 allows."""
    out: dict[str, str] = {}
    if message is None:
        return out
    for name, value in message.items():
        out[name] = f"{out[name]}, {value}" if name in out else value
    return out


def _bearer_token(headers: Mapping[str, str]) -> str | None:
    value = _lookup(headers, "Authorization")
    if value and value[:7].lower() == "bearer ":
        return value[7:].strip() or None
    return None


def _has_control(text: str) -> bool:
    return any(c in text for c in "\r\n\0")


def _split_outside_quotes(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    quoted = False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        if ch == sep and not quoted:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _number(text: str) -> int | float | None:
    """An int or a finite float from a header parameter, else None. Never raises.

    The float check comes first: an int of 310 or more digits is not finite as a float, and the
    pause arithmetic would raise OverflowError on it after the server had answered.
    """
    try:
        value = float(text)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    try:
        return int(text)
    except (ValueError, OverflowError):
        return value


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."

"""The billing model under test: GPU rates, projections, proof of warmth, sessions and billed starts.

PROTOCOL 3.7 models RunPod's GPU charge as one charge per worker run, called a *session*:

    billed start + job executions + gaps (each capped at the idle timeout) + idle tail,
    rounded up to a whole second, times the per-second rate of the GPU the worker ran on.

A KEPT_ALIVE job (PROTOCOL 3.6 rule 2: a window poll showed the worker kept alive past its due
stop, and none showed it scaled down) continues its session, and the gap before it is billed in
full, not capped. A RESUMED job starts a new session. Sessions also carry which of their jobs
show a crash restart (an UNHEALTHY_RESTART start, or the serving worker seen UNHEALTHY before
pickup), because crash restarts are billed as separate runs that this model does not predict
and reconcile leaves their bucket groups out of C1.

A session whose start cannot be priced keeps its timeline but gets usd None and a note (v0.4).
That covers a first job labelled UNLABELLED, for example a same-process job after a long gap
whose polls decided neither KEPT_ALIVE nor RESUMED (constants.SCALE_DOWN_UNOBSERVED): it is
neither a continuation nor a priceable resumed start, and pricing it as either would guess. It
also covers a start missing the facts its definition needs. Keeping the timeline lets reconcile
leave out only that session's bucket group, instead of the whole endpoint.

Two billed-start definitions are pre-registered [M5]:

    (b) confirmatory: S_b = in-worker (pickup - process start) + c_new for a new process, or
        c_resumed alone for a process that had served a job (RESUMED), whose process start
        belongs to an earlier life.
    (a) descriptive: S_a = pickup - the serving container's last startedAt seen in the polls
        before pickup (JobLabel.evidence["container"]["started_at_wall"]) when the polls
        captured one; otherwise the first job's delayTime minus its pre-start time
        (evidence["waits"]["pre_start_s"]["mid"]); floored at 0. A poll-based estimate cannot
        reach 1% at a 5 s poll interval, so (a) is never a confirmatory test. The labeller is
        the only place that reads the polls for these facts, so S_a never disagrees with the
        labels' own evidence.

A COLD_PULL session is also scored descriptively with its pull billed [AD6]:
billed_start_b_pull = S_b + pull_s, where pull_s is the first job's initialising time
(evidence["waits"]["initializing_s"]["mid"], in a wait window that ends at the process start).

An endpoint's last session is extended past its idle tail only on evidence that its serving
worker ran past its due stop: a usable teardown drain poll [M10, AD5, AD37, AD54]. Being
possibly billing is not enough, because a frozen clock, or a row listed THROTTLED (a worker
waiting for a GPU), shows a container that already stopped.

Each session is priced at its own run's rates snapshot (run_start.rates): two runs may have
read different catalog prices.

Spend caps must not depend on the model under test (PROTOCOL section 6). They use
pool_rates() (the one worst-rate rule), projected_run(), projected_hold() and exposure_usd(),
never price_sessions().

Everything here is a pure function of logged events and uses only the standard library (and
the harness's own stdlib-only modules), because the process that holds API keys imports this
module (ARCHITECTURE principle 5). Worker rows are classified (status, container clock,
status-unreliable) only through workerstate, the one place that says what a row means.

Order [AD95]: this module builds no list across endpoints. Each list it returns belongs to one
run (sessions and their jobs in job order; costs in the order of the sessions given), and no note
names an id, so the public export's pseudonyms change nothing here but the ids. reconcile orders
everything that spans endpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from s2zbench import constants, jsonl, workerstate

NEW_PROCESS = "new_process"
RESUMED = "resumed"
START_DEFINITIONS = ("a", "b")
# A third way to price a session, never a pre-registered definition: (b) with a COLD_PULL
# session's pull billed (PROTOCOL 3.7; reconcile's cold_pull_scores) [AD6].
START_B_PULL = "b_pull"
PRICE_DEFINITIONS = START_DEFINITIONS + (START_B_PULL,)
# Job roles as submit events and config.schedule spell them.
ROLE_START, ROLE_WARM, ROLE_NOOP = "start", "warm", "noop"
ROLES = (ROLE_START, ROLE_WARM, ROLE_NOOP)
MAX_USD_PER_GPU_HOUR = 36.0  # 0.01 USD/s; a price at or above this suggests a unit slip
MAX_IDLE_TIMEOUT_S = 3600.0
_CEIL_EPS = 1e-9
# Keys that mark a mapping job_done.error as the handler's own failure record (it carries the
# process identity and timing that /status dropped together with `output`).
_FALLBACK_KEYS = ("proc_uuid", "pickup_wall", "end_wall", "worker_id")
# Label names as the labeller spells them (PROTOCOL 3.6); labels are duck-typed, so only names matter.
_WARM, _KEPT_ALIVE, _RESUMED_LABEL = "WARM", "KEPT_ALIVE", "RESUMED"
_UNHEALTHY_RESTART, _UNLABELLED, _COLD_PULL = "UNHEALTHY_RESTART", "UNLABELLED", "COLD_PULL"
# Labels of a job whose process had served jobs before: without a decisive start label, the
# counter tells a resumed session from a new process.
_OLD_PROCESS_LABELS = (None, _WARM, _KEPT_ALIVE, _UNLABELLED)

__all__ = [
    "NEW_PROCESS", "RESUMED", "START_DEFINITIONS", "START_B_PULL", "PRICE_DEFINITIONS",
    "ROLE_START", "ROLE_WARM", "ROLE_NOOP", "ROLES",
    "Projection", "StartConstants", "JobRecord", "Warmth", "Session", "SessionCost",
    "load_rates", "pool_rates", "rate_for", "worst_rate", "rates_sha256", "rate_text", "check_rates",
    "rates_from_events",
    "projected_worst", "projected_run", "projected_hold", "expected_run", "exposure_usd",
    "start_constants", "job_record", "proof_of_warmth", "label_pre_start", "label_started_at", "label_pull_s",
    "label_crash_restart", "label_unpriced_start", "sessions",
    "billed_start_a", "billed_start_b", "billed_start_b_pull", "restore_unpriced", "price_sessions",
    "gpu_map", "endpoint_from_events", "idle_timeout_from_events", "drain_extension", "sessions_from_events",
]


# --------------------------------------------------------------------------- helpers


def _num(value: Any) -> float | None:
    """A finite int or float as a float; None for bools, strings, NaN, infinities and ints too large
    for a float (workerstate.real_number, the rule shared with reconcile and analysis) [AD148]."""
    return workerstate.real_number(value)


def _nonneg(value: Any) -> float | None:
    out = _num(value)
    return out if out is not None and out >= 0 else None


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _field(obj: Any, name: str) -> Any:
    """Read a field from a mapping or an attribute, so labels, models and episodes may be dicts
    or dataclasses (ARCHITECTURE duck-types them)."""
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _name(value: Any) -> str | None:
    """Upper-case name of a label, status or modifier given as a str or an Enum member."""
    if not isinstance(value, str):
        inner = getattr(value, "value", None)
        value = inner if isinstance(inner, str) else getattr(value, "name", None)
    text = _text(value)
    return text.upper() if text else None


def _role(value: Any) -> str | None:
    """Lower-case job role ('start', 'warm', 'noop') from a str or an Enum member."""
    name = _name(value)
    return name.lower() if name else None


def _label_name(label: Any) -> str | None:
    """The upper-case primary label of a JobLabel (dict or object), or None without a label."""
    return _name(_field(label, "label")) if label is not None else None


def _norm(name: str) -> str:
    """GPU type ids compare case-blind, with runs of whitespace collapsed."""
    return " ".join(name.split()).casefold()


def _decoded(value: Any) -> Mapping[str, Any] | None:
    """A mapping as is, or a JSON string that decodes to one; anything else is None.

    The driver may store a handler output or a platform error as the JSON text /status returned,
    and the labeller and analysis decode it the same way.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, Mapping) else None


def _is_set(value: Any) -> bool:
    """A failure counts as set unless it is null, false or empty."""
    if value is None or value is False:
        return False
    if isinstance(value, (Mapping, str, list, tuple)):
        return len(value) > 0
    return True


def _check_idle(value: Any) -> float:
    out = _num(value)
    if out is None or not 0 <= out <= MAX_IDLE_TIMEOUT_S:
        raise ValueError(f"idle timeout must be a number of seconds in [0, {MAX_IDLE_TIMEOUT_S:g}]")
    return out


def _check_tol(value: Any) -> float:
    out = _nonneg(value)
    if out is None:
        raise ValueError("the tolerance must be a non-negative number of seconds")
    return out


def _seconds(value: Any, name: str) -> float:
    out = _nonneg(value)
    if out is None:
        raise ValueError(f"{name} must be a non-negative number of seconds")
    return out


def _check_rate(value: Any) -> float:
    out = _num(value)
    if out is None or out <= 0:
        raise ValueError("worst_rate must be a positive USD-per-second rate")
    return out


def _check_margin(value: Any) -> float:
    out = _num(value)
    if out is None or out < 1:
        raise ValueError("margin must be >= 1, or the projection would shrink")
    return out


def _check_workers_max(value: Any) -> int:
    """workers.max as an int >= 1 (never a bool): a projection scaled by 0 workers would let a
    run start whose live bound can count a billing worker the projection never priced."""
    if _int(value) is None or value < 1:
        raise ValueError("workers_max must be an integer >= 1")
    return value


def _positive(value: Any, name: str) -> float:
    out = _num(value)
    if out is None or out <= 0:
        raise ValueError(f"{name} must be a positive number of seconds")
    return out


# --------------------------------------------------------------------------- rates


def load_rates(catalog: Sequence[Mapping[str, Any]] | Mapping[str, Any], gpu_count: int = 1) -> dict[str, float]:
    """Per-second serverless rates by gpuTypeId, from GET /v2/catalog/gpus.

    `catalog` is the list of GpuType objects (api.catalog_gpus()) or the raw {gpus: [...]}
    response. price.serverless is the list price in USD per GPU-hour, so a worker with
    `gpu_count` GPUs costs that many times as much. Types without a serverless price are
    left out rather than priced at zero: a missing rate must fail loudly in rate_for()
    instead of pricing a session at nothing. Duplicate ids and implausible prices (negative,
    non-numeric, or 36 USD/GPU-hour and above, which suggests a unit change) are refused.
    """
    if _int(gpu_count) is None or gpu_count < 1:
        raise ValueError("gpu_count must be a positive integer")
    rates = _catalog_rates(catalog, gpu_count)
    if not rates:
        raise ValueError("no GPU type in the catalog has a serverless price")
    return rates


def _catalog_rates(catalog: Sequence[Mapping[str, Any]] | Mapping[str, Any], gpu_count: int) -> dict[str, float]:
    """The priced catalog types as {gpuTypeId: usd_per_s}; may be empty (load_rates refuses that)."""
    items = catalog.get("gpus") if isinstance(catalog, Mapping) else catalog
    if not isinstance(items, (list, tuple)):
        raise ValueError("catalog must be a list of GpuType objects or {'gpus': [...]}")
    rates: dict[str, float] = {}
    seen: set[str] = set()
    for entry in items:
        gpu_id, usd_per_hour = _catalog_entry(entry)
        if _norm(gpu_id) in seen:
            raise ValueError(f"the catalog lists GPU type {gpu_id!r} twice")
        seen.add(_norm(gpu_id))
        if usd_per_hour is not None:
            rates[gpu_id] = usd_per_hour * gpu_count / 3600.0
    return rates


def _catalog_entry(entry: Any) -> tuple[str, float | None]:
    """(id, USD per GPU-hour) of one GpuType; the price is None when it has no serverless price."""
    if not isinstance(entry, Mapping):
        raise ValueError("a catalog entry is not an object")
    gpu_id = _text(entry.get("id"))
    if gpu_id is None:
        raise ValueError("a catalog entry has no id")
    price = entry.get("price")
    raw = price.get("serverless") if isinstance(price, Mapping) else None
    if raw is None:
        return gpu_id, None
    value = _num(raw)
    if value is None or not 0 <= value < MAX_USD_PER_GPU_HOUR:
        raise ValueError(f"GPU type {gpu_id!r} has an unusable price.serverless: {raw!r}")
    return gpu_id, (value if value > 0 else None)


def rate_for(rates: Mapping[str, float], gpu_type_id: Any) -> float:
    """The per-second rate of one GPU type: an exact match, ignoring case and whitespace runs.

    Never a substring match ('NVIDIA A40' must not match 'NVIDIA A40 PCIe') and never a
    fallback rate: an unknown type means the worker ran where the plan did not expect,
    which must surface as a KeyError rather than be priced at a guess.
    """
    name = _text(gpu_type_id)
    if name is None:
        raise KeyError("the worker's GPU type was not reported")
    key = _norm(name)
    found = {float(v) for k, v in rates.items() if isinstance(k, str) and _norm(k) == key}
    if not found:
        raise KeyError(f"no rate for GPU type {name!r}")
    if len(found) > 1:
        raise ValueError(f"the rates name GPU type {name!r} twice with different prices")
    return found.pop()


def worst_rate(rates: Mapping[str, float], allowed_types: Iterable[str] | str) -> float:
    """The dearest per-second rate among the listed GPU types.

    Spend caps never use the billing model under test (PROTOCOL section 6). A run's worst rate
    comes from pool_rates (PROTOCOL 4: every priced pool type, excluded ones included); this
    is the plain maximum for callers that already hold a list. Every listed type must have a
    rate, or the bound would silently ignore it.
    """
    types = [allowed_types] if isinstance(allowed_types, str) else list(allowed_types)
    if not types:
        raise ValueError("allowed_types is empty")
    return max(rate_for(rates, t) for t in types)


def pool_rates(
    catalog: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    pool_types: Iterable[str] | str,
    allowed_types: Iterable[str] | str,
) -> tuple[dict[str, float], list[str], float]:
    """The one rate rule of a run (PROTOCOL 4): (rates, unpriced_types, worst).

    rates holds {gpuTypeId: usd_per_s} for every pool type with a serverless price, excluded
    types included, because a platform bug once placed and billed workers on excluded types.
    Types match case-blind (as in rate_for) and rates are keyed by the catalog's own ids.
    unpriced_types lists the pool types without one, in pool order: run_start records them and
    a worker placed on one stops the run. worst is the dearest rate in `rates`, so a pricier
    excluded type raises the bound. An allowed type without a price raises ValueError naming it,
    because the endpoint may land there and the bound would not cover it. The driver uses this
    for run_start, projections, exposures and the SpendGuard (`catalog` as for load_rates;
    pool_types and allowed_types as bodies.pool_types and bodies.allowed_types give them).
    """
    pool = _type_list(pool_types, "pool_types")
    allowed = _type_list(allowed_types, "allowed_types")
    if not allowed:
        raise ValueError("allowed_types is empty: the endpoint could run on no GPU type")
    in_pool = {_norm(t) for t in pool}
    outside = [t for t in allowed if _norm(t) not in in_pool]
    if outside:
        raise ValueError(f"allowed GPU type(s) not in the pools: {', '.join(outside)}")
    priced = {_norm(k): (k, v) for k, v in _catalog_rates(catalog, 1).items()}  # catalog ids are unique
    rates: dict[str, float] = {}
    unpriced: list[str] = []
    for gpu_id in pool:
        hit = priced.get(_norm(gpu_id))
        if hit is None:
            unpriced.append(gpu_id)
        else:
            rates[hit[0]] = hit[1]  # keyed by the catalog's own spelling of the id
    missing = {_norm(t) for t in unpriced}
    stuck = [t for t in allowed if _norm(t) in missing]
    if stuck:
        raise ValueError(f"allowed GPU type(s) without a serverless price: {', '.join(stuck)}")
    return rates, unpriced, max(rates.values())


def _type_list(values: Iterable[str] | str, name: str) -> list[str]:
    """GPU type ids in order, stripped, duplicates (case-blind) dropped; a str is one type."""
    items = [values] if isinstance(values, str) else list(values)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = _text(item)
        if text is None:
            raise ValueError(f"{name} holds an empty or non-text GPU type id")
        if _norm(text) not in seen:
            seen.add(_norm(text))
            out.append(text)
    return out


def rates_sha256(rates: Mapping[str, float]) -> str:
    """SHA-256 of the rates as canonical JSON, stored with each run (PROTOCOL 3.7)."""
    canonical = json.dumps({str(k): float(v) for k, v in rates.items()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def rate_text(usd_per_s: float) -> str:
    """'$0.000338889/s': six significant digits, as the homepage harness printed rates."""
    return "$" + format(usd_per_s, ".6g") + "/s"


def check_rates(rates: Any, where: str = "rates") -> dict[str, float]:
    """A validated copy of a {gpuTypeId: usd_per_s} mapping.

    Rates read back from events price every session, so a snapshot stored in the wrong unit
    (per hour instead of per second) or with a missing price must fail here, loudly.
    """
    if not isinstance(rates, Mapping) or not rates:
        raise ValueError(f"{where} must be a non-empty {{gpuTypeId: usd_per_s}} mapping")
    out: dict[str, float] = {}
    for key, value in rates.items():
        gpu_id, usd_per_s = _text(key), _num(value)
        if gpu_id is None:
            raise ValueError(f"{where} has an empty GPU type id")
        if usd_per_s is None or not 0 < usd_per_s < MAX_USD_PER_GPU_HOUR / 3600.0:
            raise ValueError(f"{where}: GPU type {gpu_id!r} has an unusable USD-per-second rate {value!r}")
        out[key] = usd_per_s
    return out


def rates_from_events(events: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """run_id -> that run's run_start.rates, checked against run_start.rates_sha256.

    Each session is priced at its own run's snapshot (ARCHITECTURE: two runs may differ). A run
    whose run_start carries no rates is left out, so its sessions are reported unpriced rather
    than priced at another run's prices.
    """
    out: dict[str, dict[str, float]] = {}
    for event in events:
        if not isinstance(event, Mapping) or event.get("type") != "run_start":
            continue
        run_id = _text(event.get("run_id"))
        if run_id is None or event.get("rates") is None:
            continue
        rates = check_rates(event["rates"], f"run {run_id}: run_start.rates")
        digest = _text(event.get("rates_sha256"))
        if digest is not None and digest.lower() != rates_sha256(rates):
            raise ValueError(f"run {run_id}: run_start.rates does not match its rates_sha256")
        if run_id in out and out[run_id] != rates:
            raise ValueError(f"run {run_id}: two run_start events disagree on the rates")
        out[run_id] = rates
    return out


# --------------------------------------------------------------------------- projections


@dataclass(frozen=True)
class Projection:
    """Projected cost of one session or one run, priced at one per-second rate.

    seconds includes the margin; usd = seconds x usd_per_s and is never rounded, because
    rounding a worst case down would weaken the cap. episode_s lists each episode's seconds
    before the margin, in schedule order. prestage_s is the pre-stage term before the margin
    (prestage_s x workers_max, AD15; 0 without it), so seconds = margin x (sum(episode_s) +
    prestage_s). A hold (E0, ST1) has no episodes: episodes 0, episode_s empty, jobs 0.
    """

    jobs: int
    seconds: float
    usd_per_s: float
    usd: float
    formula: str
    episodes: int = 1
    margin: float = 1.0
    episode_s: tuple[float, ...] = ()
    prestage_s: float = 0.0


def _start_episode_s(n: int, start_s: float, run_s: float, idle: float) -> float:
    """One start then n - 1 warm jobs: every gap gets the full idle timeout (warm jobs are
    submitted one at a time), plus the idle tail and the per-run round-up."""
    return start_s + n * run_s + (n - 1) * idle + idle + constants.ROUNDING_S


def _noop_episode_s(n: int, noop_s: float, idle: float) -> float:
    """n no-op jobs served by the worker the last episode left warm: no start, no extra round-up."""
    return n * noop_s + n * idle


def projected_worst(
    start_max_s: float,
    run_max_s: float,
    jobs: int,
    idle_timeout_s: float,
    worst_rate: float,
    margin: float,
) -> Projection:
    """Worst-case cost of one session (one start episode of `jobs` jobs).

    margin x (start_max_s + n x run_max_s + (n - 1) x idle + idle + ROUNDING_S), at the dearest
    allowed rate. The margin is plan.toml's projection_margin, passed in: a default here
    would be a number outside the approval token.
    """
    start_s, run_s = _seconds(start_max_s, "start_max_s"), _seconds(run_max_s, "run_max_s")
    idle, rate, factor = _check_idle(idle_timeout_s), _check_rate(worst_rate), _check_margin(margin)
    if _int(jobs) is None or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    base = _start_episode_s(jobs, start_s, run_s, idle)
    formula = (
        f"{factor:g} x (start {start_s:.2f} s + {jobs} x run {run_s:.2f} s + {jobs - 1} x gap {idle:g} s"
        f" + idle {idle:g} s + rounding {constants.ROUNDING_S:g} s) x {rate_text(rate)}"
    )
    seconds = factor * base
    return Projection(jobs, seconds, rate, seconds * rate, formula, episodes=1, margin=factor, episode_s=(base,))


def projected_run(
    episodes: Iterable[Any],
    model: Any,
    idle_timeout_s: float,
    worst_rate: float,
    margin: float,
    noop_max_s: float,
    *,
    prestage_s: float = 0.0,
    workers_max: int = 1,
) -> Projection:
    """Worst case of a whole run (one arm, one model), for preflight and the run_start event.

    The sum over the schedule's episodes (config.schedule, or anything with `roles`): a start
    episode of n jobs is start_max_s + n x run_max_s + (n - 1) x idle + idle + ROUNDING_S; a
    no-op episode of n jobs is n x noop_max_s + n x idle. The pre-stage term [AD15] adds
    prestage_s x workers_max: while bill_initializing is true, an up pre-staging row is possibly
    billing, so the live bound can count the whole pre-stage wait and the projection must cover
    it (the caller passes global.prestage_s then, else 0.0). The sum is multiplied by `margin`
    and priced at the worst rate. `model` is a config.Model or anything with start_max_s and
    run_max_s (for example run_start.bounds), the pre-registered bounds of PROTOCOL 4.
    """
    return _run_projection(
        "worst case", episodes, _bound(model, "start_max_s"), _bound(model, "run_max_s"),
        idle_timeout_s, worst_rate, margin, noop_max_s,
        prestage=_seconds(prestage_s, "prestage_s"), workers_max=_check_workers_max(workers_max),
    )


def expected_run(
    episodes: Iterable[Any],
    model: Any,
    idle_timeout_s: float,
    worst_rate: float,
    margin: float,
    noop_max_s: float,
) -> Projection:
    """projected_run with the descriptive bounds expected_start_s and expected_run_s.

    Only `plan`'s expected-spend line uses it. The margin is applied as passed: PROTOCOL 4's
    "expected total about $12" corresponds to margin 1.0. It has no pre-stage term: pre-staging
    is a worst-case allowance of the live bound [AD15], and E0 expects no charge, so the expected
    total stays about $12. It raises on an empty schedule, so it is never called for a hold-form
    arm, whose expected spend is 0.0 USD (ST1).
    """
    return _run_projection(
        "expected", episodes, _bound(model, "expected_start_s"), _bound(model, "expected_run_s"),
        idle_timeout_s, worst_rate, margin, noop_max_s,
    )


def projected_hold(hold_s: float, worst_rate: float, margin: float, workers_max: int = 1) -> Projection:
    """Worst case of E0's hold [ST1]: hold_s x workers_max x margin seconds at the worst rate.

    E0 submits no job, so it has no episodes, no start and no idle tail to add: every second of
    the hold may bill one worker per workers.max, and the margin covers the rest (PROTOCOL 4:
    about $0.34 per run at the A40 rate). The pre-stage term is not added, because the hold
    already spans the pre-staging that follows creation. jobs is 0 and episodes 0.
    """
    hold, rate = _positive(hold_s, "hold_s"), _check_rate(worst_rate)
    factor, wmax = _check_margin(margin), _check_workers_max(workers_max)
    seconds = hold * wmax * factor
    formula = (f"hold: hold_s x workers_max x margin = {hold:g} s x {wmax} x {factor:g} = {seconds:.2f} s"
               f" at {rate_text(rate)}")
    return Projection(0, seconds, rate, seconds * rate, formula, episodes=0, margin=factor, episode_s=())


def _bound(model: Any, name: str) -> float:
    value = _field(model, name)
    if value is None:
        raise ValueError(f"the model has no {name}: it is a pre-registered bound of [models.<key>] in plan.toml")
    return _seconds(value, name)


def _run_projection(
    what: str, episodes: Iterable[Any], start_s: float, run_s: float,
    idle_timeout_s: float, worst_rate: float, margin: float, noop_max_s: float,
    *, prestage: float = 0.0, workers_max: int = 1,
) -> Projection:
    idle, rate, factor = _check_idle(idle_timeout_s), _check_rate(worst_rate), _check_margin(margin)
    noop_s = _seconds(noop_max_s, "noop_max_s")
    if isinstance(episodes, (str, bytes, Mapping)):
        raise ValueError("episodes must be a list of episodes")
    parts: list[tuple[str, int, float]] = []
    for index, episode in enumerate(episodes):
        kind, n = _episode_shape(episode, index)
        if kind == ROLE_NOOP and not any(p[0] == ROLE_START for p in parts):
            # Priced without a start, a no-op episode must follow one that left the worker warm.
            raise ValueError(f"episode {index}: a no-op episode must follow a start episode")
        seconds = _start_episode_s(n, start_s, run_s, idle) if kind == ROLE_START else _noop_episode_s(n, noop_s, idle)
        parts.append((kind, n, seconds))
    if not parts:
        raise ValueError("the schedule has no episodes")
    base = math.fsum(p[2] for p in parts)
    pre_base = prestage * workers_max
    seconds = factor * (base + pre_base)
    formula = _run_formula(what, parts, start_s, run_s, idle, noop_s, factor, base, rate)
    if pre_base > 0:
        formula = _with_prestage(formula, prestage, workers_max, factor, seconds, rate)
    return Projection(
        jobs=sum(p[1] for p in parts),
        seconds=seconds,
        usd_per_s=rate,
        usd=seconds * rate,
        formula=formula,
        episodes=len(parts),
        margin=factor,
        episode_s=tuple(p[2] for p in parts),
        prestage_s=pre_base,
    )


def _with_prestage(formula: str, prestage: float, workers_max: int, margin: float, seconds: float, rate: float) -> str:
    """The episodes' formula with the pre-stage term appended [AD15]: its words name the term, so
    a reader of plan's output or run_start sees why the worst case exceeds the episodes alone."""
    episodes_part = formula.rsplit(" at ", 1)[0]
    return (f"{episodes_part}; + prestage_s x workers_max x margin = {prestage:g} s x {workers_max} x {margin:g}"
            f" = {prestage * workers_max * margin:.2f} s; total {seconds:.2f} s at {rate_text(rate)}")


def _episode_shape(episode: Any, index: int) -> tuple[str, int]:
    """('start', n) for one start then warm jobs, ('noop', n) for only no-op jobs. config.schedule
    makes no other shape, and a projection must not guess the cost of one it does not know."""
    roles = _field(episode, "roles")
    if isinstance(roles, (str, bytes)) or not isinstance(roles, Sequence) or not roles:
        raise ValueError(f"episode {index}: roles must be a non-empty list")
    names = [_role(r) for r in roles]
    if names[0] == ROLE_START and all(n == ROLE_WARM for n in names[1:]):
        return ROLE_START, len(names)
    if all(n == ROLE_NOOP for n in names):
        return ROLE_NOOP, len(names)
    raise ValueError(f"episode {index}: roles {names} are neither one start then warm jobs nor only no-op jobs")


def _run_formula(
    what: str, parts: Sequence[tuple[str, int, float]], start_s: float, run_s: float,
    idle: float, noop_s: float, margin: float, base: float, rate: float,
) -> str:
    def sizes(kind: str) -> list[int]:
        return [n for k, n, _ in parts if k == kind]

    def listed(ns: list[int]) -> str:
        return str(ns[0]) if len(set(ns)) == 1 else ", ".join(map(str, ns))

    terms = []
    if starts := sizes(ROLE_START):
        terms.append(
            f"{len(starts)} start episode(s), n = {listed(starts)}: start {start_s:g} s + n x run {run_s:g} s"
            f" + (n - 1) x gap {idle:g} s + idle {idle:g} s + rounding {constants.ROUNDING_S:g} s"
        )
    if noops := sizes(ROLE_NOOP):
        terms.append(f"{len(noops)} no-op episode(s), n = {listed(noops)}: n x no-op {noop_s:g} s + n x idle {idle:g} s")
    return f"{what}: {margin:g} x ({'; '.join(terms)}) = {margin:g} x {base:g} s = {margin * base:.2f} s at {rate_text(rate)}"


def exposure_usd(
    role: str,
    model: Any,
    idle_timeout_s: float,
    worst_rate: float,
    margin: float,
    noop_max_s: float,
) -> float:
    """The worst case of the next job, which SpendGuard.admit adds before each submit.

    start: start_max_s + run_max_s + idle + ROUNDING_S; warm: run_max_s + idle + ROUNDING_S;
    noop: noop_max_s + idle + ROUNDING_S; times margin and the worst rate. Each job is charged
    its own idle tail and round-up because it may end its worker run.
    """
    idle, rate, factor = _check_idle(idle_timeout_s), _check_rate(worst_rate), _check_margin(margin)
    name = _role(role)
    if name == ROLE_START:
        seconds = _bound(model, "start_max_s") + _bound(model, "run_max_s")
    elif name == ROLE_WARM:
        seconds = _bound(model, "run_max_s")
    elif name == ROLE_NOOP:
        seconds = _seconds(noop_max_s, "noop_max_s")
    else:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    return factor * (seconds + idle + constants.ROUNDING_S) * rate


# --------------------------------------------------------------------------- records


@dataclass(frozen=True)
class StartConstants:
    """The platform constants c of start definition (b), in seconds, one per start kind.

    PROTOCOL 3.7 requires c >= 0. A RESUMED process started in an earlier life, so its
    in-worker (pickup - process start) says nothing about this start; it gets its own constant.
    """

    new_process: float = 0.0
    resumed: float = 0.0

    def __post_init__(self) -> None:
        for value in (self.new_process, self.resumed):
            if _nonneg(value) is None:
                raise ValueError("start constants must be finite and >= 0 (PROTOCOL 3.7)")

    def for_kind(self, kind: str) -> float:
        return self.resumed if kind == RESUMED else self.new_process


def start_constants(c: float | Sequence[float] | StartConstants = 0.0) -> StartConstants:
    """Accept one number (used for both start kinds), a (new_process, resumed) pair or StartConstants."""
    if isinstance(c, StartConstants):
        return c
    if _num(c) is not None:
        return StartConstants(float(c), float(c))
    if isinstance(c, Sequence) and not isinstance(c, str) and len(c) == 2:
        return StartConstants(c[0], c[1])
    raise ValueError("c must be a number, a (new_process, resumed) pair or StartConstants")


@dataclass(frozen=True)
class JobRecord:
    """What the cost model reads from one job_done event: /status fields plus handler facts.

    The handler facts come from the output's proc and job blocks; when output is null, from
    job_done.failure, or from job_done.error when it is a mapping carrying the handler's
    identity (`facts_from` says which). timing says where pickup_wall and end_wall come from:
    'worker' (the handler's stamps), 'client' (the client's terminal time minus executionTime,
    used only without handler stamps) or 'none' (the job never ran to an end, e.g. cancelled
    in the queue). worker_id is RunPod's workerId; pod_id is the in-worker RUNPOD_POD_ID.
    A job failed if its status is not COMPLETED or its failure is set; a failed job keeps its
    timing and identity, so it still bills and still links a session.

    restore and reread_start_wall [AD141] come from the output's job.pickup_identity, the identity
    the handler re-read at pickup (HD2): restore is True when its `mismatch` names boot_id,
    proc_start or boot_clock (RESTORE_MISMATCHES: the process runs on another host or boot than
    the one it cached at start-up, as after a FlashBoot restore), and reread_start_wall is the
    re-read process start converted to wall time with the re-read boot clock (wall - (boot_s -
    proc_start_boot_s)), None when a value is missing. proc_start_wall stays the cached one.
    """

    job_seq: int
    job_id: str | None
    run_id: str | None
    status: str | None
    failed: bool
    failure_type: str | None
    worker_id: str | None
    pod_id: str | None
    proc_uuid: str | None
    proc_start_wall: float | None
    jobs_served_before: int | None
    delay_s: float | None
    exec_s: float | None
    pickup_wall: float | None
    end_wall: float | None
    timing: str
    facts_from: str | None = None
    restore: bool = False
    reread_start_wall: float | None = None


# [AD141] The pickup identity checks (HD2) whose mismatch shows a restore: the process runs on another
# host or boot than the one it cached at start-up. A pid mismatch alone, or an uptime one, does not.
RESTORE_MISMATCHES = ("boot_id", "proc_start", "boot_clock")


def _pickup_restore(identity: Mapping[str, Any] | None) -> tuple[bool, float | None]:
    """(restore, reread_start_wall) from output.job.pickup_identity [AD141] (see JobRecord)."""
    mismatch = identity.get("mismatch") if identity is not None else None
    names = mismatch if isinstance(mismatch, list) else []
    if not any(isinstance(name, str) and name in RESTORE_MISMATCHES for name in names):
        return False, None
    wall, boot, start = (_num(identity.get(key)) for key in ("wall", "boot_s", "proc_start_boot_s"))
    if wall is None or boot is None or start is None:
        return True, None
    return True, wall - (boot - start)


def job_record(event: Mapping[str, Any]) -> JobRecord:
    """Parse one job_done event. Missing or malformed fields become None, never errors, except
    job_seq, which orders the timeline."""
    seq = _int(event.get("job_seq"))
    if seq is None:
        raise ValueError("a job_done event has no integer job_seq")
    sources, facts_from, failure = _fact_sources(event)

    def fact(name: str) -> Any:
        return next((src[name] for src in sources if src.get(name) is not None), None)

    status = _name(event.get("status"))
    exec_ms, delay_ms = _nonneg(event.get("exec_ms")), _nonneg(event.get("delay_ms"))
    pickup, end = _num(fact("pickup_wall")), _num(fact("end_wall"))
    exec_s = exec_ms / 1000 if exec_ms is not None else _span(pickup, end)
    client_end = _num(event.get("client_terminal_wall"))
    pickup, end, timing = _timing(pickup, end, exec_s, client_end if client_end is not None else _num(event.get("t_wall")))
    restore, reread = _pickup_restore(_decoded(fact("pickup_identity")))
    return JobRecord(
        job_seq=seq,
        job_id=_text(event.get("job_id")),
        run_id=_text(event.get("run_id")),
        status=status,
        failed=status != "COMPLETED" or _is_set(failure),
        failure_type=_text(_field(_decoded(failure), "type")),
        worker_id=_text(event.get("worker_id")),
        pod_id=_text(fact("worker_id")),
        proc_uuid=_text(fact("proc_uuid")),
        proc_start_wall=_num(fact("proc_start_wall")),
        jobs_served_before=_int(fact("jobs_served_before")),
        delay_s=delay_ms / 1000 if delay_ms is not None else None,
        exec_s=exec_s,
        pickup_wall=pickup,
        end_wall=end,
        timing=timing,
        facts_from=facts_from,
        restore=restore,
        reread_start_wall=reread,
    )


def _fact_sources(event: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], str | None, Any]:
    """The mappings to read handler facts from, in priority order, where they came from, and the
    failure. A failure record carries proc_uuid, jobs_served_before, pickup_wall, end_wall and
    worker_id, so it fills what an output's proc and job blocks lack."""
    output = _decoded(event.get("output"))
    failure: Any = output.get("failure") if output is not None else None
    if not _is_set(failure):
        failure = event.get("failure")
    failure_map = _decoded(failure)
    if output is not None:
        blocks = [b for b in (_decoded(output.get("proc")), _decoded(output.get("job")), failure_map) if b]
        return blocks, "output", failure
    if failure_map:
        return [failure_map], "failure", failure
    error = _decoded(event.get("error"))
    if error is not None and any(error.get(k) is not None for k in _FALLBACK_KEYS):
        return [error], "error", failure
    return [], None, failure


def _span(start: float | None, end: float | None) -> float | None:
    return end - start if start is not None and end is not None and end >= start else None


def _timing(
    pickup: float | None, end: float | None, exec_s: float | None, client_end: float | None
) -> tuple[float | None, float | None, str]:
    """(pickup, end, source): the handler's stamps, completed from executionTime if one is missing."""
    if pickup is not None and end is not None:
        return pickup, end, "worker"
    if exec_s is not None:
        if pickup is not None:
            return pickup, pickup + exec_s, "worker"
        if end is not None:
            return end - exec_s, end, "worker"
        if client_end is not None:
            return client_end - exec_s, client_end, "client"
    return None, None, "none"


def _records(jobs: Iterable[Mapping[str, Any] | JobRecord]) -> list[JobRecord]:
    """Parsed jobs in job_seq order. job_seq must be unique: these are the jobs of one run."""
    records = [job if isinstance(job, JobRecord) else job_record(job) for job in jobs]
    seqs = [r.job_seq for r in records]
    if len(set(seqs)) != len(seqs):
        raise ValueError("job_seq repeats: pass the jobs of one run")
    return sorted(records, key=lambda r: r.job_seq)


def _gap(prev: JobRecord, cur: JobRecord) -> float | None:
    if prev.end_wall is None or cur.pickup_wall is None:
        return None
    return cur.pickup_wall - prev.end_wall


# --------------------------------------------------------------------------- warmth


@dataclass(frozen=True)
class Warmth:
    """Whether a job is proven warm (PROTOCOL 3.6, last paragraph), and why or why not."""

    job_seq: int
    job_id: str | None
    warm: bool
    reason: str
    previous_job_seq: int | None = None
    gap_s: float | None = None


def proof_of_warmth(
    jobs: Iterable[Mapping[str, Any] | JobRecord],
    idle_timeout_s: float,
    tol_s: float = constants.IDLE_TOLERANCE_S,
) -> list[Warmth]:
    """One Warmth per job, in job_seq order. Jobs are job_done events of one run.

    A job is proven warm only if, against the previous timed job: the in-worker proc_uuid is
    the same; RunPod reported a workerId for both and it is the same; each in-worker pod id
    agrees with RunPod's workerId; the jobs_served counter continues (+1); and the gap between
    the previous end and this pickup, both stamped by the same worker process, is at most the
    idle timeout + tol (and not an overlap beyond tol). A handled failure keeps the process
    identity, so it can precede a warm job; a crash that lost the identity cannot. Jobs that
    never ran to an end are reported cold and skipped as 'previous'.
    """
    return _proofs(_records(jobs), _check_idle(idle_timeout_s), _check_tol(tol_s))


def _proofs(records: list[JobRecord], idle: float, tol: float) -> list[Warmth]:
    out: list[Warmth] = []
    prev: JobRecord | None = None
    for rec in records:
        if rec.timing == "none":
            out.append(Warmth(rec.job_seq, rec.job_id, False, "no timing: the job did not run to an end"))
            continue
        if prev is None:
            out.append(Warmth(rec.job_seq, rec.job_id, False, "first timed job: it started the worker"))
        else:
            warm, reason, gap = _warm_check(prev, rec, idle, tol)
            out.append(Warmth(rec.job_seq, rec.job_id, warm, reason, prev.job_seq, gap))
        prev = rec
    return out


def _warm_check(prev: JobRecord, cur: JobRecord, idle: float, tol: float) -> tuple[bool, str, float | None]:
    """(warm, reason, gap). The first failing condition names the reason."""
    gap = _gap(prev, cur) if prev.timing == cur.timing == "worker" else None
    identity = _identity_problem(prev, cur)
    if identity:
        return False, identity, gap
    if gap is None:
        return False, "no in-worker timing for the gap", gap
    if gap > idle + tol:
        return False, f"gap {gap:.2f} s exceeds the idle timeout {idle:g} s + {tol:g} s", gap
    if gap < -tol:
        return False, f"the in-worker stamps overlap by {-gap:.2f} s", gap
    return True, f"same process and worker; gap {gap:.2f} s is within the idle timeout + {tol:g} s", gap


def _identity_problem(prev: JobRecord, cur: JobRecord) -> str | None:
    """Why the two jobs cannot be the same warm process, or None if the identity checks pass."""
    if cur.proc_uuid is None or prev.proc_uuid is None:
        return "no in-worker process identity"
    if cur.proc_uuid != prev.proc_uuid:
        return "a different process served this job"
    if cur.worker_id is None or prev.worker_id is None:
        return "RunPod reported no workerId"
    if cur.worker_id != prev.worker_id:
        return "RunPod reports a different worker"
    for rec in (prev, cur):
        if rec.pod_id is not None and rec.pod_id != rec.worker_id:
            return f"job {rec.job_seq}: the in-worker pod id disagrees with RunPod's workerId"
    if cur.jobs_served_before == 0:
        return "the process had served no job before this one"
    if (
        cur.jobs_served_before is not None
        and prev.jobs_served_before is not None
        and cur.jobs_served_before != prev.jobs_served_before + 1
    ):
        return "the jobs_served counter does not continue from the previous job"
    return None


# --------------------------------------------------------------------------- sessions


@dataclass(frozen=True)
class Session:
    """One worker run as the billing model sees it (PROTOCOL 3.7).

    jobs are the timed jobs it served, in order. start_kind is RESUMED when the first job's
    process had served jobs before (label RESUMED, or the counter when there is no decisive
    label), else NEW_PROCESS.

    Definition (a)'s facts come from the first job's label [M5]: started_at_wall is the serving
    container's last startedAt seen in a usable poll before pickup (evidence["container"]), and
    pre_start_s is the first job's pre-start time (evidence["waits"]["pre_start_s"]["mid"]).
    start_a_note says why (a) has neither, else None. pull_s is the first job's initialising
    time when it is labelled COLD_PULL (evidence["waits"]["initializing_s"]["mid"], AD6), 0.0
    for any other label, and None for a COLD_PULL label without that evidence.

    unproven_warm lists jobs kept in the session by a WARM label that proof_of_warmth could not
    prove, or by a KEPT_ALIVE label whose process identity could not be proven: the labels
    decide the sessions, and the disagreement is kept for the report. kept_alive lists the
    KEPT_ALIVE jobs that continue the session; the gap before each is billed in full. crash_jobs
    lists the jobs whose labels show a crash restart (label_crash_restart), which takes the
    session's bucket group out of C1. unpriced_start says why the start cannot be priced under
    either definition (the first job is labelled UNLABELLED, with the labeller's reason), else
    None: such a session keeps its jobs and timeline but is priced with usd None, and reconcile
    leaves its bucket group out of C1 (PROTOCOL 3.7). start_kind is still filled in from the
    jobs_served counter, for the report only.

    drain_extension_s and tail_end_wall [M10, AD5, AD37]: an endpoint's last session whose
    serving worker teardown drain polls showed running past its due stop has its tail end at
    tail_end_wall, drain_extension_s = tail_end_wall - (last job end + idle timeout) > 0, billed
    like the idle tail; otherwise 0.0 and None (sessions_from_events sets them).

    first_submit_wall and unhealthy_walls [AD142]: the first job's submit, and the times of the
    run's usable polls, drain polls included, that list one of the session's serving workers
    UNHEALTHY, wherever they lie (sessions_from_events sets them). reconcile leaves out, as a crash
    group, a bucket group with such a poll inside its hour buckets or between its sessions' first
    submit and tail end (PROTOCOL 3.7).
    """

    session_id: str
    run_id: str | None
    arm: str | None
    endpoint_id: str | None
    worker_id: str | None
    gpu_type: str | None
    idle_timeout_s: float
    start_label: str | None
    start_modifiers: tuple[str, ...]
    start_kind: str
    jobs: tuple[JobRecord, ...]
    pre_start_s: float | None = None
    started_at_wall: float | None = None
    start_a_note: str | None = None
    pull_s: float | None = 0.0
    unproven_warm: tuple[int, ...] = ()
    kept_alive: tuple[int, ...] = ()
    crash_jobs: tuple[int, ...] = ()
    unpriced_start: str | None = None
    drain_extension_s: float = 0.0
    tail_end_wall: float | None = None
    first_submit_wall: float | None = None
    unhealthy_walls: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.jobs:
            raise ValueError("a session needs at least one job")
        if self.start_kind not in (NEW_PROCESS, RESUMED):
            raise ValueError(f"start_kind must be {NEW_PROCESS!r} or {RESUMED!r}")
        if _nonneg(self.drain_extension_s) is None:
            raise ValueError("drain_extension_s must be a finite number of seconds >= 0")
        if (self.drain_extension_s > 0) != (self.tail_end_wall is not None):
            raise ValueError("a drain extension needs its tail_end_wall, and a tail_end_wall needs an extension")

    @property
    def crash_restart(self) -> bool:
        """True when one of its jobs shows a crash restart (PROTOCOL 3.7's C1 exclusion)."""
        return bool(self.crash_jobs)


def _label_waits(label: Any) -> tuple[Mapping[str, Any] | None, str | None]:
    """(evidence["waits"], None), or (None, why) when the label carries no usable waits. A null
    `window` means the labeller had no wait window (submit time or pickup unknown), so its
    zero-filled waits are not evidence."""
    if label is None:
        return None, "the first job has no label"
    waits = _field(_field(label, "evidence"), "waits")
    if not isinstance(waits, Mapping) or not waits:
        return None, "the first job's label has no evidence['waits']"
    if "window" in waits and waits["window"] is None:
        return None, "evidence['waits'] has no window (submit time or pickup unknown)"
    return waits, None


def label_pre_start(label: Any) -> tuple[float | None, str | None]:
    """(waits.pre_start_s.mid, None) from a JobLabel's evidence, or (None, why) [M4, M5].

    The pre-start time is the point-estimate time from submit until the process start (a new
    process) or the pickup (a process that had served a job) during which the serving worker
    was neither listed RUNNING or UNHEALTHY nor up. The labeller is the only place that reads
    the polls for it; costmodel takes the point estimate, never a bound.
    """
    waits, why = _label_waits(label)
    if waits is None:
        return None, why
    mid = _nonneg(_field(waits.get("pre_start_s"), "mid"))
    if mid is None:
        return None, "evidence['waits']['pre_start_s'] has no non-negative 'mid'"
    return mid, None


def label_started_at(label: Any) -> float | None:
    """evidence["container"]["started_at_wall"] of a JobLabel: the serving container's last
    parsed startedAt seen in a usable poll before pickup [S1, M5], or None when the polls
    captured none (or the value is not a finite number)."""
    if label is None:
        return None
    return _num(_field(_field(_field(label, "evidence"), "container"), "started_at_wall"))


def label_pull_s(label: Any) -> float | None:
    """The pull time a session with this first JobLabel adds under billed_start_b_pull [AD6].

    For a COLD_PULL label: its initialising time, waits.initializing_s.mid (the point estimate,
    in a wait window that ends at the process start, M4); None when that evidence is missing, so
    the pull-billed score is not guessed. Any other label (or none): 0.0.
    """
    if _label_name(label) != _COLD_PULL:
        return 0.0
    waits, _ = _label_waits(label)
    return _nonneg(_field(waits.get("initializing_s"), "mid")) if waits is not None else None


def label_crash_restart(label: Any) -> bool:
    """Does a JobLabel show a crash restart before its pickup (PROTOCOL 3.7's C1 exclusion)?

    Crash restarts are billed as separate short runs that the session model does not predict,
    so reconcile leaves out every bucket group holding such a job. True for the label
    UNHEALTHY_RESTART, or when the evidence shows a poll with the serving worker UNHEALTHY
    between submit and pickup: waits.unhealthy_s with a positive lo or mid (a poll inside the
    window always gives mid > 0), the window's poll statuses (polls.serving_statuses), or a
    rule's unhealthy_polls count. waits.unhealthy_s.hi alone is not enough: it also counts
    intervals that only touch a poll outside the window. A job without a label shows nothing.
    """
    if label is None:
        return False
    if _label_name(label) == _UNHEALTHY_RESTART:
        return True
    evidence = _field(label, "evidence")
    unhealthy = _field(_field(evidence, "waits"), "unhealthy_s")
    if any((_nonneg(_field(unhealthy, key)) or 0.0) > 0 for key in ("lo", "mid")):
        return True
    statuses = _field(_field(evidence, "polls"), "serving_statuses")
    if isinstance(statuses, (list, tuple)) and any(_name(s) == "UNHEALTHY" for s in statuses):
        return True
    return (_int(_field(_field(evidence, "numbers"), "unhealthy_polls")) or 0) > 0


def label_unpriced_start(label: Any) -> str | None:
    """Why a session starting with this JobLabel cannot be priced, or None (PROTOCOL 3.7, v0.4).

    Only an UNLABELLED label stops pricing: the labeller found the evidence missing, so the
    start may be a crash restart, a kept-alive gap or a resume, and each is billed differently.
    The commonest case is constants.SCALE_DOWN_UNOBSERVED, a same-process job after a long gap
    whose polls decided neither KEPT_ALIVE nor RESUMED. A job without any label is not
    UNLABELLED: callers that pass no labels keep v0.3's pricing from the job records alone.
    """
    if _label_name(label) != _UNLABELLED:
        return None
    reason = _text(_field(_field(label, "evidence"), "reason"))
    if reason == constants.SCALE_DOWN_UNOBSERVED:
        return (f"its first job is UNLABELLED ({reason}): no poll showed whether the worker scaled down in "
                "the gap, so it is neither a continuation nor a priceable resumed start")
    return f"its first job is UNLABELLED ({reason or 'no reason recorded'})"


def sessions(
    jobs: Iterable[Mapping[str, Any] | JobRecord],
    labels: Iterable[Any] | None,
    idle_timeout_s: float,
    tol_s: float = constants.IDLE_TOLERANCE_S,
    *,
    run_id: str | None = None,
    arm: str | None = None,
    endpoint_id: str | None = None,
    gpus: Mapping[str, str] | None = None,
) -> list[Session]:
    """Group the timed jobs of one run into billing sessions.

    A WARM job continues the session when its gap is at most the idle timeout + tol; a longer
    gap starts a new session whatever the label says. A KEPT_ALIVE job continues the session
    whatever its gap: the polls proved the worker kept running, so the gap is billed in full.
    Every other job (RESUMED included) starts a new session. An UNLABELLED job also starts one,
    whose start cannot be priced (Session.unpriced_start): a same-process job after a long gap
    with the scale-down unobserved is neither a continuation nor a priceable resumed start, so
    it is kept apart and priced with usd None rather than guessed. labels are the labeller's
    JobLabels, as dicts or objects with job_seq, label, modifiers and evidence; a job without a
    label falls back to proof_of_warmth, which can never show KEPT_ALIVE. The endpoint id, arm
    and worker -> gpuTypeId map are not in job_done events, so the caller passes them (see
    sessions_from_events). Jobs that never ran to an end belong to no session.
    """
    idle, tol = _check_idle(idle_timeout_s), _check_tol(tol_s)
    records = _records(jobs)
    proofs = {w.job_seq: w for w in _proofs(records, idle, tol)}
    by_seq = _labels_by_seq(labels)
    groups: list[list[JobRecord]] = []
    for rec in records:
        if rec.timing == "none":
            continue
        if groups and _continues(groups[-1][-1], rec, by_seq.get(rec.job_seq), proofs[rec.job_seq], idle + tol):
            groups[-1].append(rec)
        else:
            groups.append([rec])
    rid = run_id or next((r.run_id for r in records if r.run_id), None)
    context = dict(run_id=rid, arm=arm, endpoint_id=endpoint_id, gpus=gpus or {}, idle=idle)
    return [_session(i, group, by_seq, proofs, **context) for i, group in enumerate(groups, start=1)]


def _labels_by_seq(labels: Iterable[Any] | None) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for label in labels or ():
        seq = _int(_field(label, "job_seq"))
        if seq is None:
            raise ValueError("a label has no integer job_seq")
        if seq in out:
            raise ValueError(f"two labels for job_seq {seq}")
        out[seq] = label
    return out


def _continues(prev: JobRecord, cur: JobRecord, label: Any, proof: Warmth, limit: float) -> bool:
    """Does `cur` continue the session that `prev` ended? A KEPT_ALIVE label, or a WARM label
    (or, without a label, the proof) and a gap within the limit."""
    gap = _gap(prev, cur)
    if gap is None:
        return False
    name = _label_name(label)
    if name == _KEPT_ALIVE:
        return True
    warm = name == _WARM if name is not None else proof.warm
    return warm and gap <= limit


def _start_kind(label: str | None, first: JobRecord) -> str:
    """RESUMED if labelled so; without a decisive label, if the process had served jobs before."""
    if label == _RESUMED_LABEL:
        return RESUMED
    if label in _OLD_PROCESS_LABELS and (first.jobs_served_before or 0) >= 1:
        return RESUMED
    return NEW_PROCESS


def _session(
    index: int, group: list[JobRecord], by_seq: Mapping[int, Any], proofs: Mapping[int, Warmth], *,
    run_id: str | None, arm: str | None, endpoint_id: str | None, gpus: Mapping[str, str], idle: float,
) -> Session:
    first = group[0]
    label = by_seq.get(first.job_seq)
    name = _label_name(label)
    worker = first.worker_id or first.pod_id
    modifiers = tuple(m for m in (_name(v) for v in (_field(label, "modifiers") or ())) if m)
    pre_start, why = label_pre_start(label)
    started_at = label_started_at(label)
    a_note = None if pre_start is not None or started_at is not None else (
        f"no evidence['container']['started_at_wall'] and no pre-start time ({why})")
    kept = tuple(r.job_seq for r in group[1:] if _label_name(by_seq.get(r.job_seq)) == _KEPT_ALIVE)
    return Session(
        session_id=f"{run_id}#{index}" if run_id else f"s{index}",
        run_id=run_id,
        arm=arm,
        endpoint_id=endpoint_id,
        worker_id=worker,
        gpu_type=_text(gpus.get(worker)) if worker else None,
        idle_timeout_s=idle,
        start_label=name,
        start_modifiers=modifiers,
        start_kind=_start_kind(name, first),
        jobs=tuple(group),
        pre_start_s=pre_start,
        started_at_wall=started_at,
        start_a_note=a_note,
        pull_s=label_pull_s(label),
        unproven_warm=_unproven(group, proofs, kept),
        kept_alive=kept,
        crash_jobs=tuple(r.job_seq for r in group if label_crash_restart(by_seq.get(r.job_seq))),
        unpriced_start=label_unpriced_start(label),
    )


def _unproven(group: Sequence[JobRecord], proofs: Mapping[int, Warmth], kept: Collection[int]) -> tuple[int, ...]:
    """Jobs a label kept in the session without proof: a WARM job that proof_of_warmth could not
    prove, or a KEPT_ALIVE job whose process identity differs from the previous job's (its gap
    exceeds the idle timeout by definition, so only the identity can be checked)."""
    out = []
    for prev, cur in zip(group, group[1:]):
        proven = _identity_problem(prev, cur) is None if cur.job_seq in kept else proofs[cur.job_seq].warm
        if not proven:
            out.append(cur.job_seq)
    return tuple(out)


# --------------------------------------------------------------------------- billed starts


def billed_start_a(session: Session) -> float | None:
    """S_a, descriptive (PROTOCOL 3.7 a) [M5]: pickup - started_at_wall when the polls captured
    the serving container's startedAt; otherwise the first job's delayTime - its pre-start time;
    floored at 0. startedAt comes first because it is the platform's own mark of the container's
    start, where the delay-based estimate rests on poll midpoints. None without either path's
    facts, and None for a start that cannot be priced (Session.unpriced_start)."""
    if session.unpriced_start is not None:
        return None
    first = session.jobs[0]
    if session.started_at_wall is not None and first.pickup_wall is not None:
        return max(0.0, first.pickup_wall - session.started_at_wall)
    if first.delay_s is not None and session.pre_start_s is not None:
        return max(0.0, first.delay_s - session.pre_start_s)
    return None


def billed_start_b(session: Session, c: float | Sequence[float] | StartConstants = 0.0) -> float | None:
    """S_b: in-worker (pickup - process start) + c_new; for a RESUMED process, c_resumed alone.

    A resumed process started in an earlier life, so its process age is not start-up time
    (PROTOCOL 3.7 b; the digest's open question, settled as a separate constant). Returns
    None when a new process lacks the in-worker stamps or they contradict each other, and for
    a start that cannot be priced (Session.unpriced_start), whatever its start kind.

    [AD141] A FlashBoot restore is priced from the restored process, never from the cached
    original start: when the first job's pickup identity shows a restore (JobRecord.restore, for
    example a counter-0 process restored from a pre-job snapshot on another host), the in-worker
    time runs from the pickup-time re-read process start (JobRecord.reread_start_wall). Without a
    usable re-read the start cannot be priced (None): its bucket group is left out as unpriced.
    """
    consts = start_constants(c)
    if session.unpriced_start is not None:
        return None
    if session.start_kind == RESUMED:
        return consts.resumed
    first = session.jobs[0]
    process_start = first.reread_start_wall if first.restore else first.proc_start_wall
    if first.timing != "worker" or first.pickup_wall is None or process_start is None:
        return None
    in_worker = first.pickup_wall - process_start
    return in_worker + consts.new_process if in_worker >= 0 else None


def restore_unpriced(session: Session) -> bool:
    """[AD141] A new-process start whose pickup identity shows a restore but has no usable re-read of
    the process start: definition (b) cannot price it, so its bucket group is left out as unpriced."""
    first = session.jobs[0]
    return (session.unpriced_start is None and session.start_kind != RESUMED and first.restore
            and first.reread_start_wall is None)


def billed_start_b_pull(session: Session, c: float | Sequence[float] | StartConstants = 0.0) -> float | None:
    """S_b with the pull billed: billed_start_b(session, c) + session.pull_s [AD6].

    Descriptive only (PROTOCOL 3.7): a COLD_PULL session scored as if RunPod billed its image
    pull, so reconcile can show whether the invoices include pulls. pull_s is 0 for every start
    that is not COLD_PULL, so this equals S_b there. None when S_b is None or the pull time of a
    COLD_PULL start is unknown.
    """
    start = billed_start_b(session, c)
    if start is None or session.pull_s is None:
        return None
    return start + session.pull_s


# --------------------------------------------------------------------------- pricing


@dataclass(frozen=True)
class SessionCost:
    """The model's charge for one session under one start definition.

    billed_s = ceil(billed_s_raw), with billed_s_raw = start_s + exec_s + gaps_s + idle_s +
    drain_extension_s; gaps are capped at the idle timeout and the excess is kept in
    gap_excess_s, except the gap before a KEPT_ALIVE job, which is billed in full (included in
    gaps_s and also summed in kept_alive_s). drain_extension_s is the part of the tail past the
    idle timeout that teardown drain polls showed the serving worker running [M10, AD5, AD37]:
    it is billed like the idle tail, and tail_end_wall is where the extended tail ends (None
    without an extension). c_s is the constant included in start_s (definitions b and b_pull;
    0 for a). start_def is 'a', 'b' or 'b_pull' (b with a COLD_PULL session's pull billed,
    descriptive, AD6). rate_usd_s is the rate of the session's GPU type in its own run's rates
    snapshot. pre_start_s, started_at_wall and pull_s repeat the session's (a) and pull facts.
    Fields that cannot be computed are None and `note` says why; usd is None whenever the
    session cannot be priced. An unpriced session keeps its timeline (`interval`, from its first
    pickup when the start is unknown), so reconcile can leave out only its bucket group (v0.4).
    crash_jobs repeats Session.crash_jobs and unpriced_start repeats Session.unpriced_start,
    so reconcile can tell why the session's bucket group is left out of C1; first_submit_wall and
    unhealthy_walls repeat the session's, for the UNHEALTHY-poll rule of crash groups [AD142].
    Disk is billed separately by RunPod and is not modelled.
    """

    session_id: str
    run_id: str | None
    arm: str | None
    endpoint_id: str | None
    worker_id: str | None
    gpu_type: str | None
    start_def: str
    start_kind: str
    start_label: str | None
    n_jobs: int
    start_s: float | None
    c_s: float
    exec_s: float | None
    gaps_s: float
    gap_excess_s: float
    idle_s: float
    billed_s_raw: float | None
    billed_s: int | None
    rate_usd_s: float | None
    usd: float | None
    first_pickup_wall: float | None
    end_wall: float | None
    note: str | None = None
    kept_alive_s: float = 0.0
    crash_jobs: tuple[int, ...] = ()
    unpriced_start: str | None = None
    drain_extension_s: float = 0.0
    tail_end_wall: float | None = None
    pre_start_s: float | None = None
    started_at_wall: float | None = None
    pull_s: float | None = 0.0
    first_submit_wall: float | None = None
    unhealthy_walls: tuple[float, ...] = ()

    @property
    def priced(self) -> bool:
        return self.usd is not None

    @property
    def crash_restart(self) -> bool:
        """True when the session holds a job with a crash restart (PROTOCOL 3.7)."""
        return bool(self.crash_jobs)

    @property
    def unpriced(self) -> bool:
        """True for a session with a timeline but no price: PROTOCOL 3.7 (v0.4) leaves its bucket
        group out of C1, where a session without a timeline makes its endpoint not evaluable."""
        return self.usd is None and self.interval is not None

    @property
    def interval(self) -> tuple[float, float] | None:
        """Wall-clock span the model bills: billed start to the last job's end plus the idle tail,
        and plus the drain extension when teardown showed the worker running past its due stop."""
        if self.first_pickup_wall is None or self.end_wall is None:
            return None
        return self.first_pickup_wall - (self.start_s or 0.0), self.end_wall + self.idle_s + self.drain_extension_s


RatesLookup = Callable[[str | None], tuple[Mapping[str, float] | None, str | None]]


def price_sessions(
    sessions: Iterable[Session],
    rates_by_run: Mapping[str, Any],
    idle_timeout_s: float | None,
    start_def: str,
    c: float | Sequence[float] | StartConstants = 0.0,
) -> list[SessionCost]:
    """Price each session: S + sum(exec) + sum(gaps capped at idle) + idle + drain extension, ceil
    per session, times the rate of the session's GPU type in its own run's rates. The gap before
    a KEPT_ALIVE job is not capped: the worker kept running through it (PROTOCOL 3.7). The drain
    extension is the tail past the idle timeout that teardown showed the worker running
    [M10, AD5]; with an idle_timeout_s override it is recomputed so the tail still ends at the
    session's tail_end_wall.

    rates_by_run maps run_id -> {gpuTypeId: usd_per_s} (rates_from_events builds it from each
    run's run_start.rates); one plain {gpuTypeId: usd_per_s} mapping is also accepted and then
    prices every session. start_def is 'a', 'b' or 'b_pull' (b with a COLD_PULL session's pull
    billed, descriptive only, AD6); c is used by 'b' and 'b_pull' only. idle_timeout_s None
    uses each session's own idle timeout. A session that cannot be priced is returned with usd
    None and a note, never dropped, so the reconciliation can tell an incomplete prediction
    from a wrong one. That includes a session whose start cannot be priced (an UNLABELLED first
    job, Session.unpriced_start, or a start missing the facts its definition needs); it keeps
    its timeline so reconcile leaves out only its bucket group (PROTOCOL 3.7, v0.4).
    """
    if start_def not in PRICE_DEFINITIONS:
        raise ValueError(f"start_def must be one of {', '.join(PRICE_DEFINITIONS)}")
    consts = start_constants(c)
    lookup = _rates_lookup(rates_by_run)
    return [_price(s, *lookup(s.run_id), idle_timeout_s, start_def, consts) for s in sessions]


def _rates_lookup(rates_by_run: Mapping[str, Any]) -> RatesLookup:
    """run_id -> (rates, why there are none). A mapping whose values are all mappings is per run;
    one whose values are all numbers is a single snapshot for every session."""
    if not isinstance(rates_by_run, Mapping):
        raise ValueError("rates_by_run must be a mapping")
    values = list(rates_by_run.values())
    if values and all(isinstance(v, Mapping) for v in values):
        def per_run(run_id: str | None) -> tuple[Mapping[str, float] | None, str | None]:
            if run_id is None:
                return None, "the session has no run id, so its run's rates are unknown"
            rates = rates_by_run.get(run_id)
            if rates is None:
                return None, f"no rates recorded for run {run_id} (run_start.rates)"
            return rates, None

        return per_run
    if all(_num(v) is not None for v in values):
        return lambda run_id: (rates_by_run, None)
    raise ValueError("rates_by_run must map run_id to {gpuTypeId: usd_per_s}, or be one such mapping")


def _price(
    session: Session, rates: Mapping[str, float] | None, rates_note: str | None,
    idle_timeout_s: float | None, start_def: str, consts: StartConstants,
) -> SessionCost:
    idle = session.idle_timeout_s if idle_timeout_s is None else _check_idle(idle_timeout_s)
    notes: list[str] = []
    start, c_s = _start(session, start_def, consts, notes)
    execs = [job.exec_s for job in session.jobs]
    exec_s = None if any(e is None for e in execs) else math.fsum(execs)
    if exec_s is None:
        notes.append("a job has no execution time")
    gaps_s, excess_s, unknown, kept_s = _gaps(session.jobs, idle, frozenset(session.kept_alive))
    if unknown:
        notes.append(f"{unknown} gap(s) without timing priced at the idle timeout")
    extension = _extension_s(session, idle)
    raw = None if start is None or exec_s is None else start + exec_s + gaps_s + idle + extension
    billed = None if raw is None else math.ceil(round(raw, 3) - _CEIL_EPS)
    rate = _session_rate(rates, rates_note, session.gpu_type, notes)
    return SessionCost(
        session_id=session.session_id,
        run_id=session.run_id,
        arm=session.arm,
        endpoint_id=session.endpoint_id,
        worker_id=session.worker_id,
        gpu_type=session.gpu_type,
        start_def=start_def,
        start_kind=session.start_kind,
        start_label=session.start_label,
        n_jobs=len(session.jobs),
        start_s=start,
        c_s=c_s,
        exec_s=exec_s,
        gaps_s=gaps_s,
        gap_excess_s=excess_s,
        idle_s=idle,
        billed_s_raw=raw,
        billed_s=billed,
        rate_usd_s=rate,
        usd=billed * rate if billed is not None and rate is not None else None,
        first_pickup_wall=session.jobs[0].pickup_wall,
        end_wall=session.jobs[-1].end_wall,
        note="; ".join(notes) or None,
        kept_alive_s=kept_s,
        crash_jobs=session.crash_jobs,
        unpriced_start=session.unpriced_start,
        drain_extension_s=extension,
        tail_end_wall=session.tail_end_wall if extension > 0 else None,
        pre_start_s=session.pre_start_s,
        started_at_wall=session.started_at_wall,
        pull_s=session.pull_s,
        first_submit_wall=session.first_submit_wall,
        unhealthy_walls=session.unhealthy_walls,
    )


def _extension_s(session: Session, idle: float) -> float:
    """The tail past `idle` that ends at the session's tail_end_wall; 0 without one. With the
    session's own idle timeout this is Session.drain_extension_s."""
    end = session.jobs[-1].end_wall
    if session.tail_end_wall is None or end is None:
        return 0.0
    return max(0.0, session.tail_end_wall - (end + idle))


def _start(session: Session, start_def: str, consts: StartConstants, notes: list[str]) -> tuple[float | None, float]:
    """(billed start, constant included in it) under one definition, noting why it is missing."""
    c_s = 0.0 if start_def == "a" else consts.for_kind(session.start_kind)
    if session.unpriced_start is not None:
        notes.append(f"start ({start_def}) cannot be priced: {session.unpriced_start}")
        return None, c_s
    if start_def == "a":
        start = billed_start_a(session)
        if start is None:
            notes.append(f"start (a) needs {_a_missing(session)}")
        return start, c_s
    start = billed_start_b(session, consts)
    if start is None and restore_unpriced(session):
        notes.append(f"start ({start_def}) cannot be priced: the first job's pickup identity shows a restore "
                     "(FlashBoot) and holds no usable re-read of the process start [AD141]")
    elif start is None:
        notes.append(f"start ({start_def}) needs the first job's in-worker pickup and process start")
    elif start_def == START_B_PULL:
        start = billed_start_b_pull(session, consts)
        if start is None:
            notes.append("start (b_pull) needs the COLD_PULL job's initialising time (waits.initializing_s.mid)")
    return start, c_s


def _a_missing(session: Session) -> str:
    """What definition (a) lacks for a session, for its SessionCost note."""
    if session.started_at_wall is None and session.pre_start_s is None:
        return f"the first job's startedAt or pre-start evidence: {session.start_a_note}"
    return "the first job's delayTime (its label gives a pre-start time but no startedAt)"


def _gaps(jobs: Sequence[JobRecord], idle: float, kept_alive: Collection[int] = ()) -> tuple[float, float, int, float]:
    """(billed gap seconds, seconds above the cap, gaps without timing, KEPT_ALIVE seconds).

    A gap bills at most the idle timeout, because the worker scales down after it; the gap
    before a KEPT_ALIVE job bills in full, because the polls showed the worker still RUNNING.
    """
    billed, excess, unknown, kept = 0.0, 0.0, 0, 0.0
    for prev, cur in zip(jobs, jobs[1:]):
        gap = _gap(prev, cur)
        if gap is None:
            billed, unknown = billed + idle, unknown + 1
            continue
        gap = max(0.0, gap)
        if cur.job_seq in kept_alive:
            billed, kept = billed + gap, kept + gap
            continue
        billed += min(gap, idle)
        excess += max(0.0, gap - idle)
    return billed, excess, unknown, kept


def _session_rate(
    rates: Mapping[str, float] | None, rates_note: str | None, gpu_type: str | None, notes: list[str]
) -> float | None:
    if rates is None:
        notes.append(f"not priced: {rates_note}")
        return None
    try:
        return rate_for(rates, gpu_type)
    except KeyError as err:
        notes.append(f"not priced: {err.args[0]}")
        return None


# --------------------------------------------------------------------------- from events


def gpu_map(events: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Worker id -> gpuTypeId from successful worker polls (the single map; analysis uses it).

    The last non-null value wins, because gpuTypeId stays null until a worker is placed. A
    failed poll (an HTTP status other than 200, or workers null) says nothing and is skipped.
    """
    out: dict[str, str] = {}
    for event in events:
        if not isinstance(event, Mapping) or event.get("type") != "workers":
            continue
        if not isinstance(event.get("workers"), list) or event.get("http_status") not in (None, 200):
            continue
        for row in event["workers"]:
            if isinstance(row, Mapping) and _text(row.get("id")) and _text(row.get("gpuTypeId")):
                out[_text(row["id"])] = _text(row["gpuTypeId"])
    return out


def endpoint_from_events(events: Iterable[Mapping[str, Any]]) -> str | None:
    """The run's endpoint id (job_done events do not carry it): endpoint_created, else
    endpoint_verified. One run creates one endpoint."""
    events = [e for e in events if isinstance(e, Mapping)]
    for kind in ("endpoint_created", "endpoint_verified"):
        ids = {_text(e.get("endpoint_id")) for e in events if e.get("type") == kind} - {None}
        if len(ids) > 1:
            raise ValueError("the events name more than one endpoint: pass the events of one run")
        if ids:
            return ids.pop()
    return None


def idle_timeout_from_events(events: Iterable[Mapping[str, Any]]) -> float:
    """The idle timeout of one run: endpoint_verified.workers.idleTimeout, else
    run_start.settings.idle_timeout_s; raises if neither is present.

    The read-back wins because it is what RunPod applied (REST v2 defaults idleTimeout to 10 s),
    and endpoint_verified survives the public export, so raw and public data price alike. The
    labeller's callers and analysis use this one rule.
    """
    events = [e for e in events if isinstance(e, Mapping)]
    read_back = [_field(e.get("workers"), "idleTimeout") for e in events if e.get("type") == "endpoint_verified"]
    planned = [_field(e.get("settings"), "idle_timeout_s") for e in events if e.get("type") == "run_start"]
    for source, values in (("endpoint_verified.workers.idleTimeout", read_back), ("run_start.settings.idle_timeout_s", planned)):
        found = {_check_idle(v) for v in values if v is not None}
        if len(found) > 1:
            raise ValueError(f"the events disagree on {source}: pass the events of one run")
        if found:
            return found.pop()
    raise ValueError("no idle timeout in the events (endpoint_verified or run_start.settings)")


def _event_time(event: Mapping[str, Any]) -> float | None:
    """A workers event's poll time: t_recv (when the answer or failure arrived), else t_wall."""
    t = _num(event.get("t_recv"))
    return t if t is not None else _num(event.get("t_wall"))


def _whole(value: Any) -> int | None:
    """A whole number >= 1 (an int, or an integral float such as JSON's 1.0), else None."""
    number = _num(value)
    return int(number) if number is not None and number.is_integer() and number >= 1 else None


def _run_settings(events: Sequence[Mapping[str, Any]]) -> tuple[float, int]:
    """(uptime lag, workers_max) of one run, as the labeller reads them: run_start's
    rule_constants.uptime_lag_s (else constants.UPTIME_LAG_S) and run_start.workers_max (else
    endpoint_verified.workers.max, else 1). A malformed value falls through to the next source."""
    starts = [e for e in events if e.get("type") == "run_start"]
    lag = next((v for e in starts if (v := _nonneg(_field(e.get("rule_constants"), "uptime_lag_s"))) is not None),
               constants.UPTIME_LAG_S)
    sources = [e.get("workers_max") for e in starts]
    sources += [_field(e.get("workers"), "max") for e in events if e.get("type") == "endpoint_verified"]
    workers_max = next((w for w in map(_whole, sources) if w is not None), 1)
    return lag, workers_max


def _usable_poll(event: Mapping[str, Any], workers_max: int) -> bool:
    """A usable poll [S3, AD54]: answered 200 with a workers list, and not status-unreliable by
    its own flag or by its rows (more rows listed RUNNING than workers_max)."""
    rows = event.get("workers")
    return (event.get("http_status") == 200 and isinstance(rows, list) and event.get("status_unreliable") is not True
            and not workerstate.status_unreliable(rows, workers_max))


def _same_endpoint(event: Mapping[str, Any], endpoint_id: str | None) -> bool:
    """True unless the event and the session both name an endpoint and the two differ."""
    named = _text(event.get("endpoint_id"))
    return endpoint_id is None or named is None or named == endpoint_id


def drain_extension(session: Session, events: Iterable[Mapping[str, Any]]) -> tuple[float, float | None]:
    """(drain_extension_s, tail_end_wall) of an endpoint's last session [M10, AD5, AD37, AD54].

    The session is extended only on evidence that its serving worker ran past its due stop. Let e
    be its last job's end and idle its idle timeout. A usable workers event with phase "drain"
    (a teardown drain poll) qualifies when it lists the serving worker RUNNING or UNHEALTHY, or
    the worker's row has a container clock with ct > e + idle + CLOCK_SLACK_S. Each qualifying
    poll gives an end: ct itself when the row is listed THROTTLED with a clock, or the clock is
    frozen (t_recv - ct > the run's uptime lag), because a stopped worker stays listed THROTTLED
    with its frozen clock, which reads as fresh for the lag; otherwise the midpoint between the
    poll and the next workers event of any phase (else the endpoint's deleted_wall that follows
    it; else no end). A clock ahead of its poll (workerstate.clock_ahead: a resumed container, whose
    startedAt was reset while its uptime kept counting) gives no time, so it neither qualifies a
    poll nor gives an end: only the row's status does [AD160]. With m the latest end, the tail ends
    at m when m > e + idle. Possibly billing is not evidence: an up clock may be a stopped
    container's. Pass the run's events before its first recovery_start plus the whole file's
    endpoint_deleted events.
    """
    events = [e for e in events if isinstance(e, Mapping)]
    last = session.jobs[-1]
    worker, end = last.worker_id or last.pod_id or session.worker_id, last.end_wall
    if worker is None or end is None:
        return 0.0, None
    lag, workers_max = _run_settings(events)
    polls = sorted(((t, i, e) for i, e in enumerate(events)
                    if e.get("type") == "workers" and _same_endpoint(e, session.endpoint_id)
                    and (t := _event_time(e)) is not None), key=lambda p: (p[0], p[1]))
    deletions = sorted(w for e in events
                       if e.get("type") == "endpoint_deleted" and _same_endpoint(e, session.endpoint_id)
                       and (w := _num(e.get("deleted_wall"))) is not None)
    due = end + session.idle_timeout_s + constants.CLOCK_SLACK_S
    ends = [stop for k in range(len(polls))
            if (stop := _drain_end(polls, k, deletions, worker, due, lag, workers_max)) is not None]
    latest = max(ends, default=None)
    if latest is None or latest <= end + session.idle_timeout_s:
        return 0.0, None
    return latest - (end + session.idle_timeout_s), latest


def _drain_end(polls: Sequence[tuple[float, int, Mapping[str, Any]]], k: int, deletions: Sequence[float],
               worker: str, due: float, lag: float, workers_max: int) -> float | None:
    """The end that poll k gives under drain_extension's rule, or None when it does not qualify."""
    t, _, poll = polls[k]
    if poll.get("phase") != constants.POLL_PHASE_DRAIN or not _usable_poll(poll, workers_max):
        return None
    row = workerstate.row_of(poll["workers"], worker)
    if row is None:
        return None
    status = workerstate.status_of(row)
    ct = None if workerstate.clock_ahead(row, t) else workerstate.container_time(row)
    if not (status in constants.BILLED_STATUSES or (ct is not None and ct > due)):
        return None
    if ct is not None and (status == "THROTTLED" or t - ct > lag):
        return ct
    following = polls[k + 1][0] if k + 1 < len(polls) else next((d for d in deletions if d >= t), None)
    return (t + following) / 2 if following is not None else None


def sessions_from_events(
    events: Iterable[Mapping[str, Any]],
    labels: Iterable[Any] | None = None,
    idle_timeout_s: float | None = None,
    tol_s: float = constants.IDLE_TOLERANCE_S,
) -> list[Session]:
    """Sessions of one run straight from its events.jsonl records and its JobLabels.

    Fills in what job_done events lack: the run id, the arm (run_start), the endpoint id
    (endpoint_created), each worker's GPU type (gpu_map) and, for S_a, the first job's startedAt
    and pre-start time from its label. idle_timeout_s None reads it with idle_timeout_from_events.
    The endpoint's last session gets its drain extension (drain_extension).

    Only the events before the run's first recovery_start are read (jsonl.before_marker): what
    follows comes from `teardown --run`, not from the run [T5, M14]. The one exception is the
    endpoint_deleted events, read from the whole input, because a crashed run's deletion is
    confirmed by that later process. So callers may pass the whole file, or the cut events plus
    the whole file's endpoint_deleted events; the result is the same. Pass labels computed from
    the cut events.
    """
    events = [e for e in events if isinstance(e, Mapping)]
    run_ids = {_text(e.get("run_id")) for e in events} - {None}
    if len(run_ids) > 1:
        raise ValueError("the events belong to more than one run")
    own = jsonl.before_marker(events)
    later_deletions = [e for e in events[len(own):] if e.get("type") == "endpoint_deleted"]
    arm = next((_text(e.get("arm")) for e in own if e.get("type") == "run_start"), None)
    out = sessions(
        [e for e in own if e.get("type") == "job_done"],
        labels,
        idle_timeout_from_events(own) if idle_timeout_s is None else idle_timeout_s,
        tol_s,
        run_id=run_ids.pop() if run_ids else None,
        arm=arm,
        endpoint_id=endpoint_from_events(own),
        gpus=gpu_map(own),
    )
    if out:
        extension, tail = drain_extension(out[-1], own + later_deletions)
        out[-1] = replace(out[-1], drain_extension_s=extension, tail_end_wall=tail)
    return _with_unhealthy_walls(out, own)


def _with_unhealthy_walls(found: list[Session], events: Sequence[Mapping[str, Any]]) -> list[Session]:
    """[AD142] Each session with its first job's submit wall (the submit event of its job_id, else
    of its job_seq: submit_wall, else t_wall) and the times of the run's usable polls (any phase,
    so drain polls too) that list one of its serving workers UNHEALTHY. Pass the run's events
    before its first recovery_start."""
    if not found:
        return found
    _, workers_max = _run_settings(events)
    by_id: dict[str, float] = {}
    by_seq: dict[int, float] = {}
    for e in events:
        if e.get("type") != "submit":
            continue
        wall = _num(e.get("submit_wall"))
        wall = wall if wall is not None else _num(e.get("t_wall"))
        if wall is None:
            continue
        if (job_id := _text(e.get("job_id"))) is not None:
            by_id.setdefault(job_id, wall)
        if (seq := _int(e.get("job_seq"))) is not None:
            by_seq.setdefault(seq, wall)
    unhealthy: dict[str, list[float]] = {}
    for e in events:
        if e.get("type") != "workers" or not _same_endpoint(e, found[0].endpoint_id) or not _usable_poll(e, workers_max):
            continue
        t = _event_time(e)
        if t is None:
            continue
        for row in e["workers"]:
            rid = _text(_field(row, "id")) if isinstance(row, Mapping) else None
            if rid is not None and workerstate.status_of(row) == "UNHEALTHY":
                unhealthy.setdefault(rid, []).append(t)
    out = []
    for session in found:
        first = session.jobs[0]
        submit = by_id.get(first.job_id) if first.job_id is not None else None
        submit = submit if submit is not None else by_seq.get(first.job_seq)
        workers = {w for job in session.jobs for w in (job.worker_id, job.pod_id) if w} | (
            {session.worker_id} if session.worker_id else set())
        walls = tuple(sorted({t for w in workers for t in unhealthy.get(w, ())}))
        out.append(replace(session, first_submit_wall=submit, unhealthy_walls=walls))
    return out

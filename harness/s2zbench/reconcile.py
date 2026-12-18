"""Invoice reconciliation (E5): the billing model's predictions against RunPod's hour buckets.

RunPod bills serverless GPU time per endpoint in hour buckets (GET /v2/billing/serverless with
bucketSize=hour), with no per-worker detail. This module loads stored bill reads, splits each
session's predicted seconds across hour buckets in proportion to wall time, fits the start
constants c >= 0 of definition (b) by NNLS, and reports for both start definitions:
per endpoint totals, per-bucket residuals, per-worker-run residuals, an OLS fit of billed on
predicted with bootstrap CIs, and the C1 verdicts (PROTOCOL section 7). Definition (b) is the
confirmatory one; (a) is computed and reported descriptively (Report.confirmatory) [M5].

Scope [M6]. The confirmatory C1 is one reconcile over every endpoint of the confirmatory arms
(constants.CONFIRMATORY_ARMS, scope 'all'): sessions of the pilot arms (E0, E1) are dropped and
counted in the notes, so they never enter C1 or a fit. A single-arm reconcile ('arm:<X>') is a
preview; 'arm:E1' is a pilot preview and says so.

Why cross-fitting (PROTOCOL 3.7). A constant fitted on an endpoint's own bills can absorb
billing the model does not explain, so scoring that endpoint with it tests nothing. C1 (b)
therefore predicts each endpoint with c fitted on the bucket groups of all the other endpoints
(leave one endpoint out). A fold's constant for a start kind must rest on at least
constants.FOLD_MIN_SESSIONS sessions of that kind from at least constants.FOLD_MIN_ENDPOINTS
other endpoints [M6], because a constant fitted on a few sessions, or on one endpoint's, is that
endpoint's noise, not a platform constant. Otherwise the fold takes the pooled constant for that
kind and is marked; the pooled fit includes the endpoint's own bills, so an endpoint whose
sessions include a marked kind is scored in-sample: it is reported but not judged [M6: every
start kind among its own sessions, a stricter rule than v0.4's judged sessions]. The pooled
(in-sample) fit is reported as a descriptive number only, and so is the score it would give.
Definition (a) has no fitted constant and is scored as is.

Why some bucket groups are not judged (PROTOCOL 3.7). RunPod bills each failed boot as its own
short run, which the session model does not predict, so a bucket group holding a crash restart
(costmodel.label_crash_restart: an UNHEALTHY_RESTART start, or a poll with the serving worker
UNHEALTHY between submit and pickup) is left out of both halves of C1 and out of the fit. So is
a group holding a session the model cannot price (v0.4), for example one whose start is
UNLABELLED: its bill cannot be compared with a prediction that does not exist. Leaving out the
group rather than the endpoint keeps the endpoint's other groups judged. Both kinds are counted
and their billed USD reported separately (crash_* and unpriced_*); crash groups are also scored
descriptively. A session excluded for another reason (bills read too soon, no endpoint id, no
timeline, no bill records) still makes its endpoint not evaluable, because its charge may sit
in any of the endpoint's buckets.

C1's verdict (C1Verdict.passes) is the aggregate test on the judged endpoints [M6, AD21]: per
endpoint, |billed_s - predicted_s| <= max(aggregate_tol x billed_s, constants.C1_RUN_FLOOR_S x
the worker runs in its judged groups), in seconds at its sessions' catalog rate, where billed
seconds = gpuAmount / the catalog rate of the GPU type (run_start.rates). The documented bill
records have no billed-time field. The floor keeps a short endpoint from failing on the
round-up alone. C1 is evaluable when at least one confirmatory arm ran in scope and each that
ran has at least MIN_JUDGED_PER_ARM judged endpoints (an arm that ran with no session counts
with 0), and not while any endpoint in scope belongs to a run whose bill is not settled
(settled_runs, PROTOCOL 5.7) [AD20]: an unsettled bill can still grow, so a verdict on it could
flip. Each reason names what is missing; passes is None when not evaluable. The per-run half is
secondary and descriptive (PROTOCOL 7). Report.c1_within_gpu repeats (b) with folds fitted only
within each GPU type, a descriptive check of the shared constant; on a GPU type without resumed
sessions (L40S: E4 runs FlashBoot off) it covers new-process starts only, and the notes say so
[M11].

Reported with C1, descriptively (PROTOCOL 7): each endpoint's leave-one-endpoint-out influence on
every verdict [AD94]: for each endpoint in C1's scope, judged or not, its sessions are left out of
every fold and of the judged set, the folds are refitted, and the (b) verdict, (a) scored the same
way and the within-GPU check are given without it, each with whether it flips; whether each
endpoint's 24 h read revised its 2 h read; the price scale (billed GPU USD against catalog rate x
modelled seconds; reported, never corrected); COLD_PULL groups scored with the pull billed
(costmodel.billed_start_b_pull, AD6); and the OLS fit, whose points are ordered by (arm, model,
run start time, bucket hour), so that the public dataset, whose ids are pseudonyms, reproduces
the bootstrap CIs.

Order [AD95]. The public export reproduces numbers.json exactly, list order included, and its
endpoint ids are pseudonyms that sort differently from the private ids. So every per-endpoint list
this module builds (endpoint totals, bucket groups and the runs, crash scores and COLD_PULL scores
that follow them, buckets, folds, in-sample endpoints, the not-evaluable reasons, influence,
revisions) and every reason string joined from them is ordered by ENDPOINT_ORDER: (arm, model, the
endpoint's first run_start wall time, the bucket hour where there is one), with the endpoint id
only as the final tie-break. The arm, model and start time come from run_meta; for a run without
them, the arm comes from the sessions, the model is '' and the start time is the endpoint's
earliest first pickup, which the export also keeps. The rows of every NNLS fit follow the same
order; the fit's sums are exactly rounded (math.fsum in stats.nnls), so its constants do not depend
on the row order in any case.

Bill reads made under an account-identity mismatch [AD82] are stored for the record in an
`identity_mismatch` subfolder, marked "identity_ok": false, and count for nothing: load_bills never
reads that folder, and read_bill_file gives no records for a document so marked.

Why bucket groups. RunPod did not split a session that crossed an hour pro rata (one from
08:57 to 09:03 was billed wholly in the 09:00 bucket), and its billing runs every five
minutes, so a session's charge can land in the next bucket. Worker-run residuals, the OLS and
the NNLS fit therefore use *bucket groups*: connected sets of hour buckets linked by sessions,
each session linked to every bucket its span overlaps, widened by constants.CLOCK_SLACK_S
before and constants.BILLING_ATTRIBUTION_SLACK_S after. A group's billed amount is the sum of
its buckets whatever RunPod's attribution rule.

C1 evaluability of the per-run half (PROTOCOL 7). It is evaluated only on groups holding
exactly one session: only there is a worker run "recovered from bucket sums". Sessions 60 s
apart share buckets, so in practice only E3's long-gap episodes qualify; the counts of
evaluable groups are reported. The per-bucket residuals use the time-proportional split and
are descriptive.

Each session is priced at its own run's run_start.rates (costmodel.price_sessions).

Standard library only (ARCHITECTURE principle 5).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from s2zbench import constants, stats
from s2zbench.clock import parse_utc_iso, utc_iso
from s2zbench.workerstate import real_number
from s2zbench.costmodel import (
    NEW_PROCESS,
    RESUMED,
    START_B_PULL,
    Session,
    SessionCost,
    StartConstants,
    price_sessions,
    restore_unpriced,
    start_constants,
)

HOUR_S = 3600.0
RUN_TOL_S = 2.0  # C1's descriptive per-run half: |billed - predicted| per worker run
AGGREGATE_TOL = 0.01  # C1: the relative part of the per-endpoint tolerance
EXPECTED_ROUND_UP_S = 0.5  # mean of ceil(x) - x when fractional parts are spread
PRIVATE_FORM, PUBLIC_FORM = "private", "public"
_BUCKET_SPANS = {"hour": 3600.0, "day": 86400.0, "week": 604800.0}
# PROTOCOL 7: C1 is evaluable only when each confirmatory arm that ran has at least this many
# judged endpoints. The arms are constants.CONFIRMATORY_ARMS (this name is kept for readers).
C1_ARMS_NEEDING_JUDGED = constants.CONFIRMATORY_ARMS
MIN_JUDGED_PER_ARM = 2
# Report.scope: the confirmatory reconcile over the confirmatory arms, or a single-arm preview.
SCOPE_ALL = "all"
SCOPE_ARM_PREFIX = "arm:"
# Report.confirmatory: definition (b) is the confirmatory one; (a) is descriptive [M5].
CONFIRMATORY_DEFINITION = "b"
# Fold.fallback_from names the pooled fit a marked constant came from.
POOLED = "pooled"
# C1Verdict.basis: how a verdict's predictions were made.
BASIS_AS_IS = "as is (no fitted constant)"
BASIS_CROSS_FITTED = "cross-fitted"
BASIS_GIVEN = "given constants (no fit)"
BASIS_IN_SAMPLE = "in-sample (descriptive only)"
BASIS_WITHIN_GPU = "cross-fitted within GPU type (descriptive only)"
# OlsFit.ordered_by: the order of the OLS points, which the bootstrap's resampling depends on [M6].
OLS_POINT_ORDER = ("arm", "model", "run start time", "bucket hour")
# The order of every per-endpoint list and joined reason string [AD95]: keys a pseudonym keeps, then
# the endpoint id (or the export's pseudonym) as the final tie-break only.
ENDPOINT_ORDER = ("arm", "model", "first run start time", "bucket hour", "endpoint id")
# Influence.verdicts: the C1 verdicts each endpoint's influence is given on [AD94].
INFLUENCE_VERDICTS = ("b", "a", "within_gpu")
# [AD82] A bill read made while the account identity did not match is stored for the record in this
# subfolder of <data>/bills/<account>/, with IDENTITY_OK_KEY false, and counts for nothing.
IDENTITY_MISMATCH_DIR = "identity_mismatch"
IDENTITY_OK_KEY = "identity_ok"

__all__ = [
    "HOUR_S", "RUN_TOL_S", "AGGREGATE_TOL", "PRIVATE_FORM", "PUBLIC_FORM",
    "C1_ARMS_NEEDING_JUDGED", "MIN_JUDGED_PER_ARM", "SCOPE_ALL", "SCOPE_ARM_PREFIX", "CONFIRMATORY_DEFINITION",
    "POOLED", "OLS_POINT_ORDER", "ENDPOINT_ORDER", "INFLUENCE_VERDICTS", "IDENTITY_MISMATCH_DIR", "IDENTITY_OK_KEY",
    "BillRecord", "Assignment", "CFit", "Fold", "CrossFit", "Exclusion", "BucketResidual", "GroupResidual",
    "RunResidual", "EndpointTotal", "CrashScore", "OlsFit", "C1Verdict", "Influence", "Revision", "PriceScale",
    "ColdPullScore", "Report",
    "read_bill_file", "load_bills", "latest_bills", "assign_to_buckets", "fit_c", "cross_fit",
    "c1_verdict", "reconcile",
]

# Why a bucket group is left out of C1 and of the fit (PROTOCOL 3.7). The unpriced texts avoid
# the words "crash" and "unhealthy", which mark crash-restart rows for readers of the report.
_CRASH, _UNPRICED = "crash", "unpriced"
_CRASH_NOTE = ("excluded from C1 and from the fit: a crash restart (an UNHEALTHY_RESTART start or the serving "
              "worker seen UNHEALTHY before pickup) is billed as separate runs the model does not predict")
_UNPRICED_NOTE = ("excluded from C1 and from the fit: it holds a session the model cannot price (for example an "
                  "UNLABELLED start), so its bill has no prediction to compare with")
_CRASH_REASON = "its bucket group holds a crash restart: left out of C1 and of the fit (PROTOCOL 3.7)"
_UNPRICED_REASON = "its bucket group is left out of C1 and of the fit (PROTOCOL 3.7)"
_UNPRICED_PEER_REASON = ("its bucket group holds a session the model cannot price: left out of C1 and of the fit "
                         "(PROTOCOL 3.7)")
_COLD_PULL = "COLD_PULL"


# --------------------------------------------------------------------------- helpers


def _num(value: Any) -> float | None:
    """A finite number as a float, else None: workerstate.real_number's rule [AD148]."""
    return real_number(value)


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _refuse_constant(name: str) -> float:
    raise ValueError(f"bill files must not contain {name}")


def _arm_key(arm: Any) -> str | None:
    """Arms compare case-blind: run_start spells them as plan.toml does ('E2')."""
    text = _text(arm)
    return text.upper() if text else None


def _names(values: Any, what: str) -> frozenset[str]:
    """A collection of ids (run ids, arm ids) as a frozenset of stripped strings. A bare string is
    refused, because iterating it would read 'E2' as the ids 'E' and '2'."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{what} must be a collection of ids, not {type(values).__name__}")
    out = set()
    for value in values:
        text = _text(value)
        if text is None:
            raise ValueError(f"{what} holds an empty or non-text id")
        out.add(text)
    return frozenset(out)


@dataclass(frozen=True)
class _Order:
    """ENDPOINT_ORDER [AD95]: endpoint id -> (arm, model, first run_start wall). endpoint() and
    bucket() give the sort keys. An endpoint without a key gets ('', '', inf) and so sorts by id
    before the others; reconcile keys every endpoint in scope, so that does not arise there."""

    keys: Mapping[str, tuple[str, str, float]] = field(default_factory=dict)

    def endpoint(self, endpoint_id: str | None) -> tuple[str, str, float, str]:
        arm, model, start = self.keys.get(endpoint_id, ("", "", math.inf)) if endpoint_id is not None else ("", "", math.inf)
        return arm, model, start, endpoint_id or ""

    def bucket(self, endpoint_id: str | None, hour: float | None) -> tuple[str, str, float, float, str]:
        arm, model, start, name = self.endpoint(endpoint_id)
        return arm, model, start, math.inf if hour is None else hour, name


def _endpoint_order(items: Iterable[Any], run_meta: Mapping[str, Any] | None = None) -> _Order:
    """The ORDER RULE's keys for the endpoints of sessions or session costs [AD95].

    Per endpoint, its first run is the one of its runs with the earliest run_meta start_wall (ties
    by run id). The arm and model come from that run's run_meta, the start time is its start_wall.
    Without run_meta for any of its runs (or without a start_wall there), the arm comes from its
    sessions, the model is '' and the start time is the earliest first pickup of its sessions: the
    export keeps both, so the order survives the pseudonyms. Ids are never consulted for the key.
    """
    meta = run_meta or {}
    runs: dict[str, set[str]] = defaultdict(set)
    arms: dict[str, set[str]] = defaultdict(set)
    seen: dict[str, float] = {}
    for item in items:
        endpoint_id = _text(getattr(item, "endpoint_id", None))
        if endpoint_id is None:
            continue
        run_id = _text(getattr(item, "run_id", None))
        if run_id is not None:
            runs[endpoint_id].add(run_id)
        arm = _arm_key(getattr(item, "arm", None))
        if arm is not None:
            arms[endpoint_id].add(arm)
        first = _first_pickup(item)
        seen[endpoint_id] = min(seen.get(endpoint_id, math.inf), math.inf if first is None else first)
    keys: dict[str, tuple[str, str, float]] = {}
    for endpoint_id, first_seen in seen.items():
        entries = []
        for run_id in runs[endpoint_id]:
            info = meta.get(run_id)
            if info is not None:
                start = _num(_field(info, "start_wall"))
                entries.append((math.inf if start is None else start, run_id, info))
        own_arm = min(arms[endpoint_id]) if arms[endpoint_id] else ""
        if entries:
            start, _, info = min(entries, key=lambda x: (x[0], x[1]))
            keys[endpoint_id] = (_arm_key(_field(info, "arm")) or own_arm, _text(_field(info, "model")) or "",
                                 first_seen if start == math.inf else start)
        else:
            keys[endpoint_id] = (own_arm, "", first_seen)
    return _Order(keys)


def _first_pickup(item: Any) -> float | None:
    """A session's first pickup wall (SessionCost.first_pickup_wall, or its first job's pickup)."""
    value = _num(getattr(item, "first_pickup_wall", None))
    if value is None:
        jobs = getattr(item, "jobs", None)
        if jobs:
            value = _num(getattr(jobs[0], "pickup_wall", None))
    return value


# --------------------------------------------------------------------------- bills


@dataclass(frozen=True)
class BillRecord:
    """One bucket of RunPod's serverless bill for one endpoint; amounts in USD.

    read_wall is when the bill was read (None if unknown), source the file it came from, run_id
    the run whose bills command read it, form 'private' (raw text, hash checked) or 'public'
    (the export's parsed copy), reads the number of reads that held this bucket and revised
    whether they disagreed. fee_usd is feeAmount, kept apart like the other components.
    """

    endpoint_id: str
    start: float
    end: float
    gpu_usd: float
    disk_usd: float
    total_usd: float
    cpu_usd: float = 0.0
    read_wall: float | None = None
    source: str | None = None
    reads: int = 1
    revised: bool = False
    run_id: str | None = None
    form: str | None = None
    fee_usd: float = 0.0


def load_bills(paths: Iterable[str | Path], *, latest_only: bool = True) -> list[BillRecord]:
    """BillRecords from stored bill reads (data/bills/<account_label>/<read_id>.json, or the
    public export's copies).

    A path may also be a directory, read recursively. A file inside a folder named
    IDENTITY_MISMATCH_DIR is never read, whether that folder is given, lies below the directory
    given, or holds a file given by name [AD82]: the reads stored there were made while the account
    identity did not match, are kept for the record and count for nothing. A document marked
    "identity_ok": false gives no records wherever it lies (read_bill_file). Buckets are read at
    least twice (>= 2 h and again at 24 h, PROTOCOL 5.7), so by default only the latest read of each
    (endpoint, start, end) is kept, marked `revised` when the reads disagree. With latest_only
    False every read is returned (reconcile's `reads`, for the revisions).
    """
    records: list[BillRecord] = []
    for path in _bill_files(paths):
        records.extend(read_bill_file(path))
    return latest_bills(records) if latest_only else sorted(records, key=_bill_order)


def _bill_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    """The bill files of each path: the path itself, or every *.json below a directory. A file inside
    an IDENTITY_MISMATCH_DIR folder (the directory given, one below it, or a file's own folder) is
    never read [AD82]."""
    for path in paths:
        p = Path(path)
        if not p.is_dir():
            if p.parent.name != IDENTITY_MISMATCH_DIR:
                yield p
            continue
        yield from sorted(f for f in p.rglob("*.json")
                          if IDENTITY_MISMATCH_DIR not in (p.name, *f.relative_to(p).parts[:-1]))


def _bill_order(record: BillRecord) -> tuple[str, float, float]:
    return record.endpoint_id, record.start, record.read_wall or 0.0


def read_bill_file(path: str | Path) -> list[BillRecord]:
    """The bucket records of one stored read of one endpoint, in either form ARCHITECTURE defines:

    - private: {read_wall, run_id, endpoint_ids: [id], query, response: <exact body text>,
      sha256}. The SHA-256 of the text's UTF-8 bytes must equal `sha256`, so a hand edit or a
      truncated file fails instead of being reconciled.
    - public: {read_wall, run_id, endpoint_ids, query, response: <parsed object>,
      raw_response_sha256}. The export pseudonymised the ids inside the object, so it cannot
      match the private hash and is not checked.

    response.records[] holds startTime, endTime, serverlessId, totalAmount, gpuAmount,
    cpuAmount, diskAmount and feeAmount. Every record must belong to the read's endpoint:
    account-wide reads are never stored. NaN and Infinity are refused.

    [AD82] A read made while the account identity did not match carries "identity_ok": false. It
    is stored for the record and counts for nothing, so it gives no records here (an empty list).
    A read without the key is a normal read; any value other than true or false is refused.
    """
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"), parse_constant=_refuse_constant)
    if not isinstance(doc, dict):
        raise ValueError(f"{p.name}: not a bill read object")
    if not _identity_ok(doc, p.name):
        return []
    response, form = _response(doc, p.name)
    ids = doc.get("endpoint_ids")
    endpoint_ids = [t for t in map(_text, ids) if t] if isinstance(ids, list) else []
    span = _bucket_span(doc.get("query"))
    context = dict(read_wall=_num(doc.get("read_wall")), source=p.name, run_id=_text(doc.get("run_id")), form=form)
    records = [_bill_record(rec, endpoint_ids, span, **context) for rec in response["records"]]
    foreign = sum(1 for r in records if endpoint_ids and r.endpoint_id not in endpoint_ids)
    if foreign:
        raise ValueError(f"{p.name}: {foreign} record(s) belong to an endpoint the read was not for")
    return records


def _identity_ok(doc: Mapping[str, Any], name: str) -> bool:
    """False for a read stored under an account-identity mismatch [AD82] ("identity_ok": false); True
    for a normal read, which has no such key (or true). Any other value is refused, because a read
    whose standing is unclear must neither count nor vanish silently."""
    if IDENTITY_OK_KEY not in doc:
        return True
    value = doc[IDENTITY_OK_KEY]
    if not isinstance(value, bool):
        raise ValueError(f"{name}: {IDENTITY_OK_KEY} must be true or false")
    return value


def _response(doc: Mapping[str, Any], name: str) -> tuple[Mapping[str, Any], str]:
    """The parsed response and the form it was stored in; checks the private form's hash."""
    response = doc.get("response")
    if isinstance(response, str):
        digest = _text(doc.get("sha256"))
        if digest is None:
            raise ValueError(f"{name}: a response stored as text needs its sha256")
        if hashlib.sha256(response.encode("utf-8")).hexdigest() != digest.lower():
            raise ValueError(f"{name}: the stored response does not match its sha256")
        parsed, form = json.loads(response, parse_constant=_refuse_constant), PRIVATE_FORM
    elif isinstance(response, Mapping):
        parsed, form = response, PUBLIC_FORM
    else:
        raise ValueError(f"{name}: the response is neither text nor an object")
    if not isinstance(parsed, Mapping) or not isinstance(parsed.get("records"), list):
        raise ValueError(f"{name}: the response has no records list")
    return parsed, form


def _bucket_span(query: Any) -> float | None:
    """Bucket length from the stored query, used only if a record lacks endTime. Unknown when
    the query does not say: RunPod's default bucket is a day, not an hour."""
    size = _text(query.get("bucketSize")) if isinstance(query, Mapping) else None
    return _BUCKET_SPANS.get(size.lower()) if size else None


def _bill_record(
    rec: Any, endpoint_ids: list[str], span: float | None, *,
    read_wall: float | None, source: str, run_id: str | None, form: str,
) -> BillRecord:
    if not isinstance(rec, Mapping):
        raise ValueError(f"{source}: a bill record is not an object")
    endpoint_id = _text(rec.get("serverlessId")) or (endpoint_ids[0] if len(endpoint_ids) == 1 else None)
    if endpoint_id is None:
        raise ValueError(f"{source}: a bill record names no endpoint")
    start = _parse_time(rec.get("startTime"), source)
    if rec.get("endTime") is not None:
        end = _parse_time(rec.get("endTime"), source)
    elif span is not None:
        end = start + span
    else:
        raise ValueError(f"{source}: a bill record has no endTime and the bucket size is unknown")
    if end <= start:
        raise ValueError(f"{source}: a bill record ends before it starts")
    return BillRecord(
        endpoint_id=endpoint_id,
        start=start,
        end=end,
        gpu_usd=_amount(rec, "gpuAmount", source),
        disk_usd=_amount(rec, "diskAmount", source),
        total_usd=_amount(rec, "totalAmount", source),
        cpu_usd=_amount(rec, "cpuAmount", source),
        read_wall=read_wall,
        source=source,
        run_id=run_id,
        form=form,
        fee_usd=_amount(rec, "feeAmount", source),
    )


def _amount(rec: Mapping[str, Any], key: str, source: str) -> float:
    """A USD amount; an absent amount counts as 0."""
    value = rec.get(key)
    if value is None:
        return 0.0
    out = _num(value)
    if out is None:
        raise ValueError(f"{source}: {key} is not a number")
    return out


def _parse_time(value: Any, source: str) -> float:
    """RFC 3339 to epoch seconds with clock.parse_utc_iso. A time without an offset is taken as
    UTC, the grid RunPod's buckets sit on (parse_utc_iso alone would read it as local time)."""
    text = _text(value)
    if text is None:
        raise ValueError(f"{source}: a bill record has no startTime or endTime")
    if text[-1] in "Zz":
        text = text[:-1] + "+00:00"
    try:
        if _dt.datetime.fromisoformat(text).tzinfo is None:
            text += "+00:00"
        return parse_utc_iso(text)
    except ValueError as err:
        raise ValueError(f"{source}: unreadable time {value!r}") from err


def _amounts(record: BillRecord) -> tuple[float, float, float, float, float]:
    return record.gpu_usd, record.disk_usd, record.cpu_usd, record.fee_usd, record.total_usd


def latest_bills(records: Iterable[BillRecord]) -> list[BillRecord]:
    """Keep the latest read of each (endpoint, start, end), counting reads and flagging revisions."""
    groups: dict[tuple[str, float, float], list[BillRecord]] = defaultdict(list)
    for record in records:
        groups[(record.endpoint_id, record.start, record.end)].append(record)
    out = []
    for group in groups.values():
        group.sort(key=lambda r: (r.read_wall is not None, r.read_wall or 0.0))
        revised = len({_amounts(r) for r in group}) > 1 or any(r.revised for r in group)
        out.append(replace(group[-1], reads=sum(r.reads for r in group), revised=revised))
    return sorted(out, key=_bill_order)


# --------------------------------------------------------------------------- buckets


@dataclass(frozen=True)
class Assignment:
    """The part of one session that falls in one bucket, in proportion to wall time."""

    session_id: str
    endpoint_id: str | None
    bucket_start: float
    bucket_end: float
    share: float
    seconds: float | None
    usd: float | None


def assign_to_buckets(session_costs: Iterable[SessionCost], buckets: Iterable[Any] | None = None) -> list[Assignment]:
    """Split each session's billed seconds and USD across buckets in proportion to wall time.

    The session's span is SessionCost.interval: billed start to last job end plus idle (and
    plus its drain extension). `buckets` holds BillRecords, dicts or objects with start and end
    (an endpoint_id, when present, restricts the bucket to that endpoint's sessions) or plain
    (start, end) pairs; pass each bucket once. None uses the UTC hour grid, on which RunPod's
    hour buckets sit. A part of a session that no bucket covers is not assigned, so its shares
    sum to < 1.
    """
    edges = None if buckets is None else _edges(buckets)
    out: list[Assignment] = []
    for sc in session_costs:
        span = sc.interval
        if span is None:
            continue
        if edges is None:
            mine = [(h, h + HOUR_S) for h in _hours(*span)]
        else:
            mine = sorted(edges.get(None, set()) | edges.get(sc.endpoint_id, set()))
        for start, end in mine:
            share = _share(span, start, end)
            if share > 0:
                out.append(Assignment(sc.session_id, sc.endpoint_id, start, end, share,
                                      _times(sc.billed_s, share), _times(sc.usd, share)))
    return out


def _edges(buckets: Iterable[Any]) -> dict[str | None, set[tuple[float, float]]]:
    out: dict[str | None, set[tuple[float, float]]] = defaultdict(set)
    for bucket in buckets:
        if isinstance(bucket, (tuple, list)) and len(bucket) == 2:
            endpoint_id, start, end = None, _num(bucket[0]), _num(bucket[1])
        else:
            endpoint_id = _field(bucket, "endpoint_id")
            start, end = _num(_field(bucket, "start")), _num(_field(bucket, "end"))
        if start is None or end is None or end <= start:
            raise ValueError("a bucket needs numeric start < end")
        out[endpoint_id].add((start, end))
    return out


def _share(span: tuple[float, float], start: float, end: float) -> float:
    t0, t1 = span
    if t1 <= t0:
        return 1.0 if start <= t0 < end else 0.0
    overlap = min(t1, end) - max(t0, start)
    return overlap / (t1 - t0) if overlap > 0 else 0.0


def _times(value: float | None, share: float) -> float | None:
    return None if value is None else value * share


def _hours(t0: float, t1: float) -> list[float]:
    """Start of every UTC hour that the span [t0, t1] overlaps (at least the hour holding t0)."""
    hour = math.floor(t0 / HOUR_S) * HOUR_S
    hours = [hour]
    while hour + HOUR_S < t1:
        hour += HOUR_S
        hours.append(hour)
    return hours


@dataclass(frozen=True)
class _Group:
    endpoint_id: str
    bucket_starts: tuple[float, ...]
    session_ids: tuple[str, ...]
    billed_usd: float


def _bucket_table(
    costs: Sequence[SessionCost], bills: Sequence[BillRecord]
) -> dict[str, dict[float, BillRecord | None]]:
    """Per endpoint with sessions: hour start -> bill record, or None for an hour a session
    touched that the bill omits (RunPod omits hours without spend, so it billed 0 there)."""
    table: dict[str, dict[float, BillRecord | None]] = defaultdict(dict)
    endpoints = {sc.endpoint_id for sc in costs if sc.endpoint_id is not None}
    for record in bills:
        if record.endpoint_id not in endpoints:
            continue
        hour = _check_hour_bucket(record)
        if hour in table[record.endpoint_id]:
            raise ValueError("two bill records for one hour of an endpoint: dedupe with latest_bills")
        table[record.endpoint_id][hour] = record
    for sc in costs:
        if sc.endpoint_id is not None and sc.interval is not None:
            for hour in _hours(*sc.interval):
                table[sc.endpoint_id].setdefault(hour, None)
    return table


def _check_hour_bucket(record: BillRecord) -> float:
    """The UTC hour a record covers, snapped to the grid the synthesized hours use."""
    offset = record.start % HOUR_S
    if abs(record.end - record.start - HOUR_S) > 1e-6 or min(offset, HOUR_S - offset) > 1e-6:
        raise ValueError("reconciliation needs hour buckets aligned to UTC hours (bucketSize=hour)")
    return round(record.start / HOUR_S) * HOUR_S


def _groups(costs: Sequence[SessionCost], bills: Sequence[BillRecord], slack_s: float,
            order: _Order | None = None) -> list[_Group]:
    """Bucket groups of each endpoint (see the module docstring), in ENDPOINT_ORDER by each group's
    first bucket hour [AD95]. Without an order, the costs' own (no run_meta) is used."""
    table = _bucket_table(costs, bills)
    order = _endpoint_order(costs) if order is None else order
    out: list[_Group] = []
    for endpoint_id in table:
        buckets = table[endpoint_id]
        members = [sc for sc in costs if sc.endpoint_id == endpoint_id and sc.interval is not None]
        for starts, session_ids in _components(buckets, members, slack_s):
            billed = math.fsum(buckets[b].gpu_usd for b in starts if buckets[b] is not None)
            out.append(_Group(endpoint_id, starts, session_ids, billed))
    return sorted(out, key=lambda g: order.bucket(g.endpoint_id, g.bucket_starts[0] if g.bucket_starts else None))


def _components(
    buckets: Mapping[float, Any], members: Sequence[SessionCost], slack_s: float
) -> list[tuple[tuple[float, ...], tuple[str, ...]]]:
    """Connected components of the session-bucket links, by union-find: (bucket starts, session ids)."""
    parent: dict[tuple[str, Any], tuple[str, Any]] = {("b", b): ("b", b) for b in buckets}

    def find(node: tuple[str, Any]) -> tuple[str, Any]:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for sc in members:
        node = ("s", sc.session_id)
        parent[node] = node
        for start in buckets:
            if _linked(sc.interval, start, slack_s):
                parent[find(node)] = find(("b", start))
    components: dict[tuple[str, Any], list[tuple[str, Any]]] = defaultdict(list)
    for node in parent:
        components[find(node)].append(node)
    result = []
    for nodes in components.values():
        starts = tuple(sorted(n[1] for n in nodes if n[0] == "b"))
        session_ids = tuple(sorted(n[1] for n in nodes if n[0] == "s"))
        result.append((starts, session_ids))
    return sorted(result, key=lambda c: (c[0][0] if c[0] else math.inf, c[1]))


def _linked(span: tuple[float, float], start: float, slack_s: float) -> bool:
    """A session links to the bucket holding its billed start and to every bucket that its
    span, widened by the clock slack before and the attribution slack after, overlaps."""
    t0, t1 = span
    if start <= t0 < start + HOUR_S:
        return True
    return start < t1 + slack_s and start + HOUR_S > t0 - constants.CLOCK_SLACK_S


# --------------------------------------------------------------------------- fit of c


@dataclass(frozen=True)
class CFit:
    """NNLS estimate of the start constants of definition (b).

    rows is the number of bucket groups used; a constant is identified only if some row
    holds a session of its kind (otherwise it stays 0). rss_s2 is in squared seconds.
    crash_groups and unpriced_groups count the bucket groups of the fitted endpoints left out
    because they hold a crash restart, or a session the model cannot price (v0.4); a group
    holding both counts as a crash group.
    """

    c: StartConstants
    rows: int
    identified_new_process: bool
    identified_resumed: bool
    rss_s2: float
    note: str | None = None
    crash_groups: int = 0
    unpriced_groups: int = 0


@dataclass(frozen=True)
class _Row:
    """One bucket group as a row of the fit: rate-weighted session counts per start kind
    (new_process, resumed), the seconds the constants must explain, and the plain session
    counts per kind (for the fold minimum, PROTOCOL 3.7)."""

    endpoint_id: str
    columns: tuple[float, float]
    target: float
    n_sessions: tuple[int, int] = (0, 0)


def fit_c(
    session_costs: Iterable[SessionCost],
    bills: Iterable[BillRecord],
    *,
    exclude: Collection[str] = (),
    attribution_slack_s: float = constants.BILLING_ATTRIBUTION_SLACK_S,
) -> CFit:
    """Fit c_new and c_resumed >= 0 of start definition (b) by NNLS (stats.nnls).

    One row per bucket group whose sessions are all usable. In seconds at the group's mean
    rate r: target = billed GPU USD / r - known seconds, and the two columns count the group's
    new-process and RESUMED sessions (rate-weighted, so mixed GPU types stay exact in USD).
    Each session's rate is its own SessionCost.rate_usd_s, from its run's run_start.rates.
    Known seconds are each session's billed_s_raw without its constant, plus the expected
    round-up of 0.5 s: billed time is ceil(raw + c), whose mean is raw + c + 0.5 when the
    fractional parts are spread, so c is not biased and predicting with ceil does not count
    the round-up twice. session_costs must be priced with definition (b); the constant they
    were priced with is taken out. `exclude` names sessions whose groups are skipped (for
    example because their bills have not settled). Groups holding a crash restart or a session
    the model cannot price are always left out (PROTOCOL 3.7) and counted in crash_groups and
    unpriced_groups. This is the pooled fit over every endpoint given; cross_fit adds the
    leave-one-endpoint-out folds that C1 (b) scores with.
    """
    costs = _b_costs(session_costs)
    rows, left_out = _fit_rows(costs, bills, exclude, attribution_slack_s)
    return _fit(rows, left_out)


def _b_costs(session_costs: Iterable[SessionCost]) -> list[SessionCost]:
    costs = list(session_costs)
    if any(sc.start_def != "b" for sc in costs):
        raise ValueError("fitting c needs session costs priced with start definition (b)")
    return costs


def _left_out_kind(members: Sequence[SessionCost], bucket_starts: Sequence[float] = ()) -> str | None:
    """Why a bucket group is left out of C1 and of the fit (PROTOCOL 3.7), or None to keep it:
    'crash' when it shows a crash restart (_crash_ids), else 'unpriced' when one of its sessions
    has a timeline but no price. Crash restarts take precedence, so each group is counted once."""
    if _crash_ids(members, bucket_starts):
        return _CRASH
    if any(m.unpriced for m in members):
        return _UNPRICED
    return None


def _crash_ids(members: Sequence[SessionCost], bucket_starts: Sequence[float]) -> set[str]:
    """The sessions that make a bucket group a crash group (PROTOCOL 3.7): those whose labels show a
    crash restart (SessionCost.crash_restart), and [AD142] those with an UNHEALTHY poll of their
    serving worker (SessionCost.unhealthy_walls, drain polls included) inside one of the group's
    hour buckets, or between the group's first submit (else its earliest billed start) and its
    latest tail end. The crash's own run is billed apart, wherever the labels' windows end."""
    hours = [(b, b + HOUR_S) for b in bucket_starts]
    spans = [m.interval for m in members if m.interval is not None]
    starts = [m.first_submit_wall for m in members if m.first_submit_wall is not None] + [a for a, _ in spans]
    window = (min(starts), max(b for _, b in spans)) if spans else None

    def inside(t: float) -> bool:
        return any(a <= t < b for a, b in hours) or (window is not None and window[0] <= t <= window[1])

    return {m.session_id for m in members if m.crash_restart or any(inside(t) for t in m.unhealthy_walls)}


def _fit_rows(costs: Sequence[SessionCost], bills: Iterable[BillRecord], exclude: Collection[str],
              slack_s: float, order: _Order | None = None) -> tuple[list[_Row], list[tuple[str, str]]]:
    """(rows, left-out groups). One row per bucket group whose sessions are all usable and not
    excluded; a group holding a crash restart or an unpriced session is left out and listed as
    (endpoint_id, why), so that each fit counts the left-out groups of its own endpoints. The rows
    follow the groups' ENDPOINT_ORDER [AD95], the same with pseudonymised ids."""
    skip = set(exclude) | {sc.session_id for sc in costs if not _fit_usable(sc)}
    by_id = {sc.session_id: sc for sc in costs}
    rows: list[_Row] = []
    left_out: list[tuple[str, str]] = []
    for group in _groups(costs, latest_bills(bills), slack_s, order):
        if not group.session_ids:
            continue
        why = _left_out_kind([by_id[s] for s in group.session_ids], group.bucket_starts)
        if why is not None:
            left_out.append((group.endpoint_id, why))
        elif not any(s in skip for s in group.session_ids):
            rows.append(_fit_row(group, by_id))
    return rows, left_out


def _fit(rows: Sequence[_Row], left_out: Sequence[tuple[str, str]] = (),
         empty_note: str = "no bucket group without excluded sessions") -> CFit:
    """NNLS over the given rows; with no rows both constants stay 0 and unidentified."""
    crash = sum(1 for _, why in left_out if why == _CRASH)
    unpriced = sum(1 for _, why in left_out if why == _UNPRICED)
    if not rows:
        return CFit(StartConstants(), 0, False, False, 0.0, empty_note, crash, unpriced)
    matrix = [list(r.columns) for r in rows]
    target = [r.target for r in rows]
    consts, note = _nnls_or_pooled(matrix, target)
    rss = math.fsum((t - r[0] * consts.new_process - r[1] * consts.resumed) ** 2 for r, t in zip(matrix, target))
    return CFit(consts, len(rows), any(r[0] > 0 for r in matrix), any(r[1] > 0 for r in matrix), rss, note,
                crash, unpriced)


@dataclass(frozen=True)
class Fold:
    """The constants that predict one endpoint in C1 (b): fitted on every other endpoint.

    fit is the fold's own NNLS fit on the other endpoints' bucket groups (in the within-GPU
    check, only those of endpoints on the same GPU type). n_sessions counts the sessions of each
    start kind in the groups that fit used ({new_process: n, resumed: n}) and n_endpoints the
    other endpoints those sessions came from. c holds the constants used. A kind's constant is
    the fold's own when it rests on at least constants.FOLD_MIN_SESSIONS sessions of that kind
    from at least constants.FOLD_MIN_ENDPOINTS other endpoints (PROTOCOL 3.7) [M6]. Otherwise,
    when a pooled fit identifies the kind, the fold takes that pooled constant and is marked:
    fallback names the kind and fallback_from names the pooled fit ('pooled', over every
    endpoint, or 'pooled:<GPU type>' in the within-GPU check). A kind that no endpoint has a
    usable session of is no fallback: no fit identifies it, and its constant stays 0. fallback
    is for the constants only [AD143]: an endpoint with a session of a kind whose n_sessions or
    n_endpoints is below the minimum is scored in-sample and not judged for (b) [M6], whether or
    not a fallback exists (a pooled fit includes the endpoint's own bucket groups, and a kind with
    no fallback rests on no session at all); such a kind the endpoint has no session of changes
    nothing. gpu_types are the GPU types of the endpoint's sessions.
    """

    endpoint_id: str
    arm: str | None
    c: StartConstants
    fit: CFit
    fallback: tuple[str, ...] = ()
    n_sessions: dict[str, int] = field(default_factory=dict)
    fallback_from: dict[str, str] = field(default_factory=dict)
    gpu_types: tuple[str, ...] = ()
    n_endpoints: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CrossFit:
    """The pooled fit over every endpoint (descriptive, and the fallback) and one Fold per endpoint.

    within_gpu says the folds were fitted only on endpoints of the same GPU type, with that
    type's pooled fit (pooled_by_gpu, keyed by the GPU type) as the first fallback.
    """

    pooled: CFit
    folds: tuple[Fold, ...]
    within_gpu: bool = False
    pooled_by_gpu: dict[str, CFit] = field(default_factory=dict)

    def constants_for(self, endpoint_id: str | None) -> StartConstants:
        """The constants that predict an endpoint; the pooled ones for an endpoint without a fold."""
        return next((f.c for f in self.folds if f.endpoint_id == endpoint_id), self.pooled.c)


def cross_fit(
    session_costs: Iterable[SessionCost],
    bills: Iterable[BillRecord],
    *,
    exclude: Collection[str] = (),
    attribution_slack_s: float = constants.BILLING_ATTRIBUTION_SLACK_S,
    min_sessions: int = constants.FOLD_MIN_SESSIONS,
    min_endpoints: int = constants.FOLD_MIN_ENDPOINTS,
    within_gpu: bool = False,
    run_meta: Mapping[str, Any] | None = None,
) -> CrossFit:
    """Leave-one-endpoint-out fits of c for C1 (b) (PROTOCOL 3.7), plus the pooled fit.

    Rows are built as in fit_c (groups with a crash restart, an unpriced session, or excluded
    or unusable sessions left out). For each endpoint with sessions, c is fitted by NNLS on the
    rows of every other endpoint, so no endpoint is scored with a constant fitted to its own
    bills. A constant that rests on fewer than min_sessions sessions of its start kind in those
    rows, or on sessions from fewer than min_endpoints other endpoints [M6], takes the pooled
    fit's value when that fit identifies the kind, and the fold is marked (Fold.fallback). With
    within_gpu, each fold uses only endpoints on the same GPU type, and the fallback is that
    type's pooled fit, else the pooled fit over every endpoint (PROTOCOL 7's descriptive check
    of the shared constant). The folds, and the rows of every fit, follow ENDPOINT_ORDER [AD95],
    with run_meta (run id -> {arm, model, start_wall}) as reconcile takes it.
    """
    costs = _b_costs(session_costs)
    order = _endpoint_order(costs, _check_run_meta(run_meta))
    rows, left_out = _fit_rows(costs, bills, exclude, attribution_slack_s, order)
    return _cross_fit(costs, rows, left_out, min_sessions, min_endpoints, within_gpu, order)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _cross_fit(costs: Sequence[SessionCost], rows: Sequence[_Row], left_out: Sequence[tuple[str, str]],
               min_sessions: int, min_endpoints: int, within_gpu: bool, order: _Order | None = None) -> CrossFit:
    minimum = (_positive_int(min_sessions, "min_sessions"), _positive_int(min_endpoints, "min_endpoints"))
    pooled = _fit(rows, left_out)
    arms = {sc.endpoint_id: sc.arm for sc in costs if sc.endpoint_id is not None and sc.arm}
    gpus = _endpoint_gpus(costs)
    order = _endpoint_order(costs) if order is None else order
    endpoints = sorted(gpus, key=order.endpoint)  # [AD95] the folds in ENDPOINT_ORDER
    if not within_gpu:
        folds = tuple(_fold(e, arms.get(e), gpus[e], rows, left_out, [(POOLED, pooled)], minimum)
                      for e in endpoints)
        return CrossFit(pooled, folds)
    by_gpu: dict[tuple[str, ...], CFit] = {}
    for key in sorted(set(gpus.values())):
        same = {e for e in endpoints if gpus[e] == key}
        by_gpu[key] = _fit([r for r in rows if r.endpoint_id in same], [x for x in left_out if x[0] in same],
                           empty_note=f"no usable bucket group on {_gpu_label(key)}")
    folds = []
    for e in endpoints:
        same = {o for o in endpoints if gpus[o] == gpus[e]}
        fallbacks = [(f"{POOLED}:{_gpu_label(gpus[e])}", by_gpu[gpus[e]]), (POOLED, pooled)]
        folds.append(_fold(e, arms.get(e), gpus[e], [r for r in rows if r.endpoint_id in same],
                           [x for x in left_out if x[0] in same], fallbacks, minimum))
    return CrossFit(pooled, tuple(folds), True, {_gpu_label(k): fit for k, fit in by_gpu.items()})


def _endpoint_gpus(costs: Sequence[SessionCost]) -> dict[str, tuple[str, ...]]:
    """Endpoint -> the sorted GPU types of its sessions (one, normally; none when unreported)."""
    out: dict[str, set[str]] = defaultdict(set)
    for sc in costs:
        if sc.endpoint_id is not None:
            out[sc.endpoint_id].update([sc.gpu_type] if sc.gpu_type else [])
    return {e: tuple(sorted(types)) for e, types in out.items()}


def _gpu_label(key: tuple[str, ...]) -> str:
    return "+".join(key) if key else "unknown GPU type"


def _fold(endpoint_id: str, arm: str | None, gpu_types: tuple[str, ...], rows: Sequence[_Row],
          left_out: Sequence[tuple[str, str]], fallbacks: Sequence[tuple[str, CFit]],
          minimum: tuple[int, int]) -> Fold:
    """One endpoint's fold: NNLS on the other endpoints' rows, then per start kind the fold's own
    constant when it rests on at least minimum[0] sessions of that kind from at least minimum[1]
    other endpoints, else the first fallback fit that identifies the kind (the mark)."""
    others = [r for r in rows if r.endpoint_id != endpoint_id]
    fit = _fit(others, [x for x in left_out if x[0] != endpoint_id],
               empty_note="no usable bucket group on the other endpoints")
    counts = {NEW_PROCESS: sum(r.n_sessions[0] for r in others), RESUMED: sum(r.n_sessions[1] for r in others)}
    spread = {NEW_PROCESS: len({r.endpoint_id for r in others if r.n_sessions[0]}),
              RESUMED: len({r.endpoint_id for r in others if r.n_sessions[1]})}
    values = {kind: fit.c.for_kind(kind) for kind in (NEW_PROCESS, RESUMED)}
    sources: dict[str, str] = {}
    for kind in (NEW_PROCESS, RESUMED):
        if counts[kind] >= minimum[0] and spread[kind] >= minimum[1]:
            continue
        source = next(((name, f) for name, f in fallbacks if _identified(f, kind)), None)
        if source is not None:
            values[kind] = source[1].c.for_kind(kind)
            sources[kind] = source[0]
    return Fold(endpoint_id, arm, StartConstants(values[NEW_PROCESS], values[RESUMED]), fit, tuple(sources),
                counts, sources, gpu_types, spread)


def _identified(fit: CFit, kind: str) -> bool:
    return fit.identified_resumed if kind == RESUMED else fit.identified_new_process


def _fit_usable(sc: SessionCost) -> bool:
    rate = sc.rate_usd_s
    return (sc.billed_s_raw is not None and sc.endpoint_id is not None and sc.interval is not None
            and rate is not None and rate > 0)


def _fit_row(group: _Group, by_id: Mapping[str, SessionCost]) -> _Row:
    members = [by_id[s] for s in group.session_ids]
    rates = [m.rate_usd_s for m in members]
    ref = math.fsum(rates) / len(rates)
    known_usd = math.fsum(r * (m.billed_s_raw - m.c_s + EXPECTED_ROUND_UP_S) for r, m in zip(rates, members))
    new = math.fsum(r for r, m in zip(rates, members) if m.start_kind != RESUMED) / ref
    resumed = math.fsum(r for r, m in zip(rates, members) if m.start_kind == RESUMED) / ref
    n_resumed = sum(1 for m in members if m.start_kind == RESUMED)
    return _Row(group.endpoint_id, (new, resumed), (group.billed_usd - known_usd) / ref,
                (len(members) - n_resumed, n_resumed))


def _nnls_or_pooled(matrix: list[list[float]], target: list[float]) -> tuple[StartConstants, str | None]:
    """Two constants by NNLS; one pooled constant when the columns cannot be told apart.

    If every group mixes the two start kinds in the same proportion, the columns are
    collinear and NNLS would hand the whole effect to one constant arbitrarily.
    """
    aa = math.fsum(r[0] * r[0] for r in matrix)
    bb = math.fsum(r[1] * r[1] for r in matrix)
    ab = math.fsum(r[0] * r[1] for r in matrix)
    collinear = aa > 0 and bb > 0 and aa * bb - ab * ab <= 1e-9 * aa * bb
    if not collinear:
        try:
            x = stats.nnls(matrix, target)
            return StartConstants(x[0], x[1]), None
        except ZeroDivisionError:  # numerically singular after all
            pass
    pooled = stats.nnls([[r[0] + r[1]] for r in matrix], target)[0]
    return StartConstants(pooled, pooled), "the two constants cannot be told apart here: one pooled constant was fitted"


# --------------------------------------------------------------------------- report rows


@dataclass(frozen=True)
class Exclusion:
    """A session left out of the verdicts, and why: its prediction or its bill is incomplete,
    or its bucket group holds a crash restart or a session the model cannot price
    (PROTOCOL 3.7)."""

    start_def: str
    session_id: str
    endpoint_id: str | None
    reason: str


@dataclass(frozen=True)
class BucketResidual:
    """One hour bucket: billed against the time-proportional share of the predictions.

    in_bill is False for an hour a session touched that the bill omitted (billed 0).
    Residuals are billed - predicted and are None when an excluded or unpriced session touches
    the bucket. crash_restart marks a bucket touched by a session with a crash restart: its
    residual keeps the unpredicted crash charge, for the reader to see. unpriced marks a bucket
    touched by a session the model cannot price.
    """

    start_def: str
    endpoint_id: str
    arm: str | None
    start: float
    end: float
    start_iso: str
    in_bill: bool
    billed_gpu_usd: float
    billed_disk_usd: float
    sessions: int
    predicted_usd: float
    predicted_s: float
    billed_s: float | None
    residual_usd: float | None
    residual_s: float | None
    complete: bool
    crash_restart: bool = False
    unpriced: bool = False


@dataclass(frozen=True)
class GroupResidual:
    """One bucket group: the summed bill of its buckets against its sessions' predictions.

    evaluable: its sessions and bill are complete and it is judged. A group left out of both
    halves of C1 and of the fit is marked with its reason: crash_restart when it holds a crash
    restart, else unpriced when it holds a session the model cannot price (the two never both
    hold, so each left-out group is counted once). A crash group's predicted and residual
    values are still given when complete, as a description. billed_s converts the group's
    gpuAmount at its sessions' catalog rate [AD21]. run_id is the run of its endpoint, which
    orders the OLS points.
    """

    start_def: str
    endpoint_id: str
    arm: str | None
    bucket_starts: tuple[float, ...]
    session_ids: tuple[str, ...]
    billed_usd: float
    predicted_usd: float | None
    billed_s: float | None
    predicted_s: float | None
    residual_s: float | None
    evaluable: bool
    note: str | None = None
    crash_restart: bool = False
    unpriced: bool = False
    run_id: str | None = None

    @property
    def judged(self) -> bool:
        """A group with sessions that is not left out of C1 (PROTOCOL 3.7)."""
        return bool(self.session_ids) and not self.crash_restart and not self.unpriced


@dataclass(frozen=True)
class RunResidual:
    """One worker run recovered from bucket sums: its group holds no other session."""

    start_def: str
    session_id: str
    endpoint_id: str | None
    arm: str | None
    start_kind: str
    start_label: str | None
    billed_s: float
    predicted_s: float
    residual_s: float
    within: bool


@dataclass(frozen=True)
class EndpointTotal:
    """Billed against predicted for one endpoint (one arm and model), in USD and seconds.

    The comparison covers the endpoint's judged bucket groups. It leaves out crash_groups
    groups with a crash restart (crash_sessions sessions, crash_billed_usd of the billed GPU
    amount) and unpriced_groups groups holding a session the model cannot price
    (unpriced_sessions sessions, unpriced_billed_usd billed); judged_groups groups with
    sessions remain, holding runs_judged worker runs (sessions). billed_gpu_usd is everything
    RunPod billed; predicted_usd covers the sessions outside left-out groups; error_usd =
    (billed_gpu_usd - crash_billed_usd - unpriced_billed_usd) - predicted_usd. Seconds convert
    USD at the catalog rate of its sessions' GPU type (run_start.rates) [AD21]: billed_s =
    gpuAmount / that rate. Disk and CPU are billed separately and reported, never modelled.

    The test [M6]: within when |error_s| <= tolerance_s = max(aggregate_tol x billed_s,
    constants.C1_RUN_FLOOR_S x runs_judged). within, error_s and tolerance_s are None when the
    endpoint cannot be scored: excluded_sessions counts the sessions outside left-out groups
    whose prediction or bill is incomplete, and an endpoint needs a judged group and a price.
    error_frac = error_usd / billed (descriptive), None also without a bill.

    For (b) cross-fitted, in_sample says the endpoint's fold is marked for a start kind among
    its sessions (in_sample_kinds) [M6]: its score is kept but it is not judged. judged is
    True for a scored endpoint that is not in-sample: the endpoints C1 decides on. run_ids are
    the runs of its sessions; settled_read is True only when each is in reconcile's settled_runs
    [AD20]: C1 is not evaluable while it is False.
    """

    start_def: str
    endpoint_id: str
    arm: str | None
    gpu_types: tuple[str, ...]
    sessions: int
    excluded_sessions: int
    billed_gpu_usd: float
    billed_disk_usd: float
    billed_cpu_usd: float
    billed_total_usd: float
    predicted_usd: float | None
    billed_s: float | None
    predicted_s: float | None
    error_usd: float | None
    error_s: float | None
    error_frac: float | None
    within: bool | None
    crash_groups: int = 0
    crash_sessions: int = 0
    crash_billed_usd: float = 0.0
    unpriced_groups: int = 0
    unpriced_sessions: int = 0
    unpriced_billed_usd: float = 0.0
    judged_groups: int = 0
    in_sample: bool = False
    in_sample_kinds: tuple[str, ...] = ()
    judged: bool = False
    tolerance_s: float | None = None
    runs_judged: int = 0
    settled_read: bool = False
    run_ids: tuple[str, ...] = ()

    @property
    def scored(self) -> bool:
        """The endpoint could be scored: within is decided."""
        return self.within is not None


@dataclass(frozen=True)
class CrashScore:
    """A crash-restart bucket group scored descriptively (PROTOCOL 7): its billed GPU USD
    against its sessions' predictions, with the definition's constants ((b): the fold
    constants). The crash restart's own short runs are billed but never predicted, so the
    error shows their size. predicted_usd covers only the sessions that could be priced, and
    note says when it is partial (None when it covers every session). error_frac = (billed -
    predicted) / billed; None without a prediction or a bill."""

    endpoint_id: str
    arm: str | None
    bucket_starts: tuple[float, ...]
    predicted_usd: float | None
    billed_usd: float
    error_frac: float | None
    note: str | None = None


@dataclass(frozen=True)
class OlsFit:
    """OLS of billed on predicted seconds over evaluable bucket groups, with bootstrap 95% CIs.
    The points are ordered by ordered_by (arm, model, run start time, bucket hour) before the
    bootstrap resamples them, so a copy whose ids are pseudonyms reproduces the CIs [M6]."""

    start_def: str
    unit: str
    n: int
    slope: float
    intercept: float
    r_squared: float
    slope_ci: tuple[float, float] | None
    intercept_ci: tuple[float, float] | None
    ordered_by: tuple[str, ...] = OLS_POINT_ORDER


@dataclass(frozen=True)
class C1Verdict:
    """C1 for one start definition (PROTOCOL 7, v0.5), with what C1 reports.

    The aggregate test decides C1. endpoints_total endpoints have sessions; endpoints_evaluated
    of them could be scored (endpoints_not_evaluable could not), endpoints_within of the scored
    are within their tolerance (EndpointTotal.tolerance_s), max_abs_error_frac is the largest
    scored relative error, and aggregate_pass says whether every scored endpoint is within.
    Those four are descriptive and include in-sample scores. The verdict uses the judged
    endpoints: a scored endpoint that, for (b), is not scored in-sample. judged_endpoints of
    them, judged_within within; in_sample_endpoints lists the scored endpoints left unjudged
    because their fold took a pooled constant for a start kind among their sessions.

    evaluable [M6, AD20]: at least one confirmatory arm ran in scope (arms_ran, the confirmatory
    arms used by this rule), each of them has at least MIN_JUDGED_PER_ARM judged endpoints, and
    every endpoint's run is settled (EndpointTotal.settled_read). not_evaluable_reasons names
    each failure (an unsettled endpoint by its id); not_evaluable_reason joins them. passes is
    None when not evaluable, otherwise whether every judged endpoint is within. The per-run half
    never changes it.

    The per-run half is secondary and descriptive. It uses only bucket groups holding exactly
    one session: groups_total counts the groups holding any session, groups_single_session
    those holding exactly one, and groups_evaluable those of them whose session and bill are
    complete and that are judged (each is one evaluated run, so it equals runs_evaluated).
    runs_pass: every evaluated run within run_tol_s.

    Groups not judged: crash_groups bucket groups holding crash_sessions sessions and
    crash_billed_usd of billed GPU USD were left out of both halves (and of the fit) for a crash
    restart, and unpriced_groups groups (unpriced_sessions sessions, unpriced_billed_usd) for a
    session the model cannot price. crash_scores scores each crash group descriptively. by_arm
    holds the counts per arm, 'judged' among them. ols is the fit of billed on predicted that
    C1 reports.

    Definition (b): cross_fitted says each endpoint was predicted with constants fitted on the
    other endpoints; folds lists those per-endpoint constants, and folds_with_fallback counts
    the marked folds, which took a constant from a pooled fit. c is the pooled in-sample pair
    (descriptive) or the pair given to reconcile. basis says how the predictions were made.
    selected says whether E5's fit comparison chose this definition (descriptive: (b) stays the
    confirmatory definition).
    """

    start_def: str
    run_tol_s: float
    aggregate_tol: float
    runs_evaluated: int
    runs_within: int
    median_residual_s: float | None
    median_abs_residual_s: float | None
    max_abs_residual_s: float | None
    runs_pass: bool | None
    endpoints_evaluated: int
    endpoints_within: int
    endpoints_not_evaluable: int
    max_abs_error_frac: float | None
    aggregate_pass: bool | None
    passes: bool | None
    ols: OlsFit | None = None
    c: StartConstants | None = None
    selected: bool | None = None
    groups_total: int = 0
    groups_single_session: int = 0
    groups_evaluable: int = 0
    endpoints_total: int = 0
    by_arm: dict[str, dict[str, float]] = field(default_factory=dict)
    crash_groups: int = 0
    crash_sessions: int = 0
    crash_billed_usd: float = 0.0
    cross_fitted: bool = False
    folds: tuple[Fold, ...] = ()
    folds_with_fallback: int = 0
    judged_endpoints: int = 0
    judged_within: int = 0
    in_sample_endpoints: tuple[str, ...] = ()
    evaluable: bool = False
    not_evaluable_reason: str | None = None
    unpriced_groups: int = 0
    unpriced_sessions: int = 0
    unpriced_billed_usd: float = 0.0
    crash_scores: tuple[CrashScore, ...] = ()
    basis: str | None = None
    not_evaluable_reasons: list[str] = field(default_factory=list)
    arms_ran: tuple[str, ...] = ()


@dataclass(frozen=True)
class Influence:
    """One endpoint's leave-one-endpoint-out influence on every C1 verdict (PROTOCOL 7,
    descriptive) [AD94].

    endpoint is the endpoint id as reconcile knows it (a pseudonym in the public export); judged
    says whether C1 (b) judges it with every endpoint. Every endpoint in C1's scope has one, judged
    or not. verdicts has exactly the keys INFLUENCE_VERDICTS: 'b' (C1 (b), cross-fitted), 'a' ((a)
    scored the same way) and 'within_gpu' (the within-GPU check). Each is {"without": the value C1
    reports for that verdict (passes: True, False, or None when not evaluable) with this endpoint's
    sessions left out of every fold and of the judged set and the folds refitted, "flips": whether
    that value differs from the verdict with every endpoint}. When reconcile was given c, nothing
    is fitted and the within-GPU check does not exist: its value is None with and without.
    """

    endpoint: str
    judged: bool
    verdicts: dict[str, dict[str, bool | None]]


@dataclass(frozen=True)
class Revision:
    """Whether an endpoint's settled read revised its preview read (PROTOCOL 7, descriptive) [M6].

    preview_read_wall is the first stored read made at least BILL_SETTLE_S (2 h) and less than
    BILL_SETTLED_S after the confirmed deletion (deleted_wall); settled_read_wall the first made
    at least BILL_SETTLED_S (24 h) after it. revised compares their buckets (every amount);
    buckets_changed counts the buckets that differ or appear in one read only. revised is None,
    with a note, when either read is missing. An empty read stores no bucket, so it does not
    appear here."""

    endpoint_id: str
    arm: str | None
    deleted_wall: float | None
    preview_read_wall: float | None
    settled_read_wall: float | None
    revised: bool | None
    buckets_changed: int = 0
    note: str | None = None


@dataclass(frozen=True)
class PriceScale:
    """The fitted price scale (PROTOCOL 7, descriptive) [M6]: billed GPU USD against catalog rate
    x modelled seconds, over the (b) verdict's evaluable judged bucket groups. A uniform rate
    difference shows here; it is reported, never corrected. scale is None without a modelled
    charge."""

    start_def: str
    groups: int
    billed_usd: float
    modelled_usd: float
    modelled_s: float
    scale: float | None


@dataclass(frozen=True)
class ColdPullScore:
    """A bucket group holding a COLD_PULL session, scored with the pull billed (PROTOCOL 3.7,
    descriptive) [AD6]: predicted_usd is (b) with the fold constants, predicted_pull_usd the group
    priced with each COLD_PULL session's start by costmodel.billed_start_b_pull, with constants
    from its own cross-fitted fit [AD145]: the same leave-one-endpoint-out NNLS as (b), in which
    each COLD_PULL session's predicted seconds include pull_s, so a pull that the plain c_new has
    absorbed is not counted twice. c_new_s and c_new_pull_s are the two folds' c_new for this
    endpoint (both the given c when nothing is fitted); a plain c_new far above the pull-billed one
    is itself evidence that pulls are billed. pull_s sums the pull times added. Each prediction and
    error is None when one of the group's sessions cannot be priced; crash_restart and unpriced
    repeat the group's flags, and note says why a score is missing or partial."""

    endpoint_id: str
    arm: str | None
    bucket_starts: tuple[float, ...]
    session_ids: tuple[str, ...]
    cold_pull_sessions: tuple[str, ...]
    pull_s: float | None
    billed_usd: float
    predicted_usd: float | None
    predicted_pull_usd: float | None
    error_frac: float | None
    error_frac_pull: float | None
    crash_restart: bool = False
    unpriced: bool = False
    note: str | None = None
    c_new_s: float | None = None
    c_new_pull_s: float | None = None


@dataclass(frozen=True)
class Report:
    """Everything E5 reports, for both start definitions (each row carries its start_def).

    c1 maps 'a' and 'b' to their verdicts; confirmatory names the confirmatory definition, (b)
    [M5]; (a) is descriptive. C1 (b) and every 'b' row (endpoints, runs, groups, buckets,
    sessions) use the cross-fitted predictions, each endpoint priced with its fold's constants
    (c1['b'].folds), unless reconcile was given c. c and c_fit are the pooled fit over every
    endpoint: the in-sample constants, a descriptive number. c1_in_sample and
    endpoints_in_sample score (b) with those pooled constants, also descriptive only: the gap
    between them and C1 (b) shows how much an in-sample fit would absorb. c1_within_gpu scores
    (b) with folds fitted only within each GPU type, a descriptive check of the shared constant
    (PROTOCOL 7). selected is the definition with the smaller mean squared bucket-group residual
    ((b) cross-fitted), descriptive. sessions holds the SessionCosts of both definitions. scope
    is 'all' for the confirmatory reconcile over the confirmatory arms, or 'arm:<X>' for a
    single-arm preview. arms_ran are the confirmatory arms that ran in scope (the evaluability
    rule's arms). influence (one Influence per endpoint in scope, judged or not [AD94]),
    revisions, price_scale and cold_pull_scores are PROTOCOL 7's descriptive additions. Every
    per-endpoint list is in ENDPOINT_ORDER [AD95]; endpoints, runs, groups and buckets list (a)'s
    rows first, then (b)'s.
    """

    c: StartConstants
    c_fit: CFit | None
    selected: str | None
    c1: dict[str, C1Verdict]
    endpoints: tuple[EndpointTotal, ...]
    runs: tuple[RunResidual, ...]
    groups: tuple[GroupResidual, ...]
    buckets: tuple[BucketResidual, ...]
    sessions: tuple[SessionCost, ...]
    excluded: tuple[Exclusion, ...]
    notes: tuple[str, ...]
    c1_in_sample: C1Verdict | None = None
    endpoints_in_sample: tuple[EndpointTotal, ...] = ()
    scope: str = SCOPE_ALL
    c1_within_gpu: C1Verdict | None = None
    confirmatory: str = CONFIRMATORY_DEFINITION
    arms_ran: tuple[str, ...] = ()
    influence: tuple[Influence, ...] = ()
    revisions: tuple[Revision, ...] = ()
    price_scale: PriceScale | None = None
    cold_pull_scores: tuple[ColdPullScore, ...] = ()

    def verdict(self, start_def: str) -> C1Verdict:
        return self.c1[start_def]

    @property
    def folds(self) -> tuple[Fold, ...]:
        """The per-endpoint constants of C1 (b); empty when reconcile was given c."""
        verdict = self.c1.get("b")
        return verdict.folds if verdict is not None else ()

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-shaped data for numbers.json: dicts, lists, strings, numbers and None,
        the same whether a consumer gets it from this call or from a saved JSON file."""
        return json.loads(json.dumps(asdict(self)))


# --------------------------------------------------------------------------- verdict


def c1_verdict(
    start_def: str,
    runs: Iterable[RunResidual],
    endpoints: Iterable[EndpointTotal],
    run_tol_s: float = RUN_TOL_S,
    aggregate_tol: float = AGGREGATE_TOL,
    ols: OlsFit | None = None,
    c: StartConstants | None = None,
    groups: Iterable[GroupResidual] = (),
    folds: Sequence[Fold] = (),
    *,
    crash_scores: Sequence[CrashScore] = (),
    basis: str | None = None,
    arms_ran: Iterable[str] | None = None,
) -> C1Verdict:
    """C1 (PROTOCOL 7, v0.5). The test is the aggregate one on the judged endpoints: a scored
    endpoint (EndpointTotal.within decided) that is not in-sample. passes is None unless C1 is
    evaluable, else whether every judged endpoint is within its tolerance. Evaluable [M6, AD20]:
    at least one confirmatory arm ran, each that ran has at least MIN_JUDGED_PER_ARM judged
    endpoints (an arm that ran with no session counts with 0), and every endpoint's run is
    settled (EndpointTotal.settled_read). arms_ran are the arms with a run_start in scope; only
    the confirmatory ones count. None uses the confirmatory arms of the endpoints given. The
    per-run half (per worker run |billed - predicted| <= run_tol_s) is computed and reported
    but is descriptive and never changes passes. Rows of other start definitions are ignored.
    `groups` (the GroupResidual rows) gives the evaluability counts and the groups left out for
    a crash restart or an unpriced session; ols, c, the cross-fit folds of (b), crash_scores and
    basis are carried into the verdict so that it holds everything C1 reports. The per-endpoint
    lists (in_sample_endpoints, the not-evaluable reasons that name an endpoint) keep the order of
    `endpoints`, which reconcile gives in ENDPOINT_ORDER [AD95]; the reasons that name no
    endpoint come first."""
    mine_runs = [r for r in runs if r.start_def == start_def]
    residuals = [r.residual_s for r in mine_runs]
    totals = [e for e in endpoints if e.start_def == start_def]
    scored = [e for e in totals if e.scored]
    judged = [e for e in scored if not e.in_sample]
    with_sessions = [g for g in groups if g.start_def == start_def and g.session_ids]
    single = [g for g in with_sessions if len(g.session_ids) == 1]
    crash = [g for g in with_sessions if g.crash_restart]
    unpriced = [g for g in with_sessions if g.unpriced and not g.crash_restart]
    runs_within = sum(1 for r in residuals if _run_within(r, run_tol_s))
    endpoints_within = sum(1 for e in scored if e.within)
    judged_within = sum(1 for e in judged if e.within)
    arms = _confirmatory_arms(arms_ran, totals)
    reasons = _evaluability(totals, judged, arms)
    fracs = [abs(e.error_frac) for e in scored if e.error_frac is not None]
    return C1Verdict(
        start_def=start_def,
        run_tol_s=run_tol_s,
        aggregate_tol=aggregate_tol,
        runs_evaluated=len(residuals),
        runs_within=runs_within,
        median_residual_s=stats.median(residuals) if residuals else None,
        median_abs_residual_s=stats.median([abs(r) for r in residuals]) if residuals else None,
        max_abs_residual_s=max((abs(r) for r in residuals), default=None),
        runs_pass=runs_within == len(residuals) if residuals else None,
        endpoints_evaluated=len(scored),
        endpoints_within=endpoints_within,
        endpoints_not_evaluable=len(totals) - len(scored),
        max_abs_error_frac=max(fracs, default=None),
        aggregate_pass=endpoints_within == len(scored) if scored else None,
        passes=judged_within == len(judged) if not reasons else None,
        ols=ols,
        c=c,
        groups_total=len(with_sessions),
        groups_single_session=len(single),
        groups_evaluable=sum(1 for g in single if g.evaluable),
        endpoints_total=len(totals),
        by_arm=_arm_counts(with_sessions, mine_runs, totals, run_tol_s),
        crash_groups=len(crash),
        crash_sessions=sum(len(g.session_ids) for g in crash),
        crash_billed_usd=math.fsum(g.billed_usd for g in crash),
        cross_fitted=bool(folds),
        folds=tuple(folds),
        folds_with_fallback=sum(1 for f in folds if f.fallback),
        judged_endpoints=len(judged),
        judged_within=judged_within,
        in_sample_endpoints=tuple(e.endpoint_id for e in scored if e.in_sample),  # [AD95] the order given
        evaluable=not reasons,
        not_evaluable_reason="; ".join(reasons) or None,
        unpriced_groups=len(unpriced),
        unpriced_sessions=sum(len(g.session_ids) for g in unpriced),
        unpriced_billed_usd=math.fsum(g.billed_usd for g in unpriced),
        crash_scores=tuple(crash_scores),
        basis=basis,
        not_evaluable_reasons=reasons,
        arms_ran=arms,
    )


def _confirmatory_arms(arms_ran: Iterable[str] | None, totals: Sequence[EndpointTotal]) -> tuple[str, ...]:
    """The confirmatory arms the evaluability rule needs, in CONFIRMATORY_ARMS order: those of
    arms_ran, or with None those of the endpoints given."""
    if arms_ran is None:
        given = {_arm_key(e.arm) for e in totals}
    else:
        given = {_arm_key(a) for a in _names(arms_ran, "arms_ran")}
    return tuple(arm for arm in constants.CONFIRMATORY_ARMS if arm in given)


def _evaluability(totals: Sequence[EndpointTotal], judged: Sequence[EndpointTotal],
                  arms: Sequence[str]) -> list[str]:
    """Why C1 is not evaluable (PROTOCOL 7) [M6, AD20], empty when it is: no confirmatory arm
    ran; a confirmatory arm that ran has fewer than MIN_JUDGED_PER_ARM judged endpoints (one
    that ran but lost its endpoints to exclusions fails the rule, as it should); an endpoint
    belongs to a run whose bill is not settled (each named)."""
    reasons = []
    if not arms:
        reasons.append(f"no confirmatory arm ({', '.join(constants.CONFIRMATORY_ARMS)}) ran in scope")
    counts = Counter(_arm_key(e.arm) for e in judged)
    for arm in arms:
        if counts[arm] < MIN_JUDGED_PER_ARM:
            reasons.append(f"{arm} has {counts[arm]} judged endpoint(s); C1 needs at least {MIN_JUDGED_PER_ARM} in "
                           f"each of {', '.join(constants.CONFIRMATORY_ARMS)} that ran")
    for e in totals:
        if not e.settled_read:
            runs = ", ".join(e.run_ids) if e.run_ids else "unknown"
            reasons.append(f"endpoint {e.endpoint_id} belongs to run {runs}, whose bill is not settled (PROTOCOL 5.7)")
    return reasons


def _run_within(residual_s: float, run_tol_s: float) -> bool:
    return abs(residual_s) <= run_tol_s + 1e-9


_ARM_COUNT_KEYS = ("groups_total", "groups_evaluable", "crash_groups", "crash_sessions", "crash_billed_usd",
                   "unpriced_groups", "unpriced_sessions", "unpriced_billed_usd", "runs_within", "endpoints_total",
                   "endpoints_evaluated", "endpoints_within", "judged", "judged_within", "in_sample")


def _arm_counts(groups: Sequence[GroupResidual], runs: Sequence[RunResidual], totals: Sequence[EndpointTotal],
                run_tol_s: float) -> dict[str, dict[str, float]]:
    """The evaluability counts per arm, so a reader sees which arms carry the per-run half,
    which endpoints C1 judges, and where crash restarts or unpriced sessions took groups out."""
    out: dict[str, dict[str, float]] = defaultdict(
        lambda: {k: (0.0 if k.endswith("_usd") else 0) for k in _ARM_COUNT_KEYS})
    for g in groups:
        row = out[g.arm or "unknown"]
        row["groups_total"] += 1
        row["groups_evaluable"] += int(len(g.session_ids) == 1 and g.evaluable)
        for kind, flagged in (("crash", g.crash_restart), ("unpriced", g.unpriced and not g.crash_restart)):
            if flagged:
                row[f"{kind}_groups"] += 1
                row[f"{kind}_sessions"] += len(g.session_ids)
                row[f"{kind}_billed_usd"] += g.billed_usd
    for r in runs:
        out[r.arm or "unknown"]["runs_within"] += int(_run_within(r.residual_s, run_tol_s))
    for e in totals:
        row = out[e.arm or "unknown"]
        row["endpoints_total"] += 1
        if not e.scored:
            continue
        within = int(bool(e.within))
        row["endpoints_evaluated"] += 1
        row["endpoints_within"] += within
        if e.in_sample:
            row["in_sample"] += 1
        else:
            row["judged"] += 1
            row["judged_within"] += within
    return {arm: dict(row) for arm, row in sorted(out.items())}


# --------------------------------------------------------------------------- reconcile


@dataclass(frozen=True)
class _Options:
    run_tol_s: float
    aggregate_tol: float
    settle_s: float
    slack_s: float
    n_boot: int
    seed: int


@dataclass(frozen=True)
class _Context:
    """What every verdict of one reconcile shares: the evaluability rule's arms, the settled runs,
    run_meta for the OLS point order, and the ORDER RULE's keys of every endpoint in scope [AD95]
    (computed once, so the influence refits keep the same order)."""

    arms: tuple[str, ...]
    settled: frozenset[str]
    meta: Mapping[str, Any]
    order: _Order = field(default_factory=_Order)


@dataclass(frozen=True)
class _Part:
    endpoints: list[EndpointTotal]
    buckets: list[BucketResidual]
    groups: list[GroupResidual]
    runs: list[RunResidual]
    verdict: C1Verdict
    excluded: list[Exclusion]
    excluded_ids: dict[str, str]


def reconcile(
    sessions: Iterable[Session],
    bills: Iterable[BillRecord],
    rates_by_run: Mapping[str, Any],
    *,
    scope: str,
    arms_ran: Collection[str],
    deleted_walls: Mapping[str, float],
    settled_runs: Collection[str],
    reads: Iterable[BillRecord] = (),
    run_meta: Mapping[str, Any] | None = None,
    idle_timeout_s: float | None = None,
    c: float | Sequence[float] | StartConstants | None = None,
    run_tol_s: float = RUN_TOL_S,
    aggregate_tol: float = AGGREGATE_TOL,
    settle_s: float = constants.BILL_SETTLE_S,
    attribution_slack_s: float = constants.BILLING_ATTRIBUTION_SLACK_S,
    n_boot: int = 2000,
    seed: int = 0,
) -> Report:
    """Reconcile sessions (from any number of runs) with the bills of their endpoints.

    scope [M6]: 'all' keeps only sessions of constants.CONFIRMATORY_ARMS (pilot-arm sessions are
    dropped and counted in the notes, so E0 and E1 never enter C1 or a fit); 'arm:<X>' keeps
    only arm X's, a single-arm preview ('arm:E1' is a pilot preview and says so). arms_ran: the
    arms with at least one run_start among the runs in scope; with the arms of the kept sessions
    they give the confirmatory arms the evaluability rule needs. settled_runs [AD20]: the run ids
    whose bill is settled (PROTOCOL 5.7); C1 is not evaluable while an endpoint in scope belongs
    to another run. deleted_walls: endpoint id -> endpoint_deleted.deleted_wall; with reads
    (every stored read, load_bills(latest_only=False)) it gives the revisions. run_meta: run id
    -> {arm, model, start_wall}, which orders the OLS points. All four required arguments are
    keyword-only and have no default, so a caller cannot judge C1 on bills it never said were
    settled.

    rates_by_run maps run_id -> that run's run_start.rates (costmodel.rates_from_events), so
    each session is priced at its own run's snapshot; one plain rates mapping is accepted too.
    Both start definitions are priced: (a) from each first job's startedAt or pre-start time,
    (b) cross-fitted: each endpoint's sessions with the constants of its leave-one-endpoint-out
    fold (cross_fit), which C1 (b) scores. The pooled in-sample fit is kept as c and c_fit and
    scored as c1_in_sample, and the folds fitted within each GPU type are scored as
    c1_within_gpu; both are descriptive. Given `c`, (b) uses it everywhere and nothing is
    fitted. idle_timeout_s None uses each session's own. Bucket groups holding a crash restart
    or a session the model cannot price are left out of both halves and of the fit, counted and
    their billed USD reported. A session is excluded from the verdicts, with a reason that makes
    its endpoint not evaluable, when it has no endpoint id or timeline, its endpoint has no bill
    records, or the latest bill read came less than settle_s after it ended. Bills of endpoints
    without sessions in scope are ignored. Bills are de-duplicated with latest_bills, and must
    be hour buckets.

    Every per-endpoint list and joined reason string follows ENDPOINT_ORDER [AD95]: (arm, model,
    the endpoint's first run_start wall, the bucket hour where there is one) from run_meta, the
    endpoint id only as the final tie-break, so a copy whose ids are pseudonyms gives the same
    lists in the same order. Report.influence has one entry per endpoint in scope, judged or not,
    on the (b), (a) and within-GPU verdicts [AD94].
    """
    scope = _check_scope(scope)
    sessions = list(sessions)
    ids = [s.session_id for s in sessions]
    if len(set(ids)) != len(ids):
        raise ValueError("session ids repeat: build the sessions of each run with its run id")
    kept, dropped = _in_scope(sessions, scope)
    meta = _check_run_meta(run_meta)
    ctx = _Context(_relevant_arms(scope, _names(arms_ran, "arms_ran"), kept), _names(settled_runs, "settled_runs"),
                   meta, _endpoint_order(kept, meta))
    walls, stored_reads = _check_deleted_walls(deleted_walls), _check_reads(reads)
    endpoints = {s.endpoint_id for s in kept if s.endpoint_id is not None}
    every = latest_bills(bills)
    used = [r for r in every if r.endpoint_id in endpoints]
    opts = _Options(run_tol_s, aggregate_tol, settle_s, attribution_slack_s, n_boot, seed)
    costs_a = price_sessions(kept, rates_by_run, idle_timeout_s, "a")
    fits = _definition_b(kept, rates_by_run, idle_timeout_s, c, used, opts, ctx.order)
    parts = [
        _evaluate(costs_a, used, "a", opts, ctx, None, basis=BASIS_AS_IS),
        _evaluate(fits.costs, used, "b", opts, ctx, fits.consts, fits.folds,
                  basis=BASIS_CROSS_FITTED if fits.cross is not None else BASIS_GIVEN),
    ]
    in_sample = within_gpu = None
    if fits.cross is not None:
        costs_in = price_sessions(kept, rates_by_run, idle_timeout_s, "b", fits.consts)
        in_sample = _evaluate(costs_in, used, "b", opts, ctx, fits.consts, basis=BASIS_IN_SAMPLE)
        within_gpu = _evaluate(fits.costs_within_gpu, used, "b", opts, ctx, None, fits.within_gpu.folds,
                               basis=BASIS_WITHIN_GPU)
    part_a, part_b = parts
    groups = [g for part in parts for g in part.groups]
    selected = _selected(groups)
    within_verdict = within_gpu.verdict if within_gpu is not None else None
    influence = _influence(kept, used, rates_by_run, idle_timeout_s, c, opts, ctx,
                           _Base(costs_a, part_a.verdict, part_b, within_verdict))
    arms_of = {e.endpoint_id: e.arm for e in part_b.endpoints}
    revisions = _revisions(arms_of, stored_reads, walls, ctx.order)
    cold_pull = _cold_pull_scores(part_b, kept, fits, rates_by_run, idle_timeout_s)
    price_scale = _price_scale(part_b.groups)
    facts = _Facts(scope, dropped, ctx.arms, influence, revisions, price_scale, cold_pull, fits.costs)
    return Report(
        c=fits.consts,
        c_fit=fits.cross.pooled if fits.cross is not None else None,
        selected=selected,
        c1={p.verdict.start_def: _with_selection(p.verdict, selected) for p in parts},
        endpoints=tuple(e for part in parts for e in part.endpoints),
        runs=tuple(r for part in parts for r in part.runs),
        groups=tuple(groups),
        buckets=tuple(b for part in parts for b in part.buckets),
        sessions=tuple(costs_a) + tuple(fits.costs),
        excluded=tuple(x for part in parts for x in part.excluded),
        notes=tuple(_notes(every, endpoints, kept, costs_a, [p.verdict for p in parts], within_verdict, facts)),
        c1_in_sample=in_sample.verdict if in_sample is not None else None,
        endpoints_in_sample=tuple(in_sample.endpoints) if in_sample is not None else (),
        scope=scope,
        c1_within_gpu=within_verdict,
        confirmatory=CONFIRMATORY_DEFINITION,
        arms_ran=ctx.arms,
        influence=influence,
        revisions=revisions,
        price_scale=price_scale,
        cold_pull_scores=cold_pull,
    )


def _check_scope(scope: Any) -> str:
    """'all' or 'arm:<X>' (ARCHITECTURE, Report.scope); anything else is refused. The arm is
    upper-cased, as run_start and the driver spell arms."""
    text = _text(scope)
    if text == SCOPE_ALL:
        return text
    if text is not None and text.startswith(SCOPE_ARM_PREFIX):
        arm = _arm_key(text[len(SCOPE_ARM_PREFIX):])
        if arm is not None:
            return SCOPE_ARM_PREFIX + arm
    raise ValueError(f"scope must be {SCOPE_ALL!r} or {SCOPE_ARM_PREFIX + '<arm>'!r}")


def _scope_arms(scope: str) -> frozenset[str]:
    """The arms a scope covers: the confirmatory arms for 'all', else the preview's one arm."""
    if scope == SCOPE_ALL:
        return frozenset(constants.CONFIRMATORY_ARMS)
    return frozenset({scope[len(SCOPE_ARM_PREFIX):]})


def _in_scope(sessions: Sequence[Session], scope: str) -> tuple[list[Session], Counter]:
    """(sessions in scope, how many were dropped per arm). Scope 'all' keeps the confirmatory arms
    only [M6]: E0 and E1 never enter C1 or a fit. A session without an arm is dropped too, since
    nothing shows it is confirmatory."""
    arms = _scope_arms(scope)
    kept, dropped = [], Counter()
    for s in sessions:
        arm = _arm_key(s.arm)
        if arm in arms:
            kept.append(s)
        else:
            dropped[arm or "no arm"] += 1
    return kept, dropped


def _relevant_arms(scope: str, arms_ran: frozenset[str], kept: Sequence[Session]) -> tuple[str, ...]:
    """The confirmatory arms that ran in scope: arms_ran plus the arms of the sessions kept (an
    arm with a session ran), limited to the scope. Adding the sessions' arms can only make the
    rule stricter."""
    ran = {_arm_key(a) for a in arms_ran} | {_arm_key(s.arm) for s in kept}
    allowed = _scope_arms(scope) & set(constants.CONFIRMATORY_ARMS)
    return tuple(arm for arm in constants.CONFIRMATORY_ARMS if arm in ran and arm in allowed)


def _check_run_meta(run_meta: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if run_meta is None:
        return {}
    if not isinstance(run_meta, Mapping):
        raise ValueError("run_meta must map run ids to {arm, model, start_wall}")
    return run_meta


def _check_deleted_walls(deleted_walls: Mapping[str, float]) -> dict[str, float]:
    """endpoint id -> confirmed deletion time; a non-number would silently date a read wrongly."""
    if not isinstance(deleted_walls, Mapping):
        raise ValueError("deleted_walls must map endpoint ids to endpoint_deleted.deleted_wall")
    out = {}
    for endpoint_id, wall in deleted_walls.items():
        value = _num(wall)
        if _text(endpoint_id) is None or value is None:
            raise ValueError("deleted_walls must map endpoint ids to finite times")
        out[_text(endpoint_id)] = value
    return out


def _check_reads(reads: Iterable[BillRecord]) -> list[BillRecord]:
    out = list(reads)
    if any(not isinstance(r, BillRecord) for r in out):
        raise ValueError("reads must be BillRecords (load_bills(paths, latest_only=False))")
    return out


@dataclass(frozen=True)
class _BFits:
    """Definition (b)'s constants and costs: the given c, or the cross-fits and their prices."""

    consts: StartConstants
    costs: list[SessionCost]
    cross: CrossFit | None = None
    within_gpu: CrossFit | None = None
    costs_within_gpu: list[SessionCost] = field(default_factory=list)
    cross_pull: CrossFit | None = None  # [AD145] the pull-billed score's own cross-fit

    def pull_consts_for(self, endpoint_id: str | None) -> StartConstants:
        """The constants that price an endpoint's pull-billed score [AD145]: its fold of the
        pull-billed cross-fit, or the given c."""
        return self.cross_pull.constants_for(endpoint_id) if self.cross_pull is not None else self.consts

    @property
    def folds(self) -> tuple[Fold, ...]:
        return self.cross.folds if self.cross is not None else ()

    def consts_for(self, endpoint_id: str | None) -> StartConstants:
        """The constants that priced an endpoint's (b) sessions: its fold's, or the given c."""
        return self.cross.constants_for(endpoint_id) if self.cross is not None else self.consts


def _definition_b(sessions: Sequence[Session], rates_by_run: Mapping[str, Any], idle_timeout_s: float | None,
                  c: float | Sequence[float] | StartConstants | None, bills: Sequence[BillRecord],
                  opts: _Options, order: _Order, *, within_gpu: bool = True) -> _BFits:
    """A given c prices every session and nothing is fitted. Otherwise c is cross-fitted on
    costs priced at c = 0 (sessions whose bills are incomplete left out, and groups with a crash
    restart or an unpriced session), each endpoint's sessions are priced with its fold's
    constants, and the pooled in-sample constants are kept as the descriptive pair. The same
    rows also give the within-GPU folds. Rows and folds follow `order` (ENDPOINT_ORDER) [AD95]."""
    if c is not None:
        consts = start_constants(c)
        return _BFits(consts, price_sessions(sessions, rates_by_run, idle_timeout_s, "b", consts))
    base = price_sessions(sessions, rates_by_run, idle_timeout_s, "b", 0.0)
    rows, left_out = _fit_rows(base, bills, _exclusions(base, bills, opts.settle_s), opts.slack_s, order)
    minimum = (constants.FOLD_MIN_SESSIONS, constants.FOLD_MIN_ENDPOINTS)
    cross = _cross_fit(base, rows, left_out, *minimum, within_gpu=False, order=order)
    within = _cross_fit(base, rows, left_out, *minimum, within_gpu=True, order=order) if within_gpu else None
    cross_pull = None
    if any(s.start_label == _COLD_PULL for s in sessions):  # [AD145] the pull-billed score's own fit
        pulled = price_sessions(sessions, rates_by_run, idle_timeout_s, START_B_PULL, 0.0)
        rows_p, left_p = _fit_rows(pulled, bills, _exclusions(pulled, bills, opts.settle_s), opts.slack_s, order)
        cross_pull = _cross_fit(pulled, rows_p, left_p, *minimum, within_gpu=False, order=order)

    def priced(fit: CrossFit) -> list[SessionCost]:
        return [price_sessions([s], rates_by_run, idle_timeout_s, "b", fit.constants_for(s.endpoint_id))[0]
                for s in sessions]

    return _BFits(cross.pooled.c, priced(cross), cross, within, priced(within) if within is not None else [],
                  cross_pull)


def _evaluate(costs: list[SessionCost], bills: list[BillRecord], start_def: str, opts: _Options, ctx: _Context,
              consts: StartConstants | None, folds: Sequence[Fold] = (), *, basis: str | None = None,
              extras: bool = True) -> _Part:
    """One definition's rows and verdict. extras False skips the OLS, the bucket rows and the
    crash scores, which the influence refits do not need."""
    excluded = _exclusions(costs, bills, opts.settle_s)
    arms = {sc.endpoint_id: sc.arm for sc in costs if sc.endpoint_id is not None and sc.arm}
    by_id = {sc.session_id: sc for sc in costs}
    raw_groups = _groups(costs, bills, opts.slack_s, ctx.order)
    groups = [_group_row(g, by_id, excluded, start_def, arms.get(g.endpoint_id)) for g in raw_groups]
    runs = [_run_row(g, by_id[g.session_ids[0]], opts.run_tol_s)
            for g in groups if g.evaluable and len(g.session_ids) == 1]
    endpoints = _endpoint_totals(costs, bills, groups, start_def, excluded, opts.aggregate_tol,
                                 {f.endpoint_id: f for f in folds}, ctx.settled, ctx.order)
    ols = _ols(start_def, groups, opts.n_boot, opts.seed, _ols_order(ctx.meta, costs)) if extras else None
    buckets = []
    if extras:
        flags = {"crash_ids": {s for g in raw_groups for s in _crash_ids([by_id[x] for x in g.session_ids],
                                                                          g.bucket_starts)},
                 "unpriced_ids": {sc.session_id for sc in costs if sc.unpriced}}
        buckets = _bucket_rows(costs, bills, start_def, excluded, arms, ctx.order, **flags)
    return _Part(
        endpoints=endpoints,
        buckets=buckets,
        groups=groups,
        runs=runs,
        verdict=c1_verdict(start_def, runs, endpoints, opts.run_tol_s, opts.aggregate_tol, ols=ols, c=consts,
                           groups=groups, folds=folds,
                           crash_scores=_crash_scores(groups, by_id, excluded) if extras else (),
                           basis=basis, arms_ran=ctx.arms),
        excluded=_exclusion_rows(start_def, by_id, excluded, groups),
        excluded_ids=excluded,
    )


def _exclusion_rows(start_def: str, by_id: Mapping[str, SessionCost], excluded: Mapping[str, str],
                    groups: Sequence[GroupResidual]) -> list[Exclusion]:
    """Sessions with incomplete data first, then the other sessions of crash-restart groups, then
    those of groups holding a session the model cannot price (that session gives its own note)."""
    rows = [Exclusion(start_def, sid, by_id[sid].endpoint_id, why) for sid, why in sorted(excluded.items())]
    crashed = {s for g in groups if g.crash_restart for s in g.session_ids} - set(excluded)
    rows += [Exclusion(start_def, sid, by_id[sid].endpoint_id, _CRASH_REASON) for sid in sorted(crashed)]
    unpriced = {s for g in groups if g.unpriced for s in g.session_ids} - set(excluded)
    for sid in sorted(unpriced):
        sc = by_id[sid]
        why = f"{sc.note or 'not priced'}: {_UNPRICED_REASON}" if sc.unpriced else _UNPRICED_PEER_REASON
        rows.append(Exclusion(start_def, sid, sc.endpoint_id, why))
    return rows


def _exclusions(costs: Sequence[SessionCost], bills: Sequence[BillRecord], settle_s: float) -> dict[str, str]:
    """Sessions excluded for a reason other than their price, with the reason: they make their
    group and their endpoint not evaluable instead of biasing them. A session with a timeline
    but no price is not listed: its bucket group is left out of C1 instead (v0.4)."""
    billed_endpoints = {r.endpoint_id for r in bills}
    latest: dict[str, float] = {}
    for r in bills:
        if r.read_wall is not None:
            latest[r.endpoint_id] = max(r.read_wall, latest.get(r.endpoint_id, r.read_wall))
    out = {}
    for sc in costs:
        reason = _exclusion_reason(sc, billed_endpoints, latest.get(sc.endpoint_id), settle_s)
        if reason:
            out[sc.session_id] = reason
    return out


def _exclusion_reason(sc: SessionCost, billed_endpoints: set[str], read: float | None, settle_s: float) -> str | None:
    if sc.endpoint_id is None:
        return "the session has no endpoint id"
    if sc.interval is None:
        return "the session has no timeline" + (f" ({sc.note})" if sc.note else "")
    if sc.usd is None:
        return None  # unpriced with a timeline: its bucket group is left out (_left_out_kind)
    if sc.endpoint_id not in billed_endpoints:
        return "no bill records for this endpoint"
    end = sc.interval[1]
    if read is not None and read < end + settle_s:
        return f"the latest bill read came {read - end:.0f} s after the session ended; bills need {settle_s:.0f} s"
    return None


def _catalog_rate(members: Sequence[SessionCost]) -> float | None:
    """The catalog rate that converts these priced sessions' USD to seconds [AD21]: the rate of
    their GPU type (run_start.rates) when they share one, else (mixed GPU types, which one
    endpoint of one GPU pool does not normally have) their predicted mean rate."""
    rates = {sc.rate_usd_s for sc in members if sc.rate_usd_s is not None}
    if len(rates) == 1:
        return rates.pop()
    usd = math.fsum(sc.usd for sc in members if sc.usd is not None)
    seconds = math.fsum(sc.billed_s for sc in members if sc.billed_s is not None)
    return usd / seconds if usd > 0 and seconds > 0 else None


def _group_row(group: _Group, by_id: Mapping[str, SessionCost], excluded: Mapping[str, str],
               start_def: str, arm: str | None) -> GroupResidual:
    members = [by_id[s] for s in group.session_ids]
    why = _left_out_kind(members, group.bucket_starts) if members else None
    complete = (bool(members) and not any(m.session_id in excluded for m in members)
                and all(m.usd is not None and m.billed_s is not None for m in members))
    predicted_usd = math.fsum(m.usd for m in members) if complete else None
    predicted_s = float(sum(m.billed_s for m in members)) if complete else None
    rate = _catalog_rate(members) if complete else None
    billed_s = group.billed_usd / rate if rate else None
    note = None
    if not members:
        note = "charges in hours with no session" if group.billed_usd else "a bill record with no charge and no session"
    elif why == _CRASH:
        note = _CRASH_NOTE
    elif why == _UNPRICED:
        note = _UNPRICED_NOTE
    elif not complete:
        note = "holds an excluded session"
    elif len(members) > 1:
        note = "holds more than one session: not a C1 per-run group"
    run_ids = sorted({m.run_id for m in members if m.run_id is not None})
    return GroupResidual(
        start_def=start_def,
        endpoint_id=group.endpoint_id,
        arm=arm,
        bucket_starts=group.bucket_starts,
        session_ids=group.session_ids,
        billed_usd=group.billed_usd,
        predicted_usd=predicted_usd,
        billed_s=billed_s,
        predicted_s=predicted_s,
        residual_s=billed_s - predicted_s if billed_s is not None and predicted_s is not None else None,
        evaluable=complete and why is None,
        note=note,
        crash_restart=why == _CRASH,
        unpriced=why == _UNPRICED,
        run_id=run_ids[0] if run_ids else None,
    )


def _crash_scores(groups: Sequence[GroupResidual], by_id: Mapping[str, SessionCost],
                  excluded: Mapping[str, str]) -> tuple[CrashScore, ...]:
    """Each crash-restart group's billed USD against its priced sessions' predictions
    (PROTOCOL 7: crash groups are scored descriptively), saying when the prediction is partial."""
    out = []
    for g in groups:
        if not g.crash_restart:
            continue
        members = [by_id[s] for s in g.session_ids]
        priced = [m for m in members if m.usd is not None]
        predicted = math.fsum(m.usd for m in priced) if priced else None
        error = (g.billed_usd - predicted) / g.billed_usd if predicted is not None and g.billed_usd > 0 else None
        notes = []
        if len(priced) < len(members):
            notes.append(f"partial: the prediction covers {len(priced)} of {len(members)} session(s); "
                         "the others cannot be priced")
        pending = [excluded[m.session_id] for m in members if m.session_id in excluded]
        if pending:
            notes.append(f"{len(pending)} session(s) have incomplete data ({pending[0]})")
        out.append(CrashScore(g.endpoint_id, g.arm, g.bucket_starts, predicted, g.billed_usd, error,
                              "; ".join(notes) or None))
    return tuple(out)


def _run_row(group: GroupResidual, sc: SessionCost, run_tol_s: float) -> RunResidual:
    billed_s = group.billed_usd / sc.rate_usd_s
    residual = billed_s - sc.billed_s
    return RunResidual(
        start_def=group.start_def,
        session_id=sc.session_id,
        endpoint_id=sc.endpoint_id,
        arm=sc.arm,
        start_kind=sc.start_kind,
        start_label=sc.start_label,
        billed_s=billed_s,
        predicted_s=float(sc.billed_s),
        residual_s=residual,
        within=_run_within(residual, run_tol_s),
    )


def _endpoint_totals(costs: Sequence[SessionCost], bills: Sequence[BillRecord], groups: Sequence[GroupResidual],
                     start_def: str, excluded: Mapping[str, str], aggregate_tol: float,
                     folds: Mapping[str, Fold], settled: frozenset[str], order: _Order) -> list[EndpointTotal]:
    """One EndpointTotal per endpoint with sessions, in ENDPOINT_ORDER [AD95]."""
    out = []
    for endpoint_id in sorted({sc.endpoint_id for sc in costs if sc.endpoint_id is not None}, key=order.endpoint):
        mine = [sc for sc in costs if sc.endpoint_id == endpoint_id]
        records = [r for r in bills if r.endpoint_id == endpoint_id]
        own = [g for g in groups if g.endpoint_id == endpoint_id]
        total = _endpoint_total(start_def, endpoint_id, mine, records, own, excluded, aggregate_tol,
                                folds.get(endpoint_id))
        runs = tuple(sorted({sc.run_id for sc in mine if sc.run_id is not None}))
        unknown_run = any(sc.run_id is None for sc in mine)
        out.append(replace(total, run_ids=runs, settled_read=bool(runs) and not unknown_run and set(runs) <= settled))
    return out


def _endpoint_total(start_def: str, endpoint_id: str, mine: Sequence[SessionCost], records: Sequence[BillRecord],
                    own_groups: Sequence[GroupResidual], excluded: Mapping[str, str], aggregate_tol: float,
                    fold: Fold | None) -> EndpointTotal:
    """The aggregate test for one endpoint over its judged bucket groups (PROTOCOL 7) [M6, AD21].

    Every bill record of an endpoint with sessions lies in exactly one of its bucket groups,
    so leaving out the crash and unpriced groups' billed amounts and their sessions'
    predictions compares like with like; incomplete data inside a left-out group does not
    matter. A session excluded for another reason makes the endpoint not evaluable. The
    comparison is in seconds at the catalog rate, with the tolerance max(aggregate_tol x
    billed_s, C1_RUN_FLOOR_S x worker runs in its judged groups): the floor keeps an endpoint
    with few, short runs from failing on the per-run round-up alone. A zero bill is scored too
    (it fails unless the floor covers the prediction). For (b), when the endpoint's fold constant
    for a start kind among its own sessions rests on fewer than FOLD_MIN_SESSIONS sessions or on
    fewer than FOLD_MIN_ENDPOINTS other endpoints [M6, AD143], it is not judged, whether or not a
    pooled fallback exists: its score may rest on its own bills, or on a constant no session
    identifies (the kinds of every session count, those in left-out groups too, as PROTOCOL 7
    states the rule), so it is kept, flagged in_sample.
    """
    crash = [g for g in own_groups if g.crash_restart]
    unpriced = [g for g in own_groups if g.unpriced]
    left = crash + unpriced
    left_ids = {s for g in left for s in g.session_ids}
    left_hours = {b for g in left for b in g.bucket_starts}
    scored = [sc for sc in mine if sc.session_id not in left_ids]
    priced = [sc for sc in scored if sc.usd is not None]
    n_excluded = sum(1 for sc in scored if sc.session_id in excluded)
    judged_groups = [g for g in own_groups if g.judged]
    runs_judged = sum(len(g.session_ids) for g in judged_groups)
    billed = math.fsum(r.gpu_usd for r in records if _check_hour_bucket(r) not in left_hours)
    predicted_usd = math.fsum(sc.usd for sc in priced) if priced else None
    predicted_s = float(sum(sc.billed_s for sc in priced)) if priced else None
    rate = _catalog_rate(priced) if priced else None
    billed_s = billed / rate if rate else None
    evaluable = n_excluded == 0 and predicted_usd is not None and billed_s is not None and bool(judged_groups)
    error = billed - predicted_usd if evaluable else None
    error_s = billed_s - predicted_s if evaluable else None
    tolerance = (max(aggregate_tol * max(billed_s, 0.0), constants.C1_RUN_FLOOR_S * runs_judged)
                 if evaluable else None)
    kinds = {sc.start_kind for sc in mine}  # [M6] every start kind among its own sessions
    marked = _short_kinds(fold, kinds) if fold is not None and evaluable else ()
    return EndpointTotal(
        start_def=start_def,
        endpoint_id=endpoint_id,
        arm=next((sc.arm for sc in mine if sc.arm), None),
        gpu_types=tuple(sorted({sc.gpu_type for sc in mine if sc.gpu_type})),
        sessions=len(mine),
        excluded_sessions=n_excluded,
        billed_gpu_usd=math.fsum(r.gpu_usd for r in records),
        billed_disk_usd=math.fsum(r.disk_usd for r in records),
        billed_cpu_usd=math.fsum(r.cpu_usd for r in records),
        billed_total_usd=math.fsum(r.total_usd for r in records),
        predicted_usd=predicted_usd,
        billed_s=billed_s,
        predicted_s=predicted_s,
        error_usd=error,
        error_s=error_s,
        error_frac=error / billed if evaluable and billed > 0 else None,
        within=abs(error_s) <= tolerance + 1e-9 if evaluable else None,
        crash_groups=len(crash),
        crash_sessions=sum(len(g.session_ids) for g in crash),
        crash_billed_usd=math.fsum(g.billed_usd for g in crash),
        unpriced_groups=len(unpriced),
        unpriced_sessions=sum(len(g.session_ids) for g in unpriced),
        unpriced_billed_usd=math.fsum(g.billed_usd for g in unpriced),
        judged_groups=len(judged_groups),
        in_sample=bool(marked),
        in_sample_kinds=marked,
        judged=evaluable and not marked,
        tolerance_s=tolerance,
        runs_judged=runs_judged,
    )


def _short_kinds(fold: Fold, kinds: Collection[str]) -> tuple[str, ...]:
    """[AD143] The start kinds among `kinds` whose fold constant rests on fewer than
    FOLD_MIN_SESSIONS sessions of the kind, or on sessions of fewer than FOLD_MIN_ENDPOINTS other
    endpoints (Fold.n_sessions, Fold.n_endpoints), whether or not a pooled fit gave the fold a
    fallback constant: Fold.fallback is for the constants only. A kind no fit identifies has a
    constant of 0 resting on 0 sessions, so it marks its endpoint too (PROTOCOL 7)."""
    return tuple(k for k in (NEW_PROCESS, RESUMED) if k in kinds
                 and (fold.n_sessions.get(k, 0) < constants.FOLD_MIN_SESSIONS
                      or fold.n_endpoints.get(k, 0) < constants.FOLD_MIN_ENDPOINTS))


def _bucket_rows(costs: Sequence[SessionCost], bills: Sequence[BillRecord], start_def: str,
                 excluded: Mapping[str, str], arms: Mapping[str, str], order: _Order,
                 crash_ids: Collection[str] = (), unpriced_ids: Collection[str] = ()) -> list[BucketResidual]:
    """One BucketResidual per hour bucket of each endpoint with sessions, in ENDPOINT_ORDER by bucket
    hour [AD95]."""
    table = _bucket_table(costs, bills)
    specs = [{"endpoint_id": e, "start": b, "end": b + HOUR_S} for e in table for b in table[e]]
    shares: dict[tuple[str | None, float], list[Assignment]] = defaultdict(list)
    for part in assign_to_buckets(costs, specs):
        shares[(part.endpoint_id, part.bucket_start)].append(part)
    rates = {e: _catalog_rate([sc for sc in costs if sc.endpoint_id == e and sc.usd is not None and sc.billed_s])
             for e in table}
    rows = []
    for endpoint_id, start in sorted(((e, b) for e in table for b in table[e]), key=lambda eb: order.bucket(*eb)):
        parts = shares.get((endpoint_id, start), [])
        row = _bucket_row(start_def, endpoint_id, arms.get(endpoint_id), start, table[endpoint_id][start],
                          parts, excluded, rates.get(endpoint_id))
        rows.append(replace(row, crash_restart=any(p.session_id in crash_ids for p in parts),
                            unpriced=any(p.session_id in unpriced_ids for p in parts)))
    return rows


def _bucket_row(start_def: str, endpoint_id: str, arm: str | None, start: float, record: BillRecord | None,
                parts: Sequence[Assignment], excluded: Mapping[str, str],
                endpoint_rate: float | None) -> BucketResidual:
    billed = record.gpu_usd if record is not None else 0.0
    priced = [p for p in parts if p.usd is not None and p.seconds is not None]
    complete = len(priced) == len(parts) and not any(p.session_id in excluded for p in parts)
    predicted_usd = math.fsum(p.usd for p in priced)
    predicted_s = math.fsum(p.seconds for p in priced)
    rate = endpoint_rate if endpoint_rate else (predicted_usd / predicted_s if predicted_s > 0 else None)
    billed_s = billed / rate if rate else None
    return BucketResidual(
        start_def=start_def,
        endpoint_id=endpoint_id,
        arm=arm,
        start=start,
        end=start + HOUR_S,
        start_iso=utc_iso(start),
        in_bill=record is not None,
        billed_gpu_usd=billed,
        billed_disk_usd=record.disk_usd if record is not None else 0.0,
        sessions=len(parts),
        predicted_usd=predicted_usd,
        predicted_s=predicted_s,
        billed_s=billed_s,
        residual_usd=billed - predicted_usd if complete else None,
        residual_s=billed_s - predicted_s if complete and billed_s is not None else None,
        complete=complete,
    )


def _ols_order(meta: Mapping[str, Any], costs: Sequence[SessionCost]) -> Callable[[GroupResidual], tuple]:
    """The OLS point order [M6]: (arm, model, run start time, bucket hour), from run_meta, so that
    the public export, whose ids are pseudonyms, puts the points in the same order and so
    reproduces the bootstrap CIs. Without run_meta for a run, its arm comes from the group, its
    model is unknown ('') and its start is its sessions' earliest billed start (both are kept
    in the export)."""
    fallback: dict[str, float] = {}
    for sc in costs:
        if sc.run_id is not None and sc.interval is not None:
            fallback[sc.run_id] = min(sc.interval[0], fallback.get(sc.run_id, math.inf))

    def key(g: GroupResidual) -> tuple:
        info = meta.get(g.run_id) if g.run_id is not None else None
        start = _num(_field(info, "start_wall"))
        return (_arm_key(_field(info, "arm")) or _arm_key(g.arm) or "", _text(_field(info, "model")) or "",
                start if start is not None else fallback.get(g.run_id, math.inf),
                g.bucket_starts[0] if g.bucket_starts else math.inf)

    return key


def _ols(start_def: str, groups: Sequence[GroupResidual], n_boot: int, seed: int,
         order: Callable[[GroupResidual], tuple]) -> OlsFit | None:
    rows = [g for g in groups
            if g.start_def == start_def and g.evaluable and g.billed_s is not None and g.predicted_s is not None]
    rows.sort(key=lambda g: (order(g), g.predicted_s, g.billed_s))
    xs, ys = [g.predicted_s for g in rows], [g.billed_s for g in rows]
    if len(rows) < 2 or len(set(xs)) < 2:
        return None
    slope, intercept, r_squared = stats.ols(xs, ys)
    try:
        ci = stats.ols_bootstrap_ci(xs, ys, n_boot=n_boot, seed=seed)
    except ValueError:
        ci = None
    return OlsFit(
        start_def=start_def,
        unit="bucket group",
        n=len(rows),
        slope=slope,
        intercept=intercept,
        r_squared=r_squared,
        slope_ci=ci["slope"] if ci else None,
        intercept_ci=ci["intercept"] if ci else None,
    )


def _with_selection(verdict: C1Verdict, selected: str | None) -> C1Verdict:
    return replace(verdict, selected=None if selected is None else verdict.start_def == selected)


def _selected(groups: Sequence[GroupResidual]) -> str | None:
    scores = {}
    for start_def in ("a", "b"):
        residuals = [g.residual_s for g in groups
                     if g.start_def == start_def and g.evaluable and g.residual_s is not None]
        if residuals:
            scores[start_def] = math.fsum(r * r for r in residuals) / len(residuals)
    if len(scores) < 2 or scores["a"] == scores["b"]:
        return None
    return min(scores, key=scores.get)


# --------------------------------------------------------------------------- descriptive additions


@dataclass(frozen=True)
class _Base:
    """What the influence refits compare with: the (a) costs (priced without any fit, so leaving an
    endpoint out needs no repricing), the (a) verdict, the (b) part, and the within-GPU verdict
    (None when reconcile was given c)."""

    costs_a: Sequence[SessionCost]
    verdict_a: C1Verdict
    part_b: _Part
    within_gpu: C1Verdict | None


def _influence(sessions: Sequence[Session], bills: Sequence[BillRecord], rates_by_run: Mapping[str, Any],
               idle_timeout_s: float | None, c: float | Sequence[float] | StartConstants | None, opts: _Options,
               ctx: _Context, base: _Base) -> tuple[Influence, ...]:
    """Each endpoint's leave-one-endpoint-out influence on every C1 verdict [AD94].

    For each endpoint in C1's scope, judged or not, in ENDPOINT_ORDER [AD95]: its sessions and bills
    are removed, so it is out of every fold and of the judged set, and the folds (the shared ones
    and the within-GPU ones) are refitted, because its bills also shaped every other endpoint's
    constants. Then (b), (a) scored the same way, and the within-GPU check are recomputed. The arms
    that ran and the settled runs stay as they were, so an arm left with too few judged endpoints
    makes a verdict without the endpoint not evaluable (None, as the Report gives it): C1 rests on
    that endpoint."""
    with_all = {"b": base.part_b.verdict.passes, "a": base.verdict_a.passes,
                "within_gpu": base.within_gpu.passes if base.within_gpu is not None else None}
    out = []
    for total in base.part_b.endpoints:
        endpoint_id = total.endpoint_id
        others = [s for s in sessions if s.endpoint_id != endpoint_id]
        their_bills = [r for r in bills if r.endpoint_id != endpoint_id]
        fits = _definition_b(others, rates_by_run, idle_timeout_s, c, their_bills, opts, ctx.order)
        without = {
            "b": _evaluate(fits.costs, their_bills, "b", opts, ctx, fits.consts, fits.folds,
                           basis=base.part_b.verdict.basis, extras=False).verdict.passes,
            "a": _evaluate([sc for sc in base.costs_a if sc.endpoint_id != endpoint_id], their_bills, "a", opts, ctx,
                           None, basis=BASIS_AS_IS, extras=False).verdict.passes,
            "within_gpu": (_evaluate(fits.costs_within_gpu, their_bills, "b", opts, ctx, None, fits.within_gpu.folds,
                                     basis=BASIS_WITHIN_GPU, extras=False).verdict.passes
                           if base.within_gpu is not None and fits.within_gpu is not None else None),
        }
        out.append(Influence(endpoint_id, total.judged,
                             {key: {"without": without[key], "flips": without[key] != with_all[key]}
                              for key in INFLUENCE_VERDICTS}))
    return tuple(out)


def _revisions(arms_of: Mapping[str, str | None], reads: Sequence[BillRecord],
               deleted_walls: Mapping[str, float], order: _Order) -> tuple[Revision, ...]:
    """Per endpoint in scope, in ENDPOINT_ORDER [AD95], whether its settled (24 h) read revised its
    preview (2 h) read [M6]."""
    by_endpoint: dict[str, dict[tuple[float, str], list[BillRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in reads:
        if r.endpoint_id in arms_of and r.read_wall is not None:
            by_endpoint[r.endpoint_id][(r.read_wall, r.source or "")].append(r)
    return tuple(_revision(e, arms_of[e], by_endpoint.get(e, {}), deleted_walls.get(e))
                 for e in sorted(arms_of, key=order.endpoint))


def _revision(endpoint_id: str, arm: str | None, reads: Mapping[tuple[float, str], list[BillRecord]],
              deleted_wall: float | None) -> Revision:
    if deleted_wall is None:
        return Revision(endpoint_id, arm, None, None, None, None,
                        note="no confirmed deletion (deleted_walls has no entry)")
    keys = sorted(reads)
    preview = next((k for k in keys if deleted_wall + constants.BILL_SETTLE_S <= k[0]
                    < deleted_wall + constants.BILL_SETTLED_S), None)
    settled = next((k for k in keys if k[0] >= deleted_wall + constants.BILL_SETTLED_S), None)
    walls = (preview[0] if preview else None, settled[0] if settled else None)
    if preview is None or settled is None:
        missing = [name for name, key in (("preview (2 h)", preview), ("settled (24 h)", settled)) if key is None]
        return Revision(endpoint_id, arm, deleted_wall, *walls, None, note=f"no {' and no '.join(missing)} read stored")
    changed = _buckets_changed(reads[preview], reads[settled])
    return Revision(endpoint_id, arm, deleted_wall, *walls, changed > 0, changed)


def _buckets_changed(first: Sequence[BillRecord], second: Sequence[BillRecord]) -> int:
    """How many buckets differ between two reads: any amount, or present in one read only."""
    def table(records: Sequence[BillRecord]) -> dict[tuple[float, float], tuple[float, ...]]:
        out: dict[tuple[float, float], tuple[float, ...]] = {}
        for r in records:
            old = out.get((r.start, r.end), (0.0,) * 5)
            out[(r.start, r.end)] = tuple(a + b for a, b in zip(old, _amounts(r)))
        return out

    a, b = table(first), table(second)
    return sum(1 for key in set(a) | set(b) if a.get(key) != b.get(key))


def _price_scale(groups: Sequence[GroupResidual]) -> PriceScale:
    """Billed GPU USD over catalog rate x modelled seconds, on the (b) verdict's evaluable groups."""
    rows = [g for g in groups if g.evaluable and g.predicted_usd is not None and g.predicted_s is not None]
    billed = math.fsum(g.billed_usd for g in rows)
    modelled = math.fsum(g.predicted_usd for g in rows)
    return PriceScale("b", len(rows), billed, modelled, math.fsum(g.predicted_s for g in rows),
                      billed / modelled if modelled > 0 else None)


def _cold_pull_scores(part_b: _Part, sessions: Sequence[Session], fits: _BFits, rates_by_run: Mapping[str, Any],
                      idle_timeout_s: float | None) -> tuple[ColdPullScore, ...]:
    """Each (b) bucket group holding a COLD_PULL session, scored with the pull billed [AD6], every
    session of the group priced with the constants of the pull-billed cross-fit [AD145]."""
    by_session = {s.session_id: s for s in sessions}
    costs = {sc.session_id: sc for sc in fits.costs}
    out = []
    for g in part_b.groups:
        pulls = tuple(s for s in g.session_ids if costs[s].start_label == _COLD_PULL)
        if not pulls:
            continue
        consts, consts_pull = fits.consts_for(g.endpoint_id), fits.pull_consts_for(g.endpoint_id)
        plain = [costs[s] for s in g.session_ids]
        with_pull = price_sessions([by_session[s] for s in g.session_ids], rates_by_run, idle_timeout_s,
                                   START_B_PULL, consts_pull)
        predicted, predicted_pull = _sum_usd(plain), _sum_usd(with_pull)
        pull_times = [by_session[s].pull_s for s in pulls]
        notes = [why for s in g.session_ids if (why := part_b.excluded_ids.get(s))]
        if predicted_pull is None:
            notes.append("a session of the group cannot be priced with the pull billed")
        out.append(ColdPullScore(
            endpoint_id=g.endpoint_id, arm=g.arm, bucket_starts=g.bucket_starts, session_ids=g.session_ids,
            cold_pull_sessions=pulls, pull_s=None if None in pull_times else math.fsum(pull_times),
            billed_usd=g.billed_usd, predicted_usd=predicted, predicted_pull_usd=predicted_pull,
            error_frac=_error_frac(g.billed_usd, predicted), error_frac_pull=_error_frac(g.billed_usd, predicted_pull),
            crash_restart=g.crash_restart, unpriced=g.unpriced, note="; ".join(notes) or None,
            c_new_s=consts.new_process, c_new_pull_s=consts_pull.new_process))
    return tuple(out)


def _sum_usd(costs: Sequence[SessionCost]) -> float | None:
    return math.fsum(sc.usd for sc in costs) if all(sc.usd is not None for sc in costs) else None


def _error_frac(billed: float, predicted: float | None) -> float | None:
    return (billed - predicted) / billed if predicted is not None and billed > 0 else None


# --------------------------------------------------------------------------- notes


@dataclass(frozen=True)
class _Facts:
    """The v0.5 facts the notes describe beside the verdicts."""

    scope: str
    dropped: Counter
    arms: tuple[str, ...]
    influence: tuple[Influence, ...]
    revisions: tuple[Revision, ...]
    price_scale: PriceScale | None
    cold_pull: tuple[ColdPullScore, ...]
    costs_b: Sequence[SessionCost]


def _notes(every: Sequence[BillRecord], endpoints: set[str], sessions: Sequence[Session],
           costs: Sequence[SessionCost], verdicts: Sequence[C1Verdict], within_gpu: C1Verdict | None,
           facts: _Facts) -> list[str]:
    notes = _scope_notes(facts.scope, facts.dropped)
    notes.append(f"C1's evaluability counts the confirmatory arms that ran in scope: "
                 f"{', '.join(facts.arms) if facts.arms else 'none'} (PROTOCOL 7)")
    ignored = {r.endpoint_id for r in every} - endpoints
    if ignored:
        notes.append(f"bill records of {len(ignored)} endpoint(s) without sessions in scope were ignored")
    revised = sum(1 for r in every if r.revised and r.endpoint_id in endpoints)
    if revised:
        notes.append(f"{revised} bucket(s) changed between bill reads; the latest read is used")
    notes.extend(_session_notes(sessions, costs))
    for v in verdicts:
        notes.extend(_verdict_notes(v))
    if within_gpu is not None:
        notes.append(_within_gpu_note(within_gpu))
        notes.extend(_coverage_notes(facts.costs_b))
    notes.extend(_descriptive_notes(facts))
    return notes


def _scope_notes(scope: str, dropped: Counter) -> list[str]:
    notes = []
    if scope != SCOPE_ALL:
        arm = scope[len(SCOPE_ARM_PREFIX):]
        kind = "a pilot preview" if arm in constants.PILOT_ARMS else "a single-arm preview"
        notes.append(f"scope {scope}: {kind}; the confirmatory C1 is the reconcile over every confirmatory run "
                     f"(scope {SCOPE_ALL}, PROTOCOL 7)" + (f"; {arm} is a pilot arm, never judged in C1"
                                                           if arm in constants.PILOT_ARMS else ""))
    if dropped:
        counts = ", ".join(f"{arm}: {n}" for arm, n in sorted(dropped.items()))
        covered = (", ".join(constants.CONFIRMATORY_ARMS) if scope == SCOPE_ALL
                   else scope[len(SCOPE_ARM_PREFIX):])
        notes.append(f"{sum(dropped.values())} session(s) outside scope {scope} ({covered}) were left out ({counts}): "
                     "E0 and E1 never enter C1 or a fit (PROTOCOL 7)")
    return notes


def _session_notes(sessions: Sequence[Session], costs: Sequence[SessionCost]) -> list[str]:
    notes = []
    unproven = sum(len(s.unproven_warm) for s in sessions)
    if unproven:
        notes.append(f"{unproven} job(s) were kept in a session by a WARM or KEPT_ALIVE label that the identity "
                     "(and, for WARM, gap) proof could not confirm")
    kept = sum(len(s.kept_alive) for s in sessions)
    if kept:
        seconds = math.fsum(sc.kept_alive_s for sc in costs)
        notes.append(f"{kept} KEPT_ALIVE gap(s) billed in full ({seconds:.0f} s in all): the worker did not scale "
                     "down at the idle timeout, a platform finding")
    unlabelled = sum(1 for s in sessions if s.unpriced_start)
    if unlabelled:
        notes.append(f"{unlabelled} session(s) start with an UNLABELLED job and cannot be priced under either "
                     "definition: their bucket groups are left out of C1 (PROTOCOL 3.7)")
    restored = [s for s in sessions if s.start_kind != RESUMED and s.unpriced_start is None and s.jobs[0].restore]
    if restored:
        blind = sum(1 for s in restored if restore_unpriced(s))
        notes.append(f"{len(restored)} new-process start(s) show a restore in the first job's pickup identity "
                     "(FlashBoot): (b) prices them from the pickup-time re-read of the process start, never from the "
                     "cached start [AD141]" + (f"; {blind} hold no usable re-read and cannot be priced, so their "
                                               "bucket groups are left out of (b) as unpriced" if blind else ""))
    extended = [s for s in sessions if s.drain_extension_s > 0]
    if extended:
        seconds = math.fsum(s.drain_extension_s for s in extended)
        notes.append(f"{len(extended)} endpoint(s) had their last session extended past the idle timeout by teardown "
                     f"drain polls that showed the serving worker running past its due stop ({seconds:.0f} s in all; "
                     "PROTOCOL 3.7)")
    return notes


def _verdict_notes(v: C1Verdict) -> list[str]:
    """What a reader needs to weigh one verdict: what it judged, whether it is evaluable, the
    groups left out, and the cross-fit marks."""
    d = v.start_def
    scored = f"{v.endpoints_evaluated} scored"
    if v.in_sample_endpoints:
        scored += f", {len(v.in_sample_endpoints)} of them in-sample and not judged"
    role = "confirmatory" if d == CONFIRMATORY_DEFINITION else "descriptive"
    notes = [
        f"C1 ({d}, {role}): the aggregate test judges {v.judged_endpoints} of {v.endpoints_total} endpoint(s) "
        f"({scored}); per-run half (descriptive) on {v.groups_evaluable} of {v.groups_total} bucket group(s) "
        f"(only a group holding exactly one session is evaluable; {v.groups_single_session} hold one)",
        f"C1 ({d}): " + (f"evaluable; passes={v.passes}" if v.evaluable
                         else f"not evaluable ({v.not_evaluable_reason}), so passes is None"),
    ]
    if v.crash_groups:
        notes.append(f"C1 ({d}): {v.crash_groups} bucket group(s) with a crash restart left out of both halves and "
                     f"of the fit ({v.crash_sessions} session(s), {v.crash_billed_usd:.6f} USD of billed GPU time); "
                     "each is scored descriptively in crash_scores")
    if v.unpriced_groups:
        notes.append(f"C1 ({d}): {v.unpriced_groups} bucket group(s) holding a session the model cannot price left "
                     f"out of both halves and of the fit ({v.unpriced_sessions} session(s), "
                     f"{v.unpriced_billed_usd:.6f} USD of billed GPU time)")
    if v.cross_fitted:
        text = (f"C1 ({d}) is cross-fitted: each of {len(v.folds)} endpoint(s) is predicted with c fitted on the "
                "other endpoints; the pooled in-sample c is descriptive")
        if v.folds_with_fallback:
            text += (f". {v.folds_with_fallback} fold(s) took a constant from the pooled fit because the other "
                     f"endpoints held fewer than {constants.FOLD_MIN_SESSIONS} sessions of that start kind, or held "
                     f"them on fewer than {constants.FOLD_MIN_ENDPOINTS} endpoints; "
                     f"{len(v.in_sample_endpoints)} endpoint(s) with sessions of a marked kind are scored "
                     "in-sample and not judged")
        notes.append(text)
    return notes


def _within_gpu_note(v: C1Verdict) -> str:
    error = "n/a" if v.max_abs_error_frac is None else f"{100 * v.max_abs_error_frac:.2f}%"
    return (f"C1 (b) within GPU type (descriptive check of the shared constant, PROTOCOL 7): folds fitted only on "
            f"endpoints of the same GPU type judge {v.judged_endpoints} of {v.endpoints_total} endpoint(s), "
            f"max scored error {error}, passes={v.passes}")


def _coverage_notes(costs: Sequence[SessionCost]) -> list[str]:
    """[M11] The within-GPU check covers, on each GPU type, only the start kinds that ran there: on
    L40S (E4 runs FlashBoot off) that is new-process starts only, and the report says so."""
    kinds: dict[str, set[str]] = defaultdict(set)
    for sc in costs:
        if sc.gpu_type:
            kinds[sc.gpu_type].add(sc.start_kind)
    words = {NEW_PROCESS: "new-process", RESUMED: "resumed"}
    notes = []
    for gpu, present in sorted(kinds.items()):
        missing = [k for k in (NEW_PROCESS, RESUMED) if k not in present]
        if missing:
            covered = " and ".join(words[k] for k in (NEW_PROCESS, RESUMED) if k in present)
            notes.append(f"C1 (b) within GPU type: on {gpu} it covers {covered} starts only (no "
                         f"{' or '.join(words[k] for k in missing)} session ran on that type; PROTOCOL 7)")
    return notes


def _descriptive_notes(facts: _Facts) -> list[str]:
    notes = []
    scale = facts.price_scale
    if scale is not None and scale.scale is not None:
        notes.append(f"price scale (descriptive, never corrected): billed GPU USD / (catalog rate x modelled seconds) "
                     f"= {scale.scale:.4f} over {scale.groups} judged bucket group(s) of C1 (b)")
    influence = _influence_note(facts.influence)
    if influence is not None:
        notes.append(influence)
    judged = [r for r in facts.revisions if r.revised is not None]
    if facts.revisions:
        notes.append(f"revisions (descriptive): the 24 h read revised the 2 h read for "
                     f"{sum(1 for r in judged if r.revised)} of {len(judged)} endpoint(s) with both reads "
                     f"({len(facts.revisions)} in scope)")
    if facts.cold_pull:
        notes.append(f"{len(facts.cold_pull)} bucket group(s) holding a COLD_PULL session are also scored with the "
                     "pull billed (cold_pull_scores, descriptive, PROTOCOL 3.7), with constants from their own "
                     "cross-fitted fit in which each COLD_PULL session's predicted seconds include its pull; each "
                     "score shows that fit's c_new next to the plain one [AD145]")
    return notes


_INFLUENCE_NAMES = {"b": "C1 (b)", "a": "C1 (a)", "within_gpu": "the within-GPU check"}


def _influence_note(influence: Sequence[Influence]) -> str | None:
    """The influence line [AD94]: how many endpoints flip each verdict when left out, then each
    flip with its value without the endpoint, in ENDPOINT_ORDER [AD95]."""
    if not influence:
        return None
    n = len(influence)
    counts = [f"{_INFLUENCE_NAMES[key]} for {sum(1 for i in influence if i.verdicts[key]['flips'])} of {n}"
              for key in INFLUENCE_VERDICTS]
    named = []
    for i in influence:
        flipped = [f"{_INFLUENCE_NAMES[key]} passes={i.verdicts[key]['without']}" for key in INFLUENCE_VERDICTS
                   if i.verdicts[key]["flips"]]
        if flipped:
            named.append(f"without {i.endpoint}: {', '.join(flipped)}")
    judged = sum(1 for i in influence if i.judged)
    return (f"influence (descriptive): leaving out one endpoint of C1's scope at a time ({n} endpoint(s), {judged} "
            f"judged for (b)), its sessions out of every fold and of the judged set and the folds refitted, flips "
            f"{counts[0]}, {counts[1]} and {counts[2]}" + (f" ({'; '.join(named)})" if named else ""))

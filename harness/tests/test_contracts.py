"""Contract test [A6]: the fake (tests/fake_runpod.py) and the MiniPod (tests/test_driver.py)
against the documented shapes of RunPod's API, field by field.

The shapes come from the author's notes on RunPod's API documentation and from constants.py's
documented key sets; shapes only, no identifier is copied.
Every key a documented shape does not list fails the test unless an allow-list below names it
(the catalog's displayName). The fake must emit every documented key; the MiniPod, which is a small
scripted RunPod, may emit a subset of an object's keys, but never an undocumented one, and must
carry what ARCHITECTURE's "MiniPod alignment" requires.

The MiniPod checks run once its v0.5 alignment exists: ARCHITECTURE names its marker, the
attribute `date_offset_s` (every answer carries Date). Before that they skip, naming the reason.
"""

from __future__ import annotations

import email.utils
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from s2zbench import api, bodies, config, constants, payload, workerstate
from s2zbench.clock import FakeClock
from tests import fake_runpod

ROOT = Path(__file__).resolve().parents[1]
PLAN = config.load_plan(ROOT / "config" / "plan.toml")
PRIVATE = config.load_private(ROOT / "tests" / "fixtures" / "sim_private.toml")
PAYLOAD = payload.build_payload(ROOT / "handler" / "bench_handler.py")
H = fake_runpod.handler_module()
KEY = "test-only-not-a-real-key"
MGMT = "https://api.runpod.io/v2"
JOBS = "https://api.runpod.ai/v2"
POLICY = {"ttl": 3_900_000, "executionTimeout": 900_000}

# --- The documented shapes (contracts digest, "runpod-api"; shapes only) ---------------------------
LIST_KEYS = frozenset({"endpoints", "pagination"})
PAGINATION_KEYS = frozenset({"nextCursor", "hasNextPage"})
ENDPOINT_KEYS = frozenset({
    "id", "name", "type", "userId", "templateId", "image", "registry", "args", "cmd", "entrypoint", "disk",
    "env", "ports", "gpu", "workers", "scaling", "flashboot", "timeout", "dataCenterIds", "networkVolumes",
    "mounts", "createdAt", "version", "requestUrls",
})
ENDPOINT_GPU_KEYS = frozenset({"pools", "excludedTypes", "count", "minCudaVersion", "allowedCudaVersions"})
ENDPOINT_WORKERS_KEYS = frozenset({"min", "max", "idleTimeout", "initTimeout"})
ENDPOINT_SCALING_KEYS = frozenset({"type", "queueDelay"})
ENDPOINT_MOUNTS_KEYS = frozenset({"network", "global"})
REQUEST_URL_KEYS = frozenset({"run", "runSync", "status", "stream", "cancel", "retry", "purgeQueue", "health"})
CATALOG_KEYS = frozenset({"gpus"})
CATALOG_GPU_KEYS = frozenset({"id", "pool", "memory", "price"})
CATALOG_GPU_ALLOWED = frozenset({"displayName"})  # the allow-list: the catalog names each type
CATALOG_PRICE_KEYS = frozenset({"secure", "community", "serverless"})
LIMITS_KEYS = frozenset({"spendRate", "serverlessWorkers"})
SPEND_RATE_KEYS = frozenset({"limit", "current"})
WORKER_LIMIT_KEYS = frozenset({"limit"})
BALANCE_KEYS = frozenset({"balanceAmount", "billingMode"})
BILLING_MODES = frozenset({"PREPAID", "POSTPAID"})
RUN_KEYS = frozenset({"id", "status"})
JOB_STATES = frozenset({"IN_QUEUE", "IN_PROGRESS", "COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"})
BILLING_QUERY_KEYS = frozenset({"startTime", "endTime", "bucketSize", "serverlessId"})
BILLING_TOTALS_KEYS = frozenset({"totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount"})
PROBLEM_REQUIRED = frozenset({"title", "status", "detail"})
PROBLEM_KEYS = PROBLEM_REQUIRED | {"errors"}
ACCOUNT_KEYS = frozenset({"id", "email"})
JOB_ERROR_KEYS = frozenset({"error"})
HEALTH_KEYS = frozenset({"jobs", "workers"})
HEALTH_JOBS_KEYS = frozenset({"completed", "failed", "inProgress", "inQueue", "retried"})
HEALTH_WORKERS_KEYS = frozenset({"idle", "initializing", "ready", "running", "throttled", "unhealthy"})
FLASHBOOT_MODES = frozenset({"OFF", "FLASHBOOT", "PRIORITY_FLASHBOOT"})
START_CLOCK_KEYS = ("wall", "boot_s", "uptime_s")
PICKUP_IDENTITY_KEYS = ("pid", "boot_id", "proc_start_boot_s", "boot_s", "uptime_s", "wall", "mismatch")
IMF_FIXDATE = re.compile(
    r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{4} "
    r"\d{2}:\d{2}:\d{2} GMT"
)
SHA256_HEX = re.compile(r"[0-9a-f]{64}")  # proc.handler_sha256 [AD87]: the source's own hash, or null
RATELIMIT = re.compile(r'"[a-z]+";r=\d+;t=\d+(, "[a-z]+";r=\d+;t=\d+)*')
RATELIMIT_POLICY = re.compile(r'"[a-z]+";q=\d+;w=\d+(, "[a-z]+";q=\d+;w=\d+)*')


# --------------------------------------------------------------------------- shape checking


def keys_problems(obj: Any, path: str, required: frozenset[str], allowed: frozenset[str] | None = None,
                  *, exact: bool = True) -> list[str]:
    """Problems of one object's keys: not an object, a documented key missing (exact emitters, or a
    key the caller requires), or a key no documented shape and no allow-list names."""
    if not isinstance(obj, Mapping):
        return [f"{path}: not an object ({type(obj).__name__})"]
    allowed = required if allowed is None else allowed | required
    problems = [f"{path}: undocumented key {key!r}" for key in sorted(set(obj) - allowed)]
    if exact:
        problems.extend(f"{path}: missing {key!r}" for key in sorted(required - set(obj)))
    return problems


def need(obj: Mapping[str, Any], path: str, *keys: str) -> list[str]:
    return [f"{path}: missing {key!r}" for key in keys if key not in obj]


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def type_problems(obj: Mapping[str, Any], path: str, checks: Mapping[str, Any]) -> list[str]:
    """Each present field against its documented type (a predicate)."""
    return [f"{path}.{key}: {obj[key]!r} has the wrong type" for key, ok in checks.items()
            if key in obj and not ok(obj[key])]


def rfc3339(value: Any) -> bool:
    return isinstance(value, str) and workerstate.parse_started_at(value) is not None


def str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def opt(predicate):
    return lambda value: value is None or predicate(value)


def endpoint_problems(obj: Any, path: str, *, exact: bool) -> list[str]:
    """The Endpoint object (201 create and raw-env GET), nested objects included."""
    problems = keys_problems(obj, path, ENDPOINT_KEYS, exact=exact)
    if not isinstance(obj, Mapping):
        return problems
    problems += type_problems(obj, path, {
        "id": lambda v: isinstance(v, str) and v, "name": lambda v: isinstance(v, str) and v,
        "type": lambda v: v == "QUEUE", "userId": lambda v: isinstance(v, str), "templateId": opt(lambda v: isinstance(v, str)),
        "image": lambda v: isinstance(v, str) and v, "registry": opt(lambda v: isinstance(v, str)),
        "args": lambda v: isinstance(v, str), "cmd": str_list, "entrypoint": str_list, "disk": is_int,
        "env": lambda v: isinstance(v, Mapping) and all(isinstance(x, str) for x in v.values()),
        "ports": lambda v: isinstance(v, list), "flashboot": lambda v: v in FLASHBOOT_MODES, "timeout": is_int,
        "dataCenterIds": str_list, "networkVolumes": lambda v: isinstance(v, list), "createdAt": rfc3339,
        "version": is_int,
    })
    for key, documented in (("gpu", ENDPOINT_GPU_KEYS), ("workers", ENDPOINT_WORKERS_KEYS),
                            ("scaling", ENDPOINT_SCALING_KEYS), ("mounts", ENDPOINT_MOUNTS_KEYS),
                            ("requestUrls", REQUEST_URL_KEYS)):
        if key in obj:
            problems += keys_problems(obj[key], f"{path}.{key}", documented, exact=exact)
    workers = obj.get("workers")
    if isinstance(workers, Mapping):
        problems += type_problems(workers, f"{path}.workers", {
            "min": is_int, "max": is_int, "idleTimeout": is_int, "initTimeout": opt(is_int)})
    scaling = obj.get("scaling")
    if isinstance(scaling, Mapping):
        problems += type_problems(scaling, f"{path}.scaling", {"type": lambda v: v in ("QUEUE_DELAY", "REQUEST_COUNT"),
                                                               "queueDelay": is_number})
    urls = obj.get("requestUrls")
    if isinstance(urls, Mapping):
        problems += [f"{path}.requestUrls.{k}: not an https job URL" for k, v in urls.items()
                     if not (isinstance(v, str) and v.startswith(JOBS + "/"))]
    return problems


def worker_body_problems(body: Any, path: str, now: float, *, exact: bool = True,
                         running_up: bool = True) -> list[str]:
    """GET /workers: WORKERS_BODY_KEYS, WORKERS_SUMMARY_KEYS and WORKER_ROW_KEYS; the summary's
    total is the row count and each counter counts its status; a listed container clock is never
    ahead of the poll, and (running_up) a RUNNING row's is up, as a running container's is under the
    "real" rule (status_fallback lists stopped containers RUNNING on purpose)."""
    problems = keys_problems(body, path, constants.WORKERS_BODY_KEYS, exact=exact)
    if not isinstance(body, Mapping):
        return problems
    rows = body.get("workers")
    if not isinstance(rows, list):
        return problems + [f"{path}.workers: not a list"]
    summary = body.get("summary")
    problems += keys_problems(summary, f"{path}.summary", constants.WORKERS_SUMMARY_KEYS)
    if isinstance(summary, Mapping):
        if summary.get("total") != len(rows):
            problems.append(f"{path}.summary.total {summary.get('total')!r} != {len(rows)} rows")
        for status in ("running", "idle", "initializing", "throttled", "unhealthy"):
            counted = sum(1 for row in rows if isinstance(row, Mapping) and str(row.get("status")).lower() == status)
            if summary.get(status) != counted:
                problems.append(f"{path}.summary.{status} {summary.get(status)!r} != {counted}")
        known = all(isinstance(r, Mapping) and r.get("status") in constants.KNOWN_WORKER_STATUSES for r in rows)
        if known and sum(summary.get(k, 0) for k in ("running", "idle", "initializing", "throttled", "unhealthy")) != len(rows):
            problems.append(f"{path}.summary: the five counters do not sum to total")
    problems += type_problems(body, path, {"endpointVersion": opt(is_int)})
    for i, row in enumerate(rows):
        where = f"{path}.workers[{i}]"
        problems += keys_problems(row, where, constants.WORKER_ROW_KEYS)
        if not isinstance(row, Mapping):
            continue
        problems += type_problems(row, where, {
            "id": lambda v: isinstance(v, str) and v, "status": lambda v: isinstance(v, str) and v,
            "isStale": lambda v: isinstance(v, bool), "version": is_int, "gpuCount": is_int,
            "image": lambda v: isinstance(v, str), "uptimeSeconds": opt(lambda v: is_int(v) and v >= 0),
            "gpuTypeId": opt(lambda v: isinstance(v, str)), "dataCenterId": opt(lambda v: isinstance(v, str)),
            "startedAt": opt(rfc3339),
        })
        ct = workerstate.container_time(row)
        if ct is not None and ct > now + 1.0:
            problems.append(f"{where}: container time {ct} is ahead of the poll {now}")
        if running_up and row.get("status") == "RUNNING":
            if ct is None:
                problems.append(f"{where}: a RUNNING row shows no container clock")
            elif now - ct > constants.UPTIME_LAG_S:
                problems.append(f"{where}: a RUNNING row's container clock is {now - ct:.0f} s old (not up)")
    return problems


def status_body_problems(body: Any, path: str) -> list[str]:
    """/status: keys within STATUS_BODY_KEYS, with their documented types; a COMPLETED output is a
    handler output."""
    problems = keys_problems(body, path, frozenset({"id", "status"}), constants.STATUS_BODY_KEYS, exact=True)
    if not isinstance(body, Mapping):
        return problems
    problems += type_problems(body, path, {
        "id": lambda v: isinstance(v, str) and v, "status": lambda v: v in JOB_STATES, "delayTime": is_int,
        "executionTime": is_int, "workerId": lambda v: isinstance(v, str),
        "error": lambda v: isinstance(v, (str, Mapping)),
    })
    if body.get("status") == "COMPLETED":
        problems += output_problems(body.get("output"), f"{path}.output")
    return problems


def output_problems(out: Any, path: str) -> list[str]:
    """A handler output: TOP_KEYS (plus refresh_worker only on cuda_fault/cuda_oom outputs), the
    handler's PROC_KEYS and JOB_KEYS in order, constants.JOB_SCHEMA, and the v0.5 blocks' keys."""
    if not isinstance(out, Mapping):
        return [f"{path}: not an object"]
    problems = []
    top = tuple(out)
    failure = out.get("failure")
    refresh = isinstance(failure, Mapping) and failure.get("type") in H.REFRESH_WORKER_FAILURE_TYPES
    if top != H.TOP_KEYS and not (refresh and top == H.TOP_KEYS + (H.REFRESH_WORKER_KEY,)):
        problems.append(f"{path}: top-level keys {top}")
    if out.get("schema") != constants.JOB_SCHEMA:
        problems.append(f"{path}.schema {out.get('schema')!r}")
    proc, job = out.get("proc"), out.get("job")
    if not isinstance(proc, Mapping) or tuple(proc) != H.PROC_KEYS:
        problems.append(f"{path}.proc keys differ from the handler's PROC_KEYS")
    if not isinstance(job, Mapping) or tuple(job) != H.JOB_KEYS:
        problems.append(f"{path}.job keys differ from the handler's JOB_KEYS")
    start = proc.get("start_clock") if isinstance(proc, Mapping) else None
    if start is not None and (not isinstance(start, Mapping) or tuple(start) != START_CLOCK_KEYS):
        problems.append(f"{path}.proc.start_clock keys {start!r}")
    ident = job.get("pickup_identity") if isinstance(job, Mapping) else None
    if ident is not None and (not isinstance(ident, Mapping) or tuple(ident) != PICKUP_IDENTITY_KEYS):
        problems.append(f"{path}.job.pickup_identity keys {ident!r}")
    if failure is not None and (not isinstance(failure, Mapping) or tuple(failure) != H.FAILURE_KEYS):
        problems.append(f"{path}.failure keys differ from FAILURE_KEYS")
    digest = proc.get("handler_sha256") if isinstance(proc, Mapping) else None
    if digest is not None and not (isinstance(digest, str) and SHA256_HEX.fullmatch(digest)):
        problems.append(f"{path}.proc.handler_sha256 {digest!r} is not a SHA-256 (null only when not computable)")
    return problems


def billing_problems(body: Any, path: str, *, exact: bool = True) -> list[str]:
    """Billing: BILLING_BODY_KEYS; each record BILLING_RECORD_KEYS (eight); metadata
    BILLING_METADATA_KEYS (four), its query and totals with the documented keys."""
    problems = keys_problems(body, path, constants.BILLING_BODY_KEYS, exact=exact)
    if not isinstance(body, Mapping):
        return problems
    records = body.get("records")
    if not isinstance(records, list):
        return problems + [f"{path}.records: not a list"]
    for i, record in enumerate(records):
        where = f"{path}.records[{i}]"
        problems += keys_problems(record, where, constants.BILLING_RECORD_KEYS)
        if isinstance(record, Mapping):
            problems += type_problems(record, where, {
                "startTime": rfc3339, "endTime": rfc3339, "serverlessId": lambda v: isinstance(v, str) and v,
                **{key: is_number for key in BILLING_TOTALS_KEYS}})
    metadata = body.get("metadata")
    if metadata is not None or exact:
        problems += keys_problems(metadata, f"{path}.metadata", constants.BILLING_METADATA_KEYS)
        if isinstance(metadata, Mapping):
            problems += keys_problems(metadata.get("query"), f"{path}.metadata.query", BILLING_QUERY_KEYS)
            problems += keys_problems(metadata.get("totals"), f"{path}.metadata.totals", BILLING_TOTALS_KEYS)
            problems += type_problems(metadata, f"{path}.metadata", {"recordCount": is_int,
                                                                     "uniqueServerlessCount": is_int})
            if metadata.get("recordCount") != len(records):
                problems.append(f"{path}.metadata.recordCount != {len(records)}")
    return problems


def problem_json_problems(response: api.Response, path: str) -> list[str]:
    """Management errors: RFC 9457 application/problem+json {title, status, detail, errors?}."""
    problems = []
    if response.header("Content-Type") != "application/problem+json":
        problems.append(f"{path}: Content-Type {response.header('Content-Type')!r}")
    try:
        body = json.loads(response.body)
    except ValueError:
        return problems + [f"{path}: the body is not JSON"]
    problems += keys_problems(body, path, PROBLEM_REQUIRED, PROBLEM_KEYS, exact=True)
    if isinstance(body, Mapping):
        if body.get("status") != response.status:
            problems.append(f"{path}: status {body.get('status')!r} != HTTP {response.status}")
        if "errors" in body and not str_list(body["errors"]):
            problems.append(f"{path}: errors is not a list of strings")
        problems += type_problems(body, path, {"title": lambda v: isinstance(v, str) and v,
                                               "detail": lambda v: isinstance(v, str) and v})
    return problems


def job_error_problems(response: api.Response, path: str) -> list[str]:
    try:
        body = json.loads(response.body)
    except ValueError:
        return [f"{path}: the body is not JSON"]
    return keys_problems(body, path, JOB_ERROR_KEYS) + (
        [] if isinstance(body, Mapping) and isinstance(body.get("error"), str) and body["error"] else
        [f"{path}: error is not a message"])


def date_problems(response: api.Response, path: str, now: float, offset: float = 0.0) -> list[str]:
    date = response.header("Date")
    if not (isinstance(date, str) and IMF_FIXDATE.fullmatch(date)):
        return [f"{path}: Date {date!r} is not an IMF-fixdate"]
    parsed = email.utils.parsedate_to_datetime(date).timestamp()
    if abs(parsed - math.floor(now + offset)) > 1.0:
        return [f"{path}: Date {date} is not the platform time"]
    return []


def account_problems(body: Any, path: str) -> list[str]:
    """GET /v2/account: {id, email} [AD27]; id a synthetic non-empty string, email null or a
    synthetic string, never a real address."""
    problems = keys_problems(body, path, ACCOUNT_KEYS)
    if isinstance(body, Mapping):
        if not (isinstance(body.get("id"), str) and body["id"]):
            problems.append(f"{path}.id is not a non-empty string")
        email_value = body.get("email")
        if email_value is not None and not (isinstance(email_value, str) and email_value.endswith(".invalid")):
            problems.append(f"{path}.email must be null or a synthetic address")
    return problems


# --------------------------------------------------------------------------- the fake


class Fake:
    """A FakeRunPod over a FakeClock, spoken to with raw requests (the client hides shapes)."""

    def __init__(self, scenario="all_cold", seed=0):
        self.clock = FakeClock()
        self.fake = fake_runpod.FakeRunPod(self.clock, private=PRIVATE, plan=PLAN, scenario=scenario, seed=seed)
        self.answers: list[tuple[str, str, api.Response, float]] = []

    def raw(self, method, url, body=None, key=KEY):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        data = None if body is None else json.dumps(body).encode("utf-8")
        now = self.fake.platform_time()
        response = self.fake(api.Request(method, url, headers, data, 60.0))
        self.answers.append((method, url, response, now))
        return response

    def json(self, method, url, body=None):
        return json.loads(self.raw(method, url, body).body)

    def body(self, arm="E1", model="schnell"):
        run_id = config.make_run_id(arm, model, self.clock.time())
        return bodies.build_body(arm, model, PLAN, PRIVATE, PAYLOAD, run_id, self.clock.time())


def job_input(seq, kind="generate"):
    inp = {"kind": kind, "run_id": "contract-run", "job_seq": seq}
    if kind == "generate":
        idx = seq % 12
        inp.update(prompt=PLAN.global_.prompts[idx], prompt_idx=idx, seed=PLAN.global_.prompt_seed_base + idx)
    return inp


def exercise_fake(scenario="all_cold") -> tuple[Fake, dict[str, list[tuple[Any, float]]]]:
    """Drive every emitter of the fake once or more and keep each parsed body by kind."""
    sim = Fake(scenario)
    seen: dict[str, list[tuple[Any, float]]] = {}

    def keep(kind, method, url, body=None):
        now = sim.fake.platform_time()
        response = sim.raw(method, url, body)
        seen.setdefault(kind, []).append((json.loads(response.body) if response.body else None, now))
        return response

    created = keep("create", "POST", MGMT + "/serverless", sim.body())
    eid = json.loads(created.body)["id"]
    keep("get", "GET", f"{MGMT}/serverless/{eid}")
    keep("list", "GET", MGMT + "/serverless")
    keep("list", "GET", MGMT + "/serverless?limit=1")
    keep("catalog", "GET", MGMT + "/catalog/gpus")
    keep("limits", "GET", MGMT + "/account/limits")
    keep("balance", "GET", MGMT + "/billing/balance")
    keep("account", "GET", MGMT + "/account")
    for _ in range(4):
        keep("workers", "GET", f"{MGMT}/serverless/{eid}/workers")
        sim.clock.advance(225)
    jobs = []
    for seq in range(2):
        run = keep("run", "POST", f"{JOBS}/{eid}/run", {"input": job_input(seq), "policy": POLICY})
        job_id = json.loads(run.body)["id"]
        jobs.append(job_id)
        for _ in range(120):
            status = keep("status", "GET", f"{JOBS}/{eid}/status/{job_id}")
            keep("workers", "GET", f"{MGMT}/serverless/{eid}/workers")
            if json.loads(status.body)["status"] in ("COMPLETED", "FAILED", "TIMED_OUT", "CANCELLED"):
                break
            sim.clock.advance(1.0)
    timed = keep("run", "POST", f"{JOBS}/{eid}/run",
                 {"input": job_input(2), "policy": {"ttl": 3_900_000, "executionTimeout": 5_000}})
    for _ in range(60):
        status = keep("status", "GET", f"{JOBS}/{eid}/status/{json.loads(timed.body)['id']}")
        if json.loads(status.body)["status"] == "TIMED_OUT":
            break
        sim.clock.advance(1.0)
    for _ in range(12):
        keep("workers", "GET", f"{MGMT}/serverless/{eid}/workers")  # the frozen THROTTLED listing included
        sim.clock.advance(5.0)
    keep("health", "GET", f"{JOBS}/{eid}/health")
    sim.clock.advance(PLAN.global_.capacity_censor_s + 4000)
    keep("billing", "GET", f"{MGMT}/billing/serverless?bucketSize=hour&serverlessId={eid}")
    keep("billing", "GET", f"{MGMT}/billing/serverless?bucketSize=day&lastN=2")
    keep("billing", "GET", f"{MGMT}/billing/serverless?bucketSize=hour&serverlessId=no-such-endpoint")
    return sim, seen


def test_fake_endpoint_objects_have_exactly_the_documented_keys():
    sim, seen = exercise_fake()
    problems = []
    for kind in ("create", "get"):
        for body, _ in seen[kind]:
            problems += endpoint_problems(body, kind, exact=True)
    for body, _ in seen["list"]:
        problems += keys_problems(body, "list", LIST_KEYS)
        problems += keys_problems(body["pagination"], "list.pagination", PAGINATION_KEYS)
        for i, item in enumerate(body["endpoints"]):
            problems += endpoint_problems(item, f"list.endpoints[{i}]", exact=True)
    assert problems == []
    assert seen["list"][1][0]["pagination"]["hasNextPage"] is True  # limit honoured


def test_fake_platform_bodies_have_exactly_the_documented_keys():
    sim, seen = exercise_fake()
    problems = []
    for body, _ in seen["catalog"]:
        problems += keys_problems(body, "catalog", CATALOG_KEYS)
        for i, row in enumerate(body["gpus"]):
            where = f"catalog.gpus[{i}]"
            problems += keys_problems(row, where, CATALOG_GPU_KEYS, CATALOG_GPU_ALLOWED)
            problems += keys_problems(row.get("price"), f"{where}.price", CATALOG_PRICE_KEYS)
            problems += type_problems(row, where, {"id": lambda v: isinstance(v, str) and v, "memory": is_int,
                                                   "pool": opt(lambda v: isinstance(v, str))})
            price = row.get("price") or {}
            problems += type_problems(price, f"{where}.price", {k: opt(is_number) for k in CATALOG_PRICE_KEYS})
    for body, _ in seen["limits"]:
        problems += keys_problems(body, "limits", LIMITS_KEYS)
        problems += keys_problems(body["spendRate"], "limits.spendRate", SPEND_RATE_KEYS)
        problems += keys_problems(body["serverlessWorkers"], "limits.serverlessWorkers", WORKER_LIMIT_KEYS)
        problems += type_problems(body["spendRate"], "limits.spendRate", {"limit": opt(is_number),
                                                                         "current": is_number})
        problems += type_problems(body["serverlessWorkers"], "limits.serverlessWorkers", {"limit": opt(is_int)})
    for body, _ in seen["balance"]:
        problems += keys_problems(body, "balance", BALANCE_KEYS)
        problems += type_problems(body, "balance", {"balanceAmount": is_number,
                                                    "billingMode": lambda v: v in BILLING_MODES})
    for body, _ in seen["account"]:
        problems += account_problems(body, "account")
        if body.get("email") is not None:
            problems.append("account.email: the fake answers null")
    for body, _ in seen["health"]:
        problems += keys_problems(body, "health", HEALTH_KEYS)
        problems += keys_problems(body["jobs"], "health.jobs", HEALTH_JOBS_KEYS)
        problems += keys_problems(body["workers"], "health.workers", HEALTH_WORKERS_KEYS)
    paged = Fake("catalog_paginated").json("GET", MGMT + "/catalog/gpus")
    problems += keys_problems(paged, "catalog (paginated)", CATALOG_KEYS | {"pagination"})
    problems += keys_problems(paged["pagination"], "catalog.pagination", PAGINATION_KEYS)
    assert problems == []


def test_fake_worker_lists_have_the_documented_keys_and_consistent_summaries():
    problems = []
    for name in ("all_cold", "prestage_clock", "clock_on_parked", "crash_unhealthy_10", "status_fallback",
                 "capacity_cycle_parked_started", "censored_cycle_parked_started"):
        sim, seen = exercise_fake(name)
        for i, (body, now) in enumerate(seen["workers"]):
            problems += worker_body_problems(body, f"{name}.workers#{i}", now, running_up=name != "status_fallback")
        listed = {row["status"] for body, _ in seen["workers"] for row in body["workers"]}
        assert listed <= constants.KNOWN_WORKER_STATUSES, name
    assert problems == []
    _, seen = exercise_fake()
    clocks = [row for body, _ in seen["workers"] for row in body["workers"] if row["startedAt"]]
    assert {row["status"] for row in clocks} >= {"RUNNING", "THROTTLED"}  # running and frozen clocks seen
    # AD90: a startedAt with a null uptimeSeconds is a documented row (both fields are nullable), and
    # the parked_started variants list one on every parked row and on the waiting start.
    _, seen = exercise_fake("capacity_cycle_parked_started")
    started_only = [row for body, _ in seen["workers"] for row in body["workers"]
                    if row["startedAt"] and row["uptimeSeconds"] is None]
    assert {row["status"] for row in started_only} == {"IDLE", "THROTTLED", "INITIALIZING"}


def test_fake_job_bodies_have_the_documented_keys():
    sim, seen = exercise_fake()
    problems = []
    for body, _ in seen["run"]:
        problems += keys_problems(body, "run", RUN_KEYS)
        if body.get("status") != "IN_QUEUE":
            problems.append(f"run.status {body.get('status')!r}")
    statuses = set()
    for i, (body, _) in enumerate(seen["status"]):
        problems += status_body_problems(body, f"status#{i}")
        statuses.add(body["status"])
        if body["status"] == "COMPLETED" and body["output"]["proc"]["handler_sha256"] != PAYLOAD.sha256:
            problems.append(f"status#{i}: the output does not carry the payload's source hash [AD87]")
    assert problems == []
    assert statuses >= {"IN_QUEUE", "IN_PROGRESS", "COMPLETED", "TIMED_OUT"}


def test_fake_billing_bodies_have_the_documented_keys():
    sim, seen = exercise_fake("cpu_fee_charges")
    problems = []
    for i, (body, _) in enumerate(seen["billing"]):
        problems += billing_problems(body, f"billing#{i}")
        records = body["records"]
        totals = body["metadata"]["totals"]
        for key in BILLING_TOTALS_KEYS:
            if abs(totals[key] - math.fsum(r[key] for r in records)) > constants.BILLING_TOTALS_TOLERANCE_USD:
                problems.append(f"billing#{i}.metadata.totals.{key} disagrees with its records")
        for record in records:
            parts = record["gpuAmount"] + record["cpuAmount"] + record["diskAmount"] + record["feeAmount"]
            if abs(record["totalAmount"] - parts) > 1e-12:
                problems.append(f"billing#{i}: totalAmount is not the sum of its parts")
    assert problems == []
    assert seen["billing"][0][0]["records"] and seen["billing"][2][0]["records"] == []


def test_fake_errors_are_problem_json_on_management_and_error_objects_on_jobs():
    sim = Fake(fake_runpod.scenario_by_name("all_cold"))
    eid = sim.json("POST", MGMT + "/serverless", sim.body())["id"]
    problems = []
    management = [
        ("401", sim.raw("GET", MGMT + "/serverless", key=None)),
        ("404 route", sim.raw("GET", MGMT + "/nope")),
        ("404 endpoint", sim.raw("GET", MGMT + "/serverless/no-such-endpoint")),
        ("400 schema", sim.raw("POST", MGMT + "/serverless", {**sim.body(), "bogus": 1})),
        ("405", sim.raw("PUT", MGMT + "/serverless")),
        ("422 body on GET", sim.raw("GET", MGMT + "/serverless", {"x": 1})),
        ("400 bucket", sim.raw("GET", MGMT + "/billing/serverless?bucketSize=fortnight")),
        ("400 limit", sim.raw("GET", MGMT + "/serverless?limit=0")),
    ]
    for name, response in management:
        assert response.status >= 400, name
        problems += problem_json_problems(response, name)
    storm = Fake(fake_runpod.Scenario(faults=fake_runpod.Faults(storm_429=(0, 600.0, 30.0))))
    throttled = storm.raw("GET", MGMT + "/billing/balance")
    assert throttled.status == 429 and throttled.header("Retry-After") == "30"
    problems += problem_json_problems(throttled, "429")
    jobs = [
        ("job 404 endpoint", sim.raw("GET", f"{JOBS}/no-such-endpoint/health")),
        ("job 404 status", sim.raw("GET", f"{JOBS}/{eid}/status/no-such-job-u1")),
        ("job 400 policy", sim.raw("POST", f"{JOBS}/{eid}/run", {"input": job_input(0)})),
    ]
    for name, response in jobs:
        assert response.status in (400, 404), name
        problems += job_error_problems(response, name)
    assert problems == []


def test_fake_headers_ratelimit_syntax_and_dates_on_every_answer():
    """RateLimit and RateLimit-Policy on every management answer (fake only), and the Date header
    (IMF-fixdate of the platform time) on every answer of both hosts."""
    sim, _ = exercise_fake("date_offset")
    problems = []
    for method, url, response, now in sim.answers:
        where = f"{method} {url.split('/v2', 1)[1]}"
        problems += date_problems(response, where, now, offset=1.0)
        if url.startswith(MGMT) and response.status != 401:
            limit, policy = response.header("RateLimit"), response.header("RateLimit-Policy")
            if not (limit and RATELIMIT.fullmatch(limit)):
                problems.append(f"{where}: RateLimit {limit!r}")
            if not (policy and RATELIMIT_POLICY.fullmatch(policy)):
                problems.append(f"{where}: RateLimit-Policy {policy!r}")
            else:
                windows = api.parse_ratelimit_policy(policy)
                if {name: w["w"] for name, w in windows.items()} != {"minute": 60, "hour": 3600, "day": 86400}:
                    problems.append(f"{where}: windows {windows}")
        elif url.startswith(JOBS) and response.header("RateLimit") is not None:
            problems.append(f"{where}: the job API carries no management RateLimit")
    assert problems == [] and len(sim.answers) > 100


def test_the_contract_checks_catch_drift():
    """The checks themselves: an undocumented key, a missing documented key, a summary that does
    not add up and a non-IMF Date each fail (so a passing contract test means something)."""
    sim, seen = exercise_fake()
    endpoint = dict(seen["get"][0][0])
    assert endpoint_problems({**endpoint, "novelField": 1}, "x", exact=True)
    assert endpoint_problems({k: v for k, v in endpoint.items() if k != "userId"}, "x", exact=True)
    assert not endpoint_problems({k: v for k, v in endpoint.items() if k != "userId"}, "x", exact=False)
    workers, now = seen["workers"][-1]
    broken = json.loads(json.dumps(workers))
    broken["summary"]["total"] += 1
    assert worker_body_problems(broken, "x", now)
    row = dict(workers["workers"][0], startedAt="2099-01-01T00:00:00Z", uptimeSeconds=0)
    assert worker_body_problems({**workers, "workers": [row], "summary": {**workers["summary"], "total": 1}}, "x", now)
    bad = api.Response(200, {"Date": "2025-12-10T10:00:00Z"}, b"{}")
    assert date_problems(bad, "x", 0.0)
    assert account_problems({"id": "x", "email": "someone@example.com"}, "x")
    assert keys_problems({"gpus": [], "displayName": "x"}, "catalog", CATALOG_KEYS)
    output = next(body["output"] for body, _ in seen["status"] if body["status"] == "COMPLETED")
    assert output_problems(output, "x") == []
    assert output_problems({**output, "proc": {**output["proc"], "handler_sha256": None}}, "x") == []  # not computable
    for digest in ("", "A" * 64, "f" * 63, 123):
        assert output_problems({**output, "proc": {**output["proc"], "handler_sha256": digest}}, "x"), digest


# --------------------------------------------------------------------------- the MiniPod


def minipod_class():
    """tests/test_driver.py's MiniPod once it carries ARCHITECTURE's v0.5 alignment (its marker is
    the attribute date_offset_s); otherwise skip with the reason."""
    try:
        from tests.test_driver import MiniPod
    except Exception as exc:  # another group's file, possibly mid-edit
        pytest.skip(f"tests/test_driver.py did not import: {type(exc).__name__}")
    if not hasattr(MiniPod(FakeClock()), "date_offset_s"):
        pytest.skip("the MiniPod has no date_offset_s yet: its v0.5 alignment (ARCHITECTURE \"MiniPod "
                    "alignment\", driver group) has not landed")
    return MiniPod


class Mini:
    def __init__(self):
        self.clock = FakeClock()
        self.pod = minipod_class()(self.clock)
        self.answers: list[tuple[str, str, api.Response, float]] = []

    def raw(self, method, url, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Authorization": f"Bearer {KEY}"}
        now = self.clock.time()
        response = self.pod(api.Request(method, url, headers, data, 60.0))
        self.answers.append((method, url, response, now))
        return response

    def json(self, method, url, body=None):
        return json.loads(self.raw(method, url, body).body)


def body_for_minipod(clock):
    run_id = config.make_run_id("E1", "schnell", clock.time())
    return bodies.build_body("E1", "schnell", PLAN, PRIVATE, PAYLOAD, run_id, clock.time())


def test_minipod_answers_the_documented_shapes():
    """ARCHITECTURE "MiniPod alignment" [A6]: Date on every answer; problem+json management errors
    and {"error"} job errors; list endpoints with pagination honouring limit; catalog {gpus};
    billing {records, metadata} with the eight amount keys and the four metadata keys; worker rows
    per the "real" container-clock rule with a summary that sums to total; outputs with every
    PROC_KEYS and JOB_KEYS key and constants.JOB_SCHEMA; GET /v2/account {id, email}; GET returning
    type, scaling and registry as sent."""
    mini = Mini()
    sent = body_for_minipod(mini.clock)
    created = mini.raw("POST", MGMT + "/serverless", sent)
    assert created.status == 201
    obj = json.loads(created.body)
    eid = obj["id"]
    problems = endpoint_problems(obj, "minipod.create", exact=False) + need(obj, "minipod.create", "id", "name")
    got = mini.json("GET", f"{MGMT}/serverless/{eid}")
    problems += endpoint_problems(got, "minipod.get", exact=False)
    for key in ("type", "scaling"):
        if got.get(key) != sent[key]:
            problems.append(f"minipod.get.{key} is not as sent")
    if got.get("registry") not in (None, sent.get("registry")):
        problems.append("minipod.get.registry is not as sent")
    listed = mini.json("GET", MGMT + "/serverless")
    problems += keys_problems(listed, "minipod.list", LIST_KEYS)
    problems += keys_problems(listed.get("pagination"), "minipod.list.pagination", PAGINATION_KEYS, exact=False)
    for i, item in enumerate(listed.get("endpoints", [])):
        problems += endpoint_problems(item, f"minipod.list[{i}]", exact=False)
    one = mini.json("GET", MGMT + "/serverless?limit=1")
    if len(one.get("endpoints", [])) != 1:
        problems.append("minipod.list does not honour limit")
    catalog = mini.json("GET", MGMT + "/catalog/gpus")
    problems += keys_problems(catalog, "minipod.catalog", CATALOG_KEYS)
    for i, row in enumerate(catalog.get("gpus", [])):
        problems += keys_problems(row, f"minipod.catalog[{i}]", frozenset({"id"}), CATALOG_GPU_KEYS | CATALOG_GPU_ALLOWED)
        problems += keys_problems(row.get("price"), f"minipod.catalog[{i}].price", frozenset(), CATALOG_PRICE_KEYS)
    problems += keys_problems(mini.json("GET", MGMT + "/account/limits"), "minipod.limits", LIMITS_KEYS)
    problems += keys_problems(mini.json("GET", MGMT + "/billing/balance"), "minipod.balance", BALANCE_KEYS)
    account = mini.json("GET", MGMT + "/account")
    problems += account_problems(account, "minipod.account")
    run = mini.json("POST", f"{JOBS}/{eid}/run", {"input": job_input(0), "policy": POLICY})
    problems += keys_problems(run, "minipod.run", RUN_KEYS)
    statuses = set()
    for _ in range(60):
        status = mini.json("GET", f"{JOBS}/{eid}/status/{run['id']}")
        problems += status_body_problems(status, "minipod.status")
        statuses.add(status.get("status"))
        problems += worker_body_problems(mini.json("GET", f"{MGMT}/serverless/{eid}/workers"), "minipod.workers",
                                         mini.clock.time())
        if status.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            break
        mini.clock.advance(1.0)
    billing = mini.json("GET", f"{MGMT}/billing/serverless?bucketSize=hour&serverlessId={eid}")
    problems += billing_problems(billing, "minipod.billing")
    missing = mini.raw("GET", MGMT + "/serverless/no-such-endpoint")
    problems += problem_json_problems(missing, "minipod.404")
    job_missing = mini.raw("GET", f"{JOBS}/{eid}/status/no-such-job-u1")
    problems += job_error_problems(job_missing, "minipod.job404")
    for method, url, response, now in mini.answers:
        problems += date_problems(response, f"minipod {method} {url.split('/v2', 1)[1]}", now,
                                  offset=mini.pod.date_offset_s)
    assert problems == []
    assert "COMPLETED" in statuses

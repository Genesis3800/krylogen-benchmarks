"""Tests for s2zbench.driver: the process checks, the run sequence over a scripted transport and
clock.FakeClock (offline gates, preflight, create, verify, E0's hold, episodes, stop rules,
teardown and wrap-up), and the commands that share its helpers.

No network and no Keychain: the transport, the clock, the process facts, the confirmation, the
notifier and the Keychain runner are injected. Nothing here imports tests/fake_runpod.py; MiniPod
below is a small scripted RunPod written for these tests only, aligned with the documented shapes
(ARCHITECTURE "MiniPod alignment" [A6]). Every identifier is an obvious placeholder.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import datetime
import email.utils
import hashlib
import importlib.machinery
import importlib.util
import io
import itertools
import json
import math
import os
import random
import re
import signal
import stat
import subprocess
import sys
import types
import urllib.parse
import zipimport
from dataclasses import dataclass
from pathlib import Path

import pytest

from s2zbench import api, bodies, config, constants, costmodel, driver, gates, guards, payload, reconcile
from s2zbench.clock import FakeClock
from s2zbench.jsonl import read_jsonl

REPO = Path(__file__).resolve().parents[1]
ZEROS = "0" * 64
PROD_IDS = ("prod-endpoint-aaaa", "prod-endpoint-bbbb")
WORKER = "worker-aaaa"
KEY = "TEST-ONLY-not-a-real-key-0123456789abcdef"
ACCOUNT_ID = "placeholder-account-id"
MGMT_HOST, JOBS_HOST = "api.runpod.io", "api.runpod.ai"
HANDLER_SOURCE = "print('placeholder bench handler')\n"
PROTOCOL_TEXT = (
    "# Placeholder protocol for driver tests\n\n## 7. Analysis plan\n\n### Confirmatory\n\n"
    "Placeholder confirmatory rules.\n\n### Descriptive\n\nPlaceholder descriptive rules.\n"
)
HEAD_COMMIT = "0123456789abcdef0123456789abcdef01234567"
TAG_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"
BOOTSTRAP = "import sys;r=sys.argv.pop(1)"
A40_RATE = 1.22 / 3600.0
CATALOG = [
    {"id": "NVIDIA A40", "pool": "AMPERE_48", "price": {"serverless": 1.22}},
    {"id": "NVIDIA RTX A6000", "pool": "AMPERE_48", "price": {"serverless": 1.22}},
    {"id": "NVIDIA L40S", "pool": "ADA_48_PRO", "price": {"serverless": 1.90}},
]
PROMPTS = [
    "A misty pine forest at dawn", "A lighthouse on a rocky headland", "A bowl of lemons on a table",
    "Snowy mountains over a calm lake", "A stone bridge in autumn", "A brass pocket watch on a book",
    "A red sandstone canyon at noon", "A fox in a snowy meadow", "An observatory under the stars",
    "A sourdough loaf on a board", "A field of sunflowers", "A cat asleep by a rainy window",
]
PLAN_TOML = """
[global]
cap_usd = {global_cap}
poll_status_s = 1.0
poll_workers_fast_s = 5.0
poll_workers_slow_s = 30.0
poll_workers_slow_jitter_s = {jitter}
fast_window_s = 120
gap_tolerance_s = 2.0
capacity_censor_s = {censor}
max_consecutive_failures = 3
unhealthy_stop_s = 600
scale_down_stop_s = {scale_down}
projection_margin = 1.1
noop_max_s = 5
job_ttl_margin_s = 300
max_api_sleep_s = 60
teardown_drain_s = {drain}
management_floor_fraction = 0.2
prestage_s = {prestage}
bill_initializing = {bill_initializing}
prompt_seed_base = 1000
prompts = {prompts}

[gpus.A40]
pools = ["AMPERE_48"]
excluded_types = ["NVIDIA RTX A6000"]

[models.schnell]
model_id = "black-forest-labs/FLUX.1-schnell"
convention = "v2-nvidia"
min_cuda = "12.4"
timeout_ms = 900000
disk_gb = 80
needs_registry = false
start_max_s = 180
run_max_s = 25
expected_start_s = 40
expected_run_s = 10
{extra_models}
[arms.E0]
title = "Lifecycle drill"
models = {e0_models}
gpu = "A40"
flashboot = "FLASHBOOT"
idle_timeout_s = 5
cap_usd = {e0_cap}
hold_s = {hold}

[arms.E1]
title = "Tiny test arm"
models = {arm_models}
gpu = "A40"
flashboot = "FLASHBOOT"
idle_timeout_s = 5
cap_usd = {arm_cap}
gaps_s = {gaps}
warm_per_episode = {warm}
noop_jobs = {noop}
"""
E2_ARM_TOML = """
[arms.E2]
title = "Tiny confirmatory test arm"
models = {e2_models}
gpu = "A40"
flashboot = "OFF"
idle_timeout_s = 5
cap_usd = {e2_cap}
gaps_s = {gaps}
warm_per_episode = {warm}
noop_jobs = {noop}
"""
QWEN_MODEL_TOML = """
[models.qwen]
model_id = "Qwen/Qwen-Image-2512"
convention = "v3-venv"
min_cuda = "12.8"
timeout_ms = 900000
disk_gb = 80
needs_registry = false
start_max_s = 180
run_max_s = 130
expected_start_s = 40
expected_run_s = 80
"""
PRIVATE_TOML = f"""
[tos]
read_on = "{{tos}}"

[salt]
id = "salt-test0001"
value = "0123456789abcdef0123456789abcdef"

[accounts.acct1]
keychain_service = "s2zbench-test"
keychain_account = "acct1"
production_endpoint_ids = ["{PROD_IDS[0]}", "{PROD_IDS[1]}"]
docker_namespace = "example-namespace"
{{money}}
[images.schnell]
ref = "docker.io/example-namespace/example-schnell:v0.0.0@sha256:{ZEROS}"
account = "acct1"
{{extra}}
"""
MONEY_TOML = "production_reserve_usd = 5.0\nproduction_spend_usd_per_h = 1.0\n"
SECOND_ACCOUNT_TOML = f"""
[accounts.acct2]
keychain_service = "s2zbench-test"
keychain_account = "acct2"
production_endpoint_ids = ["prod-endpoint-cccc"]
docker_namespace = "example-namespace"
production_reserve_usd = 5.0
production_spend_usd_per_h = 1.0

[images.qwen]
ref = "docker.io/example-namespace/example-qwen:v0.0.0@sha256:{ZEROS}"
account = "acct2"
"""
QWEN_ON_ACCT1_TOML = f"""
[images.qwen]
ref = "docker.io/example-namespace/example-qwen:v0.0.0@sha256:{ZEROS}"
account = "acct1"
"""


def load_handler_module() -> types.ModuleType:
    """handler/bench_handler.py as an ordinary module (it imports only the standard library and
    does not start under another __name__), for its output key tuples: the MiniPod's outputs use
    them, so a change to the real schema changes the scripted outputs with it."""
    spec = importlib.util.spec_from_file_location("s2zb_test_driver_bench_handler", REPO / "handler" / "bench_handler.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = load_handler_module()


# ---------------------------------------------------------------------------------------------
# A scripted RunPod


def reply(status: int, obj=None, headers=None) -> api.Response:
    return api.Response(status, dict(headers or {}), b"" if obj is None else json.dumps(obj).encode())


def problem(status: int, title: str, detail: str, headers=None) -> api.Response:
    """A management error as RunPod sends it: RFC 9457 problem+json."""
    return api.Response(status, {"Content-Type": "application/problem+json", **(headers or {})},
                        json.dumps({"title": title, "status": status, "detail": detail}).encode())


def job_error(status: int, message: str, headers=None) -> api.Response:
    """A job-API error as RunPod sends it: {"error": message}."""
    return reply(status, {"error": message}, headers)


def iso(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class JobScript:
    queue_s: float = 20.0
    run_s: float = 10.0
    status: str = "COMPLETED"
    failure: str | None = None  # a failure type in the handler output
    error: str | None = None  # the platform's error string
    never_start: bool = False
    refresh_worker: bool = False  # keep refresh_worker in a cuda_fault / cuda_oom output
    handler_sha256: str | None = None  # another handler's hash in the output (S16)
    schema: str | None = None  # another schema in the output (S16)
    bare: bool = False  # the handler's bare output (empty proc and job blocks, kind null) for `failure` [AD87]
    null_hash: bool = False  # proc.handler_sha256 null: the source hash could not be computed [AD87]


class MiniPod:
    """Both RunPod hosts, just enough for one run: endpoints, workers, jobs, billing, the account.

    Jobs follow their JobScript by simulated time since submit. `faults` maps a route name to a
    queue of one-shot actions; `hooks` see every request first and may answer it. Every answer
    carries a Date header (date_offset_s: the platform's clock minus the client's), management
    errors are problem+json and job-API errors {"error": ...}, the endpoint list honours `limit`
    and pages with `pagination`, and a worker running a job is listed RUNNING with a container clock
    (startedAt set at container start, uptimeSeconds refreshed every 30 s): ARCHITECTURE "MiniPod
    alignment" [A6].
    """

    UPTIME_REFRESH_S = 30.0

    def __init__(self, clock: FakeClock, scripts=None) -> None:
        self.clock = clock
        self.date_offset_s = 0.0
        self.endpoints: dict[str, dict] = {}
        for i, pid in enumerate(PROD_IDS):
            self.endpoints[pid] = {"id": pid, "name": f"prod-like-name-{i}", "workers": {"min": 0, "max": 1},
                                   "env": {"PLACEHOLDER_SECRET": "placeholder-secret-value"}}
        self.scripts = dict(scripts or {})
        self.catalog = copy.deepcopy(CATALOG)  # tests may change prices before the run
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple[str, str, str, object]] = []
        self.faults: dict[str, list[str]] = {}
        self.hooks: list = []
        self.bills: list[dict] = []
        self.balance = 100.0
        self.account_id = ACCOUNT_ID
        self._ids = itertools.count(1)

    def fault(self, name: str) -> str | None:
        queue = self.faults.get(name)
        return queue.pop(0) if queue else None

    def __call__(self, request: api.Request) -> api.Response:
        parts = urllib.parse.urlsplit(request.url)
        query = dict(urllib.parse.parse_qsl(parts.query))
        body = json.loads(request.body) if request.body else None
        self.calls.append((request.method, parts.hostname, parts.path, body))
        answer = None
        for hook in list(self.hooks):
            answer = hook(self, request.method, parts.path)
            if answer is not None:
                break
        if answer is None:
            segs = parts.path.split("/")[2:]
            if parts.hostname == MGMT_HOST:
                answer = self._management(request.method, segs, query, body)
            else:
                answer = self._jobs(request.method, segs, body)
        return self._dated(answer)

    def _dated(self, answer: api.Response) -> api.Response:
        headers = dict(answer.headers)
        if "Date" not in headers:
            headers["Date"] = email.utils.formatdate(math.floor(self.clock.time() + self.date_offset_s), usegmt=True)
        return api.Response(answer.status, headers, answer.body)

    # -- management host --------------------------------------------------------------------

    def _management(self, method, segs, query, body):
        if segs == ["serverless"] and method == "GET":
            return self._list(query)
        if segs == ["serverless"] and method == "POST":
            return self._create(body)
        if len(segs) == 2 and segs[0] == "serverless":
            return self._endpoint(method, segs[1], body)
        if len(segs) == 3 and segs[0] == "serverless" and segs[2] == "workers":
            return self._workers(segs[1])
        if segs == ["billing", "serverless"]:
            return self._billing(query)
        if segs == ["billing", "balance"]:
            if self.fault("balance") == "error":
                return problem(500, "Internal Server Error", "placeholder failure")
            return reply(200, {"balanceAmount": self.balance, "billingMode": "PREPAID"})
        if segs == ["account", "limits"]:
            return reply(200, {"spendRate": {"limit": 80.0, "current": 0.0}, "serverlessWorkers": {"limit": 10}})
        if segs == ["catalog", "gpus"]:
            return reply(200, {"gpus": self.catalog})
        if segs == ["account"] and method == "GET":
            if self.fault("account") == "forbidden":
                return problem(403, "Forbidden", "the key lacks the account:read scope")
            return reply(200, {"id": self.account_id, "email": None})
        return problem(404, "Not Found", "no such route")

    def _list(self, query):
        if self.fault("list") == "error":
            return problem(500, "Internal Server Error", "placeholder failure")
        rows = [copy.deepcopy(e) for e in self.endpoints.values()]
        limit = max(1, min(1000, int(query.get("limit", 100))))
        start = int(query.get("cursor", 0))
        page = rows[start:start + limit]
        more = start + limit < len(rows)
        return reply(200, {"endpoints": page,
                           "pagination": {"nextCursor": str(start + limit) if more else None, "hasNextPage": more}})

    def _create(self, body):
        action = self.fault("create")
        if action == "lost_not_applied":
            raise TimeoutError("timed out")
        if action == "refused":
            return problem(400, "Bad Request", "placeholder refusal")
        if action == "throttled":
            return problem(429, "Too Many Requests", "slow down", {"Retry-After": "120"})
        obj = self._new_endpoint(body)
        if action == "lost_twice":
            self._new_endpoint(body)
        if action in ("lost_applied", "lost_twice"):
            raise TimeoutError("timed out")
        if action == "refused_applied":  # a 4xx although the endpoint was made [AD29]
            return problem(409, "Conflict", "placeholder conflict")
        return reply(201, obj)

    def _new_endpoint(self, body):
        endpoint_id = f"bench-endpoint-{next(self._ids):04d}"
        obj = copy.deepcopy(body)
        obj["id"] = endpoint_id
        self.endpoints[endpoint_id] = obj
        return copy.deepcopy(obj)

    def _endpoint(self, method, endpoint_id, body):
        obj = self.endpoints.get(endpoint_id)
        if obj is None:
            return problem(404, "Not Found", "endpoint not found")
        if method == "GET":
            return reply(200, obj)
        if method == "PATCH":
            if self.fault("patch") == "refused":
                return problem(403, "Forbidden", "placeholder refusal")
            obj["workers"] = {**obj["workers"], **body["workers"]}
            return reply(200, obj)
        if method == "DELETE":
            action = self.fault("delete")
            if action == "lost_not_applied":
                raise TimeoutError("timed out")
            if action == "unavailable":
                return problem(503, "Service Unavailable", "placeholder outage")
            if action == "refused":
                return problem(403, "Forbidden", "placeholder refusal")
            del self.endpoints[endpoint_id]
            if action == "lost_applied":
                raise TimeoutError("timed out")
            return reply(204)
        return problem(405, "Method Not Allowed", "placeholder")

    def _container_start(self, endpoint_id) -> float | None:
        jobs = [j for j in self.jobs.values() if j["eid"] == endpoint_id]
        if not jobs:
            return None
        first = min(jobs, key=lambda j: j["seq"])
        return math.floor(first["submit"] + first["script"].queue_s - 16.0)

    def _workers(self, endpoint_id):
        if endpoint_id not in self.endpoints:
            return problem(404, "Not Found", "endpoint not found")
        if self.fault("workers") == "429":
            return problem(429, "Too Many Requests", "slow down", {"Retry-After": "120"})
        busy = any(job["eid"] == endpoint_id and self._phase(job) == "IN_PROGRESS" for job in self.jobs.values())
        rows = []
        if busy:
            started = self._container_start(endpoint_id)
            uptime = (self.clock.time() - started) // self.UPTIME_REFRESH_S * self.UPTIME_REFRESH_S
            rows.append(worker_row(status="RUNNING", startedAt=iso(started), uptimeSeconds=max(0, int(uptime))))
        return workers_reply(*rows)

    def _billing(self, query):
        eid = query.get("serverlessId")
        if self.fault("billing") == "foreign":  # a record of another endpoint: the client's A2 check refuses it
            records = [self._record({"serverlessId": "another-endpoint-0000", "totalAmount": 0.01})]
        else:
            records = [self._record(r) for r in self.bills if eid is None or r.get("serverlessId") == eid]
        return reply(200, billing_body(records, query))

    @staticmethod
    def _record(record):
        full = {"startTime": None, "endTime": None, "serverlessId": None, "totalAmount": 0.0, "gpuAmount": 0.0,
                "cpuAmount": 0.0, "diskAmount": 0.0, "feeAmount": 0.0}
        full.update(record)
        if "gpuAmount" not in record:
            full["gpuAmount"] = full["totalAmount"]
        return full

    # -- job host ---------------------------------------------------------------------------

    def _jobs(self, method, segs, body):
        endpoint_id = segs[0]
        if endpoint_id not in self.endpoints:
            return job_error(404, "endpoint not found")
        if segs[1:] == ["run"] and method == "POST":
            action = self.fault("run")
            if action == "refused":
                return job_error(400, "placeholder refusal")
            if action == "throttled":
                return job_error(429, "Too Many Requests", {"Retry-After": "120"})
            if action == "lost_not_applied":
                raise TimeoutError("timed out")
            job_id = f"job-{next(self._ids):04d}-u1"
            seq = body["input"]["job_seq"]
            self.jobs[job_id] = {"eid": endpoint_id, "seq": seq, "submit": self.clock.time(), "input": body["input"],
                                 "policy": body["policy"], "cancelled": None, "script": self.scripts.get(seq, JobScript())}
            if action == "lost_applied":
                raise TimeoutError("timed out")
            return reply(200, {"id": job_id, "status": "IN_QUEUE"})
        job = self.jobs.get(segs[2]) if len(segs) == 3 else None
        if job is None:
            return job_error(404, "job not found")
        if segs[1] == "status":
            return reply(200, self._status_body(segs[2], job))
        if segs[1] == "cancel" and method == "POST":
            if self.fault("cancel") == "error":
                return job_error(500, "placeholder failure")
            if job["cancelled"] is None and self._phase(job) not in ("COMPLETED", "FAILED", "TIMED_OUT"):
                job["cancelled"] = self.clock.time()
            return reply(200, {"id": segs[2], "status": "CANCELLED"})
        return job_error(404, "no such route")

    def _phase(self, job) -> str:
        script, t = job["script"], self.clock.time() - job["submit"]
        if job["cancelled"] is not None:
            return "CANCELLED"
        if script.never_start or t < script.queue_s:
            return "IN_QUEUE"
        if t < script.queue_s + script.run_s:
            return "IN_PROGRESS"
        return script.status

    def _status_body(self, job_id, job) -> dict:
        script, phase = job["script"], self._phase(job)
        body = {"id": job_id, "status": phase}
        if phase == "CANCELLED":
            body["delayTime"] = int((job["cancelled"] - job["submit"]) * 1000)
        elif phase == "IN_PROGRESS":
            body.update(delayTime=int(script.queue_s * 1000), workerId=WORKER)
        elif phase != "IN_QUEUE":
            body.update(delayTime=int(script.queue_s * 1000), executionTime=int(script.run_s * 1000), workerId=WORKER)
            if phase == "COMPLETED":
                body["output"] = self._output(job)
            if script.error:
                body["error"] = script.error
        return body

    def _handler_sha256(self, job) -> str:
        env = self.endpoints.get(job["eid"], {}).get("env", {})
        try:
            return hashlib.sha256(payload.decode_payload(env["BENCH_HANDLER_B64"])).hexdigest()
        except (KeyError, ValueError):
            return ZEROS

    def _output(self, job) -> dict:
        """A handler output in the handler's own shape (H's key tuples, constants.JOB_SCHEMA)."""
        script = job["script"]
        first = min((j for j in self.jobs.values() if j["eid"] == job["eid"]), key=lambda j: j["seq"])
        proc_start = first["submit"] + first["script"].queue_s - 15.0
        pickup = job["submit"] + script.queue_s
        served = job["seq"] - first["seq"]
        generate = job["input"]["kind"] == "generate"
        source_hash = None if script.null_hash else (script.handler_sha256 or self._handler_sha256(job))
        if script.bare:
            # The bare shape of the handler's not_ready output and handler_bug fallback: empty blocks,
            # except the source's own hash (null only when it cannot be computed) and the pickup [AD87].
            proc, jobblk = H.empty_proc(), H.empty_job()
            proc["handler_sha256"] = source_hash
            jobblk["pickup_wall"] = pickup
            failure = dict.fromkeys(H.FAILURE_KEYS)
            failure.update(type=script.failure, stage="startup" if script.failure == "not_ready" else "handle")
            return {"schema": script.schema or constants.JOB_SCHEMA, "kind": None, "proc": proc, "startup": None,
                    "job": jobblk, "failure": failure}
        proc = H.empty_proc()
        proc.update(proc_uuid="proc-aaaa", pid=1, boot_id="boot-aaaa", worker_id=WORKER, proc_start_wall=proc_start,
                    proc_start_boot_s=100.0, pid1_start_boot_s=99.0, pid1_cmdline=["placeholder"], euid=0,
                    fs_root="overlay", fs_weights="overlay", gpu_name="NVIDIA A40", gpu_uuid_hash="0123456789abcdef",
                    gpu_total_mem_gib=44.4, python="3.10.12", torch="2.5.0", cuda="12.4", runpod_sdk="1.11.0",
                    diffusers="0.31.0", model_id="black-forest-labs/FLUX.1-schnell", model_kind="text",
                    output_size=[1904, 1088], handler_sha256=source_hash,
                    start_clock=dict(zip(H.START_CLOCK_KEYS, (proc_start, 100.0, 100.0))))
        jobblk = H.empty_job()
        jobblk.update(jobs_served_before=served, job_seq=job["seq"], pickup_wall=pickup,
                      process_age_s=pickup - proc_start, since_prev_job_end_s=None if served == 0 else 1.0,
                      prompt_idx=job["input"].get("prompt_idx"), seed=job["input"].get("seed"),
                      generate_s=script.run_s - 1.0 if generate else 0.0, classify_s=0.5 if generate else 0.0,
                      encode_s=0.4 if generate else 0.0, first_inference=served == 0, peak_reserved_gib=30.0,
                      png_sha256=ZEROS, png_bytes=1000, verdict="passed", score=0.01, end_wall=pickup + script.run_s,
                      pickup_identity=dict(zip(H.PICKUP_IDENTITY_KEYS,
                                               (1, "boot-aaaa", 100.0, 100.0 + pickup - proc_start,
                                                100.0 + pickup - proc_start, pickup, []))))
        failure = None
        if script.failure:
            failure = dict(zip(H.FAILURE_KEYS, (script.failure, "job", "RuntimeError", "placeholder", "proc-aaaa",
                                                served, pickup, pickup + script.run_s, WORKER)))
        output = {"schema": script.schema or constants.JOB_SCHEMA, "kind": job["input"]["kind"], "proc": proc,
                  "startup": None, "job": jobblk, "failure": failure}
        if served == 0:
            t, phases = proc_start + 0.5, []
            for name in H.PHASE_ORDER:
                dur = 0.0 if name == "ready" else 1.0
                phases.append({"name": name, "start_wall": t, "end_wall": t + dur, "dur_s": dur})
                t += dur
            output["startup"] = {"t0": {"wall": proc_start + 0.4, "mono": 10.0, "boot": 100.4}, "phases": phases,
                                 "residency": {"files": 1, "bytes": 100, "resident_bytes": 50, "fraction": 0.5,
                                               "classifier_fraction": 0.5, "valid": True, "reason": None,
                                               "errors": [], "owner_uids": [0]}}
        if script.refresh_worker and script.failure in H.REFRESH_WORKER_FAILURE_TYPES:
            output[H.REFRESH_WORKER_KEY] = True
        return output

    # -- for assertions -----------------------------------------------------------------------

    def requests(self, method=None, path_part=None):
        return [c for c in self.calls if (method is None or c[0] == method) and (path_part is None or path_part in c[2])]


def worker_row(**fields) -> dict:
    """A /workers row with every documented key (constants.WORKER_ROW_KEYS)."""
    row = {"id": WORKER, "status": "RUNNING", "isStale": False, "version": 1, "gpuCount": 1,
           "image": "placeholder-image", "uptimeSeconds": None, "gpuTypeId": "NVIDIA A40",
           "dataCenterId": "XX-0", "startedAt": None}
    row.update(fields)
    return row


def summary_of(rows) -> dict:
    counts = {name: 0 for name in ("running", "idle", "initializing", "throttled", "unhealthy")}
    for row in rows:
        status = str(row.get("status", "")).lower()
        if status in counts:
            counts[status] += 1
    return {**counts, "total": len(rows)}


def workers_reply(*rows) -> api.Response:
    """A /workers answer listing these rows (each completed with the documented row keys)."""
    full = [worker_row(**row) for row in rows]
    return reply(200, {"endpointVersion": 1, "summary": summary_of(full), "workers": full})


def billing_body(records, query) -> dict:
    amounts = ("totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount")
    eid = query.get("serverlessId")
    return {"records": records, "metadata": {
        "query": {"startTime": query.get("startTime"), "endTime": query.get("endTime"),
                  "bucketSize": query.get("bucketSize"), "serverlessId": eid},
        "recordCount": len(records),
        "uniqueServerlessCount": len({r["serverlessId"] for r in records}),
        "totals": {key: round(sum(r[key] for r in records), 10) for key in amounts},
    }}


def up_clock(pod: MiniPod, age_s: float = 5.0) -> dict:
    """startedAt and uptimeSeconds of a container that is up: its clock reads `age_s` ago."""
    started = math.floor(pod.clock.time() - 300.0)
    return {"startedAt": iso(started), "uptimeSeconds": int(pod.clock.time() - age_s - started)}


# ---------------------------------------------------------------------------------------------
# A bench in a temporary repository root


def stock_path_hook():
    return importlib.machinery.FileFinder.path_hook((importlib.machinery.SourceFileLoader, [".py"]))


def fake_module(name: str, origin: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, origin=origin)
    return module


DEFAULTS = dict(gaps="[60]", warm=1, noop=0, censor=2700, arm_cap=0.5, global_cap=30.0, drain=120, scale_down=300,
                hold=600, e0_cap=1.0, prestage=60, jitter=10.0, bill_initializing=True, e2_cap=0.5)

# A stand-in for CPython 3.10 in plan's 3.10 gate [H5]: it reports version 3.10, and its compile step
# fails only while a file named fail-compile lies next to it. No external command (the gate runs it
# with an empty environment).
PY310_SCRIPT = """#!/bin/sh
case "$4" in
  *version_info*) echo "(3, 10)"; exit 0 ;;
esac
if [ -f "${0%/*}/fail-compile" ]; then
  echo '  File "/placeholder/bench_handler.py", line 3' >&2
  echo 'SyntaxError: invalid syntax' >&2
  exit 1
fi
exit 0
"""


class FakeGit:
    """The hardened git `plan` runs (gates.run_git's runner), answering from the bench's files.

    HEAD is HEAD_COMMIT, whose tree is the bench's current files [AD132]; `dirty` is the porcelain
    status; with `tag` set, refs/tags/protocol-v1.0
    is that commit, an ancestor of HEAD whose tree is the bench's current files (so the frozen
    PROTOCOL.md and code are the working ones)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dirty = ""
        self.tag: str | None = None
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        args = list(cmd[3 + len(gates._GIT_OPTIONS):])
        self.calls.append(args)

        def answer(out=b"", code=0, err=b""):
            return subprocess.CompletedProcess(cmd, code, stdout=out if isinstance(out, bytes) else out.encode(),
                                               stderr=err)

        if args == ["rev-parse", "--verify", "HEAD^{commit}"]:
            return answer(HEAD_COMMIT + "\n")
        if args[:1] == ["status"]:
            return answer(self.dirty)
        if args[:2] == ["rev-parse", "--verify"] and args[2].startswith("refs/tags/"):
            return answer(self.tag + "\n") if self.tag else answer(code=128, err=b"fatal: placeholder: no such ref")
        if args[:2] == ["merge-base", "--is-ancestor"]:
            return answer()
        if args[:4] == ["ls-tree", "-r", "-z", "--full-tree"]:  # HEAD's tree: the bench's current files [AD132]
            rows = []
            for path in sorted(p for p in self.root.rglob("*") if p.is_file()):
                rel = path.relative_to(self.root)
                if rel.parts[0] in (".git", "data", "private"):
                    continue
                mode = "100755" if os.access(path, os.X_OK) else "100644"
                rows.append(f"{mode} blob {gates.git_blob_id(path.read_bytes())}\t{rel.as_posix()}\0")
            return answer("".join(rows))
        if args[:3] == ["ls-tree", "-r", "--name-only"]:
            tracked = [p.relative_to(self.root) for p in self.root.rglob("*") if p.is_file()]
            files = sorted(rel.as_posix() for rel in tracked if rel.parts[0] not in (".git", "data", "private"))
            return answer("".join(f"{name}\n" for name in files))
        if args[:1] == ["show"]:
            _rev, path = args[1].split(":", 1)
            return answer((self.root / path).read_bytes())
        return answer(code=1, err=b"fatal: placeholder: unexpected git call")


class Bench:
    """A temporary repository root (launcher, package stub, handler, PROTOCOL.md, .git, configs,
    data/) with facts that pass every process check, a MiniPod, a FakeClock, a Keychain runner that
    returns a placeholder key, a recording confirmation and notifier, and (seed_e0) an earlier E0
    run that opened the arm gates: completed, its endpoint proven deleted 3 h ago, and a stored
    bill read 2 h after the deletion, so the preview gate is open."""

    def __init__(self, tmp_path: Path, *, scripts=None, tos="2025-01-01", models=("schnell",), e2_models=None,
                 qwen_on_acct1=False, money=True, seed_e0=True, frozen=True, **plan) -> None:
        self.tmp = tmp_path
        self.root = tmp_path / "root"
        self.models = tuple(models)
        self.e2_models = tuple(e2_models) if e2_models else None
        self.qwen_on_acct1 = qwen_on_acct1
        for folder in ("handler", "config", "private", "data", "bin", "s2zbench", ".git"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        (self.root / "handler" / "bench_handler.py").write_text(HANDLER_SOURCE)
        (self.root / "s2zbench" / "__init__.py").write_text("# placeholder package\n")
        (self.root / "PROTOCOL.md").write_text(PROTOCOL_TEXT)
        (self.root / ".git" / "HEAD").write_text(HEAD_COMMIT + "\n")
        (self.root / "config" / "private.example.toml").write_text((REPO / "config" / "private.example.toml").read_text())
        framework = tmp_path / "framework" / "Versions" / "3.12"
        self.py = framework / "bin" / "python3.12"
        self.py.parent.mkdir(parents=True)
        self.py.write_text("")
        self.py.chmod(0o755)
        stdlib = framework / "lib" / "python3.12"
        stdlib.mkdir(parents=True)
        launcher = self.root / "bin" / "s2zb"
        launcher.write_text(f"#!/bin/sh\nPY='{self.py}'\nBOOTSTRAP='{BOOTSTRAP}'\n")
        launcher.chmod(0o755)
        self.py310 = tmp_path / "py310" / "python3.10"
        self.py310.parent.mkdir()
        self.py310.write_text(PY310_SCRIPT)
        self.py310.chmod(0o755)
        self.git = FakeGit(self.root)
        self.facts = gates.ProcessFacts(
            flags=types.SimpleNamespace(isolated=1, no_site=1, ignore_environment=1, safe_path=True),
            modules={"__main__": types.ModuleType("__main__"), "sys": sys,
                     "json": fake_module("json", str(stdlib / "json" / "__init__.py")),
                     "s2zbench": fake_module("s2zbench", str(self.root / "s2zbench" / "__init__.py")),
                     "s2zbench.driver": fake_module("s2zbench.driver", str(self.root / "s2zbench" / "driver.py"))},
            environ={"HOME": "/Users/placeholder", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "TERM": "dumb"},
            executable=str(self.py),
            orig_argv=[str(self.py), "-I", "-S", "-c", BOOTSTRAP, str(self.root), "run"],
            meta_path=[importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter,
                       importlib.machinery.PathFinder],
            path_hooks=[zipimport.zipimporter, stock_path_hook()],
            sys_path=[str(stdlib.parent / "python312.zip"), str(stdlib), str(stdlib / "lib-dynload")],
            root=self.root, stdlib_dirs=(str(stdlib), str(stdlib / "lib-dynload")), launcher=launcher,
        )
        self.settings = {**DEFAULTS, **plan}
        self.write_plan()
        if self.qwen_on_acct1:
            extra = QWEN_ON_ACCT1_TOML
        elif "qwen" in self.models + (self.e2_models or ()):
            extra = SECOND_ACCOUNT_TOML
        else:
            extra = ""
        (self.root / "private" / "private.toml").write_text(
            PRIVATE_TOML.replace("{tos}", tos).replace("{money}", MONEY_TOML if money else "").replace("{extra}", extra))
        self.paths = driver.Paths(root=self.root, data=self.root / "data", plan=self.root / "config" / "plan.toml",
                                  private=self.root / "private" / "private.toml")
        if frozen:
            self.paths.protocol_sha256.write_text(hashlib.sha256(PROTOCOL_TEXT.encode()).hexdigest() + "\n")
        self.clock = FakeClock()
        self.pod = MiniPod(self.clock, scripts)
        self.out, self.err = io.StringIO(), io.StringIO()
        self.key_reads: list[list[str]] = []
        self.transports_built = 0
        self.prompts: list[gates.ConfirmPrompt] = []
        self.on_confirm = None
        self.notes: list[tuple[str, dict]] = []
        self.awake_calls = 0
        self.seeds: list[str] = []
        self.last_run_id: str | None = None
        if seed_e0:
            self.seed_run("E0")

    # -- files ------------------------------------------------------------------------------

    def write_plan(self, **changes) -> None:
        self.settings.update(changes)
        s = self.settings
        qwen = "qwen" in self.models + (self.e2_models or ())
        e0_models = ["schnell"] + (["qwen"] if qwen and not self.qwen_on_acct1 else [])
        text = PLAN_TOML.format(
            global_cap=s["global_cap"], jitter=s["jitter"], censor=s["censor"], scale_down=s["scale_down"],
            drain=s["drain"], prestage=s["prestage"], bill_initializing=str(bool(s["bill_initializing"])).lower(),
            prompts=json.dumps(PROMPTS), extra_models=QWEN_MODEL_TOML if qwen else "", e0_models=json.dumps(e0_models),
            e0_cap=s["e0_cap"], hold=s["hold"], arm_models=json.dumps(list(self.models)), arm_cap=s["arm_cap"],
            gaps=s["gaps"], warm=s["warm"], noop=s["noop"])
        if self.e2_models:
            text += E2_ARM_TOML.format(e2_models=json.dumps(list(self.e2_models)), e2_cap=s["e2_cap"], gaps=s["gaps"],
                                       warm=s["warm"], noop=s["noop"])
        (self.root / "config" / "plan.toml").write_text(text)

    def store_read(self, run_id: str, endpoint_id: str, read_wall: float, records=(), account="acct1",
                   record: bool = True) -> Path:
        """A stored bill read as `bills` writes it (driver.store_bill), for the preview gate. With
        `record` (the default) the ledger gets the bill as `bills` records a counted read
        (Ledger.record_bill, unsettled): an empty read of a run with a COMPLETED job is stored only.
        A stored counted read the ledger lacks makes plan, preflight and run refuse [AD135]."""
        full = [MiniPod._record({"serverlessId": endpoint_id, **r}) for r in records]
        text = json.dumps(billing_body(full, {"bucketSize": "hour", "serverlessId": endpoint_id}))
        read = api.BillingRead(records=full, raw_text=text, sha256=hashlib.sha256(text.encode()).hexdigest(),
                               query={"bucketSize": "hour", "serverlessId": endpoint_id})
        path = driver.store_bill(self.paths, account, run_id, 0, endpoint_id, read, read_wall)
        if record and (full or not driver.any_completed(driver.run_events(self.paths, run_id))):
            with guards.Ledger.transaction(self.paths.ledger) as ledger:
                if ledger.get_run(run_id) is not None:
                    ledger.record_bill(run_id, read_wall=read_wall, amounts=driver._bill_amounts(full, []),
                                       floor_usd=0.0, settled=False)
        return path

    def seed_run(self, arm: str, model: str = "schnell", *, account: str = "acct1", status: str = "completed",
                 deleted_ago: float = 3 * 3600.0, read: bool = True, settled: bool = False, observed: float = 0.02,
                 run_start: dict | None = None) -> str:
        """An earlier run written as the driver leaves it: a state file with its endpoint proven
        deleted (delete_404_relist), a ledger record finalised by its wrap-up, optionally a stored
        bill read 2 h after the deletion (the preview gate), a settled ledger bill (the E2-E4 arm
        gates) and a run_start event (the pilot-repeat check)."""
        n = len(self.seeds) + 1
        deleted_wall = self.clock.time() - deleted_ago - n
        t0 = deleted_wall - 600.0
        run_id = config.make_run_id(arm, model, t0)
        endpoint_id = f"seed-endpoint-{n:04d}"
        state = guards.RunState(
            run_id=run_id, arm=arm, model=model, account_label=account,
            created=[{"endpoint_id": endpoint_id, "name": bodies.endpoint_name(arm, model, t0, run_id),
                      "created_wall": t0 + 5.0}],
            deleted=[{"endpoint_id": endpoint_id, "deleted_wall": deleted_wall, "proof": "delete_404_relist"}],
            delete_sent=[{"endpoint_id": endpoint_id, "t_wall": deleted_wall - 10.0, "answered_status": 204}],
            status=status)
        state.save(self.paths.state_file(run_id))
        with guards.Ledger.transaction(self.paths.ledger) as ledger:
            ledger.add_run(run_id, arm, model, account, f"{n:012x}", 0.05, worst_rate_usd_s=A40_RATE,
                           drain_reserve_usd=0.04, observed_wall=deleted_wall, status=status)
            ledger.update_run(run_id, observed_worst_usd=observed, observed_final=True)
            if settled:
                ledger.record_bill(run_id, read_wall=deleted_wall + constants.BILL_SETTLED_S + 60.0,
                                   amounts=guards.BillAmounts(0.01, 0.01, 0.0, 0.0, 0.0), floor_usd=0.0, settled=True)
        if read:
            self.store_read(run_id, endpoint_id, deleted_wall + constants.BILL_SETTLE_S + 60.0, account=account)
        if run_start is not None:
            events = driver.EventLog(self.paths.events(run_id), run_id, self.clock)
            events.emit("run_start", arm=arm, model=model, account_label=account, **run_start)
        self.seeds.append(run_id)
        return run_id

    # -- the process --------------------------------------------------------------------------

    def keychain(self, cmd, **kwargs):
        self.key_reads.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=KEY + "\n", stderr="")

    def transport(self):
        self.transports_built += 1
        return self.pod

    def confirm(self, prompt: gates.ConfirmPrompt) -> None:
        self.prompts.append(prompt)
        if self.on_confirm is not None:
            self.on_confirm(prompt)

    def notify(self, event, **fields) -> bool:
        self.notes.append((event, fields))
        return True

    @contextlib.contextmanager
    def keep_awake(self):
        self.awake_calls += 1
        yield

    def runtime(self, **overrides) -> driver.Runtime:
        values = dict(keychain_runner=self.keychain, transport_factory=self.transport, clock=self.clock,
                      keep_awake=self.keep_awake, install_signals=False, root=self.root, out=self.out, err=self.err,
                      confirm=self.confirm, process_facts=lambda: self.facts, notifier=self.notify,
                      git_runner=self.git, python310=str(self.py310))
        values.update(overrides)
        return driver.Runtime(**values)

    def main(self, *argv, **overrides) -> int:
        return driver.main(list(argv), self.runtime(**overrides))

    # -- approvals and runs -------------------------------------------------------------------

    def plan(self) -> config.Plan:
        return config.load_plan(self.paths.plan)

    def private(self) -> config.Private:
        return config.load_private(self.paths.private, self.plan())

    def document(self, arm="E1", model="schnell", *, attempt=None, freeze=None, cannot_run=()) -> dict:
        """The approval document `plan` would store for the next attempt (ARCHITECTURE "Approval document")."""
        if attempt is None:
            attempt = guards.Ledger.load(self.paths.ledger).next_attempt(arm, model)
        return config.approval_document(
            self.plan(), arm, model, self.private(), protocol_sha256=driver.file_sha256(self.paths.protocol),
            handler_sha256=payload.build_payload(self.paths.handler).sha256, attempt=attempt,
            code_sha256=gates.code_fingerprint(self.root).sha256, commit=HEAD_COMMIT, freeze=freeze,
            cannot_run=cannot_run)

    def approve(self, arm="E1", model="schnell", **kwargs) -> str:
        doc = self.document(arm, model, **kwargs)
        config.save_approval(self.paths.state, doc)
        return config.approval_token_of(doc)

    def _run_ids_on_disk(self) -> set[str]:
        runs = self.paths.state / "runs"
        if not runs.is_dir():
            return set()
        return {p.stem for p in runs.glob("*.json")} | {p.stem for p in (runs / "closed").glob("*.json")}

    def write_standing(self, *, starts_in=-60.0, ends_in=86400.0, arms=("E1",), cap_usd=30.0) -> str:
        """config/standing-approval.toml around the bench's clock [AD162]; returns its SHA-256."""
        now = self.clock.time()
        self.paths.standing.write_text(
            f'[standing]\napproved_at = "{driver.clockmod.utc_iso(now + starts_in)[:19]}Z"\n'
            f'expires_at = "{driver.clockmod.utc_iso(now + ends_in)[:19]}Z"\narms = {json.dumps(list(arms))}\n'
            f'cap_usd = {cap_usd}\noperator = "a test"\n')
        return hashlib.sha256(self.paths.standing.read_bytes()).hexdigest()

    def run(self, arm="E1", model="schnell", *, token=None, standing=False, **overrides) -> int:
        token = token if token is not None else self.approve(arm, model)
        before = self._run_ids_on_disk()
        code = self.main("run", "--arm", arm, "--model", model, "--approve", token,
                         *(["--standing"] if standing else []), **overrides)
        new = sorted(self._run_ids_on_disk() - before)
        if new:
            (self.last_run_id,) = new
        return code

    def run_id(self) -> str:
        assert self.last_run_id is not None, "no run was started"
        return self.last_run_id

    def state(self, run_id=None) -> guards.RunState:
        return guards.RunState.load(self.paths.state_file(run_id or self.run_id()))

    def events(self, run_id=None) -> list[dict]:
        return list(read_jsonl(self.paths.events(run_id or self.run_id())))

    def ledger_run(self, run_id=None) -> dict:
        return guards.Ledger.load(self.paths.ledger).get_run(run_id or self.run_id())

    def ledger(self) -> guards.Ledger:
        return guards.Ledger.load(self.paths.ledger)


def types_of(events, skip=("status", "workers")):
    return [e["type"] for e in events if e["type"] not in skip]


def only(events, kind):
    return [e for e in events if e["type"] == kind]


def deviations(events, kind) -> list[dict]:
    return [d for d in only(events, "deviation") if d["kind"] == kind]


def failure_types(events) -> list[str | None]:
    return [(d["failure"] or {}).get("type") for d in only(events, "job_done")]


def steps_of(teardown: dict) -> list[tuple]:
    """A teardown event's steps without their times: (step, http_status, ok)."""
    return [(s["step"], s["http_status"], s["ok"]) for s in teardown["steps"]]


def run_polls(events) -> list[dict]:
    return [w for w in only(events, "workers") if w["phase"] == constants.POLL_PHASE_RUN]


def drain_polls(events) -> list[dict]:
    return [w for w in only(events, "workers") if w["phase"] == constants.POLL_PHASE_DRAIN]


def set_price(bench: Bench, type_id: str, usd_per_hour: float | None) -> None:
    (row,) = [r for r in bench.pod.catalog if r["id"] == type_id]
    row["price"] = {"serverless": usd_per_hour}


def tiny_run_projection(bench: Bench, arm="E1", rate=A40_RATE, model="schnell") -> tuple[float, float]:
    """(projected worst case, teardown-drain reserve) in USD of the bench's arm and model at `rate`,
    with the pre-stage term while bill_initializing is true [AD15]."""
    plan = bench.plan()
    g = plan.global_
    prestage = g.prestage_s if g.bill_initializing else 0.0
    projection = costmodel.projected_run(config.schedule(arm, plan), plan.models[model], 5, rate, 1.1, 5,
                                         prestage_s=prestage, workers_max=1)
    return projection.usd, g.teardown_drain_s * rate



# ---------------------------------------------------------------------------------------------
# Run step 1: the process checks [H4, AD23]


def test_the_bench_process_passes_every_process_check(tmp_path):
    bench = Bench(tmp_path)
    assert gates.process_problems(bench.facts) == []
    assert driver.check_process(bench.runtime(), "run") == []


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"flags": types.SimpleNamespace(isolated=1, no_site=0, ignore_environment=1, safe_path=True)}, "no_site"),
        ({"flags": types.SimpleNamespace(isolated=1, no_site=1, ignore_environment=0, safe_path=True)},
         "ignore_environment"),
        ("numpy", "numpy.linalg"),
        ({"environ": {"https_proxy": "http://proxy.invalid:3128"}}, "https_proxy"),
        ({"environ": {"SSL_CERT_FILE": "/tmp/placeholder-ca.pem"}}, "SSL_CERT_FILE"),
        ({"environ": {"RUNPOD_API_KEY": "placeholder-secret-value"}}, "RUNPOD_API_KEY"),
    ],
)
def test_run_refuses_before_reading_a_key_when_a_process_check_fails(tmp_path, change, expected):
    bench = Bench(tmp_path)
    if change == "numpy":
        module = fake_module("numpy.linalg", "/opt/site-packages/numpy/linalg/__init__.py")
        change = {"modules": {**bench.facts.modules, "numpy.linalg": module}}
    token = bench.approve()
    assert bench.run(token=token, **change) == driver.EXIT_REFUSED
    message = bench.err.getvalue()
    assert "process checks failed" in message and expected in message
    for value in ("placeholder-secret-value", "proxy.invalid", "placeholder-ca.pem"):
        assert value not in message  # names only, never values
    assert bench.key_reads == [] and bench.transports_built == 0 and bench.pod.calls == []
    assert bench.last_run_id is None


def test_every_keyed_command_and_plan_refuse_on_a_process_problem(tmp_path):
    """[H4, AD23] Keyed commands and `plan` run only through the launcher; follow-up command
    lines name it."""
    bench = Bench(tmp_path)
    no_site = types.SimpleNamespace(isolated=1, no_site=0, ignore_environment=1, safe_path=True)
    for argv in (["run", "--arm", "E1", "--model", "schnell", "--approve", "0123456789ab"],
                 ["preflight", "--arm", "E1", "--model", "schnell"], ["plan", "--arm", "E1", "--model", "schnell"],
                 ["teardown", "--run", "x"], ["bills", "--run", "x"], ["status", "--live"]):
        assert bench.main(*argv, flags=no_site) == driver.EXIT_REFUSED, argv
        assert "bin/s2zb <command>" in bench.err.getvalue()
    assert bench.key_reads == [] and bench.pod.calls == []
    assert driver.LAUNCHER == driver.KEYED_COMMAND_LINE == "bin/s2zb"
    assert driver.keyed_command(bench.paths, "teardown --run x") == "bin/s2zb teardown --run x"


def test_the_analysis_files_include_gates_and_both_lists_agree_ad138():
    """[AD138] analysis imports gates (is_public_export), so a change to gates.py after the freeze
    is listed like any other analysis file, by the report and by a freeze_moved deviation."""
    from s2zbench import analysis

    assert "s2zbench/gates.py" in driver.ANALYSIS_FILES
    assert driver.ANALYSIS_FILES == analysis.ANALYSIS_FILES
    tree = ast.parse((REPO / "s2zbench" / "analysis.py").read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == "s2zbench"
                for alias in node.names}
    assert "gates" in imported  # every module of ours that the analysis code imports is on the list
    assert {f"s2zbench/{name}.py" for name in imported} <= set(driver.ANALYSIS_FILES)


def test_the_recheck_before_every_key_read_refuses_whatever_the_command_ad133(tmp_path):
    """[AD133] PI-3: read_key passed `status` without live=True, so for status --live the re-check
    before the Keychain read only warned. A problem that appears after the command's own check
    (here: from the second facts read on) now refuses before the key is read."""
    bench = Bench(tmp_path)
    clean, reads = bench.facts, []

    def facts() -> gates.ProcessFacts:
        reads.append(1)
        return clean if len(reads) == 1 else dataclasses.replace(clean, sys_path=[str(bench.root)])

    assert bench.main("status", "--live", process_facts=facts) == driver.EXIT_REFUSED
    assert "the repository root (or a folder inside it) is on sys.path" in bench.err.getvalue()
    assert len(reads) == 2 and bench.key_reads == [] and bench.pod.calls == []
    private = config.load_private(bench.paths.private)
    for command in ("status", "run", "teardown", "bills", "preflight", "anything"):
        with pytest.raises(gates.GateRefused):
            driver.read_key(bench.runtime(process_facts=lambda: dataclasses.replace(clean, sys_path=[str(bench.root)])),
                            private, "acct1", command)
    assert bench.key_reads == []


# ---------------------------------------------------------------------------------------------
# Run step 2: the data folder and the pinned configs [H2, L4]


def test_run_uses_only_the_real_data_folder_and_the_pinned_configs(tmp_path):
    bench = Bench(tmp_path)
    token = bench.approve()
    other = tmp_path / "other-data"
    other.mkdir()
    argv = ("run", "--arm", "E1", "--model", "schnell", "--approve", token)
    assert bench.main("--data-dir", str(other), *argv) == driver.EXIT_REFUSED
    assert "real data folder" in bench.err.getvalue()
    look_alike = tmp_path / "plan-copy.toml"
    look_alike.write_text(bench.paths.plan.read_text())
    assert bench.main("--plan", str(look_alike), *argv) == driver.EXIT_REFUSED
    assert "config/plan.toml" in bench.err.getvalue()
    assert bench.key_reads == [] and bench.pod.calls == []
    assert list(other.iterdir()) == []


# ---------------------------------------------------------------------------------------------
# Run step 3: the offline gates, before any key [H3, L1, L4, L8, ST3, ST4, AD1, AD16, AD47, AD62]


def refused_before_any_key(bench: Bench) -> None:
    assert bench.key_reads == [] and bench.transports_built == 0 and bench.pod.calls == []
    assert bench.last_run_id is None


def test_run_refuses_a_token_without_an_approval_document(tmp_path):
    bench = Bench(tmp_path)
    assert bench.run(token="0123456789ab") == driver.EXIT_REFUSED
    assert "no approval document for token 0123456789ab" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_a_document_that_the_current_files_no_longer_rebuild(tmp_path):
    """[H3] The stored document is rebuilt from the plan, PROTOCOL.md, the handler payload, the
    code fingerprint and HEAD's commit, and every differing field is named."""
    bench = Bench(tmp_path)
    token = bench.approve()
    bench.write_plan(gaps="[90]")
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert "plan differs from what `plan` approved" in bench.err.getvalue()
    token = bench.approve()
    (bench.root / "s2zbench" / "extra.py").write_text("# a code change after the approval\n")
    (bench.root / ".git" / "HEAD").write_text("f" * 40 + "\n")
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert "code_sha256, commit differ from what `plan` approved" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_a_stored_document_without_cannot_run(tmp_path):
    """[AD67, AD80] A document written before the owner's statements were bound is refused."""
    bench = Bench(tmp_path)
    doc = bench.document()
    del doc["cannot_run"]
    token = config.approval_token_of(doc)
    folder = bench.paths.state / config.APPROVALS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{token}.json").write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert "has no cannot_run" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_a_used_token(tmp_path):
    bench = Bench(tmp_path)
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_OK, bench.err.getvalue()
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert "already used" in bench.err.getvalue()


def test_run_refuses_without_a_tos_date(tmp_path):
    bench = Bench(tmp_path, tos="")
    assert bench.run() == driver.EXIT_REFUSED
    assert "Terms of Service" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_while_a_stop_everything_marker_is_unacknowledged(tmp_path):
    bench = Bench(tmp_path)
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_marker("balance_drop", account_label="acct1", run_id=bench.seeds[0], t_wall=bench.clock.time(),
                          detail="placeholder")
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert f"M1 (balance_drop, run {bench.seeds[0]})" in bench.err.getvalue()
    refused_before_any_key(bench)
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.ack_marker("M1", reason="placeholder: checked by hand", t_wall=bench.clock.time())
    assert bench.run(token=token) == driver.EXIT_OK, bench.err.getvalue()


def test_run_refuses_while_another_run_is_active(tmp_path):
    bench = Bench(tmp_path)
    other = bench.seed_run("E1")
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.runs[-1]["status"] = "running"  # an earlier run whose process never finished
    state = bench.state(other)
    state.status = "running"
    state.save(bench.paths.state_file(other))
    assert bench.run() == driver.EXIT_REFUSED
    assert f"run(s) {other} are active" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_while_the_ledger_and_the_runs_files_disagree(tmp_path):
    bench = Bench(tmp_path)
    stray = guards.RunState(run_id="e1-schnell-20251201T000000Z", arm="E1", model="schnell", account_label="acct1",
                            status="completed")
    stray.save(bench.paths.state_file(stray.run_id))
    assert bench.run() == driver.EXIT_REFUSED
    assert "has a state file but no ledger record" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_while_the_arm_gates_are_shut(tmp_path):
    """[ST4, AD18] E1 needs an E0 run on its account that completed with its teardown proven."""
    bench = Bench(tmp_path, seed_e0=False)
    assert bench.run() == driver.EXIT_REFUSED
    assert "the arm gates for E1 are shut" in bench.err.getvalue()
    refused_before_any_key(bench)


def test_run_refuses_while_an_earlier_runs_two_hour_bill_read_is_missing(tmp_path):
    """[AD16] Every earlier run with a confirmed deletion needs a counted read at least 2 h after it."""
    bench = Bench(tmp_path, seed_e0=False)
    e0 = bench.seed_run("E0", read=False)
    assert bench.run() == driver.EXIT_REFUSED
    message = bench.err.getvalue()
    assert "the preview gate is shut" in message and e0 in message
    refused_before_any_key(bench)
    state = bench.state(e0)
    bench.store_read(e0, state.created[0]["endpoint_id"], state.last_deletion_wall() + constants.BILL_SETTLE_S - 60.0)
    assert bench.run() == driver.EXIT_REFUSED  # a read made before d + 2 h does not count
    bench.store_read(e0, state.created[0]["endpoint_id"], state.last_deletion_wall() + constants.BILL_SETTLE_S)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()


def test_an_empty_read_of_a_run_with_a_completed_job_does_not_open_the_preview_gate(tmp_path):
    """[AD54] An empty read of a run that completed a job shows only that its charges had not posted."""
    bench = Bench(tmp_path)
    e1 = bench.seed_run("E1", read=False)
    driver.EventLog(bench.paths.events(e1), e1, bench.clock).emit("job_done", job_id="job-x", status="COMPLETED")
    state = bench.state(e1)
    endpoint_id, due = state.created[0]["endpoint_id"], state.last_deletion_wall() + constants.BILL_SETTLE_S
    bench.store_read(e1, endpoint_id, due + 60.0)
    assert driver.counted_read_walls(bench.paths).get(e1) is None
    assert bench.run() == driver.EXIT_REFUSED
    assert "the preview gate is shut" in bench.err.getvalue()
    bench.store_read(e1, endpoint_id, due + 120.0, records=[{"startTime": "2025-12-10T05:00:00Z",
                                                             "endTime": "2025-12-10T06:00:00Z", "totalAmount": 0.01}])
    assert driver.counted_read_walls(bench.paths)[e1] == [due + 120.0]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()


def test_run_step_3_sets_a_bound_check_marker_and_refuses(tmp_path):
    """[AD17] Run step 3 sets the bill markers that a stored read calls for, once per run and
    reason, with a marker event in that run and a notification, then refuses on the marker."""
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.record_bill(e0, read_wall=bench.clock.time() - 3600.0, amounts=guards.BillAmounts(0.5, 0.5, 0, 0, 0),
                           floor_usd=0.0, settled=False)
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_REFUSED
    (marker,) = bench.ledger().markers
    assert (marker["id"], marker["reason"], marker["run_id"]) == ("M1", "bound_check_failed", e0)
    assert f"M1 (bound_check_failed, run {e0})" in bench.err.getvalue()
    (event,) = only(bench.events(e0), "marker")
    assert (event["marker_id"], event["reason"]) == ("M1", "bound_check_failed")
    assert ("marker", {"arm": "E0", "model": "schnell", "status": "bound_check_failed"}) in bench.notes
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert len(bench.ledger().markers) == 1  # one marker per run and reason
    refused_before_any_key(bench)


def pilot_hashes(bench: Bench) -> dict:
    return {"protocol_sha256": driver.file_sha256(bench.paths.protocol),
            "code_sha256": gates.code_fingerprint(bench.root).sha256}


def fail_bills_of(bench: Bench, run_id: str) -> None:
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        marker = ledger.add_marker("bill_below_floor", account_label="acct1", run_id=run_id, t_wall=bench.clock.time(),
                                   detail="placeholder")
        ledger.ack_marker(marker["id"], reason="placeholder: the cause is written down", t_wall=bench.clock.time())


def test_run_refuses_an_unchanged_repeat_of_a_failed_pilot_run(tmp_path):
    """[AD47, AD62] An earlier E1 run with this PROTOCOL.md hash and this code hash failed its bill
    checks (its marker acknowledged or not): a repeat is refused until a harness fix changes the code."""
    bench = Bench(tmp_path)
    failed = bench.seed_run("E1", run_start=pilot_hashes(bench))
    bench.seed_run("E1", run_start=pilot_hashes(bench))  # a later, clean run does not lift it
    fail_bills_of(bench, failed)
    assert bench.run() == driver.EXIT_REFUSED
    message = bench.err.getvalue()
    assert "A failed pilot run is not repeated unchanged" in message and failed in message
    refused_before_any_key(bench)
    (bench.root / "s2zbench" / "fix.py").write_text("# a harness fix\n")
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()


def test_run_step_11_repeats_the_pilot_repeat_check_and_closes_the_planned_state(tmp_path):
    """[AD62, T6] A marker set between step 3 and step 11 (here: during the confirmation) refuses at
    step 11; the planned state moves to state/runs/closed/ and nothing was created."""
    bench = Bench(tmp_path)
    failed = bench.seed_run("E1", run_start=pilot_hashes(bench))
    bench.on_confirm = lambda prompt: fail_bills_of(bench, failed)
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_REFUSED
    run_id = bench.run_id()
    assert bench.paths.closed_state_file(run_id).is_file() and not bench.paths.state_file(run_id).exists()
    assert "A failed pilot run is not repeated unchanged" in bench.err.getvalue()
    assert bench.ledger().get_run(run_id) is None and not bench.ledger().token_used(token)
    assert bench.pod.requests("POST") == [] and not bench.paths.events(run_id).exists()
    assert driver.gates.ledger_problems(bench.paths.data, bench.ledger(), guards.load_all_states(bench.paths.state)) == []


def test_run_step_11_refuses_a_marker_set_meanwhile(tmp_path):
    bench = Bench(tmp_path)

    def marker_meanwhile(prompt):
        with guards.Ledger.transaction(bench.paths.ledger) as ledger:
            ledger.add_marker("production_changed", account_label="acct1", run_id=bench.seeds[0],
                              t_wall=bench.clock.time(), detail="placeholder")

    bench.on_confirm = marker_meanwhile
    assert bench.run() == driver.EXIT_REFUSED
    assert "unacknowledged stop-everything marker" in bench.err.getvalue()
    assert bench.paths.closed_state_file(bench.run_id()).is_file()
    assert bench.ledger().get_run(bench.run_id()) is None and bench.pod.requests("POST") == []


def test_every_gates_call_gets_runstate_objects_from_load_all_states(tmp_path, monkeypatch):
    """[AD100] gates drops its mapping fallbacks and takes RunState objects only: every driver call
    into gates that carries states (plan, the preflight command, run step 3, status) passes the
    guards.RunState objects of guards.load_all_states, never a mapping."""
    bench = Bench(tmp_path)
    bench.seed_run("E1")
    calls: dict[str, int] = {}

    def checked(name, where):
        real = getattr(gates, name)

        def wrapper(*args, **kwargs):
            args = list(args)
            states = list(kwargs["states"] if where == "states" else args[where])
            assert states and all(type(s) is guards.RunState for s in states), (name, states)
            assert sorted(s.run_id for s in states) == sorted(
                s.run_id for s in guards.load_all_states(bench.paths.state)), name
            if where == "states":
                kwargs["states"] = states
            else:
                args[where] = states
            calls[name] = calls.get(name, 0) + 1
            return real(*args, **kwargs)

        monkeypatch.setattr(gates, name, wrapper)

    for name, where in (("ledger_problems", 2), ("arm_gate_problems", "states"), ("standing_waivers", 1),
                        ("preview_gate_problems", 0)):
        checked(name, where)
    assert plan_cmd(bench) == driver.EXIT_OK, bench.err.getvalue()
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    assert bench.main("status") == driver.EXIT_OK, bench.err.getvalue()
    assert calls["ledger_problems"] >= 3 and calls["arm_gate_problems"] >= 3
    assert calls["preview_gate_problems"] >= 3 and calls["standing_waivers"] >= 4


# ---------------------------------------------------------------------------------------------
# A full tiny run (run steps 4 to 24)


def test_full_tiny_run_logs_the_sequence_updates_state_and_ledger_and_tears_down(tmp_path):
    bench = Bench(tmp_path)
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_OK, bench.err.getvalue()
    run_id = bench.run_id()
    events = bench.events()
    assert types_of(events) == [
        "run_start", "create_pending", "endpoint_created", "endpoint_verified",
        "spend", "submit_intent", "submit", "gap", "job_done", "spend",
        "spend", "submit_intent", "submit", "job_done", "spend",
        "endpoint_deleted", "teardown", "spend", "run_end",
    ]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert all(e["run_id"] == run_id for e in events)
    walls = [e["t_wall"] for e in events]
    assert walls == sorted(walls) and walls[0] >= 1_765_360_800.0
    assert all(e["t_mono"] - e["t_wall"] == pytest.approx(1000.0 - 1_765_360_800.0) for e in events)

    start = events[0]
    plan = bench.plan()
    assert start["simulate"] is False and start["token_attempt"] == 1 and start["approval_token"] == token
    assert set(start["rates"]) == {"NVIDIA A40", "NVIDIA RTX A6000"}  # pool types, excluded included
    assert start["unpriced_types"] == [] and start["worst_rate_usd_s"] == max(start["rates"].values())
    assert start["rates_sha256"] == costmodel.rates_sha256(start["rates"])
    assert start["allowed_types"] == ["NVIDIA A40"] and start["settings"]["idle_timeout_s"] == 5
    assert set(start["bounds"]) == {"start_max_s", "run_max_s", "expected_start_s", "expected_run_s", "noop_max_s",
                                    "margin"}
    assert set(start["caps"]) == {"arm_cap_usd", "arm_remaining_usd", "global_remaining_usd", "cap_usd"}
    assert start["projected_worst_usd"] == pytest.approx(tiny_run_projection(bench)[0])  # pre-stage term [AD15]
    assert start["protocol_sha256"] == hashlib.sha256(PROTOCOL_TEXT.encode()).hexdigest()
    assert start["protocol_confirmatory_sha256"] == gates.protocol_confirmatory_sha256(PROTOCOL_TEXT)  # [AD2]
    assert start["slow_poll_seed"] == int(hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16], 16)  # [AD80]
    assert start["code_sha256"] == gates.code_fingerprint(bench.root).sha256 and start["commit"] == HEAD_COMMIT
    assert set(start["code_files"]) == {"bin/s2zb", "handler/bench_handler.py", "s2zbench/__init__.py"}
    assert start["freeze"] is None and start["cannot_run"] == [] and start["gates_skipped"] == []
    assert start["confirmation"] == "typed" and start["standing_sha256"] is None  # [AD162]
    assert start["plan_sha256"] == plan.sha256 and start["handler_sha256"] == payload.build_payload(bench.paths.handler).sha256
    assert start["globals"]["prestage_s"] == 60 and start["globals"]["bill_initializing"] is True
    assert start["globals"]["poll_workers_slow_jitter_s"] == 10.0 and "prompts" not in start["globals"]
    assert start["rule_constants"]["uptime_lag_s"] == constants.UPTIME_LAG_S and start["workers_max"] == 1
    assert start["interpreter"]["executable"] == str(bench.py)
    assert len(start["clock_offset_s"]) == 2 and start["clock_offset_s"][0] <= 0.0 <= start["clock_offset_s"][1]

    created = only(events, "endpoint_created")[0]
    assert created["resolved_by"] == "201" and created["response_form"] == "object"
    assert created["body_sha256"] == only(events, "create_pending")[0]["body_sha256"]
    assert all(str(v).startswith("<sha256:") for v in created["response"]["env"].values())
    verified = only(events, "endpoint_verified")[0]
    assert verified["ok"] is True and verified["payload_ok"] is True and verified["problems"] == []
    assert verified["workers"] == {"min": 0, "max": 1, "idleTimeout": 5}

    gap = only(events, "gap")[0]
    submits, intents = only(events, "submit"), only(events, "submit_intent")
    assert (gap["episode"], gap["target_s"], gap["first_start"], gap["actual_s"]) == (0, 60.0, True, None)
    assert gap["scheduled_from_wall"] == verified["t_wall"] and gap["end_source"] == "verified"
    assert submits[0]["submit_wall"] - verified["t_wall"] == pytest.approx(60.0)
    assert [s["role"] for s in submits] == ["start", "warm"] and [s["attempts"] for s in submits] == [1, 1]
    assert submits[0]["gap_target_s"] is None and submits[1]["gap_target_s"] == 0.0
    assert submits[0]["policy"] == {"ttl": (2700 + 900 + 300) * 1000, "executionTimeout": 900000}
    assert [(i["job_seq"], i["attempt"], i["submit_wall"]) for i in intents] == [
        (s["job_seq"], 1, s["submit_wall"]) for s in submits]
    assert all(i["seq"] < s["seq"] for i, s in zip(intents, submits)) and intents[0]["policy"] == submits[0]["policy"]
    assert submits[0]["t_ans"] >= submits[0]["submit_wall"]
    done = only(events, "job_done")
    assert [d["status"] for d in done] == ["COMPLETED", "COMPLETED"]
    assert [(d["fate"], d["pickup_seen"], d["censored"]) for d in done] == [("known", True, False)] * 2
    assert done[0]["output"]["schema"] == constants.JOB_SCHEMA and done[0]["failure"] is None
    assert done[0]["delay_ms"] == 20000 and done[0]["exec_ms"] == 10000 and done[0]["worker_id"] == WORKER
    statuses = only(events, "status")
    assert any(s["body"]["status"] == "IN_QUEUE" for s in statuses)
    terminal = [s for s in statuses if s["body"]["status"] == "COMPLETED"]
    assert len(terminal) == 2 and all("output" in s["body"] for s in terminal)
    assert all("output" not in s["body"] for s in statuses if s["body"]["status"] != "COMPLETED")
    polls = run_polls(events)
    assert polls and all({"endpoint_id", "http_status", "summary", "workers", "t_recv", "status_unreliable",
                          "n_running"} <= set(w) for w in polls)
    running = [w for w in polls if w["workers"]]
    assert running and all(w["workers"][0]["status"] == "RUNNING" and w["n_running"] == 1 for w in running)
    assert all(w["workers"][0]["startedAt"] and w["workers"][0]["uptimeSeconds"] is not None for w in running)
    assert all("image" not in row for w in only(events, "workers") for row in (w["workers"] or []))
    spends = only(events, "spend")
    assert len([s for s in spends if s["exposure_usd"] is not None]) == 2
    assert [s["final"] for s in spends] == [False] * (len(spends) - 1) + [True]
    rate = start["worst_rate_usd_s"]
    assert all(s["drain_reserve_usd"] == pytest.approx(120 * rate) for s in spends)
    assert spends[-1]["rounding_usd"] == pytest.approx(2 * constants.ROUNDING_S * rate)  # one second per job

    teardown = only(events, "teardown")[0]
    assert steps_of(teardown) == [("get", 200, True), ("patch", 200, True), ("drain", 200, True),
                                  ("delete", 204, True), ("get", 404, True), ("list", 200, True)]
    assert all(isinstance(s["t_wall"], float) for s in teardown["steps"])
    assert (teardown["deleted"], teardown["vanished"], teardown["proof"]) == (True, False, "delete_404_relist")
    assert teardown["attempts"] == 1 and teardown["event_write_failures"] == 0
    assert drain_polls(events) and all(w["seq"] < teardown["seq"] for w in drain_polls(events))
    deleted = only(events, "endpoint_deleted")[0]
    assert deleted["endpoint_id"] == created["endpoint_id"] and deleted["proof"] == "delete_404_relist"
    end = events[-1]
    assert (end["status"], end["stop_reason"], end["teardown_ok"]) == ("completed", None, True)
    assert end["worker_statuses"] == ["RUNNING"] and end["status_unreliable_polls"] == 0
    assert end["event_write_failures"] == 0 and len(end["clock_offset_s"]) == 2
    assert set(end["fingerprints"]) == set(driver.FINGERPRINT_BODIES)
    assert end["fingerprints"]["worker_row"] == sorted(constants.WORKER_ROW_KEYS)
    assert only(events, "deviation") == []  # every body had only documented keys

    endpoint_id = created["endpoint_id"]
    assert [c[3] for c in bench.pod.requests("PATCH")] == [{"workers": {"min": 0, "max": 0, "idleTimeout": 5}}]
    assert len(bench.pod.requests("DELETE")) == 1 and endpoint_id not in bench.pod.endpoints
    state = bench.state()
    assert state.status == "completed" and state.pending_create is None
    assert state.created_ids() == {endpoint_id}
    assert state.deleted == [{"endpoint_id": endpoint_id, "deleted_wall": deleted["deleted_wall"],
                              "proof": "delete_404_relist"}]
    assert [(e["endpoint_id"], e["answered_status"]) for e in state.delete_sent] == [(endpoint_id, 204)]  # [AD45]
    private = bench.private()
    assert state.account_identity == gates.account_identity_hash(private.salt.value, ACCOUNT_ID)  # [T4.5, AD27]
    run = bench.ledger_run()
    assert run["status"] == "completed" and run["approval_token"] == token and run["observed_final"] is True
    assert run["stop_reason"] is None and run["stop_marker_ids"] is None
    assert run["observed_worst_usd"] > 0 and run["projected_worst_usd"] == start["projected_worst_usd"]
    assert run["observed_worst_usd"] == pytest.approx(spends[-1]["observed_usd"])  # the final figure
    assert run["worst_rate_usd_s"] == pytest.approx(rate) and run["drain_reserve_usd"] == pytest.approx(120 * rate)

    (prompt,) = bench.prompts  # step 9, before anything was written
    assert (prompt.run_id, prompt.arm, prompt.model, prompt.account_label) == (run_id, "E1", "schnell", "acct1")
    assert prompt.cap_usd == pytest.approx(start["caps"]["cap_usd"]) and prompt.commit_short == HEAD_COMMIT[:12]
    assert prompt.code_short == start["code_sha256"][:12] and prompt.image_digest_short == ZEROS[:12]
    assert prompt.projected_usd == pytest.approx(start["projected_worst_usd"])
    snapshot = gates.load_snapshot(bench.root / "private", run_id)  # step 10 [L10]
    assert snapshot is not None and len(snapshot["endpoints"]) == 2
    assert ("run_end", {"arm": "E1", "model": "schnell", "status": "completed"}) in bench.notes
    assert bench.awake_calls == 1  # [T7]
    gates.RunLock(bench.paths.state, run_id).acquire().release()  # step 24: the lock was released
    assert bench.key_reads == [["/usr/bin/security", "find-generic-password", "-s", "s2zbench-test", "-a", "acct1",
                                "-w"]]
    for text in (bench.out.getvalue() + bench.err.getvalue(), bench.paths.events(run_id).read_text(),
                 bench.paths.api_log(run_id).read_text()):
        assert KEY not in text and "placeholder-secret-value" not in text
    assert f"run {run_id} ended: completed" in bench.out.getvalue()


def test_the_run_loop_can_be_driven_directly_with_a_scripted_transport(tmp_path):
    """RunLoop takes (client, guard, clock, plan, private, paths): steps 11 to 23 without the CLI."""
    bench = Bench(tmp_path)
    plan, private, clock = bench.plan(), bench.private(), bench.clock
    arm = plan.arms["E1"]
    run_payload = payload.build_payload(bench.paths.handler)
    run_id = config.make_run_id("E1", "schnell", clock.time())
    body = bodies.build_body(arm, "schnell", plan, private, run_payload, run_id, clock.time())
    with pytest.raises(guards.NotAllowed):  # no create before preflight has read the catalog
        driver.create_validator_for(plan, private, {})(body)
    state = guards.RunState(run_id=run_id, arm="E1", model="schnell", account_label="acct1")
    box: dict = {}
    guard = guards.Guard(private.production_ids, state, bench.paths.state_file(run_id),
                         create_validator=driver.create_validator_for(plan, private, box),
                         patch_validator=driver.patch_validator_for(arm.idle_timeout_s))
    client = api.RunPodClient(KEY, bench.pod, guard, clock)
    ctx = driver.PreflightContext(plan, private, arm, plan.models["schnell"], "acct1", run_id, body, bench.paths, clock)
    pre = driver.preflight(client, ctx)
    box["catalog"] = pre.catalog
    state.account_identity = pre.account_identity
    guard.save_planned()
    guard.set_account_identity(pre.account_identity)
    spec = driver.RunSpec(arm="E1", model="schnell", account_label="acct1", run_id=run_id,
                          approval_token="0123456789ab", token_attempt=1, payload=run_payload, body=body,
                          protocol_sha256=ZEROS, plan_sha256=plan.sha256)
    loop = driver.RunLoop(client, guard, clock, plan, private, bench.paths, spec=spec, preflight=pre)
    loop.start()
    assert loop.run() == "completed" and loop.status == "completed"
    assert loop.teardown_ok is True and state.status == "completed" and state.alive_ids() == []
    assert loop.spend.closed_out and not loop.spend.job_open


# ---------------------------------------------------------------------------------------------
# Run steps 4 to 10: the run id, the lock, the key, preflight, the confirmation, the planned state


# ---------------------------------------------------------------------------------------------
# The closing summary of `run`: this run's throttled_advancing entries [AD84]


def stub_throttled_advancing(monkeypatch, result):
    """Install analysis.throttled_advancing_entries (the analysis group's shared function) as a stub:
    `result` is returned, or raised when it is an exception. Returns the run folders it was given."""
    from s2zbench import analysis

    seen = []

    def entries(run_dir):
        seen.append(Path(run_dir))
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(analysis, "throttled_advancing_entries", entries, raising=False)
    return seen


def test_run_prints_this_runs_throttled_advancing_entries_with_the_advice(tmp_path, monkeypatch):
    """[AD84] stdout only: one line per entry of this run (from the function `report --calibration`
    uses), then the advice; no event or deviation is added; the exit code is the run's."""
    bench = Bench(tmp_path)
    entry = {"run_id": "placeholder", "worker_id": "worker-zzzz", "first_t": bench.clock.time() + 100.0,
             "last_t": bench.clock.time() + 160.0, "advance_s": 58.0}
    seen = stub_throttled_advancing(monkeypatch, [entry])
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    assert seen == [bench.paths.run_dir(bench.run_id())]
    out = bench.out.getvalue()
    line = (f"throttled_advancing: worker worker-zzzz stayed listed THROTTLED from {iso_ms(entry['first_t'])} to "
            f"{iso_ms(entry['last_t'])} while its container clock advanced 58.0 s")
    assert line in out
    assert f"advice: {driver.THROTTLED_ADVANCING_ADVICE}" in out
    assert driver.THROTTLED_ADVANCING_ADVICE == ("a worker listed THROTTLED kept its clock advancing: read this run's "
                                                 "bill before the next run")
    assert out.index(f"run {bench.run_id()} ended: completed") < out.index(line) < out.index("advice: ")
    assert "throttled_advancing" not in json.dumps(bench.events())  # stdout only


def iso_ms(t: float) -> str:
    return driver.clockmod.utc_iso(t)


@pytest.mark.parametrize("case", ["raises", "missing", "malformed"])
def test_a_throttled_advancing_summary_that_cannot_be_computed_keeps_the_runs_exit_code(tmp_path, monkeypatch, case):
    """[AD84] Best effort: an exception (the function raising, absent, or returning something that
    cannot be printed) prints one line "throttled_advancing: not computed (<class>)" and never
    changes the outcome: a completed run still exits 0, a stopped run still exits 1."""
    from s2zbench import analysis

    expected = {"raises": "RuntimeError", "missing": "AttributeError", "malformed": "TypeError"}[case]
    for name, scripts, code in (("completed", None, driver.EXIT_OK),
                                ("stopped", {0: JobScript(failure="refused")}, driver.EXIT_FAILED)):
        bench = Bench(tmp_path / name, scripts=scripts)
        if case == "raises":
            stub_throttled_advancing(monkeypatch, RuntimeError("placeholder failure"))
        elif case == "missing":
            monkeypatch.delattr(analysis, "throttled_advancing_entries", raising=False)
        else:
            stub_throttled_advancing(monkeypatch, ["not an entry"])
        assert bench.run() == code, bench.err.getvalue()
        out = bench.out.getvalue()
        assert f"throttled_advancing: not computed ({expected})\n" in out
        assert out.count("throttled_advancing") == 1 and "advice:" not in out
        assert bench.state().status == name


def test_a_run_without_throttled_advancing_entries_says_none(tmp_path, monkeypatch):
    bench = Bench(tmp_path)
    stub_throttled_advancing(monkeypatch, [])
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert "throttled_advancing: none" in out and "advice:" not in out


def test_a_worker_listed_throttled_with_an_advancing_clock_reaches_the_closing_summary(tmp_path, monkeypatch):
    """[AD84, AD38] A smaller fake row: through the fast-polled 60 s gap between E1's episodes the
    serving worker is listed THROTTLED while its container clock advances (never awake, so no stop
    rule fires). calibration_summary lists it under throttled_advancing; the closing summary prints
    it with the advice once analysis.throttled_advancing_entries exists (until then it says "not
    computed"). The run completes either way."""
    from s2zbench import analysis

    bench = Bench(tmp_path, gaps="[60, 60]")
    total = sum(len(ep.roles) for ep in config.schedule("E1", bench.plan()))

    def throttled_in_the_gap(pod, method, path):
        if method != "GET" or not path.endswith("/workers"):
            return None
        jobs = list(pod.jobs.values())
        if not jobs or len(jobs) >= total or any(pod._phase(j) in ("IN_QUEUE", "IN_PROGRESS") for j in jobs):
            return None
        started = math.floor(pod.clock.time() - 300.0)
        return workers_reply(worker_row(status="THROTTLED", startedAt=iso(started),
                                        uptimeSeconds=int(pod.clock.time() - started)))

    bench.pod.hooks.append(throttled_in_the_gap)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    run_dir = bench.paths.run_dir(bench.run_id())
    summary = analysis.calibration_summary([run_dir], None, out_dir=tmp_path / "calibration")
    (found,) = summary["e1"]["throttled_advancing"]
    assert found["advance_s"] >= constants.ADVANCE_WINDOW_S
    out = bench.out.getvalue()
    if callable(getattr(analysis, "throttled_advancing_entries", None)):
        (entry,) = analysis.throttled_advancing_entries(run_dir)
        assert entry["advance_s"] == found["advance_s"]
        assert re.search(r"throttled_advancing: worker \S+ stayed listed THROTTLED from \S+ to \S+ while its container "
                         r"clock advanced [0-9.]+ s\n", out), out
        assert f"advice: {driver.THROTTLED_ADVANCING_ADVICE}" in out
    else:
        assert "throttled_advancing: not computed (AttributeError)" in out


def test_run_refuses_a_run_id_that_already_has_a_state_file(tmp_path):
    bench = Bench(tmp_path)
    run_id = config.make_run_id("E1", "schnell", bench.clock.time())
    closed = bench.paths.closed_state_file(run_id)
    closed.parent.mkdir(parents=True)
    closed.write_text("{}")
    assert bench.run() == driver.EXIT_REFUSED
    assert f"run {run_id} already has a state file" in bench.err.getvalue()
    assert bench.key_reads == [] and bench.pod.calls == []


def test_run_refuses_while_its_lock_is_held(tmp_path):
    bench = Bench(tmp_path)
    run_id = config.make_run_id("E1", "schnell", bench.clock.time())
    lock = gates.RunLock(bench.paths.state, run_id).acquire()
    try:
        assert bench.run() == driver.EXIT_REFUSED
        assert "is locked by another process" in bench.err.getvalue()
    finally:
        lock.release()
    assert bench.key_reads == [] and bench.pod.calls == []


def test_a_missing_key_refuses_with_nothing_written(tmp_path):
    bench = Bench(tmp_path)

    def no_item(cmd, **kwargs):
        bench.key_reads.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 44, stdout="", stderr="")

    assert bench.run(keychain_runner=no_item) == driver.EXIT_REFUSED
    assert len(bench.key_reads) == 1 and bench.pod.calls == [] and bench.last_run_id is None


def preflight_refused(bench: Bench, check: str, token: str) -> str:
    """Preflight failed at `check`: exit 1, nothing created, nothing written, the token unused."""
    message = bench.err.getvalue()
    assert f"preflight check '{check}' failed" in message, message
    assert bench.pod.requests("POST") == [] and bench.pod.requests("PATCH") == [] and bench.pod.requests("DELETE") == []
    assert bench.last_run_id is None and bench.prompts == []
    assert not bench.ledger().token_used(token)
    return message


@pytest.mark.parametrize("fault, check", [("account", "account_identity"), ("price", "price"),
                                          ("reserve", "reserve"), ("no_money", "reserve"), ("clock", "clock"),
                                          ("leftover", "leftovers"), ("deleted_listed", "deleted_but_listed")])
def test_every_preflight_failure_stops_before_anything_is_created(tmp_path, fault, check):
    bench = Bench(tmp_path, money=fault != "no_money")
    if fault == "account":
        bench.pod.faults["account"] = ["forbidden"]
    elif fault == "price":
        set_price(bench, "NVIDIA A40", None)  # an unpriced allowed type: no bound could cover it [L7]
    elif fault == "reserve":
        bench.pod.balance = 5.05
    elif fault == "clock":
        bench.pod.date_offset_s = 10.0  # RunPod's clock 10 s ahead [A4]
    elif fault == "leftover":
        name = bodies.endpoint_name("E1", "schnell", bench.clock.time() - 7200, "e1-schnell-20251210T080000Z")
        bench.pod.endpoints["bench-endpoint-9999"] = {"id": "bench-endpoint-9999", "name": name,
                                                      "workers": {"min": 0, "max": 1}}
    elif fault == "deleted_listed":
        seed = bench.state(bench.seeds[0]).created[0]
        bench.pod.endpoints[seed["endpoint_id"]] = {"id": seed["endpoint_id"], "name": seed["name"],
                                                    "workers": {"min": 0, "max": 0}}
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_FAILED
    message = preflight_refused(bench, check, token)
    if fault == "account":
        assert "account:read" in message
    if fault == "no_money":
        assert "production_reserve_usd" in message
    if fault == "deleted_listed":
        assert f"bin/s2zb teardown --run {bench.seeds[0]}" in message


def test_preflight_refuses_a_cap_between_the_projection_and_projection_plus_the_drain_reserve(tmp_path):
    """PROTOCOL 6: preflight counts the teardown-drain reserve, as admit() does."""
    bench = Bench(tmp_path)
    projection, reserve = tiny_run_projection(bench)
    cap = round(projection + reserve / 2, 6)
    bench.write_plan(arm_cap=cap)
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_FAILED
    message = preflight_refused(bench, "budget", token)
    assert f"projected worst case ${projection:.4f}" in message  # both parts are named
    assert f"teardown-drain reserve ${reserve:.4f}" in message and f"cap ${cap:.4f}" in message
    bench.write_plan(arm_cap=round(projection + reserve, 4) + 0.0001)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()


def test_the_confirmation_comes_before_anything_is_written(tmp_path):
    """[H2] A refused confirmation exits 2 with no state file, no ledger record and no snapshot."""
    bench = Bench(tmp_path)

    def refuse(prompt):
        raise gates.GateRefused("confirm", "refused: the typed answer did not match")

    bench.on_confirm = refuse
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_REFUSED
    assert "the typed answer did not match" in bench.err.getvalue()
    assert len(bench.prompts) == 1 and bench.last_run_id is None
    assert bench.pod.requests("POST") == [] and not bench.ledger().token_used(token)
    assert not (bench.root / "private" / "snapshots").exists()


def test_a_run_under_the_standing_approval_asks_nothing_and_records_it(tmp_path):
    """[AD162] `run --standing` runs like any other, without the typed confirmation; run_start says so."""
    bench = Bench(tmp_path)
    digest = bench.write_standing()
    assert bench.run(standing=True) == driver.EXIT_OK, bench.err.getvalue()
    assert bench.prompts == []
    start = bench.events()[0]
    assert (start["confirmation"], start["standing_sha256"]) == ("standing", digest)
    assert "confirmed by:    the owner's standing approval of" in bench.out.getvalue()
    assert bench.run_id() in bench.out.getvalue() and bench.ledger_run()["status"] == "completed"


@pytest.mark.parametrize("approval, message", [
    (None, "standing-approval.toml: file not found"),
    ({"arms": ("E2",)}, "covers E2, not E1"),
    ({"starts_in": 60.0}, "the standing approval starts at"),
    ({"ends_in": 0.0}, "the standing approval ended at"),
    ({"cap_usd": 1.0}, "is above the standing approval's $1.00"),
])
def test_a_run_outside_the_standing_approval_is_refused_before_any_key(tmp_path, approval, message):
    bench = Bench(tmp_path)
    if approval is not None:
        bench.write_standing(**approval)
    token = bench.approve()
    assert bench.run(token=token, standing=True) == driver.EXIT_REFUSED
    assert message in bench.err.getvalue()
    assert bench.key_reads == [] and bench.prompts == [] and bench.last_run_id is None
    assert bench.pod.requests("POST") == [] and not bench.ledger().token_used(token)


def test_a_standing_approval_that_ends_during_preflight_starts_nothing(tmp_path):
    """[AD162] Step 9 checks it again: an approval that ended since step 2 refuses, with nothing written."""
    bench = Bench(tmp_path)
    bench.write_standing(ends_in=30.0)
    token = bench.approve()

    def late_key(cmd, **kwargs):
        bench.clock.advance(60.0)
        return bench.keychain(cmd, **kwargs)

    assert bench.run(token=token, standing=True, keychain_runner=late_key) == driver.EXIT_REFUSED
    assert "the standing approval ended at" in bench.err.getvalue() and "nothing was started" in bench.err.getvalue()
    assert len(bench.key_reads) == 1 and bench.last_run_id is None and bench.pod.requests("POST") == []
    assert not bench.ledger().token_used(token) and not (bench.root / "private" / "snapshots").exists()


def test_a_signal_during_preflight_exits_before_the_run_started(tmp_path):
    bench = Bench(tmp_path)

    def sigterm_on_catalog(pod, method, path):
        if path.endswith("/catalog/gpus"):
            os.kill(os.getpid(), signal.SIGTERM)
        return None

    bench.pod.hooks.append(sigterm_on_catalog)
    before = signal.getsignal(signal.SIGTERM)
    assert bench.run(install_signals=True) == driver.EXIT_FAILED
    assert signal.getsignal(signal.SIGTERM) is before
    assert "interrupted by SIGTERM before the run started" in bench.err.getvalue()
    assert bench.last_run_id is None and bench.pod.requests("POST") == []


# ---------------------------------------------------------------------------------------------
# E0: the hold [ST1], run step 14


def test_e0_holds_without_a_job_then_tears_down_and_opens_the_arm_gates(tmp_path):
    bench = Bench(tmp_path, seed_e0=False)
    assert bench.run("E0") == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert types_of(events) == ["run_start", "create_pending", "endpoint_created", "endpoint_verified",
                                "endpoint_deleted", "teardown", "spend", "run_end"]
    start, verified = events[0], only(events, "endpoint_verified")[0]
    assert start["projected_worst_usd"] == pytest.approx(costmodel.projected_hold(600, A40_RATE, 1.1, 1).usd)
    assert start["expected_usd"] == 0.0
    polls = run_polls(events)
    assert polls[0]["t_recv"] == verified["t_wall"]
    fast = [w["t_recv"] for w in polls if w["t_recv"] - verified["t_wall"] < 120]
    slow = [w["t_recv"] for w in polls if w["t_recv"] - verified["t_wall"] >= 120]
    assert len(fast) >= 20 and all(b - a == pytest.approx(5.0) for a, b in zip(fast, fast[1:]))  # [AD3]
    assert slow and all(20.0 <= b - a <= 40.0 for a, b in zip(slow, slow[1:]))  # [AD61]
    assert only(events, "teardown")[0]["t_wall"] >= verified["t_wall"] + 600
    assert bench.pod.jobs == {} and bench.ledger_run()["status"] == "completed"
    assert len(bench.pod.requests("GET", "/billing/balance")) == 3  # preflight, before and after the hold
    ledger, states = bench.ledger(), guards.load_all_states(bench.paths.state)
    assert gates.arm_gate_problems("E1", "acct1", ledger=ledger, states=states) == []


def test_e0_stops_on_a_marker_before_its_hold(tmp_path):
    """[AD13] The marker check comes before E0's hold too."""
    bench = Bench(tmp_path, seed_e0=False)

    def marker_on_create(pod, method, path):
        if method == "POST" and path == "/v2/serverless" and not pod.requests("POST", "/v2/serverless")[1:]:
            with guards.Ledger.transaction(bench.paths.ledger) as ledger:
                ledger.add_marker("production_changed", account_label="acct1", run_id="e0-schnell-20251201T000000Z",
                                  t_wall=pod.clock.time(), detail="placeholder")
        return None

    bench.pod.hooks.append(marker_on_create)
    assert bench.run("E0") == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "marker" and run_polls(events) == []
    assert only(events, "teardown")[0]["deleted"] is True


# ---------------------------------------------------------------------------------------------
# Run step 12: the create, a lost answer and a refusal [A3, AD29, AD46, AD55]


def test_lost_create_is_adopted_when_exactly_one_endpoint_has_the_name(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_applied"]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert [u["resolution"] for u in only(events, "create_unknown")] == ["adopted"]
    created = only(events, "endpoint_created")
    assert [(c["resolved_by"], c["response_form"]) for c in created] == [("relist", "object")]
    assert created[0]["body_sha256"] == only(events, "create_pending")[0]["body_sha256"]
    assert bench.state().status == "completed" and only(events, "teardown")[0]["deleted"] is True
    assert len(bench.pod.requests("POST", "/v2/serverless")) == 1  # never re-sent


def test_a_lost_create_found_absent_twice_stops_with_a_detail_ending_nothing_was_created(tmp_path):
    """[AD46] Proven absent by two empty re-lists CREATE_SETTLE_S apart: a listed re-attempt cause."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_not_applied"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (unknown,) = only(events, "create_unknown")
    assert unknown["resolution"] == "absent" and unknown["detail"].endswith(driver.NOTHING_CREATED)
    (stop,) = only(events, "stop")
    assert stop["reason"] == "create_unknown" and stop["detail"].endswith("nothing was created")
    assert only(events, "endpoint_created") == [] and only(events, "teardown") == []
    (spend,) = only(events, "spend")  # teardown ended with nothing to do: still one final figure
    assert spend["final"] is True and spend["observed_usd"] == 0.0 and events[-2] == spend
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "stopped"
    state = bench.state()
    assert state.pending_create is None and state.created == [] and state.status == "stopped"
    lists = [c for c in bench.pod.calls if c[0] == "GET" and c[2] == "/v2/serverless"]
    assert len(lists) >= 3  # preflight's, then two re-lists apart
    run = bench.ledger_run()
    assert (run["status"], run["stop_reason"], run["observed_final"]) == ("stopped", "create_unknown", True)


def test_a_lost_create_with_two_matches_is_left_for_the_owner(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_twice"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert [u["resolution"] for u in only(events, "create_unknown")] == ["ambiguous"]
    (stop,) = only(events, "stop")
    assert stop["reason"] == "create_unknown" and not stop["detail"].endswith(driver.NOTHING_CREATED)
    assert bench.pod.requests("DELETE") == [] and bench.pod.requests("PATCH") == []
    state = bench.state()
    assert state.pending_create is not None and state.status == "error"
    assert f"bin/s2zb teardown --run {bench.run_id()}" in bench.err.getvalue()
    assert deviations(events, "teardown_incomplete") and events[-1]["status"] == "error"
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete"]
    assert ("teardown_incomplete", {"arm": "E1", "model": "schnell", "status": "error"}) in bench.notes
    assert bench.ledger_run()["observed_final"] is False


def test_a_refused_create_with_nothing_listed_stops_with_nothing_created(tmp_path):
    """[AD29] A 4xx: one complete list without the name clears the pending create; stop error."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["refused"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "error" and "HTTP 400" in stop["detail"] and stop["detail"].endswith(driver.NOTHING_CREATED)
    assert only(events, "create_unknown") == [] and only(events, "endpoint_created") == []
    state = bench.state()
    assert state.pending_create is None and state.created == [] and state.status == "stopped"


def test_a_refused_create_that_made_an_endpoint_is_adopted_and_torn_down(tmp_path):
    """[AD29] A 4xx although the endpoint exists: the list finds it, guard.allow records it, and
    teardown deletes it; the stop is create_unknown, not proven absent."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["refused_applied"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (unknown,) = only(events, "create_unknown")
    assert unknown["resolution"] == "adopted" and "HTTP 409" in unknown["detail"]
    (created,) = only(events, "endpoint_created")
    assert created["resolved_by"] == "relist" and created["response_form"] == "object"
    (stop,) = only(events, "stop")
    assert stop["reason"] == "create_unknown" and not stop["detail"].endswith(driver.NOTHING_CREATED)
    assert only(events, "submit") == [] and only(events, "teardown")[0]["deleted"] is True
    assert created["endpoint_id"] not in bench.pod.endpoints and bench.state().status == "stopped"


def test_a_throttled_create_is_retried_after_its_wait_once_a_list_shows_nothing(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["throttled"]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    pending = only(events, "create_pending")
    assert len(pending) == 2 and pending[1]["t_wall"] - pending[0]["t_wall"] >= 120.0
    (throttled,) = only(events, "throttled")
    assert throttled["action"] == "waited" and throttled["wait_s"] >= 120.0
    assert len(bench.pod.requests("POST", "/v2/serverless")) == 2
    assert only(events, "stop") == [] and only(events, "teardown")[0]["deleted"] is True


def test_three_throttled_creates_stop_with_nothing_created(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["throttled"] * 3
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert [t["action"] for t in only(events, "throttled")] == ["waited", "waited", "stopped"]
    (stop,) = only(events, "stop")
    assert stop["reason"] == "throttled" and stop["detail"].endswith(driver.NOTHING_CREATED)
    assert "refused with HTTP 429 3 time(s)" in stop["detail"]
    assert bench.state().created == [] and bench.state().pending_create is None


def test_a_create_the_client_held_before_sending_is_retried_and_stops_throttled(tmp_path):
    """[AD83] The final check's probe (w5-final/probe/presend_create.py) as a test: create_endpoint
    raises a Throttled with status None (the client's own hold for RunPod's rate limit did not fit
    its sleep budget, so nothing was sent). Like a 429 but with no list: the pending create is
    cleared, the create is retried after min(wait_s, THROTTLE_WAIT_CAP_S) up to
    CREATE_THROTTLE_TRIES times, then the run stops `throttled` (a listed re-attempt cause, unlike
    `error`), with a detail that never claims a 429 answer."""
    run_id = "e2-qwen-20251210T100000Z"
    state = guards.RunState(run_id=run_id, arm="E2", model="qwen", account_label="acct1")
    guard = guards.Guard(["sim-prod-acct1-aaaa"], state, tmp_path / f"{run_id}.json",
                         create_validator=lambda body: None, patch_validator=lambda body: None)

    class Events:
        def __init__(self):
            self.log = []

        def emit(self, type_, **fields):
            self.log.append((type_, fields))
            return fields

    class Client:  # no list_endpoints: listing after a create that was never sent would fail here
        calls = 0

        def create_endpoint(self, body):
            Client.calls += 1
            raise api.Throttled(61.0, "/v2/serverless")  # status None: raised before sending

    loop = object.__new__(driver.RunLoop)
    loop.spec = types.SimpleNamespace(body={"name": "s2zb-e2-qwen-202512101000-" + config.endpoint_tag(run_id)})
    loop.guard, loop.client, loop.clock = guard, Client(), FakeClock()
    loop.events, loop.say, loop.body_sha256 = Events(), (lambda text: None), ZEROS
    loop.detector = driver.clockmod.SleepDetector(clock=loop.clock)
    loop.pending_ambiguous = False
    t0 = loop.clock.time()
    with pytest.raises(driver._Stop) as caught:
        loop._create()
    stop = caught.value
    assert Client.calls == driver.CREATE_THROTTLE_TRIES == 3
    assert stop.reason == "throttled" and stop.reason in constants.REATTEMPT_STOP_REASONS
    assert "429" not in stop.detail and "RunPod refused" not in stop.detail
    assert "the client held the create for RunPod's rate limit 3 time(s)" in stop.detail
    assert "nothing was sent" in stop.detail and stop.detail.endswith(driver.NOTHING_CREATED)
    assert [(t, f.get("action")) for t, f in loop.events.log] == [
        ("create_pending", None), ("throttled", "waited"), ("create_pending", None), ("throttled", "waited"),
        ("create_pending", None), ("throttled", "stopped")]
    assert state.pending_create is None and state.created == []
    assert loop.clock.time() - t0 >= 2 * 61.0  # two waits of min(wait_s, THROTTLE_WAIT_CAP_S)


def _held_creates(monkeypatch, pod: MiniPod, schedule):
    """create_endpoint raises a pre-send Throttled (status None) where `schedule` says "held" and
    otherwise calls the real client method. Returns, per call, (what it did, how many complete
    endpoint lists the pod had answered by then)."""
    real = api.RunPodClient.create_endpoint
    done = []

    def create(self, body):
        what = schedule[len(done)] if len(done) < len(schedule) else "real"
        done.append((what, sum(1 for c in pod.calls if c[0] == "GET" and c[2] == "/v2/serverless")))
        if what == "held":
            raise api.Throttled(90.0, "/v2/serverless")
        return real(self, body)

    monkeypatch.setattr(api.RunPodClient, "create_endpoint", create)
    return done


def test_a_create_held_once_by_the_client_is_sent_again_without_a_list(tmp_path, monkeypatch):
    """[AD83] One pre-send hold: no endpoint list follows it (nothing was sent), the pending create
    is cleared, the create is sent after the wait, and the run completes."""
    bench = Bench(tmp_path)
    done = _held_creates(monkeypatch, bench.pod, ["held"])
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert [what for what, _ in done] == ["held", "real"] and len(bench.pod.requests("POST", "/v2/serverless")) == 1
    assert done[0][1] == done[1][1]  # no list between the hold and the next create
    pending = only(events, "create_pending")
    assert len(pending) == 2 and pending[1]["t_wall"] - pending[0]["t_wall"] >= 90.0
    assert [t["action"] for t in only(events, "throttled")] == ["waited"]
    assert only(events, "create_unknown") == [] and only(events, "stop") == []
    assert only(events, "teardown")[0]["deleted"] is True


def test_a_create_refused_with_429_then_held_twice_names_both_in_its_stop_detail(tmp_path, monkeypatch):
    """[AD83] A 429 answer, then two pre-send holds: the stop is `throttled`, and its detail counts
    the 429 RunPod sent and the two holds the client made apart; nothing was created. The 429 is
    followed by a complete list [AD29]; a hold is not."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["throttled"]
    done = _held_creates(monkeypatch, bench.pod, ["real", "held", "held"])
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert [what for what, _ in done] == ["real", "held", "held"]
    assert len(bench.pod.requests("POST", "/v2/serverless")) == 1
    assert done[1][1] > done[0][1] and done[2][1] == done[1][1]
    (stop,) = only(events, "stop")
    assert stop["reason"] == "throttled"
    assert "RunPod refused the create with HTTP 429 1 time(s)" in stop["detail"]
    assert "the client held the create for RunPod's rate limit 2 time(s)" in stop["detail"]
    assert stop["detail"].endswith(driver.NOTHING_CREATED)
    assert [t["action"] for t in only(events, "throttled")] == ["waited", "waited", "stopped"]
    assert bench.state().created == [] and bench.state().pending_create is None
    assert bench.ledger_run()["stop_reason"] == "throttled"


@pytest.mark.parametrize("fault, reason", [("throttled", "throttled"), ("refused", "create_unknown")])
def test_a_refused_create_whose_list_keeps_failing_keeps_the_pending_create(tmp_path, fault, reason):
    """[AD55] The list that must show nothing was created keeps failing: relist_failed,
    create_unknown (unresolved), the pending create stays for teardown --run, and the run stops
    with throttled after a 429 (RunPod refused it), else with create_unknown."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = [fault]

    def lists_fail_after_the_create(pod, method, path):
        if method == "GET" and path == "/v2/serverless" and pod.requests("POST", "/v2/serverless"):
            return problem(500, "Internal Server Error", "placeholder failure")
        return None

    bench.pod.hooks.append(lists_fail_after_the_create)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == reason
    assert deviations(events, "relist_failed")
    assert "unresolved" in [u["resolution"] for u in only(events, "create_unknown")]
    state = bench.state()
    assert state.pending_create is not None and state.status == "error"
    assert bench.ledger_run()["stop_reason"] == reason


def test_a_relist_adoption_logs_the_endpoint_as_a_get_reads_it_back(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_applied"]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    (created,) = only(bench.events(), "endpoint_created")
    assert created["resolved_by"] == "relist"
    ((_, _, _, body),) = bench.pod.requests("POST", "/v2/serverless")

    def marker(value: str) -> str:
        return "<sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest() + ">"

    redacted_env = {key: marker(value) for key, value in body["env"].items()}
    assert created["response"] == {**body, "id": created["endpoint_id"], "env": redacted_env}  # as a 201 logs it
    first_job = next(i for i, call in enumerate(bench.pod.calls) if call[2].endswith("/run"))
    endpoint_path = f"/v2/serverless/{created['endpoint_id']}"
    reads = [c for c in bench.pod.calls[:first_job] if c[0] == "GET" and c[2] == endpoint_path]
    assert len(reads) == 2  # the adoption's GET, then the verify step's read-back


def test_a_relist_adoption_whose_get_finds_nothing_logs_the_list_row_and_says_so(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_applied"]
    reads = []

    def first_read_is_404(pod, method, path):
        parts = path.split("/")
        if method == "GET" and len(parts) == 4 and parts[3].startswith("bench-endpoint-"):
            reads.append(path)
            if len(reads) == 1:  # the adoption's GET; the verify step's read-back goes through
                return problem(404, "Not Found", "endpoint not found")
        return None

    bench.pod.hooks.append(first_read_is_404)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (created,) = only(events, "endpoint_created")
    assert (created["resolved_by"], created["response_form"]) == ("relist", "list_row")
    assert set(created["response"]) == {"id", "name", "workers"} and created["response"]["id"] == created["endpoint_id"]
    assert only(events, "endpoint_verified")[0]["ok"] is True and only(events, "teardown")[0]["deleted"] is True


# ---------------------------------------------------------------------------------------------
# Run step 13: verify [T4.6]


def test_verify_failure_stops_before_any_job(tmp_path):
    bench = Bench(tmp_path)

    def tampered_read_back(pod, method, path):
        if method == "GET" and path.startswith("/v2/serverless/bench-endpoint-") and not path.endswith("/workers"):
            obj = copy.deepcopy(pod.endpoints.get(path.rsplit("/", 1)[1]))
            if obj is not None:
                obj["flashboot"] = "OFF"
                return reply(200, obj)
        return None

    bench.pod.hooks.append(tampered_read_back)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "endpoint_verified")[0]["ok"] is False
    assert only(events, "stop")[0]["reason"] == "verify_failed"
    assert only(events, "submit") == [] and only(events, "teardown")[0]["deleted"] is True


def test_verify_retries_a_404_read_back_after_5_and_10_seconds(tmp_path):
    bench = Bench(tmp_path)
    reads = []

    def two_404s(pod, method, path):
        parts = path.split("/")
        if method == "GET" and len(parts) == 4 and parts[3].startswith("bench-endpoint-") and len(reads) < 2:
            reads.append(pod.clock.time())
            return problem(404, "Not Found", "endpoint not found")
        return None

    bench.pod.hooks.append(two_404s)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    created, verified = only(events, "endpoint_created")[0], only(events, "endpoint_verified")[0]
    assert verified["ok"] is True and reads[1] - reads[0] == pytest.approx(5.0)
    assert verified["t_wall"] - created["t_wall"] == pytest.approx(15.0)


# ---------------------------------------------------------------------------------------------
# Run steps 15 to 17: jobs and the stop rules [S6, S10, S11, S13, S16, S17, AD12, AD22, AD76, R6]


def test_spend_stop_mid_episode_cancels_the_open_job_and_tears_down(tmp_path):
    bench = Bench(tmp_path, scripts={0: JobScript(queue_s=5.0, run_s=1000.0)})
    projection, reserve = tiny_run_projection(bench)
    cap = round(projection + reserve, 4) + 0.001
    bench.write_plan(arm_cap=cap)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "spend_cap"
    (submit,) = only(events, "submit")
    assert len(bench.pod.requests("POST", f"/cancel/{submit['job_id']}")) == 1
    (done,) = only(events, "job_done")
    assert (done["status"], done["censored"], done["fate"]) == ("CANCELLED", False, "known")
    teardown = only(events, "teardown")[0]
    assert steps_of(teardown)[0] == ("cancel", 200, True) and teardown["deleted"] is True
    assert events[-1]["status"] == "stopped" and bench.state().status == "stopped"
    assert bench.ledger_run()["stop_reason"] == "spend_cap"
    assert bench.ledger_run()["observed_worst_usd"] + reserve >= cap - 1e-9


def test_a_fatal_failure_type_stops_at_once(tmp_path):
    bench = Bench(tmp_path, scripts={0: JobScript(failure="refused")})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    stop = only(events, "stop")[0]
    assert stop["reason"] == "fatal_failure" and "refused" in stop["detail"]
    assert len(only(events, "submit")) == 1 and only(events, "job_done")[0]["failure"]["type"] == "refused"
    assert only(events, "teardown")[0]["deleted"] is True and events[-1]["status"] == "stopped"


def test_three_consecutive_failures_stop_the_run(tmp_path):
    failed = JobScript(status="FAILED", error='{"message": "placeholder failure"}')
    bench = Bench(tmp_path, warm=3, scripts={0: failed, 1: failed, 2: failed})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "stop")[0]["reason"] == "consecutive_failures"
    assert len(only(events, "submit")) == 3  # the fourth job is never sent
    done = only(events, "job_done")
    assert [d["status"] for d in done] == ["FAILED"] * 3
    assert done[0]["error"] == {"message": "placeholder failure"} and done[0]["output"] is None
    assert only(events, "teardown")[0]["deleted"] is True


def test_a_completed_output_that_is_not_the_bench_handlers_stops_the_run(tmp_path):
    """[S16] A COMPLETED output with another handler hash, or another schema, is handler_mismatch."""
    for name, script in (("hash", JobScript(handler_sha256="f" * 64)), ("schema", JobScript(schema="other.v1"))):
        bench = Bench(tmp_path / name, scripts={0: script})
        assert bench.run() == driver.EXIT_FAILED
        events = bench.events()
        (stop,) = only(events, "stop")
        assert stop["reason"] == "handler_mismatch", name
        assert ("ffffffffffff" if name == "hash" else "other.v1") in stop["detail"]
        assert len(only(events, "submit")) == 1 and only(events, "teardown")[0]["deleted"] is True


def test_a_handler_bug_output_carrying_the_payload_hash_stops_with_fatal_failure(tmp_path):
    """[AD87] Step 16g keeps S16 first; the bare handler_bug fallback now carries the source's own
    hash, so it passes S16 and stops by its failure type: handler_bug is fatal."""
    bench = Bench(tmp_path, scripts={0: JobScript(failure="handler_bug", bare=True)})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (done,) = only(events, "job_done")
    assert done["output"]["proc"]["handler_sha256"] == payload.build_payload(bench.paths.handler).sha256
    assert done["output"]["kind"] is None and done["failure"]["type"] == "handler_bug"
    (stop,) = only(events, "stop")
    assert stop["reason"] == "fatal_failure" and "handler_bug" in stop["detail"]
    assert len(only(events, "submit")) == 1 and only(events, "teardown")[0]["deleted"] is True


def test_a_not_ready_output_carrying_the_payload_hash_follows_its_failure_path(tmp_path):
    """[AD87] A not_ready output (bare, the source hash kept) is no handler_mismatch: not_ready is
    not fatal, so it counts as a failed job, and three in a row stop consecutive_failures; one
    not_ready job followed by good jobs lets the run complete."""
    not_ready = JobScript(failure="not_ready", bare=True)
    bench = Bench(tmp_path / "three", warm=3, scripts={0: not_ready, 1: not_ready, 2: not_ready})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert failure_types(events) == ["not_ready"] * 3
    (stop,) = only(events, "stop")
    assert stop["reason"] == "consecutive_failures" and "not_ready" in stop["detail"]
    assert len(only(events, "submit")) == 3
    once = Bench(tmp_path / "once", scripts={0: not_ready})
    assert once.run() == driver.EXIT_OK, once.err.getvalue()
    events = once.events()
    assert failure_types(events)[0] == "not_ready" and only(events, "stop") == []


@pytest.mark.parametrize("failure", ["not_ready", "handler_bug"])
def test_an_output_whose_handler_hash_is_null_still_stops_with_handler_mismatch(tmp_path, failure):
    """[AD87, S16] handler_sha256 is null only when the hash cannot be computed; such a COMPLETED
    output still stops handler_mismatch at once, whatever its failure type."""
    bench = Bench(tmp_path, scripts={0: JobScript(failure=failure, bare=True, null_hash=True)})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "handler_mismatch" and "proc.handler_sha256 None" in stop["detail"]
    assert len(only(events, "submit")) == 1 and only(events, "teardown")[0]["deleted"] is True


def test_a_censored_start_is_cancelled_and_its_episode_ends(tmp_path):
    bench = Bench(tmp_path, censor=120, scripts={0: JobScript(never_start=True)})
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (submit,) = only(events, "submit")  # the warm job of the episode is never sent
    assert len(bench.pod.requests("POST", f"/cancel/{submit['job_id']}")) == 1
    (done,) = only(events, "job_done")
    assert done["censored"] is True and done["status"] == "CANCELLED" and done["pickup_seen"] is False
    assert done["client_terminal_wall"] - submit["submit_wall"] >= 120
    assert only(events, "stop") == [] and only(events, "teardown")[0]["deleted"] is True


def test_a_second_censored_start_stops_the_run_with_censored_twice(tmp_path):
    """[S17, AD22] censored_twice is the capacity stop; there is no `capacity` reason."""
    bench = Bench(tmp_path, gaps="[60, 60]", censor=120,
                  scripts={0: JobScript(never_start=True), 1: JobScript(never_start=True)})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "stop")[0]["reason"] == "censored_twice"
    assert [d["censored"] for d in only(events, "job_done")] == [True, True]
    assert [s["role"] for s in only(events, "submit")] == ["start", "start"]
    assert "capacity" not in constants.STOP_REASONS and "censored_twice" in constants.REATTEMPT_STOP_REASONS


def test_a_failed_cancel_after_the_capacity_censor_stops_with_cancel_failed(tmp_path):
    bench = Bench(tmp_path, censor=120, scripts={0: JobScript(never_start=True)})
    bench.pod.faults["cancel"] = ["error"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "cancel_failed" and deviations(events, "cancel_failed")
    (done,) = only(events, "job_done")  # the teardown's best-effort cancel, fate unknown
    assert done["fate"] == "unknown" and steps_of(only(events, "teardown")[0])[0] == ("cancel", 200, True)
    assert only(events, "spend")[-1]["unknown_fate"] is True


def status_404s_for(job_seq: int, body: dict | None):
    """A MiniPod hook: /status of the job with this job_seq answers 404 (the API's {"error"}
    body, or an edge 404 without it when body is None)."""

    def hook(pod, method, path):
        if "/status/" in path:
            job = pod.jobs.get(path.rsplit("/", 1)[1])
            if job is not None and job["seq"] == job_seq:
                return reply(404, body)
        return None

    return hook


def test_a_warm_job_closed_as_lost_counts_as_a_failed_job_and_the_run_goes_on(tmp_path):
    """[AD12, S6] Five API 404s close a job as lost; a lost warm job is a failed job, not a stop."""
    bench = Bench(tmp_path, gaps="[60, 60]")
    bench.pod.hooks.append(status_404s_for(1, {"error": "job not found"}))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    done = only(events, "job_done")
    assert [(d["job_seq"], d["fate"], d["status"]) for d in done] == [
        (0, "known", "COMPLETED"), (1, "lost", None), (2, "known", "COMPLETED"), (3, "known", "COMPLETED")]
    assert "no longer holds the job" in done[1]["error"]
    lost_reads = [s for s in only(events, "status") if s["job_id"] == done[1]["job_id"]]
    assert [(s["http_status"], s["api_404"]) for s in lost_reads] == [(404, True)]  # logged on change only
    assert len(bench.pod.requests("GET", f"/status/{done[1]['job_id']}")) == constants.STATUS_404_LIMIT
    assert only(events, "stop") == [] and events[-1]["status"] == "completed"


def test_a_start_lost_before_pickup_counts_toward_the_two_start_limit_and_ends_its_episode(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.hooks.append(status_404s_for(0, {"error": "job not found"}))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (done,) = only(events, "job_done")  # the warm job of the episode is skipped
    assert (done["fate"], done["pickup_seen"]) == ("lost", False)
    assert [s["role"] for s in only(events, "submit")] == ["start"]


def test_status_404s_without_the_api_error_body_make_the_fate_unknown_and_stop(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.hooks.append(status_404s_for(0, None))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "status_lost" and "fate is unknown" in stop["detail"]
    reads = [s for s in only(events, "status") if s["http_status"] == 404]
    assert [s["api_404"] for s in reads] == [False]  # logged on change only
    (done,) = only(events, "job_done")
    assert len(bench.pod.requests("GET", f"/status/{done['job_id']}")) == constants.STATUS_404_LIMIT
    assert len(bench.pod.requests("POST", f"/cancel/{done['job_id']}")) == 1  # the teardown's best-effort cancel
    assert done["fate"] == "unknown" and only(events, "spend")[-1]["unknown_fate"] is True


def test_no_status_answer_for_too_long_stops_with_status_lost(tmp_path):
    bench = Bench(tmp_path)

    def status_fails(pod, method, path):
        return job_error(500, "placeholder failure") if "/status/" in path else None

    bench.pod.hooks.append(status_fails)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    (submit,) = only(events, "submit")
    assert stop["reason"] == "status_lost" and "no 200 /status answer" in stop["detail"]
    assert constants.STATUS_LOST_S < stop["t_wall"] - submit["submit_wall"] <= constants.STATUS_LOST_S + 2.0
    assert only(events, "job_done")[0]["fate"] == "unknown"


def test_a_lost_run_answer_stops_with_error_and_a_detail_ending_the_run_answer_was_lost(tmp_path):
    """[S6, AD76] The job may be queued: its fate is unknown, and the stop is a listed re-attempt cause."""
    bench = Bench(tmp_path)
    bench.pod.faults["run"] = ["lost_applied"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "error" and stop["detail"].endswith("the /run answer was lost")
    assert stop["detail"].endswith(driver.LOST_RUN_ANSWER)
    (intent,) = only(events, "submit_intent")
    assert only(events, "submit") == [] and only(events, "submit_refused") == []
    assert only(events, "spend")[-1]["unknown_fate"] is True
    windows = driver.job_windows(events, 5.0)  # the unmatched intent is an unknown-fate job's window [S6]
    ttl, execution = intent["policy"]["ttl"] / 1000.0, intent["policy"]["executionTimeout"] / 1000.0
    assert (intent["submit_wall"], intent["submit_wall"] + ttl + execution + 5.0) in windows
    assert bench.ledger_run()["stop_reason"] == "error"


def test_a_refused_run_request_logs_submit_refused_and_stops(tmp_path):
    """[R6] A 4xx /run answer queued nothing: submit_refused with its status, then stop error."""
    bench = Bench(tmp_path)
    bench.pod.faults["run"] = ["refused"]
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (refused,) = only(events, "submit_refused")
    assert (refused["job_seq"], refused["attempt"], refused["http_status"]) == (0, 1, 400)
    (stop,) = only(events, "stop")
    assert stop["reason"] == "error" and "the /run request was refused (HTTP 400)" in stop["detail"]
    assert only(events, "spend")[-1]["unknown_fate"] is False


def test_a_throttled_run_request_waits_and_is_sent_again(tmp_path):
    """[R6, S15] A 429: submit_refused (429), a throttled event (waited), then a new intent."""
    bench = Bench(tmp_path)
    bench.pod.faults["run"] = ["throttled"]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (refused,) = only(events, "submit_refused")
    assert refused["http_status"] == 429 and refused["attempt"] == 1
    (throttled,) = only(events, "throttled")
    assert throttled["action"] == "waited" and throttled["wait_s"] >= 120
    intents = [i for i in only(events, "submit_intent") if i["job_seq"] == 0]
    assert [i["attempt"] for i in intents] == [1, 2] and intents[1]["submit_wall"] - intents[0]["submit_wall"] >= 120
    submit = only(events, "submit")[0]
    assert submit["attempts"] == 2 and submit["submit_wall"] == intents[1]["submit_wall"]
    assert [w for w in run_polls(events) if intents[0]["t_wall"] < w["t_recv"] < intents[1]["t_wall"]]  # polls go on
    windows = driver.job_windows(events, 5.0)  # the refused attempt adds no window of its own [AD19]
    assert len(windows) == 3 and windows[0] == (only(events, "create_pending")[0]["t_wall"], intents[0]["submit_wall"])


def test_a_throttled_worker_poll_is_skipped_with_a_throttled_event(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["workers"] = ["429"]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    throttled = only(events, "throttled")
    assert throttled and {t["action"] for t in throttled} == {"skipped_poll"}
    assert throttled[0]["path"].endswith("/workers") and throttled[0]["wait_s"] >= 120
    assert only(events, "stop") == [] and only(events, "teardown")[0]["deleted"] is True


def test_worker_polls_blocked_for_ten_minutes_stop_the_run(tmp_path):
    """[S13] Only a usable poll clears the throttle timer; blocked past THROTTLE_STOP_S, the run stops."""
    bench = Bench(tmp_path, gaps="[900]")
    bench.pod.hooks.append(lambda pod, method, path: problem(429, "Too Many Requests", "slow down",
                                                             {"Retry-After": "120"}) if path.endswith("/workers") else None)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "throttled" and "more than 600 s" in stop["detail"]
    assert only(events, "throttled")[-1]["action"] == "stopped" and only(events, "submit") == []


def test_a_throttled_worker_poll_in_a_gap_is_skipped_without_stretching_the_gap(tmp_path):
    """Retry-After 45 s fits the client's own budget (max_api_sleep_s 60); with the 2 s poll budget
    the poll is skipped at once, and the start is sent on time."""
    bench = Bench(tmp_path, gaps="[60]")
    sent: list[float] = []

    def throttle_the_second_poll(pod, method, path):
        if path.endswith("/workers"):
            sent.append(pod.clock.time())
            if len(sent) == 2:
                return problem(429, "Too Many Requests", "slow down", {"Retry-After": "45"})
        return None

    bench.pod.hooks.append(throttle_the_second_poll)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (gap,) = only(events, "gap")
    (submit,) = [s for s in only(events, "submit") if s["role"] == "start"]
    assert submit["submit_wall"] - gap["scheduled_from_wall"] == pytest.approx(60.0)
    throttled = only(events, "throttled")
    assert throttled[0]["wait_s"] == pytest.approx(45.0) and throttled[0]["t_wall"] == pytest.approx(sent[1])
    assert {t["action"] for t in throttled} == {"skipped_poll"}
    assert sent[2] - sent[1] >= 45.0  # later polls are skipped until the Retry-After is over, never slept on
    assert only(events, "stop") == []


def test_worker_status_and_drain_polls_pass_a_two_second_budget(tmp_path, monkeypatch):
    """Polls the run may skip never sleep through a gap; v0.5's drain polls pass max_sleep_s=2 too."""
    bench = Bench(tmp_path)
    seen: list[tuple[str, bool, float | None]] = []
    for name in ("list_workers", "status"):
        original = getattr(api.RunPodClient, name)

        def spy(self, *args, _name=name, _original=original, **kwargs):
            seen.append((_name, kwargs.get("teardown", False), kwargs.get("max_sleep_s")))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(api.RunPodClient, name, spy)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    assert driver.POLL_MAX_SLEEP_S == 2.0
    assert {(name, budget) for name, teardown, budget in seen if not teardown} == {
        ("list_workers", driver.POLL_MAX_SLEEP_S), ("status", driver.POLL_MAX_SLEEP_S)}
    drain = [budget for name, teardown, budget in seen if teardown]
    assert drain and set(drain) == {driver.POLL_MAX_SLEEP_S}


def test_a_throttled_status_poll_is_skipped_and_logged(tmp_path):
    bench = Bench(tmp_path)
    throttled_once: list[str] = []

    def throttle_one_status(pod, method, path):
        if "/status/" in path and not throttled_once:
            throttled_once.append(path)
            return job_error(429, "Too Many Requests", {"Retry-After": "10"})
        return None

    bench.pod.hooks.append(throttle_one_status)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (throttled,) = only(events, "throttled")
    assert throttled["action"] == "skipped_poll" and "/status/" in throttled["path"]
    assert throttled["wait_s"] == pytest.approx(10.0)
    statuses = [s for s in only(events, "status") if s["job_id"] == only(events, "submit")[0]["job_id"]]
    assert statuses[0]["http_status"] == 429 and statuses[0]["t_wall"] == throttled["t_wall"]  # no sleep in the call
    answered = [s for s in statuses if s["http_status"] == 200]
    assert answered[0]["t_wall"] - throttled["t_wall"] >= 10.0  # the next read honours the Retry-After


def test_sigterm_during_an_episode_still_tears_down(tmp_path):
    bench = Bench(tmp_path)
    fired = []

    def sigterm_on_first_status(pod, method, path):
        if "/status/" in path and not fired:
            fired.append(path)
            os.kill(os.getpid(), signal.SIGTERM)
        return None

    bench.pod.hooks.append(sigterm_on_first_status)
    before = signal.getsignal(signal.SIGTERM)
    assert bench.run(install_signals=True) == driver.EXIT_FAILED
    assert signal.getsignal(signal.SIGTERM) is before  # the old handler is back
    events = bench.events()
    stop = only(events, "stop")[0]
    assert stop["reason"] == "signal" and "SIGTERM" in stop["detail"]
    teardown = only(events, "teardown")[0]
    assert steps_of(teardown)[0][0] == "cancel" and teardown["deleted"] is True
    assert only(events, "job_done")[0]["status"] == "CANCELLED"
    assert events[-1]["status"] == "stopped" and bench.state().status == "stopped"


class BrokenStream(io.StringIO):
    def write(self, text):
        raise OSError(5, "Input/output error")


def test_a_closed_terminal_never_breaks_the_run_or_its_teardown(tmp_path):
    bench = Bench(tmp_path)
    assert bench.run(out=BrokenStream(), err=BrokenStream()) == driver.EXIT_OK
    assert only(bench.events(), "teardown")[0]["deleted"] is True


# ---------------------------------------------------------------------------------------------
# Run step 18: worker polls, their cadence and their stop rules [AD3, AD7, AD35, AD61, AD80, AD81]


def listing(rows_for):
    """A MiniPod hook: /workers of a bench endpoint lists rows_for(pod, endpoint, n) when that is
    not None (n counts the hook's polls of live endpoints)."""
    polls = itertools.count(1)

    def hook(pod, method, path):
        if method == "GET" and path.endswith("/workers"):
            endpoint = pod.endpoints.get(path.split("/")[3])
            if endpoint is not None:
                rows = rows_for(pod, endpoint, next(polls))
                if rows is not None:
                    return workers_reply(*rows)
        return None

    return hook


def running_worker(when, gpu_type="NVIDIA A40"):
    """/workers lists one RUNNING worker whenever when(pod, endpoint) is true."""
    return listing(lambda pod, endpoint, n: [{"status": "RUNNING", "gpuTypeId": gpu_type}] if when(pod, endpoint) else None)


def worker_while_draining(gpu_type: str, status="RUNNING", clock=False):
    """Once teardown has set workers.max to 0, /workers lists one worker (status, GPU type and,
    with clock, an up container clock)."""

    def rows(pod, endpoint, n):
        if endpoint["workers"].get("max") != 0:
            return None
        return [{"status": status, "gpuTypeId": gpu_type, **(up_clock(pod) if clock else {})}]

    return listing(rows)


def test_slow_worker_polls_are_drawn_from_the_runs_seeded_generator(tmp_path):
    """[AD61, AD80] Each slow interval is rng.uniform(slow - jitter, slow + jitter), with rng =
    random.Random(slow_poll_seed(run_id)), one draw per slow interval in poll order."""
    bench = Bench(tmp_path, gaps="[300]")
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    seed = events[0]["slow_poll_seed"]
    assert seed == driver.slow_poll_seed(bench.run_id())
    assert seed == int(hashlib.sha256(bench.run_id().encode("utf-8")).hexdigest()[:16], 16)
    submit = only(events, "submit")[0]
    waits = [w["t_recv"] for w in run_polls(events) if w["t_recv"] < submit["submit_wall"]]
    rng = random.Random(seed)
    drawn = [rng.uniform(20.0, 40.0) for _ in waits[1:]]
    assert len(waits) >= 7
    assert [b - a for a, b in zip(waits, waits[1:])] == pytest.approx(drawn)
    assert len({round(d, 6) for d in drawn}) == len(drawn)  # no fixed cadence
    assert driver.slow_poll_seed("e1-schnell-20251210T100000Z") == int(
        hashlib.sha256(b"e1-schnell-20251210T100000Z").hexdigest()[:16], 16)


def test_worker_polls_are_fast_after_a_submit_and_through_a_short_gap(tmp_path):
    """[AD3] poll_workers_fast_s within fast_window_s of the last submit, and between an episode's
    last job and the next submit whenever the next gap is at most fast_window_s; slow otherwise."""
    bench = Bench(tmp_path, gaps="[60, 60, 200]", warm=0, scripts={0: JobScript(run_s=110.0)})
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    submits, done = only(events, "submit"), only(events, "job_done")
    polls = [w["t_recv"] for w in run_polls(events)]

    def between(a, b):
        return [t for t in polls if a <= t < b]

    after_submit = between(submits[0]["submit_wall"], submits[0]["submit_wall"] + 120.0)
    assert len(after_submit) >= 20 and all(b - a == pytest.approx(5.0) for a, b in zip(after_submit, after_submit[1:]))
    short_gap = between(done[0]["client_terminal_wall"], submits[1]["submit_wall"])
    assert any(t >= submits[0]["submit_wall"] + 120.0 for t in short_gap)  # beyond the submit's own window
    assert len(short_gap) >= 5 and all(b - a == pytest.approx(5.0) for a, b in zip(short_gap, short_gap[1:]))
    long_gap = between(submits[1]["submit_wall"] + 120.0, submits[2]["submit_wall"])
    assert len(long_gap) >= 2 and all(20.0 <= b - a <= 40.0 for a, b in zip(long_gap, long_gap[1:]))


def test_a_worker_listed_unhealthy_throughout_is_stopped_by_the_pickup_stall_first(tmp_path):
    """[AD35] UNHEALTHY is awake: listed so at every poll it is confirmed awake 40 s after its first
    listing, and the pickup stall (start_max_s + 300 s = 480 s) fires before the 600 s UNHEALTHY rule."""
    bench = Bench(tmp_path, scripts={0: JobScript(never_start=True)})
    bench.pod.hooks.append(listing(lambda pod, endpoint, n: [{"status": "UNHEALTHY"}] if pod.jobs else None))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    stop = only(events, "stop")[0]
    first = next(w for w in run_polls(events) if w["workers"])
    assert stop["reason"] == "pickup_stall" and 480 < stop["t_wall"] - first["t_recv"] <= 481
    assert only(events, "job_done")[0]["status"] == "CANCELLED" and only(events, "teardown")[0]["deleted"] is True


def test_a_crash_loop_flapping_unhealthy_and_throttled_stops_with_unhealthy(tmp_path):
    """[S11, AD35, AD65] Run step 16f (crash_flapping_10): a THROTTLED listing between two UNHEALTHY
    ones confirms no awake pair, and other states never reset the UNHEALTHY timer, which starts at
    the first usable poll listing it while the job waits; unhealthy is a listed re-attempt cause."""
    bench = Bench(tmp_path, scripts={0: JobScript(never_start=True)})
    bench.pod.hooks.append(listing(lambda pod, endpoint, n: (
        [{"status": "UNHEALTHY" if n % 2 else "THROTTLED"}] if pod.jobs else None)))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    stop = only(events, "stop")[0]
    assert stop["reason"] == "unhealthy" and stop["reason"] in constants.REATTEMPT_STOP_REASONS
    first = next(w for w in run_polls(events) if w["workers"] and w["workers"][0]["status"] == "UNHEALTHY")
    assert 600 < stop["t_wall"] - first["t_recv"] <= 600 + SLOWEST_POLL_S
    assert only(events, "job_done")[0]["status"] == "CANCELLED" and only(events, "teardown")[0]["deleted"] is True


def test_the_pickup_stall_counts_from_the_first_confirmed_awake_pair(tmp_path):
    """[S11, AD7, AD35] stall_from is the P0 of the first pair the driver's AwakeFlags confirm
    after the submit; the stop comes start_max_s + PICKUP_STALL_EXTRA_S later."""
    bench = Bench(tmp_path, scripts={0: JobScript(never_start=True)})
    bench.pod.hooks.append(running_worker(lambda pod, endpoint: bool(pod.jobs)))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "pickup_stall"
    (submit,) = only(events, "submit")
    p0 = next(w["t_recv"] for w in run_polls(events) if w["t_recv"] > submit["submit_wall"] and w["workers"])
    limit = 180 + constants.PICKUP_STALL_EXTRA_S
    assert limit < stop["t_wall"] - p0 <= limit + 1.0
    assert f"start_max_s + {constants.PICKUP_STALL_EXTRA_S:g} s = {limit:g} s" in stop["detail"]
    assert only(events, "job_done")[0]["fate"] == "known" and only(events, "teardown")[0]["deleted"] is True


def test_a_crash_loop_whose_awake_stretches_are_short_confirms_no_pair_and_is_censored(tmp_path):
    """[AD35, AD69] A row awake at one poll and THROTTLED at the next is never confirmed awake, so
    no pickup stall fires; the capacity censor ends the start."""
    bench = Bench(tmp_path, censor=900, scripts={0: JobScript(never_start=True)})
    bench.pod.hooks.append(listing(lambda pod, endpoint, n: (
        [{"status": "RUNNING" if n % 2 else "THROTTLED"}] if pod.jobs else None)))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert only(events, "stop") == []
    (done,) = only(events, "job_done")
    assert done["censored"] is True


def test_a_parked_row_on_another_gpu_type_is_logged_once_and_does_not_stop(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.hooks.append(listing(lambda pod, endpoint, n: [
        {"id": "worker-parked", "status": "INITIALIZING", "gpuTypeId": "NVIDIA RTX A6000"}]))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    outside = deviations(events, "gpu_outside_allowed")
    assert len(outside) == 1 and outside[0]["worker_id"] == "worker-parked"
    assert "worker-parked" not in outside[0]["detail"] and only(events, "stop") == []


def test_a_running_worker_on_an_excluded_gpu_type_stops_the_run(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.hooks.append(running_worker(lambda pod, endpoint: bool(pod.jobs), gpu_type="NVIDIA RTX A6000"))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "stop")[0]["reason"] == "unexpected_gpu"
    assert only(events, "teardown")[0]["deleted"] is True


def test_a_status_unreliable_poll_counts_as_failed_and_is_logged(tmp_path):
    """Two RUNNING rows with workers_max 1: the poll is status-unreliable [S3]."""
    bench = Bench(tmp_path)
    bench.pod.hooks.append(listing(lambda pod, endpoint, n: (
        [{"id": "worker-a", "status": "RUNNING"}, {"id": "worker-b", "status": "RUNNING"}] if n == 2 else None)))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    flagged = [w for w in run_polls(events) if w["status_unreliable"]]
    assert len(flagged) == 1 and flagged[0]["n_running"] == 2
    assert len(deviations(events, constants.STATUS_UNRELIABLE)) == 1
    assert events[-1]["status_unreliable_polls"] == 1


def test_an_unknown_key_or_status_is_logged_once_as_shape_novelty(tmp_path):
    """[A6] The key goes into `field`, never into the detail."""
    bench = Bench(tmp_path)
    bench.pod.hooks.append(listing(lambda pod, endpoint, n: [{"status": "WARMING", "placeholderField": 1}]))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    novel = {(d["body_type"], d["field"]) for d in deviations(events, "shape_novelty")}
    assert novel == {("worker_row", "placeholderField"), ("worker_row", "WARMING")}
    assert all("placeholderField" not in d["detail"] for d in deviations(events, "shape_novelty"))
    assert "placeholderField" in events[-1]["fingerprints"]["worker_row"]


SCALE_DOWN_THRESHOLD_S = 5 + constants.IDLE_TOLERANCE_S + 300  # idle timeout + tolerance + scale_down_stop_s
SLOWEST_POLL_S = 30.0 + 10.0  # poll_workers_slow_s + poll_workers_slow_jitter_s [AD81]


def test_a_worker_still_running_past_the_scale_down_threshold_stops_the_run_and_is_torn_down(tmp_path):
    """PROTOCOL 6: with no job open, a worker confirmed awake more than idle + 2 s + 300 s after the
    last job ended stops the run (no_scale_down) inside the 600 s gap."""
    bench = Bench(tmp_path, gaps="[60, 600]", warm=0)
    bench.pod.hooks.append(running_worker(lambda pod, endpoint: bool(pod.jobs)))  # never scales down
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "no_scale_down" and f"= {SCALE_DOWN_THRESHOLD_S:g} s" in stop["detail"]
    (done,) = only(events, "job_done")
    idle_s = stop["t_wall"] - done["client_terminal_wall"]
    assert SCALE_DOWN_THRESHOLD_S < idle_s <= SCALE_DOWN_THRESHOLD_S + SLOWEST_POLL_S  # [AD81]
    assert [s["episode"] for s in only(events, "submit")] == [0]  # stopped inside the gap, before episode 1
    gap_polls = [w for w in run_polls(events) if done["seq"] < w["seq"] < stop["seq"]]
    assert gap_polls and all(w["workers"][0]["status"] == "RUNNING" for w in gap_polls)
    assert gap_polls[-1]["t_wall"] == stop["t_wall"]  # the poll that saw it fired the rule
    (teardown,) = only(events, "teardown")
    assert teardown["deleted"] is True and stop["seq"] < teardown["seq"]
    assert [c[3] for c in bench.pod.requests("PATCH")] == [{"workers": {"min": 0, "max": 0, "idleTimeout": 5}}]
    assert len(bench.pod.requests("DELETE")) == 1 and bench.state().deleted_ids() == bench.state().created_ids()
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "stopped"
    assert bench.state().status == "stopped" and bench.ledger_run()["status"] == "stopped"


def test_before_the_first_job_the_scale_down_rule_counts_from_verification(tmp_path):
    """mark_idle(now) right after endpoint_verified: a worker RUNNING through episode 0's 600 s wait
    stops the run once the threshold has passed since verification, before any job is sent."""
    bench = Bench(tmp_path, gaps="[600]")
    bench.pod.hooks.append(running_worker(lambda pod, endpoint: not pod.jobs))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "no_scale_down"
    (verified,) = only(events, "endpoint_verified")
    idle_s = stop["t_wall"] - verified["t_wall"]
    assert SCALE_DOWN_THRESHOLD_S < idle_s <= SCALE_DOWN_THRESHOLD_S + SLOWEST_POLL_S  # [AD81]
    assert only(events, "submit") == [] and only(events, "gap") == []
    assert only(events, "teardown")[0]["deleted"] is True and events[-1]["status"] == "stopped"


# ---------------------------------------------------------------------------------------------
# Markers, the cap update and the balance [AD13, AD14, AD16, AD44, AD55, S14]


def on_first_poll_after_create(action):
    """A MiniPod hook: runs action(pod) once, at the first /workers poll of the run."""
    done = []

    def hook(pod, method, path):
        if method == "GET" and path.endswith("/workers") and not done:
            done.append(True)
            action(pod)
        return None

    return hook


def test_a_marker_set_during_a_gap_stops_the_run_before_its_jobs(tmp_path):
    """[AD13, AD44] The marker check after the gap wait stops the run (`marker`); the stop event
    names the markers, and wrap-up records them as the ledger's stop_marker_ids."""
    bench = Bench(tmp_path)

    def add_marker(pod):
        with guards.Ledger.transaction(bench.paths.ledger) as ledger:
            ledger.add_marker("production_changed", account_label="acct1", run_id=bench.seeds[0],
                              t_wall=pod.clock.time(), detail="placeholder")

    bench.pod.hooks.append(on_first_poll_after_create(add_marker))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "marker" and "M1 (production_changed" in stop["detail"]
    assert stop["markers"] == [{"marker_id": "M1", "reason": "production_changed", "run_id": bench.seeds[0]}]
    assert only(events, "submit") == [] and only(events, "teardown")[0]["deleted"] is True
    run = bench.ledger_run()
    assert (run["status"], run["stop_reason"], run["stop_marker_ids"]) == ("stopped", "marker", ["M1"])
    ledger = bench.ledger()
    assert ledger.counted_attempts("E1", "schnell") == 0  # stopped by another run's marker [AD44]
    assert ledger.next_attempt("E1", "schnell") == 2


def test_the_cap_update_before_an_episode_lowers_the_cap_when_an_earlier_bill_arrives(tmp_path):
    """[AD13, AD16] A bill read of an earlier run during this run changes its commitment; the cap
    update after the gap wait (both caps from committed(now)) stops the run before its jobs."""
    bench = Bench(tmp_path)
    earlier = bench.seed_run("E1")

    def bill_arrives(pod):
        with guards.Ledger.transaction(bench.paths.ledger) as ledger:
            ledger.record_bill(earlier, read_wall=pod.clock.time(), amounts=guards.BillAmounts(0.48, 0.48, 0, 0, 0),
                               floor_usd=0.0, settled=False)

    bench.pod.hooks.append(on_first_poll_after_create(bill_arrives))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "spend_cap" and "cap $0.0200" in stop["detail"]
    assert events[0]["caps"]["arm_remaining_usd"] == pytest.approx(0.5 - 0.02)
    assert only(events, "submit") == [] and only(events, "teardown")[0]["deleted"] is True


def drop_balance_on_create(bench: Bench, drop: float):
    def hook(pod, method, path):
        if method == "POST" and path == "/v2/serverless":
            pod.balance = 100.0 - drop
        return None

    bench.pod.hooks.append(hook)


def test_a_balance_drop_stops_everything_with_a_marker(tmp_path):
    """[S14, AD14] The drop is judged against arm cap + production_spend_usd_per_h x hours since
    preflight's read (not the production reserve); balance_drop adds a marker."""
    bench = Bench(tmp_path)
    drop_balance_on_create(bench, 1.2)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "balance_drop" and stop["detail"] == guards.BALANCE_DROP_DETAIL  # [AD126]
    assert "$1.20" in bench.out.getvalue()
    assert only(events, "submit") == [] and only(events, "teardown")[0]["deleted"] is True
    (marker,) = bench.ledger().markers
    assert (marker["reason"], marker["run_id"]) == ("balance_drop", bench.run_id())
    assert only(events, "marker")[0]["marker_id"] == marker["id"]
    assert ("marker", {"arm": "E1", "model": "schnell", "status": "balance_drop"}) in bench.notes


def test_the_balance_rule_counts_production_spend_from_preflights_balance_read(tmp_path):
    """[AD55] t_start is the time of preflight's balance read: an hour spent in preflight after it
    allows another production_spend_usd_per_h (1.0) of drop."""
    bench = Bench(tmp_path)
    drop_balance_on_create(bench, 1.2)
    bench.pod.hooks.append(lambda pod, method, path: pod.clock.advance(3600.0) if path == "/v2/billing/serverless"
                           else None)  # the history alarm's read comes after the balance read
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert only(events, "stop") == [] and bench.ledger().markers == []
    balance_reads = bench.pod.requests("GET", "/billing/balance")
    assert len(balance_reads) == 2  # preflight's, then one before the episode


def test_an_unreadable_balance_logs_balance_unavailable_once(tmp_path):
    bench = Bench(tmp_path, gaps="[60, 60]")

    def balance_fails_after_create(pod, method, path):
        if path == "/v2/billing/balance" and pod.requests("POST", "/v2/serverless"):
            return problem(500, "Internal Server Error", "placeholder failure")
        return None

    bench.pod.hooks.append(balance_fails_after_create)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    assert len(deviations(bench.events(), "balance_unavailable")) == 1


# ---------------------------------------------------------------------------------------------
# Host sleep and wall-clock steps [S15]


def on_poll_after_first_episode(action):
    done = []

    def hook(pod, method, path):
        if (method == "GET" and path.endswith("/workers") and not done and len(pod.jobs) == 2
                and all(pod._phase(job) == "COMPLETED" for job in pod.jobs.values())):
            done.append(True)
            action(pod)
        return None

    return hook


def test_host_sleep_during_a_gap_flags_the_episode(tmp_path):
    bench = Bench(tmp_path, gaps="[60, 60]")
    bench.pod.hooks.append(on_poll_after_first_episode(lambda pod: pod.clock.host_sleep(600.0)))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    gap = only(events, "gap")[1]
    assert gap["episode"] == 1 and gap["host_sleep_s"] == pytest.approx(600.0)
    assert gap["within_tolerance"] is False and gap["actual_s"] >= 600
    sleep = deviations(events, "host_sleep")
    assert sleep and sleep[0]["episode"] == 1 and deviations(events, "gap_tolerance")[0]["episode"] == 1


def test_a_backward_wall_clock_step_during_a_gap_flags_the_episode(tmp_path):
    bench = Bench(tmp_path, gaps="[60, 60]")
    bench.pod.hooks.append(on_poll_after_first_episode(lambda pod: pod.clock.step_wall(-30.0)))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    gap = only(events, "gap")[1]
    assert gap["clock_step_s"] == pytest.approx(30.0)
    assert [d["episode"] for d in deviations(events, "clock_step")] == [1]


# ---------------------------------------------------------------------------------------------
# The CUDA-fault pause and the failure streak [HD1, PROTOCOL 6]


def test_a_cuda_fault_pauses_the_next_submit_and_process_faulted_pauses_too(tmp_path):
    """Run step 16a: no submit until CUDA_FAULT_EXIT_DELAY_S + CUDA_FAULT_PAUSE_MARGIN_S after a
    cuda_fault, cuda_oom or process_faulted job; process_faulted never stops a 1 + 3 episode."""
    faulted = JobScript(failure="process_faulted")
    bench = Bench(tmp_path, warm=3, scripts={1: JobScript(failure="cuda_fault"), 2: faulted, 3: faulted})
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert only(events, "stop") == [] and events[-1]["status"] == "completed"
    assert failure_types(events) == [None, "cuda_fault", "process_faulted", "process_faulted"]
    done = {d["job_seq"]: d for d in only(events, "job_done")}
    submits = {s["job_seq"]: s for s in only(events, "submit")}
    pauses = deviations(events, "cuda_fault_pause")
    assert len(pauses) == 2 and done[1]["seq"] < pauses[0]["seq"] < submits[2]["seq"]
    assert "job 1" in pauses[0]["detail"] and "cuda_fault" in pauses[0]["detail"]
    assert driver.CUDA_FAULT_PAUSE_S == constants.CUDA_FAULT_EXIT_DELAY_S + constants.CUDA_FAULT_PAUSE_MARGIN_S
    for after, before in ((1, 2), (2, 3)):  # on the injected clock
        waited = submits[before]["submit_wall"] - done[after]["client_terminal_wall"]
        assert driver.CUDA_FAULT_PAUSE_S <= waited < driver.CUDA_FAULT_PAUSE_S + 1.0
    assert [w for w in run_polls(events) if pauses[0]["seq"] < w["seq"] < submits[2]["seq"]]  # polls go on


def test_process_faulted_neither_counts_toward_nor_resets_the_failure_streak(tmp_path):
    failed = JobScript(status="FAILED", error='{"message": "placeholder failure"}')
    bench = Bench(tmp_path, warm=3, scripts={0: failed, 1: JobScript(failure="process_faulted"), 2: failed, 3: failed})
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "consecutive_failures" and "3 failed jobs in a row (last: job 3," in stop["detail"]
    assert len(only(events, "submit")) == 4  # counted, the streak would stop after job 2; reset, never
    assert len(deviations(events, "cuda_fault_pause")) == 1  # before job 2


def test_a_cuda_fault_holds_back_a_zero_gap_episode_and_its_gap_is_flagged(tmp_path):
    bench = Bench(tmp_path, warm=1, noop=1, scripts={1: JobScript(failure="cuda_fault")})
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (pause,) = deviations(events, "cuda_fault_pause")
    noop_gap = only(events, "gap")[-1]
    assert noop_gap["episode"] == 1 and noop_gap["target_s"] == 0.0 and pause["seq"] < noop_gap["seq"]
    assert noop_gap["actual_s"] == pytest.approx(driver.CUDA_FAULT_PAUSE_S)
    assert noop_gap["within_tolerance"] is False and deviations(events, "gap_tolerance")
    assert [s["role"] for s in only(events, "submit")] == ["start", "warm", "noop"]


def test_a_gap_longer_than_the_cuda_fault_pause_covers_it_without_a_deviation(tmp_path):
    bench = Bench(tmp_path, gaps="[60, 60]", warm=1, scripts={1: JobScript(failure="cuda_fault")})
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert deviations(events, "cuda_fault_pause") == []
    assert [g["within_tolerance"] for g in only(events, "gap")] == [None, True]  # a first start has no idle gap


def test_the_handlers_exit_delay_equals_the_constant_the_pause_is_built_on():
    """The handler cannot import s2zbench, so its copy is read with ast and compared [HD1]."""
    tree = ast.parse((REPO / "handler" / "bench_handler.py").read_text(encoding="utf-8"))
    values = [node.value.value for node in tree.body
              if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant)
              and any(isinstance(t, ast.Name) and t.id == "CUDA_FAULT_EXIT_DELAY_S"
                      for t in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    assert values == [constants.CUDA_FAULT_EXIT_DELAY_S] == [driver.CUDA_FAULT_EXIT_DELAY_S]
    assert driver.CUDA_FAULT_PAUSE_S > driver.CUDA_FAULT_EXIT_DELAY_S
    assert driver.CUDA_FAULT_TYPES == {"cuda_fault", "cuda_oom"}
    assert driver.PAUSE_FAILURE_TYPES == {"cuda_fault", "cuda_oom", "process_faulted"}


def test_a_refresh_worker_output_is_logged_as_a_deviation(tmp_path):
    bench = Bench(tmp_path, scripts={1: JobScript(status="COMPLETED", failure="cuda_oom", refresh_worker=True)})
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    (dev,) = deviations(bench.events(), "refresh_worker")
    assert "job 1" in dev["detail"] and "cuda_oom" in dev["detail"] and dev["episode"] == 0


# ---------------------------------------------------------------------------------------------
# One rate rule (costmodel.pool_rates) and the projection argument [PROTOCOL 4, AD15]


def test_an_unpriced_excluded_type_is_recorded_once_and_the_run_proceeds(tmp_path):
    bench = Bench(tmp_path)
    set_price(bench, "NVIDIA RTX A6000", None)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    start = events[0]
    assert start["rates"] == pytest.approx({"NVIDIA A40": A40_RATE})
    assert start["unpriced_types"] == ["NVIDIA RTX A6000"] and start["worst_rate_usd_s"] == pytest.approx(A40_RATE)
    assert start["rates_sha256"] == costmodel.rates_sha256(start["rates"])
    (unpriced,) = deviations(events, "unpriced_excluded_type")
    assert unpriced["seq"] == start["seq"] + 1 and "NVIDIA RTX A6000" in unpriced["detail"]
    assert "recorded: NVIDIA RTX A6000" in bench.out.getvalue()  # preflight's rates line names it
    assert only(events, "teardown")[0]["deleted"] is True


def test_a_priced_excluded_type_dearer_than_the_allowed_one_sets_every_bound(tmp_path):
    bench = Bench(tmp_path)
    set_price(bench, "NVIDIA RTX A6000", 1.50)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    start, plan, worst = events[0], bench.plan(), 1.50 / 3600.0
    assert start["worst_rate_usd_s"] == pytest.approx(worst) and start["unpriced_types"] == []
    assert start["projected_worst_usd"] == pytest.approx(tiny_run_projection(bench, rate=worst)[0])
    admits = [s for s in only(events, "spend") if s["exposure_usd"] is not None]
    assert admits[0]["exposure_usd"] == pytest.approx(costmodel.exposure_usd("start", plan.models["schnell"], 5,
                                                                             worst, 1.1, 5))
    assert deviations(events, "unpriced_excluded_type") == []


@pytest.mark.parametrize("bill_initializing", [True, False])
def test_the_projection_carries_the_prestage_term_only_while_bill_initializing(tmp_path, bill_initializing):
    """[AD15] With bill_initializing true the live bound may count a pre-staging row, so the
    projection includes prestage_s at the worst rate; with it false, it does not."""
    bench = Bench(tmp_path, bill_initializing=bill_initializing, prestage=300)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    start = bench.events()[0]
    plan = bench.plan()
    episodes = config.schedule("E1", plan)
    with_term = costmodel.projected_run(episodes, plan.models["schnell"], 5, A40_RATE, 1.1, 5, prestage_s=300.0,
                                        workers_max=1).usd
    without = costmodel.projected_run(episodes, plan.models["schnell"], 5, A40_RATE, 1.1, 5, prestage_s=0.0,
                                      workers_max=1).usd
    assert with_term > without
    assert start["projected_worst_usd"] == pytest.approx(with_term if bill_initializing else without)
    assert start["globals"]["bill_initializing"] is bill_initializing


def test_the_drain_reserve_refuses_a_later_job_that_the_cap_alone_would_admit(tmp_path):
    """The run's own guard carries the reserve into every admit: the first job overruns its worst
    case (a RUNNING worker listed, so no time is proven unbilled), and the warm job fits the cap
    alone but not the cap less the reserve. The cap comes from a dry run of the same scenario,
    which polls on the same seeded cadence."""
    scripts = {0: JobScript(queue_s=300.0, run_s=100.0)}

    def scenario(path: Path, cap: float) -> Bench:
        bench = Bench(path, arm_cap=cap, scripts=scripts)
        bench.pod.hooks.append(running_worker(lambda pod, endpoint: any(
            pod._phase(job) in ("IN_QUEUE", "IN_PROGRESS") for job in pod.jobs.values())))
        return bench

    dry = scenario(tmp_path / "dry", 1.0)
    assert dry.run() == driver.EXIT_OK, dry.err.getvalue()
    admit = [s for s in only(dry.events(), "spend") if s["exposure_usd"] is not None][1]
    observed, exposure, reserve = admit["observed_usd"], admit["exposure_usd"], admit["drain_reserve_usd"]
    cap = round(observed + reserve + exposure / 2, 6)
    bench = scenario(tmp_path / "real", cap)
    projection, _ = tiny_run_projection(bench)
    assert projection + reserve <= cap  # preflight passes
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "admit_denied" and "teardown-drain reserve" in stop["detail"]
    assert [s["role"] for s in only(events, "submit")] == ["start"]  # the warm job was never sent
    refused = events[events.index(stop) - 1]  # the admit check logs its spend line, then refuses
    assert refused["type"] == "spend" and refused["exposure_usd"] is not None and refused["final"] is False
    assert refused["drain_reserve_usd"] == pytest.approx(reserve)  # the event alone reconstructs the refusal
    assert refused["observed_usd"] + refused["exposure_usd"] <= cap  # the cap alone would admit it
    assert refused["observed_usd"] + refused["exposure_usd"] + refused["drain_reserve_usd"] > cap
    assert only(events, "teardown")[0]["deleted"] is True and events[-1]["status"] == "stopped"


# ---------------------------------------------------------------------------------------------
# Run steps 20 to 23: teardown, close-out, the re-list and wrap-up [T1-T8, AD24, AD45, R16]


@pytest.mark.parametrize("fault", ["lost_applied", "lost_not_applied"])
def test_teardown_rereads_after_a_lost_delete_and_finishes(tmp_path, fault):
    """[AD45] A DELETE whose answer was lost keeps its delete_sent entry, so the next GET's API 404
    goes to the proof, never to the vanished path."""
    bench = Bench(tmp_path)
    bench.pod.faults["delete"] = [fault]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    teardown = only(bench.events(), "teardown")[0]
    steps = steps_of(teardown)
    lost = steps.index(("delete", None, False))
    if fault == "lost_applied":
        assert steps[lost + 1:] == [("get", 404, True), ("list", 200, True)]
    else:
        assert steps[lost + 1:] == [("get", 200, True), ("delete", 204, True), ("get", 404, True), ("list", 200, True)]
    assert teardown["deleted"] is True and teardown["vanished"] is False and teardown["attempts"] == 2
    gap = teardown["steps"][lost + 1]["t_wall"] - teardown["steps"][lost]["t_wall"]
    assert gap >= constants.TEARDOWN_RETRY_S[0]  # the spaced wait, never at once
    state = bench.state()
    assert state.deleted_ids() == state.created_ids() and state.vanished == []
    assert [e["answered_status"] for e in state.delete_sent] == ([None] if fault == "lost_applied" else [None, 204])
    assert len(bench.pod.requests("DELETE")) == (1 if fault == "lost_applied" else 2)


def test_delete_sent_is_saved_before_the_delete_reaches_the_transport(tmp_path):
    """[AD45] on_send records delete_sent (no answer yet) in the state file right before the DELETE."""
    bench = Bench(tmp_path)
    seen = []

    def check_state_on_delete(pod, method, path):
        if method == "DELETE":
            (state_file,) = (bench.paths.state / "runs").glob("e1-*.json")
            state = guards.RunState.load(state_file)
            seen.append([(e["endpoint_id"], e["answered_status"]) for e in state.delete_sent])
        return None

    bench.pod.hooks.append(check_state_on_delete)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    endpoint_id = next(iter(bench.state().created_ids()))
    assert seen == [[(endpoint_id, None)]]
    assert [(e["endpoint_id"], e["answered_status"]) for e in bench.state().delete_sent] == [(endpoint_id, 204)]


def test_a_404_for_an_endpoint_sent_no_delete_marks_it_vanished_and_the_run_ends_in_error(tmp_path):
    """[T4.1, AD24] RunPod also answers 404 for an endpoint it lost track of: no proof, the id
    stays alive until `teardown --run --accept-vanished`."""
    bench = Bench(tmp_path)

    def gone_before_teardown(pod, method, path):
        parts = path.split("/")
        if (method == "GET" and len(parts) == 4 and parts[3].startswith("bench-endpoint-") and pod.jobs
                and all(pod._phase(job) == "COMPLETED" for job in pod.jobs.values()) and len(pod.jobs) == 2):
            pod.endpoints.pop(parts[3], None)
            return problem(404, "Not Found", "endpoint not found")
        return None

    bench.pod.hooks.append(gone_before_teardown)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (teardown,) = only(events, "teardown")
    assert steps_of(teardown) == [("get", 404, True)]
    assert (teardown["vanished"], teardown["deleted"], teardown["proof"]) == (True, False, None)
    (vanished,) = deviations(events, "vanished")
    assert f"teardown --run {bench.run_id()} --accept-vanished" in vanished["detail"]
    assert bench.pod.requests("DELETE") == []
    state = bench.state()
    assert state.vanished_ids() == state.created_ids() and state.deleted == [] and state.status == "error"
    assert deviations(events, "teardown_incomplete") and events[-1]["status"] == "error"
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete"]
    assert bench.ledger_run()["observed_final"] is False


def test_a_refused_patch_is_logged_and_the_delete_still_follows(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["patch"] = ["refused"]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (dev,) = deviations(events, "patch_refused")
    assert "HTTP 403" in dev["detail"]
    teardown = only(events, "teardown")[0]
    assert ("patch", 403, False) in steps_of(teardown) and teardown["deleted"] is True


@pytest.mark.parametrize("fault, kind", [("refused", "teardown_error"), ("unavailable", None)])
def test_a_refused_or_failed_delete_is_retried_after_the_spaced_wait(tmp_path, fault, kind):
    bench = Bench(tmp_path)
    bench.pod.faults["delete"] = [fault]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    teardown = only(events, "teardown")[0]
    assert teardown["deleted"] is True and teardown["attempts"] == 2 and len(bench.pod.requests("DELETE")) == 2
    assert [d["kind"] for d in only(events, "deviation")] == ([kind] if kind else [])


def test_an_endpoint_listed_again_after_its_deletion_leaves_the_teardown_unfinished(tmp_path):
    """[T8, T4.3] The after-teardown list shows a deleted id again: error, a teardown_incomplete
    marker, and the next preflight refuses on deleted_but_listed until teardown --run re-opens it."""
    bench = Bench(tmp_path)
    stash: dict[str, dict] = {}
    lists_after_delete = []

    def reappears(pod, method, path):
        parts = path.split("/")
        if method == "DELETE" and len(parts) == 4:
            stash[parts[3]] = copy.deepcopy(pod.endpoints[parts[3]])
        if method == "GET" and path == "/v2/serverless" and stash:
            lists_after_delete.append(path)
            if len(lists_after_delete) == 2:  # the T5 list passes; the after-teardown list shows it
                pod.endpoints.update(copy.deepcopy(stash))
        return None

    bench.pod.hooks.append(reappears)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "teardown")[0]["deleted"] is True
    (dev,) = deviations(events, "teardown_incomplete")
    assert "confirmed deleted are listed again" in dev["detail"]
    assert events[-1]["status"] == "error" and events[-1]["teardown_ok"] is False
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete"]
    assert "TEARDOWN DID NOT FINISH" in bench.err.getvalue()


def test_a_change_to_the_production_endpoints_sets_the_production_changed_marker(tmp_path):
    """[L10, T8] Compared with the run's snapshot after teardown; the deviation is count-only."""
    bench = Bench(tmp_path)

    def change_production(pod, method, path):
        if method == "POST" and path == "/v2/serverless":
            pod.endpoints[PROD_IDS[0]]["workers"] = {"min": 0, "max": 3}
        return None

    bench.pod.hooks.append(change_production)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()  # the run itself finished
    events = bench.events()
    (dev,) = deviations(events, "production_changed")
    assert dev["detail"].startswith("1 change(s)") and PROD_IDS[0] not in dev["detail"]
    assert [m["reason"] for m in bench.ledger().markers] == ["production_changed"]
    assert only(events, "marker")[0]["reason"] == "production_changed"
    assert ("marker", {"arm": "E1", "model": "schnell", "status": "production_changed"}) in bench.notes


@pytest.mark.parametrize("bill_initializing, drain_s", [(True, 120.0), (False, 0.0)])
def test_the_runs_teardown_drains_with_the_runs_own_settings(tmp_path, bill_initializing, drain_s):
    """[R16] An up INITIALIZING row is possibly billing only with bill_initializing true; the run's
    Teardown is built with the run's own setting."""
    bench = Bench(tmp_path, bill_initializing=bill_initializing)
    bench.pod.hooks.append(worker_while_draining("NVIDIA A40", status="INITIALIZING", clock=True))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    teardown = only(bench.events(), "teardown")[0]
    assert teardown["drain_s"] == pytest.approx(drain_s) and teardown["deleted"] is True
    assert ("drain", 200, not bill_initializing) in steps_of(teardown)


def test_a_running_worker_during_the_teardown_drain_does_not_fire_the_scale_down_rule(tmp_path):
    """begin_teardown() first: max 0 leaves the worker RUNNING while it drains, past the threshold."""
    bench = Bench(tmp_path, drain=400)
    bench.pod.hooks.append(worker_while_draining("NVIDIA A40"))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert only(events, "stop") == []
    last_done = only(events, "job_done")[-1]
    late = [w for w in drain_polls(events) if w["t_wall"] - last_done["client_terminal_wall"] > SCALE_DOWN_THRESHOLD_S]
    assert late and all(w["workers"][0]["status"] == "RUNNING" for w in late)
    assert only(events, "teardown")[0]["deleted"] is True and events[-1]["status"] == "completed"


def endpoint_visible_after_delete(reads: int):
    """An endpoint's GET keeps answering 200 for `reads` reads after its DELETE, then 404."""
    stash: dict[str, dict] = {}
    left = [reads]

    def hook(pod, method, path):
        parts = path.split("/")
        if len(parts) != 4 or parts[2] != "serverless":
            return None
        endpoint_id = parts[3]
        if method == "DELETE" and endpoint_id in pod.endpoints:
            stash[endpoint_id] = copy.deepcopy(pod.endpoints[endpoint_id])
        elif method == "GET" and endpoint_id in stash and endpoint_id not in pod.endpoints and left[0] > 0:
            left[0] -= 1
            return reply(200, stash[endpoint_id])
        return None

    return hook


def test_teardown_ends_with_close_out_and_a_final_spend_event_that_covers_the_drain_to_the_404(tmp_path, monkeypatch):
    """PROTOCOL 6: the bound adds the time from the last poll to the confirmed deletion. The worker
    stays RUNNING from the PATCH until the endpoint is gone, two reads after its DELETE."""
    bench = Bench(tmp_path)
    bench.pod.hooks.append(worker_while_draining("NVIDIA A40"))
    bench.pod.hooks.append(endpoint_visible_after_delete(2))
    calls = []
    original = guards.SpendGuard.close_out

    def spy(self, t_wall):
        before = self.worker_usd
        result = original(self, t_wall)
        calls.append((t_wall, before, self.worker_usd))
        return result

    monkeypatch.setattr(guards.SpendGuard, "close_out", spy)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (teardown,) = only(events, "teardown")
    *during, final = only(events, "spend")
    assert final["final"] is True and not any(s["final"] for s in during)
    assert teardown["seq"] < final["seq"] and events[final["seq"]]["type"] == "run_end"  # the next event
    ((t_close, before, after),) = calls  # once, as teardown ended
    assert t_close == final["t_wall"] >= teardown["t_wall"]  # after the 404 proof
    gets = [s for s in steps_of(teardown) if s[0] == "get"]
    assert gets[-3:] == [("get", 200, True)] * 2 + [("get", 404, True)]
    polls = drain_polls(events)
    tail_s = t_close - polls[-1]["t_wall"]
    assert tail_s == pytest.approx(driver.DRAIN_POLL_S + 2 * driver.DELETE_POLL_S)
    rate = events[0]["worst_rate_usd_s"]
    assert after - before == pytest.approx(tail_s * rate)  # the last drain poll listed one billable worker
    assert final["worker_usd"] == pytest.approx(after) and final["basis"] == "workers"
    scripted_s = 2 * JobScript().run_s + (t_close - polls[0]["t_wall"])
    assert final["observed_usd"] >= scripted_s * rate
    assert bench.ledger_run()["observed_worst_usd"] == pytest.approx(final["observed_usd"])


def test_teardown_drain_polls_count_toward_the_spend_bound(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.hooks.append(worker_while_draining("NVIDIA A40"))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    (teardown,) = only(events, "teardown")
    assert ("drain", 200, False) in steps_of(teardown) and teardown["deleted"] is True
    drain_s = bench.plan().global_.teardown_drain_s
    assert teardown["drain_s"] == pytest.approx(drain_s)
    assert len(drain_polls(events)) >= drain_s / driver.DRAIN_POLL_S
    drain_usd = drain_s * events[0]["worst_rate_usd_s"]
    *during, final = only(events, "spend")
    assert during[-1]["observed_usd"] < drain_usd  # what the jobs alone account for
    assert final["final"] is True and final["observed_usd"] >= drain_usd  # the drain's worker time came on top
    assert bench.ledger_run()["observed_worst_usd"] == pytest.approx(final["observed_usd"])


def test_a_running_worker_on_an_excluded_type_during_the_drain_stops_the_run_and_teardown_finishes(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.hooks.append(worker_while_draining("NVIDIA RTX A6000"))
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")  # logged once, however many drain polls see it
    assert stop["reason"] == "unexpected_gpu" and stop["detail"].endswith("(seen by teardown)")
    (teardown,) = only(events, "teardown")
    assert teardown["deleted"] is True and stop["seq"] < teardown["seq"]
    assert len(only(events, "submit")) == 2  # the schedule had completed before the teardown
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "stopped"
    assert bench.state().status == "stopped" and bench.ledger_run()["status"] == "stopped"


# ---------------------------------------------------------------------------------------------
# E2-E4: the confirmatory freeze, its ledger record and a moved tag [ST3, AD1, AD49, AD67]


def freeze_of(bench: Bench, *, tag_commit: str = TAG_COMMIT, changed=()) -> dict:
    """A confirmatory freeze as gates.git_provenance builds it: the tag, its commit, the working
    PROTOCOL.md hash and the tag's analysis files (placeholder hashes; `changed` differ)."""
    files = {path: hashlib.sha256(path.encode()).hexdigest() for path in driver.ANALYSIS_FILES}
    for path in changed:
        files[path] = hashlib.sha256(b"changed " + path.encode()).hexdigest()
    return {"tag": constants.PROTOCOL_TAG, "tag_commit": tag_commit,
            "protocol_sha256": driver.file_sha256(bench.paths.protocol),
            "tag_code_sha256": gates.fingerprint_sha256(files), "tag_code_files": files}


def confirmatory_bench(tmp_path: Path, **kwargs) -> Bench:
    """E2 on acct1 with the arm gates open: an E0 and an E1 run completed with settled bills, the
    tag protocol-v1.0 in .git and data/PROTOCOL.sha256 written."""
    bench = Bench(tmp_path, seed_e0=False, e2_models=("schnell", "qwen"), qwen_on_acct1=True, **kwargs)
    bench.seed_run("E0", settled=True, deleted_ago=30 * 3600.0)
    bench.seed_run("E1", settled=True, deleted_ago=29 * 3600.0)
    tags = bench.root / ".git" / "refs" / "tags"
    tags.mkdir(parents=True)
    (tags / constants.PROTOCOL_TAG).write_text(TAG_COMMIT + "\n")
    return bench


def test_the_first_confirmatory_run_records_the_freeze_and_a_moved_tag_is_logged(tmp_path):
    bench = confirmatory_bench(tmp_path)
    reason = "placeholder: the qwen image cannot start on this account"
    freeze = freeze_of(bench)
    token = bench.approve("E2", freeze=freeze, cannot_run=[("qwen", reason)])
    assert bench.run("E2", token=token) == driver.EXIT_OK, bench.err.getvalue()
    first = bench.run_id()
    start = bench.events()[0]
    assert start["freeze"] == freeze and start["cannot_run"] == [{"model": "qwen", "reason": reason}]  # [AD67]
    record = bench.ledger().freeze_record()  # [AD1]
    assert record == {"tag": constants.PROTOCOL_TAG, "tag_commit": TAG_COMMIT, "protocol_sha256": freeze["protocol_sha256"],
                      "run_id": first, "t_wall": start["t_wall"]}
    assert deviations(bench.events(), "freeze_moved") == []

    state = bench.state(first)  # the preview gate needs the first run's 2 h read, with its charges [AD54]
    bench.clock.advance(constants.BILL_SETTLE_S + 120.0)
    bench.store_read(first, state.created[0]["endpoint_id"], bench.clock.time(),
                     records=[{"startTime": "2025-12-10T10:00:00Z", "endTime": "2025-12-10T11:00:00Z",
                               "totalAmount": 0.01}])
    other = "fedcba9876543210fedcba9876543210fedcba98"
    (bench.root / ".git" / "refs" / "tags" / constants.PROTOCOL_TAG).write_text(other + "\n")
    moved = freeze_of(bench, tag_commit=other, changed=("s2zbench/labeller.py", "s2zbench/stats.py"))
    assert bench.run("E2", token=bench.approve("E2", freeze=moved)) == driver.EXIT_OK, bench.err.getvalue()
    (dev,) = deviations(bench.events(), "freeze_moved")  # [AD49]
    assert dev["seq"] == 2 and TAG_COMMIT[:12] in dev["detail"] and other[:12] in dev["detail"]
    assert dev["detail"].endswith("analysis files changed between them: s2zbench/labeller.py, s2zbench/stats.py")
    assert bench.ledger().freeze_record()["tag_commit"] == TAG_COMMIT  # the record keeps its first commit


def test_a_confirmatory_run_refuses_a_freeze_other_than_the_ledgers_record(tmp_path):
    bench = confirmatory_bench(tmp_path)
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.record_freeze({**freeze_of(bench), "protocol_sha256": "a" * 64}, run_id=bench.seeds[0],
                             t_wall=bench.clock.time())
    assert bench.run("E2", token=bench.approve("E2", freeze=freeze_of(bench))) == driver.EXIT_REFUSED
    assert "differs from the ledger's freeze record" in bench.err.getvalue()
    refused_before_any_key(bench)


@pytest.mark.parametrize("missing, message", [
    ("freeze", "the approval document has none"), ("sha_file", "PROTOCOL.sha256 is missing"),
    ("tag", "does not exist in .git"), ("protocol", "differs from data/PROTOCOL.sha256")])
def test_a_confirmatory_run_refuses_without_the_freeze(tmp_path, missing, message):
    """[ST3] E2-E4 need the approval document's freeze, data/PROTOCOL.sha256 and the tag."""
    bench = confirmatory_bench(tmp_path)
    token = bench.approve("E2", freeze=None if missing == "freeze" else freeze_of(bench))
    if missing == "sha_file":
        bench.paths.protocol_sha256.unlink()
    elif missing == "tag":
        (bench.root / ".git" / "refs" / "tags" / constants.PROTOCOL_TAG).unlink()
    elif missing == "protocol":
        bench.paths.protocol_sha256.write_text("b" * 64 + "\n")
    assert bench.run("E2", token=token) == driver.EXIT_REFUSED
    assert message in bench.err.getvalue()
    refused_before_any_key(bench)


# ---------------------------------------------------------------------------------------------
# Small pieces: job windows [AD19], events [L3], helpers


def test_job_windows_cover_jobs_unknown_fate_intents_and_the_endpoints_lifecycle():
    """[AD19] A job runs from its submit_wall to min(job_done + idle, policy end); a crashed job
    takes the policy end alone; an unmatched intent is an unknown-fate job; a refused one adds no
    window; the endpoint's lifecycle window runs from create_pending to the first intent."""
    policy = {"ttl": 100_000, "executionTimeout": 50_000}  # 150 s
    events = [
        {"type": "create_pending", "t_wall": 10.0},
        {"type": "submit_intent", "job_seq": 0, "attempt": 1, "submit_wall": 100.0, "policy": policy, "t_wall": 100.0},
        {"type": "submit", "job_seq": 0, "attempts": 1, "job_id": "job-a", "submit_wall": 100.0, "policy": policy,
         "t_wall": 100.5},
        {"type": "job_done", "job_id": "job-a", "client_terminal_wall": 130.0, "t_wall": 130.0},
        {"type": "submit_intent", "job_seq": 1, "attempt": 1, "submit_wall": 140.0, "policy": policy, "t_wall": 140.0},
        {"type": "submit_refused", "job_seq": 1, "attempt": 1, "t_wall": 140.1},
        {"type": "submit_intent", "job_seq": 1, "attempt": 2, "submit_wall": 200.0, "policy": policy, "t_wall": 200.0},
        {"type": "submit", "job_seq": 1, "attempts": 2, "job_id": "job-b", "submit_wall": 200.0, "policy": policy,
         "t_wall": 200.5},
        {"type": "submit_intent", "job_seq": 2, "attempt": 1, "submit_wall": 400.0, "policy": policy, "t_wall": 400.0},
        {"type": "recovery_start", "t_wall": 500.0},
        {"type": "submit", "job_seq": 9, "attempts": 1, "job_id": "job-z", "submit_wall": 600.0, "policy": policy,
         "t_wall": 600.0},
    ]
    assert driver.job_windows(events, 5.0) == [(10.0, 100.0), (100.0, 135.0), (200.0, 355.0), (400.0, 555.0)]
    assert driver.job_windows([], 5.0) == []


def test_job_windows_of_a_run_without_jobs_end_with_its_teardown():
    """[AD19, AD119] E0 submits nothing: the lifecycle window ends at the run's own
    endpoint_deleted.deleted_wall, else the teardown event, else the run's last event. A deletion
    logged after the first recovery_start is the recovery's: the window then ends at the run's own
    last event plus the idle timeout."""
    events = [{"type": "create_pending", "t_wall": 10.0}, {"type": "teardown", "t_wall": 700.0},
              {"type": "recovery_start", "t_wall": 800.0},
              {"type": "endpoint_deleted", "deleted_wall": 900.0, "t_wall": 900.0}]
    assert driver.job_windows(events, 5.0) == [(10.0, 705.0)]
    own = events[:2] + [{"type": "endpoint_deleted", "deleted_wall": 750.0, "t_wall": 750.0}] + events[2:]
    assert driver.job_windows(own, 5.0) == [(10.0, 750.0)]
    assert driver.job_windows(events[:2], 5.0) == [(10.0, 700.0)]
    assert driver.job_windows(events[:1] + [{"type": "status", "t_wall": 50.0}], 5.0) == [(10.0, 50.0)]


def test_event_log_continues_seq_across_processes_and_repairs_a_torn_tail(tmp_path):
    clock = FakeClock()
    path = tmp_path / "raw" / "r1" / "events.jsonl"
    first = driver.EventLog(path, "r1", clock)
    first.emit("run_start", arm="E1")
    first.emit("stop", reason="error", detail="x")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"type": "teardown", "se')  # a crash mid-append [L3]
    second = driver.EventLog(path, "r1", clock)
    assert second.emit("teardown", endpoint_id="e", steps=[], deleted=True)["seq"] == 4
    records = list(read_jsonl(path))
    assert [r["type"] for r in records] == ["run_start", "stop", "deviation", "teardown"]
    assert records[2]["kind"] == "torn_tail" and records[2]["seq"] == 3
    with pytest.raises(ValueError):
        second.emit("stop", seq=9)


def test_spend_ms_never_guesses_zero():
    assert driver.spend_ms({"delayTime": 2000, "executionTime": 3000}, 0.0, 10.0) == (2000.0, 3000.0)
    assert driver.spend_ms({}, 0.0, 10.0) == (10000.0, 0.0)
    assert driver.spend_ms({"delayTime": 4000}, 0.0, 10.0) == (4000.0, 6000.0)
    assert driver.spend_ms({"executionTime": 4000}, 0.0, 10.0) == (6000.0, 4000.0)


def test_job_facts_come_from_the_status_body_and_the_output_only():
    job = types.SimpleNamespace(submit_wall=100.0)
    body = {"delayTime": 20000, "executionTime": 10000, "workerId": WORKER,
            "output": {"job": {"jobs_served_before": 0, "pickup_wall": 120.0}, "proc": {"proc_start_wall": 105.0}}}
    facts = driver.job_facts(job, types.SimpleNamespace(body=body, terminal_wall=131.0))
    assert (facts.delay_ms, facts.exec_ms, facts.worker_id, facts.new_process) == (20000.0, 10000.0, WORKER, True)
    assert (facts.pickup_wall, facts.proc_start_wall, facts.end_wall) == (120.0, 105.0, 130.0)
    assert driver.pickup_evidence(body) and not driver.pickup_evidence({"status": "CANCELLED"})
    assert driver.platform_end({"delayTime": 1000}, 100.0) is None


def test_job_policy_follows_the_plan(tmp_path):
    plan = Bench(tmp_path).plan()
    assert driver.job_policy(plan.global_, plan.models["schnell"]) == {"ttl": 3_900_000, "executionTimeout": 900_000}


def test_read_only_guard_allows_only_reads_of_recorded_endpoints(tmp_path):
    bench = Bench(tmp_path)
    private = bench.private()
    state = bench.state(bench.seeds[0])
    endpoint_id = state.created[0]["endpoint_id"]
    guard = driver.ReadOnlyGuard([driver.run_guard(private, state, bench.paths)])
    guard.check("account_read", None)
    guard.check("endpoint_read", endpoint_id)
    for op, eid in (("endpoint_read", "bench-endpoint-0002"), ("endpoint_write", endpoint_id), ("job", endpoint_id),
                    ("create", None), ("account_read", endpoint_id)):
        with pytest.raises(guards.NotAllowed):
            guard.check(op, eid)
    with pytest.raises(guards.ProductionTouch):
        guard.check("endpoint_read", PROD_IDS[0])
    with pytest.raises(guards.NotAllowed):
        guard.check_body("create", {})
    with pytest.raises(guards.NotAllowed):
        guard.verify_live(endpoint_id, {"id": endpoint_id, "name": state.created[0]["name"]})


def test_a_stored_read_whose_hash_does_not_match_is_left_out(tmp_path):
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    (path,) = list((bench.paths.bills / "acct1").glob("*.json"))
    assert [r["run_id"] for r in driver.stored_reads(bench.paths)] == [e0]
    doc = json.loads(path.read_text())
    doc["response"] = doc["response"].replace('"records": []', '"records": [] ')
    path.write_text(json.dumps(doc))
    assert driver.stored_reads(bench.paths) == [] and driver.counted_read_walls(bench.paths) == {}


def test_every_minipod_answer_carries_a_date_header(tmp_path):
    """[A6] The run's clock-offset interval comes from these headers."""
    bench = Bench(tmp_path)
    bench.pod.date_offset_s = 0.0
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    lines = list(read_jsonl(bench.paths.api_log(bench.run_id())))
    assert lines and all(line.get("status") is None or line["status"] >= 100 for line in lines)
    start = bench.events()[0]
    low, high = start["clock_offset_s"]
    assert -1.0 <= low <= 0.0 <= high <= 1.0


def test_the_deviation_kinds_are_exactly_those_of_the_architecture_events_table():
    """ARCHITECTURE's "All deviation kinds (v0.5)" line equals driver.DEVIATION_KINDS and
    constants.DEVIATION_KINDS, and every kind has a writer: driver.py writes it, or guards.py queues it."""
    line = next(line for line in (REPO / "ARCHITECTURE.md").read_text(encoding="utf-8").splitlines()
                if line.startswith("**All deviation kinds (v0.5)**"))
    documented = set(re.findall(r"`([a-z_]+)`", line.split(":", 1)[1]))
    assert len(documented) == 30
    assert driver.DEVIATION_KINDS == documented == constants.DEVIATION_KINDS
    source = Path(driver.__file__).read_text(encoding="utf-8")
    written = (set(re.findall(r'"deviation",\s*kind="([a-z_]+)"', source))
               | set(re.findall(r'_deviation\(\s*"([a-z_]+)"', source)))
    guards_source = Path(guards.__file__).read_text(encoding="utf-8")
    queued = set(re.findall(r'_queue_deviation\(\s*(?:row|None),\s*"([a-z_]+)"', guards_source))
    assert queued == set(driver.GUARD_DEVIATION_KINDS)
    assert written <= documented and queued <= documented
    assert written | queued == documented  # every documented kind has a writer, with exactly that name


# ---------------------------------------------------------------------------------------------
# Preflight's hour-bucket history alarm [L8], through `run` and the `preflight` command


def charge_without_a_job(bench: Bench, run_id: str, start="2025-12-10T05:00:00Z", end="2025-12-10T06:00:00Z") -> str:
    endpoint_id = bench.state(run_id).created[0]["endpoint_id"]
    bench.pod.bills.append({"startTime": start, "endTime": end, "serverlessId": endpoint_id, "totalAmount": 0.01})
    return endpoint_id


def test_a_charged_hour_without_a_job_on_an_earlier_endpoint_sets_a_marker_and_refuses(tmp_path):
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    charge_without_a_job(bench, e0)
    token = bench.approve()
    assert bench.run(token=token) == driver.EXIT_FAILED
    preflight_refused(bench, "hour_bucket_alarm", token)
    (marker,) = bench.ledger().markers
    assert marker["reason"] == "hour_bucket_alarm" and marker["run_id"] == e0
    assert re.fullmatch(re.escape(e0) + r"#0/\S+", marker["detail"])  # [AD125]
    assert only(bench.events(e0), "marker")[0]["marker_id"] == marker["id"]
    assert ("marker", {"arm": "E1", "model": "schnell", "status": "hour_bucket_alarm"}) in bench.notes
    assert not any(p.name.startswith("e1-") for p in bench.paths.bills.rglob("*.json"))  # live reads, never stored
    assert bench.run(token=token) == driver.EXIT_REFUSED  # the marker refuses at step 3 until acknowledged
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.ack_marker(marker["id"], reason="placeholder: investigated", t_wall=bench.clock.time())
    assert bench.run(token=token) == driver.EXIT_OK, bench.err.getvalue()  # a listed key does not refuse again
    assert len(bench.ledger().markers) == 1


def test_the_preflight_command_checks_the_last_48_hours_of_earlier_bench_endpoints(tmp_path):
    bench = Bench(tmp_path)
    files_before = sorted(bench.paths.bills.rglob("*.json"))
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert "on 1 earlier bench endpoint(s), last 48 h" in out and "preflight passed; nothing was changed" in out
    charge_without_a_job(bench, bench.seeds[0])
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_FAILED
    assert "hour_bucket_alarm" in bench.err.getvalue()
    assert sorted(bench.paths.bills.rglob("*.json")) == files_before  # live reads, never stored
    assert bench.pod.requests("POST") == [] and bench.pod.requests("PATCH") == []
    assert list((bench.paths.state / "runs").glob("e1-*.json")) == []


def test_preflight_refuses_a_snapshot_with_fewer_endpoints_than_the_account_guard_sees_ad136(tmp_path, monkeypatch):
    """[AD136] The snapshot is compared after every teardown, so it must hold every protected
    endpoint the account guard counts; the guards' fold makes that hold, and preflight checks it."""
    bench = Bench(tmp_path)
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    assert "2 protected endpoint(s) recorded for the comparison after teardown" in bench.out.getvalue()
    real = gates.production_snapshot

    def short(*args, **kwargs):
        snapshot = real(*args, **kwargs)
        return {**snapshot, "endpoints": snapshot["endpoints"][:1]}

    monkeypatch.setattr(gates, "production_snapshot", short)
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_FAILED
    assert "the production snapshot holds 1 protected endpoint(s), fewer than the 2 the account guard sees" in (
        bench.err.getvalue())
    assert bench.pod.requests("POST") == [] and bench.pod.requests("PATCH") == []


def test_preflight_refuses_while_an_earlier_run_is_not_torn_down(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_twice"]
    assert bench.run() == driver.EXIT_FAILED
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_REFUSED
    message = bench.err.getvalue()
    assert "marker" in message or "active" in message  # the teardown_incomplete marker, the active run


# ---------------------------------------------------------------------------------------------
# `plan` (ARCHITECTURE "plan (v0.5)") [H3, H5, ST3, AD1, AD2, AD23, AD44, AD47, AD48, AD49, AD62, AD65, AD67, AD80]


def printed_token(text: str) -> tuple[int, str]:
    match = re.search(r"approval token \(attempt (\d+)\): ([0-9a-f]{12})", text)
    assert match, text
    return int(match.group(1)), match.group(2)


def plan_cmd(bench: Bench, arm="E1", model="schnell", *extra: str) -> int:
    return bench.main("plan", "--arm", arm, "--model", model, *extra)


def test_plan_stores_the_approval_document_and_prints_what_its_token_approves(tmp_path):
    bench = Bench(tmp_path)
    assert plan_cmd(bench) == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    attempt, token = printed_token(out)
    doc = bench.document()
    assert (attempt, token) == (1, config.approval_token_of(doc))
    assert config.load_approval(bench.paths.state, token) == doc  # step 4 [H3]
    assert doc["commit"] == HEAD_COMMIT and doc["cannot_run"] == [] and doc["freeze"] is None
    assert f"bin/s2zb run --arm E1 --model schnell --approve {token}" in out
    assert "<sha256:" in out and "episode 0: gap 60 s" in out  # the redacted body and the schedule
    assert "arm gates: open" in out and "preview gate: open" in out and "freeze: none needed" in out
    assert f"commit {HEAD_COMMIT[:12]}, code hash {doc['code_sha256'][:12]}" in out
    assert ["rev-parse", "--verify", "HEAD^{commit}"] in bench.git.calls  # hardened-git provenance
    assert bench.key_reads == [] and bench.pod.calls == []
    assert bench.run(token=token) == driver.EXIT_OK, bench.err.getvalue()  # run accepts what plan stored
    bench.out.truncate(0)
    assert plan_cmd(bench) == driver.EXIT_OK, bench.err.getvalue()
    assert printed_token(bench.out.getvalue())[0] == 2  # attempt numbers keep rising [L5]


def test_plan_prints_e0s_hold_with_no_expected_charge(tmp_path):
    bench = Bench(tmp_path)
    assert plan_cmd(bench, "E0") == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert "E0 hold: create, verify, no job, hold 600 s" in out and "E0 expects no charge: 0.0 USD" in out
    hold_s = costmodel.projected_hold(600, 1.0, 1.1, 1).seconds
    assert f"projected worst case: {hold_s:.0f} GPU-seconds" in out and "schedule:" not in out


@pytest.mark.parametrize("problem, message", [
    ("dirty", "the working tree is not clean"), ("compile", "does not compile under CPython 3.10"),
    ("no_py310", "no CPython 3.10 interpreter"), ("bad_tools", "[tools].python310 names no existing file"),
    ("marker", "unacknowledged stop-everything marker"), ("ledger", "has a state file but no ledger record"),
    ("py311", "names standard-library names that CPython 3.10 lacks (tomllib, typing.Self)")])
def test_plan_refuses_a_dirty_tree_a_handler_3_10_cannot_compile_a_marker_and_a_ledger_mismatch(
        tmp_path, monkeypatch, problem, message):
    """[H3, H5, L4, L8] Each refusal exits 2 and stores no approval document."""
    bench = Bench(tmp_path)
    overrides = {}
    if problem == "dirty":
        bench.git.dirty = " M s2zbench/__init__.py\0?? notes.txt\0"
    elif problem == "compile":
        (bench.py310.parent / "fail-compile").write_text("")
    elif problem == "py311":  # [AD134] compiles under 3.10, but 3.10 has neither name
        handler = bench.root / "handler" / "bench_handler.py"
        handler.write_text(HANDLER_SOURCE + "import tomllib\nfrom typing import Self\n")
    elif problem == "no_py310":  # no [tools].python310, and no uv-managed 3.10 under HOME
        overrides = {"python310": None}
        monkeypatch.setenv("HOME", str(tmp_path))
    elif problem == "bad_tools":
        overrides = {"python310": None}
        text = bench.paths.private.read_text()
        bench.paths.private.write_text(text + '\n[tools]\npython310 = "/nonexistent/python3.10"\n')
    elif problem == "marker":
        with guards.Ledger.transaction(bench.paths.ledger) as ledger:
            ledger.add_marker("balance_drop", account_label="acct1", run_id=bench.seeds[0], t_wall=bench.clock.time())
    elif problem == "ledger":
        guards.RunState(run_id="e1-schnell-20251201T000000Z", arm="E1", model="schnell", account_label="acct1",
                        status="completed").save(bench.paths.state_file("e1-schnell-20251201T000000Z"))
    assert bench.main("plan", "--arm", "E1", "--model", "schnell", **overrides) == driver.EXIT_REFUSED
    assert message in bench.err.getvalue()
    assert not (bench.paths.state / config.APPROVALS_DIR).exists()
    assert "approval token" not in bench.out.getvalue()


def test_plan_refuses_an_unchanged_repeat_of_any_earlier_failed_pilot_run(tmp_path):
    """[AD47, AD62] Every earlier E1 run with this PROTOCOL.md hash and code hash counts, its
    marker acknowledged or not, whichever run is the latest; a harness fix lifts the refusal."""
    bench = Bench(tmp_path)
    failed = bench.seed_run("E1", run_start=pilot_hashes(bench))
    bench.seed_run("E1", run_start=pilot_hashes(bench))  # a later clean run does not lift it
    fail_bills_of(bench, failed)
    assert plan_cmd(bench) == driver.EXIT_REFUSED
    assert "A failed pilot run is not repeated unchanged" in bench.err.getvalue() and failed in bench.err.getvalue()
    assert plan_cmd(bench, "E0") == driver.EXIT_OK, bench.err.getvalue()  # E0 is judged on its own runs
    (bench.root / "s2zbench" / "fix.py").write_text("# a harness fix\n")
    assert plan_cmd(bench) == driver.EXIT_OK, bench.err.getvalue()


@pytest.mark.parametrize("arm, model, extra, message", [
    ("E1", "schnell", ("--cannot-run", "qwen", "--reason", "placeholder"), "orders only the E2-E4 re-attempts"),
    ("E2", "schnell", ("--cannot-run", "qwen"), "needs a non-empty --reason of its own"),
    ("E2", "schnell", ("--cannot-run", "qwen", "--reason", "  "), "needs a non-empty --reason of its own"),
    ("E2", "schnell", ("--reason", "placeholder"), "needs a non-empty --reason of its own"),
    ("E2", "schnell", ("--cannot-run", "hidream", "--reason", "placeholder"), "which arm E2 does not run"),
    ("E2", "schnell", ("--cannot-run", "schnell", "--reason", "placeholder"), "the model being planned"),
])
def test_plan_refuses_a_cannot_run_statement_that_breaks_the_rules(tmp_path, arm, model, extra, message):
    """[AD67, AD80] --cannot-run and --reason come in pairs; a statement needs a non-empty reason,
    names another model of the arm, and is refused for E0 and E1."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    assert plan_cmd(bench, arm, model, *extra) == driver.EXIT_REFUSED
    assert message in bench.err.getvalue()
    assert not (bench.paths.state / config.APPROVALS_DIR).exists()


def stop_run(bench: Bench, arm: str, model: str, reason: str, detail: str, *, markers=None, start=None) -> str:
    """An earlier attempt of (arm, model) that stopped: a ledger record with its stop reason, a
    state with its endpoint proven deleted, a stored read (so the preview gate is open), a
    run_start (with `start`'s fields) and its stop event."""
    run_id = bench.seed_run(arm, model, status="stopped", run_start={"protocol_sha256": "0" * 64, **(start or {})})
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.update_run(run_id, stop_reason=reason,
                          stop_marker_ids=[m["marker_id"] for m in markers] if markers else None)
    events = driver.EventLog(bench.paths.events(run_id), run_id, bench.clock)
    fields = {"reason": reason, "detail": detail}
    if markers:
        fields["markers"] = markers
    events.emit("stop", **fields)
    return run_id


def test_plan_refuses_a_reattempt_before_the_arms_first_attempts(tmp_path):
    """[AD44, AD48, AD65] schnell's E2 attempt stopped (unhealthy, a listed cause): its re-attempt
    waits for qwen's first attempt, unless the owner states that qwen cannot run (the statement is
    printed, bound into the token and recorded with the export rule) or qwen no longer fits."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    first = stop_run(bench, "E2", "schnell", "unhealthy", "a worker was first listed UNHEALTHY 640 s ago")
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_REFUSED
    message, out = bench.err.getvalue(), bench.out.getvalue()
    assert "re-attempts come after the arm's first attempts" in message and "qwen has no counted attempt" in message
    assert f"{first}: status stopped, stop reason unhealthy" in out and "counts toward the limit of 2" in out
    assert "re-attempt rule (PROTOCOL 5.9)" in out and "unhealthy" in out.split("Listed causes:")[1]
    assert f"owed re-attempts of E2, in the order their first counted attempts ran" in out
    reason = "placeholder: the qwen image fails its start-up on this account (DEVIATIONS.md entry 1)"
    assert plan_cmd(bench, "E2", "schnell", "--cannot-run", "qwen", "--reason", reason) == driver.EXIT_OK, \
        bench.err.getvalue()
    out = bench.out.getvalue()
    attempt, token = printed_token(out)
    doc = config.load_approval(bench.paths.state, token)
    assert attempt == 2 and doc["cannot_run"] == [{"model": "qwen", "reason": reason}]
    assert doc["freeze"]["tag_commit"] == TAG_COMMIT  # the confirmatory freeze from git [ST3]
    assert "the owner states that its first attempt cannot run" in out and EXPORT_RULE_TEXT in out
    assert f"cannot-run statement: the first attempt of qwen cannot run: {reason}" in out


EXPORT_RULE_TEXT = "must not name an account, an e-mail address, a person or an id"


def test_a_reattempt_goes_ahead_of_a_first_attempt_that_no_longer_fits_the_caps(tmp_path):
    """[AD48] qwen's first attempt does not fit what is left of the arm cap (from committed(now)):
    the re-attempt of schnell does not wait for it; a re-attempt that itself does not fit is
    refused, not made."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    stop_run(bench, "E2", "schnell", "pickup_stall", "job 0 is still IN_QUEUE",
             start={"settings": {"gpu": "A40"}, "rates": {"NVIDIA A40": A40_RATE, "NVIDIA RTX A6000": A40_RATE}})
    rate = A40_RATE
    need = {m: tiny_run_projection(bench, "E2", rate, model=m)[0] + 120 * rate for m in ("schnell", "qwen")}
    left = 0.02 + (need["schnell"] + need["qwen"]) / 2  # the stopped run commits its observed $0.02
    bench.write_plan(e2_cap=round(left, 4))  # schnell's re-attempt fits, qwen's first attempt does not
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    assert "qwen has no counted attempt, and its first attempt no longer fits the caps" in bench.out.getvalue()
    bench.write_plan(e2_cap=round(0.02 + need["schnell"] / 2, 4))
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_REFUSED
    assert "this re-attempt's projected worst case plus the drain reserve does not fit" in bench.err.getvalue()


def test_a_marker_stop_caused_by_other_runs_does_not_count_and_is_not_a_reattempt(tmp_path):
    """[AD44, AD74] A model whose only attempt was a marker stop naming another run has no counted
    attempt: its next run is a first attempt, not held back by AD48, and plan says the earlier one
    does not count."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_marker("balance_drop", account_label="acct1", run_id=bench.seeds[0], t_wall=bench.clock.time())
        ledger.ack_marker("M1", reason="placeholder: checked", t_wall=bench.clock.time())
    stop_run(bench, "E2", "schnell", "marker", "unacknowledged stop-everything marker(s)",
             markers=[{"marker_id": "M1", "reason": "balance_drop", "run_id": bench.seeds[0]}])
    assert bench.ledger().counted_attempts("E2", "schnell") == 0
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert "does not count toward (a marker stop whose markers all name other runs)" in out
    assert printed_token(out)[0] == 2


def test_plan_refuses_a_third_counted_attempt_in_e2(tmp_path):
    """[ST5, AD18] At most MAX_ATTEMPTS counted attempts per E2-E4 arm and model."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    stop_run(bench, "E2", "schnell", "throttled", "worker polls were blocked")
    stop_run(bench, "E2", "schnell", "throttled", "worker polls were blocked")
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_REFUSED
    assert "the limit of 2" in bench.err.getvalue()


def test_plan_checks_the_freeze_record_prints_a_moved_tag_and_the_confirmatory_subsection(tmp_path):
    """[AD1, AD2, AD49] For E2-E4: a freeze with another PROTOCOL.md hash than the ledger's record
    refuses; another tag commit alone is printed; whether section 7's Confirmatory subsection
    differs from the first E0 run's is printed, never refused."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert f"freeze: tag {constants.PROTOCOL_TAG} at commit {TAG_COMMIT[:12]}" in out
    assert "the first E2-E4 run records it in the ledger" in out
    assert "Confirmatory subsection: unknown (no E0 run recorded one)" in out
    e0 = bench.seeds[0]
    driver.EventLog(bench.paths.events(e0), e0, bench.clock).emit(
        "run_start", arm="E0", model="schnell", account_label="acct1", protocol_confirmatory_sha256="5" * 64)
    other = "fedcba9876543210fedcba9876543210fedcba98"
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.record_freeze({**freeze_of(bench), "tag_commit": other}, run_id=bench.seeds[1], t_wall=bench.clock.time())
    bench.out.truncate(0)
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert f"the tag was re-pointed: the ledger's freeze record keeps commit {other[:12]}" in out
    assert "Confirmatory subsection: DIFFERENT from the first E0 run's" in out
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.freeze = {**ledger.freeze, "protocol_sha256": "a" * 64}
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_REFUSED
    assert "differs from the ledger's freeze record" in bench.err.getvalue() and other in bench.err.getvalue()


def test_plan_refuses_e2_without_the_confirmatory_tag(tmp_path):
    """[ST3] git_provenance refuses an E2-E4 plan without the tag protocol-v1.0."""
    bench = confirmatory_bench(tmp_path)
    assert plan_cmd(bench, "E2", "schnell") == driver.EXIT_REFUSED
    assert "the tag protocol-v1.0 does not exist" in bench.err.getvalue()


# ---------------------------------------------------------------------------------------------
# `preflight` as a command [AD14, AD17]


def test_the_preflight_command_refuses_without_the_production_money_settings(tmp_path):
    """[L9, AD14] An account without production_reserve_usd and production_spend_usd_per_h cannot
    spend; a balance that leaves less than the reserve refuses too. Nothing is changed."""
    bench = Bench(tmp_path, money=False)
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_FAILED
    assert "preflight check 'reserve' failed" in bench.err.getvalue()
    assert "production_reserve_usd" in bench.err.getvalue()
    rich = Bench(tmp_path / "second")
    rich.pod.balance = 5.0 + tiny_run_projection(rich)[0]  # less than reserve + projection + drain reserve
    assert rich.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_FAILED
    assert "preflight check 'reserve' failed" in rich.err.getvalue()
    assert rich.pod.requests("POST") == [] and rich.pod.requests("PATCH") == []


def test_the_preflight_command_sets_the_bill_markers_of_earlier_runs_then_refuses(tmp_path):
    """[AD17] Preflight's share of the bill markers: a stored read above the bound sets
    bound_check_failed (one per run), a marker event in that run and a notification."""
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.record_bill(e0, read_wall=bench.clock.time(), amounts=guards.BillAmounts(0.5, 0.5, 0, 0, 0),
                           floor_usd=0.0, settled=False)
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_REFUSED
    (marker,) = bench.ledger().markers
    assert marker["reason"] == "bound_check_failed" and marker["run_id"] == e0
    assert only(bench.events(e0), "marker")[0]["marker_id"] == marker["id"]
    assert ("marker", {"arm": "E0", "model": "schnell", "status": "bound_check_failed"}) in bench.notes
    assert bench.key_reads == []  # refused at step 3, before the key


# ---------------------------------------------------------------------------------------------
# `bills` (ARCHITECTURE "collect_bills (v0.5)") [L6, L8, L12, A2, A6, AD17, AD43, AD54, AD57-AD59, AD66, AD80]


def finished_run(bench: Bench) -> tuple[str, str, float]:
    """A completed E1 run: (run id, its endpoint id, its last confirmed deletion)."""
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    state = bench.state()
    (endpoint_id,) = state.created_ids()
    return bench.run_id(), endpoint_id, state.last_deletion_wall()


def bill(endpoint_id: str, gpu: float, *, total=None, cpu=0.0, disk=0.0, fee=0.0,
         start="2025-12-10T10:00:00Z", end="2025-12-10T11:00:00Z") -> dict:
    return {"startTime": start, "endTime": end, "serverlessId": endpoint_id, "gpuAmount": gpu,
            "totalAmount": gpu + cpu + disk + fee if total is None else total, "cpuAmount": cpu, "diskAmount": disk,
            "feeAmount": fee}


def advance_to(bench: Bench, wall: float) -> None:
    bench.clock.advance(max(0.0, wall - bench.clock.time()))


def test_a_restored_older_ledger_is_refused_while_the_newer_reads_and_markers_stay_ad135(tmp_path):
    """[AD135] design-review-N3: a ledger.json copied after a run and before its bill read, restored
    later, passed the L4 cross-checks and dropped the bill, its marker and the commitment above the
    observed bound. plan, preflight and run now refuse it; reading the bills again heals it."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    saved = bench.paths.ledger.read_bytes()
    bench.pod.bills = [bill(endpoint_id, 0.9)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.main("bills", "--run", run_id)
    (marker,) = [m for m in bench.ledger().markers if m["run_id"] == run_id]
    assert marker["reason"] == "bound_check_failed"
    bench.paths.ledger.write_bytes(saved)  # the restore
    assert bench.ledger().get_run(run_id)["bill"] is None and bench.ledger().markers == []
    for argv in (("plan", "--arm", "E1", "--model", "schnell"), ("preflight", "--arm", "E1", "--model", "schnell")):
        assert bench.main(*argv) == driver.EXIT_REFUSED, argv
        message = bench.err.getvalue()
        assert f"run {run_id} has a stored bill read from" in message and "but no bill in the ledger" in message
        assert f"its events hold marker {marker['id']} (bound_check_failed), which the ledger does not hold" in message
    calls, keys = len(bench.pod.calls), len(bench.key_reads)
    assert bench.run() == driver.EXIT_REFUSED
    assert "but no bill in the ledger" in bench.err.getvalue()
    assert (len(bench.pod.calls), len(bench.key_reads)) == (calls, keys)  # refused before any key or request
    bench.main("bills", "--run", run_id)  # the re-read records the bill and sets the marker again
    assert gates.ledger_problems(bench.paths.data, bench.ledger(), guards.load_all_states(bench.paths.state),
                                 read_walls=driver.counted_read_walls(bench.paths)) == []


def test_bills_store_one_read_per_endpoint_record_the_amounts_and_settle_at_24_h(tmp_path):
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008, cpu=0.001, disk=0.002)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    files = sorted((bench.paths.bills / "acct1").glob(f"{run_id}--*.json"))
    assert len(files) == 1 and endpoint_id not in files[0].name
    doc = json.loads(files[0].read_text())
    assert set(doc) == {"read_wall", "run_id", "endpoint_ids", "query", "response", "sha256"}
    assert hashlib.sha256(doc["response"].encode("utf-8")).hexdigest() == doc["sha256"]
    (record,) = reconcile.read_bill_file(files[0])
    assert record.form == "private" and record.total_usd == pytest.approx(0.011)
    stored = bench.ledger_run(run_id)["bill"]  # [L12]
    assert (stored["gpu_usd"], stored["cpu_usd"], stored["disk_usd"]) == pytest.approx((0.008, 0.001, 0.002))
    assert stored["settled"] is False and stored["total_usd"] == pytest.approx(0.011)
    out = bench.out.getvalue()
    assert "bound check: ok" in out and "a preview read" in out and "settles nothing" in out
    assert run_id in driver.counted_read_walls(bench.paths)  # the preview gate counts it [AD16]
    advance_to(bench, deleted + constants.BILL_SETTLED_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    stored = bench.ledger_run(run_id)["bill"]
    assert stored["settled"] is True and stored["settled_read_wall"] == pytest.approx(bench.clock.time())
    assert len(bench.pod.requests("PATCH")) == len(bench.pod.requests("DELETE")) == 1  # the run's own: bills sends none
    assert bench.awake_calls == 3  # the run, and each bills call [T7]


def test_bills_read_before_two_hours_warn_that_the_bill_has_not_settled(tmp_path):
    bench = Bench(tmp_path)
    run_id, _endpoint_id, _deleted = finished_run(bench)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert "settles only from 24 h after it" in bench.err.getvalue()


def test_a_bill_above_the_bound_sets_bound_check_failed_once(tmp_path):
    """[L7, AD17] Any stored read, the preview included, fails the bound check when billed GPU
    exceeds the observed bound plus its tolerance: one marker per run, a marker event, a
    notification, exit 1; a later read sets no second marker."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.5)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    (marker,) = bench.ledger().markers
    assert (marker["reason"], marker["run_id"]) == ("bound_check_failed", run_id)
    assert "billed GPU $0.500000 exceeds the observed bound" in marker["detail"]
    assert only(bench.events(run_id), "marker")[0]["marker_id"] == marker["id"]
    assert ("marker", {"arm": "E1", "model": "schnell", "status": "bound_check_failed"}) in bench.notes
    assert "bound check: FAILED" in bench.out.getvalue()
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK
    assert len(bench.ledger().markers) == 1


def test_an_empty_read_of_a_run_with_a_completed_job_is_stored_but_not_recorded(tmp_path):
    """[A2, AD54] Its charges have not posted: the read neither counts for the preview gate nor
    enters the ledger, and before 24 h it is no failure and sets no marker."""
    bench = Bench(tmp_path)
    run_id, _endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert len(list((bench.paths.bills / "acct1").glob(f"{run_id}--*.json"))) == 1
    assert bench.ledger_run(run_id)["bill"] is None and bench.ledger().markers == []
    assert run_id not in driver.counted_read_walls(bench.paths)
    assert "not recorded: an empty read of a run with a COMPLETED job" in bench.out.getvalue()


def test_a_bill_below_the_floor_24_h_after_the_deletion_sets_bill_below_floor(tmp_path):
    """[L6, AD17] The read is recorded (not settled) and sets the marker once."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.0005)]
    advance_to(bench, deleted + constants.BILL_SETTLED_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    (marker,) = bench.ledger().markers
    assert marker["reason"] == "bill_below_floor" and "is below the floor" in marker["detail"]
    stored = bench.ledger_run(run_id)["bill"]
    assert stored["settled"] is False and stored["floor_usd"] > stored["gpu_usd"]
    assert "not settled: check the bill by hand" in bench.out.getvalue()


def test_bills_alarm_on_a_charged_hour_without_jobs_once_per_bucket(tmp_path):
    """[L8] New bucket keys set one hour_bucket_alarm marker (exit 1); a bucket an earlier marker
    lists is printed with that marker's id and is no alarm."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008), bill(endpoint_id, 0.004, start="2025-12-09T05:00:00Z",
                                                      end="2025-12-09T06:00:00Z")]
    advance_to(bench, deleted + constants.BILL_SETTLE_S)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    (marker,) = bench.ledger().markers
    key = f"{run_id}#0/2025-12-09T05:00:00.000Z"  # [AD125]
    assert marker["reason"] == "hour_bucket_alarm" and marker["detail"] == key
    assert "HOUR-BUCKET ALARM" in bench.err.getvalue()
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK
    assert f"hour bucket {key}: already listed by marker M1" in bench.out.getvalue()
    assert len(bench.ledger().markers) == 1


def mismatch_files(bench: Bench, run_id: str, account: str = "acct1") -> list[Path]:
    """The reads `bills` stored for the record under an identity mismatch [AD82]."""
    return sorted((bench.paths.bills / account / driver.IDENTITY_MISMATCH_DIR).glob(f"{run_id}--*.json"))


def counted_files(bench: Bench, run_id: str, account: str = "acct1") -> list[Path]:
    return sorted((bench.paths.bills / account).glob(f"{run_id}--*.json"))


def test_bills_under_another_account_identity_store_the_read_apart_and_count_nothing(tmp_path):
    """[T4.5, AD71, AD82] A mismatch logs account_mismatch; each read is stored for the record
    under bills/<account>/identity_mismatch/ (the same name and document plus identity_ok false),
    never recorded in the ledger, never counted by the preview gate; exit 1 with the advice. A
    raising read while the state holds a hash is a mismatch too; while the state holds
    "unreadable" a raising read matches (the read counts as usual) and a successful one does not."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008)]
    advance_to(bench, deleted + constants.BILL_SETTLED_S + 60.0)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    (dev,) = deviations(bench.events(run_id), "account_mismatch")
    assert "count for nothing" in dev["detail"] and "placeholder-other-account-id" not in dev["detail"]
    (stored,) = mismatch_files(bench, run_id)
    assert counted_files(bench, run_id) == []
    doc = json.loads(stored.read_text())
    assert doc["identity_ok"] is False and doc["run_id"] == run_id and doc["endpoint_ids"] == [endpoint_id]
    assert set(doc) == {"read_wall", "run_id", "endpoint_ids", "query", "response", "sha256", "identity_ok"}
    assert stored.name == f"{run_id}--ep0--{driver.utc_stamp(bench.clock.time())}.json"
    assert hashlib.sha256(doc["response"].encode("utf-8")).hexdigest() == doc["sha256"]
    assert bench.ledger_run(run_id)["bill"] is None and bench.ledger().markers == []
    assert run_id not in driver.counted_read_walls(bench.paths)
    assert all(read["run_id"] != run_id for read in driver.stored_reads(bench.paths))
    assert stored not in driver.counted_bill_files(bench.paths)
    err, out = bench.err.getvalue(), bench.out.getvalue()
    assert "ACCOUNT IDENTITY DOES NOT MATCH: the account identity read now differs" in err
    assert "stored for the record" in err and "are not counted" in err
    assert f"bin/s2zb teardown --run {run_id} --accept-identity --reason TEXT" in err
    assert "not recorded: stored for the record under identity_mismatch/" in out
    bench.pod.account_id = ACCOUNT_ID
    bench.pod.faults["account"] = ["forbidden"]
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED  # a raising read while the state holds a hash
    assert deviations(bench.events(run_id), "account_mismatch")[-1]["detail"] == "unreadable"
    assert len(mismatch_files(bench, run_id)) == 2 and bench.ledger_run(run_id)["bill"] is None
    assert "the account id could not be read" in bench.err.getvalue()
    state = bench.state(run_id)
    state.account_identity = guards.UNREADABLE_IDENTITY
    state.save(bench.paths.state_file(run_id))
    bench.pod.faults["account"] = ["forbidden"]
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert len(deviations(bench.events(run_id), "account_mismatch")) == 2  # a raising read matches "unreadable"
    recorded = bench.ledger_run(run_id)["bill"]
    assert recorded["settled"] is True and len(counted_files(bench, run_id)) == 1
    advance_to(bench, bench.clock.time() + 60.0)
    bench.pod.bills = [bill(endpoint_id, 0.009)]
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED  # a successful read does not match
    assert "the state records the identity as unreadable" in deviations(bench.events(run_id), "account_mismatch")[-1]["detail"]
    assert bench.ledger_run(run_id)["bill"] == recorded  # nothing of it was recorded
    assert len(mismatch_files(bench, run_id)) == 3 and len(counted_files(bench, run_id)) == 1


def probe_ledger_run(paths: driver.Paths, private: config.Private, clock: FakeClock) -> tuple[str, float]:
    """The final check's waiver probe (w5-final/probe/waiver_mismatch.py): a finalised, completed
    E1 run with one endpoint proven deleted at d and a waiver made 2 h + 60 s after d (its bill read
    had failed then), so it commits max(projected $0.64, observed $0.10, billed)."""
    t0 = clock.time()
    run_id, endpoint_id = "e1-schnell-20251210T100000Z", "probeendpoint01"
    state = guards.RunState(run_id=run_id, arm="E1", model="schnell", account_label="acct1")
    state.account_identity = gates.account_identity_hash(private.salt.value, "acct-id-1")
    state.created.append({"endpoint_id": endpoint_id,
                          "name": "s2zb-e1-schnell-202512101000-" + config.endpoint_tag(run_id), "created_wall": t0 + 10})
    d = t0 + 2000.0
    state.delete_sent.append({"endpoint_id": endpoint_id, "t_wall": d - 5, "answered_status": 204})
    state.deleted.append({"endpoint_id": endpoint_id, "deleted_wall": d, "proof": "delete_404_relist"})
    state.status = "completed"
    (paths.state / "runs").mkdir(parents=True, exist_ok=True)
    state.save(paths.state_file(run_id))
    with guards.Ledger.transaction(paths.ledger) as ledger:
        ledger.add_run(run_id, "E1", "schnell", "acct1", "aaaaaaaaaaaa", 0.64, worst_rate_usd_s=0.00034,
                       drain_reserve_usd=0.0408, observed_wall=t0)
        ledger.update_run(run_id, status="completed", observed_worst_usd=0.10, observed_wall=d, observed_final=True)
        ledger.record_waiver(run_id, t_wall=d + constants.BILL_SETTLE_S + 60, reason="the bill endpoint failed",
                             last_deletion_wall=d)
    return run_id, d


def test_a_mismatched_bills_call_keeps_a_standing_waiver_and_its_commitment(tmp_path):
    """[AD82] The final check's probe as a regression test: a `bills` call whose GET /v2/account
    times out (the state holds a hash) reads a $0.02 bill. Before AD82 the read was recorded,
    replaced the waiver and dropped the commitment from $0.64 to $0.10. Now it is stored for the
    record, never recorded: the waiver stands and the run still commits $0.64."""
    plan = config.load_plan(REPO / "config" / "plan.toml")
    private = config.load_private(REPO / "tests" / "fixtures" / "sim_private.toml", plan)
    data = tmp_path / "data"
    paths = driver.Paths(root=REPO, data=data, plan=REPO / "config" / "plan.toml",
                         private=REPO / "tests" / "fixtures" / "sim_private.toml", private_dir=data / "private")
    clock = FakeClock()
    run_id, d = probe_ledger_run(paths, private, clock)
    before = guards.Ledger.load(paths.ledger)
    assert before.waiver_stands(run_id, last_deletion_wall=d)
    assert before.committed_usd(run_id, d + 99999, last_deletion_wall=d) == pytest.approx(0.64)
    clock.advance(d + constants.BILL_SETTLE_S + 3600 - clock.time())
    production = list(private.accounts["acct1"].production_endpoint_ids)

    class StubClient:
        last_date = None

        def account_id(self):
            raise api.TransportError("GET /v2/account timed out")  # the account id cannot be read

        def list_endpoints(self):
            return [{"id": p, "name": f"prod-{i}", "workers": {"min": 0, "max": 1, "idleTimeout": 5}}
                    for i, p in enumerate(production)]

        def billing_serverless(self, endpoint_id, bucket="hour", start=None, end=None, last_n=None):
            records = [{"serverlessId": endpoint_id, "startTime": "2025-12-10T10:00:00Z",
                        "endTime": "2025-12-10T11:00:00Z", "gpuAmount": 0.02, "totalAmount": 0.02,
                        "cpuAmount": 0.0, "diskAmount": 0.0, "feeAmount": 0.0}]
            raw = json.dumps(billing_body(records, {"bucketSize": bucket, "serverlessId": endpoint_id}))
            return api.BillingRead(records=records, raw_text=raw, sha256=hashlib.sha256(raw.encode()).hexdigest(),
                                   query={"bucketSize": bucket})

    result = driver.collect_bills(StubClient(), guards.RunState.load(paths.state_file(run_id)), plan, private, paths,
                                  clock)
    assert (result.recorded, result.settled, result.identity_ok) == (False, False, False)
    assert result.exit_code(False) == driver.EXIT_FAILED
    after = guards.Ledger.load(paths.ledger)
    assert after.get_run(run_id)["bill"] is None
    assert after.get_run(run_id)["waiver"] == before.get_run(run_id)["waiver"]
    assert after.waiver_stands(run_id, last_deletion_wall=d)
    assert after.committed_usd(run_id, d + 99999, last_deletion_wall=d) == pytest.approx(0.64)
    events = list(read_jsonl(paths.events(run_id)))
    assert [(e["kind"], e["detail"]) for e in events if e["type"] == "deviation"] == [("account_mismatch", "unreadable")]
    (stored,) = result.files
    assert stored.parent == data / "bills" / "acct1" / driver.IDENTITY_MISMATCH_DIR
    assert run_id not in driver.counted_read_walls(paths) and driver.counted_bill_files(paths) == []


def test_a_waived_run_keeps_its_waiver_and_commitment_through_a_mismatched_bills_call(tmp_path):
    """[AD82, AD43, AD57] Through the command line: a waiver, then a `bills` call under another
    account identity reads a bill; nothing is recorded, so the waiver still stands and the
    commitment is unchanged. With the identity back, the counted read replaces the waiver."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.pod.faults["billing"] = ["foreign"]
    assert bench.main("bills", "--run", run_id, "--waive", "--reason", "placeholder: refused reads") == \
        driver.EXIT_FAILED
    before = bench.ledger()
    later = bench.clock.time() + 7 * 24 * 3600.0
    committed = before.committed_usd(run_id, later, last_deletion_wall=deleted)
    bench.pod.bills = [bill(endpoint_id, 0.008)]
    advance_to(bench, bench.clock.time() + 3600.0)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    after = bench.ledger()
    assert after.get_run(run_id)["bill"] is None and after.get_run(run_id)["waiver"] == before.get_run(run_id)["waiver"]
    assert after.waiver_stands(run_id, last_deletion_wall=deleted)
    assert after.committed_usd(run_id, later, last_deletion_wall=deleted) == committed
    bench.pod.account_id = ACCOUNT_ID
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert bench.ledger_run(run_id)["bill"] is not None
    assert not bench.ledger().waiver_stands(run_id, last_deletion_wall=deleted)


def test_a_mismatched_empty_read_does_not_open_the_preview_gate_of_an_e0_run(tmp_path):
    """[AD82, AD54] An empty read of a run without a COMPLETED job (E0) normally counts for the
    preview gate. Made while the account identity does not match, it does not: the next run stays
    refused until a read under the recorded identity is stored."""
    bench = Bench(tmp_path, seed_e0=False)
    assert bench.run("E0") == driver.EXIT_OK, bench.err.getvalue()
    e0, deleted = bench.run_id(), bench.state().last_deletion_wall()
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("bills", "--run", e0) == driver.EXIT_FAILED
    (stored,) = mismatch_files(bench, e0)
    assert json.loads(json.loads(stored.read_text())["response"])["records"] == []
    assert e0 not in driver.counted_read_walls(bench.paths) and bench.ledger_run(e0)["bill"] is None
    bench.pod.account_id = ACCOUNT_ID
    assert bench.run() == driver.EXIT_REFUSED  # E1: the preview gate is still shut
    assert "the preview gate is shut" in bench.err.getvalue() and e0 in bench.err.getvalue()
    assert bench.main("bills", "--run", e0) == driver.EXIT_OK, bench.err.getvalue()
    assert driver.counted_read_walls(bench.paths)[e0] == [bench.clock.time()]
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()


@pytest.mark.parametrize("identity", ["other", "unreadable_now"])
def test_bills_waive_is_refused_under_an_identity_mismatch_before_any_read(tmp_path, identity):
    """[AD82] A waiver opens the preview gate, which needs a trusted identity: with a mismatch (or
    an account id that cannot be read while the state holds a hash) `bills --waive` refuses with
    exit 2 right after the account-id read: no list, no bill read, nothing stored or written, the
    same advice. Once the state holds "unreadable", a raising read matches and the waiver is made."""
    bench = Bench(tmp_path)
    run_id, _endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.pod.faults["billing"] = ["foreign"]  # this call's read would fail: a waiver would be recorded
    if identity == "other":
        bench.pod.account_id = "placeholder-other-account-id"
    else:
        bench.pod.faults["account"] = ["forbidden"]
    events_before = bench.paths.events(run_id).read_text()
    calls = len(bench.pod.calls)
    reason = "placeholder: the bill endpoint refuses this endpoint's records"
    assert bench.main("bills", "--run", run_id, "--waive", "--reason", reason) == driver.EXIT_REFUSED
    err = bench.err.getvalue()
    assert "refused: --waive needs a trusted account identity" in err
    assert f"bin/s2zb teardown --run {run_id} --accept-identity --reason TEXT" in err
    assert [c[2] for c in bench.pod.calls[calls:]] == ["/v2/account"]  # no list, no bill read
    assert bench.paths.events(run_id).read_text() == events_before
    assert bench.ledger_run(run_id)["waiver"] is None and bench.ledger_run(run_id)["bill"] is None
    assert counted_files(bench, run_id) == [] and mismatch_files(bench, run_id) == []
    state = bench.state(run_id)
    state.account_identity = guards.UNREADABLE_IDENTITY
    state.save(bench.paths.state_file(run_id))
    bench.pod.faults["account"] = ["forbidden"]
    bench.pod.faults["billing"] = ["foreign"]
    assert bench.main("bills", "--run", run_id, "--waive", "--reason", reason) == driver.EXIT_FAILED
    assert bench.ledger_run(run_id)["waiver"]["reason"] == reason


def test_a_mismatched_read_still_raises_markers_from_its_own_amounts(tmp_path):
    """[AD82] A marker only stops things, so a doubtful read may still stop the study: a mismatched
    read whose GPU sum fails the bound check (the same comparison as bound_check_ok, on the read's
    amounts) sets bound_check_failed, and the hour-bucket alarm fires on its buckets; nothing is
    recorded. A later mismatched read below the floor at d + 24 h sets bill_below_floor."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.5),
                       bill(endpoint_id, 0.004, start="2025-12-09T05:00:00Z", end="2025-12-09T06:00:00Z")]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    bound, alarm = bench.ledger().markers
    assert (bound["reason"], bound["run_id"]) == ("bound_check_failed", run_id)
    assert "billed GPU $0.504000 exceeds the observed bound" in bound["detail"]
    assert bound["detail"].endswith(driver.MISMATCHED_READ_NOTE)
    assert alarm["reason"] == "hour_bucket_alarm" and alarm["detail"] == f"{run_id}#0/2025-12-09T05:00:00.000Z"
    assert [e["marker_id"] for e in only(bench.events(run_id), "marker")] == [bound["id"], alarm["id"]]
    assert ("marker", {"arm": "E1", "model": "schnell", "status": "bound_check_failed"}) in bench.notes
    assert "bound check: FAILED" in bench.out.getvalue()
    assert bench.ledger_run(run_id)["bill"] is None and run_id not in driver.counted_read_walls(bench.paths)
    floor_bench = Bench(tmp_path / "floor")
    run_id, endpoint_id, deleted = finished_run(floor_bench)
    floor_bench.pod.bills = [bill(endpoint_id, 0.0005)]
    advance_to(floor_bench, deleted + constants.BILL_SETTLED_S + 60.0)
    floor_bench.pod.faults["account"] = ["forbidden"]
    assert floor_bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    (marker,) = floor_bench.ledger().markers
    assert marker["reason"] == "bill_below_floor" and "is below the floor" in marker["detail"]
    assert marker["detail"].endswith(driver.MISMATCHED_READ_NOTE)
    assert floor_bench.ledger_run(run_id)["bill"] is None


def test_a_mismatched_read_within_the_bound_sets_no_marker(tmp_path):
    """[AD82] The bound check on the read's own amounts passes for a bill within the bound: no
    marker; exit 1 only for the mismatch."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    assert bench.ledger().markers == [] and "bound check: ok" in bench.out.getvalue()


def test_counting_readers_skip_every_document_whose_identity_is_not_ok(tmp_path):
    """[AD82] stored_reads, counted_read_walls and counted_bill_files read only bills/*/*.json and
    skip a document whose identity_ok is not true, wherever it lies; a normal read counts."""
    bench = Bench(tmp_path, seed_e0=False)
    e0 = bench.seed_run("E0", read=False)
    state = bench.state(e0)
    endpoint_id, due = state.created[0]["endpoint_id"], state.last_deletion_wall() + constants.BILL_SETTLE_S
    normal = bench.store_read(e0, endpoint_id, due + 60.0)
    text = json.dumps(billing_body([], {"bucketSize": "hour", "serverlessId": endpoint_id}))
    read = api.BillingRead(records=[], raw_text=text, sha256=hashlib.sha256(text.encode()).hexdigest(),
                           query={"bucketSize": "hour", "serverlessId": endpoint_id})
    apart = driver.store_bill(bench.paths, "acct1", e0, 0, endpoint_id, read, due + 120.0, identity_ok=False)
    assert apart.parent == bench.paths.bills / "acct1" / driver.IDENTITY_MISMATCH_DIR
    flagged = bench.paths.bills / "acct1" / f"{e0}--ep0--flagged.json"  # a flagged document at the counted depth
    flagged.write_text(json.dumps({**json.loads(normal.read_text()), "read_wall": due + 180.0, "identity_ok": False}))
    assert driver.counted_read_walls(bench.paths) == {e0: [due + 60.0]}
    assert [r["read_wall"] for r in driver.stored_reads(bench.paths)] == [due + 60.0]
    assert driver.counted_bill_files(bench.paths) == [normal]


def test_the_reconcile_inputs_leave_out_reads_made_under_an_identity_mismatch(tmp_path, monkeypatch):
    """[AD82] run_reconcile hands reconcile the counted files one by one (counted_bill_files), so a
    read stored under identity_mismatch/ reaches neither its bills nor its reads."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    advance_to(bench, bench.clock.time() + 60.0)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("bills", "--run", run_id) == driver.EXIT_FAILED
    (counted,), (apart,) = counted_files(bench, run_id), mismatch_files(bench, run_id)
    loaded, seen = [], {}
    monkeypatch.setattr(reconcile, "load_bills", lambda files, **kw: loaded.append((list(files), kw)) or [])
    monkeypatch.setattr(reconcile, "reconcile", lambda *a, **kw: seen.update(args=a, kwargs=kw) or "report")
    report, _notes = driver.run_reconcile(bench.paths, "E1")
    assert report == "report"
    expected = driver.counted_bill_files(bench.paths)  # this run's counted read and the seeded E0 read
    assert counted in expected and apart not in expected and all(p.parent.name == "acct1" for p in expected)
    (e0_read,) = [p for p in expected if p.name.startswith("e0-")]
    given = [p for p in expected if p != e0_read]  # [AD147] E0's bills never reach reconcile
    assert driver.analysis_bill_files(bench.paths) == given == [counted]
    assert loaded == [(given, {}), (given, {"latest_only": False})]


def test_reconcile_and_report_leave_the_calibration_arms_bills_out_as_the_export_does(tmp_path, monkeypatch):
    """[AD147] An E0 bill read holding a record (the lifecycle drill was charged) reaches neither
    reconcile nor numbers.json, so no note counts its endpoint and report over the export (which
    leaves E0's bills out) reproduces numbers.json; calibration.json still reads it."""
    from s2zbench import analysis, figures, sanitize

    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    (e0_run,) = bench.seeds  # known from its state file and the ledger, as the export knows it
    e0_endpoint = bench.state(e0_run).created[0]["endpoint_id"]
    e0_read = bench.store_read(e0_run, e0_endpoint, bench.clock.time(), records=[bill(e0_endpoint, 0.009)],
                               record=False)
    left_out = sanitize.calibration_bills(driver._run_dirs(bench.paths), bench.paths.bills,
                                          bench.paths.state / "runs")
    assert {p.name for p in left_out} >= {e0_read.name} and e0_read in driver.counted_bill_files(bench.paths)
    assert all(p.name.startswith("e0-") for p in left_out)
    report, _notes = driver.run_reconcile(bench.paths, "E1")
    assert not any("without sessions in scope were ignored" in n for n in report.notes)
    assert not any(r.endpoint_id == e0_endpoint for r in reconcile.load_bills(driver.analysis_bill_files(bench.paths)))
    seen = {}
    monkeypatch.setattr(analysis, "summarize", lambda *a, **kw: seen.update(args=a, kwargs=kw) or {})
    monkeypatch.setattr(figures, "render", lambda *a, **kw: [])
    assert driver.run_report(bench.paths, report, lambda line: None)
    assert {p.resolve() for p in seen["kwargs"]["left_out_bills"]} == {p.resolve() for p in left_out}


def test_a_novel_key_in_a_bill_body_is_logged_once_as_shape_novelty(tmp_path):
    """[A6] The key goes into `field`, never into the detail; once per run and body type."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [{**bill(endpoint_id, 0.008), "novelField": 1}]
    advance_to(bench, deleted + constants.BILL_SETTLE_S)
    for _ in range(2):
        assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    (dev,) = deviations(bench.events(run_id), "shape_novelty")
    assert (dev["body_type"], dev["field"]) == ("billing_record", "novelField") and "novelField" not in dev["detail"]


def test_bills_and_teardown_refuse_while_the_runs_lock_is_held(tmp_path):
    """[T6] The run process holds its lock; bills and teardown --run refuse (exit 2), no key read."""
    bench = Bench(tmp_path)
    run_id, _endpoint_id, _deleted = finished_run(bench)
    reads = len(bench.key_reads)
    lock = gates.RunLock(bench.paths.state, run_id).acquire()
    try:
        assert bench.main("bills", "--run", run_id) == driver.EXIT_REFUSED
        assert bench.main("teardown", "--run", run_id) == driver.EXIT_REFUSED
        assert "is locked by another process" in bench.err.getvalue()
    finally:
        lock.release()
    assert len(bench.key_reads) == reads


@pytest.mark.parametrize("case, message", [
    ("no_reason", "--waive needs --reason TEXT"), ("too_soon", "accepted from 2 h after the run's last confirmed"),
    ("no_deletion", "has no confirmed deletion yet"), ("counted", "a counted read made at least 2 h after"),
    ("standing", "already has a waiver that stands")])
def test_bills_waive_refuses_before_any_read_unless_its_preconditions_hold(tmp_path, case, message):
    """[AD43, AD66] An empty reason, no confirmed deletion, now < d + 2 h, a waiver that still
    stands, or a counted read made at least 2 h after d: exit 2, before the key and any read."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    reason = ("--reason", "placeholder: the console shows no bill")
    if case == "no_reason":
        reason = ("--reason", " ")
    elif case == "no_deletion":
        state = bench.state(run_id)
        state.deleted = []
        state.save(bench.paths.state_file(run_id))
    elif case in ("counted", "standing"):
        advance_to(bench, deleted + constants.BILL_SETTLE_S)
        with guards.Ledger.transaction(bench.paths.ledger) as ledger:
            if case == "counted":
                ledger.record_bill(run_id, read_wall=bench.clock.time(), amounts=guards.BillAmounts(0.008, 0.008, 0, 0, 0),
                                   floor_usd=0.0, settled=False)
            else:
                ledger.record_waiver(run_id, t_wall=bench.clock.time(), reason="placeholder", last_deletion_wall=deleted)
    reads, calls = len(bench.key_reads), len(bench.pod.calls)
    assert bench.main("bills", "--run", run_id, "--waive", *reason) == driver.EXIT_REFUSED
    assert message in bench.err.getvalue()
    assert len(bench.key_reads) == reads and len(bench.pod.calls) == calls


def test_bills_waive_records_a_waiver_when_this_calls_own_read_fails(tmp_path):
    """[AD43, AD57, AD66] An A2 refusal (a record naming another endpoint) is an error answer: the
    waiver is recorded with a bill_waived deviation naming the error class and HTTP status (never a
    body), the note is printed, the exit is 1, and the preview gate is open for this deletion."""
    bench = Bench(tmp_path)
    run_id, _endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert driver.counted_read_walls(bench.paths).get(run_id) is None
    bench.pod.faults["billing"] = ["foreign"]
    reason = "placeholder: the bill endpoint refuses this endpoint's records"
    assert bench.main("bills", "--run", run_id, "--waive", "--reason", reason) == driver.EXIT_FAILED
    waiver = bench.ledger_run(run_id)["waiver"]
    assert waiver == {"t_wall": bench.clock.time(), "reason": reason}
    (dev,) = deviations(bench.events(run_id), "bill_waived")
    assert dev["detail"] == f"bill waived by the owner: {reason}; failed read(s): UnexpectedResponse (HTTP 200)"
    out = bench.out.getvalue()
    assert "opens the preview gate for this deletion only" in out and "never lowers a commitment" in out
    assert EXPORT_RULE_TEXT in out
    ledger, states = bench.ledger(), guards.load_all_states(bench.paths.state)
    assert run_id in gates.standing_waivers(ledger, states)
    assert gates.preview_gate_problems(states, driver.counted_read_walls(bench.paths), bench.clock.time(),
                                       waived=gates.standing_waivers(ledger, states)) == []
    assert not list((bench.paths.bills / "acct1").glob(f"{run_id}--*.json"))  # a refused read is never stored


def test_an_empty_read_before_24_h_is_no_failure_so_no_waiver_is_recorded(tmp_path):
    """[AD59] Before d + 24 h an empty read of a run with a COMPLETED job may only be early."""
    bench = Bench(tmp_path)
    run_id, _endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id, "--waive", "--reason", "placeholder") == driver.EXIT_OK
    assert bench.ledger_run(run_id)["waiver"] is None
    assert "no waiver recorded: no read failed" in bench.out.getvalue()


def test_the_way_out_of_a_bill_that_stays_empty(tmp_path):
    """[AD59, AD81] An E1 run whose bill stays empty: at d + 24 h a read is empty and sets
    bill_below_floor; the owner writes the cause down and acks; `bills --waive` (its own read is
    empty again and qualifies) records the waiver; then the next plan passes the preview gate. It
    plans E0, which AD62 does not refuse (an acknowledged bill_below_floor on this E1 run refuses
    an unchanged E1 repeat, and a waived E1 run keeps E2 shut), and that run goes ahead."""
    bench = Bench(tmp_path)
    e1, _endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLED_S + 60.0)
    assert bench.main("bills", "--run", e1) == driver.EXIT_FAILED
    (marker,) = bench.ledger().markers
    assert (marker["id"], marker["reason"], marker["run_id"]) == ("M1", "bill_below_floor", e1)
    assert "(an empty read of a run with a COMPLETED job)" in marker["detail"]
    assert plan_cmd(bench, "E0") == driver.EXIT_REFUSED  # the marker refuses every plan until the ack
    cause = "placeholder: the console shows no charge; written down as a section-10 pilot amendment"
    assert bench.main("ack", "--marker", "M1", "--reason", cause) == driver.EXIT_OK, bench.err.getvalue()
    reason = "placeholder: the bill stays empty 24 h after the deletion"
    assert bench.main("bills", "--run", e1, "--waive", "--reason", reason) == driver.EXIT_FAILED
    assert bench.ledger_run(e1)["waiver"]["reason"] == reason and len(bench.ledger().markers) == 1
    (dev,) = deviations(bench.events(e1), "bill_waived")
    assert dev["detail"].endswith("failed read(s): empty")
    bench.out.truncate(0)
    assert plan_cmd(bench, "E0") == driver.EXIT_OK, bench.err.getvalue()
    out = bench.out.getvalue()
    assert "preview gate: open" in out
    _attempt, token = printed_token(out)
    assert plan_cmd(bench, "E1") == driver.EXIT_REFUSED  # AD62: E1 may not be repeated unchanged
    assert "A failed pilot run is not repeated unchanged" in bench.err.getvalue()
    assert bench.run("E0", token=token) == driver.EXIT_OK, bench.err.getvalue()


def test_bills_waive_does_not_enforce_the_ack_order(tmp_path):
    """[AD80] The --waive call's own read may be the empty read that sets bill_below_floor: the
    marker and the waiver come from one call; plan still refuses until the ack."""
    bench = Bench(tmp_path)
    e1, _endpoint_id, deleted = finished_run(bench)
    advance_to(bench, deleted + constants.BILL_SETTLED_S + 60.0)
    assert bench.main("bills", "--run", e1, "--waive", "--reason", "placeholder: empty bill") == driver.EXIT_FAILED
    (marker,) = bench.ledger().markers
    assert marker["reason"] == "bill_below_floor" and marker["ack"] is None
    assert bench.ledger_run(e1)["waiver"] is not None
    assert plan_cmd(bench, "E0") == driver.EXIT_REFUSED
    assert bench.main("ack", "--marker", "M1", "--reason", "placeholder: cause written down") == driver.EXIT_OK
    assert plan_cmd(bench, "E0") == driver.EXIT_OK, bench.err.getvalue()


# ---------------------------------------------------------------------------------------------
# `ack` [L8, AD17, P1]


def test_ack_clears_one_marker_and_logs_marker_acked_in_its_run(tmp_path):
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_marker("bound_check_failed", account_label="acct1", run_id=e0, t_wall=bench.clock.time())
    offline = types.SimpleNamespace(isolated=0, no_site=0, ignore_environment=0, safe_path=False)
    reason = "placeholder: protocol section 10 amendment 3 addresses it"
    assert bench.main("ack", "--marker", "M1", "--reason", reason, flags=offline) == driver.EXIT_OK
    assert "warning: process check" in bench.err.getvalue()  # an offline command only warns
    (marker,) = bench.ledger().markers
    assert marker["ack"] == {"t_wall": bench.clock.time(), "reason": reason}
    (dev,) = deviations(bench.events(e0), "marker_acked")
    assert dev["detail"] == f"marker M1 (bound_check_failed) acknowledged by the owner: {reason}"
    out = bench.out.getvalue()
    assert EXPORT_RULE_TEXT in out and "should cite the protocol amendment" in out
    assert bench.key_reads == [] and bench.pod.calls == []


@pytest.mark.parametrize("case, message", [("unknown", "has no marker M9"), ("acked", "already acknowledged"),
                                           ("empty", "needs a non-empty --reason"), ("locked", "is locked")])
def test_ack_refuses_an_unknown_or_acknowledged_marker_an_empty_reason_and_a_held_lock(tmp_path, case, message):
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_marker("balance_drop", account_label="acct1", run_id=e0, t_wall=bench.clock.time())
        if case == "acked":
            ledger.ack_marker("M1", reason="placeholder", t_wall=bench.clock.time())
    marker, reason = ("M9" if case == "unknown" else "M1"), ("" if case == "empty" else "placeholder: checked")
    lock = gates.RunLock(bench.paths.state, e0).acquire() if case == "locked" else None
    try:
        assert bench.main("ack", "--marker", marker, "--reason", reason) == driver.EXIT_REFUSED
    finally:
        if lock is not None:
            lock.release()
    assert message in bench.err.getvalue()
    if case != "acked":
        assert bench.ledger().markers[0]["ack"] is None
    assert not bench.paths.events(e0).exists()  # nothing was written


# ---------------------------------------------------------------------------------------------
# `teardown --run` [T1-T8, AD44, AD50, AD71, R16]


def crashed_run(bench: Bench, *, listed=True, identity=ACCOUNT_ID, stop=None, start_extra=None,
                endpoint="bench-endpoint-9999", deleted=False, pending=False) -> str:
    """A run whose process died mid-run: its state (running, the account identity of `identity`),
    a running ledger record, run_start (and `stop`) events, its saved production snapshot, and its
    endpoint, listed on the MiniPod unless `listed` is false. `deleted`: the state already marks
    the endpoint deleted (with a DELETE sent); `pending`: a create was pending and never resolved."""
    t0 = bench.clock.time() - 3600.0 - len(bench.seeds)
    run_id = config.make_run_id("E1", "schnell", t0)
    name = bodies.endpoint_name("E1", "schnell", t0, run_id)
    if listed:
        bench.pod.endpoints[endpoint] = {"id": endpoint, "name": name, "workers": {"min": 0, "max": 1, "idleTimeout": 5}}
    private = bench.private()
    ident = identity if identity in (None, guards.UNREADABLE_IDENTITY) else \
        gates.account_identity_hash(private.salt.value, identity)
    created = [] if pending else [{"endpoint_id": endpoint, "name": name, "created_wall": t0 + 5.0}]
    state = guards.RunState(
        run_id=run_id, arm="E1", model="schnell", account_label="acct1", account_identity=ident,
        pending_create={"name": name, "t_wall": t0 + 4.0} if pending else None, created=created,
        deleted=[{"endpoint_id": endpoint, "deleted_wall": t0 + 900.0, "proof": "delete_404_relist"}] if deleted else [],
        delete_sent=[{"endpoint_id": endpoint, "t_wall": t0 + 890.0, "answered_status": 204}] if deleted else [],
        status="completed" if deleted else "running")
    state.save(bench.paths.state_file(run_id))
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_run(run_id, "E1", "schnell", "acct1", f"crashed{len(bench.seeds):05d}", 0.3,
                       worst_rate_usd_s=A40_RATE, drain_reserve_usd=0.04, observed_wall=t0 + 60.0,
                       status="completed" if deleted else "running")
        ledger.update_run(run_id, observed_worst_usd=0.01, observed_final=deleted)
    events = driver.EventLog(bench.paths.events(run_id), run_id, bench.clock)
    start = {"arm": "E1", "model": "schnell", "account_label": "acct1", "simulate": False,
             "settings": {"idle_timeout_s": 5, "gpu": "A40"}, "globals": {"bill_initializing": True},
             "rule_constants": {"uptime_lag_s": constants.UPTIME_LAG_S}, "workers_max": 1}
    events.emit("run_start", **{**start, **(start_extra or {})})
    if stop is not None:
        events.emit("stop", **stop)
    rows = [{"id": e["id"], "name": e["name"], "workers": {"min": e["workers"].get("min"), "max": e["workers"].get("max"),
                                                           "idleTimeout": e["workers"].get("idleTimeout")}}
            for e in bench.pod.endpoints.values()]
    gates.save_snapshot(bench.root / "private", run_id, gates.production_snapshot(rows, private, "acct1", t0))
    bench.seeds.append(run_id)
    return run_id


def test_teardown_finishes_an_interrupted_run_and_records_it_ended_in_error(tmp_path):
    """[T5, L2, R16] recovery_start, the account identity, the endpoint proven deleted, then state
    and ledger status error, observed_final false (the run was active) and a run_end; a second
    call has nothing to tear down."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert "bench-endpoint-9999" not in bench.pod.endpoints
    events = bench.events(run_id)
    (recovery,) = only(events, "recovery_start")
    assert recovery == {**recovery, "command": "teardown", "accept_vanished": False, "accept_identity": False,
                        "state_status": "running", "ledger_status": "running"}
    assert [e["type"] for e in events if e["seq"] > recovery["seq"] and e["type"] != "workers"] == [
        "endpoint_deleted", "teardown", "run_end"]
    state = bench.state(run_id)
    assert state.deleted_ids() == {"bench-endpoint-9999"} and state.status == "error"
    assert [e["answered_status"] for e in state.delete_sent] == [204]  # [AD45]
    run = bench.ledger_run(run_id)
    assert (run["status"], run["observed_final"]) == ("error", False)
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "error"
    assert only(events, "teardown")[0]["proof"] == "delete_404_relist"
    assert bench.ledger().markers == [] and bench.awake_calls == 1
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK
    assert "nothing to tear down" in bench.out.getvalue()
    assert len(only(bench.events(run_id), "run_end")) == 1


def test_teardown_records_the_stop_the_dead_process_logged(tmp_path):
    """[AD44] The ledger has no stop reason; the events before recovery_start hold a marker stop
    naming another run's marker: teardown --run records the reason and the marker ids, so the run
    does not count toward MAX_ATTEMPTS."""
    bench = Bench(tmp_path)
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_marker("balance_drop", account_label="acct1", run_id=bench.seeds[0], t_wall=bench.clock.time())
        ledger.ack_marker("M1", reason="placeholder: checked", t_wall=bench.clock.time())
    run_id = crashed_run(bench, stop={"reason": "marker", "detail": "unacknowledged stop-everything marker(s)",
                                      "markers": [{"marker_id": "M1", "reason": "balance_drop",
                                                   "run_id": bench.seeds[0]}]})
    assert bench.ledger().counted_attempts("E1", "schnell") == 1
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    run = bench.ledger_run(run_id)
    assert (run["stop_reason"], run["stop_marker_ids"]) == ("marker", ["M1"])
    assert bench.ledger().counted_attempts("E1", "schnell") == 0
    assert bench.events(run_id)[-1]["stop_reason"] == "marker"


def test_teardown_under_another_account_identity_confirms_nothing_until_accept_identity(tmp_path):
    """[T4.5, AD50] A mismatch logs account_mismatch: PATCH and DELETE still run, nothing is
    confirmed deleted (exit 1, a teardown_incomplete marker). --accept-identity needs a reason;
    with one (the account guard passes) it logs the reason, records the current identity, and the
    deletion is proven: the DELETE sent before counts (delete_sent)."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    bench.pod.account_id = "placeholder-other-account-id"
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    events = bench.events(run_id)
    mismatches = deviations(events, "account_mismatch")
    assert "nothing is confirmed deleted" in mismatches[0]["detail"]
    assert bench.pod.requests("DELETE") and bench.state(run_id).deleted == []
    assert bench.state(run_id).delete_sent_ids() == {"bench-endpoint-9999"}
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete"]
    assert ("teardown_incomplete", {"arm": "E1", "model": "schnell", "status": "error"}) in bench.notes
    assert bench.main("teardown", "--run", run_id, "--accept-identity") == driver.EXIT_REFUSED
    assert "--accept-identity needs --reason TEXT" in bench.err.getvalue()
    assert bench.main("teardown", "--run", run_id, "--reason", "placeholder") == driver.EXIT_REFUSED
    reason = "placeholder: the key was rotated to a new account id; the protected endpoints are visible"
    assert bench.main("teardown", "--run", run_id, "--accept-identity", "--reason", reason) == driver.EXIT_OK, \
        bench.err.getvalue()
    events = bench.events(run_id)
    assert only(events, "recovery_start")[-1]["accept_identity"] is True
    assert deviations(events, "account_mismatch")[-1]["detail"].endswith(f"accepted the current identity: {reason}")
    private = bench.private()
    state = bench.state(run_id)
    assert state.account_identity == gates.account_identity_hash(private.salt.value, "placeholder-other-account-id")
    assert state.deleted_ids() == {"bench-endpoint-9999"} and state.status == "error"
    assert EXPORT_RULE_TEXT in bench.out.getvalue()
    assert len(bench.ledger().markers) == 1  # an unfinished teardown sets its marker once


def test_accept_identity_refuses_while_the_account_guard_refuses_and_changes_nothing(tmp_path):
    """[AD50] The key reaches an account whose protected endpoints are not visible: exit 2, no
    recovery_start, no identity recorded."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    bench.pod.account_id = "placeholder-other-account-id"
    for pid in PROD_IDS:
        del bench.pod.endpoints[pid]
    before = bench.paths.events(run_id).read_text()
    assert bench.main("teardown", "--run", run_id, "--accept-identity", "--reason", "placeholder") == \
        driver.EXIT_REFUSED
    assert "account guard" in bench.err.getvalue()
    assert bench.paths.events(run_id).read_text() == before and bench.pod.requests("DELETE") == []
    assert bench.state(run_id).account_identity == gates.account_identity_hash(bench.private().salt.value, ACCOUNT_ID)


def test_an_unreadable_account_id_confirms_nothing_until_unreadable_is_accepted(tmp_path):
    """[AD50, AD71] A raising account-id read logs account_mismatch "unreadable" and confirms
    nothing; --accept-identity then records "unreadable", and a later raising read matches it,
    while a successful read is a mismatch until --accept-identity records the hash."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    bench.pod.faults["account"] = ["forbidden"]
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    assert deviations(bench.events(run_id), "account_mismatch")[0]["detail"] == "unreadable"
    assert bench.state(run_id).deleted == []
    bench.pod.faults["account"] = ["forbidden"]
    assert bench.main("teardown", "--run", run_id, "--accept-identity", "--reason", "placeholder: no account scope") \
        == driver.EXIT_OK, bench.err.getvalue()
    state = bench.state(run_id)
    assert state.account_identity == guards.UNREADABLE_IDENTITY and state.deleted_ids() == {"bench-endpoint-9999"}
    count = len(deviations(bench.events(run_id), "account_mismatch"))
    bench.pod.faults["account"] = ["forbidden"]
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK
    assert len(deviations(bench.events(run_id), "account_mismatch")) == count  # a raising read matches
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK
    assert "the state records the identity as unreadable" in deviations(bench.events(run_id), "account_mismatch")[-1]["detail"]


def test_accept_vanished_proves_a_vanished_id_gone_over_ten_minutes(tmp_path):
    """[T4.1] A 404 for an id no DELETE was sent to marks it vanished (exit 1, the exact command
    printed); --accept-vanished needs a 404, three complete lists over 600 s without it, and a
    second 404 at least 30 s after the first: then vanished_accepted, confirm_deleted (proof
    vanished_accepted) and endpoint_deleted."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, listed=False)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    assert bench.state(run_id).vanished_ids() == {"bench-endpoint-9999"}
    assert f"bin/s2zb teardown --run {run_id} --accept-vanished" in bench.err.getvalue()
    assert deviations(bench.events(run_id), "vanished")
    lists_before = len([c for c in bench.pod.requests("GET") if c[2] == "/v2/serverless"])
    start = bench.clock.time()
    assert bench.main("teardown", "--run", run_id, "--accept-vanished") == driver.EXIT_OK, bench.err.getvalue()
    assert bench.clock.time() - start >= constants.VANISHED_MIN_SPAN_S
    state = bench.state(run_id)
    assert state.deleted == [{"endpoint_id": "bench-endpoint-9999", "deleted_wall": state.deleted[0]["deleted_wall"],
                              "proof": "vanished_accepted"}] and state.vanished == []
    events = bench.events(run_id)
    (accepted,) = deviations(events, "vanished_accepted")
    (deleted,) = only(events, "endpoint_deleted")
    assert deleted["proof"] == "vanished_accepted" and accepted["seq"] < deleted["seq"]
    lists = [c for c in bench.pod.requests("GET") if c[2] == "/v2/serverless"][lists_before:]
    assert len(lists) >= constants.VANISHED_MIN_LISTS + 2  # account check, three lists, the final re-list


def test_accept_vanished_lists_skip_the_pause_kept_for_production_tooling(tmp_path):
    """[AD152] --accept-vanished's complete lists are teardown lists [AD116]: a read that leaves the
    hour window below the floor kept for production tooling does not hold them, so the vanished id
    is still proven gone within the usual span instead of staying vanished."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, listed=False)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    low = {"RateLimit": '"hour";r=1;t=1800', "RateLimit-Policy": '"hour";q=100;w=3600'}

    def low_window_on_the_vanished_read(pod, method, path):
        if method == "GET" and path == "/v2/serverless/bench-endpoint-9999":
            return problem(404, "Not Found", "endpoint not found", low)
        return None

    bench.pod.hooks.append(low_window_on_the_vanished_read)
    start = bench.clock.time()
    assert bench.main("teardown", "--run", run_id, "--accept-vanished") == driver.EXIT_OK, bench.err.getvalue()
    assert bench.clock.time() - start < 1800.0
    assert bench.state(run_id).deleted_ids() == {"bench-endpoint-9999"}


def test_a_vanished_id_listed_again_stays_vanished(tmp_path):
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, listed=False)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED

    def listed_again(pod, method, path):  # every complete list shows the id, though its GET is a 404
        if method == "GET" and path == "/v2/serverless":
            row = {"id": "bench-endpoint-9999", "name": "s2zb-elsewhere", "workers": {"min": 0, "max": 0}}
            return reply(200, {"endpoints": [row] + [copy.deepcopy(e) for e in pod.endpoints.values()],
                               "pagination": {"nextCursor": None, "hasNextPage": False}})
        return None

    bench.pod.hooks.append(listed_again)
    assert bench.main("teardown", "--run", run_id, "--accept-vanished") == driver.EXIT_FAILED
    assert bench.state(run_id).vanished_ids() == {"bench-endpoint-9999"}


def test_teardown_reopens_a_deleted_id_that_is_still_listed(tmp_path):
    """[T4.3, T4.4] A deleted id still listed: re-opened after a fresh read-back (its delete_sent
    entries cleared), then PATCH, drain and DELETE again; only the new DELETE proves it."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, deleted=True)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events(run_id)
    assert deviations(events, "reopened_deleted")[0]["endpoint_id"] == "bench-endpoint-9999"
    state = bench.state(run_id)
    assert state.deleted_ids() == {"bench-endpoint-9999"} and len(state.delete_sent) == 1
    assert state.delete_sent[0]["t_wall"] >= bench.clock.time() - 300.0  # the entry of the DELETE sent now
    assert len(bench.pod.requests("PATCH")) == 1 and len(bench.pod.requests("DELETE")) == 1
    assert "bench-endpoint-9999" not in bench.pod.endpoints


def test_an_endpoint_with_the_runs_name_in_no_state_is_never_adopted(tmp_path):
    """[T6] own_name_leftover (count only), the name printed with "delete it in the console", exit 1."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    name = bench.state(run_id).created[0]["name"]
    bench.pod.endpoints["bench-endpoint-8888"] = {"id": "bench-endpoint-8888", "name": name,
                                                  "workers": {"min": 0, "max": 1}}
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    (dev,) = deviations(bench.events(run_id), "own_name_leftover")
    assert dev["detail"].startswith("1 bench endpoint(s)") and "bench-endpoint-8888" not in dev["detail"]
    assert f"own-name leftover {name}: delete it in the console" in bench.out.getvalue()
    assert "bench-endpoint-8888" in bench.pod.endpoints and "bench-endpoint-9999" not in bench.pod.endpoints


def test_teardown_resolves_a_pending_create_by_its_exact_name(tmp_path):
    """The run died between the create POST and its answer: teardown --run adopts the one endpoint
    with the pending name and deletes it."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, pending=True)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events(run_id)
    assert [u["resolution"] for u in only(events, "create_unknown")] == ["adopted"]
    state = bench.state(run_id)
    assert state.pending_create is None and state.deleted_ids() == {"bench-endpoint-9999"}


def test_teardown_without_a_state_file_closes_a_running_record_when_nothing_carries_its_name(tmp_path):
    """[T6] Step 1: no state, a running ledger record: closed as error with observed_final true and
    an empty state file, unless an endpoint carries the run's name (refused, delete it in the
    console). No record and no state: unknown run."""
    bench = Bench(tmp_path)
    run_id = "e1-schnell-20251210T080000Z"
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_run(run_id, "E1", "schnell", "acct1", "nostate00001", 0.3, worst_rate_usd_s=A40_RATE,
                       drain_reserve_usd=0.04, observed_wall=bench.clock.time() - 3600)
    name = bodies.endpoint_name("E1", "schnell", bench.clock.time() - 7200, run_id)
    bench.pod.endpoints["bench-endpoint-7777"] = {"id": "bench-endpoint-7777", "name": name, "workers": {"min": 0, "max": 1}}
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_REFUSED
    assert f"{name}; delete it in the console" in bench.err.getvalue()
    del bench.pod.endpoints["bench-endpoint-7777"]
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    run = bench.ledger_run(run_id)
    assert (run["status"], run["observed_final"]) == ("error", True)
    state = bench.state(run_id)
    assert state.status == "error" and state.created == [] and state.account_identity is None
    assert bench.main("teardown", "--run", "e1-schnell-20251210T070000Z") == driver.EXIT_REFUSED
    assert "unknown run" in bench.err.getvalue()


def test_teardown_closes_a_planned_state_without_a_ledger_record_without_a_key(tmp_path):
    """[T6] Step 2: a run refused before it started leaves a planned state; it moves to closed/."""
    bench = Bench(tmp_path)
    run_id = "e1-schnell-20251210T090000Z"
    guards.RunState(run_id=run_id, arm="E1", model="schnell", account_label="acct1").save(bench.paths.state_file(run_id))
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert bench.paths.closed_state_file(run_id).is_file() and not bench.paths.state_file(run_id).exists()
    assert bench.key_reads == [] and bench.pod.calls == []


def test_teardown_compares_the_snapshot_only_for_a_run_active_when_it_began(tmp_path):
    """[L10, AD50] A crashed run's teardown compares the production endpoints with its snapshot
    (production_changed marker and count-only deviation); a finished run's is not compared again."""
    bench = Bench(tmp_path)
    finished, _endpoint_id, _deleted = finished_run(bench)
    crashed = crashed_run(bench)
    bench.pod.endpoints[PROD_IDS[0]]["workers"] = {"min": 0, "max": 3}
    assert bench.main("teardown", "--run", finished) == driver.EXIT_OK, bench.err.getvalue()
    assert deviations(bench.events(finished), "production_changed") == [] and bench.ledger().markers == []
    assert bench.main("teardown", "--run", crashed) == driver.EXIT_OK, bench.err.getvalue()
    (dev,) = deviations(bench.events(crashed), "production_changed")
    assert dev["detail"] == "1 change(s) to the account's protected endpoints since the run's snapshot"
    (marker,) = bench.ledger().markers
    assert (marker["reason"], marker["run_id"]) == ("production_changed", crashed)
    assert only(bench.events(crashed), "marker")[0]["marker_id"] == marker["id"]


def test_teardown_drains_with_the_runs_own_settings(tmp_path, monkeypatch):
    """[R16] Teardown gets bill_initializing, uptime_lag_s and workers_max from the run's run_start."""
    bench = Bench(tmp_path)
    seen = []

    class Recording(driver.Teardown):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(driver, "Teardown", Recording)
    run_id = crashed_run(bench, start_extra={"globals": {"bill_initializing": False},
                                             "rule_constants": {"uptime_lag_s": 60.0}})
    assert bench.plan().global_.bill_initializing is True
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    (kwargs,) = seen
    assert (kwargs["bill_initializing"], kwargs["uptime_lag_s"], kwargs["workers_max"]) == (False, 60.0, 1)
    assert kwargs["idle_timeout_s"] == 5 and kwargs["drain_s"] == bench.plan().global_.teardown_drain_s


def test_an_unfinished_teardown_sets_one_teardown_incomplete_marker(tmp_path):
    """Step 10: every DELETE refused (5 attempts): teardown_error deviations, exit 1, one marker
    (a second unfinished call adds none while it is unacknowledged) and a notification."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    bench.pod.faults["delete"] = ["refused"] * 10
    for _ in range(2):
        assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete"]
    assert deviations(bench.events(run_id), "teardown_error")
    assert bench.ledger_run(run_id)["observed_final"] is False and bench.state(run_id).status == "running"


# ---------------------------------------------------------------------------------------------
# `status` [AD43, L1, L8, T4.1]


def test_status_prints_commitments_active_runs_markers_vanished_ids_and_waivers_offline(tmp_path):
    bench = Bench(tmp_path)
    run_id, _endpoint_id, deleted = finished_run(bench)
    vanished = crashed_run(bench, listed=False)
    assert bench.main("teardown", "--run", vanished) == driver.EXIT_FAILED
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    bench.pod.faults["billing"] = ["foreign"]
    assert bench.main("bills", "--run", run_id, "--waive", "--reason", "placeholder") == driver.EXIT_FAILED
    bench.out.truncate(0)
    bench.out.seek(0)
    keys_before = len(bench.key_reads)
    offline = types.SimpleNamespace(isolated=0, no_site=0, ignore_environment=0, safe_path=False)
    assert bench.main("status", flags=offline) == driver.EXIT_OK, bench.err.getvalue()
    text = bench.out.getvalue()
    assert run_id in text and "arm E1" in text and "global: committed" in text and "of cap $30.00" in text
    assert f"active runs: {vanished}" in text
    assert f"unacknowledged markers: M1 (teardown_incomplete, account acct1, run {vanished}" in text
    assert f"vanished ids: run {vanished}: bench-endpoint-9999" in text
    assert f"waivers standing: {run_id}" in text
    ledger, states = bench.ledger(), guards.load_all_states(bench.paths.state)
    committed = ledger.global_committed_usd(bench.clock.time(), driver.deletions_of(states))
    assert f"global: committed ${committed:.4f}" in text
    assert len(bench.key_reads) == keys_before


def test_status_live_lists_bench_endpoints_still_alive(tmp_path):
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_twice"]
    assert bench.run() == driver.EXIT_FAILED  # leaves two endpoints that carry the pending name
    assert bench.main("status", "--live") == driver.EXIT_OK, bench.err.getvalue()
    text = bench.out.getvalue()
    assert text.count("alive:") == 2 and "LEFTOVER: in no state file" in text
    assert "account acct1: 2 protected endpoint(s) visible, 2 leftover(s)" in text


# ---------------------------------------------------------------------------------------------
# `reconcile` and `report` [M6, P1, L4, ST1, AD1, AD2, AD20]


def test_reconcile_with_an_arm_is_a_single_arm_preview_and_scope_all_keeps_confirmatory_runs(tmp_path):
    bench = Bench(tmp_path)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    assert bench.main("reconcile", "--arm", "e1") == driver.EXIT_OK, bench.err.getvalue()
    preview = json.loads((bench.paths.analysis / "reconcile-E1.json").read_text())
    assert preview["scope"] == "arm:E1"
    assert "reconcile scope: arm:E1 (a single-arm preview, not the confirmatory C1" in bench.out.getvalue()
    assert bench.main("reconcile") == driver.EXIT_FAILED  # scope all keeps only E2-E4 runs: none here
    assert "pilot or calibration run(s) (E0, E1) left out" in bench.out.getvalue()
    assert bench.main("report") == driver.EXIT_OK, bench.err.getvalue()  # E1 goes to the Pilot section
    numbers = json.loads((bench.paths.analysis / "numbers.json").read_text())
    assert [run["run_id"] for run in numbers["pilot"]["runs"]] == [bench.run_id()]
    assert bench.main("reconcile", "--arm", " ") == driver.EXIT_REFUSED
    assert "--arm needs an arm id" in bench.err.getvalue()


def test_the_confirmatory_reconcile_passes_arms_ran_deleted_walls_run_meta_and_settled_runs(tmp_path, monkeypatch):
    """[M6, AD20] Scope all over the E2 runs; settled_runs are the ledger's settled bills."""
    bench = confirmatory_bench(tmp_path)
    assert bench.run("E2", token=bench.approve("E2", freeze=freeze_of(bench))) == driver.EXIT_OK, bench.err.getvalue()
    e2 = bench.run_id()
    seen = {}
    real = reconcile.reconcile

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(reconcile, "reconcile", spy)
    assert bench.main("reconcile") == driver.EXIT_OK, bench.err.getvalue()
    (deleted,) = only(bench.events(e2), "endpoint_deleted")
    assert seen["scope"] == "all" and seen["arms_ran"] == ["E2"]
    assert seen["deleted_walls"] == {deleted["endpoint_id"]: deleted["deleted_wall"]}
    assert seen["settled_runs"] == sorted(bench.seeds)  # the settled E0 and E1 seeds; E2 has no bill yet
    assert seen["run_meta"] == {e2: {"arm": "E2", "model": "schnell", "start_wall": bench.events(e2)[0]["t_wall"]}}
    assert json.loads((bench.paths.analysis / "reconcile.json").read_text())["scope"] == "all"


def test_report_passes_plan_pairs_and_the_code_with_the_deviations_hash(tmp_path, monkeypatch):
    """[M6, H3, AD1] plan_pairs without E0's, and code_now with DEVIATIONS.md's SHA-256."""
    from s2zbench import analysis

    bench = Bench(tmp_path)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    (bench.root / "DEVIATIONS.md").write_text("# Deviations\n\nplaceholder entry\n")
    seen = {}
    real = analysis.summarize

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "summarize", spy)
    assert bench.main("report") == driver.EXIT_OK, bench.err.getvalue()
    assert seen["plan_pairs"] == [("E1", "schnell")]
    fingerprint = gates.code_fingerprint(bench.root)
    assert seen["code_now"] == {"sha256": fingerprint.sha256, "files": fingerprint.files,
                                "deviations_sha256": hashlib.sha256(b"# Deviations\n\nplaceholder entry\n").hexdigest()}
    assert seen["first_e0_confirmatory_sha256"] is None


def test_reconcile_and_report_read_a_public_export(tmp_path, monkeypatch):
    """[P1, AD2, AD20] A folder with a s2zb.public.v3 manifest: runs come from runs/, settled_runs
    and the first E0 hash from the manifest, and real runs outside the real data folder pass."""
    from s2zbench import analysis

    bench = confirmatory_bench(tmp_path)
    assert bench.run("E2", token=bench.approve("E2", freeze=freeze_of(bench))) == driver.EXIT_OK, bench.err.getvalue()
    e2 = bench.run_id()
    export = tmp_path / "export"
    (export / "runs" / e2).mkdir(parents=True)
    (export / "runs" / e2 / "events.jsonl").write_text(bench.paths.events(e2).read_text())
    (export / "manifest.json").write_text(json.dumps({"schema": "s2zb.public.v3", "settled_runs": [e2],
                                                      "first_e0_protocol_confirmatory_sha256": "5" * 64}))
    seen = {}
    real_reconcile, real_summarize = reconcile.reconcile, analysis.summarize
    monkeypatch.setattr(reconcile, "reconcile", lambda *a, **k: seen.setdefault("reconcile", k) and real_reconcile(*a, **k))
    monkeypatch.setattr(analysis, "summarize", lambda *a, **k: seen.setdefault("summarize", (a, k)) and real_summarize(*a, **k))
    assert bench.main("--data-dir", str(export), "report") == driver.EXIT_OK, bench.err.getvalue()
    assert seen["reconcile"]["settled_runs"] == [e2]
    args, kwargs = seen["summarize"]
    assert [Path(p).name for p in args[0]] == [e2] and kwargs["first_e0_confirmatory_sha256"] == "5" * 64
    assert (export / "analysis" / "numbers.json").is_file()


def test_reconcile_and_report_refuse_a_simulated_run_in_the_real_data_folder(tmp_path):
    """[L4] simulate flags: a simulated run inside the real data folder refuses both (exit 2)."""
    bench = Bench(tmp_path)
    run_id = "e2-schnell-20251201T000000Z"
    driver.EventLog(bench.paths.events(run_id), run_id, bench.clock).emit("run_start", arm="E2", model="schnell",
                                                                          simulate=True)
    for argv in (("reconcile",), ("report",), ("report", "--calibration")):
        assert bench.main(*argv) == driver.EXIT_REFUSED, argv
        assert "a simulated run lies inside the real data folder" in bench.err.getvalue()


def test_report_calibration_summarises_e0_and_says_when_there_is_nothing(tmp_path):
    """[ST1, ST2] report --calibration writes calibration.json from the E0 and E1 runs; without one
    it exits 1. E0 alone is nothing for numbers.json."""
    bench = Bench(tmp_path, seed_e0=False)
    assert bench.main("report", "--calibration") == driver.EXIT_FAILED
    assert "nothing to report" in bench.out.getvalue()
    assert bench.run("E0") == driver.EXIT_OK, bench.err.getvalue()
    assert bench.main("report", "--calibration") == driver.EXIT_OK, bench.err.getvalue()
    summary = json.loads((bench.paths.analysis / "calibration.json").read_text())
    assert summary["e0_runs"] == 1 and "# Calibration summary" in bench.out.getvalue()
    assert bench.main("report") == driver.EXIT_FAILED  # E0 never enters numbers.json
    assert "report --calibration" in bench.out.getvalue()


# ---------------------------------------------------------------------------------------------
# `simulate` [AD56], `init-private`


def test_there_is_no_driver_export_command(tmp_path):
    """[AD103] The public export is `python -m s2zbench.sanitize export`; the driver has no such
    command, so `export` is a usage error (exit 2) that touches nothing."""
    assert "export" not in driver.COMMANDS
    bench = Bench(tmp_path)
    assert bench.main("export") == driver.EXIT_REFUSED
    assert bench.key_reads == [] and bench.pod.calls == []


def test_init_private_writes_mode_600_and_never_overwrites(tmp_path):
    bench = Bench(tmp_path)
    target = bench.root / "private" / "fresh.toml"
    assert bench.main("--private", str(target), "init-private") == driver.EXIT_OK
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    text = target.read_text()
    assert "SALT-VALUE-FROM-init-private" not in text and "salt-" in text
    salt = re.search(r'value = "([0-9a-f]{64})"', text).group(1)
    assert salt not in bench.out.getvalue()
    assert bench.main("--private", str(target), "init-private") == driver.EXIT_REFUSED
    assert target.read_text() == text


@pytest.mark.parametrize("inside", ["data", "data/sim", "used"])
def test_simulate_refuses_the_real_data_folder_and_a_folder_that_is_not_empty(tmp_path, inside):
    bench = Bench(tmp_path)
    folder = tmp_path / "used" if inside == "used" else bench.root / inside
    if inside == "used":
        folder.mkdir()
        (folder / "old.txt").write_text("an earlier simulation\n")
    code = bench.main("--data-dir", str(folder), "simulate", "--arm", "E1")
    assert code == driver.EXIT_REFUSED
    assert ("real data folder" if inside != "used" else "is not empty") in bench.err.getvalue()
    assert bench.key_reads == [] and bench.pod.calls == []


def install_fake_runpod(monkeypatch, cls) -> None:
    module = types.ModuleType("tests.fake_runpod")
    module.FakeRunPod = cls
    monkeypatch.setitem(sys.modules, "tests.fake_runpod", module)


class BilledPod(MiniPod):
    """A MiniPod for `simulate`: it takes the fake's constructor and bills each job its execution
    time plus a second at the A40 rate, in its hour bucket."""

    made: list = []

    def __init__(self, clock, *, private, plan, scenario=None, seed=0):
        super().__init__(clock)
        self.made.append((scenario, seed))

    def _billing(self, query):
        eid = query.get("serverlessId")
        hours: dict[float, float] = {}
        for job in self.jobs.values():
            if job["eid"] == eid and self._phase(job) == "COMPLETED":
                start = math.floor(job["submit"] / 3600.0) * 3600.0
                hours[start] = hours.get(start, 0.0) + (job["script"].run_s + 1.0) * A40_RATE
        records = [self._record({"startTime": iso(start), "endTime": iso(start + 3600.0), "serverlessId": eid,
                                 "totalAmount": amount, "gpuAmount": amount}) for start, amount in sorted(hours.items())]
        return reply(200, billing_body(records, query))


def simulate_cmd(bench: Bench, sim: Path, *argv: str) -> int:
    return bench.main("--data-dir", str(sim), "--private", str(bench.paths.private), "--plan", str(bench.paths.plan),
                      "simulate", *argv, transport_factory=None, keychain_runner=None)


def test_simulate_runs_each_listed_arm_reads_each_bill_and_reports(tmp_path, monkeypatch):
    """[AD56] `simulate --arm E0,E1`: one fake for the call; each run approved in this process
    (commit "simulate"), run with the skippable gates named in run_start, torn down again by
    `teardown --run`, its bill read at d + 2 h (so the next run's preview gate is open), every bill
    read again at +24 h (settled), and one report over the folder. No key, no real data."""
    bench = Bench(tmp_path)
    BilledPod.made = []
    install_fake_runpod(monkeypatch, BilledPod)
    sim = tmp_path / "sim"
    code = simulate_cmd(bench, sim, "--arm", "E0,E1", "--scenario", "default", "--seed", "7")
    assert code == driver.EXIT_OK, bench.err.getvalue() + bench.out.getvalue()
    assert BilledPod.made == [("default", 7)]
    states = guards.load_all_states(sim / "state")
    assert [s.arm for s in sorted(states, key=lambda s: s.created[0]["created_wall"])] == ["E0", "E1"]
    ledger = guards.Ledger.load(sim / "state" / "ledger.json")
    last_end = max(e["t_wall"] for state in states for e in read_jsonl(sim / "raw" / state.run_id / "events.jsonl")
                   if e["type"] == "run_end")
    for state in states:
        assert state.status == "completed" and state.alive_ids() == []
        events = list(read_jsonl(sim / "raw" / state.run_id / "events.jsonl"))
        start = events[0]
        assert start["simulate"] is True and start["commit"] == config.SIMULATE_COMMIT
        assert start["gates_skipped"] == sorted(driver.SKIPPABLE_GATES)
        assert only(events, "recovery_start")  # teardown --run ran against the simulator
        walls = sorted(json.loads(p.read_text())["read_wall"] for p in (sim / "bills" / "acct1").glob(f"{state.run_id}--*"))
        deleted = state.last_deletion_wall()
        margin = driver.SIMULATE_READ_MARGIN_S  # [AD104]
        assert len(walls) == 2 and walls[0] >= deleted + constants.BILL_SETTLE_S + margin
        assert walls[1] >= max(deleted, last_end) + constants.BILL_SETTLED_S + margin  # +24 h after the last run ended
        assert ledger.get_run(state.run_id)["bill"]["settled"] is True
    assert ledger.markers == [] and (sim / "analysis" / "numbers.json").is_file()
    assert {p.stem for p in (bench.root / "data" / "state" / "runs").glob("*.json")} == set(bench.seeds)
    assert bench.key_reads == [] and not (bench.root / "private" / "snapshots").exists()
    assert (sim / "private" / "snapshots").is_dir()


class SteppedBackPod(BilledPod):
    """A BilledPod whose wall clock steps back 10 s right after the call's first long jump, which is
    simulate's advance to the first run's 2 h bill read (the integrator's clock_step_back case)."""

    def __init__(self, clock, *, private, plan, scenario=None, seed=0):
        super().__init__(clock, private=private, plan=plan, scenario=scenario, seed=seed)
        self.last_seen, self.stepped = clock.time(), False
        clock.on_advance(self._step_back_after_the_first_long_jump)

    def _step_back_after_the_first_long_jump(self, t):
        jump, self.last_seen = t - self.last_seen, t
        if not self.stepped and jump > 3600.0:
            self.stepped = True
            self.clock.step_wall(-10.0)
            self.last_seen = self.clock.time()


def test_simulate_reads_bills_after_a_margin_so_a_backward_wall_step_keeps_the_gate_open(tmp_path, monkeypatch):
    """[AD104] simulate reads each run's bill at d + BILL_SETTLE_S + SIMULATE_READ_MARGIN_S (60 s):
    a 10 s backward wall step during E0's read still leaves the read at least 2 h after the
    deletion, so the preview gate opens and E1 runs. Without the margin the same step makes the
    read look early, and E1 is refused."""
    assert driver.SIMULATE_READ_MARGIN_S == 60.0
    bench = Bench(tmp_path)
    install_fake_runpod(monkeypatch, SteppedBackPod)
    sim = tmp_path / "sim"
    assert simulate_cmd(bench, sim, "--arm", "E0,E1") == driver.EXIT_OK, bench.err.getvalue() + bench.out.getvalue()
    states = {s.arm: s for s in guards.load_all_states(sim / "state")}
    assert set(states) == {"E0", "E1"}
    e0 = states["E0"]
    first = min(json.loads(p.read_text())["read_wall"] for p in (sim / "bills" / "acct1").glob(f"{e0.run_id}--*"))
    assert e0.last_deletion_wall() + constants.BILL_SETTLE_S <= first < e0.last_deletion_wall() + constants.BILL_SETTLE_S + 60.0
    monkeypatch.setattr(driver, "SIMULATE_READ_MARGIN_S", 0.0)
    bench.out.truncate(0)
    bench.out.seek(0)
    assert simulate_cmd(bench, tmp_path / "sim-no-margin", "--arm", "E0,E1") == driver.EXIT_FAILED
    out = bench.out.getvalue()
    assert "E1 schnell: not run (refused)" in out and "the preview gate is shut" in out


def test_simulate_refuses_later_runs_while_an_earlier_read_does_not_count(tmp_path, monkeypatch):
    """[AD54, AD56] The MiniPod never bills: E1's read at d + 2 h is empty although its jobs
    completed, so it does not count, the preview gate stays shut and E0 is refused (recorded, not
    retried); the +24 h read sets bill_below_floor; the call exits 1."""
    bench = Bench(tmp_path)

    class Unbilled(MiniPod):
        def __init__(self, clock, *, private, plan, scenario=None, seed=0):
            super().__init__(clock)

    install_fake_runpod(monkeypatch, Unbilled)
    sim = tmp_path / "sim"
    assert simulate_cmd(bench, sim, "--arm", "E1,E0") == driver.EXIT_FAILED
    out = bench.out.getvalue()
    assert "E0 schnell: not run (refused)" in out and "the preview gate is shut" in out
    states = guards.load_all_states(sim / "state")
    assert [s.arm for s in states] == ["E1"]
    assert [m["reason"] for m in guards.Ledger.load(sim / "state" / "ledger.json").markers] == ["bill_below_floor"]


def test_simulate_says_a_failed_bills_call_and_still_reports(tmp_path, monkeypatch):
    """[AD56] A bills call that fails (here the +24 h call's endpoint list is throttled, with a
    Retry-After longer than one call may sleep) is said on stderr and leaves the run unsettled;
    the call carries on to the report and exits 1, as the owner's own `bills` would fail and be
    run again later."""
    bench = Bench(tmp_path)

    class ThrottledLater(BilledPod):
        def __init__(self, clock, *, private, plan, scenario=None, seed=0):
            super().__init__(clock, private=private, plan=plan, scenario=scenario, seed=seed)
            self.billed_once = False
            self.hooks.append(self._throttle_after_the_first_bill)

        def _billing(self, query):
            self.billed_once = True
            return super()._billing(query)

        @staticmethod
        def _throttle_after_the_first_bill(pod, method, path):
            if pod.billed_once and method == "GET" and path == "/v2/serverless":
                return problem(429, "Too Many Requests", "slow down", {"Retry-After": "600"})
            return None

    install_fake_runpod(monkeypatch, ThrottledLater)
    sim = tmp_path / "sim"
    assert simulate_cmd(bench, sim, "--arm", "E1") == driver.EXIT_FAILED
    err, out = bench.err.getvalue(), bench.out.getvalue()
    assert re.search(r"bills at \+24 h for e1-schnell-\S+: the call failed: Throttled", err), err
    assert "bills at +2 h for e1-schnell-" in out and "recorded" in out
    (state,) = guards.load_all_states(sim / "state")
    assert state.status == "completed" and state.alive_ids() == []
    bill = guards.Ledger.load(sim / "state" / "ledger.json").get_run(state.run_id)["bill"]
    assert bill is not None and bill["settled"] is False  # only the +2 h read was recorded
    assert (sim / "analysis" / "numbers.json").is_file() and f"simulation data: {sim}" in out


@pytest.mark.parametrize("argv, message", [
    (("--arm", "E9"), "unknown arm"), (("--arm", "E1,E1"), "--arm repeats E1"), (("--arm", "E1,"), "empty arm id"),
    (("--arm", "E0", "--model", "qwen"), "does not run model 'qwen'")])
def test_simulate_refuses_an_unknown_or_repeated_arm_and_a_model_outside_an_arm(tmp_path, argv, message):
    bench = Bench(tmp_path)
    assert simulate_cmd(bench, tmp_path / "sim", *argv) == driver.EXIT_REFUSED
    assert message in bench.err.getvalue()
    assert not (tmp_path / "sim" / "raw").exists()


def verdict_double(**fields):
    """A stand-in for reconcile.C1Verdict carrying every field the console summary reads."""
    values = dict(passes=True, evaluable=True, not_evaluable_reason=None, judged_endpoints=0, by_arm={},
                  in_sample_endpoints=(), endpoints_evaluated=0, runs_evaluated=0, cross_fitted=False, folds=(),
                  folds_with_fallback=0, crash_groups=0, crash_sessions=0, crash_billed_usd=0.0, unpriced_groups=0,
                  unpriced_sessions=0, unpriced_billed_usd=0.0)
    values.update(fields)
    return types.SimpleNamespace(**values)


def test_the_reconcile_summary_names_scope_evaluability_judged_endpoints_and_exclusions():
    reason = "each of E2, E3, E4 present needs at least 2 judged endpoints: E3 has 1"
    cross_fitted = verdict_double(
        passes=None, evaluable=False, not_evaluable_reason=reason, judged_endpoints=3,
        by_arm={"E3": {"judged": 1, "in_sample": 1}, "E2": {"judged": 2, "in_sample": 0}},
        in_sample_endpoints=("bench-endpoint-0004",), endpoints_evaluated=4, runs_evaluated=1, cross_fitted=True,
        folds=(object(),) * 4, folds_with_fallback=1, crash_groups=2, crash_sessions=3, crash_billed_usd=0.5,
        unpriced_groups=1, unpriced_sessions=1, unpriced_billed_usd=0.25)
    plain = verdict_double(judged_endpoints=4, by_arm={"E2": {"judged": 2}, "E3": {"judged": 2}}, endpoints_evaluated=4)
    report = types.SimpleNamespace(scope="all", c1={"b": cross_fitted, "a": plain, "c": None},
                                   notes=["placeholder note"])
    lines: list[str] = []
    driver._say_reconcile(report, lines.append)
    assert lines == [
        "reconcile scope: all (every run in the data directory: the confirmatory C1, PROTOCOL 7)",
        "C1 (a): passes=True, evaluable, judged endpoints 4 (E2: 2, E3: 2), in-sample endpoints 0 (reported, not "
        "judged), endpoints evaluated 4, runs evaluated 0 (descriptive), left out: 0 crash-restart group(s) "
        "(0 session(s), $0.0000 billed), 0 unpriced group(s) (0 session(s), $0.0000 billed)",
        f"C1 (b): passes=None, not evaluable ({reason}), judged endpoints 3 (E2: 2, E3: 1), in-sample endpoints 1 "
        "(reported, not judged), endpoints evaluated 4, runs evaluated 1 (descriptive), cross-fitted over 4 fold(s), "
        "1 with a pooled fallback, left out: 2 crash-restart group(s) (3 session(s), $0.5000 billed), "
        "1 unpriced group(s) (1 session(s), $0.2500 billed)",
        "C1 (c): not evaluable",
        "note: placeholder note",
    ]
    lines.clear()
    driver._say_reconcile(types.SimpleNamespace(scope="arm:E3", c1={}, notes=[]), lines.append)
    assert lines == ["reconcile scope: arm:E3 (a single-arm preview, not the confirmatory C1; `report` reconciles "
                     "every run in the data directory)"]


# ---------------------------------------------------------------------------------------------
# More of the run's edges


def test_submit_intent_is_the_one_event_appended_with_full_fsync(tmp_path, monkeypatch):
    """[S6, C1x] Crash recovery must know a job may be running: submit_intent is durable."""
    bench = Bench(tmp_path)
    durable: list[tuple[str, bool]] = []
    original = driver.JsonlLog.append

    def spy(self, record, **kwargs):
        durable.append((record.get("type"), kwargs.get("durable", False)))
        return original(self, record, **kwargs)

    monkeypatch.setattr(driver.JsonlLog, "append", spy)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    flagged = {kind for kind, flag in durable if flag}
    assert flagged == {"submit_intent"}


def test_a_clock_offset_wholly_outside_the_limit_at_run_end_is_a_deviation(tmp_path):
    """[A4] Preflight passed with RunPod's clock in step; by run end it is 10 s ahead."""
    bench = Bench(tmp_path)

    def drift(pod, method, path):
        if method == "POST" and path == "/v2/serverless":
            pod.date_offset_s = 10.0
        return None

    bench.pod.hooks.append(drift)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    low, high = events[-1]["clock_offset_s"]
    assert low > constants.CLOCK_OFFSET_LIMIT_S and events[0]["clock_offset_s"][1] <= 1.0
    assert len(deviations(events, "clock_offset")) == 1


def test_an_unexpected_error_in_the_run_still_tears_down_and_ends_in_error(tmp_path, monkeypatch):
    bench = Bench(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("placeholder defect")

    monkeypatch.setattr(driver.costmodel, "exposure_usd", broken)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "error" and "RuntimeError: placeholder defect" in stop["detail"]
    assert only(events, "teardown")[0]["deleted"] is True
    assert events[-1]["status"] == "error" and bench.ledger_run()["status"] == "error"


def test_a_guard_refusal_in_teardown_leaves_the_endpoint_for_the_owner(tmp_path):
    """[T1] The live name no longer matches the state file: the PATCH is refused by verify_live,
    teardown_refused is logged, nothing is changed and the run ends in error."""
    bench = Bench(tmp_path)

    def renamed_after_the_jobs(pod, method, path):
        if len(pod.jobs) == 2 and all(pod._phase(job) == "COMPLETED" for job in pod.jobs.values()):
            for endpoint in pod.endpoints.values():
                if endpoint["id"].startswith("bench-endpoint-"):
                    endpoint["name"] = "placeholder-renamed"
        return None

    bench.pod.hooks.append(renamed_after_the_jobs)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (refused,) = deviations(events, "teardown_refused")
    assert "patch refused by a guard (NotAllowed)" in refused["detail"]
    assert bench.pod.requests("PATCH") == [] and bench.pod.requests("DELETE") == []
    assert steps_of(only(events, "teardown")[0]) == [("get", 200, True), ("patch", None, False)]
    assert events[-1]["status"] == "error" and bench.state().alive_ids() != []


def test_execute_run_takes_the_simulations_key_transport_clock_and_skipped_gates(tmp_path):
    """The interface `simulate` uses: a dummy key, the fake transport and clock, skipped gates
    (run_start.gates_skipped), the commit "simulate", and snapshots under Paths.private_dir."""
    bench = Bench(tmp_path, seed_e0=False)
    skip = frozenset({"arm_gate", "provenance"})
    sim_private = tmp_path / "sim-private"
    paths = dataclasses.replace(bench.paths, private_dir=sim_private)
    plan, private = bench.plan(), bench.private()
    arm = plan.arms["E1"]
    run_payload = payload.build_payload(paths.handler)
    doc = config.approval_document(plan, arm, "schnell", private, protocol_sha256=driver.file_sha256(paths.protocol),
                                   handler_sha256=run_payload.sha256, attempt=1,
                                   code_sha256=gates.code_fingerprint(bench.root).sha256,
                                   commit=config.SIMULATE_COMMIT, freeze=None)
    config.save_approval(paths.state, doc)
    token = config.approval_token_of(doc)
    rt = bench.runtime(keychain_runner=None, transport_factory=None)
    approval = driver.offline_gates(paths, plan, private, arm, "schnell", "acct1", run_payload=run_payload, token=token,
                                    clock=bench.clock, notify=rt.notify, skip=skip)
    assert approval.commit == config.SIMULATE_COMMIT and approval.token == token
    loop = driver.execute_run(rt, paths, plan, private, arm, "schnell", "acct1", approval, run_payload=run_payload,
                              say=lambda text: None, key=driver.DUMMY_KEY, transport=bench.pod, clock=bench.clock,
                              simulate=True, skip=skip)
    assert loop.status == "completed" and loop.teardown_ok is True
    start = list(read_jsonl(paths.events(loop.spec.run_id)))[0]
    assert start["simulate"] is True and start["gates_skipped"] == ["arm_gate", "provenance"]
    assert start["commit"] == config.SIMULATE_COMMIT
    assert gates.load_snapshot(sim_private, loop.spec.run_id) is not None
    assert not (bench.root / "private" / "snapshots").exists()
    assert bench.key_reads == [] and bench.transports_built == 0


# ---------------------------------------------------------------------------------------------
# Fix round W7, batch A [AD111-AD130]


class _Killed(BaseException):
    """A hard kill (SIGKILL, power loss) in a test: nothing in the driver catches it, so the run's
    files stay exactly as the dead process left them."""


def committed_at(bench: Bench, run_id: str, at: float) -> float:
    states = guards.load_all_states(bench.paths.state)
    return bench.ledger().committed_usd(run_id, at, last_deletion_wall=driver.deletions_of(states).get(run_id))


def test_a_run_killed_before_its_create_post_is_closed_by_teardown_and_its_commitment_stops(tmp_path, monkeypatch):
    """[AD111] Killed after Ledger.add_run and before the POST: teardown --run finds nothing to tear
    down and closes the record as error with observed_final true; its commitment stops growing, and
    a later plan of the arm is not refused."""
    bench = Bench(tmp_path)

    def killed(self, signals=None):
        raise _Killed()

    monkeypatch.setattr(driver.RunLoop, "run", killed)
    before = bench._run_ids_on_disk()
    with pytest.raises(_Killed):
        bench.run()
    monkeypatch.undo()
    (run_id,) = sorted(bench._run_ids_on_disk() - before)
    state = bench.state(run_id)
    assert (state.status, state.created, state.pending_create) == ("running", [], None)
    assert bench.ledger_run(run_id)["status"] == "running" and bench.pod.requests("POST", "/v2/serverless") == []
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    run = bench.ledger_run(run_id)
    assert (run["status"], run["observed_final"]) == ("error", True)
    now = bench.clock.time()
    assert committed_at(bench, run_id, now) == committed_at(bench, run_id, now + 72 * 3600.0) == run["observed_worst_usd"]
    advance_to(bench, now + 3 * 3600.0)
    assert plan_cmd(bench) == driver.EXIT_OK, bench.err.getvalue()


def test_a_pending_create_proven_absent_by_teardown_finalises_the_run(tmp_path):
    """[AD111] A run that died with a create pending and nothing listed under its name: teardown --run
    proves the create absent by two empty re-lists, then finalises the record (observed_final true),
    so its commitment no longer grows."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, pending=True, listed=False)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert [u["resolution"] for u in only(bench.events(run_id), "create_unknown")] == ["absent"]
    run = bench.ledger_run(run_id)
    assert (run["status"], run["observed_final"]) == ("error", True)
    assert committed_at(bench, run_id, bench.clock.time() + 24 * 3600.0) == pytest.approx(0.01)


def test_a_signal_inside_run_step_11_closes_the_record_with_nothing_more_committed(tmp_path, monkeypatch):
    """[AD111] Nothing is sent before RunLoop.run: a signal after add_run in step 11 closes the record
    as error with observed_final true."""
    bench = Bench(tmp_path)

    def interrupted(self):
        raise driver.SignalReceived(signal.SIGINT)

    monkeypatch.setattr(driver.RunLoop, "_log_unpriced_types", interrupted)
    assert bench.run() == driver.EXIT_FAILED
    run = bench.ledger_run()
    assert (run["status"], run["observed_final"]) == ("error", True)
    assert bench.pod.requests("POST", "/v2/serverless") == []
    assert committed_at(bench, bench.run_id(), bench.clock.time() + 24 * 3600.0) == run["observed_worst_usd"]


def test_a_failed_final_ledger_write_is_recorded_by_teardown_and_frees_the_account(tmp_path, monkeypatch):
    """[AD151] The run saves its state before its ledger record, and each survives the other
    failing. When the final ledger write fails (ENOSPC), the state ends completed while the ledger
    still says running, which refuses every later preflight. The console names the way out, and
    teardown --run writes the state's terminal status to the ledger. observed_final stays false,
    so the commitment waits for a settled bill as usual, and the next preflight is not refused."""
    bench = Bench(tmp_path)
    real = driver.RunLoop._ledger

    def failing(self, **kw):
        if kw.get("status") == "completed":
            raise OSError(28, "No space left on device")
        return real(self, **kw)

    monkeypatch.setattr(driver.RunLoop, "_ledger", failing)
    bench.run()
    monkeypatch.undo()
    run_id = bench.run_id()
    assert (bench.state(run_id).status, bench.ledger_run(run_id)["status"]) == ("completed", "running")
    assert f"teardown --run {run_id}" in bench.out.getvalue() + bench.err.getvalue()
    assert guards.active_runs(bench.ledger(), guards.load_all_states(bench.paths.state)) == [run_id]
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    run = bench.ledger_run(run_id)
    assert (run["status"], run["observed_final"]) == ("completed", False)
    assert guards.active_runs(bench.ledger(), guards.load_all_states(bench.paths.state)) == []
    state = bench.state(run_id)
    (endpoint_id,) = state.created_ids()
    bench.pod.bills = [bill(endpoint_id, 0.01)]
    advance_to(bench, state.last_deletion_wall() + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    bench.err.seek(0)
    bench.err.truncate(0)
    assert bench.main("preflight", "--arm", "E1", "--model", "schnell") == driver.EXIT_OK, bench.err.getvalue()


def prestaging_rows_and_a_slow_relist():
    """A MiniPod hook: from the create POST on, every bench endpoint lists one INITIALIZING row whose
    container clock is up (pre-staging that may bill), and the first endpoint list after the POST
    is answered 429 with Retry-After 200, so the adoption comes about 200 s after the creation."""
    made: dict[str, float] = {}

    def hook(pod, method, path):
        if method == "POST" and path == "/v2/serverless":
            made.setdefault("t", float(math.floor(pod.clock.time())))
        elif method == "GET" and path == "/v2/serverless" and "t" in made and "throttled" not in made:
            made["throttled"] = pod.clock.time()
            return problem(429, "Too Many Requests", "slow down", {"Retry-After": "200"})
        elif method == "GET" and path.endswith("/workers") and "t" in made:
            if path.split("/")[3] not in pod.endpoints:
                return None
            started = made["t"]
            return workers_reply({"status": "INITIALIZING", "startedAt": iso(started),
                                  "uptimeSeconds": int(pod.clock.time() - started)})
        return None

    return hook


def final_spend(events) -> dict:
    return [s for s in only(events, "spend") if s["final"]][-1]


def test_w_counts_from_the_pending_create_for_a_refused_create_that_made_an_endpoint(tmp_path):
    """[AD112] A 409 although the endpoint exists, adopted about 200 s later: W's first interval runs
    from the pending create's t_wall, so the final bound covers the pre-staging row from creation."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["refused_applied"]
    bench.pod.hooks.append(prestaging_rows_and_a_slow_relist())
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "stop")[0]["reason"] == "create_unknown"
    pending = only(events, "create_pending")[0]["t_wall"]
    polls = drain_polls(events)
    assert polls and polls[0]["t_recv"] - pending >= 200.0
    assert final_spend(events)["worker_usd"] >= A40_RATE * (polls[-1]["t_recv"] - pending) - 1e-9


def test_w_counts_an_unobserved_start_at_workers_max_when_the_teardown_polls_first_ad154(tmp_path):
    """[AD154] As above, but the teardown's PATCH to max 0 removes the pre-staging row before the
    first drain poll: no poll lists a worker, yet the first one cannot speak for the time before
    the PATCH, so the stretch from the pending create counts at workers_max."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["refused_applied"]
    bench.pod.hooks.append(prestaging_rows_and_a_slow_relist())
    patched: list[float] = []

    def rows_gone_after_the_patch(pod, method, path):
        if method == "PATCH":
            patched.append(pod.clock.time())
        elif method == "GET" and path.endswith("/workers") and patched:
            return workers_reply()
        return None

    bench.pod.hooks.insert(0, rows_gone_after_the_patch)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    assert only(events, "stop")[0]["reason"] == "create_unknown"
    pending = only(events, "create_pending")[0]["t_wall"]
    polls = drain_polls(events)
    assert patched and polls and polls[0]["t_recv"] - pending >= 200.0
    assert not [e for e in only(events, "workers") if e["phase"] != constants.POLL_PHASE_DRAIN]
    assert final_spend(events)["worker_usd"] >= A40_RATE * (polls[0]["t_recv"] - pending) - 1e-9


def test_w_counts_from_the_pending_create_for_a_lost_create_adopted_late(tmp_path):
    """[AD112] A lost create answer adopted after a throttled re-list: the run goes on, and W's first
    interval runs from the pending create's t_wall, not from the adoption."""
    bench = Bench(tmp_path)
    bench.pod.faults["create"] = ["lost_applied"]
    bench.pod.hooks.append(prestaging_rows_and_a_slow_relist())
    bench.run("E0")
    events = bench.events()
    assert [u["resolution"] for u in only(events, "create_unknown")] == ["adopted"]
    pending = only(events, "create_pending")[0]["t_wall"]
    polls = [e for e in events if e["type"] == "workers"]
    assert polls[0]["t_recv"] - pending >= 200.0
    assert final_spend(events)["worker_usd"] >= A40_RATE * (polls[-1]["t_recv"] - pending) - 1e-9


def renamed_on_create(suffix: str = "-fb"):
    """A MiniPod hook: the create is answered 201, but RunPod stores (and returns) the name with a
    suffix that the live-name rule refuses (no space before -fb)."""

    def hook(pod, method, path):
        if method == "POST" and path == "/v2/serverless":
            obj = pod._new_endpoint(pod.calls[-1][3])
            obj["name"] = obj["name"] + suffix
            pod.endpoints[obj["id"]]["name"] = obj["name"]
            return reply(201, obj)
        return None

    return hook


def test_a_201_whose_object_the_guard_refuses_is_kept_as_an_unresolved_create_and_never_deleted(tmp_path):
    """[AD113] The 201's id is proof of creation: it is kept in the state's unresolved_create, the stop
    is create_unknown (unresolved), the teardown_incomplete marker names it, no re-list clears it,
    nothing deletes it, and teardown --run reports it until the marker is acknowledged."""
    bench = Bench(tmp_path)
    bench.pod.hooks.append(renamed_on_create())
    assert bench.run() == driver.EXIT_FAILED
    run_id = bench.run_id()
    events = bench.events()
    (eid,) = [e for e in bench.pod.endpoints if e not in PROD_IDS]
    state = bench.state()
    assert state.unresolved_create["endpoint_id"] == eid
    assert state.pending_create is None and state.created == []
    (unknown,) = only(events, "create_unknown")
    assert unknown["resolution"] == "unresolved" and driver.NOTHING_CREATED not in unknown["detail"]
    (stop,) = only(events, "stop")
    assert stop["reason"] == "create_unknown" and driver.NOTHING_CREATED not in stop["detail"]
    (marker,) = bench.ledger().markers
    assert marker["reason"] == "teardown_incomplete" and "unresolved create" in marker["detail"]
    assert eid in marker["detail"] and "console" in marker["detail"]
    assert (bench.ledger_run()["status"], bench.ledger_run()["observed_final"]) == ("error", False)
    for _ in range(2):
        bench.err.truncate(0)
        bench.err.seek(0)
        assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
        assert "unresolved create" in bench.err.getvalue() + bench.out.getvalue()
    assert eid in bench.pod.endpoints and bench.pod.requests("DELETE") == [] and bench.pod.requests("PATCH") == []
    assert len(bench.ledger().markers) == 1
    del bench.pod.endpoints[eid]  # the owner deletes it in the console, then acknowledges the marker
    assert bench.main("ack", "--marker", marker["id"], "--reason", "placeholder: deleted in the console") == 0
    bench.out.truncate(0)
    bench.out.seek(0)
    bench.err.truncate(0)
    bench.err.seek(0)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    assert "unresolved create" not in bench.out.getvalue() + bench.err.getvalue()
    assert bench.state(run_id).unresolved_create["endpoint_id"] == eid  # kept for the record
    assert bench.ledger_run(run_id)["observed_final"] is True


def final_list_fails_after_the_proof():
    """A MiniPod hook: after the DELETE, the deletion proof's list is answered, and every later
    endpoint list is answered 503."""
    seen = {"deleted": False, "lists": 0}

    def hook(pod, method, path):
        if method == "DELETE":
            seen["deleted"] = True
        elif method == "GET" and path == "/v2/serverless" and seen["deleted"]:
            seen["lists"] += 1
            if seen["lists"] > 1:
                return problem(503, "Service Unavailable", "placeholder outage")
        return None

    return hook


def test_a_failed_final_list_is_retried_spaced_and_leaves_the_comparison_owed_to_teardown(tmp_path):
    """[AD114] The final list keeps failing: it is retried with teardown's spaced waits, the state
    records that the production-snapshot comparison is owed, and the run does not read as clean
    (teardown_incomplete). teardown --run then compares, whatever was_active says."""
    bench = Bench(tmp_path)
    bench.pod.hooks.append(final_list_fails_after_the_proof())
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    state = bench.state()
    assert state.snapshot_owed is True and state.deleted_ids() == state.created_ids()
    assert events[-1]["type"] == "run_end" and events[-1]["teardown_ok"] is False
    assert bench.ledger_run()["status"] == "error"
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete"]
    final_lists = [c for c in bench.pod.calls if c[0] == "GET" and c[2] == "/v2/serverless"]
    assert len(final_lists) >= driver.TEARDOWN_ATTEMPTS + 2
    bench.pod.hooks.clear()
    bench.pod.endpoints[PROD_IDS[0]]["workers"] = {"min": 0, "max": 3}
    assert bench.main("teardown", "--run", bench.run_id()) == driver.EXIT_OK, bench.err.getvalue()
    assert bench.state().snapshot_owed is False
    assert [m["reason"] for m in bench.ledger().markers] == ["teardown_incomplete", "production_changed"]
    assert bench.main("teardown", "--run", bench.run_id()) == driver.EXIT_OK
    assert len(bench.ledger().markers) == 2  # compared once


def test_teardown_writes_a_missing_endpoint_deleted_event_from_the_state(tmp_path):
    """[AD115] The state holds a confirmed deletion whose endpoint_deleted event was lost (a kill
    between the two writes): teardown --run writes it once, from the state's entry."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench, listed=False, deleted=True)
    assert only(bench.events(run_id), "endpoint_deleted") == []
    for _ in range(2):
        assert bench.main("teardown", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    (event,) = only(bench.events(run_id), "endpoint_deleted")
    (entry,) = bench.state(run_id).deleted
    assert (event["endpoint_id"], event["deleted_wall"], event["proof"]) == (
        entry["endpoint_id"], entry["deleted_wall"], entry["proof"])


def test_the_runs_own_teardown_writes_an_endpoint_deleted_event_whose_write_failed(tmp_path, monkeypatch):
    """[AD115] A failed best-effort endpoint_deleted write inside the run's teardown is made good at
    the end of that teardown, from the state's deleted entry."""
    bench = Bench(tmp_path)
    real = driver.EventLog.emit
    failed: list[bool] = []

    def flaky(self, type_, **fields):
        if type_ == "endpoint_deleted" and not failed:
            failed.append(True)
            raise OSError(28, "No space left on device")
        return real(self, type_, **fields)

    monkeypatch.setattr(driver.EventLog, "emit", flaky)
    bench.run()
    (event,) = only(bench.events(), "endpoint_deleted")
    assert failed and event["deleted_wall"] == bench.state().deleted[0]["deleted_wall"]


def test_an_append_that_failed_partway_is_repaired_before_the_next_one(tmp_path, monkeypatch):
    """[AD118] A failed append that left part of its line (a short write, then ENOSPC) leaves the
    log dirty: the next emit repairs the tail first and logs torn_tail, so no record is glued onto
    the fragment and the file stays readable."""
    clock = FakeClock()
    path = tmp_path / "raw" / "r1" / "events.jsonl"
    log = driver.EventLog(path, "r1", clock)
    log.emit("run_start", arm="E1")
    real = driver.JsonlLog.append

    def short_write(self, record, *, durable=False):
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line[: len(line) // 2])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(driver.JsonlLog, "append", short_write)
    with pytest.raises(OSError):
        log.emit("workers", endpoint_id="e")
    monkeypatch.setattr(driver.JsonlLog, "append", real)
    log.emit("workers", endpoint_id="e")
    log.emit("stop", reason="error", detail="x")
    records = list(read_jsonl(path))
    assert [r["type"] for r in records] == ["run_start", "deviation", "workers", "stop"]
    assert records[1]["kind"] == "torn_tail"
    assert (path.parent / "events.jsonl.torn").is_file()


def test_job_windows_of_a_crashed_run_without_jobs_leave_the_recovery_period_out():
    """[AD119] A no-job run with a recovery_start: a deletion logged after it is the recovery's, so
    the lifecycle window ends at the run's own last event plus the idle timeout and the hour alarm
    stays live between the crash and teardown --run; the run's own deletion still ends it."""
    events = [{"type": "create_pending", "t_wall": 10.0}, {"type": "workers", "t_wall": 300.0},
              {"type": "recovery_start", "t_wall": 30_000.0},
              {"type": "endpoint_deleted", "deleted_wall": 30_100.0, "t_wall": 30_100.0}]
    assert driver.job_windows(events, 5.0) == [(10.0, 305.0)]
    own = [{"type": "create_pending", "t_wall": 10.0},
           {"type": "endpoint_deleted", "deleted_wall": 400.0, "t_wall": 400.0},
           {"type": "recovery_start", "t_wall": 30_000.0}]
    assert driver.job_windows(own, 5.0) == [(10.0, 400.0)]
    record = {"serverlessId": "bench-endpoint-0001", "startTime": 3600.0 * 5, "endTime": 3600.0 * 6,
              "gpuAmount": 1.22}
    assert guards.hour_bucket_alarm([record], {"bench-endpoint-0001": driver.job_windows(events, 5.0)})


def test_teardown_deletes_when_the_events_file_cannot_be_repaired_or_written(tmp_path, monkeypatch):
    """[AD120] A torn tail and a full disk: the EventLog cannot be built. teardown --run says so on
    the console, still sends the PATCH and the DELETE and proves the deletion, and does not report
    success it could not record (exit 1)."""
    bench = Bench(tmp_path)
    run_id = crashed_run(bench)
    with open(bench.paths.events(run_id), "a", encoding="utf-8") as fh:
        fh.write('{"type": "workers", "se')

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    real = driver.JsonlLog.append

    def events_full(self, record, *, durable=False):
        if self.path.name == "events.jsonl":
            full()
        return real(self, record, durable=durable)

    monkeypatch.setattr(driver.jsonl, "repair_tail", full)
    monkeypatch.setattr(driver.JsonlLog, "append", events_full)
    assert bench.main("teardown", "--run", run_id) == driver.EXIT_FAILED
    assert "bench-endpoint-9999" not in bench.pod.endpoints
    assert bench.pod.requests("PATCH") and bench.pod.requests("DELETE")
    assert bench.state(run_id).deleted_ids() == {"bench-endpoint-9999"}
    said = bench.out.getvalue() + bench.err.getvalue()
    assert "events" in said and "No space left" in said
    assert "every endpoint is proven deleted" not in said


def sleep_then_status_fails(job_seq: int, sleep_s: float, fail_s: float):
    """A MiniPod hook: at the first /status read of this job the host sleeps `sleep_s` (that read
    fails at the wake), then every /status read of the job fails for `fail_s` of wall time."""
    wake: list[float] = []

    def hook(pod, method, path):
        if "/status/" not in path:
            return None
        job = pod.jobs.get(path.rsplit("/", 1)[1])
        if job is None or job["seq"] != job_seq:
            return None
        if not wake:
            pod.clock.host_sleep(sleep_s)
            wake.append(pod.clock.time())
        if pod.clock.time() < wake[0] + fail_s:
            return job_error(500, "placeholder failure")
        return None

    return hook


def test_a_host_sleep_with_a_job_open_needs_30_s_of_failed_reads_after_the_wake_to_lose_the_job(tmp_path):
    """[AD121] A 700 s host sleep with a job open, then failed /status reads for 4 s after the wake:
    the sleep does not count toward STATUS_LOST_S, so the run goes on. Failed reads for 40 s of
    monotonic time after the wake still stop it status_lost."""
    bench = Bench(tmp_path / "short")
    bench.pod.hooks.append(sleep_then_status_fails(0, 700.0, 4.0))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    assert only(events, "stop") == [] and deviations(events, "host_sleep")
    long = Bench(tmp_path / "long")
    long.pod.hooks.append(sleep_then_status_fails(0, 700.0, 40.0))
    assert long.run() == driver.EXIT_FAILED
    (stop,) = only(long.events(), "stop")
    assert stop["reason"] == "status_lost"
    (sleep,) = [d for d in deviations(long.events(), "host_sleep")]
    assert stop["t_wall"] - sleep["t_wall"] >= driver.STATUS_LOST_AFTER_WAKE_S


def status_404s_after_pickup_for(job_seq: int):
    """A MiniPod hook: /status of this job answers normally until it shows IN_PROGRESS, then 404 with
    the API's error body on every read (RunPod lost the job after its pickup)."""
    lost: set[int] = set()

    def hook(pod, method, path):
        if "/status/" in path:
            job = pod.jobs.get(path.rsplit("/", 1)[1])
            if job is not None and job["seq"] == job_seq:
                if job_seq in lost:
                    return reply(404, {"error": "request does not exist"})
                if pod._phase(job) == "IN_PROGRESS":
                    lost.add(job_seq)
        return None

    return hook


def test_a_start_after_a_job_lost_after_pickup_has_an_unknown_gap_and_is_flagged(tmp_path):
    """[AD122] The previous picked-up job was closed as lost, so its platform end is unknown: the
    next start's gap event has actual_s null and within_tolerance false, and a gap_tolerance
    deviation says why (the analysis leaves such an episode out of the regime and C2 cells)."""
    bench = Bench(tmp_path, gaps="[60, 60]")
    bench.pod.hooks.append(status_404s_after_pickup_for(1))
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    events = bench.events()
    done = {d["job_seq"]: d for d in only(events, "job_done")}
    assert (done[1]["fate"], done[1]["pickup_seen"]) == ("lost", True)
    gap = only(events, "gap")[1]
    assert (gap["episode"], gap["actual_s"], gap["within_tolerance"], gap["first_start"]) == (1, None, False, False)
    (dev,) = [d for d in deviations(events, "gap_tolerance") if d["episode"] == 1]
    assert "unknown" in dev["detail"]


def test_numbers_too_large_for_a_float_are_no_numbers(tmp_path, monkeypatch):
    """[AD123] A JSON integer too large for a float is no number, in the driver's one helper and in
    the guards; driver.main turns an ArithmeticError into a clean exit 1."""
    huge = 10 ** 400
    assert driver._number(huge) is None and driver._number(float("nan")) is None and driver._number(5) == 5.0
    assert driver.spend_ms({"delayTime": huge, "executionTime": 3000}, 0.0, 10.0) == (7000.0, 3000.0)
    assert driver.platform_end({"delayTime": huge, "executionTime": 1}, 5.0) is None
    assert guards._is_number(huge) is False
    assert guards.bill_floor([{"type": "job_done", "status": "COMPLETED", "exec_ms": huge}],
                             lowest_rate_usd_s=A40_RATE).exec_s == 0.0
    bench = Bench(tmp_path)

    def overflow(args, rt, con):
        raise OverflowError("int too large to convert to float")

    monkeypatch.setitem(driver.COMMANDS, "status", overflow)
    assert bench.main("status") == driver.EXIT_FAILED
    assert "OverflowError" in bench.err.getvalue()


def test_a_status_body_with_a_huge_delay_time_does_not_stop_the_run(tmp_path):
    """[AD123] A COMPLETED /status body whose delayTime has 400 digits: spend_ms takes the
    client-observed stand-in, and the run goes on."""
    bench = Bench(tmp_path)

    def huge_delay(pod, method, path):
        if "/status/" in path:
            job_id = path.rsplit("/", 1)[1]
            job = pod.jobs.get(job_id)
            if job is not None and job["seq"] == 0 and pod._phase(job) == "COMPLETED":
                body = pod._status_body(job_id, job)
                body["delayTime"] = 10 ** 400
                return reply(200, body)
        return None

    bench.pod.hooks.append(huge_delay)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    assert only(bench.events(), "stop") == []


AT_SIGN_REASONS = ("ops@desk", "ops＠desk", "ops﹫desk")


@pytest.mark.parametrize("reason", AT_SIGN_REASONS)
def test_every_owner_reason_refuses_an_at_sign_when_it_is_typed(tmp_path, reason):
    """[AD125] ack, bills --waive, teardown --accept-identity and plan --cannot-run refuse a reason
    holding "@" (NFKC-folded, sanitize's own check) before anything is read or written."""
    bench = confirmatory_bench(tmp_path)
    bench.git.tag = TAG_COMMIT
    e0 = bench.seeds[0]
    with guards.Ledger.transaction(bench.paths.ledger) as ledger:
        ledger.add_marker("bound_check_failed", account_label="acct1", run_id=e0, t_wall=bench.clock.time())
    assert bench.main("ack", "--marker", "M1", "--reason", reason) == driver.EXIT_REFUSED
    assert bench.ledger().markers[0]["ack"] is None and not bench.paths.events(e0).exists()
    assert bench.main("bills", "--run", e0, "--waive", "--reason", reason) == driver.EXIT_REFUSED
    assert bench.main("teardown", "--run", e0, "--accept-identity", "--reason", reason) == driver.EXIT_REFUSED
    assert plan_cmd(bench, "E2", "schnell", "--cannot-run", "qwen", "--reason", reason) == driver.EXIT_REFUSED
    assert bench.err.getvalue().count('must not contain "@"') == 4
    assert bench.key_reads == [] and bench.pod.calls == []
    assert not (bench.paths.state / config.APPROVALS_DIR).exists()
    assert '"@"' in driver.EXPORT_RULE


def test_hour_bucket_keys_carry_no_at_sign(tmp_path):
    """[AD125] The hour-bucket key is <run_id>#<k>/<start>: no text the harness writes holds "@"."""
    bench = Bench(tmp_path)
    run_id = bench.seeds[0]
    endpoint_id = bench.state(run_id).created[0]["endpoint_id"]
    deleted = bench.state(run_id).last_deletion_wall()
    bench.pod.bills = [bill(endpoint_id, 0.05, start="2025-12-10T05:00:00Z", end="2025-12-10T06:00:00Z")]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 120.0)
    bench.main("bills", "--run", run_id)
    keys = [m["detail"] for m in bench.ledger().markers if m["reason"] == "hour_bucket_alarm"]
    assert keys and all("@" not in key and f"{run_id}#0/" in key for key in keys)


def test_a_balance_drop_stop_and_marker_carry_no_amounts(tmp_path):
    """[AD126] The stop and marker details are the fixed text without amounts; the amounts are
    printed on the console only."""
    bench = Bench(tmp_path)
    drop_balance_on_create(bench, 1.2)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    (marker_event,) = only(events, "marker")
    (marker,) = bench.ledger().markers
    for detail in (stop["detail"], marker_event["detail"], marker["detail"]):
        assert detail == guards.BALANCE_DROP_DETAIL and "$" not in detail
    assert "$1.20" in bench.out.getvalue()


def test_status_prints_each_runs_commitment_next_to_its_bill_and_settled_state(tmp_path):
    """[AD127] Each run line shows its commitment now, its bill and whether that bill is settled."""
    bench = Bench(tmp_path)
    run_id, endpoint_id, deleted = finished_run(bench)
    bench.pod.bills = [bill(endpoint_id, 0.008)]
    advance_to(bench, deleted + constants.BILL_SETTLE_S + 60.0)
    assert bench.main("bills", "--run", run_id) == driver.EXIT_OK, bench.err.getvalue()
    seed = bench.seed_run("E0", read=False)  # no bill read, so no ledger bill (a stored read records one [AD135])
    bench.out.truncate(0)
    bench.out.seek(0)
    assert bench.main("status") == driver.EXIT_OK, bench.err.getvalue()
    lines = {line.split(":")[0].strip(): line for line in bench.out.getvalue().splitlines() if ":" in line}
    committed = committed_at(bench, run_id, bench.clock.time())
    assert f"committed ${committed:.4f}" in lines[run_id]
    assert "2 h bill $0.0080 (not settled)" in lines[run_id]
    assert f"committed ${committed_at(bench, seed, bench.clock.time()):.4f}" in lines[seed]
    assert "no bill recorded" in lines[seed]


def test_a_run_request_the_client_held_is_never_called_a_429(tmp_path, monkeypatch):
    """[AD128] A pre-send Throttled (status None) from client.run: the throttled stop's detail counts
    the client's holds and claims no 429 answer."""
    bench = Bench(tmp_path)

    def held(self, endpoint_id, job_input, policy, **kwargs):
        raise api.Throttled(20.0, f"/v2/{endpoint_id}/run", method="POST")

    monkeypatch.setattr(api.RunPodClient, "run", held)
    assert bench.run() == driver.EXIT_FAILED
    events = bench.events()
    (stop,) = only(events, "stop")
    assert stop["reason"] == "throttled" and "429" not in stop["detail"]
    assert f"held /run for RunPod's rate limit {driver.SUBMIT_THROTTLE_TRIES} time(s)" in stop["detail"]
    assert [r["http_status"] for r in only(events, "submit_refused")] == [None] * driver.SUBMIT_THROTTLE_TRIES


def test_a_bill_document_whose_identity_ok_is_not_a_boolean_is_refused_with_its_file(tmp_path):
    """[AD130] identity_ok present but neither true nor false: the driver's readers refuse with an
    error naming the file, as reconcile and sanitize do."""
    bench = Bench(tmp_path)
    e0 = bench.seeds[0]
    (path,) = sorted((bench.paths.bills / "acct1").glob(f"{e0}--*.json"))
    path.write_text(json.dumps({**json.loads(path.read_text()), "identity_ok": "yes"}))
    for reader in (driver.counted_bill_files, driver.stored_reads, driver.counted_read_walls):
        with pytest.raises(ValueError, match=re.escape(str(path))):
            reader(bench.paths)
    assert plan_cmd(bench) == driver.EXIT_FAILED
    assert path.name in bench.err.getvalue() and "identity_ok" in bench.err.getvalue()


def test_a_low_rate_limit_window_after_the_delete_does_not_block_the_deletion_proof(tmp_path):
    """[AD116] The DELETE's answer leaves the hour window below the floor kept for production
    tooling: the deletion proof's list and the final list skip the client's own pause, so the
    teardown finishes and the run completes."""
    bench = Bench(tmp_path)

    def low_window_after_delete(pod, method, path):
        if method == "DELETE" and path.startswith("/v2/serverless/"):
            pod.endpoints.pop(path.rsplit("/", 1)[1], None)
            return reply(204, None, {"RateLimit": '"hour";r=1;t=1800', "RateLimit-Policy": '"hour";q=100;w=3600'})
        return None

    bench.pod.hooks.append(low_window_after_delete)
    assert bench.run() == driver.EXIT_OK, bench.err.getvalue()
    (teardown,) = only(bench.events(), "teardown")
    assert teardown["deleted"] is True and teardown["proof"] == "delete_404_relist"
    assert bench.ledger().markers == []

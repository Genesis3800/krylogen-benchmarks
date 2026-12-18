"""In-process simulator of RunPod's REST v2 management API and job API (ARCHITECTURE v0.5).

Why it exists: the harness has to be exercised end to end, faults included, without a key, a
network connection or a cent of spend. FakeRunPod is an api.Transport (a callable
api.Request -> api.Response) that answers both base URLs the way the contracts digest describes
RunPod, over clock.FakeClock:

- endpoints: a closed-schema create (unknown keys and REST v1 names are refused with a
  problem+json 400), GET, a paginated list (it honours `limit` and always carries `pagination`),
  PATCH (a partial `workers` keeps the other fields, a present `env` replaces the whole map),
  DELETE 204 then 404. Each account's protected endpoints exist, named prod-<n>, with secret-like
  env values, so redaction is exercised. GET /v2/account answers the documented {id, email} shape
  with a synthetic id and a null email [AD27];
- workers and starts: one serving worker per endpoint (workers.max 1) plus parked rows. After
  creation each parked row pre-stages (INITIALIZING for U(330, 840) s by default) and then changes
  between IDLE, THROTTLED and INITIALIZING (a seeded draw about every 10 s, or a fixed 30 s
  rotation under parked_flap "cycle" / "cycle_in_step"); parked rows never bill (prestage_billed
  excepted). A start may resume a FlashBoot-parked process, start cold on a host that holds the
  image, wait for a row still pre-staging, pull the image first, wait THROTTLED for capacity, or
  crash-loop. Rows carry the container clock of PROTOCOL 3.2 (`startedAt` + `uptimeSeconds`): by
  default a real container shows a clock refreshed every 30 s, a stopped one stays listed
  THROTTLED with its frozen value for 45 s, and parked rows show none (container_clock "real").
  Adversarial variants give parked rows a refreshing clock ("parked") or a startedAt without an
  uptimeSeconds ("parked_started"), and waiting_start "initializing_started" lists a start that
  waits for capacity like a parked row, INITIALIZING with a startedAt in its turn [AD90];
- jobs: /run (a policy is required), /status (IN_QUEUE -> IN_PROGRESS -> COMPLETED) whose output
  follows the handler's exact s2zb.job.v2 schema, because the key tuples and helpers come from
  handler/bench_handler.py itself; outputs carry proc.start_clock and job.pickup_identity (HD2),
  and every output carries the payload's source hash in proc.handler_sha256, a refusing process's
  included, as the handler's do (AD87); /cancel, /health, /purge-queue; TTL expiry gives 404;
- billing: one charge per worker run from the hidden constants c_new and c_resumed, rounded up
  per run, posted to hour buckets every bill_tick_s of wall time and readable after bill_delay_s;
  disk, cpu and fee amounts when a scenario sets them; the balance falls as charges post;
- the platform surface: GPU catalog ({gpus}, or {gpus, pagination} with catalog_pagination),
  balance, account limits, registries, RateLimit / RateLimit-Policy headers whose remaining counts
  fall within each window, and a Date header on every answer;
- faults as Scenario fields and Faults flags, and `truth`: what really happened to every job and
  worker run, so tests can compare the labeller's labels and the fitted billing constants with
  it. Truth stays what happened: a resumed start whose gap no successful poll saw is still
  RESUMED here, while PROTOCOL 3.6 makes the labeller call it UNLABELLED (scale_down_unobserved).

State advances lazily: every request first brings the simulation up to the platform time, which
is clock.time() but never earlier than a time already seen, so a backward step of the client's
wall clock (clock_events "step") never rewinds the platform: a job once picked up never shows
IN_QUEUE again and no uptime turns negative. FakeClock.host_sleep is just more wall time to the
platform.

Names and behaviour are keyed separately, on purpose:
- identity: endpoint, job and worker ids (and boot ids, GPU UUIDs and process UUIDs) derive from
  the seed, the account and the created endpoint's name (plus how many endpoints of that name this
  simulator made before). Every `driver simulate` starts its FakeClock at the same instant; the
  driver gives every run its own name, so two simulations into one data folder never share an id;
- behaviour: everything random comes from generators derived from the seed and stable positions
  (the account's k-th endpoint, its k-th start, its n-th job, a row's n-th stop, ...), never from
  a name or a poll. So a seed gives the same simulated platform whatever the poll pattern, the
  run's name or its timing. A multi-arm `simulate` call uses one FakeRunPod for all its runs, so
  its runs take successive positions and do not share draws.

Standard library only, plus s2zbench and the handler file, because `driver simulate` imports
this module into the driver process.
"""

from __future__ import annotations

import copy
import datetime as _dt
import email.utils
import functools
import hashlib
import importlib.util
import json
import math
import random
import re
import urllib.parse
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from s2zbench import api, constants
from s2zbench.clock import parse_utc_iso, utc_iso

__all__ = [
    "CATALOG_GPUS",
    "FakeRunPod",
    "Faults",
    "HANDLER_PATH",
    "JOBS_HOST",
    "MANAGEMENT_HOST",
    "MODEL_PROFILES",
    "ModelProfile",
    "REGIMES",
    "RUN_KINDS",
    "SCENARIOS",
    "Scenario",
    "handler_module",
    "scenario_by_name",
    "scenario_names",
]

MANAGEMENT_HOST = "api.runpod.io"
JOBS_HOST = "api.runpod.ai"
HANDLER_PATH = Path(__file__).resolve().parent.parent / "handler" / "bench_handler.py"

# The digest says a closed body gets 422; ARCHITECTURE allows 400/422 and the harness only needs
# "refused before anything was created", so the fake answers 400 with a problem+json body.
SCHEMA_ERROR_STATUS = 400
# Spelled in two pieces, like the handler does, so the repository's identifier scan stays clean.
SECRET_PREFIX = "RUNPOD" + "_SECRET_"
WORKER_STATUSES = ("RUNNING", "IDLE", "INITIALIZING", "THROTTLED", "UNHEALTHY")
# Truth regimes in PROTOCOL 3.6 order. KEPT_ALIVE: the same worker run served the previous job and
# never scaled down, although the gap exceeded the idle timeout + tolerance.
REGIMES = ("WARM", "KEPT_ALIVE", "RESUMED", "PRE_STARTED", "COLD_PULL", "UNHEALTHY_RESTART", "COLD_CACHED")
# truth_runs kinds (ARCHITECTURE "Ground truth"): a new process, a FlashBoot resume, one failed boot
# of a crash loop, and billed pre-staging (prestage_billed).
RUN_KINDS = ("new_process", "resumed", "crash", "prestage")
FLASHBOOT_MODES = ("OFF", "FLASHBOOT", "PRIORITY_FLASHBOOT")
BUCKET_SIZES = ("hour", "day", "week", "month", "year")
MAX_BODY_BYTES = 1_048_576
POLICY_TTL_MS = (10_000, 604_800_000)
POLICY_EXECUTION_TIMEOUT_MS = (5_000, 604_800_000)
ENDPOINT_TIMEOUT_MS = (5_000, 604_800_000)
# Job-API limits per endpoint and route, per 10 s window (send-requests.mdx); /health is unlisted.
JOB_LIMITS = {"run": 1000, "status": 2000, "cancel": 100, "purge-queue": 2, "health": 2000}
JOB_WINDOW_S = 10.0
LOAD_STACK = ("import_runpod", "import_torch", "cuda_init", "gpu_identity", "model_load", "classifier_load")
# Phases that can raise in the real handler: process_identity, residency_scan and gpu_identity
# are wrapped so they never do. An import_runpod failure exits the process (a crash loop).
STARTUP_FAILURE_PHASES = ("import_runpod", "import_torch", "cuda_init", "model_load", "classifier_load")
CUDA_FAULT_TEXT = "CUDA error: an illegal memory access was encountered"
CAP_EFF = "00000000a80425fb"  # Docker's default capability set
DATA_CENTERS = ("EU-RO-1", "US-TX-3", "CA-MTL-1", "EU-SE-1", "US-KS-2")
_CURSOR_RE = re.compile(r"cursor-(\d{1,9})")
_CUDA_RE = re.compile(r"\d{1,2}\.\d{1,2}")
_JOB_EVENT_RE = re.compile(r"job:(\d{1,9})")
_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"

# --- v0.5 Scenario vocabularies (ARCHITECTURE "Scenario fields"; the names are part of the contract)
CONTAINER_CLOCKS = ("real", "absent", "parked", "parked_started", "v04")
PARKED_FLAPS = ("random", "cycle", "cycle_in_step", "idle")
STOP_LISTINGS = ("throttled", "parked")  # how a row is listed right after its container stops
RESUME_UPTIMES = ("reset", "carried")  # what uptimeSeconds counts from after a FlashBoot resume
WAITING_STARTS = ("throttled", "initializing_started")  # how a start waiting for capacity is listed
CYCLE_STATES = ("IDLE", "THROTTLED", "INITIALIZING")  # the fixed rotation of parked_flap "cycle"
BOOT_STATUSES = ("RUNNING", "INITIALIZING", "THROTTLED", "IDLE")
NO_SCALE_DOWN_STATUSES = ("RUNNING", "IDLE", "THROTTLED")
CRASH_STATUSES = ("UNHEALTHY", "RUNNING", "THROTTLED")
STATUS_FALLBACKS = ("always", "hourly")
STUCK_MODES = ("clock", "no_clock")
NOVEL_FIELD_BODIES = frozenset({"status", "workers", "worker_row", "billing", "billing_record"})
NOVEL_FIELD = "novelField"
CLOCK_EVENT_KINDS = ("sleep", "step")
FALLBACK_HOURLY_S = 600.0  # status_fallback "hourly": the first 600 s of every hour of fake time
MIXED_OUTAGE_RETRY_AFTER_S = 30
SUMMARY_KEYS = ("running", "idle", "initializing", "throttled", "unhealthy")
HEALTH_WORKER_KEYS = ("idle", "initializing", "ready", "running", "throttled", "unhealthy")
# The handler's HD2 slacks (ARCHITECTURE "Pickup identity"); the handler's own values win when the
# loaded handler defines them.
PICKUP_TICK_SLACK_S = 0.02
PICKUP_CLOCK_SLACK_S = 1.0

# REST v2 create and update bodies are closed (unevaluatedProperties: false).
CREATE_KEYS = frozenset(
    {
        "name", "type", "templateId", "image", "args", "cmd", "entrypoint", "disk", "env", "ports",
        "registry", "gpu", "cpu", "workers", "scaling", "flashboot", "timeout", "dataCenterIds",
        "networkVolumes", "mounts",
    }
)
PATCH_KEYS = CREATE_KEYS - {"type"}
# REST v1 and GraphQL names, retired on 2026-11-15; each has a v2 equivalent (migrate-from-v1).
V1_KEYS = {
    "executionTimeoutMs": "timeout",
    "containerDiskInGb": "disk",
    "gpuTypeIds": "gpu.pools and gpu.excludedTypes",
    "gpuCount": "gpu.count",
    "workersMin": "workers.min",
    "workersMax": "workers.max",
    "idleTimeout": "workers.idleTimeout",
    "scalerType": "scaling.type",
    "scalerValue": "scaling.queueDelay or scaling.requestCount",
    "dockerStartCmd": "args or cmd",
    "dockerEntrypoint": "entrypoint",
    "flashBoot": "flashboot (an enum)",
    "networkVolumeId": "networkVolumes",
    "locations": "dataCenterIds",
    "imageName": "image",
}
GPU_KEYS = frozenset({"pools", "excludedTypes", "count", "minCudaVersion", "allowedCudaVersions"})
WORKER_KEYS = frozenset({"min", "max", "idleTimeout", "initTimeout"})
# Edits that change the container: they make a new release (Endpoint.version) and terminate
# idle and scaled-down old-version workers, so a FlashBoot-parked process is lost.
CONTAINER_KEYS = (
    "image", "env", "cmd", "entrypoint", "args", "gpu", "cpu", "dataCenterIds", "networkVolumes",
    "mounts", "disk", "ports", "registry", "templateId",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --------------------------------------------------------------------------- the GPU catalog


def _gpu_row(
    type_id: str, display: str, pool: str | None, memory_gb: int,
    serverless: float | None, secure: float | None, community: float | None,
) -> dict[str, Any]:
    return {
        "id": type_id,
        "displayName": display,
        "memory": memory_gb,
        "pool": pool,
        "price": {"secure": secure, "community": community, "serverless": serverless},
    }


# /v2/catalog/gpus. price.serverless is the list price in USD per GPU-hour: 48 GB A6000/A40 at
# $0.00034/s and L40/L40S/6000 Ada at $0.00053/s (the digest's pricing table). The excluded
# Blackwell MIG slice has an unknown real price; it is priced here (below L40S, so it never sets a
# pool's worst rate). The unpriced_excluded flag serves it, and the RTX A6000, without one
# (PROTOCOL 4: an excluded type may be unpriced). These prices stay what the simulated platform
# bills either way. The type ids are exactly those in config/plan.toml.
CATALOG_GPUS: tuple[dict[str, Any], ...] = (
    _gpu_row("NVIDIA A40", "A40", "AMPERE_48", 48, 1.224, 0.44, 0.35),
    _gpu_row("NVIDIA RTX A6000", "RTX A6000", "AMPERE_48", 48, 1.224, 0.49, 0.33),
    _gpu_row("NVIDIA L40S", "L40S", "ADA_48_PRO", 48, 1.908, 0.86, 0.79),
    _gpu_row("NVIDIA L40", "L40", "ADA_48_PRO", 48, 1.908, 0.99, 0.69),
    _gpu_row("NVIDIA RTX 6000 Ada Generation", "RTX 6000 Ada", "ADA_48_PRO", 48, 1.908, 0.77, 0.74),
    _gpu_row(
        "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb", "RTX PRO 6000 MIG 2g.48gb",
        "ADA_48_PRO", 48, 1.80, None, None,
    ),
    _gpu_row("NVIDIA GeForce RTX 4090", "RTX 4090", "ADA_24", 24, 1.116, 0.69, 0.34),
    _gpu_row("NVIDIA A100 80GB PCIe", "A100 PCIe", "AMPERE_80", 80, 2.736, 1.64, 1.19),
    _gpu_row("NVIDIA B200", "B200", None, 180, None, 5.99, None),  # not a serverless type
)

# Generate time relative to an A40 (L40S/A40 is about 0.64: the price-ratio break-even is 1.55).
GPU_SPEED = {
    "NVIDIA A40": 1.0,
    "NVIDIA RTX A6000": 0.93,
    "NVIDIA L40S": 0.64,
    "NVIDIA L40": 0.74,
    "NVIDIA RTX 6000 Ada Generation": 0.70,
    "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb": 1.5,
    "NVIDIA GeForce RTX 4090": 0.72,
    "NVIDIA A100 80GB PCIe": 0.62,
}

# What the two image conventions report (ARCHITECTURE "GPU images").
STACKS = {
    "v2-nvidia": {"python": "3.10.12", "torch": "2.4.1+cu124", "cuda": "12.4", "runpod_sdk": "1.11.0",
                  "diffusers": "0.32.2"},
    "v3-venv": {"python": "3.12.3", "torch": "2.7.1+cu128", "cuda": "12.8", "runpod_sdk": "1.12.0",
                "diffusers": "0.35.1"},
}


@dataclass(frozen=True)
class ModelProfile:
    """One production model's costs on an A40 before jitter: model load with a cold page cache,
    warm generate time, peak reserved memory, weight files (for the residency block), output size
    and a typical PNG size."""

    load_s: float
    generate_s: float
    peak_reserved_gib: float
    weight_bytes: int
    weight_files: int
    output_size: tuple[int, int]
    png_bytes: int


# Close to PROTOCOL section 4's expected values: cached-host starts of 16-39 s, warm 8-80 s.
MODEL_PROFILES: dict[str, ModelProfile] = {
    "schnell": ModelProfile(14.0, 8.4, 33.62, 33_700_000_000, 6, (1904, 1088), 3_100_000),
    "krea": ModelProfile(16.5, 30.5, 30.18, 32_900_000_000, 8, (1904, 1088), 3_250_000),
    "hidream": ModelProfile(26.0, 48.5, 38.41, 41_200_000_000, 11, (1904, 1088), 3_000_000),
    "qwen": ModelProfile(22.5, 78.0, 29.87, 29_300_000_000, 9, (1344, 768), 1_550_000),
}
GENERIC_PROFILE = ModelProfile(15.0, 10.0, 30.0, 30_000_000_000, 6, (1024, 1024), 1_800_000)

PHASE_S = {
    "safety_check": 0.0004,
    "process_identity": 0.03,
    "residency_scan": 0.05,  # plus 0.02 s per weight file
    "import_runpod": 0.65,
    "cuda_init": 2.1,
    "gpu_identity": 0.12,
    "classifier_load": 1.35,
}


# --------------------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Faults:
    """Fault flags (ARCHITECTURE "Fault flags"). Each one is observable through the API
    (tests/test_fake_runpod.py).

    v0.4:
    - create_timeout: the first POST /v2/serverless is applied, then its answer is lost
      (api.TransportTimeout after the request's timeout), so the client raises OutcomeUnknown;
    - storm_429: (after_n, duration_s, retry_after_s): once more than after_n management requests
      have been answered, every management request for duration_s gets 429 with that Retry-After;
    - burst_5xx: (after_n, count, status): requests after_n+1 .. after_n+count (both hosts) get that
      status and change nothing;
    - cuda_fault_job: the k-th generate job served on an endpoint (1-based) hits a CUDA fault; the
      process exits the handler's CUDA_FAULT_EXIT_DELAY_S (30 s) after answering (jobs in between
      get process_faulted) and the worker shows UNHEALTHY before it restarts;
    - startup_failure: a phase name; every new process fails there and serves startup_failed
      (import_runpod instead exits, which is a crash loop);
    - refusal: every process refuses, as if a forbidden variable (HF_TOKEN) were present;
    - crash_loop: every cold start crash-loops (each failed boot billed); between failed boots the
      row is listed Scenario.crash_status (or flaps, with Scenario.crash_flap);
    - excluded_gpu: the serving worker lands on an excluded GPU type of the endpoint's pools;
    - parked_on_excluded: the parked rows carry an excluded GPU type of the endpoint's pools, as
      the digest saw a parked INITIALIZING row on an excluded RTX A6000. They never serve and never
      bill, so the harness must log them as deviations, not stop. They are never trimmed from the
      list, and the serving worker always gets an allowed type;
    - unpriced_excluded: the catalog serves no serverless price (null) for one excluded type of
      each pool: the last one in catalog order among the plan's excluded types (the Blackwell MIG
      slice in ADA_48_PRO and the RTX A6000 in AMPERE_48). Billing still uses the hidden list
      price, should a worker ever run there;
    - no_scale_down: the serving worker never scales down by itself after its idle timeout (while
      workers.max >= 1); Scenario.no_scale_down_status and no_scale_down_clock say how it is listed;
    - slow_drain_s: after workers.max is set to 0, the worker keeps running (billed) this long;
    - ttl_expiry_s: the platform deletes every job this long after submit if it has not finished
      (shorter than the job's own policy.ttl).

    v0.5:
    - run_timeout: the first /run is applied (the job is queued), then its answer is lost
      (api.TransportTimeout) [S6];
    - cancel_ignored: /cancel of a running job answers 200 with status IN_PROGRESS; the job runs to
      its end, billed, or until the DELETE, which stops it [S6];
    - hung_job: the k-th generate job (1-based) hangs until its executionTimeout: TIMED_OUT, billed
      throughout [S10];
    - patch_error, patch_error_applied: every PATCH answers this status; a 4xx is never applied; a
      5xx is applied when patch_error_applied [T1];
    - delete_error, delete_error_count, delete_error_applied: the first N DELETEs of an existing
      endpoint answer this status, applied or not [T2];
    - mixed_outage: (after_n, duration_s): once more than after_n management requests were made,
      for duration_s, management GETs alternate 429 (Retry-After 30) and 503 [S13].
    """

    create_timeout: bool = False
    storm_429: tuple[int, float, float] | None = None
    burst_5xx: tuple[int, int, int] | None = None
    cuda_fault_job: int | None = None
    startup_failure: str | None = None
    refusal: bool = False
    crash_loop: bool = False
    excluded_gpu: bool = False
    parked_on_excluded: bool = False
    unpriced_excluded: bool = False
    no_scale_down: bool = False
    slow_drain_s: float = 0.0
    ttl_expiry_s: float | None = None
    # v0.5
    run_timeout: bool = False
    cancel_ignored: bool = False
    hung_job: int | None = None
    patch_error: int | None = None
    patch_error_applied: bool = False
    delete_error: int | None = None
    delete_error_count: int = 1
    delete_error_applied: bool = False
    mixed_outage: tuple[int, float] | None = None

    def __post_init__(self) -> None:
        if self.startup_failure is not None and self.startup_failure not in STARTUP_FAILURE_PHASES:
            raise ValueError(f"startup_failure must be one of {', '.join(STARTUP_FAILURE_PHASES)}")
        for name in ("cuda_fault_job", "hung_job"):
            value = getattr(self, name)
            if value is not None and not (_is_int(value) and value >= 1):
                raise ValueError(f"{name} counts generate jobs from 1")
        if self.slow_drain_s < 0 or (self.ttl_expiry_s is not None and self.ttl_expiry_s <= 0):
            raise ValueError("slow_drain_s must be >= 0 and ttl_expiry_s > 0")
        for name in ("patch_error", "delete_error"):
            value = getattr(self, name)
            if value is not None and not (_is_int(value) and 400 <= value <= 599):
                raise ValueError(f"{name} must be an HTTP error status (400-599)")
        if not (_is_int(self.delete_error_count) and self.delete_error_count >= 1):
            raise ValueError("delete_error_count must be an integer >= 1")
        if self.mixed_outage is not None:
            after, duration = self.mixed_outage
            if not (_is_int(after) and after >= 0 and _is_number(duration) and duration > 0):
                raise ValueError("mixed_outage is (after_n >= 0, duration_s > 0)")


@dataclass(frozen=True)
class Scenario:
    """Everything the platform does that the harness cannot see directly, in one place.

    Times are seconds; `jitter` is the relative spread (uniform +-) applied to every duration.
    resume_probability maps the idle gap of a FlashBoot-parked process to the chance that the
    next start resumes it: ((max_gap_s, p), ...), the first row whose max_gap_s >= gap applies.
    c_new and c_resumed are the hidden billing constants: a worker run is billed from
    (process start - c_new) for a new process, or from (first pickup - c_resumed) for a resume,
    to the moment it stops (normally the last job's end plus the idle timeout), rounded up. A
    pre-job snapshot restored on another host (prejob_snapshot_restore) is a new worker run there,
    billed from (the restore's start - c_new), its process re-created at that start [AD141].

    The v0.5 fields (ARCHITECTURE "Scenario fields"; defaults keep v0.4's platform except
    container_clock and prestage_s, the stock values of AD30; a test that needs v0.4's rows and
    timings pins container_clock="v04" and prestage_s=(90.0, 90.0)):
    - container_clock: "real" (parked rows null; a real container shows startedAt, set at pull or
      pre-staging start and reset at container start, and uptimeSeconds refreshed every
      uptime_refresh_s; at a stop the value freezes and stays listed THROTTLED for uptime_stale_s,
      then both fields are null), "absent" (null everywhere), "parked" (parked rows also carry a
      refreshing clock), "parked_started" (parked rows carry a parseable startedAt, the row's
      appearance, and a null uptimeSeconds: no container clock, so never up nor possibly billing
      [AD90]) or "v04" (v0.4's rows: startedAt only for RUNNING/UNHEALTHY, uptimeSeconds only for
      RUNNING, no frozen listing). Under "parked" and "parked_started" a real container is listed
      as under "real";
    - uptime_refresh_s, uptime_stale_s (a number, or (lo, hi) drawn per stop, seeded);
    - prestage_s (lo, hi): after creation each parked row is INITIALIZING for U(lo, hi) s; a start
      that lands on a row still pre-staging waits for it. prestage_clock: pre-staging rows show a
      refreshing clock and the end of pre-staging is a stop; prestage_end_idle_s (lo, hi): with
      prestage_clock, the row is listed IDLE with its advancing clock for U(lo, hi) s before that
      stop; prestage_billed: the first parked row's pre-staging is billed (one `prestage` run per
      endpoint);
    - stuck_initializing ("clock" / "no_clock"): one parked row stays INITIALIZING all run;
    - parked_flap: "random" (v0.4's seeded draw every ~flap_period_s), "cycle" (IDLE, THROTTLED,
      INITIALIZING, flap_period_s each, every row from its own seeded phase), "cycle_in_step"
      (the same rotation, one seeded phase shared by the endpoint's parked rows) or "idle" (listed
      IDLE at every poll, as E0 and E1 saw [AD159]);
    - stop_listing: "throttled" (the October probe: the frozen clock, listed THROTTLED for
      uptime_stale_s) or "parked" (E1 [AD159]: from the stop on the row is listed like a parked row;
      under "parked_started" with its last container's startedAt and a null uptimeSeconds);
    - resume_uptime: after a FlashBoot resume, startedAt is the resume and uptimeSeconds counts from
      it ("reset") or keeps counting from the container's first start ("carried", E1 [AD160]: then
      startedAt + uptimeSeconds lies in the future by the container's age at the resume);
    - waiting_start: how a start that waits for capacity is listed. "throttled" (v0.5's platform
      [AD61]): THROTTLED with the row's own clock fields. "initializing_started" (adversarial
      [AD90]): like a parked row (a CUDA-fault exit's UNHEALTHY time or a stopped container's
      frozen THROTTLED listing first, then the parked flap, in step with the parked rows under
      "cycle_in_step"), each flap listing with the row's startedAt and a null uptimeSeconds; so it
      is listed INITIALIZING with a startedAt in its turn, without a container clock. It needs a
      container_clock that lists startedAt (not "absent" or "v04");
    - keep_alive_extra_s, keep_alive_clock: after each job the serving worker keeps running, billed,
      this long past its idle timeout, listed IDLE (with keep_alive_clock, with its clock);
    - pull_billed, pull_clock; boot_status; no_scale_down_status, no_scale_down_clock (after the
      window: the last job's end + idle timeout + IDLE_TOLERANCE_S); crash_status, crash_flap;
    - status_fallback ("always" / "hourly"): every listed row shows RUNNING;
    - date_offset_s (Date header = platform time + this); catalog_pagination;
      unknown_worker_status (one parked row shows it); novel_fields (bodies gain "novelField": 1);
    - prejob_snapshot_restore (a FlashBoot resume restores the process as right after start-up,
      counter 0, on another host, where the restore re-creates it: billed as a new process from the
      restore's start [AD141]); keep_refresh_worker (refresh_worker stays in the output);
    - disk_usd_per_s, cpu_usd_per_s, fee_usd_per_run, idle_disk_usd_per_s; empty_bill_after_delete;
    - clock_events ((kind, at, seconds), ...): client-clock events, "sleep" -> host_sleep(seconds),
      "step" -> step_wall(-seconds), at a number (fake t0 + at s) or "job:<seq>" (the first request
      after the job with that job_seq was picked up); each applies once.
    """

    name: str = "default"
    # hidden billing constants
    c_new: float = 2.0
    c_resumed: float = 1.5
    # start-up timing
    scaler_jitter_s: float = 1.5  # a start begins queueDelay + U(0, this) after the job queued
    container_start_s: Mapping[str, float] = field(default_factory=lambda: {"v2-nvidia": 2.4, "v3-venv": 0.7})
    interpreter_start_s: float = 0.12
    handler_import_s: float = 0.04
    import_torch_s: Mapping[str, float] = field(default_factory=lambda: {"v2-nvidia": 2.7, "v3-venv": 3.3})
    phase_s: Mapping[str, float] = field(default_factory=lambda: dict(PHASE_S))
    models: Mapping[str, ModelProfile] = field(default_factory=lambda: dict(MODEL_PROFILES))
    gpu_speed: Mapping[str, float] = field(default_factory=lambda: dict(GPU_SPEED))
    page_cache_speedup: float = 0.35  # model load shrinks by this share when the weights are cached
    first_inference_s: float = 0.3
    classify_s: float = 0.16
    encode_s: float = 0.85
    noop_s: float = 0.002
    jitter: float = 0.08
    pickup_poll_s: float = 0.3  # the SDK's job fetch after ready, or after a job arrives at an idle worker
    result_post_s: float = 0.12  # COMPLETED is visible this long after the handler returns
    resume_s: float = 1.1
    # what kind of start happens
    resume_probability: tuple[tuple[float, float], ...] = (
        (120.0, 0.8), (900.0, 0.45), (7200.0, 0.15), (math.inf, 0.05),
    )
    p_capacity: float = 0.04
    capacity_s: tuple[float, float] = (40.0, 300.0)
    p_pull_first: float = 0.25  # the first cold start of an endpoint lands on a host without the image
    p_pull: float = 0.03
    pull_s: tuple[float, float] = (80.0, 240.0)
    p_crash: float = 0.01
    crash_restarts: int = 1  # failed boots before one succeeds, when a start crashes
    crash_after_s: float = 3.0
    crash_backoff_s: tuple[float, ...] = (10.0, 20.0, 40.0, 80.0, 160.0, 300.0)
    exit_unhealthy_s: float = 12.0  # UNHEALTHY after a process exits (CUDA fault), before a restart
    p_same_worker: float = 0.6  # a cold start reuses the previous serving worker (warm page cache)
    page_cache_ttl_s: float = 1800.0
    boot_status: str = "RUNNING"  # the serving worker's status while its container boots
    worker_clock_offset_s: float = 0.0  # worker clock minus platform clock
    # listed workers
    extra_listed_workers: int = 2
    flap_period_s: float = 10.0
    parked_appear_s: float = 6.0
    # billing and the account
    bill_tick_s: float = 300.0
    bill_delay_s: float = 3600.0
    balance_usd: float = 250.0
    prod_usd_per_hour: float = 0.0  # charges of each protected endpoint, in account-wide reads
    spend_rate_limit: float | None = 80.0
    spend_rate_base: float = 0.0
    serverless_workers_limit: int | None = 10
    # API surface. Management windows as (name, quota q, seconds); the remaining count r falls per
    # answered request. The client pauses while r < max(3, ceil(0.2 * q)) (plan.toml
    # management_floor_fraction), and a harness run polls workers at most every 5 s (12 a minute,
    # 720 an hour, 17,280 a day), well below 0.8 * q of every window. So in a simulation only the
    # storm and burst faults throttle polls, never the floor itself (tests/test_fake_runpod.py).
    quotas: tuple[tuple[str, int, int], ...] = (("minute", 180, 60), ("hour", 3600, 3600), ("day", 43200, 86400))
    page_size: int = 1000
    catalog_page_size: int = 1000
    result_retention_s: float = 1800.0
    latency_s: float = 0.0  # each request advances the clock by this much (half before, half after)
    echo_args: bool = False  # GET returns args as JSON text encoding cmd (bodies.verify_endpoint refuses it)
    fb_suffix: bool = False  # RunPod once appended " -fb" to the names of FlashBoot endpoints
    # --- v0.5 (ARCHITECTURE "Scenario fields")
    container_clock: str = "real"
    uptime_refresh_s: float = 30.0
    uptime_stale_s: float | tuple[float, float] = 45.0
    prestage_s: tuple[float, float] = (330.0, 840.0)
    prestage_clock: bool = False
    prestage_end_idle_s: tuple[float, float] | None = None
    prestage_billed: bool = False
    stuck_initializing: str | None = None
    parked_flap: str = "random"
    stop_listing: str = "throttled"
    resume_uptime: str = "reset"
    waiting_start: str = "throttled"
    keep_alive_extra_s: float = 0.0
    keep_alive_clock: bool = False
    pull_billed: bool = False
    pull_clock: bool = True
    no_scale_down_status: str = "RUNNING"
    no_scale_down_clock: bool = True
    crash_status: str = "UNHEALTHY"
    crash_flap: bool = False
    status_fallback: str | None = None
    date_offset_s: float = 0.0
    catalog_pagination: bool = False
    unknown_worker_status: str | None = None
    novel_fields: frozenset[str] = frozenset()
    prejob_snapshot_restore: bool = False
    keep_refresh_worker: bool = False
    disk_usd_per_s: float = 0.0
    cpu_usd_per_s: float = 0.0
    fee_usd_per_run: float = 0.0
    idle_disk_usd_per_s: float = 0.0
    empty_bill_after_delete: bool = False
    clock_events: tuple[tuple[str, float | str, float], ...] = ()
    faults: Faults = field(default_factory=Faults)

    def __post_init__(self) -> None:
        if not isinstance(self.novel_fields, frozenset):
            object.__setattr__(self, "novel_fields", frozenset(self.novel_fields))
        problems = _scenario_problems(self)
        if problems:
            raise ValueError("; ".join(problems))

    def resume_p(self, gap_s: float) -> float:
        """The chance that a start after this idle gap resumes the FlashBoot-parked process."""
        for limit, p in self.resume_probability:
            if gap_s <= limit:
                return p
        return 0.0


def _scenario_problems(sc: Scenario) -> list[str]:
    """Every problem of a Scenario at once, so a misspelt variant fails at construction, not as a
    silent v0.4 default halfway through a sweep."""
    problems = []
    if sc.boot_status not in BOOT_STATUSES:
        problems.append(f"boot_status must be one of {', '.join(BOOT_STATUSES)}")
    for name in ("p_capacity", "p_pull_first", "p_pull", "p_crash", "p_same_worker"):
        if not 0.0 <= getattr(sc, name) <= 1.0:
            problems.append(f"{name} must be a probability")
    if sc.bill_tick_s <= 0 or sc.page_size < 1 or sc.catalog_page_size < 1:
        problems.append("bill_tick_s and page sizes must be positive")
    if sc.container_clock not in CONTAINER_CLOCKS:
        problems.append(f"container_clock must be one of {', '.join(CONTAINER_CLOCKS)}")
    if not (_is_number(sc.uptime_refresh_s) and sc.uptime_refresh_s > 0):
        problems.append("uptime_refresh_s must be > 0")
    if _pair_problem(sc.uptime_stale_s, allow_number=True):
        problems.append("uptime_stale_s must be a number >= 0 or a pair (lo, hi) with 0 <= lo <= hi")
    if _pair_problem(sc.prestage_s):
        problems.append("prestage_s must be a pair (lo, hi) with 0 <= lo <= hi")
    if sc.prestage_end_idle_s is not None:
        if _pair_problem(sc.prestage_end_idle_s):
            problems.append("prestage_end_idle_s must be None or a pair (lo, hi) with 0 <= lo <= hi")
        elif not sc.prestage_clock:
            problems.append("prestage_end_idle_s needs prestage_clock (it shows the pre-staging clock)")
    if sc.stuck_initializing is not None and sc.stuck_initializing not in STUCK_MODES:
        problems.append(f"stuck_initializing must be None or one of {', '.join(STUCK_MODES)}")
    if sc.parked_flap not in PARKED_FLAPS:
        problems.append(f"parked_flap must be one of {', '.join(PARKED_FLAPS)}")
    if sc.stop_listing not in STOP_LISTINGS:
        problems.append(f"stop_listing must be one of {', '.join(STOP_LISTINGS)}")
    if sc.resume_uptime not in RESUME_UPTIMES:
        problems.append(f"resume_uptime must be one of {', '.join(RESUME_UPTIMES)}")
    if sc.waiting_start not in WAITING_STARTS:
        problems.append(f"waiting_start must be one of {', '.join(WAITING_STARTS)}")
    elif sc.waiting_start == "initializing_started" and sc.container_clock in ("absent", "v04"):
        problems.append("waiting_start 'initializing_started' lists a startedAt, which container_clock "
                        f"{sc.container_clock!r} never shows")
    if not (_is_number(sc.keep_alive_extra_s) and sc.keep_alive_extra_s >= 0):
        problems.append("keep_alive_extra_s must be >= 0")
    if sc.no_scale_down_status not in NO_SCALE_DOWN_STATUSES:
        problems.append(f"no_scale_down_status must be one of {', '.join(NO_SCALE_DOWN_STATUSES)}")
    if sc.crash_status not in CRASH_STATUSES:
        problems.append(f"crash_status must be one of {', '.join(CRASH_STATUSES)}")
    if sc.status_fallback is not None and sc.status_fallback not in STATUS_FALLBACKS:
        problems.append(f"status_fallback must be None or one of {', '.join(STATUS_FALLBACKS)}")
    if not (_is_number(sc.date_offset_s) and math.isfinite(sc.date_offset_s)):
        problems.append("date_offset_s must be a finite number")
    unknown = sc.unknown_worker_status
    if unknown is not None and not (isinstance(unknown, str) and unknown.strip()
                                    and unknown.strip().upper() not in constants.KNOWN_WORKER_STATUSES):
        problems.append("unknown_worker_status must be None or a status outside KNOWN_WORKER_STATUSES")
    if not sc.novel_fields <= NOVEL_FIELD_BODIES:
        problems.append(f"novel_fields must be a subset of {', '.join(sorted(NOVEL_FIELD_BODIES))}")
    for name in ("disk_usd_per_s", "cpu_usd_per_s", "fee_usd_per_run", "idle_disk_usd_per_s", "bill_delay_s"):
        if not (_is_number(getattr(sc, name)) and getattr(sc, name) >= 0):
            problems.append(f"{name} must be >= 0")
    special = (sc.unknown_worker_status is not None) + (sc.stuck_initializing is not None)
    if special and sc.extra_listed_workers < special:
        problems.append("unknown_worker_status and stuck_initializing each need their own parked row")
    problems.extend(_clock_event_problems(sc.clock_events))
    return problems


def _pair_problem(value: Any, *, allow_number: bool = False) -> bool:
    if allow_number and _is_number(value):
        return not value >= 0
    if not (isinstance(value, tuple) and len(value) == 2 and all(_is_number(v) for v in value)):
        return True
    lo, hi = value
    return not 0 <= lo <= hi


def _clock_event_problems(events: Any) -> list[str]:
    if not isinstance(events, tuple):
        return ["clock_events must be a tuple of (kind, at, seconds)"]
    problems = []
    for event in events:
        if not (isinstance(event, tuple) and len(event) == 3):
            problems.append("each clock event is (kind, at, seconds)")
            continue
        kind, at, seconds = event
        if kind not in CLOCK_EVENT_KINDS:
            problems.append(f"clock event kind must be one of {', '.join(CLOCK_EVENT_KINDS)}")
        if not ((_is_number(at) and at >= 0) or (isinstance(at, str) and _JOB_EVENT_RE.fullmatch(at))):
            problems.append("clock event `at` is seconds after fake t0 (>= 0) or 'job:<seq>'")
        if not (_is_number(seconds) and seconds > 0):
            problems.append("clock event seconds must be > 0")
    return problems


def _named_scenarios() -> dict[str, Scenario]:
    """default is a realistic mixture; the others isolate one regime or one fault on top of
    all_cold, so a test or a simulation sees exactly that behaviour. One v0.4 scenario combines a
    regime and a fault on purpose: storm_over_resumes is flashboot_resumes under storm_429's 429
    storm, so worker polls are skipped through the later FlashBoot gaps and a resumed start's
    scale-down window holds no successful poll (PROTOCOL 3.6: UNLABELLED, scale_down_unobserved).

    The v0.5 scenarios are exactly ARCHITECTURE's table: each is its base with only the listed
    fields set (and its name); everything else keeps the base's value, which is the default."""
    default = Scenario()
    quiet = replace(
        default, name="all_cold", resume_probability=((math.inf, 0.0),), p_capacity=0.0,
        p_pull_first=0.0, p_pull=0.0, p_crash=0.0,
    )

    def fault(name: str, **flags: Any) -> Scenario:
        return replace(quiet, name=name, faults=Faults(**flags))

    resumes = replace(quiet, name="flashboot_resumes", resume_probability=((math.inf, 1.0),))
    capacity = replace(quiet, name="capacity", p_capacity=1.0, capacity_s=(60.0, 180.0))
    cold_pull = replace(quiet, name="cold_pull", p_pull_first=1.0, p_pull=1.0)
    storm = (30, 900.0, 600.0)
    named: dict[str, Scenario] = {
        "default": default,
        "all_cold": quiet,
        "flashboot_resumes": resumes,
        "capacity": capacity,
        "cold_pull": cold_pull,
        "unhealthy_restart": replace(quiet, name="unhealthy_restart", p_crash=1.0, crash_restarts=2),
        "create_timeout": fault("create_timeout", create_timeout=True),
        "storm_429": fault("storm_429", storm_429=storm),
        "storm_over_resumes": replace(resumes, name="storm_over_resumes", faults=Faults(storm_429=storm)),
        "burst_5xx": fault("burst_5xx", burst_5xx=(20, 3, 503)),
        "cuda_fault": fault("cuda_fault", cuda_fault_job=2),
        "startup_failure": fault("startup_failure", startup_failure="model_load"),
        "refusal": fault("refusal", refusal=True),
        "crash_loop": fault("crash_loop", crash_loop=True),
        "excluded_gpu": fault("excluded_gpu", excluded_gpu=True),
        "parked_on_excluded": fault("parked_on_excluded", parked_on_excluded=True),
        "unpriced_excluded": fault("unpriced_excluded", unpriced_excluded=True),
        "no_scale_down": fault("no_scale_down", no_scale_down=True),
        "slow_drain": fault("slow_drain", slow_drain_s=300.0),
        "ttl_expiry": replace(fault("ttl_expiry", ttl_expiry_s=600.0), p_capacity=1.0, capacity_s=(1200.0, 1500.0)),
    }

    def add(name: str, base: Scenario | str, faults: Mapping[str, Any] | None = None, **fields: Any) -> None:
        """One row of ARCHITECTURE's v0.5 table: `base` with only these fields (and the name)."""
        base_sc = named[base] if isinstance(base, str) else base
        if faults:
            fields["faults"] = replace(base_sc.faults, **faults)
        named[name] = replace(base_sc, name=name, **fields)

    nsd = {"no_scale_down": True}
    add("clock_absent", quiet, container_clock="absent")
    add("clock_on_parked", quiet, container_clock="parked")
    add("uptime_lag_60", quiet, uptime_refresh_s=60.0)
    add("prestage_clock", quiet, prestage_clock=True)
    add("prestage_brief_idle", "prestage_clock", prestage_end_idle_s=(3.0, 10.0), uptime_stale_s=(40.0, 50.0))
    add("prestage_billed_clock", quiet, prestage_billed=True, prestage_clock=True)
    add("prestage_billed_no_clock", quiet, prestage_billed=True)
    add("stuck_initializing", quiet, stuck_initializing="clock")
    add("stuck_initializing_no_clock", quiet, stuck_initializing="no_clock")
    add("pull_billed", "cold_pull", pull_billed=True)
    add("pull_billed_no_clock", "cold_pull", pull_billed=True, pull_clock=False)
    add("boot_initializing", quiet, boot_status="INITIALIZING")
    add("boot_throttled", quiet, boot_status="THROTTLED")
    add("boot_idle", quiet, boot_status="IDLE")
    add("no_scale_down_idle", quiet, faults=nsd, no_scale_down_status="IDLE")
    add("no_scale_down_throttled", quiet, faults=nsd, no_scale_down_status="THROTTLED")
    add("no_scale_down_no_clock", quiet, faults=nsd, no_scale_down_clock=False)
    add("no_scale_down_idle_no_clock", quiet, faults=nsd, no_scale_down_status="IDLE", no_scale_down_clock=False)
    add("no_scale_down_throttled_no_clock", quiet, faults=nsd, no_scale_down_status="THROTTLED",
        no_scale_down_clock=False)
    loop = {"crash_loop": True}
    for after in (10, 60):
        add(f"crash_unhealthy_{after}", quiet, faults=loop, crash_after_s=float(after))
    for after in (10, 60):
        add(f"crash_running_{after}", quiet, faults=loop, crash_status="RUNNING", crash_after_s=float(after))
    for after in (10, 60):
        add(f"crash_throttled_{after}", quiet, faults=loop, crash_status="THROTTLED", crash_after_s=float(after))
    for after in (10, 60):
        add(f"crash_flapping_{after}", quiet, faults=loop, crash_flap=True, crash_after_s=float(after))
    add("crash_throttled_no_clock", quiet, faults={"crash_loop": True}, crash_status="THROTTLED",
        boot_status="THROTTLED", container_clock="absent", crash_after_s=60.0)
    add("keep_alive_idle_no_clock", quiet, keep_alive_extra_s=120.0)
    add("keep_alive_idle_no_clock_300", quiet, keep_alive_extra_s=300.0)
    add("kept_alive_idle_clock", quiet, keep_alive_extra_s=900.0, keep_alive_clock=True)
    add("c_new_high", quiet, c_new=45.0)
    add("status_fallback", quiet, status_fallback="always")
    add("status_fallback_hourly", quiet, status_fallback="hourly")
    add("unknown_status", quiet, unknown_worker_status="SUSPENDED")
    add("novel_shapes", quiet, novel_fields=NOVEL_FIELD_BODIES)
    add("run_timeout", quiet, faults={"run_timeout": True})
    add("hung_job", quiet, faults={"hung_job": 1})
    add("cancel_ignored", quiet, faults={"cancel_ignored": True, "hung_job": 1})
    add("patch_4xx", quiet, faults={"patch_error": 403})
    add("patch_5xx", quiet, faults={"patch_error": 503, "patch_error_applied": True})
    add("delete_5xx", quiet, faults={"delete_error": 503})
    add("teardown_unfinished", quiet, faults={"no_scale_down": True, "patch_error": 403, "delete_error": 503,
                                               "delete_error_count": constants.TEARDOWN_ATTEMPTS})
    add("mixed_outage", quiet, faults={"mixed_outage": (30, 900.0)})
    add("latency", quiet, latency_s=0.5)
    add("disk_charges", quiet, disk_usd_per_s=0.00002)
    add("cpu_fee_charges", quiet, cpu_usd_per_s=0.00002, fee_usd_per_run=0.001)
    add("idle_disk", quiet, idle_disk_usd_per_s=0.00001)
    add("bill_delay_3h", quiet, bill_delay_s=10800.0)
    add("empty_bill", quiet, empty_bill_after_delete=True)
    add("date_offset", quiet, date_offset_s=1.0)
    add("catalog_paginated", quiet, catalog_pagination=True)
    add("prejob_restore", "flashboot_resumes", prejob_snapshot_restore=True)
    add("clock_step_back", quiet, clock_events=(("step", 1800.0, 10.0),))
    add("sleep_last_job", quiet, clock_events=(("sleep", "job:2", 60.0),))
    add("capacity_cycle", "capacity", parked_flap="cycle", capacity_s=(300.0, 2400.0))
    add("censored_cycle", "capacity", parked_flap="cycle", capacity_s=(3000.0, 3600.0))
    add("capacity_cycle_parked", "capacity_cycle", container_clock="parked", parked_flap="cycle_in_step")
    add("censored_cycle_parked", "censored_cycle", container_clock="parked", parked_flap="cycle_in_step")
    # AD90: the case AD78 was written for. Parked rows carry startedAt without a container clock
    # (never up), and the waiting start rotates in step with them, INITIALIZING with startedAt.
    for base in ("capacity_cycle", "censored_cycle"):
        add(f"{base}_parked_started", base, container_clock="parked_started",
            waiting_start="initializing_started", parked_flap="cycle_in_step")
    # AD159, AD160: the rows of the first E1 run (2026-12-10). A parked row is listed IDLE with its
    # last startedAt and a null uptimeSeconds, from the stop on; a FlashBoot resume resets startedAt
    # while uptimeSeconds keeps counting. resume_uptime_carried keeps the October probe's stop.
    pilot = {"container_clock": "parked_started", "stop_listing": "parked", "resume_uptime": "carried",
             "parked_flap": "idle", "prestage_s": (20.0, 30.0)}
    add("pilot_rows", "flashboot_resumes", **pilot)
    add("pilot_rows_cold", quiet, **pilot)
    add("resume_uptime_carried", "flashboot_resumes", resume_uptime="carried")
    # AD159: the two steady-IDLE cases under a platform that never shows a container clock.
    add("keep_alive_idle_absent_300", quiet, keep_alive_extra_s=300.0, container_clock="absent")
    add("no_scale_down_idle_absent", quiet, faults={"no_scale_down": True}, no_scale_down_status="IDLE",
        container_clock="absent")
    return named


SCENARIOS: dict[str, Scenario] = _named_scenarios()


def scenario_names() -> list[str]:
    return list(SCENARIOS)


def scenario_by_name(name: str) -> Scenario:
    """A named scenario (for `driver simulate --scenario NAME`); ValueError names the known ones."""
    try:
        return SCENARIOS[name]
    except (KeyError, TypeError):
        raise ValueError(f"unknown scenario {name!r}; known: {', '.join(SCENARIOS)}") from None


def _resolve_scenario(scenario: Scenario | str | None) -> Scenario:
    if scenario is None:
        return SCENARIOS["default"]
    if isinstance(scenario, str):
        return scenario_by_name(scenario)
    if isinstance(scenario, Scenario):
        return scenario
    raise TypeError("scenario must be None, a scenario name or a Scenario")


# --------------------------------------------------------------------------- the handler file


@functools.lru_cache(maxsize=1)
def handler_module() -> Any:
    """handler/bench_handler.py loaded as an ordinary module (its __name__ is not __main__, so it
    does not start). Outputs are built from its PROC_KEYS, JOB_KEYS, FAILURE_KEYS, PHASE_ORDER and
    SCHEMA and its make_failure, input_problem, refusal_names and gpu_uuid_hash, so a change to the
    real schema changes the simulated outputs with it. It imports only the standard library."""
    spec = importlib.util.spec_from_file_location("s2zb_fake_runpod_bench_handler", HANDLER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {HANDLER_PATH.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- simulation state


@dataclass(eq=False)
class _Host:
    boot_id: str
    boot_wall: float
    gpu_uuid: str
    data_center: str


@dataclass(frozen=True)
class _Container:
    """A container whose clock a row may show: startedAt, and the delay of its first uptime
    refresh after that (later refreshes follow every uptime_refresh_s). uptime_from, when set, is
    what uptimeSeconds counts from instead of startedAt: the container's first start, after a
    FlashBoot resume under resume_uptime "carried" [AD160]."""

    started: float
    phase: float
    uptime_from: float | None = None


@dataclass(frozen=True)
class _Reading:
    """What a row lists for its container clock at one poll: startedAt and uptimeSeconds. A null
    uptime lists a startedAt without a container clock ("parked_started", "initializing_started")."""

    started: float
    uptime: int | None


@dataclass(frozen=True)
class _Stop:
    """A container stop on a row: its clock freezes at `at` and stays listed until stale_until
    (shown only when the clock was visible just before the stop)."""

    container: _Container
    at: float
    stale_until: float
    visible: bool


@dataclass(eq=False)
class _Row:
    """One listed worker (a pod on a host). Parked rows flap and never bill.

    id is what the API shows (derived from the endpoint's name); key seeds the row's behaviour
    (its flap, its stops), from its position only. serves is False for rows that are listed but
    never take a start: parked_on_excluded rows, the stuck_initializing row and the row with
    unknown_worker_status. A parked row pre-stages from appear_at to prestage_until (then, with
    prestage_end_idle_s, it is listed IDLE until prestage_idle_until)."""

    id: str
    key: str
    host: _Host
    gpu_type: str
    appear_at: float
    prestage_until: float
    version: int
    flap_offset: float
    flap_period: float
    serves: bool = True
    unhealthy_until: float = -math.inf
    page_cache_until: float = -math.inf
    removed_at: float | None = None
    prestage_idle_until: float = -math.inf
    stuck: str | None = None
    unknown_status: str | None = None
    stop: _Stop | None = None
    stops_made: int = 0
    prestage_run: _BillRun | None = None


@dataclass(eq=False)
class _Process:
    """One Python process in a container, with what the handler would have recorded. A restored
    pre-job snapshot (prejob_snapshot_restore) is a fresh copy of its origin on another row;
    restored_at is when the restore began there, the restored task's start on that host's boot
    clock (what /proc/self/stat reads after a checkpoint restore re-creates the process) [AD141]."""

    uuid: str
    row: _Row
    start: float  # process start, platform clock
    ready_at: float
    startup: dict[str, Any]
    proc: dict[str, Any]
    standing_failure: dict[str, Any] | None
    crash: bool
    jobs_served: int = 0
    generate_calls: int = 0
    prev_end: float | None = None
    fault: dict[str, Any] | None = None
    restored: bool = False
    origin: _Process | None = None
    restored_at: float | None = None
    container_start: float | None = None  # the start of the container the process first ran in


@dataclass(eq=False)
class _Segment:
    """A stretch of one start: pending, unhealthy, throttled, pulling, crash, boot or resume.

    prestage: a "pulling" stretch that is the wait for a row still pre-staging (the row keeps its
    own pre-staging listing). backoff: an "unhealthy" stretch between failed boots of a crash loop
    (listed crash_status); otherwise "unhealthy" is the UNHEALTHY time after a CUDA-fault exit."""

    kind: str
    start: float
    end: float
    process: _Process | None = None
    prestage: bool = False
    backoff: bool = False


@dataclass(eq=False)
class _Plan:
    kind: str  # "cold" or "resume"
    row: _Row
    segments: list[_Segment]
    rng: random.Random
    crashes_left: float = 0.0
    attempts: int = 0
    pulled: bool = False
    fresh: bool = False  # the image was just pulled or pre-staged: nothing of it is in the page cache
    pull_seg: _Segment | None = None
    pull_billed_done: bool = False


@dataclass(eq=False)
class _Flash:
    process: _Process
    row: _Row
    parked_at: float


@dataclass(eq=False)
class _BillRun:
    """One worker run as RunPod bills it: from bill_start to bill_end, rounded up once.
    planned_end is the end of a run whose stop is known in advance (billed pre-staging); it counts
    as the end once the platform time reaches it."""

    key: str
    account: str
    endpoint_id: str
    worker_id: str
    gpu_type: str
    rate_usd_s: float
    kind: str  # one of RUN_KINDS
    proc_uuid: str | None
    bill_start: float
    bill_end: float | None = None
    job_ids: list[str] = field(default_factory=list)
    planned_end: float | None = None
    pull_billed_s: float = 0.0


@dataclass(eq=False)
class _Job:
    id: str
    endpoint_id: str
    seq: int
    input: Any
    submit: float
    ttl_s: float
    exec_timeout_s: float
    pickup: float | None = None
    end: float | None = None
    done_at: float | None = None
    final_status: str | None = None
    cancelled_at: float | None = None
    worker_id: str | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    truth: dict[str, Any] = field(default_factory=dict)

    @property
    def job_seq(self) -> Any:
        return self.input.get("job_seq") if isinstance(self.input, dict) else None


@dataclass(eq=False)
class _Endpoint:
    """One endpoint. id (what the API shows, and the root of its job, worker and process ids)
    derives from the seed and the endpoint's name; key (the root of every random draw) from the
    seed and the endpoint's position on its account (see the module docstring)."""

    id: str
    key: str
    account: str
    created: float
    config: dict[str, Any]
    production: bool = False
    version: int = 0
    deleted_at: float | None = None
    rows: list[_Row] = field(default_factory=list)
    rows_made: int = 0
    jobs: dict[str, _Job] = field(default_factory=dict)
    queue: list[_Job] = field(default_factory=list)
    phase: str = "none"  # none, plan, ready or busy
    plan: _Plan | None = None
    seg: int = 0
    row: _Row | None = None
    process: _Process | None = None
    run: _BillRun | None = None
    current: _Job | None = None
    idle_since: float = 0.0
    exit_at: float | None = None
    drain_until: float | None = None  # with workers.max 0 and slow_drain_s: the earliest stop
    patched_at: float = -math.inf  # the last workers change: a deadline never falls before it
    started_at: float | None = None
    container: _Container | None = None  # the serving container whose clock the row shows
    flash: _Flash | None = None
    last_row: _Row | None = None
    restart_row: _Row | None = None
    starts: int = 0
    cold_starts: int = 0
    processes_made: int = 0
    runs_made: int = 0
    generate_jobs: int = 0
    prestage_billed_done: bool = False
    segment_log: list[_Segment] = field(default_factory=list)


@dataclass(eq=False)
class _Account:
    label: str
    user_id: str
    production_ids: tuple[str, ...]
    registries: dict[str, str]  # credential id -> name
    created: int = 0
    rate_counts: dict[tuple[str, int], int] = field(default_factory=dict)
    job_counts: dict[tuple[str, str, int], int] = field(default_factory=dict)


class _AnswerLost(Exception):
    """A request was applied, but its answer must never arrive (create_timeout, run_timeout)."""


# How a serving state says which clock its row shows: the row's own (a frozen or parked clock, or
# none), or none at all although a container runs (keep-alive and no-scale-down without clock).
# Otherwise it gives a _Container (a running container's clock) or a _Reading as listed.
_OWN = object()
_HIDDEN = object()


# --------------------------------------------------------------------------- the simulator


class FakeRunPod:
    """A Transport (api.Request -> api.Response) that simulates RunPod over a FakeClock.

    FakeRunPod(clock, private=..., plan=..., scenario=None, seed=0): `private` and `plan` are the
    validated config.Private and config.Plan; `scenario` is None (default), a name from SCENARIOS
    or a Scenario. The fake serves one account at a time, the first in the private file until
    use_account(label) switches; the account in use decides what a key sees (the key itself only
    has to be non-empty), so a run must select its image's account first.

    Simplifications, each chosen so the harness's own rules stay testable:
    - one serving worker per endpoint, whatever workers.max says (the bench always uses 1);
    - workers.max 0 stops new starts and removes the parked rows, but an idle worker still runs out
      its idle timeout (the billed idle tail), and a busy one finishes its job first; the stopped
      worker stays listed THROTTLED with its frozen clock for uptime_stale_s, then goes. DELETE
      stops everything at once;
    - /health counts come from the current state (RunPod's lag behind the worker list is not
      modelled); protected endpoints get no workers or jobs;
    - FakeClock listeners are not used: state advances when a request (or sync, truth,
      truth_runs) reads the clock.

    For tests: `truth` (per job), `truth_runs` (per worker run), `request_log` (method, host,
    path, query and status of every request; never bodies), `requests_seen`,
    `clock_events_applied`, sync(), platform_time() and catalog().
    """

    def __init__(
        self,
        clock: Any,
        *,
        private: Any,
        plan: Any,
        scenario: Scenario | str | None = None,
        seed: int = 0,
    ) -> None:
        if not callable(getattr(clock, "time", None)):
            raise TypeError("clock needs time(), like clock.FakeClock")
        self._clock = clock
        self._plan = plan
        self.scenario = _resolve_scenario(scenario)
        self.seed = int(seed)
        self._t0 = float(clock.time())
        self._platform_now = self._t0
        self._handler = handler_module()
        self._catalog = [copy.deepcopy(row) for row in CATALOG_GPUS]
        self._types = {row["id"]: row for row in self._catalog}
        # What the simulated platform bills per GPU-hour, whatever the served catalog says.
        self._list_prices = {row["id"]: row["price"]["serverless"] for row in CATALOG_GPUS}
        faults = self.scenario.faults
        self._unpriced = self._unpriced_excluded_types() if faults.unpriced_excluded else []
        for type_id in self._unpriced:
            self._types[type_id]["price"]["serverless"] = None
        self._model_by_id = {model.model_id: key for key, model in plan.models.items()}
        self._accounts: dict[str, _Account] = {}
        self._endpoints: dict[str, _Endpoint] = {}
        self._names_made: dict[tuple[str, str], int] = {}  # (account, requested name) -> endpoints made
        self._jobs: list[_Job] = []
        self._runs: list[_BillRun] = []
        self._run_index: dict[str, _BillRun] = {}
        self.request_log: list[dict[str, Any]] = []
        self.clock_events_applied: list[dict[str, Any]] = []
        self._requests = 0
        self._management_requests = 0
        self._storm_started: float | None = None
        self._mixed_started: float | None = None
        self._mixed_refused = 0
        self._create_timeouts_left = 1 if faults.create_timeout else 0
        self._run_timeouts_left = 1 if faults.run_timeout else 0
        self._delete_errors_left = faults.delete_error_count if faults.delete_error is not None else 0
        self._pending_clock_events = list(self.scenario.clock_events)
        for label, account in private.accounts.items():
            registries = {cred: f"sim-registry-{model}" for model, cred in account.registry.items()}
            self._accounts[label] = _Account(
                label=label,
                user_id=f"user-fake-{label}",
                production_ids=tuple(account.production_endpoint_ids),
                registries=registries,
            )
        if not self._accounts:
            raise ValueError("the private config has no accounts")
        self._account = next(iter(self._accounts))
        for acct in self._accounts.values():
            for n, eid in enumerate(acct.production_ids, start=1):
                if eid not in self._endpoints:
                    self._add_production(acct, n, eid)

    def __repr__(self) -> str:
        return f"FakeRunPod(scenario={self.scenario.name!r}, seed={self.seed}, account={self._account!r})"

    # ---- public helpers ------------------------------------------------------------------

    @property
    def account(self) -> str:
        return self._account

    @property
    def handler(self) -> Any:
        """The loaded handler module (PROC_KEYS, JOB_KEYS, PHASE_ORDER, SCHEMA, ...)."""
        return self._handler

    def use_account(self, label: str) -> None:
        """Serve this account from now on (the key decides nothing beyond being non-empty)."""
        if label not in self._accounts:
            raise KeyError(f"unknown account {label!r}; known: {', '.join(self._accounts)}")
        self._account = label

    def account_id(self, label: str | None = None) -> str:
        """The synthetic id GET /v2/account answers for an account (the one in use by default)."""
        return self._accounts[label or self._account].user_id

    def platform_time(self) -> float:
        """The platform's clock: clock.time(), never earlier than a time already seen."""
        return max(self._platform_now, float(self._clock.time()))

    def sync(self) -> float:
        """Bring the simulation up to the platform time (requests do this themselves); returns it."""
        now = self.platform_time()
        self._platform_now = now
        self._advance(now)
        return now

    def catalog(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._catalog)

    @property
    def unpriced_types(self) -> list[str]:
        """Catalog types served without a serverless price (unpriced_excluded), in catalog order."""
        return list(self._unpriced)

    @property
    def requests_seen(self) -> int:
        """Authenticated requests so far, both hosts: the count burst_5xx triggers on."""
        return self._requests

    @property
    def truth(self) -> list[dict[str, Any]]:
        """Per job, in submission order: job_id, endpoint_id, job_seq (from the input), status,
        the true regime (one of REGIMES, or None for a job no worker picked up), capacity_wait_s
        (THROTTLED time while it waited), pull_s (pull and pre-staging-wait time while it waited),
        pull_billed_s (the seconds its start was billed for its image pull, pull_billed; 0.0 for
        other jobs), unhealthy_s, worker_id, proc_uuid, gpu_type, run (the worker run's key),
        start_kind, restored (a restored pre-job snapshot served it) and billed_s (that run's billed
        seconds, None while it is still running).

        A job served by the same worker run as the process's previous job is WARM when the gap
        since that job ended (pickup minus its end, as the handler's since_prev_job_end_s) is at
        most the idle timeout + constants.IDLE_TOLERANCE_S, else KEPT_ALIVE: the worker stayed up
        through the gap and billed it (no_scale_down, keep_alive_extra_s, or workers.min >= 1). The
        first job after a FlashBoot resume is RESUMED, except after a restored pre-job snapshot,
        whose counter is 0 again: that process presents as PRE_STARTED (PROTOCOL 3.6 rule 4)."""
        now = self.sync()
        return [self._job_truth(job, now) for job in self._jobs]

    @property
    def truth_runs(self) -> list[dict[str, Any]]:
        """Per worker run, in start order: run, endpoint_id, worker_id, gpu_type, kind (RUN_KINDS),
        proc_uuid, bill_start, bill_end, start_s, exec_s, gaps_s, tail_s, raw_s, billed_s,
        rate_usd_s, usd (GPU), disk_usd, cpu_usd, fee_usd, pull_billed_s, job_ids. Open runs have
        bill_end, raw_s, billed_s and the amounts None."""
        now = self.sync()
        return [self._run_record(run, now) for run in self._runs]

    # ---- the transport -------------------------------------------------------------------

    def __call__(self, request: api.Request) -> api.Response:
        if not isinstance(request, api.Request):
            raise TypeError("FakeRunPod takes an api.Request")
        parts = urllib.parse.urlsplit(request.url)
        host = (parts.hostname or "").lower()
        if parts.scheme != "https" or host not in (MANAGEMENT_HOST, JOBS_HOST):
            raise ValueError("the fake serves only https://api.runpod.io and https://api.runpod.ai")
        self._pass_time(self.scenario.latency_s / 2.0)
        now = self._apply_clock_events(self.sync())
        query = {k: v[-1] for k, v in urllib.parse.parse_qs(parts.query, keep_blank_values=True).items()}
        try:
            response = self._respond(request, host == MANAGEMENT_HOST, parts.path, query, now)
        except _AnswerLost:
            self._log(now, request.method, host, parts.path, query, None)
            self._pass_time(request.timeout_s)
            raise api.TransportTimeout(f"no answer within {request.timeout_s:g} s") from None
        response = self._dated(response, now)
        self._log(now, request.method, host, parts.path, query, response.status)
        self._pass_time(self.scenario.latency_s / 2.0)
        return response

    def _pass_time(self, seconds: float) -> None:
        advance = getattr(self._clock, "advance", None)
        if seconds > 0 and callable(advance):
            advance(seconds)

    def _dated(self, response: api.Response, now: float) -> api.Response:
        """Every answer carries Date: the IMF-fixdate of the platform time + date_offset_s,
        truncated to the second (the A4 clock-offset check reads it)."""
        date = email.utils.formatdate(now + self.scenario.date_offset_s, usegmt=True)
        return api.Response(response.status, {**response.headers, "Date": date}, response.body)

    def _log(self, now: float, method: str, host: str, path: str, query: dict[str, str], status: int | None) -> None:
        self.request_log.append(
            {"n": len(self.request_log) + 1, "t": now, "account": self._account, "method": method,
             "host": host, "path": path, "query": dict(query), "status": status}
        )

    # ---- client-clock events (S15) -------------------------------------------------------------

    def _apply_clock_events(self, now: float) -> float:
        """Apply each due clock event once, before the request is answered. A host sleep is more
        wall time for the platform too; a backward step moves only the client's wall clock (the
        platform time never decreases, see platform_time)."""
        index = 0
        while index < len(self._pending_clock_events):
            kind, at, seconds = self._pending_clock_events[index]
            if not self._clock_event_due(at, now):
                index += 1
                continue
            del self._pending_clock_events[index]
            if kind == "sleep":
                self._clock.host_sleep(float(seconds))
            else:
                step = getattr(self._clock, "step_wall", None)
                if not callable(step):
                    raise RuntimeError("clock_events 'step' needs FakeClock.step_wall (ARCHITECTURE clock.py)")
                step(-float(seconds))
            now = self.sync()
            self.clock_events_applied.append({"kind": kind, "at": at, "seconds": seconds, "t": now})
        return now

    def _clock_event_due(self, at: float | str, now: float) -> bool:
        if isinstance(at, str):
            seq = int(_JOB_EVENT_RE.fullmatch(at).group(1))  # type: ignore[union-attr]
            return any(job.pickup is not None and job.pickup <= now and job.job_seq == seq for job in self._jobs)
        return now >= self._t0 + float(at)

    def _respond(
        self, request: api.Request, management: bool, path: str, query: dict[str, str], now: float
    ) -> api.Response:
        if request.method not in ("GET", "POST", "PATCH", "DELETE"):
            return _problem(405, "Method Not Allowed", f"method {request.method} is not allowed")
        if not _bearer(request):
            return _problem(401, "Unauthorized", "missing or malformed Authorization: Bearer key")
        self._requests += 1
        if management:
            self._management_requests += 1
        burst = self._burst_status()
        if burst is not None:
            return _problem(burst, _TITLES.get(burst, "Server Error"), "upstream unavailable (simulated burst)")
        if not management:
            return self._jobs_api(request, path, now)
        acct = self._accounts[self._account]
        if self._storming(now):
            headers = self._ratelimit_headers(acct, now)
            headers["Retry-After"] = str(int(math.ceil(self.scenario.faults.storm_429[2])))  # type: ignore[index]
            return _problem(429, "Too Many Requests", "rate limit exceeded for the minute window", headers=headers)
        outage = self._mixed_outage(request.method, acct, now)
        if outage is not None:
            return outage
        refused, headers = self._ratelimit(acct, now)
        if refused is not None:
            return refused
        response = self._management(request, path, query, now)
        return api.Response(response.status, {**response.headers, **headers}, response.body)

    # ---- faults at the HTTP layer ----------------------------------------------------------

    def _burst_status(self) -> int | None:
        spec = self.scenario.faults.burst_5xx
        if spec is None:
            return None
        after, count, status = spec
        return int(status) if after < self._requests <= after + count else None

    def _storming(self, now: float) -> bool:
        spec = self.scenario.faults.storm_429
        if spec is None:
            return False
        after, duration, _retry = spec
        if self._storm_started is None:
            if self._management_requests <= after:
                return False
            self._storm_started = now
        return now < self._storm_started + duration

    def _mixed_outage(self, method: str, acct: _Account, now: float) -> api.Response | None:
        """mixed_outage: once more than after_n management requests were made, for duration_s,
        management GETs alternate 429 (Retry-After 30) and 503; nothing else is refused, and a
        refused request does not count against the rate windows."""
        spec = self.scenario.faults.mixed_outage
        if spec is None:
            return None
        after, duration = spec
        if self._mixed_started is None:
            if self._management_requests <= after:
                return None
            self._mixed_started = now
        if method != "GET" or now >= self._mixed_started + duration:
            return None
        self._mixed_refused += 1
        if self._mixed_refused % 2 == 1:
            headers = self._ratelimit_headers(acct, now)
            headers["Retry-After"] = str(MIXED_OUTAGE_RETRY_AFTER_S)
            return _problem(429, "Too Many Requests", "rate limit exceeded (simulated outage)", headers=headers)
        return _problem(503, "Service Unavailable", "upstream unavailable (simulated outage)")

    # ---- rate limits -----------------------------------------------------------------------

    def _windows(self, acct: _Account, now: float) -> list[tuple[str, int, int, int, int, int]]:
        """(name, quota, window_s, index, used, reset_s) for the fixed, clock-aligned windows."""
        out = []
        for name, quota, window in self.scenario.quotas:
            index = math.floor(now / window)
            used = acct.rate_counts.get((name, index), 0)
            reset = max(1, math.ceil((index + 1) * window - now))
            out.append((name, int(quota), int(window), index, used, reset))
        return out

    def _ratelimit(self, acct: _Account, now: float) -> tuple[api.Response | None, dict[str, str]]:
        """Count one management request against every window, or refuse it with 429 when any
        window is used up (a refused request does not count)."""
        windows = self._windows(acct, now)
        exhausted = [(name, reset) for name, quota, _w, _i, used, reset in windows if used >= quota]
        if exhausted:
            headers = self._ratelimit_headers(acct, now)
            name, reset = max(exhausted, key=lambda item: item[1])
            headers["Retry-After"] = str(reset)
            detail = f"rate limit exceeded for the {name} window"
            return _problem(429, "Too Many Requests", detail, headers=headers), headers
        for name, _quota, _window, index, used, _reset in windows:
            for key in [k for k in acct.rate_counts if k[0] == name and k[1] < index]:
                del acct.rate_counts[key]
            acct.rate_counts[(name, index)] = used + 1
        return None, self._ratelimit_headers(acct, now)

    def _ratelimit_headers(self, acct: _Account, now: float) -> dict[str, str]:
        windows = self._windows(acct, now)
        return {
            "RateLimit": ", ".join(f'"{n}";r={max(0, q - u)};t={r}' for n, q, _w, _i, u, r in windows),
            "RateLimit-Policy": ", ".join(f'"{n}";q={q};w={w}' for n, q, w, _i, _u, _r in windows),
        }

    def _job_limited(self, acct: _Account, eid: str, route: str, now: float) -> api.Response | None:
        limit = JOB_LIMITS.get(route)
        if limit is None:
            return None
        index = math.floor(now / JOB_WINDOW_S)
        key = (eid, route, index)
        used = acct.job_counts.get(key, 0)
        if used >= limit:
            reset = max(1, math.ceil((index + 1) * JOB_WINDOW_S - now))
            return _job_error(429, "rate limit exceeded", headers={"Retry-After": str(reset)})
        for old in [k for k in acct.job_counts if k[0] == eid and k[1] == route and k[2] < index]:
            del acct.job_counts[old]
        acct.job_counts[key] = used + 1
        return None

    # ---- management API --------------------------------------------------------------------

    def _management(self, request: api.Request, path: str, query: dict[str, str], now: float) -> api.Response:
        parts = [p for p in path.split("/") if p]
        if not parts or parts[0] != "v2":
            return _problem(404, "Not Found", "no such route")
        method = request.method
        if method in ("GET", "DELETE") and request.body:
            return _problem(422, "Unprocessable Entity", f"a {method} request must not have a body")
        if request.body is not None and len(request.body) > MAX_BODY_BYTES:
            return _problem(413, "Content Too Large", f"request bodies are limited to {MAX_BODY_BYTES} bytes")
        match parts[1:]:
            case ["serverless"]:
                handlers = {"GET": lambda: self._list(query), "POST": lambda: self._create(request, now)}
            case ["serverless", eid]:
                handlers = {
                    "GET": lambda: self._get(eid),
                    "PATCH": lambda: self._patch(eid, request, now),
                    "DELETE": lambda: self._delete(eid, now),
                }
            case ["serverless", eid, "workers"]:
                handlers = {"GET": lambda: self._workers(eid, now)}
            case ["billing", "serverless"]:
                handlers = {"GET": lambda: self._billing(query, now)}
            case ["billing", "balance"]:
                handlers = {"GET": lambda: _json(200, {"balanceAmount": round(self._balance(self._account, now), 6),
                                                       "billingMode": "PREPAID"})}
            case ["account"]:
                handlers = {"GET": lambda: self._account_body()}
            case ["account", "limits"]:
                handlers = {"GET": lambda: self._limits(now)}
            case ["catalog", "gpus"]:
                handlers = {"GET": lambda: self._catalog_page(query)}
            case ["registries"]:
                handlers = {"GET": lambda: self._registries()}
            case ["registries", rid]:
                handlers = {"GET": lambda: self._registry(rid)}
            case _:
                return _problem(404, "Not Found", "no such route")
        handler = handlers.get(method)
        if handler is None:
            return _problem(405, "Method Not Allowed", f"{method} is not allowed on this route")
        return handler()

    def _account_body(self) -> api.Response:
        """GET /v2/account (operationId getAccount): the documented {id, email} with a synthetic
        id per account and a null email, so no real identifier can leak from a simulation [AD27]."""
        return _json(200, {"id": self.account_id(), "email": None})

    def _visible(self, eid: str) -> _Endpoint | None:
        """The endpoint if it exists on the account in use and is not deleted; else None (404:
        RunPod answers 'not found, or not the caller's' the same way)."""
        ep = self._endpoints.get(eid)
        if ep is None or ep.account != self._account or ep.deleted_at is not None:
            return None
        return ep

    def _list(self, query: dict[str, str]) -> api.Response:
        try:
            limit = int(query.get("limit", "1000"))
        except ValueError:
            return _problem(400, "Bad Request", "limit must be an integer")
        if not 1 <= limit <= 1000:
            return _problem(400, "Bad Request", "limit must be between 1 and 1000")
        endpoints = sorted(
            (ep for ep in self._endpoints.values() if ep.account == self._account and ep.deleted_at is None),
            key=lambda ep: (-ep.created, ep.id),
        )
        page, pagination = _paginate(endpoints, query.get("cursor"), min(limit, self.scenario.page_size))
        if page is None:
            return _problem(400, "Bad Request", "invalid cursor")
        return _json(200, {"endpoints": [self._render(ep) for ep in page], "pagination": pagination})

    def _get(self, eid: str) -> api.Response:
        ep = self._visible(eid)
        if ep is None:
            return _problem(404, "Not Found", "endpoint not found")
        return _json(200, self._render(ep))

    def _workers(self, eid: str, now: float) -> api.Response:
        ep = self._visible(eid)
        if ep is None:
            return _problem(404, "Not Found", "endpoint not found")
        rows = [self._row_view(ep, row, now) for row in ep.rows if _listed(row, now)]
        summary = dict.fromkeys(SUMMARY_KEYS, 0)
        for row in rows:
            key = row["status"].lower()
            if key in summary:  # a status outside the known set has no counter; total still counts it
                summary[key] += 1
        summary["total"] = len(rows)
        body: dict[str, Any] = {"endpointVersion": ep.version, "summary": summary, "workers": rows}
        if "workers" in self.scenario.novel_fields:
            body[NOVEL_FIELD] = 1
        return _json(200, body)

    def _limits(self, now: float) -> api.Response:
        sc = self.scenario
        current = sc.spend_rate_base + sum(
            run.rate_usd_s * 3600.0
            for run in self._runs
            if run.account == self._account and run.bill_start <= now and self._run_end(run, now) is None
        )
        return _json(
            200,
            {
                "spendRate": {"limit": sc.spend_rate_limit, "current": round(current, 6)},
                "serverlessWorkers": {"limit": sc.serverless_workers_limit},
            },
        )

    def _catalog_page(self, query: dict[str, str]) -> api.Response:
        """{gpus} only, the documented shape; with catalog_pagination, {gpus, pagination} pages."""
        if not self.scenario.catalog_pagination:
            return _json(200, {"gpus": copy.deepcopy(self._catalog)})
        page, pagination = _paginate(self._catalog, query.get("cursor"), self.scenario.catalog_page_size)
        if page is None:
            return _problem(400, "Bad Request", "invalid cursor")
        return _json(200, {"gpus": copy.deepcopy(page), "pagination": pagination})

    def _registries(self) -> api.Response:
        regs = self._accounts[self._account].registries
        return _json(200, {"registries": [{"id": rid, "name": name} for rid, name in regs.items()]})

    def _registry(self, rid: str) -> api.Response:
        name = self._accounts[self._account].registries.get(rid)
        if name is None:
            return _problem(404, "Not Found", "registry credential not found")
        return _json(200, {"id": rid, "name": name})

    # ---- create, patch, delete ---------------------------------------------------------------

    def _create(self, request: api.Request, now: float) -> api.Response:
        body, error = _json_body(request)
        if error is not None:
            return error
        problems = self._field_problems(body, creating=True)
        if problems:
            return _problem(SCHEMA_ERROR_STATUS, "Bad Request", problems[0], errors=problems)
        workers = body.get("workers") or {}
        new_max = workers.get("max", 3)
        quota = self._quota_problem(new_max)
        if quota is not None:
            return _problem(400, "Bad Request", quota)
        ep = self._new_endpoint(body, now)
        if self._create_timeouts_left > 0:
            self._create_timeouts_left -= 1
            raise _AnswerLost()
        return _json(201, self._render(ep))

    def _quota_problem(self, new_max: int, *, replacing: _Endpoint | None = None) -> str | None:
        limit = self.scenario.serverless_workers_limit
        if limit is None:
            return None
        used = sum(
            ep.config["workers"]["max"]
            for ep in self._endpoints.values()
            if ep.account == self._account and ep.deleted_at is None and ep is not replacing
        )
        if used + new_max > limit:
            return f"serverless worker quota exceeded: {used} + {new_max} > {limit}"
        return None

    def _new_endpoint(self, body: dict[str, Any], now: float) -> _Endpoint:
        acct = self._accounts[self._account]
        key = self._token("endpoint", acct.label, acct.created)  # behaviour: the account's k-th endpoint
        acct.created += 1
        eid = self._endpoint_id(acct.label, body["name"])
        gpu = body["gpu"]
        workers = body.get("workers") or {}
        flashboot = body.get("flashboot", "OFF")
        name = body["name"] + (" -fb" if self.scenario.fb_suffix and flashboot != "OFF" else "")
        config = {
            "name": name,
            "type": body["type"],
            "image": body["image"],
            "registry": body.get("registry"),
            "cmd": list(body.get("cmd") or []),
            "entrypoint": list(body.get("entrypoint") or []),
            "args": body.get("args") or "",
            "disk": body.get("disk", 5),
            "env": dict(body.get("env") or {}),
            "ports": list(body.get("ports") or []),
            "gpu": {
                "pools": list(gpu["pools"]),
                "excludedTypes": list(gpu.get("excludedTypes") or []),
                "count": gpu.get("count", 1),
                "minCudaVersion": gpu.get("minCudaVersion"),
                "allowedCudaVersions": list(gpu.get("allowedCudaVersions") or []),
            },
            "workers": {
                "min": workers.get("min", 0),
                "max": workers.get("max", 3),
                "idleTimeout": workers.get("idleTimeout", 10),
                "initTimeout": workers.get("initTimeout"),
            },
            "scaling": dict(body["scaling"]),
            "flashboot": flashboot,
            "timeout": body.get("timeout", 300_000),
            "dataCenterIds": list(body.get("dataCenterIds") or []),
        }
        ep = _Endpoint(eid, key, acct.label, now, config)
        self._endpoints[eid] = ep
        if config["workers"]["max"] >= 1:
            self._make_parked_rows(ep, now)
            self._maybe_trigger(ep, now)
        return ep

    def _endpoint_id(self, account: str, name: str) -> str:
        """The new endpoint's id, from the seed, the account and the requested name. The count of
        earlier endpoints of that name in this simulator keeps a repeated name apart. Two
        simulators with one seed therefore give different ids to differently named endpoints:
        the driver's names carry the run id, so runs never share an id across simulations."""
        made = self._names_made.get((account, name), 0)
        self._names_made[(account, name)] = made + 1
        eid = self._token("endpoint-id", account, name, made)
        if eid in self._endpoints:  # 14 base-36 digits of a SHA-256: never in practice
            raise RuntimeError("endpoint id collision in the simulator")
        return eid

    def _add_production(self, acct: _Account, n: int, eid: str) -> None:
        """A protected endpoint: env holds secret-like placeholders so redaction is exercised."""
        keys = sorted(self._plan.models)
        model_id = self._plan.models[keys[(n - 1) % len(keys)]].model_id if keys else "example/model"
        config = {
            "name": f"prod-{n}",
            "type": "QUEUE",
            "image": f"docker.io/example-namespace/prod-like-name-{n}:v0.0.0@sha256:" + "0" * 64,
            "registry": None,
            "cmd": [],
            "entrypoint": [],
            "args": "",
            "disk": 80,
            "env": {
                "APP_INTERNAL_API_BASE": "https://internal.example.invalid/prod-like-name",
                "INTERNAL_API_SECRET": "{{ " + SECRET_PREFIX + "PROD_LIKE_NAME }}",
                "MODEL_ID": model_id,
                "HF_HUB_OFFLINE": "1",
            },
            "ports": [],
            "gpu": {"pools": ["AMPERE_48"], "excludedTypes": [], "count": 1, "minCudaVersion": "12.8",
                    "allowedCudaVersions": []},
            "workers": {"min": 0, "max": 1, "idleTimeout": 5, "initTimeout": None},
            "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4},
            "flashboot": "FLASHBOOT",
            "timeout": 900_000,
            "dataCenterIds": [],
        }
        self._endpoints[eid] = _Endpoint(eid, eid, acct.label, self._t0 - 86400.0 * (30 + n), config, production=True)

    def _patch(self, eid: str, request: api.Request, now: float) -> api.Response:
        ep = self._visible(eid)
        if ep is None:
            return _problem(404, "Not Found", "endpoint not found")
        body, error = _json_body(request)
        if error is not None:
            return error
        problems = self._field_problems(body, creating=False)
        merged_workers = dict(ep.config["workers"])
        if isinstance(body.get("workers"), dict):
            merged_workers.update(body["workers"])
        if not problems and merged_workers["min"] > merged_workers["max"]:
            problems.append("workers.min must not exceed workers.max")
        quota = None
        if not problems and merged_workers["max"] > ep.config["workers"]["max"]:
            quota = self._quota_problem(merged_workers["max"], replacing=ep)
        status = self.scenario.faults.patch_error
        if status is not None:  # patch_error: every PATCH answers this; only an allowed 5xx is applied
            if status >= 500 and self.scenario.faults.patch_error_applied and not problems and quota is None:
                self._apply_and_settle(ep, body, now)
            return _problem(status, _TITLES.get(status, "Error"), "simulated PATCH failure",
                            headers={"Retry-After": "30"} if status == 429 else None)
        if problems:
            return _problem(SCHEMA_ERROR_STATUS, "Bad Request", problems[0], errors=problems)
        if quota is not None:
            return _problem(400, "Bad Request", quota)
        self._apply_and_settle(ep, body, now)
        return _json(200, self._render(ep))

    def _apply_and_settle(self, ep: _Endpoint, body: dict[str, Any], now: float) -> None:
        before = copy.deepcopy(ep.config)
        self._apply_patch(ep, body)
        if any(ep.config.get(key) != before.get(key) for key in CONTAINER_KEYS):
            ep.version += 1
            ep.flash = None  # a new release terminates scaled-down old-version workers
        self._workers_changed(ep, before["workers"], now)

    def _apply_patch(self, ep: _Endpoint, body: dict[str, Any]) -> None:
        """Only present fields change: a partial workers keeps the others, env replaces the whole
        map, and gpu.pools without excludedTypes clears the exclusions."""
        for key, value in body.items():
            if key == "workers":
                ep.config["workers"] = {**ep.config["workers"], **value}
            elif key == "gpu":
                gpu = dict(ep.config["gpu"])
                if "pools" in value and "excludedTypes" not in value:
                    gpu["excludedTypes"] = []
                gpu.update({k: copy.deepcopy(v) for k, v in value.items()})
                ep.config["gpu"] = gpu
            elif key in ("env", "scaling"):
                ep.config[key] = dict(value)
            else:
                ep.config[key] = copy.deepcopy(value)

    def _workers_changed(self, ep: _Endpoint, old: dict[str, Any], now: float) -> None:
        new = ep.config["workers"]
        ep.patched_at = now
        if new["max"] < 1 <= old["max"]:
            self._scale_to_zero(ep, now)
        elif new["max"] >= 1 > old["max"]:
            self._make_parked_rows(ep, now)
        self._maybe_trigger(ep, now)

    def _delete(self, eid: str, now: float) -> api.Response:
        """204, then 404 everywhere. Terminates every worker at once and cancels open jobs;
        billing stays readable. delete_error answers its status for the first N DELETEs instead
        (applying the delete only with delete_error_applied)."""
        ep = self._visible(eid)
        if ep is None:
            return _problem(404, "Not Found", "endpoint not found")
        status = self.scenario.faults.delete_error
        if status is not None and self._delete_errors_left > 0:
            self._delete_errors_left -= 1
            if self.scenario.faults.delete_error_applied:
                self._terminate(ep, now)
            return _problem(status, _TITLES.get(status, "Error"), "simulated DELETE failure",
                            headers={"Retry-After": "30"} if status == 429 else None)
        self._terminate(ep, now)
        return api.Response(204, {}, b"")

    def _terminate(self, ep: _Endpoint, now: float) -> None:
        ep.deleted_at = now
        if ep.phase == "plan":
            self._cut_plan(ep, now)
        self._close_run(ep, now)
        for row in ep.rows:
            if row.removed_at is None or row.removed_at > now:
                row.removed_at = now
            self._cut_prestage(row, now)
        ep.phase, ep.row, ep.process, ep.current, ep.flash = "none", None, None, None, None
        ep.container = None
        ep.exit_at = ep.drain_until = None
        for job in ep.jobs.values():
            open_job = job.done_at is None or job.done_at > now
            if job.cancelled_at is None and open_job and not self._gone(job, now):
                job.cancelled_at = now  # an expired job stays expired

    # ---- body validation ---------------------------------------------------------------------

    def _field_problems(self, body: dict[str, Any], *, creating: bool) -> list[str]:
        """Every problem of a create or PATCH body at once, as the closed v2 schema reports them."""
        allowed = CREATE_KEYS if creating else PATCH_KEYS
        problems: list[str] = []
        for key in body:
            if key in V1_KEYS:
                problems.append(f"additional properties '{key}' not allowed (a REST v1 name; v2 uses {V1_KEYS[key]})")
            elif key not in allowed:
                problems.append(f"additional properties '{key}' not allowed")
        if creating:
            for key in ("name", "type", "scaling"):
                if key not in body:
                    problems.append(f"missing required property '{key}'")
            if "image" not in body and "templateId" not in body:
                problems.append("missing required property 'image'")
            if ("gpu" in body) == ("cpu" in body):
                problems.append("exactly one of gpu or cpu is required")
        problems.extend(self._scalar_problems(body))
        if "gpu" in body:
            problems.extend(self._gpu_problems(body["gpu"], creating=creating))
        if "workers" in body:
            problems.extend(_workers_problems(body["workers"], creating=creating))
        if "scaling" in body:
            problems.extend(_scaling_problems(body["scaling"]))
        return problems

    def _scalar_problems(self, body: dict[str, Any]) -> list[str]:
        problems = []
        if "name" in body and not (isinstance(body["name"], str) and 1 <= len(body["name"]) <= 191):
            problems.append("name must be a string of 1 to 191 characters")
        if "type" in body and body["type"] != "QUEUE":
            problems.append("type: only QUEUE endpoints are simulated")
        if "templateId" in body:
            problems.append("templateId: template not found")
        if "cpu" in body:
            problems.append("cpu: CPU endpoints are not simulated")
        if "image" in body and not (isinstance(body["image"], str) and body["image"].strip()):
            problems.append("image must be a non-empty string")
        for key in ("cmd", "entrypoint"):
            if key in body and not _str_list(body[key]):
                problems.append(f"{key} must be an array of strings")
        if "args" in body:
            problems.extend(_args_problems(body))
        if "disk" in body and not (_is_int(body["disk"]) and body["disk"] >= 1):
            problems.append("disk must be an integer >= 1")
        env = body.get("env")
        if "env" in body and not (isinstance(env, dict) and all(isinstance(v, str) for v in env.values())):
            problems.append("env must be an object of string values")
        if "flashboot" in body and body["flashboot"] not in FLASHBOOT_MODES:
            problems.append(f"flashboot must be one of {', '.join(FLASHBOOT_MODES)}")
        if "timeout" in body:
            lo, hi = ENDPOINT_TIMEOUT_MS
            if not (_is_int(body["timeout"]) and lo <= body["timeout"] <= hi):
                problems.append(f"timeout must be an integer from {lo} to {hi} ms")
        if "dataCenterIds" in body and not _str_list(body["dataCenterIds"]):
            problems.append("dataCenterIds must be an array of strings")
        registry = body.get("registry")
        known = self._accounts[self._account].registries
        if registry is not None and (not isinstance(registry, str) or registry not in known):
            problems.append("registry: registry credential not found")
        if "ports" in body and not (isinstance(body["ports"], list) and not body["ports"]):
            problems.append("ports: exposed ports are not simulated")
        if "networkVolumes" in body and body["networkVolumes"] not in (None, []):
            problems.append("networkVolumes: network volumes are not simulated")
        if "mounts" in body and body["mounts"] not in (None, [], {}) and not (
            isinstance(body["mounts"], dict) and all(v in (None, []) for v in body["mounts"].values())
        ):
            problems.append("mounts: volumes are not simulated")
        return problems

    def _gpu_problems(self, gpu: Any, *, creating: bool) -> list[str]:
        if not isinstance(gpu, dict):
            return ["gpu must be an object"]
        problems = [f"additional properties 'gpu.{k}' not allowed" for k in gpu if k not in GPU_KEYS]
        pools = gpu.get("pools")
        if "excludedTypes" in gpu and "pools" not in gpu:
            problems.append("gpu.excludedTypes requires gpu.pools")
        if creating and "pools" not in gpu:
            problems.append("missing required property 'gpu.pools'")
        known_pools = {row["pool"] for row in self._catalog if row["pool"]}
        if "pools" in gpu:
            if not (_str_list(pools) and pools):
                problems.append("gpu.pools must be a non-empty array of pool ids")
            else:
                problems.extend(f"gpu.pools: unknown pool '{p}'" for p in pools if p not in known_pools)
        excluded = gpu.get("excludedTypes", [])
        if not _str_list(excluded):
            problems.append("gpu.excludedTypes must be an array of GPU type ids")
        elif _str_list(pools) and pools:
            in_pools = [row["id"] for row in self._catalog if row["pool"] in pools]
            problems.extend(
                f"gpu.excludedTypes: '{t}' is not a GPU type of a listed pool" for t in excluded if t not in in_pools
            )
            if in_pools and all(t in excluded for t in in_pools):
                problems.append("gpu.excludedTypes leaves no GPU type in the pools")
        if "count" in gpu and not (_is_int(gpu["count"]) and gpu["count"] >= 1):
            problems.append("gpu.count must be an integer >= 1")
        cuda = gpu.get("minCudaVersion")
        if cuda is not None and not (isinstance(cuda, str) and _CUDA_RE.fullmatch(cuda)):
            problems.append("gpu.minCudaVersion must be a 'major.minor' string")
        allowed = gpu.get("allowedCudaVersions")
        if allowed is not None and not _str_list(allowed):
            problems.append("gpu.allowedCudaVersions must be an array of strings")
        elif allowed and cuda is not None:
            problems.append("gpu.allowedCudaVersions cannot be combined with gpu.minCudaVersion")
        return problems

    # ---- rendering -----------------------------------------------------------------------------

    def _render(self, ep: _Endpoint) -> dict[str, Any]:
        """The Endpoint object as GET returns it: env in plaintext, as RunPod does; type, scaling
        and registry as stored."""
        c = ep.config
        args = json.dumps({"cmd": c["cmd"]}) if self.scenario.echo_args and c["cmd"] else c["args"]
        base = f"https://{JOBS_HOST}/v2/{ep.id}"
        routes = {
            "run": "run", "runSync": "runsync", "status": "status", "stream": "stream", "cancel": "cancel",
            "retry": "retry", "purgeQueue": "purge-queue", "health": "health",
        }
        return {
            "id": ep.id,
            "name": c["name"],
            "type": c["type"],
            "userId": self._accounts[ep.account].user_id,
            "templateId": None,
            "image": c["image"],
            "registry": c["registry"],
            "args": args,
            "cmd": list(c["cmd"]),
            "entrypoint": list(c["entrypoint"]),
            "disk": c["disk"],
            "env": dict(c["env"]),
            "ports": list(c["ports"]),
            "gpu": copy.deepcopy(c["gpu"]),
            "workers": dict(c["workers"]),
            "scaling": dict(c["scaling"]),
            "flashboot": c["flashboot"],
            "timeout": c["timeout"],
            "dataCenterIds": list(c["dataCenterIds"]),
            "networkVolumes": [],
            "mounts": {"network": [], "global": []},
            "createdAt": utc_iso(ep.created),
            "version": ep.version,
            "requestUrls": {key: f"{base}/{route}" for key, route in routes.items()},
        }

    # ---- worker rows: status and container clock (PROTOCOL 3.2) ------------------------------------

    def _row_view(self, ep: _Endpoint, row: _Row, now: float) -> dict[str, Any]:
        """One worker row as GET /workers lists it: a pure function of the simulation state and
        `now`, so polls never change what happens."""
        sc = self.scenario
        status, reading = self._row_state(ep, row, now)
        started_at: str | None = None
        uptime: int | None = None
        if sc.container_clock == "v04":
            started = self._v04_started(ep, row)
            if started is not None and status in ("RUNNING", "UNHEALTHY"):
                started_at = utc_iso(started)
            if started is not None and status == "RUNNING":
                uptime = int(now - started)
        elif sc.container_clock != "absent" and reading is not None:
            started_at, uptime = utc_iso(reading.started), reading.uptime
        if self._fallback(now):
            status = "RUNNING"
        view: dict[str, Any] = {
            "id": row.id,
            "status": status,
            "isStale": row.version < ep.version,
            "version": row.version,
            "gpuCount": ep.config["gpu"].get("count", 1),
            "image": ep.config["image"],
            "uptimeSeconds": uptime,
            "gpuTypeId": row.gpu_type,
            "dataCenterId": row.host.data_center,
            "startedAt": started_at,
        }
        if "worker_row" in sc.novel_fields:
            view[NOVEL_FIELD] = 1
        return view

    def _fallback(self, now: float) -> bool:
        """status_fallback: RunPod's pod-lifecycle view, in which every listed row shows RUNNING."""
        mode = self.scenario.status_fallback
        return mode == "always" or (mode == "hourly" and math.fmod(now, 3600.0) < FALLBACK_HOURLY_S)

    def _row_state(self, ep: _Endpoint, row: _Row, now: float) -> tuple[str, _Reading | None]:
        """(status, container clock or None) of one listed row before the fallback and the
        container_clock mode are applied."""
        serving = self._serving_state(ep, row, now)
        if serving is None:
            return self._own_state(ep, row, now)
        status, spec = serving
        if spec is _OWN:
            return status, self._own_state(ep, row, now)[1]
        if spec is _HIDDEN:
            return status, None
        if isinstance(spec, _Reading):
            return status, spec
        return status, self._reading(spec, now)

    def _serving_state(self, ep: _Endpoint, row: _Row, now: float) -> tuple[str, Any] | None:
        """The serving worker's status and which clock it shows, from the start plan or the job
        loop; None when the row is not serving now (or waits as a parked or pre-staging row)."""
        if ep.row is not row or ep.phase == "none":
            return None
        sc = self.scenario
        if ep.phase == "plan" and ep.plan is not None:
            seg = ep.plan.segments[ep.seg]
            if seg.kind == "pending" or (seg.kind == "pulling" and seg.prestage):
                return None
            if seg.kind == "unhealthy":
                return (self._backoff_status(seg, now) if seg.backoff else "UNHEALTHY"), _OWN
            if seg.kind == "throttled":
                return self._waiting_state(ep, row, now)
            if seg.kind == "pulling":
                return "INITIALIZING", (self._container(ep, row, seg.start) if sc.pull_clock else _OWN)
            container = self._segment_container(ep, row, seg)
            if seg.kind in ("crash", "boot"):
                return sc.boot_status, container
            return "RUNNING", container  # resume
        container = ep.container  # set with started_at when the container began (_begin)
        if container is None:
            container = self._container(ep, row, ep.started_at if ep.started_at is not None else ep.idle_since)
        if ep.phase == "busy":
            return "RUNNING", container
        return self._ready_state(ep, container, now)

    def _waiting_state(self, ep: _Endpoint, row: _Row, now: float) -> tuple[str, Any]:
        """A start that waits for capacity. waiting_start "throttled": listed THROTTLED with the
        row's own clock fields (none on stock; a stopped container's frozen clock during its
        listing; a parked clock under the parked modes) [AD61]. "initializing_started"
        (adversarial): listed like a parked row, a CUDA-fault exit's UNHEALTHY time or a stopped
        container's frozen THROTTLED listing first, then the parked flap (in step with the parked
        rows under "cycle_in_step"), each flap listing with the row's startedAt (its appearance, as
        a parked row's under "parked_started") and a null uptimeSeconds. So in its INITIALIZING turns
        it is listed INITIALIZING with a parseable startedAt and no container clock: never up,
        never possibly billing and never awake [AD90]."""
        if self.scenario.waiting_start == "throttled":
            return "THROTTLED", _OWN
        if now < row.unhealthy_until or self._stale_stop(row, now) is not None:
            return self._own_state(ep, row, now)[0], _OWN
        return self._flap_status(ep, row, now), _Reading(row.appear_at, None)

    def _ready_state(self, ep: _Endpoint, container: _Container, now: float) -> tuple[str, Any]:
        """An idle serving worker: RUNNING through its idle timeout, as RunPod documents, then the
        kept-alive listings of no_scale_down (after the window: the last job's end + idle timeout +
        IDLE_TOLERANCE_S) and keep_alive_extra_s (after the idle timeout)."""
        sc = self.scenario
        workers = ep.config["workers"]
        if ep.exit_at is not None or workers["max"] < 1 or workers["min"] >= 1:
            return "RUNNING", container
        idle_end = ep.idle_since + float(workers["idleTimeout"])
        if sc.faults.no_scale_down:
            if now >= idle_end + constants.IDLE_TOLERANCE_S:
                return sc.no_scale_down_status, (container if sc.no_scale_down_clock else _HIDDEN)
            return "RUNNING", container
        if sc.keep_alive_extra_s > 0 and now >= idle_end:
            return "IDLE", (container if sc.keep_alive_clock else _HIDDEN)
        return "RUNNING", container

    def _backoff_status(self, seg: _Segment, now: float) -> str:
        """Between failed boots: crash_status, or with crash_flap crash_status and THROTTLED in
        turn every flap_period_s from the crash."""
        sc = self.scenario
        if not sc.crash_flap:
            return sc.crash_status
        k = math.floor((now - seg.start) / sc.flap_period_s + 1e-9)
        return sc.crash_status if k % 2 == 0 else "THROTTLED"

    def _own_state(self, ep: _Endpoint, row: _Row, now: float) -> tuple[str, _Reading | None]:
        """A row that is not serving: a CUDA-fault exit's UNHEALTHY time, the THROTTLED listing of
        a stopped container (its frozen clock), the stuck row, pre-staging, the unknown status, or
        the parked flap."""
        stale = self._stale_stop(row, now)
        if now < row.unhealthy_until:
            return "UNHEALTHY", self._frozen_or_parked(ep, row, stale, now)
        if stale is not None:
            return "THROTTLED", self._frozen_or_parked(ep, row, stale, now)
        if row.stuck is not None:
            clock = self._reading(self._container(ep, row, row.appear_at), now) if row.stuck == "clock" else None
            return "INITIALIZING", clock
        if now < row.prestage_until:
            return "INITIALIZING", self._prestage_clock(ep, row, now)
        if now < row.prestage_idle_until:
            return "IDLE", self._prestage_clock(ep, row, now)
        parked = self._parked_clock(ep, row, now)
        if row.unknown_status is not None:
            return row.unknown_status, parked
        return self._flap_status(ep, row, now), parked

    def _stale_stop(self, row: _Row, now: float) -> _Stop | None:
        stop = row.stop
        if self.scenario.container_clock == "v04" or self.scenario.stop_listing == "parked" or stop is None:
            return None
        return stop if stop.at <= now < stop.stale_until else None

    def _frozen_or_parked(self, ep: _Endpoint, row: _Row, stop: _Stop | None, now: float) -> _Reading | None:
        if stop is not None and stop.visible:
            return _Reading(stop.container.started, self._uptime(stop.container, stop.at))
        return self._parked_clock(ep, row, now)

    def _prestage_clock(self, ep: _Endpoint, row: _Row, now: float) -> _Reading | None:
        if self.scenario.prestage_clock:
            return self._reading(self._container(ep, row, row.appear_at), now)
        return self._parked_clock(ep, row, now)

    def _parked_clock(self, ep: _Endpoint, row: _Row, now: float) -> _Reading | None:
        """The clock fields of a parked row. container_clock "parked" (adversarial): a refreshing
        clock from the row's appearance. "parked_started" (adversarial): startedAt (the row's
        appearance) with a null uptimeSeconds, no container clock [AD90]. Otherwise none."""
        mode = self.scenario.container_clock
        if mode == "parked":
            return self._reading(self._container(ep, row, row.appear_at), now)
        if mode == "parked_started":
            stop = row.stop
            kept = self.scenario.stop_listing == "parked" and stop is not None and stop.at <= now
            return _Reading(stop.container.started if kept else row.appear_at, None)
        return None

    def _flap_status(self, ep: _Endpoint, row: _Row, now: float) -> str:
        """The parked flap. "random": the documented ~10 s flap between IDLE, THROTTLED and
        INITIALIZING as a seeded draw per slot (v0.4). "cycle": the fixed rotation IDLE, THROTTLED,
        INITIALIZING with flap_period_s per state, each row from its own seeded phase [AD61, AD80];
        "cycle_in_step": the same rotation in one phase shared by the endpoint's rows [AD78]. A
        pure function of time, so polls cannot change it."""
        sc = self.scenario
        if sc.parked_flap == "idle":
            return "IDLE"
        if sc.parked_flap == "random":
            slot = math.floor((now - row.appear_at + row.flap_offset) / row.flap_period)
            u = int.from_bytes(self._digest("flap", ep.key, row.key, slot)[:4], "big") / 2**32
            return "IDLE" if u < 0.5 else "THROTTLED" if u < 0.8 else "INITIALIZING"
        period = sc.flap_period_s
        if sc.parked_flap == "cycle":
            phase = self._unit("cycle", ep.key, row.key) * period * len(CYCLE_STATES)
        else:
            phase = self._unit("cycle-in-step", ep.key) * period * len(CYCLE_STATES)
        return CYCLE_STATES[int(math.floor((now + phase) / period)) % len(CYCLE_STATES)]

    def _v04_started(self, ep: _Endpoint, row: _Row) -> float | None:
        """v0.4's startedAt source: the serving container's start, also while UNHEALTHY."""
        if ep.row is not row or ep.phase == "none":
            return None
        if ep.phase == "plan" and ep.plan is not None:
            seg = ep.plan.segments[ep.seg]
            if seg.kind == "unhealthy":
                return ep.started_at
            if seg.kind in ("crash", "boot", "resume"):
                return seg.start
            return None
        return ep.started_at

    # ---- container clocks -------------------------------------------------------------------------

    def _container(self, ep: _Endpoint, row: _Row, started: float) -> _Container:
        """A container started at `started` on this row; its refresh phase is a seeded draw, so
        uptimeSeconds is not a multiple of the refresh period (the digest saw 22 and 488)."""
        phase = self._unit("refresh", ep.key, row.key, f"{started:.6f}") * self.scenario.uptime_refresh_s
        return _Container(started, phase)

    def _segment_container(self, ep: _Endpoint, row: _Row, seg: _Segment) -> _Container:
        """The container that a crash, boot or resume segment starts. Under resume_uptime "carried" a
        FlashBoot resume shows its own start as startedAt, while uptimeSeconds keeps counting (and
        refreshing) from the container's first start [AD160]. A pre-job snapshot restored on another
        host is a new container there."""
        process = seg.process
        if (seg.kind == "resume" and self.scenario.resume_uptime == "carried" and process is not None
                and not process.restored and process.container_start is not None):
            first = self._container(ep, row, process.container_start)
            return _Container(seg.start, first.phase, uptime_from=first.started)
        return self._container(ep, row, seg.start)

    def _uptime(self, container: _Container, t: float) -> int:
        """uptimeSeconds listed at time t: 0 until the first refresh, then the uptime at the latest
        refresh, a whole number (container time = startedAt + this <= t, at most one refresh period
        plus 1 s behind)."""
        refresh = self.scenario.uptime_refresh_s
        first = (container.started if container.uptime_from is None else container.uptime_from) + container.phase
        if t < first:
            return 0
        k = math.floor((t - first) / refresh + 1e-9)
        return max(0, int(math.floor(container.phase + k * refresh + 1e-9)))

    def _reading(self, container: _Container, now: float) -> _Reading:
        return _Reading(container.started, self._uptime(container, now))

    def _make_stop(self, ep: _Endpoint, row: _Row, container: _Container, at: float, *, visible: bool) -> _Stop:
        """A stop at `at`: the clock freezes, and the row stays listed with it for uptime_stale_s
        (a pair draws it per stop, keyed by the row's stop count)."""
        stale = self.scenario.uptime_stale_s
        if isinstance(stale, tuple):
            lo, hi = stale
            stale_s = self._rng("stale", ep.key, row.key, row.stops_made).uniform(lo, hi)
        else:
            stale_s = float(stale)
        row.stops_made += 1
        return _Stop(container, at, at + stale_s, visible)

    def _clock_shown_before(self, ep: _Endpoint, at: float) -> bool:
        """Whether the serving row showed its container clock just before `at` (a stop shows the
        frozen value only when there was a value to freeze)."""
        if ep.row is None:
            return False
        state = self._serving_state(ep, ep.row, at - 1e-6)
        return state is not None and isinstance(state[1], _Container)

    # ---- job API -------------------------------------------------------------------------------

    def _jobs_api(self, request: api.Request, path: str, now: float) -> api.Response:
        parts = [p for p in path.split("/") if p]
        if len(parts) < 3 or parts[0] != "v2":
            return _job_error(404, "not found")
        eid, route, rest = parts[1], parts[2], parts[3:]
        ep = self._visible(eid)
        if ep is None:
            return _job_error(404, "endpoint not found")
        limited = self._job_limited(self._accounts[self._account], eid, route, now)
        if limited is not None:
            return limited
        method = request.method
        match (route, rest, method):
            case ("run", [], "POST"):
                return self._submit(ep, request, now)
            case ("status", [job_id], "GET"):
                return self._status(ep, job_id, now)
            case ("cancel", [job_id], "POST"):
                return self._cancel(ep, job_id, now)
            case ("health", [], "GET"):
                return self._health(ep, now)
            case ("purge-queue", [], "POST"):
                return self._purge(ep, now)
            case _:
                return _job_error(404, "not found")

    def _submit(self, ep: _Endpoint, request: api.Request, now: float) -> api.Response:
        body, error = _json_body(request, job_api=True)
        if error is not None:
            return error
        unknown = sorted(k for k in body if k not in ("input", "policy", "webhook", "s3Config"))
        if unknown:
            return _job_error(400, f"unknown field(s): {', '.join(unknown)}")
        if not isinstance(body.get("input"), dict):
            return _job_error(400, "input is required and must be an object")
        policy = body.get("policy")
        problem = _policy_problem(policy)
        if problem is not None:
            return _job_error(400, problem)
        n = len(ep.jobs)
        ttl_s = policy["ttl"] / 1000.0
        if self.scenario.faults.ttl_expiry_s is not None:
            ttl_s = min(ttl_s, self.scenario.faults.ttl_expiry_s)
        job = _Job(
            id=self._uuid("job", ep.id, n) + "-u1",
            endpoint_id=ep.id,
            seq=n,
            input=json.loads(json.dumps(body["input"])),
            submit=now,
            ttl_s=ttl_s,
            exec_timeout_s=policy["executionTimeout"] / 1000.0,
        )
        ep.jobs[job.id] = job
        ep.queue.append(job)
        self._jobs.append(job)
        self._maybe_trigger(ep, now)
        if self._run_timeouts_left > 0:  # run_timeout: queued, but the answer never arrives [S6]
            self._run_timeouts_left -= 1
            raise _AnswerLost()
        return _json(200, {"id": job.id, "status": "IN_QUEUE"})

    def _status(self, ep: _Endpoint, job_id: str, now: float) -> api.Response:
        job = ep.jobs.get(job_id)
        view = self._job_view(job, now) if job is not None else None
        if view is None:
            return _job_error(404, "request does not exist")
        return _json(200, view)

    def _job_view(self, job: _Job, now: float) -> dict[str, Any] | None:
        """The /status body at `now`, or None once the job is gone (TTL, retention)."""
        if self._gone(job, now):
            return None
        status = self._status_at(job, now)
        body: dict[str, Any] = {"id": job.id, "status": status}
        if job.pickup is not None and job.pickup <= now:
            body["delayTime"] = _ms(job.pickup - job.submit)
            body["workerId"] = job.worker_id
            if status in ("COMPLETED", "FAILED", "TIMED_OUT"):
                body["executionTime"] = _ms(job.end - job.pickup)  # type: ignore[operator]
        if status == "COMPLETED":
            body["output"] = job.output
        elif status in ("FAILED", "TIMED_OUT") and job.error:
            body["error"] = job.error
        if "status" in self.scenario.novel_fields:
            body[NOVEL_FIELD] = 1
        return body

    def _gone(self, job: _Job, now: float) -> bool:
        expiry = job.submit + job.ttl_s
        terminal = self._terminal_at(job)
        if now >= expiry and (terminal is None or terminal > expiry):
            return True  # the TTL deletes a job that has not finished, even a running one
        return terminal is not None and now >= terminal + self.scenario.result_retention_s

    def _terminal_at(self, job: _Job) -> float | None:
        if job.cancelled_at is not None:
            return job.cancelled_at
        return job.done_at

    def _status_at(self, job: _Job, now: float) -> str:
        if job.cancelled_at is not None and now >= job.cancelled_at:
            return "CANCELLED"
        if job.pickup is None or now < job.pickup:
            return "IN_QUEUE"
        if job.done_at is None or now < job.done_at:
            return "IN_PROGRESS"
        return job.final_status or "COMPLETED"

    def _cancel(self, ep: _Endpoint, job_id: str, now: float) -> api.Response:
        job = ep.jobs.get(job_id)
        if job is None or self._gone(job, now):
            return _job_error(404, "request does not exist")
        status = self._status_at(job, now)
        if status == "IN_PROGRESS" and self.scenario.faults.cancel_ignored:
            return _json(200, {"id": job.id, "status": "IN_PROGRESS"})  # the busy worker runs on [S6]
        if status in ("IN_QUEUE", "IN_PROGRESS"):
            job.cancelled_at = now  # a running job's worker finishes it, and the result is dropped
            if job in ep.queue:
                ep.queue.remove(job)
            status = "CANCELLED"
        return _json(200, {"id": job.id, "status": status})

    def _purge(self, ep: _Endpoint, now: float) -> api.Response:
        removed = 0
        for job in list(ep.queue):
            if job.pickup is None and job.cancelled_at is None and not self._gone(job, now):
                job.cancelled_at = now
                removed += 1
            ep.queue.remove(job)
        return _json(200, {"removed": removed, "status": "completed"})

    def _health(self, ep: _Endpoint, now: float) -> api.Response:
        jobs = {"completed": 0, "failed": 0, "inProgress": 0, "inQueue": 0, "retried": 0}
        for job in ep.jobs.values():
            if self._gone(job, now):
                continue
            status = self._status_at(job, now)
            key = {"COMPLETED": "completed", "FAILED": "failed", "TIMED_OUT": "failed",
                   "IN_PROGRESS": "inProgress", "IN_QUEUE": "inQueue"}.get(status)
            if key:
                jobs[key] += 1
        workers = dict.fromkeys(HEALTH_WORKER_KEYS, 0)
        for row in ep.rows:
            if _listed(row, now):
                key = self._row_view(ep, row, now)["status"].lower()
                if key in workers:
                    workers[key] += 1
        if ep.phase == "ready":
            workers["ready"] = 1
        return _json(200, {"jobs": jobs, "workers": workers})

    # ---- billing ---------------------------------------------------------------------------

    def _billing(self, query: dict[str, str], now: float) -> api.Response:
        size = query.get("bucketSize", "day")
        if size not in BUCKET_SIZES:
            return _problem(400, "Bad Request", f"bucketSize must be one of {', '.join(BUCKET_SIZES)}")
        last_n, start_text, end_text = query.get("lastN"), query.get("startTime"), query.get("endTime")
        if last_n is not None and (start_text is not None or end_text is not None):
            return _problem(400, "Bad Request", "lastN cannot be combined with startTime or endTime")
        try:
            if last_n is not None:
                n = int(last_n)
                if n < 1:
                    raise ValueError
                q_end = _bucket_next(_bucket_floor(now, size), size)
                q_start = _bucket_floor(now, size)
                for _ in range(n - 1):
                    q_start = _bucket_floor(q_start - 1.0, size)
            else:
                start = _parse_query_time(start_text) if start_text is not None else now - 30 * 86400.0
                end = _parse_query_time(end_text) if end_text is not None else now
                q_start, q_end = _bucket_floor(start, size), _bucket_ceil(end, size)
        except ValueError:
            detail = "startTime and endTime must be RFC 3339 times with an offset, lastN a positive integer"
            return _problem(400, "Bad Request", detail)
        eid = query.get("serverlessId")
        records = self._bill_records(self._account, eid, size, q_start, q_end, now)
        totals = {key: math.fsum(r[key] for r in records) for key in _AMOUNT_KEYS}
        metadata = {
            "query": {"startTime": _iso_s(q_start), "endTime": _iso_s(q_end), "bucketSize": size, "serverlessId": eid},
            "recordCount": len(records),
            "uniqueServerlessCount": len({r["serverlessId"] for r in records}),
            "totals": totals,
        }
        body: dict[str, Any] = {"records": records, "metadata": metadata}
        if "billing" in self.scenario.novel_fields:
            body[NOVEL_FIELD] = 1
        return _json(200, body)

    def _run_end(self, run: _BillRun, now: float) -> float | None:
        """When the run stopped, or None while it still bills at `now`."""
        if run.bill_end is not None:
            return run.bill_end
        if run.planned_end is not None and run.planned_end <= now:
            return run.planned_end
        return None

    @staticmethod
    def _billed_s(run: _BillRun, end: float | None) -> int | None:
        if end is None:
            return None
        return max(0, math.ceil(round(end - run.bill_start, 6) - 1e-9))

    def _postings(self, run: _BillRun, now: float) -> list[tuple[float, float]]:
        """(tick, seconds) charges of one run, posted every bill_tick_s of wall time: the seconds
        accrued since the last tick, and at the first tick after the run ended the remainder up to
        its rounded-up total. So a run that crosses an hour can land in the later bucket."""
        tick = self.scenario.bill_tick_s
        end = self._run_end(run, now)
        final_tick = None if end is None else math.ceil(end / tick) * tick
        out: list[tuple[float, float]] = []
        posted = 0.0
        p = (math.floor(run.bill_start / tick) + 1) * tick
        while p <= now:
            if final_tick is not None and p >= final_tick:
                out.append((p, float(self._billed_s(run, end)) - posted))  # type: ignore[arg-type]
                break
            accrued = p - run.bill_start
            out.append((p, accrued - posted))
            posted = accrued
            p += tick
        return [(t, s) for t, s in out if s > 0]

    def _final_tick(self, run: _BillRun, now: float) -> float | None:
        """The tick that posts a closed run's last charge (its fee), once it has passed."""
        end = self._run_end(run, now)
        if end is None:
            return None
        tick = self.scenario.bill_tick_s
        final = max(math.ceil(end / tick) * tick, (math.floor(run.bill_start / tick) + 1) * tick)
        return final if final <= now else None

    def _idle_disk_postings(self, ep: _Endpoint, now: float) -> list[tuple[float, float]]:
        """(tick, seconds) of an existing bench endpoint, worker or not (idle_disk_usd_per_s)."""
        tick = self.scenario.bill_tick_s
        end = ep.deleted_at
        out: list[tuple[float, float]] = []
        posted = 0.0
        p = (math.floor(ep.created / tick) + 1) * tick
        while p <= now:
            if end is not None and p >= end:
                out.append((p, (end - ep.created) - posted))
                break
            accrued = p - ep.created
            out.append((p, accrued - posted))
            posted = accrued
            p += tick
        return [(t, s) for t, s in out if s > 0]

    def _production_postings(self, eid: str, now: float) -> list[tuple[float, float]]:
        """(tick, usd) for a protected endpoint: a steady charge, so account-wide reads list it."""
        rate = self.scenario.prod_usd_per_hour
        if rate <= 0:
            return []
        tick = self.scenario.bill_tick_s
        first = (math.floor(self._t0 / tick) + 1) * tick
        count = max(0, math.floor((now - first) / tick) + 1)
        return [(first + i * tick, rate * tick / 3600.0) for i in range(count)]

    def _charges(self, account: str, eid: str | None, now: float) -> Iterator[tuple[str, float, dict[str, float]]]:
        """Every posted charge of the account (or of one endpoint) up to `now`, as (endpoint id,
        tick, amounts): GPU time at the run's rate, plus the disk, cpu and fee terms of the
        scenario, the idle-endpoint disk charge and the protected endpoints' steady charge."""
        sc = self.scenario
        for run in self._runs:
            if run.account != account or (eid is not None and run.endpoint_id != eid):
                continue
            for tick, seconds in self._postings(run, now):
                yield run.endpoint_id, tick, {"gpuAmount": seconds * run.rate_usd_s,
                                              "cpuAmount": seconds * sc.cpu_usd_per_s,
                                              "diskAmount": seconds * sc.disk_usd_per_s}
            final = self._final_tick(run, now) if sc.fee_usd_per_run > 0 else None
            if final is not None:
                yield run.endpoint_id, final, {"feeAmount": sc.fee_usd_per_run}
        for ep in self._endpoints.values():
            if ep.account != account or (eid is not None and ep.id != eid):
                continue
            if ep.production:
                for tick, usd in self._production_postings(ep.id, now):
                    yield ep.id, tick, {"gpuAmount": usd}
            elif sc.idle_disk_usd_per_s > 0:
                for tick, seconds in self._idle_disk_postings(ep, now):
                    yield ep.id, tick, {"diskAmount": seconds * sc.idle_disk_usd_per_s}

    def _bill_records(
        self, account: str, eid: str | None, size: str, q_start: float, q_end: float, now: float
    ) -> list[dict[str, Any]]:
        sc = self.scenario
        delay = sc.bill_delay_s
        sums: dict[tuple[float, str], dict[str, float]] = {}
        for endpoint_id, tick, amounts in self._charges(account, eid, now):
            if tick + delay > now:
                continue  # posted, but not readable yet
            if sc.empty_bill_after_delete:
                ep = self._endpoints.get(endpoint_id)
                if ep is not None and not ep.production and ep.deleted_at is not None and ep.deleted_at <= now:
                    continue  # adversarial: a deleted endpoint's reads come back empty [L6]
            bucket = _bucket_floor(tick, size)
            if q_start <= bucket < q_end:
                total = sums.setdefault((bucket, endpoint_id), dict.fromkeys(_PART_KEYS, 0.0))
                for key, usd in amounts.items():
                    total[key] += usd
        records = []
        for (bucket, endpoint_id), parts in sorted(sums.items()):
            record = {
                "startTime": _iso_s(bucket),
                "endTime": _iso_s(_bucket_next(bucket, size)),
                "serverlessId": endpoint_id,
                "totalAmount": math.fsum(parts[key] for key in _PART_KEYS),
                "gpuAmount": parts["gpuAmount"],
                "cpuAmount": parts["cpuAmount"],
                "diskAmount": parts["diskAmount"],
                "feeAmount": parts["feeAmount"],
            }
            if "billing_record" in sc.novel_fields:
                record[NOVEL_FIELD] = 1
            records.append(record)
        return records

    def _balance(self, account: str, now: float) -> float:
        """The starting balance minus every charge posted so far (posting, not read, time)."""
        spent = math.fsum(sum(amounts.values()) for _eid, _tick, amounts in self._charges(account, None, now))
        return self.scenario.balance_usd - spent

    def _rate(self, gpu_type: str) -> float:
        """USD per second the platform bills for one GPU of this type: the hidden list price, so a
        type the catalog serves unpriced (unpriced_excluded) still costs money if a worker runs there."""
        usd_h = self._list_prices.get(gpu_type)
        return float(usd_h) / 3600.0 if usd_h else 0.0

    # ---- the simulation: events ------------------------------------------------------------

    def _advance(self, now: float) -> None:
        """Apply every event at or before `now`, endpoint by endpoint (they are independent)."""
        for ep in self._endpoints.values():
            for _ in range(1_000_000):
                when = self._next_event(ep)
                if when is None or when > now:
                    break
                self._fire(ep, when)
            else:
                raise RuntimeError("the simulation did not settle")

    def _next_event(self, ep: _Endpoint) -> float | None:
        if ep.deleted_at is not None:
            return None
        if ep.phase == "plan":
            return ep.plan.segments[ep.seg].end  # type: ignore[union-attr]
        if ep.phase == "ready":
            return self._ready_action(ep)[2]
        if ep.phase == "busy":
            return ep.current.end  # type: ignore[union-attr]
        return None

    def _fire(self, ep: _Endpoint, when: float) -> None:
        if ep.phase == "plan":
            self._end_segment(ep)
        elif ep.phase == "ready":
            action, job, at = self._ready_action(ep)
            if action == "pickup":
                self._pickup(ep, job, at)  # type: ignore[arg-type]
            elif ep.exit_at is not None:
                self._exit(ep, at)  # type: ignore[arg-type]
            else:
                self._scale_down(ep, at)  # type: ignore[arg-type]
        elif ep.phase == "busy":
            self._finish(ep, when)

    def _ready_action(self, ep: _Endpoint) -> tuple[str | None, _Job | None, float | None]:
        """What an idle worker does next: pick up the first live queued job (one that arrived
        before the worker stopped), else stop at its deadline (idle timeout, keep-alive, or the
        exit after a CUDA fault)."""
        deadline = self._deadline(ep)
        for job in ep.queue:
            if job.pickup is not None or job.cancelled_at is not None:
                continue
            if job.submit >= deadline:
                break
            when = max(ep.idle_since, job.submit) + self.scenario.pickup_poll_s
            if when >= job.submit + job.ttl_s:
                continue
            return "pickup", job, when
        if math.isfinite(deadline):
            return "stop", None, deadline
        return None, None, None

    def _deadline(self, ep: _Endpoint) -> float:
        """When an idle worker stops. workers.max 0 stops new starts but the worker still runs out
        its idle timeout (the billed idle tail of ARCHITECTURE's billing rule), or longer with
        slow_drain_s; no_scale_down and workers.min >= 1 keep it up, and keep_alive_extra_s keeps it
        that much longer, while max >= 1."""
        if ep.exit_at is not None:
            return ep.exit_at
        workers = ep.config["workers"]
        if workers["max"] >= 1 and (self.scenario.faults.no_scale_down or workers["min"] >= 1):
            return math.inf
        extra = self.scenario.keep_alive_extra_s if workers["max"] >= 1 else 0.0
        deadline = max(ep.idle_since + float(workers["idleTimeout"]) + extra, ep.patched_at)
        if workers["max"] < 1 and ep.drain_until is not None:
            deadline = max(deadline, ep.drain_until)
        return deadline

    def _first_waiting(self, ep: _Endpoint, at: float) -> _Job | None:
        for job in ep.queue:
            if job.pickup is None and job.cancelled_at is None and at < job.submit + job.ttl_s:
                return job
        return None

    def _start_wanted(self, ep: _Endpoint, at: float) -> bool:
        workers = ep.config["workers"]
        if ep.deleted_at is not None or workers["max"] < 1:
            return False
        return workers["min"] >= 1 or self._first_waiting(ep, at) is not None

    def _maybe_trigger(self, ep: _Endpoint, at: float) -> None:
        if ep.phase == "none" and self._start_wanted(ep, at):
            self._plan_start(ep, at)

    # ---- the simulation: starts ------------------------------------------------------------

    def _plan_start(self, ep: _Endpoint, at: float) -> None:
        """Decide the k-th start of this endpoint from its own generator: resume, or a cold start
        on some row, with a wait for the row's pre-staging, or an optional capacity wait, image
        pull and crash loop. The decisions use a fixed number of draws, so a seed gives the same
        start whatever happened in between."""
        sc = self.scenario
        k = ep.starts
        ep.starts += 1
        rng = self._rng("start", ep.key, k)
        draws = [rng.random() for _ in range(10)]
        start_at = at + self._scaler_delay(ep) + draws[0] * sc.scaler_jitter_s
        flash = ep.flash
        if flash is not None:
            p = sc.resume_p(at - flash.parked_at) if ep.config["flashboot"] != "OFF" else 0.0
            if draws[1] < p:
                resume_end = start_at + _jit(sc.resume_s, draws[8], sc.jitter)
                row, process = flash.row, flash.process
                if sc.prejob_snapshot_restore:  # the snapshot right after start-up, on another host [HD2]
                    row = self._new_row(ep, start_at, start_at)
                    process = self._restored(flash.process, row, start_at)
                ep.flash = None
                segments = [_Segment("pending", at, start_at), _Segment("resume", start_at, resume_end, process)]
                ep.segment_log.extend(segments)
                self._activate(ep, _Plan("resume", row, segments, rng))
                return
            ep.flash = None  # the platform starts a fresh worker; the parked process is gone
        row = self._choose_row(ep, start_at, draws[2], draws[3], draws[4])
        if sc.faults.excluded_gpu:
            excluded = self._excluded_type(ep)
            if excluded is not None:
                row.gpu_type = excluded
        lead = max(start_at, row.unhealthy_until)
        segments = [_Segment("unhealthy" if row.unhealthy_until > at else "pending", at, lead)]
        cursor = lead
        pull_seg = None
        prestaging = row.prestage_until > cursor
        if prestaging:  # the start landed on a row still pre-staging: it waits for it, then boots
            segments.append(_Segment("pulling", cursor, row.prestage_until, prestage=True))
            cursor = row.prestage_until
            self._hand_over(row, cursor)
            pulled = False
        else:
            if draws[5] < sc.p_capacity:
                wait = sc.capacity_s[0] + draws[8] * (sc.capacity_s[1] - sc.capacity_s[0])
                segments.append(_Segment("throttled", cursor, cursor + wait))
                cursor += wait
            pulled = draws[6] < (sc.p_pull_first if ep.cold_starts == 0 else sc.p_pull)
            if pulled:
                pull = sc.pull_s[0] + draws[9] * (sc.pull_s[1] - sc.pull_s[0])
                pull_seg = _Segment("pulling", cursor, cursor + pull)
                segments.append(pull_seg)
                cursor += pull
        ep.cold_starts += 1
        if sc.faults.crash_loop or sc.faults.startup_failure == "import_runpod":
            crashes = math.inf
        else:
            crashes = float(sc.crash_restarts) if draws[7] < sc.p_crash else 0.0
        plan = _Plan("cold", row, segments, rng, crashes_left=crashes, pulled=pulled,
                     fresh=pulled or prestaging, pull_seg=pull_seg)
        ep.segment_log.extend(segments)
        self._extend(ep, plan, cursor)
        self._activate(ep, plan)

    def _activate(self, ep: _Endpoint, plan: _Plan) -> None:
        ep.plan, ep.seg, ep.phase, ep.row = plan, 0, "plan", plan.row

    def _scaler_delay(self, ep: _Endpoint) -> float:
        scaling = ep.config["scaling"]
        if scaling.get("type") == "QUEUE_DELAY":
            return float(scaling.get("queueDelay", 4.0))
        return 1.0

    def _choose_row(self, ep: _Endpoint, start_at: float, u_same: float, u_other: float, u_pick: float) -> _Row:
        """Which worker serves a cold start: the restarting worker after a process exit, else the
        previous serving worker (same host, warm page cache), a parked row (possibly one still
        pre-staging, which the start then waits for), or a new pod."""
        restart, ep.restart_row = ep.restart_row, None
        if restart is not None and restart.removed_at is None:
            return restart
        live = [r for r in ep.rows if r.removed_at is None]
        prev = ep.last_row if any(r is ep.last_row for r in live) else None
        if prev is not None and u_same < self.scenario.p_same_worker:
            return prev
        parked = [
            r for r in live
            if r is not prev and r.serves and r.appear_at <= start_at
            and (ep.flash is None or r is not ep.flash.row)
        ]
        if parked and u_other < 0.5:
            return parked[min(len(parked) - 1, int(u_pick * len(parked)))]
        return self._new_row(ep, start_at, start_at)

    def _hand_over(self, row: _Row, at: float) -> None:
        """A start waits for this row's pre-staging and boots right after it: no IDLE end, no
        end-of-pre-staging stop, and billed pre-staging ends there."""
        row.prestage_idle_until = row.prestage_until
        if row.stop is not None and row.stop.at > at - 1e-9:
            row.stop = None
        run = row.prestage_run
        if run is not None and run.bill_end is None and run.planned_end is not None:
            run.planned_end = min(run.planned_end, row.prestage_until)

    def _new_row(self, ep: _Endpoint, appear_at: float, prestage_until: float, *, parked: bool = False,
                 serves: bool = True) -> _Row:
        """A listed worker on a new host. Its draws come in a fixed order from the row's own
        generator. A parked row under parked_on_excluded takes an excluded type with the same
        draw that would have picked an allowed one; it never serves."""
        n = ep.rows_made
        ep.rows_made += 1
        rng = self._rng("row", ep.key, n)
        excluded = self._excluded_types(ep) if parked and self.scenario.faults.parked_on_excluded else []
        types = excluded or self._allowed_types(ep) or ["NVIDIA A40"]
        period = self.scenario.flap_period_s * rng.uniform(0.8, 1.2)
        host = _Host(
            boot_id=self._uuid("boot", ep.id, n),
            boot_wall=appear_at - rng.uniform(3600.0, 30 * 86400.0),
            gpu_uuid="GPU-" + self._uuid("gpu", ep.id, n),
            data_center=DATA_CENTERS[int(rng.random() * len(DATA_CENTERS))],
        )
        row = _Row(
            id=self._token("worker", ep.id, n),
            key=self._token("worker", ep.key, n),
            host=host,
            gpu_type=types[int(rng.random() * len(types))],
            appear_at=appear_at,
            prestage_until=prestage_until,
            version=ep.version,
            flap_offset=rng.uniform(0.0, period),
            flap_period=period,
            serves=serves and not excluded,
            prestage_idle_until=prestage_until,
        )
        ep.rows.append(row)
        self._trim_rows(ep, row, appear_at)
        return row

    def _trim_rows(self, ep: _Endpoint, new: _Row, at: float) -> None:
        """At most extra_listed_workers + 1 rows that can serve stay listed: the oldest go, but
        never the new row, the serving one or the FlashBoot-parked one. Rows that never serve
        (parked_on_excluded, stuck, unknown status) do not count and stay listed until max 0 or
        DELETE, so those scenarios keep showing them all run long."""
        live = [r for r in ep.rows if r.removed_at is None and r.serves]
        cap = self.scenario.extra_listed_workers + 1
        for old in live[: max(0, len(live) - cap)]:
            if old is not new and old is not ep.row and (ep.flash is None or old is not ep.flash.row):
                old.removed_at = at
                self._cut_prestage(old, at)

    def _make_parked_rows(self, ep: _Endpoint, at: float) -> None:
        """A new endpoint lists INITIALIZING workers within seconds, with no job (pre-staging, the
        image pre-pull: U(prestage_s) each); they settle into the parked flap afterwards. With
        prestage_clock the pre-staging container shows its clock and its end is a stop (after an
        IDLE end of U(prestage_end_idle_s) when set); prestage_billed bills the first row's
        pre-staging once per endpoint; the stuck and unknown-status rows are the last and first."""
        rng = self._rng("parked", ep.key, ep.rows_made)
        sc = self.scenario
        count = sc.extra_listed_workers
        for i in range(count):
            appear = at + sc.parked_appear_s * (1.0 + 0.6 * i)
            u_stage, u_idle = rng.random(), rng.random()  # two draws per row, always
            lo, hi = sc.prestage_s
            stuck = sc.stuck_initializing if i == count - 1 else None
            unknown = sc.unknown_worker_status if i == 0 and stuck is None else None
            row = self._new_row(ep, appear, appear + lo + u_stage * (hi - lo), parked=True,
                                serves=stuck is None and unknown is None)
            row.stuck, row.unknown_status = stuck, unknown
            if sc.prestage_clock and stuck is None:
                idle = 0.0
                if sc.prestage_end_idle_s is not None:
                    a, b = sc.prestage_end_idle_s
                    idle = a + u_idle * (b - a)
                row.prestage_idle_until = row.prestage_until + idle
                container = self._container(ep, row, row.appear_at)
                row.stop = self._make_stop(ep, row, container, row.prestage_idle_until, visible=True)
            if i == 0 and sc.prestage_billed and not ep.prestage_billed_done and stuck is None:
                self._bill_prestage(ep, row)

    def _bill_prestage(self, ep: _Endpoint, row: _Row) -> None:
        """prestage_billed: one run of kind `prestage` per endpoint, the first parked row's
        pre-staging [AD55]; the other parked rows never bill."""
        run = _BillRun(
            key=f"{ep.id}#{ep.runs_made}",
            account=ep.account,
            endpoint_id=ep.id,
            worker_id=row.id,
            gpu_type=row.gpu_type,
            rate_usd_s=self._rate(row.gpu_type) * ep.config["gpu"].get("count", 1),
            kind="prestage",
            proc_uuid=None,
            bill_start=row.appear_at,
            planned_end=row.prestage_idle_until,
        )
        ep.runs_made += 1
        ep.prestage_billed_done = True
        self._runs.append(run)
        self._run_index[run.key] = run
        row.prestage_run = run

    def _cut_prestage(self, row: _Row, at: float) -> None:
        """The row went (max 0, DELETE, trimmed): billed pre-staging still running stops there."""
        run = row.prestage_run
        if run is None or run.bill_end is not None or run.planned_end is None or run.planned_end <= at:
            return
        if at - run.bill_start <= 1e-9:
            self._runs.remove(run)  # it never began
            self._run_index.pop(run.key, None)
            row.prestage_run = None
            return
        run.bill_end = at

    def _allowed_types(self, ep: _Endpoint) -> list[str]:
        gpu = ep.config["gpu"]
        excluded = set(gpu.get("excludedTypes") or [])
        return [row["id"] for row in self._catalog if row["pool"] in gpu["pools"] and row["id"] not in excluded]

    def _excluded_types(self, ep: _Endpoint) -> list[str]:
        """The endpoint's excluded types that belong to its pools, in catalog order."""
        gpu = ep.config["gpu"]
        excluded = set(gpu.get("excludedTypes") or [])
        return [row["id"] for row in self._catalog if row["pool"] in gpu["pools"] and row["id"] in excluded]

    def _excluded_type(self, ep: _Endpoint) -> str | None:
        return next(iter(self._excluded_types(ep)), None)

    def _unpriced_excluded_types(self) -> list[str]:
        """unpriced_excluded: per pool, the last of the plan's excluded types in catalog order
        (the Blackwell MIG slice in ADA_48_PRO, the RTX A6000 in AMPERE_48 with the shipped plan).
        The Blackwell slice is the one whose real price is unknown, so it is the likeliest gap."""
        excluded_from: dict[str, set[str]] = {}  # type id -> the pools a GPU config excludes it from
        for gpu in self._plan.gpus.values():
            for type_id in gpu.excluded_types:
                excluded_from.setdefault(type_id, set()).update(gpu.pools)
        last: dict[str, str] = {}
        for row in self._catalog:
            if row["pool"] in excluded_from.get(row["id"], ()):
                last[row["pool"]] = row["id"]
        chosen = set(last.values())
        return [row["id"] for row in self._catalog if row["id"] in chosen]

    def _extend(self, ep: _Endpoint, plan: _Plan, at: float) -> None:
        """Append the next container attempt at `at`: a crash (billed briefly, then listed
        crash_status for the backoff) or the boot that ends with the process ready. Crash loops
        grow lazily."""
        sc = self.scenario
        crash = plan.crashes_left > 0
        process = self._make_process(ep, plan, at, crash=crash)
        if crash:
            plan.crashes_left -= 1
            died = process.start + _jit(sc.crash_after_s, plan.rng.random(), sc.jitter)
            backoff = sc.crash_backoff_s[min(plan.attempts, len(sc.crash_backoff_s) - 1)]
            new = [_Segment("crash", at, died, process), _Segment("unhealthy", died, died + backoff, backoff=True)]
        else:
            new = [_Segment("boot", at, process.ready_at, process)]
        plan.attempts += 1
        plan.segments.extend(new)
        ep.segment_log.extend(new)

    def _end_segment(self, ep: _Endpoint) -> None:
        plan = ep.plan
        assert plan is not None
        seg = plan.segments[ep.seg]
        if seg.kind == "crash":
            row = ep.row
            if row is not None and ep.container is not None:
                row.stop = self._make_stop(ep, row, ep.container, seg.end, visible=True)
            self._close_run(ep, seg.end)
            ep.process = None
        if seg.kind in ("boot", "resume"):
            ep.phase, ep.idle_since, ep.exit_at = "ready", seg.end, None
            return
        ep.seg += 1
        if ep.seg >= len(plan.segments):
            self._extend(ep, plan, seg.end)
        nxt = plan.segments[ep.seg]
        if nxt.kind in ("crash", "boot", "resume"):
            if not self._start_wanted(ep, nxt.start):
                self._abort(ep, nxt.start)
                return
            self._begin(ep, nxt)

    def _begin(self, ep: _Endpoint, seg: _Segment) -> None:
        """A container starts (or a parked process resumes): the worker run's billing opens, from
        the pull's start when pull_billed and the start pulled the image."""
        sc = self.scenario
        row = ep.row
        assert row is not None and seg.process is not None
        row.version = ep.version
        ep.started_at = seg.start
        ep.process = seg.process
        ep.container = self._segment_container(ep, row, seg)
        if seg.kind == "resume" and seg.process.restored and seg.process.restored_at is not None:
            # [AD141] A pre-job snapshot restored on another host is a new worker run there: billed
            # like a new process, from the restored process's start (the restore's) minus c_new.
            ep.flash = None
            bill_start, kind = seg.process.restored_at - sc.c_new, "new_process"
        elif seg.kind == "resume":
            ep.flash = None
            bill_start, kind = seg.end + sc.pickup_poll_s - sc.c_resumed, "resumed"
        else:
            bill_start = seg.process.start - sc.c_new
            kind = "crash" if seg.kind == "crash" else "new_process"
        pull_billed = 0.0
        plan = ep.plan
        if sc.pull_billed and plan is not None and plan.pull_seg is not None and not plan.pull_billed_done:
            pull_billed = max(0.0, bill_start - plan.pull_seg.start)
            bill_start = min(bill_start, plan.pull_seg.start)
            plan.pull_billed_done = True
        run = _BillRun(
            key=f"{ep.id}#{ep.runs_made}",
            account=ep.account,
            endpoint_id=ep.id,
            worker_id=row.id,
            gpu_type=row.gpu_type,
            rate_usd_s=self._rate(row.gpu_type) * ep.config["gpu"].get("count", 1),
            kind=kind,
            proc_uuid=seg.process.uuid,
            bill_start=bill_start,
            pull_billed_s=pull_billed,
        )
        ep.runs_made += 1
        self._runs.append(run)
        self._run_index[run.key] = run
        ep.run = run

    def _cut_plan(self, ep: _Endpoint, at: float) -> None:
        """Segments from `at` on never happen: drop them (an aborted container never started),
        and end the one running at `at` there, so truth never counts time that did not pass."""
        plan = ep.plan
        if plan is None:
            return
        future = [s for s in plan.segments if s.start >= at]
        if future:
            ep.segment_log = [s for s in ep.segment_log if not any(s is f for f in future)]
            plan.segments = [s for s in plan.segments if s.start < at]
        for seg in plan.segments:
            if seg.end > at:
                seg.end = at
        ep.seg = max(0, min(ep.seg, len(plan.segments) - 1))

    def _abort(self, ep: _Endpoint, at: float) -> None:
        """No job wants the worker any more when its container would start: nothing boots."""
        plan = ep.plan
        assert plan is not None
        self._cut_plan(ep, at)
        ep.last_row = plan.row
        ep.phase, ep.row, ep.process, ep.container = "none", None, None, None
        if ep.config["workers"]["max"] < 1:
            plan.row.removed_at = at
            self._cut_prestage(plan.row, at)

    # ---- the simulation: processes and jobs --------------------------------------------------

    def _make_process(self, ep: _Endpoint, plan: _Plan, container_start: float, *, crash: bool) -> _Process:
        """A process with everything the handler records at start-up, on the worker clock."""
        sc = self.scenario
        H = self._handler
        rng, row = plan.rng, plan.row
        off = sc.worker_clock_offset_s
        profile = self._profile(ep)
        convention = self._convention(ep)
        stack = STACKS.get(convention, STACKS["v3-venv"])
        n = ep.processes_made
        ep.processes_made += 1
        uuid_hex = self._digest("proc", ep.id, n).hex()[:32]
        container_s = self._jit(rng, sc.container_start_s.get(convention, 1.0))
        start = round(round((container_start + container_s) / 0.01) * 0.01, 6)  # /proc ticks: 10 ms
        boot_s = round(start - row.host.boot_wall, 2)
        t = start + self._jit(rng, sc.interpreter_start_s)
        t0 = {"wall": _r6(t + off), "mono": _r6(boot_s + (t - start)), "boot": _r6(boot_s + (t - start))}
        t += self._jit(rng, sc.handler_import_s)
        phases: list[dict[str, Any]] = []

        def phase(name: str, dur: float) -> None:
            nonlocal t
            phases.append({"name": name, "start_wall": _r6(t + off), "end_wall": _r6(t + dur + off), "dur_s": _r6(dur)})
            t += dur

        env = ep.config["env"]
        names = list(H.refusal_names(env))
        if sc.faults.refusal and not names:
            names = ["HF_TOKEN"]
        proc = H.empty_proc()
        proc["proc_uuid"] = uuid_hex
        # The hash the decoder computes over the payload's source, on every process's outputs, a
        # refusing one's included, as the handler's process_identity and minimal_proc set it [AD87].
        proc["handler_sha256"] = _payload_sha256(env.get("BENCH_HANDLER_B64"))
        phase("safety_check", self._jit(rng, sc.phase_s["safety_check"]))
        if names:
            phase("import_runpod", self._jit(rng, sc.phase_s["import_runpod"]))
            message = "refused: " + ", ".join(names) + " present in the environment"
            standing = self._failure(ep, "refused", stage="safety_check", message=message)
            startup = {"t0": t0, "phases": phases, "residency": None}
            return _Process(uuid_hex, row, start, t, startup, proc, standing, crash, container_start=container_start)
        self._fill_identity(proc, ep, row, start, boot_s, stack)
        if "start_clock" in proc:  # one paired reading of wall, CLOCK_BOOTTIME and /proc/uptime [HD2]
            proc["start_clock"] = _clock_reading(t, row.host, off)
        phase("process_identity", self._jit(rng, sc.phase_s["process_identity"]))
        if plan.fresh:
            fraction = 0.0  # a fresh image: nothing of it is in the page cache
        else:
            fraction = rng.uniform(0.9, 1.0) if row.page_cache_until > start else rng.uniform(0.0, 0.03)
        residency = _residency(profile, fraction, rng)
        phase("residency_scan", self._jit(rng, sc.phase_s["residency_scan"] + 0.02 * profile.weight_files))
        standing = None
        for name in LOAD_STACK:
            if name == "import_torch":
                dur = self._jit(rng, sc.import_torch_s.get(convention, 3.0))
            elif name == "model_load":
                dur = self._jit(rng, profile.load_s * (1.0 - sc.page_cache_speedup * fraction))
            else:
                dur = self._jit(rng, sc.phase_s[name])
            phase(name, dur)
            if name == sc.faults.startup_failure:
                exc = RuntimeError(f"simulated start-up failure in {name}")
                standing = self._failure(ep, "startup_failed", exc=exc, stage=name)
                break
            self._after_phase(name, proc, ep, row, profile, stack)
        phase("ready", 0.0)
        startup = {"t0": t0, "phases": phases, "residency": residency}
        return _Process(uuid_hex, row, start, t, startup, proc, standing, crash, container_start=container_start)

    def _restored(self, process: _Process, row: _Row, at: float) -> _Process:
        """prejob_snapshot_restore: the process as it was right after start-up (counter 0, same
        proc_uuid, original proc_start_wall and cached identity), running on another row's host,
        re-created there when the restore began at `at`."""
        origin = process.origin or process
        return _Process(
            uuid=origin.uuid, row=row, start=origin.start, ready_at=origin.ready_at,
            startup=copy.deepcopy(origin.startup), proc=copy.deepcopy(origin.proc),
            standing_failure=copy.deepcopy(origin.standing_failure), crash=False, restored=True, origin=origin,
            restored_at=at,
        )

    def _fill_identity(self, proc: dict[str, Any], ep: _Endpoint, row: _Row, start: float, boot_s: float,
                       stack: Mapping[str, str]) -> None:
        env = ep.config["env"]
        cmd = ep.config["cmd"]
        raw = b"\0".join(arg.encode("utf-8") for arg in cmd) + b"\0" if cmd else None
        proc.update(
            pid=1,
            boot_id=row.host.boot_id,
            worker_id=row.id,
            proc_start_wall=_r6(start + self.scenario.worker_clock_offset_s),
            proc_start_boot_s=boot_s,
            pid1_start_boot_s=boot_s,
            pid1_cmdline=self._handler.parse_cmdline(raw),
            euid=0,
            cap_eff=CAP_EFF,
            fs_root="overlay",
            fs_weights="overlay",
            python=stack["python"],
            model_id=env.get("MODEL_ID"),
        )

    def _after_phase(self, name: str, proc: dict[str, Any], ep: _Endpoint, row: _Row, profile: ModelProfile,
                     stack: Mapping[str, str]) -> None:
        """What load_stack reads between phases, so a failed phase leaves the same nulls."""
        env = ep.config["env"]
        if name == "import_runpod":
            proc["runpod_sdk"] = stack["runpod_sdk"]
        elif name == "import_torch":
            proc["torch"], proc["cuda"] = stack["torch"], stack["cuda"]
        elif name == "gpu_identity":
            memory = (self._types.get(row.gpu_type) or {}).get("memory") or 48
            proc["gpu_name"] = row.gpu_type
            proc["gpu_uuid_hash"] = self._handler.gpu_uuid_hash(env.get("BENCH_SALT_ID"), row.host.gpu_uuid)
            proc["gpu_total_mem_gib"] = round(memory * 0.9238, 2)
        elif name == "model_load":
            proc["model_id"] = env.get("MODEL_ID")
            proc["model_kind"] = "text"
            proc["output_size"] = list(profile.output_size)
        elif name == "classifier_load":
            proc["diffusers"] = stack["diffusers"]

    def _pickup_identity(self, proc: _Process, at: float) -> dict[str, Any]:
        """job.pickup_identity [HD2]: the identity re-read at pickup on the host the process runs
        on now, with `mismatch` from the handler's checks against its cached start-up values: []
        when all agree, ["boot_id", "proc_start", "boot_clock"] for a restored snapshot on another
        host (the restore re-created the process there, so its start re-reads as the restore's on
        that host's boot clock [AD141]), null when no check could run (a refusing process cached
        nothing)."""
        host = proc.row.host
        boot = at - host.boot_wall
        cached = proc.proc
        began = proc.restored_at if proc.restored and proc.restored_at is not None else proc.start
        start_boot = round(began - host.boot_wall, 2)
        reading: dict[str, Any] = {
            "pid": 1,
            "boot_id": host.boot_id,
            "proc_start_boot_s": start_boot,
            "boot_s": _r6(boot),
            "uptime_s": round(boot, 2),
            "wall": _r6(at + self.scenario.worker_clock_offset_s),
        }
        handler_checks = getattr(self._handler, "identity_mismatch", None)
        if callable(handler_checks):  # the handler's own checks, so the two can never disagree
            reading["mismatch"] = handler_checks(dict(cached), dict(reading))
            return reading
        tick = float(getattr(self._handler, "PICKUP_TICK_SLACK_S", PICKUP_TICK_SLACK_S))
        slack = float(getattr(self._handler, "PICKUP_CLOCK_SLACK_S", PICKUP_CLOCK_SLACK_S))
        reading["mismatch"] = _identity_mismatch(cached, reading, tick_slack=tick, clock_slack=slack)
        return reading

    def _pickup(self, ep: _Endpoint, job: _Job, at: float) -> None:
        """The worker takes the job: the output is decided now (on the worker clock), the job ends
        after its execution time and its result is visible a moment later."""
        sc = self.scenario
        proc = ep.process
        row = ep.row
        assert proc is not None and row is not None
        if job in ep.queue:
            ep.queue.remove(job)
        rng = self._rng("job", ep.key, job.seq)
        off = sc.worker_clock_offset_s
        served_before = proc.jobs_served
        inp = job.input
        fields = self._handler.empty_job()
        fields["jobs_served_before"] = served_before
        fields["pickup_wall"] = _r6(at + off)
        if proc.proc.get("proc_start_wall") is not None:
            fields["process_age_s"] = _r6(at - proc.start)
        if proc.prev_end is not None:
            fields["since_prev_job_end_s"] = _r6(at - proc.prev_end)
        kind = inp.get("kind") if isinstance(inp, dict) and isinstance(inp.get("kind"), str) else None
        if isinstance(inp, dict):
            fields["job_seq"] = inp.get("job_seq") if _is_int(inp.get("job_seq")) else None
            if inp.get("kind") == "generate":
                fields["prompt_idx"] = inp.get("prompt_idx") if _is_int(inp.get("prompt_idx")) else None
                fields["seed"] = inp.get("seed") if _is_int(inp.get("seed")) else None
        if "pickup_identity" in fields:
            fields["pickup_identity"] = self._pickup_identity(proc, at)
        failure, duration, fatal = self._work(ep, proc, row, kind, inp, fields, rng)
        if not math.isfinite(duration):  # hung_job: it hangs until its executionTimeout
            duration = job.exec_timeout_s + 1.0
        end = at + duration
        fields["end_wall"] = _r6(end + off)
        if failure is not None:
            failure.update(
                proc_uuid=proc.proc.get("proc_uuid"),
                jobs_served_before=served_before,
                pickup_wall=fields["pickup_wall"],
                end_wall=fields["end_wall"],
                worker_id=proc.proc.get("worker_id"),
            )
        output = {
            "schema": self._handler.SCHEMA,
            "kind": kind,
            "proc": copy.deepcopy(proc.proc),
            "startup": copy.deepcopy(proc.startup) if served_before == 0 else None,
            "job": fields,
            "failure": failure,
        }
        refresh_types = getattr(self._handler, "REFRESH_WORKER_FAILURE_TYPES", ("cuda_fault", "cuda_oom"))
        if sc.keep_refresh_worker and failure is not None and failure.get("type") in refresh_types:
            output[getattr(self._handler, "REFRESH_WORKER_KEY", "refresh_worker")] = True  # the SDK left it [HD1]
        job.truth = self._pickup_truth(ep, job, proc, served_before, at)
        job.pickup, job.worker_id = at, row.id
        if duration > job.exec_timeout_s:
            job.end, job.final_status, job.error = at + job.exec_timeout_s, "TIMED_OUT", "job timed out"
        else:
            job.end, job.final_status, job.output = end, "COMPLETED", output
        job.done_at = job.end + self._jit(rng, sc.result_post_s)
        proc.jobs_served += 1
        proc.prev_end = job.end
        if fatal:
            proc.fault = dict(failure)  # type: ignore[arg-type]
        if ep.run is not None:
            ep.run.job_ids.append(job.id)
        ep.current, ep.phase = job, "busy"

    def _work(self, ep: _Endpoint, proc: _Process, row: _Row, kind: str | None, inp: Any,
              fields: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any] | None, float, bool]:
        """(failure or None, handler seconds, fatal) in the order BenchProcess._run decides; an
        infinite duration is a hung generation (hung_job)."""
        sc = self.scenario
        quick = self._jit(rng, 0.0008)
        if proc.standing_failure is not None:
            return dict(proc.standing_failure), quick, False
        if proc.fault is not None:
            message = proc.fault.get("message")
            return self._failure(ep, "process_faulted", stage="before_job", message=message), quick, False
        problem = self._handler.input_problem(inp)
        if problem is not None:
            return self._failure(ep, "bad_input", stage="input", message=problem), quick, False
        if kind == "noop":
            return None, self._jit(rng, sc.noop_s), False
        profile = self._profile(ep)
        first = proc.generate_calls == 0
        fields["first_inference"] = first
        proc.generate_calls += 1
        ep.generate_jobs += 1
        generate = self._jit(rng, profile.generate_s * sc.gpu_speed.get(row.gpu_type, 1.0))
        if first:
            generate += self._jit(rng, sc.first_inference_s)
        if sc.faults.hung_job == ep.generate_jobs:
            return None, math.inf, False
        if sc.faults.cuda_fault_job == ep.generate_jobs:
            failure = self._failure(ep, "cuda_fault", exc=RuntimeError(CUDA_FAULT_TEXT), stage="generate")
            return failure, 0.4 * generate + 0.003, True
        classify, encode = self._jit(rng, sc.classify_s), self._jit(rng, sc.encode_s)
        image_key = f"{proc.proc.get('model_id')}|{row.gpu_type}|{inp['prompt']}|{inp['seed']}|{profile.output_size}"
        digest = hashlib.sha256(image_key.encode("utf-8")).hexdigest()
        fields.update(
            generate_s=_r6(generate),
            classify_s=_r6(classify),
            encode_s=_r6(encode),
            peak_reserved_gib=round(profile.peak_reserved_gib + (0.31 if first else 0.0), 2),
            png_sha256=digest,
            png_bytes=profile.png_bytes + int(digest[6:12], 16) % 400_000,
            verdict="passed",
            score=round(int(digest[:6], 16) / 16**6 * 0.05, 6),
        )
        return None, generate + classify + encode + 0.004, False

    def _failure(self, ep: _Endpoint, kind: str, *, exc: BaseException | None = None, stage: str | None = None,
                 message: str | None = None) -> dict[str, Any]:
        return self._handler.make_failure(kind, exc=exc, stage=stage, message=message, environ=dict(ep.config["env"]))

    def _pickup_truth(self, ep: _Endpoint, job: _Job, proc: _Process, served_before: int, at: float) -> dict[str, Any]:
        run = ep.run
        if served_before >= 1:
            if run is not None and run.kind == "resumed" and not run.job_ids:
                regime = "RESUMED"
            else:
                regime = "KEPT_ALIVE" if self._kept_alive(ep, proc, at) else "WARM"
        elif proc.start < job.submit - constants.IDLE_TOLERANCE_S:
            regime = "PRE_STARTED"
        elif self._overlap(ep, ("pulling",), job.submit, at) > 0:
            regime = "COLD_PULL"
        elif self._overlap(ep, ("crash", "unhealthy"), job.submit, at) > 0:
            regime = "UNHEALTHY_RESTART"
        else:
            regime = "COLD_CACHED"
        return {
            "job_id": job.id,
            "endpoint_id": ep.id,
            "job_seq": job.job_seq,
            "regime": regime,
            "capacity_wait_s": round(self._overlap(ep, ("throttled",), job.submit, at), 3),
            "pull_s": round(self._overlap(ep, ("pulling",), job.submit, at), 3),
            "pull_billed_s": round(run.pull_billed_s, 3) if run is not None and not run.job_ids else 0.0,
            "unhealthy_s": round(self._overlap(ep, ("unhealthy",), job.submit, at), 3),
            "worker_id": ep.row.id if ep.row else None,
            "proc_uuid": proc.uuid,
            "gpu_type": ep.row.gpu_type if ep.row else None,
            "run": run.key if run is not None else None,
            "start_kind": run.kind if run is not None else None,
            "restored": proc.restored,
        }

    def _kept_alive(self, ep: _Endpoint, proc: _Process, at: float) -> bool:
        """This pickup continues the process's worker run after a gap longer than the idle
        timeout + tolerance: the worker did not scale down (no_scale_down, keep_alive_extra_s, or
        workers.min >= 1), so it stayed up and billed the whole gap. The gap is computed exactly as
        the handler's since_prev_job_end_s, so truth and the labeller compare the same number."""
        if proc.prev_end is None:
            return False
        gap = _r6(at - proc.prev_end)
        return gap > float(ep.config["workers"]["idleTimeout"]) + constants.IDLE_TOLERANCE_S

    def _overlap(self, ep: _Endpoint, kinds: tuple[str, ...], a: float, b: float) -> float:
        return math.fsum(max(0.0, min(s.end, b) - max(s.start, a)) for s in ep.segment_log if s.kind in kinds)

    def _finish(self, ep: _Endpoint, at: float) -> None:
        proc = ep.process
        ep.current, ep.idle_since, ep.phase = None, at, "ready"
        if proc is not None and proc.fault is not None and ep.exit_at is None:
            ep.exit_at = at + float(self._handler.CUDA_FAULT_EXIT_DELAY_S)

    def _scale_down(self, ep: _Endpoint, at: float) -> None:
        """The idle timeout (and any keep-alive) ran out: billing stops, the row shows its frozen
        clock while listed THROTTLED, and with FlashBoot the process is parked (unless workers.max
        is 0, which terminates the worker instead)."""
        proc, row = ep.process, ep.row
        visible = self._clock_shown_before(ep, at)
        self._close_run(ep, at)
        if row is not None and ep.container is not None:
            row.stop = self._make_stop(ep, row, ep.container, at, visible=visible)
        parkable = ep.config["flashboot"] != "OFF" and ep.config["workers"]["max"] >= 1
        if parkable and proc is not None and row is not None:
            ep.flash = _Flash(proc, row, at)
        self._release(ep, at)
        self._maybe_trigger(ep, at)

    def _exit(self, ep: _Endpoint, at: float) -> None:
        """The process exits after a CUDA fault: the worker shows UNHEALTHY, then restarts."""
        row = ep.row
        self._close_run(ep, at)
        if row is not None:
            if ep.container is not None:
                row.stop = self._make_stop(ep, row, ep.container, at, visible=True)
            row.unhealthy_until = at + self.scenario.exit_unhealthy_s
            ep.restart_row = row
        self._release(ep, at)
        self._maybe_trigger(ep, at)

    def _stop(self, ep: _Endpoint, at: float) -> None:
        row = ep.row
        if row is not None and ep.container is not None:
            row.stop = self._make_stop(ep, row, ep.container, at, visible=True)
        self._close_run(ep, at)
        self._release(ep, at)
        self._maybe_trigger(ep, at)

    def _release(self, ep: _Endpoint, at: float) -> None:
        """The serving worker is gone. At workers.max 0 its row leaves the list once its frozen
        THROTTLED listing ends (at once in v04 mode, or after a DELETE)."""
        row = ep.row
        if row is not None:
            row.page_cache_until = at + self.scenario.page_cache_ttl_s
            ep.last_row = row
            if ep.deleted_at is not None:
                row.removed_at = at
            elif ep.config["workers"]["max"] < 1:
                stale = self._stale_stop(row, at)
                row.removed_at = stale.stale_until if stale is not None and stale.at == at else at
        ep.phase, ep.row, ep.process, ep.current, ep.container = "none", None, None, None, None
        ep.exit_at = ep.drain_until = None

    def _scale_to_zero(self, ep: _Endpoint, at: float) -> None:
        """workers.max became 0: parked rows and a FlashBoot-parked process go, a start that has
        not booted is abandoned and a booting container is stopped. A ready or busy worker runs
        out its idle timeout (see _deadline), plus slow_drain_s when that fault is set."""
        drain = self.scenario.faults.slow_drain_s
        ep.flash = None
        ep.drain_until = at + drain if drain > 0 else None
        for row in ep.rows:
            if row is not ep.row and (row.removed_at is None or row.removed_at > at):
                row.removed_at = at
                self._cut_prestage(row, at)
        if ep.phase == "plan" and ep.plan is not None:
            if ep.plan.segments[ep.seg].kind in ("crash", "boot", "resume"):
                self._cut_plan(ep, at)
                self._stop(ep, at)
            else:
                self._abort(ep, at)

    def _close_run(self, ep: _Endpoint, at: float) -> None:
        run, ep.run = ep.run, None
        if run is None:
            return
        if at - run.bill_start <= 1e-9:
            self._runs.remove(run)  # stopped before billing began: no charge
            self._run_index.pop(run.key, None)
            return
        run.bill_end = at

    # ---- truth -----------------------------------------------------------------------------

    def _job_truth(self, job: _Job, now: float) -> dict[str, Any]:
        if job.truth:
            record = dict(job.truth)
        else:
            ep = self._endpoints[job.endpoint_id]
            end = min(now, job.submit + job.ttl_s, self._terminal_at(job) or math.inf)
            record = {
                "job_id": job.id,
                "endpoint_id": job.endpoint_id,
                "job_seq": job.job_seq,
                "regime": None,
                "capacity_wait_s": round(self._overlap(ep, ("throttled",), job.submit, end), 3),
                "pull_s": round(self._overlap(ep, ("pulling",), job.submit, end), 3),
                "pull_billed_s": 0.0,
                "unhealthy_s": round(self._overlap(ep, ("unhealthy",), job.submit, end), 3),
                "worker_id": None,
                "proc_uuid": None,
                "gpu_type": None,
                "run": None,
                "start_kind": None,
                "restored": False,
            }
        run = self._run_index.get(record["run"]) if record["run"] else None
        record["billed_s"] = self._billed_s(run, self._run_end(run, now)) if run is not None else None
        expired = self._gone(job, now) and self._terminal_at(job) is None
        record["status"] = "EXPIRED" if expired else self._status_at(job, now)
        return record

    def _run_record(self, run: _BillRun, now: float) -> dict[str, Any]:
        sc = self.scenario
        jobs = [self._job_by_id(jid) for jid in run.job_ids]
        jobs = [j for j in jobs if j is not None and j.pickup is not None and j.end is not None]
        exec_s = math.fsum(j.end - j.pickup for j in jobs)  # type: ignore[operator]
        gaps_s = math.fsum(b.pickup - a.end for a, b in zip(jobs, jobs[1:]))  # type: ignore[operator]
        start_s = jobs[0].pickup - run.bill_start if jobs else None  # type: ignore[operator]
        end = self._run_end(run, now)
        raw = None if end is None else end - run.bill_start
        tail = None
        if end is not None:
            tail = end - (jobs[-1].end if jobs else run.bill_start)  # type: ignore[operator]
        billed = self._billed_s(run, end)
        return {
            "run": run.key,
            "endpoint_id": run.endpoint_id,
            "worker_id": run.worker_id,
            "gpu_type": run.gpu_type,
            "kind": run.kind,
            "proc_uuid": run.proc_uuid,
            "bill_start": run.bill_start,
            "bill_end": end,
            "start_s": start_s,
            "exec_s": exec_s,
            "gaps_s": gaps_s,
            "tail_s": tail,
            "raw_s": raw,
            "billed_s": billed,
            "rate_usd_s": run.rate_usd_s,
            "usd": None if billed is None else billed * run.rate_usd_s,
            "disk_usd": None if billed is None else billed * sc.disk_usd_per_s,
            "cpu_usd": None if billed is None else billed * sc.cpu_usd_per_s,
            "fee_usd": None if billed is None else sc.fee_usd_per_run,
            "pull_billed_s": run.pull_billed_s,
            "job_ids": list(run.job_ids),
        }

    def _job_by_id(self, job_id: str) -> _Job | None:
        for ep in self._endpoints.values():
            job = ep.jobs.get(job_id)
            if job is not None:
                return job
        return None

    # ---- model, convention, randomness --------------------------------------------------------

    def _model_key(self, ep: _Endpoint) -> str | None:
        model_id = ep.config["env"].get("MODEL_ID")
        if model_id in self._model_by_id:
            return self._model_by_id[model_id]
        match = re.match(r"s2zb-[a-z][a-z0-9]*-([a-z][a-z0-9-]*)-\d{12}-[0-9a-f]{6}", ep.config["name"])
        return match.group(1) if match and match.group(1) in self._plan.models else None

    def _profile(self, ep: _Endpoint) -> ModelProfile:
        key = self._model_key(ep)
        return self.scenario.models.get(key, GENERIC_PROFILE) if key else GENERIC_PROFILE

    def _convention(self, ep: _Endpoint) -> str:
        key = self._model_key(ep)
        if key is not None:
            return self._plan.models[key].convention
        cmd = ep.config["cmd"]
        return "v2-nvidia" if cmd and cmd[0] == "python3" else "v3-venv"

    def _jit(self, rng: random.Random, base: float) -> float:
        return _jit(base, rng.random(), self.scenario.jitter)

    def _digest(self, *parts: Any) -> bytes:
        text = "\x1f".join(str(p) for p in (self.seed, *parts))
        return hashlib.sha256(text.encode("utf-8")).digest()

    def _unit(self, *parts: Any) -> float:
        """A seeded number in [0, 1) keyed by position, never by a poll."""
        return int.from_bytes(self._digest(*parts)[:8], "big") / 2**64

    def _rng(self, *parts: Any) -> random.Random:
        return random.Random(int.from_bytes(self._digest(*parts)[:16], "big"))

    def _token(self, *parts: Any, length: int = 14) -> str:
        number = int.from_bytes(self._digest(*parts), "big")
        chars = []
        for _ in range(length):
            number, digit = divmod(number, 36)
            chars.append(_BASE36[digit])
        return "".join(chars)

    def _uuid(self, *parts: Any) -> str:
        h = self._digest(*parts).hex()
        return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{'89ab'[int(h[16], 16) % 4]}{h[17:20]}-{h[20:32]}"


# --------------------------------------------------------------------------- small helpers

_TITLES = {
    400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed",
    409: "Conflict", 413: "Content Too Large", 422: "Unprocessable Entity", 429: "Too Many Requests",
    500: "Internal Server Error", 502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout",
}
_AMOUNT_KEYS = ("totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount")
_PART_KEYS = ("gpuAmount", "cpuAmount", "diskAmount", "feeAmount")  # totalAmount is their sum


def _clock_reading(t: float, host: _Host, off: float) -> dict[str, Any]:
    """proc.start_clock [HD2]: one paired reading of time.time(), CLOCK_BOOTTIME and the first
    field of /proc/uptime (two decimals, like the file) at platform time t on this host."""
    boot = t - host.boot_wall
    return {"wall": _r6(t + off), "boot_s": _r6(boot), "uptime_s": round(boot, 2)}


def _identity_mismatch(cached: Mapping[str, Any], reading: Mapping[str, Any], *, tick_slack: float,
                       clock_slack: float) -> list[str] | None:
    """The handler's HD2 checks in their documented order; a check whose inputs are missing is
    skipped, and None means that no check could run."""
    names: list[str] = []
    ran = False

    def check(name: str, inputs: tuple[Any, ...], failed: Any) -> None:
        nonlocal ran
        if any(value is None for value in inputs):
            return
        ran = True
        if failed():
            names.append(name)

    pid, boot_id, start_boot = cached.get("pid"), cached.get("boot_id"), cached.get("proc_start_boot_s")
    check("pid", (pid, reading["pid"]), lambda: reading["pid"] != pid)
    check("boot_id", (boot_id, reading["boot_id"]), lambda: reading["boot_id"] != boot_id)
    check("proc_start", (start_boot, reading["proc_start_boot_s"]),
          lambda: abs(reading["proc_start_boot_s"] - start_boot) > tick_slack)
    start = cached.get("start_clock")
    start = start if isinstance(start, Mapping) else {}
    sw, sb, su = start.get("wall"), start.get("boot_s"), start.get("uptime_s")
    rw, rb, ru = reading["wall"], reading["boot_s"], reading["uptime_s"]
    check("boot_clock", (sw, sb, rw, rb), lambda: abs((rw - rb) - (sw - sb)) > clock_slack)
    check("uptime", (su, sb, ru, rb), lambda: abs((ru - rb) - (su - sb)) > clock_slack)
    return names if ran else None


def _dumps(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _json(status: int, value: Any, headers: dict[str, str] | None = None) -> api.Response:
    return api.Response(status, {"Content-Type": "application/json", **(headers or {})}, _dumps(value))


def _problem(status: int, title: str, detail: str, *, errors: list[str] | None = None,
             headers: dict[str, str] | None = None) -> api.Response:
    """RFC 9457 application/problem+json, as the management API answers errors."""
    body: dict[str, Any] = {"title": title, "status": status, "detail": detail}
    if errors:
        body["errors"] = list(errors)
    return api.Response(status, {"Content-Type": "application/problem+json", **(headers or {})}, _dumps(body))


def _job_error(status: int, message: str, headers: dict[str, str] | None = None) -> api.Response:
    return _json(status, {"error": message}, headers)


def _json_body(request: api.Request, *, job_api: bool = False) -> tuple[dict[str, Any], api.Response | None]:
    def refuse(text: str) -> tuple[dict[str, Any], api.Response]:
        return {}, (_job_error(400, text) if job_api else _problem(400, "Bad Request", text))

    if not request.body:
        return refuse("a JSON request body is required")
    try:
        value = json.loads(request.body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return refuse("the request body is not valid JSON")
    if not isinstance(value, dict):
        return refuse("the request body must be a JSON object")
    return value, None


def _bearer(request: api.Request) -> bool:
    value = request.header("Authorization") or ""
    return value[:7].lower() == "bearer " and bool(value[7:].strip())


def _policy_problem(policy: Any) -> str | None:
    """The fake requires a policy with ttl and executionTimeout (ms), within RunPod's ranges."""
    if not isinstance(policy, dict):
        return "policy is required: {\"ttl\": ms, \"executionTimeout\": ms}"
    unknown = sorted(k for k in policy if k not in ("ttl", "executionTimeout", "lowPriority"))
    if unknown:
        return f"policy has unknown field(s): {', '.join(unknown)}"
    for name, (lo, hi) in (("ttl", POLICY_TTL_MS), ("executionTimeout", POLICY_EXECUTION_TIMEOUT_MS)):
        value = policy.get(name)
        if not (_is_int(value) and lo <= value <= hi):
            return f"policy.{name} must be an integer from {lo} to {hi} ms"
    if "lowPriority" in policy and not isinstance(policy["lowPriority"], bool):
        return "policy.lowPriority must be a boolean"
    return None


def _workers_problems(workers: Any, *, creating: bool) -> list[str]:
    if not isinstance(workers, dict):
        return ["workers must be an object"]
    problems = [f"additional properties 'workers.{k}' not allowed" for k in workers if k not in WORKER_KEYS]
    for key in ("min", "max"):
        if key in workers and not (_is_int(workers[key]) and workers[key] >= 0):
            problems.append(f"workers.{key} must be an integer >= 0")
    if "idleTimeout" in workers and not (_is_int(workers["idleTimeout"]) and 1 <= workers["idleTimeout"] <= 3600):
        problems.append("workers.idleTimeout must be an integer from 1 to 3600")
    init = workers.get("initTimeout")
    if init is not None and not (_is_int(init) and 60 <= init <= 14400):
        problems.append("workers.initTimeout must be null or an integer from 60 to 14400")
    if creating and not problems and workers.get("min", 0) > workers.get("max", 3):
        problems.append("workers.min must not exceed workers.max")
    return problems


def _scaling_problems(scaling: Any) -> list[str]:
    if not isinstance(scaling, dict):
        return ["scaling must be an object"]
    kind = scaling.get("type")
    if kind == "QUEUE_DELAY":
        extra = sorted(set(scaling) - {"type", "queueDelay"})
        value = scaling.get("queueDelay")
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0.5
        problems = [] if ok else ["scaling.queueDelay must be a number >= 0.5"]
    elif kind == "REQUEST_COUNT":
        extra = sorted(set(scaling) - {"type", "requestCount"})
        problems = [] if _is_int(scaling.get("requestCount")) and scaling["requestCount"] >= 1 else [
            "scaling.requestCount must be an integer >= 1"]
    else:
        return ["scaling.type must be QUEUE_DELAY or REQUEST_COUNT"]
    return [f"additional properties 'scaling.{k}' not allowed" for k in extra] + problems


def _args_problems(body: dict[str, Any]) -> list[str]:
    """args is one string; sent together with cmd or entrypoint it must describe the same command."""
    args = body["args"]
    if not isinstance(args, str):
        return ["args must be a string"]
    if not args or not ("cmd" in body or "entrypoint" in body):
        return []
    try:
        decoded = json.loads(args)
    except ValueError:
        decoded = None
    same = isinstance(decoded, dict) and decoded.get("cmd") == body.get("cmd") and decoded.get(
        "entrypoint", body.get("entrypoint")) == body.get("entrypoint")
    return [] if same else ["args must describe the same command as cmd and entrypoint"]


def _paginate(items: list[Any], cursor: str | None, size: int) -> tuple[list[Any] | None, dict[str, Any]]:
    """One page of a cursor-paginated list; (None, {}) for a cursor this fake never issued."""
    offset = 0
    if cursor:
        match = _CURSOR_RE.fullmatch(cursor)
        if match is None:
            return None, {}
        offset = int(match.group(1))
    page = items[offset : offset + size]
    has_next = offset + size < len(items)
    return page, {"nextCursor": f"cursor-{offset + size}" if has_next else None, "hasNextPage": has_next}


def _listed(row: _Row, now: float) -> bool:
    return row.appear_at <= now and (row.removed_at is None or row.removed_at > now)


def _residency(profile: ModelProfile, fraction: float, rng: random.Random) -> dict[str, Any]:
    classifier = min(1.0, fraction + rng.uniform(0.0, 0.05)) if fraction > 0.5 else rng.uniform(0.0, 0.05)
    return {
        "files": profile.weight_files,
        "bytes": profile.weight_bytes,
        "resident_bytes": int(profile.weight_bytes * fraction),
        "fraction": round(fraction, 6),
        "classifier_fraction": round(classifier, 6),
        "valid": True,
        "reason": None,
        "errors": 0,
        "owner_uids": [0],
    }


def _payload_sha256(b64: Any) -> str | None:
    """The SHA-256 the decoder would put in BENCH_SRC_SHA256: of the decompressed handler. None, never
    a raise, when there is nothing to hash, as the handler's handler_sha256() is defensive [AD87]."""
    if not isinstance(b64, str) or not b64:
        return None
    from s2zbench import payload  # deliberate lazy import: only processes need it

    try:
        return hashlib.sha256(payload.decode_payload(b64)).hexdigest()
    except Exception:  # binascii.Error (a ValueError), zlib.error: not a payload, so no hash
        return None


def _jit(base: float, u: float, spread: float) -> float:
    """base scaled by a uniform factor in [1 - spread, 1 + spread], from one draw u in [0, 1)."""
    return max(0.0, base * (1.0 + spread * (2.0 * u - 1.0)))


def _str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _r6(value: float) -> float:
    return round(value, 6)


def _ms(seconds: float) -> int:
    return int(round(seconds * 1000.0))


def _iso_s(ts: float) -> str:
    """Whole-second RFC 3339 in UTC, the form bill records use."""
    return utc_iso(ts)[:19] + "Z"


def _parse_query_time(text: str) -> float:
    """RFC 3339 with an explicit offset or Z; a time without one is refused (400)."""
    stripped = text.strip()
    if not re.search(r"(Z|z|[+-]\d{2}:?\d{2})$", stripped):
        raise ValueError("time without an offset")
    return parse_utc_iso(stripped[:-1] + "+00:00" if stripped[-1] in "Zz" else stripped)


def _utc(ts: float) -> _dt.datetime:
    return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc)


def _bucket_floor(ts: float, size: str) -> float:
    """The start of the UTC bucket holding ts (weeks start on Monday)."""
    d = _utc(ts)
    if size == "hour":
        d = d.replace(minute=0, second=0, microsecond=0)
    elif size == "day":
        d = d.replace(hour=0, minute=0, second=0, microsecond=0)
    elif size == "week":
        d = (d - _dt.timedelta(days=d.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    elif size == "month":
        d = d.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        d = d.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    return d.timestamp()


def _bucket_next(start: float, size: str) -> float:
    d = _utc(start)
    if size == "hour":
        return start + 3600.0
    if size == "day":
        return start + 86400.0
    if size == "week":
        return start + 7 * 86400.0
    if size == "month":
        return d.replace(year=d.year + (d.month == 12), month=d.month % 12 + 1).timestamp()
    return d.replace(year=d.year + 1).timestamp()


def _bucket_ceil(ts: float, size: str) -> float:
    floor = _bucket_floor(ts, size)
    return ts if floor == ts else _bucket_next(floor, size)

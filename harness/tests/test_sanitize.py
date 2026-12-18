"""Tests for s2zbench.sanitize (ARCHITECTURE v0.5 [P1, L4]): pseudonyms, the identifier scanner
and the allow-list public export.

Every identifier here is a placeholder. Values the scanner finds by pattern (e-mail addresses,
home-folder paths, hosting domains, key prefixes, the "@" in owner free text) are assembled at run
time, so that this file itself scans clean when the repository is checked before a release. The
synthetic run follows the v0.5 formats of ARCHITECTURE.md: the fields of the events table,
handler outputs with start_clock and pickup_identity, run state files with `created` and `deleted`
entries, a ledger, and bills that store RunPod's response as text with its sha256.

The decisions the tests cover, by section: P1 (allow-lists at every depth, every dropped key
counted, the four policy drops, gpu_uuid_hash and raw_response_sha256 re-keyed, pid1_cmdline cut,
platform errors clipped, ids pseudonymised by field name, E0 left out, and the export reproducing
the reconcile and numbers.json); L4 (the simulate-flag check, gates.simulate_flag_problems);
AD2 and AD20 as ratified by AD52 (the manifest's two outside facts); AD43 and AD50 (an "@" in a
deviation detail fails the scan); AD67 (run_start.cannot_run is on the allow-list, and an "@" in
its reason fails the scan); AD82 (a bill read made under an identity mismatch is never exported
and is counted as dropped); AD95 (the manifest's torn counts, and the export reproducing the
reconcile and numbers.json exactly, list order included, on simulated data with unsettled
endpoints and several GPU groups).
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import io
import json
import re
import secrets
import shutil
import sys
import types
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Collection, Mapping

import pytest

import s2zbench
from s2zbench import config, constants, jsonl, reconcile, sanitize
from s2zbench.jsonl import JsonlLog, read_jsonl

ROOT = Path(__file__).resolve().parents[1]

SALT = "test-salt-not-a-secret-0123456789"
PROD_ID = "prod-endpoint-aaaa"
PROD_ID_2 = "prod-endpoint-bbbb"
NAMESPACE = "examplens"
REGISTRY_ID = "registry-cred-cccc"
DIGEST = "0" * 64
IMAGE_REF = f"docker.io/{NAMESPACE}/example-schnell:v0.0.0@sha256:{DIGEST}"

EP = "abcdefgh123456"
EP_STATE_ONLY = "zzzzyyyy987654"
EP_FOREIGN = "qqqqrrrr555555"  # an endpoint the harness never created
WK1 = "wrkr0000aaaa11"
WK2 = "wrkr0000bbbb22"
HOST = WK2 + "-00aa11bb"  # the container host name in the runpod SDK's error object
JOB1 = "11111111-2222-3333-4444-555555555555-u1"
JOB2 = "66666666-7777-8888-9999-000000000000-u1"
JOB3 = "77777777-8888-9999-0000-111111111111-u1"
JOB4 = "88888888-9999-0000-1111-222222222222-u1"
PROC = "0123456789abcdef0123456789abcdef"
BOOT = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
GPU_HASH = "fedcba9876543210"
RUN_ID = "e1-schnell-20261211T093000Z"
ENDPOINT_NAME = "s2zb-e1-schnell-202612110930-a1b2c3"
BILL_NAME = f"{EP}-20261211T1200Z.json"
RAW_IDS = {
    EP: "ep", EP_STATE_ONLY: "ep", WK1: "wk", WK2: "wk", HOST: "wk",
    JOB1: "job", JOB2: "job", JOB3: "job", JOB4: "job", PROC: "proc", BOOT: "boot",
}
CONFIRMATORY_SHA = "4" * 64

# Calibration (E0) runs and a second exported run, for the E0 and settled_runs tests.
E0_RUN = "e0-schnell-20261210T080000Z"
E0_EP = "eeee0000calib1"
E0_RUN_2 = "e0-schnell-20261209T080000Z"
E0_EP_2 = "eeee0000calib2"
OTHER_RUN = "e1-schnell-20261212T093000Z"
OTHER_EP = "mmmmnnnn424242"

AT = "@"
EMAIL = "someone" + AT + "example.org"
HOME = "/" + "Users" + "/someone"
HOME_FILE = HOME + "/project/s2zbench/driver.py"
WD_HOST = "app.example" + ".workers" + ".dev"
API_KEY = "rpa" + "_" + "A1b2" * 8
SECRET_REF = "RUNPOD" + "_SECRET_" + "example_token"
USER_ID = "user" + "_" + "Ab3" * 9

ALL_PRIVATE_VALUES = [PROD_ID, PROD_ID_2, NAMESPACE, REGISTRY_ID, DIGEST, IMAGE_REF, SALT, HOME, USER_ID]

# The real sanitize->gates indirection, saved before the autouse fixture below replaces it.
REAL_SIMULATE_CHECK = sanitize._simulate_flag_problems


@pytest.fixture(autouse=True)
def simulate_flags(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """A stand-in for gates.simulate_flag_problems (L4; the gates group owns the rule). It records
    every call and returns whatever problems a test puts in `problems`. The tests of the
    delegation itself use REAL_SIMULATE_CHECK."""
    calls: list[dict[str, Any]] = []
    problems: list[str] = []

    def check(run_dirs: Any, *, real: Any, public_export: bool) -> list[str]:
        calls.append({"run_dirs": [Path(d) for d in run_dirs], "real": real, "public_export": public_export})
        return list(problems)

    monkeypatch.setattr(sanitize, "_simulate_flag_problems", check)
    return types.SimpleNamespace(calls=calls, problems=problems)


# ---------------------------------------------------------------------------------------------
# Fixtures: a private config and one synthetic run on disk


def private_dict() -> dict:
    return {
        "tos": {"read_on": "2026-12-01"},
        "salt": {"id": "salt-0001", "value": SALT},
        "accounts": {
            "acct1": {
                "keychain_service": "s2zb-runpod",
                "keychain_account": "acct1",
                "production_endpoint_ids": [PROD_ID, PROD_ID_2],
                "docker_namespace": NAMESPACE,
                "registry": {"krea": REGISTRY_ID},
            }
        },
        "images": {"schnell": {"ref": IMAGE_REF, "account": "acct1"}},
    }


def private_toml(path: Path) -> Path:
    path.write_text(
        f"""
[tos]
read_on = "2026-12-01"

[salt]
id = "salt-0001"
value = "{SALT}"

[accounts.acct1]
keychain_service = "s2zb-runpod"
keychain_account = "acct1"
production_endpoint_ids = ["{PROD_ID}", "{PROD_ID_2}"]
docker_namespace = "{NAMESPACE}"
registry = {{ krea = "{REGISTRY_ID}" }}

[images.schnell]
ref = "{IMAGE_REF}"
account = "acct1"
""",
        encoding="utf-8",
    )
    return path


def run_start_event(arm: str = "E1", *, run_id: str | None = None, **extra: Any) -> dict:
    """A run_start with every field of the v0.5 events table (approval_token included)."""
    event = {
        "type": "run_start", "arm": arm, "model": "schnell", "account_label": "acct1", "plan_sha256": "a" * 64,
        "protocol_sha256": "e" * 64, "handler_sha256": "c" * 64, "approval_token": "0123456789ab",
        "token_attempt": 1, "driver_version": "0.5.0", "simulate": True,
        "rates": {"NVIDIA A40": 0.00034, "NVIDIA RTX A6000": 0.00034}, "unpriced_types": [],
        "rates_sha256": "f" * 64, "allowed_types": ["NVIDIA A40"], "worst_rate_usd_s": 0.00034,
        "settings": {"id": arm, "title": "Pilot", "models": ["schnell"], "gpu": "A40", "flashboot": "FLASHBOOT",
                     "idle_timeout_s": 5, "cap_usd": 1.0, "warm_per_episode": 3, "noop_jobs": 2,
                     "gaps_s": [60.0, 60.0, 600.0], "gap_levels_s": None, "episodes_per_level": None,
                     "order_seed": None, "hold_s": None},
        "bounds": {"start_max_s": 180.0, "run_max_s": 25.0, "expected_start_s": 40.0, "expected_run_s": 10.0,
                   "noop_max_s": 5.0, "margin": 1.1},
        "caps": {"arm_cap_usd": 1.0, "arm_remaining_usd": 1.0, "global_remaining_usd": 30.0, "cap_usd": 1.0},
        "projected_worst_usd": 0.64, "expected_usd": 0.2,
        "code_sha256": "1" * 64, "code_files": {"s2zbench/driver.py": "2" * 64, "bin/s2zb": "3" * 64},
        "commit": "5" * 40, "freeze": None, "clock_offset_s": [-0.4, 0.6],
        "interpreter": {"executable": "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12",
                        "version": "3.12.8",
                        "flags": {"isolated": 1, "no_site": 1, "safe_path": True, "ignore_environment": 1}},
        "globals": {"cap_usd": 30.0, "gap_tolerance_s": 2.0, "prestage_s": 900.0, "bill_initializing": True,
                    "poll_workers_slow_jitter_s": 10.0},
        "rule_constants": {"uptime_lag_s": 45.0, "start_allowance_s": 30.0, "steady_idle_s": 150.0,
                           "pickup_stall_extra_s": 300.0, "status_lost_s": 600.0, "max_poll_gap_s": 90.0,
                           "idle_tolerance_s": 2.0, "clock_slack_s": 5.0, "cold_pull_initializing_s": 60.0,
                           "advance_window_s": 40.0, "cold_pull_min_polls": 4, "initializing_stretch_s": 120.0},
        "workers_max": 1, "gates_skipped": [], "protocol_confirmatory_sha256": CONFIRMATORY_SHA,
        "slow_poll_seed": 1234567890123, "cannot_run": [], "confirmation": "standing", "standing_sha256": "9" * 64,
    }
    if run_id is not None:
        event["run_id"] = run_id
    return {**event, **extra}


def failure_block(job_seq: int) -> dict:
    """A handled failure as the handler returns it, worker id included."""
    return {"type": "exception", "stage": "classify", "exc_type": "ValueError", "message": "classifier exploded",
            "proc_uuid": PROC, "jobs_served_before": job_seq, "pickup_wall": 1765445440.0,
            "end_wall": 1765445441.5, "worker_id": WK1}


def handler_output(job_seq: int, failure: dict | None = None) -> dict:
    """A v0.5 handler output: start_clock and pickup_identity included."""
    startup = {"t0": {"wall": 1765445431.0, "mono": 330348.4, "boot": 330348.4},
               "phases": [{"name": "import_torch", "start_wall": 1765445432.0, "end_wall": 1765445436.2,
                           "dur_s": 4.2}],
               "residency": {"files": 3, "bytes": 100, "resident_bytes": 0, "fraction": 0.0,
                             "classifier_fraction": 0.0, "valid": True, "reason": None, "errors": 0,
                             "owner_uids": [0]}}
    return {
        "schema": "s2zb.job.v2",
        "kind": "generate",
        "proc": {"proc_uuid": PROC, "pid": 1, "boot_id": BOOT, "worker_id": WK1, "proc_start_wall": 1765445430.0,
                 "pid1_cmdline": ["/opt/venv/bin/python", "-c", "T=__import__(\"time\")"],
                 "gpu_name": "NVIDIA A40", "gpu_uuid_hash": GPU_HASH, "model_id": "black-forest-labs/FLUX.1-schnell",
                 "output_size": [1904, 1088], "handler_sha256": "c" * 64,
                 "start_clock": {"wall": 1765445430.5, "boot_s": 330348.0, "uptime_s": 330349.0}},
        "startup": startup if job_seq == 0 else None,
        "job": {"jobs_served_before": job_seq, "job_seq": job_seq, "seed": 1000 + job_seq, "generate_s": 1.9,
                "png_sha256": "d" * 64, "png_bytes": 2345678, "verdict": "passed",
                "pickup_identity": {"pid": 1, "boot_id": BOOT, "proc_start_boot_s": 330347.9, "boot_s": 330360.0,
                                    "uptime_s": 330361.0, "wall": 1765445440.0, "mismatch": []}},
        "failure": failure,
    }


def sdk_error() -> dict:
    """The runpod SDK's error object, as job_done.error holds it after the driver parsed it."""
    return {"error_type": "<class 'KeyError'>", "error_message": "'boom'", "hostname": HOST, "worker_id": WK2,
            "runpod_version": "1.12.0"}


def base_events() -> list[dict]:
    """One small run with an event of every v0.5 type that carries ids, outputs or rows."""
    pool = [{"id": WK1, "status": "RUNNING", "gpuTypeId": "NVIDIA A40", "dataCenterId": "EU-RO-1",
             "startedAt": "2026-12-11T09:30:31Z", "uptimeSeconds": 9, "isStale": False, "version": 3,
             "image": IMAGE_REF, "gpuCount": 1},
            {"id": WK2, "status": "IDLE", "gpuTypeId": "NVIDIA A40", "dataCenterId": "EU-RO-1",
             "startedAt": None, "uptimeSeconds": None, "isStale": False, "version": 3,
             "image": IMAGE_REF, "gpuCount": 1}]
    policy = {"ttl": 3900000, "executionTimeout": 900000}
    return [
        run_start_event(),
        {"type": "create_pending", "name": ENDPOINT_NAME, "body_sha256": "b" * 64},
        {"type": "endpoint_created", "endpoint_id": EP, "name": ENDPOINT_NAME, "body_sha256": "b" * 64,
         "resolved_by": "201", "response_form": "object",
         "response": {"id": EP, "image": IMAGE_REF, "userId": USER_ID,
                      "env": {"MODEL_ID": "<sha256:" + "f" * 64 + ">"}}},
        {"type": "endpoint_verified", "endpoint_id": EP, "ok": True, "problems": [], "cmd_ok": True,
         "env_keys": ["MODEL_ID"], "payload_ok": True, "image_ok": True, "flashboot": "FLASHBOOT",
         "workers": {"min": 0, "max": 1, "idleTimeout": 5},
         "gpu": {"pools": ["AMPERE_48"], "excludedTypes": ["NVIDIA RTX A6000"], "count": 1, "minCudaVersion": "12.4",
                 "allowedCudaVersions": []},
         "scaling_ok": True, "type_ok": True, "registry_ok": True},
        {"type": "submit_intent", "job_seq": 0, "episode": 0, "role": "start", "attempt": 1,
         "submit_wall": 1765445400.0, "policy": policy},
        {"type": "submit", "job_seq": 0, "episode": 0, "role": "start", "gap_target_s": None, "prompt_idx": 0,
         "seed": 1000, "job_id": JOB1, "submit_wall": 1765445400.0, "t_ans": 1765445400.4, "attempts": 1,
         "policy": policy},
        {"type": "gap", "episode": 0, "target_s": 900.0, "actual_s": None, "scheduled_from_wall": 1765444500.0,
         "end_source": "verified", "seen_lag_s": None, "host_sleep_s": None, "clock_step_s": None,
         "within_tolerance": None, "first_start": True},
        {"type": "workers", "endpoint_id": EP, "http_status": 200,
         "summary": {"running": 1, "idle": 1, "initializing": 0, "throttled": 0, "unhealthy": 0, "total": 2},
         "workers": pool, "phase": "run", "t_recv": 1765445405.0, "status_unreliable": False, "n_running": 1},
        {"type": "status", "job_id": JOB1, "http_status": 200, "api_404": None,
         "body": {"id": JOB1, "status": "COMPLETED", "workerId": WK1, "delayTime": 31000, "executionTime": 2500,
                  "output": handler_output(0)}},
        {"type": "job_done", "job_seq": 0, "job_id": JOB1, "status": "COMPLETED", "delay_ms": 31000, "exec_ms": 2500,
         "worker_id": WK1, "output": handler_output(0), "failure": None, "error": None,
         "client_terminal_wall": 1765445434.0, "censored": False, "fate": "known", "pickup_seen": True},
        {"type": "submit", "job_seq": 1, "episode": 0, "role": "warm", "gap_target_s": 0.0, "prompt_idx": 1,
         "seed": 1001, "job_id": JOB2, "submit_wall": 1765445434.0, "t_ans": 1765445434.2, "attempts": 1,
         "policy": policy},
        {"type": "job_done", "job_seq": 1, "job_id": JOB2, "status": "COMPLETED", "delay_ms": 80, "exec_ms": 2400,
         "worker_id": WK1, "output": handler_output(1), "failure": None, "error": None,
         "client_terminal_wall": 1765445437.0, "censored": False, "fate": "known", "pickup_seen": True},
        {"type": "job_done", "job_seq": 2, "job_id": JOB3, "status": "COMPLETED", "delay_ms": 70, "exec_ms": 1500,
         "worker_id": WK1, "output": handler_output(2, failure_block(2)), "failure": failure_block(2), "error": None,
         "client_terminal_wall": 1765445440.0, "censored": False, "fate": "known", "pickup_seen": True},
        {"type": "job_done", "job_seq": 3, "job_id": JOB4, "status": "FAILED", "delay_ms": 90, "exec_ms": 100,
         "worker_id": WK2, "output": None, "failure": None, "error": sdk_error(),
         "client_terminal_wall": 1765445442.0, "censored": False, "fate": "known", "pickup_seen": True},
        {"type": "spend", "observed_usd": 0.0123, "job_usd": 0.01, "worker_usd": 0.012, "open_usd": 0.0,
         "rounding_usd": 0.0003, "cap_usd": 1.0, "basis": "worker", "exposure_usd": None, "credit_s": 4.0,
         "pending_credit_s": 0.0, "drain_reserve_usd": 0.06, "reserve_left_usd": 0.06, "steady_idle_usd": 0.0,
         "unknown_fate": False, "polls": 12, "failed_polls": 0, "unreliable_polls": 0, "over_max_polls": 0,
         "final": False},
        {"type": "deviation", "kind": "host_sleep", "detail": f"endpoint {EP} paused; see {HOME_FILE}", "episode": 1},
        {"type": "marker", "marker_id": "M1", "reason": "bound_check_failed", "account_label": "acct1",
         "detail": "read_wall 1765452600.0 billed GPU 0.0123 bound 0.0100"},
        {"type": "stop", "reason": "marker", "detail": "unacknowledged marker M1",
         "markers": [{"marker_id": "M1", "reason": "bound_check_failed", "run_id": RUN_ID}]},
        {"type": "teardown", "endpoint_id": EP, "steps": [{"step": "delete", "http_status": 204, "ok": True,
                                                           "t_wall": 1765445500.0}],
         "deleted": True, "vanished": False, "proof": "delete_404_relist", "drain_s": 12.0, "attempts": 1,
         "event_write_failures": 0},
        {"type": "endpoint_deleted", "endpoint_id": EP, "deleted_wall": 1765445510.0, "proof": "delete_404_relist"},
        {"type": "run_end", "status": "stopped", "stop_reason": "marker", "teardown_ok": True,
         "clock_offset_s": [-0.4, 0.6], "fingerprints": {"status": ["delayTime", "id"], "workers": ["summary"]},
         "worker_statuses": ["IDLE", "RUNNING"], "status_unreliable_polls": 0, "event_write_failures": 0},
        {"type": "recovery_start", "command": "teardown", "accept_vanished": False, "accept_identity": False,
         "state_status": "stopped", "ledger_status": "stopped"},
    ]


def write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def append_events(data: Path, events: list[dict], run_id: str = RUN_ID) -> None:
    log = JsonlLog(data / "raw" / run_id / "events.jsonl")
    start = len(list(log))
    for seq, event in enumerate(events, start=start):
        log.append({"t_wall": 1765445400.0 + seq, "t_mono": 1000.0 + seq, "run_id": run_id, "seq": seq, **event})


def bill_text(serverless_id: str = EP, *, records: list[dict] | None = None, **extra: Any) -> str:
    """A /v2/billing/serverless response body, exactly as text, the way the driver stores it."""
    if records is None:
        records = [{"startTime": "2026-12-11T09:00:00Z", "endTime": "2026-12-11T10:00:00Z",
                    "serverlessId": serverless_id, "gpuAmount": 0.0123, "cpuAmount": 0.0, "diskAmount": 0.0,
                    "feeAmount": 0.0, "totalAmount": 0.0123}]
    return json.dumps({
        "records": records,
        "metadata": {"query": {"bucketSize": "hour", "serverlessId": serverless_id}, "recordCount": len(records),
                     "uniqueServerlessCount": 1,
                     "totals": {"totalAmount": sum(r.get("totalAmount", 0) for r in records)}},
        **extra,
    }, separators=(",", ":"))


def write_bill(data: Path, name: str = BILL_NAME, *, endpoint_id: str = EP, text: str | None = None,
               query: object = None, run_id: str | None = RUN_ID, **overrides: Any) -> Path:
    """One stored bill read in the private form: {read_wall, run_id, endpoint_ids, query, response, sha256}."""
    text = bill_text(endpoint_id) if text is None else text
    document = {
        "read_wall": 1765452600.0, "run_id": run_id, "endpoint_ids": [endpoint_id],
        "query": {"serverlessId": endpoint_id, "bucketSize": "hour", "lastN": "24"} if query is None else query,
        "response": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), **overrides,
    }
    if run_id is None:
        document.pop("run_id")
    path = data / "bills" / "acct1" / name
    write_json(path, document)
    return path


def write_state(data: Path, run_id: str, arm: str, endpoints: list[str], *, status: str = "completed") -> None:
    """A v0.5 run state file; every endpoint created and proven deleted."""
    write_json(data / "state" / "runs" / f"{run_id}.json", {
        "run_id": run_id, "arm": arm, "model": "schnell", "account_label": "acct1", "account_identity": "9" * 64,
        "pending_create": None,
        "created": [{"endpoint_id": e, "name": f"s2zb-{arm.lower()}-schnell-{n}", "created_wall": 1765445400.0}
                    for n, e in enumerate(endpoints)],
        "deleted": [{"endpoint_id": e, "deleted_wall": 1765445510.0, "proof": "delete_404_relist"} for e in endpoints],
        "vanished": [], "delete_sent": [], "status": status,
    })


def ledger_record(run_id: str, arm: str = "E1", *, settled: Any = None) -> dict:
    """A ledger run record; `settled` None means no bill read yet."""
    bill = None if settled is None else {"read_wall": 1765540000.0, "gpu_usd": 0.0123, "total_usd": 0.0123,
                                         "cpu_usd": 0.0, "disk_usd": 0.0, "fee_usd": 0.0, "floor_usd": 0.001,
                                         "settled": settled, "settled_read_wall": None}
    return {"run_id": run_id, "arm": arm, "model": "schnell", "account_label": "acct1",
            "approval_token": "0123456789ab", "projected_worst_usd": 0.64, "worst_rate_usd_s": 0.00034,
            "drain_reserve_usd": 0.06, "observed_worst_usd": 0.0123, "observed_wall": 1765445510.0,
            "observed_final": True, "bill": bill, "waiver": None, "stop_reason": None, "stop_marker_ids": None,
            "status": "completed"}


def write_ledger(data: Path, records: list[dict]) -> Path:
    path = data / "state" / "ledger.json"
    write_json(path, {"runs": records, "markers": [], "freeze": None})
    return path


def fill_data(data: Path, extra_events: list[dict] | None = None, *, simulate: bool = True) -> Path:
    """A data folder laid out as ARCHITECTURE.md describes, holding one small run."""
    events = base_events() + (extra_events or [])
    events[0]["simulate"] = simulate
    append_events(data, events)
    JsonlLog(data / "raw" / RUN_ID / "api.jsonl").append(
        {"t": 1765445400.0, "method": "GET", "path": f"/v2/{EP}/status/{JOB1}", "status": 200, "ms": 41}
    )
    write_state(data, RUN_ID, "E1", [EP, EP_STATE_ONLY])
    write_bill(data)
    return data


def make_data(root: Path, extra_events: list[dict] | None = None, *, simulate: bool = True) -> Path:
    return fill_data(root / "data", extra_events, simulate=simulate)


def add_run(data: Path, run_id: str, arm: str, endpoint_id: str, *, t_wall: float = 1765360800.0,
            start: dict | None = None, state_arm: str | None = None, bill: str | None = "default",
            bill_run_id: Any = "same") -> Path:
    """A minimal run of any arm (run_start, create, verify, a poll, teardown, deletion, run_end),
    its state file and, unless `bill` is None, one bill read. `start` replaces run_start fields;
    `state_arm` lets the state file disagree with the run_start; `bill_run_id` None stores the
    bill without a run_id."""
    first = run_start_event(arm, **(start or {}))
    events = [
        first,
        {"type": "create_pending", "name": f"s2zb-{arm.lower()}-schnell-x", "body_sha256": "b" * 64},
        {"type": "endpoint_created", "endpoint_id": endpoint_id, "name": f"s2zb-{arm.lower()}-schnell-x",
         "body_sha256": "b" * 64, "resolved_by": "201", "response_form": "object", "response": {"id": endpoint_id}},
        {"type": "workers", "endpoint_id": endpoint_id, "http_status": 200, "summary": {"total": 1},
         "workers": [{"id": "wrkr" + endpoint_id[-8:] + "zz", "status": "INITIALIZING"}], "phase": "run",
         "t_recv": t_wall + 30, "status_unreliable": False, "n_running": 0},
        {"type": "teardown", "endpoint_id": endpoint_id, "steps": [], "deleted": True},
        {"type": "endpoint_deleted", "endpoint_id": endpoint_id, "deleted_wall": t_wall + 900,
         "proof": "delete_404_relist"},
        {"type": "run_end", "status": "completed"},
    ]
    log = JsonlLog(data / "raw" / run_id / "events.jsonl")
    for seq, event in enumerate(events):
        log.append({"t_wall": t_wall + seq, "t_mono": 10.0 + seq, "run_id": run_id, "seq": seq, **event})
    write_state(data, run_id, state_arm or arm, [endpoint_id])
    if bill is not None:
        text = bill_text(endpoint_id) if bill == "default" else bill
        write_bill(data, f"{run_id}--ep0.json", endpoint_id=endpoint_id, text=text,
                   run_id=run_id if bill_run_id == "same" else bill_run_id)
    return data / "raw" / run_id


def export(data: Path, out: Path, *, runs: list[Path] | None = None, **kwargs: Any) -> dict:
    return sanitize.export_public(runs if runs is not None else [data / "raw" / RUN_ID], data / "bills", out,
                                  private_dict(), **kwargs)


def leftovers(folder: Path) -> list[str]:
    """Hidden staging or parking folders an export might have left behind."""
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def tree(folder: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def everything(folder: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in folder.rglob("*") if p.is_file())


def ep(raw: str) -> str:
    return sanitize.pseudonym(SALT, "ep", raw)


def wk(raw: str) -> str:
    return sanitize.pseudonym(SALT, "wk", raw)


def job(raw: str) -> str:
    return sanitize.pseudonym(SALT, "job", raw)


def hmac_hex(value: str) -> str:
    return hmac.new(SALT.encode("utf-8"), value.encode("utf-8"), hashlib.sha256).hexdigest()


def public_events(out: Path, run_id: str = RUN_ID) -> list[dict]:
    return list(read_jsonl(out / "runs" / run_id / "events.jsonl"))


def by_type(events: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for event in events:
        grouped.setdefault(event["type"], []).append(event)
    return grouped


def manifest_of(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Pseudonyms


def test_pseudonym_is_kind_dash_ten_hex_of_hmac_sha256():
    expected = hmac.new(SALT.encode("utf-8"), EP.encode("utf-8"), hashlib.sha256).hexdigest()[:10]
    assert sanitize.pseudonym(SALT, "ep", EP) == f"ep-{expected}"


def test_pseudonym_is_stable_and_depends_on_salt_and_value():
    alias = sanitize.pseudonym(SALT, "job", JOB1)
    assert alias == sanitize.pseudonym(SALT, "job", JOB1)
    assert alias == sanitize.pseudonym(SALT.encode("utf-8"), "job", JOB1)
    assert alias != sanitize.pseudonym(SALT + "x", "job", JOB1)
    assert alias != sanitize.pseudonym(SALT, "job", JOB2)


@pytest.mark.parametrize("kind", ["ep", "wk", "job", "tpl", "proc", "boot"])
def test_pseudonym_prefix_is_the_kind_and_the_kind_is_not_hashed(kind):
    alias = sanitize.pseudonym(SALT, kind, WK1)
    assert re.fullmatch(rf"{kind}-[0-9a-f]{{10}}", alias)
    assert alias.split("-", 1)[1] == sanitize.pseudonym(SALT, "ep", WK1).split("-", 1)[1]


@pytest.mark.parametrize(
    "salt, kind, value",
    [("", "ep", EP), (SALT, "", EP), (SALT, "Ep", EP), (SALT, "e-p", EP), (SALT, "ep", ""), (SALT, "ep", None)],
)
def test_pseudonym_rejects_bad_input(salt, kind, value):
    with pytest.raises(ValueError):
        sanitize.pseudonym(salt, kind, value)


# ---------------------------------------------------------------------------------------------
# Private config and raw ids


def test_identifiers_from_reads_the_documented_names():
    ids = sanitize.identifiers_from(private_dict())
    assert ids.salt == SALT
    assert ids.production_ids == (PROD_ID, PROD_ID_2)
    assert ids.docker_namespaces == (NAMESPACE,)
    assert ids.registry_ids == (REGISTRY_ID,)
    (image,) = ids.images
    assert (image.model, image.registry, image.path, image.tag, image.digest) == (
        "schnell", "docker.io", f"{NAMESPACE}/example-schnell", "v0.0.0", DIGEST)


def test_private_ids_repr_hides_the_salt():
    ids = sanitize.identifiers_from(private_dict())
    assert SALT not in repr(ids) and SALT not in str(ids)
    assert "salt=" not in repr(ids)
    assert ids == sanitize.identifiers_from(private_dict())  # still compared, just not shown


def test_identifiers_from_accepts_objects_and_record_lists():
    account = types.SimpleNamespace(production_endpoint_ids=(PROD_ID, PROD_ID_2), docker_namespace=NAMESPACE,
                                    registry={"krea": REGISTRY_ID})
    as_objects = types.SimpleNamespace(salt=types.SimpleNamespace(id="salt-0001", value=SALT),
                                       accounts={"acct1": account},
                                       images={"schnell": types.SimpleNamespace(ref=IMAGE_REF, account="acct1")})
    as_records = types.SimpleNamespace(
        salt_value=SALT,
        accounts=(types.SimpleNamespace(label="acct1", production_endpoint_ids=[PROD_ID, PROD_ID_2],
                                        docker_namespace=NAMESPACE, registry=(("krea", REGISTRY_ID),)),),
        images=(types.SimpleNamespace(model="schnell", ref=IMAGE_REF),),
    )
    expected = sanitize.identifiers_from(private_dict())
    assert sanitize.identifiers_from(as_objects) == expected
    assert sanitize.identifiers_from(as_records) == expected


@pytest.mark.parametrize(
    "breakage",
    [
        lambda p: p.pop("salt"),
        lambda p: p["salt"].update(value=""),
        lambda p: p.pop("accounts"),
        lambda p: p.pop("images"),
        lambda p: p["accounts"]["acct1"].pop("production_endpoint_ids"),
        lambda p: p["images"]["schnell"].pop("ref"),
        lambda p: p["images"]["schnell"].update(ref=f"docker.io/{NAMESPACE}/example-schnell:v0@sha256:abc"),
    ],
)
def test_identifiers_from_fails_loudly_on_an_unrecognised_shape(breakage):
    private = private_dict()
    breakage(private)
    with pytest.raises(ValueError):
        sanitize.identifiers_from(private)


def test_raw_ids_are_collected_from_events_state_and_bills(tmp_path):
    data = make_data(tmp_path)
    assert sanitize.raw_ids_under(data) == RAW_IDS
    assert sanitize.run_dirs_under(data / "raw") == [data / "raw" / RUN_ID]


def test_ids_inside_a_text_bill_response_are_collected_by_field(tmp_path):
    """The response text is parsed first, so an id that appears nowhere else is still found."""
    bills = tmp_path / "bills"
    write_json(bills / "acct1" / "read-0001.json", {
        "read_wall": 1.0, "run_id": RUN_ID, "endpoint_ids": [], "query": "bucketSize=hour&lastN=24",
        "response": bill_text(EP_FOREIGN), "sha256": hashlib.sha256(bill_text(EP_FOREIGN).encode()).hexdigest()})
    assert sanitize.collect_raw_ids(bills_dir=bills) == {EP_FOREIGN: "ep"}
    note = tmp_path / "note.txt"
    note.write_text(f"see {EP_FOREIGN}\n", encoding="utf-8")
    assert [h.kind for h in sanitize.scan(note, private_dict(), data_dir=tmp_path)] == ["endpoint_id"]


# ---------------------------------------------------------------------------------------------
# Scanner


def deviation_line(detail: str, kind: str = "marker_acked") -> str:
    """One events.jsonl line holding a deviation event (built here, so this file holds none)."""
    return json.dumps({"type": "deviation", "kind": kind, "detail": detail, "run_id": RUN_ID, "seq": 9},
                      separators=(",", ":"))


def cannot_run_line(reason: str) -> str:
    return json.dumps({"type": "run_start", "arm": "E2", "run_id": RUN_ID,
                       "cannot_run": [{"model": "qwen", "reason": "image retired"},
                                      {"model": "krea", "reason": reason}]}, separators=(",", ":"))


PLANTED = [  # (expected kind, line, value that must not appear in the snippet)
    ("production_endpoint_id", f"health of {PROD_ID} checked", PROD_ID),
    ("salt", f"salt={SALT}", SALT),
    ("api_key", f"Authorization: Bearer {API_KEY}", API_KEY),
    ("registry_id", f'"registry": "{REGISTRY_ID}"', REGISTRY_ID),
    ("image_ref", f'"image": "{IMAGE_REF}"', IMAGE_REF),
    ("image_digest", f"digest sha256:{DIGEST} pinned", DIGEST),
    ("docker_namespace", f"pulled {NAMESPACE}/other-repo:latest", NAMESPACE),
    ("workers_dev", f"POST https://{WD_HOST}/internal", WD_HOST),
    ("secret_ref", "INTERNAL={{ " + SECRET_REF + " }}", SECRET_REF),
    ("runpod_user_id", f'"userId": "{USER_ID}"', USER_ID),
    ("email", f"contact {EMAIL} please", EMAIL),
    ("at_sign", deviation_line("ask ops" + AT + "desk for the invoice"), "ops" + AT + "desk"),
    ("user_path", f"traceback in {HOME_FILE}", HOME),
    ("endpoint_id", f"GET /v2/{EP_STATE_ONLY}/health", EP_STATE_ONLY),
    ("worker_id", f"worker {WK2} went idle", WK2),
    ("job_id", f"/status/{JOB1}", JOB1),
    ("proc_uuid", f'"proc_uuid": "{PROC}"', PROC),
    ("boot_id", f"boot {BOOT}", BOOT),
]


def test_scan_finds_each_identifier_kind_and_masks_it(tmp_path):
    data = make_data(tmp_path)
    sample = tmp_path / "notes" / "sample.txt"
    sample.parent.mkdir()
    sample.write_text("\n".join(line for _, line, _ in PLANTED) + "\n", encoding="utf-8")

    hits = sanitize.scan([sample.parent], private_dict(), data_dir=data)

    assert [(h.line, h.kind) for h in hits] == [(n, kind) for n, (kind, _, _) in enumerate(PLANTED, start=1)]
    assert {kind for kind, _, _ in PLANTED} == set(sanitize.SCAN_KINDS) - {"template_id"}
    for hit, (kind, _, value) in zip(hits, PLANTED):
        assert hit.file == f"{sample.parent.as_posix()}/sample.txt"
        assert f"<{kind}>" in hit.snippet
        assert value.lower() not in hit.snippet.lower()
        assert value.lower() not in str(hit).lower()


def test_scan_masks_every_identifier_on_a_line_before_cutting_snippets(tmp_path):
    line = f"{PROD_ID} then {EMAIL} then {JOB1} then {WK1}"
    sample = tmp_path / "line.txt"
    sample.write_text(line, encoding="utf-8")
    hits = sanitize.scan(sample, private_dict(), raw_ids=RAW_IDS)
    assert [h.kind for h in hits] == ["production_endpoint_id", "email", "job_id", "worker_id"]
    for hit in hits:
        for value in (PROD_ID, EMAIL, JOB1, WK1):
            assert value not in hit.snippet


def test_scan_reports_a_full_image_ref_once_and_other_spellings_too(tmp_path):
    bare = f"{NAMESPACE}/example-schnell:v0.0.0"
    sample = tmp_path / "refs.txt"
    sample.write_text(f"{IMAGE_REF}\nindex.docker.io/{NAMESPACE}/example-schnell@sha256:{DIGEST}\npull {bare}\n",
                      encoding="utf-8")
    hits = sanitize.scan(sample, private_dict(), raw_ids={})
    assert [(h.line, h.kind, h.snippet) for h in hits] == [
        (1, "image_ref", "<image_ref>"), (2, "image_ref", "<image_ref>"), (3, "image_ref", "pull <image_ref>")]


def test_scan_finds_ids_glued_to_other_tokens_and_in_file_names(tmp_path):
    folder = tmp_path / "bills"
    folder.mkdir()
    (folder / BILL_NAME).write_text(f'{{"note": "run-{JOB1}_retry", "file": "{EP}.json"}}\n', encoding="utf-8")
    hits = sanitize.scan(folder, private_dict(), raw_ids=RAW_IDS)
    assert [(h.line, h.kind) for h in hits] == [(0, "endpoint_id"), (1, "job_id"), (1, "endpoint_id")]
    assert all(EP not in h.file and "<endpoint_id>-20261211T1200Z.json" in h.file for h in hits)
    assert '"run-<job_id>_retry"' in hits[1].snippet and '"<endpoint_id>.json"' in hits[2].snippet
    assert all(JOB1 not in h.snippet and EP not in h.snippet for h in hits)


def test_scan_keeps_offsets_right_around_characters_that_lowercase_longer(tmp_path):
    sample = tmp_path / "unicode.txt"
    sample.write_text(f"İİ {PROD_ID} {EMAIL}", encoding="utf-8")
    hits = sanitize.scan(sample, private_dict(), raw_ids={})
    assert [h.snippet for h in hits] == ["İİ <production_endpoint_id> <email>"] * 2


def test_scan_clean_text_has_no_hits_and_a_missing_path_raises(tmp_path):
    clean = tmp_path / "clean.json"
    clean.write_text(json.dumps({"model": "schnell", "gpu": "NVIDIA A40", "png_sha256": "d" * 64}), encoding="utf-8")
    assert sanitize.scan([clean], private_dict(), raw_ids=RAW_IDS) == []
    with pytest.raises(FileNotFoundError):
        sanitize.scan([tmp_path / "missing"], private_dict(), raw_ids=RAW_IDS)


def test_scan_skips_tool_folders_only_when_walking(tmp_path):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "METADATA").write_text(f"Author-email: {EMAIL}\n", encoding="utf-8")
    assert sanitize.scan(tmp_path, private_dict(), raw_ids={}) == []
    assert [h.kind for h in sanitize.scan(tmp_path, private_dict(), raw_ids={}, skip_dirs=())] == ["email"]


def test_this_module_its_tests_and_the_readme_scan_clean():
    unrelated = {"salt": {"value": secrets.token_hex(16)}, "accounts": {}, "images": {}}
    files = [ROOT / "s2zbench" / "sanitize.py", Path(__file__).resolve(), ROOT / "README.md"]
    assert sanitize.scan(files, unrelated, raw_ids={}) == []


# --- AD43, AD50, AD67: an "@" in the owner's free text fails the scan --------------------------


@pytest.mark.parametrize("kind", ["marker_acked", "account_mismatch", "bill_waived"])
def test_scan_fails_on_an_at_sign_in_a_deviation_detail(tmp_path, kind):
    """ack, teardown --accept-identity and bills --waive put the owner's reason into these details
    [AD43, AD50]. An address without a dot after the "@" escapes the e-mail pattern, and the
    account's address is never stored [AD27], so the "@" itself is the finding."""
    text = "asked billing" + AT + "the-desk before acking"
    events = tmp_path / "events.jsonl"
    events.write_text(deviation_line("routine check") + "\n" + deviation_line(text, kind) + "\n", encoding="utf-8")
    hits = sanitize.scan(events, private_dict(), raw_ids={})
    assert [(h.line, h.kind) for h in hits] == [(2, sanitize.AT_SIGN)]
    assert "deviation detail" in hits[0].snippet and "<at_sign>" in hits[0].snippet
    assert "the-desk" not in str(hits[0]) and "billing" not in str(hits[0])


def test_scan_fails_on_an_at_sign_in_a_cannot_run_reason(tmp_path):
    """plan --cannot-run's reason reaches the export in run_start.cannot_run, under the same rule
    as the other reasons [AD67]."""
    events = tmp_path / "events.jsonl"
    events.write_text(cannot_run_line("the registry account (see ops" + AT + "corp) was closed") + "\n",
                      encoding="utf-8")
    hits = sanitize.scan(events, private_dict(), raw_ids={})
    assert [(h.line, h.kind) for h in hits] == [(1, sanitize.AT_SIGN)]
    assert "cannot_run" in hits[0].snippet and "registry account" not in str(hits[0])
    events.write_text(cannot_run_line("the registry account was closed") + "\n", encoding="utf-8")
    assert sanitize.scan(events, private_dict(), raw_ids={}) == []


@pytest.mark.parametrize("text", ["ops\uff20desk", "ops\ufe6bdesk"])
def test_scan_folds_compatibility_forms_of_the_at_sign(tmp_path, text):
    events = tmp_path / "events.jsonl"
    events.write_text(deviation_line(text) + "\n", encoding="utf-8")
    assert [h.kind for h in sanitize.scan(events, private_dict(), raw_ids={})] == [sanitize.AT_SIGN]
    events.write_text(json.dumps({"type": "deviation", "detail": text}, ensure_ascii=True) + "\n", encoding="utf-8")
    assert [h.kind for h in sanitize.scan(events, private_dict(), raw_ids={})] == [sanitize.AT_SIGN]


def test_scan_reads_an_escaped_at_sign_in_json(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text('{"type":"deviation","kind":"marker_acked","detail":"ops\\u0040desk"}\n', encoding="utf-8")
    assert [h.kind for h in sanitize.scan(events, private_dict(), raw_ids={})] == [sanitize.AT_SIGN]


def test_the_at_sign_rule_judges_only_owner_text_in_json_events(tmp_path):
    """The rule is about deviation details and cannot_run reasons. An "@" elsewhere is judged by
    the other checks only (the e-mail pattern, the private values)."""
    lines = [
        json.dumps({"type": "stop", "reason": "error", "detail": "handler said ops" + AT + "desk"}),
        json.dumps({"type": "deviation", "kind": "host_sleep", "detail": "the host slept 61 s"}),
        "a deviation note in plain text mentions ops" + AT + "desk",
        json.dumps({"type": "deviation", "kind": "marker_acked", "detail": ["ops" + AT + "desk"]}),
        json.dumps({"type": "run_start", "cannot_run": "ops" + AT + "desk"}),
        "{not json " + AT,
    ]
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert sanitize.scan(events, private_dict(), raw_ids={}) == []


def test_an_email_in_a_deviation_detail_is_flagged_both_ways(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(deviation_line(f"mail {EMAIL}") + "\n", encoding="utf-8")
    hits = sanitize.scan(events, private_dict(), raw_ids={})
    assert sorted(h.kind for h in hits) == ["at_sign", "email"]
    assert all(EMAIL not in str(h) for h in hits)


@pytest.mark.parametrize("where", ["marker_acked", "account_mismatch", "bill_waived", "cannot_run"])
def test_export_refuses_owner_text_with_an_at_sign(tmp_path, where):
    text = "per ops" + AT + "desk"
    if where == "cannot_run":
        data = make_data(tmp_path)
        events = base_events()
        events[0]["cannot_run"] = [{"model": "qwen", "reason": text}]
        shutil.rmtree(data / "raw" / RUN_ID)
        append_events(data, events)
    else:
        data = make_data(tmp_path, extra_events=[{"type": "deviation", "kind": where, "detail": text}])
    out = tmp_path / "public"
    with pytest.raises(sanitize.ExportLeak) as caught:
        export(data, out)
    assert {hit.kind for hit in caught.value.hits} == {sanitize.AT_SIGN}
    assert "desk" not in str(caught.value)
    assert not out.exists()
    assert leftovers(tmp_path) == [] and leftovers(data / "state") == []


# ---------------------------------------------------------------------------------------------
# Public export: the allow-lists (P1)


def test_public_bill_keys_match_architecture():
    text = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    listed = re.search(r"The public export writes `\{([^}]*)\}`", text).group(1)
    assert tuple(part.split("(")[0].strip() for part in listed.split(",")) == sanitize.PUBLIC_BILL_KEYS


# The events table of ARCHITECTURE v0.5 ("Events"), every field of every type after the common
# ones, typed out here as a second copy: an edit to sanitize's allow-lists must match it.
EVENTS_TABLE = {
    "run_start": {
        "arm", "model", "account_label", "plan_sha256", "protocol_sha256", "handler_sha256", "approval_token",
        "token_attempt", "driver_version", "simulate", "rates", "unpriced_types", "rates_sha256", "allowed_types",
        "worst_rate_usd_s", "settings", "bounds", "caps", "projected_worst_usd", "expected_usd", "code_sha256",
        "code_files", "commit", "freeze", "clock_offset_s", "interpreter", "globals", "rule_constants",
        "workers_max", "gates_skipped", "protocol_confirmatory_sha256", "slow_poll_seed", "cannot_run",
        "confirmation", "standing_sha256",
    },
    "create_pending": {"name", "body_sha256"},
    "endpoint_created": {"endpoint_id", "name", "body_sha256", "resolved_by", "response", "response_form"},
    "create_unknown": {"name", "resolution", "detail"},
    "endpoint_verified": {"endpoint_id", "ok", "problems", "cmd_ok", "env_keys", "payload_ok", "image_ok",
                          "flashboot", "workers", "gpu", "scaling_ok", "type_ok", "registry_ok"},
    "gap": {"episode", "target_s", "actual_s", "scheduled_from_wall", "end_source", "seen_lag_s", "host_sleep_s",
            "clock_step_s", "within_tolerance", "first_start"},
    "submit_intent": {"job_seq", "episode", "role", "attempt", "submit_wall", "policy"},
    "submit_refused": {"job_seq", "episode", "attempt", "http_status"},
    "submit": {"job_seq", "episode", "role", "gap_target_s", "prompt_idx", "seed", "job_id", "submit_wall", "t_ans",
               "attempts", "policy"},
    "status": {"job_id", "http_status", "body", "api_404"},
    "job_done": {"job_seq", "job_id", "status", "delay_ms", "exec_ms", "worker_id", "output", "failure", "error",
                 "client_terminal_wall", "censored", "fate", "pickup_seen"},
    "workers": {"endpoint_id", "http_status", "summary", "workers", "phase", "t_recv", "status_unreliable",
                "n_running"},
    "spend": {"observed_usd", "job_usd", "worker_usd", "open_usd", "rounding_usd", "cap_usd", "basis", "exposure_usd",
              "credit_s", "pending_credit_s", "drain_reserve_usd", "reserve_left_usd", "steady_idle_usd",
              "unknown_fate", "polls", "failed_polls", "unreliable_polls", "over_max_polls", "final"},
    "throttled": {"path", "wait_s", "action"},
    "deviation": {"kind", "detail", "worker_id", "endpoint_id", "episode", "body_type", "field"},
    "marker": {"marker_id", "reason", "account_label", "detail"},
    "stop": {"reason", "detail", "markers"},
    "teardown": {"endpoint_id", "steps", "deleted", "vanished", "proof", "drain_s", "attempts",
                 "event_write_failures"},
    "endpoint_deleted": {"endpoint_id", "deleted_wall", "proof"},
    "recovery_start": {"command", "accept_vanished", "accept_identity", "state_status", "ledger_status"},
    "run_end": {"status", "stop_reason", "teardown_ok", "clock_offset_s", "fingerprints", "worker_statuses",
                "status_unreliable_polls", "event_write_failures"},
}


def test_each_event_type_allows_exactly_its_events_table_fields_less_the_policy_drops():
    assert set(sanitize.EVENT_FIELDS) == set(EVENTS_TABLE)
    assert {kind: set(names) for kind, names in sanitize.POLICY_DROPPED.items()} == {
        "run_start": {"approval_token"}, "create_pending": {"body_sha256"},
        "endpoint_created": {"body_sha256", "response"}}
    specs = sanitize._event_specs()
    for kind, table in EVENTS_TABLE.items():
        allowed = set(sanitize.EVENT_FIELDS[kind])
        dropped = set(sanitize.POLICY_DROPPED.get(kind, ()))
        assert allowed | dropped == table and not allowed & dropped, kind
        assert set(specs[kind].fields) == set(sanitize.COMMON_FIELDS) | allowed, kind


def test_nested_allow_lists_follow_the_documented_key_sets():
    specs = sanitize._event_specs()
    body = specs["status"].fields["body"]
    assert set(body.fields) == set(constants.STATUS_BODY_KEYS)
    assert set(specs["workers"].fields["summary"].fields) == set(constants.WORKERS_SUMMARY_KEYS)
    assert tuple(specs["workers"].fields["workers"].item.fields) == sanitize.WORKER_FIELDS
    bill = sanitize._BILL_BODY
    assert set(bill.fields) == set(constants.BILLING_BODY_KEYS)
    assert set(bill.fields["records"].item.fields) == set(constants.BILLING_RECORD_KEYS)
    assert set(bill.fields["metadata"].fields) == set(constants.BILLING_METADATA_KEYS)
    assert set(bill.fields["metadata"].fields["query"].fields) == {"startTime", "endTime", "bucketSize", "serverlessId"}
    assert set(bill.fields["metadata"].fields["totals"].fields) == {
        "totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount"}
    output = specs["job_done"].fields["output"]
    assert tuple(output.fields) == sanitize.OUTPUT_KEYS
    assert tuple(output.fields["proc"].fields) == sanitize.PROC_KEYS
    assert tuple(output.fields["job"].fields) == sanitize.JOB_KEYS
    assert tuple(output.fields["failure"].fields) == sanitize.FAILURE_KEYS
    assert set(output.fields["proc"].fields["start_clock"].fields) == {"wall", "boot_s", "uptime_s"}
    assert set(output.fields["job"].fields["pickup_identity"].fields) == {
        "pid", "boot_id", "proc_start_boot_s", "boot_s", "uptime_s", "wall", "mismatch"}
    assert set(output.fields["startup"].fields) == {"t0", "phases", "residency"}
    assert set(specs["run_start"].fields["cannot_run"].item.fields) == {"model", "reason"}
    assert set(specs["job_done"].fields["failure"].fields) == set(sanitize.FAILURE_KEYS)


def test_settings_and_globals_take_their_keys_from_the_public_plan_tables():
    specs = sanitize._event_specs()["run_start"].fields
    assert set(specs["settings"].fields) == {f.name for f in dataclass_fields(config.Arm)}
    assert set(specs["globals"].fields) == {f.name for f in dataclass_fields(config.Global)} - {"prompts"}


def handler_constants() -> dict[str, Any]:
    """The handler's key tuples, read with ast: the handler is never imported here."""
    tree = ast.parse((ROOT / "handler" / "bench_handler.py").read_text(encoding="utf-8"))
    wanted = {"PROC_KEYS", "JOB_KEYS", "FAILURE_KEYS", "TOP_KEYS", "REFRESH_WORKER_KEY"}
    found: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in wanted:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    assert set(found) == wanted
    return found


def test_the_output_key_copies_equal_the_handlers_and_the_worker_fields_the_drivers():
    handler = handler_constants()
    assert sanitize.PROC_KEYS == handler["PROC_KEYS"]
    assert sanitize.JOB_KEYS == handler["JOB_KEYS"]
    assert sanitize.FAILURE_KEYS == handler["FAILURE_KEYS"]
    assert sanitize.OUTPUT_KEYS == (*handler["TOP_KEYS"], handler["REFRESH_WORKER_KEY"])
    from s2zbench import driver  # imported here only: the export never needs the driver

    assert sanitize.WORKER_FIELDS == tuple(driver.WORKER_FIELDS)


def test_export_public_writes_allow_listed_pseudonymised_clean_output(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "public"
    manifest = export(data, out)

    bill_rel = f"bills/acct1/{ep(EP)}-20261211T1200Z.json"
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == sorted([bill_rel, "manifest.json", f"runs/{RUN_ID}/events.jsonl"])
    assert manifest == manifest_of(out)
    assert manifest["schema"] == sanitize.PUBLIC_SCHEMA == "s2zb.public.v3" and manifest["runs"] == [RUN_ID]
    for entry in manifest["files"]:
        content = (out / entry["path"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(content).hexdigest() and entry["bytes"] == len(content)
    assert [e["path"] for e in manifest["files"]] == sorted([bill_rel, f"runs/{RUN_ID}/events.jsonl"])

    events = public_events(out)
    assert [e["seq"] for e in events] == list(range(len(base_events())))
    grouped = by_type(events)
    created = grouped["endpoint_created"][0]
    assert created == {"type": "endpoint_created", "t_wall": created["t_wall"], "t_mono": created["t_mono"],
                       "run_id": RUN_ID, "seq": 2, "endpoint_id": ep(EP), "name": ENDPOINT_NAME,
                       "resolved_by": "201", "response_form": "object"}
    assert "body_sha256" not in grouped["create_pending"][0] and "approval_token" not in grouped["run_start"][0]
    assert grouped["endpoint_verified"][0]["workers"] == {"min": 0, "max": 1, "idleTimeout": 5}
    assert grouped["run_start"][0]["rates"] == {"NVIDIA A40": 0.00034, "NVIDIA RTX A6000": 0.00034}
    assert [s["job_id"] for s in grouped["submit"]] == [job(JOB1), job(JOB2)]
    assert [d["job_id"] for d in grouped["job_done"]] == [job(JOB1), job(JOB2), job(JOB3), job(JOB4)]
    first, _, handled, crashed = grouped["job_done"]
    assert first["worker_id"] == first["output"]["proc"]["worker_id"] == wk(WK1)
    assert first["output"]["proc"]["proc_uuid"] == sanitize.pseudonym(SALT, "proc", PROC)
    assert first["output"]["proc"]["boot_id"] == sanitize.pseudonym(SALT, "boot", BOOT)
    assert first["output"]["proc"]["gpu_uuid_hash"] == hmac_hex(GPU_HASH)[:16]
    assert first["output"]["proc"]["pid1_cmdline"] == ["python"]
    assert first["output"]["job"]["png_sha256"] == "d" * 64
    # failure.worker_id is a raw worker id, in job_done.failure and in output.failure alike
    assert handled["failure"]["worker_id"] == handled["output"]["failure"]["worker_id"] == wk(WK1)
    assert handled["failure"]["proc_uuid"] == sanitize.pseudonym(SALT, "proc", PROC)
    # the SDK's error object keeps only the failure keys it shares: worker_id
    assert crashed["error"] == {"worker_id": wk(WK2)}
    status = grouped["status"][0]["body"]
    assert (status["id"], status["workerId"]) == (job(JOB1), wk(WK1))
    rows = grouped["workers"][0]["workers"]
    assert [row["id"] for row in rows] == [wk(WK1), wk(WK2)]
    assert all(set(row) == set(sanitize.WORKER_FIELDS) for row in rows)  # image and gpuCount dropped
    assert grouped["deviation"][0]["detail"] == f"endpoint {ep(EP)} paused; see <local>/driver.py"

    bill = json.loads((out / bill_rel).read_text(encoding="utf-8"))
    assert set(bill) == set(sanitize.PUBLIC_BILL_KEYS)
    assert bill["run_id"] == RUN_ID and bill["read_wall"] == 1765452600.0
    assert bill["endpoint_ids"] == [ep(EP)]
    assert bill["query"] == {"serverlessId": ep(EP), "bucketSize": "hour", "lastN": "24"}
    assert isinstance(bill["response"], dict)  # parsed, not text
    assert bill["response"]["records"][0]["serverlessId"] == ep(EP)
    assert bill["response"]["metadata"]["query"]["serverlessId"] == ep(EP)
    raw_sha = hashlib.sha256(bill_text(EP).encode("utf-8")).hexdigest()
    assert bill["raw_response_sha256"] == hmac_hex(raw_sha) != raw_sha

    text = everything(out).lower()
    for value in [*RAW_IDS, *ALL_PRIVATE_VALUES, "api.jsonl", "0123456789ab", "b" * 64, GPU_HASH, raw_sha]:
        assert value.lower() not in text
    events_text = (out / "runs" / RUN_ID / "events.jsonl").read_text(encoding="utf-8")
    for name in ("error_message", "runpod_version", "gpuCount", "userId"):  # dropped keys: named only in the manifest
        assert name not in events_text
    assert sanitize.scan([out], private_dict(), raw_ids=sanitize.raw_ids_under(data)) == []
    assert leftovers(tmp_path) == [] and leftovers(data / "state") == []


def test_the_manifest_counts_every_dropped_key_by_event_type_and_dotted_path(tmp_path):
    data = make_data(tmp_path)
    manifest = export(data, tmp_path / "public")
    assert manifest["dropped"] == {
        "create_pending": {"body_sha256": 1},
        "endpoint_created": {"body_sha256": 1, "response": 1},
        "job_done": {"error.error_message": 1, "error.error_type": 1, "error.hostname": 1,
                     "error.runpod_version": 1},
        "run_start": {"approval_token": 1},
        "workers": {"workers.gpuCount": 2, "workers.image": 2},
    }
    assert manifest["policy_dropped"] == {kind: list(names) for kind, names in sanitize.POLICY_DROPPED.items()}
    assert set(manifest) == {"schema", "generator", "pseudonyms", "dropped", "policy_dropped", "replaced", "notes",
                             "runs", "files", "settled_runs", "first_e0_protocol_confirmatory_sha256", "torn"}
    # AD95: every exported run is listed under torn, with zeros when it has no sidecar
    assert manifest["torn"] == {"sidecars": 0, "fragments": 0, "by_run": {RUN_ID: {"sidecars": 0, "fragments": 0}}}


def test_every_v05_field_on_the_allow_lists_is_published_unchanged(tmp_path):
    """Events whose fields hold no id, path or private value come out exactly as they went in."""
    data = make_data(tmp_path)
    out = tmp_path / "public"
    export(data, out)
    private = by_type(list(read_jsonl(data / "raw" / RUN_ID / "events.jsonl")))
    public = by_type(public_events(out))
    for kind in ("submit_intent", "gap", "spend", "marker", "stop", "run_end", "recovery_start"):
        assert public[kind] == private[kind], kind
    start = dict(private["run_start"][0])
    start.pop("approval_token")
    assert public["run_start"] == [start]  # code_files, freeze, interpreter, globals, cannot_run ... included
    for kind in ("teardown", "endpoint_deleted"):
        (mine,), (theirs,) = private[kind], public[kind]
        assert theirs == {**mine, "endpoint_id": ep(EP)}, kind
    verified = dict(private["endpoint_verified"][0])
    assert public["endpoint_verified"] == [{**verified, "endpoint_id": ep(EP)}]
    out_job = public["job_done"][0]["output"]
    assert out_job["proc"]["start_clock"] == {"wall": 1765445430.5, "boot_s": 330348.0, "uptime_s": 330349.0}
    assert out_job["job"]["pickup_identity"] == {
        "pid": 1, "boot_id": sanitize.pseudonym(SALT, "boot", BOOT), "proc_start_boot_s": 330347.9,
        "boot_s": 330360.0, "uptime_s": 330361.0, "wall": 1765445440.0, "mismatch": []}
    assert out_job["startup"] == private["job_done"][0]["output"]["startup"]


def test_the_freeze_and_cannot_run_of_a_confirmatory_run_are_kept(tmp_path):
    """run_start.freeze.tag_code_files keeps its paths and hashes; cannot_run keeps each
    {model, reason} in order [AD67]; unknown keys inside them are dropped and counted."""
    data = make_data(tmp_path)
    shutil.rmtree(data / "raw" / RUN_ID)
    events = base_events()
    freeze = {"tag": "protocol-v1.0", "tag_commit": "6" * 40, "protocol_sha256": "7" * 64,
              "tag_code_sha256": "8" * 64, "tag_code_files": {"s2zbench/labeller.py": "9" * 64}}
    cannot = [{"model": "qwen", "reason": "the image was withdrawn, DEVIATIONS.md 2027-01-04"},
              {"model": "krea", "reason": "no capacity for 3 days", "note": "private aside"}]
    events[0].update(arm="E2", freeze={**freeze, "signed_by": "owner"}, cannot_run=cannot)
    append_events(data, events)
    manifest = export(data, tmp_path / "public")
    (start,) = by_type(public_events(tmp_path / "public"))["run_start"]
    assert start["freeze"] == freeze
    assert start["cannot_run"] == [cannot[0], {"model": "krea", "reason": "no capacity for 3 days"}]
    assert manifest["dropped"]["run_start"] == {"approval_token": 1, "cannot_run.note": 1, "freeze.signed_by": 1}


def test_unknown_keys_are_dropped_at_every_depth(tmp_path):
    output = handler_output(0)
    output["proc"]["hostname_hint"] = "host-xyz"
    output["job"]["pickup_identity"]["host"] = "host-xyz"
    output["startup"]["residency"]["paths"] = ["/opt/x"]
    output["startup"]["phases"][0]["note"] = "x"
    output["extra_block"] = {"a": 1}
    events = [
        {"type": "status", "job_id": JOB1, "http_status": 200, "api_404": None,
         "body": {"id": JOB1, "status": "COMPLETED", "output": output, "workerId": WK1, "retries": 2}},
        {"type": "workers", "endpoint_id": EP, "http_status": 200, "phase": "run",
         "summary": {"total": 0, "draining": 0}, "workers": [], "pool_note": "x"},
        {"type": "run_start", "rates": {"NVIDIA A40": {"usd": 0.00034}}, "settings": {"id": "E1", "owner": "x"},
         "globals": {"cap_usd": 30.0, "prompts": ["a red barn"]}, "interpreter": {"flags": {"dev_mode": 0}},
         "simulate": True, "arm": "E1"},
    ]
    data = make_data(tmp_path, extra_events=events)
    manifest = export(data, tmp_path / "public")
    dropped = manifest["dropped"]
    assert dropped["status"] == {
        "body.output.extra_block": 1, "body.output.job.pickup_identity.host": 1, "body.output.proc.hostname_hint": 1,
        "body.output.startup.phases.note": 1, "body.output.startup.residency.paths": 1, "body.retries": 1}
    assert dropped["workers"] == {"pool_note": 1, "summary.draining": 1, "workers.gpuCount": 2, "workers.image": 2}
    assert dropped["run_start"] == {"approval_token": 1, "globals.prompts": 1, "interpreter.flags.dev_mode": 1,
                                    "rates.*.usd": 1, "settings.owner": 1}
    grouped = by_type(public_events(tmp_path / "public"))
    late_start = grouped["run_start"][1]
    assert late_start["rates"] == {"NVIDIA A40": {}}
    assert late_start["globals"] == {"cap_usd": 30.0}


def test_an_event_type_without_an_allow_list_keeps_only_the_common_fields(tmp_path):
    data = make_data(tmp_path, extra_events=[{"type": "balance", "balance_usd": 1234.5, "account": "acct1"}])
    manifest = export(data, tmp_path / "public")
    last = public_events(tmp_path / "public")[-1]
    assert last == {"type": "balance", "t_wall": last["t_wall"], "t_mono": last["t_mono"], "run_id": RUN_ID,
                    "seq": len(base_events())}
    assert manifest["dropped"]["balance"] == {"account": 1, "balance_usd": 1}


def test_a_line_that_is_not_an_object_is_dropped_and_counted(tmp_path):
    data = make_data(tmp_path)
    with open(data / "raw" / RUN_ID / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write('["not", "an", "event"]\n')
    manifest = export(data, tmp_path / "public")
    assert len(public_events(tmp_path / "public")) == len(base_events())
    assert manifest["dropped"][sanitize.NOT_AN_OBJECT] == {"(line)": 1}


def test_a_value_of_the_wrong_shape_is_dropped_and_counted(tmp_path):
    events = [{"type": "workers", "endpoint_id": EP, "http_status": 200, "summary": ["total", 2],
               "workers": {"id": WK1}},
              {"type": "stop", "reason": "error", "detail": "x", "markers": "M1"},
              {"type": "job_done", "job_seq": 9, "job_id": JOB1, "output": ["a"], "failure": "boom", "error": 5}]
    data = make_data(tmp_path, extra_events=events)
    manifest = export(data, tmp_path / "public")
    workers, stop, done = public_events(tmp_path / "public")[-3:]
    assert (workers["summary"], workers["workers"]) == (None, None)
    assert stop["markers"] is None
    assert (done["output"], done["failure"], done["error"]) == (None, None, None)
    assert manifest["dropped"]["workers"]["summary"] == 1 and manifest["dropped"]["workers"]["workers"] == 1
    assert manifest["dropped"]["stop"] == {"markers": 1}
    assert manifest["dropped"]["job_done"]["output"] == 1
    assert manifest["dropped"]["job_done"]["failure"] == 1 and manifest["dropped"]["job_done"]["error"] == 1


def test_gpu_uuid_hash_is_rekeyed_with_the_salt_and_keeps_its_clusters(tmp_path):
    """HMAC(salt, value)[:16]: the handler keyed it only with the salt id, which the worker sees.
    Equal private hashes stay equal and distinct ones distinct, so cluster counts are kept."""
    second = handler_output(1)
    second["proc"]["gpu_uuid_hash"] = "0123456789abcdef"
    third = handler_output(2)
    third["proc"]["gpu_uuid_hash"] = None
    events = [{"type": "job_done", "job_seq": 7, "job_id": JOB2, "output": second},
              {"type": "job_done", "job_seq": 8, "job_id": JOB3, "output": third}]
    data = make_data(tmp_path, extra_events=events)
    export(data, tmp_path / "public")
    done = by_type(public_events(tmp_path / "public"))["job_done"]
    hashes = [d["output"]["proc"]["gpu_uuid_hash"] if d["output"] else "-" for d in done]
    assert hashes == [hmac_hex(GPU_HASH)[:16]] * 3 + ["-", hmac_hex("0123456789abcdef")[:16], None]
    assert all(h in ("-", None) or re.fullmatch(r"[0-9a-f]{16}", h) for h in hashes)


@pytest.mark.parametrize(
    "cmdline, public, dropped",
    [
        (["/opt/nvidia/nvidia_entrypoint.sh", "python3", "-u", "-c"], ["nvidia_entrypoint.sh"], False),
        (["python3"], ["python3"], False),
        ([HOME + "/venv/bin/python", "--secret-arg"], ["python"], False),
        ([], [], False),
        (None, None, False),
        ("/opt/venv/bin/python -c x", None, True),
        ([7, "x"], None, True),
    ],
)
def test_pid1_cmdline_keeps_only_the_basename_of_its_first_argument(tmp_path, cmdline, public, dropped):
    output = handler_output(1)
    output["proc"]["pid1_cmdline"] = cmdline
    data = make_data(tmp_path, extra_events=[{"type": "job_done", "job_seq": 7, "job_id": JOB2, "output": output}])
    manifest = export(data, tmp_path / "public")
    assert public_events(tmp_path / "public")[-1]["output"]["proc"]["pid1_cmdline"] == public
    assert manifest["dropped"].get("job_done", {}).get("output.proc.pid1_cmdline", 0) == (1 if dropped else 0)


def test_a_platform_error_text_is_clipped_to_600_characters_at_a_token_boundary(tmp_path):
    """An id or address cut in half would no longer match the scanner, so the clip never keeps half
    a token: what is cut goes whole."""
    head = "word " * 119  # 595 characters: the raw endpoint id below straddles character 600
    straddling_id = head + EP + " tail" * 40
    straddling_email = "word " * 118 + EMAIL + " tail" * 40
    short = "Error queuing job: worker " + WK1 + " was not ready"
    events = [{"type": "job_done", "job_seq": n, "job_id": JOB4, "error": text}
              for n, text in enumerate([straddling_id, straddling_email, short], start=20)]
    data = make_data(tmp_path, extra_events=events)
    export(data, tmp_path / "public")
    errors = [e["error"] for e in public_events(tmp_path / "public")[-3:]]
    assert errors[0] == head.rstrip() and errors[1] == ("word " * 118).rstrip()
    assert errors[2] == "Error queuing job: worker " + wk(WK1) + " was not ready"
    assert all(len(e) <= sanitize.ERROR_TEXT_MAX for e in errors)
    assert sanitize._clip("abc " * 200, 600) == ("abc " * 150).rstrip()
    assert sanitize._clip("x" * 700, 600) == ""
    assert sanitize._clip("short", 600) == "short"


def test_json_nested_past_the_parsers_limit_is_plain_text_and_never_crashes(tmp_path):
    deep = "[" * 100_000 + "]" * 100_000
    data = make_data(tmp_path, extra_events=[{"type": "job_done", "job_seq": 60, "job_id": JOB4, "error": deep}])
    export(data, tmp_path / "public")
    assert public_events(tmp_path / "public")[-1]["error"] == ""  # one token longer than 600: cut whole
    events = tmp_path / "events.jsonl"
    events.write_text('{"type":"deviation","detail":' + deep + "}" + AT + "\n", encoding="utf-8")
    assert sanitize.scan(events, private_dict(), raw_ids={}) == []


def test_an_error_or_an_output_held_as_json_text_is_filtered_too(tmp_path):
    """A string that holds one JSON object cannot carry keys past the allow-list: it is filtered
    like a mapping and kept as compact JSON text."""
    output_text = json.dumps({**handler_output(1), "secret_block": {"k": 1}})
    events = [
        {"type": "status", "job_id": JOB4, "http_status": 200, "api_404": None,
         "body": {"id": JOB4, "status": "FAILED", "error": json.dumps(sdk_error()), "output": output_text}},
        {"type": "job_done", "job_seq": 30, "job_id": JOB4, "status": "FAILED", "error": "[1, 2]"},
    ]
    data = make_data(tmp_path, extra_events=events)
    manifest = export(data, tmp_path / "public")
    status, done = public_events(tmp_path / "public")[-2:]
    assert json.loads(status["body"]["error"]) == {"worker_id": wk(WK2)}
    decoded = json.loads(status["body"]["output"])
    assert "secret_block" not in decoded and decoded["proc"]["worker_id"] == wk(WK1)
    assert decoded["proc"]["gpu_uuid_hash"] == hmac_hex(GPU_HASH)[:16]
    assert done["error"] == "[1, 2]"  # JSON, but not an object: plain text, clipped
    assert manifest["dropped"]["status"]["body.error.hostname"] == 1
    assert manifest["dropped"]["status"]["body.output.secret_block"] == 1


def test_ids_are_pseudonymised_by_field_name_however_short(tmp_path):
    """Free text only replaces ids of MIN_RAW_ID_LEN characters or more (shorter ones would match
    ordinary words), but a value in an id field is pseudonymised whatever its length."""
    events = [{"type": "deviation", "kind": "gpu_unreported", "detail": "worker w12 has no gpuTypeId",
               "worker_id": "w12"},
              {"type": "job_done", "job_seq": 40, "job_id": "j9", "worker_id": "w12"}]
    data = make_data(tmp_path, extra_events=events)
    export(data, tmp_path / "public")
    deviation, done = public_events(tmp_path / "public")[-2:]
    assert deviation["worker_id"] == done["worker_id"] == wk("w12")
    assert done["job_id"] == job("j9")
    assert deviation["detail"] == "worker w12 has no gpuTypeId"  # too short to be found in text


def test_a_non_finite_number_is_dropped_so_the_export_stays_json(tmp_path):
    data = make_data(tmp_path, extra_events=[{"type": "spend", "observed_usd": float("nan"), "job_usd": float("inf"),
                                              "final": True}])
    manifest = export(data, tmp_path / "public")
    text = (tmp_path / "public" / "runs" / RUN_ID / "events.jsonl").read_text(encoding="utf-8")
    last = json.loads(text.splitlines()[-1], parse_constant=sanitize._refuse_constant)
    assert (last["observed_usd"], last["job_usd"], last["final"]) == (None, None, True)
    assert manifest["dropped"]["spend"] == {"job_usd": 1, "observed_usd": 1}


def test_bill_bodies_are_allow_listed_and_the_raw_hash_is_rekeyed(tmp_path):
    data = make_data(tmp_path)
    records = [{"startTime": "2026-12-11T09:00:00Z", "endTime": "2026-12-11T10:00:00Z", "serverlessId": EP,
                "gpuAmount": 0.02, "cpuAmount": 0.0, "diskAmount": 0.001, "feeAmount": 0.0, "totalAmount": 0.021,
                "currency": "USD"}]
    text = json.dumps({"records": records,
                       "metadata": {"query": {"startTime": "a", "endTime": "b", "bucketSize": "hour",
                                              "serverlessId": EP, "accountId": "acct-xyz"},
                                    "recordCount": 1, "uniqueServerlessCount": 1, "debug": True,
                                    "totals": {"totalAmount": 0.021, "gpuAmount": 0.02, "cpuAmount": 0.0,
                                               "diskAmount": 0.001, "feeAmount": 0.0, "creditAmount": 0}},
                       "pagination": {"hasNextPage": False}})
    write_bill(data, text=text, query={"serverlessId": EP, "bucketSize": "hour", "startTime": "a",
                                       "endTime": "b", "accountId": "acct-xyz"}, note="kept privately")
    manifest = export(data, tmp_path / "public")
    bill = json.loads((tmp_path / "public" / "bills" / "acct1" / f"{ep(EP)}-20261211T1200Z.json").read_text("utf-8"))
    assert set(bill) == set(sanitize.PUBLIC_BILL_KEYS)
    assert bill["query"] == {"serverlessId": ep(EP), "bucketSize": "hour", "startTime": "a", "endTime": "b"}
    assert set(bill["response"]) == {"records", "metadata"}
    assert bill["response"]["records"] == [{**{k: v for k, v in records[0].items() if k != "currency"},
                                            "serverlessId": ep(EP)}]
    assert bill["response"]["metadata"]["totals"] == {"totalAmount": 0.021, "gpuAmount": 0.02, "cpuAmount": 0.0,
                                                      "diskAmount": 0.001, "feeAmount": 0.0}
    assert bill["raw_response_sha256"] == hmac_hex(hashlib.sha256(text.encode("utf-8")).hexdigest())
    assert manifest["dropped"]["bill"] == {
        "note": 1, "query.accountId": 1, "response.metadata.debug": 1, "response.metadata.query.accountId": 1,
        "response.metadata.totals.creditAmount": 1, "response.pagination": 1, "response.records.currency": 1}
    assert "acct-xyz" not in everything(tmp_path / "public")


def test_exported_bills_reload_in_reconcile(tmp_path):
    """reconcile checks sha256 only for the private form, so the public form must not carry it."""
    data = make_data(tmp_path)
    export(data, tmp_path / "public")
    (record,) = reconcile.load_bills([tmp_path / "public" / "bills"])
    assert (record.endpoint_id, record.gpu_usd, record.total_usd) == (ep(EP), 0.0123, 0.0123)
    (private_record,) = reconcile.load_bills([data / "bills"])
    assert (private_record.start, private_record.end) == (record.start, record.end)


def test_a_bill_query_stored_as_a_query_string_is_pseudonymised(tmp_path):
    data = make_data(tmp_path)
    write_bill(data, "read-0002.json", endpoint_id=EP_STATE_ONLY,
               query=f"serverlessId={EP_STATE_ONLY}&bucketSize=hour&lastN=24")
    export(data, tmp_path / "public")
    bill = json.loads((tmp_path / "public" / "bills" / "acct1" / "read-0002.json").read_text(encoding="utf-8"))
    assert bill["query"] == f"serverlessId={ep(EP_STATE_ONLY)}&bucketSize=hour&lastN=24"
    assert bill["response"]["records"][0]["serverlessId"] == ep(EP_STATE_ONLY)


# ---------------------------------------------------------------------------------------------
# Public export: E0 left out, and the manifest's two outside facts (P1, AD2, AD20, AD52)


def test_calibration_runs_and_their_bills_are_left_out(tmp_path):
    data = make_data(tmp_path)
    e0 = add_run(data, E0_RUN, "E0", E0_EP, t_wall=1765360800.0,
                 start={"protocol_confirmatory_sha256": "5" * 64, "settings": {"id": "E0", "hold_s": 900.0}})
    out = tmp_path / "public"
    manifest = export(data, out, runs=[data / "raw" / RUN_ID, e0])
    assert manifest["runs"] == [RUN_ID]
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == sorted([f"bills/acct1/{ep(EP)}-20261211T1200Z.json", "manifest.json",
                            f"runs/{RUN_ID}/events.jsonl"])
    text = everything(out)
    for value in (E0_RUN, E0_EP, ep(E0_EP), "e0-schnell"):
        assert value not in text  # not even in the manifest
    assert manifest["first_e0_protocol_confirmatory_sha256"] == "5" * 64


def test_an_e0_run_changes_nothing_in_the_export_but_the_first_e0_hash(tmp_path):
    """AD52: the manifest's only facts from outside the exported runs are settled_runs and the first
    E0 hash. So exporting the same runs with and without an E0 run (settled, billed and all) gives
    the same files and the same manifest, apart from first_e0_protocol_confirmatory_sha256. The E0
    run's read made under an identity mismatch [AD82] and its torn sidecar [AD95] are not counted."""
    without = make_data(tmp_path / "a")
    write_ledger(without, [ledger_record(RUN_ID, settled=True)])
    with_e0 = make_data(tmp_path / "b")
    e0 = add_run(with_e0, E0_RUN, "E0", E0_EP, start={"protocol_confirmatory_sha256": "5" * 64})
    write_mismatched_bill(with_e0, f"{E0_RUN}--ep0--20261212T1200Z.json", endpoint_id=E0_EP, run_id=E0_RUN)
    write_mismatched_bill(with_e0, f"{E0_RUN}--ep0--20261212T1300Z.json", place="flag", endpoint_id=E0_EP,
                          run_id=None)  # recognised as E0's by its endpoint alone
    tear(e0)
    write_ledger(with_e0, [ledger_record(RUN_ID, settled=True), ledger_record(E0_RUN, "E0", settled=True)])
    plain = export(without, tmp_path / "a" / "public")
    mixed = export(with_e0, tmp_path / "b" / "public", runs=[with_e0 / "raw" / RUN_ID, e0])
    assert plain["first_e0_protocol_confirmatory_sha256"] is None
    assert mixed["first_e0_protocol_confirmatory_sha256"] == "5" * 64
    assert {k: v for k, v in mixed.items() if k != "first_e0_protocol_confirmatory_sha256"} == {
        k: v for k, v in plain.items() if k != "first_e0_protocol_confirmatory_sha256"}
    assert plain["settled_runs"] == [RUN_ID]
    first, second = tree(tmp_path / "a" / "public"), tree(tmp_path / "b" / "public")
    relative = {path.relative_to(tmp_path / "a" / "public"): data for path, data in first.items()}
    assert relative.keys() == {path.relative_to(tmp_path / "b" / "public") for path in second}
    for rel, data in relative.items():
        if rel.name != "manifest.json":
            assert data == (tmp_path / "b" / "public" / rel).read_bytes()


@pytest.mark.parametrize("source", ["run_start", "state", "ledger"])
def test_a_run_that_any_record_calls_e0_is_left_out(tmp_path, source):
    """The run_start, the state file and the ledger each suffice: when they disagree the run is
    left out, never published by mistake."""
    data = make_data(tmp_path)
    arm = "E0" if source == "run_start" else "E1"
    run = add_run(data, OTHER_RUN, arm, OTHER_EP, state_arm="E0" if source == "state" else arm)
    write_ledger(data, [ledger_record(RUN_ID), ledger_record(OTHER_RUN, "E0" if source == "ledger" else arm)])
    manifest = export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, run])
    assert manifest["runs"] == [RUN_ID]
    assert OTHER_RUN not in everything(tmp_path / "public") and ep(OTHER_EP) not in everything(tmp_path / "public")


def test_the_run_start_arm_is_read_without_regard_to_case_or_spaces(tmp_path):
    data = make_data(tmp_path)
    run = add_run(data, E0_RUN, " e0 ", E0_EP)
    assert export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, run])["runs"] == [RUN_ID]


def test_a_calibration_bill_without_its_run_id_is_left_out_by_its_endpoint(tmp_path):
    data = make_data(tmp_path)
    run = add_run(data, E0_RUN, "E0", E0_EP, bill_run_id=None)
    out = tmp_path / "public"
    export(data, out, runs=[data / "raw" / RUN_ID, run])
    assert sorted(p.name for p in (out / "bills" / "acct1").iterdir()) == [f"{ep(EP)}-20261211T1200Z.json"]


def test_a_charged_calibration_bill_is_left_out_too(tmp_path):
    data = make_data(tmp_path)
    run = add_run(data, E0_RUN, "E0", E0_EP)  # its bill carries a charge
    manifest = export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, run])
    assert [f["path"] for f in manifest["files"] if f["path"].startswith("bills/")] == [
        f"bills/acct1/{ep(EP)}-20261211T1200Z.json"]


def test_the_checks_still_read_the_runs_the_export_leaves_out(tmp_path):
    """A production id or a foreign endpoint in an E0 run still stops the export: those runs feed
    the guards even though they are never published."""
    data = make_data(tmp_path)
    run = add_run(data, E0_RUN, "E0", E0_EP)
    JsonlLog(run / "events.jsonl").append({"type": "teardown", "endpoint_id": PROD_ID, "seq": 99})
    with pytest.raises(ValueError, match="production endpoint id"):
        export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, run])
    shutil.rmtree(run)
    run = add_run(data, E0_RUN, "E0", E0_EP)
    JsonlLog(run / "events.jsonl").append({"type": "workers", "endpoint_id": EP_FOREIGN, "seq": 99})
    with pytest.raises(sanitize.ForeignEndpoint):
        export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, run])
    assert not (tmp_path / "public").exists()


def test_the_first_e0_hash_comes_from_the_earliest_e0_run(tmp_path):
    data = make_data(tmp_path)
    later = add_run(data, E0_RUN, "E0", E0_EP, t_wall=1765400000.0,
                    start={"protocol_confirmatory_sha256": "6" * 64})
    earlier = add_run(data, E0_RUN_2, "E0", E0_EP_2, t_wall=1765300000.0,
                      start={"protocol_confirmatory_sha256": "5" * 64})
    manifest = export(data, tmp_path / "public", runs=[later, data / "raw" / RUN_ID, earlier])
    assert manifest["first_e0_protocol_confirmatory_sha256"] == "5" * 64


@pytest.mark.parametrize("value", [None, 12345, "missing"])
def test_the_first_e0_hash_is_null_when_the_earliest_e0_run_has_none(tmp_path, value):
    data = make_data(tmp_path)
    start = {} if value == "missing" else {"protocol_confirmatory_sha256": value}
    earlier = add_run(data, E0_RUN_2, "E0", E0_EP_2, t_wall=1765300000.0, start=start)
    if value == "missing":
        lines = [json.loads(line) for line in (earlier / "events.jsonl").read_text("utf-8").splitlines()]
        lines[0].pop("protocol_confirmatory_sha256")
        (earlier / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    later = add_run(data, E0_RUN, "E0", E0_EP, t_wall=1765400000.0, start={"protocol_confirmatory_sha256": "6" * 64})
    manifest = export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, earlier, later])
    assert manifest["first_e0_protocol_confirmatory_sha256"] is None


def test_without_an_e0_run_the_first_e0_hash_is_null(tmp_path):
    assert export(make_data(tmp_path), tmp_path / "public")["first_e0_protocol_confirmatory_sha256"] is None


def test_settled_runs_are_the_exported_runs_whose_ledger_bill_is_settled(tmp_path):
    data = make_data(tmp_path)
    other = add_run(data, OTHER_RUN, "E1", OTHER_EP)
    e0 = add_run(data, E0_RUN, "E0", E0_EP)
    add_run(data, "e1-schnell-20261213T093000Z", "E1", "kkkkllll313131")  # in the ledger, not exported
    write_ledger(data, [ledger_record(RUN_ID, settled=True), ledger_record(OTHER_RUN, settled=False),
                        ledger_record(E0_RUN, "E0", settled=True),
                        ledger_record("e1-schnell-20261213T093000Z", settled=True)])
    manifest = export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, other, e0])
    assert manifest["runs"] == sorted([RUN_ID, OTHER_RUN])
    assert manifest["settled_runs"] == [RUN_ID]
    assert all("no ledger" not in note for note in manifest["notes"])


@pytest.mark.parametrize("settled", ["true", 1, None])
def test_only_a_settled_flag_that_is_exactly_true_counts(tmp_path, settled):
    data = make_data(tmp_path)
    write_ledger(data, [ledger_record(RUN_ID, settled=settled)])
    assert export(data, tmp_path / "public")["settled_runs"] == []


def test_without_a_ledger_settled_runs_is_empty_and_the_manifest_says_so(tmp_path):
    manifest = export(make_data(tmp_path), tmp_path / "public")
    assert manifest["settled_runs"] == []
    assert any("no ledger" in note for note in manifest["notes"])


def test_the_ledger_is_found_beside_a_state_dir_given_as_the_state_folder_itself(tmp_path):
    data = make_data(tmp_path)
    write_ledger(data, [ledger_record(RUN_ID, settled=True)])
    assert export(data, tmp_path / "public", state_dir=data / "state")["settled_runs"] == [RUN_ID]


@pytest.mark.parametrize("content", ["{not json", json.dumps({"records": []}), json.dumps([1, 2])])
def test_a_ledger_that_is_not_one_stops_the_export(tmp_path, content):
    data = make_data(tmp_path)
    (data / "state" / "ledger.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="ledger"):
        export(data, tmp_path / "public")
    assert not (tmp_path / "public").exists() and leftovers(data / "state") == []


def test_cli_export_of_chosen_runs_still_reads_the_e0_runs_for_the_first_e0_hash(tmp_path, capsys):
    data = make_data(tmp_path)
    add_run(data, E0_RUN, "E0", E0_EP, start={"protocol_confirmatory_sha256": "5" * 64})
    toml = private_toml(tmp_path / "private.toml")
    out = tmp_path / "public"
    assert sanitize.main(["export", "--private", str(toml), "--data", str(data), "--out", str(out),
                          "--runs", RUN_ID]) == 0
    manifest = manifest_of(out)
    assert manifest["runs"] == [RUN_ID] and manifest["first_e0_protocol_confirmatory_sha256"] == "5" * 64


# ---------------------------------------------------------------------------------------------
# Public export: bill reads made under an identity mismatch (AD82) and the torn counts (AD95)
#
# The storage rule of AD82: the driver stores a read made while the account identity does not
# match as <bills>/<account>/identity_mismatch/<the same file name>.json, in the same form plus
# "identity_ok": false. Such a read counts for nothing, so the export never copies it, and it
# never copies one marked identity_ok false in the account folder either.

MISMATCH_GPU_USD = 0.4321  # an amount only the mismatched reads carry, so their absence can be seen


def mismatch_text(serverless_id: str = EP) -> str:
    return bill_text(serverless_id, records=[
        {"startTime": "2026-12-11T10:00:00Z", "endTime": "2026-12-11T11:00:00Z", "serverlessId": serverless_id,
         "gpuAmount": MISMATCH_GPU_USD, "cpuAmount": 0.0, "diskAmount": 0.0, "feeAmount": 0.0,
         "totalAmount": MISMATCH_GPU_USD}])


def write_mismatched_bill(data: Path, name: str = f"{RUN_ID}--ep0--20261212T1200Z.json", *, place: str = "folder",
                          endpoint_id: str = EP, run_id: str | None = RUN_ID, text: str | None = None,
                          **overrides: Any) -> Path:
    """A read stored under the storage rule [AD82]: "folder" puts it in <account>/identity_mismatch/
    with identity_ok false; "flag" leaves it in the account folder with identity_ok false;
    "folder unmarked" puts it in the subfolder without the flag (the folder alone decides)."""
    flag = {} if place == "folder unmarked" else {sanitize.IDENTITY_OK_KEY: False}
    where = name if place == "flag" else f"{sanitize.IDENTITY_MISMATCH_DIR}/{name}"
    return write_bill(data, where, endpoint_id=endpoint_id, run_id=run_id,
                      text=mismatch_text(endpoint_id) if text is None else text, **{**flag, **overrides})


def tear(run_dir: Path, times: int = 1, log: str = "events.jsonl") -> None:
    """A crash mid-append, repaired as the driver repairs it [L3]: each time, a record cut short is
    moved to <log>.torn, one header line and one base64 line per fragment (jsonl.repair_tail)."""
    path = run_dir / log
    for n in range(times):
        with open(path, "ab") as fh:
            fh.write(('{"type": "workers", "endpoint_id": "' + EP + '", "work').encode("utf-8"))
        assert jsonl.repair_tail(path, t_wall=1765460000.0 + n).action == jsonl.REPAIR_MOVED


@pytest.mark.parametrize("place", ["folder", "flag", "folder unmarked"])
def test_a_bill_read_made_under_an_identity_mismatch_is_never_exported_and_is_counted(tmp_path, place):
    data = make_data(tmp_path)
    write_mismatched_bill(data, place=place)
    out = tmp_path / "public"
    manifest = export(data, out)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == sorted([f"bills/acct1/{ep(EP)}-20261211T1200Z.json", "manifest.json",
                            f"runs/{RUN_ID}/events.jsonl"])
    assert manifest["dropped"]["bill"] == {sanitize.BILL_IDENTITY_MISMATCH: 1}
    assert str(MISMATCH_GPU_USD) not in everything(out) and sanitize.IDENTITY_MISMATCH_DIR not in "\n".join(files)
    (record,) = reconcile.load_bills([out / "bills"])  # the public copy holds the counted read alone
    assert record.gpu_usd == 0.0123
    assert any("identity did not match" in note for note in manifest["notes"])
    assert sanitize.scan([out], private_dict(), raw_ids=sanitize.raw_ids_under(data)) == []


def test_each_mismatched_read_is_counted_and_the_cli_says_how_many_were_left_out(tmp_path, capsys):
    data = make_data(tmp_path)
    write_mismatched_bill(data, f"{RUN_ID}--ep0--20261212T1200Z.json", place="folder")
    write_mismatched_bill(data, f"{RUN_ID}--ep1--20261212T1200Z.json", place="folder", endpoint_id=EP_STATE_ONLY)
    write_mismatched_bill(data, f"{RUN_ID}--ep0--20261212T1300Z.json", place="flag")
    toml = private_toml(tmp_path / "private.toml")
    out = tmp_path / "public"
    assert sanitize.main(["export", "--private", str(toml), "--data", str(data), "--out", str(out)]) == 0
    assert manifest_of(out)["dropped"]["bill"] == {sanitize.BILL_IDENTITY_MISMATCH: 3}
    assert "left out 3 bill read(s) made while the account identity did not match" in capsys.readouterr().out


def test_an_identity_ok_of_true_is_a_counted_read(tmp_path):
    """Only false marks a read as made under a mismatch; the flag itself is not a public bill key."""
    data = make_data(tmp_path)
    write_bill(data, "read-0002.json", **{sanitize.IDENTITY_OK_KEY: True})
    manifest = export(data, tmp_path / "public")
    assert (tmp_path / "public" / "bills" / "acct1" / "read-0002.json").is_file()
    assert manifest["dropped"]["bill"] == {sanitize.IDENTITY_OK_KEY: 1}


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_an_identity_ok_that_is_neither_true_nor_false_stops_the_export(tmp_path, value):
    """The export cannot tell whether such a read counts, so it publishes nothing rather than guess."""
    data = make_data(tmp_path)
    write_bill(data, "read-0002.json", **{sanitize.IDENTITY_OK_KEY: value})
    out = tmp_path / "public"
    with pytest.raises(ValueError, match="identity_ok must be true or false"):
        export(data, out)
    assert not out.exists() and leftovers(data / "state") == []


def test_a_file_outside_the_account_folders_is_never_exported_and_is_counted(tmp_path):
    """Every reader that counts bills reads only bills/*/*.json, so the export keeps to it too."""
    data = make_data(tmp_path)
    for where in ("stray.json", "acct1/archive/old.json"):
        text = bill_text(EP)
        write_json(data / "bills" / where, {"read_wall": 1765452600.0, "run_id": RUN_ID, "endpoint_ids": [EP],
                                            "query": {"serverlessId": EP}, "response": text,
                                            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})
    out = tmp_path / "public"
    manifest = export(data, out)
    assert [f["path"] for f in manifest["files"] if f["path"].startswith("bills/")] == [
        f"bills/acct1/{ep(EP)}-20261211T1200Z.json"]
    assert manifest["dropped"]["bill"] == {sanitize.BILL_OUTSIDE: 2}


def test_reads_made_under_an_identity_mismatch_still_feed_the_checks(tmp_path):
    """Left out, never unchecked: a foreign endpoint, a production id or a damaged response in such a
    read still stops the export, as it does in the runs the export leaves out."""
    data = make_data(tmp_path)
    path = write_mismatched_bill(data, endpoint_id=EP_FOREIGN)
    with pytest.raises(sanitize.ForeignEndpoint):
        export(data, tmp_path / "public")
    path.unlink()
    path = write_mismatched_bill(data, place="flag", text=bill_text(PROD_ID))
    with pytest.raises(ValueError, match="production endpoint id"):
        export(data, tmp_path / "public")
    path.unlink()
    write_mismatched_bill(data, sha256="0" * 64)
    with pytest.raises(ValueError, match="does not match its sha256"):
        export(data, tmp_path / "public")
    assert not (tmp_path / "public").exists() and leftovers(data / "state") == []


def test_the_manifest_carries_each_exported_runs_torn_counts_from_the_private_data(tmp_path):
    """AD95: the counts analysis takes from the sidecars, which the export never copies."""
    data = make_data(tmp_path)
    other = add_run(data, OTHER_RUN, "E1", OTHER_EP)
    plain = add_run(data, "e1-schnell-20261213T093000Z", "E1", "kkkkllll313131")
    tear(data / "raw" / RUN_ID, times=2)
    JsonlLog(other / "api.jsonl").append({"t": 1765445400.0, "method": "GET", "status": 200})
    tear(other, log="api.jsonl")
    with open(other / "api.jsonl.torn", "a", encoding="utf-8") as fh:  # lines that hold no fragment header
        fh.write('not json\n{"note": "no offset"}\n[1, 2]\n')
    out = tmp_path / "public"
    manifest = export(data, out, runs=[data / "raw" / RUN_ID, other, plain])
    assert manifest["torn"] == {
        "sidecars": 2, "fragments": 3,
        "by_run": {RUN_ID: {"sidecars": 1, "fragments": 2}, OTHER_RUN: {"sidecars": 1, "fragments": 1},
                   plain.name: {"sidecars": 0, "fragments": 0}},
    }
    assert set(manifest["torn"]["by_run"]) == set(manifest["runs"]) and manifest == manifest_of(out)
    assert not [p for p in out.rglob("*") if p.name.endswith(".torn")]
    assert any("torn" in note for note in manifest["notes"])
    assert len(public_events(out)) == len(base_events())  # the repaired events file is exported whole


def test_the_torn_counts_follow_the_run_ids_the_export_names(tmp_path):
    """A run id that names a raw id (an odd folder name) is keyed by its public form, as in `runs`."""
    data = make_data(tmp_path)
    odd = add_run(data, f"e1-{EP_STATE_ONLY}", "E1", OTHER_EP)
    tear(odd)
    manifest = export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, odd])
    assert manifest["torn"]["by_run"][f"e1-{ep(EP_STATE_ONLY)}"] == {"sidecars": 1, "fragments": 1}
    assert sorted(manifest["torn"]["by_run"]) == manifest["runs"]


# ---------------------------------------------------------------------------------------------
# Public export: the simulate flags (L4)


def test_the_simulate_flag_check_refuses_the_export_before_anything_else(tmp_path, simulate_flags):
    data = make_data(tmp_path)
    write_bill(data, "read-0002.json", endpoint_id=EP_FOREIGN)  # would be a ForeignEndpoint otherwise
    out = tmp_path / "public"
    simulate_flags.problems.append(f"run {RUN_ID}: a real (not simulated) run lies outside the real data folder")
    with pytest.raises(sanitize.SimulateFlagMismatch, match="lies outside the real data folder"):
        export(data, out)
    assert not out.exists() and leftovers(data / "state") == [] and leftovers(tmp_path) == []


def test_the_simulate_flag_check_judges_every_run_against_the_real_data_folder(tmp_path, simulate_flags):
    data = make_data(tmp_path)
    e0 = add_run(data, E0_RUN, "E0", E0_EP)
    export(data, tmp_path / "public", runs=[data / "raw" / RUN_ID, e0])
    assert simulate_flags.calls == [{"run_dirs": [data / "raw" / RUN_ID, e0], "real": sanitize.REAL_DATA_DIR,
                                     "public_export": False}]
    assert sanitize.REAL_DATA_DIR == ROOT / "data"


def test_the_simulate_flag_check_is_the_gates_function(tmp_path, monkeypatch):
    seen: list[tuple[Any, ...]] = []

    def simulate_flag_problems(run_dirs: Any, *, real: Any, public_export: bool = False) -> list[str]:
        seen.append((list(run_dirs), real, public_export))
        return ["run x: problem"]

    stub = types.ModuleType("s2zbench.gates")
    stub.simulate_flag_problems = simulate_flag_problems
    monkeypatch.setitem(sys.modules, "s2zbench.gates", stub)
    monkeypatch.setattr(s2zbench, "gates", stub, raising=False)
    assert REAL_SIMULATE_CHECK([tmp_path], real=tmp_path / "data", public_export=False) == ["run x: problem"]
    assert seen == [([tmp_path], tmp_path / "data", False)]


def real_gates() -> Any:
    try:
        from s2zbench import gates
    except ImportError as exc:  # the gates group's module; this test runs once it exists
        pytest.skip(f"s2zbench.gates is not importable yet: {exc}")
    if not hasattr(gates, "simulate_flag_problems"):
        pytest.skip("s2zbench.gates has no simulate_flag_problems yet")
    return gates


@pytest.mark.parametrize("simulate, inside, refused", [(True, False, False), (False, False, True),
                                                        (True, True, True), (False, True, False)])
def test_the_simulate_flags_with_the_real_gates_module(tmp_path, monkeypatch, simulate, inside, refused):
    real_gates()
    monkeypatch.setattr(sanitize, "_simulate_flag_problems", REAL_SIMULATE_CHECK)
    data = make_data(tmp_path, simulate=simulate)
    monkeypatch.setattr(sanitize, "REAL_DATA_DIR", data if inside else tmp_path / "real-data")
    (tmp_path / "real-data").mkdir()
    out = tmp_path / "public"
    if refused:
        with pytest.raises(sanitize.SimulateFlagMismatch):
            export(data, out)
        assert not out.exists()
    else:
        assert export(data, out)["runs"] == [RUN_ID]


def test_gates_recognises_the_export_as_a_public_export(tmp_path):
    gates = real_gates()
    if not hasattr(gates, "is_public_export"):
        pytest.skip("s2zbench.gates has no is_public_export yet")
    out = tmp_path / "public"
    export(make_data(tmp_path), out)
    assert gates.is_public_export(out) and not gates.is_public_export(tmp_path / "data")


def test_cli_reports_a_simulate_flag_problem_with_exit_2(tmp_path, capsys, simulate_flags):
    data = make_data(tmp_path)
    toml = private_toml(tmp_path / "private.toml")
    simulate_flags.problems.append(f"run {RUN_ID}: a simulated run lies inside the real data folder")
    status = sanitize.main(["export", "--private", str(toml), "--data", str(data), "--out", str(tmp_path / "p")])
    assert status == 2
    assert "simulate-flag check" in capsys.readouterr().err
    assert not (tmp_path / "p").exists()


# ---------------------------------------------------------------------------------------------
# Public export: staging, refusals and replacement (v0.4 behaviour kept)


def test_export_is_deterministic_and_replaces_an_earlier_export(tmp_path):
    data = make_data(tmp_path)
    first = export(data, tmp_path / "public")
    second = export(data, tmp_path / "again")
    assert first == second
    for entry in first["files"]:
        assert (tmp_path / "public" / entry["path"]).read_bytes() == (tmp_path / "again" / entry["path"]).read_bytes()
    assert export(data, tmp_path / "public") == first
    assert leftovers(tmp_path) == [] and leftovers(data / "state") == []


@pytest.mark.parametrize("schema", ["s2zb.public.v1", "s2zb.public.v2", "s2zb.public.v3"])
def test_an_earlier_export_is_replaced(tmp_path, schema):
    data = make_data(tmp_path)
    out = tmp_path / "public"
    write_json(out / "manifest.json", {"schema": schema, "files": []})
    (out / "old.txt").write_text("from an earlier export", encoding="utf-8")
    export(data, out)
    assert not (out / "old.txt").exists()
    assert manifest_of(out)["schema"] == "s2zb.public.v3"


def test_staging_and_parking_folders_live_under_the_state_folder(tmp_path, monkeypatch):
    """Under <data>/state/ (git-ignored), an interrupted export can never leave files git would stage."""
    data = make_data(tmp_path)
    out = tmp_path / "public"
    export(data, out)  # so that the second export parks this one while it swaps
    made = []
    real_mkdtemp = sanitize.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        made.append((kwargs.get("prefix"), Path(kwargs["dir"]).resolve()))
        return real_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(sanitize.tempfile, "mkdtemp", recording_mkdtemp)
    export(data, out)
    state = (data / "state").resolve()
    assert made == [(sanitize.STAGING_PREFIX, state), (sanitize.PREVIOUS_PREFIX, state)]
    assert leftovers(data / "state") == [] and leftovers(tmp_path) == []


def test_an_interrupted_export_cleans_up_and_leaves_out_dir_alone(tmp_path, monkeypatch):
    data = make_data(tmp_path)
    out = tmp_path / "public"
    export(data, out)
    before = tree(out)

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(sanitize, "_swap_into_place", interrupted)
    with pytest.raises(KeyboardInterrupt):
        export(data, out)
    assert tree(out) == before
    assert leftovers(data / "state") == [] and leftovers(tmp_path) == []


def test_a_leftover_staging_folder_under_state_is_not_read_as_state(tmp_path):
    data = make_data(tmp_path)
    stale = data / "state" / (sanitize.STAGING_PREFIX + "old") / "bills" / "acct1"
    write_json(stale / "x.json", {"endpoint_ids": [ep(EP)], "response": {"records": []}, "created": [EP_FOREIGN]})
    out = tmp_path / "public"
    export(data, out, state_dir=data / "state")
    assert sanitize.scan([out], private_dict(), raw_ids=sanitize.raw_ids_under(data)) == []


@pytest.mark.parametrize(
    "planted, kind, value",
    [
        ({"type": "stop", "reason": "spend", "detail": f"compare with {PROD_ID}"}, "production_endpoint_id", PROD_ID),
        ({"type": "deviation", "kind": "note", "detail": f"mail {EMAIL}"}, "email", EMAIL),
        ({"type": "stop", "reason": "error", "detail": f"POST https://{WD_HOST}/x"}, "workers_dev", WD_HOST),
        ({"type": "deviation", "kind": "note", "detail": f"salt {SALT}"}, "salt", SALT),
        ({"type": "deviation", "kind": "note", "detail": f"cred {REGISTRY_ID}"}, "registry_id", REGISTRY_ID),
        ({"type": "create_unknown", "name": "x", "resolution": "absent", "detail": f"pulled {NAMESPACE}/other:latest"},
         "docker_namespace", NAMESPACE),
        ({"type": "job_done", "job_seq": 50, "job_id": JOB1, "error": f"token {API_KEY} refused"}, "api_key", API_KEY),
    ],
)
def test_export_refuses_when_an_identifier_would_survive(tmp_path, planted, kind, value):
    data = make_data(tmp_path, extra_events=[planted])
    out = tmp_path / "public"
    with pytest.raises(sanitize.ExportLeak) as caught:
        export(data, out)
    assert kind in {hit.kind for hit in caught.value.hits}
    assert all(hit.file.startswith(out.as_posix() + "/runs/") for hit in caught.value.hits)
    assert value.lower() not in str(caught.value).lower()
    assert not out.exists()
    assert leftovers(tmp_path) == [] and leftovers(data / "state") == []


def test_a_field_off_the_allow_list_cannot_leak_even_when_it_holds_an_identifier(tmp_path):
    """The v0.4 export refused when an unknown field held a private value; v0.5 never publishes
    the field at all, so the same data exports cleanly."""
    planted = {"type": "workers", "endpoint_id": EP, "http_status": 200,
               "workers": [{"id": WK1, "image": f"{NAMESPACE}/other-repo:latest", "userId": USER_ID}]}
    data = make_data(tmp_path, extra_events=[planted])
    manifest = export(data, tmp_path / "public")
    assert manifest["dropped"]["workers"] == {"workers.gpuCount": 2, "workers.image": 3, "workers.userId": 1}
    assert NAMESPACE not in everything(tmp_path / "public") and USER_ID not in everything(tmp_path / "public")


def test_failed_export_leaves_the_earlier_export_untouched(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "public"
    export(data, out)
    before = tree(out)
    append_events(data, [{"type": "stop", "reason": "note", "detail": f"mail {EMAIL}"}])
    with pytest.raises(sanitize.ExportLeak):
        export(data, out)
    assert tree(out) == before
    assert leftovers(tmp_path) == [] and leftovers(data / "state") == []


def test_export_refuses_a_production_id_recorded_as_a_benchmark_id(tmp_path):
    data = make_data(tmp_path, extra_events=[{"type": "teardown", "endpoint_id": PROD_ID, "deleted": False}])
    with pytest.raises(ValueError, match="production endpoint id"):
        export(data, tmp_path / "public")
    assert not (tmp_path / "public").exists()


@pytest.mark.parametrize("where", ["bill endpoint", "bill record only", "event"])
def test_a_foreign_endpoint_id_fails_closed_and_leaves_out_dir_untouched(tmp_path, where):
    """Only endpoints in a run state file's created list may be published, even pseudonymised."""
    data = make_data(tmp_path)
    out = tmp_path / "public"
    export(data, out)
    before = tree(out)
    if where == "bill endpoint":  # e.g. an account-wide read stored by mistake
        write_bill(data, "read-0002.json", endpoint_id=EP_FOREIGN)
    elif where == "bill record only":  # the read names our endpoint, a record names another
        write_bill(data, "read-0002.json", endpoint_id=EP, text=bill_text(EP_FOREIGN))
    else:
        append_events(data, [{"type": "workers", "endpoint_id": EP_FOREIGN, "http_status": 200, "workers": []}])
    with pytest.raises(sanitize.ForeignEndpoint) as caught:
        export(data, out)
    assert "1 " in str(caught.value) and EP_FOREIGN not in str(caught.value)
    assert tree(out) == before
    assert leftovers(tmp_path) == [] and leftovers(data / "state") == []
    with pytest.raises(sanitize.ForeignEndpoint):
        export(data, tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()


def test_without_state_files_every_endpoint_is_foreign(tmp_path):
    data = make_data(tmp_path)
    (data / "state" / "runs" / f"{RUN_ID}.json").unlink()
    with pytest.raises(sanitize.ForeignEndpoint):
        export(data, tmp_path / "public")
    assert not (tmp_path / "public").exists()


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"sha256": "e" * 64}, "does not match its sha256"),
        ({"response": "<html>busy</html>", "sha256": hashlib.sha256(b"<html>busy</html>").hexdigest()}, "not valid JSON"),
        ({"response": "[1, 2]", "sha256": None}, "not a JSON object"),
        ({"response": '{"records": [], "total": NaN}', "sha256": None}, "not valid JSON"),
        ({"response": None}, "has no response"),
    ],
)
def test_a_bill_whose_response_cannot_be_checked_stops_the_export(tmp_path, overrides, message):
    data = make_data(tmp_path)
    write_bill(data, **overrides)
    with pytest.raises(ValueError, match=message):
        export(data, tmp_path / "public")
    assert not (tmp_path / "public").exists()
    assert leftovers(data / "state") == []


def test_export_refuses_an_out_dir_that_holds_something_else(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "public"
    out.mkdir()
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="earlier public export"):
        export(data, out)
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("out_rel", ["data", f"data/raw/{RUN_ID}/public", "data/bills/public", "data/state"])
def test_export_refuses_an_out_dir_that_overlaps_the_inputs(tmp_path, out_rel):
    data = make_data(tmp_path)
    with pytest.raises(ValueError, match="overlaps"):
        export(data, tmp_path / out_rel)
    assert sanitize.raw_ids_under(data) == RAW_IDS


def test_export_requires_events_in_every_run_dir(tmp_path):
    data = make_data(tmp_path)
    empty = data / "raw" / "E1-never-started"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        sanitize.export_public([empty], data / "bills", tmp_path / "public", private_dict())


# ---------------------------------------------------------------------------------------------
# Command line


def test_cli_scan_prints_masked_findings_and_sets_the_exit_status(tmp_path, capsys):
    data = make_data(tmp_path)
    toml = private_toml(tmp_path / "private.toml")
    leaky = tmp_path / "leaky.txt"
    leaky.write_text(f"see {EMAIL} and {JOB2}\n", encoding="utf-8")
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing here\n", encoding="utf-8")

    assert sanitize.main(["scan", str(leaky), "--private", str(toml), "--data", str(data)]) == 1
    printed = capsys.readouterr().out
    assert "<email>" in printed and "<job_id>" in printed and "2 identifier(s) found" in printed
    assert EMAIL not in printed and JOB2 not in printed

    assert sanitize.main(["scan", str(clean), "--private", str(toml), "--data", str(data)]) == 0
    assert "clean" in capsys.readouterr().out


def test_cli_export_writes_data_that_then_scans_clean(tmp_path, capsys):
    data = make_data(tmp_path)
    toml = private_toml(tmp_path / "private.toml")
    out = tmp_path / "public"
    assert sanitize.main(["export", "--private", str(toml), "--data", str(data), "--out", str(out)]) == 0
    assert "the scan is clean" in capsys.readouterr().out
    assert (out / "manifest.json").is_file()
    assert sanitize.main(["scan", str(out), "--private", str(toml), "--data", str(data)]) == 0
    assert sanitize.main(["export", "--private", str(toml), "--data", str(data), "--out", str(out),
                          "--runs", RUN_ID]) == 0


def test_cli_export_reports_a_foreign_endpoint_without_the_id(tmp_path, capsys):
    data = make_data(tmp_path)
    write_bill(data, "read-0002.json", endpoint_id=EP_FOREIGN)
    toml = private_toml(tmp_path / "private.toml")
    assert sanitize.main(["export", "--private", str(toml), "--data", str(data), "--out", str(tmp_path / "p")]) == 2
    err = capsys.readouterr().err
    assert "allow-list" in err and EP_FOREIGN not in err


def test_cli_explains_a_missing_private_config(tmp_path, capsys):
    status = sanitize.main(["scan", str(tmp_path), "--private", str(tmp_path / "absent.toml"),
                            "--data", str(tmp_path)])
    assert status == 2
    assert "init-private" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------
# The export reproduces the reconcile and numbers.json exactly (P1, AD95)
#
# One documented `simulate` call (README, "Rehearsing offline with `simulate`"), through the
# driver and tests/fake_runpod.py, gives runs and bills as the pipeline writes them: the E1 pilot
# and twelve confirmatory runs of four models on two GPU types (A40 in E2 and E3, L40S in E4), so
# eight model x GPU groups and two within-GPU groups. The reconcile and numbers.json are then built
# twice, the way the driver's `report` builds them: from the private data, with settled_runs read
# from the ledger, and from the export alone, with the manifest's settled_runs and first E0 hash
# (analysis takes the manifest's torn counts itself when it reads an export [AD95]). Raw ids in the
# private results are mapped to their pseudonyms, and then the two must be equal: exactly, list
# order included, with nothing normalised [AD95].
#
# Reconcile and analysis order their per-endpoint lists by the order rule, and analysis takes the
# torn counts from the manifest when it reads an export, so every value, list order and torn count
# must reproduce [AD95]. Any difference fails the test; its message says when the difference is
# list order alone, or the torn counts alone.

SIM_ARMS = "E1,E2,E3,E4"
# Bootstrap draws for both sides' reconcile and numbers.json. The driver's report uses the modules'
# defaults; the comparison needs only the same draws on both sides, and fewer keep this quick.
REPRO_N_BOOT = 200


def run_start_of(run: Path) -> dict:
    return next((e for e in read_jsonl(run / "events.jsonl") if isinstance(e, dict) and e.get("type") == "run_start"),
                {})


@pytest.fixture(scope="module")
def simulated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`simulate --arm E1,E2,E3,E4 --seed 0 --data-dir <a fresh temporary folder>`. The figures of
    simulate's closing report are not drawn (figures.render returns no file): nothing here reads
    them, and matplotlib would take as long as the rest of the call."""
    from s2zbench import driver, figures

    data = tmp_path_factory.mktemp("sim") / "data"
    out, err = io.StringIO(), io.StringIO()
    runtime = driver.Runtime(root=ROOT, out=out, err=err, install_signals=False)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(figures, "render", lambda numbers, out_dir: [])
            code = driver.main(["--plan", str(ROOT / "config" / "plan.toml"), "--data-dir", str(data), "simulate",
                                "--arm", SIM_ARMS, "--seed", "0"], runtime)
    except Exception as exc:  # the driver's simulate, which these tests only use to make data
        if not sanitize.run_dirs_under(data / "raw"):
            pytest.skip(f"`simulate --arm {SIM_ARMS}` could not run, so there is no data to export: "
                        f"{type(exc).__name__}: {exc}")
        code = None
    arms = {run_start_of(run).get("arm") for run in sanitize.run_dirs_under(data / "raw")}
    assert arms == set(SIM_ARMS.split(",")) and any((data / "bills").rglob("*.json")), (
        code, out.getvalue()[-3000:], err.getvalue()[-3000:])
    return data


def private_copy(simulated: Path, tmp_path: Path, *, unsettled: Collection[str] = (),
                 torn: Mapping[str, int] | None = None) -> Path:
    """A copy of the simulated data in which every run's bill is settled (the +24 h read's outcome
    under v0.5) except those of the runs in `unsettled`, and run r has torn[r] fragments moved to
    its events sidecar."""
    data = tmp_path / "data"
    shutil.copytree(simulated, data, ignore=shutil.ignore_patterns("analysis", "public"))
    ledger_path = data / "state" / "ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    for record in ledger["runs"]:
        bill = record.get("bill") if isinstance(record.get("bill"), dict) else {}
        record["bill"] = {**bill, "settled": record["run_id"] not in unsettled}
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    for run_id, times in (torn or {}).items():
        tear(data / "raw" / run_id, times=times)
    return data


def unsettled_runs(data: Path, private: Mapping[str, Any]) -> list[str]:
    """Three confirmatory runs whose bills stay unsettled, on both GPU types: an A40 run and an
    L40S run whose endpoints sort one way by raw id and the other way by pseudonym, and a run of
    the other A40 arm. A list ordered by endpoint id or pseudonym instead of by the order rule then
    cannot come out the same on both sides by chance."""
    salt = sanitize.identifiers_from(private).salt
    runs: dict[str, tuple[str, str, str]] = {}  # run id -> (arm, GPU, endpoint id)
    for path in sorted((data / "state" / "runs").glob("*.json")):
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["arm"] in constants.CONFIRMATORY_ARMS and state["created"]:
            gpu = run_start_of(data / "raw" / state["run_id"])["settings"]["gpu"]
            runs[state["run_id"]] = (state["arm"], gpu, state["created"][0]["endpoint_id"])

    def disagree(a: str, b: str) -> bool:
        raw_a, raw_b = runs[a][2], runs[b][2]
        return (raw_a < raw_b) != (sanitize.pseudonym(salt, "ep", raw_a) < sanitize.pseudonym(salt, "ep", raw_b))

    a40 = sorted(run for run, (_, gpu, _) in runs.items() if gpu == "A40")
    l40s = sorted(run for run, (_, gpu, _) in runs.items() if gpu == "L40S")
    pair = next(((a, b) for a in a40 for b in l40s if disagree(a, b)), None)
    assert pair is not None, "no A40 and L40S endpoints sort one way by raw id and the other by pseudonym"
    third = next(run for run in a40 if runs[run][0] != runs[pair[0]][0])
    return [*pair, third]


def sim_private() -> dict:
    return sanitize.load_private_file(ROOT / "tests" / "fixtures" / "sim_private.toml")


def analyse(run_dirs: list[Path], bills: Path, settled: set[str], out_dir: Path, *,
            first_e0: str | None = None) -> tuple[dict, dict]:
    """The scope-all reconcile and numbers.json as the driver's `report` builds them (with
    REPRO_N_BOOT draws): labels and sessions from the events before the first recovery_start plus
    every endpoint_deleted, only the confirmatory runs in the reconcile, every stored bill read, and
    the settled runs given. analysis gets the run directories as the driver passes them, so for an
    export <export>/runs/<run id>, beside the export's manifest.json."""
    from s2zbench import analysis, costmodel, labeller
    from s2zbench.jsonl import before_marker

    sessions: list[Any] = []
    starts: list[dict] = []
    deleted: dict[str, float] = {}
    meta: dict[str, dict] = {}
    for run in run_dirs:
        whole = [e for e in read_jsonl(run / "events.jsonl") if isinstance(e, dict)]
        events = before_marker(whole)
        start = next((e for e in events if e.get("type") == "run_start"), None)
        if start is None or start.get("arm") not in constants.CONFIRMATORY_ARMS:
            continue
        idle = costmodel.idle_timeout_from_events(events)
        labels = labeller.label_jobs(events, idle)
        tail = [e for e in whole[len(events):] if e.get("type") == "endpoint_deleted"]
        sessions += costmodel.sessions_from_events(events + tail, labels, idle)
        starts.append(start)
        meta[start["run_id"]] = {"arm": start["arm"], "model": start["model"], "start_wall": start["t_wall"]}
        deleted.update({e["endpoint_id"]: e["deleted_wall"] for e in whole if e.get("type") == "endpoint_deleted"})
    left_out = {p.resolve() for p in sanitize.calibration_bills(run_dirs, bills)}  # [AD147] as the driver
    files = [p for p in reconcile._bill_files([bills]) if p.resolve() not in left_out]
    report = reconcile.reconcile(
        sessions, reconcile.load_bills(files), costmodel.rates_from_events(starts), scope="all",
        arms_ran=sorted({s["arm"] for s in starts}), deleted_walls=deleted, settled_runs=settled,
        reads=reconcile.load_bills(files, latest_only=False), run_meta=meta, n_boot=REPRO_N_BOOT)
    numbers = analysis.summarize(run_dirs, bills, report, out_dir=out_dir, n_boot=REPRO_N_BOOT,
                                 first_e0_confirmatory_sha256=first_e0, left_out_bills=left_out)
    return report.to_dict(), numbers


def export_and_analyse(data: Path, tmp_path: Path) -> tuple[dict, dict[str, Any], dict[str, Any]]:
    """Export `data`, then build the reconcile and numbers.json from the private data and from the
    export alone. Returns the manifest and the two sides' results by name."""
    private = sim_private()
    runs = sanitize.run_dirs_under(data / "raw")
    out = tmp_path / "public"
    manifest = sanitize.export_public(runs, data / "bills", out, private, state_dir=data / "state" / "runs")
    private_report, private_numbers = analyse(runs, data / "bills", settled_in(data), tmp_path / "private-analysis")
    public_runs = sorted(d for d in (out / "runs").iterdir() if (d / "events.jsonl").is_file())
    public_report, public_numbers = analyse(public_runs, out / "bills", set(manifest["settled_runs"]),
                                            tmp_path / "public-analysis",
                                            first_e0=manifest["first_e0_protocol_confirmatory_sha256"])
    return (manifest, {"reconcile": private_report, "numbers.json": private_numbers},
            {"reconcile": public_report, "numbers.json": public_numbers})


def settled_in(data: Path) -> set[str]:
    ledger = json.loads((data / "state" / "ledger.json").read_text(encoding="utf-8"))
    return {r["run_id"] for r in ledger["runs"] if isinstance(r.get("bill"), dict) and r["bill"].get("settled") is True}


def pseudonymised(data: Path, private: dict) -> Any:
    """A function that rewrites every raw id in a result into its pseudonym, as the export does."""
    scrubber = sanitize._Scrubber(sanitize.identifiers_from(private), sanitize.raw_ids_under(data))

    def mapped(value: Any) -> Any:
        if isinstance(value, str):
            return scrubber.text(value)
        if isinstance(value, list):
            return [mapped(item) for item in value]
        if isinstance(value, dict):
            return {mapped(k) if isinstance(k, str) else k: mapped(v) for k, v in value.items()}
        return value

    return mapped


def without_torn(value: Any) -> Any:
    """`value` without its torn counts (keys torn_*), list order kept, for the failure message:
    numbers.json counts them from the sidecars, which only the private data holds, and from the
    manifest's torn key for an export [AD95]."""
    if isinstance(value, dict):
        return {k: without_torn(v) for k, v in value.items() if not str(k).startswith("torn_")}
    if isinstance(value, list):
        return [without_torn(item) for item in value]
    return value


def order_free(value: Any) -> Any:
    """For the failure message only: `value` without its torn counts, every list of records or
    strings sorted and every string reduced to its sorted words, so two results equal under it
    differ in list order alone. Lists of numbers (CIs, coefficients) keep their order."""
    if isinstance(value, dict):
        return {k: order_free(v) for k, v in value.items() if not str(k).startswith("torn_")}
    if isinstance(value, list):
        items = [order_free(item) for item in value]
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in items):
            return items
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if isinstance(value, str):
        return ("<text>", *sorted(re.split(r"[\s;,()]+", value)))
    return value


def difference_paths(a: Any, b: Any, path: str = "") -> list[str]:
    """Where two results differ: dotted paths, list positions in brackets."""
    if isinstance(a, dict) and isinstance(b, dict):
        found: list[str] = []
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                found.append(f"{path}.{key} (one side only)")
            elif a[key] != b[key]:
                found += difference_paths(a[key], b[key], f"{path}.{key}")
        return found
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) if x != y for p in difference_paths(x, y, f"{path}[{i}]")]
    return [path or "(whole)"]


def check_reproduced(private: Mapping[str, Any], public: Mapping[str, Any], mapped: Any) -> None:
    """Each private result, its raw ids mapped to their pseudonyms, must equal the public one
    exactly, list order and torn counts included [AD95]. Every result is compared first; any
    difference then fails, and the message says when it is the torn counts alone (the manifest's
    torn key, which analysis reads for an export) or list order alone (the order rule)."""
    failures: list[str] = []
    for name, value in private.items():
        mine, theirs = mapped(value), public[name]
        if mine == theirs:
            continue
        where = difference_paths(mine, theirs)
        text = f"{name}: {len(where)} difference(s), first at {', '.join(where[:8])}"
        if without_torn(mine) == without_torn(theirs):
            text += " (the torn counts alone: the manifest's torn key of AD95)"
        elif order_free(mine) == order_free(theirs):
            text += " (list order alone, apart from torn counts: the order rule of AD95)"
        failures.append(text)
    if failures:
        pytest.fail("the export does not reproduce " + "; ".join(failures))


def test_the_simulated_runs_lose_no_output_row_or_status_key(simulated, tmp_path):
    """The handler's outputs, the worker rows and the status bodies, as the fake builds them from
    the handler's own key tuples, are wholly on the allow-lists: nothing under them is dropped."""
    data = private_copy(simulated, tmp_path)
    manifest = sanitize.export_public(sanitize.run_dirs_under(data / "raw"), data / "bills", tmp_path / "public",
                                      sim_private(), state_dir=data / "state" / "runs")
    nested = {label: [p for p in paths if "." in p] for label, paths in manifest["dropped"].items()}
    assert not nested.get("job_done") and not nested.get("status") and not nested.get("workers")
    assert "bill" not in manifest["dropped"]
    for kind, names in sanitize.POLICY_DROPPED.items():
        for name in names:
            assert manifest["dropped"][kind][name] >= 1
    assert sanitize.scan([tmp_path / "public"], sim_private(), data_dir=data) == []


def test_the_export_reproduces_numbers_json_exactly_with_unsettled_endpoints(simulated, tmp_path):
    """P1 under AD95: the export reproduces the reconcile and numbers.json exactly, list order
    included, on data with three unsettled endpoints on two GPU types (so C1 is not evaluable, and
    one joined reason names them all), eight model x GPU groups, and torn sidecars in the pilot run
    and in a confirmatory run, whose counts only the manifest carries."""
    unsettled = unsettled_runs(simulated, sim_private())
    pilots = [run.name for run in sanitize.run_dirs_under(simulated / "raw") if run_start_of(run)["arm"] == "E1"]
    assert len(pilots) == 2  # schnell, and krea for the repeat [AD163]
    torn = {pilots[0]: 1, unsettled[2]: 2}
    data = private_copy(simulated, tmp_path, unsettled=unsettled, torn=torn)
    manifest, private, public = export_and_analyse(data, tmp_path)
    names = [run.name for run in sanitize.run_dirs_under(data / "raw")]
    assert manifest["settled_runs"] == sorted(settled_in(data)) == sorted(set(names) - set(unsettled))
    assert manifest["torn"] == {"sidecars": 2, "fragments": 3, "by_run": {
        name: {"sidecars": int(name in torn), "fragments": torn.get(name, 0)} for name in names}}

    # What the comparison covers: C1 not evaluable for each unsettled endpoint, named in one joined
    # reason; eight model x GPU groups on both GPU types; and analysis counting from the sidecars
    # exactly what the manifest carries for the export.
    report, numbers = private["reconcile"], private["numbers.json"]
    assert report["c1"]["b"]["evaluable"] is False
    assert all(any(run in reason for reason in report["c1"]["b"]["not_evaluable_reasons"]) for run in unsettled)
    assert all(run in numbers["C1"]["verdicts"]["b"]["not_evaluable_reason"] for run in unsettled)
    groups = {(group["model"], group["gpu"]) for group in numbers["startup"]}
    assert len(groups) == 8 and {gpu for _, gpu in groups} == {"A40", "L40S"}
    by_run = manifest["torn"]["by_run"]
    assert {e["run_id"]: [e["torn_sidecars"], e["torn_fragments"]] for e in numbers["deviations"]["per_run"]} == {
        name: [by_run[name]["sidecars"], by_run[name]["fragments"]] for name in names if name not in pilots}
    assert {entry["run_id"]: entry["torn_sidecars"] for entry in numbers["pilot"]["runs"]} == {
        name: by_run[name]["sidecars"] for name in pilots}

    check_reproduced(private, public, pseudonymised(data, sim_private()))


def test_with_every_bill_settled_and_an_e0_run_the_export_reproduces_numbers_json_exactly(simulated, tmp_path):
    """Every bill settled, so C1 is evaluable: its judged verdicts, folds, buckets and influence, and
    the within-GPU check over the A40 and L40S folds, are compared exactly too. E0 is left out of
    both numbers.json and the export, except the first E0 run's protocol_confirmatory_sha256, which
    the manifest carries [AD2, AD52]; its torn sidecar is not counted. E0's bill holds a record
    [AD147]: reconcile and report leave it out as the export does, so no note counts its endpoint."""
    data = private_copy(simulated, tmp_path)
    e0 = add_run(data, E0_RUN, "E0", E0_EP, t_wall=1765300000.0, bill=bill_text(E0_EP),  # [AD147] one record
                 start={"protocol_confirmatory_sha256": "5" * 64, "model": "schnell"})
    tear(e0)
    manifest, private, public = export_and_analyse(data, tmp_path)
    exported = sorted(run.name for run in sanitize.run_dirs_under(data / "raw") if run != e0)
    assert manifest["runs"] == manifest["settled_runs"] == sorted(manifest["torn"]["by_run"]) == exported
    assert manifest["first_e0_protocol_confirmatory_sha256"] == "5" * 64 and manifest["torn"]["sidecars"] == 0
    assert private["reconcile"]["c1"]["b"]["evaluable"] is True  # the comparison covered an evaluable C1
    for numbers in (private["numbers.json"], public["numbers.json"]):  # code.protocol_confirmatory_sha256.first_e0
        assert numbers["code"]["protocol_confirmatory_sha256"]["first_e0"] == "5" * 64
    check_reproduced(private, public, pseudonymised(data, sim_private()))


# ---------------------------------------------------------------------------------------------
# Fix round W7, batch A [AD125, AD126]


def test_a_balance_drop_stop_and_marker_are_published_with_the_fixed_detail(tmp_path):
    """[AD126] Defence in depth: whatever a balance_drop stop or marker event's detail says, the
    export publishes the fixed text, which carries no amount; other details are kept."""
    private = "the account balance dropped by $12.93 since the start, more than $1.32; stop everything"
    data = make_data(tmp_path, extra_events=[
        {"type": "marker", "marker_id": "M2", "reason": "balance_drop", "account_label": "acct1", "detail": private},
        {"type": "stop", "reason": "balance_drop", "detail": private},
    ])
    out = tmp_path / "public"
    export(data, out)
    events = by_type(public_events(out))
    drops = [e for e in events["stop"] + events["marker"] if e["reason"] == "balance_drop"]
    assert len(drops) == 2 and all(e["detail"] == sanitize.BALANCE_DROP_DETAIL for e in drops)
    assert "12.93" not in everything(out) and "1.32" not in everything(out)
    kept = [e for e in events["stop"] if e["reason"] == "marker"]
    assert kept[0]["detail"] == "unacknowledged marker M1"


def test_the_fixed_balance_drop_text_is_the_guards_text_and_the_at_sign_check_is_shared():
    """[AD125, AD126] The export's fixed text equals the stop's own, and the driver refuses an owner
    reason with the check the scan uses."""
    from s2zbench import guards

    assert sanitize.BALANCE_DROP_DETAIL == guards.BALANCE_DROP_DETAIL
    for text, expected in (("a@b", True), ("a＠b", True), ("a﹫b", True), ("at b", False), (None, False)):
        assert sanitize.has_at_sign(text) is expected

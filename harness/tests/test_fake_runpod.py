"""Tests for tests/fake_runpod.py (ARCHITECTURE v0.5), driven through the real api.RunPodClient.

The guard is a permissive stand-in for guards.Guard (check, check_body, verify_live) and the clock
a FakeClock, so nothing touches the network or the Keychain. Endpoint bodies come from the real
bodies.build_body over config/plan.toml and tests/fixtures/sim_private.toml, so the simulator is
checked against exactly what the driver will send. Raw requests (sim.raw) look at what the
client hides on purpose: plaintext env, problem bodies, headers.

Sections: the v0.4 behaviour v0.5 keeps (adapted where v0.5 changes what a test pinned: pre-staging
now lasts 330-840 s, so jobs start after PRESTAGED seconds); then one section per v0.5 decision
(the named-scenario table, the container clock, pre-staging, parked flaps, kept-alive workers,
crash loops, status variants, outputs, billing, clock events, faults, GET /v2/account); then the
fake's rows read through s2zbench.workerstate (the rules' own row semantics), so each adversarial
scenario is shown to produce the case it exists for; last, `driver simulate` against the fake.
"""

from __future__ import annotations

import datetime as _dt
import email.utils
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import pytest

from s2zbench import api, bodies, config, constants, costmodel, driver, guards, labeller, payload, reconcile, workerstate
from s2zbench.clock import FakeClock
from s2zbench.jsonl import read_jsonl
from tests import fake_runpod
from tests.fake_runpod import FakeRunPod, Faults, Scenario, scenario_by_name

ROOT = Path(__file__).resolve().parents[1]
SIM_PRIVATE = ROOT / "tests" / "fixtures" / "sim_private.toml"
PLAN = config.load_plan(ROOT / "config" / "plan.toml")
# Loaded without the plan cross-check: the fake only reads accounts, deny-lists and registries, so
# these tests do not depend on the fixture's account layout (the first test checks the layout).
PRIVATE = config.load_private(SIM_PRIVATE)
PAYLOAD = payload.build_payload(ROOT / "handler" / "bench_handler.py")
H = fake_runpod.handler_module()
KEY = "test-only-not-a-real-key"
MGMT = "https://api.runpod.io/v2"
JOBS = "https://api.runpod.ai/v2"
POLICY = {"ttl": 3_900_000, "executionTimeout": 900_000}
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
PARKED_STATES = {"IDLE", "THROTTLED", "INITIALIZING"}
MIG_SLICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb"
A6000 = "NVIDIA RTX A6000"
A40_USD_S = 1.224 / 3600.0
ID_FIELDS = ("job_id", "endpoint_id", "worker_id", "proc_uuid", "run")
# Past every parked row's pre-staging with the stock prestage_s (330-840 s after it appears, and
# rows appear within 10 s of creation): PROTOCOL 4's pre-stage wait is 900 s for the same reason.
PRESTAGED = 900.0
IDLE_S = 5.0  # every arm's idle timeout
V04_ROWS = {"container_clock": "v04", "prestage_s": (90.0, 90.0)}  # ARCHITECTURE: v0.4's rows and timings


class PermissiveGuard:
    """Allows every request, like a Guard that knows the run's endpoints; verify_live still
    insists on the id, as the real one does."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def check(self, op, endpoint_id):
        self.calls.append(("check", op, endpoint_id))

    def check_body(self, op, body):
        self.calls.append(("check_body", op))

    def verify_live(self, endpoint_id, obj):
        if obj.get("id") != endpoint_id:
            raise AssertionError("verify_live was shown another endpoint")


class Sim:
    """One FakeRunPod, its FakeClock and a real RunPodClient over it."""

    def __init__(self, scenario="all_cold", seed=0, account="acct1", start=None, clock=None):
        self.clock = clock if clock is not None else (FakeClock() if start is None else FakeClock(start))
        self.fake = FakeRunPod(self.clock, private=PRIVATE, plan=PLAN, scenario=scenario, seed=seed)
        self.fake.use_account(account)
        self.guard = PermissiveGuard()
        self.client = api.RunPodClient(KEY, self.fake, self.guard, self.clock)
        self.t0 = self.clock.time()

    def body(self, arm="E1", model="schnell"):
        run_id = config.make_run_id(arm, model, self.clock.time())
        return bodies.build_body(arm, model, PLAN, PRIVATE, PAYLOAD, run_id, self.clock.time())

    def create(self, arm="E1", model="schnell"):
        body = self.body(arm, model)
        return self.client.create_endpoint(body)["id"], body

    def create_prestaged(self, arm="E1", model="schnell"):
        eid, body = self.create(arm, model)
        self.clock.advance(PRESTAGED)
        return eid, body

    def job_input(self, seq, kind="generate"):
        inp = {"kind": kind, "run_id": "sim-run", "job_seq": seq}
        if kind == "generate":
            idx = seq % 12
            inp.update(prompt=PLAN.global_.prompts[idx], prompt_idx=idx, seed=PLAN.global_.prompt_seed_base + idx)
        return inp

    def submit(self, eid, seq, kind="generate", policy=POLICY):
        return self.client.run(eid, self.job_input(seq, kind), policy)["id"]

    def wait(self, eid, job_id, limit_s=5000, poll_workers=False):
        """Poll /status every second (and /workers every 5 s if asked) until terminal or 404."""
        seen, polls = [], []
        for tick in range(int(limit_s)):
            body = self.client.status(eid, job_id)
            status = None if body is None else body["status"]
            if not seen or seen[-1] != status:
                seen.append(status)
            if body is None or status in TERMINAL:
                return body, seen, polls
            if poll_workers and tick % 5 == 0:
                polls.append((self.clock.time(), self.client.list_workers(eid)))
            self.clock.advance(1.0)
        raise AssertionError("the job did not finish")

    def run_job(self, eid, seq, kind="generate"):
        submit = self.clock.time()
        job_id = self.submit(eid, seq, kind)
        body, seen, _ = self.wait(eid, job_id)
        return job_id, body, seen, submit

    def raw(self, method, url, body=None, key=KEY):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        data = None if body is None else json.dumps(body).encode("utf-8")
        if data is not None:
            headers["Content-Type"] = "application/json"
        return self.fake(api.Request(method, url, headers, data, 60.0))

    def rows(self, eid):
        return self.client.list_workers(eid)["workers"]

    def poll(self, eid, seconds, step=1.0):
        """(t, rows) every `step` seconds for `seconds`."""
        out = []
        end = self.clock.time() + seconds
        while self.clock.time() < end - 1e-9:
            out.append((self.clock.time(), self.rows(eid)))
            self.clock.advance(step)
        return out


def scenario(name="all_cold", **fields_):
    return replace(scenario_by_name(name), **fields_)


def rows_of(workers, worker_id):
    return [row for row in workers["workers"] if row["id"] == worker_id]


def row_in(rows, worker_id):
    return next((row for row in rows if row["id"] == worker_id), None)


def longest_run(polls, worker_id, status):
    """Span (s) of the longest stretch of consecutive polls showing that worker in that status."""
    best, start = 0.0, None
    for t, workers in polls:
        if any(row["status"] == status for row in rows_of(workers, worker_id)):
            start = t if start is None else start
            best = max(best, t - start)
        else:
            start = None
    return best


def iso(value):
    return workerstate.parse_started_at(value)


def ct(row):
    """The row's container time (startedAt + uptimeSeconds), or None."""
    return workerstate.container_time(row)


def account_of(model):
    return PRIVATE.images[model].account


# --------------------------------------------------------------------------- fixtures, catalog


def test_sim_private_fixture_loads_against_the_plan():
    private = config.load_private(SIM_PRIVATE, PLAN, today=_dt.date(2025, 12, 10))
    assert private.tos.recorded
    assert set(private.accounts) == {"acct1", "acct2"}
    assert set(private.images) == {"schnell", "qwen", "hidream", "krea"}
    assert {image.digest for image in private.images.values()} == {"sha256:" + "0" * 64}
    krea = private.images["krea"]
    assert private.accounts[krea.account].registry["krea"]
    assert not any(private.accounts[label].registry for label in private.accounts if label != krea.account)
    assert private.salt.id and "<" not in private.salt.value


def test_catalog_prices_every_pool_type_with_the_plans_exact_exclusions():
    sim = Sim()
    rows = sim.client.catalog_gpus()
    by_id = {row["id"]: row for row in rows}
    pools = defaultdict(set)
    for row in rows:
        pools[row["pool"]].add(row["id"])
    assert pools["AMPERE_48"] == {"NVIDIA A40", "NVIDIA RTX A6000"}
    assert pools["ADA_48_PRO"] == {"NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation", MIG_SLICE}
    for gpu in PLAN.gpus.values():
        for type_id in gpu.excluded_types:
            assert by_id[type_id]["pool"] in gpu.pools
        assert all(by_id[t]["price"]["serverless"] for t in bodies.pool_types(gpu, rows))
    assert bodies.allowed_types(PLAN.gpus["A40"], rows) == ["NVIDIA A40"]
    assert bodies.allowed_types(PLAN.gpus["L40S"], rows) == ["NVIDIA L40S"]
    rates = costmodel.load_rates(rows)
    assert rates["NVIDIA A40"] == pytest.approx(0.00034)
    assert rates["NVIDIA L40S"] == pytest.approx(0.00053)
    bodies.validate_body(sim.body("E4", "schnell"), PLAN, PRIVATE, catalog=rows)  # Blackwell rule holds


def test_catalog_is_gpus_only_unless_catalog_pagination_is_set():
    """A1: the documented catalog body is {gpus}; catalog_pagination serves {gpus, pagination}."""
    sim = Sim()
    body = json.loads(sim.raw("GET", MGMT + "/catalog/gpus").body)
    assert set(body) == {"gpus"} and len(body["gpus"]) == len(fake_runpod.CATALOG_GPUS)
    assert set(json.loads(sim.raw("GET", MGMT + "/catalog/gpus?cursor=bogus").body)) == {"gpus"}  # ignored
    paged = Sim("catalog_paginated")
    first = json.loads(paged.raw("GET", MGMT + "/catalog/gpus").body)
    assert set(first) == {"gpus", "pagination"} and first["pagination"] == {"nextCursor": None, "hasNextPage": False}
    small = Sim(scenario("catalog_paginated", catalog_page_size=4))
    assert [row["id"] for row in small.client.catalog_gpus()] == [row["id"] for row in fake_runpod.CATALOG_GPUS]
    cursors = [e["query"].get("cursor") for e in small.fake.request_log if e["path"] == "/v2/catalog/gpus"]
    assert cursors == [None, "cursor-4", "cursor-8"]


# --------------------------------------------------------------------------- the scenario table


# ARCHITECTURE "Named scenarios (v0.5)": name -> (base, fields set). Faults are given as a dict.
V05_TABLE: dict[str, tuple[str, dict[str, Any]]] = {
    "clock_absent": ("all_cold", {"container_clock": "absent"}),
    "clock_on_parked": ("all_cold", {"container_clock": "parked"}),
    "uptime_lag_60": ("all_cold", {"uptime_refresh_s": 60.0}),
    "prestage_clock": ("all_cold", {"prestage_clock": True}),
    "prestage_brief_idle": ("prestage_clock", {"prestage_end_idle_s": (3.0, 10.0), "uptime_stale_s": (40.0, 50.0)}),
    "prestage_billed_clock": ("all_cold", {"prestage_billed": True, "prestage_clock": True}),
    "prestage_billed_no_clock": ("all_cold", {"prestage_billed": True}),
    "stuck_initializing": ("all_cold", {"stuck_initializing": "clock"}),
    "stuck_initializing_no_clock": ("all_cold", {"stuck_initializing": "no_clock"}),
    "pull_billed": ("cold_pull", {"pull_billed": True}),
    "pull_billed_no_clock": ("cold_pull", {"pull_billed": True, "pull_clock": False}),
    "boot_initializing": ("all_cold", {"boot_status": "INITIALIZING"}),
    "boot_throttled": ("all_cold", {"boot_status": "THROTTLED"}),
    "boot_idle": ("all_cold", {"boot_status": "IDLE"}),
    "no_scale_down_idle": ("all_cold", {"faults": {"no_scale_down": True}, "no_scale_down_status": "IDLE"}),
    "no_scale_down_throttled": ("all_cold", {"faults": {"no_scale_down": True}, "no_scale_down_status": "THROTTLED"}),
    "no_scale_down_no_clock": ("all_cold", {"faults": {"no_scale_down": True}, "no_scale_down_clock": False}),
    "no_scale_down_idle_no_clock": ("all_cold", {"faults": {"no_scale_down": True}, "no_scale_down_status": "IDLE",
                                                 "no_scale_down_clock": False}),
    "no_scale_down_throttled_no_clock": ("all_cold", {"faults": {"no_scale_down": True},
                                                      "no_scale_down_status": "THROTTLED",
                                                      "no_scale_down_clock": False}),
    "crash_unhealthy_10": ("all_cold", {"faults": {"crash_loop": True}, "crash_after_s": 10.0}),
    "crash_unhealthy_60": ("all_cold", {"faults": {"crash_loop": True}, "crash_after_s": 60.0}),
    "crash_running_10": ("all_cold", {"faults": {"crash_loop": True}, "crash_status": "RUNNING", "crash_after_s": 10.0}),
    "crash_running_60": ("all_cold", {"faults": {"crash_loop": True}, "crash_status": "RUNNING", "crash_after_s": 60.0}),
    "crash_throttled_10": ("all_cold", {"faults": {"crash_loop": True}, "crash_status": "THROTTLED",
                                        "crash_after_s": 10.0}),
    "crash_throttled_60": ("all_cold", {"faults": {"crash_loop": True}, "crash_status": "THROTTLED",
                                        "crash_after_s": 60.0}),
    "crash_flapping_10": ("all_cold", {"faults": {"crash_loop": True}, "crash_flap": True, "crash_after_s": 10.0}),
    "crash_flapping_60": ("all_cold", {"faults": {"crash_loop": True}, "crash_flap": True, "crash_after_s": 60.0}),
    "crash_throttled_no_clock": ("all_cold", {"faults": {"crash_loop": True}, "crash_status": "THROTTLED",
                                              "boot_status": "THROTTLED", "container_clock": "absent",
                                              "crash_after_s": 60.0}),
    "keep_alive_idle_no_clock": ("all_cold", {"keep_alive_extra_s": 120.0}),
    "keep_alive_idle_no_clock_300": ("all_cold", {"keep_alive_extra_s": 300.0}),
    "kept_alive_idle_clock": ("all_cold", {"keep_alive_extra_s": 900.0, "keep_alive_clock": True}),
    "c_new_high": ("all_cold", {"c_new": 45.0}),
    "status_fallback": ("all_cold", {"status_fallback": "always"}),
    "status_fallback_hourly": ("all_cold", {"status_fallback": "hourly"}),
    "unknown_status": ("all_cold", {"unknown_worker_status": "SUSPENDED"}),
    "novel_shapes": ("all_cold", {"novel_fields": frozenset({"status", "workers", "worker_row", "billing",
                                                              "billing_record"})}),
    "run_timeout": ("all_cold", {"faults": {"run_timeout": True}}),
    "hung_job": ("all_cold", {"faults": {"hung_job": 1}}),
    "cancel_ignored": ("all_cold", {"faults": {"cancel_ignored": True, "hung_job": 1}}),
    "patch_4xx": ("all_cold", {"faults": {"patch_error": 403}}),
    "patch_5xx": ("all_cold", {"faults": {"patch_error": 503, "patch_error_applied": True}}),
    "delete_5xx": ("all_cold", {"faults": {"delete_error": 503}}),
    "teardown_unfinished": ("all_cold", {"faults": {"no_scale_down": True, "patch_error": 403, "delete_error": 503,
                                                    "delete_error_count": 5}}),
    "mixed_outage": ("all_cold", {"faults": {"mixed_outage": (30, 900.0)}}),
    "latency": ("all_cold", {"latency_s": 0.5}),
    "disk_charges": ("all_cold", {"disk_usd_per_s": 0.00002}),
    "cpu_fee_charges": ("all_cold", {"cpu_usd_per_s": 0.00002, "fee_usd_per_run": 0.001}),
    "idle_disk": ("all_cold", {"idle_disk_usd_per_s": 0.00001}),
    "bill_delay_3h": ("all_cold", {"bill_delay_s": 10800.0}),
    "empty_bill": ("all_cold", {"empty_bill_after_delete": True}),
    "date_offset": ("all_cold", {"date_offset_s": 1.0}),
    "catalog_paginated": ("all_cold", {"catalog_pagination": True}),
    "prejob_restore": ("flashboot_resumes", {"prejob_snapshot_restore": True}),
    "clock_step_back": ("all_cold", {"clock_events": (("step", 1800.0, 10.0),)}),
    "sleep_last_job": ("all_cold", {"clock_events": (("sleep", "job:2", 60.0),)}),
    "capacity_cycle": ("capacity", {"parked_flap": "cycle", "capacity_s": (300.0, 2400.0)}),
    "censored_cycle": ("capacity", {"parked_flap": "cycle", "capacity_s": (3000.0, 3600.0)}),
    "capacity_cycle_parked": ("capacity_cycle", {"container_clock": "parked", "parked_flap": "cycle_in_step"}),
    "censored_cycle_parked": ("censored_cycle", {"container_clock": "parked", "parked_flap": "cycle_in_step"}),
    "capacity_cycle_parked_started": ("capacity_cycle", {"container_clock": "parked_started",
                                                         "waiting_start": "initializing_started",
                                                         "parked_flap": "cycle_in_step"}),
    "censored_cycle_parked_started": ("censored_cycle", {"container_clock": "parked_started",
                                                         "waiting_start": "initializing_started",
                                                         "parked_flap": "cycle_in_step"}),
    "pilot_rows": ("flashboot_resumes", {"container_clock": "parked_started", "stop_listing": "parked",
                                         "resume_uptime": "carried", "parked_flap": "idle", "prestage_s": (20.0, 30.0)}),
    "pilot_rows_cold": ("all_cold", {"container_clock": "parked_started", "stop_listing": "parked",
                                     "resume_uptime": "carried", "parked_flap": "idle", "prestage_s": (20.0, 30.0)}),
    "resume_uptime_carried": ("flashboot_resumes", {"resume_uptime": "carried"}),
    "keep_alive_idle_absent_300": ("all_cold", {"keep_alive_extra_s": 300.0, "container_clock": "absent"}),
    "no_scale_down_idle_absent": ("all_cold", {"faults": {"no_scale_down": True}, "no_scale_down_status": "IDLE",
                                               "container_clock": "absent"}),
}
SCENARIO_COUNT = 86  # AD90: 20 v0.4 and 61 v0.5 scenarios; AD159 and AD160 add the pilot's five
V04_NAMES = ("default", "all_cold", "flashboot_resumes", "capacity", "cold_pull", "unhealthy_restart",
             "create_timeout", "storm_429", "storm_over_resumes", "burst_5xx", "cuda_fault", "startup_failure",
             "refusal", "crash_loop", "excluded_gpu", "parked_on_excluded", "unpriced_excluded", "no_scale_down",
             "slow_drain", "ttl_expiry")


def test_scenario_registry_and_v04_validation():
    names = fake_runpod.scenario_names()
    for name in V04_NAMES:
        assert name in names
        assert scenario_by_name(name).name == name
    assert scenario_by_name("capacity").p_capacity == 1.0
    for flag in ("parked_on_excluded", "unpriced_excluded"):  # each isolated on top of all_cold
        assert getattr(scenario_by_name(flag).faults, flag) is True
        assert replace(scenario_by_name(flag), name="all_cold", faults=Faults()) == scenario_by_name("all_cold")
        assert getattr(Faults(), flag) is False
    # The one deliberate combination: flashboot_resumes under storm_429's storm, so a resumed start's
    # scale-down window can hold no successful poll (PROTOCOL 3.6, scale_down_unobserved).
    storm = scenario_by_name("storm_over_resumes")
    assert storm.faults == scenario_by_name("storm_429").faults
    assert replace(storm, name="flashboot_resumes", faults=Faults()) == scenario_by_name("flashboot_resumes")
    # truth speaks the labeller's vocabulary, in PROTOCOL 3.6 order (UNLABELLED is a label, not a regime)
    assert fake_runpod.REGIMES == tuple(label for label in labeller.LABELS if label != labeller.UNLABELLED)
    with pytest.raises(ValueError, match="unknown scenario"):
        scenario_by_name("no-such-scenario")
    with pytest.raises(ValueError):
        Faults(startup_failure="gpu_identity")  # never raises in the real handler
    with pytest.raises(ValueError):
        Scenario(boot_status="BOOTING")
    named = FakeRunPod(FakeClock(), private=PRIVATE, plan=PLAN, scenario="cuda_fault")
    assert named.scenario.faults.cuda_fault_job == 2


def test_every_v05_scenario_is_its_base_with_only_the_listed_fields():
    """ARCHITECTURE: "The v0.5 scenarios are exactly these; each is its base with only the fields
    listed (everything else at its default)". The names are part of the contract."""
    names = fake_runpod.scenario_names()
    assert names == list(V04_NAMES) + list(V05_TABLE)
    assert len(names) == len(set(names)) == SCENARIO_COUNT == len(fake_runpod.SCENARIOS)
    for name, (base, listed) in V05_TABLE.items():
        base_sc = scenario_by_name(base)
        expect = dict(listed)
        if "faults" in expect:
            expect["faults"] = replace(base_sc.faults, **expect["faults"])
        assert scenario_by_name(name) == replace(base_sc, name=name, **expect), name
    # The bases themselves stay v0.4's, under the v0.5 defaults [AD30].
    assert scenario_by_name("all_cold") == replace(
        Scenario(), name="all_cold", resume_probability=((math.inf, 0.0),), p_capacity=0.0, p_pull_first=0.0,
        p_pull=0.0, p_crash=0.0)


def test_stock_defaults_are_the_digests_evidence():
    """AD30: stock scenarios use container_clock 'real', prestage_clock False and pre-staging of
    330-840 s; the other v0.5 fields keep v0.4's platform (S8, AD35, AD39, AD61 defaults)."""
    sc = Scenario()
    assert (sc.container_clock, sc.prestage_clock, sc.prestage_s) == ("real", False, (330.0, 840.0))
    assert not hasattr(sc, "prepull_s")  # replaced by prestage_s
    defaults = {
        "uptime_refresh_s": 30.0, "uptime_stale_s": 45.0, "prestage_end_idle_s": None, "prestage_billed": False,
        "stuck_initializing": None, "parked_flap": "random", "waiting_start": "throttled",
        "stop_listing": "throttled", "resume_uptime": "reset", "keep_alive_extra_s": 0.0, "keep_alive_clock": False,
        "pull_billed": False, "pull_clock": True, "boot_status": "RUNNING", "no_scale_down_status": "RUNNING",
        "no_scale_down_clock": True, "crash_status": "UNHEALTHY", "crash_flap": False, "crash_after_s": 3.0,
        "crash_backoff_s": (10.0, 20.0, 40.0, 80.0, 160.0, 300.0), "status_fallback": None, "date_offset_s": 0.0,
        "catalog_pagination": False, "unknown_worker_status": None, "novel_fields": frozenset(),
        "prejob_snapshot_restore": False, "keep_refresh_worker": False, "disk_usd_per_s": 0.0,
        "cpu_usd_per_s": 0.0, "fee_usd_per_run": 0.0, "idle_disk_usd_per_s": 0.0,
        "empty_bill_after_delete": False, "bill_delay_s": 3600.0, "latency_s": 0.0, "clock_events": (),
    }
    assert {name: getattr(sc, name) for name in defaults} == defaults
    v05_faults = {"run_timeout": False, "cancel_ignored": False, "hung_job": None, "patch_error": None,
                  "patch_error_applied": False, "delete_error": None, "delete_error_count": 1,
                  "delete_error_applied": False, "mixed_outage": None}
    assert {name: getattr(Faults(), name) for name in v05_faults} == v05_faults
    assert scenario_by_name("default").container_clock == "real"
    assert all(scenario_by_name(name).prestage_s == (330.0, 840.0) for name in V04_NAMES)


@pytest.mark.parametrize(
    "bad",
    [
        {"container_clock": "fresh"}, {"uptime_refresh_s": 0.0}, {"uptime_stale_s": -1.0},
        {"uptime_stale_s": (50.0, 40.0)}, {"prestage_s": (900.0, 300.0)}, {"prestage_s": 600.0},
        {"prestage_end_idle_s": (3.0, 10.0)},  # needs prestage_clock
        {"stuck_initializing": "yes"}, {"parked_flap": "cycles"}, {"keep_alive_extra_s": -5.0},
        {"no_scale_down_status": "UNHEALTHY"}, {"crash_status": "IDLE"}, {"status_fallback": "daily"},
        {"unknown_worker_status": "IDLE"}, {"unknown_worker_status": ""}, {"novel_fields": frozenset({"health"})},
        {"disk_usd_per_s": -0.1}, {"date_offset_s": math.nan}, {"clock_events": (("nap", 10.0, 5.0),)},
        {"clock_events": (("sleep", "job:x", 5.0),)}, {"clock_events": (("step", 10.0, 0.0),)},
        {"extra_listed_workers": 1, "unknown_worker_status": "SUSPENDED", "stuck_initializing": "clock"},
        # AD90
        {"container_clock": "parked_start"}, {"waiting_start": "initializing"}, {"waiting_start": "INITIALIZING"},
        {"waiting_start": None},
        {"waiting_start": "initializing_started", "container_clock": "absent"},  # it could never list startedAt
        {"waiting_start": "initializing_started", "container_clock": "v04"},
    ],
)
def test_scenario_validation_refuses_misspelt_v05_fields(bad):
    with pytest.raises(ValueError):
        replace(Scenario(), **bad)


@pytest.mark.parametrize(
    "bad",
    [{"hung_job": 0}, {"patch_error": 200}, {"patch_error": 600}, {"delete_error": 302},
     {"delete_error_count": 0}, {"mixed_outage": (-1, 10.0)}, {"mixed_outage": (5, 0.0)}],
)
def test_faults_validation_refuses_bad_v05_flags(bad):
    with pytest.raises(ValueError):
        Faults(**bad)


# --------------------------------------------------------------------------- transport, inventory


def test_transport_refuses_other_hosts_and_answers_401_without_a_key():
    sim = Sim()
    with pytest.raises(ValueError):
        sim.fake(api.Request("GET", "https://example.invalid/v2/serverless", {"Authorization": "Bearer x"}, None, 60))
    with pytest.raises(ValueError):
        sim.fake(api.Request("GET", "http://api.runpod.io/v2/serverless", {"Authorization": "Bearer x"}, None, 60))
    response = sim.raw("GET", MGMT + "/serverless", key=None)
    assert response.status == 401
    assert response.header("Content-Type") == "application/problem+json"
    assert sim.raw("GET", MGMT + "/nope").status == 404


def test_inventory_comes_from_private_with_secret_like_env_and_accounts_switch():
    sim = Sim()
    inventory = sim.client.list_endpoints()
    assert {row["id"] for row in inventory} == set(PRIVATE.accounts["acct1"].production_endpoint_ids)
    assert all(row["name"].startswith("prod-") and row["workers"]["max"] == 1 for row in inventory)
    raw = json.loads(sim.raw("GET", MGMT + "/serverless/sim-prod-acct1-aaaa").body)
    assert raw["env"]["INTERNAL_API_SECRET"].startswith("{{ ")
    assert raw["env"]["APP_INTERNAL_API_BASE"].startswith("https://")
    redacted = sim.client.get_endpoint("sim-prod-acct1-aaaa")
    assert all(value.startswith("<sha256:") for value in redacted["env"].values())
    sim.fake.use_account("acct2")
    assert {row["id"] for row in sim.client.list_endpoints()} == {"sim-prod-acct2-aaaa"}
    assert sim.client.get_endpoint("sim-prod-acct1-aaaa") is None  # another account's: a 404
    with pytest.raises(KeyError):
        sim.fake.use_account("acct9")


def test_list_is_paginated_newest_first_and_honours_limit():
    sim = Sim(replace(scenario_by_name("all_cold"), page_size=1))
    first, _ = sim.create()
    sim.clock.advance(61)
    second, _ = sim.create()
    ids = [row["id"] for row in sim.client.list_endpoints()]
    assert ids[:2] == [second, first]
    assert len(ids) == 4  # two protected endpoints too
    cursors = [entry["query"].get("cursor") for entry in sim.fake.request_log if entry["path"] == "/v2/serverless"
               and entry["method"] == "GET"]
    assert cursors == [None, "cursor-1", "cursor-2", "cursor-3"]
    assert sim.raw("GET", MGMT + "/serverless?cursor=bogus").status == 400
    sim = Sim()  # v0.5: limit (1-1000) is honoured and pagination is always present
    sim.create()
    page = json.loads(sim.raw("GET", MGMT + "/serverless?limit=2").body)
    assert len(page["endpoints"]) == 2 and page["pagination"] == {"nextCursor": "cursor-2", "hasNextPage": True}
    last = json.loads(sim.raw("GET", MGMT + "/serverless?limit=2&cursor=cursor-2").body)
    assert len(last["endpoints"]) == 1 and last["pagination"] == {"nextCursor": None, "hasNextPage": False}
    whole = json.loads(sim.raw("GET", MGMT + "/serverless").body)
    assert set(whole) == {"endpoints", "pagination"} and whole["pagination"]["hasNextPage"] is False
    for bad in ("0", "1001", "ten"):
        assert sim.raw("GET", MGMT + f"/serverless?limit={bad}").status == 400


def test_get_account_answers_a_synthetic_id_and_a_null_email():
    """AD27: GET /v2/account -> {id, email} (operationId getAccount), with a synthetic id per
    account and no real identifier; it counts against the management rate windows."""
    sim = Sim()
    answer = sim.raw("GET", MGMT + "/account")
    body = json.loads(answer.body)
    assert answer.status == 200 and body == {"id": sim.fake.account_id(), "email": None}
    assert isinstance(body["id"], str) and body["id"].startswith("user-fake-") and "@" not in body["id"]
    assert answer.header("RateLimit") and answer.header("Date")
    sim.fake.use_account("acct2")
    other = json.loads(sim.raw("GET", MGMT + "/account").body)
    assert other["id"] != body["id"] and other["email"] is None
    assert sim.raw("POST", MGMT + "/account", {}).status == 405
    sim.fake.use_account("acct1")
    eid, _ = sim.create()  # an endpoint's userId is the same synthetic account id
    assert json.loads(sim.raw("GET", f"{MGMT}/serverless/{eid}").body)["userId"] == body["id"]


def test_every_answer_carries_a_date_header_from_the_platform_clock():
    """A4: every answer (errors and the job API included) carries Date, the IMF-fixdate of the
    platform time + date_offset_s, truncated to the second; date_offset sets it 1 s ahead."""
    for name, offset in (("all_cold", 0.0), ("date_offset", 1.0)):
        sim = Sim(name, start=FakeClock().time() + 0.75)
        eid, _ = sim.create()
        answers = [sim.raw("GET", MGMT + "/serverless"), sim.raw("GET", MGMT + "/nope"),
                   sim.raw("GET", MGMT + "/serverless", key=None), sim.raw("GET", f"{JOBS}/{eid}/health"),
                   sim.raw("GET", f"{JOBS}/{eid}/status/nothing-u1"), sim.raw("DELETE", f"{MGMT}/serverless/{eid}")]
        assert [a.status for a in answers] == [200, 404, 401, 200, 404, 204]
        for answer in answers:
            date = answer.header("Date")
            assert date and date.endswith(" GMT")
            parsed = email.utils.parsedate_to_datetime(date).timestamp()
            assert parsed == math.floor(sim.clock.time() + offset)


# --------------------------------------------------------------------------- endpoint lifecycle


def test_create_get_patch_delete_lifecycle_and_404s():
    sim = Sim()
    body = sim.body()
    created = sim.raw("POST", MGMT + "/serverless", body)
    assert created.status == 201
    obj = json.loads(created.body)
    eid = obj["id"]
    assert obj["env"] == body["env"]  # plaintext, as RunPod returns it
    assert obj["name"] == body["name"] and obj["requestUrls"]["run"] == f"{JOBS}/{eid}/run"
    assert (obj["type"], obj["scaling"], obj["registry"]) == ("QUEUE", body["scaling"], None)  # as stored
    verified = bodies.verify_endpoint(sim.client.get_endpoint_raw_env(eid), body, PAYLOAD)
    assert verified["ok"], verified["problems"]
    assert sim.client.get_endpoint(eid)["workers"] == {"min": 0, "max": 1, "idleTimeout": 5, "initTimeout": None}

    patched = sim.client.patch_endpoint(eid, {"workers": {"max": 0}})
    assert patched["workers"] == {"min": 0, "max": 0, "idleTimeout": 5, "initTimeout": None}
    assert patched["version"] == 0  # workers edits make no release
    response = sim.raw("PATCH", MGMT + f"/serverless/{eid}", {"env": {"MODEL_ID": "only/this"}})
    assert response.status == 200
    after = json.loads(sim.raw("GET", MGMT + f"/serverless/{eid}").body)
    assert after["env"] == {"MODEL_ID": "only/this"} and after["version"] == 1
    sim.raw("PATCH", MGMT + f"/serverless/{eid}", {"gpu": {"pools": ["AMPERE_48"]}})
    assert json.loads(sim.raw("GET", MGMT + f"/serverless/{eid}").body)["gpu"]["excludedTypes"] == []
    assert sim.raw("PATCH", MGMT + f"/serverless/{eid}", {"gpu": {"excludedTypes": []}}).status == 400
    assert sim.raw("PATCH", MGMT + f"/serverless/{eid}", {"bogus": 1}).status == 400

    assert sim.client.delete_endpoint(eid) is None
    assert sim.client.get_endpoint(eid) is None
    assert sim.client.list_workers(eid) is None
    assert sim.raw("DELETE", MGMT + f"/serverless/{eid}").status == 404
    assert sim.raw("GET", MGMT + f"/serverless/{eid}/workers").status == 404
    with pytest.raises(api.ApiError) as err:
        sim.client.delete_endpoint(eid)  # the pre-GET is a 404, so nothing is sent
    assert err.value.status == 404
    assert eid not in {row["id"] for row in sim.client.list_endpoints()}


def test_closed_schema_create_refuses_unknown_keys_and_v1_names():
    sim = Sim()
    v1 = sim.body()
    v1["workersMax"] = 1
    with pytest.raises(api.ApiError) as err:
        sim.client.create_endpoint(v1)
    assert err.value.status == 400 and "workersMax" in err.value.detail
    response = sim.raw("POST", MGMT + "/serverless", {**sim.body(), "bogus": True})
    assert response.status == 400
    assert response.header("Content-Type") == "application/problem+json"
    problem = json.loads(response.body)
    assert problem["status"] == 400 and "bogus" in problem["detail"] and problem["errors"]
    nested = sim.body()
    nested["workers"]["initTimeoutSeconds"] = 60
    assert sim.raw("POST", MGMT + "/serverless", nested).status == 400
    old_flashboot = {**sim.body(), "flashboot": True}
    assert sim.raw("POST", MGMT + "/serverless", old_flashboot).status == 400
    bad_pool = sim.body()
    bad_pool["gpu"]["excludedTypes"] = ["NVIDIA L40S"]  # not a type of AMPERE_48
    assert sim.raw("POST", MGMT + "/serverless", bad_pool).status == 400
    assert {row["id"] for row in sim.client.list_endpoints()} == set(PRIVATE.accounts["acct1"].production_endpoint_ids)


def test_quota_and_registries():
    """The registry routes stay (no client calls them since A5 removed api.get_registry), and a
    create naming another account's credential is refused."""
    sim = Sim(replace(scenario_by_name("all_cold"), serverless_workers_limit=3))
    sim.create()  # 2 protected endpoints at max 1, plus this one: 3
    with pytest.raises(api.ApiError, match="quota"):
        sim.create()
    krea_account = account_of("krea")
    credential = PRIVATE.accounts[krea_account].registry["krea"]
    sim = Sim(account=krea_account)
    eid, body = sim.create("E2", "krea")
    assert body["registry"] == credential and sim.client.get_endpoint(eid)["registry"] == credential
    listed = json.loads(sim.raw("GET", MGMT + "/registries").body)["registries"]
    assert {"id": credential, "name": "sim-registry-krea"} in listed
    assert json.loads(sim.raw("GET", MGMT + f"/registries/{credential}").body) == {
        "id": credential, "name": "sim-registry-krea"}
    other = next(label for label in PRIVATE.accounts if label != krea_account)
    sim.fake.use_account(other)
    assert sim.raw("GET", MGMT + f"/registries/{credential}").status == 404
    response = sim.raw("POST", MGMT + "/serverless", body)
    assert response.status == 400 and "registry" in json.loads(response.body)["detail"]


# --------------------------------------------------------------------------- jobs and outputs


def test_job_lifecycle_and_output_schema_equal_the_handlers():
    sim = Sim()
    eid, _ = sim.create_prestaged()
    submit = sim.clock.time()
    job_id = sim.submit(eid, 0)
    assert job_id.endswith("-u1")
    assert sim.client.status(eid, job_id) == {"id": job_id, "status": "IN_QUEUE"}
    body, seen, _ = sim.wait(eid, job_id)
    assert seen == ["IN_QUEUE", "IN_PROGRESS", "COMPLETED"]
    out = body["output"]
    assert tuple(out) == H.TOP_KEYS  # refresh_worker only on cuda_fault/cuda_oom outputs
    assert tuple(out["proc"]) == H.PROC_KEYS and tuple(out["job"]) == H.JOB_KEYS  # schema order, v0.5 keys last
    assert out["schema"] == H.SCHEMA == constants.JOB_SCHEMA
    assert set(out["startup"]) == {"t0", "phases", "residency"}
    assert [p["name"] for p in out["startup"]["phases"]] == list(H.PHASE_ORDER)
    assert out["failure"] is None and out["kind"] == "generate"
    job, proc = out["job"], out["proc"]
    assert job["jobs_served_before"] == 0 and job["since_prev_job_end_s"] is None and job["first_inference"] is True
    assert body["workerId"] == proc["worker_id"]
    assert proc["handler_sha256"] == PAYLOAD.sha256
    assert proc["model_id"] == PLAN.models["schnell"].model_id and proc["output_size"] == [1904, 1088]
    assert proc["runpod_sdk"] == "1.11.0" and proc["python"].startswith("3.10")  # schnell: v2-nvidia
    assert submit < proc["proc_start_wall"] < job["pickup_wall"] < job["end_wall"] <= sim.clock.time()
    assert body["delayTime"] == round((job["pickup_wall"] - submit) * 1000)
    assert body["executionTime"] == round((job["end_wall"] - job["pickup_wall"]) * 1000)

    _, second, _, _ = sim.run_job(eid, 1)
    assert second["output"]["startup"] is None
    assert second["output"]["job"]["jobs_served_before"] == 1
    assert second["output"]["job"]["first_inference"] is False
    assert 0 < second["output"]["job"]["since_prev_job_end_s"] < 3
    assert second["output"]["proc"]["proc_uuid"] == proc["proc_uuid"]
    _, noop, _, _ = sim.run_job(eid, 2, kind="noop")
    assert noop["output"]["kind"] == "noop"
    assert all(noop["output"]["job"][key] is None for key in ("prompt_idx", "seed", "generate_s", "png_sha256"))
    bad_id = sim.client.run(eid, {"kind": "generate", "run_id": "sim-run", "job_seq": 3}, POLICY)["id"]
    bad, _, _ = sim.wait(eid, bad_id)
    failure = bad["output"]["failure"]
    assert bad["status"] == "COMPLETED" and failure["type"] == "bad_input"
    assert tuple(failure) == H.FAILURE_KEYS and failure["proc_uuid"] == proc["proc_uuid"]
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "WARM", "WARM", "WARM"]


def test_outputs_carry_the_start_clock_and_a_matching_pickup_identity():
    """HD2: proc.start_clock = {wall, boot_s, uptime_s} (one paired reading at process_identity)
    and job.pickup_identity = {pid, boot_id, proc_start_boot_s, boot_s, uptime_s, wall, mismatch}
    at every pickup; an ordinary process re-reads the same identity, so mismatch is []."""
    sim = Sim(replace(scenario_by_name("all_cold"), worker_clock_offset_s=2.5))
    eid, _ = sim.create_prestaged()
    outputs = [sim.run_job(eid, seq)[1]["output"] for seq in range(3)]
    start = outputs[0]["proc"]["start_clock"]
    assert list(start) == ["wall", "boot_s", "uptime_s"]
    phase = next(p for p in outputs[0]["startup"]["phases"] if p["name"] == "process_identity")
    assert start["wall"] == pytest.approx(phase["start_wall"], abs=1e-6)  # worker clock: offset included
    assert start["uptime_s"] == pytest.approx(start["boot_s"], abs=0.006)
    assert start["boot_s"] == pytest.approx(outputs[0]["proc"]["proc_start_boot_s"], abs=1.0)
    for out in outputs:
        ident = out["job"]["pickup_identity"]
        assert list(ident) == ["pid", "boot_id", "proc_start_boot_s", "boot_s", "uptime_s", "wall", "mismatch"]
        assert ident["mismatch"] == [] and ident["pid"] == out["proc"]["pid"] == 1
        assert ident["boot_id"] == out["proc"]["boot_id"]
        assert ident["proc_start_boot_s"] == out["proc"]["proc_start_boot_s"]
        assert ident["wall"] == out["job"]["pickup_wall"]
        assert (ident["wall"] - ident["boot_s"]) == pytest.approx(start["wall"] - start["boot_s"], abs=1e-5)
        assert out["proc"]["start_clock"] == start  # cached at start-up
    assert outputs[2]["job"]["pickup_identity"]["boot_s"] > outputs[0]["job"]["pickup_identity"]["boot_s"]


def test_every_output_carries_the_payloads_source_hash():
    """AD87, mirrored: like the handler's, every output the fake builds carries proc.handler_sha256,
    the hash the decoder computes over the payload's source: ordinary jobs, bad input, a start-up
    failure, a refusal (by flag and by a forbidden variable), a CUDA fault, the process_faulted
    answers after it, the restarted process and a restored pre-job snapshot. (The simulated handler
    has no not_ready or handler_bug path, so the fake never builds those shapes.)"""
    bodies_seen = []
    sim = Sim()
    eid, _ = sim.create_prestaged()
    bodies_seen += [sim.run_job(eid, 0)[1], sim.run_job(eid, 1, kind="noop")[1]]
    bad_id = sim.client.run(eid, {"kind": "generate", "run_id": "sim-run", "job_seq": 2}, POLICY)["id"]
    bodies_seen.append(sim.wait(eid, bad_id)[0])
    for name in ("startup_failure", "refusal", "prejob_restore"):
        other = Sim(name)
        eid, _ = other.create_prestaged()
        bodies_seen.append(other.run_job(eid, 0)[1])
        other.clock.advance(60)
        bodies_seen.append(other.run_job(eid, 1)[1])
    faulty = Sim("cuda_fault")
    eid, _ = faulty.create_prestaged()
    bodies_seen += [faulty.run_job(eid, seq)[1] for seq in range(3)]  # ok, cuda_fault, process_faulted
    faulty.clock.advance(H.CUDA_FAULT_EXIT_DELAY_S + 30.0)
    bodies_seen.append(faulty.run_job(eid, 3)[1])  # a new process after the exit
    env_refusal = Sim()
    body = env_refusal.body()
    body["env"]["HF_TOKEN"] = "placeholder-not-a-token"
    eid = json.loads(env_refusal.raw("POST", MGMT + "/serverless", body).body)["id"]
    env_refusal.clock.advance(PRESTAGED)
    bodies_seen.append(env_refusal.run_job(eid, 0)[1])
    outputs = [b["output"] for b in bodies_seen]
    assert all(b["status"] == "COMPLETED" for b in bodies_seen)
    assert {(o["failure"] or {}).get("type") for o in outputs} == {
        None, "bad_input", "startup_failed", "refused", "cuda_fault", "process_faulted"}
    assert [o["proc"]["handler_sha256"] for o in outputs] == [PAYLOAD.sha256] * len(outputs)
    restored = [o["job"]["pickup_identity"]["mismatch"] for o in outputs if o["job"]["pickup_identity"]["mismatch"]]
    assert restored == [["boot_id", "proc_start", "boot_clock"]]  # the restored pre-job snapshot carries the hash too


def test_the_payload_hash_is_computed_defensively():
    """AD87, mirrored: the hash comes from the payload exactly as the decoder computes it, and is
    null, never an exception, when there is nothing to hash."""
    assert fake_runpod._payload_sha256(PAYLOAD.b64) == PAYLOAD.sha256 == hashlib.sha256(
        (ROOT / "handler" / "bench_handler.py").read_bytes()).hexdigest()
    for bad in (None, "", 5, b"bytes", "not base64!", "aGVsbG8="):  # the last is base64, not zlib
        assert fake_runpod._payload_sha256(bad) is None, bad


def test_run_requires_a_policy_and_unknown_jobs_are_404():
    sim = Sim()
    eid, _ = sim.create()
    inp = sim.job_input(0)
    no_policy = sim.raw("POST", JOBS + f"/{eid}/run", {"input": inp})
    assert no_policy.status == 400 and "policy" in json.loads(no_policy.body)["error"]
    short_policy = {"ttl": 1000, "executionTimeout": 900_000}  # below RunPod's 10 s minimum
    short_ttl = sim.raw("POST", JOBS + f"/{eid}/run", {"input": inp, "policy": short_policy})
    assert short_ttl.status == 400
    assert sim.raw("POST", JOBS + f"/{eid}/run", {"policy": POLICY}).status == 400
    assert sim.fake.truth == []
    assert sim.client.status(eid, "no-such-job-u1") is None
    assert sim.raw("GET", JOBS + "/unknown-endpoint/health").status == 404


def test_cancel_purge_and_health():
    sim = Sim()
    eid, _ = sim.create()
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    first, second = sim.submit(eid, 0), sim.submit(eid, 1)
    sim.clock.advance(30)
    assert sim.client.health(eid)["jobs"]["inQueue"] == 2  # no worker may start at max 0
    assert sim.client.cancel(eid, first) == {"id": first, "status": "CANCELLED"}
    assert sim.client.status(eid, first)["status"] == "CANCELLED"
    assert sim.client.purge_queue(eid) == {"removed": 1, "status": "completed"}
    assert sim.client.status(eid, second)["status"] == "CANCELLED"
    health = sim.client.health(eid)
    assert health["jobs"]["inQueue"] == 0 and set(health["workers"]) == {
        "idle", "initializing", "ready", "running", "throttled", "unhealthy"}
    sim.client.purge_queue(eid)
    with pytest.raises(api.Throttled):  # /purge-queue allows 2 per 10 s
        sim.client.purge_queue(eid)


def test_flashboot_resumes_the_parked_process_and_off_starts_cold():
    def two_episodes(arm):
        sim = Sim("flashboot_resumes")
        eid, _ = sim.create_prestaged(arm, "schnell")
        _, first, _, _ = sim.run_job(eid, 0)
        sim.clock.advance(60)  # far past the 5 s idle timeout: the worker scaled down
        _, second, _, _ = sim.run_job(eid, 1)
        return sim, first, second

    sim, first, second = two_episodes("E1")  # FLASHBOOT
    assert second["output"]["proc"]["proc_uuid"] == first["output"]["proc"]["proc_uuid"]
    assert second["output"]["job"]["jobs_served_before"] == 1 and second["output"]["startup"] is None
    assert second["output"]["job"]["since_prev_job_end_s"] > 5 + constants.IDLE_TOLERANCE_S
    assert second["output"]["job"]["pickup_identity"]["mismatch"] == []  # the same process on its host
    assert second["delayTime"] < first["delayTime"]
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "RESUMED"]
    assert [r["kind"] for r in sim.fake.truth_runs] == ["new_process", "resumed"]

    sim, first, second = two_episodes("E2")  # OFF
    assert second["output"]["proc"]["proc_uuid"] != first["output"]["proc"]["proc_uuid"]
    assert second["output"]["job"]["jobs_served_before"] == 0 and second["output"]["startup"] is not None
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "COLD_CACHED"]


def test_queued_burst_always_on_worker_and_execution_timeout():
    sim = Sim()
    eid, _ = sim.create_prestaged()
    burst = [sim.submit(eid, i) for i in range(3)]
    for job_id in burst:
        sim.wait(eid, job_id)
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "WARM", "WARM"]  # one start serves all

    sim = Sim()
    always_on = sim.body()
    always_on["workers"]["min"] = 1
    eid = json.loads(sim.raw("POST", MGMT + "/serverless", always_on).body)["id"]
    sim.clock.advance(120)
    assert [r["status"] for r in sim.client.list_workers(eid)["workers"]].count("RUNNING") == 1
    sim.run_job(eid, 0)
    assert sim.fake.truth[0]["regime"] == "PRE_STARTED"  # the process started long before submit
    assert sim.fake.truth_runs[0]["billed_s"] is None  # min 1 never scales down: still billing

    sim = Sim()
    eid, _ = sim.create_prestaged()
    job_id = sim.submit(eid, 0, policy={"ttl": 3_900_000, "executionTimeout": 5_000})
    body, seen, _ = sim.wait(eid, job_id)
    assert seen[-1] == "TIMED_OUT" and body["executionTime"] == 5000 and "output" not in body


def test_cancel_in_progress_and_delete_mid_boot_are_billed_until_they_stop():
    sim = Sim()
    eid, _ = sim.create_prestaged()
    job_id = sim.submit(eid, 0)
    while sim.client.status(eid, job_id)["status"] != "IN_PROGRESS":
        sim.clock.advance(1)
    assert sim.client.cancel(eid, job_id)["status"] == "CANCELLED"
    sim.clock.advance(60)
    run = sim.fake.truth_runs[0]
    assert sim.client.status(eid, job_id)["status"] == "CANCELLED"
    assert run["exec_s"] > 5 and run["tail_s"] == pytest.approx(5.0)  # the worker finished the job

    sim = Sim()
    eid, _ = sim.create_prestaged()
    sim.submit(eid, 0)
    sim.clock.advance(15)  # booting
    deleted_at = sim.clock.time()
    sim.client.delete_endpoint(eid)
    sim.clock.advance(100)
    run = sim.fake.truth_runs[0]
    assert run["bill_end"] == deleted_at and run["job_ids"] == []
    assert sim.fake.truth[0]["status"] == "CANCELLED" and sim.fake.truth[0]["regime"] is None


# --------------------------------------------------------------------------- parked rows and pre-staging


def test_parked_workers_prestage_then_flap_about_every_10_s_and_never_bill():
    """ST8/AD30: each parked row is INITIALIZING for U(330, 840) s after it appears (no container
    clock: the digest's pre-pull rows had uptimeSeconds null, billed $0), then flaps."""
    sim = Sim()
    eid, _ = sim.create()
    sim.clock.advance(5)
    first_seen = sim.client.list_workers(eid)
    sim.clock.advance(10)
    prestaging = sim.client.list_workers(eid)["workers"]
    assert first_seen["workers"] == []
    assert len(prestaging) == 2 and all(row["status"] == "INITIALIZING" for row in prestaging)
    ends = {}
    for t, rows in sim.poll(eid, 900, step=5.0):
        for row in rows:
            assert row["startedAt"] is None and row["uptimeSeconds"] is None
            if row["status"] != "INITIALIZING" and row["id"] not in ends:
                ends[row["id"]] = t - sim.t0
    assert set(ends) == {row["id"] for row in prestaging}
    assert all(330.0 + 6.0 <= end <= 840.0 + 10.0 + 5.0 for end in ends.values()), ends
    history = defaultdict(list)
    for _ in range(80):
        workers = sim.client.list_workers(eid)
        assert workers["summary"]["total"] == len(workers["workers"])
        for row in workers["workers"]:
            assert row["uptimeSeconds"] is None and row["startedAt"] is None
            assert row["gpuTypeId"] == "NVIDIA A40"
            history[row["id"]].append((sim.clock.time(), row["status"]))
        sim.clock.advance(3)
    assert len(history) == sim.fake.scenario.extra_listed_workers
    for samples in history.values():
        assert {status for _, status in samples} <= PARKED_STATES
        changes = [t for (t, s), (_, prev) in zip(samples[1:], samples) if s != prev]
        assert len(changes) >= 5
        assert min(b - a for a, b in zip(changes, changes[1:])) >= 6  # periods of about 10 s
    assert set().union(*({s for _, s in v} for v in history.values())) == PARKED_STATES
    assert sim.fake.truth_runs == []
    sim.clock.advance(3 * 3600)
    assert sim.client.billing_serverless(eid, "hour", last_n=6).records == []
    assert sim.client.balance()["balanceAmount"] == sim.fake.scenario.balance_usd


@pytest.mark.parametrize(
    ("scenario", "status", "field", "regime"),
    [("cold_pull", "INITIALIZING", "pull_s", "COLD_PULL"), ("capacity", "THROTTLED", "capacity_wait_s", "COLD_CACHED")],
)
def test_pull_and_capacity_waits_show_in_workers_and_are_unbilled(scenario, status, field, regime):
    sim = Sim(scenario)
    eid, _ = sim.create_prestaged()
    submit = sim.clock.time()
    job_id = sim.submit(eid, 0)
    body, _, polls = sim.wait(eid, job_id, poll_workers=True)
    serving = body["workerId"]
    span = longest_run(polls, serving, status)
    assert span >= constants.COLD_PULL_INITIALIZING_S if status == "INITIALIZING" else span > constants.CAPACITY_WAIT_S
    truth = sim.fake.truth[0]
    assert truth["regime"] == regime and truth[field] >= span and truth["worker_id"] == serving
    run = sim.fake.truth_runs[0]
    assert run["bill_start"] > submit + truth[field] - sim.fake.scenario.c_new  # the wait is not billed
    assert any(row["status"] == "RUNNING" for _, w in polls for row in rows_of(w, serving))


def test_prestage_s_draws_each_rows_prestaging_from_its_range():
    sim = Sim(scenario("all_cold", prestage_s=(100.0, 200.0)))
    eid, _ = sim.create()
    sim.clock.advance(11)
    stages = {row["id"]: None for row in sim.rows(eid)}
    for t, rows in sim.poll(eid, 250):
        for row in rows:
            if row["status"] != "INITIALIZING" and stages[row["id"]] is None:
                stages[row["id"]] = t - sim.t0
    assert all(100.0 + 6.0 <= end <= 200.0 + 10.0 + 1.0 for end in stages.values()), stages
    fixed = Sim(scenario("all_cold", **V04_ROWS))  # ARCHITECTURE: v0.4's timings for tests that need them
    eid, _ = fixed.create()
    fixed.clock.advance(11)
    polls = fixed.poll(eid, 100)
    first_flap = min(t for t, rows in polls if any(r["status"] != "INITIALIZING" for r in rows)) - fixed.t0
    assert 96.0 <= first_flap <= 97.0  # appears at +6 s, pre-stages 90 s


def test_a_start_that_lands_on_a_row_still_prestaging_waits_for_it():
    """ST8: a start that lands on a parked row still pre-staging waits until its pre-staging ends
    (listed INITIALIZING meanwhile), then boots there; truth counts the wait as the image pull."""
    found = None
    for seed in range(40):
        sim = Sim(seed=seed)
        eid, _ = sim.create()
        sim.clock.advance(60)
        prestaging = {row["id"] for row in sim.rows(eid) if row["status"] == "INITIALIZING"}
        submit = sim.clock.time()
        job_id = sim.submit(eid, 0)
        body, _, polls = sim.wait(eid, job_id, poll_workers=True)
        if body["workerId"] in prestaging:
            found = (sim, submit, body, polls)
            break
    assert found is not None, "no seed in 0-39 landed the first start on a pre-staging row"
    sim, submit, body, polls = found
    serving = body["workerId"]
    truth = sim.fake.truth[0]
    assert truth["regime"] == "COLD_PULL" and truth["pull_s"] > 200.0
    pickup = body["output"]["job"]["pickup_wall"]
    initializing = [t for t, w in polls for row in rows_of(w, serving) if row["status"] == "INITIALIZING"]
    assert initializing and max(initializing) < body["output"]["proc"]["proc_start_wall"] < pickup
    assert max(initializing) - submit >= truth["pull_s"] - 10.0
    assert not any(row["status"] == "THROTTLED" for t, w in polls for row in rows_of(w, serving) if t > submit + 6)


def test_prestage_clock_shows_a_refreshing_clock_and_its_end_is_a_stop():
    """S2/AD30 adversarial: pre-staging rows show a container clock from pre-staging start, and the
    end of pre-staging is a stop: the clock freezes and the row stays listed THROTTLED for
    uptime_stale_s (45 s), then both fields are null."""
    sim = Sim(scenario("prestage_clock", prestage_s=(200.0, 200.0)))
    eid, _ = sim.create()
    sim.clock.advance(7)
    polls = sim.poll(eid, 300)
    first = polls[0][1][0]["id"]  # appears at +6 s, pre-stages 200 s: its stop is at +206 s
    seen = [(t - sim.t0, row_in(rows, first)) for t, rows in polls]
    staging = [(t, row) for t, row in seen if t < 206.0]
    assert all(row["status"] == "INITIALIZING" for _, row in staging)
    assert len({row["startedAt"] for _, row in staging}) == 1
    assert iso(staging[0][1]["startedAt"]) == pytest.approx(sim.t0 + 6.0, abs=0.002)
    assert len({row["uptimeSeconds"] for _, row in staging}) >= 6  # refreshed every 30 s
    assert all(0 <= t + sim.t0 - ct(row) < 31.0 for t, row in staging)
    frozen = [(t, row) for t, row in seen if 206.0 <= t < 251.0]
    assert all(row["status"] == "THROTTLED" for _, row in frozen)
    assert len({(row["startedAt"], row["uptimeSeconds"]) for _, row in frozen}) == 1  # one frozen value
    assert ct(frozen[0][1]) <= sim.t0 + 206.0
    after = [row for t, row in seen if t >= 251.0]
    assert after and all(row["startedAt"] is None and row["uptimeSeconds"] is None for row in after)
    assert sim.fake.truth_runs == []  # not billed (prestage_billed is off)


def test_prestage_end_idle_lists_the_row_idle_with_an_advancing_clock_before_its_stop():
    """AD35 (prestage_brief_idle): before the end-of-pre-staging stop, the row is listed IDLE with
    its advancing clock for U(3, 10) s, then THROTTLED with its frozen clock for U(40, 50) s."""
    for seed in range(4):
        sim = Sim(scenario("prestage_brief_idle", prestage_s=(200.0, 200.0)), seed=seed)
        eid, _ = sim.create()
        sim.clock.advance(7)
        polls = sim.poll(eid, 300)
        for rid in {row["id"] for _, rows in polls for row in rows}:
            seen = [(t, row_in(rows, rid)) for t, rows in polls if row_in(rows, rid)]
            idle = [t for t, row in seen if row["status"] == "IDLE" and row["startedAt"]]
            throttled = [t for t, row in seen if row["status"] == "THROTTLED" and row["startedAt"]]
            assert idle and throttled, rid
            assert 2.0 <= max(idle) - min(idle) <= 10.0
            assert 39.0 <= max(throttled) - min(throttled) <= 50.0
            assert min(throttled) > max(idle)
            idle_rows = [row for t, row in seen if row["status"] == "IDLE" and row["startedAt"]]
            staging = [row for t, row in seen if row["status"] == "INITIALIZING"]
            assert ct(idle_rows[-1]) > ct(staging[0])  # the clock advanced through pre-staging


def test_prestage_billed_bills_one_prestage_run_per_endpoint():
    """AD55: prestage_billed bills the first parked row's pre-staging (one run of kind prestage per
    endpoint); the other parked rows never bill. With prestage_clock its row shows the clock."""
    for name in ("prestage_billed_no_clock", "prestage_billed_clock"):
        sim = Sim(name)
        eid, _ = sim.create()
        sim.clock.advance(PRESTAGED + 60)
        runs = sim.fake.truth_runs
        assert [r["kind"] for r in runs] == ["prestage"], name
        run = runs[0]
        assert run["bill_start"] == pytest.approx(sim.t0 + 6.0) and run["job_ids"] == []
        assert 330.0 <= run["raw_s"] <= 840.0 and run["usd"] == pytest.approx(run["billed_s"] * A40_USD_S)
        sim.clock.advance(sim.fake.scenario.bill_delay_s + 600)
        read = sim.client.billing_serverless(eid, "hour", start=sim.t0, end=sim.clock.time())
        assert sum(r["gpuAmount"] for r in read.records) == pytest.approx(run["usd"])
    sim = Sim("prestage_billed_no_clock")  # a run of jobs adds new_process runs, never a second prestage run
    eid, _ = sim.create_prestaged()
    sim.run_job(eid, 0)
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 1, "idleTimeout": 5}})  # new parked rows
    sim.clock.advance(PRESTAGED)
    assert [r["kind"] for r in sim.fake.truth_runs] == ["prestage", "new_process"]
    sim = Sim("prestage_billed_clock")  # deleted mid-pre-staging: the prestage run stops there
    eid, _ = sim.create()
    sim.clock.advance(100)
    deleted = sim.clock.time()
    sim.client.delete_endpoint(eid)
    sim.clock.advance(1000)
    (run,) = sim.fake.truth_runs
    assert run["bill_end"] == pytest.approx(deleted) and run["kind"] == "prestage"


def test_stuck_initializing_row_stays_initializing_never_serves_or_bills():
    """§13: one parked row stays INITIALIZING all run, with a refreshing clock ("clock") or none."""
    for name, clocked in (("stuck_initializing", True), ("stuck_initializing_no_clock", False)):
        sim = Sim(name)
        eid, _ = sim.create_prestaged("E2", "schnell")  # FlashBoot off: every start chooses a row
        stuck = None
        for seq in range(6):
            rows = sim.rows(eid)
            initializing = [row for row in rows if row["status"] == "INITIALIZING"]
            stuck = stuck or (initializing[0]["id"] if len(initializing) == 1 else None)
            sim.run_job(eid, seq)
            sim.clock.advance(70)
        polls = sim.poll(eid, 120, step=5.0)
        stuck_rows = [row for _, rows in polls for row in rows if row["id"] == stuck]
        assert stuck and len(stuck_rows) == len(polls)
        assert {row["status"] for row in stuck_rows} == {"INITIALIZING"}
        assert all((row["startedAt"] is not None) == clocked for row in stuck_rows)
        if clocked:
            assert ct(stuck_rows[-1]) > ct(stuck_rows[0])
        assert stuck not in {t["worker_id"] for t in sim.fake.truth}
        assert stuck not in {r["worker_id"] for r in sim.fake.truth_runs}


# --------------------------------------------------------------------------- the container clock


def always_on(sim, **workers):
    body = sim.body()
    body["workers"].update(min=1, **workers)
    return json.loads(sim.raw("POST", MGMT + "/serverless", body).body)["id"]


def test_real_clock_refreshes_every_uptime_refresh_s_and_starts_at_the_container_start():
    """S1 "real": a real container shows startedAt (set at container start) and uptimeSeconds,
    refreshed every uptime_refresh_s: the listed container time trails the poll by less than one
    refresh period (plus 1 s for the whole-second value) and is never ahead of it."""
    for name, refresh in (("all_cold", 30.0), ("uptime_lag_60", 60.0)):
        sim = Sim(name)
        eid = always_on(sim)
        sim.clock.advance(60)
        serving = next(row for row in sim.rows(eid) if row["status"] == "RUNNING")["id"]
        polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 400)]
        assert {row["status"] for _, row in polls} == {"RUNNING"}
        assert len({row["startedAt"] for _, row in polls}) == 1
        lags = [t - ct(row) for t, row in polls]
        assert all(0.0 <= lag < refresh + 1.0 for lag in lags) and max(lags) > refresh - 2.0
        values = [row["uptimeSeconds"] for _, row in polls]
        changes = [t for (t, row), prev in zip(polls[1:], values) if row["uptimeSeconds"] != prev]
        gaps = [b - a for a, b in zip(changes, changes[1:])]
        assert gaps and all(g == pytest.approx(refresh, abs=1.01) for g in gaps)
        assert all(isinstance(v, int) for v in values) and values == sorted(values)
    assert any(t - ct(row) > constants.UPTIME_LAG_S for t, row in polls)  # the 60 s variant is not always up


def test_a_stopped_container_stays_listed_throttled_with_its_frozen_clock_then_null():
    """S1/AD35: at a stop the value freezes and the row stays listed THROTTLED with it for
    uptime_stale_s, then both fields are null and the row flaps as a parked row again."""
    sim = Sim()
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    serving, end = body["workerId"], body["output"]["job"]["end_wall"]
    polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 80)]
    stop = end + IDLE_S
    running = [(t, row) for t, row in polls if t < stop - 0.5]
    frozen = [(t, row) for t, row in polls if stop + 0.5 < t < stop + 44.5]
    after = [(t, row) for t, row in polls if t > stop + 45.5]
    assert running and all(row["status"] == "RUNNING" and row["startedAt"] for _, row in running)
    assert frozen and all(row["status"] == "THROTTLED" for _, row in frozen)
    assert len({(row["startedAt"], row["uptimeSeconds"]) for _, row in frozen}) == 1
    assert ct(frozen[0][1]) <= stop and frozen[0][1]["startedAt"] == running[0][1]["startedAt"]
    assert after and all(row["startedAt"] is None and row["uptimeSeconds"] is None for _, row in after)
    assert {row["status"] for _, row in after} <= PARKED_STATES


def test_pilot_rows_list_a_stop_and_a_resume_as_e1_did():
    """AD159/AD160 (E1, 2026-12-10): at the stop the row is IDLE at once, with its startedAt kept and a
    null uptimeSeconds, and stays so; a resume moves startedAt to the resume, while uptimeSeconds
    keeps counting from the container's first start, so the container time lies ahead of the poll by
    the container's age at the resume; the next stop keeps the resume's startedAt."""
    sim = Sim("pilot_rows")
    eid, _ = sim.create_prestaged("E1", "schnell")
    before = [row for _, rows in sim.poll(eid, 60) for row in rows]
    assert before and all((row["status"], row["uptimeSeconds"]) == ("IDLE", None) and row["startedAt"] for row in before)
    _, first, _, _ = sim.run_job(eid, 0)
    serving, stop = first["workerId"], first["output"]["job"]["end_wall"] + IDLE_S
    polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 400)]
    running = [row for t, row in polls if t < stop - 0.5]
    parked = [row for t, row in polls if t > stop + 0.5]
    assert running and all(row["status"] == "RUNNING" and row["uptimeSeconds"] is not None for row in running)
    assert parked and all((row["status"], row["uptimeSeconds"], row["startedAt"])
                          == ("IDLE", None, running[0]["startedAt"]) for row in parked)
    _, second, _, _ = sim.run_job(eid, 1)
    assert second["output"]["proc"]["proc_uuid"] == first["output"]["proc"]["proc_uuid"]  # the same process
    (t, rows), *_ = sim.poll(eid, 1)
    resumed = row_in(rows, serving)
    age = iso(resumed["startedAt"]) - iso(running[0]["startedAt"])  # the container's age at the resume
    assert resumed["status"] == "RUNNING" and age > 400
    assert age - 60 < ct(resumed) - t <= age  # ahead by that age, less the refresh lag
    later = [row_in(rows, serving) for _, rows in sim.poll(eid, 60)][-1]
    assert (later["status"], later["uptimeSeconds"], later["startedAt"]) == ("IDLE", None, resumed["startedAt"])


def test_uptime_stale_s_pairs_draw_each_stop_from_the_range():
    """AD35: a pair (lo, hi) draws each stop's frozen listing from U(lo, hi), seeded per stop."""
    def frozen_spans(seed):
        sim = Sim(scenario("all_cold", uptime_stale_s=(40.0, 50.0)), seed=seed)
        eid, _ = sim.create_prestaged()
        spans = []
        for seq in range(3):
            _, body, _, _ = sim.run_job(eid, seq)
            serving, stop = body["workerId"], body["output"]["job"]["end_wall"] + IDLE_S
            polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 70, step=0.5)]
            stale = [t for t, row in polls if row and row["status"] == "THROTTLED" and row["startedAt"]]
            spans.append(max(stale) - stop)
        return spans

    spans = frozen_spans(3)
    assert all(39.5 <= span <= 50.0 for span in spans) and len({round(s) for s in spans}) >= 2
    assert frozen_spans(3) == spans  # seeded


def test_pull_shows_a_clock_from_the_pull_start_reset_at_the_container_start():
    """S1: startedAt is set at pull start and reset at container start; pull_clock False hides
    the pulling row's clock (pull_billed_no_clock)."""
    for name, clocked in (("cold_pull", True), ("pull_billed_no_clock", False)):
        sim = Sim(name)
        eid, _ = sim.create_prestaged("E2", "schnell")
        submit = sim.clock.time()
        body, _, polls = sim.wait(eid, sim.submit(eid, 0), poll_workers=True)
        serving = body["workerId"]
        pulling = [row for _, w in polls for row in rows_of(w, serving) if row["status"] == "INITIALIZING"]
        running = [row for _, w in polls for row in rows_of(w, serving) if row["status"] == "RUNNING"]
        assert len(pulling) >= 10 and running
        if clocked:
            starts = {row["startedAt"] for row in pulling}
            assert len(starts) == 1 and submit < iso(starts.pop()) < submit + 10.0
            assert iso(running[0]["startedAt"]) > iso(pulling[-1]["startedAt"]) + 60.0  # reset at container start
        else:
            assert all(row["startedAt"] is None and row["uptimeSeconds"] is None for row in pulling)
            assert running[0]["startedAt"] is not None


def test_container_clock_absent_parked_and_v04():
    """S1 variants: "absent" (both fields null everywhere, statuses unchanged), "parked" (parked
    rows also carry a refreshing clock) and "v04" (v0.4's rows: startedAt only for RUNNING and
    UNHEALTHY, a live uptimeSeconds only for RUNNING, no frozen THROTTLED listing)."""
    sim = Sim("clock_absent")
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    polls = sim.poll(eid, 60)
    rows = [row for _, r in polls for row in r]
    assert all(row["startedAt"] is None and row["uptimeSeconds"] is None for row in rows)
    serving = [row_in(r, body["workerId"]) for _, r in polls]
    assert "THROTTLED" in {row["status"] for row in serving}  # the stop is still listed

    sim = Sim("clock_on_parked")
    eid, _ = sim.create()
    sim.clock.advance(PRESTAGED)
    for _, rows in sim.poll(eid, 70, step=10.0):
        assert len(rows) == 2 and all(row["startedAt"] and isinstance(row["uptimeSeconds"], int) for row in rows)
    later = sim.rows(eid)
    assert all(ct(row) > sim.t0 + PRESTAGED for row in later)

    sim = Sim(scenario("all_cold", **V04_ROWS))
    eid, _ = sim.create()
    sim.clock.advance(120)
    job_id = sim.submit(eid, 0)
    running = 0
    while sim.client.status(eid, job_id)["status"] not in TERMINAL:
        t = sim.clock.time()
        for row in sim.rows(eid):
            if row["status"] == "RUNNING":
                running += 1
                assert row["startedAt"] and row["uptimeSeconds"] == int(t - iso(row["startedAt"]) + 0.0005)
            else:
                assert row["startedAt"] is None and row["uptimeSeconds"] is None
        sim.clock.advance(1.0)
    assert running >= 10
    body = sim.client.status(eid, job_id)
    stop = body["output"]["job"]["end_wall"] + IDLE_S
    serving = [row_in(rows, body["workerId"]) for t, rows in sim.poll(eid, 30) if t > stop + 0.5]
    assert serving and all(row["startedAt"] is None for row in serving)  # no frozen listing after the stop
    assert {row["status"] for row in serving} <= PARKED_STATES


# --------------------------------------------------------------------------- parked flaps


def statuses_over(sim, eid, seconds, step=1.0):
    out = defaultdict(list)
    for t, rows in sim.poll(eid, seconds, step):
        for row in rows:
            out[row["id"]].append((t, row["status"]))
    return out


def test_cycle_flap_rotates_each_row_from_its_own_seeded_phase():
    """AD61/AD80: parked_flap "cycle": IDLE, THROTTLED, INITIALIZING for flap_period_s each (a
    30 s period), every row from its own seeded phase."""
    sim = Sim(scenario("all_cold", parked_flap="cycle"))
    eid, _ = sim.create()
    sim.clock.advance(PRESTAGED)
    history = statuses_over(sim, eid, 95, step=0.5)
    phases = set()
    for samples in history.values():
        changes = [(t, s) for (t, s), (_, prev) in zip(samples[1:], samples) if s != prev]
        order = [s for _, s in changes]
        for a, b in zip(order, order[1:]):
            assert fake_runpod.CYCLE_STATES.index(b) == (fake_runpod.CYCLE_STATES.index(a) + 1) % 3
        gaps = [b[0] - a[0] for a, b in zip(changes, changes[1:])]
        assert gaps and all(g == pytest.approx(10.0, abs=0.51) for g in gaps)
        phases.add(round(changes[0][0] % 30.0))
    assert len(history) == 2 and len(phases) == 2  # each row from its own phase


def test_cycle_in_step_rotates_every_parked_row_in_one_common_phase():
    """AD78: "cycle_in_step" (the parked variants) lists every parked row in the same status at
    once, the worst case for aliasing; the phase is seeded per endpoint."""
    sim = Sim(scenario("all_cold", parked_flap="cycle_in_step"))
    eid, _ = sim.create()
    sim.clock.advance(PRESTAGED)
    for _, rows in sim.poll(eid, 90, step=2.0):
        assert len(rows) == 2 and len({row["status"] for row in rows}) == 1
    phases = []
    for seed in range(3):
        other = Sim(scenario("all_cold", parked_flap="cycle_in_step"), seed=seed)
        eid, _ = other.create()
        other.clock.advance(PRESTAGED)
        first = statuses_over(other, eid, 31)
        (samples, *_rest) = first.values()
        phases.append(next(t for (t, s), (_, prev) in zip(samples[1:], samples) if s != prev) % 30.0)
    assert len({round(p) for p in phases}) >= 2


def test_capacity_wait_stays_throttled_under_the_cycle_flap():
    """AD61: under "cycle" a start that waits for capacity is still listed THROTTLED, so the
    serving worker never rotates into INITIALIZING before its process start."""
    sim = Sim("capacity_cycle")
    eid, _ = sim.create_prestaged("E2", "schnell")
    submit = sim.clock.time()
    body, _, polls = sim.wait(eid, sim.submit(eid, 0), limit_s=3000, poll_workers=True)
    serving, start = body["workerId"], body["output"]["proc"]["proc_start_wall"]
    statuses = [row["status"] for t, w in polls if submit + 10 < t < start - 5 for row in rows_of(w, serving)]
    assert len(statuses) > 50 and set(statuses) == {"THROTTLED"}
    assert 300.0 <= sim.fake.truth[0]["capacity_wait_s"] <= 2400.0
    for name in ("capacity_cycle", "censored_cycle", "capacity_cycle_parked", "censored_cycle_parked",
                 "capacity_cycle_parked_started", "censored_cycle_parked_started"):
        assert scenario_by_name(name).p_capacity == 1.0  # every start waits
    assert scenario_by_name("censored_cycle").capacity_s[0] > PLAN.global_.capacity_censor_s


def test_parked_variants_carry_refreshing_clocks_and_rotate_in_step():
    """AD78: capacity_cycle_parked and censored_cycle_parked: parked rows carry a refreshing clock
    (startedAt parseable while INITIALIZING) and rotate in one common phase."""
    sim = Sim("capacity_cycle_parked")
    eid, _ = sim.create_prestaged("E2", "schnell")
    polls = sim.poll(eid, 60, step=2.0)
    for _, rows in polls:
        assert len({row["status"] for row in rows}) == 1
        assert all(iso(row["startedAt"]) is not None and isinstance(row["uptimeSeconds"], int) for row in rows)
    assert any(row["status"] == "INITIALIZING" for _, rows in polls for row in rows)


def started_only(row):
    """A startedAt that parses, a null uptimeSeconds: no container clock [AD90]."""
    return iso(row["startedAt"]) is not None and row["uptimeSeconds"] is None and ct(row) is None


def test_parked_started_rows_carry_a_started_at_and_no_container_clock():
    """AD90: container_clock "parked_started": parked rows (pre-staging ones included) carry a
    parseable startedAt, the row's appearance, and a null uptimeSeconds, so they are never up, never
    possibly billing and never awake, while an INITIALIZING one is in initializing_started_ids. A
    real container keeps the "real" rule: a refreshing clock while it serves, its frozen THROTTLED
    listing after its stop, then the parked fields again."""
    sim = Sim(scenario("all_cold", container_clock="parked_started"))
    eid, _ = sim.create()
    created = sim.clock.time()
    history = workerstate.ClockHistory()
    seen = defaultdict(set)
    for t, rows in sim.poll(eid, PRESTAGED, step=10.0):  # pre-staging included
        pv = workerstate.view(rows, t, workers_max=1, bill_initializing=True, history=history)
        history.record(pv.t, pv.rows)
        assert all(started_only(row) for row in rows) and (rows or t < created + 10.0)  # rows appear within 10 s
        assert pv.billing_ids == () and pv.awake_ids == () and pv.n_billing == 0
        assert set(pv.initializing_started_ids) == {row["id"] for row in rows if row["status"] == "INITIALIZING"}
        for row in rows:
            seen[row["id"]].add(row["startedAt"])
    assert len(seen) == 2 and all(len(values) == 1 for values in seen.values())  # the appearance, fixed
    assert all(created < iso(value) <= created + 10.0 for values in seen.values() for value in values)
    _, body, _, _ = sim.run_job(eid, 0)
    serving, end = body["workerId"], body["output"]["job"]["end_wall"]
    assert body["output"]["proc"]["handler_sha256"] == PAYLOAD.sha256
    polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 120, step=2.0)]
    stopped = end + IDLE_S
    frozen = [row for t, row in polls if stopped + 0.5 < t < stopped + 40.0]
    assert frozen and all(row["status"] == "THROTTLED" and isinstance(row["uptimeSeconds"], int) for row in frozen)
    later = [row for t, row in polls if t > stopped + 50.0]  # past uptime_stale_s (45 s)
    assert later and all(started_only(row) for row in later) and {row["status"] for row in later} <= PARKED_STATES


def test_waiting_start_initializing_started_rotates_in_step_with_the_parked_rows():
    """AD90: in capacity_cycle_parked_started a start that waits for capacity is listed like a
    parked row: the cycle_in_step rotation, in the same status as the parked rows at every poll,
    each listing with a startedAt and a null uptimeSeconds. So its INITIALIZING turns carry a
    parseable startedAt without a container clock (initializing_started_ids, never billing or
    awake). Truth still calls the wait a capacity wait and the start COLD_CACHED. Under the default
    waiting_start "throttled" the same platform lists the waiting start THROTTLED throughout."""
    sim = Sim("capacity_cycle_parked_started")
    eid, _ = sim.create_prestaged("E2", "schnell")
    submit = sim.clock.time()
    body, _, polls = sim.wait(eid, sim.submit(eid, 0), limit_s=3000, poll_workers=True)
    polls = [(t, workers["workers"]) for t, workers in polls]
    serving, pickup = body["workerId"], body["output"]["job"]["pickup_wall"]
    truth = sim.fake.truth[0]
    assert truth["regime"] == "COLD_CACHED" and 300.0 <= truth["capacity_wait_s"] <= 2400.0
    waiting = [(t, rows) for t, rows in polls if submit + 10 < t < submit + truth["capacity_wait_s"]]
    assert len(waiting) > 50
    history = workerstate.ClockHistory()
    statuses = []
    for t, rows in waiting:
        row = row_in(rows, serving)
        pv = workerstate.view(rows, t, workers_max=1, bill_initializing=True, history=history)
        history.record(pv.t, pv.rows)
        assert started_only(row) and iso(row["startedAt"]) <= t
        assert {other["status"] for other in rows} == {row["status"]}  # in step with the parked rows
        assert (serving in pv.initializing_started_ids) == (row["status"] == "INITIALIZING")
        assert serving not in pv.billing_ids and serving not in pv.awake_ids
        statuses.append(row["status"])
    assert set(statuses) == set(fake_runpod.CYCLE_STATES)
    booting = [row_in(rows, serving) for t, rows in polls if submit + truth["capacity_wait_s"] + 1.0 < t < pickup]
    assert booting and all(row["status"] == "RUNNING" and isinstance(row["uptimeSeconds"], int) for row in booting)
    assert all(iso(row["startedAt"]) > submit + truth["capacity_wait_s"] - 1.0 for row in booting)  # the container's

    plain = Sim(scenario("capacity_cycle", container_clock="parked_started"))  # waiting_start "throttled"
    eid, _ = plain.create_prestaged("E2", "schnell")
    submit = plain.clock.time()
    body, _, polls = plain.wait(eid, plain.submit(eid, 0), limit_s=3000, poll_workers=True)
    wait_end = submit + plain.fake.truth[0]["capacity_wait_s"]
    rows = [row_in(w["workers"], body["workerId"]) for t, w in polls if submit + 10 < t < wait_end]
    assert rows and {row["status"] for row in rows} == {"THROTTLED"} and all(started_only(row) for row in rows)


def test_censored_cycle_parked_started_rotates_with_started_at_until_the_censor_and_never_bills():
    """AD90: censored_cycle_parked_started: every start waits past capacity_censor_s, rotating with
    a startedAt and no container clock. The censored job is cancelled, the start is abandoned at the
    end of its wait, no worker run is ever billed and truth names no regime."""
    sim = Sim("censored_cycle_parked_started")
    eid, _ = sim.create_prestaged("E2", "schnell")
    job_id = sim.submit(eid, 0)
    submit = sim.clock.time()
    statuses = Counter()
    while sim.clock.time() - submit < PLAN.global_.capacity_censor_s:
        rows = sim.rows(eid)
        assert rows and all(started_only(row) for row in rows) and len({row["status"] for row in rows}) == 1
        statuses.update(row["status"] for row in rows)
        sim.clock.advance(7.0)
    assert set(statuses) == set(fake_runpod.CYCLE_STATES)
    assert sim.client.status(eid, job_id)["status"] == "IN_QUEUE"
    assert sim.client.cancel(eid, job_id)["status"] == "CANCELLED"  # the driver's capacity censor
    sim.clock.advance(3600.0)
    (truth,) = sim.fake.truth
    assert truth["regime"] is None and truth["status"] == "CANCELLED" and truth["capacity_wait_s"] > 2690.0
    assert sim.fake.truth_runs == []  # the abandoned start never booted


# --------------------------------------------------------------------------- kept-alive workers


def test_keep_alive_extra_lists_the_worker_idle_billed_past_its_idle_timeout():
    """S8: after each job the serving worker keeps running, billed, keep_alive_extra_s past its
    idle timeout, listed IDLE with null fields (keep_alive_clock: its refreshing clock), then it
    stops as usual; a job in that time is served by the same run (KEPT_ALIVE in truth)."""
    for name, clocked in (("keep_alive_idle_no_clock", False), ("kept_alive_idle_clock", True)):
        sim = Sim(name)
        extra = sim.fake.scenario.keep_alive_extra_s
        eid, _ = sim.create_prestaged()
        _, body, _, _ = sim.run_job(eid, 0)
        serving, end = body["workerId"], body["output"]["job"]["end_wall"]
        polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 3.5, step=1.0)]
        assert all(row["status"] == "RUNNING" for t, row in polls if t < end + IDLE_S - 0.5)
        sim.clock.advance(end + IDLE_S + 1.0 - sim.clock.time())
        kept = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, min(extra, 120.0) - 10.0, step=4.0)]
        assert {row["status"] for _, row in kept} == {"IDLE"}
        assert all((row["startedAt"] is not None) == clocked for _, row in kept)
        if clocked:
            assert ct(kept[-1][1]) > ct(kept[0][1])  # advancing
        _, later, _, _ = sim.run_job(eid, 1)  # inside the keep-alive
        assert later["workerId"] == serving and later["output"]["job"]["jobs_served_before"] == 1
        assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "KEPT_ALIVE"]
        end = later["output"]["job"]["end_wall"]
        sim.clock.advance(end + IDLE_S + extra + 60.0 - sim.clock.time())
        (run,) = sim.fake.truth_runs
        assert run["tail_s"] == pytest.approx(IDLE_S + extra) and len(run["job_ids"]) == 2
        assert row_in(sim.rows(eid), serving)["startedAt"] is None or clocked


def test_keep_alive_ends_at_workers_max_0():
    sim = Sim("kept_alive_idle_clock")
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    sim.clock.advance(60)
    patched = sim.clock.time()
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    sim.clock.advance(5)
    (run,) = sim.fake.truth_runs
    assert run["bill_end"] == pytest.approx(patched, abs=0.01)


def test_no_scale_down_status_and_clock_after_the_window():
    """S12/AD39: with faults.no_scale_down the kept-alive row shows its clock and RUNNING through
    its idle timeout, as any running container does; after the window (the last job's end + idle
    timeout + IDLE_TOLERANCE_S) it is listed no_scale_down_status, with its refreshing clock or
    (no_scale_down_clock False) with none at any poll."""
    cases = {
        "no_scale_down": ("RUNNING", True), "no_scale_down_idle": ("IDLE", True),
        "no_scale_down_throttled": ("THROTTLED", True), "no_scale_down_no_clock": ("RUNNING", False),
        "no_scale_down_idle_no_clock": ("IDLE", False), "no_scale_down_throttled_no_clock": ("THROTTLED", False),
    }
    for name, (status, clocked) in cases.items():
        sim = Sim(name)
        eid, _ = sim.create_prestaged()
        _, body, _, _ = sim.run_job(eid, 0)
        serving, end = body["workerId"], body["output"]["job"]["end_wall"]
        window = end + IDLE_S + constants.IDLE_TOLERANCE_S
        polls = [(t, row_in(rows, serving)) for t, rows in sim.poll(eid, 400, step=2.0)]
        inside = [row for t, row in polls if t < end + IDLE_S - 0.1]
        after = [row for t, row in polls if t > window + 0.1]
        assert inside and all(row["status"] == "RUNNING" and row["startedAt"] for row in inside), name
        assert after and {row["status"] for row in after} == {status}, name
        assert all((row["startedAt"] is not None) == clocked for row in after), name
        if clocked:
            assert ct(after[-1]) - ct(after[0]) > 300.0, name  # refreshing, not frozen
        assert sim.fake.truth_runs[0]["billed_s"] is None, name  # still billing


# --------------------------------------------------------------------------- starts and crash loops


def test_boot_status_lists_the_booting_container_with_its_clock():
    for name, status in (("boot_initializing", "INITIALIZING"), ("boot_throttled", "THROTTLED"),
                         ("boot_idle", "IDLE")):
        sim = Sim(name)
        eid, _ = sim.create_prestaged()
        submit = sim.clock.time()
        job_id = sim.submit(eid, 0)
        boot = []
        while sim.client.status(eid, job_id)["status"] == "IN_QUEUE":
            boot.append((sim.clock.time(), sim.rows(eid)))
            sim.clock.advance(1.0)
        body, _, _ = sim.wait(eid, job_id)
        serving = body["workerId"]
        ready = next(p for p in body["output"]["startup"]["phases"] if p["name"] == "ready")["start_wall"]
        rows = [row_in(r, serving) for t, r in boot if submit + 6.0 < t < ready and row_in(r, serving)]
        assert len(rows) >= 10 and {row["status"] for row in rows} == {status}, name
        assert all(row["startedAt"] is not None for row in rows), name


def test_crash_loops_list_crash_status_between_failed_boots():
    """S11: crash_status between failed boots (UNHEALTHY, RUNNING or THROTTLED), each failed boot
    living crash_after_s after its process start; crash_flap alternates crash_status and THROTTLED
    every flap_period_s."""
    for name, between in (("crash_unhealthy_10", {"UNHEALTHY"}), ("crash_running_10", {"RUNNING"}),
                          ("crash_throttled_10", {"THROTTLED"}), ("crash_flapping_10", {"UNHEALTHY", "THROTTLED"})):
        sim = Sim(name)
        eid, _ = sim.create_prestaged()
        job_id = sim.submit(eid, 0)
        polls = sim.poll(eid, 400)
        assert sim.client.status(eid, job_id)["status"] == "IN_QUEUE"
        runs = sim.fake.truth_runs
        assert len(runs) >= 5 and {r["kind"] for r in runs} == {"crash"}, name
        serving = runs[0]["worker_id"]
        boots = [(r["bill_start"] + sim.fake.scenario.c_new, r["bill_end"]) for r in runs if r["bill_end"]]
        assert all(9.0 <= end - start <= 11.5 for start, end in boots), (name, boots)
        gaps = [(boots[i][1], boots[i + 1][0]) for i in range(len(boots) - 1)]
        statuses = {row_in(rows, serving)["status"] for t, rows in polls
                    if any(a + 1 < t < b - 4 for a, b in gaps)}
        assert statuses == between, (name, statuses)
    sim = Sim("crash_unhealthy_60")
    eid, _ = sim.create_prestaged()
    sim.submit(eid, 0)
    sim.clock.advance(600)
    lives = [r["bill_end"] - r["bill_start"] - sim.fake.scenario.c_new for r in sim.fake.truth_runs if r["bill_end"]]
    assert lives and all(55.0 <= life <= 65.0 for life in lives)


def test_crash_throttled_no_clock_is_throttled_with_no_clock_at_all():
    """S8: a crash loop listed only THROTTLED (booting and between boots) without a container clock."""
    sim = Sim("crash_throttled_no_clock")
    eid, _ = sim.create_prestaged()
    sim.submit(eid, 0)
    polls = sim.poll(eid, 600, step=5.0)
    serving = sim.fake.truth_runs[0]["worker_id"]
    rows = [row_in(r, serving) for t, r in polls if row_in(r, serving)]
    assert rows and {row["status"] for row in rows[3:]} == {"THROTTLED"}
    assert all(row["startedAt"] is None and row["uptimeSeconds"] is None for row in rows)


def test_c_new_high_bills_45_s_before_the_process_start():
    sim = Sim("c_new_high")
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    sim.clock.advance(30)
    (run,) = sim.fake.truth_runs
    assert run["bill_start"] == pytest.approx(body["output"]["proc"]["proc_start_wall"] - 45.0, abs=0.01)


# --------------------------------------------------------------------------- status variants


def test_status_fallback_lists_every_row_running():
    """S3: "always": every listed row shows RUNNING (more RUNNING rows than workers.max, so the
    poll is status-unreliable); "hourly": only in the first 600 s of every hour of fake time."""
    sim = Sim("status_fallback")
    eid, _ = sim.create()
    sim.clock.advance(PRESTAGED)
    rows = sim.rows(eid)
    assert {row["status"] for row in rows} == {"RUNNING"} and workerstate.status_unreliable(rows, 1)
    assert all(row["startedAt"] is None for row in rows)  # the clock is unchanged
    sim = Sim("status_fallback_hourly")  # FakeClock starts on the hour
    eid, _ = sim.create()
    sim.clock.advance(20)
    assert {row["status"] for row in sim.rows(eid)} == {"RUNNING"}
    sim.clock.advance(PRESTAGED)  # 10:15: past the hour's first 600 s
    assert "RUNNING" not in {row["status"] for row in sim.rows(eid)}
    sim.clock.advance(3600 - 920 + 300)  # 11:05
    assert {row["status"] for row in sim.rows(eid)} == {"RUNNING"}


def test_unknown_worker_status_shows_on_one_parked_row():
    """A6: one parked row shows the unknown status (after pre-staging), never serves; the summary
    has no counter for it but its total still counts it, and /health does not break."""
    sim = Sim("unknown_status")
    eid, _ = sim.create_prestaged("E2", "schnell")
    workers = sim.client.list_workers(eid)
    odd = [row for row in workers["workers"] if row["status"] == "SUSPENDED"]
    assert len(odd) == 1 and workers["summary"]["total"] == len(workers["workers"])
    assert sum(workers["summary"][k] for k in fake_runpod.SUMMARY_KEYS) == len(workers["workers"]) - 1
    assert set(sim.client.health(eid)["workers"]) == set(fake_runpod.HEALTH_WORKER_KEYS)
    for seq in range(4):
        sim.run_job(eid, seq)
        sim.clock.advance(70)
    assert odd[0]["id"] not in {t["worker_id"] for t in sim.fake.truth}
    assert all(row["status"] == "SUSPENDED" for row in sim.rows(eid) if row["id"] == odd[0]["id"])


def test_novel_fields_add_novelfield_to_exactly_the_named_bodies():
    """A6: novel_fields names the bodies that gain "novelField": 1."""
    def bodies_of(sim):
        eid, _ = sim.create_prestaged()
        job_id = sim.submit(eid, 0)
        sim.wait(eid, job_id)
        status = json.loads(sim.raw("GET", f"{JOBS}/{eid}/status/{job_id}").body)
        sim.clock.advance(4000)
        workers = json.loads(sim.raw("GET", f"{MGMT}/serverless/{eid}/workers").body)
        billing = json.loads(sim.raw("GET", f"{MGMT}/billing/serverless?bucketSize=hour&serverlessId={eid}").body)
        return {"status": status, "workers": workers, "worker_row": workers["workers"][0], "billing": billing,
                "billing_record": billing["records"][0], "workers_summary": workers["summary"],
                "billing_metadata": billing["metadata"]}

    plain = bodies_of(Sim())
    assert not any(fake_runpod.NOVEL_FIELD in body for body in plain.values())
    novel = bodies_of(Sim("novel_shapes"))
    for name, body in novel.items():
        assert (body.get(fake_runpod.NOVEL_FIELD) == 1) == (name in fake_runpod.NOVEL_FIELD_BODIES), name
    one = bodies_of(Sim(scenario("all_cold", novel_fields=frozenset({"worker_row"}))))
    assert [name for name, body in one.items() if fake_runpod.NOVEL_FIELD in body] == ["worker_row"]


def test_prejob_snapshot_restore_resumes_a_counter_0_snapshot_on_another_host():
    """HD2: under prejob_snapshot_restore a FlashBoot resume restores the process as it was right
    after start-up (counter 0, same proc_uuid, original proc_start_wall) on another host, where the
    restore re-creates it: its pickup_identity.mismatch lists boot_id, proc_start and boot_clock, and
    the re-read process start is the restore's on that host's boot clock [AD141]. Truth calls it
    PRE_STARTED (that is what a counter-0 process started before submit is) and marks it restored; it
    is billed as a new worker run from the restore's start minus c_new."""
    sim = Sim("prejob_restore")
    eid, _ = sim.create_prestaged()
    _, first, _, _ = sim.run_job(eid, 0)
    sim.clock.advance(60)
    _, second, _, _ = sim.run_job(eid, 1)
    one, two = first["output"], second["output"]
    assert two["proc"]["proc_uuid"] == one["proc"]["proc_uuid"]
    assert two["proc"]["proc_start_wall"] == one["proc"]["proc_start_wall"]
    assert two["job"]["jobs_served_before"] == 0 and two["startup"] == one["startup"]
    assert two["job"]["pickup_identity"]["mismatch"] == ["boot_id", "proc_start", "boot_clock"]
    assert one["job"]["pickup_identity"]["mismatch"] == []
    assert second["workerId"] != first["workerId"] and two["proc"]["worker_id"] == first["workerId"]
    assert two["job"]["pickup_identity"]["boot_id"] != two["proc"]["boot_id"]
    reread = two["job"]["pickup_identity"]
    restored_start = reread["wall"] - (reread["boot_s"] - reread["proc_start_boot_s"])  # [AD141]
    assert 0.0 < two["job"]["pickup_wall"] - restored_start < 5.0  # the restore, not the cached start
    assert two["job"]["pickup_wall"] - two["proc"]["proc_start_wall"] > 60.0
    truth = sim.fake.truth
    assert [t["regime"] for t in truth] == ["COLD_CACHED", "PRE_STARTED"]
    assert [t["restored"] for t in truth] == [False, True] and truth[1]["start_kind"] == "new_process"
    sim.clock.advance(60)
    _, third, _, _ = sim.run_job(eid, 2)  # a restore again comes from the original snapshot
    assert third["output"]["job"]["jobs_served_before"] == 0
    assert third["output"]["job"]["pickup_identity"]["mismatch"] == ["boot_id", "proc_start", "boot_clock"]


def test_cuda_fault_output_keeps_refresh_worker_only_with_keep_refresh_worker():
    """HD1: the SDK pops refresh_worker, so /status outputs normally lack it; keep_refresh_worker
    leaves it in as a seventh top-level key after failure (only on cuda_fault outputs)."""
    for keep in (False, True):
        sim = Sim(scenario("cuda_fault", keep_refresh_worker=keep))
        eid, _ = sim.create_prestaged()
        _, ok, _, _ = sim.run_job(eid, 0)
        _, fault, _, _ = sim.run_job(eid, 1)
        _, faulted, _, _ = sim.run_job(eid, 2)
        assert tuple(ok["output"]) == H.TOP_KEYS and tuple(faulted["output"]) == H.TOP_KEYS
        expect = H.TOP_KEYS + (H.REFRESH_WORKER_KEY,) if keep else H.TOP_KEYS
        assert tuple(fault["output"]) == expect
        if keep:
            assert fault["output"][H.REFRESH_WORKER_KEY] is True


# --------------------------------------------------------------------------- billing


def test_billing_buckets_sum_to_truth_post_every_5_min_and_read_late(tmp_path):
    sim = Sim()
    t0 = sim.clock.time()  # 2025-12-10T10:00:00Z
    eid, _ = sim.create()
    sim.clock.advance(56 * 60 + 30)
    sim.run_job(eid, 0)  # ends before 11:00, but billing posts at the 11:00 tick
    sim.clock.advance(1200)
    sim.run_job(eid, 1)
    sim.run_job(eid, 2)
    sim.clock.advance(2400)
    sim.run_job(eid, 3)
    sim.clock.advance(10)
    runs = sim.fake.truth_runs
    assert len(runs) == 3 and all(r["billed_s"] == math.ceil(round(r["raw_s"], 6) - 1e-9) for r in runs)
    assert all(r["tail_s"] == pytest.approx(5.0) for r in runs)  # the idle timeout is billed
    total = sum(r["billed_s"] * A40_USD_S for r in runs)
    assert sum(r["usd"] for r in runs) == pytest.approx(total)

    early = sim.client.billing_serverless(eid, "hour", start=t0, end=sim.clock.time())
    assert sum(r["gpuAmount"] for r in early.records) < total  # posted, not yet readable
    sim.clock.advance(sim.fake.scenario.bill_delay_s + 600)
    read = sim.client.billing_serverless(eid, "hour", start=t0, end=sim.clock.time())
    assert sum(r["gpuAmount"] for r in read.records) == pytest.approx(total)
    assert runs[0]["bill_end"] < t0 + 3600
    assert "2025-12-10T10:00:00Z" not in {r["startTime"] for r in read.records}  # landed in the later bucket
    eleven = next(r for r in read.records if r["startTime"] == "2025-12-10T11:00:00Z")
    assert eleven["gpuAmount"] >= runs[0]["usd"] - 1e-12
    for record in read.records:
        assert record["serverlessId"] == eid and record["cpuAmount"] == 0 and record["diskAmount"] == 0
        assert record["totalAmount"] == record["gpuAmount"] and set(record) == constants.BILLING_RECORD_KEYS
    metadata = json.loads(read.raw_text)["metadata"]
    assert set(metadata) == constants.BILLING_METADATA_KEYS
    assert metadata["recordCount"] == len(read.records) and metadata["query"]["bucketSize"] == "hour"
    assert sim.client.balance()["balanceAmount"] == pytest.approx(sim.fake.scenario.balance_usd - total)

    stored = tmp_path / "read-0.json"
    stored.write_text(json.dumps({"read_wall": sim.clock.time(), "run_id": "sim-run", "endpoint_ids": [eid],
                                  "query": read.query, "response": read.raw_text, "sha256": read.sha256}))
    parsed = reconcile.read_bill_file(stored)
    assert sum(r.gpu_usd for r in parsed) == pytest.approx(total)


def test_billing_query_rules_and_account_wide_reads():
    sim = Sim(replace(scenario_by_name("all_cold"), prod_usd_per_hour=0.6))
    eid, _ = sim.create_prestaged()
    sim.run_job(eid, 0)
    sim.clock.advance(3 * 3600)
    combined = "/billing/serverless?bucketSize=hour&lastN=3&startTime=2025-12-10T10:00:00Z"
    assert sim.raw("GET", MGMT + combined).status == 400
    assert sim.raw("GET", MGMT + "/billing/serverless?bucketSize=fortnight").status == 400
    assert sim.raw("GET", MGMT + "/billing/serverless?bucketSize=hour&startTime=2025-12-10T10:00:00").status == 400
    everything = sim.client.billing_serverless(None, "hour", last_n=6)
    ids = {r["serverlessId"] for r in everything.records}
    assert ids == {eid} | set(PRIVATE.accounts["acct1"].production_endpoint_ids)
    one = sim.client.billing_serverless(eid, "day", last_n=1)
    assert {r["serverlessId"] for r in one.records} == {eid}
    assert one.records[0]["startTime"] == "2025-12-10T00:00:00Z"


def test_disk_cpu_fee_and_idle_disk_charges():
    """L12: disk and cpu amounts per billed second of every worker run, a fee per run, and idle
    disk per second while the endpoint exists; totalAmount sums them, totals agree with the
    records, and the balance falls by all of them."""
    def billed(name):
        sim = Sim(name)
        eid, _ = sim.create_prestaged()
        for seq in range(2):
            sim.run_job(eid, seq)
            sim.clock.advance(120)
        sim.client.delete_endpoint(eid)
        deleted = sim.clock.time()
        sim.clock.advance(sim.fake.scenario.bill_delay_s + 900)
        read = sim.client.billing_serverless(eid, "hour", start=sim.t0, end=sim.clock.time())
        sums = {key: math.fsum(r[key] for r in read.records) for key in
                ("totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount")}
        totals = json.loads(read.raw_text)["metadata"]["totals"]
        assert all(totals[key] == pytest.approx(value) for key, value in sums.items())
        for record in read.records:
            parts = record["gpuAmount"] + record["cpuAmount"] + record["diskAmount"] + record["feeAmount"]
            assert record["totalAmount"] == pytest.approx(parts)
        assert sim.client.balance()["balanceAmount"] == pytest.approx(sim.fake.scenario.balance_usd
                                                                      - sums["totalAmount"])
        return sim, sums, deleted - sim.t0

    sim, sums, _ = billed("disk_charges")
    seconds = sum(r["billed_s"] for r in sim.fake.truth_runs)
    assert sums["diskAmount"] == pytest.approx(seconds * 0.00002) and sums["cpuAmount"] == 0
    assert sum(r["disk_usd"] for r in sim.fake.truth_runs) == pytest.approx(sums["diskAmount"])
    sim, sums, _ = billed("cpu_fee_charges")
    runs = sim.fake.truth_runs
    assert sums["cpuAmount"] == pytest.approx(sum(r["billed_s"] for r in runs) * 0.00002)
    assert sums["feeAmount"] == pytest.approx(0.001 * len(runs)) and sums["diskAmount"] == 0
    sim, sums, life = billed("idle_disk")
    assert sums["diskAmount"] == pytest.approx(life * 0.00001)  # creation to deletion, worker or not
    assert sums["gpuAmount"] == pytest.approx(sum(r["usd"] for r in sim.fake.truth_runs))


def test_empty_bill_after_delete_returns_no_records_for_a_deleted_endpoint():
    sim = Sim("empty_bill")
    eid, _ = sim.create_prestaged()
    sim.run_job(eid, 0)
    sim.clock.advance(sim.fake.scenario.bill_delay_s + 900)
    assert sim.client.billing_serverless(eid, "hour", last_n=3).records  # readable while it exists
    sim.client.delete_endpoint(eid)
    read = sim.client.billing_serverless(eid, "hour", last_n=6)
    assert read.records == [] and json.loads(read.raw_text)["metadata"]["recordCount"] == 0
    assert sim.fake.truth_runs[0]["usd"] > 0  # it was still billed
    assert sim.client.balance()["balanceAmount"] < sim.fake.scenario.balance_usd


def test_bill_delay_3h_makes_charges_readable_three_hours_after_posting():
    sim = Sim("bill_delay_3h")
    eid, _ = sim.create_prestaged()
    sim.run_job(eid, 0)
    sim.clock.advance(2 * 3600)
    assert sim.client.billing_serverless(eid, "hour", last_n=4).records == []
    sim.clock.advance(3600 + 600)
    assert sim.client.billing_serverless(eid, "hour", last_n=5).records


def test_spend_rate_counts_a_billing_worker():
    sim = Sim()
    eid, _ = sim.create_prestaged()
    job_id = sim.submit(eid, 0)
    for _ in range(25):
        sim.clock.advance(1)
        if sim.client.status(eid, job_id)["status"] == "IN_PROGRESS":
            break
    assert sim.client.account_limits()["spendRate"]["current"] == pytest.approx(1.224)
    sim.wait(eid, job_id)
    sim.clock.advance(30)
    assert sim.client.account_limits() == {"spendRate": {"limit": 80.0, "current": 0.0},
                                           "serverlessWorkers": {"limit": 10}}


def test_worker_clock_offset_shows_as_clock_residual():
    sim = Sim(replace(scenario_by_name("all_cold"), worker_clock_offset_s=2.5))
    eid, _ = sim.create_prestaged()
    _, body, _, submit = sim.run_job(eid, 0)
    residual = body["output"]["job"]["pickup_wall"] - (submit + body["delayTime"] / 1000.0)
    assert residual == pytest.approx(2.5, abs=0.002)


def test_pull_billed_bills_the_image_pull_from_its_start():
    """S5: with pull_billed the serving worker's image pull is billed from its start; truth gives
    the start job's pull_billed_s (0.0 for every other job)."""
    for name in ("pull_billed", "pull_billed_no_clock"):
        sim = Sim(name)
        eid, _ = sim.create_prestaged("E2", "schnell")
        submit = sim.clock.time()
        _, body, _, _ = sim.run_job(eid, 0)
        sim.run_job(eid, 1)
        sim.clock.advance(30)
        (run,) = sim.fake.truth_runs
        first, warm = sim.fake.truth
        assert first["regime"] == "COLD_PULL" and 80.0 <= first["pull_s"] <= 240.0
        assert submit < run["bill_start"] < submit + 10.0  # the pull's start
        process_start = body["output"]["proc"]["proc_start_wall"]
        assert first["pull_billed_s"] == pytest.approx(process_start - sim.fake.scenario.c_new - run["bill_start"],
                                                       abs=0.01)
        assert first["pull_billed_s"] > first["pull_s"] - 1.0 and warm["pull_billed_s"] == 0.0
        assert run["pull_billed_s"] == pytest.approx(first["pull_billed_s"], abs=0.001)
    sim = Sim("cold_pull")  # without pull_billed the pull is free
    eid, _ = sim.create_prestaged("E2", "schnell")
    _, body, _, _ = sim.run_job(eid, 0)
    sim.clock.advance(30)
    assert sim.fake.truth[0]["pull_billed_s"] == 0.0
    assert sim.fake.truth_runs[0]["bill_start"] == pytest.approx(body["output"]["proc"]["proc_start_wall"] - 2.0)


# --------------------------------------------------------------------------- rate limits


def test_ratelimit_headers_count_down_per_window_and_429_when_used_up():
    sim = Sim()
    answers = [sim.raw("GET", MGMT + "/account/limits") for _ in range(3)]
    windows = [api.parse_ratelimit(a.header("RateLimit")) for a in answers]
    assert [w["minute"]["r"] for w in windows] == [179, 178, 177]
    assert [w["hour"]["r"] for w in windows] == [3599, 3598, 3597]
    assert api.parse_ratelimit_policy(answers[0].header("RateLimit-Policy"))["minute"] == {"q": 180, "w": 60}
    sim.clock.advance(61)
    later = api.parse_ratelimit(sim.raw("GET", MGMT + "/account/limits").header("RateLimit"))
    assert later["minute"]["r"] == 179 and later["hour"]["r"] == 3596  # a new minute, the same hour
    sim.client.balance()
    assert sim.client.last_ratelimit["minute"]["r"] == 178
    eid, _ = sim.create()
    assert sim.raw("GET", JOBS + f"/{eid}/health").header("RateLimit") is None  # job API: separate limits

    quotas = (("minute", 3, 60), ("hour", 100, 3600), ("day", 1000, 86400))
    small = Sim(replace(scenario_by_name("all_cold"), quotas=quotas))
    statuses = [small.raw("GET", MGMT + "/billing/balance").status for _ in range(5)]
    assert statuses == [200, 200, 200, 429, 429]
    refused = small.raw("GET", MGMT + "/billing/balance")
    assert 0 < int(refused.header("Retry-After")) <= 60
    assert api.parse_ratelimit(refused.header("RateLimit"))["minute"]["r"] == 0
    small.clock.advance(60)
    reset = api.parse_ratelimit(small.raw("GET", MGMT + "/billing/balance").header("RateLimit"))
    assert reset["minute"]["r"] == 2 and reset["hour"]["r"] == 96  # refused requests did not count


# --------------------------------------------------------------------------- faults (v0.4)


def test_fault_create_timeout_applies_then_loses_the_answer():
    sim = Sim("create_timeout")
    body = sim.body()
    before = sim.clock.time()
    with pytest.raises(api.OutcomeUnknown):
        sim.client.create_endpoint(body)
    assert sim.clock.time() - before >= 60  # the client waited out its timeout
    matches = [row for row in sim.client.list_endpoints() if row["name"] == body["name"]]
    assert len(matches) == 1  # applied: the re-list finds it by its exact name
    assert sim.client.create_endpoint(sim.body("E2", "schnell"))["id"]  # only the first is lost


def test_fault_429_storm_with_long_retry_after():
    sim = Sim(replace(scenario_by_name("all_cold"), faults=Faults(storm_429=(2, 900.0, 600.0))))
    sim.client.balance()
    sim.client.account_limits()
    with pytest.raises(api.Throttled) as err:
        sim.client.catalog_gpus()
    assert err.value.wait_s == 600.0 and err.value.status == 429
    raw = sim.raw("GET", MGMT + "/billing/balance")
    assert raw.status == 429 and raw.header("Retry-After") == "600"
    sim.clock.advance(901)
    assert sim.client.balance()["billingMode"] == "PREPAID"


def test_fault_5xx_burst_is_retried_for_reads_and_unknown_for_mutations():
    sim = Sim(replace(scenario_by_name("all_cold"), faults=Faults(burst_5xx=(0, 2, 503))))
    before = sim.clock.time()
    assert sim.client.balance()["billingMode"] == "PREPAID"  # third try succeeds
    assert sim.clock.time() > before  # after backoff
    assert [e["status"] for e in sim.fake.request_log] == [503, 503, 200]
    sim = Sim(replace(scenario_by_name("all_cold"), faults=Faults(burst_5xx=(2, 1, 502))))
    eid, _ = sim.create()  # request 1
    with pytest.raises(api.OutcomeUnknown):
        sim.client.delete_endpoint(eid)  # the GET is request 2; the DELETE (3) meets the burst
    assert sim.client.get_endpoint(eid)["id"] == eid  # nothing changed


def test_fault_cuda_fault_then_process_faulted_then_unhealthy_restart():
    sim = Sim("cuda_fault")
    eid, _ = sim.create_prestaged()
    _, ok, _, _ = sim.run_job(eid, 0)
    _, fault, _, _ = sim.run_job(eid, 1)  # the second generate job
    failure = fault["output"]["failure"]
    assert fault["status"] == "COMPLETED" and failure["type"] == "cuda_fault" and failure["stage"] == "generate"
    assert failure["exc_type"] == "RuntimeError" and fault["output"]["job"]["generate_s"] is None
    _, faulted, _, _ = sim.run_job(eid, 2)
    assert faulted["output"]["failure"]["type"] == "process_faulted"
    assert faulted["output"]["proc"]["proc_uuid"] == ok["output"]["proc"]["proc_uuid"]
    assert H.CUDA_FAULT_EXIT_DELAY_S == constants.CUDA_FAULT_EXIT_DELAY_S == 30.0  # HD1
    exit_at = fault["output"]["job"]["end_wall"] + H.CUDA_FAULT_EXIT_DELAY_S
    sim.clock.advance(exit_at - sim.clock.time() + 1.0)
    serving = rows_of(sim.client.list_workers(eid), ok["workerId"])
    assert serving and serving[0]["status"] == "UNHEALTHY"
    _, restarted, _, _ = sim.run_job(eid, 3)
    assert restarted["output"]["proc"]["proc_uuid"] != ok["output"]["proc"]["proc_uuid"]
    assert restarted["output"]["startup"] is not None and restarted["workerId"] == ok["workerId"]
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "WARM", "WARM", "UNHEALTHY_RESTART"]
    assert sim.fake.truth_runs[0]["bill_end"] == pytest.approx(exit_at)  # no idle tail after the exit


def test_fault_startup_failure_serves_startup_failed():
    sim = Sim("startup_failure")
    eid, _ = sim.create_prestaged()
    _, first, _, _ = sim.run_job(eid, 0)
    out = first["output"]
    assert first["status"] == "COMPLETED"
    assert out["failure"]["type"] == "startup_failed" and out["failure"]["stage"] == "model_load"
    stop = H.PHASE_ORDER.index("model_load")
    assert [p["name"] for p in out["startup"]["phases"]] == list(H.PHASE_ORDER[: stop + 1]) + ["ready"]
    assert out["proc"]["torch"] is not None and out["proc"]["model_kind"] is None
    _, second, _, _ = sim.run_job(eid, 1)
    assert second["output"]["failure"]["type"] == "startup_failed"
    assert second["output"]["job"]["jobs_served_before"] == 1
    assert constants.FATAL_FAILURE_TYPES >= {"startup_failed", "refused"}


def test_fault_refusal_by_flag_and_by_a_forbidden_variable():
    sim = Sim("refusal")
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    out = body["output"]
    assert out["failure"]["type"] == "refused" and out["failure"]["stage"] == "safety_check"
    assert [p["name"] for p in out["startup"]["phases"]] == list(H.REFUSAL_PHASES)
    assert out["startup"]["residency"] is None
    # start_clock null too; the handler's own hash, as start_refusing reports it (the driver's S16 rule)
    assert [k for k, v in out["proc"].items() if v is not None] == ["proc_uuid", "handler_sha256"]
    assert out["job"]["pickup_identity"]["mismatch"] is None  # nothing cached: no check could run
    assert out["job"]["pickup_identity"]["pid"] == 1

    sim = Sim()
    bad = sim.body()
    bad["env"]["HF_TOKEN"] = "placeholder-not-a-token"
    eid = json.loads(sim.raw("POST", MGMT + "/serverless", bad).body)["id"]
    sim.clock.advance(PRESTAGED)
    _, body, _, _ = sim.run_job(eid, 0)
    assert body["output"]["failure"]["type"] == "refused"
    assert "HF_TOKEN" in body["output"]["failure"]["message"]
    assert "placeholder-not-a-token" not in json.dumps(body)  # names only, never values


def test_fault_crash_loop_restarts_unhealthy_bills_each_boot_and_never_serves():
    sim = Sim("crash_loop")
    eid, _ = sim.create_prestaged()
    job_id = sim.submit(eid, 0)
    seen, starts = [], []
    for _ in range(80):
        sim.clock.advance(5)
        for row in sim.client.list_workers(eid)["workers"]:
            if row["status"] in ("RUNNING", "UNHEALTHY"):
                seen.append(row["status"])
                if row["startedAt"] and row["startedAt"] not in starts:
                    starts.append(row["startedAt"])
    assert sim.client.status(eid, job_id)["status"] == "IN_QUEUE"
    assert {"RUNNING", "UNHEALTHY"} <= set(seen) and seen.count("UNHEALTHY") > seen.count("RUNNING")
    assert len(starts) >= 4 and starts == sorted(starts)
    runs = sim.fake.truth_runs
    assert len(runs) >= 4 and {r["kind"] for r in runs} == {"crash"}
    assert all(0 < r["billed_s"] <= 10 for r in runs if r["billed_s"] is not None)
    truth = sim.fake.truth[0]
    assert truth["regime"] is None and truth["status"] == "IN_QUEUE" and truth["unhealthy_s"] > 100
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    count = len(sim.fake.truth_runs)
    sim.clock.advance(3600)
    assert len(sim.fake.truth_runs) == count


def test_fault_worker_on_an_excluded_gpu_type():
    sim = Sim("excluded_gpu")
    eid, body = sim.create_prestaged()
    job_id = sim.submit(eid, 0)
    result, _, polls = sim.wait(eid, job_id, poll_workers=True)
    excluded = body["gpu"]["excludedTypes"]
    assert result["output"]["proc"]["gpu_name"] in excluded
    running = [row for _, w in polls for row in rows_of(w, result["workerId"]) if row["status"] == "RUNNING"]
    assert running and {row["gpuTypeId"] for row in running} == {"NVIDIA RTX A6000"}
    assert sim.fake.truth[0]["gpu_type"] == "NVIDIA RTX A6000"


def test_fault_worker_that_does_not_scale_down():
    sim = Sim("no_scale_down")
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    sim.clock.advance(300)
    row = rows_of(sim.client.list_workers(eid), body["workerId"])[0]
    assert row["status"] == "RUNNING" and row["uptimeSeconds"] >= 300 - sim.fake.scenario.uptime_refresh_s
    assert sim.fake.truth_runs[0]["billed_s"] is None  # still billing
    assert sim.client.account_limits()["spendRate"]["current"] == pytest.approx(1.224)
    _, later, _, _ = sim.run_job(eid, 1)
    assert later["output"]["job"]["jobs_served_before"] == 1
    assert later["output"]["job"]["since_prev_job_end_s"] > 300
    sim.run_job(eid, 2)  # straight after: an ordinary warm job
    # The same worker run served across the 300 s gap: KEPT_ALIVE in truth, as the labeller sees it.
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "KEPT_ALIVE", "WARM"]
    assert len({t["run"] for t in sim.fake.truth}) == 1
    patched_at = sim.clock.time()
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    sim.clock.advance(10)
    run = sim.fake.truth_runs[0]
    assert run["bill_end"] <= patched_at + 5 + 1e-6 and run["billed_s"] > 300


def test_fault_slow_drain_keeps_the_worker_after_max_0():
    sim = Sim("slow_drain")
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    patched_at = sim.clock.time()
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    sim.clock.advance(200)
    rows = sim.client.list_workers(eid)["workers"]
    assert [row["status"] for row in rows] == ["RUNNING"] and rows[0]["id"] == body["workerId"]
    sim.clock.advance(150)  # stopped at +300 s, then listed THROTTLED with its frozen clock for 45 s
    assert sim.client.list_workers(eid)["summary"]["total"] == 0
    assert sim.fake.truth_runs[0]["bill_end"] == pytest.approx(patched_at + 300.0)

    sim = Sim()  # without the fault the worker still runs out its idle timeout after max 0
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    sim.clock.advance(10)
    (row,) = sim.rows(eid)  # v0.5: the stopped worker is listed THROTTLED with its frozen clock
    assert row["id"] == body["workerId"] and row["status"] == "THROTTLED" and row["startedAt"]
    sim.clock.advance(45)
    assert sim.client.list_workers(eid)["summary"]["total"] == 0
    assert sim.fake.truth_runs[0]["tail_s"] == pytest.approx(5.0)
    v04 = Sim(scenario("all_cold", **V04_ROWS))  # v0.4's rows: the row goes at once
    eid, _ = v04.create()
    v04.clock.advance(120)
    v04.run_job(eid, 0)
    v04.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    v04.clock.advance(10)
    assert v04.client.list_workers(eid)["summary"]["total"] == 0


def test_fault_ttl_expiry_and_the_jobs_own_ttl_give_404():
    sim = Sim("ttl_expiry")
    eid, _ = sim.create_prestaged()
    submit = sim.clock.time()
    job_id = sim.submit(eid, 0)
    statuses = []
    while sim.clock.time() < submit + 700:
        body = sim.client.status(eid, job_id)
        statuses.append((sim.clock.time() - submit, None if body is None else body["status"]))
        sim.clock.advance(10)
    assert all(s == "IN_QUEUE" for t, s in statuses if t < 600)
    assert all(s is None for t, s in statuses if t >= 600)
    truth = sim.fake.truth[0]
    assert truth["status"] == "EXPIRED" and truth["regime"] is None and 580 < truth["capacity_wait_s"] <= 600

    sim = Sim("capacity")
    eid, _ = sim.create_prestaged()
    job_id = sim.submit(eid, 0, policy={"ttl": 10_000, "executionTimeout": 900_000})
    assert sim.client.status(eid, job_id)["status"] == "IN_QUEUE"
    sim.clock.advance(11)
    assert sim.client.status(eid, job_id) is None


# --------------------------------------------------------------------------- faults (v0.5)


def test_fault_run_timeout_queues_the_first_job_and_loses_its_answer():
    """S6: the first /run is applied (the job is queued and served), then its answer is lost."""
    sim = Sim("run_timeout")
    eid, _ = sim.create_prestaged()
    before = sim.clock.time()
    with pytest.raises(api.OutcomeUnknown):
        sim.submit(eid, 0)
    assert sim.clock.time() - before >= 60
    (lost,) = sim.fake.truth
    assert lost["status"] == "COMPLETED" and lost["regime"] == "COLD_CACHED"  # it ran, unseen
    assert sim.client.status(eid, lost["job_id"])["status"] == "COMPLETED"
    assert [e["status"] for e in sim.fake.request_log if e["path"].endswith("/run")] == [None]
    job_id = sim.submit(eid, 1)  # only the first is lost
    assert sim.wait(eid, job_id)[0]["status"] == "COMPLETED"


def test_fault_cancel_ignored_answers_in_progress_and_the_job_runs_on_until_the_delete():
    """S6: /cancel of a running job answers 200 IN_PROGRESS; the job runs, billed, until its end or
    the DELETE, which stops it (cancel_ignored also hangs the first generate job)."""
    sim = Sim("cancel_ignored")
    eid, _ = sim.create_prestaged()
    job_id = sim.submit(eid, 0)
    while sim.client.status(eid, job_id)["status"] != "IN_PROGRESS":
        sim.clock.advance(1)
    assert sim.client.cancel(eid, job_id) == {"id": job_id, "status": "IN_PROGRESS"}
    sim.clock.advance(120)
    assert sim.client.status(eid, job_id)["status"] == "IN_PROGRESS"
    deleted = sim.clock.time()
    sim.client.delete_endpoint(eid)
    sim.clock.advance(30)
    (run,) = sim.fake.truth_runs
    assert run["bill_end"] == pytest.approx(deleted) and sim.fake.truth[0]["status"] == "CANCELLED"
    queued = Sim("cancel_ignored")  # a queued job is still cancelled
    eid, _ = queued.create()
    queued.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    job_id = queued.submit(eid, 0)
    assert queued.client.cancel(eid, job_id)["status"] == "CANCELLED"


def test_fault_hung_job_times_out_at_its_execution_timeout_billed_throughout():
    sim = Sim("hung_job")
    eid, _ = sim.create_prestaged()
    policy = {"ttl": 3_900_000, "executionTimeout": 120_000}
    job_id = sim.submit(eid, 0, policy=policy)
    body, seen, _ = sim.wait(eid, job_id)
    assert seen[-1] == "TIMED_OUT" and body["executionTime"] == 120_000 and "output" not in body
    sim.clock.advance(30)
    (run,) = sim.fake.truth_runs
    assert run["exec_s"] == pytest.approx(120.0) and run["billed_s"] > 120
    _, second, _, _ = sim.run_job(eid, 1)  # only the k-th generate job hangs
    assert second["status"] == "COMPLETED"


def test_fault_patch_error_answers_its_status_and_applies_only_an_allowed_5xx():
    """T1: patch_4xx is never applied; patch_5xx is applied and answered 503."""
    sim = Sim("patch_4xx")
    eid, _ = sim.create()
    with pytest.raises(api.ApiError) as err:
        sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    assert err.value.status == 403 and sim.client.get_endpoint(eid)["workers"]["max"] == 1
    sim = Sim("patch_5xx")
    eid, _ = sim.create()
    with pytest.raises(api.OutcomeUnknown):
        sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    assert sim.client.get_endpoint(eid)["workers"]["max"] == 0
    sim = Sim(scenario("all_cold", faults=Faults(patch_error=503)))  # not applied
    eid, _ = sim.create()
    with pytest.raises(api.OutcomeUnknown):
        sim.client.patch_endpoint(eid, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    assert sim.client.get_endpoint(eid)["workers"]["max"] == 1


def test_fault_delete_error_fails_the_first_n_deletes():
    """T2: delete_5xx fails the first DELETE (not applied); teardown_unfinished fails five, so
    only the sixth DELETE (teardown --run's) deletes the endpoint."""
    sim = Sim("delete_5xx")
    eid, _ = sim.create()
    with pytest.raises(api.OutcomeUnknown):
        sim.client.delete_endpoint(eid)
    assert sim.client.get_endpoint(eid)["id"] == eid
    assert sim.client.delete_endpoint(eid) is None and sim.client.get_endpoint(eid) is None
    sim = Sim("teardown_unfinished")
    eid, _ = sim.create()
    for _ in range(constants.TEARDOWN_ATTEMPTS):
        with pytest.raises(api.OutcomeUnknown):
            sim.client.delete_endpoint(eid)
    assert sim.client.delete_endpoint(eid) is None
    applied = Sim(scenario("all_cold", faults=Faults(delete_error=503, delete_error_applied=True)))
    eid, _ = applied.create()
    with pytest.raises(api.OutcomeUnknown):
        applied.client.delete_endpoint(eid)
    assert applied.client.get_endpoint(eid) is None  # applied, the answer was an error


def test_fault_mixed_outage_alternates_429_and_503_for_management_gets():
    """S13: after after_n management requests, for duration_s, management GETs alternate 429
    (Retry-After 30) and 503; other methods and the job API are untouched."""
    sim = Sim(scenario("all_cold", faults=Faults(mixed_outage=(3, 600.0))))
    eid, _ = sim.create()  # request 1
    for _ in range(2):
        assert sim.raw("GET", MGMT + "/billing/balance").status == 200  # requests 2 and 3
    statuses = [sim.raw("GET", MGMT + "/billing/balance") for _ in range(4)]
    assert [a.status for a in statuses] == [429, 503, 429, 503]
    assert statuses[0].header("Retry-After") == "30" and statuses[0].header("RateLimit")
    assert statuses[1].header("Content-Type") == "application/problem+json"
    assert sim.raw("PATCH", f"{MGMT}/serverless/{eid}", {"workers": {"max": 0}}).status == 200
    assert sim.raw("GET", f"{JOBS}/{eid}/health").status == 200
    sim.clock.advance(601)
    assert sim.raw("GET", MGMT + "/billing/balance").status == 200
    assert scenario_by_name("mixed_outage").faults.mixed_outage == (30, 900.0)


# --------------------------------------------------------------------------- client-clock events (S15)


class NoStepClock:
    """A clock without step_wall (FakeClock before ARCHITECTURE's clock.py additions): the fake
    must say what a 'step' clock event needs instead of failing obscurely."""

    def __init__(self) -> None:
        self._inner = FakeClock()

    def time(self) -> float:
        return self._inner.time()

    def monotonic(self) -> float:
        return self._inner.monotonic()

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)

    def advance(self, seconds: float) -> None:
        self._inner.advance(seconds)


def test_clock_event_sleep_at_a_time_is_host_sleep_applied_once():
    clock = FakeClock()
    sim = Sim(scenario("all_cold", clock_events=(("sleep", 100.0, 60.0),)), clock=clock)
    eid, _ = sim.create()
    sim.clock.advance(99)
    mono = sim.clock.monotonic()
    sim.rows(eid)
    assert sim.fake.clock_events_applied == []
    sim.clock.advance(2)
    before = sim.clock.time()
    sim.rows(eid)
    assert sim.clock.time() == pytest.approx(before + 60.0) and sim.clock.monotonic() == pytest.approx(mono + 2.0)
    (applied,) = sim.fake.clock_events_applied
    assert applied["kind"] == "sleep" and applied["seconds"] == 60.0
    sim.rows(eid)
    assert len(sim.fake.clock_events_applied) == 1  # once


def test_clock_event_sleep_after_a_jobs_pickup_lands_inside_that_job():
    """sleep_last_job: the sleep comes on the first request after job_seq 2 was picked up."""
    sim = Sim("sleep_last_job")
    eid, _ = sim.create_prestaged()
    for seq in range(2):
        sim.run_job(eid, seq)
    assert sim.fake.clock_events_applied == []
    job_id = sim.submit(eid, 2)
    mono_before = sim.clock.monotonic()
    body, _, _ = sim.wait(eid, job_id)
    (applied,) = sim.fake.clock_events_applied
    assert applied["at"] == "job:2" and body["output"]["job"]["pickup_wall"] < applied["t"]
    assert applied["t"] < body["output"]["job"]["end_wall"] + 60.0 + 2.0
    assert (sim.clock.time() - sim.t0) - (sim.clock.monotonic() - 1000.0) == pytest.approx(60.0)
    assert sim.clock.monotonic() > mono_before


def test_clock_event_step_moves_the_client_wall_back_but_never_the_platform():
    """clock_step_back: "step" -> step_wall(-seconds). The platform time never decreases, so a
    picked-up job never shows IN_QUEUE again and no uptime turns negative; without step_wall the
    fake says what it needs."""
    sim = Sim("clock_step_back", clock=FakeClock())  # FakeClock.step_wall: wall time only
    eid, _ = sim.create()
    sim.clock.advance(1795)
    job_id = sim.submit(eid, 0)
    seen = []
    for _ in range(60):
        body = sim.client.status(eid, job_id)
        seen.append(body["status"])
        sim.rows(eid)
        sim.clock.advance(1)
    (applied,) = sim.fake.clock_events_applied
    assert applied["kind"] == "step" and applied["at"] == 1800.0
    assert sim.fake.platform_time() - sim.clock.time() == pytest.approx(0.0, abs=1e-9)  # caught up after 10 s
    order = ["IN_QUEUE", "IN_PROGRESS", "COMPLETED"]
    assert [order.index(s) for s in seen] == sorted(order.index(s) for s in seen)
    for row in sim.rows(eid):
        assert row["uptimeSeconds"] is None or row["uptimeSeconds"] >= 0
    plain = Sim("clock_step_back", clock=NoStepClock())
    plain.clock.advance(1801)
    with pytest.raises(RuntimeError, match="step_wall"):
        plain.raw("GET", MGMT + "/serverless")


def test_ad106_the_date_follows_the_platform_time_and_mismatch_is_null_only_when_no_check_ran():
    """AD106, accepted as built: the platform Date is the IMF-fixdate of the fake's platform time
    (clock.time(), never decreasing) + date_offset_s; a client clock event moves the client only, so
    a backward step of the client's wall clock never takes Date back. And pickup_identity.mismatch is
    null when no check could run (a refusing process cached no identity, HD2) and [] when checks ran
    and agreed."""
    sim = Sim(scenario("clock_step_back", date_offset_s=1.0), clock=FakeClock())
    sim.create()
    sim.clock.advance(1790)
    dates, client = [], []
    for _ in range(30):
        answer = sim.raw("GET", MGMT + "/serverless")
        parsed = email.utils.parsedate_to_datetime(answer.header("Date")).timestamp()
        assert parsed == math.floor(sim.fake.platform_time() + 1.0)
        dates.append(parsed)
        client.append(sim.clock.time())
        sim.clock.advance(1.0)
    (applied,) = sim.fake.clock_events_applied
    assert applied["kind"] == "step" and applied["seconds"] == 10.0
    assert any(b < a for a, b in zip(client, client[1:]))  # the client's wall clock stepped back
    assert dates == sorted(dates)  # the platform's Date never did
    assert sim.fake.platform_time() == pytest.approx(sim.clock.time())  # caught up after the step
    mismatches = {}
    for name in ("refusal", "all_cold"):
        other = Sim(name)
        eid, _ = other.create_prestaged()
        mismatches[name] = other.run_job(eid, 0)[1]["output"]["job"]["pickup_identity"]["mismatch"]
    assert mismatches == {"refusal": None, "all_cold": []}


# --------------------------------------------------------------------------- determinism


def scripted(seed, *, extra_polls=False, name="default"):
    sim = Sim(name, seed=seed)
    eid, _ = sim.create("E3", "schnell")
    for k, gap in enumerate((PRESTAGED, 600, 60, 3600)):
        sim.clock.advance(gap)
        for j in range(2):
            job_id = sim.submit(eid, 2 * k + j)
            while True:
                if extra_polls:
                    sim.client.list_workers(eid)
                body = sim.client.status(eid, job_id)
                if body["status"] in TERMINAL:
                    break
                sim.clock.advance(1.0)
    sim.clock.advance(3 * 3600)
    bills = sim.client.billing_serverless(eid, "hour", last_n=8)
    return eid, sim.fake.truth, sim.fake.truth_runs, bills.raw_text, sim.fake.request_log


def test_deterministic_for_a_seed_whatever_the_poll_pattern():
    eid, truth, runs, bills, log = scripted(7)
    assert {t["regime"] for t in truth} <= set(fake_runpod.REGIMES)
    again = scripted(7)
    assert (eid, truth, runs, bills, log) == again
    polled = scripted(7, extra_polls=True)
    assert polled[1] == truth and polled[2] == runs and polled[3] == bills  # polls change nothing
    other = scripted(8)
    assert other[0] != eid and other[1] != truth


def test_v05_rows_are_a_pure_function_of_time_whatever_the_poll_pattern():
    """Refresh phases, frozen listings, stale draws and cycle phases are keyed by position: two
    simulators of one seed list the same rows at the same instants however often they are polled."""
    name = scenario("prestage_brief_idle", parked_flap="cycle", prestage_s=(150.0, 300.0))

    def sampled(every):
        sim = Sim(name, seed=11)
        eid, _ = sim.create()
        out = {}
        for tick in range(0, 1200):
            if tick % every == 0 or tick % 97 == 0:
                rows = sim.rows(eid)
                if tick % 97 == 0:
                    out[tick] = rows
            if tick == 400:
                sim.submit(eid, 0)
            sim.clock.advance(1.0)
        return out

    assert sampled(1) == sampled(13)


def test_request_log_never_holds_bodies_or_keys():
    sim = Sim()
    eid, body = sim.create()
    sim.client.get_endpoint_raw_env(eid)
    text = json.dumps(sim.fake.request_log)
    assert KEY not in text and body["env"]["BENCH_HANDLER_B64"] not in text and "MODEL_ID" not in text
    assert {entry["status"] for entry in sim.fake.request_log} == {200, 201}


# --------------------------------------------------------------------------- identity (ARCHITECTURE v0.3)


def endpoint_ids_seen(sim, eid, jobs=3, gap_s=60):
    """Every identifier one endpoint shows through the API over a few jobs with gaps between them."""
    ids = defaultdict(set)
    ids["endpoint"].add(eid)
    for seq in range(jobs):
        sim.clock.advance(gap_s)
        job_id, body, _, _ = sim.run_job(eid, seq)
        proc = body["output"]["proc"]
        ids["job"].add(job_id)
        ids["worker"].add(body["workerId"])
        ids["worker"].update(row["id"] for row in sim.client.list_workers(eid)["workers"])
        for key in ("proc_uuid", "boot_id", "gpu_uuid_hash"):
            ids[key].add(proc[key])
    return dict(ids)


def test_ids_derive_from_the_seed_and_the_endpoint_name():
    """Two simulators with one seed, like two `driver simulate` runs into one data folder (each
    starts its FakeClock at the same instant). The driver names every run's endpoint after its run
    id, so no endpoint, job, worker, process, boot or GPU id is shared, and neither simulator
    answers for the other's endpoint."""
    first, second = Sim("default", seed=5), Sim("default", seed=5)
    eid_first, _ = first.create("E2", "schnell")
    eid_second, _ = second.create("E3", "schnell")  # same account and position, another name
    seen_first, seen_second = endpoint_ids_seen(first, eid_first), endpoint_ids_seen(second, eid_second)
    assert set(seen_first) == set(seen_second)
    for kind, values in seen_first.items():
        assert None not in values and values.isdisjoint(seen_second[kind]), kind
    assert second.client.get_endpoint(eid_first) is None and second.client.list_workers(eid_first) is None
    second.clock.advance(second.fake.scenario.bill_delay_s + 900)
    assert second.client.billing_serverless(eid_first, "hour", last_n=4).records == []
    assert second.client.billing_serverless(eid_second, "hour", last_n=4).records  # its own charges

    again = Sim("default", seed=5)  # the same seed and name give the same ids
    eid_again, _ = again.create("E2", "schnell")
    assert eid_again == eid_first and endpoint_ids_seen(again, eid_again) == seen_first
    assert Sim("default", seed=6).create("E2", "schnell")[0] != eid_first

    sim = Sim()  # one name created twice in one simulator still makes two endpoints
    body = sim.body("E2", "schnell")
    made = [json.loads(sim.raw("POST", MGMT + "/serverless", body).body)["id"] for _ in range(2)]
    assert made[0] != made[1] and set(made) <= {row["id"] for row in sim.client.list_endpoints()}


def test_the_seed_decides_what_happens_and_the_name_only_what_it_is_called():
    """The account's k-th endpoint behaves the same for a seed whatever its name and whenever it is
    made: random draws are keyed by position, ids by name."""

    def history(sim):
        eid, _ = sim.create("E3", "schnell")
        t0 = sim.clock.time()
        for k, gap in enumerate((PRESTAGED, 600, 60, 3600)):
            sim.clock.advance(gap)
            for j in range(2):
                sim.run_job(eid, 2 * k + j)
        sim.clock.advance(60)
        truth = [{key: value for key, value in t.items() if key not in ID_FIELDS} for t in sim.fake.truth]
        runs = sim.fake.truth_runs
        shape = [(r["kind"], r["gpu_type"], r["billed_s"], len(r["job_ids"])) for r in runs]
        times = [r[key] - t0 for r in runs for key in ("bill_start", "bill_end")]
        return eid, truth, shape, times

    eid, truth, shape, times = history(Sim("default", seed=7))
    eid_later, truth_later, shape_later, times_later = history(Sim("default", seed=7, start=FakeClock().time() + 3600))
    assert eid_later != eid  # an hour later: another run id, so another name and other ids
    assert truth_later == truth and shape_later == shape
    assert times_later == pytest.approx(times, abs=1e-4)
    assert len({t["regime"] for t in truth}) >= 2  # a history worth comparing


# --------------------------------------------------------------------------- parked rows on excluded types


def test_parked_on_excluded_rows_show_an_excluded_type_and_never_serve_or_bill():
    sim = Sim("parked_on_excluded")
    eid, body = sim.create("E2", "schnell")  # FlashBoot off: every episode starts cold, so a row is chosen
    excluded = set(body["gpu"]["excludedTypes"])
    allowed = bodies.allowed_types(PLAN.gpus["A40"], sim.client.catalog_gpus())
    spend = guards.SpendGuard(5.0, A40_USD_S, allowed_types=allowed, idle_timeout_s=5, clock=sim.clock)
    polls, serving = [], []

    def watch(workers):
        spend.add_worker_poll(workers, 5.0)  # SpendStop("unexpected_gpu") if one ever ran on an excluded type
        polls.append(workers["workers"])

    sim.clock.advance(10)
    watch(sim.client.list_workers(eid))
    for seq in range(6):
        for _ in range(2):
            sim.clock.advance(30)
            watch(sim.client.list_workers(eid))
        result, _, during = sim.wait(eid, sim.submit(eid, seq), poll_workers=True)
        serving.append(result["workerId"])
        for _, workers in during:
            watch(workers)
    parked = {row["id"] for rows in polls for row in rows if row["gpuTypeId"] in excluded}
    assert len(parked) == sim.fake.scenario.extra_listed_workers
    assert {row["gpuTypeId"] for rows in polls for row in rows if row["id"] in parked} == {A6000}
    assert {row["status"] for rows in polls for row in rows if row["id"] in parked} <= PARKED_STATES
    assert parked <= {row["id"] for row in polls[-1]}  # never trimmed from the list
    assert not parked & set(serving)
    assert {t["regime"] for t in sim.fake.truth} == {"COLD_CACHED"}
    runs = sim.fake.truth_runs
    assert len(runs) == 6 and all(r["worker_id"] not in parked and r["gpu_type"] in allowed for r in runs)
    deviations = spend.take_deviations()
    assert {d["kind"] for d in deviations} == {"gpu_outside_allowed"}
    assert sorted(d["worker_id"] for d in deviations) == sorted(parked)  # once per worker

    sim = Sim("parked_on_excluded")  # an L40S endpoint: any of its pool's excluded types
    eid, _ = sim.create("E4", "schnell")
    sim.clock.advance(20)
    rows = sim.client.list_workers(eid)["workers"]
    assert rows and {row["gpuTypeId"] for row in rows} <= set(PLAN.gpus["L40S"].excluded_types)


# --------------------------------------------------------------------------- unpriced excluded types


def test_unpriced_excluded_drops_one_excluded_price_per_pool_and_still_bills_at_list_price():
    sim = Sim("unpriced_excluded")
    rows = sim.client.catalog_gpus()
    by_id = {row["id"]: row for row in rows}
    assert sim.fake.unpriced_types == [A6000, MIG_SLICE]
    assert [row["id"] for row in rows if row["pool"] and row["price"]["serverless"] is None] == [A6000, MIG_SLICE]
    assert by_id[A6000]["price"]["secure"] is not None  # only the serverless price is missing
    for gpu, unpriced, usd_h in (("A40", [A6000], 1.224), ("L40S", [MIG_SLICE], 1.908)):
        pool = bodies.pool_types(PLAN.gpus[gpu], rows)
        rates, missing, worst = costmodel.pool_rates(rows, pool, bodies.allowed_types(PLAN.gpus[gpu], rows))
        assert missing == unpriced and set(rates) == set(pool) - set(unpriced)  # recorded, not refused
        assert worst == pytest.approx(usd_h / 3600.0)
    assert not {A6000, MIG_SLICE} & set(costmodel.load_rates(rows))
    bodies.validate_body(sim.body("E4", "schnell"), PLAN, PRIVATE, catalog=rows)  # exclusions still check out
    assert Sim().fake.unpriced_types == [] and Sim("default").fake.unpriced_types == []

    # The platform still bills its own price if a worker lands on the unpriced type anyway.
    sim = Sim(replace(scenario_by_name("all_cold"), faults=Faults(unpriced_excluded=True, excluded_gpu=True)))
    eid, _ = sim.create_prestaged()
    _, result, _, _ = sim.run_job(eid, 0)
    sim.clock.advance(30)
    (run,) = sim.fake.truth_runs
    assert result["output"]["proc"]["gpu_name"] == run["gpu_type"] == A6000
    assert run["rate_usd_s"] == pytest.approx(1.224 / 3600.0) and run["usd"] > 0


# --------------------------------------------------------------------------- KEPT_ALIVE in truth


def test_truth_says_kept_alive_when_one_worker_run_spans_a_gap_past_the_idle_timeout():
    sim = Sim("no_scale_down")
    eid, _ = sim.create_prestaged()
    _, first, _, _ = sim.run_job(eid, 0)
    end = first["output"]["job"]["end_wall"]
    limit = PLAN.arms["E1"].idle_timeout_s + constants.IDLE_TOLERANCE_S
    for seq, gap in ((1, limit - 0.01), (2, limit + 0.01)):  # either side of the labeller's limit
        sim.clock.advance(end + gap - sim.fake.scenario.pickup_poll_s - sim.clock.time())
        _, body, _, _ = sim.run_job(eid, seq)
        assert body["output"]["job"]["since_prev_job_end_s"] == pytest.approx(gap, abs=1e-6)
        end = body["output"]["job"]["end_wall"]
    assert [t["regime"] for t in sim.fake.truth] == ["COLD_CACHED", "WARM", "KEPT_ALIVE"]

    sim = Sim()  # workers.min 1 never scales down either
    always = sim.body()
    always["workers"]["min"] = 1
    eid = json.loads(sim.raw("POST", MGMT + "/serverless", always).body)["id"]
    sim.clock.advance(120)
    sim.run_job(eid, 0)
    sim.clock.advance(600)
    sim.run_job(eid, 1)
    assert [t["regime"] for t in sim.fake.truth] == ["PRE_STARTED", "KEPT_ALIVE"]
    assert len(sim.fake.truth_runs) == 1


# --------------------------------------------------------------------------- rate-limit headroom


def client_floor(quota):
    """api.RunPodClient's floor for one window: it pauses while r < max(3, ceil(fraction * q))."""
    return max(api.MIN_REMAINING, math.ceil(round(PLAN.global_.management_floor_fraction * quota, 9)))


def test_default_quotas_keep_harness_polling_above_the_clients_floor():
    """At the harness's busiest sustained rate (a worker poll every poll_workers_fast_s) no window
    reaches the client's 20% floor, so in simulations only the storm and burst faults throttle polls."""
    for name, quota, window in Scenario().quotas:
        assert window / PLAN.global_.poll_workers_fast_s <= quota - client_floor(quota), name
    sim = Sim()
    eid, _ = sim.create()
    lowest: dict[str, float] = {}
    for tick in range(720):  # an hour of fast polls, plus a GET a minute
        assert sim.client.list_workers(eid, max_sleep_s=2.0) is not None  # a pause would raise Throttled
        if tick % 12 == 0:
            sim.client.get_endpoint(eid)
        for name, params in sim.client.last_ratelimit.items():
            lowest[name] = min(lowest.get(name, math.inf), params["r"])
        sim.clock.advance(PLAN.global_.poll_workers_fast_s)
    assert set(lowest) == {name for name, _, _ in Scenario().quotas}
    assert all(lowest[name] >= client_floor(quota) for name, quota, _ in Scenario().quotas), lowest


def test_the_clients_floor_engages_on_the_fakes_ratelimit_headers():
    """RateLimit-Policy carries q and RateLimit the remaining r after each answered request, so the
    client holds back exactly when r drops below its floor, and a skippable poll is throttled."""
    quotas = (("minute", 20, 60), ("hour", 1000, 3600), ("day", 10000, 86400))
    sim = Sim(replace(scenario_by_name("all_cold"), quotas=quotas))
    floor = client_floor(20)
    assert floor == 4
    eid, _ = sim.create()
    while sim.client.last_ratelimit["minute"]["r"] > floor:
        sim.client.balance()
    assert sim.client.last_ratelimit["minute"]["r"] == floor  # not below it yet: a poll still goes out
    assert sim.client.list_workers(eid, max_sleep_s=0.0) is not None
    assert sim.client.last_ratelimit["minute"]["r"] == floor - 1
    sent = sim.fake.requests_seen
    with pytest.raises(api.Throttled) as err:
        sim.client.list_workers(eid, max_sleep_s=2.0)
    assert sim.fake.requests_seen == sent  # held back before sending
    assert err.value.wait_s == pytest.approx(sim.client.last_ratelimit["minute"]["t"] + 1.0)
    sim.clock.advance(err.value.wait_s)
    assert sim.client.list_workers(eid, max_sleep_s=2.0) is not None
    assert sim.client.last_ratelimit["minute"]["r"] == 20 - 1  # a fresh minute


# --------------------------------------------------------------------------- every named scenario


def lists_started_without_clock(sc):
    """AD90: container_clock "parked_started" and waiting_start "initializing_started" list rows
    with a startedAt and a null uptimeSeconds (no container clock); no other mode does."""
    return sc.container_clock == "parked_started" or sc.waiting_start == "initializing_started"


def row_problems(rows, t, *, allow_started_only=False, allow_ahead=False):
    """Invariants of one /workers list at platform time t: the documented row keys, a container
    clock never ahead of the poll (except a resumed container's under resume_uptime "carried",
    allow_ahead [AD160]), a whole uptimeSeconds >= 0 only with a startedAt, and a
    startedAt without an uptimeSeconds only where the scenario lists one (allow_started_only),
    never in the future."""
    problems = []
    for row in rows:
        if set(row) - {fake_runpod.NOVEL_FIELD} != constants.WORKER_ROW_KEYS:
            problems.append(f"keys {sorted(row)}")
        uptime, started = row["uptimeSeconds"], row["startedAt"]
        if uptime is not None and not (isinstance(uptime, int) and uptime >= 0):
            problems.append(f"uptimeSeconds {uptime!r}")
        if started is not None and iso(started) is None:
            problems.append(f"startedAt {started!r}")
        if uptime is not None and started is None:
            problems.append("an uptimeSeconds without a startedAt")
        if started is not None and uptime is None:
            if not allow_started_only:
                problems.append("a startedAt without an uptimeSeconds")
            elif iso(started) is not None and iso(started) > t + 1e-3:
                problems.append(f"startedAt {iso(started) - t:.3f} s ahead")
        clock = ct(row)
        if clock is not None and clock > t + 1e-3 and not allow_ahead:
            problems.append(f"container time {clock - t:.3f} s ahead")
    return problems


@pytest.mark.parametrize("name", fake_runpod.scenario_names())
def test_every_named_scenario_runs_a_schedule_with_sound_rows_bills_and_truth(name):
    """Each named scenario through a short E1-like schedule (pre-stage wait, episodes after 60 s
    and 600 s gaps, max 0, drain, DELETE retried as teardown would, bills 2 h later), spoken to with
    raw requests so faults show as answers: no crash, sound rows at every poll, every worker run
    closed after the DELETE, and bills that add up."""
    sim = Sim(name, clock=FakeClock())
    eid = json.loads(sim.raw("POST", MGMT + "/serverless", sim.body()).body).get("id") if name != "create_timeout" \
        else None
    if eid is None:  # the create's answer is lost: find the endpoint the way the driver would
        with pytest.raises(api.TransportTimeout):
            sim.raw("POST", MGMT + "/serverless", sim.body())
        eid = next(r["id"] for r in json.loads(sim.raw("GET", MGMT + "/serverless").body)["endpoints"]
                   if r["name"].startswith("s2zb-"))
    problems: list[str] = []
    allow_started_only = lists_started_without_clock(sim.fake.scenario)

    def poll():
        answer = sim.raw("GET", f"{MGMT}/serverless/{eid}/workers")
        if answer.status == 200:
            body = json.loads(answer.body)
            problems.extend(row_problems(body["workers"], sim.fake.platform_time(),
                                         allow_started_only=allow_started_only,
                                         allow_ahead=sim.fake.scenario.resume_uptime == "carried"))
            assert body["summary"]["total"] == len(body["workers"])

    def wait(seconds, every):
        end = sim.clock.time() + seconds
        while sim.clock.time() < end:
            poll()
            sim.clock.advance(min(every, end - sim.clock.time()))

    wait(PRESTAGED, 30.0)
    seq = 0
    for gap in (60.0, 600.0):
        for _ in range(2):
            try:
                answer = sim.raw("POST", f"{JOBS}/{eid}/run", {"input": sim.job_input(seq), "policy": POLICY})
                job_id = json.loads(answer.body)["id"]
            except api.TransportTimeout:  # run_timeout: queued, answer lost
                job_id = sim.fake.truth[-1]["job_id"]
            submit = sim.clock.time()
            seq += 1
            while True:
                status = sim.raw("GET", f"{JOBS}/{eid}/status/{job_id}")
                state = json.loads(status.body).get("status") if status.status == 200 else None
                if status.status == 404 or state in TERMINAL:
                    break
                if sim.clock.time() - submit > PLAN.global_.capacity_censor_s:
                    sim.raw("POST", f"{JOBS}/{eid}/cancel/{job_id}")  # the capacity censor
                    if sim.clock.time() - submit > PLAN.global_.capacity_censor_s + 1200:
                        break  # cancel_ignored with a hung job: teardown's DELETE ends it
                if int(sim.clock.time()) % 5 == 0:
                    poll()
                sim.clock.advance(2.0)
        wait(gap, 20.0)
    sim.raw("PATCH", f"{MGMT}/serverless/{eid}", {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})
    wait(130.0, 5.0)
    for _ in range(8):  # teardown's DELETE attempts, then teardown --run's
        answer = sim.raw("DELETE", f"{MGMT}/serverless/{eid}")
        if answer.status in (204, 404):
            break
        wait(30.0, 30.0)
    assert sim.raw("GET", f"{MGMT}/serverless/{eid}").status in (404, 429, 503)
    sim.clock.advance(max(2 * 3600.0, sim.fake.scenario.bill_delay_s) + 900)
    assert problems == [], problems[:5]
    runs = sim.fake.truth_runs
    assert all(r["bill_end"] is not None and r["billed_s"] >= 0 and r["kind"] in fake_runpod.RUN_KINDS for r in runs)
    assert {t["regime"] for t in sim.fake.truth} <= set(fake_runpod.REGIMES) | {None}
    for _ in range(40):  # reads may meet the outage faults; the totals are checked once one succeeds
        answer = sim.raw("GET", f"{MGMT}/billing/serverless?bucketSize=hour&serverlessId={eid}&lastN=6")
        if answer.status == 200:
            break
        sim.clock.advance(60.0)
    body = json.loads(answer.body)
    gpu = math.fsum(r["gpuAmount"] for r in body["records"])
    if sim.fake.scenario.empty_bill_after_delete:
        assert body["records"] == []
    else:
        assert gpu == pytest.approx(math.fsum(r["usd"] for r in runs), abs=1e-9)
    for key in ("totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount"):
        assert body["metadata"]["totals"][key] == pytest.approx(math.fsum(r[key] for r in body["records"]))


# --------------------------------------------------------------------------- the rows through workerstate


@dataclass
class Observed:
    """One scripted run read through workerstate: usable views (with confirmed-awake ids after
    recording each), job windows (submit, terminal seen) and the client time the run ended."""

    views: list[tuple[workerstate.PollView, dict[str, float]]]
    jobs: list[tuple[float, float]]
    created: float


def observe(name, gaps, *, seed=0, warm=1, arm="E1", poll_seed=1, tail_s=200.0):
    """The driver's cadence (PROTOCOL 5.5): a worker poll every 5 s within 120 s of a submit (and of
    the creation), every U(20, 40) s otherwise (seeded); each episode waits its gap after the
    previous episode's last job, then runs a start and `warm` warm jobs. Every usable poll goes
    through workerstate.view with a ClockHistory and into an AwakeFlags."""
    sim = Sim(name, seed=seed)
    eid, _ = sim.create(arm, "schnell")
    rng = random.Random(poll_seed)
    history, flags = workerstate.ClockHistory(), workerstate.AwakeFlags()
    views, jobs = [], []
    state = {"next_poll": sim.clock.time(), "fast_until": sim.clock.time() + 120.0}

    def poll_if_due():
        now = sim.clock.time()
        if now + 1e-9 < state["next_poll"]:
            return
        rows = sim.client.list_workers(eid)["workers"]
        pv = workerstate.view(rows, now, workers_max=1, bill_initializing=True, history=history)
        if pv.usable:
            history.record(pv.t, pv.rows)
            flags.record(pv)
            views.append((pv, flags.confirmed_ids()))
        fast = now < state["fast_until"]
        state["next_poll"] = now + (5.0 if fast else rng.uniform(20.0, 40.0))

    def wait_until(t):
        while sim.clock.time() < t - 1e-9:
            poll_if_due()
            sim.clock.advance(min(1.0, t - sim.clock.time()))

    last_end = sim.clock.time()
    seq = 0
    for gap in gaps:
        wait_until(last_end + gap)
        for _ in range(1 + warm):
            submit = sim.clock.time()
            state["fast_until"] = submit + 120.0
            job_id = sim.submit(eid, seq)
            seq += 1
            while True:
                poll_if_due()
                body = sim.client.status(eid, job_id)
                if body is None or body["status"] in TERMINAL:
                    break
                sim.clock.advance(1.0)
            last_end = sim.clock.time()
            jobs.append((submit, last_end))
    wait_until(last_end + tail_s)
    return Observed(views, jobs, sim.t0)


def outside_jobs(obs, margin_s=constants.ADVANCE_WINDOW_S + IDLE_S + 1.0):
    """Usable views with no job open, at least margin_s after the previous job ended."""
    out = []
    for pv, confirmed in obs.views:
        if any(submit <= pv.t <= end + margin_s for submit, end in obs.jobs):
            continue
        out.append((pv, confirmed))
    return out


@pytest.mark.parametrize("name", ["default", "all_cold", "flashboot_resumes", "prestage_clock", "uptime_lag_60",
                                  "capacity_cycle"])
def test_no_row_is_ever_confirmed_awake_between_jobs_under_the_stock_rows(name):
    """AD7/AD30/AD35: a stopped container's row is listed THROTTLED (never awake), parked rows
    show no clock, and pre-staging rows are INITIALIZING, so between jobs no row is ever confirmed
    awake: the scale-down rule cannot fire in these scenarios."""
    obs = observe(name, (PRESTAGED, 60, 600), seed=3)
    between = outside_jobs(obs)
    assert len(between) > 30
    assert [pv.t for pv, confirmed in between if confirmed] == []


@pytest.mark.parametrize("name", ["capacity_cycle_parked_started", "censored_cycle_parked_started"])
def test_parked_started_variants_present_their_case_at_the_driver_cadence(name):
    """AD90 through workerstate at the driver's cadence: a row listed without a container clock (the
    parked rows, the waiting start) is never possibly billing and never awake, so nothing is
    confirmed awake between jobs; while the start waits, its INITIALIZING turns and the parked
    rows' are initializing_started candidates, the case AD40's 4-poll rule and AD41's stretch rule
    face. The sweep reports what the rules make of it; the rows here only present the case."""
    obs = observe(name, (PRESTAGED,), warm=1, seed=1, poll_seed=1, tail_s=60.0)
    clockless = 0
    for pv, _ in obs.views:
        for row in pv.rows:
            if ct(row) is None:
                clockless += 1
                assert row["id"] not in pv.billing_ids and row["id"] not in pv.awake_ids
                assert row["startedAt"] is None or started_only(row)
    assert clockless > 100
    start_submit, start_done = obs.jobs[0]
    candidates = [pv for pv, _ in obs.views if start_submit < pv.t < start_done and pv.initializing_started_ids]
    assert len(candidates) >= 3
    assert [pv.t for pv, confirmed in outside_jobs(obs) if confirmed] == []


def test_prestage_brief_idle_is_awake_for_seconds_but_never_confirmed_before_the_first_job():
    """AD35: the 3-10 s IDLE end of pre-staging shows an advancing clock (awake at those polls),
    but a pair needs ADVANCE_WINDOW_S, so nothing is confirmed before the first job."""
    for seed in range(3):
        obs = observe("prestage_brief_idle", (PRESTAGED,), seed=seed, warm=0, poll_seed=seed)
        before = [(pv, confirmed) for pv, confirmed in obs.views if pv.t < obs.jobs[0][0]]
        assert before and all(not confirmed for _, confirmed in before)
        frozen = [row for pv, _ in before for row in pv.rows
                  if row["status"] == "THROTTLED" and row["startedAt"]]
        assert frozen  # the end-of-pre-staging stop was seen with its frozen clock


def test_kept_alive_idle_clock_is_confirmed_awake_within_its_keep_alive():
    """AD35/AD68: kept_alive_idle_clock (keep_alive_extra_s=900, keep_alive_clock=True) keeps the
    serving worker listed IDLE with a refreshing clock, so it is confirmed awake well within the
    threshold + ADVANCE_WINDOW_S + two poll intervals that the Sweep asserts."""
    obs = observe("kept_alive_idle_clock", (PRESTAGED, 600), warm=0, tail_s=10.0)
    first_end = obs.jobs[0][1]
    confirmed = [pv.t for pv, ids in obs.views if ids and first_end + IDLE_S < pv.t < obs.jobs[1][0]]
    threshold = first_end + IDLE_S + constants.IDLE_TOLERANCE_S + PLAN.global_.scale_down_stop_s
    assert confirmed and min(confirmed) < first_end + IDLE_S + constants.ADVANCE_WINDOW_S + 2 * 40.0 + 1.0
    assert any(t > threshold for t in confirmed)


def test_crash_throttled_10_never_confirms_an_awake_pair_while_its_start_waits():
    """AD69: boots of about 12 s listed RUNNING, THROTTLED between them, so no two usable polls
    40 s apart are both awake with nothing in between: the pickup-stall clock never starts."""
    for poll_seed in range(3):
        sim = Sim("crash_throttled_10")
        eid, _ = sim.create_prestaged()
        sim.submit(eid, 0)
        rng = random.Random(poll_seed)
        history, flags = workerstate.ClockHistory(), workerstate.AwakeFlags()
        t_end = sim.clock.time() + 1500.0
        fast_until = sim.clock.time() + 120.0
        awake_seen = False
        while sim.clock.time() < t_end:
            pv = workerstate.view(sim.rows(eid), sim.clock.time(), workers_max=1, bill_initializing=True,
                                  history=history)
            history.record(pv.t, pv.rows)
            flags.record(pv)
            awake_seen = awake_seen or bool(pv.awake_ids)
            assert flags.confirmed_ids() == {}, poll_seed
            sim.clock.advance(5.0 if sim.clock.time() < fast_until else rng.uniform(20.0, 40.0))
        assert awake_seen  # the boots are awake, only never for a confirmed pair


def test_frozen_throttled_rows_are_possibly_billing_while_up_but_never_awake():
    """AD35: the stopped worker's THROTTLED row with its frozen clock counts for the spend bound
    while its clock is up, and the stop rules never call it awake."""
    sim = Sim()
    eid, _ = sim.create_prestaged()
    _, body, _, _ = sim.run_job(eid, 0)
    serving = body["workerId"]
    history = workerstate.ClockHistory()
    billing, awake = [], []
    for t, rows in sim.poll(eid, 60, step=2.0):
        pv = workerstate.view(rows, t, workers_max=1, bill_initializing=True, history=history)
        history.record(pv.t, pv.rows)
        row = row_in(rows, serving)
        if row["status"] == "THROTTLED" and row["startedAt"]:
            billing.append(serving in pv.billing_ids)
            awake.append(serving in pv.awake_ids)
    assert billing and any(billing) and not any(awake)


# --------------------------------------------------------------------------- driver simulate against the fake


@dataclass
class Simulated:
    """One `driver simulate` invocation: exit code, console text, data folder and the fakes it made."""

    code: int
    out: str
    data: Path
    fakes: list[Any]

    def events(self) -> dict[str, list[dict[str, Any]]]:
        raw = self.data / "raw"
        return {d.name: list(read_jsonl(d / "events.jsonl")) for d in sorted(raw.iterdir())
                if (d / "events.jsonl").is_file()}


def simulate(data, arm, *, scenario=None, model=None, seed=0):
    """`python -m s2zbench.driver simulate ...` through driver.main: offline, on FakeClock, in the
    given temporary data folder, with a FakeRunPod subclass that records itself so truth is reachable.

    These tests need the driver's v0.5 run sequence (multi-arm simulate, the pre-stage wait, the
    v0.5 approval documents). Until it lands they skip, naming the reason; its marker is a v0.5
    driver helper ARCHITECTURE names, slow_poll_seed [AD61, AD80]."""
    if not callable(getattr(driver, "slow_poll_seed", None)):
        pytest.skip("the driver's v0.5 run sequence (marker: driver.slow_poll_seed) has not landed")
    made = []

    class Recording(FakeRunPod):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    model = model or ("schnell" if arm == "E1" else None)  # one E1 run: E1 also lists krea [AD163]
    argv = ["--data-dir", str(data), "simulate", "--arm", arm, "--seed", str(seed)]
    argv += ["--model", model] if model else []
    argv += ["--scenario", scenario] if scenario else []
    out = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fake_runpod, "FakeRunPod", Recording)
        code = driver.main(argv, driver.Runtime(root=ROOT, out=out, err=out, install_signals=False))
    return Simulated(code, out.getvalue(), data, made)


def labels_against_truth(sim):
    """(job_seq, label, true regime) for every job of every run, with costmodel's one idle rule."""
    truth = {t["job_id"]: t["regime"] for fake in sim.fakes for t in fake.truth}
    pairs = []
    for events in sim.events().values():
        for label in labeller.label_jobs(events, costmodel.idle_timeout_from_events(events)):
            pairs.append((label.job_seq, label.label, truth[label.job_id]))
    return pairs


def test_one_multi_arm_simulation_gives_each_run_its_own_ids_and_bills(tmp_path):
    """v0.5 `simulate --arm E1,E2 --model schnell`: one FakeRunPod for both runs, so the second
    run takes the next positions (no shared draws) and its endpoint gets its own name and ids; each
    run's ledger bill is exactly what the simulator charged that run's endpoint."""
    sim = simulate(tmp_path / "sim", "E1,E2", model="schnell")
    assert sim.code == driver.EXIT_OK, sim.out
    (fake,) = sim.fakes  # one simulator for the whole call
    by_run = sim.events()
    assert sorted(run_id.split("-")[0] for run_id in by_run) == ["e1", "e2"]
    ids = {}
    for run_id, events in by_run.items():
        mine = ids[run_id[:2]] = defaultdict(set)
        for e in events:
            if e["type"] == "endpoint_created":
                mine["endpoint"].add(e["endpoint_id"])
            elif e["type"] == "submit":
                mine["job"].add(e["job_id"])
            elif e["type"] == "workers":
                mine["worker"].update(row["id"] for row in e["workers"] or [])
    jobs_by_endpoint = defaultdict(set)
    for t in fake.truth:
        jobs_by_endpoint[t["endpoint_id"]].add(t["proc_uuid"])
    for key in ("e1", "e2"):
        (eid,) = ids[key]["endpoint"]
        ids[key]["proc_uuid"] = jobs_by_endpoint[eid] - {None}
    for kind in ("endpoint", "job", "worker", "proc_uuid"):
        assert ids["e1"][kind] and ids["e2"][kind] and ids["e1"][kind].isdisjoint(ids["e2"][kind]), kind
    ledger = {r["run_id"][:2]: r for r in guards.Ledger.load(sim.data / "state" / "ledger.json").runs}
    for key in ("e1", "e2"):
        (eid,) = ids[key]["endpoint"]
        charged = sum(r["usd"] for r in fake.truth_runs if r["endpoint_id"] == eid)
        record = ledger[key]
        billed = record["bill"]["gpu_usd"] if isinstance(record.get("bill"), dict) else record.get("billed_usd")
        assert billed == pytest.approx(charged, abs=1e-9)


def test_simulate_parked_on_excluded_completes_and_logs_each_parked_row_once(tmp_path):
    sim = simulate(tmp_path / "sim", "E1", scenario="parked_on_excluded")
    assert sim.code == driver.EXIT_OK, sim.out
    (events,) = sim.events().values()
    excluded = set(PLAN.gpus["A40"].excluded_types)
    rows = [row for e in events if e["type"] == "workers" for row in e["workers"] or []]
    parked = {row["id"] for row in rows if row["gpuTypeId"] in excluded}
    assert len(parked) == scenario_by_name("parked_on_excluded").extra_listed_workers
    assert {row["status"] for row in rows if row["id"] in parked} <= PARKED_STATES
    logged = [e for e in events if e["type"] == "deviation" and e["kind"] == "gpu_outside_allowed"]
    assert sorted(e["worker_id"] for e in logged) == sorted(parked)
    assert [e for e in events if e["type"] == "stop"] == []
    pairs = labels_against_truth(sim)
    assert pairs and all(label == regime for _, label, regime in pairs)


def test_simulate_no_scale_down_kept_alive_starts_agree_with_the_labeller(tmp_path):
    sim = simulate(tmp_path / "sim", "E1", scenario="no_scale_down")
    (events,) = sim.events().values()
    submits = [e for e in events if e["type"] == "submit"]
    later_starts = [e["job_seq"] for e in submits if e["role"] == "start" and e["episode"] >= 1]
    pairs = labels_against_truth(sim)
    stop = [e for e in events if e["type"] == "stop"]
    # The kept-alive worker is RUNNING with its clock, so a gap longer than the scale-down threshold
    # (E1's 600 s gap) stops the run with no_scale_down; the 60 s gaps' starts are KEPT_ALIVE.
    assert [e["reason"] for e in stop] in ([], ["no_scale_down"]), sim.out
    assert later_starts and [(seq, label, regime) for seq, label, regime in pairs if label != regime] == []
    kept = [seq for seq, label, _ in pairs if label == labeller.KEPT_ALIVE]
    assert kept and set(kept) <= set(later_starts)


def test_simulate_unpriced_excluded_records_the_unpriced_type_and_completes(tmp_path):
    sim = simulate(tmp_path / "sim", "E1", scenario="unpriced_excluded")
    assert sim.code == driver.EXIT_OK, sim.out
    (events,) = sim.events().values()
    start = events[0]
    assert start["type"] == "run_start" and start["unpriced_types"] == [A6000]
    assert set(start["rates"]) == {"NVIDIA A40"} and start["worst_rate_usd_s"] == pytest.approx(A40_USD_S)
    assert "unpriced_excluded_type" in {e["kind"] for e in events if e["type"] == "deviation"}


def test_record_fields_are_documented():
    """The dataclasses tests read stay what ARCHITECTURE names (a guard against silent renames)."""
    assert {f.name for f in fields(Scenario)} >= {
        "container_clock", "uptime_refresh_s", "uptime_stale_s", "prestage_s", "prestage_clock",
        "prestage_end_idle_s", "prestage_billed", "stuck_initializing", "parked_flap", "keep_alive_extra_s",
        "keep_alive_clock", "pull_billed", "pull_clock", "boot_status", "no_scale_down_status",
        "no_scale_down_clock", "crash_status", "crash_flap", "crash_after_s", "crash_backoff_s",
        "status_fallback", "date_offset_s", "catalog_pagination", "unknown_worker_status", "novel_fields",
        "prejob_snapshot_restore", "keep_refresh_worker", "disk_usd_per_s", "cpu_usd_per_s", "fee_usd_per_run",
        "idle_disk_usd_per_s", "empty_bill_after_delete", "bill_delay_s", "latency_s", "clock_events", "capacity_s",
        "c_new", "waiting_start", "stop_listing", "resume_uptime"}
    # AD90's values, by the names ARCHITECTURE's Scenario table gives them
    assert fake_runpod.CONTAINER_CLOCKS == ("real", "absent", "parked", "parked_started", "v04")
    assert fake_runpod.WAITING_STARTS == ("throttled", "initializing_started")
    assert fake_runpod.PARKED_FLAPS == ("random", "cycle", "cycle_in_step", "idle")
    assert fake_runpod.STOP_LISTINGS == ("throttled", "parked") and fake_runpod.RESUME_UPTIMES == ("reset", "carried")
    assert {f.name for f in fields(Faults)} >= {
        "run_timeout", "cancel_ignored", "hung_job", "patch_error", "patch_error_applied", "delete_error",
        "delete_error_count", "delete_error_applied", "mixed_outage", "create_timeout", "storm_429", "burst_5xx",
        "cuda_fault_job", "startup_failure", "refusal", "crash_loop", "excluded_gpu", "no_scale_down",
        "slow_drain_s", "ttl_expiry_s", "parked_on_excluded", "unpriced_excluded"}
    assert fake_runpod.RUN_KINDS == ("new_process", "resumed", "crash", "prestage")

"""End-to-end tests (v0.5): the real CLI (`driver.main([... "simulate" ...])`) against tests/fake_runpod.py.

Why this file exists: every module has unit tests built on its own hand-made fixtures, and those
cannot notice two modules disagreeing. Here the whole pipeline runs the way the owner will run it
(the offline gates, preflight, create, verify, E0's hold or the episodes, teardown, `teardown
--run`, a bills read 2 h after each run's last confirmed deletion, bills at +24 h, reconcile,
report) over clock.FakeClock, and the outputs are checked against ARCHITECTURE v0.5 and against
the simulator's ground truth (`fake.truth`, `fake.truth_runs` and the scenario's hidden billing
constants):

- the owner's rehearsal: one `simulate --arm E0,E1,E2,E3,E4` call into one folder (one FakeRunPod,
  one FakeClock), whose runs feed many small checks: the v0.5 events table, deletion proofs,
  ledger and bills, labels against truth, numbers.json (E0 left out, E1 only in the Pilot
  section), the confirmatory C1 (scope all: E2-E4 only, evaluable once every run is settled) and
  C2, and the public export;
- spend: for every named scenario on E1, the final bound (the spend event with final: true) is at
  or above the simulated GPU bill, except the residual scenarios of PROTOCOL 6, whose margins are
  only reported, and the two scenarios asserted per long gap [AD64];
- stop rules (v0.5): pickup_stall, no_scale_down on a row confirmed awake [AD35], censored_twice,
  throttled, the spend cap, admit_denied, fatal_failure, unexpected_gpu, no stop before the first
  job in the stock and pre-staging scenarios [AD7, AD30, AD35], and the cycle checks [AD61];
- the preview gate and the stop-everything markers inside one simulate call [AD16, AD17, AD56]: a
  run whose earlier run's bill read does not count, or that meets a marker, is refused and
  recorded, never failed;
- labels agree with truth except in the documented cases, each checked from the events rather
  than taken from the labeller;
- the keyed `run` and `teardown` commands run from a temporary repository root (they accept only
  the pinned files and the root's own data folder [H2, L4]) against a FakeRunPod, with the
  process facts, the Keychain runner, the confirmation and the notifier injected.

The fourth addendum's checks: the leave-one-endpoint-out influence covers every endpoint in scope
and every C1 verdict [AD94], and the report's per-endpoint lists follow the order rule [AD95]; the
five no-clock kept-alive scenarios are documented label exceptions, each checked from the events
[AD88]; the parked_started cycle variants report their figures, never asserted [AD90]; a backward
wall step in E0's bill read leaves the preview gate open [AD104]; every output the handler builds
(a refusal, a bare handler_bug, a not_ready answer) stops the run by its failure type [AD87]; and a
keyed E3 run whose kept-alive worker is listed THROTTLED with an advancing clock prints its
throttled_advancing entries in the closing summary [AD84].

Every simulation uses the seed SEED. The assertions are meant to hold at any seed; the integrator's
scratch sweep runs the same checks at seeds 0-2 over every scenario and every arm.

No network, no Keychain, never the real data/ folder. Every identifier is a placeholder from
tests/fixtures/sim_private.toml or an obvious stand-in.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import io
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import types
import zipimport
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from s2zbench import analysis, api, bodies, config, constants, costmodel, driver, gates, guards, labeller
from s2zbench import payload, reconcile, sanitize, workerstate
from s2zbench.clock import FakeClock
from s2zbench.jsonl import before_marker, read_jsonl
from tests import fake_runpod
from tests.fake_runpod import Faults, Scenario

REPO = Path(__file__).resolve().parents[1]
PLAN_PATH = REPO / "config" / "plan.toml"
SIM_PRIVATE = REPO / "tests" / "fixtures" / "sim_private.toml"
PLAN = config.load_plan(PLAN_PATH)
PRIVATE = config.load_private(SIM_PRIVATE, PLAN)
G = PLAN.global_

# The simulator's seed for every simulation in this file.
SEED = 0
# A simulation runs on FakeClock and takes seconds (the five-arm rehearsal under a minute); one that
# has not returned after this much real time is treated as hung (nothing may ever hang).
WALL_LIMIT_S = 300.0
PLACEHOLDER_KEY = "SIMULATED-KEY-not-a-real-runpod-key-0000"
PROTECTED_ID = PRIVATE.accounts["acct1"].production_endpoint_ids[0]  # a deny-listed placeholder id
ALL_ARMS = ("E0", "E1", "E2", "E3", "E4")
JOB_ARMS = ("E1", "E2", "E3", "E4")

# ARCHITECTURE v0.5, "Events": the documented fields of every event and of each type (extra fields
# are allowed: a deviation may carry worker_id, endpoint_id, episode, body_type and field; a stop
# with reason `marker` carries markers).
COMMON_FIELDS = ("type", "t_wall", "t_mono", "run_id", "seq")
EVENT_FIELDS: dict[str, tuple[str, ...]] = {
    "run_start": ("arm", "model", "account_label", "plan_sha256", "protocol_sha256", "handler_sha256",
                  "approval_token", "token_attempt", "driver_version", "simulate", "rates", "unpriced_types",
                  "rates_sha256", "allowed_types", "worst_rate_usd_s", "settings", "bounds", "caps",
                  "projected_worst_usd", "expected_usd", "code_sha256", "code_files", "commit", "freeze",
                  "clock_offset_s", "interpreter", "globals", "rule_constants", "workers_max", "gates_skipped",
                  "protocol_confirmatory_sha256", "slow_poll_seed", "cannot_run", "confirmation", "standing_sha256"),
    "create_pending": ("name", "body_sha256"),
    "endpoint_created": ("endpoint_id", "name", "body_sha256", "resolved_by", "response", "response_form"),
    "create_unknown": ("name", "resolution", "detail"),
    "endpoint_verified": ("endpoint_id", "ok", "problems", "cmd_ok", "env_keys", "payload_ok", "image_ok",
                          "flashboot", "workers", "gpu", "scaling_ok", "type_ok", "registry_ok"),
    "gap": ("episode", "target_s", "actual_s", "scheduled_from_wall", "end_source", "seen_lag_s", "host_sleep_s",
            "clock_step_s", "within_tolerance", "first_start"),
    "submit_intent": ("job_seq", "episode", "role", "attempt", "submit_wall", "policy"),
    "submit_refused": ("job_seq", "episode", "attempt", "http_status"),
    "submit": ("job_seq", "episode", "role", "gap_target_s", "prompt_idx", "seed", "job_id", "submit_wall", "t_ans",
               "attempts", "policy"),
    "status": ("job_id", "http_status", "body", "api_404"),
    "job_done": ("job_seq", "job_id", "status", "delay_ms", "exec_ms", "worker_id", "output", "failure", "error",
                 "client_terminal_wall", "censored", "fate", "pickup_seen"),
    "workers": ("endpoint_id", "http_status", "summary", "workers", "phase", "t_recv", "status_unreliable",
                "n_running"),
    "spend": ("observed_usd", "job_usd", "worker_usd", "open_usd", "rounding_usd", "cap_usd", "basis", "exposure_usd",
              "credit_s", "pending_credit_s", "drain_reserve_usd", "reserve_left_usd", "steady_idle_usd",
              "unknown_fate", "polls", "failed_polls", "unreliable_polls", "over_max_polls", "final"),
    "throttled": ("path", "wait_s", "action"),
    "deviation": ("kind", "detail"),
    "marker": ("marker_id", "reason", "account_label", "detail"),
    "stop": ("reason", "detail"),
    "teardown": ("endpoint_id", "steps", "deleted", "vanished", "proof", "drain_s", "attempts",
                 "event_write_failures"),
    "endpoint_deleted": ("endpoint_id", "deleted_wall", "proof"),
    "recovery_start": ("command", "accept_vanished", "accept_identity", "state_status", "ledger_status"),
    "run_end": ("status", "stop_reason", "teardown_ok", "clock_offset_s", "fingerprints", "worker_statuses",
                "status_unreliable_polls", "event_write_failures"),
}
# ARCHITECTURE v0.5 "Stop reasons" and "All deviation kinds (v0.5)", restated from the document.
STOP_REASONS = ("spend_cap", "admit_denied", "balance_drop", "consecutive_failures", "fatal_failure", "unhealthy",
                "censored_twice", "throttled", "unexpected_gpu", "no_scale_down", "verify_failed", "create_unknown",
                "signal", "error", "pickup_stall", "status_lost", "cancel_failed", "handler_mismatch", "marker")
DEVIATION_KINDS = ("host_sleep", "gap_tolerance", "relist_failed", "balance_unavailable", "cancel_failed",
                   "teardown_refused", "teardown_error", "teardown_incomplete", "gpu_outside_allowed",
                   "gpu_unreported", "cuda_fault_pause", "unpriced_excluded_type", "status_unreliable",
                   "billing_rows_over_max", "shape_novelty", "clock_step", "clock_offset", "vanished",
                   "vanished_accepted", "reopened_deleted", "deleted_unconfirmed", "patch_refused", "account_mismatch",
                   "own_name_leftover", "production_changed", "refresh_worker", "marker_acked", "torn_tail",
                   "bill_waived", "freeze_moved")
MARKER_REASONS = ("hour_bucket_alarm", "balance_drop", "production_changed", "teardown_incomplete",
                  "bound_check_failed", "bill_below_floor")
# ARCHITECTURE "simulate": the gates simulate skips, named in run_start.gates_skipped (the preview
# gate is not one of them [AD56]).
SIMULATE_GATES_SKIPPED = ["arm_gate", "data_dir", "freeze", "pins", "provenance"]
RULE_CONSTANT_KEYS = {"uptime_lag_s", "start_allowance_s", "steady_idle_s", "pickup_stall_extra_s", "status_lost_s",
                      "max_poll_gap_s", "idle_tolerance_s", "clock_slack_s", "cold_pull_initializing_s",
                      "advance_window_s", "cold_pull_min_polls", "initializing_stretch_s"}
FINGERPRINT_BODIES = {"status", "workers", "worker_row", "workers_summary"}
RESPONSE_FORMS = ("object", "list_row")
CREATE_RESOLUTIONS = ("adopted", "absent", "ambiguous", "unresolved")
FATES = ("known", "lost", "unknown")
PROOFS = ("delete_404_relist", "vanished_accepted")
END_SOURCES = ("platform", "seen", "verified")
SPEND_FIGURES = ("observed_usd", "job_usd", "worker_usd", "open_usd", "rounding_usd", "credit_s", "pending_credit_s",
                 "drain_reserve_usd", "reserve_left_usd", "steady_idle_usd")
SPEND_COUNTERS = ("polls", "failed_polls", "unreliable_polls", "over_max_polls")
WORKER_ROW_FIELDS = {"id", "status", "gpuTypeId", "dataCenterId", "startedAt", "uptimeSeconds", "isStale", "version"}
BOUNDS_FIELDS = {"start_max_s", "run_max_s", "expected_start_s", "expected_run_s", "noop_max_s", "margin"}
CAPS_FIELDS = {"arm_cap_usd", "arm_remaining_usd", "global_remaining_usd", "cap_usd"}
STEP_FIELDS = {"step", "http_status", "ok", "t_wall"}
# What `teardown --run`, `bills` and `ack` may append after a run's first recovery_start (ARCHITECTURE
# "Readers"): never a spend, submit or job event of the run loop.
AFTER_RECOVERY_TYPES = {"recovery_start", "deviation", "workers", "teardown", "endpoint_deleted", "marker", "run_end",
                        "create_unknown", "endpoint_created", "throttled"}
# AD61/AD81: slow worker polls are drawn from U(slow - jitter, slow + jitter): at most 40 s apart.
SLOW_POLL_MAX_S = G.poll_workers_slow_s + G.poll_workers_slow_jitter_s
SLOW_POLL_MIN_S = G.poll_workers_slow_s - G.poll_workers_slow_jitter_s

# PROTOCOL 6 "Residual risks" and ARCHITECTURE "Sweep": the scenarios whose margins are reported,
# not asserted, and the two asserted per long gap [AD11, AD64].
RESIDUAL = ("crash_throttled_no_clock", "keep_alive_idle_no_clock", "c_new_high", "teardown_unfinished",
            "no_scale_down_throttled_no_clock", "prestage_billed_no_clock",
            # AD159: a worker that showed its clock, then bills on while listed IDLE without one, is listed
            # exactly like a scaled-down worker (E1), so only its bill can tell.
            "keep_alive_idle_no_clock_300", "no_scale_down_idle_no_clock")
PER_LONG_GAP = ("keep_alive_idle_absent_300", "no_scale_down_idle_absent")
# AD159, AD160: the rows of the first E1 run, and its resumed clock with the October probe's stop.
PILOT_ROWS = ("pilot_rows", "pilot_rows_cold", "resume_uptime_carried")
NEW, RESUMED = costmodel.NEW_PROCESS, costmodel.RESUMED
START_KINDS = (NEW, RESUMED)
HIDDEN_TOL_S = 0.5  # a fitted constant identified from enough sessions recovers the hidden one this well

# Label against truth: the documented cases where a label differs from truth by design.
NEVER_PICKED_UP = "never picked up"  # no worker took the job (truth regime None): UNLABELLED no_pickup
NO_JOB_FACTS = "no in-worker facts"  # no output.proc, and no failure or error with a proc_uuid
NO_NEGATIVE_EVIDENCE = "no negative evidence for rules 5-7"  # PROTOCOL 3.6, new processes
SCALE_DOWN_UNOBSERVED = constants.SCALE_DOWN_UNOBSERVED  # the window polls decide neither rule 2 nor 3
STATUS_UNRELIABLE = constants.STATUS_UNRELIABLE  # the rule's window held a status-unreliable poll [M2]
KEPT_ALIVE_READ_AS_RESUMED = "kept alive, read as scaled down"  # window_decision steps 1-2 [AD3, AD36]
PULL_UNDER_SAMPLED = "a pull seen in fewer than COLD_PULL_MIN_POLLS polls"  # COLD_CACHED by design [AD40]
REFUSAL_START = "a refusal start"  # UNLABELLED by design: a refusing process records no identity
NEGATIVE_EVIDENCE_REGIMES = (labeller.COLD_PULL, labeller.UNHEALTHY_RESTART, labeller.COLD_CACHED)
SAME_PROCESS_REGIMES = (labeller.KEPT_ALIVE, labeller.RESUMED)
# The scenarios where a kept-alive worker is read as scaled down by design: its row is listed
# THROTTLED with a clock [AD36], or it loses its container clock after the window while it had one
# since the previous pickup (window_decision step 2) [AD3]. [AD88] names the five of the second
# kind as label-agreement exceptions: their agreement is reported, and each such start is checked
# from the events (a window poll that decides scaled down on the clock the container lost).
KEPT_ALIVE_LOST_CLOCK_SCENARIOS = ("no_scale_down_no_clock", "no_scale_down_idle_no_clock",
                                   "no_scale_down_throttled_no_clock", "keep_alive_idle_no_clock",
                                   "keep_alive_idle_no_clock_300")
KEPT_ALIVE_READ_AS_RESUMED_SCENARIOS = ("no_scale_down_throttled", *KEPT_ALIVE_LOST_CLOCK_SCENARIOS)
# [AD90] The variants that test the case AD78 was written for: parked rows with a startedAt and no
# container clock, and the waiting start listed INITIALIZING with a startedAt.
PARKED_STARTED = ("capacity_cycle_parked_started", "censored_cycle_parked_started")
# [AD78, AD90] The parked cycle variants' label agreement is reported, not asserted.
LABELS_REPORTED = ("capacity_cycle_parked", "censored_cycle_parked", *PARKED_STARTED)
# [AD90] 20 v0.4 scenarios and 61 v0.5 ones; [AD159, AD160] the pilot's five.
SCENARIO_COUNT = 86


def assert_labels_agree_by_the_documented_cases(sim: Sim, scenario: str | None) -> Agreement:
    """Label agreement with truth per scenario (ARCHITECTURE "Sweep"): every disagreement is a
    documented case checked from the events, CAPACITY_WAIT fires where truth waited, and a kept-alive
    start read as scaled down occurs only where the scenario lists the kept-alive row that way."""
    agreement = label_agreement(sim)
    if scenario in LABELS_REPORTED:
        return agreement
    assert agreement.disagreements == [] and agreement.modifiers_wrong == []
    if scenario not in KEPT_ALIVE_READ_AS_RESUMED_SCENARIOS:
        assert KEPT_ALIVE_READ_AS_RESUMED not in agreement.allowed
    return agreement


def cuda_fault_pause_s() -> float:
    """PROTOCOL 6: the handler exits CUDA_FAULT_EXIT_DELAY_S (30 s) after a CUDA fault; the driver
    waits that long plus constants.CUDA_FAULT_PAUSE_MARGIN_S before the next submit."""
    return float(fake_runpod.handler_module().CUDA_FAULT_EXIT_DELAY_S) + constants.CUDA_FAULT_PAUSE_MARGIN_S


# ---------------------------------------------------------------------------------------------
# Running the CLI


class WallClockExceeded(BaseException):
    """Raised from SIGALRM. A BaseException, so no `except Exception` in the driver can swallow it."""


@contextlib.contextmanager
def wall_clock_limit(seconds: float) -> Iterator[None]:
    """Fail the test instead of hanging the suite if a simulation never returns."""
    if not hasattr(signal, "setitimer"):
        yield
        return

    def expire(signum: int, frame: Any) -> None:
        raise WallClockExceeded(f"the simulation did not return within {seconds:g} s of real time")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@dataclass
class Sim:
    """One `driver simulate` call: exit code, console output, data folder and the fake it used."""

    code: int
    out: str
    err: str
    data: Path
    arms: tuple[str, ...]
    plan: config.Plan
    fakes: list[fake_runpod.FakeRunPod]

    @property
    def fake(self) -> fake_runpod.FakeRunPod:
        (only_fake,) = self.fakes  # one FakeRunPod per call (ARCHITECTURE "simulate")
        return only_fake

    @property
    def console(self) -> str:
        return self.out + self.err

    def states(self) -> list[guards.RunState]:
        return guards.load_all_states(self.data / "state")

    def state(self, run_id: str) -> guards.RunState:
        return guards.RunState.load(guards.state_path(self.data / "state", run_id))

    def ledger(self) -> guards.Ledger:
        return guards.Ledger.load(self.data / "state" / "ledger.json")

    def events(self) -> dict[str, list[dict[str, Any]]]:
        """Every run's whole events file (the part after recovery_start included)."""
        return events_by_run(self.data)

    def own(self) -> dict[str, list[dict[str, Any]]]:
        """Every run's own events: those before its first recovery_start [T5, M14]."""
        return {run_id: before_marker(events) for run_id, events in self.events().items()}

    def runs_of(self, arm: str) -> dict[str, list[dict[str, Any]]]:
        return {run_id: events for run_id, events in self.events().items() if events[0]["arm"] == arm}

    def run_events(self) -> list[dict[str, Any]]:
        """The events of the only run (single-run simulations)."""
        (events,) = self.events().values()
        return events

    def report(self) -> dict[str, Any]:
        """The reconcile simulate's report step wrote: scope all, every run in its folder."""
        return json.loads((self.data / "analysis" / "reconcile.json").read_text(encoding="utf-8"))

    def numbers(self) -> dict[str, Any]:
        return json.loads((self.data / "analysis" / "numbers.json").read_text(encoding="utf-8"))

    def truth(self) -> list[dict[str, Any]]:
        return [t for fake in self.fakes for t in fake.truth]

    def truth_runs(self) -> list[dict[str, Any]]:
        return [r for fake in self.fakes for r in fake.truth_runs]

    def refused(self) -> list[str]:
        """The console lines of the runs simulate refused (recorded, never failed [AD56])."""
        return [line for line in self.out.splitlines() if ": not run (refused): " in line]


def events_by_run(data: Path) -> dict[str, list[dict[str, Any]]]:
    raw = data / "raw"
    if not raw.is_dir():
        return {}
    return {d.name: list(read_jsonl(d / "events.jsonl"))
            for d in sorted(raw.iterdir()) if (d / "events.jsonl").is_file()}


def simulate(tmp: Path, arms: str, *, scenario: str | Scenario | None = None, model: str | None = None,
             seed: int | None = None, plan_path: Path = PLAN_PATH, data: Path | None = None,
             fake_base: type[fake_runpod.FakeRunPod] | None = None) -> Sim:
    """`python -m s2zbench.driver simulate --arm ARMS ...` through driver.main, with a FakeRunPod that
    records itself. The data folder is tmp/sim unless given; it must be fresh (simulate refuses a
    non-empty folder). seed None means SEED. A Scenario object (not reachable from the command line)
    is handed to the fake by name: the recording subclass swaps it in, so the driver still sees an
    ordinary `--scenario NAME`. fake_base, when given, is a FakeRunPod subclass the recording one
    derives from (a test's own change to what the simulated platform answers). Without a model, pilot
    arms simulated alone run schnell only: E1 also lists krea, for its repeat [AD163], and these tests
    read one E1 run."""
    if model is None and set(arms.split(",")) <= constants.PILOT_ARMS:
        model = "schnell"
    made: list[fake_runpod.FakeRunPod] = []
    custom = scenario if isinstance(scenario, Scenario) else None
    base = fake_base if fake_base is not None else fake_runpod.FakeRunPod

    class RecordingFake(base):  # type: ignore[misc, valid-type]
        def __init__(self, clock: Any, *, private: Any, plan: Any, scenario: Any = None, seed: int = 0) -> None:
            super().__init__(clock, private=private, plan=plan, scenario=custom or scenario, seed=seed)
            self.sim_clock = clock
            made.append(self)

    data = data if data is not None else tmp / "sim"
    seed = SEED if seed is None else seed
    argv = ["--plan", str(plan_path), "--data-dir", str(data), "simulate", "--arm", arms, "--seed", str(seed)]
    if model is not None:
        argv += ["--model", model]
    name = custom.name if custom is not None else scenario
    if name is not None:
        argv += ["--scenario", name]
    out, err = io.StringIO(), io.StringIO()
    runtime = driver.Runtime(root=REPO, out=out, err=err, install_signals=False)
    with pytest.MonkeyPatch.context() as mp, wall_clock_limit(WALL_LIMIT_S):
        mp.setattr(fake_runpod, "FakeRunPod", RecordingFake)
        code = driver.main(argv, runtime)
    return Sim(code, out.getvalue(), err.getvalue(), data, tuple(arms.upper().split(",")), config.load_plan(plan_path),
               made)


class SimCache:
    """Simulations that several tests only read, each run once per module (reading never changes them)."""

    def __init__(self, factory: pytest.TempPathFactory) -> None:
        self.factory = factory
        self.made: dict[tuple[str, str | None, str | None, int], Sim] = {}

    def get(self, arms: str, scenario: str | None = None, *, model: str | None = None) -> Sim:
        scenario = None if scenario == "default" else scenario
        key = (arms, scenario, model, SEED)
        if key not in self.made:
            name = "-".join(str(part) for part in key if part is not None).replace(",", "_")
            self.made[key] = simulate(self.factory.mktemp(name), arms, scenario=scenario, model=model)
        return self.made[key]


@pytest.fixture(scope="module")
def sims(tmp_path_factory: pytest.TempPathFactory) -> SimCache:
    return SimCache(tmp_path_factory)


def plan_copy(tmp: Path, *, glob: Mapping[str, Any] | None = None, arms: Mapping[str, Mapping[str, Any]] | None = None,
              models: Mapping[str, Mapping[str, Any]] | None = None) -> Path:
    """config/plan.toml with some [global], [arms.X] or [models.M] values replaced, written under tmp."""
    text = PLAN_PATH.read_text(encoding="utf-8")
    tables: list[tuple[str, Mapping[str, Any]]] = [("[global]", glob or {})]
    tables += [(f"[arms.{arm}]", values) for arm, values in (arms or {}).items()]
    tables += [(f"[models.{model}]", values) for model, values in (models or {}).items()]
    for table, values in tables:
        for key, value in values.items():
            text = _set_key(text, table, key, json.dumps(value))
    path = tmp / "plan-copy.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _set_key(text: str, table: str, key: str, value: str) -> str:
    """Replace `key = ...` inside one TOML table (up to the next table header), keeping comments."""
    start = text.index(f"\n{table}\n") + 1
    end = text.find("\n[", start + len(table))
    end = len(text) if end < 0 else end
    block, count = re.subn(rf"(?m)^{re.escape(key)}\s*=\s*[^#\n]*?(\s*(#.*)?)$", rf"{key} = {value}\1",
                           text[start:end], count=1)
    assert count == 1, f"{key} not found in {table}"
    return text[:start] + block + text[end:]


def spend_cap_plan(tmp: Path) -> Path:
    """A plan copy whose E1 cap a job hung from its submit reaches before its 900 s executionTimeout:
    cap $0.145, schnell's bounds 40 s / 10 s, and bill_initializing false, so the projection has no
    pre-stage term ($0.1002) and preflight passes with the drain reserve ($0.0408)."""
    return plan_copy(tmp, glob={"bill_initializing": False}, arms={"E1": {"cap_usd": 0.145}},
                     models={"schnell": {"start_max_s": 40, "run_max_s": 10}})


def cli(data: Path, *argv: str) -> tuple[int, str]:
    """An offline command (`report`, `reconcile ...`) over a data folder; returns the exit code and
    the console output."""
    out, err = io.StringIO(), io.StringIO()
    runtime = driver.Runtime(root=REPO, out=out, err=err, install_signals=False)
    with wall_clock_limit(WALL_LIMIT_S):
        code = driver.main(["--plan", str(PLAN_PATH), "--data-dir", str(data), *argv], runtime)
    return code, out.getvalue() + err.getvalue()


# ---------------------------------------------------------------------------------------------
# Keyed commands from a temporary repository root


KEYED_HEAD_COMMIT = "0123456789abcdef0123456789abcdef01234567"  # a placeholder git commit
KEYED_TAG_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"  # a placeholder commit of the tag protocol-v1.0
KEYED_BOOTSTRAP = "import sys;r=sys.argv.pop(1)"


def _fake_module(name: str, origin: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, origin=origin)
    return module


class KeyedBench:
    """The keyed commands (`run`, `teardown`) against a FakeRunPod, from a temporary repository root.

    Keyed commands accept only the pinned files and the real data folder of their root [H2, L4], so
    the bench copies what they read into tmp/root: the package and the handler (fingerprinted),
    PROTOCOL.md, config/plan.toml, tests/fixtures/sim_private.toml as private/private.toml, and a
    launcher whose PY line names a placeholder interpreter file; .git/HEAD holds a placeholder
    commit. The process facts pass every check [H4]; the Keychain runner hands back a placeholder
    key and records the call; the confirmation and the notifier record what they were given; the
    transport is the fake and the clock its FakeClock.
    """

    def __init__(self, tmp: Path, *, fake: fake_runpod.FakeRunPod | None = None, clock: FakeClock | None = None,
                 fake_private: Any = None, scenario: str = "all_cold") -> None:
        self.root = tmp / "root"
        for folder in ("s2zbench", "handler", "config", "private", "bin", ".git", "data"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        for path in (REPO / "s2zbench").glob("*.py"):
            shutil.copyfile(path, self.root / "s2zbench" / path.name)
        shutil.copyfile(REPO / "handler" / "bench_handler.py", self.root / "handler" / "bench_handler.py")
        shutil.copyfile(REPO / "PROTOCOL.md", self.root / "PROTOCOL.md")
        shutil.copyfile(PLAN_PATH, self.root / "config" / "plan.toml")
        shutil.copyfile(SIM_PRIVATE, self.root / "private" / "private.toml")
        (self.root / ".git" / "HEAD").write_text(KEYED_HEAD_COMMIT + "\n", encoding="utf-8")
        framework = tmp / "framework" / "Versions" / "3.12"
        self.py = framework / "bin" / "python3.12"
        self.py.parent.mkdir(parents=True, exist_ok=True)
        self.py.write_text("", encoding="utf-8")
        stdlib = framework / "lib" / "python3.12"
        stdlib.mkdir(parents=True, exist_ok=True)
        launcher = self.root / "bin" / "s2zb"
        launcher.write_text(f"#!/bin/sh\nPY='{self.py}'\nBOOTSTRAP='{KEYED_BOOTSTRAP}'\n", encoding="utf-8")
        launcher.chmod(0o755)
        self.facts = gates.ProcessFacts(
            flags=types.SimpleNamespace(isolated=1, no_site=1, ignore_environment=1, safe_path=True),
            modules={"__main__": types.ModuleType("__main__"), "sys": sys,
                     "json": _fake_module("json", str(stdlib / "json" / "__init__.py")),
                     "s2zbench": _fake_module("s2zbench", str(self.root / "s2zbench" / "__init__.py")),
                     "s2zbench.driver": _fake_module("s2zbench.driver", str(self.root / "s2zbench" / "driver.py"))},
            environ={"HOME": "/Users/placeholder", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "TERM": "dumb"},
            executable=str(self.py),
            orig_argv=[str(self.py), "-I", "-S", "-c", KEYED_BOOTSTRAP, str(self.root), "run"],
            meta_path=[importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter,
                       importlib.machinery.PathFinder],
            path_hooks=[zipimport.zipimporter,
                        importlib.machinery.FileFinder.path_hook((importlib.machinery.SourceFileLoader, [".py"]))],
            sys_path=[str(stdlib.parent / "python312.zip"), str(stdlib), str(stdlib / "lib-dynload")],
            root=self.root, stdlib_dirs=(str(stdlib), str(stdlib / "lib-dynload")), launcher=launcher,
        )
        self.data = self.root / "data"
        self.paths = driver.Paths(root=self.root, data=self.data, plan=self.root / "config" / "plan.toml",
                                  private=self.root / "private" / "private.toml")
        self.clock = clock if clock is not None else FakeClock()
        self.fake = fake if fake is not None else fake_runpod.FakeRunPod(
            self.clock, private=fake_private or PRIVATE, plan=PLAN, scenario=scenario, seed=SEED)
        self.key_reads: list[list[str]] = []
        self.prompts: list[gates.ConfirmPrompt] = []
        self.notes: list[tuple[str, dict[str, Any]]] = []
        self.out, self.err = io.StringIO(), io.StringIO()

    def keychain(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.key_reads.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=PLACEHOLDER_KEY + "\n", stderr="")

    def confirm(self, prompt: gates.ConfirmPrompt) -> None:
        self.prompts.append(prompt)

    def notify(self, event: str, **fields: Any) -> bool:
        self.notes.append((event, fields))
        return True

    def runtime(self) -> driver.Runtime:
        return driver.Runtime(keychain_runner=self.keychain, transport_factory=lambda: self.fake, clock=self.clock,
                              keep_awake=contextlib.nullcontext, install_signals=False, root=self.root,
                              out=self.out, err=self.err, confirm=self.confirm, process_facts=lambda: self.facts,
                              notifier=self.notify)

    def main(self, *argv: str) -> int:
        with wall_clock_limit(WALL_LIMIT_S):
            return driver.main(["--data-dir", str(self.data), "--plan", str(self.paths.plan),
                                "--private", str(self.paths.private), *argv], self.runtime())

    def token(self, arm: str = "E0", model: str = "schnell", *, freeze: Mapping[str, Any] | None = None) -> str:
        """What `plan` stores and prints: the approval document of the next attempt, saved, and its
        token (ARCHITECTURE "Approval document"); freeze is None for the pilot arms, else freeze()'s."""
        plan = config.load_plan(self.paths.plan)
        private = config.load_private(self.paths.private, plan)
        doc = config.approval_document(
            plan, arm, model, private, protocol_sha256=driver.file_sha256(self.paths.protocol),
            handler_sha256=payload.build_payload(self.paths.handler).sha256,
            attempt=self.ledger().next_attempt(arm, model), code_sha256=gates.code_fingerprint(self.root).sha256,
            commit=KEYED_HEAD_COMMIT, freeze=freeze)
        config.save_approval(self.paths.state, doc)
        return config.approval_token_of(doc)

    def freeze(self) -> dict[str, Any]:
        """The confirmatory freeze an E2-E4 run needs [ST3], as `plan` would take it from git: the
        tag protocol-v1.0 at a placeholder commit in .git, data/PROTOCOL.sha256 holding the working
        PROTOCOL.md's hash, and the freeze document (gates.git_provenance's shape) naming both, with
        the analysis files' hashes at the tag."""
        tags = self.root / ".git" / "refs" / "tags"
        tags.mkdir(parents=True, exist_ok=True)
        (tags / constants.PROTOCOL_TAG).write_text(KEYED_TAG_COMMIT + "\n", encoding="utf-8")
        protocol = driver.file_sha256(self.paths.protocol)
        self.paths.protocol_sha256.write_text(protocol + "\n", encoding="ascii")
        files = {path: driver.file_sha256(self.root / path) for path in driver.ANALYSIS_FILES}
        return {"tag": constants.PROTOCOL_TAG, "tag_commit": KEYED_TAG_COMMIT, "protocol_sha256": protocol,
                "tag_code_sha256": gates.fingerprint_sha256(files), "tag_code_files": files}

    def run(self, token: str | None = None, arm: str = "E0", model: str = "schnell") -> int:
        return self.main("run", "--arm", arm, "--model", model, "--approve", token or self.token(arm, model))

    def ledger(self) -> guards.Ledger:
        return guards.Ledger.load(self.data / "state" / "ledger.json")


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests (and the integrator's scratch sweep): events


def only(events: Iterable[Mapping[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == kind]


def architecture_problems(events: list[dict[str, Any]], run_id: str, *, wall_steps: bool = False,
                          simulated: bool = True) -> list[str]:
    """Every way a run's whole events file departs from ARCHITECTURE v0.5's events table (empty when
    it follows it). wall_steps allows t_wall to go backwards (a scenario that steps the client's
    wall clock back [S15]); simulated says the run_start must be a simulation's (commit "simulate",
    the skipped gates)."""
    problems: list[str] = []
    for i, event in enumerate(events):
        kind = event.get("type")
        where = f"event {i} ({kind})"
        if kind not in EVENT_FIELDS:
            problems.append(f"{where}: not a type in the events table")
            continue
        missing = [f for f in COMMON_FIELDS + EVENT_FIELDS[kind] if f not in event]
        if missing:
            problems.append(f"{where}: missing {missing}")
        if event.get("seq") != i + 1:
            problems.append(f"{where}: seq {event.get('seq')} where {i + 1} was due (it rises by 1 per event)")
        if event.get("run_id") != run_id:
            problems.append(f"{where}: run_id {event.get('run_id')!r} in the folder of {run_id}")
        if not wall_steps and i and event.get("t_wall", 0) < events[i - 1].get("t_wall", 0):
            problems.append(f"{where}: t_wall went backwards")
        problems += [f"{where}: {p}" for p in _value_problems(kind, event)]
        if kind == "run_start" and simulated:
            problems += [f"{where}: {p}" for p in _simulated_start_problems(event)]
    return problems + _run_problems(events)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _value_problems(kind: str, e: Mapping[str, Any]) -> list[str]:
    """The value domains the events table states, type by type."""
    out: list[str] = []
    if kind == "run_start":
        out += _run_start_problems(e)
    elif kind == "endpoint_created":
        # response_form says which form was logged. The redacted object (a 201, or the GET after a
        # re-list adoption) carries every env value as "<sha256:...>"; a list row has no env.
        response = e.get("response") if isinstance(e.get("response"), Mapping) else {}
        env = response.get("env") or {}
        if e.get("resolved_by") not in ("201", "relist") or response.get("id") != e.get("endpoint_id"):
            out.append("resolved_by, or the response's id, is wrong")
        if e.get("response_form") not in RESPONSE_FORMS:
            out.append(f"response_form {e.get('response_form')!r}")
        elif e.get("response_form") == "object" and not env:
            out.append("an `object` response must be the endpoint object with its (redacted) env")
        if not all(isinstance(v, str) and v.startswith("<sha256:") for v in env.values()):
            out.append("an env value in the logged response is not redacted")
    elif kind == "endpoint_verified":
        if not all(isinstance(e.get(k), bool) for k in ("ok", "scaling_ok", "type_ok", "registry_ok")):
            out.append("ok, scaling_ok, type_ok and registry_ok must be bools")
    elif kind == "spend":
        out += _spend_problems(e)
    elif kind == "deviation" and e.get("kind") not in DEVIATION_KINDS:
        out.append(f"deviation kind {e.get('kind')!r} is not in the events table")
    elif kind == "create_unknown" and e.get("resolution") not in CREATE_RESOLUTIONS:
        out.append(f"resolution {e.get('resolution')!r}")
    elif kind == "gap":
        if not isinstance(e.get("first_start"), bool) or e.get("end_source") not in END_SOURCES:
            out.append("first_start must be a bool and end_source platform, seen or verified")
        if e.get("actual_s") is None and e.get("within_tolerance") is not None:
            out.append("within_tolerance must be null when actual_s is null")
    elif kind in ("submit", "submit_intent"):
        if e.get("role") not in ("start", "warm", "noop"):
            out.append(f"role {e.get('role')!r}")
        if set(e.get("policy") or {}) != {"ttl", "executionTimeout"}:
            out.append("policy must be {ttl, executionTimeout}")
        if kind == "submit":
            first_start = e.get("episode") == 0 and e.get("role") == "start"
            if (e.get("gap_target_s") is None) != first_start:
                out.append("gap_target_s must be null exactly for episode 0's start")
            if not _is_number(e.get("t_ans")) or e["t_ans"] < e.get("submit_wall", math.inf):
                out.append("t_ans must be a time at or after submit_wall")
        elif not isinstance(e.get("attempt"), int) or e["attempt"] < 1:
            out.append("a submit_intent's attempt is 1-based")
    elif kind == "submit_refused" and e.get("http_status") is not None and not 400 <= e["http_status"] <= 499:
        out.append(f"a submit_refused's http_status is a 4xx or null, not {e.get('http_status')!r}")
    elif kind == "job_done":
        output = e.get("output")
        expected = output.get("failure") if isinstance(output, Mapping) else None
        if e.get("failure") != expected or not isinstance(e.get("censored"), bool):
            out.append("failure is not output.failure, or censored is not a bool")
        if e.get("fate") not in FATES or not isinstance(e.get("pickup_seen"), bool):
            out.append("fate must be known, lost or unknown, and pickup_seen a bool")
    elif kind == "workers":
        out += _workers_problems(e)
    elif kind == "throttled" and e.get("action") not in ("skipped_poll", "waited", "stopped"):
        out.append(f"action {e.get('action')!r}")
    elif kind == "marker" and e.get("reason") not in MARKER_REASONS:
        out.append(f"marker reason {e.get('reason')!r}")
    elif kind == "stop":
        if e.get("reason") not in STOP_REASONS:
            out.append(f"stop reason {e.get('reason')!r}")
        elif e["reason"] == "marker" and not isinstance(e.get("markers"), list):
            out.append("a marker stop must list its markers")
    elif kind == "teardown":
        if any(set(step) != STEP_FIELDS for step in e.get("steps") or []):
            out.append("a teardown step is not {step, http_status, ok, t_wall}")
        if e.get("proof") not in (None, *PROOFS) or (e.get("proof") is not None) != bool(e.get("deleted")):
            out.append(f"proof {e.get('proof')!r} with deleted {e.get('deleted')!r}")
    elif kind == "endpoint_deleted":
        if e.get("proof") not in PROOFS or not _is_number(e.get("deleted_wall")):
            out.append("an endpoint_deleted needs a proof and a deleted_wall")
    elif kind == "recovery_start" and e.get("command") != "teardown":
        out.append(f"recovery_start command {e.get('command')!r}")
    elif kind == "run_end":
        if e.get("status") not in constants.TERMINAL_RUN_STATUSES:
            out.append(f"run_end status {e.get('status')!r}")
        if not set(e.get("fingerprints") or {}) <= FINGERPRINT_BODIES:
            out.append("run_end fingerprints carry an undocumented body type")
        statuses = e.get("worker_statuses")
        if not isinstance(statuses, list) or statuses != sorted(statuses):
            out.append("worker_statuses must be a sorted list")
    return out


def _run_start_problems(e: Mapping[str, Any]) -> list[str]:
    out = []
    rates = e.get("rates") or {}
    if set(e.get("bounds") or {}) != BOUNDS_FIELDS or set(e.get("caps") or {}) != CAPS_FIELDS:
        out.append("bounds or caps do not carry exactly the documented keys")
    if e.get("rates_sha256") != costmodel.rates_sha256(rates):
        out.append("rates_sha256 is not costmodel.rates_sha256(rates)")
    if not rates or not math.isclose(e.get("worst_rate_usd_s") or 0.0, max(rates.values()), rel_tol=1e-12):
        out.append("worst_rate_usd_s is not the maximum of rates")
    unpriced = e.get("unpriced_types")
    if not isinstance(unpriced, list) or set(unpriced) & (set(rates) | set(e.get("allowed_types") or [])):
        out.append("unpriced_types must list only excluded pool types without a price (none in rates or allowed)")
    if e.get("cannot_run") != [] or e.get("workers_max") != 1:
        out.append("cannot_run must be [] and workers_max 1")
    seed = int(hashlib.sha256(str(e.get("run_id")).encode("utf-8")).hexdigest()[:16], 16)
    if e.get("slow_poll_seed") != seed:  # [AD61, AD80]
        out.append("slow_poll_seed is not int(sha256(run_id)[:16], 16)")
    if set(e.get("rule_constants") or {}) != RULE_CONSTANT_KEYS:
        out.append("rule_constants do not carry exactly the documented keys")
    files = e.get("code_files") or {}
    canonical = "".join(f"{path}\t{sha}\n" for path, sha in sorted(files.items()))
    if not files or e.get("code_sha256") != hashlib.sha256(canonical.encode("utf-8")).hexdigest():
        out.append("code_sha256 is not the fingerprint of code_files")
    if not re.fullmatch(r"[0-9a-f]{64}", str(e.get("protocol_confirmatory_sha256"))):
        out.append("protocol_confirmatory_sha256 is not 64 hex")
    offset = e.get("clock_offset_s")
    if not (isinstance(offset, list) and len(offset) == 2 and offset[0] <= offset[1]):
        out.append("clock_offset_s must be [lo, hi]")
    if "prompts" in (e.get("globals") or {}) or "prestage_s" not in (e.get("globals") or {}):
        out.append("globals must be the plan's [global] without prompts")
    return out


def _simulated_start_problems(e: Mapping[str, Any]) -> list[str]:
    """A simulated run's run_start: simulate true, commit "simulate", the skipped gates named, no
    freeze (simulated runs record none [AD1])."""
    out = []
    if e.get("simulate") is not True or e.get("commit") != config.SIMULATE_COMMIT:
        out.append("a simulated run must say simulate: true and commit 'simulate'")
    if e.get("gates_skipped") != SIMULATE_GATES_SKIPPED or e.get("freeze") is not None:
        out.append(f"gates_skipped {e.get('gates_skipped')!r} / freeze {e.get('freeze')!r} are not simulate's")
    return out


def _workers_problems(e: Mapping[str, Any]) -> list[str]:
    out = []
    rows = e.get("workers")
    ok = e.get("http_status") == 200 and isinstance(rows, list)
    if rows is not None and any(set(row) != WORKER_ROW_FIELDS for row in rows):
        out.append("a worker row does not carry exactly the documented fields")
    if e.get("phase") not in (constants.POLL_PHASE_RUN, constants.POLL_PHASE_DRAIN) or not _is_number(e.get("t_recv")):
        out.append("phase must be run or drain, and t_recv a time")
    if not isinstance(e.get("status_unreliable"), bool) or (e["status_unreliable"] and not ok):
        out.append("status_unreliable must be a bool, false for a failed poll")
    elif ok and e["status_unreliable"] != workerstate.status_unreliable(rows, 1):
        out.append("status_unreliable is not workerstate.status_unreliable(rows, workers_max)")
    if ok != isinstance(e.get("n_running"), int):
        out.append("n_running must be an int for a successful poll, else null")
    return out


def _spend_problems(e: Mapping[str, Any]) -> list[str]:
    """A spend event must reconstruct itself: observed_usd = max(job_usd + open_usd, worker_usd) +
    rounding_usd, basis names the larger term, and its figures and counters are sound."""
    figures = [e.get(name) for name in SPEND_FIGURES]
    if not all(_is_number(x) and x >= 0 for x in figures):
        return ["a spend figure is missing, not a number or negative"]
    if not all(isinstance(e.get(name), int) and e[name] >= 0 for name in SPEND_COUNTERS):
        return ["a spend counter is missing or negative"]
    out = []
    jobs, workers = e["job_usd"] + e["open_usd"], e["worker_usd"]
    if not math.isclose(e["observed_usd"], max(jobs, workers) + e["rounding_usd"], rel_tol=1e-12, abs_tol=1e-15):
        out.append("observed_usd is not max(job_usd + open_usd, worker_usd) + rounding_usd")
    basis = "none" if jobs == 0 and workers == 0 else ("workers" if workers > jobs else "jobs")
    if e.get("basis") != basis:
        out.append(f"basis {e.get('basis')!r} where {basis!r} is the larger term")
    if e["reserve_left_usd"] > e["drain_reserve_usd"] + 1e-12:
        out.append("reserve_left_usd exceeds the drain reserve")
    if not isinstance(e.get("final"), bool) or not isinstance(e.get("unknown_fate"), bool):
        out.append("final and unknown_fate must be bools on every spend event")
    return out


def _run_problems(events: list[dict[str, Any]]) -> list[str]:
    """Run-level rules over the run's own events (before its first recovery_start): once the run has
    ended, exactly one spend event says final: true; it is the last spend event, logged after the run
    loop's teardown and before run_end, with nothing of the drain reserve left. Every spend event
    carries the drain reserve (teardown_drain_s at the worst rate) and a cap no larger than the arm
    cap. After the first recovery_start only `teardown --run`, `bills` and `ack` write."""
    own = before_marker(events)
    if not own or own[0].get("type") != "run_start":
        return ["the first event is not run_start"]
    start, spends, ends = own[0], only(own, "spend"), only(own, "run_end")
    out = []
    finals = [e for e in spends if e.get("final") is True]
    if ends:
        end_seq = ends[0]["seq"]
        if len(finals) != 1:
            out.append(f"{len(finals)} spend events say final: true; exactly one is due once the run has ended")
        elif spends[-1] is not finals[0] or not finals[0]["seq"] < end_seq:
            out.append("the final spend event is not the last spend event before run_end")
        elif any(finals[0]["seq"] < e["seq"] < end_seq for e in only(own, "teardown")):
            out.append("a teardown event of the run loop follows the final spend event")
        elif finals[0]["reserve_left_usd"] != 0.0:
            out.append("the final spend event keeps part of the drain reserve (close_out sets it to 0)")
    reserve = start["globals"]["teardown_drain_s"] * start["worst_rate_usd_s"]
    ceiling = min(start["caps"]["arm_cap_usd"], G.cap_usd)
    for e in spends:
        if not isinstance(e.get("drain_reserve_usd"), (int, float)) or not math.isclose(
                e["drain_reserve_usd"], reserve, rel_tol=1e-9):
            out.append(f"spend event {e.get('seq')}: drain_reserve_usd is not teardown_drain_s x the worst rate")
        if not isinstance(e.get("cap_usd"), (int, float)) or not 0.0 < e["cap_usd"] <= ceiling + 1e-9:
            out.append(f"spend event {e.get('seq')}: cap_usd is not within (0, the arm cap]")
    after = events[len(own):]
    if after and after[0]["type"] != "recovery_start":
        out.append("the part after the run's own events does not start with recovery_start")
    if {e["type"] for e in after} - AFTER_RECOVERY_TYPES:
        out.append(f"after recovery_start: {sorted({e['type'] for e in after} - AFTER_RECOVERY_TYPES)}")
    return out


def assert_deleted_with_404_proof(state: guards.RunState, events: list[dict[str, Any]],
                                  fake: fake_runpod.FakeRunPod | None) -> None:
    """Every endpoint the run created is deleted with proof delete_404_relist [T4.2]: a DELETE was
    recorded before it was sent (delete_sent), its last teardown event says deleted with a GET 404
    after the DELETE, an endpoint_deleted event carries the state's deleted_wall, and the simulator
    saw that DELETE answered 204 and a later GET 404."""
    assert state.created, f"run {state.run_id} created no endpoint"
    assert state.alive_ids() == [] and state.deleted_ids() == state.created_ids() and state.vanished == []
    assert set(state.delete_sent_ids()) >= set(state.created_ids())
    deleted = {entry["endpoint_id"]: entry for entry in state.deleted}
    for endpoint_id in state.created_ids():
        assert deleted[endpoint_id]["proof"] == "delete_404_relist"
        teardowns = [e for e in events if e["type"] == "teardown" and e["endpoint_id"] == endpoint_id]
        assert teardowns and teardowns[-1]["deleted"] is True and teardowns[-1]["proof"] == "delete_404_relist"
        steps = teardowns[-1]["steps"]
        deletes = [i for i, s in enumerate(steps) if s["step"] == "delete" and s["ok"]]
        proofs = [i for i, s in enumerate(steps) if (s["step"], s["http_status"], s["ok"]) == ("get", 404, True)]
        assert deletes and proofs and proofs[-1] > deletes[-1], steps
        walls = [e["deleted_wall"] for e in events if e["type"] == "endpoint_deleted" and e["endpoint_id"] == endpoint_id]
        assert walls and walls[-1] == deleted[endpoint_id]["deleted_wall"]
        if fake is not None:
            log = [r for r in fake.request_log if r["path"] == f"/v2/serverless/{endpoint_id}"]
            deleted_at = next(i for i, r in enumerate(log) if r["method"] == "DELETE" and r["status"] == 204)
            assert any(r["method"] == "GET" and r["status"] == 404 for r in log[deleted_at + 1:])


def assert_clean_end(sim: Sim, status: str, reason: str | None = None) -> None:
    """Every run ended `status` (stopped for `reason`), in its events, state file and ledger, with
    valid events, every endpoint proven deleted, and the ledger's observed spend equal to the final
    spend event's."""
    by_run = sim.events()
    assert by_run, sim.console
    states = {s.run_id: s for s in sim.states()}
    ledger = {r["run_id"]: r for r in sim.ledger().runs}
    assert set(states) == set(by_run) == set(ledger)
    for run_id, events in by_run.items():
        own = before_marker(events)
        assert architecture_problems(events, run_id) == []
        assert [e["status"] for e in own if e["type"] == "run_end"] == [status]
        assert [e["reason"] for e in own if e["type"] == "stop"] == ([] if reason is None else [reason])
        assert states[run_id].status == ledger[run_id]["status"] == status
        assert states[run_id].pending_create is None
        assert ledger[run_id]["observed_worst_usd"] == final_spend(events)["observed_usd"]
        assert_deleted_with_404_proof(states[run_id], events, sim.fake)


def assert_refused_before_create(fake: fake_runpod.FakeRunPod, data: Path) -> None:
    """Nothing was created, changed or recorded: no POST, PATCH or DELETE reached the simulator,
    no state file exists, and the ledger holds no run (so no approval token was spent)."""
    mutations = [r for r in fake.request_log if r["method"] in ("POST", "PATCH", "DELETE")]
    assert mutations == []
    assert guards.load_all_states(data / "state") == []
    assert guards.Ledger.load(data / "state" / "ledger.json").runs == []
    assert events_by_run(data) == {}


def failure_type(event: Mapping[str, Any]) -> str | None:
    failure = event.get("failure")
    return failure.get("type") if isinstance(failure, Mapping) else None


def output_part(event: Mapping[str, Any], part: str) -> Mapping[str, Any]:
    output = event.get("output")
    value = output.get(part) if isinstance(output, Mapping) else None
    return value if isinstance(value, Mapping) else {}


def proc_uuid(event: Mapping[str, Any]) -> str | None:
    return output_part(event, "proc").get("proc_uuid")


def created_endpoints(sim: Sim) -> set[str]:
    return {endpoint_id for state in sim.states() for endpoint_id in state.created_ids()}


def stops_of(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return only(before_marker(events), "stop")


def stop_reason(events: list[dict[str, Any]]) -> str | None:
    stops = stops_of(events)
    return stops[0]["reason"] if stops else None


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests: spend against the simulator's bill


def final_spend(events: list[dict[str, Any]]) -> dict[str, Any]:
    """The run's one spend event with final: true."""
    (final,) = [e for e in only(before_marker(events), "spend") if e.get("final") is True]
    return final


def endpoints_of(events: list[dict[str, Any]]) -> set[str]:
    return {e["endpoint_id"] for e in events if e["type"] == "endpoint_created"}


def gpu_bill(truth_runs: Iterable[Mapping[str, Any]], endpoints: Iterable[str]) -> float:
    """What the simulator billed these endpoints for GPU time (every worker run closed by then)."""
    wanted = set(endpoints)
    runs = [r for r in truth_runs if r["endpoint_id"] in wanted]
    assert all(r["usd"] is not None for r in runs), "a simulated worker run is still open"
    return math.fsum(r["usd"] for r in runs)


def bound_and_bill(by_run: Mapping[str, list[dict[str, Any]]],
                   truth_runs: Iterable[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    """Per run: (the final bound, the simulated GPU bill of the run's endpoints)."""
    runs = list(truth_runs)
    return {run_id: (final_spend(events)["observed_usd"], gpu_bill(runs, endpoints_of(events)))
            for run_id, events in by_run.items() if only(before_marker(events), "run_end")}


def assert_bound_covers_bill(by_run: Mapping[str, list[dict[str, Any]]], truth_runs: Iterable[Mapping[str, Any]]) -> None:
    """PROTOCOL 6: the spend bound is a strict upper bound on what the run is billed for GPU time."""
    below = {run_id: pair for run_id, pair in bound_and_bill(by_run, truth_runs).items() if pair[0] < pair[1]}
    assert below == {}, f"final bound below the bill (bound, bill): {below}"


def bound_check_tolerance(bound: float) -> float:
    """PROTOCOL 5.7: a bill above the bound by more than this fails the bound check."""
    return max(constants.BOUND_CHECK_MIN_USD, constants.BOUND_CHECK_FRACTION * bound)


def worker_seconds_from_polls(events: list[dict[str, Any]]) -> float:
    """The worker term W of SpendGuard (ARCHITECTURE "Worker term W" [S4]) rebuilt from the run's own
    events, without the steady-IDLE adjustment: each `workers` event (run and drain phases, throttled
    and failed polls included) closes the interval since the previous poll's t_recv (endpoint
    creation for the first), charged at the larger billable count of its two ends; a usable poll
    counts min(possibly-billing rows, workers_max), any other poll workers_max; close_out then adds
    the last poll's count up to the final spend event (the tail)."""
    own = before_marker(events)
    start = own[0]
    bill_initializing = bool(start["globals"]["bill_initializing"])
    lag = float(start["rule_constants"]["uptime_lag_s"])
    created = only(own, "endpoint_created")
    if not created:
        return 0.0
    total, previous_t, previous_n = 0.0, created[0]["t_wall"], None
    for e in only(own, "workers"):
        rows = e["workers"]
        usable = e["http_status"] == 200 and isinstance(rows, list) and not workerstate.status_unreliable(rows, 1)
        n = min(1, sum(1 for row in rows if workerstate.possibly_billing(
            row, e["t_recv"], bill_initializing=bill_initializing, lag_s=lag))) if usable else 1
        total += max(n if previous_n is None else previous_n, n) * max(0.0, e["t_recv"] - previous_t)
        previous_t, previous_n = e["t_recv"], n
    final = final_spend(events)
    tail_n = 1 if final["unknown_fate"] else (previous_n or 0)
    return total + tail_n * max(0.0, final["t_wall"] - previous_t)


def rounded_jobs(events: list[dict[str, Any]]) -> int:
    """The jobs the rounding term counts once the run has closed out [S5]: every job that ended in a
    job_done, plus every unknown-fate job without one (a submit_intent that no submit or
    submit_refused matches [S6]; close_out closes it into J)."""
    own = before_marker(events)
    done = {e["job_seq"] for e in only(own, "job_done")}
    matched = {(e["job_seq"], e["attempt"]) for e in only(own, "submit_refused")}
    matched |= {(e["job_seq"], e["attempts"]) for e in only(own, "submit")}
    unknown = {e["job_seq"] for e in only(own, "submit_intent") if (e["job_seq"], e["attempt"]) not in matched}
    return len(done | unknown)


def stop_before_first_job(events: list[dict[str, Any]]) -> bool:
    """A stop fired before the run's first submit (E0, which submits no job, counts any stop)."""
    own = before_marker(events)
    stops = only(own, "stop")
    if not stops:
        return False
    submits = only(own, "submit_intent")
    return not submits or stops[0]["seq"] < submits[0]["seq"]


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests: gaps, steady IDLE and the scale-down rule [AD35, AD64, AD159]


@dataclass
class GapRecord:
    """One gap between an episode's last job and the next episode's start, read from the events."""

    episode: int
    target_s: float
    job_end: float  # the previous job's end: min(seen, submit_wall + (delay + exec)/1000)
    next_submit: float | None  # the next start's submit_wall; None when the run stopped in the gap
    before: dict[str, Any] | None  # the spend event logged when the previous job closed
    after: dict[str, Any] | None  # the next start's admit spend event, else the final one
    stop: dict[str, Any] | None  # the run's stop when it fired inside this gap
    long: bool


def long_gap_threshold_s(idle_s: float) -> float:
    """[AD64] A long gap is longer than the idle timeout + IDLE_TOLERANCE_S + STEADY_IDLE_S + two of
    the longest slow intervals (40 s each)."""
    return idle_s + constants.IDLE_TOLERANCE_S + constants.STEADY_IDLE_S + 2 * SLOW_POLL_MAX_S


def job_end(done: Mapping[str, Any], submit_wall: float) -> float:
    """SpendGuard's job_end_wall: min(the time the terminal answer was seen, the platform end)."""
    seen = done["client_terminal_wall"]
    delay, execution = done.get("delay_ms"), done.get("exec_ms")
    if _is_number(delay) and _is_number(execution):
        return min(seen, submit_wall + (delay + execution) / 1000.0)
    return seen


def gaps_of(events: list[dict[str, Any]]) -> list[GapRecord]:
    """Every gap of the run after a job (episode >= 1), in order, with the spend events around it."""
    own = before_marker(events)
    idle = costmodel.idle_timeout_from_events(own)
    submits = {e["job_seq"]: e for e in only(own, "submit")}
    dones = only(own, "job_done")
    intents = only(own, "submit_intent")
    stops = only(own, "stop")
    spends = only(own, "spend")
    finals = [e for e in spends if e.get("final")]
    out = []
    starts = [e for e in only(own, "submit") if e["role"] == config.ROLE_START and e["episode"] >= 1]
    reached = {e["episode"] for e in intents}
    last_episode = max(reached, default=-1)
    episodes = sorted({e["episode"] for e in only(own, "submit")})
    for episode in episodes:
        if episode == 0:
            continue
        previous = [d for d in dones if d["job_seq"] in submits and submits[d["job_seq"]]["episode"] < episode]
        if not previous:
            continue
        done = previous[-1]
        end = job_end(done, submits[done["job_seq"]]["submit_wall"])
        start = next((s for s in starts if s["episode"] == episode), None)
        intent = next((i for i in intents if i["episode"] == episode), None)
        before = next((s for s in spends if s["seq"] > done["seq"] and s.get("exposure_usd") is None), None)
        after = None
        if intent is not None:
            after = next((s for s in reversed(spends) if s["seq"] < intent["seq"] and s.get("exposure_usd") is not None),
                         None)
        target = float((start or intent or {}).get("gap_target_s") or 0.0) if start else 0.0
        out.append(GapRecord(episode, target, end, start["submit_wall"] if start else None, before, after, None,
                             target > long_gap_threshold_s(idle)))
    # A stop inside the gap after the last episode that ran a job: the next episode never started.
    if stops and dones:
        done = dones[-1]
        stop = stops[0]
        if stop["seq"] > done["seq"] and not any(i["seq"] > done["seq"] for i in intents):
            following = [ep for ep in config.schedule(config.resolve_arm(PLAN, own[0]["arm"]), PLAN)
                         if ep.episode == last_episode + 1]
            target = float(following[0].gap_s) if following else 0.0
            before = next((s for s in spends if s["seq"] > done["seq"] and s.get("exposure_usd") is None), None)
            out.append(GapRecord(last_episode + 1, target, job_end(done, submits[done["job_seq"]]["submit_wall"]),
                                 None, before, finals[0] if finals else None, stop,
                                 target > long_gap_threshold_s(idle)))
    return out


def kept_alive_until(truth_runs: Iterable[Mapping[str, Any]], worker_id: str | None, t: float) -> float | None:
    """When the simulated worker run of this worker that was billing at time t stopped billing."""
    for run in truth_runs:
        if run["worker_id"] == worker_id and run["bill_start"] <= t and (run["bill_end"] is None or run["bill_end"] > t):
            return run["bill_end"]
    return None


def long_gap_findings(events: list[dict[str, Any]], truth_runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """[AD64] Per long gap: whether steady IDLE was established (steady_idle_usd rose across the gap),
    and whether W charged one worker from the job's end to the end of the kept-alive stretch: the
    rise of W across the gap, in worst-rate seconds, against the time the simulated worker billed
    from the later of the job's end and the closing spend event to the end of the gap (the next
    submit, or the stop)."""
    own = before_marker(events)
    rate = own[0]["worst_rate_usd_s"]
    dones = only(own, "job_done")
    out = []
    for gap in gaps_of(events):
        if not gap.long or gap.before is None or gap.after is None:
            continue
        previous = [d for d in dones if d["seq"] < gap.before["seq"]][-1]
        worker = previous.get("worker_id")
        end_of_gap = gap.next_submit if gap.next_submit is not None else gap.stop["t_wall"]
        stopped = kept_alive_until(truth_runs, worker, gap.job_end)
        billed_until = end_of_gap if stopped is None else min(stopped, end_of_gap)
        billed_s = max(0.0, billed_until - max(gap.job_end, gap.before["t_wall"]))
        charged_s = (gap.after["worker_usd"] - gap.before["worker_usd"]) / rate
        steady_s = (gap.after["steady_idle_usd"] - gap.before["steady_idle_usd"]) / rate
        out.append({"episode": gap.episode, "target_s": gap.target_s, "billed_s": billed_s, "charged_s": charged_s,
                    "steady_s": steady_s, "established": steady_s > 0.0, "covered": charged_s >= billed_s - 1.0,
                    "stopped_here": gap.stop is not None, "stop": None if gap.stop is None else gap.stop["reason"]})
    return out


def short_gap_allowance_usd(events: list[dict[str, Any]]) -> float:
    """[AD64] What a kept-alive worker that steady IDLE cannot establish may bill beyond the bound:
    the worst rate x the sum, over the run's shorter gaps after a job that it reached, of (the gap -
    the idle timeout)."""
    own = before_marker(events)
    idle = costmodel.idle_timeout_from_events(own)
    rate = own[0]["worst_rate_usd_s"]
    return rate * math.fsum(max(0.0, g.target_s - idle) for g in gaps_of(events)
                            if not g.long and g.next_submit is not None)


def scale_down_deadline(gap: GapRecord, idle_s: float) -> float:
    """[AD35] kept_alive_idle_clock: no_scale_down fires no later than the threshold (the job's end +
    idle timeout + IDLE_TOLERANCE_S + scale_down_stop_s) + ADVANCE_WINDOW_S + two poll intervals."""
    threshold = gap.job_end + idle_s + constants.IDLE_TOLERANCE_S + G.scale_down_stop_s
    return threshold + constants.ADVANCE_WINDOW_S + 2 * SLOW_POLL_MAX_S


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests: labels against truth


def usable_polls(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The usable workers polls (200, a list, not status-unreliable), at t_recv."""
    return [e for e in events if e["type"] == "workers" and e.get("http_status") == 200
            and isinstance(e.get("workers"), list) and not e.get("status_unreliable")
            and not workerstate.status_unreliable(e["workers"], 1)]


def unreliable_polls(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == "workers" and e.get("http_status") == 200
            and isinstance(e.get("workers"), list)
            and (e.get("status_unreliable") or workerstate.status_unreliable(e["workers"], 1))]


def serving_worker(done: Mapping[str, Any]) -> str | None:
    return done.get("worker_id") or output_part(done, "proc").get("worker_id")


def pickup_wall(done: Mapping[str, Any]) -> float | None:
    for part in ("job", "failure"):
        value = output_part(done, part).get("pickup_wall")
        if value is not None:
            return value
    return None


def previous_same_process(own: list[dict[str, Any]], done: Mapping[str, Any]) -> dict[str, Any] | None:
    """The job the same process served just before this one (same proc_uuid, one job earlier)."""
    served = output_part(done, "job").get("jobs_served_before")
    uuid = proc_uuid(done)
    if uuid is None or not isinstance(served, int) or served < 1:
        return None
    return next((d for d in only(own, "job_done")
                 if proc_uuid(d) == uuid and output_part(d, "job").get("jobs_served_before") == served - 1), None)


def window_reads(own: list[dict[str, Any]], done: Mapping[str, Any], submit_wall: float,
                 idle_s: float) -> list[tuple[float, str | None, str]] | None:
    """What each scale-down window poll of a same-process job decides (labeller rules 2 and 3 [AD3,
    AD36]), recomputed from the events with workerstate.window_decision: (t_recv, decision, cause),
    cause 'clock_stop' (a THROTTLED or frozen clock), 'lost_clock' (no clock after having one since
    the previous pickup) or 'status'. None when the gap is within the tolerance or cannot be placed."""
    job = output_part(done, "job")
    gap, pickup = job.get("since_prev_job_end_s"), job.get("pickup_wall")
    if gap is None or pickup is None or gap <= idle_s + constants.IDLE_TOLERANCE_S:
        return None
    e = pickup - gap
    window_start = e + idle_s + constants.IDLE_TOLERANCE_S
    lag = float(own[0]["rule_constants"]["uptime_lag_s"])
    worker = serving_worker(done)
    previous = previous_same_process(own, done)
    prev_pickup = pickup_wall(previous) if previous is not None else None
    since = prev_pickup if prev_pickup is not None and prev_pickup <= e else e
    polls = usable_polls(own)
    out = []
    for poll in polls:
        t = poll["t_recv"]
        if not window_start < t < pickup:
            continue
        row = workerstate.row_of(poll["workers"], worker)
        had_clock = any(since <= p["t_recv"] < t and workerstate.container_time(workerstate.row_of(p["workers"], worker))
                        is not None for p in polls)
        decision, _late = workerstate.window_decision(
            row, t, due_stop=window_start + constants.CLOCK_SLACK_S, prev_end_plus_idle=e + idle_s,
            had_clock_since_prev_pickup=had_clock, lag_s=lag, after_submit=t > submit_wall)
        ct = workerstate.container_time(row)
        if ct is not None and (workerstate.status_of(row) == "THROTTLED" or t - ct > lag):
            cause = "clock_stop"
        elif ct is None and had_clock:
            cause = "lost_clock"
        else:
            cause = "status"
        out.append((t, decision, cause))
    return out


def documented_case(own: list[dict[str, Any]], label: labeller.JobLabel, fact: Mapping[str, Any],
                    done: Mapping[str, Any], submit_wall: float, idle_s: float) -> str | None:
    """Which documented case makes this label right although it differs from truth, checked from
    the events alone (None: no case does, so the label disagrees with truth).

    - never picked up: no worker took the job (truth regime None), UNLABELLED no_pickup [M9];
    - a refusal start: a refusing process skips process_identity, so its output has no process start
      and the start cannot be labelled (ARCHITECTURE "Documented UNLABELLED cases");
    - no in-worker facts: the job_done carries no output.proc, and neither its failure nor its error
      carries a proc_uuid (a running job a stop cancelled), so no process identity exists;
    - status unreliable: UNLABELLED status_unreliable, and the rule's window (the scale-down window,
      or submit to pickup) held a status-unreliable poll [M2];
    - scale_down_unobserved: truth says the process continued (RESUMED or KEPT_ALIVE), and no window
      poll decides scaled down nor, before the submit, kept alive (window_decision [AD3]);
    - kept alive, read as scaled down: truth KEPT_ALIVE, label RESUMED, and a window poll decides
      scaled down on a THROTTLED or frozen clock [AD36] or on a clock the running container lost
      (step 2): by design in the scenarios that list a kept-alive row that way;
    - no negative evidence: a new process (truth COLD_PULL, UNHEALTHY_RESTART or COLD_CACHED) whose
      usable polls between submit and pickup are none, never list the serving worker, or leave more
      than MAX_POLL_GAP_S unobserved (PROTOCOL 3.6);
    - a pull under-sampled: truth COLD_PULL, label COLD_CACHED, and the usable polls listing the
      serving worker INITIALIZING between submit and the process start - CLOCK_SLACK_S are fewer than
      COLD_PULL_MIN_POLLS or span less than COLD_PULL_INITIALIZING_S [AD40].
    """
    reason = label.evidence.get("reason")
    if label.label == labeller.UNLABELLED:
        if fact["regime"] is None:
            return NEVER_PICKED_UP if reason == constants.NO_PICKUP and pickup_wall(done) is None else None
        if failure_type(done) == "refused" and output_part(done, "proc").get("proc_start_wall") is None:
            return REFUSAL_START
        if not output_part(done, "proc") and not any(
                isinstance(done.get(key), Mapping) and done[key].get("proc_uuid") for key in ("failure", "error")):
            return NO_JOB_FACTS
    serving = serving_worker(done)
    pickup = pickup_wall(done)
    if label.label == labeller.UNLABELLED and reason == STATUS_UNRELIABLE and pickup is not None:
        job = output_part(done, "job")
        gap = job.get("since_prev_job_end_s")
        start = pickup - gap + idle_s + constants.IDLE_TOLERANCE_S if gap is not None else submit_wall
        if any(start <= p["t_recv"] <= pickup for p in unreliable_polls(own)):
            return STATUS_UNRELIABLE
        return None
    if fact["regime"] in SAME_PROCESS_REGIMES:
        reads = window_reads(own, done, submit_wall, idle_s)
        if reads is None:
            return None
        scaled = [r for r in reads if r[1] == workerstate.DECISION_SCALED_DOWN]
        if label.label == labeller.UNLABELLED and reason == SCALE_DOWN_UNOBSERVED:
            kept_before = any(r[1] == workerstate.DECISION_KEPT_ALIVE and r[0] < submit_wall for r in reads)
            return None if scaled or kept_before else SCALE_DOWN_UNOBSERVED
        if (label.label, fact["regime"]) == (labeller.RESUMED, labeller.KEPT_ALIVE) and any(
                r[2] in ("clock_stop", "lost_clock") for r in scaled):
            return KEPT_ALIVE_READ_AS_RESUMED
        return None
    if fact["regime"] in NEGATIVE_EVIDENCE_REGIMES and pickup is not None:
        polls = [p for p in usable_polls(own) if submit_wall <= p["t_recv"] <= pickup]
        marks = [submit_wall, *(p["t_recv"] for p in polls), pickup]
        unobserved = max(b - a for a, b in zip(marks, marks[1:]))
        listed = any(workerstate.row_of(p["workers"], serving) is not None for p in polls)
        if label.label == labeller.UNLABELLED and (not polls or not listed or unobserved > constants.MAX_POLL_GAP_S):
            return NO_NEGATIVE_EVIDENCE
        proc_start = output_part(done, "proc").get("proc_start_wall")
        if (label.label, fact["regime"]) == (labeller.COLD_CACHED, labeller.COLD_PULL) and proc_start is not None:
            initializing = [p["t_recv"] for p in polls if p["t_recv"] <= proc_start - constants.CLOCK_SLACK_S
                            and workerstate.status_of(workerstate.row_of(p["workers"], serving)) == "INITIALIZING"]
            if len(initializing) < constants.COLD_PULL_MIN_POLLS or (
                    initializing[-1] - initializing[0] < constants.COLD_PULL_INITIALIZING_S):
                return PULL_UNDER_SAMPLED
    return None


@dataclass
class Agreement:
    """How the labeller's labels compare with the simulator's truth.

    disagreements holds only labels no documented case explains; allowed maps each documented case
    to the (run_id, job_seq, role, true regime) it explained."""

    starts: int
    starts_agree: int
    jobs: int
    jobs_agree: int
    disagreements: list[tuple[str, int, str, str | None]]
    allowed: dict[str, list[tuple[str, int, str, str | None]]]
    modifiers_wrong: list[tuple[str, int, list[str], float]]
    label_counts: Counter
    false_cold_pull: list[tuple[str, int, str | None]] = field(default_factory=list)
    cold_pull_labels: int = 0


def agreement_with_truth(by_run: Mapping[str, list[dict[str, Any]]], truth: Iterable[Mapping[str, Any]]) -> Agreement:
    """labeller.label_jobs on each run's own events (with costmodel's one idle rule) against the
    simulator's truth."""
    facts = {t["job_id"]: t for t in truth}
    starts = starts_agree = jobs = jobs_agree = cold_pull = 0
    disagreements, modifiers_wrong, false_cold_pull = [], [], []
    allowed: dict[str, list[tuple[str, int, str, str | None]]] = defaultdict(list)
    counts: Counter = Counter()
    # A capacity wait this much longer than the threshold must fire CAPACITY_WAIT: usable polls are
    # at most SLOW_POLL_MAX_S apart (AD61, AD81), and the modifier uses the lower bound.
    sure_capacity_s = constants.CAPACITY_WAIT_S + 2 * SLOW_POLL_MAX_S
    for run_id, events in by_run.items():
        own = before_marker(events)
        if not only(own, "job_done"):
            continue
        idle = costmodel.idle_timeout_from_events(own)
        submits = {e["job_id"]: e for e in only(own, "submit")}
        dones = {e["job_id"]: e for e in only(own, "job_done")}
        for label in labeller.label_jobs(own, idle):
            fact, submit = facts[label.job_id], submits[label.job_id]
            counts[label.label] += 1
            agree = label.label == fact["regime"]
            jobs, jobs_agree = jobs + 1, jobs_agree + agree
            if label.label == labeller.COLD_PULL:
                cold_pull += 1
                if fact["regime"] != labeller.COLD_PULL:
                    false_cold_pull.append((run_id, label.job_seq, fact["regime"]))
            if submit["role"] == config.ROLE_START:
                starts, starts_agree = starts + 1, starts_agree + agree
            if not agree:
                case = documented_case(own, label, fact, dones[label.job_id], submit["submit_wall"], idle)
                if case is None:
                    disagreements.append((run_id, label.job_seq, label.label, fact["regime"]))
                else:
                    allowed[case].append((run_id, label.job_seq, submit["role"], fact["regime"]))
            fired = labeller.CAPACITY_WAIT in label.modifiers
            waited = fact["capacity_wait_s"]
            # A job whose serving worker id the events never name (a job no worker picked up, or one
            # lost after pickup with no in-worker facts) counts its polls as capacity only while the
            # list is empty; with parked rows listed they are unobserved, and CAPACITY_WAIT cannot
            # be required (it may still not fire falsely).
            missed = waited > sure_capacity_s and serving_worker(dones[label.job_id]) is not None
            if (fired and waited <= constants.CAPACITY_WAIT_S) or (not fired and missed):
                modifiers_wrong.append((run_id, label.job_seq, list(label.modifiers), waited))
    return Agreement(starts, starts_agree, jobs, jobs_agree, disagreements, dict(allowed), modifiers_wrong, counts,
                     false_cold_pull, cold_pull)


def label_agreement(sim: Sim) -> Agreement:
    return agreement_with_truth(sim.events(), sim.truth())


def kept_alive_read_as_resumed(by_run: Mapping[str, list[dict[str, Any]]],
                               truth: Iterable[Mapping[str, Any]]) -> list[tuple[str, int, frozenset[str]]]:
    """Every start labelled RESUMED where truth says KEPT_ALIVE, as (run_id, job_seq, the causes of
    its window polls that decide scaled down), each cause recomputed from the events by
    window_reads: 'clock_stop' (a row listed THROTTLED with a clock, or a frozen clock [AD36]) or
    'lost_clock' (no container clock after one since the previous pickup, step 2 [AD3, AD88])."""
    facts = {t["job_id"]: t for t in truth}
    out = []
    for run_id, events in by_run.items():
        own = before_marker(events)
        if not only(own, "job_done"):
            continue
        idle = costmodel.idle_timeout_from_events(own)
        submits = {e["job_id"]: e for e in only(own, "submit")}
        dones = {e["job_id"]: e for e in only(own, "job_done")}
        for label in labeller.label_jobs(own, idle):
            if (label.label, facts[label.job_id]["regime"]) != (labeller.RESUMED, labeller.KEPT_ALIVE):
                continue
            reads = window_reads(own, dones[label.job_id], submits[label.job_id]["submit_wall"], idle) or []
            out.append((run_id, label.job_seq,
                        frozenset(cause for _t, decision, cause in reads if decision == workerstate.DECISION_SCALED_DOWN)))
    return out


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests: jobs never picked up under the cycle flap [AD41, AD61, AD78]


def poll_views(events: Iterable[Mapping[str, Any]], *, bill_initializing: bool) -> list[workerstate.PollView]:
    """Each workers event as SpendGuard sees it (no clock history: awake is not needed here)."""
    out = []
    for e in events:
        if e["type"] != "workers":
            continue
        rows = e["workers"] if e.get("http_status") == 200 and isinstance(e.get("workers"), list) else None
        out.append(workerstate.view(rows, e["t_recv"], workers_max=1, bill_initializing=bill_initializing))
    return out


def never_picked_up_findings(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per job never picked up: its poll records from submit to its close, the longest INITIALIZING
    stretch of any one worker id among them [AD41], and the credit AD41's stretch rule removes at
    close-out: job_credit without the stretch rule minus job_credit with it (worker id unknown)."""
    own = before_marker(events)
    bill_initializing = bool(own[0]["globals"]["bill_initializing"])
    submits = {e["job_id"]: e for e in only(own, "submit")}
    out = []
    for done in only(own, "job_done"):
        if done["pickup_seen"] or done["job_id"] not in submits:
            continue
        submit = submits[done["job_id"]]
        polls = [e for e in own if e["type"] == "workers"
                 and submit["submit_wall"] <= e["t_recv"] <= done["client_terminal_wall"]]
        views = poll_views(polls, bill_initializing=bill_initializing)
        stretches = workerstate.initializing_stretches(views)
        longest = max((s.span_s for s in stretches), default=0.0)
        records = [guards.CreditRecord.from_view(v) for v in views]
        bare = [replace(r, initializing_started_ids=()) for r in records]
        with_rule, _ = guards.job_credit(records, submit["t_ans"], close_out=True, worker_id=None)
        without, _ = guards.job_credit(bare, submit["t_ans"], close_out=True, worker_id=None)
        out.append({"job_seq": done["job_seq"], "role": submit["role"], "longest_stretch_s": longest,
                    "false_stretch": longest >= constants.INITIALIZING_STRETCH_S, "uncredited_s": without - with_rule})
    return out


def cycle_figures(by_run: Mapping[str, list[dict[str, Any]]], truth: Iterable[Mapping[str, Any]],
                  refused: int = 0) -> dict[str, Any]:
    """[AD78, AD90] What the Sweep reports per scenario and seed for the parked cycle variants, never
    asserted: the share of COLD_PULL labels whose truth regime is not COLD_PULL; per start never
    picked up, the uncredited time AD41's stretch rule adds at close-out (never_picked_up_findings);
    how many of those starts had an INITIALIZING-with-startedAt stretch of at least
    INITIALIZING_STRETCH_S among their records; the runs' stop counts ("none" for a run that did not
    stop) and the refused runs; and the label agreement."""
    agreement = agreement_with_truth(by_run, truth)
    starts = [f for events in by_run.values() for f in never_picked_up_findings(events)
              if f["role"] == config.ROLE_START]
    false_cold_pull = len(agreement.false_cold_pull)
    return {
        "cold_pull_labels": agreement.cold_pull_labels,
        "false_cold_pull": false_cold_pull,
        "false_cold_pull_share": false_cold_pull / agreement.cold_pull_labels if agreement.cold_pull_labels else None,
        "starts_never_picked_up": len(starts),
        "uncredited_s_per_start": [round(f["uncredited_s"], 3) for f in starts],
        "starts_with_stretch_ge_120s": sum(1 for f in starts if f["false_stretch"]),
        "longest_stretch_s": [round(f["longest_stretch_s"], 3) for f in starts],
        "stops": dict(sorted(Counter(stop_reason(events) or "none" for events in by_run.values()
                                     if only(before_marker(events), "run_end")).items())),
        "refused": refused,
        "labels_agree": [agreement.jobs_agree, agreement.jobs],
        "documented_cases": {case: len(entries) for case, entries in sorted(agreement.allowed.items())},
        "disagreements": len(agreement.disagreements),
    }


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests: C1 (PROTOCOL 7, ARCHITECTURE reconcile v0.5), recomputed from the
# report's own rows


def c1_problems(report: Mapping[str, Any]) -> list[str]:
    """Every way a reconcile report's C1 fields depart from the v0.5 rules (empty when they follow them).

    For (a) and (b): which endpoints are judged and which (b) scores in-sample, from the folds' marks
    and the kinds of each endpoint's own sessions [M6]; each (b) fold's marks from its session and
    endpoint counts and the pooled fit; the tolerance [M6]; then, for every verdict, evaluability
    (the confirmatory arms that ran, at least 2 judged endpoints each, every endpoint's run settled
    [AD20]) and passes from its own counts."""
    problems = []
    for start_def in ("a", "b"):
        problems += [f"C1 ({start_def}): {p}" for p in _endpoint_rule_problems(report, start_def)]
    for name, verdict in (("a", report["c1"]["a"]), ("b", report["c1"]["b"]),
                          ("b in-sample", report.get("c1_in_sample")), ("b within GPU", report.get("c1_within_gpu"))):
        if verdict is not None:
            problems += [f"C1 ({name}): {p}" for p in _evaluability_problems(report, verdict)]
    return problems


def _own_kinds(report: Mapping[str, Any], start_def: str) -> dict[str, set[str]]:
    """Endpoint -> start kinds of all its own sessions (crash and unpriced groups included) [M6]."""
    own: dict[str, set[str]] = defaultdict(set)
    for s in report["sessions"]:
        if s["start_def"] == start_def and s["endpoint_id"] is not None:
            own[s["endpoint_id"]].add(s["start_kind"])
    return own


def _endpoint_rule_problems(report: Mapping[str, Any], start_def: str) -> list[str]:
    verdict = report["c1"][start_def]
    rows = [e for e in report["endpoints"] if e["start_def"] == start_def]
    own = _own_kinds(report, start_def)
    folds = {f["endpoint_id"]: f for f in verdict["folds"]}
    out = []
    if verdict["cross_fitted"]:
        if set(folds) != {e["endpoint_id"] for e in rows}:
            out.append("there is not exactly one fold per endpoint")
        fit = report["c_fit"] or {}
        for endpoint_id, fold in folds.items():
            for kind in START_KINDS:
                # A kind resting on fewer than FOLD_MIN_SESSIONS sessions, or on sessions from fewer
                # than FOLD_MIN_ENDPOINTS other endpoints, takes the pooled constant when the pooled
                # fit identifies it, and the fold is marked for it (PROTOCOL 3.7) [M6].
                short = (fold["n_sessions"].get(kind, 0) < constants.FOLD_MIN_SESSIONS
                         or fold["n_endpoints"].get(kind, 0) < constants.FOLD_MIN_ENDPOINTS)
                due = short and bool(fit.get(f"identified_{kind}"))
                if (kind in fold["fallback"]) != due:
                    out.append(f"fold of {endpoint_id}: mark for {kind} is {kind in fold['fallback']}, {due} is due")
                elif due and fold["c"][kind] != report["c"][kind]:
                    out.append(f"fold of {endpoint_id}: a marked {kind} does not take the pooled constant")
        if verdict["folds_with_fallback"] != sum(1 for f in folds.values() if f["fallback"]):
            out.append("folds_with_fallback does not count the marked folds")
    elif folds:
        out.append("a verdict that is not cross-fitted lists folds")
    judged, in_sample = [], set()
    for e in rows:
        scored = e["within"] is not None
        fold = folds.get(e["endpoint_id"])
        # [AD143] a kind among its own sessions whose fold rests on too few sessions or endpoints marks
        # the endpoint in-sample, whether or not a pooled fallback exists (Fold.fallback is for the constants)
        marked = {kind for kind in own[e["endpoint_id"]]
                  if fold["n_sessions"].get(kind, 0) < constants.FOLD_MIN_SESSIONS
                  or fold["n_endpoints"].get(kind, 0) < constants.FOLD_MIN_ENDPOINTS} if fold is not None else set()
        if e["in_sample"] is not (scored and bool(marked)):
            out.append(f"endpoint {e['endpoint_id']}: in_sample is {e['in_sample']}")
        elif e["in_sample"] and set(e["in_sample_kinds"]) != marked:
            out.append(f"endpoint {e['endpoint_id']}: in_sample_kinds {e['in_sample_kinds']} where {sorted(marked)}")
        if e["judged"] is not (scored and not marked):
            out.append(f"endpoint {e['endpoint_id']}: judged is {e['judged']}")
        if scored:
            # [M6] |billed_s - predicted_s| <= max(1% x billed_s, C1_RUN_FLOOR_S x worker runs judged)
            tolerance = max(reconcile.AGGREGATE_TOL * max(e["billed_s"], 0.0),
                            constants.C1_RUN_FLOOR_S * e["runs_judged"])
            if not math.isclose(e["tolerance_s"], tolerance, rel_tol=1e-9, abs_tol=1e-9):
                out.append(f"endpoint {e['endpoint_id']}: tolerance_s {e['tolerance_s']} where {tolerance} is due")
            if e["within"] is not (abs(e["error_s"]) <= tolerance + 1e-9):
                out.append(f"endpoint {e['endpoint_id']}: within is {e['within']}")
        if e["judged"]:
            judged.append(e)
            if e["judged_groups"] < 1:
                out.append(f"endpoint {e['endpoint_id']}: judged without a judged group")
        if e["in_sample"]:
            in_sample.add(e["endpoint_id"])
    if set(verdict["in_sample_endpoints"]) != in_sample:
        out.append("in_sample_endpoints are not the endpoints scored in-sample")
    if verdict["judged_endpoints"] != len(judged):
        out.append(f"judged_endpoints {verdict['judged_endpoints']} where {len(judged)} are judged")
    if verdict["judged_within"] != sum(1 for e in judged if e["within"]):
        out.append("judged_within does not count the judged endpoints within their tolerance")
    per_arm = Counter(e["arm"] for e in judged)
    if any(int(row["judged"]) != per_arm[arm] for arm, row in verdict["by_arm"].items()):
        out.append(f"by_arm judged counts are not {dict(per_arm)}")
    if verdict["endpoints_total"] != len(rows):
        out.append("endpoints_total is not the number of endpoints")
    return out


def _evaluability_problems(report: Mapping[str, Any], verdict: Mapping[str, Any]) -> list[str]:
    """Evaluable needs a confirmatory arm that ran in scope, at least 2 judged endpoints in each such
    arm (an arm that ran with no session counts with 0), and every endpoint's run settled [AD20];
    passes is None unless evaluable, else whether every judged endpoint is within its tolerance."""
    by_arm, out = verdict["by_arm"], []
    judged = sum(int(row["judged"]) for row in by_arm.values())
    ran = [arm for arm in constants.CONFIRMATORY_ARMS if arm in (report.get("arms_ran") or [])]
    short = [arm for arm in ran if int((by_arm.get(arm) or {}).get("judged", 0)) < 2]
    unsettled = [e for e in report["endpoints"] if e["start_def"] == verdict["start_def"] and not e["settled_read"]]
    evaluable = bool(ran) and not short and not unsettled
    if judged != verdict["judged_endpoints"]:
        out.append("by_arm judged counts do not add up to judged_endpoints")
    if verdict["evaluable"] is not evaluable or bool(verdict["not_evaluable_reasons"]) is evaluable:
        out.append(f"evaluable is {verdict['evaluable']} ({verdict['not_evaluable_reasons']}), {evaluable} is due")
    due = None if not evaluable else verdict["judged_within"] == verdict["judged_endpoints"]
    if verdict["passes"] is not due:
        out.append(f"passes is {verdict['passes']}, {due} is due")
    return out


def pooled_sessions(report: Mapping[str, Any]) -> Counter:
    """Sessions of each start kind in the bucket groups the pooled (b) fit used (its evaluable groups)."""
    kinds = {s["session_id"]: s["start_kind"] for s in report["sessions"] if s["start_def"] == "b"}
    return Counter(kinds[s] for g in report["groups"] if g["start_def"] == "b" and g["evaluable"]
                   for s in g["session_ids"])


def identified_constants(report: Mapping[str, Any]) -> dict[str, float]:
    """The pooled (b) constants the fit identifies from at least FOLD_MIN_SESSIONS sessions of their
    kind: only these can be held to the hidden ones."""
    fit = report["c_fit"]
    if fit is None or fit["note"] is not None:  # e.g. collinear kinds: one pooled constant for both
        return {}
    counts = pooled_sessions(report)
    return {kind: report["c"][kind] for kind in START_KINDS
            if fit[f"identified_{kind}"] and counts[kind] >= constants.FOLD_MIN_SESSIONS}


def hidden_constants(fake: fake_runpod.FakeRunPod) -> dict[str, float]:
    return {NEW: fake.scenario.c_new, RESUMED: fake.scenario.c_resumed}


def influence_problems(report: Mapping[str, Any]) -> list[str]:
    """[AD94] Every way Report.influence departs from its shape: one entry per endpoint in C1's scope
    ((b)'s endpoint rows, judged or not), in the report's endpoint order [AD95]; each exactly
    {endpoint, judged, verdicts}, judged as (b) judges the endpoint; verdicts exactly b, a and
    within_gpu, each exactly {without, flips}, `without` a passes value (True, False, or None when
    not evaluable) and `flips` whether it differs from the verdict with every endpoint (the passes
    of c1.b, c1.a and c1_within_gpu)."""
    rows = [e for e in report["endpoints"] if e["start_def"] == "b"]
    influence = report.get("influence")
    if not isinstance(influence, list):
        return [f"influence is {type(influence).__name__}, not a list"]
    problems = []
    if [entry.get("endpoint") if isinstance(entry, Mapping) else None for entry in influence] != \
            [e["endpoint_id"] for e in rows]:
        problems.append("influence does not list (b)'s endpoints once each, in the report's endpoint order")
    within = report.get("c1_within_gpu")
    with_all = {"b": report["c1"]["b"]["passes"], "a": report["c1"]["a"]["passes"],
                "within_gpu": within["passes"] if isinstance(within, Mapping) else None}
    judged = {e["endpoint_id"]: e["judged"] for e in rows}
    for entry in influence:
        if not isinstance(entry, Mapping) or set(entry) != {"endpoint", "judged", "verdicts"}:
            problems.append(f"an influence entry is not {{endpoint, judged, verdicts}}: {entry!r}")
            continue
        where = f"influence of {entry['endpoint']}"
        if entry["judged"] is not judged.get(entry["endpoint"]):
            problems.append(f"{where}: judged {entry['judged']!r} where (b) says {judged.get(entry['endpoint'])!r}")
        verdicts = entry["verdicts"]
        if not isinstance(verdicts, Mapping) or set(verdicts) != set(reconcile.INFLUENCE_VERDICTS):
            problems.append(f"{where}: verdicts {verdicts!r} are not exactly {reconcile.INFLUENCE_VERDICTS}")
            continue
        for name, value in verdicts.items():
            if not isinstance(value, Mapping) or set(value) != {"without", "flips"}:
                problems.append(f"{where}: {name} is {value!r}, not {{without, flips}}")
            elif not (value["without"] is None or isinstance(value["without"], bool)):
                problems.append(f"{where}: {name}.without is {value['without']!r}, not a passes value")
            elif value["flips"] is not (value["without"] != with_all[name]):
                problems.append(f"{where}: {name}.flips is {value['flips']!r} with {value['without']!r} without the "
                                f"endpoint and {with_all[name]!r} with every endpoint")
    return problems


def endpoint_order_problems(report: Mapping[str, Any], by_run: Mapping[str, list[dict[str, Any]]]) -> list[str]:
    """[AD95] The ORDER RULE, recomputed from the events: each start definition's endpoint rows, each
    verdict's folds and the influence entries list their endpoints by (arm, model, the endpoint's
    first run_start wall time), the id only as the final tie-break, so a pseudonymised export gives
    the same order."""
    first: dict[str, tuple[str, str, float]] = {}
    for events in by_run.values():
        start = before_marker(events)[0]
        for endpoint_id in endpoints_of(events):
            key = (start["arm"], start["model"], start["t_wall"])
            if endpoint_id not in first or key[2] < first[endpoint_id][2]:
                first[endpoint_id] = key

    def ordered(ids: Sequence[str]) -> bool:
        return list(ids) == sorted(ids, key=lambda endpoint_id: (*first[endpoint_id], endpoint_id))

    problems = []
    for start_def in ("a", "b"):
        if not ordered([e["endpoint_id"] for e in report["endpoints"] if e["start_def"] == start_def]):
            problems.append(f"({start_def})'s endpoint rows do not follow the order rule")
        if not ordered([f["endpoint_id"] for f in report["c1"][start_def]["folds"]]):
            problems.append(f"({start_def})'s folds do not follow the order rule")
    if not ordered([entry["endpoint"] for entry in report.get("influence") or []]):
        problems.append("the influence entries do not follow the order rule")
    return problems


def assert_unlabelled_starts_are_unpriced(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """PROTOCOL 3.7: a session whose first job is UNLABELLED cannot be priced. It keeps its timeline
    with usd None and a reason, and its bucket group is left out of C1 and of the fit as unpriced;
    the verdict counts those groups, their sessions and what they billed. Returns the unpriced groups
    of (b)."""
    sessions = {s["session_id"]: s for s in report["sessions"] if s["start_def"] == "b"}
    unlabelled = {sid for sid, s in sessions.items() if s["start_label"] == labeller.UNLABELLED}
    for sid in unlabelled:
        assert sessions[sid]["usd"] is None and sessions[sid]["unpriced_start"], sessions[sid]
    groups = [g for g in report["groups"] if g["start_def"] == "b" and g["session_ids"]]
    unpriced = [g for g in groups if g["unpriced"]]
    assert {g["bucket_starts"][0] for g in groups if set(g["session_ids"]) & unlabelled and not g["crash_restart"]} \
        == {g["bucket_starts"][0] for g in unpriced}
    verdict = report["c1"]["b"]
    assert verdict["unpriced_groups"] == len(unpriced)
    assert verdict["unpriced_sessions"] == sum(len(g["session_ids"]) for g in unpriced)
    assert verdict["unpriced_billed_usd"] == pytest.approx(math.fsum(g["billed_usd"] for g in unpriced), abs=1e-9)
    return unpriced


# ---------------------------------------------------------------------------------------------
# Checks shared by the tests: public export


def public_export(sim: Sim) -> Path:
    """sanitize.export_public over the simulated data, once per simulation (<data>/public)."""
    out = sim.data / "public"
    if not (out / "manifest.json").is_file():
        run_dirs = [sim.data / "raw" / run_id for run_id in sim.events()]
        sanitize.export_public(run_dirs, sim.data / "bills", out, PRIVATE, state_dir=sim.data / "state" / "runs")
    return out


def labels_of(by_run: Mapping[str, list[dict[str, Any]]]) -> dict[str, list[tuple[int, str, list[str]]]]:
    """Per run (job_seq, label, modifiers), the way driver.run_reconcile builds them: costmodel's idle
    rule, then the labeller over the run's own events."""
    out = {}
    for run_id, events in by_run.items():
        own = before_marker(events)
        idle = costmodel.idle_timeout_from_events(own)
        out[run_id] = [(label.job_seq, label.label, sorted(label.modifiers)) for label in labeller.label_jobs(own, idle)]
    return out


# =============================================================================================
# The owner's rehearsal: E0, E1, E2, E3 and E4 in one simulate call into one folder


@pytest.fixture(scope="module")
def joint(tmp_path_factory: pytest.TempPathFactory) -> Sim:
    """`simulate --arm E0,E1,E2,E3,E4 --seed SEED`: every arm with all its models, the stock scenario,
    one FakeRunPod and one FakeClock, a bills read 2 h after each run's deletion (the preview gate),
    bills at +24 h for every run, and one report over the folder."""
    return simulate(tmp_path_factory.mktemp("joint"), ",".join(ALL_ARMS))


def test_the_rehearsal_runs_every_arm_in_plan_order_and_every_run_completes(joint: Sim) -> None:
    assert joint.code == driver.EXIT_OK, joint.console
    assert joint.refused() == []
    by_run = joint.events()
    order = [(events[0]["arm"], events[0]["model"]) for events in sorted(by_run.values(), key=lambda ev: ev[0]["t_wall"])]
    assert order == [(arm, model) for arm in ALL_ARMS for model in PLAN.arms[arm].models]
    for events in by_run.values():
        own = before_marker(events)
        arm = PLAN.arms[own[0]["arm"]]
        assert [e["status"] for e in only(own, "run_end")] == ["completed"] and only(own, "stop") == []
        assert len(only(own, "job_done")) == sum(len(ep.roles) for ep in config.schedule(arm, PLAN))
        assert events[len(own)]["type"] == "recovery_start"  # simulate's teardown --run after every run
    (e0,) = joint.runs_of("E0").values()
    assert only(e0, "submit_intent") == [] and config.schedule(PLAN.arms["E0"], PLAN) == []


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_every_created_endpoint_is_deleted_with_a_404_proof(joint: Sim, arm: str) -> None:
    by_run = joint.runs_of(arm)
    assert by_run
    for run_id, events in by_run.items():
        state = joint.state(run_id)
        assert state.status == "completed" and state.pending_create is None and state.account_identity
        assert_deleted_with_404_proof(state, events, joint.fake)


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_ledger_spend_is_within_the_caps_and_every_bill_is_settled(joint: Sim, arm: str) -> None:
    """The temporary ledger: each run's observed worst case is >= 0 and <= its own cap, the arm's
    total <= the arm cap, the run was finalised by its own wrap-up, and its bill was read at +2 h
    and settled at +24 h (v0.5's `bill`: GPU within the bound check, total >= GPU)."""
    runs = [r for r in joint.ledger().runs if r["arm"] == arm]
    assert len(runs) == len(PLAN.arms[arm].models)
    caps = {run_id: events[0]["caps"]["cap_usd"] for run_id, events in joint.runs_of(arm).items()}
    for run in runs:
        assert run["status"] == "completed" and run["observed_final"] is True and run["stop_reason"] is None
        assert 0.0 <= run["observed_worst_usd"] <= caps[run["run_id"]]
        assert run["projected_worst_usd"] <= caps[run["run_id"]]
        bill = run["bill"]
        assert bill is not None and bill["settled"] is True and run["waiver"] is None
        assert 0.0 <= bill["gpu_usd"] <= bill["total_usd"]
        assert bill["gpu_usd"] <= run["observed_worst_usd"] + bound_check_tolerance(run["observed_worst_usd"])
    assert 0.0 <= sum(r["observed_worst_usd"] for r in runs) <= PLAN.arms[arm].cap_usd
    assert joint.ledger().unacked_markers() == [] and joint.ledger().markers == []


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_bills_are_stored_privately_and_match_the_simulators_charges(joint: Sim, arm: str) -> None:
    """One private-form read per endpoint at +2 h (before the next run) and one at +24 h, hash-checked
    by reconcile, and the ledger's bill equal to what the simulator charged that endpoint."""
    ledger = {r["run_id"]: r for r in joint.ledger().runs}
    truth_runs = joint.truth_runs()
    for run_id in joint.runs_of(arm):
        state = joint.state(run_id)
        (entry,) = state.created
        files = sorted((joint.data / "bills" / state.account_label).glob(f"{run_id}--ep0--*.json"))
        assert len(files) == 2
        reads = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        deleted = state.last_deletion_wall()
        assert sorted(doc["read_wall"] - deleted for doc in reads)[0] >= constants.BILL_SETTLE_S
        assert sorted(doc["read_wall"] - deleted for doc in reads)[1] >= constants.BILL_SETTLED_S
        for path, doc in zip(files, reads):
            assert set(doc) == {"read_wall", "run_id", "endpoint_ids", "query", "response", "sha256"}
            assert doc["endpoint_ids"] == [entry["endpoint_id"]] and isinstance(doc["response"], str)
            assert doc["sha256"] == hashlib.sha256(doc["response"].encode("utf-8")).hexdigest()
            records = reconcile.read_bill_file(path)  # the private form passes its own hash check
            assert isinstance(records, list) and (bool(records) or arm == "E0")  # E0 runs no job: no charge
        charged = gpu_bill(truth_runs, [entry["endpoint_id"]])
        assert ledger[run_id]["bill"]["gpu_usd"] == pytest.approx(charged, abs=1e-9)


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_events_follow_the_architecture_table(joint: Sim, arm: str) -> None:
    gpu = PLAN.gpus[PLAN.arms[arm].gpu]
    catalog = joint.fake.catalog()
    for run_id, events in joint.runs_of(arm).items():
        assert architecture_problems(events, run_id) == []
        own = before_marker(events)
        start = own[0]
        assert start["type"] == "run_start" and own[-1]["type"] == "run_end"
        # Every priced pool type, excluded ones included (the fake prices them all here).
        assert set(start["rates"]) == set(bodies.pool_types(gpu, catalog)) and start["unpriced_types"] == []
        assert set(start["allowed_types"]) == set(bodies.allowed_types(gpu, catalog))
        policy = driver.job_policy(PLAN.global_, PLAN.models[start["model"]])
        assert all(e["policy"] == policy for e in only(own, "submit") + only(own, "submit_intent"))
        assert {e["response_form"] for e in only(own, "endpoint_created")} == {"object"}
        # [S6] every /run follows its durable submit_intent, matched by job_seq and attempt.
        intents = {(e["job_seq"], e["attempt"]): e for e in only(own, "submit_intent")}
        assert all((s["job_seq"], s["attempts"]) in intents and intents[(s["job_seq"], s["attempts"])]["seq"] < s["seq"]
                   for s in only(own, "submit"))
        # [M8] one gap event per episode, right after the accepted /run of its first job (the start job;
        # the no-op episode's first no-op); the run's first start's gap event is first_start.
        gaps = only(own, "gap")
        firsts = {}
        for s in only(own, "submit"):
            firsts.setdefault(s["episode"], s)
        assert [g["episode"] for g in gaps] == sorted(firsts)
        assert all(firsts[g["episode"]]["seq"] < g["seq"] for g in gaps)
        assert [g["first_start"] for g in gaps] == [i == 0 for i in range(len(gaps))]
        assert all(w["endpoint_id"] in endpoints_of(own) for w in only(own, "workers"))


def test_run_start_records_the_simulation_and_its_seeded_slow_polls(joint: Sim) -> None:
    """[AD61, AD80] run_start.slow_poll_seed is int(sha256(run_id)[:16], 16), and the run's slow worker
    polls are drawn from U(20 s, 40 s): inside the long gaps of an E3 run (600 s and 3,600 s, past the
    fast window after the last job and before the next submit), every interval between two worker
    polls lies in [20, 40] s (a poll's own duration may add a little), and they are not all equal."""
    events = next(ev for ev in joint.runs_of("E3").values() if ev[0]["model"] == "schnell")
    start = events[0]
    assert start["slow_poll_seed"] == int(hashlib.sha256(start["run_id"].encode()).hexdigest()[:16], 16)
    run_polls = [e for e in only(before_marker(events), "workers") if e["phase"] == constants.POLL_PHASE_RUN]
    slow = []
    for gap in gaps_of(events):
        if gap.target_s < 600 or gap.next_submit is None:
            continue
        inside = [e["t_wall"] for e in run_polls
                  if gap.job_end + G.fast_window_s + G.poll_workers_fast_s < e["t_wall"] < gap.next_submit]
        slow += [b - a for a, b in zip(inside, inside[1:])]
    assert len(slow) > 100
    assert all(SLOW_POLL_MIN_S - 1.0 <= s <= SLOW_POLL_MAX_S + 1.0 for s in slow), (min(slow), max(slow))
    assert max(slow) - min(slow) > 10.0 and 25.0 < sum(slow) / len(slow) < 35.0


@pytest.mark.parametrize("arm", JOB_ARMS)
def test_labels_agree_with_the_simulators_truth_on_every_start(joint: Sim, arm: str) -> None:
    by_run = joint.runs_of(arm)
    agreement = agreement_with_truth(by_run, joint.truth())
    episodes = config.schedule(PLAN.arms[arm], PLAN)
    assert agreement.starts == len(by_run) * sum(1 for ep in episodes if ep.roles[0] == config.ROLE_START)
    assert agreement.disagreements == [] and agreement.modifiers_wrong == []
    assert set(agreement.allowed) <= {PULL_UNDER_SAMPLED}  # [AD40] the only by-design disagreement in stock


def test_the_final_spend_bound_covers_the_bill_in_every_run_of_the_rehearsal(joint: Sim) -> None:
    """PROTOCOL 6: every run's final bound is at or above its simulated GPU bill; the final event's
    worker term is rebuilt exactly from the run's own polls (W [S4]: each interval at the larger count
    of its two ends, plus steady IDLE's reported part, plus the tail), and its rounding term is one
    second per job."""
    by_run = joint.events()
    ledger = {r["run_id"]: r for r in joint.ledger().runs}
    for run_id, (bound, bill) in bound_and_bill(by_run, joint.truth_runs()).items():
        events = by_run[run_id]
        assert ledger[run_id]["observed_worst_usd"] == bound
        assert bound >= bill, (run_id, bound, bill)
        final, worst = final_spend(events), events[0]["worst_rate_usd_s"]
        assert final["rounding_usd"] == pytest.approx(rounded_jobs(events) * constants.ROUNDING_S * worst, rel=1e-12)
        assert final["worker_usd"] == pytest.approx(worker_seconds_from_polls(events) * worst + final["steady_idle_usd"],
                                                    rel=1e-9, abs=1e-12)


def test_one_call_shares_no_id_between_its_runs(joint: Sim) -> None:
    """One FakeRunPod serves every run of the call, so its runs take successive positions: no endpoint,
    job, worker or process id is shared between runs [ARCHITECTURE fake "Ids and draws"]."""
    truth = joint.truth()
    by_endpoint: dict[str, set[str]] = defaultdict(set)
    for key in ("job_id", "worker_id", "proc_uuid"):
        for t in truth:
            if t[key] is not None:
                by_endpoint[key + ":" + t[key]].add(t["endpoint_id"])
    assert all(len(endpoints) == 1 for endpoints in by_endpoint.values())
    assert len(created_endpoints(joint)) == sum(len(PLAN.arms[arm].models) for arm in ALL_ARMS)


def test_the_confirmatory_c1_is_evaluable_and_passes(joint: Sim) -> None:
    """PROTOCOL 7: the confirmatory C1 is report's reconcile over every confirmatory run in the folder
    (scope all: E0 and E1 are left out). Every run's bill is settled at +24 h, each of E2, E3 and E4
    keeps at least 2 judged endpoints, so C1 (b) is evaluable, and it passes: the simulator bills by
    the session model. The pooled constants, identified from many sessions of each kind, recover the
    hidden ones."""
    report = joint.report()
    assert report["scope"] == reconcile.SCOPE_ALL and "reconcile scope: all" in joint.out
    assert report["confirmatory"] == "b" and sorted(report["arms_ran"]) == list(constants.CONFIRMATORY_ARMS)
    assert c1_problems(report) == []
    b = report["c1"]["b"]
    rows = [e for e in report["endpoints"] if e["start_def"] == "b"]
    confirmatory = {eid for run_id, events in joint.events().items() if events[0]["arm"] in constants.CONFIRMATORY_ARMS
                    for eid in endpoints_of(events)}
    assert {e["endpoint_id"] for e in rows} == confirmatory
    assert {e["arm"] for e in rows} == set(constants.CONFIRMATORY_ARMS) and all(e["settled_read"] for e in rows)
    assert b["evaluable"] is True and b["passes"] is True and b["not_evaluable_reasons"] == []
    assert all(b["by_arm"][arm]["judged"] >= 2 for arm in constants.CONFIRMATORY_ARMS), b["by_arm"]
    # [AD94] No endpoint flips the confirmatory verdict (b): it rests on no single endpoint.
    assert report["influence"] and not any(row["verdicts"]["b"]["flips"] for row in report["influence"])
    identified = identified_constants(report)
    hidden = hidden_constants(joint.fake)
    assert set(identified) == set(START_KINDS)
    assert all(abs(value - hidden[kind]) <= HIDDEN_TOL_S for kind, value in identified.items()), (identified, hidden)


def test_a_flashboot_restore_of_a_pre_job_snapshot_is_priced_from_the_restored_process(sims: SimCache) -> None:
    """[AD141] prejob_restore: FlashBoot restores the process as it was right after start-up (counter 0,
    the proc_start_wall cached hours earlier) on another host, where the restore re-creates it. Each
    such start's pickup identity shows the restore, so (b) prices it from the pickup-time re-read of
    the process start, never from the cached one: C1 (b) is evaluable and passes, every endpoint within
    its tolerance, and the fitted c_new recovers the hidden one (before AD141 every fold's c_new was 0
    and C1 (b) failed by up to 172x)."""
    sim = sims.get("E0,E1,E2,E3", "prejob_restore")
    report = sim.report()
    assert c1_problems(report) == []
    b = report["c1"]["b"]
    assert b["evaluable"] is True and b["passes"] is True, b["not_evaluable_reasons"]
    rows = [e for e in report["endpoints"] if e["start_def"] == "b"]
    assert {e["arm"] for e in rows} == {"E2", "E3"} and all(e["within"] for e in rows)
    restored = [s for s in report["sessions"] if s["start_def"] == "b" and s["start_label"] == "PRE_STARTED"
                and s["arm"] == "E3"]
    assert restored and all(s["usd"] is not None and s["start_s"] < 60.0 for s in restored)
    assert any("show a restore" in n and "[AD141]" in n for n in report["notes"])
    hidden = hidden_constants(sim.fake)
    assert all(abs(f["c"][NEW] - hidden[NEW]) <= HIDDEN_TOL_S for f in b["folds"]), [f["c"] for f in b["folds"]]


def test_the_influence_covers_every_endpoint_in_scope_and_every_c1_verdict(joint: Sim) -> None:
    """[AD94] PROTOCOL 7 asks for each endpoint's leave-one-endpoint-out influence on every verdict:
    the report lists every endpoint of C1's scope (all twelve E2-E4 endpoints, judged or not) with
    (b), (a) scored the same way and the within-GPU check, each verdict without the endpoint and
    whether it flips; a flip is exactly a value that differs from the verdict with every endpoint.
    numbers.json renders the same entries."""
    report = joint.report()
    assert influence_problems(report) == []
    confirmatory = {eid for events in joint.events().values() if events[0]["arm"] in constants.CONFIRMATORY_ARMS
                    for eid in endpoints_of(events)}
    assert {entry["endpoint"] for entry in report["influence"]} == confirmatory
    assert report["c1_within_gpu"] is not None  # the within-GPU check exists, so its column is a real refit
    # numbers.json names each endpoint by its run (analysis's neutral label endpoint:<run_id>).
    label = {eid: f"endpoint:{run_id}" for run_id, events in joint.events().items() for eid in endpoints_of(events)}
    assert joint.numbers()["C1"]["influence"] == [{**entry, "endpoint": label[entry["endpoint"]]}
                                                  for entry in report["influence"]]


def test_the_reports_per_endpoint_lists_follow_the_order_rule(joint: Sim) -> None:
    """[AD95] Reconcile orders its endpoint rows, folds and influence entries by (arm, model, the
    endpoint's first run_start wall), the id only breaking ties, a key the public export's
    pseudonyms keep."""
    assert endpoint_order_problems(joint.report(), joint.events()) == []


def test_numbers_leave_e0_out_put_e1_in_the_pilot_section_and_agree_with_reconcile(joint: Sim) -> None:
    """numbers.json (schema v5): E0 enters no section [P1], E1 appears only in the Pilot section, the
    label counts are the confirmatory runs' labels, and C1 is reconcile's."""
    numbers = joint.numbers()
    report = joint.report()
    assert numbers["schema"] == analysis.SCHEMA and numbers["warnings"] == []
    assert (joint.data / "analysis" / "tables.md").is_file()
    runs = {r["run_id"]: r for r in numbers["inputs"]["runs"]}
    confirmatory = {run_id for run_id, events in joint.events().items()
                    if events[0]["arm"] in constants.CONFIRMATORY_ARMS}
    assert set(runs) == confirmatory and numbers["not_run"] == []
    pilots = [r["run_id"] for r in numbers["pilot"]["runs"]]  # in start order: the first run, then the repeat [AD163]
    assert set(pilots) == set(joint.runs_of("E1")) and [p.split("-")[1] for p in pilots] == ["schnell", "krea"]
    assert "e0-" not in json.dumps(numbers)
    assert numbers["C1"]["available"] is True and numbers["C1"]["selected"] == report["selected"]
    assert numbers["C1"]["c"] == report["c"] and numbers["C1"]["scope"] == reconcile.SCOPE_ALL
    summary = {row["name"]: row for row in numbers["C1"]["summary"]}
    for key in ("evaluable", "passes", "judged_endpoints", "judged_within"):
        assert summary["b"][key] == report["c1"]["b"][key], key
    counts = {label: n for label, n in numbers["labels"]["total"]["counts"].items() if n}
    confirmatory_events = {run_id: events for run_id, events in joint.events().items() if run_id in confirmatory}
    assert counts == dict(agreement_with_truth(confirmatory_events, joint.truth()).label_counts)
    assert numbers["labels"]["unlabelled_by_arm"] == {}
    assert numbers["regimes"]["excluded_first_start_after_create"] == len(confirmatory)
    assert numbers["code"]["at_report"] == gates.code_fingerprint(REPO).sha256


def test_the_rehearsal_computes_c2_from_e2_and_e3(joint: Sim) -> None:
    """PROTOCOL 7, C2: existing-process starts at the 60 s gap, E3 (FlashBoot on) against E2 (off),
    models pooled, each endpoint's first start left out. The 2x2 table equals what truth gives, and
    with FlashBoot resuming most 60 s starts the one-sided Fisher test supports C2."""
    c2 = joint.numbers()["C2"]
    on, off = resumed_at_gap(joint, "E3", 60.0), resumed_at_gap(joint, "E2", 60.0)
    assert c2["evaluable"] is True
    assert c2["table"] == [[on[0], on[1] - on[0]], [off[0], off[1] - off[0]]]
    assert on[0] > 0 and off[0] == 0 and c2["p_value"] <= c2["alpha"] and c2["verdict"] == "supported"


def resumed_at_gap(sim: Sim, arm: str, gap_s: float) -> tuple[int, int]:
    """(truly RESUMED, all) starts of an arm at this gap, leaving out each run's first start and
    episodes flagged for gap tolerance, host sleep or a clock step."""
    truth = {t["job_id"]: t["regime"] for t in sim.truth()}
    resumed = total = 0
    for events in sim.runs_of(arm).values():
        own = before_marker(events)
        flagged = {e["episode"] for e in only(own, "gap")
                   if e["within_tolerance"] is False or e["host_sleep_s"] or e["clock_step_s"]}
        firsts = {e["episode"] for e in only(own, "gap") if e["first_start"]}
        for e in only(own, "submit"):
            if (e["role"] == config.ROLE_START and e["gap_target_s"] == gap_s and e["episode"] not in flagged
                    and e["episode"] not in firsts):
                total += 1
                resumed += truth[e["job_id"]] == labeller.RESUMED
    return resumed, total


def test_reconcile_of_one_arm_is_a_preview_and_leaves_the_confirmatory_reconcile_alone(joint: Sim) -> None:
    """`reconcile --arm E3` is a single-arm preview (scope arm:E3, its own file, and it says so);
    report's reconcile.json, the confirmatory one, is untouched."""
    confirmatory = (joint.data / "analysis" / "reconcile.json").read_text(encoding="utf-8")
    code, console = cli(joint.data, "reconcile", "--arm", "E3")
    assert code == driver.EXIT_OK, console
    preview = json.loads((joint.data / "analysis" / "reconcile-E3.json").read_text(encoding="utf-8"))
    assert preview["scope"] == reconcile.SCOPE_ARM_PREFIX + "E3" and "single-arm preview" in console
    assert {e["arm"] for e in preview["endpoints"]} == {"E3"} and c1_problems(preview) == []
    assert (joint.data / "analysis" / "reconcile.json").read_text(encoding="utf-8") == confirmatory


def test_the_public_export_scans_clean_leaves_e0_out_and_reproduces_the_labels(joint: Sim) -> None:
    """sanitize.export_public over the rehearsal [P1]: every raw id becomes a pseudonym, the export
    scans clean, E0's runs and bills are left out while the manifest carries the first E0 run's
    confirmatory hash and the settled runs, and the exported runs give the same labels."""
    out = public_export(joint)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == sanitize.PUBLIC_SCHEMA
    assert sanitize.scan([out], PRIVATE, data_dir=joint.data) == []
    exported = sorted(d for d in (out / "runs").iterdir() if (d / "events.jsonl").is_file())
    assert len(exported) == len(joint.events()) - len(joint.runs_of("E0"))
    (e0,) = joint.runs_of("E0").values()
    assert manifest["first_e0_protocol_confirmatory_sha256"] == e0[0]["protocol_confirmatory_sha256"]
    assert set(manifest["settled_runs"]) == {r["run_id"] for r in joint.ledger().runs if r["arm"] != "E0"}
    text = "\n".join((d / "events.jsonl").read_text(encoding="utf-8") for d in exported)
    raw_ids = created_endpoints(joint) | {t["job_id"] for t in joint.truth()} | {t["worker_id"] for t in joint.truth()}
    assert not [raw for raw in raw_ids if raw and raw in text]  # every raw id became a pseudonym
    assert reconcile.load_bills([out / "bills"])  # the public bills reload without their raw text
    private = {run_id: labels for run_id, labels in labels_of(joint.events()).items() if not run_id.startswith("e0-")}
    public = labels_of({d.name: list(read_jsonl(d / "events.jsonl")) for d in exported})
    assert sorted(public.values()) == sorted(private.values())


def test_report_over_the_public_export_reproduces_the_confirmatory_results(joint: Sim) -> None:
    """[P1, AD20, AD52] `report --data-dir <export>`: the driver recognises the public export (its v3
    manifest), takes the runs from runs/ and the settled runs from the manifest, and reproduces the
    private reconcile (the fitted constants, C1 (b)) and numbers.json's label totals and C2."""
    out = public_export(joint)
    code, console = cli(out, "report")
    assert code == driver.EXIT_OK, console
    public = json.loads((out / "analysis" / "reconcile.json").read_text(encoding="utf-8"))
    private = joint.report()
    assert public["scope"] == private["scope"] and public["c"] == pytest.approx(private["c"])
    for key in ("evaluable", "passes", "judged_endpoints", "judged_within"):
        assert public["c1"]["b"][key] == private["c1"]["b"][key], key
    numbers = json.loads((out / "analysis" / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["warnings"] == [] and numbers["labels"]["total"] == joint.numbers()["labels"]["total"]
    assert numbers["C2"]["table"] == joint.numbers()["C2"]["table"]


def test_stop_reasons_and_deviation_kinds_match_the_architecture_lists() -> None:
    assert tuple(guards.STOP_REASONS) == tuple(constants.STOP_REASONS) == STOP_REASONS
    assert driver.DEVIATION_KINDS == constants.DEVIATION_KINDS == frozenset(DEVIATION_KINDS)
    assert tuple(constants.MARKER_REASONS) == MARKER_REASONS
    assert sorted(driver.SIMULATE_SKIPS) == SIMULATE_GATES_SKIPPED


# =============================================================================================
# Spend: the final bound against the simulated GPU bill, scenario by scenario (E1)


SPEND_SCENARIOS = [name for name in fake_runpod.scenario_names() if name not in RESIDUAL + PER_LONG_GAP]


def test_the_simulator_names_every_scenario_the_sweep_covers() -> None:
    """[AD90, AD159] 86 named scenarios: the spend check covers every one but the residual ones and the
    two asserted per long gap, the two parked_started variants and the pilot's rows included."""
    names = fake_runpod.scenario_names()
    assert len(names) == len(set(names)) == SCENARIO_COUNT
    assert set(PARKED_STARTED + PILOT_ROWS) <= set(SPEND_SCENARIOS) and set(LABELS_REPORTED) <= set(names)
    assert set(RESIDUAL + PER_LONG_GAP + KEPT_ALIVE_READ_AS_RESUMED_SCENARIOS) <= set(names)


@pytest.mark.parametrize("scenario", SPEND_SCENARIOS)
def test_the_final_spend_bound_is_at_or_above_the_simulators_bill(sims: SimCache, scenario: str) -> None:
    """PROTOCOL 6 and ARCHITECTURE "Sweep": in every scenario but the residual ones, each run's final
    bound (the spend event with final: true, logged once after its teardown) is at or above what the
    simulator billed its endpoints for GPU time, and the ledger's observed figure is that bound. The
    worker term is rebuilt from the run's own polls and the rounding term from its jobs, so the
    interval rule is checked exactly, whatever the margin. A run whose bill passes the bound check
    sets no bound_check_failed marker."""
    sim = sims.get("E1", scenario)
    by_run = sim.events()
    assert by_run, sim.console
    assert_labels_agree_by_the_documented_cases(sim, scenario)
    ledger = {r["run_id"]: r for r in sim.ledger().runs}
    markers = sim.ledger().markers
    for run_id, (bound, bill) in bound_and_bill(by_run, sim.truth_runs()).items():
        events = by_run[run_id]
        assert _run_problems(events) == []
        assert ledger[run_id]["observed_worst_usd"] == bound
        assert bound >= bill, (run_id, bound, bill)
        assert not [m for m in markers if m["reason"] == "bound_check_failed" and m["run_id"] == run_id]
        final, worst = final_spend(events), events[0]["worst_rate_usd_s"]
        assert final["rounding_usd"] == pytest.approx(rounded_jobs(events) * constants.ROUNDING_S * worst, rel=1e-12)
        assert final["worker_usd"] == pytest.approx(worker_seconds_from_polls(events) * worst + final["steady_idle_usd"],
                                                    rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("scenario", [name for name in RESIDUAL if name != "teardown_unfinished"])
def test_a_residual_scenario_sets_the_bound_check_marker_exactly_when_its_bill_exceeds_the_tolerance(
        sims: SimCache, scenario: str) -> None:
    """PROTOCOL 6 "Residual risks": these misses are reported, not asserted; the bills catch them. Each
    run still logs one final bound, and its bills read at +2 h set the bound_check_failed marker
    exactly when the GPU bill exceeds the bound by more than the bound check's tolerance [AD17]."""
    sim = sims.get("E1", scenario)
    (run_id,) = sim.events()
    assert_labels_agree_by_the_documented_cases(sim, scenario)
    bound, bill = bound_and_bill(sim.events(), sim.truth_runs())[run_id]
    failed = bill > bound + bound_check_tolerance(bound)
    markers = [m for m in sim.ledger().markers if m["reason"] == "bound_check_failed" and m["run_id"] == run_id]
    assert bool(markers) is failed, (bound, bill)
    assert (sim.code == driver.EXIT_OK) is (not failed and stop_reason(sim.run_events()) is None)


@pytest.mark.parametrize("scenario", PER_LONG_GAP)
@pytest.mark.parametrize("arms, model", [("E1", None), ("E3", "schnell")])
def test_steady_idle_is_established_in_every_long_gap(sims: SimCache, scenario: str, arms: str,
                                                      model: str | None) -> None:
    """[AD64, AD159] A worker kept alive listed IDLE on a platform that never shows its container
    clock: in every long gap (longer than the idle timeout + 2 s + STEADY_IDLE_S + two 40 s intervals)
    steady IDLE is established and W charges one worker from the job's end to the end of the stretch;
    in no_scale_down_idle_absent the stretch ends in the run's first long gap with its no_scale_down
    stop. In the shorter gaps the kept-alive worker serves the next start before steady IDLE can be
    established, so the run's margin (bill - bound) may reach the kept-alive time of those gaps at the
    worst rate, never more."""
    sim = sims.get(arms, scenario, model=model)
    (run_id, events), = sim.events().items()
    assert_labels_agree_by_the_documented_cases(sim, scenario)
    findings = long_gap_findings(events, sim.truth_runs())
    assert findings, "the run has no long gap"
    assert all(f["established"] and f["covered"] for f in findings), findings
    if scenario == "no_scale_down_idle_absent":
        assert stop_reason(events) == "no_scale_down" and findings[0]["stopped_here"] and len(findings) == 1
    else:
        assert stop_reason(events) is None
    bound, bill = bound_and_bill(sim.events(), sim.truth_runs())[run_id]
    assert bill - bound <= short_gap_allowance_usd(events) + 1e-9, (bound, bill, short_gap_allowance_usd(events))


@pytest.mark.parametrize("scenario", PILOT_ROWS)
@pytest.mark.parametrize("arms, model", [("E1", None), ("E3", "schnell")])
def test_a_worker_parked_as_e1_saw_it_stops_no_run_and_stretches_no_session(sims: SimCache, scenario: str, arms: str,
                                                                            model: str | None) -> None:
    """[AD159, AD160] The first E1 run (2026-12-10) stopped `no_scale_down` in its 600 s gap: a
    scaled-down worker is listed IDLE without its clock from the stop on, which steady IDLE read as a
    worker kept alive. And a resumed container's clock lies ahead of the poll by its age, which the
    drain extension took for running time when the row was listed THROTTLED with it. With those rows
    every run completes, every label agrees with truth, steady IDLE charges nothing, the bound covers
    the bill, and the last session gains no more than the drain polls can show."""
    sim = sims.get(arms, scenario, model=model)
    assert sim.code == driver.EXIT_OK, sim.console
    (run_id, events), = sim.events().items()
    assert stop_reason(events) is None and only(before_marker(events), "run_end")[0]["status"] == "completed"
    assert_labels_agree_by_the_documented_cases(sim, scenario)
    assert final_spend(events)["steady_idle_usd"] == 0.0
    assert_bound_covers_bill(sim.events(), sim.truth_runs())
    own = before_marker(events)
    ahead = [row for e in usable_polls(own) for row in e["workers"] if workerstate.clock_ahead(row, e["t_recv"])]
    assert bool(ahead) is (scenario != "pilot_rows_cold"), "the scenario must show a resumed container's clock"
    idle = costmodel.idle_timeout_from_events(own)
    last = costmodel.sessions_from_events(events, labeller.label_jobs(own, idle))[-1]
    assert last.drain_extension_s <= 10.0


# =============================================================================================
# Stop rules and faults: each ends in a clean stop with teardown, a refusal before any create, or a
# completed run that records what happened


@pytest.mark.parametrize("scenario", ["default", "prestage_clock", "prestage_brief_idle"])
@pytest.mark.parametrize("arm", ["E0", "E1"])
def test_no_run_stops_before_its_first_job_in_the_stock_and_pre_staging_scenarios(sims: SimCache, arm: str,
                                                                                  scenario: str) -> None:
    """[AD7, AD30, AD35] A stopped container's row is listed THROTTLED, so it is never awake, and a
    row awake for less than ADVANCE_WINDOW_S (the 3-10 s IDLE end of pre-staging in
    prestage_brief_idle) is never confirmed awake: no run stops before its first job, and E0, which
    submits no job, does not stop at all."""
    sim = sims.get(arm, scenario)
    assert sim.code == driver.EXIT_OK, sim.console
    for events in sim.events().values():
        assert not stop_before_first_job(events) and stops_of(events) == []


def test_a_lost_create_answer_is_resolved_by_adopting_the_exact_name(sims: SimCache) -> None:
    sim = sims.get("E1", "create_timeout")
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    events = before_marker(sim.run_events())
    (pending,) = only(events, "create_pending")
    (unknown,) = only(events, "create_unknown")
    (created,) = only(events, "endpoint_created")
    assert unknown["resolution"] == "adopted" and unknown["name"] == pending["name"] == created["name"]
    assert created["resolved_by"] == "relist"
    # After adopting, the driver GETs the endpoint, so the log holds the redacted object a 201 gives.
    assert created["response_form"] == "object"
    assert created["response"]["name"] == pending["name"] and created["response"]["env"]
    posts = [r for r in sim.fake.request_log if r["method"] == "POST" and r["path"] == "/v2/serverless"]
    assert [r["status"] for r in posts] == [None]  # one POST, its answer lost, never retried blindly


@pytest.mark.parametrize("scenario", ["storm_429", "storm_over_resumes"])
def test_a_429_storm_of_fifteen_minutes_stops_the_run_as_throttled(sims: SimCache, scenario: str) -> None:
    """[S13] storm_429 throttles the management API for 900 s after the 30th request with Retry-After
    600 s: the worker polls are blocked for more than THROTTLE_STOP_S (600 s), each one a workers event
    with http_status 429 counted as workers_max, and the run stops `throttled` (a listed re-attempt
    cause); teardown still proves the deletion."""
    sim = sims.get("E1", scenario)
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "throttled")
    events = before_marker(sim.run_events())
    blocked = [e for e in only(events, "workers") if e["http_status"] == 429]
    assert blocked and all(e["workers"] is None and not e["status_unreliable"] for e in blocked)
    (stop,) = only(events, "stop")
    first = blocked[0]["t_recv"]
    assert stop["t_wall"] - first > constants.THROTTLE_STOP_S
    assert not [e for e in usable_polls(events) if first <= e["t_recv"] < stop["t_wall"]]
    assert_bound_covers_bill(sim.events(), sim.truth_runs())


def test_a_storm_that_outlasts_teardown_leaves_the_exact_teardown_command(tmp_path: Path) -> None:
    """Teardown gives up after its five tries and the run ends `error` with the exact command and a
    teardown_incomplete marker; simulate's own `teardown --run` is throttled too and says so (it
    returns, it never hangs). Once the storm is over, the owner's keyed `teardown --run` (from the
    data folder's own repository root [L4]) finishes the job. The run's final spend event still
    closes its bound, and that bound covers the bill."""
    keyed_root = tmp_path / "keyed"
    storm = replace(fake_runpod.SCENARIOS["all_cold"], name="storm_5000s",
                    faults=Faults(storm_429=(30, 5000.0, 600.0)))
    keyed_root.mkdir()
    sim = simulate(tmp_path, "E1", scenario=storm, data=keyed_root / "root" / "data")
    assert sim.code == driver.EXIT_FAILED
    assert "teardown --run failed" in sim.err or "unfinished" in sim.out
    events = sim.run_events()
    (state,) = sim.states()
    own = before_marker(events)
    assert [e["status"] for e in own if e["type"] == "run_end"] == ["error"]
    incomplete = [e for e in only(own, "deviation") if e["kind"] == "teardown_incomplete"]
    assert len(incomplete) == 1 and f"teardown --run {state.run_id}" in incomplete[0]["detail"]
    assert state.status == "error" and len(state.alive_ids()) == 1
    (run,) = sim.ledger().runs
    assert run["status"] == "error" and run["observed_worst_usd"] == final_spend(events)["observed_usd"]
    assert [m["reason"] for m in sim.ledger().unacked_markers()] == ["teardown_incomplete"]

    sim.fake.sim_clock.advance(3 * 3600.0)
    keyed = KeyedBench(keyed_root, fake=sim.fake, clock=sim.fake.sim_clock)
    assert keyed.main("teardown", "--run", state.run_id) == driver.EXIT_OK, keyed.err.getvalue()
    (state,) = sim.states()
    events = sim.run_events()
    assert architecture_problems(events, state.run_id) == []
    assert_deleted_with_404_proof(state, events, sim.fake)
    assert_bound_covers_bill(sim.events(), sim.truth_runs())


def assert_cuda_fault_pause(events: list[dict[str, Any]]) -> dict[str, Any]:
    """One cuda_fault job, then one cuda_fault_pause deviation, then the next submit no sooner than
    the pause (30 s + 10 s) after that job's terminal answer; that next job runs cleanly on a new
    process, and no job ever reached the exiting process (no process_faulted). Returns the next
    job's job_done."""
    done = only(events, "job_done")
    failures = [failure_type(e) for e in done]
    assert failures.count("cuda_fault") == 1 and "process_faulted" not in failures, failures
    fault_at = failures.index("cuda_fault")
    fault, nxt = done[fault_at], done[fault_at + 1]
    (pause,) = [e for e in only(events, "deviation") if e["kind"] == "cuda_fault_pause"]
    (submit,) = [e for e in only(events, "submit") if e["job_seq"] == nxt["job_seq"]]
    assert fault["seq"] < pause["seq"] < submit["seq"]
    assert submit["submit_wall"] >= fault["client_terminal_wall"] + cuda_fault_pause_s()
    assert proc_uuid(nxt) not in (None, proc_uuid(fault)) and failure_type(nxt) is None
    assert nxt["status"] == "COMPLETED" and nxt["output"]["job"]["jobs_served_before"] == 0
    return nxt


def test_a_cuda_fault_pauses_the_driver_so_the_next_job_reaches_a_new_process(sims: SimCache) -> None:
    """PROTOCOL 6 [HD1]: the handler exits 30 s after a CUDA fault, so the driver waits that delay plus
    CUDA_FAULT_PAUSE_MARGIN_S before the next submit. The serving worker shows UNHEALTHY while it
    restarts, so the next job is an UNHEALTHY_RESTART (truth agrees)."""
    sim = sims.get("E1", "cuda_fault")
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    events = before_marker(sim.run_events())
    nxt = assert_cuda_fault_pause(events)
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and agreement.allowed == {} and agreement.modifiers_wrong == []
    labels = {label.job_seq: label.label for label in labeller.label_jobs(events, costmodel.idle_timeout_from_events(events))}
    assert labels[nxt["job_seq"]] == labeller.UNHEALTHY_RESTART


def test_one_cuda_fault_in_an_e2_episode_pauses_the_driver_and_the_run_completes(sims: SimCache) -> None:
    """PROTOCOL 6: E2 sends three warm jobs one after another, and the pause after the cuda_fault sends
    the next warm job to a new process instead of the exiting one, so no process_faulted follows, no
    consecutive-failure stop fires, and every scheduled job runs."""
    sim = sims.get("E2", "cuda_fault", model="schnell")
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    events = before_marker(sim.run_events())
    done = only(events, "job_done")
    assert len(done) == sum(len(ep.roles) for ep in config.schedule(PLAN.arms["E2"], PLAN))
    assert [failure_type(e) for e in done] == [None, "cuda_fault"] + [None] * (len(done) - 2)
    nxt = assert_cuda_fault_pause(events)
    assert nxt["job_seq"] == done[2]["job_seq"]
    assert [e for e in only(events, "submit") if e["job_seq"] == nxt["job_seq"]][0]["role"] == "warm"


@pytest.mark.parametrize("scenario, kind, stage", [("startup_failure", "startup_failed", "model_load"),
                                                   ("refusal", "refused", "safety_check")])
def test_a_fatal_failure_type_stops_the_run_at_once(sims: SimCache, scenario: str, kind: str, stage: str) -> None:
    """PROTOCOL 6: a refusal and a start-up failure stop the run at once with fatal_failure. Both
    outputs are the bench handler's (its schema and its payload hash), so the output-identity rule
    [S16] does not take them for another handler's."""
    sim = sims.get("E1", scenario)
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "fatal_failure")
    events = before_marker(sim.run_events())
    (done,) = only(events, "job_done")  # nothing is submitted after the first failure
    assert len(only(events, "submit")) == 1
    assert done["status"] == "COMPLETED" and failure_type(done) == kind and done["failure"]["stage"] == stage
    assert done["output"]["proc"]["handler_sha256"] == events[0]["handler_sha256"]


def handler_built_outputs(kind: str, nowhere: Path) -> type[fake_runpod.FakeRunPod]:
    """A FakeRunPod whose workers answer every job they pick up with an output the bench handler
    itself builds [AD87], from fake_runpod.handler_module() (the file the payload carries, so its
    handler_sha256() is the payload's hash): "handler_bug", the bare fallback with the job's pickup
    time; "not_ready", what handle() answers before start-up (a stand-in BenchProcess with
    minimal_proc() and the standing not_ready failure, read at the fake's pickup time, with no /proc
    to read, its end time the fake's); "null_hash", the bare fallback whose hash could not be
    computed. Everything else (timing, rows, bills) is the fake's own."""
    handler = fake_runpod.handler_module()

    class HandlerBuilt(fake_runpod.FakeRunPod):
        def _pickup(self, ep: Any, job: Any, at: float) -> None:
            super()._pickup(ep, job, at)
            if job.output is None:  # a job that times out has no output
                return
            pickup = job.output["job"]["pickup_wall"]
            if kind == "not_ready":
                failure = handler.make_failure("not_ready", stage="startup", message="start-up has not finished")
                process = handler.BenchProcess(handler.minimal_proc(), None, standing_failure=failure,
                                               now_pair=lambda: (pickup, None), proc_root=str(nowhere))
                output = process.handle({"input": json.loads(json.dumps(job.input))})
                output["job"]["end_wall"] = output["failure"]["end_wall"] = job.output["job"]["end_wall"]
            else:
                output = handler.bare_handler_bug(pickup)
                if kind == "null_hash":
                    output["proc"]["handler_sha256"] = None
            job.output = output

    return HandlerBuilt


@pytest.mark.parametrize("kind, reason, jobs", [
    ("refusal", "fatal_failure", 1), ("handler_bug", "fatal_failure", 1),
    ("not_ready", "consecutive_failures", G.max_consecutive_failures), ("null_hash", "handler_mismatch", 1)])
def test_every_output_the_handler_builds_stops_by_its_failure_type(tmp_path: Path, kind: str, reason: str,
                                                                   jobs: int) -> None:
    """[AD87] Every output the bench handler builds carries proc.handler_sha256, the refusing
    process's, the bare handler_bug fallback's and the not_ready answer's included, so run step 16g's
    output-identity rule [S16] (still first) recognises each as the bench's and the run stops by the
    failure type (PROTOCOL 6): a refusal (the fake's own refusing process) and a bare handler_bug
    are fatal, at the first job; not_ready is not fatal and counts as a failed job, so the run stops
    `consecutive_failures` after max_consecutive_failures of them. An output whose hash really is
    null still stops handler_mismatch."""
    nowhere = tmp_path / "no-proc"
    if kind == "refusal":
        sim = simulate(tmp_path, "E1", scenario="refusal")
    else:
        sim = simulate(tmp_path, "E1", fake_base=handler_built_outputs(kind, nowhere))
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", reason)
    events = before_marker(sim.run_events())
    done = only(events, "job_done")
    assert len(done) == len(only(events, "submit")) == jobs
    expected = {"refusal": "refused", "null_hash": "handler_bug"}.get(kind, kind)
    assert all(e["status"] == "COMPLETED" and failure_type(e) == expected for e in done), done
    hashes = {e["output"]["proc"]["handler_sha256"] for e in done}
    assert hashes == ({None} if kind == "null_hash" else {events[0]["handler_sha256"]})


@pytest.mark.parametrize("scenario", ["crash_loop", "crash_unhealthy_10", "crash_running_60"])
def test_a_crash_loop_listed_awake_stops_the_run_by_the_pickup_stall(sims: SimCache, scenario: str) -> None:
    """[S11, AD35] A crash loop whose rows are listed RUNNING or UNHEALTHY is confirmed awake by two
    usable polls at least ADVANCE_WINDOW_S apart while the job is IN_QUEUE, so its stall clock starts
    at P0 after the submit and the run stops `pickup_stall` start_max_s + PICKUP_STALL_EXTRA_S later,
    before the 600 s UNHEALTHY backstop; the open job is cancelled before teardown."""
    sim = sims.get("E1", scenario)
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "pickup_stall")
    events = before_marker(sim.run_events())
    (submit,), (stop,), (done,) = only(events, "submit"), only(events, "stop"), only(events, "job_done")
    stall = PLAN.models["schnell"].start_max_s + constants.PICKUP_STALL_EXTRA_S
    waited = stop["t_wall"] - submit["submit_wall"]
    assert stall < waited <= stall + constants.ADVANCE_WINDOW_S + 2 * SLOW_POLL_MAX_S
    assert done["status"] == "CANCELLED" and done["pickup_seen"] is False
    # [AD124] the unbilled crash-loop listings prove no RUNNING time: the settled bill meets the floor
    assert [m for m in sim.ledger().markers if m["reason"] == "bill_below_floor"] == []


@pytest.mark.parametrize("scenario", ["crash_flapping_10", "crash_flapping_60"])
def test_a_flapping_crash_loop_stops_for_a_listed_cause(sims: SimCache, scenario: str) -> None:
    """[AD35, AD65] Flapping between UNHEALTHY and THROTTLED between its boots, a crash loop is stopped
    by the UNHEALTHY rule (unhealthy) unless a confirmed pair lets pickup_stall fire first: either way
    a listed re-attempt cause, with a proven teardown."""
    sim = sims.get("E1", scenario)
    assert sim.code == driver.EXIT_FAILED
    reason = stop_reason(sim.run_events())
    assert reason in ("unhealthy", "pickup_stall") and reason in constants.REATTEMPT_STOP_REASONS
    assert_clean_end(sim, "stopped", reason)


def test_a_crash_loop_listed_throttled_runs_to_the_capacity_censor(sims: SimCache) -> None:
    """[AD69] crash_throttled_10: boots of 10 s, listed THROTTLED between them, confirm no awake pair,
    so its starts end at the capacity censor and the run stops `censored_twice` (2 x 45 min, inside
    the spend guard). Shown on E2: on E1, whose $1.00 cap holds about one 45 min wait at the worst
    rate (the boots are RUNNING and the stopped container's frozen clock is up, so W counts most of
    the wait), the second start meets admit_denied first, also a listed cause."""
    sim = sims.get("E2", "crash_throttled_10", model="schnell")
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "censored_twice")
    events = before_marker(sim.run_events())
    censored = [e for e in only(events, "job_done") if e["censored"]]
    assert len(censored) == 2 and all(not e["pickup_seen"] for e in censored)
    assert_bound_covers_bill(sim.events(), sim.truth_runs())


def test_a_worker_on_an_excluded_gpu_type_stops_the_run(sims: SimCache) -> None:
    sim = sims.get("E1", "excluded_gpu")
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "unexpected_gpu")
    events = before_marker(sim.run_events())
    excluded = set(PLAN.gpus["A40"].excluded_types)
    rows = [row for e in only(events, "workers") for row in e["workers"] or []]
    assert any(row["status"] == "RUNNING" and row["gpuTypeId"] in excluded for row in rows)
    assert all(t in only(events, "stop")[0]["detail"] for t in excluded)


def test_a_worker_that_never_scales_down_is_kept_alive_in_the_short_gap_and_stopped_in_the_long_one(
        sims: SimCache) -> None:
    """PROTOCOL 3.6 rule 2 and 6, the scale-down rule [AD35]. The serving worker stays RUNNING: E1's
    60 s gap ends with a KEPT_ALIVE start (as truth says), and in the 600 s gap the first usable poll
    more than idle timeout + 2 s + scale_down_stop_s after the last job ended, with the row confirmed
    awake, stops the run with no_scale_down: at most one slow interval (40 s [AD81]) after that
    threshold, long before the spend cap would. Teardown follows with its 404 proof; the final bound
    stays far below the cap and at or above the bill."""
    sim = sims.get("E1", "no_scale_down")
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "no_scale_down")
    events = before_marker(sim.run_events())
    (stop,) = only(events, "stop")
    last_done = only(events, "job_done")[-1]
    submit = {e["job_seq"]: e for e in only(events, "submit")}[last_done["job_seq"]]
    threshold = PLAN.arms["E1"].idle_timeout_s + constants.IDLE_TOLERANCE_S + G.scale_down_stop_s
    idle_for = stop["t_wall"] - job_end(last_done, submit["submit_wall"])
    assert threshold < idle_for <= threshold + SLOW_POLL_MAX_S + 1.0, idle_for
    assert "teardown drain poll" not in stop["detail"]
    assert [e["episode"] for e in only(events, "submit") if e["role"] == "start"] == [0, 1]  # stopped in the 600 s gap
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and agreement.allowed == {}
    idle = costmodel.idle_timeout_from_events(events)
    labels = labeller.label_jobs(events, idle)
    kept = [label for label in labels if label.job_seq == only(events, "submit")[3]["job_seq"]]
    assert [label.label for label in kept] == [labeller.KEPT_ALIVE]
    # PROTOCOL 3.7 [M10, AD5]: the KEPT_ALIVE start continues its session, whose gap is billed in
    # full, and the drain polls that list the worker RUNNING past its due stop extend the session's
    # tail.
    deleted = [e for e in sim.run_events() if e["type"] == "endpoint_deleted"]
    (session,) = costmodel.sessions_from_events(events + deleted, labels, idle)
    (cost,) = costmodel.price_sessions([session], costmodel.rates_from_events(events), idle, "b", sim.fake.scenario.c_new)
    gap = {e["job_seq"]: e["output"]["job"]["since_prev_job_end_s"] for e in only(events, "job_done")}
    assert cost.kept_alive_s == pytest.approx(gap[kept[0].job_seq], abs=1e-6)
    assert session.drain_extension_s > 0 and cost.drain_extension_s == session.drain_extension_s
    final, cap = final_spend(events), events[0]["caps"]["cap_usd"]
    assert final["observed_usd"] < cap / 3
    assert_bound_covers_bill(sim.events(), sim.truth_runs())


@pytest.mark.parametrize("arms, model", [("E1", None), ("E3", "schnell")])
def test_a_kept_alive_idle_worker_with_a_clock_fires_the_scale_down_rule_in_time(sims: SimCache, arms: str,
                                                                                  model: str | None) -> None:
    """[AD35] kept_alive_idle_clock: after each job the worker stays listed IDLE with a refreshing
    clock for 900 s past its idle timeout. It is awake (an advancing clock) and confirmed by two polls
    40 s apart, so no_scale_down fires in the first gap that outlasts the threshold (job end + idle
    timeout + 2 s + scale_down_stop_s) + ADVANCE_WINDOW_S + two poll intervals, no later than that
    time: E1's 600 s gap, E3's first 3,600 s gap."""
    sim = sims.get(arms, "kept_alive_idle_clock", model=model)
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "no_scale_down")
    events = sim.run_events()
    idle = costmodel.idle_timeout_from_events(before_marker(events))
    (gap,) = [g for g in gaps_of(events) if g.stop is not None]
    first_long = next(g for g in gaps_of(events)
                      if g.target_s > idle + constants.IDLE_TOLERANCE_S + G.scale_down_stop_s
                      + constants.ADVANCE_WINDOW_S + 2 * SLOW_POLL_MAX_S)
    assert gap.episode == first_long.episode
    assert gap.stop["t_wall"] <= scale_down_deadline(gap, idle), (gap.stop["t_wall"] - gap.job_end)


@pytest.mark.parametrize("scenario", ["capacity_cycle", "censored_cycle"])
def test_parked_rows_rotating_every_10_s_make_no_false_cold_pull_and_cost_no_credit(sims: SimCache,
                                                                                   scenario: str) -> None:
    """[AD40, AD41, AD61] Under the `cycle` flap (parked rows rotate IDLE, THROTTLED, INITIALIZING,
    10 s each) every start waits THROTTLED for capacity: no start is labelled COLD_PULL that truth
    does not call COLD_PULL, and no job never picked up loses close-out credit to a false
    INITIALIZING stretch (no parked row is listed INITIALIZING with a startedAt through 120 s of its
    records), so no censored_cycle run stops with spend_cap."""
    sim = sims.get("E1", scenario)
    agreement = label_agreement(sim)
    assert agreement.false_cold_pull == []
    for events in sim.events().values():
        findings = never_picked_up_findings(events)
        assert not [f for f in findings if f["false_stretch"] or f["uncredited_s"] > 0.0], findings
        assert stop_reason(events) != "spend_cap"
    if scenario == "censored_cycle":
        assert stop_reason(sim.run_events()) == "censored_twice"
        assert len(never_picked_up_findings(sim.run_events())) == 2


@pytest.mark.parametrize("scenario", PARKED_STARTED)
def test_the_parked_started_cycle_variants_report_their_figures(sims: SimCache, scenario: str,
                                                                record_property: Any) -> None:
    """[AD90] capacity_cycle_parked_started and censored_cycle_parked_started test the case AD78 was
    written for: the parked rows carry a startedAt and no container clock (never up, never possibly
    billing), and the start waiting for capacity is listed INITIALIZING with a startedAt, rotating
    with them. They report, never assert: the false-COLD_PULL share, AD41's uncredited time per start
    never picked up, how many such starts had an INITIALIZING-with-startedAt stretch of at least
    120 s, and the stop counts (here E1 at SEED; the integrator's sweep gives every arm at seeds
    0-2). Their label agreement is reported too (LABELS_REPORTED). Only the figures' existence and
    the events table are checked; the spend bound is asserted with every scenario's above."""
    sim = sims.get("E1", scenario)
    figures = cycle_figures(sim.events(), sim.truth(), refused=len(sim.refused()))
    record_property(f"AD90 {scenario} E1 seed {SEED}", json.dumps(figures, sort_keys=True))
    print(f"[AD90] {scenario} E1 seed {SEED}: {json.dumps(figures, sort_keys=True)}")
    assert set(figures) >= {"false_cold_pull_share", "uncredited_s_per_start", "starts_with_stretch_ge_120s", "stops"}
    assert sum(figures["stops"].values()) == len(sim.events())
    for run_id, events in sim.events().items():
        assert architecture_problems(events, run_id) == []


def test_jobs_lost_to_the_ttl_count_as_censored_starts(sims: SimCache) -> None:
    """[S17, AD12] ttl_expiry: every start waits 20-25 min for capacity and the platform deletes the
    job after 10 min; a start closed as lost before pickup counts toward the two-start limit (a job
    lost after its pickup counts as a failed job instead), so the run stops `censored_twice`, with a
    proven teardown."""
    sim = sims.get("E1", "ttl_expiry")
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "censored_twice")
    events = before_marker(sim.run_events())
    roles = {e["job_seq"]: e["role"] for e in only(events, "submit")}
    counted = [e for e in only(events, "job_done") if (e["fate"] == "lost" or e["censored"]) and not e["pickup_seen"]
               and roles[e["job_seq"]] == config.ROLE_START]
    assert len(counted) == 2
    # The expired starts have no regime; a start lost after its pickup left no in-worker facts.
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and set(agreement.allowed) <= {NEVER_PICKED_UP, NO_JOB_FACTS}


def projection_and_reserve(plan: config.Plan, arm_id: str, model_key: str) -> tuple[float, float]:
    """What preflight compares with the cap, computed apart from the driver: the run's projected worst
    case (costmodel.projected_run over the schedule, with the pre-stage term while bill_initializing
    is true [AD15]) and the teardown-drain reserve (teardown_drain_s), both at the worst rate of the
    arm's pools in the simulator's catalog."""
    arm, g = plan.arms[arm_id], plan.global_
    catalog = [dict(row) for row in fake_runpod.CATALOG_GPUS]
    gpu = plan.gpus[arm.gpu]
    _, _, worst = costmodel.pool_rates(catalog, bodies.pool_types(gpu, catalog), bodies.allowed_types(gpu, catalog))
    projection = costmodel.projected_run(config.schedule(arm, plan), plan.models[model_key], arm.idle_timeout_s,
                                         worst, g.projection_margin, g.noop_max_s,
                                         prestage_s=g.prestage_s if g.bill_initializing else 0.0)
    return projection.usd, g.teardown_drain_s * worst


def test_an_arm_cap_below_the_projection_is_refused_before_any_create(tmp_path: Path) -> None:
    plan = plan_copy(tmp_path, arms={"E1": {"cap_usd": 0.05}})
    sim = simulate(tmp_path, "E1", plan_path=plan)
    assert sim.code == driver.EXIT_FAILED
    assert "preflight check 'budget' failed" in sim.out
    assert_refused_before_create(sim.fake, sim.data)


def test_a_cap_that_holds_the_projection_but_not_the_drain_reserve_is_refused_at_preflight(tmp_path: Path) -> None:
    """PROTOCOL 6: preflight refuses a run whose projected worst case (pre-stage term included [AD15])
    plus the teardown-drain reserve exceeds the cap, before anything is created or recorded."""
    plan_path = plan_copy(tmp_path, arms={"E1": {"cap_usd": 0.66}})
    projection, reserve = projection_and_reserve(config.load_plan(plan_path), "E1", "schnell")
    assert projection < 0.66 < projection + reserve
    sim = simulate(tmp_path, "E1", plan_path=plan_path)
    assert sim.code == driver.EXIT_FAILED
    assert "preflight check 'budget' failed" in sim.out and "teardown-drain reserve" in sim.out
    assert_refused_before_create(sim.fake, sim.data)


def test_a_job_that_would_use_up_the_drain_reserve_is_refused_before_submit(tmp_path: Path) -> None:
    """PROTOCOL 6: before each submit, the bound plus the job's pre-registered worst case plus the
    drain reserve must fit the cap. The plan copy has no pre-stage term (bill_initializing false), so
    a $0.145 cap holds the projection and the reserve and preflight passes; but every start
    crash-restarts twice before it serves (unhealthy_restart), so the starts outrun the 40 s
    start_max_s the projection assumed, and a later job is refused before submit (admit_denied), with
    the reserve the part that tips it. The refused job is never sent, and the bound stays within the
    cap and at or above the bill."""
    plan_path = spend_cap_plan(tmp_path)
    projection, reserve = projection_and_reserve(config.load_plan(plan_path), "E1", "schnell")
    assert projection + reserve <= 0.145
    sim = simulate(tmp_path, "E1", scenario="unhealthy_restart", plan_path=plan_path)
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "admit_denied")
    events = before_marker(sim.run_events())
    (stop,) = only(events, "stop")
    admit = events[events.index(stop) - 1]  # the admit check logs its spend line, then refuses
    cap = events[0]["caps"]["cap_usd"]
    assert admit["type"] == "spend" and admit["exposure_usd"] is not None and admit["cap_usd"] == cap
    assert admit["drain_reserve_usd"] == pytest.approx(reserve, rel=1e-9)
    asked = admit["observed_usd"] + admit["exposure_usd"]
    assert asked <= cap < asked + admit["drain_reserve_usd"]
    done = only(events, "job_done")
    assert done and len(only(events, "submit")) == len(done)  # the refused job was never sent
    assert final_spend(events)["observed_usd"] <= cap
    assert_bound_covers_bill(sim.events(), sim.truth_runs())


@pytest.mark.parametrize("scenario", ["hung_job", "cancel_ignored"])
def test_a_hung_job_driven_into_the_spend_cap_is_billed_within_the_cap(tmp_path: Path, scenario: str) -> None:
    """ARCHITECTURE "Sweep": a job hung from its submit (TIMED_OUT only at its 900 s executionTimeout)
    drives the bound into the cap: the run stops `spend_cap`, cancels the job (cancel_ignored: the
    cancel is answered IN_PROGRESS and the job runs on until the DELETE stops it), drains and
    deletes; the simulated bill stays within the cap and below the final bound."""
    sim = simulate(tmp_path, "E1", scenario=scenario, plan_path=spend_cap_plan(tmp_path))
    assert sim.code == driver.EXIT_FAILED
    assert_clean_end(sim, "stopped", "spend_cap")
    (run_id,) = sim.events()
    bound, bill = bound_and_bill(sim.events(), sim.truth_runs())[run_id]
    cap = sim.run_events()[0]["caps"]["cap_usd"]
    assert bill <= cap and bill <= bound, (bill, bound, cap)


@pytest.mark.parametrize("scenario", ["all_cold", "flashboot_resumes", "capacity", "cold_pull", "unhealthy_restart",
                                      "burst_5xx", "slow_drain", "prestage_billed_clock", "pull_billed"])
def test_the_other_named_scenarios_complete_cleanly(sims: SimCache, scenario: str) -> None:
    """Each completes with a proven teardown and labels that agree with truth (the spend bound of every
    named scenario is checked against the bill above)."""
    sim = sims.get("E1", scenario)
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and agreement.modifiers_wrong == []
    assert set(agreement.allowed) <= {PULL_UNDER_SAMPLED}


def test_parked_rows_on_an_excluded_gpu_type_are_deviations_not_a_stop(sims: SimCache) -> None:
    """ARCHITECTURE SpendGuard: a parked row (IDLE, THROTTLED or INITIALIZING) on a type outside
    allowed_types is a deviation, logged once per worker id, never a stop; only a RUNNING or
    UNHEALTHY worker there stops the run."""
    sim = sims.get("E1", "parked_on_excluded")
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    events = before_marker(sim.run_events())
    excluded = set(PLAN.gpus["A40"].excluded_types)
    rows = [row for e in only(events, "workers") for row in e["workers"] or [] if row["gpuTypeId"] in excluded]
    parked = {row["id"] for row in rows}
    assert parked and {row["status"] for row in rows} <= {"IDLE", "THROTTLED", "INITIALIZING"}
    deviations = only(events, "deviation")
    assert {e["kind"] for e in deviations} == {"gpu_outside_allowed"}
    assert sorted(e.get("worker_id") for e in deviations) == sorted(parked)  # each worker id once
    assert not parked & {e["worker_id"] for e in only(events, "job_done")}  # parked rows never serve


@pytest.mark.parametrize("arm", ["E1", "E4"])
def test_an_unpriced_excluded_gpu_type_is_recorded_and_the_run_proceeds(sims: SimCache, arm: str) -> None:
    """PROTOCOL 4: an excluded type without a serverless price is recorded (run_start.unpriced_types
    and one unpriced_excluded_type deviation, before the create) and the run proceeds; rates and the
    worst rate cover the priced pool types only. The fake withholds one excluded type per pool."""
    sim = sims.get(arm, "unpriced_excluded", model="schnell")
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    events = before_marker(sim.run_events())
    start = events[0]
    pool = set(bodies.pool_types(PLAN.gpus[PLAN.arms[arm].gpu], sim.fake.catalog()))
    unpriced = [type_id for type_id in sim.fake.unpriced_types if type_id in pool]  # one per pool
    assert len(unpriced) == 1 and set(unpriced) <= pool - set(start["allowed_types"])
    assert start["unpriced_types"] == unpriced
    assert set(start["rates"]) == pool - set(unpriced)
    assert start["worst_rate_usd_s"] == max(start["rates"].values())
    deviations = only(events, "deviation")
    assert [e["kind"] for e in deviations] == ["unpriced_excluded_type"] * len(unpriced)
    assert all(type_id in e["detail"] for type_id, e in zip(unpriced, deviations))
    assert deviations[-1]["seq"] < only(events, "create_pending")[0]["seq"]


# =============================================================================================
# The preview gate and the stop-everything markers inside one simulate call [AD16, AD17, AD56]


def test_an_empty_preview_read_of_a_run_with_jobs_keeps_the_preview_gate_shut(sims: SimCache) -> None:
    """[AD54, AD56] bill_delay_3h: the bill posts 3 h late, so the read 2 h after E1's deletion
    returns no records; for a run with a COMPLETED job that read does not count, the preview gate
    stays shut and the call's next run (E2) is refused and recorded, never retried; the +24 h read
    settles E1, and the call exits 1."""
    sim = sims.get("E1,E2", "bill_delay_3h", model="schnell")
    assert sim.code == driver.EXIT_FAILED
    (e1,) = sim.events()
    assert e1.startswith("e1-") and [r["arm"] for r in sim.ledger().runs] == ["E1"]
    (refused,) = sim.refused()
    assert refused.startswith("E2 schnell: not run (refused)") and "preview gate" in refused
    (run,) = sim.ledger().runs
    assert run["status"] == "completed" and run["bill"]["settled"] is True and run["bill"]["gpu_usd"] > 0
    reads = sorted((sim.data / "bills" / "acct1").glob(f"{e1}--ep0--*.json"))
    assert len(reads) == 2 and json.loads(json.loads(reads[0].read_text())["response"])["records"] == []


def test_a_backward_wall_step_during_e0s_bill_read_leaves_the_preview_gate_open(sims: SimCache) -> None:
    """[AD104, S15] clock_step_back over every arm: the 10 s backward step of the client's wall clock
    (fake t0 + 1800 s) is applied in E0's 2 h bill read, after E0's last confirmed deletion. simulate
    reads at d + BILL_SETTLE_S + SIMULATE_READ_MARGIN_S, so the step takes 10 s of the 60 s margin and
    the read still counts (its read_wall is BILL_SETTLE_S or more after d): no later run is refused
    by the preview gate. Every run that ran was read at +2 h and at +24 h, and settled."""
    sim = sims.get(",".join(ALL_ARMS), "clock_step_back")
    (step,) = sim.fake.clock_events_applied
    (e0,) = sim.runs_of("E0")
    state = sim.state(e0)
    deleted = state.last_deletion_wall()
    assert step["kind"] == "step" and step["seconds"] == 10.0 and deleted < step["t"]
    reads = sorted(json.loads(path.read_text(encoding="utf-8"))["read_wall"] - deleted
                   for path in (sim.data / "bills" / state.account_label).glob(f"{e0}--*.json"))
    assert len(reads) == 2 and constants.BILL_SETTLE_S <= reads[0] < constants.BILL_SETTLE_S + driver.SIMULATE_READ_MARGIN_S
    assert reads[1] >= constants.BILL_SETTLED_S
    assert driver.counted_read_walls(driver.Paths(root=REPO, data=sim.data, plan=PLAN_PATH, private=SIM_PRIVATE))
    assert not [line for line in sim.refused() if "preview gate" in line], sim.refused()
    # What refuses the later runs is preflight's clock check, never another gate (the next test [AD129]).
    assert all("preflight check 'clock' failed" in line for line in sim.refused()), sim.refused()
    for run in sim.ledger().runs:
        assert run["bill"] is not None and run["bill"]["settled"] is True, run


def test_the_clock_step_back_call_refuses_every_run_after_e0_on_the_clock_check(sims: SimCache) -> None:
    """[AD129, AD104, A4] After the client clock's 10 s backward step, RunPod's Date stays 10 s ahead
    of the client until the client catches up (the fake's platform time never decreases, AD106), and
    simulate starts the next runs within those 10 s, so preflight's clock check refuses every run
    after E0. That is correct behaviour, not a defect: every refused run names the clock check, and
    E0 and its two bill reads complete (its bill settles)."""
    sim = sims.get(",".join(ALL_ARMS), "clock_step_back")
    e0_runs = sorted(sim.runs_of("E0"))
    assert e0_runs and sorted(run["run_id"] for run in sim.ledger().runs) == e0_runs
    for run_id in e0_runs:
        run = sim.ledger().get_run(run_id)
        assert run["status"] == "completed" and run["bill"] is not None and run["bill"]["settled"] is True, run
        assert len(list((sim.data / "bills" / sim.state(run_id).account_label).glob(f"{run_id}--*.json"))) == 2
    refused = sim.refused()
    later = sum(len(PLAN.arms[arm].models) for arm in ALL_ARMS if arm != "E0")
    assert len(refused) == later and all("preflight check 'clock' failed" in line for line in refused), refused
    assert sim.code != driver.EXIT_OK


def test_a_bill_that_stays_empty_sets_the_bill_below_floor_marker(sims: SimCache) -> None:
    """[L6, AD17, AD59] empty_bill: every read of the deleted endpoint returns no records. E0 (no
    completed job) counts its empty read; E1's preview read does not count, so E2 is refused by the
    preview gate; E1's +24 h read is below its floor (jobs completed, GPU $0), which sets the
    bill_below_floor marker with a marker event in E1's events; simulate never waives, and exits 1."""
    sim = sims.get("E0,E1,E2", "empty_bill", model="schnell")
    assert sim.code == driver.EXIT_FAILED
    assert [r["arm"] for r in sim.ledger().runs] == ["E0", "E1"]
    assert len(sim.refused()) == 1 and "preview gate" in sim.refused()[0]
    (marker,) = sim.ledger().unacked_markers()
    e1 = next(r["run_id"] for r in sim.ledger().runs if r["arm"] == "E1")
    assert marker["reason"] == "bill_below_floor" and marker["run_id"] == e1
    events = sim.events()[e1]
    assert [e["marker_id"] for e in events if e["type"] == "marker"] == [marker["id"]]
    e1_run = sim.ledger().get_run(e1)
    assert e1_run["bill"] is None or e1_run["bill"]["settled"] is False
    assert all(r["waiver"] is None for r in sim.ledger().runs)


def test_an_unfinished_teardown_sets_its_marker_and_the_calls_later_runs_are_refused(sims: SimCache) -> None:
    """[S8, R10] teardown_unfinished: the worker never scales down, every PATCH is refused and the first
    five DELETEs fail, so the run's own teardown cannot delete the endpoint while its worker bills; it
    ends `error` with a teardown_incomplete marker, and simulate's `teardown --run` (the sixth DELETE)
    deletes it. The marker refuses the call's next run (E2), which is recorded, not failed."""
    sim = sims.get("E1,E2", "teardown_unfinished", model="schnell")
    assert sim.code == driver.EXIT_FAILED
    (e1,) = sim.events()
    own = before_marker(sim.events()[e1])
    assert [e["status"] for e in own if e["type"] == "run_end"] == ["error"]
    assert [e["kind"] for e in only(own, "deviation") if e["kind"] in ("teardown_incomplete", "patch_refused")] \
        == ["patch_refused", "teardown_incomplete"]
    bound, bill = bound_and_bill(sim.events(), sim.truth_runs())[e1]
    exceeded = bill > bound + bound_check_tolerance(bound)  # the residual: it billed on after the run ended
    assert sorted(m["reason"] for m in sim.ledger().unacked_markers()) == sorted(
        ["teardown_incomplete"] + (["bound_check_failed"] if exceeded else []))
    (refused,) = sim.refused()
    assert refused.startswith("E2 schnell: not run (refused)") and "marker" in refused
    state = sim.state(e1)
    assert_deleted_with_404_proof(state, sim.events()[e1], sim.fake)  # proven by teardown --run
    after = sim.events()[e1][len(own):]
    assert after[0]["type"] == "recovery_start" and only(after, "endpoint_deleted")


def test_a_bill_above_the_bound_sets_bound_check_failed_and_refuses_the_calls_later_runs(sims: SimCache) -> None:
    """[AD17, AD56] A residual scenario's bill can exceed the bound: keep_alive_idle_no_clock on E2,
    whose 60 s gaps keep a worker alive listed IDLE without a clock (steady IDLE cannot establish), so
    the +2 h read fails the bound check, sets bound_check_failed with a marker event in that run, and
    the marker refuses the call's next run (recorded, not failed)."""
    sim = sims.get("E2", "keep_alive_idle_no_clock")
    assert sim.code == driver.EXIT_FAILED
    (first,) = sim.events()
    bound, bill = bound_and_bill(sim.events(), sim.truth_runs())[first]
    assert bill > bound + bound_check_tolerance(bound)
    (marker,) = sim.ledger().unacked_markers()
    assert marker["reason"] == "bound_check_failed" and marker["run_id"] == first
    assert [e["marker_id"] for e in sim.events()[first] if e["type"] == "marker"] == [marker["id"]]
    assert len(sim.refused()) == len(PLAN.arms["E2"].models) - 1
    assert all("marker" in line for line in sim.refused())


# =============================================================================================
# Labels: the documented disagreements, from the events


def test_a_kept_alive_worker_listed_throttled_is_read_as_resumed_by_design(sims: SimCache) -> None:
    """[AD36] no_scale_down_throttled: the kept-alive row is listed THROTTLED with its refreshing clock,
    which decides scaled down (window_decision step 1), so its kept-alive starts are labelled RESUMED
    where truth says KEPT_ALIVE; every other label agrees. Its clock is up, so W counts it and the
    bound covers the bill."""
    sim = sims.get("E1", "no_scale_down_throttled")
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and set(agreement.allowed) == {KEPT_ALIVE_READ_AS_RESUMED}
    assert {regime for *_, regime in agreement.allowed[KEPT_ALIVE_READ_AS_RESUMED]} == {labeller.KEPT_ALIVE}
    read = kept_alive_read_as_resumed(sim.events(), sim.truth())
    assert read and {causes for *_, causes in read} == {frozenset({"clock_stop"})}, read
    assert_bound_covers_bill(sim.events(), sim.truth_runs())


@pytest.mark.parametrize("scenario", KEPT_ALIVE_LOST_CLOCK_SCENARIOS)
def test_a_kept_alive_row_that_loses_its_clock_after_the_window_is_read_as_resumed_by_design(
        sims: SimCache, scenario: str) -> None:
    """[AD88, AD3] In the five no-clock kept-alive scenarios the kept-alive row loses its container
    clock after the window. A running container keeps its clock, so window_decision step 2 reads the
    lost clock as scaled down and the kept-alive start is labelled RESUMED where truth says
    KEPT_ALIVE. Agreement there is reported, not asserted. What is asserted, from the events alone:
    every disagreement is that documented case, each such start has truth KEPT_ALIVE, and every
    window poll that decided scaled down did so on the lost clock (step 2), none on a THROTTLED or
    frozen clock (AD36's case, no_scale_down_throttled)."""
    sim = sims.get("E1", scenario)
    agreement = assert_labels_agree_by_the_documented_cases(sim, scenario)
    read = kept_alive_read_as_resumed(sim.events(), sim.truth())
    print(f"[AD88] {scenario} E1 seed {SEED}: labels agree {agreement.jobs_agree}/{agreement.jobs}, "
          f"kept-alive starts read as RESUMED {len(read)}")
    assert read, "the scenario produced no kept-alive start read as scaled down"
    assert sorted(entry[:2] for entry in agreement.allowed.get(KEPT_ALIVE_READ_AS_RESUMED, [])) == \
        sorted(entry[:2] for entry in read)
    assert {regime for *_, regime in agreement.allowed[KEPT_ALIVE_READ_AS_RESUMED]} == {labeller.KEPT_ALIVE}
    assert {causes for *_, causes in read} == {frozenset({"lost_clock"})}, read


def test_a_resumed_start_whose_window_holds_no_usable_poll_is_unlabelled_scale_down_unobserved(tmp_path: Path) -> None:
    """PROTOCOL 3.6: flashboot_resumes on E1, with a 429 storm placed over its first 60 s gap: a probe
    simulation (same seed, no storm; draws are keyed by position, so both runs agree up to the storm)
    counts the management requests made until episode 0's last job ended, and the storm starts at
    the next one and lasts 70 s (Retry-After 30 s). Every later start resumes the parked process
    (truth RESUMED), but episode 1's scale-down window then holds no usable poll, so the labeller
    must not guess: that start is UNLABELLED with reason scale_down_unobserved, the only disagreement
    with truth, while the start after the 600 s gap, whose window was polled, stays RESUMED. Its
    session cannot be priced (PROTOCOL 3.7). The storm is far shorter than THROTTLE_STOP_S, so the
    run completes. (v0.5's storm_over_resumes, a 900 s storm with Retry-After 600 s, now stops the
    run `throttled` [S13] before any start resumes.)"""
    probe = simulate(tmp_path / "probe", "E1", scenario="flashboot_resumes")
    own = before_marker(probe.run_events())
    episode_0_end = only(own, "job_done")[len(config.schedule(PLAN.arms["E1"], PLAN)[0].roles) - 1]
    after_n = sum(1 for r in probe.fake.request_log
                  if r["host"] == fake_runpod.MANAGEMENT_HOST and r["t"] <= episode_0_end["client_terminal_wall"])
    storm = replace(fake_runpod.SCENARIOS["flashboot_resumes"], name="storm_over_one_gap",
                    faults=Faults(storm_429=(after_n, 70.0, 30.0)))
    sim = simulate(tmp_path / "storm", "E1", scenario=storm)
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and agreement.modifiers_wrong == []
    assert set(agreement.allowed) == {SCALE_DOWN_UNOBSERVED}
    (blanked,) = agreement.allowed[SCALE_DOWN_UNOBSERVED]
    assert blanked[2:] == (config.ROLE_START, labeller.RESUMED)
    events = before_marker(sim.run_events())
    labels = {label.job_seq: label for label in labeller.label_jobs(events, costmodel.idle_timeout_from_events(events))}
    gap_polls = labels[blanked[1]].evidence["gap_polls"]
    assert gap_polls["n"] == 0 and gap_polls["note"]
    resumed = [label for label in labels.values() if label.label == labeller.RESUMED]
    assert resumed and all(label.evidence["gap_polls"]["scaled_down"] >= 1 for label in resumed)
    assert any(e["http_status"] == 429 for e in only(events, "workers"))


# =============================================================================================
# C1 on single arms and crash groups


def test_an_e1_only_simulation_writes_no_confirmatory_reconcile(sims: SimCache) -> None:
    """Scope all keeps only E2-E4 [AD20]: an E1-only folder has no session to reconcile, so report
    writes numbers.json (E1 in its Pilot section) and no reconcile.json."""
    sim = sims.get("E1")
    assert sim.code == driver.EXIT_OK, sim.console
    assert "no sessions to reconcile" in sim.out
    assert not (sim.data / "analysis" / "reconcile.json").exists()
    numbers = sim.numbers()
    assert numbers["inputs"]["runs"] == [] and [r["run_id"] for r in numbers["pilot"]["runs"]] == list(sim.events())


def test_crash_restart_groups_are_left_out_of_c1_counted_and_their_bills_reported(tmp_path: Path) -> None:
    """PROTOCOL 3.7: a bucket group holding an UNHEALTHY_RESTART start is left out of both halves of C1
    and of the fit, counted, scored descriptively, and its billed USD reported. E3 schnell: the cold
    start crash-loops twice before it serves (each failed boot billed as its own short run), and the
    later starts resume on FlashBoot. One E3 endpoint alone has no other endpoint to fit on, so its
    fold is marked and it is scored in-sample: reported, not judged, and C1 is not evaluable."""
    scenario = replace(fake_runpod.SCENARIOS["flashboot_resumes"], name="crash_then_resumes", p_crash=1.0,
                       crash_restarts=2)
    sim = simulate(tmp_path, "E3", model="schnell", scenario=scenario)
    assert sim.code == driver.EXIT_OK, sim.console
    assert_clean_end(sim, "completed")
    agreement = label_agreement(sim)
    assert agreement.disagreements == [] and agreement.allowed == {}
    assert agreement.label_counts[labeller.UNHEALTHY_RESTART] == 1
    truth_runs = sim.truth_runs()
    crash_runs = [r for r in truth_runs if r["kind"] == "crash"]
    first_run = next(r for r in truth_runs if r["kind"] == "new_process")
    assert len(crash_runs) == 2 and all(r["usd"] > 0 for r in crash_runs)  # the failed boots were billed
    report = sim.report()
    assert c1_problems(report) == []
    for start_def in ("a", "b"):
        verdict = report["c1"][start_def]
        (crash,) = [g for g in report["groups"] if g["start_def"] == start_def and g["session_ids"]
                    and g["crash_restart"]]
        assert crash["evaluable"] is False
        # The crash group holds the crash-looping start's session (and the resumed session of the 60 s
        # gap that follows it in the same billing hours); its bill includes every failed boot.
        assert crash["billed_usd"] >= math.fsum(r["usd"] for r in [*crash_runs, first_run]) - 1e-9
        assert verdict["crash_groups"] == 1 and verdict["crash_sessions"] == len(crash["session_ids"])
        assert verdict["crash_billed_usd"] == pytest.approx(crash["billed_usd"], abs=1e-9)
        (score,) = verdict["crash_scores"]
        assert score["billed_usd"] == pytest.approx(crash["billed_usd"], abs=1e-9)
        excluded = [x for x in report["excluded"] if x["start_def"] == start_def]
        assert sorted(x["session_id"] for x in excluded) == sorted(crash["session_ids"])
        assert all("crash restart" in x["reason"] for x in excluded)
    crash_billed = report["c1"]["b"]["crash_billed_usd"]
    b = report["c1"]["b"]
    (endpoint,) = [e for e in report["endpoints"] if e["start_def"] == "b"]
    assert endpoint["in_sample"] is True and endpoint["judged"] is False
    assert b["judged_endpoints"] == 0 and b["evaluable"] is False and b["passes"] is None
    assert endpoint["billed_gpu_usd"] == pytest.approx(math.fsum(r["usd"] for r in truth_runs), abs=1e-9)
    assert endpoint["crash_billed_usd"] == pytest.approx(crash_billed, abs=1e-9)


# =============================================================================================
# Keyed commands


def test_a_key_for_the_wrong_account_is_refused_before_create(tmp_path: Path) -> None:
    keyed = KeyedBench(tmp_path)
    keyed.fake.use_account("acct2")  # the Keychain item for acct1 holds acct2's key
    token = keyed.token()
    assert keyed.run(token) == driver.EXIT_FAILED
    assert "preflight check 'account_guard' failed" in keyed.err.getvalue()
    assert_refused_before_create(keyed.fake, keyed.data)
    assert {(r["method"], r["path"]) for r in keyed.fake.request_log} <= {("GET", "/v2/account"), ("GET", "/v2/serverless")}
    assert not keyed.ledger().token_used(token)  # the token is still good once the key is fixed
    assert len(keyed.key_reads) == 1 and keyed.prompts == []


def test_an_unknown_non_bench_endpoint_on_the_account_is_refused(tmp_path: Path) -> None:
    acct1 = PRIVATE.accounts["acct1"]
    other = replace(acct1, production_endpoint_ids=(*acct1.production_endpoint_ids, "sim-other-workload-cccc"))
    keyed = KeyedBench(tmp_path, fake_private=replace(PRIVATE, accounts={**PRIVATE.accounts, "acct1": other}))
    assert keyed.run() == driver.EXIT_FAILED
    message = keyed.err.getvalue()
    assert "preflight check 'account_guard' failed" in message and "neither protected nor bench" in message
    assert "sim-other-workload-cccc" not in message + keyed.out.getvalue()  # counts only, never ids
    assert_refused_before_create(keyed.fake, keyed.data)


def test_a_keyed_run_completes_and_its_token_cannot_be_used_again(tmp_path: Path) -> None:
    """The keyed `run` of E0 from the temporary root: the confirmation shows the run (no bypass [H2]),
    the run completes with a proven teardown, the notifier announces its end, and the same token is
    refused afterwards before any key is read or anything is sent."""
    keyed = KeyedBench(tmp_path)
    token = keyed.token()
    assert keyed.run(token) == driver.EXIT_OK, keyed.err.getvalue()
    (prompt,) = keyed.prompts
    assert (prompt.arm, prompt.model, prompt.account_label) == ("E0", "schnell", "acct1")
    assert ("run_end", {"arm": "E0", "model": "schnell", "status": "completed"}) in keyed.notes
    (run,) = keyed.ledger().runs
    events = list(read_jsonl(keyed.paths.events(run["run_id"])))
    assert architecture_problems(events, run["run_id"], simulated=False) == []
    assert events[0]["simulate"] is False and events[0]["commit"] == KEYED_HEAD_COMMIT
    assert events[0]["gates_skipped"] == []
    assert_deleted_with_404_proof(guards.RunState.load(keyed.paths.state_file(run["run_id"])), events, keyed.fake)
    sent = len(keyed.fake.request_log)
    assert keyed.ledger().token_used(token)
    assert keyed.run(token) == driver.EXIT_REFUSED
    assert "already used" in keyed.err.getvalue()
    assert len(keyed.fake.request_log) == sent and len(keyed.key_reads) == 1  # no key read, nothing sent
    assert len(keyed.ledger().runs) == 1


def test_a_keyed_e3_run_whose_kept_alive_worker_is_listed_throttled_prints_throttled_advancing(
        tmp_path: Path) -> None:
    """[AD84, AD38] no_scale_down_throttled: the serving worker never scales down and is listed
    THROTTLED with an advancing container clock. No stop rule fires for it (it is never awake), so
    the run completes; the keyed `run`'s closing summary prints this run's throttled_advancing
    entries, computed by analysis.throttled_advancing_entries (the function behind `report
    --calibration`), one line each, then the advice to read the run's bill before the next run.
    E0 and E1 come first, simulated into the keyed root's data folder (they open E3's arm gates with
    settled bills), then the owner's keyed `run` of E3 schnell under the confirmatory freeze."""
    keyed_root = tmp_path / "keyed"
    keyed_root.mkdir()
    pilot = simulate(tmp_path, "E0,E1", scenario="no_scale_down_throttled", data=keyed_root / "root" / "data")
    assert pilot.code == driver.EXIT_OK, pilot.console
    keyed = KeyedBench(keyed_root, fake=pilot.fake, clock=pilot.fake.sim_clock)
    token = keyed.token("E3", "schnell", freeze=keyed.freeze())
    assert keyed.run(token, arm="E3", model="schnell") == driver.EXIT_OK, keyed.err.getvalue()
    (run,) = [r for r in keyed.ledger().runs if r["arm"] == "E3"]
    assert run["status"] == "completed"
    entries = analysis.throttled_advancing_entries(keyed.paths.run_dir(run["run_id"]))
    assert entries and all(e["last_t"] - e["first_t"] >= constants.ADVANCE_WINDOW_S and e["advance_s"] > 0
                           for e in entries)
    out = keyed.out.getvalue()
    summary = out[out.index(f"run {run['run_id']} ended: completed"):].splitlines()
    lines = [line for line in summary if line.startswith("throttled_advancing: ")]
    assert len(lines) == len(entries) and summary[1:1 + len(lines)] == lines
    for line, entry in zip(lines, entries):
        assert re.fullmatch(r"throttled_advancing: worker \S+ stayed listed THROTTLED from \S+ to \S+ while its "
                            r"container clock advanced [0-9.]+ s", line), line
        assert f"worker {entry['worker_id']} " in line and line.endswith(f" advanced {entry['advance_s']:.1f} s")
    assert summary[1 + len(lines)] == f"advice: {driver.THROTTLED_ADVANCING_ADVICE}"
    assert len(keyed.key_reads) == 1 and len(keyed.prompts) == 1  # one keyed run: one key read, one confirmation


def test_deny_listed_ids_raise_production_touch_and_nothing_is_sent(tmp_path: Path) -> None:
    fake = fake_runpod.FakeRunPod(FakeClock(), private=PRIVATE, plan=PLAN, scenario="all_cold")
    run_id = "e1-schnell-20251210T100000Z"
    state = guards.RunState(run_id=run_id, arm="E1", model="schnell", account_label="acct1")
    guard = guards.Guard(PRIVATE.production_ids, state, guards.state_path(tmp_path / "state", run_id),
                         create_validator=driver.refuse_body, patch_validator=driver.refuse_body)
    client = api.RunPodClient(PLACEHOLDER_KEY, fake, guard, FakeClock())
    scale_down = {"workers": {"min": 0, "max": 0, "idleTimeout": 5}}
    calls = {
        "get_endpoint": lambda eid: client.get_endpoint(eid),
        "get_endpoint_raw_env": lambda eid: client.get_endpoint_raw_env(eid),
        "list_workers": lambda eid: client.list_workers(eid),
        "patch_endpoint": lambda eid: client.patch_endpoint(eid, scale_down),
        "delete_endpoint": lambda eid: client.delete_endpoint(eid),
        "billing_serverless": lambda eid: client.billing_serverless(eid),
        "run": lambda eid: client.run(eid, {"kind": "noop"}, {"ttl": 60_000, "executionTimeout": 60_000}),
        "status": lambda eid: client.status(eid, "job-placeholder"),
        "cancel": lambda eid: client.cancel(eid, "job-placeholder"),
        "purge_queue": lambda eid: client.purge_queue(eid),
        "health": lambda eid: client.health(eid),
    }
    not_refused = []
    for production_id in sorted(PRIVATE.production_ids):
        for name, call in calls.items():
            try:
                call(production_id)
            except guards.ProductionTouch:
                continue
            not_refused.append((name, production_id))
    assert not_refused == []
    assert fake.requests_seen == 0 and fake.request_log == []


def test_teardown_refuses_a_state_file_that_lists_a_deny_listed_id(tmp_path: Path) -> None:
    keyed = KeyedBench(tmp_path)
    run_id = "e1-schnell-20251210T100000Z"
    name = f"s2zb-e1-schnell-202512101000-{config.endpoint_tag(run_id)}"
    tampered = {"run_id": run_id, "arm": "E1", "model": "schnell", "account_label": "acct1",
                "account_identity": None, "pending_create": None,
                "created": [{"endpoint_id": PROTECTED_ID, "name": name, "created_wall": 1765360800.0}],
                "deleted": [], "vanished": [], "delete_sent": [], "status": "error"}
    path = guards.state_path(keyed.data / "state", run_id)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert keyed.main("teardown", "--run", run_id) == driver.EXIT_REFUSED
    assert "deny-list" in keyed.err.getvalue()
    assert keyed.fake.request_log == []
    assert json.loads(path.read_text(encoding="utf-8")) == tampered

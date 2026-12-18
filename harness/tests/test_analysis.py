"""Tests for s2zbench.analysis (and figures.render) on small synthetic run directories.

Every run is generated in the event formats of ARCHITECTURE v0.5 (events table; handler output
schema s2zb.job.v2) so that its labels, timings and costs are known in advance. The worker polls in
the gap before a same-process start decide alike under v0.4's and v0.5's window rules (a THROTTLED
poll decides scaled down, RUNNING polls before the submit decide kept alive), so the fixtures label
the same whichever labeller is installed while the labeller lands v0.5; tests that need v0.5-only
evidence (window decisions, the no_pickup and status_unreliable reasons, initialising time) stub
the labeller's evidence with stub_labels. Reconcile reports are shaped like
reconcile.Report.to_dict() (v0.5), with its exact field names, and one test class runs the real
reconcile over the synthetic runs. All ids are placeholders ("test-endpoint-...", "...-worker-1");
nothing comes from a real run.
"""

import base64
import hashlib
import inspect
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from s2zbench import analysis, constants, costmodel, labeller, reconcile, stats, workerstate
from s2zbench.jsonl import JsonlLog

T_BASE = 1_765_500_000.0
IDLE_S = 5
# PROTOCOL 3.6 rules 2 and 3: polls in the first idle timeout + tolerance of a gap decide nothing.
SCALE_DOWN_AFTER_S = IDLE_S + constants.IDLE_TOLERANCE_S
# Each run records the rates of its own arm's pools, excluded types included (ARCHITECTURE,
# run_start.rates). L40S/A40 = 1.75, deliberately not PROTOCOL v0.4's 1.55.
RATES_BY_GPU = {
    "A40": {"NVIDIA A40": 0.0004, "NVIDIA RTX A6000": 0.0004},
    "L40S": {"NVIDIA L40S": 0.0007, "NVIDIA L40": 0.0007, "NVIDIA RTX 6000 Ada Generation": 0.0007},
}
A40_WARM = {"schnell": (2.0, 2.2, 2.4), "krea": (3.0, 3.3, 3.6)}
MODEL_LOAD = {"A40": 20.0, "L40S": 15.0}
GPU_TYPE = {"A40": "NVIDIA A40", "L40S": "NVIDIA L40S"}
FIRST_INFERENCE_OVERHEAD = 3.0
# Process start relative to submit, per regime of a new process. COLD_PULL needs the serving
# worker INITIALIZING in at least COLD_PULL_MIN_POLLS usable polls spanning COLD_PULL_INITIALIZING_S
# after submit and ending by the process start - CLOCK_SLACK_S.
PROC_START = {"COLD_CACHED": 5.0, "COLD_PULL": 75.0, "PRE_STARTED": -20.0}
PULL_UNTIL = 72.0  # INITIALIZING polls at submit + 1 ... + 71
# Handler start-up phases after T0 (ARCHITECTURE, start-up phases), in order, with durations.
PHASES = (("safety_check", 0.05), ("process_identity", 0.05), ("residency_scan", 0.5), ("import_runpod", 0.3),
          ("import_torch", 2.0), ("cuda_init", 1.5), ("gpu_identity", 0.2), ("model_load", None), ("classifier_load", 2.0))
# A clocked writer's uptimeSeconds refresh period (the platform shows about 30 s; 10 s keeps tests short).
REFRESH_S = 10.0
# Episode gaps and the regime each episode's start gets. Episode 0's gap is the wait after the
# endpoint was verified, so its start is the endpoint's first start.
PLAN = {
    "E1": ("A40", "FLASHBOOT", [(60.0, "COLD_PULL"), (60.0, "RESUMED"), (600.0, "COLD_CACHED")]),
    "E2": ("A40", "OFF", [(60.0, "COLD_PULL"), (60.0, "COLD_CACHED"), (60.0, "PRE_STARTED")]),
    "E3": ("A40", "FLASHBOOT", [(60.0, "COLD_PULL"), (60.0, "RESUMED"), (600.0, "COLD_CACHED"), (60.0, "RESUMED")]),
    "E4": ("L40S", "OFF", [(60.0, "COLD_PULL"), (60.0, "COLD_CACHED"), (60.0, "COLD_CACHED")]),
}
# Starts served by the process of the previous episode. UNOBSERVED is one whose gap polls decide
# neither rule 2 nor rule 3 (UNLABELLED, reason constants.SCALE_DOWN_UNOBSERVED).
SAME_PROCESS = ("RESUMED", "KEPT_ALIVE", "UNOBSERVED")
# Starts no worker ever picks up: censored after the capacity censor, or expired by their TTL.
NO_PICKUP = ("CENSORED", "EXPIRED")
CENSOR_S, TTL_S, STATUS_LOG_S = 2700.0, 600.0, 30.0
EXPIRED_NOTE = "/status returned 404 5 times in a row: the job expired or its result was deleted"
# The label each fixture regime must get under PROTOCOL 3.6 (other regimes are their own label).
INTENDED = {"UNOBSERVED": labeller.UNLABELLED, "CENSORED": labeller.UNLABELLED, "EXPIRED": labeller.UNLABELLED}
CONFIRMATORY_HASH = "c" * 64
# A code fingerprint shaped like gates.code_fingerprint's files: the AD25 analysis files and two others.
CODE_FILES = {path: hashlib.sha256(f"v1 {path}".encode()).hexdigest()
              for path in (*analysis.ANALYSIS_FILES, "s2zbench/driver.py", "handler/bench_handler.py")}
CODE_SHA = hashlib.sha256("".join(f"{p}\t{s}\n" for p, s in sorted(CODE_FILES.items())).encode()).hexdigest()
FINGERPRINTS = {"status": sorted(constants.STATUS_BODY_KEYS), "workers": sorted(constants.WORKERS_BODY_KEYS),
                "worker_row": sorted(constants.WORKER_ROW_KEYS), "workers_summary": sorted(constants.WORKERS_SUMMARY_KEYS)}


def iso(t):
    """An epoch time as RFC 3339 UTC with milliseconds, as RunPod writes startedAt."""
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def row(worker, status, *, started=None, uptime=None, gpu="NVIDIA A40"):
    """One worker row with driver.WORKER_FIELDS; a container clock when started and uptime are given."""
    return {"id": worker, "status": status, "gpuTypeId": gpu, "dataCenterId": "XX-TEST-1",
            "startedAt": iso(started) if started is not None else None, "uptimeSeconds": uptime, "isStale": False,
            "version": 1}


class RunWriter:
    """Writes one synthetic run directory, the way the driver would, and remembers its timeline."""

    def __init__(self, raw_root, arm, model, start_t, *, suffix="test", attempt=1, clock=False):
        self.arm, self.model = arm, model
        self.gpu, self.flashboot, plan = PLAN[arm]
        self.plan = list(plan)
        self.run_id = f"{arm.lower()}-{model}-{suffix}"
        self.endpoint_id = f"test-endpoint-{self.run_id}"
        self.dir = Path(raw_root) / self.run_id
        self.log = JsonlLog(self.dir / "events.jsonl")
        self.seq = self.job_seq = self.n_procs = 0
        self.start_t = start_t
        self.attempt = attempt
        self.clock = clock  # rows of a real container carry startedAt and a refreshing uptimeSeconds
        self.proc = None
        self.warm = A40_WARM[model] if self.gpu == "A40" else tuple(round(w / 2, 6) for w in A40_WARM[model])
        self.gpu_hash = hashlib.sha256(self.run_id.encode()).hexdigest()[:16]  # one physical GPU per run
        self.episodes = []
        self.start_extra = {}  # merged into run_start
        self.stop = None  # a stop event's fields: the run then ends "stopped"
        self.late = {}  # episode -> seconds its submit comes late while its gap event says it was on time
        self.after_jobs = []  # extra worker polls (rows, or None for a failed poll), 30 s apart after the last job
        self.fingerprints = {body: list(keys) for body, keys in FINGERPRINTS.items()}
        self.observed_usd = 0.05
        self.mismatch = {}  # job_seq -> output.job.pickup_identity.mismatch

    def emit(self, type_, t, **fields):
        self.log.append({"type": type_, "t_wall": t, "t_mono": t - T_BASE, "run_id": self.run_id, "seq": self.seq, **fields})
        self.seq += 1

    def write(self, extra=(), noop=False, rates=True):
        rates_map = dict(RATES_BY_GPU[self.gpu])
        settings = {"title": "test", "models": [self.model], "gpu": self.gpu, "flashboot": self.flashboot,
                    "idle_timeout_s": IDLE_S, "cap_usd": 1.0, "warm_per_episode": 3, "noop_jobs": int(noop)}
        start = {"arm": self.arm, "model": self.model, "account_label": "test", "plan_sha256": "0" * 64,
                 "protocol_sha256": "0" * 64, "handler_sha256": "0" * 64, "approval_token": "0" * 12,
                 "token_attempt": self.attempt, "driver_version": "0.5.0", "simulate": True,
                 "allowed_types": [GPU_TYPE[self.gpu]], "worst_rate_usd_s": max(rates_map.values()), "settings": settings,
                 "bounds": {"start_max_s": 180, "run_max_s": 25, "expected_start_s": 40, "expected_run_s": 10,
                            "noop_max_s": 5, "margin": 1.1},
                 "caps": {"arm_cap_usd": 1.0, "arm_remaining_usd": 1.0, "global_remaining_usd": 30.0, "cap_usd": 1.0},
                 "projected_worst_usd": 0.3, "expected_usd": 0.1, "code_sha256": CODE_SHA, "code_files": dict(CODE_FILES),
                 "commit": "simulate", "freeze": None, "clock_offset_s": [-0.2, 0.3],
                 "globals": {"gap_tolerance_s": 2.0, "bill_initializing": True, "prestage_s": 900.0},
                 "rule_constants": {"uptime_lag_s": constants.UPTIME_LAG_S}, "workers_max": 1, "gates_skipped": [],
                 "protocol_confirmatory_sha256": CONFIRMATORY_HASH, "slow_poll_seed": 7, "cannot_run": []}
        if rates:
            start["rates"] = rates_map
            start["rates_sha256"] = costmodel.rates_sha256(rates_map)
        start.update(self.start_extra)
        name = f"s2zb-{self.run_id}"
        self.emit("run_start", self.start_t, **start)
        self.emit("create_pending", self.start_t + 0.5, name=name, body_sha256="0" * 64)
        # Both idle-timeout sources carry the same value, so the test holds whichever one
        # costmodel.idle_timeout_from_events reads first.
        workers = {"min": 0, "max": 1, "idleTimeout": IDLE_S}
        self.emit("endpoint_created", self.start_t + 1, endpoint_id=self.endpoint_id, name=name, body_sha256="0" * 64,
                  resolved_by="201", response={"id": self.endpoint_id, "name": name, "workers": dict(workers),
                                               "env": {"MODEL_ID": "<sha256:" + "0" * 64 + ">"}}, response_form="object")
        self.emit("endpoint_verified", self.start_t + 1.5, endpoint_id=self.endpoint_id, ok=True, problems=[], cmd_ok=True,
                  env_keys=["BENCH_HANDLER_B64", "BENCH_RUN_ID", "BENCH_SALT_ID", "HF_HUB_OFFLINE", "MODEL_ID"],
                  payload_ok=True, image_ok=True, flashboot=self.flashboot == "FLASHBOOT", workers=dict(workers),
                  gpu={"pools": ["TEST_POOL"], "excludedTypes": [], "count": 1})
        prev_end = self.start_t + 2
        episodes = [(gap, regime, False) for gap, regime in self.plan] + list(extra)
        for k, (gap, regime, flagged) in enumerate(episodes):
            prev_end = self.episode(k, gap, regime, flagged, prev_end)
        if noop:
            submit = prev_end + 0.5
            self.emit("gap", submit, episode=len(episodes), target_s=0.0, actual_s=0.5, host_sleep_s=0.0, clock_step_s=0.0,
                      within_tolerance=True)
            prev_end = self.job("noop", len(episodes), 0, 0.0, submit, submit + 0.2, 0.05, self.proc, False, None)
        t = prev_end
        for rows in self.after_jobs:
            t += 30.0
            self.workers_event(t, rows)
        self.emit("teardown", t + 20, endpoint_id=self.endpoint_id, deleted=True,
                  steps=[{"step": "patch", "http_status": 200, "ok": True}, {"step": "delete", "http_status": 204, "ok": True}])
        self.emit("endpoint_deleted", t + 21, endpoint_id=self.endpoint_id, deleted_wall=t + 21, proof="delete_404_relist")
        self.emit("spend", t + 25, observed_usd=self.observed_usd, final=True)
        status = "completed"
        if self.stop is not None:
            self.emit("stop", t + 26, **self.stop)
            status = "stopped"
        self.emit("run_end", t + 30, status=status, fingerprints=self.fingerprints, worker_statuses=["IDLE", "RUNNING"])
        return self

    def workers_event(self, t, rows, **fields):
        ok = rows is not None
        self.emit("workers", t, endpoint_id=self.endpoint_id, http_status=200 if ok else 503, summary={} if ok else None,
                  workers=rows, phase="run", t_recv=t, status_unreliable=False, n_running=None, **fields)

    def episode(self, k, gap, regime, flagged, prev_end):
        submit = prev_end + gap + self.late.get(k, 0.0)
        if regime in SAME_PROCESS:
            self.gap_polls(regime, prev_end, submit)
        self.emit("gap", submit, episode=k, target_s=gap, actual_s=gap + (9.0 if flagged else 0.0),
                  host_sleep_s=0.0, clock_step_s=0.0, within_tolerance=not flagged)
        prompts = [(4 * k + i) % 12 for i in range(4)]
        gap_target = None if k == 0 else gap  # ARCHITECTURE: null for episode 0
        if regime in NO_PICKUP:
            end = self.no_pickup(regime, k, prompts[0], gap_target, submit)
            self.episodes.append({"regime": regime, "first_pickup": None, "last_end": end, "submit": submit})
            return end
        if regime in SAME_PROCESS:
            proc, startup, pickup = self.proc, None, submit + 2.0
            self.poll(submit + 1.0, proc, "RUNNING")  # a resumed worker runs again before pickup: decides nothing
            handler0 = self.warm[0]
        else:
            proc_start = submit + PROC_START[regime]
            proc = self.new_process(proc_start)
            proc["pull_start"] = submit + 0.5 if regime == "COLD_PULL" else None
            startup, pickup = self.startup(proc_start)
            t = submit + 1.0
            while t < pickup:
                pulling = regime == "COLD_PULL" and t < submit + PULL_UNTIL
                self.poll(t, proc, "INITIALIZING" if pulling else "RUNNING")
                t += 5.0
            handler0 = self.warm[1] + FIRST_INFERENCE_OVERHEAD
        jobs = []
        new_process = regime not in SAME_PROCESS
        end = self.job("start", k, prompts[0], gap_target, submit, pickup, handler0, proc, new_process, startup)
        jobs.append((pickup, end))
        for i in range(1, 4):
            s = end + 1.0
            end = self.job("warm", k, prompts[i], gap_target, s, s + 0.2, self.warm[i - 1], proc, False, None)
            jobs.append((s + 0.2, end))
        self.episodes.append({"regime": regime, "first_pickup": jobs[0][0], "last_end": jobs[-1][1], "submit": submit})
        return end

    def gap_polls(self, regime, prev_end, submit):
        """Worker polls in the gap before a same-process start, placed by PROTOCOL 3.6 rules 2 and 3.

        Only the scale-down window decides: the gap after prev_end + idle timeout + tolerance, up to
        the pickup. RESUMED gets one THROTTLED poll in the middle of the window's part before the
        submit, which decides scaled down under v0.4's rule (not RUNNING) and v0.5's (a THROTTLED row,
        with or without a clock); KEPT_ALIVE gets RUNNING polls every 10 s across it, the first 1 s
        in (kept alive before the submit); UNOBSERVED gets one RUNNING poll inside the first idle
        timeout + tolerance, which decides nothing. episode() adds a RUNNING poll after the submit,
        which decides nothing either: a resumed worker is RUNNING again by then.
        """
        assert self.proc is not None and self.proc["last_end"] == prev_end, "a same-process start follows its process's job"
        window = prev_end + SCALE_DOWN_AFTER_S
        assert submit - window > 1.0, "rules 2 and 3 need a gap past the idle timeout + tolerance"
        if regime == "RESUMED":
            self.proc["stopped_at"] = prev_end + IDLE_S  # its clock froze when it scaled down
            self.poll((window + submit) / 2, self.proc, "THROTTLED")
        elif regime == "KEPT_ALIVE":
            t = window + 1.0
            while t < submit:
                self.poll(t, self.proc, "RUNNING")
                t += 10.0
        else:
            self.poll(prev_end + SCALE_DOWN_AFTER_S / 2, self.proc, "RUNNING")

    def no_pickup(self, regime, k, prompt_idx, gap_target, submit):
        """A start that no worker ever picks up, logged as the driver logs it.

        CENSORED: still IN_QUEUE after the capacity censor, so the driver cancels it (status
        CANCELLED, censored true). The worker list stays empty, so even without a serving worker the
        labeller can prove its capacity wait (CAPACITY_WAIT). EXPIRED: the platform drops it at its
        time-to-live, and /status answers 404 until the driver gives up four reads later. A parked
        row of another worker is listed throughout, so no poll can show the (unknown) serving worker
        and no modifier is possible. While the status stays IN_QUEUE an answer is logged every
        STATUS_LOG_S, as the driver does.
        """
        seq, self.job_seq = self.job_seq, self.job_seq + 1
        job_id = f"{self.run_id}-job-{seq:03d}"
        self.emit("submit", submit, job_seq=seq, episode=k, role="start", gap_target_s=gap_target, prompt_idx=prompt_idx,
                  seed=1000 + prompt_idx, job_id=job_id, submit_wall=submit, t_ans=submit + 0.1, attempts=1,
                  policy={"ttl": 3_600_000, "executionTimeout": 600_000})
        censored = regime == "CENSORED"
        parked = [] if censored else [row(f"{self.run_id}-parked-1", "IDLE", gpu=GPU_TYPE[self.gpu])]
        end = submit + (CENSOR_S if censored else TTL_S)
        t = submit + 1.0
        while t < end:
            self.emit("status", t, job_id=job_id, http_status=200, body={"id": job_id, "status": "IN_QUEUE"}, api_404=None)
            self.workers_event(t + 0.5, [dict(w) for w in parked])
            t += STATUS_LOG_S
        if censored:
            self.emit("status", end, job_id=job_id, http_status=200, body={"id": job_id, "status": "CANCELLED"}, api_404=None)
            outcome = {"status": "CANCELLED", "error": None, "client_terminal_wall": end, "censored": True, "fate": "known"}
        else:
            self.emit("status", end, job_id=job_id, http_status=404, body=None, api_404=True)
            end += 4.0
            outcome = {"status": None, "error": EXPIRED_NOTE, "client_terminal_wall": end, "censored": False, "fate": "lost"}
        self.emit("job_done", end + 0.1, job_seq=seq, job_id=job_id, delay_ms=None, exec_ms=None, worker_id=None,
                  output=None, failure=None, pickup_seen=False, **outcome)
        return end

    def new_process(self, proc_start):
        self.n_procs += 1
        self.proc = {"uuid": f"{self.run_id}-proc-{self.n_procs}", "worker": f"{self.run_id}-worker-{self.n_procs}",
                     "start": proc_start, "served": 0, "last_end": None, "stopped_at": None}
        return self.proc

    def startup(self, proc_start):
        """Phases laid end to end: 1.0 s interpreter, 0.1 s handler setup, then the handler's phases."""
        t0 = proc_start + 1.0
        t = t0 + 0.1
        phases = []
        for name, dur in PHASES:
            dur = MODEL_LOAD[self.gpu] if dur is None else dur
            phases.append({"name": name, "start_wall": t, "end_wall": t + dur, "dur_s": dur})
            t += dur
        phases.append({"name": "ready", "start_wall": t, "end_wall": t, "dur_s": 0.0})
        residency = {"valid": True, "fraction": 0.25 * self.n_procs, "files": 3, "bytes": 1000,
                     "resident_bytes": 250 * self.n_procs, "classifier_fraction": 1.0, "reason": None,
                     "errors": [], "owner_uids": [0]}
        return {"t0": {"wall": t0, "mono": 1.0, "boot": 100.0}, "phases": phases, "residency": residency}, t + 0.2

    def poll(self, t, proc, status):
        started = uptime = None
        if self.clock:
            started = proc["pull_start"] if status == "INITIALIZING" else proc["start"] - 1.0
            if started is not None and t >= started:
                ref = min(t, proc["stopped_at"]) if status == "THROTTLED" and proc["stopped_at"] is not None else t
                uptime = math.floor((ref - started) / REFRESH_S) * REFRESH_S
            else:
                started = None
        self.workers_event(t, [row(proc["worker"], status, started=started, uptime=uptime, gpu=GPU_TYPE[self.gpu])])

    def job(self, role, episode, prompt_idx, gap_target, submit, pickup, handler, proc, first_inference, startup):
        seq, self.job_seq = self.job_seq, self.job_seq + 1
        job_id = f"{self.run_id}-job-{seq:03d}"
        self.emit("submit", submit, job_seq=seq, episode=episode, role=role, gap_target_s=gap_target, prompt_idx=prompt_idx,
                  seed=1000 + prompt_idx, job_id=job_id, submit_wall=submit, t_ans=submit + 0.1, attempts=1,
                  policy={"ttl": 3_600_000, "executionTimeout": 600_000})
        end = pickup + handler
        since_prev = None if proc["last_end"] is None else pickup - proc["last_end"]
        out = {
            "schema": constants.JOB_SCHEMA,
            "kind": "noop" if role == "noop" else "generate",
            "proc": {"proc_uuid": proc["uuid"], "pid": 1, "boot_id": f"boot-{proc['uuid']}", "worker_id": proc["worker"],
                     "proc_start_wall": proc["start"], "proc_start_boot_s": None, "pid1_start_boot_s": None,
                     "pid1_cmdline": None, "euid": 0, "cap_eff": None, "fs_root": None, "fs_weights": None,
                     "gpu_name": GPU_TYPE[self.gpu], "gpu_uuid_hash": self.gpu_hash, "gpu_total_mem_gib": 44.4,
                     "python": "3.12.0", "torch": None, "cuda": None, "runpod_sdk": "1.12.0", "diffusers": None,
                     "model_id": f"test/{self.model}", "model_kind": "text", "output_size": [1904, 1088],
                     "handler_sha256": "0" * 64, "start_clock": {"wall": proc["start"], "boot_s": None, "uptime_s": None}},
            "startup": startup,
            "job": {"jobs_served_before": proc["served"], "job_seq": seq, "pickup_wall": pickup,
                    "process_age_s": pickup - proc["start"], "since_prev_job_end_s": since_prev,
                    "prompt_idx": prompt_idx, "seed": 1000 + prompt_idx, "generate_s": handler - 0.2,
                    "classify_s": 0.1, "encode_s": 0.1, "first_inference": first_inference,
                    "peak_reserved_gib": 30.0, "png_sha256": "0" * 64, "png_bytes": 1000, "verdict": "passed",
                    "score": 0.01, "end_wall": end,
                    "pickup_identity": {"pid": 1, "boot_id": f"boot-{proc['uuid']}", "proc_start_boot_s": None, "boot_s": None,
                                        "uptime_s": None, "wall": pickup, "mismatch": self.mismatch.get(seq, [])}},
            "failure": None,
        }
        self.emit("job_done", end + 0.5, job_seq=seq, job_id=job_id, status="COMPLETED",
                  delay_ms=round((pickup - submit) * 1000), exec_ms=round(handler * 1000),
                  worker_id=proc["worker"], output=out, failure=None, error=None,
                  client_terminal_wall=end + 0.5, censored=False, fate="known", pickup_seen=True)
        proc["served"] += 1
        proc["last_end"] = end
        return end


def build_dataset(root):
    """Six runs: E2, E3 and E4 for two models. Returns {name: RunWriter}."""
    raw = Path(root) / "raw"
    writers = {}
    t = T_BASE
    for arm in ("E2", "E3", "E4"):
        for model in ("schnell", "krea"):
            w = RunWriter(raw, arm, model, t)
            extra = [(60.0, "RESUMED", True)] if (arm, model) == ("E3", "krea") else []
            writers[f"{arm}-{model}"] = w.write(extra=extra, noop=(arm, model) == ("E2", "schnell"))
            t += 20_000
    return writers


def kept_alive_dataset(root):
    """E3 and E2 schnell, each with KEPT_ALIVE starts added: the worker RUNNING at every gap poll."""
    raw = Path(root) / "raw"
    e3 = RunWriter(raw, "E3", "schnell", T_BASE).write(extra=[(60.0, "KEPT_ALIVE", False), (600.0, "KEPT_ALIVE", False)])
    e2 = RunWriter(raw, "E2", "schnell", T_BASE + 20_000).write(extra=[(60.0, "KEPT_ALIVE", False)])
    return {"E3-schnell": e3, "E2-schnell": e2}


def v04_dataset(root):
    """E3 and E2 schnell with the start kinds PROTOCOL v0.4 added to the report. E3: a same-process
    start after 600 s whose gap polls decide nothing (UNLABELLED, scale_down_unobserved) and a
    start that expires by its TTL. E2: a censored start. Both of the latter are never picked up, so
    the start after each has an idle gap far past its target, which the gap backstop flags [M8]."""
    raw = Path(root) / "raw"
    e3 = RunWriter(raw, "E3", "schnell", T_BASE)
    e3.plan = [(60.0, "COLD_PULL"), (60.0, "RESUMED"), (600.0, "UNOBSERVED"), (60.0, "EXPIRED"), (60.0, "COLD_CACHED")]
    e2 = RunWriter(raw, "E2", "schnell", T_BASE + 20_000)
    e2.plan = [(60.0, "COLD_PULL"), (60.0, "CENSORED"), (60.0, "COLD_CACHED"), (60.0, "PRE_STARTED")]
    return {"E3-schnell": e3.write(), "E2-schnell": e2.write()}


def c2_dataset(root):
    """Enough 60 s starts for an evaluable C2 [M7]: per model, E3 has 4 RESUMED starts after its first
    start, and E2 one PRE_STARTED and three COLD_CACHED: 8 analysable starts per arm."""
    raw = Path(root) / "raw"
    writers, t = {}, T_BASE
    for arm, plan in (("E3", [(60.0, "COLD_PULL")] + [(60.0, "RESUMED")] * 4),
                      ("E2", [(60.0, "COLD_PULL"), (60.0, "PRE_STARTED"), (60.0, "COLD_CACHED"), (60.0, "COLD_CACHED"),
                              (60.0, "COLD_CACHED")])):
        for model in ("schnell", "krea"):
            w = RunWriter(raw, arm, model, t)
            w.plan = plan
            writers[f"{arm}-{model}"] = w.write()
            t += 20_000
    return writers


def read_events(writer):
    return [json.loads(line) for line in (writer.dir / "events.jsonl").read_text().splitlines()]


def write_events(writer, events):
    (writer.dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def start_labels(writer):
    """{episode: JobLabel of its start job}, from the real labeller over the written events."""
    events = read_events(writer)
    starts = {e["job_id"]: e["episode"] for e in events if e["type"] == "submit" and e["role"] == "start"}
    labels = labeller.label_jobs(events, costmodel.idle_timeout_from_events(events))
    return {starts[lab.job_id]: lab for lab in labels if lab.job_id in starts}


def stub_labels(updates):
    """Patch labeller.label_jobs so that each (run_id, job_seq) in `updates` gets the given label
    fields (label, modifiers) and evidence keys on top of the installed labeller's own. Lets a test
    pin v0.5 evidence (window decisions, reasons, waits) whichever labeller is installed."""
    real = labeller.label_jobs

    def fake(events, idle_timeout_s, tolerance_s=constants.IDLE_TOLERANCE_S):
        events = list(events)
        run_id = next((e.get("run_id") for e in events if e.get("type") == "run_start"), None)
        out = []
        for lab in real(events, idle_timeout_s, tolerance_s):
            change = dict(updates.get((run_id, lab.job_seq)) or {})
            if change:
                evidence = {**lab.evidence, **change.pop("evidence", {})}
                lab = replace(lab, evidence=evidence, **change)
            out.append(lab)
        return out

    return mock.patch.object(labeller, "label_jobs", fake)


def bill_record(endpoint_id, start, gpu, *, cpu=0.0, disk=0.0, fee=0.0):
    """One hour bucket as RunPod's billing returns it (BILLING_RECORD_KEYS)."""
    return {"startTime": iso(start), "endTime": iso(start + 3600.0), "serverlessId": endpoint_id,
            "totalAmount": round(gpu + cpu + disk + fee, 9), "gpuAmount": gpu, "cpuAmount": cpu, "diskAmount": disk,
            "feeAmount": fee}


def write_bill(bills_dir, run_id, endpoint_id, read_wall, records, *, metadata=True, public=False, name=None):
    """A stored bill read (ARCHITECTURE "Bills"): the private form keeps the exact body text and its
    SHA-256; the public form the parsed body."""
    body = {"records": records}
    if metadata:
        totals = {k: round(sum(r[k] for r in records), 9) for k in analysis.AMOUNT_FIELDS}
        body["metadata"] = {"query": {"startTime": None, "endTime": None, "bucketSize": "hour", "serverlessId": endpoint_id},
                            "recordCount": len(records), "uniqueServerlessCount": 1, "totals": totals}
    text = json.dumps(body)
    doc = {"read_wall": read_wall, "run_id": run_id, "endpoint_ids": [endpoint_id], "query": {"bucketSize": "hour"}}
    if public:
        doc.update(response=body, raw_response_sha256="0" * 64)
    else:
        doc.update(response=text, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
    path = Path(bills_dir) / "test" / f"{name or run_id + '-' + str(int(read_wall))}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


def write_e0(raw_root, start_t, *, suffix="test", attempt=1, polls=(), confirmatory=CONFIRMATORY_HASH, stop=None):
    """An E0 lifecycle drill (PROTOCOL 4): verify, no job, a hold of polls, teardown. `polls` are
    (seconds after verification, rows or None) pairs. Returns the writer."""
    w = RunWriter(raw_root, "E2", "schnell", start_t, suffix=suffix, attempt=attempt)
    w.arm, w.run_id = "E0", f"e0-schnell-{suffix}"
    w.endpoint_id = f"test-endpoint-{w.run_id}"
    w.dir = Path(raw_root) / w.run_id
    w.log = JsonlLog(w.dir / "events.jsonl")
    w.flashboot = "FLASHBOOT"
    w.plan = []
    w.start_extra = {"protocol_confirmatory_sha256": confirmatory, "settings": {
        "title": "E0", "models": ["schnell"], "gpu": "A40", "flashboot": "FLASHBOOT", "idle_timeout_s": IDLE_S,
        "cap_usd": 1.0, "hold_s": 900.0, "warm_per_episode": 0, "noop_jobs": 0}}
    w.stop = stop
    real_write = w.write

    def write():
        original_emit = w.emit
        verified = start_t + 1.5
        # The hold's polls come between verification and teardown, so teardown, the deletion and
        # the run's end move past the last of them.
        shift = max((dt for dt, _ in polls), default=0.0) + 5.0
        late = ("teardown", "endpoint_deleted", "spend", "stop", "run_end")

        def emit(type_, t, **fields):
            if type_ == "teardown":
                for dt, rows in polls:
                    original_emit("workers", verified + dt, endpoint_id=w.endpoint_id, http_status=200 if rows is not None else 503,
                                  summary={} if rows is not None else None, workers=rows, phase="run", t_recv=verified + dt,
                                  status_unreliable=False, n_running=None)
            if type_ in late:
                t += shift
            if type_ == "endpoint_deleted":
                fields["deleted_wall"] += shift
            original_emit(type_, t, **fields)

        w.emit = emit
        return real_write()

    return write()


# --- reconcile reports, shaped like reconcile.Report.to_dict() (v0.5) ---------------------------

HOUR0 = math.floor(T_BASE / 3600.0) * 3600.0  # 2025-12-12T00:00Z, the hour the first run starts in
BASIS = {"a": reconcile.BASIS_AS_IS, "b": reconcile.BASIS_CROSS_FITTED}
C_POOLED = {"new_process": 2.0, "resumed": 1.5}
OTHER_ENDPOINT = "test-endpoint-elsewhere-1"  # an endpoint a reconcile report names but no analysed run holds
NOT_EVALUABLE = "each of E2, E3, E4 present needs at least 2 judged endpoints: E2 has 1, E3 has 1"
PRICE_SCALE = {"start_def": "b", "groups": 3, "billed_usd": 0.15, "modelled_usd": 0.149, "modelled_s": 372.5, "scale": 1.0067}


def burst_session(writers):
    """A session shaped like costmodel.SessionCost for E2 schnell's COLD_CACHED episode."""
    w = writers["E2-schnell"]
    episode = w.episodes[1]
    return {"session_id": "s-1", "run_id": w.run_id, "arm": "E2", "endpoint_id": w.endpoint_id, "gpu_type": "NVIDIA A40",
            "start_def": "a", "start_label": "COLD_CACHED", "n_jobs": 4, "start_s": 40.0, "exec_s": 11.8, "gaps_s": 3.6,
            "idle_s": 5.0, "billed_s_raw": 60.4, "billed_s": 61, "rate_usd_s": 0.0004, "usd": 0.0244,
            "first_pickup_wall": episode["first_pickup"], "end_wall": episode["last_end"], "unpriced_start": None}


def ols(start_def):
    return {"start_def": start_def, "unit": "bucket group", "n": 3, "slope": 1.01, "intercept": -0.3, "r_squared": 0.99,
            "slope_ci": [0.98, 1.04], "intercept_ci": [-1.1, 0.6], "ordered_by": ["arm", "model", "start_wall", "bucket"]}


def arm_row(endpoints=1, judged=None, judged_within=None, in_sample=0, within=None, groups_total=3, groups_evaluable=0,
            crash=(0, 0, 0.0), unpriced=(0, 0, 0.0)):
    """One arm's counts in C1Verdict.by_arm, as reconcile writes them. Every endpoint is scored,
    either judged or in-sample; judged_within and within default to all of them."""
    judged = endpoints - in_sample if judged is None else judged
    judged_within = judged if judged_within is None else judged_within
    evaluated = judged + in_sample
    return {"groups_total": groups_total, "groups_evaluable": groups_evaluable, "crash_groups": crash[0],
            "crash_sessions": crash[1], "crash_billed_usd": crash[2], "unpriced_groups": unpriced[0],
            "unpriced_sessions": unpriced[1], "unpriced_billed_usd": unpriced[2], "runs_within": groups_evaluable,
            "endpoints_total": endpoints, "endpoints_evaluated": evaluated,
            "endpoints_within": evaluated if within is None else within, "judged": judged,
            "judged_within": judged_within, "in_sample": in_sample}


def verdict(start_def, by_arm=None, **overrides):
    """A C1 verdict shaped like reconcile.C1Verdict after to_dict() (v0.5). Its totals are summed from
    by_arm (default: one judged E2 endpoint within tolerance), so that a fixture stays consistent."""
    by_arm = {"E2": arm_row()} if by_arm is None else by_arm

    def total(key):
        return sum(row[key] for row in by_arm.values())

    runs = total("groups_evaluable")
    v = {"start_def": start_def, "run_tol_s": 2.0, "aggregate_tol": 0.01, "runs_evaluated": runs,
         "runs_within": total("runs_within"), "median_residual_s": 0.4 if runs else None,
         "median_abs_residual_s": 0.4 if runs else None, "max_abs_residual_s": 1.2 if runs else None,
         "runs_pass": total("runs_within") == runs if runs else None, "endpoints_evaluated": total("endpoints_evaluated"),
         "endpoints_within": total("endpoints_within"),
         "endpoints_not_evaluable": total("endpoints_total") - total("endpoints_evaluated"), "max_abs_error_frac": 0.004,
         "aggregate_pass": total("endpoints_within") == total("endpoints_evaluated"),
         "passes": total("judged_within") == total("judged"), "ols": ols(start_def), "c": None, "selected": None,
         "groups_total": total("groups_total"), "groups_single_session": runs, "groups_evaluable": runs,
         "endpoints_total": total("endpoints_total"), "by_arm": by_arm, "crash_groups": total("crash_groups"),
         "crash_sessions": total("crash_sessions"), "crash_billed_usd": total("crash_billed_usd"), "cross_fitted": False,
         "folds": [], "folds_with_fallback": 0, "judged_endpoints": total("judged"), "judged_within": total("judged_within"),
         "in_sample_endpoints": [], "evaluable": True, "not_evaluable_reason": None, "not_evaluable_reasons": [],
         "unpriced_groups": total("unpriced_groups"), "unpriced_sessions": total("unpriced_sessions"),
         "unpriced_billed_usd": total("unpriced_billed_usd"), "crash_scores": [], "basis": BASIS[start_def],
         "arms_ran": sorted(by_arm)}
    v.update(overrides)
    return v


def endpoint_row(writer, start_def, error_frac=0.004, in_sample_kinds=(), crash=(0, 0, 0.0), unpriced=(0, 0, 0.0),
                 settled=True):
    """One endpoint's totals shaped like reconcile.EndpointTotal after to_dict() (v0.5)."""
    billed, seconds, scored = 0.05, 125.0, error_frac is not None
    return {"start_def": start_def, "endpoint_id": writer.endpoint_id, "arm": writer.arm, "gpu_types": [GPU_TYPE[writer.gpu]],
            "sessions": 4, "excluded_sessions": 0, "billed_gpu_usd": billed + crash[2] + unpriced[2],
            "billed_disk_usd": 0.001, "billed_cpu_usd": 0.0, "billed_total_usd": billed + crash[2] + unpriced[2] + 0.001,
            "predicted_usd": billed * (1 - error_frac) if scored else None, "billed_s": seconds if scored else None,
            "predicted_s": seconds * (1 - error_frac) if scored else None,
            "error_usd": billed * error_frac if scored else None, "error_s": seconds * error_frac if scored else None,
            "error_frac": error_frac, "within": abs(error_frac) <= 0.01 if scored else None, "crash_groups": crash[0],
            "crash_sessions": crash[1], "crash_billed_usd": crash[2], "unpriced_groups": unpriced[0],
            "unpriced_sessions": unpriced[1], "unpriced_billed_usd": unpriced[2], "judged_groups": 1,
            "in_sample": bool(in_sample_kinds), "in_sample_kinds": list(in_sample_kinds),
            "judged": scored and not in_sample_kinds, "tolerance_s": 1.25 if scored else None, "runs_judged": 4,
            "settled_read": settled, "run_ids": [writer.run_id]}


def fold(endpoint_id, arm, new, resumed, rows, n_sessions, fallback_from=None):
    """One cross-fit fold shaped like reconcile.Fold after to_dict(): the constants used, the
    fold's own fit on the other endpoints, the sessions of each start kind that fit rested on, and
    the start kinds that took a pooled constant (fallback_from names the pooled fit)."""
    fallback_from = dict(fallback_from or {})
    fit = {"c": {"new_process": 0.0 if "new_process" in fallback_from else new,
                 "resumed": 0.0 if "resumed" in fallback_from else resumed},
           "rows": rows, "identified_new_process": "new_process" not in fallback_from,
           "identified_resumed": "resumed" not in fallback_from, "rss_s2": 0.4, "note": None, "crash_groups": 0,
           "unpriced_groups": 0}
    return {"endpoint_id": endpoint_id, "arm": arm, "c": {"new_process": new, "resumed": resumed}, "fit": fit,
            "fallback": list(fallback_from), "n_sessions": {"new_process": n_sessions[0], "resumed": n_sessions[1]},
            "fallback_from": fallback_from, "gpu_types": ["NVIDIA A40"]}


def influence_row(endpoint, *, judged=True, b=(None, False), a=(None, False), within_gpu=(None, False)):
    """One endpoint's influence on every C1 verdict, shaped like reconcile.Influence after to_dict()
    [AD94]: `endpoint` a RunWriter or an endpoint id; each verdict given as (its value without the
    endpoint, whether that flips it)."""
    pairs = {"b": b, "a": a, "within_gpu": within_gpu}
    return {"endpoint": getattr(endpoint, "endpoint_id", endpoint), "judged": judged,
            "verdicts": {key: {"without": without, "flips": flips} for key, (without, flips) in pairs.items()}}


def revision_row(writer, revised=False):
    """Whether an endpoint's settled read revised its preview read (reconcile.Revision after to_dict())."""
    return {"endpoint_id": writer.endpoint_id, "arm": writer.arm, "deleted_wall": writer.start_t + 9000.0,
            "preview_read_wall": writer.start_t + 16200.0, "settled_read_wall": writer.start_t + 95400.0, "revised": revised,
            "buckets_changed": int(revised), "note": None}


def report_dict(c1, endpoints, *, scope="all", selected="b", c=None, c_fit=None, c1_in_sample=None, c1_within_gpu=None,
                sessions=(), notes=(), influence=(), revisions=(), price_scale=None, cold_pull_scores=()):
    """A whole report shaped like reconcile.Report.to_dict() (v0.5)."""
    return {"c": dict(c or C_POOLED), "c_fit": c_fit, "selected": selected, "c1": c1, "endpoints": list(endpoints),
            "runs": [], "groups": [], "buckets": [], "sessions": list(sessions), "excluded": [], "notes": list(notes),
            "c1_in_sample": c1_in_sample, "endpoints_in_sample": [], "scope": scope, "c1_within_gpu": c1_within_gpu,
            "confirmatory": "b", "arms_ran": sorted({e["arm"] for e in endpoints}), "influence": list(influence),
            "revisions": list(revisions), "price_scale": price_scale, "cold_pull_scores": list(cold_pull_scores)}


def burst_report(writers):
    """reconcile was given constants, so (b) is not fitted: no folds, and no in-sample or within-GPU
    verdict. Two judged endpoints per arm of the six runs; (a) passes, (b) fails on E4 krea. One
    reported session matches the logs (for the cost per image by burst), one does not."""
    session = burst_session(writers)
    stray = dict(session, session_id="s-2", endpoint_id="test-endpoint-unknown")
    by_arm = {arm: arm_row(endpoints=2, groups_total=2, groups_evaluable=int(arm == "E3")) for arm in ("E2", "E3", "E4")}
    worse = dict(by_arm, E4=arm_row(endpoints=2, judged_within=1, within=1, groups_total=2))
    c1 = {"a": verdict("a", by_arm),
          "b": verdict("b", worse, basis=reconcile.BASIS_GIVEN, c=dict(C_POOLED), max_abs_error_frac=0.012)}
    endpoints = [endpoint_row(w, d, 0.012 if (d, w.run_id) == ("b", "e4-krea-test") else 0.004)
                 for w in writers.values() for d in ("a", "b")]
    notes = [f"bills for {writers['E2-schnell'].endpoint_id} were read 2.5 h after the run"]
    # Given constants: nothing fitted, so no within-GPU check. Without E4 krea, (b) passes: it flips.
    return report_dict(c1, endpoints, selected="a", sessions=[session, stray], notes=notes,
                       influence=[influence_row(writers["E4-krea"], b=(True, True), a=(True, False))],
                       revisions=[revision_row(w) for w in writers.values()], price_scale=dict(PRICE_SCALE))


def crash_score(writer, predicted):
    """A crash-restart group's descriptive score, shaped like reconcile.CrashScore after to_dict()."""
    billed = 0.0123
    return {"endpoint_id": writer.endpoint_id, "arm": writer.arm, "bucket_starts": [HOUR0, HOUR0 + 3600.0],
            "predicted_usd": predicted, "billed_usd": billed, "error_frac": (billed - predicted) / billed, "note": None}


def cold_pull_score(writer):
    """A COLD_PULL group scored with its pull billed (reconcile.ColdPullScore after to_dict())."""
    return {"endpoint_id": writer.endpoint_id, "arm": writer.arm, "bucket_starts": [HOUR0], "session_ids": ["s-cp"],
            "cold_pull_sessions": ["s-cp"], "pull_s": 70.0, "billed_usd": 0.06, "predicted_usd": 0.031,
            "predicted_pull_usd": 0.059, "error_frac": 0.483, "error_frac_pull": 0.0167, "crash_restart": False,
            "unpriced": False, "note": None}


def v05_report(writers, scope="all"):
    """A cross-fitted report over E2 and E3 schnell. E3's fold rests on 2 resumed sessions (fewer than
    5), so it took the pooled resumed constant: E3 is scored in-sample and not judged. E2 keeps a
    crash-restart group (scored descriptively), E3 an unpriced group (an UNLABELLED start); both are
    left out. Each arm has fewer than 2 judged endpoints, and E3's bill is not settled, so no verdict
    is evaluable. The in-sample verdict and the within-GPU check (A40-only folds, where every kind
    falls back) are descriptive."""
    e2, e3 = writers["E2-schnell"], writers["E3-schnell"]
    crash, unpriced = (1, 2, 0.0123), (1, 1, 0.0045)
    arms = {"E2": arm_row(crash=crash), "E3": arm_row(unpriced=unpriced, groups_total=4, groups_evaluable=1)}
    marked = dict(arms, E3=arm_row(in_sample=1, unpriced=unpriced, groups_total=4, groups_evaluable=1))
    unsettled = f"the bill of {e3.endpoint_id}'s run {e3.run_id} is not settled"
    no = {"evaluable": False, "passes": None, "not_evaluable_reason": f"{NOT_EVALUABLE}; {unsettled}",
          "not_evaluable_reasons": [NOT_EVALUABLE, unsettled]}
    folds = [fold(e2.endpoint_id, "E2", 1.9871, 1.5, 9, (6, 5)),
             fold(e3.endpoint_id, "E3", 2.0123, 1.4789, 8, (6, 2), {"resumed": reconcile.POOLED})]
    pooled_a40 = f"{reconcile.POOLED}:NVIDIA A40"
    within_folds = [fold(e2.endpoint_id, "E2", 2.0, 1.5, 4, (2, 2), {"new_process": pooled_a40, "resumed": pooled_a40}),
                    fold(e3.endpoint_id, "E3", 2.0, 1.5, 3, (3, 0), {"new_process": pooled_a40, "resumed": pooled_a40})]
    c1 = {
        "a": verdict("a", arms, crash_scores=[crash_score(e2, 0.0101)], **no),
        "b": verdict("b", marked, cross_fitted=True, folds=folds, folds_with_fallback=1, c=dict(C_POOLED),
                     in_sample_endpoints=[e3.endpoint_id], crash_scores=[crash_score(e2, 0.0100)], **no),
    }
    in_sample = verdict("b", arms, basis=reconcile.BASIS_IN_SAMPLE, c=dict(C_POOLED), max_abs_error_frac=0.0, **no)
    both = {"E2": arm_row(in_sample=1, crash=crash), "E3": arm_row(in_sample=1, unpriced=unpriced, groups_total=4,
                                                                    groups_evaluable=1)}
    within = verdict("b", both, basis=reconcile.BASIS_WITHIN_GPU, cross_fitted=True, folds=within_folds,
                     folds_with_fallback=2, in_sample_endpoints=sorted([e2.endpoint_id, e3.endpoint_id]),
                     max_abs_error_frac=0.006, evaluable=False, passes=None, not_evaluable_reason="no endpoint is judged",
                     not_evaluable_reasons=["no endpoint is judged"])
    endpoints = [endpoint_row(e2, "a", crash=crash), endpoint_row(e3, "a", unpriced=unpriced, settled=False),
                 endpoint_row(e2, "b", crash=crash), endpoint_row(e3, "b", 0.0012, ("resumed",), unpriced=unpriced, settled=False)]
    c_fit = {"c": dict(C_POOLED), "rows": 17, "identified_new_process": True, "identified_resumed": True, "rss_s2": 0.9,
             "note": None, "crash_groups": 1, "unpriced_groups": 1}
    # Every endpoint in scope, judged or not [AD94]; no verdict is evaluable with or without either.
    return report_dict(c1, endpoints, scope=scope, selected="b", c_fit=c_fit, c1_in_sample=in_sample,
                       c1_within_gpu=within, notes=["C1 (b) is cross-fitted over 2 endpoints"],
                       influence=[influence_row(e2), influence_row(e3, judged=False)],
                       revisions=[revision_row(e2, revised=True)],
                       price_scale=dict(PRICE_SCALE), cold_pull_scores=[cold_pull_score(e2)])


def real_report(writers, scope="all", c=(2.0, 1.5)):
    """A real reconcile.Report over the synthetic runs, as the driver builds it, with bills that the
    billing model itself predicts (definition (b) at c, each session in the hour of its billed
    start), read three hours after the last session so every bill has settled."""
    sessions, starts, arms, deleted, runs = [], [], set(), {}, set()
    for writer in writers:
        events = read_events(writer)
        idle = costmodel.idle_timeout_from_events(events)
        sessions += costmodel.sessions_from_events(events, labeller.label_jobs(events, idle), idle)
        starts += [e for e in events if e["type"] == "run_start"]
        arms.add(writer.arm)
        runs.add(writer.run_id)
        deleted.update({e["endpoint_id"]: e["deleted_wall"] for e in events if e["type"] == "endpoint_deleted"})
    rates = costmodel.rates_from_events(starts)
    costs = costmodel.price_sessions(sessions, rates, None, "b", c)
    billed = defaultdict(float)
    for cost in costs:
        if cost.usd is not None and cost.interval is not None:
            billed[(cost.endpoint_id, math.floor(cost.interval[0] / 3600.0) * 3600.0)] += cost.usd
    read = max(cost.end_wall for cost in costs if cost.end_wall is not None) + 3 * 3600.0
    bills = [reconcile.BillRecord(endpoint_id, hour, hour + 3600.0, usd, 0.0, usd, read_wall=read)
             for (endpoint_id, hour), usd in sorted(billed.items())]
    params = inspect.signature(reconcile.reconcile).parameters
    extra = {name: value for name, value in (("arms_ran", sorted(arms)), ("deleted_walls", deleted), ("settled_runs", sorted(runs)))
             if name in params}
    return reconcile.reconcile(sessions, bills, rates, n_boot=200, scope=scope, **extra)


@dataclass(frozen=True)
class FakeReport:
    """Shaped like reconcile.Report where analysis reads it: a dataclass holding tuples, no to_dict()."""

    scope: str
    selected: str | None
    c: dict
    c_fit: dict | None
    c1: dict
    endpoints: tuple
    sessions: tuple
    notes: tuple
    c1_in_sample: dict | None
    c1_within_gpu: dict | None
    confirmatory: str
    influence: tuple
    revisions: tuple
    price_scale: dict | None
    cold_pull_scores: tuple

    @classmethod
    def of(cls, report):
        return cls(**{f.name: tuple(report[f.name]) if isinstance(report[f.name], list) else report[f.name]
                      for f in fields(cls)})


def find(test, rows, **keys):
    hits = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    test.assertEqual(len(hits), 1, f"expected one row with {keys}, got {len(hits)}")
    return hits[0]


# --- the main sections on the v0.4 dataset --------------------------------------------------------


class SummarizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.writers = build_dataset(cls.root)
        cls.run_dirs = [w.dir for w in cls.writers.values()]
        cls.out = cls.root / "out"
        cls.numbers = analysis.summarize(cls.run_dirs, reconcile_report=burst_report(cls.writers), out_dir=cls.out, n_boot=400)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def find(self, rows, **keys):
        return find(self, rows, **keys)

    def test_writes_numbers_json_equal_to_the_returned_dict(self):
        written = json.loads((self.out / "numbers.json").read_text())
        self.assertEqual(written, self.numbers)
        self.assertEqual(written["schema"], analysis.SCHEMA)
        self.assertEqual(analysis.SCHEMA, "s2zb.numbers.v5")
        self.assertEqual(self.numbers["warnings"], [])

    def test_numbers_hold_every_v5_section(self):
        # ARCHITECTURE "Data that crosses module boundaries" 15: the v5 sections.
        for key in ("not_run", "pilot", "code", "fingerprints", "reattempts_not_made", "cannot_run", "deviations",
                    "bill_components", "gap_backstop", "descriptive"):
            self.assertIn(key, self.numbers)
        self.assertEqual(sorted(self.numbers["pilot"]), ["calibration", "clock_lost", "initializing_started", "runs",
                                                         "status_table", "throttled_advancing", "warm", "windows"])
        self.assertEqual(sorted(self.numbers["code"]), ["analysis_files_changed", "at_report", "at_tag", "deviations_sha256",
                                                        "freezes", "protocol_confirmatory_sha256"])

    def test_inputs_record_the_shared_rules_and_each_runs_start_and_attempt(self):
        inputs = self.numbers["inputs"]
        self.assertEqual(inputs["job_schema"], "s2zb.job.v2")
        self.assertEqual(inputs["labeller"]["cold_pull_initializing_s"], constants.COLD_PULL_INITIALIZING_S)
        self.assertEqual(inputs["labeller"]["cold_pull_min_polls"], constants.COLD_PULL_MIN_POLLS)
        run = self.find(inputs["runs"], run_id="e4-schnell-test")
        self.assertEqual((run["idle_timeout_s"], run["rates_source"]), (5.0, "run_start.rates"))
        self.assertEqual(run["output_schemas"], {"s2zb.job.v2": 12})
        self.assertEqual((run["start_wall"], run["attempt"], run["counts_toward_limit"]), (T_BASE + 80_000, 1, True))
        self.assertEqual(run["polls"], {"total": 32, "usable": 32, "status_unreliable": 0, "failed": 0})
        self.assertEqual([r["run_id"] for r in inputs["runs"]],
                         ["e2-schnell-test", "e2-krea-test", "e3-schnell-test", "e3-krea-test", "e4-schnell-test", "e4-krea-test"])
        self.assertNotIn("events_sha256", run)  # the public export rewrites the files and must reproduce numbers.json [P1]

    def test_label_counts(self):
        total = self.numbers["labels"]["total"]
        self.assertEqual(total["n_jobs"], 85)
        self.assertEqual(total["counts"], {"WARM": 64, "KEPT_ALIVE": 0, "RESUMED": 5, "PRE_STARTED": 2, "COLD_PULL": 6,
                                           "UNHEALTHY_RESTART": 0, "COLD_CACHED": 8, "UNLABELLED": 0})
        self.assertEqual(total["modifiers"], {"CAPACITY_WAIT": 0, "UNEXPLAINED_DELAY": 0})
        per_run = self.find(self.numbers["labels"]["per_run"], run_id="e3-krea-test")
        self.assertEqual((per_run["counts"]["RESUMED"], per_run["unlabelled_reasons"]), (3, {}))
        self.assertEqual((self.numbers["labels"]["failed_jobs"], self.numbers["labels"]["failure_types"]), (0, {}))
        self.assertEqual((self.numbers["labels"]["unlabelled_reasons"], self.numbers["labels"]["unlabelled_by_arm"]), ({}, {}))
        firsts = [j for j in self.numbers["labels"]["jobs"] if j["first_start_after_create"]]
        self.assertEqual(len(firsts), 6)
        self.assertEqual({(j["episode"], j["role"], j["label"], j["unlabelled_reason"], j["first_start"]) for j in firsts},
                         {(0, "start", "COLD_PULL", None, True)})

    def test_warm_handler_time_per_model_and_gpu(self):
        row_ = self.find(self.numbers["warm"], model="schnell", gpu="A40")
        self.assertEqual(row_["n"], 21)  # 7 episodes x 3 warm; the no-op job is not a warm sample
        self.assertEqual(row_["median_s"], 2.2)
        self.assertEqual(row_["iqr_s"], [2.0, 2.4])
        self.assertEqual(row_["ecdf"], [[2.0, 0.333333], [2.2, 0.666667], [2.4, 1.0]])
        self.assertEqual(row_["arms"], ["E2", "E3"])
        self.assertEqual(row_["gpu_types_observed"], ["NVIDIA A40"])
        self.assertEqual(row_["exec_median_s"], 2.2)
        krea = self.find(self.numbers["warm"], model="krea", gpu="A40")
        self.assertEqual((krea["n"], krea["median_s"], krea["iqr_s"]), (24, 3.3, [3.0, 3.6]))
        l40s = self.find(self.numbers["warm"], model="schnell", gpu="L40S")
        self.assertEqual((l40s["n"], l40s["median_s"], l40s["iqr_s"]), (9, 1.1, [1.0, 1.2]))

    def test_startup_components_include_the_handlers_own_phases(self):
        for name in ("safety_check_s", "process_identity_s", "gpu_identity_s"):
            self.assertIn(name, analysis.STARTUP_COMPONENTS)
        group = self.find(self.numbers["startup"], model="schnell", gpu="A40")
        self.assertEqual(group["n_starts"], 5)
        self.assertEqual(group["n_failed_excluded"], 0)
        self.assertEqual(group["labels"], {"COLD_CACHED": 2, "COLD_PULL": 2, "PRE_STARTED": 1})
        components = {c["name"]: c for c in group["components"]}
        self.assertEqual(components["platform_start_s"]["n"], 4)  # PRE_STARTED has no platform start
        self.assertEqual(components["platform_start_s"]["median_s"], 40.0)
        self.assertEqual(group["platform_start_by_label"], {"COLD_CACHED": {"n": 2, "median_s": 5.0},
                                                            "COLD_PULL": {"n": 2, "median_s": 75.0}})
        expected = {"interpreter_s": 1.0, "handler_setup_s": 0.1, "safety_check_s": 0.05, "process_identity_s": 0.05,
                    "residency_scan_s": 0.5, "import_runpod_s": 0.3, "import_torch_s": 2.0, "cuda_init_s": 1.5,
                    "gpu_identity_s": 0.2, "model_load_s": 20.0, "classifier_load_s": 2.0, "ready_to_pickup_s": 0.2,
                    "first_inference_overhead_s": 3.0, "proc_start_to_pickup_s": 27.9}
        for name, value in expected.items():
            self.assertEqual(components[name]["median_s"], value, name)
            self.assertEqual(components[name]["ci_s"], [value, value], name)
        self.assertEqual(components["model_load_s"]["n_clusters"], 2)  # one GPU hash per run
        self.assertEqual(group["cluster_basis"], {"gpu_uuid_hash": 5})
        # Every phase is a named component, in start order: nothing falls outside the RQ3 stack.
        self.assertEqual(group["stack"], list(analysis.STARTUP_COMPONENTS))
        self.assertEqual([c["name"] for c in group["components"]], [*analysis.STARTUP_COMPONENTS, "proc_start_to_pickup_s"])
        l40s = {c["name"]: c for c in self.find(self.numbers["startup"], model="schnell", gpu="L40S")["components"]}
        self.assertEqual(l40s["platform_start_s"]["median_s"], 5.0)
        self.assertEqual(l40s["model_load_s"]["median_s"], 15.0)

    def test_platform_start_bootstrap_ci_brackets_the_median(self):
        group = self.find(self.numbers["startup"], model="schnell", gpu="A40")
        component = {c["name"]: c for c in group["components"]}["platform_start_s"]
        lo, hi = component["ci_s"]
        self.assertLessEqual(lo, 40.0)
        self.assertGreaterEqual(hi, 40.0)
        self.assertGreaterEqual(lo, 5.0)
        self.assertLessEqual(hi, 75.0)

    def test_regime_shares_leave_out_first_starts_and_flagged_episodes(self):
        regimes = self.numbers["regimes"]
        self.assertEqual(regimes["excluded_first_start_after_create"], 6)
        self.assertEqual(regimes["excluded_flagged_episodes"], 1)
        self.assertEqual((regimes["excluded_gap_backstop"], regimes["excluded_no_gap"]), (0, 0))
        e3 = self.find(regimes["pooled"], arm="E3", gap_s=60.0)
        self.assertEqual((e3["n_starts"], e3["n_labelled"], e3["flashboot"], e3["gpu"]), (4, 4, "FLASHBOOT", "A40"))
        self.assertEqual((e3["counts"]["RESUMED"], e3["unlabelled_reasons"]), (4, {}))
        self.assertEqual(e3["counts"]["COLD_PULL"], 0)  # the episode-0 COLD_PULL starts are reported apart
        lo, hi = stats.wilson_interval(4, 4)
        self.assertEqual(e3["shares"]["RESUMED"], {"k": 4, "n": 4, "share": 1.0, "ci": [round(lo, 4), round(hi, 4)]})
        e3_long = self.find(regimes["pooled"], arm="E3", gap_s=600.0)
        self.assertEqual(e3_long["counts"]["COLD_CACHED"], 2)
        e2 = self.find(regimes["pooled"], arm="E2", gap_s=60.0)
        self.assertEqual([e2["counts"][k] for k in ("COLD_PULL", "COLD_CACHED", "PRE_STARTED", "RESUMED")], [0, 2, 2, 0])
        per_model = self.find(regimes["per_model"], arm="E3", model="krea", gap_s=60.0)
        self.assertEqual(per_model["counts"]["RESUMED"], 2)  # the flagged third RESUMED is excluded

    def test_first_starts_after_create_are_reported_separately(self):
        first = self.numbers["regimes"]["first_start_after_create"]
        for arm in ("E2", "E3", "E4"):
            record = self.find(first["pooled"], arm=arm)
            self.assertEqual((record["n_starts"], record["counts"]["COLD_PULL"]), (2, 2), arm)
            self.assertNotIn("gap_s", record)
        self.assertEqual(len(first["per_model"]), 6)
        self.assertEqual(self.find(first["per_model"], arm="E4", model="krea")["n_starts"], 1)

    def test_c2_counts_existing_process_starts_and_needs_eight_per_arm(self):
        """[M7] The numerator is RESUMED or PRE_STARTED; here each cell has 4 analysable starts, fewer
        than C2_MIN_STARTS, so C2 is not evaluable and no test is drawn, though the counts are shown."""
        c2 = self.numbers["C2"]
        self.assertEqual((c2["evaluable"], c2["p_value"], c2["verdict"]), (False, None, "not evaluable"))
        self.assertEqual(c2["reason"], "each arm's 60 s cell needs at least 8 analysable starts: E3 has 4, E2 has 4")
        # E3: 4 RESUMED; E2: COLD_CACHED x2 and PRE_STARTED x2 (an existing process: it started before the submit).
        self.assertEqual(c2["table"], [[4, 0], [2, 2]])
        self.assertEqual((c2["n_analysable"], c2["min_starts"]), ({"E3": 4, "E2": 4}, constants.C2_MIN_STARTS))
        self.assertEqual(c2["numerator"], ["RESUMED", "PRE_STARTED"])
        self.assertEqual(c2["rows"], ["E3 FLASHBOOT", "E2 OFF"])
        none = {"gap_backstop": 0, "kept_alive": 0, "unlabelled": 0, "unlabelled_reasons": {}}
        self.assertEqual(c2["excluded"], {"E3": {"first_start_after_create": 2, "flagged_episodes": 1, **none},
                                          "E2": {"first_start_after_create": 2, "flagged_episodes": 0, **none}})
        self.assertEqual(c2["kept_alive"], [])
        lo, hi = stats.wilson_interval(2, 4)
        self.assertEqual(c2["share_off"], {"k": 2, "n": 4, "share": 0.5, "ci": [round(lo, 4), round(hi, 4)]})
        self.assertEqual((c2["resumed_only"]["on"]["k"], c2["resumed_only"]["off"]["k"]), (4, 0))
        schnell = self.find(c2["per_model"], model="schnell")
        self.assertEqual((schnell["on"]["existing"]["k"], schnell["off"]["existing"]["k"], schnell["off"]["resumed"]["k"]),
                         (2, 1, 0))
        self.assertEqual(sorted((e["run_id"], e["n"], e["existing"], e["resumed"]) for e in c2["per_endpoint"]),
                         [("e2-krea-test", 2, 1, 0), ("e2-schnell-test", 2, 1, 0), ("e3-krea-test", 2, 2, 2),
                          ("e3-schnell-test", 2, 2, 2)])
        # Two models x (one E3, one E2 endpoint): 4 assignments; only the observed one reaches 1.0 - 0.5.
        perm = c2["permutation"]
        self.assertEqual((perm["available"], perm["assignments"], perm["exact"], perm["observed_difference"], perm["p_value"]),
                         (True, 4, True, 0.5, 0.25))

    def test_paired_price_performance_against_the_recorded_break_even(self):
        price = self.numbers["price_performance"]
        be = price["break_even"]
        self.assertEqual(be["break_even"], 1.75)
        self.assertEqual(be["source"], "recorded rates: NVIDIA L40S in E4's first run_start over NVIDIA A40 in E2's first "
                                       "run_start")
        self.assertNotIn("protocol_break_even", be)  # PROTOCOL v0.4's pre-registered 1.55 is gone [M12]
        self.assertEqual((be["base_type"], be["alt_type"], be["base_run_id"], be["alt_run_id"]),
                         ("NVIDIA A40", "NVIDIA L40S", "e2-schnell-test", "e4-schnell-test"))
        for model in ("schnell", "krea"):
            row_ = self.find(price["models"], model=model)
            self.assertEqual(row_["n_pairs"], 9)
            self.assertEqual(row_["time_ratio_alt_over_base"], 0.5)
            self.assertEqual(row_["speedup_base_over_alt"], 2.0)
            self.assertEqual(row_["speedup_ci"], [2.0, 2.0])
            self.assertEqual(row_["cost_ratio_alt_over_base"], 0.875)
            self.assertEqual(row_["verdict"], "L40S cheaper per image")

    def test_cost_per_image_by_burst_and_regime(self):
        cost = self.numbers["cost_per_image"]
        marginal = self.find(cost["warm_marginal"], model="schnell", gpu="A40")
        self.assertEqual((marginal["usd_per_s"], marginal["exec_median_s"], marginal["usd_per_image"]), (0.0004, 2.2, 0.00088))
        self.assertIsNone(marginal["rate_note"])
        burst = cost["by_burst"]
        self.assertTrue(burst["available"])
        self.assertEqual(burst["skipped_sessions"], {"no logged jobs match the session": 1})
        got = {r["burst"]: r["median_usd_per_image"] for r in burst["rows"]}
        # start 40 s + executions (5.2, 2.0, 2.2, 2.4 s) + 1.2 s gaps + 5 s idle, rounded up, at 0.0004 USD/s
        self.assertEqual(got, {1: 0.0204, 2: 0.0108, 3: 0.0076, 4: 0.0061})
        row_ = burst["rows"][0]
        self.assertEqual((row_["start_def"], row_["model"], row_["gpu"], row_["regime"], row_["n_sessions"]),
                         ("a", "schnell", "A40", "COLD_CACHED", 1))

    def test_c1_is_read_from_the_v0_5_report_with_raw_ids_scrubbed(self):
        c1 = self.numbers["C1"]
        self.assertTrue(c1["available"])
        self.assertEqual((c1["scope"], c1["confirmatory"], c1["selected"], c1["confirmatory_definition"]), ("all", True, "a", "b"))
        self.assertEqual(sorted(c1["verdicts"]), ["a", "b"])
        self.assertEqual(c1["verdicts"]["a"]["median_residual_s"], 0.4)
        self.assertEqual(c1["verdicts"]["a"]["ols"]["slope_ci"], [0.98, 1.04])
        self.assertEqual(c1["verdict_basis"], {"a": reconcile.BASIS_AS_IS, "b": reconcile.BASIS_GIVEN})
        a, b = c1["summary"]  # given constants: no in-sample and no within-GPU verdict
        self.assertEqual((a["name"], a["selected"], a["evaluable"], a["passes"], a["judged_endpoints"], a["judged_within"]),
                         ("a", True, True, True, 6, 6))
        self.assertEqual((b["name"], b["passes"], b["judged_within"], b["max_abs_error_frac"], b["not_evaluable_reasons"]),
                         ("b", False, 5, 0.012, []))
        self.assertEqual(b["by_arm"]["E4"], {"endpoints": 2, "not_evaluable": 0, "in_sample": 0, "judged": 2, "judged_within": 1})
        self.assertFalse(c1["cross_fit"]["available"])
        self.assertIn("given constants", c1["cross_fit"]["reason"])
        self.assertEqual((c1["within_gpu"]["available"], c1["in_sample_endpoints"], c1["crash_scores"]), (False, [], []))
        self.assertEqual(c1["notes"], ["bills for endpoint:e2-schnell-test were read 2.5 h after the run"])
        # v0.5: each endpoint under (b) with its tolerance and whether its run's bill is settled [AD20].
        e4 = self.find(c1["endpoints"], endpoint="endpoint:e4-krea-test")
        self.assertEqual((e4["arm"], e4["error_frac"], e4["tolerance_s"], e4["runs_judged"], e4["settled_read"], e4["within"]),
                         ("E4", 0.012, 1.25, 4, True, False))
        self.assertEqual(len(c1["endpoints"]), 6)
        self.assertEqual(c1["influence"], [{**influence_row(self.writers["E4-krea"], b=(True, True), a=(True, False)),
                                            "endpoint": "endpoint:e4-krea-test"}])
        self.assertEqual(c1["price_scale"], PRICE_SCALE)
        self.assertEqual({r["endpoint_id"] for r in c1["revisions"]}, {f"endpoint:{w.run_id}" for w in self.writers.values()})
        self.assertEqual(c1["cold_pull_scores"], [])

    def test_outputs_hold_no_raw_ids(self):
        for name in ("numbers.json", "tables.md"):
            text = (self.out / name).read_text()
            for w in self.writers.values():
                self.assertNotIn(w.endpoint_id, text, name)
                self.assertNotIn(f"{w.run_id}-worker-", text, name)
                self.assertNotIn(f"{w.run_id}-job-", text, name)

    def test_exploratory_items(self):
        ex = self.numbers["exploratory"]
        residency = self.find(ex["residency_vs_model_load"], model="schnell", gpu="A40")
        self.assertEqual(residency["n"], 5)
        listing = self.find(ex["extra_listed_workers"], run_id="e3-schnell-test")
        # E3 starts two processes (episodes 0 and 2); the RESUMED episodes reuse them.
        self.assertEqual((listing["max_listed"], listing["polls_with_more_than_one"], listing["distinct_workers"]), (1, 0, 2))
        residual = self.find(ex["clock_residual_s"], run_id="e2-krea-test")
        self.assertLess(abs(residual["median_s"]), 0.001)
        self.assertEqual(self.find(ex["unexplained_delays"], arm="E2", model="krea")["n_with_modifier"], 0)

    def test_capacity_section_without_a_start_left_unpicked(self):
        capacity = self.numbers["capacity"]
        self.assertEqual(capacity["never_picked_up"], [])
        self.assertEqual(capacity["note"], "No job went without a pickup.")
        e2 = self.find(capacity["per_arm"], arm="E2")
        self.assertEqual((e2["n_jobs"], e2["capacity_wait"], e2["never_picked_up"], e2["longest_lower_bound_s"]), (25, 0, 0, None))

    def test_the_main_sections_hold_no_pilot_and_no_calibration_data(self):
        self.assertEqual(self.numbers["pilot"]["runs"], [])
        self.assertEqual(self.numbers["not_run"], [])  # no plan pairs given
        self.assertEqual(self.numbers["inputs"]["plan_pairs"], [])
        self.assertEqual(self.numbers["code"]["protocol_confirmatory_sha256"],
                         {"first_e0": None, "runs": {w.run_id: CONFIRMATORY_HASH for w in self.writers.values()}})

    def test_tables_markdown(self):
        tables = (self.out / "tables.md").read_text()
        for fragment in (
            "## Warm handler time (RQ2)",
            "| schnell | A40 | 21 | 2.200 | [2.000, 2.400] | 2.200 |",
            "UNLABELLED jobs: none.",
            "## C2: FlashBoot and existing-process starts at the 60 s gap",
            "| E3 FLASHBOOT | 4 | 0 | 4/4 (100%, 51-100%) | 4/4 (100%, 51-100%) |",
            "| E2 OFF | 2 | 2 | 2/4 (50%, 15-85%) | 0/4 (0%, 0-49%) |",
            "Not evaluable: each arm's 60 s cell needs at least 8 analysable starts: E3 has 4, E2 has 4.",
            "Excluded starts: E3: 2 first starts, 1 in flagged episodes, 0 flagged by the gap backstop, 0 KEPT_ALIVE, "
            "0 UNLABELLED; E2: 2 first starts, 0 in flagged episodes, 0 flagged by the gap backstop, 0 KEPT_ALIVE, "
            "0 UNLABELLED.",
            "KEPT_ALIVE starts by arm and gap (the worker never scaled down: neither a resume nor a fresh start, so "
            "outside C2; a platform finding): none.",
            "observed difference 0.5000, p = 0.2500 over 4 assignments (exact).",
            "Break-even price ratio L40S/A40: 1.750 (recorded rates: NVIDIA L40S in E4's first run_start over NVIDIA A40 "
            "in E2's first run_start).",
            "| schnell | 9 | 0.500 [0.500, 0.500] | 2.000 [2.000, 2.000] | 0.875 | L40S cheaper per image |",
            "| a | schnell | A40 | COLD_CACHED | 4 | 1 | 0.00610 |",
            "| E3 | FLASHBOOT | A40 | 60 | 4 |",
            "Starts excluded: 6 first starts (below), 1 in flagged episodes, 0 flagged by the gap backstop, 0 without a gap.",
            "Each endpoint's first start (episode 0, or no earlier picked-up job):",
            "| E2 | OFF | A40 | 2 | 2 | 0 |",
            "Scope: `all`, every E2-E4 run in the data directory: the confirmatory C1 (PROTOCOL 7).",
            "Confirmatory definition: (b); the other is descriptive.",
            "| a (selected) | as is (no fitted constant) | passes | 6/6 | 6/6 | 0.40% | 1/1 | 0.40 | 1.20 | "
            "1.010 [0.980, 1.040] | -0.30 [-1.10, 0.60] |",
            "| b | given constants (no fit) | fails | 5/6 | 5/6 | 1.20% | 1/1 | 0.40 | 1.20 | 1.010 [0.980, 1.040] "
            "| -0.30 [-1.10, 0.60] |",
            "| b | E4 | 2 | 0 | 0 | 2 | 1 |",
            "| endpoint:e4-krea-test | E4 | yes | no | no | 1.20% | 1.50 | 1.25 | 4 | yes |",
            "In-sample (marked) endpoints of (b): none.",
            "| a | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 |",
            "Crash-restart groups scored descriptively: none.",
            "Cross-fitting: not available ((b) was not cross-fitted (basis: given constants (no fit))).",
            "Within-GPU check (descriptive): not available (reconcile was given constants, so nothing was fitted).",
            "| a | 1 | 1 | 1 | 6 | E2: 0; E3: 1; E4: 0 |",
            "Leaving one endpoint out flips (b) for 1 of 1 and (a) for 0 of 1; the within-GPU check was not computed "
            "(reconcile was given constants, so nothing was fitted):",
            "| endpoint | arm | judged for (b) | (b) without it | (b) flips | (a) without it | (a) flips | within-GPU check "
            "without it | within-GPU check flips |",
            "| endpoint:e4-krea-test | E4 | yes | passes | yes | passes | no | n/a (no fit) | n/a |",
            "- scale: 1.0067",
            "- bills for endpoint:e2-schnell-test were read 2.5 h after the run",
            "Failed jobs (status not COMPLETED, or a failure in the output): 0. Censored starts (cancelled after the capacity censor): 0.",
            "| e2-schnell-test | E2 | schnell | A40 | OFF | 5 | 13 | completed | 1 | 2025-12-12T00:40:00Z | yes | 30 (30 usable, "
            "0 status-unreliable, 0 failed) | 0 |",
            "## Capacity waits and starts never picked up (descriptive)",
            "| E2 | 25 | 0 | n/a | 0 | 0 | 0 | 0 | 0 | n/a |",
            "## Caveats (PROTOCOL 8)",
            "## Pilot (E1): exploratory, never confirmatory",
            "E1 runs: none.",
        ):
            self.assertIn(fragment, tables)
        self.assertNotIn("Not evaluable: a", tables)

    def test_tables_render_the_same_from_numbers_json(self):
        written = json.loads((self.out / "numbers.json").read_text())
        self.assertEqual(analysis.render_tables(written), (self.out / "tables.md").read_text())


class RatesTests(unittest.TestCase):
    def test_missing_rates_are_reported_not_invented(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            a40 = RunWriter(raw, "E2", "schnell", T_BASE).write(rates=False)
            l40s = RunWriter(raw, "E4", "schnell", T_BASE + 20_000).write(rates=False)
            # Neither a rates.json beside the events nor a reconcile report's rates may stand in.
            (a40.dir / "rates.json").write_text(json.dumps({"rates": RATES_BY_GPU["A40"]}))
            report = {"selected": None, "c1": {}, "sessions": [], "notes": [], "rates": {"NVIDIA A40": 0.0004, "NVIDIA L40S": 0.0007}}
            numbers = analysis.summarize([a40.dir, l40s.dir], reconcile_report=report, out_dir=Path(tmp) / "out", n_boot=200)
            be = numbers["price_performance"]["break_even"]
            self.assertIsNone(be["break_even"])
            self.assertEqual(be["source"], "rates not recorded: E2's first run_start (e2-schnell-test) has no rate for NVIDIA "
                                           "A40; E4's first run_start (e4-schnell-test) has no rate for NVIDIA L40S")
            row_ = numbers["price_performance"]["models"][0]
            self.assertEqual((row_["n_pairs"], row_["speedup_base_over_alt"]), (9, 2.0))  # times are still compared
            self.assertIsNone(row_["cost_ratio_alt_over_base"])
            self.assertEqual(row_["verdict"], f"no verdict ({be['source']})")
            for marginal in numbers["cost_per_image"]["warm_marginal"]:
                self.assertIsNone(marginal["usd_per_s"])
                self.assertIsNone(marginal["usd_per_image"])
                self.assertEqual(marginal["rate_note"], "rates not recorded")
            self.assertEqual([r["rates_source"] for r in numbers["inputs"]["runs"]], [None, None])
            self.assertIn("e2-schnell-test: rates not recorded (no run_start.rates)", numbers["warnings"])
            tables = (Path(tmp) / "out" / "tables.md").read_text()
            self.assertIn(f"Break-even price ratio L40S/A40: not available ({be['source']}).", tables)
            self.assertIn("| schnell | A40 | NVIDIA A40 | rates not recorded | 2.200 | n/a |", tables)

    def test_rates_for_one_gpu_only_name_what_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            a40 = RunWriter(raw, "E2", "schnell", T_BASE).write()
            l40s = RunWriter(raw, "E4", "schnell", T_BASE + 20_000).write(rates=False)
            numbers = analysis.summarize([a40.dir, l40s.dir], out_dir=Path(tmp) / "out", n_boot=200)
            be = numbers["price_performance"]["break_even"]
            self.assertIsNone(be["break_even"])
            self.assertEqual(be["source"], "rates not recorded: E4's first run_start (e4-schnell-test) has no rate for NVIDIA L40S")
            marginal = {m["gpu"]: m for m in numbers["cost_per_image"]["warm_marginal"]}
            self.assertEqual(marginal["A40"]["usd_per_s"], 0.0004)
            self.assertEqual(marginal["L40S"]["rate_note"], "no recorded rate for NVIDIA L40S")

    def test_the_break_even_uses_each_arms_first_run_start_by_time(self):
        """[M12] The L40S rate of E4's earliest run_start over the A40 rate of E2's earliest run_start;
        later runs' rates (a re-attempt after a price change, say) do not enter it."""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            late_e2 = RunWriter(raw, "E2", "schnell", T_BASE + 50_000, suffix="late")
            late_e2.start_extra = {"rates": {"NVIDIA A40": 0.0005}, "rates_sha256": costmodel.rates_sha256({"NVIDIA A40": 0.0005})}
            early_e2 = RunWriter(raw, "E2", "krea", T_BASE)
            early_e4 = RunWriter(raw, "E4", "schnell", T_BASE + 10_000)
            late_e4 = RunWriter(raw, "E4", "krea", T_BASE + 60_000)
            late_e4.start_extra = {"rates": {"NVIDIA L40S": 0.0009}, "rates_sha256": costmodel.rates_sha256({"NVIDIA L40S": 0.0009})}
            dirs = [w.write().dir for w in (late_e2, early_e2, early_e4, late_e4)]
            be = analysis.summarize(dirs, out_dir=Path(tmp) / "out", n_boot=200)["price_performance"]["break_even"]
            self.assertEqual((be["base_run_id"], be["alt_run_id"], be["break_even"]), ("e2-krea-test", "e4-schnell-test", 1.75))
            without_e4 = analysis.summarize(dirs[:2], out_dir=Path(tmp) / "out2", n_boot=200)["price_performance"]["break_even"]
            self.assertEqual((without_e4["break_even"], without_e4["source"]), (None, "rates not recorded: no E4 run_start"))

    def test_disagreeing_snapshots_and_a_bad_digest_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            first = RunWriter(raw, "E2", "schnell", T_BASE).write()
            second = RunWriter(raw, "E3", "schnell", T_BASE + 20_000).write()
            events = read_events(second)
            events[0]["rates"] = {"NVIDIA A40": 0.0006, "NVIDIA RTX A6000": 0.0004}  # rates_sha256 left as it was
            write_events(second, events)
            numbers = analysis.summarize([first.dir, second.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertIn("run_start.rates for NVIDIA A40 differ between runs; the median is used", numbers["warnings"])
            self.assertIn("e3-schnell-test: run_start.rates_sha256 does not match costmodel.rates_sha256 of run_start.rates",
                          numbers["warnings"])
            marginal = numbers["cost_per_image"]["warm_marginal"][0]
            self.assertEqual(marginal["usd_per_s"], 0.0005)  # the warm marginal cost takes the median of the runs' rates


class SummarizeEdgeTests(unittest.TestCase):
    def test_defaults_without_rates_report_or_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E3", "schnell", T_BASE).write(rates=False)
            missing = Path(tmp) / "raw" / "no-events-here"
            missing.mkdir()
            numbers = analysis.summarize([w.dir, missing], n_boot=200)
            self.assertTrue((Path(tmp) / "analysis" / "numbers.json").is_file())
            self.assertTrue((Path(tmp) / "analysis" / "tables.md").is_file())
            self.assertIsNone(numbers["price_performance"]["break_even"]["break_even"])
            self.assertFalse(numbers["C2"]["evaluable"])
            self.assertEqual(numbers["C1"], {"available": False, "reason": "no reconcile report given"})
            self.assertFalse(numbers["cost_per_image"]["by_burst"]["available"])
            self.assertEqual(numbers["bill_components"]["reason"], "no bills folder given")
            self.assertIn("skipped no-events-here: no events.jsonl", numbers["warnings"])

    def test_no_run_directories_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                analysis.summarize([Path(tmp)], out_dir=Path(tmp) / "out")

    def test_a_run_without_an_idle_timeout_is_skipped_not_defaulted(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            good = RunWriter(raw, "E2", "schnell", T_BASE).write()
            bad = RunWriter(raw, "E2", "krea", T_BASE + 20_000).write()
            events = read_events(bad)
            for e in events:
                if e["type"] == "run_start":
                    del e["settings"]["idle_timeout_s"]
                if e["type"] == "endpoint_created":
                    del e["response"]["workers"]["idleTimeout"]
                if e["type"] == "endpoint_verified":
                    del e["workers"]["idleTimeout"]
            write_events(bad, events)
            numbers = analysis.summarize([good.dir, bad.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual([r["run_id"] for r in numbers["inputs"]["runs"]], ["e2-schnell-test"])
            self.assertTrue(any(w.startswith("skipped e2-krea-test: no usable idle timeout in run e2-krea-test")
                                for w in numbers["warnings"]), numbers["warnings"])
            with self.assertRaises(ValueError):
                analysis.summarize([bad.dir], out_dir=Path(tmp) / "out2")

    def test_a_run_without_a_run_start_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            good = RunWriter(raw, "E2", "schnell", T_BASE).write()
            bad = RunWriter(raw, "E2", "krea", T_BASE + 20_000).write()
            write_events(bad, [e for e in read_events(bad) if e["type"] != "run_start"])
            numbers = analysis.summarize([good.dir, bad.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual([r["run_id"] for r in numbers["inputs"]["runs"]], ["e2-schnell-test"])
            self.assertIn("skipped e2-krea-test: no run_start event (only runs with a run_start are analysed)", numbers["warnings"])

    def test_a_failure_in_the_output_makes_a_job_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            failure = {"type": "cuda_oom", "stage": "generate", "exc_type": "OutOfMemoryError", "message": "out of memory",
                       "proc_uuid": None, "jobs_served_before": None, "pickup_wall": None, "end_wall": None, "worker_id": None}
            for e in events:
                if e["type"] != "job_done":
                    continue
                if e["job_seq"] in (0, 2):  # a handled failure: COMPLETED, with `failure` in the output
                    e["output"]["failure"] = dict(failure, proc_uuid=e["output"]["proc"]["proc_uuid"])
                    e["failure"] = e["output"]["failure"]
                if e["job_seq"] == 3:
                    e["status"] = "FAILED"
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            labels = numbers["labels"]
            self.assertEqual((labels["failed_jobs"], labels["failure_types"]), (3, {"cuda_oom": 2, "status FAILED": 1}))
            self.assertEqual(labels["total"]["counts"]["WARM"], 9)  # failed jobs keep their labels
            self.assertEqual(numbers["warm"][0]["n"], 7)  # but are no warm samples
            group = numbers["startup"][0]
            self.assertEqual((group["n_starts"], group["n_failed_excluded"]), (2, 1))
            self.assertEqual(numbers["capacity"]["never_picked_up"], [])  # a FAILED job ran: it was picked up

    def test_stopped_runs_and_censored_starts_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            end = events.pop()  # run_end
            last = events[-1]["t_wall"]
            submit = last + 60.0
            events.append({"type": "submit", "t_wall": submit, "t_mono": 0.0, "run_id": w.run_id, "seq": len(events),
                           "job_seq": 99, "episode": 9, "role": "start", "gap_target_s": 60.0, "prompt_idx": 0, "seed": 1000,
                           "job_id": "job-censored-0099", "submit_wall": submit, "t_ans": submit + 0.1, "policy": {}})
            events.append({"type": "job_done", "t_wall": submit + 2700.0, "t_mono": 0.0, "run_id": w.run_id, "seq": len(events),
                           "job_seq": 99, "job_id": "job-censored-0099", "status": "CANCELLED", "delay_ms": None, "exec_ms": None,
                           "worker_id": None, "output": None, "failure": None, "error": None,
                           "client_terminal_wall": submit + 2700.0, "censored": True})
            events.append({"type": "deviation", "t_wall": submit + 2700.5, "t_mono": 0.0, "run_id": w.run_id, "seq": len(events),
                           "kind": "host_sleep", "detail": "test"})
            events.append({"type": "stop", "t_wall": submit + 2701.0, "t_mono": 0.0, "run_id": w.run_id, "seq": len(events),
                           "reason": "censored_twice", "detail": "test"})
            events.append(dict(end, status="stopped", seq=len(events), t_wall=submit + 2800.0))
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            run = numbers["inputs"]["runs"][0]
            self.assertEqual((run["end_status"], run["stop_reasons"], run["stop_detail"], run["n_deviations"]),
                             ("stopped", ["censored_twice"], "test", 1))
            self.assertIn("e2-schnell-test: the run ended stopped (censored_twice); its numbers cover what ran", numbers["warnings"])
            labels = numbers["labels"]
            self.assertEqual((labels["censored_jobs"], labels["failure_types"]), (1, {"status CANCELLED": 1}))
            (row_,) = numbers["capacity"]["never_picked_up"]
            self.assertEqual((row_["job_seq"], row_["outcome"], row_["wait_lower_bound_s"], row_["bound"]),
                             (99, "censored", 2700.0, "submit to the cancel"))
            self.assertIn("| stopped (censored_twice) | 1 | 2025-12-12T00:40:00Z | yes |", (Path(tmp) / "out" / "tables.md").read_text())

    def test_an_output_in_another_schema_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            done = next(e for e in events if e["type"] == "job_done")
            done["output"]["schema"] = "s2zb.job.v1"
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual(numbers["inputs"]["runs"][0]["output_schemas"], {"s2zb.job.v1": 1, "s2zb.job.v2": 11})
            self.assertIn("e2-schnell-test: 1 job output(s) use a schema other than s2zb.job.v2: s2zb.job.v1", numbers["warnings"])

    def test_reconcile_report_may_be_a_json_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            writers = build_dataset(tmp)
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(burst_report(writers)))
            numbers = analysis.summarize([w.dir for w in writers.values()], reconcile_report=path, out_dir=Path(tmp) / "out",
                                         n_boot=200)
            self.assertTrue(numbers["cost_per_image"]["by_burst"]["available"])
            self.assertTrue(numbers["C1"]["available"])

    def test_reconcile_report_may_be_a_dataclass_holding_tuples(self):
        class WithToDict:
            def __init__(self, data):
                self.data = data

            def to_dict(self):
                return self.data

        with tempfile.TemporaryDirectory() as tmp:
            writers = build_dataset(tmp)
            run_dirs = [w.dir for w in writers.values()]
            for report in (FakeReport.of(burst_report(writers)), WithToDict(burst_report(writers))):
                numbers = analysis.summarize(run_dirs, reconcile_report=report, out_dir=Path(tmp) / "out", n_boot=200)
                rows = numbers["cost_per_image"]["by_burst"]["rows"]
                self.assertEqual({r["burst"]: r["median_usd_per_image"] for r in rows if r["model"] == "schnell"},
                                 {1: 0.0204, 2: 0.0108, 3: 0.0076, 4: 0.0061})
                self.assertEqual((numbers["C1"]["selected"], numbers["warnings"]), ("a", []))

    def test_an_unpriced_session_is_skipped_by_the_burst_costs_with_its_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            writers = build_dataset(tmp)
            report = burst_report(writers)
            report["sessions"][0] = dict(report["sessions"][0], usd=None, unpriced_start="its first job is UNLABELLED")
            numbers = analysis.summarize([w.dir for w in writers.values()], reconcile_report=report, out_dir=Path(tmp) / "out",
                                         n_boot=200)
            self.assertEqual(numbers["cost_per_image"]["by_burst"]["skipped_sessions"],
                             {"no logged jobs match the session": 1,
                              "the session's start cannot be priced (its first job is UNLABELLED)": 1})

    def test_events_missing_run_id_still_count_for_their_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            for e in events:
                if e["type"] == "workers":
                    del e["run_id"]
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            counts = numbers["labels"]["total"]["counts"]
            self.assertEqual((counts["COLD_PULL"], counts["COLD_CACHED"], counts["UNLABELLED"]), (1, 1, 0))

    def test_unlabelled_starts_are_counted_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            for e in events:  # every poll fails: COLD_PULL and COLD_CACHED can no longer be proven
                if e["type"] == "workers":
                    e["workers"], e["http_status"] = None, 503
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            e2 = numbers["regimes"]["pooled"][0]
            self.assertEqual((e2["n_starts"], e2["n_unlabelled"], e2["n_labelled"]), (2, 1, 1))
            self.assertEqual(e2["shares"]["PRE_STARTED"]["share"], 1.0)
            first = numbers["regimes"]["first_start_after_create"]["pooled"][0]
            self.assertEqual((first["n_starts"], first["n_unlabelled"]), (1, 1))
            reasons = numbers["labels"]["unlabelled_reasons"]
            self.assertEqual(sum(reasons.values()), 2)
            (reason,) = reasons  # the labeller's own wording; one reason for both starts
            self.assertEqual(numbers["labels"]["unlabelled_by_arm"], {"E2": {reason: 2}})
            self.assertEqual((e2["unlabelled_reasons"], first["unlabelled_reasons"]), ({reason: 1}, {reason: 1}))
            self.assertEqual(numbers["inputs"]["runs"][0]["polls"]["failed"], numbers["inputs"]["runs"][0]["polls"]["total"])

    def test_without_episode_numbers_the_first_start_of_a_run_stands_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            for e in events:
                if e["type"] == "submit":
                    del e["episode"]
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            firsts = [j for j in numbers["labels"]["jobs"] if j["first_start_after_create"]]
            self.assertEqual([(j["job_seq"], j["label"]) for j in firsts], [(0, "COLD_PULL")])

    def test_bad_plan_pairs_and_code_now_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            with self.assertRaises(ValueError):
                analysis.summarize([w.dir], out_dir=Path(tmp) / "out", plan_pairs=[("E2",)])
            with self.assertRaises(ValueError):
                analysis.summarize([w.dir], out_dir=Path(tmp) / "out", plan_pairs=["E2"])
            with self.assertRaises(ValueError):
                analysis.summarize([w.dir], out_dir=Path(tmp) / "out", code_now={"sha256": "x", "files": {"a": 1}})
            with self.assertRaises(TypeError):
                analysis.summarize([w.dir], out_dir=Path(tmp) / "out", code_now="x")


class FixtureLabelTests(unittest.TestCase):
    """The synthetic runs must label as intended under the labeller's rules 2 and 3 (v0.4's or v0.5's),
    or every count built on them tests nothing: RESUMED needs a window poll that decides scaled down;
    KEPT_ALIVE a window poll before the submit that decides kept alive and none that decides scaled
    down; polls that decide neither rule leave the start UNLABELLED."""

    @staticmethod
    def decided(polls):
        """(kept alive, scaled down) window decisions, from v0.5's gap_polls keys or v0.4's."""
        if "scaled_down" in polls:
            return polls["kept_alive"], polls["scaled_down"]
        return polls["decisive"] if polls["running"] == polls["n"] else 0, polls["not_running"]

    def check(self, writers):
        for name, writer in writers.items():
            labels = start_labels(writer)
            self.assertEqual(sorted(labels), list(range(len(writer.episodes))), name)
            for k, episode in enumerate(writer.episodes):
                regime, label = episode["regime"], labels[k]
                with self.subTest(run=name, episode=k, regime=regime):
                    self.assertEqual(label.label, INTENDED.get(regime, regime))
                    self.check_evidence(regime, label)

    def check_evidence(self, regime, label):
        polls = label.evidence["gap_polls"]
        if regime not in SAME_PROCESS:
            self.assertIsNone(polls)
            return
        kept, scaled = self.decided(polls)
        if regime == "RESUMED":
            self.assertGreaterEqual(scaled, 1)
        elif regime == "KEPT_ALIVE":
            self.assertEqual(scaled, 0)
            self.assertGreaterEqual(kept, 1)
        else:
            self.assertEqual(label.evidence["reason"], constants.SCALE_DOWN_UNOBSERVED)
            self.assertEqual((kept, scaled), (0, 0))  # its RUNNING polls decide nothing

    def test_every_start_of_every_dataset_gets_its_intended_label(self):
        for build in (build_dataset, kept_alive_dataset, v04_dataset, c2_dataset):
            with tempfile.TemporaryDirectory() as tmp:
                self.check(build(tmp))

    def test_a_clocked_pilot_run_gets_its_intended_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check({"E1": RunWriter(Path(tmp) / "raw", "E1", "schnell", T_BASE, clock=True).write()})

    def test_a_resumed_start_after_a_short_gap_still_shows_the_scale_down(self):
        # The THROTTLED poll sits in the scale-down window whatever the gap (v0.3's gap / 2 left it in
        # the first idle timeout + tolerance for gaps of 14 s or less, where it decides nothing).
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E3", "schnell", T_BASE)
            w.plan = [(60.0, "COLD_PULL"), (10.0, "RESUMED")]
            self.assertEqual(start_labels(w.write())[1].label, labeller.RESUMED)

    def test_no_same_process_fixture_inside_the_idle_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E3", "schnell", T_BASE)
            w.plan = [(60.0, "COLD_PULL"), (5.0, "RESUMED")]
            with self.assertRaises(AssertionError):
                w.write()


class UnlabelledAndNoPickupTests(unittest.TestCase):
    """UNLABELLED counts by reason per arm (scale_down_unobserved among them), and the starts never
    picked up [M9] listed next to the CAPACITY_WAIT counts, waits as lower bounds."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.writers = v04_dataset(cls.tmp.name)
        cls.out = Path(cls.tmp.name) / "out"
        cls.numbers = analysis.summarize([w.dir for w in cls.writers.values()], out_dir=cls.out, n_boot=200)
        cls.tables = (cls.out / "tables.md").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def find(self, rows, **keys):
        return find(self, rows, **keys)

    def reasons(self):
        """The labeller's reasons for the expired (E3) and censored (E2) starts: no pickup evidence."""
        e3 = start_labels(self.writers["E3-schnell"])[3].evidence["reason"]
        e2 = start_labels(self.writers["E2-schnell"])[1].evidence["reason"]
        return e3, e2

    def test_unlabelled_jobs_are_counted_by_reason_per_arm(self):
        expired, censored = self.reasons()
        # v0.5's labeller says no_pickup [M9]; before it lands, the reason names the missing proc block.
        self.assertTrue(all(r == constants.NO_PICKUP or r.startswith("output.proc missing") for r in (expired, censored)))
        labels = self.numbers["labels"]
        expected = {"E2": {censored: 1}, "E3": dict(sorted(Counter([expired, constants.SCALE_DOWN_UNOBSERVED]).items()))}
        self.assertEqual(labels["unlabelled_by_arm"], expected)
        unobserved = self.find(labels["jobs"], run_id="e3-schnell-test", episode=2, role="start")
        self.assertEqual((unobserved["label"], unobserved["rule"], unobserved["unlabelled_reason"]),
                         ("UNLABELLED", 8, constants.SCALE_DOWN_UNOBSERVED))
        self.assertEqual(labels["total"]["counts"]["UNLABELLED"], 3)
        self.assertEqual(self.find(labels["per_run"], run_id="e2-schnell-test")["unlabelled_reasons"], {censored: 1})

    def test_a_start_after_a_start_never_picked_up_is_flagged_by_the_gap_backstop(self):
        """[M8] The start after the censored (E2) and the expired (E3) start waited the scheduled gap
        after a job that never ran, so its idle gap from the last picked-up job is far past the target."""
        gap = self.numbers["gap_backstop"]
        flagged = {(f["run_id"], f["episode"]): f for f in gap["flagged"]}
        self.assertEqual(sorted(flagged), [("e2-schnell-test", 2), ("e3-schnell-test", 4)])
        e2 = flagged[("e2-schnell-test", 2)]
        self.assertEqual(e2["target_s"], 60.0)
        # The censored start was submitted 60 s after the last picked-up job ended and cancelled
        # CENSOR_S later; the next start came 60 s after that.
        self.assertAlmostEqual(e2["idle_gap_s"], 60.0 + CENSOR_S + 60.0, delta=0.01)
        self.assertEqual((gap["first_starts"], gap["first_starts_no_earlier_pickup"]), (2, 0))
        self.assertEqual(self.numbers["regimes"]["excluded_gap_backstop"], 2)

    def test_regime_cells_and_c2_count_their_unlabelled_starts_by_reason(self):
        expired, censored = self.reasons()
        regimes = self.numbers["regimes"]
        long_gap = self.find(regimes["pooled"], arm="E3", gap_s=600.0)
        self.assertEqual((long_gap["n_unlabelled"], long_gap["unlabelled_reasons"]), (1, {constants.SCALE_DOWN_UNOBSERVED: 1}))
        c2 = self.numbers["C2"]
        self.assertFalse(c2["evaluable"])
        # E3: RESUMED (the COLD_CACHED start is gap-flagged); E2: PRE_STARTED (the COLD_CACHED start is gap-flagged).
        self.assertEqual(c2["table"], [[1, 0], [1, 0]])
        self.assertEqual(c2["excluded"]["E3"], {"first_start_after_create": 1, "flagged_episodes": 0, "gap_backstop": 1,
                                                "kept_alive": 0, "unlabelled": 1, "unlabelled_reasons": {expired: 1}})
        self.assertEqual(c2["excluded"]["E2"], {"first_start_after_create": 1, "flagged_episodes": 0, "gap_backstop": 1,
                                                "kept_alive": 0, "unlabelled": 1, "unlabelled_reasons": {censored: 1}})
        self.assertIn(f"E3: 1 first starts, 0 in flagged episodes, 1 flagged by the gap backstop, 0 KEPT_ALIVE, 1 UNLABELLED "
                      f"({expired} 1); E2: 1 first starts, 0 in flagged episodes, 1 flagged by the gap backstop, 0 KEPT_ALIVE, "
                      f"1 UNLABELLED ({censored} 1).", self.tables)
        self.assertIn(f"UNLABELLED starts by reason: E2 at 60 s: {censored} 1; E3 at 60 s: {expired} 1; "
                      f"E3 at 600 s: {constants.SCALE_DOWN_UNOBSERVED} 1.", self.tables)

    def test_unlabelled_table_by_reason_and_arm(self):
        expired, censored = self.reasons()
        rows = {censored: (1, 0), expired: (0, 1), constants.SCALE_DOWN_UNOBSERVED: (0, 1)}
        if expired == censored:
            rows[expired] = (1, 1)
        self.assertIn(f"UNLABELLED jobs by reason and arm ({constants.SCALE_DOWN_UNOBSERVED}: a same-process start after a "
                      "long gap whose worker polls showed neither that the worker kept running nor that it scaled down):",
                      self.tables)
        self.assertIn("| reason | E2 | E3 | all |", self.tables)
        for reason, (e2, e3) in rows.items():
            self.assertIn(f"| {reason} | {e2} | {e3} | {e2 + e3} |", self.tables)

    def test_starts_never_picked_up_are_listed_with_lower_bound_waits(self):
        capacity = self.numbers["capacity"]
        censored = self.find(capacity["never_picked_up"], arm="E2")
        self.assertEqual({k: censored[k] for k in ("run_id", "job_seq", "episode", "role", "outcome", "wait_lower_bound_s",
                                                   "bound", "modifiers")},
                         {"run_id": "e2-schnell-test", "job_seq": 4, "episode": 1, "role": "start", "outcome": "censored",
                          "wait_lower_bound_s": CENSOR_S, "bound": "submit to the cancel", "modifiers": ["CAPACITY_WAIT"]})
        expired = self.find(capacity["never_picked_up"], arm="E3")
        # The last IN_QUEUE answer was logged 571 s after submit; the job expired at 600 s.
        self.assertEqual((expired["outcome"], expired["wait_lower_bound_s"], expired["bound"], expired["modifiers"]),
                         ("expired", 571.0, "submit to the last status answer", []))
        e2 = self.find(capacity["per_arm"], arm="E2")
        self.assertEqual({k: e2[k] for k in ("n_jobs", "capacity_wait", "never_picked_up", "never_picked_up_starts",
                                             "censored", "expired", "other", "longest_lower_bound_s")},
                         {"n_jobs": 13, "capacity_wait": 1, "never_picked_up": 1, "never_picked_up_starts": 1, "censored": 1,
                          "expired": 0, "other": 0, "longest_lower_bound_s": CENSOR_S})
        e3 = self.find(capacity["per_arm"], arm="E3")
        self.assertEqual((e3["capacity_wait"], e3["never_picked_up"], e3["expired"], e3["longest_lower_bound_s"]), (0, 1, 1, 571.0))

    def test_the_note_says_they_are_the_longest_waits_and_carry_no_modifier(self):
        note = self.numbers["capacity"]["note"]
        self.assertTrue(note.startswith("Starts never picked up are the longest waits. Their waits are lower bounds: "
                                        "submit to the cancel for a censored start, else submit to the last status answer."))
        # The censored start's polls listed no worker at all, so it alone carries the modifier.
        self.assertTrue(note.endswith("a start carries CAPACITY_WAIT only when its polls listed no worker at all, which held "
                                      "for 1 of these 2; the CAPACITY_WAIT counts above leave out the other 1 (no "
                                      "modifier)."), note)
        none, flagged = {"modifiers": []}, {"modifiers": ["CAPACITY_WAIT"]}
        self.assertTrue(analysis._no_pickup_note([none, none]).endswith(
            "so they carry no modifier and the CAPACITY_WAIT counts above leave them out."))
        self.assertTrue(analysis._no_pickup_note([flagged]).endswith(
            "which held for every one of them, so the CAPACITY_WAIT counts above include them."))

    def test_capacity_tables(self):
        for fragment in (
            "## Capacity waits and starts never picked up (descriptive)",
            "| arm | jobs | CAPACITY_WAIT | its median lower bound (s) | never picked up | of them starts | censored | expired "
            "| other | longest wait, lower bound (s) |",
            "| E2 | 13 | 1 | 2670.0 | 1 | 1 | 1 | 0 | 0 | 2700.0 |",
            "| E3 | 17 | 0 | n/a | 1 | 1 | 0 | 1 | 0 | 571.0 |",
            "Starts never picked up:",
            "| E2 | e2-schnell-test | 4 | 1 | start | censored | 2700.0 | submit to the cancel | CAPACITY_WAIT |",
            "| E3 | e3-schnell-test | 12 | 3 | start | expired | 571.0 | submit to the last status answer | none |",
        ):
            self.assertIn(fragment, self.tables)
        self.assertLess(self.tables.index("## C1: billing"), self.tables.index("## Capacity waits and starts never picked up"))
        self.assertLess(self.tables.index("## Capacity waits and starts never picked up"), self.tables.index("## Exploratory"))

    def test_a_job_seen_in_progress_was_picked_up_even_without_an_output(self):
        # A TTL drops even a running job: a status answer that showed it IN_PROGRESS proves a pickup [M9].
        with tempfile.TemporaryDirectory() as tmp:
            writer = v04_dataset(tmp)["E3-schnell"]
            events = read_events(writer)
            answers = [e for e in events if e["type"] == "status" and e["http_status"] == 200]  # the expired job's only
            answers[-1]["body"]["status"] = "IN_PROGRESS"
            write_events(writer, events)
            numbers = analysis.summarize([writer.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual(numbers["capacity"]["never_picked_up"], [])
            self.assertEqual(numbers["capacity"]["note"], "No job went without a pickup.")

    def test_a_terminal_status_alone_is_no_pickup_evidence(self):
        # [M9] delayTime, a worker id and a terminal status are not pickup evidence; only a pickup
        # stamp or an IN_PROGRESS (or RUNNING) answer is.
        with tempfile.TemporaryDirectory() as tmp:
            writer = v04_dataset(tmp)["E3-schnell"]
            events = read_events(writer)
            done = next(e for e in events if e["type"] == "job_done" and e["output"] is None)
            done.update(status="FAILED", delay_ms=600_000, worker_id="test-other-worker")
            write_events(writer, events)
            numbers = analysis.summarize([writer.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual([r["job_seq"] for r in numbers["capacity"]["never_picked_up"]], [done["job_seq"]])

    def test_the_labellers_no_pickup_reason_lists_a_job(self):
        writer = self.writers["E3-schnell"]
        with stub_labels({(writer.run_id, 13): {"label": labeller.UNLABELLED, "evidence": {"reason": constants.NO_PICKUP}}}):
            numbers = analysis.summarize([writer.dir], out_dir=Path(self.tmp.name) / "stub", n_boot=200)
        self.assertIn(13, [r["job_seq"] for r in numbers["capacity"]["never_picked_up"]])

    def test_jobs_never_picked_up_are_no_failure_type_and_keep_their_status(self):
        self.assertEqual(self.numbers["labels"]["failure_types"], {"no terminal status": 1, "status CANCELLED": 1})
        self.assertEqual(self.numbers["labels"]["censored_jobs"], 1)

    def test_tables_render_the_same_from_numbers_json(self):
        written = json.loads((self.out / "numbers.json").read_text())
        self.assertEqual(analysis.render_tables(written), self.tables)


class KeptAliveTests(unittest.TestCase):
    """KEPT_ALIVE is a regime category of its own and leaves C2 entirely."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.writers = kept_alive_dataset(cls.tmp.name)
        cls.out = Path(cls.tmp.name) / "out"
        cls.numbers = analysis.summarize([w.dir for w in cls.writers.values()], out_dir=cls.out, n_boot=200)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def find(self, rows, **keys):
        return find(self, rows, **keys)

    def test_kept_alive_starts_are_labelled(self):
        counts = self.numbers["labels"]["total"]["counts"]
        self.assertEqual((counts["KEPT_ALIVE"], counts["RESUMED"]), (3, 2))
        kept = {(j["run_id"], j["episode"], j["role"], j["rule"]) for j in self.numbers["labels"]["jobs"] if j["label"] == "KEPT_ALIVE"}
        self.assertEqual(kept, {("e3-schnell-test", 4, "start", 2), ("e3-schnell-test", 5, "start", 2), ("e2-schnell-test", 3, "start", 2)})

    def test_regime_shares_list_kept_alive_as_its_own_category(self):
        pooled = self.numbers["regimes"]["pooled"]
        e3 = self.find(pooled, arm="E3", gap_s=60.0)
        self.assertEqual((e3["n_starts"], e3["n_labelled"]), (3, 3))
        lo, hi = stats.wilson_interval(1, 3)
        self.assertEqual(e3["shares"]["KEPT_ALIVE"], {"k": 1, "n": 3, "share": 0.3333, "ci": [round(lo, 4), round(hi, 4)]})
        self.assertEqual((e3["shares"]["RESUMED"]["k"], e3["shares"]["RESUMED"]["n"]), (2, 3))
        e3_long = self.find(pooled, arm="E3", gap_s=600.0)
        self.assertEqual((e3_long["counts"]["KEPT_ALIVE"], e3_long["counts"]["COLD_CACHED"]), (1, 1))
        self.assertIn("KEPT_ALIVE (the worker never scaled down) a category of its own", self.numbers["regimes"]["basis"])

    def test_c2_leaves_kept_alive_out_of_numerator_and_denominator(self):
        c2 = self.numbers["C2"]
        self.assertFalse(c2["evaluable"])  # 2 analysable starts per arm, fewer than C2_MIN_STARTS
        # E3 at 60 s: 2 RESUMED + 1 KEPT_ALIVE; E2 at 60 s: COLD_CACHED, PRE_STARTED + 1 KEPT_ALIVE.
        self.assertEqual(c2["table"], [[2, 0], [1, 1]])
        self.assertEqual((c2["share_on"]["k"], c2["share_on"]["n"], c2["share_on"]["share"]), (2, 2, 1.0))
        self.assertEqual((c2["share_off"]["k"], c2["share_off"]["n"]), (1, 2))
        none = {"gap_backstop": 0, "unlabelled": 0, "unlabelled_reasons": {}}
        self.assertEqual(c2["excluded"], {"E3": {"first_start_after_create": 1, "flagged_episodes": 0, "kept_alive": 1, **none},
                                          "E2": {"first_start_after_create": 1, "flagged_episodes": 0, "kept_alive": 1, **none}})
        schnell = self.find(c2["per_model"], model="schnell")
        self.assertEqual((schnell["on"]["existing"]["k"], schnell["on"]["existing"]["n"], schnell["off"]["existing"]["k"],
                          schnell["off"]["existing"]["n"]), (2, 2, 1, 2))

    def test_kept_alive_starts_are_counted_by_arm_and_gap(self):
        self.assertEqual(self.numbers["C2"]["kept_alive"], [
            {"arm": "E2", "gap_s": 60.0, "flashboot": "OFF", "n_kept_alive": 1, "n_starts": 3},
            {"arm": "E3", "gap_s": 60.0, "flashboot": "FLASHBOOT", "n_kept_alive": 1, "n_starts": 3},
            {"arm": "E3", "gap_s": 600.0, "flashboot": "FLASHBOOT", "n_kept_alive": 1, "n_starts": 2},
        ])

    def test_only_kept_alive_starts_leave_c2_with_nothing_to_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            # Every later start of either arm at 60 s is KEPT_ALIVE: nothing is left to compare.
            e3 = RunWriter(raw, "E3", "schnell", T_BASE)
            e3.plan = [(60.0, "COLD_PULL"), (60.0, "KEPT_ALIVE")]
            e2 = RunWriter(raw, "E2", "schnell", T_BASE + 20_000)
            e2.plan = [(60.0, "COLD_PULL"), (60.0, "KEPT_ALIVE")]
            numbers = analysis.summarize([e3.write().dir, e2.write().dir], out_dir=Path(tmp) / "out", n_boot=200)
            c2 = numbers["C2"]
            self.assertFalse(c2["evaluable"])
            self.assertEqual((c2["table"], c2["n_analysable"]), ([[0, 0], [0, 0]], {"E3": 0, "E2": 0}))
            self.assertEqual(c2["permutation"]["available"], False)
            self.assertEqual([k["n_kept_alive"] for k in c2["kept_alive"]], [1, 1])
            self.assertIn("E2 at 60 s: 1 of 1 starts; E3 at 60 s: 1 of 1 starts.", (Path(tmp) / "out" / "tables.md").read_text())

    def test_a_kept_alive_start_is_no_warm_sample_but_the_warm_jobs_after_it_are(self):
        row_ = self.find(self.numbers["warm"], model="schnell", gpu="A40")
        self.assertEqual(row_["n"], 30)  # 10 episodes x 3 warm jobs; no start job is a warm sample

    def test_a_burst_ends_where_a_kept_alive_job_continues_the_session(self):
        # A KEPT_ALIVE job continues its session after a fully billed gap; cutting a burst across
        # that gap (with the gap capped at the idle timeout) would be wrong.
        w = self.writers["E3-schnell"]
        resumed, kept = w.episodes[3], w.episodes[4]
        session = {"session_id": "s-kept", "run_id": w.run_id, "arm": "E3", "endpoint_id": w.endpoint_id, "start_def": "b",
                   "start_label": "RESUMED", "start_s": 1.5, "idle_s": 5.0, "billed_s": 100, "rate_usd_s": 0.0004, "usd": 0.04,
                   "first_pickup_wall": resumed["first_pickup"], "end_wall": kept["last_end"]}
        report = {"selected": None, "c1": {}, "sessions": [session], "notes": []}
        with mock.patch.object(analysis, "MAX_BURST", 6):
            numbers = analysis.summarize([w.dir], reconcile_report=report, out_dir=Path(self.tmp.name) / "burst", n_boot=200)
        rows = numbers["cost_per_image"]["by_burst"]["rows"]
        self.assertEqual([r["burst"] for r in rows], [1, 2, 3, 4])
        self.assertEqual({r["regime"] for r in rows}, {"RESUMED"})

    def test_tables_markdown(self):
        tables = (self.out / "tables.md").read_text()
        for fragment in (
            "| arm | FlashBoot | GPU | gap (s) | starts | KEPT_ALIVE | RESUMED | PRE_STARTED | COLD_CACHED | UNLABELLED |",
            "| arm | existing process (RESUMED or PRE_STARTED) | other analysable | share (Wilson CI) | RESUMED only (descriptive) |",
            "| E3 FLASHBOOT | 2 | 0 | 2/2 (100%, 34-100%) | 2/2 (100%, 34-100%) |",
            "Excluded starts: E3: 1 first starts, 0 in flagged episodes, 0 flagged by the gap backstop, 1 KEPT_ALIVE, 0 "
            "UNLABELLED; E2: 1 first starts, 0 in flagged episodes, 0 flagged by the gap backstop, 1 KEPT_ALIVE, 0 UNLABELLED.",
            "KEPT_ALIVE starts by arm and gap (the worker never scaled down: neither a resume nor a fresh start, so "
            "outside C2; a platform finding): E2 at 60 s: 1 of 3 starts; E3 at 60 s: 1 of 3 starts; E3 at 600 s: 1 of 2 starts.",
        ):
            self.assertIn(fragment, tables)
        written = json.loads((self.out / "numbers.json").read_text())
        self.assertEqual(analysis.render_tables(written), tables)

    def test_kept_alive_has_a_regime_panel_of_its_own_without_a_new_hue(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("matplotlib not installed")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import to_hex
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        from s2zbench import figures

        kit = figures._Kit(Figure, FigureCanvasAgg, Line2D, Patch)
        with matplotlib.rc_context(figures._RC):
            fig = figures._regime_shares(self.numbers, kit)
        panels = [ax for ax in fig.axes if ax.get_visible()]
        titles = [ax.get_title(loc="left") for ax in panels]  # figures._RC puts titles on the left
        self.assertEqual(titles, ["RESUMED", "KEPT_ALIVE", "PRE_STARTED", "COLD_CACHED"])
        hues = set()
        for ax, title in zip(panels, titles):
            for line in ax.lines:
                hue = to_hex(line.get_color())
                hues.add(hue)
                fill, ring = to_hex(line.get_markerfacecolor()), to_hex(line.get_markeredgecolor())
                # KEPT_ALIVE swaps fill and ring: the arm's own slot and marker shape, drawn hollow.
                expected = (figures.SURFACE, hue) if title == "KEPT_ALIVE" else (hue, figures.SURFACE)
                self.assertEqual((fill, ring), expected, title)
        self.assertEqual(hues, {figures.SLOTS[0], figures.SLOTS[1]})  # E2 and E3, nothing beyond the validated slots
        self.assertTrue(any("hollow: KEPT_ALIVE" in text.get_text() for text in fig.texts))


class C2Tests(unittest.TestCase):
    """[M7] C2 is evaluable with C2_MIN_STARTS analysable 60 s starts per arm; its numerator counts
    existing-process starts; the permutation test shuffles FlashBoot labels within each model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.writers = c2_dataset(cls.tmp.name)
        cls.out = Path(cls.tmp.name) / "out"
        cls.numbers = analysis.summarize([w.dir for w in cls.writers.values()], out_dir=cls.out, n_boot=200)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_an_evaluable_c2_runs_the_fisher_test_on_existing_process_starts(self):
        c2 = self.numbers["C2"]
        self.assertEqual((c2["evaluable"], c2["reason"], c2["n_analysable"]), (True, None, {"E3": 8, "E2": 8}))
        self.assertEqual(c2["table"], [[8, 0], [2, 6]])  # E2's PRE_STARTED starts count as existing-process starts
        p = stats.fisher_exact_greater(8, 0, 2, 6)
        self.assertEqual((c2["p_value"], c2["verdict"]), (round(p, 6), "supported"))
        self.assertEqual((c2["resumed_only"]["on"]["k"], c2["resumed_only"]["off"]["k"]), (8, 0))

    def test_the_permutation_test_over_endpoints(self):
        perm = self.numbers["C2"]["permutation"]
        # Each model has one E3 and one E2 endpoint: 2 x 2 = 4 assignments, enumerated exactly.
        self.assertEqual((perm["assignments"], perm["evaluated"], perm["exact"], perm["endpoints"]), (4, 4, True, 4))
        self.assertEqual((perm["observed_difference"], perm["p_value"]), (0.75, 0.25))

    def test_the_per_endpoint_rows_follow_the_order_rule(self):
        """[AD95] (arm, model, run start time), then the run id: E2 before E3 and krea before schnell,
        although the runs started E3 schnell, E3 krea, E2 schnell, E2 krea."""
        self.assertEqual([(e["arm"], e["model"]) for e in self.numbers["C2"]["per_endpoint"]],
                         [("E2", "krea"), ("E2", "schnell"), ("E3", "krea"), ("E3", "schnell")])
        self.assertEqual([r["run_id"] for r in self.numbers["labels"]["per_run"]],
                         ["e2-krea-test", "e2-schnell-test", "e3-krea-test", "e3-schnell-test"])

    def test_seven_starts_in_one_arm_make_c2_not_evaluable(self):
        with tempfile.TemporaryDirectory() as tmp:
            writers = c2_dataset(tmp)
            krea = writers["E3-krea"]
            krea_events = read_events(krea)
            last_start = max(e["job_seq"] for e in krea_events if e["type"] == "submit" and e["role"] == "start")
            flagged = next(e["episode"] for e in krea_events if e["type"] == "submit" and e["job_seq"] == last_start)
            for e in krea_events:
                if e["type"] == "gap" and e["episode"] == flagged:
                    e["clock_step_s"] = 12.0  # a backward clock step flags the episode [S15]
            write_events(krea, krea_events)
            c2 = analysis.summarize([w.dir for w in writers.values()], out_dir=Path(tmp) / "out", n_boot=200)["C2"]
            self.assertEqual((c2["evaluable"], c2["n_analysable"]["E3"], c2["excluded"]["E3"]["flagged_episodes"]), (False, 7, 1))
            self.assertEqual(c2["reason"], "each arm's 60 s cell needs at least 8 analysable starts: E3 has 7")
            self.assertEqual((c2["p_value"], c2["verdict"]), (None, "not evaluable"))
            self.assertTrue(c2["permutation"]["available"])  # descriptive, reported either way

    def test_tables(self):
        tables = (self.out / "tables.md").read_text()
        p = stats.fisher_exact_greater(8, 0, 2, 6)
        self.assertIn(f"p = {p:.4f} at alpha = 0.05: **supported**.", tables)
        self.assertIn("| e3-krea-test | E3 | krea | 4 | 4 | 4 |", tables)
        self.assertIn("| e2-krea-test | E2 | krea | 4 | 1 | 0 |", tables)


class GapBackstopTests(unittest.TestCase):
    """[M8] The idle gap of a start runs from the previous picked-up job's platform end; a start
    with no earlier picked-up job is a first start; flagged starts leave the gap cells and C2."""

    def test_a_late_submit_that_the_gap_event_missed_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE)
            w.late = {2: 7.5}  # the gap event still says within tolerance
            numbers = analysis.summarize([w.write().dir], out_dir=Path(tmp) / "out", n_boot=200)
            (flagged,) = numbers["gap_backstop"]["flagged"]
            self.assertEqual((flagged["episode"], flagged["target_s"]), (2, 60.0))
            self.assertAlmostEqual(flagged["idle_gap_s"], 67.5, delta=0.01)
            self.assertAlmostEqual(flagged["deviation_s"], 7.5, delta=0.01)
            self.assertEqual((numbers["regimes"]["excluded_gap_backstop"], numbers["C2"]["excluded"]["E2"]["gap_backstop"]), (1, 1))
            jobs = {j["job_seq"]: j for j in numbers["labels"]["jobs"] if j["role"] == "start"}
            self.assertEqual([(j["episode"], j["gap_flagged"]) for j in jobs.values()], [(0, False), (1, False), (2, True)])
            self.assertAlmostEqual(jobs[4]["idle_gap_s"], 60.0, delta=0.01)
            self.assertIn("| e2-schnell-test | 8 | 2 | 60 | 67.500 | 7.500 |", (Path(tmp) / "out" / "tables.md").read_text())

    def test_the_tolerance_comes_from_the_runs_globals(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE)
            w.late = {2: 7.5}
            w.start_extra = {"globals": {"gap_tolerance_s": 10.0, "bill_initializing": True, "prestage_s": 900.0}}
            numbers = analysis.summarize([w.write().dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual(numbers["gap_backstop"]["flagged"], [])
            self.assertEqual(numbers["gap_backstop"]["tolerance_s"], {"e2-schnell-test": 10.0})

    def test_a_start_with_no_earlier_picked_up_job_is_a_first_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE)
            w.plan = [(60.0, "CENSORED"), (60.0, "COLD_CACHED"), (60.0, "PRE_STARTED")]
            numbers = analysis.summarize([w.write().dir], out_dir=Path(tmp) / "out", n_boot=200)
            starts = [j for j in numbers["labels"]["jobs"] if j["role"] == "start"]
            self.assertEqual([(j["episode"], j["first_start_after_create"], j["first_start"]) for j in starts],
                             [(0, True, True), (1, False, True), (2, False, False)])
            self.assertIsNone(starts[1]["idle_gap_s"])
            gap = numbers["gap_backstop"]
            self.assertEqual((gap["first_starts"], gap["first_starts_no_earlier_pickup"], gap["flagged"]), (2, 1, []))
            self.assertEqual(numbers["regimes"]["excluded_first_start_after_create"], 2)
            self.assertEqual(numbers["C2"]["excluded"]["E2"]["first_start_after_create"], 2)

    def test_episodes_are_flagged_by_clock_steps_and_by_deviations_naming_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            run_end = events.pop()
            for e in events:
                if e["type"] == "gap" and e["episode"] == 1:
                    e["clock_step_s"] = 6.0
            events.append({"type": "deviation", "t_wall": run_end["t_wall"] - 1, "run_id": w.run_id, "seq": len(events),
                           "kind": "host_sleep", "detail": "slept 60 s", "episode": 2})
            events.append({"type": "deviation", "t_wall": run_end["t_wall"] - 1, "run_id": w.run_id, "seq": len(events),
                           "kind": "clock_step", "detail": "stepped 6 s"})  # no episode: flags nothing
            events.append(run_end)
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual(numbers["gap_backstop"]["flagged_episodes"], [{"run_id": w.run_id, "episodes": [1, 2]}])
            self.assertEqual(numbers["regimes"]["excluded_flagged_episodes"], 2)


class InputsTests(unittest.TestCase):
    """[M14, AD43, AD50] Each run is read before its first recovery_start, except the deviation counts,
    which count the deviation events of the whole file."""

    def test_events_after_recovery_start_are_ignored_except_deviation_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            events = [e for e in events if e["type"] != "run_end"]  # the run's process died before its wrap-up
            t = events[-1]["t_wall"] + 3600.0
            tail = [{"type": "recovery_start", "command": "teardown", "accept_vanished": False, "accept_identity": True,
                     "state_status": "running", "ledger_status": "running"},
                    {"type": "deviation", "kind": "account_mismatch", "detail": "the owner's reason"},
                    {"type": "workers", "endpoint_id": w.endpoint_id, "http_status": 200, "summary": {}, "phase": "drain",
                     "t_recv": t + 2, "status_unreliable": False, "workers": [row("other-worker-1", "RUNNING")]},
                    {"type": "stop", "reason": "spend_cap", "detail": "x (seen by teardown)"},
                    {"type": "deviation", "kind": "bill_waived", "detail": "the bill could not be read"},
                    {"type": "run_end", "status": "error"}]
            for i, e in enumerate(tail):
                events.append({"t_wall": t + i, "t_mono": 0.0, "run_id": w.run_id, "seq": len(events), **e})
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            run = numbers["inputs"]["runs"][0]
            self.assertEqual((run["end_status"], run["stop_reasons"], run["n_deviations"]), (None, [], 2))
            self.assertEqual(run["polls"]["total"], 30)  # the drain poll after the marker is not read
            self.assertEqual(numbers["deviations"]["per_run"][0]["counts"], {"account_mismatch": 1, "bill_waived": 1})
            self.assertEqual(numbers["exploratory"]["extra_listed_workers"][0]["distinct_workers"], 3)  # no other-worker-1
            self.assertIn("e2-schnell-test: the run ended without a run_end event; its numbers cover what ran", numbers["warnings"])


class CalibrationArmTests(unittest.TestCase):
    """[AD2, AD52, P1] E0 is left out of every section of numbers.json and not counted there; only the
    first E0 run's protocol_confirmatory_sha256 reaches it, so an export without E0 reproduces it."""

    def test_e0_runs_leave_no_trace_but_the_first_confirmatory_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            main = build_dataset(tmp)
            first = write_e0(raw, T_BASE - 50_000, suffix="a", confirmatory="d" * 64,
                             polls=[(5.0, [row("e0-worker-1", "INITIALIZING")])])
            later = write_e0(raw, T_BASE - 30_000, suffix="b", attempt=2, confirmatory="e" * 64,
                             stop={"reason": "no_scale_down", "detail": "a worker without a job"})
            with_e0 = analysis.summarize([*[w.dir for w in main.values()], first.dir, later.dir], out_dir=Path(tmp) / "a",
                                         n_boot=200)
            without = analysis.summarize([w.dir for w in main.values()], out_dir=Path(tmp) / "b", n_boot=200,
                                         first_e0_confirmatory_sha256="d" * 64)
            self.assertEqual(with_e0, without)
            self.assertEqual((Path(tmp) / "a" / "tables.md").read_text(), (Path(tmp) / "b" / "tables.md").read_text())
            pcs = with_e0["code"]["protocol_confirmatory_sha256"]
            self.assertEqual(pcs["first_e0"], "d" * 64)
            text = (Path(tmp) / "a" / "numbers.json").read_text()
            self.assertNotIn("e0-schnell", text)
            self.assertNotIn("e0-worker", text)
            # Every E2-E4 run differs from the first E0 run's Confirmatory subsection: each is a deviation.
            listed = [d for d in with_e0["deviations"]["listed"] if d["kind"] == "protocol_confirmatory_changed"]
            self.assertEqual(sorted(d["subject"] for d in listed), sorted(w.run_id for w in main.values()))

    def test_the_parameter_never_overrides_an_e0_run_in_the_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            e2 = RunWriter(raw, "E2", "schnell", T_BASE).write()
            e0 = write_e0(raw, T_BASE - 50_000)
            numbers = analysis.summarize([e2.dir, e0.dir], out_dir=Path(tmp) / "out", n_boot=200,
                                         first_e0_confirmatory_sha256="f" * 64)
            self.assertEqual(numbers["code"]["protocol_confirmatory_sha256"]["first_e0"], CONFIRMATORY_HASH)
            self.assertEqual([d for d in numbers["deviations"]["listed"] if d["kind"] == "protocol_confirmatory_changed"], [])

    def test_only_e0_runs_leave_nothing_to_analyse(self):
        with tempfile.TemporaryDirectory() as tmp:
            e0 = write_e0(Path(tmp) / "raw", T_BASE)
            with self.assertRaises(ValueError) as caught:
                analysis.summarize([e0.dir], out_dir=Path(tmp) / "out")
            self.assertNotIn("e0", str(caught.exception))  # no run id of the calibration arm
            self.assertIn("report --calibration", str(caught.exception))  # it says where those runs go
            self.assertFalse((Path(tmp) / "out").exists())  # nothing written


class AttemptTests(unittest.TestCase):
    """[M6, AD44, AD48, AD65, AD67] not_run, the attempts that count, the re-attempts not made and the
    owner's cannot-run statements, all from run_start and stop events."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        raw = Path(cls.tmp.name) / "raw"
        lost = {"reason": "error", "detail": "client.run raised: the /run answer was lost"}
        specs = [  # (arm, model, suffix, attempt, start offset, stop)
            ("E2", "schnell", "a1", 1, 0, {"reason": "unhealthy", "detail": "UNHEALTHY for 600 s"}),
            ("E2", "krea", "a1", 1, 1_000, lost),
            ("E2", "qwen", "a1", 1, 2_000, {"reason": "error", "detail": "the /run request was refused"}),
            ("E3", "schnell", "a1", 1, 3_000, {"reason": "create_unknown", "detail": "re-listed twice: nothing was created"}),
            ("E3", "krea", "a1", 1, 4_000, {"reason": "pickup_stall", "detail": "stall"}),
            ("E3", "krea", "a2", 2, 5_000, None),
            ("E4", "schnell", "a1", 1, 6_000, {"reason": "throttled", "detail": "429s for 600 s"}),
            ("E4", "schnell", "a2", 2, 7_000, {"reason": "marker", "detail": "M3", "markers": [
                {"marker_id": "M3", "reason": "hour_bucket_alarm", "run_id": "e3-krea-a1"}]}),
            ("E4", "krea", "a1", 1, 8_000, {"reason": "marker", "detail": "M4", "markers": [
                {"marker_id": "M4", "reason": "balance_drop", "run_id": "e4-krea-a1"}]}),
            ("E4", "hidream", "a1", 1, 9_000, {"reason": "fatal_failure", "detail": "refused"}),
        ]
        cls.writers = {}
        for arm, model, suffix, attempt, offset, stop in specs:
            if model not in A40_WARM:
                A40_WARM[model] = A40_WARM["schnell"]
            w = RunWriter(raw, arm, model, T_BASE + offset * 10, suffix=suffix, attempt=attempt)
            w.plan = [(60.0, "COLD_CACHED")]
            w.stop = stop
            cls.writers[w.run_id] = w
        cls.writers["e2-schnell-a1"].start_extra = {"cannot_run": [{"model": "hidream", "reason": "image defect, DEVIATIONS.md entry 3"}]}
        cls.writers["e3-schnell-a1"].start_extra = {"cannot_run": [{"model": "qwen", "reason": "does not fit the caps"},
                                                                   {"model": "krea", "reason": "registry outage"}]}
        e1 = RunWriter(raw, "E1", "schnell", T_BASE - 100_000)
        e1.start_extra = {"cannot_run": [{"model": "krea", "reason": "never on E1"}]}  # E1 statements are not listed
        dirs = [w.write().dir for w in cls.writers.values()] + [e1.write().dir]
        pairs = [("E0", "schnell"), ("E1", "schnell"), ("E2", "schnell"), ("E2", "krea"), ("E2", "hidream"), ("E4", "qwen")]
        cls.numbers = analysis.summarize(dirs, out_dir=Path(cls.tmp.name) / "out", n_boot=200, plan_pairs=pairs)
        cls.tables = (Path(cls.tmp.name) / "out" / "tables.md").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_not_run_lists_plan_pairs_without_a_run_start_and_never_e0(self):
        self.assertEqual(self.numbers["not_run"], [{"arm": "E2", "model": "hidream"}, {"arm": "E4", "model": "qwen"}])
        self.assertEqual(self.numbers["inputs"]["plan_pairs"], [["E1", "schnell"], ["E2", "hidream"], ["E2", "krea"],
                                                                ["E2", "schnell"], ["E4", "qwen"]])
        self.assertIn("| E2 | hidream |", self.tables)

    def test_a_marker_stop_caused_by_another_run_does_not_count(self):
        runs = {r["run_id"]: r for r in self.numbers["inputs"]["runs"]}
        self.assertEqual(runs["e4-schnell-a2"]["counts_toward_limit"], False)
        self.assertEqual(runs["e4-krea-a1"]["counts_toward_limit"], True)  # its marker names itself
        self.assertEqual((runs["e3-krea-a2"]["attempt"], runs["e3-krea-a2"]["counts_toward_limit"]), (2, True))
        self.assertTrue(analysis.counts_toward_limit("r", None))
        self.assertTrue(analysis.counts_toward_limit("r", {"reason": "marker", "markers": []}))
        self.assertTrue(analysis.counts_toward_limit("r", {"reason": "marker", "markers": [{"run_id": "other"}, {"run_id": None}]}))
        self.assertFalse(analysis.counts_toward_limit("r", {"reason": "marker", "markers": [{"run_id": "o1"}, {"run_id": "o2"}]}))

    def test_reattempts_not_made(self):
        rows = {(r["arm"], r["model"]): r for r in self.numbers["reattempts_not_made"]}
        # unhealthy is a listed cause since AD65; error only for a lost /run answer; create_unknown only
        # when nothing was created; a later marker stop that does not count leaves the re-attempt owed;
        # a marker stop naming its own run is a counted, listed cause.
        self.assertEqual(sorted(rows), [("E2", "krea"), ("E2", "schnell"), ("E3", "schnell"), ("E4", "krea"), ("E4", "schnell")])
        self.assertEqual({k: rows[("E2", "schnell")][k] for k in ("run_id", "attempt", "start_wall", "stop_reason", "stop_detail")},
                         {"run_id": "e2-schnell-a1", "attempt": 1, "start_wall": T_BASE, "stop_reason": "unhealthy",
                          "stop_detail": "UNHEALTHY for 600 s"})
        self.assertEqual(rows[("E4", "schnell")]["run_id"], "e4-schnell-a1")
        self.assertIn("| E2 | schnell | e2-schnell-a1 | 1 | 2025-12-12T00:40:00Z | unhealthy | UNHEALTHY for 600 s |", self.tables)

    def test_listed_causes(self):
        for stop, listed in (
            ({"reason": "unhealthy"}, True), ({"reason": "censored_twice"}, True), ({"reason": "spend_cap"}, True),
            ({"reason": "error", "detail": "x: the /run answer was lost"}, True), ({"reason": "error", "detail": "x"}, False),
            ({"reason": "create_unknown", "detail": "nothing was created."}, True),
            ({"reason": "create_unknown", "detail": "adopted"}, False), ({"reason": "fatal_failure"}, False),
            ({"reason": "no_scale_down"}, False), (None, False),
        ):
            self.assertEqual(analysis.listed_cause(stop), listed, stop)

    def test_cannot_run_statements_come_from_e2_e4_run_starts_in_time_order(self):
        self.assertEqual(self.numbers["cannot_run"], [
            {"run_id": "e2-schnell-a1", "arm": "E2", "model": "hidream", "reason": "image defect, DEVIATIONS.md entry 3"},
            {"run_id": "e3-schnell-a1", "arm": "E3", "model": "qwen", "reason": "does not fit the caps"},
            {"run_id": "e3-schnell-a1", "arm": "E3", "model": "krea", "reason": "registry outage"},
        ])
        self.assertIn("| e3-schnell-a1 | E3 | qwen | does not fit the caps |", self.tables)
        self.assertLess(self.tables.index("Re-attempts not made"), self.tables.index("does not fit the caps"))


class BillComponentTests(unittest.TestCase):
    """[L12] Non-GPU sums per run from its latest stored reads, in either form; reads of E0 runs and
    of runs not analysed are not counted."""

    def test_sums_over_the_latest_read_and_the_runs_over_the_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, bills = Path(tmp) / "raw", Path(tmp) / "bills"
            e2 = RunWriter(raw, "E2", "schnell", T_BASE).write()
            e3 = RunWriter(raw, "E3", "schnell", T_BASE + 20_000).write()
            e0 = write_e0(raw, T_BASE - 50_000)
            write_bill(bills, e2.run_id, e2.endpoint_id, T_BASE + 9_000, [bill_record(e2.endpoint_id, HOUR0, 0.01, disk=0.02)])
            write_bill(bills, e2.run_id, e2.endpoint_id, T_BASE + 90_000,
                       [bill_record(e2.endpoint_id, HOUR0, 0.012, cpu=0.001, disk=0.02, fee=0.0001)])
            write_bill(bills, e3.run_id, e3.endpoint_id, T_BASE + 90_000, [bill_record(e3.endpoint_id, HOUR0, 0.02)], public=True)
            write_bill(bills, e0.run_id, e0.endpoint_id, T_BASE + 9_000, [bill_record(e0.endpoint_id, HOUR0, 0.0)])
            broken = write_bill(bills, e3.run_id, e3.endpoint_id, T_BASE + 95_000, [bill_record(e3.endpoint_id, HOUR0, 9.0)])
            doc = json.loads(broken.read_text())
            doc["sha256"] = "0" * 64  # a hand edit: the text no longer matches its hash
            broken.write_text(json.dumps(doc))
            numbers = analysis.summarize([e2.dir, e3.dir, e0.dir], bills, out_dir=Path(tmp) / "out", n_boot=200)
            bc = numbers["bill_components"]
            rows = {r["run_id"]: r for r in bc["per_run"]}
            self.assertEqual({k: rows[e2.run_id][k] for k in ("reads", "gpu_usd", "cpu_usd", "disk_usd", "fee_usd", "non_gpu_usd")},
                             {"reads": 2, "gpu_usd": 0.012, "cpu_usd": 0.001, "disk_usd": 0.02, "fee_usd": 0.0001, "non_gpu_usd": 0.0211})
            self.assertEqual((rows[e3.run_id]["gpu_usd"], rows[e3.run_id]["non_gpu_usd"]), (0.02, 0.0))
            self.assertEqual(bc["over_warn"], [e2.run_id])
            self.assertEqual(numbers["inputs"]["bills"], {"given": True, "n_reads": 3, "n_unreadable": 1,
                                                          "first_read_wall": T_BASE + 9_000, "last_read_wall": T_BASE + 90_000})
            self.assertIn("bills: 1 stored bill read(s) could not be read; bill components may be incomplete", numbers["warnings"])
            tables = (Path(tmp) / "out" / "tables.md").read_text()
            self.assertIn(f"Runs whose non-GPU charges exceed 0.01 USD: {e2.run_id}.", tables)


def mismatched_read(bills_dir, writer, read_wall, gpu, *, place):
    """A stored read made while the account identity did not match [AD82], with charges far above the
    counted read's: 'folder' stores it as the driver does (<account>/identity_mismatch/<name>, marked
    identity_ok false), 'unmarked' in that folder without the mark, 'flag' in the account folder with
    the mark only."""
    path = write_bill(bills_dir, writer.run_id, writer.endpoint_id, read_wall,
                      [bill_record(writer.endpoint_id, HOUR0, gpu, cpu=0.3, disk=0.4, fee=0.1)],
                      name=f"{writer.run_id}-{int(read_wall)}-{place}")
    doc = json.loads(path.read_text())
    if place in ("folder", "flag"):
        doc[reconcile.IDENTITY_OK_KEY] = False
    if place in ("folder", "unmarked"):
        path.unlink()
        path = path.parent / reconcile.IDENTITY_MISMATCH_DIR / path.name
        path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


class BillStorageRuleTests(unittest.TestCase):
    """[AD82] The storage rule: analysis reads only <bills>/<account>/<read>.json and skips a read stored
    under identity_mismatch/ or marked "identity_ok": false, leaving no trace in numbers.json, tables.md
    or calibration.json. Such a read counts for nothing, and the public export leaves it out."""

    def test_reads_made_under_an_identity_mismatch_leave_no_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, bills = Path(tmp) / "raw", Path(tmp) / "bills"
            e2 = RunWriter(raw, "E2", "schnell", T_BASE).write()
            e1 = RunWriter(raw, "E1", "schnell", T_BASE + 40_000).write()
            for w in (e2, e1):
                write_bill(bills, w.run_id, w.endpoint_id, T_BASE + 90_000, [bill_record(w.endpoint_id, HOUR0, 0.01)])
            clean = analysis.summarize([e2.dir, e1.dir], bills, out_dir=Path(tmp) / "clean", n_boot=100)
            for w in (e2, e1):
                for k, place in enumerate(("folder", "unmarked", "flag")):
                    mismatched_read(bills, w, T_BASE + 95_000 + k, 7.0, place=place)
            # Files that are no stored read of an account: one in the bills folder itself, one two folders down.
            stray = write_bill(bills, e2.run_id, e2.endpoint_id, T_BASE + 99_000, [bill_record(e2.endpoint_id, HOUR0, 5.0)])
            stray.rename(bills / "stray.json")
            deep = write_bill(bills, e2.run_id, e2.endpoint_id, T_BASE + 99_500, [bill_record(e2.endpoint_id, HOUR0, 5.0)])
            (deep.parent / "archive").mkdir()
            deep.rename(deep.parent / "archive" / deep.name)
            mixed = analysis.summarize([e2.dir, e1.dir], bills, out_dir=Path(tmp) / "mixed", n_boot=100)
            self.assertEqual(mixed, clean)
            self.assertEqual((Path(tmp) / "mixed" / "tables.md").read_text(), (Path(tmp) / "clean" / "tables.md").read_text())
            self.assertEqual(clean["inputs"]["bills"], {"given": True, "n_reads": 1, "n_unreadable": 0,
                                                        "first_read_wall": T_BASE + 90_000, "last_read_wall": T_BASE + 90_000})
            self.assertEqual(clean["bill_components"]["per_run"][0]["gpu_usd"], 0.01)
            self.assertEqual(clean["pilot"]["calibration"][0]["billed_gpu_usd"], 0.01)

    def test_calibration_skips_them_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, bills = Path(tmp) / "raw", Path(tmp) / "bills"
            e0 = write_e0(raw, T_BASE)
            write_bill(bills, e0.run_id, e0.endpoint_id, T_BASE + 9_000, [bill_record(e0.endpoint_id, HOUR0, 0.0)])
            for k, place in enumerate(("folder", "unmarked", "flag")):
                mismatched_read(bills, e0, T_BASE + 95_000 + k, 0.5, place=place)
            summary = analysis.calibration_summary([e0.dir], bills, out_dir=Path(tmp) / "out")
            (run,) = summary["e0"]
            self.assertEqual((run["reads"], run["charge_appeared"], run["non_gpu_usd"]),
                             (1, False, {"cpuAmount": 0.0, "diskAmount": 0.0, "feeAmount": 0.0}))
            self.assertEqual([r["read_wall"] for r in run["lifecycle_windows"][0]["reads"]], [T_BASE + 9_000])
            self.assertEqual(summary["warnings"], [])

    def test_identity_ok_true_counts_and_any_other_value_is_unreadable(self):
        """Only the boolean false marks a mismatched read; a value that is neither true nor false cannot be
        placed, so the read is not counted and the bills warning names it."""
        for value, n_reads, unreadable in ((True, 2, 0), ("false", 1, 1), (0, 1, 1), (None, 1, 1)):
            with self.subTest(identity_ok=value), tempfile.TemporaryDirectory() as tmp:
                raw, bills = Path(tmp) / "raw", Path(tmp) / "bills"
                e2 = RunWriter(raw, "E2", "schnell", T_BASE).write()
                write_bill(bills, e2.run_id, e2.endpoint_id, T_BASE + 90_000, [bill_record(e2.endpoint_id, HOUR0, 0.01)])
                marked = write_bill(bills, e2.run_id, e2.endpoint_id, T_BASE + 95_000, [bill_record(e2.endpoint_id, HOUR0, 0.02)])
                marked.write_text(json.dumps({**json.loads(marked.read_text()), reconcile.IDENTITY_OK_KEY: value}))
                numbers = analysis.summarize([e2.dir], bills, out_dir=Path(tmp) / "out", n_boot=100)
                self.assertEqual((numbers["inputs"]["bills"]["n_reads"], numbers["inputs"]["bills"]["n_unreadable"]),
                                 (n_reads, unreadable))
                self.assertEqual(numbers["bill_components"]["per_run"][0]["gpu_usd"], 0.02 if value is True else 0.01)
                warned = "bills: 1 stored bill read(s) could not be read; bill components may be incomplete"
                self.assertEqual(warned in numbers["warnings"], bool(unreadable))

    def test_a_mismatch_folder_is_never_read_whichever_folder_is_given(self):
        """An account folder given as the bills folder puts <account>/identity_mismatch/<read> at the
        depth of a stored read; it is still skipped, as reconcile skips it."""
        with tempfile.TemporaryDirectory() as tmp:
            raw, bills = Path(tmp) / "raw", Path(tmp) / "bills"
            e2 = RunWriter(raw, "E2", "schnell", T_BASE).write()
            path = mismatched_read(bills, e2, T_BASE + 95_000, 7.0, place="unmarked")
            for folder in (bills, path.parent.parent, path.parent):  # the bills, account and mismatch folders
                with self.subTest(folder=folder.name):
                    numbers = analysis.summarize([e2.dir], folder, out_dir=Path(tmp) / "out", n_boot=100)
                    self.assertEqual((numbers["inputs"]["bills"]["n_reads"], numbers["inputs"]["bills"]["n_unreadable"]),
                                     (0, 0))


class DeviationTests(unittest.TestCase):
    """Deviation counts per run and kind over the whole file [AD43, AD50], `.torn` sidecars [L3] and
    shape novelty [A6]."""

    def test_counts_torn_sidecars_and_shape_novelty(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            events = read_events(w)
            run_end = events.pop()
            for kind, extra in (("shape_novelty", {"body_type": "worker_row", "field": "novelField"}),
                                ("shape_novelty", {"body_type": "worker_row", "field": "novelField"}),
                                ("status_unreliable", {}), ("marker_acked", {}), ("torn_tail", {})):
                events.append({"type": "deviation", "t_wall": run_end["t_wall"] - 1, "run_id": w.run_id, "seq": len(events),
                               "kind": kind, "detail": "x", **extra})
            events.append(run_end)
            write_events(w, events)
            fragment = base64.b64encode(b'{"type": "wor').decode()
            sidecar = "".join(json.dumps({"offset": n, "bytes": 13, "t_wall": T_BASE}) + "\n" + fragment + "\n" for n in (10, 20))
            (w.dir / "events.jsonl.torn").write_text(sidecar)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            (run,) = numbers["deviations"]["per_run"]
            self.assertEqual(run["counts"], {"marker_acked": 1, "shape_novelty": 2, "status_unreliable": 1, "torn_tail": 1})
            self.assertEqual((run["n"], run["torn_sidecars"], run["torn_fragments"]), (5, 1, 2))
            self.assertEqual(run["shape_novelty"], [{"body_type": "worker_row", "field": "novelField"}])
            self.assertEqual(numbers["deviations"]["by_kind"]["shape_novelty"], 2)
            self.assertEqual(numbers["deviations"]["torn_sidecars"], 1)
            self.assertIn("| e2-schnell-test | E2 | 5 | marker_acked 1, shape_novelty 2, status_unreliable 1, torn_tail 1 | 1 | 2 "
                          "| 0 | worker_row.novelField |", (Path(tmp) / "out" / "tables.md").read_text())

    def test_status_unreliable_polls_are_counted_per_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE)
            w.after_jobs = [[row("w-a", "RUNNING"), row("w-b", "RUNNING")], [row("w-c", "IDLE")]]
            w.write()
            events = read_events(w)
            next(e for e in events if e["type"] == "workers" and e["workers"] == [row("w-c", "IDLE")])["status_unreliable"] = True
            write_events(w, events)
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            # Two RUNNING rows exceed workers_max 1 [S3]; the other carries the driver's own flag.
            self.assertEqual(numbers["inputs"]["runs"][0]["polls"], {"total": 32, "usable": 30, "status_unreliable": 2, "failed": 0})
            self.assertEqual(numbers["deviations"]["per_run"][0]["status_unreliable_polls"], 2)


def tear(writer, fragments):
    """`fragments` moved fragments in the run's events sidecar, as jsonl.repair_tail writes them."""
    piece = base64.b64encode(b'{"type": "wor').decode()
    text = "".join(json.dumps({"offset": 10 * (n + 1), "bytes": 13, "t_wall": T_BASE}) + "\n" + piece + "\n" for n in range(fragments))
    (writer.dir / "events.jsonl.torn").write_text(text)


def export_copy(root, writers, torn, *, schema="s2zb.public.v3"):
    """The run directories laid out as a public export (<export>/runs/<run id>/events.jsonl beside
    manifest.json, no sidecar), the manifest's torn key holding `torn` ({run id: (sidecars,
    fragments)}). Returns the run directories as the driver passes them."""
    export = Path(root) / "public"
    for w in writers:
        (export / "runs" / w.run_id).mkdir(parents=True)
        shutil.copy(w.dir / "events.jsonl", export / "runs" / w.run_id / "events.jsonl")
    by_run = {run_id: {"sidecars": s, "fragments": f} for run_id, (s, f) in torn.items()}
    manifest = {"schema": schema, "runs": sorted(w.run_id for w in writers), "torn": {
        "sidecars": sum(s for s, _ in torn.values()), "fragments": sum(f for _, f in torn.values()), "by_run": by_run}}
    (export / "manifest.json").write_text(json.dumps(manifest))
    return [export / "runs" / w.run_id for w in writers]


class ExportTornCountsTests(unittest.TestCase):
    """[AD95] A public export holds no `.torn` sidecar; given one, analysis takes the torn counts of
    numbers.deviations and of the Pilot entries from the manifest's torn key, so they reproduce."""

    def writers(self, raw):
        e2 = RunWriter(raw, "E2", "schnell", T_BASE).write()
        e3 = RunWriter(raw, "E3", "schnell", T_BASE + 20_000).write()
        e1 = RunWriter(raw, "E1", "schnell", T_BASE + 40_000).write()
        tear(e2, 2)
        tear(e1, 1)
        return e2, e3, e1

    def test_the_export_reproduces_the_private_counts_from_its_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            writers = self.writers(Path(tmp) / "raw")
            private = analysis.summarize([w.dir for w in writers], out_dir=Path(tmp) / "private", n_boot=100)
            dirs = export_copy(tmp, writers, {"e2-schnell-test": (1, 2), "e3-schnell-test": (0, 0), "e1-schnell-test": (1, 1)})
            public = analysis.summarize(dirs, out_dir=Path(tmp) / "public-analysis", n_boot=100)
            self.assertEqual(public, private)
            self.assertEqual((Path(tmp) / "public-analysis" / "tables.md").read_text(), (Path(tmp) / "private" / "tables.md").read_text())
            per_run = {r["run_id"]: (r["torn_sidecars"], r["torn_fragments"]) for r in public["deviations"]["per_run"]}
            self.assertEqual(per_run, {"e2-schnell-test": (1, 2), "e3-schnell-test": (0, 0)})
            self.assertEqual(public["deviations"]["torn_sidecars"], 1)  # E2-E4 only: E1's sidecar is in its pilot entry
            self.assertEqual([r["torn_sidecars"] for r in public["pilot"]["runs"]], [1])
            calibration = analysis.calibration_summary(dirs, out_dir=Path(tmp) / "calibration")
            self.assertEqual([r["torn_sidecars"] for r in calibration["e1"]["runs"]], [1])

    def test_a_manifest_without_a_runs_counts_warns_and_counts_the_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            writers = self.writers(Path(tmp) / "raw")
            dirs = export_copy(tmp, writers, {"e3-schnell-test": (0, 0), "e1-schnell-test": (1, 1)})
            numbers = analysis.summarize(dirs, out_dir=Path(tmp) / "out", n_boot=100)
            self.assertIn("e2-schnell-test: the public export's manifest carries no torn counts for this run, so its .torn "
                          "sidecars are counted from the files, which an export does not hold", numbers["warnings"])
            self.assertEqual(numbers["deviations"]["torn_sidecars"], 0)
            manifest = Path(tmp) / "public" / "manifest.json"
            manifest.write_text(json.dumps({"schema": "s2zb.public.v3"}))  # an export without the torn key at all
            numbers = analysis.summarize(dirs, out_dir=Path(tmp) / "out", n_boot=100)
            self.assertEqual(sum("manifest carries no torn counts" in w for w in numbers["warnings"]), 2)

    def test_private_data_counts_the_sidecars_whatever_manifest_lies_beside_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            writers = self.writers(Path(tmp) / "raw")
            # A manifest.json beside the run folders that is not a public export's (another schema).
            (Path(tmp) / "manifest.json").write_text(json.dumps({"schema": "s2zb.public.v2", "torn": {"by_run": {}}}))
            numbers = analysis.summarize([w.dir for w in writers], out_dir=Path(tmp) / "out", n_boot=100)
            per_run = {r["run_id"]: (r["torn_sidecars"], r["torn_fragments"]) for r in numbers["deviations"]["per_run"]}
            self.assertEqual(per_run, {"e2-schnell-test": (1, 2), "e3-schnell-test": (0, 0)})
            self.assertEqual(numbers["warnings"], [])


class CodeTests(unittest.TestCase):
    """numbers.code [H3, AD1, AD2, AD25, AD49]: hashes at the freeze tag and at report time, the AD25
    files changed since the first freeze, every freeze, and the Confirmatory subsection hashes."""

    def freeze(self, commit, files, code="t1"):
        return {"tag": constants.PROTOCOL_TAG, "tag_commit": commit, "protocol_sha256": "p" * 64, "tag_code_sha256": code,
                "tag_code_files": dict(files)}

    def test_files_changed_since_the_first_freeze_and_between_freezes(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            later_files = dict(CODE_FILES, **{"s2zbench/stats.py": "9" * 64, "s2zbench/driver.py": "8" * 64})
            first = RunWriter(raw, "E2", "schnell", T_BASE)
            first.start_extra = {"freeze": self.freeze("a" * 40, CODE_FILES)}
            moved = RunWriter(raw, "E3", "schnell", T_BASE + 20_000)
            moved.start_extra = {"freeze": self.freeze("b" * 40, later_files, code="t2"), "protocol_confirmatory_sha256": "e" * 64}
            e0 = write_e0(raw, T_BASE - 50_000)
            now = {"sha256": "n" * 64, "files": dict(CODE_FILES, **{"s2zbench/labeller.py": "7" * 64}), "deviations_sha256": "v" * 64}
            numbers = analysis.summarize([first.write().dir, moved.write().dir, e0.dir], out_dir=Path(tmp) / "out", n_boot=200,
                                         code_now=now)
            code = numbers["code"]
            self.assertEqual(code["at_tag"], ["t1", "t2"])
            self.assertEqual((code["at_report"], code["deviations_sha256"]), ("n" * 64, "v" * 64))
            self.assertEqual(code["analysis_files_changed"], ["s2zbench/labeller.py", "s2zbench/stats.py"])  # driver.py is no analysis file
            self.assertEqual(code["freezes"], [["a" * 40, "p" * 64], ["b" * 40, "p" * 64]])
            self.assertEqual(code["protocol_confirmatory_sha256"], {"first_e0": CONFIRMATORY_HASH, "runs": {
                "e2-schnell-test": CONFIRMATORY_HASH, "e3-schnell-test": "e" * 64}})
            listed = {(d["kind"], d["subject"]): d["detail"] for d in numbers["deviations"]["listed"]}
            self.assertEqual(sorted(listed), [("analysis_file_changed", "s2zbench/labeller.py"),
                                              ("analysis_file_changed", "s2zbench/stats.py"), ("freezes", "E2-E4 run starts"),
                                              ("protocol_confirmatory_changed", "e3-schnell-test")])
            self.assertEqual(listed[("analysis_file_changed", "s2zbench/stats.py")],
                             f"the freeze of tag commit {'b' * 12} differs from the first freeze (tag commit {'a' * 12})")
            self.assertEqual(listed[("analysis_file_changed", "s2zbench/labeller.py")],
                             f"report time differs from the first freeze (tag commit {'a' * 12})")
            tables = (Path(tmp) / "out" / "tables.md").read_text()
            self.assertIn("Analysis files changed: s2zbench/labeller.py, s2zbench/stats.py.", tables)

    def test_one_freeze_and_no_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            dirs = []
            for k, model in enumerate(("schnell", "krea")):
                w = RunWriter(raw, "E2", model, T_BASE + 20_000 * k)
                w.start_extra = {"freeze": self.freeze("a" * 40, CODE_FILES)}
                dirs.append(w.write().dir)
            numbers = analysis.summarize(dirs, out_dir=Path(tmp) / "out", n_boot=200,
                                         code_now={"sha256": CODE_SHA, "files": CODE_FILES})
            code = numbers["code"]
            self.assertEqual((code["at_tag"], code["at_report"], code["analysis_files_changed"], code["deviations_sha256"]),
                             ("t1", CODE_SHA, [], None))
            self.assertEqual(code["freezes"], [["a" * 40, "p" * 64]])
            self.assertEqual(numbers["deviations"]["listed"], [])

    def test_pilot_only_data_compare_each_runs_code_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            e1 = RunWriter(Path(tmp) / "raw", "E1", "schnell", T_BASE).write()
            now = {"sha256": "n" * 64, "files": dict(CODE_FILES, **{"s2zbench/analysis.py": "6" * 64})}
            code = analysis.summarize([e1.dir], out_dir=Path(tmp) / "out", n_boot=200, code_now=now)["code"]
            self.assertEqual((code["at_tag"], code["freezes"], code["analysis_files_changed"]), (None, [], ["s2zbench/analysis.py"]))
            no_code = analysis.summarize([e1.dir], out_dir=Path(tmp) / "out2", n_boot=200)["code"]
            self.assertEqual((no_code["at_report"], no_code["analysis_files_changed"], no_code["deviations_sha256"]), (None, [], None))


class FingerprintTests(unittest.TestCase):
    """[A6] Response fingerprints per arm, and the keys present in one arm and missing in another."""

    def test_differences_between_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            e2 = RunWriter(raw, "E2", "schnell", T_BASE)
            e2.fingerprints["status"] = sorted([*FINGERPRINTS["status"], "novelField"])
            e3 = RunWriter(raw, "E3", "schnell", T_BASE + 20_000).write()
            e2.write()
            events = read_events(e3)
            run_end = events.pop()
            events.append({"type": "deviation", "t_wall": run_end["t_wall"] - 1, "run_id": e3.run_id, "seq": len(events),
                           "kind": "shape_novelty", "detail": "new key", "body_type": "billing_record", "field": "newAmount"})
            events.append(run_end)
            write_events(e3, events)
            fp = analysis.summarize([e2.dir, e3.dir], out_dir=Path(tmp) / "out", n_boot=200)["fingerprints"]
            self.assertEqual(fp["per_arm"]["E3"]["billing_record"], sorted([*constants.BILLING_RECORD_KEYS, "newAmount"]))
            self.assertEqual(fp["per_arm"]["E2"]["billing"], sorted(constants.BILLING_BODY_KEYS))
            self.assertEqual(fp["differences"], [
                {"body_type": "status", "key": "novelField", "present_in": ["E2"], "missing_in": ["E3"]},
                {"body_type": "billing_record", "key": "newAmount", "present_in": ["E3"], "missing_in": ["E2"]},
            ])


class DescriptiveTests(unittest.TestCase):
    """COLD_CACHED starts with initialising time [M3] and restored or cloned processes [HD2]."""

    def test_cold_cached_with_initialising_time_per_arm_and_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            initialising = {"evidence": {"waits": {"initializing_s": {"lo": 12.0, "mid": 20.0, "hi": 30.0}}}}
            with stub_labels({(w.run_id, 4): initialising}):
                numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual(numbers["descriptive"]["cold_cached_initializing"],
                             [{"arm": "E2", "gap_s": 60.0, "first_start": False, "cold_cached": 1, "with_initializing": 1}])

    def test_restored_or_cloned_first_jobs_leave_the_startup_components_ad155(self):
        """[AD155] A restored or cloned process's start-up record was copied from before its
        snapshot, so its components describe another start (its proc_start_to_pickup spans the
        time since the snapshot): RQ3 leaves it out and counts it, as it does failed first jobs."""
        with tempfile.TemporaryDirectory() as tmp:
            plain = RunWriter(Path(tmp) / "raw1", "E2", "schnell", T_BASE).write()
            base = analysis.summarize([plain.dir], out_dir=Path(tmp) / "out1", n_boot=200)
            firsts = sorted(e["job_seq"] for e in read_events(plain) if e["type"] == "job_done"
                            and e["output"]["job"]["jobs_served_before"] == 0 and e["output"]["startup"])
            marked = RunWriter(Path(tmp) / "raw2", "E2", "schnell", T_BASE)
            marked.mismatch = {firsts[0]: ["boot_id", "proc_start"]}
            numbers = analysis.summarize([marked.write().dir], out_dir=Path(tmp) / "out2", n_boot=200)
            (before,), (after,) = base["startup"], numbers["startup"]
            self.assertEqual(before["n_restored_excluded"], 0)
            self.assertEqual((after["n_starts"], after["n_restored_excluded"]), (before["n_starts"] - 1, 1))
            self.assertIn("1 restored or cloned first job(s) left out", (Path(tmp) / "out2" / "tables.md").read_text())

    def test_restored_or_cloned_processes_per_arm_and_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E3", "schnell", T_BASE)
            w.mismatch = {4: ["boot_id", "boot_clock"]}  # the RESUMED start of episode 1: a snapshot restore
            numbers = analysis.summarize([w.write().dir], out_dir=Path(tmp) / "out", n_boot=200)
            (e3,) = numbers["descriptive"]["restored_or_cloned"]
            self.assertEqual(e3, {"arm": "E3", "starts": 4, "starts_checked": 4, "starts_marked": 1, "jobs_marked": 1,
                                  "by_label": {"RESUMED": 1}, "names": {"boot_clock": 1, "boot_id": 1}})
            # The labeller's evidence carries the same value; when it is there it is used.
            with stub_labels({(w.run_id, 8): {"evidence": {"identity": {"pickup_identity_mismatch": ["pid"]}}}}):
                again = analysis.summarize([w.dir], out_dir=Path(tmp) / "out2", n_boot=200)
            self.assertEqual(again["descriptive"]["restored_or_cloned"][0]["starts_marked"], 2)


class ClusterKeyTests(unittest.TestCase):
    """P1: the public export re-keys gpu_uuid_hash and pseudonymises boot ids, and must still
    reproduce numbers.json, CIs included. A component's cluster CI must therefore depend on which
    samples share a cluster and on the sample order, never on the cluster ids themselves."""

    SAMPLES = [(4.1, "gpu-c"), (2.0, "gpu-a"), (7.5, "gpu-b"), (3.3, "gpu-c"), (9.0, "gpu-d"), (1.2, "gpu-a"),
               (6.4, "gpu-b"), (5.5, "gpu-d"), (8.8, "gpu-c"), (2.7, "gpu-a")]

    def test_renaming_the_clusters_keeps_every_figure(self):
        expected = analysis._component("model_load_s", self.SAMPLES, 500)
        self.assertEqual(expected["n_clusters"], 4)
        renamings = ({"gpu-a": "z", "gpu-b": "y", "gpu-c": "x", "gpu-d": "w"},
                     {"gpu-a": "m", "gpu-b": "a", "gpu-c": "q", "gpu-d": "b"},
                     {"gpu-a": "4f2c", "gpu-b": "07aa", "gpu-c": "c1d0", "gpu-d": "0b9e"})
        for names in renamings:
            renamed = [(value, names[key]) for value, key in self.SAMPLES]
            self.assertEqual(analysis._component("model_load_s", renamed, 500), expected, names)

    def test_the_clusters_reach_the_bootstrap_in_order_of_first_appearance(self):
        seen = {}
        with mock.patch.object(stats, "cluster_bootstrap_ci", side_effect=lambda clusters, **kw: seen.update(clusters) or (0.0, 1.0)):
            analysis._component("model_load_s", self.SAMPLES, 50)
        by_key = sorted(seen.items())
        self.assertEqual([values for _, values in by_key],
                         [[4.1, 3.3, 8.8], [2.0, 1.2, 2.7], [7.5, 6.4], [9.0, 5.5]])


# --- the pilot section and the calibration summary -------------------------------------------


def views(polls, workers_max=1):
    """analysis's classified polls from (t, rows or None[, status_unreliable]) tuples."""
    events = []
    for item in polls:
        t, rows = item[0], item[1]
        unreliable = item[2] if len(item) > 2 else False
        events.append({"type": "workers", "t_wall": t, "t_recv": t, "http_status": 200 if rows is not None else 503,
                       "workers": rows, "status_unreliable": unreliable})
    return analysis._polls_of(events, workers_max=workers_max, bill_initializing=True, lag_s=constants.UPTIME_LAG_S)


class PilotHelperTests(unittest.TestCase):
    """The pilot calibration lists over hand-made polls [AD37, AD38, AD55, AD78]."""

    def test_throttled_rows_whose_clock_advanced_while_throttled(self):
        t0 = T_BASE
        polls = views([
            (t0, [row("w1", "THROTTLED", started=t0 - 100, uptime=90)]),
            (t0 + 20, [row("w1", "THROTTLED")]),  # no clock: still in the stretch, not compared
            (t0 + 25, None),  # a failed poll neither breaks nor extends the stretch
            (t0 + 30, [row("w1", "RUNNING"), row("w1", "RUNNING")], True),  # status-unreliable: skipped too
            (t0 + 45, [row("w1", "THROTTLED", started=t0 - 100, uptime=140)]),
            (t0 + 50, [row("w1", "IDLE", started=t0 - 100, uptime=140)]),  # ends the stretch
            (t0 + 60, [row("w1", "THROTTLED", started=t0 - 100, uptime=150)]),
            (t0 + 90, [row("w1", "THROTTLED", started=t0 - 100, uptime=180)]),  # 30 s apart: shorter than 40 s
            (t0 + 100, [row("w2", "THROTTLED", started=t0 - 10, uptime=5)]),
            (t0 + 160, [row("w2", "THROTTLED", started=t0 - 10, uptime=5)]),  # 60 s apart but frozen: no advance
        ])
        self.assertEqual(analysis._throttled_advancing("r", polls),
                         [{"run_id": "r", "worker_id": "w1", "first_t": t0, "last_t": t0 + 45, "advance_s": 50.0}])

    def test_rows_seen_initializing_with_a_started_at(self):
        t0 = T_BASE
        polls = views([
            (t0, [row("parked", "IDLE"), row("pull", "INITIALIZING", started=t0 - 5)]),
            (t0 + 10, [row("parked", "INITIALIZING", started=t0), row("pull", "INITIALIZING", started=t0 - 5),
                       row("bare", "INITIALIZING")]),
            (t0 + 20, None),
            (t0 + 30, [row("parked", "THROTTLED"), row("pull", "INITIALIZING", started=t0 - 5)], False),
            (t0 + 40, [row("parked", "INITIALIZING", started=t0), row("pull", "RUNNING", started=t0 + 35, uptime=5)]),
            (t0 + 50, [row("parked", "INITIALIZING", started=t0)]),
            (t0 + 60, [row("pull", "INITIALIZING", started=t0 - 5), row("pull", "INITIALIZING", started=t0 - 5),
                       row("parked", "IDLE"), row("x", "RUNNING")], True),
        ])
        rows = analysis._initializing_started("r", polls)
        self.assertEqual(rows, [
            {"run_id": "r", "worker_id": "pull", "first_t": t0, "last_t": t0 + 40, "statuses": ["INITIALIZING", "RUNNING"],
             "longest_stretch": {"first_t": t0, "last_t": t0 + 30, "polls": 3}},
            {"run_id": "r", "worker_id": "parked", "first_t": t0, "last_t": t0 + 50,
             "statuses": ["IDLE", "INITIALIZING", "THROTTLED"], "longest_stretch": {"first_t": t0 + 40, "last_t": t0 + 50, "polls": 2}},
        ])  # "bare" has no startedAt: never a candidate [AD9]

    def test_refresh_periods_and_uptime_lags(self):
        t0 = T_BASE
        started = t0 - 60
        polls = views([
            (t0, [row("w", "RUNNING", started=started, uptime=50)]),
            (t0 + 5, [row("w", "RUNNING", started=started, uptime=60)]),  # change
            (t0 + 10, [row("w", "RUNNING", started=started, uptime=60)]),
            (t0 + 15, None),
            (t0 + 35, [row("w", "RUNNING", started=started, uptime=90)]),  # change: 30 s after the last
            (t0 + 200, [row("w", "RUNNING", started=started, uptime=230)]),  # after 165 s unobserved: a new chain
            (t0 + 230, [row("w", "RUNNING", started=started, uptime=260)]),  # change: no period across the break
            (t0 + 260, [row("w", "RUNNING", started=started, uptime=290)]),  # change: 30 s
            (t0 + 265, [row("w", "RUNNING", started=t0 + 260, uptime=0)]),  # a new container: restart
            (t0 + 300, [row("w", "IDLE", started=t0 + 260, uptime=30)]),
        ])
        self.assertEqual(analysis._refresh_periods(polls), [30.0, 30.0])
        self.assertEqual(analysis._refresh_periods(polls, {"other"}), [])
        lags = analysis._uptime_lags(polls, {"w"})
        self.assertEqual(lags, [10.0, 5.0, 10.0, 5.0, 30.0, 30.0, 30.0, 5.0])  # RUNNING rows only, t_recv - container time
        self.assertEqual(analysis._spread(lags), {"n": 8, "median_s": 10.0, "max_s": 30.0})
        # [AD160] A resumed container's clock lies ahead of the poll: it has no age.
        resumed = views([(t0, [row("w", "RUNNING", started=t0 - 2, uptime=105)]),
                         (t0 + 20, [row("w", "RUNNING", started=t0 - 2, uptime=10)])])
        self.assertEqual(analysis._uptime_lags(resumed, {"w"}), [12.0])
        self.assertIsNone(analysis._spread([]))


class ClockLostTests(unittest.TestCase):
    """[AD88] clock_lost over hand-made polls: one entry per worker id that a usable poll lists without a
    container clock after an earlier usable poll of the run listed it with one, built like
    throttled_advancing (failed and status-unreliable polls skipped)."""

    def test_the_first_usable_poll_without_the_clock_after_one_with_it(self):
        t0 = T_BASE
        polls = views([
            (t0, [row("w1", "RUNNING", started=t0 - 60, uptime=55), row("w2", "IDLE")]),
            (t0 + 10, [row("w1", "RUNNING", started=t0 - 60, uptime=65), row("w2", "IDLE", started=t0 - 5)]),  # w2: no uptime
            (t0 + 15, None),  # a failed poll is skipped
            (t0 + 18, [row("w1", "RUNNING"), row("w3", "RUNNING", started=t0 - 30, uptime=40)], True),  # status-unreliable
            (t0 + 20, [row("w2", "IDLE"), row("w3", "IDLE")]),  # w1 unlisted; w3's only clock was at a skipped poll
            (t0 + 30, [row("w1", "IDLE", started=t0 - 60), row("w2", "IDLE")]),  # a startedAt alone is no clock
            (t0 + 40, [row("w1", "RUNNING", started=t0 - 60, uptime=95)]),  # the clock is back, same startedAt
            (t0 + 50, [row("w1", "THROTTLED")]),  # [AD144] a second loss is a second entry
        ])
        self.assertEqual(analysis._clock_lost("r", polls), [
            {"run_id": "r", "worker_id": "w1", "last_clock_t": t0 + 10, "last_clock_status": "RUNNING",
             "first_no_clock_t": t0 + 30, "status": "IDLE", "clock_back_t": t0 + 40, "clock_back_same_started_at": True,
             "kind": "unclear"},  # no poll 40 s before t0 + 10 to show the clock advancing, and not frozen
            {"run_id": "r", "worker_id": "w1", "last_clock_t": t0 + 40, "last_clock_status": "RUNNING",
             "first_no_clock_t": t0 + 50, "status": "THROTTLED", "clock_back_t": None,
             "clock_back_same_started_at": None, "kind": "lost_while_live"}])  # advancing against t0

    def test_every_loss_is_listed_with_its_kind_ad144(self):
        """[AD144] One worker id loses its clock twice: the routine stop (listed THROTTLED, then without a
        clock), and later, on a new container, while listed IDLE with an advancing clock (a kept-alive
        worker, the case step 2 of the window decisions would misread). Both are listed; only the second
        is lost_while_live. Its clock comes back on the same container (same startedAt); after the stop
        it came back on a new one. A clock frozen past the lag before it goes null is the stop pattern
        whatever the status; a lone clocked poll shows neither pattern (unclear)."""
        t0 = T_BASE
        a, b, c = "worker-a", "worker-b", "worker-c"
        polls = views([
            (t0, [row(a, "RUNNING", started=t0 - 60, uptime=58), row(b, "IDLE", started=t0 - 200, uptime=100)]),
            (t0 + 30, [row(a, "THROTTLED", started=t0 - 60, uptime=70), row(b, "IDLE")]),  # b: frozen 130 s > lag
            (t0 + 60, [row(a, "THROTTLED")]),  # a's first loss: the stop pattern
            (t0 + 200, [row(a, "RUNNING", started=t0 + 190, uptime=9)]),  # a new container: another startedAt
            (t0 + 250, [row(a, "IDLE", started=t0 + 190, uptime=59), row(c, "RUNNING", started=t0 + 240, uptime=9)]),
            (t0 + 280, [row(a, "IDLE"), row(c, "RUNNING")]),  # a: lost while live; c: one clocked poll only
            (t0 + 310, [row(a, "RUNNING", started=t0 + 190, uptime=119)]),  # the same container kept running
        ])
        lost = analysis._clock_lost("r", polls)
        self.assertEqual([(e["worker_id"], e["first_no_clock_t"] - t0, e["kind"]) for e in lost],
                         [(b, 30, "stop_pattern"), (a, 60, "stop_pattern"), (a, 280, "lost_while_live"), (c, 280, "unclear")])
        first, second = lost[1], lost[2]
        self.assertEqual((first["last_clock_status"], first["clock_back_t"], first["clock_back_same_started_at"]),
                         ("THROTTLED", t0 + 200, False))
        self.assertEqual((second["last_clock_t"], second["last_clock_status"], second["status"], second["clock_back_t"],
                          second["clock_back_same_started_at"]), (t0 + 250, "IDLE", "IDLE", t0 + 310, True))
        self.assertEqual((lost[0]["last_clock_status"], lost[3]["clock_back_t"]), ("IDLE", None))
        text = "\n".join(analysis._md_clock_lost(lost))
        self.assertIn("**Pilot finding** for step 2 of the window decisions (PROTOCOL 3.6)", text)
        quiet = "\n".join(analysis._md_clock_lost([e for e in lost if e["kind"] != "lost_while_live"]))
        self.assertNotIn("Pilot finding", quiet)
        self.assertIn("no lost_while_live entry, so no pilot finding", quiet)

    def test_the_status_is_workerstates_reading_and_a_row_never_clocked_is_no_entry(self):
        t0 = T_BASE
        (entry,) = analysis._clock_lost("r", views([(t0, [row("w1", "RUNNING", started=t0 - 60, uptime=55)]),
                                                     (t0 + 10, [row("w1", None)])]))
        self.assertEqual((entry["last_clock_t"], entry["first_no_clock_t"], entry["status"]), (t0, t0 + 10, None))
        (entry,) = analysis._clock_lost("r", views([(t0, [row("w1", "RUNNING", started=t0 - 60, uptime=55)]),
                                                     (t0 + 10, [row("w1", " throttled ")])]))
        self.assertEqual(entry["status"], "THROTTLED")  # workerstate.status_of, the one reading of a status
        parked = views([(t0, [row("p1", "IDLE", started=t0 - 9)]), (t0 + 10, [row("p1", "THROTTLED")])])
        self.assertEqual(analysis._clock_lost("r", parked), [])

    def test_ties_go_by_first_appearance_in_the_polls_never_by_id(self):
        """[AD95] Two THROTTLED rows whose clocks advance over the same polls, and the same two losing their
        clocks at one poll, are listed by first appearance in the run's polls: the export's pseudonyms keep
        that order but may sort the other way round, as the ids here do."""
        t0 = T_BASE
        first, second = "zz-worker-first", "aa-worker-second"

        def throttled(uptime):
            return [row(first, "THROTTLED", started=t0 - 100, uptime=uptime), row(second, "THROTTLED", started=t0 - 200, uptime=uptime + 100)]

        polls = views([
            (t0, [row(first, "IDLE")]),
            (t0 + 5, throttled(100)), (t0 + 35, throttled(130)), (t0 + 65, throttled(160)),
            (t0 + 95, [row(second, "THROTTLED"), row(first, "THROTTLED")]),  # both lose their clocks here
            (t0 + 125, [row(first, "IDLE"), row(second, "IDLE")]),
        ])
        advancing = analysis._throttled_advancing("r", polls)
        self.assertEqual([(e["worker_id"], e["first_t"]) for e in advancing], [(first, t0 + 5), (second, t0 + 5)])
        lost = analysis._clock_lost("r", polls)
        self.assertEqual([(e["worker_id"], e["first_no_clock_t"]) for e in lost], [(first, t0 + 95), (second, t0 + 95)])


class LongestStretchTests(unittest.TestCase):
    """[AD92] longest_stretch is the stretch with the largest time span (AD41's quantity,
    InitializingStretch.span_s); ties go to the most polls, then to the earliest."""

    @staticmethod
    def stretch(first_t, last_t, polls, first_index):
        return workerstate.InitializingStretch("w", first_t, last_t, polls, first_index, first_index + polls - 1)

    def test_the_largest_span_wins_over_more_polls(self):
        many = self.stretch(T_BASE, T_BASE + 30.0, 4, 0)
        longest = self.stretch(T_BASE + 100.0, T_BASE + 140.0, 2, 10)
        self.assertIs(analysis._longest_stretch([many, longest]), longest)

    def test_equal_spans_go_to_the_most_polls_then_to_the_earliest(self):
        fewer = self.stretch(T_BASE, T_BASE + 40.0, 2, 0)
        earliest = self.stretch(T_BASE + 100.0, T_BASE + 140.0, 3, 10)
        later = self.stretch(T_BASE + 200.0, T_BASE + 240.0, 3, 20)
        for given in ([fewer, earliest, later], [later, earliest, fewer]):
            self.assertIs(analysis._longest_stretch(given), earliest)

    def test_float_noise_in_the_epoch_times_decides_no_tie(self):
        """Two stretches of 40.039 s by their millisecond times, whose float spans differ by 2.4e-7 s."""
        more_polls = self.stretch(1765500000.91, 1765500040.949, 3, 0)
        noisy = self.stretch(1765500100.819, 1765500140.858, 2, 10)
        self.assertGreater(noisy.span_s, more_polls.span_s)  # the noise the rule must ignore
        self.assertIs(analysis._longest_stretch([noisy, more_polls]), more_polls)

    def test_the_initializing_started_list_reports_the_largest_span(self):
        t0 = T_BASE
        polls = views([
            (t0, [row("w", "INITIALIZING", started=t0)]),
            (t0 + 10, [row("w", "INITIALIZING", started=t0)]),
            (t0 + 20, [row("w", "INITIALIZING", started=t0)]),  # 3 polls over 20 s
            (t0 + 30, [row("w", "IDLE")]),
            (t0 + 40, [row("w", "INITIALIZING", started=t0 + 40)]),
            (t0 + 90, [row("w", "INITIALIZING", started=t0 + 40)]),  # 2 polls over 50 s: the largest span
            (t0 + 100, [row("w", "IDLE")]),
            (t0 + 110, [row("w", "INITIALIZING", started=t0 + 110)]),
            (t0 + 160, [row("w", "INITIALIZING", started=t0 + 110)]),  # 50 s and 2 polls again, but later
        ])
        (entry,) = analysis._initializing_started("r", polls)
        self.assertEqual(entry["longest_stretch"], {"first_t": t0 + 40, "last_t": t0 + 90, "polls": 2})


class PilotTests(unittest.TestCase):
    """[ST2, AD3, AD18, AD36-AD38, AD48, AD78] E1 appears only in the pilot section, with every run that
    started, its status table, window decisions, calibration values and pilot lists."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        raw, cls.bills = root / "raw", root / "bills"
        cls.main = RunWriter(raw, "E2", "schnell", T_BASE + 200_000).write()
        first = RunWriter(raw, "E1", "schnell", T_BASE, clock=True)
        first.stop = {"reason": "pickup_stall", "detail": "not picked up"}
        t = T_BASE + 5_000
        first.after_jobs = [  # 30 s apart
            [row("e1-parked-1", "THROTTLED", started=t - 100, uptime=90)],
            [row("e1-parked-1", "THROTTLED")],  # no clock: in the stretch, not compared
            [row("e1-parked-1", "THROTTLED", started=t - 100, uptime=150)],  # 60 s later, advanced 60 s while THROTTLED
            [row("e1-parked-1", "INITIALIZING", started=t)],
        ]
        cls.first = first.write()
        cls.second = RunWriter(raw, "E1", "schnell", T_BASE + 100_000, suffix="again", attempt=2).write()
        skipped = RunWriter(raw, "E1", "schnell", T_BASE + 150_000, suffix="skipped", attempt=3).write()
        events = read_events(skipped)
        for e in events:
            if e["type"] == "run_start":
                del e["settings"]["idle_timeout_s"]
            if e["type"] == "endpoint_created":
                del e["response"]["workers"]["idleTimeout"]
            if e["type"] == "endpoint_verified":
                del e["workers"]["idleTimeout"]
        write_events(skipped, events)
        write_bill(cls.bills, cls.first.run_id, cls.first.endpoint_id, T_BASE + 90_000,
                   [bill_record(cls.first.endpoint_id, HOUR0, 0.06)])
        decisions = [{"t_recv": T_BASE + 300.0, "decision": "scaled_down", "status": "THROTTLED", "clock_age_s": 28.0,
                      "ct_minus_e_s": 2.0, "late_stop_s": None},
                     {"t_recv": T_BASE + 301.0, "decision": None, "status": "RUNNING", "clock_age_s": 3.0,
                      "ct_minus_e_s": 40.0, "late_stop_s": None}]
        gap_polls = {"n": 2, "kept_alive": 0, "scaled_down": 1, "neither": 1, "before_submit": 0, "unreliable": 0, "note": None,
                     "due_stop_wall": T_BASE + 290.0, "late_stop_s": None, "decisions": decisions}
        with stub_labels({(cls.first.run_id, 4): {"evidence": {"gap_polls": gap_polls}}}):
            cls.numbers = analysis.summarize([cls.main.dir, cls.first.dir, cls.second.dir, skipped.dir], cls.bills,
                                             out_dir=root / "out", n_boot=200)
        cls.pilot = cls.numbers["pilot"]
        cls.tables = (root / "out" / "tables.md").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e1_appears_only_in_the_pilot_section(self):
        n = self.numbers
        self.assertEqual([r["run_id"] for r in n["inputs"]["runs"]], [self.main.run_id])
        self.assertEqual({r["run_id"] for r in n["labels"]["per_run"]}, {self.main.run_id})
        self.assertEqual({a for w in n["warm"] for a in w["arms"]}, {"E2"})
        self.assertEqual({r["arm"] for r in n["regimes"]["pooled"]}, {"E2"})
        self.assertEqual({r["arm"] for r in n["capacity"]["per_arm"]}, {"E2"})
        self.assertEqual([r["run_id"] for r in n["deviations"]["per_run"]], [self.main.run_id])
        self.assertEqual(sorted(n["fingerprints"]["per_arm"]), ["E2"])
        self.assertEqual([r["run_id"] for r in n["bill_components"]["per_run"]], [self.main.run_id])
        self.assertEqual(n["warnings"], [])  # the stopped E1 run's warning belongs to its pilot entry
        main_text = json.dumps({k: v for k, v in n.items() if k not in ("pilot", "code")})
        self.assertNotIn("e1-schnell", main_text)

    def test_every_e1_run_that_started_is_listed(self):
        runs = self.pilot["runs"]
        self.assertEqual([(r["run_id"], r["attempt"], r["analysed"]) for r in runs],
                         [("e1-schnell-test", 1, True), ("e1-schnell-again", 2, True), ("e1-schnell-skipped", 3, False)])
        first = runs[0]
        self.assertEqual((first["start_wall"], first["end_status"], first["stop_reason"], first["stop_detail"], first["n_jobs"]),
                         (T_BASE, "stopped", "pickup_stall", "not picked up", 12))
        self.assertEqual(first["warnings"], ["e1-schnell-test: the run ended stopped (pickup_stall); its numbers cover what ran"])
        self.assertTrue(runs[2]["skip_reason"].startswith("no usable idle timeout in run e1-schnell-skipped"))

    def test_window_decisions_are_copied_from_the_labellers_evidence(self):
        windows = [w for w in self.pilot["windows"] if w["run_id"] == "e1-schnell-test"]
        (window,) = windows
        self.assertEqual((window["job_seq"], window["episode"], window["role"], window["label"]), (4, 1, "start", "RESUMED"))
        self.assertEqual(window["due_stop_wall"], T_BASE + 290.0)
        self.assertEqual(window["decisions"][0], {"t_recv": T_BASE + 300.0, "decision": "scaled_down", "status": "THROTTLED",
                                                  "clock_age_s": 28.0, "ct_minus_e_s": 2.0, "late_stop_s": None})
        self.assertEqual(window["polls"]["scaled_down"], 1)
        self.assertIn("| 10.0 | scaled_down | THROTTLED | 28.0 | 2.0 | n/a |", self.tables)

    def test_the_status_table_follows_each_start_from_submit_to_pickup(self):
        entries = [s for s in self.pilot["status_table"] if s["run_id"] == "e1-schnell-test"]
        self.assertEqual([(s["kind"], s["episode"], s["label"]) for s in entries],
                         [("start", 0, "COLD_PULL"), ("start", 1, "RESUMED"), ("start", 2, "COLD_CACHED"),
                          ("after_last_job", 2, "WARM")])
        starts = entries[:3]
        pull = starts[0]["polls"]
        self.assertEqual({p["phase"] for p in pull}, {"submit_to_process_start", "process_start_to_pickup"})
        before = [p for p in pull if p["phase"] == "submit_to_process_start"]
        self.assertEqual({(p["status"], p["started_at"], p["worker"]) for p in before}, {("INITIALIZING", True, "serving worker")})
        resumed = starts[1]["polls"]
        self.assertEqual((resumed[0]["phase"], resumed[0]["worker"], resumed[0]["status"]),
                         ("first_after_idle_timeout", "previous job's worker", "THROTTLED"))
        self.assertEqual(resumed[1]["phase"], "process_start_to_pickup")  # its process started before the submit
        # Every idle timeout that ran its course is shown, the last job's too: here the first poll after
        # it is one the test added after the jobs (the parked row's), which does not list the worker.
        (last,) = entries[3]["polls"]
        self.assertEqual((last["phase"], last["poll_phase"], last["listed"], last["rows_listed"]),
                         ("first_after_idle_timeout", "run", False, 1))
        self.assertIn("first_after_idle_timeout", self.tables)
        self.assertIn("(episode 2, after the run's last job): WARM", self.tables)

    def test_calibration_values(self):
        calibration = {c["run_id"]: c for c in self.pilot["calibration"]}
        first = calibration["e1-schnell-test"]
        self.assertEqual(first["first_start"], {"job_seq": 0, "label": "COLD_PULL", "pulled": True})
        self.assertEqual((first["observed_usd"], first["billed_gpu_usd"], first["billed_minus_observed_usd"]), (0.05, 0.06, 0.01))
        lag = first["uptime_lag_s"]
        self.assertTrue(lag["n"] > 0 and 0.0 <= lag["median_s"] < REFRESH_S and lag["max_s"] < REFRESH_S, lag)
        self.assertEqual(first["refresh_period_s"]["median_s"], REFRESH_S)
        second = calibration["e1-schnell-again"]  # no clock on its rows, no bill read
        self.assertEqual((second["uptime_lag_s"], second["refresh_period_s"], second["billed_gpu_usd"]), (None, None, None))

    def test_throttled_rows_whose_clock_advanced_are_a_pilot_finding(self):
        rows = self.pilot["throttled_advancing"]
        self.assertEqual([(r["run_id"], r["advance_s"], r["last_t"] - r["first_t"]) for r in rows], [("e1-schnell-test", 60.0, 60.0)])
        self.assertTrue(rows[0]["worker_id"].startswith("worker:"))  # raw worker ids are scrubbed
        self.assertIn("**Pilot finding**: rows listed THROTTLED whose container clock advanced", self.tables)

    def test_rows_seen_initializing_with_a_started_at(self):
        rows = [r for r in self.pilot["initializing_started"] if r["run_id"] == "e1-schnell-test"]
        # The pulling serving worker and the parked row that rotated into INITIALIZING with a startedAt.
        self.assertEqual(len(rows), 2)
        pull = rows[0]
        # Its process scaled down after episode 0 (THROTTLED at the gap poll) and resumed for episode 1.
        self.assertEqual((pull["statuses"], pull["longest_stretch"]["polls"]), (["INITIALIZING", "RUNNING", "THROTTLED"], 15))
        self.assertEqual(rows[1]["statuses"], ["INITIALIZING", "THROTTLED"])
        self.assertIn("Rows seen INITIALIZING with a startedAt (pre-staging rows are expected", self.tables)

    def test_worker_ids_that_lost_their_container_clock_are_listed_and_a_stop_is_no_pilot_finding(self):
        """[AD88, AD144] The parked row listed THROTTLED with a clock, then without one at the next poll,
        30 s later: listed, as the stop pattern, so it is no pilot finding. Its clock comes back (same
        startedAt) and goes again, a second entry of the same kind. The serving workers keep their
        clocks once they have one."""
        lost, again = self.pilot["clock_lost"]
        self.assertEqual((lost["run_id"], lost["status"], lost["last_clock_status"], lost["kind"]),
                         ("e1-schnell-test", "THROTTLED", "THROTTLED", "stop_pattern"))
        self.assertAlmostEqual(lost["first_no_clock_t"] - lost["last_clock_t"], 30.0, places=6)
        self.assertEqual((lost["clock_back_same_started_at"], again["worker_id"], again["kind"]),
                         (True, lost["worker_id"], "stop_pattern"))
        self.assertAlmostEqual(again["last_clock_t"] - lost["clock_back_t"], 0.0, places=6)
        parked = next(r for r in self.pilot["throttled_advancing"] if r["run_id"] == "e1-schnell-test")
        self.assertEqual((lost["worker_id"], lost["last_clock_t"]), (parked["worker_id"], parked["first_t"]))  # scrubbed alike
        self.assertTrue(lost["worker_id"].startswith("worker:"))
        self.assertIn("Worker ids that lost their container clock, every loss (no lost_while_live entry, so no pilot "
                      "finding for step 2 of the window decisions;", self.tables)
        self.assertNotIn("**Pilot finding** for step 2", self.tables)
        self.assertIn(f"| e1-schnell-test | {lost['worker_id']} | {analysis._when(lost['last_clock_t'])} | THROTTLED | "
                      f"{analysis._when(lost['first_no_clock_t'])} | THROTTLED | {analysis._when(lost['clock_back_t'])} | yes "
                      "| stop_pattern |", self.tables)

    def test_warm_times_are_marked_as_pilot_values(self):
        warm = self.pilot["warm"]
        self.assertTrue(warm["pilot"])
        self.assertEqual([(r["model"], r["n"], r["arms"]) for r in warm["rows"]], [("schnell", 18, ["E1"])])

    def test_tables_render_the_same_from_numbers_json(self):
        written = json.loads((Path(self.tmp.name) / "out" / "numbers.json").read_text())
        self.assertEqual(analysis.render_tables(written), self.tables)
        self.assertNotIn(self.first.endpoint_id, self.tables)

    def test_only_pilot_runs_still_make_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            numbers = analysis.summarize([self.second.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual((numbers["inputs"]["runs"], numbers["warm"], numbers["C2"]["evaluable"]), ([], [], False))
            self.assertEqual([r["run_id"] for r in numbers["pilot"]["runs"]], ["e1-schnell-again"])
            self.assertIn("No E2-E4 run (E1 runs are in the Pilot section).", (Path(tmp) / "out" / "tables.md").read_text())


class CalibrationSummaryTests(unittest.TestCase):
    """`report --calibration` [ST1, ST2, AD18, AD19, AD37, AD38, AD48, AD55, AD78]."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        raw, bills = root / "raw", root / "bills"
        t = T_BASE + 1.5  # verification
        pre, parked = "prestage-row-1", "parked-row-2"  # placeholder ids of a real id's length (6+ characters are scrubbed)
        polls = [
            (5.0, [row(pre, "INITIALIZING"), row(parked, "IDLE")]),
            (10.0, [row(pre, "INITIALIZING"), row(parked, "INITIALIZING", started=t + 8)]),
            (40.0, [row(pre, "INITIALIZING"), row(parked, "THROTTLED", started=t + 8, uptime=10)]),
            (70.0, [row(pre, "IDLE"), row(parked, "THROTTLED", started=t + 8, uptime=50)]),
            (100.0, [row(pre, "INITIALIZING"), row(parked, "THROTTLED", started=t + 8, uptime=80)]),
            (130.0, None),
            (160.0, [row(pre, "IDLE"), row(parked, "IDLE", started=t + 8, uptime=150)]),
        ]
        cls.e0 = write_e0(raw, T_BASE, polls=polls)
        cls.again = write_e0(raw, T_BASE + 20_000, suffix="again", attempt=2,
                             stop={"reason": "no_scale_down", "detail": "a worker without a job"})
        cls.e1 = RunWriter(raw, "E1", "schnell", T_BASE + 40_000, clock=True).write()
        cls.e2 = RunWriter(raw, "E2", "schnell", T_BASE + 60_000).write()
        deleted = next(e["deleted_wall"] for e in read_events(cls.e0) if e["type"] == "endpoint_deleted")
        write_bill(bills, cls.e0.run_id, cls.e0.endpoint_id, T_BASE + 9_000,
                   [bill_record(cls.e0.endpoint_id, HOUR0, 0.0, disk=0.001)], name="e0-preview")
        write_bill(bills, cls.e0.run_id, cls.e0.endpoint_id, T_BASE + 90_000,
                   [bill_record(cls.e0.endpoint_id, HOUR0, 0.003, disk=0.002),
                    bill_record(cls.e0.endpoint_id, HOUR0 + 7200.0, 0.004)], name="e0-settled")
        cls.deleted = deleted
        cls.summary = analysis.calibration_summary([cls.e0.dir, cls.again.dir, cls.e1.dir, cls.e2.dir], bills, out_dir=root / "out")
        cls.e0_run = next(r for r in cls.summary["e0"] if r["run_id"] == cls.e0.run_id)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_e0_run_is_listed_and_counted(self):
        self.assertEqual(self.summary["schema"], analysis.CALIBRATION_SCHEMA)
        self.assertEqual(self.summary["e0_runs"], 2)
        runs = [(r["run_id"], r["attempt"], r["start_wall"], r["end_status"], r["stop_reason"]) for r in self.summary["e0"]]
        self.assertEqual(runs, [("e0-schnell-test", 1, T_BASE, "completed", None),
                                ("e0-schnell-again", 2, T_BASE + 20_000, "stopped", "no_scale_down")])
        written = json.loads((Path(self.tmp.name) / "out" / "calibration.json").read_text())
        self.assertEqual(written, self.summary)

    def test_statuses_and_fields_seen_per_row(self):
        statuses = self.e0_run["statuses"]
        self.assertEqual(statuses["INITIALIZING"], {"rows": 5, "workers": 2, "with_started_at": 1, "with_uptime_seconds": 0,
                                                    "with_clock": 0})
        self.assertEqual(statuses["THROTTLED"], {"rows": 3, "workers": 1, "with_started_at": 3, "with_uptime_seconds": 3,
                                                 "with_clock": 3})
        self.assertEqual(statuses["IDLE"], {"rows": 4, "workers": 2, "with_started_at": 1, "with_uptime_seconds": 1,
                                            "with_clock": 1})
        self.assertEqual(self.e0_run["polls"], {"total": 7, "usable": 6, "status_unreliable": 0, "failed": 1})

    def test_prestaging_per_row(self):
        pre = {p["worker_id"]: p for p in self.e0_run["prestaging"]}
        first = pre["worker:1"]  # ids are scrubbed in calibration.json too
        self.assertEqual((first["polls"], first["duration_s"]), (3, 35.0))  # first poll to the last of its first stretch
        self.assertEqual(pre["worker:2"]["duration_s"], 5.0)

    def test_refresh_period_throttled_advancing_and_initializing_started(self):
        # The parked row's uptimeSeconds changed at +70, +100 and +160 (the failed poll at +130 skipped,
        # not a break): 30 s and 60 s between consecutive changes [AD37, AD55].
        self.assertEqual(self.e0_run["refresh_period_s"], {"n": 2, "median_s": 45.0, "max_s": 60.0})
        (advanced,) = self.e0_run["throttled_advancing"]  # THROTTLED at +40, +70, +100 with an advancing clock [AD38]
        self.assertEqual((advanced["worker_id"], advanced["first_t"], advanced["last_t"], advanced["advance_s"]),
                         ("worker:2", T_BASE + 41.5, T_BASE + 101.5, 70.0))
        (started,) = self.e0_run["initializing_started"]  # the pre-staging row shows no startedAt [AD78]
        self.assertEqual((started["worker_id"], started["first_t"], started["last_t"], started["statuses"]),
                         ("worker:2", T_BASE + 6.5, T_BASE + 161.5, ["IDLE", "INITIALIZING", "THROTTLED"]))
        self.assertEqual(started["longest_stretch"], {"first_t": T_BASE + 11.5, "last_t": T_BASE + 11.5, "polls": 1})

    def test_bills_charges_and_the_lifecycle_window(self):
        run = self.e0_run
        self.assertEqual((run["reads"], run["charge_appeared"]), (2, True))
        (shape,) = run["bill_shape"]
        self.assertEqual((shape["records"], shape["metadata_present"], shape["record_keys"]),
                         (2, True, sorted(constants.BILLING_RECORD_KEYS)))
        self.assertEqual(shape["sums"]["gpuAmount"], 0.007)
        self.assertEqual(run["non_gpu_usd"], {"cpuAmount": 0.0, "diskAmount": 0.002, "feeAmount": 0.0})
        (window,) = run["lifecycle_windows"]
        self.assertEqual((window["start"], window["end"]), (T_BASE + 0.5, self.deleted))
        self.assertEqual((window["gpu_usd_inside"], window["gpu_usd_outside"]), (0.003, 0.004))  # the bucket 2 h later is outside
        self.assertEqual(window["reads"], [{"read_wall": T_BASE + 9_000, "gpu_usd_inside": 0.0, "gpu_usd_outside": 0.0},
                                           {"read_wall": T_BASE + 90_000, "gpu_usd_inside": 0.003, "gpu_usd_outside": 0.004}])
        again = next(r for r in self.summary["e0"] if r["run_id"] == "e0-schnell-again")
        self.assertEqual((again["reads"], again["charge_appeared"], again["bill_shape"], again["non_gpu_usd"]), (0, None, [], None))

    def test_e1_calibration_values_are_included_and_e2_is_not(self):
        e1 = self.summary["e1"]
        self.assertEqual(sorted(e1), ["calibration", "clock_lost", "initializing_started", "runs", "throttled_advancing"])
        self.assertEqual([r["run_id"] for r in e1["runs"]], [self.e1.run_id])
        self.assertEqual(e1["calibration"][0]["first_start"]["label"], "COLD_PULL")
        text = json.dumps(self.summary)
        self.assertNotIn(self.e2.run_id, text)
        self.assertNotIn(self.e0.endpoint_id, text)

    def test_render_calibration(self):
        text = analysis.render_calibration(self.summary)
        for fragment in (
            "# Calibration summary (report --calibration)",
            "E0 runs: 2.",
            "## E0 run e0-schnell-test (schnell, account test)",
            "| INITIALIZING | 5 | 2 | 1 | 0 | 0 |",
            "Refresh period of uptimeSeconds: median 45.0 s, max 60.0 s (n = 2).",
            "**Pilot finding**: rows listed THROTTLED whose container clock advanced",
            "Bill reads: 2; any charge appeared: yes.",
            "GPU USD inside 0.0030, outside 0.0040 (latest read).",
            "| 2025-12-13T01:40:00Z | 0.0030 | 0.0040 |",
            "**Calibration finding**: the run stopped with no_scale_down",
            "## E1 pilot calibration values",
            "Worker ids that lost their container clock: none.",
        ):
            self.assertIn(fragment, text)

    def test_no_e0_or_e1_run_is_an_error_and_the_default_folder_is_the_data_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            e2 = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            with self.assertRaises(ValueError):
                analysis.calibration_summary([e2.dir])
            e0 = write_e0(Path(tmp) / "raw", T_BASE + 20_000)
            analysis.calibration_summary([e0.dir])
            self.assertTrue((Path(tmp) / "analysis" / "calibration.json").is_file())


def throttled_polls(worker, base, n=3):
    """`n` after-job polls (30 s apart) listing `worker` THROTTLED with a clock that advances 30 s per poll."""
    return [[row(worker, "THROTTLED", started=base - 100, uptime=90 + 30 * k)] for k in range(n)]


class ThrottledAdvancingEntriesTests(unittest.TestCase):
    """[AD84] throttled_advancing_entries(run_dir): one run's throttled_advancing entries, by the rule and
    from the polls report --calibration uses, for `run`'s closing summary."""

    def test_they_are_the_entries_report_calibration_lists_with_the_runs_own_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            t = T_BASE + 1.5  # write_e0's verification
            e0 = write_e0(raw, T_BASE, polls=[(10.0 + 30 * k, rows) for k, rows in enumerate(throttled_polls("parked-row-1", t))])
            e1 = RunWriter(raw, "E1", "schnell", T_BASE + 40_000, clock=True)
            e1.after_jobs = throttled_polls("e1-parked-1", T_BASE + 45_000)
            e1.write()
            summary = analysis.calibration_summary([e0.dir, e1.dir], None, out_dir=Path(tmp) / "out")
            for writer, worker, listed in ((e0, "parked-row-1", summary["e0"][0]["throttled_advancing"]),
                                           (e1, "e1-parked-1", summary["e1"]["throttled_advancing"])):
                with self.subTest(run=writer.run_id):
                    (entry,) = analysis.throttled_advancing_entries(writer.dir)
                    (theirs,) = listed
                    keys = ("run_id", "first_t", "last_t", "advance_s")
                    self.assertEqual({k: entry[k] for k in keys}, {k: theirs[k] for k in keys})
                    self.assertEqual((entry["run_id"], entry["advance_s"]), (writer.run_id, 60.0))
                    # calibration.json scrubs the worker id; the closing summary shows the run's own.
                    self.assertEqual((entry["worker_id"], theirs["worker_id"][:7]), (worker, "worker:"))
            self.assertEqual(analysis.throttled_advancing_entries(str(e0.dir)), analysis.throttled_advancing_entries(e0.dir))

    def test_any_arm_and_only_the_events_before_the_first_recovery_start(self):
        """`run` ends with the summary in every arm; what follows a recovery_start comes from teardown
        --run, not from the run, and is not read."""
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE)
            w.after_jobs = throttled_polls("parked-row-9", T_BASE + 5_000)
            w.write()
            (entry,) = analysis.throttled_advancing_entries(w.dir)
            self.assertEqual((entry["run_id"], entry["worker_id"], entry["advance_s"]), (w.run_id, "parked-row-9", 60.0))
            events = read_events(w)
            at = next(i for i, e in enumerate(events) if e["type"] == "workers" and (e["workers"] or [{}])[0].get("id") == "parked-row-9")
            events.insert(at, {"type": "recovery_start", "t_wall": events[at]["t_wall"] - 1.0, "run_id": w.run_id, "seq": 0,
                               "command": "teardown", "accept_vanished": False, "accept_identity": False})
            write_events(w, events)
            self.assertEqual(analysis.throttled_advancing_entries(w.dir), [])

    def test_a_folder_without_events_raises_and_none_is_an_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                analysis.throttled_advancing_entries(Path(tmp))
            w = RunWriter(Path(tmp) / "raw", "E1", "schnell", T_BASE).write()  # its THROTTLED gap poll has no clock
            self.assertEqual(analysis.throttled_advancing_entries(w.dir), [])


class ClockLostReportTests(unittest.TestCase):
    """[AD88] clock_lost in report --calibration (each E0 run, then E1) and in numbers.pilot."""

    def test_e0_and_e1_list_the_worker_ids_that_lost_their_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            t = T_BASE + 1.5  # write_e0's verification
            e0 = write_e0(raw, T_BASE, polls=[(10.0, [row("parked-row-1", "IDLE", started=t - 50, uptime=55)]),
                                               (40.0, [row("parked-row-1", "THROTTLED")])])
            e1 = RunWriter(raw, "E1", "schnell", T_BASE + 40_000, clock=True)
            base = T_BASE + 45_000
            e1.after_jobs = [[row("e1-parked-1", "IDLE", started=base - 100, uptime=90)], [row("e1-parked-1", "IDLE", started=base - 100)]]
            e1.write()
            summary = analysis.calibration_summary([e0.dir, e1.dir], None, out_dir=Path(tmp) / "out")
            (lost,) = summary["e0"][0]["clock_lost"]
            self.assertEqual(lost, {"run_id": e0.run_id, "worker_id": "worker:1", "last_clock_t": t + 10.0,
                                    "last_clock_status": "IDLE", "first_no_clock_t": t + 40.0, "status": "THROTTLED",
                                    "clock_back_t": None, "clock_back_same_started_at": None, "kind": "unclear"})
            (lost_e1,) = summary["e1"]["clock_lost"]
            self.assertEqual((lost_e1["run_id"], lost_e1["status"]), (e1.run_id, "IDLE"))
            self.assertAlmostEqual(lost_e1["first_no_clock_t"] - lost_e1["last_clock_t"], 30.0, places=6)
            text = analysis.render_calibration(summary)
            self.assertNotIn("**Pilot finding** for step 2 of the window decisions", text)  # [AD144] no lost_while_live
            self.assertIn(f"| {e0.run_id} | worker:1 | {analysis._when(t + 10.0)} | IDLE | {analysis._when(t + 40.0)} | "
                          "THROTTLED | no | n/a | unclear |", text)
            numbers = analysis.summarize([e1.dir], out_dir=Path(tmp) / "numbers", n_boot=100)
            (in_numbers,) = numbers["pilot"]["clock_lost"]
            self.assertEqual({k: v for k, v in in_numbers.items() if k != "worker_id"},
                             {k: v for k, v in lost_e1.items() if k != "worker_id"})


class C1ReportTests(unittest.TestCase):
    """The C1 section reads a v0.5 reconcile report by the exact field names reconcile writes:
    scope, evaluable and passes with every reason, judged and in-sample endpoints per arm, each
    endpoint's tolerance and settled bill, the crash and unpriced exclusions, the crash groups'
    descriptive scores, the folds, the within-GPU check and the descriptive additions."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.writers = build_dataset(cls.root)
        cls.run_dirs = [cls.writers["E2-schnell"].dir, cls.writers["E3-schnell"].dir]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def summarize(self, report, name, run_dirs=None):
        out = self.root / name
        numbers = analysis.summarize(run_dirs or self.run_dirs, reconcile_report=report, out_dir=out, n_boot=200)
        return numbers, (out / "tables.md").read_text(), (out / "numbers.json").read_text()

    def test_every_v0_5_item_reaches_numbers_json(self):
        numbers, _, _ = self.summarize(v05_report(self.writers), "v05")
        self.assertEqual(numbers["warnings"], [])
        c1 = numbers["C1"]
        self.assertEqual((c1["available"], c1["scope"], c1["confirmatory"], c1["selected"]), (True, "all", True, "b"))
        self.assertEqual(c1["scope_note"], "every E2-E4 run in the data directory: the confirmatory C1 (PROTOCOL 7)")
        self.assertEqual(c1["verdict_basis"], {"a": reconcile.BASIS_AS_IS, "b": reconcile.BASIS_CROSS_FITTED})
        rows = {r["name"]: r for r in c1["summary"]}
        self.assertEqual(list(rows), ["a", "b", analysis.IN_SAMPLE_VERDICT, analysis.WITHIN_GPU_VERDICT])
        b = rows["b"]
        unsettled = "the bill of endpoint:e3-schnell-test's run e3-schnell-test is not settled"
        self.assertEqual((b["descriptive"], b["selected"], b["evaluable"], b["passes"]), (False, True, False, None))
        self.assertEqual(b["not_evaluable_reasons"], [NOT_EVALUABLE, unsettled])
        self.assertEqual((b["judged_endpoints"], b["judged_within"], b["endpoints_evaluated"], b["endpoints_within"]), (1, 1, 2, 2))
        self.assertEqual(b["in_sample_endpoints"], ["endpoint:e3-schnell-test"])
        self.assertEqual(b["by_arm"], {"E2": {"endpoints": 1, "not_evaluable": 0, "in_sample": 0, "judged": 1, "judged_within": 1},
                                       "E3": {"endpoints": 1, "not_evaluable": 0, "in_sample": 1, "judged": 0, "judged_within": 0}})
        self.assertEqual((b["crash"], b["unpriced"]), ({"groups": 1, "sessions": 2, "billed_usd": 0.0123},
                                                       {"groups": 1, "sessions": 1, "billed_usd": 0.0045}))
        self.assertTrue(rows[analysis.IN_SAMPLE_VERDICT]["descriptive"] and rows[analysis.WITHIN_GPU_VERDICT]["descriptive"])
        self.assertEqual(rows[analysis.WITHIN_GPU_VERDICT]["basis"], reconcile.BASIS_WITHIN_GPU)
        self.assertEqual(c1["in_sample_endpoints"], [{"endpoint": "endpoint:e3-schnell-test", "arm": "E3",
                                                      "marked_kinds": ["resumed"], "fold_sessions": {"new_process": 6, "resumed": 2},
                                                      "fallback_from": {"resumed": "pooled"}, "error_frac": 0.0012}])
        endpoints = {e["endpoint"]: e for e in c1["endpoints"]}
        self.assertEqual({k: endpoints["endpoint:e3-schnell-test"][k] for k in ("judged", "in_sample", "settled_read", "tolerance_s")},
                         {"judged": False, "in_sample": True, "settled_read": False, "tolerance_s": 1.25})
        self.assertTrue(endpoints["endpoint:e2-schnell-test"]["settled_read"])
        # The crash and unpriced exclusions side by side, per start definition; the top level is (b)'s.
        crash = c1["crash_restart"]
        self.assertEqual((crash["available"], crash["start_def"], crash["groups"], crash["billed_usd"]), (True, "b", 1, 0.0123))
        self.assertEqual(crash["by_start_def"]["a"], {"groups": 1, "sessions": 2, "billed_usd": 0.0123})
        self.assertEqual(c1["unpriced"]["by_start_def"]["a"], {"groups": 1, "sessions": 1, "billed_usd": 0.0045})
        self.assertEqual([(s["start_def"], s["endpoint"], s["predicted_usd"]) for s in c1["crash_scores"]],
                         [("a", "endpoint:e2-schnell-test", 0.0101), ("b", "endpoint:e2-schnell-test", 0.01)])
        cross = c1["cross_fit"]
        self.assertEqual((cross["available"], cross["min_sessions"], cross["min_endpoints"], cross["n_folds"], cross["n_folds_marked"]),
                         (True, constants.FOLD_MIN_SESSIONS, constants.FOLD_MIN_ENDPOINTS, 2, 1))
        self.assertEqual(cross["folds"][1], {"endpoint": "endpoint:e3-schnell-test", "arm": "E3", "gpu_types": ["NVIDIA A40"],
                                             "c_new_process_s": 2.0123, "c_resumed_s": 1.4789, "rows": 8,
                                             "n_sessions": {"new_process": 6, "resumed": 2}, "marked": True,
                                             "fallback": ["resumed"], "fallback_from": {"resumed": "pooled"}, "note": None})
        within = c1["within_gpu"]
        self.assertEqual((within["available"], within["descriptive"], within["n_folds"], within["n_folds_marked"]), (True, True, 2, 2))
        self.assertEqual(within["folds"][0]["fallback_from"], {"new_process": "pooled:NVIDIA A40", "resumed": "pooled:NVIDIA A40"})
        self.assertEqual(c1["per_run"]["by_start_def"]["b"], {"runs_evaluable": 1, "runs_within": 1, "groups_single_session": 1,
                                                              "groups_total": 7, "by_arm": {"E2": 0, "E3": 1}})
        self.assertEqual(c1["notes"], ["C1 (b) is cross-fitted over 2 endpoints"])
        self.assertEqual([r["endpoint_id"] for r in c1["revisions"]], ["endpoint:e2-schnell-test"])
        self.assertEqual(c1["cold_pull_scores"][0]["error_frac_pull"], 0.0167)

    def test_every_v0_5_item_is_rendered_in_tables(self):
        _, tables, _ = self.summarize(v05_report(self.writers), "v05-tables")
        unsettled = "the bill of endpoint:e3-schnell-test's run e3-schnell-test is not settled"
        for fragment in (
            "Scope: `all`, every E2-E4 run in the data directory: the confirmatory C1 (PROTOCOL 7).",
            "| verdict | basis | C1 | judged endpoints within tol | scored endpoints within tol (descriptive) | "
            "max abs error (scored) | runs within tol (descriptive) | median residual (s) | max abs residual (s) | OLS slope | "
            "OLS intercept |",
            "| a | as is (no fitted constant) | not evaluable | 2/2 | 2/2 | 0.40% | 1/1 | 0.40 | 1.20 |",
            "| b (selected) | cross-fitted | not evaluable | 1/1 | 2/2 | 0.40% | 1/1 | 0.40 | 1.20 | 1.010 [0.980, 1.040] | "
            "-0.30 [-1.10, 0.60] |",
            "| b in-sample | in-sample (descriptive only) | not evaluable (descriptive) | 2/2 | 2/2 | 0.00% |",
            "| b within GPU type | cross-fitted within GPU type (descriptive only) | not evaluable (descriptive) | 0/0 | 2/2 "
            "| 0.60% |",
            f"Not evaluable: a: {NOT_EVALUABLE}; {unsettled}; b: {NOT_EVALUABLE}; {unsettled}; b in-sample: {NOT_EVALUABLE}; "
            f"{unsettled}; b within GPU type: no endpoint is judged.",
            "Endpoints per arm. C1 is evaluable only with at least 2 judged endpoints in each of E2, E3, E4 that ran; an "
            "in-sample endpoint is scored but not judged:",
            "| b | E2 | 1 | 0 | 0 | 1 | 1 |",
            "| b | E3 | 1 | 0 | 1 | 0 | 0 |",
            "| endpoint:e3-schnell-test | E3 | no | yes | yes | 0.12% | 0.15 | 1.25 | 4 | no |",
            "| endpoint:e3-schnell-test | E3 | resumed | 6/2 | resumed: pooled | 0.12% |",
            "| b | 1 | 2 | 0.0123 | 1 | 1 | 0.0045 |",
            "| b | endpoint:e2-schnell-test | E2 | 2025-12-12T00:00Z (2 buckets) | 0.0100 | 0.0123 | 18.70% |  |",
            "Per-fold constants (2 folds, 1 marked):",
            "| endpoint:e2-schnell-test | E2 | NVIDIA A40 | 1.987 | 1.500 | 9 | 6/5 | no |  |",
            "| endpoint:e3-schnell-test | E3 | NVIDIA A40 | 2.012 | 1.479 | 8 | 6/2 | yes: resumed from pooled |  |",
            "| endpoint:e3-schnell-test | E3 | NVIDIA A40 | 2.000 | 1.500 | 3 | 3/0 | yes: new_process from pooled:NVIDIA A40, "
            "resumed from pooled:NVIDIA A40 |  |",
            "| b | 1 | 1 | 1 | 7 | E2: 0; E3: 1 |",
            "| endpoint_id | arm | preview_read_wall | settled_read_wall | revised | buckets_changed | note |",
            "| endpoint:e2-schnell-test | E2 | 2025-12-12T05:10:00Z | 2025-12-13T03:10:00Z | True | 1 | n/a |",
            "| endpoint:e2-schnell-test | E2 | 70 | 0.06 | 0.031 | 0.059 | 0.483 | 0.0167 | n/a |",
            "- scale: 1.0067",
            "- C1 (b) is cross-fitted over 2 endpoints",
        ):
            self.assertIn(fragment, tables)

    def test_a_single_arm_preview_says_plainly_it_is_not_the_confirmatory_c1(self):
        report = v05_report(self.writers, scope=f"{reconcile.SCOPE_ARM_PREFIX}E3")
        report["endpoints"] = [e for e in report["endpoints"] if e["arm"] == "E3"]
        numbers, tables, _ = self.summarize(report, "preview", run_dirs=[self.writers["E3-schnell"].dir])
        c1 = numbers["C1"]
        self.assertEqual((c1["scope"], c1["confirmatory"]), ("arm:E3", False))
        self.assertEqual(numbers["warnings"], [])
        self.assertIn("Scope: `arm:E3`. **This reconcile is a single-arm preview of E3, not the confirmatory C1, which is the "
                      "reconcile over every E2-E4 run in the data directory (PROTOCOL 7).**", tables)
        self.assertNotIn("the confirmatory C1 (PROTOCOL 7).", tables)
        self.assertEqual(analysis._scope("arm:E1")["scope_note"][:22], "a pilot preview of E1,")

    def test_c1_and_the_other_sections_must_describe_the_same_runs(self):
        # A preview of E3 handed to an analysis of E2 and E3, naming an endpoint no analysed run holds.
        report = v05_report(self.writers, scope="arm:E3")
        report["endpoints"] = [e for e in report["endpoints"] if e["arm"] == "E3"]
        report["endpoints"].append(dict(report["endpoints"][0], endpoint_id=OTHER_ENDPOINT))
        report["c1"]["b"]["in_sample_endpoints"].append(OTHER_ENDPOINT)
        numbers, tables, text = self.summarize(report, "mismatch")
        self.assertEqual(numbers["warnings"], [
            "C1: the reconcile report (scope arm:E3) holds no endpoint of 1 analysed run(s) (e2-schnell-test), so C1 and the "
            "other sections describe different runs",
            "C1: the reconcile report (scope arm:E3) covers 1 endpoint(s) of runs not analysed here, so C1 and the other "
            "sections describe different runs",
        ])
        self.assertIn("endpoint:other-1", numbers["C1"]["summary"][1]["in_sample_endpoints"])
        for output in (tables, text):
            self.assertNotIn(OTHER_ENDPOINT, output)
            self.assertNotIn(self.writers["E3-schnell"].endpoint_id, output)

    def test_given_constants_leave_no_cross_fit_and_no_within_gpu_check(self):
        report = v05_report(self.writers)
        report["c1"]["b"].update(basis=reconcile.BASIS_GIVEN, cross_fitted=False, folds=[], folds_with_fallback=0,
                                 in_sample_endpoints=[])
        report.update(c_fit=None, c1_in_sample=None, c1_within_gpu=None)
        numbers, tables, _ = self.summarize(report, "given")
        c1 = numbers["C1"]
        self.assertEqual([r["name"] for r in c1["summary"]], ["a", "b"])
        self.assertEqual((c1["verdict_basis"]["b"], c1["in_sample_endpoints"]), (reconcile.BASIS_GIVEN, []))
        self.assertEqual((c1["cross_fit"]["available"], c1["within_gpu"]["available"]), (False, False))
        self.assertIn("Cross-fitting: not available ((b) was not cross-fitted (basis: given constants (no fit))).", tables)
        self.assertIn("Within-GPU check (descriptive): not available (reconcile was given constants, so nothing was fitted).",
                      tables)

    def test_an_evaluable_verdict_shows_passes_or_fails(self):
        report = v05_report(self.writers)
        report["c1"]["a"].update(evaluable=True, passes=True, not_evaluable_reason=None, not_evaluable_reasons=[])
        report["c1"]["b"].update(evaluable=True, passes=False, not_evaluable_reason=None, not_evaluable_reasons=[])
        _, tables, _ = self.summarize(report, "evaluable")
        self.assertIn("| a | as is (no fitted constant) | passes |", tables)
        self.assertIn("| b (selected) | cross-fitted | fails |", tables)
        self.assertIn("Not evaluable: b in-sample:", tables)
        self.assertNotIn("Not evaluable: a:", tables)

    def test_a_report_not_in_the_v0_5_shape_is_named_not_guessed_at(self):
        old = {"selected": "b", "c": None, "c1": {"a": {"start_def": "a", "passes": True}, "b": verdict("b")}, "sessions": [],
               "notes": []}
        numbers, tables, _ = self.summarize(old, "v03")
        reason = numbers["C1"]["reason"]
        self.assertFalse(numbers["C1"]["available"])
        self.assertTrue(reason.startswith("the reconcile report is not in the v0.5 shape (missing scope, endpoints, "
                                          "c1_in_sample, c1_within_gpu, confirmatory, influence and "), reason)
        self.assertIn(f"C1: {reason}", numbers["warnings"])
        self.assertIn(f"Not available: {reason}.", tables)
        # A v0.4 report lacks the v0.5 additions, field by field.
        v04 = v05_report(self.writers)
        for key in ("confirmatory", "influence", "revisions", "price_scale", "cold_pull_scores"):
            del v04[key]
        for e in v04["endpoints"]:
            del e["tolerance_s"], e["settled_read"]
        del v04["c1"]["b"]["not_evaluable_reasons"]
        self.assertEqual(analysis._c1_missing(v04), ["confirmatory", "influence", "revisions", "price_scale", "cold_pull_scores",
                                                     "c1.b.not_evaluable_reasons", "endpoints[].tolerance_s",
                                                     "endpoints[].settled_read"])
        # A fold of the v0.3 shape is named too, field by field.
        report = v05_report(self.writers)
        for f in report["c1"]["b"]["folds"]:
            del f["n_sessions"], f["fallback_from"]
        self.assertEqual(analysis._c1_missing(report), ["c1.b.folds[].fallback_from", "c1.b.folds[].n_sessions"])

    def test_tables_render_the_same_from_numbers_json(self):
        _, tables, text = self.summarize(v05_report(self.writers), "roundtrip")
        self.assertEqual(analysis.render_tables(json.loads(text)), tables)


INFLUENCE_HEADER = ("| endpoint | arm | judged for (b) | (b) without it | (b) flips | (a) without it | (a) flips | within-GPU "
                    "check without it | within-GPU check flips |")


class InfluenceTests(unittest.TestCase):
    """[AD94] Report.influence in numbers.json and tables.md: one row per endpoint in C1's scope, judged
    or not, in the report's order, with whether (b) judges it and, for (b), (a) and the within-GPU
    check, the verdict without it and whether that flips the verdict with every endpoint."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.writers = build_dataset(cls.root)
        cls.e2, cls.e3 = cls.writers["E2-schnell"], cls.writers["E3-schnell"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def summarize(self, report, name):
        out = self.root / name
        numbers = analysis.summarize([self.e2.dir, self.e3.dir], reconcile_report=report, out_dir=out, n_boot=100)
        return numbers, (out / "tables.md").read_text(), (out / "numbers.json").read_text()

    def report(self, influence, **changes):
        report = v05_report(self.writers)
        report["influence"] = influence
        report.update(changes)
        return report

    def test_one_row_per_endpoint_in_the_reports_order_with_every_verdict(self):
        # The report's order is kept as given, here not the endpoints' id order; an endpoint no analysed
        # run holds is scrubbed like the others; keys outside the shape are not copied.
        e3 = influence_row(self.e3, judged=False, b=(True, True), a=(False, False), within_gpu=(None, True))
        e3["arm"] = "E3"
        e3["verdicts"]["c"] = {"without": True, "flips": False}
        influence = [e3, influence_row(self.e2, b=(False, False), a=(None, True), within_gpu=(True, False)),
                     influence_row(OTHER_ENDPOINT, judged=False)]
        numbers, tables, text = self.summarize(self.report(influence), "influence")
        self.assertEqual(numbers["warnings"], [])
        self.assertEqual(numbers["C1"]["influence"], [
            {"endpoint": "endpoint:e3-schnell-test", "judged": False,
             "verdicts": {"b": {"without": True, "flips": True}, "a": {"without": False, "flips": False},
                          "within_gpu": {"without": None, "flips": True}}},
            {"endpoint": "endpoint:e2-schnell-test", "judged": True,
             "verdicts": {"b": {"without": False, "flips": False}, "a": {"without": None, "flips": True},
                          "within_gpu": {"without": True, "flips": False}}},
            {"endpoint": "endpoint:other-1", "judged": False,
             "verdicts": {key: {"without": None, "flips": False} for key in reconcile.INFLUENCE_VERDICTS}},
        ])
        for fragment in (
            "Leave-one-endpoint-out influence on every C1 verdict: each endpoint in C1's scope, judged or not, is left out "
            "of every fold and of the judged set and the folds are refitted; each verdict without it, and whether that flips "
            "the verdict with every endpoint. Leaving one endpoint out flips (b) for 1 of 3, (a) for 1 of 3 and the "
            "within-GPU check for 1 of 3:",
            INFLUENCE_HEADER,
            "| endpoint:e3-schnell-test | E3 | no | passes | yes | fails | no | not evaluable | yes |",
            "| endpoint:e2-schnell-test | E2 | yes | fails | no | not evaluable | yes | passes | no |",
            "| endpoint:other-1 | n/a | no | not evaluable | no | not evaluable | no | not evaluable | no |",
        ):
            self.assertIn(fragment, tables)
        self.assertLess(tables.index("| endpoint:e3-schnell-test | E3 | no | passes | yes |"),
                        tables.index("| endpoint:e2-schnell-test | E2 | yes | fails | no |"))
        for output in (tables, text):
            self.assertNotIn(OTHER_ENDPOINT, output)
            self.assertNotIn(self.e2.endpoint_id, output)
        self.assertEqual(analysis.render_tables(json.loads(text)), tables)

    def test_without_a_fit_the_within_gpu_check_says_it_was_not_computed(self):
        report = self.report([influence_row(self.e2, b=(True, True))], c1_within_gpu=None, c1_in_sample=None, c_fit=None)
        _, tables, _ = self.summarize(report, "influence-given")
        self.assertIn("Leaving one endpoint out flips (b) for 1 of 1 and (a) for 0 of 1; the within-GPU check was not "
                      "computed (reconcile was given constants, so nothing was fitted):", tables)
        self.assertIn("| endpoint:e2-schnell-test | E2 | yes | passes | yes | not evaluable | no | n/a (no fit) | n/a |", tables)

    def test_no_endpoint_in_scope_says_none(self):
        _, tables, _ = self.summarize(self.report([]), "influence-none")
        self.assertIn("each verdict without it, and whether that flips the verdict with every endpoint: none.", tables)
        self.assertNotIn(INFLUENCE_HEADER, tables)

    def test_an_entry_of_another_shape_is_named_not_guessed_at(self):
        first_form = {"endpoint_id": self.e2.endpoint_id, "arm": "E2", "evaluable_without": False, "passes_without": None,
                      "judged_without": 0, "flips": False, "not_evaluable_reasons_without": ["too few judged endpoints"]}
        numbers, tables, _ = self.summarize(self.report([first_form]), "influence-v05a")
        self.assertFalse(numbers["C1"]["available"])
        self.assertEqual(numbers["C1"]["reason"], "the reconcile report is not in the v0.5 shape (missing influence[].endpoint, "
                                                  "influence[].judged, influence[].verdicts)")
        self.assertIn(f"Not available: {numbers['C1']['reason']}.", tables)
        cases = [
            ({"within_gpu": None}, ["influence[].verdicts.within_gpu (not a mapping)"]),
            ({"a": "passes"}, ["influence[].verdicts.a (not a mapping)"]),
            ({"b": {"without": True}}, ["influence[].verdicts.b.flips"]),
        ]
        for change, expected in cases:
            entry = influence_row(self.e2)
            entry["verdicts"].update(change)
            self.assertEqual(analysis._c1_missing(self.report([entry])), expected, change)
        entry = influence_row(self.e2)
        del entry["verdicts"]["within_gpu"]
        self.assertEqual(analysis._c1_missing(self.report([entry])), ["influence[].verdicts.within_gpu"])
        self.assertEqual(analysis._c1_missing(self.report([dict(influence_row(self.e2), verdicts=[])])),
                         ["influence[].verdicts (not a mapping)"])
        self.assertEqual(analysis._c1_missing(self.report({"b": []})), ["influence[] (not a list)"])


V05_REPORT_FIELDS = ("confirmatory", "influence", "revisions", "price_scale", "cold_pull_scores")


class RealReconcileTests(unittest.TestCase):
    """The C1 section over a real reconcile.Report, so its field names cannot drift from reconcile's:
    every summary value must equal the report's own field. Skipped, naming why, only while reconcile
    carries none of v0.5's Report fields (its group lands them in wave 5b); a report with some but not
    all of them fails."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.writers = build_dataset(cls.tmp.name)
        cls.report = real_report(cls.writers.values())
        cls.out = Path(cls.tmp.name) / "out"
        cls.numbers = analysis.summarize([w.dir for w in cls.writers.values()], reconcile_report=cls.report, out_dir=cls.out,
                                         n_boot=200)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        if not any(key in self.report.to_dict() for key in V05_REPORT_FIELDS):
            self.skipTest("reconcile.Report has no v0.5 field yet (" + ", ".join(V05_REPORT_FIELDS) + ")")

    def label(self, endpoint_id):
        return next(f"endpoint:{w.run_id}" for w in self.writers.values() if w.endpoint_id == endpoint_id)

    def test_the_real_report_is_read_without_a_missing_field(self):
        self.assertEqual(self.numbers["warnings"], [])
        c1 = self.numbers["C1"]
        self.assertTrue(c1["available"], c1.get("reason"))
        self.assertEqual((c1["scope"], c1["confirmatory"], c1["confirmatory_definition"]), (reconcile.SCOPE_ALL, True, "b"))
        self.assertEqual([r["name"] for r in c1["summary"]], ["a", "b", analysis.IN_SAMPLE_VERDICT, analysis.WITHIN_GPU_VERDICT])

    def test_every_summary_value_is_the_reports_own(self):
        report = self.report.to_dict()
        verdicts = {"a": report["c1"]["a"], "b": report["c1"]["b"], analysis.IN_SAMPLE_VERDICT: report["c1_in_sample"],
                    analysis.WITHIN_GPU_VERDICT: report["c1_within_gpu"]}
        for row_ in self.numbers["C1"]["summary"]:
            v = verdicts[row_["name"]]
            with self.subTest(verdict=row_["name"]):
                for key in ("basis", "evaluable", "not_evaluable_reason", "not_evaluable_reasons", "passes", "judged_endpoints",
                            "judged_within", "endpoints_total", "endpoints_evaluated", "endpoints_within", "runs_evaluated",
                            "folds_with_fallback"):
                    self.assertEqual(row_[key], v[key], key)
                self.assertEqual(row_["in_sample_endpoints"], [self.label(e) for e in v["in_sample_endpoints"]])
                self.assertEqual({arm: a["judged"] for arm, a in row_["by_arm"].items()},
                                 {arm: counts["judged"] for arm, counts in v["by_arm"].items()})
                self.assertEqual(row_["crash"]["groups"], v["crash_groups"])
                self.assertEqual(row_["unpriced"]["groups"], v["unpriced_groups"])

    def test_folds_endpoints_and_descriptive_additions_follow_the_report(self):
        report = self.report.to_dict()
        b = report["c1"]["b"]
        c1 = self.numbers["C1"]
        self.assertEqual((c1["cross_fit"]["n_folds"], c1["cross_fit"]["n_folds_marked"]), (len(b["folds"]), b["folds_with_fallback"]))
        self.assertEqual([f["endpoint"] for f in c1["cross_fit"]["folds"]], [self.label(f["endpoint_id"]) for f in b["folds"]])
        self.assertEqual([f["n_sessions"] for f in c1["cross_fit"]["folds"]], [f["n_sessions"] for f in b["folds"]])
        self.assertEqual([r["endpoint"] for r in c1["in_sample_endpoints"]], [self.label(e) for e in b["in_sample_endpoints"]])
        self.assertEqual(c1["within_gpu"]["n_folds"], len(report["c1_within_gpu"]["folds"]))
        mine = {e["endpoint"]: e for e in c1["endpoints"]}
        for theirs in (e for e in report["endpoints"] if e["start_def"] == report["confirmatory"]):
            ours = mine[self.label(theirs["endpoint_id"])]
            self.assertEqual((ours["tolerance_s"], ours["runs_judged"], ours["settled_read"]),
                             (theirs["tolerance_s"], theirs["runs_judged"], theirs["settled_read"]))
        # [AD94] Every endpoint in scope, in the report's order (ENDPOINT_ORDER), each verdict as reconcile gives it.
        self.assertEqual(len(report["influence"]), len(self.writers))
        self.assertEqual(c1["influence"], [{**row_, "endpoint": self.label(row_["endpoint"])} for row_ in report["influence"]])
        self.assertEqual(c1["price_scale"], report["price_scale"])
        tables = (self.out / "tables.md").read_text()
        self.assertIn("Scope: `all`, every E2-E4 run in the data directory: the confirmatory C1 (PROTOCOL 7).", tables)
        self.assertIn(INFLUENCE_HEADER, tables)
        for w in self.writers.values():
            self.assertNotIn(w.endpoint_id, tables)


# Fields whose values are endpoint, worker, job, process or boot ids ("id": a worker row's, an endpoint's,
# a status body's), the kinds the public export pseudonymises.
ID_FIELDS = frozenset({"endpoint_id", "endpoint_ids", "worker_id", "job_id", "proc_uuid", "boot_id", "serverlessId", "id"})


def ids_in(value, key=""):
    """Every id in a decoded event or bill, by field name."""
    if isinstance(value, dict):
        return set().union(set(), *(ids_in(v, k) for k, v in value.items()))
    if isinstance(value, list):
        return set().union(set(), *(ids_in(v, key) for v in value))
    return {value} if isinstance(value, str) and key in ID_FIELDS else set()


def relabel(value, names):
    """`value` with every string that is a key of `names` replaced by its value."""
    if isinstance(value, dict):
        return {k: relabel(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [relabel(v, names) for v in value]
    return names.get(value, value) if isinstance(value, str) else value


class OrderRuleTests(unittest.TestCase):
    """[AD95] numbers.json and tables.md depend neither on the run folders' names nor on the ids' own sort
    order. The public export pseudonymises every endpoint, worker and job id, which sorts them anew, and
    it must still reproduce numbers.json exactly, list order included."""

    def test_renamed_folders_and_relabelled_ids_leave_numbers_json_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            writers = list(build_dataset(root / "a").values())
            base = T_BASE + 200_000
            pilot = RunWriter(root / "a" / "raw", "E1", "schnell", base, clock=True)
            # Two parked rows, the id that sorts first listed second: THROTTLED with clocks that advance over
            # the same polls, then both without a clock at one poll (ties in throttled_advancing and clock_lost).
            first, second, t = "zz-parked-first", "aa-parked-second", base + 5_000
            pilot.after_jobs = [[row(first, "THROTTLED", started=t - 100, uptime=90 + 30 * k),
                                 row(second, "THROTTLED", started=t - 200, uptime=190 + 30 * k)] for k in range(3)]
            pilot.after_jobs += [[row(second, "THROTTLED"), row(first, "THROTTLED")], [row(first, "IDLE"), row(second, "IDLE")]]
            again = RunWriter(root / "a" / "raw", "E1", "schnell", base + 100_000, suffix="again", attempt=2, clock=True)
            writers += [pilot.write(), again.write()]
            bills = root / "a" / "bills"
            for w in writers:
                write_bill(bills, w.run_id, w.endpoint_id, w.start_t + 90_000,
                           [bill_record(w.endpoint_id, HOUR0, 0.01, disk=0.02)], public=True)
            ids = set().union(*(ids_in(read_events(w)) for w in writers))
            names = {raw: f"pseudo-{len(ids) - i:05d}" for i, raw in enumerate(sorted(ids))}  # the reverse sort order
            renamed = []
            for k, w in enumerate(sorted(writers, key=lambda w: w.run_id)):
                folder = root / "b" / "raw" / f"run-{len(writers) - k:02d}"  # the folders sort the other way round too
                folder.mkdir(parents=True)
                (folder / "events.jsonl").write_text("".join(json.dumps(relabel(e, names)) + "\n" for e in read_events(w)))
                renamed.append(folder)
            for path in sorted(bills.glob("*/*.json")):
                target = root / "b" / "bills" / path.parent.name / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(relabel(json.loads(path.read_text()), names)))
            original = analysis.summarize([w.dir for w in writers], bills, out_dir=root / "out-a", n_boot=100)
            relabelled = analysis.summarize(renamed, root / "b" / "bills", out_dir=root / "out-b", n_boot=100)
            self.assertEqual(relabelled, original)
            self.assertEqual((root / "out-b" / "tables.md").read_text(), (root / "out-a" / "tables.md").read_text())
            # What the comparison covered: the per-run lists in the order rule's order, and ties in the
            # per-worker lists, broken by first appearance.
            self.assertEqual([r["run_id"] for r in original["deviations"]["per_run"]],
                             ["e2-krea-test", "e2-schnell-test", "e3-krea-test", "e3-schnell-test", "e4-krea-test", "e4-schnell-test"])
            self.assertEqual([r["run_id"] for r in original["pilot"]["calibration"]], ["e1-schnell-test", "e1-schnell-again"])
            advancing, lost = original["pilot"]["throttled_advancing"], original["pilot"]["clock_lost"]
            self.assertEqual((len(advancing), len({e["first_t"] for e in advancing})), (2, 1))
            self.assertEqual((len(lost), len({e["first_no_clock_t"] for e in lost})), (2, 1))
            labels = [e["worker_id"] for e in advancing]
            self.assertEqual([e["worker_id"] for e in lost], labels)
            self.assertLess(int(labels[0].split(":")[1]), int(labels[1].split(":")[1]))  # the one seen first comes first

    def test_runs_go_by_arm_model_and_start_time_whatever_their_ids(self):
        """Two attempts of one arm and model whose run ids sort against their start times, and E1 runs of two
        models: every per-run list follows (arm, model, run start time); inputs.runs and the Pilot runs keep
        start-time order, which is what they show; calibration.json lists E1 as numbers.pilot does."""
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            specs = (("E2", "schnell", T_BASE, "z1", 1), ("E2", "schnell", T_BASE + 20_000, "a2", 2),
                     ("E2", "krea", T_BASE + 40_000, "test", 1), ("E1", "schnell", T_BASE - 60_000, "test", 1),
                     ("E1", "krea", T_BASE - 40_000, "test", 1))
            dirs = [RunWriter(raw, arm, model, start, suffix=suffix, attempt=attempt).write().dir
                    for arm, model, start, suffix, attempt in specs]
            (Path(tmp) / "bills").mkdir()  # given, and empty: every run has a bill_components row
            numbers = analysis.summarize(dirs, Path(tmp) / "bills", out_dir=Path(tmp) / "out", n_boot=100)
            self.assertEqual(numbers["warnings"], [])
            order = ["e2-krea-test", "e2-schnell-z1", "e2-schnell-a2"]
            for path in (("labels", "per_run"), ("deviations", "per_run"), ("bill_components", "per_run"),
                         ("exploratory", "clock_residual_s"), ("exploratory", "extra_listed_workers")):
                with self.subTest(list=".".join(path)):
                    self.assertEqual([r["run_id"] for r in numbers[path[0]][path[1]]], order)
            self.assertEqual([r["run_id"] for r in numbers["inputs"]["runs"]], ["e2-schnell-z1", "e2-schnell-a2", "e2-krea-test"])
            self.assertEqual([r["run_id"] for r in numbers["pilot"]["runs"]], ["e1-schnell-test", "e1-krea-test"])
            self.assertEqual([r["run_id"] for r in numbers["pilot"]["calibration"]], ["e1-krea-test", "e1-schnell-test"])
            summary = analysis.calibration_summary(dirs, out_dir=Path(tmp) / "calibration")
            self.assertEqual([r["run_id"] for r in summary["e1"]["calibration"]], ["e1-krea-test", "e1-schnell-test"])


class CaveatTests(unittest.TestCase):
    def test_the_report_discloses_protocol_8s_caveats(self):
        # [M13] RQ4's scope and PROTOCOL 8's confounds are stated with the results.
        tables = analysis.render_tables(json.loads(json.dumps(one_run_numbers())))
        self.assertIn("## Caveats (PROTOCOL 8)", tables)
        for caveat in analysis.CAVEATS:
            self.assertIn(f"- {caveat}", tables)
        self.assertIn("with FlashBoot off after 1 minute only", tables)
        self.assertLess(tables.index("## Pilot (E1)"), tables.index("## Caveats (PROTOCOL 8)"))


def one_run_numbers():
    with tempfile.TemporaryDirectory() as tmp:
        w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
        return analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=100)


class FigureTests(unittest.TestCase):
    def test_startup_groups_fold_every_component_without_new_hues(self):
        from s2zbench import figures

        grouped = [name for _, names in figures.STARTUP_GROUPS for name in names]
        self.assertEqual(sorted(grouped), sorted(analysis.STARTUP_COMPONENTS))  # each component exactly once
        self.assertEqual(len(figures.STARTUP_GROUPS), 7)
        self.assertLessEqual(len(figures.STARTUP_GROUPS), len(figures.SLOTS))
        other = dict(figures.STARTUP_GROUPS)["Other benchmark steps"]
        for name in ("safety_check_s", "process_identity_s", "gpu_identity_s"):
            self.assertIn(name, other)

    def test_regime_figures_use_the_confirmatory_arms_only(self):
        from s2zbench import figures

        self.assertEqual(figures.REGIME_ARMS, tuple(constants.CONFIRMATORY_ARMS))

    def test_render_writes_svg_and_pdf(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        from s2zbench import figures

        with tempfile.TemporaryDirectory() as tmp:
            writers = build_dataset(tmp)
            numbers = analysis.summarize([w.dir for w in writers.values()], out_dir=Path(tmp) / "out", n_boot=200)
            written = figures.render(numbers, Path(tmp) / "figs")
            names = sorted(Path(p).name for p in written)
            expected = sorted(f"{stem}.{ext}" for stem in ("warm_ecdf", "startup_phases", "regime_shares") for ext in ("svg", "pdf"))
            self.assertEqual(names, expected)
            for p in written:
                self.assertGreater(Path(p).stat().st_size, 1000, p)
            self.assertTrue(Path(written[0]).read_bytes())
            # Re-rendering the same numbers gives byte-identical files (fixed metadata and hash salt).
            again = figures.render(numbers, Path(tmp) / "figs2")
            for a, b in zip(sorted(written), sorted(again)):
                self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes(), Path(a).name)

    def test_a_pilot_row_never_enters_the_regime_figure(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("matplotlib not installed")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        from s2zbench import figures

        with tempfile.TemporaryDirectory() as tmp:
            numbers = analysis.summarize([w.dir for w in build_dataset(tmp).values()], out_dir=Path(tmp) / "out", n_boot=200)
        e3 = next(r for r in numbers["regimes"]["pooled"] if r["arm"] == "E3")
        numbers["regimes"]["pooled"].append(dict(e3, arm="E1"))  # numbers.json never carries one; a hand edit might
        kit = figures._Kit(Figure, FigureCanvasAgg, Line2D, Patch)
        with matplotlib.rc_context(figures._RC):
            fig = figures._regime_shares(numbers, kit)
        self.assertTrue(any("not shown: E1" in text.get_text() for text in fig.texts))
        self.assertEqual(len(fig.legends[0].get_texts()), 3)  # E2, E3, E4

    def test_render_takes_unlabelled_and_never_picked_up_starts_in_its_stride(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        from s2zbench import figures

        with tempfile.TemporaryDirectory() as tmp:
            writers = v04_dataset(tmp)
            numbers = analysis.summarize([w.dir for w in writers.values()], out_dir=Path(tmp) / "out", n_boot=200)
            written = figures.render(numbers, Path(tmp) / "figs")
            self.assertEqual(len(written), 6)

    def test_startup_bars_stack_seven_groups_at_most(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("matplotlib not installed")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        from s2zbench import figures

        names = list(analysis.STARTUP_COMPONENTS)
        numbers = {"startup": [{"model": "schnell", "gpu": "A40", "n_starts": 3,
                                "components": [{"name": n, "median_s": 1.0} for n in names]}]}
        kit = figures._Kit(Figure, FigureCanvasAgg, Line2D, Patch)
        with matplotlib.rc_context(figures._RC):
            fig = figures._startup_phases(numbers, kit)
        legend = fig.legends[0]
        self.assertEqual([t.get_text() for t in legend.get_texts()], [group for group, _ in figures.STARTUP_GROUPS])
        colours = {tuple(p.get_facecolor()) for p in fig.axes[0].patches}
        self.assertEqual(len(colours), 7)

    def test_render_skips_figures_without_data(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        from s2zbench import figures

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(figures.render({"warm": [], "startup": [], "regimes": {"pooled": []}}, tmp), [])


class NumberRuleTests(unittest.TestCase):
    def test_a_number_too_large_for_a_float_is_no_number_ad148(self):
        """[AD148] A /status body may carry a JSON integer of 310+ digits, which the driver logs raw in
        job_done. Analysis reads it as no number, as the labeller and workerstate do, so report never
        stops with an OverflowError."""
        for value in (10 ** 400, -(10 ** 400), float("nan"), float("inf"), True, "1"):
            with self.subTest(value=type(value).__name__):
                self.assertIsNone(analysis._num(value))
        with tempfile.TemporaryDirectory() as tmp:
            w = RunWriter(Path(tmp) / "raw", "E2", "schnell", T_BASE).write()
            path = w.dir / "events.jsonl"
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            done = next(e for e in events if e["type"] == "job_done" and e.get("delay_ms") is not None)
            done["delay_ms"] = done["exec_ms"] = 10 ** 400
            path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
            numbers = analysis.summarize([w.dir], out_dir=Path(tmp) / "out", n_boot=200)
            self.assertEqual([r["run_id"] for r in numbers["labels"]["per_run"]], [w.run_id])


class ImportTests(unittest.TestCase):
    def test_importing_analysis_and_figures_loads_no_numpy_scipy_or_matplotlib(self):
        code = (
            "import sys; import s2zbench.analysis, s2zbench.figures, s2zbench.labeller; "
            "print(sorted(m for m in ('numpy', 'scipy', 'matplotlib') if m in sys.modules))"
        )
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root, check=True)
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()

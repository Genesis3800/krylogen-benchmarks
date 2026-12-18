"""Tests for s2zbench.labeller on small synthetic event logs in the ARCHITECTURE v0.5 formats.

Every id here is a placeholder ("worker-a", "test-endpoint-0001"); nothing comes from a real run.
Test classes name the decisions they pin: M1-M4, M9, M2, HD2, AD3, AD4, AD36 and AD40. Classes
without a decision id keep v0.4's behaviour, updated where v0.5 changes what they pinned.
"""

import copy
import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from s2zbench import clock, constants, workerstate
from s2zbench import labeller as L

T0 = 1_765_400_000.0  # submit time of the job under test in most scenarios
WAIT_KEYS = ["window", "capacity_s", "initializing_s", "unhealthy_s", "unexplained_s", "pre_start_s", "unobserved_s",
             "polls"]
GAP_POLL_KEYS = ["n", "kept_alive", "scaled_down", "neither", "before_submit", "unreliable", "note", "due_stop_wall",
                 "late_stop_s", "decisions"]
COUNT_KEYS = ("n", "kept_alive", "scaled_down", "neither", "before_submit", "unreliable")
DECISION_KEYS = ["t_recv", "decision", "status", "clock_age_s", "ct_minus_e_s", "late_stop_s"]
CONTAINER_KEYS = ["started_at_wall", "clock_polls", "last_clock_poll_wall"]
KEPT, SCALED = workerstate.DECISION_KEPT_ALIVE, workerstate.DECISION_SCALED_DOWN
CONTAINER_START = T0 - 1000.0  # startedAt of clocked rows unless a test says otherwise


class Log:
    """Builds one run's events with rising seq numbers, like the driver's events.jsonl (v0.5)."""

    def __init__(self, run_id="run-test"):
        self.run_id = run_id
        self.events = []

    def add(self, type_, t, **fields):
        event = {"type": type_, "t_wall": t, "t_mono": t - T0 + 1000.0, "run_id": self.run_id, "seq": len(self.events)}
        event.update(fields)
        self.events.append(event)
        return event

    def submit(self, seq, t, role="start", episode=1, gap=60.0, prompt_idx=0):
        return self.add(
            "submit", t, job_seq=seq, episode=episode, role=role, gap_target_s=None if episode == 0 else gap,
            prompt_idx=prompt_idx, seed=1000 + prompt_idx, job_id=f"job-{seq}", submit_wall=t, t_ans=t + 0.3,
            attempts=1, policy={"ttl": 3_600_000, "executionTimeout": 600_000},
        )

    def poll(self, t, *workers, http_status=200, **fields):
        """A `workers` event received at t (t_recv, as v0.5's driver writes it)."""
        fields.setdefault("t_recv", t)
        return self.add(
            "workers", t, endpoint_id="test-endpoint-0001", http_status=http_status, summary={},
            workers=[dict(w) if isinstance(w, dict) else w for w in workers], phase="run", **fields,
        )

    def failed_poll(self, t, http_status=429):
        return self.add("workers", t, endpoint_id="test-endpoint-0001", http_status=http_status, summary=None,
                        workers=None, phase="run", t_recv=t, status_unreliable=False, n_running=None)

    def throttled(self, t, path="/serverless/test-endpoint-0001/workers", action="skipped_poll"):
        """v0.4's record of a skipped poll; v0.5's labeller no longer reads it."""
        return self.add("throttled", t, path=path, wait_s=600.0, action=action)

    def polls(self, start, stop, step, *workers):
        t = start
        while t <= stop + 1e-9:
            self.poll(t, *workers)
            t += step

    def status(self, t, job_seq, status):
        return self.add("status", t, job_id=f"job-{job_seq}", http_status=200, body={"id": f"job-{job_seq}", "status": status})

    def done(self, seq, t, out, worker_id="worker-a", delay_ms=1000, status="COMPLETED", failure=None, error=None):
        if failure is None and isinstance(out, dict):
            failure = out.get("failure")
        return self.add(
            "job_done", t, job_seq=seq, job_id=f"job-{seq}", status=status, delay_ms=delay_ms, exec_ms=2000,
            worker_id=worker_id, output=out, failure=failure, error=error, client_terminal_wall=t, censored=False,
        )

    def label(self, idle_timeout_s=5.0):
        return L.label_jobs(self.events, idle_timeout_s)


def with_run_start(log, **fields):
    """Put a run_start (v0.5 fields as given) at the front of the log."""
    log.events.insert(0, {"type": "run_start", "t_wall": T0 - 2000.0, "t_mono": 0.0, "run_id": log.run_id, "seq": -2,
                          "arm": "E1", "model": "schnell", **fields})
    return log


def with_verified(log, workers_max):
    log.events.insert(0, {"type": "endpoint_verified", "t_wall": T0 - 1900.0, "t_mono": 0.0, "run_id": log.run_id,
                          "seq": -1, "endpoint_id": "test-endpoint-0001", "ok": True, "problems": [],
                          "workers": {"min": 0, "max": workers_max, "idleTimeout": 5}})
    return log


def worker(status, wid="worker-a", **extra):
    entry = {"id": wid, "status": status, "gpuTypeId": "NVIDIA A40", "dataCenterId": "XX-TEST-1",
             "startedAt": None, "uptimeSeconds": None, "isStale": False, "version": 1}
    entry.update(extra)
    return entry


def clocked(status, ct, wid="worker-a", started=CONTAINER_START, **extra):
    """A row with a container clock whose container time is ct (startedAt + uptimeSeconds) [S1]."""
    return worker(status, wid, startedAt=clock.utc_iso(started), uptimeSeconds=ct - started, **extra)


def busy(serving):
    """A status-unreliable poll's rows: the serving worker's row plus two other RUNNING rows, more
    RUNNING rows than workers_max (1) [S3]."""
    return [serving, worker("RUNNING", wid="worker-b"), worker("RUNNING", wid="worker-c")]


def output(proc_uuid="p1", served_before=0, proc_start=T0 + 3.0, pickup=T0 + 25.0, since_prev=None,
           worker_id="worker-a", duration=2.0, failure=None, pickup_identity=None):
    """A handler output in schema s2zb.job.v2 with v0.5's keys (ARCHITECTURE, output schema)."""
    proc = {"proc_uuid": proc_uuid, "pid": 1, "boot_id": "boot-1", "worker_id": worker_id,
            "proc_start_wall": proc_start, "gpu_uuid_hash": "0" * 16, "model_id": "test/model", "start_clock": None}
    end = None if pickup is None else pickup + duration
    job = {"jobs_served_before": served_before, "job_seq": 0, "pickup_wall": pickup, "process_age_s": None,
           "since_prev_job_end_s": since_prev, "generate_s": duration - 0.2, "classify_s": 0.1,
           "encode_s": 0.1, "first_inference": served_before == 0, "end_wall": end, "pickup_identity": pickup_identity}
    t0_wall = None if proc_start is None else proc_start + 1.0
    startup = {"t0": {"wall": t0_wall}, "phases": [], "residency": {}} if served_before == 0 else None
    return {"schema": constants.JOB_SCHEMA, "kind": "generate", "proc": proc, "startup": startup, "job": job,
            "failure": failure}


def failure_block(proc_uuid="p1", served_before=1, pickup=None, end=None, kind="cuda_oom", worker_id="worker-a"):
    """`failure` as ARCHITECTURE defines it (also the shape of a platform error carrying proc_uuid)."""
    return {"type": kind, "stage": "generate", "exc_type": "OutOfMemoryError", "message": "CUDA out of memory",
            "proc_uuid": proc_uuid, "jobs_served_before": served_before, "pickup_wall": pickup, "end_wall": end,
            "worker_id": worker_id}


def cold_cached_log():
    """A new process started 3 s after submit; the serving worker is seen RUNNING throughout."""
    log = Log()
    log.submit(0, T0)
    log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
    log.done(0, T0 + 28, output())
    return log


def warm_pair(since_prev):
    """Job 0 starts process p1; job 1 is served by the same process `since_prev` s after job 0 ended."""
    log = cold_cached_log()
    first_end = T0 + 27.0
    pickup = first_end + since_prev
    log.submit(1, pickup - 0.2, role="warm", prompt_idx=1)
    log.done(1, pickup + 2.5, output(served_before=1, pickup=pickup, since_prev=since_prev))
    return log


FIRST_END = T0 + 27.0  # where job 0 of cold_cached_log ends, on the worker clock: e of rules 2 and 3
PREV_PICKUP = T0 + 25.0  # job 0's pickup
# Log.label's idle timeout (5 s) + the shared tolerance: the scale-down window opens this long
# after the previous job's end (PROTOCOL 3.6 rules 2 and 3).
LIMIT_S = 5.0 + constants.IDLE_TOLERANCE_S
DUE_STOP = FIRST_END + LIMIT_S + constants.CLOCK_SLACK_S  # d = e + idle + IDLE_TOLERANCE_S + CLOCK_SLACK_S [AD3]


def at(offset):
    """FIRST_END + offset, rounded as the evidence rounds walls."""
    return round(FIRST_END + offset, 3)


def add_gap_poll(log, t, item):
    """One usable poll showing the serving worker: a status string, None for an empty worker list,
    "ABSENT" for a list holding only another (parked) worker, a row dict, or a list of rows."""
    if item is None:
        log.poll(t)
    elif item == "ABSENT":
        log.poll(t, worker("IDLE", wid="worker-b"))
    elif isinstance(item, dict):
        log.poll(t, item)
    elif isinstance(item, list):
        log.poll(t, *item)
    else:
        log.poll(t, worker(item))


def gap_log(gap_s=60.0, polls=(), submit_lead=0.5, since_prev=True, pickup_status=False):
    """Job 0 starts process p1 and ends at FIRST_END; job 1 is the same process `gap_s` later.

    `polls` are (seconds after FIRST_END, item) pairs, in add_gap_poll's terms. Job 1 is submitted
    `submit_lead` s before its pickup. Events enter the log in time order.
    """
    log = cold_cached_log()
    pickup = FIRST_END + gap_s
    submit = pickup - submit_lead
    timeline = sorted(((FIRST_END + offset, item) for offset, item in polls), key=lambda poll: poll[0])
    for t, item in timeline:
        if t < submit:
            add_gap_poll(log, t, item)
    log.submit(1, submit, prompt_idx=4)
    if pickup_status:
        log.status(submit + 0.1, 1, "IN_PROGRESS")
    for t, item in timeline:
        if t >= submit:
            add_gap_poll(log, t, item)
    log.done(1, pickup + 2.5, output(served_before=1, pickup=pickup, since_prev=gap_s if since_prev else None))
    return log


def gap_pair(gap_s=60.0, statuses=(), first_poll=3.0, step=5.0, since_prev=True):
    """gap_log with the serving worker's `statuses` at polls first_poll, first_poll + step, ...
    seconds into the gap; job 1 is submitted 0.5 s before its pickup."""
    return gap_log(gap_s, [(first_poll + i * step, status) for i, status in enumerate(statuses)], since_prev=since_prev)


def resumed_pair():
    """The usual FlashBoot resume: the stopped worker listed THROTTLED half-way through a 61 s gap."""
    log = warm_pair(61.0)
    log.poll(FIRST_END + 30.0, worker("THROTTLED"))
    return log


def forget_serving_worker(log):
    """Remove the last job's serving worker id: job_done.worker_id and the handler's pod id."""
    done = log.events[-1]
    done["worker_id"] = None
    done["output"]["proc"]["worker_id"] = None
    return log


def drop_submit(log, job_seq):
    log.events = [e for e in log.events if not (e["type"] == "submit" and e["job_seq"] == job_seq)]
    return log


def no_scale_down_pair(gap_s=60.0, step=5.0):
    """The serving worker listed RUNNING (no container clock) at every poll of the gap."""
    n = int((gap_s - 1.0 - 3.0) // step) + 1  # polls at +3, +3 + step, ... up to 1 s before pickup
    return gap_pair(gap_s, ["RUNNING"] * n, step=step)


def initializing_log(span_s, step=5.0):
    """The serving worker INITIALIZING in polls from submit + 5 s for `span_s`, then RUNNING; the
    container turns RUNNING at the first RUNNING poll and the process starts 1 s later."""
    log = Log()
    log.submit(0, T0)
    log.polls(T0 + 5, T0 + 5 + span_s, step, worker("INITIALIZING"))
    running_from = T0 + 5 + span_s + step
    log.polls(running_from, running_from + 15, step, worker("RUNNING"))
    log.done(0, running_from + 25, output(proc_start=running_from + 1.0, pickup=running_from + 20))
    return log


def counts(lab):
    gap_polls = lab.evidence["gap_polls"]
    return {key: gap_polls[key] for key in COUNT_KEYS}


def gap_counts(n, kept=0, scaled=0, before=0, unreliable=0):
    return {"n": n, "kept_alive": kept, "scaled_down": scaled, "neither": n - kept - scaled, "before_submit": before,
            "unreliable": unreliable}


# =============================================================================================
# Module shape


class OneLabelPerJob(unittest.TestCase):
    def test_one_label_per_job_done_in_log_order(self):
        labels = warm_pair(1.2).label()
        self.assertEqual([lab.job_seq for lab in labels], [0, 1])
        self.assertEqual([lab.job_id for lab in labels], ["job-0", "job-1"])

    def test_record_supports_attribute_and_mapping_access_and_is_json(self):
        lab = cold_cached_log().label()[0]
        self.assertEqual(lab["label"], lab.label)
        self.assertEqual(set(dict(lab)), {"job_seq", "job_id", "label", "modifiers", "evidence"})
        self.assertIsNone(lab.get("nope"))
        with self.assertRaises(KeyError):
            lab["nope"]
        json.dumps(lab.to_dict(), allow_nan=False)

    def test_imports_only_the_standard_library(self):
        # The labeller is a keyed module (ARCHITECTURE principle 5): standard library only.
        code = (
            "import sys; import s2zbench.labeller; "
            "print(sorted({m.split('.')[0] for m in sys.modules} - set(sys.stdlib_module_names) - {'s2zbench', '__main__'}))"
        )
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(root)!r}); {code}"],
                             capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "[]")

    def test_rejects_bad_idle_timeout_or_tolerance(self):
        with self.assertRaises(ValueError):
            L.label_jobs([], -1)
        with self.assertRaises(ValueError):
            L.label_jobs([], "5")
        with self.assertRaises(ValueError):
            L.label_jobs([], 5.0, tolerance_s=float("nan"))

    def test_shared_thresholds_come_from_constants_not_private_copies(self):
        for name in ("CAPACITY_WAIT_S", "UNEXPLAINED_DELAY_S", "MAX_POLL_GAP_S", "COLD_PULL_INITIALIZING_S",
                     "COLD_PULL_MIN_POLLS", "IDLE_TOLERANCE_S", "CLOCK_SLACK_S", "UPTIME_LAG_S",
                     "SCALE_DOWN_UNOBSERVED", "STATUS_UNRELIABLE", "NO_PICKUP"):
            self.assertFalse(hasattr(L, name), name)
        log = initializing_log(70.0)  # 15 INITIALIZING polls spanning 70 s
        self.assertEqual(log.label()[0].label, L.COLD_PULL)
        with mock.patch.object(constants, "COLD_PULL_INITIALIZING_S", 100.0):
            self.assertEqual(log.label()[0].label, L.COLD_CACHED)
        with mock.patch.object(constants, "COLD_PULL_MIN_POLLS", 16):
            self.assertEqual(log.label()[0].label, L.COLD_CACHED)
        undecided = gap_pair(statuses=["RUNNING"])
        with mock.patch.object(constants, "SCALE_DOWN_UNOBSERVED", "renamed_reason"):
            self.assertEqual(undecided.label()[1].evidence["reason"], "renamed_reason")
        never = Log()
        never.submit(0, T0)
        never.done(0, T0 + 60, None, worker_id=None, status="CANCELLED", delay_ms=None)
        with mock.patch.object(constants, "NO_PICKUP", "renamed_pickup"):
            self.assertEqual(never.label()[0].evidence["reason"], "renamed_pickup")
        # A container clock 50 s old is frozen at the default lag (45 s) and fresh at 60 s.
        frozen = gap_log(gap_s=120.0, polls=[(70.0, clocked("RUNNING", FIRST_END + 20.0))])
        self.assertEqual(frozen.label()[1].label, L.RESUMED)
        with mock.patch.object(constants, "UPTIME_LAG_S", 60.0):
            self.assertEqual(frozen.label()[1].label, L.KEPT_ALIVE)

    def test_labels_and_rule_texts_follow_protocol_v0_5(self):
        self.assertEqual(L.LABELS, ("WARM", "KEPT_ALIVE", "RESUMED", "PRE_STARTED", "COLD_PULL", "UNHEALTHY_RESTART",
                                    "COLD_CACHED", "UNLABELLED"))
        self.assertEqual([L.RULE_NUMBER[label] for label in L.LABELS], list(range(1, 9)))
        self.assertEqual(set(L.RULE_TEXT), set(L.LABELS))
        self.assertIn("rules 1-6", L.RULE_TEXT[L.COLD_CACHED])
        for label in (L.KEPT_ALIVE, L.RESUMED):
            self.assertIn("window poll", L.RULE_TEXT[label])
            self.assertIn("workerstate.window_decision", L.RULE_TEXT[label])
        self.assertIn("before this job's submit decides kept alive", L.RULE_TEXT[L.KEPT_ALIVE])
        self.assertIn("decides scaled down", L.RULE_TEXT[L.RESUMED])
        for name in ("COLD_PULL_MIN_POLLS", "COLD_PULL_INITIALIZING_S", "CLOCK_SLACK_S", "MAX_POLL_GAP_S"):
            self.assertIn(name, L.RULE_TEXT[L.COLD_PULL])
        for reason in (constants.NO_PICKUP, constants.SCALE_DOWN_UNOBSERVED, constants.STATUS_UNRELIABLE):
            self.assertIn(reason, L.RULE_TEXT[L.UNLABELLED])
        self.assertFalse(any("system log" in text for text in L.RULE_TEXT.values()))

    def test_default_tolerance_is_the_shared_idle_tolerance(self):
        lab = warm_pair(5.0 + constants.IDLE_TOLERANCE_S).label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.evidence["numbers"]["limit_s"], 5.0 + constants.IDLE_TOLERANCE_S)

    def test_evidence_keys(self):
        lab = cold_cached_log().label()[0]
        self.assertEqual(list(lab.evidence), ["rule", "rule_text", "numbers", "reason", "checks", "identity", "times",
                                              "polls", "container", "gap_polls", "waits", "modifiers"])
        self.assertEqual(list(lab.evidence["waits"]), WAIT_KEYS)
        self.assertEqual(list(lab.evidence["container"]), CONTAINER_KEYS)

    def test_the_syslog_machinery_is_gone(self):
        # v0.5 removes rule 5's system-log clause and the machinery that read `syslog` events [M3].
        for name in ("PULL_MARKERS",):
            self.assertFalse(hasattr(L, name), name)
        log = cold_cached_log()
        log.add("syslog", T0 + 30, worker_id="worker-a", entries=[
            {"ts": T0 + 1.0, "source": "system", "line": "layer0001: Pulling fs layer"},
            {"ts": T0 + 2.0, "source": "system", "line": "layer0001: Pull complete"},
        ])
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertNotIn("syslog", lab.evidence)
        self.assertNotIn("syslog_pull_lines", lab.evidence["checks"][4])


# =============================================================================================
# Each label (v0.4 behaviour that v0.5 keeps, with v0.5's window and pull rules)


class EachLabel(unittest.TestCase):
    def test_warm(self):
        lab = warm_pair(1.2).label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.modifiers, [])
        nums = lab.evidence["numbers"]
        self.assertEqual(lab.evidence["rule"], 1)
        self.assertEqual(nums["gap_s"], 1.2)
        self.assertEqual(nums["limit_s"], 7.0)
        self.assertEqual(nums["gap_source"], "output.job.since_prev_job_end_s")
        self.assertTrue(nums["proven_warm"])
        self.assertIsNone(lab.evidence["gap_polls"])

    def test_warm_at_exactly_idle_plus_tolerance(self):
        self.assertEqual(warm_pair(7.0).label()[1].label, L.WARM)

    def test_resumed(self):
        lab = resumed_pair().label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(lab.evidence["rule"], 3)
        self.assertEqual(lab.evidence["numbers"]["gap_s"], 61.0)
        self.assertEqual([c["result"] for c in lab.evidence["checks"]], ["no", "no", "match"])
        self.assertEqual(counts(lab), gap_counts(1, scaled=1))
        self.assertIsNone(lab.evidence["gap_polls"]["note"])

    def test_a_long_gap_without_polls_is_not_resumed_on_the_gap_alone(self):
        lab = warm_pair(61.0).label()[1]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["reason"], constants.SCALE_DOWN_UNOBSERVED)

    def test_idle_timeout_comes_from_the_caller(self):
        self.assertEqual(warm_pair(61.0).label(idle_timeout_s=600.0)[1].label, L.WARM)

    def test_warm_gap_from_the_log_when_the_handler_gap_is_missing(self):
        log = warm_pair(1.5)
        log.events[-1]["output"]["job"]["since_prev_job_end_s"] = None
        lab = log.label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.evidence["numbers"]["gap_s"], 1.5)
        self.assertIn("previous job's end_wall", lab.evidence["numbers"]["gap_source"])

    def test_pre_started(self):
        log = Log()
        log.submit(0, T0)
        log.done(0, T0 + 2, output(proc_start=T0 - 30.0, pickup=T0 + 0.5))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.PRE_STARTED)
        self.assertEqual(lab.evidence["numbers"]["lead_s"], 30.0)
        self.assertEqual(lab.evidence["numbers"]["tolerance_s"], 2.0)

    def test_process_started_within_tolerance_before_submit_is_not_pre_started(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        log.done(0, T0 + 28, output(proc_start=T0 - 1.5))
        self.assertEqual(log.label()[0].label, L.COLD_CACHED)

    def test_a_70_s_initializing_run_is_cold_pull(self):
        lab = initializing_log(70.0).label()[0]
        self.assertEqual(lab.label, L.COLD_PULL)
        nums = lab.evidence["numbers"]
        self.assertEqual(nums["initializing_run_s"], 70.0)
        self.assertEqual(nums["initializing_run_polls"], 15)
        self.assertEqual(nums["initializing_run_from_wall"], T0 + 5)
        self.assertEqual(nums["initializing_run_to_wall"], T0 + 75)
        self.assertEqual(nums["proc_start_minus_last_s"], 6.0)
        self.assertEqual(nums["latest_poll_wall"], T0 + 81.0 - constants.CLOCK_SLACK_S)
        self.assertEqual(nums["threshold_s"], constants.COLD_PULL_INITIALIZING_S)
        self.assertEqual(nums["min_polls"], constants.COLD_PULL_MIN_POLLS)
        self.assertEqual(nums["max_lead_s"], constants.MAX_POLL_GAP_S)
        self.assertNotIn("why", nums)
        self.assertEqual(lab.modifiers, [])
        self.assertEqual(lab.evidence["waits"]["initializing_s"]["lo"], 70.0)

    def test_initializing_run_threshold_is_inclusive(self):
        self.assertEqual(initializing_log(60.0).label()[0].label, L.COLD_PULL)
        short = initializing_log(55.0).label()[0]
        self.assertEqual(short.label, L.COLD_CACHED)
        self.assertEqual(short.evidence["checks"][4], {
            "rule": 5, "label": L.COLD_PULL, "result": "no", "initializing_run_s": 55.0, "initializing_run_polls": 12,
            "proc_start_minus_last_s": 6.0, "threshold_s": 60.0, "min_polls": 4, "max_lead_s": 90.0,
            "why": "the longest INITIALIZING stretch spans 55.000 s, less than COLD_PULL_INITIALIZING_S (60 s)"})

    def test_initializing_before_submit_does_not_count(self):
        log = Log()
        log.polls(T0 - 60, T0 - 5, 5, worker("INITIALIZING"))
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("INITIALIZING"))
        log.polls(T0 + 25, T0 + 40, 5, worker("RUNNING"))
        log.done(0, T0 + 50, output(proc_start=T0 + 26.0, pickup=T0 + 45.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["polls"]["initializing_run_s"], 15.0)

    def test_an_unobserved_gap_breaks_an_initializing_run(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("INITIALIZING"))
        log.poll(T0 + 100, worker("INITIALIZING"))  # 95 s later, nothing seen in between
        log.polls(T0 + 105, T0 + 115, 5, worker("RUNNING"))
        log.done(0, T0 + 125, output(proc_start=T0 + 106.0, pickup=T0 + 120.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)  # not COLD_PULL: the hole leaves rules 5-7 without evidence
        self.assertIn("unobserved", lab.evidence["reason"])
        self.assertEqual(lab.evidence["polls"]["initializing_run_s"], 0.0)

    def test_unhealthy_restart_from_an_unhealthy_poll(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("RUNNING"))
        log.poll(T0 + 10, worker("UNHEALTHY"))
        log.polls(T0 + 15, T0 + 30, 5, worker("RUNNING"))
        log.done(0, T0 + 40, output(proc_start=T0 + 16.0, pickup=T0 + 35.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNHEALTHY_RESTART)
        self.assertEqual(lab.evidence["numbers"]["unhealthy_polls"], 1)
        self.assertEqual(lab.evidence["waits"]["unhealthy_s"], {"lo": 0.0, "mid": 5.0, "hi": 10.0})

    def test_unhealthy_restart_from_a_second_start_after_submit(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("RUNNING", startedAt=clock.utc_iso(T0 + 3.0)))
        log.poll(T0 + 10, worker("RUNNING", uptimeSeconds=7))  # no startedAt: 10 - 7 = +3
        log.poll(T0 + 15, worker("RUNNING", startedAt=clock.utc_iso(T0 + 13.0)))
        log.poll(T0 + 20, worker("RUNNING", uptimeSeconds=7))
        log.done(0, T0 + 30, output(proc_start=T0 + 14.0, pickup=T0 + 25.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNHEALTHY_RESTART)
        restart = lab.evidence["numbers"]["restart"]
        self.assertEqual(restart["first_start_wall"], T0 + 3.0)
        self.assertEqual(restart["second_start_wall"], T0 + 13.0)

    def test_the_first_start_after_submit_is_not_a_restart(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 2, worker("IDLE", startedAt=clock.utc_iso(T0 - 500.0)))  # the previous worker run
        log.poll(T0 + 5, worker("RUNNING", startedAt=clock.utc_iso(T0 + 4.0)))
        log.polls(T0 + 10, T0 + 20, 5, worker("RUNNING", startedAt=clock.utc_iso(T0 + 4.0)))
        log.done(0, T0 + 30, output(proc_start=T0 + 5.0, pickup=T0 + 25.0))
        self.assertEqual(log.label()[0].label, L.COLD_CACHED)

    def test_a_pulls_started_at_reset_at_the_container_start_is_no_restart(self):
        # Under v0.5's container clock a pulling row shows startedAt = the pull start, reset when the
        # container starts. A pull seen in only three polls misses rule 5, and must then stay
        # COLD_CACHED: rule 6 reads starts only from rows that show a running container, as v0.4's
        # rows did (RUNNING and UNHEALTHY).
        log = Log()
        log.submit(0, T0)
        for t in (5, 35, 65):
            log.poll(T0 + t, clocked("INITIALIZING", T0 + t - 1.0, started=T0 + 3.0))
        for t in (75, 80):
            log.poll(T0 + t, clocked("RUNNING", T0 + t - 1.0, started=T0 + 70.0))
        log.done(0, T0 + 95, output(proc_start=T0 + 71.0, pickup=T0 + 90.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["checks"][5], {"rule": 6, "label": L.UNHEALTHY_RESTART, "result": "no",
                                                     "unhealthy_polls": 0, "restart": None})

    def test_a_frozen_or_parked_clock_is_no_start_but_a_running_boot_is(self):
        def lab_with(first_row):
            log = Log()
            log.submit(0, T0)
            log.poll(T0 + 5, first_row)
            log.polls(T0 + 25, T0 + 35, 5, clocked("RUNNING", T0 + 24.0, started=T0 + 20.0))
            log.done(0, T0 + 45, output(proc_start=T0 + 21.0, pickup=T0 + 40.0))
            return log.label()[0]

        for status in ("THROTTLED", "IDLE", "INITIALIZING"):
            with self.subTest(status=status):
                self.assertEqual(lab_with(clocked(status, T0 + 4.0, started=T0 + 2.0)).label, L.COLD_CACHED)
        for status in ("RUNNING", "SUSPENDED"):  # a failed boot listed RUNNING, or in a status outside the set
            with self.subTest(status=status):
                lab = lab_with(clocked(status, T0 + 4.0, started=T0 + 2.0))
                self.assertEqual(lab.label, L.UNHEALTHY_RESTART)
                self.assertEqual(lab.evidence["numbers"]["restart"]["second_start_wall"], T0 + 20.0)

    def test_a_started_at_that_is_not_an_rfc_3339_string_is_no_start_estimate(self):
        # workerstate.parse_started_at reads only strings: an epoch number is no startedAt [S1].
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("RUNNING", startedAt=T0 + 3.0))
        log.poll(T0 + 15, worker("RUNNING", startedAt=T0 + 13.0))
        log.done(0, T0 + 30, output(proc_start=T0 + 14.0, pickup=T0 + 25.0))
        self.assertEqual(log.label()[0].label, L.COLD_CACHED)

    def test_cold_cached(self):
        lab = cold_cached_log().label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [])
        self.assertEqual(lab.evidence["rule"], 7)
        self.assertEqual(lab.evidence["numbers"]["lead_s"], -3.0)
        self.assertEqual(lab.evidence["numbers"]["serving_statuses"], ["RUNNING"])


# =============================================================================================
# Rules 2 and 3 [M1, AD3, AD36]


class KeptAlive(unittest.TestCase):
    """Rule 2 [AD3]: no window poll decides scaled down, and at least one window poll before this
    job's submit decides kept alive; polls that decide nothing do not block it."""

    def test_running_polls_throughout_are_kept_alive(self):
        lab = no_scale_down_pair().label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(lab.evidence["rule"], 2)
        self.assertIsNone(lab.evidence["reason"])
        # Polls at +3, +8, ... +58: the one at +3 lies in the first idle timeout + tolerance (7 s)
        # and decides nothing; the other 11 are window polls, all before the submit at +59.5.
        self.assertEqual(counts(lab), gap_counts(11, kept=11, before=11))
        gap_polls = lab.evidence["gap_polls"]
        self.assertIsNone(gap_polls["note"])
        self.assertEqual(gap_polls["due_stop_wall"], DUE_STOP)
        self.assertIsNone(gap_polls["late_stop_s"])
        self.assertEqual([c["result"] for c in lab.evidence["checks"]], ["no", "match"])
        nums = lab.evidence["numbers"]
        self.assertEqual((nums["gap_s"], nums["limit_s"]), (60.0, LIMIT_S))
        self.assertEqual(nums["gap_window_wall"], [FIRST_END, FIRST_END + 60.0])
        self.assertEqual(nums["scale_down_window_wall"], [FIRST_END + LIMIT_S, FIRST_END + 60.0])
        self.assertEqual(nums["gap_serving_statuses"], ["RUNNING"])
        self.assertEqual((nums["gap_failed_polls"], nums["scale_down_failed_polls"], nums["gap_polls_serving_unknown"]),
                         (0, 0, 0))
        self.assertEqual(lab.modifiers, [])

    def test_the_slow_poll_cadence_is_enough(self):
        # Slow polls are drawn 20-40 s apart [AD61]: any of them before the submit decides.
        for gap_s, step in ((3600.0, 30.0), (3600.0, 40.0), (3600.0, 20.0), (60.0, 30.0)):
            with self.subTest(gap_s=gap_s, step=step):
                lab = no_scale_down_pair(gap_s=gap_s, step=step).label()[1]
                n = sum(1 for i in range(1000) if LIMIT_S < 3.0 + i * step < gap_s - 1.0 + 1e-9)
                self.assertEqual(lab.label, L.KEPT_ALIVE)
                self.assertEqual(counts(lab), gap_counts(n, kept=n, before=n))

    def test_a_poll_inside_the_idle_timeout_decides_nothing(self):
        # THROTTLED 6.5 s into the gap, before the idle timeout + tolerance ran out, is no evidence of
        # a scale-down, so the RUNNING window polls keep the job KEPT_ALIVE.
        polls = [(6.5, "THROTTLED")] + [(8.0 + 5 * i, "RUNNING") for i in range(11)]
        lab = gap_log(polls=polls).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(counts(lab), gap_counts(11, kept=11, before=11))
        self.assertEqual(lab.evidence["numbers"]["gap_serving_statuses"], ["THROTTLED", "RUNNING"])  # the whole gap

    def test_running_polls_after_the_submit_decide_nothing(self):
        # Submitted at +60, picked up at +70: polls at +10 ... +50 decide kept alive before the
        # submit, the poll exactly at +60 decides kept alive but is not before it, and +65 comes
        # after it, where a resumed worker runs too, so it decides nothing.
        polls = [(10.0 * i, "RUNNING") for i in range(1, 7)] + [(65.0, "RUNNING")]
        lab = gap_log(gap_s=70.0, polls=polls, submit_lead=10.0).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(counts(lab), gap_counts(7, kept=6, before=5))
        self.assertEqual([d["decision"] for d in lab.evidence["gap_polls"]["decisions"]], [KEPT] * 6 + [None])

    def test_the_window_follows_the_callers_idle_timeout(self):
        # THROTTLED at +15 lies in the window with a 5 s idle timeout (it opens at +7), but in the
        # first idle timeout + tolerance with a 20 s one (it opens at +22).
        polls = [(15.0, "THROTTLED")] + [(25.0 + 5 * i, "RUNNING") for i in range(7)]
        log = gap_log(polls=polls)
        self.assertEqual(log.label(idle_timeout_s=5.0)[1].label, L.RESUMED)
        lab = log.label(idle_timeout_s=20.0)[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(lab.evidence["numbers"]["scale_down_window_wall"], [FIRST_END + 22.0, FIRST_END + 60.0])
        self.assertEqual(lab.evidence["gap_polls"]["due_stop_wall"], FIRST_END + 20.0 + 2.0 + 5.0)
        self.assertEqual(counts(lab), gap_counts(7, kept=7, before=7))

    def test_a_kept_alive_start_is_followed_by_warm_jobs(self):
        log = no_scale_down_pair()
        pickup = FIRST_END + 60.0 + 2.0 + 1.0  # job 1 ends 2 s after pickup; job 2 a second later
        log.submit(2, pickup - 0.2, role="warm", prompt_idx=5)
        log.done(2, pickup + 2.5, output(served_before=2, pickup=pickup, since_prev=1.0))
        self.assertEqual([lab.label for lab in log.label()], [L.COLD_CACHED, L.KEPT_ALIVE, L.WARM])

    def test_idle_polls_decide_nothing_and_do_not_block_kept_alive(self):
        # AD3 replaces v0.5's first form, under which an IDLE window poll blocked KEPT_ALIVE (and
        # v0.4's, under which it made the job RESUMED): RunPod gives IDLE both meanings.
        statuses = ["RUNNING"] * 5 + ["IDLE"] + ["RUNNING"] * 6  # the IDLE poll is 28 s into the gap
        lab = gap_pair(statuses=statuses).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(counts(lab), gap_counts(11, kept=10, before=10))
        idle = [d for d in lab.evidence["gap_polls"]["decisions"] if d["status"] == "IDLE"]
        self.assertEqual(idle, [{"t_recv": at(28.0), "decision": None, "status": "IDLE", "clock_age_s": None,
                                 "ct_minus_e_s": None, "late_stop_s": None}])

    def test_a_status_outside_the_known_set_decides_nothing(self):
        for odd in ("SUSPENDED", None, 7):
            with self.subTest(status=odd):
                lab = gap_log(polls=[(20.0, worker(odd)), (30.0, "RUNNING")]).label()[1]
                self.assertEqual(lab.label, L.KEPT_ALIVE)
                self.assertEqual(counts(lab), gap_counts(2, kept=1, before=1))

    def test_a_fresh_clock_past_the_due_stop_is_kept_alive_whatever_the_status(self):
        # Step 1 [AD3]: a container clock refreshed after the due stop shows the container ran on,
        # even on a row listed IDLE.
        lab = gap_log(polls=[(22.0, clocked("IDLE", FIRST_END + 20.0))]).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(lab.evidence["gap_polls"]["decisions"], [
            {"t_recv": at(22.0), "decision": KEPT, "status": "IDLE", "clock_age_s": 2.0, "ct_minus_e_s": 20.0,
             "late_stop_s": None}])

    def test_a_fresh_clock_at_or_before_the_due_stop_decides_nothing(self):
        # d = e + 12 s: a clock read at e + 15 that ends exactly there may be a worker stopping on time.
        lab = gap_log(polls=[(15.0, clocked("RUNNING", DUE_STOP))]).label()[1]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(counts(lab), gap_counts(1))
        later = gap_log(polls=[(15.0, clocked("RUNNING", DUE_STOP + 0.5))]).label()[1]
        self.assertEqual(later.label, L.KEPT_ALIVE)


class Resumed(unittest.TestCase):
    """Rule 3 [AD3, AD36]: at least one window poll decides scaled down."""

    def test_one_scaled_down_poll_in_the_window_makes_it_resumed(self):
        for odd in ("THROTTLED", "ABSENT", None, "INITIALIZING", "UNHEALTHY"):
            with self.subTest(odd=odd):
                statuses = ["RUNNING"] * 5 + [odd] + ["RUNNING"] * 6  # the odd poll is 28 s into the gap
                lab = gap_pair(statuses=statuses).label()[1]
                self.assertEqual(lab.label, L.RESUMED)
                self.assertEqual(lab.evidence["rule"], 3)
                self.assertIsNone(lab.evidence["reason"])
                self.assertEqual(counts(lab), gap_counts(11, kept=10, scaled=1, before=10))
                check = lab.evidence["checks"][1]
                self.assertEqual((check["rule"], check["label"], check["result"]), (2, L.KEPT_ALIVE, "no"))
                self.assertEqual(check["why"], "1 of 11 window polls decide scaled down")
                self.assertEqual((check["kept_alive"], check["scaled_down"], check["before_submit"]), (10, 1, 10))
                self.assertEqual(lab.evidence["checks"][2]["result"], "match")

    def test_a_scale_down_after_the_idle_timeout_is_resumed(self):
        # RUNNING through the idle timeout, then parked rows flapping, then RUNNING again.
        statuses = ["RUNNING"] + ["IDLE", "THROTTLED", "INITIALIZING"] * 3 + ["IDLE", "RUNNING"]
        lab = gap_pair(statuses=statuses).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(counts(lab), gap_counts(11, kept=1, scaled=6, before=1))
        self.assertEqual(lab.evidence["numbers"]["gap_serving_statuses"][:2], ["RUNNING", "IDLE"])

    def test_a_scaled_down_poll_after_the_submit_still_counts(self):
        # A worker re-initialising between the submit (+60) and the pickup (+70) had scaled down,
        # whatever the polls before the submit showed.
        cases = {
            "after RUNNING polls": ([(10.0 * i, "RUNNING") for i in range(1, 6)] + [(65.0, "INITIALIZING")],
                                    gap_counts(6, kept=5, scaled=1, before=5)),
            "with no poll before the submit": ([(3.0, "RUNNING"), (65.0, "INITIALIZING")], gap_counts(1, scaled=1)),
        }
        for name, (polls, expected) in cases.items():
            with self.subTest(name):
                lab = gap_log(gap_s=70.0, polls=polls, submit_lead=10.0).label()[1]
                self.assertEqual(lab.label, L.RESUMED)
                self.assertEqual(counts(lab), expected)

    def test_resumed_needs_no_submit_time(self):
        lab = drop_submit(gap_pair(statuses=["RUNNING", "RUNNING", "THROTTLED"]), 1).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        # Without the submit every poll counts as after it: RUNNING decides nothing.
        self.assertEqual(counts(lab), {"n": 2, "kept_alive": 0, "scaled_down": 1, "neither": 1, "before_submit": None,
                                       "unreliable": 0})

    def test_a_frozen_clock_decides_scaled_down_and_records_a_late_stop(self):
        # Step 1 [AD3]: a clock not refreshed for more than the uptime lag (45 s) belongs to a
        # stopped container. Its last value lies 3 s after e + idle: the stop came 3 s late.
        lab = gap_log(gap_s=120.0, polls=[(70.0, clocked("IDLE", FIRST_END + 8.0))]).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(lab.evidence["gap_polls"]["late_stop_s"], 3.0)
        self.assertEqual(lab.evidence["gap_polls"]["decisions"], [
            {"t_recv": at(70.0), "decision": SCALED, "status": "IDLE", "clock_age_s": 62.0, "ct_minus_e_s": 8.0,
             "late_stop_s": 3.0}])

    def test_a_frozen_clock_from_an_on_time_stop_records_no_late_stop(self):
        for ct_offset in (5.0, 4.0):  # at or before e + idle
            with self.subTest(ct_offset=ct_offset):
                lab = gap_log(gap_s=120.0, polls=[(70.0, clocked("IDLE", FIRST_END + ct_offset))]).label()[1]
                self.assertEqual(lab.label, L.RESUMED)
                self.assertIsNone(lab.evidence["gap_polls"]["late_stop_s"])

    def test_a_clock_on_a_throttled_row_decides_scaled_down_even_when_fresh(self):
        # AD36: a stopped worker stays listed THROTTLED with its frozen clock, which reads as fresh
        # for the uptime lag. On a row listed IDLE the same clock decides kept alive.
        row = clocked("THROTTLED", FIRST_END + 30.0)
        lab = gap_log(polls=[(35.0, row)]).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(lab.evidence["gap_polls"]["late_stop_s"], 25.0)
        self.assertEqual(lab.evidence["gap_polls"]["decisions"], [
            {"t_recv": at(35.0), "decision": SCALED, "status": "THROTTLED", "clock_age_s": 5.0, "ct_minus_e_s": 30.0,
             "late_stop_s": 25.0}])
        idle = gap_log(polls=[(35.0, clocked("IDLE", FIRST_END + 30.0))]).label()[1]
        self.assertEqual(idle.label, L.KEPT_ALIVE)

    def test_a_lost_clock_decides_scaled_down(self):
        # Step 2 [AD3]: the row showed a container clock while job 0 ran (after its pickup), and a
        # running container keeps its clock, so a window poll without one shows a scale-down.
        lost = gap_log(polls=[(-1.0, clocked("RUNNING", FIRST_END - 1.0)), (20.0, "RUNNING")]).label()[1]
        self.assertEqual(lost.label, L.RESUMED)
        self.assertEqual(lost.evidence["numbers"]["prev_pickup_wall"], PREV_PICKUP)
        self.assertEqual(lost.evidence["numbers"]["prev_pickup_source"], "the previous job's pickup_wall")
        kept = gap_log(polls=[(20.0, "RUNNING")]).label()[1]
        self.assertEqual(kept.label, L.KEPT_ALIVE)

    def test_a_clock_in_the_idle_timeout_counts_for_the_lost_clock_step(self):
        lab = gap_log(polls=[(3.0, clocked("RUNNING", FIRST_END + 3.0)), (20.0, "RUNNING")]).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(counts(lab), gap_counts(1, scaled=1))

    def test_a_clock_before_the_previous_pickup_does_not_count(self):
        log = gap_log(polls=[(20.0, "RUNNING")])
        log.poll(PREV_PICKUP - 5.0, clocked("RUNNING", PREV_PICKUP - 6.0))
        self.assertEqual(log.label()[1].label, L.KEPT_ALIVE)

    def test_a_clock_seen_only_after_the_window_poll_does_not_count(self):
        lab = gap_log(polls=[(20.0, "RUNNING"), (40.0, clocked("RUNNING", FIRST_END + 38.0))]).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(counts(lab), gap_counts(2, kept=2, before=2))

    def test_a_clock_at_the_same_instant_is_not_an_earlier_one(self):
        # Step 2 reads polls "before t_recv": two answers received at the same instant are not
        # earlier than each other. The clocked one is fresh and not past d, so it decides nothing.
        log = gap_log(polls=[(20.0, clocked("RUNNING", FIRST_END + 11.0))])
        log.poll(FIRST_END + 20.0, worker("RUNNING"))
        lab = log.label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual([d["decision"] for d in lab.evidence["gap_polls"]["decisions"]], [None, KEPT])

    def test_without_the_previous_job_its_end_starts_the_lost_clock_search(self):
        # The previous job is not in the log, so its pickup is unknown: a clock seen before e no
        # longer counts, one seen after e still does.
        def lab_with(clock_offset):
            log = Log()
            pickup = T0 + 200.0
            e = pickup - 60.0
            log.poll(e + clock_offset, clocked("RUNNING", e + clock_offset - 1.0))
            log.poll(e + 20.0, worker("RUNNING"))
            log.submit(4, pickup - 0.5, role="start", episode=2)
            log.done(4, pickup + 3.0, output(served_before=3, pickup=pickup, since_prev=60.0))
            return log.label()[0]

        before = lab_with(-1.0)
        self.assertEqual(before.label, L.KEPT_ALIVE)
        self.assertEqual(before.evidence["numbers"]["prev_pickup_source"],
                         "the previous job's end (its pickup_wall is not in the log)")
        self.assertEqual(lab_with(3.0).label, L.RESUMED)


class LateStopAndDecisions(unittest.TestCase):
    """evidence.gap_polls' AD3 and AD36 additions: due_stop_wall, late_stop_s and decisions."""

    def mixed_log(self):
        polls = [
            (3.0, "RUNNING"),  # in the first idle timeout + tolerance: not a window poll
            (10.0, clocked("RUNNING", FIRST_END + 9.0)),  # fresh, not past d = e + 12: decides nothing
            (30.0, clocked("RUNNING", FIRST_END + 29.0)),  # fresh, past d: kept alive
            (60.0, clocked("THROTTLED", FIRST_END + 31.0)),  # THROTTLED with a clock: scaled down, 26 s late
            (100.0, "IDLE"),  # no clock now, one since the previous pickup: scaled down
            (119.8, "RUNNING"),  # after the submit, still no clock: scaled down stands
        ]
        return gap_log(gap_s=120.0, polls=polls)

    def test_each_window_poll_is_listed_in_time_order_with_its_fields(self):
        lab = self.mixed_log().label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(lab.evidence["gap_polls"]["decisions"], [
            {"t_recv": at(10.0), "decision": None, "status": "RUNNING", "clock_age_s": 1.0, "ct_minus_e_s": 9.0,
             "late_stop_s": None},
            {"t_recv": at(30.0), "decision": KEPT, "status": "RUNNING", "clock_age_s": 1.0, "ct_minus_e_s": 29.0,
             "late_stop_s": None},
            {"t_recv": at(60.0), "decision": SCALED, "status": "THROTTLED", "clock_age_s": 29.0, "ct_minus_e_s": 31.0,
             "late_stop_s": 26.0},
            {"t_recv": at(100.0), "decision": SCALED, "status": "IDLE", "clock_age_s": None, "ct_minus_e_s": None,
             "late_stop_s": None},
            {"t_recv": at(119.8), "decision": SCALED, "status": "RUNNING", "clock_age_s": None, "ct_minus_e_s": None,
             "late_stop_s": None},
        ])
        self.assertEqual(counts(lab), gap_counts(5, kept=1, scaled=3, before=1))
        self.assertEqual(lab.evidence["gap_polls"]["late_stop_s"], 26.0)

    def test_a_poll_that_does_not_list_the_serving_worker_has_no_status(self):
        lab = gap_log(polls=[(20.0, "ABSENT"), (25.0, None)]).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual([(d["decision"], d["status"]) for d in lab.evidence["gap_polls"]["decisions"]],
                         [(SCALED, None), (SCALED, None)])

    def test_the_largest_late_stop_is_reported(self):
        polls = [(60.0, clocked("IDLE", FIRST_END + 8.0)), (70.0, clocked("THROTTLED", FIRST_END + 13.0))]
        lab = gap_log(gap_s=120.0, polls=polls).label()[1]
        self.assertEqual([d["late_stop_s"] for d in lab.evidence["gap_polls"]["decisions"]], [3.0, 8.0])
        self.assertEqual(lab.evidence["gap_polls"]["late_stop_s"], 8.0)

    def test_the_due_stop_is_e_plus_idle_plus_tolerance_plus_clock_slack(self):
        for idle in (5.0, 600.0):
            with self.subTest(idle=idle):
                lab = gap_log(gap_s=idle + 60.0, polls=[(idle + 30.0, "THROTTLED")]).label(idle_timeout_s=idle)[1]
                self.assertEqual(lab.evidence["gap_polls"]["due_stop_wall"],
                                 FIRST_END + idle + constants.IDLE_TOLERANCE_S + constants.CLOCK_SLACK_S)


class WindowDecisionsUseWorkerstate(unittest.TestCase):
    """ARCHITECTURE: each window poll decides through workerstate.window_decision with the run's
    uptime lag, and statuses and clocks are read only through workerstate [AD3]."""

    def test_every_window_poll_is_decided_by_window_decision_with_the_documented_arguments(self):
        log = no_scale_down_pair()
        with mock.patch.object(workerstate, "window_decision", wraps=workerstate.window_decision) as spy:
            lab = log.label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(spy.call_count, 11)
        times = [call.args[1] for call in spy.call_args_list]
        self.assertEqual(times, [FIRST_END + 8.0 + 5 * i for i in range(11)])
        for call in spy.call_args_list:
            self.assertEqual(call.args[0]["id"], "worker-a")
            self.assertEqual(call.kwargs, {"due_stop": DUE_STOP, "prev_end_plus_idle": FIRST_END + 5.0,
                                           "had_clock_since_prev_pickup": False, "lag_s": constants.UPTIME_LAG_S,
                                           "after_submit": False})

    def test_the_row_is_none_when_the_serving_worker_is_not_listed(self):
        log = gap_log(polls=[(20.0, "ABSENT"), (25.0, None)])
        with mock.patch.object(workerstate, "window_decision", wraps=workerstate.window_decision) as spy:
            log.label()
        self.assertEqual([call.args[0] for call in spy.call_args_list], [None, None])

    def test_after_submit_is_true_for_polls_after_the_submit(self):
        polls = [(10.0, "RUNNING"), (60.0, "RUNNING"), (65.0, "RUNNING")]  # the submit is at +60
        log = gap_log(gap_s=70.0, polls=polls, submit_lead=10.0)
        with mock.patch.object(workerstate, "window_decision", wraps=workerstate.window_decision) as spy:
            log.label()
        self.assertEqual([call.kwargs["after_submit"] for call in spy.call_args_list], [False, False, True])

    def test_the_runs_uptime_lag_reaches_window_decision(self):
        # A clock 50 s old: frozen at the default lag, fresh at the run's 60 s.
        polls = [(70.0, clocked("RUNNING", FIRST_END + 20.0))]
        self.assertEqual(gap_log(gap_s=120.0, polls=polls).label()[1].label, L.RESUMED)
        log = with_run_start(gap_log(gap_s=120.0, polls=polls), rule_constants={"uptime_lag_s": 60.0})
        with mock.patch.object(workerstate, "window_decision", wraps=workerstate.window_decision) as spy:
            lab = log.label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual({call.kwargs["lag_s"] for call in spy.call_args_list}, {60.0})
        self.assertEqual(lab.evidence["numbers"]["uptime_lag_s"], 60.0)

    def test_a_malformed_run_uptime_lag_falls_back_to_the_constant(self):
        polls = [(70.0, clocked("RUNNING", FIRST_END + 20.0))]
        for value in ("60", -1.0, None, True, float("inf")):
            with self.subTest(value=value):
                log = with_run_start(gap_log(gap_s=120.0, polls=polls), rule_constants={"uptime_lag_s": value})
                lab = log.label()[1]
                self.assertEqual(lab.label, L.RESUMED)
                self.assertEqual(lab.evidence["numbers"]["uptime_lag_s"], constants.UPTIME_LAG_S)

    def test_statuses_are_read_through_workerstate(self):
        lab = gap_log(polls=[(20.0, worker(" throttled "))]).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(lab.evidence["gap_polls"]["decisions"][0]["status"], "THROTTLED")


class ScaleDownUnobserved(unittest.TestCase):
    """When the window decides neither rule 2 nor rule 3, the job is UNLABELLED with reason
    constants.SCALE_DOWN_UNOBSERVED (or status_unreliable, see StatusUnreliable), and the note says why."""

    def assert_unobserved(self, lab, note_fragment, reason=constants.SCALE_DOWN_UNOBSERVED):
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["rule"], 8)
        self.assertEqual(lab.evidence["reason"], reason)
        gap_polls = lab.evidence["gap_polls"]
        self.assertEqual(list(gap_polls), GAP_POLL_KEYS)
        self.assertIn(note_fragment, gap_polls["note"])
        self.assertTrue(gap_polls["note"].endswith(f"; the polls decide neither KEPT_ALIVE nor RESUMED ({reason})"))
        # The walk stops at rule 2: the polls show neither that the worker kept running nor that
        # it scaled down.
        check = lab.evidence["checks"][-1]
        self.assertEqual({k: check[k] for k in ("rule", "label", "result", "reason", "note")},
                         {"rule": 2, "label": L.KEPT_ALIVE, "result": "not evaluable", "reason": reason,
                          "note": gap_polls["note"]})
        return gap_polls

    def test_running_only_inside_the_idle_timeout_is_unobserved(self):
        # One RUNNING poll 3 s into the gap, where a worker that scales down on time still runs.
        lab = gap_pair(statuses=["RUNNING"]).label()[1]
        gap_polls = self.assert_unobserved(lab, "no usable workers poll fell strictly inside the scale-down window")
        self.assertEqual(counts(lab), gap_counts(0))
        self.assertIn("polls in the first idle timeout + tolerance of the gap (1 usable) decide nothing",
                      gap_polls["note"])
        self.assertEqual(lab.evidence["checks"][0], {"rule": 1, "label": L.WARM, "result": "no", "gap_s": 60.0,
                                                     "limit_s": LIMIT_S})
        self.assertNotIn("rule_reason", lab.evidence["checks"][-1])
        self.assertEqual(lab.evidence["rule_text"], L.RULE_TEXT[L.UNLABELLED])
        self.assertEqual(lab.evidence["numbers"]["gap_serving_statuses"], ["RUNNING"])

    def test_a_scaled_down_status_only_inside_the_idle_timeout_is_not_resumed(self):
        for odd in ("IDLE", "THROTTLED", "ABSENT", None, "INITIALIZING"):
            with self.subTest(odd=odd):
                lab = gap_log(polls=[(3.0, "RUNNING"), (6.5, odd)]).label()[1]
                gap_polls = self.assert_unobserved(lab, "(2 usable) decide nothing")
                self.assertEqual(gap_polls["n"], 0)

    def test_window_polls_that_decide_nothing_leave_it_unobserved(self):
        lab = gap_log(polls=[(20.0, "IDLE"), (30.0, worker("SUSPENDED"))]).label()[1]
        self.assert_unobserved(lab, "none of the 2 window polls decides (the serving worker listed IDLE")
        self.assertEqual(counts(lab), gap_counts(2))

    def test_only_running_polls_after_submit_are_unobserved(self):
        # Submitted at +60, picked up at +70: RUNNING at +62 and +67 is what a resumed worker shows too.
        polls = [(3.0, "RUNNING"), (62.0, "RUNNING"), (67.0, "RUNNING")]
        lab = gap_log(gap_s=70.0, polls=polls, submit_lead=10.0).label()[1]
        self.assert_unobserved(lab, "none of the 2 window polls decides")
        self.assertEqual(counts(lab), gap_counts(2))

    def test_a_poll_exactly_at_submit_is_not_before_the_submit(self):
        polls = [(60.0, "RUNNING"), (65.0, "RUNNING")]
        lab = gap_log(gap_s=70.0, polls=polls, submit_lead=10.0).label()[1]
        self.assert_unobserved(lab, "1 of the 2 window polls decide kept alive, but none comes before this job's submit")
        self.assertEqual(counts(lab), gap_counts(2, kept=1, before=0))
        lab = gap_log(gap_s=70.0, polls=[(59.9, "RUNNING")] + polls, submit_lead=10.0).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(counts(lab), gap_counts(3, kept=2, before=1))

    def test_no_poll_in_the_gap(self):
        lab = gap_pair(statuses=()).label()[1]
        gap_polls = self.assert_unobserved(lab, "no usable workers poll")
        self.assertEqual(gap_polls["note"], "no usable workers poll fell strictly inside the scale-down window; "
                                            "the polls decide neither KEPT_ALIVE nor RESUMED (scale_down_unobserved)")
        self.assertEqual(counts(lab), gap_counts(0))
        self.assertEqual(gap_polls["decisions"], [])
        self.assertEqual(gap_polls["due_stop_wall"], DUE_STOP)

    def test_failed_polls_only(self):
        log = gap_pair(statuses=())
        log.failed_poll(FIRST_END + 3.0, http_status=503)  # in the first idle timeout + tolerance
        log.failed_poll(FIRST_END + 20.0, http_status=503)
        log.poll(FIRST_END + 30.0, worker("RUNNING"), http_status=503)
        lab = log.label()[1]
        gap_polls = self.assert_unobserved(
            lab, "no usable workers poll fell strictly inside the scale-down window (2 failed)")
        self.assertEqual(gap_polls["n"], 0)
        self.assertNotIn("decide nothing", gap_polls["note"])  # a failed poll is no poll at all
        nums = lab.evidence["numbers"]
        self.assertEqual((nums["gap_failed_polls"], nums["scale_down_failed_polls"]), (3, 2))

    def test_throttled_polls_are_workers_events_answered_429(self):
        # v0.5's driver logs every worker poll attempt as a `workers` event, a throttled one with
        # http_status 429; v0.4's `throttled` events are not read any more.
        log = gap_pair(statuses=())
        log.failed_poll(FIRST_END + 3.0)  # in the first idle timeout + tolerance
        for offset in (20.0, 35.0):
            log.failed_poll(FIRST_END + offset, http_status=429)
        log.failed_poll(FIRST_END + 25.0, http_status=503)
        log.throttled(FIRST_END + 50.0)  # a v0.4 record: ignored
        lab = log.label()[1]
        self.assert_unobserved(lab, "(3 failed, 2 of them throttled (429))")
        nums = lab.evidence["numbers"]
        self.assertEqual((nums["scale_down_throttled_polls"], nums["scale_down_failed_polls"], nums["gap_failed_polls"]),
                         (2, 3, 4))

    def test_a_failed_or_throttled_poll_is_no_evidence_for_a_label(self):
        for log, label in ((no_scale_down_pair(), L.KEPT_ALIVE), (resumed_pair(), L.RESUMED)):
            with self.subTest(label=label):
                before = log.label()[1].evidence["gap_polls"]
                log.failed_poll(FIRST_END + 21.0, http_status=429)
                log.throttled(FIRST_END + 22.0)
                lab = log.label()[1]
                self.assertEqual((lab.label, lab.evidence["gap_polls"]), (label, before))
                self.assertEqual(lab.evidence["numbers"]["scale_down_throttled_polls"], 1)

    def test_an_unknown_serving_worker_is_never_kept_alive(self):
        lab = forget_serving_worker(gap_pair(statuses=["RUNNING"] * 12)).label()[1]
        gap_polls = self.assert_unobserved(lab, "the serving worker id is unknown")
        self.assertIn("so none of the 11 window polls decides", gap_polls["note"])
        self.assertEqual(counts(lab), gap_counts(11))
        self.assertEqual({d["decision"] for d in gap_polls["decisions"]}, {None})
        self.assertEqual(lab.evidence["numbers"]["gap_polls_serving_unknown"], 12)

    def test_an_unknown_serving_worker_is_never_resumed(self):
        # An empty list in the window shows that no worker ran, but an unknown serving worker never
        # decides (ARCHITECTURE).
        lab = forget_serving_worker(gap_pair(statuses=["RUNNING", None])).label()[1]
        self.assert_unobserved(lab, "the serving worker id is unknown")
        self.assertEqual(counts(lab), gap_counts(1))

    def test_a_missing_submit_leaves_running_polls_undecided(self):
        lab = drop_submit(no_scale_down_pair(), 1).label()[1]
        self.assert_unobserved(lab, "this job's submit time is unknown")
        self.assertEqual(counts(lab), {"n": 11, "kept_alive": 0, "scaled_down": 0, "neither": 11,
                                       "before_submit": None, "unreliable": 0})

    def test_a_gap_that_cannot_be_placed_on_the_clock(self):
        # The handler gives the gap's length, but there is no pickup time and the previous job is
        # not in the log, so neither end of the gap has a place on the clock. A status answer
        # showing IN_PROGRESS is its pickup evidence [M9].
        log = Log()
        log.polls(T0 + 100.0, T0 + 150.0, 10, worker("RUNNING"))
        log.submit(4, T0 + 159.5, role="start", episode=2)
        log.status(T0 + 160.0, 4, "IN_PROGRESS")
        log.done(4, T0 + 165.0, output(served_before=3, pickup=None, since_prev=60.0))
        lab = log.label()[0]
        gap_polls = self.assert_unobserved(lab, "the gap cannot be placed on the clock")
        self.assertEqual(counts(lab), gap_counts(0))
        self.assertIsNone(gap_polls["due_stop_wall"])
        nums = lab.evidence["numbers"]
        self.assertFalse(nums["previous_job_in_log"])
        self.assertIsNone(nums["gap_window_wall"])
        self.assertIsNone(nums["scale_down_window_wall"])

    def test_another_runs_polls_are_not_this_gaps_evidence(self):
        mine = gap_pair(statuses=())
        other = Log(run_id="run-other")
        other.polls(FIRST_END + 3.0, FIRST_END + 58.0, 5, worker("THROTTLED"))
        lab = L.label_jobs(other.events + mine.events, 5.0)[1]
        self.assertEqual(self.assert_unobserved(lab, "no usable workers poll")["n"], 0)

    def test_the_reason_is_where_analysis_counts_unlabelled_reasons(self):
        # analysis breaks UNLABELLED down by evidence["reason"].
        logs = (gap_pair(statuses=["RUNNING"]), warm_pair(61.0), gap_pair(statuses=()))
        reasons = Counter(lab.evidence["reason"] for log in logs for lab in log.label() if lab.label == L.UNLABELLED)
        self.assertEqual(reasons, Counter({constants.SCALE_DOWN_UNOBSERVED: 3}))


class ScaleDownWindow(unittest.TestCase):
    """Where the scale-down window lies: after the previous end + idle timeout + tolerance, up to
    this pickup, both ends excluded, wherever the two ends of the gap come from."""

    def test_polls_exactly_at_the_window_ends_are_ignored(self):
        for status in ("THROTTLED", "RUNNING"):
            with self.subTest(status=status):
                # Exactly at the previous end + idle timeout + tolerance, and exactly at the pickup.
                lab = gap_log(polls=[(LIMIT_S, status), (60.0, status)]).label()[1]
                self.assertEqual(lab.label, L.UNLABELLED)
                self.assertEqual(lab.evidence["reason"], constants.SCALE_DOWN_UNOBSERVED)
                self.assertEqual(lab.evidence["gap_polls"]["n"], 0)
        # A millisecond inside the window, the THROTTLED poll decides.
        self.assertEqual(gap_log(polls=[(LIMIT_S + 0.001, "THROTTLED")]).label()[1].label, L.RESUMED)

    def test_polls_before_the_previous_end_or_after_pickup_do_not_count(self):
        log = gap_pair(statuses=["RUNNING"] * 3)
        log.poll(FIRST_END - 1.0, worker("THROTTLED"))
        log.poll(FIRST_END + 61.0, worker("THROTTLED"))
        lab = log.label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(counts(lab), gap_counts(2, kept=2, before=2))

    def test_the_gap_from_the_log_places_the_same_window(self):
        lab = gap_pair(statuses=["RUNNING"] * 12, since_prev=False).label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        nums = lab.evidence["numbers"]
        self.assertIn("previous job's end_wall", nums["gap_source"])
        self.assertEqual(nums["gap_window_wall"], [FIRST_END, FIRST_END + 60.0])
        self.assertEqual(nums["scale_down_window_wall"], [FIRST_END + LIMIT_S, FIRST_END + 60.0])
        self.assertEqual(lab.evidence["gap_polls"]["due_stop_wall"], DUE_STOP)

    def test_the_handler_gap_places_the_window_when_the_previous_job_is_not_in_the_log(self):
        log = Log()
        pickup = T0 + 200.0
        log.polls(pickup - 55.0, pickup - 5.0, 10, worker("RUNNING"))
        log.submit(4, pickup - 0.5, role="start", episode=2)
        log.done(4, pickup + 3.0, output(served_before=3, pickup=pickup, since_prev=60.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        nums = lab.evidence["numbers"]
        self.assertFalse(nums["previous_job_in_log"])
        self.assertEqual(nums["gap_window_wall"], [pickup - 60.0, pickup])
        self.assertEqual(nums["scale_down_window_wall"], [pickup - 60.0 + LIMIT_S, pickup])
        # The poll 5 s into the gap lies in the first idle timeout + tolerance; five remain.
        self.assertEqual(counts(lab), gap_counts(5, kept=5, before=5))

    def test_without_a_pickup_the_window_starts_at_the_previous_end(self):
        log = cold_cached_log()
        log.polls(FIRST_END + 3.0, FIRST_END + 53.0, 10, worker("RUNNING"))
        log.submit(1, FIRST_END + 59.5)
        log.status(FIRST_END + 60.0, 1, "IN_PROGRESS")  # the pickup evidence [M9]
        log.done(1, FIRST_END + 63.0, output(served_before=1, pickup=None, since_prev=60.0))
        lab = log.label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        nums = lab.evidence["numbers"]
        self.assertEqual(nums["gap_window_wall"], [FIRST_END, FIRST_END + 60.0])
        self.assertEqual(nums["scale_down_window_wall"], [FIRST_END + LIMIT_S, FIRST_END + 60.0])
        self.assertEqual(counts(lab), gap_counts(5, kept=5, before=5))


class GapPollsShape(unittest.TestCase):
    """evidence["gap_polls"] exists for every same-process job past the tolerance, and only for them,
    with exactly ARCHITECTURE's keys [AD3, AD36]."""

    def test_gap_polls_only_for_same_process_jobs_past_the_tolerance(self):
        cold, warm = warm_pair(1.2).label()
        self.assertIsNone(cold.evidence["gap_polls"])  # a new process has no gap
        self.assertIsNone(warm.evidence["gap_polls"])  # within the tolerance: WARM, nothing to read
        self.assertIsNone(no_scale_down_pair().label(idle_timeout_s=600.0)[1].evidence["gap_polls"])
        for log, label in ((no_scale_down_pair(), L.KEPT_ALIVE), (resumed_pair(), L.RESUMED)):
            with self.subTest(label=label):
                lab = log.label()[1]
                self.assertEqual(lab.label, label)
                self.assertEqual(list(lab.evidence["gap_polls"]), GAP_POLL_KEYS)
                self.assertIsNone(lab.evidence["gap_polls"]["note"])  # a note only when undecided
        undecided = warm_pair(61.0).label()[1]
        self.assertEqual(undecided.label, L.UNLABELLED)
        self.assertEqual(list(undecided.evidence["gap_polls"]), GAP_POLL_KEYS)
        self.assertIsInstance(undecided.evidence["gap_polls"]["note"], str)

    def test_decision_entries_have_exactly_the_documented_keys(self):
        lab = LateStopAndDecisions().mixed_log().label()[1]
        for entry in lab.evidence["gap_polls"]["decisions"]:
            self.assertEqual(list(entry), DECISION_KEYS)
            self.assertIn(entry["decision"], (KEPT, SCALED, None))

    def test_an_unknown_gap_is_unlabelled_without_gap_polls(self):
        log = Log()
        log.submit(1, T0, role="warm")
        log.done(1, T0 + 3, output(served_before=2, pickup=T0 + 0.2, since_prev=None))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertIsNone(lab.evidence["gap_polls"])
        self.assertNotEqual(lab.evidence["reason"], constants.SCALE_DOWN_UNOBSERVED)  # not a question of scale-down

    def test_the_wider_gap_numbers_are_kept_for_every_outcome(self):
        keys = {"gap_window_wall", "gap_serving_statuses", "gap_failed_polls", "gap_unreliable_polls",
                "gap_polls_serving_unknown",
                "scale_down_window_wall", "scale_down_failed_polls", "scale_down_throttled_polls", "uptime_lag_s",
                "prev_pickup_wall", "prev_pickup_source"}
        for log in (no_scale_down_pair(), resumed_pair(), gap_pair(statuses=["RUNNING"])):
            nums = log.label()[1].evidence["numbers"]
            self.assertLessEqual(keys, set(nums))
            self.assertNotIn("decisive_gap_polls", nums)

    def test_evidence_stays_json(self):
        logs = (no_scale_down_pair(), resumed_pair(), gap_pair(statuses=()), gap_pair(statuses=["RUNNING"]),
                forget_serving_worker(gap_pair(statuses=["RUNNING", None])), drop_submit(no_scale_down_pair(), 1),
                LateStopAndDecisions().mixed_log())
        for log in logs:
            json.dumps([lab.to_dict() for lab in log.label()], allow_nan=False)


# =============================================================================================
# Realistic sequences under the v0.5 container clock [AD3, AD36]


class ContainerClockScenarios(unittest.TestCase):
    """Rules 2 and 3 over row sequences as ARCHITECTURE's fake models them ("real" container clock):
    uptimeSeconds refreshed every `refresh` s while the container runs; at a stop the value freezes
    and the row stays listed THROTTLED with it for 45 s, then both fields are null."""

    started = T0 + 3.0  # container start of job 0's worker

    def ct(self, t, refresh=10.0, stop=None):
        """The container time a poll at t shows: the last refresh at or before t (and before a stop)."""
        last = t if stop is None else min(t, stop)
        return self.started + refresh * ((last - self.started) // refresh)

    def row_at(self, t, stop, keep_status, refresh, parked_index):
        if t < stop:
            return clocked(keep_status, self.ct(t, refresh), started=self.started)
        if t < stop + 45.0:
            return clocked("THROTTLED", self.ct(t, refresh, stop), started=self.started)
        return worker(("IDLE", "THROTTLED", "INITIALIZING")[parked_index % 3])  # parked: no clock

    def resume_log(self, stop, keep_status="RUNNING", refresh=10.0):
        """Job 0's worker runs listed `keep_status` until `stop`, is frozen and listed THROTTLED for
        45 s, then parked without a clock; job 1 (60 s after job 0 ended, polled every 5 s through
        the gap [AD3]) is served by the same process."""
        log = Log()
        log.submit(0, T0)
        for t in (T0 + 5, T0 + 10, T0 + 15, T0 + 20):
            log.poll(t, clocked("RUNNING", self.ct(t, refresh), started=self.started))
        log.done(0, T0 + 28, output())
        gap_s = 60.0
        pickup = FIRST_END + gap_s
        for i, t in enumerate(FIRST_END + 3.0 + 5.0 * k for k in range(12)):  # +3 ... +58
            log.poll(t, self.row_at(t, stop, keep_status, refresh, i))
        log.submit(1, pickup - 0.5, prompt_idx=4)
        log.done(1, pickup + 2.5, output(served_before=1, pickup=pickup, since_prev=gap_s))
        return log

    def test_a_flashboot_resume_after_an_on_time_stop(self):
        # The worker stops at e + 5 = +32: its clock froze at the refresh of +23.
        lab = self.resume_log(stop=FIRST_END + 5.0).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        gap_polls = lab.evidence["gap_polls"]
        self.assertIsNone(gap_polls["late_stop_s"])
        self.assertEqual(gap_polls["kept_alive"], 0)
        self.assertEqual(gap_polls["scaled_down"], gap_polls["n"])
        statuses = [d["status"] for d in gap_polls["decisions"]]
        self.assertEqual(statuses[0], "THROTTLED")  # the frozen clock, listed THROTTLED [AD36]
        self.assertEqual(gap_polls["decisions"][0]["ct_minus_e_s"], -4.0)

    def test_a_late_stop_reads_resumed_and_records_how_late(self):
        # The worker runs on 30 s past e + idle and stops at +62: its clock froze at +53, 21 s after
        # e + idle. The fresh clock past the due stop decides kept alive, the frozen one scaled down.
        lab = self.resume_log(stop=FIRST_END + 35.0).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        gap_polls = lab.evidence["gap_polls"]
        self.assertGreater(gap_polls["kept_alive"], 0)
        self.assertGreater(gap_polls["scaled_down"], 0)
        self.assertEqual(gap_polls["late_stop_s"], 21.0)

    def test_a_worker_kept_alive_listed_idle_with_a_refreshing_clock(self):
        lab = self.resume_log(stop=float("inf"), keep_status="IDLE").label()[1]
        self.assertEqual(lab.label, L.KEPT_ALIVE)
        self.assertEqual(lab.evidence["gap_polls"]["scaled_down"], 0)

    def test_a_worker_kept_alive_listed_throttled_reads_as_resumed(self):
        # AD36's documented cost: a clock on a row listed THROTTLED always decides scaled down.
        lab = self.resume_log(stop=float("inf"), keep_status="THROTTLED").label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        self.assertEqual(lab.evidence["gap_polls"]["kept_alive"], 0)



# =============================================================================================
# Status-unreliable polls [M2]


class StatusUnreliable(unittest.TestCase):
    """A successful poll listing more RUNNING rows than workers_max decides nothing, counts as a
    failed poll everywhere, and a job left without evidence because of it is UNLABELLED
    status_unreliable [M2, S3]."""

    def test_a_status_unreliable_window_poll_decides_nothing_and_names_the_reason(self):
        lab = gap_log(polls=[(20.0, busy(worker("THROTTLED")))]).label()[1]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["reason"], constants.STATUS_UNRELIABLE)
        self.assertEqual(counts(lab), gap_counts(0, unreliable=1))
        self.assertEqual(lab.evidence["numbers"]["gap_unreliable_polls"], 1)
        note = lab.evidence["gap_polls"]["note"]
        self.assertIn("(1 status-unreliable)", note)
        self.assertTrue(note.endswith("(status_unreliable)"))
        self.assertEqual(lab.evidence["checks"][-1], {
            "rule": 2, "label": L.KEPT_ALIVE, "result": "not evaluable", "reason": constants.STATUS_UNRELIABLE,
            "note": note, "rule_reason": constants.SCALE_DOWN_UNOBSERVED})

    def test_window_polls_that_decide_nothing_beside_an_unreliable_one_name_it_too(self):
        lab = gap_log(polls=[(20.0, "IDLE"), (30.0, busy(worker("RUNNING")))]).label()[1]
        self.assertEqual(lab.evidence["reason"], constants.STATUS_UNRELIABLE)
        self.assertIn("1 status-unreliable polls in the window decide nothing", lab.evidence["gap_polls"]["note"])

    def test_the_events_status_unreliable_flag_is_honoured(self):
        log = gap_log()
        log.poll(FIRST_END + 20.0, worker("RUNNING"), status_unreliable=True)
        lab = log.label()[1]
        self.assertEqual(lab.evidence["reason"], constants.STATUS_UNRELIABLE)
        self.assertEqual(counts(lab), gap_counts(0, unreliable=1))

    def test_without_the_flag_the_poll_is_judged_by_workerstate(self):
        # v0.4's events carry no status_unreliable field: workerstate.status_unreliable decides.
        log = gap_log()
        log.poll(FIRST_END + 20.0, *busy(worker("THROTTLED")))
        self.assertEqual(log.label()[1].evidence["reason"], constants.STATUS_UNRELIABLE)
        log = gap_log()
        log.poll(FIRST_END + 20.0, *busy(worker("THROTTLED")), status_unreliable=False)
        self.assertEqual(log.label()[1].evidence["reason"], constants.STATUS_UNRELIABLE)

    def test_workers_max_comes_from_run_start_then_endpoint_verified_then_one(self):
        two = [(20.0, [worker("RUNNING"), worker("RUNNING", wid="worker-b")])]
        self.assertEqual(gap_log(polls=two).label()[1].evidence["reason"], constants.STATUS_UNRELIABLE)
        self.assertEqual(with_run_start(gap_log(polls=two), workers_max=2).label()[1].label, L.KEPT_ALIVE)
        self.assertEqual(with_verified(gap_log(polls=two), 2).label()[1].label, L.KEPT_ALIVE)
        log = with_verified(with_run_start(gap_log(polls=two), workers_max=1), 2)
        self.assertEqual(log.label()[1].evidence["reason"], constants.STATUS_UNRELIABLE)  # run_start wins
        for bad in (0, "2", True, 1.5, None):
            with self.subTest(workers_max=bad):
                log = with_verified(with_run_start(gap_log(polls=two), workers_max=bad), 2)
                lab = log.label()[1]
                self.assertEqual(lab.label, L.KEPT_ALIVE)
                self.assertEqual(lab.evidence["polls"]["workers_max"], 2)

    def test_a_decided_window_ignores_unreliable_polls(self):
        for log, label in ((resumed_pair(), L.RESUMED), (no_scale_down_pair(), L.KEPT_ALIVE)):
            with self.subTest(label=label):
                before = counts(log.label()[1])
                log.poll(FIRST_END + 40.5, *busy(worker("UNHEALTHY")))
                lab = log.label()[1]
                self.assertEqual(lab.label, label)
                self.assertIsNone(lab.evidence["reason"])
                self.assertEqual(counts(lab), {**before, "unreliable": 1})

    def test_an_unreliable_poll_never_proves_a_lost_clock(self):
        log = gap_log(polls=[(20.0, "RUNNING")])
        log.poll(FIRST_END - 1.0, *busy(clocked("RUNNING", FIRST_END - 1.0)))
        self.assertEqual(log.label()[1].label, L.KEPT_ALIVE)
        log.poll(FIRST_END + 3.0, *busy(worker("RUNNING")))  # in the gap, before the window
        lab = log.label()[1]
        self.assertEqual((lab.evidence["numbers"]["gap_unreliable_polls"], lab.evidence["gap_polls"]["unreliable"]),
                         (1, 0))

    def test_rules_5_to_7_without_negative_evidence_name_status_unreliable(self):
        log = Log()
        log.submit(0, T0)
        for t in (T0 + 5, T0 + 10, T0 + 15, T0 + 20):
            log.poll(t, *busy(worker("RUNNING")))
        log.done(0, T0 + 28, output())
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["reason"], constants.STATUS_UNRELIABLE)
        self.assertEqual(lab.evidence["checks"][-1], {
            "rule": 5, "label": L.COLD_PULL, "result": "not evaluable", "reason": constants.STATUS_UNRELIABLE,
            "rule_reason": "no usable workers poll between submit and pickup", "status_unreliable_polls": 4})
        polls = lab.evidence["polls"]
        self.assertEqual((polls["n_ok"], polls["n_failed"], polls["n_unreliable"]), (0, 0, 4))

    def test_every_negative_evidence_gap_names_status_unreliable_when_the_window_held_one(self):
        never_listed = Log()
        never_listed.submit(0, T0)
        never_listed.polls(T0 + 5, T0 + 20, 5, worker("RUNNING", wid="worker-b"))
        never_listed.poll(T0 + 22, *busy(worker("RUNNING")))
        never_listed.done(0, T0 + 28, output())
        hole = Log()
        hole.submit(0, T0)
        hole.poll(T0 + 5, worker("RUNNING"))
        for t in range(10, 100, 10):
            hole.poll(T0 + t, *busy(worker("RUNNING")))
        hole.poll(T0 + 100, worker("RUNNING"))
        hole.done(0, T0 + 115, output(pickup=T0 + 110.0))
        for log, own in ((never_listed, "serving worker never listed"), (hole, "unobserved")):
            with self.subTest(own=own):
                lab = log.label()[0]
                self.assertEqual(lab.evidence["reason"], constants.STATUS_UNRELIABLE)
                self.assertIn(own, lab.evidence["checks"][-1]["rule_reason"])

    def test_a_reason_that_is_not_about_polls_is_kept(self):
        unknown_gap = Log()
        unknown_gap.submit(1, T0, role="warm")
        unknown_gap.poll(T0 + 0.1, *busy(worker("RUNNING")))
        unknown_gap.done(1, T0 + 3, output(served_before=2, pickup=T0 + 0.2, since_prev=None))
        no_start = Log()
        no_start.submit(0, T0)
        no_start.poll(T0 + 5, *busy(worker("RUNNING")))
        no_start.done(0, T0 + 28, output(proc_start=None))
        never = Log()
        never.submit(0, T0)
        never.poll(T0 + 5, *busy(worker("RUNNING")))
        never.done(0, T0 + 60, None, worker_id=None, status="CANCELLED", delay_ms=None)
        cases = ((unknown_gap, "gap since the process's previous job is unknown"),
                 (no_start, "output.proc.proc_start_wall missing"), (never, constants.NO_PICKUP))
        for log, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(log.label()[0].evidence["reason"], reason)

    def test_unreliable_polls_are_skipped_in_the_waits_like_failed_polls(self):
        base = cold_cached_log()
        unreliable = cold_cached_log()
        unreliable.poll(T0 + 12, *busy(worker("UNHEALTHY")))
        failed = cold_cached_log()
        failed.failed_poll(T0 + 12, http_status=503)
        a, b, c = (log.label()[0] for log in (base, unreliable, failed))
        self.assertEqual(b.evidence["waits"], a.evidence["waits"])
        self.assertEqual(c.evidence["waits"], a.evidence["waits"])
        self.assertEqual(b.label, L.COLD_CACHED)  # its UNHEALTHY row is no evidence for rule 6
        self.assertEqual((b.evidence["polls"]["n_ok"], b.evidence["polls"]["n_unreliable"]), (4, 1))
        self.assertNotIn("UNHEALTHY", b.evidence["polls"]["serving_statuses"])


# =============================================================================================
# Never picked up [M9]


class NeverPickedUp(unittest.TestCase):
    """No output.job.pickup_wall, no failure.pickup_wall and no status event showing IN_PROGRESS or
    RUNNING: UNLABELLED, reason constants.NO_PICKUP; checked first; delay_ms is not used [M9]."""

    def censored(self, *statuses, delay_ms=None, out=None):
        log = Log()
        log.submit(0, T0)
        for i, status in enumerate(statuses):
            log.status(T0 + 2 + 30 * i, 0, status)
        log.polls(T0 + 5, T0 + 60, 5)  # empty worker lists: no worker existed
        log.done(0, T0 + 65, out, worker_id=None, status="CANCELLED", delay_ms=delay_ms)
        return log

    def test_no_output_and_no_started_status_is_no_pickup(self):
        lab = self.censored().label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["rule"], 8)
        self.assertEqual(lab.evidence["reason"], constants.NO_PICKUP)
        self.assertEqual(lab.evidence["checks"], [{
            "rule": 1, "label": L.WARM, "result": "not evaluable", "reason": constants.NO_PICKUP,
            "why": "no output.job.pickup_wall, no failure.pickup_wall and no status event showing IN_PROGRESS or "
                   "RUNNING: no worker took the job (delay_ms is not used)"}])
        self.assertEqual(lab.evidence["numbers"], {"statuses_seen": []})
        self.assertIsNone(lab.evidence["identity"]["pickup_evidence"])
        self.assertIsNone(lab.evidence["gap_polls"])

    def test_a_queued_then_cancelled_job_is_no_pickup(self):
        lab = self.censored("IN_QUEUE", "IN_QUEUE", "CANCELLED").label()[0]
        self.assertEqual(lab.evidence["reason"], constants.NO_PICKUP)
        self.assertEqual(lab.evidence["numbers"]["statuses_seen"], ["IN_QUEUE", "CANCELLED"])
        # A terminal status still ends the wait window of a job whose pickup is unknown.
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 62.0])

    def test_an_in_progress_or_running_status_is_pickup_evidence(self):
        for status in ("IN_PROGRESS", "RUNNING", " in_progress "):
            with self.subTest(status=status):
                lab = self.censored("IN_QUEUE", status).label()[0]
                self.assertEqual(lab.label, L.UNLABELLED)
                self.assertIn("output.proc missing", lab.evidence["reason"])  # picked up, but no in-worker facts
                self.assertEqual(lab.evidence["identity"]["pickup_evidence"],
                                 "a status event showing IN_PROGRESS or RUNNING")

    def test_a_handler_or_failure_pickup_stamp_is_pickup_evidence(self):
        pickup = T0 + 28.5
        handled = output(pickup=None, failure=failure_block(served_before=0, pickup=pickup))
        cases = {
            "output.job.pickup_wall": (output(), {}),
            "output.failure.pickup_wall": (handled, {}),
            "job_done.failure.pickup_wall": (None, {"failure": failure_block(pickup=pickup, end=pickup + 0.8)}),
            "job_done.error.pickup_wall (an error object carrying proc_uuid)":
                (None, {"error": failure_block(pickup=pickup, end=pickup + 0.8)}),
        }
        for where, (out, fields) in cases.items():
            with self.subTest(where=where):
                log = cold_cached_log() if where == "output.job.pickup_wall" else Log()
                if where != "output.job.pickup_wall":
                    log.submit(0, T0)
                    log.done(0, T0 + 30, out, **fields)
                lab = log.label()[0]
                self.assertNotEqual(lab.evidence["reason"], constants.NO_PICKUP)
                self.assertEqual(lab.evidence["identity"]["pickup_evidence"], where)

    def test_the_drivers_pickup_seen_record_is_pickup_evidence(self):
        # job_done.pickup_seen is the driver's record of the same rule (ARCHITECTURE "Events"): a
        # pickup it saw counts even when the log lacks the status event. Only a real true counts.
        for value, reason in ((True, "output.proc missing"), (False, constants.NO_PICKUP),
                              ("yes", constants.NO_PICKUP), (1, constants.NO_PICKUP)):
            with self.subTest(pickup_seen=value):
                log = self.censored("IN_QUEUE", delay_ms=600_000)
                log.events[-1]["pickup_seen"] = value
                lab = log.label()[0]
                self.assertTrue(lab.evidence["reason"].startswith(reason))
        log = self.censored()
        log.events[-1]["pickup_seen"] = True
        self.assertEqual(log.label()[0].evidence["identity"]["pickup_evidence"], "job_done.pickup_seen")

    def test_never_picked_up_is_checked_first(self):
        # An output whose job carries no pickup stamp, with no started status: no rule may read it.
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        log.done(0, T0 + 28, output(pickup=None))
        lab = log.label()[0]
        self.assertEqual(lab.evidence["reason"], constants.NO_PICKUP)
        self.assertEqual(len(lab.evidence["checks"]), 1)

    def test_delay_ms_is_not_pickup_evidence(self):
        for delay_ms in (None, 0, 30_000, 2_700_000):
            with self.subTest(delay_ms=delay_ms):
                lab = self.censored("IN_QUEUE", delay_ms=delay_ms).label()[0]
                self.assertEqual(lab.label, L.UNLABELLED)
                self.assertEqual(lab.evidence["reason"], constants.NO_PICKUP)

    def test_a_never_picked_up_start_keeps_its_waits_and_capacity_wait(self):
        lab = self.censored().label()[0]
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 65.0])  # the client's terminal time
        self.assertEqual(lab.evidence["waits"]["capacity_s"]["lo"], 55.0)
        self.assertEqual(lab.modifiers, [L.CAPACITY_WAIT])


# =============================================================================================
# Rule 5, COLD_PULL [M3, AD4, AD40]


def pull_log(init_times, other=(), proc_start=None, running_from=None, pickup=None, other_status="THROTTLED"):
    """A new process: the serving worker INITIALIZING at `init_times`, `other_status` at `other`,
    RUNNING from `running_from` (three polls 5 s apart), then the pickup."""
    log = Log()
    log.submit(0, T0)
    rows = [(t, worker("INITIALIZING")) for t in init_times] + [(t, worker(other_status)) for t in other]
    running_from = running_from if running_from is not None else max(t for t, _ in rows) + 5.0
    rows += [(running_from + 5.0 * i, worker("RUNNING")) for i in range(3)]
    for t, row in sorted(rows, key=lambda item: item[0]):
        log.poll(t, row)
    proc_start = proc_start if proc_start is not None else running_from + 1.0
    pickup = pickup if pickup is not None else running_from + 12.0
    log.done(0, pickup + 3.0, output(proc_start=proc_start, pickup=pickup))
    return log


def every(start, stop, step=5.0):
    out, t = [], start
    while t <= stop + 1e-9:
        out.append(T0 + t)
        t += step
    return out


class ColdPull(unittest.TestCase):
    def test_negative_evidence_comes_before_cold_pull(self):
        # INITIALIZING from +95 to +165 would prove a pull, but nothing is seen for the first 95 s,
        # so rules 5-7 have no negative evidence and COLD_PULL is never assigned [M3] (v0.4 checked
        # the pull first).
        late = pull_log(every(95, 165), running_from=T0 + 170.0)
        lab = late.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertIn("unobserved", lab.evidence["reason"])
        self.assertEqual(lab.evidence["checks"][-1]["rule"], 5)
        closed = pull_log(every(95, 165), other=[T0 + 50.0], running_from=T0 + 170.0, other_status="IDLE")
        self.assertEqual(closed.label()[0].label, L.COLD_PULL)

    def test_cold_pull_needs_four_polls(self):
        # AD40: three INITIALIZING polls spanning 60 s at the slow cadence are not a pull.
        three = pull_log([T0 + 5, T0 + 35, T0 + 65]).label()[0]
        self.assertEqual(three.label, L.COLD_CACHED)
        self.assertEqual(three.evidence["checks"][4]["why"],
                         "the longest INITIALIZING stretch has 3 polls, fewer than COLD_PULL_MIN_POLLS (4)")
        four = pull_log([T0 + 5, T0 + 25, T0 + 45, T0 + 65]).label()[0]
        self.assertEqual(four.label, L.COLD_PULL)
        self.assertEqual(four.evidence["numbers"]["initializing_run_polls"], 4)

    def test_polls_within_clock_slack_of_the_process_start_are_boot_not_pull(self):
        # AD40: the stretch ends at the process start - CLOCK_SLACK_S (worker clock against client
        # clock). With the process starting at +69, the poll at +65 may already show the boot.
        self.assertEqual(pull_log(every(5, 65), running_from=T0 + 70.0, proc_start=T0 + 71.0).label()[0].label,
                         L.COLD_PULL)
        lab = pull_log(every(5, 65), running_from=T0 + 70.0, proc_start=T0 + 69.0).label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["checks"][4]["initializing_run_s"], 55.0)

    def test_a_boot_listed_initializing_does_not_join_a_parked_flap(self):
        # AD40's case: one INITIALIZING flap of the parked row at +35, then the container boots
        # listed INITIALIZING (+65, +95) and the process starts at +92. v0.5's first form ended the
        # stretch at the process start + 5 s and needed no poll count, so these three polls spanning
        # 60 s made a false COLD_PULL.
        log = Log()
        log.submit(0, T0)
        for t, status in ((5, "IDLE"), (35, "INITIALIZING"), (65, "INITIALIZING"), (95, "INITIALIZING"),
                          (125, "RUNNING")):
            log.poll(T0 + t, worker(status))
        log.done(0, T0 + 135, output(proc_start=T0 + 92.0, pickup=T0 + 130.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["checks"][4]["initializing_run_polls"], 2)

    def test_the_stretch_must_end_near_the_process_start(self):
        # AD4: a stretch whose last poll lies more than MAX_POLL_GAP_S before the process start is
        # not the pull this process waited for.
        far = pull_log(every(5, 65), other=every(70, 155), running_from=T0 + 160.0, proc_start=T0 + 160.5)
        lab = far.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["checks"][4]["why"], "the longest INITIALIZING stretch ends 95.500 s before the "
                                                           "process start, more than MAX_POLL_GAP_S (90 s)")
        near = pull_log(every(5, 65), other=every(70, 145), running_from=T0 + 150.0, proc_start=T0 + 150.0)
        self.assertEqual(near.label()[0].label, L.COLD_PULL)
        self.assertEqual(near.label()[0].evidence["numbers"]["proc_start_minus_last_s"], 85.0)

    def test_failed_and_unreliable_polls_neither_extend_nor_break_a_stretch(self):
        log = pull_log([T0 + 5, T0 + 25, T0 + 45, T0 + 65])
        for t in (15, 35, 55):
            log.failed_poll(T0 + t, http_status=503)
        for t in (10, 30):
            log.poll(T0 + t, *busy(worker("THROTTLED")))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_PULL)
        self.assertEqual(lab.evidence["numbers"]["initializing_run_polls"], 4)

    def test_the_latest_stretch_that_proves_a_pull_is_reported(self):
        log = pull_log(every(5, 65) + every(75, 140), other=[T0 + 70.0], running_from=T0 + 145.0,
                       proc_start=T0 + 146.0)
        nums = log.label()[0].evidence["numbers"]
        self.assertEqual((nums["initializing_run_from_wall"], nums["initializing_run_to_wall"]), (T0 + 75, T0 + 140))
        self.assertEqual(nums["initializing_polls"], 27)

    def test_why_names_every_missing_condition(self):
        lab = pull_log([T0 + 5, T0 + 15], other=every(20, 110), running_from=T0 + 115.0, proc_start=T0 + 115.0).label()[0]
        why = lab.evidence["checks"][4]["why"]
        self.assertEqual(why, "the longest INITIALIZING stretch has 2 polls, fewer than COLD_PULL_MIN_POLLS (4); spans "
                              "10.000 s, less than COLD_PULL_INITIALIZING_S (60 s); ends 100.000 s before the process "
                              "start, more than MAX_POLL_GAP_S (90 s)")
        none = pull_log([], other=every(5, 30), running_from=T0 + 35.0).label()[0]
        self.assertIn("no usable poll listed the serving worker INITIALIZING", none.evidence["checks"][4]["why"])

    def test_cold_pull_needs_the_serving_worker_itself(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 85, 5, worker("INITIALIZING", wid="worker-b"), worker("RUNNING"))
        log.done(0, T0 + 95, output(proc_start=T0 + 88.0, pickup=T0 + 90.0))
        self.assertEqual(log.label()[0].label, L.COLD_CACHED)


# =============================================================================================
# Wait accounting [M4]


class WaitAccounting(unittest.TestCase):
    def test_the_waits_end_at_the_process_start_of_a_new_process(self):
        lab = Waits.hand_computed_log().label()[0]
        times = lab.evidence["times"]
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 28.0])
        self.assertEqual((times["window_end_wall"], times["waits_end_wall"]), (T0 + 40.0, T0 + 28.0))
        self.assertIn("proc_start_wall", times["waits_end_source"])
        self.assertEqual(lab.evidence["polls"]["n_ok"], 7)  # the rules still read submit to pickup

    def test_a_boot_listed_initializing_after_the_process_start_is_no_initialising_wait(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 30, 5, worker("THROTTLED"))
        log.polls(T0 + 35, T0 + 60, 5, worker("INITIALIZING"))  # the boot, after the process start
        log.poll(T0 + 65, worker("RUNNING"))
        log.done(0, T0 + 75, output(proc_start=T0 + 34.0, pickup=T0 + 68.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        waits = lab.evidence["waits"]
        self.assertEqual(waits["window"], [T0, T0 + 34.0])
        self.assertEqual(waits["initializing_s"], {"lo": 0.0, "mid": 1.5, "hi": 4.0})
        self.assertEqual(waits["capacity_s"], {"lo": 25.0, "mid": 32.5, "hi": 34.0})

    def test_waits_of_a_process_that_started_before_the_submit_end_at_pickup(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 2, T0 + 8, 2, worker("RUNNING"))
        log.done(0, T0 + 12, output(proc_start=T0 - 30.0, pickup=T0 + 10.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.PRE_STARTED)
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 10.0])
        self.assertEqual(lab.evidence["times"]["waits_end_source"], "output.job.pickup_wall")
        self.assertEqual(lab.evidence["waits"]["pre_start_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})

    def test_a_process_start_after_the_pickup_never_stretches_the_waits(self):
        # Impossible on one worker clock; if the data say so, the wait window still ends at pickup.
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        log.done(0, T0 + 40, output(proc_start=T0 + 35.0, pickup=T0 + 25.0))
        lab = log.label()[0]
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 25.0])
        self.assertEqual(lab.evidence["times"]["waits_end_source"], "output.job.pickup_wall")

    def test_waits_of_a_served_process_end_at_pickup(self):
        lab = resumed_pair().label()[1]
        submit, pickup = FIRST_END + 61.0 - 0.2, FIRST_END + 61.0
        self.assertEqual(lab.evidence["waits"]["window"], [round(submit, 3), round(pickup, 3)])

    def test_pre_start_on_a_hand_computed_poll_sequence(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("IDLE", wid="worker-b"))  # not listed
        log.poll(T0 + 10, worker("THROTTLED"))  # no clock, not up
        log.poll(T0 + 15, worker("THROTTLED"))
        log.poll(T0 + 20, clocked("IDLE", T0 + 19.0))  # up: a container may run
        log.poll(T0 + 25, worker("RUNNING"))
        log.poll(T0 + 30, worker("RUNNING"))
        log.poll(T0 + 35, worker("RUNNING"))
        log.done(0, T0 + 45, output(proc_start=T0 + 28.0, pickup=T0 + 40.0))
        waits = log.label()[0].evidence["waits"]
        # Pre-start at +5, +10, +15 only. lo: [5,10] + [10,15]. mid: [0, 17.5]. hi: every interval
        # touching one of them, [0, 20].
        self.assertEqual(waits["pre_start_s"], {"lo": 10.0, "mid": 17.5, "hi": 20.0})

    def test_an_up_row_is_never_pre_start_and_a_row_that_is_not_up_is(self):
        cases = {
            "IDLE, up": (clocked("IDLE", T0 + 9.0), 0.0),
            "IDLE, stale clock": (clocked("IDLE", T0 - 50.0), 15.0),
            "IDLE, no clock": (worker("IDLE"), 15.0),
            "INITIALIZING, up": (clocked("INITIALIZING", T0 + 9.0), 0.0),
            "THROTTLED, up": (clocked("THROTTLED", T0 + 9.0), 0.0),
            "RUNNING, no clock": (worker("RUNNING"), 0.0),
            "UNHEALTHY, no clock": (worker("UNHEALTHY"), 0.0),
            "unknown status, no clock": (worker("SUSPENDED"), 15.0),
            "not listed": (worker("IDLE", wid="worker-b"), 15.0),
        }
        for name, (row, mid) in cases.items():
            with self.subTest(name):
                log = Log()
                log.submit(0, T0)
                log.poll(T0 + 10, row)
                log.poll(T0 + 20, worker("RUNNING"))
                log.done(0, T0 + 35, output(proc_start=T0 + 25.0, pickup=T0 + 30.0))
                self.assertEqual(log.label()[0].evidence["waits"]["pre_start_s"]["mid"], mid)

    def test_pre_start_of_a_served_process_runs_to_pickup(self):
        lab = gap_log(polls=[(52.0, "THROTTLED"), (57.0, "RUNNING")], submit_lead=10.0).label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        waits = lab.evidence["waits"]
        self.assertEqual(waits["window"], [at(50.0), at(60.0)])
        self.assertEqual(waits["pre_start_s"], {"lo": 0.0, "mid": 4.5, "hi": 7.0})

    def test_pre_start_is_zero_when_the_process_start_is_unknown(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("THROTTLED"))
        log.done(0, T0 + 28, None, status="FAILED", failure=failure_block(served_before=0, pickup=T0 + 25.0))
        waits = log.label()[0].evidence["waits"]
        self.assertEqual(waits["window"], [T0, T0 + 25.0])
        self.assertEqual(waits["pre_start_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})
        self.assertGreater(waits["capacity_s"]["mid"], 0.0)

    def test_pre_start_uses_the_runs_uptime_lag(self):
        def lab_with(**run_start):
            log = Log()
            log.submit(0, T0)
            log.poll(T0 + 5, worker("IDLE", wid="worker-b"))
            log.poll(T0 + 60, clocked("IDLE", T0 + 10.0))  # a clock 50 s old
            log.poll(T0 + 70, worker("RUNNING"))
            log.done(0, T0 + 85, output(proc_start=T0 + 72.0, pickup=T0 + 80.0))
            if run_start:
                with_run_start(log, **run_start)
            return log.label()[0]

        self.assertEqual(lab_with().evidence["waits"]["pre_start_s"]["mid"], 65.0)
        self.assertEqual(lab_with(rule_constants={"uptime_lag_s": 60.0}).evidence["waits"]["pre_start_s"]["mid"], 32.5)


# =============================================================================================
# evidence["container"] (definition (a)'s startedAt)


class Container(unittest.TestCase):
    def test_started_at_and_clock_polls_from_the_submit_to_before_pickup(self):
        log = Log()
        log.poll(T0 - 10, worker("RUNNING", startedAt=clock.utc_iso(T0 - 500.0), uptimeSeconds=490))  # before submit
        log.submit(0, T0)
        log.poll(T0 + 5, worker("IDLE", wid="worker-b"))
        log.poll(T0 + 10, clocked("RUNNING", T0 + 9.0, started=T0 + 8.0))
        log.poll(T0 + 20, clocked("RUNNING", T0 + 18.0, started=T0 + 8.0))
        log.poll(T0 + 25, worker("RUNNING", startedAt=clock.utc_iso(T0 + 8.0)))  # startedAt alone: no clock
        log.poll(T0 + 30, clocked("RUNNING", T0 + 29.0, started=T0 + 29.0))  # at the pickup: not before it
        log.done(0, T0 + 35, output(proc_start=T0 + 9.0, pickup=T0 + 30.0))
        self.assertEqual(log.label()[0].evidence["container"],
                         {"started_at_wall": T0 + 8.0, "clock_polls": 2, "last_clock_poll_wall": T0 + 20.0})

    def test_the_last_started_at_wins(self):
        # A pull shows startedAt = the pull start; the container start resets it.
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 65, 5, clocked("INITIALIZING", T0 + 4.0, started=T0 + 3.0))
        log.poll(T0 + 70, clocked("RUNNING", T0 + 69.0, started=T0 + 68.0))
        log.done(0, T0 + 80, output(proc_start=T0 + 69.0, pickup=T0 + 75.0))
        container = log.label()[0].evidence["container"]
        self.assertEqual(container["started_at_wall"], T0 + 68.0)
        self.assertEqual(container["clock_polls"], 14)

    def test_a_pulls_started_at_is_not_the_containers_ad146(self):
        """[AD146] A pulling row shows startedAt from the pull's start; the container start resets it.
        When no poll lands between the container start and the pickup, the last startedAt seen is the
        pull's: an INITIALIZING row's startedAt before the in-worker process start minus CLOCK_SLACK_S
        is not taken, so (a) falls back to delayTime minus the pre-start time."""
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 155, 30, clocked("INITIALIZING", T0 + 4.0, started=T0 + 3.0))  # the pull
        log.done(0, T0 + 200, output(proc_start=T0 + 164.0, pickup=T0 + 190.0))
        container = log.label()[0].evidence["container"]
        self.assertEqual((container["started_at_wall"], container["clock_polls"]), (None, 6))
        # INITIALIZING with a startedAt at or after the process start minus CLOCK_SLACK_S: the container's own.
        slack = constants.CLOCK_SLACK_S
        for started, kept in ((T0 + 164.0 - slack, True), (T0 + 164.0 - slack - 0.5, False)):
            with self.subTest(started=started - T0):
                log = Log()
                log.submit(0, T0)
                log.poll(T0 + 5, clocked("INITIALIZING", T0 + 4.0, started=T0 + 3.0))
                log.poll(T0 + 170, clocked("INITIALIZING", T0 + 169.0, started=started))
                log.done(0, T0 + 200, output(proc_start=T0 + 164.0, pickup=T0 + 190.0))
                self.assertEqual(log.label()[0].evidence["container"]["started_at_wall"], started if kept else None)
        # Any other status: its startedAt is taken as before, whatever its value.
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, clocked("INITIALIZING", T0 + 4.0, started=T0 + 3.0))
        log.poll(T0 + 150, clocked("IDLE", T0 + 149.0, started=T0 + 120.0))
        log.done(0, T0 + 200, output(proc_start=T0 + 164.0, pickup=T0 + 190.0))
        self.assertEqual(log.label()[0].evidence["container"]["started_at_wall"], T0 + 120.0)

    def test_a_parked_rows_started_at_is_its_last_runs_ad161(self):
        """[AD161] A parked row (IDLE or THROTTLED without a container clock) keeps the startedAt of its
        last run (E1). A poll between the submit and the start can still list it, so its startedAt
        counts only when it fits this start: the process start for a new process, the submit for a
        process that had served a job. Otherwise (a) would bill the whole gap as start time."""
        old, slack = T0 - 3600.0, constants.CLOCK_SLACK_S

        def started_at(row, **out):
            log = Log()
            log.submit(0, T0)
            log.poll(T0 + 1, row)
            log.done(0, T0 + 35, output(**out))
            return log.label()[0].evidence["container"]["started_at_wall"]

        for status in ("IDLE", "THROTTLED"):
            with self.subTest(status=status):
                parked = worker(status, startedAt=clock.utc_iso(old))
                self.assertIsNone(started_at(parked, proc_start=T0 + 9.0, pickup=T0 + 30.0))  # a cold start
                self.assertIsNone(started_at(parked, proc_start=old + 4.0, pickup=T0 + 2.5, served_before=3))  # a resume
                fits = worker(status, startedAt=clock.utc_iso(T0 - slack))
                self.assertEqual(started_at(fits, proc_start=old + 4.0, pickup=T0 + 2.5, served_before=3), T0 - slack)
                pre_started = worker(status, startedAt=clock.utc_iso(T0 - 100.0))  # its process began before the submit
                self.assertEqual(started_at(pre_started, proc_start=T0 - 96.0, pickup=T0 + 2.5), T0 - 100.0)
        # A running row's startedAt is this run's, before or after the resume reset it.
        running = worker("RUNNING", startedAt=clock.utc_iso(T0 + 0.5))
        self.assertEqual(started_at(running, proc_start=old + 4.0, pickup=T0 + 2.5, served_before=3), T0 + 0.5)

    def test_without_a_serving_worker_or_a_window_the_container_is_empty(self):
        empty = {"started_at_wall": None, "clock_polls": 0, "last_clock_poll_wall": None}
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 10, clocked("RUNNING", T0 + 9.0, started=T0 + 8.0))
        log.done(0, T0 + 35, output(proc_start=T0 + 9.0, pickup=T0 + 30.0, worker_id=None), worker_id=None)
        self.assertEqual(log.label()[0].evidence["container"], empty)
        self.assertEqual(drop_submit(cold_cached_log(), 0).label()[0].evidence["container"], empty)


# =============================================================================================
# Pickup identity [HD2]


class PickupIdentity(unittest.TestCase):
    def identity(self, mismatch, **extra):
        return {"pid": 1, "boot_id": "boot-2", "proc_start_boot_s": 3.0, "boot_s": 50.0, "uptime_s": 51.0,
                "wall": T0 + 25.0, "mismatch": mismatch, **extra}

    def lab_with(self, pickup_identity):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        log.done(0, T0 + 28, output(pickup_identity=pickup_identity))
        return log.label()[0]

    def test_the_mismatch_list_is_copied(self):
        for mismatch in (["boot_id", "boot_clock"], []):
            with self.subTest(mismatch=mismatch):
                lab = self.lab_with(self.identity(mismatch))
                self.assertEqual(lab.evidence["identity"]["pickup_identity_mismatch"], mismatch)

    def test_null_missing_or_malformed_gives_none(self):
        values = (None, self.identity(None), self.identity("boot_id"), self.identity(["boot_id", 7]), "not a mapping")
        for value in values:
            with self.subTest(value=value):
                self.assertIsNone(self.lab_with(value).evidence["identity"]["pickup_identity_mismatch"])
        log = cold_cached_log()
        del log.events[-1]["output"]["job"]["pickup_identity"]
        self.assertIsNone(log.label()[0].evidence["identity"]["pickup_identity_mismatch"])

    def test_a_mismatch_never_changes_the_label(self):
        plain = self.lab_with(None)
        restored = self.lab_with(self.identity(["boot_id", "boot_clock"]))
        self.assertEqual((restored.label, restored.modifiers), (plain.label, plain.modifiers))
        self.assertEqual(restored.evidence["waits"], plain.evidence["waits"])


# =============================================================================================
# Inputs: poll times, runs and the recovery marker [M14, M2]


class Inputs(unittest.TestCase):
    def test_the_poll_time_is_t_recv_else_t_wall(self):
        # A THROTTLED poll received inside the window decides, wherever its event's t_wall lies.
        received = gap_log()
        received.poll(FIRST_END + 70.0, worker("THROTTLED"), t_recv=FIRST_END + 20.0)
        self.assertEqual(received.label()[1].label, L.RESUMED)
        outside = gap_log()
        outside.poll(FIRST_END + 20.0, worker("THROTTLED"), t_recv=FIRST_END + 70.0)
        self.assertEqual(outside.label()[1].label, L.UNLABELLED)
        legacy = gap_log()
        event = legacy.poll(FIRST_END + 20.0, worker("THROTTLED"))
        del event["t_recv"]  # v0.4's events carry only t_wall
        self.assertEqual(legacy.label()[1].label, L.RESUMED)

    def test_events_after_the_runs_recovery_start_are_not_read(self):
        log = gap_log(polls=[(20.0, "RUNNING")])
        log.add("recovery_start", FIRST_END + 100.0, command="teardown", accept_vanished=False,
                accept_identity=False, state_status="running", ledger_status="running")
        log.poll(FIRST_END + 30.0, worker("THROTTLED"))  # would make job 1 RESUMED
        log.submit(2, FIRST_END + 120.0, role="warm")
        log.done(2, FIRST_END + 125.0, output(served_before=2, pickup=FIRST_END + 121.0, since_prev=58.5))
        labels = log.label()
        self.assertEqual([lab.job_seq for lab in labels], [0, 1])
        self.assertEqual(labels[1].label, L.KEPT_ALIVE)

    def test_each_run_is_cut_at_its_own_recovery_start(self):
        crashed = cold_cached_log()
        crashed.run_id = "run-crashed"
        for event in crashed.events:
            event["run_id"] = "run-crashed"
        crashed.add("recovery_start", T0 + 30.0, command="teardown")
        other = Log(run_id="run-other")
        other.submit(0, T0)
        other.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        other.done(0, T0 + 28, output())
        labels = L.label_jobs(crashed.events + other.events, 5.0)
        self.assertEqual([lab.label for lab in labels], [L.COLD_CACHED, L.COLD_CACHED])

    def test_rows_that_are_not_mappings_are_rows_with_no_fields(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, "junk", 7)
        log.polls(T0 + 10, T0 + 20, 5, "junk", worker("RUNNING"))
        log.done(0, T0 + 28, output())
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["polls"]["serving_statuses"], [L.ABSENT, "RUNNING"])
        self.assertEqual(lab.evidence["polls"]["max_listed"], 2)


# =============================================================================================
# Waits (v0.4 rules; v0.5 ends a new process's window at its process start [M4])


class Waits(unittest.TestCase):
    """evidence["waits"]: ARCHITECTURE's shape and attribution rules."""

    @staticmethod
    def hand_computed_log():
        log = Log()
        log.submit(0, T0)
        log.poll(T0 - 10)  # an empty list just before submit
        log.poll(T0 + 5, worker("IDLE", wid="worker-b"))  # only a parked worker: the serving one is not listed
        log.poll(T0 + 10, worker("THROTTLED"))
        log.poll(T0 + 15, worker("THROTTLED"))
        log.poll(T0 + 20, worker("INITIALIZING"))
        log.poll(T0 + 25, worker("INITIALIZING"))
        log.poll(T0 + 30, worker("RUNNING"))
        log.poll(T0 + 35, worker("RUNNING"))
        log.poll(T0 + 45, worker("RUNNING"))  # after pickup
        log.done(0, T0 + 50, output(proc_start=T0 + 28.0, pickup=T0 + 40.0), delay_ms=40_000)
        return log

    def test_lo_mid_hi_on_a_hand_computed_poll_sequence(self):
        lab = self.hand_computed_log().label()[0]
        waits = lab.evidence["waits"]
        self.assertEqual(list(waits), WAIT_KEYS)
        self.assertEqual(waits["window"], [T0, T0 + 28.0])  # the process start [M4]
        # Capacity (not listed at -10 and +5, THROTTLED at +10 and +15), clipped to the window:
        #   lo  = [0,5] + [5,10] + [10,15] where both ends are capacity             = 15
        #   mid = the same 15 + [15,17.5] up to the midpoint with the INITIALIZING poll = 17.5
        #   hi  = the same 15 + the whole interval [15,20]                           = 20
        self.assertEqual(waits["capacity_s"], {"lo": 15.0, "mid": 17.5, "hi": 20.0})
        # INITIALIZING at +20 and +25: lo [20,25]; mid [17.5,27.5]; hi [15,30] clipped at +28.
        self.assertEqual(waits["initializing_s"], {"lo": 5.0, "mid": 10.0, "hi": 13.0})
        self.assertEqual(waits["unhealthy_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})
        # Unexplained up to the process start at +28: RUNNING owns [27.5,28] (mid) and touches
        # [25,28] (hi); no interval has RUNNING at both ends before +28 (lo).
        self.assertEqual(waits["unexplained_s"], {"lo": 0.0, "mid": 0.5, "hi": 3.0})
        # Pre-start: not listed or THROTTLED/INITIALIZING without a clock, up to the process start.
        self.assertEqual(waits["pre_start_s"], {"lo": 25.0, "mid": 27.5, "hi": 28.0})
        self.assertEqual(waits["unobserved_s"], 0.0)
        self.assertEqual(waits["polls"], 5)
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [])

    def test_bounds_are_ordered_and_json(self):
        lab = self.hand_computed_log().label()[0]
        for kind in L.WAIT_KINDS:
            bounds = lab.evidence["waits"][kind]
            self.assertLessEqual(bounds["lo"], bounds["mid"])
            self.assertLessEqual(bounds["mid"], bounds["hi"])
        json.dumps(lab.evidence["waits"], allow_nan=False)

    def test_absent_serving_worker_counts_as_capacity(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 45, 5, worker("IDLE", wid="worker-b"))  # only a parked worker is listed
        log.polls(T0 + 50, T0 + 65, 5, worker("RUNNING"), worker("IDLE", wid="worker-b"))
        log.done(0, T0 + 75, output(proc_start=T0 + 52.0, pickup=T0 + 70.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [L.CAPACITY_WAIT])
        self.assertEqual(lab.evidence["waits"]["capacity_s"], {"lo": 40.0, "mid": 47.5, "hi": 50.0})
        self.assertEqual(lab.evidence["waits"]["unexplained_s"], {"lo": 2.0, "mid": 4.5, "hi": 7.0})
        self.assertEqual(lab.evidence["polls"]["serving_statuses"], [L.ABSENT, "RUNNING"])
        self.assertEqual(lab.evidence["modifiers"][L.CAPACITY_WAIT]["lo_s"], 40.0)

    def test_an_empty_worker_list_counts_as_capacity(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 40, 5)
        log.polls(T0 + 45, T0 + 55, 5, worker("RUNNING"))
        log.done(0, T0 + 65, output(proc_start=T0 + 47.0, pickup=T0 + 60.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [L.CAPACITY_WAIT])
        self.assertEqual(lab.evidence["waits"]["capacity_s"], {"lo": 35.0, "mid": 42.5, "hi": 45.0})

    def test_failed_polls_are_skipped(self):
        base = cold_cached_log()
        noisy = cold_cached_log()
        noisy.poll(T0 + 1, worker("INITIALIZING"), http_status=503)
        noisy.failed_poll(T0 + 2)  # workers null
        noisy.add("workers", T0 + 2.5, endpoint_id="test-endpoint-0001", summary={}, workers=[worker("THROTTLED")])  # no status
        noisy.poll(T0 + 2.8, worker("UNHEALTHY"), http_status=429)
        a, b = base.label()[0], noisy.label()[0]
        self.assertEqual(b.label, L.COLD_CACHED)
        self.assertEqual(b.evidence["waits"], a.evidence["waits"])
        self.assertEqual(b.evidence["polls"]["n_failed"], 4)
        self.assertEqual(b.evidence["polls"]["n_ok"], 4)

    def test_only_failed_polls_leave_the_window_unobserved(self):
        log = Log()
        log.submit(0, T0)
        for t in (T0 + 5, T0 + 10, T0 + 15):
            log.failed_poll(t)
        log.done(0, T0 + 30, output(proc_start=T0 + 20.0, pickup=T0 + 25.0))
        waits = log.label()[0].evidence["waits"]
        self.assertEqual(waits["window"], [T0, T0 + 20.0])
        self.assertEqual(waits["unobserved_s"], 20.0)
        self.assertEqual(waits["polls"], 0)
        self.assertEqual(waits["capacity_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})

    def test_unknown_serving_worker_leaves_listed_polls_unobserved_but_empty_lists_count(self):
        # A job with no worker id: polls that list workers are unobserved; polls with an empty list
        # still prove capacity wait (no worker existed).
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("THROTTLED"))
        log.polls(T0 + 25, T0 + 30, 5)  # empty lists
        log.done(0, T0 + 40, output(proc_start=T0 + 34.0, pickup=T0 + 35.0, worker_id=None), worker_id=None)
        lab = log.label()[0]
        waits = lab.evidence["waits"]
        self.assertEqual(waits["window"], [T0, T0 + 34.0])
        self.assertEqual(waits["unobserved_s"], 22.5)  # 0 to the midpoint 22.5 between polls 20 and 25
        self.assertEqual(waits["capacity_s"], {"lo": 5.0, "mid": 11.5, "hi": 14.0})
        # Pre-start too counts only the empty lists: a poll that cannot show the serving worker
        # says nothing about it [M4].
        self.assertEqual(waits["pre_start_s"], waits["capacity_s"])
        for kind in ("initializing_s", "unhealthy_s", "unexplained_s"):
            self.assertEqual(waits[kind], {"lo": 0.0, "mid": 0.0, "hi": 0.0}, kind)
        self.assertEqual(waits["polls"], 6)
        self.assertEqual(lab.modifiers, [])  # lo 5 s is under the 30 s threshold
        cap = lab.evidence["modifiers"][L.CAPACITY_WAIT]
        self.assertTrue(cap["evaluated"])
        self.assertIn("empty worker list", cap["note"])
        self.assertFalse(lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]["evaluated"])
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertIn("serving worker id missing", lab.evidence["reason"])

    def test_censored_start_with_long_empty_lists_gets_capacity_wait(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 60, 5)  # 12 polls, all empty lists
        log.done(0, T0 + 65, output(proc_start=T0 + 62.0, pickup=T0 + 63.0, worker_id=None), worker_id=None)
        lab = log.label()[0]
        self.assertEqual(lab.evidence["waits"]["capacity_s"]["lo"], 55.0)
        self.assertIn(L.CAPACITY_WAIT, lab.modifiers)

    def test_polls_more_than_max_gap_apart_leave_the_middle_unobserved(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("THROTTLED"))
        log.poll(T0 + 200, worker("THROTTLED"))
        log.done(0, T0 + 215, output(proc_start=T0 + 202.0, pickup=T0 + 210.0))
        waits = log.label()[0].evidence["waits"]
        reach = constants.MAX_POLL_GAP_S / 2
        self.assertEqual(waits["unobserved_s"], 200 - 5 - 2 * reach)  # beyond 45 s from either poll
        # Each poll speaks for 45 s on its side of the hole; the first one also back to submit
        # (5 s) and the last one on to the process start (2 s), but those edges have no second poll for lo.
        self.assertEqual(waits["capacity_s"], {"lo": 2 * reach, "mid": 5 + 2 * reach + 2, "hi": 5 + 2 * reach + 2})

    def test_across_a_long_gap_hi_reaches_the_observed_side_of_the_other_poll(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("THROTTLED"))
        log.poll(T0 + 200, worker("RUNNING"))
        log.done(0, T0 + 215, output(proc_start=T0 + 205.0, pickup=T0 + 210.0))
        waits = log.label()[0].evidence["waits"]
        reach = constants.MAX_POLL_GAP_S / 2
        # mid: back to submit (5 s) and the THROTTLED poll's own 45 s; lo: the polls disagree;
        # hi: the 45 s beside the RUNNING poll also lie in the interval that touches THROTTLED.
        self.assertEqual(waits["capacity_s"], {"lo": 0.0, "mid": 5 + reach, "hi": 5 + 2 * reach})
        self.assertEqual(waits["unobserved_s"], 200 - 5 - 2 * reach)

    def test_polls_exactly_max_gap_apart_leave_nothing_unobserved(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("RUNNING"))
        log.poll(T0 + 5 + constants.MAX_POLL_GAP_S, worker("RUNNING"))
        log.done(0, T0 + 120, output(proc_start=T0 + 97.0, pickup=T0 + 100.0))
        self.assertEqual(log.label()[0].evidence["waits"]["unobserved_s"], 0.0)

    def test_unexplained_counts_only_up_to_the_process_start(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 95, 5, worker("RUNNING"))
        log.done(0, T0 + 105, output(proc_start=T0 + 40.0, pickup=T0 + 100.0))
        lab = log.label()[0]
        self.assertEqual(lab.evidence["waits"]["unexplained_s"], {"lo": 35.0, "mid": 40.0, "hi": 40.0})
        self.assertEqual(lab.modifiers, [L.UNEXPLAINED_DELAY])
        check = lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]
        self.assertEqual((check["until_wall"], check["until"]), (T0 + 40.0, "process start"))
        # The same polls with the process starting at +30 stay under the threshold.
        log.events[-1]["output"]["proc"]["proc_start_wall"] = T0 + 30.0
        self.assertEqual(log.label()[0].modifiers, [])

    def test_a_listed_idle_serving_worker_before_process_start_is_unexplained(self):
        # The owner's S4 case: IN_QUEUE with the serving worker listed IDLE before Python started.
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 70, 5, worker("IDLE"))
        log.polls(T0 + 75, T0 + 95, 5, worker("RUNNING"))
        log.done(0, T0 + 105, output(proc_start=T0 + 72.0, pickup=T0 + 100.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [L.UNEXPLAINED_DELAY])
        # IDLE and RUNNING are both listed states that explain nothing: lo runs from +5 to +72.
        self.assertEqual(lab.evidence["waits"]["unexplained_s"]["lo"], 67.0)

    def test_an_old_process_has_no_unexplained_time(self):
        lab = warm_pair(61.0).label()[1]
        self.assertEqual(lab.evidence["waits"]["unexplained_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})
        self.assertTrue(lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]["evaluated"])

    def test_window_ends_at_submit_plus_delay_when_pickup_is_unknown(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("THROTTLED"))
        log.done(0, T0 + 40, output(pickup=None, proc_start=None), delay_ms=30_000)
        lab = log.label()[0]
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 30.0])
        self.assertIn("delay_ms", lab.evidence["times"]["window_end_source"])
        self.assertEqual(lab.evidence["reason"], constants.NO_PICKUP)  # delay_ms ends a window, never labels

    def test_a_running_status_ends_the_window_when_pickup_and_delay_are_unknown(self):
        log = Log()
        log.submit(0, T0)
        log.status(T0 + 2, 0, "IN_QUEUE")
        log.status(T0 + 12, 0, "RUNNING")
        log.status(T0 + 20, 0, "FAILED")
        log.done(0, T0 + 21, None, worker_id=None, delay_ms=None, status="FAILED")
        lab = log.label()[0]
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 12.0])
        self.assertIn("RUNNING", lab.evidence["times"]["window_end_source"])

    def test_without_a_submit_the_shape_is_kept_with_a_null_window(self):
        log = Log()
        log.done(0, T0 + 28, output())
        waits = log.label()[0].evidence["waits"]
        self.assertEqual(list(waits), WAIT_KEYS)
        self.assertIsNone(waits["window"])
        self.assertEqual(waits["capacity_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})
        self.assertEqual(waits["pre_start_s"], {"lo": 0.0, "mid": 0.0, "hi": 0.0})


class Flapping(unittest.TestCase):
    def test_flapping_parked_worker_does_not_make_cold_pull(self):
        log = Log()
        log.submit(0, T0)
        flap = ["IDLE", "INITIALIZING", "INITIALIZING", "IDLE", "THROTTLED", "INITIALIZING", "IDLE", "INITIALIZING",
                "INITIALIZING", "THROTTLED", "IDLE", "INITIALIZING"]
        for i, status in enumerate(flap):
            log.poll(T0 + 5 + 5 * i, worker(status), worker("IDLE", wid="worker-b"))
        log.polls(T0 + 65, T0 + 80, 5, worker("RUNNING"), worker("INITIALIZING", wid="worker-b"))
        log.done(0, T0 + 90, output(proc_start=T0 + 66.0, pickup=T0 + 85.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertTrue(lab.evidence["polls"]["flapping"])
        self.assertEqual(lab.evidence["polls"]["initializing_run_s"], 5.0)
        self.assertNotIn(L.CAPACITY_WAIT, lab.modifiers)

    def test_another_workers_long_initializing_run_is_not_the_serving_workers(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 85, 5, worker("INITIALIZING", wid="worker-b"), worker("RUNNING"))
        log.done(0, T0 + 95, output(proc_start=T0 + 3.0, pickup=T0 + 90.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["polls"]["max_listed"], 2)


class FailureFallback(unittest.TestCase):
    """Facts from job_done.failure or job_done.error when the handler's output is missing."""

    def failed_warm_log(self, **done_fields):
        log = cold_cached_log()  # job 0: process p1, picked up at +25, ended at +27
        pickup = T0 + 28.5
        log.submit(1, pickup - 0.2, role="warm", prompt_idx=1)
        log.done(1, pickup + 1.0, None, status="FAILED", **done_fields)
        return log, pickup

    def test_a_failed_warm_job_without_output_stays_warm(self):
        pickup = T0 + 28.5
        log, _ = self.failed_warm_log(failure=failure_block(pickup=pickup, end=pickup + 0.8))
        lab = log.label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.evidence["numbers"]["gap_s"], 1.5)
        self.assertIn("previous job's end_wall", lab.evidence["numbers"]["gap_source"])
        self.assertTrue(lab.evidence["numbers"]["proven_warm"])
        identity = lab.evidence["identity"]
        self.assertEqual((identity["facts_source"], identity["failure_type"]), ("job_done.failure", "cuda_oom"))
        self.assertEqual(identity["jobs_served_before_source"], "job_done.failure.jobs_served_before")

    def test_a_platform_error_carrying_proc_uuid_is_a_fallback_too(self):
        pickup = T0 + 28.5
        log, _ = self.failed_warm_log(error=failure_block(pickup=pickup, end=pickup + 0.8))
        lab = log.label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.evidence["identity"]["facts_source"], "job_done.error")

    def test_an_error_without_proc_uuid_is_not(self):
        error = failure_block()
        del error["proc_uuid"]
        log, _ = self.failed_warm_log(error=error)
        log.status(T0 + 28.4, 1, "IN_PROGRESS")  # its pickup evidence [M9]
        lab = log.label()[1]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertIn("output.proc missing", lab.evidence["reason"])
        self.assertIn("FAILED", lab.evidence["reason"])

    def test_a_failed_job_still_anchors_the_next_jobs_gap(self):
        pickup = T0 + 28.5
        log, _ = self.failed_warm_log(failure=failure_block(pickup=pickup, end=pickup + 0.8))
        next_pickup = pickup + 0.8 + 2.0
        log.submit(2, next_pickup - 0.2, role="warm", prompt_idx=2)
        log.done(2, next_pickup + 3.0, output(served_before=2, pickup=next_pickup, since_prev=None))
        lab = log.label()[2]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.evidence["numbers"]["gap_s"], 2.0)
        self.assertEqual(lab.evidence["numbers"]["previous_job_seq"], 1)

    def test_a_new_process_known_only_from_its_failure_is_unlabelled(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        log.done(0, T0 + 28, None, status="FAILED", failure=failure_block(served_before=0, pickup=T0 + 25.0, end=T0 + 26.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertIn("process start unknown", lab.evidence["reason"])
        self.assertEqual(lab.evidence["waits"]["window"], [T0, T0 + 25.0])  # the failure's pickup ends the window

    def test_output_stored_as_a_json_string_is_decoded(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING"))
        log.done(0, T0 + 28, json.dumps(output(pickup_identity={"mismatch": ["pid"]})))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["identity"]["facts_source"], "output")
        self.assertEqual(lab.evidence["identity"]["pickup_identity_mismatch"], ["pid"])

    def test_a_handled_failure_keeps_its_output_facts(self):
        # A handled failure is a COMPLETED job whose output carries `failure` and the full blocks.
        log = warm_pair(1.2)
        log.events[-1]["output"]["failure"] = failure_block(kind="cuda_fault")
        log.events[-1]["failure"] = log.events[-1]["output"]["failure"]
        lab = log.label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.evidence["identity"]["facts_source"], "output")
        self.assertEqual(lab.evidence["identity"]["failure_type"], "cuda_fault")


class Unlabelled(unittest.TestCase):
    def assert_unlabelled(self, log, reason_fragment):
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["rule"], 8)
        self.assertIn(reason_fragment, lab.evidence["reason"])
        self.assertEqual(lab.evidence["checks"][-1]["result"], "not evaluable")
        return lab

    def test_cancelled_job_without_output_or_pickup_is_never_picked_up(self):
        log = Log()
        log.submit(0, T0)
        log.done(0, T0 + 2700, None, worker_id=None, status="CANCELLED")
        self.assert_unlabelled(log, constants.NO_PICKUP)

    def test_a_job_a_stop_cancelled_while_it_ran_has_no_in_worker_facts(self):
        log = Log()
        log.submit(0, T0)
        log.status(T0 + 30, 0, "IN_PROGRESS")
        log.done(0, T0 + 60, None, worker_id=None, status="CANCELLED")
        lab = self.assert_unlabelled(log, "output.proc missing")
        self.assertIn("job status CANCELLED", lab.evidence["reason"])

    def test_output_without_proc(self):
        log = Log()
        log.submit(0, T0)
        log.status(T0 + 10, 0, "IN_PROGRESS")
        log.done(0, T0 + 30, {"schema": constants.JOB_SCHEMA, "kind": "generate"}, status="FAILED")
        self.assert_unlabelled(log, "output.proc missing")

    def test_new_process_without_process_start(self):
        log = cold_cached_log()
        log.events[-1]["output"]["proc"]["proc_start_wall"] = None
        self.assert_unlabelled(log, "proc_start_wall missing")

    def test_new_process_without_submit(self):
        log = Log()
        log.done(0, T0 + 28, output())
        self.assert_unlabelled(log, "submit event missing")

    def test_no_usable_poll_between_submit_and_pickup(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("RUNNING"), http_status=429)
        log.done(0, T0 + 28, output())
        lab = self.assert_unlabelled(log, "no usable workers poll")
        self.assertEqual(lab.evidence["polls"]["n_failed"], 1)

    def test_serving_worker_never_listed(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("RUNNING", wid="worker-b"))
        log.done(0, T0 + 28, output())
        self.assert_unlabelled(log, "serving worker never listed")

    def test_polls_with_a_long_hole(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("RUNNING"))
        log.poll(T0 + 100, worker("RUNNING"))
        log.done(0, T0 + 115, output(pickup=T0 + 110.0))
        lab = self.assert_unlabelled(log, "unobserved")
        self.assertEqual(lab.evidence["polls"]["max_gap_s"], 95.0)

    def test_old_process_with_unknown_gap(self):
        log = Log()
        log.submit(1, T0, role="warm")
        log.done(1, T0 + 3, output(served_before=2, pickup=T0 + 0.2, since_prev=None))
        self.assert_unlabelled(log, "gap since the process's previous job is unknown")


class Modifiers(unittest.TestCase):
    def test_capacity_wait_when_the_serving_worker_is_throttled(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 45, 5, worker("THROTTLED"))
        log.polls(T0 + 50, T0 + 65, 5, worker("RUNNING"))
        log.done(0, T0 + 75, output(proc_start=T0 + 52.0, pickup=T0 + 70.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [L.CAPACITY_WAIT])
        self.assertEqual(lab.evidence["waits"]["capacity_s"], {"lo": 40.0, "mid": 47.5, "hi": 50.0})
        self.assertFalse(lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]["fired"])

    def test_a_short_throttle_is_reported_but_not_a_capacity_wait(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 25, 5, worker("THROTTLED"))
        log.polls(T0 + 30, T0 + 40, 5, worker("RUNNING"))
        log.done(0, T0 + 50, output(proc_start=T0 + 31.0, pickup=T0 + 45.0))
        lab = log.label()[0]
        self.assertEqual(lab.modifiers, [])
        self.assertEqual(lab.evidence["waits"]["capacity_s"], {"lo": 20.0, "mid": 27.5, "hi": 30.0})

    def test_capacity_wait_fires_strictly_above_the_threshold(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 35, 5, worker("THROTTLED"))  # lo exactly 30 s
        log.polls(T0 + 40, T0 + 50, 5, worker("RUNNING"))
        log.done(0, T0 + 60, output(proc_start=T0 + 41.0, pickup=T0 + 55.0))
        lab = log.label()[0]
        self.assertEqual(lab.evidence["waits"]["capacity_s"]["lo"], constants.CAPACITY_WAIT_S)
        self.assertEqual(lab.modifiers, [])

    def test_another_workers_throttling_is_not_the_serving_workers(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 60, 5, worker("THROTTLED", wid="worker-b"), worker("RUNNING"))
        log.done(0, T0 + 70, output(proc_start=T0 + 3.0, pickup=T0 + 65.0))
        lab = log.label()[0]
        self.assertNotIn(L.CAPACITY_WAIT, lab.modifiers)
        self.assertEqual(lab.evidence["polls"]["max_listed"], 2)

    def test_unexplained_delay(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 75, 5, worker("RUNNING"))
        log.done(0, T0 + 85, output(proc_start=T0 + 60.0, pickup=T0 + 80.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [L.UNEXPLAINED_DELAY])
        # Polls at +5 ... +60 all saw RUNNING; the first 5 s before any poll are never lo.
        self.assertEqual(lab.evidence["waits"]["unexplained_s"], {"lo": 55.0, "mid": 60.0, "hi": 60.0})

    def test_initializing_time_is_not_unexplained(self):
        lab = initializing_log(70.0).label()[0]
        self.assertEqual(lab.label, L.COLD_PULL)
        self.assertEqual(lab.modifiers, [])
        self.assertLess(lab.evidence["waits"]["unexplained_s"]["lo"], constants.UNEXPLAINED_DELAY_S)

    def crash_restart_log(self, running_until=5.0):
        """A failed boot listed RUNNING from +5 to `running_until`, an UNHEALTHY back-off in polls
        every 5 s up to +50, then the process that serves the job starts at +56."""
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + running_until, 5, worker("RUNNING"))
        log.polls(T0 + running_until + 5, T0 + 50, 5, worker("UNHEALTHY"))
        log.polls(T0 + 55, T0 + 70, 5, worker("RUNNING"))
        log.done(0, T0 + 80, output(proc_start=T0 + 56.0, pickup=T0 + 75.0))
        return log

    def test_the_unhealthy_back_off_is_not_an_unexplained_delay(self):
        lab = self.crash_restart_log().label()[0]
        self.assertEqual(lab.label, L.UNHEALTHY_RESTART)
        self.assertEqual(lab.modifiers, [])
        waits = lab.evidence["waits"]
        self.assertEqual(waits["unhealthy_s"]["lo"], 40.0)  # UNHEALTHY at +10 ... +50
        # Only the RUNNING stretches count: lo is the 1 s between the RUNNING poll at +55 and the
        # process start at +56.
        self.assertEqual(waits["unexplained_s"], {"lo": 1.0, "mid": 11.0, "hi": 16.0})
        check = lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]
        self.assertTrue(check["evaluated"])
        self.assertFalse(check["fired"])

    def test_a_long_running_stretch_before_the_back_off_still_counts(self):
        lab = self.crash_restart_log(running_until=45.0).label()[0]
        self.assertEqual(lab.label, L.UNHEALTHY_RESTART)
        self.assertEqual(lab.modifiers, [L.UNEXPLAINED_DELAY])
        self.assertEqual(lab.evidence["waits"]["unexplained_s"]["lo"], 41.0)  # +5 ... +45, and +55 ... +56

    def test_unobserved_time_is_never_unexplained(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 65, T0 + 75, 5, worker("RUNNING"))
        log.done(0, T0 + 85, output(proc_start=T0 + 60.0, pickup=T0 + 80.0))
        lab = log.label()[0]
        self.assertNotIn(L.UNEXPLAINED_DELAY, lab.modifiers)
        self.assertTrue(lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]["evaluated"])
        self.assertEqual(lab.evidence["waits"]["unexplained_s"]["lo"], 0.0)
        self.assertEqual(lab.evidence["waits"]["unobserved_s"], 20.0)

    def test_modifiers_combine_with_an_unlabelled_job(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 40, 5)
        log.polls(T0 + 45, T0 + 55, 5, worker("RUNNING"))
        log.done(0, T0 + 65, output(proc_start=None, pickup=T0 + 60.0))
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.modifiers, [L.CAPACITY_WAIT])
        self.assertFalse(lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]["evaluated"])
        self.assertEqual(lab.evidence["modifiers"][L.UNEXPLAINED_DELAY]["reason"], "process start unknown")


class RuleOrder(unittest.TestCase):
    def test_pre_started_beats_cold_pull(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 1, T0 + 71, 5, worker("INITIALIZING"))
        log.done(0, T0 + 80, output(proc_start=T0 - 30.0, pickup=T0 + 75.0))
        self.assertEqual(log.label()[0].label, L.PRE_STARTED)

    def test_cold_pull_beats_unhealthy_restart(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 70, 5, worker("INITIALIZING"))
        log.poll(T0 + 75, worker("UNHEALTHY"))
        log.polls(T0 + 80, T0 + 95, 5, worker("RUNNING"))
        log.done(0, T0 + 105, output(proc_start=T0 + 81.0, pickup=T0 + 100.0))
        self.assertEqual(log.label()[0].label, L.COLD_PULL)

    def test_a_short_initializing_run_leaves_unhealthy_restart(self):
        log = Log()
        log.submit(0, T0)
        log.poll(T0 + 5, worker("INITIALIZING"))
        log.poll(T0 + 10, worker("UNHEALTHY"))
        log.polls(T0 + 15, T0 + 30, 5, worker("RUNNING"))
        log.done(0, T0 + 40, output(proc_start=T0 + 16.0, pickup=T0 + 35.0))
        self.assertEqual(log.label()[0].label, L.UNHEALTHY_RESTART)

    def test_resumed_beats_cold_pull(self):
        log = warm_pair(61.0)
        submit_t = log.events[-2]["submit_wall"]
        log.polls(submit_t - 70, submit_t + 0.1, 5, worker("INITIALIZING"))
        self.assertEqual(log.label()[1].label, L.RESUMED)

    def test_warm_beats_every_new_process_rule(self):
        log = warm_pair(1.0)
        log.events[-1]["output"]["proc"]["proc_start_wall"] = None  # rule 4 would need it
        self.assertEqual(log.label()[1].label, L.WARM)

    def test_the_trail_lists_rules_in_order(self):
        lab = cold_cached_log().label()[0]
        self.assertEqual([c["rule"] for c in lab.evidence["checks"]], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([c["result"] for c in lab.evidence["checks"]], ["no"] * 6 + ["match"])

    def test_an_unevaluable_rule_stops_the_walk(self):
        # Rule 4 cannot be evaluated, so the INITIALIZING run (rule 5) must not label the job.
        log = initializing_log(70.0)
        log.events[-1]["output"]["proc"]["proc_start_wall"] = None
        lab = log.label()[0]
        self.assertEqual(lab.label, L.UNLABELLED)
        self.assertEqual(lab.evidence["checks"][-1]["rule"], 4)


class NeverFromDelayMs(unittest.TestCase):
    def scenarios(self):
        yield cold_cached_log()
        yield warm_pair(1.2)
        yield warm_pair(61.0)  # UNLABELLED, scale-down unobserved
        yield resumed_pair()
        yield no_scale_down_pair()
        yield gap_pair(statuses=["RUNNING", "IDLE", "RUNNING"])
        yield gap_pair(statuses=["RUNNING"])  # only a poll inside the idle timeout
        yield gap_log(gap_s=70.0, polls=[(62.0, "RUNNING")], submit_lead=10.0)  # RUNNING only after submit
        yield gap_log(gap_s=70.0, polls=[(65.0, "INITIALIZING")], submit_lead=10.0)
        yield LateStopAndDecisions().mixed_log()
        yield initializing_log(70.0)
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 75, 5, worker("RUNNING"))
        log.done(0, T0 + 85, output(proc_start=T0 + 60.0, pickup=T0 + 80.0))
        yield log

    def test_changing_delay_ms_changes_no_label_modifier_or_wait(self):
        for log in self.scenarios():
            base = log.label()
            for delay_ms in (0, 50, 45 * 60 * 1000, 10**9):
                other = copy.deepcopy(log)
                for event in other.events:
                    if event["type"] == "job_done":
                        event["delay_ms"] = delay_ms
                changed = other.label()
                self.assertEqual([lab.label for lab in changed], [lab.label for lab in base])
                self.assertEqual([lab.modifiers for lab in changed], [lab.modifiers for lab in base])
                self.assertEqual([lab.evidence["numbers"] for lab in changed], [lab.evidence["numbers"] for lab in base])
                self.assertEqual([lab.evidence["waits"] for lab in changed], [lab.evidence["waits"] for lab in base])
                self.assertEqual([lab.evidence["gap_polls"] for lab in changed], [lab.evidence["gap_polls"] for lab in base])
                self.assertEqual([lab.evidence["container"] for lab in changed], [lab.evidence["container"] for lab in base])

    def test_a_huge_delay_alone_adds_no_modifier(self):
        log = warm_pair(1.2)
        log.events[-1]["delay_ms"] = 20 * 60 * 1000
        lab = log.label()[1]
        self.assertEqual(lab.label, L.WARM)
        self.assertEqual(lab.modifiers, [])
        self.assertEqual(lab.evidence["times"]["delay_ms_reported"], 1_200_000.0)

    def test_delay_ms_is_used_only_for_the_reported_clock_residual(self):
        log = cold_cached_log()
        log.events[-1]["delay_ms"] = 24_500
        lab = log.label()[0]
        self.assertEqual(lab.evidence["times"]["clock_residual_s"], 0.5)  # 25.0 - 24.5


class Evidence(unittest.TestCase):
    def test_serving_worker_is_matched_by_id(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("INITIALIZING", wid="worker-b"), worker("RUNNING"))
        log.done(0, T0 + 28, output())
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["identity"]["serving_worker_source"], "job_done.worker_id")

    def test_serving_worker_falls_back_to_the_pod_id_inside_the_container(self):
        log = initializing_log(70.0)
        log.events[-1]["worker_id"] = None
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_PULL)
        self.assertIn("output.proc.worker_id", lab.evidence["identity"]["serving_worker_source"])

    def test_idle_is_recorded_but_is_not_evidence_for_a_rule(self):
        log = Log()
        log.submit(0, T0)
        log.polls(T0 + 5, T0 + 20, 5, worker("IDLE"))
        log.done(0, T0 + 28, output())
        lab = log.label()[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.evidence["polls"]["serving_statuses"], ["IDLE"])

    def test_runs_are_labelled_independently(self):
        mine = cold_cached_log()
        other = Log(run_id="run-other")
        other.polls(T0 + 1, T0 + 60, 1)  # an empty worker list for another endpoint
        lab = L.label_jobs(other.events + mine.events, 5.0)[0]
        self.assertEqual(lab.label, L.COLD_CACHED)
        self.assertEqual(lab.modifiers, [])

    def test_resumed_evidence_names_the_previous_job(self):
        lab = resumed_pair().label()[1]
        self.assertEqual(lab.label, L.RESUMED)
        nums = lab.evidence["numbers"]
        self.assertTrue(nums["previous_job_in_log"])
        self.assertEqual(nums["previous_job_seq"], 0)
        self.assertTrue(nums["previous_worker_agrees"])

    def test_output_schema_and_run_settings_are_recorded(self):
        lab = cold_cached_log().label()[0]
        self.assertEqual(lab.evidence["identity"]["output_schema"], "s2zb.job.v2")
        polls = lab.evidence["polls"]
        self.assertEqual((polls["workers_max"], polls["uptime_lag_s"]), (1, constants.UPTIME_LAG_S))


if __name__ == "__main__":
    unittest.main()

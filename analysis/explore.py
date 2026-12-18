"""Every number in the paper that the registered analysis does not give.

The protocol's analysis plan specifies none of this, so it is exploratory, except flashboot_test, which
repeats the registered test. The main result is the billing rule (Equation 1 of the paper):

    cost = hourly price / 3600 * sum over worker runs of
           (end of the last job + 5 s idle timeout - worker start)

PROTOCOL.md (Section 10) already compares both pilot bills with this rule, but does not register it as
a test. Which rows of the worker list count, and everything else here, was settled later.

Reads data/ and, for the registered formulas, results/reconcile.json. Writes results/exploratory.json.
Run:  uv run --project harness python analysis/explore.py
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation, mean, median
from typing import Callable

import study
from study import IDLE_TIMEOUT_S, MODELS, ROOT, WARM_LIMIT_S, Endpoint, WorkerRun, of_type, phase

SEED = 20261216
RESAMPLES = 10_000


# ---------------------------------------------------------------------------------------------
# The billing rule


def score(endpoints: list[Endpoint], predict: Callable[[WorkerRun], float]) -> dict:
    """Compare every bill with the sum of predict(worker run), in seconds.

    A bill matches if it is within the registered tolerance: 1% of the bill or 1 s per worker
    run, whichever is larger.
    """
    rows = {}
    for endpoint in endpoints:
        predicted = sum(predict(run) for run in endpoint.worker_runs)
        miss = endpoint.billed_s - predicted
        rows[endpoint.run_id] = {
            "billed_s": endpoint.billed_s,
            "predicted_s": predicted,
            "miss_s": miss,
            "miss_pct": 100 * miss / endpoint.billed_s,
            "allowed_s": endpoint.allowed_s,
            "matches": abs(miss) <= endpoint.allowed_s,
        }
    billed = sum(row["billed_s"] for row in rows.values())
    predicted = sum(row["predicted_s"] for row in rows.values())
    return {
        "matched": sum(row["matches"] for row in rows.values()),
        "largest_error_pct": max(abs(row["miss_pct"]) for row in rows.values()),
        "total_error_pct": 100 * (billed / predicted - 1),
        "endpoints": rows,
    }


def billing_rule(endpoints: list[Endpoint]) -> dict:
    result = score(endpoints, WorkerRun.rule_s)
    misses = [row["miss_s"] for row in result["endpoints"].values()]
    result["worker_runs"] = sum(len(endpoint.worker_runs) for endpoint in endpoints)
    result["worker_runs_per_endpoint"] = [pick(len(endpoint.worker_runs) for endpoint in endpoints)
                                          for pick in (min, max)]
    result["bills_above_rule"] = sum(miss > 0 for miss in misses)
    result["mean_miss_per_worker_run_s"] = sum(misses) / result["worker_runs"]
    result["whole_second_bills"] = sum(
        abs(endpoint.billed_s - round(endpoint.billed_s)) < 1e-3 for endpoint in endpoints
    )
    return result


def end_from_reported_times(run: WorkerRun) -> float:
    """The rule, with the last job's end taken from Runpod's figures, not the program's clock."""
    last = run.jobs[-1]
    end = last.submitted_at + last.wait_s + last.execution_s
    return end + IDLE_TIMEOUT_S - run.worker_started_at


def stress_tests(endpoints: list[Endpoint]) -> dict:
    """Change one part of the rule at a time, and see whether the bills still match."""

    def brief(predict: Callable[[WorkerRun], float]) -> dict:
        result = score(endpoints, predict)
        return {"matched": result["matched"], "largest_error_pct": result["largest_error_pct"]}

    tests = {
        f"idle timeout {seconds:g} s": brief(lambda run, s=seconds: run.rule_s(idle_s=s))
        for seconds in (3, 4, 4.5, 5.5, 6, 7)
    }
    tests["each worker run rounded up"] = brief(lambda run: math.ceil(run.rule_s()))
    tests["end from Runpod's reported times"] = brief(end_from_reported_times)
    return tests


def second_clock(endpoints: list[Endpoint]) -> dict:
    """Would the bills match from the other clock in Runpod's worker list as well?

    A row shows `uptimeSeconds` beside `startedAt`. In fresh starts that uptime counts from a later
    moment. The earliest such moment over the polls of a worker run is used, because a reported
    uptime can lag behind.
    """
    begins: dict[int, float] = {}
    for endpoint in endpoints:
        polls = of_type(endpoint.events, "workers")
        for run in (run for run in endpoint.worker_runs if run.fresh):
            first, last = run.jobs[0], run.jobs[-1]
            begins[id(run)] = min(
                poll["t_recv"] - row["uptimeSeconds"]
                for poll in polls
                if first.submitted_at <= poll["t_recv"] <= last.ended_at + IDLE_TIMEOUT_S
                for row in poll["workers"]
                if row["id"] == first.worker and row.get("uptimeSeconds") is not None
                and abs(study.timestamp(row["startedAt"]) - run.worker_started_at) < 0.001
            )
    fresh = [run for endpoint in endpoints for run in endpoint.worker_runs if run.fresh]
    later = [begins[id(run)] - run.worker_started_at for run in fresh]
    before_program = [run.jobs[0].program_started_at - begins[id(run)] for run in fresh]
    from_uptime = score(endpoints, lambda run: run.rule_s() - (
        begins[id(run)] - run.worker_started_at if run.fresh else 0))
    return {
        "begins_after_worker_start_s": [min(later), median(later), max(later)],
        "begins_before_program_start_s": [min(before_program), median(before_program), max(before_program)],
        "bills_matched_from_it": from_uptime["matched"],
        "largest_error_pct": from_uptime["largest_error_pct"],
    }


def shuffled_launch_delays(endpoints: list[Endpoint]) -> dict:
    """Give every fresh start a launch delay drawn at random from all of them (with replacement).

    If the rule worked only because the delays are alike on average, this would match as well.
    """
    rng = random.Random(SEED)
    pool = [r.launch_delay_s for e in endpoints for r in e.worker_runs if r.fresh]
    counts = []
    for _ in range(RESAMPLES):
        matched = 0
        for endpoint in endpoints:
            predicted = sum(
                run.rule_s() - run.launch_delay_s + rng.choice(pool) if run.fresh else run.rule_s()
                for run in endpoint.worker_runs
            )
            matched += abs(endpoint.billed_s - predicted) <= endpoint.allowed_s
        counts.append(matched)
    return {
        "draws": RESAMPLES,
        "median_matched": median(counts),
        "best_matched": max(counts),
        "share_with_all_matched": counts.count(len(endpoints)) / RESAMPLES,
    }


def worker_runs_by_pickup(endpoints: list[Endpoint]) -> dict:
    """Worker runs by run id and first pick-up, the link to the sessions of the registered analysis."""
    return {
        (endpoint.run_id, round(run.jobs[0].picked_up_at, 2)): run
        for endpoint in endpoints for run in endpoint.worker_runs
    }


def linked_hours(endpoints: list[Endpoint], reconcile: dict) -> dict:
    """The rule against the finest split that the bills allow: hours joined by a worker run."""
    runs = worker_runs_by_pickup(endpoints)
    sessions = {s["session_id"]: s for s in reconcile["sessions"] if s["start_def"] == "a"}
    misses, per_run = [], []
    for group in (g for g in reconcile["groups"] if g["start_def"] == "a"):
        members = [sessions[session_id] for session_id in group["session_ids"]]
        predicted = sum(
            runs[(s["run_id"], round(s["first_pickup_wall"], 2))].rule_s() for s in members
        )
        misses.append(group["billed_s"] - predicted)
        per_run.append(misses[-1] / len(members))
    return {
        "groups": len(misses),
        "largest_miss_s": max(abs(miss) for miss in misses),
        "per_worker_run_s": [min(per_run), max(per_run)],
    }


def registered_formulas(endpoints: list[Endpoint], reconcile: dict) -> dict:
    """Both registered formulas as scored, and the variant without rounding that was tried first."""
    by_run = {endpoint.run_id: endpoint for endpoint in endpoints}
    result = {}
    for name, definition in (("registered formula", "b"), ("second formula", "a")):
        rows = [row for row in reconcile["endpoints"] if row["start_def"] == definition]
        unrounded: dict[str, float] = defaultdict(float)
        for session in reconcile["sessions"]:
            if session["start_def"] == definition:
                unrounded[session["run_id"]] += session["billed_s_raw"]
        errors = {run_id: by_run[run_id].billed_s - total for run_id, total in unrounded.items()}
        result[name] = {
            "matched": sum(abs(row["error_s"]) <= row["tolerance_s"] for row in rows),
            "miss_s": {row["run_ids"][0]: row["error_s"] for row in rows},
            "miss_pct": {row["run_ids"][0]: 100 * row["error_frac"] for row in rows},
            "matched_without_rounding": sum(
                abs(error) <= by_run[run_id].allowed_s for run_id, error in errors.items()
            ),
            "largest_error_without_rounding_pct": max(
                100 * abs(error) / by_run[run_id].billed_s for run_id, error in errors.items()
            ),
        }
    return result


def from_second_formula_to_rule(endpoints: list[Endpoint], reconcile: dict) -> dict:
    """Turn the second registered formula into the rule, one change at a time."""
    runs = worker_runs_by_pickup(endpoints)
    pairs = [(s, runs[(s["run_id"], round(s["first_pickup_wall"], 2))])
             for s in reconcile["sessions"] if s["start_def"] == "a"]
    session = {id(run): s for s, run in pairs}

    def start(run: WorkerRun) -> float:
        return run.jobs[0].picked_up_at - run.worker_started_at

    def unrounded(run: WorkerRun) -> float:
        return session[id(run)]["billed_s_raw"]

    def any_poll(run: WorkerRun) -> float:
        return unrounded(run) - session[id(run)]["start_s"] + start(run)

    steps = {
        "second formula": lambda run: session[id(run)]["billed_s"],
        "not rounded up": unrounded,
        "worker start from any poll": any_poll,
        "last worker run not extended": lambda run: any_poll(run) - session[id(run)]["drain_extension_s"],
        "last job's end from the program's clock (the rule)": WorkerRun.rule_s,
    }
    scores = {name: score(endpoints, predict) for name, predict in steps.items()}
    fallback = [(s, run) for s, run in pairs if s["started_at_wall"] is None]
    longer = [job.execution_s - (job.ended_at - job.picked_up_at) for _, run in pairs for job in run.jobs]
    return {
        "steps": {name: {"matched": row["matched"], "largest_error_pct": row["largest_error_pct"]}
                  for name, row in scores.items()},
        "second_formula_above_rule_s": {
            "in all": sum(s["billed_s"] - run.rule_s() for s, run in pairs),
            "rounding": sum(s["billed_s"] - s["billed_s_raw"] for s, _ in pairs),
            "extended ends": sum(s["drain_extension_s"] for s, _ in pairs),
            "worker starts": sum(s["start_s"] - start(run) for s, run in pairs),
            "reported execution times": sum(
                s["billed_s_raw"] - s["start_s"] - s["drain_extension_s"] - IDLE_TIMEOUT_S
                - (run.jobs[-1].ended_at - run.jobs[0].picked_up_at) for s, run in pairs),
        },
        "reported_execution_above_program_s": median(longer),
        "starts_without_a_time_before_pickup": {
            "all": len(fallback),
            "whole wait used": sum(abs(s["start_s"] - run.jobs[0].wait_s) < 1e-6 for s, run in fallback),
            "part of the wait used": sum(0 < s["start_s"] < run.jobs[0].wait_s - 1e-6 for s, run in fallback),
            "nothing used": sum(s["start_s"] == 0 for s, _ in fallback),
        },
    }


def own_records(endpoints: list[Endpoint]) -> dict:
    """Can a customer do without Runpod's times? Count each worker run from the request.

    The worker starts shortly after the request, unless it has to wait for a GPU or for the download
    of the container image. So a constant is taken off, and nothing that Runpod reports is used.
    """
    queues = sorted(run.queue_s for endpoint in endpoints for run in endpoint.worker_runs)
    short = [queue for queue in queues if queue < 3]

    def from_request(constant_s: float) -> Callable[[WorkerRun], float]:
        return lambda run: run.rule_s() + run.queue_s - constant_s

    def brief(predict: Callable[[WorkerRun], float]) -> dict:
        result = score(endpoints, predict)
        return {"matched": result["matched"],
                "missed": [run_id for run_id, row in result["endpoints"].items() if not row["matches"]],
                "largest_error_of_a_match_pct": max(
                    abs(row["miss_pct"]) for row in result["endpoints"].values() if row["matches"])}

    # the constant that would make each bill exact, and for each endpoint the median of the other eleven
    implied = {
        endpoint.run_id: (sum(run.rule_s() + run.queue_s for run in endpoint.worker_runs)
                          - endpoint.billed_s) / len(endpoint.worker_runs)
        for endpoint in endpoints
    }
    others = {id(run): median(value for run_id, value in implied.items() if run_id != endpoint.run_id)
              for endpoint in endpoints for run in endpoint.worker_runs}

    def downloads_apart(constant_s: float) -> Callable[[WorkerRun], float]:
        """The two starts with a download are counted from 4 s before the program's own start."""
        def predict(run: WorkerRun) -> float:
            job = run.jobs[0]
            start = job.program_started_at - 4 if run.download else job.submitted_at + constant_s
            return run.jobs[-1].ended_at + IDLE_TIMEOUT_S - start
        return predict

    return {
        "worker_started_within_3_s": len(short),
        "range_of_these_s": [short[0], short[-1]],
        "median_of_these_s": median(short),
        "the_others_s": queues[len(short):],
        "request plus 1 s": brief(from_request(1.0)),
        "request plus 1.5 s": brief(from_request(1.5)),
        "request plus 2 s": brief(from_request(2.0)),
        "request plus a constant from the other bills": {
            "constants_s": [min(others.values()), max(others.values())],
            **brief(lambda run: run.rule_s() + run.queue_s - others[id(run)]),
        },
        **{f"request plus {seconds:g} s, downloads apart": brief(downloads_apart(seconds))
           for seconds in (1.0, 1.5, 2.0)},
    }


def from_reported_wait(endpoints: list[Endpoint]) -> dict:
    """The simplest formula: the whole reported wait of the first job counts as billed.

    The author had used it on bills of the live app before this study (supplement, Section S4).
    All its times are those that Runpod reports. The sum is rounded up to a whole second.
    """
    def predict(run: WorkerRun) -> float:
        pickups = [job.submitted_at + job.wait_s for job in run.jobs]
        pauses = [later - (earlier + job.execution_s)
                  for job, earlier, later in zip(run.jobs, pickups, pickups[1:])]
        return math.ceil(run.jobs[0].wait_s + sum(job.execution_s for job in run.jobs)
                         + sum(min(max(pause, 0), IDLE_TIMEOUT_S) for pause in pauses) + IDLE_TIMEOUT_S)

    result = score(endpoints, predict)
    return {"matched": result["matched"],
            "too_high": sum(row["miss_s"] < 0 for row in result["endpoints"].values())}


def bill_readings(endpoints: list[Endpoint], data: Path) -> dict:
    """When was each main bill read, in hours after its endpoint was deleted, and did it change?"""
    readings = study.load_bill_readings(data)
    first, later, changed = [], [], 0
    for endpoint in endpoints:
        deleted = of_type(endpoint.events, "endpoint_deleted")[0]["deleted_wall"]
        hours = [(reading["read_wall"] - deleted) / 3600 for reading in readings[endpoint.run_id]]
        amounts = {round(sum(float(record["totalAmount"]) for record in reading["response"]["records"]), 9)
                   for reading in readings[endpoint.run_id]}
        first.append(hours[0])
        later += hours[1:]
        changed += len(amounts) > 1
    return {"first_h": [min(first), max(first)], "later_h": [min(later), max(later)], "changed": changed}


def old_uptimes(endpoints: list[Endpoint], limit_s: float = 45) -> dict:
    """The protocol takes an uptime older than 45 s as that of a stopped worker. Was that safe?"""
    ages, during_a_job = [], 0
    for endpoint in endpoints:
        for poll in of_type(endpoint.events, "workers"):
            for row in poll["workers"]:
                if row.get("uptimeSeconds") is None or not row.get("startedAt"):
                    continue
                ages.append(poll["t_recv"] - study.timestamp(row["startedAt"]) - row["uptimeSeconds"])
                during_a_job += ages[-1] > limit_s and any(
                    job.worker == row["id"] and job.picked_up_at <= poll["t_recv"] <= job.ended_at
                    for job in endpoint.jobs)
    return {"rows": len(ages), "older": sum(age > limit_s for age in ages), "older_during_a_job": during_a_job,
            "oldest_s": max(ages)}


def first_process(endpoints: list[Endpoint]) -> dict:
    """Is the reported worker start the start of the container's first process? (It is not.)"""
    started = {}  # wall time of the first process in the container, by program
    for endpoint in endpoints:
        for event in of_type(endpoint.events, "job_done"):
            proc = event["output"]["proc"]
            started[(proc["boot_id"], proc["proc_start_boot_s"], proc["pid"])] = (
                proc["proc_start_wall"] - (proc["proc_start_boot_s"] - proc["pid1_start_boot_s"]))
    fresh = [run for endpoint in endpoints for run in endpoint.worker_runs if run.fresh]
    after = [started[run.jobs[0].process] - run.worker_started_at for run in fresh]
    before = [run.jobs[0].program_started_at - started[run.jobs[0].process] for run in fresh]
    counted = score(endpoints, lambda run: run.rule_s() - (
        started[run.jobs[0].process] - run.worker_started_at if run.fresh else 0))
    return {
        "after_worker_start_s": [min(after), median(after), max(after)],
        "before_program_start_s": [min(before), median(before), max(before)],
        "bills_matched_from_it": counted["matched"],
    }


def idle_timeouts_that_fit(endpoints: list[Endpoint]) -> list[float]:
    """The shortest and the longest idle timeout with which the rule still matches all 12 bills."""
    spare = [(endpoint.billed_s - sum(run.rule_s() for run in endpoint.worker_runs), endpoint)
             for endpoint in endpoints]
    return [
        IDLE_TIMEOUT_S + max((miss - e.allowed_s) / len(e.worker_runs) for miss, e in spare),
        IDLE_TIMEOUT_S + min((miss + e.allowed_s) / len(e.worker_runs) for miss, e in spare),
    ]


def against_whole_bill(endpoints: list[Endpoint]) -> dict:
    """The rule prices GPU time only. How far is it from the whole charge, disk included?"""
    below = [
        100 * (1 - sum(run.rule_s() for run in e.worker_runs) * e.price_per_s
               / sum(float(record["totalAmount"]) for record in e.bill))
        for e in endpoints
    ]
    predicted = sum(run.rule_s() * run.price_per_s for e in endpoints for run in e.worker_runs)
    charged = sum(float(record["gpuAmount"]) for e in endpoints for record in e.bill)
    return {"below_whole_bill_pct": [min(below), max(below)],
            "all_gpu_charges_against_rule_pct": 100 * (charged / predicted - 1)}


def stopped_time(endpoints: list[Endpoint]) -> dict:
    """Is a stopped worker charged with FlashBoot on? The time between the worker runs of one endpoint."""
    here = [endpoint for endpoint in endpoints if endpoint.group == "e3"]
    stopped = sum(after.worker_started_at - before.jobs[-1].ended_at - IDLE_TIMEOUT_S
                  for e in here for before, after in zip(e.worker_runs, e.worker_runs[1:]))
    return {
        "hours": stopped / 3600,
        "usd_at_the_gpu_price": stopped * here[0].price_per_s,
        "usd_charged_for_the_group": sum(float(record["gpuAmount"]) for e in here for record in e.bill),
    }


def why_bills_missed(endpoints: list[Endpoint], reconcile: dict) -> dict:
    """The registered formula's misses, and what becomes of them with the launch delays as they were."""
    constant = {
        s["run_id"]: s["c_s"] for s in reconcile["sessions"]
        if s["start_def"] == "b" and s["start_kind"] == "new_process"
    }
    miss = registered_formulas(endpoints, reconcile)["registered formula"]["miss_s"]
    excess = {
        endpoint.run_id: sum(
            run.launch_delay_s - constant[endpoint.run_id]
            for run in endpoint.worker_runs if run.fresh
        )
        for endpoint in endpoints
    }
    worst = max(miss, key=lambda run_id: abs(miss[run_id]))
    worst_delays = next(
        sorted((r.launch_delay_s for r in e.worker_runs if r.fresh), reverse=True)
        for e in endpoints if e.run_id == worst
    )
    # the registered formula again, with every fresh start's own launch delay in place of the constant
    runs = worker_runs_by_pickup(endpoints)
    corrected: dict[str, float] = defaultdict(float)
    rest: dict[str, float] = defaultdict(float)
    for s in (s for s in reconcile["sessions"] if s["start_def"] == "b"):
        run = runs[(s["run_id"], round(s["first_pickup_wall"], 2))]
        seconds = s["billed_s_raw"] + (run.launch_delay_s - s["c_s"] if run.fresh else 0)
        corrected[s["run_id"]] += math.ceil(seconds)
        rest["rounding"] += math.ceil(seconds) - seconds
        rest["reported execution times"] += sum(job.execution_s - (job.ended_at - job.picked_up_at)
                                                for job in run.jobs)
        rest["extended ends"] += s["drain_extension_s"]
    rest["in all"] = sum(corrected[e.run_id] - e.billed_s for e in endpoints)
    errors = {e.run_id: (e.billed_s - corrected[e.run_id], e) for e in endpoints}
    return {
        "constants_s": sorted({round(value, 2) for value in constant.values()}),
        "mean_delay_s": {e.run_id: mean(r.launch_delay_s for r in e.worker_runs if r.fresh) for e in endpoints},
        "with_true_delays": {
            "matched": sum(abs(error) <= e.allowed_s for error, e in errors.values()),
            "largest_error_pct": max(100 * abs(error) / e.billed_s for error, e in errors.values()),
            "still_too_high_by_s": dict(rest),
        },
        "excess_delay_s": excess,
        "correlation_with_miss": correlation(list(excess.values()), [miss[r] for r in excess]),
        "largest_miss": {"run_id": worst, "two_longest_delays_s": worst_delays[:2],
                         "fresh_starts": len(worst_delays)},
    }


def registered_analysis_details(reconcile: dict) -> dict:
    """Facts about the registered analysis that the supplement states and tables.md does not."""
    second = [s for s in reconcile["sessions"] if s["start_def"] == "a"]
    registered = [s for s in reconcile["sessions"] if s["start_def"] == "b"]
    seen = {}
    for name, new_process in (("fresh starts", True), ("resumed starts", False)):
        starts = [s for s in second if (s["start_kind"] == "new_process") == new_process]
        seen[name] = [sum(s["started_at_wall"] is not None for s in starts), len(starts)]
    resumed_constants = [s["c_s"] for s in registered if s["start_kind"] != "new_process"]
    extended = [s for s in registered if s["drain_extension_s"] > 0]
    return {
        "worker_start_seen_before_pickup": seen,
        "resumed_constants_s": [min(resumed_constants), max(resumed_constants)],
        "ends_moved_by_polls_s": sum(s["drain_extension_s"] for s in extended),
        "endpoints_with_a_moved_end": len({s["run_id"] for s in extended}),
        "downloads_s": sorted((s["pull_s"] for s in registered if s["start_label"] == "COLD_PULL"),
                              reverse=True),
        "prediction_above_bill_if_downloads_were_billed_pct": sorted(
            (-100 * score["error_frac_pull"] for score in reconcile["cold_pull_scores"]), reverse=True
        ),
    }


def pilot_runs(data: Path) -> dict:
    """The two pilot bills against the same rule, and the first reading of each."""
    result = {}
    for run_id, readings in study.load_bill_readings(data).items():
        if not run_id.startswith("e1"):
            continue
        endpoint = study.load_endpoint(data / "runs" / run_id, readings[-1]["response"]["records"])
        first = sum(float(record["gpuAmount"]) for record in readings[0]["response"]["records"])
        deleted = of_type(endpoint.events, "endpoint_deleted")[0]["deleted_wall"]
        rule = sum(run.rule_s() for run in endpoint.worker_runs)
        result[endpoint.model] = {
            "jobs": len(endpoint.jobs),
            "billed_usd": sum(float(record["gpuAmount"]) for record in endpoint.bill),  # as in the paper, without disk
            "billed_s": endpoint.billed_s,
            "rule_s": rule,
            "rule_against_bill_pct": 100 * (rule / endpoint.billed_s - 1),
            "first_reading_s": first / endpoint.price_per_s,
            "first_reading_min_after_deletion": (readings[0]["read_wall"] - deleted) / 60,
            "set_to_zero_workers_s_after_last_job": closed_after_last_job(endpoint),
        }
    return result


def billed_milliseconds(endpoints: list[Endpoint], fields: list[dict]) -> dict:
    """Is every GPU amount the billed milliseconds times the hourly price?"""
    deviations = []
    for endpoint in endpoints:
        billed_ms = {row["hour_start"]: int(row["timeBilledMs"]) for row in fields
                     if row["run_id"] == endpoint.run_id and row["latest_read"] == "yes"}
        for record in endpoint.bill:
            expected = billed_ms[record["startTime"]] / 1000 * endpoint.price_per_s
            deviations.append(abs(float(record["gpuAmount"]) - expected))
    return {"hourly_records": len(deviations), "largest_deviation_usd": max(deviations)}


# ---------------------------------------------------------------------------------------------
# Starts


def waits(endpoints: list[Endpoint]) -> dict:
    """The wait that Runpod reports for the first job of each burst, and for all starts."""
    by_idle_time = defaultdict(list)
    for endpoint in endpoints:
        for job in endpoint.jobs:
            if job.first_of_burst and job.burst > 0:
                planned = next(g for g in of_type(endpoint.events, "gap") if g["episode"] == job.burst)
                by_idle_time[f"{endpoint.group.upper()} {planned['target_s'] / 60:g} min"].append(job.wait_s)
    starts = [run for endpoint in endpoints for run in endpoint.worker_runs]
    resumed = [run.jobs[0].wait_s for run in starts if not run.fresh]
    fresh = [run.jobs[0].wait_s for run in starts if run.fresh]
    return {
        "median_by_group_and_idle_time_s": {k: median(v) for k, v in sorted(by_idle_time.items())},
        "resumed_range_s": [min(resumed), max(resumed)],
        "fresh_range_s": [min(fresh), max(fresh)],
        "resumed_median_s": median(resumed),
        "fresh_median_s": median(fresh),
        "shortest_with_flashboot_s": min(
            job.wait_s for e in endpoints if e.group == "e3" for job in e.jobs
            if job.first_of_burst and job.burst > 0),
        "resumed_starts": len(resumed),
        "fresh_starts": len(fresh),
        "fresh_starts_with_download": sum(run.download for run in starts),
        "warm_jobs": sum(len(run.jobs) - 1 for run in starts),
    }


def flashboot_test(endpoints: list[Endpoint]) -> dict:
    """The registered test with its exact p-value, which results/numbers.json rounds to zero.

    One-sided Fisher exact test: the chance of at least this many resumed starts with FlashBoot
    on, if the resumed starts were spread over both groups at random.
    """
    counts = {}
    for group in ("e3", "e2"):
        runs = [run for e in endpoints if e.group == group for run in e.worker_runs
                if run.idle_before_s == 60 and not run.opened_endpoint]
        counts[group] = (sum(not run.fresh for run in runs), len(runs))
    (on, starts_on), (off, starts_off) = counts["e3"], counts["e2"]
    ways = sum(
        math.comb(starts_on, k) * math.comb(starts_off, on + off - k)
        for k in range(on, min(starts_on, on + off) + 1)
    )
    return {
        "resumed_with_flashboot": [on, starts_on],
        "resumed_without_flashboot": [off, starts_off],
        "p_value": ways / math.comb(starts_on + starts_off, on + off),
    }


def launch_delays(endpoints: list[Endpoint]) -> dict:
    """From the reported worker start to the program start: the delay that the program cannot see."""
    delays = [run.launch_delay_s for e in endpoints for run in e.worker_runs if run.fresh]
    return {
        "fresh_starts": len(delays),
        "median_s": median(delays),
        "median_by_group_s": {
            group: median(run.launch_delay_s for e in endpoints if e.group == group
                          for run in e.worker_runs if run.fresh)
            for group in study.GROUPS
        },
        "range_s": [min(delays), max(delays)],
        "above_8_s": sum(delay > 8 for delay in delays),
        "above_10_s": sum(delay > 10 for delay in delays),
    }


def figure_1(endpoints: list[Endpoint]) -> dict:
    """Median length of each part of a start, for FLUX on the A40, without downloads."""
    runs = [r for e in endpoints for r in e.worker_runs if (r.model, r.gpu) == ("schnell", "A40")]
    fresh = [run for run in runs if run.fresh and not run.download]
    resumed = [run for run in runs if not run.fresh]

    def parts(run: WorkerRun) -> dict:
        job = run.jobs[0]
        load = phase(job, "model_load")
        return {
            "queue": run.queue_s,
            "launch": run.launch_delay_s,
            "libraries": load["start_wall"] - job.program_started_at,
            "model": load["dur_s"],
            "filter_and_pickup": job.picked_up_at - load["end_wall"],
            "image": job.execution_s,
        }

    split = [parts(run) for run in fresh]
    return {
        "fresh": {name: median(part[name] for part in split) for name in split[0]},
        "fresh_starts": len(fresh),
        "resumed": {
            "queue": median(run.queue_s for run in resumed),
            "wake": median(run.jobs[0].picked_up_at - run.worker_started_at for run in resumed),
            "image": median(run.jobs[0].execution_s for run in resumed),
        },
        "resumed_starts": len(resumed),
    }


def weights_in_memory(endpoints: list[Endpoint]) -> dict:
    """Did the host still hold the model's weights in memory, and what did it cost if not?"""
    loads: dict[tuple, list[float]] = defaultdict(list)
    for endpoint in endpoints:
        for run in endpoint.worker_runs:
            if run.fresh:
                held = run.jobs[0].startup["residency"]["fraction"] >= 0.9
                loads[(run.model, run.gpu, held)].append(phase(run.jobs[0], "model_load")["dur_s"])
    return {
        "starts_with_90_pct_in_memory": sum(len(v) for (_, _, held), v in loads.items() if held),
        "other_starts_by_gpu": {
            gpu: sum(len(v) for (_, g, held), v in loads.items() if g == gpu and not held)
            for gpu in study.GPUS
        },
        "other_starts_by_model": {model: len(loads[(model, "A40", False)]) for model in MODELS},
        "extra_load_time_a40_s": {
            model: median(loads[(model, "A40", False)]) - median(loads[(model, "A40", True)])
            for model in MODELS
        },
    }


def same_worker(endpoints: list[Endpoint]) -> dict:
    """With FlashBoot on: did the first job of a burst return to the worker of the job before?"""
    result: Counter = Counter()
    for endpoint in (e for e in endpoints if e.group == "e3"):
        first_jobs = {id(run.jobs[0]): run for run in endpoint.worker_runs}
        for before, job in zip(endpoint.jobs, endpoint.jobs[1:]):
            run = first_jobs.get(id(job))
            if run is None or run.idle_before_s is None:
                continue
            idle = "1 min" if run.idle_before_s == 60 else "10 or 60 min"
            kind = f"fresh after {idle}" if run.fresh else "resumed"
            result[f"{kind}: starts"] += 1
            result[f"{kind}: on the same worker"] += job.worker == before.worker
    return dict(sorted(result.items()))


def signs_of_a_stop(endpoints: list[Endpoint]) -> dict:
    """For every resumed start: the polls in its pause that list the worker idle and without an uptime.

    Left out are the first 7 s of the pause, when the worker may still be running, and the last 5 s.
    """
    idle, others = [], 0
    for endpoint in endpoints:
        polls = of_type(endpoint.events, "workers")
        for run in (run for run in endpoint.worker_runs if not run.fresh):
            job = run.jobs[0]
            before = max((j for j in endpoint.jobs if j.process == job.process
                          and j.picked_up_at < job.picked_up_at), key=lambda j: j.ended_at)
            rows = [row for poll in polls
                    if before.ended_at + WARM_LIMIT_S < poll["t_recv"] < job.picked_up_at - 5
                    for row in poll["workers"] if row["id"] == job.worker]
            idle.append(sum(row["status"] == "IDLE" and row.get("uptimeSeconds") is None for row in rows))
            others += len(rows) - idle[-1]
    return {"resumed_starts": len(idle), "fewest_such_polls": min(idle), "all_such_polls": sum(idle),
            "other_rows_of_these_workers": others}


def hosts(endpoints: list[Endpoint]) -> dict:
    """How many machines served the runs? A boot id marks one running system, real or virtual."""
    def boots(chosen) -> set:
        return {job.process[0] for e in chosen for job in e.jobs}

    by_group = {group: boots(e for e in endpoints if e.group == group) for group in study.GROUPS}
    shared = by_group["e2"] & by_group["e3"]
    after_1_min = [(e, run) for e in endpoints for run in e.worker_runs
                   if run.idle_before_s == 60 and not run.opened_endpoint]
    on_shared = {
        group: [sum(not run.fresh for run in runs), len(runs)]
        for group in ("e2", "e3")
        for runs in [[run for e, run in after_1_min if e.group == group and run.jobs[0].process[0] in shared]]
    }
    sites: dict[str, Counter] = {group: Counter() for group in study.GROUPS}
    for endpoint, run in after_1_min:
        places = {row["dataCenterId"] for poll in of_type(endpoint.events, "workers")
                  for row in poll["workers"]
                  if row["id"] == run.jobs[0].worker and row.get("dataCenterId")}
        sites[endpoint.group][", ".join(sorted(places)) or "not reported"] += 1
    return {
        "all": len(set().union(*by_group.values())),
        "by_group": {group: len(found) for group, found in by_group.items()},
        "in_both_a40_groups": len(shared),
        "resumed_after_1_min_on_these": on_shared,
        "behind_fresh_starts_on_l40s": {
            model: len({run.jobs[0].process[0] for e in endpoints if (e.model, e.gpu) == (model, "L40S")
                        for run in e.worker_runs if run.fresh and not run.download})
            for model in MODELS
        },
        "sites_after_1_min": {group: dict(sorted(found.items())) for group, found in sites.items()},
    }


def clock_check(endpoints: list[Endpoint]) -> list[float]:
    """The pick-up on the program's clock minus the request on the client's plus the reported wait."""
    apart = [job.picked_up_at - job.submitted_at - job.wait_s for e in endpoints for job in e.jobs]
    return [min(apart), median(apart), max(apart)]


# ---------------------------------------------------------------------------------------------
# Cost per image


def select(endpoints: list[Endpoint], model: str, gpu: str, fresh: bool) -> list[WorkerRun]:
    """Worker runs of one model on one GPU type, without the two starts with a download."""
    return [run for e in endpoints for run in e.worker_runs
            if (run.model, run.gpu, run.fresh) == (model, gpu, fresh) and not run.download]


def costs(endpoints: list[Endpoint]) -> dict:
    """Table 2: time of a warm image, and US dollars per image by the exploratory rule."""
    table = {}
    for model in MODELS:
        for gpu in study.GPUS:
            here = [e for e in endpoints if (e.model, e.gpu) == (model, gpu)]
            warm = [job.execution_s for e in here for run in e.worker_runs for job in run.jobs[1:]]
            fresh, resumed = select(here, model, gpu, True), select(here, model, gpu, False)
            # fresh starts after one idle minute with FlashBoot off, to compare both GPU types alike
            after_1_min = [run for e in here if e.group in ("e2", "e4") for run in e.worker_runs
                           if run.fresh and not run.download and not run.opened_endpoint
                           and run.idle_before_s == 60]

            def cost(runs: list[WorkerRun], images: int) -> float | None:
                long_enough = [run for run in runs if len(run.jobs) >= images]
                return median(run.cost_per_image(images) for run in long_enough) if long_enough else None

            table[f"{model} {gpu}"] = {
                "warm_time_s": median(warm),
                "warm": median(warm) * here[0].price_per_s,
                # from the end of one job to the end of the next: the pause between them included
                "warm_with_pause": here[0].price_per_s * median(
                    after.ended_at - before.ended_at
                    for e in here for run in e.worker_runs for before, after in zip(run.jobs, run.jobs[1:])),
                "resumed_1": cost(resumed, 1),
                "resumed_4": cost(resumed, 4),
                **{f"fresh_{images}": cost(fresh, images) for images in (1, 2, 3, 4)},
                "fresh_1_after_1_min": cost(after_1_min, 1),
                "fresh_4_after_1_min": cost(after_1_min, 4),
                "n": {"warm": len(warm), "resumed": len(resumed), "fresh": len(fresh)},
            }
    return table


def l40s_against_a40(endpoints: list[Endpoint], table: dict) -> dict:
    """How much more the L40S costs than the A40, in per cent, with 95% bootstrap intervals."""
    generators = {images: random.Random(SEED + images - 1) for images in (1, 2, 4)}
    result = {}
    for model in MODELS:
        a40, l40s = table[f"{model} A40"], table[f"{model} L40S"]
        result[model] = {
            name: 100 * (l40s[name] / a40[name] - 1)
            for name in ("warm_time_s", "warm", "warm_with_pause", "fresh_1", "fresh_2", "fresh_3", "fresh_4",
                         "fresh_1_after_1_min", "fresh_4_after_1_min")
        }
        for images, rng in generators.items():
            base, other = ([run.cost_per_image(images) for run in select(endpoints, model, gpu, True)
                            if len(run.jobs) >= images] for gpu in study.GPUS)
            draws = sorted(
                100 * (median(rng.choices(other, k=len(other))) / median(rng.choices(base, k=len(base))) - 1)
                for _ in range(RESAMPLES)
            )
            result[model][f"fresh_{images}_interval"] = [draws[RESAMPLES // 40], draws[RESAMPLES * 39 // 40 - 1]]
    return result


def pauses(endpoints: list[Endpoint]) -> dict:
    """The pauses between the jobs of one worker run, and the pause that uses up the saving for FLUX.

    Both on the program's clock: the execution time that Runpod reports already holds a part of each pause.
    """
    found = [after.picked_up_at - before.ended_at for e in endpoints for run in e.worker_runs
             for before, after in zip(run.jobs, run.jobs[1:])]
    per_s = {gpu: next(e.price_per_s for e in endpoints if e.gpu == gpu) for gpu in study.GPUS}
    flux = {gpu: per_s[gpu] * median(job.ended_at - job.picked_up_at for e in endpoints
                                     if (e.model, e.gpu) == ("schnell", gpu)
                                     for run in e.worker_runs for job in run.jobs[1:])
            for gpu in study.GPUS}
    return {"median_s": median(found), "range_s": [min(found), max(found)],
            "flux_saving_gone_at_s": (flux["A40"] - flux["L40S"]) / (per_s["L40S"] - per_s["A40"])}


def first_images(endpoints: list[Endpoint], table: dict) -> dict:
    """Is the first image after a fresh start slower than a warm one?"""
    fresh = [run for e in endpoints for run in e.worker_runs if run.fresh]
    slower = [run.jobs[0].execution_s - table[f"{run.model} {run.gpu}"]["warm_time_s"] for run in fresh]
    flux = sorted(run.jobs[0].execution_s for run in fresh if (run.model, run.gpu) == ("schnell", "L40S"))
    means = {(model, gpu): mean(run.cost_per_image(1) for run in select(endpoints, model, gpu, True))
             for model in MODELS for gpu in study.GPUS}
    return {"fresh_starts": len(fresh), "less_than_1_s_slower": sum(extra < 1 for extra in slower),
            "slowest_two_flux_l40s_s": flux[-2:], "other_flux_l40s_s": [flux[0], flux[-3]],
            "single_image_l40s_against_a40_with_means_pct": {
                model: 100 * (means[(model, "L40S")] / means[(model, "A40")] - 1) for model in MODELS}}


def stopping_or_staying_on(endpoints: list[Endpoint]) -> dict:
    """What a fresh start adds to the bill before its first image, against one idle minute switched on.

    A worker that stayed on through one idle minute would be billed for all of it, and not only for
    the 5 s of the idle timeout. Starts with a download are left out.
    """
    def billed_before_first_image(wanted: Callable[[Endpoint, WorkerRun], bool]) -> dict:
        before = defaultdict(list)
        for endpoint in endpoints:
            for run in endpoint.worker_runs:
                if run.fresh and not run.download and wanted(endpoint, run):
                    before[f"{run.model} {run.gpu}"].append(run.jobs[0].picked_up_at - run.worker_started_at)
        every = [value for values in before.values() for value in values]
        return {"billed_before_first_image_s": {key: median(values) for key, values in sorted(before.items())},
                "range_s": [min(every), max(every)], "starts": len(every)}

    return {**billed_before_first_image(lambda endpoint, run: True),
            "after_1_min_without_flashboot": billed_before_first_image(
                lambda endpoint, run: endpoint.group in ("e2", "e4") and not run.opened_endpoint
                and run.idle_before_s == 60),
            "staying_on_for_one_minute_adds_s": 60 - IDLE_TIMEOUT_S}


# ---------------------------------------------------------------------------------------------
# How the runs went


def agreement_with_registered_analysis(endpoints: list[Endpoint], reconcile: dict) -> dict:
    """Do these scripts and the registered analysis see the same worker runs and bills?"""
    sessions = {(s["run_id"], round(s["first_pickup_wall"], 2)): s
                for s in reconcile["sessions"] if s["start_def"] == "b"}
    billed = {row["run_ids"][0]: row["billed_s"] for row in reconcile["endpoints"]
              if row["start_def"] == "b"}
    runs = [(endpoint.run_id, run) for endpoint in endpoints for run in endpoint.worker_runs]
    same_jobs = same_label = 0
    for run_id, run in runs:
        session = sessions[(run_id, round(run.jobs[0].picked_up_at, 2))]
        label = "RESUMED" if not run.fresh else "COLD_PULL" if run.download else "COLD_CACHED"
        same_jobs += session["n_jobs"] == len(run.jobs)
        same_label += session["start_label"] == label
    return {
        "worker_runs_here": len(runs),
        "worker_runs_there": len(sessions),
        "with_the_same_jobs": same_jobs,
        "with_the_same_label": same_label,
        "bills_with_the_same_seconds": sum(abs(e.billed_s - billed[e.run_id]) < 0.001 for e in endpoints),
    }


def closed_after_last_job(endpoint: Endpoint) -> float:
    """Seconds from the end of the last job until the endpoint was set to zero workers."""
    steps = of_type(endpoint.events, "teardown")[0]["steps"]
    set_to_zero = next(step["t_wall"] for step in steps if step["step"] == "patch")
    return set_to_zero - max(job.ended_at for job in endpoint.jobs)


def conduct(endpoints: list[Endpoint]) -> dict:
    """Facts about the runs that the paper or its supplement states."""
    polls = [poll for e in endpoints for poll in of_type(e.events, "workers")]
    # the set-up period before an endpoint's first burst has no measured idle time
    gaps = [gap for e in endpoints for gap in of_type(e.events, "gap") if gap["actual_s"] is not None]
    listed, serving, centres, unplaced = [], [], {}, {}
    for endpoint in endpoints:
        rows = [row for poll in of_type(endpoint.events, "workers") for row in poll["workers"]]
        servers = {job.worker for job in endpoint.jobs}
        listed.append(len({row["id"] for row in rows}))
        serving.append(len(servers))
        centres[endpoint.run_id] = sorted(
            {row["dataCenterId"] for row in rows if row["id"] in servers and row.get("dataCenterId")}
        )
        placed = {row["id"] for row in rows if row.get("dataCenterId")}
        if servers - placed:
            unplaced[endpoint.run_id] = sum(job.worker not in placed for job in endpoint.jobs)
    started = min(of_type(e.events, "run_start")[0]["t_wall"] for e in endpoints)
    ended = max(of_type(e.events, "run_end")[0]["t_wall"] for e in endpoints)
    return {
        "jobs": sum(len(e.jobs) for e in endpoints),
        "bursts_and_jobs_by_group": {
            group: [sum(job.first_of_burst for e in endpoints if e.group == group for job in e.jobs),
                    sum(len(e.jobs) for e in endpoints if e.group == group)]
            for group in study.GROUPS
        },
        "jobs_completed": sum(j["status"] == "COMPLETED" for e in endpoints
                              for j in of_type(e.events, "job_done")),
        "hours_from_first_to_last": (ended - started) / 3600,
        "price_per_hour_usd": {e.gpu: e.price_per_s * 3600 for e in endpoints},
        "polls": len(polls),
        "polls_answered": sum(poll["http_status"] == 200 for poll in polls),
        "worker_statuses": dict(Counter(row["status"] for poll in polls for row in poll["workers"])),
        "most_workers_listed_at_once": max(len(poll["workers"]) for poll in polls),
        "workers_listed_per_run": [min(listed), max(listed)],
        "workers_serving_per_run": [min(serving), max(serving)],
        "largest_idle_time_error_s": max(abs(gap["actual_s"] - gap["target_s"]) for gap in gaps),
        "endpoint_set_to_zero_workers_s_after_last_job": {
            endpoint.run_id: closed_after_last_job(endpoint) for endpoint in endpoints
        },
        "data_centres": centres,
        "jobs_without_a_data_centre": unplaced,
    }


def spending(data: Path) -> dict:
    """US dollars billed for the pilot and the main runs. The calibration run cost nothing."""
    totals = {"pilot runs": 0.0, "main runs": 0.0}
    for run_id, records in study.load_bills(data).items():
        name = "pilot runs" if run_id.startswith("e1") else "main runs"
        totals[name] += sum(float(record["totalAmount"]) for record in records)
    return totals


def compute(data: Path, reconcile: dict) -> dict:
    endpoints = study.load_endpoints(data)
    table = costs(endpoints)
    return {
        "agreement_with_registered_analysis": agreement_with_registered_analysis(endpoints, reconcile),
        "billing_rule": billing_rule(endpoints),
        "from_second_formula_to_rule": from_second_formula_to_rule(endpoints, reconcile),
        "own_records": own_records(endpoints),
        "from_reported_wait": from_reported_wait(endpoints),
        "bill_readings": bill_readings(endpoints, data),
        "old_uptimes": old_uptimes(endpoints),
        "first_process": first_process(endpoints),
        "idle_timeouts_that_fit_s": idle_timeouts_that_fit(endpoints),
        "against_whole_bill": against_whole_bill(endpoints),
        "stopped_time_with_flashboot": stopped_time(endpoints),
        "stress_tests": stress_tests(endpoints),
        "second_clock": second_clock(endpoints),
        "shuffled_launch_delays": shuffled_launch_delays(endpoints),
        "linked_hours": linked_hours(endpoints, reconcile),
        "registered_formulas": registered_formulas(endpoints, reconcile),
        "registered_analysis_details": registered_analysis_details(reconcile),
        "why_bills_missed": why_bills_missed(endpoints, reconcile),
        "pilot_runs": pilot_runs(data),
        "billed_milliseconds": billed_milliseconds(endpoints, study.load_bill_fields(data)),
        "flashboot_test": flashboot_test(endpoints),
        "waits": waits(endpoints),
        "launch_delays": launch_delays(endpoints),
        "figure_1": figure_1(endpoints),
        "weights_in_memory": weights_in_memory(endpoints),
        "same_worker": same_worker(endpoints),
        "signs_of_a_stop": signs_of_a_stop(endpoints),
        "hosts": hosts(endpoints),
        "clock_check_s": clock_check(endpoints),
        "cost_per_image_usd": table,
        "pauses": pauses(endpoints),
        "first_images": first_images(endpoints, table),
        "stopping_or_staying_on": stopping_or_staying_on(endpoints),
        "l40s_against_a40_pct": l40s_against_a40(endpoints, table),
        "conduct": conduct(endpoints),
        "spending_usd": spending(data),
    }


def rounded(value):
    """Nine significant digits: more than enough, and the same on every machine."""
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(f"{value:.9g}") if isinstance(value, float) else value


def main() -> None:
    reconcile = json.loads((ROOT / "results" / "reconcile.json").read_text())
    result = rounded(compute(ROOT / "data", reconcile))
    out = ROOT / "results" / "exploratory.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    rule = result["billing_rule"]
    print(f"The exploratory rule matches {rule['matched']} of 12 bills; "
          f"the largest error is {rule['largest_error_pct']:.2f}%.")
    for name, model in result["registered_formulas"].items():
        print(f"The {name} matches {model['matched']} of 12 "
              f"({model['matched_without_rounding']} without rounding).")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

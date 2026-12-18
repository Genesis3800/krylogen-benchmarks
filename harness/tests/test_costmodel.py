"""costmodel: rates, projections, job records, proof of warmth, sessions and pricing (v0.4:
sessions whose start cannot be priced keep their timeline, with usd None), and v0.5: the
pre-stage term [AD15], E0's hold projection [ST1], billed start (a) from startedAt or the
pre-start time [M5], the pull-billed start [AD6] and the drain extension [M10, AD5, AD37, AD54];
and the fourth addendum's order rule: pseudonymised ids change nothing but the ids [AD95].

Inputs are synthetic events and labels in the ARCHITECTURE formats (the labeller's v0.5
evidence keys are stubbed in the labels); no other module's behaviour is relied on except
constants, workerstate (the one meaning of a worker row) and jsonl.before_marker.
"""

import ast
import dataclasses
import datetime as dt
import enum
import json
import math
import pathlib
import random
import sys
import types
import unittest

from s2zbench import constants, jsonl
from s2zbench import costmodel as cm

# 2026-12-10T09:00:00Z. Whole seconds and quarter seconds stay exact at this magnitude.
T0 = dt.datetime(2026, 12, 10, 9, 0, tzinfo=dt.timezone.utc).timestamp()
A40 = 1.22 / 3600
L40S = 1.89 / 3600
ENDPOINT = "bench-endpoint-aaaa"

CATALOG = [
    {"id": "NVIDIA A40", "pool": "AMPERE_48", "memory": 48, "price": {"serverless": 1.22, "secure": 0.4}},
    {"id": "NVIDIA RTX A6000", "pool": "AMPERE_48", "price": {"serverless": 1.22}},
    {"id": "NVIDIA L40S", "pool": "ADA_48_PRO", "price": {"serverless": 1.89}},
    {"id": "NVIDIA A100 80GB PCIe", "pool": "AMPERE_80", "price": {"serverless": 2.99}},
    {"id": "NVIDIA GeForce RTX 3090", "pool": None, "price": {"serverless": None, "community": 0.22}},
]
RATES = cm.load_rates(CATALOG)

# PROTOCOL 4's pre-registered bounds for FLUX.1 [schnell].
SCHNELL = types.SimpleNamespace(start_max_s=180, run_max_s=25, expected_start_s=40, expected_run_s=10)


@dataclasses.dataclass
class Ep:
    """Shaped like config.Episode, the part projected_run reads."""

    episode: int
    gap_s: float
    roles: list


def waits(capacity=0.0, initializing=0.0, pre_start=0.0):
    """evidence["waits"] in the ARCHITECTURE shape (v0.5: with pre_start_s [M4]), with lo and hi
    set off the mid on purpose."""
    def span(mid):
        return {"lo": max(0.0, mid - 1.5), "mid": mid, "hi": mid + 2.5}

    return {"window": [0.0, 0.0], "capacity_s": span(capacity), "initializing_s": span(initializing),
            "unhealthy_s": span(0.0), "unexplained_s": span(0.0), "pre_start_s": span(pre_start),
            "unobserved_s": 0.0, "polls": 4}


def label(seq, name, *, capacity=0.0, initializing=0.0, pre_start=0.0, started_at=None, evidence=None):
    """A JobLabel as a dict: {job_seq, job_id, label, modifiers, evidence}. started_at fills
    evidence["container"]["started_at_wall"], the serving container's last startedAt seen before
    pickup (ARCHITECTURE "Evidence additions")."""
    if evidence is None:
        evidence = {"waits": waits(capacity, initializing, pre_start),
                    "container": {"started_at_wall": started_at, "clock_polls": 0 if started_at is None else 2,
                                  "last_clock_poll_wall": None}}
    return {"job_seq": seq, "job_id": f"job-{seq:03d}", "label": name, "modifiers": [], "evidence": evidence}


def handler_output(seq, pickup, end, *, proc, pod, served, proc_start, failure=None):
    """The handler's s2zb.job.v2 output (ARCHITECTURE "Output schema"), the fields costmodel reads."""
    return {
        "schema": constants.JOB_SCHEMA, "kind": "generate",
        "proc": {"proc_uuid": proc, "pid": 7, "boot_id": None, "worker_id": pod, "proc_start_wall": proc_start},
        "startup": None,
        "job": {"jobs_served_before": served, "job_seq": seq, "pickup_wall": pickup, "end_wall": end,
                "generate_s": 1.0, "first_inference": served == 0},
        "failure": failure,
    }


def done(seq, pickup, exec_s, *, proc="proc-1", worker="worker-aaaa", served=0, delay_s=0.5, proc_start=None,
         status="COMPLETED", pod=None, error=None, failure=None, output=True, as_text=False, run_id="run-test"):
    """A job_done event as the v0.2 driver logs it."""
    end = pickup + exec_s
    event = {
        "type": "job_done", "run_id": run_id, "t_wall": end + 0.75, "t_mono": 0.0, "seq": 1000 + seq,
        "job_seq": seq, "job_id": f"job-{seq:03d}", "status": status,
        "delay_ms": None if delay_s is None else delay_s * 1000, "exec_ms": exec_s * 1000,
        "worker_id": worker, "output": None, "failure": failure, "error": error,
        "client_terminal_wall": end + 0.5, "censored": False,
    }
    if output:
        out = handler_output(seq, pickup, end, proc=proc, pod=worker if pod is None else pod, served=served,
                             proc_start=proc_start, failure=failure)
        event["output"] = json.dumps(out) if as_text else out
    return event


def chain(seq0, t, execs, gaps, *, proc="proc-1", worker="worker-aaaa", served0=0, in_worker=20.0,
          delay_s=35.0, proc_start=None, run_id="run-test"):
    """Jobs served back to back: the first picks up at t, each later one `gap` after the previous end."""
    events, pickup, end = [], t, None
    start = t - in_worker if proc_start is None else proc_start
    for i, exec_s in enumerate(execs):
        if i:
            pickup = end + gaps[i - 1]
        events.append(done(seq0 + i, pickup, exec_s, proc=proc, worker=worker, served=served0 + i,
                           delay_s=delay_s if i == 0 else 0.25, proc_start=start, run_id=run_id))
        end = pickup + exec_s
    return events


def labels_for(events, first_label="COLD_CACHED", starts=(), *, capacity=0.0, initializing=0.0, pre_start=0.0,
               started_at=None):
    """WARM for every job except the first and any job_seq in `starts` (dict seq -> label).
    Every label carries waits evidence; the first job's has the given mids and startedAt."""
    out = []
    for i, e in enumerate(events):
        seq = e["job_seq"]
        name = first_label if i == 0 else dict(starts).get(seq, "WARM")
        first = i == 0
        out.append(label(seq, name, capacity=capacity if first else 0.0, initializing=initializing if first else 0.0,
                         pre_start=pre_start if first else 0.0, started_at=started_at if first else None))
    return out


class RatesTest(unittest.TestCase):
    def test_load_rates_per_second_and_gpu_count(self):
        self.assertAlmostEqual(RATES["NVIDIA A40"], A40, places=15)
        self.assertAlmostEqual(RATES["NVIDIA L40S"], L40S, places=15)
        self.assertNotIn("NVIDIA GeForce RTX 3090", RATES)  # not offered on serverless
        doubled = cm.load_rates(CATALOG, gpu_count=2)
        self.assertAlmostEqual(doubled["NVIDIA A40"], 2 * A40, places=15)
        self.assertEqual(cm.load_rates({"gpus": CATALOG}), RATES)

    def test_zero_price_is_left_out(self):
        rates = cm.load_rates([{"id": "A", "price": {"serverless": 0}}, {"id": "B", "price": {"serverless": 1.0}}])
        self.assertEqual(list(rates), ["B"])

    def test_load_rates_refuses_bad_catalogs(self):
        bad = [
            "nope",
            [5],
            [{"price": {"serverless": 1.0}}],
            [{"id": "  ", "price": {"serverless": 1.0}}],
            [{"id": "X", "price": {"serverless": -1.0}}],
            [{"id": "X", "price": {"serverless": float("nan")}}],
            [{"id": "X", "price": {"serverless": True}}],
            [{"id": "X", "price": {"serverless": "1.22"}}],
            [{"id": "X", "price": {"serverless": 36.0}}],
            [{"id": "NVIDIA A40", "price": {"serverless": 1.22}}, {"id": "nvidia  a40", "price": {"serverless": 1.22}}],
            [{"id": "X", "price": {"serverless": None}}],
        ]
        for catalog in bad:
            with self.subTest(catalog=catalog), self.assertRaises(ValueError):
                cm.load_rates(catalog)
        for count in (0, True, 1.5):
            with self.subTest(gpu_count=count), self.assertRaises(ValueError):
                cm.load_rates(CATALOG, gpu_count=count)

    def test_rate_matching_is_exact_and_case_blind(self):
        self.assertEqual(cm.rate_for(RATES, "nvidia  a40"), RATES["NVIDIA A40"])
        self.assertEqual(cm.rate_for(RATES, " NVIDIA L40S "), RATES["NVIDIA L40S"])
        for name in ("NVIDIA RTX A4000", "NVIDIA A40 PCIe", "A40", "L40", None, "", "   ", 42):
            with self.subTest(name=name), self.assertRaises(KeyError):
                cm.rate_for(RATES, name)

    def test_conflicting_duplicate_names_are_ambiguous(self):
        with self.assertRaises(ValueError):
            cm.rate_for({"NVIDIA A40": 1e-4, "nvidia a40": 2e-4}, "NVIDIA A40")
        self.assertEqual(cm.rate_for({"NVIDIA A40": 1e-4, "nvidia a40": 1e-4}, "NVIDIA A40"), 1e-4)

    def test_worst_rate_over_the_listed_types(self):
        self.assertEqual(cm.worst_rate(RATES, ["NVIDIA A40", "NVIDIA L40S"]), RATES["NVIDIA L40S"])
        self.assertEqual(cm.worst_rate(RATES, "NVIDIA A40"), RATES["NVIDIA A40"])  # a str is one type
        with self.assertRaises(ValueError):
            cm.worst_rate(RATES, [])
        with self.assertRaises(KeyError):  # an unpriced type would make the bound meaningless
            cm.worst_rate(RATES, ["NVIDIA A40", "NVIDIA H100 80GB HBM3"])

    def test_rates_sha256_is_canonical(self):
        digest = cm.rates_sha256(RATES)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, cm.rates_sha256(dict(reversed(list(RATES.items())))))
        self.assertNotEqual(digest, cm.rates_sha256({**RATES, "NVIDIA A40": A40 * 1.01}))

    def test_rate_text(self):
        self.assertEqual(cm.rate_text(A40), "$0.000338889/s")

    def test_check_rates_refuses_wrong_units_and_gaps(self):
        self.assertEqual(cm.check_rates({"NVIDIA A40": A40}), {"NVIDIA A40": A40})
        for bad in ({}, [], {"NVIDIA A40": 1.22}, {"NVIDIA A40": 0.0}, {"NVIDIA A40": None}, {" ": A40},
                    {"NVIDIA A40": "0.0003"}, {"NVIDIA A40": True}):
            with self.subTest(rates=bad), self.assertRaises(ValueError):
                cm.check_rates(bad)


# A pool like AMPERE_48: the allowed A40, an excluded type with a dearer price, and an excluded
# type without a serverless price. L40S is in another pool.
POOL_CATALOG = [
    {"id": "NVIDIA A40", "pool": "AMPERE_48", "price": {"serverless": 1.22}},
    {"id": "NVIDIA RTX A6000", "pool": "AMPERE_48", "price": {"serverless": 1.39}},
    {"id": "NVIDIA RTX A5000", "pool": "AMPERE_48", "price": {"serverless": None, "community": 0.16}},
    {"id": "NVIDIA L40S", "pool": "ADA_48_PRO", "price": {"serverless": 1.89}},
]
AMPERE_POOL = ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA RTX A5000"]


class PoolRatesTest(unittest.TestCase):
    """PROTOCOL 4: the worst rate is over every priced pool type, excluded types included."""

    def test_unpriced_excluded_types_are_recorded_and_left_unpriced(self):
        rates, unpriced, worst = cm.pool_rates(POOL_CATALOG, AMPERE_POOL, ["NVIDIA A40"])
        self.assertEqual(rates, {"NVIDIA A40": 1.22 / 3600, "NVIDIA RTX A6000": 1.39 / 3600})
        self.assertEqual(unpriced, ["NVIDIA RTX A5000"])
        self.assertNotIn("NVIDIA L40S", rates)  # another pool's type
        self.assertEqual(cm.check_rates(rates), rates)  # stored as run_start.rates and read back
        self.assertEqual(len(cm.rates_sha256(rates)), 64)

    def test_worst_includes_a_pricier_excluded_type(self):
        rates, _, worst = cm.pool_rates(POOL_CATALOG, AMPERE_POOL, ["NVIDIA A40"])
        self.assertEqual(worst, 1.39 / 3600)  # the excluded RTX A6000, not the allowed A40
        self.assertEqual(worst, max(rates.values()))
        self.assertGreater(worst, cm.worst_rate(rates, ["NVIDIA A40"]))

    def test_an_unpriced_allowed_type_raises_naming_it(self):
        with self.assertRaises(ValueError) as caught:
            cm.pool_rates(POOL_CATALOG, AMPERE_POOL, ["NVIDIA A40", "NVIDIA RTX A5000"])
        self.assertIn("NVIDIA RTX A5000", str(caught.exception))
        self.assertNotIn("NVIDIA A40,", str(caught.exception))
        with self.assertRaises(ValueError) as caught:  # a type the catalog does not list is unpriced too
            cm.pool_rates(POOL_CATALOG, ["NVIDIA A40", "NVIDIA A40 PCIe"], ["NVIDIA A40 PCIe"])
        self.assertIn("NVIDIA A40 PCIe", str(caught.exception))
        with self.assertRaises(ValueError) as caught:  # no price at all: still the allowed type's name
            cm.pool_rates([{"id": "NVIDIA A40", "price": {"serverless": None}}], ["NVIDIA A40"], ["NVIDIA A40"])
        self.assertIn("NVIDIA A40", str(caught.exception))

    def test_types_match_case_blind_and_keep_the_catalogs_spelling(self):
        rates, unpriced, worst = cm.pool_rates({"gpus": POOL_CATALOG}, ["nvidia  a40", " NVIDIA A40 ", "nvidia rtx a6000"],
                                               "NVIDIA A40")
        self.assertEqual(list(rates), ["NVIDIA A40", "NVIDIA RTX A6000"])  # duplicates dropped, catalog ids kept
        self.assertEqual((unpriced, worst), ([], 1.39 / 3600))

    def test_inconsistent_inputs_are_refused(self):
        cases = {
            "no allowed type": (AMPERE_POOL, []),
            "an allowed type outside the pools": (AMPERE_POOL, ["NVIDIA L40S"]),
            "an empty id": (AMPERE_POOL + [" "], ["NVIDIA A40"]),
            "a non-text id": (AMPERE_POOL, ["NVIDIA A40", None]),
        }
        for case, (pool, allowed) in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                cm.pool_rates(POOL_CATALOG, pool, allowed)
        with self.assertRaises(ValueError):  # an implausible price anywhere in the catalog fails loudly
            cm.pool_rates(POOL_CATALOG + [{"id": "X", "price": {"serverless": -1.0}}], AMPERE_POOL, ["NVIDIA A40"])


def run_start(run_id, rates, *, idle=5, digest=True, arm="E2"):
    event = {"type": "run_start", "run_id": run_id, "t_wall": T0 - 900.0, "seq": 0, "arm": arm, "model": "schnell",
             "rates": rates, "settings": {"idle_timeout_s": idle}}
    if digest:
        event["rates_sha256"] = cm.rates_sha256(rates) if digest is True else digest
    return event


class RatesFromEventsTest(unittest.TestCase):
    def test_each_run_keeps_its_own_snapshot(self):
        older, newer = {"NVIDIA A40": A40}, {"NVIDIA A40": 1.39 / 3600}
        events = [run_start("run-1", older), run_start("run-2", newer), {"type": "submit", "run_id": "run-1"}]
        self.assertEqual(cm.rates_from_events(events), {"run-1": older, "run-2": newer})

    def test_the_hash_is_checked_and_a_missing_snapshot_is_left_out(self):
        tampered = run_start("run-1", {"NVIDIA A40": A40}, digest="0" * 64)
        with self.assertRaises(ValueError):
            cm.rates_from_events([tampered])
        without = run_start("run-1", None, digest=False)
        self.assertEqual(cm.rates_from_events([without]), {})
        unhashed = run_start("run-1", {"NVIDIA A40": A40}, digest=False)
        self.assertEqual(cm.rates_from_events([unhashed]), {"run-1": {"NVIDIA A40": A40}})

    def test_bad_or_conflicting_snapshots_are_refused(self):
        with self.assertRaises(ValueError):  # USD per hour stored where USD per second belongs
            cm.rates_from_events([run_start("run-1", {"NVIDIA A40": 1.22})])
        with self.assertRaises(ValueError):
            cm.rates_from_events([run_start("run-1", {"NVIDIA A40": A40}),
                                  run_start("run-1", {"NVIDIA A40": 2 * A40})])


class ProjectionTest(unittest.TestCase):
    def e1(self):
        return [Ep(k, 60.0, ["start", "warm", "warm"]) for k in range(3)] + [Ep(3, 0.0, ["noop"])]

    def test_projected_worst_is_one_start_episode(self):
        p = cm.projected_worst(180.0, 25.0, 4, 5, L40S, 1.1)
        self.assertAlmostEqual(p.seconds, 1.1 * (180 + 4 * 25 + 3 * 5 + 5 + 1))
        self.assertAlmostEqual(p.usd, p.seconds * L40S)
        self.assertEqual((p.jobs, p.episodes, p.margin, p.episode_s), (4, 1, 1.1, (301.0,)))
        self.assertEqual(
            p.formula,
            "1.1 x (start 180.00 s + 4 x run 25.00 s + 3 x gap 5 s + idle 5 s + rounding 1 s) x $0.000525/s",
        )
        one = cm.projected_worst(28.1, 84.42, 1, 5, A40, 1.0)
        self.assertAlmostEqual(one.seconds, 28.1 + 84.42 + 5 + 1)  # one job has no gap

    def test_the_margin_comes_from_the_plan(self):
        with self.assertRaises(TypeError):  # no default: a hidden margin would sit outside the approval token
            cm.projected_worst(180.0, 25.0, 4, 5, A40)

    def test_e1_with_its_noop_episode_matches_the_hand_computation(self):
        p = cm.projected_run(self.e1(), SCHNELL, 5, A40, 1.1, 5)
        # 3 x (180 + 3 x 25 + 2 x 5 + 5 + 1) + (1 x 5 + 1 x 5) = 3 x 271 + 10 = 823 s, x 1.1 = 905.3 s
        self.assertEqual(p.episode_s, (271.0, 271.0, 271.0, 10.0))
        self.assertAlmostEqual(p.seconds, 1.1 * 823)
        self.assertAlmostEqual(p.usd, 1.1 * 823 * A40)
        self.assertEqual((p.jobs, p.episodes, p.margin, p.usd_per_s), (10, 4, 1.1, A40))
        self.assertAlmostEqual(p.usd, 0.31, delta=0.005)  # PROTOCOL 4: E1 about $0.31
        self.assertIn("3 start episode(s), n = 3", p.formula)
        self.assertIn("1 no-op episode(s), n = 1", p.formula)

    def test_e2_schnell_matches_the_hand_computation(self):
        rate = 0.0004
        episodes = [Ep(k, 60.0, ["start", "warm", "warm", "warm"]) for k in range(10)]
        p = cm.projected_run(episodes, SCHNELL, 5, rate, 1.1, 5)
        self.assertAlmostEqual(p.seconds, 10 * (180 + 4 * 25 + 3 * 5 + 5 + 1) * 1.1)
        self.assertAlmostEqual(p.usd, 10 * (180 + 4 * 25 + 3 * 5 + 5 + 1) * 1.1 * rate)
        self.assertEqual((p.jobs, p.episodes), (40, 10))

    def test_expected_run_uses_the_expected_bounds(self):
        episodes = [Ep(k, 60.0, ["start", "warm", "warm", "warm"]) for k in range(10)]
        p = cm.expected_run(episodes, SCHNELL, 5, A40, 1.0, 5)
        self.assertAlmostEqual(p.seconds, 10 * (40 + 4 * 10 + 3 * 5 + 5 + 1))
        self.assertTrue(p.formula.startswith("expected: "))
        e1 = cm.expected_run(self.e1(), SCHNELL, 5, A40, 1.1, 5)
        self.assertAlmostEqual(e1.seconds, 1.1 * (3 * (40 + 3 * 10 + 2 * 5 + 5 + 1) + 10))

    def test_models_and_episodes_may_be_mappings_or_objects(self):
        bounds = {"start_max_s": 180, "run_max_s": 25, "expected_start_s": 40, "expected_run_s": 10,
                  "noop_max_s": 5, "margin": 1.1}  # run_start.bounds
        as_dicts = [{"roles": ["start", "warm", "warm"]}] * 3 + [{"roles": ("noop",)}]

        class Role(enum.Enum):
            START = "start"
            WARM = "warm"

        as_enums = [Ep(0, 60.0, [Role.START, Role.WARM])]
        self.assertAlmostEqual(cm.projected_run(as_dicts, bounds, 5, A40, 1.1, 5).seconds,
                               cm.projected_run(self.e1(), SCHNELL, 5, A40, 1.1, 5).seconds)
        self.assertAlmostEqual(cm.projected_run(as_enums, bounds, 5, A40, 1.0, 5).seconds, 180 + 2 * 25 + 5 + 5 + 1)

    def test_projections_refuse_what_they_cannot_bound(self):
        good = dict(episodes=self.e1(), model=SCHNELL, idle_timeout_s=5, worst_rate=A40, margin=1.1, noop_max_s=5)
        changes = [
            {"episodes": []},
            {"episodes": [Ep(0, 60.0, ["warm", "warm"])]},
            {"episodes": [Ep(0, 60.0, ["start", "noop"])]},
            {"episodes": [Ep(0, 0.0, ["noop"]), Ep(1, 60.0, ["start"])]},  # a no-op episode needs a warm worker
            {"episodes": [Ep(0, 60.0, [])]},
            {"episodes": [Ep(0, 60.0, "start")]},
            {"episodes": {"roles": ["start"]}},
            {"model": types.SimpleNamespace(start_max_s=180)},
            {"model": {"start_max_s": -1, "run_max_s": 25}},
            {"margin": 0.9},
            {"worst_rate": 0.0},
            {"noop_max_s": -5},
            {"idle_timeout_s": True},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                cm.projected_run(**{**good, **change})
        with self.assertRaises(ValueError):  # expected bounds missing
            cm.expected_run(self.e1(), types.SimpleNamespace(start_max_s=180, run_max_s=25), 5, A40, 1.0, 5)


class ExposureTest(unittest.TestCase):
    def test_worst_case_of_one_job_by_role(self):
        self.assertAlmostEqual(cm.exposure_usd("start", SCHNELL, 5, A40, 1.1, 5), 1.1 * (180 + 25 + 5 + 1) * A40)
        self.assertAlmostEqual(cm.exposure_usd("warm", SCHNELL, 5, A40, 1.1, 5), 1.1 * (25 + 5 + 1) * A40)
        self.assertAlmostEqual(cm.exposure_usd("noop", SCHNELL, 5, A40, 1.1, 5), 1.1 * (5 + 5 + 1) * A40)
        self.assertEqual(cm.exposure_usd("WARM", SCHNELL, 5, A40, 1.1, 5), cm.exposure_usd("warm", SCHNELL, 5, A40, 1.1, 5))

    def test_noop_needs_no_model_bounds_and_unknown_roles_fail(self):
        self.assertAlmostEqual(cm.exposure_usd("noop", None, 5, A40, 1.0, 5), 11 * A40)
        for role in ("cold", "", None):
            with self.subTest(role=role), self.assertRaises(ValueError):
                cm.exposure_usd(role, SCHNELL, 5, A40, 1.1, 5)
        with self.assertRaises(ValueError):
            cm.exposure_usd("start", types.SimpleNamespace(run_max_s=25), 5, A40, 1.1, 5)
        with self.assertRaises(ValueError):
            cm.exposure_usd("warm", SCHNELL, 5, A40, 0.5, 5)


class JobRecordTest(unittest.TestCase):
    def test_a_v2_output_gives_identity_and_timing(self):
        rec = cm.job_record(done(1, T0, 14.0, proc_start=T0 - 20.0, delay_s=35.0))
        self.assertEqual((rec.proc_uuid, rec.pod_id, rec.worker_id, rec.jobs_served_before), ("proc-1", "worker-aaaa", "worker-aaaa", 0))
        self.assertEqual((rec.pickup_wall, rec.end_wall, rec.proc_start_wall), (T0, T0 + 14.0, T0 - 20.0))
        self.assertEqual((rec.delay_s, rec.exec_s, rec.timing, rec.facts_from), (35.0, 14.0, "worker", "output"))
        self.assertEqual((rec.failed, rec.failure_type, rec.status), (False, None, "COMPLETED"))

    def test_a_json_string_output_is_decoded(self):
        as_text = cm.job_record(done(1, T0, 14.0, proc_start=T0 - 20.0, as_text=True))
        as_dict = cm.job_record(done(1, T0, 14.0, proc_start=T0 - 20.0))
        self.assertEqual(as_text, as_dict)
        broken = done(1, T0, 14.0)
        broken["output"] = "{not json"
        self.assertIsNone(cm.job_record(broken).proc_uuid)

    def test_null_output_falls_back_to_the_failure_record(self):
        failure = {"type": "cuda_oom", "stage": "generate", "exc_type": "OutOfMemoryError", "message": "",
                   "proc_uuid": "proc-9", "jobs_served_before": 2, "pickup_wall": T0, "end_wall": T0 + 9.0,
                   "worker_id": "worker-aaaa"}
        event = done(3, T0, 9.0, status="FAILED", output=False, failure=failure, error={"message": "boom"})
        rec = cm.job_record(event)
        self.assertEqual((rec.proc_uuid, rec.jobs_served_before, rec.pod_id), ("proc-9", 2, "worker-aaaa"))
        self.assertEqual((rec.pickup_wall, rec.end_wall, rec.timing, rec.facts_from), (T0, T0 + 9.0, "worker", "failure"))
        self.assertEqual((rec.failed, rec.failure_type), (True, "cuda_oom"))

    def test_null_output_falls_back_to_a_handler_error_mapping(self):
        error = {"proc_uuid": "proc-9", "jobs_served_before": 1, "pickup_wall": T0, "end_wall": T0 + 9.0,
                 "worker_id": "worker-aaaa", "message": "x"}
        rec = cm.job_record(done(3, T0, 9.0, status="FAILED", output=False, error=error))
        self.assertEqual((rec.proc_uuid, rec.pickup_wall, rec.facts_from, rec.failed), ("proc-9", T0, "error", True))
        as_text = cm.job_record(done(3, T0, 9.0, status="FAILED", output=False, error=json.dumps(error)))
        self.assertEqual(as_text.proc_uuid, "proc-9")
        failure = {"type": "exception", "proc_uuid": "proc-from-failure", "pickup_wall": T0 + 1.0, "end_wall": T0 + 9.0}
        both = cm.job_record(done(3, T0, 9.0, status="FAILED", output=False, error=error, failure=failure))
        self.assertEqual((both.proc_uuid, both.facts_from), ("proc-from-failure", "failure"))  # failure first

    def test_a_platform_error_string_gives_client_timing_only(self):
        event = done(4, T0, 6.0, status="FAILED", output=False, error="Traceback (most recent call last): ...")
        rec = cm.job_record(event)
        self.assertEqual((rec.proc_uuid, rec.facts_from, rec.failed), (None, None, True))
        self.assertEqual((rec.pickup_wall, rec.end_wall, rec.timing), (T0 + 0.5, T0 + 6.5, "client"))  # client_terminal_wall
        del event["client_terminal_wall"]
        self.assertEqual(cm.job_record(event).end_wall, T0 + 6.75)  # else the log time

    def test_failed_means_not_completed_or_failure_set(self):
        handled = {"type": "bad_input", "proc_uuid": "proc-1", "pickup_wall": T0, "end_wall": T0 + 0.25}
        cases = [
            (done(1, T0, 14.0), False),
            (done(1, T0, 14.0, status="FAILED"), True),
            (done(1, T0, 14.0, status="TIMED_OUT"), True),
            (done(1, T0, 14.0, failure=handled), True),  # COMPLETED, but the handler reported a failure
            (done(1, T0, 14.0, failure={}), False),
        ]
        for event, failed in cases:
            with self.subTest(status=event["status"], failure=event["failure"]):
                self.assertEqual(cm.job_record(event).failed, failed)
        kept = cm.job_record(done(1, T0, 0.25, failure=handled, proc_start=T0 - 20.0))
        self.assertEqual((kept.proc_uuid, kept.timing, kept.failure_type), ("proc-1", "worker", "bad_input"))

    def test_the_failure_fills_what_the_output_blocks_lack(self):
        event = done(2, T0, 3.0, failure={"type": "not_ready", "proc_uuid": "proc-1", "pickup_wall": T0,
                                          "end_wall": T0 + 3.0, "jobs_served_before": 1})
        event["output"]["job"] = {}
        rec = cm.job_record(event)
        self.assertEqual((rec.pickup_wall, rec.end_wall, rec.jobs_served_before), (T0, T0 + 3.0, 1))

    def test_job_seq_is_required(self):
        event = done(1, T0, 1.0)
        event["job_seq"] = "1"
        with self.assertRaises(ValueError):
            cm.job_record(event)

    def test_a_number_too_large_for_a_float_is_no_number_ad148(self):
        """[AD148] A /status body may carry a JSON integer of 310+ digits (delayTime, executionTime),
        which the driver logs raw. It is no number here, as in the labeller and workerstate: never an
        OverflowError that would stop every later reconcile and report."""
        huge = 10 ** 400
        event = done(1, T0, 14.0, proc_start=T0 - 20.0)
        event["delay_ms"], event["exec_ms"] = huge, huge
        rec = cm.job_record(event)
        self.assertEqual((rec.delay_s, rec.exec_s, rec.pickup_wall, rec.end_wall), (None, 14.0, T0, T0 + 14.0))
        for value in (huge, -huge, float("nan"), float("inf"), True, "1"):
            with self.subTest(value=type(value).__name__):
                self.assertIsNone(cm._num(value))
        self.assertEqual(cm._num(10 ** 300), 1e300)


class WarmthTest(unittest.TestCase):
    def test_back_to_back_chain_is_warm_after_the_first(self):
        proofs = cm.proof_of_warmth(chain(1, T0, [14.0, 14.0, 14.0], [1.0, 1.0]), 5)
        self.assertEqual([p.warm for p in proofs], [False, True, True])
        self.assertTrue(proofs[0].reason.startswith("first timed job"))
        self.assertEqual(proofs[1].previous_job_seq, 1)
        self.assertAlmostEqual(proofs[1].gap_s, 1.0)

    def test_gap_limit_is_the_idle_timeout_plus_tolerance(self):
        self.assertEqual(constants.IDLE_TOLERANCE_S, 2.0)  # the default tol_s
        for gap, tol, warm in ((7.0, None, True), (7.25, None, False), (5.5, 0.5, True), (5.75, 0.5, False)):
            with self.subTest(gap=gap, tol=tol):
                jobs = chain(1, T0, [14.0, 14.0], [gap])
                proofs = cm.proof_of_warmth(jobs, 5) if tol is None else cm.proof_of_warmth(jobs, 5, tol_s=tol)
                self.assertEqual(proofs[1].warm, warm)
                if not warm:
                    self.assertIn("exceeds the idle timeout", proofs[1].reason)

    def test_a_different_process_is_cold(self):
        jobs = [done(1, T0, 14.0, proc="proc-1"), done(2, T0 + 15.0, 14.0, proc="proc-2", served=0)]
        proof = cm.proof_of_warmth(jobs, 5)[1]
        self.assertFalse(proof.warm)
        self.assertIn("different process", proof.reason)

    def test_a_handled_failure_keeps_the_process_warm_but_a_crash_does_not(self):
        handled = {"type": "exception", "proc_uuid": "proc-1", "pickup_wall": T0, "end_wall": T0 + 14.0}
        jobs = [done(1, T0, 14.0, failure=handled), done(2, T0 + 15.0, 14.0, served=1)]
        self.assertTrue(cm.proof_of_warmth(jobs, 5)[1].warm)  # same process, identity kept
        crashed = done(1, T0, 14.0, status="FAILED", output=False, error="worker exited")
        proof = cm.proof_of_warmth([crashed, done(2, T0 + 15.0, 14.0, served=1)], 5)[1]
        self.assertFalse(proof.warm)
        self.assertIn("no in-worker process identity", proof.reason)

    def test_worker_disagreement_is_cold(self):
        cases = {
            "RunPod reports a different worker": done(2, T0 + 15.0, 14.0, served=1, worker="worker-bbbb",
                                                      pod="worker-bbbb"),
            "pod id disagrees": done(2, T0 + 15.0, 14.0, served=1, pod="worker-zzzz"),
            "no workerId": done(2, T0 + 15.0, 14.0, served=1, worker=None, pod="worker-aaaa"),
        }
        for reason, second in cases.items():
            with self.subTest(reason=reason):
                proof = cm.proof_of_warmth([done(1, T0, 14.0), second], 5)[1]
                self.assertFalse(proof.warm)
                self.assertIn(reason, proof.reason)

    def test_the_jobs_served_counter_must_continue(self):
        jobs = [done(1, T0, 14.0, served=0), done(2, T0 + 15.0, 14.0, served=2)]
        proof = cm.proof_of_warmth(jobs, 5)[1]
        self.assertFalse(proof.warm)
        self.assertIn("counter", proof.reason)

    def test_an_untimed_job_is_cold_and_skipped(self):
        cancelled = done(2, T0 + 14.5, 0.0, output=False, status="CANCELLED")
        cancelled["exec_ms"] = None  # cancelled in the queue: it never ran
        jobs = [done(1, T0, 14.0), cancelled, done(3, T0 + 15.0, 14.0, served=1)]
        proofs = cm.proof_of_warmth(jobs, 5)
        self.assertEqual([p.warm for p in proofs], [False, False, True])
        self.assertIn("no timing", proofs[1].reason)
        self.assertEqual(proofs[2].previous_job_seq, 1)

    def test_input_order_does_not_matter_and_job_seq_must_be_unique(self):
        jobs = chain(1, T0, [14.0, 14.0, 14.0], [1.0, 1.0])
        shuffled = [jobs[2], jobs[0], jobs[1]]
        self.assertEqual(cm.proof_of_warmth(jobs, 5), cm.proof_of_warmth(shuffled, 5))
        with self.assertRaises(ValueError):
            cm.proof_of_warmth(jobs + [jobs[0]], 5)


class SessionsTest(unittest.TestCase):
    def test_one_episode_is_one_session(self):
        jobs = chain(1, T0, [14.0, 13.5, 14.25, 14.0], [1.0, 1.25, 0.75])
        result = cm.sessions(jobs, labels_for(jobs), 5)
        self.assertEqual(len(result), 1)
        session = result[0]
        self.assertEqual(session.session_id, "run-test#1")
        self.assertEqual((session.start_kind, session.start_label, len(session.jobs)),
                         (cm.NEW_PROCESS, "COLD_CACHED", 4))
        self.assertEqual(session.unproven_warm, ())

    def test_a_resumed_label_starts_a_resumed_session(self):
        first = chain(1, T0, [14.0, 14.0], [1.0])
        second = chain(3, T0 + 1200.0, [14.0, 14.0], [1.0], served0=2, proc_start=T0 - 20.0, delay_s=3.0)
        jobs = first + second
        result = cm.sessions(jobs, labels_for(jobs, starts={3: "RESUMED"}), 5)
        self.assertEqual([s.session_id for s in result], ["run-test#1", "run-test#2"])
        self.assertEqual([s.start_kind for s in result], [cm.NEW_PROCESS, cm.RESUMED])
        self.assertEqual(result[1].start_label, "RESUMED")

    def test_a_long_gap_splits_even_under_a_warm_label(self):
        jobs = chain(1, T0, [14.0, 14.0], [9.0])
        result = cm.sessions(jobs, labels_for(jobs), 5)  # job 2 mislabelled WARM
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1].start_kind, cm.RESUMED)  # the counter says the process served before

    def test_a_gap_between_idle_and_the_limit_stays_and_is_capped(self):
        jobs = chain(1, T0, [14.0, 14.0], [6.5])
        result = cm.sessions(jobs, labels_for(jobs), 5)
        self.assertEqual(len(result), 1)
        cost = cm.price_sessions(result, RATES, None, "b", 0.0)[0]
        self.assertAlmostEqual(cost.gaps_s, 5.0)
        self.assertAlmostEqual(cost.gap_excess_s, 1.5)

    def test_a_new_process_splits_even_after_a_short_gap(self):
        jobs = [done(1, T0, 14.0, proc="proc-1"), done(2, T0 + 15.0, 14.0, proc="proc-2", served=0)]
        result = cm.sessions(jobs, labels_for(jobs, starts={2: "COLD_CACHED"}), 5)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1].start_kind, cm.NEW_PROCESS)

    def test_without_labels_the_proof_decides(self):
        jobs = chain(1, T0, [14.0, 14.0, 14.0], [1.0, 1.0])
        self.assertEqual(len(cm.sessions(jobs, None, 5)), 1)
        switched = [done(1, T0, 14.0, proc="proc-1"), done(2, T0 + 15.0, 14.0, proc="proc-2", served=0)]
        self.assertEqual(len(cm.sessions(switched, [], 5)), 2)

    def test_an_unproven_warm_label_is_kept_and_recorded(self):
        jobs = [done(1, T0, 14.0), done(2, T0 + 15.0, 14.0, served=1, worker="worker-bbbb", pod="worker-bbbb")]
        result = cm.sessions(jobs, labels_for(jobs), 5)
        self.assertEqual(len(result), 1)  # the labels decide the sessions
        self.assertEqual(result[0].unproven_warm, (2,))

    def test_a_failed_job_with_identity_stays_in_its_session(self):
        handled = {"type": "exception", "proc_uuid": "proc-1", "pickup_wall": T0 + 15.0, "end_wall": T0 + 20.0}
        jobs = [done(1, T0, 14.0, proc_start=T0 - 20.0),
                done(2, T0 + 15.0, 5.0, served=1, failure=handled, proc_start=T0 - 20.0),
                done(3, T0 + 21.0, 14.0, served=2, proc_start=T0 - 20.0)]
        result = cm.sessions(jobs, labels_for(jobs), 5)
        self.assertEqual([[j.job_seq for j in s.jobs] for s in result], [[1, 2, 3]])
        self.assertTrue(result[0].jobs[1].failed)
        self.assertEqual(result[0].unproven_warm, ())

    def test_labels_may_be_objects_with_enum_values(self):
        class Label(enum.Enum):
            COLD_CACHED = "COLD_CACHED"
            WARM = "WARM"
            CAPACITY_WAIT = "CAPACITY_WAIT"

        @dataclasses.dataclass
        class JobLabel:
            job_seq: int
            label: Label
            modifiers: list
            evidence: dict

        jobs = chain(1, T0, [14.0, 14.0], [1.0])
        labels = [JobLabel(1, Label.COLD_CACHED, [Label.CAPACITY_WAIT], {"waits": waits(31.0, 2.0, pre_start=33.0)}),
                  JobLabel(2, Label.WARM, [], {})]
        session = cm.sessions(jobs, labels, 5)[0]
        self.assertEqual((session.start_label, session.start_modifiers), ("COLD_CACHED", ("CAPACITY_WAIT",)))
        self.assertEqual((session.pre_start_s, session.started_at_wall), (33.0, None))

    def test_context_comes_from_the_caller(self):
        jobs = chain(1, T0, [14.0], [])
        session = cm.sessions(jobs, labels_for(jobs, pre_start=12.5), 5, run_id="run-x", arm="E3",
                              endpoint_id=ENDPOINT, gpus={"worker-aaaa": "NVIDIA A40"})[0]
        self.assertEqual((session.session_id, session.run_id, session.arm, session.endpoint_id),
                         ("run-x#1", "run-x", "E3", ENDPOINT))
        self.assertEqual((session.gpu_type, session.pre_start_s, session.idle_timeout_s), ("NVIDIA A40", 12.5, 5.0))
        self.assertEqual((session.drain_extension_s, session.tail_end_wall), (0.0, None))  # sessions() never extends

    def test_untimed_jobs_belong_to_no_session(self):
        cancelled = done(2, T0 + 100.0, 0.0, output=False, worker=None, status="CANCELLED")
        cancelled["exec_ms"] = None
        jobs = [done(1, T0, 14.0), cancelled]
        result = cm.sessions(jobs, labels_for(jobs, starts={2: "UNLABELLED"}), 5)
        self.assertEqual([[j.job_seq for j in s.jobs] for s in result], [[1]])

    def test_bad_labels_are_refused(self):
        jobs = chain(1, T0, [14.0], [])
        with self.assertRaises(ValueError):
            cm.sessions(jobs, [{"job_seq": 1, "label": "WARM"}, {"job_seq": 1, "label": "WARM"}], 5)
        with self.assertRaises(ValueError):
            cm.sessions(jobs, [{"label": "WARM"}], 5)
        with self.assertRaises(ValueError):
            cm.sessions(jobs, [], -1)


class KeptAliveTest(unittest.TestCase):
    """PROTOCOL 3.6 rule 2 and 3.7: a KEPT_ALIVE gap continues the session and is billed in full."""

    def jobs(self, gap):
        return chain(1, T0, [14.0, 14.0], [gap], in_worker=20.0, delay_s=35.0)

    def test_a_kept_alive_job_continues_its_session_and_its_gap_is_billed_in_full(self):
        jobs = self.jobs(600.0)
        labels = labels_for(jobs, starts={2: "KEPT_ALIVE"}, pre_start=10.0)
        (session,) = cm.sessions(jobs, labels, 5, gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual((session.kept_alive, session.unproven_warm, session.start_kind), ((2,), (), cm.NEW_PROCESS))
        b = cm.price_sessions([session], RATES, None, "b", (1.75, 0.5))[0]
        # start 20 + 1.75, runs 14 + 14, the whole 600 s gap (not 5 s), idle 5 = 654.75 -> 655 s
        self.assertEqual((b.gaps_s, b.kept_alive_s, b.gap_excess_s), (600.0, 600.0, 0.0))
        self.assertAlmostEqual(b.billed_s_raw, 654.75)
        self.assertEqual(b.billed_s, 655)
        self.assertAlmostEqual(b.usd, 655 * A40)
        self.assertEqual(b.interval, (T0 - 21.75, T0 + 633.0))  # one worker run across the gap
        a = cm.price_sessions([session], RATES, None, "a")[0]
        self.assertAlmostEqual(a.billed_s_raw, 25.0 + 28.0 + 600.0 + 5.0)
        json.dumps(dataclasses.asdict(b))  # plain data

    def test_a_resumed_job_still_starts_a_new_session(self):
        jobs = self.jobs(600.0)
        sessions = cm.sessions(jobs, labels_for(jobs, starts={2: "RESUMED"}), 5, gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual([s.start_kind for s in sessions], [cm.NEW_PROCESS, cm.RESUMED])
        self.assertEqual([s.kept_alive for s in sessions], [(), ()])
        costs = cm.price_sessions(sessions, RATES, None, "b", (1.75, 0.5))
        self.assertEqual([(c.gaps_s, c.kept_alive_s) for c in costs], [(0.0, 0.0), (0.0, 0.0)])  # it scaled down
        self.assertEqual([c.billed_s for c in costs], [41, 20])  # 21.75 + 14 + 5 = 40.75; 0.5 + 14 + 5 = 19.5

    def test_warm_jobs_after_a_kept_alive_job_stay_in_the_session(self):
        jobs = chain(1, T0, [14.0, 14.0, 14.0, 14.0], [300.0, 1.0, 6.5])
        (session,) = cm.sessions(jobs, labels_for(jobs, starts={2: "KEPT_ALIVE"}), 5)
        self.assertEqual(session.kept_alive, (2,))
        cost = cm.price_sessions([session], RATES, None, "b", 0.0)[0]
        self.assertEqual((cost.gaps_s, cost.kept_alive_s, cost.gap_excess_s), (306.0, 300.0, 1.5))  # 300 + 1 + capped 5

    def test_a_kept_alive_label_on_another_process_is_kept_but_unproven(self):
        jobs = [done(1, T0, 14.0, proc="proc-1"), done(2, T0 + 614.0, 14.0, proc="proc-2", served=1)]
        (session,) = cm.sessions(jobs, labels_for(jobs, starts={2: "KEPT_ALIVE"}), 5)
        self.assertEqual((session.kept_alive, session.unproven_warm), ((2,), (2,)))

    def test_labels_may_be_enum_members_and_without_a_label_the_gap_splits(self):
        class Label(enum.Enum):
            COLD_CACHED = "COLD_CACHED"
            KEPT_ALIVE = "KEPT_ALIVE"

        jobs = self.jobs(600.0)
        labels = [{"job_seq": 1, "label": Label.COLD_CACHED, "evidence": {"waits": waits()}},
                  {"job_seq": 2, "label": Label.KEPT_ALIVE, "evidence": {}}]
        self.assertEqual([s.kept_alive for s in cm.sessions(jobs, labels, 5)], [(2,)])
        self.assertEqual(len(cm.sessions(jobs, None, 5)), 2)  # job records alone cannot show the worker kept running

    def test_a_first_timed_job_labelled_kept_alive_is_an_old_process(self):
        cancelled = done(1, T0, 0.0, output=False, status="CANCELLED")
        cancelled["exec_ms"] = None
        jobs = [cancelled, done(2, T0 + 700.0, 14.0, served=3, proc_start=T0 - 2000.0)]
        (session,) = cm.sessions(jobs, labels_for(jobs, starts={2: "KEPT_ALIVE"}), 5)
        self.assertEqual((session.start_kind, session.kept_alive), (cm.RESUMED, ()))


class CrashEvidenceTest(unittest.TestCase):
    """PROTOCOL 3.7: sessions record which of their jobs show a crash restart before pickup."""

    def test_what_counts_as_a_crash_restart(self):
        def unhealthy(lo, mid, hi):
            return {"waits": {**waits(), "unhealthy_s": {"lo": lo, "mid": mid, "hi": hi}}}

        cases = {
            "labelled UNHEALTHY_RESTART": (label(1, "UNHEALTHY_RESTART"), True),
            "UNHEALTHY time inside the window": (label(1, "COLD_PULL", evidence=unhealthy(0.0, 12.0, 20.0)), True),
            "two UNHEALTHY polls in a row": (label(1, "COLD_PULL", evidence=unhealthy(5.0, 5.0, 20.0)), True),
            "only an interval touching a poll outside the window": (
                label(1, "COLD_CACHED", evidence=unhealthy(0.0, 0.0, 8.0)), False),
            "the window's poll statuses": (
                label(1, "COLD_PULL", evidence={"polls": {"serving_statuses": ["ABSENT", "unhealthy", "RUNNING"]}}), True),
            "a rule's UNHEALTHY poll count": (label(1, "COLD_PULL", evidence={"numbers": {"unhealthy_polls": 2}}), True),
            "a plain warm job": (label(1, "WARM"), False),
            "no evidence": (label(1, "COLD_CACHED", evidence={}), False),
            "no label": (None, False),
        }
        for case, (lab, expected) in cases.items():
            with self.subTest(case=case):
                self.assertIs(cm.label_crash_restart(lab), expected)

    def test_sessions_and_costs_carry_their_crash_jobs(self):
        first = chain(1, T0, [14.0, 14.0], [1.0])
        second = chain(3, T0 + 1200.0, [14.0, 14.0], [1.0], proc="proc-2")
        jobs = first + second
        labels = labels_for(jobs, starts={3: "UNHEALTHY_RESTART"})
        labels[1] = label(2, "WARM", evidence={"waits": {**waits(), "unhealthy_s": {"lo": 0.0, "mid": 0.5, "hi": 3.0}}})
        sessions = cm.sessions(jobs, labels, 5, gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual([s.crash_jobs for s in sessions], [(2,), (3,)])
        self.assertEqual([s.crash_restart for s in sessions], [True, True])
        costs = cm.price_sessions(sessions, RATES, None, "b", 0.0)
        self.assertEqual([(c.crash_jobs, c.crash_restart) for c in costs], [((2,), True), ((3,), True)])
        clean = cm.sessions(jobs, labels_for(jobs, starts={3: "COLD_CACHED"}), 5)
        self.assertEqual([s.crash_restart for s in clean], [False, False])
        self.assertEqual([s.crash_jobs for s in cm.sessions(jobs, None, 5)], [(), ()])  # no labels, no evidence


def unlabelled(seq, reason=constants.SCALE_DOWN_UNOBSERVED):
    """An UNLABELLED JobLabel as the labeller writes it: the reason in evidence['reason']."""
    lab = label(seq, "UNLABELLED")
    lab["evidence"]["reason"] = reason
    return lab


class UnpricedStartTest(unittest.TestCase):
    """PROTOCOL 3.7 (v0.4): a session whose start cannot be priced keeps its timeline, usd None."""

    def two_episodes(self, second_label, *, gap=900.0):
        """Episode 1 on proc-1 (2 jobs), then the same process again after `gap` seconds (2 jobs),
        its first job labelled by `second_label`."""
        first = chain(1, T0, [14.0, 14.0], [1.0], in_worker=20.0, delay_s=35.0)
        second = chain(3, T0 + 29.0 + gap, [14.0, 14.0], [1.0], served0=2, proc_start=T0 - 20.0, delay_s=2.5)
        jobs = first + second
        labels = labels_for(jobs)
        labels[2] = second_label
        return cm.sessions(jobs, labels, 5, endpoint_id=ENDPOINT, gpus={"worker-aaaa": "NVIDIA A40"})

    def test_what_makes_a_start_unpriceable(self):
        self.assertIsNone(cm.label_unpriced_start(label(1, "RESUMED")))
        self.assertIsNone(cm.label_unpriced_start(label(1, "WARM")))
        self.assertIsNone(cm.label_unpriced_start(None))  # no label at all is not UNLABELLED
        text = cm.label_unpriced_start(unlabelled(1))
        self.assertIn("UNLABELLED (scale_down_unobserved)", text)
        self.assertIn("neither a continuation nor a priceable resumed start", text)
        self.assertIn("UNLABELLED (no successful worker poll)", cm.label_unpriced_start(unlabelled(1, "no successful worker poll")))
        self.assertIn("no reason recorded", cm.label_unpriced_start(label(1, "UNLABELLED")))

    def test_a_same_process_job_unlabelled_after_a_long_gap_starts_an_unpriced_session(self):
        first, second = self.two_episodes(unlabelled(3))
        self.assertEqual(([j.job_seq for j in first.jobs], [j.job_seq for j in second.jobs]), ([1, 2], [3, 4]))
        self.assertIsNone(first.unpriced_start)
        self.assertIn("scale_down_unobserved", second.unpriced_start)
        self.assertEqual((second.start_label, second.start_kind), ("UNLABELLED", cm.RESUMED))  # the counter, for the report
        self.assertIsNone(cm.billed_start_a(second))
        self.assertIsNone(cm.billed_start_b(second, (2.0, 1.5)))  # not priced as a resumed start
        for start_def in ("a", "b"):
            with self.subTest(start_def=start_def):
                priced, unpriced = cm.price_sessions([first, second], RATES, None, start_def, (2.0, 1.5))
                self.assertIsNotNone(priced.usd)
                self.assertFalse(priced.unpriced)
                self.assertEqual((unpriced.start_s, unpriced.billed_s_raw, unpriced.billed_s, unpriced.usd),
                                 (None, None, None, None))
                self.assertIn(f"start ({start_def}) cannot be priced", unpriced.note)
                self.assertIn("scale_down_unobserved", unpriced.note)
                self.assertEqual(unpriced.unpriced_start, second.unpriced_start)
                self.assertEqual(unpriced.rate_usd_s, A40)  # what is known is still reported
                pickup, end = second.jobs[0].pickup_wall, second.jobs[-1].end_wall
                self.assertEqual(unpriced.interval, (pickup, end + 5.0))  # the timeline is kept
                self.assertTrue(unpriced.unpriced)
                json.dumps(dataclasses.asdict(unpriced))  # plain data

    def test_the_same_jobs_labelled_resumed_or_kept_alive_are_priced(self):
        resumed = self.two_episodes(label(3, "RESUMED"))
        self.assertEqual([s.unpriced_start for s in resumed], [None, None])
        self.assertEqual(cm.price_sessions(resumed, RATES, None, "b", (2.0, 1.5))[1].start_s, 1.5)
        (kept,) = self.two_episodes(label(3, "KEPT_ALIVE"))  # one worker run across the gap
        self.assertEqual((kept.kept_alive, kept.unpriced_start), ((3,), None))
        self.assertIsNotNone(cm.price_sessions([kept], RATES, None, "b", (2.0, 1.5))[0].usd)

    def test_an_unlabelled_job_never_continues_a_session(self):
        jobs = chain(1, T0, [14.0, 14.0], [1.0])  # a gap well inside the idle timeout
        labels = labels_for(jobs)
        labels[1] = unlabelled(2, "gap unknown")
        sessions = cm.sessions(jobs, labels, 5, gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual([[j.job_seq for j in s.jobs] for s in sessions], [[1], [2]])
        self.assertEqual([s.unpriced_start is None for s in sessions], [True, False])

    def test_an_unlabelled_new_process_is_unpriced_too(self):
        jobs = chain(1, T0, [14.0], [], in_worker=20.0)
        (session,) = cm.sessions(jobs, [unlabelled(1, "no successful worker poll between submit and pickup")], 5,
                                 gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual(session.start_kind, cm.NEW_PROCESS)
        cost = cm.price_sessions([session], RATES, None, "b", 2.0)[0]
        self.assertEqual((cost.usd, cost.interval), (None, (T0, T0 + 19.0)))
        self.assertIn("no successful worker poll", cost.note)

    def test_a_start_missing_its_facts_keeps_its_timeline(self):
        jobs = chain(1, T0, [14.0], [], in_worker=20.0)
        jobs[0]["output"]["proc"]["proc_start_wall"] = None  # no /proc: S_b cannot be computed
        (session,) = cm.sessions(jobs, labels_for(jobs), 5, gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertIsNone(session.unpriced_start)
        b = cm.price_sessions([session], RATES, None, "b", 2.0)[0]
        self.assertEqual((b.usd, b.interval, b.unpriced), (None, (T0, T0 + 19.0), True))
        self.assertIn("start (b) needs the first job's in-worker pickup and process start", b.note)
        self.assertIsNotNone(cm.price_sessions([session], RATES, None, "a")[0].usd)  # (a) has what it needs
        self.assertFalse(dataclasses.replace(b, first_pickup_wall=None).unpriced)  # no timeline: not this case

    def test_without_labels_pricing_is_unchanged(self):
        sessions = cm.sessions(chain(1, T0, [14.0, 14.0], [1.0]), None, 5, gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual([s.unpriced_start for s in sessions], [None])
        self.assertIsNotNone(cm.price_sessions(sessions, RATES, None, "b", 2.0)[0].usd)


class BilledStartTest(unittest.TestCase):
    """PROTOCOL 3.7 [M5]: (b) is confirmatory and unchanged; (a) is descriptive, from the serving
    container's startedAt when the polls captured one, else delayTime minus the pre-start time."""

    def test_a_restore_is_priced_from_the_pickup_time_re_read_ad141(self):
        """[AD141] A counter-0 process restored from a pre-job snapshot on another host keeps the
        proc_start_wall it cached at start-up, hours earlier. Its pickup identity shows the restore;
        (b) runs its in-worker time from the re-read process start (wall - (boot_s - proc_start_boot_s)),
        never from the cached start. Without a usable re-read it cannot be priced: unpriced, noted."""
        def restored(identity, mismatch=("boot_id", "boot_clock")):
            event = done(1, T0, 14.0, proc_start=T0 - 6 * 3600.0, delay_s=4.0)
            event["output"]["job"]["pickup_identity"] = {"pid": 7, "boot_id": "b2", "uptime_s": 500.0,
                                                         "mismatch": list(mismatch), **identity}
            return cm.sessions([event], [label(1, "PRE_STARTED")], 5, gpus={"worker-aaaa": "NVIDIA A40"})[0]

        reread = {"wall": T0, "boot_s": 500.0, "proc_start_boot_s": 498.6}  # restored 1.4 s before pickup
        session = restored(reread)
        self.assertEqual((session.start_kind, session.jobs[0].restore), (cm.NEW_PROCESS, True))
        self.assertAlmostEqual(session.jobs[0].reread_start_wall, T0 - 1.4, places=5)
        self.assertAlmostEqual(cm.billed_start_b(session, (2.0, 1.5)), 1.4 + 2.0, places=5)  # not 6 h + 2 s
        for names in (["proc_start"], ["boot_clock"], ["boot_id"]):
            with self.subTest(mismatch=names):
                self.assertAlmostEqual(cm.billed_start_b(restored(reread, names), 2.0), 3.4, places=5)
        for names in ([], ["pid"], ["uptime"]):  # no restore shown: the cached start, as before
            with self.subTest(mismatch=names):
                self.assertAlmostEqual(cm.billed_start_b(restored(reread, names), 2.0), 6 * 3600.0 + 2.0)
        blind = restored({"wall": T0, "boot_s": None, "proc_start_boot_s": 498.6})
        self.assertEqual((blind.jobs[0].restore, blind.jobs[0].reread_start_wall), (True, None))
        self.assertIsNone(cm.billed_start_b(blind, 2.0))
        (cost,) = cm.price_sessions([blind], {"NVIDIA A40": A40}, None, "b", 2.0)
        self.assertTrue(cost.unpriced and "shows a restore" in cost.note and "[AD141]" in cost.note)
        (a_cost,) = cm.price_sessions([blind], {"NVIDIA A40": A40}, None, "a")
        self.assertTrue(a_cost.priced)  # (a) does not read the process start

    def session(self, labels=None, **kw):
        jobs = chain(1, T0, [14.0], [], **kw)
        return cm.sessions(jobs, labels_for(jobs, pre_start=10.0) if labels is None else labels, 5,
                           gpus={"worker-aaaa": "NVIDIA A40"})[0]

    def test_start_a_prefers_the_containers_started_at(self):
        session = self.session(labels=[label(1, "COLD_CACHED", pre_start=10.0, started_at=T0 - 21.5)], delay_s=35.0)
        self.assertEqual((session.started_at_wall, session.pre_start_s, session.start_a_note), (T0 - 21.5, 10.0, None))
        self.assertEqual(cm.billed_start_a(session), 21.5)  # pickup - startedAt, not 35 - 10
        no_delay = self.session(labels=[label(1, "COLD_CACHED", started_at=T0 - 21.5)], delay_s=None)
        self.assertEqual(cm.billed_start_a(no_delay), 21.5)  # the startedAt path needs no delayTime
        self.assertFalse(hasattr(cm, "label_start_wait"))  # v0.4's capacity + initialising rule is gone

    def test_start_a_falls_back_to_delay_minus_the_pre_start_time(self):
        session = self.session(delay_s=35.0)
        self.assertEqual((session.started_at_wall, session.pre_start_s), (None, 10.0))  # the mid, not lo or hi
        self.assertEqual(cm.billed_start_a(session), 25.0)
        waits_only = self.session(labels=[label(1, "COLD_CACHED", capacity=40.0, initializing=5.0, pre_start=3.0)],
                                  delay_s=35.0)
        self.assertEqual(cm.billed_start_a(waits_only), 32.0)  # capacity and initialising no longer enter (a)

    def test_start_a_is_floored_at_zero_on_both_paths(self):
        late = self.session(labels=[label(1, "COLD_CACHED", started_at=T0 + 3.0)], delay_s=35.0)
        self.assertEqual(cm.billed_start_a(late), 0.0)
        long_wait = self.session(labels=[label(1, "COLD_CACHED", pre_start=40.0)], delay_s=35.0)
        self.assertEqual(cm.billed_start_a(long_wait), 0.0)

    def test_start_a_without_evidence_is_none_with_a_note(self):
        cases = {
            "no label": [],
            "no evidence['waits']": [label(1, "COLD_CACHED", evidence={})],
            "an empty waits": [label(1, "COLD_CACHED", evidence={"waits": {}})],
            "the v0.4 waits without pre_start_s": [label(1, "COLD_CACHED", evidence={"waits": {
                k: v for k, v in waits(4.0, 6.0).items() if k != "pre_start_s"}})],
            "the v0.1 shape": [label(1, "COLD_CACHED", evidence={"waits": {"capacity_s": {"lower": 1.0, "upper": 2.0},
                                                                          "initializing_s": {"lower": 0.0, "upper": 0.0}}})],
            "a negative mid": [label(1, "COLD_CACHED", pre_start=-1.0)],
            "a null window": [label(1, "COLD_CACHED", evidence={"waits": {**waits(pre_start=5.0), "window": None}})],
            "a startedAt that is not a number": [label(1, "COLD_CACHED", evidence={
                "container": {"started_at_wall": "2026-12-10T09:00:00Z"}})],
            "a non-finite startedAt": [label(1, "COLD_CACHED", evidence={"container": {"started_at_wall": math.inf}})],
        }
        for case, labels in cases.items():
            with self.subTest(case=case):
                session = self.session(labels=labels, delay_s=35.0)
                self.assertEqual((session.pre_start_s, session.started_at_wall), (None, None))
                self.assertTrue(session.start_a_note)
                self.assertIsNone(cm.billed_start_a(session))
                cost = cm.price_sessions([session], RATES, None, "a")[0]
                self.assertEqual((cost.start_s, cost.usd), (None, None))
                self.assertIn("start (a) needs the first job's startedAt or pre-start evidence", cost.note)
                self.assertIsNotNone(cm.price_sessions([session], RATES, None, "b")[0].usd)  # (b) is unaffected
        no_delay = self.session(delay_s=None)
        self.assertIsNone(cm.billed_start_a(no_delay))
        self.assertIn("delayTime", cm.price_sessions([no_delay], RATES, None, "a")[0].note)
        container_only = self.session(labels=[label(1, "COLD_CACHED", started_at=T0 - 20.0,
                                                    evidence={"container": {"started_at_wall": T0 - 20.0}})])
        self.assertEqual(cm.billed_start_a(container_only), 20.0)  # waits are not needed with a startedAt

    def test_the_label_readers(self):
        self.assertEqual(cm.label_pre_start(label(1, "COLD_PULL", pre_start=7.5)), (7.5, None))
        self.assertEqual(cm.label_pre_start(None), (None, "the first job has no label"))
        self.assertIn("pre_start_s", cm.label_pre_start(label(1, "COLD_PULL", evidence={"waits": {"window": [0, 1]}}))[1])
        self.assertEqual(cm.label_started_at(label(1, "COLD_PULL", started_at=T0)), T0)
        for bad in (None, {"evidence": {}}, {"evidence": {"container": {"started_at_wall": True}}}):
            with self.subTest(label=bad):
                self.assertIsNone(cm.label_started_at(bad))

    def test_start_b_for_new_and_resumed_processes(self):
        session = self.session(in_worker=20.0)
        self.assertAlmostEqual(cm.billed_start_b(session, (1.75, 0.5)), 21.75)
        self.assertAlmostEqual(cm.billed_start_b(session, 1.0), 21.0)
        resumed = dataclasses.replace(session, start_kind=cm.RESUMED)
        self.assertEqual(cm.billed_start_b(resumed, (1.75, 0.5)), 0.5)  # its process start is old
        no_start = dataclasses.replace(session, jobs=(dataclasses.replace(session.jobs[0], proc_start_wall=None),))
        self.assertIsNone(cm.billed_start_b(no_start))  # no /proc: S_b cannot be computed
        late = dataclasses.replace(session, jobs=(dataclasses.replace(session.jobs[0], proc_start_wall=T0 + 1.0),))
        self.assertIsNone(cm.billed_start_b(late))  # process start after pickup: contradictory

    def test_start_constants(self):
        self.assertEqual(cm.start_constants((1.5, 0.25)), cm.StartConstants(1.5, 0.25))
        self.assertEqual(cm.start_constants(2), cm.StartConstants(2.0, 2.0))
        for bad in (-1.0, (1.0, -0.5), "x", (1.0,), float("inf")):
            with self.subTest(c=bad), self.assertRaises(ValueError):
                cm.start_constants(bad)


class PriceTest(unittest.TestCase):
    def one_session(self, run_id="run-test", **kw):
        jobs = chain(1, T0, [14.0, 14.0, 14.0], [1.25, 1.5], delay_s=35.0, in_worker=20.0, run_id=run_id)
        defaults = dict(endpoint_id=ENDPOINT, gpus={"worker-aaaa": "NVIDIA A40"})
        return cm.sessions(jobs, labels_for(jobs, pre_start=10.0), 5, **{**defaults, **kw})

    def test_one_session_under_both_definitions(self):
        sessions = self.one_session()
        a = cm.price_sessions(sessions, RATES, None, "a")[0]
        self.assertEqual((a.start_s, a.exec_s, a.gaps_s, a.idle_s), (25.0, 42.0, 2.75, 5.0))
        self.assertAlmostEqual(a.billed_s_raw, 74.75)
        self.assertEqual(a.billed_s, 75)
        self.assertAlmostEqual(a.usd, 75 * A40)
        self.assertEqual((a.n_jobs, a.c_s, a.rate_usd_s, a.note), (3, 0.0, RATES["NVIDIA A40"], None))
        b = cm.price_sessions(sessions, RATES, None, "b", (1.75, 0.5))[0]
        self.assertAlmostEqual(b.start_s, 21.75)
        self.assertAlmostEqual(b.billed_s_raw, 71.5)
        self.assertEqual((b.billed_s, b.c_s, b.start_kind), (72, 1.75, cm.NEW_PROCESS))
        self.assertEqual(b.first_pickup_wall, T0)
        self.assertEqual(b.end_wall, T0 + 44.75)
        self.assertEqual(b.interval, (T0 - 21.75, T0 + 49.75))

    def test_identity_with_c_zero_is_the_in_worker_span_plus_idle(self):
        session = self.one_session()[0]
        cost = cm.price_sessions([session], RATES, None, "b", 0.0)[0]
        span = session.jobs[-1].end_wall - session.jobs[0].proc_start_wall + 5
        self.assertAlmostEqual(cost.billed_s_raw, span, places=6)
        self.assertEqual(cost.billed_s, math.ceil(span))

    def test_each_session_has_its_own_start_idle_tail_and_round_up(self):
        first = chain(1, T0, [14.0, 14.0, 14.0], [1.25, 1.5], delay_s=35.0)
        second = chain(4, T0 + 1200.0, [28.0, 0.5], [1.0], served0=3, proc_start=T0 - 20.0, delay_s=3.25)
        jobs = first + second
        labels = labels_for(jobs, starts={4: "RESUMED"}, pre_start=10.0)
        sessions = cm.sessions(jobs, labels, 5, endpoint_id=ENDPOINT, gpus={"worker-aaaa": "NVIDIA A40"})
        costs = cm.price_sessions(sessions, RATES, None, "a")
        self.assertEqual([c.start_s for c in costs], [25.0, 3.25])  # the resumed job's waits are 0
        self.assertEqual([c.billed_s for c in costs], [75, 38])  # 74.75 -> 75 and 37.75 -> 38
        self.assertEqual([c.idle_s for c in costs], [5.0, 5.0])
        self.assertAlmostEqual(sum(c.usd for c in costs), 113 * A40)
        b = cm.price_sessions(sessions, RATES, None, "b", (1.75, 0.5))
        self.assertEqual([c.start_s for c in b], [21.75, 0.5])  # the resumed start is the constant alone

    def test_each_session_is_priced_at_its_own_gpu(self):
        first = chain(1, T0, [14.0], [], worker="worker-aaaa", proc="proc-1")
        second = chain(2, T0 + 900.0, [14.0], [], worker="worker-bbbb", proc="proc-2")
        jobs = first + second
        sessions = cm.sessions(jobs, labels_for(jobs, starts={2: "COLD_PULL"}), 5,
                               gpus={"worker-aaaa": "NVIDIA A40", "worker-bbbb": "NVIDIA L40S"})
        costs = cm.price_sessions(sessions, RATES, None, "b", 0.0)
        self.assertAlmostEqual(costs[0].usd, costs[0].billed_s * A40)
        self.assertAlmostEqual(costs[1].usd, costs[1].billed_s * L40S)

    def test_two_runs_with_different_rates_are_priced_separately(self):
        old, new = {"NVIDIA A40": A40}, {"NVIDIA A40": 1.39 / 3600}
        sessions = self.one_session("run-1") + self.one_session("run-2")
        self.assertEqual([s.run_id for s in sessions], ["run-1", "run-2"])
        costs = cm.price_sessions(sessions, {"run-1": old, "run-2": new}, None, "b", 0.0)
        self.assertEqual([c.billed_s for c in costs], [costs[0].billed_s] * 2)
        self.assertEqual([c.rate_usd_s for c in costs], [A40, 1.39 / 3600])
        self.assertAlmostEqual(costs[1].usd / costs[0].usd, 1.39 / 1.22)
        plain = cm.price_sessions(sessions, old, None, "b", 0.0)  # one snapshot for every session
        self.assertEqual([c.rate_usd_s for c in plain], [A40, A40])

    def test_a_run_without_rates_is_not_priced(self):
        sessions = self.one_session("run-2")
        cost = cm.price_sessions(sessions, {"run-1": {"NVIDIA A40": A40}}, None, "b", 0.0)[0]
        self.assertIsNone(cost.usd)
        self.assertIsNotNone(cost.billed_s)
        self.assertIn("no rates recorded for run run-2", cost.note)
        anonymous = [dataclasses.replace(sessions[0], run_id=None)]
        self.assertIn("no run id", cm.price_sessions(anonymous, {"run-1": {"NVIDIA A40": A40}}, None, "b")[0].note)
        for bad in ({"run-1": {"NVIDIA A40": A40}, "NVIDIA A40": A40}, [("NVIDIA A40", A40)]):
            with self.subTest(rates=bad), self.assertRaises(ValueError):
                cm.price_sessions(sessions, bad, None, "b")

    def test_an_unknown_gpu_is_not_priced(self):
        unreported = cm.price_sessions(self.one_session(gpus={}), RATES, None, "b", 0.0)[0]
        self.assertIsNone(unreported.usd)
        self.assertFalse(unreported.priced)
        self.assertIsNotNone(unreported.billed_s)
        self.assertIn("GPU type was not reported", unreported.note)
        off_plan = self.one_session(gpus={"worker-aaaa": "NVIDIA H100 80GB HBM3"})
        unknown = cm.price_sessions(off_plan, RATES, None, "b")[0]
        self.assertIn("no rate for GPU type", unknown.note)

    def test_the_idle_timeout_argument_overrides_the_sessions(self):
        jobs = chain(1, T0, [14.0, 14.0], [6.5])
        sessions = cm.sessions(jobs, labels_for(jobs), 5, gpus={"worker-aaaa": "NVIDIA A40"})
        cost = cm.price_sessions(sessions, RATES, 10, "b", 0.0)[0]
        self.assertEqual((cost.idle_s, cost.gaps_s, cost.gap_excess_s), (10.0, 6.5, 0.0))

    def test_bad_start_definition(self):
        with self.assertRaises(ValueError):
            cm.price_sessions(self.one_session(), RATES, None, "c")


class EventsTest(unittest.TestCase):
    """One run's events.jsonl records, shaped as ARCHITECTURE v0.2 'Events' describes."""

    def events(self, *, verified_idle=5, settings_idle=7):
        submit = T0 - 35.0
        polls = [(-33.0, []), (-28.0, "INITIALIZING"), (-23.0, "INITIALIZING"), (-18.0, "INITIALIZING"),
                 (-13.0, "RUNNING"), (-8.0, "RUNNING"), (-3.0, "RUNNING")]
        events = [
            run_start("run-e", {"NVIDIA A40": A40}, idle=settings_idle, arm="E3"),
            {"type": "endpoint_created", "run_id": "run-e", "t_wall": submit - 200, "endpoint_id": ENDPOINT,
             "name": "s2zb-e3-schnell-202612100830-abcdef", "resolved_by": "201",
             "response": {"id": ENDPOINT, "workers": {"min": 0, "max": 1, "idleTimeout": 10}}},
            {"type": "endpoint_verified", "run_id": "run-e", "t_wall": submit - 190, "endpoint_id": ENDPOINT,
             "ok": True, "problems": [], "workers": {"min": 0, "max": 1, "idleTimeout": verified_idle}},
            {"type": "submit", "run_id": "run-e", "t_wall": submit, "job_seq": 1, "episode": 0, "role": "start",
             "submit_wall": submit, "ack_wall": submit + 0.25},
        ]
        for offset, status in polls:
            rows = []
            if status:  # the serving worker, plus an extra listed worker that max-1 endpoints show
                rows.append({"id": "worker-aaaa", "status": status, "isStale": False,
                             "gpuTypeId": "NVIDIA A40" if status == "RUNNING" else None})
                rows.append({"id": "worker-extra", "status": "IDLE", "isStale": False, "gpuTypeId": None})
            events.append({"type": "workers", "run_id": "run-e", "t_wall": T0 + offset, "endpoint_id": ENDPOINT,
                           "http_status": 200, "summary": {}, "workers": rows})
        events.append(done(1, T0, 14.0, delay_s=35.0, proc_start=T0 - 20.0, run_id="run-e"))
        events.append({"type": "submit", "run_id": "run-e", "t_wall": T0 + 15.0, "job_seq": 2, "episode": 0,
                       "role": "warm", "submit_wall": T0 + 15.0, "ack_wall": T0 + 15.25})
        events.append(done(2, T0 + 15.25, 14.0, served=1, delay_s=0.25, proc_start=T0 - 20.0, run_id="run-e"))
        return events

    def test_the_idle_timeout_rule_order(self):
        events = self.events()
        self.assertEqual(cm.idle_timeout_from_events(events), 5.0)  # endpoint_verified wins
        unverified = [e for e in events if e["type"] != "endpoint_verified"]
        self.assertEqual(cm.idle_timeout_from_events(unverified), 7.0)  # endpoint_created.response is not used
        no_read_back = self.events(verified_idle=None)
        self.assertEqual(cm.idle_timeout_from_events(no_read_back), 7.0)
        with self.assertRaises(ValueError):
            cm.idle_timeout_from_events([e for e in unverified if e["type"] != "run_start"])
        for bad in (True, 5000, "5", -1):
            verified = {"type": "endpoint_verified", "workers": {"idleTimeout": bad}}
            with self.subTest(idle=bad), self.assertRaises(ValueError):
                cm.idle_timeout_from_events([verified])
        twice = events + [{"type": "endpoint_verified", "workers": {"idleTimeout": 6}}]
        with self.assertRaises(ValueError):
            cm.idle_timeout_from_events(twice)

    def test_gpu_map_keeps_the_last_type_from_successful_polls(self):
        events = self.events()
        self.assertEqual(cm.gpu_map(events), {"worker-aaaa": "NVIDIA A40"})
        failed = {"type": "workers", "run_id": "run-e", "t_wall": T0 + 1.0, "http_status": 502,
                  "workers": [{"id": "worker-aaaa", "gpuTypeId": "NVIDIA L40S"}]}
        null = {"type": "workers", "run_id": "run-e", "t_wall": T0 + 2.0, "http_status": 200, "workers": None}
        self.assertEqual(cm.gpu_map(events + [failed, null]), {"worker-aaaa": "NVIDIA A40"})
        later = {"type": "workers", "run_id": "run-e", "t_wall": T0 + 3.0, "http_status": 200,
                 "workers": [{"id": "worker-aaaa", "gpuTypeId": "NVIDIA L40S"}]}
        self.assertEqual(cm.gpu_map(events + [later]), {"worker-aaaa": "NVIDIA L40S"})

    def test_s_a_comes_from_the_label_evidence_not_from_the_polls(self):
        events = self.events()
        # The polls would give 4.5 s not listed + 15 s INITIALIZING = 19.5 s; the labeller's
        # evidence says the pre-start time is 10 s at the midpoint estimate [M5].
        jobs = [e for e in events if e["type"] == "job_done"]
        session = cm.sessions_from_events(events, labels_for(jobs, capacity=2.0, initializing=8.0, pre_start=10.0))[0]
        self.assertEqual((session.session_id, session.arm, session.endpoint_id), ("run-e#1", "E3", ENDPOINT))
        self.assertEqual((session.gpu_type, session.idle_timeout_s, len(session.jobs)), ("NVIDIA A40", 5.0, 2))
        self.assertEqual((session.pre_start_s, session.started_at_wall), (10.0, None))
        cost = cm.price_sessions([session], cm.rates_from_events(events), None, "a")[0]
        self.assertEqual(cost.start_s, 25.0)
        self.assertEqual((cost.pre_start_s, cost.started_at_wall, cost.pull_s), (10.0, None, 0.0))
        json.dumps(dataclasses.asdict(cost))  # plain data
        with_start = cm.sessions_from_events(events, labels_for(jobs, pre_start=10.0, started_at=T0 - 18.0))[0]
        self.assertEqual(cm.price_sessions([with_start], cm.rates_from_events(events), None, "a")[0].start_s, 18.0)
        unlabelled = cm.sessions_from_events(events, None)[0]
        self.assertIsNone(cm.billed_start_a(unlabelled))  # no label: S_a is not computed from the polls

    def test_string_outputs_and_failure_fallback_are_priced(self):
        events = [e for e in self.events() if e["type"] != "job_done"]
        first = done(1, T0, 14.0, delay_s=35.0, proc_start=T0 - 20.0, run_id="run-e", as_text=True)
        failure = {"type": "cuda_oom", "stage": "generate", "exc_type": "OutOfMemoryError", "message": "",
                   "proc_uuid": "proc-1", "jobs_served_before": 1, "pickup_wall": T0 + 15.25,
                   "end_wall": T0 + 29.25, "worker_id": "worker-aaaa"}
        second = done(2, T0 + 15.25, 14.0, served=1, delay_s=0.25, status="FAILED", output=False, failure=failure,
                      error={"message": "CUDA out of memory"}, run_id="run-e")
        events += [first, second]
        labels = labels_for([first, second], pre_start=10.0)
        (session,) = cm.sessions_from_events(events, labels)
        self.assertEqual([j.job_seq for j in session.jobs], [1, 2])
        self.assertEqual([j.facts_from for j in session.jobs], ["output", "failure"])
        self.assertEqual(session.unproven_warm, ())  # the failed job proves warm from its own record
        rates = cm.rates_from_events(events)
        b = cm.price_sessions([session], rates, None, "b", 0.0)[0]
        # in-worker start 20 s + 14 s + gap 1.25 s + 14 s (the failed job) + idle 5 s
        self.assertAlmostEqual(b.billed_s_raw, 20.0 + 14.0 + 1.25 + 14.0 + 5.0)
        self.assertAlmostEqual(b.usd, 55 * A40)
        a = cm.price_sessions([session], rates, None, "a")[0]
        self.assertAlmostEqual(a.billed_s_raw, 25.0 + 14.0 + 1.25 + 14.0 + 5.0)

    def test_one_run_and_one_endpoint_per_call(self):
        events = self.events()
        self.assertEqual(cm.endpoint_from_events([e for e in events if e["type"] != "endpoint_created"]), ENDPOINT)
        self.assertIsNone(cm.endpoint_from_events([e for e in events if not e["type"].startswith("endpoint_")]))
        second = {"type": "endpoint_created", "endpoint_id": "bench-endpoint-bbbb"}
        with self.assertRaises(ValueError):
            cm.endpoint_from_events(events + [second])
        with self.assertRaises(ValueError):
            cm.sessions_from_events(events + [done(9, T0 + 999.0, 1.0, run_id="run-other")])


class PlantedTimelineTest(unittest.TestCase):
    def test_random_timelines_price_to_the_known_formula(self):
        rng = random.Random(20261205)
        for trial in range(25):
            execs = [round(rng.uniform(5, 40), 3) for _ in range(rng.randint(1, 5))]
            gaps = [round(rng.uniform(0.25, 7.0), 3) for _ in execs[1:]]
            in_worker = round(rng.uniform(10, 50), 3)
            delay = round(rng.uniform(55, 90), 3)
            pre_start = round(rng.uniform(0, 20), 3)
            jobs = chain(1, T0, execs, gaps, in_worker=in_worker, delay_s=delay)
            labels = labels_for(jobs, pre_start=pre_start)
            session = cm.sessions(jobs, labels, 5, gpus={"worker-aaaa": "NVIDIA L40S"})[0]
            capped = sum(min(g, 5.0) for g in gaps)
            for start_def, start in (("a", delay - pre_start), ("b", in_worker + 1.5)):
                with self.subTest(trial=trial, start_def=start_def):
                    cost = cm.price_sessions([session], RATES, None, start_def, 1.5)[0]
                    raw = start + sum(execs) + capped + 5.0
                    self.assertAlmostEqual(cost.billed_s_raw, raw, places=5)
                    self.assertEqual(cost.billed_s, math.ceil(round(raw, 3) - 1e-9))
                    self.assertAlmostEqual(cost.usd, cost.billed_s * L40S, places=12)


# --- v0.5 ------------------------------------------------------------------------------------

# PROTOCOL 4's pre-registered bounds and documented list prices; the figures it quotes use them.
MODELS = {
    "schnell": SCHNELL,
    "krea": types.SimpleNamespace(start_max_s=180, run_max_s=55, expected_start_s=40, expected_run_s=32),
    "hidream": types.SimpleNamespace(start_max_s=180, run_max_s=85, expected_start_s=40, expected_run_s=50),
    "qwen": types.SimpleNamespace(start_max_s=180, run_max_s=130, expected_start_s=40, expected_run_s=80),
}
LIST_A40 = constants.LIST_PRICES_USD_S["NVIDIA A40"]
LIST_L40S = constants.LIST_PRICES_USD_S["NVIDIA L40S"]
DRAIN_RESERVE_S = 120.0  # PROTOCOL 6: teardown_drain_s at the worst rate
ARM_RATES = (("E1", LIST_A40), ("E2", LIST_A40), ("E3", LIST_A40), ("E4", LIST_L40S))


def arm_schedule(arm):
    """The shipped plan's schedules (PROTOCOL 4): E1 three episodes of a start and 2 warm jobs plus a
    no-op episode; E2 and E4 ten, E3 twelve episodes of a start and 3 warm jobs."""
    if arm == "E1":
        return [Ep(k, gap, ["start", "warm", "warm"]) for k, gap in enumerate((900.0, 60.0, 600.0))] + [Ep(3, 0.0, ["noop"])]
    return [Ep(k, 60.0, ["start", "warm", "warm", "warm"]) for k in range(12 if arm == "E3" else 10)]


def arm_models(arm):
    return ["schnell"] if arm == "E1" else list(MODELS)


class PrestageProjectionTest(unittest.TestCase):
    """[AD15] While bill_initializing is true, each E1-E4 run's worst case gains
    prestage_s x workers_max x margin seconds at the worst rate."""

    def test_the_pre_stage_term_adds_prestage_s_x_workers_max_x_margin(self):
        e1 = arm_schedule("E1")
        plain = cm.projected_run(e1, SCHNELL, 5, LIST_A40, 1.1, 5)
        staged = cm.projected_run(e1, SCHNELL, 5, LIST_A40, 1.1, 5, prestage_s=900.0)
        self.assertAlmostEqual(staged.seconds - plain.seconds, 900.0 * 1 * 1.1)
        self.assertEqual((staged.prestage_s, plain.prestage_s), (900.0, 0.0))
        self.assertEqual((staged.episode_s, staged.jobs, staged.episodes), (plain.episode_s, plain.jobs, plain.episodes))
        self.assertAlmostEqual(staged.usd, staged.seconds * LIST_A40)
        self.assertIn("+ prestage_s x workers_max x margin = 900 s x 1 x 1.1 = 990.00 s", staged.formula)
        self.assertTrue(staged.formula.startswith(plain.formula.rsplit(" at ", 1)[0]))
        self.assertTrue(staged.formula.endswith(f"total {staged.seconds:.2f} s at $0.00034/s"))
        self.assertNotIn("prestage", plain.formula)  # without the term the formula is v0.4's
        two = cm.projected_run(e1, SCHNELL, 5, LIST_A40, 1.1, 5, prestage_s=900.0, workers_max=2)
        self.assertAlmostEqual(two.seconds - plain.seconds, 900.0 * 2 * 1.1)  # one pre-staging row per worker
        self.assertEqual(two.prestage_s, 1800.0)
        self.assertEqual(cm.projected_run(e1, SCHNELL, 5, LIST_A40, 1.1, 5, prestage_s=0.0), plain)  # bill_initializing false

    def test_protocol_4_projected_worst_cases_with_the_pre_stage_term(self):
        def arm_usd(arm, rate):
            return math.fsum(cm.projected_run(arm_schedule(arm), MODELS[m], 5, rate, 1.1, 5, prestage_s=900.0).usd
                             for m in arm_models(arm))

        figures = {"E1": 0.64, "E2": 8.77, "E3": 10.25, "E4": 13.67}  # PROTOCOL 4, pre-stage terms included
        for arm, rate in ARM_RATES:
            with self.subTest(arm=arm):
                usd = arm_usd(arm, rate)
                self.assertEqual(round(usd, 2), figures[arm])
                reserve = len(arm_models(arm)) * DRAIN_RESERVE_S * rate
                self.assertLess(usd + reserve, constants.ARM_CAPS_USD[arm])  # each arm fits its ceiling [AD15]
        self.assertEqual((round(900.0 * 1.1 * LIST_A40, 2), round(900.0 * 1.1 * LIST_L40S, 2)), (0.34, 0.52))

    def test_the_expected_total_has_no_pre_stage_term(self):
        total = math.fsum(cm.expected_run(arm_schedule(arm), MODELS[m], 5, rate, 1.0, 5).usd
                          for arm, rate in ARM_RATES for m in arm_models(arm))
        self.assertAlmostEqual(total, 12.0, delta=0.05)  # PROTOCOL 4: about $12 (E0 expects no charge)
        with self.assertRaises(TypeError):
            cm.expected_run(arm_schedule("E1"), SCHNELL, 5, LIST_A40, 1.0, 5, prestage_s=900.0)

    def test_the_pre_stage_arguments_are_checked(self):
        e1 = arm_schedule("E1")
        bad = ({"prestage_s": -1.0}, {"prestage_s": math.nan}, {"prestage_s": True}, {"prestage_s": "900"},
               {"workers_max": 0}, {"workers_max": -1}, {"workers_max": True}, {"workers_max": 1.0}, {"workers_max": "1"})
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                cm.projected_run(e1, SCHNELL, 5, LIST_A40, 1.1, 5, **kw)
        with self.assertRaises(TypeError):  # keyword-only: a positional number could be taken for another bound
            cm.projected_run(e1, SCHNELL, 5, LIST_A40, 1.1, 5, 900.0)


class HoldProjectionTest(unittest.TestCase):
    """[ST1] E0's hold: hold_s x workers_max x margin at the worst rate, no jobs, no episodes."""

    def test_e0s_hold_is_hold_s_x_workers_max_x_margin(self):
        hold = cm.projected_hold(900.0, LIST_A40, 1.1)
        self.assertAlmostEqual(hold.seconds, 990.0)
        self.assertAlmostEqual(hold.usd, 990.0 * LIST_A40)
        self.assertEqual(round(hold.usd, 2), 0.34)  # PROTOCOL 4: E0 about $0.34 per run
        self.assertEqual((hold.jobs, hold.episodes, hold.episode_s, hold.margin, hold.prestage_s, hold.usd_per_s),
                         (0, 0, (), 1.1, 0.0, LIST_A40))
        self.assertEqual(hold.formula, "hold: hold_s x workers_max x margin = 900 s x 1 x 1.1 = 990.00 s at $0.00034/s")
        self.assertAlmostEqual(cm.projected_hold(900.0, LIST_A40, 1.1, workers_max=2).seconds, 1980.0)
        self.assertLess(hold.usd + DRAIN_RESERVE_S * LIST_A40, constants.ARM_CAPS_USD[constants.CALIBRATION_ARM])

    def test_the_hold_arguments_are_checked(self):
        good = {"hold_s": 900.0, "worst_rate": LIST_A40, "margin": 1.1}
        changes = ({"hold_s": 0.0}, {"hold_s": -1.0}, {"hold_s": None}, {"hold_s": True}, {"hold_s": math.inf},
                   {"worst_rate": 0.0}, {"margin": 0.9}, {"workers_max": 0}, {"workers_max": True})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                cm.projected_hold(**{**good, **change})
        with self.assertRaises(ValueError):  # a hold has no episodes: projected_run refuses an empty schedule
            cm.projected_run([], SCHNELL, 5, LIST_A40, 1.1, 5, prestage_s=900.0)
        with self.assertRaises(ValueError):  # and so does expected_run, which plan never calls for a hold
            cm.expected_run([], SCHNELL, 5, LIST_A40, 1.0, 5)


class PullStartTest(unittest.TestCase):
    """PROTOCOL 3.7 [AD6]: a COLD_PULL session is also scored with its pull billed."""

    def session(self, first, *, delay_s=35.0, in_worker=20.0):
        jobs = chain(1, T0, [14.0, 14.0], [1.0], delay_s=delay_s, in_worker=in_worker)
        return cm.sessions(jobs, [first, label(2, "WARM")], 5, gpus={"worker-aaaa": "NVIDIA A40"})[0]

    def test_pull_s_is_the_initialising_time_of_a_cold_pull_first_job(self):
        self.assertEqual(cm.label_pull_s(label(1, "COLD_PULL", initializing=42.5)), 42.5)
        self.assertEqual(cm.label_pull_s(label(1, "COLD_CACHED", initializing=42.5)), 0.0)
        self.assertEqual(cm.label_pull_s(None), 0.0)
        missing = (label(1, "COLD_PULL", evidence={}), label(1, "COLD_PULL", initializing=-1.0),
                   label(1, "COLD_PULL", evidence={"waits": {**waits(initializing=5.0), "window": None}}))
        for bad in missing:
            with self.subTest(label=bad):
                self.assertIsNone(cm.label_pull_s(bad))

        class Label(enum.Enum):
            COLD_PULL = "COLD_PULL"

        self.assertEqual(cm.label_pull_s({"label": Label.COLD_PULL, "evidence": {"waits": waits(initializing=7.0)}}), 7.0)

    def test_billed_start_b_pull_adds_the_pull_to_s_b(self):
        pulled = self.session(label(1, "COLD_PULL", initializing=42.5))
        self.assertEqual(pulled.pull_s, 42.5)
        self.assertAlmostEqual(cm.billed_start_b(pulled, (2.0, 1.0)), 22.0)
        self.assertAlmostEqual(cm.billed_start_b_pull(pulled, (2.0, 1.0)), 64.5)
        cached = self.session(label(1, "COLD_CACHED", initializing=42.5))
        self.assertEqual((cached.pull_s, cm.billed_start_b_pull(cached, 2.0)), (0.0, cm.billed_start_b(cached, 2.0)))
        unknown = self.session(label(1, "COLD_PULL", evidence={}))
        self.assertIsNone(unknown.pull_s)
        self.assertIsNone(cm.billed_start_b_pull(unknown, 2.0))  # never guessed
        no_proc = dataclasses.replace(pulled, jobs=(dataclasses.replace(pulled.jobs[0], proc_start_wall=None),)
                                      + pulled.jobs[1:])
        self.assertIsNone(cm.billed_start_b_pull(no_proc, 2.0))

    def test_price_sessions_scores_the_pull_billed_definition(self):
        self.assertEqual((cm.START_B_PULL, cm.START_DEFINITIONS), ("b_pull", ("a", "b")))  # not pre-registered
        self.assertEqual(cm.PRICE_DEFINITIONS, ("a", "b", "b_pull"))
        pulled = self.session(label(1, "COLD_PULL", initializing=42.5))
        b, pull = (cm.price_sessions([pulled], RATES, None, d, (2.0, 1.0))[0] for d in ("b", "b_pull"))
        self.assertEqual((pull.start_def, pull.c_s, pull.pull_s), ("b_pull", 2.0, 42.5))
        self.assertAlmostEqual(pull.start_s - b.start_s, 42.5)
        self.assertAlmostEqual(pull.billed_s_raw - b.billed_s_raw, 42.5)
        self.assertEqual(pull.interval[0], b.interval[0] - 42.5)  # the pull bills before the process start
        unknown = cm.price_sessions([self.session(label(1, "COLD_PULL", evidence={}))], RATES, None, "b_pull", 2.0)[0]
        self.assertEqual((unknown.usd, unknown.start_s), (None, None))
        self.assertIn("initialising time", unknown.note)
        with self.assertRaises(ValueError):
            cm.price_sessions([pulled], RATES, None, "c")


def iso(t):
    """A whole-second epoch time as RunPod's RFC 3339 startedAt."""
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wrow(status, *, ct=None, worker="worker-aaaa"):
    """A worker row as driver.WORKER_FIELDS keeps it. ct gives it a container clock
    (startedAt + uptimeSeconds = ct, the container 100 s old)."""
    return {"id": worker, "status": status, "gpuTypeId": "NVIDIA A40", "dataCenterId": "DC-PLACEHOLDER",
            "startedAt": None if ct is None else iso(ct - 100.0), "uptimeSeconds": None if ct is None else 100.0,
            "isStale": False, "version": 1}


def wpoll(t, *rows, phase=constants.POLL_PHASE_DRAIN, http=200, unreliable=False):
    """A workers event (ARCHITECTURE "Events"), answered at t_recv = t."""
    return {"type": "workers", "run_id": "run-d", "t_wall": t + 0.25, "t_recv": t, "endpoint_id": ENDPOINT,
            "http_status": http, "summary": {}, "workers": list(rows) if http == 200 else None, "phase": phase,
            "status_unreliable": unreliable, "n_running": None}


class DrainExtensionTest(unittest.TestCase):
    """PROTOCOL 3.7 [M10, AD5, AD37, AD54]: the endpoint's last session is extended only on evidence
    that its serving worker ran past its due stop, seen by a usable teardown drain poll. Its last job
    ends at E = T0 + 14 s, the idle timeout is 5 s, so the due stop is T0 + 24 s."""

    E = T0 + 14.0

    def events(self, *polls, deleted=None, lag=None, workers_max=None, extra=()):
        start = run_start("run-d", {"NVIDIA A40": A40}, arm="E3")
        if lag is not None:
            start["rule_constants"] = {"uptime_lag_s": lag}
        if workers_max is not None:
            start["workers_max"] = workers_max
        events = [
            start,
            {"type": "endpoint_created", "run_id": "run-d", "t_wall": T0 - 200, "endpoint_id": ENDPOINT,
             "name": "s2zb-e3-schnell-202612100830-abcdef", "resolved_by": "201"},
            {"type": "endpoint_verified", "run_id": "run-d", "t_wall": T0 - 190, "endpoint_id": ENDPOINT, "ok": True,
             "problems": [], "workers": {"min": 0, "max": 1, "idleTimeout": 5}},
            done(1, T0, 14.0, delay_s=35.0, proc_start=T0 - 20.0, run_id="run-d"),
            *polls,
        ]
        if deleted is not None:
            events.append(self.deletion(deleted))
        return events + list(extra)

    @staticmethod
    def deletion(wall):
        return {"type": "endpoint_deleted", "run_id": "run-d", "t_wall": wall + 0.5, "endpoint_id": ENDPOINT,
                "deleted_wall": wall, "proof": "delete_404_relist"}

    def extension(self, *polls, **kw):
        events = self.events(*polls, **kw)
        (session,) = cm.sessions_from_events(events, labels_for([e for e in events if e["type"] == "job_done"]))
        return session.drain_extension_s, session.tail_end_wall

    def test_a_running_drain_poll_extends_the_tail_to_the_midpoint_with_the_next_poll(self):
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING")), wpoll(T0 + 105, wrow("IDLE"))),
                         (83.5, T0 + 102.5))  # (100 + 105) / 2 - (14 + 5)
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("UNHEALTHY")), wpoll(T0 + 105)), (83.5, T0 + 102.5))

    def test_a_fresh_clock_gives_the_midpoint_and_a_frozen_clock_its_own_time(self):
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING", ct=T0 + 95)), wpoll(T0 + 105)),
                         (83.5, T0 + 102.5))
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING", ct=T0 + 50)), wpoll(T0 + 105)),
                         (31.0, T0 + 50.0))  # 50 s old > UPTIME_LAG_S: ct is the clock's last refresh [AD5]
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("IDLE", ct=T0 + 90)), wpoll(T0 + 105)),
                         (83.5, T0 + 102.5))  # a fresh clock past the due stop qualifies whatever the status

    def test_a_clock_on_a_throttled_row_gives_its_own_time(self):
        # [AD37] A stopped worker stays listed THROTTLED with its frozen clock, which reads as fresh
        # for the lag: the midpoint would overshoot the stop, so ct itself is the end.
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("THROTTLED", ct=T0 + 90)), wpoll(T0 + 105)),
                         (71.0, T0 + 90.0))
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("THROTTLED", ct=T0 + 22)), wpoll(T0 + 105)), (0.0, None))
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("THROTTLED")), wpoll(T0 + 105)), (0.0, None))

    def test_a_clock_ahead_of_its_poll_neither_qualifies_nor_gives_an_end_ad160(self):
        # A resumed container's clock (startedAt reset, uptime not): THROTTLED with it, the session used
        # to grow by the container's age at the resume, 3,600 s here.
        ahead = T0 + 30 + 3600
        for status in ("THROTTLED", "IDLE", "INITIALIZING"):
            with self.subTest(status=status):
                self.assertEqual(self.extension(wpoll(T0 + 30, wrow(status, ct=ahead)), wpoll(T0 + 35)), (0.0, None))
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING", ct=ahead)), wpoll(T0 + 105)),
                         (83.5, T0 + 102.5))  # its status still shows it running: the midpoint

    def test_possibly_billing_alone_does_not_extend(self):
        # Each row is possibly billing at T0 + 30 (up, or a status outside the known set), yet none
        # shows the worker running past its due stop (T0 + 24).
        cases = {
            "a fresh clock at the due stop": wrow("IDLE", ct=self.E + 10.0),
            "a fresh clock inside the clock slack": wrow("IDLE", ct=self.E + 6.0),
            "an up INITIALIZING row": wrow("INITIALIZING", ct=self.E + 8.0),
            "an up THROTTLED row": wrow("THROTTLED", ct=self.E + 8.0),
            "an unknown status without a clock": wrow("SUSPENDED"),
            "IDLE without a clock": wrow("IDLE"),
            "another worker RUNNING": wrow("RUNNING", worker="worker-bbbb"),
        }
        for case, row in cases.items():
            with self.subTest(case=case):
                self.assertEqual(self.extension(wpoll(T0 + 30, row), wpoll(T0 + 35)), (0.0, None))

    def test_only_usable_drain_polls_qualify(self):
        two_running = wpoll(T0 + 100, wrow("RUNNING"), wrow("RUNNING", worker="worker-bbbb"))
        cases = {
            "a run-phase poll": wpoll(T0 + 100, wrow("RUNNING"), phase=constants.POLL_PHASE_RUN),
            "a poll without a phase": {**wpoll(T0 + 100, wrow("RUNNING")), "phase": None},
            "a poll flagged status-unreliable": wpoll(T0 + 100, wrow("RUNNING"), unreliable=True),
            "more RUNNING rows than workers.max": two_running,
            "a throttled poll": wpoll(T0 + 100, http=429),
            "a 404 poll": wpoll(T0 + 100, http=404),
            "a 200 without a workers list": {**wpoll(T0 + 100, wrow("RUNNING")), "workers": None},
        }
        for case, poll in cases.items():
            with self.subTest(case=case):
                self.assertEqual(self.extension(poll, wpoll(T0 + 105)), (0.0, None))
        # The run's own workers.max (run_start.workers_max) decides status-unreliable.
        self.assertEqual(self.extension(two_running, wpoll(T0 + 105), workers_max=2), (83.5, T0 + 102.5))

    def test_the_next_poll_is_any_workers_event_else_the_confirmed_deletion(self):
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING")), wpoll(T0 + 104, http=429)), (83.0, T0 + 102.0))
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING")), wpoll(T0 + 103, phase="run"))[1], T0 + 101.5)
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING")), deleted=T0 + 110.0), (86.0, T0 + 105.0))
        self.assertEqual(self.extension(wpoll(T0 + 100, wrow("RUNNING"))), (0.0, None))  # no next poll, no deletion

    def test_the_latest_end_wins_and_must_pass_the_idle_timeout(self):
        both = self.extension(wpoll(T0 + 100, wrow("THROTTLED", ct=T0 + 90)), wpoll(T0 + 105, wrow("RUNNING")),
                              wpoll(T0 + 110))
        self.assertEqual(both, (88.5, T0 + 107.5))  # max(T0 + 90, (105 + 110) / 2)
        self.assertEqual(self.extension(wpoll(T0 + 15, wrow("RUNNING")), wpoll(T0 + 17)), (0.0, None))  # T0+16 <= T0+19

    def test_the_runs_own_uptime_lag_decides_fresh_or_frozen(self):
        polls = (wpoll(T0 + 100, wrow("RUNNING", ct=T0 + 50)), wpoll(T0 + 105))
        self.assertEqual(self.extension(*polls), (31.0, T0 + 50.0))  # 50 s > UPTIME_LAG_S (45 s): frozen
        self.assertEqual(self.extension(*polls, lag=60.0), (83.5, T0 + 102.5))  # run_start.rule_constants: fresh
        self.assertEqual(self.extension(*polls, lag="60"), (31.0, T0 + 50.0))  # malformed: UPTIME_LAG_S

    def test_the_poll_time_is_t_recv_else_t_wall(self):
        first, second = wpoll(T0 + 100, wrow("RUNNING")), wpoll(T0 + 105)
        first["t_wall"], second["t_wall"] = T0 + 200, T0 + 300
        self.assertEqual(self.extension(first, second), (83.5, T0 + 102.5))
        no_recv = {k: v for k, v in wpoll(T0 + 100, wrow("RUNNING")).items() if k != "t_recv"}  # t_wall T0 + 100.25
        self.assertEqual(self.extension(no_recv, wpoll(T0 + 105)), (83.625, T0 + 102.625))

    def test_only_the_last_session_is_extended_and_the_extension_is_billed_like_the_idle_tail(self):
        second = done(2, T0 + 1200.0, 14.0, served=1, delay_s=3.0, proc_start=T0 - 20.0, run_id="run-d")
        events = self.events(wpoll(T0 + 1300, wrow("RUNNING")), wpoll(T0 + 1305), extra=[second])
        jobs = [e for e in events if e["type"] == "job_done"]
        first, last = cm.sessions_from_events(events, labels_for(jobs, starts={2: "RESUMED"}))
        self.assertEqual((first.drain_extension_s, first.tail_end_wall), (0.0, None))
        self.assertEqual((last.drain_extension_s, last.tail_end_wall), (83.5, T0 + 1302.5))
        rates = cm.rates_from_events(events)
        cost = cm.price_sessions([last], rates, None, "b", (1.0, 0.5))[0]
        self.assertEqual((cost.drain_extension_s, cost.tail_end_wall), (83.5, T0 + 1302.5))
        self.assertAlmostEqual(cost.billed_s_raw, 0.5 + 14.0 + 5.0 + 83.5)  # resumed start, run, idle, extension
        self.assertEqual((cost.billed_s, cost.interval[1]), (103, T0 + 1302.5))
        longer_idle = cm.price_sessions([last], rates, 10, "b", (1.0, 0.5))[0]
        self.assertEqual((longer_idle.drain_extension_s, longer_idle.interval[1]), (78.5, T0 + 1302.5))
        past_the_tail = cm.price_sessions([last], rates, 100, "b", (1.0, 0.5))[0]
        self.assertEqual((past_the_tail.drain_extension_s, past_the_tail.tail_end_wall), (0.0, None))
        self.assertEqual(cm.price_sessions([last], rates, None, "a")[0].drain_extension_s, 83.5)  # both definitions
        json.dumps(dataclasses.asdict(cost))  # plain data

    def test_events_after_recovery_start_are_not_read_except_the_confirmed_deletion(self):
        # The run's process died after one drain poll; teardown --run polled and deleted later.
        marker = {"type": "recovery_start", "run_id": "run-d", "t_wall": T0 + 5000.0, "command": "teardown"}
        deletion = self.deletion(T0 + 5020.0)
        events = self.events(wpoll(T0 + 100, wrow("RUNNING")),
                             extra=[marker, wpoll(T0 + 5010, wrow("RUNNING")), wpoll(T0 + 5015), deletion])
        labels = labels_for([e for e in events if e["type"] == "job_done"])
        (session,) = cm.sessions_from_events(events, labels)
        self.assertEqual((session.drain_extension_s, session.tail_end_wall), (2541.0, T0 + 2560.0))  # (100 + 5020) / 2
        cut = jsonl.before_marker(events) + [deletion]  # what the driver passes gives the same sessions
        self.assertEqual(cm.sessions_from_events(cut, labels), [session])

    def test_drain_extension_is_a_pure_function_of_the_events(self):
        events = self.events(wpoll(T0 + 100, wrow("RUNNING")), wpoll(T0 + 105))
        jobs = [e for e in events if e["type"] == "job_done"]
        (session,) = cm.sessions(jobs, labels_for(jobs), 5, endpoint_id=ENDPOINT)
        self.assertEqual(cm.drain_extension(session, events), (83.5, T0 + 102.5))
        self.assertEqual(cm.drain_extension(session, iter(events)), (83.5, T0 + 102.5))
        elsewhere = [{**e, "endpoint_id": "bench-endpoint-other"} if e["type"] == "workers" else e for e in events]
        self.assertEqual(cm.drain_extension(session, elsewhere), (0.0, None))  # another endpoint's polls
        nobody = dataclasses.replace(session, worker_id=None,
                                     jobs=(dataclasses.replace(session.jobs[0], worker_id=None, pod_id=None),))
        self.assertEqual(cm.drain_extension(nobody, events), (0.0, None))  # no serving worker to look for

    def test_a_session_keeps_its_extension_and_tail_together(self):
        jobs = chain(1, T0, [14.0], [])
        session = cm.sessions(jobs, labels_for(jobs), 5)[0]
        for bad in ({"drain_extension_s": 5.0}, {"tail_end_wall": T0 + 30.0},
                    {"drain_extension_s": -1.0, "tail_end_wall": T0}, {"drain_extension_s": math.nan, "tail_end_wall": T0}):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                dataclasses.replace(session, **bad)
        extended = dataclasses.replace(session, drain_extension_s=11.0, tail_end_wall=T0 + 30.0)
        self.assertAlmostEqual(cm.price_sessions([extended], RATES, None, "b")[0].billed_s_raw, 20.0 + 14.0 + 5.0 + 11.0)


def relabelled(value, names):
    """Plain data (asdict output: dicts, lists, tuples) with every id in `names` replaced in strings."""
    if isinstance(value, dict):
        return {relabelled(k, names): relabelled(v, names) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(relabelled(v, names) for v in value)
    if isinstance(value, str):
        for raw, pseudonym in names.items():
            value = value.replace(raw, pseudonym)
        return value
    return value


class UnhealthyWallsTest(unittest.TestCase):
    """[AD142] sessions_from_events gives each session its first submit and the times of the run's
    usable polls, drain polls included, that list one of its serving workers UNHEALTHY; reconcile
    decides which bucket group they mark."""

    def test_unhealthy_polls_of_the_serving_worker_are_kept_with_the_first_submit(self):
        events = DrainExtensionTest().events(
            wpoll(T0 - 30, wrow("UNHEALTHY"), phase="run"),  # before the submit: kept, reconcile places it
            wpoll(T0 + 40, wrow("UNHEALTHY"), wrow("UNHEALTHY", worker="worker-other"), phase="run"),
            wpoll(T0 + 45, wrow("UNHEALTHY"), phase="run", http=503),  # a failed poll
            wpoll(T0 + 50, wrow("UNHEALTHY"), wrow("RUNNING", worker="w2"), wrow("RUNNING", worker="w3"), phase="run"),
            wpoll(T0 + 60, wrow("UNHEALTHY"), phase="run", unreliable=True),  # status-unreliable by its flag
            wpoll(T0 + 100, wrow("UNHEALTHY")),  # a teardown drain poll
            wpoll(T0 + 105, wrow("IDLE")),
            extra=[{"type": "submit", "run_id": "run-d", "t_wall": T0 - 34.5, "job_seq": 1, "job_id": "job-001",
                    "submit_wall": T0 - 35.0}])
        (session,) = cm.sessions_from_events(events, labels_for([e for e in events if e["type"] == "job_done"]))
        self.assertEqual((session.unhealthy_walls, session.first_submit_wall), ((T0 - 30, T0 + 40, T0 + 100), T0 - 35.0))
        cost = cm.price_sessions([session], {"NVIDIA A40": A40}, None, "b", 2.0)[0]
        self.assertEqual((cost.unhealthy_walls, cost.first_submit_wall), (session.unhealthy_walls, T0 - 35.0))
        self.assertFalse(cost.crash_restart)  # the labels show none: reconcile decides from the walls
        (bare,) = cm.sessions_from_events(DrainExtensionTest().events(),
                                          labels_for([done(1, T0, 14.0, delay_s=35.0, proc_start=T0 - 20.0)]))
        self.assertEqual((bare.unhealthy_walls, bare.first_submit_wall), ((), None))


class PseudonymTest(unittest.TestCase):
    """[AD95] The public export reproduces numbers.json exactly, list order included, with endpoint,
    worker and job ids replaced by pseudonyms. costmodel builds no list across endpoints: every list
    it returns belongs to one run (sessions and their jobs in job order, costs in the sessions' order)
    and no note names an id, so the pseudonyms change nothing in its output but the ids."""

    NAMES = {ENDPOINT: "pseudo-ep-01", "worker-aaaa": "pseudo-wk-01", "job-001": "pseudo-job-01",
             "job-002": "pseudo-job-02"}

    def events(self):
        return [
            run_start("run-d", {"NVIDIA A40": A40}, arm="E3"),
            {"type": "endpoint_created", "run_id": "run-d", "t_wall": T0 - 200, "endpoint_id": ENDPOINT,
             "name": "s2zb-e3-schnell-202612100830-abcdef", "resolved_by": "201"},
            {"type": "endpoint_verified", "run_id": "run-d", "t_wall": T0 - 190, "endpoint_id": ENDPOINT, "ok": True,
             "problems": [], "workers": {"min": 0, "max": 1, "idleTimeout": 5}},
            wpoll(T0 - 10, wrow("RUNNING"), phase=constants.POLL_PHASE_RUN),
            done(1, T0, 14.0, delay_s=35.0, proc_start=T0 - 20.0, run_id="run-d"),
            done(2, T0 + 1200.0, 14.0, served=1, delay_s=3.0, proc_start=T0 - 20.0, run_id="run-d"),
            wpoll(T0 + 1300, wrow("RUNNING")), wpoll(T0 + 1305),
            {"type": "endpoint_deleted", "run_id": "run-d", "t_wall": T0 + 1400.5, "endpoint_id": ENDPOINT,
             "deleted_wall": T0 + 1400.0, "proof": "delete_404_relist"},
        ]

    def test_pseudonymised_ids_change_nothing_but_the_ids(self):
        events = self.events()
        labels = labels_for([e for e in events if e["type"] == "job_done"], starts={2: "RESUMED"}, pre_start=10.0)
        private = cm.sessions_from_events(events, labels)
        public = cm.sessions_from_events(relabelled(events, self.NAMES), relabelled(labels, self.NAMES))
        self.assertEqual([(s.session_id, s.start_kind) for s in private], [("run-d#1", cm.NEW_PROCESS),
                                                                         ("run-d#2", cm.RESUMED)])
        self.assertEqual(private[-1].drain_extension_s, 83.5)  # the drain poll matched the (renamed) worker
        self.assertEqual([relabelled(dataclasses.asdict(s), self.NAMES) for s in private],
                         [dataclasses.asdict(s) for s in public])
        rates = cm.rates_from_events(events)
        for start_def in cm.PRICE_DEFINITIONS:
            with self.subTest(start_def=start_def):
                costs = [dataclasses.asdict(c) for c in cm.price_sessions(private, rates, None, start_def, (1.0, 0.5))]
                self.assertEqual(relabelled(costs, self.NAMES),
                                 [dataclasses.asdict(c) for c in cm.price_sessions(public, rates, None, start_def, (1.0, 0.5))])
        self.assertEqual(cm.gpu_map(relabelled(events, self.NAMES)), {"pseudo-wk-01": "NVIDIA A40"})


class ImportTest(unittest.TestCase):
    def test_costmodel_imports_only_the_standard_library_and_harness_modules(self):
        # ARCHITECTURE principle 5: the process that holds keys imports costmodel.
        tree = ast.parse(pathlib.Path(cm.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                with self.subTest(module=name):
                    self.assertTrue(top in sys.stdlib_module_names or top in ("__future__", "s2zbench"))


if __name__ == "__main__":
    unittest.main()

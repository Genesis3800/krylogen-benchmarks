"""Tests for s2zbench.guards (ARCHITECTURE v0.5). No network, no Keychain: every id, name and hash
below is a placeholder.

The classes are grouped by decision id: the state file and Guard methods [T4, T4.5, T6, AD24,
AD45, AD50, AD71, AD100 (RunState.teardown_proven)], durable writes [C1x], the account guard
[T4.3], active runs [L1], the ledger [L2, L5-L8, L11, L12, AD1, AD17, AD18, AD42-AD44, AD49, AD57,
AD58, AD60, AD66, AD101], bills [L6, L7], and the SpendGuard [S1-S7, S10, S6, AD7-AD10, AD13,
AD16, AD35, AD39, AD41, AD101]. v0.4 behaviours that v0.5 keeps are tested in the classes that kept
the v0.4 names; the AD101 tests pin behaviour that addendum 4 confirmed unchanged.
"""

import fcntl
import json
import math
import os
import pickle
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from s2zbench import constants, guards, jsonl, workerstate
from s2zbench.clock import FakeClock, utc_iso
from s2zbench.guards import (
    AccountReport,
    BillAmounts,
    BillFloor,
    CreditRecord,
    Guard,
    JobFacts,
    Ledger,
    NotAllowed,
    ProductionTouch,
    RunState,
    SpendGuard,
    SpendStop,
    account_guard,
    active_runs,
    bill_below_floor,
    bill_floor,
    bill_settled,
    hour_bucket_alarm,
    job_credit,
    quota_check,
    spend_rate_check,
)

REPO = Path(__file__).resolve().parents[1]
PROD_A = "prod-endpoint-aaaa"
PROD_B = "prod-endpoint-bbbb"
PROD_C = "prod-endpoint-cccc"  # the second account's
PRODUCTION = {PROD_A, PROD_B, PROD_C}  # the merged deny-list of both accounts
BENCH_ID = "bench-endpoint-0001"
BENCH_ID_2 = "bench-endpoint-0002"
BENCH_NAME = "s2zb-e1-schnell-202612101200-a1b2c3"
BENCH_NAME_2 = "s2zb-e2-krea-202612111200-d4e5f6"
PROD_LIKE_NAME = "prod-like-name"
RUN_ID = "e1-schnell-20261210T120000Z"
ALL_OPS = ("create", "account_read", "endpoint_read", "endpoint_write", "job")
TOKEN = "0123456789ab"
RATE = 0.0005  # placeholder worst-case USD per second
RATE8 = 0.125  # exactly representable, so boundary cases compare exactly
A40 = "NVIDIA A40"
A6000 = "NVIDIA RTX A6000"
HOUR = 3600.0
T0 = 1_765_360_800.0  # FakeClock's start, an hour boundary
HASH_A = "a" * 64  # placeholder identity hashes
HASH_B = "b" * 64
COMMIT_A = "1" * 40
COMMIT_B = "2" * 40
PROTO_A = "3" * 64
PROTO_B = "4" * 64
IDENTIFIERS = (
    PROD_A, PROD_B, PROD_C, BENCH_ID, BENCH_ID_2, PROD_LIKE_NAME, "other-endpoint-1", "someone-elses-endpoint",
)
SPEND_FIELDS = (
    "observed_usd", "job_usd", "worker_usd", "open_usd", "rounding_usd", "cap_usd", "basis", "exposure_usd",
    "credit_s", "pending_credit_s", "drain_reserve_usd", "reserve_left_usd", "steady_idle_usd", "unknown_fate",
    "polls", "failed_polls", "unreliable_polls", "over_max_polls",
)


def make_state(**overrides) -> RunState:
    fields = {"run_id": RUN_ID, "arm": "E1", "model": "schnell", "account_label": "acct-one"}
    fields.update(overrides)
    return RunState(**fields)


def accept(body):
    return None


class Recorder:
    """A body validator that accepts everything and remembers what it saw."""

    def __init__(self) -> None:
        self.bodies: list = []

    def __call__(self, body):
        self.bodies.append(body)


def inventory(*rows):
    """Endpoint rows as api.list_endpoints returns them."""
    return [
        {"id": endpoint_id, "name": name, "workers": {"min": 0, "max": max_workers}}
        for endpoint_id, name, max_workers in rows
    ]


def private_object(**accounts):
    """A stand-in with config.Private's shape: accounts[label].production_endpoint_ids."""
    return SimpleNamespace(
        accounts={label: SimpleNamespace(production_endpoint_ids=tuple(ids)) for label, ids in accounts.items()}
    )


def bucket(start, gpu, endpoint_id=BENCH_ID, total=None):
    """A raw /v2/billing/serverless hour record (the eight documented amount keys)."""
    return {
        "startTime": utc_iso(start),
        "endTime": utc_iso(start + HOUR),
        "serverlessId": endpoint_id,
        "totalAmount": gpu if total is None else total,
        "gpuAmount": gpu,
        "cpuAmount": 0.0,
        "diskAmount": 0.0 if total is None else total - gpu,
        "feeAmount": 0.0,
    }


def make_spend(cap=1000.0, *, rate=RATE8, idle=5.0, workers_max=1, allowed=(A40,), clock=None, **kwargs) -> SpendGuard:
    return SpendGuard(
        cap, rate, allowed_types=allowed, workers_max=workers_max, idle_timeout_s=idle,
        clock=clock if clock is not None else FakeClock(), **kwargs,
    )


def wrow(worker_id="w-1", status="IDLE", ct=None, *, gpu=A40, started_only=False):
    """A worker row as driver.WORKER_FIELDS projects it. With ct, the row has container time ct
    (startedAt = ct - 100 s, uptimeSeconds = 100); started_only keeps startedAt without uptime, which
    is no container clock (PROTOCOL 3.2)."""
    row = {"id": worker_id, "status": status, "gpuTypeId": gpu, "dataCenterId": "dc-placeholder",
           "startedAt": None, "uptimeSeconds": None, "isStale": False, "version": 1}
    if ct is not None:
        row["startedAt"] = utc_iso(ct - 100.0)
        row["uptimeSeconds"] = None if started_only else 100.0
    return row


def running(gpu=A40, status="RUNNING", worker_id="worker-xyz-001"):
    return {"id": worker_id, "status": status, "gpuTypeId": gpu}


class Driven:
    """A SpendGuard driven as the driver does: advance the clock, then add the poll at its time."""

    def __init__(self, **kwargs):
        self.clock = FakeClock()
        self.spend = make_spend(clock=self.clock, **kwargs)

    @property
    def t(self) -> float:
        return self.clock.time()

    def poll(self, rows, step=5.0, phase=constants.POLL_PHASE_RUN):
        self.clock.advance(step)
        return self.spend.add_worker_poll(rows, step, t_poll=self.clock.time(), phase=phase)

    def polls(self, rows, n, step=5.0):
        for _ in range(n):
            self.poll(rows, step)

    def open(self, t_ans_offset=0.0, job_id="job-1"):
        self.spend.open_job(self.t, t_ans=self.t + t_ans_offset, job_id=job_id)


class GuardTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = guards.state_path(self.dir, RUN_ID)
        self.state = make_state()
        self.creates, self.patches = Recorder(), Recorder()
        self.guard = self.make_guard()

    def make_guard(self, state=None, path=None, **validators) -> Guard:
        return Guard(
            PRODUCTION,
            self.state if state is None else state,
            self.path if path is None else path,
            create_validator=validators.get("create_validator", self.creates),
            patch_validator=validators.get("patch_validator", self.patches),
        )

    def adopt(self, endpoint_id=BENCH_ID, name=BENCH_NAME, wall=1.0) -> str:
        self.guard.record_pending_create(name, wall)
        return self.guard.allow({"id": endpoint_id, "name": name}, name, wall + 0.5)

    def delete(self, endpoint_id=BENCH_ID, wall=10.0) -> None:
        """The proof path of teardown T4-T5: a DELETE sent, then a 404 and a complete list."""
        self.guard.record_delete_sent(endpoint_id, wall)
        self.guard.record_delete_answer(endpoint_id, wall, 204)
        self.guard.confirm_deleted(endpoint_id, deleted_wall=wall + 2.0, proof="delete_404_relist")

    def on_disk(self) -> RunState:
        return RunState.load(self.path)


# ---------------------------------------------------------------------------------------------
# Guard: request checks (v0.4, kept)


class CheckTests(GuardTestCase):
    def test_production_id_refused_for_every_op_including_reads(self):
        # Even a state tampered with in memory must not let a deny-listed id through.
        self.state.created.append({"endpoint_id": PROD_A, "name": "s2zb-tampered", "created_wall": 1.0})
        for op in ALL_OPS + ("not-an-op", None):
            for variant in (PROD_A, PROD_A.upper(), f" {PROD_A} ", PROD_C):
                with self.subTest(op=op, variant=variant), self.assertRaises(ProductionTouch):
                    self.guard.check(op, variant)

    def test_production_message_does_not_repeat_the_id(self):
        with self.assertRaises(ProductionTouch) as cm:
            self.guard.check("endpoint_read", PROD_B)
        self.assertNotIn(PROD_B, str(cm.exception))

    def test_create_needs_a_pending_create_and_names_no_id(self):
        with self.assertRaises(NotAllowed) as cm:
            self.guard.check("create")
        self.assertIn("record_pending_create", str(cm.exception))
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        self.guard.check("create")
        self.guard.check("create", None)
        with self.assertRaises(NotAllowed):
            self.guard.check("create", BENCH_ID)

    def test_account_read_needs_no_id(self):
        self.guard.check("account_read")
        self.guard.check("account_read", None)
        self.guard.check("account_read", "some-other-endpoint")  # e.g. a filter; deny-listed ids still refused

    def test_unknown_id_refused_for_endpoint_ops_without_repeating_it(self):
        for op in ("endpoint_read", "endpoint_write", "job"):
            with self.subTest(op=op), self.assertRaises(NotAllowed) as cm:
                self.guard.check(op, "stranger-endpoint")
            self.assertNotIn("stranger-endpoint", str(cm.exception))

    def test_endpoint_ops_need_an_id(self):
        for op in ("endpoint_read", "endpoint_write", "job"):
            with self.subTest(op=op), self.assertRaises(NotAllowed):
                self.guard.check(op)

    def test_unknown_op_refused(self):
        self.adopt()
        for op in ("delete", "ENDPOINT_WRITE", None, ["job"]):
            with self.subTest(op=op), self.assertRaises(NotAllowed):
                self.guard.check(op, BENCH_ID)

    def test_malformed_id_refused(self):
        self.adopt()
        for bad in (f"{BENCH_ID}/../x", "", "a b", 42, "x" * 129):
            for op in ("account_read", "endpoint_read", "endpoint_write", "job"):
                with self.subTest(bad=bad, op=op), self.assertRaises(NotAllowed):
                    self.guard.check(op, bad)

    def test_created_id_allowed(self):
        self.adopt()
        for op in ("endpoint_read", "endpoint_write", "job"):
            self.guard.check(op, BENCH_ID)
        with self.assertRaises(NotAllowed):  # exact match only for the allow-list
            self.guard.check("job", BENCH_ID.upper())

    def test_deleted_id_readable_but_not_writable(self):
        self.adopt()
        self.delete()
        self.guard.check("endpoint_read", BENCH_ID)  # bills and the 404 proof
        for op in ("endpoint_write", "job"):
            with self.subTest(op=op), self.assertRaises(NotAllowed):
                self.guard.check(op, BENCH_ID)

    def test_guard_reads_the_state_live(self):
        self.adopt()
        self.state.mark_deleted(BENCH_ID, deleted_wall=5.0, proof="delete_404_relist")
        with self.assertRaises(NotAllowed):
            self.guard.check("endpoint_write", BENCH_ID)


class CheckBodyTests(GuardTestCase):
    def test_create_body_must_carry_the_pending_name_then_goes_to_the_create_validator(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        body = {"name": BENCH_NAME, "workers": {"min": 0, "max": 1}}
        self.guard.check_body("create", body)
        self.assertEqual(self.creates.bodies, [body])
        for bad in ({"name": BENCH_NAME_2}, {"name": BENCH_NAME + " -fb"}, {}, [("name", BENCH_NAME)], None):
            with self.subTest(body=bad), self.assertRaises(NotAllowed):
                self.guard.check_body("create", bad)
        self.assertEqual(len(self.creates.bodies), 1)  # refused before the validator
        self.assertEqual(self.patches.bodies, [])

    def test_create_body_needs_a_pending_create(self):
        with self.assertRaises(NotAllowed):
            self.guard.check_body("create", {"name": BENCH_NAME})
        self.assertEqual(self.creates.bodies, [])

    def test_patch_body_goes_to_the_patch_validator(self):
        body = {"workers": {"min": 0, "max": 0, "idleTimeout": 5}}
        self.guard.check_body("endpoint_write", body)
        self.assertEqual(self.patches.bodies, [body])
        self.assertEqual(self.creates.bodies, [])

    def test_other_ops_send_no_body(self):
        for op in ("account_read", "endpoint_read", "job", "delete", None):
            with self.subTest(op=op), self.assertRaises(NotAllowed):
                self.guard.check_body(op, {"workers": {"min": 0, "max": 0}})
        self.assertEqual((self.creates.bodies, self.patches.bodies), ([], []))

    def test_validator_errors_propagate_unchanged(self):
        class BodyRejected(ValueError):
            pass

        def reject(body):
            raise BodyRejected("workers.min must be 0")

        guard = self.make_guard(create_validator=reject, patch_validator=reject)
        guard.record_pending_create(BENCH_NAME, 1.0)
        with self.assertRaises(BodyRejected):
            guard.check_body("create", {"name": BENCH_NAME, "workers": {"min": 2, "max": 5}})
        with self.assertRaises(BodyRejected):
            guard.check_body("endpoint_write", {"workers": {"min": 3}, "templateId": "tpl"})

    def test_a_validator_that_reports_problems_by_return_value_is_refused(self):
        guard = self.make_guard(
            create_validator=lambda body: ["workers.min must be 0"], patch_validator=lambda body: False
        )
        guard.record_pending_create(BENCH_NAME, 1.0)
        with self.assertRaises(NotAllowed):
            guard.check_body("create", {"name": BENCH_NAME})
        with self.assertRaises(NotAllowed):
            guard.check_body("endpoint_write", {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})


class PendingCreateTests(GuardTestCase):
    def test_record_pending_create_saves_before_returning(self):
        self.assertFalse(self.path.exists())
        self.guard.record_pending_create(BENCH_NAME, 1765361000.5)
        self.assertEqual(self.state.pending_create, {"name": BENCH_NAME, "t_wall": 1765361000.5})
        self.assertEqual(self.on_disk().pending_create, {"name": BENCH_NAME, "t_wall": 1765361000.5})

    def test_bench_name_rule(self):
        bad_names = ("prod-model-v2", "S2ZB-e1-schnell", "xs2zb-e1", "s2zb_e1", "", None, "s2zb-",
                     "s2zb-has space", BENCH_NAME + " -fb", "s2zb-line\nbreak", PROD_LIKE_NAME)
        for name in bad_names:
            with self.subTest(name=name), self.assertRaises(NotAllowed):
                self.guard.record_pending_create(name, 1.0)
        self.assertIsNone(self.state.pending_create)
        self.assertFalse(self.path.exists())

    def test_one_pending_create_at_a_time(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        for name in (BENCH_NAME, BENCH_NAME_2):
            with self.subTest(name=name), self.assertRaises(NotAllowed):
                self.guard.record_pending_create(name, 2.0)
        self.assertEqual(self.on_disk().pending_create, {"name": BENCH_NAME, "t_wall": 1.0})

    def test_refused_after_the_run_finished(self):
        self.guard.set_status("stopped")
        with self.assertRaises(NotAllowed):
            self.guard.record_pending_create(BENCH_NAME, 1.0)

    def test_refused_while_an_endpoint_of_the_run_is_alive(self):
        self.adopt()
        with self.assertRaises(NotAllowed):
            self.guard.record_pending_create(BENCH_NAME_2, 2.0)
        self.delete()
        with self.assertRaises(NotAllowed):  # a name this run already used
            self.guard.record_pending_create(BENCH_NAME, 3.0)
        self.guard.record_pending_create(BENCH_NAME_2, 3.0)

    def test_refused_while_an_endpoint_is_vanished(self):
        # A vanished id is alive [T4.1]: no second endpoint while it may still bill.
        self.adopt()
        self.guard.mark_vanished(BENCH_ID, 5.0)
        with self.assertRaises(NotAllowed):
            self.guard.record_pending_create(BENCH_NAME_2, 6.0)

    def test_t_wall_must_be_a_time(self):
        for wall in (math.nan, -1.0, None, "1.0", True):
            with self.subTest(wall=wall), self.assertRaises(ValueError):
                self.guard.record_pending_create(BENCH_NAME, wall)
        self.assertIsNone(self.state.pending_create)

    def test_the_save_is_strict(self):
        # T3: a pending create that cannot be saved must stop the POST, so the error propagates and
        # nothing is remembered; check("create") then refuses.
        with mock.patch("s2zbench.guards.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.guard.record_pending_create(BENCH_NAME, 1.0)
        self.assertIsNone(self.state.pending_create)
        with self.assertRaises(NotAllowed):
            self.guard.check("create")

    def test_clear_pending_create(self):
        self.guard.record_pending_create(BENCH_NAME, 2.0)
        with self.assertRaises(ValueError):  # a reason is required
            self.guard.clear_pending_create("")
        self.assertIsNotNone(self.on_disk().pending_create)
        cleared = self.guard.clear_pending_create("re-list found no endpoint with that name")
        self.assertEqual(cleared, {"name": BENCH_NAME, "t_wall": 2.0})
        self.assertIsNone(self.state.pending_create)
        self.assertIsNone(self.on_disk().pending_create)
        with self.assertRaises(NotAllowed):
            self.guard.clear_pending_create("again")
        with self.assertRaises(NotAllowed):  # nothing left to adopt
            self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME}, BENCH_NAME, 3.0)


class AllowTests(GuardTestCase):
    def test_allow_adopts_the_endpoint_and_saves_at_once(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        obj = {"id": BENCH_ID, "name": BENCH_NAME, "workers": {"min": 0, "max": 1}}
        self.assertEqual(self.guard.allow(obj, BENCH_NAME, 1.5), BENCH_ID)
        expected = [{"endpoint_id": BENCH_ID, "name": BENCH_NAME, "created_wall": 1.5}]
        self.assertEqual(self.state.created, expected)
        self.assertIsNone(self.state.pending_create)
        on_disk = self.on_disk()
        self.assertEqual(on_disk.created, expected)
        self.assertIsNone(on_disk.pending_create)
        for op in ("endpoint_read", "endpoint_write", "job"):
            self.guard.check(op, BENCH_ID)

    def test_the_fb_suffix_is_accepted_and_the_exact_name_recorded(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME + " -fb"}, BENCH_NAME, 1.5)
        self.assertEqual(self.state.name_of(BENCH_ID), BENCH_NAME)

    def test_allow_refuses_a_missing_pending_create(self):
        with self.assertRaises(NotAllowed) as cm:
            self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME}, BENCH_NAME, 1.0)
        self.assertIn("pending", str(cm.exception))
        self.assertEqual(self.state.created, [])
        self.assertFalse(self.path.exists())

    def test_allow_refuses_an_expected_name_other_than_the_pending_one(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        with self.assertRaises(NotAllowed):
            self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME_2}, BENCH_NAME_2, 1.5)
        self.assertEqual(self.state.created, [])

    def test_allow_refuses_an_endpoint_with_another_name(self):
        # The wrong-adoption path: a re-list after a lost answer picks the wrong row.
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        wrong_names = (
            PROD_LIKE_NAME, BENCH_NAME_2, BENCH_NAME + "-x", BENCH_NAME.upper(), BENCH_NAME + " -FB", None, 42,
        )
        for live in wrong_names:
            with self.subTest(live=live):
                with self.assertRaises(NotAllowed) as cm:
                    self.guard.allow({"id": "endpoint-9999", "name": live}, BENCH_NAME, 1.5)
                for text in (PROD_LIKE_NAME, "endpoint-9999"):
                    self.assertNotIn(text, str(cm.exception))
        self.assertEqual(self.state.created, [])
        self.assertEqual(self.on_disk().pending_create["name"], BENCH_NAME)  # teardown can still resolve it

    def test_allow_refuses_a_production_id(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        for variant in (PROD_A, PROD_C.upper(), f" {PROD_B} "):
            with self.subTest(variant=variant), self.assertRaises(ProductionTouch):
                self.guard.allow({"id": variant, "name": BENCH_NAME}, BENCH_NAME, 1.5)
        self.assertEqual(self.state.created, [])
        self.assertEqual(self.on_disk().created, [])

    def test_allow_refuses_malformed_objects(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        bad_objects = (None, BENCH_ID, [BENCH_ID, BENCH_NAME], {"name": BENCH_NAME},
                       {"id": "a/b", "name": BENCH_NAME}, {"id": "", "name": BENCH_NAME}, {"id": 7, "name": BENCH_NAME})
        for obj in bad_objects:
            with self.subTest(obj=obj), self.assertRaises(NotAllowed):
                self.guard.allow(obj, BENCH_NAME, 1.5)
        self.assertEqual(self.state.created, [])

    def test_allow_refuses_an_id_already_recorded(self):
        self.adopt()
        self.delete()
        self.guard.record_pending_create(BENCH_NAME_2, 50.0)
        with self.assertRaises(NotAllowed):
            self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME_2}, BENCH_NAME_2, 60.0)

    def test_created_wall_must_be_a_time(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        for wall in (None, math.nan, -1.0, "1.5"):
            with self.subTest(wall=wall), self.assertRaises(ValueError):
                self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME}, BENCH_NAME, wall)
        self.assertEqual(self.state.created, [])

    def test_the_save_is_strict(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        before = self.path.read_bytes()
        with mock.patch("s2zbench.guards.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME}, BENCH_NAME, 1.5)
        self.assertEqual(self.state.created, [])
        self.assertEqual(self.state.pending_create, {"name": BENCH_NAME, "t_wall": 1.0})
        self.assertEqual(self.path.read_bytes(), before)
        with self.assertRaises(NotAllowed):
            self.guard.check("job", BENCH_ID)


class VerifyLiveTests(GuardTestCase):
    def setUp(self):
        super().setUp()
        self.adopt()

    def test_the_run_s_own_endpoint_passes(self):
        self.guard.verify_live(BENCH_ID, {"id": BENCH_ID, "name": BENCH_NAME, "workers": {"min": 0, "max": 1}})
        self.guard.verify_live(BENCH_ID, {"id": BENCH_ID, "name": BENCH_NAME + " -fb"})

    def test_a_live_name_change_is_refused(self):
        for live in (PROD_LIKE_NAME, BENCH_NAME_2, BENCH_NAME + "-renamed", BENCH_NAME.upper(), None):
            with self.subTest(live=live):
                with self.assertRaises(NotAllowed) as cm:
                    self.guard.verify_live(BENCH_ID, {"id": BENCH_ID, "name": live})
                self.assertNotIn(PROD_LIKE_NAME, str(cm.exception))

    def test_an_id_mismatch_is_refused(self):
        mismatched = (
            {"id": BENCH_ID_2, "name": BENCH_NAME}, {"name": BENCH_NAME}, {"id": BENCH_ID.upper(), "name": BENCH_NAME},
        )
        for obj in mismatched:
            with self.subTest(obj=obj), self.assertRaises(NotAllowed):
                self.guard.verify_live(BENCH_ID, obj)

    def test_an_endpoint_this_run_did_not_create_is_refused(self):
        with self.assertRaises(NotAllowed):
            self.guard.verify_live(BENCH_ID_2, {"id": BENCH_ID_2, "name": BENCH_NAME})

    def test_production_is_refused(self):
        with self.assertRaises(ProductionTouch):
            self.guard.verify_live(PROD_A, {"id": PROD_A, "name": PROD_LIKE_NAME})
        with self.assertRaises(ProductionTouch):
            self.guard.verify_live(BENCH_ID, {"id": PROD_B, "name": BENCH_NAME})

    def test_a_deleted_endpoint_is_refused_and_a_vanished_one_is_not(self):
        self.guard.mark_vanished(BENCH_ID, 5.0)
        self.guard.verify_live(BENCH_ID, {"id": BENCH_ID, "name": BENCH_NAME})  # vanished is not deleted
        self.guard.check("endpoint_write", BENCH_ID)
        self.delete()
        with self.assertRaises(NotAllowed):
            self.guard.verify_live(BENCH_ID, {"id": BENCH_ID, "name": BENCH_NAME})

    def test_a_non_endpoint_object_is_refused(self):
        for obj in (None, [], BENCH_ID):
            with self.subTest(obj=obj), self.assertRaises(NotAllowed):
                self.guard.verify_live(BENCH_ID, obj)


class GuardSetupTests(GuardTestCase):
    def test_state_path_is_required(self):
        with self.assertRaises(TypeError):
            Guard(PRODUCTION, make_state(), None, create_validator=accept, patch_validator=accept)
        with self.assertRaises(TypeError):
            Guard(PRODUCTION, make_state(), create_validator=accept, patch_validator=accept)  # type: ignore[call-arg]

    def test_validators_are_required_and_callable(self):
        with self.assertRaises(TypeError):
            Guard(PRODUCTION, make_state(), self.path)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            Guard(PRODUCTION, make_state(), self.path, create_validator=None, patch_validator=accept)
        with self.assertRaises(TypeError):
            Guard(PRODUCTION, make_state(), self.path, create_validator=accept, patch_validator="validate")

    def test_guard_needs_a_real_deny_list_and_a_run_state(self):
        with self.assertRaises(NotAllowed):
            Guard(set(), make_state(), self.path, create_validator=accept, patch_validator=accept)
        with self.assertRaises(TypeError):  # a bare string would become single characters
            Guard(PROD_A, make_state(), self.path, create_validator=accept, patch_validator=accept)
        with self.assertRaises(ValueError):
            Guard({PROD_A, "  "}, make_state(), self.path, create_validator=accept, patch_validator=accept)
        with self.assertRaises(TypeError):
            Guard(PRODUCTION, {"run_id": RUN_ID}, self.path, create_validator=accept, patch_validator=accept)

    def test_the_state_file_is_named_after_the_run(self):
        with self.assertRaises(ValueError):
            self.make_guard(path=self.dir / "runs" / "another-run.json")

    def test_a_stale_state_cannot_overwrite_a_newer_file(self):
        self.adopt()
        with self.assertRaises(ValueError):  # built fresh instead of loaded: it would forget the endpoint
            self.make_guard(state=make_state())
        guard = self.make_guard(state=RunState.load(self.path))
        guard.check("endpoint_write", BENCH_ID)

    def test_a_state_recording_a_production_id_is_refused(self):
        tampered = make_state(created=[{"endpoint_id": PROD_A, "name": "s2zb-tampered", "created_wall": 1.0}])
        with self.assertRaises(ProductionTouch):
            self.make_guard(state=tampered)

    def test_a_second_writer_is_detected(self):
        self.guard.record_pending_create(BENCH_NAME, 1.0)
        other = Guard(PRODUCTION, RunState.load(self.path), self.path, create_validator=accept, patch_validator=accept)
        other.clear_pending_create("resolved by another process")
        with self.assertRaises(ValueError):
            self.guard.allow({"id": BENCH_ID, "name": BENCH_NAME}, BENCH_NAME, 1.5)
        on_disk = self.on_disk()
        self.assertEqual((on_disk.created, on_disk.pending_create), ([], None))

    def test_set_status_saves(self):
        self.guard.set_status("running")
        self.assertEqual(self.on_disk().status, "running")
        self.guard.set_status("completed")
        for status in ("done", "finished"):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.guard.set_status(status)
        self.assertEqual(self.on_disk().status, "completed")

    def test_live_name_matches(self):
        self.assertTrue(guards.live_name_matches(BENCH_NAME, BENCH_NAME))
        self.assertTrue(guards.live_name_matches(BENCH_NAME + " -fb", BENCH_NAME))
        for live in (BENCH_NAME + "-fb", BENCH_NAME + " -fb -fb", BENCH_NAME.upper(), None, 1):
            with self.subTest(live=live):
                self.assertFalse(guards.live_name_matches(live, BENCH_NAME))


# ---------------------------------------------------------------------------------------------
# The planned state [T6]


class SavePlannedTests(GuardTestCase):
    """T6: the planned state is written before add_run, so a process that dies between them leaves
    a state that `teardown --run` finds; an existing file is never overwritten."""

    def test_writes_the_planned_state_when_no_file_exists(self):
        guard = self.make_guard(state=make_state(account_identity=HASH_A))
        guard.save_planned()
        on_disk = self.on_disk()
        self.assertEqual((on_disk.status, on_disk.account_identity, on_disk.created), ("planned", HASH_A, []))

    def test_refuses_when_a_state_file_exists(self):
        self.guard.save_planned()
        with self.assertRaises(NotAllowed):
            self.guard.save_planned()
        other = self.make_guard(state=make_state(), path=guards.state_path(self.dir, RUN_ID))
        with self.assertRaises(NotAllowed):
            other.save_planned()

    def test_refuses_a_state_that_is_not_planned(self):
        guard = self.make_guard(state=make_state(status="running"))
        with self.assertRaises(NotAllowed):
            guard.save_planned()
        self.assertFalse(self.path.exists())


# ---------------------------------------------------------------------------------------------
# Deletion proof [T4, AD24, AD45]


class DeletionProofTests(GuardTestCase):
    """T4.1, T4.2, T4.4, AD24, AD45: delete_sent entries, vanished ids, the two proofs, re-opens."""

    def setUp(self):
        super().setUp()
        self.adopt()

    def test_delete_sent_entries_are_saved_before_returning(self):
        self.guard.record_delete_sent(BENCH_ID, 10.0)
        entry = {"endpoint_id": BENCH_ID, "t_wall": 10.0, "answered_status": None}
        self.assertEqual(self.state.delete_sent, [entry])
        self.assertEqual(self.on_disk().delete_sent, [entry])
        self.assertEqual(self.state.delete_sent_ids(), {BENCH_ID})
        self.guard.record_delete_answer(BENCH_ID, 10.0, 503)
        self.guard.record_delete_sent(BENCH_ID, 30.0)  # a retry after the spaced wait
        self.guard.record_delete_answer(BENCH_ID, 30.0, 204)
        self.assertEqual(
            [(e["t_wall"], e["answered_status"]) for e in self.on_disk().delete_sent], [(10.0, 503), (30.0, 204)]
        )

    def test_record_delete_answer_rules(self):
        self.guard.record_delete_sent(BENCH_ID, 10.0)
        with self.assertRaises(KeyError):  # a caller bug: no DELETE was recorded at that time
            self.guard.record_delete_answer(BENCH_ID, 11.0, 204)
        for status in (99, 600, "204", True, None):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.guard.record_delete_answer(BENCH_ID, 10.0, status)
        self.assertIsNone(self.on_disk().delete_sent[0]["answered_status"])

    def test_delete_sent_is_refused_for_production_and_foreign_ids(self):
        with self.assertRaises(ProductionTouch):
            self.guard.record_delete_sent(PROD_A.upper(), 10.0)
        with self.assertRaises(NotAllowed) as cm:
            self.guard.record_delete_sent("stranger-endpoint", 10.0)
        self.assertNotIn("stranger-endpoint", str(cm.exception))
        for wall in (math.nan, -1.0, None):
            with self.subTest(wall=wall), self.assertRaises(ValueError):
                self.guard.record_delete_sent(BENCH_ID, wall)
        self.assertEqual(self.on_disk().delete_sent, [])

    def test_mark_vanished_keeps_the_first_404_and_the_id_alive(self):
        self.guard.mark_vanished(BENCH_ID, 5.0)
        self.guard.mark_vanished(BENCH_ID, 9.0)  # idempotent; the first time is kept
        self.assertEqual(self.on_disk().vanished, [{"endpoint_id": BENCH_ID, "first_404_wall": 5.0}])
        self.assertEqual(self.state.alive_ids(), [BENCH_ID])
        self.assertTrue(self.state.is_active_by_state())
        self.assertIsNone(self.state.last_deletion_wall())
        self.guard.check("endpoint_write", BENCH_ID)  # writes stay allowed

    def test_mark_vanished_is_refused_after_a_delete_was_sent(self):
        # AD45: a DELETE sent (answered or not) explains a later 404, which then goes to the proof.
        self.guard.record_delete_sent(BENCH_ID, 10.0)
        with self.assertRaises(NotAllowed):
            self.guard.mark_vanished(BENCH_ID, 12.0)
        self.assertEqual(self.on_disk().vanished, [])
        with self.assertRaises(ProductionTouch):
            self.guard.mark_vanished(PROD_B, 12.0)
        with self.assertRaises(NotAllowed):
            self.guard.mark_vanished("stranger-endpoint", 12.0)

    def test_delete_404_relist_needs_a_delete_sent_entry(self):
        with self.assertRaises(NotAllowed):
            self.guard.confirm_deleted(BENCH_ID, deleted_wall=12.0, proof="delete_404_relist")
        self.assertEqual(self.on_disk().deleted, [])
        self.guard.record_delete_sent(BENCH_ID, 10.0)  # unanswered: a lost answer still counts [AD45]
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=12.0, proof="delete_404_relist")
        record = {"endpoint_id": BENCH_ID, "deleted_wall": 12.0, "proof": "delete_404_relist"}
        self.assertEqual(self.on_disk().deleted, [record])
        self.assertEqual(self.state.deleted_wall(BENCH_ID), 12.0)
        self.assertEqual(self.state.last_deletion_wall(), 12.0)
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=99.0, proof="delete_404_relist")  # idempotent
        self.assertEqual(self.on_disk().deleted, [record])

    def test_vanished_accepted_applies_to_vanished_ids_and_removes_them_from_vanished(self):
        with self.assertRaises(NotAllowed):
            self.guard.confirm_deleted(BENCH_ID, deleted_wall=700.0, proof="vanished_accepted")
        self.guard.mark_vanished(BENCH_ID, 5.0)
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=700.0, proof="vanished_accepted")
        on_disk = self.on_disk()
        self.assertEqual((on_disk.vanished, on_disk.deleted_ids()), ([], {BENCH_ID}))
        self.assertEqual(on_disk.deleted[0]["proof"], "vanished_accepted")

    def test_a_vanished_id_that_reappears_is_proven_by_a_later_delete(self):
        self.guard.mark_vanished(BENCH_ID, 5.0)
        self.guard.record_delete_sent(BENCH_ID, 40.0)
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=45.0, proof="delete_404_relist")
        self.assertEqual((self.state.vanished, self.state.deleted_ids()), ([], {BENCH_ID}))

    def test_confirm_deleted_refusals(self):
        with self.assertRaises(ProductionTouch):
            self.guard.confirm_deleted(PROD_B, deleted_wall=1.0, proof="delete_404_relist")
        with self.assertRaises(NotAllowed):
            self.guard.confirm_deleted("stranger-endpoint", deleted_wall=1.0, proof="delete_404_relist")
        self.guard.record_delete_sent(BENCH_ID, 10.0)
        for proof in ("404", None, "DELETE_404_RELIST"):
            with self.subTest(proof=proof), self.assertRaises(ValueError):
                self.guard.confirm_deleted(BENCH_ID, deleted_wall=12.0, proof=proof)
        for wall in (math.nan, -1.0, None):
            with self.subTest(wall=wall), self.assertRaises(ValueError):
                self.guard.confirm_deleted(BENCH_ID, deleted_wall=wall, proof="delete_404_relist")
        self.assertEqual(self.on_disk().deleted, [])

    def test_reopen_deleted_allows_writes_and_needs_a_new_delete(self):
        self.delete(wall=10.0)
        live = {"id": BENCH_ID, "name": BENCH_NAME + " -fb", "workers": {"min": 0, "max": 1}}
        self.guard.reopen_deleted(BENCH_ID, live)
        on_disk = self.on_disk()
        self.assertEqual((on_disk.deleted, on_disk.delete_sent), ([], []))  # its entries are cleared [AD45]
        self.guard.check("endpoint_write", BENCH_ID)
        self.assertIsNone(self.state.last_deletion_wall())
        with self.assertRaises(NotAllowed):  # a 404 now proves nothing: no DELETE since the re-open
            self.guard.confirm_deleted(BENCH_ID, deleted_wall=50.0, proof="delete_404_relist")
        self.guard.mark_vanished(BENCH_ID, 50.0)  # ...it marks the id vanished instead
        self.guard.record_delete_sent(BENCH_ID, 60.0)
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=62.0, proof="delete_404_relist")
        self.assertEqual(self.state.last_deletion_wall(), 62.0)

    def test_reopen_deleted_refusals(self):
        live = {"id": BENCH_ID, "name": BENCH_NAME}
        with self.assertRaises(NotAllowed):  # not deleted
            self.guard.reopen_deleted(BENCH_ID, live)
        self.delete()
        for obj in (None, {"id": BENCH_ID_2, "name": BENCH_NAME}, {"name": BENCH_NAME},
                    {"id": BENCH_ID, "name": BENCH_NAME_2}, {"id": BENCH_ID, "name": PROD_LIKE_NAME}):
            with self.subTest(obj=obj), self.assertRaises(NotAllowed) as cm:
                self.guard.reopen_deleted(BENCH_ID, obj)
            self.assertNotIn(PROD_LIKE_NAME, str(cm.exception))
        with self.assertRaises(ProductionTouch):
            self.guard.reopen_deleted(BENCH_ID, {"id": PROD_A, "name": BENCH_NAME})
        with self.assertRaises(ProductionTouch):
            self.guard.reopen_deleted(PROD_A, {"id": PROD_A, "name": BENCH_NAME})
        with self.assertRaises(NotAllowed):
            self.guard.reopen_deleted("stranger-endpoint", {"id": "stranger-endpoint", "name": BENCH_NAME})
        self.assertEqual(self.on_disk().deleted_ids(), {BENCH_ID})

    def test_a_failed_delete_sent_save_keeps_the_entry_in_this_process(self):
        # T3: the error propagates (teardown counts it and still sends the DELETE); the entry counts
        # in this process, so a 404 here is still proof, and the next save writes it.
        with mock.patch("s2zbench.guards.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.guard.record_delete_sent(BENCH_ID, 10.0)
            with self.assertRaises(OSError):
                self.guard.record_delete_answer(BENCH_ID, 10.0, 204)
        self.assertEqual(self.state.delete_sent, [{"endpoint_id": BENCH_ID, "t_wall": 10.0, "answered_status": 204}])
        self.assertEqual(self.on_disk().delete_sent, [])  # the file never got it
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=12.0, proof="delete_404_relist")
        on_disk = self.on_disk()
        self.assertEqual(on_disk.delete_sent, self.state.delete_sent)
        self.assertEqual(on_disk.deleted_ids(), {BENCH_ID})

    def test_a_stale_state_cannot_erase_a_delete_sent_entry_on_disk(self):
        other = self.make_guard(state=RunState.load(self.path))
        other.record_delete_sent(BENCH_ID, 10.0)
        with self.assertRaises(ValueError):  # the file holds a DELETE this process never saw
            self.guard.record_delete_sent(BENCH_ID, 20.0)
        with self.assertRaises(ValueError):
            self.guard.set_status("stopped")
        self.assertEqual(len(self.on_disk().delete_sent), 1)

    def test_a_stale_state_cannot_erase_a_delete_answer_on_disk(self):
        self.guard.record_delete_sent(BENCH_ID, 10.0)
        other = self.make_guard(state=RunState.load(self.path))
        other.record_delete_answer(BENCH_ID, 10.0, 204)
        with self.assertRaises(ValueError):
            self.guard.set_status("stopped")


class AccountIdentityTests(GuardTestCase):
    """T4.5, AD50, AD71: no deletion is confirmed while the identity read in this process differs
    from the recorded one; `--accept-identity` records the current one; "unreadable" matches only
    a raising read."""

    def setUp(self):
        super().setUp()
        self.adopt()
        self.guard.record_delete_sent(BENCH_ID, 10.0)

    def confirm(self):
        self.guard.confirm_deleted(BENCH_ID, deleted_wall=12.0, proof="delete_404_relist")

    def with_identity(self, value):
        self.guard.replace_account_identity(value)
        self.guard = self.make_guard(state=RunState.load(self.path))  # a later process: nothing told yet

    def test_without_a_recorded_identity_no_check_applies(self):
        self.assertTrue(self.guard.identity_matches())
        self.confirm()

    def test_a_recorded_identity_needs_the_same_hash_in_this_process(self):
        self.with_identity(HASH_A)
        with self.assertRaises(NotAllowed) as cm:  # never told
            self.confirm()
        self.assertIn("account identity mismatch", str(cm.exception))
        for now in (HASH_B, None, guards.UNREADABLE_IDENTITY):
            with self.subTest(now=now):
                self.guard.set_account_identity(now)
                with self.assertRaises(NotAllowed):
                    self.confirm()
        self.assertEqual(self.on_disk().deleted, [])
        self.guard.set_account_identity(HASH_A)
        self.confirm()
        self.assertEqual(self.on_disk().deleted_ids(), {BENCH_ID})

    def test_unreadable_matches_only_a_raising_read(self):
        # AD71: a successful read never matches "unreadable"; the owner runs --accept-identity again.
        self.with_identity(guards.UNREADABLE_IDENTITY)
        self.guard.set_account_identity(HASH_A)
        with self.assertRaises(NotAllowed):
            self.confirm()
        self.assertFalse(self.guard.identity_matches())
        self.guard.set_account_identity(guards.UNREADABLE_IDENTITY)
        self.assertTrue(self.guard.identity_matches())
        self.confirm()

    def test_replace_account_identity_saves_and_tells_the_guard(self):
        # AD50: after account_guard passed (the caller's check), the current hash is recorded.
        self.with_identity(HASH_A)
        self.guard.set_account_identity(HASH_B)
        with self.assertRaises(NotAllowed):
            self.confirm()
        self.guard.replace_account_identity(HASH_B)
        self.assertEqual(self.on_disk().account_identity, HASH_B)
        self.confirm()

    def test_a_mismatch_refuses_even_an_id_already_deleted(self):
        self.confirm()
        self.with_identity(HASH_A)
        with self.assertRaises(NotAllowed):
            self.confirm()

    def test_identity_values_are_validated(self):
        for value in ("", "has space", "x" * 129, 42):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.guard.set_account_identity(value)
                with self.assertRaises(ValueError):
                    self.guard.replace_account_identity(value)
        with self.assertRaises(ValueError):
            self.guard.replace_account_identity(None)
        self.assertIsNone(self.on_disk().account_identity)


# ---------------------------------------------------------------------------------------------
# Durable writes [C1x]


class DurableWriteTests(unittest.TestCase):
    """C1x: state, ledger and pending-create writes flush the file and its directory with
    jsonl.full_fsync (F_FULLFSYNC on macOS), strictly."""

    def spy(self):
        real = jsonl.full_fsync
        kinds = []

        def record(fd):
            number = fd if isinstance(fd, int) else fd.fileno()
            kinds.append("dir" if stat.S_ISDIR(os.fstat(number).st_mode) else "file")
            real(fd)

        return kinds, mock.patch.object(guards.jsonl, "full_fsync", side_effect=record)

    def test_the_file_then_its_directory_are_flushed(self):
        kinds, patch = self.spy()
        with tempfile.TemporaryDirectory() as d, patch:
            guards.write_json_atomic(Path(d) / "x.json", {"a": 1})
        self.assertEqual(kinds, ["file", "dir"])

    def test_state_ledger_and_pending_create_writes_use_it(self):
        kinds, patch = self.spy()
        with tempfile.TemporaryDirectory() as d, patch:
            guard = Guard(PRODUCTION, make_state(), guards.state_path(d, RUN_ID), create_validator=accept,
                          patch_validator=accept)
            guard.record_pending_create(BENCH_NAME, 1.0)
            self.assertEqual(kinds, ["file", "dir"])
            with Ledger.transaction(guards.ledger_path(d)) as ledger:
                ledger.add_run("run-a", "E1", "schnell", "acct-one", TOKEN, 0.5, worst_rate_usd_s=RATE,
                               drain_reserve_usd=0.06, observed_wall=T0)
            self.assertEqual(kinds, ["file", "dir"] * 2)

    def test_a_failing_flush_propagates_and_leaves_the_target(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            guards.write_json_atomic(path, {"a": 1})
            with mock.patch.object(guards.jsonl, "full_fsync", side_effect=OSError("flush refused")):
                with self.assertRaises(OSError):
                    guards.write_json_atomic(path, {"a": 2})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
            self.assertEqual(os.listdir(d), ["x.json"])

    def test_a_failing_directory_flush_propagates(self):
        real = jsonl.full_fsync

        def refuse_directories(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("directory flush refused")
            real(fd)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            with mock.patch.object(guards.jsonl, "full_fsync", side_effect=refuse_directories):
                with self.assertRaises(OSError):
                    guards.write_json_atomic(path, {"a": 2})
            self.assertEqual(json.loads(path.read_text()), {"a": 2})  # renamed, but not durable: the caller fails

    def test_saved_file_is_private(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            make_state(run_id="x").save(path)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_atomic_write_renames_within_the_directory_and_leaves_no_temp_file(self):
        real_replace = os.replace
        calls = []

        def spy(src, dst):
            calls.append((Path(src), Path(dst)))
            real_replace(src, dst)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "runs" / "x.json"
            with mock.patch("s2zbench.guards.os.replace", side_effect=spy):
                make_state(run_id="x").save(path)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0].parent, path.parent)
            self.assertEqual(calls[0][1], path)
            self.assertEqual(os.listdir(path.parent), ["x.json"])

    def test_failed_replace_keeps_the_old_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            make_state(run_id="x").save(path)
            before = path.read_bytes()
            with mock.patch("s2zbench.guards.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    make_state(run_id="x", status="running").save(path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(os.listdir(d), ["x.json"])

    def test_unserialisable_value_touches_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            guards.write_json_atomic(path, {"a": 1})
            with self.assertRaises(ValueError):
                guards.write_json_atomic(path, {"a": math.nan})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
            self.assertEqual(os.listdir(d), ["x.json"])


# ---------------------------------------------------------------------------------------------
# The state file (v0.5 schema) [T4, T4.5, AD45]


class RunStateTests(unittest.TestCase):
    def full_state(self) -> RunState:
        state = make_state(account_identity=HASH_A)
        state.add_created(BENCH_ID, BENCH_NAME, 1765360800.25)
        state.add_created(BENCH_ID_2, BENCH_NAME_2, 1765364400)
        state.delete_sent = [{"endpoint_id": BENCH_ID, "t_wall": 1765365000.0, "answered_status": 204}]
        state.mark_deleted(BENCH_ID, deleted_wall=1765365005.5, proof="delete_404_relist")
        state.vanished = [{"endpoint_id": BENCH_ID_2, "first_404_wall": 1765365010.0}]
        state.pending_create = {"name": "s2zb-e1-schnell-202612101400-a1b2c3", "t_wall": 1765368000.0}
        state.set_status("running")
        state.validate()
        return state

    def test_round_trip_matches_the_documented_schema(self):
        state = self.full_state()
        with tempfile.TemporaryDirectory() as d:
            path = guards.state_path(d, RUN_ID)
            state.save(path)
            on_disk = json.loads(path.read_text())
            loaded = RunState.load(path)
        self.assertEqual(
            list(on_disk),
            ["run_id", "arm", "model", "account_label", "account_identity", "pending_create", "unresolved_create",
             "created", "deleted", "vanished", "delete_sent", "snapshot_owed", "status"],
        )
        self.assertEqual((on_disk["unresolved_create"], on_disk["snapshot_owed"]), (None, False))
        self.assertEqual(on_disk["created"][0], {"endpoint_id": BENCH_ID, "name": BENCH_NAME, "created_wall": 1765360800.25})
        self.assertEqual(on_disk["deleted"], [{"endpoint_id": BENCH_ID, "deleted_wall": 1765365005.5,
                                               "proof": "delete_404_relist"}])
        self.assertEqual(on_disk["vanished"], [{"endpoint_id": BENCH_ID_2, "first_404_wall": 1765365010.0}])
        self.assertEqual(on_disk["delete_sent"], [{"endpoint_id": BENCH_ID, "t_wall": 1765365000.0,
                                                   "answered_status": 204}])
        self.assertEqual(loaded, state)
        self.assertEqual(loaded.alive_ids(), [BENCH_ID_2])  # vanished ids are alive
        self.assertEqual((loaded.vanished_ids(), loaded.deleted_ids(), loaded.delete_sent_ids()),
                         ({BENCH_ID_2}, {BENCH_ID}, {BENCH_ID}))
        self.assertEqual((loaded.deleted_wall(BENCH_ID), loaded.deleted_wall(BENCH_ID_2)), (1765365005.5, None))
        self.assertEqual(loaded.name_of(BENCH_ID_2), BENCH_NAME_2)
        self.assertIsNone(loaded.name_of("stranger-endpoint"))
        defaults = make_state()
        self.assertEqual((defaults.account_identity, defaults.pending_create, defaults.status), (None, None, "planned"))

    def test_last_deletion_wall_needs_every_endpoint_deleted_and_no_pending_create(self):
        state = make_state()
        self.assertIsNone(state.last_deletion_wall())  # nothing created
        state.add_created(BENCH_ID, BENCH_NAME, 1.0)
        state.add_created(BENCH_ID_2, BENCH_NAME_2, 2.0)
        state.mark_deleted(BENCH_ID, deleted_wall=50.0, proof="delete_404_relist")
        self.assertIsNone(state.last_deletion_wall())
        state.vanished = [{"endpoint_id": BENCH_ID_2, "first_404_wall": 60.0}]
        self.assertIsNone(state.last_deletion_wall())
        state.mark_deleted(BENCH_ID_2, deleted_wall=40.0, proof="vanished_accepted")
        self.assertEqual((state.vanished, state.last_deletion_wall()), ([], 50.0))  # the largest
        state.pending_create = {"name": "s2zb-e1-x", "t_wall": 70.0}
        self.assertIsNone(state.last_deletion_wall())

    def test_is_active_by_state(self):
        state = make_state()
        self.assertFalse(state.is_active_by_state())
        state.pending_create = {"name": BENCH_NAME, "t_wall": 1.0}
        self.assertTrue(state.is_active_by_state())
        state.pending_create = None
        state.add_created(BENCH_ID, BENCH_NAME, 1.0)
        self.assertTrue(state.is_active_by_state())
        state.mark_deleted(BENCH_ID, deleted_wall=5.0, proof="delete_404_relist")
        self.assertFalse(state.is_active_by_state())

    def test_teardown_proven_ad100(self):
        # [AD18, AD100] At least one created id, every created id deleted with proof
        # delete_404_relist, no vanished id and no pending create.
        state = make_state()
        self.assertFalse(state.teardown_proven())  # nothing created: nothing was proven
        state.add_created(BENCH_ID, BENCH_NAME, 1.0)
        self.assertFalse(state.teardown_proven())  # alive
        state.mark_deleted(BENCH_ID, deleted_wall=50.0, proof="delete_404_relist")
        self.assertTrue(state.teardown_proven())
        state.add_created(BENCH_ID_2, BENCH_NAME_2, 60.0)
        self.assertFalse(state.teardown_proven())  # a second endpoint alive
        state.vanished = [{"endpoint_id": BENCH_ID_2, "first_404_wall": 70.0}]
        state.validate()
        self.assertFalse(state.teardown_proven())  # vanished: a 404 that no DELETE explains
        state.mark_deleted(BENCH_ID_2, deleted_wall=80.0, proof="vanished_accepted")
        self.assertEqual((state.vanished, state.last_deletion_wall()), ([], 80.0))  # deleted, bills count
        self.assertFalse(state.teardown_proven())  # but an accepted vanished id proves no teardown

        proven = make_state()
        proven.add_created(BENCH_ID, BENCH_NAME, 1.0)
        proven.mark_deleted(BENCH_ID, deleted_wall=5.0, proof="delete_404_relist")
        proven.pending_create = {"name": "s2zb-e1-schnell-202612101400-a1b2c3", "t_wall": 9.0}
        proven.validate()
        self.assertFalse(proven.teardown_proven())  # a create that may have happened
        proven.pending_create = None
        self.assertTrue(proven.teardown_proven())
        proven.vanished = [{"endpoint_id": BENCH_ID, "first_404_wall": 4.0}]  # lists changed without validate
        self.assertFalse(proven.teardown_proven())  # the vanished test stands on its own
        proven.vanished = []
        for status in constants.RUN_STATUSES:  # the state's lists decide, not its status
            proven.set_status(status)
            self.assertTrue(proven.teardown_proven(), status)
        for saved, expected in ((proven, True), (state, False)):  # read back from its file, it answers the same
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as d:
                saved.save(guards.state_path(d, RUN_ID))
                self.assertEqual([s.teardown_proven() for s in guards.load_all_states(d)], [expected])

    def test_statuses_come_from_constants(self):
        for status in constants.RUN_STATUSES:
            with self.subTest(status=status):
                make_state(status=status)
        for status in ("done", "finished", None):
            with self.subTest(status=status), self.assertRaises(ValueError):
                make_state(status=status)

    def test_pending_create_is_validated(self):
        bad = ({"name": BENCH_NAME}, {"name": BENCH_NAME, "t_wall": 1, "x": 1}, {"name": "prod-model", "t_wall": 1},
               {"name": BENCH_NAME, "t_wall": math.nan}, {"name": BENCH_NAME, "t_wall": -1}, [BENCH_NAME, 1],
               BENCH_NAME)
        for pending in bad:
            with self.subTest(pending=pending), self.assertRaises(ValueError):
                make_state(pending_create=pending)

    def test_invalid_state_is_never_saved(self):
        state = make_state()
        state.status = "done"  # bypasses set_status
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"
            with self.assertRaises(ValueError):
                state.save(path)
            self.assertFalse(path.exists())

    def test_load_rejects_damaged_files(self):
        good = self.full_state().to_dict()

        def variant(**changes):
            data = json.loads(json.dumps(good))
            for key, value in changes.items():
                if value is None:
                    del data[key]
                else:
                    data[key] = value
            return json.dumps(data)

        created = good["created"]
        cases = {
            "not json": '{"run_id": ',
            "missing key": variant(deleted=None),
            "a v0.4 file without account_identity": variant(account_identity=None),
            "a v0.4 file without vanished": variant(vanished=None),
            "unknown key": variant(extra=1),
            "the v0.1 status word": variant(status="done"),
            "bad pending create": variant(pending_create={"name": "prod-model", "t_wall": 1}),
            "the v0.4 deleted form": variant(deleted=[BENCH_ID], delete_sent=[]),
            "deleted but never created": variant(deleted=[{"endpoint_id": "stranger-endpoint", "deleted_wall": 1.0,
                                                           "proof": "delete_404_relist"}]),
            "unknown proof": variant(deleted=[{"endpoint_id": BENCH_ID, "deleted_wall": 1.0, "proof": "404"}]),
            "deleted entry with extra key": variant(deleted=[{**good["deleted"][0], "x": 1}]),
            "vanished and deleted": variant(vanished=[{"endpoint_id": BENCH_ID, "first_404_wall": 1.0}]),
            "vanished but never created": variant(vanished=[{"endpoint_id": "stranger-endpoint", "first_404_wall": 1.0}]),
            "vanished twice": variant(vanished=[good["vanished"][0], good["vanished"][0]]),
            "delete sent but never created": variant(
                delete_sent=[{"endpoint_id": "stranger-endpoint", "t_wall": 1.0, "answered_status": None}]),
            "answered status not http": variant(
                delete_sent=[{"endpoint_id": BENCH_ID, "t_wall": 1.0, "answered_status": 42}]),
            "answered status a string": variant(
                delete_sent=[{"endpoint_id": BENCH_ID, "t_wall": 1.0, "answered_status": "204"}]),
            "bad identity": variant(account_identity="has space"),
            "non-bench name": variant(created=[{"endpoint_id": BENCH_ID, "name": "prod-model", "created_wall": 1}]),
            "duplicate created": variant(created=[created[0], created[0]]),
            "duplicate key": '{"run_id": "a", "run_id": "b"}',
            "nan": variant().replace("1765360800.25", "NaN"),
            "escaping run id": variant(run_id="../ledger"),
            "not an object": "[]",
        }
        for label, text in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "x.json"
                path.write_text(text)
                with self.assertRaises(ValueError) as cm:
                    RunState.load(path)
                self.assertIn(str(path), str(cm.exception))

    def test_missing_state_file_raises(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            RunState.load(Path(d) / "nope.json")

    def test_state_path_refuses_escaping_run_ids(self):
        self.assertEqual(guards.state_path("data/state", RUN_ID), Path("data/state/runs") / f"{RUN_ID}.json")
        for bad in ("../ledger", "a/b", "", ".hidden", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                guards.state_path("data/state", bad)

    def test_record_helpers(self):
        state = make_state()
        with self.assertRaises(ValueError):
            state.mark_deleted(BENCH_ID, deleted_wall=1.0, proof="delete_404_relist")
        state.add_created(BENCH_ID, BENCH_NAME, 1.0)
        with self.assertRaises(ValueError):
            state.add_created(BENCH_ID, BENCH_NAME, 2.0)
        with self.assertRaises(ValueError):
            state.add_created(BENCH_ID_2, BENCH_NAME_2, math.nan)
        with self.assertRaises(ValueError):
            state.set_status("finished")
        with self.assertRaises(ValueError):
            state.mark_deleted(BENCH_ID, deleted_wall=1.0, proof="404")
        state.mark_deleted(BENCH_ID, deleted_wall=3.0, proof="delete_404_relist")
        state.mark_deleted(BENCH_ID, deleted_wall=9.0, proof="vanished_accepted")  # idempotent: the first stays
        self.assertEqual(state.deleted, [{"endpoint_id": BENCH_ID, "deleted_wall": 3.0, "proof": "delete_404_relist"}])
        self.assertEqual(state.alive_ids(), [])

    def test_load_all_states_reads_runs_only(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(guards.load_all_states(d), [])
            first = make_state(run_id="run-a")
            first.add_created(BENCH_ID, BENCH_NAME, 1.0)
            first.mark_deleted(BENCH_ID, deleted_wall=2.0, proof="delete_404_relist")
            second = make_state(run_id="run-b")
            second.add_created(BENCH_ID_2, BENCH_NAME_2, 2.0)
            first.save(guards.state_path(d, "run-a"))
            second.save(guards.state_path(d, "run-b"))
            make_state(run_id="run-c").save(Path(d) / "runs" / "closed" / "run-c.json")  # closed [T6]
            (Path(d) / "runs" / "run-b.lock").write_text("")  # the run lock [T6]
            states = guards.load_all_states(d)
            self.assertEqual([s.run_id for s in states], ["run-a", "run-b"])
            self.assertEqual(guards.known_endpoint_ids(states), {BENCH_ID, BENCH_ID_2})
            second.save(guards.state_path(d, "run-d"))  # a copy under the wrong name
            with self.assertRaises(ValueError):
                guards.load_all_states(d)


# ---------------------------------------------------------------------------------------------
# Account guard [T4.3] and active runs [L1]


class AccountGuardTests(unittest.TestCase):
    def setUp(self):
        self.private = private_object(**{"acct-one": (PROD_A, PROD_B), "acct-two": (PROD_C,)})
        self.rows = inventory((PROD_A, PROD_LIKE_NAME, 1), (BENCH_ID, BENCH_NAME, 1), (BENCH_ID_2, BENCH_NAME_2, 0))
        state = make_state()
        state.add_created(BENCH_ID, BENCH_NAME, 1.0)
        self.states = [state]

    def assert_no_identifiers(self, message: str) -> None:
        for text in IDENTIFIERS + (BENCH_NAME, BENCH_NAME_2):
            self.assertNotIn(text, message)

    def test_report_on_the_expected_account(self):
        report = account_guard(self.rows, self.private, "acct-one", self.states)
        self.assertEqual(
            report,
            AccountReport(
                own_visible=1,
                leftovers=({"id": BENCH_ID_2, "name": BENCH_NAME_2, "pending_run_id": None},),
                unknown_count=0,
                deleted_but_listed=(),
            ),
        )

    def test_ids_a_state_marks_deleted_but_still_listed_are_reported(self):
        # T4.3: preflight and run refuse on them (the driver's check); teardown_run and bills do not.
        self.states[0].mark_deleted(BENCH_ID, deleted_wall=5.0, proof="delete_404_relist")
        other = make_state(run_id="e2-krea-20261211T120000Z", arm="E2", model="krea")
        other.add_created(BENCH_ID_2, BENCH_NAME_2, 2.0)
        report = account_guard(self.rows, self.private, "acct-one", self.states + [other])
        self.assertEqual(report.deleted_but_listed, ({"id": BENCH_ID, "name": BENCH_NAME, "run_id": RUN_ID},))
        self.assertEqual(report.leftovers, ())  # a deleted id is still known, so never a leftover
        rows = [row for row in self.rows if row["id"] != BENCH_ID]
        self.assertEqual(account_guard(rows, self.private, "acct-one", self.states + [other]).deleted_but_listed, ())

    def test_private_as_a_dict_works_the_same(self):
        as_dict = {"accounts": {"acct-one": {"production_endpoint_ids": [PROD_A, PROD_B]},
                                "acct-two": {"production_endpoint_ids": [PROD_C]}}}
        self.assertEqual(
            account_guard(self.rows, as_dict, "acct-one", self.states),
            account_guard(self.rows, self.private, "acct-one", self.states),
        )

    def test_accepts_the_real_config_private(self):
        text = (
            '[tos]\nread_on = ""\n\n[salt]\nid = "test-salt-id"\nvalue = "abcdefghijklmnop0123"\n\n'
            '[accounts.acct-one]\nkeychain_service = "s2zbench-test"\nkeychain_account = "acct-one"\n'
            f'production_endpoint_ids = ["{PROD_A}", "{PROD_B}"]\ndocker_namespace = "example-namespace"\n\n'
            '[accounts.acct-two]\nkeychain_service = "s2zbench-test"\nkeychain_account = "acct-two"\n'
            f'production_endpoint_ids = ["{PROD_C}"]\ndocker_namespace = "example-namespace"\n'
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "private.toml"
            path.write_text(text)
            try:
                from s2zbench import config

                private = config.load_private(path)
            except Exception as exc:  # config is another module; its own tests cover loading
                self.skipTest(f"config.load_private could not build a Private here: {exc}")
            report = account_guard(self.rows, private, "acct-one", self.states)
            self.assertEqual((report.own_visible, len(report.leftovers)), (1, 1))
            with self.assertRaises(NotAllowed):
                account_guard(self.rows + inventory((PROD_C, PROD_LIKE_NAME, 1)), private, "acct-one", self.states)
            guard = Guard(private.production_ids, make_state(), guards.state_path(d, RUN_ID),
                          create_validator=accept, patch_validator=accept)
            with self.assertRaises(ProductionTouch):
                guard.check("endpoint_read", PROD_C)

    def test_no_own_id_visible_means_another_account(self):
        rows = [row for row in self.rows if row["id"] != PROD_A]
        with self.assertRaises(NotAllowed) as cm:
            account_guard(rows, self.private, "acct-one", self.states)
        self.assertIn("another account", str(cm.exception))
        self.assert_no_identifiers(str(cm.exception))

    def test_a_key_for_the_other_account_is_refused(self):
        account_two = inventory((PROD_C, PROD_LIKE_NAME, 1), (BENCH_ID_2, BENCH_NAME_2, 1))
        with self.assertRaises(NotAllowed):
            account_guard(account_two, self.private, "acct-one", self.states)
        with self.assertRaises(NotAllowed) as cm:
            account_guard(self.rows + inventory((PROD_C, PROD_LIKE_NAME, 1)), self.private, "acct-one", self.states)
        self.assertIn("another configured account", str(cm.exception))
        self.assert_no_identifiers(str(cm.exception))
        self.assertEqual(account_guard(account_two, self.private, "acct-two", self.states).own_visible, 1)

    def test_an_unknown_non_bench_endpoint_is_refused(self):
        rows = self.rows + inventory(("other-endpoint-1", "someone-elses-endpoint", 1))
        with self.assertRaises(NotAllowed) as cm:
            account_guard(rows, self.private, "acct-one", self.states)
        message = str(cm.exception)
        self.assertIn("1 of the 4 endpoints", message)
        self.assertIn("production_endpoint_ids", message)
        self.assert_no_identifiers(message)
        for name in ("S2ZB-e1-schnell-202612101200-a1b2c3", "s2zb_e1", "xs2zb-e1"):
            with self.subTest(name=name), self.assertRaises(NotAllowed):
                rows = self.rows + inventory(("other-endpoint-1", name, 0))
                account_guard(rows, self.private, "acct-one", self.states)

    def test_leftovers_name_the_run_whose_pending_create_they_may_be(self):
        pending = make_state(run_id="e2-krea-20261211T120000Z", arm="E2", model="krea",
                             pending_create={"name": BENCH_NAME_2, "t_wall": 5.0})
        for name in (BENCH_NAME_2, BENCH_NAME_2 + " -fb"):
            with self.subTest(name=name):
                rows = inventory((PROD_A, PROD_LIKE_NAME, 1), (BENCH_ID_2, name, 1))
                report = account_guard(rows, self.private, "acct-one", self.states + [pending])
                self.assertEqual(
                    report.leftovers, ({"id": BENCH_ID_2, "name": name, "pending_run_id": "e2-krea-20261211T120000Z"},)
                )

    def test_without_states_every_bench_endpoint_is_a_leftover(self):
        for states in (None, [], ()):
            with self.subTest(states=states):
                report = account_guard(self.rows, self.private, "acct-one", states)
                self.assertEqual([row["id"] for row in report.leftovers], [BENCH_ID, BENCH_ID_2])

    def test_states_may_be_state_file_dicts(self):
        self.assertEqual(
            account_guard(self.rows, self.private, "acct-one", [s.to_dict() for s in self.states]),
            account_guard(self.rows, self.private, "acct-one", self.states),
        )
        for states in ("abc", [42], {"run_id": RUN_ID}):
            with self.subTest(states=states), self.assertRaises(TypeError):
                account_guard(self.rows, self.private, "acct-one", states)
        with self.assertRaises(ValueError):
            account_guard(self.rows, self.private, "acct-one", [{"run_id": RUN_ID}])

    def test_a_protected_endpoint_named_like_a_bench_endpoint_is_never_a_leftover(self):
        rows = self.rows + inventory((PROD_B, "s2zb-looks-like-ours", 1))
        report = account_guard(rows, self.private, "acct-one", self.states)
        self.assertNotIn(PROD_B, [row["id"] for row in report.leftovers])
        self.assertEqual(report.own_visible, 2)

    def test_a_state_recording_a_protected_id_is_refused(self):
        for protected in (PROD_B, PROD_B.upper(), PROD_C):
            tampered = make_state(run_id="tampered-run",
                                  created=[{"endpoint_id": protected, "name": "s2zb-tampered", "created_wall": 1.0}])
            with self.subTest(protected=protected), self.assertRaises(NotAllowed) as cm:
                account_guard(self.rows, self.private, "acct-one", self.states + [tampered])
            self.assert_no_identifiers(str(cm.exception))

    def test_bad_private_config_is_refused(self):
        with self.assertRaises(NotAllowed):  # an id under two accounts proves neither
            account_guard(self.rows, private_object(**{"acct-one": (PROD_A,), "acct-two": (PROD_A, PROD_C)}),
                          "acct-one", self.states)
        for label in ("acct-three", None):
            with self.subTest(label=label), self.assertRaises(NotAllowed):
                account_guard(self.rows, self.private, label, self.states)
        for private in (None, {}, SimpleNamespace(accounts={}), private_object(**{"acct-one": ()})):
            with self.subTest(private=private), self.assertRaises(NotAllowed):
                account_guard(self.rows, private, "acct-one", self.states)
        bare = SimpleNamespace(accounts={"acct-one": SimpleNamespace(production_endpoint_ids=PROD_A)})
        with self.assertRaises(TypeError):
            account_guard(self.rows, bare, "acct-one", self.states)

    def test_raw_pages_must_be_complete(self):
        last_page = {"endpoints": self.rows, "pagination": {"hasNextPage": False, "nextCursor": None}}
        self.assertEqual(account_guard(last_page, self.private, "acct-one", self.states).own_visible, 1)
        for pagination in ({"hasNextPage": True, "nextCursor": None}, {"hasNextPage": False, "nextCursor": "c2"},
                           {}, None, {"hasNextPage": 0, "nextCursor": None}):
            with self.subTest(pagination=pagination), self.assertRaises(NotAllowed):
                account_guard({"endpoints": self.rows, "pagination": pagination}, self.private, "acct-one", self.states)
        with self.assertRaises(NotAllowed):
            account_guard({"endpoints": self.rows}, self.private, "acct-one", self.states)

    def test_malformed_inventory_refused(self):
        for bad in ([{"name": "x"}], [{"id": "a/b", "name": "x"}], [{"id": "abc", "name": None}], ["abc"], "abc", None):
            with self.subTest(bad=bad), self.assertRaises(NotAllowed):
                account_guard(bad, self.private, "acct-one", self.states)


def add_run(ledger, run_id, arm="E1", model="schnell", *, token=None, projected=0.5, rate=RATE, reserve=0.06,
            wall=T0, status="running", account="acct-one"):
    token = token or ("t" + run_id.replace("-", "")[:11]).ljust(12, "0")
    return ledger.add_run(run_id, arm, model, account, token, projected, worst_rate_usd_s=rate,
                          drain_reserve_usd=reserve, observed_wall=wall, status=status)


class ActiveRunsTests(unittest.TestCase):
    """L1: one active run at a time, across arms and accounts."""

    def test_ledger_planned_or_running_runs_are_active(self):
        ledger = Ledger()
        add_run(ledger, "run-a", status="planned")
        add_run(ledger, "run-b", status="running")
        add_run(ledger, "run-c")
        ledger.update_run("run-c", status="completed")
        self.assertEqual(active_runs(ledger, []), ["run-a", "run-b"])
        self.assertEqual(active_runs(ledger, [], exclude_run_id="run-a"), ["run-b"])

    def test_states_with_live_or_vanished_endpoints_or_a_pending_create_are_active(self):
        ledger = Ledger()
        for run_id in ("run-a", "run-b", "run-c", "run-d"):
            add_run(ledger, run_id)
            ledger.update_run(run_id, status="error")
        alive = make_state(run_id="run-a", status="error")
        alive.add_created(BENCH_ID, BENCH_NAME, 1.0)
        vanished = make_state(run_id="run-b", status="error")
        vanished.add_created(BENCH_ID_2, BENCH_NAME_2, 1.0)
        vanished.vanished = [{"endpoint_id": BENCH_ID_2, "first_404_wall": 2.0}]
        pending = make_state(run_id="run-c", status="error", pending_create={"name": BENCH_NAME, "t_wall": 1.0})
        done = make_state(run_id="run-d", status="completed")
        done.add_created("bench-endpoint-0003", "s2zb-e1-x", 1.0)
        done.mark_deleted("bench-endpoint-0003", deleted_wall=2.0, proof="delete_404_relist")
        self.assertEqual(active_runs(ledger, [alive, vanished, pending, done]), ["run-a", "run-b", "run-c"])
        self.assertEqual(active_runs(ledger, [s.to_dict() for s in (alive, done)]), ["run-a"])

    def test_a_planned_state_without_a_ledger_record_is_active(self):
        ledger = Ledger()
        add_run(ledger, "run-b")
        ledger.update_run("run-b", status="completed")
        planned = make_state(run_id="run-a")  # written before add_run [T6]; its process died
        recorded = make_state(run_id="run-b")
        self.assertEqual(active_runs(ledger, [planned, recorded]), ["run-a"])
        with self.assertRaises(TypeError):
            active_runs({"runs": []}, [])


# ---------------------------------------------------------------------------------------------
# Ledger (v0.5 schema) [L2, L5, L8, L12, AD44]


class LedgerTests(unittest.TestCase):
    def test_missing_file_is_an_empty_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = Ledger.load(guards.ledger_path(d))
        self.assertEqual((ledger.runs, ledger.markers, ledger.freeze), ([], [], None))
        self.assertEqual(ledger.global_committed_usd(T0, {}), 0.0)
        self.assertEqual(ledger.arm_committed_usd("E2", T0, {}), 0.0)

    def test_round_trip_matches_the_documented_schema(self):
        ledger = Ledger()
        add_run(ledger, "run-a", token="aaaaaaaaaaaa", projected=0.35)
        ledger.update_run("run-a", observed_worst_usd=0.12, observed_wall=T0 + 600, observed_final=True,
                          status="stopped", stop_reason="spend_cap")
        ledger.record_bill("run-a", read_wall=T0 + 9000, amounts=BillAmounts(0.10, 0.11, 0.0, 0.01, 0.0),
                           floor_usd=0.02, settled=False)
        ledger.add_marker("balance_drop", account_label="acct-one", run_id="run-a", t_wall=T0 + 10, detail="drop")
        add_run(ledger, "run-b", "E2", "krea", token="bbbbbbbbbbbb", projected=1.20)
        ledger.record_freeze({"tag": constants.PROTOCOL_TAG, "tag_commit": COMMIT_A, "protocol_sha256": PROTO_A,
                              "tag_code_sha256": "5" * 64, "tag_code_files": {}}, run_id="run-b", t_wall=T0 + 20)
        with tempfile.TemporaryDirectory() as d:
            path = guards.ledger_path(d)
            ledger.save(path)
            on_disk = json.loads(path.read_text())
            loaded = Ledger.load(path)
        self.assertEqual(list(on_disk), ["runs", "markers", "freeze"])
        self.assertEqual(
            list(on_disk["runs"][0]),
            ["run_id", "arm", "model", "account_label", "approval_token", "projected_worst_usd", "worst_rate_usd_s",
             "drain_reserve_usd", "observed_worst_usd", "observed_wall", "observed_final", "bill", "waiver",
             "stop_reason", "stop_marker_ids", "status"],
        )
        self.assertEqual(
            on_disk["runs"][0]["bill"],
            {"read_wall": T0 + 9000, "gpu_usd": 0.10, "total_usd": 0.11, "cpu_usd": 0.0, "disk_usd": 0.01,
             "fee_usd": 0.0, "floor_usd": 0.02, "settled": False, "settled_read_wall": None},
        )
        self.assertEqual(list(on_disk["markers"][0]), ["id", "reason", "account_label", "run_id", "t_wall", "detail", "ack"])
        self.assertEqual(on_disk["freeze"], {"tag": constants.PROTOCOL_TAG, "tag_commit": COMMIT_A,
                                             "protocol_sha256": PROTO_A, "run_id": "run-b", "t_wall": T0 + 20})
        new = on_disk["runs"][1]
        self.assertEqual((new["observed_worst_usd"], new["observed_final"], new["bill"], new["waiver"],
                          new["stop_reason"], new["stop_marker_ids"], new["status"]),
                         (0.0, False, None, None, None, None, "running"))
        self.assertEqual(loaded, ledger)

    def test_damaged_ledger_is_an_error_not_a_fresh_start(self):
        ledger = Ledger()
        add_run(ledger, "run-a", token=TOKEN)
        record = ledger.to_dict()["runs"][0]
        marker = {"id": "M1", "reason": "balance_drop", "account_label": "acct-one", "run_id": "run-a",
                  "t_wall": 1.0, "detail": "", "ack": None}
        bill = {"read_wall": 1.0, "gpu_usd": 0.1, "total_usd": 0.1, "cpu_usd": 0.0, "disk_usd": 0.0, "fee_usd": 0.0,
                "floor_usd": 0.0, "settled": False, "settled_read_wall": None}

        def doc(runs=(record,), markers=(), freeze=None, **top):
            return json.dumps({"runs": list(runs), "markers": list(markers), "freeze": freeze, **top})

        v04 = {key: record[key] for key in ("run_id", "arm", "model", "account_label", "approval_token",
                                            "projected_worst_usd", "observed_worst_usd", "status")}
        cases = {
            "not json": "{",
            "a v0.4 ledger": json.dumps({"runs": [{**v04, "billed_usd": None}]}),
            "a v0.4 record": doc(runs=[{**v04, "billed_usd": None}]),
            "extra top key": doc(extra=1),
            "missing markers": json.dumps({"runs": [], "freeze": None}),
            "not an object": "[]",
            "token used twice": doc(runs=[record, {**record, "run_id": "run-b"}]),
            "the v0.1 status word": doc(runs=[{**record, "status": "done"}]),
            "malformed token": doc(runs=[{**record, "approval_token": "has space"}]),
            "implausible rate": doc(runs=[{**record, "worst_rate_usd_s": 0.0}]),
            "observed_final not a bool": doc(runs=[{**record, "observed_final": 0}]),
            "bill with an extra key": doc(runs=[{**record, "bill": {**bill, "x": 1}}]),
            "negative bill": doc(runs=[{**record, "bill": {**bill, "gpu_usd": -1.0}}]),
            "settled without its read wall": doc(runs=[{**record, "bill": {**bill, "settled": True}}]),
            "unknown stop reason": doc(runs=[{**record, "stop_reason": "capacity"}]),
            "stop markers without a marker stop": doc(runs=[{**record, "stop_marker_ids": ["M1"]}], markers=[marker]),
            "stop marker not held": doc(runs=[{**record, "stop_reason": "marker", "stop_marker_ids": ["M2"]}],
                                        markers=[marker]),
            "empty waiver reason": doc(runs=[{**record, "waiver": {"t_wall": 1.0, "reason": " "}}]),
            "markers out of order": doc(markers=[{**marker, "id": "M2"}]),
            "unknown marker reason": doc(markers=[{**marker, "reason": "capacity"}]),
            "two bound_check_failed markers": doc(markers=[{**marker, "reason": "bound_check_failed"},
                                                           {**marker, "id": "M2", "reason": "bound_check_failed"}]),
            "ack without a reason": doc(markers=[{**marker, "ack": {"t_wall": 2.0, "reason": ""}}]),
            "freeze with a short commit": doc(freeze={"tag": "t", "tag_commit": "abc", "protocol_sha256": PROTO_A,
                                                      "run_id": "run-a", "t_wall": 1.0}),
            "freeze with an extra key": doc(freeze={"tag": "t", "tag_commit": COMMIT_A, "protocol_sha256": PROTO_A,
                                                    "run_id": "run-a", "t_wall": 1.0, "x": 1}),
        }
        for label, text in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as d:
                path = guards.ledger_path(d)
                path.write_text(text)
                with self.assertRaises(ValueError):
                    Ledger.load(path)

    def test_add_run_rules(self):
        ledger = Ledger()
        run = add_run(ledger, "run-a", token=TOKEN, projected=0.35, rate=RATE, reserve=0.06, wall=T0 + 5)
        self.assertEqual(
            (run["status"], run["observed_worst_usd"], run["observed_wall"], run["observed_final"], run["bill"],
             run["waiver"], run["stop_reason"], run["stop_marker_ids"], run["worst_rate_usd_s"], run["drain_reserve_usd"]),
            ("running", 0.0, T0 + 5, False, None, None, None, None, RATE, 0.06),
        )
        with self.assertRaises(ValueError):
            add_run(ledger, "run-a", token="ffffffffffff")
        for token in (TOKEN, TOKEN.upper(), f" {TOKEN} "):
            with self.subTest(token=token), self.assertRaises(NotAllowed):
                add_run(ledger, "run-b", token=token)
        bad = (
            {"projected": -1.0}, {"projected": math.nan}, {"rate": 0.0}, {"rate": RATE / 3600}, {"reserve": -0.1},
            {"wall": None}, {"wall": math.inf}, {"status": "done"}, {"token": "has space"},
        )
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                add_run(ledger, "run-b", **{"token": "ffffffffffff", **kwargs})
        for args in (("../x", "E1"), ("run-b", "")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                add_run(ledger, args[0], args[1], token="ffffffffffff")
        self.assertEqual(len(ledger.runs), 1)
        self.assertEqual(add_run(ledger, "run-p", token="eeeeeeeeeeee", status="planned")["status"], "planned")

    def test_update_run_rules(self):
        ledger = Ledger()
        add_run(ledger, "run-a", token=TOKEN)
        with self.assertRaises(KeyError):
            ledger.update_run("run-z", status="completed")
        for kwargs in ({"status": "finished"}, {"observed_worst_usd": math.nan}, {"observed_wall": -1.0},
                       {"observed_final": "yes"}, {"stop_reason": "capacity"}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                ledger.update_run("run-a", **kwargs)
        ledger.update_run("run-a", observed_worst_usd=0.20, observed_wall=T0 + 100)
        ledger.update_run("run-a", observed_worst_usd=0.05, observed_wall=T0 + 200)  # a dip: the bound can fall
        run = ledger.get_run("run-a")
        self.assertEqual((run["observed_worst_usd"], run["observed_wall"]), (0.20, T0 + 200))
        ledger.update_run("run-a", observed_final=True)
        ledger.update_run("run-a", observed_final=False)  # teardown --run finds it unfinished [L2]
        self.assertFalse(run["observed_final"])
        with self.assertRaises(ValueError):  # one bad argument and nothing changes
            ledger.update_run("run-a", observed_worst_usd=0.50, status="finished")
        self.assertEqual((run["observed_worst_usd"], run["status"]), (0.20, "running"))

    def test_statuses_only_move_forward(self):
        ledger = Ledger()
        add_run(ledger, "run-a", token=TOKEN, status="planned")
        ledger.update_run("run-a", status="running")
        with self.assertRaises(ValueError):
            ledger.update_run("run-a", status="planned")
        ledger.update_run("run-a", status="stopped")
        ledger.update_run("run-a", status="error")  # a later teardown may correct the terminal word
        for status in ("running", "planned"):
            with self.subTest(status=status), self.assertRaises(ValueError):
                ledger.update_run("run-a", status=status)

    def test_stop_reason_and_stop_markers_are_set_once(self):
        # AD44: stop_marker_ids only with stop reason marker, both set once.
        ledger = Ledger()
        add_run(ledger, "run-a", token=TOKEN)
        ledger.add_marker("teardown_incomplete", account_label="acct-one", run_id="run-x", t_wall=1.0)
        ledger.add_marker("production_changed", account_label="acct-one", run_id="run-y", t_wall=2.0)
        with self.assertRaises(ValueError):  # markers need the marker reason
            ledger.update_run("run-a", stop_reason="spend_cap", stop_marker_ids=["M1"])
        with self.assertRaises(ValueError):  # a marker the ledger does not hold
            ledger.update_run("run-a", stop_reason="marker", stop_marker_ids=["M9"])
        for ids in ([], "M1", ["M1", "M1"], ["m1"], [1]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                ledger.update_run("run-a", stop_reason="marker", stop_marker_ids=ids)
        self.assertIsNone(ledger.get_run("run-a")["stop_reason"])
        ledger.update_run("run-a", stop_reason="marker", stop_marker_ids=("M1", "M2"), status="stopped")
        ledger.update_run("run-a", stop_reason="marker", stop_marker_ids=["M1", "M2"])  # the same again: no-op
        with self.assertRaises(ValueError):
            ledger.update_run("run-a", stop_reason="spend_cap")
        with self.assertRaises(ValueError):
            ledger.update_run("run-a", stop_marker_ids=["M1"])
        run = ledger.get_run("run-a")
        self.assertEqual((run["stop_reason"], run["stop_marker_ids"]), ("marker", ["M1", "M2"]))
        add_run(ledger, "run-b", token="bbbbbbbbbbbb")
        ledger.update_run("run-b", stop_reason="marker")  # the ids may follow, once
        ledger.update_run("run-b", stop_marker_ids=["M2"])
        self.assertEqual(ledger.get_run("run-b")["stop_marker_ids"], ["M2"])
        add_run(ledger, "run-c", token="cccccccccccc")
        ledger.update_run("run-c", stop_reason="spend_cap")
        ledger.update_run("run-c", stop_reason="spend_cap")
        with self.assertRaises(ValueError):  # the first stop stays the run's stop
            ledger.update_run("run-c", stop_reason="error")
        self.assertEqual(ledger.get_run("run-c")["stop_reason"], "spend_cap")

    def test_token_reuse_is_detected(self):
        ledger = Ledger()
        self.assertFalse(ledger.token_used(TOKEN))
        add_run(ledger, "run-a", token=TOKEN)
        for token in (TOKEN, TOKEN.upper(), f" {TOKEN} "):
            with self.subTest(token=token):
                self.assertTrue(ledger.token_used(token))
        for token in ("ffffffffffff", "", None):
            with self.subTest(token=token):
                self.assertFalse(ledger.token_used(token))
        ledger.update_run("run-a", status="error")
        self.assertTrue(ledger.token_used(TOKEN))

    def test_two_processes_cannot_both_consume_a_token(self):
        with tempfile.TemporaryDirectory() as d:
            path = guards.ledger_path(d)
            with Ledger.transaction(path) as ledger:
                add_run(ledger, "run-a", token=TOKEN)
            with self.assertRaises(NotAllowed):
                with Ledger.transaction(path) as ledger:
                    add_run(ledger, "run-b", token=TOKEN)
            self.assertEqual([run["run_id"] for run in Ledger.load(path).runs], ["run-a"])

    def test_transaction_saves_only_on_success(self):
        with tempfile.TemporaryDirectory() as d:
            path = guards.ledger_path(d)
            with Ledger.transaction(path) as ledger:
                add_run(ledger, "run-a", token="aaaaaaaaaaaa")
            self.assertIsNotNone(Ledger.load(path).get_run("run-a"))
            with self.assertRaises(RuntimeError):
                with Ledger.transaction(path) as ledger:
                    add_run(ledger, "run-b", token="bbbbbbbbbbbb")
                    ledger.add_marker("balance_drop", account_label="acct-one", run_id="run-b", t_wall=1.0)
                    raise RuntimeError("driver crashed")
            loaded = Ledger.load(path)
            self.assertEqual((loaded.get_run("run-b"), loaded.markers), (None, []))

    def test_transaction_holds_an_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path = guards.ledger_path(d)
            with Ledger.transaction(path):
                with open(str(path) + ".lock", "a") as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with open(str(path) + ".lock", "a") as other:  # released afterwards
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


class AttemptTests(unittest.TestCase):
    """L5, AD18, AD44: attempt numbers keep rising; MAX_ATTEMPTS binds E2-E4 only, counting only
    counted attempts."""

    def test_attempts_count_runs_that_consumed_a_token(self):
        ledger = Ledger()
        add_run(ledger, "e2-krea-1", "E2", "krea")
        add_run(ledger, "e2-krea-2", "E2", "krea")
        ledger.update_run("e2-krea-2", status="stopped")
        add_run(ledger, "e2-krea-3", "E2", "krea", status="planned")
        add_run(ledger, "e2-qwen-1", "E2", "qwen")
        add_run(ledger, "e3-krea-1", "E3", "krea")
        self.assertEqual(ledger.attempts("E2", "krea"), 2)
        self.assertEqual(ledger.attempts("e2", "KREA"), 2)
        self.assertEqual((ledger.attempts("E2", "qwen"), ledger.attempts("E3", "krea"), ledger.attempts("E4", "krea")),
                         (1, 1, 0))
        ledger.update_run("e2-krea-3", status="running")
        self.assertEqual(ledger.attempts("E2", "krea"), 3)

    def test_next_attempt_limits_confirmatory_arms_only(self):
        ledger = Ledger()
        self.assertEqual(ledger.next_attempt("E2", "krea"), 1)
        add_run(ledger, "e2-krea-1", "E2", "krea")
        self.assertEqual(ledger.next_attempt("E2", "krea"), 2)
        add_run(ledger, "e2-krea-2", "E2", "krea")
        for arm in ("E2", "e2"):
            with self.subTest(arm=arm), self.assertRaises(NotAllowed):
                ledger.next_attempt(arm, "krea")
        self.assertEqual(ledger.next_attempt("E2", "qwen"), 1)
        for arm in ("E0", "E1"):  # pilot arms are limited by their caps only [AD18]
            for i in range(4):
                add_run(ledger, f"{arm.lower()}-schnell-{i}", arm, "schnell")
            with self.subTest(arm=arm):
                self.assertEqual(ledger.next_attempt(arm, "schnell"), 5)

    def test_marker_stops_naming_only_other_runs_do_not_count(self):
        ledger = Ledger()
        ledger.add_marker("bound_check_failed", account_label="acct-one", run_id="e1-schnell-0", t_wall=1.0)
        add_run(ledger, "e2-krea-1", "E2", "krea")
        ledger.update_run("e2-krea-1", status="stopped", stop_reason="marker", stop_marker_ids=["M1"])
        add_run(ledger, "e2-krea-2", "E2", "krea")
        ledger.update_run("e2-krea-2", status="stopped", stop_reason="pickup_stall")
        self.assertEqual((ledger.attempts("E2", "krea"), ledger.counted_attempts("E2", "krea")), (2, 1))
        self.assertEqual(ledger.next_attempt("E2", "krea"), 3)  # numbers keep rising; the limit counts 1
        add_run(ledger, "e2-krea-3", "E2", "krea")
        with self.assertRaises(NotAllowed):
            ledger.next_attempt("E2", "krea")

    def test_a_marker_stop_naming_its_own_run_or_without_ids_counts(self):
        ledger = Ledger()
        ledger.add_marker("balance_drop", account_label="acct-one", run_id="e2-krea-1", t_wall=1.0)
        ledger.add_marker("hour_bucket_alarm", account_label="acct-one", run_id="e1-schnell-0", t_wall=2.0)
        add_run(ledger, "e2-krea-1", "E2", "krea")
        ledger.update_run("e2-krea-1", status="stopped", stop_reason="marker", stop_marker_ids=["M1", "M2"])
        add_run(ledger, "e2-qwen-1", "E2", "qwen")
        ledger.update_run("e2-qwen-1", status="stopped", stop_reason="marker")  # its markers were never recorded
        self.assertEqual(ledger.counted_attempts("E2", "krea"), 1)
        self.assertEqual(ledger.counted_attempts("E2", "qwen"), 1)


# ---------------------------------------------------------------------------------------------
# Bills: amounts, floor, settlement, bound check, markers [L6, L7, L8, L12, AD17]


def bill_events():
    """A run's events for bill_floor, out of order, with a recovery_start in the middle."""
    def workers(t, rows, **extra):
        return {"type": "workers", "t_recv": t, "t_wall": t + 0.5, "http_status": extra.pop("http", 200),
                "workers": rows, "status_unreliable": extra.pop("unreliable", False), **extra}

    def w1(t):  # one container from t=50 on: its clock runs with the poll times [AD124]
        return clocked("w-1", "RUNNING", 50.0, t - 50.0)

    def w2(t):
        return clocked("w-2", "RUNNING", 300.0, t - 300.0)

    w3 = clocked("w-3", "RUNNING", 300.0, 30.0)
    events = [
        {"type": "run_start", "workers_max": 1},
        {"type": "job_done", "status": "COMPLETED", "exec_ms": 4000},
        {"type": "job_done", "status": "COMPLETED", "exec_ms": 6000},
        {"type": "job_done", "status": "FAILED", "exec_ms": 9000},
        {"type": "job_done", "status": "COMPLETED", "exec_ms": None},
        {"type": "job_done", "status": "COMPLETED"},
        workers(100, [w1(100)]),
        workers(130, [w1(130)]),                     # +30
        workers(160, [w1(160), wrow("w-9", "IDLE")]),  # +30
        workers(170, None, http=429),                # breaks the pair
        workers(180, [w1(180)]),
        {"type": "recovery_start"},
        workers(200, [w1(200)], phase="drain"),      # +20: all phases, the whole file
        workers(300, [w1(300)]),                     # 100 s apart: proves nothing
        workers(320, [w2(320)]),                     # another worker
        workers(340, [w2(340), w3]),                 # two RUNNING rows: status-unreliable
        workers(350, [w2(350)], unreliable=True),    # flagged unreliable by the driver
        workers(360, [w2(360)]),
        workers(380, [w2(380)]),                     # +20
        {"type": "workers", "http_status": 200, "workers": [w2(390)]},  # no time at all: skipped
    ]
    return list(reversed(events))


class BillTests(unittest.TestCase):
    def test_bill_amounts_validate(self):
        amounts = BillAmounts(1, 2, 0, 0.5, 0)
        self.assertEqual((amounts.gpu_usd, amounts.total_usd), (1.0, 2.0))
        for bad in ((-0.1, 1, 0, 0, 0), (math.nan, 1, 0, 0, 0), (True, 1, 0, 0, 0), ("1", 1, 0, 0, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BillAmounts(*bad)

    def test_record_bill_keeps_the_maximum_and_the_latest_read(self):
        # L12: each amount is the maximum over every read; a later read never lowers billed.
        ledger = Ledger()
        add_run(ledger, "run-a")
        first = ledger.record_bill("run-a", read_wall=T0 + 8000, amounts=BillAmounts(0.20, 0.25, 0.01, 0.04, 0.0),
                                   floor_usd=0.05, settled=False)
        self.assertEqual(first["settled_read_wall"], None)
        bill = ledger.record_bill("run-a", read_wall=T0 + 90000, amounts=BillAmounts(0.18, 0.30, 0.0, 0.02, 0.001),
                                  floor_usd=0.06, settled=True)
        self.assertEqual(bill, {"read_wall": T0 + 90000, "gpu_usd": 0.20, "total_usd": 0.30, "cpu_usd": 0.01,
                                "disk_usd": 0.04, "fee_usd": 0.001, "floor_usd": 0.06, "settled": True,
                                "settled_read_wall": T0 + 90000})
        bill = ledger.record_bill("run-a", read_wall=T0 + 95000, amounts=BillAmounts(0.21, 0.30, 0.0, 0.0, 0.0),
                                  floor_usd=0.07, settled=False)
        self.assertEqual((bill["settled"], bill["settled_read_wall"], bill["gpu_usd"], bill["floor_usd"]),
                         (True, T0 + 90000, 0.21, 0.07))  # settled is sticky
        with self.assertRaises(TypeError):
            ledger.record_bill("run-a", read_wall=T0, amounts={"gpu_usd": 1}, floor_usd=0.0, settled=False)
        with self.assertRaises(TypeError):
            ledger.record_bill("run-a", read_wall=T0, amounts=BillAmounts(0, 0, 0, 0, 0), floor_usd=0.0, settled=1)
        with self.assertRaises(KeyError):
            ledger.record_bill("run-z", read_wall=T0, amounts=BillAmounts(0, 0, 0, 0, 0), floor_usd=0.0, settled=False)

    def test_bill_floor_from_completed_execution_and_proven_running_time(self):
        floor = bill_floor(bill_events(), lowest_rate_usd_s=0.0005)
        self.assertEqual(floor, BillFloor(exec_s=10.0, running_s=100.0, floor_usd=0.05))
        only_exec = [{"type": "job_done", "status": "COMPLETED", "exec_ms": 40_000}]
        self.assertEqual(bill_floor(only_exec, lowest_rate_usd_s=0.0005).floor_usd, 0.02)
        self.assertEqual(bill_floor([], lowest_rate_usd_s=0.0005), BillFloor(0.0, 0.0, 0.0))
        for rate in (0.0, None, math.nan, 1e-7):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                bill_floor([], lowest_rate_usd_s=rate)

    def test_bill_floor_uses_the_run_s_workers_max(self):
        events = [{"type": "run_start", "workers_max": 2}] + [
            {"type": "workers", "t_recv": t, "http_status": 200, "status_unreliable": False,
             "workers": [clocked("w-1", "RUNNING", 0.0, t), clocked("w-2", "RUNNING", 5.0, t - 5.0)]} for t in (10, 40)
        ]
        self.assertEqual(bill_floor(events, lowest_rate_usd_s=0.001).running_s, 60.0)  # two workers, 30 s each
        self.assertEqual(bill_floor(events[1:], lowest_rate_usd_s=0.001).running_s, 0.0)  # default 1: unreliable

    def test_bill_below_floor(self):
        self.assertFalse(bill_below_floor(0.049, 0.05, any_completed=True))  # within the slack
        self.assertTrue(bill_below_floor(0.0489, 0.05, any_completed=False))
        self.assertTrue(bill_below_floor(0.0, 0.0, any_completed=True))  # a completed job billed nothing
        self.assertFalse(bill_below_floor(0.0, 0.0, any_completed=False))  # E0: nothing ran
        with self.assertRaises(TypeError):
            bill_below_floor(0.1, 0.0, any_completed="yes")
        with self.assertRaises(ValueError):
            bill_below_floor(math.nan, 0.0, any_completed=False)

    def test_bill_settled_conditions(self):
        state = make_state()
        kwargs = {"gpu_usd": 0.06, "floor_usd": 0.05, "any_completed": True}
        settled, why = bill_settled(state, read_wall=T0, **kwargs)
        self.assertFalse(settled)
        self.assertIn("proven deleted", why)
        state.add_created(BENCH_ID, BENCH_NAME, T0)
        state.mark_deleted(BENCH_ID, deleted_wall=T0 + 100, proof="delete_404_relist")
        due = T0 + 100 + constants.BILL_SETTLED_S
        settled, why = bill_settled(state, read_wall=due - 1, **kwargs)
        self.assertFalse(settled)
        self.assertIn(f"{constants.BILL_SETTLED_S:.0f} s", why)
        self.assertEqual(bill_settled(state, read_wall=due, **kwargs), (True, ""))
        settled, why = bill_settled(state, read_wall=due, gpu_usd=0.0485, floor_usd=0.05, any_completed=True)
        self.assertFalse(settled)
        self.assertIn("floor", why)
        self.assertFalse(bill_settled(state, read_wall=due, gpu_usd=0.0, floor_usd=0.0, any_completed=True)[0])
        self.assertTrue(bill_settled(state, read_wall=due, gpu_usd=0.0, floor_usd=0.0, any_completed=False)[0])
        with self.assertRaises(TypeError):
            bill_settled(state.to_dict(), read_wall=due, **kwargs)


class BoundCheckAndMarkerTests(unittest.TestCase):
    """L7, L8, AD17: the bound check, stop-everything markers and the two bill markers."""

    def test_bound_check_ok_and_failures(self):
        ledger = Ledger()
        add_run(ledger, "run-a")
        ledger.update_run("run-a", observed_worst_usd=0.50)
        self.assertTrue(ledger.bound_check_ok("run-a"))  # no bill yet
        ledger.record_bill("run-a", read_wall=T0, amounts=BillAmounts(0.51, 0.6, 0, 0, 0), floor_usd=0, settled=False)
        self.assertTrue(ledger.bound_check_ok("run-a"))  # 0.51 <= 0.50 + max(0.005, 0.01)
        add_run(ledger, "run-b")
        ledger.update_run("run-b", observed_worst_usd=0.10)
        ledger.record_bill("run-b", read_wall=T0, amounts=BillAmounts(0.106, 0.11, 0, 0, 0), floor_usd=0, settled=False)
        self.assertFalse(ledger.bound_check_ok(ledger.get_run("run-b")))  # 0.106 > 0.10 + 0.005: a preview fails too
        self.assertEqual(ledger.bound_check_failures(), ["run-b"])

    def test_markers_are_numbered_and_acknowledged_once(self):
        ledger = Ledger()
        first = ledger.add_marker("hour_bucket_alarm", account_label="acct-one", run_id="run-a", t_wall=T0,
                                  detail="run-a#0/2025-12-10T10:00:00.000Z")
        second = ledger.add_marker("teardown_incomplete", account_label="acct-two", run_id="run-b", t_wall=T0 + 1)
        self.assertEqual((first["id"], second["id"]), ("M1", "M2"))
        first["detail"] = "changed"  # a copy: the ledger is unchanged
        self.assertEqual(ledger.markers[0]["detail"], "run-a#0/2025-12-10T10:00:00.000Z")
        self.assertEqual([m["id"] for m in ledger.unacked_markers()], ["M1", "M2"])
        acked = ledger.ack_marker("M1", reason="checked the console; a known pre-pull", t_wall=T0 + 5)
        self.assertEqual(acked["ack"], {"t_wall": T0 + 5, "reason": "checked the console; a known pre-pull"})
        self.assertEqual([m["id"] for m in ledger.unacked_markers()], ["M2"])
        for reason in constants.MARKER_REASONS:
            with self.subTest(reason=reason):
                ledger.add_marker(reason, account_label="acct-one", run_id=f"run-{reason[:3]}", t_wall=T0)
        for kwargs in ({"reason": "capacity"}, {"run_id": "../x"}, {"account_label": ""}, {"t_wall": math.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ledger.add_marker(**{"reason": "balance_drop", "account_label": "acct-one", "run_id": "run-a",
                                     "t_wall": T0, **kwargs})

    def test_ack_refusals(self):
        ledger = Ledger()
        ledger.add_marker("balance_drop", account_label="acct-one", run_id="run-a", t_wall=T0)
        for marker_id, reason in (("M9", "a reason"), ("M1", ""), ("M1", "   "), ("M1", None)):
            with self.subTest(marker_id=marker_id, reason=reason), self.assertRaises(NotAllowed):
                ledger.ack_marker(marker_id, reason=reason, t_wall=T0)
        ledger.ack_marker("M1", reason="checked", t_wall=T0)
        with self.assertRaises(NotAllowed):
            ledger.ack_marker("M1", reason="again", t_wall=T0)

    def test_bill_markers_are_set_once_per_reason_and_run(self):
        ledger = Ledger()
        marker = ledger.bill_marker("bound_check_failed", account_label="acct-one", run_id="run-a", t_wall=T0,
                                    detail="read_wall 1 gpu 0.2 bound 0.1")
        self.assertEqual(marker["reason"], "bound_check_failed")
        self.assertIsNone(ledger.bill_marker("bound_check_failed", account_label="acct-one", run_id="run-a",
                                             t_wall=T0 + 1))
        ledger.ack_marker("M1", reason="amendment", t_wall=T0 + 2)  # acknowledged still counts
        self.assertIsNone(ledger.bill_marker("bound_check_failed", account_label="acct-one", run_id="run-a",
                                             t_wall=T0 + 3))
        self.assertIsNotNone(ledger.bill_marker("bill_below_floor", account_label="acct-one", run_id="run-a",
                                                t_wall=T0 + 4))
        self.assertIsNotNone(ledger.bill_marker("bound_check_failed", account_label="acct-one", run_id="run-b",
                                                t_wall=T0 + 5))
        self.assertTrue(ledger.has_marker("bill_below_floor", "run-a"))
        self.assertFalse(ledger.has_marker("bill_below_floor", "run-b"))
        self.assertEqual(len(ledger.markers), 3)
        with self.assertRaises(ValueError):
            ledger.bill_marker("balance_drop", account_label="acct-one", run_id="run-a", t_wall=T0)
        with self.assertRaises(NotAllowed):  # add_marker cannot add a second one either
            ledger.add_marker("bill_below_floor", account_label="acct-one", run_id="run-a", t_wall=T0)


# ---------------------------------------------------------------------------------------------
# Commitments [L2, L11, AD42, AD43, AD57, AD60]


class CommittedTests(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger()
        add_run(self.ledger, "run-a", projected=0.5, rate=0.0005, reserve=0.06, wall=T0)
        self.ledger.update_run("run-a", observed_worst_usd=0.2, observed_wall=T0)

    def committed(self, now=T0 + 1000, deletion=None):
        return self.ledger.committed_usd("run-a", now, last_deletion_wall=deletion)

    def finish(self, status="completed", final=True):
        self.ledger.update_run("run-a", status=status, observed_final=final)

    def bill(self, total, *, gpu=None, read_wall=T0 + 10_000, settled=False, floor=0.0):
        self.ledger.record_bill("run-a", read_wall=read_wall,
                                amounts=BillAmounts(total if gpu is None else gpu, total, 0, 0, 0),
                                floor_usd=floor, settled=settled)

    def test_a_live_run_counts_the_worst_case_until_now(self):
        # L2: max(projected, observed, billed, observed + rate x (T - observed_wall) + reserve)
        self.assertAlmostEqual(self.committed(T0 + 100), 0.5)  # 0.2 + 0.05 + 0.06 < projected
        self.assertAlmostEqual(self.committed(T0 + 1000), 0.2 + 0.5 + 0.06)
        self.assertAlmostEqual(self.committed(T0 - 50), 0.5)  # a clock before observed_wall adds nothing
        with self.assertRaises(KeyError):
            self.ledger.committed_usd("run-z", T0, last_deletion_wall=None)
        with self.assertRaises(ValueError):
            self.ledger.committed_usd("run-a", math.nan, last_deletion_wall=None)

    def test_f_is_the_largest_bound_recorded_by_the_runs_own_process_ad101(self):
        # AD101 (PROTOCOL 6, Commitments): F is the largest bound the run's own process recorded,
        # t_F the time of its latest update, so a dip in the live bound never lowers a commitment.
        self.ledger.update_run("run-a", observed_worst_usd=0.4, observed_wall=T0 + 100)
        self.ledger.update_run("run-a", observed_worst_usd=0.1, observed_wall=T0 + 300)
        run = self.ledger.get_run("run-a")
        self.assertEqual((run["observed_worst_usd"], run["observed_wall"]), (0.4, T0 + 300))
        self.assertAlmostEqual(self.committed(T0 + 1000), 0.4 + 0.0005 * 700 + 0.06)
        self.assertAlmostEqual(self.committed(T0 + 5000, deletion=T0 + 600), 0.4 + 0.0005 * 300 + 0.06)

    def test_the_last_deletion_ends_the_worst_case_term(self):
        self.assertAlmostEqual(self.committed(T0 + 5000, deletion=T0 + 800), 0.2 + 0.4 + 0.06)
        self.finish(status="error", final=False)  # a crash closed by teardown --run: same formula
        self.assertAlmostEqual(self.committed(T0 + 5000, deletion=T0 + 800), 0.66)

    def test_a_run_finalised_by_its_wrap_up_counts_observed_or_billed(self):
        self.finish()
        self.assertAlmostEqual(self.committed(), 0.2)  # its projection is released
        self.bill(0.3)
        self.assertAlmostEqual(self.committed(), 0.3)
        self.ledger.update_run("run-a", observed_final=False)  # teardown --run found it unfinished
        self.assertAlmostEqual(self.committed(T0 + 1000), 0.76)

    def test_a_settled_bill_releases_the_commitment_whoever_finalised_it(self):
        # AD42: billed + max(RELEASE_MIN_USD, 2%), never below the floor, finalised or not.
        self.finish(status="error", final=False)
        self.bill(0.3, settled=True, floor=0.05)
        self.assertAlmostEqual(self.committed(T0 + 99_999), 0.31)
        self.bill(1.0, settled=False, floor=1.5)  # the floor and a larger read
        self.assertAlmostEqual(self.committed(), 1.5)

    def test_a_settled_bill_failing_the_bound_check_keeps_the_observed_bound(self):
        self.finish()
        self.ledger.update_run("run-a", observed_worst_usd=0.5)
        self.bill(0.1, gpu=0.6, settled=True)  # gpu 0.6 > 0.5 + 0.01 fails; total 0.1 alone would release
        self.assertFalse(self.ledger.bound_check_ok("run-a"))
        self.assertAlmostEqual(self.committed(), 0.5)

    def test_the_waiver_branch_needs_observed_final(self):
        # AD57: a waiver never lowers a commitment.
        self.finish(status="stopped", final=True)
        self.assertAlmostEqual(self.committed(), 0.2)
        self.ledger.record_waiver("run-a", t_wall=T0 + 20_000, reason="the bill cannot be read",
                                  last_deletion_wall=T0 + 900)
        self.assertAlmostEqual(self.committed(), 0.5)  # max(projected, observed, billed)
        self.ledger.update_run("run-a", observed_final=False)
        self.assertAlmostEqual(self.committed(T0 + 1000), 0.76)  # the worst-case formula stays

    def test_a_waiver_counts_until_a_recorded_read_replaces_it_whatever_deletions_follow(self):
        self.finish(status="stopped", final=True)
        self.ledger.record_waiver("run-a", t_wall=T0 + 20_000, reason="unreadable", last_deletion_wall=T0 + 900)
        self.assertTrue(self.ledger.waiver_stands("run-a", last_deletion_wall=T0 + 900))
        # A re-open and a new deletion end the waiver for the gate only [AD58]...
        self.assertFalse(self.ledger.waiver_stands("run-a", last_deletion_wall=T0 + 30_000))
        self.assertAlmostEqual(self.committed(deletion=T0 + 30_000), 0.5)  # ...not for the commitment
        self.bill(0.25, read_wall=T0 + 19_000)  # a read recorded before the waiver does not replace it
        self.assertAlmostEqual(self.committed(), 0.5)
        self.bill(0.25, read_wall=T0 + 21_000)  # a later counted read replaces it
        self.assertAlmostEqual(self.committed(), 0.25)
        self.assertIsNotNone(self.ledger.get_run("run-a")["waiver"])  # kept for the history

    def test_a_waiver_never_lowers_a_commitment(self):
        for status, final in (("completed", True), ("stopped", True), ("error", False), ("running", False)):
            for bill in (None, 0.1, 0.9):
                with self.subTest(status=status, final=final, bill=bill):
                    ledger = Ledger()
                    add_run(ledger, "run-a", projected=0.5, wall=T0)
                    ledger.update_run("run-a", observed_worst_usd=0.2, observed_wall=T0, observed_final=final)
                    if status != "running":
                        ledger.update_run("run-a", status=status)
                    if bill is not None:
                        ledger.record_bill("run-a", read_wall=T0 + 9000, amounts=BillAmounts(bill, bill, 0, 0, 0),
                                           floor_usd=0.0, settled=False)
                    before = ledger.committed_usd("run-a", T0 + 1000, last_deletion_wall=T0 + 500)
                    ledger.record_waiver("run-a", t_wall=T0 + 20_000, reason="r", last_deletion_wall=T0 + 500)
                    after = ledger.committed_usd("run-a", T0 + 1000, last_deletion_wall=T0 + 500)
                    self.assertGreaterEqual(after, before)

    def test_sums_use_the_same_per_run_figure(self):
        # AD60: no commitment is released at arm level only.
        add_run(self.ledger, "run-b", "E2", "krea", projected=2.0)
        add_run(self.ledger, "run-c", "E2", "qwen", projected=1.0, wall=T0)
        self.ledger.update_run("run-c", observed_worst_usd=0.4, observed_final=True, status="stopped")
        self.ledger.record_waiver("run-c", t_wall=T0 + 9000, reason="r", last_deletion_wall=T0 + 100)
        deletions = {"run-a": T0 + 800, "run-c": T0 + 100}
        now = T0 + 1000
        per_run = {r: self.ledger.committed_usd(r, now, last_deletion_wall=deletions.get(r)) for r in ("run-a", "run-b", "run-c")}
        self.assertAlmostEqual(per_run["run-c"], 1.0)  # the waived run keeps its projection in its arm too
        self.assertAlmostEqual(self.ledger.global_committed_usd(now, deletions), sum(per_run.values()))
        self.assertAlmostEqual(self.ledger.arm_committed_usd("E2", now, deletions), per_run["run-b"] + per_run["run-c"])
        self.assertAlmostEqual(self.ledger.arm_committed_usd("e2", now, deletions, exclude_run_id="run-b"), 1.0)
        self.assertAlmostEqual(self.ledger.global_committed_usd(now, deletions, exclude_run_id="run-a"),
                               per_run["run-b"] + per_run["run-c"])


class FreezeRecordTests(unittest.TestCase):
    """AD1, AD49: the first E2-E4 run records the freeze; another tag or PROTOCOL.md hash is refused;
    a re-pointed tag commit alone is accepted and reported as moved."""

    def freeze(self, tag=constants.PROTOCOL_TAG, commit=COMMIT_A, protocol=PROTO_A):
        return {"tag": tag, "tag_commit": commit, "protocol_sha256": protocol, "tag_code_sha256": "5" * 64,
                "tag_code_files": {"s2zbench/labeller.py": "6" * 64}}

    def test_the_first_record_is_kept(self):
        ledger = Ledger()
        self.assertIsNone(ledger.freeze_record())
        self.assertIsNone(ledger.freeze_problem(self.freeze()))
        self.assertFalse(ledger.freeze_moved(self.freeze()))
        ledger.record_freeze(self.freeze(), run_id="e2-krea-1", t_wall=T0)
        record = {"tag": constants.PROTOCOL_TAG, "tag_commit": COMMIT_A, "protocol_sha256": PROTO_A,
                  "run_id": "e2-krea-1", "t_wall": T0}
        self.assertEqual(ledger.freeze_record(), record)
        ledger.record_freeze(self.freeze(commit=COMMIT_B), run_id="e2-qwen-1", t_wall=T0 + 1)
        self.assertEqual(ledger.freeze_record(), record)  # the first commit stays

    def test_a_re_pointed_tag_commit_is_accepted_and_moved(self):
        ledger = Ledger()
        ledger.record_freeze(self.freeze(), run_id="e2-krea-1", t_wall=T0)
        self.assertIsNone(ledger.freeze_problem(self.freeze(commit=COMMIT_B)))
        self.assertTrue(ledger.freeze_moved(self.freeze(commit=COMMIT_B)))
        self.assertFalse(ledger.freeze_moved(self.freeze()))
        self.assertFalse(ledger.freeze_moved(self.freeze(protocol=PROTO_B, commit=COMMIT_B)))

    def test_another_tag_or_protocol_is_refused_naming_the_recorded_commit(self):
        ledger = Ledger()
        ledger.record_freeze(self.freeze(), run_id="e2-krea-1", t_wall=T0)
        for other in (self.freeze(protocol=PROTO_B), self.freeze(tag="protocol-v1.1"),
                      self.freeze(tag="protocol-v1.1", commit=COMMIT_B)):
            with self.subTest(other=other):
                problem = ledger.freeze_problem(other)
                self.assertIsNotNone(problem)
                self.assertIn(COMMIT_A, problem)
                with self.assertRaises(NotAllowed):
                    ledger.record_freeze(other, run_id="e2-qwen-1", t_wall=T0 + 1)
        self.assertIn(COMMIT_A, ledger.freeze_problem(None))  # a confirmatory document without a freeze

    def test_freezes_are_validated(self):
        ledger = Ledger()
        for bad in ({**self.freeze(), "tag_commit": "abc"}, {**self.freeze(), "protocol_sha256": "Z" * 64},
                    {**self.freeze(), "tag": ""}, "protocol-v1.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.record_freeze(bad, run_id="e2-krea-1", t_wall=T0)
        with self.assertRaises(ValueError):
            ledger.record_freeze(None, run_id="e2-krea-1", t_wall=T0)
        with self.assertRaises(ValueError):
            ledger.record_freeze(self.freeze(), run_id="../x", t_wall=T0)
        self.assertIsNone(ledger.freeze_record())


class WaiverTests(unittest.TestCase):
    """AD43, AD58, AD66: a waiver opens the preview gate for the deletion it was made after, until
    a recorded read replaces it; record_waiver refuses while one stands."""

    D = T0 + 1000.0  # the run's last confirmed deletion

    def setUp(self):
        self.ledger = Ledger()
        add_run(self.ledger, "run-a")
        self.ledger.update_run("run-a", status="completed", observed_final=True)

    def test_waiver_stands_rules(self):
        stands = self.ledger.waiver_stands
        self.assertFalse(stands("run-a", last_deletion_wall=self.D))  # no waiver
        due = self.D + constants.BILL_SETTLE_S
        self.ledger.record_waiver("run-a", t_wall=due, reason="read failed", last_deletion_wall=self.D)
        self.assertTrue(stands("run-a", last_deletion_wall=self.D))
        self.assertTrue(stands(self.ledger.get_run("run-a"), last_deletion_wall=self.D))
        self.assertFalse(stands("run-a", last_deletion_wall=None))  # no confirmed deletion
        self.assertFalse(stands("run-a", last_deletion_wall=self.D + 1))  # a later deletion needs its own [AD58]
        self.ledger.record_bill("run-a", read_wall=due - 1, amounts=BillAmounts(0, 0, 0, 0, 0), floor_usd=0,
                                settled=False)
        self.assertTrue(stands("run-a", last_deletion_wall=self.D))  # a read before the waiver
        self.ledger.record_bill("run-a", read_wall=due, amounts=BillAmounts(0, 0, 0, 0, 0), floor_usd=0, settled=False)
        self.assertFalse(stands("run-a", last_deletion_wall=self.D))  # replaced by a counted read

    def test_a_waiver_made_too_soon_never_stands(self):
        self.ledger.record_waiver("run-a", t_wall=self.D + 60, reason="too soon", last_deletion_wall=self.D)
        self.assertFalse(self.ledger.waiver_stands("run-a", last_deletion_wall=self.D))

    def test_record_waiver_refuses_while_a_waiver_stands(self):
        # AD66
        due = self.D + constants.BILL_SETTLE_S
        self.ledger.record_waiver("run-a", t_wall=due, reason="first", last_deletion_wall=self.D)
        with self.assertRaises(NotAllowed):
            self.ledger.record_waiver("run-a", t_wall=due + 10, reason="second", last_deletion_wall=self.D)
        self.assertEqual(self.ledger.get_run("run-a")["waiver"], {"t_wall": due, "reason": "first"})

    def test_a_waiver_that_no_longer_stands_is_replaced(self):
        due = self.D + constants.BILL_SETTLE_S
        self.ledger.record_waiver("run-a", t_wall=due, reason="first", last_deletion_wall=self.D)
        later = self.D + 50_000  # re-opened and deleted again: the first waiver covers the first deletion only
        self.ledger.record_waiver("run-a", t_wall=later + constants.BILL_SETTLE_S, reason="second",
                                  last_deletion_wall=later)
        self.assertEqual(self.ledger.get_run("run-a")["waiver"]["reason"], "second")
        self.assertTrue(self.ledger.waiver_stands("run-a", last_deletion_wall=later))

    def test_record_waiver_refusals(self):
        for reason in ("", "  ", None):
            with self.subTest(reason=reason), self.assertRaises(NotAllowed):
                self.ledger.record_waiver("run-a", t_wall=T0, reason=reason, last_deletion_wall=self.D)
        with self.assertRaises(KeyError):
            self.ledger.record_waiver("run-z", t_wall=T0, reason="r", last_deletion_wall=self.D)
        with self.assertRaises(ValueError):
            self.ledger.record_waiver("run-a", t_wall=math.nan, reason="r", last_deletion_wall=self.D)
        self.assertIsNone(self.ledger.get_run("run-a")["waiver"])


# ---------------------------------------------------------------------------------------------
# Quota and spend rate (v0.4, kept)


class QuotaTests(unittest.TestCase):
    LIMITS = {"spendRate": {"limit": 80.0, "current": 0.0}, "serverlessWorkers": {"limit": 5}}

    def test_fits_exactly(self):
        rows = inventory((PROD_A, "p-one", 1), (PROD_B, "p-two", 1), ("other-1", "o-one", 2))
        report = quota_check(rows, self.LIMITS, 1)
        self.assertEqual(
            report,
            {"used": 4, "bench_used": 0, "new_max": 1, "limit": 5, "limit_source": "account", "free_after": 0},
        )

    def test_over_limit_has_a_clear_message(self):
        rows = inventory((PROD_A, "p-one", 1), (PROD_B, "p-two", 1), ("other-1", "o-one", 2), (BENCH_ID, BENCH_NAME, 1))
        with self.assertRaises(NotAllowed) as cm:
            quota_check(rows, self.LIMITS, 1)
        message = str(cm.exception)
        for part in ("5 of 5", "1 of them on s2zb-", "5 + 1 > 5", "never lower a production"):
            self.assertIn(part, message)
        self.assertNotIn(PROD_A, message)

    def test_zero_max_endpoints_hold_no_slot(self):
        rows = inventory((PROD_A, "p-one", 0), (BENCH_ID, BENCH_NAME, 0))
        self.assertEqual(quota_check(rows, {"serverlessWorkers": {"limit": 1}}, 1)["free_after"], 0)

    def test_unknown_limit_needs_an_explicit_default(self):
        rows = inventory((PROD_A, "p-one", 1))
        for limits in ({"serverlessWorkers": {"limit": None}}, {}, None):
            with self.subTest(limits=limits), self.assertRaises(NotAllowed):
                quota_check(rows, limits, 1)
        report = quota_check(rows, {"serverlessWorkers": {"limit": None}}, 1, default_limit=5)
        self.assertEqual((report["limit"], report["limit_source"]), (5, "default"))

    def test_counts_are_type_exact(self):
        good = inventory((PROD_A, "p-one", 1))
        for rows in (inventory((PROD_A, "p-one", True)), inventory((PROD_A, "p-one", -1)),
                     inventory((PROD_A, "p-one", 1.0)), [{"id": PROD_A, "name": "p-one"}]):
            with self.subTest(rows=rows), self.assertRaises(NotAllowed):
                quota_check(rows, self.LIMITS, 1)
        for limit in ("5", 5.0, True, -1):
            with self.subTest(limit=limit), self.assertRaises(NotAllowed):
                quota_check(good, {"serverlessWorkers": {"limit": limit}}, 1)
        for new_max in (True, -1, 1.0):
            with self.subTest(new_max=new_max), self.assertRaises(ValueError):
                quota_check(good, self.LIMITS, new_max)


class SpendRateTests(unittest.TestCase):
    RATE_1024 = 1 / 1024  # USD/s; x 3600 = 3.515625 USD/h, exactly representable

    def test_a_null_limit_is_a_no_op(self):
        limits = {"spendRate": {"limit": None, "current": 12.0}, "serverlessWorkers": {"limit": 5}}
        report = spend_rate_check(limits, RATE)
        self.assertFalse(report["checked"])
        self.assertIsNone(report["ceiling_usd_h"])
        self.assertAlmostEqual(report["added_usd_h"], RATE * 3600)

    def test_within_eighty_percent_passes(self):
        report = spend_rate_check({"spendRate": {"limit": 80.0, "current": 60.0}}, RATE)
        self.assertTrue(report["checked"])
        self.assertAlmostEqual(report["added_usd_h"], 1.8)
        self.assertAlmostEqual(report["ceiling_usd_h"], 64.0)
        self.assertAlmostEqual(report["headroom_usd_h"], 2.2)

    def test_the_ceiling_is_inclusive_and_above_it_is_refused(self):
        added = self.RATE_1024 * 3600
        self.assertEqual(added, 3.515625)
        spend_rate_check({"spendRate": {"limit": 80.0, "current": 64.0 - added}}, self.RATE_1024)
        with self.assertRaises(NotAllowed) as cm:
            spend_rate_check({"spendRate": {"limit": 80.0, "current": 64.0 - added + 0.5}}, self.RATE_1024)
        self.assertIn("80% of the limit", str(cm.exception))

    def test_new_max_scales_the_added_rate(self):
        limits = {"spendRate": {"limit": 80.0, "current": 0.0}}
        self.assertEqual(spend_rate_check(limits, self.RATE_1024, new_max=0)["added_usd_h"], 0.0)
        self.assertEqual(spend_rate_check(limits, self.RATE_1024, new_max=2)["added_usd_h"], 7.03125)
        with self.assertRaises(NotAllowed):  # 19 workers x 3.52 > 64
            spend_rate_check(limits, self.RATE_1024, new_max=19)

    def test_unknown_or_invalid_limits_are_refused(self):
        cases = ({}, None, {"spendRate": None}, {"spendRate": {}}, {"spendRate": {"current": 1.0}},
                 {"spendRate": {"limit": "80"}}, {"spendRate": {"limit": -1}}, {"spendRate": {"limit": 80.0}},
                 {"spendRate": {"limit": 80.0, "current": None}}, {"spendRate": {"limit": 80.0, "current": math.nan}})
        for limits in cases:
            with self.subTest(limits=limits), self.assertRaises(NotAllowed):
                spend_rate_check(limits, RATE)

    def test_bad_arguments(self):
        limits = {"spendRate": {"limit": 80.0, "current": 0.0}}
        for rate in (0, RATE / 3600, None, math.inf):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                spend_rate_check(limits, rate)
        for new_max in (True, -1, 1.0):
            with self.subTest(new_max=new_max), self.assertRaises(ValueError):
                spend_rate_check(limits, RATE, new_max)


# ---------------------------------------------------------------------------------------------
# SpendGuard: setup, the job term, the worker term, polls [S1-S4, S10]


class SpendGuardSetupTests(unittest.TestCase):
    def test_bad_inputs_rejected(self):
        clock = FakeClock()
        base = {"allowed_types": (A40,), "idle_timeout_s": 5.0, "clock": clock}
        for args, kwargs in (
            ((math.nan, RATE), {}), ((math.inf, RATE), {}), ((1.0, 0), {}), ((1.0, RATE / 3600), {}),
            ((1.0, None), {}), ((1.0, RATE), {"idle_timeout_s": -1.0}), ((1.0, RATE), {"idle_timeout_s": None}),
            ((1.0, RATE), {"workers_max": 0}), ((1.0, RATE), {"workers_max": True}),
            ((1.0, RATE), {"workers_max": 1.0}),
            ((1.0, RATE), {"allowed_types": ()}), ((1.0, RATE), {"allowed_types": ("",)}),
            ((1.0, RATE), {"drain_reserve_s": math.nan}), ((1.0, RATE), {"drain_reserve_s": -1.0}),
            ((1.0, RATE), {"drain_reserve_s": True}), ((1.0, RATE), {"drain_reserve_s": "120"}),
            ((1.0, RATE), {"scale_down_stop_s": math.nan}), ((1.0, RATE), {"scale_down_stop_s": -1.0}),
            ((1.0, RATE), {"scale_down_stop_s": True}), ((1.0, RATE), {"scale_down_stop_s": "300"}),
            ((1.0, RATE), {"uptime_lag_s": -1.0}), ((1.0, RATE), {"uptime_lag_s": None}),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                SpendGuard(*args, **{**base, **kwargs})
        for kwargs in ({"allowed_types": A40}, {"clock": None}, {"clock": object()}, {"bill_initializing": "true"},
                       {"bill_initializing": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                SpendGuard(1.0, RATE, **{**base, **kwargs})
        with self.assertRaises(TypeError):  # idle timeout and clock are required keywords
            SpendGuard(1.0, RATE, allowed_types=(A40,))  # type: ignore[call-arg]
        spend = SpendGuard(1.0, RATE, **base)
        self.assertEqual((spend.scale_down_stop_s, spend.bill_initializing, spend.uptime_lag_s),
                         (None, True, constants.UPTIME_LAG_S))
        self.assertEqual((spend.idle_start, spend.closed_out, spend.teardown_begun, spend.unknown_fate, spend.job_open),
                         (None, False, False, False, False))

    def test_bad_call_arguments_change_nothing(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        for interval in (math.nan, None, math.inf, "5", True):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                spend.add_worker_poll([], interval)
        for workers in ("RUNNING", {"workers": None}, 42):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                spend.add_worker_poll(workers, 5.0)
        for t_poll in (math.nan, "1", True):
            with self.subTest(t_poll=t_poll), self.assertRaises(ValueError):
                spend.add_worker_poll([], 5.0, t_poll=t_poll)
        with self.assertRaises(ValueError):
            spend.add_worker_poll([], 5.0, phase="teardown")
        for value in (math.nan, -1.0, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    spend.preflight(value)
                with self.assertRaises(ValueError):
                    spend.admit(value)
                with self.assertRaises(ValueError):
                    spend.open_job(value, t_ans=T0, job_id="j")
        for value in (math.nan, math.inf, -1.0, None, True, "5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    spend.mark_idle(value)
                with self.assertRaises(ValueError):
                    spend.close_out(value)
        self.assertEqual((spend.polls, spend.observed_usd, spend.last_view), (0, 0.0, None))

    def test_spend_stop_carries_a_known_reason(self):
        self.assertIs(guards.STOP_REASONS, constants.STOP_REASONS)
        for reason in constants.STOP_REASONS:
            with self.subTest(reason=reason):
                self.assertEqual(SpendStop(reason).reason, reason)
        with self.assertRaises(ValueError):
            SpendStop("over_budget")
        stop = SpendStop("spend_cap", "observed $2.50 reached the cap $2.50")
        self.assertEqual(str(stop), "spend_cap: observed $2.50 reached the cap $2.50")
        self.assertEqual(str(SpendStop("signal")), "signal")
        copy = pickle.loads(pickle.dumps(stop))
        self.assertEqual((copy.reason, copy.detail), (stop.reason, stop.detail))

    def test_module_copies_are_the_shared_constants(self):
        self.assertIs(guards.KNOWN_WORKER_STATUSES, constants.KNOWN_WORKER_STATUSES)
        self.assertIs(guards.BILLED_POSSIBLE_STATUSES, constants.BILLED_STATUSES)
        self.assertFalse(hasattr(guards, "billed_possible_workers"))  # rows are classified in workerstate only


class JobTermTests(unittest.TestCase):
    """S5: J counts each closed job's max(0, delay - credit) + exec + idle, plus the open job; the
    rounding second per job (v0.4) stays."""

    def close(self, spend, delay_ms, exec_ms, **facts):
        return spend.close_job(JobFacts(delay_ms=delay_ms, exec_ms=exec_ms, **facts))

    def test_a_closed_job_counts_delay_execution_and_idle(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        spend.open_job(clock.time(), t_ans=clock.time(), job_id="job-1")
        self.assertEqual(self.close(spend, 3000, 2000), 1.375)  # (3 + 2 + 5 + 1 rounding) s x 0.125
        self.assertEqual((spend.job_usd, spend.basis, spend.job_open), (1.25, "jobs", False))

    def test_check_stops_when_the_cap_is_reached(self):
        clock = FakeClock()
        spend = make_spend(cap=2.5, clock=clock)
        self.assertEqual(spend.basis, "none")
        spend.check()
        for delay, exec_ms in ((3000, 2000), (3000, 0)):
            spend.open_job(clock.time(), t_ans=clock.time(), job_id="j")
            self.close(spend, delay, exec_ms)
        self.assertEqual(spend.observed_usd, 2.5)  # (10 + 8 + 2) s x 0.125: reaching the cap is enough
        with self.assertRaises(SpendStop) as cm:
            spend.check()
        self.assertEqual(cm.exception.reason, "spend_cap")
        self.assertIn("reached the cap", cm.exception.detail)

    def test_the_open_job_grows_with_the_clock(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        self.assertEqual(spend.open_usd, 0.0)
        spend.open_job(clock.time(), t_ans=clock.time(), job_id="job-1")
        self.assertEqual(spend.open_usd, 0.625)  # the idle tail alone
        clock.advance(10)
        self.assertEqual(spend.open_usd, 1.875)
        self.assertEqual((spend.observed_usd, spend.basis), (2.0, "jobs"))  # + the open job's rounding second
        with self.assertRaises(ValueError):  # one job at a time
            spend.open_job(clock.time(), t_ans=clock.time(), job_id="job-2")
        self.close(spend, 10_000, 0)
        self.assertEqual(self.close(spend, 1, 1), spend.observed_usd)  # no job open: a no-op
        self.assertEqual(spend.open_usd, 0.0)

    def test_open_job_arguments(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        with self.assertRaises(ValueError):  # the answer cannot come before the request
            spend.open_job(clock.time(), t_ans=clock.time() - 0.5, job_id="j")
        for job_id in ("", None, 7):
            with self.subTest(job_id=job_id), self.assertRaises(ValueError):
                spend.open_job(clock.time(), t_ans=clock.time(), job_id=job_id)
        self.assertFalse(spend.job_open)
        with self.assertRaises(TypeError):
            spend.close_job((1000, 1000))

    def test_a_stuck_job_alone_reaches_the_cap_while_polls_fail(self):
        clock = FakeClock()
        spend = make_spend(cap=2.5, clock=clock)
        spend.open_job(clock.time(), t_ans=clock.time(), job_id="j")
        clock.advance(13)  # (13 + 5 + 1 rounding) x 0.125 = $2.375
        spend.check()
        clock.advance(1)
        with self.assertRaises(SpendStop):
            spend.check()

    def test_job_facts_validate(self):
        JobFacts(delay_ms=1, exec_ms=0, worker_id="w-1", new_process=False, pickup_wall=T0, proc_start_wall=T0,
                 end_wall=T0)
        for kwargs in ({"delay_ms": -1}, {"delay_ms": math.nan}, {"exec_ms": None}, {"worker_id": ""},
                       {"worker_id": 7}, {"pickup_wall": math.inf}, {"end_wall": "1"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                JobFacts(**{"delay_ms": 1, "exec_ms": 1, **kwargs})
        with self.assertRaises(TypeError):
            JobFacts(delay_ms=1, exec_ms=1, new_process=1)

    def test_rounding_one_second_per_closed_job_plus_the_open_one(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        for _ in range(3):
            spend.open_job(clock.time(), t_ans=clock.time(), job_id="j")
            self.close(spend, 0, 0)
        self.assertEqual(spend.rounding_usd, 3 * constants.ROUNDING_S * RATE8)
        spend.open_job(clock.time(), t_ans=clock.time(), job_id="j")
        self.assertEqual(spend.rounding_usd, 4 * constants.ROUNDING_S * RATE8)
        spend.add_worker_poll([running()], 40.0)  # W = $5.00; the rounding goes on top of it too
        self.assertEqual((spend.observed_usd, spend.basis), (5.0 + 0.5, "workers"))


class WorkerTermTests(unittest.TestCase):
    """S1, S2, S4: n = min(possibly-billing rows, workers_max) at a usable poll, workers_max at a
    failed or status-unreliable one; each interval at max(n_prev, n)."""

    def test_rows_are_classified_by_status_and_container_clock(self):
        clock = FakeClock()
        t = clock.time()
        rows = [
            wrow("w-1", "RUNNING"),                     # billing by status
            wrow("w-2", "IDLE"),                        # parked: no clock, never up
            wrow("w-3", "IDLE", ct=t - 10),             # up
            wrow("w-4", "INITIALIZING", ct=t - 10),     # up: billing only with bill_initializing
            wrow("w-5", "INITIALIZING", ct=t - 100),    # not up
            wrow("w-6", "THROTTLED", ct=t - 30),        # up: billing although never awake [AD35]
            wrow("w-7", "SOMETHING_NEW"),               # unknown status
            {"id": "w-8"},                              # no status
            wrow("w-9", "IDLE", ct=t, started_only=True),  # startedAt alone is no clock
        ]
        strict = make_spend(clock=clock, workers_max=10)
        view = strict.add_worker_poll(rows, 2.0, t_poll=t)
        self.assertIsInstance(view, workerstate.PollView)
        self.assertEqual((view.n_billing, set(view.billing_ids)), (6, {"w-1", "w-3", "w-4", "w-6", "w-7", "w-8"}))
        self.assertEqual(strict.worker_usd, 6 * 2.0 * RATE8)
        loose = make_spend(clock=clock, workers_max=10, bill_initializing=False)
        self.assertEqual(loose.add_worker_poll(rows, 2.0, t_poll=t).n_billing, 5)
        lagged = make_spend(clock=clock, workers_max=10, uptime_lag_s=5.0)
        self.assertEqual(lagged.add_worker_poll(rows, 2.0, t_poll=t).n_billing, 3)  # only status-billing rows

    def test_parked_rows_flapping_without_a_clock_add_nothing(self):
        spend = make_spend()
        for i in range(120):
            state = ("IDLE", "THROTTLED", "INITIALIZING")[i % 3]
            spend.add_worker_poll([wrow("parked-1", state), wrow("parked-2", "IDLE")], 30.0)
        self.assertEqual(spend.worker_usd, 0.0)

    def test_each_interval_is_charged_at_the_larger_count_of_its_ends(self):
        spend = make_spend()
        spend.add_worker_poll([wrow("w-1", "RUNNING")], 10.0)  # first poll: its own count
        spend.add_worker_poll([], 10.0)  # the worker gone: still charged for this interval
        spend.add_worker_poll([], 10.0)
        self.assertEqual(spend.worker_usd, 20 * RATE8)

    def test_failed_and_status_unreliable_polls_count_workers_max(self):
        spend = make_spend(workers_max=2)
        spend.add_worker_poll(None, 10.0)
        three_running = [wrow(f"w-{i}", "RUNNING") for i in range(3)]
        view = spend.add_worker_poll(three_running, 10.0)
        self.assertEqual((view.ok, view.reliable, view.usable), (True, False, False))
        self.assertEqual(spend.worker_usd, 2 * 20 * RATE8)
        capped = make_spend(workers_max=1)
        capped.add_worker_poll([wrow("w-1", "RUNNING"), wrow("w-2", "IDLE", ct=FakeClock().time())], 8.0)
        self.assertEqual(capped.worker_usd, 1.0)  # min(2, workers_max)

    def test_a_negative_interval_from_a_wall_step_is_charged_nothing(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        spend.add_worker_poll([wrow("w-1", "RUNNING")], 10.0)
        spend.add_worker_poll([wrow("w-1", "RUNNING")], -10.0, t_poll=clock.time() - 10)
        self.assertEqual((spend.worker_usd, spend.polls), (10 * RATE8, 2))

    def test_gpu_type_rule_on_usable_polls(self):
        for status in ("RUNNING", "UNHEALTHY", "running"):
            with self.subTest(status=status):
                spend = make_spend()
                with self.assertRaises(SpendStop) as cm:
                    spend.add_worker_poll([running(A6000, status)], 5.0)
                self.assertEqual(cm.exception.reason, "unexpected_gpu")
                self.assertIn(A6000, cm.exception.detail)
                self.assertNotIn("worker-xyz-001", str(cm.exception))
                self.assertEqual(spend.worker_usd, 5 * RATE8)  # counted before the stop
                self.assertEqual(spend.last_view.n_running, 1 if status != "UNHEALTHY" else 0)
        with self.assertRaises(SpendStop):  # never a substring match
            make_spend().add_worker_poll([running("NVIDIA A40 PCIe")], 5.0)
        unreliable = make_spend()  # v0.5: a status-unreliable poll fires no rule
        unreliable.add_worker_poll([running(A6000, worker_id="a"), running(A6000, worker_id="b")], 5.0)
        self.assertEqual(unreliable.take_deviations()[0]["kind"], "status_unreliable")

    def test_rows_without_a_gpu_type_or_on_other_types_are_deviations(self):
        spend = make_spend()
        spend.add_worker_poll([{"status": "RUNNING"}], 5.0)
        self.assertEqual([d["kind"] for d in spend.take_deviations()], ["gpu_unreported"])
        rows = [running(A6000, "IDLE", worker_id="p1"), running(A6000, "THROTTLED", worker_id="p2"),
                running(A6000, "INITIALIZING", worker_id="p3"), running(A40)]
        spend.add_worker_poll(rows, 8.0)
        deviations = spend.take_deviations()
        self.assertEqual(sorted(d["worker_id"] for d in deviations), ["p1", "p2", "p3"])
        self.assertEqual({d["kind"] for d in deviations}, {"gpu_outside_allowed"})
        for d in deviations:
            self.assertNotIn(d["worker_id"], d["detail"])
        spend.add_worker_poll(rows, 8.0)
        self.assertEqual(spend.take_deviations(), [])  # once per worker and kind
        blind = make_spend(allowed=("NVIDIA A40", "NVIDIA L40S"))
        blind.add_worker_poll([running("nvidia  a40")], 1.0)  # case-blind, whitespace collapsed
        self.assertEqual(blind.take_deviations(), [])


class PollClassTests(unittest.TestCase):
    """S3: status-unreliable polls count as failed; one status_unreliable deviation per unbroken
    stretch; one billing_rows_over_max per run, later ones counted; the poll counters."""

    def test_status_unreliable_once_per_unbroken_stretch(self):
        spend = make_spend()
        two = [wrow("w-1", "RUNNING"), wrow("w-2", "RUNNING")]
        for rows in (two, two, None, two, [], two):  # a failed poll neither continues nor ends a stretch
            spend.add_worker_poll(rows, 5.0)
        deviations = spend.take_deviations()
        self.assertEqual([d["kind"] for d in deviations], ["status_unreliable", "status_unreliable"])
        self.assertIn("2 RUNNING rows", deviations[0]["detail"])
        self.assertIsNone(deviations[0]["worker_id"])
        self.assertEqual((spend.polls, spend.failed_polls, spend.unreliable_polls), (6, 1, 4))

    def test_billing_rows_over_max_logged_once_then_counted(self):
        clock = FakeClock()
        spend = make_spend(clock=clock)
        over = [wrow("w-1", "RUNNING"), wrow("w-2", "IDLE", ct=clock.time())]
        for _ in range(3):
            view = spend.add_worker_poll(over, 5.0, t_poll=clock.time())
            self.assertTrue(view.usable)
        deviations = spend.take_deviations()
        self.assertEqual([d["kind"] for d in deviations], ["billing_rows_over_max"])
        self.assertEqual(spend.over_max_polls, 2)
        self.assertEqual(spend.worker_usd, 15 * RATE8)  # never more than workers_max per poll

    def test_the_guard_s_history_holds_usable_polls_only(self):
        # AD7: an IDLE row is advancing against the latest usable poll at least 40 s earlier; a
        # status-unreliable poll is never that comparison poll.
        d = Driven()
        d.poll([wrow("w-1", "IDLE", ct=d.t + 5)], step=10)  # t+10: ct t+5
        d.poll([wrow("w-1", "IDLE", ct=d.t + 990), wrow("x", "RUNNING"), wrow("y", "RUNNING")], step=10)  # unreliable
        view = d.poll([wrow("w-1", "IDLE", ct=d.t + 55)], step=45)
        self.assertEqual(view.awake_ids, ("w-1",))  # compared with the first poll, not the unreliable one

    def test_advancing_compares_with_a_poll_that_listed_the_same_worker_id_ad101(self):
        # AD101 (PROTOCOL 3.2): the comparison poll is the latest usable poll at least 40 s earlier
        # that listed the same worker id; a usable poll that does not list it is no comparison.
        d = Driven()
        d.poll([wrow("w-1", "IDLE", ct=d.t + 5)], step=10)  # T0+10: w-1's clock at T0+5
        d.poll([wrow("w-2", "IDLE")], step=35)  # T0+45: usable, without w-1
        view = d.poll([wrow("w-1", "IDLE", ct=d.t + 40)], step=45)  # T0+90: compared with T0+10, not T0+45
        self.assertEqual(view.awake_ids, ("w-1",))
        # The latest such poll decides even when it showed no clock and an older one did.
        d = Driven()
        d.poll([wrow("w-1", "IDLE", ct=d.t + 5)], step=10)  # T0+10: a clock
        d.poll([wrow("w-1", "IDLE")], step=20)  # T0+30: listed without a clock
        d.poll([wrow("w-2", "IDLE")], step=20)  # T0+50: without w-1
        view = d.poll([wrow("w-1", "IDLE", ct=d.t + 25)], step=30)  # T0+80: compared with T0+30
        self.assertEqual(view.awake_ids, ())


# ---------------------------------------------------------------------------------------------
# Credit [S5, AD8, AD9, AD41]


class CreditTests(unittest.TestCase):
    """S5 live credit: an interval between two clean usable polls after t_ans, at most 90 s apart,
    confirmed by a clean poll at least 30 s after its end; a possibly-billing row (or a
    status-unreliable poll [AD8]) ends the job's credit for good."""

    def test_a_capacity_wait_is_credited_once_confirmed_30_s_later(self):
        d = Driven()
        d.open()
        d.polls([], 12)  # t = 5 ... 60
        self.assertEqual((d.spend.credit_s, d.spend.pending_credit_s), (25.0, 30.0))
        self.assertEqual(d.spend.open_usd, (60 - 25 + 5) * RATE8)  # pending credit is never subtracted
        snap = d.spend.snapshot()
        self.assertEqual((snap["credit_s"], snap["pending_credit_s"]), (25.0, 30.0))

    def test_credit_starts_no_earlier_than_t_ans(self):
        d = Driven()
        d.open(t_ans_offset=12)
        d.polls([], 12)
        self.assertEqual((d.spend.credit_s, d.spend.pending_credit_s), (15.0, 30.0))

    def test_a_possibly_billing_row_ends_the_credit_but_confirmed_intervals_stay(self):
        d = Driven()
        d.open()
        d.polls([], 8)  # by t=40, (5, 10) is confirmed
        d.poll([wrow("w-1", "RUNNING")])
        d.polls([], 20)
        self.assertEqual((d.spend.credit_s, d.spend.pending_credit_s), (5.0, 0.0))

    def test_a_status_unreliable_poll_ends_the_credit_for_good(self):
        # AD8: unlike a failed poll, which only breaks the chain.
        unreliable, failed = Driven(), Driven()
        for d, bad in ((unreliable, [wrow("a", "RUNNING"), wrow("b", "RUNNING")]), (failed, None)):
            d.open()
            d.polls([], 8)
            d.poll(bad)
            d.polls([], 9)  # t = 50 ... 90
        self.assertEqual(unreliable.spend.credit_s, 5.0)
        self.assertEqual(failed.spend.credit_s, 15.0)

    def test_polls_further_apart_than_the_max_poll_gap_prove_nothing(self):
        d = Driven()
        d.open()
        d.poll([], step=5)
        d.poll([], step=95)  # t=100: 95 s after the last poll
        d.poll([], step=40)  # t=140: (100, 140)
        d.poll([], step=35)  # t=175: confirms (100, 140)
        self.assertEqual(d.spend.credit_s, 40.0)

    def test_a_backward_wall_step_breaks_the_chain(self):
        d = Driven()
        d.open()
        d.polls([], 3)  # 5, 10, 15
        d.clock.advance(-8)  # t = 7: the wall clock stepped back
        d.spend.add_worker_poll([], 0.0, t_poll=d.t)
        for _ in range(8):
            d.poll([])  # 12 ... 47
        # (7, 12) and (12, 17) are confirmed by 47; (5, 10) and (10, 15), pending at the step, were
        # dropped (kept, both would have been confirmed by 47 too: 20 s).
        self.assertEqual(d.spend.credit_s, 10.0)

    def test_parked_rows_without_a_clock_keep_the_credit(self):
        d = Driven()
        d.open()
        for i in range(12):
            d.poll([wrow("parked-1", ("IDLE", "THROTTLED", "INITIALIZING")[i % 3])])
        self.assertEqual(d.spend.credit_s, 25.0)

    def test_job_credit_is_a_pure_function(self):
        records = [CreditRecord(T0 + t, True, True, False) for t in range(5, 65, 5)]
        self.assertEqual(job_credit(records, T0), (25.0, 30.0))
        self.assertEqual(job_credit([], T0), (0.0, 0.0))
        self.assertEqual(job_credit(records + [CreditRecord(T0 + 65, True, True, True)], T0), (25.0, 0.0))
        with self.assertRaises(ValueError):
            job_credit(records, math.nan)


class CloseOutCreditTests(unittest.TestCase):
    """S5 close-out: pending dropped; the serving worker's INITIALIZING polls fail condition (1); with
    no worker named, sustained INITIALIZING stretches do [AD9, AD41]; the in-worker caps; J."""

    def run_wait(self, polls=20, rows=()):
        d = Driven()
        d.open()
        for i in range(polls):
            d.poll(list(rows[i]) if rows else [])
        return d

    def test_the_new_process_cap(self):
        d = self.run_wait()  # t = 5 ... 100: credit 65 live
        self.assertEqual(d.spend.credit_s, 65.0)
        d.clock.advance(10)
        facts = JobFacts(delay_ms=100_000, exec_ms=10_000, worker_id="w-1", new_process=True,
                         pickup_wall=T0 + 100, proc_start_wall=T0 + 60, end_wall=T0 + 110)
        d.spend.close_job(facts)
        self.assertEqual(d.spend.credit_s, 30.0)  # 100 - (100 - 60) - 30
        self.assertEqual(d.spend.job_usd, (100 - 30 + 10 + 5) * RATE8)
        self.assertEqual(d.spend.pending_credit_s, 0.0)

    def test_the_served_process_cap_the_floor_and_no_cap_without_facts(self):
        for new_process, stamps, credit in ((False, False, 30.0), (None, False, 65.0), (True, False, 65.0)):
            with self.subTest(new_process=new_process):
                d = self.run_wait()
                kwargs = {"pickup_wall": None, "proc_start_wall": None}
                d.spend.close_job(JobFacts(delay_ms=60_000, exec_ms=10_000, new_process=new_process, **kwargs))
                self.assertEqual(d.spend.credit_s, credit)
                self.assertEqual(d.spend.job_usd, (max(0.0, 60 - credit) + 10 + 5) * RATE8)
        d = self.run_wait()
        d.spend.close_job(JobFacts(delay_ms=20_000, exec_ms=0, new_process=False))  # 20 - 30 < 0
        self.assertEqual((d.spend.credit_s, d.spend.job_usd), (0.0, (20 + 5) * RATE8))

    def test_the_serving_worker_s_initializing_polls_fail_condition_1(self):
        rows = [[wrow("w-1", "INITIALIZING")] if 30 <= 5 * (i + 1) <= 60 else [] for i in range(20)]
        d = self.run_wait(rows=rows)
        self.assertEqual(d.spend.credit_s, 65.0)  # live: a row that is not up is not billing [S9]
        d.spend.close_job(JobFacts(delay_ms=100_000, exec_ms=0, worker_id="w-1"))
        self.assertEqual(d.spend.credit_s, 5.0)  # only (65, 70) survives
        other = self.run_wait(rows=rows)
        other.spend.close_job(JobFacts(delay_ms=100_000, exec_ms=0, worker_id="w-2"))
        self.assertEqual(other.spend.credit_s, 65.0)  # another worker's INITIALIZING row does not count

    def pull(self, first, last, polls=40):
        """A row listed INITIALIZING with a parseable startedAt (no uptime: not up) from t=first to last."""
        return [[wrow("w-pull", "INITIALIZING", ct=T0, started_only=True)] if first <= 5 * (i + 1) <= last else []
                for i in range(polls)]

    def test_without_a_worker_a_sustained_initializing_stretch_removes_credit(self):
        # AD41: a pull listed INITIALIZING with startedAt for at least 120 s.
        d = self.run_wait(polls=40, rows=self.pull(30, 160))
        self.assertEqual(d.spend.credit_s, 165.0)
        d.spend.close_job(JobFacts(delay_ms=200_000, exec_ms=0))
        self.assertEqual(d.spend.credit_s, 5.0)

    def test_without_a_worker_short_or_flapping_stretches_keep_their_credit(self):
        short = self.run_wait(polls=40, rows=self.pull(30, 140))  # spans 110 s
        short.spend.close_job(JobFacts(delay_ms=200_000, exec_ms=0))
        self.assertEqual(short.spend.credit_s, 165.0)
        flapping = [[wrow("w-p", ("INITIALIZING", "IDLE", "THROTTLED")[i % 3], ct=T0, started_only=True)]
                    for i in range(40)]
        d = self.run_wait(polls=40, rows=flapping)
        d.spend.close_job(JobFacts(delay_ms=200_000, exec_ms=0))
        self.assertEqual(d.spend.credit_s, 165.0)

    def test_candidates_per_poll_and_close_out_keeps_each_id_over_the_jobs_records_ad101(self):
        # AD101: PollView.initializing_started_ids holds this poll's candidates (INITIALIZING with a
        # startedAt, stretch or not); close-out keeps each id over the job's records, so two ids that
        # take turns never make one sustained stretch, while one id listed throughout does.
        d = Driven()
        d.open()
        first = d.poll([wrow("w-a", "INITIALIZING", ct=T0, started_only=True), wrow("w-b", "INITIALIZING"),
                        wrow("w-c", "IDLE", ct=T0, started_only=True)])
        self.assertEqual((first.initializing_ids, first.initializing_started_ids), (("w-a", "w-b"), ("w-a",)))
        for i in range(39):
            rows = [wrow(("w-b", "w-a")[i % 2], "INITIALIZING", ct=T0, started_only=True)]
            self.assertEqual(d.poll(rows).initializing_started_ids, (rows[0]["id"],))
        d.spend.close_job(JobFacts(delay_ms=200_000, exec_ms=0))
        self.assertEqual(d.spend.credit_s, 165.0)  # each id's stretches are single polls: the credit stays
        both = [wrow(w, "INITIALIZING", ct=T0, started_only=True) for w in ("w-a", "w-b")]
        held = self.run_wait(polls=40, rows=[both] * 40)
        held.spend.close_job(JobFacts(delay_ms=200_000, exec_ms=0))
        self.assertEqual(held.spend.credit_s, 0.0)  # each id listed at every poll: one sustained stretch

    def test_failed_polls_neither_extend_nor_break_a_stretch(self):
        rows = self.pull(30, 160)
        d = Driven()
        d.open()
        for i, poll_rows in enumerate(rows):
            d.poll(None if 5 * (i + 1) in (80, 85) else poll_rows)
        d.spend.close_job(JobFacts(delay_ms=200_000, exec_ms=0))
        self.assertEqual(d.spend.credit_s, 5.0)

    def test_the_idle_clock_restarts_at_the_job_end(self):
        d = Driven()
        d.open()
        d.clock.advance(50)
        d.spend.close_job(JobFacts(delay_ms=1000, exec_ms=4000, end_wall=T0 + 40))
        self.assertEqual(d.spend.idle_start, T0 + 40)  # min(clock, platform end)
        d.open()
        self.assertIsNone(d.spend.idle_start)
        d.clock.advance(5)
        d.spend.close_job(JobFacts(delay_ms=1000, exec_ms=4000, end_wall=T0 + 999))
        self.assertEqual(d.spend.idle_start, T0 + 55)
        d.spend.close_job(JobFacts(delay_ms=1000, exec_ms=4000))  # no job: no-op, idle start kept
        self.assertEqual(d.spend.idle_start, T0 + 55)


class UnknownFateTests(unittest.TestCase):
    """S6: an unknown-fate job keeps no credit, is charged at workers_max from submit_wall and stays
    open until close_out."""

    def test_an_open_job_becomes_unknown_and_loses_its_credit(self):
        d = Driven(workers_max=2)
        d.open()
        d.polls([], 12)
        self.assertEqual(d.spend.credit_s, 25.0)
        d.spend.mark_fate_unknown("the /status answers were lost")
        self.assertEqual((d.spend.credit_s, d.spend.pending_credit_s, d.spend.unknown_fate), (0.0, 0.0, True))
        self.assertEqual(d.spend.open_usd, (60 + 5) * 2 * RATE8)
        d.spend.mark_fate_unknown("again")  # idempotent
        d.spend.mark_fate_unknown("again", submit_wall=T0)
        with self.assertRaises(ValueError):  # another job
            d.spend.mark_fate_unknown("again", submit_wall=T0 + 1)
        with self.assertRaises(ValueError):
            d.spend.close_job(JobFacts(delay_ms=0, exec_ms=0))
        d.polls([], 4)
        self.assertEqual(d.spend.credit_s, 0.0)  # polls credit nothing any more

    def test_a_lost_answer_opens_an_unknown_fate_job_at_submit_wall(self):
        d = Driven()
        d.spend.mark_idle(d.t)
        with self.assertRaises(ValueError):
            d.spend.mark_fate_unknown("lost")  # submit_wall is required
        d.spend.mark_fate_unknown("the /run answer was lost", submit_wall=T0 + 2)
        self.assertEqual((d.spend.job_open, d.spend.idle_start), (True, None))
        d.clock.advance(12)
        self.assertEqual(d.spend.open_usd, (10 + 5) * RATE8)
        with self.assertRaises(ValueError):  # no second job
            d.spend.open_job(d.t, t_ans=d.t, job_id="j")
        with self.assertRaises(ValueError):
            d.spend.mark_fate_unknown("")

    def test_close_out_closes_it_and_charges_the_tail_at_workers_max(self):
        d = Driven(workers_max=2)
        d.poll([], step=10)  # t=10, n=0
        d.spend.mark_fate_unknown("lost", submit_wall=T0 + 10)
        d.spend.begin_teardown()
        d.clock.advance(30)
        d.spend.close_out(d.t)
        self.assertEqual(d.spend.worker_usd, 2 * 30 * RATE8)  # the tail at workers_max
        self.assertEqual(d.spend.job_usd, (30 + 5) * 2 * RATE8)
        self.assertEqual((d.spend.job_open, d.spend.unknown_fate, d.spend.rounding_usd), (False, True, RATE8))
        d.clock.advance(100)
        self.assertEqual(d.spend.observed_usd, 70 * 0.125 + 0.125)  # nothing grows after the close-out
        with self.assertRaises(ValueError):
            d.spend.mark_fate_unknown("late", submit_wall=d.t)


# ---------------------------------------------------------------------------------------------
# Steady IDLE [S7, AD159] and the scale-down rule [S12, AD7, AD35]


class SteadyIdleTests(unittest.TestCase):
    """S7 as amended by AD159: a serving worker that no usable poll of the run has listed with a
    container clock, and that every usable poll after the window lists IDLE, counts as one billing
    worker from the job's end once the stretch spans STEADY_IDLE_S, and stops the run past
    scale_down_stop_s."""

    def job(self, **kwargs):
        d = Driven(scale_down_stop_s=300.0, **kwargs)
        d.spend.mark_idle(d.t)
        d.open()
        d.poll([wrow("w-1", "RUNNING")])  # t=5
        d.clock.advance(5)  # t=10
        d.spend.close_job(JobFacts(delay_ms=1000, exec_ms=4000, worker_id="w-1", end_wall=T0 + 10))
        return d  # window = job end + idle 5 + tolerance 2 = T0 + 17

    def test_established_after_150_s_and_charged_until_the_stretch_ends(self):
        d = self.job()
        idle = [wrow("w-1", "IDLE")]
        d.polls(idle, 15, step=10)  # 20 ... 160: the stretch spans 140 s
        self.assertEqual(d.spend.steady_idle_usd, 0.0)
        d.poll(idle, step=10)  # 170: 150 s, retroactive from the job's end for intervals charged at 0
        self.assertEqual(d.spend.steady_idle_usd, 150 * RATE8)
        d.polls(idle, 2, step=10)  # 180, 190: one worker each
        d.poll([], step=10)  # 200: the worker scaled down; this interval ends the stretch
        d.polls([], 3, step=10)
        self.assertEqual(d.spend.steady_idle_usd, 180 * RATE8)
        self.assertEqual(d.spend.snapshot()["steady_idle_usd"], 180 * RATE8)
        self.assertEqual(d.spend.worker_usd, (5 + 10 + 180) * RATE8)

    def test_no_scale_down_past_scale_down_stop_s(self):
        d = self.job()
        idle = [wrow("w-1", "IDLE")]
        d.polls(idle, 31, step=10)  # 20 ... 320: 300 s, not more
        with self.assertRaises(SpendStop) as cm:
            d.poll(idle, step=10)  # 330: 310 s
        self.assertEqual(cm.exception.reason, "no_scale_down")
        self.assertIn("steady IDLE", cm.exception.detail)
        self.assertEqual(d.spend.polls, 33)  # the poll was added first

    def test_the_stop_e1_showed_is_not_steady_idle_ad159(self):
        # E1, 2026-12-10: RUNNING with its clock through the job and the idle timeout, then at every
        # poll IDLE with the same startedAt and a null uptimeSeconds. AD39 read that as a worker kept
        # alive and stopped the run about 320 s into its 600 s gap; the worker had scaled down.
        d = Driven(scale_down_stop_s=300.0)
        d.spend.mark_idle(d.t)
        d.open()
        d.poll([wrow("w-1", "RUNNING", ct=T0 + 4)])  # t=5
        d.clock.advance(5)
        d.spend.close_job(JobFacts(delay_ms=1000, exec_ms=4000, worker_id="w-1", end_wall=T0 + 10))
        d.polls([wrow("w-1", "IDLE", ct=T0 + 4, started_only=True)], 360, step=10)  # an hour parked
        self.assertEqual(d.spend.steady_idle_usd, 0.0)
        self.assertEqual(d.spend.worker_usd, (5 + 10) * RATE8)  # RUNNING, then the interval that ends at the stop

    def test_a_clock_at_any_usable_poll_of_the_run_switches_it_off_ad159(self):
        idle = [wrow("w-1", "IDLE")]
        d = self.job()
        d.poll([wrow("w-1", "IDLE", ct=d.t + 5)], step=5)  # t=15 <= window: the running container's clock
        d.polls(idle, 60, step=10)
        self.assertEqual(d.spend.steady_idle_usd, 0.0)
        d = self.job()
        d.poll(idle, step=10)  # 20: the stretch starts
        d.poll([wrow("w-1", "THROTTLED", ct=T0 + 12)], step=10)  # 30: the October probe's frozen clock
        d.polls(idle, 60, step=10)  # never established, never stops
        self.assertEqual(d.spend.steady_idle_usd, 0.0)
        d.open()  # RunPod shows this worker's clock: it stays off after the next job, whatever its polls showed
        d.clock.advance(5)
        d.spend.close_job(JobFacts(delay_ms=0, exec_ms=0, worker_id="w-1"))
        d.polls(idle, 60, step=10)
        self.assertEqual(d.spend.steady_idle_usd, 0.0)

    def test_another_workers_clock_or_an_unusable_poll_does_not_switch_it_off(self):
        for rows in ([wrow("w-1", "IDLE"), wrow("w-2", "RUNNING", ct=T0 + 12)],  # w-2's clock says nothing of w-1
                     [wrow("w-1", "RUNNING", ct=T0 + 12), wrow("w-2", "RUNNING")]):  # status-unreliable
            with self.subTest(rows=rows):
                d = self.job()
                d.poll(rows, step=5)  # t=15
                d.polls([wrow("w-1", "IDLE")], 16, step=10)
                self.assertGreater(d.spend.steady_idle_usd, 0.0)

    def test_a_clock_ends_an_established_stretch_with_its_interval_charged(self):
        d = self.job()
        d.polls([wrow("w-1", "IDLE")], 16, step=10)  # 20 ... 170: established
        self.assertEqual(d.spend.steady_idle_usd, 150 * RATE8)
        d.poll([wrow("w-1", "THROTTLED", ct=T0 + 12)], step=10)  # 180: not up, but a clock: off from here
        self.assertEqual(d.spend.steady_idle_usd, 160 * RATE8)
        d.polls([wrow("w-1", "IDLE")], 60, step=10)
        self.assertEqual(d.spend.steady_idle_usd, 160 * RATE8)

    def test_the_first_usable_poll_after_the_window_must_list_the_worker_idle(self):
        for first in ([wrow("w-1", "THROTTLED")], [], [wrow("w-2", "IDLE")]):
            with self.subTest(first=first):
                d = self.job()
                d.poll(first, step=10)
                d.polls([wrow("w-1", "IDLE")], 40, step=10)
                self.assertEqual(d.spend.steady_idle_usd, 0.0)

    def test_failed_and_unreliable_polls_neither_continue_nor_end_the_stretch(self):
        d = self.job()
        idle = [wrow("w-1", "IDLE")]
        unreliable = [wrow("w-1", "RUNNING"), wrow("w-2", "RUNNING")]
        for t in range(20, 180, 10):
            d.poll(None if t in (60, 70) else unreliable if t == 100 else idle, step=10)
        self.assertGreater(d.spend.steady_idle_usd, 0.0)  # established at 170, 150 s after 20

    def test_off_without_a_serving_worker_with_a_job_open_or_in_teardown(self):
        d = Driven(scale_down_stop_s=300.0)
        d.open()
        d.clock.advance(5)
        d.spend.close_job(JobFacts(delay_ms=0, exec_ms=0))  # /status named no worker
        d.polls([wrow("w-1", "IDLE")], 40, step=10)
        self.assertEqual(d.spend.steady_idle_usd, 0.0)
        d = self.job()
        d.spend.begin_teardown()
        d.polls([wrow("w-1", "IDLE")], 40, step=10)
        self.assertEqual(d.spend.steady_idle_usd, 0.0)
        d = self.job()
        d.polls([wrow("w-1", "IDLE")], 10, step=10)
        d.open()
        d.polls([wrow("w-1", "IDLE")], 40, step=10)  # a job is open: no stretch, no stop
        self.assertEqual(d.spend.steady_idle_usd, 0.0)


class ScaleDownTests(unittest.TestCase):
    """S12, AD7, AD35: with no job open and outside teardown, a row confirmed awake (awake at two
    usable polls at least 40 s apart, unbroken) more than idle + 2 s + scale_down_stop_s after the
    reference time stops the run. INITIALIZING and THROTTLED rows are never awake."""

    def guard(self, **kwargs):
        d = Driven(scale_down_stop_s=300.0, **kwargs)  # threshold 5 + 2 + 300 = 307 s
        d.spend.mark_idle(d.t)
        return d

    def fires_at(self, d, rows_at, until=1200, step=10):
        """The first poll time (seconds after T0) that raises no_scale_down, or None."""
        while d.t - T0 < until:
            try:
                d.poll(rows_at(d.t + step), step=step)
            except SpendStop as stop:
                self.assertEqual(stop.reason, "no_scale_down")
                return d.t - T0
        return None

    def test_fires_on_a_row_confirmed_awake_just_past_the_threshold(self):
        d = self.guard()
        self.assertEqual(self.fires_at(d, lambda t: [wrow("w-1", "RUNNING")]), 310)
        self.assertEqual(d.spend.last_view.awake_ids, ("w-1",))  # the poll was added before the stop

    def test_the_threshold_is_strict(self):
        d = self.guard()
        d.polls([wrow("w-1", "RUNNING")], 30, step=10)  # 10 ... 300
        d.poll([wrow("w-1", "RUNNING")], step=7)  # exactly 307 s: not more than the threshold
        with self.assertRaises(SpendStop):
            d.poll([wrow("w-1", "RUNNING")], step=0.5)

    def test_never_while_a_job_is_open_whatever_the_idle_start(self):
        d = self.guard()
        d.open()
        d.spend.mark_idle(T0)  # a stray call while the job is open
        d.polls([wrow("w-1", "RUNNING")], 50, step=10)
        self.assertEqual(d.spend.polls, 50)

    def test_an_idle_row_with_a_refreshing_clock_is_awake(self):
        # kept_alive_idle_clock: listed IDLE, clock refreshing; awake from the first poll 40 s after
        # the first, confirmed 40 s later, and the rule fires at the first poll past the threshold.
        self.assertEqual(self.fires_at(self.guard(), lambda t: [wrow("w-1", "IDLE", ct=t - 5)]), 310)

    def test_rows_that_are_never_awake_never_fire_it(self):
        cases = {
            "frozen IDLE clock": lambda t: [wrow("w-1", "IDLE", ct=T0 + 5)],
            "THROTTLED with a refreshing clock": lambda t: [wrow("w-1", "THROTTLED", ct=t - 5)],
            "INITIALIZING with a refreshing clock": lambda t: [wrow("w-1", "INITIALIZING", ct=t - 5)],
            "IDLE without a clock": lambda t: [wrow("w-1", "IDLE")],
            "parked flaps": lambda t: [wrow("p", ("IDLE", "THROTTLED", "INITIALIZING")[int(t) // 10 % 3])],
        }
        for label, rows_at in cases.items():
            with self.subTest(label):
                self.assertIsNone(self.fires_at(self.guard(), rows_at))

    def test_the_brief_idle_end_of_pre_staging_is_never_confirmed(self):
        # prestage_brief_idle: INITIALIZING with a clock, IDLE and advancing for one poll, then
        # THROTTLED with the frozen clock, then gone.
        def rows_at(t):
            s = t - T0
            if s <= 300:
                return [wrow("p-1", "INITIALIZING", ct=t - 5)]
            if s <= 305:
                return [wrow("p-1", "IDLE", ct=t - 5)]
            if s <= 350:
                return [wrow("p-1", "THROTTLED", ct=T0 + 300)]
            return []

        self.assertIsNone(self.fires_at(self.guard(), rows_at, step=5))

    def test_one_awake_poll_or_a_pair_too_close_never_fires(self):
        d = self.guard()
        d.poll([], step=400)
        d.poll([wrow("w-1", "RUNNING")], step=10)  # 410
        d.poll([], step=10)  # 420: not listed, the pair breaks
        d.poll([wrow("w-1", "RUNNING")], step=10)  # 430
        d.poll([wrow("w-1", "RUNNING")], step=20)  # 450: only 20 s
        with self.assertRaises(SpendStop):
            d.poll([wrow("w-1", "RUNNING")], step=20)  # 470: 40 s after 430
        failed = self.guard()
        failed.poll([], step=400)
        failed.poll([wrow("w-1", "RUNNING")], step=10)
        failed.poll(None, step=20)  # a failed poll neither confirms nor breaks
        with self.assertRaises(SpendStop):
            failed.poll([wrow("w-1", "RUNNING")], step=20)

    def test_it_counts_from_the_job_end_after_a_job(self):
        d = self.guard()
        d.poll([], step=100)
        d.open()
        d.polls([wrow("w-1", "RUNNING")], 10, step=10)  # a job is open: never fires
        d.spend.close_job(JobFacts(delay_ms=0, exec_ms=0, worker_id="w-1", end_wall=d.t))
        end = d.t
        fired = self.fires_at(d, lambda t: [wrow("w-1", "RUNNING")], until=end - T0 + 400)
        self.assertEqual(fired, end - T0 + 310)

    def test_off_after_teardown_or_without_scale_down_stop_s(self):
        d = self.guard()
        d.spend.begin_teardown()
        self.assertIsNone(self.fires_at(d, lambda t: [wrow("w-1", "RUNNING")]))
        off = Driven()
        off.spend.mark_idle(off.t)
        self.assertIsNone(self.fires_at(off, lambda t: [wrow("w-1", "RUNNING")]))
        self.assertIsNone(off.spend.scale_down_threshold_s)
        no_start = Driven(scale_down_stop_s=300.0)  # mark_idle never called
        self.assertIsNone(self.fires_at(no_start, lambda t: [wrow("w-1", "RUNNING")]))

    def test_an_unexpected_gpu_wins_when_one_poll_fires_both(self):
        d = self.guard(workers_max=2)
        d.polls([wrow("w-1", "RUNNING")], 30, step=10)  # up to 300
        with self.assertRaises(SpendStop) as cm:
            d.poll([wrow("w-1", "RUNNING"), wrow("w-2", "RUNNING", gpu=A6000)], step=10)
        self.assertEqual(cm.exception.reason, "unexpected_gpu")


# ---------------------------------------------------------------------------------------------
# Spend checks [S10, AD10, AD13, AD16], close-out and the snapshot


class SpendCheckTests(unittest.TestCase):
    def closed_job(self, spend, clock, delay_ms, exec_ms):
        spend.open_job(clock.time(), t_ans=clock.time(), job_id="j")
        spend.close_job(JobFacts(delay_ms=delay_ms, exec_ms=exec_ms))

    def test_check_adds_the_drain_reserve(self):
        # S10: stop when the bound plus the drain reserve reaches the cap.
        clock = FakeClock()
        plain = make_spend(cap=2.5, clock=clock)
        reserved = make_spend(cap=2.5, clock=clock, drain_reserve_s=4.0)
        for spend in (plain, reserved):
            self.closed_job(spend, clock, 5000, 5000)  # (5 + 5 + 5 + 1) s = $2.00
        plain.check()
        with self.assertRaises(SpendStop) as cm:
            reserved.check()  # $2.00 + $0.50 reserve
        self.assertIn("drain reserve", cm.exception.detail)

    def test_reserve_left_shrinks_with_drain_time_and_is_zero_after_close_out(self):
        # AD10
        d = Driven(drain_reserve_s=120.0)
        full = 120 * RATE8
        self.assertEqual((d.spend.reserve_left_usd, d.spend.drain_reserve_usd), (full, full))
        d.poll([], step=5)
        d.spend.begin_teardown()
        self.assertEqual(d.spend.reserve_left_usd, full)  # no drain poll yet
        d.poll([], step=5, phase=constants.POLL_PHASE_DRAIN)
        d.clock.advance(20)
        self.assertEqual(d.spend.reserve_left_usd, 100 * RATE8)
        self.assertEqual(d.spend.snapshot()["reserve_left_usd"], 100 * RATE8)
        d.clock.advance(200)
        self.assertEqual(d.spend.reserve_left_usd, 0.0)
        d.spend.close_out(d.t)
        self.assertEqual((d.spend.reserve_left_usd, d.spend.drain_reserve_usd), (0.0, full))

    def test_an_endpoint_first_polled_by_its_teardown_counts_the_unobserved_stretch_at_workers_max_ad154(self):
        """[AD154] The first poll stands for the time since the endpoint's creation. A run poll does
        so at what it lists. A first poll from the teardown's drain comes after the PATCH to max 0,
        which can remove a pre-staging row, so it cannot speak for the time before: that stretch
        counts at workers_max. Later drain polls count as listed."""
        run_first, drain_first = Driven(), Driven()
        run_first.poll([], step=200.0)
        self.assertEqual(run_first.spend.observed_usd, 0.0)
        drain_first.spend.begin_teardown()
        drain_first.poll([], step=200.0, phase=constants.POLL_PHASE_DRAIN)
        self.assertAlmostEqual(drain_first.spend.observed_usd, 200.0 * RATE8)
        drain_first.poll([], step=5.0, phase=constants.POLL_PHASE_DRAIN)
        self.assertAlmostEqual(drain_first.spend.observed_usd, 200.0 * RATE8)

    def test_update_cap_may_rise_or_fall(self):
        # AD13, AD16: the driver recomputes the cap from the ledger and calls check() next.
        clock = FakeClock()
        spend = make_spend(cap=2.0, clock=clock)
        self.closed_job(spend, clock, 5000, 5000)  # $2.00
        with self.assertRaises(SpendStop):
            spend.check()
        spend.update_cap(3.0)
        spend.check()
        spend.update_cap(-1.0)  # a budget already overspent is accepted, and stops at once
        with self.assertRaises(SpendStop):
            spend.check()
        for bad in (math.nan, None, "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spend.update_cap(bad)
        self.assertEqual(spend.cap_usd, -1.0)

    def test_admit_counts_the_drain_reserve(self):
        clock = FakeClock()
        spend = make_spend(cap=2.5, clock=clock, drain_reserve_s=2.0)
        self.closed_job(spend, clock, 0, 5000)  # (5 + 5 + 1) s = $1.375
        self.assertEqual(spend.admit(0.875), 2.5)  # 1.375 + 0.875 + 0.25: reaching the cap exactly is admitted
        with self.assertRaises(SpendStop) as cm:
            spend.admit(1.0)
        self.assertEqual(cm.exception.reason, "admit_denied")
        self.assertIn("teardown-drain reserve", cm.exception.detail)

    def test_preflight_counts_the_drain_reserve(self):
        spend = make_spend(cap=2.5, drain_reserve_s=4.0)
        self.assertEqual(spend.preflight(2.0), 2.5)
        with self.assertRaises(SpendStop) as cm:
            spend.preflight(2.0001)
        self.assertEqual(cm.exception.reason, "spend_cap")
        with self.assertRaises(SpendStop):
            make_spend(cap=-0.5).preflight(0.0)

    def test_balance_drop_check(self):
        spend = make_spend(cap=0.5)
        self.assertAlmostEqual(spend.balance_drop_check(100.0, 99.6), 0.4)
        self.assertAlmostEqual(spend.balance_drop_check(100.0, 120.0), -20.0)  # a top-up
        with self.assertRaises(SpendStop) as cm:
            spend.balance_drop_check(100.0, 99.4)
        self.assertEqual(cm.exception.reason, "balance_drop")
        start = {"balanceAmount": 100.0, "billingMode": "PREPAID"}
        # AD14: arm cap + production_spend_usd_per_h x hours since preflight's read, passed by the driver
        self.assertAlmostEqual(spend.balance_drop_check(start, {"balanceAmount": 98.0}, cap=1.0 + 2.0 * 0.5), 2.0)
        with self.assertRaises(SpendStop):
            spend.balance_drop_check(start, {"balanceAmount": 98.0}, 1.0)
        with self.assertRaises(ValueError):
            spend.balance_drop_check({"billingMode": "PREPAID"}, 99.0)


class CloseOutTests(unittest.TestCase):
    def test_the_tail_after_the_last_poll_is_added_once(self):
        d = Driven()
        d.poll([wrow("w-1", "RUNNING")], step=10)
        d.clock.advance(25)
        self.assertEqual(d.spend.close_out(d.t), (10 + 25) * RATE8)
        self.assertTrue(d.spend.closed_out)
        d.clock.advance(100)
        self.assertEqual(d.spend.close_out(d.t), (10 + 25) * RATE8)
        d.poll([], step=10)  # a poll after the close-out still counts in full
        self.assertEqual(d.spend.worker_usd, (10 + 25 + 10) * RATE8)

    def test_without_any_poll_there_is_no_tail_but_the_close_out_is_final(self):
        d = Driven(drain_reserve_s=120.0)
        self.assertEqual(d.spend.close_out(d.t + 50), 0.0)
        self.assertEqual((d.spend.closed_out, d.spend.reserve_left_usd), (True, 0.0))
        with self.assertRaises(ValueError):
            d.spend.open_job(d.t, t_ans=d.t, job_id="j")

    def test_the_tail_uses_the_last_poll_s_count_and_never_runs_backwards(self):
        d = Driven(workers_max=3)
        d.poll([wrow("w-1", "RUNNING"), wrow("w-2", "RUNNING")], step=10)
        d.poll([], step=10)  # the last poll lists nothing billing: tail at 0
        d.spend.close_out(d.t + 30)
        self.assertEqual(d.spend.worker_usd, (2 * 10 + 2 * 10) * RATE8)
        failed = Driven(workers_max=2)
        failed.poll(None, step=10)
        failed.spend.close_out(failed.t - 5)  # a wall clock stepped back: nothing added
        self.assertEqual(failed.spend.worker_usd, 2 * 10 * RATE8)

    def test_a_known_fate_job_left_open_is_closed_conservatively(self):
        d = Driven(workers_max=2)
        d.open()
        d.polls([], 12)
        d.spend.close_out(d.t)
        self.assertEqual(d.spend.job_usd, (60 + 5) * 2 * RATE8)  # as unknown fate: no credit, workers_max
        self.assertTrue(d.spend.unknown_fate)


class SnapshotTests(unittest.TestCase):
    def test_the_snapshot_has_exactly_the_spend_event_fields_but_final(self):
        # ARCHITECTURE v0.5 "Events", the spend row; `final` is the driver's.
        self.assertEqual(tuple(make_spend().snapshot()), SPEND_FIELDS)
        d = Driven(drain_reserve_s=4.0)
        d.open()
        d.polls([], 12)
        snap = d.spend.snapshot(exposure_usd=0.5)
        self.assertEqual(snap["observed_usd"], max(snap["job_usd"] + snap["open_usd"], snap["worker_usd"])
                         + snap["rounding_usd"])
        self.assertEqual((snap["exposure_usd"], snap["drain_reserve_usd"], snap["reserve_left_usd"]), (0.5, 0.5, 0.5))
        self.assertEqual((snap["polls"], snap["failed_polls"], snap["unreliable_polls"], snap["over_max_polls"]),
                         (12, 0, 0, 0))
        self.assertIs(snap["unknown_fate"], False)
        with self.assertRaises(ValueError):
            d.spend.snapshot(exposure_usd=math.nan)


# ---------------------------------------------------------------------------------------------
# Hour-bucket alarm [L8, L12]


class HourBucketAlarmTests(unittest.TestCase):
    def test_a_gpu_charge_without_a_job_alarms(self):
        alarms = hour_bucket_alarm([bucket(T0, 0.25), bucket(T0 + HOUR, 0.0)], [])
        self.assertEqual(alarms, [{"endpoint_id": BENCH_ID, "start": utc_iso(T0), "end": utc_iso(T0 + HOUR),
                                   "amount_usd": 0.25}])

    def test_the_charge_is_gpu_amount(self):
        # L12: disk charges post while an endpoint exists; they are reported, never alarmed on.
        disk_only = bucket(T0, 0.0, total=0.03)
        self.assertEqual(hour_bucket_alarm([disk_only], []), [])
        mixed = bucket(T0, 0.2, total=0.5)
        self.assertEqual(hour_bucket_alarm([mixed], [])[0]["amount_usd"], 0.2)
        reconcile_style = {"endpoint_id": BENCH_ID, "start": T0, "end": T0 + HOUR, "gpu_usd": 0.1, "total_usd": 0.4}
        self.assertEqual(hour_bucket_alarm([reconcile_style], [])[0]["amount_usd"], 0.1)
        unknown_kind = {"serverlessId": BENCH_ID, "startTime": utc_iso(T0), "totalAmount": 0.07}
        self.assertEqual(hour_bucket_alarm([unknown_kind], [])[0]["amount_usd"], 0.07)  # never assumed free

    def test_a_session_tail_into_the_next_hour_is_not_an_alarm(self):
        window = (T0 + HOUR - 200, T0 + HOUR - 100)
        self.assertEqual(hour_bucket_alarm([bucket(T0 + HOUR, 0.01)], [window]), [])

    def test_the_default_slack_is_the_shared_billing_attribution_slack(self):
        window = (T0 - constants.BILLING_ATTRIBUTION_SLACK_S - 10, T0 - constants.BILLING_ATTRIBUTION_SLACK_S + 1)
        self.assertEqual(hour_bucket_alarm([bucket(T0, 0.01)], [window]), [])
        self.assertEqual(len(hour_bucket_alarm([bucket(T0, 0.01)], [window], slack_s=0.0)), 1)
        just_out = (window[0], T0 - constants.BILLING_ATTRIBUTION_SLACK_S)  # the slack's edge does not overlap
        self.assertEqual(len(hour_bucket_alarm([bucket(T0, 0.01)], [just_out])), 1)

    def test_windows_per_endpoint(self):
        windows = {BENCH_ID: [(T0 + 10, T0 + 20)]}
        alarms = hour_bucket_alarm([bucket(T0, 0.1), bucket(T0, 0.1, endpoint_id=BENCH_ID_2)], windows)
        self.assertEqual([a["endpoint_id"] for a in alarms], [BENCH_ID_2])

    def test_open_window_and_whole_response(self):
        response = {"records": [bucket(T0 + 5 * HOUR, 0.1)], "metadata": {}}
        self.assertEqual(hour_bucket_alarm(response, [(T0, None)]), [])

    def test_zoneless_times_are_utc(self):
        record = {"serverlessId": BENCH_ID, "startTime": "2025-12-10T10:00:00", "gpuAmount": 0.1}
        self.assertEqual(hour_bucket_alarm([record], [])[0]["start"], utc_iso(T0))

    def test_bad_input_is_an_error(self):
        for bills, windows in (([{"gpuAmount": 0.1}], []), ("records", []), ([bucket(T0, math.nan)], []),
                               ([bucket(T0, 0.1)], [(T0 + 10, T0)]), ([bucket(T0, 0.1)], "window")):
            with self.subTest(bills=bills, windows=windows), self.assertRaises(ValueError):
                hour_bucket_alarm(bills, windows)


class ImportTests(unittest.TestCase):
    def test_guards_imports_only_the_standard_library(self):
        code = "\n".join((
            "import sys",
            "import s2zbench.guards",
            "loaded = {name.split('.')[0] for name in sys.modules}",
            "bad = sorted(loaded - set(sys.stdlib_module_names) - {'s2zbench', '__main__'})",
            "print(','.join(bad))",
        ))
        result = subprocess.run(
            [sys.executable, "-S", "-E", "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")



# ---------------------------------------------------------------------------------------------
# Fix round W7, batch A [AD123, AD124, AD126]


def clocked(worker_id, status, started, uptime):
    """A worker row with a container clock: startedAt `started`, uptimeSeconds `uptime`."""
    row = wrow(worker_id, status)
    row["startedAt"], row["uptimeSeconds"] = utc_iso(started), uptime
    return row


def floor_polls(*polls):
    """bill_floor events: a run_start (workers_max 1), then one usable workers event per (t, rows)."""
    return [{"type": "run_start", "workers_max": 1}] + [
        {"type": "workers", "t_recv": t, "http_status": 200, "status_unreliable": False, "workers": rows}
        for t, rows in polls]


class NewStateFieldTests(unittest.TestCase):
    """[AD113, AD114] unresolved_create and snapshot_owed: validated, and a file written before
    they existed loads with null and false."""

    def test_the_new_fields_are_validated_and_default_for_older_files(self):
        state = make_state()
        data = state.to_dict()
        del data["unresolved_create"], data["snapshot_owed"]
        loaded = RunState.from_dict(data)
        self.assertEqual((loaded.unresolved_create, loaded.snapshot_owed), (None, False))
        good = {"endpoint_id": BENCH_ID, "name": BENCH_NAME, "t_wall": 1765360800.0}
        self.assertEqual(RunState.from_dict({**data, "unresolved_create": good}).unresolved_create, good)
        RunState.from_dict({**data, "unresolved_create": {**good, "endpoint_id": None}})
        for bad in ({**good, "endpoint_id": "a/b"}, {**good, "name": "prod-name"}, {"endpoint_id": BENCH_ID},
                    {**good, "t_wall": -1.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RunState.from_dict({**data, "unresolved_create": bad})
        with self.assertRaises(ValueError):
            RunState.from_dict({**data, "snapshot_owed": "yes"})

    def test_record_unresolved_create_moves_the_pending_create_and_keeps_only_a_usable_id(self):
        with tempfile.TemporaryDirectory() as d:
            guard = Guard(PRODUCTION, make_state(), guards.state_path(d, RUN_ID), create_validator=lambda body: None,
                          patch_validator=lambda body: None)
            guard.record_pending_create(BENCH_NAME, 1765360800.0)
            entry = guard.record_unresolved_create(BENCH_ID)
            self.assertEqual(entry, {"endpoint_id": BENCH_ID, "name": BENCH_NAME, "t_wall": 1765360800.0})
            on_disk = RunState.load(guards.state_path(d, RUN_ID))
            self.assertEqual((on_disk.pending_create, on_disk.unresolved_create), (None, entry))
            self.assertFalse(on_disk.is_active_by_state())
            with self.assertRaises(NotAllowed):
                guard.record_unresolved_create(BENCH_ID)  # no create is pending
            guard.set_snapshot_owed(True)
            self.assertTrue(RunState.load(guards.state_path(d, RUN_ID)).snapshot_owed)
        with tempfile.TemporaryDirectory() as d:
            guard = Guard(PRODUCTION, make_state(), guards.state_path(d, RUN_ID), create_validator=lambda body: None,
                          patch_validator=lambda body: None)
            guard.record_pending_create(BENCH_NAME, 1765360800.0)
            self.assertIsNone(guard.record_unresolved_create(PROD_A)["endpoint_id"])  # a deny-listed id is not kept


class FloorClockTests(unittest.TestCase):
    """[AD124] An interval counts as proven RUNNING only while the row's container clock advances
    across it: rows without a clock and crash-looping rows whose clock resets count nothing."""

    def test_running_rows_without_a_container_clock_prove_nothing(self):
        events = floor_polls(*((t, [wrow("w-1", "RUNNING")]) for t in (100, 130, 160, 190)))
        self.assertEqual(bill_floor(events, lowest_rate_usd_s=0.001).running_s, 0.0)

    def test_an_advancing_clock_proves_its_advance_at_most(self):
        start = T0 - 50.0
        events = floor_polls(*((T0 + dt, [clocked("w-1", "RUNNING", start, 50.0 + up)])
                               for dt, up in ((0, 0), (10, 0), (20, 0), (30, 30), (40, 30), (50, 30), (60, 60))))
        self.assertEqual(bill_floor(events, lowest_rate_usd_s=0.001).running_s, 60.0)
        frozen = floor_polls(*((T0 + dt, [clocked("w-1", "RUNNING", start, 50.0)]) for dt in (0, 30, 60)))
        self.assertEqual(bill_floor(frozen, lowest_rate_usd_s=0.001).running_s, 0.0)
        slow = floor_polls((T0, [clocked("w-1", "RUNNING", start, 50.0)]),
                           (T0 + 60, [clocked("w-1", "RUNNING", start, 70.0)]))
        self.assertEqual(bill_floor(slow, lowest_rate_usd_s=0.001).running_s, 20.0)

    def test_a_clock_that_resets_proves_only_each_containers_own_advance(self):
        events = floor_polls(
            (T0, [clocked("w-1", "RUNNING", T0 - 5, 5)]),
            (T0 + 30, [clocked("w-1", "RUNNING", T0 - 5, 25)]),        # +20 of clock
            (T0 + 60, [clocked("w-1", "RUNNING", T0 + 50, 5)]),        # restarted: a new container
            (T0 + 90, [clocked("w-1", "RUNNING", T0 + 80, 5)]),        # restarted again
            (T0 + 120, [wrow("w-1", "RUNNING")]),                      # backoff, no clock
            (T0 + 150, [wrow("w-1", "RUNNING")]),
        )
        self.assertEqual(bill_floor(events, lowest_rate_usd_s=0.001).running_s, 20.0)


class OverflowTests(unittest.TestCase):
    def test_an_integer_too_large_for_a_float_is_no_number(self):
        """[AD123] math.isfinite raises OverflowError for such an int; the guards read it as no number."""
        huge = 10 ** 400
        self.assertFalse(guards._is_number(huge))
        self.assertFalse(guards._is_number(-huge))
        self.assertTrue(guards._is_number(10 ** 300))
        with self.assertRaises(ValueError):
            guards._number("gpuAmount", huge)


class BalanceDropDetailTests(unittest.TestCase):
    def test_the_stop_detail_carries_no_amounts_and_the_amounts_ride_apart(self):
        """[AD126] The detail is the fixed text; the amounts travel on the exception for the console."""
        spend = make_spend(cap=0.5)
        with self.assertRaises(SpendStop) as cm:
            spend.balance_drop_check(100.0, 87.07, cap=1.32)
        stop = cm.exception
        self.assertEqual(stop.detail, guards.BALANCE_DROP_DETAIL)
        self.assertNotIn("$", stop.detail)
        self.assertAlmostEqual(stop.drop_usd, 12.93)
        self.assertAlmostEqual(stop.limit_usd, 1.32)


if __name__ == "__main__":
    unittest.main()

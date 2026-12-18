"""Tests for s2zbench.api: an in-memory transport and a FakeClock. No network, no Keychain.

Every identifier here is an obvious placeholder. The guard is a recording stand-in for
guards.Guard (check, check_body, verify_live), so these tests depend on no other bench module.
The v0.5 decisions (A1-A5, the 404 bodies, DateSample, AD27's account_id and AD45's on_send)
have their own test classes, each named after what it pins. The few transport tests that need
real http.client parsing use socket.socketpair(): a local pair inside this process, no network.
"""

import ast
import calendar
import email.utils
import hashlib
import http.client
import io
import json
import math
import os
import random
import socket
import ssl
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

from s2zbench import api
from s2zbench.clock import FakeClock
from s2zbench.jsonl import JsonlLog, read_jsonl

KEY = "TEST-ONLY-not-a-real-key-0123456789abcdefXYZ"
EID = "bench-endpoint-aaaa"
OTHER_EID = "bench-endpoint-bbbb"
PROD = "prod-endpoint-aaaa"
JOB = "job-0000-aaaa-u1"
REG = "registry-cred-aaaa"
MGMT = "https://api.runpod.io/v2"
JOBS = "https://api.runpod.ai/v2"
NAME = "s2zb-e1-schnell-202612101000-abc123"
SECRET_ENV = {
    "APP_INTERNAL_API_BASE": "https://internal.example.invalid/placeholder",
    "INTERNAL_API_SECRET": "{{ RUNPOD_SECRET_placeholder }}",
}
BENCH_ENV = {
    "MODEL_ID": "placeholder/model",
    "BENCH_RUN_ID": "run-0001",
    "BENCH_HANDLER_B64": "cGxhY2Vob2xkZXItaGFuZGxlcg==",
}
ENDPOINT = {
    "id": EID,
    "name": NAME,
    "workers": {"min": 0, "max": 1, "idleTimeout": 5},
    "env": BENCH_ENV,
}
CREATE_BODY = {"name": NAME, "env": {"BENCH_RUN_ID": "run-0001"}}
PATCH_BODY = {"workers": {"min": 0, "max": 0, "idleTimeout": 5}}
POLICY = {"ttl": 3_600_000, "executionTimeout": 900_000}
NOOP = {"kind": "noop", "run_id": "run-0001", "job_seq": 1}
LOW_LIMIT = '"minute";r=2;t=10, "hour";r=900;t=1800, "day";r=9000;t=40000'
HIGH_LIMIT = '"minute";r=50;t=10, "hour";r=900;t=1800, "day";r=9000;t=40000'
LONG_PAUSE = '"minute";r=50;t=10, "hour";r=1;t=1800, "day";r=9000;t=40000'
POLICY_HEADER = '"minute";q=60;w=60, "hour";q=3000;w=3600, "day";q=50000;w=86400'
LAST_PAGE = {"hasNextPage": False, "nextCursor": None}
ACCOUNT_ID = "placeholder-account-id"
ACCOUNT_EMAIL = "owner@example.invalid"
IMF_DATE = "Wed, 10 Dec 2025 10:00:05 GMT"  # FakeClock's start (10:00:00Z) + 5 s
IMF_EPOCH = 1_765_360_805.0


class Denied(Exception):
    """Stands in for guards.ProductionTouch."""


class NotAllowed(Exception):
    """Stands in for guards.NotAllowed (raised by check_body and verify_live)."""


class RecordingGuard:
    """Records every hook in a journal shared with the transport, to prove ordering.

    deny: ids (or "*") that check() refuses. refuse_body / refuse_live make check_body or
    verify_live raise NotAllowed. verify_live itself compares nothing, so the client's own
    backstop can be tested with it.
    """

    def __init__(self, journal, deny=(), refuse_body=False, refuse_live=False):
        self.journal = journal
        self.deny = set(deny)
        self.refuse_body = refuse_body
        self.refuse_live = refuse_live
        self.calls = []
        self.body_calls = []
        self.live_calls = []

    def check(self, op, endpoint_id):
        self.calls.append((op, endpoint_id))
        self.journal.append(("guard", op, endpoint_id))
        if "*" in self.deny or endpoint_id in self.deny:
            raise Denied(f"{op} refused")

    def check_body(self, op, body):
        self.body_calls.append((op, json.loads(json.dumps(body))))
        self.journal.append(("check_body", op))
        if self.refuse_body:
            raise NotAllowed(f"{op} body refused")

    def verify_live(self, endpoint_id, obj):
        self.live_calls.append((endpoint_id, obj))
        self.journal.append(("verify_live", endpoint_id))
        if self.refuse_live:
            raise NotAllowed("the live name does not match the state file")


class MutatingGuard(RecordingGuard):
    """A buggy guard that edits the body it was shown: it must not change what is sent."""

    def check_body(self, op, body):
        super().check_body(op, body)
        body["workers"] = {"min": 5, "max": 5}


class FakeTransport:
    """Returns scripted Responses (or raises scripted exceptions) in order, recording requests."""

    def __init__(self, steps, journal, clock, latency_s=0.0):
        self.steps = list(steps)
        self.journal = journal
        self.clock = clock
        self.latency_s = latency_s
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        self.journal.append(("send", request.method, request.url))
        if self.latency_s:
            self.clock.advance(self.latency_s)
        if not self.steps:
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


class ExplodingLog:
    def append(self, record):
        raise OSError("disk full")


def respond(status, obj=None, headers=None, raw=None):
    body = raw if raw is not None else (b"" if obj is None else json.dumps(obj).encode())
    return api.Response(status, dict(headers or {}), body)


def rig(steps=(), *, deny=(), refuse_body=False, refuse_live=False, guard_cls=RecordingGuard,
        api_log=None, seed=0, latency_s=0.0, **client_kwargs):
    journal = []
    clock = FakeClock()
    sleeps = []
    original_sleep = clock.sleep

    def recording_sleep(seconds):
        sleeps.append(seconds)
        original_sleep(seconds)

    clock.sleep = recording_sleep  # every client sleep goes through the clock: record it
    transport = FakeTransport(steps, journal, clock, latency_s)
    guard = guard_cls(journal, deny, refuse_body, refuse_live)
    client = api.RunPodClient(KEY, transport, guard, clock, api_log, retry_seed=seed, **client_kwargs)
    return types.SimpleNamespace(
        client=client, transport=transport, guard=guard, clock=clock, journal=journal, sleeps=sleeps
    )


def backoffs(seed=0, n=5, base=1.0, cap=30.0):
    """The client's backoff for attempts 1..n: base * 2^(k-1), capped, times 1 + 25% jitter."""
    rng = random.Random(seed)
    return [min(cap, base * 2 ** (k - 1)) * (1.0 + 0.25 * rng.random()) for k in range(1, n + 1)]


def page(items, pagination=None):
    """One endpoint-list page; the last page by default."""
    return {"endpoints": items, "pagination": LAST_PAGE if pagination is None else pagination}


def marker(value):
    """bodies.redact_body's format, computed independently."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return "<sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest() + ">"


def contains_key(value, name):
    if isinstance(value, dict):
        return name in value or any(contains_key(v, name) for v in value.values())
    if isinstance(value, list):
        return any(contains_key(v, name) for v in value)
    return False


def sent(r, method=None):
    return [req for req in r.transport.requests if method is None or req.method == method]


class RequestShapeTests(unittest.TestCase):
    """Each method hits the documented URL with the right method, headers, body and guard op."""

    CASES = [
        ("list_endpoints", lambda c: c.list_endpoints(),
         respond(200, {"endpoints": [ENDPOINT], "pagination": {"hasNextPage": False, "nextCursor": None}}),
         "GET", f"{MGMT}/serverless?limit=100", ("account_read", None), None),
        ("get_endpoint", lambda c: c.get_endpoint(EID), respond(200, ENDPOINT),
         "GET", f"{MGMT}/serverless/{EID}", ("endpoint_read", EID), None),
        ("get_endpoint_teardown", lambda c: c.get_endpoint(EID, teardown=True), respond(200, ENDPOINT),
         "GET", f"{MGMT}/serverless/{EID}", ("endpoint_read", EID), None),
        ("get_endpoint_raw_env", lambda c: c.get_endpoint_raw_env(EID), respond(200, ENDPOINT),
         "GET", f"{MGMT}/serverless/{EID}", ("endpoint_read", EID), None),
        ("create_endpoint", lambda c: c.create_endpoint(CREATE_BODY), respond(201, ENDPOINT),
         "POST", f"{MGMT}/serverless", ("create", None), CREATE_BODY),
        ("list_workers", lambda c: c.list_workers(EID), respond(200, {"workers": [], "summary": {}}),
         "GET", f"{MGMT}/serverless/{EID}/workers", ("endpoint_read", EID), None),
        ("list_workers_teardown", lambda c: c.list_workers(EID, teardown=True),
         respond(200, {"workers": [], "summary": {}}),
         "GET", f"{MGMT}/serverless/{EID}/workers", ("endpoint_read", EID), None),
        ("billing_endpoint", lambda c: c.billing_serverless(EID, last_n=24), respond(200, {"records": []}),
         "GET", f"{MGMT}/billing/serverless?serverlessId={EID}&bucketSize=hour&lastN=24",
         ("endpoint_read", EID), None),
        ("billing_account",
         lambda c: c.billing_serverless(None, bucket="day", start=1_765_360_800, end=1_765_364_400.2),
         respond(200, {"records": []}), "GET",
         f"{MGMT}/billing/serverless?bucketSize=day"
         "&startTime=2025-12-10T10%3A00%3A00Z&endTime=2025-12-10T11%3A00%3A01Z",
         ("account_read", None), None),
        ("balance", lambda c: c.balance(), respond(200, {"balanceAmount": 1.0}),
         "GET", f"{MGMT}/billing/balance", ("account_read", None), None),
        ("account_limits", lambda c: c.account_limits(), respond(200, {"serverlessWorkers": {"limit": 5}}),
         "GET", f"{MGMT}/account/limits", ("account_read", None), None),
        ("catalog_gpus", lambda c: c.catalog_gpus(),
         respond(200, {"gpus": [{"id": "GPU-A", "pool": "POOL_A"}]}),
         "GET", f"{MGMT}/catalog/gpus", ("account_read", None), None),
        ("account_id", lambda c: c.account_id(), respond(200, {"id": ACCOUNT_ID, "email": None}),
         "GET", f"{MGMT}/account", ("account_read", None), None),
        ("run", lambda c: c.run(EID, NOOP, POLICY),
         respond(200, {"id": JOB, "status": "IN_QUEUE"}), "POST", f"{JOBS}/{EID}/run", ("job", EID),
         {"input": NOOP, "policy": POLICY}),
        ("status", lambda c: c.status(EID, JOB), respond(200, {"id": JOB, "status": "IN_QUEUE"}),
         "GET", f"{JOBS}/{EID}/status/{JOB}", ("job", EID), None),
        ("cancel", lambda c: c.cancel(EID, JOB), respond(200, {"id": JOB, "status": "CANCELLED"}),
         "POST", f"{JOBS}/{EID}/cancel/{JOB}", ("job", EID), None),
        ("health", lambda c: c.health(EID), respond(200, {"jobs": {}, "workers": {}}),
         "GET", f"{JOBS}/{EID}/health", ("job", EID), None),
        ("purge_queue", lambda c: c.purge_queue(EID), respond(200, {"removed": 0, "status": "completed"}),
         "POST", f"{JOBS}/{EID}/purge-queue", ("job", EID), None),
    ]

    def assert_common_headers(self, req):
        self.assertEqual(req.header("authorization"), f"Bearer {KEY}")
        self.assertEqual(req.header("Accept"), "application/json")
        self.assertTrue(req.header("User-Agent").startswith("s2zbench/"))
        self.assertEqual(req.timeout_s, 60.0)

    def test_urls_methods_headers_bodies_and_guard_ops(self):
        for name, call, response, method, url, guard_call, body in self.CASES:
            with self.subTest(name):
                r = rig([response])
                call(r.client)
                self.assertEqual(len(r.transport.requests), 1)
                req = r.transport.requests[0]
                self.assertEqual(req.method, method)
                self.assertEqual(req.url, url)
                self.assert_common_headers(req)
                self.assertEqual(r.guard.calls, [guard_call])
                if body is None:
                    self.assertIsNone(req.body)
                    self.assertIsNone(req.header("Content-Type"))
                else:
                    self.assertEqual(req.header("Content-Type"), "application/json")
                    self.assertEqual(json.loads(req.body), body)

    def test_patch_re_reads_the_endpoint_then_sends_the_body(self):
        r = rig([respond(200, ENDPOINT), respond(200, ENDPOINT)])
        r.client.patch_endpoint(EID, PATCH_BODY)
        url = f"{MGMT}/serverless/{EID}"
        self.assertEqual(r.journal, [
            ("guard", "endpoint_write", EID), ("check_body", "endpoint_write"),
            ("send", "GET", url), ("verify_live", EID), ("send", "PATCH", url),
        ])
        get, patch = r.transport.requests
        self.assertIsNone(get.body)
        self.assert_common_headers(patch)
        self.assertEqual(patch.header("Content-Type"), "application/json")
        self.assertEqual(json.loads(patch.body), PATCH_BODY)
        self.assertEqual(r.guard.calls, [("endpoint_write", EID)])

    def test_delete_re_reads_the_endpoint_then_deletes(self):
        r = rig([respond(200, ENDPOINT), respond(204)])
        self.assertIsNone(r.client.delete_endpoint(EID))
        url = f"{MGMT}/serverless/{EID}"
        self.assertEqual(r.journal, [
            ("guard", "endpoint_write", EID), ("send", "GET", url),
            ("verify_live", EID), ("send", "DELETE", url),
        ])
        self.assertIsNone(r.transport.requests[1].body)
        self.assertEqual(r.guard.body_calls, [])

    def test_run_accepts_201_as_the_repo_observed(self):
        r = rig([respond(201, {"id": JOB, "status": "IN_QUEUE"})])
        self.assertEqual(r.client.run(EID, NOOP, POLICY)["id"], JOB)

    def test_return_values(self):
        gpus = [{"id": "GPU-A", "pool": "POOL_A", "price": {"serverless": 1.0}}]
        r = rig([respond(200, {"gpus": gpus}), respond(200, {"workers": [], "summary": {"total": 0}})])
        self.assertEqual(r.client.catalog_gpus(), gpus)
        self.assertEqual(r.client.list_workers(EID), {"workers": [], "summary": {"total": 0}})


class GuardTests(unittest.TestCase):
    def test_guard_runs_before_the_request(self):
        r = rig([respond(200, ENDPOINT)])
        r.client.get_endpoint(EID)
        self.assertEqual(
            r.journal,
            [("guard", "endpoint_read", EID), ("send", "GET", f"{MGMT}/serverless/{EID}")],
        )

    def test_guard_refusal_sends_nothing(self):
        calls = {
            "get_endpoint": lambda c: c.get_endpoint(PROD),
            "get_endpoint_teardown": lambda c: c.get_endpoint(PROD, teardown=True),
            "get_endpoint_raw_env": lambda c: c.get_endpoint_raw_env(PROD),
            "patch_endpoint": lambda c: c.patch_endpoint(PROD, PATCH_BODY),
            "delete_endpoint": lambda c: c.delete_endpoint(PROD),
            "list_workers": lambda c: c.list_workers(PROD, teardown=True),
            "billing_serverless": lambda c: c.billing_serverless(PROD),
            "run": lambda c: c.run(PROD, NOOP, POLICY),
            "status": lambda c: c.status(PROD, JOB),
            "cancel": lambda c: c.cancel(PROD, JOB),
            "health": lambda c: c.health(PROD),
            "purge_queue": lambda c: c.purge_queue(PROD),
        }
        for name, call in calls.items():
            with self.subTest(name):
                r = rig([respond(200, ENDPOINT)], deny={PROD})
                with self.assertRaises(Denied):
                    call(r.client)
                self.assertEqual(r.transport.requests, [])
                self.assertEqual((r.guard.body_calls, r.guard.live_calls), ([], []))

    def test_account_level_calls_are_guarded_too(self):
        calls = {
            "list_endpoints": lambda c: c.list_endpoints(),
            "create_endpoint": lambda c: c.create_endpoint(CREATE_BODY),
            "balance": lambda c: c.balance(),
            "account_limits": lambda c: c.account_limits(),
            "catalog_gpus": lambda c: c.catalog_gpus(),
            "account_id": lambda c: c.account_id(),
            "billing_account": lambda c: c.billing_serverless(None),
        }
        for name, call in calls.items():
            with self.subTest(name):
                r = rig([respond(200, {})], deny={"*"})
                with self.assertRaises(Denied):
                    call(r.client)
                self.assertEqual(r.transport.requests, [])
                self.assertEqual(r.guard.body_calls, [])

    def test_guard_runs_before_argument_validation(self):
        r = rig(deny={"*"})
        with self.assertRaises(Denied):
            r.client.get_endpoint("../billing")
        with self.assertRaises(Denied):
            r.client.run("../x", "not an input", "not a policy")
        with self.assertRaises(Denied):
            r.client.patch_endpoint("a/b", "not a body")
        self.assertEqual(r.transport.requests, [])

    def test_client_requires_a_guard_with_all_three_hooks(self):
        class OnlyCheck:
            def check(self, op, endpoint_id):
                pass

        class NoVerify(OnlyCheck):
            def check_body(self, op, body):
                pass

        for guard in (None, OnlyCheck(), NoVerify()):
            with self.subTest(guard=type(guard).__name__):
                with self.assertRaises(TypeError):
                    api.RunPodClient(KEY, lambda req: respond(200, {}), guard, FakeClock())


class BodyPolicyTests(unittest.TestCase):
    """guard.check_body sees the create and PATCH bodies before anything is sent."""

    def test_check_body_runs_before_the_create_is_sent(self):
        r = rig([respond(201, ENDPOINT)])
        r.client.create_endpoint(CREATE_BODY)
        self.assertEqual(r.journal, [
            ("guard", "create", None), ("check_body", "create"), ("send", "POST", f"{MGMT}/serverless"),
        ])
        self.assertEqual(r.guard.body_calls, [("create", CREATE_BODY)])
        self.assertEqual(json.loads(r.transport.requests[0].body), CREATE_BODY)

    def test_a_refused_create_body_is_never_sent(self):
        r = rig([respond(201, ENDPOINT)], refuse_body=True)
        with self.assertRaises(NotAllowed):
            r.client.create_endpoint({"name": "anything", "workers": {"min": 2, "max": 5}})
        self.assertEqual(r.transport.requests, [])

    def test_check_body_runs_before_the_patch_and_before_its_re_read(self):
        r = rig([respond(200, ENDPOINT), respond(200, ENDPOINT)])
        r.client.patch_endpoint(EID, PATCH_BODY)
        self.assertEqual(r.guard.body_calls, [("endpoint_write", PATCH_BODY)])
        self.assertLess(r.journal.index(("check_body", "endpoint_write")),
                        r.journal.index(("send", "GET", f"{MGMT}/serverless/{EID}")))

    def test_a_refused_patch_body_sends_nothing_at_all(self):
        r = rig([respond(200, ENDPOINT), respond(200, ENDPOINT)], refuse_body=True)
        with self.assertRaises(NotAllowed):
            r.client.patch_endpoint(EID, {"workers": {"min": 3, "max": 3}})
        self.assertEqual(r.transport.requests, [])
        self.assertEqual(r.guard.live_calls, [])

    def test_the_guard_cannot_change_what_is_sent(self):
        r = rig([respond(201, ENDPOINT), respond(200, ENDPOINT), respond(200, ENDPOINT)],
                guard_cls=MutatingGuard)
        body = json.loads(json.dumps(CREATE_BODY))
        r.client.create_endpoint(body)
        r.client.patch_endpoint(EID, PATCH_BODY)
        self.assertEqual(json.loads(sent(r, "POST")[0].body), CREATE_BODY)
        self.assertEqual(json.loads(sent(r, "PATCH")[0].body), PATCH_BODY)
        self.assertEqual(body, CREATE_BODY)  # the caller's dict is untouched too
        self.assertEqual(PATCH_BODY, {"workers": {"min": 0, "max": 0, "idleTimeout": 5}})


class LiveCheckTests(unittest.TestCase):
    """Every PATCH and DELETE is preceded by a GET that guard.verify_live must accept."""

    MUTATIONS = {
        "patch_endpoint": (lambda c: c.patch_endpoint(EID, PATCH_BODY), respond(200, ENDPOINT), "PATCH"),
        "delete_endpoint": (lambda c: c.delete_endpoint(EID), respond(204), "DELETE"),
    }

    def test_verify_live_sees_the_re_read_with_env_hashed(self):
        live = {**ENDPOINT, "env": {**BENCH_ENV, **SECRET_ENV}}
        for name, (call, answer, method) in self.MUTATIONS.items():
            with self.subTest(name):
                r = rig([respond(200, live), answer])
                call(r.client)
                self.assertEqual(len(r.guard.live_calls), 1)
                eid, obj = r.guard.live_calls[0]
                self.assertEqual((eid, obj["id"], obj["name"]), (EID, EID, NAME))
                self.assertEqual(obj["env"], {k: marker(v) for k, v in live["env"].items()})
                for value in live["env"].values():
                    self.assertNotIn(value, json.dumps(obj))
                self.assertLess(r.journal.index(("verify_live", EID)),
                                r.journal.index(("send", method, f"{MGMT}/serverless/{EID}")))

    def test_not_allowed_from_verify_live_prevents_the_mutation(self):
        for name, (call, answer, method) in self.MUTATIONS.items():
            with self.subTest(name):
                r = rig([respond(200, {**ENDPOINT, "name": "prod-like-name"}), answer], refuse_live=True)
                with self.assertRaises(NotAllowed):
                    call(r.client)
                self.assertEqual([req.method for req in r.transport.requests], ["GET"])
                self.assertEqual(sent(r, method), [])

    def test_a_404_re_read_raises_api_error_without_sending_the_mutation(self):
        for name, (call, answer, method) in self.MUTATIONS.items():
            with self.subTest(name):
                r = rig([respond(404, {"title": "Not Found", "status": 404}), answer])
                with self.assertRaises(api.ApiError) as cm:
                    call(r.client)
                self.assertEqual(cm.exception.status, 404)
                self.assertEqual(cm.exception.path, f"/v2/serverless/{EID}")
                self.assertIn(f"{method} not sent", cm.exception.detail)
                self.assertNotIsInstance(cm.exception, api.UnexpectedResponse)
                self.assertEqual([req.method for req in r.transport.requests], ["GET"])
                self.assertEqual(r.guard.live_calls, [])

    def test_a_re_read_of_another_endpoint_is_refused_even_by_a_lax_guard(self):
        for name, (call, answer, method) in self.MUTATIONS.items():
            with self.subTest(name):
                r = rig([respond(200, {**ENDPOINT, "id": OTHER_EID}), answer])
                with self.assertRaises(api.UnexpectedResponse):
                    call(r.client)
                self.assertEqual(sent(r, method), [])

    def test_a_failed_re_read_sends_no_mutation(self):
        failures = {
            "403": [respond(403, {"title": "Forbidden"})],
            "5xx": [respond(503)] * 5,
            "timeouts": [api.TransportTimeout("t")] * 5,
            "bad json": [respond(200, raw=b"<html>")],
        }
        for name, (call, answer, method) in self.MUTATIONS.items():
            for label, steps in failures.items():
                with self.subTest(name, failure=label):
                    r = rig(steps + [answer])
                    with self.assertRaises((api.ApiError, api.TransportError)):
                        call(r.client)
                    self.assertEqual(sent(r, method), [])
                    self.assertEqual(r.guard.live_calls, [])


class EnvRedactionTests(unittest.TestCase):
    def test_get_endpoint_hashes_every_env_value_at_any_depth(self):
        obj = {
            **ENDPOINT,
            "env": {**BENCH_ENV, **SECRET_ENV, "NUMERIC": 7},
            "template": {"id": "template-aaaa", "env": SECRET_ENV},
            "releases": [{"diff": {"env": {"APP_INTERNAL_API_BASE": SECRET_ENV["APP_INTERNAL_API_BASE"]}}}],
        }
        r = rig([respond(200, obj)])
        got = r.client.get_endpoint(EID)
        self.assertEqual(got["env"], {k: marker(v) for k, v in obj["env"].items()})
        self.assertEqual(got["env"]["NUMERIC"], marker(7))
        self.assertEqual(got["template"], {"id": "template-aaaa",
                                           "env": {k: marker(v) for k, v in SECRET_ENV.items()}})
        self.assertEqual(got["releases"][0]["diff"]["env"]["APP_INTERNAL_API_BASE"],
                         marker(SECRET_ENV["APP_INTERNAL_API_BASE"]))
        self.assertEqual((got["id"], got["name"], got["workers"]), (EID, NAME, ENDPOINT["workers"]))
        dumped = json.dumps(got)
        for value in list(BENCH_ENV.values()) + list(SECRET_ENV.values()):
            self.assertNotIn(value, dumped)

    def test_odd_env_shapes_cannot_leak(self):
        cases = {"a string": "APP_INTERNAL_API_BASE=https://internal.example.invalid/x",
                 "a list": ["https://internal.example.invalid/x"]}
        for label, env in cases.items():
            with self.subTest(label):
                r = rig([respond(200, {**ENDPOINT, "env": env})])
                got = r.client.get_endpoint(EID)
                self.assertEqual(got["env"], marker(env))
                self.assertNotIn("internal.example.invalid", json.dumps(got))
        r = rig([respond(200, {**ENDPOINT, "env": None})])
        self.assertIsNone(r.client.get_endpoint(EID)["env"])

    def test_teardown_reads_are_hashed_too(self):
        r = rig([respond(200, ENDPOINT)])
        got = r.client.get_endpoint(EID, teardown=True)
        self.assertEqual(got["env"]["BENCH_RUN_ID"], marker("run-0001"))

    def test_raw_env_is_available_only_through_get_endpoint_raw_env(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            r = rig([respond(200, ENDPOINT)], api_log=JsonlLog(path))
            self.assertEqual(r.client.get_endpoint_raw_env(EID), ENDPOINT)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        for value in BENCH_ENV.values():
            self.assertNotIn(value, text)

    def test_create_and_patch_results_hash_env(self):
        r = rig([respond(201, ENDPOINT), respond(200, ENDPOINT), respond(200, ENDPOINT)])
        created = r.client.create_endpoint(CREATE_BODY)
        patched = r.client.patch_endpoint(EID, PATCH_BODY)
        for got in (created, patched):
            self.assertEqual(got["id"], EID)
            self.assertEqual(got["env"], {k: marker(v) for k, v in BENCH_ENV.items()})


class ListEndpointsTests(unittest.TestCase):
    def test_rows_are_minimal_and_pagination_is_followed(self):
        prod = {"id": PROD, "name": "prod-like-name", "env": SECRET_ENV, "template": {"env": SECRET_ENV},
                "image": "registry.example.invalid/ns/repo:tag@sha256:" + "0" * 64,
                "registry": REG, "templateId": "template-aaaa", "userId": "user-aaaa",
                "workers": {"min": 0, "max": 1, "idleTimeout": 5, "initTimeout": 600}}
        page1 = {"endpoints": [prod], "pagination": {"hasNextPage": True, "nextCursor": "cursor-0002"}}
        page2 = {"endpoints": [ENDPOINT], "pagination": {"hasNextPage": False, "nextCursor": None}}
        r = rig([respond(200, page1), respond(200, page2)])
        rows = r.client.list_endpoints()
        self.assertEqual(rows, [
            {"id": PROD, "name": "prod-like-name", "workers": {"min": 0, "max": 1, "idleTimeout": 5}},
            {"id": EID, "name": NAME, "workers": {"min": 0, "max": 1, "idleTimeout": 5}},
        ])
        dumped = json.dumps(rows)
        for value in list(SECRET_ENV.values()) + list(BENCH_ENV.values()):
            self.assertNotIn(value, dumped)
        for leaked in ("registry.example.invalid", REG, "template-aaaa", "user-aaaa", "initTimeout"):
            self.assertNotIn(leaked, dumped)
        self.assertEqual(
            [req.url for req in r.transport.requests],
            [f"{MGMT}/serverless?limit=100", f"{MGMT}/serverless?limit=100&cursor=cursor-0002"],
        )
        self.assertEqual(r.guard.calls, [("account_read", None)])

    def test_non_scalar_fields_become_none(self):
        odd = {"id": EID, "name": {"nested": "x"}, "workers": "not an object"}
        odd_workers = {"id": OTHER_EID, "name": NAME, "workers": {"min": [0], "max": {"env": SECRET_ENV}}}
        r = rig([respond(200, {"endpoints": [odd, odd_workers],
                               "pagination": {"hasNextPage": False, "nextCursor": None}})])
        self.assertEqual(r.client.list_endpoints(), [
            {"id": EID, "name": None, "workers": {"min": None, "max": None, "idleTimeout": None}},
            {"id": OTHER_EID, "name": NAME, "workers": {"min": None, "max": None, "idleTimeout": None}},
        ])

    def test_repeated_cursor_is_refused(self):
        page = {"endpoints": [ENDPOINT], "pagination": {"hasNextPage": True, "nextCursor": "cursor-same"}}
        other = {"endpoints": [{"id": OTHER_EID}],
                 "pagination": {"hasNextPage": True, "nextCursor": "cursor-same"}}
        r = rig([respond(200, page), respond(200, other)])
        with self.assertRaises(api.UnexpectedResponse):
            r.client.list_endpoints()

    def test_page_with_nothing_new_is_refused(self):
        # RunPod ignores unknown query parameters: a renamed cursor would return page 1 forever.
        first = {"endpoints": [ENDPOINT], "pagination": {"hasNextPage": True, "nextCursor": "cursor-0002"}}
        again = {"endpoints": [ENDPOINT], "pagination": {"hasNextPage": True, "nextCursor": "cursor-0003"}}
        r = rig([respond(200, first), respond(200, again)])
        with self.assertRaises(api.UnexpectedResponse):
            r.client.list_endpoints()
        self.assertEqual(len(r.transport.requests), 2)

    def test_malformed_lists_are_refused(self):
        for body in ({"pagination": {}}, {"endpoints": "nope"}, {"endpoints": [{"name": "no-id"}]},
                     {"endpoints": [{"id": "bad/id"}]}, {"endpoints": [{"id": 42}]}):
            with self.subTest(body=body):
                r = rig([respond(200, body)])
                with self.assertRaises(api.UnexpectedResponse):
                    r.client.list_endpoints()

    def test_strip_env_helper_does_not_mutate(self):
        original = {"id": "x", "env": {"A": "1"}, "nested": [{"env": {}, "keep": 1}]}
        self.assertEqual(api.strip_env(original), {"id": "x", "nested": [{"keep": 1}]})
        self.assertIn("env", original)


class StatusCodeTests(unittest.TestCase):
    def test_404_gives_none_where_documented(self):
        calls = {
            "get_endpoint": lambda c: c.get_endpoint(EID),
            "get_endpoint_teardown": lambda c: c.get_endpoint(EID, teardown=True),
            "get_endpoint_raw_env": lambda c: c.get_endpoint_raw_env(EID),
            "list_workers": lambda c: c.list_workers(EID),
            "status": lambda c: c.status(EID, JOB),
        }
        for name, call in calls.items():
            with self.subTest(name):
                r = rig([respond(404, {"title": "Not Found", "status": 404})])
                self.assertIsNone(call(r.client))
                self.assertEqual(len(r.transport.requests), 1)

    def test_404_elsewhere_is_an_api_error(self):
        r = rig([respond(404, {"title": "Not Found", "status": 404, "detail": "no such endpoint"})])
        with self.assertRaises(api.ApiError) as cm:
            r.client.health(EID)
        self.assertEqual(cm.exception.status, 404)
        self.assertEqual(cm.exception.path, f"/v2/{EID}/health")

    def test_problem_detail_is_kept(self):
        problem = {"title": "Forbidden", "status": 403, "detail": "key lacks serverless:read"}
        r = rig([respond(403, problem, {"Content-Type": "application/problem+json"})])
        with self.assertRaises(api.ApiError) as cm:
            r.client.get_endpoint(EID)
        err = cm.exception
        self.assertEqual((err.status, err.path), (403, f"/v2/serverless/{EID}"))
        self.assertEqual(err.detail, "key lacks serverless:read")
        self.assertIn("HTTP 403", str(err))

    def test_create_expects_201(self):
        r = rig([respond(201, ENDPOINT)])
        self.assertEqual(r.client.create_endpoint(CREATE_BODY)["id"], EID)

    def test_create_with_other_2xx_or_no_id_is_outcome_unknown(self):
        responses = (respond(200, ENDPOINT), respond(201, {"name": "no-id"}), respond(201, raw=b"<html>"))
        for response in responses:
            with self.subTest(status=response.status, body=response.body[:20]):
                r = rig([response])
                with self.assertRaises(api.OutcomeUnknown) as cm:
                    r.client.create_endpoint(CREATE_BODY)
                self.assertEqual(cm.exception.status, response.status)
                self.assertEqual(len(r.transport.requests), 1)

    def test_create_validation_error_is_an_api_error(self):
        problem = {"title": "Unprocessable Entity", "status": 422,
                   "detail": "validation failed", "errors": ["additional properties 'x' not allowed"]}
        r = rig([respond(422, problem)])
        with self.assertRaises(api.ApiError) as cm:
            r.client.create_endpoint({**CREATE_BODY, "x": 1})
        self.assertEqual(cm.exception.status, 422)
        self.assertEqual(cm.exception.detail, "validation failed")
        self.assertNotIsInstance(cm.exception, api.OutcomeUnknown)

    def test_patch_expects_200(self):
        r = rig([respond(200, ENDPOINT), respond(200, ENDPOINT)])
        self.assertEqual(r.client.patch_endpoint(EID, PATCH_BODY)["id"], EID)
        r = rig([respond(200, ENDPOINT), respond(204)])
        with self.assertRaises(api.OutcomeUnknown):
            r.client.patch_endpoint(EID, PATCH_BODY)

    def test_delete_answered_404_is_api_error_and_200_is_outcome_unknown(self):
        r = rig([respond(200, ENDPOINT), respond(404, {"title": "Not Found"})])
        with self.assertRaises(api.ApiError) as cm:
            r.client.delete_endpoint(EID)
        self.assertEqual(cm.exception.status, 404)
        r = rig([respond(200, ENDPOINT), respond(200, {})])
        with self.assertRaises(api.OutcomeUnknown):
            r.client.delete_endpoint(EID)

    def test_bad_json_on_a_read_is_unexpected_response(self):
        for raw in (b"not json", b'{"id": "a", "id": "b"}', b'{"x": NaN}', b"[1, 2]", b"\xff\xfe"):
            with self.subTest(raw=raw):
                r = rig([respond(200, raw=raw)])
                with self.assertRaises(api.UnexpectedResponse):
                    r.client.get_endpoint(EID)


class ErrorDetailTests(unittest.TestCase):
    """An ApiError never echoes a raw body: only detail/title/message/error strings."""

    LIST_WITH_ENV = {"endpoints": [{"id": PROD, "name": "prod-like-name", "env": SECRET_ENV}],
                     "pagination": {"hasNextPage": False, "nextCursor": None}}

    def assert_no_body(self, err, *also):
        texts = (str(err), repr(err), repr(err.args))
        for text in texts:
            for value in list(SECRET_ENV.values()) + list(also):
                self.assertNotIn(value, text)

    def test_odd_status_with_an_endpoint_list_gives_only_the_status(self):
        r = rig([respond(203, self.LIST_WITH_ENV)])
        with self.assertRaises(api.ApiError) as cm:
            r.client.list_endpoints()
        self.assertEqual((cm.exception.status, cm.exception.detail), (203, "HTTP 203"))
        self.assert_no_body(cm.exception, PROD, "prod-like-name")

    def test_bodies_without_problem_strings_give_only_the_status(self):
        bodies = {
            "endpoint list": respond(400, self.LIST_WITH_ENV),
            "error object": respond(409, {"error": {"message": "x", "env": SECRET_ENV}}),
            "html": respond(400, raw=f"<html>{SECRET_ENV['APP_INTERNAL_API_BASE']}</html>".encode()),
            "json array": respond(400, [SECRET_ENV]),
            "empty": respond(400, raw=b""),
        }
        for label, response in bodies.items():
            with self.subTest(label):
                r = rig([response])
                with self.assertRaises(api.ApiError) as cm:
                    r.client.get_endpoint(EID)
                self.assertEqual(cm.exception.detail, f"HTTP {response.status}")
                self.assert_no_body(cm.exception, PROD)

    def test_validation_messages_quoting_values_are_not_echoed(self):
        problem = {"title": "Unprocessable Entity", "detail": "validation failed",
                   "errors": [f"env.APP_INTERNAL_API_BASE: {SECRET_ENV['APP_INTERNAL_API_BASE']}"]}
        r = rig([respond(422, problem)])
        with self.assertRaises(api.ApiError) as cm:
            r.client.create_endpoint(CREATE_BODY)
        self.assertEqual(cm.exception.detail, "validation failed")
        self.assert_no_body(cm.exception)

    def test_problem_fields_are_used_in_order_after_strip_env(self):
        cases = [
            ({"detail": "d", "title": "t", "message": "m", "error": "e"}, "d"),
            ({"detail": "  ", "title": "t", "message": "m"}, "t"),
            ({"message": "m", "error": "e", "env": SECRET_ENV}, "m"),
            ({"error": "endpoint not found"}, "endpoint not found"),
            ({"detail": 42, "error": "e"}, "e"),
        ]
        for body, expected in cases:
            with self.subTest(body=body):
                r = rig([respond(400, body)])
                with self.assertRaises(api.ApiError) as cm:
                    r.client.get_endpoint(EID)
                self.assertEqual(cm.exception.detail, expected)

    def test_outcome_unknown_reasons_follow_the_same_rule(self):
        r = rig([respond(502, self.LIST_WITH_ENV)])
        with self.assertRaises(api.OutcomeUnknown) as cm:
            r.client.create_endpoint(CREATE_BODY)
        self.assertEqual(cm.exception.reason, "HTTP 502")
        self.assert_no_body(cm.exception, PROD)
        r = rig([respond(503, {"title": "Service Unavailable"})])
        with self.assertRaises(api.OutcomeUnknown) as cm:
            r.client.run(EID, NOOP, POLICY)
        self.assertEqual(cm.exception.reason, "HTTP 503: Service Unavailable")


class RetryTests(unittest.TestCase):
    # name -> (call, steps before the mutation's own answer, mutation method)
    MUTATIONS = {
        "create_endpoint": (lambda c: c.create_endpoint(CREATE_BODY), [], "POST"),
        "patch_endpoint": (lambda c: c.patch_endpoint(EID, PATCH_BODY), [respond(200, ENDPOINT)], "PATCH"),
        "delete_endpoint": (lambda c: c.delete_endpoint(EID), [respond(200, ENDPOINT)], "DELETE"),
        "run": (lambda c: c.run(EID, NOOP, POLICY), [], "POST"),
        "cancel": (lambda c: c.cancel(EID, JOB), [], "POST"),
        "purge_queue": (lambda c: c.purge_queue(EID), [], "POST"),
    }

    def test_mutation_timeout_is_outcome_unknown_and_not_retried(self):
        for failure in (api.TransportTimeout("timed out"), TimeoutError("read timed out")):
            for name, (call, before, method) in self.MUTATIONS.items():
                with self.subTest(name, failure=type(failure).__name__):
                    r = rig(before + [failure, respond(201, ENDPOINT)])
                    with self.assertRaises(api.OutcomeUnknown) as cm:
                        call(r.client)
                    self.assertIsNone(cm.exception.status)
                    self.assertEqual(len(sent(r, method)), 1)
                    self.assertEqual(r.sleeps, [])

    def test_mutation_server_error_is_outcome_unknown_and_not_retried(self):
        for name, (call, before, method) in self.MUTATIONS.items():
            with self.subTest(name):
                r = rig(before + [respond(503, {"title": "Service Unavailable"}), respond(201, ENDPOINT)])
                with self.assertRaises(api.OutcomeUnknown) as cm:
                    call(r.client)
                self.assertEqual(cm.exception.status, 503)
                self.assertEqual(len(sent(r, method)), 1)
                self.assertEqual(r.sleeps, [])

    def test_mutation_429_raises_throttled_and_is_not_retried(self):
        for name, (call, before, method) in self.MUTATIONS.items():
            with self.subTest(name):
                refused = respond(429, {"detail": "minute window exhausted"}, {"Retry-After": "5"})
                r = rig(before + [refused, respond(201, ENDPOINT)])
                with self.assertRaises(api.Throttled) as cm:
                    call(r.client)
                self.assertEqual((cm.exception.status, cm.exception.wait_s), (429, 5.0))
                self.assertEqual(cm.exception.method, method)
                self.assertEqual(len(sent(r, method)), 1)
                self.assertEqual(r.sleeps, [])

    def test_get_retried_on_503_then_succeeds(self):
        r = rig([respond(503), respond(503), respond(200, ENDPOINT)])
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(len(r.transport.requests), 3)
        self.assertEqual(len(r.sleeps), 2)
        self.assertTrue(1.0 <= r.sleeps[0] <= 1.25, r.sleeps)
        self.assertTrue(2.0 <= r.sleeps[1] <= 2.5, r.sleeps)

    def test_get_gives_up_after_five_tries(self):
        r = rig([respond(502)] * 5)
        with self.assertRaises(api.ApiError) as cm:
            r.client.list_workers(EID)
        self.assertEqual(cm.exception.status, 502)
        self.assertEqual(len(r.transport.requests), 5)
        self.assertEqual(len(r.sleeps), 4)

    def test_get_retried_after_timeouts(self):
        r = rig([api.TransportTimeout("t"), TimeoutError("t"), respond(200, {"jobs": {}, "workers": {}})])
        self.assertEqual(r.client.health(EID), {"jobs": {}, "workers": {}})
        self.assertEqual(len(r.transport.requests), 3)

    def test_get_timeouts_exhausted_raise_transport_timeout(self):
        r = rig([api.TransportTimeout("t")] * 5)
        with self.assertRaises(api.TransportTimeout) as cm:
            r.client.status(EID, JOB)
        self.assertIn("after 5 tries", str(cm.exception))
        self.assertEqual(len(r.transport.requests), 5)

    def test_non_retryable_transport_error_is_raised_at_once(self):
        r = rig([api.ResponseTooLarge("too big"), respond(200, ENDPOINT)])
        with self.assertRaises(api.ResponseTooLarge):
            r.client.get_endpoint(EID)
        self.assertEqual(len(r.transport.requests), 1)

    def test_jitter_is_deterministic_per_seed(self):
        def sleeps_for(seed):
            r = rig([respond(500)] * 4 + [respond(200, ENDPOINT)], seed=seed)
            r.client.get_endpoint(EID)
            return r.sleeps

        self.assertEqual(sleeps_for(7), sleeps_for(7))
        self.assertNotEqual(sleeps_for(7), sleeps_for(8))
        for attempt, delay in enumerate(sleeps_for(7), start=1):
            nominal = 2 ** (attempt - 1)
            self.assertTrue(nominal <= delay <= nominal * 1.25, (attempt, delay))

    def test_429_retry_after_seconds_is_honoured(self):
        r = rig([respond(429, {"detail": "slow down"}, {"Retry-After": "7"}), respond(200, ENDPOINT)])
        start = r.clock.time()
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(r.sleeps, [7.0])
        self.assertAlmostEqual(r.clock.time() - start, 7.0)

    def test_429_retry_after_http_date_is_honoured(self):
        r = rig()
        when = email.utils.formatdate(r.clock.time() + 9, usegmt=True)
        r.transport.steps = [
            respond(429, None, {"Retry-After": when}),
            respond(200, {"id": JOB, "status": "IN_QUEUE"}),
        ]
        start = r.clock.time()
        r.client.status(EID, JOB)
        self.assertAlmostEqual(r.clock.time() - start, 9.0)

    def test_429_without_retry_after_backs_off(self):
        r = rig([respond(429), respond(200, ENDPOINT)])
        r.client.get_endpoint(EID)
        self.assertEqual(len(r.sleeps), 1)
        self.assertTrue(1.0 <= r.sleeps[0] <= 1.25)

    def test_get_429_on_the_last_try_raises_throttled(self):
        # v0.5 (A3): each delay is max(Retry-After, backoff), so a 1 s Retry-After never
        # undercuts the backoff; the final Throttled reports the same delay for the next try.
        r = rig([respond(429, None, {"Retry-After": "1"})] * 5)
        with self.assertRaises(api.Throttled) as cm:
            r.client.status(EID, JOB)
        delays = [max(1.0, b) for b in backoffs()]
        self.assertEqual(cm.exception.status, 429)
        self.assertAlmostEqual(cm.exception.wait_s, delays[4])
        self.assertEqual(len(r.transport.requests), 5)
        self.assertEqual(r.sleeps, delays[:4])

    def test_retry_after_parser(self):
        self.assertEqual(api.parse_retry_after("12", 0.0), 12.0)
        self.assertEqual(api.parse_retry_after("0.5", 0.0), 0.5)
        self.assertIsNone(api.parse_retry_after(None, 0.0))
        self.assertIsNone(api.parse_retry_after("soon", 0.0))
        self.assertLessEqual(api.parse_retry_after("1e12", 0.0), 86_460.0)
        self.assertEqual(api.parse_retry_after("inf", 0.0), 86_460.0)
        self.assertIsNone(api.parse_retry_after("nan", 0.0))
        # v0.5 (A3): a value of 0 or less, or a date already past, counts as absent.
        for value in ("0", " -4 ", "-0.1", "Wed, 10 Dec 2025 09:59:00 GMT"):
            with self.subTest(value=value):
                self.assertIsNone(api.parse_retry_after(value, IMF_EPOCH))
        self.assertEqual(api.parse_retry_after(IMF_DATE, IMF_EPOCH - 9.0), 9.0)


class ThrottleTests(unittest.TestCase):
    """No call sleeps past max_sleep_s; longer waits raise Throttled so the driver keeps control."""

    def test_retry_after_a_day_raises_throttled_with_no_long_sleep(self):
        day = {"Retry-After": "86400"}
        cases = {
            "status (job API)": (lambda c: c.status(EID, JOB), []),
            "get_endpoint": (lambda c: c.get_endpoint(EID), []),
            "list_workers teardown": (lambda c: c.list_workers(EID, teardown=True), []),
            "run": (lambda c: c.run(EID, NOOP, POLICY), []),
            "delete_endpoint": (lambda c: c.delete_endpoint(EID), [respond(200, ENDPOINT)]),
        }
        for name, (call, before) in cases.items():
            with self.subTest(name):
                r = rig(before + [respond(429, {"detail": "slow down"}, day)])
                start = r.clock.time()
                with self.assertRaises(api.Throttled) as cm:
                    call(r.client)
                self.assertEqual((cm.exception.wait_s, cm.exception.status), (86400.0, 429))
                self.assertLess(r.clock.time() - start, 1.0)
                self.assertEqual(r.sleeps, [])
                self.assertEqual(len(r.transport.requests), len(before) + 1)

    def test_no_sleep_is_longer_than_max_sleep_s(self):
        first_backoff = backoffs()[0]
        for seconds in (0, 1, 30, 59, 60, 61, 600, 3600, 86400):
            with self.subTest(retry_after=seconds):
                r = rig([respond(429, None, {"Retry-After": str(seconds)}), respond(200, ENDPOINT)])
                if seconds <= 60:
                    r.client.get_endpoint(EID)
                    # v0.5 (A3): max(Retry-After, backoff); a Retry-After of 0 counts as absent.
                    self.assertEqual(r.sleeps, [max(float(seconds), first_backoff)])
                else:
                    with self.assertRaises(api.Throttled) as cm:
                        r.client.get_endpoint(EID)
                    self.assertEqual(cm.exception.wait_s, float(seconds))
                    self.assertEqual(r.sleeps, [])
                self.assertTrue(all(s <= 60.0 for s in r.sleeps))

    def test_the_sleep_budget_covers_the_whole_call_and_resets_per_call(self):
        wait_40 = {"Retry-After": "40"}
        r = rig([respond(429, None, wait_40), respond(429, None, wait_40), respond(200, ENDPOINT)])
        with self.assertRaises(api.Throttled) as cm:
            r.client.get_endpoint(EID)
        self.assertEqual((cm.exception.wait_s, len(r.transport.requests)), (40.0, 2))
        self.assertEqual(r.sleeps, [40.0])
        # A new call has a new budget: it waits out the 40 s hold, then sends.
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(r.sleeps, [40.0, 40.0])

    def test_max_sleep_s_is_configurable(self):
        r = rig([respond(429, None, {"Retry-After": "7"})], max_sleep_s=5.0)
        with self.assertRaises(api.Throttled):
            r.client.status(EID, JOB)
        self.assertEqual(r.sleeps, [])
        r = rig([respond(429, None, {"Retry-After": "5"}), respond(200, {"id": JOB})], max_sleep_s=5.0)
        r.client.status(EID, JOB)
        self.assertEqual(r.sleeps, [5.0])

    def test_retries_of_5xx_and_timeouts_stop_when_the_budget_is_spent(self):
        r = rig([respond(503)] * 5, max_sleep_s=2.0)
        with self.assertRaises(api.ApiError) as cm:
            r.client.get_endpoint(EID)
        self.assertEqual((cm.exception.status, len(r.transport.requests)), (503, 2))
        r = rig([api.TransportTimeout("t")] * 5, max_sleep_s=2.0)
        with self.assertRaises(api.TransportTimeout):
            r.client.status(EID, JOB)
        self.assertEqual(len(r.transport.requests), 2)
        r = rig([respond(503)] * 2, max_sleep_s=0.0)
        with self.assertRaises(api.ApiError):
            r.client.get_endpoint(EID)
        self.assertEqual((len(r.transport.requests), r.sleeps), (1, []))

    def test_a_long_pause_raises_throttled_before_sending(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            r = rig([respond(200, ENDPOINT, {"RateLimit": LONG_PAUSE})], api_log=JsonlLog(path))
            r.client.get_endpoint(EID)
            self.assertAlmostEqual(r.client.throttle_remaining_s(), 1801.0)
            with self.assertRaises(api.Throttled) as cm:
                r.client.get_endpoint(EID)
            self.assertEqual(len(list(read_jsonl(path))), 1)  # nothing sent, nothing logged
        err = cm.exception
        self.assertEqual((err.wait_s, err.status, err.method), (1801.0, None, "GET"))
        self.assertEqual(err.path, f"/v2/serverless/{EID}")
        self.assertIn("not sent", str(err))
        self.assertEqual((len(r.transport.requests), r.sleeps), (1, []))

    def test_a_429_hold_is_honoured_by_teardown_calls(self):
        r = rig([respond(429, None, {"Retry-After": "600"}), respond(200, ENDPOINT)])
        with self.assertRaises(api.Throttled):
            r.client.get_endpoint(EID)
        with self.assertRaises(api.Throttled) as cm:
            r.client.get_endpoint(EID, teardown=True)
        self.assertEqual((cm.exception.wait_s, cm.exception.status), (600.0, None))
        self.assertEqual(len(r.transport.requests), 1)
        r.clock.advance(600.0)
        self.assertEqual(r.client.get_endpoint(EID, teardown=True)["id"], EID)
        self.assertEqual(r.sleeps, [])

    def test_a_short_429_hold_is_slept_by_the_next_teardown_call(self):
        r = rig([respond(200, ENDPOINT), respond(429, None, {"Retry-After": "20"}),
                 respond(200, ENDPOINT), respond(204)])
        with self.assertRaises(api.Throttled) as cm:
            r.client.delete_endpoint(EID)
        self.assertEqual((cm.exception.wait_s, cm.exception.status), (20.0, 429))
        r.client.delete_endpoint(EID)
        self.assertEqual(r.sleeps, [20.0])
        self.assertEqual([req.method for req in r.transport.requests], ["GET", "DELETE", "GET", "DELETE"])

    def test_a_host_sleep_ends_a_pause_whose_window_has_reset(self):
        # macOS stops the monotonic clock while the laptop sleeps; RunPod's windows reset on
        # wall time, so a pause must not outlast the sleep and block polls for an hour.
        r = rig([respond(200, ENDPOINT, {"RateLimit": LONG_PAUSE}), respond(200, ENDPOINT)])
        r.client.get_endpoint(EID)
        r.clock.host_sleep(1801.0)
        self.assertEqual(r.client.throttle_remaining_s(), 0.0)
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(r.sleeps, [])

    def test_setting_the_wall_clock_back_cannot_stretch_a_wait(self):
        r = rig([respond(429, None, {"Retry-After": "20"}), respond(200, ENDPOINT)], max_sleep_s=10.0)
        with self.assertRaises(api.Throttled):
            r.client.get_endpoint(EID)
        r.clock._t -= 3600.0  # the wall clock is set back an hour (FakeClock has no API for it)
        self.assertAlmostEqual(r.client.throttle_remaining_s(), 20.0)  # not 3620 s
        r.clock.advance(20.0)
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(r.sleeps, [])

    def test_job_api_429_holds_no_management_call(self):
        r = rig([respond(429, None, {"Retry-After": "600"}), respond(200, ENDPOINT)])
        with self.assertRaises(api.Throttled):
            r.client.status(EID, JOB)
        self.assertEqual(r.client.throttle_remaining_s(), 0.0)
        r.client.get_endpoint(EID)
        self.assertEqual(r.sleeps, [])

    def test_throttled_holds_no_key(self):
        err = api.Throttled(30.0, f"/v2/serverless/{EID}", method="GET", status=429)
        for text in (str(err), repr(err), repr(err.args)):
            self.assertNotIn(KEY, text)
        self.assertIsInstance(err, api.RunPodError)
        self.assertNotIsInstance(err, api.ApiError)
        self.assertEqual((err.wait_s, err.path), (30.0, f"/v2/serverless/{EID}"))


class PerCallSleepTests(unittest.TestCase):
    """list_workers and status take max_sleep_s for one call (ARCHITECTURE v0.3): the driver passes
    2 s for polls it can skip, so a throttled poll is skipped instead of stretching a gap."""

    TEN = {"Retry-After": "10"}
    WORKERS = {"workers": [], "summary": {}}
    QUEUED = {"id": JOB, "status": "IN_QUEUE"}

    def test_a_2_s_budget_raises_throttled_on_retry_after_10_without_sleeping(self):
        cases = {
            "list_workers": lambda c: c.list_workers(EID, max_sleep_s=2),
            "list_workers teardown": lambda c: c.list_workers(EID, teardown=True, max_sleep_s=2.0),
            "status": lambda c: c.status(EID, JOB, max_sleep_s=2),
        }
        for name, call in cases.items():
            with self.subTest(name):
                r = rig([respond(429, {"detail": "slow down"}, self.TEN), respond(200, self.WORKERS)])
                start = r.clock.time()
                with self.assertRaises(api.Throttled) as cm:
                    call(r.client)
                self.assertEqual((cm.exception.wait_s, cm.exception.status), (10.0, 429))
                self.assertEqual(r.sleeps, [])
                self.assertEqual(r.clock.time(), start)
                self.assertEqual(len(r.transport.requests), 1)

    def test_the_default_60_s_budget_sleeps_the_retry_after(self):
        cases = {
            "list_workers": (lambda c: c.list_workers(EID), self.WORKERS),
            "list_workers None": (lambda c: c.list_workers(EID, max_sleep_s=None), self.WORKERS),
            "status": (lambda c: c.status(EID, JOB), self.QUEUED),
            "status None": (lambda c: c.status(EID, JOB, max_sleep_s=None), self.QUEUED),
        }
        for name, (call, body) in cases.items():
            with self.subTest(name):
                r = rig([respond(429, None, self.TEN), respond(200, body)])
                self.assertEqual(call(r.client), body)
                self.assertEqual(r.sleeps, [10.0])
                self.assertEqual(len(r.transport.requests), 2)

    def test_the_override_lasts_one_call(self):
        r = rig([respond(429, None, self.TEN), respond(429, None, self.TEN), respond(200, self.QUEUED)])
        with self.assertRaises(api.Throttled):
            r.client.status(EID, JOB, max_sleep_s=2)
        self.assertEqual(r.client.status(EID, JOB), self.QUEUED)  # back to the client's 60 s
        self.assertEqual(r.sleeps, [10.0])
        # Management: the 429's hold outlives the call, and the next call waits it out within its own budget.
        r = rig([respond(429, None, self.TEN), respond(200, self.WORKERS)])
        with self.assertRaises(api.Throttled):
            r.client.list_workers(EID, max_sleep_s=2)
        self.assertEqual(r.client.list_workers(EID), self.WORKERS)
        self.assertEqual(r.sleeps, [10.0])

    def test_the_override_bounds_the_pre_emptive_pause_too(self):
        r = rig([respond(200, ENDPOINT, {"RateLimit": LOW_LIMIT}), respond(200, self.WORKERS)])
        r.client.get_endpoint(EID)  # minute window below its floor: the next call pauses 11 s
        with self.assertRaises(api.Throttled) as cm:
            r.client.list_workers(EID, max_sleep_s=2)
        self.assertEqual((cm.exception.wait_s, cm.exception.status), (11.0, None))
        self.assertEqual((len(r.transport.requests), r.sleeps), (1, []))
        self.assertEqual(r.client.list_workers(EID, max_sleep_s=20), self.WORKERS)
        self.assertEqual(r.sleeps, [11.0])

    def test_the_override_may_exceed_the_client_default_and_covers_the_whole_call(self):
        r = rig([respond(429, None, self.TEN), respond(200, self.QUEUED)], max_sleep_s=5.0)
        self.assertEqual(r.client.status(EID, JOB, max_sleep_s=30), self.QUEUED)
        self.assertEqual(r.sleeps, [10.0])
        five = {"Retry-After": "5"}
        r = rig([respond(429, None, five)] * 3 + [respond(200, self.WORKERS)])
        with self.assertRaises(api.Throttled):  # 5 + 5 fit in 12 s, the third 5 does not
            r.client.list_workers(EID, max_sleep_s=12)
        self.assertEqual((r.sleeps, len(r.transport.requests)), ([5.0, 5.0], 3))
        r = rig([respond(503), respond(200, self.QUEUED)])
        with self.assertRaises(api.ApiError) as cm:  # 0 s: no retry sleep at all
            r.client.status(EID, JOB, max_sleep_s=0)
        self.assertEqual((cm.exception.status, len(r.transport.requests), r.sleeps), (503, 1, []))

    def test_invalid_budgets_are_refused_after_the_guard_and_before_sending(self):
        for bad in (-1, -0.5, float("nan"), float("inf"), True, "2"):
            with self.subTest(bad=bad):
                r = rig([respond(200, self.WORKERS)])
                with self.assertRaises(ValueError):
                    r.client.list_workers(EID, max_sleep_s=bad)
                with self.assertRaises(ValueError):
                    r.client.status(EID, JOB, max_sleep_s=bad)
                self.assertEqual(r.transport.requests, [])
                self.assertEqual(r.guard.calls, [("endpoint_read", EID), ("job", EID)])
                r = rig(deny={PROD})
                with self.assertRaises(Denied):  # the guard runs first, whatever the budget
                    r.client.list_workers(PROD, max_sleep_s=bad)
                with self.assertRaises(Denied):
                    r.client.status(PROD, JOB, max_sleep_s=bad)

    def test_the_budget_is_keyword_only_and_only_on_the_two_polls(self):
        r = rig()
        with self.assertRaises(TypeError):
            r.client.list_workers(EID, False, 2)
        with self.assertRaises(TypeError):
            r.client.status(EID, JOB, 2)
        with self.assertRaises(TypeError):
            r.client.get_endpoint(EID, max_sleep_s=2)
        self.assertEqual(r.transport.requests, [])


class RateLimitTests(unittest.TestCase):
    def test_parse_full_header(self):
        self.assertEqual(
            api.parse_ratelimit(LOW_LIMIT),
            {"minute": {"r": 2, "t": 10}, "hour": {"r": 900, "t": 1800}, "day": {"r": 9000, "t": 40000}},
        )

    def test_parse_is_tolerant(self):
        self.assertEqual(api.parse_ratelimit(None), {})
        self.assertEqual(api.parse_ratelimit(""), {})
        self.assertEqual(api.parse_ratelimit("garbage"), {})
        self.assertEqual(api.parse_ratelimit('minute ; r = 5 ; t = 3'), {"minute": {"r": 5, "t": 3}})
        self.assertEqual(api.parse_ratelimit('"minute";r=x;t=4,"hour";r=7'),
                         {"minute": {"t": 4}, "hour": {"r": 7}})
        # Other parameters (for example a partition key) are dropped, never logged.
        self.assertEqual(api.parse_ratelimit('"minute";r=1;t=2;pk=:abc=:'), {"minute": {"r": 1, "t": 2}})

    def test_parse_policy_header(self):
        self.assertEqual(api.parse_ratelimit_policy(POLICY_HEADER), {
            "minute": {"q": 60, "w": 60}, "hour": {"q": 3000, "w": 3600}, "day": {"q": 50000, "w": 86400},
        })
        self.assertEqual(api.parse_ratelimit_policy(None), {})
        self.assertEqual(api.parse_ratelimit_policy('"minute";q=x;w=60, junk'), {"minute": {"w": 60}})
        self.assertEqual(api.parse_ratelimit_policy('"minute";r=5;t=3'), {})

    def pause_after(self, headers, **client_kwargs):
        """Seconds the next ordinary management call sleeps after one answer with these headers."""
        r = rig([respond(200, ENDPOINT, headers), respond(200, ENDPOINT)], max_sleep_s=200.0,
                **client_kwargs)
        r.client.get_endpoint(EID)
        r.client.get_endpoint(EID)
        return sum(r.sleeps)

    def test_floor_is_three_while_the_quota_is_unknown(self):
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=3;t=30'}), 0.0)
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=2;t=30'}), 31.0)

    def test_floor_comes_from_ratelimit_policy(self):
        policy = {"RateLimit-Policy": '"minute";q=60;w=60'}  # floor max(3, ceil(0.2 * 60)) = 12
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=12;t=30', **policy}), 0.0)
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=11;t=30', **policy}), 31.0)
        hour = {"RateLimit": '"minute";r=50;t=30, "hour";r=599;t=100', "RateLimit-Policy": POLICY_HEADER}
        self.assertEqual(self.pause_after(hour), 101.0)  # hour floor 600

    def test_floor_fraction_is_configurable(self):
        policy = {"RateLimit-Policy": '"minute";q=60;w=60'}
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=29;t=30', **policy},
                                          floor_fraction=0.5), 31.0)
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=30;t=30', **policy},
                                          floor_fraction=0.5), 0.0)
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=3;t=30', **policy},
                                          floor_fraction=0.0), 0.0)
        self.assertEqual(self.pause_after({"RateLimit": '"minute";r=2;t=30', **policy},
                                          floor_fraction=0.0), 31.0)

    def test_quota_is_remembered_across_answers(self):
        r = rig([
            respond(200, ENDPOINT, {"RateLimit": '"minute";r=50;t=30', "RateLimit-Policy": POLICY_HEADER}),
            respond(200, ENDPOINT, {"RateLimit": '"minute";r=11;t=30'}),
            respond(200, ENDPOINT),
        ])
        for _ in range(3):
            r.client.get_endpoint(EID)
        self.assertEqual(r.sleeps, [31.0])

    def test_low_remaining_pauses_the_next_management_call_only(self):
        r = rig([
            respond(200, ENDPOINT, {"RateLimit": LOW_LIMIT}),
            respond(200, {"jobs": {}, "workers": {}}, {"RateLimit": '"10s";r=0;t=9'}),
            respond(200, ENDPOINT, {"ratelimit": HIGH_LIMIT}),
        ])
        r.client.get_endpoint(EID)
        self.assertAlmostEqual(r.client.throttle_remaining_s(), 11.0)
        start = r.clock.time()
        r.client.health(EID)  # job API: separate limits, no pause, and its header changes nothing
        self.assertEqual(r.clock.time(), start)
        self.assertAlmostEqual(r.client.throttle_remaining_s(), 11.0)
        r.client.get_endpoint(EID)
        self.assertEqual(r.sleeps, [11.0])
        self.assertAlmostEqual(r.clock.time() - start, 11.0)
        self.assertEqual(r.client.throttle_remaining_s(), 0.0)

    def test_job_api_calls_do_not_wait_for_the_pause(self):
        r = rig([respond(200, ENDPOINT, {"RateLimit": LONG_PAUSE}),
                 respond(200, {"id": JOB, "status": "IN_QUEUE"}),
                 respond(200, {"id": JOB, "status": "IN_QUEUE"})])
        r.client.get_endpoint(EID)
        r.client.status(EID, JOB)
        r.client.run(EID, NOOP, POLICY)
        self.assertEqual(r.sleeps, [])

    def test_time_already_passed_counts_towards_the_pause(self):
        r = rig([respond(200, ENDPOINT, {"RateLimit": LOW_LIMIT}), respond(200, ENDPOINT)])
        r.client.get_endpoint(EID)
        r.clock.advance(4.0)
        r.client.get_endpoint(EID)
        self.assertEqual(len(r.sleeps), 1)
        self.assertAlmostEqual(r.sleeps[0], 7.0)

    def test_longest_low_window_wins(self):
        header = '"minute";r=1;t=10, "hour";r=0;t=100, "day";r=50;t=40000'
        r = rig([respond(200, ENDPOINT, {"RateLimit": header}), respond(200, {"records": []})],
                max_sleep_s=200.0)
        r.client.get_endpoint(EID)
        r.client.billing_serverless(EID)
        self.assertEqual(r.sleeps, [101.0])

    def test_teardown_calls_skip_the_pause_and_ordinary_calls_do_not(self):
        r = rig([
            respond(200, ENDPOINT, {"RateLimit": LONG_PAUSE}),
            respond(200, ENDPOINT),  # get_endpoint(teardown=True)
            respond(200, {"workers": [], "summary": {}}),  # list_workers(teardown=True)
            respond(200, ENDPOINT), respond(200, ENDPOINT),  # patch: re-read, PATCH
            respond(200, ENDPOINT), respond(204),  # delete: re-read, DELETE
        ])
        r.client.get_endpoint(EID)
        r.client.get_endpoint(EID, teardown=True)
        r.client.list_workers(EID, teardown=True)
        r.client.patch_endpoint(EID, PATCH_BODY)
        r.client.delete_endpoint(EID)
        self.assertEqual(r.sleeps, [])
        self.assertEqual(len(r.transport.requests), 7)
        ordinary = {
            "get_endpoint": lambda c: c.get_endpoint(EID),
            "get_endpoint_raw_env": lambda c: c.get_endpoint_raw_env(EID),
            "list_workers": lambda c: c.list_workers(EID),
            "create_endpoint": lambda c: c.create_endpoint(CREATE_BODY),
            "billing_serverless": lambda c: c.billing_serverless(EID),
            "list_endpoints": lambda c: c.list_endpoints(),
        }
        for name, call in ordinary.items():
            with self.subTest(name):
                with self.assertRaises(api.Throttled) as cm:
                    call(r.client)
                self.assertIsNone(cm.exception.status)
                self.assertEqual(len(r.transport.requests), 7)
        self.assertEqual(r.sleeps, [])

    def test_the_pause_follows_the_freshest_answer(self):
        r = rig([
            respond(200, ENDPOINT, {"RateLimit": LOW_LIMIT}),
            respond(200, ENDPOINT, {"RateLimit": HIGH_LIMIT}),
            respond(200, ENDPOINT),
        ])
        r.client.get_endpoint(EID, teardown=True)
        self.assertAlmostEqual(r.client.throttle_remaining_s(), 11.0)
        r.client.get_endpoint(EID, teardown=True)  # the window has room again
        self.assertEqual(r.client.throttle_remaining_s(), 0.0)
        r.client.get_endpoint(EID)
        self.assertEqual(r.sleeps, [])

    def test_429_with_exhausted_window_waits_for_the_reset(self):
        r = rig([
            respond(429, {"detail": "minute window exhausted"},
                    {"Retry-After": "30", "RateLimit": '"minute";r=0;t=30'}),
            respond(200, ENDPOINT),
        ])
        start = r.clock.time()
        r.client.get_endpoint(EID)
        self.assertAlmostEqual(r.clock.time() - start, 31.0)
        self.assertEqual(len(r.transport.requests), 2)

    def test_last_ratelimit_is_exposed_with_the_policy(self):
        roomy = '"minute";r=50;t=10, "hour";r=2900;t=1800, "day";r=49000;t=40000'  # above every floor
        r = rig([
            respond(200, ENDPOINT, {"RateLimit": HIGH_LIMIT}),
            respond(200, ENDPOINT, {"RateLimit": roomy, "RateLimit-Policy": POLICY_HEADER}),
            respond(200, ENDPOINT),
        ])
        r.client.get_endpoint(EID)
        self.assertEqual(r.client.last_ratelimit["minute"], {"r": 50, "t": 10})
        r.client.get_endpoint(EID)
        self.assertEqual(r.client.last_ratelimit["minute"], {"r": 50, "t": 10, "q": 60, "w": 60})
        r.client.get_endpoint(EID)
        self.assertIsNone(r.client.last_ratelimit)


class BillingTests(unittest.TestCase):
    RAW = (
        b'{ "records": [ {"startTime": "2026-12-10T10:00:00Z", "endTime": "2026-12-10T11:00:00Z",\n'
        b'   "serverlessId": "bench-endpoint-aaaa", "totalAmount": 0.012370, "gpuAmount": 0.01237} ],\n'
        b'  "metadata": {"note": "caf\xc3\xa9 \xe2\x82\xac", "recordCount": 1} }'
    )

    def test_the_exact_body_its_hash_and_the_query_are_kept(self):
        r = rig([respond(200, raw=self.RAW)])
        read = r.client.billing_serverless(EID, last_n=24)
        self.assertIsInstance(read, api.BillingRead)
        self.assertEqual(read.raw_text, self.RAW.decode("utf-8"))
        self.assertEqual(read.raw_text.encode("utf-8"), self.RAW)
        self.assertEqual(read.sha256, hashlib.sha256(self.RAW).hexdigest())
        self.assertEqual(read.records, [{
            "startTime": "2026-12-10T10:00:00Z", "endTime": "2026-12-10T11:00:00Z",
            "serverlessId": EID, "totalAmount": 0.01237, "gpuAmount": 0.01237,
        }])
        self.assertEqual(read.query, {"serverlessId": EID, "bucketSize": "hour", "lastN": "24"})
        sent_query = urllib.parse.parse_qs(urllib.parse.urlsplit(r.transport.requests[0].url).query)
        self.assertEqual({k: v[0] for k, v in sent_query.items()}, read.query)

    def test_query_holds_the_window_as_sent(self):
        r = rig([respond(200, {"records": []})])
        read = r.client.billing_serverless(EID, start="2026-12-10T10:30:00+01:00", end=1_765_364_400.2)
        self.assertEqual(read.query, {"serverlessId": EID, "bucketSize": "hour",
                                      "startTime": "2026-12-10T09:30:00Z", "endTime": "2025-12-10T11:00:01Z"})

    def test_account_wide_reads_are_allowed_as_account_read(self):
        r = rig([respond(200, {"records": [{"serverlessId": PROD, "totalAmount": 1.0}]})])
        read = r.client.billing_serverless(None, last_n=48)
        self.assertEqual(r.guard.calls, [("account_read", None)])
        self.assertNotIn("serverlessId", read.query)

    def test_a_retried_read_keeps_the_final_body(self):
        r = rig([respond(503, {"title": "busy"}), respond(200, raw=self.RAW)])
        read = r.client.billing_serverless(EID)
        self.assertEqual(read.sha256, hashlib.sha256(self.RAW).hexdigest())

    def test_malformed_billing_bodies_are_refused(self):
        for raw in (b'{"records": "x"}', b'{"metadata": {}}', b'{"records": [1]}', b"\xff\xfe", b"[1]",
                    b'{"records": [], "records": []}'):
            with self.subTest(raw=raw):
                r = rig([respond(200, raw=raw)])
                with self.assertRaises(api.UnexpectedResponse):
                    r.client.billing_serverless(EID)

    def test_repr_is_short(self):
        r = rig([respond(200, raw=self.RAW)])
        text = repr(r.client.billing_serverless(EID))
        self.assertIn("records=<1>", text)
        self.assertNotIn("totalAmount", text)


class RunPolicyTests(unittest.TestCase):
    def test_the_policy_is_sent_exactly(self):
        r = rig([respond(200, {"id": JOB, "status": "IN_QUEUE"})])
        r.client.run(EID, NOOP, POLICY)
        self.assertEqual(json.loads(r.transport.requests[0].body), {"input": NOOP, "policy": POLICY})

    def test_bounds_are_inclusive(self):
        for policy in ({"ttl": 10_000, "executionTimeout": 5_000},
                       {"ttl": 604_800_000, "executionTimeout": 604_800_000}):
            with self.subTest(policy=policy):
                r = rig([respond(200, {"id": JOB, "status": "IN_QUEUE"})])
                r.client.run(EID, NOOP, policy)
                self.assertEqual(json.loads(r.transport.requests[0].body)["policy"], policy)

    def test_anything_else_is_refused_before_sending(self):
        bad = [
            None, {}, [3_600_000, 900_000], {"ttl": 3_600_000}, {"executionTimeout": 900_000},
            {**POLICY, "lowPriority": True}, {"ttl": 9_999, "executionTimeout": 900_000},
            {"ttl": 604_800_001, "executionTimeout": 900_000}, {"ttl": 3_600_000, "executionTimeout": 4_999},
            {"ttl": 3_600_000, "executionTimeout": 604_800_001},
            {"ttl": 3_600_000.0, "executionTimeout": 900_000}, {"ttl": True, "executionTimeout": 900_000},
            {"ttl": "3600000", "executionTimeout": 900_000}, {"TTL": 3_600_000, "executionTimeout": 900_000},
        ]
        for policy in bad:
            with self.subTest(policy=policy):
                r = rig([respond(200, {"id": JOB, "status": "IN_QUEUE"})])
                with self.assertRaises(ValueError):
                    r.client.run(EID, NOOP, policy)
                self.assertEqual(r.transport.requests, [])

    def test_the_policy_argument_is_required(self):
        r = rig()
        with self.assertRaises(TypeError):
            r.client.run(EID, NOOP)  # the missing policy is the point
        self.assertEqual(r.transport.requests, [])


class SecretHygieneTests(unittest.TestCase):
    def echo_body(self):
        return {"title": "Unauthorized", "status": 401,
                "detail": f"invalid key {KEY}; header was Authorization: Bearer {KEY}; prefix {KEY[:20]}"}

    def assert_clean(self, text):
        self.assertNotIn(KEY, text)
        self.assertNotIn(KEY[:20], text)
        self.assertNotIn(KEY[-14:], text)

    def test_api_error_never_holds_the_key(self):
        r = rig([respond(401, self.echo_body())])
        with self.assertRaises(api.ApiError) as cm:
            r.client.get_endpoint(EID)
        err = cm.exception
        for text in (str(err), repr(err), err.detail, repr(err.args)):
            self.assert_clean(text)
        self.assertIn("<redacted>", err.detail)

    def test_outcome_unknown_never_holds_the_key(self):
        r = rig([respond(502, self.echo_body())])
        with self.assertRaises(api.OutcomeUnknown) as cm:
            r.client.create_endpoint(CREATE_BODY)
        for text in (str(cm.exception), repr(cm.exception), repr(cm.exception.args)):
            self.assert_clean(text)

    def test_transport_error_text_is_scrubbed(self):
        noisy = api.TransportError(f"reset while sending {KEY[:20]}")
        r = rig([noisy] * 5)
        with self.assertRaises(api.TransportError) as cm:
            r.client.get_endpoint(EID)
        self.assert_clean(str(cm.exception))
        r = rig([api.TransportTimeout(f"timeout {KEY}")])
        with self.assertRaises(api.OutcomeUnknown) as cm:
            r.client.run(EID, NOOP, POLICY)
        self.assert_clean(str(cm.exception))

    def test_api_log_lines_hold_neither_key_nor_bodies(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            page = {"endpoints": [{"id": PROD, "name": "prod-like-name", "env": SECRET_ENV}],
                    "pagination": {"hasNextPage": False, "nextCursor": None}}
            r = rig([
                respond(200, page, {"RateLimit": HIGH_LIMIT}),
                respond(401, self.echo_body()),
                respond(201, ENDPOINT),
                api.TransportTimeout("t"),
            ], api_log=JsonlLog(path))
            r.client.list_endpoints()
            with self.assertRaises(api.ApiError):
                r.client.get_endpoint(EID)
            r.client.create_endpoint(CREATE_BODY)
            with self.assertRaises(api.OutcomeUnknown):
                r.client.cancel(EID, JOB)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            self.assert_clean(text)
            for value in list(SECRET_ENV.values()) + list(BENCH_ENV.values()) + [
                    "Unauthorized", NAME, "prod-like-name"]:
                self.assertNotIn(value, text)
            records = list(read_jsonl(path))
            self.assertEqual(len(records), 4)
            for record in records:
                self.assertEqual(set(record), {"t", "method", "path", "status", "ms", "ratelimit"})

    def test_reprs_hide_the_key_and_bodies(self):
        r = rig([respond(200, ENDPOINT)])
        r.client.get_endpoint(EID)
        req = r.transport.requests[0]
        self.assert_clean(repr(req))
        self.assertIn("Authorization", repr(req))
        self.assertNotIn("placeholder/model", repr(respond(200, ENDPOINT)))
        self.assert_clean(repr(r.client))

    def test_invalid_keys_are_refused_without_echo(self):
        for bad in ("", f"{KEY}\n", f" {KEY}", "key with space", "kéy-non-ascii"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as cm:
                    api.RunPodClient(bad, lambda req: respond(200, {}), RecordingGuard([]), FakeClock())
                if bad:
                    self.assertNotIn(bad.strip(), str(cm.exception))

    def test_key_is_never_put_in_a_url_or_body(self):
        r = rig([respond(200, {})])
        with self.assertRaises(ValueError):
            r.client.get_endpoint(KEY)  # a well-formed id, but it is the key
        with self.assertRaises(ValueError):
            r.client.status(EID, KEY)
        with self.assertRaises(ValueError):
            r.client.create_endpoint({"name": NAME, "env": {"X": KEY}})
        with self.assertRaises(ValueError):
            r.client.run(EID, {"kind": "noop", "note": KEY}, POLICY)
        self.assertEqual(r.transport.requests, [])


class ApiLogTests(unittest.TestCase):
    def test_record_fields(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            r = rig([respond(200, ENDPOINT, {"RateLimit": HIGH_LIMIT}), respond(200, ENDPOINT),
                     api.TransportTimeout("t")], api_log=JsonlLog(path), latency_s=0.25)
            start = r.clock.time()
            r.client.get_endpoint(EID)
            with self.assertRaises(api.OutcomeUnknown):
                r.client.delete_endpoint(EID)
            ok, re_read, lost = list(read_jsonl(path))
        self.assertEqual(ok, {
            "t": round(start, 3), "method": "GET", "path": f"/v2/serverless/{EID}", "status": 200,
            "ms": 250.0, "ratelimit": api.parse_ratelimit(HIGH_LIMIT),
        })
        self.assertEqual((re_read["method"], re_read["status"]), ("GET", 200))
        self.assertEqual((lost["method"], lost["status"], lost["ratelimit"]), ("DELETE", None, None))

    def test_policy_numbers_are_logged_with_the_window(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            headers = {"RateLimit": '"minute";r=50;t=10', "RateLimit-Policy": '"minute";q=60;w=60'}
            r = rig([respond(200, ENDPOINT, headers)], api_log=JsonlLog(path))
            r.client.get_endpoint(EID)
            (record,) = list(read_jsonl(path))
        self.assertEqual(record["ratelimit"], {"minute": {"r": 50, "t": 10, "q": 60, "w": 60}})

    def test_retries_are_logged_one_line_each(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            r = rig([respond(503), respond(200, ENDPOINT)], api_log=JsonlLog(path))
            r.client.get_endpoint(EID)
            self.assertEqual([rec["status"] for rec in read_jsonl(path)], [503, 200])

    def test_a_failing_log_never_hides_a_created_endpoint(self):
        r = rig([respond(201, ENDPOINT)], api_log=ExplodingLog())
        self.assertEqual(r.client.create_endpoint(CREATE_BODY)["id"], EID)
        self.assertEqual(r.client.api_log_failures, 1)


class ValidationTests(unittest.TestCase):
    def test_invalid_ids_are_refused_before_sending(self):
        for bad in ("", "../billing", "a/b", "a?b=c", "x" * 129, None, 42):
            with self.subTest(bad=bad):
                r = rig([respond(200, ENDPOINT)])
                with self.assertRaises(ValueError):
                    r.client.get_endpoint(bad)
                with self.assertRaises(ValueError):
                    r.client.status(EID, bad)
                with self.assertRaises(ValueError):
                    r.client.patch_endpoint(bad, PATCH_BODY)
                with self.assertRaises(ValueError):
                    r.client.delete_endpoint(bad)
                self.assertEqual(r.transport.requests, [])

    def test_billing_arguments(self):
        r = rig()
        bad_calls = [
            lambda c: c.billing_serverless(EID, last_n=24, start=1_765_360_800),
            lambda c: c.billing_serverless(EID, bucket="minute"),
            lambda c: c.billing_serverless(EID, last_n=0),
            lambda c: c.billing_serverless(EID, last_n=True),
            lambda c: c.billing_serverless(EID, start="2026-12-10T09:00:00"),  # no offset
            lambda c: c.billing_serverless(EID, start="yesterday"),
        ]
        for call in bad_calls:
            with self.assertRaises(ValueError):
                call(r.client)
        self.assertEqual(r.transport.requests, [])

    def test_billing_accepts_rfc3339_with_offset(self):
        r = rig([respond(200, {"records": []})])
        r.client.billing_serverless(EID, start="2026-12-10T10:30:00+01:00")
        self.assertIn("startTime=2026-12-10T09%3A30%3A00Z", r.transport.requests[0].url)

    def test_bodies_must_be_json_objects_within_limits(self):
        r = rig()
        with self.assertRaises(ValueError):
            r.client.run(EID, ["not", "a", "dict"], POLICY)
        with self.assertRaises(ValueError):
            r.client.create_endpoint({"name": NAME, "env": {"BENCH_HANDLER_B64": "A" * 1_100_000}})
        with self.assertRaises(ValueError):
            r.client.patch_endpoint(EID, {"timeout": float("nan")})
        with self.assertRaises(ValueError):
            r.client.create_endpoint({"name": NAME, "tags": {1, 2}})
        with self.assertRaises(ValueError):
            r.client.create_endpoint("not a dict")
        self.assertEqual(r.transport.requests, [])

    def test_client_settings_are_validated(self):
        bad = ({"max_sleep_s": -1}, {"max_sleep_s": float("nan")}, {"max_sleep_s": float("inf")},
               {"max_sleep_s": True}, {"floor_fraction": -0.1}, {"floor_fraction": 1.5},
               {"floor_fraction": float("nan")}, {"max_tries": 0})
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    api.RunPodClient(KEY, lambda req: respond(200, {}), RecordingGuard([]), FakeClock(),
                                     **kwargs)


class FakeOpener:
    """Replaces UrllibTransport's opener: returns or raises a scripted outcome, no sockets."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    def open(self, req, timeout=None):
        self.calls.append((req, timeout))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class FakeHTTPResponse(io.BytesIO):
    def __init__(self, status, headers, body):
        super().__init__(body)
        self.status = status
        self.headers = headers


class ExplodingRead(FakeHTTPResponse):
    def read(self, n=-1):
        raise http.client.IncompleteRead(b"partial")

    def read1(self, n=-1):
        raise http.client.IncompleteRead(b"partial")


def message(*pairs):
    msg = http.client.HTTPMessage()
    for name, value in pairs:
        msg[name] = value
    return msg


def request(method="GET", url=f"{MGMT}/serverless/{EID}", headers=None, body=None, timeout_s=60.0):
    return api.Request(method, url, headers or {"Authorization": f"Bearer {KEY}"}, body, timeout_s)


class UrllibTransportTests(unittest.TestCase):
    def transport_with(self, outcome, **kwargs):
        transport = api.UrllibTransport(**kwargs)
        transport._opener = FakeOpener(outcome)
        return transport

    def test_tls_verification_must_stay_on(self):
        api.UrllibTransport()  # default context verifies
        with self.assertRaises(ValueError):
            api.UrllibTransport(context=ssl._create_unverified_context())

    def test_environment_proxies_are_ignored_by_default(self):
        proxy = "http://proxy.example.invalid:3128"
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": proxy, "https_proxy": proxy, "ALL_PROXY": proxy}):
            default = api.UrllibTransport()
            opted_in = api.UrllibTransport(use_env_proxies=True)

        def proxy_handlers(transport):
            return [h for h in transport._opener.handlers if isinstance(h, urllib.request.ProxyHandler)]

        # ProxyHandler({}) registers no *_open method, so the opener drops it: no proxy at all.
        self.assertEqual(proxy_handlers(default), [])
        self.assertEqual(
            [type(h).__name__ for h in default._opener.handle_open["https"]], ["_DeadlineHTTPSHandler"]  # [AD117]
        )
        (handler,) = proxy_handlers(opted_in)
        self.assertEqual(handler.proxies.get("https"), proxy)

    def test_dangerous_requests_are_refused_before_any_io(self):
        bad = [
            request(url=f"http://api.runpod.io/v2/serverless/{EID}"),
            request(url="https://elsewhere.example/v2/serverless"),
            request(url=f"https://user:pw@api.runpod.io/v2/serverless/{EID}"),
            request(url=f"{MGMT}/serverless?token={KEY}"),
            request(headers={"Authorization": f"Bearer {KEY}", "X-Evil": "a\r\nInjected: 1"}),
            request(method="PUT"),
            request(url="file:///etc/passwd"),
        ]
        for req in bad:
            with self.subTest(url=req.url, method=req.method):
                transport = self.transport_with(AssertionError("must not open"))
                with self.assertRaises(ValueError) as cm:
                    transport(req)
                self.assertNotIn(KEY, str(cm.exception))
                self.assertEqual(transport._opener.calls, [])

    def test_success_path(self):
        headers = message(("RateLimit", '"minute";r=5;t=1'), ("RateLimit", '"hour";r=9;t=2'),
                          ("Content-Type", "application/json"))
        transport = self.transport_with(FakeHTTPResponse(201, headers, b'{"id": "x"}'))
        body = b'{"name": "s2zb-x"}'
        resp = transport(request("POST", f"{MGMT}/serverless",
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                                 body, timeout_s=120.0))
        self.assertEqual((resp.status, resp.body), (201, b'{"id": "x"}'))
        self.assertEqual(resp.header("ratelimit"), '"minute";r=5;t=1, "hour";r=9;t=2')
        sent_req, timeout = transport._opener.calls[0]
        self.assertEqual(timeout, 60.0)  # the transport's 60 s ceiling wins
        self.assertEqual((sent_req.get_method(), sent_req.data), ("POST", body))
        self.assertEqual(sent_req.get_header("Authorization"), f"Bearer {KEY}")

    def test_http_error_statuses_are_responses(self):
        err = urllib.error.HTTPError(f"{MGMT}/serverless/{EID}", 404, "Not Found",
                                     message(("Content-Type", "application/problem+json")),
                                     io.BytesIO(b'{"title": "Not Found"}'))
        resp = self.transport_with(err)(request())
        self.assertEqual((resp.status, resp.body), (404, b'{"title": "Not Found"}'))
        bare = urllib.error.HTTPError(f"{MGMT}/serverless/{EID}", 302, "Found", message(), None)
        self.assertEqual(self.transport_with(bare)(request()).status, 302)

    def test_failures_map_to_transport_errors(self):
        cases = [
            (TimeoutError("timed out"), api.TransportTimeout, True),
            (urllib.error.URLError(TimeoutError()), api.TransportTimeout, True),
            (urllib.error.URLError(ConnectionRefusedError()), api.TransportError, True),
            (urllib.error.URLError(ssl.SSLCertVerificationError(1, "bad cert")),
             api.TlsVerificationError, False),
            (http.client.RemoteDisconnected("closed"), api.TransportError, True),
            (ConnectionResetError(), api.TransportError, True),
        ]
        for raised, expected, retryable in cases:
            with self.subTest(raised=type(raised).__name__):
                with self.assertRaises(expected) as cm:
                    self.transport_with(raised)(request())
                self.assertEqual(cm.exception.retryable, retryable)
        with self.assertRaises(api.TransportError):
            self.transport_with(ExplodingRead(200, message(), b""))(request())

    def test_response_size_cap(self):
        transport = self.transport_with(FakeHTTPResponse(200, message(), b"x" * 100), max_response_bytes=50)
        with self.assertRaises(api.ResponseTooLarge) as cm:
            transport(request())
        self.assertFalse(cm.exception.retryable)
        declared = FakeHTTPResponse(200, message(("Content-Length", "9999")), b"{}")
        with self.assertRaises(api.ResponseTooLarge):
            self.transport_with(declared, max_response_bytes=50)(request())

    def test_redirects_are_not_followed(self):
        handler = api._RefuseRedirects()
        req = urllib.request.Request(f"{MGMT}/serverless", headers={"Authorization": f"Bearer {KEY}"})
        elsewhere = "https://elsewhere.example/"
        self.assertIsNone(handler.redirect_request(req, None, 302, "Found", message(), elsewhere))
        names = {type(h).__name__ for h in api.UrllibTransport()._opener.handlers}
        self.assertIn("_RefuseRedirects", names)
        unwanted = {"HTTPRedirectHandler", "FileHandler", "FTPHandler", "DataHandler", "HTTPHandler"}
        self.assertFalse(names & unwanted)



# =============================================================================================
# v0.5 decisions
# =============================================================================================


class PaginationTests(unittest.TestCase):
    """A1: list_endpoints and catalog_gpus return a list only when every page proves it complete.

    v0.4 ended the walk on any page not marked exactly hasNextPage: true, so a renamed flag, a
    string "true", a moved cursor or a missing pagination object silently cut the account's
    inventory to page 1 (red-team api-client-4).
    """

    def walk(self, *bodies, call=lambda c: c.list_endpoints()):
        r = rig([respond(200, body) for body in bodies])
        return r, call(r.client)

    def refuses(self, *bodies, call=lambda c: c.list_endpoints()):
        r = rig([respond(200, body) for body in bodies] + [respond(200, page([]))])
        with self.assertRaises(api.UnexpectedResponse) as cm:
            call(r.client)
        self.assertEqual(cm.exception.path, r.transport.requests[0].url.split("?")[0][len("https://api.runpod.io"):])
        return r, cm.exception

    def test_limit_is_100_and_the_walk_stops_only_on_false_without_a_cursor(self):
        for pagination in ({"hasNextPage": False, "nextCursor": None}, {"hasNextPage": False}):
            with self.subTest(pagination=pagination):
                r, rows = self.walk(page([ENDPOINT], pagination))
                self.assertEqual([row["id"] for row in rows], [EID])
                self.assertEqual([req.url for req in r.transport.requests], [f"{MGMT}/serverless?limit=100"])

    def test_an_empty_account_and_an_empty_last_page_are_complete(self):
        _, rows = self.walk(page([]))
        self.assertEqual(rows, [])
        r, rows = self.walk(page([ENDPOINT], {"hasNextPage": True, "nextCursor": "cursor-0002"}), page([]))
        self.assertEqual([row["id"] for row in rows], [EID])
        self.assertEqual(r.transport.requests[1].url, f"{MGMT}/serverless?limit=100&cursor=cursor-0002")

    def test_cursors_are_followed_in_order_and_sent_with_the_limit(self):
        other = {"id": OTHER_EID, "name": NAME, "workers": {"min": 0, "max": 1, "idleTimeout": 5}}
        third = {"id": "bench-endpoint-cccc", "name": NAME, "workers": {"min": 0, "max": 0}}
        r, rows = self.walk(
            page([ENDPOINT], {"hasNextPage": True, "nextCursor": "c/2 +x"}),
            page([other], {"nextCursor": "cursor-3", "hasNextPage": True}),
            page([third], {"hasNextPage": False}),
        )
        self.assertEqual([row["id"] for row in rows], [EID, OTHER_EID, "bench-endpoint-cccc"])
        queries = [urllib.parse.parse_qs(urllib.parse.urlsplit(q.url).query) for q in r.transport.requests]
        self.assertEqual(queries, [{"limit": ["100"]}, {"limit": ["100"], "cursor": ["c/2 +x"]},
                                   {"limit": ["100"], "cursor": ["cursor-3"]}])
        self.assertEqual(rows[2]["workers"], {"min": 0, "max": 0, "idleTimeout": None})

    def test_rows_keep_idle_timeout_as_a_scalar_or_none(self):
        cases = {"int": (5, 5), "float": (2.5, 2.5), "missing": (None, None), "object": ({"s": 5}, None),
                 "list": ([5], None), "string": ("5", "5")}
        for label, (value, expected) in cases.items():
            with self.subTest(label):
                workers = {"min": 0, "max": 1} if value is None else {"min": 0, "max": 1, "idleTimeout": value}
                _, rows = self.walk(page([{"id": EID, "name": NAME, "workers": workers}]))
                self.assertEqual(rows[0]["workers"], {"min": 0, "max": 1, "idleTimeout": expected})

    def test_pages_that_do_not_prove_the_list_complete_are_refused(self):
        item = {"id": EID, "name": NAME}
        bad = {
            "no pagination (v0.4 took it as the last page)": {"endpoints": [item]},
            "pagination null": {"endpoints": [item], "pagination": None},
            "pagination a list": {"endpoints": [item], "pagination": []},
            "an unknown top-level key": {"endpoints": [item], "pagination": LAST_PAGE, "total": 1},
            "a cursor moved to the top level": {"endpoints": [item], "pagination": LAST_PAGE,
                                                "nextCursor": "cursor-0002"},
            "the flag renamed": {"endpoints": [item], "pagination": {"has_next_page": False, "nextCursor": None}},
            "another pagination key": {"endpoints": [item], "pagination": {**LAST_PAGE, "total": 3}},
            "the flag missing": {"endpoints": [item], "pagination": {"nextCursor": None}},
            "the flag the string true": {"endpoints": [item], "pagination": {"hasNextPage": "true", "nextCursor": "c"}},
            "the flag the string false": {"endpoints": [item], "pagination": {"hasNextPage": "false"}},
            "the flag 0": {"endpoints": [item], "pagination": {"hasNextPage": 0, "nextCursor": None}},
            "the flag null": {"endpoints": [item], "pagination": {"hasNextPage": None, "nextCursor": None}},
            "a last page that names a cursor": {"endpoints": [item],
                                                "pagination": {"hasNextPage": False, "nextCursor": "c"}},
            "more pages without a cursor": {"endpoints": [item], "pagination": {"hasNextPage": True, "nextCursor": None}},
            "more pages, cursor absent": {"endpoints": [item], "pagination": {"hasNextPage": True}},
            "more pages, an empty cursor": {"endpoints": [item], "pagination": {"hasNextPage": True, "nextCursor": ""}},
            "more pages, a numeric cursor": {"endpoints": [item], "pagination": {"hasNextPage": True, "nextCursor": 2}},
            "items not a list": {"endpoints": item, "pagination": LAST_PAGE},
            "an item not an object": {"endpoints": [EID], "pagination": LAST_PAGE},
            "an item without an id": {"endpoints": [{"name": NAME}], "pagination": LAST_PAGE},
            "an item with a bad id": {"endpoints": [{"id": "bad/id"}], "pagination": LAST_PAGE},
            "an item whose id is a number": {"endpoints": [{"id": 42}], "pagination": LAST_PAGE},
            "an id twice on one page": {"endpoints": [item, item], "pagination": LAST_PAGE},
            "an empty object": {},
        }
        for label, body in bad.items():
            with self.subTest(label):
                r, _ = self.refuses(body)
                self.assertEqual(len(r.transport.requests), 1)
        r = rig([respond(200, raw=b"[]")])
        with self.assertRaises(api.UnexpectedResponse):
            r.client.list_endpoints()

    def test_a_repeated_cursor_a_repeated_id_and_an_empty_page_claiming_more_are_refused(self):
        other = {"id": OTHER_EID, "name": NAME}
        nxt = {"hasNextPage": True, "nextCursor": "cursor-0002"}
        cases = {
            "repeated cursor": (page([ENDPOINT], nxt), page([other], nxt)),
            "an id seen on an earlier page": (page([ENDPOINT], nxt), page([other, ENDPOINT])),
            "a page with nothing new": (page([ENDPOINT], nxt), page([ENDPOINT],
                                                                   {"hasNextPage": True, "nextCursor": "c3"})),
            "an empty page that claims more": (page([], nxt),),
            "a later page without pagination": (page([ENDPOINT], nxt), {"endpoints": [other]}),
        }
        for label, bodies in cases.items():
            with self.subTest(label):
                r, _ = self.refuses(*bodies)
                self.assertEqual(len(r.transport.requests), len(bodies))

    def test_more_than_100_pages_is_refused(self):
        def numbered(i, more):
            pagination = {"hasNextPage": True, "nextCursor": f"cursor-{i + 1:04d}"} if more else LAST_PAGE
            return page([{"id": f"bench-endpoint-{i:04d}", "name": NAME}], pagination)

        r, rows = self.walk(*[numbered(i, i < 99) for i in range(100)])
        self.assertEqual((len(rows), len(r.transport.requests)), (100, 100))
        r, err = self.refuses(*[numbered(i, True) for i in range(100)])
        self.assertIn("more than 100 pages", err.detail)
        self.assertEqual(len(r.transport.requests), 100)

    def test_catalog_accepts_exactly_gpus_including_type_ids_with_spaces(self):
        gpus = [{"id": "NVIDIA A40", "pool": "AMPERE_48"}, {"id": "NVIDIA RTX A6000", "pool": "AMPERE_48"}]
        r, got = self.walk({"gpus": gpus}, call=lambda c: c.catalog_gpus())
        self.assertEqual(got, gpus)
        self.assertEqual([req.url for req in r.transport.requests], [f"{MGMT}/catalog/gpus"])

    def test_catalog_with_pagination_follows_the_strict_rule(self):
        first = {"gpus": [{"id": "NVIDIA A40"}], "pagination": {"hasNextPage": True, "nextCursor": "cursor-1"}}
        last = {"gpus": [{"id": "NVIDIA L40S"}], "pagination": {"hasNextPage": False, "nextCursor": None}}
        r, got = self.walk(first, last, call=lambda c: c.catalog_gpus())
        self.assertEqual([g["id"] for g in got], ["NVIDIA A40", "NVIDIA L40S"])
        self.assertEqual(r.transport.requests[1].url, f"{MGMT}/catalog/gpus?cursor=cursor-1")
        _, got = self.walk({"gpus": [], "pagination": {"hasNextPage": False}}, call=lambda c: c.catalog_gpus())
        self.assertEqual(got, [])

    def test_catalog_contradictions_are_refused(self):
        catalog = lambda c: c.catalog_gpus()  # noqa: E731
        a40 = {"id": "NVIDIA A40"}
        more = {"hasNextPage": True, "nextCursor": "cursor-1"}
        cases = {
            "another key": ({"gpus": [a40], "displayNames": {}},),
            "no gpus key": ({"pagination": LAST_PAGE},),
            "gpus not a list": ({"gpus": a40},),
            "a gpu not an object": ({"gpus": ["NVIDIA A40"]},),
            "a bad flag": ({"gpus": [a40], "pagination": {"hasNextPage": "yes"}},),
            "a last page with a cursor": ({"gpus": [a40], "pagination": {"hasNextPage": False, "nextCursor": "c"}},),
            "a later page without pagination": ({"gpus": [a40], "pagination": more}, {"gpus": [{"id": "NVIDIA L40S"}]}),
            "a type id twice": ({"gpus": [a40], "pagination": more}, {"gpus": [a40], "pagination": LAST_PAGE}),
            "an empty page that claims more": ({"gpus": [], "pagination": more},),
        }
        for label, bodies in cases.items():
            with self.subTest(label):
                r = rig([respond(200, b) for b in bodies] + [respond(200, {"gpus": []})])
                with self.assertRaises(api.UnexpectedResponse):
                    catalog(r.client)
                self.assertEqual(len(r.transport.requests), len(bodies))


class BillingReadTests(unittest.TestCase):
    """A2: a per-endpoint bill read belongs to the endpoint and is complete, or it is refused."""

    def record(self, sid=EID, total=0.01, **extra):
        return {"startTime": "2026-12-10T10:00:00Z", "endTime": "2026-12-10T11:00:00Z", "serverlessId": sid,
                "totalAmount": total, "gpuAmount": total, "cpuAmount": 0.0, "diskAmount": 0.0, "feeAmount": 0.0,
                **extra}

    def body(self, records, **metadata):
        meta = {"query": {"startTime": "2026-12-10T10:00:00Z", "endTime": "2026-12-10T12:00:00Z",
                          "bucketSize": "hour", "serverlessId": EID},
                "recordCount": len(records), "uniqueServerlessCount": 1,
                "totals": {"totalAmount": math.fsum(r.get("totalAmount", 0) for r in records)}}
        meta.update(metadata)
        return {"records": records, "metadata": meta}

    def read(self, body, eid=EID):
        r = rig([respond(200, body)])
        return r, r.client.billing_serverless(eid, last_n=24)

    def refused(self, body, eid=EID):
        r = rig([respond(200, body)])
        with self.assertRaises(api.UnexpectedResponse) as cm:
            r.client.billing_serverless(eid, last_n=24)
        self.assertEqual(len(r.transport.requests), 1)
        return cm.exception

    def test_a_consistent_read_is_kept_byte_for_byte(self):
        body = self.body([self.record(total=0.01), self.record(total=0.02)])
        raw = json.dumps(body, indent=1).encode()
        r = rig([respond(200, raw=raw)])
        read = r.client.billing_serverless(EID, last_n=24)
        self.assertEqual((read.raw_text.encode("utf-8"), read.sha256), (raw, hashlib.sha256(raw).hexdigest()))
        self.assertEqual(len(read.records), 2)

    def test_every_record_must_name_the_endpoint(self):
        cases = {"missing": {k: v for k, v in self.record().items() if k != "serverlessId"},
                 "another endpoint": self.record(sid=OTHER_EID), "null": self.record(sid=None),
                 "a number": self.record(sid=7)}
        for label, record in cases.items():
            with self.subTest(label):
                err = self.refused(self.body([self.record(), record]))
                self.assertIn("serverlessId", err.detail)
                self.assertNotIn(OTHER_EID, str(err))

    def test_the_metadata_must_agree_with_the_request_and_the_records(self):
        two = [self.record(), self.record()]
        cases = {
            "query names another endpoint": self.body(two, query={"serverlessId": OTHER_EID}),
            "query names no endpoint": self.body(two, query={"serverlessId": None}),
            "recordCount too low": self.body(two, recordCount=1),
            "recordCount too high": self.body(two, recordCount=3),
            "recordCount a string": self.body(two, recordCount="2"),
            "recordCount true for one record": self.body([self.record()], recordCount=True),
            "totals off by a cent": self.body(two, totals={"totalAmount": 0.03}),
            "totals not a number": self.body(two, totals={"totalAmount": "0.02"}),
            "totals not finite as a float": self.body(two, totals={"totalAmount": 10 ** 400}),
            "metadata not an object": {"records": two, "metadata": []},
            "query not an object": self.body(two, query="hour"),
            "totals not an object": self.body(two, totals=0.02),
            "a record total missing while totals are present": self.body(
                [self.record(), {k: v for k, v in self.record().items() if k != "totalAmount"}],
                totals={"totalAmount": 0.01}),
        }
        for label, body in cases.items():
            with self.subTest(label):
                self.refused(body)

    def test_the_totals_tolerance_is_a_hundredth_of_a_cent_per_record(self):
        three = [self.record(total=0.01)] * 3  # sum 0.03; tolerance 0.0003
        self.read(self.body(three, totals={"totalAmount": 0.03029}))
        self.read(self.body(three, totals={"totalAmount": 0.02971}))
        self.refused(self.body(three, totals={"totalAmount": 0.03031}))
        self.read(self.body([], totals={"totalAmount": 0.00009}))  # max(1, 0) records: 0.0001
        self.refused(self.body([], totals={"totalAmount": 0.00011}))

    def test_absent_metadata_parts_check_nothing(self):
        one = [self.record()]
        for body in ({"records": one}, {"records": one, "metadata": {}},
                     {"records": one, "metadata": {"query": {"bucketSize": "hour"}}},
                     {"records": one, "metadata": {"totals": {"gpuAmount": 5.0}}}):
            with self.subTest(body=body):
                self.read(body)

    def test_an_empty_records_list_is_accepted(self):
        _, read = self.read(self.body([], recordCount=0, totals={"totalAmount": 0.0}))
        self.assertEqual(read.records, [])
        _, read = self.read({"records": []})
        self.assertEqual(read.records, [])

    def test_account_wide_reads_check_no_owner(self):
        records = [self.record(sid=PROD), self.record(sid=EID)]
        _, read = self.read(self.body(records, query={"serverlessId": None}), eid=None)
        self.assertEqual(len(read.records), 2)

    def test_a_pagination_object_follows_the_strict_rule_and_a_second_page_is_refused(self):
        one = [self.record()]
        self.read({**self.body(one), "pagination": {"hasNextPage": False, "nextCursor": None}})
        self.read({**self.body(one), "pagination": {"hasNextPage": False}})
        for label, extra in {
            "another page": {"pagination": {"hasNextPage": True, "nextCursor": "cursor-2"}},
            "more without a cursor": {"pagination": {"hasNextPage": True}},
            "a bad flag": {"pagination": {"hasNextPage": "false"}},
            "another pagination key": {"pagination": {**LAST_PAGE, "next": "x"}},
            "pagination not an object": {"pagination": "none"},
            "a cursor at the top level": {"nextCursor": None},
            "a flag at the top level": {"hasNextPage": False},
        }.items():
            with self.subTest(label):
                self.refused({**self.body(one), **extra})
        # account-wide reads follow the same page rule
        self.refused({"records": [], "pagination": {"hasNextPage": True, "nextCursor": "c"}}, eid=None)

    def test_unknown_keys_pass_through_for_the_shape_novelty_check(self):
        body = {**self.body([self.record(novelField=1)]), "novelField": 1}
        _, read = self.read(body)
        self.assertEqual(read.records[0]["novelField"], 1)
        self.assertIn('"novelField"', read.raw_text)


class WorkersBodyTests(unittest.TestCase):
    """A2: one /workers answer must be one complete page of rows."""

    ROW = {"id": "worker-aaaa", "status": "IDLE"}

    def poll(self, body, **kwargs):
        r = rig([respond(200, body)])
        return r.client.list_workers(EID, **kwargs)

    def refused(self, body):
        r = rig([respond(200, body), respond(200, {"workers": []})])
        with self.assertRaises(api.UnexpectedResponse) as cm:
            r.client.list_workers(EID, teardown=True, max_sleep_s=2)
        self.assertEqual(len(r.transport.requests), 1)
        self.assertEqual(cm.exception.path, f"/v2/serverless/{EID}/workers")
        return cm.exception

    def test_summary_total_must_equal_the_rows(self):
        for total in (1, 1.0):
            with self.subTest(total=total):
                body = {"endpointVersion": 1, "summary": {"idle": 1, "total": total}, "workers": [self.ROW]}
                self.assertEqual(self.poll(body), body)
        for total in (0, 2, "1", True, None, 10 ** 400):
            with self.subTest(total=total):
                self.refused({"summary": {"total": total}, "workers": [self.ROW]})

    def test_a_summary_without_total_or_no_summary_checks_nothing(self):
        for body in ({"workers": [self.ROW]}, {"summary": {}, "workers": [self.ROW]},
                     {"summary": None, "workers": []}, {"summary": {"running": 3}, "workers": []}):
            with self.subTest(body=body):
                self.assertEqual(self.poll(body), body)

    def test_next_page_signals_are_refused_whatever_their_value(self):
        for extra in ({"pagination": LAST_PAGE}, {"pagination": None}, {"nextCursor": None},
                      {"hasNextPage": False}, {"nextCursor": "cursor-2", "hasNextPage": True}):
            with self.subTest(extra=extra):
                err = self.refused({"summary": {"total": 1}, "workers": [self.ROW], **extra})
                self.assertIn("another page", err.detail)

    def test_the_rows_must_be_a_list_of_objects(self):
        for body in ({}, {"workers": None}, {"workers": {"id": "w"}}, {"workers": ["worker-aaaa"]},
                     {"summary": {"total": 0}}):
            with self.subTest(body=body):
                self.refused(body)

    def test_unknown_keys_pass_through(self):
        body = {"summary": {"total": 1, "novelField": 1}, "workers": [{**self.ROW, "novelField": 1}],
                "novelField": 1}
        self.assertEqual(self.poll(body), body)


class MutationOutcomeTests(unittest.TestCase):
    """A3: once a mutation reached the transport, only OutcomeUnknown, a 4xx ApiError or a 429
    Throttled can escape (red-team api-client-2 and -3: v0.4 raised ApiError for 1xx and 3xx, and
    let OverflowError, RecursionError and ValueError out after a create was answered)."""

    # name -> (call, steps before the mutation's own answer, method, the statuses it accepts)
    MUTATIONS = {
        "create_endpoint": (lambda c: c.create_endpoint(CREATE_BODY), [], "POST", {201}),
        "patch_endpoint": (lambda c: c.patch_endpoint(EID, PATCH_BODY), [respond(200, ENDPOINT)], "PATCH", {200}),
        "delete_endpoint": (lambda c: c.delete_endpoint(EID), [respond(200, ENDPOINT)], "DELETE", {204}),
        "run": (lambda c: c.run(EID, NOOP, POLICY), [], "POST", {200, 201}),
        "cancel": (lambda c: c.cancel(EID, JOB), [], "POST", {200}),
        "purge_queue": (lambda c: c.purge_queue(EID), [], "POST", {200}),
    }
    UNKNOWN = (100, 102, 103, 199, 200, 201, 202, 204, 206, 299, 300, 301, 302, 303, 304, 307, 308, 399,
               500, 501, 502, 503, 504, 599, 600)
    REFUSED = (400, 401, 403, 404, 405, 409, 410, 413, 422, 499)

    def test_every_status_outside_4xx_and_the_accepted_ones_is_an_unknown_outcome(self):
        for name, (call, before, method, accepted) in self.MUTATIONS.items():
            for status in self.UNKNOWN:
                if status in accepted:
                    continue
                with self.subTest(name, status=status):
                    answer = respond(status, {"id": EID, "name": NAME, "title": "Placeholder title"})
                    r = rig(before + [answer])
                    with self.assertRaises(api.OutcomeUnknown) as cm:
                        call(r.client)
                    self.assertEqual((cm.exception.status, cm.exception.method), (status, method))
                    # classified as an unknown outcome in its own right, with the answer's problem text
                    self.assertEqual(cm.exception.reason, f"HTTP {status}: Placeholder title")
                    self.assertEqual(len(sent(r, method)), 1)
                    self.assertEqual(r.sleeps, [])

    def test_a_4xx_is_a_refusal_and_a_429_is_throttled(self):
        for name, (call, before, method, _) in self.MUTATIONS.items():
            for status in self.REFUSED:
                with self.subTest(name, status=status):
                    r = rig(before + [respond(status, {"title": "Refused", "detail": "no"})])
                    with self.assertRaises(api.ApiError) as cm:
                        call(r.client)
                    self.assertEqual(cm.exception.status, status)
                    self.assertNotIsInstance(cm.exception, api.UnexpectedResponse)
                    self.assertEqual(len(sent(r, method)), 1)
            with self.subTest(name, status=429):
                r = rig(before + [respond(429, {"title": "Too Many Requests"}, {"Retry-After": "3"})])
                with self.assertRaises(api.Throttled) as cm:
                    call(r.client)
                self.assertEqual((cm.exception.status, cm.exception.wait_s), (429, 3.0))

    def test_an_accepted_status_with_an_unreadable_body_is_an_unknown_outcome(self):
        for name, (call, before, method, accepted) in self.MUTATIONS.items():
            if method == "DELETE":
                continue  # a 204's body is never read
            for raw in (b"<html>", b"[1]", b'{"id": "a", "id": "b"}', b"[" * 20000, b"\xff"):
                with self.subTest(name, raw=raw[:8]):
                    r = rig(before + [respond(min(accepted), raw=raw)])
                    with self.assertRaises(api.OutcomeUnknown) as cm:
                        call(r.client)
                    self.assertEqual(cm.exception.status, min(accepted))

    def test_a_1xx_or_3xx_create_cannot_clear_the_pending_create(self):
        # The driver clears pending_create only for refusals; an ApiError for a 303 or a 103
        # (v0.4) orphaned the endpoint the server had made (red-team api-client-3).
        for status in (102, 103, 302, 303):
            with self.subTest(status=status):
                r = rig([respond(status, {"title": "See Other"}, {"Location": f"{MGMT}/serverless/{EID}"})])
                with self.assertRaises(api.OutcomeUnknown):
                    r.client.create_endpoint(CREATE_BODY)

    def test_malformed_headers_on_an_answered_create_cannot_hide_the_endpoint(self):
        huge = "9" * 400
        cases = {
            "RateLimit-Policy q of 400 digits": {"RateLimit-Policy": f'"minute";q={huge};w=60'},
            "RateLimit t of 400 digits": {"RateLimit": f'"minute";r=0;t={huge}'},
            "RateLimit r of 400 digits": {"RateLimit": f'"minute";r={huge};t=5'},
            "Retry-After with a 20-digit year": {"Retry-After": "Mon, 01 Jan 99999999999999999999 00:00:00 GMT"},
            "a Date with a 20-digit year": {"Date": "Mon, 01 Jan 99999999999999999999 00:00:00 GMT"},
            "binary noise": {"RateLimit": '"\x00";r=\xff', "Date": "\ud800"},
        }
        for label, headers in cases.items():
            with self.subTest(label):
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "api.jsonl")
                    r = rig([respond(201, ENDPOINT, headers)], api_log=JsonlLog(path))
                    self.assertEqual(r.client.create_endpoint(CREATE_BODY)["id"], EID)
                    (line,) = list(read_jsonl(path))
                self.assertEqual((line["method"], line["status"]), ("POST", 201))
                self.assertEqual(r.client.throttle_remaining_s(), 0.0)

    def test_deep_or_odd_answer_bodies_cannot_escape_after_a_create(self):
        deep = ENDPOINT | {"releases": json.loads("[" * 1200 + "{}" + "]" * 1200)}
        r = rig([respond(201, raw=json.dumps(deep).encode())])
        self.assertEqual(r.client.create_endpoint(CREATE_BODY)["id"], EID)
        surrogate = json.dumps(ENDPOINT | {"env": {"BENCH_RUN_ID": "\ud800"}}).encode()
        r = rig([respond(201, raw=surrogate)])
        got = r.client.create_endpoint(CREATE_BODY)
        self.assertEqual(got["env"]["BENCH_RUN_ID"],
                         "<sha256:" + hashlib.sha256("\ud800".encode("utf-8", "surrogatepass")).hexdigest() + ">")
        r = rig([respond(502, raw=b"[" * 20000)])
        with self.assertRaises(api.OutcomeUnknown) as cm:
            r.client.create_endpoint(CREATE_BODY)
        self.assertEqual((cm.exception.status, cm.exception.reason), (502, "HTTP 502"))

    def test_any_error_while_handling_an_answer_is_an_unknown_outcome(self):
        with mock.patch.object(api, "_redact_env", side_effect=RuntimeError("boom")):
            r = rig([respond(201, ENDPOINT)])
            with self.assertRaises(api.OutcomeUnknown) as cm:
                r.client.create_endpoint(CREATE_BODY)
        self.assertEqual(cm.exception.status, 201)
        self.assertIn("RuntimeError", cm.exception.reason)
        with mock.patch.object(api.RunPodClient, "_observe", side_effect=KeyError("x")):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "api.jsonl")
                r = rig([respond(200, {"id": JOB, "status": "IN_QUEUE"})], api_log=JsonlLog(path))
                with self.assertRaises(api.OutcomeUnknown) as cm:
                    r.client.run(EID, NOOP, POLICY)
                # the log line was written before the headers were looked at
                self.assertEqual([(x["method"], x["status"]) for x in read_jsonl(path)], [("POST", 200)])
            self.assertEqual(cm.exception.status, 200)
            r = rig([respond(200, ENDPOINT)])
            with self.assertRaises(KeyError):  # GETs are not mutations: a bug surfaces as itself
                r.client.get_endpoint(EID)

    def test_a_transport_that_raises_something_else_is_an_unknown_outcome_for_mutations_only(self):
        for name, (call, before, method, _) in self.MUTATIONS.items():
            with self.subTest(name):
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "api.jsonl")
                    r = rig(before + [RuntimeError("transport bug")], api_log=JsonlLog(path))
                    with self.assertRaises(api.OutcomeUnknown) as cm:
                        call(r.client)
                    self.assertIsNone(cm.exception.status)
                    self.assertEqual(list(read_jsonl(path))[-1]["status"], None)
        r = rig([RuntimeError("transport bug")])
        with self.assertRaises(RuntimeError):
            r.client.get_endpoint(EID)

    def test_a_transport_refusing_to_send_is_an_unknown_outcome_too(self):
        # UrllibTransport raises ValueError for a host outside the API; the client cannot know
        # how far a request got once the transport has it.
        def refusing(request):
            raise ValueError("refusing to send a request to a host outside the RunPod API")

        client = api.RunPodClient(KEY, refusing, RecordingGuard([]), FakeClock())
        with self.assertRaises(api.OutcomeUnknown):
            client.run(EID, NOOP, POLICY)
        with self.assertRaises(ValueError):
            client.status(EID, JOB)

    def test_errors_before_the_transport_mean_nothing_was_sent(self):
        r = rig([respond(201, ENDPOINT)], deny={"*"})
        with self.assertRaises(Denied):
            r.client.create_endpoint(CREATE_BODY)
        r = rig([respond(201, ENDPOINT)], refuse_body=True)
        with self.assertRaises(NotAllowed):
            r.client.create_endpoint(CREATE_BODY)
        r = rig([respond(201, ENDPOINT)])
        with self.assertRaises(ValueError):
            r.client.create_endpoint({"name": NAME, "x": float("nan")})
        r = rig([respond(429, None, {"Retry-After": "600"}), respond(200, ENDPOINT), respond(201, ENDPOINT)])
        with self.assertRaises(api.Throttled):
            r.client.get_endpoint(EID)
        with self.assertRaises(api.Throttled) as cm:
            r.client.create_endpoint(CREATE_BODY)
        self.assertIsNone(cm.exception.status)
        self.assertEqual(sent(r, "POST"), [])


class PointFixTests(unittest.TestCase):
    """A3's point fixes: helpers that see an answer never leak OverflowError, RecursionError or
    ValueError (red-team api-client-2's inputs)."""

    def test_header_numbers_must_be_finite_as_floats(self):
        self.assertEqual(api._number("12"), 12)
        self.assertEqual(api._number("1.5"), 1.5)
        for text in ("9" * 400, "1e400", "-1e400", "inf", "nan", "", "x", "1_0_"):
            with self.subTest(text=text[:10]):
                self.assertIsNone(api._number(text))
        self.assertEqual(api.parse_ratelimit(f'"minute";r=2;t={"9" * 400}, "hour";r=7;t=60'),
                         {"minute": {"r": 2}, "hour": {"r": 7, "t": 60}})

    def test_retry_after_with_a_huge_year_is_absent(self):
        self.assertIsNone(api.parse_retry_after("Mon, 01 Jan 99999999999999999999 00:00:00 GMT", 0.0))
        r = rig([respond(429, None, {"Retry-After": "Mon, 01 Jan 99999999999999999999 00:00:00 GMT"}),
                 respond(200, {"workers": []})])
        self.assertEqual(r.client.list_workers(EID), {"workers": []})
        self.assertEqual(r.sleeps, [backoffs()[0]])

    def test_strict_json_turns_deep_nesting_into_value_error(self):
        for raw in (b"[" * 20000, b'{"a":' * 20000):
            with self.subTest(raw=raw[:5]):
                with self.assertRaises(ValueError):
                    api._strict_json(raw)
        r = rig([respond(200, raw=b"[" * 20000)])
        with self.assertRaises(api.UnexpectedResponse):
            r.client.get_endpoint(EID)

    def test_env_stripping_and_hashing_tolerate_any_depth(self):
        deep = {"id": EID}
        node = deep
        for _ in range(5000):
            node["next"] = {"env": {"SECRET": "placeholder-secret-value"}}
            node = node["next"]
        stripped = api.strip_env(deep)
        redacted = api._redact_env(deep)
        node_s, node_r, depth = stripped, redacted, 0
        while "next" in node_s:
            node_s, node_r, depth = node_s["next"], node_r["next"], depth + 1
            self.assertNotIn("env", node_s)
            self.assertEqual(node_r["env"], {"SECRET": marker("placeholder-secret-value")})
        self.assertEqual(depth, 5000)
        self.assertEqual(api.strip_env([{"env": 1, "a": [{"env": 2, "b": 3}]}, 4]), [{"a": [{"b": 3}]}, 4])
        original = {"env": {"A": "1"}, "keep": [1, {"x": None}]}
        self.assertEqual(api._redact_env(original), {"env": {"A": marker("1")}, "keep": [1, {"x": None}]})
        self.assertEqual(list(api._redact_env({"b": 1, "env": None, "a": 2})), ["b", "env", "a"])

    def test_env_markers_never_raise(self):
        self.assertEqual(api._sha256_marker("\ud800"),
                         "<sha256:" + hashlib.sha256(b"\xed\xa0\x80").hexdigest() + ">")
        self.assertEqual(api._sha256_marker("plain"), marker("plain"))
        self.assertEqual(api._sha256_marker({"b": 1, "a": [2]}), marker({"b": 1, "a": [2]}))
        too_deep = json.loads("[" * 900 + "]" * 900)
        node = too_deep
        while node:
            node = node[0]
        with mock.patch.object(api.json, "dumps", side_effect=RecursionError):
            self.assertTrue(api._sha256_marker(too_deep).startswith("<sha256:"))

    def test_a_non_ascii_content_length_is_ignored_not_fatal(self):
        transport = api.UrllibTransport()
        for declared in ("\xb2", "٣", "1\xb2", " 12a", "-5"):
            with self.subTest(declared=declared):
                resp = FakeHTTPResponse(200, message(("Content-Length", declared)), b'{"id": "x"}')
                self.assertEqual(transport._read(resp, api._monotonic() + 60), b'{"id": "x"}')


class RetryDelayTests(unittest.TestCase):
    """A3: the retry delay is max(Retry-After, backoff); a Retry-After of 0 or less counts as
    absent (red-team api-client-6: v0.4 resent at once, five requests in no time)."""

    def test_a_zero_negative_or_past_retry_after_backs_off(self):
        past = email.utils.formatdate(FakeClock().time() - 30, usegmt=True)
        for value in ("0", "-30", past):
            for label, call, failure in (
                ("job-API 429", lambda c: c.status(EID, JOB, max_sleep_s=2), 429),
                ("management 503", lambda c: c.get_endpoint(EID, teardown=True), 503),
            ):
                with self.subTest(label, retry_after=value):
                    r = rig([respond(failure, None, {"Retry-After": value})] * 5, max_sleep_s=2.0)
                    with self.assertRaises((api.Throttled, api.ApiError)):
                        call(r.client)
                    # backoff 1.21 s fits the 2 s budget, the next 2.38 s does not: two requests
                    self.assertEqual(len(r.transport.requests), 2)
                    self.assertEqual(r.sleeps, [backoffs()[0]])

    def test_a_short_retry_after_never_undercuts_the_backoff(self):
        r = rig([respond(503, None, {"Retry-After": "3"})] * 4 + [respond(200, ENDPOINT)])
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(r.sleeps, [max(3.0, b) for b in backoffs(n=4)])
        self.assertEqual(r.sleeps[:2], [3.0, 3.0])
        self.assertGreater(r.sleeps[3], 8.0)

    def test_a_retry_after_of_zero_holds_no_management_call(self):
        r = rig([respond(429, None, {"Retry-After": "0"}), respond(200, ENDPOINT)])
        self.assertEqual(r.client.get_endpoint(EID)["id"], EID)
        self.assertEqual(r.client.throttle_remaining_s(), 0.0)


class TransportReadTests(unittest.TestCase):
    """A3 in UrllibTransport: interim statuses, per-read timeouts, complete bodies kept."""

    def transport_with(self, outcome, **kwargs):
        transport = api.UrllibTransport(**kwargs)
        transport._opener = FakeOpener(outcome)
        return transport

    def test_a_final_status_below_200_is_a_transport_error(self):
        for status in (100, 102, 103, 199):
            with self.subTest(status=status, path="answer"):
                with self.assertRaises(api.TransportError) as cm:
                    self.transport_with(FakeHTTPResponse(status, message(), b""))(request())
                self.assertIn(f"interim HTTP status {status}", str(cm.exception))
            with self.subTest(status=status, path="HTTPError with a body"):
                err = urllib.error.HTTPError(f"{MGMT}/serverless", status, "Early", message(), io.BytesIO(b""))
                with self.assertRaises(api.TransportError):
                    self.transport_with(err)(request())
            with self.subTest(status=status, path="HTTPError without a body"):
                bare = urllib.error.HTTPError(f"{MGMT}/serverless", status, "Early", message(), None)
                with self.assertRaises(api.TransportError):
                    self.transport_with(bare)(request())
        self.assertEqual(self.transport_with(FakeHTTPResponse(204, message(), b""))(request()).status, 204)

    def test_a_body_complete_after_the_deadline_is_returned(self):
        transport = api.UrllibTransport()
        late = api._monotonic() - 5.0
        sized = FakeHTTPResponse(200, message(("Content-Length", "11")), b'{"id": "x"}')
        self.assertEqual(transport._read(sized, late), b'{"id": "x"}')
        unsized = FakeHTTPResponse(200, message(), b'{"id": "x"}')
        self.assertEqual(transport._read(unsized, late), b'{"id": "x"}')
        big = b"x" * (5 * 64 * 1024 + 7)  # several reads, all from the buffer
        self.assertEqual(transport._read(FakeHTTPResponse(200, message(), big), late), big)

    def test_a_body_cut_short_of_its_content_length_is_a_transport_error(self):
        resp = FakeHTTPResponse(200, message(("Content-Length", "50")), b'{"id": "x"}')
        with self.assertRaises(api.TransportError) as cm:
            api.UrllibTransport()._read(resp, api._monotonic() + 60)
        self.assertIn("11 of 50", str(cm.exception))

    def test_reads_after_the_deadline_stop_within_the_grace(self):
        class Trickle(FakeHTTPResponse):
            reads = 0

            def read1(self, n=-1):
                Trickle.reads += 1
                return b"x"

        now = [100.0]

        def fake_monotonic():
            now[0] += 0.1
            return now[0]

        with mock.patch.object(api, "_monotonic", fake_monotonic):
            with self.assertRaises(api.TransportTimeout):
                api.UrllibTransport()._read(Trickle(200, message(), b""), deadline=100.5)
        # four reads before the deadline, then at most the 0.25 s grace at 0.1 s per read
        self.assertLessEqual(Trickle.reads, 8)

    def test_each_read_waits_at_most_the_time_left_on_a_real_socket(self):
        class RecordingSocket(socket.socket):
            def settimeout(self, value):
                self.timeouts.append(value)
                super().settimeout(value)

        left, right = socket.socketpair()
        sock = RecordingSocket(fileno=left.detach())
        sock.timeouts = []
        stop = threading.Event()

        def trickle():
            right.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
            while not stop.is_set():
                try:
                    right.sendall(b"x")
                except OSError:
                    return
                time.sleep(0.02)

        writer = threading.Thread(target=trickle, daemon=True)
        writer.start()
        try:
            resp = http.client.HTTPResponse(sock)
            resp.begin()
            start = time.monotonic()
            with self.assertRaises(api.TransportTimeout):
                api.UrllibTransport()._read(resp, start + 0.3)
            elapsed = time.monotonic() - start
        finally:
            stop.set()
            writer.join(timeout=2)
            sock.close()
            right.close()
        # v0.4's read(65536) waited for all 1000 bytes (20 s at this rate)
        self.assertLess(elapsed, 1.5)
        self.assertGreater(len(sock.timeouts), 3)
        self.assertTrue(all(0 < t <= 0.3 + 1e-6 for t in sock.timeouts), sock.timeouts[:5])

    def test_a_complete_answer_on_a_real_socket_survives_a_passed_deadline(self):
        for body, headers in ((b'{"id": "x"}', b"Content-Length: 11\r\n"), (b'{"id": "y"}', b"Connection: close\r\n")):
            with self.subTest(headers=headers):
                left, right = socket.socketpair()
                try:
                    right.sendall(b"HTTP/1.1 201 Created\r\n" + headers + b"\r\n" + body)
                    right.shutdown(socket.SHUT_WR)
                    resp = http.client.HTTPResponse(left)
                    resp.begin()
                    self.assertEqual(api.UrllibTransport()._read(resp, time.monotonic() - 61.0), body)
                finally:
                    left.close()
                    right.close()

    def test_an_interim_answer_to_a_mutation_is_an_unknown_outcome(self):
        transport = self.transport_with(FakeHTTPResponse(103, message(), b""))
        client = api.RunPodClient(KEY, transport, RecordingGuard([]), FakeClock())
        with self.assertRaises(api.OutcomeUnknown):
            client.create_endpoint(CREATE_BODY)


class DateSampleTests(unittest.TestCase):
    """A4: last_date is the most recent answer (either host) whose Date header parsed."""

    def test_the_sample_brackets_the_transport_call(self):
        r = rig([respond(200, ENDPOINT, {"Date": IMF_DATE})], latency_s=0.25)
        self.assertIsNone(r.client.last_date)
        start = r.clock.time()
        r.client.get_endpoint(EID)
        self.assertEqual(r.client.last_date, api.DateSample(t_send=start, t_recv=start + 0.25, date=IMF_EPOCH))

    def test_either_host_and_any_status_count(self):
        answers = {
            "job API": (lambda c: c.status(EID, JOB), respond(200, {"id": JOB}, {"date": IMF_DATE})),
            "404": (lambda c: c.get_endpoint(EID), respond(404, {"title": "Not Found"}, {"Date": IMF_DATE})),
            "400": (lambda c: c.balance(), respond(400, {"title": "Bad"}, {"Date": IMF_DATE})),
            "a mutation": (lambda c: c.run(EID, NOOP, POLICY), respond(200, {"id": JOB}, {"Date": IMF_DATE})),
            "a refused mutation": (lambda c: c.run(EID, NOOP, POLICY),
                                   respond(429, None, {"Date": IMF_DATE, "Retry-After": "600"})),
        }
        for label, (call, answer) in answers.items():
            with self.subTest(label):
                r = rig([answer])
                try:
                    call(r.client)
                except api.RunPodError:
                    pass
                self.assertEqual(r.client.last_date.date, IMF_EPOCH)

    def test_the_most_recent_parseable_date_wins_and_others_keep_it(self):
        later = "Wed, 10 Dec 2025 10:00:09 GMT"
        r = rig([respond(503, None, {"Date": IMF_DATE}), respond(200, ENDPOINT, {"Date": later}),
                 respond(200, ENDPOINT), respond(200, ENDPOINT, {"Date": "yesterday"}),
                 api.TransportTimeout("t"), respond(200, ENDPOINT)])
        r.client.get_endpoint(EID)  # 503 then 200: the retry's answer is the latest
        self.assertEqual(r.client.last_date.date, IMF_EPOCH + 4)
        first = r.client.last_date
        r.client.get_endpoint(EID)  # no Date header
        r.client.get_endpoint(EID)  # an unparseable one
        r.client.get_endpoint(EID)  # a timeout, then an answer without Date
        self.assertIs(r.client.last_date, first)

    def test_date_sample_is_a_frozen_dataclass(self):
        sample = api.DateSample(1.0, 2.0, 3.0)
        self.assertEqual((sample.t_send, sample.t_recv, sample.date), (1.0, 2.0, 3.0))
        with self.assertRaises(AttributeError):
            sample.date = 4.0

    def test_parse_http_date_accepts_the_three_rfc7231_forms_in_gmt(self):
        expected = float(calendar.timegm((1994, 11, 6, 8, 49, 37)))
        for value in ("Sun, 06 Nov 1994 08:49:37 GMT", "Sunday, 06-Nov-94 08:49:37 GMT",
                      "Sun Nov  6 08:49:37 1994", " Sun, 06 Nov 1994 08:49:37 GMT "):
            with self.subTest(value=value):
                self.assertEqual(api.parse_http_date(value), expected)  # asctime read as UTC, not local
        self.assertEqual(api.parse_http_date(email.utils.formatdate(1_765_360_800.0, usegmt=True)), 1_765_360_800.0)

    def test_parse_http_date_refuses_everything_else(self):
        for value in (
            "Sun, 06 Nov 1994 08:49:37 +0100", "Sun, 06 Nov 1994 08:49:37 +0000", "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 06 Nov 1994 08:49:37 PST", "Sun, 06 Nov 1994 08:49:37", "Sun, 06 Nov 1994 08:49:37 gmt",
            "sun, 06 Nov 1994 08:49:37 GMT", "Sun, 6 Nov 1994 08:49:37 GMT", "Sun, 06 nov 1994 08:49:37 GMT",
            "Sun, 31 Feb 1994 08:49:37 GMT", "Sun, 06 Nov 1994 25:49:37 GMT", "Sun, 06 Nov 1994 08:49:60 GMT",
            "Mon, 01 Jan 99999999999999999999 00:00:00 GMT", "Sun, ٠٦ Nov 1994 08:49:37 GMT",
            "Sun Nov 6 08:49:37 1994", "1994-11-06T08:49:37Z", "784111777", "",
            f"{IMF_DATE}, {IMF_DATE}", None, 784111777, b"Sun, 06 Nov 1994 08:49:37 GMT",
        ):
            with self.subTest(value=value):
                self.assertIsNone(api.parse_http_date(value))


class AccountIdTests(unittest.TestCase):
    """A5 / AD27: GET /v2/account gives the account id; nothing else of the answer leaves."""

    def test_returns_only_the_id(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.jsonl")
            r = rig([respond(200, {"id": ACCOUNT_ID, "email": ACCOUNT_EMAIL})], api_log=JsonlLog(path))
            self.assertEqual(r.client.account_id(), ACCOUNT_ID)
            with open(path, encoding="utf-8") as fh:
                logged = fh.read()
        self.assertNotIn(ACCOUNT_EMAIL, logged)
        self.assertNotIn(ACCOUNT_ID, logged)
        self.assertEqual(json.loads(logged)["path"], "/v2/account")
        self.assertEqual(r.guard.calls, [("account_read", None)])
        (req,) = r.transport.requests
        self.assertEqual((req.method, req.url, req.body), ("GET", f"{MGMT}/account", None))
        self.assertNotIn(ACCOUNT_EMAIL, repr(r.client))

    def test_an_answer_without_a_usable_id_is_refused_without_echo(self):
        bodies = {
            "no id": {"email": ACCOUNT_EMAIL},
            "empty id": {"id": "", "email": ACCOUNT_EMAIL},
            "blank id": {"id": "   ", "email": ACCOUNT_EMAIL},
            "numeric id": {"id": 4242, "email": ACCOUNT_EMAIL},
            "null id": {"id": None, "email": ACCOUNT_EMAIL},
            "an array": [{"id": ACCOUNT_ID, "email": ACCOUNT_EMAIL}],
        }
        raws = {"not JSON": f"id={ACCOUNT_ID} email={ACCOUNT_EMAIL}".encode(),
                "duplicate keys": f'{{"id": "{ACCOUNT_ID}", "id": "x", "email": "{ACCOUNT_EMAIL}"}}'.encode()}
        answers = {k: respond(200, v) for k, v in bodies.items()} | {k: respond(200, raw=v) for k, v in raws.items()}
        for label, answer in answers.items():
            with self.subTest(label):
                r = rig([answer])
                with self.assertRaises(api.UnexpectedResponse) as cm:
                    r.client.account_id()
                for text in (str(cm.exception), repr(cm.exception), repr(cm.exception.args)):
                    self.assertNotIn(ACCOUNT_EMAIL, text)
                    self.assertNotIn("4242", text)
                self.assertIsNone(cm.exception.__cause__)
                self.assertIsNone(cm.exception.__context__)

    def test_error_answers_carry_their_status_only(self):
        echo = {"title": "Forbidden", "detail": f"key of {ACCOUNT_EMAIL} lacks account:read"}
        for status in (401, 403, 404, 500):
            with self.subTest(status=status):
                r = rig([respond(status, echo)] * 5)
                with self.assertRaises(api.ApiError) as cm:
                    r.client.account_id()
                self.assertEqual((cm.exception.status, cm.exception.detail), (status, f"HTTP {status}"))
                self.assertNotIn(ACCOUNT_EMAIL, str(cm.exception))

    def test_a_503_is_retried_and_a_refusal_sends_nothing(self):
        r = rig([respond(503), respond(200, {"id": ACCOUNT_ID, "email": None})])
        self.assertEqual(r.client.account_id(), ACCOUNT_ID)
        r = rig([respond(200, {"id": ACCOUNT_ID})], deny={"*"})
        with self.assertRaises(Denied):
            r.client.account_id()
        self.assertEqual(r.transport.requests, [])

    def test_get_registry_is_removed(self):
        self.assertFalse(hasattr(api.RunPodClient, "get_registry"))


class NotFoundBodyTests(unittest.TestCase):
    """404 bodies (S6, T4.1, AD12, AD31): a 404 is "not found" only with the API's error body."""

    READS = {
        "get_endpoint": (lambda c: c.get_endpoint(EID), f"/v2/serverless/{EID}"),
        "get_endpoint teardown": (lambda c: c.get_endpoint(EID, teardown=True), f"/v2/serverless/{EID}"),
        "get_endpoint_raw_env": (lambda c: c.get_endpoint_raw_env(EID), f"/v2/serverless/{EID}"),
        "list_workers": (lambda c: c.list_workers(EID, teardown=True, max_sleep_s=2), f"/v2/serverless/{EID}/workers"),
        "status": (lambda c: c.status(EID, JOB, max_sleep_s=2), f"/v2/{EID}/status/{JOB}"),
    }
    API_BODIES = (
        {"title": "Not Found", "status": 404, "detail": "endpoint not found"},  # management problem+json
        {"error": "request does not exist"},  # job API
        {"detail": "gone"}, {"message": "gone"}, {"title": "Not Found", "status": 404.0},
        {"title": "Not Found", "detail": "", "status": 404},
    )
    EDGE_BODIES = {
        "empty": b"", "plain text": b"404 page not found", "html": b"<html><body>Not Found</body></html>",
        "a JSON array": b'[{"title": "Not Found"}]', "a JSON string": b'"not found"', "null": b"null",
        "an empty object": b"{}", "only empty strings": b'{"detail": "", "title": "   "}',
        "a problem string that is not a string": b'{"title": 404}',
        "another status": b'{"title": "Not Found", "status": 500}',
        "status as a string": b'{"title": "Not Found", "status": "404"}',
        "status true": b'{"title": "Not Found", "status": true}',
        "duplicate keys": b'{"title": "a", "title": "b"}', "invalid UTF-8": b"\xff\xfe",
        "nested too deep": b"[" * 20000,
    }

    def test_the_api_error_body_means_not_found(self):
        for name, (call, _) in self.READS.items():
            for body in self.API_BODIES:
                with self.subTest(name, body=body):
                    r = rig([respond(404, body)])
                    self.assertIsNone(call(r.client))
                    self.assertEqual(len(r.transport.requests), 1)

    def test_any_other_404_is_an_unexpected_response_and_never_retried(self):
        for name, (call, path) in self.READS.items():
            for label, raw in self.EDGE_BODIES.items():
                with self.subTest(name, body=label):
                    r = rig([respond(404, raw=raw, headers={"Content-Type": "text/plain"}), respond(200, {})])
                    with self.assertRaises(api.UnexpectedResponse) as cm:
                        call(r.client)
                    err = cm.exception
                    self.assertEqual((err.status, err.path, err.detail), (404, path, api.NOT_FOUND_WITHOUT_BODY))
                    self.assertEqual(err.detail, "a 404 without the API's error body")
                    self.assertEqual(len(r.transport.requests), 1)

    def test_the_pre_read_of_patch_and_delete_follows_the_same_rule(self):
        mutations = {
            "patch_endpoint": (lambda c: c.patch_endpoint(EID, PATCH_BODY), "PATCH"),
            "delete_endpoint": (lambda c: c.delete_endpoint(EID), "DELETE"),
        }
        for name, (call, method) in mutations.items():
            with self.subTest(name, body="the API's"):
                r = rig([respond(404, {"title": "Not Found", "status": 404})])
                with self.assertRaises(api.ApiError) as cm:
                    call(r.client)
                self.assertEqual(cm.exception.status, 404)
                self.assertNotIsInstance(cm.exception, api.UnexpectedResponse)
            with self.subTest(name, body="an edge 404"):
                r = rig([respond(404, raw=b"404 page not found"), respond(204)])
                with self.assertRaises(api.UnexpectedResponse) as cm:
                    call(r.client)
                self.assertEqual((cm.exception.status, cm.exception.detail), (404, api.NOT_FOUND_WITHOUT_BODY))
                self.assertEqual(sent(r, method), [])
                self.assertEqual(r.guard.live_calls, [])

    def test_other_reads_keep_a_404_as_an_api_error(self):
        for call in (lambda c: c.health(EID), lambda c: c.balance(), lambda c: c.billing_serverless(EID)):
            for answer in (respond(404, {"title": "Not Found"}), respond(404, raw=b"not found")):
                r = rig([answer])
                with self.assertRaises(api.ApiError) as cm:
                    call(r.client)
                self.assertEqual(cm.exception.status, 404)


class DeleteOnSendTests(unittest.TestCase):
    """AD45: delete_endpoint(eid, on_send=...) calls on_send() after the pre-GET and
    verify_live, immediately before the DELETE reaches the transport."""

    def rig_with_hook(self, steps, **kwargs):
        r = rig(steps, **kwargs)
        calls = []

        def on_send(*args, **kw):
            calls.append((args, kw))
            r.journal.append(("on_send",))

        return r, calls, on_send

    def test_on_send_runs_once_right_before_the_delete(self):
        r, calls, on_send = self.rig_with_hook([respond(200, ENDPOINT), respond(204)])
        original = api.RunPodClient._wait_to_send

        def recording_wait(client, method, url_path, management, pause):
            r.journal.append(("may send", method))
            return original(client, method, url_path, management, pause)

        with mock.patch.object(api.RunPodClient, "_wait_to_send", recording_wait):
            self.assertIsNone(r.client.delete_endpoint(EID, on_send=on_send))
        url = f"{MGMT}/serverless/{EID}"
        # after every wait (a 429 hold may delay the DELETE), immediately before the transport
        self.assertEqual(r.journal, [
            ("guard", "endpoint_write", EID), ("may send", "GET"), ("send", "GET", url), ("verify_live", EID),
            ("may send", "DELETE"), ("on_send",), ("send", "DELETE", url),
        ])
        self.assertEqual(calls, [((), {})])

    def test_an_exception_from_on_send_propagates_and_nothing_is_sent(self):
        failure = OSError("the state file could not be written")

        def on_send():
            raise failure

        r = rig([respond(200, ENDPOINT), respond(204)])
        with self.assertRaises(OSError) as cm:
            r.client.delete_endpoint(EID, on_send=on_send)
        self.assertIs(cm.exception, failure)
        self.assertEqual(sent(r, "DELETE"), [])

    def test_on_send_is_not_called_when_anything_before_it_refuses(self):
        cases = {
            "the guard": dict(steps=[respond(200, ENDPOINT), respond(204)], deny={EID}),
            "an API 404 pre-read": dict(steps=[respond(404, {"title": "Not Found", "status": 404})]),
            "an edge 404 pre-read": dict(steps=[respond(404, raw=b"not found")]),
            "a failed pre-read": dict(steps=[respond(503)] * 5),
            "a lost pre-read": dict(steps=[api.TransportTimeout("t")] * 5),
            "verify_live": dict(steps=[respond(200, ENDPOINT), respond(204)], refuse_live=True),
            "another id re-read": dict(steps=[respond(200, {**ENDPOINT, "id": OTHER_EID}), respond(204)]),
        }
        for label, kwargs in cases.items():
            with self.subTest(label):
                r, calls, on_send = self.rig_with_hook(kwargs.pop("steps"), **kwargs)
                with self.assertRaises(Exception):
                    r.client.delete_endpoint(EID, on_send=on_send)
                self.assertEqual(calls, [])
                self.assertEqual(sent(r, "DELETE"), [])

    def test_on_send_is_not_called_while_a_429_hold_outlasts_the_budget(self):
        r, calls, on_send = self.rig_with_hook(
            [respond(200, ENDPOINT), respond(429, None, {"Retry-After": "600"}),
             respond(200, ENDPOINT), respond(204)])
        with self.assertRaises(api.Throttled) as cm:
            r.client.delete_endpoint(EID, on_send=on_send)
        self.assertEqual(cm.exception.status, 429)
        self.assertEqual(len(calls), 1)  # that DELETE was sent (and refused)
        with self.assertRaises(api.Throttled) as cm:
            r.client.delete_endpoint(EID, on_send=on_send)
        self.assertIsNone(cm.exception.status)  # the hold: this DELETE was never sent
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(sent(r, "DELETE")), 1)

    def test_a_sent_delete_counts_whatever_its_answer(self):
        outcomes = {
            "204": (respond(204), None),
            "lost": (api.TransportTimeout("t"), api.OutcomeUnknown),
            "503": (respond(503), api.OutcomeUnknown),
            "303": (respond(303), api.OutcomeUnknown),
            "429": (respond(429, None, {"Retry-After": "5"}), api.Throttled),
            "409": (respond(409, {"title": "Conflict"}), api.ApiError),
            "404": (respond(404, {"title": "Not Found"}), api.ApiError),
        }
        for label, (answer, raised) in outcomes.items():
            with self.subTest(label):
                r, calls, on_send = self.rig_with_hook([respond(200, ENDPOINT), answer])
                if raised is None:
                    r.client.delete_endpoint(EID, on_send=on_send)
                else:
                    with self.assertRaises(raised):
                        r.client.delete_endpoint(EID, on_send=on_send)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(sent(r, "DELETE")), 1)

    def test_on_send_must_be_callable_and_keyword_only(self):
        r = rig([respond(200, ENDPOINT), respond(204)])
        with self.assertRaises(TypeError):
            r.client.delete_endpoint(EID, on_send="not callable")
        with self.assertRaises(TypeError):
            r.client.delete_endpoint(EID, lambda: None)
        self.assertEqual(r.transport.requests, [])
        r = rig([respond(200, ENDPOINT), respond(204)], deny={EID})
        with self.assertRaises(Denied):  # the guard still runs first
            r.client.delete_endpoint(EID, on_send="not callable")


class ModuleBoundaryTests(unittest.TestCase):
    """The client is a keyed module: the standard library and its own package only."""

    def test_imports_only_the_standard_library_and_the_package(self):
        tree = ast.parse(Path(api.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                names = [(node.module or "").split(".")[0]]
            else:
                continue
            for name in names:
                with self.subTest(module=name):
                    self.assertTrue(name == "__future__" or name in sys.stdlib_module_names, name)

    def test_the_public_names(self):
        for name in ("DateSample", "parse_http_date", "NOT_FOUND_WITHOUT_BODY", "LIST_PAGE_LIMIT"):
            self.assertTrue(hasattr(api, name), name)
        self.assertIn("DateSample", api.__all__)
        self.assertIn("parse_http_date", api.__all__)
        self.assertEqual(api.LIST_PAGE_LIMIT, 100)



# ---------------------------------------------------------------------------------------------
# Fix round W7, batch A [AD116, AD117]


class TeardownListTests(unittest.TestCase):
    def test_list_endpoints_with_teardown_skips_the_pause_and_still_honours_a_429_hold(self):
        """[AD116] The deletion proof, the final list and the pending-create re-lists must not wait
        behind the floor kept for production tooling; a 429 hold still applies to them."""
        r = rig([
            respond(200, ENDPOINT, {"RateLimit": LONG_PAUSE}),
            respond(200, page([ENDPOINT])),
            respond(429, {"detail": "slow down"}, {"Retry-After": "600"}),
        ])
        r.client.get_endpoint(EID)
        with self.assertRaises(api.Throttled) as cm:
            r.client.list_endpoints()
        self.assertIsNone(cm.exception.status)
        self.assertEqual(len(r.transport.requests), 1)
        rows = r.client.list_endpoints(teardown=True)
        self.assertEqual([row["id"] for row in rows], [EID])
        self.assertEqual(r.sleeps, [])
        with self.assertRaises(api.Throttled) as cm:
            r.client.list_endpoints(teardown=True)  # answered 429: the hold is set
        self.assertEqual(cm.exception.status, 429)
        with self.assertRaises(api.Throttled) as cm:
            r.client.list_endpoints(teardown=True)  # the hold: not sent
        self.assertIsNone(cm.exception.status)
        self.assertEqual(len(r.transport.requests), 3)


class _PairConnection(api._DeadlineHTTPSConnection):
    """The real deadline connection over one end of a socketpair: no TLS and no network. Everything
    after connect() (the request, http.client's response parsing) is the real code."""

    sock_for_test: socket.socket | None = None

    def connect(self):
        self.sock = type(self).sock_for_test


class WholeExchangeDeadlineTests(unittest.TestCase):
    """[AD117] One deadline bounds the whole exchange: a trickled status line or header cannot
    stretch a call past timeout_s (plus the late-read grace)."""

    def exchange(self, head: bytes, body: bytes, *, per_byte_s: float, timeout_s: float):
        left, right = socket.socketpair()
        _PairConnection.sock_for_test = left
        stop = threading.Event()

        def server():
            try:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = right.recv(4096)
                    if not chunk:
                        return
                    data += chunk
                for i in range(len(head)):
                    if stop.is_set():
                        return
                    right.sendall(head[i:i + 1])
                    time.sleep(per_byte_s)
                right.sendall(body)
            except OSError:
                return

        writer = threading.Thread(target=server, daemon=True)
        writer.start()
        transport = api.UrllibTransport(timeout_s=timeout_s)
        start = time.monotonic()
        try:
            with mock.patch.object(api._DeadlineHTTPSHandler, "connection_class", _PairConnection):
                try:
                    return transport(request(timeout_s=timeout_s)), time.monotonic() - start
                except api.TransportError as exc:
                    return exc, time.monotonic() - start
        finally:
            stop.set()
            writer.join(timeout=5)
            left.close()
            right.close()

    def test_a_trickled_head_cannot_stretch_the_call(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nX-Pad: " + b"x" * 30 + b"\r\n\r\n"
        outcome, elapsed = self.exchange(head, b"{}", per_byte_s=0.05, timeout_s=1.0)
        self.assertIsInstance(outcome, api.TransportTimeout)
        self.assertLess(elapsed, 1.0 + 0.6)  # v0.5 took len(head) x 0.05 s, about 4.6 s

    def test_a_prompt_answer_passes_through_the_deadline_connection(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n"
        outcome, _ = self.exchange(head, b'{"id": "x"}', per_byte_s=0.0, timeout_s=5.0)
        self.assertIsInstance(outcome, api.Response)
        self.assertEqual((outcome.status, outcome.body), (200, b'{"id": "x"}'))

    def test_the_https_handler_is_the_deadline_handler(self):
        handlers = api.UrllibTransport()._opener.handle_open["https"]
        self.assertEqual([type(h).__name__ for h in handlers], ["_DeadlineHTTPSHandler"])


if __name__ == "__main__":
    unittest.main()

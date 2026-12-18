"""reconcile: bill files, bucket assignment, the fit of c, cross-fitting with the fold minimum,
groups not judged (crash restarts, unpriced sessions), the C1 verdicts and their evaluability,
scope and the within-GPU check (v0.4), and v0.5 [M6, M11, AD20, AD21, AD6]: scope 'all' over the
confirmatory arms only, arms_ran, the per-endpoint tolerance with its 1 s-per-run floor in seconds
at the catalog rate, FOLD_MIN_ENDPOINTS, settled_runs, the descriptive influence, revisions, price
scale and COLD_PULL scores, the OLS point order, and the within-GPU coverage note. The fourth
addendum: bill reads made under an identity mismatch count for nothing [AD82]; influence covers
every endpoint in scope and every C1 verdict [AD94]; every per-endpoint list and joined reason
string follows ENDPOINT_ORDER, so relabelled ids change nothing but the ids [AD95].

Inputs are synthetic events, labels and bill reads in the ARCHITECTURE formats (the labeller's
v0.5 evidence keys are stubbed in the labels).
"""

import ast
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import unittest
from collections import defaultdict

from s2zbench import constants, stats
from s2zbench import costmodel as cm
from s2zbench import reconcile as rc

# 2026-12-10T09:00:00Z, an hour edge. Whole and quarter seconds stay exact at this magnitude.
T0 = dt.datetime(2026, 12, 10, 9, 0, tzinfo=dt.timezone.utc).timestamp()
H = 3600.0
A40 = 1.22 / 3600
L40S = 1.89 / 3600
RATES = {"NVIDIA A40": A40, "NVIDIA L40S": L40S}
EP_A = "bench-endpoint-aaaa"
EP_B = "bench-endpoint-bbbb"
EP_C = "bench-endpoint-cccc"
EP_D = "bench-endpoint-dddd"
EP_E = "bench-endpoint-eeee"
EP_F = "bench-endpoint-ffff"
DISK = 0.000926


def label(seq, name, *, capacity=0.0, initializing=0.0, unhealthy=0.0, pre_start=0.0):
    """A JobLabel as a dict, with evidence["waits"] in the ARCHITECTURE shape (v0.5: pre_start_s). A
    zero wait has hi 0 too; a positive one has lo and hi set off its mid."""
    def span(mid):
        return {"lo": max(0.0, mid - 1.0), "mid": mid, "hi": mid + 2.0 if mid else 0.0}

    waits = {"window": [0.0, 0.0], "capacity_s": span(capacity), "initializing_s": span(initializing),
             "unhealthy_s": span(unhealthy), "unexplained_s": span(0.0), "pre_start_s": span(pre_start),
             "unobserved_s": 0.0, "polls": 4}
    return {"job_seq": seq, "job_id": f"job-{seq:03d}", "label": name, "modifiers": [], "evidence": {"waits": waits}}


def done(seq, pickup, exec_s, *, proc="proc-1", worker="worker-aaaa", served=0, delay_s=0.5, proc_start=None,
         run_id="run-r"):
    """A job_done event with the handler's s2zb.job.v2 output (see tests/test_costmodel.py)."""
    end = pickup + exec_s
    return {
        "type": "job_done", "run_id": run_id, "t_wall": end + 0.75, "job_seq": seq, "job_id": f"job-{seq:03d}",
        "status": "COMPLETED", "delay_ms": delay_s * 1000, "exec_ms": exec_s * 1000, "worker_id": worker,
        "failure": None, "error": None, "client_terminal_wall": end + 0.5, "censored": False,
        "output": {
            "schema": constants.JOB_SCHEMA, "kind": "generate",
            "proc": {"proc_uuid": proc, "worker_id": worker, "proc_start_wall": proc_start},
            "startup": None,
            "job": {"jobs_served_before": served, "job_seq": seq, "pickup_wall": pickup, "end_wall": end},
            "failure": None,
        },
    }


def run(sessions, bills, rates, *, scope="all", arms_ran=None, settled_runs=None, deleted_walls=None, reads=(),
        run_meta=None, n_boot=100, **kw):
    """reconcile.reconcile with v0.5's required keywords. Unless a test says otherwise, every arm of
    the sessions ran (arms_ran) and every run has a settled bill (settled_runs), so each test
    isolates one rule."""
    sessions = list(sessions)
    arms = {s.arm for s in sessions if s.arm} if arms_ran is None else arms_ran
    settled = {s.run_id for s in sessions if s.run_id} if settled_runs is None else settled_runs
    return rc.reconcile(sessions, bills, rates, scope=scope, arms_ran=arms, deleted_walls=deleted_walls or {},
                        settled_runs=settled, reads=reads, run_meta=run_meta, n_boot=n_boot, **kw)


def one_job_session(pickup, exec_s, *, in_worker=20.0, endpoint=EP_A, gpus=None, run_id="run-r", arm="E3"):
    """One cold job with no waits. Under c = 0 its model span is [pickup - in_worker, pickup + exec_s + 5 s idle],
    and S_a = delayTime = in_worker = S_b."""
    job = done(1, pickup, exec_s, proc_start=pickup - in_worker, delay_s=in_worker, run_id=run_id)
    gpus = {"worker-aaaa": "NVIDIA A40"} if gpus is None else gpus
    return cm.sessions([job], [label(1, "COLD_CACHED")], 5, endpoint_id=endpoint, gpus=gpus, arm=arm, run_id=run_id)[0]


def episodes_run(run_id, endpoint, arm, start, gaps, *, warm=3, exec_s=10.0, in_worker=20.0):
    """FlashBoot off: every episode is a new process on worker-aaaa. Episode 0 is submitted at `start`,
    episode k > 0 gaps[k] seconds after the previous episode's last job ended. Each process starts
    5 s after its submit and picks up `in_worker` seconds later; warm jobs follow 0.5 s apart."""
    events, labels, seq, end = [], [], 1, start
    for k, gap in enumerate(gaps):
        submit = start if k == 0 else end + gap
        proc_start = submit + 5.0
        pickup = proc_start + in_worker
        for j in range(1 + warm):
            events.append(done(seq, pickup, exec_s, proc=f"{run_id}-proc-{k}", served=j,
                               delay_s=pickup - submit if j == 0 else 0.25, proc_start=proc_start, run_id=run_id))
            labels.append(label(seq, "COLD_CACHED" if j == 0 else "WARM"))
            seq, end = seq + 1, pickup + exec_s
            pickup = end + 0.5
    return cm.sessions(events, labels, 5, run_id=run_id, arm=arm, endpoint_id=endpoint,
                       gpus={"worker-aaaa": "NVIDIA A40"})


def spaced_run(run_id, endpoint, n, *, arm="E3", exec_s=10.0, in_worker=20.0, gpu="NVIDIA A40", start=T0 + 600.0):
    """n one-job new-process sessions 4 h apart, each alone in its bucket group: under c its billed
    seconds are ceil(in_worker + c_new + exec_s + 5 s idle)."""
    events, labels = [], []
    for k in range(n):
        pickup = start + k * 4 * H
        events.append(done(k + 1, pickup, exec_s, proc=f"{run_id}-proc-{k}", delay_s=in_worker,
                           proc_start=pickup - in_worker, run_id=run_id))
        labels.append(label(k + 1, "COLD_CACHED"))
    return cm.sessions(events, labels, 5, run_id=run_id, arm=arm, endpoint_id=endpoint, gpus={"worker-aaaa": gpu})


def bill(endpoint, start, gpu_usd, *, disk=0.0, read_wall=None, end=None, source=None):
    return rc.BillRecord(endpoint, start, start + H if end is None else end, gpu_usd, disk, gpu_usd + disk,
                         read_wall=read_wall, source=source)


def invoice(sessions, rates, c, read_wall, *, rng=None, noise_s=0.0, extra=None):
    """What RunPod would bill if model (b) with constants c were true: each session wholly in the
    hour bucket where it ends, at its own run's rate, plus noise. `extra` maps a session id to
    seconds billed on top that the model does not predict (a crash restart, a kept-alive tail).
    A session the model cannot price (an UNLABELLED start) is billed its `extra` seconds alone."""
    amounts = defaultdict(float)
    for sc in cm.price_sessions(sessions, rates, None, "b", c):
        hour = math.floor(sc.interval[1] / H) * H
        added = (extra or {}).get(sc.session_id, 0.0)
        if sc.billed_s is None:
            amounts[(sc.endpoint_id, hour)] += added * sc.rate_usd_s
            continue
        noise = rng.uniform(-noise_s, noise_s) if rng else 0.0
        amounts[(sc.endpoint_id, hour)] += (sc.billed_s + noise + added) * sc.rate_usd_s
    return [bill(e, h, usd, disk=DISK, read_wall=read_wall) for (e, h), usd in sorted(amounts.items())]


def cost(session_id, t0, t1, *, raw=None, kind=cm.NEW_PROCESS, start_def="b", endpoint=EP_A, gpu="NVIDIA A40",
         priced=True, rate=None, crash=()):
    """A SessionCost priced at c = 0 whose model span is exactly [t0, t1]; `crash` lists job_seqs
    with a crash restart."""
    raw = t1 - t0 if raw is None else raw
    billed = math.ceil(raw)
    rate = RATES[gpu] if rate is None else rate
    return cm.SessionCost(
        session_id=session_id, run_id="run-r", arm="E3", endpoint_id=endpoint, worker_id="worker-aaaa",
        gpu_type=gpu, start_def=start_def, start_kind=kind, start_label=None, n_jobs=1, start_s=0.0, c_s=0.0,
        exec_s=t1 - t0 - 5.0, gaps_s=0.0, gap_excess_s=0.0, idle_s=5.0,
        billed_s_raw=raw if priced else None, billed_s=billed if priced else None, rate_usd_s=rate if priced else None,
        usd=billed * rate if priced else None, first_pickup_wall=t0, end_wall=t1 - 5.0, crash_jobs=tuple(crash),
    )


def record(start, end, gpu, *, endpoint=EP_A, disk=DISK, fee=0.0):
    rec = {"startTime": start, "gpuAmount": gpu, "cpuAmount": 0.0, "diskAmount": disk,
           "totalAmount": gpu + disk + fee, "feeAmount": fee}
    if end is not None:
        rec["endTime"] = end
    if endpoint is not None:
        rec["serverlessId"] = endpoint
    return rec


def _query(endpoint_ids, query):
    return {"serverlessId": endpoint_ids[0], "lastN": 24, **({"bucketSize": query} if query else {})}


def write_private(directory, name, read_wall, records, *, endpoint_ids=(EP_A,), query="hour", sha="auto",
                  tamper=None, run_id="run-r", identity_ok=None):
    """A stored bill read in the private form: the exact response text and the SHA-256 of its bytes.
    identity_ok, when given, is stored as the driver marks a read made under an identity mismatch
    [AD82] ("identity_ok": false)."""
    body = json.dumps({"records": records, "metadata": {"recordCount": len(records)}})
    doc = {"read_wall": read_wall, "run_id": run_id, "endpoint_ids": list(endpoint_ids),
           "query": _query(endpoint_ids, query), "response": body if tamper is None else tamper(body)}
    if sha is not None:
        doc["sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest() if sha == "auto" else sha
    if identity_ok is not None:
        doc[rc.IDENTITY_OK_KEY] = identity_ok
    return _dump(directory, name, doc)


def write_public(directory, name, read_wall, records, *, endpoint_ids=(EP_A,), query="hour", run_id="run-r"):
    """The public export's copy: the parsed response and the hash of the private raw response."""
    doc = {"read_wall": read_wall, "run_id": run_id, "endpoint_ids": list(endpoint_ids),
           "query": _query(endpoint_ids, query),
           "response": {"records": records, "metadata": {"recordCount": len(records)}},
           "raw_response_sha256": "f" * 64}
    return _dump(directory, name, doc)


def _dump(directory, name, doc):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return path


class LoadBillsTest(unittest.TestCase):
    def test_reads_records_and_keeps_the_latest_read(self):
        with tempfile.TemporaryDirectory() as d:
            folder = os.path.join(d, "account-1")
            os.makedirs(folder)
            first = write_private(folder, "r1.json", T0 + 2.5 * H, [
                record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.010)])
            second = write_private(folder, "r2.json", T0 + 24 * H, [
                record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.011),
                record("2026-12-10T10:00:00Z", "2026-12-10T11:00:00Z", 0.005)])
            records = rc.load_bills([d])
            self.assertEqual(len(records), 2)
            nine, ten = records
            self.assertEqual((nine.endpoint_id, nine.start, nine.end), (EP_A, T0, T0 + H))
            self.assertEqual((nine.gpu_usd, nine.disk_usd, nine.reads, nine.revised), (0.011, DISK, 2, True))
            self.assertAlmostEqual(nine.total_usd, 0.011 + DISK)
            self.assertEqual((nine.read_wall, nine.source, nine.run_id, nine.form),
                             (T0 + 24 * H, "r2.json", "run-r", rc.PRIVATE_FORM))
            self.assertEqual((ten.start, ten.reads, ten.revised), (T0 + H, 1, False))
            self.assertEqual(len(rc.load_bills([first, second], latest_only=False)), 3)

    def test_an_unchanged_bucket_is_not_revised_and_a_fee_change_is(self):
        with tempfile.TemporaryDirectory() as d:
            for name, read_wall in (("r1.json", T0 + 3 * H), ("r2.json", T0 + 25 * H)):
                write_private(d, name, read_wall, [record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.01)])
            (only,) = rc.load_bills([d])
            self.assertEqual((only.reads, only.revised, only.fee_usd), (2, False, 0.0))
            write_private(d, "r3.json", T0 + 26 * H, [record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.01,
                                                             fee=0.001)])
            (fee,) = rc.load_bills([d])
            self.assertEqual((fee.fee_usd, fee.revised), (0.001, True))  # each component is kept apart [L12]

    def test_the_private_text_must_match_its_sha256(self):
        records = [record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.01)]
        with tempfile.TemporaryDirectory() as d:
            good = write_private(d, "good.json", T0, records)
            self.assertEqual([r.gpu_usd for r in rc.read_bill_file(good)], [0.01])
            tampered = write_private(d, "tampered.json", T0, records, tamper=lambda body: body.replace("0.01", "0.02"))
            wrong = write_private(d, "wrong.json", T0, records, sha="0" * 64)
            missing = write_private(d, "missing.json", T0, records, sha=None)
            for path in (tampered, wrong, missing):
                with self.subTest(path=os.path.basename(path)), self.assertRaises(ValueError):
                    rc.read_bill_file(path)
            upper = write_private(d, "upper.json", T0, records,
                                  sha=hashlib.sha256(json.dumps({"records": records, "metadata": {"recordCount": 1}})
                                                     .encode("utf-8")).hexdigest().upper())
            self.assertEqual(len(rc.read_bill_file(upper)), 1)

    def test_the_public_copy_loads_without_a_hash_check(self):
        records = [record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.01),
                   record("2026-12-10T10:00:00Z", "2026-12-10T11:00:00Z", 0.002)]
        with tempfile.TemporaryDirectory() as d:
            private = rc.read_bill_file(write_private(d, "private.json", T0 + 3 * H, records))
            public = rc.read_bill_file(write_public(d, "public.json", T0 + 3 * H, records))
            self.assertEqual({r.form for r in public}, {rc.PUBLIC_FORM})

            def strip(rs):
                return [dataclasses.replace(r, source=None, form=None) for r in rs]

            self.assertEqual(strip(public), strip(private))

    def test_records_of_another_endpoint_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            mixed = write_private(d, "mixed.json", T0, [
                record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.01),
                record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 0.5, endpoint="prod-endpoint-aaaa")])
            with self.assertRaises(ValueError) as caught:
                rc.read_bill_file(mixed)
            self.assertNotIn("prod-endpoint-aaaa", str(caught.exception))  # counts, not ids

    def test_endpoint_and_end_time_fallbacks(self):
        with tempfile.TemporaryDirectory() as d:
            path = write_private(d, "r.json", T0, [record("2026-12-10T09:00:00Z", None, 0.01, endpoint=None)])
            (only,) = rc.read_bill_file(path)
            self.assertEqual((only.endpoint_id, only.end), (EP_A, T0 + H))
            unknown_size = write_private(d, "u.json", T0, [record("2026-12-10T09:00:00Z", None, 0.01)], query=None)
            with self.assertRaises(ValueError):  # RunPod's default bucket is a day: never guess
                rc.read_bill_file(unknown_size)
            ambiguous = write_private(d, "a.json", T0, [record("2026-12-10T09:00:00Z", None, 0.01, endpoint=None)],
                                      endpoint_ids=(EP_A, EP_B))
            with self.assertRaises(ValueError):
                rc.read_bill_file(ambiguous)

    def test_bad_files_are_refused_and_naive_times_are_utc(self):
        with tempfile.TemporaryDirectory() as d:
            nan = os.path.join(d, "nan.json")
            with open(nan, "w", encoding="utf-8") as fh:
                fh.write('{"read_wall": 1, "endpoint_ids": [], "response": {"records": '
                         '[{"startTime": "2026-12-10T09:00:00Z", "gpuAmount": NaN}]}}')
            no_list = _dump(d, "nolist.json", {"read_wall": 1, "response": {"records": {}}})
            neither = _dump(d, "neither.json", {"read_wall": 1, "response": [1, 2]})
            text_record = {**record("2026-12-10T09:00:00Z", None, 0.01), "gpuAmount": "0.01"}
            text_amount = write_public(d, "text.json", T0, [text_record])
            for path in (nan, no_list, neither, text_amount):
                with self.subTest(path=os.path.basename(path)), self.assertRaises(ValueError):
                    rc.read_bill_file(path)
            naive = write_private(d, "naive.json", T0, [record("2026-12-10T09:00:00", "2026-12-10T10:00:00", 0.01)])
            self.assertEqual(rc.read_bill_file(naive)[0].start, T0)
            offset = write_private(d, "offset.json", T0, [record("2026-12-10T10:00:00+01:00", "2026-12-10t10:00:00z", 0.01)])
            self.assertEqual((rc.read_bill_file(offset)[0].start, rc.read_bill_file(offset)[0].end), (T0, T0 + H))

    NINE = ("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z")

    def test_a_read_made_under_an_identity_mismatch_counts_for_nothing(self):
        """[AD82] The driver stores such a read, under the name it would otherwise get, in
        <data>/bills/<account>/identity_mismatch/ with "identity_ok": false. No path through
        load_bills reads that folder, and read_bill_file gives no records for a document so marked."""
        with tempfile.TemporaryDirectory() as d:
            account = os.path.join(d, "account-1")
            mismatch = os.path.join(account, rc.IDENTITY_MISMATCH_DIR)
            os.makedirs(mismatch)
            write_private(account, "run-r--ep0--a.json", T0 + 3 * H, [record(*self.NINE, 0.010)])
            stored = write_private(mismatch, "run-r--ep0--a.json", T0 + 25 * H, [record(*self.NINE, 0.500)],
                                   identity_ok=False)
            unmarked = write_private(mismatch, "run-r--ep0--b.json", T0 + 26 * H, [record(*self.NINE, 0.700)])
            for root in (d, account, mismatch, stored, unmarked):  # the bills folder, an account, the folder, a file
                with self.subTest(root=os.path.relpath(root, d)):
                    expected = [] if root in (mismatch, stored, unmarked) else [(0.010, 1, False, T0 + 3 * H)]
                    self.assertEqual([(r.gpu_usd, r.reads, r.revised, r.read_wall) for r in rc.load_bills([root])],
                                     expected)
                    self.assertEqual([r.gpu_usd for r in rc.load_bills([root], latest_only=False)],
                                     [x[0] for x in expected])
            self.assertEqual(rc.read_bill_file(stored), [])  # stored for the record, counted nowhere
            self.assertEqual([r.gpu_usd for r in rc.read_bill_file(unmarked)], [0.700])  # the parser reads the mark only

    def test_the_identity_mark_alone_keeps_a_read_out_wherever_it_lies(self):
        with tempfile.TemporaryDirectory() as d:
            write_private(d, "r1.json", T0 + 3 * H, [record(*self.NINE, 0.010)])
            write_private(d, "r2.json", T0 + 25 * H, [record(*self.NINE, 0.500)], identity_ok=False)
            write_public(d, "p.json", T0 + 26 * H, [record(*self.NINE, 0.600)])
            with open(os.path.join(d, "p.json"), encoding="utf-8") as fh:
                public = json.load(fh)
            _dump(d, "p.json", {**public, rc.IDENTITY_OK_KEY: False})  # the public form is judged the same way
            (only,) = rc.load_bills([d])
            self.assertEqual((only.gpu_usd, only.reads, only.revised), (0.010, 1, False))
            write_private(d, "r3.json", T0 + 27 * H, [record(*self.NINE, 0.011)], identity_ok=True)  # a matched read
            (latest,) = rc.load_bills([d])
            self.assertEqual((latest.gpu_usd, latest.reads, latest.revised), (0.011, 2, True))
            for bad in ("false", 0, None, [False]):
                with self.subTest(identity_ok=bad):
                    path = write_private(d, "bad.json", T0, [record(*self.NINE, 0.01)], identity_ok=bad)
                    if bad is None:  # no key at all: a normal read
                        self.assertEqual(len(rc.read_bill_file(path)), 1)
                        continue
                    with self.assertRaises(ValueError):  # neither counted nor dropped silently
                        rc.read_bill_file(path)
                    os.remove(path)

    def test_a_mismatched_read_changes_no_verdict_and_no_revision(self):
        """End to end: a reconcile fed from the bills folder ignores a mismatched read whose charge
        would otherwise revise the bucket, fail the aggregate and show as the settled read [AD82]."""
        session = one_job_session(T0 - 40.0, 125.0)  # 150 s, billed in the 09:00 bucket
        other = one_job_session(T0 + 2 * H - 40.0, 125.0, endpoint=EP_B, run_id="run-b")
        deleted = T0 + 4 * H
        with tempfile.TemporaryDirectory() as d:
            account = os.path.join(d, "account-1")
            os.makedirs(os.path.join(account, rc.IDENTITY_MISMATCH_DIR))
            for name, wall in (("a-preview.json", deleted + 3 * H), ("a-settled.json", deleted + 25 * H)):
                write_private(account, name, wall, [record(*self.NINE, 150 * A40)])
            write_private(account, "b.json", deleted + 25 * H,
                          [record("2026-12-10T11:00:00Z", "2026-12-10T12:00:00Z", 150 * A40, endpoint=EP_B)],
                          endpoint_ids=(EP_B,), run_id="run-b")
            write_private(os.path.join(account, rc.IDENTITY_MISMATCH_DIR), "a-settled.json", deleted + 26 * H,
                          [record(*self.NINE, 900 * A40)], identity_ok=False)
            bills, reads = rc.load_bills([d]), rc.load_bills([d], latest_only=False)
        self.assertEqual(len(reads), 3)
        report = run([session, other], bills, {"run-r": RATES, "run-b": RATES}, c=0.0, reads=reads,
                     deleted_walls={EP_A: deleted, EP_B: deleted})
        self.assertEqual((report.verdict("b").passes, report.verdict("b").aggregate_pass), (True, True))
        revision = next(r for r in report.revisions if r.endpoint_id == EP_A)
        self.assertEqual((revision.revised, revision.settled_read_wall), (False, deleted + 25 * H))
        self.assertFalse(any("changed between bill reads" in n for n in report.notes))


class AssignTest(unittest.TestCase):
    def test_a_session_split_across_an_hour_boundary(self):
        halves = rc.assign_to_buckets([cost("s1", T0 - 60.0, T0 + 60.0)])
        self.assertEqual([(a.bucket_start, a.share) for a in halves], [(T0 - H, 0.5), (T0, 0.5)])
        self.assertEqual([a.seconds for a in halves], [60.0, 60.0])
        self.assertAlmostEqual(halves[0].usd, 60 * A40)
        quarter = rc.assign_to_buckets([cost("s2", T0 - 30.0, T0 + 90.0)])
        self.assertEqual([(a.share, a.seconds) for a in quarter], [(0.25, 30.0), (0.75, 90.0)])

    def test_given_buckets_and_the_endpoint_filter(self):
        session = cost("s1", T0 - 60.0, T0 + 60.0)
        self.assertEqual(rc.assign_to_buckets([session], [bill(EP_B, T0 - H, 0.0), bill(EP_B, T0, 0.0)]), [])
        partial = rc.assign_to_buckets([session], [(T0, T0 + H)])
        self.assertEqual([a.share for a in partial], [0.5])  # the uncovered half is not assigned
        mixed = rc.assign_to_buckets([session], [bill(EP_A, T0 - H, 0.0), {"start": T0, "end": T0 + H}])
        self.assertEqual(sum(a.share for a in mixed), 1.0)
        with self.assertRaises(ValueError):
            rc.assign_to_buckets([session], [(T0, T0)])

    def test_a_zero_length_span_falls_in_its_hour(self):
        (only,) = rc.assign_to_buckets([cost("s1", T0 + 10.0, T0 + 10.0, raw=1.0)])
        self.assertEqual((only.bucket_start, only.share, only.seconds), (T0, 1.0, 1.0))

    def test_a_drain_extension_carries_the_span_into_the_next_hour(self):
        # [M10] The extension is billed like the idle tail, so the span ends at tail_end_wall.
        extended = dataclasses.replace(cost("s1", T0 - 100.0, T0 - 20.0), drain_extension_s=80.0, tail_end_wall=T0 + 60.0)
        self.assertEqual(extended.interval, (T0 - 100.0, T0 + 60.0))
        self.assertEqual([a.bucket_start for a in rc.assign_to_buckets([extended])], [T0 - H, T0])


def planted(rng, n, c_new, c_res, *, kinds=(cm.NEW_PROCESS, cm.RESUMED), noise_s=0.3, gpus=("NVIDIA A40",)):
    """Sessions 4 h apart priced at c = 0, and bills as if ceil(raw + c) were true, each in the
    hour where the session ends, at the session's own rate."""
    costs, bills = [], []
    for k in range(n):
        kind, gpu = kinds[k % len(kinds)], gpus[k % len(gpus)]
        raw = rng.uniform(20.0, 200.0)
        t0 = T0 + k * 4 * H + rng.uniform(0.0, 1800.0)
        costs.append(cost(f"s{k}", t0, t0 + raw, kind=kind, gpu=gpu))
        true_s = math.ceil(raw + (c_res if kind == cm.RESUMED else c_new)) + rng.uniform(-noise_s, noise_s)
        bills.append(bill(EP_A, math.floor((t0 + raw) / H) * H, true_s * RATES[gpu]))
    return costs, bills


class FitCTest(unittest.TestCase):
    def test_nnls_recovers_planted_constants(self):
        costs, bills = planted(random.Random(7), 120, 1.7, 0.6)
        fit = rc.fit_c(costs, bills)
        self.assertEqual(fit.rows, 120)
        self.assertTrue(fit.identified_new_process and fit.identified_resumed)
        # Per-row error sd is about 0.34 s (round-up plus noise), so 60 rows per kind give about 0.04 s.
        self.assertAlmostEqual(fit.c.new_process, 1.7, delta=0.15)
        self.assertAlmostEqual(fit.c.resumed, 0.6, delta=0.15)
        self.assertIsNone(fit.note)

    def test_each_session_is_fitted_at_its_own_rate(self):
        costs, bills = planted(random.Random(11), 120, 1.7, 0.6, gpus=("NVIDIA A40", "NVIDIA L40S", "NVIDIA L40S"))
        fit = rc.fit_c(costs, bills)
        self.assertAlmostEqual(fit.c.new_process, 1.7, delta=0.15)
        self.assertAlmostEqual(fit.c.resumed, 0.6, delta=0.15)

    def test_an_unidentified_constant_stays_zero(self):
        costs, bills = planted(random.Random(8), 60, 1.7, 0.6, kinds=(cm.NEW_PROCESS,))
        fit = rc.fit_c(costs, bills)
        self.assertFalse(fit.identified_resumed)
        self.assertEqual(fit.c.resumed, 0.0)
        self.assertAlmostEqual(fit.c.new_process, 1.7, delta=0.15)

    def test_collinear_columns_give_one_pooled_constant(self):
        rng = random.Random(9)
        costs, bills = [], []
        for k in range(30):  # every group holds one new and one resumed session
            t0 = T0 + k * 4 * H + 60.0
            pair = [cost(f"n{k}", t0, t0 + 50.25), cost(f"r{k}", t0 + 600.0, t0 + 640.5, kind=cm.RESUMED)]
            costs += pair
            billed = sum(math.ceil(p.billed_s_raw + 1.0) for p in pair) + rng.uniform(-0.2, 0.2)
            bills.append(bill(EP_A, T0 + k * 4 * H, billed * A40))
        fit = rc.fit_c(costs, bills)
        self.assertEqual(fit.c.new_process, fit.c.resumed)
        self.assertIn("pooled", fit.note)

    def test_excluded_and_unpriced_sessions_skip_their_groups(self):
        costs, bills = planted(random.Random(10), 100, 1.7, 0.6)
        wild = costs[0]
        bills[0] = bill(EP_A, bills[0].start, bills[0].gpu_usd + 500 * A40)  # a bill 500 s off
        clean = rc.fit_c(costs, bills, exclude={wild.session_id})
        self.assertEqual(clean.rows, 99)
        self.assertAlmostEqual(clean.c.new_process, 1.7, delta=0.15)
        skewed = rc.fit_c(costs, bills)
        self.assertGreater(skewed.c.new_process, 5.0)
        unpriced = [cost("u", wild.first_pickup_wall, wild.interval[1], priced=False)] + costs[1:]
        fit = rc.fit_c(unpriced, bills)
        self.assertEqual((fit.rows, fit.unpriced_groups, fit.crash_groups), (99, 1, 0))  # v0.4: counted, not skipped

    def test_crash_restart_groups_are_left_out_of_the_fit_and_counted(self):
        costs, bills = planted(random.Random(12), 100, 1.7, 0.6)
        for k in (3, 40):  # each failed boot was billed as its own run: 90 s the model does not predict
            bills[k] = bill(EP_A, bills[k].start, bills[k].gpu_usd + 90 * A40)
            costs[k] = dataclasses.replace(costs[k], crash_jobs=(1,))
        fit = rc.fit_c(costs, bills)
        self.assertEqual((fit.rows, fit.crash_groups), (98, 2))
        self.assertAlmostEqual(fit.c.new_process, 1.7, delta=0.15)
        self.assertAlmostEqual(fit.c.resumed, 0.6, delta=0.15)
        unflagged = rc.fit_c([dataclasses.replace(c, crash_jobs=()) for c in costs], bills)
        self.assertEqual(unflagged.crash_groups, 0)
        self.assertGreater(unflagged.c.resumed + unflagged.c.new_process, 3.0)  # the crash charges leak into c

    def test_needs_definition_b_and_some_rows(self):
        with self.assertRaises(ValueError):
            rc.fit_c([cost("s", T0, T0 + 60.0, start_def="a")], [])
        with self.assertRaises(ValueError):
            rc.cross_fit([cost("s", T0, T0 + 60.0, start_def="a")], [])
        empty = rc.fit_c([], [])
        self.assertEqual((empty.rows, empty.c), (0, cm.StartConstants()))
        self.assertIsNotNone(empty.note)


def run_row(residual, start_def="b", arm="E3"):
    return rc.RunResidual(start_def, "s", EP_A, arm, cm.NEW_PROCESS, None, 100.0 + residual, 100.0, residual,
                          abs(residual) <= 2.0)


def endpoint_row(error_s, start_def="b", arm="E3", *, endpoint=EP_A, in_sample=False, billed_s=100.0, runs=1,
                 settled=True, run_ids=None):
    """An EndpointTotal scored at the v0.5 tolerance when error_s is set (None: not scored): within
    when |error_s| <= max(1% x billed_s, C1_RUN_FLOOR_S x runs)."""
    scored = error_s is not None
    tolerance = max(0.01 * billed_s, constants.C1_RUN_FLOOR_S * runs) if scored else None
    predicted_s = billed_s - (error_s or 0.0)
    return rc.EndpointTotal(
        start_def=start_def, endpoint_id=endpoint, arm=arm, gpu_types=("NVIDIA A40",), sessions=runs,
        excluded_sessions=0 if scored else 1, billed_gpu_usd=billed_s * A40, billed_disk_usd=0.0,
        billed_cpu_usd=0.0, billed_total_usd=billed_s * A40, predicted_usd=predicted_s * A40, billed_s=billed_s,
        predicted_s=predicted_s, error_usd=error_s * A40 if scored else None, error_s=error_s,
        error_frac=error_s / billed_s if scored else None,
        within=abs(error_s) <= tolerance + 1e-9 if scored else None, judged_groups=runs if scored else 0,
        in_sample=in_sample, in_sample_kinds=(cm.RESUMED,) if in_sample else (), judged=scored and not in_sample,
        tolerance_s=tolerance, runs_judged=runs, settled_read=settled,
        run_ids=(f"run-{endpoint[-4:]}",) if run_ids is None else run_ids)


def group_row(session_ids, *, evaluable=True, arm="E3", start_def="b", crash=False, unpriced=False, billed=1.0):
    return rc.GroupResidual(start_def, EP_A, arm, (T0,), tuple(session_ids), billed, 1.0 if evaluable else None,
                            100.0, 100.0 if evaluable else None, 0.0 if evaluable else None,
                            evaluable and not crash and not unpriced, crash_restart=crash, unpriced=unpriced)


class C1VerdictTest(unittest.TestCase):
    """c1_verdict alone: the aggregate test on the judged endpoints and the v0.5 evaluability rule."""

    def test_passes_when_runs_and_endpoints_are_within(self):
        v = rc.c1_verdict("b", [run_row(0.5), run_row(-1.9), run_row(2.0)],
                          [endpoint_row(0.4), endpoint_row(-1.0, endpoint=EP_B)])
        self.assertEqual((v.runs_evaluated, v.runs_within, v.runs_pass), (3, 3, True))
        self.assertEqual((v.endpoints_evaluated, v.endpoints_within, v.aggregate_pass, v.passes), (2, 2, True, True))
        self.assertEqual((v.judged_endpoints, v.judged_within, v.evaluable, v.not_evaluable_reason), (2, 2, True, None))
        self.assertEqual((v.not_evaluable_reasons, v.arms_ran), ([], ("E3",)))
        self.assertAlmostEqual(v.median_residual_s, 0.5)
        self.assertAlmostEqual(v.median_abs_residual_s, 1.9)
        self.assertAlmostEqual(v.max_abs_residual_s, 2.0)
        self.assertAlmostEqual(v.max_abs_error_frac, 0.01)

    def test_a_run_off_by_more_than_2_s_is_reported_but_does_not_fail_c1(self):
        v = rc.c1_verdict("b", [run_row(0.5), run_row(2.5)], [endpoint_row(0.0), endpoint_row(0.0, endpoint=EP_B)])
        self.assertEqual((v.runs_within, v.runs_evaluated, v.max_abs_residual_s), (1, 2, 2.5))
        self.assertEqual((v.runs_pass, v.aggregate_pass, v.passes), (False, True, True))

    def test_an_endpoint_outside_its_tolerance_fails(self):
        v = rc.c1_verdict("b", [run_row(0.5)], [endpoint_row(1.2), endpoint_row(0.0, endpoint=EP_B)])
        self.assertEqual((v.runs_pass, v.aggregate_pass, v.passes, v.judged_within), (True, False, False, 1))
        floored = rc.c1_verdict("b", [], [endpoint_row(1.2, runs=2), endpoint_row(0.0, endpoint=EP_B)])
        self.assertTrue(floored.passes)  # 1.2 s > 1% of 100 s, but within 2 runs x C1_RUN_FLOOR_S [M6]

    def test_passes_is_the_aggregate_test_on_the_judged_endpoints_alone(self):
        runs_cases = {"runs pass": [run_row(0.5)], "runs fail": [run_row(9.0)], "no runs": []}
        aggregate_cases = {True: [0.1, 0.0], False: [5.0, 0.0], None: [None, None]}
        for runs_case, runs in runs_cases.items():
            for aggregate, errors in aggregate_cases.items():
                with self.subTest(runs=runs_case, aggregate=aggregate):
                    totals = [endpoint_row(errors[0]), endpoint_row(errors[1], endpoint=EP_B)]
                    v = rc.c1_verdict("b", runs, totals)
                    self.assertEqual((v.aggregate_pass, v.passes), (aggregate, aggregate))

    def test_missing_parts_are_not_evaluable(self):
        v = rc.c1_verdict("b", [], [endpoint_row(0.1)])
        self.assertEqual((v.runs_pass, v.aggregate_pass, v.evaluable, v.passes), (None, True, False, None))
        self.assertIn("E3 has 1 judged endpoint(s)", v.not_evaluable_reason)
        v = rc.c1_verdict("b", [], [endpoint_row(0.1, arm="E1")])  # v0.5: E1 is never judged in C1
        self.assertEqual((v.aggregate_pass, v.evaluable, v.passes, v.arms_ran), (True, False, None, ()))
        self.assertEqual(v.not_evaluable_reasons, ["no confirmatory arm (E2, E3, E4) ran in scope"])
        v = rc.c1_verdict("b", [run_row(0.1)], [endpoint_row(None), endpoint_row(0.2, endpoint=EP_B)])
        self.assertEqual((v.endpoints_not_evaluable, v.endpoints_total, v.aggregate_pass, v.passes), (1, 2, True, None))
        v = rc.c1_verdict("b", [run_row(3.0)], [])
        self.assertEqual((v.runs_pass, v.aggregate_pass, v.passes), (False, None, None))
        self.assertEqual(v.not_evaluable_reason, "no confirmatory arm (E2, E3, E4) ran in scope")

    def test_in_sample_scores_are_reported_but_not_judged(self):
        totals = [endpoint_row(0.4), endpoint_row(-0.2, endpoint=EP_B), endpoint_row(5.0, endpoint=EP_C, in_sample=True)]
        v = rc.c1_verdict("b", [], totals)
        self.assertEqual((v.endpoints_evaluated, v.endpoints_within, v.aggregate_pass), (3, 2, False))  # descriptive
        self.assertEqual((v.judged_endpoints, v.judged_within, v.in_sample_endpoints), (2, 2, (EP_C,)))
        self.assertEqual((v.evaluable, v.passes), (True, True))  # the in-sample score does not decide (b)
        self.assertEqual((v.by_arm["E3"]["judged"], v.by_arm["E3"]["in_sample"]), (2, 1))
        only_in_sample = rc.c1_verdict("b", [], [endpoint_row(0.0, in_sample=True)])
        self.assertEqual((only_in_sample.judged_endpoints, only_in_sample.evaluable, only_in_sample.passes),
                         (0, False, None))

    def test_evaluable_needs_two_judged_endpoints_in_each_confirmatory_arm_that_ran(self):
        def rows(*specs):  # (arm, error_s, in_sample) per endpoint
            return [endpoint_row(error, arm=arm, endpoint=f"bench-endpoint-{n:04d}", in_sample=in_sample)
                    for n, (arm, error, in_sample) in enumerate(specs)]

        cases = {
            "E1 alone, judged": (rows(("E1", 0.0, False)), None, False, "no confirmatory arm"),
            "E2 with one judged endpoint": (rows(("E2", 0.0, False)), None, False, "E2 has 1"),
            "E2 with two": (rows(("E2", 0.0, False), ("E2", 0.0, False)), None, True, None),
            "E2 with two, E3 with one": (rows(("E2", 0.0, False), ("E2", 0.0, False), ("E3", 0.0, False)), None, False,
                                         "E3 has 1"),
            "E2: one judged, one in-sample": (rows(("E2", 0.0, False), ("E2", 0.0, True)), None, False, "E2 has 1"),
            "E2: one judged, one not scored": (rows(("E2", 0.0, False), ("E2", None, False)), None, False, "E2 has 1"),
            "E4 present but nothing judged there": (rows(("E2", 0.0, False), ("E2", 0.0, False), ("E4", None, False)),
                                                    None, False, "E4 has 0"),
            "E1 in-sample beside E2 and E4": (rows(("E1", 0.0, True), ("E2", 0.0, False), ("E2", 0.0, False),
                                                   ("E4", 0.0, False), ("E4", 0.0, False)), None, True, None),
            "arms compare case-blind": (rows(("e2", 0.0, False)), None, False, "E2 has 1"),
            "E3 ran with no session": (rows(("E2", 0.0, False), ("E2", 0.0, False)), {"E2", "E3"}, False, "E3 has 0"),
            "arms_ran is case-blind and ignores pilot arms": (rows(("E2", 0.0, False), ("E2", 0.0, False)),
                                                              {"e2", "E1", "E0"}, True, None),
            "nothing ran": (rows(("E2", 0.0, False)), set(), False, "no confirmatory arm"),
        }
        for case, (totals, arms, evaluable, why) in cases.items():
            with self.subTest(case=case):
                v = rc.c1_verdict("b", [], totals, arms_ran=arms)
                self.assertEqual(v.evaluable, evaluable)
                self.assertEqual(v.passes, True if evaluable else None)
                if why is None:
                    self.assertEqual((v.not_evaluable_reason, v.not_evaluable_reasons), (None, []))
                else:
                    self.assertIn(why, v.not_evaluable_reason)
        with self.assertRaises(ValueError):  # a bare string would read as the arms 'E' and '2'
            rc.c1_verdict("b", [], rows(("E2", 0.0, False)), arms_ran="E2")

    def test_an_unsettled_endpoint_makes_c1_not_evaluable_and_is_named(self):
        totals = [endpoint_row(0.0), endpoint_row(0.0, endpoint=EP_B, settled=False)]
        v = rc.c1_verdict("b", [], totals)
        self.assertEqual((v.evaluable, v.passes, v.judged_endpoints), (False, None, 2))  # judged, but C1 waits [AD20]
        self.assertEqual(v.not_evaluable_reasons,
                         [f"endpoint {EP_B} belongs to run run-bbbb, whose bill is not settled (PROTOCOL 5.7)"])
        unknown = rc.c1_verdict("b", [], [endpoint_row(0.0), endpoint_row(0.0, endpoint=EP_B, settled=False, run_ids=())])
        self.assertIn(f"endpoint {EP_B} belongs to run unknown", unknown.not_evaluable_reason)
        both = rc.c1_verdict("b", [], [endpoint_row(0.0), endpoint_row(0.0, endpoint=EP_B, arm="E2", settled=False)])
        self.assertEqual(len(both.not_evaluable_reasons), 3)  # E3 has 1, E2 has 1, and the unsettled endpoint

    def test_rows_of_the_other_definition_are_ignored(self):
        v = rc.c1_verdict("a", [run_row(0.1, "b")], [endpoint_row(0.5, "b")], groups=[group_row(["s"])])
        self.assertEqual((v.runs_evaluated, v.endpoints_evaluated, v.groups_total, v.passes), (0, 0, 0, None))

    def test_counts_of_evaluable_groups_endpoints_and_groups_not_judged(self):
        groups = [group_row(["s1"]), group_row(["s2", "s3"]), group_row(["s4"], evaluable=False), group_row([]),
                  group_row(["s5"], arm="E2"), group_row(["s6"], crash=True, billed=0.25),
                  group_row(["s7", "s8"], crash=True, billed=0.5), group_row(["s9"], unpriced=True, billed=0.125)]
        v = rc.c1_verdict("b", [run_row(0.5), run_row(0.25, arm="E2")], [endpoint_row(0.0), endpoint_row(None, arm="E2")],
                          groups=groups)
        self.assertEqual((v.groups_total, v.groups_single_session, v.groups_evaluable), (7, 5, 2))
        self.assertEqual((v.endpoints_total, v.endpoints_evaluated, v.endpoints_not_evaluable), (2, 1, 1))
        self.assertEqual((v.crash_groups, v.crash_sessions, v.crash_billed_usd), (2, 3, 0.75))
        self.assertEqual((v.unpriced_groups, v.unpriced_sessions, v.unpriced_billed_usd), (1, 1, 0.125))
        none = dict.fromkeys(("crash_groups", "crash_sessions", "unpriced_groups", "unpriced_sessions", "in_sample"), 0)
        self.assertEqual(v.by_arm["E3"], {**none, "groups_total": 6, "groups_evaluable": 1, "crash_groups": 2,
                                          "crash_sessions": 3, "crash_billed_usd": 0.75, "unpriced_groups": 1,
                                          "unpriced_sessions": 1, "unpriced_billed_usd": 0.125, "runs_within": 1,
                                          "endpoints_total": 1, "endpoints_evaluated": 1, "endpoints_within": 1,
                                          "judged": 1, "judged_within": 1})
        self.assertEqual(v.by_arm["E2"], {**none, "groups_total": 1, "groups_evaluable": 1, "crash_billed_usd": 0.0,
                                          "unpriced_billed_usd": 0.0, "runs_within": 1, "endpoints_total": 1,
                                          "endpoints_evaluated": 0, "endpoints_within": 0, "judged": 0,
                                          "judged_within": 0})
        self.assertEqual((v.cross_fitted, v.folds, v.folds_with_fallback, v.crash_scores), (False, (), 0, ()))
        self.assertEqual((v.evaluable, v.passes), (False, None))  # E2 has no judged endpoint, E3 one


def synthetic_run(rng, run_id, endpoint, worker, gpu, episodes, start, unbilled_s=12.0):
    """Episodes about 2 h apart. Each starts a new process or resumes the previous one. The
    first delayTime of a new process holds `unbilled_s` that the labeller saw no wait for."""
    events, labels = [], []
    seq, served, proc, proc_start, t = 1, 0, None, None, start
    for k in range(episodes):
        resumed = proc is not None and rng.random() < 0.5
        if not resumed:
            proc, served, proc_start = f"{run_id}-proc-{k}", 0, t - rng.uniform(15.0, 40.0)
        pickup = t
        for j in range(rng.randint(1, 4)):
            exec_s = rng.uniform(5.0, 30.0)
            if j == 0:
                delay = rng.uniform(1.0, 4.0) if resumed else pickup - proc_start + unbilled_s
                name = "RESUMED" if resumed else "COLD_CACHED"
            else:
                delay, name = 0.25, "WARM"
            events.append(done(seq, pickup, exec_s, proc=proc, worker=worker, served=served, delay_s=delay,
                               proc_start=proc_start, run_id=run_id))
            labels.append(label(seq, name))
            seq, served = seq + 1, served + 1
            pickup += exec_s + rng.uniform(0.5, 1.5)
        t += 2 * H + rng.uniform(0.0, 900.0)
    return cm.sessions(events, labels, 5, run_id=run_id, arm="E3", endpoint_id=endpoint, gpus={worker: gpu})


class ReconcileTest(unittest.TestCase):
    def test_end_to_end_recovers_c_and_passes_c1_for_definition_b(self):
        rng = random.Random(20261211)
        sessions = (synthetic_run(rng, "run-a", EP_A, "worker-aaaa", "NVIDIA A40", 30, T0)
                    + synthetic_run(rng, "run-b", EP_B, "worker-bbbb", "NVIDIA L40S", 30, T0 + 1800.0)
                    + synthetic_run(rng, "run-c", EP_C, "worker-cccc", "NVIDIA A40", 30, T0 + 900.0))
        rates = {"run-a": RATES, "run-b": RATES, "run-c": RATES}
        bills = invoice(sessions, rates, (1.7, 0.6), T0 + 200 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates, n_boot=300, seed=1)

        self.assertEqual(report.c_fit.rows, 90)  # every session is alone in its bucket group
        self.assertAlmostEqual(report.c.new_process, 1.7, delta=0.2)
        self.assertAlmostEqual(report.c.resumed, 0.6, delta=0.2)
        vb, va = report.verdict("b"), report.verdict("a")
        self.assertEqual(report.confirmatory, "b")
        self.assertEqual((vb.runs_evaluated, vb.runs_within, vb.endpoints_evaluated), (90, 90, 3))
        self.assertEqual((vb.groups_total, vb.groups_single_session, vb.groups_evaluable, vb.endpoints_total),
                         (90, 90, 90, 3))
        self.assertEqual((vb.folds_with_fallback, vb.judged_endpoints, vb.evaluable, vb.passes), (0, 3, True, True))
        self.assertLess(vb.max_abs_residual_s, 2.0)
        self.assertFalse(va.runs_pass)  # S_a keeps 12 s of delay that is neither billed nor a pre-start time
        self.assertFalse(va.aggregate_pass)
        self.assertEqual(report.selected, "b")

        ols_b = vb.ols
        self.assertEqual((ols_b.start_def, ols_b.n, ols_b.ordered_by), ("b", 90, rc.OLS_POINT_ORDER))
        self.assertAlmostEqual(ols_b.slope, 1.0, delta=0.02)
        self.assertLess(abs(ols_b.intercept), 2.0)
        self.assertLessEqual(ols_b.slope_ci[0], ols_b.slope)
        self.assertGreaterEqual(ols_b.slope_ci[1], ols_b.slope)

        totals_b = {e.endpoint_id: e for e in report.endpoints if e.start_def == "b"}
        self.assertEqual(set(totals_b), {EP_A, EP_B, EP_C})
        self.assertEqual(totals_b[EP_B].gpu_types, ("NVIDIA L40S",))
        for total in totals_b.values():
            self.assertTrue(total.within)
            self.assertEqual((total.runs_judged, total.settled_read), (30, True))
            self.assertEqual(total.billed_disk_usd, DISK * sum(1 for b in bills if b.endpoint_id == total.endpoint_id))
            self.assertAlmostEqual(total.billed_total_usd, total.billed_gpu_usd + total.billed_disk_usd)
        self.assertEqual(len([s for s in report.sessions if s.start_def == "a"]), 90)
        self.assertEqual(report.excluded, ())
        self.assertEqual((vb.selected, va.selected, vb.c, va.c), (True, False, report.c, None))

        # The plain-data shape analysis.py reads: c1 keyed by definition, sessions with start_def.
        data = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        self.assertEqual(sorted(data["c1"]), ["a", "b"])
        self.assertTrue(data["c1"]["b"]["passes"])
        self.assertEqual(data["c1"]["b"]["by_arm"]["E3"]["groups_evaluable"], 90)
        self.assertEqual(len(data["c1"]["b"]["ols"]["slope_ci"]), 2)
        keys = {"start_def", "endpoint_id", "first_pickup_wall", "end_wall", "usd", "billed_s", "start_s", "idle_s",
                "rate_usd_s", "drain_extension_s", "tail_end_wall", "pre_start_s", "started_at_wall", "pull_s"}
        self.assertTrue(all(keys <= set(s) for s in data["sessions"]))
        self.assertEqual((data["confirmatory"], data["arms_ran"]), ("b", ["E3"]))
        self.assertTrue({"influence", "revisions", "price_scale", "cold_pull_scores"} <= set(data))
        self.assertTrue({"not_evaluable_reasons", "arms_ran"} <= set(data["c1"]["b"]))
        self.assertTrue({"tolerance_s", "runs_judged", "settled_read", "run_ids"} <= set(data["endpoints"][0]))

    def test_c1_per_run_needs_a_group_holding_one_session(self):
        # E2: three episodes 60 s apart share one hour bucket; E3: episodes 3,600 s apart do not.
        e2 = episodes_run("run-e2", EP_A, "E2", T0 + 600.0, [0.0, 60.0, 60.0])
        e3 = episodes_run("run-e3", EP_B, "E3", T0 + 600.0, [0.0, 3600.0, 3600.0])
        self.assertEqual((len(e2), len(e3)), (3, 3))
        rates = {"run-e2": RATES, "run-e3": RATES}
        bills = invoice(e2 + e3, rates, 0.0, T0 + 30 * H)

        alone = run(e2, [b for b in bills if b.endpoint_id == EP_A], rates, c=0.0)
        v = alone.verdict("b")
        self.assertEqual((v.groups_total, v.groups_single_session, v.groups_evaluable), (1, 0, 0))
        self.assertEqual((v.runs_evaluated, v.runs_pass), (0, None))  # the per-run half is not evaluable
        self.assertEqual((v.endpoints_total, v.endpoints_evaluated, v.judged_endpoints, v.aggregate_pass),
                         (1, 1, 1, True))  # the aggregate test is
        # But C1 needs two judged endpoints in E2, so one passing endpoint does not decide it.
        self.assertEqual((v.evaluable, v.passes), (False, None))
        self.assertIn("E2 has 1", v.not_evaluable_reason)
        (group,) = [g for g in alone.groups if g.start_def == "b"]
        self.assertEqual((len(group.session_ids), group.evaluable, group.run_id), (3, True, "run-e2"))
        self.assertIn("more than one session", group.note)
        (total,) = [e for e in alone.endpoints if e.start_def == "b"]
        self.assertEqual((total.judged_groups, total.runs_judged, total.tolerance_s), (1, 3, 3.0))  # 3 worker runs
        self.assertIn("C1 (b, confirmatory): the aggregate test judges 1 of 1 endpoint(s) (1 scored); per-run half "
                      "(descriptive) on 0 of 1 bucket group(s)", " ".join(alone.notes))
        self.assertIn("C1 (b): not evaluable (E2 has 1 judged endpoint(s)", " ".join(alone.notes))

        both = run(e2 + e3, bills, rates, c=0.0).verdict("b")
        self.assertEqual((both.groups_total, both.groups_single_session, both.groups_evaluable), (4, 3, 3))
        self.assertEqual((both.runs_evaluated, both.runs_within, both.endpoints_evaluated), (3, 3, 2))
        self.assertEqual((both.aggregate_pass, both.passes), (True, None))  # one judged endpoint each in E2 and E3
        self.assertEqual(both.by_arm["E2"]["groups_evaluable"], 0)
        self.assertEqual(both.by_arm["E2"]["endpoints_evaluated"], 1)
        self.assertEqual(both.by_arm["E3"]["groups_evaluable"], 3)

    def test_two_runs_with_different_rates_are_priced_separately(self):
        old, new = {"NVIDIA A40": A40}, {"NVIDIA A40": 1.39 / 3600}
        first = episodes_run("run-x", EP_A, "E3", T0 + 600.0, [0.0, 3600.0])
        second = episodes_run("run-y", EP_B, "E3", T0 + 900.0, [0.0, 3600.0])
        rates = {"run-x": old, "run-y": new}
        bills = invoice(first + second, rates, 0.0, T0 + 30 * H)
        report = run(first + second, bills, rates, c=0.0)
        self.assertTrue(report.verdict("b").passes)
        self.assertEqual({s.run_id: s.rate_usd_s for s in report.sessions if s.start_def == "b"},
                         {"run-x": A40, "run-y": 1.39 / 3600})
        one_snapshot = run(first + second, bills, old, c=0.0).verdict("b")  # run-y priced at run-x's rate
        self.assertFalse(one_snapshot.aggregate_pass)
        self.assertAlmostEqual(one_snapshot.max_abs_error_frac, 1 - 1.22 / 1.39, places=3)
        self.assertFalse(one_snapshot.runs_pass)

    def test_a_session_across_an_hour_billed_in_the_later_bucket(self):
        session = one_job_session(T0 - 40.0, 125.0)  # span [08:59:00, 09:01:30], 150 s
        report = run([session], [bill(EP_A, T0, 150 * A40, disk=DISK)], RATES, c=0.0)
        rows = [b for b in report.buckets if b.start_def == "b"]
        self.assertEqual([(r.start, r.in_bill) for r in rows], [(T0 - H, False), (T0, True)])
        self.assertEqual([r.predicted_s for r in rows], [60.0, 90.0])
        self.assertAlmostEqual(rows[0].residual_s, -60.0)
        self.assertAlmostEqual(rows[1].residual_s, 60.0)
        self.assertEqual(rows[0].start_iso, "2026-12-10T08:00:00.000Z")
        (run_b,) = [r for r in report.runs if r.start_def == "b"]
        self.assertAlmostEqual(run_b.residual_s, 0.0, places=9)  # recovered from the bucket sum
        for d in ("a", "b"):  # no waits and no unbilled delay here: S_a = S_b
            self.assertEqual((report.verdict(d).aggregate_pass, report.verdict(d).evaluable), (True, False))  # E3 has 1
        (total,) = [e for e in report.endpoints if e.start_def == "b"]
        self.assertEqual((total.billed_disk_usd, total.error_frac, total.within), (DISK, 0.0, True))  # disk not modelled

    def test_a_charge_after_the_session_needs_the_attribution_slack(self):
        self.assertFalse(hasattr(rc, "ATTRIBUTION_SLACK_S") or hasattr(rc, "CLOCK_SLACK_S") or hasattr(rc, "SETTLE_S"))
        self.assertEqual(constants.BILLING_ATTRIBUTION_SLACK_S, 600.0)
        session = one_job_session(T0 - 580.0, 395.0)  # span [08:50, 08:57], 420 s, billed in the 09:00 run
        bills = [bill(EP_A, T0, 420 * A40)]
        self.assertTrue(run([session], bills, RATES, c=0.0).verdict("b").aggregate_pass)  # the default slack
        strict = run([session], bills, RATES, c=0.0, attribution_slack_s=0.0)
        (run_b,) = [r for r in strict.runs if r.start_def == "b"]
        self.assertAlmostEqual(run_b.residual_s, -420.0)
        self.assertFalse(strict.verdict("b").runs_pass)
        # The endpoint's aggregate still matches, and the descriptive per-run half cannot fail C1.
        self.assertEqual(strict.verdict("b").aggregate_pass, True)
        orphan = [g for g in strict.groups if g.start_def == "b" and not g.session_ids]
        self.assertEqual([g.note for g in orphan], ["charges in hours with no session"])

    def test_charges_in_an_hour_without_sessions_fail_the_aggregate(self):
        session = one_job_session(T0 - 40.0, 125.0)
        bills = [bill(EP_A, T0, 150 * A40), bill(EP_A, T0 + 5 * H, 0.01)]
        v = run([session], bills, RATES, c=0.0).verdict("b")
        self.assertEqual((v.runs_pass, v.aggregate_pass), (True, False))
        self.assertAlmostEqual(v.max_abs_error_frac, 0.01 / (150 * A40 + 0.01))

    def test_bills_read_too_soon_exclude_the_session(self):
        session = one_job_session(T0 - 40.0, 125.0)  # the model's span ends at T0 + 90
        early = run([session], [bill(EP_A, T0, 150 * A40, read_wall=T0 + 90 + H)], RATES, c=0.0)
        self.assertEqual([x.start_def for x in early.excluded], ["a", "b"])
        self.assertIn(f"bills need {constants.BILL_SETTLE_S:.0f} s", early.excluded[0].reason)
        v = early.verdict("b")
        self.assertEqual((v.runs_evaluated, v.endpoints_not_evaluable, v.groups_evaluable, v.passes), (0, 1, 0, None))
        late = run([session], [bill(EP_A, T0, 150 * A40, read_wall=T0 + 90 + 2 * H)], RATES, c=0.0)
        self.assertTrue(late.verdict("b").aggregate_pass)

    def test_the_latest_read_of_a_bucket_is_used(self):
        session = one_job_session(T0 - 40.0, 125.0)
        bills = [bill(EP_A, T0, 100 * A40, read_wall=T0 + 3 * H), bill(EP_A, T0, 150 * A40, read_wall=T0 + 24 * H)]
        report = run([session], bills, RATES, c=0.0)
        self.assertTrue(report.verdict("b").aggregate_pass)
        self.assertTrue(any("changed between bill reads" in n for n in report.notes))

    def test_endpoints_without_bills_and_bills_without_sessions(self):
        session = one_job_session(T0 - 40.0, 125.0)
        report = run([session], [bill(EP_B, T0, 0.05)], RATES, c=0.0)
        self.assertEqual({x.reason for x in report.excluded}, {"no bill records for this endpoint"})
        self.assertEqual({e.endpoint_id for e in report.endpoints}, {EP_A})
        self.assertTrue(any("1 endpoint(s) without sessions in scope were ignored" in n for n in report.notes))
        self.assertIsNone(report.verdict("b").passes)

    def test_an_unpriced_session_is_excluded_not_guessed(self):
        session = one_job_session(T0 - 40.0, 125.0, gpus={})
        report = run([session], [bill(EP_A, T0, 150 * A40)], RATES)
        self.assertEqual(len(report.excluded), 2)
        self.assertIn("GPU type was not reported", report.excluded[0].reason)
        self.assertEqual((report.c_fit.rows, report.c_fit.unpriced_groups), (0, 1))
        self.assertIsNone(report.verdict("b").passes)
        # v0.4: the session keeps its timeline, so its bucket group is left out and counted
        v = report.verdict("b")
        self.assertEqual((v.unpriced_groups, v.unpriced_sessions, v.unpriced_billed_usd), (1, 1, 150 * A40))
        self.assertEqual(v.endpoints_not_evaluable, 1)
        self.assertIn("E3 has 0 judged endpoint(s)", v.not_evaluable_reason)
        (total,) = [e for e in report.endpoints if e.start_def == "b"]
        self.assertEqual((total.unpriced_groups, total.judged_groups, total.error_frac, total.within), (1, 0, None, None))
        no_run_rates = run([session], [bill(EP_A, T0, 150 * A40)], {"run-other": RATES}, c=0.0)
        self.assertIn("no rates recorded for run run-r", no_run_rates.excluded[0].reason)

    def test_pipeline_from_events_and_bill_files(self):
        submit = T0 + 600.0 - 35.0
        rates = {"NVIDIA A40": A40}
        events = [
            {"type": "run_start", "run_id": "run-p", "t_wall": submit - 300, "seq": 0, "arm": "E2", "model": "schnell",
             "rates": rates, "rates_sha256": cm.rates_sha256(rates), "settings": {"idle_timeout_s": 5}},
            {"type": "endpoint_created", "run_id": "run-p", "t_wall": submit - 200, "endpoint_id": EP_A,
             "resolved_by": "201"},
            {"type": "endpoint_verified", "run_id": "run-p", "t_wall": submit - 190, "endpoint_id": EP_A, "ok": True,
             "problems": [], "workers": {"min": 0, "max": 1, "idleTimeout": 5}},
            {"type": "submit", "run_id": "run-p", "t_wall": submit, "job_seq": 1, "submit_wall": submit, "role": "start"},
        ]
        for offset, status in ((2.0, None), (7.0, "INITIALIZING"), (12.0, "INITIALIZING"), (17.0, "INITIALIZING"),
                               (22.0, "RUNNING"), (27.0, "RUNNING"), (32.0, "RUNNING")):
            rows = [] if status is None else [{"id": "worker-aaaa", "status": status, "gpuTypeId": "NVIDIA A40"}]
            events.append({"type": "workers", "run_id": "run-p", "t_wall": submit + offset, "http_status": 200,
                           "workers": rows, "phase": "run"})
        events.append(done(1, T0 + 600.0, 14.0, delay_s=35.0, proc_start=T0 + 580.0, run_id="run-p"))
        events.append({"type": "submit", "run_id": "run-p", "t_wall": T0 + 615.0, "job_seq": 2,
                       "submit_wall": T0 + 615.0, "role": "warm"})
        events.append(done(2, T0 + 615.25, 14.0, served=1, delay_s=0.25, proc_start=T0 + 580.0, run_id="run-p"))
        labels = [label(1, "COLD_CACHED", capacity=4.5, initializing=15.0, pre_start=19.5), label(2, "WARM")]
        sessions = cm.sessions_from_events(events, labels)
        self.assertEqual(sessions[0].pre_start_s, 19.5)  # the labeller's mid
        self.assertEqual(sessions[0].drain_extension_s, 0.0)  # no drain poll: no extension

        # Bill as if definition (b) with c = 1.5 s were true:
        # start 20 + 1.5, runs 14 + 14, gap 1.25, idle 5 = 55.75 -> 56 s.
        with tempfile.TemporaryDirectory() as d:
            write_private(d, "read.json", T0 + 30 * H,
                          [record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", 56 * A40)], run_id="run-p")
            bills = rc.load_bills([d])
            reads = rc.load_bills([d], latest_only=False)
        report = run(sessions, bills, cm.rates_from_events(events), c=1.5, reads=reads,
                     deleted_walls={EP_A: T0 + 700.0})
        run_b, run_a = (next(r for r in report.runs if r.start_def == d) for d in ("b", "a"))
        self.assertAlmostEqual(run_b.residual_s, 0.0, places=9)
        vb = report.verdict("b")
        self.assertEqual((vb.aggregate_pass, vb.judged_endpoints), (True, 1))
        self.assertIsNone(vb.passes)  # a lone E2 endpoint does not make C1 evaluable
        # S_a = 35 - 19.5 = 15.5 s, so (a) predicts 15.5 + 28 + 1.25 + 5 = 49.75 -> 50 s: 6 s short.
        self.assertAlmostEqual(run_a.residual_s, 6.0, places=9)
        self.assertFalse(report.verdict("a").runs_pass)
        self.assertEqual({e.arm for e in report.endpoints}, {"E2"})
        (revision,) = report.revisions  # only a 24 h read is stored: no revision to judge
        self.assertEqual((revision.revised, revision.settled_read_wall), (None, T0 + 30 * H))

    def test_hour_buckets_and_unique_sessions_are_required(self):
        session = one_job_session(T0 - 40.0, 125.0)
        with self.assertRaises(ValueError):
            run([session], [bill(EP_A, T0 - 9 * H, 0.05, end=T0 + 15 * H)], RATES, c=0.0)
        twin = one_job_session(T0 + 4 * H, 60.0)
        with self.assertRaises(ValueError):
            run([session, twin], [], RATES, c=0.0)  # both are "run-r#1"


TRUE_C = (2.0, 1.5)  # the hidden (c_new, c_resumed) the synthetic invoices are billed with


def kind_run(rng, run_id, endpoint, kinds, *, worker="worker-aaaa", gpu="NVIDIA A40", arm="E3", first_label=None):
    """Sessions about 4 h apart, so each is alone in its bucket group, in the order of `kinds`:
    'new' starts a new process (in-worker start 15-40 s), 'resumed' resumes the previous one.
    Each serves 1-3 jobs of 5-30 s. first_label(k, seq) may return the label of session k's
    first job (None keeps COLD_CACHED or RESUMED)."""
    assert kinds[0] == "new", "a run starts with a new process"
    events, labels = [], []
    seq, served, proc, proc_start, t = 1, 0, None, None, T0
    for k, kind in enumerate(kinds):
        resumed = kind == "resumed"
        if not resumed:
            proc, served, proc_start = f"{run_id}-proc-{k}", 0, t - rng.uniform(15.0, 40.0)
        pickup = t
        for j in range(rng.randint(1, 3)):
            exec_s = rng.uniform(5.0, 30.0)
            if j == 0:
                delay = rng.uniform(1.0, 4.0) if resumed else pickup - proc_start + 12.0
                lab = (first_label(k, seq) if first_label else None) or label(seq, "RESUMED" if resumed else "COLD_CACHED")
            else:
                delay, lab = 0.25, label(seq, "WARM")
            events.append(done(seq, pickup, exec_s, proc=proc, worker=worker, served=served, delay_s=delay,
                               proc_start=proc_start, run_id=run_id))
            labels.append(lab)
            seq, served = seq + 1, served + 1
            pickup += exec_s + rng.uniform(0.5, 1.5)
        t += 4 * H + rng.uniform(0.0, 900.0)
    return cm.sessions(events, labels, 5, run_id=run_id, arm=arm, endpoint_id=endpoint, gpus={worker: gpu})


def endpoint_set(rng, plan, *, arms=None, gpus=None, first_labels=None):
    """{endpoint: kinds} -> (sessions, rates_by_run), one run per endpoint. arms and gpus map an
    endpoint to its arm (default E3) and GPU type (default A40); first_labels to a first_label."""
    sessions, rates = [], {}
    for n, (endpoint, kinds) in enumerate(plan.items()):
        run_id = f"run-{endpoint[-4:]}"
        sessions += kind_run(rng, run_id, endpoint, kinds, worker=f"worker-{n}", arm=(arms or {}).get(endpoint, "E3"),
                             gpu=(gpus or {}).get(endpoint, "NVIDIA A40"),
                             first_label=(first_labels or {}).get(endpoint))
        rates[run_id] = RATES
    return sessions, rates


def by_endpoint(rows, start_def="b"):
    return {r.endpoint_id: r for r in rows if r.start_def == start_def}


class CrossFitTest(unittest.TestCase):
    """C1 (b) cross-fitted (PROTOCOL 3.7): each endpoint predicted with c fitted on the others."""

    def test_four_endpoints_recover_the_constants_in_every_fold(self):
        rng = random.Random(41)
        both = ["new", "resumed"] * 12
        sessions, rates = endpoint_set(rng, {EP_A: both, EP_B: both, EP_C: both, EP_D: both})
        bills = invoice(sessions, rates, TRUE_C, T0 + 300 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates, n_boot=200)

        vb = report.verdict("b")
        self.assertTrue(vb.cross_fitted)
        self.assertEqual([f.endpoint_id for f in vb.folds], [EP_A, EP_B, EP_C, EP_D])
        self.assertEqual(report.folds, vb.folds)
        for fold in vb.folds:
            with self.subTest(endpoint=fold.endpoint_id):
                self.assertEqual((fold.fit.rows, fold.fallback, fold.arm), (72, (), "E3"))  # the 3 other endpoints
                self.assertEqual(fold.n_sessions, {cm.NEW_PROCESS: 36, cm.RESUMED: 36})  # >= 5 of each kind
                self.assertEqual(fold.n_endpoints, {cm.NEW_PROCESS: 3, cm.RESUMED: 3})  # from >= 2 endpoints [M6]
                self.assertEqual((fold.fallback_from, fold.gpu_types), ({}, ("NVIDIA A40",)))
                self.assertAlmostEqual(fold.c.new_process, TRUE_C[0], delta=0.25)
                self.assertAlmostEqual(fold.c.resumed, TRUE_C[1], delta=0.25)
                self.assertEqual(fold.c, fold.fit.c)
        self.assertEqual(len({f.c for f in vb.folds}), 4)  # each fold has its own constants
        self.assertEqual(report.c_fit.rows, 96)  # the pooled, in-sample fit: descriptive
        self.assertAlmostEqual(report.c.new_process, TRUE_C[0], delta=0.2)
        self.assertEqual(vb.c, report.c)
        # Each endpoint's sessions are priced with its own fold's constants.
        for sc in (s for s in report.sessions if s.start_def == "b"):
            fold = next(f for f in vb.folds if f.endpoint_id == sc.endpoint_id)
            self.assertEqual(sc.c_s, fold.c.for_kind(sc.start_kind))
        self.assertEqual((vb.aggregate_pass, vb.passes, vb.endpoints_evaluated, vb.folds_with_fallback), (True, True, 4, 0))
        self.assertEqual((vb.judged_endpoints, vb.in_sample_endpoints, vb.evaluable, vb.basis),
                         (4, (), True, rc.BASIS_CROSS_FITTED))
        self.assertLess(vb.max_abs_error_frac, 0.002)
        # One GPU type: the within-GPU folds are the same folds (a descriptive check, PROTOCOL 7).
        within = report.c1_within_gpu
        self.assertEqual((within.basis, within.c, within.passes), (rc.BASIS_WITHIN_GPU, None, True))
        self.assertEqual([f.c for f in within.folds], [f.c for f in vb.folds])
        self.assertEqual(within.max_abs_error_frac, vb.max_abs_error_frac)
        self.assertTrue(report.c1_in_sample.passes)
        self.assertFalse(report.c1_in_sample.cross_fitted)
        self.assertEqual(len(report.endpoints_in_sample), 4)
        self.assertEqual(report.selected, "b")
        self.assertTrue(any("is cross-fitted" in n for n in report.notes))
        data = json.loads(json.dumps(report.to_dict(), allow_nan=False))  # what driver.write_reconcile stores
        self.assertEqual(len(data["c1"]["b"]["folds"]), 4)
        self.assertEqual(set(data["c1"]["b"]["folds"][0]), {"endpoint_id", "arm", "c", "fit", "fallback", "n_sessions",
                                                           "fallback_from", "gpu_types", "n_endpoints"})
        self.assertEqual(data["c1"]["b"]["folds"][0]["n_sessions"], {"new_process": 36, "resumed": 36})
        self.assertEqual((data["scope"], data["c1_within_gpu"]["passes"]), ("all", True))
        self.assertTrue(data["c1_in_sample"]["passes"])
        self.assertEqual(len(data["endpoints_in_sample"]), 4)

    def test_unmodelled_billing_fails_out_of_sample_although_the_in_sample_fit_absorbs_it(self):
        """D's resumed sessions bill 6 s each that the model does not explain. Fitted with D's
        own bills, c_resumed swallows it and D looks within its tolerance; cross-fitted, D fails.
        (A, B and C hold 2 resumed sessions each, so D's fold rests on 6 from 3 endpoints.)"""
        rng = random.Random(42)
        others = ["new"] * 24 + ["resumed"] * 2
        plan = {EP_A: others, EP_B: others, EP_C: others, EP_D: ["new", "new"] + ["resumed"] * 80}
        sessions, rates = endpoint_set(rng, plan)
        extra = {s.session_id: 6.0 for s in sessions if s.endpoint_id == EP_D and s.start_kind == cm.RESUMED}
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3, extra=extra)
        report = run(sessions, bills, rates, n_boot=200)

        self.assertGreater(report.c.resumed, 6.0)  # the pooled fit absorbed D's extra billing
        in_sample = by_endpoint(report.endpoints_in_sample)
        self.assertTrue(in_sample[EP_D].within)
        self.assertTrue(report.c1_in_sample.passes is not True or in_sample[EP_D].within)

        fold_d = next(f for f in report.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_sessions[cm.RESUMED], fold_d.n_endpoints[cm.RESUMED], fold_d.fallback), (6, 3, ()))
        self.assertAlmostEqual(fold_d.c.resumed, TRUE_C[1], delta=0.5)  # fitted on A, B and C only
        crossed = by_endpoint(report.endpoints)
        self.assertFalse(crossed[EP_D].within)
        self.assertTrue(crossed[EP_D].judged)  # out of sample, so judged
        self.assertGreater(crossed[EP_D].error_frac, 0.08)  # 480 s missing of about 4,400 s billed
        self.assertGreater(abs(crossed[EP_D].error_s), crossed[EP_D].tolerance_s)
        vb = report.verdict("b")
        self.assertEqual((vb.passes, vb.judged_endpoints, vb.evaluable), (False, 4, True))

    def test_a_fold_without_resumed_sessions_falls_back_and_is_marked(self):
        rng = random.Random(43)
        plan = {EP_A: ["new"] * 12, EP_B: ["new"] * 12, EP_C: ["new"] * 12, EP_D: ["new", "resumed"] * 6}
        sessions, rates = endpoint_set(rng, plan)
        bills = invoice(sessions, rates, TRUE_C, T0 + 300 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates, n_boot=200)

        folds = {f.endpoint_id: f for f in report.folds}
        marked = folds[EP_D]
        self.assertEqual(marked.fallback, (cm.RESUMED,))
        self.assertFalse(marked.fit.identified_resumed)  # A, B and C hold no resumed session
        self.assertEqual(marked.c.resumed, report.c.resumed)  # the pooled constant, fitted on D's own bills
        self.assertEqual(marked.c.new_process, marked.fit.c.new_process)  # still out of sample
        self.assertAlmostEqual(marked.c.resumed, TRUE_C[1], delta=0.3)
        for endpoint in (EP_A, EP_B, EP_C):  # their folds include D's resumed sessions...
            self.assertTrue(folds[endpoint].fit.identified_resumed)
            self.assertEqual(folds[endpoint].fallback, (cm.RESUMED,))  # ...but from one endpoint only [M6]
        vb = report.verdict("b")
        self.assertEqual((vb.folds_with_fallback, vb.passes), (4, True))
        self.assertTrue(any("4 fold(s) took a constant from the pooled fit" in n for n in report.notes))
        # D's own sessions include the marked kind, so D is scored in-sample and not judged; A, B and C
        # have no resumed session, so their mark changes nothing.
        self.assertEqual((marked.n_sessions, marked.n_endpoints, marked.fallback_from),
                         ({cm.NEW_PROCESS: 36, cm.RESUMED: 0}, {cm.NEW_PROCESS: 3, cm.RESUMED: 0},
                          {cm.RESUMED: rc.POOLED}))
        total_d = by_endpoint(report.endpoints)[EP_D]
        self.assertEqual((total_d.in_sample, total_d.in_sample_kinds, total_d.judged), (True, (cm.RESUMED,), False))
        self.assertIsNotNone(total_d.error_frac)  # still scored and reported
        self.assertEqual((vb.judged_endpoints, vb.in_sample_endpoints, vb.evaluable), (3, (EP_D,), True))
        self.assertTrue(any("1 endpoint(s) with sessions of a marked kind are scored in-sample" in n
                            for n in report.notes))

    def test_a_single_endpoint_falls_back_on_both_constants(self):
        rng = random.Random(44)
        sessions, rates = endpoint_set(rng, {EP_A: ["new", "resumed"] * 8})
        bills = invoice(sessions, rates, TRUE_C, T0 + 200 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates, n_boot=200)
        (fold,) = report.folds
        self.assertEqual((fold.fallback, fold.fit.rows), ((cm.NEW_PROCESS, cm.RESUMED), 0))
        self.assertEqual((fold.n_sessions, fold.n_endpoints), ({cm.NEW_PROCESS: 0, cm.RESUMED: 0},) * 2)
        self.assertEqual(fold.c, report.c)  # an in-sample score, and the mark says so
        self.assertEqual(report.verdict("b").folds_with_fallback, 1)
        self.assertEqual(by_endpoint(report.endpoints)[EP_A].error_frac,
                         by_endpoint(report.endpoints_in_sample)[EP_A].error_frac)
        # So the lone endpoint is not judged for (b), and C1 (b) is not evaluable.
        vb = report.verdict("b")
        self.assertEqual((vb.judged_endpoints, vb.in_sample_endpoints, vb.evaluable, vb.passes), (0, (EP_A,), False, None))
        self.assertEqual(vb.aggregate_pass, True)  # the in-sample score itself is within (descriptive)

    def test_a_start_kind_no_endpoint_has_is_not_a_fallback(self):
        rng = random.Random(45)
        sessions, rates = endpoint_set(rng, {EP_A: ["new"] * 10, EP_B: ["new"] * 10, EP_C: ["new"] * 10})
        bills = invoice(sessions, rates, TRUE_C, T0 + 200 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates, n_boot=200)
        self.assertEqual([f.fallback for f in report.folds], [(), (), ()])  # E2 and E4 have no resumes at all
        self.assertEqual({f.c.resumed for f in report.folds}, {0.0})
        self.assertEqual(report.verdict("b").folds_with_fallback, 0)
        self.assertFalse(any("took a constant from the pooled fit" in n for n in report.notes))

    def test_cross_fit_on_session_costs(self):
        rng = random.Random(46)
        costs, bills = [], []
        for endpoint in (EP_A, EP_B, EP_C):
            part_costs, part_bills = planted(rng, 40, 1.7, 0.6)
            costs += [dataclasses.replace(c, session_id=f"{endpoint}-{c.session_id}", endpoint_id=endpoint,
                                          run_id=f"run-{endpoint[-4:]}") for c in part_costs]
            bills += [dataclasses.replace(b, endpoint_id=endpoint) for b in part_bills]
        xfit = rc.cross_fit(costs, bills)
        self.assertEqual((xfit.pooled.rows, [f.fit.rows for f in xfit.folds]), (120, [80, 80, 80]))
        self.assertEqual(xfit.pooled, rc.fit_c(costs, bills))
        for fold in xfit.folds:
            self.assertAlmostEqual(fold.c.new_process, 1.7, delta=0.2)
            self.assertAlmostEqual(fold.c.resumed, 0.6, delta=0.2)
        self.assertEqual(xfit.constants_for(EP_B), next(f.c for f in xfit.folds if f.endpoint_id == EP_B))
        self.assertEqual(xfit.constants_for(None), xfit.pooled.c)  # no fold: the pooled constants
        # [AD95] Without run_meta the folds follow each endpoint's earliest first pickup, never its id...
        first = {e: min(c.first_pickup_wall for c in costs if c.endpoint_id == e) for e in (EP_A, EP_B, EP_C)}
        self.assertEqual([f.endpoint_id for f in xfit.folds], sorted(first, key=first.get))
        self.assertNotEqual(sorted(first, key=first.get), [EP_A, EP_B, EP_C])  # so this case tests something
        # ...and with run_meta, the runs' (arm, model, start_wall).
        meta = {f"run-{e[-4:]}": {"arm": "E3", "model": "schnell", "start_wall": T0 - k}
                for k, e in enumerate((EP_A, EP_B, EP_C))}
        self.assertEqual([f.endpoint_id for f in rc.cross_fit(costs, bills, run_meta=meta).folds], [EP_C, EP_B, EP_A])
        with self.assertRaises(ValueError):
            rc.cross_fit(costs, bills, run_meta=["run-aaaa"])

    def test_a_given_c_is_used_for_every_endpoint_without_folds(self):
        rng = random.Random(47)
        sessions, rates = endpoint_set(rng, {EP_A: ["new", "resumed"] * 4, EP_B: ["new", "resumed"] * 4})
        bills = invoice(sessions, rates, TRUE_C, T0 + 200 * H)
        report = run(sessions, bills, rates, c=TRUE_C, n_boot=200)
        vb = report.verdict("b")
        self.assertEqual((vb.cross_fitted, report.folds, report.c, report.c_fit), (False, (), cm.StartConstants(*TRUE_C), None))
        self.assertEqual((report.c1_in_sample, report.endpoints_in_sample, report.c1_within_gpu), (None, (), None))
        self.assertTrue(vb.passes)
        self.assertEqual((vb.judged_endpoints, vb.basis), (2, rc.BASIS_GIVEN))  # no fold, so nothing is in-sample
        self.assertFalse(any("cross-fitted" in n for n in report.notes))


def crash_label(seq, *, label_name="UNHEALTHY_RESTART", unhealthy=0.0):
    return label(seq, label_name, unhealthy=unhealthy)


class CrashRestartTest(unittest.TestCase):
    """PROTOCOL 3.7: bucket groups holding a crash restart are left out of C1 and of the fit."""

    def setUp(self):
        rng = random.Random(51)

        def first_label(k, seq):
            if k == 2:  # labelled UNHEALTHY_RESTART
                return crash_label(seq)
            if k == 5:  # COLD_PULL wins the label, but the serving worker was polled UNHEALTHY before pickup
                return crash_label(seq, label_name="COLD_PULL", unhealthy=12.0)
            return None

        self.sessions = (kind_run(rng, "run-a", EP_A, ["new"] * 8, first_label=first_label)
                         + kind_run(rng, "run-b", EP_B, ["new"] * 8, worker="worker-bbbb")
                         + kind_run(rng, "run-c", EP_C, ["new"] * 8, worker="worker-cccc"))
        self.rates = {"run-a": RATES, "run-b": RATES, "run-c": RATES}
        self.crashed = {"run-a#3": 45.0, "run-a#6": 30.0}  # failed boots billed as their own runs
        self.bills = invoice(self.sessions, self.rates, TRUE_C, T0 + 100 * H, rng=rng, noise_s=0.3, extra=self.crashed)

    def test_crash_sessions_carry_their_jobs(self):
        flagged = {s.session_id: s.crash_jobs for s in self.sessions if s.crash_restart}
        self.assertEqual(set(flagged), set(self.crashed))
        self.assertTrue(all(len(jobs) == 1 for jobs in flagged.values()))  # each session's first job

    def test_crash_groups_are_excluded_from_both_halves_and_the_fit_and_reported(self):
        report = run(self.sessions, self.bills, self.rates, n_boot=200)
        self.assertEqual((report.c_fit.rows, report.c_fit.crash_groups), (22, 2))
        self.assertAlmostEqual(report.c.new_process, TRUE_C[0], delta=0.3)  # the crash charges did not leak into c
        for start_def in ("a", "b"):
            with self.subTest(start_def=start_def):
                groups = [g for g in report.groups if g.start_def == start_def and g.crash_restart]
                self.assertEqual(sorted(s for g in groups for s in g.session_ids), sorted(self.crashed))
                self.assertTrue(all(not g.evaluable and "crash restart" in g.note for g in groups))
                v = report.verdict(start_def)
                self.assertEqual((v.crash_groups, v.crash_sessions), (2, 2))
                self.assertAlmostEqual(v.crash_billed_usd, math.fsum(g.billed_usd for g in groups))
                self.assertEqual(v.by_arm["E3"]["crash_groups"], 2)
                self.assertEqual(v.groups_evaluable, 22)
                self.assertFalse({r.session_id for r in report.runs if r.start_def == start_def} & set(self.crashed))
                reasons = {x.session_id: x.reason for x in report.excluded if x.start_def == start_def}
                self.assertEqual(set(reasons), set(self.crashed))
                self.assertTrue(all("crash restart" in why for why in reasons.values()))
                self.assertTrue(any(b.crash_restart for b in report.buckets if b.start_def == start_def))
        total = by_endpoint(report.endpoints)[EP_A]
        self.assertEqual((total.crash_groups, total.crash_sessions, total.sessions, total.runs_judged), (2, 2, 8, 6))
        self.assertAlmostEqual(total.crash_billed_usd, report.verdict("b").crash_billed_usd)
        self.assertAlmostEqual(total.billed_gpu_usd, math.fsum(b.gpu_usd for b in self.bills if b.endpoint_id == EP_A))
        self.assertAlmostEqual(total.error_usd, total.billed_gpu_usd - total.crash_billed_usd - total.predicted_usd)
        self.assertTrue(total.within)
        self.assertTrue(report.verdict("b").passes)
        crash_rows = [g for g in report.groups if g.start_def == "b" and g.crash_restart]
        self.assertEqual(sorted(round(g.residual_s) for g in crash_rows), [30, 45])  # described, not scored
        self.assertTrue(any("2 bucket group(s) with a crash restart" in n for n in report.notes))
        self.assertEqual((report.verdict("b").unpriced_groups, total.unpriced_groups, total.judged_groups), (0, 0, 6))

    def test_crash_groups_are_scored_descriptively_with_the_fold_constants(self):
        report = run(self.sessions, self.bills, self.rates, n_boot=200)
        fold_a = next(f for f in report.folds if f.endpoint_id == EP_A)
        for start_def in ("a", "b"):
            with self.subTest(start_def=start_def):
                rows = {g.bucket_starts: g for g in report.groups if g.start_def == start_def and g.crash_restart}
                scores = report.verdict(start_def).crash_scores
                self.assertEqual(len(scores), 2)
                for score in scores:
                    group = rows[score.bucket_starts]
                    self.assertEqual((score.endpoint_id, score.arm, score.note), (EP_A, "E3", None))  # nothing partial
                    self.assertEqual(score.billed_usd, group.billed_usd)
                    self.assertAlmostEqual(score.predicted_usd, group.predicted_usd)
                    self.assertAlmostEqual(score.error_frac, (score.billed_usd - score.predicted_usd) / score.billed_usd)
        crashed = {sc.session_id: sc for sc in report.sessions if sc.start_def == "b" and sc.crash_restart}
        self.assertTrue(all(sc.c_s == fold_a.c.new_process for sc in crashed.values()))  # the fold's constant
        missing = sorted(round(s.error_frac * s.billed_usd / A40) for s in report.verdict("b").crash_scores)
        self.assertEqual(missing, [30, 45])  # the failed boots' unpredicted seconds
        data = report.to_dict()["c1"]["b"]["crash_scores"]
        self.assertEqual(set(data[0]), {"endpoint_id", "arm", "bucket_starts", "predicted_usd", "billed_usd",
                                        "error_frac", "note"})

    def test_a_crash_group_holding_an_unpriced_session_is_a_crash_group_scored_in_part(self):
        """A crash restart and, 2 minutes later, a same-process job whose scale-down no poll saw
        (UNLABELLED): one bucket group, counted once, as a crash group. Its prediction covers only
        the priced session, and its crash score says so."""
        pickup = T0 + 600.0
        events = [done(1, pickup, 20.0, proc="proc-x", delay_s=40.0, proc_start=pickup - 25.0, run_id="run-c"),
                  done(2, pickup + 140.0, 20.0, proc="proc-x", served=1, delay_s=1.0, proc_start=pickup - 25.0,
                       run_id="run-c")]
        second = label(2, "UNLABELLED")
        second["evidence"]["reason"] = constants.SCALE_DOWN_UNOBSERVED
        labels = [crash_label(1, label_name="COLD_PULL", unhealthy=12.0), second]
        sessions = cm.sessions(events, labels, 5, run_id="run-c", arm="E3", endpoint_id=EP_C,
                               gpus={"worker-aaaa": "NVIDIA A40"})
        self.assertEqual([(s.crash_restart, s.unpriced_start is not None) for s in sessions], [(True, False), (False, True)])
        bills = invoice(sessions, {"run-c": RATES}, TRUE_C, T0 + 30 * H, extra={"run-c#2": 60.0})
        report = run(sessions, bills, {"run-c": RATES}, c=TRUE_C, n_boot=50)
        v = report.verdict("b")
        self.assertEqual((v.crash_groups, v.crash_sessions, v.unpriced_groups), (1, 2, 0))  # crash takes precedence
        (group,) = [g for g in report.groups if g.start_def == "b" and g.session_ids]
        self.assertEqual((group.crash_restart, group.unpriced, group.predicted_usd), (True, False, None))
        (score,) = v.crash_scores
        priced = next(sc for sc in report.sessions if sc.start_def == "b" and sc.session_id == "run-c#1")
        self.assertAlmostEqual(score.predicted_usd, priced.usd)
        self.assertEqual(score.billed_usd, group.billed_usd)
        self.assertIn("partial: the prediction covers 1 of 2 session(s)", score.note)
        reasons = {x.session_id: x.reason for x in report.excluded if x.start_def == "b"}
        self.assertEqual(set(reasons), {"run-c#1", "run-c#2"})
        self.assertTrue(all("crash restart" in why for why in reasons.values()))

    def test_without_the_crash_evidence_the_same_bills_fail(self):
        def relabelled(session):
            return dataclasses.replace(session, crash_jobs=())

        report = run([relabelled(s) for s in self.sessions], self.bills, self.rates, n_boot=200)
        self.assertEqual(report.verdict("b").crash_groups, 0)
        self.assertFalse(by_endpoint(report.endpoints)[EP_A].within)  # 75 s billed that no session explains
        self.assertFalse(report.verdict("b").passes)


class UnhealthyPollGroupTest(unittest.TestCase):
    """[AD142] PROTOCOL 3.7: a bucket group is a crash group, left out of C1 and of the fit, when a
    usable poll inside its hour buckets, or between its sessions' first submit and tail end (drain
    polls included), lists one of its sessions' serving workers UNHEALTHY, wherever the labels' own
    windows end. The crash's run is billed apart, so judging the group would score it as model error."""

    def setUp(self):
        rng = random.Random(53)
        self.sessions = (kind_run(rng, "run-a", EP_A, ["new"] * 8)
                         + kind_run(rng, "run-b", EP_B, ["new"] * 8, worker="worker-bbbb")
                         + kind_run(rng, "run-c", EP_C, ["new"] * 8, worker="worker-cccc"))
        self.rates = {"run-a": RATES, "run-b": RATES, "run-c": RATES}
        self.crashed = {"run-a#2": 20.0, "run-a#8": 20.0}  # each crash's own run, billed apart
        self.bills = invoice(self.sessions, self.rates, TRUE_C, T0 + 100 * H, rng=rng, noise_s=0.3, extra=self.crashed)

    def marked(self, walls):
        return [dataclasses.replace(s, unhealthy_walls=walls[s.session_id]) if s.session_id in walls else s
                for s in self.sessions]

    def test_an_unhealthy_poll_in_a_gap_and_in_the_drain_makes_crash_groups(self):
        by_id = {s.session_id: s for s in self.sessions}
        gap = by_id["run-a#2"].jobs[-1].end_wall + 30.0  # after its idle tail, inside its hour bucket
        drain = by_id["run-a#8"].jobs[-1].end_wall + 20.0  # the teardown drain after the endpoint's last session
        self.assertTrue(all(not s.crash_restart for s in self.sessions))  # no label shows a crash
        plain = run(self.sessions, self.bills, self.rates, n_boot=50)
        self.assertEqual(plain.verdict("b").crash_groups, 0)
        self.assertFalse(by_endpoint(plain.endpoints)[EP_A].within)  # the crash runs scored as model error
        report = run(self.marked({"run-a#2": (gap,), "run-a#8": (drain,)}), self.bills, self.rates, n_boot=50)
        for start_def in ("a", "b"):
            with self.subTest(start_def=start_def):
                groups = [g for g in report.groups if g.start_def == start_def and g.crash_restart]
                self.assertEqual(sorted(s for g in groups for s in g.session_ids), ["run-a#2", "run-a#8"])
                self.assertTrue(any(b.crash_restart for b in report.buckets if b.start_def == start_def))
        self.assertEqual((report.c_fit.crash_groups, report.verdict("b").crash_groups), (2, 2))
        total = by_endpoint(report.endpoints)[EP_A]
        self.assertEqual((total.crash_groups, total.runs_judged, total.within), (2, 6, True))
        self.assertTrue(report.verdict("b").passes)

    def test_a_poll_outside_the_groups_hours_and_window_marks_nothing(self):
        by_id = {s.session_id: s for s in self.sessions}
        late = by_id["run-a#2"].jobs[-1].end_wall + 2 * H  # in an hour no session of the group touches
        early = by_id["run-a#2"].jobs[0].pickup_wall - 2 * H
        report = run(self.marked({"run-a#2": (early, late)}), self.bills, self.rates, n_boot=50)
        self.assertEqual(report.verdict("b").crash_groups, 0)
        inside = by_id["run-a#2"].jobs[0].pickup_wall - 60.0  # before the billed start, after the first submit
        first = dataclasses.replace(by_id["run-a#2"], unhealthy_walls=(inside,), first_submit_wall=inside - 30.0)
        sessions = [first if s.session_id == "run-a#2" else s for s in self.sessions]
        self.assertEqual(run(sessions, self.bills, self.rates, n_boot=50).verdict("b").crash_groups, 1)


def unlabelled_label(seq, reason=constants.SCALE_DOWN_UNOBSERVED):
    """An UNLABELLED JobLabel as the labeller writes it: the reason in evidence['reason']."""
    lab = label(seq, "UNLABELLED")
    lab["evidence"]["reason"] = reason
    return lab


class UnpricedGroupTest(unittest.TestCase):
    """PROTOCOL 3.7 (v0.4): a bucket group holding a session the model cannot price is left out of
    both halves of C1 and of the fit: only that group, not its endpoint."""

    UNPRICED = "run-aaaa#2"

    def make(self, seed=61):
        """Two E3 endpoints with three sessions about 4 h apart (three bucket groups each). On EP_A
        the second session resumes the first's process after a gap whose scale-down no poll saw."""
        rng = random.Random(seed)
        plan = {EP_A: ["new", "resumed", "new"], EP_B: ["new", "resumed", "new"]}
        sessions, rates = endpoint_set(rng, plan, first_labels={EP_A: lambda k, seq: unlabelled_label(seq) if k == 1 else None})
        # RunPod billed that worker run as if it had kept running through the gap: 600 s.
        return sessions, rates, invoice(sessions, rates, TRUE_C, T0 + 100 * H, extra={self.UNPRICED: 600.0})

    def test_an_unlabelled_start_leaves_out_only_its_group(self):
        sessions, rates, bills = self.make()
        report = run(sessions, bills, rates, c=TRUE_C, n_boot=200)
        for start_def in ("a", "b"):
            with self.subTest(start_def=start_def):
                groups = [g for g in report.groups if g.start_def == start_def and g.endpoint_id == EP_A and g.session_ids]
                self.assertEqual(len(groups), 3)
                (left,) = [g for g in groups if not g.judged]
                self.assertEqual((left.session_ids, left.unpriced, left.crash_restart, left.evaluable),
                                 ((self.UNPRICED,), True, False, False))
                self.assertIn("cannot price", left.note)
                self.assertIsNone(left.predicted_usd)
                self.assertAlmostEqual(left.billed_usd, 600 * A40)
                total = by_endpoint(report.endpoints, start_def)[EP_A]
                self.assertEqual((total.unpriced_groups, total.unpriced_sessions, total.judged_groups), (1, 1, 2))
                self.assertEqual((total.excluded_sessions, total.crash_groups, total.judged, total.runs_judged),
                                 (0, 0, True, 2))
                self.assertAlmostEqual(total.unpriced_billed_usd, left.billed_usd)
                # The endpoint is judged on its other two groups: billed and predicted both drop the third.
                kept = [g for g in groups if g.judged]
                others = [sc for sc in report.sessions
                          if sc.start_def == start_def and sc.endpoint_id == EP_A and sc.session_id != self.UNPRICED]
                self.assertAlmostEqual(total.predicted_usd, math.fsum(sc.usd for sc in others))
                self.assertAlmostEqual(total.billed_gpu_usd - total.unpriced_billed_usd, math.fsum(g.billed_usd for g in kept))
                self.assertAlmostEqual(total.error_usd, math.fsum(g.billed_usd for g in kept) - total.predicted_usd)
                reasons = {x.session_id: x.reason for x in report.excluded if x.start_def == start_def}
                self.assertEqual(set(reasons), {self.UNPRICED})
                self.assertIn("UNLABELLED (scale_down_unobserved)", reasons[self.UNPRICED])
                v = report.verdict(start_def)
                self.assertEqual((v.unpriced_groups, v.unpriced_sessions, v.crash_groups, v.judged_endpoints), (1, 1, 0, 2))
                self.assertAlmostEqual(v.unpriced_billed_usd, left.billed_usd)
                self.assertEqual(v.by_arm["E3"]["unpriced_groups"], 1)
                touched = [b for b in report.buckets if b.start_def == start_def and b.unpriced]
                self.assertTrue(touched and not any(b.complete for b in touched))
        vb = report.verdict("b")
        self.assertEqual((vb.evaluable, vb.passes), (True, True))
        self.assertLess(abs(by_endpoint(report.endpoints)[EP_A].error_frac), 0.001)  # the 600 s went with its group
        self.assertTrue(any("1 session(s) start with an UNLABELLED job" in n for n in report.notes))
        self.assertTrue(any("1 bucket group(s) holding a session the model cannot price" in n for n in report.notes))

    def test_priced_as_a_resumed_start_the_same_bills_fail(self):
        sessions, rates, bills = self.make()
        relabelled = [dataclasses.replace(s, unpriced_start=None, start_label="RESUMED")
                      if s.session_id == self.UNPRICED else s for s in sessions]
        report = run(relabelled, bills, rates, c=TRUE_C, n_boot=200)
        total = by_endpoint(report.endpoints)[EP_A]
        self.assertEqual((total.unpriced_groups, total.judged_groups), (0, 3))
        self.assertFalse(total.within)  # 600 s billed where the model predicts a short resumed run
        self.assertFalse(report.verdict("b").passes)

    def test_the_fit_leaves_out_unpriced_groups_and_counts_them(self):
        sessions, rates, bills = self.make()
        report = run(sessions, bills, rates, n_boot=200)
        self.assertEqual((report.c_fit.rows, report.c_fit.unpriced_groups, report.c_fit.crash_groups), (5, 1, 0))
        folds = {f.endpoint_id: f for f in report.folds}
        self.assertEqual((folds[EP_B].fit.rows, folds[EP_B].fit.unpriced_groups), (2, 1))  # A's two priced groups
        self.assertEqual(folds[EP_B].n_sessions, {cm.NEW_PROCESS: 2, cm.RESUMED: 0})
        self.assertEqual(folds[EP_B].n_endpoints, {cm.NEW_PROCESS: 1, cm.RESUMED: 0})
        self.assertEqual((folds[EP_A].fit.rows, folds[EP_A].fit.unpriced_groups), (3, 0))
        self.assertEqual(folds[EP_A].n_sessions, {cm.NEW_PROCESS: 2, cm.RESUMED: 1})

    def test_bills_read_too_soon_still_make_the_endpoint_not_evaluable(self):
        sessions, rates, bills = self.make()
        last_end = max(s.jobs[-1].end_wall for s in sessions if s.endpoint_id == EP_A) + 5.0
        early = [dataclasses.replace(b, read_wall=last_end + H) if b.endpoint_id == EP_A else b for b in bills]
        report = run(sessions, early, rates, c=TRUE_C, n_boot=200)
        total = by_endpoint(report.endpoints)[EP_A]
        self.assertEqual((total.excluded_sessions, total.error_frac, total.judged, total.within), (1, None, False, None))
        self.assertEqual(total.unpriced_groups, 1)  # the UNLABELLED group is still left out and counted
        reasons = {x.session_id: x.reason for x in report.excluded if x.start_def == "b"}
        self.assertIn(f"bills need {constants.BILL_SETTLE_S:.0f} s", reasons["run-aaaa#3"])
        self.assertIn("UNLABELLED", reasons[self.UNPRICED])
        vb = report.verdict("b")
        self.assertEqual((vb.endpoints_not_evaluable, vb.judged_endpoints, vb.evaluable, vb.passes), (1, 1, False, None))


class FoldMinimumTest(unittest.TestCase):
    """PROTOCOL 3.7: a fold's constant for a start kind must rest on at least
    constants.FOLD_MIN_SESSIONS sessions of that kind from at least constants.FOLD_MIN_ENDPOINTS
    other endpoints [M6], counted in the groups the fit used; otherwise the fold takes the pooled
    constant and is marked."""

    def reconcile(self, plan, seed, first_labels=None):
        rng = random.Random(seed)
        sessions, rates = endpoint_set(rng, plan, first_labels=first_labels)
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3)
        return sessions, rates, bills, run(sessions, bills, rates, n_boot=100)

    def test_a_fold_resting_on_4_resumed_sessions_is_marked_and_its_endpoint_scored_in_sample(self):
        self.assertEqual(constants.FOLD_MIN_SESSIONS, 5)
        plan = {EP_A: ["new"] * 8 + ["resumed"] * 4, EP_B: ["new"] * 8, EP_C: ["new"] * 8,
                EP_D: ["new"] * 8 + ["resumed"] * 3}
        *_, report = self.reconcile(plan, 71)
        folds = {f.endpoint_id: f for f in report.folds}
        fold_d = folds[EP_D]
        self.assertEqual(fold_d.n_sessions, {cm.NEW_PROCESS: 24, cm.RESUMED: 4})
        self.assertEqual((fold_d.fallback, fold_d.fallback_from), ((cm.RESUMED,), {cm.RESUMED: rc.POOLED}))
        self.assertTrue(fold_d.fit.identified_resumed)  # A's 4 resumed sessions could give a constant: too few
        self.assertEqual(fold_d.c.resumed, report.c.resumed)  # so the fold takes the pooled one
        self.assertEqual(fold_d.c.new_process, fold_d.fit.c.new_process)  # 24 new-process sessions: its own
        total_d = by_endpoint(report.endpoints)[EP_D]
        self.assertEqual((total_d.in_sample, total_d.in_sample_kinds, total_d.judged), (True, (cm.RESUMED,), False))
        self.assertIsNotNone(total_d.error_frac)  # scored and reported, not judged
        self.assertEqual((folds[EP_B].fallback, folds[EP_C].fallback), ((), ()))  # 7 resumed from A and D
        vb = report.verdict("b")
        self.assertEqual(vb.in_sample_endpoints, (EP_A, EP_D))  # A's fold rests on D's 3 resumed sessions
        self.assertEqual((vb.judged_endpoints, vb.evaluable, vb.passes, vb.folds_with_fallback), (2, True, True, 2))
        self.assertEqual((vb.by_arm["E3"]["judged"], vb.by_arm["E3"]["in_sample"]), (2, 2))

    def test_five_resumed_sessions_from_one_endpoint_are_not_enough(self):
        self.assertEqual(constants.FOLD_MIN_ENDPOINTS, 2)
        plan = {EP_A: ["new"] * 8 + ["resumed"] * 5, EP_B: ["new"] * 8, EP_C: ["new"] * 8,
                EP_D: ["new"] * 8 + ["resumed"] * 3}
        *_, report = self.reconcile(plan, 72)
        fold_d = next(f for f in report.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_sessions[cm.RESUMED], fold_d.n_endpoints[cm.RESUMED]), (5, 1))
        self.assertEqual((fold_d.fallback, fold_d.c.resumed), ((cm.RESUMED,), report.c.resumed))  # v0.4 kept its own
        self.assertTrue(by_endpoint(report.endpoints)[EP_D].in_sample)
        self.assertEqual(report.verdict("b").in_sample_endpoints, (EP_A, EP_D))

    def test_five_resumed_sessions_from_two_endpoints_are_enough(self):
        plan = {EP_A: ["new"] * 8 + ["resumed"] * 3, EP_B: ["new"] * 8 + ["resumed"] * 2, EP_C: ["new"] * 8,
                EP_D: ["new"] * 8 + ["resumed"] * 3}
        *_, report = self.reconcile(plan, 73)
        fold_d = next(f for f in report.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_sessions[cm.RESUMED], fold_d.n_endpoints[cm.RESUMED]), (5, 2))
        self.assertEqual((fold_d.fallback, fold_d.c), ((), fold_d.fit.c))
        self.assertTrue(by_endpoint(report.endpoints)[EP_D].judged)
        vb = report.verdict("b")
        self.assertEqual((vb.in_sample_endpoints, vb.judged_endpoints, vb.folds_with_fallback), ((), 4, 0))

    def test_sessions_in_groups_left_out_do_not_count(self):
        """A, B and D hold resumed sessions, but A's are all crash restarts: their groups are not used
        by the fit, so D's fold rests on B's 2 resumed sessions alone."""
        def crash_at(k, seq):
            return crash_label(seq, label_name="RESUMED", unhealthy=5.0) if k >= 8 else None

        plan = {EP_A: ["new"] * 8 + ["resumed"] * 5, EP_B: ["new"] * 8 + ["resumed"] * 2, EP_C: ["new"] * 8,
                EP_D: ["new"] * 8 + ["resumed"] * 3}
        *_, report = self.reconcile(plan, 72, first_labels={EP_A: crash_at})
        fold_d = next(f for f in report.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_sessions[cm.RESUMED], fold_d.n_endpoints[cm.RESUMED], fold_d.fit.crash_groups),
                         (2, 1, 5))
        self.assertEqual(fold_d.fallback, (cm.RESUMED,))
        self.assertTrue(by_endpoint(report.endpoints)[EP_D].in_sample)

    def test_a_mark_on_a_kind_the_endpoint_has_no_judged_session_of_changes_nothing(self):
        plan = {EP_A: ["new"] * 8 + ["resumed"] * 4, EP_B: ["new"] * 8, EP_C: ["new"] * 8, EP_D: ["new"] * 8}
        sessions, rates, bills, report = self.reconcile(plan, 73)
        folds = {f.endpoint_id: f for f in report.folds}
        crossed = by_endpoint(report.endpoints)
        for endpoint in (EP_B, EP_C, EP_D):
            with self.subTest(endpoint=endpoint):
                fold = folds[endpoint]
                self.assertEqual((fold.n_sessions[cm.RESUMED], fold.fallback), (4, (cm.RESUMED,)))  # marked...
                self.assertEqual(fold.c.new_process, fold.fit.c.new_process)
                self.assertEqual((crossed[endpoint].in_sample, crossed[endpoint].judged), (False, True))  # ...unaffected
                mine = [sc for sc in report.sessions if sc.start_def == "b" and sc.endpoint_id == endpoint]
                self.assertTrue(all(sc.start_kind == cm.NEW_PROCESS and sc.c_s == fold.c.new_process for sc in mine))
        # The mark moved only c_resumed, which none of B's sessions uses: B's score is that of its own c_new.
        given = run(sessions, bills, rates, c=(folds[EP_B].c.new_process, 0.0), n_boot=50)
        self.assertEqual(by_endpoint(given.endpoints)[EP_B].error_frac, crossed[EP_B].error_frac)
        vb = report.verdict("b")
        self.assertEqual((vb.in_sample_endpoints, vb.judged_endpoints, vb.passes), ((EP_A,), 3, True))

    def test_a_marked_kind_counts_among_all_of_an_endpoints_sessions(self):
        """[M6] every start kind among its own sessions: D's one resumed session is a crash restart,
        left out of D's comparison, yet it keeps D in-sample while D's resumed fold is marked."""
        def crash_at(k, seq):
            return crash_label(seq, label_name="RESUMED", unhealthy=5.0) if k == 8 else None

        plan = {EP_A: ["new"] * 8 + ["resumed"] * 4, EP_B: ["new"] * 8, EP_C: ["new"] * 8,
                EP_D: ["new"] * 8 + ["resumed"]}
        *_, report = self.reconcile(plan, 75, first_labels={EP_D: crash_at})
        fold_d = next(f for f in report.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_endpoints[cm.RESUMED], fold_d.fallback), (1, (cm.RESUMED,)))
        total_d = by_endpoint(report.endpoints)[EP_D]
        self.assertEqual((total_d.crash_groups, total_d.runs_judged), (1, 8))  # only new-process runs are compared
        self.assertEqual((total_d.in_sample, total_d.in_sample_kinds, total_d.judged), (True, (cm.RESUMED,), False))
        vb = report.verdict("b")
        self.assertEqual((vb.in_sample_endpoints, vb.judged_endpoints, vb.evaluable), ((EP_A, EP_D), 2, True))

    def test_a_kind_no_fit_identifies_still_keeps_its_endpoint_in_sample_ad143(self):
        """[AD143] The variant of the test above where no other endpoint holds a resumed session: no
        fit identifies the kind, so there is no pooled fallback (Fold.fallback is empty and D's
        c_resumed is 0, resting on 0 sessions). D's one resumed session, in a crash group, still makes
        D in-sample, whether or not a fallback exists (PROTOCOL 7)."""
        def crash_at(k, seq):
            return crash_label(seq, label_name="RESUMED", unhealthy=5.0) if k == 8 else None

        plan = {EP_A: ["new"] * 12, EP_B: ["new"] * 8, EP_C: ["new"] * 8, EP_D: ["new"] * 8 + ["resumed"]}
        *_, report = self.reconcile(plan, 75, first_labels={EP_D: crash_at})
        fold_d = next(f for f in report.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_sessions[cm.RESUMED], fold_d.n_endpoints[cm.RESUMED]), (0, 0))
        self.assertEqual((fold_d.fallback, fold_d.c.resumed), ((), 0.0))  # the constants: no fallback to take
        total_d = by_endpoint(report.endpoints)[EP_D]
        self.assertEqual((total_d.in_sample, total_d.in_sample_kinds, total_d.judged), (True, (cm.RESUMED,), False))
        self.assertIsNotNone(total_d.error_frac)  # still scored and reported
        vb = report.verdict("b")
        self.assertEqual((vb.in_sample_endpoints, vb.judged_endpoints, vb.folds_with_fallback), ((EP_D,), 3, 0))

    def test_cross_fit_takes_the_minimums_as_parameters(self):
        rng = random.Random(74)
        costs, bills = [], []
        for endpoint in (EP_A, EP_B):
            part_costs, part_bills = planted(rng, 4, 1.7, 0.6)  # 2 new and 2 resumed sessions each
            costs += [dataclasses.replace(c, session_id=f"{endpoint}-{c.session_id}", endpoint_id=endpoint)
                      for c in part_costs]
            bills += [dataclasses.replace(b, endpoint_id=endpoint) for b in part_bills]
        strict = rc.cross_fit(costs, bills)
        self.assertEqual([f.n_sessions for f in strict.folds], [{cm.NEW_PROCESS: 2, cm.RESUMED: 2}] * 2)
        self.assertEqual([f.n_endpoints for f in strict.folds], [{cm.NEW_PROCESS: 1, cm.RESUMED: 1}] * 2)
        self.assertEqual([f.fallback for f in strict.folds], [(cm.NEW_PROCESS, cm.RESUMED)] * 2)
        self.assertEqual([f.c for f in strict.folds], [strict.pooled.c] * 2)
        enough_sessions = rc.cross_fit(costs, bills, min_sessions=2)
        self.assertEqual([f.fallback for f in enough_sessions.folds], [(cm.NEW_PROCESS, cm.RESUMED)] * 2)  # 1 endpoint
        loose = rc.cross_fit(costs, bills, min_sessions=2, min_endpoints=1)
        self.assertEqual([f.fallback for f in loose.folds], [(), ()])
        self.assertEqual([f.c for f in loose.folds], [f.fit.c for f in loose.folds])
        for name in ("min_sessions", "min_endpoints"):
            for bad in (0, -1, 1.5, True):
                with self.subTest(name=name, value=bad), self.assertRaises(ValueError):
                    rc.cross_fit(costs, bills, **{name: bad})


class EvaluabilityTest(unittest.TestCase):
    """PROTOCOL 7 [M6]: C1 is evaluable when at least one confirmatory arm ran in scope and each that
    ran has at least two judged endpoints (an arm that ran with no session counts with 0)."""

    def test_e2_with_one_judged_endpoint_is_not_evaluable(self):
        plan = {EP_A: ["new"] * 8, EP_B: ["new"] * 8, EP_C: ["new"] * 8, EP_D: ["new"] * 8}
        rng = random.Random(81)
        sessions, rates = endpoint_set(rng, plan, arms={EP_D: "E2"})
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates)
        vb = report.verdict("b")
        self.assertEqual((vb.judged_endpoints, vb.by_arm["E2"]["judged"], vb.by_arm["E3"]["judged"]), (4, 1, 3))
        self.assertEqual((vb.aggregate_pass, vb.evaluable, vb.passes, vb.arms_ran), (True, False, None, ("E2", "E3")))
        self.assertIn("E2 has 1", vb.not_evaluable_reason)
        self.assertTrue(any("C1 (b): not evaluable" in n and "E2 has 1" in n for n in report.notes))
        rng = random.Random(81)  # a second judged E2 endpoint makes C1 evaluable
        sessions, rates = endpoint_set(rng, {**plan, EP_E: ["new"] * 8}, arms={EP_D: "E2", EP_E: "E2"})
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3)
        vb = run(sessions, bills, rates).verdict("b")
        self.assertEqual((vb.by_arm["E2"]["judged"], vb.evaluable, vb.passes), (2, True, True))

    def test_an_arm_that_ran_without_a_session_counts_with_zero(self):
        rng = random.Random(82)
        sessions, rates = endpoint_set(rng, {EP_A: ["new"] * 8, EP_B: ["new"] * 8, EP_C: ["new"] * 8})
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates, arms_ran={"E3", "E4"})  # E4's runs started and produced no session
        vb = report.verdict("b")
        self.assertEqual((report.arms_ran, vb.arms_ran, vb.evaluable), (("E3", "E4"), ("E3", "E4"), False))
        self.assertEqual(vb.not_evaluable_reasons, ["E4 has 0 judged endpoint(s); C1 needs at least 2 in each of "
                                                    "E2, E3, E4 that ran"])
        quiet = run(sessions, bills, rates, arms_ran=set())  # the sessions' own arm still counts as ran
        self.assertEqual((quiet.arms_ran, quiet.verdict("b").passes), (("E3",), True))
        pilot = run(sessions, bills, rates, arms_ran={"E0", "E1", "E3"})  # pilot arms never count
        self.assertEqual(pilot.arms_ran, ("E3",))
        for bad in ("E3", None, [3]):  # a bare string would read as the arms 'E' and '3'
            with self.subTest(arms_ran=bad), self.assertRaises(ValueError):
                rc.reconcile(sessions, bills, rates, scope="all", arms_ran=bad, deleted_walls={}, settled_runs=set())

    def test_an_e1_preview_is_a_pilot_preview_and_never_evaluable(self):
        e1 = episodes_run("run-e1", EP_A, "E1", T0 + 600.0, [0.0, 60.0, 60.0], warm=2)
        bills = invoice(e1, {"run-e1": RATES}, TRUE_C, T0 + 30 * H)
        report = run(e1, bills, {"run-e1": RATES}, scope="arm:E1")
        for d in ("a", "b"):
            with self.subTest(start_def=d):
                v = report.verdict(d)
                self.assertEqual((v.evaluable, v.passes, v.arms_ran), (False, None, ()))
                self.assertEqual(v.not_evaluable_reasons, ["no confirmatory arm (E2, E3, E4) ran in scope"])
        self.assertTrue(any(n.startswith("scope arm:E1: a pilot preview") and "never judged in C1" in n
                            for n in report.notes))
        (fold,) = report.folds  # a preview still computes everything, descriptively
        self.assertEqual(fold.fallback, (cm.NEW_PROCESS,))


class ScopeTest(unittest.TestCase):
    """[M6] Scope 'all' covers the confirmatory arms only; 'arm:<X>' is a single-arm preview."""

    def sessions(self):
        e1 = episodes_run("run-e1", EP_A, "E1", T0 + 600.0, [0.0, 3600.0])
        e2 = episodes_run("run-e2", EP_B, "E2", T0 + 900.0, [0.0, 3600.0])
        e3 = episodes_run("run-e3", EP_C, "E3", T0 + 1200.0, [0.0, 3600.0])
        rates = {"run-e1": RATES, "run-e2": RATES, "run-e3": RATES}
        return e1 + e2 + e3, rates, invoice(e1 + e2 + e3, rates, 0.0, T0 + 30 * H)

    def test_scope_all_leaves_out_the_pilot_arms_and_says_so(self):
        sessions, rates, bills = self.sessions()
        report = run(sessions, bills, rates, c=0.0, arms_ran={"E1", "E2", "E3"})
        self.assertEqual((report.scope, report.to_dict()["scope"]), (rc.SCOPE_ALL, "all"))
        self.assertEqual({e.endpoint_id for e in report.endpoints}, {EP_B, EP_C})  # no E1 endpoint
        self.assertEqual({s.arm for s in report.sessions}, {"E2", "E3"})
        self.assertTrue(any("2 session(s) outside scope all (E2, E3, E4) were left out (E1: 2)" in n
                            for n in report.notes))
        self.assertTrue(any("1 endpoint(s) without sessions in scope were ignored" in n for n in report.notes))
        self.assertEqual(report.arms_ran, ("E2", "E3"))
        self.assertFalse(any("preview" in n for n in report.notes))
        orphan = run(sessions + [dataclasses.replace(one_job_session(T0 + 50 * H, 10.0, endpoint=EP_D, run_id="run-x"),
                                                     arm=None)], bills, {**rates, "run-x": RATES}, c=0.0)
        self.assertTrue(any("(E1: 2, no arm: 1)" in n for n in orphan.notes))  # nothing shows it is confirmatory

    def test_a_single_arm_preview_keeps_only_that_arm(self):
        sessions, rates, bills = self.sessions()
        preview = run(sessions, bills, rates, c=0.0, scope=" arm: e2 ")
        self.assertEqual(preview.scope, "arm:E2")
        data = json.loads(json.dumps(preview.to_dict(), allow_nan=False))
        self.assertEqual(data["scope"], "arm:E2")
        self.assertEqual({e.endpoint_id for e in preview.endpoints}, {EP_B})
        self.assertTrue(any(n.startswith("scope arm:E2: a single-arm preview") for n in preview.notes))
        self.assertTrue(any("left out (E1: 2, E3: 2)" in n for n in preview.notes))
        self.assertEqual(preview.arms_ran, ("E2",))  # the other arms that ran are outside this scope
        self.assertIn("E2 has 1", preview.verdict("b").not_evaluable_reason)

    def test_bad_scopes_and_missing_keywords_are_refused(self):
        sessions, rates, bills = self.sessions()
        for bad in ("", "arm:", "arm:  ", "E1", "everything", None, 3):
            with self.subTest(scope=bad), self.assertRaises(ValueError):
                run(sessions, bills, rates, c=0.0, scope=bad)
        complete = dict(scope="all", arms_ran={"E2"}, deleted_walls={}, settled_runs=set())
        for name in complete:  # keyword-only, no default: a caller must state each
            with self.subTest(missing=name), self.assertRaises(TypeError):
                rc.reconcile(sessions, bills, rates, c=0.0, **{k: v for k, v in complete.items() if k != name})
        for bad in ({"deleted_walls": {EP_A: "late"}}, {"deleted_walls": [EP_A]}, {"settled_runs": "run-e2"},
                    {"reads": [{"endpoint_id": EP_A}]}, {"run_meta": ["run-e2"]}):
            with self.subTest(argument=bad), self.assertRaises(ValueError):
                rc.reconcile(sessions, bills, rates, c=0.0, **{**complete, **bad})


class ToleranceTest(unittest.TestCase):
    """PROTOCOL 7 [M6, AD21]: an endpoint passes when |billed_s - predicted_s| <= max(1% x billed_s,
    C1_RUN_FLOOR_S x the worker runs in its judged groups), in seconds at the catalog rate."""

    def reconcile(self, extra_a, *, exec_s=10.0, n=6, gpu="NVIDIA A40"):
        a, b = (spaced_run(f"run-{e[-4:]}", e, n, exec_s=exec_s, gpu=gpu) for e in (EP_A, EP_B))
        rates = {"run-aaaa": RATES, "run-bbbb": RATES}
        bills = invoice(a + b, rates, TRUE_C, T0 + 400 * H, extra={a[0].session_id: extra_a})
        return run(a + b, bills, rates, c=TRUE_C)

    def test_the_floor_of_one_second_per_worker_run(self):
        self.assertEqual(constants.C1_RUN_FLOOR_S, 1.0)
        report = self.reconcile(4.0)  # 6 runs of ceil(20 + 2 + 10 + 5) = 37 s: 222 s predicted
        total = by_endpoint(report.endpoints)[EP_A]
        self.assertEqual((total.runs_judged, total.predicted_s), (6, 222.0))
        self.assertAlmostEqual(total.billed_s, 226.0)
        self.assertAlmostEqual(total.error_s, 4.0)
        self.assertEqual(total.tolerance_s, 6.0)  # max(1% x 226 s, 6 runs x 1 s)
        self.assertGreater(total.error_frac, 0.01)  # v0.4's 1% test alone would fail it
        self.assertTrue(total.within)
        self.assertTrue(report.verdict("b").passes)
        over = by_endpoint(self.reconcile(7.0).endpoints)[EP_A]
        self.assertEqual((over.within, over.tolerance_s), (False, 6.0))

    def test_the_relative_tolerance_binds_for_long_runs(self):
        report = self.reconcile(50.0, exec_s=1000.0)  # 6 runs of 1027 s
        total = by_endpoint(report.endpoints)[EP_A]
        self.assertAlmostEqual(total.tolerance_s, 0.01 * (6 * 1027.0 + 50.0))
        self.assertTrue(total.within)
        self.assertFalse(by_endpoint(self.reconcile(70.0, exec_s=1000.0).endpoints)[EP_A].within)

    def test_billed_seconds_are_gpu_amount_over_the_catalog_rate(self):
        for gpu, rate in (("NVIDIA A40", A40), ("NVIDIA L40S", L40S)):
            with self.subTest(gpu=gpu):
                report = self.reconcile(4.0, gpu=gpu)
                total = by_endpoint(report.endpoints)[EP_A]
                judged_usd = total.billed_gpu_usd - total.crash_billed_usd - total.unpriced_billed_usd
                self.assertEqual(total.billed_s, judged_usd / rate)  # [AD21]: no billed-time field is used
                for g in (g for g in report.groups if g.start_def == "b" and g.endpoint_id == EP_A and g.session_ids):
                    self.assertEqual(g.billed_s, g.billed_usd / rate)

    def test_a_zero_bill_is_scored_and_fails(self):
        a, b = spaced_run("run-aaaa", EP_A, 3), spaced_run("run-bbbb", EP_B, 3)
        rates = {"run-aaaa": RATES, "run-bbbb": RATES}
        bills = [bill(EP_A, r.start, 0.0) for r in invoice(a, rates, TRUE_C, T0 + 400 * H)]
        bills += invoice(b, rates, TRUE_C, T0 + 400 * H)
        total = by_endpoint(run(a + b, bills, rates, c=TRUE_C).endpoints)[EP_A]
        self.assertEqual((total.billed_s, total.error_s, total.error_frac, total.within), (0.0, -111.0, None, False))


class SettledRunsTest(unittest.TestCase):
    """PROTOCOL 7 [AD20]: C1 is not evaluable while any endpoint in scope belongs to a run whose bill
    is not settled; each such endpoint is named. No per-endpoint read-age clause remains."""

    def setUp(self):
        a, b = spaced_run("run-aaaa", EP_A, 4), spaced_run("run-bbbb", EP_B, 4)
        self.sessions, self.rates = a + b, {"run-aaaa": RATES, "run-bbbb": RATES}
        last = max(s.jobs[-1].end_wall for s in self.sessions) + 5.0
        self.bills = invoice(self.sessions, self.rates, TRUE_C, last + 3 * H)  # read 3 h after: the preview's age

    def test_an_unsettled_run_makes_c1_not_evaluable_and_names_its_endpoint(self):
        report = run(self.sessions, self.bills, self.rates, c=TRUE_C, settled_runs={"run-aaaa"})
        totals = by_endpoint(report.endpoints)
        self.assertEqual((totals[EP_A].settled_read, totals[EP_B].settled_read), (True, False))
        self.assertEqual((totals[EP_A].run_ids, totals[EP_B].judged), (("run-aaaa",), True))
        reason = f"endpoint {EP_B} belongs to run run-bbbb, whose bill is not settled (PROTOCOL 5.7)"
        for d in ("a", "b"):
            with self.subTest(start_def=d):
                v = report.verdict(d)
                self.assertEqual((v.evaluable, v.passes), (False, None))
                self.assertEqual(v.not_evaluable_reasons, [reason])
        self.assertTrue(report.verdict("b").aggregate_pass)  # the scores exist; only the verdict waits

    def test_once_every_run_is_settled_a_3_h_read_is_enough(self):
        report = run(self.sessions, self.bills, self.rates, c=TRUE_C, settled_runs={"run-aaaa", "run-bbbb", "run-zzzz"})
        self.assertEqual((report.verdict("b").evaluable, report.verdict("b").passes), (True, True))  # no 24 h clause

    def test_a_session_without_a_run_id_is_never_settled(self):
        anonymous = [dataclasses.replace(s, run_id=None) if s.endpoint_id == EP_B else s for s in self.sessions]
        report = run(anonymous, self.bills, RATES, c=TRUE_C, settled_runs={"run-aaaa"})
        self.assertIn(f"endpoint {EP_B} belongs to run unknown", report.verdict("b").not_evaluable_reason)

    def test_the_rule_applies_to_the_descriptive_verdicts_too(self):
        report = run(self.sessions, self.bills, self.rates, settled_runs=set())
        for verdict in (report.c1_in_sample, report.c1_within_gpu):
            self.assertEqual(sum("whose bill is not settled" in r for r in verdict.not_evaluable_reasons), 2)


def influence_of(report):
    """{endpoint: Influence}, checking the INFLUENCE SHAPE [AD94] on the way: exactly endpoint,
    judged and verdicts; verdicts with exactly b, a and within_gpu, each {without, flips}, flips a
    bool that says whether without differs from the Report's own verdict."""
    with_all = {"b": report.verdict("b").passes, "a": report.verdict("a").passes,
                "within_gpu": report.c1_within_gpu.passes if report.c1_within_gpu is not None else None}
    out = {}
    for entry, data in zip(report.influence, report.to_dict()["influence"]):
        assert set(data) == {"endpoint", "judged", "verdicts"} and isinstance(entry.judged, bool), data
        assert tuple(entry.verdicts) == rc.INFLUENCE_VERDICTS and set(data["verdicts"]) == {"b", "a", "within_gpu"}
        for key, value in entry.verdicts.items():
            assert set(value) == {"without", "flips"} and isinstance(value["flips"], bool), value
            assert value["without"] in (True, False, None) and value["flips"] == (value["without"] != with_all[key])
        assert data == {"endpoint": entry.endpoint, "judged": entry.judged, "verdicts": entry.verdicts}
        out[entry.endpoint] = entry
    return out


class InfluenceTest(unittest.TestCase):
    """PROTOCOL 7 [AD94], descriptive: each endpoint's leave-one-endpoint-out influence on every C1
    verdict. For each endpoint in C1's scope, judged or not, its sessions leave every fold and the
    judged set, the folds are refitted, and (b), (a) and the within-GPU check are given without it,
    each with whether it flips."""

    def test_an_endpoint_whose_bills_shaped_every_fold_flips_c1_b(self):
        rng = random.Random(111)
        sessions, rates = endpoint_set(rng, {e: ["new"] * 8 for e in (EP_A, EP_B, EP_C, EP_D, EP_E)})
        extra = {s.session_id: 8.0 for s in sessions if s.endpoint_id == EP_E}  # unmodelled, on every E run
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.2, extra=extra)
        report = run(sessions, bills, rates)
        self.assertEqual((report.verdict("b").passes, report.verdict("a").passes, report.c1_within_gpu.passes),
                         (False, False, False))
        influence = influence_of(report)
        self.assertEqual(list(influence), [e.endpoint_id for e in report.endpoints if e.start_def == "b"])
        self.assertEqual(influence[EP_E].verdicts["b"], {"without": True, "flips": True})
        self.assertEqual(influence[EP_E].verdicts["within_gpu"], {"without": True, "flips": True})  # one GPU type
        for endpoint in (EP_A, EP_B, EP_C, EP_D):  # E still fails without any one of them
            with self.subTest(endpoint=endpoint):
                self.assertEqual(influence[endpoint].verdicts["b"], {"without": False, "flips": False})
                self.assertEqual(influence[endpoint].verdicts["within_gpu"], {"without": False, "flips": False})
        for entry in influence.values():  # S_a keeps 12 s of unbilled delay everywhere: (a) fails either way
            self.assertEqual(entry.verdicts["a"], {"without": False, "flips": False})
        # The refit matters: with E's bills in their folds, A to D are judged on inflated constants.
        self.assertTrue(any(not t.within for e, t in by_endpoint(report.endpoints).items() if e != EP_E))
        (note,) = [n for n in report.notes if n.startswith("influence (descriptive)")]
        self.assertIn("(5 endpoint(s), 5 judged for (b))", note)
        self.assertIn("flips C1 (b) for 1 of 5, C1 (a) for 0 of 5 and the within-GPU check for 1 of 5", note)
        self.assertTrue(note.endswith(f"(without {EP_E}: C1 (b) passes=True, the within-GPU check passes=True)"))

    def test_a_constructed_flip_of_definition_a(self):
        """A to D carry a pre-start time that makes S_a = S_b with the true c; E's labels carry none, so
        S_a keeps 10 s of unbilled delay per session and only E fails (a). Without E, (a) passes: it
        flips. (b) and the within-GPU check pass with and without every endpoint."""
        rng = random.Random(112)

        def with_pre_start(k, seq):
            return label(seq, "COLD_CACHED", pre_start=10.0)

        endpoints = (EP_A, EP_B, EP_C, EP_D, EP_E)
        sessions, rates = endpoint_set(rng, {e: ["new"] * 8 for e in endpoints},
                                       first_labels={e: with_pre_start for e in endpoints[:4]})
        report = run(sessions, invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.2), rates)
        self.assertEqual((report.verdict("b").passes, report.verdict("a").passes, report.c1_within_gpu.passes),
                         (True, False, True))
        self.assertEqual([e.endpoint_id for e in report.endpoints if e.start_def == "a" and not e.within], [EP_E])
        influence = influence_of(report)
        self.assertEqual(influence[EP_E].verdicts["a"], {"without": True, "flips": True})
        for endpoint, entry in influence.items():
            with self.subTest(endpoint=endpoint):
                self.assertTrue(entry.judged)
                self.assertEqual(entry.verdicts["b"], {"without": True, "flips": False})
                self.assertEqual(entry.verdicts["within_gpu"], {"without": True, "flips": False})
                if endpoint != EP_E:
                    self.assertEqual(entry.verdicts["a"], {"without": False, "flips": False})
        self.assertTrue(any(f"(without {EP_E}: C1 (a) passes=True)" in n for n in report.notes))

    def test_a_constructed_flip_of_the_within_gpu_check_refits_the_within_gpu_folds(self):
        """Three A40 endpoints in E2 and four L40S endpoints in E4 with another constant, one of them (G)
        billed 8 s per session that the model does not explain. Within its GPU type G's bills inflate
        the other L40S folds, so the check fails; refitted without G it passes. Without one A40
        endpoint, each remaining A40 fold rests on one other endpoint: marked, so E2 has no judged
        endpoint and the check is not evaluable (None), a flip too."""
        rng = random.Random(113)
        ep_g = "bench-endpoint-gggg"
        a40, l40s = (EP_A, EP_B, EP_C), (EP_D, EP_E, EP_F, ep_g)
        sessions, rates = endpoint_set(rng, {e: ["new"] * 10 for e in a40 + l40s},
                                       arms={**dict.fromkeys(a40, "E2"), **dict.fromkeys(l40s, "E4")},
                                       gpus=dict.fromkeys(l40s, "NVIDIA L40S"))
        extra = {s.session_id: 8.0 for s in sessions if s.endpoint_id == ep_g}
        bills = (invoice([s for s in sessions if s.endpoint_id in a40], rates, (2.0, 1.5), T0 + 400 * H, rng=rng,
                         noise_s=0.3)
                 + invoice([s for s in sessions if s.endpoint_id in l40s], rates, (8.0, 1.5), T0 + 400 * H, rng=rng,
                           noise_s=0.3, extra=extra))
        report = run(sessions, bills, rates)
        self.assertFalse(report.c1_within_gpu.passes)
        influence = influence_of(report)
        self.assertEqual(influence[ep_g].verdicts["within_gpu"], {"without": True, "flips": True})
        for endpoint in (EP_D, EP_E, EP_F):  # G is still there
            self.assertEqual(influence[endpoint].verdicts["within_gpu"], {"without": False, "flips": False})
        for endpoint in a40:
            self.assertEqual(influence[endpoint].verdicts["within_gpu"], {"without": None, "flips": True})

    def test_without_its_one_unsettled_endpoint_c1_would_be_evaluable(self):
        """The endpoint left out is out of C1's scope for the settled rule too: with D's run unsettled,
        no verdict is evaluable; without D each is, so D flips all three (None -> its value)."""
        rng = random.Random(115)
        sessions, rates = endpoint_set(rng, {e: ["new"] * 8 for e in (EP_A, EP_B, EP_C, EP_D)})
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.2)
        report = run(sessions, bills, rates, settled_runs={"run-aaaa", "run-bbbb", "run-cccc"})
        self.assertEqual((report.verdict("b").passes, report.verdict("a").passes, report.c1_within_gpu.passes),
                         (None, None, None))
        influence = influence_of(report)
        self.assertEqual(influence[EP_D].verdicts, {"b": {"without": True, "flips": True},
                                                    "a": {"without": False, "flips": True},  # S_a keeps 12 s
                                                    "within_gpu": {"without": True, "flips": True}})
        for endpoint in (EP_A, EP_B, EP_C):  # D's unsettled run still holds every verdict back
            self.assertEqual(influence[endpoint].verdicts,
                             {key: {"without": None, "flips": False} for key in rc.INFLUENCE_VERDICTS})

    def test_within_gpu_flips_are_judged_against_the_within_gpu_verdict(self):
        """Four A40 endpoints (E2) and four L40S endpoints (E4) with another constant: the shared (b)
        constant fails, the within-GPU check passes, and leaving out any one endpoint changes neither, so
        nothing flips, although the within-GPU value without each differs from (b)'s."""
        rng = random.Random(116)
        a40 = (EP_A, EP_B, EP_C, EP_D)
        l40s = (EP_E, EP_F, "bench-endpoint-gggg", "bench-endpoint-hhhh")
        sessions, rates = endpoint_set(rng, {e: ["new"] * 8 for e in a40 + l40s},
                                       arms={**dict.fromkeys(a40, "E2"), **dict.fromkeys(l40s, "E4")},
                                       gpus=dict.fromkeys(l40s, "NVIDIA L40S"))
        bills = (invoice([s for s in sessions if s.endpoint_id in a40], rates, (2.0, 1.5), T0 + 400 * H, rng=rng,
                         noise_s=0.2)
                 + invoice([s for s in sessions if s.endpoint_id in l40s], rates, (8.0, 1.5), T0 + 400 * H, rng=rng,
                           noise_s=0.2))
        report = run(sessions, bills, rates)
        self.assertEqual((report.verdict("b").passes, report.c1_within_gpu.passes), (False, True))
        for endpoint, entry in influence_of(report).items():
            with self.subTest(endpoint=endpoint):
                self.assertEqual(entry.verdicts["b"], {"without": False, "flips": False})
                self.assertEqual(entry.verdicts["within_gpu"], {"without": True, "flips": False})

    def test_an_arm_resting_on_two_endpoints_is_not_evaluable_without_either(self):
        a, b = spaced_run("run-aaaa", EP_A, 4), spaced_run("run-bbbb", EP_B, 4)
        rates = {"run-aaaa": RATES, "run-bbbb": RATES}
        report = run(a + b, invoice(a + b, rates, TRUE_C, T0 + 400 * H), rates, c=TRUE_C)
        self.assertEqual((report.verdict("b").passes, report.verdict("a").passes), (True, False))
        influence = influence_of(report)
        self.assertEqual(list(influence), [EP_A, EP_B])
        for endpoint, entry in influence.items():
            with self.subTest(endpoint=endpoint):
                self.assertEqual(entry.verdicts["b"], {"without": None, "flips": True})  # E3 has 1 judged endpoint
                self.assertEqual(entry.verdicts["a"], {"without": None, "flips": True})
                # Given c, nothing is fitted and the within-GPU check does not exist, with or without.
                self.assertEqual(entry.verdicts["within_gpu"], {"without": None, "flips": False})

    def test_every_endpoint_in_scope_is_listed_judged_or_not(self):
        """The endpoints C1 (b) does not judge are listed too [AD94]: one scored in-sample (its fold took
        the pooled constant for its resumed sessions), one never scored (no bill records)."""
        rng = random.Random(114)
        plan = {EP_A: ["new"] * 8, EP_B: ["new"] * 8, EP_C: ["new"] * 8, EP_D: ["new"] * 4 + ["resumed"] * 2,
                EP_E: ["new"] * 6}
        sessions, rates = endpoint_set(rng, plan)
        bills = [r for r in invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.2) if r.endpoint_id != EP_E]
        meta = {f"run-{e[-4:]}": {"arm": "E3", "model": "schnell", "start_wall": T0 - 600.0 - k}
                for k, e in enumerate(plan)}  # the later endpoint ids ran first
        report = run(sessions, bills, rates, run_meta=meta)
        totals = by_endpoint(report.endpoints)
        self.assertEqual((totals[EP_D].in_sample, totals[EP_E].scored), (True, False))
        influence = influence_of(report)
        self.assertEqual(list(influence), [EP_E, EP_D, EP_C, EP_B, EP_A])  # [AD95] ENDPOINT_ORDER, not the ids
        self.assertEqual({e: i.judged for e, i in influence.items()},
                         {EP_A: True, EP_B: True, EP_C: True, EP_D: False, EP_E: False})
        self.assertTrue(report.verdict("b").passes)
        for entry in influence.values():
            self.assertEqual(entry.verdicts["b"], {"without": True, "flips": False})
        lone_rng = random.Random(44)
        lone, lone_rates = endpoint_set(lone_rng, {EP_A: ["new", "resumed"] * 8})
        (only,) = influence_of(run(lone, invoice(lone, lone_rates, TRUE_C, T0 + 200 * H), lone_rates)).values()
        self.assertEqual((only.endpoint, only.judged), (EP_A, False))  # scored in-sample, and still listed
        self.assertEqual(only.verdicts, {key: {"without": None, "flips": False} for key in rc.INFLUENCE_VERDICTS})
        self.assertEqual(run([], [], RATES, c=TRUE_C).influence, ())


class RevisionsTest(unittest.TestCase):
    """PROTOCOL 7 [M6], descriptive: whether each endpoint's 24 h read revised its 2 h read."""

    D = T0 + 6 * H  # every endpoint's confirmed deletion

    def setUp(self):
        self.sessions = spaced_run("run-aaaa", EP_A, 1) + spaced_run("run-bbbb", EP_B, 1) + spaced_run("run-cccc", EP_C, 1)
        self.rates = {f"run-{e[-4:]}": RATES for e in (EP_A, EP_B, EP_C)}

    def reads(self, endpoint, *pairs):
        return [bill(endpoint, T0, usd, read_wall=wall, source=f"{endpoint[-4:]}-{wall:.0f}.json") for wall, usd in pairs]

    def test_the_settled_read_is_compared_with_the_preview(self):
        reads = (self.reads(EP_A, (self.D + 1 * H, 0.01), (self.D + 3 * H, 0.012), (self.D + 25 * H, 0.013))
                 + self.reads(EP_B, (self.D + 3 * H, 0.012), (self.D + 26 * H, 0.012))
                 + self.reads(EP_C, (self.D + 3 * H, 0.012)))
        bills = rc.latest_bills(reads)
        report = run(self.sessions, bills, self.rates, c=TRUE_C, reads=reads,
                     deleted_walls={EP_A: self.D, EP_B: self.D, EP_C: self.D})
        revisions = {r.endpoint_id: r for r in report.revisions}
        a, b, c = revisions[EP_A], revisions[EP_B], revisions[EP_C]
        # The 1 h read is no preview: the preview is the first read at least BILL_SETTLE_S after the deletion.
        self.assertEqual((a.preview_read_wall, a.settled_read_wall, a.revised, a.buckets_changed),
                         (self.D + 3 * H, self.D + 25 * H, True, 1))
        self.assertEqual((b.revised, b.buckets_changed, b.arm), (False, 0, "E3"))
        self.assertEqual((c.revised, c.note), (None, "no settled (24 h) read stored"))
        self.assertTrue(any("revised the 2 h read for 1 of 2 endpoint(s) with both reads (3 in scope)" in n
                            for n in report.notes))

    def test_a_bucket_in_one_read_only_and_a_missing_deletion(self):
        extra = bill(EP_A, T0 + H, 0.002, read_wall=self.D + 25 * H, source=f"aaaa-{self.D + 25 * H:.0f}.json")
        reads = self.reads(EP_A, (self.D + 3 * H, 0.012), (self.D + 25 * H, 0.012)) + [extra]
        report = run(self.sessions, rc.latest_bills(reads), self.rates, c=TRUE_C, reads=reads,
                     deleted_walls={EP_A: self.D})
        revisions = {r.endpoint_id: r for r in report.revisions}
        self.assertEqual((revisions[EP_A].revised, revisions[EP_A].buckets_changed), (True, 1))
        self.assertEqual((revisions[EP_B].revised, revisions[EP_B].note),
                         (None, "no confirmed deletion (deleted_walls has no entry)"))
        self.assertEqual(run(self.sessions, [], self.rates, c=TRUE_C).revisions[0].note,
                         "no confirmed deletion (deleted_walls has no entry)")

    def test_reads_come_from_the_stored_bill_files(self):
        with tempfile.TemporaryDirectory() as d:
            for name, wall, usd in (("p.json", self.D + 3 * H, 0.010), ("s.json", self.D + 25 * H, 0.011)):
                write_private(d, name, wall, [record("2026-12-10T09:00:00Z", "2026-12-10T10:00:00Z", usd)],
                              run_id="run-aaaa")
            reads = rc.load_bills([d], latest_only=False)
        (revision, *_) = run(self.sessions, rc.latest_bills(reads), self.rates, c=TRUE_C, reads=reads,
                             deleted_walls={EP_A: self.D}).revisions
        self.assertEqual((revision.endpoint_id, revision.revised), (EP_A, True))


class PriceScaleTest(unittest.TestCase):
    """PROTOCOL 7 [M6], descriptive: billed GPU USD against catalog rate x modelled seconds."""

    def test_a_uniform_rate_difference_shows_in_the_price_scale_and_is_not_corrected(self):
        a, b = spaced_run("run-aaaa", EP_A, 4), spaced_run("run-bbbb", EP_B, 4)
        rates = {"run-aaaa": RATES, "run-bbbb": RATES}
        bills = invoice(a + b, rates, TRUE_C, T0 + 400 * H)
        exact = run(a + b, bills, rates, c=TRUE_C).price_scale
        self.assertEqual((exact.start_def, exact.groups), ("b", 8))
        self.assertAlmostEqual(exact.scale, 1.0, places=12)
        self.assertAlmostEqual(exact.modelled_s, 8 * 37.0)
        dearer = [dataclasses.replace(r, gpu_usd=r.gpu_usd * 1.05) for r in bills]
        report = run(a + b, dearer, rates, c=TRUE_C)
        self.assertAlmostEqual(report.price_scale.scale, 1.05, places=12)
        self.assertAlmostEqual(report.price_scale.billed_usd, 1.05 * report.price_scale.modelled_usd)
        self.assertFalse(report.verdict("b").passes)  # reported, never corrected: 5% fails the tolerance
        self.assertTrue(any("price scale (descriptive, never corrected)" in n and "1.0500" in n for n in report.notes))
        empty = run([], [], rates, c=TRUE_C).price_scale
        self.assertEqual((empty.groups, empty.scale), (0, None))


class ColdPullScoreTest(unittest.TestCase):
    """PROTOCOL 3.7 [AD6], descriptive: groups holding a COLD_PULL session scored with the pull billed."""

    def make(self, pull=30.0):
        def first_label(k, seq):
            return label(seq, "COLD_PULL", initializing=pull) if k == 1 else None

        rng = random.Random(121)
        sessions, rates = endpoint_set(rng, {EP_A: ["new"] * 3, EP_B: ["new"] * 3}, first_labels={EP_A: first_label})
        return sessions, rates

    def test_a_pull_billed_session_fits_with_billed_start_b_pull(self):
        sessions, rates = self.make()
        pulled = next(s for s in sessions if s.start_label == "COLD_PULL")
        bills = invoice(sessions, rates, TRUE_C, T0 + 200 * H, extra={pulled.session_id: 30.0})  # RunPod billed the pull
        report = run(sessions, bills, rates, c=TRUE_C)
        (score,) = report.cold_pull_scores
        self.assertEqual((score.endpoint_id, score.cold_pull_sessions, score.session_ids, score.pull_s),
                         (EP_A, (pulled.session_id,), (pulled.session_id,), 30.0))
        self.assertAlmostEqual(score.billed_usd - score.predicted_usd, 30.0 * A40)
        self.assertAlmostEqual(score.error_frac, 30.0 * A40 / score.billed_usd)
        self.assertAlmostEqual(score.error_frac_pull, 0.0, places=12)
        self.assertEqual((score.crash_restart, score.unpriced, score.note), (False, False, None))
        self.assertTrue(any("1 bucket group(s) holding a COLD_PULL session" in n for n in report.notes))
        self.assertEqual({s.start_def for s in report.sessions}, {"a", "b"})  # b_pull is a score, not a definition

    def test_the_pull_billed_score_has_its_own_cross_fitted_fit_ad145(self):
        """[AD145] When billed pulls are common, the plain cross-fitted c_new absorbs them, so adding pull_s
        on top of the plain fold constants counted each pull twice. The pull-billed score now has its own
        cross-fitted fit, in which each COLD_PULL session's predicted seconds include pull_s: it scores
        the billed pulls exactly, and its c_new is reported next to the plain one."""
        def pulls(k, seq):
            return label(seq, "COLD_PULL", initializing=90.0) if k % 2 == 0 else None  # half the starts pull 90 s

        rng = random.Random(122)
        plan = {EP_A: ["new"] * 6, EP_B: ["new"] * 6, EP_C: ["new"] * 6, EP_D: ["new"] * 6}
        sessions, rates = endpoint_set(rng, plan, first_labels={e: pulls for e in plan})
        extra = {s.session_id: 90.0 for s in sessions if s.start_label == "COLD_PULL"}  # RunPod billed every pull
        report = run(sessions, invoice(sessions, rates, TRUE_C, T0 + 200 * H, rng=rng, noise_s=0.3, extra=extra),
                     rates, n_boot=50)
        scores = report.cold_pull_scores
        self.assertEqual(len(scores), 12)
        for score in scores:
            with self.subTest(group=score.session_ids):
                self.assertAlmostEqual(score.error_frac_pull, 0.0, delta=0.01)  # no double count
                self.assertGreater(score.error_frac, 0.05)  # the plain score misses the billed pull
                self.assertGreater(score.c_new_s, 30.0)  # the plain fit's c_new absorbed the pulls
                self.assertAlmostEqual(score.c_new_pull_s, TRUE_C[0], delta=0.5)
        self.assertTrue(any("own cross-fitted fit" in n and "[AD145]" in n for n in report.notes))
        given = run(sessions, report_bills(report, sessions, rates, extra), rates, c=TRUE_C).cold_pull_scores
        self.assertEqual({(sc.c_new_s, sc.c_new_pull_s) for sc in given}, {(TRUE_C[0], TRUE_C[0])})  # nothing fitted

    def test_an_unknown_pull_time_is_not_guessed(self):
        sessions, rates = self.make(pull=-1.0)  # a malformed initialising mid
        report = run(sessions, invoice(sessions, rates, TRUE_C, T0 + 200 * H), rates, c=TRUE_C)
        (score,) = report.cold_pull_scores
        self.assertEqual((score.pull_s, score.predicted_pull_usd, score.error_frac_pull), (None, None, None))
        self.assertIsNotNone(score.predicted_usd)
        self.assertIn("cannot be priced with the pull billed", score.note)


def report_bills(report, sessions, rates, extra):
    """Bills billed exactly by the session model with TRUE_C plus `extra` (no noise)."""
    return invoice(sessions, rates, TRUE_C, T0 + 200 * H, extra=extra)


class OlsOrderTest(unittest.TestCase):
    """PROTOCOL 7 [M6]: the OLS points are ordered by (arm, model, run start time, bucket hour), so
    the public export, whose ids are pseudonyms, reproduces the bootstrap CIs."""

    def test_pseudonymised_ids_give_the_same_ols_and_cis(self):
        rng = random.Random(101)
        plan = {EP_A: ["new", "resumed"] * 6, EP_B: ["new", "resumed"] * 6, EP_C: ["new"] * 10}
        sessions, rates = endpoint_set(rng, plan)
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.4)
        meta = {f"run-{e[-4:]}": {"arm": "E3", "model": model, "start_wall": T0 - 600.0 + k}
                for k, (e, model) in enumerate(((EP_A, "schnell"), (EP_B, "qwen"), (EP_C, "krea")))}
        report = run(sessions, bills, rates, c=TRUE_C, run_meta=meta, n_boot=300)
        # The export renames endpoints and runs; here the pseudonyms sort in the reverse order.
        endpoints = {EP_A: "bench-endpoint-zzzz", EP_B: "bench-endpoint-yyyy", EP_C: "bench-endpoint-xxxx"}
        runs = {"run-aaaa": "run-p3", "run-bbbb": "run-p2", "run-cccc": "run-p1"}
        renamed = [dataclasses.replace(s, endpoint_id=endpoints[s.endpoint_id], run_id=runs[s.run_id],
                                       session_id=s.session_id.replace(s.run_id, runs[s.run_id])) for s in sessions]
        public = run(renamed, [dataclasses.replace(b, endpoint_id=endpoints[b.endpoint_id]) for b in bills],
                     {runs[r]: v for r, v in rates.items()}, c=TRUE_C, run_meta={runs[r]: v for r, v in meta.items()},
                     n_boot=300)
        for d in ("a", "b"):
            with self.subTest(start_def=d):
                self.assertIsNotNone(report.verdict(d).ols.slope_ci)
                self.assertEqual(public.verdict(d).ols, report.verdict(d).ols)
        # Without run_meta the runs' own earliest billed starts order them, which the export also keeps.
        self.assertEqual(run(renamed, [dataclasses.replace(b, endpoint_id=endpoints[b.endpoint_id]) for b in bills],
                             {runs[r]: v for r, v in rates.items()}, c=TRUE_C, n_boot=300).verdict("b").ols,
                         run(sessions, bills, rates, c=TRUE_C, n_boot=300).verdict("b").ols)

    def test_the_point_order_is_what_the_bootstrap_depends_on(self):
        rng = random.Random(102)
        xs = [rng.uniform(20, 200) for _ in range(12)]
        ys = [x * 1.01 + rng.uniform(-3, 3) for x in xs]
        forward = stats.ols_bootstrap_ci(xs, ys, n_boot=200, seed=0)
        backward = stats.ols_bootstrap_ci(xs[::-1], ys[::-1], n_boot=200, seed=0)
        self.assertNotEqual(forward, backward)  # so the order must not depend on ids the export renames
        self.assertEqual(rc.OLS_POINT_ORDER, ("arm", "model", "run start time", "bucket hour"))


def relabelled(value, names):
    """value (plain JSON data) with every endpoint id replaced by its pseudonym, in strings and keys,
    as analysis and the export see them."""
    if isinstance(value, dict):
        return {relabelled(k, names): relabelled(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [relabelled(v, names) for v in value]
    if isinstance(value, str):
        for raw, pseudonym in names.items():
            value = value.replace(raw, pseudonym)
        return value
    return value


# (endpoint, run, arm, model, GPU, kinds, run_start offset in s). ENDPOINT_ORDER sorts them by arm, model
# and run start: neither the ids nor the pseudonyms below sort that way.
ORDERED_RUNS = (
    ("bench-endpoint-p01", "run-01", "E3", "schnell", "NVIDIA A40", ["new"] * 4 + ["resumed"] * 3, 50),
    ("bench-endpoint-p02", "run-02", "E3", "krea", "NVIDIA A40", ["new"] * 4 + ["resumed"] * 3, 40),
    ("bench-endpoint-p03", "run-03", "E3", "qwen", "NVIDIA A40", ["new"] * 6, 30),
    ("bench-endpoint-p04", "run-04", "E3", "hidream", "NVIDIA A40", ["new"] * 6, 20),
    ("bench-endpoint-p05", "run-05", "E2", "schnell", "NVIDIA A40", ["new"] * 6, 90),
    ("bench-endpoint-p06", "run-06", "E2", "krea", "NVIDIA A40", ["new"] * 6, 80),
    ("bench-endpoint-p07", "run-07", "E2", "qwen", "NVIDIA A40", ["new"] * 6, 70),
    ("bench-endpoint-p08", "run-08", "E4", "schnell", "NVIDIA L40S", ["new"] * 6, 10),
    ("bench-endpoint-p09", "run-09", "E4", "krea", "NVIDIA L40S", ["new"] * 6, 5),
    ("bench-endpoint-p10", "run-10", "E4", "qwen", "NVIDIA L40S", ["new"] * 6, 1),
    ("bench-endpoint-p11", "run-11", "E3", "schnell", "NVIDIA A40", ["new"] * 6, 5),  # E3 schnell's re-attempt
)
P = {spec[0][-3:]: spec[0] for spec in ORDERED_RUNS}  # "p01" -> "bench-endpoint-p01"
# (arm, model, start) order: E2 krea, qwen, schnell; E3 hidream, krea, qwen, schnell (p11 started before p01); E4.
ENDPOINT_ORDERED = [P[k] for k in ("p06", "p07", "p05", "p04", "p02", "p03", "p11", "p01", "p09", "p10", "p08")]
CRASHED = {P["p03"]: 2, P["p06"]: 3}
PULLED = {P["p04"]: 1, P["p08"]: 2}


def ordered_dataset(seed=131, extra_s=None):
    """Eleven endpoints over E2, E3 and E4, two GPU types and four models, with crash restarts, COLD_PULL
    sessions, two in-sample endpoints (p01 and p02 hold 3 resumed sessions each, too few for the other's
    fold), a preview and a settled read per endpoint (some revised), and run_meta. extra_s maps an
    endpoint to seconds billed per session that the model does not explain."""
    rng = random.Random(seed)
    sessions, rates, meta = [], {}, {}
    for n, (endpoint, run_id, arm, model, gpu, kinds, offset) in enumerate(ORDERED_RUNS):
        def first_label(k, seq, endpoint=endpoint):
            if CRASHED.get(endpoint) == k:
                return crash_label(seq)
            if PULLED.get(endpoint) == k:
                return label(seq, "COLD_PULL", initializing=30.0)
            return None

        sessions += kind_run(rng, run_id, endpoint, kinds, worker=f"worker-{n:02d}", gpu=gpu, arm=arm,
                             first_label=first_label)
        rates[run_id] = RATES
        meta[run_id] = {"arm": arm, "model": model, "start_wall": T0 - 3600.0 + offset}
    extra = {s.session_id: (extra_s or {}).get(s.endpoint_id, 0.0) for s in sessions}
    extra.update({s.session_id: 40.0 for s in sessions if s.crash_restart})  # failed boots billed as runs
    deleted = T0 + 40 * H
    final = invoice(sessions, rates, TRUE_C, deleted + 25 * H, rng=rng, noise_s=0.2, extra=extra)
    revised = {P["p02"], P["p07"], P["p10"]}
    reads = ([dataclasses.replace(r, read_wall=deleted + 3 * H, gpu_usd=r.gpu_usd * (0.98 if r.endpoint_id in revised else 1.0),
                                  source=f"{r.endpoint_id}--preview.json") for r in final]
             + [dataclasses.replace(r, source=f"{r.endpoint_id}--settled.json") for r in final])
    walls = {spec[0]: deleted for spec in ORDERED_RUNS}
    return sessions, rates, meta, reads, walls


def renamed(names, sessions, reads, walls):
    """What the public export gives reconcile: the same data with pseudonymised endpoint ids (in the
    bill file names too); run ids, times and amounts unchanged."""
    def source(text):
        for raw, pseudonym in names.items():
            text = text if text is None else text.replace(raw, pseudonym)
        return text

    return ([dataclasses.replace(s, endpoint_id=names[s.endpoint_id]) for s in sessions],
            [dataclasses.replace(r, endpoint_id=names[r.endpoint_id], source=source(r.source)) for r in reads],
            {names[e]: w for e, w in walls.items()})


class EndpointOrderTest(unittest.TestCase):
    """[AD95] The public export reproduces numbers.json exactly, list order included. Every per-endpoint
    list and joined reason string is ordered by ENDPOINT_ORDER: (arm, model, the endpoint's first
    run_start wall, the bucket hour where there is one), the endpoint id only as the final tie-break.
    So relabelling the endpoint ids, as the export's pseudonyms do, changes nothing but the ids."""

    # A pseudonym per endpoint, shuffled so that neither their order nor the ids' is ENDPOINT_ORDER.
    NAMES = {spec[0]: f"pseudo-ep-{k:02d}" for spec, k in zip(ORDERED_RUNS, random.Random(5).sample(range(11), 11))}

    def pair(self, settled_out=(), extra_s=None):
        sessions, rates, meta, reads, walls = ordered_dataset(extra_s=extra_s)
        settled = {spec[1] for spec in ORDERED_RUNS} - set(settled_out)
        kw = dict(run_meta=meta, settled_runs=settled, n_boot=200)
        private = run(sessions, rc.latest_bills(reads), rates, reads=reads, deleted_walls=walls, **kw)
        public_sessions, public_reads, public_walls = renamed(self.NAMES, sessions, reads, walls)
        public = run(public_sessions, rc.latest_bills(public_reads), rates, reads=public_reads,
                     deleted_walls=public_walls, **kw)
        return private, public

    def test_the_data_tests_something(self):
        self.assertEqual(rc.ENDPOINT_ORDER, ("arm", "model", "first run start time", "bucket hour", "endpoint id"))
        self.assertNotEqual(sorted(ENDPOINT_ORDERED), ENDPOINT_ORDERED)
        self.assertNotEqual(sorted(ENDPOINT_ORDERED, key=self.NAMES.get), ENDPOINT_ORDERED)
        self.assertNotEqual(sorted(ENDPOINT_ORDERED, key=self.NAMES.get), sorted(ENDPOINT_ORDERED))

    def test_every_list_follows_endpoint_order(self):
        private, _ = self.pair(settled_out=("run-05", "run-07"))
        for d in ("a", "b"):
            with self.subTest(start_def=d):
                self.assertEqual([e.endpoint_id for e in private.endpoints if e.start_def == d], ENDPOINT_ORDERED)
                groups = [g for g in private.groups if g.start_def == d]
                buckets = [b for b in private.buckets if b.start_def == d]
                for rows, hour in ((groups, lambda g: g.bucket_starts[0]), (buckets, lambda b: b.start)):
                    keys = [(ENDPOINT_ORDERED.index(r.endpoint_id), hour(r)) for r in rows]
                    self.assertEqual(keys, sorted(keys))  # by endpoint in ENDPOINT_ORDER, then bucket hour
                    self.assertEqual(list(dict.fromkeys(r.endpoint_id for r in rows)), ENDPOINT_ORDERED)
                runs = [r.session_id for r in private.runs if r.start_def == d]
                self.assertEqual(runs, [g.session_ids[0] for g in groups if g.evaluable and len(g.session_ids) == 1])
                self.assertEqual([s.endpoint_id for s in private.verdict(d).crash_scores], [P["p06"], P["p03"]])
        for verdict in (private.verdict("b"), private.c1_within_gpu):
            self.assertEqual([f.endpoint_id for f in verdict.folds], ENDPOINT_ORDERED)
        self.assertEqual(private.verdict("b").in_sample_endpoints, (P["p02"], P["p01"]))  # E3 krea, then E3 schnell
        self.assertEqual([i.endpoint for i in private.influence], ENDPOINT_ORDERED)
        self.assertEqual([r.endpoint_id for r in private.revisions], ENDPOINT_ORDERED)
        self.assertEqual([r.endpoint_id for r in private.revisions if r.revised], [P["p07"], P["p02"], P["p10"]])
        self.assertEqual([s.endpoint_id for s in private.cold_pull_scores], [P["p04"], P["p08"]])
        unsettled = [r for r in private.verdict("b").not_evaluable_reasons if "not settled" in r]
        self.assertEqual(unsettled, [f"endpoint {P['p07']} belongs to run run-07, whose bill is not settled (PROTOCOL 5.7)",
                                     f"endpoint {P['p05']} belongs to run run-05, whose bill is not settled (PROTOCOL 5.7)"])
        self.assertEqual(private.verdict("b").not_evaluable_reason, "; ".join(private.verdict("b").not_evaluable_reasons))

    def test_relabelled_ids_change_nothing_but_the_ids(self):
        """The whole report, as numbers.json takes it, is the same with pseudonyms: every list in the same
        order, every joined reason string and note the same text, and the fitted constants, scores and
        bootstrap CIs the same to the last bit."""
        cases = {"two runs unsettled": dict(settled_out=("run-05", "run-07")),
                 "every run settled, one endpoint billed 10 s a session more": dict(extra_s={P["p09"]: 10.0})}
        for case, kw in cases.items():
            with self.subTest(case=case):
                private, public = self.pair(**kw)
                self.assertEqual(relabelled(private.to_dict(), self.NAMES), public.to_dict())
        private, public = self.pair(extra_s={P["p09"]: 10.0})
        self.assertEqual(private.verdict("b").passes, False)  # the second case has flips to name in the notes
        self.assertEqual(influence_of(private)[P["p09"]].verdicts["b"], {"without": True, "flips": True})
        (note,) = [n for n in private.notes if n.startswith("influence (descriptive)")]
        self.assertIn(f"without {P['p09']}: C1 (b) passes=True", note)
        self.assertIn(f"without {self.NAMES[P['p09']]}: C1 (b) passes=True", " ".join(public.notes))
        self.assertEqual(private.c, public.c)

    def test_without_run_meta_the_first_pickups_order_the_endpoints(self):
        """With no run_meta the arm comes from the sessions, the model is unknown and the start is each
        endpoint's earliest first pickup, which the export also keeps: relabelling still changes nothing."""
        starts = {EP_A: T0 + 2400.0, EP_B: T0 + 1200.0, EP_C: T0 + 600.0, EP_D: T0 + 1800.0}
        sessions = [s for e, start in starts.items() for s in spaced_run(f"run-{e[-4:]}", e, 3, start=start)]
        rates = {f"run-{e[-4:]}": RATES for e in starts}
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=random.Random(3), noise_s=0.2)
        names = {EP_A: "pseudo-ep-4", EP_B: "pseudo-ep-3", EP_C: "pseudo-ep-1", EP_D: "pseudo-ep-2"}
        private = run(sessions, bills, rates)
        public_sessions, public_bills, _ = renamed(names, sessions, bills, {})
        public = run(public_sessions, public_bills, rates)
        self.assertEqual([e.endpoint_id for e in private.endpoints if e.start_def == "b"], [EP_C, EP_B, EP_D, EP_A])
        self.assertEqual(relabelled(private.to_dict(), names), public.to_dict())


class WithinGpuTest(unittest.TestCase):
    """PROTOCOL 7 (descriptive): (b) with each fold fitted only on endpoints of the same GPU type."""

    def test_the_within_gpu_check_differs_when_l40s_has_another_constant(self):
        rng = random.Random(91)
        a40, l40s = (EP_A, EP_B, EP_C), (EP_D, EP_E, EP_F)
        sessions, rates = endpoint_set(rng, {e: ["new"] * 10 for e in a40 + l40s},
                                       arms={**dict.fromkeys(a40, "E2"), **dict.fromkeys(l40s, "E4")},
                                       gpus=dict.fromkeys(l40s, "NVIDIA L40S"))
        bills = (invoice([s for s in sessions if s.endpoint_id in a40], rates, (2.0, 1.5), T0 + 400 * H, rng=rng,
                         noise_s=0.3)
                 + invoice([s for s in sessions if s.endpoint_id in l40s], rates, (8.0, 1.5), T0 + 400 * H, rng=rng,
                           noise_s=0.3))
        report = run(sessions, bills, rates)
        vb, vw = report.verdict("b"), report.c1_within_gpu
        pooled, within = ({f.endpoint_id: f for f in v.folds} for v in (vb, vw))
        for endpoint, gpu, true_c in [(e, "NVIDIA A40", 2.0) for e in a40] + [(e, "NVIDIA L40S", 8.0) for e in l40s]:
            with self.subTest(endpoint=endpoint):
                self.assertEqual((within[endpoint].gpu_types, within[endpoint].fallback), ((gpu,), ()))
                self.assertEqual(within[endpoint].n_sessions[cm.NEW_PROCESS], 20)  # the two others on its type
                self.assertEqual(within[endpoint].n_endpoints[cm.NEW_PROCESS], 2)
                self.assertAlmostEqual(within[endpoint].c.new_process, true_c, delta=0.3)
                self.assertEqual(pooled[endpoint].n_sessions[cm.NEW_PROCESS], 50)
                self.assertTrue(3.0 < pooled[endpoint].c.new_process < 7.0)  # one constant for two GPU types
        self.assertEqual((vb.evaluable, vb.passes), (True, False))  # the shared constant fails out of sample
        self.assertGreater(vb.max_abs_error_frac, 0.01)
        self.assertEqual((vw.evaluable, vw.passes, vw.judged_endpoints), (True, True, 6))
        self.assertLess(vw.max_abs_error_frac, 0.01)
        self.assertEqual((vw.basis, vw.cross_fitted, vw.c), (rc.BASIS_WITHIN_GPU, True, None))
        self.assertTrue(any("within GPU type" in n and "passes=True" in n for n in report.notes))
        self.assertTrue(report.to_dict()["c1_within_gpu"]["passes"])
        # [AD94] Three endpoints per type: without any one of them its type's folds rest on one other
        # endpoint, so its arm has no judged endpoint within the type and the check is not evaluable.
        for endpoint, entry in influence_of(report).items():
            with self.subTest(influence=endpoint):
                self.assertEqual(entry.verdicts["within_gpu"], {"without": None, "flips": True})
                self.assertEqual(entry.verdicts["b"], {"without": False, "flips": False})
        # FlashBoot off in both arms, so no resume ran on either type, and the notes say so for each [M11].
        self.assertEqual([n for n in report.notes if "covers" in n],
                         [f"C1 (b) within GPU type: on {gpu} it covers new-process starts only (no resumed session ran on "
                          "that type; PROTOCOL 7)" for gpu in ("NVIDIA A40", "NVIDIA L40S")])

    def test_an_endpoint_alone_on_its_gpu_type_is_marked_in_the_within_gpu_check(self):
        rng = random.Random(92)
        plan = {EP_A: ["new", "resumed"] * 5, EP_B: ["new", "resumed"] * 5, EP_C: ["new", "resumed"] * 5,
                EP_D: ["new"] * 8}
        sessions, rates = endpoint_set(rng, plan, arms={EP_D: "E4"}, gpus={EP_D: "NVIDIA L40S"})
        bills = invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3)
        report = run(sessions, bills, rates)
        fold_d = next(f for f in report.c1_within_gpu.folds if f.endpoint_id == EP_D)
        self.assertEqual((fold_d.n_sessions, fold_d.fallback), ({cm.NEW_PROCESS: 0, cm.RESUMED: 0},
                                                                (cm.NEW_PROCESS, cm.RESUMED)))
        # c_new from the L40S pooled fit (D's own bills); c_resumed, which no L40S session has, from the
        # pooled fit over every endpoint.
        self.assertEqual(fold_d.fallback_from, {cm.NEW_PROCESS: "pooled:NVIDIA L40S", cm.RESUMED: rc.POOLED})
        self.assertEqual(fold_d.c.resumed, report.c.resumed)
        self.assertIn(EP_D, report.c1_within_gpu.in_sample_endpoints)  # so it is not judged within its type
        self.assertNotIn(EP_D, report.verdict("b").in_sample_endpoints)  # across types it rests on 30 sessions
        self.assertEqual(next(f for f in report.folds if f.endpoint_id == EP_D).fallback, ())
        xfit = rc.cross_fit(cm.price_sessions(sessions, rates, None, "b", 0.0), bills, within_gpu=True)
        self.assertTrue(xfit.within_gpu)
        self.assertEqual(set(xfit.pooled_by_gpu), {"NVIDIA A40", "NVIDIA L40S"})
        self.assertFalse(xfit.pooled_by_gpu["NVIDIA L40S"].identified_resumed)
        self.assertEqual([f.c for f in xfit.folds], [f.c for f in report.c1_within_gpu.folds])

    def test_two_endpoints_on_a_gpu_type_are_too_few_for_its_within_gpu_folds(self):
        # [M6] within the type each fold rests on one other endpoint, fewer than FOLD_MIN_ENDPOINTS
        rng = random.Random(94)
        a40, l40s = (EP_A, EP_B, EP_C), (EP_D, EP_E)
        sessions, rates = endpoint_set(rng, {e: ["new"] * 8 for e in a40 + l40s},
                                       arms={**dict.fromkeys(a40, "E2"), **dict.fromkeys(l40s, "E4")},
                                       gpus=dict.fromkeys(l40s, "NVIDIA L40S"))
        report = run(sessions, invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3), rates)
        within = {f.endpoint_id: f for f in report.c1_within_gpu.folds}
        for endpoint in l40s:
            with self.subTest(endpoint=endpoint):
                self.assertEqual((within[endpoint].n_sessions[cm.NEW_PROCESS], within[endpoint].n_endpoints[cm.NEW_PROCESS]),
                                 (8, 1))
                self.assertEqual(within[endpoint].fallback_from, {cm.NEW_PROCESS: "pooled:NVIDIA L40S"})
                self.assertIn(endpoint, report.c1_within_gpu.in_sample_endpoints)
        self.assertEqual([within[e].fallback for e in a40], [(), (), ()])  # two others on A40
        self.assertEqual(report.verdict("b").in_sample_endpoints, ())  # across types every fold rests on 4 endpoints

    def test_on_l40s_the_check_covers_new_process_starts_only_and_says_so(self):
        # [M11] E4 runs FlashBoot off, so no L40S session is a resume.
        rng = random.Random(93)
        a40, l40s = (EP_A, EP_B, EP_C), (EP_D, EP_E, EP_F)
        plan = {**{e: ["new", "resumed"] * 5 for e in a40}, **{e: ["new"] * 8 for e in l40s}}
        sessions, rates = endpoint_set(rng, plan, arms={**dict.fromkeys(a40, "E3"), **dict.fromkeys(l40s, "E4")},
                                       gpus=dict.fromkeys(l40s, "NVIDIA L40S"))
        report = run(sessions, invoice(sessions, rates, TRUE_C, T0 + 400 * H, rng=rng, noise_s=0.3), rates)
        notes = [n for n in report.notes if "covers" in n]
        self.assertEqual(notes, ["C1 (b) within GPU type: on NVIDIA L40S it covers new-process starts only (no resumed "
                                 "session ran on that type; PROTOCOL 7)"])
        preview = run([x for x in sessions if x.arm == "E4"], [], rates, scope="arm:E4")  # E4 alone says it too
        self.assertIn("on NVIDIA L40S it covers new-process starts only", " ".join(preview.notes))
        within = {f.endpoint_id: f for f in report.c1_within_gpu.folds}
        for endpoint in l40s:  # c_resumed is marked there, which no L40S session uses
            self.assertEqual(within[endpoint].fallback, (cm.RESUMED,))
            self.assertNotIn(endpoint, report.c1_within_gpu.in_sample_endpoints)


class ImportTest(unittest.TestCase):
    def test_a_number_too_large_for_a_float_is_no_number_ad148(self):
        """[AD148] The shared finite-number rule: a 310+-digit JSON integer is no number, never an
        OverflowError."""
        for value in (10 ** 400, -(10 ** 400), float("nan"), float("inf"), True, "1"):
            with self.subTest(value=type(value).__name__):
                self.assertIsNone(rc._num(value))
        self.assertEqual(rc._num(7), 7.0)

    def test_reconcile_imports_only_the_standard_library_and_harness_modules(self):
        tree = ast.parse(pathlib.Path(rc.__file__).read_text(encoding="utf-8"))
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
        self.assertEqual(rc.C1_ARMS_NEEDING_JUDGED, constants.CONFIRMATORY_ARMS)  # the module copy switched


if __name__ == "__main__":
    unittest.main()

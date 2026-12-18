"""Tests for s2zbench.workerstate (ARCHITECTURE "workerstate.py"; PROTOCOL 3.2, 3.6 and 6).

Grouped by decision: S1 (container clock, up), S2 (possibly billing, awake), S3 (status-unreliable
polls), AD3/AD36 (window decisions), AD7 (advancing clocks, ClockHistory, view(history=...)),
AD9 (initializing_started_ids), AD35 (THROTTLED never awake, confirmed_awake, AwakeFlags) and AD41
(sustained INITIALIZING stretches). Every id below is a placeholder; times are synthetic epoch
seconds chosen to be exact in binary.
"""

import ast
import dataclasses
import inspect
import math
import random
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from s2zbench import constants, workerstate
from s2zbench.clock import utc_iso
from s2zbench.workerstate import (
    DECISION_KEPT_ALIVE,
    DECISION_SCALED_DOWN,
    NO_CLOCK,
    NOT_UP,
    UP,
    AwakeFlags,
    ClockHistory,
    InitializingStretch,
    PollView,
    advancing,
    awake,
    clock_state,
    confirmed_awake,
    container_time,
    initializing_stretches,
    parse_started_at,
    possibly_billing,
    row_of,
    status_of,
    status_unreliable,
    sustained_initializing,
    view,
    window_decision,
)

MODULE_PATH = Path(workerstate.__file__)
T0 = 1_796_000_000.0  # placeholder epoch seconds (late 2026); exact in binary
LAG = constants.UPTIME_LAG_S
WINDOW = constants.ADVANCE_WINDOW_S
STRETCH = constants.INITIALIZING_STRETCH_S


def utc(*parts: int) -> float:
    return datetime(*parts, tzinfo=timezone.utc).timestamp()


def make_row(wid, status, ct=None, *, started=None, **extra):
    """A worker row; with `ct`, one whose container clock reads ct (startedAt = `started`, else
    ct - 100 s, and uptimeSeconds the difference), as the platform's "real" clock shows it."""
    row = {"id": wid, "status": status, "startedAt": None, "uptimeSeconds": None}
    if ct is not None:
        start = ct - 100.0 if started is None else started
        row["startedAt"] = utc_iso(start)
        row["uptimeSeconds"] = ct - start
    row.update(extra)
    return row


def build(rows, t, *, workers_max=1, bill_initializing=True, history=None, lag_s=LAG):
    return view(rows, t, workers_max=workers_max, bill_initializing=bill_initializing, lag_s=lag_s, history=history)


class Monitor:
    """Feeds polls as SpendGuard and the driver do: build the view with the run's ClockHistory,
    then record a usable poll in the history and in AwakeFlags."""

    def __init__(self, *, workers_max=1, bill_initializing=True):
        self.history = ClockHistory()
        self.flags = AwakeFlags()
        self.workers_max = workers_max
        self.bill_initializing = bill_initializing

    def poll(self, t, rows):
        pv = build(rows, t, workers_max=self.workers_max, bill_initializing=self.bill_initializing,
                   history=self.history)
        if pv.usable:
            self.history.record(pv.t, pv.rows)
            self.flags.record(pv)
        return pv


def flag_view(t, listed, awake_ids=(), *, ok=True, reliable=True):
    """A PollView listing `listed` (IDLE rows) with `awake_ids` awake, for AwakeFlags tests."""
    if not ok:
        return PollView(t=t, ok=False, reliable=False)
    rows = tuple({"id": wid, "status": "IDLE"} for wid in listed)
    return PollView(t=t, ok=True, reliable=reliable, rows=rows, awake_ids=tuple(awake_ids))


# ---------------------------------------------------------------------------------------------
# S1: the container clock and "up"


class ParseStartedAtTests(unittest.TestCase):
    """[S1] startedAt is an RFC 3339 / ISO 8601 date-time; anything else gives no clock."""

    MOMENT = utc(2026, 12, 10, 9, 30, 1)

    def test_utc_designator_in_either_case(self):
        for text in ("2026-12-10T09:30:01Z", "2026-12-10t09:30:01z", "2026-12-10 09:30:01Z"):
            self.assertEqual(parse_started_at(text), self.MOMENT, text)

    def test_offsets_are_applied(self):
        for text in (
            "2026-12-10T10:30:01+01:00",
            "2026-12-10T04:00:01-05:30",
            "2026-12-10T11:00:01+0130",
            "2026-12-10T10:30:01+01",
            "2026-12-10T09:30:01-00:00",
            "2026-12-10T09:30:01+00:00",
        ):
            self.assertEqual(parse_started_at(text), self.MOMENT, text)

    def test_a_string_without_a_zone_is_utc_not_local_time(self):
        self.assertEqual(parse_started_at("2026-12-10T09:30:01"), self.MOMENT)

    def test_fractions_of_any_length_and_a_comma(self):
        self.assertEqual(parse_started_at("2026-12-10T09:30:01.5Z"), self.MOMENT + 0.5)
        self.assertEqual(parse_started_at("2026-12-10T09:30:01,25Z"), self.MOMENT + 0.25)
        self.assertAlmostEqual(parse_started_at("2026-12-10T09:30:01.123456789Z"), self.MOMENT + 0.123456789, places=6)

    def test_minutes_without_seconds(self):
        self.assertEqual(parse_started_at("2026-12-10T09:30Z"), self.MOMENT - 1)

    def test_surrounding_whitespace_is_ignored(self):
        self.assertEqual(parse_started_at("  2026-12-10T09:30:01Z\n"), self.MOMENT)

    def test_the_harness_own_utc_format_round_trips(self):
        for ts in (T0, T0 + 0.125, T0 + 3599.5):
            self.assertEqual(parse_started_at(utc_iso(ts)), ts)

    def test_null_numbers_booleans_and_other_types_are_none(self):
        for value in (None, 0, 1_796_000_000, 1.5, True, False, b"2026-12-10T09:30:01Z", [], {}):
            self.assertIsNone(parse_started_at(value), repr(value))

    def test_unparseable_or_impossible_strings_are_none(self):
        for text in (
            "",
            "   ",
            "yesterday",
            "2026-12-10",  # a date is not a time
            "2026-13-01T00:00:00Z",
            "2026-02-30T00:00:00Z",
            "2026-12-10T24:00:00Z",
            "2026-12-10T09:60:00Z",
            "2026-12-10T09:30:60Z",  # leap seconds are not accepted
            "2026-12-10T09:30:01+24:00",
            "2026-12-10T09:30:01+01:60",
            "2026-12-10T09:30:01+01:00:00",
            "2026-12-10T09:30:01.Z",
            "2026-12-10T09:30:01ZZ",
            "20261210T093001Z",  # basic format
            "2026-W50-4T09:30:01",  # week date
            "٢٠٢٦-12-10T09:30:01Z",  # non-ASCII digits
            "0000-01-01T00:00:00Z",
        ):
            self.assertIsNone(parse_started_at(text), text)


class ContainerTimeTests(unittest.TestCase):
    """[S1] container time = startedAt + uptimeSeconds, only when both are present and valid."""

    def row(self, started=utc_iso(T0), uptime=42):
        return {"id": "w1", "status": "RUNNING", "startedAt": started, "uptimeSeconds": uptime}

    def test_both_fields(self):
        self.assertEqual(container_time(self.row()), T0 + 42)
        self.assertEqual(container_time(self.row(uptime=42.5)), T0 + 42.5)
        self.assertEqual(container_time(self.row(uptime=0)), T0)

    def test_one_field_alone_is_no_clock(self):
        self.assertIsNone(container_time(self.row(uptime=None)))
        self.assertIsNone(container_time(self.row(started=None)))
        self.assertIsNone(container_time({"id": "w1", "uptimeSeconds": 42}))
        self.assertIsNone(container_time({"id": "w1", "startedAt": utc_iso(T0)}))

    def test_a_malformed_uptime_never_invents_a_clock(self):
        for uptime in (-1, -0.5, True, False, "42", math.nan, math.inf, -math.inf, 10**400, [42], {"s": 42}):
            self.assertIsNone(container_time(self.row(uptime=uptime)), repr(uptime))

    def test_an_unparseable_start_is_no_clock(self):
        for started in ("garbage", 1_796_000_000, "2026-12-10"):
            self.assertIsNone(container_time(self.row(started=started)), repr(started))

    def test_a_value_that_is_not_a_mapping_is_a_row_with_no_fields(self):
        for row in (None, "row", 7, ["id", "w1"], ("w1",)):
            self.assertIsNone(container_time(row), repr(row))


class ClockStateTests(unittest.TestCase):
    """[S1] up = container time >= t_poll - UPTIME_LAG_S."""

    def test_up_at_the_boundary_and_not_up_just_past_it(self):
        row = make_row("w1", "IDLE", ct=T0)
        self.assertEqual(clock_state(row, T0 + LAG), UP)
        self.assertEqual(clock_state(row, T0 + LAG + 0.5), NOT_UP)
        self.assertEqual(clock_state(row, T0 - 10), UP)  # a clock ahead of the client is up

    def test_no_clock(self):
        self.assertEqual(clock_state(make_row("w1", "RUNNING"), T0), NO_CLOCK)
        self.assertEqual(clock_state(None, T0), NO_CLOCK)

    def test_the_default_lag_is_the_constant_and_a_custom_lag_applies(self):
        self.assertEqual(LAG, 45.0)
        row = make_row("w1", "IDLE", ct=T0)
        self.assertEqual(clock_state(row, T0 + 10, lag_s=10.0), UP)
        self.assertEqual(clock_state(row, T0 + 10.5, lag_s=10.0), NOT_UP)
        self.assertEqual(clock_state(row, T0, lag_s=0), UP)

    def test_bad_arguments_raise(self):
        row = make_row("w1", "IDLE", ct=T0)
        with self.assertRaises(ValueError):
            clock_state(row, math.nan)
        with self.assertRaises(TypeError):
            clock_state(row, True)
        with self.assertRaises(TypeError):
            clock_state(row, "1796000000")
        with self.assertRaises(ValueError):
            clock_state(row, T0, lag_s=-1.0)


class StatusOfTests(unittest.TestCase):
    def test_stripped_and_upper_cased(self):
        self.assertEqual(status_of({"status": " running "}), "RUNNING")
        self.assertEqual(status_of({"status": "Idle"}), "IDLE")
        self.assertEqual(status_of({"status": ""}), "")

    def test_missing_or_not_a_string_is_none(self):
        for row in ({}, {"status": None}, {"status": 3}, {"status": ["RUNNING"]}, None, "RUNNING", 5):
            self.assertIsNone(status_of(row), repr(row))


# ---------------------------------------------------------------------------------------------
# S2 and AD35: possibly billing


class PossiblyBillingTests(unittest.TestCase):
    """[S2, AD35] The spend rules' row class."""

    T = T0 + 100
    UP_CT = T0 + 80  # 20 s old: up
    STALE_CT = T0 + 10  # 90 s old: not up

    def billing(self, row, *, bill_initializing=True, **kwargs):
        return possibly_billing(row, self.T, bill_initializing=bill_initializing, **kwargs)

    def test_running_and_unhealthy_bill_whatever_the_clock(self):
        for status in ("RUNNING", "UNHEALTHY", " running "):
            self.assertTrue(self.billing(make_row("w1", status)), status)
            self.assertTrue(self.billing(make_row("w1", status, ct=self.STALE_CT)), status)

    def test_a_status_outside_the_known_set_is_never_assumed_free(self):
        self.assertTrue(self.billing(make_row("w1", "SUSPENDED")))
        self.assertTrue(self.billing(make_row("w1", "")))
        self.assertTrue(self.billing({"id": "w1"}))
        self.assertTrue(self.billing({"id": "w1", "status": 7}))
        self.assertTrue(self.billing(None))  # a row with no fields has no status

    def test_idle_bills_only_when_up(self):
        self.assertTrue(self.billing(make_row("w1", "IDLE", ct=self.UP_CT)))
        self.assertFalse(self.billing(make_row("w1", "IDLE", ct=self.STALE_CT)))
        self.assertFalse(self.billing(make_row("w1", "IDLE")))

    def test_throttled_bills_whenever_up_although_it_is_never_awake(self):
        row = make_row("w1", "THROTTLED", ct=self.UP_CT)
        self.assertTrue(self.billing(row))
        self.assertFalse(awake(row, earlier_container_time=self.UP_CT - 60))
        self.assertFalse(self.billing(make_row("w1", "THROTTLED", ct=self.STALE_CT)))
        self.assertFalse(self.billing(make_row("w1", "THROTTLED")))

    def test_initializing_bills_only_when_up_and_bill_initializing(self):
        up = make_row("w1", "INITIALIZING", ct=self.UP_CT)
        self.assertTrue(self.billing(up, bill_initializing=True))
        self.assertFalse(self.billing(up, bill_initializing=False))
        self.assertFalse(self.billing(make_row("w1", "INITIALIZING", ct=self.STALE_CT), bill_initializing=True))
        self.assertFalse(self.billing(make_row("w1", "INITIALIZING"), bill_initializing=True))
        self.assertFalse(self.billing(make_row("w1", " initializing ", ct=self.UP_CT), bill_initializing=False))

    def test_the_lag_passes_through(self):
        row = make_row("w1", "IDLE", ct=self.UP_CT)
        self.assertFalse(self.billing(row, lag_s=10.0))
        self.assertTrue(self.billing(row, lag_s=20.0))

    def test_bill_initializing_must_be_a_bool(self):
        with self.assertRaises(TypeError):
            possibly_billing(make_row("w1", "IDLE"), self.T, bill_initializing=1)


# ---------------------------------------------------------------------------------------------
# AD7 and AD35: advancing clocks and awake rows


class AdvancingTests(unittest.TestCase):
    """[AD7] advancing = container time greater than at the latest usable poll >= 40 s earlier."""

    def test_greater_is_advancing_equal_or_smaller_is_not(self):
        row = make_row("w1", "IDLE", ct=T0 + 30)
        self.assertTrue(advancing(row, T0))
        self.assertFalse(advancing(row, T0 + 30))
        self.assertFalse(advancing(row, T0 + 31))

    def test_unknown_on_either_side_is_not_advancing(self):
        self.assertFalse(advancing(make_row("w1", "IDLE", ct=T0 + 30), None))
        self.assertFalse(advancing(make_row("w1", "IDLE"), T0))
        self.assertFalse(advancing(None, T0))
        for earlier in (math.nan, True, "1796000000"):
            self.assertFalse(advancing(make_row("w1", "IDLE", ct=T0 + 30), earlier), repr(earlier))


class AwakeTests(unittest.TestCase):
    """[S2, AD7, AD35] awake: RUNNING, UNHEALTHY, unknown status, or IDLE with an advancing clock."""

    def test_running_unhealthy_and_unknown_statuses_are_awake_without_a_clock(self):
        for row in (make_row("w1", "RUNNING"), make_row("w1", "unhealthy"), make_row("w1", "SUSPENDED"),
                    {"id": "w1"}, make_row("w1", "")):
            self.assertTrue(awake(row, earlier_container_time=None), repr(row))

    def test_idle_is_awake_only_with_an_advancing_clock(self):
        self.assertTrue(awake(make_row("w1", "IDLE", ct=T0 + 40), earlier_container_time=T0))
        self.assertFalse(awake(make_row("w1", "IDLE", ct=T0), earlier_container_time=T0))
        self.assertFalse(awake(make_row("w1", "IDLE", ct=T0 + 40), earlier_container_time=None))
        self.assertFalse(awake(make_row("w1", "IDLE"), earlier_container_time=T0))

    def test_throttled_and_initializing_are_never_awake_even_when_advancing(self):
        for status in ("THROTTLED", "INITIALIZING", " throttled "):
            row = make_row("w1", status, ct=T0 + 40)
            self.assertTrue(advancing(row, T0))
            self.assertFalse(awake(row, earlier_container_time=T0), status)

    def test_up_alone_does_not_make_a_row_awake(self):
        """v0.5's first form (up and not INITIALIZING) is replaced: a fresh-looking clock that does
        not advance leaves an IDLE row asleep."""
        row = make_row("w1", "IDLE", ct=T0)
        self.assertEqual(clock_state(row, T0 + 1), UP)
        self.assertFalse(awake(row, earlier_container_time=T0))

    def test_earlier_container_time_is_a_required_keyword(self):
        with self.assertRaises(TypeError):
            awake(make_row("w1", "IDLE"))  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            awake(make_row("w1", "IDLE"), T0)  # type: ignore[misc]


class ClockHistoryTests(unittest.TestCase):
    """[AD7] earlier(id, t): the value at the latest recorded poll with t' <= t - 40 s."""

    def history(self):
        h = ClockHistory()
        h.record(T0, [make_row("w1", "IDLE", ct=T0 - 5)])
        h.record(T0 + 30, [make_row("w1", "IDLE", ct=T0 + 25)])
        h.record(T0 + 60, [make_row("w1", "IDLE", ct=T0 + 55)])
        return h

    def test_latest_poll_at_least_the_window_earlier_inclusive(self):
        h = self.history()
        self.assertIsNone(h.earlier("w1", T0 + WINDOW - 0.5))
        self.assertEqual(h.earlier("w1", T0 + WINDOW), T0 - 5)
        self.assertEqual(h.earlier("w1", T0 + 69.5), T0 - 5)
        self.assertEqual(h.earlier("w1", T0 + 70), T0 + 25)
        self.assertEqual(h.earlier("w1", T0 + 100), T0 + 55)
        self.assertEqual(h.earlier("w1", T0 + 10_000), T0 + 55)

    def test_a_poll_that_showed_no_clock_gives_none(self):
        h = self.history()
        h.record(T0 + 90, [make_row("w1", "IDLE")])
        self.assertEqual(h.earlier("w1", T0 + 129), T0 + 55)
        self.assertIsNone(h.earlier("w1", T0 + 130))

    def test_only_polls_that_list_the_id_are_entries(self):
        h = ClockHistory()
        h.record(T0, [make_row("w1", "IDLE", ct=T0 - 5)])
        h.record(T0 + 30, [make_row("w2", "IDLE", ct=T0)])
        h.record(T0 + 60, [make_row("w2", "IDLE", ct=T0 + 30)])
        self.assertEqual(h.earlier("w1", T0 + 100), T0 - 5)
        self.assertEqual(h.earlier("w2", T0 + 100), T0 + 30)
        self.assertIsNone(h.earlier("w3", T0 + 100))

    def test_rows_without_a_string_id_are_skipped_and_the_first_duplicate_counts(self):
        h = ClockHistory()
        h.record(T0, [
            {"id": 5, "status": "IDLE", "startedAt": utc_iso(T0 - 100), "uptimeSeconds": 90},
            {"status": "IDLE"},
            None,
            make_row("w1", "IDLE", ct=T0 - 7),
            make_row("w1", "IDLE", ct=T0 - 1),
        ])
        self.assertEqual(h.earlier("w1", T0 + WINDOW), T0 - 7)
        self.assertIsNone(h.earlier("5", T0 + WINDOW))
        self.assertIsNone(h.earlier(5, T0 + WINDOW))  # type: ignore[arg-type]
        self.assertIsNone(h.earlier(None, T0 + WINDOW))

    def test_accepts_a_workers_mapping_or_a_tuple(self):
        h = ClockHistory()
        h.record(T0, {"workers": [make_row("w1", "IDLE", ct=T0 - 1)], "summary": {}})
        h.record(T0 + 5, (make_row("w2", "IDLE", ct=T0 + 1),))
        self.assertEqual(h.earlier("w1", T0 + 60), T0 - 1)
        self.assertEqual(h.earlier("w2", T0 + 60), T0 + 1)

    def test_failed_polls_and_bad_values_are_refused(self):
        h = ClockHistory()
        with self.assertRaises(ValueError):
            h.record(T0, None)
        for rows in ("rows", 5, {"workers": None}, {"items": []}):
            with self.assertRaises(ValueError):
                h.record(T0, rows)
        with self.assertRaises(ValueError):
            h.record(math.inf, [])
        with self.assertRaises(ValueError):
            h.earlier("w1", math.nan)

    def test_a_backward_wall_step_restarts_the_history(self):
        """t_recv is a wall time and PROTOCOL 6 expects backward steps: a poll earlier than the
        last one is a step, never a crash, and nothing from before it is compared with after it."""
        h = ClockHistory()
        h.record(T0, [make_row("w1", "IDLE", ct=T0 - 5)])
        h.record(T0 + 10, [make_row("w1", "IDLE", ct=T0 + 5)])
        h.record(T0 + 10, [make_row("w1", "IDLE", ct=T0 + 5)])  # equal times are allowed
        self.assertEqual(h.earlier("w1", T0 + 45), T0 - 5)
        h.record(T0 + 4, [make_row("w1", "IDLE", ct=T0 + 6)])  # the wall clock stepped back
        self.assertIsNone(h.earlier("w1", T0 + 43.5))
        self.assertEqual(h.earlier("w1", T0 + 44), T0 + 6)

    def test_earlier_stays_exact_over_a_long_random_run(self):
        """The pruned history answers exactly like a full one (restarted at each backward wall
        step) for every poll at or after the latest recorded one: at least MAX_POLL_GAP_S of
        entries plus the latest older entry are kept."""
        rng = random.Random(20261206)
        h = ClockHistory()
        full: list[tuple[float, dict[str, float | None]]] = []
        ids = ("w1", "w2", "w3", "w4")
        t = T0
        for _ in range(1500):
            if rng.random() < 0.02:
                t -= rng.uniform(0.5, 30.0)  # a backward wall step
            else:
                t += rng.choice((1.0, 5.0, 5.0, 20.0, 30.0, 40.0, 45.5, 95.0, 300.0))
            for wid in ids:
                for query in (t, t + rng.uniform(0.0, 50.0)):
                    expected = None
                    for tp, values in reversed(full):
                        if tp <= query - WINDOW and wid in values:
                            expected = values[wid]
                            break
                    self.assertEqual(h.earlier(wid, query), expected)
            rows, values = [], {}
            for wid in ids:
                if rng.random() < 0.6:
                    ct = None if rng.random() < 0.2 else t - rng.uniform(0.0, 60.0)
                    rows.append(make_row(wid, "IDLE", ct=ct))
                    values.setdefault(wid, None if ct is None else container_time(rows[-1]))
            if full and t < full[-1][0]:
                full.clear()
            h.record(t, rows)
            full.append((t, values))

    def test_memory_stays_bounded_over_a_long_run(self):
        h = ClockHistory()
        for k in range(5000):
            h.record(T0 + 5.0 * k, [make_row("w1", "IDLE", ct=T0 + 5.0 * k)])
        kept = h._entries["w1"]  # noqa: SLF001 (a run lasts hours; the history must not grow with it)
        self.assertLessEqual(len(kept), constants.MAX_POLL_GAP_S / 5.0 + 2)
        self.assertLessEqual(kept[0][0], T0 + 5.0 * 4999 - constants.MAX_POLL_GAP_S)


# ---------------------------------------------------------------------------------------------
# S3: status-unreliable polls


class StatusUnreliableTests(unittest.TestCase):
    """[S3] more RUNNING rows than workers_max."""

    def test_more_running_rows_than_workers_max(self):
        two = [make_row("w1", "RUNNING"), make_row("w2", " running ")]
        self.assertTrue(status_unreliable(two, 1))
        self.assertFalse(status_unreliable(two, 2))
        self.assertFalse(status_unreliable([make_row("w1", "RUNNING"), make_row("w2", "UNHEALTHY")], 1))
        self.assertFalse(status_unreliable([], 1))

    def test_a_failed_poll_is_not_status_unreliable(self):
        self.assertFalse(status_unreliable(None, 1))

    def test_accepts_a_workers_mapping(self):
        body = {"workers": [make_row("w1", "RUNNING"), make_row("w2", "RUNNING")]}
        self.assertTrue(status_unreliable(body, 1))

    def test_workers_max_must_be_a_whole_number_of_at_least_one(self):
        self.assertFalse(status_unreliable([make_row("w1", "RUNNING")], 1.0))
        for bad in (0, -1, 1.5, math.nan):
            with self.assertRaises(ValueError):
                status_unreliable([], bad)
        with self.assertRaises(TypeError):
            status_unreliable([], True)

    def test_a_value_that_is_neither_rows_nor_none_raises(self):
        for rows in ("RUNNING", 3, {"workers": "x"}):
            with self.assertRaises(ValueError):
                status_unreliable(rows, 1)


class RowOfTests(unittest.TestCase):
    def test_the_first_row_with_the_id(self):
        first, second = make_row("w1", "IDLE"), make_row("w1", "RUNNING")
        rows = [make_row("w0", "IDLE"), first, second]
        self.assertIs(row_of(rows, "w1"), first)
        self.assertIs(row_of({"workers": rows}, "w1"), first)

    def test_none_for_a_missing_worker_a_none_id_or_a_failed_poll(self):
        rows = [make_row("w1", "IDLE"), None, {"id": 7}]
        self.assertIsNone(row_of(rows, "w9"))
        self.assertIsNone(row_of(rows, None))
        self.assertIsNone(row_of(rows, 7))  # type: ignore[arg-type]
        self.assertIsNone(row_of(None, "w1"))
        with self.assertRaises(ValueError):
            row_of("rows", "w1")


# ---------------------------------------------------------------------------------------------
# PollView and view() [S1-S3, AD7, AD9]


class PollViewTests(unittest.TestCase):
    def test_usable_is_ok_and_reliable(self):
        self.assertTrue(PollView(t=T0, ok=True, reliable=True).usable)
        self.assertFalse(PollView(t=T0, ok=True, reliable=False).usable)
        self.assertFalse(PollView(t=T0, ok=False, reliable=False).usable)

    def test_field_order_matches_the_architecture(self):
        names = [f.name for f in dataclasses.fields(PollView)]
        self.assertEqual(names, ["t", "ok", "reliable", "rows", "n_running", "n_billing", "billing_ids",
                                 "awake_ids", "initializing_ids", "initializing_started_ids"])

    def test_frozen(self):
        pv = PollView(t=T0, ok=True, reliable=True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pv.ok = False  # type: ignore[misc]

    def test_inconsistent_views_are_refused(self):
        with self.assertRaises(ValueError):
            PollView(t=T0, ok=False, reliable=True)
        with self.assertRaises(ValueError):
            PollView(t=T0, ok=False, reliable=False, rows=({"id": "w1"},))
        with self.assertRaises(ValueError):
            PollView(t=T0, ok=False, reliable=False, n_billing=1)
        with self.assertRaises(ValueError):
            PollView(t=math.nan, ok=True, reliable=True)
        with self.assertRaises(TypeError):
            PollView(t=T0, ok=1, reliable=True)  # type: ignore[arg-type]

    def test_collections_become_tuples_and_ids_must_be_strings(self):
        pv = PollView(t=T0, ok=True, reliable=True, rows=[{"id": "w1"}, None], awake_ids=["w1"])
        self.assertEqual(pv.rows, ({"id": "w1"}, {}))
        self.assertEqual(pv.awake_ids, ("w1",))
        with self.assertRaises(TypeError):
            PollView(t=T0, ok=True, reliable=True, awake_ids=[1])
        with self.assertRaises(TypeError):
            PollView(t=T0, ok=True, reliable=True, awake_ids="w1")
        with self.assertRaises(TypeError):
            PollView(t=T0, ok=True, reliable=True, rows={"id": "w1"})
        with self.assertRaises(TypeError):
            PollView(t=T0, ok=True, reliable=True, n_running=True)
        with self.assertRaises(ValueError):
            PollView(t=T0, ok=True, reliable=True, n_billing=-1)


class ViewTests(unittest.TestCase):
    T = T0 + 100

    def test_a_failed_poll_has_no_rows_and_every_count_zero(self):
        pv = build(None, self.T)
        self.assertEqual(pv, PollView(t=self.T, ok=False, reliable=False))
        self.assertFalse(pv.usable)
        self.assertEqual((pv.rows, pv.n_running, pv.n_billing, pv.awake_ids), ((), 0, 0, ()))

    def test_a_workers_mapping_a_list_and_a_tuple_are_rows(self):
        rows = [make_row("w1", "RUNNING")]
        self.assertEqual(build({"workers": rows}, self.T), build(rows, self.T))
        self.assertEqual(build(tuple(rows), self.T), build(rows, self.T))

    def test_any_other_value_raises(self):
        for rows in ("rows", 3, {"workers": None}, {"summary": {}}, {"workers": "x"}):
            with self.assertRaises(ValueError):
                build(rows, self.T)

    def test_counts_are_not_capped_at_workers_max(self):
        rows = [make_row("w1", "UNHEALTHY"), make_row("w2", "SUSPENDED"),
                make_row("w3", "IDLE", ct=self.T - 5), make_row("w4", "IDLE")]
        pv = build(rows, self.T, workers_max=1)
        self.assertTrue(pv.usable)
        self.assertEqual(pv.n_billing, 3)
        self.assertEqual(pv.billing_ids, ("w1", "w2", "w3"))
        self.assertEqual(pv.n_running, 0)

    def test_status_unreliable_poll_is_ok_but_not_usable(self):
        rows = [make_row("w1", "RUNNING"), make_row("w2", "RUNNING"), make_row("w3", "IDLE")]
        pv = build(rows, self.T, workers_max=1)
        self.assertTrue(pv.ok)
        self.assertFalse(pv.reliable)
        self.assertFalse(pv.usable)
        self.assertEqual(pv.n_running, 2)
        self.assertEqual(pv.n_billing, 2)
        self.assertTrue(build(rows, self.T, workers_max=2).usable)

    def test_ids_in_row_order_once_and_rows_without_a_string_id_are_counted_not_listed(self):
        rows = [make_row("w2", "RUNNING"), {"id": 9, "status": "RUNNING"}, make_row("w1", "UNHEALTHY"),
                make_row("w2", "UNHEALTHY"), None, "garbage"]
        pv = build(rows, self.T, workers_max=3)
        self.assertEqual(pv.n_running, 2)
        self.assertEqual(pv.n_billing, 6)  # the two rows with no fields have no status: never free
        self.assertEqual(pv.billing_ids, ("w2", "w1"))
        self.assertEqual(pv.awake_ids, ("w2", "w1"))
        self.assertEqual(pv.rows[4], {})
        self.assertEqual(pv.rows[5], {})
        self.assertEqual(len(pv.rows), 6)

    def test_initializing_ids_and_initializing_started_ids(self):
        """[AD9] started ids need a parseable startedAt, whatever uptimeSeconds says."""
        rows = [
            {"id": "p1", "status": "INITIALIZING", "startedAt": utc_iso(T0), "uptimeSeconds": None},
            {"id": "p2", "status": "initializing", "startedAt": "not a time", "uptimeSeconds": 12},
            {"id": "p3", "status": "INITIALIZING", "startedAt": None, "uptimeSeconds": None},
            make_row("p4", "INITIALIZING", ct=self.T - 5),
            {"id": "p5", "status": "IDLE", "startedAt": utc_iso(T0), "uptimeSeconds": None},
            {"id": None, "status": "INITIALIZING", "startedAt": utc_iso(T0)},
        ]
        pv = build(rows, self.T)
        self.assertEqual(pv.initializing_ids, ("p1", "p2", "p3", "p4"))
        self.assertEqual(pv.initializing_started_ids, ("p1", "p4"))

    def test_bill_initializing_and_lag_reach_the_billing_count(self):
        rows = [make_row("p1", "INITIALIZING", ct=self.T - 20)]
        self.assertEqual(build(rows, self.T, bill_initializing=True).n_billing, 1)
        self.assertEqual(build(rows, self.T, bill_initializing=False).n_billing, 0)
        self.assertEqual(build(rows, self.T, lag_s=10.0).n_billing, 0)

    def test_awake_needs_the_history_and_the_view_never_records(self):
        """[AD7] Without a history no row is advancing; with one, IDLE + advancing is awake."""
        h = ClockHistory()
        first = build([make_row("w1", "IDLE", ct=T0 - 1)], T0, history=h)
        self.assertEqual(first.awake_ids, ())  # nothing to compare with yet
        h.record(first.t, first.rows)
        rows = [make_row("w1", "IDLE", ct=T0 + 39)]
        self.assertEqual(build(rows, T0 + 40, history=h).awake_ids, ("w1",))
        self.assertEqual(build(rows, T0 + 40).awake_ids, ())
        self.assertEqual(h.earlier("w1", T0 + 80), T0 - 1)  # the view at T0 + 40 was not recorded

    def test_throttled_rows_are_billing_but_never_awake_in_a_view(self):
        h = ClockHistory()
        h.record(T0, [make_row("w1", "THROTTLED", ct=T0 - 1)])
        pv = build([make_row("w1", "THROTTLED", ct=T0 + 39)], T0 + 40, history=h)
        self.assertEqual(pv.billing_ids, ("w1",))
        self.assertEqual(pv.awake_ids, ())

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            build([], self.T, workers_max=0)
        with self.assertRaises(TypeError):
            build([], self.T, workers_max=True)
        with self.assertRaises(TypeError):
            view([], self.T, workers_max=1, bill_initializing="yes")
        with self.assertRaises(TypeError):
            build([], self.T, history=object())
        with self.assertRaises(ValueError):
            build([], math.inf)
        with self.assertRaises(ValueError):
            build([], self.T, lag_s=-5)
        self.assertTrue(build([], self.T, workers_max=1.0).usable)


# ---------------------------------------------------------------------------------------------
# AD35: confirmed awake and AwakeFlags


class ConfirmedAwakeTests(unittest.TestCase):
    """[AD35] awake at P and at P0 >= 40 s earlier, no usable poll between them not awake."""

    def test_a_pair_at_least_the_window_apart(self):
        self.assertEqual(confirmed_awake([(T0, True), (T0 + 40, True)]), (True, T0))
        self.assertEqual(confirmed_awake([(T0, True), (T0 + 39.5, True)]), (False, None))
        self.assertEqual(confirmed_awake([(T0, True), (T0 + 20, True), (T0 + 41, True)]), (True, T0))

    def test_p0_is_the_earliest_entry_of_the_unbroken_run(self):
        flags = [(T0, False), (T0 + 10, True), (T0 + 20, True), (T0 + 60, True), (T0 + 90, True)]
        self.assertEqual(confirmed_awake(flags), (True, T0 + 10))

    def test_a_poll_listing_it_not_awake_breaks_the_pair(self):
        flags = [(T0, True), (T0 + 20, False), (T0 + 45, True), (T0 + 60, True)]
        self.assertEqual(confirmed_awake(flags), (False, None))
        self.assertEqual(confirmed_awake(flags + [(T0 + 85, True)]), (True, T0 + 45))

    def test_p_itself_must_be_awake(self):
        self.assertEqual(confirmed_awake([(T0, True), (T0 + 60, True), (T0 + 90, False)]), (False, None))
        self.assertEqual(confirmed_awake([]), (False, None))
        self.assertEqual(confirmed_awake([(T0, True)]), (False, None))

    def test_after_keeps_only_entries_strictly_later(self):
        flags = [(T0, True), (T0 + 20, True), (T0 + 60, True)]
        self.assertEqual(confirmed_awake(flags, after=T0 - 1), (True, T0))
        self.assertEqual(confirmed_awake(flags, after=T0), (True, T0 + 20))
        self.assertEqual(confirmed_awake(flags, after=T0 + 20), (False, None))
        self.assertEqual(confirmed_awake(flags, after=T0 + 60), (False, None))

    def test_window_s(self):
        flags = [(T0, True), (T0 + 30, True)]
        self.assertEqual(confirmed_awake(flags, window_s=30.0), (True, T0))
        self.assertEqual(confirmed_awake(flags, window_s=0.0), (True, T0))
        self.assertEqual(confirmed_awake([(T0, True)], window_s=0.0), (True, T0))
        with self.assertRaises(ValueError):
            confirmed_awake(flags, window_s=-1.0)

    def test_a_backward_wall_step_breaks_the_run(self):
        """The 40 s cannot be measured across a backward step, so no pair spans it."""
        self.assertEqual(confirmed_awake([(T0, True), (T0 + 60, True), (T0 + 50, True)]), (False, None))
        stepped = [(T0, True), (T0 + 50, True), (T0 + 45, True), (T0 + 70, True), (T0 + 85, True)]
        self.assertEqual(confirmed_awake(stepped), (True, T0 + 45))
        self.assertEqual(confirmed_awake(stepped[:4]), (False, None))

    def test_bad_flags_raise(self):
        with self.assertRaises(TypeError):
            confirmed_awake([(T0, 1)])
        with self.assertRaises(ValueError):
            confirmed_awake([(math.nan, True)])
        with self.assertRaises(ValueError):
            confirmed_awake([(T0, True, "extra")])
        with self.assertRaises(ValueError):
            confirmed_awake([(T0, True)], after=math.inf)

    def test_accepts_any_iterable_of_pairs(self):
        self.assertEqual(confirmed_awake(iter([(T0, True), (T0 + 40, True)])), (True, T0))
        self.assertEqual(confirmed_awake(((T0, True), (T0 + 40, True))), (True, T0))


class AwakeFlagsTests(unittest.TestCase):
    """[AD35] Per worker id, the awake flags of usable polls, kept exactly for confirmed_awake."""

    def test_a_pair_confirms_with_its_p0(self):
        f = AwakeFlags()
        f.record(flag_view(T0, ["w1"], ["w1"]))
        f.record(flag_view(T0 + 30, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {})
        f.record(flag_view(T0 + 40, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {"w1": T0})
        self.assertEqual(f.flags("w1"), ((T0, True), (T0 + 30, True), (T0 + 40, True)))

    def test_a_poll_that_does_not_list_the_id_breaks_its_pair(self):
        f = AwakeFlags()
        f.record(flag_view(T0, ["w1"], ["w1"]))
        f.record(flag_view(T0 + 20, ["w2"]))
        f.record(flag_view(T0 + 45, ["w1"], ["w1"]))
        f.record(flag_view(T0 + 60, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {})
        self.assertEqual(f.flags("w1")[1], (T0 + 20, False))
        f.record(flag_view(T0 + 85, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {"w1": T0 + 45})

    def test_failed_and_status_unreliable_polls_neither_confirm_nor_break(self):
        f = AwakeFlags()
        f.record(flag_view(T0, ["w1"], ["w1"]))
        f.record(flag_view(T0 + 20, [], ok=False))
        f.record(flag_view(T0 + 30, ["w1"], [], reliable=False))  # unreliable: lists it not awake
        f.record(flag_view(T0 + 35, ["w2"], [], reliable=False))  # unreliable: does not list it
        self.assertEqual(f.flags("w1"), ((T0, True),))
        f.record(flag_view(T0 + 40, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {"w1": T0})
        self.assertEqual(f.flags("w2"), ())

    def test_confirmed_ids_after(self):
        f = AwakeFlags()
        for k in range(4):
            f.record(flag_view(T0 + 20 * k, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {"w1": T0})
        self.assertEqual(f.confirmed_ids(after=T0), {"w1": T0 + 20})
        self.assertEqual(f.confirmed_ids(after=T0 + 30), {})

    def test_several_ids(self):
        f = AwakeFlags()
        f.record(flag_view(T0, ["a", "b", "c"], ["a", "b"]))
        f.record(flag_view(T0 + 50, ["a", "b", "c"], ["a", "c"]))
        f.record(flag_view(T0 + 100, ["a", "b", "c"], ["a", "c", "b"]))
        self.assertEqual(f.confirmed_ids(), {"a": T0, "c": T0 + 50})

    def test_flags_of_an_unknown_id(self):
        f = AwakeFlags()
        self.assertEqual(f.flags("w1"), ())
        self.assertEqual(f.flags(None), ())  # type: ignore[arg-type]
        self.assertEqual(f.confirmed_ids(), {})

    def test_a_long_awake_run_is_kept_whole(self):
        f = AwakeFlags()
        for k in range(21):  # ten minutes at 30 s
            f.record(flag_view(T0 + 30 * k, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {"w1": T0})
        self.assertEqual(len(f.flags("w1")), 21)

    def test_at_least_the_last_120_seconds_are_kept(self):
        f = AwakeFlags()
        for k in range(31):
            f.record(flag_view(T0 + 10 * k, ["w1"], []))
        kept = f.flags("w1")
        now = T0 + 300
        self.assertLessEqual(kept[0][0], now - 120)
        self.assertGreaterEqual(kept[0][0], now - 130)
        self.assertEqual(kept[-1], (now, False))

    def test_an_id_no_longer_listed_is_dropped_once_its_falses_span_120_seconds(self):
        f = AwakeFlags()
        f.record(flag_view(T0, ["w1", "w2"], ["w1"]))
        f.record(flag_view(T0 + 90, ["w2"]))
        self.assertEqual(f.flags("w1"), ((T0, True), (T0 + 90, False)))
        f.record(flag_view(T0 + 209, ["w2"]))  # the latest entry at or before now - 120 s stays
        self.assertEqual(f.flags("w1"), ((T0, True), (T0 + 90, False), (T0 + 209, False)))
        f.record(flag_view(T0 + 210, ["w2"]))  # the falses now span 120 s
        self.assertEqual(f.flags("w1"), ())
        self.assertNotEqual(f.flags("w2"), ())  # still listed: kept
        f.record(flag_view(T0 + 240, ["w1", "w2"], ["w1"]))
        self.assertEqual(f.flags("w1"), ((T0 + 240, True),))

    def test_a_backward_wall_step_restarts_every_id(self):
        f = AwakeFlags()
        for k in range(3):
            f.record(flag_view(T0 + 30 * k, ["w1", "w2"], ["w1"]))
        f.record(flag_view(T0 + 60, ["w1", "w2"], ["w1"]))  # equal times are allowed
        self.assertEqual(f.confirmed_ids(), {"w1": T0})
        f.record(flag_view(T0 + 50, ["w1"], ["w1"]))  # the wall clock stepped back
        self.assertEqual(f.confirmed_ids(), {})
        self.assertEqual(f.flags("w1"), ((T0 + 50, True),))
        self.assertEqual(f.flags("w2"), ())
        f.record(flag_view(T0 + 90, ["w1"], ["w1"]))
        self.assertEqual(f.confirmed_ids(), {"w1": T0 + 50})
        f.record(flag_view(T0, [], ok=False))  # an ignored view is no step

    def test_record_takes_a_poll_view(self):
        with self.assertRaises(TypeError):
            AwakeFlags().record({"t": T0, "rows": []})  # type: ignore[arg-type]

    def test_confirmed_ids_match_the_pair_test_over_full_histories(self):
        """Pruning, dropping and restarting at backward wall steps never change the answer:
        compare with confirmed_awake over every usable poll since each id was first listed."""
        rng = random.Random(5)
        f = AwakeFlags()
        full: dict[str, list[tuple[float, bool]]] = {}
        ids = ("w1", "w2", "w3")
        t = T0
        for _ in range(3000):
            if rng.random() < 0.02:
                t -= rng.uniform(0.5, 30.0)  # a backward wall step: confirmed_awake breaks the run
            else:
                t += rng.choice((2.0, 5.0, 5.0, 10.0, 25.0, 30.0, 40.0, 41.0, 150.0))
            if rng.random() < 0.1:
                pv = flag_view(t, [], ok=False) if rng.random() < 0.5 else flag_view(t, ["w1"], [], reliable=False)
            else:
                listed = [w for w in ids if rng.random() < 0.7]
                awake_ids = [w for w in listed if rng.random() < 0.75]
                pv = flag_view(t, listed, awake_ids)
                for wid in set(full) | set(listed):
                    full.setdefault(wid, []).append((t, wid in awake_ids))
            f.record(pv)
            for after in (None, t - rng.uniform(0.0, 300.0)):
                expected = {}
                for wid, flags in full.items():
                    ok, p0 = confirmed_awake(flags, after=after)
                    if ok:
                        expected[wid] = p0
                self.assertEqual(f.confirmed_ids(after=after), expected)


class FrozenClockScenarioTests(unittest.TestCase):
    """[AD35, AD7] The claims PROTOCOL 3.2 makes about stopped containers, checked end to end over
    view + ClockHistory + AwakeFlags (the platform's clock refreshes every `refresh` s; a stop
    freezes it at its last refresh)."""

    START = T0 - 1000.0

    @staticmethod
    def cadences(rng):
        yield "fast", lambda t: t + 5.0
        yield "slow", lambda t: t + 30.0
        yield "drawn", lambda t: t + rng.uniform(20.0, 40.0)
        yield "odd", lambda t: t + 7.3

    def clock(self, t, *, stop, refresh=30.0):
        """The container time a row shows at t: refreshed every `refresh` s until `stop`."""
        last = min(t, stop)
        return self.START + math.floor((last - self.START) / refresh) * refresh

    def run_scenario(self, rows_at, step, *, until):
        m = Monitor()
        t, seen = T0, []
        while t <= until:
            pv = m.poll(t, rows_at(t))
            seen.append((t, pv, m.flags.confirmed_ids()))
            t = step(t)
        return seen

    def test_a_frozen_clock_on_a_row_listed_idle_is_never_confirmed(self):
        """Pre-staging (INITIALIZING, refreshing clock) ends in a stop; the row then stays listed
        IDLE with the frozen value. Some IDLE polls read as advancing, none forms a pair."""
        rng = random.Random(11)
        saw_awake = False
        for stop_offset in (301.0, 315.0, 329.0, 330.0):
            stop = T0 + stop_offset
            for refresh in (20.0, 30.0, 35.0, 44.0):
                for name, step in self.cadences(rng):
                    def rows_at(t, stop=stop, refresh=refresh):
                        status = "INITIALIZING" if t < stop else "IDLE"
                        ct = self.clock(t, stop=stop, refresh=refresh)
                        return [make_row("w1", status, ct=ct, started=self.START)]
                    for t, pv, confirmed in self.run_scenario(rows_at, step, until=stop + 400):
                        saw_awake = saw_awake or "w1" in pv.awake_ids
                        self.assertEqual(confirmed, {}, f"{name} refresh={refresh} stop={stop_offset} t={t - T0}")
        self.assertTrue(saw_awake, "the hazard the pair test absorbs should appear in these scenarios")

    def test_a_stopped_container_listed_throttled_is_never_awake_but_bills_while_up(self):
        stop = T0 + 200.0

        def rows_at(t):
            if t < stop:
                return [make_row("w1", "IDLE", ct=self.clock(t, stop=stop), started=self.START)]
            if t < stop + 45.0:
                return [make_row("w1", "THROTTLED", ct=self.clock(t, stop=stop), started=self.START)]
            return [make_row("w1", "THROTTLED")]

        for t, pv, _ in self.run_scenario(rows_at, lambda t: t + 5.0, until=stop + 120):
            if t >= stop:
                self.assertNotIn("w1", pv.awake_ids)
                frozen = self.clock(t, stop=stop)
                expected_billing = t < stop + 45.0 and frozen >= t - LAG
                self.assertEqual("w1" in pv.billing_ids, expected_billing, t - T0)

    def test_a_kept_alive_row_listed_idle_with_a_refreshing_clock_is_confirmed(self):
        """kept_alive_idle_clock: the scale-down rule must see it within the window plus two polls."""
        rng = random.Random(3)
        for name, step in self.cadences(rng):
            seen = self.run_scenario(
                lambda t: [make_row("w1", "IDLE", ct=self.clock(t, stop=math.inf), started=self.START)],
                step, until=T0 + 600)
            first_awake = next(t for t, pv, _ in seen if "w1" in pv.awake_ids)
            first_confirmed = next(t for t, _, confirmed in seen if "w1" in confirmed)
            self.assertLessEqual(first_confirmed - first_awake, WINDOW + 40.0, name)
            self.assertLessEqual(first_confirmed - T0, 2 * WINDOW + 2 * 40.0 + 30.0, name)

    def test_the_brief_idle_end_of_prestaging_is_never_confirmed(self):
        """prestage_brief_idle: INITIALIZING with a clock, IDLE with an advancing clock for 3-10 s,
        then THROTTLED with the frozen clock for 40-50 s, then no clock."""
        rng = random.Random(7)
        for idle_s in (3.0, 6.5, 10.0):
            for stale_s in (40.0, 50.0):
                begin_idle = T0 + 330.0
                stop = begin_idle + idle_s

                def rows_at(t, begin_idle=begin_idle, stop=stop, stale_s=stale_s):
                    ct = self.clock(t, stop=stop, refresh=1.0)
                    if t < begin_idle:
                        return [make_row("w1", "INITIALIZING", ct=ct, started=self.START)]
                    if t < stop:
                        return [make_row("w1", "IDLE", ct=ct, started=self.START)]
                    if t < stop + stale_s:
                        return [make_row("w1", "THROTTLED", ct=ct, started=self.START)]
                    return [make_row("w1", "THROTTLED")]

                for name, step in self.cadences(rng):
                    for t, _, confirmed in self.run_scenario(rows_at, step, until=stop + 300):
                        self.assertEqual(confirmed, {}, f"{name} idle={idle_s} stale={stale_s} t={t - T0}")

    def test_status_unreliable_polls_are_not_recorded_by_the_monitor(self):
        m = Monitor()
        m.poll(T0, [make_row("w1", "IDLE", ct=T0 - 1)])
        pv = m.poll(T0 + 40, [make_row("w1", "RUNNING", ct=T0 + 39), make_row("w2", "RUNNING")])
        self.assertFalse(pv.usable)
        self.assertEqual(m.history.earlier("w1", T0 + 80), T0 - 1)
        self.assertEqual(m.flags.flags("w1"), ((T0, False),))


# ---------------------------------------------------------------------------------------------
# AD3 and AD36: window decisions


class WindowDecisionTests(unittest.TestCase):
    """[AD3, AD36] One window poll of labeller rules 2 and 3."""

    E = T0  # the previous job's end
    IDLE_S = 5.0
    PREV = T0 + 5.0  # e + idle timeout
    DUE = T0 + 5.0 + constants.IDLE_TOLERANCE_S + constants.CLOCK_SLACK_S  # the due stop

    def decide(self, row, t_recv, *, had_clock=False, after_submit=False, lag_s=LAG):
        return window_decision(row, t_recv, due_stop=self.DUE, prev_end_plus_idle=self.PREV,
                               had_clock_since_prev_pickup=had_clock, lag_s=lag_s, after_submit=after_submit)

    def test_step1_a_clock_on_a_throttled_row_decides_scaled_down(self):
        """[AD36] A stopped worker stays listed THROTTLED with a clock that still reads as fresh."""
        self.assertEqual(self.decide(make_row("w1", "THROTTLED", ct=T0 + 30), T0 + 40), (DECISION_SCALED_DOWN, 25.0))
        self.assertEqual(self.decide(make_row("w1", "THROTTLED", ct=T0 + 3), T0 + 40), (DECISION_SCALED_DOWN, None))
        self.assertEqual(self.decide(make_row("w1", "THROTTLED", ct=self.PREV), T0 + 40), (DECISION_SCALED_DOWN, None))

    def test_step1_a_frozen_clock_decides_scaled_down_with_its_late_stop(self):
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=T0 + 20), T0 + 70), (DECISION_SCALED_DOWN, 15.0))
        self.assertEqual(self.decide(make_row("w1", "RUNNING", ct=T0 + 4), T0 + 70), (DECISION_SCALED_DOWN, None))

    def test_step1_a_fresh_clock_past_the_due_stop_is_kept_alive(self):
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=T0 + 20), T0 + 65), (DECISION_KEPT_ALIVE, None))
        self.assertEqual(self.decide(make_row("w1", "RUNNING", ct=self.DUE + 1), T0 + 30), (DECISION_KEPT_ALIVE, None))
        initializing = make_row("w1", "INITIALIZING", ct=self.DUE + 1)
        self.assertEqual(self.decide(initializing, T0 + 30), (DECISION_KEPT_ALIVE, None))

    def test_step1_a_fresh_clock_up_to_the_due_stop_decides_nothing_whatever_the_status(self):
        for status in ("IDLE", "RUNNING", "UNHEALTHY", "SUSPENDED"):
            self.assertEqual(self.decide(make_row("w1", status, ct=self.DUE), T0 + 30), (None, None), status)
            self.assertEqual(self.decide(make_row("w1", status, ct=T0 + 8), T0 + 30), (None, None), status)

    def test_step1_uses_the_lag_given(self):
        row = make_row("w1", "IDLE", ct=T0 + 20)
        self.assertEqual(self.decide(row, T0 + 40, lag_s=10.0), (DECISION_SCALED_DOWN, 15.0))
        self.assertEqual(self.decide(row, T0 + 40, lag_s=20.0), (DECISION_KEPT_ALIVE, None))

    def test_a_clock_ahead_of_the_poll_gives_no_time_ad160(self):
        """[AD160] A resumed container: startedAt was reset, uptimeSeconds was not (E1), so the sum lies in
        the future by the container's age. A THROTTLED row is still scaled down, without a late stop;
        any other status decides by step 3, so an IDLE row no longer reads as kept alive."""
        t, ahead = T0 + 60, T0 + 60 + 103
        self.assertEqual(self.decide(make_row("w1", "THROTTLED", ct=ahead), t), (DECISION_SCALED_DOWN, None))
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=ahead), t), (None, None))
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=ahead), t, had_clock=True), (None, None))  # not lost
        self.assertEqual(self.decide(make_row("w1", "RUNNING", ct=ahead), t), (DECISION_KEPT_ALIVE, None))
        self.assertEqual(self.decide(make_row("w1", "RUNNING", ct=ahead), t, after_submit=True), (None, None))
        self.assertEqual(self.decide(make_row("w1", "INITIALIZING", ct=ahead), t), (DECISION_SCALED_DOWN, None))
        # Up to CLOCK_SLACK_S ahead is clock offset, not a resume: step 1 reads the clock as before.
        edge = t + constants.CLOCK_SLACK_S
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=edge), t), (DECISION_KEPT_ALIVE, None))
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=edge + 0.5), t), (None, None))

    def test_clock_ahead(self):
        slack = constants.CLOCK_SLACK_S
        self.assertFalse(workerstate.clock_ahead(make_row("w1", "RUNNING", ct=T0 + slack), T0))
        self.assertTrue(workerstate.clock_ahead(make_row("w1", "RUNNING", ct=T0 + slack + 0.5), T0))
        for row in (None, {}, make_row("w1", "RUNNING"), make_row("w1", "RUNNING", ct=T0 - 30)):
            self.assertFalse(workerstate.clock_ahead(row, T0), repr(row))
        with self.assertRaises(ValueError):
            workerstate.clock_ahead(make_row("w1", "RUNNING"), math.nan)
        # It stays up for the spend bound: the reading still shows a container with a clock.
        self.assertTrue(workerstate.possibly_billing(make_row("w1", "IDLE", ct=T0 + 500), T0, bill_initializing=True))

    def test_step2_a_lost_clock_decides_scaled_down(self):
        for row in (make_row("w1", "RUNNING"), make_row("w1", "IDLE"), make_row("w1", "SUSPENDED"), None):
            self.assertEqual(self.decide(row, T0 + 30, had_clock=True), (DECISION_SCALED_DOWN, None), repr(row))

    def test_step3_by_status(self):
        self.assertEqual(self.decide(make_row("w1", " running "), T0 + 30), (DECISION_KEPT_ALIVE, None))
        for status in ("THROTTLED", "INITIALIZING", "UNHEALTHY"):
            self.assertEqual(self.decide(make_row("w1", status), T0 + 30), (DECISION_SCALED_DOWN, None), status)
        self.assertEqual(self.decide(None, T0 + 30), (DECISION_SCALED_DOWN, None))
        for row in (make_row("w1", "IDLE"), make_row("w1", "SUSPENDED"), {"id": "w1"}, make_row("w1", "")):
            self.assertEqual(self.decide(row, T0 + 30), (None, None), repr(row))

    def test_a_row_with_one_clock_field_has_no_clock(self):
        row = {"id": "w1", "status": "RUNNING", "startedAt": utc_iso(T0), "uptimeSeconds": None}
        self.assertEqual(self.decide(row, T0 + 30), (DECISION_KEPT_ALIVE, None))
        self.assertEqual(self.decide(row, T0 + 30, had_clock=True), (DECISION_SCALED_DOWN, None))

    def test_after_the_submit_kept_alive_becomes_nothing_and_scaled_down_stands(self):
        self.assertEqual(self.decide(make_row("w1", "RUNNING"), T0 + 30, after_submit=True), (None, None))
        self.assertEqual(self.decide(make_row("w1", "IDLE", ct=self.DUE + 1), T0 + 30, after_submit=True), (None, None))
        self.assertEqual(self.decide(make_row("w1", "THROTTLED", ct=T0 + 30), T0 + 40, after_submit=True),
                         (DECISION_SCALED_DOWN, 25.0))
        self.assertEqual(self.decide(None, T0 + 30, after_submit=True), (DECISION_SCALED_DOWN, None))
        self.assertEqual(self.decide(make_row("w1", "IDLE"), T0 + 30, had_clock=True, after_submit=True),
                         (DECISION_SCALED_DOWN, None))

    def test_every_argument_is_checked_and_keyword_only(self):
        row = make_row("w1", "RUNNING")
        with self.assertRaises(TypeError):
            window_decision(row, T0 + 30, due_stop=self.DUE, prev_end_plus_idle=self.PREV,
                            had_clock_since_prev_pickup=False, lag_s=LAG)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            window_decision(row, T0 + 30, self.DUE, self.PREV, False, LAG, False)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            self.decide(row, T0 + 30, had_clock=1)
        with self.assertRaises(TypeError):
            self.decide(row, T0 + 30, after_submit=None)
        with self.assertRaises(ValueError):
            self.decide(row, math.nan)
        with self.assertRaises(ValueError):
            self.decide(row, T0 + 30, lag_s=-1.0)


# ---------------------------------------------------------------------------------------------
# AD41 (with AD9's candidates): sustained INITIALIZING stretches


class InitializingStretchTests(unittest.TestCase):
    """[AD41] One worker id in initializing_started_ids at every usable poll of a stretch that
    spans at least INITIALIZING_STRETCH_S; failed and status-unreliable polls are skipped."""

    def test_a_stretch_of_exactly_120_seconds_is_sustained(self):
        polls = [(T0 + 30 * k, True, ("p1",)) for k in range(5)] + [(T0 + 150, True, ())]
        self.assertEqual(sustained_initializing(polls), (True,) * 5 + (False,))
        self.assertEqual(STRETCH, 120.0)

    def test_a_shorter_stretch_is_not(self):
        polls = [(T0, True, ("p1",)), (T0 + 30, True, ("p1",)), (T0 + 60, True, ("p1",)),
                 (T0 + 90, True, ("p1",)), (T0 + 119.5, True, ("p1",))]
        self.assertEqual(sustained_initializing(polls), (False,) * 5)

    def test_failed_and_unreliable_polls_neither_extend_nor_break_a_stretch(self):
        breaks_nothing = [(T0, True, ("p1",)), (T0 + 60, False, ()), (T0 + 120, True, ("p1",))]
        self.assertEqual(sustained_initializing(breaks_nothing), (True, False, True))
        extends_nothing = [(T0, True, ("p1",)), (T0 + 60, True, ("p1",)), (T0 + 120, False, ("p1",))]
        self.assertEqual(sustained_initializing(extends_nothing), (False, False, False))

    def test_a_usable_poll_without_the_id_ends_its_stretch(self):
        ids = [("p1",), ("p1",), (), ("p1",), ("p1",), ("p1",)]
        polls = [(T0 + 30 * k, True, ids[k]) for k in range(6)]
        self.assertEqual(sustained_initializing(polls), (False,) * 6)
        stretches = initializing_stretches(polls)
        self.assertEqual(stretches, (
            InitializingStretch("p1", T0, T0 + 30, 2, 0, 1),
            InitializingStretch("p1", T0 + 90, T0 + 150, 3, 3, 5),
        ))
        self.assertEqual([s.span_s for s in stretches], [30.0, 60.0])

    def test_flapping_ids_that_take_turns_never_form_a_stretch(self):
        polls = [(T0 + 20 * k, True, (("p1",), ("p2",))[k % 2]) for k in range(40)]
        self.assertEqual(sustained_initializing(polls), (False,) * 40)
        self.assertTrue(all(s.polls == 1 for s in initializing_stretches(polls)))

    def test_a_poll_inside_any_sustained_stretch_counts(self):
        polls = [(T0 + 30 * k, True, ("p1", "p2") if k < 5 else ("p2",)) for k in range(7)]
        polls[1] = (T0 + 30, True, ("p2",))  # p1's stretch breaks; p2's runs on
        flags = sustained_initializing(polls)
        self.assertEqual(flags, (True,) * 7)
        self.assertEqual({(s.worker_id, s.polls) for s in initializing_stretches(polls)},
                         {("p1", 1), ("p1", 3), ("p2", 7)})

    def test_stretches_are_ordered_by_first_poll_then_id(self):
        polls = [(T0, True, ("b", "a")), (T0 + 10, True, ("c",))]
        self.assertEqual([(s.worker_id, s.first_index) for s in initializing_stretches(polls)],
                         [("a", 0), ("b", 0), ("c", 1)])

    def test_poll_views_and_triples_agree(self):
        def rows(k):
            started = {"id": "p1", "status": "INITIALIZING", "startedAt": utc_iso(T0), "uptimeSeconds": None}
            return [started] if k != 3 else [dict(started, status="IDLE")]
        views = [build(rows(k), T0 + 30 * k) for k in range(9)]
        views.insert(6, build(None, T0 + 160))  # a failed poll inside the second stretch
        triples = [(v.t, v.usable, v.initializing_started_ids) for v in views]
        self.assertEqual(sustained_initializing(views), sustained_initializing(triples))
        self.assertEqual(initializing_stretches(views), initializing_stretches(triples))
        # T0..T0+60 spans 60 s; T0+120..T0+240 spans 120 s across the skipped failed poll
        self.assertEqual(sustained_initializing(views),
                         (False, False, False, False, True, True, False, True, True, True))
        self.assertEqual([(s.first_t, s.last_t, s.polls) for s in initializing_stretches(views)],
                         [(T0, T0 + 60, 3), (T0 + 120, T0 + 240, 5)])

    def test_min_span_s(self):
        polls = [(T0, True, ("p1",)), (T0 + 60, True, ("p1",))]
        self.assertEqual(sustained_initializing(polls, min_span_s=60.0), (True, True))
        self.assertEqual(sustained_initializing([(T0, True, ("p1",))], min_span_s=0.0), (True,))
        with self.assertRaises(ValueError):
            sustained_initializing(polls, min_span_s=-1.0)

    def test_a_backward_wall_step_does_not_split_a_stretch(self):
        """Splitting a pull at a step could leave both halves under 120 s and credit a billed
        pull; the span is taken as recorded, so the step only shortens it by the step."""
        polls = [(T0, True, ("p1",)), (T0 + 60, True, ("p1",)), (T0 + 55, True, ("p1",)), (T0 + 125, True, ("p1",))]
        self.assertEqual(sustained_initializing(polls), (True,) * 4)
        self.assertEqual(initializing_stretches(polls), (InitializingStretch("p1", T0, T0 + 125, 4, 0, 3),))

    def test_bad_polls_raise(self):
        with self.assertRaises(TypeError):
            sustained_initializing([(T0, True, "p1")])
        with self.assertRaises(TypeError):
            sustained_initializing([(T0, 1, ("p1",))])
        with self.assertRaises(TypeError):
            sustained_initializing([(T0, True, (7,))])
        with self.assertRaises(ValueError):
            initializing_stretches([(T0, True)])
        self.assertEqual(sustained_initializing([]), ())


# ---------------------------------------------------------------------------------------------
# The module's contract


class ModuleContractTests(unittest.TestCase):
    """The names and signatures other groups import in wave 5b (ARCHITECTURE "workerstate.py")."""

    def test_imports_only_the_standard_library_and_constants(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        allowed_local = {"s2zbench", "s2zbench.constants"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, sys.stdlib_module_names, alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                module = node.module or ""
                if module.split(".")[0] == "s2zbench":
                    self.assertIn(module, allowed_local)
                    if module == "s2zbench":
                        self.assertEqual([a.name for a in node.names], ["constants"])
                else:
                    self.assertIn(module.split(".")[0], sys.stdlib_module_names, module)

    def test_word_values(self):
        self.assertEqual((UP, NOT_UP, NO_CLOCK), ("up", "not_up", "no_clock"))
        self.assertEqual((DECISION_KEPT_ALIVE, DECISION_SCALED_DOWN), ("kept_alive", "scaled_down"))

    def test_every_public_name_exists(self):
        for name in workerstate.__all__:
            self.assertTrue(hasattr(workerstate, name), name)

    def assert_signature(self, func, expected):
        params = inspect.signature(func).parameters
        got = [(p.name, p.kind.name, p.default if p.default is not inspect.Parameter.empty else "-")
               for p in params.values()]
        self.assertEqual(got, expected, func.__qualname__)

    def test_documented_signatures(self):
        P, K = "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY"
        self.assert_signature(status_of, [("row", P, "-")])
        self.assert_signature(parse_started_at, [("value", P, "-")])
        self.assert_signature(container_time, [("row", P, "-")])
        self.assert_signature(clock_state, [("row", P, "-"), ("t_poll", P, "-"), ("lag_s", K, LAG)])
        self.assert_signature(possibly_billing, [("row", P, "-"), ("t_poll", P, "-"),
                                                 ("bill_initializing", K, "-"), ("lag_s", K, LAG)])
        self.assert_signature(advancing, [("row", P, "-"), ("earlier_container_time", P, "-")])
        self.assert_signature(awake, [("row", P, "-"), ("earlier_container_time", K, "-")])
        self.assert_signature(confirmed_awake, [("flags", P, "-"), ("after", K, None), ("window_s", K, WINDOW)])
        self.assert_signature(window_decision, [
            ("row", P, "-"), ("t_recv", P, "-"), ("due_stop", K, "-"), ("prev_end_plus_idle", K, "-"),
            ("had_clock_since_prev_pickup", K, "-"), ("lag_s", K, "-"), ("after_submit", K, "-")])
        self.assert_signature(status_unreliable, [("rows", P, "-"), ("workers_max", P, "-")])
        self.assert_signature(row_of, [("rows", P, "-"), ("worker_id", P, "-")])
        self.assert_signature(view, [("rows", P, "-"), ("t_poll", P, "-"), ("workers_max", K, "-"),
                                     ("bill_initializing", K, "-"), ("lag_s", K, LAG), ("history", K, None)])
        self.assert_signature(ClockHistory, [])
        self.assert_signature(ClockHistory.record, [("self", P, "-"), ("t_poll", P, "-"), ("rows", P, "-")])
        self.assert_signature(ClockHistory.earlier, [("self", P, "-"), ("row_id", P, "-"), ("t_poll", P, "-")])
        self.assert_signature(AwakeFlags, [])
        self.assert_signature(AwakeFlags.record, [("self", P, "-"), ("view", P, "-")])
        self.assert_signature(AwakeFlags.flags, [("self", P, "-"), ("worker_id", P, "-")])
        self.assert_signature(AwakeFlags.confirmed_ids, [("self", P, "-"), ("after", K, None)])
        self.assert_signature(sustained_initializing, [("polls", P, "-"), ("min_span_s", K, STRETCH)])
        self.assert_signature(initializing_stretches, [("polls", P, "-")])


if __name__ == "__main__":
    unittest.main()

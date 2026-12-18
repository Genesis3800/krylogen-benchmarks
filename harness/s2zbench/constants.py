"""Constants shared by several modules. Standard library only; import nothing from s2zbench here.

Each value is pre-registered in PROTOCOL.md; change it only together with the protocol (after the
confirmatory freeze PROTOCOL.md is never edited: a change is a DEVIATIONS.md entry).
"""

from __future__ import annotations

from types import MappingProxyType

# A charge can land in the billing record up to this long after a worker run ends: container
# disk and GPU time are posted per 5-minute interval, so two posting intervals. Used by
# guards.hour_bucket_alarm and by reconcile's bucket grouping (one value for both).
BILLING_ATTRIBUTION_SLACK_S = 600.0

# Worker and billing clocks may differ by a few seconds.
CLOCK_SLACK_S = 5.0

# PROTOCOL 3.6: WARM, KEPT_ALIVE and RESUMED compare the gap with the idle timeout plus this tolerance.
IDLE_TOLERANCE_S = 2.0

# PROTOCOL 3.6: CAPACITY_WAIT and UNEXPLAINED_DELAY thresholds.
CAPACITY_WAIT_S = 30.0
UNEXPLAINED_DELAY_S = 30.0

# PROTOCOL 3.6 rule 5: COLD_PULL needs the serving worker INITIALIZING in at least
# COLD_PULL_MIN_POLLS (4, below) consecutive usable polls (successful and not status-unreliable)
# spanning at least this long after submit (parked workers flap between IDLE, THROTTLED and
# INITIALIZING about every 10 s, so one INITIALIZING poll proves nothing).
COLD_PULL_INITIALIZING_S = 60.0

# Polls further apart than this leave the time between them unobserved.
MAX_POLL_GAP_S = 90.0

# PROTOCOL 5.7: the preview bill read comes at least this long after an endpoint's confirmed
# deletion; it settles nothing (BILL_SETTLED_S settles).
BILL_SETTLE_S = 7200.0

# RunPod rounds each worker run up to a whole second.
ROUNDING_S = 1.0

# Run and ledger statuses. run_end events use the same words.
RUN_STATUSES = ("planned", "running", "completed", "stopped", "error")
TERMINAL_RUN_STATUSES = ("completed", "stopped", "error")

# Endpoint names the harness creates start with this; nothing else may be touched.
BENCH_PREFIX = "s2zb-"

# Handler output schema (handler/bench_handler.py must use the same string).
JOB_SCHEMA = "s2zb.job.v2"

# Failure types that stop a run at once (PROTOCOL 6); other failures count toward the
# consecutive-failure rule.
FATAL_FAILURE_TYPES = frozenset({"refused", "startup_failed", "handler_bug"})

# PROTOCOL 6: after a cuda_fault or cuda_oom failure the handler exits after its delay
# (constants.CUDA_FAULT_EXIT_DELAY_S = 30 s, below); the driver waits that long plus this margin
# before the next submit, so the next job reaches a new process instead of the exiting one.
CUDA_FAULT_PAUSE_MARGIN_S = 10.0

# Failure types that do not count toward PROTOCOL 6's consecutive-failure streak: they are
# consequences of a fault already counted.
STREAK_EXEMPT_FAILURE_TYPES = frozenset({"process_faulted"})

# PROTOCOL 3.7 / 7: a cross-fitted constant for a start kind (new process, resumed) must rest on at
# least this many sessions of that kind from the other endpoints; otherwise the fold takes the
# pooled (in-sample) constant, is marked, and its endpoint is not judged for C1 (b).
FOLD_MIN_SESSIONS = 5

# PROTOCOL 3.6: UNLABELLED reason for a same-process job whose gap polls decide neither
# KEPT_ALIVE nor RESUMED.
SCALE_DOWN_UNOBSERVED = "scale_down_unobserved"


# =============================================================================================
# v0.5 (PROTOCOL v0.5, ARCHITECTURE v0.5). No value above this line changed in v0.5. Where a
# module still keeps its own copy of one of these values (driver.TEARDOWN_ATTEMPTS,
# driver.CUDA_FAULT_EXIT_DELAY_S, driver.THROTTLE_STOP_S, driver.STATUS_404_LIMIT,
# driver.THROTTLE_WAIT_CAP_S, guards.STOP_REASONS, guards.KNOWN_WORKER_STATUSES,
# guards.BILLED_POSSIBLE_STATUSES), the module switches to the value here (ARCHITECTURE v0.5,
# "constants.py").
#
# Three comments above were corrected in v0.5 (their values are unchanged):
# CUDA_FAULT_PAUSE_MARGIN_S (the handler's exit delay is 30 s, no longer 5 s), BILL_SETTLE_S
# (PROTOCOL 5.7's preview read, counted from the confirmed deletion) and COLD_PULL_INITIALIZING_S
# (the consecutive polls are usable polls).
#
# The owner's v0.5 addendum (AD34) changed this block once more: ADVANCE_WINDOW_S is new;
# ARM_CAPS_USD is resized; MARKER_REASONS gains bound_check_failed and bill_below_floor;
# STOP_REASONS and REATTEMPT_STOP_REASONS gain marker; MAX_ATTEMPTS binds E2-E4 only.
#
# The owner's second addendum (AD53) changed it again: REATTEMPT_STOP_REASONS gains
# create_unknown; DEVIATION_KINDS gains bill_waived and freeze_moved; COLD_PULL_MIN_POLLS and
# INITIALIZING_STRETCH_S are new; the comments on the awake rule (THROTTLED rows are never awake,
# and the stop rules need a row awake at two polls), STATUS_UNRELIABLE, RELEASE_*,
# CALIBRATION_ARM, UPTIME_LAG_S and REATTEMPT_STOP_REASONS were corrected.
#
# Third addendum: REATTEMPT_STOP_REASONS gains unhealthy (AD65); three comments corrected (AD72).
# =============================================================================================

# --- Arms and freezes ---------------------------------------------------------------------------

# PROTOCOL 4: E0 is the lifecycle drill. Its records are calibration only: `report`, the public
# export and every analysis leave them out; `report --calibration` summarises them. One exception:
# the first E0 run's protocol_confirmatory_sha256, which numbers.json reports (PROTOCOL 7,
# Descriptive) and the public export's manifest carries (PROTOCOL 9).
CALIBRATION_ARM = "E0"

# PROTOCOL 4 and 5.1: the pilot arms. They need a clean committed tree (the first freeze) and
# never enter C1, a c fit or a confirmatory analysis.
PILOT_ARMS = frozenset({"E0", "E1"})

# PROTOCOL 7: the confirmatory arms. They need the confirmatory freeze (PROTOCOL_TAG) and the
# arm gates of PROTOCOL 6 (Budget order and arm gates).
CONFIRMATORY_ARMS = ("E2", "E3", "E4")

# PROTOCOL status line and 10: the git tag of the confirmatory freeze.
PROTOCOL_TAG = "protocol-v1.0"

# --- Caps and attempts (PROTOCOL 4 and 5.9) -----------------------------------------------------

# Code ceilings: config/plan.toml may set lower caps, never higher ones. An arm id that is not a
# key of ARM_CAPS_USD is refused. E2-E4 were resized by the addendum (AD15): while
# bill_initializing is true, each E1-E4 run's projected worst case includes the pre-stage term
# (prestage_s x workers.max x margin x worst rate).
GLOBAL_CAP_USD = 30.0
ARM_CAPS_USD = MappingProxyType({"E0": 1.0, "E1": 1.0, "E2": 9.5, "E3": 11.5, "E4": 14.5})

# PROTOCOL 5.9: at most this many counted attempts per arm and model, for E2-E4 (CONFIRMATORY_ARMS)
# only; `plan` refuses the next one. A run stopped with reason `marker` whose markers all name
# other runs does not count, and attempt numbers keep rising (AD44). E0 and E1 runs are limited by
# their caps, and every pilot run that started is reported.
MAX_ATTEMPTS = 2

# PROTOCOL 5.9: for E2-E4, an attempt that stopped for a listed cause is re-attempted once, unless
# its projected worst case no longer fits the caps; the decision does not depend on the attempt's
# results. Listed causes: a harness defect fixed with a DEVIATIONS.md entry (section 10 before the
# freeze), a documented platform incident, or a stop whose reason is in this set (`plan` prints
# the earlier attempt's stop reason and stop detail; the owner names the cause in a DEVIATIONS.md
# entry, section 10 before the freeze). `censored_twice` is the capacity stop. `error` counts only
# when the stop was a lost /run answer (a stop detail that ends with "the /run answer was lost"),
# never for any other error stop. `create_unknown` counts only when the create was proven absent
# (a stop detail that ends with "nothing was created"), never for any other create_unknown stop
# (an adopted, ambiguous or unresolved create). `unhealthy` (PROTOCOL 6's 600 s UNHEALTHY backstop)
# is listed since the third addendum (AD65): it is a worker-side failure like `pickup_stall`, and
# AD35 moved crash loops from `pickup_stall` to `unhealthy`.
REATTEMPT_STOP_REASONS = frozenset({
    "censored_twice", "throttled", "pickup_stall", "admit_denied", "spend_cap", "status_lost", "marker", "error",
    "create_unknown", "unhealthy",
})

# --- Worker status semantics (PROTOCOL 3.2 and 6) -----------------------------------------------

# Every worker status RunPod documents; any other value (or none) is billed and awake.
KNOWN_WORKER_STATUSES = frozenset({"RUNNING", "IDLE", "INITIALIZING", "THROTTLED", "UNHEALTHY"})

# Statuses that are possibly billing and awake whatever the container clock says.
BILLED_STATUSES = frozenset({"RUNNING", "UNHEALTHY"})

# PROTOCOL 3.2 and 6: a row with startedAt and uptimeSeconds is "up" at a poll received at client
# time t when startedAt + uptimeSeconds >= t - UPTIME_LAG_S (the owner's probe showed about 35 s
# of refresh lag; E1 measures it, E0 and E1 report the refresh period, and the confirmatory freeze
# may change this value, to no less than the largest age of a running container's clock that E1
# observed plus CLOCK_OFFSET_LIMIT_S).
UPTIME_LAG_S = 45.0

# PROTOCOL 3.2 (awake): a row's container clock is advancing at a poll when its container time is
# greater than its container time at the latest usable poll made at least this long before (per
# row id). A row with no such earlier poll, or without a container clock at either poll, is not
# advancing. A row is awake when it is listed RUNNING or UNHEALTHY, or in a status outside the
# known set, or when it is listed IDLE and its clock is advancing (INITIALIZING and THROTTLED rows
# are never awake, even when up or advancing). A row is confirmed awake at a usable poll P when the
# same worker id is also awake at an earlier usable poll P0 at least this long before P, and no
# usable poll between them lists it not awake or does not list it (failed and status-unreliable
# polls neither confirm nor break the pair). The stop rules use confirmed awake: the scale-down
# rule, steady IDLE's clock branch and the pickup-stall start (PROTOCOL 6). A stopped container's
# row is listed THROTTLED, so it is never awake; a frozen clock on a row still listed IDLE can read
# as advancing for up to this window plus one poll interval after its last refresh, which the
# two-poll confirmation absorbs. Possibly billing keeps the lagged "up" test (UPTIME_LAG_S).
ADVANCE_WINDOW_S = 40.0

# PROTOCOL 6: a credited interval is confirmed only by a clean poll at least this long after its
# end, and the close-out caps keep this much of a job's delay uncredited.
START_ALLOWANCE_S = 30.0

# PROTOCOL 6 (Credit): when /status named no worker for a job, its close-out recompute treats a
# usable poll as failing condition (1) when one worker id is listed INITIALIZING with a parseable
# startedAt at every usable poll of a stretch of consecutive usable polls that contains this poll
# and spans at least this long (failed and status-unreliable polls are skipped: they neither
# extend nor break the stretch). Parked rows flap about every 10 s, so a shorter stretch is not
# taken for a pull.
INITIALIZING_STRETCH_S = 120.0

# PROTOCOL 6: a last serving worker listed IDLE without a container clock in every usable poll
# for this long counts as one billing worker from the end of the last job (steady IDLE).
STEADY_IDLE_S = 150.0

# PROTOCOL 3.2 (definition), 3.6 (UNLABELLED reason) and 6: reason and deviation kind for a
# successful worker poll that lists more RUNNING rows than workers.max (RunPod's pod-lifecycle
# fallback). Such a poll counts as a failed poll in every spend and stop rule, except that it also
# ends the open job's credit for good (PROTOCOL 6, Credit, condition (2)), and it decides no label.
STATUS_UNRELIABLE = "status_unreliable"

# --- Stop rules (PROTOCOL 6) --------------------------------------------------------------------

# A job still not picked up start_max_s + PICKUP_STALL_EXTRA_S after P0 stops the run, where P0 is
# the earlier poll of the first pair of usable polls, at least ADVANCE_WINDOW_S apart, that
# confirms a row awake while the job is IN_QUEUE, with P0 after its submit. The rule never fires
# before that pair is confirmed.
PICKUP_STALL_EXTRA_S = 300.0

# A job with no 200 /status answer for this long has an unknown fate: the run stops.
STATUS_LOST_S = 600.0

# PROTOCOL 6: consecutive /status 404s that decide a job's fate; only a 200 answer resets the count.
STATUS_404_LIMIT = 5

# The client-side poll deadline of a job: submit_wall + policy.ttl + policy.executionTimeout + this.
POLL_DEADLINE_MARGIN_S = 60.0

# Worker polls blocked by 429 for longer than this (with no usable poll: a successful poll that
# is not status-unreliable) stop the run.
THROTTLE_STOP_S = 600.0

# PROTOCOL 6: after a cuda_fault or cuda_oom failure the handler exits this long after answering
# (handler/bench_handler.py keeps an equal copy, checked by a test). The driver pauses this +
# CUDA_FAULT_PAUSE_MARGIN_S (40 s) before the next submit, also after a process_faulted failure.
CUDA_FAULT_EXIT_DELAY_S = 30.0

# Stop reasons new in v0.5.
STOP_PICKUP_STALL = "pickup_stall"
STOP_STATUS_LOST = "status_lost"
STOP_CANCEL_FAILED = "cancel_failed"
STOP_HANDLER_MISMATCH = "handler_mismatch"

# Every word a `stop` event may carry (ARCHITECTURE "Events"), v0.4's first, then v0.5's. The
# last, `marker`, is the addendum's (AD13): an unacknowledged stop-everything marker found when
# the run reads the ledger before an episode, or before E0's hold.
STOP_REASONS = (
    "spend_cap", "admit_denied", "balance_drop", "consecutive_failures", "fatal_failure",
    "unhealthy", "censored_twice", "throttled", "unexpected_gpu", "no_scale_down", "verify_failed",
    "create_unknown", "signal", "error",
    STOP_PICKUP_STALL, STOP_STATUS_LOST, STOP_CANCEL_FAILED, STOP_HANDLER_MISMATCH,
    "marker",
)

# --- Teardown (PROTOCOL 5.6) --------------------------------------------------------------------

# DELETE attempts per teardown, and the waits between them (len(TEARDOWN_RETRY_S) ==
# TEARDOWN_ATTEMPTS - 1). A throttle wait between two attempts replaces the spaced wait when it
# is longer.
TEARDOWN_ATTEMPTS = 5
TEARDOWN_RETRY_S = (10.0, 20.0, 40.0, 60.0)

# PROTOCOL 5.6: the longest single throttle wait (teardown; the create and /run retries of the run
# sequence use the same cap).
THROTTLE_WAIT_CAP_S = 300.0

# A vanished endpoint (a 404 for an id that was sent no DELETE since it was last re-opened;
# PROTOCOL 5.6, AD45) is accepted as deleted only after VANISHED_MIN_LISTS complete lists spanning
# at least VANISHED_MIN_SPAN_S without its id, plus a second GET 404 at least AWAIT_404_STEP_S
# after the first.
AWAIT_404_STEP_S = 30.0
VANISHED_MIN_LISTS = 3
VANISHED_MIN_SPAN_S = 600.0

# --- Bills, the bound check and releases (PROTOCOL 5.7 and 6) -----------------------------------

# A bill is settled by a read at least this long after the run's last confirmed deletion, when
# that read also meets the floor (BILL_SETTLE_S above stays the first read, PROTOCOL 5.7's preview:
# it settles nothing).
BILL_SETTLED_S = 86_400.0

# The floor a settled read must meet: billed GPU USD >= lowest allowed rate x max(sum of COMPLETED
# executionTime, proven-RUNNING time) - BILL_FLOOR_SLACK_USD.
BILL_FLOOR_SLACK_USD = 0.001

# The bound check: a stored bill read of a run (preview or settled) with billed GPU USD > observed +
# max(BOUND_CHECK_MIN_USD, BOUND_CHECK_FRACTION x observed) sets the run's bound_check_failed
# marker (MARKER_REASONS below), which refuses while it is unacknowledged.
BOUND_CHECK_MIN_USD = 0.005
BOUND_CHECK_FRACTION = 0.02

# A run whose bill is settled commits billed total + max(RELEASE_MIN_USD, RELEASE_FRACTION x
# billed total), never less than its floor, whether or not its own wrap-up finalised it; when the
# settled bill fails the bound check, never less than its observed bound either (its
# bound_check_failed marker handles the failure; PROTOCOL 6, Commitments).
RELEASE_MIN_USD = 0.01
RELEASE_FRACTION = 0.02

# A run whose non-GPU charges (cpu, disk, fee) exceed this prints a warning and reports them.
NON_GPU_WARN_USD = 0.01

# A per-endpoint bill read is refused when metadata.totals.totalAmount differs from the sum of its
# records by more than this x max(1, number of records).
BILLING_TOTALS_TOLERANCE_USD = 0.0001

# Documented serverless list prices per GPU type id (USD per GPU-second). preflight refuses a
# catalog price for an allowed type below MIN_PRICE_FRACTION of its list price, and refuses an
# allowed type that has no list price here.
LIST_PRICES_USD_S = MappingProxyType({"NVIDIA A40": 0.00034, "NVIDIA L40S": 0.00053})
MIN_PRICE_FRACTION = 0.5

# Reasons of the stop-everything markers kept in the ledger (plan, preflight and run refuse on
# every account while one is unacknowledged, and a running run stops with reason `marker` at its
# next episode, or before E0's hold). `bills` and preflight set the last two under the ledger
# lock, at most one of each per run (PROTOCOL 5.7 and 6): bound_check_failed when any stored bill
# read of a run (preview or settled) has billed GPU USD > observed + max(BOUND_CHECK_MIN_USD,
# BOUND_CHECK_FRACTION x observed); bill_below_floor when a read made at least BILL_SETTLED_S after
# the run's last confirmed deletion is below the floor.
MARKER_REASONS = (
    "hour_bucket_alarm", "balance_drop", "production_changed", "teardown_incomplete",
    "bound_check_failed", "bill_below_floor",
)

# --- Clock (PROTOCOL 3.1 and 5.2) ---------------------------------------------------------------

# preflight and run refuse when the whole clock-offset interval from a RunPod Date header lies
# outside +-CLOCK_OFFSET_LIMIT_S.
CLOCK_OFFSET_LIMIT_S = 1.5

# --- Analysis (PROTOCOL 7) ----------------------------------------------------------------------

# C1: an endpoint passes when |billed - predicted| <= max(1% x billed, C1_RUN_FLOOR_S x worker
# runs in its judged groups), in seconds at the catalog rate.
C1_RUN_FLOOR_S = 1.0

# C1 (b): a fold's constant for a start kind rests on FOLD_MIN_SESSIONS sessions from at least
# this many other endpoints.
FOLD_MIN_ENDPOINTS = 2

# C2 is evaluable only when each arm's 60 s cell has at least this many analysable starts.
C2_MIN_STARTS = 8

# PROTOCOL 3.6 rule 5: COLD_PULL needs the serving worker INITIALIZING in at least this many
# consecutive usable polls that span at least COLD_PULL_INITIALIZING_S after submit and lie no
# later than the process start - CLOCK_SLACK_S, the last of them at most MAX_POLL_GAP_S before the
# process start.
COLD_PULL_MIN_POLLS = 4

# PROTOCOL 3.6 and 7: UNLABELLED reason for a job never picked up (no output with a pickup stamp
# and no IN_PROGRESS (or RUNNING) status seen; delayTime is not used).
NO_PICKUP = "no_pickup"

# --- The keyed process (ARCHITECTURE principle 5) -------------------------------------------------

# bin/s2zb starts Python with `env -i` and these variables only; check_process refuses any other
# name (DYLD_* included).
ALLOWED_ENV_KEYS = frozenset({"HOME", "PATH", "LANG", "TERM", "__CF_USER_TEXT_ENCODING"})

# --- Event vocabulary (ARCHITECTURE "Events") -----------------------------------------------------

# `workers` event phase: polls between verification and teardown (E0's hold included), and
# teardown drain polls (any process).
POLL_PHASE_RUN = "run"
POLL_PHASE_DRAIN = "drain"

# Every `deviation` kind.
DEVIATION_KINDS = frozenset({
    # v0.4
    "host_sleep", "gap_tolerance", "relist_failed", "balance_unavailable", "cancel_failed",
    "teardown_refused", "teardown_error", "teardown_incomplete", "gpu_outside_allowed",
    "gpu_unreported", "cuda_fault_pause", "unpriced_excluded_type",
    # v0.5
    STATUS_UNRELIABLE, "billing_rows_over_max", "shape_novelty", "clock_step", "clock_offset",
    "vanished", "vanished_accepted", "reopened_deleted", "deleted_unconfirmed", "patch_refused",
    "account_mismatch", "own_name_leftover", "production_changed", "refresh_worker",
    "marker_acked", "torn_tail",
    # v0.5, second addendum: a waived bill (AD43) and a re-pointed freeze tag (AD49)
    "bill_waived", "freeze_moved",
})

# Documented key sets of the bodies whose fields the driver fingerprints (shape_novelty) and the
# contract test compares (tests/test_contracts.py). From the contracts digest; shapes only.
STATUS_BODY_KEYS = frozenset({"id", "status", "delayTime", "executionTime", "workerId", "output", "error"})
WORKERS_BODY_KEYS = frozenset({"endpointVersion", "summary", "workers"})
WORKERS_SUMMARY_KEYS = frozenset({"running", "idle", "initializing", "throttled", "unhealthy", "total"})
WORKER_ROW_KEYS = frozenset({
    "id", "status", "isStale", "version", "gpuCount", "image", "uptimeSeconds", "gpuTypeId",
    "dataCenterId", "startedAt",
})
BILLING_BODY_KEYS = frozenset({"records", "metadata"})
BILLING_RECORD_KEYS = frozenset({
    "startTime", "endTime", "serverlessId", "totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount",
})
BILLING_METADATA_KEYS = frozenset({"query", "recordCount", "uniqueServerlessCount", "totals"})

"""numbers.json, tables.md, the Pilot section and the calibration summary (PROTOCOL section 7).

Why a separate, offline module: the driver holds API keys and imports only the standard library,
while analysis runs later over the append-only raw logs. Everything here uses s2zbench.stats, so it
needs neither numpy nor scipy and gives the same numbers on any stock Python; matplotlib lives in
figures.py.

Inputs (PROTOCOL 7; ARCHITECTURE "analysis.py" [M14, AD43, AD50]). Each run is read only up to its
first `recovery_start` (jsonl.before_marker), because what follows comes from `teardown --run`, not
from the run. One reader takes the whole file: the deviation counts per run and kind count every
`deviation` event of the file and read nothing else from them (the owner's `ack`, `bills --waive`
and `teardown --run` deviations of a crashed run come after its marker). E0, the calibration arm,
is left out of every section of numbers.json and is not counted there either: its runs go to
calibration.json (`calibration_summary`), and only the first E0 run's
protocol_confirmatory_sha256 reaches numbers.json [AD2]. E1 appears only in the `pilot` section
[ST2]. So the public export, which leaves E0 out, reproduces numbers.json. Every other run with a
run_start is analysed and reported, re-attempts included [ST5].

What summarize() computes (numbers.json schema s2zb.numbers.v5):
- inputs: per run its arm, model, settings, start time, attempt and, for E2-E4, whether it counts
  toward MAX_ATTEMPTS (a `marker` stop whose markers all name other runs does not [AD44]); its
  polls (usable, status-unreliable [M2], failed) and its deviation count;
- not_run [M6]: every (arm, model) of the plan with no run_start (E0 never);
- reattempts_not_made [AD48, AD65] and cannot_run [AD67]: the re-attempts owed but not made, and
  the owner's `plan --cannot-run` statements;
- labels: a start-regime label for every job (s2zbench.labeller), UNLABELLED by reason and arm;
- warm handler time per model x GPU (RQ2) and start-up components with job and cluster bootstrap
  CIs (RQ3);
- regime shares by arm and gap with Wilson CIs (RQ4), each endpoint's first start apart;
- C2 [M7]: existing-process starts (RESUMED or PRE_STARTED) at the 60 s gap, E3 against E2, a
  one-sided Fisher exact test, evaluable only with C2_MIN_STARTS analysable starts per arm, plus
  RESUMED-only shares, per-endpoint counts and an exact permutation test over endpoints;
- gap_backstop [M8]: each start's idle gap from the previous picked-up job, flagged outside the
  target +- the run's gap tolerance;
- price_performance [M12]: the paired L40S/A40 warm-time ratio against the break-even, the L40S
  rate of E4's first run_start over the A40 rate of E2's first run_start;
- cost per image (RQ6); C1 as the reconcile report states it; the starts never picked up beside
  the CAPACITY_WAIT counts [M9];
- bill_components [L12]: non-GPU sums per run from its latest stored reads;
- descriptive: COLD_CACHED starts with initialising time [M3] and restored or cloned processes
  [HD2];
- deviations: counts per run and kind (whole file), `.torn` sidecars [L3], shape novelty, and the
  report-level deviations (analysis files changed, several freezes, a changed Confirmatory
  subsection);
- code [H3, AD1, AD2, AD25, AD49] and fingerprints [A6];
- pilot [ST2, AD3, AD18, AD36-AD38, AD78, AD88]: every E1 run with its status table, window
  decisions, calibration values, THROTTLED rows whose clock advanced, rows seen INITIALIZING with a
  startedAt, worker ids that lost their container clock, and warm times marked as pilot values.

Shared rules are used from their owners, never copied: worker rows mean what s2zbench.workerstate
says, the idle timeout comes from costmodel.idle_timeout_from_events, the worker-to-GPU map from
costmodel.gpu_map, labels from s2zbench.labeller and thresholds from s2zbench.constants. Rates come
only from each run's run_start.rates: without them costs say "rates not recorded", nothing is
substituted.

Stored bill reads [AD82]: only <bills>/<account>/<read>.json files are read (the storage rule), and
a document marked "identity_ok": false is skipped without a trace, like everything under an
`identity_mismatch` folder: such a read was made while the account identity did not match, counts
for nothing, and the public export leaves it out.

Order [AD95]. The public export reproduces numbers.json exactly, list order included, and its
endpoint, worker and job ids are pseudonyms that sort differently from the private ids. So the
lists copied from the reconcile report keep reconcile's order (reconcile.ENDPOINT_ORDER), and every
per-endpoint list built here follows the same rule: each run has its own endpoint, so the runs are
taken in (arm, model, run_start wall time) order, the run id only as the final tie-break, and every
per-run list follows them. Lists of worker ids within a run go by time, then by each id's first
appearance in the run's polls, which the pseudonyms keep; the id itself is only the final
tie-break. The lists whose order is time itself keep run_start.t_wall order (inputs.runs, the Pilot
runs, cannot_run). Given a public export (its run directories <export>/runs/<run>, beside the
manifest), the `.torn` counts come from the manifest's `torn` key, since the export holds no
sidecar.

The outputs name runs by run_id and jobs by job_seq. Raw endpoint, worker and job ids are join keys
only and are scrubbed from everything written, as a second line of defence behind
sanitize.export_public.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

from s2zbench import constants, costmodel, jsonl, labeller, reconcile, stats, workerstate
from s2zbench.clock import utc_iso

# v5 (PROTOCOL v0.5): E0 left out, E1 only in the pilot section, the v0.5 C2 and break-even, the
# gap backstop, and the not_run, reattempts_not_made, cannot_run, bill_components, descriptive,
# deviations, code, fingerprints and pilot sections.
SCHEMA = "s2zb.numbers.v5"
CALIBRATION_SCHEMA = "s2zb.calibration.v1"
C2_GAP_S = 60.0
C2_ALPHA = 0.05
C2_ARM_ON, C2_ARM_OFF = "E3", "E2"
# PROTOCOL 7: an existing-process start is RESUMED or PRE_STARTED (its process existed before the submit).
EXISTING_PROCESS_LABELS = (labeller.RESUMED, labeller.PRE_STARTED)
GPU_BASE, GPU_ALT = "A40", "L40S"
# RQ5 [M12]: the break-even is the alt rate of the alt arm's first run_start over the base rate of
# the base arm's first run_start.
BREAK_EVEN_BASE = ("E2", "NVIDIA A40")
BREAK_EVEN_ALT = ("E4", "NVIDIA L40S")
RATES_NOT_RECORDED = "rates not recorded"
BOOT_SEED = 20261211
N_BOOT = 2000
MAX_BURST = 4
GAP_MATCH_S = 0.5
# PROTOCOL 7, C2 sensitivity: above this many label assignments, PERMUTATION_DRAWS seeded draws.
PERMUTATION_MAX_EXACT = 100_000
PERMUTATION_DRAWS = 10_000
# PROTOCOL 7's gap backstop tolerance (target +- 2 s), used when run_start.globals lacks gap_tolerance_s.
GAP_TOLERANCE_S = 2.0
# The arms that appear only in the pilot section: the pilot arms less the calibration arm (E1).
PILOT_ONLY_ARMS = constants.PILOT_ARMS - {constants.CALIBRATION_ARM}
# AD25: the analysis files whose changes after the freeze are listed as deviations; gates.py
# counts too, because this module imports it for is_public_export [AD138]. driver.ANALYSIS_FILES
# is the same list.
ANALYSIS_FILES = (
    "s2zbench/labeller.py", "s2zbench/workerstate.py", "s2zbench/costmodel.py", "s2zbench/reconcile.py",
    "s2zbench/analysis.py", "s2zbench/stats.py", "s2zbench/figures.py", "s2zbench/constants.py", "s2zbench/jsonl.py",
    "s2zbench/gates.py",
)
# A6: the body types of run_end.fingerprints, and the bill bodies whose documented keys stand in
# for stored bodies (the public export drops unknown keys of stored bills, so they are never re-read).
FINGERPRINT_BODIES = ("status", "workers", "worker_row", "workers_summary")
BILL_BODY_KEYS = {
    "billing": constants.BILLING_BODY_KEYS,
    "billing_record": constants.BILLING_RECORD_KEYS,
    "billing_metadata": constants.BILLING_METADATA_KEYS,
}
# The stop details that make `error` and `create_unknown` listed re-attempt causes [AD22, AD46].
LOST_RUN_ANSWER = "the /run answer was lost"
NOTHING_CREATED = "nothing was created"
AMOUNT_FIELDS = ("totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount")
NON_GPU_FIELDS = ("cpuAmount", "diskAmount", "feeAmount")
# The fields of one window decision (labeller evidence gap_polls.decisions [AD3, AD36]).
DECISION_KEYS = ("t_recv", "decision", "status", "clock_age_s", "ct_minus_e_s", "late_stop_s")
# PROTOCOL 8's caveats and RQ4's scope, disclosed with the results [M13].
CAVEATS = (
    "Start regimes are measured with FlashBoot on after 1, 10 and 60 minutes of idle time (E3), and with FlashBoot "
    "off after 1 minute only (E2, E4); nothing is claimed for FlashBoot off after longer gaps.",
    "Host image caches depend on the owner's production footprint in the same GPU pools and on earlier bench runs, "
    "so COLD_PULL against COLD_CACHED shares and platform start times are confounded with both.",
    "The arms ran in a fixed order (E0 to E4), days apart, so arm and calendar time are confounded.",
    "Whether the bench's pinned image digests equal production's live digests is not checked.",
    "Resumes may cluster by endpoint and host while the Fisher test and the Wilson CIs treat starts as independent; "
    "hence C2's endpoint-level permutation test.",
    "E1 ran two of the four images, on A40 (schnell, then Krea): the images of HiDream and Qwen were first exercised "
    "in E2, and the L40S pool in E4.",
)

# Start-up components in the order a start happens (RQ3); the handler's phases, in its order,
# between the client-side and the per-job parts.
STARTUP_COMPONENTS = (
    "platform_start_s",  # client submit -> process start, new processes started after submit
    "interpreter_s",  # process start -> the decoder's first line (T0)
    "handler_setup_s",  # T0 -> first recorded phase: decompress, decode and exec the handler
    "safety_check_s",  # the refusal check on the environment, a benchmark-only step
    "process_identity_s",  # /proc reads for the process identity, a benchmark-only step
    "residency_scan_s",  # the mincore scan, a benchmark-only step
    "import_runpod_s",
    "import_torch_s",
    "cuda_init_s",
    "gpu_identity_s",  # GPU name, memory and salted UUID hash (may run nvidia-smi)
    "model_load_s",
    "classifier_load_s",
    "ready_to_pickup_s",  # ready -> pickup: serverless loop start and first job fetch
    "first_inference_overhead_s",  # first job's generate_s minus the warm median
)
TOTAL_COMPONENT = "proc_start_to_pickup_s"
PLATFORM_START_LABELS = frozenset({labeller.COLD_PULL, labeller.UNHEALTHY_RESTART, labeller.COLD_CACHED})
# Fields of a reconcile report whose values are raw endpoint ids (sanitize's endpoint id fields,
# plus C1Verdict.in_sample_endpoints), and what a raw id looks like.
_REPORT_ID_FIELDS = frozenset({"endpoint_id", "endpointId", "serverlessId", "endpoint_ids", "in_sample_endpoints", "endpoint"})
_ID_TEXT = re.compile(r"[A-Za-z0-9_-]{6,128}")
# M9: the /status values that prove a pickup (the labeller's rule; delayTime is never used).
_PICKUP_STATUSES = frozenset({"IN_PROGRESS", "RUNNING"})

T = TypeVar("T")


# --- loading -------------------------------------------------------------------------------


class RunSkipped(Exception):
    """A run directory that cannot be analysed without guessing; summarize() reports why."""


@dataclass(frozen=True)
class _Poll:
    """One `workers` event as workerstate classifies it: the poll time (t_recv, else t_wall), the
    PollView (failed polls have ok False; status-unreliable ones reliable False [S3]) and the phase."""

    t: float
    view: workerstate.PollView
    phase: str | None

    @property
    def usable(self) -> bool:
        return self.view.usable


@dataclass
class _RunFile:
    """One run directory read once: every event, the events before the first recovery_start, and
    its run_start. E0 is recognised here, before anything about it can reach numbers.json."""

    path: Path
    events_all: list[dict[str, Any]]
    events: list[dict[str, Any]]
    digest: str
    start: Mapping[str, Any]
    run_id: str

    @property
    def arm(self) -> str | None:
        return _str(self.start.get("arm"))

    @property
    def model(self) -> str | None:
        return _str(self.start.get("model"))

    @property
    def start_wall(self) -> float | None:
        return _num(self.start.get("t_wall"))

    @property
    def attempt(self) -> int | None:
        return _int(self.start.get("token_attempt"))

    @property
    def stop(self) -> Mapping[str, Any] | None:
        """The run's stop event: only the first stop of a run is logged."""
        return _first(self.events, "stop")


@dataclass
class Run:
    """One run directory: its settings and its raw events (before the first recovery_start)."""

    run_id: str
    arm: str
    model: str
    gpu: str
    flashboot: str | None
    idle_timeout_s: float
    endpoint_ids: frozenset[str]
    events: list[dict[str, Any]]
    events_sha256: str
    rates: dict[str, float]
    rates_source: str | None
    worker_gpu: dict[str, str]
    flagged_episodes: frozenset[int]
    output_schemas: dict[str, int]
    end_status: str | None  # run_end.status: completed, stopped or error
    stop_reasons: list[str]
    n_deviations: int  # deviation events of the whole file [AD43, AD50]
    warnings: list[str]
    start_wall: float | None = None
    attempt: int | None = None
    stop: Mapping[str, Any] | None = None
    deviations: tuple[Mapping[str, Any], ...] = ()  # every deviation event of the file
    run_start: Mapping[str, Any] = field(default_factory=dict)
    torn: tuple[int, int] = (0, 0)  # .torn sidecar files, moved fragments [L3]
    workers_max: int = 1
    uptime_lag_s: float = constants.UPTIME_LAG_S
    bill_initializing: bool = True
    gap_tolerance_s: float = GAP_TOLERANCE_S
    polls: tuple[_Poll, ...] = ()
    deleted_walls: tuple[float, ...] = ()  # endpoint_deleted events of the whole file


@dataclass
class Job:
    """One job_done with its submit, its label and the handler output it carried."""

    run: Run
    job_seq: int | None
    episode: int | None
    role: str | None
    gap_target_s: float | None
    prompt_idx: int | None
    seed: int | None
    status: str | None
    failed: bool
    failure_type: str | None
    censored: bool
    first_start_after_create: bool
    kind: str
    label: str
    modifiers: list[str]
    evidence: dict[str, Any]
    proc: Mapping[str, Any]
    job: Mapping[str, Any]
    startup: Mapping[str, Any] | None
    submit_wall: float | None
    exec_s: float | None
    worker_id: str | None  # join key only; never written out
    delay_ms: float | None = None
    client_terminal_wall: float | None = None
    # (t_wall, http_status, job status) of every logged /status answer for the job, in time order.
    status_answers: tuple[tuple[float, int | None, str | None], ...] = ()
    pickup_seen: bool | None = None  # job_done.pickup_seen, the driver's M9 flag
    failure_pickup_wall: float | None = None
    # M8: the endpoint's first start (episode 0, or no earlier picked-up job), the idle gap from the
    # previous picked-up job, and whether it lies outside the target +- the run's gap tolerance.
    first_start: bool = False
    idle_gap_s: float | None = None
    gap_flagged: bool = False

    @property
    def served_before(self) -> int | None:
        counter = _int(self.job.get("jobs_served_before"))
        if counter is not None:
            return counter
        return 0 if self.startup is not None else None

    @property
    def pickup_wall(self) -> float | None:
        return _num(self.job.get("pickup_wall"))

    @property
    def end_wall(self) -> float | None:
        return _num(self.job.get("end_wall"))

    @property
    def handler_s(self) -> float | None:
        """In-worker handler time: pickup to end, else the sum of its timed parts.

        Rounded to microseconds: differences of epoch walls near 1.7e9 carry ~1e-7 s of float
        noise, which would otherwise split ECDF ties and per-prompt medians.
        """
        if self.pickup_wall is not None and self.end_wall is not None and self.end_wall >= self.pickup_wall:
            return round(self.end_wall - self.pickup_wall, 6)
        parts = [_num(self.job.get(k)) for k in ("generate_s", "classify_s", "encode_s")]
        return round(math.fsum(parts), 6) if all(p is not None for p in parts) else None  # type: ignore[arg-type]

    @property
    def cluster(self) -> tuple[str, str]:
        """(basis, key) for the cluster bootstrap: one physical GPU, else one boot, else the job."""
        gpu = _str(self.proc.get("gpu_uuid_hash"))
        if gpu:
            return "gpu_uuid_hash", gpu
        boot = _str(self.proc.get("boot_id"))
        if boot:
            return "boot_id", boot
        return "job", f"{self.run.run_id}:{self.job_seq}"

    @property
    def gpu_type(self) -> str | None:
        """The catalog GPU type the serving worker was listed with, else torch's device name."""
        listed = self.run.worker_gpu.get(self.worker_id) if self.worker_id else None
        return listed or _str(self.proc.get("gpu_name"))

    @property
    def flagged(self) -> bool:
        return self.episode is not None and self.episode in self.run.flagged_episodes

    @property
    def unlabelled_reason(self) -> str | None:
        """Why the labeller left the job UNLABELLED (evidence['reason']); None for a labelled job."""
        if self.label != labeller.UNLABELLED:
            return None
        return _str(self.evidence.get("reason")) or "unknown"

    @property
    def picked_up(self) -> bool:
        """M9's pickup evidence: an output or failure with a pickup stamp, or a /status answer that
        showed IN_PROGRESS or RUNNING (the driver's job_done.pickup_seen applies the same rule).
        delayTime is never used."""
        if self.pickup_seen is True or self.pickup_wall is not None or self.failure_pickup_wall is not None:
            return True
        return any((status or "").upper() in _PICKUP_STATUSES for _, _, status in self.status_answers)

    @property
    def never_picked_up(self) -> bool:
        """[M9] The labeller's UNLABELLED `no_pickup` jobs. They are the jobs without M9's pickup
        evidence, so a job counts when either says so: the two read one rule."""
        return self.unlabelled_reason == constants.NO_PICKUP or not self.picked_up

    @property
    def pickup_identity_mismatch(self) -> list[str] | None:
        """[HD2] The handler's pickup re-read: the names that disagreed with the start-up values
        ([] when all agree, None when no check could run). A non-empty list marks a restore or a
        clone. The labeller's evidence carries the same value; the output is its source."""
        identity = self.evidence.get("identity")
        if isinstance(identity, Mapping) and "pickup_identity_mismatch" in identity:
            value = identity.get("pickup_identity_mismatch")
        else:
            pickup = self.job.get("pickup_identity")
            value = pickup.get("mismatch") if isinstance(pickup, Mapping) else None
        return [name for name in value if isinstance(name, str)] if isinstance(value, list) else None


def load_run(run_dir: str | Path) -> Run:
    """Read one run directory's events.jsonl and the settings recorded in it [M14].

    Raises RunSkipped when the events hold no idle timeout: WARM against RESUMED depends on it, and
    costmodel.idle_timeout_from_events is the one rule every consumer shares, so no default stands
    in for it.
    """
    path = Path(run_dir)
    if not (path / "events.jsonl").is_file():
        raise FileNotFoundError(f"no events.jsonl in {path}")
    return _build_run(_read_run_file(path))


def _read_run_file(path: Path) -> _RunFile:
    events_path = path / "events.jsonl"
    digest = hashlib.sha256(events_path.read_bytes()).hexdigest()
    events_all = [e for e in jsonl.read_jsonl(events_path) if isinstance(e, dict)]
    events = jsonl.before_marker(events_all)
    start = _first(events, "run_start") or {}
    run_id = _str(start.get("run_id")) or next((e["run_id"] for e in events if _str(e.get("run_id"))), None) or path.name
    return _RunFile(path=path, events_all=events_all, events=events, digest=digest, start=start, run_id=run_id)


def _build_run(rf: _RunFile) -> Run:
    events, start = rf.events, rf.start
    settings = start.get("settings") if isinstance(start.get("settings"), Mapping) else {}
    verified = _first(events, "endpoint_verified") or {}
    warnings: list[str] = []
    run_id = rf.run_id
    if not start:
        warnings.append(f"{run_id}: no run_start event; arm, model and settings are unknown")
    try:
        idle = costmodel.idle_timeout_from_events(events)
    except (ValueError, KeyError) as err:  # ARCHITECTURE says only that it raises
        raise RunSkipped(f"no usable idle timeout in run {run_id} ({err})") from err
    rates, rates_source = _recorded_rates(run_id, start, warnings)
    worker_gpu = costmodel.gpu_map(events)
    end = _last(events, "run_end") or {}
    end_status = _str(end.get("status"))
    stop_reasons = [_str(e.get("reason")) or "unknown" for e in events if e.get("type") == "stop"]
    if end_status != "completed":
        reasons = f" ({', '.join(stop_reasons)})" if stop_reasons else ""
        warnings.append(f"{run_id}: the run ended {end_status or 'without a run_end event'}{reasons}; its numbers cover what ran")
    schemas = _output_schemas(events)
    unexpected = sorted(s for s in schemas if s != constants.JOB_SCHEMA)
    if unexpected:
        n = sum(schemas[s] for s in unexpected)
        warnings.append(f"{run_id}: {n} job output(s) use a schema other than {constants.JOB_SCHEMA}: {', '.join(unexpected)}")
    workers_max, bill_initializing, lag = _poll_settings(start, verified)
    deviations = tuple(e for e in rf.events_all if e.get("type") == "deviation")
    deleted = tuple(t for t in (_num(e.get("deleted_wall")) for e in rf.events_all if e.get("type") == "endpoint_deleted") if t is not None)
    torn, torn_note = _run_torn(rf)
    if torn_note:
        warnings.append(torn_note)
    return Run(
        run_id=run_id,
        arm=_str(start.get("arm")) or "unknown",
        model=_str(start.get("model")) or _model_from_outputs(events) or "unknown",
        gpu=_gpu_class(settings, verified, worker_gpu),
        flashboot=_flashboot(settings.get("flashboot", verified.get("flashboot"))),
        idle_timeout_s=idle,
        endpoint_ids=frozenset(_endpoint_ids(events)),
        events=events,
        events_sha256=rf.digest,
        rates=rates,
        rates_source=rates_source,
        worker_gpu=worker_gpu,
        flagged_episodes=frozenset(_flagged_episodes(events)),
        output_schemas=schemas,
        end_status=end_status,
        stop_reasons=stop_reasons,
        n_deviations=len(deviations),
        warnings=warnings,
        start_wall=rf.start_wall,
        attempt=rf.attempt,
        stop=rf.stop,
        deviations=deviations,
        run_start=start,
        torn=torn,
        workers_max=workers_max,
        uptime_lag_s=lag,
        bill_initializing=bill_initializing,
        gap_tolerance_s=_gap_tolerance(start),
        polls=_run_polls(rf),
        deleted_walls=deleted,
    )


def _run_polls(rf: _RunFile) -> tuple[_Poll, ...]:
    """The run's classified polls under the settings the labeller and teardown read
    (_poll_settings): the one source of every pilot and calibration list, throttled_advancing_entries
    included, so `run`'s closing summary and `report --calibration` read the same polls [AD84]."""
    verified = _first(rf.events, "endpoint_verified") or {}
    workers_max, bill_initializing, lag = _poll_settings(rf.start, verified)
    return _polls_of(rf.events, workers_max=workers_max, bill_initializing=bill_initializing, lag_s=lag)


def _poll_settings(start: Mapping[str, Any], verified: Mapping[str, Any]) -> tuple[int, bool, float]:
    """(workers_max, bill_initializing, uptime lag) of a run, as the labeller and teardown read them:
    run_start.workers_max, else endpoint_verified.workers.max, else 1; run_start.globals.bill_initializing,
    else True (the strict default); run_start.rule_constants.uptime_lag_s, else UPTIME_LAG_S."""
    workers = verified.get("workers") if isinstance(verified.get("workers"), Mapping) else {}
    workers_max = next((n for n in (_int(start.get("workers_max")), _int(workers.get("max"))) if n is not None and n >= 1), 1)
    globals_ = start.get("globals") if isinstance(start.get("globals"), Mapping) else {}
    bill_initializing = globals_.get("bill_initializing") if isinstance(globals_.get("bill_initializing"), bool) else True
    rules = start.get("rule_constants") if isinstance(start.get("rule_constants"), Mapping) else {}
    lag = _num(rules.get("uptime_lag_s"))
    return workers_max, bill_initializing, lag if lag is not None and lag >= 0 else constants.UPTIME_LAG_S


def _gap_tolerance(start: Mapping[str, Any]) -> float:
    """M8's tolerance: run_start.globals.gap_tolerance_s, else PROTOCOL 7's 2 s."""
    globals_ = start.get("globals") if isinstance(start.get("globals"), Mapping) else {}
    value = _num(globals_.get("gap_tolerance_s"))
    return value if value is not None and value >= 0 else GAP_TOLERANCE_S


def _polls_of(events: Sequence[Mapping[str, Any]], *, workers_max: int, bill_initializing: bool, lag_s: float) -> tuple[_Poll, ...]:
    """Every `workers` event as a classified poll, in log order (a backward wall step keeps the
    order the polls were made in). A poll is successful when RunPod answered 200 with a workers
    list, and usable when it is also not status-unreliable: by the event's own flag or by
    workerstate's rule (the labeller's reading [M2])."""
    out = []
    for event in events:
        if event.get("type") != "workers":
            continue
        t = _num(event.get("t_recv"))
        t = t if t is not None else _num(event.get("t_wall"))
        if t is None:
            continue
        rows = event.get("workers")
        ok = _int(event.get("http_status")) == 200 and isinstance(rows, list)
        view = workerstate.view(rows if ok else None, t, workers_max=workers_max, bill_initializing=bill_initializing, lag_s=lag_s)
        if ok and event.get("status_unreliable") is True and view.reliable:
            view = replace(view, reliable=False)
        out.append(_Poll(t, view, _str(event.get("phase"))))
    return tuple(out)


def _poll_counts(polls: Sequence[_Poll]) -> dict[str, int]:
    ok = sum(1 for p in polls if p.view.ok)
    usable = sum(1 for p in polls if p.usable)
    return {"total": len(polls), "usable": usable, "status_unreliable": ok - usable, "failed": len(polls) - ok}


def _torn_counts(path: Path) -> tuple[int, int]:
    """[L3] The run's `.torn` sidecars and the fragments moved into them (one header line each)."""
    sidecars = jsonl.torn_sidecars(path)
    fragments = 0
    for sidecar in sidecars:
        try:
            lines = sidecar.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                header = json.loads(line)
            except ValueError:
                continue
            fragments += isinstance(header, dict) and "offset" in header
    return len(sidecars), fragments


def _run_torn(rf: _RunFile) -> tuple[tuple[int, int], str | None]:
    """[L3, AD95] (sidecars, fragments) of one run, and a warning or None.

    Private data: counted from the run's `.torn` sidecar files (_torn_counts). A public export holds
    no sidecar, so for a run directory of one (<export>/runs/<run>, the folder the driver passes,
    beside the export's manifest.json) the counts come from the manifest's
    torn.by_run[<the run id as the export names it>], which sanitize counted from the private data
    the same way; numbers.deviations and the Pilot entries then reproduce. An export whose manifest
    lacks the run's counts falls back to the files, with a warning, because its counts are unknown."""
    root = rf.path.parent.parent
    torn = _export_torn(root)
    if torn is None:
        return _torn_counts(rf.path), None
    by_run = torn.get("by_run")
    entry = by_run.get(rf.run_id) if isinstance(by_run, Mapping) else None
    counts = tuple(entry.get(key) for key in ("sidecars", "fragments")) if isinstance(entry, Mapping) else ()
    if len(counts) == 2 and all(_int(n) is not None and n >= 0 for n in counts):
        return (_int(counts[0]), _int(counts[1])), None  # type: ignore[return-value]
    return _torn_counts(rf.path), (f"{rf.run_id}: the public export's manifest carries no torn counts for this run, so "
                                   "its .torn sidecars are counted from the files, which an export does not hold")


def _export_torn(root: Path) -> Mapping[str, Any] | None:
    """manifest.torn of the public export at `root` ({} when its manifest has none), or None when
    `root` holds no public export (gates.is_public_export, the rule's owner, imported here only, as
    sanitize does, so that analysis loads gates only to read an export)."""
    from s2zbench import gates

    if not gates.is_public_export(root):
        return None
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    torn = manifest.get("torn") if isinstance(manifest, Mapping) else None
    return torn if isinstance(torn, Mapping) else {}


def jobs_for(run: Run) -> list[Job]:
    """Label the run's jobs and join each job_done with its submit."""
    # One directory is one run: an event missing its run_id must not split the polls from the jobs.
    events = [e if e.get("run_id") == run.run_id else {**e, "run_id": run.run_id} for e in run.events]
    labels = labeller.label_jobs(events, run.idle_timeout_s)
    dones = [e for e in run.events if e.get("type") == "job_done"]
    submits_by_id, submits_by_seq = {}, {}
    for e in run.events:
        if e.get("type") == "submit":
            if _str(e.get("job_id")):
                submits_by_id.setdefault(e["job_id"], e)
            if _int(e.get("job_seq")) is not None:
                submits_by_seq.setdefault(_int(e.get("job_seq")), e)
    answers = _status_answers(run.events)
    jobs = []
    seen_start = False
    for done, lab in zip(dones, labels):
        submit = submits_by_id.get(_str(done.get("job_id")) or "") or submits_by_seq.get(_int(done.get("job_seq"))) or {}
        output = _mapping(done.get("output")) or {}
        failure = _mapping(output.get("failure")) or _mapping(done.get("failure"))
        error = _mapping(done.get("error"))
        episode = _int(submit.get("episode"))
        status = _str(done.get("status"))
        role = _str(submit.get("role"))
        # Episode 0 waits after endpoint creation, not after a job, so its start cannot be a
        # resume; without episode numbers, the run's first start stands in for it.
        first_start = role == "start" and (episode == 0 or (episode is None and not seen_start))
        seen_start = seen_start or role == "start"
        kind = _str(output.get("kind")) or ("noop" if role == "noop" else "generate")
        failure_pickup = next((t for t in (_num((m or {}).get("pickup_wall")) for m in (failure, error)) if t is not None), None)
        jobs.append(
            Job(
                run=run,
                job_seq=_int(done.get("job_seq")),
                episode=episode,
                role=role,
                gap_target_s=_num(submit.get("gap_target_s")),
                prompt_idx=_int(submit.get("prompt_idx")),
                seed=_int(submit.get("seed")),
                status=status,
                failed=status != "COMPLETED" or failure is not None,
                failure_type=(_str(failure.get("type")) or "unknown") if failure is not None else None,
                censored=done.get("censored") is True,
                first_start_after_create=first_start,
                kind=kind,
                label=lab.label,
                modifiers=list(lab.modifiers),
                evidence=lab.evidence,
                proc=_mapping(output.get("proc")) or {},
                job=_mapping(output.get("job")) or {},
                startup=_mapping(output.get("startup")),
                submit_wall=_num(submit.get("submit_wall")),
                exec_s=None if _num(done.get("exec_ms")) is None else _num(done.get("exec_ms")) / 1000.0,
                worker_id=_str(done.get("worker_id")) or _str((_mapping(output.get("proc")) or {}).get("worker_id")),
                delay_ms=_num(done.get("delay_ms")),
                client_terminal_wall=_num(done.get("client_terminal_wall")),
                status_answers=tuple(answers.get(_str(done.get("job_id")) or "", ())),
                pickup_seen=done.get("pickup_seen") if isinstance(done.get("pickup_seen"), bool) else None,
                failure_pickup_wall=failure_pickup,
            )
        )
    _gap_backstop(jobs, run.gap_tolerance_s)
    return jobs


def _gap_backstop(jobs: Sequence[Job], tolerance_s: float) -> None:
    """[M8] Each start's idle gap = its accepted submit_wall - (the previous picked-up job's
    submit_wall + (delay_ms + exec_ms)/1000), within the run. A start with no earlier picked-up job
    is a first start, like the episode-0 start; another start is flagged when its idle gap lies
    outside its target +- the tolerance. The rule catches gaps lengthened by a censored or lost
    start or by a late sighting of a terminal status, which the gap event cannot see."""
    previous: Job | None = None
    for job in jobs:  # job_done order: jobs run one at a time
        if job.role == "start":
            job.first_start = job.first_start_after_create or previous is None
            if previous is not None and None not in (job.submit_wall, previous.submit_wall, previous.delay_ms, previous.exec_s):
                end = previous.submit_wall + previous.delay_ms / 1000.0 + previous.exec_s  # type: ignore[operator]
                job.idle_gap_s = round(job.submit_wall - end, 6)  # type: ignore[operator]
            if not job.first_start and job.gap_target_s is not None and job.idle_gap_s is not None:
                job.gap_flagged = abs(job.idle_gap_s - job.gap_target_s) > tolerance_s
        if job.picked_up:
            previous = job


def _status_answers(events: Sequence[Mapping[str, Any]]) -> dict[str, list[tuple[float, int | None, str | None]]]:
    """job_id -> (t_wall, http_status, job status) of each logged /status answer, in time order."""
    out: dict[str, list[tuple[float, int | None, str | None]]] = defaultdict(list)
    for event in events:
        job_id, t = _str(event.get("job_id")), _num(event.get("t_wall"))
        if event.get("type") == "status" and job_id is not None and t is not None:
            body = _mapping(event.get("body")) or {}
            out[job_id].append((t, _int(event.get("http_status")), _str(body.get("status"))))
    return {job_id: sorted(rows, key=lambda row: row[0]) for job_id, rows in out.items()}


# --- the entry points ------------------------------------------------------------------------


@dataclass
class _Inputs:
    """The run directories sorted for the report: E0 aside (calibration only), E1 to the pilot
    section, every other run to the main sections. `started` holds every non-E0 run with a
    run_start, analysed or not (attempts, not_run and cannot_run read only its run_start and stop)."""

    main: list[Run]
    pilot: list[Run]
    pilot_skipped: list[tuple[_RunFile, str]]
    started: list[_RunFile]
    e0: list[_RunFile]


def summarize(
    run_dirs: Iterable[str | Path] | str | Path,
    bills_dir: str | Path | None = None,
    reconcile_report: Any = None,
    *,
    out_dir: str | Path | None = None,
    n_boot: int = N_BOOT,
    plan_pairs: Iterable[Sequence[str]] = (),
    code_now: Mapping[str, Any] | None = None,
    first_e0_confirmatory_sha256: str | None = None,
    left_out_bills: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Compute every PROTOCOL 7 item, write numbers.json and tables.md, and return the numbers.

    `out_dir` defaults to `<data>/analysis` beside `<data>/raw/<run_id>`. `reconcile_report` is a
    reconcile.Report (dataclass or object with to_dict()), a mapping, or a JSON file path.
    `plan_pairs` are the plan's (arm, model) pairs without E0's [M6]; `code_now` is
    {sha256, files, deviations_sha256} at report time [H3, AD1]; `first_e0_confirmatory_sha256` is
    used only when the input holds no E0 run, as in a public export [AD2]. `left_out_bills` names
    stored bill files below bills_dir that are not read at all: the driver passes the calibration
    arm's (sanitize.calibration_bills), which the export leaves out [AD147].
    """
    paths = [Path(run_dirs)] if isinstance(run_dirs, (str, Path)) else [Path(p) for p in run_dirs]
    pairs = _plan_pairs(plan_pairs)
    code = _code_now(code_now)
    warnings: list[str] = []
    inputs = _sort_inputs(_read_run_files(paths, warnings), warnings)
    if not inputs.main and not inputs.pilot and not inputs.pilot_skipped:
        if inputs.e0 and not warnings:  # numbers.json leaves the calibration arm out; say where it goes
            raise ValueError("no run directory could be analysed: calibration-arm runs are summarised by "
                             "`report --calibration` (calibration.json), never in numbers.json")
        raise ValueError("no run directory could be analysed: " + ("; ".join(warnings) or "none was given"))
    report = _report_dict(reconcile_report)
    bills = _Bills.load(bills_dir, skip=left_out_bills)
    if bills.unreadable:
        warnings.append(f"bills: {bills.unreadable} stored bill read(s) could not be read; bill components may be incomplete")
    numbers = build_numbers(inputs, report, bills, n_boot, warnings, pairs, code, first_e0_confirmatory_sha256)
    numbers = _scrub(_json_safe(numbers), _raw_id_labels([*inputs.main, *inputs.pilot], report))
    out = Path(out_dir) if out_dir is not None else paths[0].resolve().parent.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(render_tables(numbers), encoding="utf-8")
    return numbers


def _read_run_files(paths: Sequence[Path], warnings: list[str]) -> list[_RunFile]:
    files = []
    for path in sorted(paths, key=str):
        if not (path / "events.jsonl").is_file():
            warnings.append(f"skipped {path.name}: no events.jsonl")
            continue
        files.append(_read_run_file(path))
    return files


def _sort_inputs(files: Sequence[_RunFile], warnings: list[str]) -> _Inputs:
    """Sort the run files. E0 leaves no trace in numbers.json, not even a warning [AD52]. The files
    are taken in the ORDER RULE's order [AD95], so the runs, and every per-run list and warning built
    from them, come out in the same order from the private data and from the public export."""
    inputs = _Inputs(main=[], pilot=[], pilot_skipped=[], started=[], e0=[])
    seen: set[str] = set()
    for rf in sorted(files, key=_file_order):
        if rf.arm == constants.CALIBRATION_ARM:
            inputs.e0.append(rf)
            continue
        if not rf.start:
            warnings.append(f"skipped {rf.path.name}: no run_start event (only runs with a run_start are analysed)")
            continue
        if rf.run_id in seen:
            warnings.append(f"skipped {rf.path.name}: duplicate run_id {rf.run_id}")
            continue
        seen.add(rf.run_id)
        inputs.started.append(rf)
        pilot = rf.arm in PILOT_ONLY_ARMS
        try:
            run = _build_run(rf)
        except RunSkipped as err:
            if pilot:
                inputs.pilot_skipped.append((rf, str(err)))
            else:
                warnings.append(f"skipped {rf.path.name}: {err}")
            continue
        if pilot:
            inputs.pilot.append(run)
        else:
            inputs.main.append(run)
            warnings.extend(run.warnings)
    return inputs


def build_numbers(
    inputs: _Inputs,
    report: Mapping[str, Any] | None,
    bills: _Bills,
    n_boot: int,
    warnings: list[str],
    plan_pairs: Sequence[tuple[str, str]],
    code_now: Mapping[str, Any] | None,
    first_e0_confirmatory_sha256: str | None,
) -> dict[str, Any]:
    runs = inputs.main
    jobs = [job for run in runs for job in jobs_for(run)]
    pilot_jobs = {run.run_id: jobs_for(run) for run in inputs.pilot}
    warm = warm_section(jobs)
    warm_generate = _warm_generate_medians(jobs)
    regimes = regime_section(jobs)
    rates = recorded_rates(runs, warnings)
    break_even = break_even_section(inputs.started)
    code, listed = code_section(inputs.started, inputs.e0, code_now, first_e0_confirmatory_sha256)
    return {
        "schema": SCHEMA,
        "inputs": _inputs(runs, jobs, report, bills, plan_pairs),
        "not_run": not_run_section(plan_pairs, inputs.started),
        "reattempts_not_made": reattempts_not_made(inputs.started),
        "cannot_run": cannot_run_section(inputs.started),
        "labels": labels_section(jobs),
        "warm": warm,
        "startup": startup_section(jobs, warm_generate, n_boot),
        "regimes": regimes,
        "C2": c2_section(regimes, jobs, warnings),
        "gap_backstop": gap_backstop_section(runs, jobs),
        "price_performance": price_performance_section(jobs, break_even, n_boot),
        "cost_per_image": cost_section(jobs, warm, runs, rates, report, warnings),
        "C1": c1_section(report, runs, jobs, warnings, known=[*runs, *inputs.pilot]),
        "capacity": capacity_section(jobs),
        "bill_components": bill_components_section(runs, bills),
        "descriptive": descriptive_section(jobs),
        "deviations": deviations_section(runs, listed),
        "code": code,
        "fingerprints": fingerprints_section(runs),
        "exploratory": exploratory_section(runs, jobs),
        "pilot": pilot_section(inputs.pilot, pilot_jobs, inputs.pilot_skipped, bills),
        "warnings": warnings,
    }


def _plan_pairs(plan_pairs: Iterable[Sequence[str]]) -> list[tuple[str, str]]:
    """The plan's (arm, model) pairs, sorted and each once; E0's are dropped (never 'not run' [M6])."""
    out = set()
    for pair in plan_pairs:
        if isinstance(pair, (str, bytes)) or len(pair) != 2 or not all(_str(x) for x in pair):
            raise ValueError("plan_pairs must hold (arm, model) pairs of non-empty strings")
        if pair[0] != constants.CALIBRATION_ARM:
            out.add((pair[0], pair[1]))
    return sorted(out)


def _code_now(code_now: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """{sha256, files, deviations_sha256} of the code at report time (gates.code_fingerprint plus
    the hash of DEVIATIONS.md), checked once so the code section reads plain values."""
    if code_now is None:
        return None
    if not isinstance(code_now, Mapping):
        raise TypeError("code_now must be a mapping {sha256, files, deviations_sha256}")
    files = code_now.get("files")
    if not isinstance(files, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in files.items()):
        raise ValueError("code_now.files must map relative paths to SHA-256 hex strings")
    return {"sha256": _str(code_now.get("sha256")), "files": dict(files), "deviations_sha256": _str(code_now.get("deviations_sha256"))}


# --- sections ------------------------------------------------------------------------------


def labels_section(jobs: Sequence[Job]) -> dict[str, Any]:
    per_run = []
    for run_id, members in sorted(_group(jobs, lambda j: j.run.run_id).items(), key=lambda item: _run_order(item[1][0].run)):
        run = members[0].run
        per_run.append({"run_id": run_id, "arm": run.arm, "model": run.model, **_label_counts(members),
                        "unlabelled_reasons": _unlabelled_reasons(members)})
    # A failed job without a failure block is named by its platform status (FAILED, CANCELLED, ...).
    failures = Counter(j.failure_type or (f"status {j.status}" if j.status else "no terminal status") for j in jobs if j.failed)
    return {
        "per_run": per_run,  # the ORDER RULE's order [AD95]
        "total": _label_counts(jobs),
        "unlabelled_reasons": _unlabelled_reasons(jobs),
        "unlabelled_by_arm": _unlabelled_by_arm(jobs),
        "failed_jobs": sum(failures.values()),
        "censored_jobs": sum(1 for j in jobs if j.censored),
        "failure_types": dict(sorted(failures.items())),
        "jobs": [
            {
                "run_id": j.run.run_id,
                "job_seq": j.job_seq,
                "episode": j.episode,
                "role": j.role,
                "gap_target_s": j.gap_target_s,
                "first_start_after_create": j.first_start_after_create,
                "first_start": j.first_start,
                "idle_gap_s": j.idle_gap_s,
                "gap_flagged": j.gap_flagged,
                "label": j.label,
                "modifiers": list(j.modifiers),
                "rule": j.evidence.get("rule"),
                "unlabelled_reason": j.unlabelled_reason,
                "failed": j.failed,
                "failure_type": j.failure_type,
            }
            for j in jobs
        ],
    }


def _unlabelled_reasons(jobs: Iterable[Job]) -> dict[str, int]:
    """How many of the jobs are UNLABELLED, by the labeller's reason."""
    return dict(sorted(Counter(j.unlabelled_reason for j in jobs if j.unlabelled_reason is not None).items()))


def _unlabelled_by_arm(jobs: Sequence[Job]) -> dict[str, dict[str, int]]:
    """UNLABELLED counts by reason, per arm (scale_down_unobserved, status_unreliable and no_pickup
    among them [M2, M9]). An UNLABELLED start has no label to count, so the reason is reported."""
    out = {}
    for arm, members in sorted(_group(jobs, lambda j: j.run.arm).items()):
        reasons = _unlabelled_reasons(members)
        if reasons:
            out[arm] = reasons
    return out


def is_warm_sample(job: Job) -> bool:
    """A warm-time observation: WARM, a completed generate job, and not a first inference."""
    return (
        job.label == labeller.WARM
        and job.kind == "generate"
        and not job.failed
        and job.job.get("first_inference") is not True
        and job.handler_s is not None
    )


def warm_section(jobs: Sequence[Job]) -> list[dict[str, Any]]:
    """Warm handler time per model x GPU (RQ2)."""
    out = []
    for (model, gpu), members in sorted(_group([j for j in jobs if is_warm_sample(j)], _model_gpu).items()):
        values = [j.handler_s for j in members]
        q1, q3 = stats.iqr(values)
        out.append(
            {
                "model": model,
                "gpu": gpu,
                "n": len(values),
                "median_s": _r(stats.median(values)),
                "iqr_s": [_r(q1), _r(q3)],
                "ecdf": [[_r(x), _r(p, 6)] for x, p in stats.ecdf(values)],
                "exec_median_s": _median([j.exec_s for j in members]),
                "generate_median_s": _median([_num(j.job.get("generate_s")) for j in members]),
                "classify_median_s": _median([_num(j.job.get("classify_s")) for j in members]),
                "encode_median_s": _median([_num(j.job.get("encode_s")) for j in members]),
                "n_processes": len({_str(j.proc.get("proc_uuid")) for j in members}),
                "arms": sorted({j.run.arm for j in members}),
                "gpu_types_observed": sorted({j.gpu_type for j in members if j.gpu_type}),
            }
        )
    return out


def startup_components(job: Job, warm_generate_s: float | None) -> dict[str, float]:
    """The start-up components one new process's first job measured (RQ3)."""
    out: dict[str, float] = {}
    proc_start = _num(job.proc.get("proc_start_wall"))
    pickup = job.pickup_wall
    startup = job.startup or {}
    t0 = startup.get("t0")
    t0_wall = _num(t0.get("wall")) if isinstance(t0, Mapping) else None
    phases = [p for p in startup.get("phases") or [] if isinstance(p, Mapping) and _str(p.get("name"))]
    if (
        job.label in PLATFORM_START_LABELS
        and labeller.CAPACITY_WAIT not in job.modifiers
        and proc_start is not None
        and job.submit_wall is not None
    ):
        out["platform_start_s"] = proc_start - job.submit_wall
    if t0_wall is not None and proc_start is not None:
        out["interpreter_s"] = t0_wall - proc_start
    phase_starts = [s for s in (_num(p.get("start_wall")) for p in phases) if s is not None]
    if t0_wall is not None and phase_starts:
        out["handler_setup_s"] = min(phase_starts) - t0_wall
    ready_wall = None
    for phase in phases:
        name = phase["name"]
        start, end = _num(phase.get("start_wall")), _num(phase.get("end_wall"))
        if name == "ready":
            ready_wall = end if end is not None else start
            continue
        duration = _num(phase.get("dur_s"))
        if duration is None and start is not None and end is not None:
            duration = end - start
        if duration is not None:
            out[f"{name}_s"] = duration
    if ready_wall is not None and pickup is not None:
        out["ready_to_pickup_s"] = pickup - ready_wall
    generate = _num(job.job.get("generate_s"))
    if job.job.get("first_inference") is True and job.kind == "generate" and generate is not None and warm_generate_s is not None:
        out["first_inference_overhead_s"] = generate - warm_generate_s
    if proc_start is not None and pickup is not None:
        out[TOTAL_COMPONENT] = pickup - proc_start
    return {name: round(value, 6) for name, value in out.items()}  # see Job.handler_s on float noise


def _first_jobs(jobs: Sequence[Job]) -> list[Job]:
    """First jobs of new processes that did not fail: a refused or failed start stops part-way
    through its phases, so its components would pull the medians down. A restored or cloned
    process (a non-empty pickup identity mismatch, 3.4) is left out too: its start-up record was
    copied from before its snapshot, so its components describe another start [AD155]."""
    return [j for j in _new_process_firsts(jobs) if not j.failed and not j.pickup_identity_mismatch]


def _new_process_firsts(jobs: Sequence[Job]) -> list[Job]:
    return [j for j in jobs if j.served_before == 0 and j.startup is not None]


def startup_section(jobs: Sequence[Job], warm_generate: Mapping[tuple[str, str], float], n_boot: int) -> list[dict[str, Any]]:
    """Start-up component medians per model x GPU, with job and cluster bootstrap CIs."""
    failed = Counter(_model_gpu(j) for j in _new_process_firsts(jobs) if j.failed)
    restored = Counter(_model_gpu(j) for j in _new_process_firsts(jobs)
                       if not j.failed and j.pickup_identity_mismatch)  # [AD155]
    firsts = _first_jobs(jobs)
    out = []
    for key, members in sorted(_group(firsts, _model_gpu).items()):
        samples: dict[str, list[tuple[float, str]]] = defaultdict(list)
        platform_by_label: dict[str, list[float]] = defaultdict(list)
        for job in members:
            for name, value in startup_components(job, warm_generate.get(key)).items():
                samples[name].append((value, job.cluster[1]))
                if name == "platform_start_s":
                    platform_by_label[job.label].append(value)
        extra = sorted(set(samples) - set(STARTUP_COMPONENTS) - {TOTAL_COMPONENT})
        order = [name for name in (*STARTUP_COMPONENTS, *extra, TOTAL_COMPONENT) if name in samples]
        out.append(
            {
                "model": key[0],
                "gpu": key[1],
                "n_starts": len(members),
                "n_failed_excluded": failed.get(key, 0),
                "n_restored_excluded": restored.get(key, 0),
                "labels": dict(sorted(Counter(j.label for j in members).items())),
                "cluster_basis": dict(sorted(Counter(j.cluster[0] for j in members).items())),
                "components": [_component(name, samples[name], n_boot) for name in order],
                "stack": [name for name in STARTUP_COMPONENTS if name in samples],
                "platform_start_by_label": {
                    label: {"n": len(v), "median_s": _r(stats.median(v))} for label, v in sorted(platform_by_label.items())
                },
            }
        )
    return out


def regime_section(jobs: Sequence[Job]) -> dict[str, Any]:
    """Regime counts and shares by arm and gap, over start jobs (RQ4).

    Each endpoint's first start (its episode-0 start, or a start with no earlier picked-up job
    [M8]) follows endpoint creation, not an idle gap, and cannot be a resume, so it would bias the
    gap cells (and C2) towards new processes; it is reported apart as first_start_after_create.
    Starts in flagged episodes [S15] and starts the gap backstop flags [M8] did not wait their
    target gap, so they leave the gap cells too.
    """
    starts = [j for j in jobs if j.role == "start"]
    first = [j for j in starts if j.first_start]
    later = [j for j in starts if not j.first_start]
    flagged = [j for j in later if j.flagged]
    backstop = [j for j in later if not j.flagged and j.gap_flagged]
    kept = [j for j in later if not j.flagged and not j.gap_flagged and j.gap_target_s is not None]
    pooled = [
        _regime_record(members, arm=arm, gap_s=gap)
        for (arm, gap), members in sorted(_group(kept, lambda j: (j.run.arm, j.gap_target_s)).items())
    ]
    per_model = [
        _regime_record(members, arm=arm, model=model, gap_s=gap)
        for (arm, model, gap), members in sorted(_group(kept, lambda j: (j.run.arm, j.run.model, j.gap_target_s)).items())
    ]
    return {
        "basis": "start jobs (role 'start'); shares are over labelled starts, with KEPT_ALIVE (the worker never scaled "
        "down) a category of its own and UNLABELLED counted apart; each endpoint's first start (its episode-0 start, or "
        "a start with no earlier picked-up job) is reported apart as first_start_after_create; starts in episodes with a "
        "flagged gap (outside tolerance, host sleep or a clock step) and starts flagged by the gap backstop are excluded",
        "excluded_first_start_after_create": len(first),
        "excluded_flagged_episodes": len(flagged),
        "excluded_gap_backstop": len(backstop),
        "excluded_no_gap": len(later) - len(flagged) - len(backstop) - len(kept),
        "pooled": pooled,
        "per_model": per_model,
        "first_start_after_create": {
            "pooled": [_regime_record(members, arm=arm) for arm, members in sorted(_group(first, lambda j: j.run.arm).items())],
            "per_model": [
                _regime_record(members, arm=arm, model=model)
                for (arm, model), members in sorted(_group(first, lambda j: (j.run.arm, j.run.model)).items())
            ],
        },
    }


@dataclass
class _C2Cell:
    """One C2 arm's 60 s starts: the analysable ones and what was excluded, by reason."""

    arm: str
    analysable: list[Job]
    first_start: int
    flagged_episodes: int
    gap_backstop: int
    kept_alive: int
    unlabelled_reasons: dict[str, int]


def _c2_cell(jobs: Sequence[Job], arm: str) -> _C2Cell:
    """PROTOCOL 7's exclusions, in order: each endpoint's first start (any gap), then among the
    starts at the 60 s gap those in flagged episodes, those the gap backstop flags, KEPT_ALIVE
    starts (no scale-down: neither a resume nor a fresh start) and UNLABELLED starts (by reason)."""
    starts = [j for j in jobs if j.role == "start" and j.run.arm == arm]
    at_gap = [j for j in starts if not j.first_start and _same_gap(j.gap_target_s, C2_GAP_S)]
    rest = [j for j in at_gap if not j.flagged]
    clean = [j for j in rest if not j.gap_flagged]
    return _C2Cell(
        arm=arm,
        analysable=[j for j in clean if j.label not in (labeller.KEPT_ALIVE, labeller.UNLABELLED)],
        first_start=sum(1 for j in starts if j.first_start),
        flagged_episodes=len(at_gap) - len(rest),
        gap_backstop=len(rest) - len(clean),
        kept_alive=sum(1 for j in clean if j.label == labeller.KEPT_ALIVE),
        unlabelled_reasons=_unlabelled_reasons(clean),
    )


def c2_section(regimes: Mapping[str, Any], jobs: Sequence[Job], warnings: list[str]) -> dict[str, Any]:
    """C2 [M7]: the share of existing-process starts (RESUMED or PRE_STARTED: the serving process
    existed before the submit) at the 60 s gap, FlashBoot on (E3) against off (E2), models pooled,
    one-sided Fisher exact test at alpha 0.05. C2 is evaluable only when each arm's 60 s cell has at
    least C2_MIN_STARTS analysable starts. Descriptive: RESUMED-only shares, per-model and
    per-endpoint counts, and an exact permutation test over endpoints that shuffles the FlashBoot
    label between endpoints within each model (resumes may cluster by endpoint and host)."""
    on, off = _c2_cell(jobs, C2_ARM_ON), _c2_cell(jobs, C2_ARM_OFF)
    a, n_on = _existing(on.analysable), len(on.analysable)
    c, n_off = _existing(off.analysable), len(off.analysable)
    for cell, expected in ((on, "FLASHBOOT"), (off, "OFF")):
        flashboot = _single({j.run.flashboot for j in cell.analysable})
        if cell.analysable and flashboot != expected:
            warnings.append(f"C2: arm {cell.arm} has flashboot {flashboot}, expected {expected}")
    short = [f"{cell.arm} has {len(cell.analysable)}" for cell in (on, off) if len(cell.analysable) < constants.C2_MIN_STARTS]
    evaluable = not short
    p = stats.fisher_exact_greater(a, n_on - a, c, n_off - c) if evaluable else None
    return {
        "gap_s": C2_GAP_S,
        "alpha": C2_ALPHA,
        "arm_on": C2_ARM_ON,
        "arm_off": C2_ARM_OFF,
        "min_starts": constants.C2_MIN_STARTS,
        "numerator": list(EXISTING_PROCESS_LABELS),
        "test": "one-sided Fisher exact, H1: the existing-process share (RESUMED or PRE_STARTED) is higher with FlashBoot "
        "on (stats.fisher_exact_greater)",
        "basis": "start jobs at the 60 s gap, models pooled; excluded and counted: each endpoint's first start (its "
        "episode-0 start, or a start with no earlier picked-up job), starts in episodes flagged for gap tolerance, host "
        "sleep or a clock step, starts flagged by the gap backstop, KEPT_ALIVE starts (no scale-down happened, so neither "
        "a resume nor a fresh start) and UNLABELLED starts (by reason)",
        "excluded": {cell.arm: _c2_excluded(cell) for cell in (on, off)},
        "kept_alive": _kept_alive_cells(regimes["pooled"]),
        "n_analysable": {C2_ARM_ON: n_on, C2_ARM_OFF: n_off},
        "evaluable": evaluable,
        "reason": None if evaluable else (f"each arm's 60 s cell needs at least {constants.C2_MIN_STARTS} analysable "
                                          f"starts: {', '.join(short)}"),
        "table": [[a, n_on - a], [c, n_off - c]],
        "rows": [f"{C2_ARM_ON} {_single({j.run.flashboot for j in on.analysable}) or 'n/a'}",
                 f"{C2_ARM_OFF} {_single({j.run.flashboot for j in off.analysable}) or 'n/a'}"],
        "columns": ["existing process (RESUMED or PRE_STARTED)", "other analysable"],
        "share_on": _share_cell(a, n_on),
        "share_off": _share_cell(c, n_off),
        "p_value": None if p is None else _r(p, 6),
        "verdict": "not evaluable" if p is None else ("supported" if p <= C2_ALPHA else "not supported"),
        "resumed_only": {"on": _share_cell(_resumed(on.analysable), n_on), "off": _share_cell(_resumed(off.analysable), n_off)},
        "per_model": _c2_per_model(on, off),
        "per_endpoint": _c2_per_endpoint(on, off),
        "permutation": _c2_permutation(on, off),
    }


def _existing(starts: Sequence[Job]) -> int:
    return sum(1 for j in starts if j.label in EXISTING_PROCESS_LABELS)


def _resumed(starts: Sequence[Job]) -> int:
    return sum(1 for j in starts if j.label == labeller.RESUMED)


def _share_cell(k: int, n: int) -> dict[str, Any]:
    """k of n with the share and its Wilson 95% CI."""
    lo, hi = stats.wilson_interval(k, n)
    return {"k": k, "n": n, "share": _r(k / n, 4) if n else None, "ci": [_r(lo, 4), _r(hi, 4)]}


def _c2_excluded(cell: _C2Cell) -> dict[str, Any]:
    return {
        "first_start_after_create": cell.first_start,
        "flagged_episodes": cell.flagged_episodes,
        "gap_backstop": cell.gap_backstop,
        "kept_alive": cell.kept_alive,
        "unlabelled": sum(cell.unlabelled_reasons.values()),
        "unlabelled_reasons": cell.unlabelled_reasons,
    }


def _c2_per_model(on: _C2Cell, off: _C2Cell) -> list[dict[str, Any]]:
    out = []
    for model in sorted({j.run.model for j in (*on.analysable, *off.analysable)}):
        cells = {}
        for name, cell in (("on", on), ("off", off)):
            starts = [j for j in cell.analysable if j.run.model == model]
            cells[name] = {"existing": _share_cell(_existing(starts), len(starts)), "resumed": _share_cell(_resumed(starts), len(starts))}
        out.append({"model": model, **cells})
    return out


def _c2_per_endpoint(on: _C2Cell, off: _C2Cell) -> list[dict[str, Any]]:
    """One row per endpoint (one run each): its analysable 60 s starts and how many were
    existing-process or RESUMED starts (PROTOCOL 7's per-endpoint counts), in the ORDER RULE's order
    (arm, model, run start time, then the run id) [AD95]."""
    groups = [(cell, starts) for cell in (on, off) for starts in _group(cell.analysable, lambda j: j.run.run_id).values()]
    return [{"run_id": starts[0].run.run_id, "arm": cell.arm, "model": starts[0].run.model, "n": len(starts),
             "existing": _existing(starts), "resumed": _resumed(starts)}
            for cell, starts in sorted(groups, key=lambda item: _run_order(item[1][0].run))]


def _c2_permutation(on: _C2Cell, off: _C2Cell) -> dict[str, Any]:
    """The endpoint-level sensitivity test: every assignment of the FlashBoot label that keeps each
    model's per-arm endpoint counts, above PERMUTATION_MAX_EXACT assignments PERMUTATION_DRAWS seeded
    draws; statistic the pooled existing-process share difference E3 - E2."""
    units = [(row["model"], row["arm"] == C2_ARM_ON, row["existing"], row["n"]) for row in _c2_per_endpoint(on, off)]
    basis = ("labels shuffled between endpoints within each model, keeping each model's per-arm endpoint counts; "
             "statistic: pooled existing-process share E3 - E2; p-value: share of assignments with a difference >= the "
             "observed one")
    if not any(u[1] for u in units) or all(u[1] for u in units):
        return {"available": False, "basis": basis, "reason": "needs analysable 60 s starts in both E3 and E2"}
    result = stats.share_difference_permutation(units, max_exact=PERMUTATION_MAX_EXACT, draws=PERMUTATION_DRAWS, seed=BOOT_SEED)
    return {"available": True, "basis": basis, "observed_difference": _r(result.observed, 6), "p_value": _r(result.p_value, 6),
            "assignments": result.assignments, "evaluated": result.evaluated, "exact": result.exact, "seed": result.seed,
            "endpoints": len(units)}


def gap_backstop_section(runs: Sequence[Run], jobs: Sequence[Job]) -> dict[str, Any]:
    """[M8] Per start, the idle gap from the previous picked-up job, and the starts it flags; and
    the episodes flagged by gap events and by host_sleep or clock_step deviations [S15]."""
    starts = [j for j in jobs if j.role == "start"]
    checked = [j for j in starts if not j.first_start and j.gap_target_s is not None]
    return {
        "basis": "idle gap = the start's accepted submit_wall - (the previous picked-up job's submit_wall + (delay_ms + "
        "exec_ms)/1000) within the run; flagged when it lies outside the target +- the run's gap_tolerance_s; a start "
        "with no earlier picked-up job is a first start",
        "tolerance_s": {run.run_id: run.gap_tolerance_s for run in runs},
        "n_starts": len(starts),
        "first_starts": sum(1 for j in starts if j.first_start),
        "first_starts_no_earlier_pickup": sum(1 for j in starts if j.first_start and not j.first_start_after_create),
        "checked": sum(1 for j in checked if j.idle_gap_s is not None),
        "unknown": sum(1 for j in checked if j.idle_gap_s is None),
        "flagged": [
            {"run_id": j.run.run_id, "job_seq": j.job_seq, "episode": j.episode, "target_s": j.gap_target_s,
             "idle_gap_s": j.idle_gap_s, "deviation_s": _r(j.idle_gap_s - j.gap_target_s)}  # type: ignore[operator]
            for j in checked if j.gap_flagged
        ],
        "flagged_episodes": [{"run_id": run.run_id, "episodes": sorted(run.flagged_episodes)} for run in runs if run.flagged_episodes],
    }


def recorded_rates(runs: Sequence[Run], warnings: list[str]) -> dict[str, float]:
    """{gpuTypeId: usd_per_s} from every run's run_start.rates. Should two runs disagree on a
    type, the median is used and the disagreement is reported."""
    recorded: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for gpu_type, rate in run.rates.items():
            recorded[gpu_type].append(rate)
    for gpu_type, values in sorted(recorded.items()):
        if max(values) - min(values) > 1e-12:
            warnings.append(f"run_start.rates for {gpu_type} differ between runs; the median is used")
    return {gpu_type: stats.median(values) for gpu_type, values in sorted(recorded.items())}


def break_even_section(started: Sequence[_RunFile]) -> dict[str, Any]:
    """RQ5's break-even [M12]: the L40S rate in E4's first run_start over the A40 rate in E2's
    first run_start, "first" meaning the earliest t_wall of the arm's run_start events. Null, with
    the reason, when either arm has no run_start or its first one lacks the rate."""
    info: dict[str, Any] = {"base_gpu": GPU_BASE, "alt_gpu": GPU_ALT, "base_arm": BREAK_EVEN_BASE[0], "alt_arm": BREAK_EVEN_ALT[0],
                            "base_type": BREAK_EVEN_BASE[1], "alt_type": BREAK_EVEN_ALT[1]}
    missing = []
    for side, (arm, gpu_type) in (("base", BREAK_EVEN_BASE), ("alt", BREAK_EVEN_ALT)):
        candidates = sorted((rf for rf in started if rf.arm == arm), key=_start_order)
        first = candidates[0] if candidates else None
        rates = first.start.get("rates") if first is not None else None
        rate = _num(rates.get(gpu_type)) if isinstance(rates, Mapping) else None
        info[f"{side}_run_id"] = first.run_id if first is not None else None
        info[f"{side}_usd_per_s"] = rate if rate is not None and rate > 0 else None
        if first is None:
            missing.append(f"no {arm} run_start")
        elif info[f"{side}_usd_per_s"] is None:
            missing.append(f"{arm}'s first run_start ({first.run_id}) has no rate for {gpu_type}")
    if missing:
        return {**info, "break_even": None, "source": f"{RATES_NOT_RECORDED}: {'; '.join(missing)}"}
    ratio = info["alt_usd_per_s"] / info["base_usd_per_s"]
    return {**info, "break_even": _r(ratio, 4),
            "source": f"recorded rates: {BREAK_EVEN_ALT[1]} in {BREAK_EVEN_ALT[0]}'s first run_start over "
                      f"{BREAK_EVEN_BASE[1]} in {BREAK_EVEN_BASE[0]}'s first run_start"}


def price_performance_section(jobs: Sequence[Job], break_even: Mapping[str, Any], n_boot: int) -> dict[str, Any]:
    """Paired L40S/A40 warm-time ratio per model, paired by prompt and seed (RQ5).

    Each pair is one (prompt_idx, seed): the median warm handler time on each GPU. L40S is
    cheaper per image when the A40/L40S speedup exceeds the price ratio. Without a recorded
    price ratio the times are still reported, but no cost verdict is drawn.
    """
    be = break_even["break_even"]
    rows = []
    for model in sorted({j.run.model for j in jobs if is_warm_sample(j)}):
        base = _per_prompt_medians(jobs, model, GPU_BASE)
        alt = _per_prompt_medians(jobs, model, GPU_ALT)
        keys = sorted(set(base) & set(alt))
        if not keys:
            rows.append({"model": model, "n_pairs": 0, "verdict": "no pairs"})
            continue
        ratios = [alt[k] / base[k] for k in keys]
        speedups = [base[k] / alt[k] for k in keys]
        speedup_ci = stats.bootstrap_ci(speedups, n_boot=n_boot, seed=BOOT_SEED)
        ratio = stats.median(ratios)
        if be is None:
            verdict = f"no verdict ({break_even['source']})"
        elif speedup_ci[0] > be:
            verdict = "L40S cheaper per image"
        elif speedup_ci[1] < be:
            verdict = "A40 cheaper per image"
        else:
            verdict = "inconclusive"
        rows.append(
            {
                "model": model,
                "n_pairs": len(keys),
                "time_ratio_alt_over_base": _r(ratio, 4),
                "time_ratio_ci": _pair(stats.bootstrap_ci(ratios, n_boot=n_boot, seed=BOOT_SEED), 4),
                "speedup_base_over_alt": _r(stats.median(speedups), 4),
                "speedup_ci": _pair(speedup_ci, 4),
                "cost_ratio_alt_over_base": None if be is None else _r(be * ratio, 4),
                "verdict": verdict,
            }
        )
    return {"break_even": dict(break_even), "models": rows}


def cost_section(
    jobs: Sequence[Job],
    warm: Sequence[Mapping[str, Any]],
    runs: Sequence[Run],
    rates: Mapping[str, float],
    report: Mapping[str, Any] | None,
    warnings: list[str],
) -> dict[str, Any]:
    """Marginal warm cost per image, and cost per image by burst size and regime (RQ6)."""
    marginal = []
    for row in warm:
        gpu_type = row["gpu_types_observed"][0] if len(row["gpu_types_observed"]) == 1 else None
        rate = _rate(rates, gpu_type, warnings)
        exec_s = row["exec_median_s"]
        if rate is not None:
            note = None
        elif not rates:
            note = RATES_NOT_RECORDED
        elif gpu_type is None:
            note = "the serving workers' GPU type is unknown or mixed"
        else:
            note = f"no recorded rate for {gpu_type}"
        marginal.append(
            {
                "model": row["model"],
                "gpu": row["gpu"],
                "gpu_type": gpu_type,
                "usd_per_s": rate,
                "exec_median_s": exec_s,
                "usd_per_image": _r(rate * exec_s, 6) if rate is not None and exec_s is not None else None,
                "rate_note": note,
            }
        )
    by_burst = _burst_costs(jobs, report) if report else {"available": False, "reason": "no reconcile report given"}
    return {
        "warm_marginal": marginal,
        "warm_marginal_basis": "run_start.rates rate of the GPU type listed for the serving worker x median platform executionTime",
        "by_burst": by_burst,
    }


def c1_section(report: Mapping[str, Any] | None, runs: Sequence[Run], jobs: Sequence[Job], warnings: list[str], *,
               known: Sequence[Run] = ()) -> dict[str, Any]:
    """C1 (billing) as the v0.5 reconcile report states it; analysis does not recompute it.

    reconcile.Report.to_dict() maps each start definition ('a', 'b') to a C1Verdict, and
    ARCHITECTURE names every field C1 reports, so they are indexed directly (see _c1_missing). The
    section reports the reconcile's scope (a single-arm preview is not the confirmatory C1), each
    verdict's evaluability and outcome (passes is None when C1 is not evaluable) with every reason
    it is not, the judged and in-sample endpoints per arm, each endpoint's tolerance and whether its
    run's bill is settled [AD20], the bucket groups left out for crash restarts and for unpriceable
    sessions, the crash groups' descriptive scores, the per-fold constants, the within-GPU check, the
    per-run count, and the descriptive additions (influence, revisions, price scale, COLD_PULL scores).
    A report that lacks a field is not read by guesswork: C1 is then not available and the missing
    fields are named.
    """
    if report is None:
        return {"available": False, "reason": "no reconcile report given"}
    missing = _c1_missing(report)
    if missing:
        more = f" and {len(missing) - 6} more" if len(missing) > 6 else ""
        reason = f"the reconcile report is not in the v0.5 shape (missing {', '.join(missing[:6])}{more})"
        warnings.append(f"C1: {reason}")
        return {"available": False, "reason": reason}
    warnings.extend(_coverage_warnings(report, runs, jobs, known or runs))
    verdicts = {start_def: report["c1"][start_def] for start_def in _C1_DEFS}
    confirmatory = report["confirmatory"]
    return {
        "available": True,
        **_scope(report["scope"]),
        "confirmatory_definition": confirmatory,
        "selected": report["selected"],
        "c": report["c"],
        "verdicts": verdicts,
        "verdict_basis": {start_def: verdict["basis"] for start_def, verdict in verdicts.items()},
        "summary": _verdict_rows(report, verdicts),
        "endpoints": _endpoint_rows(report, confirmatory),
        "in_sample_endpoints": _in_sample_rows(report, verdicts["b"]),
        "crash_restart": _left_out_block(verdicts, "crash"),
        "unpriced": _left_out_block(verdicts, "unpriced"),
        "crash_scores": _crash_score_rows(verdicts),
        "cross_fit": _cross_fit_block(verdicts["b"]),
        "within_gpu": _within_gpu_block(report["c1_within_gpu"]),
        "per_run": _per_run_block(verdicts),
        "influence": _influence_rows(report["influence"]),
        "revisions": report["revisions"],
        "price_scale": report["price_scale"],
        "cold_pull_scores": report["cold_pull_scores"],
        "notes": [str(note) for note in report["notes"]],
    }


def capacity_section(jobs: Sequence[Job]) -> dict[str, Any]:
    """CAPACITY_WAIT counts per arm and, next to them, the starts no worker ever picked up [M9].

    A start that is censored or expires by its time-to-live has no serving worker, so the
    labeller can prove its capacity wait only from polls that list no worker at all: it usually
    carries no modifier although it waited longest. Listing such starts with their waits as lower
    bounds keeps the CAPACITY_WAIT counts from hiding the longest waits. A job of any role that
    no worker picked up is listed (with its role), since it too waited for a start.
    """
    rows = [_no_pickup_row(job) for job in jobs if job.never_picked_up]
    return {
        "basis": "CAPACITY_WAIT: the labeller's modifier (capacity_s.lo > "
        f"{constants.CAPACITY_WAIT_S:g} s); never picked up: UNLABELLED {constants.NO_PICKUP} (no output or failure with a "
        "pickup stamp and no IN_PROGRESS or RUNNING status seen; delayTime is not used); waits of those are lower bounds: "
        "submit to the cancel for a censored start, else submit to the last status answer",
        "note": _no_pickup_note(rows),
        "per_arm": [_capacity_arm(arm, members, [r for r in rows if r["arm"] == arm])
                    for arm, members in sorted(_group(jobs, lambda j: j.run.arm).items())],
        "never_picked_up": rows,
    }


def _capacity_arm(arm: str, members: Sequence[Job], no_pickup: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One arm: its CAPACITY_WAIT jobs (with the median lower bound of their capacity wait) beside
    its jobs that no worker picked up, by how they ended, and the longest of their waits."""
    flagged = [j for j in members if labeller.CAPACITY_WAIT in j.modifiers]
    outcomes = Counter(r["outcome"] for r in no_pickup)
    waits = [r["wait_lower_bound_s"] for r in no_pickup if r["wait_lower_bound_s"] is not None]
    return {
        "arm": arm,
        "n_jobs": len(members),
        "capacity_wait": len(flagged),
        "capacity_wait_median_lower_bound_s": _median(_num(_dig(j.evidence, ("waits", "capacity_s", "lo"))) for j in flagged),
        "never_picked_up": len(no_pickup),
        "never_picked_up_starts": sum(1 for r in no_pickup if r["role"] == "start"),
        "censored": outcomes.get(_CENSORED, 0),
        "expired": outcomes.get(_EXPIRED, 0),
        "other": len(no_pickup) - outcomes.get(_CENSORED, 0) - outcomes.get(_EXPIRED, 0),
        "longest_lower_bound_s": _r(max(waits)) if waits else None,
    }


def bill_components_section(runs: Sequence[Run], bills: _Bills) -> dict[str, Any]:
    """[L12] Per run, the sums of cpuAmount, diskAmount and feeAmount over its latest stored reads
    (gpuAmount and totalAmount beside them); runs whose non-GPU sum exceeds NON_GPU_WARN_USD are
    listed. The bound and the bound check use GPU time, caps and commitments totalAmount, so the
    non-GPU charges are reported per run, not modelled."""
    base = {"warn_usd": constants.NON_GPU_WARN_USD,
            "basis": "sums over each endpoint's latest stored read of the run (the private or the public form)"}
    if not bills.given:
        return {**base, "available": False, "reason": "no bills folder given", "per_run": [], "over_warn": []}
    rows = []
    for run in runs:
        reads = bills.for_run(run.run_id, run.endpoint_ids)
        latest = _Bills.latest(reads)
        sums = _Bills.sums(latest) if latest else None
        non_gpu = _r(math.fsum(sums[k] for k in NON_GPU_FIELDS), 6) if sums else None
        rows.append({"run_id": run.run_id, "arm": run.arm, "model": run.model, "reads": len(reads),
                     "latest_read_wall": max((r.read_wall for r in latest if r.read_wall is not None), default=None),
                     "gpu_usd": _r(sums["gpuAmount"], 6) if sums else None, "total_usd": _r(sums["totalAmount"], 6) if sums else None,
                     "cpu_usd": _r(sums["cpuAmount"], 6) if sums else None, "disk_usd": _r(sums["diskAmount"], 6) if sums else None,
                     "fee_usd": _r(sums["feeAmount"], 6) if sums else None, "non_gpu_usd": non_gpu})
    over = [r["run_id"] for r in rows if r["non_gpu_usd"] is not None and r["non_gpu_usd"] > constants.NON_GPU_WARN_USD]
    return {**base, "available": True, "per_run": rows, "over_warn": over}


def descriptive_section(jobs: Sequence[Job]) -> dict[str, Any]:
    """PROTOCOL 7's other descriptive counts: COLD_CACHED starts that had initialising time (they may
    hide pulls shorter than 60 s or seen at fewer than 4 polls) [M3], and restored or cloned processes
    marked by the pickup identity re-read [HD2]."""
    starts = [j for j in jobs if j.role == "start"]
    cold = []
    for (arm, gap), members in sorted(_group([j for j in starts if j.label == labeller.COLD_CACHED],
                                             lambda j: (j.run.arm, None if j.first_start else j.gap_target_s)).items(),
                                      key=lambda item: (item[0][0], item[0][1] is not None, item[0][1] or 0.0)):
        lows = [_num(_dig(j.evidence, ("waits", "initializing_s", "lo"))) for j in members]
        cold.append({"arm": arm, "gap_s": gap, "first_start": gap is None, "cold_cached": len(members),
                     "with_initializing": sum(1 for v in lows if v is not None and v > 0)})
    restored = []
    for arm, members in sorted(_group(jobs, lambda j: j.run.arm).items()):
        marked = [j for j in members if j.pickup_identity_mismatch]
        restored.append({
            "arm": arm,
            "starts": sum(1 for j in members if j.role == "start"),
            "starts_checked": sum(1 for j in members if j.role == "start" and j.pickup_identity_mismatch is not None),
            "starts_marked": sum(1 for j in marked if j.role == "start"),
            "jobs_marked": len(marked),
            "by_label": dict(sorted(Counter(j.label for j in marked if j.role == "start").items())),
            "names": dict(sorted(Counter(name for j in marked for name in j.pickup_identity_mismatch or ()).items())),
        })
    return {
        "cold_cached_initializing": cold,
        "cold_cached_basis": "COLD_CACHED starts whose waits.initializing_s.lo > 0, per arm and gap (gap_s null: the "
        "endpoint's first start)",
        "restored_or_cloned": restored,
        "restored_basis": "jobs whose output.job.pickup_identity.mismatch is a non-empty list (a restore or a clone; "
        "descriptive, no label changes)",
    }


def exploratory_section(runs: Sequence[Run], jobs: Sequence[Job]) -> dict[str, Any]:
    return {
        "residency_vs_model_load": _residency(jobs),
        "capacity_waits": _modifier_summary(jobs, labeller.CAPACITY_WAIT, "capacity_s"),
        "unexplained_delays": _modifier_summary(jobs, labeller.UNEXPLAINED_DELAY, "unexplained_s"),
        "extra_listed_workers": [_listing(run) for run in runs],
        "clock_residual_s": _clock_residuals(jobs),
    }


# --- not run, re-attempts and cannot-run statements [M6, AD44, AD48, AD65, AD67] --------------


def not_run_section(plan_pairs: Sequence[tuple[str, str]], started: Sequence[_RunFile]) -> list[dict[str, str]]:
    """[M6] Every pair of the plan with no run_start: an arm ran when it has one. plan_pairs holds no
    E0 pair, so E0 is never listed as not run."""
    ran = {(rf.arm, rf.model) for rf in started}
    return [{"arm": arm, "model": model} for arm, model in plan_pairs if (arm, model) not in ran]


def counts_toward_limit(run_id: str, stop: Mapping[str, Any] | None) -> bool:
    """[AD44] Whether an E2-E4 run counts toward MAX_ATTEMPTS: every run does, except one stopped with
    reason `marker` whose stop.markers all name other runs (another run's marker stopped it). A
    marker stop that names no marker, or names its own run, counts: only a proven foreign cause is
    left out, so the report never counts fewer attempts than happened."""
    if stop is None or _str(stop.get("reason")) != "marker":
        return True
    markers = stop.get("markers")
    if not isinstance(markers, list) or not markers:
        return True
    return not all(isinstance(m, Mapping) and _str(m.get("run_id")) not in (None, run_id) for m in markers)


def listed_cause(stop: Mapping[str, Any] | None) -> bool:
    """[AD22, AD46, AD65] A stop whose reason is in REATTEMPT_STOP_REASONS (`unhealthy` included);
    `error` only for a lost /run answer and `create_unknown` only for a create proven absent, each
    named by the end of the stop detail."""
    if stop is None:
        return False
    reason = _str(stop.get("reason"))
    if reason not in constants.REATTEMPT_STOP_REASONS:
        return False
    detail = (_str(stop.get("detail")) or "").rstrip().rstrip(".")
    if reason == "error":
        return detail.endswith(LOST_RUN_ANSWER)
    if reason == "create_unknown":
        return detail.endswith(NOTHING_CREATED)
    return True


def reattempts_not_made(started: Sequence[_RunFile]) -> list[dict[str, Any]]:
    """[AD48] Every E2-E4 (arm, model) whose only counted attempt stopped for a listed cause and that
    has no later counted attempt (a later marker stop that does not count leaves it owed [AD44]): its
    re-attempt was not made, because it did not fit the caps or for a reason DEVIATIONS.md records
    (code.deviations_sha256 carries its hash). From run_start and stop events only, so the public
    export reproduces it."""
    out = []
    confirmatory = [rf for rf in started if rf.arm in constants.CONFIRMATORY_ARMS]
    for (arm, model), members in sorted(_group(confirmatory, lambda rf: (rf.arm, rf.model or "unknown")).items()):
        counted = [rf for rf in sorted(members, key=_start_order) if counts_toward_limit(rf.run_id, rf.stop)]
        if len(counted) == 1 and listed_cause(counted[0].stop):
            only = counted[0]
            out.append({"arm": arm, "model": model, "run_id": only.run_id, "attempt": only.attempt, "start_wall": only.start_wall,
                        "stop_reason": _str(only.stop.get("reason")), "stop_detail": _str(only.stop.get("detail"))})  # type: ignore[union-attr]
    return out


def cannot_run_section(started: Sequence[_RunFile]) -> list[dict[str, Any]]:
    """[AD67, AD80] Every `plan --cannot-run` statement that an E2-E4 run_start carries, as
    {run_id, arm, model, reason}, in run_start.t_wall order: run_id is the run whose plan carried the
    statement, model the model that could not run. The statements are the owner's, unverified."""
    out = []
    for rf in sorted((rf for rf in started if rf.arm in constants.CONFIRMATORY_ARMS), key=_start_order):
        statements = rf.start.get("cannot_run")
        for statement in statements if isinstance(statements, list) else []:
            if isinstance(statement, Mapping) and _str(statement.get("model")):
                out.append({"run_id": rf.run_id, "arm": rf.arm, "model": statement["model"], "reason": _str(statement.get("reason"))})
    return out


# --- deviations, code and fingerprints [L3, A6, H3, AD1, AD2, AD25, AD43, AD49, AD50] ------------


def deviations_section(runs: Sequence[Run], listed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deviation counts per run and kind: every `deviation` event of the whole file [AD43, AD50]
    (status_unreliable, shape_novelty, host_sleep, clock_step, vanished_accepted, marker_acked and
    torn_tail among them), plus the run's `.torn` sidecars [L3]; and the report-level deviations:
    analysis files changed since the first freeze [H3, AD25, AD49], more than one freeze [AD1] and E2-E4
    runs whose Confirmatory subsection differs from the first E0 run's [AD2]."""
    per_run, totals = [], Counter()
    for run in runs:
        counts = Counter(_str(d.get("kind")) or "unknown" for d in run.deviations)
        totals.update(counts)
        per_run.append({
            "run_id": run.run_id, "arm": run.arm, "model": run.model, "n": sum(counts.values()),
            "counts": dict(sorted(counts.items())),
            "torn_sidecars": run.torn[0], "torn_fragments": run.torn[1],
            "status_unreliable_polls": _poll_counts(run.polls)["status_unreliable"],
            "shape_novelty": _shape_novelty(run.events),
        })
    return {
        "basis": "per run, every deviation event of its events file (also those after a recovery_start) by kind, and "
        "its .torn sidecars; `listed` holds the deviations the report itself finds",
        "per_run": per_run,
        "by_kind": dict(sorted(totals.items())),
        "torn_sidecars": sum(run.torn[0] for run in runs),
        "listed": list(listed),
    }


def _shape_novelty(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The run's shape_novelty deviations [A6], each (body type, field) once."""
    seen = {(_str(e.get("body_type")) or "unknown", _str(e.get("field")) or "unknown")
            for e in events if e.get("type") == "deviation" and e.get("kind") == "shape_novelty"}
    return [{"body_type": body, "field": name} for body, name in sorted(seen)]


def code_section(started: Sequence[_RunFile], e0: Sequence[_RunFile], code_now: Mapping[str, Any] | None,
                 first_e0_param: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """numbers.code and the deviations it finds [H3, AD1, AD2, AD25, AD49].

    at_tag: the E2-E4 runs' freeze.tag_code_sha256 (one value, or each distinct one); at_report:
    code_now.sha256; analysis_files_changed: the AD25 paths whose hash at report time differs from the
    first freeze's tag_code_files (the earliest E2-E4 run_start with a freeze, whose tag commit the
    ledger keeps), plus those that differ between that freeze and a later one; with pilot-only data
    (no freeze) the paths whose hash at report time differs from a run's code_files. freezes: every
    distinct [tag_commit, protocol_sha256]. protocol_confirmatory_sha256: the first E0 run's value
    (else the export manifest's) and each E2-E4 run's.
    """
    listed: list[dict[str, Any]] = []
    confirmatory = sorted((rf for rf in started if rf.arm in constants.CONFIRMATORY_ARMS), key=_start_order)
    frozen = [(rf, rf.start["freeze"]) for rf in confirmatory if isinstance(rf.start.get("freeze"), Mapping)]
    tag_codes: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for _, freeze in frozen:
        tag_code = _str(freeze.get("tag_code_sha256"))
        commit, protocol = _str(freeze.get("tag_commit")), _str(freeze.get("protocol_sha256"))
        if tag_code:
            tag_codes.add(tag_code)
        if commit and protocol:
            pairs.add((commit, protocol))
    freezes = sorted(pairs)
    changed = _changed_files(frozen, started, code_now)
    for path, reasons in sorted(changed.items()):
        listed.append({"kind": "analysis_file_changed", "subject": path, "detail": "; ".join(reasons)})
    if len(freezes) > 1:
        listed.append({"kind": "freezes", "subject": "E2-E4 run starts",
                       "detail": f"{len(freezes)} distinct freezes (tag commit / protocol SHA-256): "
                                 + ", ".join(f"{c[:12]}/{p[:12]}" for c, p in freezes)})
    first_e0 = _first_e0_confirmatory(e0, first_e0_param)
    runs = {rf.run_id: _str(rf.start.get("protocol_confirmatory_sha256")) for rf in confirmatory}
    if first_e0 is not None:
        for run_id, value in runs.items():
            if value != first_e0:
                listed.append({"kind": "protocol_confirmatory_changed", "subject": run_id,
                               "detail": f"its Confirmatory subsection hash {(value or 'none')[:12]} differs from the first "
                                         f"E0 run's {first_e0[:12]}"})
    ordered = sorted(tag_codes)
    code = {
        "at_tag": ordered[0] if len(ordered) == 1 else (ordered or None),
        "at_report": code_now["sha256"] if code_now else None,
        "analysis_files_changed": sorted(changed),
        "deviations_sha256": code_now["deviations_sha256"] if code_now else None,
        "freezes": [[commit, protocol] for commit, protocol in freezes],
        "protocol_confirmatory_sha256": {"first_e0": first_e0, "runs": runs},
    }
    return code, listed


def _changed_files(frozen: Sequence[tuple[_RunFile, Mapping[str, Any]]], started: Sequence[_RunFile],
                   code_now: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """AD25 path -> why it counts as changed (see code_section)."""
    changed: dict[str, list[str]] = defaultdict(list)
    files_now = code_now["files"] if code_now else None
    if frozen:
        first = frozen[0][1]
        base = _files_map(first.get("tag_code_files")) or {}
        first_commit = (_str(first.get("tag_commit")) or "unknown")[:12]
        if files_now is not None:
            for path in ANALYSIS_FILES:
                if files_now.get(path) != base.get(path):
                    changed[path].append(f"report time differs from the first freeze (tag commit {first_commit})")
        compared = {_str(first.get("tag_commit"))}
        for _, freeze in frozen[1:]:
            commit = _str(freeze.get("tag_commit"))
            if commit in compared:
                continue
            compared.add(commit)
            other = _files_map(freeze.get("tag_code_files")) or {}
            for path in ANALYSIS_FILES:
                if other.get(path) != base.get(path):
                    changed[path].append(f"the freeze of tag commit {(commit or 'unknown')[:12]} differs from the first "
                                         f"freeze (tag commit {first_commit})")
    elif files_now is not None:
        for rf in sorted(started, key=_start_order):
            files = _files_map(rf.start.get("code_files"))
            if files is None:
                continue
            for path in ANALYSIS_FILES:
                if files_now.get(path) != files.get(path):
                    changed[path].append(f"report time differs from run {rf.run_id}'s code_files")
    return dict(changed)


def _first_e0_confirmatory(e0: Sequence[_RunFile], param: str | None) -> str | None:
    """[AD2] The earliest E0 run's protocol_confirmatory_sha256 (by run_start.t_wall); only when the
    input holds no E0 run (a public export), the value the caller passes (the export manifest's)."""
    if e0:
        return _str(sorted(e0, key=_start_order)[0].start.get("protocol_confirmatory_sha256"))
    return _str(param)


def fingerprints_section(runs: Sequence[Run]) -> dict[str, Any]:
    """[A6] Per arm, the keys of run_end.fingerprints (status, workers, worker_row, workers_summary)
    and, for the bill bodies, the documented key sets plus the field of every shape_novelty deviation
    of that body type; then every key present in one arm and missing in another. Stored bill bodies
    are never re-read here: the public export drops their unknown keys."""
    per_arm: dict[str, dict[str, set[str]]] = {}
    for run in runs:
        keys = per_arm.setdefault(run.arm, {})
        end = _last(run.events, "run_end") or {}
        prints = end.get("fingerprints")
        if isinstance(prints, Mapping):
            for body in FINGERPRINT_BODIES:
                seen = prints.get(body)
                if isinstance(seen, list):
                    keys.setdefault(body, set()).update(k for k in seen if isinstance(k, str))
        for body, documented in BILL_BODY_KEYS.items():
            keys.setdefault(body, set()).update(documented)
        for item in _shape_novelty(run.events):
            if item["body_type"] in BILL_BODY_KEYS:
                keys[item["body_type"]].add(item["field"])
    differences = []
    for body in (*FINGERPRINT_BODIES, *BILL_BODY_KEYS):
        arms = sorted(arm for arm in per_arm if body in per_arm[arm])
        for key in sorted(set().union(*(per_arm[arm][body] for arm in arms))) if arms else []:
            present = [arm for arm in arms if key in per_arm[arm][body]]
            if len(present) < len(arms):
                differences.append({"body_type": body, "key": key, "present_in": present,
                                    "missing_in": [arm for arm in arms if arm not in present]})
    return {
        "basis": "per arm: run_end.fingerprints for status, workers, worker_row and workers_summary; for the bill bodies "
        "the documented keys plus every shape_novelty field of that body type",
        "per_arm": {arm: {body: sorted(keys) for body, keys in sorted(bodies.items())} for arm, bodies in sorted(per_arm.items())},
        "differences": differences,
    }


# --- the pilot section [ST2, AD3, AD18, AD36-AD38, AD48, AD78, AD84, AD88, AD92] ------------------


def pilot_section(runs: Sequence[Run], jobs_by_run: Mapping[str, Sequence[Job]], skipped: Sequence[tuple[_RunFile, str]],
                  bills: _Bills) -> dict[str, Any]:
    """numbers.pilot: E1 is a pilot whose data are exploratory (never in C1, a c fit or another
    analysis), so everything about E1 is here and only here. `runs` lists every E1 run that started,
    re-attempts included [AD18], with its start time and stop reason [AD48]; the other lists follow
    the runs in the order given (the ORDER RULE's [AD95])."""
    entries = [_pilot_run_entry(run, jobs_by_run[run.run_id]) for run in runs]
    entries += [_skipped_run_entry(rf, reason) for rf, reason in skipped]
    entries.sort(key=lambda e: (e["start_wall"] is None, e["start_wall"] or 0.0, e["run_id"]))
    all_jobs = [job for run in runs for job in jobs_by_run[run.run_id]]
    return {
        "runs": entries,
        "status_table": [row for run in runs for row in _status_table(run, jobs_by_run[run.run_id])],
        "calibration": [_pilot_calibration(run, jobs_by_run[run.run_id], bills) for run in runs],
        "warm": {"pilot": True, "basis": "pilot values (E1, exploratory): warm handler time per model x GPU",
                 "rows": warm_section(all_jobs)},
        "windows": [row for run in runs for row in _windows(jobs_by_run[run.run_id])],
        "throttled_advancing": [row for run in runs for row in _throttled_advancing(run.run_id, run.polls)],
        "initializing_started": [row for run in runs for row in _initializing_started(run.run_id, run.polls)],
        "clock_lost": [row for run in runs for row in _clock_lost(run.run_id, run.polls, run.uptime_lag_s)],
    }


def throttled_advancing_entries(run_dir: str | Path) -> list[dict[str, Any]]:
    """[AD84] One run's throttled_advancing entries: the ones calibration_summary lists for that run
    (and numbers.pilot for an E1 run), by the same rule [AD38] over the same polls (_run_polls, the
    run's events before its first recovery_start), as {run_id, worker_id, first_t, last_t, advance_s}.

    `run`'s closing summary prints them (the driver imports analysis lazily, after the run ended).
    The worker ids are the run's own: calibration_summary scrubs them before it writes
    calibration.json, while the closing summary shows them on the owner's terminal, as the driver
    shows endpoint ids, so the worker can be found in the console. Raises FileNotFoundError for a
    folder without events.jsonl; the driver prints any exception as "not computed"."""
    path = Path(run_dir)
    if not (path / "events.jsonl").is_file():
        raise FileNotFoundError(f"no events.jsonl in {path}")
    rf = _read_run_file(path)
    return _throttled_advancing(rf.run_id, _run_polls(rf))


def _pilot_run_entry(run: Run, jobs: Sequence[Job]) -> dict[str, Any]:
    stop = run.stop or {}
    return {
        "run_id": run.run_id, "model": run.model, "analysed": True, "start_wall": run.start_wall, "attempt": run.attempt,
        "end_status": run.end_status, "stop_reason": _str(stop.get("reason")), "stop_detail": _str(stop.get("detail")),
        "n_jobs": len(jobs), "labels": dict(sorted(Counter(j.label for j in jobs).items())),
        "polls": _poll_counts(run.polls),
        "deviations": dict(sorted(Counter(_str(d.get("kind")) or "unknown" for d in run.deviations).items())),
        "torn_sidecars": run.torn[0], "warnings": list(run.warnings),
    }


def _skipped_run_entry(rf: _RunFile, reason: str) -> dict[str, Any]:
    stop = rf.stop or {}
    end = _last(rf.events, "run_end") or {}
    return {"run_id": rf.run_id, "model": rf.model, "analysed": False, "skip_reason": reason, "start_wall": rf.start_wall,
            "attempt": rf.attempt, "end_status": _str(end.get("status")), "stop_reason": _str(stop.get("reason")),
            "stop_detail": _str(stop.get("detail"))}


def _status_table(run: Run, jobs: Sequence[Job]) -> list[dict[str, Any]]:
    """Per E1 start (kind "start"), the serving worker's status and container-clock fields at each
    usable poll from submit to process start and from process start to pickup, after the previous
    job's worker at the first usable poll after that job's idle timeout [ST2]; and, for the run's
    last job, its worker at the first usable poll after its idle timeout (kind "after_last_job", a
    drain poll when teardown came first), so every idle timeout that ran its course is shown."""
    usable = [p for p in run.polls if p.usable]
    out, previous = [], None
    for job in jobs:
        if job.role == "start":
            rows = _after_idle(run, previous, usable) + _start_polls(run, job, usable)
            out.append({"run_id": run.run_id, "kind": "start", "job_seq": job.job_seq, "episode": job.episode, "label": job.label,
                        "submit_wall": job.submit_wall, "polls": rows})
        previous = job
    if previous is not None:
        out.append({"run_id": run.run_id, "kind": "after_last_job", "job_seq": previous.job_seq, "episode": previous.episode,
                    "label": previous.label, "submit_wall": previous.submit_wall, "polls": _after_idle(run, previous, usable)})
    return out


def _after_idle(run: Run, previous: Job | None, usable: Sequence[_Poll]) -> list[dict[str, Any]]:
    """The previous job's worker at the first usable poll after that job's end + idle timeout."""
    if previous is None:
        return []
    end = previous.end_wall if previous.end_wall is not None else previous.client_terminal_wall
    after = next((p for p in usable if end is not None and p.t > end + run.idle_timeout_s), None)
    if after is None:
        return []
    return [_status_row(after, previous.worker_id, "first_after_idle_timeout", "previous job's worker", run.uptime_lag_s)]


def _start_polls(run: Run, job: Job, usable: Sequence[_Poll]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if job.submit_wall is None:
        return rows
    proc_start = _num(job.proc.get("proc_start_wall"))
    until = job.pickup_wall if job.pickup_wall is not None else job.client_terminal_wall
    for poll in usable:
        if poll.t < job.submit_wall or (until is not None and poll.t > until):
            continue
        if proc_start is None:
            phase = "submit_to_pickup"
        else:
            phase = "submit_to_process_start" if poll.t < proc_start else "process_start_to_pickup"
        rows.append(_status_row(poll, job.worker_id, phase, "serving worker", run.uptime_lag_s))
    return rows


def _status_row(poll: _Poll, worker_id: str | None, phase: str, subject: str, lag_s: float) -> dict[str, Any]:
    row = workerstate.row_of(poll.view.rows, worker_id)
    return {
        "t_recv": poll.t, "phase": phase, "poll_phase": poll.phase, "worker": subject, "rows_listed": len(poll.view.rows),
        "listed": row is not None,
        "status": workerstate.status_of(row) if row is not None else None,
        "started_at": row is not None and row.get("startedAt") is not None,
        "uptime_seconds": row is not None and row.get("uptimeSeconds") is not None,
        "clock": workerstate.clock_state(row, poll.t, lag_s=lag_s) if row is not None else None,
    }


def _windows(jobs: Sequence[Job]) -> list[dict[str, Any]]:
    """[AD3, AD36] Per same-process job past the tolerance, the window decisions of labeller rules 2
    and 3 (each poll's status, clock age t - ct and ct - e beside its decision and late_stop_s), its
    label and the largest late_stop_s."""
    out = []
    for job in jobs:
        gap = job.evidence.get("gap_polls")
        if not isinstance(gap, Mapping):
            continue
        decisions = [{key: _json_safe(d.get(key)) for key in DECISION_KEYS} for d in gap.get("decisions") or [] if isinstance(d, Mapping)]
        out.append({
            "run_id": job.run.run_id, "job_seq": job.job_seq, "episode": job.episode, "role": job.role, "label": job.label,
            "unlabelled_reason": job.unlabelled_reason, "due_stop_wall": _num(gap.get("due_stop_wall")),
            "late_stop_s": _num(gap.get("late_stop_s")), "note": _str(gap.get("note")),
            "polls": {key: _json_safe(gap.get(key)) for key in ("n", "kept_alive", "scaled_down", "neither", "before_submit", "unreliable")},
            "decisions": decisions,
        })
    return out


def _pilot_calibration(run: Run, jobs: Sequence[Job], bills: _Bills) -> dict[str, Any]:
    """[ST2, AD37, AD54] One E1 run's calibration values: the observed uptime lag (t_recv minus the
    container time at every usable poll that lists a serving worker RUNNING: its container is known
    to run, so this is the age UPTIME_LAG_S must cover), the refresh period of the serving workers'
    uptimeSeconds (which also sizes the drain extension's bias), whether the first start pulled, and
    the final spend event's observed_usd against the billed GPU USD."""
    serving = {j.worker_id for j in jobs if j.worker_id}
    first = next((j for j in jobs if j.role == "start" and j.first_start_after_create), None)
    observed = _final_observed(run.events)
    billed = None
    if bills.given:
        latest = _Bills.latest(bills.for_run(run.run_id, run.endpoint_ids))
        billed = _r(_Bills.sums(latest)["gpuAmount"], 6) if latest else None
    return {
        "run_id": run.run_id,
        "uptime_lag_s": _spread(_uptime_lags(run.polls, serving)),
        "refresh_period_s": _spread(_refresh_periods(run.polls, serving)),
        "first_start": None if first is None else {"job_seq": first.job_seq, "label": first.label,
                                                   "pulled": first.label == labeller.COLD_PULL},
        "observed_usd": observed,
        "billed_gpu_usd": billed,
        "billed_minus_observed_usd": _r(billed - observed, 6) if billed is not None and observed is not None else None,
    }


def _final_observed(events: Sequence[Mapping[str, Any]]) -> float | None:
    """observed_usd of the run's final spend event (logged after close_out)."""
    finals = [e for e in events if e.get("type") == "spend" and e.get("final") is True]
    return _num(finals[-1].get("observed_usd")) if finals else None


def _uptime_lags(polls: Sequence[_Poll], ids: set[str]) -> list[float]:
    """The clock ages t - ct of the serving workers' RUNNING rows over usable polls. A clock ahead of
    its poll (workerstate.clock_ahead: a resumed container, whose startedAt was reset while its
    uptime kept counting) has no age and is left out [AD160]."""
    lags = []
    for poll in polls:
        if not poll.usable:
            continue
        for row in _rows_by_id(poll).values():
            if row.get("id") in ids and workerstate.status_of(row) == "RUNNING":
                ct = workerstate.container_time(row)
                if ct is not None and not workerstate.clock_ahead(row, poll.t):
                    lags.append(poll.t - ct)
    return lags


def _refresh_periods(polls: Sequence[_Poll], ids: set[str] | None = None) -> list[float]:
    """The times between consecutive changes of a row's uptimeSeconds over usable polls [AD37, AD55],
    per worker id and container (its startedAt), all rows pooled. A chain restarts when a usable poll
    does not list the row with its clock, when its startedAt changes (a new container, whose uptime
    restarts), or after more than MAX_POLL_GAP_S without a listing (time the labeller also calls
    unobserved): a change seen after such a break has no known time, so it only starts a new chain."""
    # id -> (startedAt, last value, time of the last change, time of the last listing)
    state: dict[str, tuple[str, float, float | None, float]] = {}
    periods = []
    for poll in polls:
        if not poll.usable:
            continue
        rows = _rows_by_id(poll)
        for rid in [rid for rid in state if rid not in rows]:
            del state[rid]
        for rid, row in rows.items():
            if ids is not None and rid not in ids:
                continue
            started, value = row.get("startedAt"), _num(row.get("uptimeSeconds"))
            if not isinstance(started, str) or value is None:
                state.pop(rid, None)
                continue
            known = state.get(rid)
            if known is None or known[0] != started or poll.t - known[3] > constants.MAX_POLL_GAP_S:
                state[rid] = (started, value, None, poll.t)
            elif value != known[1]:
                if known[2] is not None:
                    periods.append(poll.t - known[2])
                state[rid] = (started, value, poll.t, poll.t)
            else:
                state[rid] = (*known[:3], poll.t)
    return periods


def _throttled_advancing(run_id: str, polls: Sequence[_Poll]) -> list[dict[str, Any]]:
    """[AD38] Rows listed THROTTLED whose container clock advanced while they stayed listed
    THROTTLED. Per worker id, each unbroken stretch of usable polls listing it THROTTLED (failed and
    status-unreliable polls are skipped); of the stretch's polls that show its container clock, when
    the last lies at least ADVANCE_WINDOW_S after the first and its container time is greater, the
    entry is {run_id, worker_id, first_t, last_t, advance_s}. AD35-AD37 rest on THROTTLED rows never
    running a container, so any entry in E0 or E1 is a pilot finding. Sorted by first_t, then by
    each id's first appearance in the polls (the id only as the final tie-break) [AD95]."""
    open_: dict[str, list[tuple[float, float | None]]] = {}
    out: list[dict[str, Any]] = []

    def close(rid: str, points: list[tuple[float, float | None]]) -> None:
        clocked = [(t, ct) for t, ct in points if ct is not None]
        if len(clocked) >= 2:
            (t_a, ct_a), (t_b, ct_b) = clocked[0], clocked[-1]
            if t_b - t_a >= constants.ADVANCE_WINDOW_S and ct_b > ct_a:
                out.append({"run_id": run_id, "worker_id": rid, "first_t": t_a, "last_t": t_b, "advance_s": _r(ct_b - ct_a)})

    for poll in polls:
        if not poll.usable:
            continue
        throttled = {rid: workerstate.container_time(row) for rid, row in _rows_by_id(poll).items()
                     if workerstate.status_of(row) == "THROTTLED"}
        for rid in [rid for rid in open_ if rid not in throttled]:
            close(rid, open_.pop(rid))
        for rid, ct in throttled.items():
            open_.setdefault(rid, []).append((poll.t, ct))
    for rid, points in open_.items():
        close(rid, points)
    return _by_time_then_ordinal(out, "first_t", polls)


def _initializing_started(run_id: str, polls: Sequence[_Poll]) -> list[dict[str, Any]]:
    """[AD78] Every worker id that a usable poll lists INITIALIZING with a parseable startedAt (it is
    in that poll's PollView.initializing_started_ids [AD9]), in order of first appearance: the first
    and last usable polls that list it, the sorted statuses they list for it, and its longest
    INITIALIZING stretch (_longest_stretch [AD92]). It judges nothing: pre-staging rows are expected
    here, and the owner reads the list at the pilot review."""
    views = [poll.view for poll in polls]
    candidates = list(dict.fromkeys(rid for view in views if view.usable for rid in view.initializing_started_ids))
    stretches = workerstate.initializing_stretches(views)
    out = []
    for rid in candidates:
        listing = [(poll.t, workerstate.status_of(row)) for poll in polls if poll.usable
                   for row in [_rows_by_id(poll).get(rid)] if row is not None]
        statuses = {status for _, status in listing}
        longest = _longest_stretch([s for s in stretches if s.worker_id == rid])
        out.append({
            "run_id": run_id, "worker_id": rid, "first_t": listing[0][0], "last_t": listing[-1][0],
            "statuses": sorted(s for s in statuses if s is not None) + ([None] if None in statuses else []),
            "longest_stretch": {"first_t": longest.first_t, "last_t": longest.last_t, "polls": longest.polls},
        })
    return out


def _longest_stretch(stretches: Sequence[workerstate.InitializingStretch]) -> workerstate.InitializingStretch:
    """[AD92] A worker id's longest INITIALIZING stretch: of its runs of consecutive usable polls that
    list it INITIALIZING with a parseable startedAt (workerstate.initializing_stretches: failed and
    status-unreliable polls skipped, as in AD41's stretch rule), the one with the largest time span
    (InitializingStretch.span_s, the quantity AD41 compares with INITIALIZING_STRETCH_S); ties go to
    the stretch with the most polls, then to the earliest. Spans are compared to the microsecond:
    the difference of two epoch times carries about 1e-7 s of float noise, which must not decide a
    tie (as in Job.handler_s)."""
    return max(stretches, key=lambda s: (round(s.span_s, 6), s.polls, -s.first_index))


# [AD144] clock_lost's kinds. Only CLOCK_LOST_WHILE_LIVE entries are pilot findings for window_decision
# step 2 [AD3]; CLOCK_LOST_STOP is the documented stop pattern; CLOCK_LOST_UNCLEAR is neither.
CLOCK_LOST_STOP = "stop_pattern"
CLOCK_LOST_WHILE_LIVE = "lost_while_live"
CLOCK_LOST_UNCLEAR = "unclear"
_LIVE_STATUSES = ("RUNNING", "IDLE", "INITIALIZING")


def _clock_lost(run_id: str, polls: Sequence[_Poll], lag_s: float = constants.UPTIME_LAG_S) -> list[dict[str, Any]]:
    """[AD88, AD144] Every loss of a container clock, one entry per (worker id, loss), built like
    throttled_advancing (usable polls only; failed and status-unreliable polls are skipped). A loss
    is a usable poll that lists the id without a container clock after an earlier usable poll of
    the run listed it with one; the id loses its clock again only after a usable poll lists it with
    a clock once more. Each entry is {run_id, worker_id, last_clock_t, last_clock_status,
    first_no_clock_t, status, clock_back_t, clock_back_same_started_at, kind}: last_clock_t is the
    latest usable poll before the loss that listed the id with a clock and last_clock_status the
    status it listed there; first_no_clock_t the first poll without the clock and status the status
    there (workerstate.status_of); clock_back_t the first later usable poll that lists the id with
    a clock again (None when none does) and clock_back_same_started_at whether that poll's startedAt
    is the one at last_clock_t (the same container kept running), None without one. kind is
    CLOCK_LOST_STOP ("stop_pattern") when the last clocked poll listed the row THROTTLED, or its
    clock was frozen there (t - container time > lag_s, as window_decision step 1 reads a frozen
    clock): the documented stop pattern. It is CLOCK_LOST_WHILE_LIVE ("lost_while_live") when that
    poll listed it RUNNING, IDLE or INITIALIZING with an advancing clock (workerstate.advancing
    against the value at least ADVANCE_WINDOW_S earlier, AD7), and CLOCK_LOST_UNCLEAR otherwise.
    window_decision step 2 [AD3] reads a lost clock as scaled down, because a running container
    keeps its clock, so a lost_while_live entry in E0 or E1 is a pilot finding for that step; the
    other kinds are listed, not findings. Sorted like throttled_advancing [AD95]."""
    history = workerstate.ClockHistory()
    last: dict[str, dict[str, Any]] = {}  # id -> its latest clocked usable poll
    open_: dict[str, dict[str, Any]] = {}  # id -> its loss whose clock has not come back
    found: list[dict[str, Any]] = []
    for poll in polls:
        if not poll.usable:
            continue
        for rid, row in _rows_by_id(poll).items():
            ct = workerstate.container_time(row)
            started = workerstate.parse_started_at(row.get("startedAt"))
            if ct is not None:
                lost = open_.pop(rid, None)
                if lost is not None:
                    lost["clock_back_t"] = poll.t
                    lost["clock_back_same_started_at"] = started == last[rid]["started"]
                status = workerstate.status_of(row)
                last[rid] = {"t": poll.t, "status": status, "started": started,
                             "frozen": poll.t - ct > lag_s,
                             "advancing": workerstate.advancing(row, history.earlier(rid, poll.t))}
            elif rid in last and rid not in open_:
                clocked = last[rid]
                open_[rid] = {"run_id": run_id, "worker_id": rid, "last_clock_t": clocked["t"],
                              "last_clock_status": clocked["status"], "first_no_clock_t": poll.t,
                              "status": workerstate.status_of(row), "clock_back_t": None,
                              "clock_back_same_started_at": None, "kind": _clock_lost_kind(clocked)}
                found.append(open_[rid])
        history.record(poll.t, poll.view.rows)
    return _by_time_then_ordinal(found, "first_no_clock_t", polls)


def _clock_lost_kind(clocked: Mapping[str, Any]) -> str:
    """[AD144] A loss's kind from its last clocked poll (see _clock_lost)."""
    if clocked["status"] == "THROTTLED" or clocked["frozen"]:
        return CLOCK_LOST_STOP
    if clocked["status"] in _LIVE_STATUSES and clocked["advancing"]:
        return CLOCK_LOST_WHILE_LIVE
    return CLOCK_LOST_UNCLEAR


def _rows_by_id(poll: _Poll) -> dict[str, Mapping[str, Any]]:
    """The poll's rows by string id, the first row of each id."""
    rows: dict[str, Mapping[str, Any]] = {}
    for row in poll.view.rows:
        rid = row.get("id")
        if isinstance(rid, str):
            rows.setdefault(rid, row)
    return rows


def _spread(values: Sequence[float]) -> dict[str, Any] | None:
    """{n, median_s, max_s}, or None when nothing was measured."""
    if not values:
        return None
    return {"n": len(values), "median_s": _r(stats.median(values)), "max_s": _r(max(values))}


# --- report --calibration [ST1, ST2, AD18, AD19, AD37, AD38, AD48, AD55, AD78, AD82, AD88] --------


def calibration_summary(run_dirs: Iterable[str | Path] | str | Path, bills_dir: str | Path | None = None, *,
                        out_dir: str | Path | None = None) -> dict[str, Any]:
    """`report --calibration`: the E0 calibration summary and E1's pilot calibration values, written
    to <out>/calibration.json (default `<data>/analysis`, as for numbers.json) and returned.

    Per E0 run, re-attempts included and each with its start time and stop reason: the statuses and
    fields seen per row, each row's pre-staging duration, the refresh period of uptimeSeconds, the
    THROTTLED rows whose clock advanced, the rows seen INITIALIZING with a startedAt, the worker ids
    that lost their container clock [AD88], whether any charge appeared, the bill shape of the
    deleted endpoint, the non-GPU components, and each endpoint's lifecycle window with the GPU
    charges inside it. Then E1's calibration values (the Pilot section's lists included), and the
    number of E0 runs, which numbers.json does not carry. Bill reads follow the storage rule [AD82].
    Raises ValueError without an E0 or E1 run.
    """
    paths = [Path(run_dirs)] if isinstance(run_dirs, (str, Path)) else [Path(p) for p in run_dirs]
    warnings: list[str] = []
    files = _read_run_files(paths, warnings)
    e0 = sorted((rf for rf in files if rf.arm == constants.CALIBRATION_ARM), key=_start_order)
    e1 = sorted((rf for rf in files if rf.arm in PILOT_ONLY_ARMS), key=_file_order)  # as numbers.pilot [AD95]
    if not e0 and not e1:
        raise ValueError("no E0 or E1 run to summarise: " + ("; ".join(warnings) or "none was given"))
    bills = _Bills.load(bills_dir)
    if bills.unreadable:
        warnings.append(f"bills: {bills.unreadable} stored bill read(s) could not be read")
    runs, jobs_by_run, skipped = [], {}, []
    for rf in e1:
        try:
            run = _build_run(rf)
        except RunSkipped as err:
            skipped.append((rf, str(err)))
            warnings.append(f"skipped {rf.path.name}: {err}")
            continue
        runs.append(run)
        jobs_by_run[run.run_id] = jobs_for(run)
    pilot = pilot_section(runs, jobs_by_run, skipped, bills)
    summary = {
        "schema": CALIBRATION_SCHEMA,
        "e0_runs": len(e0),
        "e0": [_e0_entry(rf, bills) for rf in e0],
        "e1": {key: pilot[key] for key in ("runs", "calibration", "throttled_advancing", "initializing_started", "clock_lost")},
        "warnings": warnings,
    }
    items = [(rf.run_id, rf.events_all, _endpoint_ids(rf.events_all)) for rf in (*e0, *e1)]
    summary = _scrub(_json_safe(summary), _id_labels(items))
    out = Path(out_dir) if out_dir is not None else paths[0].resolve().parent.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _e0_entry(rf: _RunFile, bills: _Bills) -> dict[str, Any]:
    start = rf.start
    polls = _run_polls(rf)
    endpoint_ids = _endpoint_ids(rf.events)
    reads = bills.for_run(rf.run_id, frozenset(endpoint_ids))
    latest = _Bills.latest(reads)
    sums = _Bills.sums(latest) if latest else None
    stop = rf.stop or {}
    end = _last(rf.events, "run_end") or {}
    return {
        "run_id": rf.run_id, "model": rf.model, "account_label": _str(start.get("account_label")),
        "start_wall": rf.start_wall, "attempt": rf.attempt, "end_status": _str(end.get("status")),
        "stop_reason": _str(stop.get("reason")), "stop_detail": _str(stop.get("detail")),
        "polls": _poll_counts(polls),
        "statuses": _status_census(polls),
        "prestaging": _prestaging(polls),
        "refresh_period_s": _spread(_refresh_periods(polls)),
        "throttled_advancing": _throttled_advancing(rf.run_id, polls),
        "initializing_started": _initializing_started(rf.run_id, polls),
        "clock_lost": _clock_lost(rf.run_id, polls, _poll_settings(start, _first(rf.events, "endpoint_verified") or {})[2]),
        "reads": len(reads),
        "charge_appeared": _charge_appeared(reads) if reads else None,
        "bill_shape": [_bill_shape(read) for read in latest],
        "non_gpu_usd": {k: _r(sums[k], 6) for k in NON_GPU_FIELDS} if sums else None,
        "lifecycle_windows": _lifecycle_windows(rf, reads),
    }


def _status_census(polls: Sequence[_Poll]) -> dict[str, dict[str, int]]:
    """Per status, over successful polls (status-unreliable ones included: the census is about the
    shapes RunPod sends): row observations, distinct worker ids, and how many carried startedAt,
    uptimeSeconds and a container clock (both, parseable)."""
    census: dict[str, dict[str, Any]] = {}
    for poll in polls:
        if not poll.view.ok:
            continue
        for row in poll.view.rows:
            status = workerstate.status_of(row) or "(none)"
            cell = census.setdefault(status, {"rows": 0, "workers": set(), "with_started_at": 0, "with_uptime_seconds": 0,
                                              "with_clock": 0})
            cell["rows"] += 1
            if isinstance(row.get("id"), str):
                cell["workers"].add(row["id"])
            cell["with_started_at"] += row.get("startedAt") is not None
            cell["with_uptime_seconds"] += row.get("uptimeSeconds") is not None
            cell["with_clock"] += workerstate.container_time(row) is not None
    return {status: {**cell, "workers": len(cell["workers"])} for status, cell in sorted(census.items())}


def _prestaging(polls: Sequence[_Poll]) -> list[dict[str, Any]]:
    """Per row, from its first usable poll to the last poll of its first unbroken INITIALIZING
    stretch: the pre-staging that ST8's wait keeps out of the measured starts."""
    first_seen: dict[str, float] = {}
    stretch: dict[str, list[float]] = {}
    ended: set[str] = set()
    for poll in polls:
        if not poll.usable:
            continue
        listed = {rid: workerstate.status_of(row) for rid, row in _rows_by_id(poll).items()}
        for rid in stretch:
            if rid not in ended and listed.get(rid) != "INITIALIZING":
                ended.add(rid)
        for rid, status in listed.items():
            first_seen.setdefault(rid, poll.t)
            if status == "INITIALIZING" and rid not in ended:
                stretch.setdefault(rid, []).append(poll.t)
    rows = [{"worker_id": rid, "first_t": first_seen[rid], "stretch_first_t": times[0], "stretch_last_t": times[-1],
             "polls": len(times), "duration_s": _r(times[-1] - first_seen[rid])} for rid, times in stretch.items()]
    return _by_time_then_ordinal(rows, "first_t", polls)


def _lifecycle_windows(rf: _RunFile, reads: Sequence[_BillRead]) -> list[dict[str, Any]]:
    """[AD19] The endpoint's lifecycle window, from the run's create_pending to its first
    submit_intent, or, with no job (E0 always), to the end of its teardown: the endpoint_deleted
    deleted_wall (whole file), else its teardown event, else the run's last event before
    recovery_start (never "now"); and the GPU charges inside it (a bucket overlapping the window
    widened by BILLING_ATTRIBUTION_SLACK_S) and outside it, per stored read and for the latest."""
    create = next((t for t in (_num(e.get("t_wall")) for e in rf.events if e.get("type") == "create_pending") if t is not None), None)
    if create is None:
        return []
    intents = [t for t in (_num(e.get("submit_wall")) for e in rf.events if e.get("type") == "submit_intent") if t is not None]
    deleted = [t for t in (_num(e.get("deleted_wall")) for e in rf.events_all if e.get("type") == "endpoint_deleted") if t is not None]
    teardown = [t for t in (_num(e.get("t_wall")) for e in rf.events if e.get("type") == "teardown") if t is not None]
    last = [t for t in (_num(e.get("t_wall")) for e in rf.events) if t is not None]
    end = intents[0] if intents else (max(deleted) if deleted else (max(teardown) if teardown else max(last)))
    endpoint = next((e.get("endpoint_id") for e in rf.events if e.get("type") == "endpoint_created" and _str(e.get("endpoint_id"))), None)
    per_read = [{"read_wall": read.read_wall, **_window_charges(read, create, end)}
                for read in sorted(reads, key=lambda r: (r.read_wall is None, r.read_wall or 0.0, r.name))]
    latest = per_read[-1] if per_read else {"gpu_usd_inside": None, "gpu_usd_outside": None}
    return [{"endpoint": endpoint, "start": create, "end": end, "gpu_usd_inside": latest["gpu_usd_inside"],
             "gpu_usd_outside": latest["gpu_usd_outside"], "reads": per_read}]


def _window_charges(read: _BillRead, start: float, end: float) -> dict[str, float | None]:
    """One read's GPU USD in buckets overlapping [start, end + BILLING_ATTRIBUTION_SLACK_S] (charges
    post up to two 5-minute intervals late) and in the other buckets."""
    inside = outside = 0.0
    for rec in read.records:
        s, e = workerstate.parse_started_at(rec.get("startTime")), workerstate.parse_started_at(rec.get("endTime"))
        amount = _num(rec.get("gpuAmount")) or 0.0
        if s is not None and e is not None and s < end + constants.BILLING_ATTRIBUTION_SLACK_S and e > start:
            inside += amount
        else:
            outside += amount
    return {"gpu_usd_inside": _r(inside, 6), "gpu_usd_outside": _r(outside, 6)}


def _bill_shape(read: _BillRead) -> dict[str, Any]:
    keys = sorted({k for rec in read.records for k in rec})
    sums = {k: _r(math.fsum(_num(rec.get(k)) or 0.0 for rec in read.records), 6)
            for k in sorted(set(AMOUNT_FIELDS) | {k for rec in read.records for k in _amount_keys(rec)})}
    return {"endpoints": list(read.endpoint_ids), "read_wall": read.read_wall, "records": len(read.records),
            "record_keys": keys, "metadata_present": read.has_metadata, "sums": sums}


def _amount_keys(record: Mapping[str, Any]) -> list[str]:
    return [k for k in record if isinstance(k, str) and k.endswith("Amount")]


def _charge_appeared(reads: Sequence[_BillRead]) -> bool:
    """Whether any stored record of any read carries an amount above 0 (ST1: E0 expects none)."""
    for read in reads:
        for record in read.records:
            if any((_num(record.get(key)) or 0.0) > 0 for key in _amount_keys(record)):
                return True
    return False


def render_calibration(summary: Mapping[str, Any]) -> str:
    """The calibration summary as Markdown, for `report --calibration` to print."""
    lines = ["# Calibration summary (report --calibration)", "",
             f"E0 runs: {summary['e0_runs']}. E0 records are calibration only: no analysis and no public export uses them.", ""]
    for run in summary["e0"]:
        lines += _md_e0_run(run)
    e1 = summary["e1"]
    lines += ["## E1 pilot calibration values", ""] + _md_pilot_runs(e1["runs"]) + [""] + _md_pilot_calibration(e1["calibration"])
    lines += [""] + _md_throttled(e1["throttled_advancing"]) + [""] + _md_initializing(e1["initializing_started"])
    lines += [""] + _md_clock_lost(e1["clock_lost"])
    warnings = summary.get("warnings") or []
    lines += ["", "## Warnings", ""] + ([f"- {w}" for w in warnings] or ["None."])
    return "\n".join(lines).rstrip() + "\n"


def _md_e0_run(run: Mapping[str, Any]) -> list[str]:
    stop = f" ({run['stop_reason']}: {run['stop_detail'] or 'no detail'})" if run["stop_reason"] else ""
    out = [f"## E0 run {run['run_id']} ({run['model'] or 'model n/a'}, account {run['account_label'] or 'n/a'})", "",
           f"Started {_when(run['start_wall'])}, attempt {_na(run['attempt'])}; ended {run['end_status'] or 'without a run_end'}"
           f"{stop}. Polls: {_counts_text(run['polls'])}.", ""]
    if run["stop_reason"] == "no_scale_down":
        out += ["**Calibration finding**: the run stopped with no_scale_down, a worker awake without a job.", ""]
    rows = [[status, c["rows"], c["workers"], c["with_started_at"], c["with_uptime_seconds"], c["with_clock"]]
            for status, c in sorted(run["statuses"].items())]
    out += _table(["status", "rows", "workers", "with startedAt", "with uptimeSeconds", "with a container clock"], rows) + [""]
    stages = [[p["worker_id"], _when(p["first_t"]), _when(p["stretch_last_t"]), p["polls"], _f(p["duration_s"], 1)] for p in run["prestaging"]]
    out += ["Pre-staging per row (first poll to the last poll of its first INITIALIZING stretch):", ""]
    out += (_table(["worker", "first poll", "stretch end", "INITIALIZING polls", "duration (s)"], stages) if stages else ["None seen."]) + [""]
    out += [f"Refresh period of uptimeSeconds: {_spread_text(run['refresh_period_s'])}.", ""]
    out += _md_throttled(run["throttled_advancing"]) + [""] + _md_initializing(run["initializing_started"]) + [""]
    out += _md_clock_lost(run["clock_lost"]) + [""]
    charge = {True: "yes", False: "no", None: "no stored read"}[run["charge_appeared"]]
    out += [f"Bill reads: {run['reads']}; any charge appeared: {charge}.", ""]
    for shape in run["bill_shape"]:
        sums = ", ".join(f"{k} {v:.6f}" for k, v in sorted(shape["sums"].items()))
        out += [f"Bill shape (latest read, {_when(shape['read_wall'])}): {shape['records']} record(s); keys "
                f"{', '.join(shape['record_keys']) or 'none'}; metadata {'present' if shape['metadata_present'] else 'absent'}; "
                f"sums: {sums}.", ""]
    if run["non_gpu_usd"] is not None:
        out += ["Non-GPU components (USD): " + ", ".join(f"{k} {v:.6f}" for k, v in sorted(run["non_gpu_usd"].items())) + ".", ""]
    for window in run["lifecycle_windows"]:
        out += [f"Lifecycle window of {window['endpoint'] or 'the endpoint'}: {_when(window['start'])} to {_when(window['end'])}; "
                f"GPU USD inside {_usd(window['gpu_usd_inside'])}, outside {_usd(window['gpu_usd_outside'])} (latest read).", ""]
        rows = [[_when(r["read_wall"]), _usd(r["gpu_usd_inside"]), _usd(r["gpu_usd_outside"])] for r in window["reads"]]
        if len(rows) > 1:
            out += _table(["read", "GPU USD inside", "GPU USD outside"], rows) + [""]
    return out


# --- bills ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class _BillRead:
    """One stored bill read of one endpoint (ARCHITECTURE "Bills"), in either form."""

    name: str
    run_id: str | None
    endpoint_ids: tuple[str, ...]
    read_wall: float | None
    records: tuple[Mapping[str, Any], ...]
    has_metadata: bool


@dataclass
class _Bills:
    """The stored bill reads under a bills folder. Analysis reads the amounts it reports itself,
    feeAmount included, which reconcile's BillRecord does not carry."""

    reads: list[_BillRead]
    unreadable: int
    given: bool

    @classmethod
    def load(cls, bills_dir: str | Path | None, skip: Iterable[str | Path] = ()) -> _Bills:
        """The counted reads of <bills_dir>/<account>/<read>.json, by the storage rule [AD82]: no
        other file below the folder is read, and a read stored under a folder named
        identity_mismatch, or marked "identity_ok": false, was made while the account identity did
        not match and counts for nothing, so it is skipped without a trace (the public export leaves
        it out, and numbers.json must reproduce). A document whose identity_ok is neither true nor
        false cannot be placed, so it counts as unreadable, with the warning that names those. The
        files in `skip` (the calibration arm's bills, AD147) are not read at all."""
        if bills_dir is None:
            return cls([], 0, False)
        root = Path(bills_dir)
        left_out = {Path(p).resolve() for p in skip}
        reads, unreadable = [], 0
        stored = [] if not root.is_dir() or root.name == reconcile.IDENTITY_MISMATCH_DIR else root.glob("*/*.json")
        for path in sorted(p for p in stored if p.is_file() and p.parent.name != reconcile.IDENTITY_MISMATCH_DIR
                           and p.resolve() not in left_out):
            read = _bill_read(path)
            if read is _NOT_COUNTED:
                continue
            if read is None:
                unreadable += 1
            else:
                reads.append(read)  # type: ignore[arg-type]
        return cls(reads, unreadable, True)

    def for_run(self, run_id: str, endpoint_ids: Iterable[str]) -> list[_BillRead]:
        """The run's reads: by the run id the bills command stored, else by endpoint."""
        ids = set(endpoint_ids)
        return [r for r in self.reads if r.run_id == run_id or (r.run_id is None and ids & set(r.endpoint_ids))]

    @staticmethod
    def latest(reads: Sequence[_BillRead]) -> list[_BillRead]:
        """The latest read of each endpoint (reads of one endpoint cover the same buckets)."""
        best: dict[tuple[str, ...], _BillRead] = {}
        for read in reads:
            key = read.endpoint_ids or (read.name,)
            if key not in best or (read.read_wall or -math.inf) >= (best[key].read_wall or -math.inf):
                best[key] = read
        return [best[key] for key in sorted(best)]

    @staticmethod
    def sums(reads: Sequence[_BillRead]) -> dict[str, float]:
        return {k: math.fsum(_num(rec.get(k)) or 0.0 for read in reads for rec in read.records) for k in AMOUNT_FIELDS}


# _bill_read's answer for a read made under an account-identity mismatch [AD82]: it counts for nothing.
_NOT_COUNTED = object()


def _bill_read(path: Path) -> _BillRead | object | None:
    """One stored read; _NOT_COUNTED for a document marked "identity_ok": false [AD82]; or None when
    it cannot be read: unparseable, an identity_ok that is not a boolean, a private form whose text
    does not match its sha256, or a response without a list of record objects."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, Mapping):
        return None
    identity_ok = doc.get(reconcile.IDENTITY_OK_KEY, True)
    if identity_ok is False:
        return _NOT_COUNTED
    if identity_ok is not True:
        return None
    response = doc.get("response")
    if isinstance(response, str):
        digest = _str(doc.get("sha256"))
        if digest is None or hashlib.sha256(response.encode("utf-8")).hexdigest() != digest.lower():
            return None
        try:
            response = json.loads(response)
        except ValueError:
            return None
    if not isinstance(response, Mapping) or not isinstance(response.get("records"), list):
        return None
    if not all(isinstance(rec, Mapping) for rec in response["records"]):
        return None
    ids = doc.get("endpoint_ids")
    endpoint_ids = tuple(sorted(i for i in ids if _str(i))) if isinstance(ids, list) else ()
    return _BillRead(name=path.name, run_id=_str(doc.get("run_id")), endpoint_ids=endpoint_ids, read_wall=_num(doc.get("read_wall")),
                     records=tuple(response["records"]), has_metadata=isinstance(response.get("metadata"), Mapping))


# --- section helpers ------------------------------------------------------------------------


def _model_gpu(job: Job) -> tuple[str, str]:
    return job.run.model, job.run.gpu


def _label_counts(jobs: Sequence[Job]) -> dict[str, Any]:
    labels = Counter(j.label for j in jobs)
    modifiers = Counter(m for j in jobs for m in j.modifiers)
    return {
        "n_jobs": len(jobs),
        "counts": {label: labels.get(label, 0) for label in labeller.LABELS},
        "modifiers": {m: modifiers.get(m, 0) for m in labeller.MODIFIERS},
    }


def _warm_generate_medians(jobs: Sequence[Job]) -> dict[tuple[str, str], float]:
    out = {}
    for key, members in _group([j for j in jobs if is_warm_sample(j)], _model_gpu).items():
        values = [v for v in (_num(j.job.get("generate_s")) for j in members) if v is not None]
        if values:
            out[key] = stats.median(values)
    return out


def _component(name: str, samples: Sequence[tuple[float, str]], n_boot: int) -> dict[str, Any]:
    """One start-up component: its median with job and cluster bootstrap CIs.

    Clusters reach the bootstrap keyed by their order of first appearance, not by their ids:
    stats.cluster_bootstrap_ci resamples clusters in sorted-key order, and the public export
    re-keys gpu_uuid_hash and pseudonymises boot ids, so id keys would give the export other
    cluster CIs than numbers.json (P1: the export reproduces numbers.json, CIs included)."""
    values = [v for v, _ in samples]
    ordinal: dict[str, str] = {}
    clusters: dict[str, list[float]] = defaultdict(list)
    for value, key in samples:
        clusters[ordinal.setdefault(key, f"{len(ordinal):09d}")].append(value)
    return {
        "name": name,
        "n": len(values),
        "n_clusters": len(clusters),
        "median_s": _r(stats.median(values)),
        "ci_s": _pair(stats.bootstrap_ci(values, n_boot=n_boot, seed=BOOT_SEED)),
        "cluster_ci_s": _pair(stats.cluster_bootstrap_ci(clusters, n_boot=n_boot, seed=BOOT_SEED)),
    }


def _regime_record(members: Sequence[Job], **keys: Any) -> dict[str, Any]:
    counts = Counter(j.label for j in members)
    unlabelled = counts.get(labeller.UNLABELLED, 0)
    labelled = len(members) - unlabelled
    shares = {}
    for label in labeller.LABELS:
        if label == labeller.UNLABELLED:
            continue
        k = counts.get(label, 0)
        lo, hi = stats.wilson_interval(k, labelled)
        shares[label] = {"k": k, "n": labelled, "share": _r(k / labelled, 4) if labelled else None, "ci": [_r(lo, 4), _r(hi, 4)]}
    modifiers = Counter(m for j in members for m in j.modifiers)
    return {
        **keys,
        "flashboot": _single({j.run.flashboot for j in members}),
        "gpu": _single({j.run.gpu for j in members}),
        "n_starts": len(members),
        "n_labelled": labelled,
        "n_unlabelled": unlabelled,
        "unlabelled_reasons": _unlabelled_reasons(members),
        "counts": {label: counts.get(label, 0) for label in labeller.LABELS},
        "shares": shares,
        "modifiers": {m: modifiers.get(m, 0) for m in labeller.MODIFIERS},
    }


def _same_gap(gap_s: float | None, target_s: float) -> bool:
    return gap_s is not None and abs(gap_s - target_s) <= GAP_MATCH_S


def _kept_alive_cells(pooled: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every arm and gap with a KEPT_ALIVE start, over the regime shares' starts."""
    return [
        {
            "arm": r["arm"],
            "gap_s": r["gap_s"],
            "flashboot": r["flashboot"],
            "n_kept_alive": r["counts"][labeller.KEPT_ALIVE],
            "n_starts": r["n_starts"],
        }
        for r in pooled
        if r["counts"].get(labeller.KEPT_ALIVE)
    ]


def _rate(rates: Mapping[str, float], gpu_type: str | None, warnings: list[str]) -> float | None:
    """costmodel.rate_for, with an unknown type as None: analysis reports a missing rate, it does
    not stop on one. Two different rates for one type are reported as a warning."""
    if not gpu_type or not rates:
        return None
    try:
        return costmodel.rate_for(rates, gpu_type)
    except KeyError:
        return None
    except ValueError as err:
        message = f"rates: {err}"
        if message not in warnings:
            warnings.append(message)
        return None


def _per_prompt_medians(jobs: Sequence[Job], model: str, gpu_class: str) -> dict[tuple[int, int | None], float]:
    groups = _group(
        [j for j in jobs if is_warm_sample(j) and j.run.model == model and j.run.gpu.upper() == gpu_class.upper() and j.prompt_idx is not None],
        lambda j: (j.prompt_idx, j.seed),
    )
    return {key: stats.median([j.handler_s for j in members]) for key, members in groups.items()}


def _burst_costs(jobs: Sequence[Job], report: Mapping[str, Any]) -> dict[str, Any]:
    """Cost per image of a session cut after its first b jobs, b = 1..4, from reported sessions.

    The billed start and the rate come from the reconcile report; executions come from the
    platform executionTime of the logged jobs; gaps are capped at the idle timeout; the cut
    session is rounded up to a whole second, as the billing model does per worker run. A burst
    is the session's first job and the WARM jobs straight after it: since v0.3 a KEPT_ALIVE job
    continues its session after a long, fully billed gap, and that is no longer one burst.
    """
    session_sets = _report_sessions(report)
    if not session_sets:
        return {"available": False, "reason": "the reconcile report has no sessions"}
    by_endpoint: dict[str, list[Job]] = defaultdict(list)
    for job in jobs:
        for endpoint_id in job.run.endpoint_ids:
            by_endpoint[endpoint_id].append(job)
    costs: dict[tuple[str, str, str, str, int], list[float]] = defaultdict(list)
    skipped = Counter()
    for start_def, sessions in sorted(session_sets.items()):
        for session in sessions:
            members = _session_jobs(session, by_endpoint)
            reason = _session_problem(session, members)
            if reason:
                skipped[reason] += 1
                continue
            rate = _num(session.get("rate_usd_s")) or _num(session["usd"]) / _num(session["billed_s"])
            start_s, idle_s = _num(session["start_s"]), _num(session.get("idle_s"))
            idle_s = idle_s if idle_s is not None else members[0].run.idle_timeout_s
            members = _first_burst(members)
            for burst in range(1, min(MAX_BURST, len(members)) + 1):
                cut = members[:burst]
                gaps = math.fsum(min(max(0.0, b.pickup_wall - a.end_wall), idle_s) for a, b in zip(cut, cut[1:]))
                billed = math.ceil(start_s + math.fsum(j.exec_s for j in cut) + gaps + idle_s - 1e-9)
                key = (start_def, members[0].run.model, members[0].run.gpu, members[0].label, burst)
                costs[key].append(billed * rate / burst)
    rows = [
        {
            "start_def": key[0],
            "model": key[1],
            "gpu": key[2],
            "regime": key[3],
            "burst": key[4],
            "n_sessions": len(values),
            "median_usd_per_image": _r(stats.median(values), 6),
            "min_usd_per_image": _r(min(values), 6),
            "max_usd_per_image": _r(max(values), 6),
        }
        for key, values in sorted(costs.items())
    ]
    return {
        "available": True,
        "basis": "billed start and rate (rate_usd_s, else usd / billed_s) from each reported session; a burst is the session's "
        "first job and the WARM jobs straight after it; executions from executionTime; gaps capped at the idle timeout; "
        "each cut session rounded up to a whole second",
        "rows": rows,
        "skipped_sessions": dict(sorted(skipped.items())),
    }


def _first_burst(members: Sequence[Job]) -> list[Job]:
    """The session's first job and the WARM jobs that follow it without a break."""
    burst = list(members[:1])
    for job in members[1:]:
        if job.label != labeller.WARM:
            break
        burst.append(job)
    return burst


def _session_jobs(session: Mapping[str, Any], by_endpoint: Mapping[str, list[Job]]) -> list[Job]:
    endpoint_id = _str(session.get("endpoint_id"))
    first, end = _num(session.get("first_pickup_wall")), _num(session.get("end_wall"))
    if endpoint_id is None or first is None or end is None:
        return []
    members = [
        j
        for j in by_endpoint.get(endpoint_id, [])
        if j.pickup_wall is not None and j.end_wall is not None and first - 1.0 <= j.pickup_wall and j.end_wall <= end + 1.0
    ]
    return sorted(members, key=lambda j: j.pickup_wall)


def _session_problem(session: Mapping[str, Any], members: Sequence[Job]) -> str | None:
    if not members:
        return "no logged jobs match the session"
    if any(j.kind != "generate" or j.failed or j.exec_s is None for j in members):
        return "session holds a no-op, failed or untimed job"
    if _str(session.get("unpriced_start")):
        return "the session's start cannot be priced (its first job is UNLABELLED)"
    usd, billed, start = _num(session.get("usd")), _num(session.get("billed_s")), _num(session.get("start_s"))
    if usd is None or not billed or start is None:
        return "session lacks usd, billed_s or start_s"
    return None


def _report_sessions(report: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    """reconcile.Report.sessions, the SessionCosts of both definitions, grouped by start_def.
    _report_dict already turned every tuple into a list."""
    out: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for session in report.get("sessions") or []:
        if isinstance(session, Mapping):
            out[_str(session.get("start_def")) or "reported"].append(session)
    return dict(out)


# --- C1 items of a v0.5 reconcile report ------------------------------------------------------
#
# ARCHITECTURE names every field C1 reports, and reconcile.Report.to_dict() writes them all, so
# they are indexed directly. c1_in_sample and c1_within_gpu (like c_fit) are null when reconcile
# was given constants, since nothing was fitted; values such as ols, passes or max_abs_error_frac
# may be null too. v0.5 adds the Report's confirmatory definition and its descriptive influence,
# revisions, price_scale and cold_pull_scores, each verdict's not_evaluable_reasons, and each
# endpoint's tolerance_s, runs_judged and settled_read [AD20]. The inner shapes of revisions,
# price_scale and cold_pull_scores are reconcile's and are reported as given; influence is rendered
# row by row [AD94], so its entries' fields are checked too. _c1_missing checks the fields before
# anything is read, so a report of another shape is named, never guessed at.

_C1_DEFS = ("a", "b")
_C1_REPORT_FIELDS = (
    "scope", "selected", "c", "c1", "endpoints", "notes", "c1_in_sample", "c1_within_gpu",
    "confirmatory", "influence", "revisions", "price_scale", "cold_pull_scores",
)
_C1_VERDICT_FIELDS = (
    "start_def", "basis", "evaluable", "not_evaluable_reasons", "passes", "judged_endpoints", "judged_within",
    "in_sample_endpoints", "endpoints_total", "endpoints_not_evaluable", "endpoints_evaluated", "endpoints_within",
    "max_abs_error_frac", "aggregate_pass", "by_arm", "crash_groups", "crash_sessions", "crash_billed_usd",
    "unpriced_groups", "unpriced_sessions", "unpriced_billed_usd", "crash_scores", "cross_fitted", "folds",
    "folds_with_fallback", "runs_evaluated", "runs_within", "median_residual_s", "max_abs_residual_s",
    "groups_total", "groups_single_session", "groups_evaluable", "ols",
)
_C1_BY_ARM_FIELDS = ("endpoints_total", "endpoints_evaluated", "in_sample", "judged", "judged_within", "groups_evaluable")
_C1_FOLD_FIELDS = ("endpoint_id", "arm", "c", "fit", "fallback", "fallback_from", "n_sessions", "gpu_types")
_C1_FIT_FIELDS = ("rows", "note")
_C1_CRASH_SCORE_FIELDS = ("endpoint_id", "arm", "bucket_starts", "predicted_usd", "billed_usd", "error_frac", "note")
_C1_ENDPOINT_FIELDS = ("start_def", "endpoint_id", "arm", "error_frac", "in_sample", "in_sample_kinds", "tolerance_s",
                       "runs_judged", "settled_read")
# [AD94] One entry of Report.influence: every endpoint in C1's scope, judged or not, and each C1
# verdict (reconcile.INFLUENCE_VERDICTS: (b), (a), the within-GPU check) without it.
_C1_INFLUENCE_FIELDS = ("endpoint", "judged", "verdicts")
_C1_INFLUENCE_VERDICT_FIELDS = ("without", "flips")
# The two descriptive verdicts beside (a) and (b): Report.c1_in_sample and Report.c1_within_gpu.
IN_SAMPLE_VERDICT, WITHIN_GPU_VERDICT = "b in-sample", "b within GPU type"


def _c1_missing(report: Mapping[str, Any]) -> list[str]:
    """Dotted paths of the v0.5 fields the C1 section reads that the report lacks (empty when none)."""
    missing = [name for name in _C1_REPORT_FIELDS if name not in report]
    c1 = report.get("c1") if isinstance(report.get("c1"), Mapping) else {}
    verdicts = [(f"c1.{start_def}", c1.get(start_def)) for start_def in _C1_DEFS]
    verdicts += [(name, report[name]) for name in ("c1_in_sample", "c1_within_gpu") if report.get(name) is not None]
    for path, verdict in verdicts:
        missing += _verdict_missing(verdict, path)
    missing += _absent_in_rows(report.get("endpoints"), _C1_ENDPOINT_FIELDS, "endpoints[]")
    missing += _influence_missing(report.get("influence"))
    return list(dict.fromkeys(missing))


def _influence_missing(rows: Any) -> list[str]:
    """[AD94] The fields the influence entries lack: endpoint, judged and verdicts, and under
    verdicts each of reconcile.INFLUENCE_VERDICTS with its without and flips. v0.5's first form (the
    (b) verdict of judged endpoints only: endpoint_id, passes_without, flips, ...) is named here."""
    missing = _absent_in_rows(rows, _C1_INFLUENCE_FIELDS, "influence[]")
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, Mapping) or "verdicts" not in row:
            continue  # named just above
        verdicts = row["verdicts"]
        if not isinstance(verdicts, Mapping):
            missing.append("influence[].verdicts (not a mapping)")
            continue
        for key in reconcile.INFLUENCE_VERDICTS:
            path = f"influence[].verdicts.{key}"
            if not isinstance(verdicts.get(key), Mapping):
                missing.append(path if key not in verdicts else f"{path} (not a mapping)")
            else:
                missing += _absent(verdicts[key], _C1_INFLUENCE_VERDICT_FIELDS, path)
    return missing


def _verdict_missing(verdict: Any, path: str) -> list[str]:
    """The fields one C1Verdict lacks, its by_arm rows, folds (and their fits) and crash scores included."""
    if not isinstance(verdict, Mapping):
        return [path]
    missing = _absent(verdict, _C1_VERDICT_FIELDS, path)
    by_arm = verdict.get("by_arm")
    if isinstance(by_arm, Mapping):
        missing += _absent_in_rows(list(by_arm.values()), _C1_BY_ARM_FIELDS, f"{path}.by_arm[]")
    elif by_arm is not None:
        missing.append(f"{path}.by_arm (not a mapping)")
    folds = verdict.get("folds")
    missing += _absent_in_rows(folds, _C1_FOLD_FIELDS, f"{path}.folds[]")
    fits = [fold["fit"] for fold in folds if isinstance(fold, Mapping) and "fit" in fold] if isinstance(folds, list) else None
    missing += _absent_in_rows(fits, _C1_FIT_FIELDS, f"{path}.folds[].fit")
    missing += _absent_in_rows(verdict.get("crash_scores"), _C1_CRASH_SCORE_FIELDS, f"{path}.crash_scores[]")
    return missing


def _absent(row: Mapping[str, Any], fields: Sequence[str], path: str) -> list[str]:
    return [f"{path}.{name}" for name in fields if name not in row]


def _absent_in_rows(rows: Any, fields: Sequence[str], path: str) -> list[str]:
    """The fields each row of a list lacks; a value that is not a list of mappings is named itself.
    None is a list that is missing altogether, which the owner's own field check names."""
    if rows is None:
        return []
    if not isinstance(rows, list):
        return [f"{path} (not a list)"]
    return [name for row in rows for name in (_absent(row, fields, path) if isinstance(row, Mapping) else [path])]


def _coverage_warnings(report: Mapping[str, Any], runs: Sequence[Run], jobs: Sequence[Job], known: Sequence[Run]) -> list[str]:
    """C1 and the other sections must describe the same runs (simulate's report step uses the same
    scope as `report`). A run with a timed job always makes a billing session, so the reconcile must
    hold its endpoint; and it should hold no endpoint of a run not given to the analysis."""
    covered = {e["endpoint_id"] for e in report["endpoints"]}
    timed = {j.run.run_id for j in jobs if j.pickup_wall is not None and j.end_wall is not None}
    missing = [r.run_id for r in sorted(runs, key=_run_order) if r.run_id in timed and not r.endpoint_ids & covered]
    extra = covered - {endpoint_id for r in known for endpoint_id in r.endpoint_ids}
    out = []
    if missing:
        out.append(f"C1: the reconcile report (scope {report['scope']}) holds no endpoint of {len(missing)} analysed "
                   f"run(s) ({', '.join(missing)}), so C1 and the other sections describe different runs")
    if extra:
        out.append(f"C1: the reconcile report (scope {report['scope']}) covers {len(extra)} endpoint(s) of runs not "
                   "analysed here, so C1 and the other sections describe different runs")
    return out


def _scope(scope: Any) -> dict[str, Any]:
    """Report.scope in plain words (PROTOCOL 7): 'all' is the confirmatory C1, the reconcile over every
    E2-E4 run; 'arm:<X>' is a single-arm preview, never the confirmatory C1 ('arm:E1' is a pilot preview)."""
    if scope == reconcile.SCOPE_ALL:
        return {"scope": scope, "confirmatory": True,
                "scope_note": "every E2-E4 run in the data directory: the confirmatory C1 (PROTOCOL 7)"}
    text = str(scope)
    arm = text[len(reconcile.SCOPE_ARM_PREFIX):] if text.startswith(reconcile.SCOPE_ARM_PREFIX) else ""
    if arm in PILOT_ONLY_ARMS:
        what = f"a pilot preview of {arm}"
    else:
        what = f"a single-arm preview of {arm}" if arm else f"scope {text!r}, which reconcile does not write"
    return {"scope": scope, "confirmatory": False,
            "scope_note": f"{what}, not the confirmatory C1, which is the reconcile over every E2-E4 run in the data "
                          "directory (PROTOCOL 7)"}


def _verdict_rows(report: Mapping[str, Any], verdicts: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per verdict: (a) and (b), then (b) in-sample and (b) within GPU type, which are
    descriptive only and absent when reconcile was given constants."""
    rows = [_verdict_row(start_def, verdict, descriptive=False, selected=report["selected"] == start_def)
            for start_def, verdict in verdicts.items()]
    for name, key in ((IN_SAMPLE_VERDICT, "c1_in_sample"), (WITHIN_GPU_VERDICT, "c1_within_gpu")):
        if report[key] is not None:
            rows.append(_verdict_row(name, report[key], descriptive=True, selected=False))
    return rows


def _verdict_row(name: str, verdict: Mapping[str, Any], *, descriptive: bool, selected: bool) -> dict[str, Any]:
    """What one verdict says: the decision (evaluable, passes, the judged endpoints, every reason it is
    not evaluable), the scores of every scored endpoint (descriptive: in-sample scores included), the
    bucket groups left out, and the per-run half (descriptive)."""
    reasons = [str(r) for r in verdict["not_evaluable_reasons"] or []]
    return {
        "name": name,
        "start_def": verdict["start_def"],
        "descriptive": descriptive,
        "selected": selected,
        "basis": verdict["basis"],
        "evaluable": verdict["evaluable"],
        "not_evaluable_reason": verdict.get("not_evaluable_reason", "; ".join(reasons) or None),
        "not_evaluable_reasons": reasons,
        "passes": verdict["passes"],
        "judged_endpoints": verdict["judged_endpoints"],
        "judged_within": verdict["judged_within"],
        "in_sample_endpoints": list(verdict["in_sample_endpoints"]),
        "endpoints_total": verdict["endpoints_total"],
        "endpoints_not_evaluable": verdict["endpoints_not_evaluable"],
        "endpoints_evaluated": verdict["endpoints_evaluated"],
        "endpoints_within": verdict["endpoints_within"],
        "max_abs_error_frac": verdict["max_abs_error_frac"],
        "aggregate_pass": verdict["aggregate_pass"],
        "by_arm": _judged_by_arm(verdict["by_arm"]),
        "crash": _left_out(verdict, "crash"),
        "unpriced": _left_out(verdict, "unpriced"),
        "runs_evaluated": verdict["runs_evaluated"],
        "runs_within": verdict["runs_within"],
        "median_residual_s": verdict["median_residual_s"],
        "max_abs_residual_s": verdict["max_abs_residual_s"],
        "ols": verdict["ols"],
        "cross_fitted": verdict["cross_fitted"],
        "folds_with_fallback": verdict["folds_with_fallback"],
    }


def _endpoint_rows(report: Mapping[str, Any], start_def: Any) -> list[dict[str, Any]]:
    """Each endpoint under the confirmatory definition: judged or in-sample, its error and tolerance
    (max(1% x billed, C1_RUN_FLOOR_S x worker runs in its judged groups) [M6]) and whether its run's
    bill is settled: C1 is not evaluable while one in scope is not [AD20]."""
    return [
        {"endpoint": e["endpoint_id"], "arm": e["arm"], "judged": e.get("judged"), "in_sample": e["in_sample"],
         "within": e.get("within"), "error_frac": e["error_frac"], "error_s": e.get("error_s"), "tolerance_s": e["tolerance_s"],
         "runs_judged": e["runs_judged"], "settled_read": e["settled_read"]}
        for e in report["endpoints"] if e["start_def"] == start_def
    ]


def _judged_by_arm(by_arm: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per arm, how a verdict split the endpoints: C1 is evaluable only when each of E2, E3 and E4
    that ran has at least reconcile.MIN_JUDGED_PER_ARM judged endpoints (PROTOCOL 7)."""
    return {
        str(arm): {
            "endpoints": row["endpoints_total"],
            "not_evaluable": row["endpoints_total"] - row["endpoints_evaluated"],
            "in_sample": row["in_sample"],
            "judged": row["judged"],
            "judged_within": row["judged_within"],
        }
        for arm, row in sorted(by_arm.items())
    }


def _left_out(verdict: Mapping[str, Any], kind: str) -> dict[str, Any]:
    """The bucket groups a verdict left out of C1 and of the fit for one reason (PROTOCOL 3.7):
    'crash' (a crash restart) or 'unpriced' (a session the model cannot price, an UNLABELLED start)."""
    return {"groups": verdict[f"{kind}_groups"], "sessions": verdict[f"{kind}_sessions"],
            "billed_usd": verdict[f"{kind}_billed_usd"]}


def _left_out_block(verdicts: Mapping[str, Mapping[str, Any]], kind: str) -> dict[str, Any]:
    """_left_out for each start definition; the top level repeats (b)'s, the cross-fitted one."""
    by_def = {start_def: _left_out(verdict, kind) for start_def, verdict in verdicts.items()}
    return {"available": True, "start_def": "b", **by_def["b"], "by_start_def": by_def}


def _crash_score_rows(verdicts: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """PROTOCOL 7: the crash-restart groups left out of C1 are also scored descriptively, billed
    against the prediction with the definition's constants ((b): the fold's)."""
    return [
        {"start_def": start_def, "endpoint": score["endpoint_id"], "arm": score["arm"],
         "bucket_starts": list(score["bucket_starts"]), "predicted_usd": score["predicted_usd"],
         "billed_usd": score["billed_usd"], "error_frac": score["error_frac"], "note": score["note"]}
        for start_def, verdict in verdicts.items()
        for score in verdict["crash_scores"]
    ]


def _in_sample_rows(report: Mapping[str, Any], verdict: Mapping[str, Any]) -> list[dict[str, Any]]:
    """(b)'s in-sample (marked) endpoints: scored but not judged, because their fold took a pooled
    constant for a start kind among their judged sessions (PROTOCOL 3.7). Each joins its endpoint
    total (the marked kinds, the descriptive error) and its fold (the sessions the fold's own fit
    rested on, and the pooled fit it fell back to)."""
    totals = {e["endpoint_id"]: e for e in report["endpoints"] if e["start_def"] == verdict["start_def"]}
    folds = {fold["endpoint_id"]: fold for fold in verdict["folds"]}
    rows = []
    for endpoint_id in verdict["in_sample_endpoints"]:
        total, fold = totals.get(endpoint_id, {}), folds.get(endpoint_id, {})
        rows.append({
            "endpoint": endpoint_id,
            "arm": total.get("arm"),
            "marked_kinds": list(total.get("in_sample_kinds") or ()),
            "fold_sessions": fold.get("n_sessions"),
            "fallback_from": fold.get("fallback_from"),
            "error_frac": total.get("error_frac"),
        })
    return rows


def _cross_fit_block(verdict: Mapping[str, Any]) -> dict[str, Any]:
    """C1 (b)'s per-fold constants: each endpoint is predicted with c fitted on the other endpoints;
    a constant resting on fewer than constants.FOLD_MIN_SESSIONS sessions of its start kind (or on
    sessions of fewer than FOLD_MIN_ENDPOINTS other endpoints) came from the pooled fit, and the fold
    is marked (PROTOCOL 3.7)."""
    folds = [_fold_row(fold) for fold in verdict["folds"]]
    return {
        "available": bool(verdict["cross_fitted"]),
        "reason": None if verdict["cross_fitted"] else f"(b) was not cross-fitted (basis: {verdict['basis']})",
        "min_sessions": constants.FOLD_MIN_SESSIONS,
        "min_endpoints": constants.FOLD_MIN_ENDPOINTS,
        "n_folds": len(folds),
        "n_folds_marked": verdict["folds_with_fallback"],
        "folds": folds,
    }


def _within_gpu_block(verdict: Mapping[str, Any] | None) -> dict[str, Any]:
    """PROTOCOL 7's descriptive check of the shared constant: (b) with each fold fitted only on
    endpoints of the same GPU type. Its numbers are the summary row named WITHIN_GPU_VERDICT."""
    if verdict is None:
        return {"available": False, "descriptive": True, "reason": "reconcile was given constants, so nothing was fitted"}
    folds = [_fold_row(fold) for fold in verdict["folds"]]
    return {"available": True, "descriptive": True, "name": WITHIN_GPU_VERDICT, "basis": verdict["basis"],
            "n_folds": len(folds), "n_folds_marked": verdict["folds_with_fallback"], "folds": folds}


def _fold_row(fold: Mapping[str, Any]) -> dict[str, Any]:
    """One fold: the held-out endpoint, the constants that predict it, the bucket groups and sessions
    its own fit rested on, and the start kinds it took from a pooled fit (fallback_from names which:
    'pooled', or 'pooled:<GPU type>' in the within-GPU check)."""
    fit = fold["fit"]
    return {
        "endpoint": fold["endpoint_id"],
        "arm": fold["arm"],
        "gpu_types": list(fold["gpu_types"]),
        "c_new_process_s": _r(_num(fold["c"][costmodel.NEW_PROCESS]), 4),
        "c_resumed_s": _r(_num(fold["c"][costmodel.RESUMED]), 4),
        "rows": fit["rows"],
        "n_sessions": dict(fold["n_sessions"]),
        "marked": bool(fold["fallback"]),
        "fallback": list(fold["fallback"]),
        "fallback_from": dict(fold["fallback_from"]),
        "note": fit["note"],
    }


def _influence_rows(influence: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """[AD94] Report.influence as reconcile builds it: one row per endpoint in C1's scope, judged or
    not, in reconcile's order (ENDPOINT_ORDER [AD95]), each {endpoint, judged, verdicts}, where
    verdicts holds (b), (a) and the within-GPU check (reconcile.INFLUENCE_VERDICTS), each {without:
    the value C1 reports for that verdict with the endpoint left out (passes True or False, None when
    not evaluable), flips: whether that differs from the verdict with every endpoint}. The endpoint
    id is scrubbed like every other (endpoint:<run id>, the same from a public export's pseudonym)."""
    return [{"endpoint": row["endpoint"], "judged": row["judged"],
             "verdicts": {key: {name: row["verdicts"][key][name] for name in _C1_INFLUENCE_VERDICT_FIELDS}
                          for key in reconcile.INFLUENCE_VERDICTS}}
            for row in influence]


def _per_run_block(verdicts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The per-run half of C1, descriptive: a worker run is recovered from bucket sums only where a
    bucket group holds exactly one session, so how many runs it could evaluate is what is reported."""
    rows = {
        start_def: {
            "runs_evaluable": verdict["runs_evaluated"],
            "runs_within": verdict["runs_within"],
            "groups_single_session": verdict["groups_single_session"],
            "groups_total": verdict["groups_total"],
            "by_arm": {str(arm): row["groups_evaluable"] for arm, row in sorted(verdict["by_arm"].items())},
        }
        for start_def, verdict in verdicts.items()
    }
    return {
        "descriptive": True,
        "basis": f"|billed - predicted| <= {reconcile.RUN_TOL_S:g} s per worker run, only where a bucket group holds "
        "exactly one worker run",
        "by_start_def": rows,
    }


# --- jobs no worker picked up -----------------------------------------------------------------

_CENSORED, _EXPIRED = "censored", "expired"


def _no_pickup_row(job: Job) -> dict[str, Any]:
    wait, bound = _no_pickup_wait(job)
    return {
        "arm": job.run.arm,
        "run_id": job.run.run_id,
        "model": job.run.model,
        "job_seq": job.job_seq,
        "episode": job.episode,
        "role": job.role,
        "outcome": _no_pickup_outcome(job),
        "wait_lower_bound_s": wait,
        "bound": bound,
        "modifiers": list(job.modifiers),
    }


def _no_pickup_outcome(job: Job) -> str:
    """How a job that no worker picked up ended: censored (the driver cancelled it after the
    capacity censor), expired (/status answered 404: the platform dropped it, as its TTL does), or
    the status it ended with otherwise (a stop that cancelled it, say)."""
    if job.censored:
        return _CENSORED
    if job.status_answers and job.status_answers[-1][1] == 404:
        return _EXPIRED
    return f"ended {job.status}" if job.status else "ended without a terminal status"


def _no_pickup_wait(job: Job) -> tuple[float | None, str]:
    """(lower bound on the wait, what it spans): submit to the cancel for a censored start, which the
    driver cancels while it is still queued; otherwise submit to the last /status answer that still
    showed the job, since it waited at least that long."""
    if job.censored and job.client_terminal_wall is not None:
        end, bound = job.client_terminal_wall, "submit to the cancel"
    else:
        answered = [t for t, http_status, status in job.status_answers if http_status == 200 and status]
        end, bound = (answered[-1] if answered else None), "submit to the last status answer"
    if end is None or job.submit_wall is None:
        return None, bound
    return _r(max(0.0, end - job.submit_wall)), bound


def _no_pickup_note(rows: Sequence[Mapping[str, Any]]) -> str:
    """PROTOCOL 7: they are the longest waits, as lower bounds. With no serving worker known, a poll
    proves capacity wait only when it lists no worker at all, so a start whose polls all listed none
    can still carry CAPACITY_WAIT; the note says so when one does."""
    if not rows:
        return "No job went without a pickup."
    modifier = labeller.CAPACITY_WAIT
    text = ("Starts never picked up are the longest waits. Their waits are lower bounds: submit to the cancel for a "
            "censored start, else submit to the last status answer. With no pickup there is no serving worker to "
            "observe, so ")
    flagged = sum(1 for r in rows if modifier in r["modifiers"])
    if not flagged:
        return text + f"they carry no modifier and the {modifier} counts above leave them out."
    text += f"a start carries {modifier} only when its polls listed no worker at all, which held for "
    if flagged == len(rows):
        return text + f"every one of them, so the {modifier} counts above include them."
    return text + (f"{flagged} of these {len(rows)}; the {modifier} counts above leave out the other "
                   f"{len(rows) - flagged} (no modifier).")


def _residency(jobs: Sequence[Job]) -> list[dict[str, Any]]:
    out = []
    for (model, gpu), members in sorted(_group(_first_jobs(jobs), _model_gpu).items()):
        points = []
        for job in members:
            residency = job.startup.get("residency") if job.startup else None
            load = startup_components(job, None).get("model_load_s")
            fraction = _num(residency.get("fraction")) if isinstance(residency, Mapping) else None
            if residency and residency.get("valid") is True and fraction is not None and load is not None:
                points.append([_r(fraction, 4), _r(load)])
        record: dict[str, Any] = {"model": model, "gpu": gpu, "n": len(points), "points": sorted(points)}
        # stats.ols reports R^2 = 1 for a constant y, so fit only when both axes vary.
        if len(points) >= 3 and len({p[0] for p in points}) >= 2 and len({p[1] for p in points}) >= 2:
            slope, intercept, r2 = stats.ols([p[0] for p in points], [p[1] for p in points])
            record["ols"] = {"slope_s_per_fraction": _r(slope), "intercept_s": _r(intercept), "r_squared": _r(r2, 4)}
        out.append(record)
    return out


def _modifier_summary(jobs: Sequence[Job], modifier: str, wait_kind: str) -> list[dict[str, Any]]:
    """Per arm and model: how many jobs carry the modifier, and the lower bounds of their waits."""
    out = []
    for (arm, model), members in sorted(_group(jobs, lambda j: (j.run.arm, j.run.model)).items()):
        hits = [j for j in members if modifier in j.modifiers]
        lowers = [v for v in (_num(_dig(j.evidence, ("waits", wait_kind, "lo"))) for j in hits) if v is not None]
        out.append(
            {
                "arm": arm,
                "model": model,
                "n_jobs": len(members),
                "n_with_modifier": len(hits),
                "median_lower_bound_s": _median(lowers),
                "max_lower_bound_s": _r(max(lowers)) if lowers else None,
            }
        )
    return out


def _listing(run: Run) -> dict[str, Any]:
    """How often the worker list showed more than the one worker the endpoint allows.

    Successful polls only, by the labeller's rule: http_status 200 and a workers list.
    """
    polls = [
        e
        for e in run.events
        if e.get("type") == "workers" and isinstance(e.get("workers"), list) and _int(e.get("http_status")) == 200
    ]
    sizes = [len(e["workers"]) for e in polls]
    ids = {w.get("id") for e in polls for w in e["workers"] if isinstance(w, Mapping) and w.get("id")}
    return {
        "run_id": run.run_id,
        "polls_ok": len(polls),
        "polls_with_more_than_one": sum(1 for s in sizes if s > 1),
        "max_listed": max(sizes, default=0),
        "distinct_workers": len(ids),
    }


def _clock_residuals(jobs: Sequence[Job]) -> list[dict[str, Any]]:
    out = []
    for run_id, members in sorted(_group(jobs, lambda j: j.run.run_id).items(), key=lambda item: _run_order(item[1][0].run)):
        values = [v for v in (_num(_dig(j.evidence, ("times", "clock_residual_s"))) for j in members) if v is not None]
        out.append(
            {
                "run_id": run_id,
                "n": len(values),
                "median_s": _median(values),
                "min_s": _r(min(values)) if values else None,
                "max_s": _r(max(values)) if values else None,
            }
        )
    return out


def _inputs(runs: Sequence[Run], jobs: Sequence[Job], report: Mapping[str, Any] | None, bills: _Bills,
            plan_pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """The analysed runs and the rules used. inputs.runs carries each run's start time and attempt
    and, for E2-E4, whether it counts toward MAX_ATTEMPTS [AD44, AD48], so delays between runs are
    visible. No file hash is listed: the public export rewrites the files, and it must reproduce
    numbers.json as a whole [P1]."""
    n_jobs = Counter(j.run.run_id for j in jobs)
    return {
        "runs": [
            {
                "run_id": run.run_id,
                "arm": run.arm,
                "model": run.model,
                "gpu": run.gpu,
                "flashboot": run.flashboot,
                "idle_timeout_s": run.idle_timeout_s,
                "start_wall": run.start_wall,
                "attempt": run.attempt,
                "counts_toward_limit": counts_toward_limit(run.run_id, run.stop) if run.arm in constants.CONFIRMATORY_ARMS else None,
                "n_events": len(run.events),
                "n_jobs": n_jobs.get(run.run_id, 0),
                "rates_source": run.rates_source,
                "output_schemas": dict(sorted(run.output_schemas.items())),
                "end_status": run.end_status,
                "stop_reasons": list(run.stop_reasons),
                "stop_detail": _str((run.stop or {}).get("detail")),
                "polls": _poll_counts(run.polls),
                "n_deviations": run.n_deviations,
            }
            for run in sorted(runs, key=lambda r: (r.start_wall is None, r.start_wall or 0.0, r.run_id))
        ],
        "plan_pairs": [list(pair) for pair in plan_pairs],
        "bills": _bills_provenance(bills, runs),
        "reconcile_report": report is not None,
        "job_schema": constants.JOB_SCHEMA,
        "labeller": {
            "tolerance_s": constants.IDLE_TOLERANCE_S,
            "capacity_wait_s": constants.CAPACITY_WAIT_S,
            "unexplained_delay_s": constants.UNEXPLAINED_DELAY_S,
            "cold_pull_initializing_s": constants.COLD_PULL_INITIALIZING_S,
            "cold_pull_min_polls": constants.COLD_PULL_MIN_POLLS,
            "max_poll_gap_s": constants.MAX_POLL_GAP_S,
        },
        "bootstrap": {"seed": BOOT_SEED},
    }


def _bills_provenance(bills: _Bills, runs: Sequence[Run]) -> dict[str, Any]:
    """How many bill reads of the analysed runs exist and when they were taken. Reads of other runs
    (E0's, which the public export leaves out) are not counted, so the export reproduces this."""
    if not bills.given:
        return {"given": False}
    reads = [read for run in runs for read in bills.for_run(run.run_id, run.endpoint_ids)]
    walls = [r.read_wall for r in reads if r.read_wall is not None]
    return {
        "given": True,
        "n_reads": len({r.name for r in reads}),
        "n_unreadable": bills.unreadable,
        "first_read_wall": min(walls) if walls else None,
        "last_read_wall": max(walls) if walls else None,
    }


# --- run-level parsing ---------------------------------------------------------------------


def _first(events: Sequence[Mapping[str, Any]], kind: str) -> Mapping[str, Any] | None:
    return next((e for e in events if e.get("type") == kind), None)


def _last(events: Sequence[Mapping[str, Any]], kind: str) -> Mapping[str, Any] | None:
    return next((e for e in reversed(events) if e.get("type") == kind), None)


def _start_order(rf: _RunFile) -> tuple[bool, float, str]:
    """run_start.t_wall order (runs without one last), then run id: 'first' in the documents."""
    return rf.start_wall is None, rf.start_wall or 0.0, rf.run_id


def _order_key(arm: str | None, model: str | None, start_wall: float | None, run_id: str) -> tuple[str, str, float, str]:
    """The ORDER RULE for one run's endpoint [AD95] (reconcile.ENDPOINT_ORDER): its arm, its model,
    its run_start wall time (none: last, as in reconcile), then the run id as the final tie-break.
    Every key but the last is one the public export keeps unchanged."""
    return arm or "", model or "", math.inf if start_wall is None else start_wall, run_id


def _file_order(rf: _RunFile) -> tuple[str, str, float, str]:
    return _order_key(rf.arm, rf.model, rf.start_wall, rf.run_id)


def _run_order(run: Run) -> tuple[str, str, float, str]:
    """_file_order of an analysed run: the same run_start fields, so runs keep the order of their files."""
    return _order_key(_str(run.run_start.get("arm")), _str(run.run_start.get("model")), run.start_wall, run.run_id)


def _worker_ordinals(polls: Sequence[_Poll]) -> dict[str, int]:
    """Each worker id's position in order of first appearance over the run's polls (rows in listing
    order): the tie-break of per-worker lists, which the public export's pseudonyms keep, unlike
    the ids' own sort order [AD95]."""
    order: dict[str, int] = {}
    for poll in polls:
        for row in poll.view.rows:
            rid = row.get("id")
            if isinstance(rid, str):
                order.setdefault(rid, len(order))
    return order


def _by_time_then_ordinal(entries: list[dict[str, Any]], time_key: str, polls: Sequence[_Poll]) -> list[dict[str, Any]]:
    """Per-worker entries of one run sorted by `time_key`, then the worker's first appearance in the
    polls, then the id only as the final tie-break [AD95]."""
    ordinal = _worker_ordinals(polls)
    return sorted(entries, key=lambda e: (e[time_key], ordinal.get(e["worker_id"], len(ordinal)), e["worker_id"]))


def _files_map(value: Any) -> dict[str, str] | None:
    if not isinstance(value, Mapping):
        return None
    return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, str)}


def _gpu_class(settings: Mapping[str, Any], verified: Mapping[str, Any], worker_gpu: Mapping[str, str]) -> str:
    for value in (settings.get("gpu"), verified.get("gpu")):
        if _str(value):
            return value.strip().upper()
    types = Counter(worker_gpu.values())
    if types:
        return types.most_common(1)[0][0].split()[-1].upper()
    return "unknown"


def _flashboot(value: Any) -> str | None:
    if value is True or (isinstance(value, str) and value.strip().upper() == "FLASHBOOT"):
        return "FLASHBOOT"
    if value is False or (isinstance(value, str) and value.strip().upper() == "OFF"):
        return "OFF"
    return None


def _model_from_outputs(events: Sequence[Mapping[str, Any]]) -> str | None:
    for event in events:
        if event.get("type") == "job_done":
            proc = (_mapping(event.get("output")) or {}).get("proc")
            if isinstance(proc, Mapping) and _str(proc.get("model_id")):
                return proc["model_id"]
    return None


def _endpoint_ids(events: Sequence[Mapping[str, Any]]) -> set[str]:
    kinds = ("endpoint_created", "endpoint_verified", "workers", "teardown", "endpoint_deleted")
    return {e["endpoint_id"] for e in events if e.get("type") in kinds and _str(e.get("endpoint_id"))}


def _output_schemas(events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many job outputs carry each schema string ('none' when an output names none)."""
    schemas: Counter[str] = Counter()
    for event in events:
        if event.get("type") == "job_done":
            output = _mapping(event.get("output"))
            if output is not None:
                schemas[_str(output.get("schema")) or "none"] += 1
    return dict(schemas)


def _flagged_episodes(events: Sequence[Mapping[str, Any]]) -> set[int]:
    """Episodes whose gap missed its tolerance, spanned a host sleep or a backward clock step (the
    gap event's within_tolerance, host_sleep_s and clock_step_s), or that a host_sleep or clock_step
    deviation names [S15] (PROTOCOL 5.4 and 6)."""
    flagged = set()
    for event in events:
        episode = _int(event.get("episode"))
        if episode is None:
            continue
        if event.get("type") == "gap":
            slept = _num(event.get("host_sleep_s")) or 0.0
            stepped = _num(event.get("clock_step_s")) or 0.0
            if event.get("within_tolerance") is False or slept > 0 or stepped > 0:
                flagged.add(episode)
        elif event.get("type") == "deviation" and event.get("kind") in ("host_sleep", "clock_step"):
            flagged.add(episode)
    return flagged


def _recorded_rates(run_id: str, start: Mapping[str, Any], warnings: list[str]) -> tuple[dict[str, float], str | None]:
    """The run's rates snapshot, run_start.rates ({gpuTypeId: usd_per_s}): the only source of rates.

    Entries that are not positive numbers are dropped with a warning, and a run_start.rates_sha256
    that differs from costmodel.rates_sha256 of the rates is reported. Without rates the run is
    still analysed; only its costs and the break-even say "rates not recorded".
    """
    raw = start.get("rates")
    if not isinstance(raw, Mapping) or not raw:
        warnings.append(f"{run_id}: {RATES_NOT_RECORDED} (no run_start.rates)")
        return {}, None
    rates: dict[str, float] = {}
    for name, value in raw.items():
        number = _num(value)
        if _str(name) and number is not None and number > 0:
            rates[name] = number
        else:
            warnings.append(f"{run_id}: run_start.rates entry {name!r} is not a positive per-second rate; dropped")
    if not rates:
        warnings.append(f"{run_id}: {RATES_NOT_RECORDED} (run_start.rates holds no usable rate)")
        return {}, None
    stored = _str(start.get("rates_sha256"))
    if stored is not None and len(rates) == len(raw) and stored != costmodel.rates_sha256(rates):
        warnings.append(f"{run_id}: run_start.rates_sha256 does not match costmodel.rates_sha256 of run_start.rates")
    return rates, "run_start.rates"


def _report_dict(report: Any) -> dict[str, Any] | None:
    """The reconcile report as plain JSON-shaped data, whatever form it arrived in.

    reconcile.Report offers to_dict(); a bare dataclass would keep its tuples through asdict(),
    so every form goes through _json_safe and sequences always come out as lists.
    """
    if report is None:
        return None
    if isinstance(report, (str, Path)):
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    elif callable(getattr(report, "to_dict", None)):
        report = report.to_dict()
    elif is_dataclass(report) and not isinstance(report, type):
        report = asdict(report)
    if not isinstance(report, Mapping):
        raise TypeError("reconcile_report must be a mapping, a dataclass, an object with to_dict(), or a JSON path")
    return _json_safe(report)


def _raw_id_labels(runs: Sequence[Run], report: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Every raw endpoint, worker and job id in the analysed runs' logs, mapped to a neutral label;
    plus any endpoint id the reconcile report names that no analysed run holds (its folds, in-sample
    endpoints and crash scores are copied into the C1 section), as endpoint:other-<n>."""
    return _id_labels([(run.run_id, run.events, run.endpoint_ids) for run in runs], report)


def _id_labels(items: Iterable[tuple[str, Sequence[Mapping[str, Any]], Iterable[str]]],
               report: Mapping[str, Any] | None = None) -> dict[str, str]:
    labels: dict[str, str] = {}
    workers: dict[str, str] = {}
    for run_id, events, endpoint_ids in items:
        for endpoint_id in endpoint_ids:
            labels[endpoint_id] = f"endpoint:{run_id}"
        for event in events:
            kind = event.get("type")
            if kind in ("submit", "job_done", "status") and _str(event.get("job_id")):
                labels[event["job_id"]] = f"job:{run_id}:{event.get('job_seq', '?')}"
            ids = [event.get("worker_id")]
            if kind == "workers" and isinstance(event.get("workers"), list):
                ids += [w.get("id") for w in event["workers"] if isinstance(w, Mapping)]
            for worker_id in ids:
                if _str(worker_id) and worker_id not in workers:
                    workers[worker_id] = f"worker:{len(workers) + 1}"
    labels.update(workers)
    others = sorted(_report_endpoint_ids(report or {}) - set(labels))
    for n, endpoint_id in enumerate(others, start=1):
        labels[endpoint_id] = f"endpoint:other-{n}"
    return {raw: label for raw, label in labels.items() if len(raw) >= 6}


def _report_endpoint_ids(value: Any, key: str = "") -> set[str]:
    """Raw endpoint ids a reconcile report names: strings (or lists of them) under the endpoint id
    fields sanitize also uses, and under C1Verdict.in_sample_endpoints."""
    out: set[str] = set()
    if isinstance(value, Mapping):
        for k, v in value.items():
            out |= _report_endpoint_ids(v, str(k))
    elif isinstance(value, list):
        for item in value:
            out |= _report_endpoint_ids(item, key)
    elif key in _REPORT_ID_FIELDS and isinstance(value, str) and _ID_TEXT.fullmatch(value):
        out.add(value)
    return out


def _scrub(value: Any, labels: Mapping[str, str]) -> Any:
    """Replace raw ids inside every key and string of the numbers."""
    if not labels:
        return value
    if isinstance(value, Mapping):
        return {_scrub(k, labels): _scrub(v, labels) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, labels) for v in value]
    if isinstance(value, str):
        for raw in sorted(labels, key=len, reverse=True):
            if raw in value:
                value = value.replace(raw, labels[raw])
        return value
    return value


# --- generic helpers -----------------------------------------------------------------------


def _group(items: Iterable[T], key: Callable[[T], Any]) -> dict[Any, list[T]]:
    out: dict[Any, list[T]] = defaultdict(list)
    for item in items:
        out[key(item)].append(item)
    return dict(out)


def _single(values: set[Any]) -> Any:
    values = {v for v in values if v is not None}
    if not values:
        return None
    return next(iter(values)) if len(values) == 1 else "mixed"


def _num(value: Any) -> float | None:
    """A finite number as a float, else None: workerstate.real_number's rule [AD148]."""
    return workerstate.real_number(value)


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return None
        return decoded if isinstance(decoded, Mapping) else None
    return None


def _dig(value: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _pair(values: Sequence[float], digits: int = 3) -> list[float | None]:
    return [_r(values[0], digits), _r(values[1], digits)]


def _median(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _r(stats.median(present)) if present else None


def _json_safe(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


# --- tables.md -----------------------------------------------------------------------------


def render_tables(numbers: Mapping[str, Any]) -> str:
    """Markdown tables for every item in numbers.json, in PROTOCOL 7 order. Every dict is read by
    name or in sorted order, so the same text renders from numbers.json written with sorted keys."""
    lines = ["# scale-to-zero-bench: numbers", ""]
    lines += ["Generated by `s2zbench.analysis` from raw events. Times in seconds; CIs are 95%. E0 (calibration) is "
              "left out; E1 (pilot) appears only in the Pilot section.", ""]
    sections = (_md_runs, _md_not_run, _md_reattempts, _md_labels, _md_warm, _md_startup, _md_regimes, _md_c2,
                _md_gap_backstop, _md_price, _md_cost, _md_c1, _md_capacity, _md_bill_components, _md_descriptive,
                _md_deviations, _md_code, _md_fingerprints, _md_exploratory, _md_pilot, _md_caveats)
    for section in sections:
        lines += section(numbers)
        lines.append("")
    warnings = numbers.get("warnings") or []
    lines += ["## Warnings", ""] + ([f"- {w}" for w in warnings] or ["None."])
    return "\n".join(lines).rstrip() + "\n"


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return out


def _f(value: Any, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _ci(pair: Sequence[Any] | None, digits: int = 2) -> str:
    return "n/a" if not pair or pair[0] is None else f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def _share(cell: Mapping[str, Any] | None) -> str:
    if not cell or cell.get("share") is None:
        return "n/a"
    lo, hi = cell["ci"]
    return f"{cell['k']}/{cell['n']} ({100 * cell['share']:.0f}%, {100 * lo:.0f}-{100 * hi:.0f}%)"


def _pct(fraction: Any) -> str:
    return "n/a" if fraction is None else f"{100 * fraction:.2f}%"


def _usd(value: Any) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _when(value: Any) -> str:
    """An epoch time as UTC to the second, or n/a."""
    return "n/a" if value is None else utc_iso(value)[:19] + "Z"


def _yes(value: Any) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def _reasons(counts: Mapping[str, int]) -> str:
    """'reason n, reason n': counts by reason, inline."""
    return ", ".join(f"{reason} {n}" for reason, n in sorted(counts.items()))


def _counts_text(polls: Mapping[str, int]) -> str:
    return (f"{polls['total']} ({polls['usable']} usable, {polls['status_unreliable']} status-unreliable, "
            f"{polls['failed']} failed)")


def _spread_text(spread: Mapping[str, Any] | None) -> str:
    if not spread:
        return "none measured"
    return f"median {spread['median_s']:.1f} s, max {spread['max_s']:.1f} s (n = {spread['n']})"


def _md_runs(numbers: Mapping[str, Any]) -> list[str]:
    runs = numbers["inputs"]["runs"]

    def status(r: Mapping[str, Any]) -> str:
        reasons = f" ({', '.join(r['stop_reasons'])})" if r["stop_reasons"] else ""
        return f"{r['end_status'] or 'no run_end'}{reasons}"

    rows = [[r["run_id"], r["arm"], r["model"], r["gpu"], r["flashboot"] or "n/a", _f(r["idle_timeout_s"], 0), r["n_jobs"], status(r),
             _na(r["attempt"]), _when(r["start_wall"]), _yes(r["counts_toward_limit"]), _counts_text(r["polls"]), r["n_deviations"]]
            for r in runs]
    headers = ["run", "arm", "model", "GPU", "FlashBoot", "idle timeout (s)", "jobs", "status", "attempt", "started (UTC)",
               "counts toward the attempt limit", "worker polls", "deviations"]
    return ["## Runs", ""] + (_table(headers, rows) if rows else ["No E2-E4 run (E1 runs are in the Pilot section)."])


def _md_not_run(numbers: Mapping[str, Any]) -> list[str]:
    """[M6] Pairs of the plan without a run_start."""
    out = ["## Not run (PROTOCOL 7)", ""]
    if not numbers["inputs"]["plan_pairs"]:
        return out + ["No plan pairs were given, so nothing can be listed as not run."]
    rows = numbers["not_run"]
    if not rows:
        return out + ["Every arm and model of the plan (E0 aside) has a run_start."]
    return out + ["Arms and models of the plan with no run_start (preflight or an earlier gate refused them, or they "
                  "never started):", ""] + _table(["arm", "model"], [[r["arm"], r["model"]] for r in rows])


def _md_reattempts(numbers: Mapping[str, Any]) -> list[str]:
    """[AD48, AD67] The re-attempts owed and not made, next to the owner's cannot-run statements."""
    out = ["## Re-attempts not made and cannot-run statements (PROTOCOL 5.9)", ""]
    rows = numbers["reattempts_not_made"]
    if rows:
        out += ["E2-E4 arms and models whose only counted attempt stopped for a listed cause and that have no later "
                "counted attempt: the re-attempt did not fit the caps, or DEVIATIONS.md records why it was not made:", ""]
        out += _table(["arm", "model", "run", "attempt", "started (UTC)", "stop reason", "stop detail"],
                      [[r["arm"], r["model"], r["run_id"], _na(r["attempt"]), _when(r["start_wall"]), r["stop_reason"],
                        r["stop_detail"] or ""] for r in rows])
    else:
        out += ["Re-attempts not made: none."]
    statements = numbers["cannot_run"]
    out += [""]
    if statements:
        out += ["The owner's `plan --cannot-run` statements (unverified by the harness; DEVIATIONS.md records each):", ""]
        out += _table(["run whose plan carried it", "arm", "model that could not run", "reason"],
                      [[s["run_id"], s["arm"], s["model"], s["reason"] or ""] for s in statements])
    else:
        out += ["Cannot-run statements: none."]
    return out


def _md_labels(numbers: Mapping[str, Any]) -> list[str]:
    labels = numbers["labels"]
    headers = ["run", "jobs", *labeller.LABELS, *labeller.MODIFIERS]

    def cells(record: Mapping[str, Any]) -> list[Any]:
        # Index by name: numbers.json is written with sorted keys, so dict order is not label order.
        return [record["counts"][k] for k in labeller.LABELS] + [record["modifiers"][k] for k in labeller.MODIFIERS]

    rows = [[r["run_id"], r["n_jobs"], *cells(r)] for r in labels["per_run"]]
    rows.append(["**all**", labels["total"]["n_jobs"], *cells(labels["total"])])
    out = ["## Start-regime labels (PROTOCOL 3.6)", ""] + _table(headers, rows)
    out += _md_unlabelled(labels["unlabelled_by_arm"])
    types = "; ".join(f"{kind}: {n}" for kind, n in sorted(labels["failure_types"].items()))
    detail = f" ({types})." if types else "."
    out += ["", f"Failed jobs (status not COMPLETED, or a failure in the output): {labels['failed_jobs']}{detail} "
            f"Censored starts (cancelled after the capacity censor): {labels['censored_jobs']}."]
    return out


def _md_unlabelled(by_arm: Mapping[str, Mapping[str, int]]) -> list[str]:
    """UNLABELLED jobs by reason (rows) and arm (columns)."""
    if not by_arm:
        return ["", "UNLABELLED jobs: none."]
    arms = sorted(by_arm)
    reasons = sorted({reason for counts in by_arm.values() for reason in counts})
    rows = [[reason, *(by_arm[arm].get(reason, 0) for arm in arms), sum(by_arm[arm].get(reason, 0) for arm in arms)]
            for reason in reasons]
    out = ["", "UNLABELLED jobs by reason and arm:"]
    if constants.SCALE_DOWN_UNOBSERVED in reasons:
        out[-1] = (f"UNLABELLED jobs by reason and arm ({constants.SCALE_DOWN_UNOBSERVED}: a same-process start after a "
                   "long gap whose worker polls showed neither that the worker kept running nor that it scaled down):")
    return out + [""] + _table(["reason", *arms, "all"], rows)


def _md_warm(numbers: Mapping[str, Any]) -> list[str]:
    return ["## Warm handler time (RQ2)", ""] + _warm_table(numbers["warm"])


def _warm_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    table = [[r["model"], r["gpu"], r["n"], _f(r["median_s"], 3), _ci(r["iqr_s"], 3), _f(r["exec_median_s"], 3)] for r in rows]
    return _table(["model", "GPU", "n", "median", "IQR", "executionTime median"], table) if table else ["No warm samples."]


def _md_startup(numbers: Mapping[str, Any]) -> list[str]:
    out = ["## Start-up components (RQ3): medians, bootstrap CIs over jobs and over clusters", ""]
    for group in numbers["startup"]:
        failed = f"; {group['n_failed_excluded']} failed first jobs left out" if group.get("n_failed_excluded") else ""
        if group.get("n_restored_excluded"):  # [AD155]
            failed += f"; {group['n_restored_excluded']} restored or cloned first job(s) left out"
        out += [f"### {group['model']} on {group['gpu']} ({group['n_starts']} starts{failed})", ""]
        rows = [[c["name"], c["n"], c["n_clusters"], _f(c["median_s"]), _ci(c["ci_s"]), _ci(c["cluster_ci_s"])] for c in group["components"]]
        out += _table(["component", "n", "clusters", "median", "CI (jobs)", "CI (clusters)"], rows) + [""]
    if not numbers["startup"]:
        out.append("No first jobs of new processes.")
    return out


def _md_regimes(numbers: Mapping[str, Any]) -> list[str]:
    regimes = numbers["regimes"]
    shown = [label for label in labeller.LABELS if label != labeller.UNLABELLED and any(r["counts"][label] for r in regimes["pooled"])]
    headers = ["arm", "FlashBoot", "GPU", "gap (s)", "starts", *shown, labeller.UNLABELLED, *labeller.MODIFIERS]
    rows = [
        [r["arm"], r["flashboot"] or "n/a", r["gpu"] or "n/a", _f(r["gap_s"], 0), r["n_starts"], *(_share(r["shares"][label]) for label in shown),
         r["n_unlabelled"], *(r["modifiers"][m] for m in labeller.MODIFIERS)]
        for r in regimes["pooled"]
    ]
    out = ["## Start regimes by gap (RQ4), Wilson 95% CIs", "", f"Basis: {regimes['basis']}.", ""] + _table(headers, rows)
    out += ["", f"Starts excluded: {regimes['excluded_first_start_after_create']} first starts (below), "
            f"{regimes['excluded_flagged_episodes']} in flagged episodes, {regimes['excluded_gap_backstop']} flagged by the "
            f"gap backstop, {regimes['excluded_no_gap']} without a gap."]
    first = regimes["first_start_after_create"]["pooled"]
    cells = [(f"{r['arm']} at {_f(r['gap_s'], 0)} s", r["unlabelled_reasons"]) for r in regimes["pooled"]]
    cells += [(f"{r['arm']} first start after create", r["unlabelled_reasons"]) for r in first]
    shown = "; ".join(f"{where}: {_reasons(reasons)}" for where, reasons in cells if reasons)
    if shown:
        out += ["", f"UNLABELLED starts by reason: {shown}."]
    if first:
        labels = [label for label in labeller.LABELS if label != labeller.UNLABELLED and any(r["counts"][label] for r in first)]
        rows = [
            [r["arm"], r["flashboot"] or "n/a", r["gpu"] or "n/a", r["n_starts"], *(r["counts"][label] for label in labels), r["n_unlabelled"]]
            for r in first
        ]
        out += ["", "Each endpoint's first start (episode 0, or no earlier picked-up job):", ""]
        out += _table(["arm", "FlashBoot", "GPU", "starts", *labels, labeller.UNLABELLED], rows)
    return out


def _md_c2(numbers: Mapping[str, Any]) -> list[str]:
    c2 = numbers["C2"]
    out = ["## C2: FlashBoot and existing-process starts at the 60 s gap", ""]
    # Index by name: numbers.json is written with sorted keys, so dict order is not arm order.
    excluded = "; ".join(_c2_excluded_text(arm, c2["excluded"][arm]) for arm in (c2["arm_on"], c2["arm_off"]))
    cells = "; ".join(
        f"{k['arm']} at {_f(k['gap_s'], 0)} s: {k['n_kept_alive']} of {k['n_starts']} starts" for k in c2.get("kept_alive") or []
    )
    kept = [f"{labeller.KEPT_ALIVE} starts by arm and gap (the worker never scaled down: neither a resume nor a fresh "
            f"start, so outside C2; a platform finding): {cells or 'none'}."]
    rows = [[c2["rows"][0], *c2["table"][0], _share(c2["share_on"]), _share(c2["resumed_only"]["on"])],
            [c2["rows"][1], *c2["table"][1], _share(c2["share_off"]), _share(c2["resumed_only"]["off"])]]
    out += _table(["arm", *c2["columns"], "share (Wilson CI)", "RESUMED only (descriptive)"], rows) + [""]
    if c2["evaluable"]:
        out += [f"{c2['test']}: p = {c2['p_value']:.4f} at alpha = {c2['alpha']}: **{c2['verdict']}**."]
    else:
        out += [f"Not evaluable: {c2['reason']}."]
    out += ["", f"Excluded starts: {excluded}.", ""] + kept + [""]
    rows = [[m["model"], _share(m["on"]["existing"]), _share(m["off"]["existing"]), _share(m["on"]["resumed"]),
             _share(m["off"]["resumed"])] for m in c2["per_model"]]
    if rows:
        out += ["Per model (descriptive):", ""] + _table(
            ["model", f"{c2['arm_on']} existing", f"{c2['arm_off']} existing", f"{c2['arm_on']} RESUMED",
             f"{c2['arm_off']} RESUMED"], rows) + [""]
    rows = [[e["run_id"], e["arm"], e["model"], e["n"], e["existing"], e["resumed"]] for e in c2["per_endpoint"]]
    if rows:
        out += ["Per endpoint (descriptive):", ""] + _table(["run", "arm", "model", "analysable starts", "existing process",
                                                              "RESUMED"], rows) + [""]
    perm = c2["permutation"]
    if perm["available"]:
        how = "exact" if perm["exact"] else f"{perm['evaluated']} seeded draws (seed {perm['seed']})"
        out += [f"Permutation test over endpoints (descriptive; {perm['basis']}): observed difference "
                f"{perm['observed_difference']:.4f}, p = {perm['p_value']:.4f} over {perm['assignments']} assignments ({how})."]
    else:
        out += [f"Permutation test over endpoints: not available ({perm['reason']})."]
    return out


def _c2_excluded_text(arm: str, excluded: Mapping[str, Any]) -> str:
    unlabelled = f"{excluded['unlabelled']} {labeller.UNLABELLED}"
    if excluded["unlabelled"]:
        unlabelled += f" ({_reasons(excluded['unlabelled_reasons'])})"
    return (f"{arm}: {excluded['first_start_after_create']} first starts, {excluded['flagged_episodes']} in flagged "
            f"episodes, {excluded['gap_backstop']} flagged by the gap backstop, {excluded['kept_alive']} "
            f"{labeller.KEPT_ALIVE}, {unlabelled}")


def _md_gap_backstop(numbers: Mapping[str, Any]) -> list[str]:
    gap = numbers["gap_backstop"]
    out = ["## Gap backstop (PROTOCOL 7)", "", f"Basis: {gap['basis']}.", "",
           f"Starts: {gap['n_starts']}; first starts: {gap['first_starts']} ({gap['first_starts_no_earlier_pickup']} with no "
           f"earlier picked-up job after episode 0); idle gaps checked: {gap['checked']}; not computable: {gap['unknown']}; "
           f"flagged: {len(gap['flagged'])}."]
    if gap["flagged"]:
        rows = [[f["run_id"], _na(f["job_seq"]), _na(f["episode"]), _f(f["target_s"], 0), _f(f["idle_gap_s"], 3),
                 _f(f["deviation_s"], 3)] for f in gap["flagged"]]
        out += ["", "Starts flagged by the gap backstop:", ""] + _table(["run", "job", "episode", "target (s)", "idle gap (s)",
                                                                         "off by (s)"], rows)
    episodes = "; ".join(f"{e['run_id']}: {', '.join(str(n) for n in e['episodes'])}" for e in gap["flagged_episodes"])
    out += ["", f"Episodes flagged by gap events, host sleep or clock steps: {episodes or 'none'}."]
    return out


def _md_price(numbers: Mapping[str, Any]) -> list[str]:
    price = numbers["price_performance"]
    be = price["break_even"]
    out = ["## Price-performance (RQ5): paired L40S/A40 warm time", ""]
    ratio = "not available" if be["break_even"] is None else f"{be['break_even']:.3f}"
    out += [f"Break-even price ratio {be['alt_gpu']}/{be['base_gpu']}: {ratio} ({be['source']}).", ""]
    rows = [
        [m["model"], m["n_pairs"], f"{_f(m.get('time_ratio_alt_over_base'), 3)} {_ci(m.get('time_ratio_ci'), 3)}",
         f"{_f(m.get('speedup_base_over_alt'), 3)} {_ci(m.get('speedup_ci'), 3)}", _f(m.get("cost_ratio_alt_over_base"), 3), m["verdict"]]
        for m in price["models"]
    ]
    return out + _table(["model", "pairs", "time ratio L40S/A40", "speedup A40/L40S", "cost ratio L40S/A40", "verdict"], rows)


def _md_cost(numbers: Mapping[str, Any]) -> list[str]:
    cost = numbers["cost_per_image"]
    out = ["## Cost per image (RQ6)", "", f"Warm marginal cost: {cost['warm_marginal_basis']}.", ""]
    rows = [[m["model"], m["gpu"], m["gpu_type"] or "n/a", _f(m["usd_per_s"], 6) if m["usd_per_s"] is not None else m["rate_note"],
             _f(m["exec_median_s"], 3), _f(m["usd_per_image"], 5)] for m in cost["warm_marginal"]]
    out += _table(["model", "GPU", "GPU type", "USD/s", "executionTime median", "USD per image"], rows) + [""]
    burst = cost["by_burst"]
    if not burst["available"]:
        return out + [f"By burst size and regime: not available ({burst['reason']})."]
    out += [f"By burst size and regime: {burst['basis']}.", ""]
    rows = [[r["start_def"], r["model"], r["gpu"], r["regime"], r["burst"], r["n_sessions"], _f(r["median_usd_per_image"], 5)] for r in burst["rows"]]
    out += _table(["start def", "model", "GPU", "regime", "burst", "sessions", "median USD per image"], rows)
    if burst["skipped_sessions"]:
        out += ["", "Skipped sessions: " + "; ".join(f"{k}: {v}" for k, v in sorted(burst["skipped_sessions"].items())) + "."]
    return out


def _md_c1(numbers: Mapping[str, Any]) -> list[str]:
    c1 = numbers["C1"]
    out = ["## C1: billing (from the reconcile report)", ""]
    if not c1["available"]:
        return out + [f"Not available: {c1['reason']}."]
    out += [_md_c1_scope(c1), "", f"Confirmatory definition: ({c1['confirmatory_definition']}); the other is descriptive.", ""]
    out += _md_c1_verdicts(c1)
    parts = (_md_c1_arms, _md_c1_endpoints, _md_c1_in_sample, _md_c1_left_out, _md_c1_crash_scores, _md_c1_cross_fit,
             _md_c1_within_gpu, _md_c1_per_run, _md_c1_descriptive)
    for part in parts:
        out += [""] + part(c1)
    if c1["notes"]:
        out += ["", "Notes from the reconcile report:", ""] + [f"- {note}" for note in c1["notes"]]
    return out


def _md_c1_scope(c1: Mapping[str, Any]) -> str:
    """The scope comes first, in plain words: a single-arm preview must never read as the confirmatory C1."""
    if c1["confirmatory"]:
        return f"Scope: `{c1['scope']}`, {c1['scope_note']}."
    return f"Scope: `{c1['scope']}`. **This reconcile is {c1['scope_note']}.**"


def _md_c1_verdicts(c1: Mapping[str, Any]) -> list[str]:
    """(a) and (b), then the descriptive verdicts. The scores of every scored endpoint (in-sample ones
    included) and the per-run half are descriptive (PROTOCOL 7)."""
    rows = []
    for r in c1["summary"]:
        ols = r["ols"] or {}
        rows.append([
            r["name"] + (" (selected)" if r["selected"] else ""), r["basis"] or "n/a", _c1_outcome(r),
            f"{r['judged_within']}/{r['judged_endpoints']}", f"{r['endpoints_within']}/{r['endpoints_evaluated']}",
            _pct(r["max_abs_error_frac"]), f"{r['runs_within']}/{r['runs_evaluated']}", _f(r["median_residual_s"]),
            _f(r["max_abs_residual_s"]), f"{_f(ols.get('slope'), 3)} {_ci(ols.get('slope_ci'), 3)}",
            f"{_f(ols.get('intercept'))} {_ci(ols.get('intercept_ci'))}",
        ])
    headers = ["verdict", "basis", "C1", "judged endpoints within tol", "scored endpoints within tol (descriptive)",
               "max abs error (scored)", "runs within tol (descriptive)", "median residual (s)", "max abs residual (s)",
               "OLS slope", "OLS intercept"]
    out = _table(headers, rows)
    reasons = [f"{r['name']}: {'; '.join(r['not_evaluable_reasons']) or r['not_evaluable_reason'] or 'no reason given'}"
               for r in c1["summary"] if not r["evaluable"]]
    if reasons:
        out += ["", "Not evaluable: " + "; ".join(reasons) + "."]
    return out


def _c1_outcome(row: Mapping[str, Any]) -> str:
    """passes or fails; 'not evaluable' where passes is None. A descriptive verdict says it is one."""
    word = "not evaluable" if not row["evaluable"] or row["passes"] is None else ("passes" if row["passes"] else "fails")
    return f"{word} (descriptive)" if row["descriptive"] else word


def _md_c1_arms(c1: Mapping[str, Any]) -> list[str]:
    rows = [[r["name"], arm, a["endpoints"], a["not_evaluable"], a["in_sample"], a["judged"], a["judged_within"]]
            for r in c1["summary"] for arm, a in sorted(r["by_arm"].items())]
    out = [f"Endpoints per arm. C1 is evaluable only with at least {reconcile.MIN_JUDGED_PER_ARM} judged endpoints in "
           f"each of {', '.join(constants.CONFIRMATORY_ARMS)} that ran; an in-sample endpoint is scored but not judged:", ""]
    return out + _table(["verdict", "arm", "endpoints", "not evaluable", "in-sample", "judged", "judged within tol"], rows)


def _md_c1_endpoints(c1: Mapping[str, Any]) -> list[str]:
    rows = [[e["endpoint"], e["arm"] or "n/a", _yes(e["judged"]), _yes(e["in_sample"]), _yes(e["within"]), _pct(e["error_frac"]),
             _f(e["error_s"]), _f(e["tolerance_s"]), _na(e["runs_judged"]), _yes(e["settled_read"])] for e in c1["endpoints"]]
    if not rows:
        return [f"Endpoints under definition ({c1['confirmatory_definition']}): none."]
    out = [f"Endpoints under definition ({c1['confirmatory_definition']}); C1 is not evaluable while an endpoint in scope "
           "belongs to a run whose bill is not settled:", ""]
    return out + _table(["endpoint", "arm", "judged", "in-sample", "within tol", "error", "error (s)", "tolerance (s)",
                         "worker runs judged", "bill settled"], rows)


def _md_c1_in_sample(c1: Mapping[str, Any]) -> list[str]:
    rows = c1["in_sample_endpoints"]
    if not rows:
        return ["In-sample (marked) endpoints of (b): none."]
    out = ["In-sample (marked) endpoints of (b): scored but not judged, because their fold's constant for a start kind "
           f"among their judged sessions rests on fewer than {constants.FOLD_MIN_SESSIONS} sessions of that kind (or on "
           f"sessions of fewer than {constants.FOLD_MIN_ENDPOINTS} other endpoints) and came from the pooled fit, which "
           "holds their own bills (PROTOCOL 3.7):", ""]
    table = [[r["endpoint"], r["arm"] or "n/a", ", ".join(r["marked_kinds"]) or "n/a", _sessions(r["fold_sessions"]),
              _fallbacks(r["fallback_from"]), _pct(r["error_frac"])] for r in rows]
    headers = ["endpoint", "arm", "marked start kinds", "fold sessions new/resumed", "constant from", "error (descriptive)"]
    return out + _table(headers, table)


def _md_c1_left_out(c1: Mapping[str, Any]) -> list[str]:
    crash, unpriced = c1["crash_restart"]["by_start_def"], c1["unpriced"]["by_start_def"]
    rows = [[d, crash[d]["groups"], crash[d]["sessions"], _usd(crash[d]["billed_usd"]), unpriced[d]["groups"],
             unpriced[d]["sessions"], _usd(unpriced[d]["billed_usd"])] for d in sorted(crash)]
    out = ["Bucket groups not judged, left out of both halves of C1 and of the fit (PROTOCOL 3.7): those holding a crash "
           "restart, and those holding a session the model cannot price (an UNLABELLED start, say):", ""]
    headers = ["start def", "crash-restart groups", "sessions", "billed USD", "unpriced groups", "sessions", "billed USD"]
    return out + _table(headers, rows)


def _md_c1_crash_scores(c1: Mapping[str, Any]) -> list[str]:
    rows = c1["crash_scores"]
    if not rows:
        return ["Crash-restart groups scored descriptively: none."]
    out = ["Crash-restart groups scored descriptively (billed against the prediction with the definition's constants; "
           "the crash restart's own short runs are billed but never predicted):", ""]
    table = [[r["start_def"], r["endpoint"], r["arm"] or "n/a", _buckets(r["bucket_starts"]), _usd(r["predicted_usd"]),
              _usd(r["billed_usd"]), _pct(r["error_frac"]), r["note"] or ""] for r in rows]
    return out + _table(["start def", "endpoint", "arm", "hour buckets", "predicted USD", "billed USD", "error", "note"], table)


def _md_c1_cross_fit(c1: Mapping[str, Any]) -> list[str]:
    cross = c1["cross_fit"]
    if not cross["available"]:
        return [f"Cross-fitting: not available ({cross['reason']})."]
    out = ["Definition (b) is cross-fitted: each endpoint is scored with constants fitted on all the other endpoints "
           f"(leave one endpoint out). A constant resting on fewer than {cross['min_sessions']} sessions of its start "
           f"kind, or on sessions of fewer than {cross['min_endpoints']} other endpoints, takes the pooled fit's value "
           "and marks the fold (PROTOCOL 3.7).", ""]
    out += [f"Per-fold constants ({cross['n_folds']} folds, {cross['n_folds_marked']} marked):", ""]
    return out + _md_folds(cross["folds"])


def _md_c1_within_gpu(c1: Mapping[str, Any]) -> list[str]:
    within = c1["within_gpu"]
    if not within["available"]:
        return [f"Within-GPU check (descriptive): not available ({within['reason']})."]
    out = ["Within-GPU check, descriptive only (PROTOCOL 7): (b) with each fold fitted only on endpoints of the same GPU "
           f"type, a check of the shared constant; its scores are the verdict row '{within['name']}'. Per-fold constants "
           f"({within['n_folds']} folds, {within['n_folds_marked']} marked):", ""]
    return out + _md_folds(within["folds"])


def _md_folds(folds: Sequence[Mapping[str, Any]]) -> list[str]:
    rows = [[f["endpoint"] or "n/a", f["arm"] or "n/a", ", ".join(f["gpu_types"]) or "n/a", _f(f["c_new_process_s"], 3),
             _f(f["c_resumed_s"], 3), _na(f["rows"]), _sessions(f["n_sessions"]), _marks(f), f["note"] or ""]
            for f in folds]
    headers = ["held-out endpoint", "arm", "GPU types", "c new process (s)", "c resumed (s)", "groups fitted",
               "sessions new/resumed", "marked", "note"]
    return _table(headers, rows)


def _md_c1_per_run(c1: Mapping[str, Any]) -> list[str]:
    per_run = c1["per_run"]
    rows = [
        [start_def, _na(r["runs_evaluable"]), _na(r["runs_within"]), _na(r["groups_single_session"]), _na(r["groups_total"]),
         "; ".join(f"{arm}: {n}" for arm, n in sorted(r["by_arm"].items())) or "n/a"]
        for start_def, r in sorted(per_run["by_start_def"].items())
    ]
    out = [f"Per-run check, descriptive only ({per_run['basis']}):", ""]
    return out + _table(["start def", "evaluable runs", "within tol", "groups holding one session", "groups",
                         "evaluable by arm"], rows)


# The columns tables.md shows first for reconcile's descriptive additions; other shapes render whole.
# Influence has a table of its own (_md_c1_influence [AD94]).
_C1_DESCRIPTIVE = (
    ("Revisions of the 2 h read by the 24 h read", "revisions",
     ("endpoint_id", "arm", "preview_read_wall", "settled_read_wall", "revised", "buckets_changed", "note")),
    ("Fitted price scale (billed gpuAmount against catalog rate x modelled seconds; reported, not corrected)", "price_scale", ()),
    ("COLD_PULL groups scored with the pull billed", "cold_pull_scores",
     ("endpoint_id", "arm", "pull_s", "billed_usd", "predicted_usd", "predicted_pull_usd", "error_frac", "error_frac_pull",
      "c_new_s", "c_new_pull_s", "note")),
)
# The influence table's name for each verdict of reconcile.INFLUENCE_VERDICTS [AD94].
_INFLUENCE_TITLES = {"b": "(b)", "a": "(a)", "within_gpu": "within-GPU check"}


def _md_c1_descriptive(c1: Mapping[str, Any]) -> list[str]:
    """The reconcile's descriptive additions, as reconcile states them (PROTOCOL 7, reported with C1)."""
    out = ["Reported with C1, descriptively (as the reconcile report states them):", ""] + _md_c1_influence(c1)
    for title, key, columns in _C1_DESCRIPTIVE:
        out += ["", f"{title}:", ""] + _md_value(c1[key], columns)
    return out


def _md_c1_influence(c1: Mapping[str, Any]) -> list[str]:
    """[AD94] One row per endpoint in C1's scope, judged or not, in numbers.json's order: whether (b)
    judges it, and for (b), (a) and the within-GPU check the verdict without it (passes, fails, or
    not evaluable) and whether that flips the verdict with every endpoint. Without a fit (reconcile
    given constants) the within-GPU check does not exist, and says so."""
    rows = c1["influence"]
    intro = ("Leave-one-endpoint-out influence on every C1 verdict: each endpoint in C1's scope, judged or not, is left "
             "out of every fold and of the judged set and the folds are refitted; each verdict without it, and whether "
             "that flips the verdict with every endpoint")
    if not rows:
        return [f"{intro}: none."]
    fitted = bool(c1["within_gpu"]["available"])
    keys = [key for key in reconcile.INFLUENCE_VERDICTS if fitted or key != "within_gpu"]
    parts = [f"{'the ' if key == 'within_gpu' else ''}{_INFLUENCE_TITLES[key]} for "
             f"{sum(1 for r in rows if r['verdicts'][key]['flips'])} of {len(rows)}" for key in keys]
    counts = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    unfitted = "" if fitted else "; the within-GPU check was not computed (reconcile was given constants, so nothing was fitted)"
    arms = {e["endpoint"]: e["arm"] for e in c1["endpoints"]}
    table = []
    for r in rows:
        cells = [r["endpoint"], arms.get(r["endpoint"]) or "n/a", _yes(r["judged"])]
        for key in reconcile.INFLUENCE_VERDICTS:
            verdict = r["verdicts"][key]
            cells += [_passes_word(verdict["without"]), _yes(verdict["flips"])] if key in keys else ["n/a (no fit)", "n/a"]
        table.append(cells)
    headers = ["endpoint", "arm", "judged for (b)"]
    for key in reconcile.INFLUENCE_VERDICTS:
        headers += [f"{_INFLUENCE_TITLES[key]} without it", f"{_INFLUENCE_TITLES[key]} flips"]
    return [f"{intro}. Leaving one endpoint out flips {counts}{unfitted}:", ""] + _table(headers, table)


def _passes_word(value: Any) -> str:
    """A C1 verdict's passes value: True passes, False fails, None not evaluable (the Report's value)."""
    if value is None:
        return "not evaluable"
    if isinstance(value, bool):
        return "passes" if value else "fails"
    return str(value)


def _md_value(value: Any, columns: Sequence[str] = ()) -> list[str]:
    """A value of reconcile's shape: a list of objects becomes a table (the known columns that are
    present, else every key sorted), an object of scalars a list of `key: value` lines, anything
    else one line. An empty list or a null says none."""
    if isinstance(value, list) and value and all(isinstance(v, Mapping) for v in value):
        keys = [c for c in columns if any(c in v for v in value)] or sorted({k for v in value for k in v})
        return _table(keys, [[_cell(v.get(k), k) for k in keys] for v in value])
    if value is None or value == []:
        return ["None."]
    if isinstance(value, Mapping):
        return [f"- {k}: {_cell(v, k)}" for k, v in sorted(value.items())] or ["None."]
    if isinstance(value, list):
        return [", ".join(_cell(v) for v in value) or "None."]
    return [_cell(value)]


def _cell(value: Any, key: str = "") -> str:
    """One value of reconcile's shapes as text; an epoch time (a field named *_wall) as UTC."""
    if value is None:
        return "n/a"
    if key.endswith("_wall") and isinstance(value, (int, float)) and not isinstance(value, bool):
        return _when(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (Mapping, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _sessions(counts: Mapping[str, Any] | None) -> str:
    """'new/resumed' session counts of a fold (Fold.n_sessions)."""
    if not counts:
        return "n/a"
    return f"{counts.get(costmodel.NEW_PROCESS, 'n/a')}/{counts.get(costmodel.RESUMED, 'n/a')}"


def _fallbacks(sources: Mapping[str, str] | None) -> str:
    """Which pooled fit each marked start kind's constant came from (Fold.fallback_from). Sorted:
    numbers.json is written with sorted keys, and tables.md must render the same from it."""
    return "; ".join(f"{kind}: {source}" for kind, source in sorted((sources or {}).items())) or "n/a"


def _marks(fold: Mapping[str, Any]) -> str:
    if not fold["marked"]:
        return "no"
    return "yes: " + ", ".join(f"{kind} from {fold['fallback_from'].get(kind, 'a pooled fit')}" for kind in fold["fallback"])


def _buckets(starts: Sequence[float]) -> str:
    """The first UTC hour of a bucket group, and how many hour buckets it spans."""
    if not starts:
        return "n/a"
    first = utc_iso(min(starts))[:13] + ":00Z"
    return f"{first} ({len(starts)} bucket{'' if len(starts) == 1 else 's'})"


def _na(value: Any) -> Any:
    return "n/a" if value is None else value


def _md_capacity(numbers: Mapping[str, Any]) -> list[str]:
    """PROTOCOL 7: the starts never picked up sit next to the CAPACITY_WAIT counts, waits as lower bounds."""
    cap = numbers["capacity"]
    out = ["## Capacity waits and starts never picked up (descriptive)", ""]
    rows = [[a["arm"], a["n_jobs"], a["capacity_wait"], _f(a["capacity_wait_median_lower_bound_s"], 1), a["never_picked_up"],
             a["never_picked_up_starts"], a["censored"], a["expired"], a["other"], _f(a["longest_lower_bound_s"], 1)]
            for a in cap["per_arm"]]
    headers = ["arm", "jobs", "CAPACITY_WAIT", "its median lower bound (s)", "never picked up", "of them starts", "censored",
               "expired", "other", "longest wait, lower bound (s)"]
    out += _table(headers, rows) + ["", cap["note"]]
    if not cap["never_picked_up"]:
        return out
    table = [[r["arm"], r["run_id"], _na(r["job_seq"]), _na(r["episode"]), r["role"] or "n/a", r["outcome"],
              _f(r["wait_lower_bound_s"], 1), r["bound"], ", ".join(r["modifiers"]) or "none"] for r in cap["never_picked_up"]]
    headers = ["arm", "run", "job", "episode", "role", "outcome", "wait, lower bound (s)", "bound", "modifiers"]
    return out + ["", "Starts never picked up:", ""] + _table(headers, table)


def _md_bill_components(numbers: Mapping[str, Any]) -> list[str]:
    bills = numbers["bill_components"]
    out = ["## Bill components (PROTOCOL 3.7)", ""]
    if not bills["available"]:
        return out + [f"Not available: {bills['reason']}."]
    rows = [[r["run_id"], r["arm"], r["reads"], _usd(r["gpu_usd"]), _usd(r["total_usd"]), _f(r["cpu_usd"], 6), _f(r["disk_usd"], 6),
             _f(r["fee_usd"], 6), _f(r["non_gpu_usd"], 6)] for r in bills["per_run"]]
    out += [f"Basis: {bills['basis']}.", ""] + _table(["run", "arm", "reads", "GPU USD", "total USD", "cpu USD", "disk USD",
                                                       "fee USD", "non-GPU USD"], rows)
    over = ", ".join(bills["over_warn"])
    return out + ["", f"Runs whose non-GPU charges exceed {bills['warn_usd']:.2f} USD: {over or 'none'}."]


def _md_descriptive(numbers: Mapping[str, Any]) -> list[str]:
    d = numbers["descriptive"]
    out = ["## Other descriptive counts (PROTOCOL 7)", "", f"COLD_CACHED starts with initialising time: {d['cold_cached_basis']}.", ""]
    rows = [[c["arm"], "first start" if c["first_start"] else _f(c["gap_s"], 0), c["cold_cached"], c["with_initializing"]]
            for c in d["cold_cached_initializing"]]
    out += (_table(["arm", "gap (s)", "COLD_CACHED starts", "with initialising time"], rows) if rows else ["No COLD_CACHED start."])
    out += ["", f"Restored or cloned processes: {d['restored_basis']}.", ""]
    rows = [[r["arm"], r["starts"], r["starts_checked"], r["starts_marked"], r["jobs_marked"], _reasons(r["by_label"]) or "none",
             _reasons(r["names"]) or "none"] for r in d["restored_or_cloned"]]
    return out + (_table(["arm", "starts", "starts with an identity check", "starts marked", "jobs marked", "marked starts by label",
                          "mismatch names"], rows) if rows else ["No jobs."])


def _md_deviations(numbers: Mapping[str, Any]) -> list[str]:
    dev = numbers["deviations"]
    out = ["## Deviations", "", f"Basis: {dev['basis']}.", ""]
    rows = [[r["run_id"], r["arm"], r["n"], _reasons(r["counts"]) or "none", r["torn_sidecars"], r["torn_fragments"],
             r["status_unreliable_polls"], ", ".join(f"{s['body_type']}.{s['field']}" for s in r["shape_novelty"]) or "none"]
            for r in dev["per_run"]]
    out += _table(["run", "arm", "deviation events", "by kind", ".torn sidecars", "torn fragments", "status-unreliable polls",
                   "shape novelty"], rows) if rows else ["No runs."]
    out += ["", f"All runs, by kind: {_reasons(dev['by_kind']) or 'none'}."]
    listed = dev["listed"]
    out += [""]
    if listed:
        out += ["Deviations the report finds:", ""] + _table(["kind", "subject", "detail"],
                                                              [[d["kind"], d["subject"], d["detail"]] for d in listed])
    else:
        out += ["Deviations the report finds: none."]
    return out


def _md_code(numbers: Mapping[str, Any]) -> list[str]:
    code = numbers["code"]
    at_tag = code["at_tag"]
    tag = "n/a (no E2-E4 freeze)" if at_tag is None else (", ".join(at_tag) if isinstance(at_tag, list) else at_tag)
    freezes = "; ".join(f"{c} / {p}" for c, p in code["freezes"]) or "none"
    pcs = code["protocol_confirmatory_sha256"]
    runs = "; ".join(f"{rid}: {value or 'none'}" for rid, value in sorted(pcs["runs"].items())) or "none"
    return [
        "## Code and protocol provenance", "",
        f"Code hash at the freeze tag: {tag}. At report time: {code['at_report'] or 'not given'}.",
        f"Analysis files changed: {', '.join(code['analysis_files_changed']) or 'none'}.",
        f"DEVIATIONS.md SHA-256 at report time: {code['deviations_sha256'] or 'null (absent, or not given)'}.",
        f"Freezes (tag commit / PROTOCOL.md SHA-256): {freezes}.",
        f"Confirmatory subsection hash of the first E0 run: {pcs['first_e0'] or 'unknown'}; E2-E4 runs: {runs}.",
    ]


def _md_fingerprints(numbers: Mapping[str, Any]) -> list[str]:
    fp = numbers["fingerprints"]
    out = ["## Response fingerprints (A6)", "", f"Basis: {fp['basis']}.", ""]
    rows = [[arm, body, ", ".join(keys)] for arm, bodies in sorted(fp["per_arm"].items()) for body, keys in sorted(bodies.items())]
    out += _table(["arm", "body type", "keys"], rows) if rows else ["No runs."]
    diffs = fp["differences"]
    if diffs:
        out += ["", "Keys present in one arm and missing in another:", ""]
        out += _table(["body type", "key", "present in", "missing in"],
                      [[d["body_type"], d["key"], ", ".join(d["present_in"]), ", ".join(d["missing_in"])] for d in diffs])
    else:
        out += ["", "Keys present in one arm and missing in another: none."]
    return out


def _md_exploratory(numbers: Mapping[str, Any]) -> list[str]:
    ex = numbers["exploratory"]
    out = ["## Exploratory", "", "Residency against model load:", ""]
    rows = [[r["model"], r["gpu"], r["n"], _f((r.get("ols") or {}).get("slope_s_per_fraction")), _f((r.get("ols") or {}).get("r_squared"), 3)] for r in ex["residency_vs_model_load"]]
    out += _table(["model", "GPU", "points", "OLS slope (s per unit fraction)", "R^2"], rows) + ["", "Capacity waits and unexplained delays:", ""]
    pairs = zip(ex["capacity_waits"], ex["unexplained_delays"])
    rows = [[c["arm"], c["model"], c["n_jobs"], c["n_with_modifier"], _f(c["median_lower_bound_s"], 1), u["n_with_modifier"], _f(u["median_lower_bound_s"], 1)] for c, u in pairs]
    out += _table(["arm", "model", "jobs", "CAPACITY_WAIT", "median lower bound", "UNEXPLAINED_DELAY", "median lower bound"], rows)
    out += ["", "Worker listings and clock residuals:", ""]
    residuals = {r["run_id"]: r for r in ex["clock_residual_s"]}
    rows = [
        [r["run_id"], r["polls_ok"], r["polls_with_more_than_one"], r["max_listed"], r["distinct_workers"], _f(residuals.get(r["run_id"], {}).get("median_s"), 3)]
        for r in ex["extra_listed_workers"]
    ]
    return out + _table(["run", "polls", "polls listing >1 worker", "max listed", "distinct workers", "median clock residual"], rows)


def _md_pilot(numbers: Mapping[str, Any]) -> list[str]:
    """The Pilot section: E1's data are exploratory, never confirmatory (PROTOCOL 7)."""
    pilot = numbers["pilot"]
    out = ["## Pilot (E1): exploratory, never confirmatory", ""]
    out += _md_pilot_runs(pilot["runs"]) + [""] + _md_pilot_calibration(pilot["calibration"]) + [""]
    out += _md_throttled(pilot["throttled_advancing"]) + [""] + _md_initializing(pilot["initializing_started"]) + [""]
    out += _md_clock_lost(pilot["clock_lost"]) + [""]
    out += ["Warm handler times (pilot values):", ""] + _warm_table(pilot["warm"]["rows"]) + [""]
    out += _md_windows(pilot["windows"]) + [""] + _md_status_table(pilot["status_table"])
    return out


def _md_pilot_runs(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    if not runs:
        return ["E1 runs: none."]
    rows = [[r["run_id"], r["model"] or "n/a", _when(r["start_wall"]), _na(r["attempt"]), r["end_status"] or "n/a",
             r["stop_reason"] or "none", "yes" if r["analysed"] else f"no ({r.get('skip_reason')})"] for r in runs]
    return ["Every E1 run that started:", ""] + _table(["run", "model", "started (UTC)", "attempt", "status", "stop reason",
                                                          "analysed"], rows)


def _md_pilot_calibration(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["Calibration values: none."]
    table = []
    for r in rows:
        first = r["first_start"]
        pulled = "n/a" if first is None else f"{first['label']} ({'pulled' if first['pulled'] else 'no pull'})"
        table.append([r["run_id"], _spread_text(r["uptime_lag_s"]), _spread_text(r["refresh_period_s"]), pulled,
                      _usd(r["observed_usd"]), _usd(r["billed_gpu_usd"]), _usd(r["billed_minus_observed_usd"])])
    out = ["Calibration values: the observed uptime lag (t_recv - container time while the serving worker is listed "
           "RUNNING), the refresh period of its uptimeSeconds, whether the first start pulled, and the final bound against "
           "the billed GPU USD:", ""]
    return out + _table(["run", "uptime lag", "refresh period", "first start", "final bound USD", "billed GPU USD",
                         "billed - bound USD"], table)


def _md_throttled(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """[AD38] Printed as a pilot finding when any row qualifies."""
    if not rows:
        return ["THROTTLED rows whose container clock advanced while listed THROTTLED: none."]
    out = ["**Pilot finding**: rows listed THROTTLED whose container clock advanced while they stayed listed THROTTLED. "
           "AD35-AD37 rest on THROTTLED rows never running a container, so they are revisited as pilot amendments with "
           "this evidence:", ""]
    return out + _table(["run", "worker", "first poll", "last poll", "advance (s)"],
                        [[r["run_id"], r["worker_id"], _when(r["first_t"]), _when(r["last_t"]), _f(r["advance_s"], 1)] for r in rows])


def _md_initializing(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """[AD78] Listed, never judged: pre-staging rows are expected; the owner reads it at the pilot review."""
    if not rows:
        return ["Rows seen INITIALIZING with a startedAt: none."]
    out = ["Rows seen INITIALIZING with a startedAt (pre-staging rows are expected; read at the pilot review; a row that is "
           "neither pre-staging nor serving a job and rotates into INITIALIZING with a startedAt is a pilot finding):", ""]
    table = []
    for r in rows:
        s = r["longest_stretch"]
        statuses = ", ".join(x if x is not None else "none" for x in r["statuses"])
        table.append([r["run_id"], r["worker_id"], _when(r["first_t"]), _when(r["last_t"]), statuses, s["polls"],
                      _f(s["last_t"] - s["first_t"], 1)])
    return out + _table(["run", "worker", "first poll", "last poll", "statuses", "longest stretch (polls)",
                         "longest stretch (s)"], table)


def _md_clock_lost(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """[AD88, AD144] Every clock loss, one row per (worker id, loss); the lost_while_live ones are printed
    as a pilot finding for window_decision step 2."""
    if not rows:
        return ["Worker ids that lost their container clock: none."]
    live = [r for r in rows if r["kind"] == CLOCK_LOST_WHILE_LIVE]
    if live:
        out = ["**Pilot finding** for step 2 of the window decisions (PROTOCOL 3.6): a usable poll listed a worker id "
               "without a container clock after the last poll with one listed it RUNNING, IDLE or INITIALIZING with an "
               "advancing clock (lost_while_live). Step 2 reads a lost clock as scaled down, because a running container "
               "keeps its clock; read at the pilot review: if a worker kept running after it lost its clock, step 2 is "
               "revisited as a pilot amendment with this evidence. Every loss (stop_pattern: listed THROTTLED, or the "
               "clock frozen, before it went null; unclear: neither):", ""]
    else:
        out = ["Worker ids that lost their container clock, every loss (no lost_while_live entry, so no pilot finding "
               "for step 2 of the window decisions; stop_pattern: listed THROTTLED, or the clock frozen, before it went "
               "null; unclear: neither):", ""]
    return out + _table(["run", "worker", "last poll with a clock", "status there", "first poll without", "status there",
                         "clock back", "same startedAt", "kind"],
                        [[r["run_id"], r["worker_id"], _when(r["last_clock_t"]), r["last_clock_status"] or "none",
                          _when(r["first_no_clock_t"]), r["status"] or "none",
                          _when(r["clock_back_t"]) if r["clock_back_t"] is not None else "no",
                          {True: "yes", False: "no"}.get(r["clock_back_same_started_at"], "n/a"), r["kind"]]
                         for r in rows])


def _md_windows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["Window decisions (rules 2 and 3): no same-process job past the tolerance."]
    out = ["Window decisions of rules 2 and 3, per same-process job past the tolerance (clock age = t - ct; ct - e from the "
           "previous job's end):", ""]
    for w in rows:
        late = "no late stop" if w["late_stop_s"] is None else f"largest late stop {w['late_stop_s']:.1f} s"
        out += [f"- {w['run_id']} job {_na(w['job_seq'])} (episode {_na(w['episode'])}): {w['label']}"
                f"{' (' + w['unlabelled_reason'] + ')' if w['unlabelled_reason'] else ''}; {late}"]
        if w["decisions"]:
            due = w["due_stop_wall"]
            table = [[_f(d["t_recv"] - due, 1) if due is not None and d["t_recv"] is not None else "n/a", d["decision"] or "none",
                      d["status"] or "not listed", _f(d["clock_age_s"], 1), _f(d["ct_minus_e_s"], 1), _f(d["late_stop_s"], 1)]
                     for d in w["decisions"]]
            out += [""] + _table(["t - due stop (s)", "decision", "status", "clock age (s)", "ct - e (s)", "late stop (s)"], table) + [""]
    return out


def _md_status_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["Status table: no E1 start."]
    out = ["Status table per E1 start, and after each run's last job (t relative to that job's submit):", ""]
    for start in rows:
        what = "after the run's last job" if start["kind"] == "after_last_job" else "start"
        out += [f"- {start['run_id']} job {_na(start['job_seq'])} (episode {_na(start['episode'])}, {what}): {start['label']}"]
        submit = start["submit_wall"]
        table = [[_f(p["t_recv"] - submit, 1) if submit is not None else "n/a", p["phase"], p["poll_phase"] or "n/a", p["worker"],
                  p["status"] if p["listed"] else f"not listed ({p['rows_listed']} rows)", _yes(p["started_at"]),
                  _yes(p["uptime_seconds"]), p["clock"] or "n/a"] for p in start["polls"]]
        if table:
            out += [""] + _table(["t (s)", "phase", "poll", "worker", "status", "startedAt", "uptimeSeconds", "clock"], table) + [""]
    return out


def _md_caveats(numbers: Mapping[str, Any]) -> list[str]:
    """[M13] PROTOCOL 8's caveats, disclosed with the results."""
    return ["## Caveats (PROTOCOL 8)", ""] + [f"- {caveat}" for caveat in CAVEATS]

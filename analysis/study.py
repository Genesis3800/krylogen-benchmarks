"""Load the public data: the event logs of the 12 main runs, and Runpod's bills.

Nothing is imported from harness/: these scripts rebuild the worker runs and the bills with their own
code, and explore.py compares both with the registered analysis (agreement_with_registered_analysis).

Words, as in the paper:
  job          one request, which makes one image
  process      one launch of the benchmark program inside a container
  worker run   from the start of a worker until it stops; it serves one job or several
  fresh        a worker run that began with a new process
  resumed      a worker run in which a stopped process answered again
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("schnell", "krea", "hidream", "qwen")
SHORT_NAMES = {"schnell": "FLUX", "krea": "Krea", "hidream": "HiDream", "qwen": "Qwen"}
GPUS = ("A40", "L40S")
GROUPS = {"e2": "A40, FlashBoot off", "e3": "A40, FlashBoot on", "e4": "L40S, FlashBoot off"}

IDLE_TIMEOUT_S = 5.0  # the setting of every endpoint
WARM_LIMIT_S = IDLE_TIMEOUT_S + 2.0  # a longer pause between two jobs ends a worker run
DOWNLOAD_WAIT_S = 100.0  # only the two starts with an image download waited longer than this


@dataclass
class Job:
    """One request. Times ending in _at are seconds since 1970; the rest are durations."""

    worker: str
    process: tuple
    burst: int
    first_of_burst: bool
    submitted_at: float  # the client's clock
    wait_s: float  # Runpod's delayTime
    execution_s: float  # Runpod's executionTime
    program_started_at: float  # this and the next two: the program's own clock
    picked_up_at: float
    ended_at: float
    served_before: int  # jobs that this process had served before
    startup: dict | None  # the timed phases of the process's start


@dataclass
class WorkerRun:
    """One worker run, with the start time that Runpod's worker list reports for it (startedAt)."""

    model: str
    gpu: str
    price_per_s: float
    jobs: list[Job]
    worker_started_at: float
    idle_before_s: float | None  # the planned idle time, if this run opened a burst
    opened_endpoint: bool  # the first start on its endpoint, after the set-up period

    @property
    def fresh(self) -> bool:
        return self.jobs[0].served_before == 0

    @property
    def download(self) -> bool:
        return self.fresh and self.jobs[0].wait_s > DOWNLOAD_WAIT_S

    @property
    def queue_s(self) -> float:
        """From the request to the reported worker start."""
        return self.worker_started_at - self.jobs[0].submitted_at

    @property
    def launch_delay_s(self) -> float:
        """From the reported worker start to the start of the program. Only a fresh start has one."""
        return self.jobs[0].program_started_at - self.worker_started_at

    def rule_s(self, images: int | None = None, idle_s: float = IDLE_TIMEOUT_S) -> float:
        """Billed seconds by the exploratory rule, after the first `images` jobs or all of them."""
        last = self.jobs[-1] if images is None else self.jobs[images - 1]
        return last.ended_at + idle_s - self.worker_started_at

    def cost_per_image(self, images: int) -> float:
        """US dollars per image, had the run stopped after its first `images` jobs."""
        return self.rule_s(images) * self.price_per_s / images


@dataclass
class Endpoint:
    """One main run: one model on one GPU type, with its own endpoint and its own bill."""

    run_id: str
    group: str
    model: str
    gpu: str
    price_per_s: float
    events: list[dict]
    jobs: list[Job]
    worker_runs: list[WorkerRun]
    bill: list[dict] = field(default_factory=list)  # hourly records, from the latest read

    @property
    def billed_s(self) -> float:
        """GPU seconds on the bill: the amount divided by the hourly price over 3600."""
        return sum(float(record["gpuAmount"]) for record in self.bill) / self.price_per_s

    @property
    def allowed_s(self) -> float:
        """The registered tolerance: 1% of the bill or 1 s per worker run, whichever is larger."""
        return max(0.01 * self.billed_s, len(self.worker_runs))


def timestamp(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def of_type(events: list[dict], kind: str) -> list[dict]:
    return [event for event in events if event["type"] == kind]


def phase(job: Job, name: str) -> dict:
    return next(p for p in job.startup["phases"] if p["name"] == name)


def read_jobs(events: list[dict]) -> list[Job]:
    """Every finished job, in the order in which the workers picked them up."""
    submits = {event["job_id"]: event for event in of_type(events, "submit")}
    jobs = []
    for event in of_type(events, "job_done"):
        submit, output = submits[event["job_id"]], event["output"]
        process, job = output["proc"], output["job"]
        jobs.append(Job(
            worker=event["worker_id"],
            process=(process["boot_id"], process["proc_start_boot_s"], process["pid"]),
            burst=submit["episode"],
            first_of_burst=submit["role"] == "start",
            submitted_at=submit["submit_wall"],
            wait_s=event["delay_ms"] / 1000,
            execution_s=event["exec_ms"] / 1000,
            program_started_at=process["proc_start_wall"],
            picked_up_at=job["pickup_wall"],
            ended_at=job["end_wall"],
            served_before=job["jobs_served_before"],
            startup=output["startup"],
        ))
    return sorted(jobs, key=lambda job: job.picked_up_at)


def group_into_worker_runs(jobs: list[Job]) -> list[list[Job]]:
    """Split the jobs of each process wherever it paused for longer than WARM_LIMIT_S."""
    runs: list[list[Job]] = []
    for job in jobs:
        latest = next((run for run in reversed(runs) if run[-1].process == job.process), None)
        if latest and job.picked_up_at - latest[-1].ended_at <= WARM_LIMIT_S:
            latest.append(job)
        else:
            runs.append([job])
    return runs


def worker_start(jobs: list[Job], events: list[dict]) -> float:
    """The start time that Runpod's worker list reports for one worker run.

    Only rows that also report an uptime count: the row of a stopped worker keeps the start time
    of its previous run. The time must lie between the request and the start of the program (or,
    for a resumed start, the pick-up). Every worker run of the study shows exactly one value.
    """
    first, last = jobs[0], jobs[-1]
    latest = first.program_started_at if first.served_before == 0 else first.picked_up_at
    seen = set()
    for poll in of_type(events, "workers"):
        if not first.submitted_at <= poll["t_recv"] <= last.ended_at + IDLE_TIMEOUT_S:
            continue
        for row in poll["workers"]:
            if row["id"] != first.worker or not row.get("startedAt"):
                continue
            started = timestamp(row["startedAt"])
            if row.get("uptimeSeconds") is not None and first.submitted_at - 5 <= started <= latest + 2:
                seen.add(started)
    if len(seen) != 1:
        raise ValueError(f"expected one worker start time, found {len(seen)}")
    return seen.pop()


def load_bill_readings(data: Path) -> dict[str, list[dict]]:
    """Every reading of every run's bill, the earliest first."""
    readings: dict[str, list[dict]] = {}
    for path in data.glob("bills/*/*.json"):
        reading = json.loads(path.read_text())
        readings.setdefault(reading["run_id"], []).append(reading)
    return {run_id: sorted(found, key=lambda reading: reading["read_wall"])
            for run_id, found in sorted(readings.items())}


def load_bills(data: Path) -> dict[str, list[dict]]:
    """The hourly records of every run, from its latest reading (a day or more after the run)."""
    return {run_id: readings[-1]["response"]["records"]
            for run_id, readings in load_bill_readings(data).items()}


def load_endpoint(folder: Path, bill: list[dict]) -> Endpoint:
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    start = of_type(events, "run_start")[0]
    gpu = start["settings"]["gpu"]
    price = start["rates"][f"NVIDIA {gpu}"]
    planned = {event["episode"]: event["target_s"] for event in of_type(events, "gap")}
    jobs = read_jobs(events)
    runs = [
        WorkerRun(
            model=start["model"],
            gpu=gpu,
            price_per_s=price,
            jobs=group,
            worker_started_at=worker_start(group, events),
            idle_before_s=planned[group[0].burst] if group[0].first_of_burst else None,
            opened_endpoint=group[0].burst == 0 and group[0].first_of_burst,
        )
        for group in group_into_worker_runs(jobs)
    ]
    return Endpoint(folder.name, folder.name[:2], start["model"], gpu, price, events, jobs, runs, bill)


def load_endpoints(data: Path = ROOT / "data") -> list[Endpoint]:
    """The 12 main runs (groups E2, E3 and E4), in alphabetical order of their run ids."""
    bills = load_bills(data)
    return [load_endpoint(path, bills[path.name]) for path in sorted(data.glob("runs/e[234]-*"))]


def load_bill_fields(data: Path = ROOT / "data") -> list[dict]:
    """The billed milliseconds of every hourly record (see data/README.md)."""
    with open(data / "bill-fields.csv", newline="") as file:
        return list(csv.DictReader(file))

"""Append-only JSON Lines logs, the durable flush, the torn-tail repair and the recovery cut.

Every raw observation (submit, status poll, worker poll, handler output, bill read) is written
as one line and flushed to disk at once, so a crash loses at most the line being written.

v0.5 adds helpers that several modules share:
- `full_fsync` [C1x]: the flush that ledger, state, pending-create and `submit_intent` writes use;
  `JsonlLog.append(record, durable=True)` uses it for `submit_intent`;
- `repair_tail` and `torn_sidecars` [L3]: a crash mid-append leaves at most one torn last line;
  the next writer, holding the run lock, completes it or moves it to a `.torn` sidecar;
- `before_marker` [T5, M14]: the events a run's own process wrote, before `teardown --run`
  appended its `recovery_start` marker.

Standard library only: this module runs in the key-holding process (ARCHITECTURE principle 5).
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, Protocol, TypeVar

_fcntl: ModuleType | None
try:  # POSIX only; F_FULLFSYNC itself exists only on macOS.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows, which the harness never runs on
    _fcntl = None

_T = TypeVar("_T")


class _HasFileno(Protocol):
    def fileno(self) -> int: ...


class JsonlLog:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any], *, durable: bool = False) -> None:
        """Append one record as one line and flush it to disk before returning.

        `durable=True` flushes through the drive's cache with `full_fsync` [C1x]; the driver passes
        it for `submit_intent`, the event that crash recovery needs to know a job may be running.
        Every other event keeps v0.4's os.fsync, so the run loop's frequent polls stay cheap.
        """
        if not isinstance(durable, bool):
            raise TypeError("durable must be a bool")
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if "\n" in line:
            raise ValueError("record serialised to more than one line")
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            if durable:
                full_fsync(fh.fileno())
            else:
                os.fsync(fh.fileno())

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return read_jsonl(self.path)


def read_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield records; a truncated last line (from a crash mid-write) is skipped, not fatal."""
    p = Path(path)
    if not p.exists():
        return
    with open(p, encoding="utf-8") as fh:
        lines = fh.readlines()
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                return
            raise


# --- Torn tails [L3] --------------------------------------------------------------------------

TORN_SUFFIX = ".torn"
REPAIR_NONE = "none"
REPAIR_TERMINATED = "terminated"
REPAIR_MOVED = "moved"
_SCAN_BLOCK = 64 * 1024


@dataclass(frozen=True)
class TailRepair:
    """What `repair_tail` did to a log's last line [L3].

    `action` is "none", "terminated" or "moved". `offset` is the byte offset where the torn
    fragment starts (just after the last newline; the file's size for "none"), and `nbytes` its
    length in bytes (0 for "none"). After "moved" the file ends at `offset`.
    """

    action: str
    offset: int
    nbytes: int

    @property
    def acted(self) -> bool:
        """True when the file changed: the driver then logs a `torn_tail` deviation."""
        return self.action != REPAIR_NONE


def repair_tail(path: str | os.PathLike[str], *, t_wall: float | None = None) -> TailRepair:
    """Make the log end with a newline again, keeping every byte a crash left behind [L3].

    The caller holds the run's lock (`gates.RunLock`), so no writer can be appending meanwhile.

    A crash during `JsonlLog.append` can leave the last line without its newline. Appending after
    it would glue the next record onto the fragment, and that middle line would make `read_jsonl`
    raise for the whole run. So before a later process (a resumed driver, `teardown --run`,
    `bills`, `ack`) appends:
    - "none": the file is missing, empty or ends with a newline; nothing changes;
    - "terminated": the bytes after the last newline decode as UTF-8 and parse as one JSON object
      (the record was written whole, only its newline was lost), so a newline is appended;
    - "moved": anything else (a record cut short). The fragment is appended to `<path>.torn`
      (append-only: one header line `{"offset", "bytes", "t_wall"}`, then one line with the
      fragment's base64) and flushed, and only then is the log truncated to `offset`, so a crash
      in between keeps the fragment in at least one of the two files.

    `t_wall` stamps the sidecar header (default `time.time()`). Errors propagate: a repair that
    cannot be made durable must not truncate anything.
    """
    stamp = time.time() if t_wall is None else float(t_wall)
    if not math.isfinite(stamp):
        raise ValueError("t_wall must be a finite number")
    target = Path(path)
    try:
        fh = open(target, "r+b")
    except FileNotFoundError:
        return TailRepair(REPAIR_NONE, 0, 0)
    with fh:
        size = os.fstat(fh.fileno()).st_size
        if size == 0:
            return TailRepair(REPAIR_NONE, 0, 0)
        fh.seek(size - 1)
        if fh.read(1) == b"\n":
            return TailRepair(REPAIR_NONE, size, 0)
        start = _fragment_start(fh, size)
        fh.seek(start)
        fragment = fh.read(size - start)
        if _is_one_json_object(fragment):
            fh.seek(size)
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())
            return TailRepair(REPAIR_TERMINATED, start, len(fragment))
        _save_fragment(target, start, fragment, stamp)
        fh.truncate(start)
        fh.flush()
        os.fsync(fh.fileno())
        return TailRepair(REPAIR_MOVED, start, len(fragment))


def torn_sidecars(run_dir: str | os.PathLike[str]) -> list[Path]:
    """The `.torn` sidecars in one run directory, sorted; the analysis counts them as deviations."""
    directory = Path(run_dir)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.name.endswith(TORN_SUFFIX) and p.is_file())


def _fragment_start(fh: Any, size: int) -> int:
    """The offset just after the last newline (0 when there is none), read backwards in blocks so
    a long events file is not read whole."""
    pos = size
    while pos > 0:
        step = min(_SCAN_BLOCK, pos)
        pos -= step
        fh.seek(pos)
        block = fh.read(step)
        index = block.rfind(b"\n")
        if index != -1:
            return pos + index + 1
    return 0


def _is_one_json_object(fragment: bytes) -> bool:
    try:
        value = json.loads(fragment.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return False
    return isinstance(value, dict)


def _save_fragment(target: Path, offset: int, fragment: bytes, t_wall: float) -> None:
    sidecar = target.with_name(target.name + TORN_SUFFIX)
    header = json.dumps({"offset": offset, "bytes": len(fragment), "t_wall": t_wall}, separators=(",", ":"))
    body = base64.b64encode(fragment).decode("ascii")
    created = not sidecar.exists()
    with open(sidecar, "ab") as out:
        out.write((header + "\n" + body + "\n").encode("ascii"))
        out.flush()
        os.fsync(out.fileno())
    if created:  # the new directory entry must survive too before the log is truncated
        fd = os.open(sidecar.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def full_fsync(fd: int | _HasFileno) -> None:
    """Flush a file or directory descriptor through the drive's own write cache [C1x].

    On macOS, os.fsync only hands the data to the drive, which may hold it in a volatile cache
    and lose it, or write it out of order, when the power fails; `fcntl(fd, F_FULLFSYNC)` also
    makes the drive flush that cache. The ledger, the state files (the pending create and every
    `delete_sent` entry included) and each `submit_intent` event go through here, because losing
    one could forget a live endpoint, money already committed or a job that may be running.
    Where the platform has no F_FULLFSYNC, os.fsync is the documented fallback (on Linux it
    already flushes the drive cache).

    `fd` is what os.fsync accepts: a descriptor number or an object with fileno(). Flush any
    Python-level buffer (file.flush()) first. Errors propagate and are never downgraded to
    os.fsync: a write that cannot be made durable this way fails closed, rather than claiming
    the durability PROTOCOL.md promises.
    """
    number = fd if isinstance(fd, int) else fd.fileno()
    if _fcntl is not None and hasattr(_fcntl, "F_FULLFSYNC"):
        _fcntl.fcntl(number, _fcntl.F_FULLFSYNC)
    else:
        os.fsync(number)


def before_marker(events: Iterable[_T], marker: str = "recovery_start") -> list[_T]:
    """The events up to, not including, the first event whose `type` is `marker` [T5, M14].

    `teardown --run` appends `recovery_start` before it acts on a run whose own process is gone
    (it crashed, or exited with its teardown unfinished). What follows comes from the recovery
    process (its drain polls, deviations and teardown), not from the run, so labels, sessions,
    job windows, the hour-bucket attribution, the bound and the analysis read only the events
    before the first marker. The readers that need the whole file
    (`endpoint_deleted` and `marker` events, `guards.bill_floor`, the deviation counts) read it
    themselves; this function only cuts.

    Events are returned unchanged and in order. An item that is not a mapping is never a marker
    and is kept as it is: dropping such items is the caller's choice. An iterator is consumed up
    to and including the marker, and no further.
    """
    if not isinstance(marker, str) or not marker:
        raise ValueError("marker must be a non-empty event type")
    kept: list[_T] = []
    for event in events:
        if isinstance(event, Mapping) and event.get("type") == marker:
            break
        kept.append(event)
    return kept

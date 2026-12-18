"""Pseudonyms, the identifier scanner and the allow-list public export (ARCHITECTURE v0.5 [P1, L4]).

Raw data (data/raw, data/bills, data/state) is private: it holds RunPod endpoint, worker and job
ids, process ids and whatever text the platform returned. The only sanctioned way for data to
leave this machine is export_public(). It builds every public event from the allow-list of its
type, rewrites ids into salted pseudonyms, then scans its own output with the same scanner the
owner can run by hand. If anything identifying survives, nothing reaches the output directory
and the error lists each finding with the value masked.

Why allow-lists (v0.5, P1): the v0.4 export copied every field it did not know to drop. So
unsalted hashes of private values (the approval token, the create-body hashes, the raw bill
hashes) and any field a new RunPod answer might carry went out unexamined, and the scanner, a
deny-list of known values, could not recognise them. Now each event type keeps only the fields
of its row in ARCHITECTURE's events table, with nested allow-lists for status bodies, handler
outputs, worker rows and bills, applied at every depth. Every key left out is counted in the
manifest (`dropped`), so a new field shows up there instead of in the dataset.

The export fails closed in more ways:
- every endpoint id in the events and bills must be on the bench allow-list (the `created` ids
  of the run state files), so an endpoint the harness did not make is never published, even
  pseudonymised;
- a bill's response, stored as the exact text RunPod sent, is parsed before its ids are
  collected; text that does not parse, or does not match its stored sha256, stops the export;
- (v0.5, L4) a simulated run inside the real data folder, or a real run outside it, stops the
  export (gates.simulate_flag_problems);
- (v0.5) runs of the calibration arm (constants.CALIBRATION_ARM, E0) and their bills are left
  out. The manifest carries exactly two facts from outside the exported runs, so that the export
  reproduces numbers.json without the ledger or the E0 runs [AD52]: `settled_runs`, the exported
  runs whose ledger bill is settled [AD20], and `first_e0_protocol_confirmatory_sha256` [AD2].
- (v0.5, AD82) only counted bill reads are published: <bills>/<account>/<read>.json without
  `"identity_ok": false`. A read made while the account identity did not match is stored for the
  record under <account>/identity_mismatch/ (or marked so) and counts for nothing, so it is left
  out and counted in the manifest's `dropped`, like any file outside <account>/. Every stored
  read still feeds the checks above.
- (v0.5, AD95) the manifest's `torn` gives the exported runs' `.torn` sidecars and moved fragments
  as counted in the private data. The sidecars themselves stay private, so analysis takes these
  counts from the manifest when it reads an export, and numbers.json reproduces exactly.

The scanner also fails on an "@" in the free text the owner types into the record (a deviation's
detail, a run_start's cannot_run reason) [AD43, AD50, AD67]: the account's e-mail address is never
stored, so no other check could recognise it there.

`private` may be the dict that tomllib returns for private/private.toml, or any object with the
same shape (for example config.Private). Each name below is read as a key or as an attribute:

    salt.value (or salt_value)                 HMAC key for pseudonyms; the scanner flags it
    accounts.<label>.production_endpoint_ids   flagged anywhere (may be empty, must be present)
    accounts.<label>.docker_namespace          flagged as a whole word (optional)
    accounts.<label>.registry.<model>          registry credential ids, flagged (optional)
    images.<model>.ref                         registry/ns/repo:tag@sha256:<hex>; flagged, and
                                               replaced by <model> in the export

`accounts` and `images` may also be sequences of records that carry their own `label` / `model`.
Nothing else is read (not the Keychain names, the ToS date or the salt id). Standard library
only, because the driver process that holds keys may import this module.

Command line, from the repository root (no network, no keys):
    uv run python -m s2zbench.sanitize export           data/raw/* and data/bills -> data/public
    uv run python -m s2zbench.sanitize scan [PATH ...]  default: data/public
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import json
import math
import os
import posixpath
import re
import shutil
import sys
import tempfile
import tomllib
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Collection, Iterable, Iterator, Mapping, Sequence

from s2zbench import __version__, constants
from s2zbench.jsonl import read_jsonl, torn_sidecars

PUBLIC_SCHEMA = "s2zb.public.v3"
# An out_dir holding an export with one of these manifests may be replaced by a new export.
REPLACEABLE_SCHEMAS = frozenset({"s2zb.public.v1", "s2zb.public.v2", PUBLIC_SCHEMA})
# The public form of one bill read (ARCHITECTURE.md, "Bills"); no other field is copied.
PUBLIC_BILL_KEYS = ("read_wall", "run_id", "endpoint_ids", "query", "response", "raw_response_sha256")
# AD82, the storage rule: a bill read made while the account identity did not match is stored as
# <bills>/<account>/IDENTITY_MISMATCH_DIR/<the name it would otherwise get>, in the same form plus
# "identity_ok": false. It counts for nothing, so only <bills>/*/*.json without that mark is a
# counted read; every reader that counts, settles, reconciles, reports or exports bills keeps to it.
IDENTITY_MISMATCH_DIR = "identity_mismatch"
IDENTITY_OK_KEY = "identity_ok"
# Scratch folders the export makes under <data>/state/ (git-ignored): one to build and scan the
# new export in, one to park the earlier export while the new one moves into place.
STAGING_PREFIX = ".export-staging-"
PREVIOUS_PREFIX = ".export-previous-"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_PRIVATE = ROOT / "private" / "private.toml"
# The real data folder for the simulate-flag check (L4): simulated runs must stay outside it, and
# real runs inside it. Read at call time, so a test can point it at a temporary folder.
REAL_DATA_DIR = ROOT / "data"

# Pseudonym kind (the readable prefix) -> the scanner's name for the raw value it replaces.
ID_KINDS: dict[str, str] = {
    "ep": "endpoint_id",
    "wk": "worker_id",
    "job": "job_id",
    "tpl": "template_id",
    "proc": "proc_uuid",
    "boot": "boot_id",
}

# The scanner's kind for an "@" in owner free text that reaches the export [AD43, AD50, AD67].
AT_SIGN = "at_sign"

# Every kind the scanner reports, most alarming first; the order also breaks ties between
# findings that cover exactly the same characters.
SCAN_KINDS: tuple[str, ...] = (
    "production_endpoint_id",
    "salt",
    "api_key",
    "registry_id",
    "image_ref",
    "image_digest",
    "docker_namespace",
    "workers_dev",
    "secret_ref",
    "runpod_user_id",
    "email",
    AT_SIGN,
    "user_path",
    *ID_KINDS.values(),
)

MIN_RAW_ID_LEN = 6  # shorter values are not treated as ids in free text: they would match ordinary words
SHORT_LITERAL = 8  # private values shorter than this are matched as whole words only
SNIPPET_CONTEXT = 30  # characters of masked context kept on each side of a finding
MAX_LISTED = 20  # findings spelled out in an ExportLeak message
ERROR_TEXT_MAX = 600  # a platform error kept as text is clipped to this many characters (P1)
GPU_HASH_HEX = 16  # the public gpu_uuid_hash: the first 16 hex of HMAC(salt, private value) (P1)
DEFAULT_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
)

# Literals that would flag this very file are spelled in pieces, so the code can be released
# after a clean scan of the repository.
_HOME = "/" + "Users" + "/"
_PATTERNS: tuple[tuple[str, re.Pattern[str], str | None], ...] = (
    # (kind, pattern, cheap lower-case substring that must be present before the regex runs)
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), "@"),
    ("user_path", re.compile(re.escape(_HOME) + r"[^/\s\"'<>\\]*"), _HOME.lower()),
    ("workers_dev", re.compile(r"(?:[A-Za-z0-9-]+\.)*workers\.dev", re.IGNORECASE), "workers" + ".dev"),
    ("api_key", re.compile(r"rpa_[A-Za-z0-9]{20,}|dckr_pat_[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}"), None),
    ("secret_ref", re.compile(re.escape("RUNPOD" + "_SECRET_") + r"\w*", re.IGNORECASE), "runpod" + "_secret_"),
    ("runpod_user_id", re.compile(r"(?<![A-Za-z0-9_])user_[A-Za-z0-9]{24,}(?![A-Za-z0-9_])"), "user_"),
)
_LOCAL_PATH = re.compile(re.escape(_HOME) + r"[^\s\"'<>()\[\]{},;|\\]*")
_KIND_RX = re.compile(r"[a-z][a-z0-9]*")
_ATOM = re.compile(r"[A-Za-z0-9]+")
_ATOM_RUN = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_RANK = {kind: rank for rank, kind in enumerate(SCAN_KINDS)}
# A line can hold an "@" only if one of these is in its text: the sign itself, a JSON escape, or
# a compatibility form of the sign (NFKC maps U+FF20 and U+FE6B to "@").
_AT_HINTS = ("@", "\\u", "\uff20", "\ufe6b")

# Keys whose string value (or list of strings) is a raw id, by pseudonym kind. Used to collect
# every raw id recorded locally (for the scanner and the free-text scrub) at any depth.
_ID_FIELDS: dict[str, str] = {
    "endpoint_id": "ep",
    "endpointId": "ep",
    "serverlessId": "ep",
    "endpoint_ids": "ep",
    "created": "ep",
    "deleted": "ep",
    "worker_id": "wk",
    "workerId": "wk",
    "pod_id": "wk",
    "podId": "wk",
    "job_id": "job",
    "jobId": "job",
    "template_id": "tpl",
    "templateId": "tpl",
    "proc_uuid": "proc",
    "boot_id": "boot",
    # The runpod SDK's error object names the container's host, which identifies the worker.
    "hostname": "wk",
}
# A bare "id" is a raw id only here: (event type, key of the enclosing object) -> kind.
_ID_IN_CONTEXT: dict[tuple[str, str], str] = {
    ("workers", "workers"): "wk",
    ("status", "body"): "job",
    ("endpoint_created", "response"): "ep",
}


@dataclass(frozen=True)
class Hit:
    """One identifier found by the scanner.

    The value is masked in `snippet` and in the part of `file` below the scanned folder. The
    folder itself is shown as the caller gave it.
    """

    file: str
    line: int  # 1-based; 0 means the finding is in the file's own path
    kind: str
    snippet: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.kind}: {self.snippet}"


class ForeignEndpoint(ValueError):
    """An endpoint id in the events or bills is not one the harness created, so nothing was
    exported. The message carries counts, never the ids."""


class SimulateFlagMismatch(ValueError):
    """L4: a run_start says simulate true inside the real data folder, or false outside it, so
    nothing was exported (gates.simulate_flag_problems found it)."""


class ExportLeak(RuntimeError):
    """The export's own scan found identifiers, so nothing was written to the output directory."""

    def __init__(self, hits: Sequence[Hit]) -> None:
        self.hits = list(hits)
        listed = "\n".join(f"  {hit}" for hit in self.hits[:MAX_LISTED])
        extra = len(self.hits) - MAX_LISTED
        more = f"\n  ... and {extra} more" if extra > 0 else ""
        super().__init__(
            f"public export refused: {len(self.hits)} identifier(s) would have been published:\n{listed}{more}"
        )


def pseudonym(salt: str | bytes, kind: str, value: str) -> str:
    """Stable public stand-in for one id: kind + "-" + 10 hex digits of HMAC-SHA256(salt, value).

    Keyed rather than a plain hash so that nobody without the salt can confirm a guess (RunPod
    ids are short and job ids are UUIDs). The same salt always gives the same pseudonym, so joins
    across files and across exports keep working. The kind is a readable prefix and is not
    hashed. The salt is used as its UTF-8 bytes.
    """
    if not salt:
        raise ValueError("salt is empty")
    if not isinstance(kind, str) or not _KIND_RX.fullmatch(kind):
        raise ValueError(f"kind must be lower-case letters and digits, got {kind!r}")
    if not isinstance(value, str) or not value:
        raise ValueError("value must be a non-empty string")
    return f"{kind}-{_hmac_hex(salt, value)[:10]}"


def _hmac_hex(salt: str | bytes, value: str) -> str:
    """HMAC-SHA256(salt, value) in hex: the one keyed hash behind pseudonyms and re-keyed hashes."""
    key = salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------------------------------
# Private configuration


@dataclass(frozen=True)
class ImageRef:
    """One private image reference, split so that other spellings of it can be recognised."""

    model: str
    ref: str
    registry: str  # "" when the ref names no registry host
    path: str  # namespace/repository, without registry, tag or digest
    tag: str
    digest: str  # 64 lower-case hex digits, or "" when the ref has no digest

    @property
    def namespace(self) -> str:
        return self.path.split("/")[0] if "/" in self.path else ""


@dataclass(frozen=True)
class PrivateIds:
    """The values from private config that must never be published.

    The salt is left out of repr(): it keys every pseudonym, so a stray print, log line or
    failing assertion must not show it.
    """

    salt: str = field(repr=False)
    production_ids: tuple[str, ...]
    docker_namespaces: tuple[str, ...]
    registry_ids: tuple[str, ...]
    images: tuple[ImageRef, ...]


def parse_image_ref(model: str, ref: str) -> ImageRef:
    """Split registry/ns/repo:tag@sha256:<hex>. Error messages name the model, never the ref."""
    name, _, digest = ref.strip().partition("@")
    digest = digest.lower().removeprefix("sha256:")
    if digest and not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"images.{model}.ref has a malformed digest")
    tag = ""
    if name.rfind(":") > name.rfind("/"):
        name, tag = name.rsplit(":", 1)
    parts = name.split("/")
    registry = ""
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        registry, parts = parts[0], parts[1:]
    path = "/".join(parts)
    if not path:
        raise ValueError(f"images.{model}.ref names no repository")
    return ImageRef(model=model, ref=ref.strip(), registry=registry, path=path, tag=tag, digest=digest)


def identifiers_from(private: Any) -> PrivateIds:
    """Pull out of the private config exactly the values that must never be published.

    It fails loudly on a shape it does not recognise. A silently empty deny-list would let the
    scanner report "clean" for the wrong reason.
    """
    if private is None:
        raise ValueError("private config is required")
    salt = _salt_value(private)
    production: list[str] = []
    namespaces: list[str] = []
    registry: list[str] = []
    for label, account in _records(_get(private, "accounts"), "accounts"):
        ids = _get(account, "production_endpoint_ids")
        if ids is None:
            ids = _get(account, "production_ids")
        if ids is None:
            raise ValueError(f"accounts.{label} has no production_endpoint_ids")
        production += _strings(ids, f"accounts.{label}.production_endpoint_ids")
        namespace = _get(account, "docker_namespace")
        if namespace:
            namespaces += _strings(namespace, f"accounts.{label}.docker_namespace")
        registry += _registry_ids(_get(account, "registry"), label)
    images = []
    for model, image in _records(_get(private, "images"), "images"):
        images.append(parse_image_ref(model, _image_ref_text(model, image)))
    namespaces += [image.namespace for image in images if image.namespace not in ("", "library")]
    return PrivateIds(
        salt=salt,
        production_ids=_unique(production),
        docker_namespaces=_unique(namespaces),
        registry_ids=_unique(registry),
        images=tuple(images),
    )


def _get(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _records(container: Any, section: str) -> list[tuple[str, Any]]:
    """(key, record) pairs from a mapping, or from a sequence of records that carry their key."""
    if container is None:
        raise ValueError(f"private config has no '{section}' section")
    if isinstance(container, Mapping):
        return [(str(key), value) for key, value in container.items()]
    if isinstance(container, (list, tuple)):
        pairs = []
        for record in container:
            key = next((_get(record, a) for a in ("label", "model", "key", "name") if _get(record, a)), None)
            if not isinstance(key, str):
                raise ValueError(f"an entry of '{section}' has no label")
            pairs.append((key, record))
        return pairs
    raise ValueError(f"private '{section}' must be a mapping, not {type(container).__name__}")


def _strings(value: Any, where: str) -> list[str]:
    if not isinstance(value, (str, list, tuple, set, frozenset)):
        raise ValueError(f"{where} must be a string or a list of strings")
    values = [value] if isinstance(value, str) else list(value)
    if not all(isinstance(v, str) for v in values):
        raise ValueError(f"{where} must hold strings")
    return [v.strip() for v in values if v.strip()]


def _registry_ids(registry: Any, label: str) -> list[str]:
    """Registry credential ids: a {model: id} mapping, a single id, or (model, id) pairs."""
    if not registry:
        return []
    where = f"accounts.{label}.registry"
    if isinstance(registry, str):
        return _strings(registry, where)
    if isinstance(registry, Mapping):
        return _strings(list(registry.values()), where)
    if isinstance(registry, (list, tuple)):
        return _strings([item[-1] if isinstance(item, (list, tuple)) else item for item in registry], where)
    raise ValueError(f"{where} must be a mapping of model to credential id")


def _image_ref_text(model: str, image: Any) -> str:
    ref = image if isinstance(image, str) else _get(image, "ref")
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"images.{model} has no ref")
    return ref


def _salt_value(private: Any) -> str:
    salt = _get(private, "salt")
    value = salt if isinstance(salt, str) else (_get(salt, "value") if salt is not None else None)
    if value is None:
        value = _get(private, "salt_value")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("private config has no salt value ([salt] value); create it with driver init-private")
    return value


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v for v in values if v))


# ---------------------------------------------------------------------------------------------
# Raw ids recorded locally


@dataclass(frozen=True)
class _BillRead:
    """One stored bill read (<data>/bills/<account_label>/<read_id>.json), loaded for export.

    `document` is the stored object with its `response` parsed. `raw_sha256` is the SHA-256 of
    the raw response text as RunPod sent it; that text stays private. A read made under an
    identity mismatch is loaded the same way (<account_label>/identity_mismatch/<read_id>.json);
    `_bill_place` tells the two apart [AD82].
    """

    rel_parts: tuple[str, ...]  # the file's path below the bills folder
    document: dict[str, Any]
    raw_sha256: str | None


def collect_raw_ids(
    run_dirs: Iterable[str | os.PathLike[str]] = (),
    state_dir: str | os.PathLike[str] | None = None,
    bills_dir: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Every raw id recorded locally, mapped to its pseudonym kind ("ep", "wk", "job", ...).

    Sources: events.jsonl in each run directory, the run state files (the allow-list of
    endpoints the harness created) and the stored bill reads, whose response text is parsed
    first. Ids are found by field name, so a new event type with an `endpoint_id` or `worker_id`
    field is covered without changes here. Values shorter than MIN_RAW_ID_LEN are skipped: real
    RunPod ids are far longer. Every JSON file below the bills folder is read, reads made under an
    identity mismatch included [AD82]: they count for nothing, but their ids are still private.
    """
    runs = [Path(d) for d in run_dirs]
    return _raw_ids(runs, _load_states(state_dir), _load_bills(bills_dir))


def _load_states(folder: str | os.PathLike[str] | None) -> list[Any]:
    """Every JSON document below a run state folder. Hidden folders, such as one an interrupted
    export left behind, are skipped."""
    if folder is None or not Path(folder).is_dir():
        return []
    return [json.loads(path.read_text(encoding="utf-8")) for path in _json_files(Path(folder))]


def _load_bills(folder: str | os.PathLike[str] | None) -> list[_BillRead]:
    """Every stored bill read below a bills folder, each response parsed (see _BillRead)."""
    if folder is None or not Path(folder).is_dir():
        return []
    root = Path(folder)
    return [_read_bill(path, path.relative_to(root).parts) for path in _json_files(root)]


def _json_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*.json")
        if not any(part.startswith(".") for part in path.relative_to(root).parts)
    )


def _read_bill(path: Path, rel_parts: tuple[str, ...]) -> _BillRead:
    """Load one bill read and parse its response.

    The private form keeps the response as the exact text RunPod sent (ARCHITECTURE.md, "Bills"),
    so ids inside it can only be found by field once it is parsed. Text that does not parse, or
    does not match the stored sha256, stops the export instead of being published unchecked. A
    response that is already an object is taken as it is, with whatever hash came with it.
    """
    where = "/".join(rel_parts)
    document = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_constant)
    if not isinstance(document, dict):
        raise ValueError(f"bill {where} is not a JSON object")
    response = document.get("response")
    if isinstance(response, str):
        raw_sha256 = hashlib.sha256(response.encode("utf-8")).hexdigest()
        stored = document.get("sha256")
        if stored is not None and str(stored).lower() != raw_sha256:
            raise ValueError(f"bill {where}: the stored response does not match its sha256")
        response = _parse_response(response, where)
    elif isinstance(response, dict):
        raw_sha256 = document.get("raw_response_sha256") or document.get("sha256")
    else:
        raise ValueError(f"bill {where} has no response")
    return _BillRead(
        rel_parts=tuple(rel_parts),
        document={**document, "response": response},
        raw_sha256=raw_sha256 if isinstance(raw_sha256, str) else None,
    )


def _parse_response(text: str, where: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text, parse_constant=_refuse_constant)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError, as is a refused NaN
        raise ValueError(f"bill {where}: the stored response is not valid JSON ({exc})") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"bill {where}: the stored response is not a JSON object")
    return parsed


def _refuse_constant(name: str) -> Any:
    """NaN and Infinity are not JSON; published files must parse everywhere."""
    raise ValueError(f"{name} is not allowed")


def _raw_ids(runs: Iterable[Path], states: Iterable[Any], bills: Iterable[_BillRead]) -> dict[str, str]:
    found: dict[str, str] = {}
    for run in runs:
        for event in _events(run):
            _remember_all(found, _id_fields(event, _origin(event)))
    for state in states:
        _remember_all(found, _id_fields(state, "state"))
    for bill in bills:
        _remember_all(found, _bill_id_fields(bill.document))
    return found


def _events(run: Path) -> Iterator[dict[str, Any]]:
    return (event for event in read_jsonl(run / "events.jsonl") if isinstance(event, dict))


def _origin(event: Mapping[str, Any]) -> str:
    return str(event.get("type", ""))


def run_dirs_under(raw_dir: str | os.PathLike[str]) -> list[Path]:
    """Run directories (those holding an events.jsonl) directly under data/raw."""
    folder = Path(raw_dir)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if (p / "events.jsonl").is_file())


def raw_ids_under(data_dir: str | os.PathLike[str]) -> dict[str, str]:
    """Raw ids recorded anywhere in a data directory laid out as ARCHITECTURE.md describes."""
    data = Path(data_dir)
    return collect_raw_ids(run_dirs_under(data / "raw"), data / "state" / "runs", data / "bills")


def _id_fields(node: Any, origin: str, parent: str = "") -> Iterator[tuple[str, str]]:
    """(pseudonym kind, value) for every non-empty string held in an id field, at any depth.
    A bare "id" counts only in the contexts listed in _ID_IN_CONTEXT."""
    if isinstance(node, dict):
        for key, value in node.items():
            kind = _ID_FIELDS.get(key)
            if kind is None and key == "id":
                kind = _ID_IN_CONTEXT.get((origin, parent))
            if kind is not None:
                yield from ((kind, raw) for raw in _id_values(value) if isinstance(raw, str) and raw)
            yield from _id_fields(value, origin, key)
    elif isinstance(node, list):
        for item in node:
            yield from _id_fields(item, origin, parent)


def _bill_id_fields(document: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Ids in a bill read, including those in a query stored as a query string."""
    yield from _id_fields(document, "bill")
    query = document.get("query")
    if isinstance(query, str):
        for key, value in urllib.parse.parse_qsl(query.split("?", 1)[-1]):
            if key in _ID_FIELDS and value:
                yield _ID_FIELDS[key], value


def _id_values(value: Any) -> list[Any]:
    """An id field holds one id, or a list of them (endpoint_ids, deleted)."""
    if isinstance(value, str):
        return [value]
    return value if isinstance(value, list) else []


def _remember_all(found: dict[str, str], pairs: Iterable[tuple[str, str]]) -> None:
    for kind, raw in pairs:
        _remember(found, raw, kind)


def _remember(found: dict[str, str], raw: Any, kind: str) -> None:
    """Record one id; if a value turns up under two kinds, the earlier kind in ID_KINDS wins."""
    if not isinstance(raw, str) or len(raw) < MIN_RAW_ID_LEN:
        return
    order = list(ID_KINDS)
    current = found.get(raw)
    if current is None or order.index(kind) < order.index(current):
        found[raw] = kind


class _IdIndex:
    """Finds known raw ids in text with one set lookup per id-shaped token.

    Why not one regex: a run involves thousands of job ids, and a regex alternation of thousands
    of literals is slow. RunPod ids are runs of letters and digits joined by '-' or '_', so every
    contiguous stretch of such a run is a candidate. An id glued to other letters or digits with
    no separator is not found; ids of any other shape fall back to a substring search.
    """

    def __init__(self, raw_ids: Mapping[str, str]) -> None:
        self.entries: dict[str, tuple[str, str]] = {}  # lower-cased id -> (raw id, kind)
        self.odd: list[str] = []
        self.max_atoms = 1
        for raw, kind in sorted(raw_ids.items()):
            low = raw.lower()
            if len(low) < MIN_RAW_ID_LEN or low in self.entries:
                continue
            self.entries[low] = (raw, kind)
            if _ATOM_RUN.fullmatch(low):
                self.max_atoms = max(self.max_atoms, len(_ATOM.findall(low)))
            else:
                self.odd.append(low)

    def kind(self, low: str) -> str:
        return self.entries[low][1]

    def find(self, text: str) -> list[tuple[int, int, str]]:
        """(start, end, lower-cased id) of each occurrence, leftmost-longest, sorted by start."""
        if not self.entries:
            return []
        found: list[tuple[int, int, str]] = []
        for run in _ATOM_RUN.finditer(text):
            if run.end() - run.start() >= MIN_RAW_ID_LEN:
                found += self._in_run(text, run.start(), run.end())
        if self.odd:
            lower = _lower(text)
            for low in self.odd:
                at = lower.find(low)
                while at >= 0:
                    found.append((at, at + len(low), low))
                    at = lower.find(low, at + len(low))
        return sorted(found)

    def _in_run(self, text: str, start: int, end: int) -> list[tuple[int, int, str]]:
        atoms = [(m.start(), m.end()) for m in _ATOM.finditer(text, start, end)]
        found: list[tuple[int, int, str]] = []
        i = 0
        while i < len(atoms):
            matched = -1
            for j in range(min(len(atoms), i + self.max_atoms) - 1, i - 1, -1):
                lo, hi = atoms[i][0], atoms[j][1]
                if hi - lo < MIN_RAW_ID_LEN:
                    break
                if text[lo:hi].lower() in self.entries:
                    found.append((lo, hi, text[lo:hi].lower()))
                    matched = j
                    break
            i = matched + 1 if matched >= 0 else i + 1
        return found


# ---------------------------------------------------------------------------------------------
# Scanner


def _image_regex(image: ImageRef) -> re.Pattern[str]:
    """Match the image however it is written: with or without a registry host, by tag or digest."""
    host = r"(?:[A-Za-z0-9.-]+(?::[0-9]+)?/)?"
    any_digest = r"(?:@sha256:[0-9a-fA-F]{64})?"
    if image.tag and image.digest:
        tail = rf"(?::{re.escape(image.tag)}{any_digest}|@sha256:{image.digest})"
    elif image.tag:
        tail = rf":{re.escape(image.tag)}{any_digest}"
    elif image.digest:
        tail = rf"@sha256:{image.digest}"
    else:
        tail = r"(?::[\w][\w.-]*)?" + any_digest
    return re.compile(rf"(?<![A-Za-z0-9_.-]){host}{re.escape(image.path)}{tail}(?![A-Za-z0-9_.-])", re.IGNORECASE)


def _word_regex(words: Iterable[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{alternatives})(?![A-Za-z0-9_])", re.IGNORECASE)


def _lower(text: str) -> str:
    """Lower-case copy of the same length, so offsets found in it are valid in the original."""
    low = text.lower()
    if len(low) == len(text):
        return low
    return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text)


class _Matcher:
    """Everything the scanner looks for, prepared once per scan."""

    def __init__(self, ids: PrivateIds, raw_ids: Mapping[str, str]) -> None:
        self.images = [(_image_regex(image), image.path.lower()) for image in ids.images]
        literals = [(v, "production_endpoint_id") for v in ids.production_ids]
        literals += [(v, "registry_id") for v in ids.registry_ids]
        literals.append((ids.salt, "salt"))
        for image in ids.images:
            literals.append((image.ref, "image_ref"))
            if image.digest:
                literals += [("sha256:" + image.digest, "image_digest"), (image.digest, "image_digest")]
        words = [(v, "docker_namespace") for v in ids.docker_namespaces]
        words += [(v, kind) for v, kind in literals if len(v) < SHORT_LITERAL]
        self.literals = [(v.lower(), kind) for v, kind in literals if len(v) >= SHORT_LITERAL]
        self.word_kinds: dict[str, str] = {}
        for value, kind in words:
            self.word_kinds.setdefault(value.lower(), kind)
        self.words = _word_regex(self.word_kinds) if self.word_kinds else None
        self.raw = _IdIndex(raw_ids)

    def spans(self, text: str) -> list[tuple[int, int, str]]:
        """(start, end, kind) of every identifier in one line; spans may nest or overlap."""
        lower = _lower(text)
        found: list[tuple[int, int, str]] = []
        for regex, needle in self.images:
            if needle in lower:
                found += [(m.start(), m.end(), "image_ref") for m in regex.finditer(text)]
        for value, kind in self.literals:
            at = lower.find(value)
            while at >= 0:
                found.append((at, at + len(value), kind))
                at = lower.find(value, at + 1)
        if self.words is not None:
            for m in self.words.finditer(text):
                found.append((m.start(), m.end(), self.word_kinds.get(m.group(0).lower(), "docker_namespace")))
        for kind, regex, hint in _PATTERNS:
            if hint is None or hint in lower:
                found += [(m.start(), m.end(), kind) for m in regex.finditer(text)]
        for start, end, low in self.raw.find(text):
            kind = self.raw.kind(low)
            found.append((start, end, ID_KINDS.get(kind, kind)))
        return found


def _outermost(spans: Iterable[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Drop findings nested inside another (a digest inside a full image ref is one finding)."""
    ordered = sorted(set(spans), key=lambda s: (s[0], -s[1], _RANK.get(s[2], len(_RANK))))
    kept: list[tuple[int, int, str]] = []
    for span in ordered:
        if not any(k[0] <= span[0] and span[1] <= k[1] for k in kept):
            kept.append(span)
    return kept


def _mask(text: str, spans: list[tuple[int, int, str]]) -> tuple[str, list[tuple[int, int]]]:
    """Replace every span with <kind>; return the masked text and each span's masked position."""
    groups: list[list[Any]] = []  # [start, end, kind of the longest member, its length]
    owner: list[int] = []
    for start, end, kind in spans:
        if groups and start < groups[-1][1]:
            group = groups[-1]
            if end - start > group[3]:
                group[2], group[3] = kind, end - start
            group[1] = max(group[1], end)
        else:
            groups.append([start, end, kind, end - start])
        owner.append(len(groups) - 1)
    pieces: list[str] = []
    places: list[tuple[int, int]] = []
    pos = length = 0
    for start, end, kind, _ in groups:
        token = f"<{kind}>"
        pieces += [text[pos:start], token]
        length += start - pos
        places.append((length, length + len(token)))
        length += len(token)
        pos = end
    pieces.append(text[pos:])
    return "".join(pieces), [places[i] for i in owner]


def _findings(text: str, matcher: _Matcher) -> tuple[str, list[tuple[str, str]]]:
    """Mask every identifier in one line; return the masked line and (kind, snippet) per finding.

    The whole line is masked before any snippet is cut, so the snippet for one finding can never
    show a neighbouring value.
    """
    spans = _outermost(matcher.spans(text))
    if not spans:
        return text, []
    masked, places = _mask(text, spans)
    out = []
    for (_, _, kind), (start, end) in zip(spans, places):
        lo, hi = max(0, start - SNIPPET_CONTEXT), min(len(masked), end + SNIPPET_CONTEXT)
        snippet = ("..." if lo else "") + masked[lo:hi] + ("..." if hi < len(masked) else "")
        out.append((kind, snippet))
    return masked, out


def _has_at(value: Any) -> bool:
    """True for a string holding "@" once compatibility forms are folded (NFKC), so a full-width
    or small commercial at sign counts too."""
    return isinstance(value, str) and "@" in unicodedata.normalize("NFKC", value)


# [AD125] The driver refuses an owner reason with this same check when it is typed (ack, bills
# --waive, teardown --accept-identity, plan --cannot-run), so a logged reason never blocks an export.
has_at_sign = _has_at

# [AD126] The detail every balance_drop stop and marker event is published with, whatever the event
# says: the account's balance drop includes production's spending, and the limit gives away the
# private production_spend_usd_per_h. Equal to guards.BALANCE_DROP_DETAIL (a test checks it).
BALANCE_DROP_DETAIL = ("the account balance dropped by more than the arm cap plus the production allowance since "
                       "preflight's balance read; stop everything")


def _at_sign_findings(line: str) -> list[str]:
    """The owner's free text that reaches the export, wherever it holds an "@" [AD43, AD50, AD67].

    The reasons of `teardown --run --accept-identity`, `bills --waive` and `ack` go into
    deviation details, and `plan --cannot-run`'s reason into a run_start's cannot_run list. The
    account's e-mail address is never stored [AD27], so the scanner has no value to match there,
    and a partial or unusual address escapes the e-mail pattern; any "@" in that text fails the
    scan instead. Only lines that hold one JSON event are judged. The snippet names the field and
    never repeats the text.
    """
    if not any(hint in line for hint in _AT_HINTS):
        return []
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):  # not one JSON value, or nested past the parser's limit
        return []
    if not isinstance(record, dict):
        return []
    found = []
    kind = record.get("type")
    if kind == "deviation" and _has_at(record.get("detail")):
        found.append(f'deviation detail: <{AT_SIGN}> (owner free text holding "@"; the text is not shown)')
    if kind == "run_start":
        entries = record.get("cannot_run")
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, Mapping) and _has_at(entry.get("reason")):
                found.append(f'run_start cannot_run reason: <{AT_SIGN}> (owner free text holding "@"; '
                             'the text is not shown)')
    return found


def _scan_file(path: Path, rel: str, display_dir: str, matcher: _Matcher) -> list[Hit]:
    """Findings in a file's relative path (line 0) and in each of its lines."""
    shown, path_findings = _findings(rel, matcher)
    display = f"{display_dir}/{shown}" if display_dir else shown
    hits = [Hit(display, 0, kind, snippet) for kind, snippet in path_findings]
    text = path.read_bytes().decode("utf-8", errors="replace")
    for number, line in enumerate(text.split("\n"), start=1):
        line = line.rstrip("\r")
        _, findings = _findings(line, matcher)
        hits += [Hit(display, number, kind, snippet) for kind, snippet in findings]
        hits += [Hit(display, number, AT_SIGN, snippet) for snippet in _at_sign_findings(line)]
    return hits


def _walk(root: Path, skip_dirs: Collection[str]) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for name in sorted(filenames):
            yield Path(dirpath) / name


def _scan_path(root: Path, matcher: _Matcher, skip_dirs: Collection[str], display_root: str | None) -> list[Hit]:
    """Scan one file or every file below one directory. Only the part below `root` is scanned
    as a path, so the owner's own folder names do not count as findings."""
    if root.is_file():
        parent = root.parent.as_posix()
        if display_root is None:
            display_root = "" if parent == "." else parent
        return _scan_file(root, root.name, display_root, matcher)
    if not root.is_dir():
        raise FileNotFoundError(f"scan path does not exist: {root}")
    base = display_root if display_root is not None else root.as_posix()
    hits: list[Hit] = []
    for path in _walk(root, skip_dirs):
        hits += _scan_file(path, path.relative_to(root).as_posix(), base, matcher)
    return hits


def scan(
    paths: Iterable[str | os.PathLike[str]] | str | os.PathLike[str],
    private: Any,
    *,
    raw_ids: Mapping[str, str] | None = None,
    data_dir: str | os.PathLike[str] | None = None,
    skip_dirs: Collection[str] = DEFAULT_SKIP_DIRS,
) -> list[Hit]:
    """Report every identifier in the given files (directories are walked), with values masked.

    It flags, from `private`: production endpoint ids, registry credential ids, image refs
    (however spelled) and digests, Docker namespaces (whole words) and the salt. By pattern it
    flags e-mail addresses, home-folder paths (under /Users), workers[.]dev hosts, API-key-shaped
    tokens, RunPod secret references and RunPod user ids. It also flags every raw endpoint,
    worker, job, template, process and boot id recorded under `data_dir` (default: the repo's
    data/; state files, events and bills), unless `raw_ids` (raw id -> pseudonym kind) is given.
    (v0.5) A line holding a JSON `deviation` event whose `detail` contains "@", or a `run_start`
    event with an "@" in a `cannot_run` reason, is a finding of kind AT_SIGN [AD43, AD50, AD67].

    A missing path raises FileNotFoundError, so a typo can never read as "clean". When walking
    a directory, folders named in `skip_dirs` (.git, .venv, ...) are skipped.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    ids = identifiers_from(private)
    if raw_ids is None:
        raw_ids = raw_ids_under(DEFAULT_DATA_DIR if data_dir is None else data_dir)
    matcher = _Matcher(ids, raw_ids)
    hits: list[Hit] = []
    for path in paths:
        hits += _scan_path(Path(path), matcher, skip_dirs, display_root=None)
    return hits


# ---------------------------------------------------------------------------------------------
# Allow-lists (P1)
#
# Each public event is built from the allow-list of its type: the fields of its row in
# ARCHITECTURE's events table (v0.5), applied at every depth. A key outside an allow-list is
# dropped whatever it holds, and counted in the manifest under its event type and dotted path
# (list levels add nothing to a path; the keys of data-keyed mappings show as "*").

COMMON_FIELDS = ("type", "t_wall", "t_mono", "run_id", "seq")

# Top-level fields of every event type, after COMMON_FIELDS: the events table, less the fields
# in POLICY_DROPPED, which the export never publishes.
EVENT_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "run_start": (
        "arm", "model", "account_label", "plan_sha256", "protocol_sha256", "handler_sha256", "token_attempt",
        "driver_version", "simulate", "rates", "unpriced_types", "rates_sha256", "allowed_types",
        "worst_rate_usd_s", "settings", "bounds", "caps", "projected_worst_usd", "expected_usd",
        "code_sha256", "code_files", "commit", "freeze", "clock_offset_s", "interpreter", "globals",
        "rule_constants", "workers_max", "gates_skipped", "protocol_confirmatory_sha256", "slow_poll_seed",
        "cannot_run", "confirmation", "standing_sha256",
    ),
    "create_pending": ("name",),
    "endpoint_created": ("endpoint_id", "name", "resolved_by", "response_form"),
    "create_unknown": ("name", "resolution", "detail"),
    "endpoint_verified": (
        "endpoint_id", "ok", "problems", "cmd_ok", "env_keys", "payload_ok", "image_ok", "flashboot",
        "workers", "gpu", "scaling_ok", "type_ok", "registry_ok",
    ),
    "gap": (
        "episode", "target_s", "actual_s", "scheduled_from_wall", "end_source", "seen_lag_s", "host_sleep_s",
        "clock_step_s", "within_tolerance", "first_start",
    ),
    "submit_intent": ("job_seq", "episode", "role", "attempt", "submit_wall", "policy"),
    "submit_refused": ("job_seq", "episode", "attempt", "http_status"),
    "submit": (
        "job_seq", "episode", "role", "gap_target_s", "prompt_idx", "seed", "job_id", "submit_wall", "t_ans",
        "attempts", "policy",
    ),
    "status": ("job_id", "http_status", "body", "api_404"),
    "job_done": (
        "job_seq", "job_id", "status", "delay_ms", "exec_ms", "worker_id", "output", "failure", "error",
        "client_terminal_wall", "censored", "fate", "pickup_seen",
    ),
    "workers": (
        "endpoint_id", "http_status", "summary", "workers", "phase", "t_recv", "status_unreliable", "n_running",
    ),
    "spend": (
        "observed_usd", "job_usd", "worker_usd", "open_usd", "rounding_usd", "cap_usd", "basis", "exposure_usd",
        "credit_s", "pending_credit_s", "drain_reserve_usd", "reserve_left_usd", "steady_idle_usd", "unknown_fate",
        "polls", "failed_polls", "unreliable_polls", "over_max_polls", "final",
    ),
    "throttled": ("path", "wait_s", "action"),
    "deviation": ("kind", "detail", "worker_id", "endpoint_id", "episode", "body_type", "field"),
    "marker": ("marker_id", "reason", "account_label", "detail"),
    "stop": ("reason", "detail", "markers"),
    "teardown": (
        "endpoint_id", "steps", "deleted", "vanished", "proof", "drain_s", "attempts", "event_write_failures",
    ),
    "endpoint_deleted": ("endpoint_id", "deleted_wall", "proof"),
    "recovery_start": ("command", "accept_vanished", "accept_identity", "state_status", "ledger_status"),
    "run_end": (
        "status", "stop_reason", "teardown_ok", "clock_offset_s", "fingerprints", "worker_statuses",
        "status_unreliable_polls", "event_write_failures",
    ),
})
# Fields of the events table that never leave: the approval token and the create-body hashes
# are unsalted hashes over private values (the image ref, the salt id), and the create response
# is RunPod's whole endpoint object (P1).
POLICY_DROPPED: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "run_start": ("approval_token",),
    "create_pending": ("body_sha256",),
    "endpoint_created": ("body_sha256", "response"),
})

# The handler's output blocks (handler/bench_handler.py PROC_KEYS, JOB_KEYS and FAILURE_KEYS, v0.5
# keys included). The handler runs inside the GPU image and the key-holding process never loads
# it, so these are copies; a test keeps them equal to the handler's. Copies rather than a parse at
# export time, so that a field the handler adds stays out until this allow-list names it.
PROC_KEYS = (
    "proc_uuid", "pid", "boot_id", "worker_id",
    "proc_start_wall", "proc_start_boot_s",
    "pid1_start_boot_s", "pid1_cmdline", "euid", "cap_eff",
    "fs_root", "fs_weights",
    "gpu_name", "gpu_uuid_hash", "gpu_total_mem_gib",
    "python", "torch", "cuda", "runpod_sdk", "diffusers",
    "model_id", "model_kind", "output_size",
    "handler_sha256",
    "start_clock",
)
JOB_KEYS = (
    "jobs_served_before", "job_seq", "pickup_wall", "process_age_s",
    "since_prev_job_end_s", "prompt_idx", "seed",
    "generate_s", "classify_s", "encode_s", "first_inference",
    "peak_reserved_gib", "png_sha256", "png_bytes",
    "verdict", "score", "end_wall",
    "pickup_identity",
)
FAILURE_KEYS = (
    "type", "stage", "exc_type", "message",
    "proc_uuid", "jobs_served_before", "pickup_wall", "end_wall", "worker_id",
)
# The top level of a handler output: TOP_KEYS plus refresh_worker, the seventh key that cuda_fault
# and cuda_oom outputs carry when the runpod SDK leaves it in [HD1].
OUTPUT_KEYS = ("schema", "kind", "proc", "startup", "job", "failure", "refresh_worker")
# A worker row's fields: driver.WORKER_FIELDS (a copy, kept equal by a test, because the driver
# imports far more than an export needs).
WORKER_FIELDS = ("id", "status", "gpuTypeId", "dataCenterId", "startedAt", "uptimeSeconds", "isStale", "version")
# The query parameters api.billing_serverless sends, stored with each bill read.
BILL_QUERY_KEYS = ("serverlessId", "bucketSize", "startTime", "endTime", "lastN")

# Labels under which `dropped` counts what is not an event, or an event without a type.
BILL_LABEL = "bill"
NOT_AN_OBJECT = "(not a JSON object)"
NO_TYPE = "(no type)"
# Paths under BILL_LABEL in `dropped` that count whole stored files left out, not keys [AD82]: reads
# made under an identity mismatch, and any other file that is not <bills>/<account>/<read>.json.
BILL_IDENTITY_MISMATCH = "(read under an identity mismatch)"
BILL_OUTSIDE = "(file outside bills/<account>/)"


class _Spec:
    """How one value is published: kept, rewritten, or dropped (null) and counted."""

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        raise NotImplementedError


class _Leaf(_Spec):
    """A scalar or a list of scalars. Strings are scrubbed; a mapping found here has no allowed
    keys, so it becomes {} and each of its keys is counted."""

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        return pub.leaf(value, label, path)


@dataclass(frozen=True)
class _Fields(_Spec):
    """A mapping with a fixed set of keys; any other key is dropped and counted. A value that is
    not a mapping is dropped, except, with `json_text`, a JSON text holding one object (a handler
    output stored as text): it is filtered the same way and kept as compact JSON text."""

    fields: Mapping[str, _Spec]
    json_text: bool = False

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if value is None:
            return None
        if self.json_text and isinstance(value, str):
            decoded = _json_object(value)
            if decoded is not None:
                return _compact(self.filter(pub, decoded, label, path))
        if not isinstance(value, dict):
            pub.drop(label, path)
            return None
        return self.filter(pub, value, label, path)

    def filter(self, pub: _Publisher, value: Mapping[str, Any], label: str, path: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, item in value.items():
            spec = self.fields.get(key) if isinstance(key, str) else None
            if spec is None:
                pub.drop(label, _join(path, pub.key_name(key)))
                continue
            out[key] = spec.publish(pub, item, label, _join(path, key))
        return out


@dataclass(frozen=True)
class _Items(_Spec):
    """A list whose items all follow one spec."""

    item: _Spec

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if value is None:
            return None
        if not isinstance(value, list):
            pub.drop(label, path)
            return None
        return [self.item.publish(pub, entry, label, path) for entry in value]


@dataclass(frozen=True)
class _Keyed(_Spec):
    """A mapping whose keys are data (GPU type ids, file paths, body types): every key is kept,
    scrubbed like any text, and every value follows one spec."""

    value: _Spec

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if value is None:
            return None
        if not isinstance(value, dict):
            pub.drop(label, path)
            return None
        inner = _join(path, "*")
        return {pub.key_name(key): self.value.publish(pub, item, label, inner) for key, item in value.items()}


@dataclass(frozen=True)
class _Id(_Spec):
    """An id field: each string, or each string of a list, becomes its pseudonym, however short."""

    kind: str

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        return pub.id_value(self.kind, value, label, path)


class _GpuHash(_Spec):
    """proc.gpu_uuid_hash is re-keyed as HMAC(salt, value)[:16] (P1): the handler keys it only with
    the salt id, which the worker knows and RunPod could learn."""

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if value is None or value == "":
            return value
        if not isinstance(value, str):
            pub.drop(label, path)
            return None
        return pub.rekey(value)[:GPU_HASH_HEX]


class _Cmdline(_Spec):
    """proc.pid1_cmdline becomes [basename of its first argument] (P1): the later arguments may
    carry whatever a platform init process was started with."""

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if value is None:
            return None
        if not isinstance(value, list) or (value and not isinstance(value[0], str)):
            pub.drop(label, path)
            return None
        return [pub.scrubber.text(posixpath.basename(value[0]))] if value else []


class _ErrorValue(_Spec):
    """job_done.error and status.body.error: a mapping keeps FAILURE_KEYS; a string is kept,
    clipped to ERROR_TEXT_MAX characters. A string that holds one JSON object (a runpod SDK error
    object, say) is filtered like a mapping and kept as JSON text, so its keys cannot bypass the
    allow-list. Anything else is dropped."""

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            return _FAILURE.filter(pub, value, label, path)
        if isinstance(value, str):
            decoded = _json_object(value)
            if decoded is not None:
                return _compact(_FAILURE.filter(pub, decoded, label, path))
            return _clip(pub.scrubber.text(value), ERROR_TEXT_MAX)
        pub.drop(label, path)
        return None


class _BillQuery(_Spec):
    """A bill read's own query: the parameters api.billing_serverless sent. Older reads may store
    it as a query string, which is scrubbed like any text (its endpoint id is a known raw id)."""

    def publish(self, pub: _Publisher, value: Any, label: str, path: str) -> Any:
        if isinstance(value, str):
            return pub.scrubber.text(value)
        return _BILL_QUERY_FIELDS.publish(pub, value, label, path)


LEAF = _Leaf()


def _fields(names: Iterable[str], **special: _Spec) -> _Fields:
    """A fixed-key mapping: every name is a leaf unless `special` gives it its own spec."""
    names = tuple(names)
    unknown = set(special) - set(names)
    if unknown:
        raise ValueError(f"special specs for keys outside the allow-list: {sorted(unknown)}")
    return _Fields(MappingProxyType({name: special.get(name, LEAF) for name in names}))


_EP, _WK, _JOB = _Id("ep"), _Id("wk"), _Id("job")
_FAILURE = _fields(FAILURE_KEYS, proc_uuid=_Id("proc"), worker_id=_WK)
_PROC = _fields(
    PROC_KEYS, proc_uuid=_Id("proc"), boot_id=_Id("boot"), worker_id=_WK, gpu_uuid_hash=_GpuHash(),
    pid1_cmdline=_Cmdline(), start_clock=_fields(("wall", "boot_s", "uptime_s")),
)
_JOB_BLOCK = _fields(
    JOB_KEYS,
    pickup_identity=_fields(("pid", "boot_id", "proc_start_boot_s", "boot_s", "uptime_s", "wall", "mismatch"),
                            boot_id=_Id("boot")),
)
_STARTUP = _fields(
    ("t0", "phases", "residency"),
    t0=_fields(("wall", "mono", "boot")),
    phases=_Items(_fields(("name", "start_wall", "end_wall", "dur_s"))),
    residency=_fields(("files", "bytes", "resident_bytes", "fraction", "classifier_fraction", "valid", "reason",
                       "errors", "owner_uids")),
)
_OUTPUT_FIELDS = _fields(OUTPUT_KEYS, proc=_PROC, startup=_STARTUP, job=_JOB_BLOCK, failure=_FAILURE)
_OUTPUT = _Fields(_OUTPUT_FIELDS.fields, json_text=True)
_ERROR = _ErrorValue()
_STATUS_BODY = _fields(sorted(constants.STATUS_BODY_KEYS), id=_JOB, workerId=_WK, output=_OUTPUT, error=_ERROR)
_WORKER_ROW = _fields(WORKER_FIELDS, id=_WK)
_SUMMARY = _fields(sorted(constants.WORKERS_SUMMARY_KEYS))
_POLICY = _fields(("ttl", "executionTimeout"))
_BILL_QUERY_FIELDS = _fields(BILL_QUERY_KEYS, serverlessId=_EP)
_BILL_QUERY = _BillQuery()
_BILL_BODY = _fields(
    ("records", "metadata"),
    records=_Items(_fields(sorted(constants.BILLING_RECORD_KEYS), serverlessId=_EP)),
    metadata=_fields(
        sorted(constants.BILLING_METADATA_KEYS),
        query=_fields(("startTime", "endTime", "bucketSize", "serverlessId"), serverlessId=_EP),
        totals=_fields(("totalAmount", "gpuAmount", "cpuAmount", "diskAmount", "feeAmount")),
    ),
)


@lru_cache(maxsize=1)
def _event_specs() -> Mapping[str, _Fields]:
    """The allow-list of every event type, with its nested allow-lists.

    Built on first use because run_start's `settings` and `globals` take their keys from
    config's Arm and Global dataclasses (the public plan's own tables; `prompts` stays out, as
    the events table says). config is imported here, not at the top, so the scanner never needs it.
    """
    from s2zbench import config  # stdlib-only; deferred so that importing sanitize stays cheap

    settings = _fields(f.name for f in dataclasses.fields(config.Arm))
    global_names = [f.name for f in dataclasses.fields(config.Global) if f.name != "prompts"]
    nested: dict[str, dict[str, _Spec]] = {
        "run_start": {
            "rates": _Keyed(LEAF),
            "settings": settings,
            "bounds": _fields(("start_max_s", "run_max_s", "expected_start_s", "expected_run_s", "noop_max_s",
                               "margin")),
            "caps": _fields(("arm_cap_usd", "arm_remaining_usd", "global_remaining_usd", "cap_usd")),
            "code_files": _Keyed(LEAF),
            "freeze": _fields(("tag", "tag_commit", "protocol_sha256", "tag_code_sha256", "tag_code_files"),
                              tag_code_files=_Keyed(LEAF)),
            "interpreter": _fields(("executable", "version", "flags"),
                                   flags=_fields(("isolated", "no_site", "safe_path", "ignore_environment"))),
            "globals": _fields(global_names),
            "rule_constants": _fields((
                "uptime_lag_s", "start_allowance_s", "steady_idle_s", "pickup_stall_extra_s", "status_lost_s",
                "max_poll_gap_s", "idle_tolerance_s", "clock_slack_s", "cold_pull_initializing_s",
                "advance_window_s", "cold_pull_min_polls", "initializing_stretch_s",
            )),
            "cannot_run": _Items(_fields(("model", "reason"))),
        },
        "endpoint_created": {"endpoint_id": _EP},
        "endpoint_verified": {
            "endpoint_id": _EP,
            "workers": _fields(("min", "max", "idleTimeout")),
            "gpu": _fields(("pools", "excludedTypes", "count", "minCudaVersion", "allowedCudaVersions")),
        },
        "submit_intent": {"policy": _POLICY},
        "submit": {"job_id": _JOB, "policy": _POLICY},
        "status": {"job_id": _JOB, "body": _STATUS_BODY},
        "job_done": {"job_id": _JOB, "worker_id": _WK, "output": _OUTPUT, "failure": _FAILURE, "error": _ERROR},
        "workers": {"endpoint_id": _EP, "summary": _SUMMARY, "workers": _Items(_WORKER_ROW)},
        "deviation": {"worker_id": _WK, "endpoint_id": _EP},
        "stop": {"markers": _Items(_fields(("marker_id", "reason", "run_id")))},
        "teardown": {"endpoint_id": _EP, "steps": _Items(_fields(("step", "http_status", "ok", "t_wall")))},
        "endpoint_deleted": {"endpoint_id": _EP},
        "run_end": {"fingerprints": _Keyed(LEAF)},
    }
    return MappingProxyType({
        kind: _fields((*COMMON_FIELDS, *names), **nested.get(kind, {})) for kind, names in EVENT_FIELDS.items()
    })


_COMMON_ONLY = _fields(COMMON_FIELDS)


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _json_object(text: str) -> dict[str, Any] | None:
    """The object a JSON text holds, or None when it holds anything else, is not JSON, or nests
    past the parser's limit (such text is then treated as plain text)."""
    try:
        decoded = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _clip(text: str, limit: int) -> str:
    """At most `limit` characters. A cut inside a token drops the rest of that token too: half an
    id or address would no longer match the scanner, so it could slip through unrecognised."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    if not text[limit].isspace() and not head[-1].isspace():
        head = re.sub(r"\S+\Z", "", head)
    return head.rstrip()


class _Publisher:
    """Builds public objects from the allow-lists. Every string it keeps is scrubbed (image refs
    and digests become model keys, raw ids pseudonyms, home-folder paths <local>/<file name>);
    every key it drops is counted in `dropped[label][dotted path]`."""

    def __init__(self, scrubber: _Scrubber, salt: str) -> None:
        self.scrubber = scrubber
        self.salt = salt
        self.dropped: defaultdict[str, Counter[str]] = defaultdict(Counter)

    def event(self, record: Any) -> dict[str, Any] | None:
        """One event in public form, or None for a line that is not a JSON object."""
        if not isinstance(record, dict):
            self.drop(NOT_AN_OBJECT, "(line)")
            return None
        kind = record.get("type")
        spec = _event_specs().get(kind) if isinstance(kind, str) else None
        label = self.scrubber.text(kind) if isinstance(kind, str) else NO_TYPE
        out = (spec or _COMMON_ONLY).filter(self, record, label, "")
        if kind in ("stop", "marker") and record.get("reason") == "balance_drop" and isinstance(out, dict) \
                and "detail" in out:
            out["detail"] = BALANCE_DROP_DETAIL  # never the amounts [AD126]
        return out

    def bill(self, bill: _BillRead) -> dict[str, Any]:
        """The public form of one bill read: PUBLIC_BILL_KEYS only, the response allow-listed, and
        the private sha256 re-keyed as HMAC(salt, sha256) (P1): a plain hash of RunPod's raw text
        would confirm a guessed endpoint id."""
        doc = bill.document
        out = {
            "read_wall": self.leaf(doc.get("read_wall"), BILL_LABEL, "read_wall"),
            "run_id": self.leaf(doc.get("run_id"), BILL_LABEL, "run_id"),
            "endpoint_ids": self.id_value("ep", doc.get("endpoint_ids"), BILL_LABEL, "endpoint_ids"),
            "query": _BILL_QUERY.publish(self, doc.get("query"), BILL_LABEL, "query"),
            "response": _BILL_BODY.publish(self, doc.get("response"), BILL_LABEL, "response"),
            "raw_response_sha256": self.rekey(bill.raw_sha256.lower()) if bill.raw_sha256 else None,
        }
        for key in doc:
            if key not in PUBLIC_BILL_KEYS and key != "sha256":  # sha256 is re-keyed, not dropped
                self.drop(BILL_LABEL, self.key_name(key))
        return out

    def drop(self, label: str, path: str) -> None:
        self.dropped[label][path] += 1

    def key_name(self, key: Any) -> str:
        """A key as it may appear in the export: scrubbed, because a key can be data."""
        return self.scrubber.text(key) if isinstance(key, str) else str(key)

    def rekey(self, value: str) -> str:
        return _hmac_hex(self.salt, value)

    def leaf(self, value: Any, label: str, path: str) -> Any:
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if math.isfinite(value):
                return value
            self.drop(label, path)  # NaN and Infinity are not JSON
            return None
        if isinstance(value, str):
            return self.scrubber.text(value)
        if isinstance(value, list):
            return [self.leaf(item, label, path) for item in value]
        if isinstance(value, dict):
            for key in value:
                self.drop(label, _join(path, self.key_name(key)))
            return {}
        self.drop(label, path)
        return None

    def id_value(self, kind: str, value: Any, label: str, path: str) -> Any:
        if value is None or value == "":
            return value
        if isinstance(value, str):
            return self.scrubber.alias(kind, value)
        if isinstance(value, list):
            return [self.id_value(kind, item, label, path) for item in value]
        self.drop(label, path)
        return None


# ---------------------------------------------------------------------------------------------
# Public export


class _Scrubber:
    """Rewrites raw values into their public form. Every raw id gets exactly one pseudonym."""

    def __init__(self, ids: PrivateIds, raw_ids: Mapping[str, str]) -> None:
        self.salt = ids.salt
        self.index = _IdIndex(raw_ids)
        self.pseudonyms: dict[str, str] = {}
        owners: dict[str, str] = {}
        for low, (raw, kind) in self.index.entries.items():
            alias = pseudonym(ids.salt, kind, raw)
            if alias in owners:
                raise RuntimeError("two raw ids share a pseudonym; the export would merge them")
            owners[alias] = low
            self.pseudonyms[low] = alias
        self.images = [(_image_regex(image), image.path.lower(), image.model) for image in ids.images]
        self.digests = [
            (re.compile(r"(?:sha256:)?" + image.digest, re.IGNORECASE), image.digest, image.model)
            for image in ids.images
            if image.digest
        ]

    def text(self, value: str) -> str:
        for regex, needle, model in self.images:
            if needle in value.lower():
                value = regex.sub(lambda _m, model=model: model, value)
        for regex, digest, model in self.digests:
            if digest in value.lower():
                value = regex.sub(lambda _m, model=model: model, value)
        value = self._ids(value)
        if _HOME in value:
            value = _LOCAL_PATH.sub(_local_path, value)
        return value

    def alias(self, kind: str, raw: str) -> str:
        """The pseudonym of a value found in an id field ("by field name"). A raw id the index
        knows keeps its one pseudonym, so the field and any free text that names it agree; any
        other value, a short one included, is pseudonymised under the field's kind."""
        known = self.pseudonyms.get(raw.lower())
        return known if known is not None else pseudonym(self.salt, kind, raw)

    def _ids(self, value: str) -> str:
        spans = self.index.find(value)
        if not spans:
            return value
        pieces: list[str] = []
        pos = 0
        for start, end, low in spans:
            if start < pos:
                continue
            pieces += [value[pos:start], self.pseudonyms[low]]
            pos = end
        pieces.append(value[pos:])
        return "".join(pieces)


def _local_path(match: re.Match[str]) -> str:
    """A home-folder path becomes <local>/<file name>: the user and folder names are dropped."""
    rest = match.group(0).split("/")[3:]  # ["", "Users", <user>, *rest]
    name = rest[-1] if rest else ""
    return f"<local>/{name}" if name else "<local>"


@dataclass(frozen=True)
class _Plan:
    """What one export reads, and which part of it is published.

    `runs` and `bills` are every input (they feed the guards: the raw-id list, the production-id
    and foreign-endpoint checks, the scan); `exported_runs` and `exported_bills` leave out the
    calibration arm, and `exported_bills` holds counted reads only [AD82]. `bills_left_out` counts
    the other stored files outside the calibration arm by their `dropped` path
    (BILL_IDENTITY_MISMATCH, BILL_OUTSIDE). `torn` holds (run id, sidecars, fragments) per exported
    run, from the private run directories [AD95]. `settled_runs` and `first_e0_sha256` are the
    manifest's two outside facts.
    """

    runs: list[Path]
    bills: list[_BillRead]
    states: list[Any]
    exported_runs: list[Path]
    exported_bills: list[_BillRead]
    settled_runs: list[str]
    first_e0_sha256: str | None
    ledger_found: bool
    bills_left_out: Mapping[str, int] = field(default_factory=dict)
    torn: tuple[tuple[str, int, int], ...] = ()


def export_public(
    run_dirs: Iterable[str | os.PathLike[str]],
    bills_dir: str | os.PathLike[str] | None,
    out_dir: str | os.PathLike[str],
    private: Any,
    *,
    state_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Write the publishable dataset to out_dir and return its manifest (schema s2zb.public.v3).

    - Only events.jsonl is read from each run directory; API logs and any other file stay private.
    - (v0.5, P1) Every event is rebuilt from the allow-list of its type (EVENT_FIELDS and the
      nested lists in this module); every other key is dropped and counted in the manifest's
      `dropped` ({event type: {dotted path: count}}). run_start loses its approval_token,
      create_pending and endpoint_created their body_sha256, endpoint_created its response.
    - Endpoint, worker, job, template, process and boot ids become pseudonyms, by field name;
      gpu_uuid_hash is re-keyed as HMAC(salt, value)[:16], and pid1_cmdline keeps only the
      basename of its first argument. A platform error kept as text is clipped to 600 characters.
    - Image refs and digests become model keys. Home-folder paths become <local>/<file name>.
    - Every counted bill read, bills_dir/<account>/<read>.json, is written in its public form
      {read_wall, run_id, endpoint_ids, query, response (the parsed JSON object, allow-listed),
      raw_response_sha256}, ids pseudonymised, in its file name too. raw_response_sha256 is
      HMAC(salt, the private sha256).
    - (v0.5, AD82) A read made while the account identity did not match is never written: one
      stored under <account>/identity_mismatch/, or one marked "identity_ok": false. Neither is
      any other file below bills_dir outside <account>/. Each is counted in the manifest's
      `dropped` under "bill" (BILL_IDENTITY_MISMATCH, BILL_OUTSIDE). The checks below still read
      them.
    - (v0.5) Every run whose run_start.arm is constants.CALIBRATION_ARM (E0), or that a state
      file or the ledger records as one, is left out, and so is every bill of such a run, without
      a count. Pass the E0 run directories anyway: the manifest's
      first_e0_protocol_confirmatory_sha256 comes from the earliest of them (by run_start.t_wall)
      [AD2]. settled_runs lists the exported runs whose ledger bill.settled is true [AD20], from
      <data>/state/ledger.json beside state_dir.
    - (v0.5, AD95) The manifest's `torn` = {sidecars, fragments, by_run: {run id: {sidecars,
      fragments}}} counts each exported run's `.torn` sidecars and the fragments moved into them,
      in the private run directories, as analysis counts them. The sidecars are never exported.
    - manifest.json lists every other file with its SHA-256 and size.

    It refuses, writing nothing, when gates.simulate_flag_problems finds a problem (L4;
    SimulateFlagMismatch), when a production id appears as a benchmark id, when an endpoint id in
    the events or bills is not in any run state file's `created` list (the bench allow-list;
    ForeignEndpoint), when a bill's response does not parse or match its sha256, or when a bill's
    identity_ok is neither true nor false.

    The export is built and scanned in a staging folder under <data>/state/ (git-ignored), next
    to the run state folder. If the scan finds anything (an "@" in owner free text included),
    the staging folder is deleted, out_dir is left exactly as it was, and ExportLeak is raised.
    out_dir is replaced only if it is empty or holds an earlier export, never if it overlaps an
    input, and it must be on the same filesystem as <data>/state/. state_dir is the run state
    folder; it defaults to <data>/state/runs next to the run directories (or the bills folder).
    """
    ids = identifiers_from(private)
    runs = [Path(d) for d in run_dirs]
    for run in runs:
        if not (run / "events.jsonl").is_file():
            raise FileNotFoundError(f"{run} has no events.jsonl")
    _refuse_simulate_flags(runs)
    bills_root = Path(bills_dir) if bills_dir is not None else None
    bills = _load_bills(bills_root)
    if not runs and not bills:
        raise ValueError("nothing to export: no run directories and no bills")
    state = Path(state_dir) if state_dir is not None else _default_state_dir(runs, bills_root)
    plan = _plan_export(runs, bills, _load_states(state), state)
    raw = _raw_ids(plan.runs, plan.states, plan.bills)
    _refuse_production_ids(raw, ids)
    _refuse_foreign_endpoints(plan.runs, plan.bills, _bench_endpoints(plan.states))
    out = Path(out_dir)
    _check_out_dir(out, [p for p in (*runs, bills_root, state) if p is not None])
    publisher = _Publisher(_Scrubber(ids, raw), ids.salt)
    scratch = _scratch_folder(state, out)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=scratch))
    try:
        manifest = _build(staging, plan, publisher)
        hits = _scan_path(staging, _Matcher(ids, raw), frozenset(), display_root=out.as_posix())
        if hits:
            raise ExportLeak(hits)
        _swap_into_place(staging, out, scratch)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _refuse_simulate_flags(runs: list[Path]) -> None:
    """L4: stop before anything is read further when a simulated run sits inside the real data
    folder or a real run outside it, so simulated data can never be published as real.

    The export's inputs are always private run data, never a public export (one has no run
    state, so it could not pass the allow-list), so public_export stays false here.
    """
    problems = _simulate_flag_problems(runs, real=REAL_DATA_DIR, public_export=False)
    if problems:
        listed = "\n".join(f"  {problem}" for problem in problems)
        raise SimulateFlagMismatch(f"public export refused by the simulate-flag check (L4):\n{listed}")


def _simulate_flag_problems(run_dirs: list[Path], *, real: Path, public_export: bool) -> list[str]:
    """gates.simulate_flag_problems, which owns the rule. Imported here rather than at the top so
    that the scanner never loads gates (and its imports), and so that no import cycle can form if
    gates reads PUBLIC_SCHEMA from this module."""
    from s2zbench import gates

    return list(gates.simulate_flag_problems(run_dirs, real=real, public_export=public_export))


def _default_state_dir(runs: list[Path], bills: Path | None) -> Path | None:
    if runs:
        return runs[0].resolve().parent.parent / "state" / "runs"
    if bills is not None:
        return bills.resolve().parent / "state" / "runs"
    return None


def _state_root(state: Path) -> Path:
    """<data>/state/ for a run state folder <data>/state/runs (or the folder itself)."""
    return state.parent if state.name == "runs" else state


def _plan_export(runs: list[Path], bills: list[_BillRead], states: list[Any], state: Path | None) -> _Plan:
    """Split the inputs into what is published and what only feeds the checks, and gather the
    manifest's two outside facts, the stored bill files left out [AD82] and the torn counts [AD95].

    A calibration-arm bill is left out whatever its place, and nothing counts it [AD52]. Of the
    other stored files only counted reads are published; the rest are counted by their place."""
    ledger = _read_ledger(_state_root(state) / "ledger.json") if state is not None else None
    starts = {run: _first_run_start(run) for run in runs}
    e0_runs = _calibration_runs(starts, states, ledger)
    exported_runs = [run for run in runs if not _run_ids(run, starts[run]) & e0_runs]
    e0_endpoints = _calibration_endpoints(runs, starts, states, e0_runs)
    places = [(bill, _bill_place(bill)) for bill in bills]  # every flag checked, E0 reads included
    kept = [(bill, place) for bill, place in places if not _is_calibration_bill(bill, e0_runs, e0_endpoints)]
    exported_bills = [bill for bill, place in kept if place is None]
    left_out = Counter(place for _, place in kept if place is not None)
    settled = _settled_in_ledger(ledger)
    exported_ids = {_run_id(run, starts[run]) for run in exported_runs}
    return _Plan(
        runs=runs, bills=bills, states=states, exported_runs=exported_runs, exported_bills=exported_bills,
        settled_runs=sorted(exported_ids & settled), first_e0_sha256=_first_e0_sha256(starts),
        ledger_found=ledger is not None, bills_left_out=dict(sorted(left_out.items())),
        torn=tuple((_run_id(run, starts[run]), *_torn_counts(run)) for run in exported_runs),
    )


def _bill_place(bill: _BillRead) -> str | None:
    """None for a counted read (<account>/<read>.json without "identity_ok": false); otherwise the
    `dropped` path under which the file is counted when left out [AD82]: BILL_IDENTITY_MISMATCH
    for a read stored under <account>/identity_mismatch/ or marked identity_ok false (the folder
    decides whatever the flag says, as every reader reads only bills/*/*.json), BILL_OUTSIDE for
    any other file below the bills folder.

    An identity_ok that is neither true nor false refuses the export: the reader cannot tell
    whether the read counts, and guessing would publish a read the analysis skipped, or the
    reverse."""
    flag = bill.document.get(IDENTITY_OK_KEY, True)
    if not isinstance(flag, bool):
        raise ValueError(f"bill {'/'.join(bill.rel_parts)}: {IDENTITY_OK_KEY} must be true or false, so it is "
                         "unknown whether the read counts; nothing was written")
    parts = bill.rel_parts
    if flag is False or (len(parts) == 3 and parts[1] == IDENTITY_MISMATCH_DIR):
        return BILL_IDENTITY_MISMATCH
    return None if len(parts) == 2 else BILL_OUTSIDE


def _torn_counts(run: Path) -> tuple[int, int]:
    """(sidecars, fragments) of one private run directory [L3, AD95]: its `.torn` sidecars
    (jsonl.torn_sidecars) and the fragments moved into them, one header line each (a JSON object
    with an "offset"), counted as analysis counts them from the files. Unreadable files and lines
    count no fragment."""
    sidecars = torn_sidecars(run)
    fragments = 0
    for sidecar in sidecars:
        try:
            lines = sidecar.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                header = json.loads(line)
            except (ValueError, RecursionError):
                continue
            fragments += isinstance(header, dict) and "offset" in header
    return len(sidecars), fragments


def _first_run_start(run: Path) -> dict[str, Any] | None:
    return next((event for event in _events(run) if event.get("type") == "run_start"), None)


def _run_id(run: Path, start: Mapping[str, Any] | None) -> str:
    """A run's id: its run_start's run_id, else its directory's name (the two are equal)."""
    value = start.get("run_id") if start is not None else None
    return value if isinstance(value, str) and value else run.name


def _run_ids(run: Path, start: Mapping[str, Any] | None) -> set[str]:
    return {run.name, _run_id(run, start)}


def _is_calibration_arm(value: Any) -> bool:
    return isinstance(value, str) and value.strip().upper() == constants.CALIBRATION_ARM


def _calibration_runs(starts: Mapping[Path, dict[str, Any] | None], states: Iterable[Any],
                      ledger: Mapping[str, Any] | None) -> set[str]:
    """Run ids of the calibration arm. Any record that says E0 is enough (run_start, state file or
    ledger), so a run is left out when the sources disagree, never published by mistake."""
    found: set[str] = set()
    for run, start in starts.items():
        if start is not None and _is_calibration_arm(start.get("arm")):
            found |= _run_ids(run, start)
    records = [*states, *(ledger.get("runs", []) if ledger is not None else [])]
    for record in records:
        if isinstance(record, Mapping) and _is_calibration_arm(record.get("arm")):
            run_id = record.get("run_id")
            if isinstance(run_id, str) and run_id:
                found.add(run_id)
    return found


def _calibration_endpoints(runs: list[Path], starts: Mapping[Path, dict[str, Any] | None], states: Iterable[Any],
                           e0_runs: set[str]) -> set[str]:
    """Lower-cased endpoint ids of calibration runs, so that a bill naming one is left out even
    when its run_id is missing."""
    found: set[str] = set()
    for state in states:
        run_id = state.get("run_id") if isinstance(state, Mapping) else None
        if isinstance(run_id, str) and run_id in e0_runs:
            found |= _bench_endpoints([state])
    for run in runs:
        if _run_ids(run, starts[run]) & e0_runs:
            found |= {raw.lower() for event in _events(run)
                      for kind, raw in _id_fields(event, _origin(event)) if kind == "ep"}
    return found


def calibration_bills(run_dirs: Iterable[str | os.PathLike[str]], bills_dir: str | os.PathLike[str] | None,
                      state_dir: str | os.PathLike[str] | None = None) -> set[Path]:
    """[AD147] The stored bill files below bills_dir that the public export leaves out as the
    calibration arm's (E0), by the export's own rule (_plan_export): a bill whose run_id is an E0
    run's, or that names an E0 run's endpoint (_is_calibration_bill). E0 runs are known as the
    export knows them: from run_start.arm, the run state files and the ledger beside state_dir
    (default <data>/state/runs next to the run directories). `reconcile` and `report` leave these
    files out, so E0 never enters numbers.json and report over the export reproduces it. A file
    or a state source that cannot be read here is skipped (its own reader judges it, as before);
    the export itself refuses such inputs."""
    runs = [Path(d) for d in run_dirs]
    root = Path(bills_dir) if bills_dir is not None else None
    if root is None or not root.is_dir():
        return set()
    state = Path(state_dir) if state_dir is not None else _default_state_dir(runs, root)
    try:
        ledger = _read_ledger(_state_root(state) / "ledger.json") if state is not None else None
    except (OSError, ValueError):
        ledger = None
    try:
        states = _load_states(state)
    except (OSError, ValueError):
        states = []
    starts = {run: _first_run_start(run) for run in runs}
    e0_runs = _calibration_runs(starts, states, ledger)
    if not e0_runs:
        return set()
    e0_endpoints = _calibration_endpoints(runs, starts, states, e0_runs)
    found: set[Path] = set()
    for path in _json_files(root):
        try:
            bill = _read_bill(path, path.relative_to(root).parts)
        except (OSError, ValueError, RecursionError):
            continue
        if _is_calibration_bill(bill, e0_runs, e0_endpoints):
            found.add(path)
    return found


def _is_calibration_bill(bill: _BillRead, e0_runs: set[str], e0_endpoints: set[str]) -> bool:
    run_id = bill.document.get("run_id")
    if isinstance(run_id, str) and run_id in e0_runs:
        return True
    return any(kind == "ep" and raw.lower() in e0_endpoints for kind, raw in _bill_id_fields(bill.document))


def _first_e0_sha256(starts: Mapping[Path, dict[str, Any] | None]) -> str | None:
    """The earliest E0 run's run_start.protocol_confirmatory_sha256 (by t_wall), or None [AD2]."""
    e0 = [start for start in starts.values() if start is not None and _is_calibration_arm(start.get("arm"))]
    if not e0:
        return None
    first = min(e0, key=lambda s: (_finite_or_inf(s.get("t_wall")), str(s.get("run_id", ""))))
    value = first.get("protocol_confirmatory_sha256")
    return value if isinstance(value, str) else None


def _finite_or_inf(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return math.inf
    return float(value)


def _read_ledger(path: Path) -> dict[str, Any] | None:
    """The ledger as plain JSON, or None when there is none. Only `runs[].run_id`, `.arm` and
    `.bill.settled` are read; a file that is not a ledger stops the export."""
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path.name} is not valid JSON ({exc}); the export needs it for settled_runs") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("runs"), list):
        raise ValueError(f"{path.name} is not a ledger (no runs list); the export needs it for settled_runs")
    return doc


def _settled_in_ledger(ledger: Mapping[str, Any] | None) -> set[str]:
    """Run ids whose ledger bill.settled is exactly true (PROTOCOL 5.7)."""
    settled: set[str] = set()
    for record in ledger.get("runs", []) if ledger is not None else []:
        bill = record.get("bill") if isinstance(record, Mapping) else None
        if isinstance(bill, Mapping) and bill.get("settled") is True and isinstance(record.get("run_id"), str):
            settled.add(record["run_id"])
    return settled


def _refuse_production_ids(raw: Mapping[str, str], ids: PrivateIds) -> None:
    """A production id recorded as a benchmark id means a guard failed: stop, do not hide it."""
    production = {p.lower() for p in ids.production_ids}
    if any(value.lower() in production for value in raw):
        raise ValueError(
            "the raw data records a production endpoint id as a benchmark id; investigate before exporting"
        )


def _bench_endpoints(states: Iterable[Any]) -> set[str]:
    """The bench allow-list: lower-cased endpoint ids in the run state files' `created` lists."""
    allowed: set[str] = set()
    for state in states:
        created = state.get("created") if isinstance(state, dict) else None
        for entry in created if isinstance(created, list) else []:
            value = entry.get("endpoint_id") if isinstance(entry, dict) else entry
            if isinstance(value, str) and value:
                allowed.add(value.lower())
    return allowed


def _refuse_foreign_endpoints(runs: list[Path], bills: list[_BillRead], allowed: set[str]) -> None:
    """Fail closed: every endpoint id in the events and bills must be one the harness created.

    The deny-list only knows the endpoints the owner listed, so it can go stale; an endpoint the
    harness never made (another workload, or an account-wide bill read stored by mistake) must
    not be published even under a pseudonym. Every value in an endpoint-id field counts, however
    short, and the runs and bills the export leaves out count too. The message gives counts,
    never ids.
    """
    in_events = {
        raw.lower() for run in runs for event in _events(run)
        for kind, raw in _id_fields(event, _origin(event)) if kind == "ep"
    } - allowed
    in_bills = {
        raw.lower() for bill in bills for kind, raw in _bill_id_fields(bill.document) if kind == "ep"
    } - allowed
    if in_events or in_bills:
        raise ForeignEndpoint(
            f"public export refused: {len(in_events)} endpoint id(s) in the events and {len(in_bills)} in "
            "the bills are not in any run state file's created list, the allow-list of endpoints this "
            "harness made. Nothing was written; find out where they came from before exporting."
        )


def _check_out_dir(out: Path, inputs: Iterable[Path]) -> None:
    """The export replaces out_dir wholesale, so it must not be or contain raw data, or anything
    other than an earlier export."""
    target = out.resolve()
    for source in inputs:
        src = source.resolve()
        if target == src or target in src.parents or src in target.parents:
            raise ValueError(f"output directory {out} overlaps the input {source}; use a separate folder such as data/public")
    if target.exists():
        if not target.is_dir():
            raise ValueError(f"{out} exists and is not a directory")
        if any(target.iterdir()) and not _is_public_export(target):
            raise ValueError(f"{out} exists and does not hold an earlier public export; refusing to replace it")


def _is_public_export(folder: Path) -> bool:
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and manifest.get("schema") in REPLACEABLE_SCHEMAS


def _scratch_folder(state: Path | None, out: Path) -> Path:
    """<data>/state/, where the export builds, scans and swaps its folders.

    git ignores it, so an interrupted export can never leave pseudonymised but unscanned files
    where `git add` would pick them up. It must share a filesystem with out_dir, so that moving
    the finished export into place is a rename.
    """
    if state is None:
        raise ValueError("no run state folder: the export needs it for its allow-list and its staging folder")
    scratch = _state_root(state)
    scratch.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if scratch.stat().st_dev != out.parent.stat().st_dev:
        raise ValueError(f"{out} is not on the same filesystem as {scratch}; choose an output folder on that disk")
    return scratch


def _build(staging: Path, plan: _Plan, publisher: _Publisher) -> dict[str, Any]:
    files = _write_runs(staging, plan.exported_runs, publisher) + _write_bills(staging, plan.exported_bills, publisher)
    for place, count in plan.bills_left_out.items():  # whole stored files left out [AD82]
        publisher.dropped[BILL_LABEL][place] += count
    run_names = [publisher.scrubber.text(run.name) for run in plan.exported_runs]
    manifest = _manifest(staging, files, run_names, plan, publisher)
    _write(staging / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return manifest


def _write_runs(staging: Path, runs: list[Path], publisher: _Publisher) -> list[str]:
    written: list[str] = []
    for run in runs:
        rel = f"runs/{publisher.scrubber.text(run.name)}/events.jsonl"
        if rel in written:
            raise ValueError(f"two run directories are both named {run.name}")
        events = (publisher.event(record) for record in read_jsonl(run / "events.jsonl"))
        _write(staging / rel, "".join(_jsonl_line(event) + "\n" for event in events if event is not None))
        written.append(rel)
    return written


def _write_bills(staging: Path, bills: list[_BillRead], publisher: _Publisher) -> list[str]:
    written: list[str] = []
    for bill in bills:
        rel = "/".join(["bills", *(publisher.scrubber.text(part) for part in bill.rel_parts)])
        text = json.dumps(publisher.bill(bill), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        _write(staging / rel, text + "\n")
        written.append(rel)
    return written


def _manifest(staging: Path, files: list[str], runs: list[str], plan: _Plan, publisher: _Publisher) -> dict[str, Any]:
    """manifest.json. Apart from the two outside facts [AD52] (settled_runs and
    first_e0_protocol_confirmatory_sha256), everything here describes the exported runs, bills
    and the rules applied to them: nothing counts or names a run the export left out. `torn`
    [AD95] counts the exported runs' sidecars in the private data, which the export never copies."""
    entries = []
    for rel in sorted(files):
        data = (staging / rel).read_bytes()
        entries.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    notes = [
        "every endpoint id in the export is one the harness created and recorded in its run state",
        "each event keeps only the fields of its type's allow-list (ARCHITECTURE v0.5, sanitize); "
        "every other key was dropped and is counted under 'dropped' by event type and dotted path",
        "runs of the calibration arm (E0) and their bills are never exported",
        "only counted bill reads (bills/<account>/<read>.json) are exported: a read made while the account "
        "identity did not match counts for nothing and is left out, and so is any other file below the bills "
        f"folder; each is counted under dropped['{BILL_LABEL}'] as '{BILL_IDENTITY_MISMATCH}' or "
        f"'{BILL_OUTSIDE}'",
        "torn counts each exported run's .torn sidecars and the fragments moved into them in the private data; "
        "the sidecars are never exported, so analysis reads these counts from here",
    ]
    if not plan.ledger_found:
        notes.append("no ledger was found beside the run state folder, so settled_runs is empty")
    return {
        "schema": PUBLIC_SCHEMA,
        "generator": f"s2zbench.sanitize {__version__}",
        "pseudonyms": {
            "form": "<kind>-<first 10 hex digits of HMAC-SHA256(private salt, raw id)>",
            "kinds": dict(ID_KINDS),
        },
        "dropped": {label: dict(sorted(paths.items())) for label, paths in sorted(publisher.dropped.items())},
        "policy_dropped": {kind: list(names) for kind, names in POLICY_DROPPED.items()},
        "replaced": [
            "image references and digests -> model keys",
            "home-folder paths -> <local>/<file name>",
            "proc.gpu_uuid_hash -> the first 16 hex digits of HMAC-SHA256(private salt, value)",
            "proc.pid1_cmdline -> [basename of its first argument]",
            "a platform error kept as text -> clipped to 600 characters",
            "each bill's response text -> the parsed JSON object, allow-listed, ids pseudonymised",
            "each bill's sha256 -> raw_response_sha256 = HMAC-SHA256(private salt, that sha256)",
            "every file in a run directory other than events.jsonl, including the API log -> not exported",
        ],
        "notes": notes,
        "runs": sorted(runs),
        "files": entries,
        "settled_runs": [publisher.scrubber.text(run_id) for run_id in plan.settled_runs],
        "first_e0_protocol_confirmatory_sha256": plan.first_e0_sha256,
        "torn": _torn_entry(plan.torn, publisher),
    }


def _torn_entry(torn: Iterable[tuple[str, int, int]], publisher: _Publisher) -> dict[str, Any]:
    """manifest.torn [AD95]: {sidecars, fragments, by_run: {run id as the export names it:
    {sidecars, fragments}}}, every exported run listed (zeros included), totals over them."""
    by_run: dict[str, dict[str, int]] = {}
    for run_id, sidecars, fragments in torn:
        name = publisher.scrubber.text(run_id)
        if name in by_run:
            raise ValueError(f"two exported run directories carry the run id {name}; their torn counts would merge")
        by_run[name] = {"sidecars": sidecars, "fragments": fragments}
    return {
        "sidecars": sum(entry["sidecars"] for entry in by_run.values()),
        "fragments": sum(entry["fragments"] for entry in by_run.values()),
        "by_run": dict(sorted(by_run.items())),
    }


def _jsonl_line(record: Any) -> str:
    """The same serialisation as jsonl.JsonlLog, written in one go rather than fsynced per line;
    NaN and Infinity are refused, because published files must parse everywhere."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _swap_into_place(staging: Path, out: Path, scratch: Path) -> None:
    """Move the scanned staging folder to out. An earlier export is parked in the scratch folder
    and removed only once the new one is in place; if the move fails it is put back, and if even
    that fails it stays parked there rather than being deleted."""
    if not out.exists():
        staging.rename(out)
        return
    holder = Path(tempfile.mkdtemp(prefix=PREVIOUS_PREFIX, dir=scratch))
    parked = holder / out.name
    try:
        out.rename(parked)
    except OSError:
        holder.rmdir()
        raise
    try:
        staging.rename(out)
    except OSError:
        parked.rename(out)
        holder.rmdir()
        raise
    shutil.rmtree(holder)


# ---------------------------------------------------------------------------------------------
# Command line


def load_private_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read private/private.toml as a plain dict, the shape identifiers_from() expects."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"no private config at {file}; create it with: uv run python -m s2zbench.driver init-private")
    with open(file, "rb") as fh:
        return tomllib.load(fh)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m s2zbench.sanitize", description="Pseudonyms, the identifier scanner and the public export."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("scan", "scan files or folders for identifiers"), ("export", "write the public dataset")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--private", type=Path, default=DEFAULT_PRIVATE, help="private config (TOML)")
        sub.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="data folder with raw/, bills/, state/")
        if name == "scan":
            sub.add_argument("paths", nargs="*", type=Path, help="files or folders (default: <data>/public)")
        else:
            sub.add_argument("--runs", nargs="*", default=None, help="run ids or run folders (default: all)")
            sub.add_argument("--out", type=Path, default=None, help="output folder (default: <data>/public)")
    return parser


def _cmd_scan(args: argparse.Namespace, private: dict[str, Any]) -> int:
    hits = scan(args.paths or [args.data / "public"], private, data_dir=args.data)
    for hit in hits:
        sys.stdout.write(f"{hit}\n")
    sys.stdout.write(f"{len(hits)} identifier(s) found\n" if hits else "clean: no identifiers found\n")
    return 1 if hits else 0


def _cmd_export(args: argparse.Namespace, private: dict[str, Any]) -> int:
    data: Path = args.data
    every = run_dirs_under(data / "raw")
    if args.runs:
        chosen = [_resolve_run(value, data) for value in args.runs]
        # The E0 runs are read (never exported) for the manifest's first E0 hash [AD2], so a
        # subset export carries the same value as a full one.
        runs = list(dict.fromkeys([*chosen, *(run for run in every if _is_calibration_run(run))]))
    else:
        runs = every
    out = args.out if args.out is not None else data / "public"
    manifest = export_public(runs, data / "bills", out, private, state_dir=data / "state" / "runs")
    sys.stdout.write(f"wrote {len(manifest['files'])} file(s) and manifest.json to {out}; the scan is clean\n")
    left_out = manifest["dropped"].get(BILL_LABEL, {})
    if left_out.get(BILL_IDENTITY_MISMATCH):
        sys.stdout.write(f"left out {left_out[BILL_IDENTITY_MISMATCH]} bill read(s) made while the account identity "
                         "did not match: they count for nothing (AD82)\n")
    if left_out.get(BILL_OUTSIDE):
        sys.stdout.write(f"left out {left_out[BILL_OUTSIDE]} file(s) below the bills folder that are not "
                         "bills/<account>/<read>.json\n")
    return 0


def _is_calibration_run(run: Path) -> bool:
    start = _first_run_start(run)
    return start is not None and _is_calibration_arm(start.get("arm"))


def _resolve_run(value: str, data: Path) -> Path:
    for candidate in (Path(value), data / "raw" / value):
        if (candidate / "events.jsonl").is_file():
            return candidate
    raise FileNotFoundError(f"no run directory with events.jsonl for {value!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """Exit status: 0 clean, 1 identifiers found (nothing exported), 2 usage or config error."""
    args = _parser().parse_args(argv)
    try:
        private = load_private_file(args.private)
        return _cmd_scan(args, private) if args.command == "scan" else _cmd_export(args, private)
    except ExportLeak as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

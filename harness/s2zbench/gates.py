"""Refusals that are not request guards (ARCHITECTURE "gates.py (v0.5, new)").

The request guards (`guards.Guard`, the account guard, the spend guard) stand in front of every
API call. The gates here decide whether a command may start at all, and on what evidence:
- process integrity and the launcher [H4, AD23]: a keyed command (and `plan`) runs only as
  `bin/s2zb`, in an isolated interpreter whose environment, import machinery and loaded modules
  are the stock ones;
- the data folder, the config pins and the ledger cross-checks [L4, H2]: keyed commands use only
  the real `data/`, `config/plan.toml` and `private/private.toml`, and the ledger agrees with every
  run's state file and events;
- code provenance and the freezes [H3, ST3, AD1, AD2]: the code fingerprint, HEAD read from
  `.git` by plain file reads, a hardened git for `plan`, the confirmatory tag and hash file;
- the typed confirmation on /dev/tty [H2] (an attention check, not a security control), or the
  owner's standing approval in its place [AD162];
- the run lock [T6];
- the arm gates, the preview gate and the pilot-repeat refusal [ST4, AD16, AD18, AD43, AD47, AD58,
  AD62], and catalog price plausibility [L7];
- the production reserve and snapshot [L9, L10, AD14], the account identity hash [T4.5], the clock
  offset [A4] and best-effort notifications [L8].

Every refusal raises `GateRefused(gate, message)`; functions named `*_problems` return the
problems instead, for the driver to refuse on (or print). Messages name what failed; they never
carry key material, environment values or production endpoint ids.

Standard library plus `constants`, `keys` (the clean-environment backstop) and `jsonl` (events
reads and durable writes). `api`, `config` and `guards` are imported for type hints only: their
objects arrive as arguments, so importing this module loads nothing else (ARCHITECTURE principle
5). Two exceptions import `guards` when called. The gates that judge runs by their state import it
for its `RunState` class, and refuse anything that is not a RunState from
`guards.load_all_states` (a state-file mapping included) with a TypeError, so the RunState methods
decide and no second copy of a guards rule lives here [AD100]. The production snapshot imports it
for its deny-list fold, for the same reason [AD136].
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import hmac
import importlib.machinery
import json
import math
import os
import pwd
import re
import stat
import subprocess
import sys
import sysconfig
import types
import zipimport
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from s2zbench import constants, jsonl, keys

if TYPE_CHECKING:  # types only: the objects arrive as arguments
    from s2zbench import api, config, guards  # noqa: F401

PathLike = str | os.PathLike[str]


# =============================================================================================
# Errors


class GateRefused(Exception):
    """A gate refused. `gate` is a short name ("process", "data_dir", "pins", "ledger", "freeze",
    "provenance", "confirm", "lock", "arm_gate", "preview", "price", "reserve", "clock"); str() is
    the message the driver prints before exiting EXIT_REFUSED (inside preflight it becomes
    PreflightFailed instead)."""

    def __init__(self, gate: str, message: str) -> None:
        super().__init__(gate, message)
        self.gate = gate
        self.message = message

    def __str__(self) -> str:
        return self.message


class RunLocked(GateRefused):
    """Another process holds the run's lock (a run, `teardown --run`, `bills` or `ack`) [T6]."""


class GitFailed(GateRefused):
    """The hardened git could not run, or exited non-zero (`returncode` None when it never ran)."""

    def __init__(self, gate: str, message: str, returncode: int | None = None) -> None:
        super().__init__(gate, message)
        self.returncode = returncode


# =============================================================================================
# Small helpers


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_LIST_LIMIT = 20

# The pilot arm that is not the calibration arm (E1).
PILOT_ARM = sorted(constants.PILOT_ARMS - {constants.CALIBRATION_ARM})[0]


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """A field of a mapping (a JSON record) or an attribute of an object (a dataclass)."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _same_arm(a: Any, b: Any) -> bool:
    """Arm ids compare case-blind, as the ledger's do: a case slip must not open or shut a gate."""
    return isinstance(a, str) and isinstance(b, str) and a.strip().casefold() == b.strip().casefold()


def _names(items: Iterable[str]) -> str:
    """A short, sorted list for a message: names only, at most _LIST_LIMIT of them."""
    names = sorted(set(items))
    shown = ", ".join(names[:_LIST_LIMIT])
    if len(names) > _LIST_LIMIT:
        shown += f" and {len(names) - _LIST_LIMIT} more"
    return shown


def _real(path: Any) -> str | None:
    try:
        return os.path.realpath(os.fspath(path))
    except TypeError:
        return None


def _under(path: str, directory: str) -> bool:
    """True when `path` is `directory` or lies inside it (both already real paths)."""
    try:
        return os.path.commonpath([path, directory]) == directory
    except ValueError:
        return False


def _file_sha256(path: PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _valid_run_id(run_id: Any) -> bool:
    return isinstance(run_id, str) and _RUN_ID.fullmatch(run_id) is not None


def deviations_sha256(root: PathLike) -> str | None:
    """SHA-256 of `<root>/DEVIATIONS.md`, None when the file is absent [AD1].

    The report records it (`code.deviations_sha256`); no freeze check ever hashes the file.
    """
    path = Path(root) / "DEVIATIONS.md"
    return _file_sha256(path) if path.is_file() else None


# =============================================================================================
# Process integrity [H4, AD23]


STOCK_PATH_HOOK_QUALNAME = "FileFinder.path_hook.<locals>.path_hook_for_FileFinder"
_PY_LINE = re.compile(r"^PY='([^']*)'$")
_BOOTSTRAP_LINE = re.compile(r"^BOOTSTRAP='([^']*)'$")
_PROXY_VARS = frozenset({"HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"})
_CA_VARS = frozenset({"SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"})
_LAUNCHER_ARGS = ["-I", "-S", "-c"]
# python.org's 3.12 framework stub, <dir>/Python.framework/Versions/3.12/bin/python3.12, execs the one
# interpreter <dir>/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python
# (process check 3 [AD98]).
FRAMEWORK_DIR = "Python.framework"
FRAMEWORK_VERSION = "3.12"
FRAMEWORK_STUB = f"python{FRAMEWORK_VERSION}"
FRAMEWORK_APP_PARTS = ("Resources", "Python.app", "Contents", "MacOS", "Python")
# Python 3.12's typing registers these two names in sys.modules: classes, not modules, without a
# spec (process check 7 [AD98]).
TYPING_ALIASES = frozenset({"typing.io", "typing.re"})

# Commands whose process check refuses instead of warning: the keyed commands, and `plan`, which
# establishes code provenance [AD23]. `status` is keyed only with --live.
PROCESS_REFUSING_COMMANDS = frozenset({"plan", "preflight", "run", "teardown", "bills"})


@dataclass(frozen=True)
class ProcessFacts:
    """What the process checks look at; the driver's Runtime builds it, tests inject it [H4].

    `stdlib_dirs` holds sysconfig's `stdlib` and `platstdlib` and `<stdlib>/lib-dynload` as real
    paths; `launcher` is `root/bin/s2zb`.
    """

    flags: Any
    modules: Mapping[str, Any]
    environ: Mapping[str, str]
    executable: str
    orig_argv: Sequence[str]
    meta_path: Sequence[Any]
    path_hooks: Sequence[Any]
    sys_path: Sequence[Any]
    root: Path
    stdlib_dirs: tuple[str, ...]
    launcher: Path


def read_process_facts(root: PathLike) -> ProcessFacts:
    """ProcessFacts of this process, read from sys, os and sysconfig (the driver's default)."""
    paths = sysconfig.get_paths()
    stdlib = paths["stdlib"]
    dirs: list[str] = []
    for directory in (stdlib, paths["platstdlib"], os.path.join(stdlib, "lib-dynload")):
        real = os.path.realpath(directory)
        if real not in dirs:
            dirs.append(real)
    root_path = Path(root)
    return ProcessFacts(
        flags=sys.flags, modules=dict(sys.modules), environ=dict(os.environ), executable=sys.executable,
        orig_argv=list(getattr(sys, "orig_argv", [])), meta_path=list(sys.meta_path),
        path_hooks=list(sys.path_hooks), sys_path=list(sys.path), root=root_path, stdlib_dirs=tuple(dirs),
        launcher=root_path / "bin" / "s2zb",
    )


def launcher_constants(path: PathLike) -> tuple[str, str]:
    """(PY, BOOTSTRAP) from the launcher's lines `PY='…'` and `BOOTSTRAP='…'` [H4].

    The PY line is the launcher's only override point, so the checks read the interpreter and
    the bootstrap from the launcher itself rather than from a second copy. A missing or repeated
    line raises GateRefused("process").
    """
    try:
        with open(path, encoding="utf-8", newline="") as fh:  # no newline translation: read it as sh does
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise GateRefused("process", f"the launcher bin/s2zb cannot be read ({type(exc).__name__})") from None
    lines = text.split("\n")
    py = [m.group(1) for line in lines if (m := _PY_LINE.match(line)) is not None]
    bootstrap = [m.group(1) for line in lines if (m := _BOOTSTRAP_LINE.match(line)) is not None]
    for name, found in (("PY", py), ("BOOTSTRAP", bootstrap)):
        if len(found) != 1:
            raise GateRefused("process", f"the launcher bin/s2zb must hold exactly one line {name}='...', "
                                         f"found {len(found)}")
    return py[0], bootstrap[0]


def process_problems(facts: ProcessFacts) -> list[str]:
    """Every reason this process may not hold a key; empty when it may [H4].

    Each problem names what failed, never a value. The checks, in ARCHITECTURE's order: the
    interpreter flags; the interpreter; the launcher's command line; the environment allow-list
    (DYLD_* named explicitly); the stock import machinery; sys.path (the root never on it
    [AD131]); every loaded module's origin; and two backstops (no module file or
    standard-library-named directory in the root, and the bootstrap's scan of s2zbench/ and
    handler/ [AD131], so nothing could shadow an import; and no credential, proxy or CA-override
    variable).
    """
    problems: list[str] = []
    root = Path(facts.root)
    root_real = os.path.realpath(root)
    problems.extend(_flag_problems(facts.flags))
    problems.extend(_launcher_problems(facts, root_real))
    names = sorted(str(name) for name in facts.environ)
    outside = [name for name in names if name not in constants.ALLOWED_ENV_KEYS]
    if outside:
        problems.append("environment variables outside the launcher's allow-list are set: " + _names(outside))
    dyld = [name for name in names if name.upper().startswith("DYLD_")]
    if dyld:
        problems.append("DYLD_* variables are set: " + _names(dyld))
    problems.extend(_import_machinery_problems(facts.meta_path, facts.path_hooks))
    problems.extend(_sys_path_problems(facts.sys_path, root_real))
    foreign = _foreign_modules(facts.modules, facts.stdlib_dirs, root)
    if foreign:
        problems.append("modules were loaded from outside the standard library and s2zbench: " + _names(foreign))
    problems.extend(_root_shadow_problems(root))
    problems.extend(package_tree_problems(root))
    try:
        keys.assert_clean_environment(facts.environ)
    except keys.UnsafeEnvironment as exc:
        problems.append(str(exc))
    proxies = [name for name in names if name.upper() in _PROXY_VARS | _CA_VARS]
    if proxies:
        problems.append("proxy or certificate-override variables are set: " + _names(proxies))
    return problems


def check_process(facts: ProcessFacts, *, keyed: bool) -> list[str]:
    """Keyed: raise GateRefused("process") listing every problem. Offline: return the problems,
    for the driver to print as warnings.

    `plan` passes keyed=True [AD23]: it establishes code provenance (the token binds the code
    hash and the commit), so it refuses like a keyed command and runs only through bin/s2zb.
    """
    problems = process_problems(facts)
    if keyed and problems:
        raise GateRefused("process", "refused: the process checks failed (keyed commands and plan run only as "
                                     "bin/s2zb <command>): " + "; ".join(problems))
    return problems


def process_check_refuses(command: str, *, live: bool = False) -> bool:
    """Whether `command`'s process check refuses (True) or only warns (False) [H4, AD23].

    The keyed commands and `plan` refuse; `status` refuses only with --live (it then reads keys);
    every other offline command warns.
    """
    return command in PROCESS_REFUSING_COMMANDS or (command == "status" and live)


def _flag_problems(flags: Any) -> list[str]:
    problems = []
    for name in ("isolated", "no_site", "ignore_environment"):
        if getattr(flags, name, 0) != 1:
            problems.append(f"python was started without sys.flags.{name} (run the command as bin/s2zb <command>)")
    if getattr(flags, "safe_path", False) is not True:
        problems.append("python was started without sys.flags.safe_path (run the command as bin/s2zb <command>)")
    return problems


def _launcher_problems(facts: ProcessFacts, root_real: str) -> list[str]:
    try:
        py, bootstrap = launcher_constants(facts.launcher)
    except GateRefused as exc:
        return [f"the interpreter and its command line cannot be checked: {exc}"]
    problems = []
    py_real = _real(py)
    if _real(facts.executable) != py_real:
        problems.append("sys.executable is not the launcher's interpreter (PY in bin/s2zb)")
    argv = list(facts.orig_argv)
    if len(argv) < 6:
        problems.append("sys.orig_argv is not the launcher's command line")
        return problems
    if argv[1:4] != _LAUNCHER_ARGS:
        problems.append("the interpreter was not started with the launcher's options -I -S -c")
    if argv[4] != bootstrap:
        problems.append("the -c code is not the launcher's BOOTSTRAP")
    if _real(argv[5]) != root_real:
        problems.append("the launcher's repository argument is not this repository's root")
    if _real(argv[0]) not in interpreter_binaries(py):
        problems.append("sys.orig_argv[0] is not the launcher's interpreter (PY in bin/s2zb)")
    return problems


def interpreter_binaries(py: str) -> frozenset[str]:
    """The real paths that sys.orig_argv[0] may hold in a process started as `py` [H4, AD98].

    Process check 3 accepts exactly these two and nothing else: realpath(PY), and the one
    interpreter that python.org's 3.12 framework stub execs inside the same framework
    (framework_app_binary; absent when PY is not that stub). No other framework, no other version,
    and no binary that a symlink leads to from elsewhere.
    """
    real = os.path.realpath(py)
    app = framework_app_binary(real)
    return frozenset({real} if app is None else {real, app})


def framework_app_binary(py_real: str) -> str | None:
    """`<dir>/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python` when
    `py_real` (a real path) is python.org's 3.12 framework stub
    `<dir>/Python.framework/Versions/3.12/bin/python3.12`; else None [H4, AD98].

    The stub execs that binary (so that the GUI frameworks work), which then reports PY as
    sys.executable but its own path as sys.orig_argv[0]. The binary counts only inside PY's own
    framework and version, only as an existing regular file, and only when its path holds no
    symlink (its real path is itself): a link that leads out of the framework never counts.
    """
    bin_dir, stub = os.path.split(py_real)
    version_dir, bin_name = os.path.split(bin_dir)
    versions_dir, version = os.path.split(version_dir)
    framework, versions = os.path.split(versions_dir)
    if (os.path.basename(framework), versions, version, bin_name, stub) != (
            FRAMEWORK_DIR, "Versions", FRAMEWORK_VERSION, "bin", FRAMEWORK_STUB):
        return None
    app = os.path.join(version_dir, *FRAMEWORK_APP_PARTS)
    try:
        if not stat.S_ISREG(os.lstat(app).st_mode):
            return None
    except OSError:
        return None
    return app if os.path.realpath(app) == app else None


def _import_machinery_problems(meta_path: Sequence[Any], path_hooks: Sequence[Any]) -> list[str]:
    problems = []
    stock = (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter, importlib.machinery.PathFinder)
    meta = list(meta_path)
    if len(meta) != len(stock) or any(found is not wanted for found, wanted in zip(meta, stock)):
        problems.append("sys.meta_path is not exactly the stock BuiltinImporter, FrozenImporter and PathFinder")
    hooks = list(path_hooks)
    if (len(hooks) != 2 or hooks[0] is not zipimport.zipimporter
            or getattr(hooks[1], "__qualname__", None) != STOCK_PATH_HOOK_QUALNAME):
        problems.append("sys.path_hooks is not exactly the stock zipimporter and FileFinder path hook")
    return problems


def _sys_path_problems(sys_path: Sequence[Any], root_real: str) -> list[str]:
    """Check 6 [AD131]: no sys.path entry is the repository root or a folder inside it. The
    BOOTSTRAP loads s2zbench from an explicit spec and never puts the root on sys.path, so no file
    in the root can stand in for a module the standard library lacks (msvcrt, nt, _winapi)."""
    entries = [_real(entry) if isinstance(entry, str) else None for entry in sys_path]
    if any(entry is not None and _under(entry, root_real) for entry in entries):
        return ["the repository root (or a folder inside it) is on sys.path"]
    return []


def _foreign_modules(modules: Mapping[str, Any], stdlib_dirs: Iterable[str], root: Path) -> list[str]:
    """Names of loaded modules whose origin is neither built-in, frozen, the standard library (its
    site-packages excluded) nor root/s2zbench. `__main__` is allowed.

    An entry without a spec passes only when its name is in sys.builtin_module_names, or when its
    name is exactly `typing.io` or `typing.re` and its object is typing's own alias class
    (_typing_alias) [AD98]. Python 3.12's typing registers those two classes in sys.modules; no
    code was loaded for them. Every other spec-less entry is named.
    """
    allowed = [os.path.realpath(directory) for directory in stdlib_dirs]
    package = os.path.realpath(root / "s2zbench")
    foreign = []
    for name, module in list(modules.items()):
        if name == "__main__" or module is None:  # None: an import blocked in sys.modules, not loaded
            continue
        spec = getattr(module, "__spec__", None)
        if spec is None:
            if name not in sys.builtin_module_names and not _typing_alias(name, module, modules, allowed):
                foreign.append(str(name))
            continue
        if not _origin_allowed(spec, allowed, package):
            foreign.append(str(name))
    return foreign


def _typing_alias(name: Any, obj: Any, modules: Mapping[str, Any], allowed: Sequence[str]) -> bool:
    """Whether `obj` is the alias class that typing registers in sys.modules under `name` [AD98].

    The name must be exactly `typing.io` or `typing.re`; `modules["typing"]` must be a module loaded
    from the standard library; and `obj` must be the very class that typing's own namespace holds
    under `io` or `re` (identity, read from the module's dict so that no module __getattr__ runs),
    built by typing's metaclass for these aliases (`typing._DeprecatedType` in 3.12; plain `type`
    where typing has none). A look-alike class, a module object or a swapped alias is refused.
    """
    if not isinstance(name, str) or name not in TYPING_ALIASES or not isinstance(obj, type):
        return False
    typing_module = modules.get("typing")
    if not isinstance(typing_module, types.ModuleType) or not _origin_allowed(
            getattr(typing_module, "__spec__", None), allowed, None):
        return False
    namespace = vars(typing_module)
    return namespace.get(name.rpartition(".")[2]) is obj and type(obj) is namespace.get("_DeprecatedType", type)


def _origin_allowed(spec: Any, allowed: Sequence[str], package: str | None) -> bool:
    """A spec whose origin is built-in, frozen, under root/s2zbench (`package`; None to leave the
    package out) or under a standard-library folder outside its site-packages."""
    origin = getattr(spec, "origin", None)
    if origin in ("built-in", "frozen"):
        return True
    if not isinstance(origin, str) or not origin:
        return False
    real = os.path.realpath(origin)
    if package is not None and _under(real, package):
        return True
    return any(_under(real, directory) and not _in_site_packages(real, directory) for directory in allowed)


def _in_site_packages(real: str, stdlib_dir: str) -> bool:
    first = os.path.relpath(real, stdlib_dir).split(os.sep)[0]
    return first in ("site-packages", "dist-packages")


def _root_shadow_problems(root: Path) -> list[str]:
    """Backstop: nothing directly in the root that `import` could pick up instead of the standard
    library or s2zbench (the root is never on sys.path [AD131], so this matters only if that fails)."""
    try:
        with os.scandir(root) as listing:
            entries = list(listing)
    except OSError:
        return ["the repository root cannot be listed"]
    suffixes = tuple(importlib.machinery.all_suffixes())
    stdlib_names = {name.casefold() for name in sys.stdlib_module_names}
    problems = []
    module_files = [entry.name for entry in entries if entry.name.endswith(suffixes)]
    if module_files:
        problems.append("Python module files lie directly in the repository root: " + _names(module_files))
    shadowing = []
    for entry in entries:
        with contextlib.suppress(OSError):
            if entry.is_dir() and entry.name.casefold() in stdlib_names:
                shadowing.append(entry.name)
    if shadowing:
        problems.append("directories in the repository root are named like standard-library modules: "
                        + _names(shadowing))
    return problems


def package_tree_problems(root: PathLike) -> list[str]:
    """[AD131] What the launcher's BOOTSTRAP refuses before the first s2zbench import, as problems.

    An entry of s2zbench/ or handler/ is refused when it is a folder other than `__pycache__`
    (symlinks followed, as the import system follows them), or a file whose name ends, in any
    letter case, with an importable suffix other than `.py` (importlib.machinery.all_suffixes():
    `.pyc` and the extension-module suffixes). For `import s2zbench.X` the import system prefers a
    package folder `X/` and an extension module to `X.py`, and it reads a sourceless `.pyc` whatever
    sys.pycache_prefix says, so such a file would replace a harness module unseen by the code hash.
    Neither folder has subfolders today. A missing folder has nothing to import; a folder that
    cannot be listed is a problem. The process checks (backstop 8), code_fingerprint and so `plan`
    refuse the same entries.
    """
    suffixes = tuple(suffix for suffix in importlib.machinery.all_suffixes() if suffix != ".py")
    problems: list[str] = []
    found: list[str] = []
    for top in FINGERPRINT_DIRS:
        try:
            with os.scandir(Path(root) / top) as listing:
                entries = sorted(listing, key=lambda entry: entry.name)
        except FileNotFoundError:
            continue
        except OSError:
            problems.append(f"{top}/ cannot be listed")
            continue
        for entry in entries:
            try:
                is_dir = entry.is_dir()
            except OSError:
                is_dir = True  # cannot tell what it is: refuse it like a folder
            if (entry.name != "__pycache__") if is_dir else entry.name.lower().endswith(suffixes):
                found.append(f"{top}/{entry.name}")
    if found:
        problems.append("s2zbench/ and handler/ may hold no folder other than __pycache__ and no importable file "
                        "other than .py, and they hold: " + _names(found))
    return problems


# =============================================================================================
# Data folder and ledger cross-checks [L4]


DATA_DIR_MODES = ("keyed", "offline", "simulate")
PUBLIC_SCHEMA = "s2zb.public.v3"


def check_data_dir(data: PathLike, root: PathLike, *, mode: str) -> None:
    """Refuse a --data-dir that the command may not use [L4, docs-7].

    The real data folder is root/data (created if missing). Keyed: only the real folder (by file
    identity, so case variants and symlinks to it pass and nothing else does). Simulate: never the
    real folder, nothing inside it, nothing reached through a symlink into it, and only a folder
    that is absent or empty, so a simulation never mixes with real runs or earlier ones. Offline:
    no refusal.
    """
    if mode not in DATA_DIR_MODES:
        raise ValueError(f"mode must be one of {', '.join(DATA_DIR_MODES)}")
    real = Path(root) / "data"
    real.mkdir(parents=True, exist_ok=True)
    if mode == "offline":
        return
    chosen = Path(data)
    if mode == "keyed":
        if not _samefile(chosen, real):
            raise GateRefused("data_dir", f"refused: keyed commands use only the real data folder ({real}); "
                                          "the --data-dir given is another folder or does not exist")
        return
    resolved = os.path.realpath(chosen)
    real_resolved = os.path.realpath(real)
    if _under(resolved, real_resolved) or any(
            os.path.exists(candidate) and _samefile(candidate, real)
            for candidate in (resolved, *map(str, Path(resolved).parents))):
        raise GateRefused("data_dir", f"refused: simulate never writes into the real data folder ({real}) or "
                                      "anything inside it; pass a fresh folder outside it")
    if os.path.lexists(chosen):
        if not os.path.isdir(resolved):
            raise GateRefused("data_dir", "refused: the simulate --data-dir exists and is not a folder")
        with os.scandir(resolved) as entries:
            empty = next(entries, None) is None
        if not empty:
            raise GateRefused("data_dir", "refused: the simulate --data-dir is not empty; use a fresh folder each time")


def _samefile(a: PathLike, b: PathLike) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def ledger_problems(data: PathLike, ledger: Any, states: Iterable[guards.RunState], *,
                    read_walls: Mapping[str, Iterable[float]] | None = None) -> list[str]:
    """Where the ledger and the runs' own files disagree [L4]; each problem names its run.

    A run with a state file in state/runs/ (not closed/), or whose raw/<id>/events.jsonl holds a
    run_start, must be in the ledger; a ledger record with status running or terminal must have a
    state file. raw/<id>/api.jsonl alone (a run refused at preflight) does not count. [AD135] Two
    more: a stored counted bill read of a run (`read_walls`: run id -> read_wall, the driver's
    counted_read_walls) newer than the run's ledger bill.read_wall, or of a run with no ledger
    bill; and a `marker` event in a run's events whose (marker_id, reason) the ledger's markers
    lack. Every counted read is recorded by Ledger.record_bill in the same `bills` call, and every
    marker event is written after its ledger marker, so neither can happen unless the ledger is
    older than the runs' files.

    So a ledger.json restored from an older backup, while the newer files stay, is refused: it
    lacks a run, a later bill read or a stop-everything marker, and would replay a used token,
    lower a commitment or drop a marker. What these checks cannot see is a restore of the whole
    data/ folder from one backup: the runs' files are then as old as the ledger, the later reads
    are gone too, and the preview gate stays shut until `bills` reads the bills again. `plan`,
    `preflight` and `run` refuse on any problem. `states` are the RunState objects from
    guards.load_all_states (they count like files on disk); anything else raises TypeError [AD100].
    """
    data_path = Path(data)
    passed = {state.run_id for state in _run_states(states, "ledger_problems")}
    records = {_get(run, "run_id"): run for run in _ledger_runs(ledger)}
    on_disk = set()
    runs_dir = data_path / "state" / "runs"
    if runs_dir.is_dir():
        on_disk = {path.stem for path in runs_dir.glob("*.json") if path.is_file()}
    with_state = on_disk | passed
    problems: list[str] = []
    started: set[str] = set()
    marker_events: set[tuple[str, str, Any]] = set()
    raw = data_path / "raw"
    if raw.is_dir():
        for run_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
            events = run_dir / "events.jsonl"
            if not events.is_file():
                continue
            try:
                rows = [e for e in jsonl.read_jsonl(events) if isinstance(e, Mapping)]
            except (OSError, ValueError):
                problems.append(f"run {run_dir.name}: its events.jsonl cannot be read")
                continue
            if any(e.get("type") == "run_start" for e in rows):
                started.add(run_dir.name)
            marker_events.update((run_dir.name, e.get("marker_id"), e.get("reason")) for e in rows
                                 if e.get("type") == "marker" and isinstance(e.get("marker_id"), str))
    for run_id in sorted(with_state - set(records)):
        problems.append(f"run {run_id} has a state file but no ledger record")
    for run_id in sorted(started - set(records) - with_state):
        problems.append(f"run {run_id} has a run_start event but no ledger record")
    for run_id in sorted(r for r in records if isinstance(r, str)):
        status = _get(records[run_id], "status")
        if (status == "running" or status in constants.TERMINAL_RUN_STATUSES) and run_id not in with_state:
            problems.append(f"ledger run {run_id} ({status}) has no state file in state/runs/")
    problems.extend(_restored_ledger_problems(records, ledger, read_walls or {}, marker_events))
    return problems


def _restored_ledger_problems(records: Mapping[Any, Any], ledger: Any, read_walls: Mapping[str, Iterable[float]],
                              marker_events: set[tuple[str, str, Any]]) -> list[str]:
    """ledger_problems' two [AD135] checks: later counted bill reads, and marker events, that the
    ledger lacks."""
    problems: list[str] = []
    for run_id in sorted(r for r in read_walls if isinstance(r, str)):
        walls = [float(w) for w in read_walls[run_id] if _is_number(w)]
        if not walls:
            continue
        latest = max(walls)
        bill = _get(records.get(run_id), "bill")
        bill_wall = _get(bill, "read_wall") if bill is not None else None
        if not _is_number(bill_wall):
            problems.append(f"run {run_id} has a stored bill read from {_utc(latest)} but no bill in the ledger "
                            f"(read its bill again: bills --run {run_id})")
        elif latest > bill_wall:
            problems.append(f"run {run_id} has a stored bill read from {_utc(latest)}, newer than the ledger's bill "
                            f"(read {_utc(bill_wall)}; read its bill again: bills --run {run_id})")
    held = {(_get(m, "id"), _get(m, "reason")) for m in _get(ledger, "markers", None) or ()}
    for run_id, marker_id, reason in sorted(marker_events, key=lambda item: (item[0], item[1], str(item[2]))):
        if (marker_id, reason) not in held:
            problems.append(f"run {run_id}: its events hold marker {marker_id} ({reason}), which the ledger does "
                            "not hold (restore data/ and private/ together from one backup)")
    return problems


def _ledger_runs(ledger: Any) -> list[Any]:
    runs = _get(ledger, "runs", [])
    return list(runs) if isinstance(runs, (list, tuple)) else []


def is_public_export(data: PathLike) -> bool:
    """Whether the data folder is a public export: its manifest.json has schema s2zb.public.v3."""
    try:
        manifest = json.loads((Path(data) / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(manifest, Mapping) and manifest.get("schema") == PUBLIC_SCHEMA


def simulate_flag_problems(run_dirs: Iterable[PathLike], *, real: bool | PathLike,
                           public_export: bool = False) -> list[str]:
    """Runs whose run_start `simulate` flag does not fit where they lie [L4].

    A simulated run inside the real data folder, or a real run outside it, would let simulated
    numbers into a report as real ones (or the reverse). `real` is whether these run folders lie
    in the real data folder (a bool), or the real data folder itself (a path), against which each
    run folder is judged. In a public export (`public_export`, see is_public_export) real runs
    outside the real folder are expected, so this check never blocks a re-analysis of the
    published dataset. `report`, `reconcile` and `sanitize` refuse on any problem.
    """
    problems: list[str] = []
    for run_dir in map(Path, run_dirs):
        events = run_dir / "events.jsonl"
        if not events.is_file():
            continue
        inside = real if isinstance(real, bool) else _inside(run_dir, Path(real))
        try:
            starts = [e for e in jsonl.read_jsonl(events) if isinstance(e, Mapping) and e.get("type") == "run_start"]
        except (OSError, ValueError):
            problems.append(f"run {run_dir.name}: its events.jsonl cannot be read")
            continue
        for start in starts:
            flag = start.get("simulate")
            if not isinstance(flag, bool):
                problems.append(f"run {run_dir.name}: its run_start has no simulate flag (true or false)")
            elif flag and inside:
                problems.append(f"run {run_dir.name}: a simulated run lies inside the real data folder")
            elif not flag and not inside and not public_export:
                problems.append(f"run {run_dir.name}: a real (not simulated) run lies outside the real data folder")
    return problems


def _inside(path: Path, folder: Path) -> bool:
    """`path` is `folder` or lies inside it, judged by file identity as well as by real paths."""
    resolved = os.path.realpath(path)
    if os.path.exists(folder) and _under(resolved, os.path.realpath(folder)):
        return True
    return any(os.path.exists(candidate) and _samefile(candidate, folder)
               for candidate in (resolved, *map(str, Path(resolved).parents)))


# =============================================================================================
# Config pins [H2]


def check_pins(plan_path: PathLike, private_path: PathLike, root: PathLike) -> None:
    """Keyed commands accept only config/plan.toml and private/private.toml, by file identity [H2],
    so a planted look-alike config can neither raise a cap nor point at another account."""
    root_path = Path(root)
    pins = ((plan_path, root_path / "config" / "plan.toml", "config/plan.toml", "--plan"),
            (private_path, root_path / "private" / "private.toml", "private/private.toml", "--private"))
    for given, pinned, name, option in pins:
        if not _samefile(given, pinned):
            raise GateRefused("pins", f"refused: keyed commands accept only {name}; the {option} file given is "
                                      "another file or does not exist")


# =============================================================================================
# Code provenance and freezes [H3, ST3, AD1, AD2]


FINGERPRINT_DIRS = ("s2zbench", "handler")
GIT = "/usr/bin/git"
GIT_TIMEOUT_S = 60
_GIT_OPTIONS = ("--no-replace-objects", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
                "-c", "status.showUntrackedFiles=all", "-c", "core.hooksPath=/dev/null")
# One entry of `ls-tree -r -z --full-tree`: "<mode> <type> <object>\t<path>" (the path unquoted).
_TREE_ENTRY = re.compile(r"(?P<mode>[0-7]{6}) (?P<type>[a-z]+) (?P<object>[0-9a-f]{40})\t(?P<path>.+)", re.DOTALL)
_BLOB_MODES = ("100644", "100755")
_UNTRACKED_ALLOWED = ("data/", "private/")
_BRANCH = re.compile(r"[A-Za-z0-9._/+-]+")
CONFIRMATORY_HEADING = "### Confirmatory"


@dataclass(frozen=True)
class CodeFingerprint:
    """The code hash a token binds [H3]: `files` maps each fingerprinted path to its SHA-256."""

    sha256: str
    files: dict[str, str]


@dataclass(frozen=True)
class Provenance:
    """What `plan` establishes [H3, ST3]: HEAD's commit, the code fingerprint and, for E2–E4, the
    confirmatory freeze `{tag, tag_commit, protocol_sha256, tag_code_sha256, tag_code_files}`."""

    commit: str
    code: CodeFingerprint
    freeze: dict[str, Any] | None


FINDER_METADATA = ".DS_Store"  # Finder's folder settings: nothing runs it, and .gitignore ignores it [AD153]


def fingerprint_path_matches(path: str) -> bool:
    """Whether a POSIX path relative to the root is fingerprinted: `s2zbench/**/*.py`,
    `handler/**/*.py` (no `__pycache__` component) or `bin/*` (directly in bin/), except
    `bin/.DS_Store` [AD153]."""
    parts = PurePosixPath(path).parts
    if not parts or "__pycache__" in parts:
        return False
    if parts[0] in FINGERPRINT_DIRS:
        return len(parts) >= 2 and parts[-1].endswith(".py")
    return parts[0] == "bin" and len(parts) == 2 and parts[1] != FINDER_METADATA


def fingerprint_sha256(files: Mapping[str, str]) -> str:
    """SHA-256 of "".join(f"{path}\\t{sha}\\n" for sorted (path, sha)) in UTF-8 [H3]."""
    text = "".join(f"{path}\t{sha}\n" for path, sha in sorted(files.items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_fingerprint(root: PathLike) -> CodeFingerprint:
    """The fingerprint of every regular file matching the fingerprint globs [H3].

    A symlink among them (or a symlinked directory that could hold them) raises
    GateRefused("provenance"): the hash must cover the bytes in the repository, not whatever a
    link points at. So does anything package_tree_problems names [AD131]: a folder other than
    __pycache__ or an importable file other than .py in s2zbench/ or handler/ would run in place
    of the hashed source. DEVIATIONS.md and PROTOCOL.md lie outside the globs [AD1], and so does
    Finder's bin/.DS_Store, which nothing runs [AD153].
    """
    root_path = Path(root)
    tree_problems = package_tree_problems(root_path)
    if tree_problems:
        raise GateRefused("provenance", "refused: " + "; ".join(tree_problems) + " (the code fingerprint covers "
                                        "only .py files, so remove them)")
    files: dict[str, str] = {}
    for top in FINGERPRINT_DIRS:
        base = root_path / top
        if base.is_symlink():
            raise GateRefused("provenance", f"{top}/ is a symlink; the code fingerprint covers only real files")
        if base.is_dir():
            files.update(_tree_fingerprint(root_path, base))
    bin_dir = root_path / "bin"
    if bin_dir.is_symlink():
        raise GateRefused("provenance", "bin/ is a symlink; the code fingerprint covers only real files")
    if bin_dir.is_dir():
        for entry in sorted(os.scandir(bin_dir), key=lambda e: e.name):
            if entry.is_symlink():
                raise GateRefused("provenance", f"bin/{entry.name} is a symlink; the code fingerprint covers only real files")
            if entry.name == FINDER_METADATA:  # [AD153]
                continue
            if entry.is_file(follow_symlinks=False):
                files[f"bin/{entry.name}"] = _file_sha256(entry.path)
    ordered = dict(sorted(files.items()))
    return CodeFingerprint(fingerprint_sha256(ordered), ordered)


def _tree_fingerprint(root: Path, base: Path) -> dict[str, str]:
    def fail(exc: OSError) -> None:
        raise GateRefused("provenance", f"the code fingerprint cannot read {exc.filename} ({type(exc).__name__})")

    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base, onerror=fail, followlinks=False):
        here = Path(dirpath)
        for name in list(dirnames):
            if name == "__pycache__":
                dirnames.remove(name)
            elif (here / name).is_symlink():
                raise GateRefused("provenance", f"{(here / name).relative_to(root).as_posix()} is a symlinked "
                                                "directory; the code fingerprint covers only real files")
        for name in filenames:
            if not name.endswith(".py"):
                continue
            full = here / name
            rel = full.relative_to(root).as_posix()
            mode = os.lstat(full).st_mode
            if stat.S_ISLNK(mode):
                raise GateRefused("provenance", f"{rel} is a symlink; the code fingerprint covers only real files")
            if stat.S_ISREG(mode):
                files[rel] = _file_sha256(full)
    return files


def read_head_commit(root: PathLike) -> str:
    """HEAD's commit read from .git with plain file reads (`run` never starts git) [H3].

    HEAD is a 40-hex commit or `ref: refs/heads/<name>`, resolved from the loose ref or else
    from packed-refs. Anything else raises GateRefused("provenance").
    """
    git_dir = Path(root) / ".git"
    if git_dir.is_symlink() or not git_dir.is_dir():
        raise GateRefused("provenance", ".git must be a directory (a worktree or a .git file is refused)")
    try:
        head = (git_dir / "HEAD").read_text(encoding="ascii").rstrip("\n")
    except (OSError, UnicodeDecodeError):
        raise GateRefused("provenance", ".git/HEAD cannot be read") from None
    if _HEX40.fullmatch(head):
        return head
    prefix = "ref: refs/heads/"
    if not head.startswith(prefix):
        raise GateRefused("provenance", ".git/HEAD is neither a commit nor a branch reference")
    name = head[len(prefix):]
    if (not _BRANCH.fullmatch(name) or ".." in name or name.startswith("/") or name.endswith("/")
            or "//" in name or any(part.startswith(".") for part in name.split("/"))):
        raise GateRefused("provenance", ".git/HEAD names a branch this check does not accept")
    ref = f"refs/heads/{name}"
    commit = _loose_ref(git_dir, ref)
    if commit is None:
        commit = _packed_ref(git_dir, ref)
    if commit is None:
        raise GateRefused("provenance", f"the branch {name} has no commit (or its ref cannot be read)")
    return commit


def _loose_ref(git_dir: Path, ref: str) -> str | None:
    path = git_dir / ref
    if path.is_symlink() or not path.is_file():
        return None
    try:
        value = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return value if _HEX40.fullmatch(value) else None


def _packed_ref(git_dir: Path, ref: str) -> str | None:
    try:
        lines = (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    for line in lines:
        if not line or line.startswith(("#", "^")):
            continue
        fields = line.split()
        if len(fields) == 2 and fields[1] == ref and _HEX40.fullmatch(fields[0]):
            return fields[0]
    return None


def _home() -> str:
    home = os.environ.get("HOME")
    if home:
        return home
    try:
        return pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        return "/"


def run_git(root: PathLike, *args: str, runner: Callable[..., Any] = subprocess.run) -> str:
    """Run the hardened git (used only by `plan`) and return its standard output [H3].

    The fixed /usr/bin/git ignores the owner's global and system configuration, hooks, fsmonitor
    and the untracked cache, so nothing outside the repository can run code or hide a change, and
    it ignores replace refs (`--no-replace-objects` and GIT_NO_REPLACE_OBJECTS=1), so every object
    it reads is the one its id names [AD132]. What the repository's own state can still hide from
    `git status` (index bits, ignore files, filters) git_provenance judges by content instead.
    Output is captured as bytes and decoded with surrogateescape, so `.encode("utf-8",
    "surrogateescape")` gives back the exact bytes (file contents are hashed from it). A missing
    git, a timeout or a non-zero exit raises GitFailed (a GateRefused, gate "provenance").
    """
    cmd = [GIT, "-C", str(root), *_GIT_OPTIONS, *args]
    env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_OPTIONAL_LOCKS": "0",
           "GIT_NO_REPLACE_OBJECTS": "1", "HOME": _home(), "PATH": "/usr/bin:/bin", "LANG": "C"}
    what = args[0] if args else "git"
    try:
        proc = runner(cmd, env=env, timeout=GIT_TIMEOUT_S, capture_output=True, stdin=subprocess.DEVNULL, check=False)
    except FileNotFoundError:
        raise GitFailed("provenance", f"git was not found at {GIT}; plan needs it") from None
    except subprocess.TimeoutExpired:
        raise GitFailed("provenance", f"git {what} did not finish within {GIT_TIMEOUT_S} s") from None
    except OSError as exc:
        raise GitFailed("provenance", f"git {what} could not run ({type(exc).__name__})") from None
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace") if isinstance(proc.stderr, bytes) else (proc.stderr or "")
        first = err.strip().splitlines()[0][:200] if err.strip() else ""
        raise GitFailed("provenance", f"git {what} failed (exit {proc.returncode})" + (f": {first}" if first else ""),
                        proc.returncode)
    out = proc.stdout
    if isinstance(out, bytes):
        return out.decode("utf-8", "surrogateescape")
    return out or ""


def _git_bytes(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


def git_provenance(root: PathLike, data: PathLike, *, confirmatory: bool,
                   runner: Callable[..., Any] = subprocess.run) -> Provenance:
    """The provenance `plan` binds into the token [H3, ST3].

    1. HEAD's commit from git, which must equal the one read from .git (a repository without a
       commit is refused);
    2. the code is the commit's, judged by content [AD132]: code_fingerprint (which refuses what
       package_tree_problems names [AD131]), then `ls-tree -r -z --full-tree <commit>`; every
       fingerprinted file on disk (a regular file, read once) must be in the commit as a regular
       blob whose id equals the git blob id of its bytes, and every fingerprinted path of the
       commit must be on disk. No index bit, ignore rule, filter or replace ref enters this check;
    3. a clean tree, by `git status` as well: any tracked change refuses, wherever it is; an
       untracked file refuses unless it lies under data/ or private/;
    4. for E2–E4 (`confirmatory`), the freeze: the tag protocol-v1.0 exists and is HEAD or an
       ancestor of HEAD, and the tagged PROTOCOL.md, data/PROTOCOL.sha256 and the working
       PROTOCOL.md have one SHA-256; plus the fingerprint of the tagged code.
    """
    root_path = Path(root)
    try:
        commit = run_git(root_path, "rev-parse", "--verify", "HEAD^{commit}", runner=runner).strip()
    except GitFailed as exc:
        raise GateRefused("provenance", f"refused: the repository has no commit to bind ({exc}); commit the tree "
                                        "first") from None
    if not _HEX40.fullmatch(commit):
        raise GateRefused("provenance", "git rev-parse printed something other than a 40-hex commit")
    if commit != read_head_commit(root_path):
        raise GateRefused("provenance", "refused: git's HEAD differs from the commit read from .git directly")
    code = code_fingerprint(root_path)
    _check_committed_code(root_path, commit, code, runner)
    _check_clean_tree(run_git(root_path, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=no",
                              runner=runner))
    freeze = _confirmatory_freeze(root_path, Path(data), runner) if confirmatory else None
    return Provenance(commit=commit, code=code, freeze=freeze)


def git_blob_id(data: bytes) -> str:
    """The id git gives a blob holding `data`: SHA-1 of b"blob <size>\\0" + data [AD132]."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def _check_committed_code(root: Path, commit: str, code: CodeFingerprint, runner: Callable[..., Any]) -> None:
    """git_provenance step 2 [AD132]: the fingerprinted files on disk are exactly the commit's.

    Each file is read again here (lstat: a regular file) and must also hash to its fingerprint
    entry, so the code hash and the blob comparison describe the same bytes.
    """
    tree: dict[str, tuple[str, str, str]] = {}
    for entry in run_git(root, "ls-tree", "-r", "-z", "--full-tree", commit, runner=runner).split("\0"):
        if not entry:
            continue
        match = _TREE_ENTRY.fullmatch(entry)
        if match is None:
            raise GateRefused("provenance", "git ls-tree printed an entry this check cannot read")
        tree[match.group("path")] = (match.group("mode"), match.group("type"), match.group("object"))
    committed = {path for path in tree if fingerprint_path_matches(path)}
    changed: list[str] = []
    for path in sorted(set(code.files) & committed):
        mode, kind, obj = tree[path]
        full = root / path
        try:
            data = full.read_bytes() if stat.S_ISREG(os.lstat(full).st_mode) else None
        except OSError:
            data = None
        if (data is None or kind != "blob" or mode not in _BLOB_MODES or git_blob_id(data) != obj
                or hashlib.sha256(data).hexdigest() != code.files[path]):
            changed.append(path)
    outside = sorted(set(code.files) - committed)
    missing = sorted(committed - set(code.files))
    if changed or outside or missing:
        parts = []
        if changed:
            parts.append(f"{len(changed)} file(s) differ from the commit's ({_names(changed)})")
        if outside:
            parts.append(f"{len(outside)} file(s) are not in the commit ({_names(outside)})")
        if missing:
            parts.append(f"{len(missing)} file(s) of the commit are missing ({_names(missing)})")
        raise GateRefused("provenance", "refused: the code on disk is not the commit's: " + "; ".join(parts)
                          + "; commit the change or restore the committed files (git's index bits, ignore rules, "
                            "filters and replace refs do not count here)")


def _check_clean_tree(porcelain: str) -> None:
    tracked: list[str] = []
    untracked: list[str] = []
    for code, path in _porcelain_entries(porcelain):
        if code in ("??", "!!"):
            if not path.startswith(_UNTRACKED_ALLOWED):
                untracked.append(path)
        else:
            tracked.append(path)
    if tracked or untracked:
        parts = []
        if tracked:
            parts.append(f"{len(tracked)} tracked change(s) ({_names(tracked)})")
        if untracked:
            parts.append(f"{len(untracked)} untracked file(s) outside data/ and private/ ({_names(untracked)})")
        raise GateRefused("provenance", "refused: the working tree is not clean: " + " and ".join(parts)
                          + "; commit or remove them (a DEVIATIONS.md entry is committed before plan)")


def _porcelain_entries(porcelain: str) -> list[tuple[str, str]]:
    """(status, path) pairs from `git status --porcelain=v1 -z`; a rename's or copy's original
    path (the field after it) is consumed."""
    fields = porcelain.split("\0")
    if fields and fields[-1] == "":
        fields.pop()
    entries = []
    index = 0
    while index < len(fields):
        entry = fields[index]
        index += 1
        if len(entry) < 4 or entry[2] != " ":
            raise GateRefused("provenance", "git status printed an entry this check cannot read")
        code, path = entry[:2], entry[3:]
        if "R" in code or "C" in code:
            index += 1
        entries.append((code, path))
    return entries


def _confirmatory_freeze(root: Path, data: Path, runner: Callable[..., Any]) -> dict[str, Any]:
    tag = constants.PROTOCOL_TAG
    try:
        tag_commit = run_git(root, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}", runner=runner).strip()
    except GitFailed:
        raise GateRefused("freeze", f"refused: the tag {tag} does not exist; E2-E4 need the confirmatory freeze "
                                    "(tag the frozen commit and write data/PROTOCOL.sha256)") from None
    if not _HEX40.fullmatch(tag_commit):
        raise GateRefused("freeze", f"git rev-parse printed something other than a 40-hex commit for {tag}")
    try:
        run_git(root, "merge-base", "--is-ancestor", tag_commit, "HEAD", runner=runner)
    except GitFailed as exc:
        raise GateRefused("freeze", f"refused: the tag {tag} is neither HEAD nor an ancestor of HEAD "
                                    f"(exit {exc.returncode})") from None
    tagged = hashlib.sha256(_git_bytes(run_git(root, "show", f"{tag_commit}:PROTOCOL.md", runner=runner))).hexdigest()
    recorded = read_protocol_sha256_file(data / "PROTOCOL.sha256")
    working = _working_protocol_sha256(root)
    if not tagged == recorded == working:
        raise GateRefused("freeze", "refused: the PROTOCOL.md of the tagged commit, data/PROTOCOL.sha256 and the "
                                    "working PROTOCOL.md must have one SHA-256, and they differ")
    listing = run_git(root, "ls-tree", "-r", "--name-only", tag_commit, runner=runner)
    paths = sorted({_git_unquote(line) for line in listing.split("\n") if line})
    tag_code_files = {
        path: hashlib.sha256(_git_bytes(run_git(root, "show", f"{tag_commit}:{path}", runner=runner))).hexdigest()
        for path in paths if fingerprint_path_matches(path)
    }
    return {"tag": tag, "tag_commit": tag_commit, "protocol_sha256": working,
            "tag_code_sha256": fingerprint_sha256(tag_code_files), "tag_code_files": tag_code_files}


_GIT_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def _git_unquote(name: str) -> str:
    """A path as git prints it with core.quotePath: C-style quoted when it holds special bytes."""
    if not (len(name) >= 2 and name.startswith('"') and name.endswith('"')):
        return name
    body = name[1:-1]
    out = bytearray()
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out.extend(char.encode("utf-8", "surrogateescape"))
            index += 1
            continue
        nxt = body[index + 1:index + 2]
        if nxt in _GIT_ESCAPES:
            out.append(_GIT_ESCAPES[nxt])
            index += 2
        elif re.fullmatch(r"[0-7]{3}", body[index + 1:index + 4]):
            out.append(int(body[index + 1:index + 4], 8))
            index += 4
        else:
            raise GateRefused("provenance", "git printed a quoted path this check cannot read")
    return out.decode("utf-8", "surrogateescape")


def read_protocol_sha256_file(path: PathLike) -> str:
    """The 64-hex hash in data/PROTOCOL.sha256 (its first token, as `shasum | cut -c1-64`
    writes it); a missing or malformed file raises GateRefused("freeze")."""
    try:
        text = Path(path).read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        raise GateRefused("freeze", "refused: data/PROTOCOL.sha256 is missing or unreadable; E2-E4 need the "
                                    "confirmatory freeze") from None
    token = text.split()[0].lower() if text.split() else ""
    if not _HEX64.fullmatch(token):
        raise GateRefused("freeze", "refused: data/PROTOCOL.sha256 does not hold a SHA-256 (64 hex characters)")
    return token


def _working_protocol_sha256(root: Path) -> str:
    path = root / "PROTOCOL.md"
    if not path.is_file():
        raise GateRefused("freeze", "refused: PROTOCOL.md is missing from the repository root")
    return _file_sha256(path)


def check_freeze_files(root: PathLike, data: PathLike, freeze: Mapping[str, Any] | None = None) -> None:
    """The confirmatory freeze, checked without git (standalone preflight and `run`) [ST3].

    The working PROTOCOL.md must hash to data/PROTOCOL.sha256 and, when `freeze` (the approval
    document's) is given, to its protocol_sha256 under the tag protocol-v1.0; and that tag must
    exist (.git/refs/tags/protocol-v1.0 holding 40 hex, or a packed-refs line naming it). No
    freeze check hashes DEVIATIONS.md [AD1].
    """
    root_path = Path(root)
    working = _working_protocol_sha256(root_path)
    if working != read_protocol_sha256_file(Path(data) / "PROTOCOL.sha256"):
        raise GateRefused("freeze", "refused: the working PROTOCOL.md differs from data/PROTOCOL.sha256 (after the "
                                    "confirmatory freeze PROTOCOL.md is never edited; deviations go to DEVIATIONS.md)")
    if freeze is not None:
        if not isinstance(freeze, Mapping) or freeze.get("tag") != constants.PROTOCOL_TAG:
            raise GateRefused("freeze", f"refused: the approval document's freeze is not under the tag "
                                        f"{constants.PROTOCOL_TAG}; run plan again")
        if freeze.get("protocol_sha256") != working:
            raise GateRefused("freeze", "refused: the working PROTOCOL.md differs from the frozen hash the token binds")
    if not tag_exists(root_path):
        raise GateRefused("freeze", f"refused: the tag {constants.PROTOCOL_TAG} does not exist in .git")


def tag_exists(root: PathLike, tag: str = constants.PROTOCOL_TAG) -> bool:
    """Whether refs/tags/<tag> exists, by plain file reads (a loose ref holding 40 hex, or a
    packed-refs line whose second field names it)."""
    git_dir = Path(root) / ".git"
    if git_dir.is_symlink() or not git_dir.is_dir():
        return False
    ref = f"refs/tags/{tag}"
    return _loose_ref(git_dir, ref) is not None or _packed_ref(git_dir, ref) is not None


def protocol_confirmatory_sha256(protocol_text: str) -> str:
    """SHA-256 of PROTOCOL section 7's `### Confirmatory` subsection [AD2].

    The subsection runs from the one line that equals `### Confirmatory` (trailing whitespace
    ignored) up to, not including, the next line that starts with `### ` (else to the end), each
    line with its own line ending, hashed as UTF-8. Every run_start records it, so a change to
    the confirmatory rules between the first E0 run and E2–E4 shows in the report. No such line,
    or more than one, raises GateRefused("provenance").
    """
    lines = protocol_text.split("\n")
    pieces = [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    starts = [index for index, line in enumerate(pieces) if line.rstrip() == CONFIRMATORY_HEADING]
    if len(starts) != 1:
        raise GateRefused("provenance", f"PROTOCOL.md must hold exactly one line '{CONFIRMATORY_HEADING}', "
                                        f"found {len(starts)}")
    start = starts[0]
    end = next((index for index in range(start + 1, len(pieces)) if pieces[index].startswith("### ")), len(pieces))
    return hashlib.sha256("".join(pieces[start:end]).encode("utf-8")).hexdigest()


# =============================================================================================
# Confirmation [H2]


TTY_PATH = "/dev/tty"
_ANSWER_LIMIT = 4096


@dataclass(frozen=True)
class ConfirmPrompt:
    """What `run` shows on /dev/tty before the ledger transaction [H2]."""

    run_id: str
    arm: str
    model: str
    account_label: str
    cap_usd: float
    arm_left_usd: float
    global_left_usd: float
    projected_usd: float
    drain_reserve_usd: float
    image_digest_short: str
    private_path: str
    commit_short: str
    code_short: str


def expected_answer(prompt: ConfirmPrompt) -> str:
    """The text the owner must type: the arm, the model and the run id's last 4 characters."""
    return f"{prompt.arm} {prompt.model} {prompt.run_id[-4:]}"


def prompt_facts(prompt: ConfirmPrompt) -> str:
    """What is about to run and what it may spend, one fact a line."""
    return (
        "\nThis run may spend money on RunPod.\n"
        f"  run id:          {prompt.run_id}\n"
        f"  arm / model:     {prompt.arm} / {prompt.model}\n"
        f"  account:         {prompt.account_label}\n"
        f"  cap:             ${prompt.cap_usd:.4f} (arm left ${prompt.arm_left_usd:.4f}, "
        f"global left ${prompt.global_left_usd:.4f})\n"
        f"  projected worst: ${prompt.projected_usd:.4f} plus drain reserve ${prompt.drain_reserve_usd:.4f}\n"
        f"  image digest:    {prompt.image_digest_short}\n"
        f"  private config:  {prompt.private_path}\n"
        f"  commit / code:   {prompt.commit_short} / {prompt.code_short}\n"
    )


def prompt_text(prompt: ConfirmPrompt) -> str:
    """The prompt written to the terminal (it states the answer's form, not the answer)."""
    return prompt_facts(prompt) + (
        "Type the arm, the model and the last 4 characters of the run id, separated by spaces, then press "
        "Return: "
    )


def _normalise_answer(text: str) -> str:
    return " ".join(text.split()).casefold()


def confirm_on_tty(prompt: ConfirmPrompt, *, tty_path: str = TTY_PATH) -> None:
    """Ask on the terminal; return only when the typed answer matches [H2].

    The prompt is written to and the answer read from `tty_path` with os.write and os.read on a
    descriptor opened O_RDWR, never from argv, stdin or the environment, so a pipe or a flag
    cannot answer it. One try: a wrong answer raises GateRefused("confirm"). This is an attention
    check, not a security control (anything that drives a pseudo-terminal can pass it); only the
    Keychain dialog is a human gate. `run --standing` never asks: it checks the owner's standing
    approval instead (confirm_standing) [AD162].
    """
    try:
        fd = os.open(tty_path, os.O_RDWR)
    except OSError:
        raise GateRefused("confirm", "no terminal: run needs /dev/tty") from None
    try:
        with contextlib.suppress(Exception):  # discard type-ahead typed before the prompt appeared
            import termios

            termios.tcflush(fd, termios.TCIFLUSH)
        view = memoryview(prompt_text(prompt).encode("utf-8"))
        while view:
            view = view[os.write(fd, view):]
        answer = bytearray()
        while b"\n" not in answer and b"\r" not in answer and len(answer) < _ANSWER_LIMIT:
            chunk = os.read(fd, 256)
            if not chunk:
                break
            answer.extend(chunk)
    finally:
        os.close(fd)
    line = re.split(rb"[\r\n]", bytes(answer), maxsplit=1)[0].decode("utf-8", "replace")
    if _normalise_answer(line) != _normalise_answer(expected_answer(prompt)):
        raise GateRefused("confirm", "refused: the typed answer did not match the arm, the model and the last 4 "
                                     "characters of the run id; nothing was started")


def standing_problem(approval: config.StandingApproval, *, arm: str, now: float, plan_cap_usd: float) -> str | None:
    """Why the owner's standing approval does not cover a run of `arm` that starts now, or None
    [AD162]. The approval's amount is enforced through the plan: a global cap above it refuses, and
    the ledger holds every run to the global cap."""
    if arm not in approval.arms:
        return f"the standing approval covers {', '.join(approval.arms)}, not {arm}"
    if not now >= approval.approved_at:
        return f"the standing approval starts at {_utc(approval.approved_at)}"
    if not now < approval.expires_at:
        return f"the standing approval ended at {_utc(approval.expires_at)}"
    if not plan_cap_usd <= approval.cap_usd:
        return (f"the plan's global cap ${plan_cap_usd:.2f} is above the standing approval's "
                f"${approval.cap_usd:.2f}")
    return None


def confirm_standing(prompt: ConfirmPrompt, approval: config.StandingApproval, *, now: float, plan_cap_usd: float,
                     say: Callable[[str], None]) -> None:
    """The standing approval in place of the typed confirmation [AD162]: raise GateRefused("confirm")
    when it does not cover this run; else print the facts the prompt shows, and what covers them."""
    problem = standing_problem(approval, arm=prompt.arm, now=now, plan_cap_usd=plan_cap_usd)
    if problem is not None:
        raise GateRefused("confirm", f"refused: {problem}; nothing was started")
    say(prompt_facts(prompt)
        + f"  confirmed by:    the owner's standing approval of {_utc(approval.approved_at)} "
          f"(up to ${approval.cap_usd:.2f} in all, until {_utc(approval.expires_at)})")


# =============================================================================================
# Run lock [T6]


class RunLock:
    """The run's lock file, `<state>/runs/<run_id>.lock`, held with flock [T6].

    The run process holds it for its whole life; `teardown --run`, `bills`, `ack` and any events
    repair take it without blocking and refuse while another process holds it, so two processes
    never write one run's events or state at once. The file is never deleted (deleting it would let
    a second process lock a new file while the first still holds the old one); the lock itself
    ends with the descriptor, so a crashed process never leaves a stale lock.
    """

    def __init__(self, state_dir: PathLike, run_id: str) -> None:
        if not _valid_run_id(run_id):
            raise ValueError(f"run_id must match {_RUN_ID.pattern}")
        self.run_id = run_id
        self.path = Path(state_dir) / "runs" / f"{run_id}.lock"
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self, *, blocking: bool = False) -> RunLock:
        """Take the lock (LOCK_EX, with LOCK_NB unless `blocking`); RunLocked when another
        process (or another RunLock object of this process) holds it. A no-op when held here."""
        if self._fd is not None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(self.path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise RunLocked("lock", f"refused: run {self.run_id} is locked by another process (its run, "
                                        "teardown --run, bills or ack); wait for it to finish") from None
            raise
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> RunLock:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


# =============================================================================================
# Arm gates, the preview gate, pilot repeats and price plausibility [ST4, L7, AD16, AD18, AD43,
# AD47, AD58, AD62]


def _run_states(states: Iterable[Any], function: str) -> list[guards.RunState]:
    """`states` as a list of `guards.RunState` objects, the ones `guards.load_all_states` returns
    [AD100]; raises TypeError for anything else.

    The gates that judge runs by their state (ledger_problems, arm_gate_problems, standing_waivers,
    preview_gate_problems) decide only through RunState's own methods (`run_id`,
    `last_deletion_wall()`, `teardown_proven()`), so no second copy of a guards rule lives here. A
    state-file mapping (or a list of them, or a stand-in object) is refused, never read.
    """
    from s2zbench import guards  # the class only; importing gates loads nothing else

    if isinstance(states, (Mapping, str, bytes)) or not isinstance(states, Iterable):
        raise TypeError(f"gates.{function} takes a list of RunState objects from guards.load_all_states, "
                        f"not a {type(states).__name__}")
    out = []
    for state in states:
        if not isinstance(state, guards.RunState):
            what = (f"a state-file mapping ({type(state).__name__})" if isinstance(state, Mapping)
                    else f"a {type(state).__name__}")
            raise TypeError(f"gates.{function} takes RunState objects from guards.load_all_states, not {what}: "
                            "the RunState methods decide deletions, vanished ids and the teardown proof [AD100]")
        out.append(state)
    return out


def _state_by_run(states: Iterable[Any], function: str) -> dict[str, guards.RunState]:
    return {state.run_id: state for state in _run_states(states, function)}


def _teardown_proven(by_run: Mapping[str, guards.RunState], run: Any) -> bool:
    """The ledger run's state proves its teardown finished: RunState.teardown_proven() [AD18, AD100]."""
    run_id = _get(run, "run_id")
    state = by_run.get(run_id) if isinstance(run_id, str) else None
    return state is not None and state.teardown_proven()


def _settled(run: Any) -> bool:
    bill = _get(run, "bill")
    return isinstance(bill, Mapping) and bill.get("settled") is True


def arm_gate_problems(arm_id: str, account_label: str, *, ledger: Any,
                      states: Iterable[guards.RunState]) -> list[str]:
    """Whether the pilot arms have opened the gate for this arm on this account [ST4, AD18].

    E0: none. E1–E4: some ledger run of E0 on the account with status completed (or stopped with
    stop_reason no_scale_down, a calibration finding) whose state's `RunState.teardown_proven()`
    holds: at least one created id, every created id deleted with proof delete_404_relist, no
    vanished id and no pending create [AD100]. E2–E4 also: the latest E1 run (ledger order)
    completed, with a settled bill and no bound_check_failed marker (acknowledged or not), and the
    latest E0 run on the account with a settled bill and no such marker. The freeze, the freeze
    record, the markers and the preview gate have their own checks. `states` are the RunState
    objects from guards.load_all_states; anything else raises TypeError [AD100].
    """
    by_run = _state_by_run(states, "arm_gate_problems")
    arm = arm_id.strip().upper() if isinstance(arm_id, str) else arm_id
    if arm not in constants.ARM_CAPS_USD:
        return [f"unknown arm {arm_id!r}: arms are {', '.join(constants.ARM_CAPS_USD)}"]
    if arm == constants.CALIBRATION_ARM:
        return []
    runs = _ledger_runs(ledger)
    e0_runs = [run for run in runs if _same_arm(_get(run, "arm"), constants.CALIBRATION_ARM)
               and _get(run, "account_label") == account_label]
    problems: list[str] = []
    opened = any(
        (_get(run, "status") == "completed"
         or (_get(run, "status") == "stopped" and _get(run, "stop_reason") == "no_scale_down"))
        and _teardown_proven(by_run, run)
        for run in e0_runs
    )
    if not opened:
        problems.append(f"no E0 run on account {account_label} has opened the arm gates: one needs ledger status "
                        "completed (or stopped with no_scale_down) and a finished teardown with every endpoint "
                        "proven deleted and no vanished id; run E0 on this account (again)")
    if arm in constants.CONFIRMATORY_ARMS:
        e1_runs = [run for run in runs if _same_arm(_get(run, "arm"), PILOT_ARM)]
        if not e1_runs:
            problems.append(f"no {PILOT_ARM} run is in the ledger; {arm} needs the latest {PILOT_ARM} run completed, "
                            "with a settled bill and no bound_check_failed marker")
        else:
            problems.extend(_latest_pilot_problems(e1_runs[-1], f"the latest {PILOT_ARM} run", ledger,
                                                   need_completed=True))
        if not e0_runs:
            problems.append(f"no E0 run on account {account_label} is in the ledger; {arm} needs its latest E0 run "
                            "with a settled bill and no bound_check_failed marker")
        else:
            problems.extend(_latest_pilot_problems(e0_runs[-1], f"the latest E0 run on account {account_label}",
                                                   ledger, need_completed=False))
    return problems


def _latest_pilot_problems(run: Any, what: str, ledger: Any, *, need_completed: bool) -> list[str]:
    run_id = _get(run, "run_id")
    problems = []
    if need_completed and _get(run, "status") != "completed":
        problems.append(f"{what} ({run_id}) has ledger status {_get(run, 'status')}, not completed")
    if not _settled(run):
        problems.append(f"{what} ({run_id}) has no settled bill (read its bill at least 24 h after its last "
                        "confirmed deletion)")
    if ledger.has_marker("bound_check_failed", run_id):
        problems.append(f"{what} ({run_id}) has a bound_check_failed marker (acknowledged or not)")
    return problems


def standing_waivers(ledger: Any, states: Iterable[guards.RunState]) -> frozenset[str]:
    """The run ids whose ledger waiver stands, for preview_gate_problems' `waived` [AD43, AD58].

    Each run is judged by `Ledger.waiver_stands(run, last_deletion_wall=<its state's
    RunState.last_deletion_wall()>)` (None for a run without a state): a waiver covers only the
    deletion it was made after (made at least BILL_SETTLE_S after it), so a run re-opened and
    deleted again needs a new read or waiver. `states` are the RunState objects from
    guards.load_all_states; anything else raises TypeError [AD100].
    """
    by_run = _state_by_run(states, "standing_waivers")
    standing = set()
    for run in _ledger_runs(ledger):
        run_id = _get(run, "run_id")
        if _get(run, "waiver") is None or not isinstance(run_id, str):
            continue
        state = by_run.get(run_id)
        wall = state.last_deletion_wall() if state is not None else None
        if ledger.waiver_stands(run, last_deletion_wall=wall):
            standing.add(run_id)
    return frozenset(standing)


def preview_gate_problems(states: Iterable[guards.RunState], read_walls: Mapping[str, Iterable[float]], now: float,
                          *, waived: Iterable[str] = frozenset(), exclude_run_id: str | None = None) -> list[str]:
    """One problem per run with a confirmed deletion and no 2 h bill read, naming it and the time
    its read was due [AD16, AD43, AD58].

    A run whose last confirmed deletion d (`RunState.last_deletion_wall()`) is known needs a
    counted read (`read_walls`, which holds only reads that Ledger.record_bill recorded) with
    read_wall ≥ d + BILL_SETTLE_S, or a standing waiver (`waived`, from standing_waivers). The gate
    never lapses, however long ago d was: a residual risk whose charges fail the bound check in that
    read must stop the study before the next run, so every run waits for the previous run's read
    (about 2 h between runs). `states` are the RunState objects from guards.load_all_states;
    anything else raises TypeError [AD100].
    """
    waived_ids = set(waived)
    problems = []
    for run_id, state in sorted(_state_by_run(states, "preview_gate_problems").items()):
        if run_id == exclude_run_id or run_id in waived_ids:
            continue
        deleted = state.last_deletion_wall()
        if deleted is None:
            continue
        due = deleted + constants.BILL_SETTLE_S
        reads = [wall for wall in read_walls.get(run_id, ()) if _is_number(wall)]
        if any(wall >= due for wall in reads):
            continue
        when = f"due since {_utc(due)}" if now >= due else f"due at {_utc(due)}, in {math.ceil((due - now) / 60)} min"
        problems.append(f"run {run_id} has no counted bill read made at least 2 h after its last confirmed deletion "
                        f"({when}): read it with `bills --run {run_id}`, or waive an unreadable bill with "
                        f"`bills --run {run_id} --waive --reason TEXT`")
    return problems


def pilot_repeat_problem(arm_id: str, account_label: str, *, ledger: Any, run_starts: Mapping[str, Any],
                         protocol_sha256: str, code_sha256: str) -> str | None:
    """Refuse to repeat a failed pilot run unchanged [AD47, AD62].

    For E1, every earlier ledger run of E1; for E0, every earlier ledger run of E0 on the account.
    Of these, the runs whose run_start has this PROTOCOL.md SHA-256 and this code hash (a run
    without a run_start created no endpoint and is skipped). A problem when any of them has a
    bound_check_failed or bill_below_floor marker, acknowledged or not, whichever run is the
    latest: such a marker can appear at a 24 h read after a repeat has started, so judging only the
    latest run would let a third unchanged run through. None for other arms or when no run fails.
    """
    arm = arm_id.strip().upper() if isinstance(arm_id, str) else arm_id
    if arm not in constants.PILOT_ARMS:
        return None
    failed = []
    for run in _ledger_runs(ledger):
        run_id = _get(run, "run_id")
        if not _same_arm(_get(run, "arm"), arm):
            continue
        if arm == constants.CALIBRATION_ARM and _get(run, "account_label") != account_label:
            continue
        start = run_starts.get(run_id) if isinstance(run_id, str) else None
        if not isinstance(start, Mapping):
            continue
        if start.get("protocol_sha256") != protocol_sha256 or start.get("code_sha256") != code_sha256:
            continue
        reasons = [reason for reason in ("bound_check_failed", "bill_below_floor") if ledger.has_marker(reason, run_id)]
        if reasons:
            failed.append(f"{run_id} ({', '.join(reasons)})")
    if not failed:
        return None
    where = f" on account {account_label}" if arm == constants.CALIBRATION_ARM else ""
    return (f"refused: an earlier {arm} run{where} with this PROTOCOL.md SHA-256 and this code hash failed its bill "
            f"checks: {', '.join(failed)}. A failed pilot run is not repeated unchanged. A section-10 pilot "
            "amendment or a section-10 note naming a documented platform incident (either changes PROTOCOL.md's "
            "SHA-256), or a harness fix (a new code hash), lifts this; after the confirmatory freeze PROTOCOL.md is "
            "never edited, so only a harness fix lifts it")


def price_problems(rates: Mapping[str, Any], allowed_types: Iterable[str]) -> list[str]:
    """Allowed GPU types with no documented list price, or a catalog serverless price below
    MIN_PRICE_FRACTION of it [L7]: an implausibly low price would make every bound too low."""
    problems = []
    for gpu_type in allowed_types:
        listed = constants.LIST_PRICES_USD_S.get(gpu_type)
        if listed is None:
            problems.append(f"{gpu_type}: no documented list price (constants.LIST_PRICES_USD_S)")
            continue
        rate = rates.get(gpu_type)
        if not _is_number(rate):
            problems.append(f"{gpu_type}: the catalog shows no serverless price")
        elif rate < constants.MIN_PRICE_FRACTION * listed:
            problems.append(f"{gpu_type}: the catalog price ${rate:.6f}/s is below "
                            f"{constants.MIN_PRICE_FRACTION:.0%} of the list price ${listed:.6f}/s")
    return problems


def price_lines(rates: Mapping[str, Any], allowed_types: Iterable[str]) -> list[str]:
    """"catalog vs list" lines for preflight to print, one per allowed type."""
    lines = []
    for gpu_type in allowed_types:
        listed = constants.LIST_PRICES_USD_S.get(gpu_type)
        rate = rates.get(gpu_type)
        catalog = f"${rate:.6f}/s" if _is_number(rate) else "none"
        if listed is None:
            lines.append(f"{gpu_type}: catalog {catalog}, list price unknown")
        elif _is_number(rate):
            lines.append(f"{gpu_type}: catalog {catalog}, list ${listed:.6f}/s ({rate / listed:.0%} of list)")
        else:
            lines.append(f"{gpu_type}: catalog {catalog}, list ${listed:.6f}/s")
    return lines


# =============================================================================================
# Production reserve and snapshot [L9, L10, AD14]


def reserve_problem(balance_usd: float | None, projected_usd: float, drain_reserve_usd: float,
                    reserve_usd: float | None, *, spend_per_h_usd: float | None) -> str | None:
    """Preflight's production reserve [L9, AD14]: a problem when the balance cannot be read, when
    the account has no production_reserve_usd or no production_spend_usd_per_h (both are required
    to spend), or when balance − projected worst − drain reserve < the reserve."""
    if not _is_number(balance_usd):
        return "refused: the account balance cannot be read, so the production reserve cannot be checked"
    if reserve_usd is None:
        return "refused: the account has no production_reserve_usd in the private config (required to spend)"
    if spend_per_h_usd is None:
        return "refused: the account has no production_spend_usd_per_h in the private config (required to spend)"
    for name, value in (("production_reserve_usd", reserve_usd), ("production_spend_usd_per_h", spend_per_h_usd),
                        ("the projected worst case", projected_usd), ("the drain reserve", drain_reserve_usd)):
        if not _is_number(value) or value < 0:
            return f"refused: {name} must be a number >= 0"
    left = balance_usd - projected_usd - drain_reserve_usd
    if left < reserve_usd:
        return (f"refused: balance ${balance_usd:.2f} - projected worst ${projected_usd:.2f} - drain reserve "
                f"${drain_reserve_usd:.2f} = ${left:.2f}, below the production reserve ${reserve_usd:.2f}")
    return None


_SNAPSHOT_FIELDS = ("name", "workers_min", "workers_max", "idle_timeout")


def _deny_fold(value: str) -> str:
    """The guards' own deny-list fold (stripped, case-folded) [AD136], so the production snapshot
    holds exactly the endpoints that account_guard and Guard.check protect; no second copy of the
    rule lives here."""
    from s2zbench import guards  # the rule only; importing gates loads nothing else

    return guards._fold(value)


def _production_ids(private: Any, account_label: str) -> frozenset[str]:
    """The account's deny-listed ids, folded by the guards' rule [AD136]."""
    accounts = _get(private, "accounts") or {}
    account = accounts.get(account_label) if isinstance(accounts, Mapping) else None
    if account is None:
        raise ValueError(f"the private config has no account {account_label!r}")
    ids = _get(account, "production_endpoint_ids") or ()
    return frozenset(_deny_fold(i) for i in ids if isinstance(i, str))


def _inventory_rows(inventory: Any) -> list[Mapping[str, Any]]:
    if isinstance(inventory, Mapping):
        inventory = inventory.get("endpoints")
    if not isinstance(inventory, (list, tuple)):
        raise ValueError("the inventory must be the list of endpoint rows from api.list_endpoints")
    return [row for row in inventory if isinstance(row, Mapping)]


def production_snapshot(inventory: Any, private: Any, account_label: str, t_wall: float) -> dict[str, Any]:
    """The account's deny-listed endpoints as `list_endpoints` shows them [L10], sorted by id.

    Taken from the endpoint list only, never by reading a protected endpoint, before a run and
    compared after every teardown, so a change the harness may have caused sets a marker. Rows are
    selected by the guards' case-folding rule [AD136] (an id is kept as RunPod lists it), so an id
    the deny-list spells in another letter case is snapshotted like the guards protect it.
    """
    own = _production_ids(private, account_label)
    endpoints = []
    for row in _inventory_rows(inventory):
        if not isinstance(row.get("id"), str) or _deny_fold(row["id"]) not in own:
            continue
        workers = row.get("workers") if isinstance(row.get("workers"), Mapping) else {}
        endpoints.append({"id": row["id"], "name": row.get("name"), "workers_min": workers.get("min"),
                          "workers_max": workers.get("max"), "idle_timeout": workers.get("idleTimeout")})
    endpoints.sort(key=lambda e: (e["id"], json.dumps(e, sort_keys=True, default=str)))
    return {"account_label": account_label, "t_wall": t_wall, "endpoints": endpoints}


def _snapshot_path(private_dir: PathLike, run_id: str) -> Path:
    if not _valid_run_id(run_id):
        raise ValueError(f"run_id must match {_RUN_ID.pattern}")
    return Path(private_dir) / "snapshots" / f"{run_id}.json"


def save_snapshot(private_dir: PathLike, run_id: str, snapshot: Mapping[str, Any]) -> Path:
    """Write `<private_dir>/snapshots/<run_id>.json` create-only, directory mode 700 and file mode
    600 (it names production endpoints, so it lives in private/, never in data/)."""
    path = _snapshot_path(private_dir, run_id)
    text = json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags, 0o600)
    try:
        view = memoryview(text.encode("utf-8"))
        while view:
            view = view[os.write(fd, view):]
        os.fchmod(fd, 0o600)
        jsonl.full_fsync(fd)
    finally:
        os.close(fd)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        jsonl.full_fsync(directory)
    finally:
        os.close(directory)
    return path


def load_snapshot(private_dir: PathLike, run_id: str) -> dict[str, Any] | None:
    """The saved snapshot, or None when the run has none."""
    path = _snapshot_path(private_dir, run_id)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    snapshot = json.loads(text)
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("endpoints"), list):
        raise ValueError(f"{path}: not a production snapshot")
    return snapshot


def _snapshot_index(snapshot: Mapping[str, Any]) -> dict[str, tuple[tuple[Any, ...], ...]]:
    grouped: dict[str, list[tuple[Any, ...]]] = {}
    for entry in snapshot.get("endpoints") or []:
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str):
            grouped.setdefault(entry["id"], []).append(tuple(entry.get(f) for f in _SNAPSHOT_FIELDS))
    return {eid: tuple(sorted(values, key=repr)) for eid, values in grouped.items()}


def snapshot_changes(old: Mapping[str, Any], inventory: Any, private: Any, account_label: str) -> int:
    """How the production endpoints changed since `old` [L10]: 1 per id that disappeared or
    appeared, plus 1 per id whose name, workers_min, workers_max or idle_timeout changed."""
    if not isinstance(old, Mapping):
        raise ValueError("old must be a saved production snapshot (load_snapshot returned None?)")
    if old.get("account_label") != account_label:
        raise ValueError("the snapshot belongs to another account")
    before = _snapshot_index(old)
    after = _snapshot_index(production_snapshot(inventory, private, account_label, 0.0))
    return sum(1 for eid in before.keys() | after.keys() if before.get(eid) != after.get(eid))


# =============================================================================================
# Account identity [T4.5]


def account_identity_hash(salt_value: str, account_id: str) -> str:
    """Hex HMAC-SHA256, keyed with the salt, of b"s2zb.account:" + the account id [T4.5].

    Only this hash is ever stored: the id is never logged or written raw, and without the salt
    the hash cannot be matched to an account.
    """
    if not isinstance(salt_value, str) or not salt_value:
        raise ValueError("the salt value must be a non-empty string")
    if not isinstance(account_id, str) or not account_id:
        raise ValueError("the account id must be a non-empty string")
    return hmac.new(salt_value.encode("utf-8"), b"s2zb.account:" + account_id.encode("utf-8"),
                    hashlib.sha256).hexdigest()


# =============================================================================================
# Clock offset [A4]


def clock_offset_interval(sample: Any) -> tuple[float, float] | None:
    """The bounds of RunPod's clock minus the client's from one Date header [A4]:
    (date − t_recv, date + 1 − t_send); the Date header has whole seconds. None for no sample, so
    `clock_offset_problem(clock_offset_interval(client.last_date))` reports the missing sample."""
    if sample is None:
        return None
    values = []
    for name in ("t_send", "t_recv", "date"):
        value = getattr(sample, name, None)
        if not _is_number(value):
            raise ValueError(f"the Date sample's {name} must be a finite number")
        values.append(float(value))
    t_send, t_recv, date = values
    return (date - t_recv, date + 1.0 - t_send)


def clock_offset_problem(interval: tuple[float, float] | None) -> str | None:
    """A problem when the whole offset interval lies outside ±CLOCK_OFFSET_LIMIT_S, or when no
    sample exists (the offset cannot be bounded) [A4]."""
    limit = constants.CLOCK_OFFSET_LIMIT_S
    if interval is None:
        return "no RunPod answer carried a Date header, so the clock offset cannot be bounded"
    lo, hi = interval
    if not (_is_number(lo) and _is_number(hi)) or lo > hi:
        return "the clock-offset interval is not a valid interval; retry"
    if lo > limit or hi < -limit:
        return (f"the client clock differs from RunPod's by more than {limit} s: RunPod minus client lies in "
                f"[{lo:.2f}, {hi:.2f}] s; sync the clock (NTP) and retry")
    return None


# =============================================================================================
# Notifications [L8]


OSASCRIPT = "/usr/bin/osascript"
NOTIFY_EVENTS = ("run_end", "teardown_incomplete", "marker")
NOTIFY_TIMEOUT_S = 10
_NOTIFY_UNSAFE = re.compile(r"[^A-Za-z0-9 _.-]")


def notification_text(event: str, *, arm: str | None = None, model: str | None = None,
                      status: str | None = None) -> str:
    """The notification's text: the event, the arm, the model and the status, with every character
    outside [A-Za-z0-9 _.-] replaced by "?", so nothing can break out of the AppleScript string."""
    text = f"{event.replace('_', ' ')}: {arm or '-'} {model or '-'} {status or ''}"
    return _NOTIFY_UNSAFE.sub("?", text)


def notify(event: str, *, arm: str | None = None, model: str | None = None, status: str | None = None,
           runner: Callable[..., Any] = subprocess.run) -> bool:
    """A best-effort macOS notification for a run end, an unfinished teardown or a new marker [L8].

    It never carries an id, a name or an amount, never raises, and returns whether osascript
    exited 0: the ledger and the events stay the record, the notification only draws the owner's
    attention.
    """
    try:
        if event not in NOTIFY_EVENTS:
            return False
        text = notification_text(event, arm=arm, model=model, status=status)
        proc = runner([OSASCRIPT, "-e", f'display notification "{text}" with title "s2zbench"'],
                      timeout=NOTIFY_TIMEOUT_S, capture_output=True, stdin=subprocess.DEVNULL, check=False)
        return getattr(proc, "returncode", 1) == 0
    except Exception:  # noqa: BLE001 - best effort by contract
        return False

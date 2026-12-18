"""Pack the benchmark handler into one endpoint variable and build the container command.

Why this exists: the production images run unchanged, so the only way to get the benchmark
handler into a worker is to override the container command. That command must be the same for
every image and must survive RunPod's handling of `cmd`. Hence one `python -c` program
(DECODER) with no spaces and no single quotes. It unpacks the handler from BENCH_HANDLER_B64
and runs it as __main__, the way production runs handler.py.

It also holds the CPython 3.10 gate [H5]. The schnell image runs apt CPython 3.10, and
build_payload's grammar check under feature_version (3, 10) is best effort only: it accepts some
3.11+ syntax and cannot see 3.11+ library names. So `plan` compiles the handler under a real
CPython 3.10 (find_python310, check_py310) and a test lints the handler against PY311_NAMES.

Standard library only: the driver process that imports this module holds API keys.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import os
import re
import subprocess
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Above this size the base64 payload (the endpoint env value) is flagged. Linux caps one
# environment string at 128 KiB and RunPod's own limit is unknown, so stay well below both.
WARN_B64_BYTES = 32 * 1024

# The handler must run on the oldest interpreter among the images: apt CPython 3.10 (schnell).
MIN_IMAGE_PYTHON = (3, 10)

# Records T0 first, then points sys.path[0] at the app root (production's script-mode
# sys.path), then decompresses the handler and execs it in a fresh __main__ namespace.
# The compile() filename makes tracebacks name <app root>/bench_handler.py.
DECODER = (
    'T=__import__("time");'
    'T0={"wall":T.time(),"mono":T.monotonic(),'
    '"boot":T.clock_gettime(getattr(T,"CLOCK_BOOTTIME",T.CLOCK_MONOTONIC))};'
    'O=__import__("os");S=__import__("sys");'
    'A=O.environ.get("BENCH_APP_ROOT","/app");S.path[0]=A;'
    'C=__import__("zlib").decompress(__import__("base64").b64decode(O.environ["BENCH_HANDLER_B64"]));'
    'exec(compile(C,A+"/bench_handler.py","exec"),'
    '{"__name__":"__main__","BENCH_T0":T0,"BENCH_SRC_SHA256":__import__("hashlib").sha256(C).hexdigest()})'
)

# Interpreter argv per image convention (ARCHITECTURE.md, "GPU images"). Only `cmd` is ever
# sent, so the schnell image keeps its NVIDIA entrypoint wrapper, as in production.
_INTERPRETERS: dict[str, tuple[str, ...]] = {
    "v2-nvidia": ("python3", "-u"),
    "v3-venv": ("/opt/venv/bin/python",),
}
CONVENTIONS = tuple(_INTERPRETERS)


@dataclass(frozen=True)
class Payload:
    """The handler as shipped: b64 goes into BENCH_HANDLER_B64; sha256 is of the raw source."""

    b64: str
    sha256: str
    raw_bytes: int
    b64_bytes: int


def encode_source(raw: bytes) -> str:
    """zlib level 9, then base64: the exact inverse of what DECODER does."""
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def decode_payload(b64: str) -> bytes:
    """Recover the handler source, e.g. to check that an endpoint GET round-trips the payload."""
    return zlib.decompress(base64.b64decode(b64, validate=True))


def build_payload(handler_path: str | os.PathLike[str]) -> Payload:
    """Read, syntax-check and encode the handler.

    The syntax check uses the oldest image interpreter's grammar (best effort), because a
    handler that cannot compile would crash every worker it reaches, on our bill. Warns when
    the base64 payload exceeds WARN_B64_BYTES.
    """
    path = Path(handler_path)
    raw = path.read_bytes()
    ast.parse(raw, filename=str(path), feature_version=MIN_IMAGE_PYTHON)
    b64 = encode_source(raw)
    payload = Payload(b64=b64, sha256=hashlib.sha256(raw).hexdigest(), raw_bytes=len(raw), b64_bytes=len(b64))
    if payload.b64_bytes > WARN_B64_BYTES:
        warnings.warn(
            f"handler payload is {payload.b64_bytes} bytes of base64 (limit {WARN_B64_BYTES}); "
            "RunPod's env size limit is unknown, so keep the handler small",
            stacklevel=2,
        )
    return payload


def cmd_for(convention: str) -> list[str]:
    """The container `cmd` for an image convention; a new list each call so callers may mutate it."""
    try:
        interpreter = _INTERPRETERS[convention]
    except (KeyError, TypeError):
        raise ValueError(f"unknown convention {convention!r}; expected one of {', '.join(CONVENTIONS)}") from None
    return [*interpreter, "-c", DECODER]


# ---- the CPython 3.10 gate [H5] -----------------------------------------------------------------


class PayloadError(Exception):
    """The CPython 3.10 gate failed: no usable interpreter, or the handler does not compile under
    it. Messages name the step that failed, never the handler source, an env value or a full path
    (paths name the owner's home directory)."""


Runner = Callable[..., Any]  # subprocess.run's signature; tests inject a fake

PY310_TIMEOUT_S = 60.0
# Where uv keeps the interpreters it manages: <home>/.local/share/uv/python/cpython-3.10.<patch>-...
UV_PYTHON_PARTS = (".local", "share", "uv", "python")
# Final releases only: the patch number is followed by "-" (or "+", a build variant), never by a
# pre-release tag such as "rc1", and "cpython-3.100..." does not match.
_UV_310_DIR_RE = re.compile(r"cpython-3\.10\.(\d+)(?:[-+][^/]*)?")
VERSION_PROBE = "import sys; print(sys.version_info[:2])"
VERSION_WANTED = "(3, 10)"
COMPILE_PROBE = "import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')"


def find_python310(configured: str | None, home: str) -> str | None:
    """The interpreter for the 3.10 gate: private [tools].python310 when given (it must be an
    absolute path to an existing file, else PayloadError), else the highest patch version of
    <home>/.local/share/uv/python/cpython-3.10*/bin/python3.10, else None (`plan` then refuses).

    Only an absolute `home` is searched: a relative one would resolve against whatever directory
    `plan` started in, and the file found is executed. Whether the file really is CPython 3.10 is
    check_py310's question."""
    if configured is not None:
        if not isinstance(configured, str) or not os.path.isabs(configured):
            raise PayloadError("[tools].python310 must be an absolute path to a CPython 3.10 interpreter")
        if not os.path.isfile(configured):
            raise PayloadError("[tools].python310 names no existing file")
        return configured
    if not isinstance(home, str) or not os.path.isabs(home):
        return None
    best: tuple[tuple[int, str], Path] | None = None
    for directory in Path(home, *UV_PYTHON_PARTS).glob("cpython-3.10*"):
        match = _UV_310_DIR_RE.fullmatch(directory.name)
        candidate = directory / "bin" / "python3.10"
        if match is None or not candidate.is_file():
            continue
        key = (int(match.group(1)), directory.name)  # the name breaks ties deterministically
        if best is None or key > best[0]:
            best = (key, candidate)
    return None if best is None else str(best[1])


def check_py310(handler_path: str | os.PathLike[str], interpreter: str, *, runner: Runner = subprocess.run) -> None:
    """Raise PayloadError unless `interpreter` is CPython 3.10 and compiles the handler.

    Both steps run `interpreter -I -S -c ...` with an empty environment, a 60 s timeout and
    captured output, so nothing from the owner's shell (PYTHONPATH, a sitecustomize) can make a
    handler compile here that a worker's interpreter would refuse. The version check comes
    first: a compile under any other version proves nothing about the schnell image."""
    if not isinstance(interpreter, str) or not os.path.isabs(interpreter):
        raise PayloadError("the CPython 3.10 interpreter must be given as an absolute path")
    handler = Path(handler_path)
    if not handler.is_file():
        raise PayloadError(f"the handler file {handler.name} is missing")
    step = "the version check"
    version = _run_probe(step, [interpreter, "-I", "-S", "-c", VERSION_PROBE], runner)
    if version.returncode != 0:
        raise PayloadError(f"{step}: the interpreter exited with status {version.returncode}")
    printed = _text(version.stdout).strip()
    if printed != VERSION_WANTED:
        seen = f"Python {printed[1:-1].replace(', ', '.')}" if re.fullmatch(r"\(\d+, \d+\)", printed) else "no version"
        raise PayloadError(f"{step}: the interpreter is not CPython 3.10 (it reported {seen})")
    step = "the 3.10 compile"
    done = _run_probe(step, [interpreter, "-I", "-S", "-c", COMPILE_PROBE, str(handler.resolve())], runner)
    if done.returncode != 0:
        raise PayloadError(
            f"{step}: {handler.name} does not compile under CPython 3.10 ({_failure_summary(done)})"
        )


def _run_probe(step: str, argv: list[str], runner: Runner) -> Any:
    try:
        return runner(
            argv, env={}, timeout=PY310_TIMEOUT_S, capture_output=True, text=True, stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise PayloadError(f"{step}: no answer within {PY310_TIMEOUT_S:g} s") from None
    except (OSError, ValueError) as exc:
        raise PayloadError(f"{step}: the interpreter could not be started ({type(exc).__name__})") from None


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value if isinstance(value, str) else ""


_ERROR_LINE_RE = re.compile(r"([A-Za-z_][\w.]*)(?::|$)")  # "SyntaxError: invalid syntax"
_FRAME_LINE_RE = re.compile(r'\s*File "(.*)", line (\d+)')


def _failure_summary(done: Any) -> str:
    """The error class and line number from a compile failure's traceback, e.g. "SyntaxError at
    line 12". The traceback also quotes the offending source line, which is never passed on."""
    lines = [line for line in _text(done.stderr).splitlines() if line.strip()]
    errors = [m.group(1) for m in map(_ERROR_LINE_RE.match, lines) if m]
    frames = [m.group(2) for m in map(_FRAME_LINE_RE.match, lines) if m and m.group(1) != "<string>"]
    if not errors:
        return f"exit status {done.returncode}"
    return f"{errors[-1]} at line {frames[-1]}" if frames else errors[-1]


# The lint's deny-list [H5]: standard-library names that CPython 3.10 lacks (3.11 and later). A
# bare name ("tomllib", "TaskGroup") must not occur anywhere: as a name, an attribute, an import
# or a module. "module.attr" must not be imported from that module or read from it. "except*" is
# syntax (exception groups). tests/test_bench_handler.py fails when the handler names one.
PY311_NAMES = (
    # syntax
    "except*",
    # 3.11
    "tomllib", "wsgiref.types",
    "ExceptionGroup", "BaseExceptionGroup", "add_note",
    "TaskGroup", "asyncio.timeout", "asyncio.timeout_at", "asyncio.Timeout", "asyncio.Runner",
    "asyncio.Barrier", "asyncio.BrokenBarrierError",
    "StrEnum", "enum.ReprEnum", "enum.EnumCheck", "enum.FlagBoundary", "enum.verify", "enum.member",
    "enum.nonmember", "enum.global_enum", "enum.show_flag_values",
    "typing.Self", "typing.LiteralString", "typing.Never", "typing.assert_never", "typing.assert_type",
    "typing.reveal_type", "typing.dataclass_transform", "typing.Required", "typing.NotRequired",
    "typing.TypeVarTuple", "typing.Unpack", "typing.get_overloads", "typing.clear_overloads",
    "datetime.UTC", "hashlib.file_digest", "contextlib.chdir", "operator.call", "sys.exception",
    "inspect.getmembers_static", "inspect.ismethodwrapper", "locale.getencoding",
    "logging.getLevelNamesMapping", "math.cbrt", "math.exp2", "re.NOFLAG",
    # 3.12
    "itertools.batched", "typing.override", "typing.TypeAliasType", "math.sumprod",
    "os.path.isjunction", "os.path.splitroot", "sys.monitoring", "sys.activate_stack_trampoline",
    "logging.getHandlerByName", "logging.getHandlerNames", "inspect.markcoroutinefunction",
    "types.get_original_bases", "calendar.Month", "calendar.Day",
    # 3.13
    "PythonFinalizationError", "warnings.deprecated", "copy.replace", "typing.ReadOnly", "typing.TypeIs",
    "typing.NoDefault",
)


def py311_names_in(source: str | bytes) -> list[str]:
    """The PY311_NAMES entries that `source` names, sorted (the lint behind H5's handler test).

    Names are read from the syntax tree, not the text, so comments and strings do not count;
    `import typing as t; t.Self` and `from typing import Self` both name "typing.Self". A
    SyntaxError propagates: such a source fails build_payload's own check first."""
    tree = ast.parse(source)
    bare = {name for name in PY311_NAMES if "." not in name and name != "except*"}
    dotted = {name for name in PY311_NAMES if "." in name}
    aliases = _import_aliases(tree)
    found: set[str] = set()
    for node in ast.walk(tree):
        found.update(_names_of_node(node, aliases, bare, dotted))
    return sorted(found)


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> the dotted path it was imported as: `import a.b` binds a to "a", `import a.b
    as x` binds x to "a.b", and `from a import b as y` binds y to "a.b"."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is None:
                    head = alias.name.split(".")[0]
                    aliases[head] = head
                else:
                    aliases[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _names_of_node(node: ast.AST, aliases: dict[str, str], bare: set[str], dotted: set[str]) -> set[str]:
    """The deny-listed names one syntax node uses."""
    try_star = getattr(ast, "TryStar", None)  # Python 3.11+ parses except* into this node
    if try_star is not None and isinstance(node, try_star):
        return {"except*"}
    if isinstance(node, ast.Import):
        paths = [alias.name for alias in node.names]
        return _path_hits(paths, bare, dotted)
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        paths = [module] + [f"{module}.{alias.name}" if module else alias.name for alias in node.names]
        return _path_hits([p for p in paths if p], bare, dotted)
    if isinstance(node, ast.Attribute):
        path = _dotted_path(node, aliases)
        hits = {node.attr} & bare
        return hits | (_path_hits([path], set(), dotted) if path else set())
    if isinstance(node, ast.Name):
        return ({node.id} | set(aliases.get(node.id, "").split("."))) & bare
    return set()


def _dotted_path(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """`a.b.c` for a chain of attributes on a name, with the name replaced by what it was imported
    as (`import typing as t`: t.Self is typing.Self); None for any other expression."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([aliases.get(node.id, node.id), *reversed(parts)])


def _path_hits(paths: list[str], bare: set[str], dotted: set[str]) -> set[str]:
    """Deny-listed names in module paths: a dotted entry equal to a path or one of its prefixes
    ("wsgiref.types" in "wsgiref.types.WSGIApplication"), and bare entries among its parts."""
    hits: set[str] = set()
    for path in paths:
        parts = path.split(".")
        prefixes = {".".join(parts[: i + 1]) for i in range(len(parts))}
        hits |= prefixes & dotted
        hits |= set(parts) & bare
    return hits

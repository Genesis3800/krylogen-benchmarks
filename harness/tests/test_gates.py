"""Tests for s2zbench.gates, the launcher bin/s2zb, and a pty-driven test of the real confirmation.

Grouped by decision: H4/AD23/AD98 (process integrity and the launcher), L4 (data folder, ledger and
simulate-flag cross-checks), H2 (pins, confirmation), H3/ST3/AD1/AD2 (provenance and freezes), T6
(run lock), ST4/AD18 (arm gates), AD16/AD43/AD58 (preview gate), AD100 (gates take only RunState
objects), AD47/AD62 (pilot repeats), L7 (prices), L9/AD14 (reserve), L10 (snapshot), T4.5
(identity), A4 (clock offset), L8 (notifications). Nothing here touches the network, the Keychain,
data/ or private/: every file lives in a temporary folder. The Ledger is stubbed with its
documented v0.5 surface (RealGuardsTests also use the real one); run states are always the guards
group's real RunState, the only kind the gates accept [AD100].
"""

from __future__ import annotations

import ast
import dataclasses
import errno
import hashlib
import hmac
import importlib.machinery
import json
import os
import pty
import py_compile
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import zipimport
from pathlib import Path
from unittest import mock

from s2zbench import config, constants, gates, guards

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "bin" / "s2zb"
T0 = 1_765_000_000.0
RUN_ID = "e1-schnell-20261206T120000Z"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"
FRAMEWORK_PY = "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"

# The launcher block of ARCHITECTURE "gates.py" (copied, not parsed: the doc-test note lists the
# tests that parse ARCHITECTURE.md, and this is not one of them).
LAUNCHER_TEXT = """#!/bin/sh
set -eu
PY='/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12'
BOOTSTRAP='import os,sys,tempfile,importlib.util as u;from importlib.machinery import all_suffixes;sys.pycache_prefix=tempfile.mkdtemp(prefix="s2zb-pyc-");r=sys.argv.pop(1);x=tuple(s for s in all_suffixes() if s!=".py");b=[t+"/"+e.name for t in ("s2zbench","handler") for e in sorted(os.scandir(os.path.join(r,t)),key=lambda e:e.name) if (e.name!="__pycache__" if e.is_dir() else e.name.lower().endswith(x))];b and (print("refused: s2zbench/ and handler/ may hold no folder other than __pycache__ and no importable file other than .py, and they hold: "+", ".join(b),file=sys.stderr),sys.exit(2));p=os.path.join(r,"s2zbench");s=u.spec_from_file_location("s2zbench",os.path.join(p,"__init__.py"),submodule_search_locations=[p]);m=u.module_from_spec(s);sys.modules["s2zbench"]=m;s.loader.exec_module(m);import s2zbench.driver as d;raise SystemExit(d.main(sys.argv[1:]))'
REPO=$(cd "$(dirname "$0")/.." && pwd -P)
exec /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=en_US.UTF-8 TERM="${TERM:-dumb}" "$PY" -I -S -c "$BOOTSTRAP" "$REPO" "$@"
"""


def tmpdir(test: unittest.TestCase) -> Path:
    d = tempfile.TemporaryDirectory()
    test.addCleanup(d.cleanup)
    return Path(os.path.realpath(d.name))


def write(path: Path, text: str = "", mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mode is not None:
        os.chmod(path, mode)
    return path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =============================================================================================
# Errors


class ErrorTests(unittest.TestCase):
    def test_gate_refused_carries_the_gate_and_prints_the_message(self):
        exc = gates.GateRefused("pins", "refused: wrong plan")
        self.assertEqual((exc.gate, exc.message, str(exc)), ("pins", "refused: wrong plan", "refused: wrong plan"))

    def test_run_locked_and_git_failed_are_gate_refusals(self):
        self.assertTrue(issubclass(gates.RunLocked, gates.GateRefused))
        failed = gates.GitFailed("provenance", "git status failed", 128)
        self.assertIsInstance(failed, gates.GateRefused)
        self.assertEqual(failed.returncode, 128)


# =============================================================================================
# H4: the launcher


class LauncherFileTests(unittest.TestCase):
    def test_the_launcher_is_the_documented_script(self):
        self.assertEqual(LAUNCHER.read_text(encoding="utf-8"), LAUNCHER_TEXT)

    def test_the_launcher_is_a_regular_file_with_mode_755(self):
        info = os.lstat(LAUNCHER)
        self.assertTrue(stat.S_ISREG(info.st_mode))
        self.assertEqual(stat.S_IMODE(info.st_mode), 0o755)

    def test_it_parses_with_launcher_constants_and_its_bootstrap_has_no_single_quote(self):
        py, bootstrap = gates.launcher_constants(LAUNCHER)
        self.assertEqual(py, FRAMEWORK_PY)
        self.assertNotIn("'", bootstrap)
        self.assertIn("sys.pycache_prefix=tempfile.mkdtemp", bootstrap)
        # [AD131] The package comes from an explicit spec; the root is never put on sys.path.
        self.assertNotIn("sys.path", bootstrap)
        self.assertIn('spec_from_file_location("s2zbench",os.path.join(p,"__init__.py"),submodule_search_locations=[p])',
                      bootstrap)
        self.assertLess(bootstrap.index("all_suffixes"), bootstrap.index("import s2zbench"))
        compile(bootstrap, "<bootstrap>", "exec")

    def test_the_shell_accepts_the_script(self):
        out = subprocess.run(["/bin/sh", "-n", str(LAUNCHER)], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_the_launcher_is_fingerprinted(self):
        self.assertIn("bin/s2zb", gates.code_fingerprint(ROOT).files)


class LauncherConstantsTests(unittest.TestCase):
    def setUp(self):
        self.dir = tmpdir(self)

    def launcher(self, text: str) -> Path:
        return write(self.dir / "s2zb", text)

    def test_reads_the_two_lines_anywhere_in_the_file(self):
        path = self.launcher("#!/bin/sh\nBOOTSTRAP='print(1)'\nX=1\nPY='/opt/py'\n")
        self.assertEqual(gates.launcher_constants(path), ("/opt/py", "print(1)"))

    def test_a_missing_or_repeated_line_refuses(self):
        for text in ("PY='/a'\n", "BOOTSTRAP='b'\n", "PY='/a'\nPY='/b'\nBOOTSTRAP='c'\n",
                     "PY='/a'\nBOOTSTRAP='c'\nBOOTSTRAP='c'\n", ""):
            with self.subTest(text=text), self.assertRaises(gates.GateRefused) as cm:
                gates.launcher_constants(self.launcher(text))
            self.assertEqual(cm.exception.gate, "process")

    def test_the_regexes_are_exact(self):
        # Double quotes, indentation, a trailing comment, a CR or an embedded quote do not count.
        for bad_py in ('PY="/a"', " PY='/a'", "PY='/a' # x", "PY='/a'\r", "PY='/a'b'", "export PY='/a'"):
            with self.subTest(line=bad_py), self.assertRaises(gates.GateRefused):
                gates.launcher_constants(self.launcher(bad_py + "\nBOOTSTRAP='b'\n"))

    def test_an_unreadable_launcher_refuses(self):
        with self.assertRaises(gates.GateRefused) as cm:
            gates.launcher_constants(self.dir / "missing")
        self.assertEqual(cm.exception.gate, "process")


STUB_DRIVER = '''
import json
from pathlib import Path

from s2zbench import gates


def main(argv):
    root = Path(__file__).resolve().parent.parent
    facts = gates.read_process_facts(root)
    print(json.dumps({"argv": argv, "problems": gates.process_problems(facts), "environ": sorted(facts.environ),
                      "root": str(facts.root)}))
    return 0
'''


@unittest.skipUnless(os.access(gates.launcher_constants(LAUNCHER)[0], os.X_OK),
                     "the launcher's framework interpreter is not installed")
class LauncherEndToEndTests(unittest.TestCase):
    """`bin/s2zb status` passes process_problems [H4].

    The launcher runs from a temporary copy of the repository whose driver is a stub that prints
    the process checks from inside the launched process: the real `status` would read the real
    data/ folder, which tests never touch.
    """

    def setUp(self):
        self.repo = tmpdir(self) / "repo"
        (self.repo / "bin").mkdir(parents=True)
        shutil.copy2(LAUNCHER, self.repo / "bin" / "s2zb")
        package = self.repo / "s2zbench"
        package.mkdir()
        for name in ("__init__.py", "constants.py", "keys.py", "jsonl.py", "gates.py"):
            shutil.copy2(ROOT / "s2zbench" / name, package / name)
        write(package / "driver.py", STUB_DRIVER)
        (self.repo / "handler").mkdir()
        shutil.copy2(ROOT / "handler" / "bench_handler.py", self.repo / "handler" / "bench_handler.py")

    def run_launcher(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        base = {"HOME": os.environ.get("HOME", "/tmp"), "PATH": "/usr/bin:/bin"}
        return subprocess.run([str(self.repo / "bin" / "s2zb"), *args], env={**base, **(env or {})},
                              capture_output=True, text=True, timeout=120)

    def launch(self, *args: str, env: dict[str, str] | None = None) -> dict:
        out = self.run_launcher(*args, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def planted_source(self, marker: Path, real: Path | None = None) -> str:
        """Code that leaves `marker` behind when it runs, then (with `real`) runs that module's source."""
        text = f"open({str(marker)!r}, 'w').write('ran')\n"
        if real is not None:
            text += f"exec(compile(open({str(real)!r}).read(), {str(real)!r}, 'exec'), globals())\n"
        return text

    def test_a_planted_sourceless_package_or_extension_module_is_refused_before_it_runs_ad131(self):
        # PI-1: s2zbench/jsonl/__init__.pyc would replace jsonl.py (gates imports it) and run before
        # any process check; an extension module would win over the .py the same way.
        marker = self.repo.parent / "planted-ran"
        source = write(self.repo.parent / "planted.py", self.planted_source(marker, self.repo / "s2zbench" / "jsonl.py"))
        (self.repo / "s2zbench" / "jsonl").mkdir()
        py_compile.compile(str(source), cfile=str(self.repo / "s2zbench" / "jsonl" / "__init__.pyc"), doraise=True)
        out = self.run_launcher("status")
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertIn("refused: s2zbench/ and handler/ may hold no folder other than __pycache__", out.stderr)
        self.assertIn("s2zbench/jsonl", out.stderr)
        self.assertEqual(out.stdout, "")
        self.assertFalse(marker.exists(), "the planted package ran")
        shutil.rmtree(self.repo / "s2zbench" / "jsonl")
        write(self.repo / "s2zbench" / "jsonl.cpython-312-darwin.so", "not a real library\n")
        out = self.run_launcher("status")
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertIn("s2zbench/jsonl.cpython-312-darwin.so", out.stderr)
        (self.repo / "s2zbench" / "jsonl.cpython-312-darwin.so").unlink()
        self.assertEqual(self.launch("status")["problems"], [])

    def test_a_root_level_module_for_a_name_the_stdlib_lacks_is_never_imported_ad131(self):
        # design-review-N1: subprocess tries `import msvcrt` and ntpath tries nt and _winapi on
        # macOS too; with the root on sys.path a root-level file of that name ran at import.
        markers = {}
        for name in ("msvcrt", "nt", "_winapi"):
            markers[name] = self.repo.parent / f"{name}-ran"
            write(self.repo / f"{name}.py", self.planted_source(markers[name])
                  + f"raise ModuleNotFoundError({name!r})\n")
        report = self.launch("status")
        self.assertEqual({name: path.exists() for name, path in markers.items()},
                         {name: False for name in markers})
        self.assertEqual(len(report["problems"]), 1, report["problems"])  # backstop 8 still names the files
        self.assertIn("Python module files lie directly in the repository root", report["problems"][0])

    def test_status_through_the_launcher_passes_every_process_check(self):
        report = self.launch("status")
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["argv"], ["status"])
        self.assertEqual(report["root"], str(self.repo))

    def test_env_i_drops_every_variable_outside_the_allow_list(self):
        hostile = {"DYLD_FRAMEWORK_PATH": "/nonexistent", "PYTHONPATH": "/nonexistent", "PYTHONHOME": "/nonexistent",
                   "RUNPOD_API_KEY": "placeholder-not-a-key", "HTTPS_PROXY": "http://127.0.0.1:9", "TERM": "xterm"}
        report = self.launch("status", "--live", env=hostile)
        self.assertEqual(report["problems"], [])
        self.assertLessEqual(set(report["environ"]), constants.ALLOWED_ENV_KEYS)
        self.assertEqual(report["argv"], ["status", "--live"])

    def test_no_bytecode_is_written_into_the_repository(self):
        self.launch("status")
        self.assertEqual(list(self.repo.rglob("__pycache__")), [])

    def test_the_same_stub_started_without_the_launcher_fails_the_checks(self):
        # The temporary root goes first on sys.path and the stub's path is checked before main()
        # runs, so this can never import the real repository's driver (which reads the real data/).
        code = ("import sys; r = sys.argv[1]; sys.path.insert(0, r); import s2zbench.driver as d; "
                "assert d.__file__.startswith(r), d.__file__; raise SystemExit(d.main(['status']))")
        out = subprocess.run([sys.executable, "-B", "-c", code, str(self.repo)], capture_output=True, text=True,
                             timeout=120, env={"HOME": os.environ.get("HOME", "/tmp"), "PATH": "/usr/bin:/bin",
                                               "S2ZB_PROBE": "1"})
        self.assertEqual(out.returncode, 0, out.stderr)
        problems = json.loads(out.stdout)["problems"]
        self.assertTrue(any("sys.flags.isolated" in p for p in problems), problems)
        self.assertTrue(any("allow-list" in p and "S2ZB_PROBE" in p for p in problems), problems)
        self.assertTrue(any("the repository root (or a folder inside it) is on sys.path" in p for p in problems),
                        problems)


# =============================================================================================
# H4: process_problems over injected facts


def stock_path_hook():
    return importlib.machinery.FileFinder.path_hook((importlib.machinery.SourceFileLoader, [".py"]))


def fake_module(name: str, origin: str | None, *, spec: bool = True) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, origin=origin) if spec else None
    return module


class ProcessFactsFixture:
    """A temporary repository, interpreter and standard library, and facts that pass every check."""

    def __init__(self, test: unittest.TestCase) -> None:
        base = tmpdir(test)
        self.root = base / "repo"
        write(self.root / "s2zbench" / "__init__.py")
        # python.org's layout: <dir>/Python.framework/Versions/3.12/bin/python3.12 (the stub) [AD98]
        self.version_dir = base / "Python.framework" / "Versions" / "3.12"
        self.py = write(self.version_dir / "bin" / "python3.12", "", 0o755)
        self.bootstrap = "import sys;r=sys.argv.pop(1)"
        write(self.root / "bin" / "s2zb", f"#!/bin/sh\nPY='{self.py}'\nBOOTSTRAP='{self.bootstrap}'\n", 0o755)
        self.stdlib = self.version_dir / "lib" / "python3.12"
        self.stdlib.mkdir(parents=True)
        self.facts = gates.ProcessFacts(
            flags=types.SimpleNamespace(isolated=1, no_site=1, ignore_environment=1, safe_path=True),
            modules={
                "__main__": types.ModuleType("__main__"),
                "sys": sys,
                "zipimport": fake_module("zipimport", "frozen"),
                "json": fake_module("json", str(self.stdlib / "json" / "__init__.py")),
                "_json": fake_module("_json", str(self.stdlib / "lib-dynload" / "_json.cpython-312-darwin.so")),
                "s2zbench": fake_module("s2zbench", str(self.root / "s2zbench" / "__init__.py")),
                "s2zbench.gates": fake_module("s2zbench.gates", str(self.root / "s2zbench" / "gates.py")),
            },
            environ={"HOME": "/Users/owner", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "TERM": "dumb",
                     "__CF_USER_TEXT_ENCODING": "0x1F5:0x0:0x0"},
            executable=str(self.py),
            orig_argv=[str(self.py), "-I", "-S", "-c", self.bootstrap, str(self.root), "status"],
            meta_path=[importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter,
                       importlib.machinery.PathFinder],
            path_hooks=[zipimport.zipimporter, stock_path_hook()],
            sys_path=[str(self.stdlib.parent / "python312.zip"), str(self.stdlib), str(self.stdlib / "lib-dynload")],
            root=self.root,
            stdlib_dirs=(str(self.stdlib), str(self.stdlib / "lib-dynload")),
            launcher=self.root / "bin" / "s2zb",
        )

    def problems(self, **changes) -> list[str]:
        return gates.process_problems(dataclasses.replace(self.facts, **changes))


class ProcessProblemsTests(unittest.TestCase):
    def setUp(self):
        self.fx = ProcessFactsFixture(self)

    def assert_one(self, problems: list[str], fragment: str) -> None:
        self.assertEqual(len(problems), 1, problems)
        self.assertIn(fragment, problems[0])

    def test_the_launchers_process_passes(self):
        self.assertEqual(gates.process_problems(self.fx.facts), [])

    def test_1_every_interpreter_flag_is_required(self):
        for name in ("isolated", "no_site", "ignore_environment"):
            flags = types.SimpleNamespace(**{**vars(self.fx.facts.flags), name: 0})
            with self.subTest(flag=name):
                self.assert_one(self.fx.problems(flags=flags), f"sys.flags.{name}")
        flags = types.SimpleNamespace(**{**vars(self.fx.facts.flags), "safe_path": False})
        self.assert_one(self.fx.problems(flags=flags), "safe_path")

    def test_2_the_interpreter_must_be_the_launchers(self):
        other = write(self.fx.root.parent / "other" / "python3.12", "", 0o755)
        self.assert_one(self.fx.problems(executable=str(other)), "sys.executable")

    def test_2_a_symlink_to_the_interpreter_counts_as_the_interpreter(self):
        link = self.fx.root.parent / "link-python"
        link.symlink_to(self.fx.py)
        argv = list(self.fx.facts.orig_argv)
        argv[0] = str(link)
        self.assertEqual(self.fx.problems(executable=str(link), orig_argv=argv), [])

    def test_3_the_command_line_is_the_launchers(self):
        argv = list(self.fx.facts.orig_argv)
        cases = {
            "options": ([argv[0], "-I", "-S", "-E", argv[4], argv[5]], "-I -S -c"),
            "bootstrap": (argv[:4] + ["import os"] + argv[5:], "BOOTSTRAP"),
            "root": (argv[:5] + [str(self.fx.root.parent)] + argv[6:], "repository argument"),
            "argv0": ([str(self.fx.root.parent / "python")] + argv[1:], "orig_argv[0]"),
            "short": (argv[:4], "command line"),
        }
        for name, (changed, fragment) in cases.items():
            with self.subTest(case=name):
                self.assert_one(self.fx.problems(orig_argv=changed), fragment)

    def app_binary(self, version_dir: Path | None = None) -> Path:
        """The binary python.org's stub execs: <version>/Resources/Python.app/Contents/MacOS/Python."""
        return write((version_dir or self.fx.version_dir).joinpath(*gates.FRAMEWORK_APP_PARTS), "", 0o755)

    def argv0(self, path) -> list[str]:
        return [str(path)] + list(self.fx.facts.orig_argv)[1:]

    def test_3_the_framework_app_binary_counts_as_the_interpreter_ad98(self):
        # python.org's bin/python3.12 execs Resources/Python.app/Contents/MacOS/Python, which then
        # reports PY as sys.executable but its own path as orig_argv[0].
        app = self.app_binary()
        self.assertEqual(gates.interpreter_binaries(str(self.fx.py)), {str(self.fx.py), str(app)})
        self.assertEqual(gates.framework_app_binary(str(self.fx.py)), str(app))
        self.assertEqual(self.fx.problems(orig_argv=self.argv0(app)), [])
        self.assertEqual(self.fx.problems(), [])  # realpath(PY) itself still counts
        # Real paths are compared: a link from elsewhere that leads to one of the two counts as it.
        link = self.fx.root.parent / "app-link"
        link.symlink_to(app)
        self.assertEqual(self.fx.problems(orig_argv=self.argv0(link)), [])
        # PY named through python3 -> python3.12 resolves to the stub first.
        alias = self.fx.py.parent / "python3"
        alias.symlink_to(self.fx.py.name)
        self.assertEqual(gates.interpreter_binaries(str(alias)), {str(self.fx.py), str(app)})
        # Check 2 is unchanged: sys.executable must be PY, never the app binary.
        self.assert_one(self.fx.problems(executable=str(app), orig_argv=self.argv0(app)), "sys.executable")

    def test_3_near_misses_of_the_app_binary_are_refused_ad98(self):
        app = self.app_binary()  # the right one exists, so each case fails on its own account
        framework = self.fx.version_dir.parent.parent
        base = self.fx.root.parent
        cases = {
            "another framework, same version": self.app_binary(base / "fw2" / "Python.framework" / "Versions" / "3.12"),
            "another version, same framework": self.app_binary(framework / "Versions" / "3.11"),
            "the Current folder beside 3.12": self.app_binary(framework / "Versions" / "Current"),
            "another binary of the version": write(self.fx.version_dir / "bin" / "python3.12-intel64", "", 0o755),
            "another binary in the app": write(app.parent / "Python3", "", 0o755),
            "a binary elsewhere": write(base / "elsewhere" / "Python", "", 0o755),
        }
        for name, path in cases.items():
            with self.subTest(case=name):
                self.assert_one(self.fx.problems(orig_argv=self.argv0(path)), "orig_argv[0]")
        self.assertEqual(gates.interpreter_binaries(str(self.fx.py)), {str(self.fx.py), str(app)})

    def test_3_an_app_binary_that_is_a_symlink_elsewhere_is_refused_ad98(self):
        elsewhere = write(self.fx.root.parent / "elsewhere" / "Python", "", 0o755)
        app = self.fx.version_dir.joinpath(*gates.FRAMEWORK_APP_PARTS)
        app.parent.mkdir(parents=True)
        app.symlink_to(elsewhere)
        for argv0 in (app, elsewhere):
            with self.subTest(argv0=argv0.name):
                self.assert_one(self.fx.problems(orig_argv=self.argv0(argv0)), "orig_argv[0]")
        self.assertIsNone(gates.framework_app_binary(str(self.fx.py)))
        self.assertEqual(gates.interpreter_binaries(str(self.fx.py)), {str(self.fx.py)})

    def test_3_an_app_folder_that_is_a_symlink_elsewhere_is_refused_ad98(self):
        outside = self.fx.root.parent / "outside-macos"
        write(outside / "Python", "", 0o755)
        contents = self.fx.version_dir / "Resources" / "Python.app" / "Contents"
        contents.mkdir(parents=True)
        (contents / "MacOS").symlink_to(outside)
        app = self.fx.version_dir.joinpath(*gates.FRAMEWORK_APP_PARTS)
        self.assertTrue(app.is_file())  # reachable, but only through the link
        for argv0 in (app, outside / "Python"):
            with self.subTest(argv0=str(argv0)):
                self.assert_one(self.fx.problems(orig_argv=self.argv0(argv0)), "orig_argv[0]")
        self.assertEqual(gates.interpreter_binaries(str(self.fx.py)), {str(self.fx.py)})

    def test_3_a_missing_app_binary_or_a_folder_in_its_place_never_counts_ad98(self):
        app = self.fx.version_dir.joinpath(*gates.FRAMEWORK_APP_PARTS)
        self.assert_one(self.fx.problems(orig_argv=self.argv0(app)), "orig_argv[0]")  # missing
        app.mkdir(parents=True)
        self.assert_one(self.fx.problems(orig_argv=self.argv0(app)), "orig_argv[0]")  # a folder
        self.assertEqual(gates.interpreter_binaries(str(self.fx.py)), {str(self.fx.py)})

    def test_3_only_python_orgs_3_12_framework_stub_hands_over_ad98(self):
        # For any other PY, check 3 accepts realpath(PY) alone, even when an app binary sits where
        # a framework would keep one.
        base = self.fx.root.parent / "layouts"
        layouts = {
            "version 3.11": ("a", "Python.framework", "Versions", "3.11", "bin", "python3.11"),
            "a 3.12 stub in a 3.11 folder": ("b", "Python.framework", "Versions", "3.11", "bin", "python3.12"),
            "another framework name": ("c", "Other.framework", "Versions", "3.12", "bin", "python3.12"),
            "no framework folder": ("d", "Versions", "3.12", "bin", "python3.12"),
            "a real python3 file": ("e", "Python.framework", "Versions", "3.12", "bin", "python3"),
            "not in bin": ("f", "Python.framework", "Versions", "3.12", "sbin", "python3.12"),
            "no Versions folder": ("g", "Python.framework", "Releases", "3.12", "bin", "python3.12"),
        }
        for name, parts in layouts.items():
            with self.subTest(layout=name):
                py = write(base.joinpath(*parts), "", 0o755)
                app = self.app_binary(py.parent.parent)
                launcher = write(base / parts[0] / "s2zb", f"#!/bin/sh\nPY='{py}'\nBOOTSTRAP='{self.fx.bootstrap}'\n")
                self.assertIsNone(gates.framework_app_binary(str(py)))
                self.assertEqual(gates.interpreter_binaries(str(py)), {str(py)})
                self.assertEqual(self.fx.problems(launcher=launcher, executable=str(py),
                                                  orig_argv=[str(py)] + self.argv0(app)[1:]), [])
                self.assert_one(self.fx.problems(launcher=launcher, executable=str(py), orig_argv=self.argv0(app)),
                                "orig_argv[0]")

    def test_4_variables_outside_the_allow_list_are_named_never_their_values(self):
        problems = self.fx.problems(environ={**self.fx.facts.environ, "EDITOR": "supersecretvalue"})
        self.assert_one(problems, "EDITOR")
        self.assertNotIn("supersecretvalue", problems[0])

    def test_4_the_launcher_sets_four_variables_and_the_check_adds_only_corefoundations_ad98(self):
        # Principle 2: env -i passes HOME, PATH, LANG and TERM; macOS's CoreFoundation adds
        # __CF_USER_TEXT_ENCODING to the process itself, so the check allows that one too.
        exec_line = next(line for line in LAUNCHER.read_text(encoding="utf-8").splitlines() if line.startswith("exec "))
        names = re.findall(r"(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)=", exec_line.split("/usr/bin/env -i ", 1)[1])
        self.assertEqual(names, ["HOME", "PATH", "LANG", "TERM"])
        self.assertEqual(constants.ALLOWED_ENV_KEYS, frozenset(names) | {"__CF_USER_TEXT_ENCODING"})
        four = {name: self.fx.facts.environ[name] for name in names}
        self.assertEqual(self.fx.problems(environ=four), [])
        self.assertEqual(self.fx.problems(environ={**four, "__CF_USER_TEXT_ENCODING": "0x1F5:0x0:0x0"}), [])
        self.assert_one(self.fx.problems(environ={**four, "__CF_OTHER": "x"}), "__CF_OTHER")

    def test_4_a_dyld_variable_is_named_explicitly(self):
        problems = self.fx.problems(environ={**self.fx.facts.environ, "DYLD_INSERT_LIBRARIES": "/tmp/x.dylib"})
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(any(p.startswith("DYLD_* variables are set: DYLD_INSERT_LIBRARIES") for p in problems))
        self.assertFalse(any("/tmp/x.dylib" in p for p in problems))

    def test_5_the_import_machinery_must_be_stock(self):
        stock = list(self.fx.facts.meta_path)

        class Finder:
            @staticmethod
            def find_spec(*args):
                return None

        for name, meta in (("extra finder", stock + [Finder]), ("reordered", stock[::-1]), ("missing", stock[:2]),
                           ("lookalike", [types.new_class("BuiltinImporter")] + stock[1:])):
            with self.subTest(meta=name):
                self.assert_one(self.fx.problems(meta_path=meta), "sys.meta_path")
        hooks = list(self.fx.facts.path_hooks)

        def path_hook_for_FileFinder(path):  # same name, wrong qualname
            raise ImportError

        for name, changed in (("extra hook", hooks + [hooks[1]]), ("lookalike", [hooks[0], path_hook_for_FileFinder]),
                              ("swapped", hooks[::-1])):
            with self.subTest(hooks=name):
                self.assert_one(self.fx.problems(path_hooks=changed), "sys.path_hooks")

    def test_6_the_root_is_never_on_sys_path_ad131(self):
        path = list(self.fx.facts.sys_path)
        root = str(self.fx.root)
        cases = {"first": [root] + path, "last (v0.5's layout)": path + [root], "twice": [root] + path + [root],
                 "via a symlink": path + [str(self._link())], "the package folder": path + [root + "/s2zbench"],
                 "a folder inside the root": [root + "/tests"] + path}
        for name, changed in cases.items():
            with self.subTest(case=name):
                self.assert_one(self.fx.problems(sys_path=changed), "the repository root (or a folder inside it) is "
                                                                    "on sys.path")
        self.assertEqual(self.fx.problems(sys_path=[]), [])
        self.assertEqual(self.fx.problems(sys_path=path + [str(self.fx.root.parent / "elsewhere"), None]), [])

    def _link(self) -> Path:
        link = self.fx.root.parent / "root-link"
        if not link.exists():
            link.symlink_to(self.fx.root)
        return link

    def test_7_modules_from_outside_the_standard_library_and_s2zbench_are_named(self):
        cases = {
            "elsewhere": fake_module("evil", "/opt/evil/evil.py"),
            "site-packages": fake_module("numpy", str(self.fx.stdlib / "site-packages" / "numpy" / "__init__.py")),
            "repo, not s2zbench": fake_module("tests.helper", str(self.fx.root / "tests" / "helper.py")),
            "no origin (namespace)": fake_module("nspkg", None),
            "no spec, not built-in": fake_module("ghost", None, spec=False),
        }
        for name, module in cases.items():
            with self.subTest(case=name):
                problems = self.fx.problems(modules={**self.fx.facts.modules, module.__name__: module})
                self.assert_one(problems, module.__name__)

    def test_7_a_symlink_from_the_package_to_outside_is_judged_by_its_real_path(self):
        outside = write(self.fx.root.parent / "outside.py")
        link = self.fx.root / "s2zbench" / "linked.py"
        link.symlink_to(outside)
        problems = self.fx.problems(modules={**self.fx.facts.modules,
                                             "s2zbench.linked": fake_module("s2zbench.linked", str(link))})
        self.assert_one(problems, "s2zbench.linked")

    def test_7_allowed_origins(self):
        builtin = sorted(sys.builtin_module_names)[0]
        modules = {**self.fx.facts.modules,
                   builtin: fake_module(builtin, None, spec=False),  # built-in without a spec
                   "_frozen": fake_module("_frozen", "frozen"),
                   "_builtin": fake_module("_builtin", "built-in"),
                   "blocked": None}  # an import blocked in sys.modules
        self.assertEqual(self.fx.problems(modules=modules), [])

    def typing_module(self, *, metaclass: bool = True, origin: str | None = None) -> types.ModuleType:
        """A stand-in for Python 3.12's typing, loaded from the standard library: its namespace holds
        the alias classes io and re, made by its _DeprecatedType metaclass (plain `type` with
        metaclass=False, as a typing without _DeprecatedType makes them), each registered under
        its full name, as typing does."""
        typing_like = fake_module("typing", origin or str(self.fx.stdlib / "typing.py"))
        meta = type("_DeprecatedType", (type,), {"__module__": "typing"})
        if metaclass:
            typing_like._DeprecatedType = meta
        for short in ("io", "re"):
            alias = (meta if metaclass else type)(short, (), {"__module__": "typing"})
            alias.__name__ = f"typing.{short}"
            setattr(typing_like, short, alias)
        return typing_like

    def with_typing(self, typing_like, **entries) -> dict:
        """The fixture's modules plus typing and its two registered aliases (entries override)."""
        return {**self.fx.facts.modules, "typing": typing_like, "typing.io": typing_like.io,
                "typing.re": typing_like.re, **entries}

    def test_7_typing_io_and_typing_re_pass_only_as_typings_own_alias_classes_ad98(self):
        # Python 3.12's typing registers typing.io and typing.re: classes, not modules, with no spec.
        self.assertEqual(self.fx.problems(modules=self.with_typing(self.typing_module())), [])
        self.assertEqual(self.fx.problems(modules=self.with_typing(self.typing_module(metaclass=False))), [])

    def test_7_near_misses_of_the_typing_aliases_are_refused_ad98(self):
        typing_like = self.typing_module()
        lookalike = typing_like._DeprecatedType("io", (), {"__module__": "typing"})
        lookalike.__name__ = "typing.io"  # same metaclass, name and module, but not typing's own class
        alias_module = fake_module("typing.io", None, spec=False)
        alias_module.__module__ = "typing"
        cases = {
            "a look-alike class": ("typing.io", lookalike),
            "the other alias under this name": ("typing.io", typing_like.re),
            "a module object without a spec": ("typing.io", alias_module),
            "an instance of the alias class": ("typing.re", typing_like.re()),
            "typing's own class under another name": ("typing.foo", typing_like.io),
            "a name in another case": ("typing.IO", typing_like.io),
            "a longer name": ("typing.io.extra", typing_like.io),
            "the same short name under another module": ("typing_extensions.io", typing_like.io),
            # v0.5's first rule let any class through whose __module__ named an accepted module
            "a class owned by an accepted module": ("json.alias", type("alias", (), {"__module__": "json"})),
        }
        for name, (key, obj) in cases.items():
            with self.subTest(case=name):
                self.assert_one(self.fx.problems(modules=self.with_typing(typing_like, **{key: obj})), key)

    def test_7_the_alias_must_be_built_by_typings_metaclass_ad98(self):
        tampered = self.typing_module()
        plain = type("io", (), {"__module__": "typing"})  # typing has _DeprecatedType, so plain type is wrong
        tampered.io = plain
        self.assert_one(self.fx.problems(modules=self.with_typing(tampered)), "typing.io")

    def test_7_the_typing_aliases_need_typing_from_the_standard_library_ad98(self):
        typing_like = self.typing_module()
        without = {**self.fx.facts.modules, "typing.io": typing_like.io}
        self.assert_one(self.fx.problems(modules=without), "typing.io")
        not_a_module = types.SimpleNamespace(io=typing_like.io, __spec__=typing_like.__spec__)
        problems = self.fx.problems(modules={**without, "typing": not_a_module})
        self.assert_one(problems, "typing.io")
        foreign = self.typing_module(origin="/opt/evil/typing.py")
        problems = self.fx.problems(modules=self.with_typing(foreign))
        self.assert_one(problems, "typing, typing.io, typing.re")
        # A typing found in the package folder passes as a module of the package, but it is not
        # the standard library's typing, so its aliases do not pass.
        packaged = self.typing_module(origin=str(self.fx.root / "s2zbench" / "typing.py"))
        problems = self.fx.problems(modules=self.with_typing(packaged))
        self.assert_one(problems, "typing.io, typing.re")
        self.assertNotIn("typing,", problems[0])

    def test_7_the_real_typing_aliases_pass(self):
        import typing  # noqa: F401  (registers typing.io and typing.re on 3.12)

        facts = gates.read_process_facts(ROOT)
        aliases = {name: facts.modules[name] for name in ("typing.io", "typing.re") if name in facts.modules}
        if sys.version_info[:2] == (3, 12):  # the launcher's version registers both
            self.assertEqual(set(aliases), {"typing.io", "typing.re"})
        modules = {**self.fx.facts.modules, "typing": sys.modules["typing"], **aliases}
        stdlib_dirs = (*self.fx.facts.stdlib_dirs, *facts.stdlib_dirs)
        self.assertEqual(self.fx.problems(modules=modules, stdlib_dirs=stdlib_dirs), [])

    def test_8_backstop_nothing_in_the_root_may_shadow_an_import(self):
        for name, make in (("json", lambda p: p.mkdir()), ("helper.py", write), ("helper.pyc", write),
                           ("ext.so", write), ("JSON", lambda p: p.mkdir())):
            with self.subTest(name=name):
                target = self.fx.root / name
                make(target)
                try:
                    self.assert_one(gates.process_problems(self.fx.facts), name)
                finally:
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
        write(self.fx.root / "README.md")
        (self.fx.root / "tests").mkdir()
        self.assertEqual(gates.process_problems(self.fx.facts), [])

    def test_8_backstop_the_bootstraps_scan_of_s2zbench_and_handler_ad131(self):
        # What FileFinder would take instead of X.py: a package folder, a sourceless .pyc, an
        # extension module (any letter case counts); and in handler/, the same.
        cases = {"s2zbench/workerstate": lambda p: write(p / "__init__.pyc"),
                 "s2zbench/gates.pyc": write, "s2zbench/gates.cpython-312-darwin.so": write,
                 "s2zbench/api.abi3.so": write, "s2zbench/x.so": write, "s2zbench/GATES.PYC": write,
                 "s2zbench/empty_folder": lambda p: p.mkdir(), "handler/bench_handler.pyc": write,
                 "handler/sub": lambda p: write(p / "m.py")}
        for name, make in cases.items():
            with self.subTest(name=name):
                target = self.fx.root / name
                make(target)
                try:
                    self.assert_one(gates.process_problems(self.fx.facts), name)
                    self.assertEqual(gates.package_tree_problems(self.fx.root),
                                     ["s2zbench/ and handler/ may hold no folder other than __pycache__ and no "
                                      f"importable file other than .py, and they hold: {name}"])
                finally:
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
        # A folder symlink counts as a folder, a __pycache__ folder and files that cannot be imported pass.
        outside = self.fx.root.parent / "outside"
        outside.mkdir()
        (self.fx.root / "s2zbench" / "linked").symlink_to(outside)
        self.assert_one(gates.process_problems(self.fx.facts), "s2zbench/linked")
        (self.fx.root / "s2zbench" / "linked").unlink()
        write(self.fx.root / "s2zbench" / "__pycache__" / "gates.cpython-312.pyc")
        write(self.fx.root / "s2zbench" / "notes.txt")
        write(self.fx.root / "s2zbench" / ".DS_Store")
        write(self.fx.root / "handler" / "bench_handler.py")
        self.assertEqual(gates.process_problems(self.fx.facts), [])
        self.assertEqual(gates.package_tree_problems(self.fx.root.parent / "no-such-root"), [])

    def test_9_backstop_credential_proxy_and_ca_variables(self):
        for name in ("RUNPOD_API_KEY", "https_proxy", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
            with self.subTest(name=name):
                problems = self.fx.problems(environ={**self.fx.facts.environ, name: "value-that-must-not-leak"})
                self.assertTrue(any(name in p for p in problems[1:]), problems)  # [0] is the allow-list
                self.assertFalse(any("value-that-must-not-leak" in p for p in problems))

    def test_an_unreadable_launcher_is_a_problem_not_an_exception(self):
        problems = self.fx.problems(launcher=self.fx.root / "bin" / "missing")
        self.assert_one(problems, "cannot be checked")

    def test_every_problem_is_listed_at_once(self):
        problems = self.fx.problems(flags=types.SimpleNamespace(isolated=0, no_site=0, ignore_environment=0,
                                                                safe_path=False),
                                    environ={"FOO": "x"}, sys_path=[str(self.fx.root)])
        self.assertEqual(len(problems), 6, problems)


class CheckProcessTests(unittest.TestCase):
    def setUp(self):
        self.fx = ProcessFactsFixture(self)

    def test_keyed_refuses_listing_every_problem(self):
        facts = dataclasses.replace(self.fx.facts, environ={**self.fx.facts.environ, "FOO": "x"},
                                    sys_path=[str(self.fx.root)])
        with self.assertRaises(gates.GateRefused) as cm:
            gates.check_process(facts, keyed=True)
        self.assertEqual(cm.exception.gate, "process")
        for problem in gates.process_problems(facts):
            self.assertIn(problem, str(cm.exception))

    def test_offline_returns_the_problems_as_warnings(self):
        facts = dataclasses.replace(self.fx.facts, environ={**self.fx.facts.environ, "FOO": "x"})
        self.assertEqual(gates.check_process(facts, keyed=False), gates.process_problems(facts))

    def test_a_clean_process_passes_either_way(self):
        self.assertEqual(gates.check_process(self.fx.facts, keyed=True), [])
        self.assertEqual(gates.check_process(self.fx.facts, keyed=False), [])

    def test_plan_refuses_like_the_keyed_commands_ad23(self):
        for command in ("plan", "preflight", "run", "teardown", "bills"):
            self.assertTrue(gates.process_check_refuses(command), command)
        self.assertTrue(gates.process_check_refuses("status", live=True))
        for command in ("status", "ack", "reconcile", "report", "simulate", "init-private"):
            self.assertFalse(gates.process_check_refuses(command), command)

    def test_this_test_process_is_not_the_launchers(self):
        facts = gates.read_process_facts(ROOT)
        self.assertIs(facts.flags, sys.flags)
        self.assertIn("s2zbench.gates", facts.modules)
        self.assertEqual(facts.launcher, ROOT / "bin" / "s2zb")
        self.assertIn(os.path.realpath(__import__("sysconfig").get_paths()["stdlib"]), facts.stdlib_dirs)
        self.assertTrue(gates.process_problems(facts))  # pytest is not started by bin/s2zb


# =============================================================================================
# L4: data folder, ledger cross-checks, simulate flags


class DataDirTests(unittest.TestCase):
    def setUp(self):
        self.root = tmpdir(self) / "repo"
        self.real = self.root / "data"
        self.real.mkdir(parents=True)
        self.outside = self.root.parent / "elsewhere"

    def refused(self, data, mode: str) -> gates.GateRefused:
        with self.assertRaises(gates.GateRefused) as cm:
            gates.check_data_dir(data, self.root, mode=mode)
        self.assertEqual(cm.exception.gate, "data_dir")
        return cm.exception

    def test_keyed_accepts_only_the_real_folder(self):
        gates.check_data_dir(self.real, self.root, mode="keyed")
        link = self.root.parent / "data-link"
        link.symlink_to(self.real)
        gates.check_data_dir(link, self.root, mode="keyed")  # the same folder, by identity
        self.outside.mkdir()
        self.refused(self.outside, "keyed")
        self.refused(self.root.parent / "missing", "keyed")
        self.refused(self.real / "sub", "keyed")

    def test_keyed_accepts_a_case_variant_on_a_case_insensitive_filesystem(self):
        variant = self.root / "DATA"
        if not variant.exists():
            self.skipTest("case-sensitive filesystem")
        gates.check_data_dir(variant, self.root, mode="keyed")

    def test_simulate_refuses_the_real_folder_and_everything_inside_or_behind_it(self):
        link = self.root.parent / "link"
        link.symlink_to(self.real)
        cases = [self.real, self.real / "sim", link, link / "sim", self.root / "data" / ".." / "data"]
        if (self.root / "DATA").exists():  # case-insensitive filesystem: a case variant is the same folder
            cases += [self.root / "DATA", self.root / "DATA" / "sim"]
        for data in cases:
            with self.subTest(data=str(data)):
                self.refused(data, "simulate")

    def test_simulate_refuses_a_folder_that_exists_and_is_not_empty_or_is_a_file(self):
        write(self.outside / "events.jsonl", "{}\n")
        self.assertIn("not empty", str(self.refused(self.outside, "simulate")))
        file = write(self.root.parent / "afile")
        self.refused(file, "simulate")

    def test_simulate_accepts_an_absent_or_empty_folder_outside(self):
        gates.check_data_dir(self.outside, self.root, mode="simulate")
        self.outside.mkdir()
        gates.check_data_dir(self.outside, self.root, mode="simulate")

    def test_offline_never_refuses(self):
        for data in (self.real, self.outside, self.real / "x"):
            gates.check_data_dir(data, self.root, mode="offline")

    def test_the_real_folder_is_created_when_missing(self):
        root = tmpdir(self) / "fresh"
        root.mkdir()
        gates.check_data_dir(root / "data", root, mode="keyed")
        self.assertTrue((root / "data").is_dir())

    def test_an_unknown_mode_is_an_error(self):
        with self.assertRaises(ValueError):
            gates.check_data_dir(self.real, self.root, mode="real")


def ledger_run(run_id: str, arm: str, *, account: str = "acct1", model: str = "schnell", status: str = "completed",
               stop_reason: str | None = None, bill: dict | None = None, waiver: dict | None = None) -> dict:
    """A v0.5 ledger record (ARCHITECTURE "Ledger (v0.5)")."""
    return {"run_id": run_id, "arm": arm, "model": model, "account_label": account, "approval_token": "tok" + run_id[-6:],
            "projected_worst_usd": 0.5, "worst_rate_usd_s": 0.00034, "drain_reserve_usd": 0.04,
            "observed_worst_usd": 0.1, "observed_wall": T0, "observed_final": True, "bill": bill, "waiver": waiver,
            "stop_reason": stop_reason, "stop_marker_ids": None, "status": status}


def settled_bill(read_wall: float = T0 + 200_000, settled: bool = True) -> dict:
    return {"read_wall": read_wall, "gpu_usd": 0.05, "total_usd": 0.06, "cpu_usd": 0.0, "disk_usd": 0.01,
            "fee_usd": 0.0, "floor_usd": 0.01, "settled": settled, "settled_read_wall": read_wall if settled else None}


class StubLedger:
    """The v0.5 Ledger surface gates reads: `runs`, `has_marker` and `waiver_stands` (the documented
    rules), so these tests do not depend on the guards group's progress."""

    def __init__(self, runs=(), markers=()):
        self.runs = [dict(run) for run in runs]
        self.markers = [dict(marker) for marker in markers]
        self.waiver_calls: list[tuple[str, float | None]] = []

    def has_marker(self, reason, run_id):
        return any(m["reason"] == reason and m["run_id"] == run_id for m in self.markers)

    def waiver_stands(self, run, *, last_deletion_wall):
        self.waiver_calls.append((run["run_id"], last_deletion_wall))
        waiver, bill = run.get("waiver"), run.get("bill")
        if waiver is None or (bill is not None and bill["read_wall"] >= waiver["t_wall"]):
            return False
        return last_deletion_wall is not None and waiver["t_wall"] >= last_deletion_wall + constants.BILL_SETTLE_S


def marker(reason: str, run_id: str, *, ack: bool = False) -> dict:
    return {"id": "M1", "reason": reason, "account_label": "acct1", "run_id": run_id, "t_wall": T0, "detail": "",
            "ack": {"t_wall": T0 + 1, "reason": "checked the console"} if ack else None}


def state_file(run_id: str, *, created=("ep-a",), deleted=None, proof="delete_404_relist", vanished=(),
               pending=None, deleted_wall=T0 + 1000.0, status="completed") -> dict:
    """A v0.5 state-file mapping (ARCHITECTURE "State file (v0.5)"); every created id deleted by default."""
    deleted = list(created) if deleted is None else list(deleted)
    return {"run_id": run_id, "arm": run_id.split("-")[0].upper(), "model": "schnell", "account_label": "acct1",
            "account_identity": "0" * 64, "pending_create": pending,
            "created": [{"endpoint_id": e, "name": f"s2zb-{run_id[:2]}-schnell-202612061200-abcdef", "created_wall": T0}
                        for e in created],
            "deleted": [{"endpoint_id": e, "deleted_wall": deleted_wall, "proof": proof} for e in deleted],
            "vanished": [{"endpoint_id": e, "first_404_wall": T0 + 500} for e in vanished],
            "delete_sent": [{"endpoint_id": e, "t_wall": T0 + 900, "answered_status": 204} for e in deleted],
            "status": status}


def run_state(run_id: str, **changes) -> guards.RunState:
    """The guards group's real RunState over state_file(run_id, **changes): the only kind of state
    the gates accept, so its own methods decide [AD100]."""
    return guards.RunState.from_dict(state_file(run_id, **changes))


class RunStateLookalike:
    """A stand-in with RunState's reader methods and its own copy of the rules: the gates refuse it
    like a mapping, so no second copy of a guards rule can decide a gate [AD100]."""

    def __init__(self, data: dict):
        self.run_id = data["run_id"]

    def last_deletion_wall(self):
        return None

    def teardown_proven(self):
        return True


class LedgerProblemsTests(unittest.TestCase):
    def setUp(self):
        self.data = tmpdir(self) / "data"
        (self.data / "state" / "runs" / "closed").mkdir(parents=True)

    def state(self, run_id: str, closed: bool = False) -> None:
        folder = self.data / "state" / "runs" / ("closed" if closed else "")
        write(folder / f"{run_id}.json", json.dumps(state_file(run_id)))

    def events(self, run_id: str, *types_: str, name: str = "events.jsonl") -> None:
        write(self.data / "raw" / run_id / name, "".join(json.dumps({"type": t, "seq": i}) + "\n"
                                                         for i, t in enumerate(types_)))

    def test_agreement_has_no_problem(self):
        self.state("e1-schnell-20261206T120000Z")
        self.events("e1-schnell-20261206T120000Z", "run_start", "run_end")
        ledger = StubLedger([ledger_run("e1-schnell-20261206T120000Z", "E1")])
        self.assertEqual(gates.ledger_problems(self.data, ledger, []), [])

    def test_a_state_file_or_a_run_start_without_a_ledger_record(self):
        self.state("e1-schnell-20261206T120000Z")
        self.events("e1-schnell-20261206T130000Z", "run_start")
        problems = gates.ledger_problems(self.data, StubLedger(), [])
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("e1-schnell-20261206T120000Z has a state file", problems[0])
        self.assertIn("e1-schnell-20261206T130000Z has a run_start", problems[1])

    def test_states_passed_in_count_like_files_on_disk(self):
        problems = gates.ledger_problems(self.data, StubLedger(), [run_state("e1-x-1")])
        self.assertEqual(problems, ["run e1-x-1 has a state file but no ledger record"])

    def test_api_log_alone_closed_states_and_planned_records_do_not_count(self):
        self.events("e1-schnell-20261206T120000Z", "x", name="api.jsonl")  # refused at preflight
        self.events("e1-schnell-20261206T120001Z", "create_pending")  # events without a run_start
        self.state("e1-schnell-20261206T120002Z", closed=True)
        ledger = StubLedger([ledger_run("e1-schnell-20261206T120003Z", "E1", status="planned")])
        self.assertEqual(gates.ledger_problems(self.data, ledger, []), [])

    def test_a_running_or_terminal_ledger_record_needs_a_state_file(self):
        runs = [ledger_run(f"e1-schnell-2026120{i}T120000Z", "E1", status=status)
                for i, status in enumerate(("running", "completed", "stopped", "error"), start=1)]
        problems = gates.ledger_problems(self.data, StubLedger(runs), [])
        self.assertEqual(len(problems), 4, problems)
        self.assertTrue(all("has no state file" in p for p in problems))

    def test_a_closed_state_does_not_satisfy_a_ledger_record(self):
        self.state("e1-schnell-20261206T120000Z", closed=True)
        problems = gates.ledger_problems(self.data, StubLedger([ledger_run("e1-schnell-20261206T120000Z", "E1")]), [])
        self.assertEqual(len(problems), 1)

    def test_an_unreadable_events_file_is_a_problem(self):
        write(self.data / "raw" / "e1-x-1" / "events.jsonl", 'not json\n{"type": "run_start"}\n{}\n')
        self.assertEqual(gates.ledger_problems(self.data, StubLedger(), []),
                         ["run e1-x-1: its events.jsonl cannot be read"])

    def test_a_missing_data_folder_has_no_problem(self):
        self.assertEqual(gates.ledger_problems(self.data / "nothing", StubLedger(), []), [])

    def test_a_later_counted_bill_read_the_ledger_lacks_ad135(self):
        run = "e1-schnell-20261206T120000Z"
        self.state(run)
        billed = StubLedger([ledger_run(run, "E1", bill=settled_bill(read_wall=T0 + 100.0, settled=False))])
        unbilled = StubLedger([ledger_run(run, "E1")])
        cases = {  # (ledger, read_walls) -> problems
            "older and equal reads": (billed, {run: [T0 + 50.0, T0 + 100.0]}, []),
            "a later read": (billed, {run: [T0 + 50.0, T0 + 160.0]},
                             [f"run {run} has a stored bill read from {gates._utc(T0 + 160.0)}, newer than the "
                              f"ledger's bill (read {gates._utc(T0 + 100.0)}; read its bill again: bills --run {run})"]),
            "no bill": (unbilled, {run: [T0]}, [f"run {run} has a stored bill read from {gates._utc(T0)} but no bill in "
                                               f"the ledger (read its bill again: bills --run {run})"]),
            "no read counted": (unbilled, {run: [], "e9-x-1": ["x", float("nan")]}, []),
        }
        for name, (ledger, walls, expected) in cases.items():
            with self.subTest(case=name):
                self.assertEqual(gates.ledger_problems(self.data, ledger, [], read_walls=walls), expected)
        problems = gates.ledger_problems(self.data, billed, [], read_walls={"e1-schnell-20261207T120000Z": [T0]})
        self.assertEqual(problems, [f"run e1-schnell-20261207T120000Z has a stored bill read from {gates._utc(T0)} but "
                                    "no bill in the ledger (read its bill again: bills --run e1-schnell-20261207T120000Z)"])
        self.assertEqual(gates.ledger_problems(self.data, unbilled, []), [])  # no reads passed: nothing to compare

    def test_a_marker_event_the_ledger_lacks_ad135(self):
        run = "e1-schnell-20261206T120000Z"
        self.state(run)
        rows = [{"type": "run_start"}, {"type": "marker", "marker_id": "M1", "reason": "bound_check_failed"},
                {"type": "marker", "reason": "no id"}]
        write(self.data / "raw" / run / "events.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        records = [ledger_run(run, "E1")]
        held = {**marker("bound_check_failed", run), "id": "M1"}
        self.assertEqual(gates.ledger_problems(self.data, StubLedger(records, [held]), []), [])
        lost = [f"run {run}: its events hold marker M1 (bound_check_failed), which the ledger does not hold (restore "
                "data/ and private/ together from one backup)"]
        self.assertEqual(gates.ledger_problems(self.data, StubLedger(records), []), lost)
        renumbered = {**marker("hour_bucket_alarm", run), "id": "M1"}  # the id reused after a restore
        self.assertEqual(gates.ledger_problems(self.data, StubLedger(records, [renumbered]), []), lost)


class SimulateFlagTests(unittest.TestCase):
    def setUp(self):
        self.base = tmpdir(self)
        self.real = self.base / "repo" / "data"

    def run_dir(self, data: Path, run_id: str, simulate) -> Path:
        start = {"type": "run_start", "seq": 1}
        if simulate is not ...:
            start["simulate"] = simulate
        write(data / "raw" / run_id / "events.jsonl", json.dumps(start) + "\n")
        return data / "raw" / run_id

    def test_simulated_runs_inside_the_real_folder_and_real_runs_outside_it(self):
        inside_sim = self.run_dir(self.real, "e1-a-1", True)
        inside_real = self.run_dir(self.real, "e1-a-2", False)
        outside = self.base / "sim"
        outside_sim = self.run_dir(outside, "e1-b-1", True)
        outside_real = self.run_dir(outside, "e1-b-2", False)
        self.assertEqual(gates.simulate_flag_problems([inside_sim, inside_real], real=True),
                         ["run e1-a-1: a simulated run lies inside the real data folder"])
        self.assertEqual(gates.simulate_flag_problems([outside_sim, outside_real], real=False),
                         ["run e1-b-2: a real (not simulated) run lies outside the real data folder"])
        # The same answers when `real` is the real folder itself, judged per run folder.
        both = [inside_sim, inside_real, outside_sim, outside_real]
        self.assertEqual(gates.simulate_flag_problems(both, real=self.real),
                         ["run e1-a-1: a simulated run lies inside the real data folder",
                          "run e1-b-2: a real (not simulated) run lies outside the real data folder"])

    def test_a_public_export_accepts_real_runs_outside_the_real_folder(self):
        export = self.base / "export"
        run = self.run_dir(export, "e2-qwen-1", False)
        write(export / "manifest.json", json.dumps({"schema": "s2zb.public.v3"}))
        self.assertTrue(gates.is_public_export(export))
        self.assertEqual(gates.simulate_flag_problems([run], real=self.real, public_export=True), [])
        self.assertEqual(len(gates.simulate_flag_problems([run], real=self.real)), 1)

    def test_is_public_export_needs_the_v3_manifest(self):
        folder = self.base / "x"
        self.assertFalse(gates.is_public_export(folder))
        for text in ("not json", json.dumps({"schema": "s2zb.public.v2"}), json.dumps(["s2zb.public.v3"])):
            write(folder / "manifest.json", text)
            self.assertFalse(gates.is_public_export(folder))

    def test_a_missing_flag_and_an_unreadable_file_are_problems(self):
        no_flag = self.run_dir(self.real, "e1-a-1", ...)
        not_bool = self.run_dir(self.real, "e1-a-2", "false")
        broken = write(self.real / "raw" / "e1-a-3" / "events.jsonl", 'x\n{"type": "run_start"}\n').parent
        problems = gates.simulate_flag_problems([no_flag, not_bool, broken], real=True)
        self.assertEqual(len(problems), 3, problems)

    def test_runs_without_a_run_start_or_events_are_skipped(self):
        empty = self.base / "raw" / "e1-a-9"
        empty.mkdir(parents=True)
        self.assertEqual(gates.simulate_flag_problems([empty], real=True), [])


# =============================================================================================
# H2: pins


class PinsTests(unittest.TestCase):
    def setUp(self):
        self.root = tmpdir(self) / "repo"
        self.plan = write(self.root / "config" / "plan.toml", "[global]\n")
        self.private = write(self.root / "private" / "private.toml", "[tos]\n")

    def test_only_the_pinned_files_pass(self):
        gates.check_pins(self.plan, self.private, self.root)
        link = self.root.parent / "plan-link.toml"
        link.symlink_to(self.plan)
        gates.check_pins(link, self.private, self.root)  # the same file by identity

    def test_any_other_file_refuses(self):
        copy = write(self.root.parent / "plan.toml", "[global]\n")
        other_private = write(self.root.parent / "private.toml", "[tos]\n")
        for plan, private in ((copy, self.private), (self.plan, other_private), (self.root / "nope", self.private),
                              (self.plan, self.root / "private" / "missing.toml")):
            with self.subTest(plan=str(plan), private=str(private)), self.assertRaises(gates.GateRefused) as cm:
                gates.check_pins(plan, private, self.root)
            self.assertEqual(cm.exception.gate, "pins")


# =============================================================================================
# H3: code fingerprint, HEAD, hardened git, provenance


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.root = tmpdir(self) / "repo"
        write(self.root / "s2zbench" / "__init__.py", "x = 1\n")
        write(self.root / "s2zbench" / "deep.py", "y = 2\n")
        write(self.root / "s2zbench" / "__pycache__" / "x.cpython-312.py", "cached\n")
        write(self.root / "s2zbench" / "notes.txt", "not code\n")
        write(self.root / "handler" / "bench_handler.py", "h = 3\n")
        write(self.root / "bin" / "s2zb", "#!/bin/sh\n", 0o755)
        write(self.root / "bin" / "sub" / "nested", "skip\n")
        write(self.root / "tests" / "test_x.py", "t = 4\n")
        write(self.root / "PROTOCOL.md", "# protocol\n")
        write(self.root / "DEVIATIONS.md", "none\n")

    def test_the_globs_and_the_canonical_hash(self):
        fp = gates.code_fingerprint(self.root)
        expected = {"bin/s2zb": sha(b"#!/bin/sh\n"), "handler/bench_handler.py": sha(b"h = 3\n"),
                    "s2zbench/__init__.py": sha(b"x = 1\n"), "s2zbench/deep.py": sha(b"y = 2\n")}
        self.assertEqual(fp.files, expected)
        text = "".join(f"{p}\t{h}\n" for p, h in sorted(expected.items()))
        self.assertEqual(fp.sha256, sha(text.encode("utf-8")))
        self.assertEqual(gates.fingerprint_sha256(expected), fp.sha256)
        self.assertEqual(gates.fingerprint_sha256(dict(reversed(list(expected.items())))), fp.sha256)

    def test_deviations_and_protocol_lie_outside_the_fingerprint_ad1(self):
        before = gates.code_fingerprint(self.root).sha256
        write(self.root / "DEVIATIONS.md", "2026-12-20: a deviation\n")
        write(self.root / "PROTOCOL.md", "# changed\n")
        self.assertEqual(gates.code_fingerprint(self.root).sha256, before)
        self.assertEqual(gates.deviations_sha256(self.root), sha(b"2026-12-20: a deviation\n"))
        (self.root / "DEVIATIONS.md").unlink()
        self.assertIsNone(gates.deviations_sha256(self.root))

    def test_any_change_to_a_fingerprinted_file_changes_the_hash(self):
        before = gates.code_fingerprint(self.root).sha256
        write(self.root / "handler" / "bench_handler.py", "h = 4\n")
        self.assertNotEqual(gates.code_fingerprint(self.root).sha256, before)

    def test_finder_metadata_in_bin_lies_outside_the_fingerprint_ad153(self):
        """[AD153] Finder writes .DS_Store into a folder it shows, and .gitignore ignores it, so a
        fingerprinted bin/.DS_Store refused plan as 'not in the commit'. Nothing runs it: it is left
        out on disk and in the commit alike. Any other new file in bin/ still changes the hash."""
        before = gates.code_fingerprint(self.root)
        write(self.root / "bin" / ".DS_Store", "Bud1\n")
        after = gates.code_fingerprint(self.root)
        self.assertEqual((after.sha256, after.files), (before.sha256, before.files))
        self.assertFalse(gates.fingerprint_path_matches("bin/.DS_Store"))
        self.assertTrue(gates.fingerprint_path_matches("bin/s2zb"))
        write(self.root / "bin" / "helper", "#!/bin/sh\n")
        self.assertIn("bin/helper", gates.code_fingerprint(self.root).files)
        self.assertTrue(gates.fingerprint_path_matches("bin/helper"))

    def test_symlinks_refuse(self):
        outside = write(self.root.parent / "outside.py", "evil\n")
        cases = [self.root / "s2zbench" / "linked.py", self.root / "bin" / "s2zb-link"]
        for link in cases:
            with self.subTest(link=link.name):
                link.symlink_to(outside)
                try:
                    with self.assertRaises(gates.GateRefused) as cm:
                        gates.code_fingerprint(self.root)
                    self.assertEqual(cm.exception.gate, "provenance")
                finally:
                    link.unlink()
        folder = self.root.parent / "pkg"
        write(folder / "m.py")
        (self.root / "s2zbench" / "linkdir").symlink_to(folder)
        with self.assertRaises(gates.GateRefused):
            gates.code_fingerprint(self.root)

    def test_what_the_bootstrap_refuses_refuses_the_fingerprint_ad131(self):
        before = gates.code_fingerprint(self.root).sha256
        for name, make in (("s2zbench/sub", lambda p: write(p / "deep.py")),
                           ("s2zbench/workerstate", lambda p: write(p / "__init__.pyc")),
                           ("s2zbench/x.cpython-312-darwin.so", write), ("handler/bench_handler.pyc", write)):
            with self.subTest(name=name):
                target = self.root / name
                make(target)
                try:
                    with self.assertRaises(gates.GateRefused) as cm:
                        gates.code_fingerprint(self.root)
                    self.assertEqual(cm.exception.gate, "provenance")
                    self.assertIn(name, str(cm.exception))
                finally:
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
        self.assertEqual(gates.code_fingerprint(self.root).sha256, before)

    def test_a_symlinked_top_folder_refuses(self):
        other = tmpdir(self) / "other"
        shutil.copytree(self.root, other)
        shutil.rmtree(other / "handler")
        (other / "handler").symlink_to(self.root / "handler")
        with self.assertRaises(gates.GateRefused):
            gates.code_fingerprint(other)

    def test_path_matching_for_git_listings(self):
        yes = ["s2zbench/gates.py", "s2zbench/sub/x.py", "handler/bench_handler.py", "bin/s2zb", "bin/.hidden"]
        no = ["s2zbench/__pycache__/g.py", "s2zbench/notes.txt", "tests/test_gates.py", "bin/sub/x", "README.md",
              "s2zbench", "handler/x.pyc", "PROTOCOL.md", "DEVIATIONS.md", "bin"]
        self.assertEqual([p for p in yes if gates.fingerprint_path_matches(p)], yes)
        self.assertEqual([p for p in no if gates.fingerprint_path_matches(p)], [])

    def test_the_repositorys_own_fingerprint(self):
        fp = gates.code_fingerprint(ROOT)
        self.assertIn("s2zbench/gates.py", fp.files)
        self.assertIn("handler/bench_handler.py", fp.files)
        self.assertFalse(any("__pycache__" in p or p.startswith("tests/") for p in fp.files))


class HeadCommitTests(unittest.TestCase):
    def setUp(self):
        self.root = tmpdir(self) / "repo"
        self.git = self.root / ".git"
        (self.git / "refs" / "heads").mkdir(parents=True)

    def head(self, text: str) -> None:
        write(self.git / "HEAD", text)

    def test_detached_head(self):
        self.head(COMMIT + "\n")
        self.assertEqual(gates.read_head_commit(self.root), COMMIT)

    def test_a_branch_from_its_loose_ref_then_from_packed_refs(self):
        self.head("ref: refs/heads/main\n")
        write(self.git / "packed-refs", f"# pack-refs with: peeled fully-peeled sorted\n{OTHER_COMMIT} refs/heads/main\n"
                                         f"^{COMMIT}\n")
        self.assertEqual(gates.read_head_commit(self.root), OTHER_COMMIT)
        write(self.git / "refs" / "heads" / "main", COMMIT + "\n")
        self.assertEqual(gates.read_head_commit(self.root), COMMIT)  # a loose ref wins

    def test_a_nested_branch_name(self):
        self.head("ref: refs/heads/feature/x\n")
        write(self.git / "refs" / "heads" / "feature" / "x", COMMIT + "\n")
        self.assertEqual(gates.read_head_commit(self.root), COMMIT)

    def test_anything_else_refuses(self):
        cases = {
            "no commit yet": "ref: refs/heads/main\n",
            "short hash": "0123abc\n",
            "uppercase": COMMIT.upper() + "\n",
            "other ref space": "ref: refs/remotes/origin/main\n",
            "traversal": "ref: refs/heads/../../../etc\n",
            "hidden part": "ref: refs/heads/.hidden\n",
            "garbage": "hello\n",
        }
        for name, text in cases.items():
            with self.subTest(case=name), self.assertRaises(gates.GateRefused) as cm:
                self.head(text)
                gates.read_head_commit(self.root)
            self.assertEqual(cm.exception.gate, "provenance")

    def test_a_branch_name_cannot_reach_outside_refs_heads(self):
        write(self.git / "planted", COMMIT + "\n")  # .git/refs/heads/../../planted
        for name in ("../../planted", "a/../../../planted"):
            with self.subTest(name=name), self.assertRaises(gates.GateRefused):
                self.head(f"ref: refs/heads/{name}\n")
                gates.read_head_commit(self.root)

    def test_a_malformed_ref_file_refuses(self):
        self.head("ref: refs/heads/main\n")
        write(self.git / "refs" / "heads" / "main", "not a commit\n")
        with self.assertRaises(gates.GateRefused):
            gates.read_head_commit(self.root)

    def test_git_must_be_a_directory(self):
        other = tmpdir(self) / "wt"
        write(other / ".git", "gitdir: /elsewhere\n")
        with self.assertRaises(gates.GateRefused):
            gates.read_head_commit(other)
        with self.assertRaises(gates.GateRefused):
            gates.read_head_commit(tmpdir(self))

    def test_a_symlinked_git_directory_is_refused_even_when_it_reads_well(self):
        self.head(COMMIT + "\n")
        linked = tmpdir(self) / "linked"
        linked.mkdir()
        (linked / ".git").symlink_to(self.git)
        self.assertEqual(gates.read_head_commit(self.root), COMMIT)
        with self.assertRaises(gates.GateRefused) as cm:
            gates.read_head_commit(linked)
        self.assertIn(".git must be a directory", str(cm.exception))
        self.assertFalse(gates.tag_exists(linked))


def completed(cmd, code=0, out=b"", err=b""):
    return subprocess.CompletedProcess(cmd, code, out, err)


class FakeGit:
    """Answers the hardened git by its arguments after the fixed prefix (11 items)."""

    PREFIX = 3 + len(gates._GIT_OPTIONS)

    def __init__(self, answers: dict[tuple[str, ...], object]):
        self.answers = answers
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        answer = self.answers.get(tuple(cmd[self.PREFIX:]))
        if answer is None:
            return completed(cmd, 128, b"", b"fatal: unexpected arguments\n")
        if isinstance(answer, int):
            return completed(cmd, answer)
        return completed(cmd, 0, answer if isinstance(answer, bytes) else answer.encode("utf-8"))


class RunGitTests(unittest.TestCase):
    def test_the_exact_command_and_environment(self):
        fake = FakeGit({("status",): "ok"})
        with mock.patch.dict(os.environ, {"HOME": "/Users/owner"}):
            self.assertEqual(gates.run_git("/repo", "status", runner=fake), "ok")
        cmd, kwargs = fake.calls[0]
        self.assertEqual(cmd, ["/usr/bin/git", "-C", "/repo", "--no-replace-objects", "-c", "core.fsmonitor=false",
                               "-c", "core.untrackedCache=false", "-c", "status.showUntrackedFiles=all", "-c",
                               "core.hooksPath=/dev/null", "status"])
        self.assertEqual(kwargs["env"], {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
                                         "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_REPLACE_OBJECTS": "1",
                                         "HOME": "/Users/owner", "PATH": "/usr/bin:/bin", "LANG": "C"})
        self.assertEqual(kwargs["timeout"], 60)
        self.assertTrue(kwargs["capture_output"])

    def test_output_bytes_survive_the_round_trip(self):
        raw = b"\xff\xfe binary \x00 \r\n end"
        out = gates.run_git("/repo", "show", runner=FakeGit({("show",): raw}))
        self.assertEqual(gates._git_bytes(out), raw)
        self.assertEqual(gates.run_git("/repo", "x", runner=lambda cmd, **kw: completed(cmd, 0, "text")), "text")

    def test_failures_refuse_with_the_provenance_gate(self):
        def missing(cmd, **kw):
            raise FileNotFoundError(cmd[0])

        def slow(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, 60)

        for runner, fragment in ((missing, "not found"), (slow, "60 s"),
                                 (lambda cmd, **kw: completed(cmd, 128, b"", b"fatal: not a git repository\n"),
                                  "(exit 128): fatal: not a git repository")):
            with self.subTest(fragment=fragment), self.assertRaises(gates.GitFailed) as cm:
                gates.run_git("/repo", "status", runner=runner)
            self.assertEqual(cm.exception.gate, "provenance")
            self.assertIn(fragment, str(cm.exception))


def tree_listing(files: dict[str, bytes], modes: dict[str, str] | None = None) -> bytes:
    """`ls-tree -r -z --full-tree` output for a commit holding `files` (path -> bytes) [AD132]."""
    modes = modes or {}
    return b"".join(f"{modes.get(path, '100644')} blob {gates.git_blob_id(data)}\t{path}".encode() + b"\0"
                    for path, data in sorted(files.items()))


class ProvenanceFixture:
    """A temporary repository whose .git/HEAD is a detached commit, and the git answers for it."""

    def __init__(self, test: unittest.TestCase) -> None:
        self.root = tmpdir(test) / "repo"
        write(self.root / ".git" / "HEAD", COMMIT + "\n")
        self.protocol = b"# Protocol\n\n### Confirmatory\nrules\n"
        write(self.root / "PROTOCOL.md", self.protocol.decode())
        write(self.root / "s2zbench" / "__init__.py", "v = 1\n")
        write(self.root / "bin" / "s2zb", "#!/bin/sh\n")
        self.data = self.root / "data"
        write(self.data / "PROTOCOL.sha256", sha(self.protocol) + "  PROTOCOL.md\n")
        self.tagged = {"s2zbench/__init__.py": b"v = 0\n", "bin/s2zb": b"#!/bin/sh\n", "README.md": b"r\n"}
        tag = constants.PROTOCOL_TAG
        self.answers: dict[tuple[str, ...], object] = {
            ("rev-parse", "--verify", "HEAD^{commit}"): COMMIT + "\n",
            ("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=no"): "",
            ("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"): OTHER_COMMIT + "\n",
            ("merge-base", "--is-ancestor", OTHER_COMMIT, "HEAD"): "",
            ("show", f"{OTHER_COMMIT}:PROTOCOL.md"): self.protocol,
            ("ls-tree", "-r", "--name-only", OTHER_COMMIT): "".join(p + "\n" for p in sorted(self.tagged))
            + "PROTOCOL.md\n",
        }
        # [AD132] HEAD's tree: the working files, so the content check passes.
        self.committed = {"s2zbench/__init__.py": b"v = 1\n", "bin/s2zb": b"#!/bin/sh\n", "PROTOCOL.md": self.protocol}
        self.answers[self.LS_TREE] = tree_listing(self.committed, {"bin/s2zb": "100755"})
        for path, content in self.tagged.items():
            self.answers[("show", f"{OTHER_COMMIT}:{path}")] = content

    LS_TREE = ("ls-tree", "-r", "-z", "--full-tree", COMMIT)

    def provenance(self, confirmatory: bool = False, changes: dict | None = None):
        fake = FakeGit({**self.answers, **(changes or {})})
        return gates.git_provenance(self.root, self.data, confirmatory=confirmatory, runner=fake), fake


class GitProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.fx = ProvenanceFixture(self)

    def refused(self, gate: str, confirmatory: bool = False, changes: dict | None = None) -> str:
        with self.assertRaises(gates.GateRefused) as cm:
            self.fx.provenance(confirmatory, changes)
        self.assertEqual(cm.exception.gate, gate)
        return str(cm.exception)

    def test_a_clean_pilot_tree(self):
        prov, fake = self.fx.provenance()
        self.assertEqual(prov.commit, COMMIT)
        self.assertIsNone(prov.freeze)
        self.assertEqual(prov.code, gates.code_fingerprint(self.fx.root))
        self.assertEqual([call[0][FakeGit.PREFIX] for call in fake.calls], ["rev-parse", "ls-tree", "status"])

    def test_a_repository_without_a_commit_refuses(self):
        self.assertIn("no commit", self.refused("provenance", False, {("rev-parse", "--verify", "HEAD^{commit}"): 128}))

    def test_the_code_on_disk_must_be_the_commits_by_content_ad132(self):
        committed = dict(self.fx.committed)
        listing = self.fx.LS_TREE
        cases = {
            "a changed file": ({**committed, "s2zbench/__init__.py": b"v = 0\n"}, {}, "differ from the commit's "
                               "(s2zbench/__init__.py)"),
            "a file not in the commit": ({k: v for k, v in committed.items() if k != "bin/s2zb"}, {},
                                         "not in the commit (bin/s2zb)"),
            "a file of the commit missing on disk": ({**committed, "handler/bench_handler.py": b"h\n"}, {},
                                                     "of the commit are missing (handler/bench_handler.py)"),
            "a symlink in the commit": (committed, {"s2zbench/__init__.py": "120000"}, "(s2zbench/__init__.py)"),
        }
        for name, (files, modes, fragment) in cases.items():
            with self.subTest(case=name):
                message = self.refused("provenance", False, {listing: tree_listing(files, modes)})
                self.assertIn("the code on disk is not the commit's", message)
                self.assertIn(fragment, message)
        others = {k: v for k, v in committed.items() if k != "s2zbench/__init__.py"}
        blob = gates.git_blob_id(committed["s2zbench/__init__.py"]).encode()
        gitlink = tree_listing(others) + b"160000 commit " + blob + b"\ts2zbench/__init__.py\0"
        self.assertIn("differ from the commit's (s2zbench/__init__.py)",
                      self.refused("provenance", False, {listing: gitlink}))
        self.assertIn("cannot read", self.refused("provenance", False, {listing: b"garbage\0"}))
        # Files outside the fingerprint (README, PROTOCOL.md) do not enter this check; git status keeps them.
        self.fx.provenance(False, {listing: tree_listing({**committed, "README.md": b"r\n", "PROTOCOL.md": b"x"})})
        # AD131's scan runs first: a planted package refuses before git is asked about the tree.
        write(self.fx.root / "s2zbench" / "gates" / "__init__.pyc")
        with self.assertRaises(gates.GateRefused) as cm:
            self.fx.provenance()
        self.assertIn("s2zbench/gates", str(cm.exception))

    def test_head_must_agree_with_the_file_read(self):
        self.refused("provenance", False, {("rev-parse", "--verify", "HEAD^{commit}"): OTHER_COMMIT + "\n"})

    def test_any_tracked_change_refuses_wherever_it_is(self):
        status = ("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=no")
        for entries in (" M s2zbench/gates.py\0", "M  README.md\0", " D data/kept.txt\0", "UU PROTOCOL.md\0",
                        "R  new.py\0old.py\0", "A  private/notes.txt\0"):
            with self.subTest(entries=entries):
                self.assertIn("tracked change", self.refused("provenance", False, {status: entries}))

    def test_untracked_files_refuse_outside_data_and_private(self):
        status = ("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=no")
        self.fx.provenance(False, {status: "?? data/PROTOCOL.sha256\0?? private/private.toml\0?? data/state/ledger.json\0"})
        for entries in ("?? notes.md\0", "?? database/x\0", "?? s2zbench/new.py\0", "?? privateer/x\0"):
            with self.subTest(entries=entries):
                self.assertIn("untracked", self.refused("provenance", False, {status: entries}))

    def test_a_rename_consumes_its_original_path(self):
        status = ("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=no")
        message = self.refused("provenance", False, {status: "R  data/b\0data/a\0?? data/c\0"})
        self.assertIn("1 tracked change(s) (data/b)", message)
        self.assertNotIn("untracked", message)

    def test_the_confirmatory_freeze(self):
        prov, _ = self.fx.provenance(confirmatory=True)
        files = {p: sha(c) for p, c in self.fx.tagged.items() if p != "README.md"}
        self.assertEqual(prov.freeze, {"tag": constants.PROTOCOL_TAG, "tag_commit": OTHER_COMMIT,
                                       "protocol_sha256": sha(self.fx.protocol),
                                       "tag_code_sha256": gates.fingerprint_sha256(files), "tag_code_files": files})

    def test_the_freeze_refusals(self):
        tag_ref = ("rev-parse", "--verify", f"refs/tags/{constants.PROTOCOL_TAG}^{{commit}}")
        self.assertIn("does not exist", self.refused("freeze", True, {tag_ref: 128}))
        self.assertIn("ancestor", self.refused("freeze", True, {("merge-base", "--is-ancestor", OTHER_COMMIT,
                                                                 "HEAD"): 1}))
        self.assertIn("one SHA-256", self.refused("freeze", True, {("show", f"{OTHER_COMMIT}:PROTOCOL.md"): b"x"}))

    def test_the_hash_file_and_the_working_protocol_must_match_too(self):
        write(self.fx.data / "PROTOCOL.sha256", "f" * 64 + "\n")
        self.refused("freeze", True)
        write(self.fx.data / "PROTOCOL.sha256", sha(self.fx.protocol) + "\n")
        write(self.fx.root / "PROTOCOL.md", "edited after the freeze\n")
        self.refused("freeze", True)
        (self.fx.data / "PROTOCOL.sha256").unlink()
        self.refused("freeze", True)

    def test_quoted_paths_in_the_tag_listing_are_unquoted(self):
        name = "s2zbench/café.py"
        listing = ("ls-tree", "-r", "--name-only", OTHER_COMMIT)
        changes = {listing: '"s2zbench/caf\\303\\251.py"\nbin/s2zb\n',
                   ("show", f"{OTHER_COMMIT}:{name}"): b"accent\n"}
        prov, _ = self.fx.provenance(True, changes)
        self.assertEqual(prov.freeze["tag_code_files"], {"bin/s2zb": sha(b"#!/bin/sh\n"), name: sha(b"accent\n")})
        self.assertEqual(gates._git_unquote('"a\\tb\\"c\\\\d"'), 'a\tb"c\\d')


def _git_usable() -> bool:
    try:
        return subprocess.run([gates.GIT, "--version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@unittest.skipUnless(_git_usable(), "no usable /usr/bin/git")
class RealGitTests(unittest.TestCase):
    """The hardened git against a real local repository (no network: init, commit, tag)."""

    def setUp(self):
        base = tmpdir(self)
        self.root = base / "repo"
        self.home = base / "home"
        self.home.mkdir()
        write(self.root / "PROTOCOL.md", "# Protocol\n\n### Confirmatory\nfixed\n### Descriptive\n")
        write(self.root / "s2zbench" / "__init__.py", "v = 1\n")
        write(self.root / "handler" / "bench_handler.py", "h = 1\n")
        write(self.root / "bin" / "s2zb", LAUNCHER_TEXT, 0o755)
        write(self.root / ".gitignore", "data/state/\n")
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "first")
        self.git("tag", constants.PROTOCOL_TAG)
        write(self.root / "data" / "PROTOCOL.sha256", sha((self.root / "PROTOCOL.md").read_bytes()) + "\n")

    def git(self, *args: str) -> str:
        env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "HOME": str(self.home),
               "PATH": "/usr/bin:/bin", "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
               "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
        out = subprocess.run([gates.GIT, "-C", str(self.root), "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false",
                              "-c", "core.hooksPath=/dev/null", *args], env=env, capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout

    def test_provenance_and_the_freeze_of_a_clean_tagged_tree(self):
        prov = gates.git_provenance(self.root, self.root / "data", confirmatory=True)
        head = self.git("rev-parse", "HEAD").strip()
        self.assertEqual(prov.commit, head)
        self.assertEqual(gates.read_head_commit(self.root), head)
        self.assertEqual(prov.freeze["tag_commit"], head)
        self.assertEqual(prov.freeze["tag_code_files"], prov.code.files)
        self.assertEqual(prov.freeze["tag_code_sha256"], prov.code.sha256)
        gates.check_freeze_files(self.root, self.root / "data", prov.freeze)

    def test_a_later_commit_keeps_the_tag_as_an_ancestor(self):
        write(self.root / "s2zbench" / "__init__.py", "v = 2\n")
        self.git("commit", "-q", "-am", "second")
        prov = gates.git_provenance(self.root, self.root / "data", confirmatory=True)
        self.assertNotEqual(prov.freeze["tag_commit"], prov.commit)
        self.assertNotEqual(prov.freeze["tag_code_sha256"], prov.code.sha256)
        self.assertEqual(prov.freeze["tag_code_files"]["s2zbench/__init__.py"], sha(b"v = 1\n"))

    def test_a_dirty_tree_refuses_and_untracked_data_files_do_not(self):
        write(self.root / "data" / "state" / "x.json", "{}")
        write(self.root / "private" / "private.toml", "[tos]\n")
        gates.git_provenance(self.root, self.root / "data", confirmatory=False)
        write(self.root / "notes.md", "draft\n")
        with self.assertRaises(gates.GateRefused):
            gates.git_provenance(self.root, self.root / "data", confirmatory=False)
        (self.root / "notes.md").unlink()
        write(self.root / "handler" / "bench_handler.py", "h = 2\n")
        with self.assertRaises(gates.GateRefused):
            gates.git_provenance(self.root, self.root / "data", confirmatory=False)

    def test_what_git_status_cannot_see_still_refuses_ad132(self):
        """design-review-N2 and PI-4: index bits, ignore rules, a clean filter and a replace ref each
        make `git status` call a changed tree clean; the content check refuses every one."""
        root, init = self.root, self.root / "s2zbench" / "__init__.py"

        def refused(fragment: str) -> None:
            # What git status says: nothing but the untracked data/ folder, which plan allows.
            self.assertEqual(self.git("status", "--porcelain", "--untracked-files=normal"), "?? data/\n")
            with self.assertRaises(gates.GateRefused) as cm:
                gates.git_provenance(root, root / "data", confirmatory=False)
            self.assertEqual(cm.exception.gate, "provenance")
            self.assertIn(fragment, str(cm.exception))

        for bit in ("--assume-unchanged", "--skip-worktree"):
            with self.subTest(index_bit=bit):
                write(init, "v = 9\n")
                self.git("update-index", bit, "s2zbench/__init__.py")
                refused("differ from the commit's (s2zbench/__init__.py)")
                self.git("update-index", bit.replace("--", "--no-", 1), "s2zbench/__init__.py")
                write(init, "v = 1\n")
        with self.subTest(case="info/exclude"):
            write(root / ".git" / "info" / "exclude", "s2zbench/extra.py\nhandler/*\n")
            write(root / "s2zbench" / "extra.py", "planted = True\n")
            refused("not in the commit (s2zbench/extra.py)")
            (root / "s2zbench" / "extra.py").unlink()
            write(root / ".git" / "info" / "exclude", "")
        with self.subTest(case="a clean filter in the repository's config"):
            write(root / ".git" / "info" / "attributes", "*.py filter=hide\n")
            self.git("config", "filter.hide.clean", "sed s/9/1/")
            write(init, "v = 9\n")
            refused("differ from the commit's (s2zbench/__init__.py)")
            write(root / ".git" / "info" / "attributes", "")
            write(init, "v = 1\n")
        with self.subTest(case="a replace ref"):
            first = self.git("rev-parse", "HEAD").strip()
            write(init, "v = 9\n")
            self.git("commit", "-q", "-am", "the code that runs")
            second = self.git("rev-parse", "HEAD").strip()
            self.git("checkout", "-q", first)
            write(init, "v = 9\n")
            self.git("add", "s2zbench/__init__.py")
            self.git("replace", first, second)  # HEAD still names the first commit
            self.assertEqual(gates.read_head_commit(root), first)
            refused("differ from the commit's (s2zbench/__init__.py)")

    def test_packed_refs(self):
        self.git("pack-refs", "--all")
        self.assertFalse((self.root / ".git" / "refs" / "heads" / "main").exists())
        self.assertEqual(gates.read_head_commit(self.root), self.git("rev-parse", "HEAD").strip())
        self.assertTrue(gates.tag_exists(self.root))
        gates.check_freeze_files(self.root, self.root / "data")

    def test_a_tag_that_is_not_an_ancestor_refuses(self):
        self.git("checkout", "-q", "--orphan", "other")
        self.git("commit", "-q", "-m", "unrelated")
        with self.assertRaises(gates.GateRefused) as cm:
            gates.git_provenance(self.root, self.root / "data", confirmatory=True)
        self.assertEqual(cm.exception.gate, "freeze")

    def test_a_repository_without_a_commit_refuses(self):
        empty = tmpdir(self) / "empty"
        subprocess.run([gates.GIT, "init", "-q", str(empty)], env={"GIT_CONFIG_GLOBAL": "/dev/null",
                       "GIT_CONFIG_NOSYSTEM": "1", "HOME": str(self.home), "PATH": "/usr/bin:/bin"},
                       capture_output=True, timeout=60, check=True)
        with self.assertRaises(gates.GateRefused) as cm:
            gates.git_provenance(empty, empty / "data", confirmatory=False)
        self.assertEqual(cm.exception.gate, "provenance")


# =============================================================================================
# ST3: freeze files without git


class FreezeFilesTests(unittest.TestCase):
    def setUp(self):
        self.root = tmpdir(self) / "repo"
        self.protocol = b"# Protocol v1.0\n"
        write(self.root / "PROTOCOL.md", self.protocol.decode())
        self.data = self.root / "data"
        write(self.data / "PROTOCOL.sha256", sha(self.protocol) + "\n")
        write(self.root / ".git" / "refs" / "tags" / constants.PROTOCOL_TAG, COMMIT + "\n")
        self.freeze = {"tag": constants.PROTOCOL_TAG, "tag_commit": COMMIT, "protocol_sha256": sha(self.protocol),
                       "tag_code_sha256": "0" * 64, "tag_code_files": {}}

    def refused(self, freeze=None) -> str:
        with self.assertRaises(gates.GateRefused) as cm:
            gates.check_freeze_files(self.root, self.data, freeze)
        self.assertEqual(cm.exception.gate, "freeze")
        return str(cm.exception)

    def test_the_frozen_state_passes_with_and_without_a_document(self):
        gates.check_freeze_files(self.root, self.data)
        gates.check_freeze_files(self.root, self.data, self.freeze)

    def test_the_working_protocol_must_match_the_hash_file(self):
        write(self.root / "PROTOCOL.md", "# edited\n")
        self.assertIn("data/PROTOCOL.sha256", self.refused())

    def test_the_documents_frozen_hash_and_tag_must_match(self):
        self.refused({**self.freeze, "protocol_sha256": "e" * 64})
        self.refused({**self.freeze, "tag": "protocol-v1.1"})

    def test_the_hash_file_must_hold_a_sha256(self):
        for text in ("", "abc\n", "z" * 64 + "\n"):
            write(self.data / "PROTOCOL.sha256", text)
            self.refused()
        write(self.data / "PROTOCOL.sha256", sha(self.protocol).upper() + "  PROTOCOL.md\n")
        gates.check_freeze_files(self.root, self.data)  # shasum's output form; case-blind as in v0.4
        (self.data / "PROTOCOL.sha256").unlink()
        self.refused()

    def test_the_tag_must_exist_loose_or_packed(self):
        tag_file = self.root / ".git" / "refs" / "tags" / constants.PROTOCOL_TAG
        tag_file.unlink()
        self.assertIn("does not exist", self.refused())
        write(self.root / ".git" / "packed-refs", f"{COMMIT} refs/tags/{constants.PROTOCOL_TAG}\n")
        gates.check_freeze_files(self.root, self.data)
        write(self.root / ".git" / "packed-refs", f"{COMMIT} refs/tags/protocol-v1.0-rc\n")
        self.refused()
        write(tag_file, "not a hash\n")
        self.refused()

    def test_deviations_md_is_never_hashed_ad1(self):
        write(self.root / "DEVIATIONS.md", "anything\n")
        gates.check_freeze_files(self.root, self.data, self.freeze)


# =============================================================================================
# AD2: the Confirmatory subsection's hash


class ConfirmatorySubsectionTests(unittest.TestCase):
    def test_the_real_protocol_matches_the_reference_reading(self):
        text = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
        lines = text.split("\n")
        start = lines.index("### Confirmatory")
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("### "))
        expected = sha(("\n".join(lines[start:end]) + "\n").encode("utf-8"))
        self.assertEqual(gates.protocol_confirmatory_sha256(text), expected)

    def test_the_subsection_runs_to_the_next_level_3_heading_or_the_end(self):
        head = "# P\n## 7. Analysis\n"
        body = "### Confirmatory   \n- C1\n#### detail\n##not a heading\n"
        tail = "### Descriptive\n- x\n"
        self.assertEqual(gates.protocol_confirmatory_sha256(head + body + tail), sha(body.encode()))
        self.assertEqual(gates.protocol_confirmatory_sha256(head + body), sha(body.encode()))
        self.assertEqual(gates.protocol_confirmatory_sha256(head + body.rstrip("\n")),
                         sha(body.rstrip("\n").encode()))

    def test_each_line_keeps_its_own_ending(self):
        body = "### Confirmatory\r\n- C1\r\n"
        self.assertEqual(gates.protocol_confirmatory_sha256(body + "### Next\r\n"), sha(body.encode()))

    def test_only_the_subsection_matters(self):
        text = "intro\n### Confirmatory\nfixed\n### Descriptive\nold\n"
        self.assertEqual(gates.protocol_confirmatory_sha256(text),
                         gates.protocol_confirmatory_sha256(text.replace("old", "new").replace("intro", "x")))
        self.assertNotEqual(gates.protocol_confirmatory_sha256(text),
                            gates.protocol_confirmatory_sha256(text.replace("fixed", "changed")))

    def test_none_or_several_headings_refuse(self):
        for text in ("no heading\n", " ### Confirmatory\n", "### Confirmatory rules\n",
                     "### Confirmatory\na\n### Confirmatory\nb\n"):
            with self.subTest(text=text), self.assertRaises(gates.GateRefused) as cm:
                gates.protocol_confirmatory_sha256(text)
            self.assertEqual(cm.exception.gate, "provenance")


# =============================================================================================
# H2: the confirmation, over a real pseudo-terminal


PROMPT = gates.ConfirmPrompt(
    run_id=RUN_ID, arm="E1", model="schnell", account_label="acct1", cap_usd=0.69, arm_left_usd=1.0,
    global_left_usd=30.0, projected_usd=0.64, drain_reserve_usd=0.0408, image_digest_short="0123456789ab",
    private_path="/repo/private/private.toml", commit_short=COMMIT[:12], code_short="fedcba987654")


def read_until(fd: int, marker: bytes, timeout: float = 15.0) -> bytes:
    data = b""
    deadline = time.monotonic() + timeout
    while marker not in data:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"timed out waiting for {marker!r}; got {data!r}")
        ready, _, _ = select.select([fd], [], [], remaining)
        if ready:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            data += chunk
    return data


class StandingConfirmTests(unittest.TestCase):
    """[AD162] The owner's standing approval in place of the typed confirmation."""

    APPROVAL = config.StandingApproval(approved_at=1_000.0, expires_at=2_000.0, arms=("E1", "E3"), cap_usd=25.0,
                                       operator="an assistant", sha256="a" * 64)

    def problem(self, arm="E1", now=1_500.0, cap=25.0):
        return gates.standing_problem(self.APPROVAL, arm=arm, now=now, plan_cap_usd=cap)

    def test_it_covers_its_arms_times_and_amount_only(self):
        for arm, now, cap in (("E1", 1_500.0, 25.0), ("E3", 1_000.0, 25.0), ("E1", 1_999.9, 0.5)):
            self.assertIsNone(self.problem(arm, now, cap))
        nan = float("nan")
        for arm, now, cap, part in (
            ("E2", 1_500.0, 25.0, "covers E1, E3, not E2"), ("e1", 1_500.0, 25.0, "not e1"),
            ("E1", 999.9, 25.0, "starts at 1970-01-01T00:16:40Z"), ("E1", 2_000.0, 25.0, "ended at 1970-01-01T00:33:20Z"),
            ("E1", nan, 25.0, "starts at"), ("E1", 1_500.0, 25.01, "global cap $25.01 is above"),
            ("E1", 1_500.0, nan, "is above"),
        ):
            with self.subTest(arm=arm, now=now, cap=cap):
                self.assertIn(part, self.problem(arm, now, cap))

    def test_a_covered_run_prints_the_prompts_facts_and_asks_nothing(self):
        said = []
        with mock.patch.object(gates.os, "open", side_effect=AssertionError("a terminal was opened")), \
                mock.patch("builtins.input", side_effect=AssertionError("input() called")):
            gates.confirm_standing(PROMPT, self.APPROVAL, now=1_500.0, plan_cap_usd=25.0, say=said.append)
        (text,) = said
        self.assertTrue(text.startswith(gates.prompt_facts(PROMPT)))
        self.assertTrue(gates.prompt_text(PROMPT).startswith(gates.prompt_facts(PROMPT)))
        self.assertNotIn("Type the arm", text)
        for part in (RUN_ID, "E1 / schnell", "standing approval of 1970-01-01T00:16:40Z", "$25.00 in all"):
            self.assertIn(part, text)

    def test_a_run_outside_it_is_refused_and_prints_nothing(self):
        said = []
        with self.assertRaises(gates.GateRefused) as cm:
            gates.confirm_standing(PROMPT, self.APPROVAL, now=2_000.0, plan_cap_usd=25.0, say=said.append)
        self.assertEqual((cm.exception.gate, said), ("confirm", []))
        self.assertIn("nothing was started", str(cm.exception))


class ConfirmTests(unittest.TestCase):
    def test_the_expected_answer(self):
        self.assertEqual(gates.expected_answer(PROMPT), "E1 schnell 000Z")

    def ask_over_pty(self, answer: bytes) -> tuple[bytes, object]:
        master, slave = pty.openpty()
        self.addCleanup(os.close, slave)
        outcome: dict[str, object] = {}

        def ask():
            try:
                gates.confirm_on_tty(PROMPT, tty_path=os.ttyname(slave))
                outcome["result"] = "passed"
            except gates.GateRefused as exc:
                outcome["result"] = exc

        worker = threading.Thread(target=ask, daemon=True)
        worker.start()
        try:
            shown = read_until(master, b"Return: ")
            os.write(master, answer)
            worker.join(15)
        finally:
            os.close(master)
        self.assertFalse(worker.is_alive(), "confirm_on_tty did not return")
        return shown, outcome["result"]

    def test_the_right_answer_passes_case_and_spacing_ignored(self):
        for answer in (b"E1 schnell 000Z\n", b"  e1   SCHNELL\t000z \n", b"E1 schnell 000Z\r"):
            with self.subTest(answer=answer):
                shown, result = self.ask_over_pty(answer)
                self.assertEqual(result, "passed")
        for field in (RUN_ID, "E1 / schnell", "acct1", "$0.6900", "0123456789ab", "/repo/private/private.toml",
                      COMMIT[:12], "fedcba987654", "last 4 characters"):
            self.assertIn(field.encode(), shown)
        self.assertNotIn(b"E1 schnell 000Z", shown)  # the prompt states the form, not the answer

    def test_a_wrong_answer_refuses_after_one_try(self):
        for answer in (b"E1 schnell 0000\n", b"E2 schnell 000Z\n", b"E1 schnell\n", b"yes\n", b"\x04"):
            with self.subTest(answer=answer):
                _, result = self.ask_over_pty(answer)
                self.assertIsInstance(result, gates.GateRefused)
                self.assertEqual(result.gate, "confirm")

    def test_nothing_is_read_from_stdin(self):
        with mock.patch.object(sys, "stdin", mock.Mock(side_effect=AssertionError("stdin read"))), \
                mock.patch("builtins.input", side_effect=AssertionError("input() called")):
            _, result = self.ask_over_pty(b"E1 schnell 000Z\n")
        self.assertEqual(result, "passed")

    def test_without_a_terminal_it_refuses(self):
        with self.assertRaises(gates.GateRefused) as cm:
            gates.confirm_on_tty(PROMPT, tty_path=str(tmpdir(self) / "no-tty"))
        self.assertEqual((cm.exception.gate, str(cm.exception)), ("confirm", "no terminal: run needs /dev/tty"))

    def test_the_default_path_is_the_controlling_terminal(self):
        # A child whose controlling terminal is a fresh pty answers the real default, /dev/tty.
        pid, master = pty.fork()
        if pid == 0:  # pragma: no cover - the child process
            code = 4
            try:
                gates.confirm_on_tty(PROMPT)
                code = 0
            except gates.GateRefused:
                code = 3
            finally:
                os._exit(code)
        try:
            read_until(master, b"Return: ")
            os.write(master, b"e1 schnell 000z\n")
            deadline = time.monotonic() + 15
            while True:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    break
                if time.monotonic() > deadline:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    self.fail("the child never answered")
                with _Drain(master):
                    time.sleep(0.05)
        finally:
            os.close(master)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)


class _Drain:
    """Read whatever the child echoes so it never blocks on a full pty buffer."""

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        ready, _, _ = select.select([self.fd], [], [], 0)
        if ready:
            try:
                os.read(self.fd, 4096)
            except OSError:
                pass
        return False


# =============================================================================================
# T6: the run lock


HOLD_LOCK = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
print("locked", flush=True)
time.sleep(60)
"""


class RunLockTests(unittest.TestCase):
    def setUp(self):
        self.state = tmpdir(self) / "state"

    def test_acquire_release_and_the_file_stays(self):
        lock = gates.RunLock(self.state, RUN_ID)
        self.assertEqual(lock.path, self.state / "runs" / f"{RUN_ID}.lock")
        self.assertIs(lock.acquire(), lock)
        self.assertTrue(lock.held)
        self.assertEqual(stat.S_IMODE(os.stat(lock.path).st_mode), 0o600)
        lock.acquire()  # a no-op while held here
        lock.release()
        lock.release()
        self.assertFalse(lock.held)
        self.assertTrue(lock.path.exists())  # never deleted

    def test_a_second_holder_is_refused_without_blocking(self):
        with gates.RunLock(self.state, RUN_ID):
            started = time.monotonic()
            with self.assertRaises(gates.RunLocked) as cm:
                gates.RunLock(self.state, RUN_ID).acquire()
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual(cm.exception.gate, "lock")
            self.assertIn(RUN_ID, str(cm.exception))
            gates.RunLock(self.state, "e1-schnell-20261206T130000Z").acquire().release()  # other runs are free
        gates.RunLock(self.state, RUN_ID).acquire().release()

    def test_another_process_holding_it_refuses_until_that_process_ends(self):
        path = self.state / "runs" / f"{RUN_ID}.lock"
        path.parent.mkdir(parents=True)
        child = subprocess.Popen([sys.executable, "-c", HOLD_LOCK, str(path)], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "locked")
            with self.assertRaises(gates.RunLocked):
                gates.RunLock(self.state, RUN_ID).acquire()
        finally:
            child.kill()
            child.wait(30)
            child.stdout.close()
        gates.RunLock(self.state, RUN_ID).acquire().release()  # the lock died with the process

    def test_blocking_acquire_waits_for_the_holder(self):
        first = gates.RunLock(self.state, RUN_ID).acquire()
        timer = threading.Timer(0.3, first.release)
        timer.start()
        try:
            started = time.monotonic()
            second = gates.RunLock(self.state, RUN_ID).acquire(blocking=True)
            self.assertGreaterEqual(time.monotonic() - started, 0.2)
            second.release()
        finally:
            timer.cancel()
            first.release()

    def test_the_descriptor_is_not_inherited(self):
        with gates.RunLock(self.state, RUN_ID) as lock:
            self.assertFalse(os.get_inheritable(lock._fd))

    def test_run_ids_cannot_leave_the_folder(self):
        for bad in ("../x", "a/b", "", ".hidden", None):
            with self.subTest(run_id=bad), self.assertRaises(ValueError):
                gates.RunLock(self.state, bad)

    def test_a_symlink_at_the_lock_path_is_not_followed(self):
        target = write(self.state.parent / "elsewhere", "")
        link = self.state / "runs" / f"{RUN_ID}.lock"
        link.parent.mkdir(parents=True)
        link.symlink_to(target)
        with self.assertRaises(OSError) as cm:
            gates.RunLock(self.state, RUN_ID).acquire()
        self.assertEqual(cm.exception.errno, errno.ELOOP)


# =============================================================================================
# ST4/AD18: arm gates


E0_RUN = "e0-schnell-20261206T100000Z"
E1_RUN = "e1-schnell-20261207T100000Z"


class ArmGateTests(unittest.TestCase):
    def gate(self, arm, runs, states, markers=(), account="acct1"):
        return gates.arm_gate_problems(arm, account, ledger=StubLedger(runs, markers), states=states)

    def opened(self):
        """An E0 drill that opened the gates, and an E1 pilot that opened E2-E4."""
        runs = [ledger_run(E0_RUN, "E0", bill=settled_bill()), ledger_run(E1_RUN, "E1", bill=settled_bill())]
        return runs, [run_state(E0_RUN), run_state(E1_RUN)]

    def test_e0_needs_nothing(self):
        self.assertEqual(self.gate("E0", [], []), [])

    def test_everything_open(self):
        runs, states = self.opened()
        for arm in ("E1", "E2", "E3", "E4"):
            self.assertEqual(self.gate(arm, runs, states), [], arm)

    def test_e1_needs_a_finished_e0_drill_on_the_account(self):
        self.assertEqual(len(self.gate("E1", [], [])), 1)
        stopped = [ledger_run(E0_RUN, "E0", status="stopped", stop_reason="no_scale_down")]
        self.assertEqual(self.gate("E1", stopped, [run_state(E0_RUN)]), [])  # a calibration finding
        for record, state in (
            (ledger_run(E0_RUN, "E0", status="stopped", stop_reason="spend_cap"), run_state(E0_RUN)),
            (ledger_run(E0_RUN, "E0", status="error"), run_state(E0_RUN)),
            (ledger_run(E0_RUN, "E0", status="running"), run_state(E0_RUN)),
            (ledger_run(E0_RUN, "E0"), run_state(E0_RUN, proof="vanished_accepted")),
            (ledger_run(E0_RUN, "E0"), run_state(E0_RUN, created=("ep-a", "ep-b"), deleted=("ep-a",))),
            (ledger_run(E0_RUN, "E0"), run_state(E0_RUN, deleted=(), vanished=("ep-a",))),
            (ledger_run(E0_RUN, "E0"), run_state(E0_RUN, created=(), deleted=())),
            (ledger_run(E0_RUN, "E0"), run_state(E0_RUN, pending={"name": "s2zb-e0-x", "t_wall": T0})),
            (ledger_run(E0_RUN, "E0", account="acct2"), run_state(E0_RUN)),
            (ledger_run(E0_RUN, "E0"), None),
        ):
            with self.subTest(record=record["status"], account=record["account_label"]):
                problems = self.gate("E1", [record], [state] if state else [])
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("no E0 run on account acct1", problems[0])

    def test_a_vanished_id_shuts_the_gate_even_beside_a_proven_deletion(self):
        # Inconsistent lists (validate keeps vanished and deleted disjoint, so only an in-memory
        # change makes them), but RunState.teardown_proven checks "no vanished id" on its own.
        state = run_state(E0_RUN)
        state.vanished = [{"endpoint_id": "ep-a", "first_404_wall": T0 + 500}]
        self.assertEqual(len(self.gate("E1", [ledger_run(E0_RUN, "E0")], [state])), 1)

    def test_any_earlier_qualifying_e0_run_opens_e1(self):
        failed = "e0-schnell-20261206T110000Z"
        runs = [ledger_run(E0_RUN, "E0"), ledger_run(failed, "E0", status="error")]
        self.assertEqual(self.gate("E1", runs, [run_state(E0_RUN), run_state(failed)]), [])

    def test_the_runstates_own_teardown_proven_decides_ad100(self):
        # gates holds no copy of the rule: whatever RunState.teardown_proven() says, the gate follows.
        runs, states = self.opened()
        with mock.patch.object(guards.RunState, "teardown_proven", autospec=True, return_value=False) as proven:
            problems = self.gate("E1", runs, states)
        self.assertEqual(len(problems), 1, problems)
        self.assertEqual([call.args[0].run_id for call in proven.call_args_list], [E0_RUN])
        unproven = [ledger_run(E0_RUN, "E0")], [run_state(E0_RUN, deleted=(), vanished=("ep-a",))]
        self.assertEqual(len(self.gate("E1", *unproven)), 1)
        with mock.patch.object(guards.RunState, "teardown_proven", autospec=True, return_value=True):
            self.assertEqual(self.gate("E1", *unproven), [])

    def test_e2_needs_the_latest_e1_completed_settled_and_without_a_bound_check_failure(self):
        runs, states = self.opened()
        later = "e1-schnell-20261208T100000Z"
        cases = {
            "not completed": ledger_run(later, "E1", status="stopped", stop_reason="spend_cap", bill=settled_bill()),
            "unsettled": ledger_run(later, "E1", bill=settled_bill(settled=False)),
            "no bill": ledger_run(later, "E1"),
        }
        for name, record in cases.items():
            with self.subTest(case=name):
                problems = self.gate("E2", runs + [record], states + [run_state(later)])
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(f"latest E1 run ({later})", problems[0])
        for ack in (False, True):  # an acknowledged bound_check_failed marker still shuts the gate
            with self.subTest(ack=ack):
                problems = self.gate("E3", runs, states, markers=[marker("bound_check_failed", E1_RUN, ack=ack)])
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("bound_check_failed", problems[0])
        self.assertEqual(self.gate("E3", runs, states, markers=[marker("bill_below_floor", E1_RUN)]), [])

    def test_e2_needs_an_e1_run_at_all(self):
        problems = self.gate("E4", [ledger_run(E0_RUN, "E0", bill=settled_bill())], [run_state(E0_RUN)])
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no E1 run", problems[0])

    def test_e2_needs_the_latest_e0_run_on_the_account_settled_and_clean(self):
        runs, states = self.opened()
        later = "e0-schnell-20261209T100000Z"
        problems = self.gate("E2", runs + [ledger_run(later, "E0", status="error")], states + [run_state(later)])
        self.assertEqual(len(problems), 1, problems)
        self.assertIn(f"latest E0 run on account acct1 ({later}) has no settled bill", problems[0])
        problems = self.gate("E2", runs, states, markers=[marker("bound_check_failed", E0_RUN, ack=True)])
        self.assertEqual(len(problems), 1, problems)
        # Another account's latest E0 run does not count for this account.
        other = ledger_run("e0-schnell-20261210T100000Z", "E0", account="acct2", status="error")
        self.assertEqual(self.gate("E2", runs + [other], states), [])

    def test_arm_ids_compare_case_blind_and_unknown_arms_refuse(self):
        runs, states = self.opened()
        runs = [{**run, "arm": run["arm"].lower()} for run in runs]
        self.assertEqual(self.gate("e2", runs, states), [])
        self.assertEqual(len(self.gate("E5", runs, states)), 1)


# =============================================================================================
# AD16/AD43/AD58: the preview gate


class PreviewGateTests(unittest.TestCase):
    def setUp(self):
        self.d = T0 + 1000.0
        self.due = self.d + constants.BILL_SETTLE_S

    def problems(self, states, read_walls, now, **kw):
        return gates.preview_gate_problems(states, read_walls, now, **kw)

    def test_a_run_without_a_confirmed_deletion_waits_for_nothing(self):
        alive = run_state(RUN_ID, deleted=())
        pending = run_state(E0_RUN, pending={"name": "s2zb-e0-x", "t_wall": T0})
        self.assertEqual(self.problems([alive, pending], {}, self.due + 10), [])

    def test_a_read_at_least_2_h_after_the_deletion_opens_the_gate(self):
        self.assertEqual(self.problems([run_state(RUN_ID)], {RUN_ID: [self.due]}, self.due + 1), [])
        self.assertEqual(self.problems([run_state(RUN_ID)], {RUN_ID: [self.d + 60, self.due + 5]}, self.due + 9), [])

    def test_an_early_read_or_no_read_names_the_run_and_the_due_time(self):
        early = self.problems([run_state(RUN_ID)], {RUN_ID: [self.due - 1]}, self.due - 600)
        self.assertEqual(len(early), 1)
        self.assertIn(RUN_ID, early[0])
        self.assertIn(gates._utc(self.due), early[0])
        self.assertIn("in 10 min", early[0])
        late = self.problems([run_state(RUN_ID)], {}, self.due + 3600)
        self.assertIn(f"due since {gates._utc(self.due)}", late[0])

    def test_the_gate_never_lapses_ad43(self):
        years = 3 * 365 * 86_400.0
        self.assertEqual(len(self.problems([run_state(RUN_ID)], {}, self.d + years)), 1)

    def test_waived_and_excluded_runs(self):
        states = [run_state(RUN_ID), run_state(E0_RUN)]
        self.assertEqual(len(self.problems(states, {}, self.due + 1)), 2)
        self.assertEqual(len(self.problems(states, {}, self.due + 1, waived={RUN_ID})), 1)
        self.assertEqual(self.problems(states, {}, self.due + 1, waived=frozenset({RUN_ID}), exclude_run_id=E0_RUN), [])

    def test_the_last_deletion_counts(self):
        data = state_file(RUN_ID, created=("ep-a", "ep-b"))
        data["deleted"][1]["deleted_wall"] = self.d + 5000
        state = guards.RunState.from_dict(data)
        self.assertEqual(len(self.problems([state], {RUN_ID: [self.due + 1]}, self.due + 2)), 1)
        self.assertEqual(self.problems([state], {RUN_ID: [self.due + 5000]}, self.due + 5001), [])

    def test_the_runstates_own_last_deletion_wall_decides_ad100(self):
        # gates holds no copy of the rule: the gate and the waivers follow RunState.last_deletion_wall().
        state = run_state(RUN_ID)
        with mock.patch.object(guards.RunState, "last_deletion_wall", autospec=True,
                               return_value=self.d + 9000) as wall:
            self.assertEqual(len(self.problems([state], {RUN_ID: [self.due + 1]}, self.due + 2)), 1)
            self.assertEqual(self.problems([state], {RUN_ID: [self.due + 9000]}, self.due + 9001), [])
            waiver = {"t_wall": self.due + 60, "reason": "the bill read keeps failing"}
            ledger = StubLedger([ledger_run(RUN_ID, "E2", waiver=waiver)])
            self.assertEqual(gates.standing_waivers(ledger, [state]), frozenset())  # made before d + 2 h
        self.assertEqual(ledger.waiver_calls, [(RUN_ID, self.d + 9000)])
        self.assertTrue(all(call.args == (state,) for call in wall.call_args_list))
        with mock.patch.object(guards.RunState, "last_deletion_wall", autospec=True, return_value=None):
            self.assertEqual(self.problems([state], {}, self.due + 2), [])  # no deletion: nothing owed

    def test_standing_waivers_judge_each_run_against_its_last_deletion_ad58(self):
        waiver = {"t_wall": self.due + 60, "reason": "the bill read keeps failing"}
        runs = [ledger_run(RUN_ID, "E2", waiver=waiver), ledger_run(E0_RUN, "E0")]
        ledger = StubLedger(runs)
        states = [run_state(RUN_ID), run_state(E0_RUN)]
        self.assertEqual(gates.standing_waivers(ledger, states), frozenset({RUN_ID}))
        self.assertEqual(ledger.waiver_calls, [(RUN_ID, self.d)])  # runs without a waiver are not asked
        waived = gates.standing_waivers(ledger, states)
        self.assertEqual(len(self.problems(states, {}, self.due + 120, waived=waived)), 1)  # E0 still owes a read

    def test_a_waiver_covers_only_the_deletion_it_was_made_after_ad58(self):
        waiver = {"t_wall": self.due + 60, "reason": "the bill read keeps failing"}
        ledger = StubLedger([ledger_run(RUN_ID, "E2", waiver=waiver)])
        # teardown --run re-opened the endpoint and deleted it again a day later
        redeleted = run_state(RUN_ID, deleted_wall=self.d + 86_400)
        waived = gates.standing_waivers(ledger, [redeleted])
        self.assertEqual(waived, frozenset())
        problems = self.problems([redeleted], {}, self.d + 86_400 + constants.BILL_SETTLE_S + 1, waived=waived)
        self.assertEqual(len(problems), 1)

    def test_a_waiver_replaced_by_a_counted_read_no_longer_stands(self):
        waiver = {"t_wall": self.due + 60, "reason": "the bill read keeps failing"}
        run = ledger_run(RUN_ID, "E2", waiver=waiver, bill=settled_bill(read_wall=self.due + 120, settled=False))
        self.assertEqual(gates.standing_waivers(StubLedger([run]), [run_state(RUN_ID)]), frozenset())

    def test_a_state_without_any_deletion_gives_no_waiver(self):
        waiver = {"t_wall": self.due + 60, "reason": "x"}
        ledger = StubLedger([ledger_run(RUN_ID, "E2", waiver=waiver)])
        self.assertEqual(gates.standing_waivers(ledger, []), frozenset())
        self.assertEqual(ledger.waiver_calls, [(RUN_ID, None)])
        ledger = StubLedger([ledger_run(RUN_ID, "E2", waiver=waiver)])
        self.assertEqual(gates.standing_waivers(ledger, [run_state(RUN_ID, deleted=())]), frozenset())
        self.assertEqual(ledger.waiver_calls, [(RUN_ID, None)])


# =============================================================================================
# AD100: the gates take RunState objects from guards.load_all_states, never state-file mappings


class RunStateBoundaryTests(unittest.TestCase):
    """Every gate that judges runs by their state refuses anything that is not a guards.RunState
    with a TypeError, before it reads anything: a state-file mapping, a list of them, a mapping of
    run id to state, a string, or a stand-in object with RunState's method names. No mapping
    fallback re-implements a guards rule [AD100]."""

    def setUp(self):
        self.data = tmpdir(self) / "data"

    def calls(self):
        ledger = StubLedger([ledger_run(E0_RUN, "E0"), ledger_run(E1_RUN, "E1")])
        return {
            "ledger_problems": lambda states: gates.ledger_problems(self.data, ledger, states),
            "arm_gate_problems": lambda states: gates.arm_gate_problems("E2", "acct1", ledger=ledger, states=states),
            "standing_waivers": lambda states: gates.standing_waivers(ledger, states),
            "preview_gate_problems": lambda states: gates.preview_gate_problems(states, {}, T0 + 1e6),
        }

    def test_a_state_file_mapping_is_refused_with_a_clear_type_error(self):
        for name, call in self.calls().items():
            with self.subTest(gate=name):
                with self.assertRaises(TypeError) as cm:
                    call([run_state(E0_RUN), state_file(E1_RUN)])
                message = str(cm.exception)
                for words in (f"gates.{name}", "RunState", "guards.load_all_states", "state-file mapping"):
                    self.assertIn(words, message)
                self.assertNotIn("ep-a", message)  # no endpoint id in the message

    def test_every_other_kind_of_states_is_refused_too(self):
        cases = {
            "a mapping of run id to state": {E0_RUN: run_state(E0_RUN)},
            "a single state-file mapping": state_file(E0_RUN),
            "a string": E0_RUN,
            "a stand-in with RunState's methods": [RunStateLookalike(state_file(E0_RUN))],
            "a None among the states": [run_state(E0_RUN), None],
            "not iterable": 42,
        }
        for name, call in self.calls().items():
            for case, states in cases.items():
                with self.subTest(gate=name, case=case):
                    with self.assertRaises(TypeError) as cm:
                        call(states)
                    self.assertIn(f"gates.{name}", str(cm.exception))

    def test_the_arm_gate_refuses_before_any_early_answer(self):
        for arm in ("E0", "E9"):  # E0 needs nothing, an unknown arm is a problem: both check states first
            with self.subTest(arm=arm), self.assertRaises(TypeError):
                gates.arm_gate_problems(arm, "acct1", ledger=StubLedger(), states=[state_file(E0_RUN)])

    def test_real_states_from_load_all_states_pass(self):
        state_dir = self.data / "state"
        for run_id in (E0_RUN, E1_RUN):
            run_state(run_id).save(guards.state_path(state_dir, run_id))
        states = guards.load_all_states(state_dir)
        for name, call in self.calls().items():
            with self.subTest(gate=name):
                call(states)  # no TypeError
                call(iter(states))  # any iterable of RunState objects
                call(())


# =============================================================================================
# AD47/AD62: pilot repeats


PROTO = "a" * 64
CODE = "b" * 64


def run_start(protocol=PROTO, code=CODE) -> dict:
    return {"type": "run_start", "protocol_sha256": protocol, "code_sha256": code}


class PilotRepeatTests(unittest.TestCase):
    def check(self, arm, runs, starts, markers, account="acct1", protocol=PROTO, code=CODE):
        return gates.pilot_repeat_problem(arm, account, ledger=StubLedger(runs, markers), run_starts=starts,
                                          protocol_sha256=protocol, code_sha256=code)

    def test_a_failed_e1_run_with_the_same_hashes_refuses_acknowledged_or_not(self):
        runs = [ledger_run(E1_RUN, "E1")]
        for reason in ("bound_check_failed", "bill_below_floor"):
            for ack in (False, True):
                with self.subTest(reason=reason, ack=ack):
                    problem = self.check("E1", runs, {E1_RUN: run_start()}, [marker(reason, E1_RUN, ack=ack)])
                    self.assertIsNotNone(problem)
                    self.assertIn(f"{E1_RUN} ({reason})", problem)
                    for words in ("section-10 pilot amendment", "documented platform incident", "harness fix",
                                  "only a harness fix"):
                        self.assertIn(words, problem)

    def test_a_new_protocol_hash_or_code_hash_lifts_it(self):
        runs, markers = [ledger_run(E1_RUN, "E1")], [marker("bound_check_failed", E1_RUN)]
        self.assertIsNone(self.check("E1", runs, {E1_RUN: run_start()}, markers, protocol="c" * 64))
        self.assertIsNone(self.check("E1", runs, {E1_RUN: run_start()}, markers, code="d" * 64))

    def test_every_earlier_run_counts_not_only_the_latest_ad62(self):
        repeat = "e1-schnell-20261208T100000Z"
        runs = [ledger_run(E1_RUN, "E1"), ledger_run(repeat, "E1")]
        starts = {E1_RUN: run_start(), repeat: run_start()}
        # The first run's 24 h read set the marker after the repeat had started; the repeat is clean.
        problem = self.check("E1", runs, starts, [marker("bill_below_floor", E1_RUN)])
        self.assertIsNotNone(problem)
        self.assertIn(E1_RUN, problem)
        self.assertNotIn(repeat, problem)

    def test_other_markers_and_clean_runs_do_not_refuse(self):
        runs = [ledger_run(E1_RUN, "E1")]
        for reason in ("hour_bucket_alarm", "balance_drop", "production_changed", "teardown_incomplete"):
            self.assertIsNone(self.check("E1", runs, {E1_RUN: run_start()}, [marker(reason, E1_RUN)]))
        self.assertIsNone(self.check("E1", runs, {E1_RUN: run_start()}, []))

    def test_a_run_without_a_run_start_is_skipped(self):
        runs, markers = [ledger_run(E1_RUN, "E1")], [marker("bound_check_failed", E1_RUN)]
        self.assertIsNone(self.check("E1", runs, {}, markers))
        self.assertIsNone(self.check("E1", runs, {E1_RUN: "not an event"}, markers))

    def test_e0_is_judged_per_account(self):
        runs, markers = [ledger_run(E0_RUN, "E0", account="acct2")], [marker("bound_check_failed", E0_RUN)]
        self.assertIsNone(self.check("E0", runs, {E0_RUN: run_start()}, markers, account="acct1"))
        problem = self.check("E0", runs, {E0_RUN: run_start()}, markers, account="acct2")
        self.assertIn("on account acct2", problem)

    def test_only_the_arms_own_runs_count_and_other_arms_never_refuse(self):
        runs, markers = [ledger_run(E0_RUN, "E0")], [marker("bound_check_failed", E0_RUN)]
        self.assertIsNone(self.check("E1", runs, {E0_RUN: run_start()}, markers))
        runs = [ledger_run(E1_RUN, "E1")]
        for arm in ("E2", "E3", "E4"):
            self.assertIsNone(self.check(arm, runs, {E1_RUN: run_start()}, [marker("bound_check_failed", E1_RUN)]))

    def test_confirmatory_runs_are_never_judged_here(self):
        e2 = "e2-schnell-20261220T100000Z"
        runs = [ledger_run(e2, "E2")]
        self.assertIsNone(self.check("E2", runs, {e2: run_start()}, [marker("bound_check_failed", e2)]))

    def test_arm_ids_compare_case_blind(self):
        runs = [{**ledger_run(E1_RUN, "E1"), "arm": "e1"}]
        self.assertIsNotNone(self.check("e1", runs, {E1_RUN: run_start()}, [marker("bound_check_failed", E1_RUN)]))


# =============================================================================================
# The same gates over the guards group's real v0.5 Ledger and RunState


class RealGuardsTests(unittest.TestCase):
    """arm_gate_problems, standing_waivers, preview_gate_problems, pilot_repeat_problem and
    ledger_problems over a Ledger and RunStates built through the guards group's own API (the
    RunState is the only kind of state the gates accept [AD100])."""

    def setUp(self):
        self.d = T0 + 1000.0  # state_file's deleted_wall

    def ledger(self, *, completed=True):
        ledger = guards.Ledger()
        for run_id, arm in ((E0_RUN, "E0"), (E1_RUN, "E1")):
            ledger.add_run(run_id, arm, "schnell", "acct1", f"tok{arm}", 0.34, worst_rate_usd_s=0.00034,
                           drain_reserve_usd=0.0408, observed_wall=T0)
            if completed:
                ledger.update_run(run_id, status="completed", observed_worst_usd=0.1, observed_wall=T0 + 900,
                                  observed_final=True)
        return ledger

    def settle(self, ledger, run_id):
        amounts = guards.BillAmounts(gpu_usd=0.05, total_usd=0.06, cpu_usd=0.0, disk_usd=0.01, fee_usd=0.0)
        ledger.record_bill(run_id, read_wall=self.d + constants.BILL_SETTLED_S + 60, amounts=amounts, floor_usd=0.01,
                           settled=True)

    def states(self, **e1_changes):
        return [run_state(E0_RUN), run_state(E1_RUN, **e1_changes)]

    def test_the_arm_gates(self):
        ledger, states = self.ledger(), self.states()
        self.assertEqual(gates.arm_gate_problems("E1", "acct1", ledger=ledger, states=states), [])
        self.assertEqual(len(gates.arm_gate_problems("E2", "acct1", ledger=ledger, states=states)), 2)  # unsettled
        self.settle(ledger, E0_RUN)
        self.settle(ledger, E1_RUN)
        self.assertEqual(gates.arm_gate_problems("E2", "acct1", ledger=ledger, states=states), [])
        added = ledger.bill_marker("bound_check_failed", account_label="acct1", run_id=E1_RUN, t_wall=T0 + 9e4)
        ledger.ack_marker(added["id"], reason="checked the console; amendment 1", t_wall=T0 + 9.1e4)
        problems = gates.arm_gate_problems("E3", "acct1", ledger=ledger, states=states)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("bound_check_failed", problems[0])

    def test_the_e0_drill_must_have_finished_its_teardown(self):
        ledger = self.ledger()
        e0_vanished = run_state(E0_RUN, deleted=(), vanished=("ep-a",))
        problems = gates.arm_gate_problems("E1", "acct1", ledger=ledger, states=[e0_vanished])
        self.assertEqual(len(problems), 1, problems)

    def test_the_preview_gate_with_a_real_waiver(self):
        ledger, states = self.ledger(), self.states()
        due = self.d + constants.BILL_SETTLE_S
        read_walls = {E0_RUN: [due + 1]}
        self.assertEqual(len(gates.preview_gate_problems(states, read_walls, due + 120)), 1)  # E1 owes a read
        ledger.record_waiver(E1_RUN, t_wall=due + 60, reason="the bill read keeps failing", last_deletion_wall=self.d)
        waived = gates.standing_waivers(ledger, states)
        self.assertEqual(waived, frozenset({E1_RUN}))
        self.assertEqual(gates.preview_gate_problems(states, read_walls, due + 120, waived=waived), [])
        # AD58: teardown --run re-opened the endpoint and deleted it again a day later.
        redeleted = self.states(deleted_wall=self.d + 86_400.0)
        waived = gates.standing_waivers(ledger, redeleted)
        self.assertEqual(waived, frozenset())
        self.assertEqual(len(gates.preview_gate_problems(redeleted, read_walls, self.d + 86_400 + due, waived=waived)),
                         1)

    def test_pilot_repeats(self):
        ledger = self.ledger()
        ledger.bill_marker("bill_below_floor", account_label="acct1", run_id=E1_RUN, t_wall=T0 + 9e4)
        starts = {E1_RUN: run_start(), E0_RUN: run_start()}
        problem = gates.pilot_repeat_problem("E1", "acct1", ledger=ledger, run_starts=starts, protocol_sha256=PROTO,
                                             code_sha256=CODE)
        self.assertIn(f"{E1_RUN} (bill_below_floor)", problem)
        self.assertIsNone(gates.pilot_repeat_problem("E0", "acct1", ledger=ledger, run_starts=starts,
                                                     protocol_sha256=PROTO, code_sha256=CODE))

    def test_ledger_problems_with_real_objects(self):
        data = tmpdir(self) / "data"
        ledger, states = self.ledger(), self.states()
        self.assertEqual(gates.ledger_problems(data, ledger, states), [])
        self.assertEqual(gates.ledger_problems(data, ledger, states[:1]),
                         [f"ledger run {E1_RUN} (completed) has no state file in state/runs/"])


# =============================================================================================
# L7: price plausibility


class PriceTests(unittest.TestCase):
    def test_list_prices_and_the_half_price_floor(self):
        rates = {"NVIDIA A40": 0.00034, "NVIDIA L40S": 0.00053, "NVIDIA RTX A6000": 0.00034}
        self.assertEqual(gates.price_problems(rates, ["NVIDIA A40", "NVIDIA L40S"]), [])
        self.assertEqual(gates.price_problems({"NVIDIA A40": 0.00017}, ["NVIDIA A40"]), [])  # exactly half passes
        low = gates.price_problems({"NVIDIA A40": 0.000169}, ["NVIDIA A40"])
        self.assertEqual(len(low), 1)
        self.assertIn("below 50% of the list price", low[0])

    def test_an_allowed_type_without_a_list_or_catalog_price_refuses(self):
        problems = gates.price_problems({"NVIDIA RTX A6000": 0.00034}, ["NVIDIA RTX A6000", "NVIDIA A40"])
        self.assertEqual(len(problems), 2)
        self.assertIn("no documented list price", problems[0])
        self.assertIn("no serverless price", problems[1])
        for bad in (None, float("nan"), "0.00034", True):
            self.assertEqual(len(gates.price_problems({"NVIDIA A40": bad}, ["NVIDIA A40"])), 1)

    def test_price_lines(self):
        lines = gates.price_lines({"NVIDIA A40": 0.00034, "X": 0.1}, ["NVIDIA A40", "X", "NVIDIA L40S"])
        self.assertEqual(lines, ["NVIDIA A40: catalog $0.000340/s, list $0.000340/s (100% of list)",
                                 "X: catalog $0.100000/s, list price unknown",
                                 "NVIDIA L40S: catalog none, list $0.000530/s"])


# =============================================================================================
# L9/AD14: the production reserve


class ReserveTests(unittest.TestCase):
    def test_enough_balance_passes_and_the_boundary_is_inclusive(self):
        self.assertIsNone(gates.reserve_problem(100.0, 0.64, 0.04, 50.0, spend_per_h_usd=2.0))
        self.assertIsNone(gates.reserve_problem(50.75, 0.5, 0.25, 50.0, spend_per_h_usd=0.0))

    def test_below_the_reserve_refuses(self):
        problem = gates.reserve_problem(50.0, 0.64, 0.04, 50.0, spend_per_h_usd=2.0)
        self.assertIn("below the production reserve", problem)

    def test_the_drain_reserve_counts(self):
        # 50.60 - 0.50 = 50.10 would pass; with the 0.20 drain reserve 49.90 is below the reserve.
        self.assertIn("below the production reserve", gates.reserve_problem(50.6, 0.5, 0.2, 50.0, spend_per_h_usd=1.0))
        self.assertIsNone(gates.reserve_problem(50.8, 0.5, 0.2, 50.0, spend_per_h_usd=1.0))

    def test_missing_inputs_refuse(self):
        self.assertIn("balance cannot be read", gates.reserve_problem(None, 0.64, 0.04, 50.0, spend_per_h_usd=2.0))
        self.assertIn("has no production_reserve_usd",
                      gates.reserve_problem(100.0, 0.64, 0.04, None, spend_per_h_usd=2.0))
        self.assertIn("has no production_spend_usd_per_h",
                      gates.reserve_problem(100.0, 0.64, 0.04, 50.0, spend_per_h_usd=None))
        for bad in (float("nan"), -1.0, "5"):
            self.assertIsNotNone(gates.reserve_problem(100.0, 0.64, 0.04, bad, spend_per_h_usd=2.0))
            self.assertIsNotNone(gates.reserve_problem(100.0, 0.64, 0.04, 50.0, spend_per_h_usd=bad))
        self.assertIsNotNone(gates.reserve_problem(float("inf"), 0.64, 0.04, 50.0, spend_per_h_usd=2.0))

    def test_the_spend_rate_is_keyword_only(self):
        with self.assertRaises(TypeError):
            gates.reserve_problem(100.0, 0.64, 0.04, 50.0, 2.0)  # type: ignore[misc]


# =============================================================================================
# L10: the production snapshot


PRIVATE = types.SimpleNamespace(accounts={
    "acct1": types.SimpleNamespace(production_endpoint_ids=("prod-placeholder-1", "prod-placeholder-2")),
    "acct2": types.SimpleNamespace(production_endpoint_ids=("prod-placeholder-9",)),
})


def endpoint(eid, name="prod", lo=0, hi=1, idle=5):
    return {"id": eid, "name": name, "workers": {"min": lo, "max": hi, "idleTimeout": idle}}


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.private_dir = tmpdir(self) / "private"
        self.private_dir.mkdir()
        self.rows = [endpoint("prod-placeholder-2", "b"), endpoint("s2zb-bench", "s2zb-e1-x"),
                     endpoint("prod-placeholder-1", "a", idle=60), endpoint("prod-placeholder-9", "other account")]

    def test_only_the_accounts_deny_listed_ids_sorted(self):
        snap = gates.production_snapshot(self.rows, PRIVATE, "acct1", T0)
        self.assertEqual(snap, {"account_label": "acct1", "t_wall": T0, "endpoints": [
            {"id": "prod-placeholder-1", "name": "a", "workers_min": 0, "workers_max": 1, "idle_timeout": 60},
            {"id": "prod-placeholder-2", "name": "b", "workers_min": 0, "workers_max": 1, "idle_timeout": 5}]})
        self.assertEqual(gates.production_snapshot({"endpoints": self.rows}, PRIVATE, "acct1", T0), snap)

    def test_a_row_without_workers_keeps_nulls(self):
        snap = gates.production_snapshot([{"id": "prod-placeholder-1", "name": "a"}], PRIVATE, "acct1", T0)
        self.assertEqual(snap["endpoints"][0], {"id": "prod-placeholder-1", "name": "a", "workers_min": None,
                                                "workers_max": None, "idle_timeout": None})

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            gates.production_snapshot(self.rows, PRIVATE, "acct3", T0)
        with self.assertRaises(ValueError):
            gates.production_snapshot("rows", PRIVATE, "acct1", T0)

    def test_save_is_create_only_with_private_modes_and_load_round_trips(self):
        snap = gates.production_snapshot(self.rows, PRIVATE, "acct1", T0)
        self.assertIsNone(gates.load_snapshot(self.private_dir, RUN_ID))
        path = gates.save_snapshot(self.private_dir, RUN_ID, snap)
        self.assertEqual(path, self.private_dir / "snapshots" / f"{RUN_ID}.json")
        self.assertEqual(stat.S_IMODE(os.stat(path.parent).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(gates.load_snapshot(self.private_dir, RUN_ID), snap)
        with self.assertRaises(FileExistsError):
            gates.save_snapshot(self.private_dir, RUN_ID, snap)
        self.assertEqual(gates.load_snapshot(self.private_dir, RUN_ID), snap)  # unchanged
        with self.assertRaises(ValueError):
            gates.save_snapshot(self.private_dir, "../escape", snap)

    def test_save_flushes_with_full_fsync(self):
        with mock.patch.object(gates.jsonl, "full_fsync") as flush:
            gates.save_snapshot(self.private_dir, RUN_ID, {"account_label": "acct1", "t_wall": T0, "endpoints": []})
        self.assertEqual(flush.call_count, 2)  # the file, then its folder

    def test_changes_are_counted_per_id(self):
        old = gates.production_snapshot(self.rows, PRIVATE, "acct1", T0)
        self.assertEqual(gates.snapshot_changes(old, self.rows, PRIVATE, "acct1"), 0)
        self.assertEqual(gates.snapshot_changes(old, list(reversed(self.rows)), PRIVATE, "acct1"), 0)
        changed = [endpoint("prod-placeholder-2", "b", hi=3), endpoint("prod-placeholder-1", "renamed", idle=60)]
        self.assertEqual(gates.snapshot_changes(old, changed, PRIVATE, "acct1"), 2)
        for field, row in (("min", endpoint("prod-placeholder-1", "a", lo=1, idle=60)),
                           ("idle", endpoint("prod-placeholder-1", "a", idle=61))):
            with self.subTest(field=field):
                self.assertEqual(gates.snapshot_changes(old, [row, self.rows[0]], PRIVATE, "acct1"), 1)
        self.assertEqual(gates.snapshot_changes(old, [self.rows[0]], PRIVATE, "acct1"), 1)  # one disappeared
        self.assertEqual(gates.snapshot_changes(old, [], PRIVATE, "acct1"), 2)
        bench_only = [endpoint("s2zb-other", "s2zb-e2-x"), endpoint("prod-placeholder-9")]
        self.assertEqual(gates.snapshot_changes(old, self.rows + bench_only, PRIVATE, "acct1"), 0)

    def test_rows_are_selected_by_the_guards_case_folding_rule_ad136(self):
        # PS-3: the deny-list spelled in other letter case; the guards protect these rows, so the
        # snapshot must hold them, and a change to them must count.
        upper = types.SimpleNamespace(accounts={"acct1": types.SimpleNamespace(
            production_endpoint_ids=("PROD-PLACEHOLDER-1", " Prod-Placeholder-2 "))})
        snap = gates.production_snapshot(self.rows, upper, "acct1", T0)
        self.assertEqual(snap, gates.production_snapshot(self.rows, PRIVATE, "acct1", T0))
        self.assertEqual([e["id"] for e in snap["endpoints"]], ["prod-placeholder-1", "prod-placeholder-2"])
        changed = [endpoint("prod-placeholder-2", "b", hi=0)]  # one gone, one with workers.max 0
        self.assertEqual(gates.snapshot_changes(snap, changed, upper, "acct1"), 2)
        rows = self.rows + [{"id": None, "name": "no id"}, {"name": "no id at all"}]
        self.assertEqual(gates.production_snapshot(rows, upper, "acct1", T0), snap)

    def test_an_id_that_appears_counts(self):
        old = gates.production_snapshot([self.rows[0]], PRIVATE, "acct1", T0)
        self.assertEqual(gates.snapshot_changes(old, self.rows, PRIVATE, "acct1"), 1)

    def test_comparing_a_missing_or_foreign_snapshot_is_an_error(self):
        with self.assertRaises(ValueError):
            gates.snapshot_changes(None, self.rows, PRIVATE, "acct1")  # type: ignore[arg-type]
        old = gates.production_snapshot(self.rows, PRIVATE, "acct2", T0)
        with self.assertRaises(ValueError):
            gates.snapshot_changes(old, self.rows, PRIVATE, "acct1")


# =============================================================================================
# T4.5: account identity


class AccountIdentityTests(unittest.TestCase):
    def test_the_documented_hmac(self):
        expected = hmac.new(b"salt-value", b"s2zb.account:placeholder-account-id", hashlib.sha256).hexdigest()
        self.assertEqual(gates.account_identity_hash("salt-value", "placeholder-account-id"), expected)
        self.assertNotEqual(gates.account_identity_hash("other-salt", "placeholder-account-id"), expected)
        self.assertRegex(expected, r"^[0-9a-f]{64}$")

    def test_empty_inputs_are_errors(self):
        for salt, account in (("", "x"), ("s", ""), (None, "x"), ("s", None)):
            with self.subTest(salt=salt, account=account), self.assertRaises(ValueError):
                gates.account_identity_hash(salt, account)


# =============================================================================================
# A4: clock offset


Sample = dataclasses.make_dataclass("Sample", ["t_send", "t_recv", "date"], frozen=True)


class ClockOffsetTests(unittest.TestCase):
    def test_the_interval(self):
        self.assertEqual(gates.clock_offset_interval(Sample(T0, T0 + 0.5, T0 + 2.0)), (1.5, 3.0))
        self.assertIsNone(gates.clock_offset_interval(None))
        with self.assertRaises(ValueError):
            gates.clock_offset_interval(Sample(T0, None, T0))

    def test_only_an_interval_wholly_outside_the_limit_refuses(self):
        self.assertIsNone(gates.clock_offset_problem((-1.0, 0.5)))
        self.assertIsNone(gates.clock_offset_problem((1.5, 3.0)))  # lo == limit: not wholly outside
        self.assertIsNone(gates.clock_offset_problem((-4.0, -1.5)))
        self.assertIsNone(gates.clock_offset_problem((-3.0, 3.0)))
        self.assertIn("more than 1.5 s", gates.clock_offset_problem((1.51, 2.6)))
        self.assertIsNotNone(gates.clock_offset_problem((-2.6, -1.51)))

    def test_no_sample_or_a_broken_interval_refuses(self):
        self.assertIn("Date header", gates.clock_offset_problem(None))
        self.assertIsNotNone(gates.clock_offset_problem((1.0, 0.0)))
        self.assertIsNotNone(gates.clock_offset_problem((float("nan"), 0.0)))

    def test_a_typical_answer(self):
        # Sent at t, answered 0.3 s later, Date truncated to the second.
        interval = gates.clock_offset_interval(Sample(T0 + 0.2, T0 + 0.5, T0))
        self.assertIsNone(gates.clock_offset_problem(interval))


# =============================================================================================
# L8: notifications


class NotifyTests(unittest.TestCase):
    def test_the_command_and_its_text(self):
        calls = []

        def runner(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return completed(cmd, 0)

        self.assertTrue(gates.notify("run_end", arm="E1", model="schnell", status="completed", runner=runner))
        cmd, kwargs = calls[0]
        self.assertEqual(cmd, ["/usr/bin/osascript", "-e",
                               'display notification "run end? E1 schnell completed" with title "s2zbench"'])
        self.assertEqual(kwargs["timeout"], 10)

    def test_unsafe_characters_become_question_marks(self):
        text = gates.notification_text("marker", arm='E1" & do shell script "x', model="sch\\nell", status=None)
        self.assertEqual(text, "marker? E1? ? do shell script ?x sch?nell ")
        self.assertEqual(gates.notification_text("teardown_incomplete"), "teardown incomplete? - - ")

    def test_it_never_raises_and_reports_the_exit_status(self):
        def boom(cmd, **kwargs):
            raise OSError("no osascript")

        def slow(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 10)

        self.assertFalse(gates.notify("marker", runner=boom))
        self.assertFalse(gates.notify("marker", runner=slow))
        self.assertFalse(gates.notify("marker", runner=lambda cmd, **kw: completed(cmd, 1)))
        calls = []  # notify swallows every exception, so record calls instead of failing inside the runner
        self.assertFalse(gates.notify("something_else", runner=lambda cmd, **kw: calls.append(cmd) or completed(cmd)))
        self.assertEqual(calls, [])


# =============================================================================================
# The module itself


class ModuleTests(unittest.TestCase):
    def test_gates_imports_only_the_standard_library_and_small_shared_modules(self):
        tree = ast.parse((ROOT / "s2zbench" / "gates.py").read_text(encoding="utf-8"))
        type_checking: set[int] = set()
        owner: dict[int, str] = {}  # import node -> the top-level function it sits in
        for node in tree.body:
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
                type_checking |= {id(child) for child in ast.walk(node)}
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                owner.update({id(child): node.name for child in ast.walk(node) if child is not node})
        module_level, typing_only = set(), set()
        lazy: dict[str, set[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = ({f"{node.module}.{a.name}" for a in node.names} if node.module == "s2zbench"
                         else {node.module or ""})
            else:
                continue
            if id(node) in type_checking:
                typing_only.update(names)
            elif id(node) in owner:
                for name in names:
                    lazy.setdefault(name, set()).add(owner[id(node)])
            else:
                module_level.update(names)
        ours = {name for name in module_level if name.startswith("s2zbench")}
        self.assertEqual(ours, {"s2zbench.constants", "s2zbench.jsonl", "s2zbench.keys"})
        # [AD100] Only the RunState boundary imports guards, when it is called, for the class alone.
        # [AD136] So does the snapshot's deny-list fold, for guards' own rule alone.
        self.assertEqual({name: where for name, where in lazy.items() if name.startswith("s2zbench")},
                         {"s2zbench.guards": {"_run_states", "_deny_fold"}})
        everything = module_level | set(lazy)
        self.assertEqual({n for n in everything if not n.startswith("s2zbench")
                          and n.split(".")[0] not in sys.stdlib_module_names}, set())
        self.assertEqual(typing_only, {"s2zbench.api", "s2zbench.config", "s2zbench.guards"})

    def test_gates_loads_only_standard_library_modules_under_the_launchers_flags(self):
        code = ("import sys; sys.path.append(sys.argv[1]); import s2zbench.gates; "
                "print(sorted({m.split('.')[0] for m in sys.modules} - set(sys.stdlib_module_names)"
                " - {'s2zbench', '__main__'})); "
                "print(sorted(m for m in sys.modules if m.startswith('s2zbench.')))")
        out = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)], capture_output=True, text=True,
                             timeout=60, env={"HOME": os.environ.get("HOME", "/tmp"), "PATH": "/usr/bin:/bin"})
        self.assertEqual(out.returncode, 0, out.stderr)
        foreign, ours = out.stdout.strip().splitlines()
        self.assertEqual(foreign, "[]")
        # Importing gates loads guards (or any other module of ours) only when a state gate runs.
        self.assertEqual(ours, str(["s2zbench.constants", "s2zbench.gates", "s2zbench.jsonl", "s2zbench.keys"]))


if __name__ == "__main__":
    unittest.main()

"""Tests for s2zbench.payload: the DECODER round trip, payload encoding, container commands and
the CPython 3.10 gate [H5].

The round trip runs the decoder in a real subprocess with the exact argv shape the endpoints
use (only the interpreter path is swapped for this machine's), so it proves what a worker sees.
It runs a second time under a real CPython 3.10, the schnell image's interpreter, when this
machine has one (payload.find_python310(None, $HOME)); those tests skip, naming the reason,
when it has none.
"""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from s2zbench import constants, payload

ROOT = Path(__file__).resolve().parents[1]
HANDLER_PATH = ROOT / "handler" / "bench_handler.py"
STUB_APP = ROOT / "tests" / "fixtures" / "handler" / "app"  # stub runpod, torch, generator, safety
# ARCHITECTURE "Tests under CPython 3.10": the interpreter that stands in for the schnell image's.
PY310 = payload.find_python310(None, os.environ.get("HOME", ""))
NO_PY310 = "no CPython 3.10 on this machine (payload.find_python310(None, $HOME) found none)"

PROBE_SCRIPT = textwrap.dedent(
    """
    import json, sys
    if __name__ == "__main__":
        print(json.dumps({
            "name": __name__,
            "path0": sys.path[0],
            "t0": BENCH_T0,
            "src_sha256": BENCH_SRC_SHA256,
            "has_file": "__file__" in globals(),
            "argv": sys.argv,
        }))
    """
)


def local_cmd(convention, interpreter=None):
    """cmd_for(convention) with the image interpreter swapped for `interpreter` (default: the one
    running the tests)."""
    cmd = payload.cmd_for(convention)
    cmd[0] = interpreter or sys.executable
    return cmd


class DecoderRoundTripTests(unittest.TestCase):
    interpreter = sys.executable

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-payload-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.app = self.tmp / "app"
        self.app.mkdir()
        self.cwd = self.tmp / "cwd"  # not the app root: sys.path[0] must come from the decoder
        self.cwd.mkdir()

    def write_script(self, text):
        path = self.tmp / "script.py"
        path.write_text(text, encoding="utf-8")
        return path

    def run_decoder(self, built, convention="v3-venv", app_root=None):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "BENCH_HANDLER_B64": built.b64}
        if app_root is not None:
            env["BENCH_APP_ROOT"] = app_root
        return subprocess.run(
            local_cmd(convention, self.interpreter), env=env, cwd=self.cwd, capture_output=True, text=True, timeout=60
        )

    def test_script_runs_as_main_with_t0_sha_and_app_root(self):
        script = self.write_script(PROBE_SCRIPT)
        built = payload.build_payload(script)
        for convention in payload.CONVENTIONS:
            with self.subTest(convention=convention):
                res = self.run_decoder(built, convention, app_root=str(self.app))
                self.assertEqual(res.returncode, 0, res.stderr)
                seen = json.loads(res.stdout)
                self.assertEqual(seen["name"], "__main__")
                self.assertEqual(seen["path0"], str(self.app))
                self.assertEqual(set(seen["t0"]), {"wall", "mono", "boot"})
                self.assertTrue(all(isinstance(v, float) for v in seen["t0"].values()))
                self.assertEqual(seen["src_sha256"], built.sha256)
                self.assertEqual(seen["src_sha256"], hashlib.sha256(script.read_bytes()).hexdigest())
                self.assertFalse(seen["has_file"])
                self.assertEqual(seen["argv"], ["-c"])

    def test_app_root_defaults_to_slash_app(self):
        built = payload.build_payload(self.write_script(PROBE_SCRIPT))
        res = self.run_decoder(built, app_root=None)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout)["path0"], "/app")

    def test_tracebacks_name_bench_handler_under_app_root(self):
        built = payload.build_payload(self.write_script('raise RuntimeError("boom")\n'))
        res = self.run_decoder(built, app_root=str(self.app))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn(f'File "{self.app}/bench_handler.py"', res.stderr)
        self.assertIn("RuntimeError: boom", res.stderr)

    def test_system_exit_code_passes_through(self):
        built = payload.build_payload(self.write_script("import sys\nsys.exit(3)\n"))
        res = self.run_decoder(built, "v2-nvidia", app_root=str(self.app))
        self.assertEqual(res.returncode, 3)


@unittest.skipIf(PY310 is None, NO_PY310)
class DecoderRoundTripPy310Tests(DecoderRoundTripTests):
    """[H5] The same round trip under CPython 3.10: the DECODER itself must run on the schnell image."""

    interpreter = PY310

    def test_the_interpreter_is_cpython_310(self):
        res = subprocess.run([self.interpreter, "-I", "-S", "-c", "import sys; print(sys.version_info[:2])"],
                             env={}, capture_output=True, text=True, timeout=60)
        self.assertEqual(res.stdout.strip(), "(3, 10)")


@unittest.skipIf(PY310 is None, NO_PY310)
class HandlerUnderPy310Tests(unittest.TestCase):
    """[H5] ARCHITECTURE "Tests under CPython 3.10": the real handler, shipped by build_payload and
    started by cmd_for("v2-nvidia") with its interpreter replaced by CPython 3.10, compiles, execs
    and reaches the ready phase with stub runpod, torch, generator and safety modules in
    BENCH_APP_ROOT, then serves one no-op job."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-py310-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.app = self.tmp / "app"
        shutil.copytree(STUB_APP, self.app, ignore=shutil.ignore_patterns("__pycache__"))
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()
        (self.tmp / "models").mkdir()
        self.jobs = self.tmp / "jobs.json"
        self.jobs.write_text(json.dumps([{"id": "job-1", "input": {"kind": "noop", "run_id": "run-0001", "job_seq": 0}}]))
        self.out = self.tmp / "out.json"

    def run_handler(self):
        built = payload.build_payload(HANDLER_PATH)
        env = {
            "PATH": "/usr/bin:/bin",
            "BENCH_HANDLER_B64": built.b64,
            "BENCH_APP_ROOT": str(self.app),
            "BENCH_RUN_ID": "run-0001",
            "BENCH_SALT_ID": "salt-test-id",
            "MODEL_ID": "stub/model-x",
            "HF_HUB_OFFLINE": "1",
            "MODEL_DIR": str(self.tmp / "models"),
            "SAFETY_MODEL_DIR": str(self.tmp / "models"),
            "S2ZB_STUB_JOBS": str(self.jobs),
            "S2ZB_STUB_OUT": str(self.out),
        }
        cmd = local_cmd("v2-nvidia", PY310)
        self.assertEqual(cmd[1:], payload.cmd_for("v2-nvidia")[1:])  # only the interpreter is swapped
        return built, subprocess.run(cmd, env=env, cwd=self.cwd, capture_output=True, text=True, timeout=120)

    def test_the_real_handler_reaches_ready_under_cpython_310(self):
        built, res = self.run_handler()
        self.assertEqual(res.returncode, 0, res.stderr)
        phases = [json.loads(line) for line in res.stdout.splitlines() if line.startswith('{"s2zb":"phase"')]
        names = [phase["name"] for phase in phases]
        self.assertEqual(names[0], "safety_check")
        self.assertEqual(names[-1], "ready")
        self.assertIn("process_identity", names)
        self.assertEqual(len({phase["proc_uuid"] for phase in phases}), 1)
        (output,) = json.loads(self.out.read_text())
        self.assertEqual((output["schema"], output["kind"], output["failure"]), (constants.JOB_SCHEMA, "noop", None))
        self.assertEqual(output["proc"]["handler_sha256"], built.sha256)
        self.assertTrue(output["proc"]["python"].startswith("3.10"), output["proc"]["python"])


class DecoderTextTests(unittest.TestCase):
    def test_no_whitespace_and_double_quotes_only(self):
        self.assertIsNone(re.search(r"\s", payload.DECODER))
        self.assertNotIn("'", payload.DECODER)
        self.assertIn('"', payload.DECODER)

    def test_is_one_valid_python_program(self):
        compile(payload.DECODER, "<decoder>", "exec")

    def test_records_t0_before_anything_else(self):
        self.assertTrue(payload.DECODER.startswith('T=__import__("time");T0={"wall":'))

    def test_never_adds_vendor_to_sys_path(self):
        self.assertNotIn("vendor", payload.DECODER)


class BuildPayloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-payload-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_fields_and_round_trip(self):
        script = self.tmp / "h.py"
        script.write_text(PROBE_SCRIPT, encoding="utf-8")
        raw = script.read_bytes()
        built = payload.build_payload(script)
        self.assertEqual(built.raw_bytes, len(raw))
        self.assertEqual(built.b64_bytes, len(built.b64))
        self.assertEqual(built.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(payload.decode_payload(built.b64), raw)
        base64.b64decode(built.b64, validate=True)  # plain base64 alphabet, nothing else
        self.assertEqual(payload.build_payload(script), built)  # deterministic

    def test_warns_above_32_kib(self):
        script = self.tmp / "big.py"
        noise = base64.b64encode(os.urandom(36_000)).decode("ascii")  # does not compress away
        script.write_text(f'NOISE = "{noise}"\n', encoding="utf-8")
        with self.assertWarnsRegex(UserWarning, "bytes of base64"):
            built = payload.build_payload(script)
        self.assertGreater(built.b64_bytes, payload.WARN_B64_BYTES)

    def test_real_handler_fits_without_a_size_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            built = payload.build_payload(ROOT / "handler" / "bench_handler.py")
        self.assertEqual([w for w in caught if "bytes of base64" in str(w.message)], [])
        self.assertLessEqual(built.b64_bytes, payload.WARN_B64_BYTES)

    def test_small_script_has_no_warning(self):
        script = self.tmp / "small.py"
        script.write_text("x = 1\n", encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            payload.build_payload(script)

    def test_threshold_is_on_the_base64_size(self):
        script = self.tmp / "h.py"
        script.write_text("x = 1\n", encoding="utf-8")
        just_over = "A" * (payload.WARN_B64_BYTES + 4)
        with mock.patch.object(payload, "encode_source", return_value=just_over):
            with self.assertWarnsRegex(UserWarning, "bytes of base64"):
                built = payload.build_payload(script)
        self.assertEqual(built.raw_bytes, len("x = 1\n"))
        self.assertEqual(built.b64_bytes, len(just_over))

    def test_rejects_source_that_cannot_compile(self):
        script = self.tmp / "bad.py"
        script.write_text("def broken(:\n", encoding="utf-8")
        with self.assertRaises(SyntaxError):
            payload.build_payload(script)

    def test_rejects_syntax_newer_than_python_310(self):
        script = self.tmp / "new.py"
        script.write_text("try:\n    pass\nexcept* ValueError:\n    pass\n", encoding="utf-8")
        with self.assertRaises(SyntaxError):
            payload.build_payload(script)


class CmdForTests(unittest.TestCase):
    def test_v2_nvidia(self):
        self.assertEqual(payload.cmd_for("v2-nvidia"), ["python3", "-u", "-c", payload.DECODER])

    def test_v3_venv(self):
        self.assertEqual(payload.cmd_for("v3-venv"), ["/opt/venv/bin/python", "-c", payload.DECODER])

    def test_unknown_convention(self):
        for bad in ("v1", "", "V3-VENV", None, ["v3-venv"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                payload.cmd_for(bad)

    def test_returns_a_fresh_list(self):
        first = payload.cmd_for("v3-venv")
        first.append("--oops")
        self.assertEqual(payload.cmd_for("v3-venv"), ["/opt/venv/bin/python", "-c", payload.DECODER])

    def test_never_uses_isolating_flags(self):
        """ARCHITECTURE.md: never -I, -E, -S, -P or -B on the image's interpreter (they would drop
        /opt/pyextra or site-packages, or change production's sys.path and .pyc behaviour)."""
        for convention in payload.CONVENTIONS:
            for flag in ("-I", "-E", "-S", "-P", "-B"):
                self.assertNotIn(flag, payload.cmd_for(convention))


class FindPython310Tests(unittest.TestCase):
    """[H5] payload.find_python310(configured, home)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-home-")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.uv = self.home / ".local" / "share" / "uv" / "python"

    def install(self, name, *, binary=True):
        """A fake uv-managed interpreter directory; the 'interpreter' is an empty file."""
        bindir = self.uv / name / "bin"
        bindir.mkdir(parents=True)
        if binary:
            (bindir / "python3.10").write_text("")
        return str(bindir / "python3.10")

    def test_a_configured_absolute_existing_file_wins(self):
        configured = self.install("elsewhere-3.10")
        self.install("cpython-3.10.16-macos-aarch64-none")
        self.assertEqual(payload.find_python310(configured, str(self.home)), configured)

    def test_a_configured_path_must_be_absolute_and_exist(self):
        cases = (
            ("bin/python3.10", "must be an absolute path"),
            ("python3.10", "must be an absolute path"),
            ("", "must be an absolute path"),
            (str(self.home / "missing" / "python3.10"), "names no existing file"),
            (str(self.home), "names no existing file"),  # a directory is not an interpreter
        )
        for configured, pattern in cases:
            with self.subTest(configured=configured):
                with self.assertRaisesRegex(payload.PayloadError, pattern) as cm:
                    payload.find_python310(configured, str(self.home))
                self.assertNotIn(str(self.home), str(cm.exception))  # never echoes a home path

    def test_the_highest_patch_version_of_uv_s_interpreters(self):
        self.install("cpython-3.10.9-macos-aarch64-none")
        best = self.install("cpython-3.10.16-macos-aarch64-none")
        self.install("cpython-3.10.2-macos-aarch64-none")
        self.assertEqual(payload.find_python310(None, str(self.home)), best)  # 16 > 9 numerically

    def test_other_versions_pre_releases_and_empty_directories_are_ignored(self):
        self.install("cpython-3.100.1-macos-aarch64-none")  # glob-matches cpython-3.10*, but is not 3.10
        self.install("cpython-3.10.20rc1-macos-aarch64-none")  # a pre-release
        self.install("cpython-3.10.30-macos-aarch64-none", binary=False)  # no bin/python3.10
        self.install("cpython-3.14.0a5-macos-aarch64-none")
        (self.uv / "cpython-3.10.40-macos-aarch64-none").mkdir()
        self.assertIsNone(payload.find_python310(None, str(self.home)))
        good = self.install("cpython-3.10.5-linux-x86_64-gnu")
        self.assertEqual(payload.find_python310(None, str(self.home)), good)

    def test_ties_on_the_patch_version_are_broken_by_name(self):
        self.install("cpython-3.10.16-macos-aarch64-none")
        last = self.install("cpython-3.10.16-macos-x86_64-none")
        self.assertEqual(payload.find_python310(None, str(self.home)), last)

    def test_no_search_without_an_absolute_home(self):
        # A relative home would resolve against the current directory, and the file found is
        # executed: run from the home's parent, where the relative name does find an interpreter.
        self.install("cpython-3.10.16-macos-aarch64-none")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.home.parent)
        self.assertTrue((Path(self.home.name) / ".local" / "share" / "uv" / "python").is_dir())
        for home in (self.home.name, f"./{self.home.name}", "", None):
            with self.subTest(home=home):
                self.assertIsNone(payload.find_python310(None, home))
        self.assertIsNone(payload.find_python310(None, str(self.home / "nobody")))


class FakeRunner:
    """Records each call and answers with the next scripted result (or raises it)."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def done(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


INTERPRETER = "/opt/example-python/bin/python3.10"  # a placeholder path; the runner is fake


class CheckPy310Tests(unittest.TestCase):
    """[H5] payload.check_py310(handler_path, interpreter, *, runner)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-check-")
        self.addCleanup(tmp.cleanup)
        self.handler = Path(tmp.name) / "bench_handler.py"
        self.handler.write_text("x = 1\n", encoding="utf-8")

    def test_the_documented_steps_with_an_empty_environment(self):
        runner = FakeRunner(done(stdout="(3, 10)\n"), done())
        self.assertIsNone(payload.check_py310(self.handler, INTERPRETER, runner=runner))
        (version_argv, version_kw), (compile_argv, compile_kw) = runner.calls
        self.assertEqual(version_argv, [INTERPRETER, "-I", "-S", "-c", "import sys; print(sys.version_info[:2])"])
        self.assertEqual(
            compile_argv,
            [INTERPRETER, "-I", "-S", "-c", "import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')",
             str(self.handler.resolve())],
        )
        for kwargs in (version_kw, compile_kw):
            self.assertEqual(kwargs["env"], {})
            self.assertEqual(kwargs["timeout"], 60)
            self.assertTrue(kwargs["capture_output"])

    def test_another_version_is_refused_before_the_compile(self):
        for printed, seen in (("(3, 12)\n", "Python 3.12"), ("(3, 9)", "Python 3.9"), ("", "no version"),
                              ("garbage", "no version")):
            with self.subTest(printed=printed):
                runner = FakeRunner(done(stdout=printed))
                with self.assertRaisesRegex(payload.PayloadError, rf"the version check: .*not CPython 3\.10 .*{seen}"):
                    payload.check_py310(self.handler, INTERPRETER, runner=runner)
                self.assertEqual(len(runner.calls), 1)

    def test_a_compile_failure_names_the_step_the_error_and_the_line_never_the_source(self):
        stderr = (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in <module>\n'
            f'  File "{self.handler}", line 3\n'
            "    except* SECRET_LOOKING_SOURCE_LINE:\n"
            "          ^\n"
            "SyntaxError: invalid syntax\n"
        )
        runner = FakeRunner(done(stdout="(3, 10)\n"), done(returncode=1, stderr=stderr))
        with self.assertRaises(payload.PayloadError) as cm:
            payload.check_py310(self.handler, INTERPRETER, runner=runner)
        message = str(cm.exception)
        self.assertEqual(
            message, "the 3.10 compile: bench_handler.py does not compile under CPython 3.10 (SyntaxError at line 3)"
        )
        self.assertNotIn("SECRET_LOOKING", message)
        self.assertNotIn(str(self.handler.parent), message)

    def test_a_failure_without_a_traceback_gives_the_exit_status(self):
        runner = FakeRunner(done(stdout="(3, 10)"), done(returncode=-9, stderr=""))
        with self.assertRaisesRegex(payload.PayloadError, r"the 3\.10 compile: .*\(exit status -9\)"):
            payload.check_py310(self.handler, INTERPRETER, runner=runner)

    def test_an_interpreter_that_fails_or_cannot_start(self):
        cases = (
            (FakeRunner(done(returncode=1)), r"the version check: the interpreter exited with status 1"),
            (FakeRunner(FileNotFoundError(2, "x")), r"the version check: the interpreter could not be started \(FileNotFoundError\)"),
            (FakeRunner(PermissionError(13, "x")), r"the version check: .*\(PermissionError\)"),
            (FakeRunner(subprocess.TimeoutExpired("x", 60)), r"the version check: no answer within 60 s"),
            (FakeRunner(done(stdout="(3, 10)"), subprocess.TimeoutExpired("x", 60)), r"the 3\.10 compile: no answer within 60 s"),
            (FakeRunner(done(stdout="(3, 10)"), OSError("x")), r"the 3\.10 compile: the interpreter could not be started"),
        )
        for runner, pattern in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(payload.PayloadError, pattern):
                payload.check_py310(self.handler, INTERPRETER, runner=runner)

    def test_bad_arguments_are_refused_before_anything_runs(self):
        runner = FakeRunner()
        for interpreter in ("python3.10", "bin/python3.10", "", None):
            with self.subTest(interpreter=interpreter), self.assertRaisesRegex(payload.PayloadError, "absolute path"):
                payload.check_py310(self.handler, interpreter, runner=runner)
        with self.assertRaisesRegex(payload.PayloadError, r"the handler file missing\.py is missing"):
            payload.check_py310(self.handler.parent / "missing.py", INTERPRETER, runner=runner)
        self.assertEqual(runner.calls, [])

    def test_bytes_output_is_read_too(self):
        runner = FakeRunner(done(stdout=b"(3, 10)\n"), done(returncode=1, stderr=b"IndentationError: unexpected indent\n"))
        with self.assertRaisesRegex(payload.PayloadError, r"\(IndentationError\)$"):
            payload.check_py310(self.handler, INTERPRETER, runner=runner)


@unittest.skipIf(PY310 is None, NO_PY310)
class CheckPy310RealInterpreterTests(unittest.TestCase):
    """[H5] check_py310 with the real CPython 3.10 and subprocess.run, as `plan` calls it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-real310-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, text):
        path = self.dir / "bench_handler.py"
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def test_the_real_handler_compiles_under_cpython_310(self):
        self.assertIsNone(payload.check_py310(HANDLER_PATH, PY310))

    def test_310_syntax_passes_and_newer_syntax_fails(self):
        self.assertIsNone(payload.check_py310(self.write("match 1:\n    case 1:\n        pass\n"), PY310))
        newer = {
            "except*": "try:\n    pass\nexcept* ValueError:\n    pass\n",  # 3.11
            "type statement": "type Alias = int\n",  # 3.12
            "generic class": "class Box[T]:\n    pass\n",  # 3.12
        }
        for what, text in newer.items():
            with self.subTest(syntax=what), self.assertRaisesRegex(payload.PayloadError, r"\(SyntaxError at line \d+\)"):
                payload.check_py310(self.write(text), PY310)

    def test_the_interpreter_running_these_tests_is_not_310(self):
        if sys.version_info[:2] == (3, 10):
            self.skipTest("the tests run under CPython 3.10 themselves")
        with self.assertRaisesRegex(payload.PayloadError, r"the version check: the interpreter is not CPython 3\.10"):
            payload.check_py310(HANDLER_PATH, sys.executable)


class Py311NamesTests(unittest.TestCase):
    """[H5] PY311_NAMES, the lint's deny-list, and py311_names_in, the lint itself."""

    def test_the_documented_minimum_is_listed(self):
        minimum = {
            "tomllib", "ExceptionGroup", "BaseExceptionGroup", "TaskGroup", "StrEnum", "typing.Self",
            "typing.LiteralString", "typing.Never", "typing.assert_never", "typing.reveal_type", "datetime.UTC",
            "hashlib.file_digest", "contextlib.chdir", "operator.call", "sys.exception", "asyncio.timeout", "except*",
        }
        self.assertLessEqual(minimum, set(payload.PY311_NAMES))
        self.assertEqual(len(set(payload.PY311_NAMES)), len(payload.PY311_NAMES))

    @unittest.skipIf(PY310 is None, NO_PY310)
    def test_no_listed_name_exists_in_cpython_310(self):
        # A name that 3.10 has would make the lint refuse valid handler code, so each entry is looked
        # up inside a real CPython 3.10: "module.attr" as that module's attribute, a bare name where
        # it lives in 3.11+ (None: the name is a module).
        bare_homes = {
            "tomllib": ("tomllib", None), "ExceptionGroup": ("builtins", "ExceptionGroup"),
            "BaseExceptionGroup": ("builtins", "BaseExceptionGroup"),
            "PythonFinalizationError": ("builtins", "PythonFinalizationError"),
            "add_note": ("builtins", "BaseException.add_note"), "TaskGroup": ("asyncio", "TaskGroup"),
            "StrEnum": ("enum", "StrEnum"),
        }
        lookups = []
        for name in payload.PY311_NAMES:
            if name == "except*":
                continue  # syntax: CheckPy310RealInterpreterTests compiles it under 3.10
            if "." in name:
                lookups.append([name, *name.rsplit(".", 1)])
            else:
                self.assertIn(name, bare_homes, "a new bare name needs its 3.11+ home in this test")
                lookups.append([name, *bare_homes[name]])
        probe = textwrap.dedent(
            """
            import importlib, json, sys
            present = []
            for name, module, attr in json.loads(sys.argv[1]):
                try:
                    obj = importlib.import_module(module)
                except ImportError:
                    continue
                for part in attr.split(".") if attr else ():
                    obj = getattr(obj, part, None)
                if obj is not None:
                    present.append(name)
            print(json.dumps(present))
            """
        )
        res = subprocess.run([PY310, "-I", "-S", "-c", probe, json.dumps(lookups)], env={}, capture_output=True,
                             text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(json.loads(res.stdout), [])

    def test_every_dotted_name_exists_in_this_newer_interpreter(self):
        # Spot checks against the running interpreter (3.11+): each dotted name exists here, so the
        # list names real library attributes, not typos.
        import importlib

        for name in payload.PY311_NAMES:
            if "." not in name or name.startswith("wsgiref.") or name.startswith("sys.monitoring"):
                continue
            module, attr = name.rsplit(".", 1)
            if sys.version_info < (3, 13) and name in ("warnings.deprecated", "copy.replace", "typing.ReadOnly",
                                                        "typing.TypeIs", "typing.NoDefault"):
                continue
            with self.subTest(name=name):
                self.assertTrue(hasattr(importlib.import_module(module), attr), name)

    def test_each_way_of_naming_is_found(self):
        cases = {
            "import tomllib\n": ["tomllib"],
            "x = tomllib.loads('')\n": ["tomllib"],
            "from typing import Self\n": ["typing.Self"],
            "import typing\nx: typing.Never\n": ["typing.Never"],
            "import typing as t\nt.assert_never(1)\n": ["typing.assert_never"],
            "from datetime import UTC as Z\n": ["datetime.UTC"],
            "import datetime as dt\nnow = dt.UTC\n": ["datetime.UTC"],
            "import asyncio\nasync def f():\n    async with asyncio.TaskGroup() as g:\n        pass\n": ["TaskGroup"],
            "import asyncio\nasyncio.timeout(1)\n": ["asyncio.timeout"],
            "from enum import StrEnum\n": ["StrEnum"],
            "raise ExceptionGroup('x', [ValueError()])\n": ["ExceptionGroup"],
            "try:\n    pass\nexcept* ValueError:\n    pass\n": ["except*"],
            "import sys\ne = sys.exception()\n": ["sys.exception"],
            "def f(e):\n    e.add_note('x')\n": ["add_note"],
            "import wsgiref.types\n": ["wsgiref.types"],
            "from wsgiref.types import WSGIApplication\n": ["wsgiref.types"],
            "import os\nos.path.isjunction('/')\n": ["os.path.isjunction"],
            "from os import path\npath.splitroot('/')\n": ["os.path.splitroot"],
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(payload.py311_names_in(source), expected)

    def test_python_310_code_names_none(self):
        clean = textwrap.dedent(
            """
            import datetime, sys, typing
            from datetime import datetime as dt_class, timezone
            from typing import Optional
            # tomllib and typing.Self in a comment do not count
            note = "tomllib, ExceptionGroup and except* in a string do not count"
            now = datetime.datetime.now(timezone.utc)
            later = dt_class.now(datetime.timezone.utc)
            def f(x: Optional[int]) -> typing.Any:
                try:
                    return sys.exc_info()
                except ValueError:
                    return None
            match 1:
                case 1:
                    pass
            """
        )
        self.assertEqual(payload.py311_names_in(clean), [])
        self.assertEqual(payload.py311_names_in(clean.encode("utf-8")), [])

    def test_several_names_come_back_sorted(self):
        source = "import tomllib\nfrom typing import Self, Never\nimport hashlib\nhashlib.file_digest\n"
        self.assertEqual(payload.py311_names_in(source), ["hashlib.file_digest", "tomllib", "typing.Never", "typing.Self"])

    def test_a_syntax_error_propagates(self):
        with self.assertRaises(SyntaxError):
            payload.py311_names_in("def broken(:\n")


if __name__ == "__main__":
    unittest.main()

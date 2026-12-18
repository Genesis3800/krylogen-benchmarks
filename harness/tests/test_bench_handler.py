"""Tests for handler/bench_handler.py (output schema s2zb.job.v2, ARCHITECTURE.md "Handler").

Three layers:
- unit tests of the /proc parsers, the residency scan, the GPU identity helpers and the identity
  re-read at pickup (HD2), over fake /proc trees and injected clocks;
- in-process tests of BenchProcess.handle with fake torch/generator/safety objects;
- end-to-end runs in a subprocess launched exactly through payload.DECODER, with an app root
  of stub modules (tests/fixtures/handler/app) standing in for the production image's /app.
  The stubs append their name to $S2ZB_STUB_IMPORT_LOG when imported, so a test can prove which
  heavy modules a process reached; their switches reach the paths a GPU or the SDK would
  ($S2ZB_STUB_FAIL: a failed import, or a CUDA fault or OOM inside generate; $S2ZB_STUB_SERVE:
  jobs before start-up has finished, or a process so broken that only the bare handler_bug shape
  is left). Every end-to-end test runs twice [H5]: with sys.executable and
  with CPython 3.10 (payload.find_python310), the schnell image's interpreter; the second run
  skips, naming the reason, on a machine without one.
Static tests pin the handler to ARCHITECTURE.md and lint it for 3.11+ standard-library names [H5].
Nothing here needs a GPU, runpod or torch, and nothing touches the network.
"""

import ast
import base64
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from s2zbench import constants, payload

ROOT = Path(__file__).resolve().parents[1]
HANDLER_PATH = ROOT / "handler" / "bench_handler.py"
FIXTURE_APP = Path(__file__).resolve().parent / "fixtures" / "handler" / "app"
ARCHITECTURE = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")

TOP_KEYS = {"schema", "kind", "proc", "startup", "job", "failure"}
PROC_KEYS = {
    "proc_uuid", "pid", "boot_id", "worker_id", "proc_start_wall", "proc_start_boot_s",
    "pid1_start_boot_s", "pid1_cmdline", "euid", "cap_eff", "fs_root", "fs_weights",
    "gpu_name", "gpu_uuid_hash", "gpu_total_mem_gib", "python", "torch", "cuda", "runpod_sdk",
    "diffusers", "model_id", "model_kind", "output_size", "handler_sha256",
    "start_clock",  # v0.5 [HD2]
}
JOB_KEYS = {
    "jobs_served_before", "job_seq", "pickup_wall", "process_age_s", "since_prev_job_end_s",
    "prompt_idx", "seed", "generate_s", "classify_s", "encode_s", "first_inference",
    "peak_reserved_gib", "png_sha256", "png_bytes", "verdict", "score", "end_wall",
    "pickup_identity",  # v0.5 [HD2]
}
# v0.5 [HD1]: the seventh top-level key, on cuda_fault and cuda_oom outputs only.
REFRESH_WORKER_TYPES = {"cuda_fault", "cuda_oom"}
# v0.5 [HD2]: the blocks inside proc.start_clock and job.pickup_identity, and the mismatch names
# in the order ARCHITECTURE lists the checks.
START_CLOCK_KEYS = ("wall", "boot_s", "uptime_s")
PICKUP_IDENTITY_KEYS = ("pid", "boot_id", "proc_start_boot_s", "boot_s", "uptime_s", "wall", "mismatch")
MISMATCH_NAMES = ("pid", "boot_id", "proc_start", "boot_clock", "uptime")
# ARCHITECTURE "payload.py" [H5]: payload.PY311_NAMES holds at least these. The lint below denies
# them as well as payload's list, so a shorter list there can never weaken the handler's test.
PY311_DOCUMENTED = (
    "tomllib", "ExceptionGroup", "BaseExceptionGroup", "TaskGroup", "StrEnum", "typing.Self",
    "typing.LiteralString", "typing.Never", "typing.assert_never", "typing.reveal_type", "datetime.UTC",
    "hashlib.file_digest", "contextlib.chdir", "operator.call", "sys.exception", "asyncio.timeout", "except*",
)
FAILURE_KEYS = {
    "type", "stage", "exc_type", "message", "proc_uuid", "jobs_served_before", "pickup_wall",
    "end_wall", "worker_id",
}
PHASES = [
    "safety_check", "process_identity", "residency_scan", "import_runpod", "import_torch",
    "cuda_init", "gpu_identity", "model_load", "classifier_load", "ready",
]
REFUSAL_PHASES = ["safety_check", "import_runpod"]
NOOP_NULL_FIELDS = (
    "prompt_idx", "seed", "generate_s", "classify_s", "encode_s", "first_inference",
    "peak_reserved_gib", "png_sha256", "png_bytes", "verdict", "score",
)
STUB_GPU_UUID = "0f0e0d0c-0b0a-0908-0706-050403020100"  # tests/fixtures/handler/app/torch
HAS_PROC = os.path.exists("/proc/self/stat")
DUMMY = "dummy-value-for-test-7q"  # stands in for a secret; must never be printed or returned
SECRET_NAME = "RUNPOD" + "_SECRET_" + "EXAMPLE"  # in pieces: the identifier scan flags the literal


def load_handler(name="s2zb_bench_handler_under_test"):
    """Load the handler file as an ordinary module (its __name__ is not __main__, so it does
    not start); the handler/ directory is deliberately not a package."""
    spec = importlib.util.spec_from_file_location(name, HANDLER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = load_handler()


def stat_line(pid, comm, starttime):
    """A /proc/<pid>/stat line; after the comm field, index 19 is field 22 (starttime)."""
    after = ["S", "1", str(pid), str(pid), "0", "-1", "4194560", "1200", "0", "3", "0",
             "17", "5", "0", "0", "20", "0", "8", "0", str(starttime), "123456789", "4321"]
    return f"{pid} ({comm}) " + " ".join(after + ["0"] * 30) + "\n"


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


BOOT_A = "11111111-2222-3333-4444-555555555555"
BOOT_B = "99999999-8888-7777-6666-555555555555"


def proc_tree(root, *, starttime=50_000, boot_id=BOOT_A, uptime="600.42 1234.00\n"):
    """A minimal fake /proc for the identity readings: self/stat (the process started at starttime
    clock ticks), the boot id and /proc/uptime. None leaves that file out."""
    root = Path(root)
    if starttime is not None:
        write(root / "self" / "stat", stat_line(77, "python3", starttime))
    if boot_id is not None:
        write(root / "sys" / "kernel" / "random" / "boot_id", boot_id + "\n")
    if uptime is not None:
        write(root / "uptime", uptime)
    return str(root)


def interpreter_version(python):
    """'3.10.16' for a CPython 3.10.16 interpreter: what proc.python says when it runs the handler."""
    res = subprocess.run([python, "-I", "-S", "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"],
                         env={}, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise AssertionError(f"{python} could not report its version: {res.stderr.strip()[-300:]}")
    return res.stdout.strip()


def py311_lint(source, names):
    """The deny-listed names that source uses, sorted [H5]. Names come from the syntax tree, so
    comments and strings do not count, except a literal attribute name given to getattr or
    hasattr. A bare name ("tomllib", "TaskGroup") counts wherever it is used: as a name, an
    attribute, or a part of an imported module path. "module.attr" counts when it is imported
    (import module.attr, from module import attr) or read through any alias of module (import
    module as m; m.attr). "except*" is the exception-group syntax (a SyntaxError before 3.11)."""
    tree = ast.parse(source)
    bare = {name for name in names if "." not in name and name != "except*"}
    dotted = {name for name in names if "." in name}
    aliases = {}  # local name -> the dotted path it was imported as
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.split(".")[0]
                aliases[alias.asname or head] = alias.name if alias.asname else head
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def path_hits(path):
        parts = path.split(".")
        prefixes = {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
        return (prefixes & dotted) | (set(parts) & bare)

    def attribute_path(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        return ".".join([aliases.get(node.id, node.id), *reversed(parts)])

    hits = set()
    try_star = getattr(ast, "TryStar", None)  # 3.11+ parses except* into this node
    for node in ast.walk(tree):
        if try_star is not None and isinstance(node, try_star):
            hits.add("except*")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                hits |= path_hits(alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                hits |= path_hits(f"{node.module}.{alias.name}" if node.module else alias.name)
        elif isinstance(node, ast.Attribute):
            hits |= ({node.attr} & bare) | path_hits(attribute_path(node) or "")
        elif isinstance(node, ast.Name):
            hits |= path_hits(aliases.get(node.id, node.id))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("getattr", "hasattr")
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            target = attribute_path(node.args[0])
            hits |= ({node.args[1].value} & bare) | (path_hits(f"{target}.{node.args[1].value}") if target else set())
    return sorted(hits)


class TempDirCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-handler-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)


# --------------------------------------------------------------------------- /proc parsing


class ProcStatParsingTests(TempDirCase):
    def test_plain_comm(self):
        self.assertEqual(H.parse_starttime_ticks(stat_line(42, "python3", 987654)), 987654)

    def test_comm_with_spaces_and_parentheses(self):
        for comm in ("my (weird) proc", "a) 99 99 (b", "x)", "((", ") ) )"):
            with self.subTest(comm=comm):
                line = stat_line(4321, comm, 123456)
                self.assertEqual(H.parse_starttime_ticks(line), 123456)
                self.assertEqual(H.stat_fields_after_comm(line)[0], "S")  # field 3, state

    def test_field_22_is_index_19(self):
        fields = H.stat_fields_after_comm(stat_line(7, "p", 555))
        self.assertEqual(fields[22 - 3], "555")
        self.assertEqual(fields[19], "555")

    def test_proc_start_boot_s_from_a_proc_tree(self):
        write(self.tmp / "self" / "stat", stat_line(10, "python3 -u", 123456))
        write(self.tmp / "1" / "stat", stat_line(1, "bash", 120000))
        self.assertAlmostEqual(H.proc_start_boot_s("self", str(self.tmp), clk_tck=100), 1234.56)
        self.assertAlmostEqual(H.proc_start_boot_s("1", str(self.tmp), clk_tck=100), 1200.0)

    def test_proc_start_boot_s_is_none_when_missing_or_garbled(self):
        self.assertIsNone(H.proc_start_boot_s("self", str(self.tmp / "nope")))
        write(self.tmp / "self" / "stat", "garbage without a closing paren")
        self.assertIsNone(H.proc_start_boot_s("self", str(self.tmp), clk_tck=100))
        write(self.tmp / "self" / "stat", "1 (short) S 1 2\n")
        self.assertIsNone(H.proc_start_boot_s("self", str(self.tmp), clk_tck=100))

    def test_boot_to_wall(self):
        # The process started 30 s (boot clock) before a reading taken at wall 1000.
        self.assertAlmostEqual(H.boot_to_wall(70.0, now_wall=1000.0, now_boot=100.0), 970.0)


class ProcOtherParsingTests(TempDirCase):
    STATUS = "Name:\tpython3\nUmask:\t0022\nCapInh:\t0000000000000000\nCapPrm:\t00000000a80425fb\nCapEff:\t00000000a80425fb\nCapBnd:\t00000000a80425fb\n"

    def test_cap_eff(self):
        self.assertEqual(H.parse_cap_eff(self.STATUS), "00000000a80425fb")
        self.assertIsNone(H.parse_cap_eff("Name:\tx\n"))
        self.assertIsNone(H.parse_cap_eff("CapEff:\tzzzz\n"))
        self.assertIsNone(H.parse_cap_eff(None))

    def test_has_capability(self):
        self.assertTrue(H.has_capability("00000000a80425fb", H.CAP_DAC_OVERRIDE))  # docker default
        self.assertFalse(H.has_capability("00000000a80425f9", H.CAP_DAC_OVERRIDE))
        self.assertFalse(H.has_capability("0000000000000000", H.CAP_DAC_OVERRIDE))
        self.assertIsNone(H.has_capability(None, H.CAP_DAC_OVERRIDE))

    def test_cmdline_keeps_the_first_arguments_clipped(self):
        raw = b"/bin/bash\0/opt/nvidia/nvidia_entrypoint.sh\0python3\0-u\0-c\0" + b"X" * 500 + b"\0"
        self.assertEqual(H.parse_cmdline(raw), ["/bin/bash", "/opt/nvidia/nvidia_entrypoint.sh", "python3", "-u"])
        clipped = H.parse_cmdline(b"python3\0-c\0" + b"Y" * 500 + b"\0")
        self.assertEqual(clipped[:2], ["python3", "-c"])
        self.assertEqual(len(clipped[2]), H.CMDLINE_MAX_CHARS)
        self.assertEqual(H.parse_cmdline(b"a\0\0b\0"), ["a", "", "b"])
        self.assertIsNone(H.parse_cmdline(b""))
        self.assertIsNone(H.parse_cmdline(None))

    def test_mounts_unescape_and_lookup(self):
        text = (
            "overlay / overlay rw,relatime,lowerdir=/x 0 0\n"
            "proc /proc proc rw 0 0\n"
            "/dev/sda1 /opt/models ext4 ro 0 0\n"
            "stargz /opt/models fuse.stargz ro 0 0\n"
            "tmpfs /mnt/with\\040space tmpfs rw 0 0\n"
            "short line\n"
        )
        mounts = H.parse_mounts(text)
        self.assertIn(("/mnt/with space", "tmpfs"), mounts)
        self.assertEqual(H.fs_type_of("/", mounts), "overlay")
        self.assertEqual(H.fs_type_of("/opt/models/qwen", mounts), "fuse.stargz")  # later mount wins
        self.assertEqual(H.fs_type_of("/opt/modelsx/qwen", mounts), "overlay")  # no prefix confusion
        self.assertEqual(H.fs_type_of("/mnt/with space/a", mounts), "tmpfs")
        self.assertIsNone(H.fs_type_of("/", []))
        self.assertIsNone(H.fs_type_of(None, mounts))

    def test_mount_lookup_follows_symlinks(self):
        real = os.path.realpath(self.tmp)
        mounts = [("/", "root"), (real, "tmpfs")]
        self.assertEqual(H.fs_type_of(str(self.tmp / "weights"), mounts), "tmpfs")

    def test_process_identity_from_a_fake_proc_tree(self):
        proc_root = self.tmp / "proc"
        write(proc_root / "self" / "stat", stat_line(77, "python3", 50_000))
        write(proc_root / "1" / "stat", stat_line(1, "bash", 49_900))
        write(proc_root / "1" / "cmdline", b"/bin/bash\0/opt/nvidia/nvidia_entrypoint.sh\0python3\0-u\0-c\0T=1\0")
        write(proc_root / "self" / "status", self.STATUS)
        write(proc_root / "mounts", "overlay / overlay rw 0 0\nstargz /opt/models fuse.stargz ro 0 0\n")
        write(proc_root / "sys" / "kernel" / "random" / "boot_id", "11111111-2222-3333-4444-555555555555\n")
        env = {"RUNPOD_POD_ID": "pod-aaaa", "MODEL_ID": "stub/model-x", "MODEL_DIR": "/opt/models/qwen"}
        proc = H.process_identity(env, "u" * 32, proc_root=str(proc_root), now_pair=lambda: (10_000.0, 600.0), clk_tck=100)
        self.assertEqual(set(proc), PROC_KEYS)
        self.assertEqual(tuple(proc), H.PROC_KEYS)  # schema order, start_clock last
        self.assertEqual(proc["proc_uuid"], "u" * 32)
        self.assertEqual(proc["pid"], os.getpid())
        self.assertEqual(proc["worker_id"], "pod-aaaa")
        self.assertEqual(proc["boot_id"], "11111111-2222-3333-4444-555555555555")
        self.assertAlmostEqual(proc["proc_start_boot_s"], 500.0)
        self.assertAlmostEqual(proc["proc_start_wall"], 10_000.0 - (600.0 - 500.0))
        self.assertAlmostEqual(proc["pid1_start_boot_s"], 499.0)
        self.assertEqual(proc["pid1_cmdline"], ["/bin/bash", "/opt/nvidia/nvidia_entrypoint.sh", "python3", "-u"])
        self.assertEqual(proc["cap_eff"], "00000000a80425fb")
        self.assertEqual(proc["fs_root"], "overlay")
        self.assertEqual(proc["fs_weights"], "fuse.stargz")
        self.assertEqual(proc["euid"], os.geteuid())
        self.assertEqual(proc["model_id"], "stub/model-x")
        self.assertEqual(proc["python"], "%d.%d.%d" % sys.version_info[:3])

    def test_process_identity_without_proc_is_null_not_an_error(self):
        proc = H.process_identity({}, "u" * 32, proc_root=str(self.tmp / "absent"), now_pair=lambda: (1.0, None))
        for key in ("boot_id", "proc_start_wall", "proc_start_boot_s", "pid1_start_boot_s",
                    "pid1_cmdline", "cap_eff", "fs_root", "fs_weights", "worker_id"):
            self.assertIsNone(proc[key], key)


# --------------------------------------------------------------------------- residency


class ResidencyValidityTests(unittest.TestCase):
    def test_owner_matches(self):
        self.assertEqual(H.residency_validity(0, [0], {0}, None), (True, None))

    def test_foreign_owner_without_dac_override(self):
        valid, reason = H.residency_validity(1000, [0], {0}, "00000000a80425f9")
        self.assertFalse(valid)
        self.assertIn("CAP_DAC_OVERRIDE", reason)

    def test_foreign_owner_with_dac_override(self):
        self.assertEqual(H.residency_validity(1000, [0], {0}, "00000000a80425fb"), (True, None))

    def test_foreign_owner_and_unknown_caps(self):
        valid, reason = H.residency_validity(1000, [0], {0}, None)
        self.assertFalse(valid)
        self.assertIn("unknown", reason)

    def test_unmapped_owner_in_a_user_namespace(self):
        valid, reason = H.residency_validity(0, [65534], {65534}, "000001ffffffffff")
        self.assertFalse(valid)
        self.assertIn("overflow", reason)


class ResidencyScanTests(TempDirCase):
    def make_v3_layout(self):
        model_dir = self.tmp / "models" / "qwen"
        shard = write(model_dir / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors", b"\1" * 8192)
        write(model_dir / "text_encoder" / "model.safetensors", b"\2" * 4096)
        write(model_dir / "transformer" / "config.json", "{}")
        os.symlink(shard, model_dir / "alias.safetensors")  # same inode: counted once
        clf_dir = self.tmp / "models" / "classifier"
        write(clf_dir / "model.safetensors", b"\3" * 2048)
        write(clf_dir / "config.json", "{}")
        return {"MODEL_DIR": str(model_dir), "SAFETY_MODEL_DIR": str(clf_dir)}

    @staticmethod
    def half_probe():
        return (lambda path: (os.path.getsize(path) // 2, os.path.getsize(path))), None

    def test_counts_dedupes_and_splits_classifier(self):
        env = self.make_v3_layout()
        res = H.residency_scan(env, os.geteuid(), None, probe_loader=self.half_probe, proc_root=str(self.tmp / "noproc"))
        self.assertEqual(res["files"], 2)
        self.assertEqual(res["bytes"], 8192 + 4096)
        self.assertEqual(res["resident_bytes"], (8192 + 4096) // 2)
        self.assertEqual(res["fraction"], 0.5)
        self.assertEqual(res["classifier_fraction"], 0.5)
        self.assertEqual(res["owner_uids"], [os.geteuid()])
        self.assertEqual(res["errors"], 0)
        self.assertEqual((res["valid"], res["reason"]), (True, None))

    def test_schnell_layout_uses_hf_cache_snapshots(self):
        snap = self.tmp / "hub" / H.SCHNELL_REPO_DIR / "snapshots" / ("0" * 40)
        write(snap / "transformer" / "diffusion_pytorch_model-00001-of-00003.safetensors", b"\1" * 1000)
        write(snap / "vae" / "diffusion_pytorch_model.safetensors", b"\2" * 500)
        res = H.residency_scan({"HF_CACHE_ROOT": str(self.tmp / "hub")}, os.geteuid(), None, probe_loader=self.half_probe)
        self.assertEqual((res["files"], res["bytes"]), (2, 1500))
        self.assertIsNone(res["classifier_fraction"])
        self.assertEqual(H.weights_dir({"HF_CACHE_ROOT": "/opt/hf/hub"}), "/opt/hf/hub")
        self.assertEqual(H.weights_dir({}), "/opt/hf/hub")
        self.assertEqual(H.weights_dir({"MODEL_DIR": "/opt/models/krea"}), "/opt/models/krea")

    def test_no_weight_files(self):
        res = H.residency_scan({"MODEL_DIR": str(self.tmp / "empty")}, 0, None, probe_loader=self.half_probe)
        self.assertEqual((res["files"], res["bytes"], res["valid"]), (0, 0, False))
        self.assertEqual(res["reason"], "no weight files found")

    def test_platform_without_mincore_is_skipped_cleanly(self):
        env = self.make_v3_layout()
        res = H.residency_scan(env, os.geteuid(), None, probe_loader=lambda: (None, "mincore unavailable on this platform"))
        self.assertEqual(res["files"], 2)
        self.assertIsNone(res["resident_bytes"])
        self.assertIsNone(res["fraction"])
        self.assertFalse(res["valid"])
        self.assertEqual(res["reason"], "mincore unavailable on this platform")

    def test_probe_errors_make_the_result_invalid(self):
        env = self.make_v3_layout()

        def flaky():
            def probe(path):
                if "text_encoder" in path:
                    raise OSError(13, "denied")
                return os.path.getsize(path), os.path.getsize(path)
            return probe, None

        res = H.residency_scan(env, os.geteuid(), None, probe_loader=flaky)
        self.assertEqual(res["errors"], 1)
        self.assertFalse(res["valid"])
        self.assertIn("could not be checked", res["reason"])

    def test_safe_scan_never_raises(self):
        broken = {"MODEL_DIR": 12345}  # not a path: os.walk raises TypeError
        res = H.safe_residency_scan(broken, 0, None)
        self.assertFalse(res["valid"])
        self.assertIn("scan failed", res["reason"])

    def test_real_mincore_probe_reads_nothing_and_stays_in_range(self):
        probe, reason = H.load_resident_probe()
        if probe is None:
            self.skipTest(reason)
        path = write(self.tmp / "blob.safetensors", os.urandom(256 * 1024))
        resident, size = probe(str(path))
        self.assertEqual(size, 256 * 1024)
        self.assertGreaterEqual(resident, 0)
        self.assertLessEqual(resident, size)
        self.assertEqual(probe(str(write(self.tmp / "empty.safetensors", b""))), (0, 0))


# --------------------------------------------------------------------------- GPU identity


class GpuIdentityTests(unittest.TestCase):
    def test_hash_is_salted_and_spelling_independent(self):
        expected = hashlib.sha256(b"salt-1:" + STUB_GPU_UUID.encode()).hexdigest()[:16]
        self.assertEqual(H.gpu_uuid_hash("salt-1", STUB_GPU_UUID), expected)
        self.assertEqual(H.gpu_uuid_hash("salt-1", "GPU-" + STUB_GPU_UUID.upper()), expected)
        self.assertNotEqual(H.gpu_uuid_hash("salt-2", STUB_GPU_UUID), expected)
        self.assertEqual(len(expected), 16)
        self.assertIsNone(H.gpu_uuid_hash("salt-1", None))
        self.assertIsNone(H.gpu_uuid_hash("salt-1", "  "))

    def fake_torch(self, uuid_value):
        class Props:
            name = "Fake GPU"
            total_memory = 48 * 2**30

        if uuid_value is not None:
            Props.uuid = uuid_value

        class Cuda:
            def get_device_properties(self, device):
                return Props()

            def get_device_name(self, device):
                return "Fake GPU"

        class Torch:
            cuda = Cuda()

        return Torch()

    def test_uses_torch_uuid_without_calling_nvidia_smi(self):
        def no_smi(*args, **kwargs):
            raise AssertionError("nvidia-smi must not run when torch has the uuid")

        info = H.gpu_identity(self.fake_torch(STUB_GPU_UUID), "salt-1", run=no_smi)
        self.assertEqual(info, {"gpu_name": "Fake GPU", "gpu_uuid_hash": H.gpu_uuid_hash("salt-1", STUB_GPU_UUID),
                                "gpu_total_mem_gib": 48.0})

    def test_falls_back_to_nvidia_smi(self):
        calls = []

        def smi(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="GPU-" + STUB_GPU_UUID + "\n", stderr="")

        info = H.gpu_identity(self.fake_torch(None), "salt-1", run=smi)
        self.assertEqual(calls, [["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]])
        self.assertEqual(info["gpu_uuid_hash"], H.gpu_uuid_hash("salt-1", STUB_GPU_UUID))

    def test_no_uuid_anywhere_gives_null(self):
        def missing(cmd, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        failing = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 9, stdout="", stderr="no")  # noqa: E731
        self.assertIsNone(H.gpu_identity(self.fake_torch(None), "s", run=missing)["gpu_uuid_hash"])
        self.assertIsNone(H.gpu_identity(self.fake_torch(None), "s", run=failing)["gpu_uuid_hash"])

    def test_torch_without_cuda_never_raises(self):
        def missing(cmd, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        info = H.gpu_identity(object(), "s", run=missing)
        self.assertEqual(info, {"gpu_name": None, "gpu_uuid_hash": None, "gpu_total_mem_gib": None})


# --------------------------------------------------------------------------- handle(), in process


class FakeOOM(RuntimeError):
    pass


class FakeCuda:
    OutOfMemoryError = FakeOOM

    def __init__(self, events):
        self.events = events

    def synchronize(self):
        self.events.append("synchronize")

    def reset_peak_memory_stats(self):
        self.events.append("reset_peak")

    def max_memory_reserved(self):
        self.events.append("max_memory_reserved")
        return int(3.25 * 2**30)


class FakeTorch:
    def __init__(self, events):
        self.cuda = FakeCuda(events)


class FakeImage:
    def __init__(self, events):
        self.events = events

    def save(self, fp, format=None):
        self.events.append("save")
        fp.write(b"fake-png:" + format.encode())


class FakeGenerator:
    MODEL_ID = "stub/model-x"
    OUTPUT_SIZE = (8, 8)

    def __init__(self, events, fail=None):
        self.events, self.fail, self.calls = events, fail, 0

    def generate(self, prompt, seed):
        self.events.append("generate")
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return FakeImage(self.events)


class FakeSafety:
    def __init__(self, events, score=0.25, fail=None):
        self.events, self.score, self.fail = events, score, fail

    def classify(self, image):
        self.events.append("classify")
        if self.fail is not None:
            raise self.fail
        return {"verdict": "passed", "model": "m", "score": self.score}


def gen_job(seq, prompt_idx=0, seed=1000):
    return {"id": f"job-{seq}", "input": {"kind": "generate", "prompt": "a lighthouse at dusk",
                                          "prompt_idx": prompt_idx, "seed": seed, "run_id": "run-x", "job_seq": seq}}


def noop_job(seq):
    return {"id": f"job-{seq}", "input": {"kind": "noop", "run_id": "run-x", "job_seq": seq}}


class HandleTests(TempDirCase):
    def make(self, generator=None, safety=None, standing_failure=None, model_kind="text", environ=None,
             proc_root=None, now_pair=None):
        """A process as start_normally builds it, minus process_identity: its proc carries this
        test process's pid (the pickup re-read compares it) and no start_clock. The pickup re-read
        finds no /proc unless proc_root is given, so outputs are the same on Linux and macOS."""
        self.events = []
        self.scheduled = []
        proc = H.empty_proc()
        proc.update(proc_uuid="u" * 32, pid=os.getpid(), worker_id="wk-test-0001",
                    proc_start_wall=time.time() - 10.0, model_kind=model_kind)
        self.generator = generator or FakeGenerator(self.events)
        startup = {"t0": {"wall": 1.0, "mono": 1.0, "boot": 1.0}, "phases": [], "residency": {}}
        return H.BenchProcess(proc, startup, FakeTorch(self.events), self.generator, safety or FakeSafety(self.events),
                              standing_failure, exit_scheduler=lambda code, delay: self.scheduled.append((code, delay)),
                              environ={} if environ is None else environ,
                              proc_root=proc_root or str(self.tmp / "no-proc"), now_pair=now_pair)

    def assert_refresh_worker(self, out):
        """HD1: a cuda_fault or cuda_oom output ends with "refresh_worker": true, a seventh
        top-level key after failure; the six schema keys keep their order before it."""
        self.assertIn(out["failure"]["type"], REFRESH_WORKER_TYPES)
        self.assertEqual(tuple(out), H.TOP_KEYS + ("refresh_worker",))
        self.assertIs(out["refresh_worker"], True)
        json.dumps(out, allow_nan=False)  # the SDK must be able to post it

    def assert_no_refresh_worker(self, out):
        self.assertEqual(tuple(out), H.TOP_KEYS)
        self.assertNotIn("refresh_worker", out)

    def test_generate_follows_production_call_order(self):
        process = self.make()
        out = process.handle(gen_job(0))
        self.assertIsNone(out["failure"])
        self.assertEqual(self.events, ["reset_peak", "generate", "synchronize", "classify", "save", "max_memory_reserved"])
        job = out["job"]
        self.assertEqual(job["png_sha256"], hashlib.sha256(b"fake-png:PNG").hexdigest())
        self.assertEqual(job["png_bytes"], len(b"fake-png:PNG"))
        self.assertEqual(job["peak_reserved_gib"], 3.25)
        self.assertEqual((job["verdict"], job["score"]), ("passed", 0.25))
        self.assertTrue(job["first_inference"])
        self.assertGreater(job["process_age_s"], 9.0)
        for key in ("generate_s", "classify_s", "encode_s"):
            self.assertGreaterEqual(job[key], 0.0)

    def test_schema_counters_and_startup_only_on_first_job(self):
        process = self.make()
        outs = [process.handle(gen_job(0)), process.handle(gen_job(1, 1, 1001)), process.handle(noop_job(2))]
        for out in outs:
            self.assertEqual(set(out), TOP_KEYS)
            self.assertNotIn("error", out)
            self.assertEqual(set(out["proc"]), PROC_KEYS)
            self.assertEqual(set(out["job"]), JOB_KEYS)
            self.assertEqual(out["schema"], "s2zb.job.v2")
            self.assertIsNone(out["failure"])
        self.assertEqual([o["job"]["jobs_served_before"] for o in outs], [0, 1, 2])
        self.assertEqual([o["job"]["job_seq"] for o in outs], [0, 1, 2])
        self.assertEqual([o["kind"] for o in outs], ["generate", "generate", "noop"])
        self.assertIsNotNone(outs[0]["startup"])
        self.assertEqual([o["startup"] for o in outs[1:]], [None, None])
        self.assertIsNone(outs[0]["job"]["since_prev_job_end_s"])
        for prev, out in zip(outs, outs[1:]):
            self.assertGreaterEqual(out["job"]["since_prev_job_end_s"], 0.0)
            self.assertLessEqual(prev["job"]["end_wall"], out["job"]["pickup_wall"] + 1e-6)
        self.assertEqual([o["job"]["first_inference"] for o in outs], [True, False, None])
        self.assertEqual((outs[1]["job"]["prompt_idx"], outs[1]["job"]["seed"]), (1, 1001))
        for key in NOOP_NULL_FIELDS:
            self.assertIsNone(outs[2]["job"][key], key)
        self.assertEqual(process.jobs_served, 3)

    def test_failures_carry_who_and_when(self):
        """The fields a consumer needs when the platform keeps only the failure."""
        process = self.make()
        process.handle(noop_job(0))
        out = process.handle({"input": {"kind": "generate", "job_seq": 1}})
        failure = out["failure"]
        self.assertEqual(set(failure), FAILURE_KEYS)
        self.assertEqual((failure["type"], failure["stage"], failure["exc_type"]), ("bad_input", "input", None))
        self.assertEqual(failure["proc_uuid"], "u" * 32)
        self.assertEqual(failure["worker_id"], "wk-test-0001")
        self.assertEqual(failure["jobs_served_before"], 1)
        self.assertEqual(failure["pickup_wall"], out["job"]["pickup_wall"])
        self.assertEqual(failure["end_wall"], out["job"]["end_wall"])
        self.assertLessEqual(failure["pickup_wall"], failure["end_wall"])
        self.assertNotIn("error", out)

    def test_bad_input_is_returned_never_raised(self):
        process = self.make()
        bad = [None, [], {}, {"input": 5}, {"input": {"kind": "draw", "job_seq": 0}},
               {"input": {"kind": "generate", "job_seq": 0}},
               {"input": {"kind": "generate", "prompt": "p", "prompt_idx": 0, "seed": -1, "job_seq": 0}},
               {"input": {"kind": "generate", "prompt": "p", "prompt_idx": 0, "seed": True, "job_seq": 0}},
               {"input": {"kind": "noop", "job_seq": "3"}}]
        for i, job in enumerate(bad):
            with self.subTest(job=job):
                out = process.handle(job)
                self.assertEqual(out["failure"]["type"], "bad_input")
                self.assertEqual(out["failure"]["jobs_served_before"], i)
                self.assertEqual(out["failure"]["proc_uuid"], "u" * 32)
                self.assertEqual(set(out), TOP_KEYS)
        self.assertEqual(self.generator.calls, 0)
        self.assertEqual(self.scheduled, [])

    def test_cuda_fault_schedules_exit_and_later_jobs_fail_fast(self):
        failing = FakeGenerator([], fail=RuntimeError("CUDA error: an illegal memory access was encountered"))
        process = self.make(generator=failing)
        out = process.handle(gen_job(0))
        self.assertEqual(out["failure"]["type"], "cuda_fault")
        self.assertEqual(out["failure"]["stage"], "generate")
        self.assertEqual(out["failure"]["exc_type"], "RuntimeError")
        self.assert_refresh_worker(out)
        # v0.5 [HD1]: the backstop exit comes 30 s (constants.CUDA_FAULT_EXIT_DELAY_S) after the answer.
        self.assertEqual(self.scheduled, [(1, constants.CUDA_FAULT_EXIT_DELAY_S)])
        later = process.handle(gen_job(1))
        self.assertEqual(later["failure"]["type"], "process_faulted")
        self.assertEqual(later["failure"]["message"], out["failure"]["message"])
        self.assertEqual(later["failure"]["jobs_served_before"], 1)
        self.assert_no_refresh_worker(later)  # only the faulting job asks for the refresh
        self.assertEqual(failing.calls, 1)  # the GPU is not touched again
        self.assertEqual(len(self.scheduled), 1)

    def test_out_of_memory_also_retires_the_process(self):
        failing = FakeGenerator([], fail=FakeOOM("CUDA out of memory. Tried to allocate 2 GiB"))
        process = self.make(generator=failing)
        out = process.handle(gen_job(0))
        self.assertEqual(out["failure"]["type"], "cuda_oom")
        self.assert_refresh_worker(out)
        self.assertEqual(self.scheduled, [(1, constants.CUDA_FAULT_EXIT_DELAY_S)])
        later = process.handle(gen_job(1))
        self.assertEqual(later["failure"]["type"], "process_faulted")
        self.assert_no_refresh_worker(later)
        self.assertEqual(failing.calls, 1)

    def test_refresh_worker_only_on_cuda_fault_and_cuda_oom_outputs(self):
        """HD1: every other output, success or failure, keeps exactly the six schema keys."""
        cuda_cases = {
            "cuda_fault in generate": self.make(generator=FakeGenerator(
                [], fail=RuntimeError("CUDA error: an illegal memory access was encountered"))).handle(gen_job(0)),
            "cuda_fault in classify": self.make(safety=FakeSafety(
                [], fail=RuntimeError("CUDA error: device-side assert triggered"))).handle(gen_job(0)),
            "cuda_oom in generate": self.make(generator=FakeGenerator(
                [], fail=FakeOOM("CUDA out of memory"))).handle(gen_job(0)),
        }
        for name, out in cuda_cases.items():
            with self.subTest(case=name):
                self.assert_refresh_worker(out)
        self.assertEqual(cuda_cases["cuda_fault in classify"]["failure"]["stage"], "classify")

        process = self.make()
        faulted = self.make(generator=FakeGenerator([], fail=RuntimeError("CUDA error: unspecified launch failure")))
        faulted.handle(gen_job(0))
        broken = self.make()
        broken._job_fields = lambda *args: {}["boom"]
        bare = self.make()
        bare.proc = None  # even the handler_bug report fails: the bare shape
        startup_failed = H.make_failure("startup_failed", RuntimeError("no weights"), "model_load", environ={})
        refused = H.make_failure("refused", stage="safety_check", environ={}, message="refused: HF_TOKEN present")
        other_cases = {
            None: process.handle(gen_job(0)),
            "noop": process.handle(noop_job(1)),
            "bad_input": process.handle({"input": None}),
            "exception": self.make(safety=FakeSafety([], fail=ValueError("classifier exploded"))).handle(gen_job(0)),
            "unsupported_kind": self.make(model_kind="edit").handle(gen_job(0)),
            "process_faulted": faulted.handle(gen_job(1)),
            "startup_failed": self.make(standing_failure=startup_failed).handle(gen_job(0)),
            "refused": self.make(standing_failure=refused).handle(gen_job(0)),
            "not_ready": H.handle(gen_job(0)),
            "handler_bug": broken.handle(gen_job(0)),
            "handler_bug, bare": bare.handle(gen_job(0)),
        }
        for name, out in other_cases.items():
            with self.subTest(case=name):
                expected = None if name in (None, "noop") else name.split(",")[0]
                self.assertEqual((out["failure"] or {}).get("type"), expected)
                self.assert_no_refresh_worker(out)
        self.assertEqual(set(H.REFRESH_WORKER_FAILURE_TYPES), REFRESH_WORKER_TYPES)
        self.assertLessEqual(REFRESH_WORKER_TYPES, set(H.FAILURE_TYPES))
        self.assertEqual(H.REFRESH_WORKER_KEY, "refresh_worker")
        self.assertNotIn(H.REFRESH_WORKER_KEY, H.TOP_KEYS)

    def test_v05_identity_keys_close_their_blocks_in_every_output_shape(self):
        """HD2: proc.start_clock and job.pickup_identity end their blocks in every output shape.
        The identity is re-read at every pickup, before any work and whatever the job's fate, so
        even a handler_bug output keeps it; only the bare shape (even the report failed) has null.
        These processes skip process_identity, so start_clock stays null and only the pid check
        runs; a refusing process and the not_ready stand-in cache no identity, so no check runs."""
        process = self.make()
        faulted = self.make(generator=FakeGenerator([], fail=RuntimeError("CUDA error: x")))
        broken = self.make()
        broken._job_fields = lambda *args: {}["boom"]
        bare = self.make()
        bare.proc = None
        refusing = self.make(standing_failure=H.make_failure(
            "refused", stage="safety_check", environ={}, message="refused: HF_TOKEN present in the environment"))
        refusing.proc = dict(H.empty_proc(), proc_uuid="r" * 32)  # what start_refusing serves
        startup_failed = H.make_failure("startup_failed", RuntimeError("no weights"), "model_load", environ={})
        outs = {
            "generate": process.handle(gen_job(0)),
            "noop": process.handle(noop_job(1)),
            "bad_input": process.handle({"input": None}),
            "exception": self.make(safety=FakeSafety([], fail=ValueError("classifier exploded"))).handle(gen_job(0)),
            "unsupported_kind": self.make(model_kind="edit").handle(gen_job(0)),
            "cuda_fault": faulted.handle(gen_job(0)),
            "process_faulted": faulted.handle(gen_job(1)),
            "startup_failed": self.make(standing_failure=startup_failed).handle(gen_job(0)),
            "refused": refusing.handle(gen_job(0)),
            "not_ready": H.handle(gen_job(0)),
            "handler_bug": broken.handle(gen_job(0)),
            "handler_bug, bare": bare.handle(gen_job(0)),
        }
        cached_nothing = {"refused", "not_ready"}
        for name, out in outs.items():
            with self.subTest(case=name):
                self.assertEqual(tuple(out["proc"]), H.PROC_KEYS)
                self.assertEqual(tuple(out["job"]), H.JOB_KEYS)
                self.assertIsNone(out["proc"]["start_clock"])
                json.dumps(out, allow_nan=False)
                identity = out["job"]["pickup_identity"]
                if name == "handler_bug, bare":
                    self.assertIsNone(identity)
                    continue
                self.assertEqual(tuple(identity), PICKUP_IDENTITY_KEYS)
                self.assertEqual(identity["pid"], os.getpid())
                self.assertEqual(identity["wall"], out["job"]["pickup_wall"])
                self.assertEqual(identity["mismatch"], None if name in cached_nothing else [])
        self.assertEqual((H.PROC_KEYS[-1], H.JOB_KEYS[-1]), ("start_clock", "pickup_identity"))
        self.assertIsNone(H.empty_proc()["start_clock"])
        self.assertIsNone(H.empty_job()["pickup_identity"])

    def test_ordinary_exception_is_returned_and_the_process_carries_on(self):
        process = self.make(safety=FakeSafety([], fail=ValueError("classifier exploded")))
        out = process.handle(gen_job(0))
        self.assertEqual((out["failure"]["type"], out["failure"]["stage"]), ("exception", "classify"))
        self.assertEqual(out["failure"]["message"], "classifier exploded")
        self.assertEqual(self.scheduled, [])
        self.assertIsNotNone(out["job"]["generate_s"])
        self.assertIsNone(process.handle(noop_job(1))["failure"])

    def test_startup_failure_is_served_as_a_failure_on_every_job(self):
        failure = H.make_failure("startup_failed", RuntimeError("no weights"), "model_load", environ={})
        process = self.make(standing_failure=failure)
        first, second = process.handle(gen_job(0)), process.handle(noop_job(1))
        for i, out in enumerate((first, second)):
            self.assertEqual((out["failure"]["type"], out["failure"]["stage"]), ("startup_failed", "model_load"))
            self.assertEqual(out["failure"]["jobs_served_before"], i)
            self.assertEqual(set(out["failure"]), FAILURE_KEYS)
        self.assertIsNotNone(first["startup"])
        self.assertIsNone(second["startup"])
        self.assertEqual(self.generator.calls, 0)
        self.assertIsNone(failure["proc_uuid"])  # the stored failure is copied, never stamped

    def test_refusal_is_served_on_every_job_without_touching_the_gpu(self):
        refusal = H.make_failure("refused", stage="safety_check", environ={},
                                 message="refused: HF_TOKEN present in the environment")
        process = self.make(standing_failure=refusal)
        outs = [process.handle(gen_job(0)), process.handle(noop_job(1)), process.handle({"input": None})]
        self.assertEqual([o["failure"]["type"] for o in outs], ["refused"] * 3)
        self.assertEqual([o["failure"]["jobs_served_before"] for o in outs], [0, 1, 2])
        self.assertEqual(self.events, [])  # no reset_peak, no synchronize: nothing reached torch
        self.assertEqual(self.generator.calls, 0)

    def test_a_bug_in_the_handler_is_returned_as_handler_bug(self):
        process = self.make()

        def broken(*args):
            raise KeyError("boom")

        process._job_fields = broken
        first, second = process.handle(gen_job(0)), process.handle(gen_job(1))
        for i, out in enumerate((first, second)):
            self.assertEqual(set(out), TOP_KEYS)
            self.assertEqual(set(out["failure"]), FAILURE_KEYS)
            self.assertEqual((out["failure"]["type"], out["failure"]["stage"]), ("handler_bug", "handle"))
            self.assertEqual(out["failure"]["exc_type"], "KeyError")
            self.assertEqual(out["failure"]["proc_uuid"], "u" * 32)
            self.assertEqual(out["failure"]["jobs_served_before"], i)
        self.assertIsNotNone(first["startup"])  # the first job keeps the start-up block
        self.assertIsNone(second["startup"])
        self.assertEqual(process.jobs_served, 2)
        self.assertIn("handler_bug", constants.FATAL_FAILURE_TYPES)

    def test_failure_messages_mask_environment_values_before_clipping(self):
        secret = "Zq9Wv7Lp3Kd8Xr2T"
        env = {"RUNPOD_AI_API_KEY": secret, "SHORT": "abc"}
        straddling = "x" * 590 + secret + "y" * 400  # a clip at 600 chars would cut the secret in two
        inside = "key " + secret + " rejected; abc"
        for text in (straddling, inside):
            with self.subTest(at=text.index(secret)):
                process = self.make(generator=FakeGenerator([], fail=RuntimeError(text)), environ=env)
                message = process.handle(gen_job(0))["failure"]["message"]
                self.assertLessEqual(len(message), H.MESSAGE_MAX_CHARS)
                self.assertNotIn(secret[:6], message)
        self.assertEqual(message, "key <env:RUNPOD_AI_API_KEY> rejected; abc")

    def test_redact_env_masks_long_values_longest_first(self):
        env = {"A_PATH": "/opt/models/qwen", "A_SUB": "models/qwen", "ONE": "1", "SEVEN": "abcdefg"}
        self.assertEqual(H.redact_env("load /opt/models/qwen/x failed 1 abcdefg; models/qwen", env),
                         "load <env:A_PATH>/x failed 1 abcdefg; <env:A_SUB>")
        self.assertIsNone(H.clean_message(None, env))
        self.assertEqual(len(H.clean_message("z" * 5000, env)), H.MESSAGE_MAX_CHARS)

    def test_edit_models_are_refused(self):
        out = self.make(model_kind="edit").handle(gen_job(0))
        self.assertEqual(out["failure"]["type"], "unsupported_kind")

    def test_nan_score_becomes_null(self):
        out = self.make(safety=FakeSafety([], score=float("nan"))).handle(gen_job(0))
        self.assertIsNone(out["job"]["score"])
        json.dumps(out, allow_nan=False)

    def test_cuda_fault_markers(self):
        self.assertTrue(H.is_cuda_fault(RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED when calling cublasGemmEx")))
        self.assertTrue(H.is_cuda_fault(RuntimeError("device-side assert triggered")))
        self.assertFalse(H.is_cuda_fault(RuntimeError("CUDA out of memory")))
        self.assertFalse(H.is_cuda_fault(ValueError("bad prompt")))

    def test_module_handle_before_start_up(self):
        out = H.handle(gen_job(0))
        self.assertEqual(out["failure"]["type"], "not_ready")
        self.assertEqual(set(out), TOP_KEYS)
        self.assertEqual(set(out["failure"]), FAILURE_KEYS)

    def test_failing_exit_scheduler_does_not_hide_the_fault(self):
        process = self.make(generator=FakeGenerator([], fail=RuntimeError("CUDA error: unspecified launch failure")))

        def broken_scheduler(code, delay):
            raise RuntimeError("can't start new thread")

        process.exit_scheduler = broken_scheduler
        fault = process.handle(gen_job(0))
        self.assertEqual(fault["failure"]["type"], "cuda_fault")
        self.assert_refresh_worker(fault)  # the refresh does not depend on the backstop timer
        later = process.handle(gen_job(1))
        self.assertEqual(later["failure"]["type"], "process_faulted")
        self.assert_no_refresh_worker(later)


class RefusalNamesTests(unittest.TestCase):
    def test_each_name_refuses_even_when_empty_and_only_names_are_returned(self):
        for name in (*H.REFUSED_NAMES, SECRET_NAME, SECRET_NAME.lower()):
            for value in ("", DUMMY):
                with self.subTest(name=name, value=value):
                    self.assertEqual(H.refusal_names({name: value, "MODEL_ID": "m"}), [name])

    def test_several_names_are_sorted(self):
        env = {"INTERNAL_API_SECRET": DUMMY, "HF_TOKEN": DUMMY, "APP_INTERNAL_API_BASE": ""}
        self.assertEqual(H.refusal_names(env), ["APP_INTERNAL_API_BASE", "HF_TOKEN", "INTERNAL_API_SECRET"])

    def test_mock_generation(self):
        for value in ("1", "true", "TRUE", "yes", "on", "anything"):
            self.assertEqual(H.refusal_names({"MOCK_GENERATION": value}), ["MOCK_GENERATION"], value)
        for value in ("", "0", "false", "no", "off", " False "):
            self.assertEqual(H.refusal_names({"MOCK_GENERATION": value}), [], value)
        self.assertEqual(H.refusal_names({"MOCK_GENERATION": "1", "BENCH_ALLOW_MOCK": "1"}), [])
        self.assertEqual(H.refusal_names({"MOCK_GENERATION": "1", "BENCH_ALLOW_MOCK": "yes"}), ["MOCK_GENERATION"])

    def test_clean_environment(self):
        clean = {"MODEL_ID": "m", "HF_HUB_OFFLINE": "1", "BENCH_RUN_ID": "r", "MODEL_DIR": "/opt/models/qwen",
                 "RUNPOD_POD_ID": "pod-aaaa", "RUNPOD_AI_API_KEY": DUMMY, "HF_HOME": "/x"}
        self.assertEqual(H.refusal_names(clean), [])


# --------------------------------------------------------------------------- identity re-read (HD2)


class ClockReadingTests(TempDirCase):
    """proc.start_clock: one paired reading of time.time(), CLOCK_BOOTTIME and /proc/uptime."""

    def test_uptime_is_the_first_field_of_proc_uptime(self):
        cases = {"350735.47 234388.90\n": 350735.47, "12 7\n": 12.0, "  42.5\n": 42.5, "": None, "\n": None,
                 "garbage 1.0\n": None, "nan 1.0\n": None, "inf 1.0\n": None, "-inf\n": None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                write(self.tmp / "uptime", text)
                self.assertEqual(H.read_uptime_s(str(self.tmp)), expected)
        self.assertIsNone(H.read_uptime_s(str(self.tmp / "absent")))

    def test_boot_id_is_stripped_and_null_when_missing_or_blank(self):
        root = self.tmp / "proc"
        self.assertIsNone(H.read_boot_id(str(root)))
        write(root / "sys" / "kernel" / "random" / "boot_id", "  " + BOOT_A + "\n")
        self.assertEqual(H.read_boot_id(str(root)), BOOT_A)
        write(root / "sys" / "kernel" / "random" / "boot_id", " \n")
        self.assertIsNone(H.read_boot_id(str(root)))

    def test_start_clock_from_a_fake_proc_tree(self):
        tree = proc_tree(self.tmp / "proc", starttime=50_000, uptime="600.42 1234.00\n")
        proc = H.process_identity({}, "u" * 32, proc_root=tree, now_pair=lambda: (10_000.0, 600.0), clk_tck=100)
        self.assertEqual(proc["start_clock"], {"wall": 10_000.0, "boot_s": 600.0, "uptime_s": 600.42})
        self.assertEqual(tuple(proc["start_clock"]), START_CLOCK_KEYS)
        self.assertEqual(tuple(proc), H.PROC_KEYS)  # start_clock stays the last key
        # proc_start_wall rests on the same paired reading
        clock = proc["start_clock"]
        self.assertAlmostEqual(proc["proc_start_wall"], clock["wall"] - (clock["boot_s"] - proc["proc_start_boot_s"]))

    def test_start_clock_without_proc_or_boot_clock_keeps_the_wall(self):
        proc = H.process_identity({}, "u" * 32, proc_root=str(self.tmp / "absent"), now_pair=lambda: (1.5, None))
        self.assertEqual(proc["start_clock"], {"wall": 1.5, "boot_s": None, "uptime_s": None})
        self.assertIsNone(proc["proc_start_wall"])

    def test_start_clock_by_default_reads_the_real_clocks(self):
        before = time.time()
        clock = H.process_identity({}, "u" * 32, proc_root=str(self.tmp / "absent"))["start_clock"]
        self.assertTrue(before - 1e-6 <= clock["wall"] <= time.time() + 1e-6)
        if H._BOOT_CLOCK is None:  # macOS has no CLOCK_BOOTTIME
            self.assertIsNone(clock["boot_s"])
        else:
            self.assertIsInstance(clock["boot_s"], float)
        self.assertIsNone(clock["uptime_s"])  # no /proc under the fake root

    def test_clock_values_are_stored_to_the_microsecond_and_never_as_nan(self):
        absent = str(self.tmp / "absent")
        self.assertEqual(H.clock_reading(1_765_000_000.1234567, 330_348.9876543, absent),
                         {"wall": 1_765_000_000.123457, "boot_s": 330_348.987654, "uptime_s": None})
        self.assertEqual(H.clock_reading(math.nan, True, absent), {"wall": None, "boot_s": None, "uptime_s": None})

    def test_clock_pair_and_a_missing_or_failing_boot_clock(self):
        before = time.time()
        wall, boot = H.clock_pair()
        self.assertTrue(before <= wall <= time.time())
        self.assertEqual(boot is None, H._BOOT_CLOCK is None)
        with mock.patch.object(H, "_BOOT_CLOCK", None):
            self.assertIsNone(H.clock_pair()[1])
        with mock.patch.object(H, "boot_now", side_effect=OSError(22, "Invalid argument")):
            self.assertIsNone(H.clock_pair()[1])  # a boot clock that fails is a missing one


class IdentityMismatchTests(unittest.TestCase):
    """The five checks of HD2 as a pure function of the cached proc block and a pickup reading."""

    CACHED = {"pid": 1, "boot_id": BOOT_A, "proc_start_boot_s": 500.0,
              "start_clock": {"wall": 10_000.0, "boot_s": 600.0, "uptime_s": 600.5}}
    # 100 s later on the same host and boot: wall - boot and uptime - boot have not moved
    SAME = {"pid": 1, "boot_id": BOOT_A, "proc_start_boot_s": 500.0, "boot_s": 700.0, "uptime_s": 700.5,
            "wall": 10_100.0, "mismatch": None}

    def mismatch(self, cached=None, **changes):
        return H.identity_mismatch(self.CACHED if cached is None else cached, dict(self.SAME, **changes))

    def test_one_process_on_one_host_agrees_with_itself(self):
        self.assertEqual(self.mismatch(), [])

    def test_each_check_fires_alone(self):
        cases = {
            "pid": dict(pid=2),
            "boot_id": dict(boot_id=BOOT_B),
            "proc_start": dict(proc_start_boot_s=500.03125),
            "boot_clock": dict(wall=10_101.5),  # the boot instant moved 1.5 s on the wall clock
            "uptime": dict(uptime_s=702.0),  # /proc/uptime moved 1.5 s against CLOCK_BOOTTIME
        }
        for name, change in cases.items():
            with self.subTest(check=name):
                self.assertEqual(self.mismatch(**change), [name])
        self.assertEqual(tuple(cases), H.MISMATCH_NAMES)

    def test_a_difference_up_to_the_slack_agrees(self):
        """Only a difference larger than the slack is a mismatch. The values are exact binary
        fractions, so rounding cannot blur the boundary."""
        self.assertEqual(self.mismatch(proc_start_boot_s=500.015625), [])
        self.assertEqual(self.mismatch(proc_start_boot_s=499.984375), [])
        self.assertEqual(self.mismatch(proc_start_boot_s=499.96875), ["proc_start"])
        at_boot = dict(self.CACHED, proc_start_boot_s=0.0)  # 0.02 - 0.0 is exactly the float 0.02
        self.assertEqual(self.mismatch(at_boot, proc_start_boot_s=H.PICKUP_TICK_SLACK_S), [])
        self.assertEqual(self.mismatch(at_boot, proc_start_boot_s=0.03125), ["proc_start"])
        self.assertEqual(self.mismatch(wall=10_101.0), [])  # exactly PICKUP_CLOCK_SLACK_S
        self.assertEqual(self.mismatch(wall=10_099.0), [])
        self.assertEqual(self.mismatch(wall=10_098.75), ["boot_clock"])
        self.assertEqual(self.mismatch(uptime_s=701.5), [])
        self.assertEqual(self.mismatch(uptime_s=699.25), ["uptime"])

    def test_names_keep_the_documented_order_when_several_fail(self):
        everything = dict(pid=2, boot_id=BOOT_B, proc_start_boot_s=900.0, wall=50_000.0, uptime_s=0.0)
        self.assertEqual(self.mismatch(**everything), list(H.MISMATCH_NAMES))
        self.assertEqual(self.mismatch(uptime_s=0.0, pid=2), ["pid", "uptime"])

    def test_a_restored_snapshot_on_another_host(self):
        """The fake's prejob_snapshot_restore: the process as it was after start-up (same pid,
        same process start) wakes on a host that booted at another time."""
        restored = dict(self.SAME, boot_id=BOOT_B, boot_s=50_000.0, uptime_s=50_000.5)
        self.assertEqual(H.identity_mismatch(self.CACHED, restored), ["boot_id", "boot_clock"])

    def test_a_clone_and_a_new_process_under_the_same_pid(self):
        self.assertEqual(self.mismatch(pid=4242), ["pid"])  # a forked copy
        self.assertEqual(self.mismatch(proc_start_boot_s=650.0), ["proc_start"])  # a restart, pid 1 again

    def test_a_check_with_a_missing_input_is_skipped(self):
        start = self.CACHED["start_clock"]
        far = dict(wall=50_000.0, uptime_s=0.0)  # would fail both clock checks if they ran
        cases = [
            (dict(self.CACHED, pid=None), dict(pid=2), []),
            (dict(self.CACHED, boot_id=None), dict(boot_id=BOOT_B), []),  # "both known and different"
            (self.CACHED, dict(boot_id=None), []),
            (dict(self.CACHED, proc_start_boot_s=None), dict(proc_start_boot_s=900.0), []),
            (dict(self.CACHED, start_clock=dict(start, boot_s=None)), far, []),
            (dict(self.CACHED, start_clock=None), far, []),
            (dict(self.CACHED, start_clock=dict(start, uptime_s=None)), far, ["boot_clock"]),
            (dict(self.CACHED, start_clock=dict(start, wall=None)), far, ["uptime"]),
            (self.CACHED, dict(far, boot_s=None), []),  # both clock checks need the pickup's boot clock
        ]
        for cached, changes, expected in cases:
            with self.subTest(cached=cached, changes=changes):
                self.assertEqual(self.mismatch(cached, **changes), expected)

    def test_null_when_no_check_can_run(self):
        self.assertIsNone(H.identity_mismatch({"proc_uuid": "r" * 32}, self.SAME))  # a refusing process
        self.assertIsNone(H.identity_mismatch(H.empty_proc(), self.SAME))  # the not_ready stand-in
        nothing = dict.fromkeys(PICKUP_IDENTITY_KEYS)
        self.assertIsNone(H.identity_mismatch(self.CACHED, nothing))
        # macOS: no /proc and no CLOCK_BOOTTIME, so the pid check alone runs
        mac = dict(H.empty_proc(), pid=1, start_clock={"wall": 10_000.0, "boot_s": None, "uptime_s": None})
        reading = dict(nothing, pid=1, wall=10_100.0)
        self.assertEqual(H.identity_mismatch(mac, reading), [])
        self.assertEqual(H.identity_mismatch(mac, dict(reading, pid=2)), ["pid"])

    def test_unusable_inputs_are_skipped_and_never_raise(self):
        odd = {
            "pid": [True, "1", 1.0, [1]],
            "boot_id": [5, "", b"boot", [BOOT_A]],
            "proc_start_boot_s": ["500.0", True, math.nan, math.inf, [500.0]],
            "start_clock": [[], "10000", {"wall": math.nan, "boot_s": 600.0, "uptime_s": math.inf}],
        }
        for key, values in odd.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    self.assertEqual(H.identity_mismatch(dict(self.CACHED, **{key: value}), self.SAME), [])
        self.assertEqual(self.mismatch(wall=math.inf, uptime_s=math.nan), [])
        for proc, reading in ((None, self.SAME), ([], self.SAME), (self.CACHED, None), (self.CACHED, "x")):
            with self.subTest(proc=proc, reading=reading):
                self.assertIsNone(H.identity_mismatch(proc, reading))
        # NaN compares as "no difference", so only a skipped check shows here: nothing could run
        nan_only = {"proc_start_boot_s": math.nan, "start_clock": {"wall": 10_000.0, "boot_s": math.nan, "uptime_s": 600.5}}
        self.assertIsNone(H.identity_mismatch(nan_only, dict(self.SAME, pid=None, boot_id=None)))
        self.assertIsNone(H.identity_mismatch({"pid": True, "boot_id": ""}, self.SAME))


class HostClock:
    """A fake host for the pickup re-read: wall is time.time(), boot = wall - boot_wall (the host's
    boot instant on the wall clock), and every reading rewrites /proc/uptime to match the boot
    clock, as the kernel would. Moving boot_wall moves the process to another boot."""

    def __init__(self, tree, boot_wall):
        self.tree, self.boot_wall = Path(tree), boot_wall

    def __call__(self):
        wall = time.time()
        boot = wall - self.boot_wall
        write(self.tree / "uptime", f"{boot + 0.5:.2f} 1234.00\n")
        return wall, boot


class PickupIdentityTests(TempDirCase):
    """The identity re-read at every pickup [HD2], alone and inside BenchProcess."""

    def bench(self, *, proc=None, standing_failure=None, now_pair=None):
        """A process whose start-up identity comes from process_identity over a fake /proc tree;
        self.clock is the host clock both readings share unless now_pair replaces it."""
        self.events = []
        self.tree = proc_tree(self.tmp / "proc", starttime=50_000)
        self.clock = HostClock(self.tree, boot_wall=time.time() - 700.0)
        if proc is None:
            proc = H.process_identity({}, "u" * 32, proc_root=self.tree, now_pair=self.clock)
        return H.BenchProcess(proc, {"t0": {}, "phases": [], "residency": {}}, FakeTorch(self.events),
                              FakeGenerator(self.events), FakeSafety(self.events), standing_failure,
                              exit_scheduler=lambda code, delay: self.events.append(("exit", code, delay)),
                              environ={}, proc_root=self.tree, now_pair=now_pair or self.clock)

    def test_reading_from_a_fake_proc_tree(self):
        tree = proc_tree(self.tmp / "proc", starttime=50_000, uptime="700.50 1234.00\n")
        cached = dict(IdentityMismatchTests.CACHED, pid=os.getpid())
        identity = H.pickup_identity(cached, 10_100.0, 700.0, tree, clk_tck=100)
        self.assertEqual(identity, {"pid": os.getpid(), "boot_id": BOOT_A, "proc_start_boot_s": 500.0,
                                    "boot_s": 700.0, "uptime_s": 700.5, "wall": 10_100.0, "mismatch": []})
        self.assertEqual(tuple(identity), PICKUP_IDENTITY_KEYS)
        reading = H.pickup_reading(10_100.0, 700.0, tree, clk_tck=100)
        self.assertEqual(tuple(reading), PICKUP_IDENTITY_KEYS)
        self.assertIsNone(reading["mismatch"])

    def test_reading_without_proc_keeps_the_pid_and_the_wall(self):
        identity = H.pickup_identity({"pid": os.getpid()}, 10_100.1234567, None, str(self.tmp / "absent"))
        self.assertEqual(identity, {"pid": os.getpid(), "boot_id": None, "proc_start_boot_s": None, "boot_s": None,
                                    "uptime_s": None, "wall": 10_100.123457, "mismatch": []})

    def test_every_pickup_compares_with_the_start_up_values_and_only_describes(self):
        process = self.bench()
        first = process.handle(gen_job(0))
        identity = first["job"]["pickup_identity"]
        self.assertEqual(identity["mismatch"], [])
        self.assertEqual(identity["wall"], first["job"]["pickup_wall"])
        self.assertEqual((identity["pid"], identity["boot_id"]), (os.getpid(), BOOT_A))
        self.assertEqual(identity["proc_start_boot_s"], process.proc["proc_start_boot_s"])
        self.assertAlmostEqual(identity["boot_s"], identity["wall"] - self.clock.boot_wall, places=3)
        self.assertAlmostEqual(identity["uptime_s"], identity["boot_s"] + 0.5, delta=0.01)
        self.assertEqual(H.identity_mismatch(first["proc"], identity), identity["mismatch"])  # recomputable
        # the process wakes on another host: a new boot id and another boot instant
        write(Path(self.tree) / "sys" / "kernel" / "random" / "boot_id", BOOT_B + "\n")
        self.clock.boot_wall -= 7_400.0
        later = [process.handle(gen_job(1, 1, 1001)), process.handle(noop_job(2))]
        for out in later:  # the cache holds the start-up values, so the mismatch persists
            self.assertEqual(out["job"]["pickup_identity"]["mismatch"], ["boot_id", "boot_clock"])
            self.assertIsNone(out["failure"])  # descriptive only: the job runs as usual
            self.assertEqual(tuple(out), H.TOP_KEYS)
        self.assertEqual([o["job"]["jobs_served_before"] for o in [first, *later]], [0, 1, 2])
        self.assertEqual([e for e in self.events if e[0] == "exit"], [])  # nothing stops or exits

    def test_a_refusing_process_re_reads_but_has_nothing_to_compare(self):
        refusal = H.make_failure("refused", stage="safety_check", environ={}, message="refused: HF_TOKEN present")
        out = self.bench(proc=dict(H.empty_proc(), proc_uuid="r" * 32), standing_failure=refusal).handle(gen_job(0))
        identity = out["job"]["pickup_identity"]
        self.assertEqual(out["failure"]["type"], "refused")
        self.assertEqual((identity["pid"], identity["boot_id"]), (os.getpid(), BOOT_A))
        self.assertIsNone(identity["mismatch"])
        self.assertEqual(self.events, [])  # nothing reached torch

    def test_a_reading_that_fails_as_a_whole_leaves_the_field_null(self):
        process = self.bench()
        with mock.patch.object(H, "pickup_identity", side_effect=RuntimeError("boom")):
            out = process.handle(gen_job(0))
        self.assertIsNone(out["failure"])
        self.assertIsNone(out["job"]["pickup_identity"])
        self.assertEqual(tuple(out["job"]), H.JOB_KEYS)
        self.assertEqual(process.jobs_served, 1)

    def test_a_broken_injected_clock_falls_back_to_time_time(self):
        def broken():
            raise RuntimeError("clock broke")

        for clock in (broken, lambda: (math.nan, 1.0), lambda: "not a pair", lambda: (None, None)):
            with self.subTest(clock=clock):
                before = time.time()
                out = self.bench(now_pair=clock).handle(noop_job(0))
                identity = out["job"]["pickup_identity"]
                self.assertTrue(before - 1e-6 <= out["job"]["pickup_wall"] <= time.time() + 1e-6)
                self.assertEqual(identity["wall"], out["job"]["pickup_wall"])
                self.assertIsNone(identity["boot_s"])
                self.assertEqual(identity["mismatch"], [])  # the clock checks skip; pid, boot id and start agree
                json.dumps(out, allow_nan=False)


# --------------------------------------------------------------------------- the source's own hash (AD87)


SRC_HASH = "5" * 64  # stands in for the decoder's BENCH_SRC_SHA256 in the in-process tests


class SourceHashTests(TempDirCase):
    """AD87: every output the handler builds carries proc.handler_sha256, the source's own hash from
    the decoder, computed defensively (null only when it cannot be computed at all), so the driver's
    output-identity rule [S16] recognises each as the bench's own and then judges it by its failure
    type. The processes here are built the way the handler builds them (process_identity,
    safe_process_identity, start_refusing, the not_ready stand-in), never with a hand-made proc."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(H, "_SRC_SHA256", SRC_HASH)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.absent = str(self.tmp / "no-proc")

    def bench(self, proc, generator=None, safety=None, standing_failure=None):
        events = []
        return H.BenchProcess(proc, {"t0": {}, "phases": [], "residency": {}}, FakeTorch(events),
                              generator or FakeGenerator(events), safety or FakeSafety(events), standing_failure,
                              exit_scheduler=lambda code, delay: None, environ={}, proc_root=self.absent)

    def identity(self, model_kind=None):
        """proc as start_normally's process_identity phase builds it (no /proc here)."""
        proc = H.process_identity({}, "u" * 32, proc_root=self.absent, now_pair=lambda: (time.time(), None))
        if model_kind is not None:
            proc["model_kind"] = model_kind  # load_stack's model_identity sets it after model_load
        return proc

    def every_output(self):
        """One output of every shape the handler builds, with the failure type each must carry."""
        ordinary = self.bench(self.identity())
        faulted = self.bench(self.identity(), generator=FakeGenerator(
            [], fail=RuntimeError("CUDA error: an illegal memory access was encountered")))
        broken = self.bench(self.identity())
        broken._job_fields = lambda *args: {}["boom"]
        bare = self.bench(self.identity())
        bare.proc = None  # even the handler_bug report fails
        with mock.patch.object(H, "process_identity", side_effect=RuntimeError("identity scan broke")):
            scan_failed = self.bench(H.safe_process_identity({}, "s" * 32))
        with mock.patch.object(H, "import_runpod", lambda phases: object()):
            refusing, _runpod = H.start_refusing(H.PhaseLog("r" * 32), ["HF_TOKEN"], {})
        startup_failed = H.make_failure("startup_failed", RuntimeError("no weights"), "model_load", environ={})
        return {
            "generate": (ordinary.handle(gen_job(0)), None),
            "noop": (ordinary.handle(noop_job(1)), None),
            "bad_input": (ordinary.handle({"input": None}), "bad_input"),
            "exception": (self.bench(self.identity(), safety=FakeSafety(
                [], fail=ValueError("classifier exploded"))).handle(gen_job(0)), "exception"),
            "unsupported_kind": (self.bench(self.identity("edit")).handle(gen_job(0)), "unsupported_kind"),
            "cuda_fault": (faulted.handle(gen_job(0)), "cuda_fault"),
            "process_faulted": (faulted.handle(gen_job(1)), "process_faulted"),
            "cuda_oom": (self.bench(self.identity(), generator=FakeGenerator(
                [], fail=FakeOOM("CUDA out of memory"))).handle(gen_job(0)), "cuda_oom"),
            "startup_failed": (self.bench(self.identity(), standing_failure=startup_failed).handle(gen_job(0)),
                               "startup_failed"),
            "refused": (refusing.handle(gen_job(0)), "refused"),
            "identity scan failed": (scan_failed.handle(gen_job(0)), None),
            "not_ready": (H.handle(gen_job(0)), "not_ready"),
            "handler_bug": (broken.handle(gen_job(0)), "handler_bug"),
            "handler_bug, bare": (bare.handle(gen_job(0)), "handler_bug"),
        }

    def test_every_output_the_handler_builds_carries_the_source_hash(self):
        outs = self.every_output()
        self.assertEqual({kind for _out, kind in outs.values()} - {None}, set(H.FAILURE_TYPES))  # every type
        for name, (out, kind) in outs.items():
            with self.subTest(case=name):
                self.assertEqual((out["failure"] or {}).get("type"), kind)
                self.assertEqual(out["proc"]["handler_sha256"], SRC_HASH)
                self.assertEqual(tuple(out["proc"]), H.PROC_KEYS)
                self.assertEqual(tuple(out["job"]), H.JOB_KEYS)
                json.dumps(out, allow_nan=False)
        # Built without an identity scan: proc_uuid (when there is a process) and the hash, nothing else.
        for name, proc_uuid in (("refused", "r" * 32), ("identity scan failed", "s" * 32), ("not_ready", None),
                                ("handler_bug, bare", None)):
            with self.subTest(minimal=name):
                known = {k: v for k, v in outs[name][0]["proc"].items() if v is not None}
                self.assertEqual(known, {"handler_sha256": SRC_HASH, **({"proc_uuid": proc_uuid} if proc_uuid else {})})
        self.assertEqual(H.minimal_proc("x" * 32), dict(H.empty_proc(), proc_uuid="x" * 32, handler_sha256=SRC_HASH))
        self.assertEqual(tuple(H.minimal_proc()), H.PROC_KEYS)

    def test_the_hash_is_computed_defensively_and_is_null_only_when_it_cannot_be(self):
        self.assertEqual(H.handler_sha256(), SRC_HASH)  # the decoder's value wins
        file_hash = hashlib.sha256(HANDLER_PATH.read_bytes()).hexdigest()
        cases = [  # (the decoder's value, __file__, expected)
            (None, str(HANDLER_PATH), file_hash),  # loaded as a file, without the decoder
            ("", str(HANDLER_PATH), file_hash),
            (b"5" * 64, str(HANDLER_PATH), file_hash),  # only text from the decoder counts
            (None, None, None),  # neither the decoder's value nor a file name
            (12345, None, None),
            (None, str(self.tmp / "missing.py"), None),  # unreadable
            (None, "bad\0path", None),  # open() raises ValueError here, not OSError: still no raise
            (None, 12345, None),
        ]
        for decoder, path, expected in cases:
            with self.subTest(decoder=decoder, path=path):
                with mock.patch.object(H, "_SRC_SHA256", decoder), mock.patch.object(H, "__file__", path):
                    self.assertEqual(H.handler_sha256(), expected)
        with mock.patch.object(H, "_SRC_SHA256", None), mock.patch.object(H, "_read_bytes", side_effect=MemoryError):
            self.assertIsNone(H.handler_sha256())  # any failure while computing it: null, never a raise
            self.assertIsNone(H.minimal_proc("u" * 32)["handler_sha256"])

    def test_the_bare_handler_bug_shape(self):
        """Every key in schema order; non-null only the hash, the failure's type and stage, and the
        pickup time when the caller knows it, in job and failure alike."""
        out = H.bare_handler_bug(1_765_000_000.1234567)
        self.assertEqual(tuple(out), H.TOP_KEYS)
        self.assertEqual((tuple(out["proc"]), tuple(out["job"]), tuple(out["failure"])),
                         (H.PROC_KEYS, H.JOB_KEYS, H.FAILURE_KEYS))
        self.assertEqual((out["schema"], out["kind"], out["startup"]), (H.SCHEMA, None, None))
        self.assertEqual({k: v for k, v in out["proc"].items() if v is not None}, {"handler_sha256": SRC_HASH})
        self.assertEqual({k: v for k, v in out["job"].items() if v is not None}, {"pickup_wall": 1_765_000_000.123457})
        self.assertEqual({k: v for k, v in out["failure"].items() if v is not None},
                         {"type": "handler_bug", "stage": "handle", "pickup_wall": 1_765_000_000.123457})
        for unknown in (None, math.nan, math.inf, 10**400, "12.5", True, [1.0]):
            with self.subTest(pickup_wall=unknown):
                out = H.bare_handler_bug(unknown)
                self.assertEqual((out["job"]["pickup_wall"], out["failure"]["pickup_wall"]), (None, None))
                self.assertEqual(out["proc"]["handler_sha256"], SRC_HASH)
                json.dumps(out, allow_nan=False)
        # When the hash cannot be computed at all, the shape stays whole with a null hash (and the
        # driver's S16 rule still stops such an output as handler_mismatch).
        with mock.patch.object(H, "_SRC_SHA256", None), mock.patch.object(H, "__file__", None):
            out = H.bare_handler_bug(12.5)
        self.assertIsNone(out["proc"]["handler_sha256"])
        self.assertEqual((out["failure"]["type"], out["job"]["pickup_wall"]), ("handler_bug", 12.5))

    def test_handle_falls_back_to_the_bare_shape_with_the_pickup_time_it_read(self):
        process = self.bench(self.identity())
        process.proc = None  # even the handler_bug report fails
        process.now_pair = lambda: (1_765_000_123.4567891, None)
        out = process.handle(gen_job(0))
        self.assertEqual(out, H.bare_handler_bug(1_765_000_123.4567891))
        self.assertEqual(out["job"]["pickup_wall"], 1_765_000_123.456789)
        self.assertEqual(process.jobs_served, 1)  # the counter still counts the job
        self.assertEqual(process.handle(noop_job(1))["failure"]["pickup_wall"], 1_765_000_123.456789)


# --------------------------------------------------------------------------- static guarantees


class StaticTests(unittest.TestCase):
    TREE = ast.parse(HANDLER_PATH.read_text(encoding="utf-8"))
    TOP_LEVEL_OK = {"__future__", "hashlib", "importlib", "io", "json", "math", "os", "stat", "sys", "time", "uuid"}
    LAZY_OK = {"ctypes", "mmap", "subprocess", "threading"}
    DYNAMIC_OK = {"runpod", "torch", "generator", "safety", "ctypes.util"}

    @staticmethod
    def imported(nodes):
        names = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module)
        return names

    def test_module_level_imports_are_standard_library_only(self):
        top = self.imported(self.TREE.body)
        self.assertLessEqual(top, self.TOP_LEVEL_OK)
        self.assertTrue(all(n.split(".")[0] in sys.stdlib_module_names or n == "__future__" for n in top))

    def test_lazy_imports_are_standard_library_only(self):
        everything = self.imported(ast.walk(self.TREE))
        self.assertLessEqual(everything, self.TOP_LEVEL_OK | self.LAZY_OK)

    def test_dynamic_imports_are_the_production_stack_only(self):
        """Every import_module() call takes a literal, except inside import_and_sync, whose
        callers must then pass literals."""
        parents = {child: node for node in ast.walk(self.TREE) for child in ast.iter_child_nodes(node)}

        def enclosing_function(node):
            while node in parents:
                node = parents[node]
                if isinstance(node, ast.FunctionDef):
                    return node.name
            return None

        dynamic, dunder = set(), 0
        for node in ast.walk(self.TREE):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                arg = node.args[0]
                if isinstance(arg, ast.Constant):
                    dynamic.add(arg.value)
                else:
                    self.assertEqual(enclosing_function(node), "import_and_sync")
            if isinstance(fn, ast.Name) and fn.id == "import_and_sync":
                self.assertIsInstance(node.args[0], ast.Constant)
                dynamic.add(node.args[0].value)
            if isinstance(fn, ast.Name) and fn.id == "__import__":
                dunder += 1
        self.assertEqual(dynamic, self.DYNAMIC_OK)
        self.assertEqual(dunder, 0)
        self.assertNotIn("handler", dynamic)
        self.assertNotIn("internal_api", dynamic)

    def test_parses_with_python_310_grammar(self):
        ast.parse(HANDLER_PATH.read_text(encoding="utf-8"), feature_version=(3, 10))

    def test_loading_the_file_imports_nothing_heavy_and_does_not_start(self):
        before = set(sys.modules)
        module = load_handler("s2zb_bench_handler_fresh")
        added = set(sys.modules) - before
        self.assertFalse(added & {"runpod", "torch", "generator", "safety", "handler", "internal_api"})
        self.assertIsNone(module._PROCESS)

    @staticmethod
    def json_block_after(heading):
        """The first ```json block after the first occurrence of heading in ARCHITECTURE.md."""
        return json.loads(ARCHITECTURE[ARCHITECTURE.index(heading):].split("```json", 1)[1].split("```", 1)[0])

    def test_output_schema_matches_architecture_and_constants(self):
        """ARCHITECTURE's doc-test note (v0.5): PROC_KEYS and JOB_KEYS are the keys of the first
        block after **Output schema**, followed by the keys of the block under "Output schema
        additions (v0.5)"; TOP_KEYS stays the first block's keys."""
        schema = self.json_block_after("**Output schema**")
        additions = self.json_block_after("**Output schema additions (v0.5)**")
        self.assertEqual(tuple(schema), H.TOP_KEYS)
        self.assertEqual(set(H.TOP_KEYS), TOP_KEYS)
        self.assertEqual(schema["schema"], H.SCHEMA)
        self.assertEqual(H.SCHEMA, constants.JOB_SCHEMA)  # the handler cannot import s2zbench
        self.assertIsNone(schema["failure"])
        self.assertEqual(tuple(additions), ("proc", "job"))  # TOP_KEYS gains nothing
        self.assertEqual(tuple(schema["proc"]) + tuple(additions["proc"]), H.PROC_KEYS)
        self.assertEqual(tuple(schema["job"]) + tuple(additions["job"]), H.JOB_KEYS)
        self.assertEqual(set(H.PROC_KEYS), PROC_KEYS)
        self.assertEqual(set(H.JOB_KEYS), JOB_KEYS)
        # HD2: the blocks inside the two new keys, key order included
        self.assertEqual(tuple(additions["proc"]["start_clock"]), H.START_CLOCK_KEYS)
        self.assertEqual(tuple(additions["job"]["pickup_identity"]), H.PICKUP_IDENTITY_KEYS)
        self.assertEqual((H.START_CLOCK_KEYS, H.PICKUP_IDENTITY_KEYS), (START_CLOCK_KEYS, PICKUP_IDENTITY_KEYS))

    def test_pickup_identity_rules_match_architecture(self):
        """HD2's paragraph: the fields re-read at pickup, the two handler constants, and the
        mismatch names in the order the checks are listed."""
        start = ARCHITECTURE.index("**(v0.5) Pickup identity** [HD2].")
        section = ARCHITECTURE[start:ARCHITECTURE.index("**Failure types:**", start)]
        read = section.split("the handler reads", 1)[1].split("and compares them", 1)[0]
        self.assertEqual(tuple(re.findall(r"`([a-z_]+)`", read)), H.PICKUP_IDENTITY_KEYS[:-1])
        slacks = {name: float(value) for name, value in re.findall(r"`(PICKUP_[A-Z_]+) = ([0-9.]+)`", section)}
        self.assertEqual(slacks, {"PICKUP_TICK_SLACK_S": H.PICKUP_TICK_SLACK_S,
                                  "PICKUP_CLOCK_SLACK_S": H.PICKUP_CLOCK_SLACK_S})
        self.assertEqual((H.PICKUP_TICK_SLACK_S, H.PICKUP_CLOCK_SLACK_S), (0.02, 1.0))
        self.assertEqual(tuple(re.findall(r'^- `"([a-z_]+)"`:', section, re.MULTILINE)), H.MISMATCH_NAMES)
        self.assertEqual(H.MISMATCH_NAMES, MISMATCH_NAMES)

    # ---- H5: no standard-library name newer than CPython 3.10

    @staticmethod
    def deny_list():
        return set(payload.PY311_NAMES) | set(PY311_DOCUMENTED)

    def test_names_no_standard_library_name_newer_than_python_310(self):
        """H5: the schnell image runs CPython 3.10, and build_payload's grammar check cannot see
        library names. Fails when the handler names an entry of payload.PY311_NAMES or of
        ARCHITECTURE's documented minimum."""
        source = HANDLER_PATH.read_text(encoding="utf-8")
        self.assertEqual(py311_lint(source, self.deny_list()), [])
        helper = getattr(payload, "py311_names_in", None)  # payload's own lint, when it offers one
        if helper is not None:
            self.assertEqual(helper(source), [])

    def test_the_lint_sees_every_form_of_a_newer_name(self):
        names = set(PY311_DOCUMENTED)
        cases = {
            "import tomllib": {"tomllib"},
            "from tomllib import loads": {"tomllib"},
            "import tomllib as toml\ntoml.loads('')": {"tomllib"},
            "import typing\nx = typing.Self": {"typing.Self"},
            "from typing import Self": {"typing.Self"},
            "from typing import Never as N": {"typing.Never"},
            "import typing as t\ndef f() -> t.LiteralString: ...": {"typing.LiteralString"},
            "import typing\ntyping.assert_never(1)\ntyping.reveal_type(1)": {"typing.assert_never", "typing.reveal_type"},
            "import datetime\nnow = datetime.datetime.now(datetime.UTC)": {"datetime.UTC"},
            "from datetime import UTC": {"datetime.UTC"},
            "import hashlib\nd = getattr(hashlib, 'file_digest')": {"hashlib.file_digest"},
            "import hashlib as h\nok = hasattr(h, 'file_digest')": {"hashlib.file_digest"},
            "raise ExceptionGroup('x', [ValueError()])": {"ExceptionGroup"},
            "class E(BaseExceptionGroup): pass": {"BaseExceptionGroup"},
            ("import asyncio\nasync def f():\n    async with asyncio.timeout(1):\n        pass\n"
             "    async with asyncio.TaskGroup() as g:\n        pass\n"): {"asyncio.timeout", "TaskGroup"},
            "import enum\nclass C(enum.StrEnum): pass": {"StrEnum"},
            "import sys\ne = sys.exception()": {"sys.exception"},
            "import contextlib\nwith contextlib.chdir('/'): pass": {"contextlib.chdir"},
            "from operator import call\ncall(len, 'x')": {"operator.call"},
            # names CPython 3.10 has, and names only in comments or strings
            "import typing\nx = typing.Optional[int]": set(),
            "import sys\nsys.exc_info()": set(),
            "import operator\noperator.add(1, 2)": set(),
            "from datetime import datetime\nx = datetime.now()": set(),
            "import time\nc = getattr(time, 'CLOCK_BOOTTIME', None)": set(),
            "# tomllib, typing.Self and except* only in a comment\nx = 'datetime.UTC'": set(),
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(set(py311_lint(source, names)), expected)

    def test_the_lint_sees_every_deny_listed_name(self):
        names = self.deny_list()
        for name in sorted(names - {"except*"}):
            module = name.rpartition(".")[0]
            source = f"import {module}\nx = {name}\n" if module else f"x = {name}\n"
            with self.subTest(name=name):
                self.assertIn(name, py311_lint(source, names))

    def test_the_lint_sees_exception_group_syntax(self):
        source = "try:\n    pass\nexcept* ValueError:\n    pass\n"
        if sys.version_info >= (3, 11):
            self.assertEqual(py311_lint(source, self.deny_list()), ["except*"])
        else:
            with self.assertRaises(SyntaxError):  # CPython 3.10 cannot even parse it
                py311_lint(source, self.deny_list())
        with self.assertRaises(SyntaxError):  # nor can build_payload's 3.10 grammar check
            ast.parse(source, feature_version=(3, 10))

    def test_documented_minimum_matches_architecture(self):
        line = next(line for line in ARCHITECTURE.splitlines() if "`PY311_NAMES`: the lint's deny-list" in line)
        listed = line.split("(at least", 1)[1].split(")", 1)[0]
        self.assertEqual(tuple(re.findall(r"`([^`]+)`", listed)), PY311_DOCUMENTED)

    def test_refresh_worker_matches_architecture(self):
        """HD1: the optional seventh top-level key, on the failure types the section names only."""
        line = next(line for line in ARCHITECTURE.splitlines()
                    if line.startswith('`"refresh_worker": true` appears as a seventh top-level key'))
        named = line.split("only on", 1)[1].split("outputs", 1)[0]
        self.assertEqual(tuple(re.findall(r"`([a-z_]+)`", named)), H.REFRESH_WORKER_FAILURE_TYPES)
        self.assertIn("it is not in `TOP_KEYS`", line)
        self.assertNotIn(H.REFRESH_WORKER_KEY, H.TOP_KEYS)

    def test_cuda_fault_exit_delay_equals_constants_read_with_ast(self):
        """The one sanctioned copy of a constant (ARCHITECTURE "constants.py", HD1): the handler
        cannot import s2zbench, so its module-level literal is read from the source."""
        values = [node.value.value for node in self.TREE.body
                  if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant)
                  and any(isinstance(t, ast.Name) and t.id == "CUDA_FAULT_EXIT_DELAY_S"
                          for t in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
        self.assertEqual(values, [constants.CUDA_FAULT_EXIT_DELAY_S])
        self.assertEqual(H.CUDA_FAULT_EXIT_DELAY_S, constants.CUDA_FAULT_EXIT_DELAY_S)
        self.assertEqual(H.CUDA_FAULT_EXIT_CODE, 1)  # os._exit(1), as the section says

    def test_failure_fields_match_architecture(self):
        line = next(line for line in ARCHITECTURE.splitlines() if line.startswith("`failure`, when set:"))
        self.assertEqual(tuple(re.findall(r'"([a-z_]+)"', line)), H.FAILURE_KEYS)
        self.assertEqual(set(H.FAILURE_KEYS), FAILURE_KEYS)
        self.assertEqual(int(re.search(r"at most (\d+) chars", line).group(1)), H.MESSAGE_MAX_CHARS)

    def test_failure_types_match_architecture(self):
        paragraph = ARCHITECTURE[ARCHITECTURE.index("**Failure types:**"):].split("`constants.FATAL_FAILURE_TYPES`", 1)[0]
        self.assertEqual(tuple(re.findall(r"`([a-z_]+)`", paragraph)), H.FAILURE_TYPES)
        self.assertLessEqual(constants.FATAL_FAILURE_TYPES, set(H.FAILURE_TYPES))

    def test_phases_match_architecture(self):
        section = ARCHITECTURE[ARCHITECTURE.index("**Start-up phases**"):ARCHITECTURE.index("**Refusal.**")]
        self.assertEqual(tuple(re.findall(r"^\d+\. `([a-z_]+)`", section, re.MULTILINE)), H.PHASE_ORDER)
        self.assertEqual(list(H.PHASE_ORDER), PHASES)
        self.assertEqual(list(H.REFUSAL_PHASES), REFUSAL_PHASES)

    def test_refusal_names_match_architecture(self):
        paragraph = ARCHITECTURE[ARCHITECTURE.index("**Refusal.**"):].split("\n", 1)[0]
        listed = paragraph.split("the process refuses:", 1)[1].split("any name starting", 1)[0]
        self.assertEqual(tuple(re.findall(r"`([A-Z_]+)`", listed)), H.REFUSED_NAMES)
        self.assertEqual(re.search(r"any name starting `([A-Z_]+)`", paragraph).group(1), H.REFUSED_PREFIX)


# --------------------------------------------------------------------------- end to end


class EndToEndTests(TempDirCase):
    """The handler shipped through build_payload and started by DECODER, as on a worker."""

    # The interpreter that runs DECODER, and the version it reports in proc.python. The CPython
    # 3.10 subclass below replaces both [H5].
    python = sys.executable
    python_version = "%d.%d.%d" % sys.version_info[:3]
    PROMPTS = [("a red lighthouse on a cliff", 1000), ("a bowl of lemons", 1001)]
    # One case per refusal rule; APP_INTERNAL_API_BASE refuses even when empty.
    REFUSAL_CASES = (
        ("APP_INTERNAL_API_BASE", ""),
        ("INTERNAL_API_SECRET", DUMMY),
        ("HF_TOKEN", DUMMY),
        ("HUGGING_FACE_HUB_TOKEN", DUMMY),
        ("RUNPOD_EXECUTION_BUDGET_S", DUMMY),
        (SECRET_NAME, DUMMY),
        ("MOCK_GENERATION", "1"),
    )

    @classmethod
    def setUpClass(cls):
        cls.built = payload.build_payload(HANDLER_PATH)

    def setUp(self):
        super().setUp()
        self.app = self.tmp / "app"
        shutil.copytree(FIXTURE_APP, self.app, ignore=shutil.ignore_patterns("__pycache__"))
        self.cwd = self.tmp / "cwd"  # not the app root: stubs must be found via sys.path[0]
        self.cwd.mkdir()
        self.model_dir = self.tmp / "models" / "stub"
        shard = write(self.model_dir / "transformer" / "diffusion_pytorch_model.safetensors", os.urandom(65536))
        os.symlink(shard, self.model_dir / "alias.safetensors")
        write(self.model_dir / "model_index.json", "{}")
        self.clf_dir = self.tmp / "models" / "classifier"
        write(self.clf_dir / "model.safetensors", os.urandom(16384))
        jobs = [gen_job(0, 0, self.PROMPTS[0][1]), gen_job(1, 1, self.PROMPTS[1][1]), noop_job(2)]
        jobs[0]["input"]["prompt"], jobs[1]["input"]["prompt"] = self.PROMPTS[0][0], self.PROMPTS[1][0]
        self.jobs_path = write(self.tmp / "jobs.json", json.dumps(jobs))
        self.out_path = self.tmp / "out.json"
        self.import_log = self.tmp / "imports.log"

    def run_handler(self, **extra_env):
        for leftover in (self.out_path, self.import_log):
            leftover.unlink(missing_ok=True)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "BENCH_HANDLER_B64": self.built.b64,
            "BENCH_APP_ROOT": str(self.app),
            "BENCH_RUN_ID": "run-test-0001",
            "BENCH_SALT_ID": "salt-test-id",
            "MODEL_ID": "stub/model-x",
            "HF_HUB_OFFLINE": "1",
            "MODEL_DIR": str(self.model_dir),
            "SAFETY_MODEL_DIR": str(self.clf_dir),
            "S2ZB_STUB_JOBS": str(self.jobs_path),
            "S2ZB_STUB_OUT": str(self.out_path),
            "S2ZB_STUB_IMPORT_LOG": str(self.import_log),
        }
        env.update(extra_env)
        cmd = payload.cmd_for("v2-nvidia")
        cmd[0] = self.python
        return subprocess.run(cmd, env=env, cwd=self.cwd, capture_output=True, text=True, timeout=120)

    def outputs(self):
        return json.loads(self.out_path.read_text(encoding="utf-8"))

    def imports(self):
        """Heavy stub modules the process imported or tried to import, in order."""
        return self.import_log.read_text(encoding="utf-8").split() if self.import_log.exists() else []

    @staticmethod
    def json_lines(text, kind):
        return [json.loads(line) for line in text.splitlines() if line.startswith('{"s2zb":"%s"' % kind)]

    def test_three_jobs_through_the_decoder(self):
        res = self.run_handler()
        self.assertEqual(res.returncode, 0, res.stderr)
        outs = self.outputs()
        self.assertEqual(len(outs), 3)
        first, second, noop = outs

        for out in outs:
            self.assertEqual(tuple(out), H.TOP_KEYS)  # no refresh_worker on a successful job
            self.assertNotIn("error", out)
            self.assertEqual(tuple(out["proc"]), H.PROC_KEYS)  # schema order survives the JSON trip
            self.assertEqual(tuple(out["job"]), H.JOB_KEYS)
            self.assertEqual(out["schema"], constants.JOB_SCHEMA)
            self.assertIsNone(out["failure"], out["failure"])
        self.assert_source_hash(outs)
        self.assert_identity_readings(outs)
        self.assertEqual([o["kind"] for o in outs], ["generate", "generate", "noop"])
        self.assertEqual([o["job"]["jobs_served_before"] for o in outs], [0, 1, 2])
        self.assertEqual([o["job"]["job_seq"] for o in outs], [0, 1, 2])
        self.assertEqual(len({o["proc"]["proc_uuid"] for o in outs}), 1)
        self.assertEqual(len({o["proc"]["pid"] for o in outs}), 1)
        self.assertEqual(self.imports(), ["runpod", "torch", "generator", "safety"])  # production order
        self.assertEqual(self.json_lines(res.stderr, "refusal"), [])

        # startup only on the first job a process serves
        self.assertEqual(set(first["startup"]), {"t0", "phases", "residency"})
        self.assertIsNone(second["startup"])
        self.assertIsNone(noop["startup"])
        self.assertEqual(set(first["startup"]["t0"]), {"wall", "mono", "boot"})

        # gaps between jobs
        self.assertIsNone(first["job"]["since_prev_job_end_s"])
        for prev, out in ((first, second), (second, noop)):
            self.assertGreaterEqual(out["job"]["since_prev_job_end_s"], 0.0)
            self.assertLessEqual(prev["job"]["end_wall"], out["job"]["pickup_wall"] + 1e-6)

        # images are hashed and measured, never returned
        blob = self.out_path.read_text(encoding="utf-8")
        for out, (prompt, seed) in zip((first, second), self.PROMPTS):
            png = b"\x89PNG\r\n\x1a\n" + b"STUB-IMAGE-BYTES" + f"{prompt}|{seed}".encode()
            self.assertEqual(out["job"]["png_sha256"], hashlib.sha256(png).hexdigest())
            self.assertEqual(out["job"]["png_bytes"], len(png))
            self.assertNotIn(base64.b64encode(png).decode("ascii"), blob)
            self.assertEqual((out["job"]["verdict"], out["job"]["score"]), ("passed", 0.0123))
            self.assertEqual(out["job"]["peak_reserved_gib"], 7.5)
            self.assertEqual((out["job"]["prompt_idx"], out["job"]["seed"]), (self.PROMPTS.index((prompt, seed)), seed))
        self.assertNotIn("STUB-IMAGE-BYTES", blob)
        self.assertNotIn("iVBORw0KGgo", blob)  # base64 of the PNG signature
        self.assertLess(len(blob), 20_000)
        self.assertEqual([o["job"]["first_inference"] for o in outs], [True, False, None])
        for key in NOOP_NULL_FIELDS:
            self.assertIsNone(noop["job"][key], key)

        # identity: versions, model, salted GPU hash, payload hash
        proc = first["proc"]
        self.assertEqual(proc["handler_sha256"], self.built.sha256)
        self.assertEqual((proc["torch"], proc["cuda"], proc["runpod_sdk"], proc["diffusers"]), ("0.0.0+stub", "12.8", "0.0.0+stub", None))
        self.assertEqual((proc["model_id"], proc["model_kind"], proc["output_size"]), ("stub/model-x", "text", [64, 32]))
        self.assertEqual((proc["gpu_name"], proc["gpu_total_mem_gib"]), ("Stub GPU 48GB", 48.0))
        self.assertEqual(proc["gpu_uuid_hash"], hashlib.sha256(b"salt-test-id:" + STUB_GPU_UUID.encode()).hexdigest()[:16])
        self.assertNotIn(STUB_GPU_UUID, blob)
        self.assertEqual(proc["python"], self.python_version)  # the interpreter really ran the handler
        self.assertEqual(proc["euid"], os.geteuid())
        if HAS_PROC:
            self.assertIsInstance(proc["proc_start_wall"], float)
            self.assertIsInstance(first["job"]["process_age_s"], float)
        else:  # macOS: every /proc-derived field is null, not an error
            for key in ("boot_id", "proc_start_wall", "proc_start_boot_s", "pid1_start_boot_s", "pid1_cmdline", "cap_eff", "fs_root", "fs_weights"):
                self.assertIsNone(proc[key], key)
            self.assertIsNone(first["job"]["process_age_s"])

        # residency over the stub weights: one shard (the symlink is the same inode) + classifier
        residency = first["startup"]["residency"]
        self.assertEqual((residency["files"], residency["bytes"], residency["errors"]), (1, 65536, 0))
        self.assertEqual(residency["owner_uids"], [os.geteuid()])
        if residency["resident_bytes"] is not None:
            self.assertTrue(0.0 <= residency["fraction"] <= 1.0)
            self.assertTrue(0.0 <= residency["classifier_fraction"] <= 1.0)
            self.assertTrue(residency["valid"], residency["reason"])

        # phases: production order (gpu_identity timed on its own), one stdout JSON line each,
        # identical to the startup block
        phases = first["startup"]["phases"]
        self.assertEqual([p["name"] for p in phases], PHASES)
        lines = self.json_lines(res.stdout, "phase")
        self.assertEqual([line["name"] for line in lines], PHASES)
        self.assertEqual({line["proc_uuid"] for line in lines}, {proc["proc_uuid"]})
        self.assertEqual([{k: line[k] for k in ("name", "start_wall", "end_wall", "dur_s")} for line in lines], phases)
        t0 = first["startup"]["t0"]
        self.assertLessEqual(t0["wall"], phases[0]["start_wall"] + 1e-6)
        for phase in phases:
            self.assertEqual(set(phase), {"name", "start_wall", "end_wall", "dur_s"})
            self.assertGreaterEqual(phase["dur_s"], 0.0)
            self.assertLessEqual(phase["start_wall"], phase["end_wall"])
        for a, b in zip(phases, phases[1:]):
            self.assertLessEqual(a["end_wall"], b["start_wall"] + 1e-6)
        self.assertEqual(phases[-1]["dur_s"], 0.0)  # "ready" is a moment
        self.assertLessEqual(phases[-1]["end_wall"], first["job"]["pickup_wall"] + 1e-6)

    def assert_source_hash(self, outs):
        """AD87 in a real process: every output carries the hash the decoder computed over the
        source it exec'd (BENCH_SRC_SHA256), which is build_payload's sha256: the hash the driver's
        output-identity rule [S16] compares, whatever the output's failure type."""
        self.assertTrue(outs)
        for out in outs:
            self.assertEqual(out["proc"]["handler_sha256"], self.built.sha256)

    def assert_identity_readings(self, outs):
        """HD2 in a real process: start_clock is read once, inside process_identity, and served
        with every job; every pickup re-reads the identity. One process on one host agrees with
        itself, so every check that ran passes. Without /proc and CLOCK_BOOTTIME (macOS) only the
        pid check can run and the other fields are null, never an error."""
        first = outs[0]
        phase = next(p for p in first["startup"]["phases"] if p["name"] == "process_identity")
        start_clock = first["proc"]["start_clock"]
        self.assertEqual(tuple(start_clock), START_CLOCK_KEYS)
        self.assertTrue(phase["start_wall"] - 1e-6 <= start_clock["wall"] <= phase["end_wall"] + 1e-6)
        walls = []
        for out in outs:
            self.assertEqual(out["proc"]["start_clock"], start_clock)
            identity = out["job"]["pickup_identity"]
            self.assertEqual(tuple(identity), PICKUP_IDENTITY_KEYS)
            self.assertEqual(identity["pid"], out["proc"]["pid"])
            self.assertEqual(identity["wall"], out["job"]["pickup_wall"])
            self.assertEqual(identity["mismatch"], [])
            self.assertEqual(H.identity_mismatch(out["proc"], identity), [])  # recomputable from the output
            walls.append(identity["wall"])
            if HAS_PROC:
                self.assertEqual(identity["boot_id"], out["proc"]["boot_id"])
                self.assertEqual(identity["proc_start_boot_s"], out["proc"]["proc_start_boot_s"])
                for value in (identity["boot_s"], identity["uptime_s"], start_clock["boot_s"], start_clock["uptime_s"]):
                    self.assertIsInstance(value, float)
            else:
                for key in ("boot_id", "proc_start_boot_s", "boot_s", "uptime_s"):
                    self.assertIsNone(identity[key], key)
                self.assertEqual((start_clock["boot_s"], start_clock["uptime_s"]), (None, None))
        self.assertEqual(walls, sorted(walls))
        self.assertLessEqual(start_clock["wall"], walls[0])

    def assert_refused(self, res, name):
        """A refusing process: runpod only, every job 'refused', no exit, names but no values.
        It skips process_identity, so start_clock is null and its pickup re-reads have nothing to
        compare with (mismatch null)."""
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.json_lines(res.stderr, "refusal"), [{"s2zb": "refusal", "names": [name]}])
        self.assertEqual(self.json_lines(res.stderr, "startup_error"), [])
        self.assertEqual(self.imports(), ["runpod"])  # never torch, generator or safety
        self.assertEqual([line["name"] for line in self.json_lines(res.stdout, "phase")], REFUSAL_PHASES)
        outs = self.outputs()
        self.assertEqual(len(outs), 3)
        proc_uuid = outs[0]["proc"]["proc_uuid"]
        for i, out in enumerate(outs):
            self.assertEqual(set(out), TOP_KEYS)
            self.assertNotIn("error", out)
            self.assertEqual(out["schema"], constants.JOB_SCHEMA)
            failure = out["failure"]
            self.assertEqual(set(failure), FAILURE_KEYS)
            self.assertEqual((failure["type"], failure["stage"]), ("refused", "safety_check"))
            self.assertIn(name, failure["message"])
            self.assertEqual((failure["proc_uuid"], failure["jobs_served_before"]), (proc_uuid, i))
            self.assertEqual(failure["end_wall"], out["job"]["end_wall"])
            # no identity scan beyond proc_uuid; the handler's own hash, so S16 knows the bench's refusal
            self.assertEqual({k for k, v in out["proc"].items() if v is not None}, {"proc_uuid", "handler_sha256"})
            self.assertEqual(tuple(out["proc"]), H.PROC_KEYS)
            self.assertIsNone(out["job"]["generate_s"])
            identity = out["job"]["pickup_identity"]
            self.assertEqual(tuple(identity), PICKUP_IDENTITY_KEYS)
            self.assertEqual(identity["wall"], out["job"]["pickup_wall"])
            self.assertIsNone(identity["mismatch"])
        self.assert_source_hash(outs)
        startup = outs[0]["startup"]
        self.assertEqual([p["name"] for p in startup["phases"]], REFUSAL_PHASES)
        self.assertIsNone(startup["residency"])
        self.assertEqual([o["startup"] for o in outs[1:]], [None, None])
        self.assertNotIn(DUMMY, res.stdout + res.stderr + self.out_path.read_text(encoding="utf-8"))

    def test_each_refusal_name_serves_refused_failures_without_torch_or_exit(self):
        for name, value in self.REFUSAL_CASES:
            with self.subTest(name=name):
                self.assert_refused(self.run_handler(**{name: value}), name)

    def test_refusal_without_runpod_exits_3(self):
        res = self.run_handler(HF_TOKEN=DUMMY, S2ZB_STUB_FAIL="import_runpod")
        self.assertEqual(res.returncode, 3, res.stderr)
        self.assertEqual(self.json_lines(res.stderr, "refusal"), [{"s2zb": "refusal", "names": ["HF_TOKEN"]}])
        self.assertEqual([line["stage"] for line in self.json_lines(res.stderr, "startup_error")], ["import_runpod"])
        self.assertEqual(self.imports(), ["runpod"])
        self.assertFalse(self.out_path.exists())
        self.assertNotIn(DUMMY, res.stdout + res.stderr)

    def test_mock_generation_runs_when_explicitly_allowed(self):
        res = self.run_handler(MOCK_GENERATION="1", BENCH_ALLOW_MOCK="1")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual([o["failure"] for o in self.outputs()], [None, None, None])

    def test_model_load_failure_is_served_as_failures_not_a_crash(self):
        res = self.run_handler(S2ZB_STUB_FAIL="model_load")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual([line["stage"] for line in self.json_lines(res.stderr, "startup_error")], ["model_load"])
        outs = self.outputs()
        self.assertEqual(len(outs), 3)
        for i, out in enumerate(outs):
            self.assertEqual(set(out), TOP_KEYS)
            self.assertNotIn("error", out)
            failure = out["failure"]
            self.assertEqual((failure["type"], failure["stage"]), ("startup_failed", "model_load"))
            self.assertEqual(set(failure), FAILURE_KEYS)
            self.assertEqual(failure["jobs_served_before"], i)
            # the stub names $MODEL_DIR in its message: the value is masked, the variable named
            self.assertIn("stub model failed to load from <env:MODEL_DIR>", failure["message"])
        self.assertNotIn(str(self.model_dir), res.stderr + self.out_path.read_text(encoding="utf-8"))
        names = [p["name"] for p in outs[0]["startup"]["phases"]]
        self.assertEqual(names, PHASES[: PHASES.index("model_load") + 1] + ["ready"])
        self.assertEqual(self.imports(), ["runpod", "torch", "generator"])
        self.assertEqual(outs[0]["proc"]["gpu_name"], "Stub GPU 48GB")  # gpu_identity ran before
        self.assert_source_hash(outs)  # a startup_failed output is still the bench's own [AD87]
        self.assert_identity_readings(outs)  # process_identity ran, so the re-reads have a cache

    def assert_retired_after(self, res, failure_type):
        """HD1 in a real process: the faulting job asks RunPod to refresh the worker, the jobs
        that follow fail fast with process_faulted, and the backstop exit is scheduled once,
        CUDA_FAULT_EXIT_DELAY_S after the answer. The stub SDK returns after the last job, and
        the daemon timer dies with the interpreter, so the process itself exits 0 here. The
        stub generator's own switch (S2ZB_STUB_FAIL=generate or generate_oom) makes generate()
        fail inside the job, as a GPU would."""
        self.assertEqual(res.returncode, 0, res.stderr)
        first, *later = self.outputs()
        self.assertEqual((first["failure"]["type"], first["failure"]["stage"]), (failure_type, "generate"))
        self.assertEqual(tuple(first), H.TOP_KEYS + ("refresh_worker",))
        self.assertIs(first["refresh_worker"], True)
        self.assertEqual([o["failure"]["type"] for o in later], ["process_faulted", "process_faulted"])
        for out in later:
            self.assertEqual(tuple(out), H.TOP_KEYS)
            self.assertEqual(out["failure"]["message"], first["failure"]["message"])
        self.assertEqual(self.json_lines(res.stdout, "exit_scheduled"),
                         [{"s2zb": "exit_scheduled", "code": 1, "delay_s": constants.CUDA_FAULT_EXIT_DELAY_S}])
        self.assertEqual(self.imports(), ["runpod", "torch", "generator", "safety"])  # start-up was clean
        self.assert_source_hash([first, *later])
        self.assert_identity_readings([first, *later])

    def test_a_cuda_fault_asks_for_a_refresh_and_schedules_the_backstop_exit(self):
        self.assert_retired_after(self.run_handler(S2ZB_STUB_FAIL="generate"), "cuda_fault")

    def test_cuda_out_of_memory_also_retires_the_worker(self):
        self.assert_retired_after(self.run_handler(S2ZB_STUB_FAIL="generate_oom"), "cuda_oom")

    def assert_last_resort_shape(self, out):
        """Every key of every block, in schema order, and the decoder's hash in proc [AD87]."""
        self.assertEqual(tuple(out), H.TOP_KEYS)  # never refresh_worker
        self.assertNotIn("error", out)
        self.assertEqual(out["schema"], constants.JOB_SCHEMA)
        self.assertEqual(tuple(out["proc"]), H.PROC_KEYS)
        self.assertEqual(tuple(out["job"]), H.JOB_KEYS)
        self.assertEqual(tuple(out["failure"]), H.FAILURE_KEYS)
        self.assertIsNone(out["startup"])
        self.assertEqual({k for k, v in out["proc"].items() if v is not None}, {"handler_sha256"})
        self.assert_source_hash([out])

    def test_a_job_before_start_up_has_finished_is_not_ready_and_carries_the_source_hash(self):
        """AD87 through the decoder: a job that reaches handle() before start-up has finished (the
        stub SDK's S2ZB_STUB_SERVE=unstarted empties the handler's process slot for the calls) is
        answered not_ready by a stand-in that knows only the source's own hash, so the driver's
        output-identity rule [S16] recognises the bench's answer and not_ready follows its own path."""
        res = self.run_handler(S2ZB_STUB_SERVE="unstarted")
        self.assertEqual(res.returncode, 0, res.stderr)
        outs = self.outputs()
        self.assertEqual(len(outs), 3)
        for out in outs:
            self.assert_last_resort_shape(out)
            failure = out["failure"]
            self.assertEqual((failure["type"], failure["stage"]), ("not_ready", "startup"))
            self.assertEqual(failure["message"], "start-up has not finished")
            self.assertEqual(failure["jobs_served_before"], 0)  # a fresh stand-in answers each call
            self.assertEqual(failure["pickup_wall"], out["job"]["pickup_wall"])
            self.assertIsNone(failure["proc_uuid"])
            identity = out["job"]["pickup_identity"]
            self.assertEqual(tuple(identity), PICKUP_IDENTITY_KEYS)
            self.assertEqual(identity["wall"], out["job"]["pickup_wall"])
            self.assertIsNone(identity["mismatch"])  # the stand-in cached no identity: no check ran
        self.assertNotIn(H.REFRESH_WORKER_KEY, json.dumps(outs))
        self.assertNotIn("not_ready", constants.FATAL_FAILURE_TYPES)  # judged by its own path
        self.assertEqual(self.imports(), ["runpod", "torch", "generator", "safety"])  # start-up itself ran

    def test_the_bare_handler_bug_shape_carries_the_source_hash_and_the_pickup_wall(self):
        """AD87 through the decoder: when even the handler_bug report fails (the stub SDK's
        S2ZB_STUB_SERVE=broken takes the process's identity block away), every job still gets a
        well-formed output: the bare handler_bug shape, with the source's own hash, so the driver
        stops on the fatal type and not with handler_mismatch, and the pickup time it knew."""
        res = self.run_handler(S2ZB_STUB_SERVE="broken")
        self.assertEqual(res.returncode, 0, res.stderr)
        outs = self.outputs()
        self.assertEqual(len(outs), 3)
        walls = []
        for out in outs:
            self.assert_last_resort_shape(out)
            self.assertIsNone(out["kind"])
            wall = out["job"]["pickup_wall"]
            self.assertIsInstance(wall, float)
            self.assertEqual({k for k, v in out["job"].items() if v is not None}, {"pickup_wall"})
            self.assertEqual({k: v for k, v in out["failure"].items() if v is not None},
                             {"type": "handler_bug", "stage": "handle", "pickup_wall": wall})
            walls.append(wall)
        self.assertEqual(walls, sorted(walls))
        ready = next(line for line in self.json_lines(res.stdout, "phase") if line["name"] == "ready")
        self.assertLessEqual(ready["end_wall"], walls[0] + 1e-6)  # picked up after start-up
        self.assertIn("handler_bug", constants.FATAL_FAILURE_TYPES)

    def test_the_backstop_exit_ends_a_real_process(self):
        """HD1's backstop on this interpreter: schedule_exit's daemon timer calls os._exit."""
        code = (
            "import importlib.util, sys, time\n"
            f"spec = importlib.util.spec_from_file_location('h', {str(HANDLER_PATH)!r})\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(m)\n"
            "m.schedule_exit(7, 0.1)\n"
            "time.sleep(30)\n"
        )
        # -B: loading the handler as a file must not leave bytecode in handler/__pycache__
        res = subprocess.run([self.python, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=25,
                             env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
        self.assertEqual(res.returncode, 7, res.stderr)
        self.assertEqual(self.json_lines(res.stdout, "exit_scheduled"), [{"s2zb": "exit_scheduled", "code": 7, "delay_s": 0.1}])

    def test_cuda_init_failure_skips_gpu_identity(self):
        res = self.run_handler(S2ZB_STUB_FAIL="cuda_init")
        self.assertEqual(res.returncode, 0, res.stderr)
        outs = self.outputs()
        self.assertEqual({(o["failure"]["type"], o["failure"]["stage"]) for o in outs}, {("startup_failed", "cuda_init")})
        self.assertEqual([p["name"] for p in outs[0]["startup"]["phases"]],
                         PHASES[: PHASES.index("cuda_init") + 1] + ["ready"])
        self.assertIsNone(outs[0]["proc"]["gpu_uuid_hash"])
        self.assertEqual(self.imports(), ["runpod", "torch"])
        self.assert_source_hash(outs)

    def test_runpod_import_failure_exits_non_zero(self):
        res = self.run_handler(S2ZB_STUB_FAIL="import_runpod")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn('"stage":"import_runpod"', res.stderr)
        self.assertFalse(self.out_path.exists())
        self.assertEqual(self.imports(), ["runpod"])


class EndToEndUnderPython310Tests(EndToEndTests):
    """H5: every end-to-end test again, with CPython 3.10 in place of sys.executable. The schnell
    image runs apt CPython 3.10, and the grammar check of build_payload cannot see what only a real
    3.10 shows (library names, runtime behaviour). The interpreter is payload.find_python310(None,
    $HOME), the uv-managed one plan's gate also finds; every test skips, naming the reason, on a
    machine without one."""

    @classmethod
    def setUpClass(cls):
        python = payload.find_python310(None, os.environ.get("HOME", ""))
        if python is None:
            raise unittest.SkipTest(
                "no CPython 3.10 on this machine: payload.find_python310(None, $HOME) found no "
                "~/.local/share/uv/python/cpython-3.10*/bin/python3.10, so the H5 end-to-end run under 3.10 is skipped"
            )
        version = interpreter_version(python)
        if not version.startswith("3.10."):
            raise AssertionError(f"payload.find_python310 returned an interpreter that reports Python {version}")
        cls.python, cls.python_version = python, version
        super().setUpClass()


if __name__ == "__main__":
    unittest.main()

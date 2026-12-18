import base64
import copy
import errno
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from s2zbench import clock, constants, jsonl, keys

ROOT = Path(__file__).resolve().parent.parent
RUN_ID = "e1-schnell-20261206T120000Z"
ENDPOINT = "ep-placeholder"  # never a real id
T_WALL = 1_765_000_123.5
F_FULLFSYNC_SENTINEL = 12345  # a stand-in platform's constant: the code must pass the module's value through


class JsonlTests(unittest.TestCase):
    def test_append_and_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            log = jsonl.JsonlLog(os.path.join(d, "a", "log.jsonl"))
            log.append({"b": 2, "a": 1})
            log.append({"x": "y"})
            self.assertEqual(list(log), [{"a": 1, "b": 2}, {"x": "y"}])

    def test_truncated_last_line_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "log.jsonl")
            with open(p, "w") as fh:
                fh.write('{"a":1}\n{"b":')
            self.assertEqual(list(jsonl.read_jsonl(p)), [{"a": 1}])

    def test_corrupt_middle_line_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "log.jsonl")
            with open(p, "w") as fh:
                fh.write('{"a":1}\nnot json\n{"b":2}\n')
            with self.assertRaises(Exception):
                list(jsonl.read_jsonl(p))

    def test_ordinary_appends_keep_os_fsync(self):
        # C1x: only ledger, state, pending-create and submit_intent writes pay for F_FULLFSYNC;
        # every other event keeps v0.4's os.fsync, so the run loop's frequent polls stay cheap.
        platform = types.SimpleNamespace(fcntl=mock.Mock(), F_FULLFSYNC=F_FULLFSYNC_SENTINEL)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jsonl, "_fcntl", platform), \
                mock.patch.object(jsonl.os, "fsync") as fsync:
            log = jsonl.JsonlLog(os.path.join(d, "events.jsonl"))
            log.append({"type": "workers"})
            self.assertEqual(list(log), [{"type": "workers"}])
        self.assertEqual(fsync.call_count, 1)
        platform.fcntl.assert_not_called()

    def test_jsonl_imports_only_the_standard_library(self):
        # jsonl runs in the key-holding process (ARCHITECTURE principle 5); start it as bin/s2zb
        # does: -I -S, with the repository appended after the standard library.
        code = ("import sys; sys.path.append(sys.argv[1]); import s2zbench.jsonl; "
                "print(sorted({m.split('.')[0] for m in sys.modules}"
                " - set(sys.stdlib_module_names) - {'s2zbench', '__main__'}))")
        out = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(ROOT)],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


class FullFsyncTests(unittest.TestCase):
    """C1x: fcntl F_FULLFSYNC where the platform has it, else os.fsync; errors never downgraded."""

    HAS_F_FULLFSYNC = jsonl._fcntl is not None and hasattr(jsonl._fcntl, "F_FULLFSYNC")

    def test_calls_f_fullfsync_once_and_not_fsync_where_the_platform_has_it(self):
        platform = types.SimpleNamespace(fcntl=mock.Mock(return_value=0), F_FULLFSYNC=F_FULLFSYNC_SENTINEL)
        with mock.patch.object(jsonl, "_fcntl", platform), mock.patch.object(jsonl.os, "fsync") as fsync:
            self.assertIsNone(jsonl.full_fsync(7))
        platform.fcntl.assert_called_once_with(7, F_FULLFSYNC_SENTINEL)
        fsync.assert_not_called()

    def test_falls_back_to_os_fsync_where_fcntl_has_no_f_fullfsync(self):
        platform = types.SimpleNamespace(fcntl=mock.Mock())  # Linux: fcntl exists, F_FULLFSYNC does not
        with mock.patch.object(jsonl, "_fcntl", platform), mock.patch.object(jsonl.os, "fsync") as fsync:
            self.assertIsNone(jsonl.full_fsync(7))
        fsync.assert_called_once_with(7)
        platform.fcntl.assert_not_called()

    def test_falls_back_to_os_fsync_without_an_fcntl_module(self):
        with mock.patch.object(jsonl, "_fcntl", None), mock.patch.object(jsonl.os, "fsync") as fsync:
            jsonl.full_fsync(7)
        fsync.assert_called_once_with(7)

    def test_an_f_fullfsync_error_propagates_and_is_never_downgraded_to_fsync(self):
        # Fail closed: a write that cannot be flushed through the drive cache must fail, not
        # quietly fall back to the weaker os.fsync that PROTOCOL.md's durability claim rules out.
        failing = mock.Mock(side_effect=OSError(errno.ENOTSUP, "F_FULLFSYNC not supported"))
        platform = types.SimpleNamespace(fcntl=failing, F_FULLFSYNC=F_FULLFSYNC_SENTINEL)
        with mock.patch.object(jsonl, "_fcntl", platform), mock.patch.object(jsonl.os, "fsync") as fsync:
            with self.assertRaises(OSError) as cm:
                jsonl.full_fsync(7)
        self.assertEqual(cm.exception.errno, errno.ENOTSUP)
        failing.assert_called_once_with(7, F_FULLFSYNC_SENTINEL)
        fsync.assert_not_called()

    def test_an_os_fsync_error_propagates_on_the_fallback(self):
        with mock.patch.object(jsonl, "_fcntl", None), \
                mock.patch.object(jsonl.os, "fsync", side_effect=OSError(errno.EIO, "I/O error")):
            with self.assertRaises(OSError) as cm:
                jsonl.full_fsync(7)
        self.assertEqual(cm.exception.errno, errno.EIO)

    def test_accepts_an_object_with_fileno_as_os_fsync_does(self):
        holder = types.SimpleNamespace(fileno=lambda: 9)
        for platform, called in ((types.SimpleNamespace(fcntl=mock.Mock(), F_FULLFSYNC=F_FULLFSYNC_SENTINEL), "fcntl"),
                                 (None, "fsync")):
            with self.subTest(called=called), mock.patch.object(jsonl, "_fcntl", platform), \
                    mock.patch.object(jsonl.os, "fsync") as fsync:
                jsonl.full_fsync(holder)
                if called == "fcntl":
                    platform.fcntl.assert_called_once_with(9, F_FULLFSYNC_SENTINEL)
                    fsync.assert_not_called()
                else:
                    fsync.assert_called_once_with(9)

    @unittest.skipUnless(HAS_F_FULLFSYNC, "the platform has no F_FULLFSYNC (macOS only)")
    def test_the_real_call_on_macos_is_f_fullfsync(self):
        real = jsonl._fcntl.fcntl
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "state.json"), "w", encoding="utf-8") as fh:
                fh.write("{}\n")
                fh.flush()
                with mock.patch.object(jsonl._fcntl, "fcntl", wraps=real) as spy, \
                        mock.patch.object(jsonl.os, "fsync") as fsync:
                    jsonl.full_fsync(fh.fileno())
                spy.assert_called_once_with(fh.fileno(), jsonl._fcntl.F_FULLFSYNC)
                fsync.assert_not_called()

    def test_flushes_a_real_file_a_file_object_and_a_directory(self):
        # guards.write_json_atomic flushes the temporary file, then the directory that holds the
        # rename (the state-file text: F_FULLFSYNC); both must work on this platform.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ledger.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('{"runs": []}\n')
                fh.flush()
                jsonl.full_fsync(fh.fileno())
                jsonl.full_fsync(fh)
            fd = os.open(d, os.O_RDONLY)
            try:
                jsonl.full_fsync(fd)
            finally:
                os.close(fd)
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), '{"runs": []}\n')

    def test_a_descriptor_that_cannot_be_flushed_raises(self):
        # A pipe: F_FULLFSYNC answers EBADF on macOS and os.fsync EINVAL on Linux; neither is swallowed.
        r, w = os.pipe()
        try:
            with self.assertRaises(OSError):
                jsonl.full_fsync(w)
        finally:
            os.close(r)
            os.close(w)


def _event(seq: int, type_: str, **fields):
    return {"type": type_, "t_wall": 1_765_000_000.0 + seq, "t_mono": float(seq), "run_id": RUN_ID,
            "seq": seq, **fields}


class BeforeMarkerTests(unittest.TestCase):
    """T5, M14: a run's own events end at its first recovery_start."""

    @staticmethod
    def crashed_run():
        """The run's own process wrote `own`, then died; `teardown --run` wrote `recovery`."""
        own = [
            _event(1, "run_start", arm="E1", model="schnell"),
            _event(2, "endpoint_created", endpoint_id=ENDPOINT, name="s2zb-e1-schnell-202612061200-abcdef"),
            _event(3, "marker", marker_id="M1", reason="balance_drop", account_label="acct1", detail=""),
            _event(4, "submit_intent", job_seq=1, episode=0, role="start", attempt=1, submit_wall=1_765_000_004.0,
                   policy={"ttl": 3_300_000, "executionTimeout": 900_000}),
            _event(5, "workers", endpoint_id=ENDPOINT, http_status=200, phase="run", t_recv=1_765_000_005.0),
        ]
        recovery = [
            _event(6, "recovery_start", command="teardown", accept_vanished=False, accept_identity=False,
                   state_status="running", ledger_status="running"),
            _event(7, "workers", endpoint_id=ENDPOINT, http_status=200, phase="drain", t_recv=1_765_000_007.0),
            _event(8, "deviation", kind="account_mismatch", detail="unreadable"),
            _event(9, "teardown", endpoint_id=ENDPOINT, deleted=True, proof="delete_404_relist"),
            _event(10, "endpoint_deleted", endpoint_id=ENDPOINT, deleted_wall=1_765_000_010.0,
                   proof="delete_404_relist"),
            _event(11, "marker", marker_id="M2", reason="teardown_incomplete", account_label="acct1", detail=""),
            _event(12, "run_end", status="error"),
        ]
        return own, recovery

    def test_keeps_only_the_events_before_the_first_recovery_start(self):
        own, recovery = self.crashed_run()
        self.assertEqual(jsonl.before_marker(own + recovery), own)

    def test_a_marker_event_is_not_the_recovery_marker(self):
        # `marker` events (stop-everything markers) are ordinary events here: the cut is only at
        # recovery_start, and marker readers read the whole file themselves.
        own, recovery = self.crashed_run()
        cut = jsonl.before_marker(own + recovery)
        self.assertEqual([e["marker_id"] for e in cut if e["type"] == "marker"], ["M1"])

    def test_returns_every_event_in_a_new_list_when_there_is_no_marker(self):
        own, _ = self.crashed_run()
        cut = jsonl.before_marker(own)
        self.assertEqual(cut, own)
        self.assertIsNot(cut, own)

    def test_cuts_at_the_first_of_several_markers(self):
        # A second `teardown --run` appends another recovery_start; the run's own events end at the first.
        own, recovery = self.crashed_run()
        again = [_event(13, "recovery_start", command="teardown", accept_vanished=True, accept_identity=False,
                        state_status="error", ledger_status="error"), _event(14, "teardown", endpoint_id=ENDPOINT)]
        self.assertEqual(jsonl.before_marker(own + recovery + again), own)

    def test_a_marker_first_or_no_events_leave_nothing(self):
        _, recovery = self.crashed_run()
        self.assertEqual(jsonl.before_marker(recovery), [])
        self.assertEqual(jsonl.before_marker([]), [])

    def test_events_come_back_unchanged_and_in_order(self):
        own, recovery = self.crashed_run()
        events = own + recovery
        before = copy.deepcopy(events)
        cut = jsonl.before_marker(events)
        self.assertEqual(len(cut), len(own))
        for kept, original in zip(cut, own):
            self.assertIs(kept, original)
        self.assertEqual(events, before)

    def test_reads_an_iterator_only_up_to_the_marker(self):
        own, recovery = self.crashed_run()
        read = []

        def stream():
            for event in own + recovery:
                read.append(event["seq"])
                yield event

        self.assertEqual(jsonl.before_marker(stream()), own)
        self.assertEqual(read, [1, 2, 3, 4, 5, 6])

    def test_only_a_mapping_whose_type_is_the_marker_cuts(self):
        not_markers = [["recovery_start"], "recovery_start", None, {"kind": "recovery_start"},
                       {"type": "Recovery_Start"}, {"type": "recovery_start "}, {"type": None}]
        marker = types.MappingProxyType({"type": "recovery_start", "seq": 9})
        events = not_markers + [marker, {"type": "teardown"}]
        cut = jsonl.before_marker(events)
        self.assertEqual(cut, not_markers)
        for kept, original in zip(cut, not_markers):
            self.assertIs(kept, original)

    def test_another_event_type_can_be_the_marker(self):
        own, recovery = self.crashed_run()
        events = own + recovery
        self.assertEqual(jsonl.before_marker(events, "endpoint_deleted"), events[:9])
        self.assertEqual(jsonl.before_marker(events, marker="run_start"), [])

    def test_the_marker_must_be_a_non_empty_string(self):
        # Without this check, "" or None would cut at a malformed event whose type is "" or null.
        events = [{"type": ""}, {"type": None}, {"type": "run_start"}]
        for bad in ("", None, 5, b"recovery_start"):
            with self.subTest(marker=bad), self.assertRaises(ValueError):
                jsonl.before_marker(events, bad)

    def test_cuts_a_crashed_runs_events_file_while_whole_file_readers_keep_their_events(self):
        # Over a real file: labels, windows, the bound and the analysis read
        # before_marker(read_jsonl(path)); endpoint_deleted, marker and deviation readers read it whole.
        own, recovery = self.crashed_run()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "raw", RUN_ID, "events.jsonl")
            log = jsonl.JsonlLog(path)
            for event in own + recovery:
                log.append(event)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write('{"type": "workers", "se')  # a torn tail after the marker is still skipped
            self.assertEqual(jsonl.before_marker(jsonl.read_jsonl(path)), own)
            whole = list(jsonl.read_jsonl(path))
        self.assertEqual(whole, own + recovery)
        self.assertEqual([e["seq"] for e in whole if e["type"] == "endpoint_deleted"], [10])
        self.assertEqual([e["seq"] for e in whole if e["type"] in ("marker", "deviation")], [3, 8, 11])


class DurableAppendTests(unittest.TestCase):
    """C1x: `submit_intent` is appended with F_FULLFSYNC (durable=True); other events keep os.fsync."""

    def test_durable_appends_use_full_fsync_and_not_os_fsync(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jsonl, "full_fsync") as full, \
                mock.patch.object(jsonl.os, "fsync") as fsync:
            log = jsonl.JsonlLog(os.path.join(d, "events.jsonl"))
            log.append({"type": "submit_intent", "job_seq": 1}, durable=True)
            self.assertEqual(list(log), [{"job_seq": 1, "type": "submit_intent"}])
        self.assertEqual(full.call_count, 1)
        self.assertIsInstance(full.call_args.args[0], int)
        fsync.assert_not_called()

    def test_the_default_stays_os_fsync(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(jsonl, "full_fsync") as full, \
                mock.patch.object(jsonl.os, "fsync") as fsync:
            jsonl.JsonlLog(os.path.join(d, "events.jsonl")).append({"type": "workers"}, durable=False)
        full.assert_not_called()
        self.assertEqual(fsync.call_count, 1)

    def test_a_durable_append_really_flushes_on_this_platform(self):
        with tempfile.TemporaryDirectory() as d:
            log = jsonl.JsonlLog(os.path.join(d, "events.jsonl"))
            log.append({"type": "submit_intent"}, durable=True)
            log.append({"type": "submit"})
            self.assertEqual([e["type"] for e in log], ["submit_intent", "submit"])

    def test_durable_must_be_a_bool_and_is_keyword_only(self):
        with tempfile.TemporaryDirectory() as d:
            log = jsonl.JsonlLog(os.path.join(d, "events.jsonl"))
            with self.assertRaises(TypeError):
                log.append({"type": "x"}, True)  # type: ignore[misc]
            with self.assertRaises(TypeError):
                log.append({"type": "x"}, durable=1)  # type: ignore[arg-type]
            self.assertEqual(list(log), [])


class RepairTailTests(unittest.TestCase):
    """L3: the next writer, under the run lock, completes a torn last line or moves it to `.torn`."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "events.jsonl"
        self.sidecar = Path(self.dir.name) / "events.jsonl.torn"

    def write(self, data: bytes) -> None:
        self.path.write_bytes(data)

    def sidecar_records(self) -> list[tuple[dict, bytes]]:
        lines = self.sidecar.read_bytes().split(b"\n")
        self.assertEqual(lines[-1], b"")
        return [(json.loads(lines[i]), base64.b64decode(lines[i + 1], validate=True)) for i in range(0, len(lines) - 1, 2)]

    def test_nothing_to_do(self):
        self.assertEqual(jsonl.repair_tail(self.path), jsonl.TailRepair("none", 0, 0))
        self.assertFalse(self.path.exists())  # a missing file is not created
        self.write(b"")
        self.assertEqual(jsonl.repair_tail(self.path), jsonl.TailRepair("none", 0, 0))
        self.write(b'{"a":1}\n{"b":2}\n')
        self.assertEqual(jsonl.repair_tail(self.path), jsonl.TailRepair("none", 16, 0))
        self.assertFalse(jsonl.repair_tail(self.path).acted)
        self.assertFalse(self.sidecar.exists())

    def test_a_whole_record_without_its_newline_is_terminated(self):
        record = b'{"type":"submit_intent","job_seq":3}'
        self.write(b'{"a":1}\n' + record)
        result = jsonl.repair_tail(self.path)
        self.assertEqual(result, jsonl.TailRepair("terminated", 8, len(record)))
        self.assertTrue(result.acted)
        self.assertEqual(self.path.read_bytes(), b'{"a":1}\n{"type":"submit_intent","job_seq":3}\n')
        self.assertFalse(self.sidecar.exists())
        jsonl.JsonlLog(self.path).append({"c": 3})
        self.assertEqual(list(jsonl.read_jsonl(self.path)), [{"a": 1}, {"type": "submit_intent", "job_seq": 3},
                                                             {"c": 3}])

    def test_a_record_cut_short_is_moved_to_the_sidecar_then_cut_off(self):
        fragment = '{"type":"workers","t_recv":17650'.encode()
        self.write(b'{"a":1}\n' + fragment)
        result = jsonl.repair_tail(self.path, t_wall=T_WALL)
        self.assertEqual(result, jsonl.TailRepair("moved", 8, len(fragment)))
        self.assertEqual(self.path.read_bytes(), b'{"a":1}\n')
        self.assertEqual(self.sidecar_records(), [({"offset": 8, "bytes": len(fragment), "t_wall": T_WALL}, fragment)])
        self.assertEqual(self.sidecar.read_bytes().split(b"\n")[0],
                         b'{"offset":8,"bytes":%d,"t_wall":%r}' % (len(fragment), T_WALL))
        jsonl.JsonlLog(self.path).append({"b": 2})
        self.assertEqual(list(jsonl.read_jsonl(self.path)), [{"a": 1}, {"b": 2}])
        self.assertEqual(jsonl.repair_tail(self.path), jsonl.TailRepair("none", 16, 0))  # idempotent

    def test_only_one_json_object_is_terminated(self):
        for fragment in (b"[1, 2]", b"42", b'"text"', b"null", b'{"a":1} {"b":2}', b"   ", b'{"a":1', b"\xff\xfe{}",
                         b'{"a":"caf\xc3'):
            with self.subTest(fragment=fragment):
                self.write(b'{"ok":true}\n' + fragment)
                if self.sidecar.exists():
                    self.sidecar.unlink()
                self.assertEqual(jsonl.repair_tail(self.path, t_wall=T_WALL).action, "moved")
                self.assertEqual(self.path.read_bytes(), b'{"ok":true}\n')
                self.assertEqual(self.sidecar_records()[0][1], fragment)

    def test_a_file_that_is_one_torn_line(self):
        self.write(b'{"type":"run_st')
        self.assertEqual(jsonl.repair_tail(self.path, t_wall=T_WALL), jsonl.TailRepair("moved", 0, 15))
        self.assertEqual(self.path.read_bytes(), b"")

    def test_a_torn_line_longer_than_one_block_with_no_newline_at_all(self):
        torn = b'{"type":"workers","rows":"' + b"z" * (2 * jsonl._SCAN_BLOCK + 17)
        self.write(torn)
        self.assertEqual(jsonl.repair_tail(self.path, t_wall=T_WALL), jsonl.TailRepair("moved", 0, len(torn)))
        self.assertEqual(self.path.read_bytes(), b"")
        self.assertEqual(self.sidecar_records()[0][1], torn)

    def test_the_sidecar_is_append_only(self):
        self.write(b'{"a":1}\n{"x')
        jsonl.repair_tail(self.path, t_wall=T_WALL)
        self.path.write_bytes(self.path.read_bytes() + b"garbage\xff")
        jsonl.repair_tail(self.path, t_wall=T_WALL + 1)
        self.assertEqual([(h["offset"], body) for h, body in self.sidecar_records()],
                         [(8, b'{"x'), (8, b"garbage\xff")])

    def test_the_last_newline_is_found_beyond_one_read_block(self):
        body = b"".join(json.dumps({"i": i, "pad": "x" * 200}).encode() + b"\n" for i in range(600))
        torn = b'{"i":600,"pad":"' + b"y" * 100_000
        self.write(body + torn)
        self.assertGreater(len(torn), jsonl._SCAN_BLOCK)
        self.assertEqual(jsonl.repair_tail(self.path, t_wall=T_WALL), jsonl.TailRepair("moved", len(body), len(torn)))
        self.assertEqual(self.path.read_bytes(), body)

    def test_the_sidecar_is_flushed_before_the_log_is_cut(self):
        self.write(b'{"a":1}\n{"x')
        order = []
        real_fsync = os.fsync

        def spy_fsync(fd):
            order.append(("fsync", fd))
            return real_fsync(fd)

        real_open = open

        class Spy:
            def __init__(self, fh):
                self.fh = fh

            def __getattr__(self, name):
                return getattr(self.fh, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return self.fh.__exit__(*exc)

            def truncate(self, size):
                order.append(("truncate", size))
                return self.fh.truncate(size)

        def spy_open(path, mode="r", *args, **kwargs):
            fh = real_open(path, mode, *args, **kwargs)
            return Spy(fh) if str(path) == str(self.path) and mode == "r+b" else fh

        with mock.patch.object(jsonl.os, "fsync", side_effect=spy_fsync), \
                mock.patch("builtins.open", side_effect=spy_open):
            jsonl.repair_tail(self.path, t_wall=T_WALL)
        kinds = [kind for kind, _ in order]
        self.assertEqual(kinds, ["fsync", "fsync", "truncate", "fsync"])  # sidecar, its folder, cut, log

    def test_a_failing_sidecar_write_leaves_the_log_untouched(self):
        self.write(b'{"a":1}\n{"x')
        with mock.patch.object(jsonl.os, "fsync", side_effect=OSError(errno.EIO, "I/O error")):
            with self.assertRaises(OSError):
                jsonl.repair_tail(self.path, t_wall=T_WALL)
        self.assertEqual(self.path.read_bytes(), b'{"a":1}\n{"x')

    def test_the_stamp_must_be_finite(self):
        self.write(b'{"a":1}\n{"x')
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                jsonl.repair_tail(self.path, t_wall=bad)
        self.assertEqual(self.path.read_bytes(), b'{"a":1}\n{"x')

    def test_the_default_stamp_is_the_wall_clock(self):
        self.write(b"{")
        before = time.time()
        jsonl.repair_tail(self.path)
        (header, _), = self.sidecar_records()
        self.assertGreaterEqual(header["t_wall"], before)

    def test_torn_sidecars_lists_the_run_folders_sidecars(self):
        run_dir = Path(self.dir.name)
        self.assertEqual(jsonl.torn_sidecars(run_dir), [])
        (run_dir / "api.jsonl.torn").write_bytes(b"x")
        self.write(b"{")
        jsonl.repair_tail(self.path, t_wall=T_WALL)
        (run_dir / "folder.torn").mkdir()
        self.assertEqual(jsonl.torn_sidecars(run_dir), [run_dir / "api.jsonl.torn", self.sidecar])
        self.assertEqual(jsonl.torn_sidecars(run_dir / "missing"), [])


class ClockTests(unittest.TestCase):
    def test_iso_round_trip(self):
        t = 1765359001.123
        self.assertAlmostEqual(clock.parse_utc_iso(clock.utc_iso(t)), t, places=3)
        self.assertTrue(clock.utc_iso(t).endswith("Z"))

    def test_sleep_detector_quiet(self):
        det = clock.SleepDetector(threshold_s=5.0)
        time.sleep(0.01)
        self.assertEqual(det.check(), 0.0)

    def test_sleep_until_past_target_returns_immediately(self):
        self.assertEqual(clock.sleep_until(time.time() - 1), 0.0)

    def test_sleep_detector_and_sleep_until_follow_an_injected_clock(self):
        fc = clock.FakeClock(start=100.0)
        det = clock.SleepDetector(threshold_s=5.0, clock=fc)
        self.assertEqual(clock.sleep_until(160.0, det, step_s=30.0, clock=fc), 0.0)
        self.assertEqual(fc.time(), 160.0)
        fc.host_sleep(600.0)
        self.assertEqual(det.check(), 600.0)
        self.assertEqual(det.check(), 0.0)

    def test_fake_clock_advances_and_notifies(self):
        fc = clock.FakeClock(start=100.0)
        seen = []
        fc.on_advance(seen.append)
        fc.sleep(3600)
        self.assertEqual(fc.time(), 3700.0)
        self.assertEqual(seen, [3700.0])
        fc.sleep(0)
        self.assertEqual(seen, [3700.0])


class JumpTests(unittest.TestCase):
    """S15: a Jump is what the wall clock did against the monotonic clock: sleep or a backward step."""

    def test_defaults_truthiness_and_addition(self):
        self.assertEqual(clock.Jump(), clock.Jump(0.0, 0.0))
        self.assertFalse(clock.Jump())
        self.assertTrue(clock.Jump(slept_s=6.0))
        self.assertTrue(clock.Jump(stepped_back_s=10.0))
        total = clock.Jump(6.0, 0.0) + clock.Jump(0.0, 10.0) + clock.Jump(1.5, 2.0)
        self.assertEqual(total, clock.Jump(7.5, 12.0))
        self.assertEqual(sum([clock.Jump(1.0), clock.Jump(stepped_back_s=2.0)]), clock.Jump(1.0, 2.0))
        self.assertEqual(sum([], clock.Jump()), clock.Jump())

    def test_values_are_finite_non_negative_floats_and_frozen(self):
        self.assertIsInstance(clock.Jump(slept_s=6).slept_s, float)
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                clock.Jump(slept_s=bad)
            with self.assertRaises(ValueError):
                clock.Jump(stepped_back_s=bad)
        for bad in (True, "6", None):
            with self.assertRaises(TypeError):
                clock.Jump(slept_s=bad)
        with self.assertRaises(AttributeError):
            clock.Jump().slept_s = 1.0  # type: ignore[misc]
        with self.assertRaises(TypeError):
            clock.Jump() + 1.0  # type: ignore[operator]


class SleepDetectorJumpTests(unittest.TestCase):
    """S15: host sleep and backward wall steps, measured as the change of (wall − monotonic)."""

    def setUp(self):
        self.fc = clock.FakeClock(start=1000.0)
        self.det = clock.SleepDetector(clock=self.fc)

    def test_the_default_threshold_is_clock_slack(self):
        self.assertEqual(self.det.threshold_s, constants.CLOCK_SLACK_S)
        self.assertEqual(clock.SleepDetector().threshold_s, constants.CLOCK_SLACK_S)

    def test_sleep_and_a_forward_step_are_slept_s(self):
        self.fc.host_sleep(600.0)
        self.assertEqual(self.det.check_jump(), clock.Jump(slept_s=600.0))
        self.fc.step_wall(30.0)
        self.assertEqual(self.det.check_jump(), clock.Jump(slept_s=30.0))

    def test_a_backward_step_is_stepped_back_s(self):
        self.fc.advance(100.0)  # ordinary time moves both clocks and is no jump
        self.fc.step_wall(-10.0)
        self.assertEqual(self.det.check_jump(), clock.Jump(stepped_back_s=10.0))

    def test_changes_within_the_threshold_are_no_jump(self):
        for change in (5.0, -5.0, 0.5):
            with self.subTest(change=change):
                self.fc.step_wall(change)
                self.assertEqual(self.det.check_jump(), clock.Jump())

    def test_a_sleep_and_a_step_between_readings_net_out(self):
        self.fc.host_sleep(60.0)
        self.fc.step_wall(-50.0)
        self.assertEqual(self.det.check_jump(), clock.Jump(slept_s=10.0))

    def test_both_calls_consume_the_reading(self):
        self.fc.host_sleep(60.0)
        self.assertEqual(self.det.check(), 60.0)  # the v0.4 call
        self.assertEqual(self.det.check_jump(), clock.Jump())
        self.fc.step_wall(-20.0)
        self.assertEqual(self.det.check(), 0.0)  # check() reports sleep only, yet consumes the step
        self.assertEqual(self.det.check_jump(), clock.Jump())

    def test_the_real_clocks_by_default(self):
        det = clock.SleepDetector()
        self.assertEqual(det.check_jump(), clock.Jump())

    def test_sleep_until_jump_collects_sleeps_and_steps_during_the_wait(self):
        # After 30 s of monotonic time the host sleeps 120 s; after 60 s the wall clock steps back 15 s.
        start = self.fc.monotonic()
        plan = [(30.0, self.fc.host_sleep, 120.0), (60.0, self.fc.step_wall, -15.0)]
        nested = []

        def listener(now):
            if nested or not plan or self.fc.monotonic() - start < plan[0][0]:
                return
            _, action, seconds = plan.pop(0)
            nested.append(True)
            try:
                action(seconds)
            finally:
                nested.pop()

        self.fc.on_advance(listener)
        jump = clock.sleep_until_jump(1300.0, self.det, step_s=10.0, clock=self.fc)
        self.assertEqual(jump, clock.Jump(slept_s=120.0, stepped_back_s=15.0))
        self.assertGreaterEqual(self.fc.time(), 1300.0)

    def test_sleep_until_jump_without_a_detector_or_a_wait(self):
        self.assertEqual(clock.sleep_until_jump(900.0, self.det, clock=self.fc), clock.Jump())
        self.assertEqual(clock.sleep_until_jump(1010.0, clock=self.fc), clock.Jump())
        self.assertEqual(self.fc.time(), 1010.0)

    def test_sleep_until_keeps_its_v04_result(self):
        self.fc.on_advance(lambda now: self.fc.host_sleep(50.0) if 1015.0 <= now < 1016.0 else None)
        self.assertEqual(clock.sleep_until(1100.0, self.det, step_s=5.0, clock=self.fc), 50.0)


class StepWallTests(unittest.TestCase):
    def test_moves_wall_time_only_and_notifies(self):
        fc = clock.FakeClock(start=500.0)
        seen = []
        fc.on_advance(seen.append)
        mono = fc.monotonic()
        fc.step_wall(-10.0)
        fc.step_wall(4.0)
        fc.step_wall(0)
        self.assertEqual(fc.time(), 494.0)
        self.assertEqual(fc.monotonic(), mono)
        self.assertEqual(seen, [490.0, 494.0])


class KeepAwakeTests(unittest.TestCase):
    """T7: /usr/bin/caffeinate -i -w <pid> in its own session; nothing when it is missing."""

    def test_the_documented_command(self):
        proc = mock.Mock()
        popen = mock.Mock(return_value=proc)
        with tempfile.NamedTemporaryFile() as fake_binary:
            with clock.KeepAwake(executable=fake_binary.name, popen=popen) as keep:
                self.assertTrue(keep.running)
            popen.assert_called_once_with([fake_binary.name, "-i", "-w", str(os.getpid())], start_new_session=True)
        proc.terminate.assert_called_once_with()
        proc.wait.assert_called_once_with(timeout=5)
        self.assertFalse(keep.running)

    def test_the_default_binary_is_the_absolute_caffeinate(self):
        self.assertEqual(clock.CAFFEINATE, "/usr/bin/caffeinate")
        popen = mock.Mock()
        with mock.patch.object(clock.os.path, "exists", return_value=True) as exists:
            clock.KeepAwake(popen=popen).start().stop()
        exists.assert_called_with("/usr/bin/caffeinate")
        self.assertEqual(popen.call_args.args[0][0], "/usr/bin/caffeinate")

    def test_nothing_happens_when_the_binary_is_missing(self):
        popen = mock.Mock()
        with clock.KeepAwake(executable="/nonexistent/caffeinate", popen=popen) as keep:
            self.assertFalse(keep.running)
        popen.assert_not_called()

    def test_a_start_failure_never_stops_the_run(self):
        popen = mock.Mock(side_effect=PermissionError("not executable"))
        with tempfile.NamedTemporaryFile() as fake_binary:
            with clock.KeepAwake(executable=fake_binary.name, popen=popen) as keep:
                self.assertFalse(keep.running)

    def test_a_stuck_caffeinate_is_killed(self):
        proc = mock.Mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("caffeinate", 5), 0]
        with tempfile.NamedTemporaryFile() as fake_binary:
            keep = clock.KeepAwake(executable=fake_binary.name, popen=mock.Mock(return_value=proc)).start()
            keep.stop()
            keep.stop()  # a second stop is a no-op
        proc.kill.assert_called_once_with()

    def test_start_twice_starts_once(self):
        popen = mock.Mock()
        with tempfile.NamedTemporaryFile() as fake_binary:
            keep = clock.KeepAwake(executable=fake_binary.name, popen=popen)
            keep.start()
            keep.start()
            keep.stop()
        self.assertEqual(popen.call_count, 1)


class SmallModulesImportTests(unittest.TestCase):
    def test_keys_clock_and_jsonl_load_only_the_standard_library_under_the_launchers_flags(self):
        code = ("import sys; sys.path.append(sys.argv[1]); import s2zbench.keys, s2zbench.clock, s2zbench.jsonl; "
                "print(sorted({m.split('.')[0] for m in sys.modules} - set(sys.stdlib_module_names)"
                " - {'s2zbench', '__main__'}))")
        out = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT)], capture_output=True,
                             text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


class KeyTests(unittest.TestCase):
    def test_detects_operator_variables_by_name_only(self):
        env = {"WRITE_CAPABLE_API_KEY": "x", "HOME": "/h", "MY_RUNPOD_TOKEN": "y", "EMPTY_RUNPOD_KEY": ""}
        self.assertEqual(keys.operator_credentials_present(env), ["MY_RUNPOD_TOKEN", "WRITE_CAPABLE_API_KEY"])

    def test_clean_environment_passes(self):
        keys.assert_clean_environment({"HOME": "/h", "PATH": "/bin"})

    def test_unsafe_environment_message_has_no_values(self):
        with self.assertRaises(keys.UnsafeEnvironment) as cm:
            keys.assert_clean_environment({"CLOUDFLARE_API_TOKEN": "supersecretvalue"})
        self.assertNotIn("supersecretvalue", str(cm.exception))
        self.assertIn("CLOUDFLARE_API_TOKEN", str(cm.exception))

    def test_keychain_success_and_missing(self):
        def ok(cmd, **kw):
            self.assertEqual(cmd, ["/usr/bin/security", "find-generic-password", "-s", "svc", "-a", "acct", "-w"])
            return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")

        def missing(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 44, stdout="", stderr="not found")

        self.assertEqual(keys.keychain_secret("svc", "acct", runner=ok), "abc123")
        with self.assertRaises(keys.KeyMissing) as cm:
            keys.keychain_secret("svc", "acct", runner=missing)
        # H1: the add command gives the item an empty access list (-T "") and ends with -w.
        self.assertIn('security add-generic-password -s svc -a acct -T "" -w', str(cm.exception))
        self.assertEqual(cm.exception.reason, "not_found")

    def test_any_other_failure_is_denied_and_names_the_gui_session(self):
        # H1: exit 44 is "no such item"; anything else means the Keychain refused or the dialog was
        # cancelled (for example 51 or 128 from a cancelled dialog, 36 without a GUI session).
        for code in (1, 36, 51, 128):
            def refused(cmd, **kw):
                return subprocess.CompletedProcess(cmd, code, stdout="leaked-output", stderr="leaked-error")

            with self.subTest(exit=code), self.assertRaises(keys.KeyMissing) as cm:
                keys.keychain_secret("svc", "acct", runner=refused)
            self.assertEqual(cm.exception.reason, "denied")
            message = str(cm.exception)
            self.assertIn("GUI login session", message)
            self.assertIn("never Always Allow", message)
            self.assertNotIn("add-generic-password", message)
            self.assertNotIn("leaked", message)

    def test_an_empty_item_must_be_re_added(self):
        def empty(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 0, stdout="\n", stderr="")

        with self.assertRaises(keys.KeyMissing) as cm:
            keys.keychain_secret("svc", "acct", runner=empty)
        self.assertEqual(cm.exception.reason, "not_found")
        self.assertIn('-T "" -w', str(cm.exception))

    def test_service_and_account_are_required(self):
        for service, account in (("", "acct"), ("svc", "")):
            with self.assertRaises(ValueError):
                keys.keychain_secret(service, account, runner=lambda *a, **k: self.fail("must not run"))

    def test_the_add_command_quotes_its_arguments_and_ends_with_w(self):
        self.assertEqual(keys.add_command("s2zb-acct1", "runpod"),
                         'security add-generic-password -s s2zb-acct1 -a runpod -T "" -w')
        self.assertEqual(keys.add_command("my service", "it's"),
                         "security add-generic-password -s 'my service' -a 'it'\"'\"'s' -T \"\" -w")

    def test_key_missing_keeps_a_default_reason(self):
        self.assertEqual(keys.KeyMissing("x").reason, "not_found")
        self.assertEqual(keys.KeyMissing("x", "denied").reason, "denied")

    def test_the_docstring_documents_the_h1_command_and_advice(self):
        doc = keys.__doc__
        self.assertIn('security add-generic-password -s <service> -a <account> -T "" -w', doc)
        for advice in ('click "Allow", never "Always Allow"', "another process asked", "delete it",
                       "GUI login session"):
            self.assertIn(advice, " ".join(doc.split()))
        source = (ROOT / "s2zbench" / "keys.py").read_text(encoding="utf-8")
        for line in source.splitlines():
            if "security add-generic-password" in line:
                self.assertIn('-T ""', line)
                self.assertRegex(line, r'-T "" -w(\'|$)')

    def test_redact(self):
        s = keys.redact("Authorization: Bearer abc.def-123 and key abc123", ["abc123"])
        self.assertNotIn("abc123", s)
        self.assertNotIn("abc.def-123", s)


if __name__ == "__main__":
    unittest.main()

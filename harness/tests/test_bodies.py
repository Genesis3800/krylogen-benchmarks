"""Tests for s2zbench.bodies: valid bodies, each forbidden variant, the catalog check, the GPU
type lists, the only PATCH, the read-back verifier and redaction.

A fake `cmd_for` is injected everywhere, so building and validating do not depend on payload.py.
verify_endpoint decodes the read-back payload with payload.decode_payload (an existing interface).
"""

import base64
import copy
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zlib
from pathlib import Path

from s2zbench import bodies, config, payload
from s2zbench.bodies import BodyError

ROOT = Path(__file__).resolve().parents[1]
PLAN = config.load_plan(ROOT / "config" / "plan.toml")
TODAY = dt.date(2026, 12, 5)
NOW = dt.datetime(2026, 12, 10, 15, 30, 59, tzinfo=dt.timezone.utc)
STAMP = "202612101530"  # NOW's minute, as endpoint names carry it
ZEROS = "0" * 64

# Space-free, double quotes only, like the real DECODER.
FAKE_DECODER = 's=__import__("sys");s.stdout.write("bench")'
HANDLER_SOURCE = b"print('bench handler')\n"


def fake_cmd_for(convention):
    return {
        "v2-nvidia": ["python3", "-u", "-c", FAKE_DECODER],
        "v3-venv": ["/opt/venv/bin/python", "-c", FAKE_DECODER],
    }[convention]


def b64_of(source):
    """What payload.build_payload ships: zlib level 9, then base64."""
    return base64.b64encode(zlib.compress(source, 9)).decode("ascii")


class FakePayload:
    """payload.Payload's shape: `b64` goes into the body, `sha256` is of the raw source."""

    b64 = b64_of(HANDLER_SOURCE)
    sha256 = hashlib.sha256(HANDLER_SOURCE).hexdigest()


PRIVATE_TOML = f"""
[tos]
read_on = "2026-12-01"

[salt]
id = "salt-test0001"
value = "0123456789abcdef0123456789abcdef"

[accounts.acct1]
keychain_service = "s2zbench-test"
keychain_account = "acct1"
production_endpoint_ids = ["prod-endpoint-aaaa", "prod-endpoint-bbbb"]
docker_namespace = "example-namespace"
registry = {{ krea = "registry-credential-placeholder" }}

[images.schnell]
ref = "docker.io/example-namespace/example-schnell:v0.0.0@sha256:{ZEROS}"
account = "acct1"

[images.qwen]
ref = "docker.io/example-namespace/example-qwen:v0.0.0@sha256:{ZEROS}"
account = "acct1"

[images.hidream]
ref = "docker.io/example-namespace/example-hidream:v0.0.0@sha256:{ZEROS}"
account = "acct1"

[images.krea]
ref = "docker.io/example-namespace/example-krea:v0.0.0@sha256:{ZEROS}"
account = "acct1"
"""


def private_from(raw=None):
    return config.private_from_dict(raw or tomllib.loads(PRIVATE_TOML), today=TODAY)


PRIVATE = private_from()

CATALOG = [
    {"id": "NVIDIA A40", "pool": "AMPERE_48"},
    {"id": "NVIDIA RTX A6000", "pool": "AMPERE_48"},
    {"id": "NVIDIA L40", "pool": "ADA_48_PRO"},
    {"id": "NVIDIA L40S", "pool": "ADA_48_PRO"},
    {"id": "NVIDIA RTX 6000 Ada Generation", "pool": "ADA_48_PRO"},
    {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb", "pool": "ADA_48_PRO"},
    {"id": "NVIDIA H100 80GB HBM3", "pool": "HOPPER_141"},
    {"id": "NVIDIA B200", "pool": "BLACKWELL_180"},
    {"id": "NVIDIA GeForce RTX 4090", "pool": None},
]
ADA_48_PRO_TYPES = sorted(row["id"] for row in CATALOG if row["pool"] == "ADA_48_PRO")


def run_id_for(arm="E2", model="schnell"):
    return config.make_run_id(arm, model, NOW)


def name_for(arm="E2", model="schnell", run_id=None):
    return f"s2zb-{arm.lower()}-{model}-{STAMP}-{config.endpoint_tag(run_id or run_id_for(arm, model))}"


def build(arm="E2", model="schnell", private=PRIVATE, now=NOW, run_id=None):
    run_id = run_id or run_id_for(arm, model)
    return bodies.build_body(arm, model, PLAN, private, FakePayload(), run_id, now, cmd_for=fake_cmd_for)


def validate(body, catalog=None, private=PRIVATE, **kwargs):
    bodies.validate_body(body, PLAN, private, catalog, cmd_for=fake_cmd_for, **kwargs)


class BuildTests(unittest.TestCase):
    def test_schnell_body_is_exactly_the_allow_listed_shape(self):
        self.assertEqual(
            build("E2", "schnell"),
            {
                "name": "s2zb-e2-schnell-202612101530-38845b",
                "type": "QUEUE",
                "image": f"docker.io/example-namespace/example-schnell:v0.0.0@sha256:{ZEROS}",
                "cmd": ["python3", "-u", "-c", FAKE_DECODER],
                "disk": 80,
                "env": {
                    "MODEL_ID": "black-forest-labs/FLUX.1-schnell",
                    "HF_HUB_OFFLINE": "1",
                    "BENCH_HANDLER_B64": FakePayload.b64,
                    "BENCH_RUN_ID": "e2-schnell-20261210T153059Z",
                    "BENCH_SALT_ID": "salt-test0001",
                },
                "gpu": {"pools": ["AMPERE_48"], "excludedTypes": ["NVIDIA RTX A6000"], "count": 1, "minCudaVersion": "12.4"},
                "workers": {"min": 0, "max": 1, "idleTimeout": 5},
                "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4},
                "flashboot": "OFF",
                "timeout": 900000,
                "dataCenterIds": [],
            },
        )

    def test_v3_model_on_l40s(self):
        body = build("E4", "qwen")
        self.assertEqual(body["cmd"], ["/opt/venv/bin/python", "-c", FAKE_DECODER])
        self.assertEqual(body["gpu"]["pools"], ["ADA_48_PRO"])
        self.assertEqual(body["gpu"]["minCudaVersion"], "12.8")
        self.assertEqual(body["env"]["MODEL_ID"], "Qwen/Qwen-Image-2512")
        self.assertNotIn("registry", body)

    def test_the_calibration_arm_builds_a_normal_bench_body(self):
        # [ST1] PROTOCOL 4: E0 creates a normal bench endpoint with one model's body, in the A40 pool
        # with FlashBoot on, as E1. Only the name and the run id differ.
        e0, e1 = build("E0", "schnell"), build("E1", "schnell")
        self.assertRegex(e0["name"], r"\As2zb-e0-schnell-\d{12}-[0-9a-f]{6}\Z")
        self.assertEqual(e0["env"]["BENCH_RUN_ID"], run_id_for("E0", "schnell"))
        strip = lambda b: {k: v for k, v in b.items() if k not in ("name", "env")}  # noqa: E731
        self.assertEqual(strip(e0), strip(e1))
        self.assertEqual((e0["flashboot"], e0["gpu"]["pools"], e0["workers"]), ("FLASHBOOT", ["AMPERE_48"], e1["workers"]))
        validate(e0, catalog=CATALOG)

    def test_registry_only_for_krea(self):
        self.assertEqual(build("E3", "krea")["registry"], "registry-credential-placeholder")
        self.assertEqual(build("E3", "krea")["flashboot"], "FLASHBOOT")
        for model in ("schnell", "qwen", "hidream"):
            self.assertNotIn("registry", build("E3", model))

    def test_name_is_utc_minute_plus_run_tag(self):
        self.assertEqual(build(now=NOW.timestamp())["name"], name_for())
        cet = dt.timezone(dt.timedelta(hours=1))
        self.assertEqual(build(now=NOW.astimezone(cet))["name"], name_for())
        run_id = "e1-schnell-20261210T153059Z"
        self.assertEqual(bodies.endpoint_name("E1", "schnell", NOW, run_id), "s2zb-e1-schnell-202612101530-2ea37d")
        self.assertEqual(
            bodies.endpoint_name("E1", "schnell", NOW, run_id),
            "s2zb-e1-schnell-202612101530-" + hashlib.sha256(run_id.encode()).hexdigest()[:6],
        )
        self.assertRegex(bodies.endpoint_name("E3", "hidream", NOW, run_id), bodies.NAME_RE)

    def test_two_runs_in_one_minute_get_different_names(self):
        first = bodies.endpoint_name("E2", "qwen", NOW, "e2-qwen-20261210T153001Z")
        second = bodies.endpoint_name("E2", "qwen", NOW, "e2-qwen-20261210T153059Z")
        self.assertNotEqual(first, second)
        self.assertEqual(first[:-6], second[:-6])

    def test_name_refusals(self):
        run_id = run_id_for()
        with self.assertRaisesRegex(BodyError, "timezone-aware"):
            bodies.endpoint_name("E2", "schnell", NOW.replace(tzinfo=None), run_id)
        with self.assertRaisesRegex(BodyError, "now must be"):
            bodies.endpoint_name("E2", "schnell", True, run_id)
        with self.assertRaisesRegex(BodyError, "run_id"):
            bodies.endpoint_name("E2", "schnell", NOW, "")
        with self.assertRaisesRegex(BodyError, "arm_id"):
            bodies.endpoint_name("E-2", "schnell", NOW, run_id)
        with self.assertRaisesRegex(BodyError, "model_key"):
            bodies.endpoint_name("E2", "Schnell", NOW, run_id)

    def test_build_refusals(self):
        with self.assertRaisesRegex(BodyError, "does not run model 'qwen'"):
            build("E1", "qwen")
        with self.assertRaisesRegex(BodyError, "unknown arm 'E9'"):
            build("E9", "schnell", run_id="e9-schnell-20261210T153059Z")
        raw = tomllib.loads(PRIVATE_TOML)
        del raw["images"]["hidream"]
        with self.assertRaisesRegex(BodyError, r"no \[images\.hidream\]"):
            build("E2", "hidream", private=private_from(raw))
        raw = tomllib.loads(PRIVATE_TOML)
        raw["accounts"]["acct1"]["registry"] = {}
        with self.assertRaisesRegex(BodyError, "no credential id for 'krea'"):
            build("E2", "krea", private=private_from(raw))
        with self.assertRaisesRegex(BodyError, "run_id"):
            bodies.build_body("E2", "schnell", PLAN, PRIVATE, FakePayload(), "", NOW, cmd_for=fake_cmd_for)

    def test_build_refuses_a_run_id_that_breaks_an_env_rule(self):
        with self.assertRaisesRegex(BodyError, "BENCH_RUN_ID contains 'http'"):
            bodies.build_body("E2", "schnell", PLAN, PRIVATE, FakePayload(), "https-run", NOW, cmd_for=fake_cmd_for)

    def test_build_accepts_base64_text_as_payload(self):
        body = bodies.build_body("E2", "schnell", PLAN, PRIVATE, FakePayload.b64, run_id_for(), NOW, cmd_for=fake_cmd_for)
        self.assertEqual(body["env"]["BENCH_HANDLER_B64"], FakePayload.b64)


class ValidBodyTests(unittest.TestCase):
    def test_every_arm_and_model_validates_with_the_catalog(self):
        for arm in PLAN.arms.values():
            for model in arm.models:
                with self.subTest(arm=arm.id, model=model):
                    validate(build(arm.id, model), catalog=CATALOG)

    def test_payload_may_contain_the_letters_http(self):
        body = build()
        body["env"]["BENCH_HANDLER_B64"] = "aHR0cHMhttpQUJDA"
        validate(body)

    def test_bench_app_root_only_when_tests_allow_it(self):
        body = build()
        body["env"]["BENCH_APP_ROOT"] = "/tmp/app"
        with self.assertRaises(BodyError) as cm:
            validate(body)
        self.assertIn("env key BENCH_APP_ROOT is for tests only", "\n".join(cm.exception.problems))
        validate(body, allow_test_env=True)
        for bad in ("relative/app", "/tmp/my app", "/tmp/'app'"):
            body["env"]["BENCH_APP_ROOT"] = bad
            with self.subTest(root=bad), self.assertRaisesRegex(BodyError, "absolute path without whitespace"):
                validate(body, allow_test_env=True)

    def test_allow_test_env_admits_nothing_else(self):
        body = build()
        body["env"]["EXTRA"] = "1"
        with self.assertRaisesRegex(BodyError, "env key EXTRA is not in the allow-list"):
            validate(body, allow_test_env=True)


class ForbiddenVariantTests(unittest.TestCase):
    def assert_rejected(self, mutate, expected, *, arm="E2", model="schnell"):
        body = build(arm, model)
        mutate(body)
        with self.assertRaises(BodyError) as cm:
            validate(body)
        joined = "\n".join(cm.exception.problems)
        self.assertIn(expected, joined)
        return cm.exception

    def test_secret_reference_in_env(self):
        self.assert_rejected(lambda b: b["env"].update(BENCH_RUN_ID="{{ RUNPOD_SECRET_x }}"), "BENCH_RUN_ID contains '{{'")
        self.assert_rejected(
            lambda b: b["env"].update(INTERNAL_API_SECRET="{{ RUNPOD_SECRET_x }}"),
            "env key INTERNAL_API_SECRET must never be set",
        )
        self.assert_rejected(lambda b: b["env"].update(RUNPOD_SECRET_TOKEN="x"), "env key RUNPOD_SECRET_TOKEN must never be set")

    def test_extra_env_keys(self):
        self.assert_rejected(lambda b: b["env"].update(EXTRA="1"), "env key EXTRA is not in the allow-list")
        self.assert_rejected(lambda b: b["env"].update(APP_INTERNAL_API_BASE="x"), "APP_INTERNAL_API_BASE must never be set")
        self.assert_rejected(lambda b: b["env"].update(MODEL_DIR="/opt/models"), "MODEL_DIR must never be set")
        self.assert_rejected(lambda b: b["env"].update(MOCK_GENERATION="1"), "MOCK_GENERATION must never be set")
        self.assert_rejected(lambda b: b["env"].update(HF_TOKEN="x"), "HF_TOKEN must never be set")

    def test_url_like_values_in_env(self):
        self.assert_rejected(lambda b: b["env"].update(BENCH_RUN_ID="HTTPS://example.invalid"), "BENCH_RUN_ID contains 'http'")
        self.assert_rejected(lambda b: b["env"].update(BENCH_RUN_ID="x.workers.dev"), "contains 'workers.dev'")

    def test_other_env_rules(self):
        self.assert_rejected(lambda b: b["env"].pop("BENCH_SALT_ID"), "env BENCH_SALT_ID is missing or empty")
        self.assert_rejected(lambda b: b["env"].update(HF_HUB_OFFLINE="0"), 'HF_HUB_OFFLINE must be "1"')
        self.assert_rejected(lambda b: b["env"].update(MODEL_ID="Qwen/Qwen-Image-2512"), "env MODEL_ID must equal")
        self.assert_rejected(lambda b: b["env"].update(BENCH_SALT_ID=PRIVATE.salt.value), "contains the salt value")
        self.assert_rejected(lambda b: b["env"].update(BENCH_RUN_ID=7), "env BENCH_RUN_ID must be a string")
        self.assert_rejected(lambda b: b.update(env=[["MODEL_ID", "x"]]), "env must be an object")

    def test_payload_must_be_strict_base64(self):
        for bad in ("not base64!", "aHR0cHMhttpQUJD", "QUJD\n", "ab==cd==", "=QUJ", "QUJD" + "é" * 4):
            with self.subTest(b64=bad):
                self.assert_rejected(lambda b, v=bad: b["env"].update(BENCH_HANDLER_B64=v), "must be strict base64 text")

    def test_env_values_never_appear_in_messages(self):
        error = self.assert_rejected(
            lambda b: b["env"].update(BENCH_RUN_ID="https://secret.example.invalid/path"), "contains 'http'"
        )
        self.assertNotIn("secret.example", str(error))

    def test_workers(self):
        self.assert_rejected(lambda b: b["workers"].update(max=2), "workers must be min 0 / max 1")
        self.assert_rejected(lambda b: b["workers"].update(min=1), "workers must be min 0 / max 1")
        self.assert_rejected(lambda b: b["workers"].update(min=False, max=True), "workers must be min 0 / max 1")
        self.assert_rejected(lambda b: b["workers"].update(idleTimeout=10), "idleTimeout must be 5")
        self.assert_rejected(lambda b: b["workers"].update(idleTimeout=0), "idleTimeout must be an integer from 1 to 3600")
        self.assert_rejected(lambda b: b["workers"].update(initTimeout=600), "workers must hold exactly")

    def test_flashboot(self):
        self.assert_rejected(lambda b: b.update(flashboot="PRIORITY_FLASHBOOT"), "flashboot must be OFF or FLASHBOOT")
        self.assert_rejected(lambda b: b.update(flashboot=True), "flashboot must be OFF or FLASHBOOT")
        self.assert_rejected(lambda b: b.update(flashboot="FLASHBOOT"), "flashboot must be OFF (plan arms.E2)")

    def test_entrypoint_or_args_present(self):
        self.assert_rejected(lambda b: b.update(entrypoint=["/bin/sh"]), "entrypoint must not be sent")
        self.assert_rejected(lambda b: b.update(args='{"cmd":["python3"]}'), "args must not be sent")

    def test_wrong_cmd(self):
        self.assert_rejected(lambda b: b.update(cmd=fake_cmd_for("v3-venv")), "cmd is not exactly cmd_for('v2-nvidia')")
        self.assert_rejected(lambda b: b.update(cmd=["python3", "-u", "-I", "-c", FAKE_DECODER]), "cmd is not exactly")
        self.assert_rejected(lambda b: b.update(cmd=" ".join(fake_cmd_for("v2-nvidia"))), "cmd is not exactly")

    def test_faulty_cmd_for_breaks_the_launch_contract(self):
        def bad_cmd_for(convention):
            return ["/opt/venv/bin/python", "-I", "-c", "import os"]

        body = build("E2", "qwen")
        body["cmd"] = bad_cmd_for("v3-venv")
        with self.assertRaises(BodyError) as cm:
            bodies.validate_body(body, PLAN, PRIVATE, cmd_for=bad_cmd_for)
        joined = "\n".join(cm.exception.problems)
        self.assertIn("breaks the launch contract", joined)
        self.assertIn("-I, -E, -S, -P or -B", joined)
        self.assertIn("no whitespace", joined)
        self.assertEqual(bodies.launch_contract_problems(fake_cmd_for("v2-nvidia"), "v2-nvidia"), [])
        self.assertIn(
            "cmd must not pass -I, -E, -S, -P or -B",
            bodies.launch_contract_problems(["python3", "-P", "-c", FAKE_DECODER], "v2-nvidia"),
        )

    def test_non_empty_data_center_ids(self):
        self.assert_rejected(lambda b: b.update(dataCenterIds=["EU-SE-1"]), "dataCenterIds must be an empty list")

    def test_wrong_image(self):
        self.assert_rejected(
            lambda b: b.update(image=b["image"].replace(ZEROS, "1" * 64)), "image does not equal private images.schnell.ref"
        )
        self.assert_rejected(lambda b: b.update(image=build("E2", "qwen")["image"]), "image does not equal")

    def test_registry_rules(self):
        self.assert_rejected(
            lambda b: b.update(registry="registry-credential-placeholder"), "registry must not be sent for schnell"
        )
        self.assert_rejected(lambda b: b.pop("registry"), "registry is required for krea", model="krea")
        self.assert_rejected(lambda b: b.update(registry="other-cred"), "registry must equal", model="krea")

    def test_name_prefix_and_shape(self):
        tag = config.endpoint_tag(run_id_for())
        self.assert_rejected(lambda b: b.update(name="prod-like-name"), "name must start with 's2zb-'")
        self.assert_rejected(lambda b: b.update(name=f"stzb-e2-schnell-{STAMP}-{tag}"), "name must start with 's2zb-'")
        self.assert_rejected(lambda b: b.update(name=f"s2zb-E2-schnell-{STAMP}-{tag}"), "lowercase")
        self.assert_rejected(lambda b: b.update(name=f"s2zb-e2-schnell-{STAMP}-{tag.upper()}"), "lowercase")
        self.assert_rejected(lambda b: b.update(name=f"s2zb-e2-schnell-202613101530-{tag}"), "impossible date")
        self.assert_rejected(lambda b: b.update(name=f"s2zb-e9-schnell-{STAMP}-{tag}"), "names an arm")
        self.assert_rejected(lambda b: b.update(name=f"s2zb-e1-qwen-{STAMP}-{tag}"), "names a model")

    def test_untagged_or_suffixed_names_are_refused_in_a_create(self):
        expected = "is not s2zb-<arm>-<model>-<YYYYmmddHHMM>-<tag>"
        self.assert_rejected(lambda b: b.update(name=f"s2zb-e2-schnell-{STAMP}"), expected)  # the v0.1 form
        self.assert_rejected(lambda b: b.update(name=b["name"] + " -fb"), expected)  # only a read-back may carry it
        self.assert_rejected(lambda b: b.update(name=b["name"] + "0"), expected)

    def test_name_tag_must_match_the_run_id(self):
        expected = "name tag must be sha256(env BENCH_RUN_ID)[:6]"
        self.assert_rejected(lambda b: b.update(name=f"s2zb-e2-schnell-{STAMP}-000000"), expected)
        self.assert_rejected(lambda b: b["env"].update(BENCH_RUN_ID="e2-schnell-20261210T153100Z"), expected)

    def test_a_bad_name_still_reports_model_independent_problems(self):
        def mutate(b):
            b["name"] = "prod-endpoint-aaaa"
            b["workers"]["max"] = 3

        error = self.assert_rejected(mutate, "name must start with 's2zb-'")
        self.assertIn("workers must be min 0 / max 1", error.problems)

    def test_unknown_and_missing_keys(self):
        self.assert_rejected(lambda b: b.update(templateId="tpl-x"), "unknown key(s): templateId")
        self.assert_rejected(lambda b: b.update(networkVolumes=[]), "unknown key(s): networkVolumes")
        self.assert_rejected(lambda b: b.pop("workers"), "missing key(s): workers")
        self.assert_rejected(lambda b: b.pop("flashboot"), "missing key(s): flashboot")

    def test_timeout_and_fixed_fields(self):
        self.assert_rejected(lambda b: b.update(timeout=30000), "timeout must be an integer from 60000 to 1800000 ms")
        self.assert_rejected(lambda b: b.update(timeout=3_600_000), "timeout must be an integer from 60000 to 1800000 ms")
        self.assert_rejected(lambda b: b.update(timeout=600000), "timeout must be 900000")
        self.assert_rejected(lambda b: b.update(type="LOAD_BALANCER"), 'type must be "QUEUE"')
        self.assert_rejected(lambda b: b.update(scaling={"type": "REQUEST_COUNT", "requestCount": 1}), "scaling must be")
        self.assert_rejected(lambda b: b.update(disk=120), "disk must be 80")

    def test_gpu_block(self):
        self.assert_rejected(lambda b: b["gpu"].update(count=2), "gpu.count must be 1")
        self.assert_rejected(lambda b: b["gpu"].update(pools=["AMPERE_48", "ADA_48_PRO"]), "gpu.pools must equal")
        self.assert_rejected(lambda b: b["gpu"].update(excludedTypes=[]), "gpu.excludedTypes must equal")
        self.assert_rejected(lambda b: b["gpu"].update(minCudaVersion="12.8"), "gpu.minCudaVersion must be '12.4'")
        self.assert_rejected(lambda b: b["gpu"].update(allowedCudaVersions=[]), "gpu must hold exactly")

    def test_non_dict_body(self):
        with self.assertRaisesRegex(BodyError, "JSON object"):
            validate(["not", "a", "body"])


class CatalogTests(unittest.TestCase):
    def catalog_problems(self, catalog, arm="E2"):
        body = build(arm, "schnell")
        try:
            validate(body, catalog=catalog)
        except BodyError as exc:
            return "\n".join(exc.problems)
        return ""

    def test_valid_catalog_passes_in_either_shape(self):
        self.assertEqual(self.catalog_problems(CATALOG, "E2"), "")
        self.assertEqual(self.catalog_problems(CATALOG, "E4"), "")
        self.assertEqual(self.catalog_problems({"gpus": CATALOG}, "E4"), "")

    def test_excluded_type_missing_from_catalog(self):
        catalog = [row for row in CATALOG if row["id"] != "NVIDIA RTX A6000"]
        self.assertIn("excluded type 'NVIDIA RTX A6000' is not in the catalog", self.catalog_problems(catalog))

    def test_excluded_type_in_another_pool(self):
        catalog = [dict(row, pool="AMPERE_24") if row["id"] == "NVIDIA RTX A6000" else row for row in CATALOG]
        self.assertIn("belongs to pool 'AMPERE_24', not to a listed pool", self.catalog_problems(catalog))

    def test_no_type_remains(self):
        catalog = [row for row in CATALOG if row["id"] != "NVIDIA A40"]
        self.assertIn("no GPU type remains", self.catalog_problems(catalog))

    def test_unexcluded_blackwell_type_in_pool(self):
        catalog = CATALOG + [{"id": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "pool": "ADA_48_PRO"}]
        problems = self.catalog_problems(catalog, "E4")
        self.assertIn("Blackwell type 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition'", problems)

    def test_blackwell_detected_from_display_name(self):
        catalog = CATALOG + [{"id": "NVIDIA RTX PRO 4500", "name": "RTX PRO 4500 Blackwell", "pool": "AMPERE_48"}]
        self.assertIn("Blackwell type 'NVIDIA RTX PRO 4500'", self.catalog_problems(catalog))
        self.assertTrue(bodies.is_blackwell({"id": "NVIDIA B200"}))
        self.assertFalse(bodies.is_blackwell({"id": "NVIDIA RTX A6000"}))
        self.assertFalse(bodies.is_blackwell({"id": "NVIDIA A100 80GB PCIe"}))

    def test_blackwell_outside_the_pools_is_ignored(self):
        self.assertNotIn("NVIDIA B200", self.catalog_problems(CATALOG))

    def test_pool_missing_from_catalog(self):
        catalog = [row for row in CATALOG if row["pool"] != "AMPERE_48"]
        self.assertIn("gpu pool 'AMPERE_48' has no GPU types in the catalog", self.catalog_problems(catalog))

    def test_catalog_of_the_wrong_type(self):
        self.assertIn("catalog must be a list of GPU types", self.catalog_problems("AMPERE_48"))
        self.assertIn("catalog must be a list of GPU types", self.catalog_problems({"data": CATALOG}))


class GpuTypeTests(unittest.TestCase):
    def test_pool_and_allowed_types_of_the_plan_gpus(self):
        a40, l40s = PLAN.gpus["A40"], PLAN.gpus["L40S"]
        self.assertEqual(bodies.pool_types(a40, CATALOG), ["NVIDIA A40", "NVIDIA RTX A6000"])
        self.assertEqual(bodies.allowed_types(a40, CATALOG), ["NVIDIA A40"])
        self.assertEqual(bodies.pool_types(l40s, CATALOG), ADA_48_PRO_TYPES)
        self.assertEqual(len(ADA_48_PRO_TYPES), 4)
        self.assertEqual(bodies.allowed_types(l40s, CATALOG), ["NVIDIA L40S"])

    def test_body_gpu_block_and_wrapped_catalog(self):
        gpu = build("E4", "qwen")["gpu"]
        self.assertEqual(bodies.pool_types(gpu, {"gpus": CATALOG}), ADA_48_PRO_TYPES)
        self.assertEqual(bodies.allowed_types(gpu, {"gpus": CATALOG}), ["NVIDIA L40S"])
        self.assertEqual(bodies.allowed_types({"pools": ["AMPERE_48"]}, CATALOG), ["NVIDIA A40", "NVIDIA RTX A6000"])

    def test_ids_and_pools_are_compared_exactly(self):
        catalog = CATALOG + [{"id": "nvidia a40", "pool": "AMPERE_48"}, {"id": "NVIDIA X", "pool": "ampere_48"}]
        self.assertEqual(bodies.allowed_types(PLAN.gpus["A40"], catalog), ["NVIDIA A40", "nvidia a40"])
        case_folded = {"pools": ["AMPERE_48"], "excludedTypes": ["nvidia rtx a6000"]}
        self.assertIn("NVIDIA RTX A6000", bodies.allowed_types(case_folded, CATALOG))

    def test_malformed_rows_are_skipped_and_ids_listed_once(self):
        catalog = CATALOG + [{"pool": "AMPERE_48"}, {"id": 7, "pool": "AMPERE_48"}, "row", {"id": "NVIDIA A40", "pool": "AMPERE_48"}]
        self.assertEqual(bodies.pool_types(PLAN.gpus["A40"], catalog), ["NVIDIA A40", "NVIDIA RTX A6000"])

    def test_bad_inputs(self):
        with self.assertRaisesRegex(BodyError, "catalog must be a list of GPU types"):
            bodies.pool_types(PLAN.gpus["A40"], "AMPERE_48")
        with self.assertRaisesRegex(BodyError, "gpu must be a plan GPU"):
            bodies.allowed_types("A40", CATALOG)
        with self.assertRaisesRegex(BodyError, "gpu pools must be a non-empty list"):
            bodies.pool_types({"pools": []}, CATALOG)
        with self.assertRaisesRegex(BodyError, "gpu excluded types must be a list"):
            bodies.allowed_types({"pools": ["AMPERE_48"], "excludedTypes": "NVIDIA RTX A6000"}, CATALOG)


class PatchBodyTests(unittest.TestCase):
    def test_the_one_allowed_patch(self):
        bodies.validate_patch_body({"workers": {"min": 0, "max": 0, "idleTimeout": 5}}, 5)
        bodies.validate_patch_body({"workers": {"idleTimeout": 30, "max": 0, "min": 0}}, 30)

    def test_every_other_patch_is_refused(self):
        good = {"min": 0, "max": 0, "idleTimeout": 5}
        cases = [
            ({"workers": dict(good, max=1)}, "PATCH workers.max must be the integer 0"),
            ({"workers": dict(good, min=1)}, "PATCH workers.min must be the integer 0"),
            ({"workers": dict(good, idleTimeout=10)}, "PATCH workers.idleTimeout must be the integer 5"),
            ({"workers": dict(good, min=False)}, "PATCH workers.min must be the integer 0"),
            ({"workers": dict(good, max=0.0)}, "PATCH workers.max must be the integer 0"),
            ({"workers": dict(good, idleTimeout=5.0)}, "PATCH workers.idleTimeout must be the integer 5"),
            ({"workers": {"min": 0, "max": 0}}, "PATCH workers must hold exactly min, max and idleTimeout"),
            ({"workers": dict(good, initTimeout=600)}, "PATCH workers must hold exactly min, max and idleTimeout"),
            ({"workers": good, "templateId": "tpl-placeholder"}, "PATCH body may hold only workers, not templateId"),
            ({"workers": good, "env": {}}, "PATCH body may hold only workers, not env"),
            ({"workers": good, "image": "x", "gpu": {}}, "PATCH body may hold only workers, not gpu, image"),
            ({}, "PATCH body must hold workers"),
            ({"workers": [0, 0, 5]}, "PATCH body must hold workers"),
            (["workers"], "PATCH body must be a JSON object"),
            (None, "PATCH body must be a JSON object"),
        ]
        for body, expected in cases:
            with self.subTest(body=body):
                with self.assertRaises(BodyError) as cm:
                    bodies.validate_patch_body(body, 5)
                self.assertIn(expected, "\n".join(cm.exception.problems))

    def test_all_problems_are_reported_at_once(self):
        with self.assertRaises(BodyError) as cm:
            bodies.validate_patch_body({"workers": {"min": 2, "max": 3, "idleTimeout": 5}, "env": {}}, 5)
        self.assertEqual(len(cm.exception.problems), 3)

    def test_bad_idle_timeout_argument(self):
        for bad in (0, 3601, 5.0, True, "5", None):
            with self.subTest(idle=bad), self.assertRaisesRegex(BodyError, "idle_timeout_s must be an integer from 1 to 3600"):
                bodies.validate_patch_body({"workers": {"min": 0, "max": 0, "idleTimeout": 5}}, bad)


def live_object(body):
    """What GET /v2/serverless/{id} returns for `body` through api.get_endpoint_raw_env: the
    fields that were sent, with plaintext env, plus fields the API adds. Ids are placeholders."""
    obj = copy.deepcopy(body)
    obj.update(
        id="ep-placeholder-0001",
        version=0,
        createdAt="2026-12-10T15:31:02.000Z",
        userId="user-placeholder",
        requestUrls={"run": "https://api.runpod.ai/v2/ep-placeholder-0001/run"},
        args="",
        entrypoint=[],
        ports=None,
        networkVolumes=[],
        templateId=None,
        cpu=None,
        mounts={"global": [], "network": []},
    )
    obj["workers"]["initTimeout"] = None
    obj["gpu"]["allowedCudaVersions"] = []
    return obj


class VerifyEndpointTests(unittest.TestCase):
    MISMATCHES = [
        ("name", lambda o: o.update(name=o["name"] + "-x"), "name is not the name that was sent"),
        ("name suffix case", lambda o: o.update(name=o["name"] + " -FB"), "name is not the name that was sent"),
        ("image", lambda o: o.update(image=o["image"].replace(ZEROS, "1" * 64)), "image is not the image that was sent"),
        ("cmd", lambda o: o.update(cmd=fake_cmd_for("v3-venv")), "cmd is not byte for byte"),
        ("cmd as text", lambda o: o.update(cmd=" ".join(o["cmd"])), "cmd is not byte for byte"),
        ("cmd missing", lambda o: o.pop("cmd"), "cmd is not byte for byte"),
        ("entrypoint", lambda o: o.update(entrypoint=["/bin/sh", "-c"]), "entrypoint is set"),
        ("args", lambda o: o.update(args='{"cmd":["python3"]}'), "args is set"),
        ("env key missing", lambda o: o["env"].pop("BENCH_SALT_ID"), "env lacks key(s) that were sent: BENCH_SALT_ID"),
        (
            "env key extra",
            lambda o: o["env"].update(INTERNAL_API_SECRET="{{ RUNPOD_SECRET_x }}"),
            "env holds key(s) that were not sent: INTERNAL_API_SECRET",
        ),
        ("env value", lambda o: o["env"].update(MODEL_ID="Qwen/Qwen-Image-2512"), "env MODEL_ID is not the value that was sent"),
        (
            "payload of another handler",
            lambda o: o["env"].update(BENCH_HANDLER_B64=b64_of(b"print('other handler')\n")),
            "decodes to a different handler",
        ),
        ("payload not base64", lambda o: o["env"].update(BENCH_HANDLER_B64="not base64!"), "does not decode"),
        (
            "payload not zlib",
            lambda o: o["env"].update(BENCH_HANDLER_B64=base64.b64encode(HANDLER_SOURCE).decode("ascii")),
            "does not decode",
        ),
        ("payload empty", lambda o: o["env"].update(BENCH_HANDLER_B64=""), "BENCH_HANDLER_B64 is missing or empty"),
        ("env missing", lambda o: o.pop("env"), "env is missing from the read-back"),
        ("flashboot", lambda o: o.update(flashboot="FLASHBOOT"), "flashboot is not OFF as sent"),
        ("workers.max", lambda o: o["workers"].update(max=3), "workers.max is not 1 as sent"),
        ("workers.min", lambda o: o["workers"].update(min=1), "workers.min is not 0 as sent"),
        ("workers.min bool", lambda o: o["workers"].update(min=False), "workers.min is not 0 as sent"),
        ("workers.idleTimeout", lambda o: o["workers"].update(idleTimeout=10), "workers.idleTimeout is not 5 as sent"),
        ("workers missing", lambda o: o.pop("workers"), "workers is missing from the read-back"),
        ("gpu.pools", lambda o: o["gpu"].update(pools=["AMPERE_48", "ADA_48_PRO"]), "gpu.pools is not what was sent"),
        ("gpu.excludedTypes", lambda o: o["gpu"].update(excludedTypes=[]), "gpu.excludedTypes is not what was sent"),
        ("gpu.count", lambda o: o["gpu"].update(count=2), "gpu.count is not 1 as sent"),
        ("gpu.minCudaVersion", lambda o: o["gpu"].update(minCudaVersion="12.8"), "gpu.minCudaVersion is not 12.4 as sent"),
        ("gpu CUDA pin", lambda o: o["gpu"].update(allowedCudaVersions=["12.4"]), "gpu.allowedCudaVersions is set"),
        ("gpu missing", lambda o: o.pop("gpu"), "gpu is missing from the read-back"),
        ("timeout", lambda o: o.update(timeout=300000), "timeout is not 900000 as sent"),
        ("disk", lambda o: o.update(disk=20), "disk is not 80 as sent"),
        ("templateId", lambda o: o.update(templateId="tpl-placeholder"), "templateId is set"),
        ("networkVolumes", lambda o: o.update(networkVolumes=["vol-placeholder"]), "networkVolumes is set"),
        ("ports", lambda o: o.update(ports=["8888/http"]), "ports is set"),
        ("cpu", lambda o: o.update(cpu={"flavorIds": ["cpu3c"]}), "cpu is set"),
        ("mounts", lambda o: o.update(mounts={"global": [], "network": [{"id": "vol-placeholder"}]}), "mounts is not empty"),
        ("dataCenterIds", lambda o: o.update(dataCenterIds=["EU-SE-1"]), "dataCenterIds is not empty"),
        ("no id", lambda o: o.pop("id"), "the read-back has no endpoint id"),
        # v0.5 [A6]: the scaler, the endpoint type and the registry reference.
        ("scaling type", lambda o: o["scaling"].update(type="REQUEST_COUNT"), "scaling is not {type: QUEUE_DELAY, queueDelay: 4}"),
        ("scaling delay", lambda o: o["scaling"].update(queueDelay=5), "scaling is not {type: QUEUE_DELAY, queueDelay: 4}"),
        ("scaling delay text", lambda o: o["scaling"].update(queueDelay="4"), "scaling is not"),
        ("scaling delay bool", lambda o: o["scaling"].update(queueDelay=True), "scaling is not"),
        ("scaling delay missing", lambda o: o["scaling"].pop("queueDelay"), "scaling is not"),
        ("scaling missing", lambda o: o.pop("scaling"), "scaling is not"),
        ("scaling not an object", lambda o: o.update(scaling="QUEUE_DELAY"), "scaling is not"),
        ("type", lambda o: o.update(type="LOAD_BALANCER"), 'type is not "QUEUE" as sent'),
        ("type missing", lambda o: o.pop("type"), 'type is not "QUEUE" as sent'),
        ("type case", lambda o: o.update(type="queue"), 'type is not "QUEUE" as sent'),
        ("registry not sent", lambda o: o.update(registry="registry-credential-placeholder"), "registry is set, but none was sent"),
    ]

    def setUp(self):
        self.body = build("E2", "schnell")

    def verify(self, mutate=None, *, body=None, payload_arg=None):
        body = body or self.body
        obj = live_object(body)
        if mutate is not None:
            mutate(obj)
        return bodies.verify_endpoint(obj, body, payload_arg or FakePayload())

    def test_a_faithful_read_back_passes(self):
        result = self.verify()
        self.assertEqual(tuple(result), bodies.VERIFIED_FIELDS)
        self.assertEqual(
            result,
            {
                "endpoint_id": "ep-placeholder-0001",
                "ok": True,
                "problems": [],
                "cmd_ok": True,
                "env_keys": sorted(self.body["env"]),
                "payload_ok": True,
                "image_ok": True,
                "flashboot": "OFF",
                "workers": {"min": 0, "max": 1, "idleTimeout": 5},
                "gpu": {
                    "pools": ["AMPERE_48"],
                    "excludedTypes": ["NVIDIA RTX A6000"],
                    "count": 1,
                    "minCudaVersion": "12.4",
                    "allowedCudaVersions": [],
                },
                "scaling_ok": True,
                "type_ok": True,
                "registry_ok": True,
            },
        )
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_the_v05_fields_follow_gpu(self):
        # [A6] ARCHITECTURE "Events": endpoint_verified gains scaling_ok, type_ok and registry_ok.
        self.assertEqual(
            bodies.VERIFIED_FIELDS,
            ("endpoint_id", "ok", "problems", "cmd_ok", "env_keys", "payload_ok", "image_ok", "flashboot", "workers",
             "gpu", "scaling_ok", "type_ok", "registry_ok"),
        )

    def test_every_arm_and_model_round_trips(self):
        for arm in PLAN.arms.values():
            for model in arm.models:
                with self.subTest(arm=arm.id, model=model):
                    result = self.verify(body=build(arm.id, model))
                    self.assertEqual((result["ok"], result["problems"]), (True, []))

    def test_payload_given_as_handler_bytes_or_a_real_payload(self):
        self.assertTrue(self.verify(payload_arg=HANDLER_SOURCE)["payload_ok"])
        self.assertFalse(self.verify(payload_arg=b"print('another handler')\n")["payload_ok"])
        with tempfile.TemporaryDirectory() as d:
            handler = Path(d) / "bench_handler.py"
            handler.write_bytes(b"print('shipped handler')\n")
            shipped = payload.build_payload(handler)
        body = bodies.build_body("E2", "qwen", PLAN, PRIVATE, shipped, run_id_for("E2", "qwen"), NOW, cmd_for=fake_cmd_for)
        result = bodies.verify_endpoint(live_object(body), body, shipped)
        self.assertEqual((result["ok"], result["payload_ok"]), (True, True))

    def test_absent_forms_and_extra_api_fields_are_accepted(self):
        accepted = [
            lambda o: o.pop("args"),
            lambda o: o.pop("entrypoint"),
            lambda o: o.update(args=None, entrypoint=None),
            lambda o: o.update(args=[], entrypoint=""),
            lambda o: o.pop("mounts"),
            lambda o: o.update(mounts={}),
            lambda o: o.update(mounts={"global": None, "network": []}),
            lambda o: o.update(ports="", networkVolumes=None, cpu={}, templateId=""),
            lambda o: o.update(dataCenterIds=None),
            lambda o: o.pop("dataCenterIds"),
            lambda o: o["gpu"].pop("allowedCudaVersions"),
            lambda o: o["gpu"].update(allowedCudaVersions=None),
            lambda o: o["workers"].update(initTimeout=600),
            lambda o: o.update(name=o["name"] + " -fb"),
            lambda o: o.update(version=3, someNewField={"x": 1}),
            lambda o: o["scaling"].update(queueDelay=4.0),  # [A6] numerically equal to 4
            lambda o: o.update(registry=None),  # [A6] no registry was sent: absent, null or empty
            lambda o: o.update(registry=""),
        ]
        for i, mutate in enumerate(accepted):
            with self.subTest(case=i):
                result = self.verify(mutate)
                self.assertEqual((result["ok"], result["problems"]), (True, []))

    def test_list_order_of_pools_and_exclusions_does_not_matter(self):
        body = build("E4", "qwen")
        self.assertTrue(self.verify(lambda o: o["gpu"]["excludedTypes"].reverse(), body=body)["ok"])
        doubled = self.verify(lambda o: o["gpu"]["excludedTypes"].append("NVIDIA L40"), body=body)
        self.assertIn("gpu.excludedTypes is not what was sent", doubled["problems"])

    def test_each_mismatch_is_reported(self):
        for what, mutate, expected in self.MISMATCHES:
            with self.subTest(what):
                result = self.verify(mutate)
                self.assertFalse(result["ok"])
                self.assertIn(expected, "\n".join(result["problems"]))

    def test_flags_follow_the_failing_check(self):
        cases = {
            "cmd_ok": [
                lambda o: o.update(cmd=fake_cmd_for("v3-venv")),
                lambda o: o.update(args="python3 -c x"),
                lambda o: o.update(entrypoint=["/bin/sh"]),
            ],
            "payload_ok": [
                lambda o: o["env"].update(BENCH_HANDLER_B64=b64_of(b"print('other')\n")),
                lambda o: o["env"].pop("BENCH_HANDLER_B64"),
                lambda o: o.pop("env"),
            ],
            "image_ok": [lambda o: o.update(image=f"docker.io/example-namespace/example-other:v0.0.0@sha256:{ZEROS}")],
            "scaling_ok": [lambda o: o["scaling"].update(queueDelay=1), lambda o: o.pop("scaling")],
            "type_ok": [lambda o: o.update(type="LOAD_BALANCER")],
            "registry_ok": [lambda o: o.update(registry="registry-credential-placeholder")],
        }
        flags = set(cases)
        for flag, mutations in cases.items():
            for i, mutate in enumerate(mutations):
                with self.subTest(flag=flag, case=i):
                    result = self.verify(mutate)
                    self.assertFalse(result[flag])
                    self.assertFalse(result["ok"])
                    for other in flags - {flag}:
                        self.assertTrue(result[other], other)

    def test_args_echoing_exactly_the_sent_cmd_are_accepted(self):
        # RunPod v2 stores cmd inside args as {"cmd": [...]} and returns it as stored, so an args
        # value that decodes to exactly the sent cmd (JSON text or object, no entrypoint) passes.
        for echo in (json.dumps({"cmd": self.body["cmd"]}), {"cmd": self.body["cmd"]}, {"cmd": self.body["cmd"], "entrypoint": []}):
            with self.subTest(args=type(echo).__name__):
                result = self.verify(lambda o, e=echo: o.update(args=e))
                self.assertTrue(result["ok"], result["problems"])
                self.assertTrue(result["cmd_ok"])

    def test_args_other_than_the_echo_are_refused(self):
        refused = (
            '{"cmd":["python3"]}',
            json.dumps({"cmd": self.body["cmd"], "entrypoint": ["/bin/sh"]}),
            json.dumps({"cmd": self.body["cmd"], "extra": 1}),
            "python3 -c x",
            "{not json",
        )
        for other in refused:
            with self.subTest(args=other):
                result = self.verify(lambda o, a=other: o.update(args=a))
                self.assertFalse(result["ok"] or result["cmd_ok"])
                self.assertEqual(
                    result["problems"],
                    ["args is set to something other than RunPod's echo of the sent cmd: only cmd may be overridden"],
                )

    def test_the_registry_reference_is_compared_by_id(self):
        # [A6, A5] krea's body carries its account's credential id; the read-back must hold the same.
        body = build("E3", "krea")
        self.assertTrue(self.verify(body=body)["registry_ok"])
        wrong = {
            "another id": lambda o: o.update(registry="other-credential-xyz"),
            "no registry": lambda o: o.pop("registry"),
            "null": lambda o: o.update(registry=None),
            "empty": lambda o: o.update(registry=""),
            "an object": lambda o: o.update(registry={"id": "registry-credential-placeholder"}),
        }
        for what, mutate in wrong.items():
            with self.subTest(read_back=what):
                result = self.verify(mutate, body=body)
                self.assertEqual((result["ok"], result["registry_ok"]), (False, False))
                self.assertIn("registry is not the registry credential id that was sent", result["problems"])
                self.assertNotIn("registry-credential-placeholder", json.dumps(result["problems"]))
                self.assertNotIn("other-credential-xyz", json.dumps(result))

    def test_read_back_values_are_returned_as_read(self):
        def mutate(o):
            o["workers"].update(max=3, idleTimeout=10)
            o["flashboot"] = "FLASHBOOT"
            o["gpu"]["count"] = 2

        result = self.verify(mutate)
        self.assertEqual(result["workers"], {"min": 0, "max": 3, "idleTimeout": 10})
        self.assertEqual((result["flashboot"], result["gpu"]["count"]), ("FLASHBOOT", 2))

    def test_env_values_never_appear_in_the_result(self):
        def mutate(o):
            o["env"]["MODEL_ID"] = "https://secret.example.invalid/leak"
            o["env"]["EXTRA_KEY"] = "another-secret-value"
            o["env"]["BENCH_HANDLER_B64"] = b64_of(b"print('other handler')\n")

        obj = live_object(self.body)
        mutate(obj)
        result = bodies.verify_endpoint(obj, self.body, FakePayload())
        self.assertFalse(result["ok"])
        self.assertIn("EXTRA_KEY", result["env_keys"])
        text = json.dumps(result)
        for value in [*self.body["env"].values(), *obj["env"].values()]:
            if len(value) > 3:  # "1" (HF_HUB_OFFLINE) occurs elsewhere, e.g. in "max": 1
                self.assertNotIn(value, text)

    def test_a_redacted_read_back_cannot_verify_the_payload(self):
        result = bodies.verify_endpoint(bodies.redact_body(live_object(self.body)), self.body, FakePayload())
        self.assertFalse(result["ok"])
        self.assertFalse(result["payload_ok"])
        self.assertIn("env values are redacted", "\n".join(result["problems"]))
        self.assertEqual(result["env_keys"], sorted(self.body["env"]))

    def test_a_missing_or_malformed_read_back(self):
        missing = bodies.verify_endpoint(None, self.body, FakePayload())
        self.assertEqual(tuple(missing), bodies.VERIFIED_FIELDS)
        self.assertEqual((missing["ok"], missing["problems"]), (False, ["the endpoint could not be read back (404)"]))
        self.assertEqual((missing["cmd_ok"], missing["payload_ok"], missing["image_ok"]), (False, False, False))
        self.assertEqual((missing["scaling_ok"], missing["type_ok"], missing["registry_ok"]), (False, False, False))
        self.assertIsNone(missing["workers"])
        malformed = bodies.verify_endpoint(["not", "an", "object"], self.body, FakePayload())
        self.assertEqual(malformed["problems"], ["the read-back is not a JSON object"])

    def test_bad_arguments_are_programming_errors(self):
        obj = live_object(self.body)
        for bad in ("not a payload", object(), None, type("P", (), {"sha256": "x"})()):
            with self.subTest(payload=bad), self.assertRaisesRegex(BodyError, "payload must be"):
                bodies.verify_endpoint(obj, self.body, bad)
        with self.assertRaisesRegex(BodyError, "body must be"):
            bodies.verify_endpoint(obj, None, FakePayload())


class RedactTests(unittest.TestCase):
    def test_env_values_are_replaced_by_their_sha256(self):
        body = build("E3", "krea")
        redacted = bodies.redact_body(body)
        self.assertEqual(set(redacted["env"]), set(body["env"]))
        for key, value in body["env"].items():
            self.assertEqual(redacted["env"][key], "<sha256:" + hashlib.sha256(value.encode()).hexdigest() + ">")
        text = json.dumps(redacted)
        for value in body["env"].values():
            if len(value) > 3:  # "1" (HF_HUB_OFFLINE) occurs elsewhere, e.g. in "max": 1
                self.assertNotIn(value, text)
        self.assertEqual({k: v for k, v in redacted.items() if k != "env"}, {k: v for k, v in body.items() if k != "env"})

    def test_original_is_not_modified(self):
        body = build()
        before = copy.deepcopy(body)
        bodies.redact_body(body)
        self.assertEqual(body, before)

    def test_api_shapes_are_redacted_too(self):
        response = {"id": "ep-placeholder", "env": {"MODEL_ID": "x"}, "template": {"env": {"K": "v"}}, "workers": {"max": 1}}
        redacted = bodies.redact_body(response)
        self.assertTrue(redacted["template"]["env"]["K"].startswith("<sha256:"))
        self.assertEqual(redacted["workers"], {"max": 1})
        self.assertTrue(bodies.redact_body({"env": [{"key": "K", "value": "v"}]})["env"].startswith("<sha256:"))
        self.assertEqual(bodies.redact_body({"name": "n"}), {"name": "n"})


class ImportHygieneTests(unittest.TestCase):
    def test_config_and_bodies_import_only_the_standard_library_and_not_payload(self):
        code = (
            "import sys\n"
            "before = set(sys.modules)\n"
            "import s2zbench.config, s2zbench.bodies\n"
            "new = {m.split('.')[0] for m in set(sys.modules) - before}\n"
            "print(sorted(m for m in new if m not in sys.stdlib_module_names and m != 's2zbench'))\n"
            "print('s2zbench.payload' in sys.modules)\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.split("\n")[:2], ["[]", "False"])


if __name__ == "__main__":
    unittest.main()

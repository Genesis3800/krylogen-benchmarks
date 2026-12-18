"""Build, validate and verify the bodies of the harness's throwaway endpoints.

Why a separate validator: the body is the last thing between the driver and a POST that spends
money, so it is checked on its own terms against the plan and the private config, whatever code
produced it. `build_body` runs it too, so no unchecked body can be built. The same goes for the
only PATCH the harness may ever send (`validate_patch_body`) and for the read-back after a
create (`verify_endpoint`), which proves that RunPod stored what was sent before any job is paid
for.

Every check reports all the rules a body breaks at once. Messages name keys, never env values or
private identifiers.

Standard library only. payload.py is imported lazily, only when no `cmd_for` is passed or when a
read-back payload is decoded, so this module imports without it and tests can inject a fake.
"""

from __future__ import annotations

import binascii
import datetime as _dt
import hashlib
import json
import re
import zlib
from typing import Any, Callable, Mapping, Sequence

from s2zbench.config import (
    ARM_ID_RE,
    ENDPOINT_TAG_CHARS,
    FLASHBOOT_MODES,
    IDLE_TIMEOUT_S_RANGE,
    MODEL_KEY_RE,
    SHA256_HEX_RE,
    TIMEOUT_MS_RANGE,
    Arm,
    ConfigError,
    Gpu,
    Image,
    Model,
    Plan,
    Private,
    endpoint_tag,
    resolve_arm,
    to_utc,
)
from s2zbench.constants import BENCH_PREFIX

CmdFor = Callable[[str], Sequence[str]]

BODY_KEYS = frozenset(
    {"name", "type", "image", "cmd", "disk", "env", "gpu", "workers", "scaling", "flashboot", "timeout", "dataCenterIds"}
)
OPTIONAL_BODY_KEYS = frozenset({"registry"})
GPU_KEYS = frozenset({"pools", "excludedTypes", "count", "minCudaVersion"})
WORKER_KEYS = frozenset({"min", "max", "idleTimeout"})
WORKER_ORDER = ("min", "max", "idleTimeout")
SCALING = {"type": "QUEUE_DELAY", "queueDelay": 4}
FLASHBOOT_NAME_SUFFIX = " -fb"  # RunPod once appended this to the names of FlashBoot endpoints

PAYLOAD_ENV_KEY = "BENCH_HANDLER_B64"
# Moves sys.path[0], so `import generator` and `import safety` could resolve to other code:
# tests only, and only with validate_body(..., allow_test_env=True).
TEST_ENV_KEY = "BENCH_APP_ROOT"
ENV_REQUIRED = ("MODEL_ID", "HF_HUB_OFFLINE", PAYLOAD_ENV_KEY, "BENCH_RUN_ID", "BENCH_SALT_ID")
ENV_ALLOWED = frozenset(ENV_REQUIRED) | {TEST_ENV_KEY}
# Named separately only to give a sharper message; the allow-list already refuses them.
ENV_NEVER = frozenset(
    {
        "APP_INTERNAL_API_BASE", "INTERNAL_API_SECRET", "MOCK_GENERATION", "MODEL_DIR", "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN", "RUNPOD_EXECUTION_BUDGET_S", "FA_VERSION", "USE_BF16_ROPE", "DEBUG_MEM", "RANK",
    }
)
SECRET_ENV_PREFIX = "RUNPOD_SECRET_"
FORBIDDEN_ENV_SUBSTRINGS = ("{{", "http", "workers.dev")  # matched case-insensitively

# The launch contract (ARCHITECTURE.md "GPU images"): only cmd is sent, as interpreter + DECODER.
LAUNCH_PREFIX = {"v2-nvidia": ("python3", "-u", "-c"), "v3-venv": ("/opt/venv/bin/python", "-c")}
FORBIDDEN_PYTHON_FLAGS = frozenset({"-I", "-E", "-S", "-P", "-B"})

# s2zb-<arm lowercase>-<model>-<YYYYmmddHHMM>-<tag> (ARCHITECTURE.md "Run ids and names"). Arm ids
# hold no '-', and the stamp and tag have fixed widths, so the model key parses unambiguously.
NAME_FORMAT = BENCH_PREFIX + "<arm>-<model>-<YYYYmmddHHMM>-<tag>"
NAME_RE = re.compile(
    re.escape(BENCH_PREFIX)
    + r"(?P<arm>[a-z][a-z0-9]{0,15})-(?P<model>[a-z][a-z0-9-]{0,31})-(?P<stamp>\d{12})"
    + rf"-(?P<tag>[0-9a-f]{{{ENDPOINT_TAG_CHARS}}})"
)
# The repo's Blackwell rule (endpoint_checks.py): "Blackwell" or a B100/B200/B300/GB200-style
# name, in the type id or its display name. torch cu124 has no kernels for these GPUs.
BLACKWELL_RE = re.compile(r"blackwell|(?<![A-Za-z0-9])G?B[123]00(?![0-9])", re.IGNORECASE)

# Settings a benchmark endpoint never has. The API may return them as null, "", [] or {}. These
# are the fields the repo's production read-back check refuses, so a faithful GET leaves them
# empty; mounts and dataCenterIds are checked on their own.
READBACK_FORBIDDEN = ("templateId", "networkVolumes", "ports", "cpu")
GPU_READBACK_KEYS = ("pools", "excludedTypes", "count", "minCudaVersion", "allowedCudaVersions")
# The endpoint_verified event fields (ARCHITECTURE.md "Events"), in the order verify returns them;
# v0.5 adds the last three [A6].
VERIFIED_FIELDS = (
    "endpoint_id", "ok", "problems", "cmd_ok", "env_keys", "payload_ok", "image_ok", "flashboot", "workers", "gpu",
    "scaling_ok", "type_ok", "registry_ok",
)


class BodyError(ValueError):
    """The body breaks one or more rules; `problems` lists each one."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("endpoint body rejected:\n- " + "\n- ".join(self.problems))


# ---- building ----------------------------------------------------------------------------------


def build_body(
    arm: Arm | str,
    model_key: str,
    plan: Plan,
    private: Private,
    payload: Any,
    run_id: str,
    now: float | _dt.datetime,
    *,
    cmd_for: CmdFor | None = None,
) -> dict[str, Any]:
    """The POST /v2/serverless body for one run, built only from allow-listed parts.

    `payload` is a payload.Payload (its `.b64` is used) or the base64 text itself; `now` is a Unix
    time or an aware datetime, used for the name's minute in UTC. The result is validated before
    it is returned."""
    try:
        arm = resolve_arm(plan, arm)
    except ConfigError as exc:
        raise BodyError([str(exc)]) from None
    if model_key not in arm.models:
        raise BodyError([f"arm {arm.id} does not run model {model_key!r}; it runs {', '.join(arm.models)}"])
    if not isinstance(run_id, str) or not run_id.strip():
        raise BodyError(["run_id must be a non-empty string"])
    model, gpu = plan.models[model_key], plan.gpus[arm.gpu]
    image = _image_for(private, model_key)
    cmd_for = cmd_for or _default_cmd_for()
    body: dict[str, Any] = {
        "name": endpoint_name(arm.id, model_key, now, run_id),
        "type": "QUEUE",
        "image": image.ref,
        "cmd": list(cmd_for(model.convention)),
        "disk": model.disk_gb,
        "env": {
            "MODEL_ID": model.model_id,
            "HF_HUB_OFFLINE": "1",
            PAYLOAD_ENV_KEY: _payload_b64(payload),
            "BENCH_RUN_ID": run_id,
            "BENCH_SALT_ID": private.salt.id,
        },
        "gpu": {
            "pools": list(gpu.pools),
            "excludedTypes": list(gpu.excluded_types),
            "count": 1,
            "minCudaVersion": model.min_cuda,
        },
        "workers": {"min": 0, "max": 1, "idleTimeout": arm.idle_timeout_s},
        "scaling": dict(SCALING),
        "flashboot": arm.flashboot,
        "timeout": model.timeout_ms,
        "dataCenterIds": [],
    }
    if model.needs_registry:
        body["registry"] = _registry_for(private, image)
    validate_body(body, plan, private, cmd_for=cmd_for)
    return body


def endpoint_name(arm_id: str, model_key: str, now: float | _dt.datetime, run_id: str) -> str:
    """s2zb-<arm lowercase>-<model>-<YYYYmmddHHMM>-<tag>, in UTC, where tag = sha256(run_id)[:6].

    The minute keeps names readable in the console; the tag ties the name to one run, so two
    creates in the same minute cannot be confused and a re-list after a lost create answer can
    match this run's endpoint by its exact name."""
    if not isinstance(arm_id, str) or not ARM_ID_RE.fullmatch(arm_id):
        raise BodyError(["arm_id must be a plan arm id: a letter, then letters or digits"])
    if not isinstance(model_key, str) or not MODEL_KEY_RE.fullmatch(model_key):
        raise BodyError(["model_key must be a plan model key: lowercase letters, digits and '-'"])
    try:
        stamp, tag = to_utc(now).strftime("%Y%m%d%H%M"), endpoint_tag(run_id)
    except ConfigError as exc:
        raise BodyError([str(exc)]) from None
    return f"{BENCH_PREFIX}{arm_id.lower()}-{model_key}-{stamp}-{tag}"


def _payload_b64(payload: Any) -> str:
    b64 = payload if isinstance(payload, str) else getattr(payload, "b64", None)
    if not isinstance(b64, str) or not b64:
        raise BodyError(["payload must be a payload.Payload or its base64 text"])
    return b64


def _image_for(private: Private, model_key: str) -> Image:
    image = private.images.get(model_key)
    if image is None:
        raise BodyError([f"private config has no [images.{model_key}]"])
    return image


def _registry_for(private: Private, image: Image) -> str:
    account = private.accounts.get(image.account)
    cred = account.registry.get(image.model) if account else None
    if not cred:
        raise BodyError([f"accounts.{image.account}.registry has no credential id for {image.model!r}"])
    return cred


def _default_cmd_for() -> CmdFor:
    """Import payload only when needed, so this module imports (and tests run) without it."""
    from s2zbench import payload  # deliberate lazy import

    return payload.cmd_for


# ---- validating a create body ------------------------------------------------------------------


def validate_body(
    body: Any,
    plan: Plan,
    private: Private,
    catalog: Any = None,
    *,
    allow_test_env: bool = False,
    cmd_for: CmdFor | None = None,
) -> None:
    """Raise BodyError unless the body obeys every rule in ARCHITECTURE.md "bodies.py".

    The arm and model come from the name, so a body is checked against what its own name claims.
    With `catalog` (catalog_gpus() rows, or the raw {"gpus": [...]} response), the GPU exclusions
    are also checked against the live pools. `allow_test_env` admits BENCH_APP_ROOT, which only
    tests may set."""
    if not isinstance(body, dict):
        raise BodyError(["body must be a JSON object"])
    problems: list[str] = []
    _check_keys(body, problems)
    match = _parse_name(body.get("name"), problems)
    target = _resolve_target(match, plan, problems) if match else None
    if match:
        _check_name_tag(match, body.get("env"), problems)
    _check_fixed_fields(body, problems)
    _check_workers(body, target, problems)
    _check_flashboot(body, target, problems)
    _check_timeout(body, target, problems)
    _check_env(body, target, private, problems, allow_test_env=allow_test_env)
    _check_gpu(body, target, plan, problems)
    if target is not None:
        _arm, model = target
        _check_image(body, model, private, problems)
        _check_cmd(body, model, cmd_for or _default_cmd_for(), problems)
        _check_registry(body, model, private, problems)
        _check_disk(body, model, problems)
    if catalog is not None and isinstance(body.get("gpu"), dict):
        _check_catalog(body["gpu"], catalog, problems)
    if problems:
        raise BodyError(problems)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _short(text: str, limit: int = 80) -> str:
    """repr() of a name, cut to `limit` characters, for messages."""
    return repr(text if len(text) <= limit else text[: limit - 3] + "...")


def _check_keys(body: dict[str, Any], problems: list[str]) -> None:
    for key in ("entrypoint", "args"):
        if key in body:
            problems.append(f"{key} must not be sent: only cmd is overridden and the image keeps its ENTRYPOINT")
    unknown = sorted(str(k) for k in body if k not in BODY_KEYS | OPTIONAL_BODY_KEYS | {"entrypoint", "args"})
    if unknown:
        problems.append(f"unknown key(s): {', '.join(unknown)}")
    missing = sorted(BODY_KEYS - set(body))
    if missing:
        problems.append(f"missing key(s): {', '.join(missing)}")


def _parse_name(name: Any, problems: list[str]) -> re.Match[str] | None:
    """Accept only names this harness builds. Names of other endpoints are never echoed."""
    if not isinstance(name, str) or not name.startswith(BENCH_PREFIX):
        problems.append(f"name must start with {BENCH_PREFIX!r}")
        return None
    match = NAME_RE.fullmatch(name)
    if match is None:
        problems.append(f"name {_short(name)} is not {NAME_FORMAT} in lowercase")
        return None
    try:
        _dt.datetime.strptime(match["stamp"], "%Y%m%d%H%M")
    except ValueError:
        problems.append(f"name {_short(name)} has an impossible date")
        return None
    return match


def _resolve_target(match: re.Match[str], plan: Plan, problems: list[str]) -> tuple[Arm, Model] | None:
    """Find the arm and model the name claims, so the body can be checked against them."""
    arm = next((a for a in plan.arms.values() if a.id.lower() == match["arm"]), None)
    if arm is None:
        problems.append(f"name {_short(match.string)} names an arm the plan does not define")
        return None
    if match["model"] not in arm.models:
        problems.append(f"name {_short(match.string)} names a model arm {arm.id} does not run")
        return None
    return arm, plan.models[match["model"]]


def _check_name_tag(match: re.Match[str], env: Any, problems: list[str]) -> None:
    """The tag binds the name to the run: it must be sha256(env BENCH_RUN_ID)[:6]."""
    run_id = env.get("BENCH_RUN_ID") if isinstance(env, dict) else None
    if isinstance(run_id, str) and run_id.strip() and match["tag"] != endpoint_tag(run_id):
        problems.append("name tag must be sha256(env BENCH_RUN_ID)[:6]: the name and the run id disagree")


def _check_fixed_fields(body: dict[str, Any], problems: list[str]) -> None:
    if "type" in body and body["type"] != "QUEUE":
        problems.append('type must be "QUEUE"')
    if "scaling" in body and body["scaling"] != SCALING:
        problems.append("scaling must be {type: QUEUE_DELAY, queueDelay: 4}")
    if "dataCenterIds" in body and body["dataCenterIds"] != []:
        problems.append("dataCenterIds must be an empty list (no data-centre pin)")


def _check_workers(body: dict[str, Any], target: tuple[Arm, Model] | None, problems: list[str]) -> None:
    workers = body.get("workers")
    if workers is None:
        return  # reported as a missing key
    if not isinstance(workers, dict) or set(workers) != WORKER_KEYS:
        problems.append("workers must hold exactly min, max and idleTimeout")
        return
    if not (_is_int(workers["min"]) and workers["min"] == 0 and _is_int(workers["max"]) and workers["max"] == 1):
        problems.append("workers must be min 0 / max 1")
    idle, (lo, hi) = workers["idleTimeout"], IDLE_TIMEOUT_S_RANGE
    if not _is_int(idle) or not lo <= idle <= hi:
        problems.append(f"workers.idleTimeout must be an integer from {lo} to {hi}")
    elif target is not None and idle != target[0].idle_timeout_s:
        problems.append(f"workers.idleTimeout must be {target[0].idle_timeout_s} (plan arms.{target[0].id})")


def _check_flashboot(body: dict[str, Any], target: tuple[Arm, Model] | None, problems: list[str]) -> None:
    if "flashboot" not in body:
        return
    flashboot = body["flashboot"]
    if not isinstance(flashboot, str) or flashboot not in FLASHBOOT_MODES:
        problems.append(f"flashboot must be OFF or FLASHBOOT, not {flashboot!r}")
    elif target is not None and flashboot != target[0].flashboot:
        problems.append(f"flashboot must be {target[0].flashboot} (plan arms.{target[0].id})")


def _check_timeout(body: dict[str, Any], target: tuple[Arm, Model] | None, problems: list[str]) -> None:
    if "timeout" not in body:
        return
    timeout, (lo, hi) = body["timeout"], TIMEOUT_MS_RANGE
    if not _is_int(timeout) or not lo <= timeout <= hi:
        problems.append(f"timeout must be an integer from {lo} to {hi} ms")
    elif target is not None and timeout != target[1].timeout_ms:
        problems.append(f"timeout must be {target[1].timeout_ms} (plan models.{target[1].key}.timeout_ms)")


def _check_env(
    body: dict[str, Any],
    target: tuple[Arm, Model] | None,
    private: Private,
    problems: list[str],
    *,
    allow_test_env: bool,
) -> None:
    """Allow-list only. Values are never echoed: a bad one could be a secret or a production URL."""
    if "env" not in body:
        return
    env = body["env"]
    if not isinstance(env, dict):
        problems.append("env must be an object of string values")
        return
    for key in sorted(map(str, env)):
        if key in ENV_NEVER or key.startswith(SECRET_ENV_PREFIX):
            problems.append(f"env key {key} must never be set on a benchmark endpoint")
        elif key == TEST_ENV_KEY and not allow_test_env:
            problems.append(f"env key {key} is for tests only (validate_body(..., allow_test_env=True))")
        elif key not in ENV_ALLOWED:
            problems.append(f"env key {key} is not in the allow-list")
    for key in ENV_REQUIRED:
        if not env.get(key):
            problems.append(f"env {key} is missing or empty")
    for key, value in env.items():
        problems.extend(_env_value_problems(str(key), value, private))
    if env.get("HF_HUB_OFFLINE") not in (None, "1"):
        problems.append('env HF_HUB_OFFLINE must be "1"')
    if env.get("BENCH_SALT_ID") not in (None, private.salt.id):
        problems.append("env BENCH_SALT_ID must equal the private salt id")
    if target is not None and env.get("MODEL_ID") not in (None, target[1].model_id):
        problems.append(f"env MODEL_ID must equal plan models.{target[1].key}.model_id (the image's own value)")
    root = env.get(TEST_ENV_KEY)
    if allow_test_env and isinstance(root, str) and (not root.startswith("/") or re.search(r"[\s'\"]", root)):
        problems.append(f"env {TEST_ENV_KEY} must be an absolute path without whitespace or quotes")


def _env_value_problems(key: str, value: Any, private: Private) -> list[str]:
    if not isinstance(value, str):
        return [f"env {key} must be a string"]
    problems = []
    if private.salt.value and private.salt.value in value:
        problems.append(f"env {key} contains the salt value; only the salt id may reach a worker")
    if key == PAYLOAD_ENV_KEY:
        # Strict base64 cannot hold "{{" or "workers.dev" or a readable URL; the letters "http" can
        # turn up in it by chance, so the substring rule below does not apply to this one key.
        if not _is_strict_base64(value):
            problems.append(f"env {key} must be strict base64 text")
        return problems
    lowered = value.lower()
    problems.extend(f"env {key} contains {bad!r}" for bad in FORBIDDEN_ENV_SUBSTRINGS if bad in lowered)
    return problems


def _is_strict_base64(value: str) -> bool:
    """Canonical base64 only: alphabet characters, whole 4-character groups, padding at the end."""
    if not value or len(value) % 4:
        return False
    try:
        binascii.a2b_base64(value, strict_mode=True)
    except ValueError:  # binascii.Error, and non-ASCII text
        return False
    return True


def _check_gpu(body: dict[str, Any], target: tuple[Arm, Model] | None, plan: Plan, problems: list[str]) -> None:
    if "gpu" not in body:
        return
    gpu = body["gpu"]
    if not isinstance(gpu, dict) or set(gpu) != GPU_KEYS:
        problems.append("gpu must hold exactly pools, excludedTypes, count and minCudaVersion")
        return
    if not (_is_int(gpu["count"]) and gpu["count"] == 1):
        problems.append("gpu.count must be 1")
    if target is None:
        return
    arm, model = target
    planned = plan.gpus[arm.gpu]
    if gpu["pools"] != list(planned.pools):
        problems.append(f"gpu.pools must equal plan gpus.{planned.name}.pools")
    if gpu["excludedTypes"] != list(planned.excluded_types):
        problems.append(f"gpu.excludedTypes must equal plan gpus.{planned.name}.excluded_types")
    if gpu["minCudaVersion"] != model.min_cuda:
        problems.append(f"gpu.minCudaVersion must be {model.min_cuda!r} (plan models.{model.key}.min_cuda)")


def _check_image(body: dict[str, Any], model: Model, private: Private, problems: list[str]) -> None:
    image = private.images.get(model.key)
    if image is None:
        problems.append(f"private config has no [images.{model.key}]")
    elif body.get("image") != image.ref:
        problems.append(f"image does not equal private images.{model.key}.ref")


def _check_disk(body: dict[str, Any], model: Model, problems: list[str]) -> None:
    if "disk" in body and (not _is_int(body["disk"]) or body["disk"] != model.disk_gb):
        problems.append(f"disk must be {model.disk_gb} (plan models.{model.key}.disk_gb)")


def _check_cmd(body: dict[str, Any], model: Model, cmd_for: CmdFor, problems: list[str]) -> None:
    expected = list(cmd_for(model.convention))
    for problem in launch_contract_problems(expected, model.convention):
        problems.append(f"cmd_for({model.convention!r}) breaks the launch contract: {problem}")
    if body.get("cmd") != expected:
        problems.append(f"cmd is not exactly cmd_for({model.convention!r})")


def launch_contract_problems(cmd: Any, convention: str) -> list[str]:
    """Check a cmd against the launch contract on its own, so a faulty cmd_for is caught too."""
    prefix = LAUNCH_PREFIX.get(convention)
    if prefix is None:
        return [f"unknown convention {convention!r}"]
    if not isinstance(cmd, list) or not all(isinstance(arg, str) for arg in cmd):
        return ["cmd must be a list of strings"]
    problems = []
    if len(cmd) != len(prefix) + 1 or tuple(cmd[:-1]) != prefix or not cmd[-1]:
        problems.append(f"cmd must be {list(prefix)} followed by the DECODER string")
    if FORBIDDEN_PYTHON_FLAGS & set(cmd):
        problems.append("cmd must not pass -I, -E, -S, -P or -B")
    if any(re.search(r"[\s']", arg) for arg in cmd):
        problems.append("cmd arguments must hold no whitespace and no single quotes")
    return problems


def _check_registry(body: dict[str, Any], model: Model, private: Private, problems: list[str]) -> None:
    if not model.needs_registry:
        if "registry" in body:
            problems.append(f"registry must not be sent for {model.key} (needs_registry is false)")
        return
    image = private.images.get(model.key)
    account = private.accounts.get(image.account) if image else None
    expected = account.registry.get(model.key) if account else None
    if "registry" not in body:
        problems.append(f"registry is required for {model.key} (its image repo is private)")
    elif not expected or body["registry"] != expected:
        problems.append(f"registry must equal the credential id in the private config for {model.key}")


def _check_catalog(gpu: dict[str, Any], catalog: Any, problems: list[str]) -> None:
    """Each excluded type exists in a listed pool, at least one type remains, and every Blackwell
    type in the pools is excluded (the image's torch build has no kernels for it)."""
    try:
        by_id = _catalog_by_id(catalog)
    except BodyError as exc:
        problems.extend(exc.problems)
        return
    pools = gpu.get("pools") if isinstance(gpu.get("pools"), list) else []
    excluded = gpu.get("excludedTypes") if isinstance(gpu.get("excludedTypes"), list) else []
    in_pools = [row for row in by_id.values() if row.get("pool") in pools]
    for pool in pools:
        if not any(row.get("pool") == pool for row in in_pools):
            problems.append(f"gpu pool {pool!r} has no GPU types in the catalog")
    for type_id in excluded:
        row = by_id.get(type_id)
        if row is None:
            problems.append(f"excluded type {type_id!r} is not in the catalog")
        elif row.get("pool") not in pools:
            problems.append(f"excluded type {type_id!r} belongs to pool {row.get('pool')!r}, not to a listed pool")
    if in_pools and all(row["id"] in excluded for row in in_pools):
        problems.append("no GPU type remains in the pools after the exclusions")
    for row in in_pools:
        if is_blackwell(row) and row["id"] not in excluded:
            problems.append(f"Blackwell type {row['id']!r} in pool {row.get('pool')!r} must be excluded")


def is_blackwell(row: Mapping[str, Any]) -> bool:
    """True if the catalog row's id or display name marks a Blackwell GPU."""
    return any(BLACKWELL_RE.search(str(row.get(key) or "")) for key in ("id", "name", "displayName"))


# ---- GPU types of an endpoint --------------------------------------------------------------------


def pool_types(gpu: Gpu | Mapping[str, Any], catalog: Any) -> list[str]:
    """Every catalog GPU type id in the gpu's pools, excluded types included, sorted.

    Why the excluded types count here: a past platform bug placed and billed workers on excluded
    types, so run_start records the rates of every type a worker could land on. `gpu` is a plan
    GPU (config.Gpu) or a body gpu block; `catalog` is catalog_gpus() rows or the raw
    {"gpus": [...]} response. Ids and pools are compared exactly, never case-folded."""
    pools, _excluded = _gpu_pools(gpu)
    return sorted(type_id for type_id, row in _catalog_by_id(catalog).items() if row.get("pool") in pools)


def allowed_types(gpu: Gpu | Mapping[str, Any], catalog: Any) -> list[str]:
    """pool_types minus the excluded types: the GPU types a worker of this endpoint may run on.
    A RUNNING worker on any other type stops the run (SpendGuard, "unexpected_gpu")."""
    _pools, excluded = _gpu_pools(gpu)
    return [type_id for type_id in pool_types(gpu, catalog) if type_id not in excluded]


def _gpu_pools(gpu: Any) -> tuple[tuple[str, ...], frozenset[str]]:
    """(pools, excluded type ids) from a config.Gpu or a body gpu block."""
    if isinstance(gpu, Gpu):
        pools, excluded = gpu.pools, gpu.excluded_types
    elif isinstance(gpu, Mapping):
        pools, excluded = gpu.get("pools"), gpu.get("excludedTypes", gpu.get("excluded_types", ()))
    else:
        raise BodyError(["gpu must be a plan GPU (config.Gpu) or a body gpu block"])
    if not _is_str_list(pools) or not pools:
        raise BodyError(["gpu pools must be a non-empty list of pool ids"])
    if not _is_str_list(excluded):
        raise BodyError(["gpu excluded types must be a list of GPU type ids"])
    return tuple(pools), frozenset(excluded)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value)


def _catalog_by_id(catalog: Any) -> dict[str, Mapping[str, Any]]:
    """catalog_gpus() rows, or the raw {"gpus": [...]} response, keyed by exact type id."""
    rows = catalog.get("gpus") if isinstance(catalog, Mapping) else catalog
    if not isinstance(rows, (list, tuple)):
        raise BodyError(['catalog must be a list of GPU types, or {"gpus": [...]}'])
    return {row["id"]: row for row in rows if isinstance(row, Mapping) and isinstance(row.get("id"), str)}


# ---- the only PATCH ------------------------------------------------------------------------------


def validate_patch_body(body: Any, idle_timeout_s: int) -> None:
    """Raise BodyError unless `body` is exactly {"workers": {"min": 0, "max": 0, "idleTimeout":
    idle_timeout_s}}, with integers and no other key.

    Why so narrow: scaling to zero for teardown is the only edit the harness makes. Any other
    PATCH could add an always-on worker the spend guard would not see, or copy a template's env
    (and with it production secrets) into a bench endpoint."""
    lo, hi = IDLE_TIMEOUT_S_RANGE
    if not _is_int(idle_timeout_s) or not lo <= idle_timeout_s <= hi:
        raise BodyError([f"idle_timeout_s must be an integer from {lo} to {hi}"])
    if not isinstance(body, dict):
        raise BodyError(["PATCH body must be a JSON object"])
    problems = []
    extra = sorted(str(k) for k in body if k != "workers")
    if extra:
        problems.append(f"PATCH body may hold only workers, not {', '.join(extra)}")
    workers = body.get("workers")
    if not isinstance(workers, dict):
        problems.append("PATCH body must hold workers {min: 0, max: 0, idleTimeout}")
    else:
        if set(workers) != WORKER_KEYS:
            problems.append("PATCH workers must hold exactly min, max and idleTimeout")
        for key, want in (("min", 0), ("max", 0), ("idleTimeout", idle_timeout_s)):
            if key in workers and not (_is_int(workers[key]) and workers[key] == want):
                problems.append(f"PATCH workers.{key} must be the integer {want}")
    if problems:
        raise BodyError(problems)


# ---- verifying the live endpoint ---------------------------------------------------------------


def verify_endpoint(obj: Any, body: Mapping[str, Any], payload: Any) -> dict[str, Any]:
    """Compare the live endpoint with the body that was sent, before any job is paid for.

    `obj` is the GET with plaintext env (api.get_endpoint_raw_env), or None after a 404. `payload`
    is the handler's source bytes or a payload.Payload (its sha256). Returns the endpoint_verified
    event fields (VERIFIED_FIELDS): endpoint_id, ok, problems, cmd_ok, env_keys, payload_ok,
    image_ok, flashboot, workers and gpu as read back, and (v0.5, A6) scaling_ok, type_ok and
    registry_ok: the scaler is QUEUE_DELAY with queueDelay 4, the endpoint type is QUEUE, and the
    registry reference is the credential id that was sent (or absent when none was sent). A
    different scaler or type would change when workers start, and a different registry could pull
    another image, so a run must not pay for a job on such an endpoint.

    Only what the harness sent is compared; fields the API adds (version, createdAt, requestUrls,
    workers.initTimeout, ...) are ignored. A settings field returned as null, "", [] or {} counts
    as absent. The result holds env key names only, never env values or the registry id."""
    if not isinstance(body, Mapping):
        raise BodyError(["body must be the endpoint body that was sent"])
    expected_sha256 = _payload_sha256(payload)
    if not isinstance(obj, Mapping):
        reason = "the endpoint could not be read back (404)" if obj is None else "the read-back is not a JSON object"
        return _verified(None, [reason], cmd_ok=False, env_keys=None, payload_ok=False, image_ok=False)
    problems: list[str] = []
    endpoint_id = obj.get("id") if isinstance(obj.get("id"), str) and obj.get("id") else None
    if endpoint_id is None:
        problems.append("the read-back has no endpoint id")
    if not _name_matches(obj.get("name"), body.get("name")):
        problems.append(f"name is not the name that was sent (exact, or plus {FLASHBOOT_NAME_SUFFIX!r})")
    image_ok = obj.get("image") == body.get("image")
    if not image_ok:
        problems.append("image is not the image that was sent")
    cmd_ok = _verify_cmd(obj, body, problems)
    env_keys, payload_ok = _verify_env(obj, body, expected_sha256, problems)
    if obj.get("flashboot") != body.get("flashboot"):
        problems.append(f"flashboot is not {body.get('flashboot')} as sent")
    workers = _verify_workers(obj, body, problems)
    gpu = _verify_gpu(obj, body, problems)
    for key in ("timeout", "disk"):
        if not _same_int(obj.get(key), body.get(key)):
            problems.append(f"{key} is not {body.get(key)} as sent")
    scaling_ok = _verify_scaling(obj.get("scaling"), problems)
    type_ok = _verify_type(obj.get("type"), problems)
    registry_ok = _verify_registry(obj.get("registry"), body.get("registry"), problems)
    _verify_nothing_else(obj, problems)
    return _verified(
        endpoint_id, problems, cmd_ok=cmd_ok, env_keys=env_keys, payload_ok=payload_ok, image_ok=image_ok,
        flashboot=obj.get("flashboot"), workers=workers, gpu=gpu, scaling_ok=scaling_ok, type_ok=type_ok,
        registry_ok=registry_ok,
    )


def _verified(
    endpoint_id: str | None,
    problems: list[str],
    *,
    cmd_ok: bool,
    env_keys: list[str] | None,
    payload_ok: bool,
    image_ok: bool,
    flashboot: Any = None,
    workers: dict[str, Any] | None = None,
    gpu: dict[str, Any] | None = None,
    scaling_ok: bool = False,
    type_ok: bool = False,
    registry_ok: bool = False,
) -> dict[str, Any]:
    return {
        "endpoint_id": endpoint_id, "ok": not problems, "problems": problems, "cmd_ok": cmd_ok,
        "env_keys": env_keys, "payload_ok": payload_ok, "image_ok": image_ok, "flashboot": flashboot,
        "workers": workers, "gpu": gpu, "scaling_ok": scaling_ok, "type_ok": type_ok, "registry_ok": registry_ok,
    }


def _verify_scaling(live: Any, problems: list[str]) -> bool:
    """[A6] type QUEUE_DELAY and queueDelay numerically 4. RunPod's schema makes queueDelay a
    number, so a read-back of 4.0 is the same setting; a string or a bool is not."""
    want = SCALING["queueDelay"]
    delay = live.get("queueDelay") if isinstance(live, Mapping) else None
    ok = (
        isinstance(live, Mapping)
        and live.get("type") == SCALING["type"]
        and isinstance(delay, (int, float)) and not isinstance(delay, bool) and delay == want
    )
    if not ok:
        problems.append(f"scaling is not {{type: {SCALING['type']}, queueDelay: {want}}} as sent")
    return ok


def _verify_type(live: Any, problems: list[str]) -> bool:
    """[A6] The endpoint type the body always sends."""
    ok = live == "QUEUE"
    if not ok:
        problems.append('type is not "QUEUE" as sent')
    return ok


def _verify_registry(live: Any, sent: Any, problems: list[str]) -> bool:
    """[A6, A5] The registry reference, compared by id: the credential id that was sent, or none
    (absent, null or empty) when none was sent. Messages never name the id."""
    if _absent(sent):
        ok = _absent(live)
        if not ok:
            problems.append("registry is set, but none was sent")
        return ok
    ok = isinstance(live, str) and live == sent
    if not ok:
        problems.append("registry is not the registry credential id that was sent")
    return ok


def _payload_sha256(payload: Any) -> str:
    """The SHA-256 the decoded BENCH_HANDLER_B64 must have."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(payload)).hexdigest()
    sha256 = getattr(payload, "sha256", None)
    if isinstance(sha256, str) and SHA256_HEX_RE.fullmatch(sha256):
        return sha256
    raise BodyError(["payload must be the handler's source bytes or a payload.Payload"])


def _name_matches(live: Any, sent: Any) -> bool:
    return isinstance(live, str) and isinstance(sent, str) and live in (sent, sent + FLASHBOOT_NAME_SUFFIX)


def _absent(value: Any) -> bool:
    """None, or an empty string, list or object: how the API reports a setting that is not set."""
    return value is None or (isinstance(value, (str, list, tuple, Mapping)) and len(value) == 0)


def _same_int(live: Any, sent: Any) -> bool:
    return _is_int(live) and _is_int(sent) and live == sent


def _verify_cmd(obj: Mapping[str, Any], body: Mapping[str, Any], problems: list[str]) -> bool:
    """cmd byte for byte, no entrypoint, and args at most RunPod's echo of that same cmd.

    The image's ENTRYPOINT must run our cmd. RunPod v2 stores cmd inside args as {"cmd": [...]}
    and returns args as stored (ARCHITECTURE v0.2), so args is accepted only when it decodes to
    exactly {"cmd": <the sent cmd>} with no entrypoint; anything else is refused."""
    ok = isinstance(obj.get("cmd"), list) and obj.get("cmd") == body.get("cmd")
    if not ok:
        problems.append("cmd is not byte for byte the cmd that was sent")
    if not _absent(obj.get("entrypoint")):
        problems.append("entrypoint is set: the image's ENTRYPOINT must be kept")
        ok = False
    args = obj.get("args")
    if not _absent(args) and not _args_encodes_cmd(args, body.get("cmd")):
        problems.append("args is set to something other than RunPod's echo of the sent cmd: only cmd may be overridden")
        ok = False
    return ok


def _args_encodes_cmd(args: Any, cmd: Any) -> bool:
    """True if args is {"cmd": <exactly cmd>} (JSON text or an object) with no entrypoint in it."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False
    return (
        isinstance(args, Mapping)
        and set(args) <= {"cmd", "entrypoint"}
        and isinstance(cmd, list)
        and args.get("cmd") == cmd
        and _absent(args.get("entrypoint"))
    )


def _verify_env(
    obj: Mapping[str, Any], body: Mapping[str, Any], expected_sha256: str, problems: list[str]
) -> tuple[list[str] | None, bool]:
    """Env keys equal to the body's, the same values, and a payload that decodes to the handler.
    Returns (sorted env keys, payload_ok). Messages name keys only."""
    env, sent = obj.get("env"), body.get("env")
    sent = sent if isinstance(sent, Mapping) else {}
    if not isinstance(env, Mapping):
        problems.append("env is missing from the read-back (verify needs api.get_endpoint_raw_env)")
        return None, False
    keys, sent_keys = sorted(str(k) for k in env), {str(k) for k in sent}
    missing, extra = sorted(sent_keys - set(keys)), sorted(set(keys) - sent_keys)
    if missing:
        problems.append(f"env lacks key(s) that were sent: {', '.join(missing)}")
    if extra:
        problems.append(f"env holds key(s) that were not sent: {', '.join(extra)}")
    if env and all(isinstance(v, str) and v.startswith("<sha256:") for v in env.values()):
        problems.append("env values are redacted; verify needs the plaintext env (api.get_endpoint_raw_env)")
        return keys, False
    for key in sorted((set(keys) & sent_keys) - {PAYLOAD_ENV_KEY}):
        if env[key] != sent[key]:
            problems.append(f"env {key} is not the value that was sent")
    return keys, _verify_payload(env.get(PAYLOAD_ENV_KEY), expected_sha256, problems)


def _verify_payload(b64: Any, expected_sha256: str, problems: list[str]) -> bool:
    if not isinstance(b64, str) or not b64:
        problems.append(f"env {PAYLOAD_ENV_KEY} is missing or empty")
        return False
    from s2zbench import payload as payload_module  # deliberate lazy import

    try:
        source = payload_module.decode_payload(b64)
    except (ValueError, TypeError, zlib.error):  # binascii.Error is a ValueError
        problems.append(f"env {PAYLOAD_ENV_KEY} does not decode (strict base64, then zlib)")
        return False
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        problems.append(f"env {PAYLOAD_ENV_KEY} decodes to a different handler than the one that was sent")
        return False
    return True


def _verify_workers(obj: Mapping[str, Any], body: Mapping[str, Any], problems: list[str]) -> dict[str, Any] | None:
    """min, max and idleTimeout as read back; other keys (initTimeout) were not sent and are ignored."""
    live, sent = obj.get("workers"), body.get("workers")
    sent = sent if isinstance(sent, Mapping) else {}
    if not isinstance(live, Mapping):
        problems.append("workers is missing from the read-back")
        return None
    seen = {key: live.get(key) for key in WORKER_ORDER}
    for key, value in seen.items():
        if not _same_int(value, sent.get(key)):
            problems.append(f"workers.{key} is not {sent.get(key)} as sent")
    return seen


def _verify_gpu(obj: Mapping[str, Any], body: Mapping[str, Any], problems: list[str]) -> dict[str, Any] | None:
    """Pools and excluded types (in any order), count and CUDA floor as sent, and no CUDA pin."""
    live, sent = obj.get("gpu"), body.get("gpu")
    sent = sent if isinstance(sent, Mapping) else {}
    if not isinstance(live, Mapping):
        problems.append("gpu is missing from the read-back")
        return None
    for key in ("pools", "excludedTypes"):
        if not _same_strings(live.get(key) or [], sent.get(key) or []):
            problems.append(f"gpu.{key} is not what was sent")
    if not _same_int(live.get("count"), sent.get("count")):
        problems.append(f"gpu.count is not {sent.get('count')} as sent")
    cuda = live.get("minCudaVersion")
    if isinstance(cuda, bool) or not isinstance(cuda, (str, int, float)) or str(cuda) != sent.get("minCudaVersion"):
        problems.append(f"gpu.minCudaVersion is not {sent.get('minCudaVersion')} as sent")
    if not _absent(live.get("allowedCudaVersions")):
        problems.append("gpu.allowedCudaVersions is set: the endpoint is pinned to CUDA versions")
    return {key: live[key] for key in GPU_READBACK_KEYS if key in live}


def _same_strings(live: Any, sent: Any) -> bool:
    """The same strings with the same counts, in any order (the API need not keep list order)."""
    return _is_str_list(live) and _is_str_list(sent) and sorted(live) == sorted(sent)


def _verify_nothing_else(obj: Mapping[str, Any], problems: list[str]) -> None:
    """No template, network volume, ports, CPU, mounts or data-centre pin."""
    for key in READBACK_FORBIDDEN:
        if not _absent(obj.get(key)):
            problems.append(f"{key} is set: benchmark endpoints use none")
    mounts = obj.get("mounts")
    if not (_absent(mounts) or (isinstance(mounts, Mapping) and all(_absent(v) for v in mounts.values()))):
        problems.append("mounts is not empty: benchmark endpoints use no volume")
    if not _absent(obj.get("dataCenterIds")):
        problems.append("dataCenterIds is not empty: benchmark endpoints are not pinned to a data centre")


# ---- redaction ---------------------------------------------------------------------------------


def redact_body(body: Mapping[str, Any]) -> dict[str, Any]:
    """A copy with every env value replaced by "<sha256:hex>", safe to print and to log.

    It works on endpoint objects returned by the API too, and redacts an `env` at any depth. An
    env that is not a mapping is hashed whole, so an unexpected shape cannot leak values."""
    return _redact(dict(body))


def _redact(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: (_redact_env(v) if k == "env" else _redact(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact(v) for v in obj]
    return obj


def _redact_env(env: Any) -> Any:
    if env is None:
        return None
    if isinstance(env, Mapping):
        return {k: _sha256_marker(v) for k, v in env.items()}
    return _sha256_marker(env)


def _sha256_marker(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return "<sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest() + ">"

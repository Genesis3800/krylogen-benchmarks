"""Tests for s2zbench.config: the real plan, the schedules, the canonical JSON, the approval
documents and tokens, run ids and endpoint tags, and every validation rule, including the v0.5
keys: the pre-stage wait, bill_initializing and the slow-poll jitter with their defaults, the cap
ceilings, the hold form, production's reserve and spend allowance per account, and the [tools]
table; plus the E0 cross-check against the private config, the simulation fixture and the
private template."""

import copy
import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
import re
import stat
import tempfile
import tomllib
import unittest
from pathlib import Path

from s2zbench import config, constants
from s2zbench.config import ConfigError

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "config" / "plan.toml"
STANDING_PATH = ROOT / "config" / "standing-approval.toml"
TEMPLATE_PATH = ROOT / "config" / "private.example.toml"
SIM_PRIVATE_PATH = ROOT / "tests" / "fixtures" / "sim_private.toml"
TODAY = dt.date(2026, 12, 5)
NOW = dt.datetime(2026, 12, 10, 15, 30, 59, tzinfo=dt.timezone.utc)
TEST_SALT = config.Salt(id="salt-test0001", value="0123456789abcdef0123456789abcdef")
ZERO_DIGEST = "sha256:" + "0" * 64
FOUR_MODELS = ("schnell", "qwen", "hidream", "krea")
FIVE_ARMS = ("E0", "E1", "E2", "E3", "E4")
PROTOCOL_SHA = "a" * 64
HANDLER_SHA = "b" * 64
CODE_SHA = "c" * 64
COMMIT = "d" * 40
# A confirmatory freeze as gates.git_provenance builds it; placeholder hashes only.
FREEZE = {
    "tag": "protocol-v1.0", "tag_commit": "e" * 40, "protocol_sha256": PROTOCOL_SHA, "tag_code_sha256": "f" * 64,
    "tag_code_files": {"s2zbench/config.py": "1" * 64, "handler/bench_handler.py": "2" * 64},
}
# PROTOCOL section 4: start_max_s, run_max_s, expected start, expected run (seconds).
PROTOCOL_BOUNDS = {
    "schnell": (180.0, 25.0, 40.0, 10.0),
    "krea": (180.0, 55.0, 40.0, 32.0),
    "hidream": (180.0, 85.0, 40.0, 50.0),
    "qwen": (180.0, 130.0, 40.0, 80.0),
}


# The v0.5 [global] keys that take a default when absent (ARCHITECTURE "Config").
V05_GLOBAL_KEYS = ("prestage_s", "bill_initializing", "poll_workers_slow_jitter_s")
# The v0.5 per-account keys that load as None when absent [L9, AD14].
RESERVE_KEYS = ("production_reserve_usd", "production_spend_usd_per_h")
# A placeholder interpreter path for [tools]; no real machine path.
PY310_PLACEHOLDER = "/opt/example-python/bin/python3.10"


def raw_plan() -> dict:
    return tomllib.loads(PLAN_PATH.read_text("utf-8"))


def e0_table(*, drop=(), **changes) -> dict:
    """[arms.E0] in the hold form as ARCHITECTURE "Config" ships it [ST1], with `changes` applied
    and the keys in `drop` removed."""
    table = {"title": "Lifecycle drill", "models": ["schnell"], "gpu": "A40", "flashboot": "FLASHBOOT",
             "idle_timeout_s": 5, "cap_usd": 1.00, "hold_s": 900}
    table.update(changes)
    for key in drop:
        table.pop(key)
    return table


def raw_plan_with_e0(*, drop=(), **changes) -> dict:
    """The real plan with this test's calibration arm E0 put first, as the shipped v0.5 plan orders
    it. An [arms.E0] the plan file already has is replaced, so the test controls every E0 key."""
    raw = raw_plan()
    others = {arm_id: table for arm_id, table in raw["arms"].items() if arm_id != "E0"}
    raw["arms"] = {"E0": e0_table(drop=drop, **changes), **others}
    return raw


def rendered_template() -> str:
    return config.render_private_template(TEMPLATE_PATH.read_text("utf-8"), TEST_SALT)


def raw_private() -> dict:
    return tomllib.loads(rendered_template())


class RealPlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)

    def test_loads_with_five_arms_four_models_and_two_gpus(self):
        # [ST1, AD56] The shipped v0.5 plan puts the calibration arm E0 first.
        self.assertEqual(tuple(self.plan.arms), FIVE_ARMS)
        self.assertEqual(tuple(self.plan.models), FOUR_MODELS)
        self.assertEqual(list(self.plan.gpus), ["A40", "L40S"])
        self.assertEqual(len(self.plan.global_.prompts), 12)
        self.assertEqual(len(set(self.plan.global_.prompts)), 12)

    def test_sha256_is_of_the_file_bytes(self):
        expected = hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()
        self.assertEqual(config.plan_sha256(PLAN_PATH), expected)
        self.assertEqual(self.plan.sha256, expected)

    def test_global_settings(self):
        g = self.plan.global_
        self.assertEqual(g.cap_usd, 25.0)  # [AD162]
        self.assertEqual((g.poll_status_s, g.poll_workers_fast_s, g.poll_workers_slow_s), (1.0, 5.0, 30.0))
        self.assertEqual((g.fast_window_s, g.gap_tolerance_s, g.capacity_censor_s), (120.0, 2.0, 2700.0))
        self.assertEqual((g.max_consecutive_failures, g.unhealthy_stop_s, g.prompt_seed_base), (3, 600.0, 1000))
        self.assertEqual((g.projection_margin, g.noop_max_s, g.job_ttl_margin_s), (1.1, 5.0, 300.0))
        self.assertEqual((g.max_api_sleep_s, g.teardown_drain_s, g.management_floor_fraction), (60.0, 120.0, 0.2))
        # PROTOCOL v0.4 6: the scale-down rule stops a run 5 minutes after the idle timeout + 2 s.
        self.assertEqual(g.scale_down_stop_s, 300.0)
        for value in (g.noop_max_s, g.job_ttl_margin_s, g.max_api_sleep_s, g.teardown_drain_s, g.scale_down_stop_s):
            self.assertIsInstance(value, float)
        # v0.5 values in force, whether the file sets them or leaves them to their defaults: the
        # 900 s pre-stage wait [ST8], the strict bill_initializing [S2] and 20-40 s slow polls [AD61].
        self.assertEqual((g.prestage_s, g.bill_initializing, g.poll_workers_slow_jitter_s), (900.0, True, 10.0))

    def test_scale_down_stop_s_is_commented_with_its_protocol_rule(self):
        line = next(ln for ln in PLAN_PATH.read_text("utf-8").splitlines() if ln.startswith("scale_down_stop_s"))
        self.assertIn("PROTOCOL 6", line)
        self.assertIn("scale-down", line)

    def test_prompts_mention_no_people(self):
        for prompt in self.plan.global_.prompts:
            words = set(prompt.lower().replace(",", " ").replace("-", " ").split())
            self.assertFalse(words & config.PEOPLE_WORDS, prompt)

    def test_gpus(self):
        a40, l40s = self.plan.gpus["A40"], self.plan.gpus["L40S"]
        self.assertEqual(a40.pools, ("AMPERE_48",))
        self.assertEqual(a40.excluded_types, ("NVIDIA RTX A6000",))
        self.assertEqual(l40s.pools, ("ADA_48_PRO",))
        self.assertEqual(
            l40s.excluded_types,
            ("NVIDIA L40", "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb"),
        )

    def test_models(self):
        m = self.plan.models
        self.assertEqual(m["schnell"].model_id, "black-forest-labs/FLUX.1-schnell")
        self.assertEqual(m["qwen"].model_id, "Qwen/Qwen-Image-2512")
        self.assertEqual(m["hidream"].model_id, "HiDream-ai/HiDream-O1-Image")
        self.assertEqual(m["krea"].model_id, "krea/Krea-2-Turbo")
        self.assertEqual((m["schnell"].convention, m["schnell"].min_cuda), ("v2-nvidia", "12.4"))
        for key in ("qwen", "hidream", "krea"):
            self.assertEqual((m[key].convention, m[key].min_cuda), ("v3-venv", "12.8"))
        for model in m.values():
            self.assertEqual((model.timeout_ms, model.disk_gb), (900000, 80))
            self.assertEqual(model.needs_registry, model.key == "krea")

    def test_model_bounds_are_the_protocol_table(self):
        for key, bounds in PROTOCOL_BOUNDS.items():
            model = self.plan.models[key]
            with self.subTest(model=key):
                self.assertEqual(
                    (model.start_max_s, model.run_max_s, model.expected_start_s, model.expected_run_s), bounds
                )

    def test_arms_match_protocol_section_4(self):
        e0, e1, e2, e3, e4 = (self.plan.arms[a] for a in FIVE_ARMS)
        # [ST1, AD51, AD56] E0 in the hold form: schnell, A40, FlashBoot on, $1.00, 900 s.
        self.assertEqual(
            (e0.models, e0.gpu, e0.flashboot, e0.cap_usd, e0.hold_s), (("schnell",), "A40", "FLASHBOOT", 1.0, 900.0)
        )
        self.assertEqual((e0.warm_per_episode, e0.noop_jobs, e0.gaps_s, e0.gap_levels_s), (0, 0, None, None))
        # [ST2, AD26] E1: the pilot, cap $1.00, gaps 60, 60 and 600 s; schnell, then krea [AD163].
        self.assertEqual((e1.models, e1.gpu, e1.flashboot, e1.cap_usd), (("schnell", "krea"), "A40", "FLASHBOOT", 1.0))
        self.assertEqual((e1.gaps_s, e1.warm_per_episode, e1.noop_jobs), ((60.0, 60.0, 600.0), 2, 1))
        # [AD15] the E2-E4 caps equal the ceilings.
        self.assertEqual((e2.models, e2.gpu, e2.flashboot, e2.cap_usd), (FOUR_MODELS, "A40", "OFF", 9.5))
        self.assertEqual((e2.gaps_s, e2.warm_per_episode, e2.noop_jobs), ((60.0,) * 10, 3, 0))
        self.assertEqual((e3.models, e3.gpu, e3.flashboot, e3.cap_usd), (FOUR_MODELS, "A40", "FLASHBOOT", 11.5))
        self.assertEqual((e3.gap_levels_s, e3.episodes_per_level, e3.order_seed), ((60.0, 600.0, 3600.0), 4, 20261211))
        self.assertEqual((e3.gaps_s, e3.warm_per_episode, e3.noop_jobs), (None, 3, 0))
        self.assertEqual((e4.models, e4.gpu, e4.flashboot, e4.cap_usd), (FOUR_MODELS, "L40S", "OFF", 14.5))
        self.assertEqual((e4.gaps_s, e4.warm_per_episode, e4.noop_jobs), (e2.gaps_s, 3, 0))
        for arm in (e0, e1, e2, e3, e4):
            self.assertEqual(arm.idle_timeout_s, 5)
        for arm in (e1, e2, e3, e4):
            self.assertIsNone(arm.hold_s)

    def test_arm_caps_are_the_code_ceilings_and_the_global_cap_is_the_standing_approvals(self):
        # [ST6, AD15] proposed for the owner's approval at Gate 0: each arm's cap is its ceiling.
        self.assertEqual({a: arm.cap_usd for a, arm in self.plan.arms.items()}, dict(constants.ARM_CAPS_USD))
        # [AD162] the owner's limit: the study stops at $25, below the $30 ceiling.
        self.assertEqual(self.plan.global_.cap_usd, 25.0)
        self.assertEqual(config.load_standing(STANDING_PATH).cap_usd, self.plan.global_.cap_usd)

    def test_bounds_and_caps_reproduce_the_protocol_projections(self):
        # PROTOCOL section 4 states the projected worst case of each arm, pre-stage terms included
        # while bill_initializing is true [AD15], and each cap lies above it. Recomputing them from
        # this plan catches a mistyped bound, cap or pre-stage setting. The formula is PROTOCOL's
        # (costmodel.projected_run and projected_hold implement it for real); the rates are the
        # list prices PROTOCOL's figures use: $0.00034/s for the A40 pool, $0.00053/s for L40S.
        self.assertIs(self.plan.global_.bill_initializing, True)
        # E1's figures are per model: its two models are one pilot run and its repeat [AD163].
        stated = (("E0", None, 0.00034, 0.34), ("E1", "schnell", 0.00034, 0.64), ("E1", "krea", 0.00034, 0.75),
                  ("E2", None, 0.00034, 8.77), ("E3", None, 0.00034, 10.25), ("E4", None, 0.00053, 13.67))
        for arm_id, model, rate, figure in stated:
            with self.subTest(arm=arm_id, model=model):
                worst = projected_worst_usd(self.plan, arm_id, rate, model)
                self.assertEqual(round(worst, 2), figure)
                self.assertLess(worst, self.plan.arms[arm_id].cap_usd)
        self.assertLessEqual(max(a.cap_usd for a in self.plan.arms.values()), self.plan.global_.cap_usd)

    def test_the_plan_sets_the_v05_global_keys_explicitly(self):
        # [AD56, AD61] The shipped plan spells out the values in force rather than leaning on the
        # defaults, and the jitter's line names its protocol rule.
        g = raw_plan()["global"]
        self.assertEqual((g["prestage_s"], g["bill_initializing"], g["poll_workers_slow_jitter_s"]), (900, True, 10.0))
        self.assertIsInstance(g["poll_workers_slow_jitter_s"], float)
        line = next(ln for ln in PLAN_PATH.read_text("utf-8").splitlines() if ln.startswith("poll_workers_slow_jitter_s"))
        self.assertRegex(line, r"^poll_workers_slow_jitter_s = 10\.0\s+#.*PROTOCOL 5\.5")
        mean = next(ln for ln in PLAN_PATH.read_text("utf-8").splitlines() if ln.startswith("poll_workers_slow_s"))
        self.assertIn("mean", mean)

    def test_each_cap_comment_gives_the_protocol_projection(self):
        # [AD56] The cap lines carry PROTOCOL 4's projected worst cases, so a reader of the plan
        # sees the headroom each cap leaves.
        figures = {"E0": "$0.34 per run", "E1": "$0.64 (schnell) or $0.75 (krea)", "E2": "$8.77", "E3": "$10.25", "E4": "$13.67"}
        for arm_id, figure in figures.items():
            with self.subTest(arm=arm_id):
                self.assertIn(figure, cap_line(arm_id))
                self.assertIn("projected worst case", cap_line(arm_id))

    def test_no_arm_has_a_long_gap_episode(self):
        # [ST7] E3's optional 13th episode is gone: the key is not in the plan, the arm has no such
        # field, and run_start's settings do not carry it.
        self.assertNotIn("long_gap_s", PLAN_PATH.read_text("utf-8"))
        self.assertNotIn("long_gap_s", {f.name for f in dataclasses.fields(config.Arm)})
        for arm in self.plan.arms.values():
            self.assertNotIn("long_gap_s", arm.settings())


def cap_line(arm_id):
    """The cap_usd line of [arms.<arm_id>] in the plan file's text."""
    lines = PLAN_PATH.read_text("utf-8").splitlines()
    start = lines.index(f"[arms.{arm_id}]")
    return next(ln for ln in lines[start:] if ln.startswith("cap_usd"))


def projected_worst_usd(plan, arm_id, rate_usd_s, model_key=None):
    """PROTOCOL 4: a start episode costs start_max_s + n x run_max_s + (n - 1) x idle + idle + 1 s,
    a no-op episode n x noop_max_s + n x idle; summed over each model run, plus the pre-stage term
    prestage_s x workers.max while bill_initializing is true, times the margin. A hold costs
    hold_s x workers.max x margin. With model_key, that model's run alone."""
    arm, g = plan.arms[arm_id], plan.global_
    if arm.hold_s is not None:
        return arm.hold_s * 1 * g.projection_margin * rate_usd_s
    idle, total_s = arm.idle_timeout_s, 0.0
    for key in arm.models if model_key is None else (model_key,):
        model = plan.models[key]
        total_s += g.prestage_s * 1 if g.bill_initializing else 0.0
        for ep in config.schedule(arm, plan):
            n = len(ep.roles)
            if ep.roles[0] == config.ROLE_NOOP:
                total_s += n * g.noop_max_s + n * idle
            else:
                total_s += model.start_max_s + n * model.run_max_s + (n - 1) * idle + idle + 1.0
    return total_s * g.projection_margin * rate_usd_s


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)

    def assert_prompt_rule(self, episodes):
        for ep in episodes:
            if ep.roles[0] == config.ROLE_NOOP:
                continue
            self.assertEqual(ep.prompt_idx, [(4 * ep.episode + j) % 12 for j in range(len(ep.roles))])
            self.assertEqual(ep.seeds, [1000 + i for i in ep.prompt_idx])

    def test_e1(self):
        # [AD26] gaps 60, 60 and 600 s; [ST8] episode 0 waits max(60, prestage_s) = 900 s.
        eps = config.schedule("E1", self.plan)
        self.assertEqual([ep.episode for ep in eps], [0, 1, 2, 3])
        self.assertEqual([ep.gap_s for ep in eps], [900.0, 60.0, 600.0, 0.0])
        for ep in eps[:3]:
            self.assertEqual(ep.roles, ["start", "warm", "warm"])
        self.assertEqual([ep.prompt_idx for ep in eps[:3]], [[0, 1, 2], [4, 5, 6], [8, 9, 10]])
        self.assertEqual(eps[0].seeds, [1000, 1001, 1002])
        self.assertEqual(sum(len(ep.roles) for ep in eps), 10)
        self.assert_prompt_rule(eps)

    def test_noop_episode_is_last_and_has_no_prompt(self):
        last = config.schedule("E1", self.plan)[-1]
        self.assertEqual((last.roles, last.prompt_idx, last.seeds, last.gap_s), (["noop"], [None], [None], 0.0))

    def test_e2_and_e4_are_paired(self):
        e2, e4 = config.schedule("E2", self.plan), config.schedule("E4", self.plan)
        self.assertEqual(len(e2), 10)
        self.assertEqual(sum(len(ep.roles) for ep in e2), 40)
        self.assertEqual([ep.gap_s for ep in e2], [900.0] + [60.0] * 9)  # [ST8] the pre-stage wait first
        for ep in e2:
            self.assertEqual(ep.roles, ["start", "warm", "warm", "warm"])
        self.assertEqual(e2[3].prompt_idx, [0, 1, 2, 3])
        self.assertEqual(e2[4].prompt_idx, [4, 5, 6, 7])
        self.assertEqual(e2, e4)
        self.assert_prompt_rule(e2)

    def test_the_calibration_arm_has_no_episodes(self):
        self.assertEqual(config.schedule("E0", self.plan), [])

    def test_e3_gap_order_is_the_seeded_shuffle(self):
        eps = config.schedule("E3", self.plan)
        gaps = [ep.gap_s for ep in eps]
        self.assertEqual(len(eps), 12)
        self.assertEqual(sorted(gaps), [60.0] * 4 + [600.0] * 4 + [3600.0] * 4)
        independent = [float(g) for g in (60, 600, 3600) for _ in range(4)]
        random.Random(20261211).shuffle(independent)
        self.assertEqual(gaps, independent)
        # Frozen so that any change to the shuffle (and so to E3's design) fails loudly.
        self.assertEqual(gaps, [3600.0, 60.0, 3600.0, 3600.0, 600.0, 60.0, 600.0, 3600.0, 600.0, 60.0, 60.0, 600.0])
        self.assertEqual(config.schedule("E3", self.plan), eps)
        self.assertEqual(sum(len(ep.roles) for ep in eps), 48)
        self.assert_prompt_rule(eps)

    def test_the_noop_episode_follows_the_main_ones_directly(self):
        # [ST7] No long-gap episode sits between the last main episode and the no-op episode.
        raw = raw_plan()
        raw["arms"]["E3"]["noop_jobs"] = 2
        eps = config.schedule("E3", config.plan_from_dict(raw))
        self.assertEqual(len(eps), 13)
        self.assertEqual((eps[12].episode, eps[12].gap_s, eps[12].roles), (12, 0.0, ["noop", "noop"]))

    def test_long_gap_s_is_refused_as_an_unknown_key(self):
        # [ST7] v0.4's optional 13th episode could have been switched on after seeing data.
        for value in (0, 28800):
            with self.subTest(long_gap_s=value):
                raw = raw_plan()
                raw["arms"]["E3"]["long_gap_s"] = value
                with self.assertRaisesRegex(ConfigError, r"arms\.E3: unknown key\(s\) long_gap_s "):
                    config.plan_from_dict(raw)

    def test_arm_lookup(self):
        self.assertIs(config.resolve_arm(self.plan, "e3"), self.plan.arms["E3"])
        self.assertIs(config.resolve_arm(self.plan, self.plan.arms["E1"]), self.plan.arms["E1"])
        with self.assertRaisesRegex(ConfigError, "unknown arm 'E9'"):
            config.schedule("E9", self.plan)


class PrestageScheduleTests(unittest.TestCase):
    """[ST8] Episode 0's gap is max(its scheduled gap, global prestage_s): run step 15 waits exactly
    what schedule() returns, so the rule must live here."""

    def gaps(self, arm_id, prestage_s=None, **arm_changes):
        raw = raw_plan()
        if prestage_s is None:
            raw["global"].pop("prestage_s")
        else:
            raw["global"]["prestage_s"] = prestage_s
        raw["arms"][arm_id].update(arm_changes)
        return [ep.gap_s for ep in config.schedule(arm_id, config.plan_from_dict(raw))]

    def test_episode_0_waits_the_larger_of_its_gap_and_prestage_s(self):
        for prestage, first in ((0, 60.0), (59, 60.0), (60, 60.0), (60.5, 60.5), (61, 61.0), (900, 900.0), (5000, 5000.0)):
            with self.subTest(prestage_s=prestage):
                gaps = self.gaps("E1", prestage)
                self.assertEqual(gaps, [first, 60.0, 600.0, 0.0])
                self.assertIsInstance(gaps[0], float)

    def test_only_episode_0_changes(self):
        # A later gap shorter than prestage_s keeps its own length, and so does the no-op episode.
        self.assertEqual(self.gaps("E2", 900, gaps_s=[30, 30, 1000, 30]), [900.0, 30.0, 1000.0, 30.0])
        self.assertEqual(self.gaps("E2", 900, gaps_s=[1200, 30]), [1200.0, 30.0])  # a longer first gap stands

    def test_the_default_prestage_s_applies_when_the_key_is_absent(self):
        self.assertEqual(self.gaps("E1", None)[0], 900.0)

    def test_the_seeded_order_keeps_its_first_level_when_it_is_longer(self):
        # E3's shuffled order starts with 3,600 s, more than prestage_s: unchanged; a longer
        # pre-stage wait replaces it, and the rest of the order stays as shuffled.
        shuffled = [3600.0, 60.0, 3600.0, 3600.0, 600.0, 60.0, 600.0, 3600.0, 600.0, 60.0, 60.0, 600.0]
        self.assertEqual(self.gaps("E3", 900), shuffled)
        self.assertEqual(self.gaps("E3", 4000), [4000.0] + shuffled[1:])

    def test_a_hold_has_no_episode_to_wait_for(self):
        raw = raw_plan()
        raw["global"]["prestage_s"] = 5000
        self.assertEqual(config.schedule("E0", config.plan_from_dict(raw)), [])

    def test_the_token_binds_the_waited_gap(self):
        # The canonical plan JSON carries the schedule, so episode 0's waited gap is in every token.
        plan = config.load_plan(PLAN_PATH)
        self.assertEqual(json.loads(config.canonical_plan_json(plan, "E1"))["schedule"][0]["gap_s"], 900.0)


class CanonicalJsonTests(unittest.TestCase):
    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)

    def canonical(self, mutate, arm="E1"):
        raw = raw_plan()
        mutate(raw)
        return config.canonical_plan_json(config.plan_from_dict(raw), arm)

    def test_deterministic_ascii_json_covering_the_arm(self):
        text = config.canonical_plan_json(self.plan, "E3")
        self.assertEqual(text, config.canonical_plan_json(self.plan, self.plan.arms["E3"]))
        self.assertTrue(text.isascii())
        doc = json.loads(text)
        self.assertEqual(doc["format"], "s2zb.plan.v3")
        self.assertEqual(doc["arm"]["id"], "E3")
        self.assertEqual(sorted(doc["models"]), sorted(FOUR_MODELS))
        self.assertEqual(doc["gpu"]["name"], "A40")
        self.assertEqual(len(doc["schedule"]), 12)
        self.assertEqual(json.dumps(doc, sort_keys=True, separators=(",", ":")), text)

    def test_models_carry_their_bounds_and_global_settings_are_included(self):
        doc = json.loads(config.canonical_plan_json(self.plan, "E2"))
        for key, (start_max, run_max, exp_start, exp_run) in PROTOCOL_BOUNDS.items():
            model = doc["models"][key]
            self.assertEqual(
                (model["start_max_s"], model["run_max_s"], model["expected_start_s"], model["expected_run_s"]),
                (start_max, run_max, exp_start, exp_run),
            )
        self.assertEqual(doc["global"]["projection_margin"], 1.1)
        self.assertEqual(doc["global"]["noop_max_s"], 5.0)
        self.assertEqual(list(json.loads(config.canonical_plan_json(self.plan, "E1"))["models"]), ["krea", "schnell"])

    def test_changing_a_bound_of_one_of_the_arms_models_changes_the_json(self):
        e1, e2 = config.canonical_plan_json(self.plan, "E1"), config.canonical_plan_json(self.plan, "E2")
        for key in config.BOUND_KEYS:
            with self.subTest(bound=key):
                bump = lambda r, key=key: r["models"]["schnell"].update({key: r["models"]["schnell"][key] + 1})  # noqa: E731
                self.assertNotEqual(self.canonical(bump, "E1"), e1)
                self.assertNotEqual(self.canonical(bump, "E2"), e2)
        # qwen is not an E1 model, so its bounds do not shape E1's runs.
        self.assertEqual(self.canonical(lambda r: r["models"]["qwen"].update(run_max_s=131), "E1"), e1)
        self.assertNotEqual(self.canonical(lambda r: r["models"]["qwen"].update(run_max_s=131), "E2"), e2)

    def test_changes_with_the_arm_or_global_settings_only(self):
        e1 = config.canonical_plan_json(self.plan, "E1")
        self.assertEqual(self.canonical(lambda r: r["arms"]["E4"].update(cap_usd=6.5)), e1)
        self.assertNotEqual(self.canonical(lambda r: r["arms"]["E1"].update(warm_per_episode=1)), e1)
        self.assertNotEqual(
            self.canonical(
                lambda r: r["global"]["prompts"].__setitem__(5, "A quiet harbour with wooden boats at anchor, overcast morning")
            ),
            e1,
        )
        for key, value in (("projection_margin", 1.2), ("noop_max_s", 6), ("job_ttl_margin_s", 301),
                           ("scale_down_stop_s", 301), ("prestage_s", 600), ("bill_initializing", False),
                           ("poll_workers_slow_jitter_s", 5.0)):
            with self.subTest(key=key):
                self.assertNotEqual(self.canonical(lambda r, k=key, v=value: r["global"].update({k: v})), e1)

    def test_carries_the_new_global_values_in_force_defaults_included(self):
        # ARCHITECTURE "Config": canonical_plan_json carries the values in force, defaults
        # included, so a plan that spells out the defaults and one that leaves them out are the
        # same plan with the same token.
        def absent(r):
            for key in V05_GLOBAL_KEYS:
                r["global"].pop(key, None)

        def spelled_out(r):
            r["global"].update(prestage_s=900, bill_initializing=True, poll_workers_slow_jitter_s=10.0)

        text = self.canonical(absent)
        self.assertEqual(text, self.canonical(spelled_out))
        doc = json.loads(text)["global"]
        self.assertEqual(
            (doc["prestage_s"], doc["bill_initializing"], doc["poll_workers_slow_jitter_s"]), (900.0, True, 10.0)
        )

    def test_arm_settings_are_json_ready(self):
        settings = self.plan.arms["E2"].settings()
        self.assertEqual(settings["models"], list(FOUR_MODELS))
        self.assertEqual(json.loads(json.dumps(settings)), settings)


def two_account_private():
    """The rendered template plus a second account, so tokens can differ only by account."""
    raw = raw_private()
    second = copy.deepcopy(raw["accounts"]["acct1"])
    second.update(keychain_account="acct2", production_endpoint_ids=["prod-endpoint-cccc"], registry={})
    raw["accounts"]["acct2"] = second
    return raw


def arm_id_of(plan, arm):
    """The id of `arm` (an id in any case, or an Arm), or `arm` itself when the plan has none, so
    that the refusal of an unknown arm can be tested through the same helpers."""
    try:
        return config.resolve_arm(plan, arm).id
    except ConfigError:
        return arm


def approval_kwargs(arm_id, **changes):
    """approval_document's keyword arguments for one run of `arm_id`, with `changes` applied: the
    freeze only for the confirmatory arms, as gates.git_provenance gives it."""
    kwargs = {
        "protocol_sha256": PROTOCOL_SHA, "handler_sha256": HANDLER_SHA, "attempt": 1, "code_sha256": CODE_SHA,
        "commit": COMMIT, "freeze": copy.deepcopy(FREEZE) if arm_id in constants.CONFIRMATORY_ARMS else None,
        "cannot_run": (),
    }
    kwargs.update(changes)
    return kwargs


class ApprovalDocumentTests(unittest.TestCase):
    """[H3, ST3, AD67, AD80] The approval document of one run and the token that hashes it."""

    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)
        self.private = config.private_from_dict(two_account_private(), today=TODAY)

    def doc(self, arm="E2", model="qwen", *, plan=None, private=None, **changes):
        plan = plan or self.plan
        kwargs = approval_kwargs(arm_id_of(plan, arm), **changes)
        return config.approval_document(plan, arm, model, private or self.private, **kwargs)

    def token(self, arm="E2", model="qwen", *, plan=None, private=None, **changes):
        plan = plan or self.plan
        kwargs = approval_kwargs(arm_id_of(plan, arm), **changes)
        positional = [kwargs.pop(key) for key in ("protocol_sha256", "handler_sha256", "attempt")]
        return config.approval_token(plan, arm, model, private or self.private, *positional, **kwargs)

    def private_with(self, mutate):
        raw = two_account_private()
        mutate(raw)
        return config.private_from_dict(raw, today=TODAY)

    def test_the_documented_keys_in_order_and_format(self):
        # ARCHITECTURE "Approval document" (v0.5): the format string stays s2zb.approval.v3 [AD80].
        documented = ("format", "plan", "model", "image_ref", "account", "protocol_sha256", "handler_sha256",
                      "attempt", "code_sha256", "commit", "freeze", "cannot_run")
        self.assertEqual(config.APPROVAL_KEYS, documented)
        self.assertEqual(config.APPROVAL_FORMAT, "s2zb.approval.v3")
        self.assertEqual(tuple(self.doc()), documented)
        self.assertEqual(config.FREEZE_KEYS, ("tag", "tag_commit", "protocol_sha256", "tag_code_sha256", "tag_code_files"))

    def test_the_values(self):
        doc = self.doc()
        self.assertEqual(
            doc,
            {
                "format": "s2zb.approval.v3",
                "plan": config.canonical_plan_json(self.plan, "E2"),
                "model": "qwen",
                "image_ref": "docker.io/example-namespace/example-qwen:v0.0.0@" + ZERO_DIGEST,
                "account": "acct1",
                "protocol_sha256": PROTOCOL_SHA,
                "handler_sha256": HANDLER_SHA,
                "attempt": 1,
                "code_sha256": CODE_SHA,
                "commit": COMMIT,
                "freeze": FREEZE,
                "cannot_run": [],
            },
        )
        self.assertEqual(json.loads(json.dumps(doc)), doc)  # plain JSON, ready to store

    def test_the_token_is_the_first_12_hex_of_the_documents_canonical_json(self):
        doc = self.doc()
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        expected = hashlib.sha256(text.encode("ascii")).hexdigest()[:12]
        self.assertEqual(config.approval_token_of(doc), expected)
        self.assertEqual(self.token(), expected)
        self.assertRegex(expected, r"\A[0-9a-f]{12}\Z")
        self.assertEqual(self.token(), self.token())
        self.assertEqual(self.token(arm=self.plan.arms["E2"]), expected)
        self.assertEqual(self.token(arm="e2"), expected)

    def test_matches_the_documented_formula(self):
        doc = {
            "format": "s2zb.approval.v3",
            "plan": config.canonical_plan_json(self.plan, "E1"),
            "model": "schnell",
            "image_ref": "docker.io/example-namespace/example-schnell:v0.0.0@" + ZERO_DIGEST,
            "account": "acct1",
            "protocol_sha256": PROTOCOL_SHA,
            "handler_sha256": HANDLER_SHA,
            "attempt": 2,
            "code_sha256": CODE_SHA,
            "commit": COMMIT,
            "freeze": None,
            "cannot_run": [],
        }
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        self.assertEqual(self.token("E1", "schnell", attempt=2), hashlib.sha256(text.encode("ascii")).hexdigest()[:12])

    def test_the_token_of_any_json_object_and_refusals(self):
        self.assertEqual(config.approval_token_of({}), hashlib.sha256(b"{}").hexdigest()[:12])
        for bad in (None, [], "doc", {"x": float("nan")}, {"x": object()}):
            with self.subTest(doc=bad), self.assertRaises(ConfigError):
                config.approval_token_of(bad)

    def test_changes_with_every_input(self):
        base = self.token()
        repinned = self.private_with(
            lambda r: r["images"]["qwen"].update(ref=r["images"]["qwen"]["ref"].replace("0" * 64, "1" * 64))
        )
        moved = self.private_with(lambda r: r["images"]["qwen"].update(account="acct2"))
        raw = raw_plan()
        raw["models"]["qwen"]["run_max_s"] = 131
        variants = {
            "model": self.token(model="schnell"),
            "image digest": self.token(private=repinned),
            "account": self.token(private=moved),
            "attempt": self.token(attempt=2),
            "protocol": self.token(protocol_sha256="9" * 64),
            "handler": self.token(handler_sha256="8" * 64),
            "arm": self.token(arm="E4"),
            "plan bound": self.token(plan=config.plan_from_dict(raw)),
            "code": self.token(code_sha256="7" * 64),
            "commit": self.token(commit="6" * 40),
            "simulate commit": self.token(commit="simulate"),
            "no freeze": self.token(freeze=None),
            "freeze tag commit": self.token(freeze={**FREEZE, "tag_commit": "5" * 40}),
            "freeze protocol": self.token(freeze={**FREEZE, "protocol_sha256": "4" * 64}),
            "freeze code": self.token(freeze={**FREEZE, "tag_code_sha256": "3" * 64}),
            "freeze files": self.token(freeze={**FREEZE, "tag_code_files": {"s2zbench/config.py": "1" * 64}}),
            "cannot_run": self.token(cannot_run=[("hidream", "image defect, see DEVIATIONS.md 1")]),
            "cannot_run reason": self.token(cannot_run=[("hidream", "image defect, see DEVIATIONS.md 2")]),
            "cannot_run order": self.token(cannot_run=[("krea", "r"), ("hidream", "r")]),
            "cannot_run other order": self.token(cannot_run=[("hidream", "r"), ("krea", "r")]),
        }
        for what, token in variants.items():
            with self.subTest(changed=what):
                self.assertNotEqual(token, base)
        self.assertEqual(len(set(variants.values())), len(variants))

    def test_unchanged_by_comments_and_by_other_arms(self):
        base = self.token("E1", "schnell")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan.toml"
            path.write_text("# a new comment\n" + PLAN_PATH.read_text("utf-8"), encoding="utf-8")
            commented = config.load_plan(path)
        self.assertNotEqual(commented.sha256, self.plan.sha256)
        self.assertEqual(self.token("E1", "schnell", plan=commented), base)
        raw = raw_plan()
        raw["arms"]["E4"]["cap_usd"] = 11.0
        self.assertEqual(self.token("E1", "schnell", plan=config.plan_from_dict(raw)), base)

    def test_refusals(self):
        with self.assertRaisesRegex(ConfigError, "arm E1 does not run model 'qwen'"):
            self.token(arm="E1", model="qwen")
        with self.assertRaisesRegex(ConfigError, "unknown arm 'E9'"):
            self.token(arm="E9")
        no_image = self.private_with(lambda r: r["images"].pop("qwen"))
        with self.assertRaisesRegex(ConfigError, r"no \[images\.qwen\]"):
            self.token(private=no_image)
        for key in ("protocol_sha256", "handler_sha256", "code_sha256"):
            for bad in ("A" * 64, "a" * 63, "g" * 64, None, b"a" * 64, "a" * 65):
                with self.subTest(key=key, value=bad), self.assertRaisesRegex(ConfigError, f"{key} must be a SHA-256"):
                    self.token(**{key: bad})
        for bad in (0, -1, True, 1.0, "1", None):
            with self.subTest(attempt=bad), self.assertRaisesRegex(ConfigError, "attempt must be an integer >= 1"):
                self.token(attempt=bad)
        for bad in ("d" * 39, "d" * 41, "D" * 40, "HEAD", "simulated", "", None, "d" * 64):
            with self.subTest(commit=bad), self.assertRaisesRegex(ConfigError, "commit must be a git commit id"):
                self.token(commit=bad)

    def test_the_parts_after_attempt_are_keyword_only_and_required(self):
        args = (self.plan, "E2", "qwen", self.private, PROTOCOL_SHA, HANDLER_SHA, 1)
        with self.assertRaises(TypeError):
            config.approval_token(*args, CODE_SHA, COMMIT, FREEZE)
        for missing in ("code_sha256", "commit", "freeze"):
            kwargs = {"code_sha256": CODE_SHA, "commit": COMMIT, "freeze": FREEZE}
            kwargs.pop(missing)
            with self.subTest(missing=missing), self.assertRaises(TypeError):
                config.approval_token(*args, **kwargs)
            with self.subTest(missing=missing, function="approval_document"), self.assertRaises(TypeError):
                config.approval_document(self.plan, "E2", "qwen", self.private, protocol_sha256=PROTOCOL_SHA,
                                         handler_sha256=HANDLER_SHA, attempt=1, **kwargs)

    def test_a_simulated_run_binds_the_commit_simulate(self):
        self.assertEqual(self.doc(commit="simulate")["commit"], "simulate")

    def test_the_pilot_arms_take_no_freeze(self):
        # [ST3] E0 and E1 run before the confirmatory freeze.
        self.assertIsNone(self.doc("E1", "schnell")["freeze"])
        self.assertIsNone(self.doc("E0", "schnell")["freeze"])
        for arm in ("E0", "E1"):
            with self.subTest(arm=arm), self.assertRaisesRegex(ConfigError, f"freeze must be None for {arm}"):
                self.doc(arm, "schnell", freeze=copy.deepcopy(FREEZE))

    def test_a_confirmatory_document_takes_a_well_formed_freeze_or_none(self):
        # None only where the freeze gate is skipped (simulate); `run` refuses a real E2-E4
        # document without a freeze (run step 3), which is the driver's check.
        self.assertIsNone(self.doc(freeze=None)["freeze"])
        bad = {
            "a missing key": {k: v for k, v in FREEZE.items() if k != "tag_code_files"},
            "an extra key": {**FREEZE, "run_id": "x"},
            "another tag": {**FREEZE, "tag": "protocol-v2.0"},
            "a short tag commit": {**FREEZE, "tag_commit": "e" * 39},
            "an uppercase protocol hash": {**FREEZE, "protocol_sha256": "A" * 64},
            "a bad code hash": {**FREEZE, "tag_code_sha256": None},
            "files not a table": {**FREEZE, "tag_code_files": [["s2zbench/config.py", "1" * 64]]},
            "a bad file hash": {**FREEZE, "tag_code_files": {"s2zbench/config.py": "1" * 63}},
            "an empty path": {**FREEZE, "tag_code_files": {"": "1" * 64}},
            "not a table": ["protocol-v1.0"],
        }
        for what, freeze in bad.items():
            with self.subTest(freeze=what), self.assertRaisesRegex(ConfigError, r"freeze"):
                self.doc(freeze=freeze)

    def test_the_freeze_is_copied_into_the_document(self):
        freeze = copy.deepcopy(FREEZE)
        doc = self.doc(freeze=freeze)
        freeze["tag_code_files"]["s2zbench/new.py"] = "9" * 64
        freeze["tag_commit"] = "0" * 40
        self.assertEqual(doc["freeze"], FREEZE)

    def test_an_e0_document(self):
        doc = self.doc("E0", "schnell")
        self.assertEqual(json.loads(doc["plan"])["arm"]["hold_s"], 900.0)
        self.assertEqual(json.loads(doc["plan"])["schedule"], [])
        self.assertRegex(self.token("E0", "schnell"), r"\A[0-9a-f]{12}\Z")


class CannotRunTests(unittest.TestCase):
    """[AD67, AD80] The owner's `plan --cannot-run M --reason TEXT` statements in the document."""

    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)
        self.private = config.private_from_dict(raw_private(), today=TODAY)

    def doc(self, cannot_run, arm="E2", model="qwen"):
        return config.approval_document(self.plan, arm, model, self.private, **approval_kwargs(arm, cannot_run=cannot_run))

    def assert_refused(self, cannot_run, pattern, arm="E2", model="qwen"):
        with self.assertRaisesRegex(ConfigError, pattern):
            self.doc(cannot_run, arm, model)

    def test_none_by_default(self):
        self.assertEqual(self.doc(()), self.doc([]))
        self.assertEqual(self.doc(())["cannot_run"], [])
        kwargs = approval_kwargs("E2")
        kwargs.pop("cannot_run")
        self.assertEqual(config.approval_document(self.plan, "E2", "qwen", self.private, **kwargs)["cannot_run"], [])

    def test_stored_in_the_order_given_with_the_owners_exact_text(self):
        statements = [("krea", "  registry outage, DEVIATIONS.md 2026-12-20 "), ("hidream", "image defect")]
        self.assertEqual(
            self.doc(statements)["cannot_run"],
            [{"model": "krea", "reason": "  registry outage, DEVIATIONS.md 2026-12-20 "},
             {"model": "hidream", "reason": "image defect"}],
        )

    def test_pairs_mappings_and_any_iterable_are_the_same_statements(self):
        # `run` copies the stored {"model", "reason"} form back when it rebuilds the document.
        pairs = [("krea", "r1"), ["hidream", "r2"]]
        stored = [{"model": "krea", "reason": "r1"}, {"model": "hidream", "reason": "r2"}]
        self.assertEqual(self.doc(pairs), self.doc(stored))
        self.assertEqual(self.doc(iter(pairs)), self.doc(tuple(stored)))
        stored_doc = self.doc(pairs)
        self.assertEqual(self.doc(stored_doc["cannot_run"]), stored_doc)

    def test_refused_for_the_pilot_arms(self):
        # AD48 orders only the E2-E4 re-attempts, so E0 and E1 take no statement at all.
        for arm in ("E0", "E1"):
            with self.subTest(arm=arm):
                self.assert_refused([("schnell", "reason")], f"--cannot-run is refused for {arm}", arm, "schnell")
                self.assertEqual(self.doc((), arm, "schnell")["cannot_run"], [])

    def test_refused_for_a_model_outside_the_arm_or_the_planned_model(self):
        raw = raw_plan()
        raw["arms"]["E2"]["models"] = ["schnell", "qwen"]
        plan = config.plan_from_dict(raw)
        with self.assertRaisesRegex(ConfigError, r"cannot-run statement 1 names 'krea', which arm E2 does not run"):
            config.approval_document(plan, "E2", "qwen", self.private, **approval_kwargs("E2", cannot_run=[("krea", "r")]))
        self.assert_refused([("hidream", "r"), ("qwen", "r")], r"statement 2 names 'qwen', the model being planned")
        self.assert_refused([("flux9", "r")], r"statement 1 names 'flux9', which arm E2 does not run")

    def test_each_statement_needs_a_reason_of_its_own(self):
        for reason in ("", "   ", None, 7, "line one\nline two", "tab\there"):
            with self.subTest(reason=reason):
                self.assert_refused([("krea", "ok"), ("hidream", reason)], r"statement 2 needs a non-empty --reason")

    def test_malformed_statements_and_lists(self):
        cases = (
            ([("krea",)], r"statement 1 must be a \(model, reason\) pair"),
            ([("krea", "r", "extra")], r"statement 1 must be a \(model, reason\) pair"),
            (["krea"], r"statement 1 must be a \(model, reason\) pair"),
            ([{"model": "krea"}], r"statement 1 must hold exactly model and reason"),
            ([{"model": "krea", "reason": "r", "run": "x"}], r"statement 1 must hold exactly model and reason"),
            ([(None, "r")], r"statement 1 must name a plan model key"),
            ([("Krea", "r")], r"statement 1 must name a plan model key"),
            ("krea", r"cannot_run must be a sequence of \(model, reason\) pairs"),
            ({"krea": "r"}, r"cannot_run must be a sequence of \(model, reason\) pairs"),
            (None, r"cannot_run must be a sequence of \(model, reason\) pairs"),
        )
        for cannot_run, pattern in cases:
            with self.subTest(cannot_run=cannot_run):
                self.assert_refused(cannot_run, pattern)


class SaveLoadApprovalTests(unittest.TestCase):
    """[H3] plan stores the document under <state>/approvals/<token>.json; run loads it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="s2zb-approvals-")
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name) / "state"
        self.plan = config.load_plan(PLAN_PATH)
        self.private = config.private_from_dict(raw_private(), today=TODAY)
        self.doc = config.approval_document(
            self.plan, "E2", "krea", self.private, **approval_kwargs("E2", cannot_run=[("qwen", "a reason")])
        )
        self.token = config.approval_token_of(self.doc)

    def store_raw(self, doc, name=None, *, text=None):
        """Write a file by hand under approvals/, as an older plan or an editor might have left it."""
        directory = self.state / "approvals"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name or config.approval_token_of(doc)}.json"
        path.write_text(text if text is not None else json.dumps(doc), encoding="utf-8")
        return path

    def test_save_writes_canonical_json_create_only_and_private(self):
        path = config.save_approval(self.state, self.doc)
        self.assertEqual(path, self.state / "approvals" / f"{self.token}.json")
        data = path.read_bytes()
        self.assertEqual(data, (json.dumps(self.doc, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii"))
        self.assertEqual(hashlib.sha256(data.rstrip(b"\n")).hexdigest()[:12], self.token)  # the name is the hash
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode) & 0o077, 0)
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), [path.name])  # no temporary file left

    def test_saving_the_identical_document_again_is_accepted(self):
        first = config.save_approval(self.state, self.doc)
        self.assertEqual(config.save_approval(self.state, copy.deepcopy(self.doc)), first)
        self.assertEqual(sorted(p.name for p in first.parent.iterdir()), [first.name])

    def test_a_different_file_under_the_name_is_never_replaced(self):
        path = self.store_raw(self.doc, self.token, text='{"edited": true}')
        with self.assertRaisesRegex(ConfigError, f"approvals/{self.token}.json already exists with other content"):
            config.save_approval(self.state, self.doc)
        self.assertEqual(path.read_text("utf-8"), '{"edited": true}')

    def test_save_refuses_a_name_that_is_not_a_regular_file(self):
        directory = self.state / "approvals"
        directory.mkdir(parents=True)
        (directory / "elsewhere.json").write_text("{}", encoding="utf-8")
        (directory / f"{self.token}.json").symlink_to(directory / "elsewhere.json")
        with self.assertRaisesRegex(ConfigError, "is not a regular file"):
            config.save_approval(self.state, self.doc)
        (directory / f"{self.token}.json").unlink()
        (directory / f"{self.token}.json").mkdir()
        with self.assertRaisesRegex(ConfigError, "is not a regular file"):
            config.save_approval(self.state, self.doc)

    def test_save_refuses_a_document_that_is_not_this_versions(self):
        without = {k: v for k, v in self.doc.items() if k != "cannot_run"}
        for bad, pattern in (
            (without, "has no cannot_run"),
            ({**self.doc, "format": "s2zb.approval.v2"}, "not in format s2zb.approval.v3"),
            ({**self.doc, "extra": 1}, "unknown extra"),
            ([], "must be a JSON object"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ConfigError, pattern):
                config.save_approval(self.state, bad)
        self.assertFalse((self.state / "approvals").exists() and any((self.state / "approvals").iterdir()))

    def test_load_returns_the_stored_document(self):
        config.save_approval(self.state, self.doc)
        self.assertEqual(config.load_approval(self.state, self.token), self.doc)
        self.assertEqual(config.load_approval(str(self.state), f"  {self.token.upper()}\n"), self.doc)

    def test_load_refuses_a_missing_document(self):
        with self.assertRaisesRegex(ConfigError, f"no approval document for token {self.token}: run `plan`"):
            config.load_approval(self.state, self.token)

    def test_load_checks_the_token_before_it_becomes_a_path(self):
        outside = self.state.parent / "outside.json"
        outside.write_text(json.dumps(self.doc), encoding="utf-8")
        for bad in ("", "abc", "../outside", "../" * 4 + "etc", "0" * 13, "g" * 12, self.token + ".json", None, 123):
            with self.subTest(token=bad), self.assertRaisesRegex(ConfigError, "an approval token is 12 hex characters"):
                config.load_approval(self.state, bad)

    def test_load_refuses_a_file_that_does_not_hash_to_its_name(self):
        edited = {**self.doc, "attempt": 2}
        self.store_raw(edited, self.token)
        with self.assertRaisesRegex(ConfigError, f"approvals/{self.token}.json does not hash to its name"):
            config.load_approval(self.state, self.token)

    def test_load_refuses_a_document_without_cannot_run(self):
        # [AD80] A document written before the --cannot-run statements were bound: `run` refuses it,
        # and the owner runs `plan` again.
        old = {k: v for k, v in self.doc.items() if k != "cannot_run"}
        self.store_raw(old)
        with self.assertRaisesRegex(ConfigError, r"has no cannot_run.*run `plan` again"):
            config.load_approval(self.state, config.approval_token_of(old))

    def test_load_refuses_other_shapes_stored_under_their_own_hash(self):
        cases = (
            ({**self.doc, "format": "s2zb.approval.v2"}, "not in format s2zb.approval.v3"),
            ({**self.doc, "extra": 1}, r"is not an approval document \(unknown extra\)"),
            ({k: v for k, v in self.doc.items() if k not in ("commit", "cannot_run")}, r"missing cannot_run, commit"),
            ({"plan": "x"}, "is not an approval document"),
        )
        for doc, pattern in cases:
            with self.subTest(pattern=pattern):
                self.store_raw(doc)
                with self.assertRaisesRegex(ConfigError, pattern):
                    config.load_approval(self.state, config.approval_token_of(doc))

    def test_load_refuses_files_that_are_not_strict_json_objects(self):
        cases = (
            ("{not json", "is not valid JSON"),
            ('["a", "list"]', "must hold a JSON object"),
            ('{"attempt": 1, "attempt": 2}', "is not valid JSON"),
            ('{"attempt": NaN}', "is not valid JSON"),
            ("\udcff", "is not valid JSON"),
        )
        for text, pattern in cases:
            with self.subTest(text=text):
                path = self.store_raw(None, self.token, text="")
                path.write_bytes(text.encode("utf-8", "surrogateescape"))
                with self.assertRaisesRegex(ConfigError, pattern):
                    config.load_approval(self.state, self.token)

    def test_a_round_trip_through_run_rebuilding_the_document(self):
        # `run` rebuilds the document from the current files, with freeze and cannot_run copied from
        # the stored one, and compares (run step 3): the rebuild is identical and has the same token.
        config.save_approval(self.state, self.doc)
        stored = config.load_approval(self.state, self.token)
        rebuilt = config.approval_document(
            self.plan, "E2", "krea", self.private,
            **approval_kwargs("E2", freeze=stored["freeze"], cannot_run=stored["cannot_run"]),
        )
        self.assertEqual(rebuilt, stored)
        self.assertEqual(config.approval_token_of(rebuilt), self.token)


class RunIdAndTagTests(unittest.TestCase):
    def test_run_id_format(self):
        self.assertEqual(config.make_run_id("E1", "schnell", NOW), "e1-schnell-20261210T153059Z")
        self.assertEqual(config.make_run_id("E3", "hidream", NOW.timestamp()), "e3-hidream-20261210T153059Z")
        self.assertEqual(config.make_run_id("E2", "qwen", int(NOW.timestamp())), "e2-qwen-20261210T153059Z")
        self.assertRegex(
            config.make_run_id("E4", "krea", NOW), r"\A[a-z][a-z0-9]*-[a-z][a-z0-9-]*-\d{8}T\d{6}Z\Z"
        )

    def test_run_id_is_utc_and_truncates_to_the_second(self):
        cet = dt.timezone(dt.timedelta(hours=1))
        self.assertEqual(config.make_run_id("E1", "schnell", NOW.astimezone(cet)), "e1-schnell-20261210T153059Z")
        self.assertEqual(config.make_run_id("E1", "schnell", NOW.timestamp() + 0.999), "e1-schnell-20261210T153059Z")

    def test_run_id_refusals(self):
        with self.assertRaisesRegex(ConfigError, "timezone-aware"):
            config.make_run_id("E1", "schnell", NOW.replace(tzinfo=None))
        for bad in (True, math.nan, math.inf, "2026-12-10T15:30:59Z", None):
            with self.subTest(now=bad), self.assertRaises(ConfigError):
                config.make_run_id("E1", "schnell", bad)
        for arm in ("E-1", "1E", "", None, "E1/../x"):
            with self.subTest(arm=arm), self.assertRaisesRegex(ConfigError, "arm_id"):
                config.make_run_id(arm, "schnell", NOW)
        for model in ("Qwen", "qwen image", "", None, "../qwen"):
            with self.subTest(model=model), self.assertRaisesRegex(ConfigError, "model_key"):
                config.make_run_id("E1", model, NOW)

    def test_endpoint_tag_is_the_first_six_hex_of_sha256(self):
        run_id = "e1-schnell-20261210T153059Z"
        self.assertEqual(config.endpoint_tag(run_id), hashlib.sha256(run_id.encode()).hexdigest()[:6])
        self.assertEqual(config.endpoint_tag(run_id), "2ea37d")  # frozen: names in old state files stay valid
        self.assertRegex(config.endpoint_tag("anything"), r"\A[0-9a-f]{6}\Z")
        self.assertNotEqual(config.endpoint_tag(run_id), config.endpoint_tag("e1-schnell-20261210T153100Z"))
        for bad in ("", "   ", None, 7):
            with self.subTest(run_id=bad), self.assertRaisesRegex(ConfigError, "run_id"):
                config.endpoint_tag(bad)

    def test_to_utc(self):
        self.assertEqual(config.to_utc(NOW.timestamp()), NOW)
        self.assertEqual(config.to_utc(NOW.astimezone(dt.timezone(dt.timedelta(hours=-5)))).tzinfo, dt.timezone.utc)


class PlanValidationTests(unittest.TestCase):
    def assert_invalid(self, mutate, pattern):
        raw = raw_plan()
        mutate(raw)
        with self.assertRaisesRegex(ConfigError, pattern):
            config.plan_from_dict(raw)

    def test_unknown_references(self):
        self.assert_invalid(
            lambda r: r["arms"]["E2"].update(models=["schnell", "flux9"]), r"arms\.E2\.models: unknown model\(s\) flux9"
        )
        self.assert_invalid(lambda r: r["arms"]["E4"].update(gpu="H100"), r"arms\.E4\.gpu: unknown GPU 'H100'")

    def test_flashboot(self):
        self.assert_invalid(lambda r: r["arms"]["E3"].update(flashboot="PRIORITY_FLASHBOOT"), "must be OFF or FLASHBOOT")
        self.assert_invalid(lambda r: r["arms"]["E3"].update(flashboot=True), "flashboot: must be a non-empty string")

    def test_gap_forms(self):
        self.assert_invalid(lambda r: r["arms"]["E2"].update(order_seed=1), "not both")
        self.assert_invalid(lambda r: r["arms"]["E2"].pop("gaps_s"), "needs gaps_s")
        self.assert_invalid(lambda r: r["arms"]["E3"].pop("order_seed"), r"order_seed: is required together")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(gaps_s=[60, -1]), "non-negative")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(gaps_s=[]), "non-empty list of numbers")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(gaps_s=[60, True]), "non-empty list of numbers")
        self.assert_invalid(lambda r: r["arms"]["E3"].update(gap_levels_s=[60, 60]), "must not repeat")
        self.assert_invalid(lambda r: r["arms"]["E3"].update(gap_levels_s=[0, 60]), "positive")
        self.assert_invalid(lambda r: r["arms"]["E3"].update(episodes_per_level=0), "episodes_per_level: must be >= 1")

    def test_prompts(self):
        self.assert_invalid(lambda r: r["global"]["prompts"].pop(), "exactly 12 prompts, not 11")
        self.assert_invalid(lambda r: r["global"]["prompts"].append("A blue vase on a shelf"), "not 13")
        self.assert_invalid(lambda r: r["global"]["prompts"].__setitem__(1, r["global"]["prompts"][0]), "must not repeat")
        self.assert_invalid(
            lambda r: r["global"]["prompts"].__setitem__(4, "A portrait of a smiling woman"), "mentions portrait, woman"
        )
        self.assert_invalid(lambda r: r["global"]["prompts"].__setitem__(4, "   "), "non-empty strings")

    def test_unknown_keys_and_tables_are_errors(self):
        self.assert_invalid(
            lambda r: r["arms"]["E1"].update(warm_per_episodes=2), r"arms\.E1: unknown key\(s\) warm_per_episodes"
        )
        self.assert_invalid(lambda r: r["global"].update(cap=1), r"global: unknown key\(s\) cap")
        self.assert_invalid(lambda r: r["models"]["qwen"].update(worst_s=1), r"models\.qwen: unknown key\(s\) worst_s")
        self.assert_invalid(lambda r: r.update(extras={}), r"unknown table\(s\) extras")
        self.assert_invalid(lambda r: r.pop("global"), r"missing \[global\]")

    def test_the_attempt_limit_is_not_a_plan_key(self):
        # [ST5, ST6] constants.MAX_ATTEMPTS is a code ceiling, so the plan file cannot raise it.
        self.assert_invalid(lambda r: r["global"].update(max_attempts=3), r"global: unknown key\(s\) max_attempts")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(max_attempts=3), r"arms\.E2: unknown key\(s\) max_attempts")

    def test_numeric_rules(self):
        self.assert_invalid(lambda r: r["arms"]["E2"].update(cap_usd=31), "exceeds the global cap 25")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(warm_per_episode=4), "between 0 and 3")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(idle_timeout_s=5.5), "idle_timeout_s: must be an integer")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(idle_timeout_s=True), "idle_timeout_s: must be an integer")
        self.assert_invalid(lambda r: r["arms"]["E2"].update(idle_timeout_s=0), "between 1 and 3600")
        self.assert_invalid(lambda r: r["models"]["qwen"].update(timeout_ms=30000), "between 60000 and 1800000")
        self.assert_invalid(lambda r: r["global"].update(poll_workers_fast_s=60.0), "must not exceed poll_workers_slow_s")
        self.assert_invalid(lambda r: r["global"].update(prompt_seed_base=-1), "prompt_seed_base: must be between")

    def test_projection_and_pacing_settings(self):
        new_keys = (
            "projection_margin", "noop_max_s", "job_ttl_margin_s", "max_api_sleep_s", "teardown_drain_s",
            "management_floor_fraction",
        )
        for key in new_keys:
            with self.subTest(missing=key):
                self.assert_invalid(lambda r, k=key: r["global"].pop(k), rf"global\.{key}: is required")
            with self.subTest(text=key):
                self.assert_invalid(lambda r, k=key: r["global"].update({k: "1"}), rf"global\.{key}: must be a number")
            with self.subTest(boolean=key):
                self.assert_invalid(lambda r, k=key: r["global"].update({k: True}), rf"global\.{key}: must be a number")
        for key in new_keys[1:]:
            for bad in (0, -1):
                with self.subTest(key=key, value=bad):
                    self.assert_invalid(lambda r, k=key, v=bad: r["global"].update({k: v}), rf"global\.{key}: must be > 0")
        self.assert_invalid(lambda r: r["global"].update(projection_margin=0.9), r"projection_margin: must be >= 1")
        self.assert_invalid(lambda r: r["global"].update(management_floor_fraction=1.0), "must be below 1")
        self.assert_invalid(lambda r: r["global"].update(management_floor_fraction=1.5), "must be below 1")
        raw = raw_plan()
        raw["global"].update(projection_margin=1, management_floor_fraction=0.5)
        g = config.plan_from_dict(raw).global_
        self.assertEqual((g.projection_margin, g.management_floor_fraction), (1.0, 0.5))

    def test_scale_down_stop_s(self):
        # Required like every global (no silent default), a number, and positive: 0 would stop a
        # run at the first poll that still lists the worker after its idle timeout + 2 s.
        self.assert_invalid(lambda r: r["global"].pop("scale_down_stop_s"), r"global\.scale_down_stop_s: is required")
        for bad in ("300", True, None, [300]):
            with self.subTest(value=bad):
                self.assert_invalid(lambda r, v=bad: r["global"].update(scale_down_stop_s=v),
                                    r"global\.scale_down_stop_s: must be a number")
        for bad in (0, 0.0, -1, -300.5):
            with self.subTest(value=bad):
                self.assert_invalid(lambda r, v=bad: r["global"].update(scale_down_stop_s=v),
                                    r"global\.scale_down_stop_s: must be > 0")
        self.assert_invalid(lambda r: r["global"].update(scale_down_stop_s=math.inf), "must be a number")
        for good, expected in ((300, 300.0), (90.5, 90.5)):
            raw = raw_plan()
            raw["global"]["scale_down_stop_s"] = good
            g = config.plan_from_dict(raw).global_
            self.assertEqual(g.scale_down_stop_s, expected)
            self.assertIsInstance(g.scale_down_stop_s, float)

    def test_model_bounds(self):
        for key in config.BOUND_KEYS:
            with self.subTest(missing=key):
                self.assert_invalid(lambda r, k=key: r["models"]["krea"].pop(k), rf"models\.krea\.{key}: is required")
            for bad in (0, -5, True, "180"):
                with self.subTest(key=key, value=bad):
                    self.assert_invalid(lambda r, k=key, v=bad: r["models"]["krea"].update({k: v}), rf"models\.krea\.{key}")
        self.assert_invalid(
            lambda r: r["models"]["qwen"].update(run_max_s=79), r"models\.qwen\.run_max_s: must be at least expected_run_s \(80\)"
        )
        self.assert_invalid(
            lambda r: r["models"]["qwen"].update(start_max_s=39.5), r"start_max_s: must be at least expected_start_s \(40\)"
        )
        raw = raw_plan()
        raw["models"]["qwen"].update(run_max_s=80, start_max_s=40.0)  # equal to the expected values is allowed
        model = config.plan_from_dict(raw).models["qwen"]
        self.assertEqual((model.run_max_s, model.start_max_s), (80.0, 40.0))

    def test_model_rules(self):
        self.assert_invalid(lambda r: r["models"]["qwen"].update(convention="v4"), "must be one of v2-nvidia, v3-venv")
        self.assert_invalid(lambda r: r["models"]["qwen"].update(min_cuda="12.4"), "at least 12.8 for v3-venv")
        self.assert_invalid(lambda r: r["models"]["qwen"].update(min_cuda="12"), "min_cuda: has an invalid format")
        self.assert_invalid(lambda r: r["models"]["qwen"].update(model_id="not a repo"), "model_id: has an invalid format")
        self.assert_invalid(lambda r: r["models"]["krea"].update(needs_registry="yes"), "must be true or false")

    def test_names_used_in_endpoint_names(self):
        self.assert_invalid(lambda r: r["arms"].__setitem__("E-5", copy.deepcopy(r["arms"]["E2"])), "arm ids are a letter")
        # v0.5: arm ids are exactly the keys of constants.ARM_CAPS_USD [ST6], so a lowercase twin
        # of E2 is refused by name before the (v0.4) letter-case check could see it.
        self.assert_invalid(lambda r: r["arms"].__setitem__("e2", copy.deepcopy(r["arms"]["E2"])), "ARM_CAPS_USD")
        self.assert_invalid(lambda r: r["models"].__setitem__("Qwen", copy.deepcopy(r["models"]["qwen"])), "lowercase")

    def test_defaults_for_optional_model_keys(self):
        raw = raw_plan()
        del raw["models"]["schnell"]["disk_gb"], raw["models"]["schnell"]["needs_registry"]
        model = config.plan_from_dict(raw).models["schnell"]
        self.assertEqual((model.disk_gb, model.needs_registry), (80, False))

    def test_file_errors(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "plan.toml"
            bad.write_text("[global\ncap_usd = 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, r"plan\.toml: not valid TOML"):
                config.load_plan(bad)
            with self.assertRaisesRegex(ConfigError, "file not found"):
                config.load_plan(Path(d) / "missing.toml")


class GlobalV05KeyTests(unittest.TestCase):
    """prestage_s [ST8], bill_initializing [S2] and poll_workers_slow_jitter_s [AD61, AD80]: each takes
    its documented default when absent and is validated when present."""

    def plan_with(self, **values):
        raw = raw_plan()
        for key in V05_GLOBAL_KEYS:
            raw["global"].pop(key, None)
        raw["global"].update(values)
        return config.plan_from_dict(raw)

    def assert_invalid(self, pattern, **values):
        with self.assertRaisesRegex(ConfigError, pattern):
            self.plan_with(**values)

    def test_the_documented_defaults(self):
        self.assertEqual(config.DEFAULT_PRESTAGE_S, 900.0)
        self.assertIs(config.DEFAULT_BILL_INITIALIZING, True)
        self.assertEqual(config.DEFAULT_SLOW_JITTER_S, 10.0)

    def test_absent_keys_take_their_defaults(self):
        g = self.plan_with().global_
        self.assertEqual(g.prestage_s, 900.0)
        self.assertIs(g.bill_initializing, True)
        self.assertEqual(g.poll_workers_slow_jitter_s, 10.0)
        self.assertIsInstance(g.prestage_s, float)
        self.assertIsInstance(g.poll_workers_slow_jitter_s, float)

    def test_each_default_applies_on_its_own(self):
        values = lambda g: (g.prestage_s, g.bill_initializing, g.poll_workers_slow_jitter_s)  # noqa: E731
        self.assertEqual(values(self.plan_with(prestage_s=600).global_), (600.0, True, 10.0))
        self.assertEqual(values(self.plan_with(bill_initializing=False).global_), (900.0, False, 10.0))
        self.assertEqual(values(self.plan_with(poll_workers_slow_jitter_s=4).global_), (900.0, True, 4.0))

    def test_prestage_s_is_a_number_at_least_zero(self):
        for good, expected in ((0, 0.0), (900, 900.0), (1200.5, 1200.5)):
            with self.subTest(value=good):
                value = self.plan_with(prestage_s=good).global_.prestage_s
                self.assertEqual(value, expected)
                self.assertIsInstance(value, float)
        for bad in (-1, -0.5):
            with self.subTest(value=bad):
                self.assert_invalid(r"global\.prestage_s: must be >= 0", prestage_s=bad)
        for bad in ("900", True, False, [900], math.inf, math.nan):
            with self.subTest(value=bad):
                self.assert_invalid(r"global\.prestage_s: must be a number", prestage_s=bad)

    def test_bill_initializing_is_a_boolean(self):
        self.assertIs(self.plan_with(bill_initializing=True).global_.bill_initializing, True)
        self.assertIs(self.plan_with(bill_initializing=False).global_.bill_initializing, False)
        for bad in ("true", "false", 1, 0, 1.0):
            with self.subTest(value=bad):
                self.assert_invalid(r"global\.bill_initializing: must be true or false", bill_initializing=bad)

    def test_slow_jitter_is_at_least_zero_and_below_the_slow_mean(self):
        # [AD61] Each slow interval is drawn from [mean - jitter, mean + jitter]; the plan's mean
        # (poll_workers_slow_s) is 30 s, so every accepted jitter keeps the intervals positive.
        for good, expected in ((0, 0.0), (10, 10.0), (29.999, 29.999)):
            with self.subTest(value=good):
                value = self.plan_with(poll_workers_slow_jitter_s=good).global_.poll_workers_slow_jitter_s
                self.assertEqual(value, expected)
                self.assertIsInstance(value, float)
        for bad in (-0.001, -10):
            with self.subTest(value=bad):
                self.assert_invalid(r"global\.poll_workers_slow_jitter_s: must be >= 0", poll_workers_slow_jitter_s=bad)
        for bad in (30, 30.0, 31, 600):
            with self.subTest(value=bad):
                self.assert_invalid(
                    r"global\.poll_workers_slow_jitter_s: must be below poll_workers_slow_s \(30\), not",
                    poll_workers_slow_jitter_s=bad,
                )
        for bad in ("10", True, [10], math.inf):
            with self.subTest(value=bad):
                self.assert_invalid(r"global\.poll_workers_slow_jitter_s: must be a number", poll_workers_slow_jitter_s=bad)

    def test_the_jitter_bound_follows_the_slow_mean(self):
        g = self.plan_with(poll_workers_slow_s=60, poll_workers_slow_jitter_s=45).global_
        self.assertEqual((g.poll_workers_slow_s, g.poll_workers_slow_jitter_s), (60.0, 45.0))
        self.assert_invalid(
            r"must be below poll_workers_slow_s \(8\), not 8$", poll_workers_slow_s=8, poll_workers_slow_jitter_s=8
        )

    def test_the_default_jitter_is_checked_like_an_explicit_value(self):
        # A plan whose slow mean is 10 s or less must set the jitter itself: the 10 s default would
        # draw intervals of 0 s or less.
        self.assert_invalid(
            r"poll_workers_slow_jitter_s: must be below poll_workers_slow_s \(10\), not 10 "
            r"\(the default, used because the key is absent\)",
            poll_workers_slow_s=10,
        )
        self.assertEqual(
            self.plan_with(poll_workers_slow_s=10, poll_workers_slow_jitter_s=9.5).global_.poll_workers_slow_jitter_s, 9.5
        )
        self.assertEqual(self.plan_with(poll_workers_slow_s=10.5).global_.poll_workers_slow_jitter_s, 10.0)

    def test_misspelled_keys_are_refused(self):
        for typo in ("prestage", "pre_stage_s", "bill_initialising", "poll_workers_slow_jitter", "poll_workers_jitter_s"):
            with self.subTest(key=typo):
                self.assert_invalid(rf"global: unknown key\(s\) {typo} ", **{typo: 1})


class CapCeilingTests(unittest.TestCase):
    """[ST6, AD15] The code ceilings: the global cap at most constants.GLOBAL_CAP_USD, arm ids exactly
    the keys of constants.ARM_CAPS_USD, and each arm's cap at most its ceiling and the global cap.
    Each test sets the caps it relies on, so it does not depend on the shipped plan's caps."""

    def assert_invalid(self, raw, pattern):
        with self.assertRaisesRegex(ConfigError, pattern):
            config.plan_from_dict(raw)

    def test_the_global_cap_is_at_most_its_ceiling(self):
        self.assertEqual(constants.GLOBAL_CAP_USD, 30.0)
        raw = raw_plan_with_e0()
        raw["global"]["cap_usd"] = 30
        self.assertEqual(config.plan_from_dict(raw).global_.cap_usd, 30.0)
        for bad in (30.01, 31, 1000):
            with self.subTest(cap=bad):
                raw = raw_plan_with_e0()
                raw["global"]["cap_usd"] = bad
                self.assert_invalid(
                    raw, rf"global\.cap_usd: {bad:g} exceeds the code ceiling constants\.GLOBAL_CAP_USD = 30 "
                )

    def test_arm_ids_are_the_keys_of_arm_caps_usd(self):
        self.assertEqual(tuple(constants.ARM_CAPS_USD), ("E0", "E1", "E2", "E3", "E4"))
        for bad in ("E5", "E9", "E00", "X1", "Pilot", "e2"):
            with self.subTest(arm=bad):
                raw = raw_plan_with_e0()
                raw["arms"][bad] = copy.deepcopy(raw["arms"]["E2"])
                self.assert_invalid(
                    raw, rf"arms\.{bad}: unknown arm id; the arms are the keys of constants\.ARM_CAPS_USD "
                    r"\(E0, E1, E2, E3, E4\)"
                )

    def test_each_arm_cap_is_at_most_its_ceiling(self):
        ceilings = {"E0": 1.0, "E1": 1.0, "E2": 9.5, "E3": 11.5, "E4": 14.5}
        self.assertEqual(dict(constants.ARM_CAPS_USD), ceilings)  # AD15's ceilings
        raw = raw_plan_with_e0()
        for arm_id, ceiling in ceilings.items():
            raw["arms"][arm_id]["cap_usd"] = ceiling
        plan = config.plan_from_dict(raw)
        self.assertEqual({arm_id: arm.cap_usd for arm_id, arm in plan.arms.items()}, ceilings)
        for arm_id, ceiling in ceilings.items():
            with self.subTest(arm=arm_id):
                over = copy.deepcopy(raw)
                over["arms"][arm_id]["cap_usd"] = ceiling + 0.01
                self.assert_invalid(
                    over,
                    rf"arms\.{arm_id}\.cap_usd: {ceiling + 0.01:g} exceeds the code ceiling "
                    rf"constants\.ARM_CAPS_USD\['{arm_id}'\] = {ceiling:g} ",
                )

    def test_a_lower_global_cap_still_bounds_each_arm(self):
        raw = raw_plan_with_e0()
        for table in raw["arms"].values():
            table["cap_usd"] = 0.5
        raw["global"]["cap_usd"] = 10.0
        raw["arms"]["E4"]["cap_usd"] = 10.0
        self.assertEqual(config.plan_from_dict(raw).arms["E4"].cap_usd, 10.0)
        raw["arms"]["E4"]["cap_usd"] = 12.0  # within E4's ceiling (14.5), above this plan's global cap
        self.assert_invalid(raw, r"arms\.E4\.cap_usd: 12 exceeds the global cap 10$")


class StandingApprovalTests(unittest.TestCase):
    """[AD162] config/standing-approval.toml: the owner's one approval for many runs."""

    GOOD = {"approved_at": "2026-12-10T18:41:49Z", "expires_at": "2026-12-20T18:30:00Z", "arms": ["E1", "E2"],
            "cap_usd": 25, "operator": "an assistant"}

    def test_the_shipped_approval_covers_the_remaining_arms(self):
        approval = config.load_standing(STANDING_PATH)
        self.assertEqual(approval.arms, ("E1", "E2", "E3", "E4"))  # E0 is done; a repeat of it asks again
        self.assertEqual(approval.sha256, hashlib.sha256(STANDING_PATH.read_bytes()).hexdigest())
        self.assertLess(approval.expires_at - approval.approved_at, 11 * 86400)

    def test_a_good_document(self):
        approval = config.standing_from_dict({"standing": dict(self.GOOD)}, sha256="a" * 64)
        self.assertEqual(approval, config.StandingApproval(
            approved_at=1796928109.0, expires_at=1797791400.0, arms=("E1", "E2"), cap_usd=25.0,
            operator="an assistant", sha256="a" * 64))

    def test_bad_documents_are_refused_by_key(self):
        for key, value, pattern in (
            ("approved_at", "2026-12-10", r"standing\.approved_at: has an invalid format"),
            ("approved_at", "2026-13-10T00:00:00Z", r"standing\.approved_at: is not a real date and time"),
            ("expires_at", "2026-12-20T18:30:00+05:30", r"standing\.expires_at: has an invalid format"),
            ("expires_at", self.GOOD["approved_at"], r"standing\.expires_at: must be later than approved_at"),
            ("arms", [], r"standing\.arms: must be a non-empty list"),
            ("arms", ["E1", "E1"], r"standing\.arms: must not repeat"),
            ("arms", ["E1", "E9"], r"standing\.arms: unknown arm\(s\) E9"),
            ("arms", ["e1"], r"standing\.arms: unknown arm\(s\) e1"),
            ("cap_usd", 0, r"standing\.cap_usd: must be > 0"),
            ("cap_usd", 30.5, r"standing\.cap_usd: 30\.5 exceeds the code ceiling"),
            ("cap_usd", True, r"standing\.cap_usd: must be a number"),
            ("cap_usd", float("nan"), r"standing\.cap_usd: must be a number"),
            ("operator", "", r"standing\.operator: must be a non-empty string"),
            ("operator", "me" + chr(64) + "home", r'standing\.operator: must not hold "@"'),
            ("note", "x", r"standing: unknown key\(s\) note"),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ConfigError, pattern):
                config.standing_from_dict({"standing": {**self.GOOD, key: value}})
        for key in self.GOOD:
            raw = {k: v for k, v in self.GOOD.items() if k != key}
            with self.subTest(missing=key), self.assertRaisesRegex(ConfigError, rf"standing\.{key}: is required"):
                config.standing_from_dict({"standing": raw})
        with self.assertRaisesRegex(ConfigError, r"missing \[standing\] table"):
            config.standing_from_dict({})
        with self.assertRaisesRegex(ConfigError, r"unknown table\(s\) other"):
            config.standing_from_dict({"standing": dict(self.GOOD), "other": {}})

    def test_a_missing_file_says_what_happens_without_it(self):
        with self.assertRaisesRegex(ConfigError, "file not found; without it, run asks for the typed confirmation"):
            config.load_standing(STANDING_PATH.with_name("no-such-approval.toml"))


class HoldFormTests(unittest.TestCase):
    """[ST1] The calibration arm (constants.CALIBRATION_ARM) in the hold form: create, verify, hold
    hold_s seconds without a job, tear down."""

    def plan(self, **changes):
        return config.plan_from_dict(raw_plan_with_e0(**changes))

    def assert_invalid(self, raw, pattern):
        with self.assertRaisesRegex(ConfigError, pattern):
            config.plan_from_dict(raw)

    def test_the_calibration_arm_is_e0(self):
        self.assertEqual(constants.CALIBRATION_ARM, "E0")
        self.assertEqual(
            config.HOLD_FORM_KEYS, ("title", "models", "gpu", "flashboot", "idle_timeout_s", "cap_usd", "hold_s")
        )

    def test_e0_loads_in_the_hold_form(self):
        plan = self.plan()
        e0 = plan.arms["E0"]
        self.assertEqual(list(plan.arms)[0], "E0")
        self.assertEqual(
            (e0.id, e0.title, e0.models, e0.gpu, e0.flashboot, e0.idle_timeout_s, e0.cap_usd),
            ("E0", "Lifecycle drill", ("schnell",), "A40", "FLASHBOOT", 5, 1.0),
        )
        self.assertEqual(e0.hold_s, 900.0)
        self.assertIsInstance(e0.hold_s, float)
        # No episodes: no gap form, and no warm or no-op jobs.
        self.assertEqual((e0.warm_per_episode, e0.noop_jobs), (0, 0))
        self.assertEqual((e0.gaps_s, e0.gap_levels_s, e0.episodes_per_level, e0.order_seed), (None, None, None, None))
        for arm_id in ("E1", "E2", "E3", "E4"):
            self.assertIsNone(plan.arms[arm_id].hold_s)

    def test_e0_may_list_one_model_per_account(self):
        # [AD28] One model per account the study uses; the cross-check of their accounts against the
        # private config belongs to check_private_against_plan, not to the plan alone.
        self.assertEqual(self.plan(models=["schnell", "krea"]).arms["E0"].models, ("schnell", "krea"))

    def test_a_hold_has_no_episodes(self):
        plan = self.plan()
        self.assertEqual(config.schedule("E0", plan), [])
        self.assertEqual(config.schedule("e0", plan), [])
        self.assertEqual(config.schedule(plan.arms["E0"], plan), [])
        self.assertEqual(len(config.schedule("E2", plan)), 10)  # the episodic arms keep their schedules

    def test_canonical_json_covers_the_hold_form(self):
        plan = self.plan()
        text = config.canonical_plan_json(plan, "E0")
        doc = json.loads(text)
        self.assertEqual(doc["format"], "s2zb.plan.v3")
        self.assertEqual((doc["arm"]["id"], doc["arm"]["hold_s"], doc["schedule"]), ("E0", 900.0, []))
        self.assertEqual(list(doc["models"]), ["schnell"])
        self.assertEqual(doc["gpu"]["name"], "A40")
        self.assertNotEqual(config.canonical_plan_json(self.plan(hold_s=600), "E0"), text)
        # The hold does not shape the episodic arms' runs, whose arm JSON carries hold_s null.
        e1 = config.canonical_plan_json(plan, "E1")
        self.assertEqual(config.canonical_plan_json(self.plan(hold_s=600), "E1"), e1)
        self.assertIsNone(json.loads(e1)["arm"]["hold_s"])

    def test_an_e0_run_gets_its_own_approval_token(self):
        private = config.private_from_dict(raw_private(), today=TODAY)
        provenance = {"code_sha256": CODE_SHA, "commit": COMMIT, "freeze": None}  # E0 binds no freeze
        token = config.approval_token(self.plan(), "E0", "schnell", private, PROTOCOL_SHA, HANDLER_SHA, 1, **provenance)
        self.assertRegex(token, r"\A[0-9a-f]{12}\Z")
        longer = config.approval_token(
            self.plan(hold_s=1200), "E0", "schnell", private, PROTOCOL_SHA, HANDLER_SHA, 1, **provenance
        )
        self.assertNotEqual(longer, token)

    def test_the_hold_form_refuses_every_episode_key_by_name(self):
        extras = (
            {"gaps_s": [60]}, {"warm_per_episode": 0}, {"noop_jobs": 0},
            {"gap_levels_s": [60], "episodes_per_level": 1, "order_seed": 1}, {"long_gap_s": 0}, {"episodes": 1},
        )
        for extra in extras:
            with self.subTest(extra=sorted(extra)):
                self.assert_invalid(
                    raw_plan_with_e0(**extra),
                    r"arms\.E0: E0 uses the hold form \(no episodes\), with exactly title, models, gpu, flashboot, "
                    r"idle_timeout_s, cap_usd, hold_s; unknown key\(s\) " + re.escape(", ".join(sorted(extra))) + "$",
                )

    def test_every_hold_form_key_is_required(self):
        for key in config.HOLD_FORM_KEYS:
            with self.subTest(missing=key):
                self.assert_invalid(raw_plan_with_e0(drop=(key,)), rf"arms\.E0\.{key}: is required")
        self.assert_invalid(raw_plan_with_e0(drop=("hold_s",)), r"arms\.E0\.hold_s: is required: E0 uses the hold form")

    def test_hold_s_is_a_positive_number(self):
        for good, expected in ((1, 1.0), (900, 900.0), (1800.5, 1800.5)):
            with self.subTest(value=good):
                self.assertEqual(self.plan(hold_s=good).arms["E0"].hold_s, expected)
        for bad in (0, 0.0, -1, -900.5):
            with self.subTest(value=bad):
                self.assert_invalid(raw_plan_with_e0(hold_s=bad), r"arms\.E0\.hold_s: must be > 0")
        for bad in ("900", True, [900], math.inf, math.nan):
            with self.subTest(value=bad):
                self.assert_invalid(raw_plan_with_e0(hold_s=bad), r"arms\.E0\.hold_s: must be a number")

    def test_only_the_calibration_arm_uses_the_hold_form(self):
        for arm_id in ("E1", "E2", "E3", "E4"):
            refusal = rf"arms\.{arm_id}\.hold_s: only E0, the calibration arm, uses the hold form; {arm_id} runs episodes"
            with self.subTest(arm=arm_id, form="episodes plus hold_s"):
                raw = raw_plan()
                raw["arms"][arm_id]["hold_s"] = 900
                self.assert_invalid(raw, refusal)
            with self.subTest(arm=arm_id, form="the hold form"):
                raw = raw_plan()
                raw["arms"][arm_id] = e0_table(cap_usd=0.5)
                self.assert_invalid(raw, refusal)

    def test_e0_is_validated_like_every_arm(self):
        cases = (
            ({"models": ["flux9"]}, r"arms\.E0\.models: unknown model\(s\) flux9"),
            ({"models": []}, r"arms\.E0\.models: must be a non-empty list"),
            ({"models": ["schnell", "schnell"]}, r"arms\.E0\.models: must not repeat"),
            ({"gpu": "H100"}, r"arms\.E0\.gpu: unknown GPU 'H100'"),
            ({"flashboot": "PRIORITY_FLASHBOOT"}, r"arms\.E0\.flashboot: must be OFF or FLASHBOOT"),
            ({"idle_timeout_s": 0}, r"arms\.E0\.idle_timeout_s: must be between 1 and 3600"),
            ({"idle_timeout_s": 5.5}, r"arms\.E0\.idle_timeout_s: must be an integer"),
            ({"cap_usd": 0}, r"arms\.E0\.cap_usd: must be > 0"),
            ({"cap_usd": 1.01}, r"arms\.E0\.cap_usd: 1\.01 exceeds the code ceiling constants\.ARM_CAPS_USD\['E0'\] = 1 "),
            ({"title": " "}, r"arms\.E0\.title: must be a non-empty string"),
        )
        for changes, pattern in cases:
            with self.subTest(changes=changes):
                self.assert_invalid(raw_plan_with_e0(**changes), pattern)

    def test_settings_are_json_ready_and_carry_hold_s(self):
        plan = self.plan()
        settings = plan.arms["E0"].settings()
        self.assertEqual((settings["hold_s"], settings["warm_per_episode"], settings["noop_jobs"]), (900.0, 0, 0))
        self.assertEqual(json.loads(json.dumps(settings)), settings)
        self.assertIsNone(plan.arms["E2"].settings()["hold_s"])


class PlanFileHygieneTests(unittest.TestCase):
    def test_plan_holds_no_private_identifiers(self):
        text = PLAN_PATH.read_text("utf-8")
        for pattern in (r"sha256:[0-9a-f]{64}", r"docker\.io/", r"workers\.dev", r"@[A-Za-z0-9.-]+\.[a-z]{2,}"):
            self.assertIsNone(re.search(pattern, text), pattern)


class PrivateTests(unittest.TestCase):
    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)

    def assert_invalid(self, mutate, pattern, *, plan=None):
        raw = raw_private()
        mutate(raw)
        with self.assertRaisesRegex(ConfigError, pattern):
            private = config.private_from_dict(raw, today=TODAY)
            if plan is not None:
                config.check_private_against_plan(private, plan)

    def test_template_is_refused_until_init_private_fills_the_salt(self):
        with self.assertRaisesRegex(ConfigError, "init-private"):
            config.load_private(TEMPLATE_PATH, today=TODAY)

    def test_rendered_template_loads_and_matches_the_plan(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "private.toml"
            path.write_text(rendered_template(), encoding="utf-8")
            private = config.load_private(path, self.plan, today=TODAY)
        self.assertFalse(private.tos.recorded)
        self.assertIsNone(private.tos.read_on)
        self.assertEqual(private.salt, TEST_SALT)
        self.assertEqual(sorted(private.images), sorted(FOUR_MODELS))
        self.assertEqual(private.images["schnell"].digest, ZERO_DIGEST)
        self.assertEqual(private.images["schnell"].namespace, "example-namespace")
        self.assertEqual(private.production_ids, frozenset({"prod-endpoint-aaaa", "prod-endpoint-bbbb"}))
        self.assertEqual(private.accounts["acct1"].registry, {"krea": "registry-credential-placeholder"})

    def test_production_ids_merge_every_account(self):
        private = config.private_from_dict(two_account_private(), today=TODAY)
        self.assertEqual(private.production_ids, frozenset({"prod-endpoint-aaaa", "prod-endpoint-bbbb", "prod-endpoint-cccc"}))
        self.assertEqual(private.accounts["acct2"].production_endpoint_ids, ("prod-endpoint-cccc",))

    def test_salt_value_stays_out_of_reprs(self):
        private = config.private_from_dict(raw_private(), today=TODAY)
        self.assertNotIn(TEST_SALT.value, repr(private))
        self.assertNotIn(TEST_SALT.value, repr(private.salt))
        self.assertIn(TEST_SALT.id, repr(private.salt))

    def test_tos_dates(self):
        raw = raw_private()
        raw["tos"]["read_on"] = "2026-12-01"
        self.assertEqual(config.private_from_dict(raw, today=TODAY).tos.read_on, "2026-12-01")
        raw["tos"]["read_on"] = dt.date(2026, 12, 5)  # a TOML date literal
        self.assertTrue(config.private_from_dict(raw, today=TODAY).tos.recorded)
        self.assert_invalid(lambda r: r["tos"].update(read_on="2026-13-01"), "not a real calendar date")
        self.assert_invalid(lambda r: r["tos"].update(read_on="01/12/2026"), "YYYY-MM-DD")
        self.assert_invalid(lambda r: r["tos"].update(read_on="2026-12-06"), "in the future")
        self.assert_invalid(lambda r: r["tos"].update(read_on=dt.datetime(2026, 12, 1, 9, 0)), "YYYY-MM-DD")
        self.assert_invalid(lambda r: r.pop("tos"), r"missing \[tos\]")

    def test_salt_rules(self):
        self.assert_invalid(lambda r: r.pop("salt"), r"missing \[salt\]")
        self.assert_invalid(lambda r: r["salt"].pop("value"), r"salt\.value: is required")
        self.assert_invalid(lambda r: r["salt"].update(value="short"), "at least 16 characters")
        self.assert_invalid(lambda r: r["salt"].update(id="has space"), r"salt\.id: must be 3-64")
        self.assert_invalid(lambda r: r["salt"].update(id=TEST_SALT.value), "must not contain the salt value")
        self.assert_invalid(lambda r: r["salt"].update(value=config.SALT_VALUE_PLACEHOLDER), "template placeholder")

    def test_salt_errors_never_echo_the_value(self):
        raw = raw_private()
        raw["salt"]["value"] = "secret value with spaces in it"
        with self.assertRaises(ConfigError) as cm:
            config.private_from_dict(raw, today=TODAY)
        self.assertNotIn("secret value", str(cm.exception))

    def test_account_rules(self):
        self.assert_invalid(lambda r: r["accounts"]["acct1"].update(production_endpoint_ids=[]), "non-empty list")
        # [AD136] One spelling per protected id: RunPod's, lower case. The message never echoes the id.
        for ids in (["Prod-Endpoint-Aaaa"], ["prod-endpoint-aaaa", "PROD-ENDPOINT-BBBB"]):
            with self.subTest(ids=ids):
                raw = raw_private()
                raw["accounts"]["acct1"]["production_endpoint_ids"] = ids
                with self.assertRaises(ConfigError) as cm:
                    config.private_from_dict(raw, today=TODAY)
                self.assertIn("production_endpoint_ids: must hold lower-case ids only", str(cm.exception))
                self.assertNotIn(ids[-1], str(cm.exception))
        self.assert_invalid(lambda r: r["accounts"]["acct1"].pop("keychain_service"), "keychain_service: is required")
        self.assert_invalid(lambda r: r["accounts"]["acct1"].update(extra="x"), r"unknown key\(s\) extra")
        self.assert_invalid(lambda r: r["accounts"]["acct1"].update(docker_namespace="Bad NS"), "docker_namespace")
        self.assert_invalid(lambda r: r["accounts"]["acct1"].update(registry="abc"), "registry: must be a table")
        self.assert_invalid(lambda r: r.pop("accounts"), r"missing \[accounts\.<name>\]")

    def test_image_ref_format(self):
        good = "registry.example.test:5000/example-ns/example_repo:v3.1.0@sha256:" + "ab" * 32
        raw = raw_private()
        raw["images"]["schnell"]["ref"] = good
        self.assertEqual(config.private_from_dict(raw, today=TODAY).images["schnell"].ref, good)
        bad_refs = [
            "docker.io/example-namespace/example-schnell:v0.0.0",  # no digest
            "docker.io/example-namespace/example-schnell:v0.0.0@sha256:" + "0" * 63,
            "docker.io/example-namespace/example-schnell:v0.0.0@sha256:" + "A" * 64,
            "docker.io/example-namespace/example-schnell@" + ZERO_DIGEST,  # no tag
            "docker.io/example-schnell:v0.0.0@" + ZERO_DIGEST,  # no namespace
            "example-namespace/example-schnell:v0.0.0@" + ZERO_DIGEST,  # no registry
        ]
        for ref in bad_refs:
            with self.subTest(ref=ref):
                self.assert_invalid(lambda r, ref=ref: r["images"]["schnell"].update(ref=ref), "ref: has an invalid format")

    def test_image_account_must_exist(self):
        self.assert_invalid(lambda r: r["images"]["qwen"].update(account="acct9"), r"images\.qwen\.account: names no")

    def test_cross_checks_against_the_plan(self):
        self.assert_invalid(
            lambda r: r["images"].__setitem__("flux9", dict(r["images"]["qwen"])), "the plan has no model 'flux9'", plan=self.plan
        )
        self.assert_invalid(
            lambda r: r["accounts"]["acct1"]["registry"].update(flux9="cred-x"), r"has no model\(s\) flux9", plan=self.plan
        )
        self.assert_invalid(
            lambda r: r["accounts"]["acct1"].update(registry={}), "needs a credential id for 'krea'", plan=self.plan
        )

    def test_missing_private_file_names_init_private(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ConfigError, "uv run python -m s2zbench.driver init-private"):
                config.load_private(Path(d) / "private.toml")

    def test_unknown_tables_are_still_refused(self):
        self.assert_invalid(lambda r: r.update(extras={}), r"unknown table\(s\) extras")
        self.assert_invalid(lambda r: r.update(tool={}), r"unknown table\(s\) tool ")

    def test_a_plan_with_the_hold_form_still_cross_checks(self):
        plan = config.plan_from_dict(raw_plan_with_e0())
        private = config.private_from_dict(raw_private(), today=TODAY)
        config.check_private_against_plan(private, plan)
        self.assert_invalid(
            lambda r: r["accounts"]["acct1"].update(registry={}), "needs a credential id for 'krea'", plan=plan
        )


class CalibrationModelsTests(unittest.TestCase):
    """[AD28] check_private_against_plan: the E0 models' image accounts are distinct, and every
    account that hosts an E1-E4 model has exactly one E0 model."""

    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)

    def private(self, mutate=None):
        raw = two_account_private()
        if mutate is not None:
            mutate(raw)
        return config.private_from_dict(raw, today=TODAY)

    def plan_with_e0(self, models):
        return config.plan_from_dict(raw_plan_with_e0(models=models))

    def assert_refused(self, private, plan, pattern):
        with self.assertRaisesRegex(ConfigError, pattern):
            config.check_private_against_plan(private, plan)

    def test_the_shipped_layout_passes(self):
        # One account runs all four models and E0 lists schnell [AD51, AD77]; acct2 hosts nothing.
        config.check_private_against_plan(self.private(), self.plan)
        self.assertEqual(self.plan.arms["E0"].models, ("schnell",))

    def test_two_accounts_each_with_one_e0_model_pass(self):
        moved = self.private(lambda r: r["images"]["qwen"].update(account="acct2"))
        config.check_private_against_plan(moved, self.plan_with_e0(["schnell", "qwen"]))
        config.check_private_against_plan(moved, self.plan_with_e0(["qwen", "hidream"]))  # any model of each account

    def test_an_account_hosting_e1_to_e4_models_without_an_e0_model_is_refused(self):
        moved = self.private(lambda r: r["images"]["qwen"].update(account="acct2"))
        self.assert_refused(
            moved, self.plan,
            r"private\.toml: account acct2 hosts E1-E4 model\(s\) qwen, but the plan's \[arms\.E0\] lists none of its models",
        )
        both = self.private(lambda r: [r["images"][m].update(account="acct2") for m in ("qwen", "krea")]
                            + [r["accounts"]["acct2"].update(registry={"krea": "registry-credential-placeholder"})])
        self.assert_refused(both, self.plan, r"account acct2 hosts E1-E4 model\(s\) krea, qwen,")

    def test_two_e0_models_on_one_account_are_refused(self):
        self.assert_refused(
            self.private(), self.plan_with_e0(["schnell", "krea"]),
            r"the plan's E0 models 'schnell' and 'krea' both run on account acct1; E0 lists one model per account",
        )

    def test_an_e0_model_without_an_image_is_refused(self):
        no_image = self.private(lambda r: r["images"].pop("hidream"))
        self.assert_refused(no_image, self.plan_with_e0(["hidream"]),
                            r"the plan's E0 model 'hidream' has no \[images\.hidream\], so its account is unknown")

    def test_a_plan_without_e0_is_refused_once_an_account_hosts_a_model(self):
        raw = raw_plan()
        del raw["arms"]["E0"]
        plan = config.plan_from_dict(raw)
        self.assert_refused(self.private(), plan, r"account acct1 hosts E1-E4 model\(s\) hidream, krea, qwen, schnell")
        nothing_hosted = self.private(lambda r: r.update(images={}))
        config.check_private_against_plan(nothing_hosted, plan)  # no account runs a model yet

    def test_an_account_that_hosts_no_model_needs_no_e0_model(self):
        # Only models with a private image place an account; a model without one cannot run.
        partial = self.private(lambda r: [r["images"].pop(m) for m in ("qwen", "hidream", "krea")])
        config.check_private_against_plan(partial, self.plan)

    def test_load_private_applies_the_check(self):
        raw = two_account_private()
        raw["images"]["qwen"]["account"] = "acct2"
        text = toml_text(raw)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "private.toml"
            path.write_text(text, encoding="utf-8")
            config.load_private(path, today=TODAY)  # without the plan, no cross-check
            with self.assertRaisesRegex(ConfigError, r"account acct2 hosts E1-E4 model\(s\) qwen"):
                config.load_private(path, self.plan, today=TODAY)


def toml_text(raw):
    """A minimal TOML writer for the private documents these tests build (tables of tables, strings,
    numbers, string lists and inline string tables), so a file can be loaded through load_private."""
    def value(v):
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, list):
            return "[" + ", ".join(value(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + "}"
        return json.dumps(v)

    lines = []
    for section, table in raw.items():
        nested = all(isinstance(v, dict) for v in table.values()) and section in ("accounts", "images")
        for name, sub in (table.items() if nested else [(None, table)]):
            lines.append(f"[{section}.{name}]" if name else f"[{section}]")
            lines.extend(f"{k} = {value(v)}" for k, v in sub.items())
    return "\n".join(lines) + "\n"


class SimFixtureTests(unittest.TestCase):
    """[AD51, AD75, AD77] tests/fixtures/sim_private.toml: the shipped plan passes against it, every
    model runs on acct1, and acct2 keeps only its synthetic deny-list ids."""

    def setUp(self):
        self.plan = config.load_plan(PLAN_PATH)
        self.private = config.load_private(SIM_PRIVATE_PATH, self.plan, today=TODAY)

    def test_every_model_runs_on_acct1_with_krea_s_registry_there(self):
        self.assertEqual({m: i.account for m, i in self.private.images.items()}, {m: "acct1" for m in FOUR_MODELS})
        self.assertEqual(self.private.accounts["acct1"].registry, {"krea": "sim-registry-cred-krea"})
        self.assertEqual(self.private.accounts["acct2"].registry, {})

    def test_two_accounts_stay_so_the_guard_paths_stay_tested(self):
        # [AD77] The code stays two-account capable: acct2 keeps its synthetic deny-list id.
        self.assertEqual(set(self.private.accounts), {"acct1", "acct2"})
        self.assertEqual(self.private.accounts["acct2"].production_endpoint_ids, ("sim-prod-acct2-aaaa",))
        self.assertEqual(self.private.accounts["acct1"].production_endpoint_ids,
                         ("sim-prod-acct1-aaaa", "sim-prod-acct1-bbbb"))

    def test_both_accounts_can_pass_the_reserve_check(self):
        # [L9, AD14] gates.reserve_problem refuses None, so a simulated preflight needs both values.
        for account in self.private.accounts.values():
            with self.subTest(account=account.label):
                self.assertIsInstance(account.production_reserve_usd, float)
                self.assertIsInstance(account.production_spend_usd_per_h, float)
                self.assertGreaterEqual(account.production_spend_usd_per_h, 0.0)

    def test_every_value_is_an_obvious_placeholder(self):
        for account in self.private.accounts.values():
            self.assertTrue(all(i.startswith("sim-prod-") for i in account.production_endpoint_ids))
            self.assertEqual((account.keychain_service, account.docker_namespace), ("s2zbench-sim", "sim-namespace"))
        for image in self.private.images.values():
            self.assertTrue(image.ref.startswith("registry.sim.invalid/sim-namespace/sim-"))
            self.assertEqual(image.digest, ZERO_DIGEST)
        self.assertTrue(self.private.salt.id.startswith("sim-") and "tests-only" in self.private.salt.value)


class PrivateTemplateTests(unittest.TestCase):
    """config/private.example.toml: the Keychain add command [H1], the money settings left unset so
    preflight refuses until the owner fills them in [L9, AD14], and the optional [tools] [H5]."""

    def setUp(self):
        self.text = TEMPLATE_PATH.read_text("utf-8")

    def test_every_keychain_add_command_denies_other_apps_and_ends_with_w(self):
        # The integrator's doc test (tests/test_keychain_docs.py) holds README.md and keys.py to the
        # same rule; this file is the config group's.
        commands = [ln for ln in self.text.splitlines() if "add-generic-password" in ln]
        self.assertTrue(commands)
        for line in commands:
            with self.subTest(line=line):
                self.assertRegex(line, r'security add-generic-password -s \S+ -a \S+ -T "" -w$')

    def test_the_keychain_advice(self):
        prose = " ".join(ln.lstrip("# ").strip() for ln in self.text.splitlines())
        for phrase in ("click Allow, never Always Allow", "means another process asked for the key",
                       "delete it", "add it again"):
            self.assertIn(phrase, prose)

    def test_the_money_settings_are_documented_but_unset(self):
        account = config.private_from_dict(raw_private(), today=TODAY).accounts["acct1"]
        self.assertIsNone(account.production_reserve_usd)
        self.assertIsNone(account.production_spend_usd_per_h)
        for key in RESERVE_KEYS:
            self.assertRegex(self.text, rf"(?m)^# {key} = <[^>]+>$")

    def test_uncommenting_the_placeholders_unedited_does_not_parse(self):
        for key in RESERVE_KEYS:
            with self.subTest(key=key):
                text = re.sub(rf"(?m)^# ({key} = <)", r"\1", rendered_template())
                with self.assertRaises(tomllib.TOMLDecodeError):
                    tomllib.loads(text)

    def test_the_tools_table_is_an_optional_commented_example(self):
        self.assertEqual(config.private_from_dict(raw_private(), today=TODAY).tools, config.Tools())
        uncommented = re.sub(r"(?m)^# (\[tools\]|python310 = )", r"\1", rendered_template())
        tools = config.private_from_dict(tomllib.loads(uncommented), today=TODAY).tools
        self.assertIsNotNone(tools.python310)
        self.assertTrue(tools.python310.startswith("/"))

    def test_the_template_names_no_real_identifier(self):
        for pattern in (r"sha256:(?!0{64})[0-9a-f]{64}", r"@[A-Za-z0-9.-]+\.[a-z]{2,}", r"/Users/", r"workers\.dev"):
            self.assertIsNone(re.search(pattern, self.text), pattern)


class AccountReserveTests(unittest.TestCase):
    """[L9] production_reserve_usd and [AD14] production_spend_usd_per_h: numbers >= 0, and None when
    absent, so the account still loads and preflight's reserve check (gates.reserve_problem) refuses
    it later."""

    def account(self, **values):
        raw = raw_private()
        table = raw["accounts"]["acct1"]
        for key in RESERVE_KEYS:
            table.pop(key, None)
        table.update(values)
        return config.private_from_dict(raw, today=TODAY).accounts["acct1"]

    def assert_invalid(self, pattern, **values):
        with self.assertRaisesRegex(ConfigError, pattern) as cm:
            self.account(**values)
        return cm.exception

    def test_an_account_without_either_key_loads_with_none(self):
        account = self.account()
        self.assertIsNone(account.production_reserve_usd)
        self.assertIsNone(account.production_spend_usd_per_h)

    def test_each_key_loads_on_its_own(self):
        account = self.account(production_reserve_usd=25)
        self.assertEqual((account.production_reserve_usd, account.production_spend_usd_per_h), (25.0, None))
        account = self.account(production_spend_usd_per_h=0.75)
        self.assertEqual((account.production_reserve_usd, account.production_spend_usd_per_h), (None, 0.75))

    def test_values_are_numbers_at_least_zero(self):
        for key in RESERVE_KEYS:
            for good, expected in ((0, 0.0), (0.0, 0.0), (12, 12.0), (2.5, 2.5)):
                with self.subTest(key=key, value=good):
                    value = getattr(self.account(**{key: good}), key)
                    self.assertEqual(value, expected)
                    self.assertIsInstance(value, float)
            for bad in (-0.01, -5):
                with self.subTest(key=key, value=bad):
                    self.assert_invalid(rf"accounts\.acct1\.{key}: must be >= 0$", **{key: bad})
            for bad in ("5", True, False, [5], math.inf, math.nan):
                with self.subTest(key=key, value=bad):
                    self.assert_invalid(rf"accounts\.acct1\.{key}: must be a number$", **{key: bad})

    def test_errors_never_echo_the_value(self):
        for key in RESERVE_KEYS:
            with self.subTest(key=key):
                error = self.assert_invalid(key, **{key: -987.654})
                self.assertNotIn("987", str(error))

    def test_each_account_keeps_its_own_values(self):
        raw = two_account_private()
        raw["accounts"]["acct1"].update(production_reserve_usd=40, production_spend_usd_per_h=1.5)
        for key in RESERVE_KEYS:
            raw["accounts"]["acct2"].pop(key, None)
        accounts = config.private_from_dict(raw, today=TODAY).accounts
        self.assertEqual(
            (accounts["acct1"].production_reserve_usd, accounts["acct1"].production_spend_usd_per_h), (40.0, 1.5)
        )
        self.assertEqual(
            (accounts["acct2"].production_reserve_usd, accounts["acct2"].production_spend_usd_per_h), (None, None)
        )

    def test_misspelled_keys_are_refused(self):
        for typo in ("production_reserve", "reserve_usd", "production_spend_usd_per_hour"):
            with self.subTest(key=typo):
                self.assert_invalid(rf"accounts\.acct1: unknown key\(s\) {typo} ", **{typo: 1})


class ToolsTests(unittest.TestCase):
    """[H5] The optional [tools] table: python310, the CPython 3.10 interpreter for plan's 3.10 gate.
    Config checks only the form of the path; payload checks the file when plan uses it."""

    def private(self, tools=None):
        raw = raw_private()
        raw.pop("tools", None)
        if tools is not None:
            raw["tools"] = tools
        return config.private_from_dict(raw, today=TODAY)

    def assert_invalid(self, tools, pattern):
        with self.assertRaisesRegex(ConfigError, pattern) as cm:
            self.private(tools)
        return cm.exception

    def test_without_the_table_no_interpreter_is_configured(self):
        private = self.private()
        self.assertEqual(private.tools, config.Tools())
        self.assertIsNone(private.tools.python310)

    def test_an_empty_table_configures_no_interpreter(self):
        self.assertEqual(self.private({}).tools, config.Tools(python310=None))

    def test_an_absolute_path_is_kept(self):
        self.assertEqual(self.private({"python310": PY310_PLACEHOLDER}).tools, config.Tools(python310=PY310_PLACEHOLDER))

    def test_the_path_must_be_absolute(self):
        relative = (
            "python3.10", "bin/python3.10", "./python3.10", "~/.local/share/uv/python/cpython-3.10/bin/python3.10",
            " " + PY310_PLACEHOLDER,
        )
        for bad in relative:
            with self.subTest(path=bad):
                self.assert_invalid({"python310": bad}, r"tools\.python310: must be an absolute path")
        for bad in ("", "   ", 3.10, True, [PY310_PLACEHOLDER], "/opt/example\n/python3.10"):
            with self.subTest(path=bad):
                self.assert_invalid({"python310": bad}, r"tools\.python310: must be a non-empty string")

    def test_errors_never_echo_the_path(self):
        error = self.assert_invalid({"python310": "private-dir-name/python3.10"}, "absolute path")
        self.assertNotIn("private-dir-name", str(error))

    def test_unknown_keys_and_a_non_table_are_refused(self):
        self.assert_invalid({"python311": PY310_PLACEHOLDER}, r"tools: unknown key\(s\) python311 ")
        self.assert_invalid({"python310": PY310_PLACEHOLDER, "git": "/usr/bin/git"}, r"tools: unknown key\(s\) git ")
        self.assert_invalid("python3.10", r"tools: must be a table")
        self.assert_invalid([{"python310": PY310_PLACEHOLDER}], r"tools: must be a table")


# A minimal private file in TOML text with every v0.5 private key, so the keys are also read
# through tomllib, as load_private reads the real file. Every value is a placeholder.
V05_PRIVATE_TOML = f"""
[tos]
read_on = ""

[salt]
id = "salt-test0001"
value = "0123456789abcdef0123456789abcdef"

[accounts.acct1]
keychain_service = "s2zbench-test"
keychain_account = "acct1"
production_endpoint_ids = ["prod-endpoint-aaaa"]
docker_namespace = "example-namespace"
production_reserve_usd = 20.0
production_spend_usd_per_h = 0.5

[accounts.acct2]
keychain_service = "s2zbench-test"
keychain_account = "acct2"
production_endpoint_ids = ["prod-endpoint-cccc"]
docker_namespace = "example-namespace"
production_reserve_usd = 0

[tools]
python310 = "{PY310_PLACEHOLDER}"
"""


class PrivateFileV05Tests(unittest.TestCase):
    def test_a_private_file_with_the_v05_keys_loads(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "private.toml"
            path.write_text(V05_PRIVATE_TOML, encoding="utf-8")
            private = config.load_private(path, today=TODAY)
        acct1, acct2 = private.accounts["acct1"], private.accounts["acct2"]
        self.assertEqual((acct1.production_reserve_usd, acct1.production_spend_usd_per_h), (20.0, 0.5))
        self.assertEqual((acct2.production_reserve_usd, acct2.production_spend_usd_per_h), (0.0, None))
        self.assertEqual(private.tools, config.Tools(python310=PY310_PLACEHOLDER))


class InitPrivateHelperTests(unittest.TestCase):
    def test_new_salt(self):
        a, b = config.new_salt(), config.new_salt()
        self.assertNotEqual(a.value, b.value)
        self.assertEqual(len(a.value), 64)
        self.assertTrue(a.id.startswith("salt-"))
        self.assertNotIn(a.value, repr(a))

    def test_render_fills_both_placeholders(self):
        salt = config.new_salt()
        text = config.render_private_template(TEMPLATE_PATH.read_text("utf-8"), salt)
        self.assertNotIn("init-private\"", text)
        self.assertEqual(config.private_from_dict(tomllib.loads(text), today=TODAY).salt, salt)

    def test_render_refuses_a_template_without_placeholders(self):
        with self.assertRaisesRegex(ConfigError, "exactly once"):
            config.render_private_template('[salt]\nid = "x"\n', TEST_SALT)


if __name__ == "__main__":
    unittest.main()

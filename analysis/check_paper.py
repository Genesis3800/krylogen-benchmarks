"""Check that the paper, its supplement and the README state the numbers that the data give.

Each check takes a number from results/, writes it as the text should, and looks for those words in
the LaTeX source, exactly as often as stated. It covers the results in the text, the captions, the
tables and the descriptions of the figures. Settings, results quoted from others, and the drawn
figures are not checked.
Run:  uv run --project harness python analysis/check_paper.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import check_supplement
from check_supplement import plain
from paper_assets import start_up_parts
from study import MODELS, ROOT

# US dollars per second in Runpod's documentation, read in December 2026
DOCUMENTED_PRICE_PER_S = {"A40": 0.00034, "L40S": 0.00053}


def between(values, digits: int = 0) -> str:
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


def rounded_up(value: float, digits: int) -> str:
    return f"{math.ceil(value * 10 ** digits) / 10 ** digits:.{digits}f}"


# Each function returns (words that the paper must contain, how often, what they state).


def flashboot(numbers: dict, exploratory: dict) -> list[tuple]:
    shares = {(row["arm"], int(row["gap_s"]) // 60): row["shares"]["RESUMED"]
              for row in numbers["regimes"]["pooled"]}
    on_1, on_10, on_60, off_1 = (
        f"{shares[key]['k']} of {shares[key]['n']}"
        for key in (("E3", 1), ("E3", 10), ("E3", 60), ("E2", 1))
    )
    waits = exploratory["waits"]
    hosts = exploratory["hosts"]
    shared = hosts["resumed_after_1_min_on_these"]
    wait = waits["median_by_group_and_idle_time_s"]
    two, ten, sixty, off = (wait[key] for key in ("E3 1 min", "E3 10 min", "E3 60 min", "E2 1 min"))
    return [
        (f"{on_1} starts", 3, "resumed after 1 minute: abstract, results, Figure 3"),
        (off_1, 3, "resumed with FlashBoot off: abstract, results, Figure 3"),
        (on_10, 2, "resumed after 10 minutes: results, Figure 3"),
        (on_60, 3, "resumed after an hour: abstract, results, Figure 3"),
        (f"until work began was {two:.0f} s instead of {off:.0f} s", 1, "median waits, abstract"),
        (f"{two:.1f} s with FlashBoot on and {off:.0f} s with it off; after an hour with FlashBoot on, it was "
         f"{sixty:.0f} s", 1, "median waits, results"),
        (f"The median waits were {two:.0f}, {ten:.0f}, {sixty:.0f} and {off:.0f} seconds", 1, "Figure 3"),
        (f"between {waits['resumed_range_s'][0]:.1f} and {waits['resumed_range_s'][1]:.1f} s", 1,
         "waits of resumed starts"),
        (f"at least {int(waits['fresh_range_s'][0])} s, and the slowest waited "
         f"{waits['fresh_range_s'][1]:.0f} s, about "
         f"{exploratory['registered_analysis_details']['downloads_s'][0]:.0f} s of it while Runpod downloaded", 1,
         "waits of fresh starts"),
        (f"rests on {between([share['n'] for share in shares.values()])} starts", 1, "starts per idle time"),
        ("with it off (p < 0.001)", 1, "FlashBoot test"),
        (f"its result, p = {numbers['C2']['permutation']['p_value']}, is the lowest possible", 1, "permutation test"),
        (f"waited about {waits['resumed_median_s']:.0f} s, while a fresh start waited about "
         f"{5 * round(waits['fresh_median_s'] / 5)} s", 1, "waits, conclusion (to the nearest 5 s)"),
        (f"ran on only {'three' if hosts['by_group']['e3'] == 3 else '?'} hosts", 1, "hosts with FlashBoot on"),
        (f"{shared['e3'][0]} of {shared['e3'][1]} starts resumed after one idle minute with it on, and {shared['e2'][0]} of "
         f"{shared['e2'][1]} with it off", 1, "the hosts in both groups"),
    ]


def conduct(numbers: dict, exploratory: dict) -> list[tuple]:
    runs, waits = exploratory["conduct"], exploratory["waits"]
    groups = {name: " & ".join(map(str, counts)) for name, counts in runs["bursts_and_jobs_by_group"].items()}
    fresh = waits["fresh_starts"] - waits["fresh_starts_with_download"]
    prices = runs["price_per_hour_usd"]
    spent = exploratory["spending_usd"]
    bills = numbers["bill_components"]["per_run"]
    gpu_share = sum(row["total_usd"] for row in bills) / sum(row["gpu_usd"] for row in bills)
    return [
        (f"{runs['jobs']} images, four models", 1, "images, abstract"),
        (f"All {runs['jobs']} jobs finished at the first attempt, within "
         f"{math.ceil(runs['hours_from_first_to_last'])} hours", 1, "jobs"),
        (f"E2 & A40 & off & 1 min & {groups['e2']} ", 1, "Table 1, E2"),
        (f"E3 & A40 & on & 1, 10 and 60 min, mixed & {groups['e3']} ", 1, "Table 1, E3"),
        (f"E4 & L40S & off & 1 min & {groups['e4']} ", 1, "Table 1, E4"),
        (f"({runs['jobs']} jobs)", 1, "Figure 2"),
        (rf"\textbf{{Warm}}\\{waits['warm_jobs']}}}", 1, "Figure 2, warm"),
        (rf"\textbf{{Resumed}}\\{waits['resumed_starts']}}}", 1, "Figure 2, resumed"),
        (rf"\textbf{{Fresh}}\\{fresh}}}", 1, "Figure 2, fresh"),
        (rf"\textbf{{Fresh, with download}}\\{waits['fresh_starts_with_download']}}}", 1, "Figure 2, download"),
        (f"Decision tree for the {runs['jobs']} jobs", 1, "description of Figure 2"),
        (f"the job is warm: {waits['warm_jobs']} jobs", 1, "description of Figure 2, warm"),
        (f"the job is resumed: {waits['resumed_starts']}.", 1, "description of Figure 2, resumed"),
        (f"the start is fresh: {fresh}.", 1, "description of Figure 2, fresh"),
        (f"a fresh start with a download: {waits['fresh_starts_with_download']}.", 1,
         "description of Figure 2, download"),
        (f"${prices['A40']:.2f} per hour for the A40 and ${prices['L40S']:.2f} for the L40S", 1, "prices"),
        (f"at {prices['L40S'] / prices['A40']:.2f} times the price", 1, "price ratio"),
        ("settings guide are {:.1f}% (A40) and {:.2f}% (L40S) higher".format(
            *(100 * (DOCUMENTED_PRICE_PER_S[gpu] * 3600 / prices[gpu] - 1) for gpu in ("A40", "L40S"))), 1,
         "documented prices"),
        (f"The 12 endpoints cost ${spent['main runs']:.2f} including disk space, and the whole study "
         f"${spent['main runs'] + spent['pilot runs']:.2f}", 1, "cost of the study"),
        (f"Disk space added {100 * (gpu_share - 1):.1f}%", 1, "disk"),
    ]


def start_up(numbers: dict, exploratory: dict) -> list[tuple]:
    parts = start_up_parts(numbers)
    total = {key: sum(part.values()) for key, part in parts.items()}
    loads = [part["Model load"] for part in parts.values()]
    delays = exploratory["launch_delays"]
    low, high = delays["range_s"]
    memory = exploratory["weights_in_memory"]
    figure = exploratory["figure_1"]
    fresh, resumed = figure["fresh"], figure["resumed"]
    billed_fresh = sum(fresh.values()) - fresh["queue"] + 5
    billed_resumed = resumed["wake"] + resumed["image"] + 5
    scans = [part["median_s"] for row in numbers["startup"] for part in row["components"]
             if part["name"] == "residency_scan_s"]
    return [
        (f"({figure['fresh_starts']} fresh and {figure['resumed_starts']} resumed starts)", 1, "Figure 1"),
        (f"Fresh start: {fresh['queue']:.0f} second in the queue, not billed; then {fresh['launch']:.0f} "
         f"seconds until the program starts, {fresh['libraries']:.0f} for basic libraries, {fresh['model']:.0f} "
         f"to load the model, {fresh['filter_and_pickup']:.0f} to load the safety filter, "
         f"{fresh['image']:.0f} to make the image and 5 idle, all billed, about {billed_fresh:.0f} seconds", 1,
         "description of Figure 1, fresh"),
        (f"Resumed start: {resumed['queue']:.1f} seconds in the queue, not billed; then under "
         f"{math.ceil(resumed['wake'])} second to wake, {resumed['image']:.0f} to make the image and 5 idle, "
         f"all billed, about {billed_resumed:.0f} seconds", 1, "description of Figure 1, resumed"),
        (f"a median of {between(loads)} s", 1, "time to load the model"),
        (f"{between(loads)} seconds. Totals: FLUX {total[('schnell', 'A40')]:.0f} seconds on both GPUs, Krea "
         f"{total[('krea', 'A40')]:.0f} on the A40 and {total[('krea', 'L40S')]:.0f} on the L40S, HiDream "
         f"{total[('hidream', 'A40')]:.0f} and {total[('hidream', 'L40S')]:.0f}, Qwen "
         f"{total[('qwen', 'A40')]:.0f} and {total[('qwen', 'L40S')]:.0f}.", 1, "description of Figure 4"),
        (f"a median over {between([row['n_starts'] for row in numbers['startup']])} starts", 1, "Figure 4"),
        (f"check of the host's main memory (median up to {max(scans):.1f} s)", 1, "memory check, Figure 4"),
        ("took {} s on the A40 and {} s on the L40S".format(
            *(between([t for (_, gpu), t in total.items() if gpu == wanted]) for wanted in ("A40", "L40S"))), 1,
         "time of a typical start"),
        (f"In {memory['starts_with_90_pct_in_memory']} of {delays['fresh_starts']} fresh starts, the host already held", 1,
         "starts with the weights in memory"),
        (f"The other {memory['other_starts_by_gpu']['A40']}, all on the A40, took "
         f"{between(memory['extra_load_time_a40_s'].values(), 1)} s longer", 1, "extra load time"),
        (f"In full cold starts, the real delay ran from {low:.1f} to {high:.0f} s", 1, "launch delay, abstract"),
        (f"treated the launch delay of fresh starts, {low:.1f} to {high:.0f} s, as fixed", 1,
         "launch delay, conclusion"),
        (f"Its median was {delays['median_s']:.1f} s, but it ran from {low:.1f} to {high:.0f} s and passed 8 s "
         f"in {delays['above_8_s']} of {delays['fresh_starts']} fresh starts", 1, "launch delay, results"),
    ]


def bills(numbers: dict, exploratory: dict) -> list[tuple]:
    rule = exploratory["billing_rule"]
    registered = exploratory["registered_formulas"]["registered formula"]
    second = exploratory["registered_formulas"]["second formula"]
    missed = exploratory["why_bills_missed"]
    corrected = missed["with_true_delays"]
    delays = sorted(missed["largest_miss"]["two_longest_delays_s"])
    pilots = exploratory["pilot_runs"]
    stopped = exploratory["stopped_time_with_flashboot"]
    own = exploratory["own_records"]
    misses = {run_id: registered["miss_pct"][run_id] for run_id, error in registered["miss_s"].items()
              if abs(error) > rule["endpoints"][run_id]["allowed_s"]}

    def in_words(run: str) -> str:
        value = next(miss for run_id, miss in misses.items() if run_id.startswith(run))
        return f"{'plus' if value > 0 else 'minus'} {abs(value):.1f} per cent"

    return [
        (f"to within about 1%, and managed {registered['matched']}.", 1, "registered formula, abstract"),
        (f"{registered['matched']} of 12 bills", 1, "registered formula, results"),
        (f"from {min(misses.values()):.1f}% to +{max(misses.values()):.1f}%", 1, "registered formula's misses"),
        (f"FLUX on the A40 without FlashBoot, {in_words('e2-schnell')}; and on the L40S FLUX, "
         f"{in_words('e4-schnell')}, HiDream, {in_words('e4-hidream')}, and Qwen, {in_words('e4-qwen')}", 1,
         "description of Figure 5"),
        (f"came within {rounded_up(100 * abs(numbers['C1']['price_scale']['scale'] - 1), 2)}%", 1,
         "all bills together"),
        (f"The formula allowed about {sum(missed['constants_s']) / len(missed['constants_s']):.0f} s", 1,
         "fitted constants"),
        (f"it was {delays[0]:.0f} and {delays[1]:.0f} s in two of the ten starts", 1,
         "longest delays on the endpoint with the largest miss"),
        ("on the other three, it averaged {:.0f}, {:.0f} and {:.0f} s".format(*sorted(
            missed["mean_delay_s"][run_id] for run_id in misses if run_id != missed["largest_miss"]["run_id"])), 1,
         "mean delays on the other three"),
        (f"the formula matches {corrected['matched']} bills, and its largest error falls to "
         f"{corrected['largest_error_pct']:.1f}%", 1, "registered formula with the true delays"),
        (f"before the pick-up, and estimated the other "
         f"{exploratory['from_second_formula_to_rule']['starts_without_a_time_before_pickup']['all']}. "
         f"It also matched {second['matched']} bills", 1, "second formula"),
        ("each endpoint had {} to {} of them".format(*rule["worker_runs_per_endpoint"]), 1, "worker runs"),
        (f"Runpod's list eventually showed for all {rule['worker_runs']} runs", 1, "worker starts seen"),
        (f"to within {rounded_up(rule['largest_error_pct'], 1)}%", 3, "the rule: abstract, results, conclusion"),
        (f"both pilot bills to within 3 s ({max(abs(p['rule_against_bill_pct']) for p in pilots.values()):.1f}%)", 1,
         "pilot bills"),
        (f"a pilot bill read after {pilots['schnell']['first_reading_min_after_deletion']:.0f} minutes", 1,
         "early reading"),
        (f"{stopped['hours']:.1f} hours, worth ${stopped['usd_at_the_gpu_price']:.0f} at the A40's price, on four "
         f"endpoints whose bills came to ${stopped['usd_charged_for_the_group']:.2f}", 1, "stopped time"),
        (f"if the count starts 1 to 2 s after the request instead, {own['request plus 1.5 s']['matched']} of 12 bills "
         "still match", 1, "the customer's own clock"),
    ]


def costs(numbers: dict, exploratory: dict) -> list[tuple]:
    table = exploratory["cost_per_image_usd"]
    compared = exploratory["l40s_against_a40_pct"]
    single = {model: row["fresh_1"] for model, row in compared.items()}
    times = [100 + row["warm_time_s"] for row in compared.values()]
    savings = [-row["warm"] for row in compared.values()]
    paced = {model: row["warm_with_pause"] for model, row in compared.items()}
    others = [-paced[model] for model in MODELS if model != "schnell"]
    low, high = compared["qwen"]["fresh_1_interval"]
    warm, resumed, fresh = ([row["n"][kind] for row in table.values() if row["n"][kind]]
                            for kind in ("warm", "resumed", "fresh"))
    staying_on = exploratory["stopping_or_staying_on"]
    before = staying_on["after_1_min_without_flashboot"]["billed_before_first_image_s"]

    def over_warm(model: str, column: str) -> str:
        return f"{table[f'{model} A40'][column] / table[f'{model} A40']['warm']:.1f}"

    return [
        (f"Medians over {between(warm)} warm images, {between(resumed)} resumed starts and {between(fresh)} "
         "fresh starts", 1, "Table 2"),
        (f"{min(times):.0f}% to {max(times):.0f}% of the A40's time", 1, "time of a warm image"),
        (f"the work on it cost {min(savings):.0f}% to {max(savings):.0f}% less", 1, "warm image, results"),
        (f"up to {max(savings):.0f}% cheaper", 1, "warm image, abstract"),
        (f"here a median of {exploratory['pauses']['median_s']:.1f} s", 1, "pauses between requests"),
        (f"each further FLUX image in a burst cost {paced['schnell']:.0f}% more on the L40S; the other three models stayed "
         f"{min(others):.0f}% to {max(others):.0f}% cheaper", 1, "warm images with the pauses"),
        (f"up to {max(single.values()):.0f}% more", 1, "single image, abstract"),
        (f"{single['schnell']:.0f}% more for FLUX, {single['krea']:.0f}% more for Krea and "
         f"{single['hidream']:.0f}% more for HiDream", 1, "single image, by model"),
        (f"the {single['qwen']:.0f}% difference lies within its uncertainty (95% bootstrap interval, "
         f"{low:.0f}% to +{high:.0f}%)", 1, "single image, Qwen"),
        (f"cost about 4.5 times as much as a warm one, and a single Qwen image {over_warm('qwen', 'fresh_1')} "
         "times", 1, "fresh start against a warm image"),
        (f"the factors are {over_warm('schnell', 'resumed_1')} and {over_warm('qwen', 'resumed_1')}", 1,
         "resumed start against a warm image"),
        (f"billed for {between(before.values())} s before its first image (medians), "
         f"against {staying_on['staying_on_for_one_minute_adds_s']:.0f} s for staying on", 1,
         "stopping or staying on"),
    ]


def readme(numbers: dict, exploratory: dict) -> list[tuple]:
    """The same for README.md."""
    shares = {(row["arm"], int(row["gap_s"]) // 60): row["shares"]["RESUMED"]
              for row in numbers["regimes"]["pooled"]}
    on, hour, off = (f"{shares[key]['k']} of {shares[key]['n']}" for key in (("E3", 1), ("E3", 60), ("E2", 1)))
    wait = exploratory["waits"]["median_by_group_and_idle_time_s"]
    compared = exploratory["l40s_against_a40_pct"].values()
    savings = [-row["warm"] for row in compared]
    return [
        (f"{exploratory['conduct']['jobs']} images", 1, "images"),
        (f"{on} starts resumed a stopped worker, against {off} without FlashBoot", 1, "FlashBoot test"),
        (f"The median wait until work began was {wait['E3 1 min']:.0f} s instead of {wait['E2 1 min']:.0f} s", 1,
         "median waits"),
        (f"only {hour} resumed", 1, "resumed after an hour"),
        (f"{exploratory['registered_formulas']['registered formula']['matched']} of 12 endpoints", 1, "billing test"),
        (f"all 12 to within {rounded_up(exploratory['billing_rule']['largest_error_pct'], 1)}%", 1, "the rule"),
        (f"up to {max(savings):.0f}% cheaper", 1, "saving on a warm image"),
        (f"up to {max(row['fresh_1'] for row in compared):.0f}% more", 1, "single image"),
        (f"This one cost ${sum(exploratory['spending_usd'].values()):.2f}", 1, "cost of the study"),
    ]


def facts(numbers: dict, exploratory: dict) -> list[tuple]:
    """Statements that round or bound a number: (is it true, what it states)."""
    rule, runs = exploratory["billing_rule"], exploratory["conduct"]
    agreement = exploratory["agreement_with_registered_analysis"]
    flux = exploratory["cost_per_image_usd"]["schnell A40"]
    closed = sorted(runs["endpoint_set_to_zero_workers_s_after_last_job"].values())
    own, compared = exploratory["own_records"], exploratory["l40s_against_a40_pct"]
    rest = exploratory["why_bills_missed"]["with_true_delays"]["still_too_high_by_s"]
    by_start = {(row["model"], row["gpu"]): row["median_usd_per_image"]
                for row in numbers["cost_per_image"]["by_burst"]["rows"]
                if (row["start_def"], row["regime"], row["burst"]) == ("b", "COLD_CACHED", 1)}
    registered = [by_start[(m, "L40S")] / by_start[(m, "A40")] - 1 for m in MODELS]
    parts = start_up_parts(numbers)
    load_shares = [part["Model load"] / sum(part.values()) for part in parts.values()]
    flux_totals = {round(sum(parts[("schnell", gpu)].values())) for gpu in ("A40", "L40S")}
    return [
        (rule["matched"] == 12, "the rule matches all 12 bills"),
        (rule["whole_second_bills"] == 0, "no bill is a whole number of seconds"),
        (exploratory["flashboot_test"]["p_value"] < 0.001, "FlashBoot test: p < 0.001"),
        (runs["jobs_completed"] == runs["jobs"], "every job completed"),
        (runs["polls_answered"] == runs["polls"], "every poll was answered"),
        (runs["most_workers_listed_at_once"] == 3, "up to three workers were listed at once"),
        (runs["workers_serving_per_run"] == [1, 3], "one to three workers served a run"),
        (numbers["labels"]["total"]["modifiers"]["CAPACITY_WAIT"] == 0, "no start counts as a capacity wait"),
        (runs["largest_idle_time_error_s"] <= 0.8, "idle times lie within 0.8 s of their targets"),
        (closed[-2] < 5 < closed[-1], "11 of 12 endpoints were closed within the last idle timeout"),
        (exploratory["billed_milliseconds"]["largest_deviation_usd"] < 1e-8, "amount = milliseconds x price"),
        (4.5 <= flux["fresh_1"] / flux["warm"] < 4.6, "FLUX: about 4.5 times a warm image"),
        (0.49 <= min(load_shares) and max(load_shares) <= 0.75, "model load: half to three quarters"),
        (len(flux_totals) == 1, "FLUX: the same total on both GPU types"),
        (max(abs(row["fresh_1"] - row["fresh_1_after_1_min"])
             for row in exploratory["l40s_against_a40_pct"].values()) < 2,
         "single images after one idle minute with FlashBoot off: less than two points"),
        (exploratory["bill_readings"]["changed"] == 0 and exploratory["bill_readings"]["first_h"][0] >= 2,
         "no bill changed after its first reading, two hours after the endpoint was deleted"),
        (all(own[f"request plus {s} s"]["matched"] == 10
             and [run_id[:7] for run_id in own[f"request plus {s} s"]["missed"]] == ["e2-schn", "e4-qwen"]
             for s in ("1", "1.5", "2")), "own clock: 10 of 12, missing the two endpoints with a download"),
        (all(compared[m]["fresh_4_interval"][0] > 0 for m in ("schnell", "krea"))
         and all(compared[m]["fresh_4_interval"][1] < 0 for m in ("hidream", "qwen")),
         "four images per start: the L40S is cheaper for the two slow models only"),
        (min(registered) > 0, "registered formula: no single image is cheaper on the L40S"),
        (rest["rounding"] + rest["reported execution times"] > rest["in all"] > 0,
         "with the true delays, what remains comes mainly from rounding and execution times"),
        (set(agreement.values()) == {129, 12}, "both analyses see the same worker runs and bills"),
    ]


def check(root: Path = ROOT) -> list[str]:
    """Every mismatch, in words. An empty list means that text and data agree."""
    numbers = json.loads((root / "results" / "numbers.json").read_text())
    exploratory = json.loads((root / "results" / "exploratory.json").read_text())
    problems = [f"not true: {what}" for true, what in facts(numbers, exploratory) if not true]
    for file, text, groups in (
        ("main.tex", plain((root / "paper" / "main.tex").read_text()), (flashboot, conduct, start_up, bills, costs)),
        ("README.md", (root / "README.md").read_text(), (readme,)),
    ):
        for words, times, what in (row for group in groups for row in group(numbers, exploratory)):
            if text.count(words) != times:
                problems.append(f"{file} has {words!r} {text.count(words)} times, not {times} ({what})")
    supplement = (root / "paper" / "supplement.tex").read_text()
    return problems + check_supplement.problems(supplement, numbers, exploratory)


def main() -> int:
    problems = check()
    for problem in problems:
        print(problem)
    print("Text and data agree." if not problems else f"{len(problems)} problem(s).")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())

"""Check the supplement against results/: every cell of its tables, and the results in its sentences.

check_paper.py runs this together with the checks of the paper itself.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from study import MODELS, SHORT_NAMES

FULL_NAMES = {"schnell": "FLUX.1 [schnell]", "krea": "Krea 2 Turbo", "hidream": "HiDream-O1-Image",
              "qwen": "Qwen-Image-2512"}
PLACES = {"CA-MTL-1": "Montreal", "EU-SE-1": "Sweden", "US-MO-1": "Missouri"}


def plain(latex: str) -> str:
    """LaTeX source with ordinary spaces, per cent signs and dollars, and without maths markup."""
    for old, new in (("~", " "), (r"\%", "%"), (r"\$", "USD "), ("$", ""), ("USD ", "$"), ("^{*}", "*"), (r"^{\dagger}", "†")):
        latex = latex.replace(old, new)
    return " ".join(latex.split())


def span(value: float, limits: list[float], digits: int) -> str:
    """A value with its interval, as in '9.27 (9.23 to 9.37)'."""
    return f"{value:.{digits}f} ({limits[0]:.{digits}f} to {limits[1]:.{digits}f})"


# ---------------------------------------------------------------------------------------------
# Tables: each function returns the rows as the supplement prints them


def on_or_off(flashboot: str) -> str:
    return "on" if flashboot == "FLASHBOOT" else "off"


def main_runs(numbers: dict, exploratory: dict) -> list[list[str]]:
    bills = {row["run_id"]: row for row in numbers["bill_components"]["per_run"]}
    rows = []
    for run in sorted(numbers["inputs"]["runs"], key=lambda run: run["start_wall"]):
        centres = exploratory["conduct"]["data_centres"][run["run_id"]]
        mark = "†" if run["run_id"] in exploratory["conduct"]["jobs_without_a_data_centre"] else ""
        started = datetime.fromtimestamp(run["start_wall"], timezone.utc)
        bill = bills[run["run_id"]]
        rows.append([
            run["arm"], FULL_NAMES[run["model"]], run["gpu"], on_or_off(run["flashboot"]),
            ", ".join(PLACES[centre] for centre in centres) + mark, started.strftime("%d Dec %H:%M"),
            str(run["n_jobs"]), f"{bill['gpu_usd']:.4f}", f"{bill['total_usd']:.4f}",
        ])
    return rows


def billing_test(numbers: dict, exploratory: dict) -> list[list[str]]:
    rule = exploratory["billing_rule"]["endpoints"]
    registered = exploratory["registered_formulas"]["registered formula"]
    second = exploratory["registered_formulas"]["second formula"]
    rows = []
    for run_id in sorted(rule, key=lambda run_id: (run_id[:2], MODELS.index(run_id.split("-")[1]))):
        allowed = rule[run_id]["allowed_s"]

        def miss(seconds: float, per_cent: float) -> list[str]:
            return [f"{seconds:+.1f}" + ("*" if abs(seconds) > allowed else ""), f"{per_cent:+.2f}"]

        rows.append([
            run_id[:2].upper(), FULL_NAMES[run_id.split("-")[1]],
            f"{rule[run_id]['billed_s']:.1f}", f"{allowed:.1f}",
            *miss(registered["miss_s"][run_id], registered["miss_pct"][run_id]),
            *miss(second["miss_s"][run_id], second["miss_pct"][run_id]),
            *miss(rule[run_id]["miss_s"], rule[run_id]["miss_pct"]),
        ])
    return rows


def flashboot_test(numbers: dict, exploratory: dict) -> list[list[str]]:
    waits = exploratory["waits"]["median_by_group_and_idle_time_s"]
    rows = []
    for row in numbers["regimes"]["pooled"]:
        share, minutes = row["shares"]["RESUMED"], int(row["gap_s"]) // 60
        low, high = (100 * limit for limit in share["ci"])
        rows.append([
            row["arm"], row["gpu"], on_or_off(row["flashboot"]), str(minutes), str(share["n"]),
            str(share["k"]), f"{100 * share['share']:.0f}% ({low:.1f} to {high:.1f}%)",
            f"{waits[f'{row['arm']} {minutes} min']:.1f}",
        ])
    return rows


def start_up(numbers: dict, exploratory: dict) -> list[list[str]]:
    rows = []
    for row in sorted(numbers["startup"], key=lambda row: (MODELS.index(row["model"]), row["gpu"])):
        parts = {part["name"]: part for part in row["components"]}

        def medians(*names: str) -> list[str]:
            return [f"{parts[name]['median_s']:.1f}" for name in names]

        load = parts["model_load_s"]
        rows.append([
            FULL_NAMES[row["model"]], row["gpu"], str(row["n_starts"]),
            *medians("platform_start_s", "import_runpod_s", "import_torch_s", "cuda_init_s"),
            span(load["median_s"], load["cluster_ci_s"], 1),
            *medians("classifier_load_s", "ready_to_pickup_s"),
        ])
    return rows


def warm_images(numbers: dict, exploratory: dict) -> list[list[str]]:
    warm = {(row["model"], row["gpu"]): row for row in numbers["warm"]}
    rows = []
    for row in sorted(numbers["price_performance"]["models"], key=lambda row: MODELS.index(row["model"])):
        a40, l40s = warm[(row["model"], "A40")], warm[(row["model"], "L40S")]
        rows.append([
            FULL_NAMES[row["model"]], span(a40["median_s"], a40["iqr_s"], 2), str(a40["n"]),
            span(l40s["median_s"], l40s["iqr_s"], 2), str(l40s["n"]),
            span(row["time_ratio_alt_over_base"], row["time_ratio_ci"], 3),
            f"{row['cost_ratio_alt_over_base']:.3f}",
        ])
    return rows


def cost_per_image(numbers: dict, exploratory: dict) -> list[list[str]]:
    registered = {(row["start_def"], row["model"], row["gpu"], row["regime"], row["burst"]): row
                  for row in numbers["cost_per_image"]["by_burst"]["rows"]}
    rule = exploratory["cost_per_image_usd"]
    rows = []
    for model in MODELS:
        for gpu, start, label in (("A40", "resumed", "RESUMED"), ("A40", "fresh", "COLD_CACHED"),
                                  ("L40S", "fresh", "COLD_CACHED")):
            def cents(definition: str, images: int) -> str:
                return f"{100 * registered[(definition, model, gpu, label, images)]['median_usd_per_image']:.2f}"

            rows.append([
                FULL_NAMES[model] if start == "resumed" else "", gpu, start,
                str(registered[("a", model, gpu, label, 1)]["n_sessions"]),
                *(cents("a", images) for images in (1, 2, 3, 4)),
                *(cents("b", images) for images in (1, 4)),
                *(f"{100 * rule[f'{model} {gpu}'][f'{start}_{images}']:.2f}" for images in (1, 4)),
            ])
    return rows


TABLES = {  # the first words of each caption
    "The 12 main runs and their bills": main_runs,
    "Bill minus prediction for each endpoint": billing_test,
    "Starts by idle time": flashboot_test,
    "Median seconds of the main parts of a fresh start": start_up,
    "Time inside the program for a warm image": warm_images,
    "Median cost per image in US cents": cost_per_image,
}


def printed_rows(latex: str, caption: str) -> list[list[str]]:
    """The cells of one table, without its header."""
    start = latex.index(r"\midrule", latex.index(caption)) + len(r"\midrule")
    body = latex[start:latex.index(r"\bottomrule", start)].replace(r"\addlinespace", "")
    rows = [[cell.strip() for cell in plain(row).split("&")] for row in body.split(r"\\")]
    return [row for row in rows if len(row) > 1 and row[0] != "Group"]


def table_problems(latex: str, numbers: dict, exploratory: dict) -> list[str]:
    problems = []
    for caption, build in TABLES.items():
        printed, expected = printed_rows(latex, caption), build(numbers, exploratory)
        if len(printed) != len(expected):
            problems.append(f"table {caption!r} has {len(printed)} rows instead of {len(expected)}")
        problems += [f"table {caption!r}: {' | '.join(row)} instead of {' | '.join(right)}"
                     for row, right in zip(printed, expected) if row != right]
    return problems


# ---------------------------------------------------------------------------------------------
# Sentences: (words that the supplement must contain, how often, what they state)


def runs_and_pilot(numbers: dict, exploratory: dict) -> list[tuple]:
    conduct = exploratory["conduct"]
    first, second = exploratory["pilot_runs"]["schnell"], exploratory["pilot_runs"]["krea"]
    least, most = conduct["workers_listed_per_run"]
    stop, hosts = exploratory["signs_of_a_stop"], exploratory["hosts"]
    own, uptimes = exploratory["own_records"], exploratory["old_uptimes"]
    clock = exploratory["clock_check_s"]
    late = [f"{seconds:.0f}" for seconds in own["the_others_s"]]
    (unplaced,) = conduct["jobs_without_a_data_centre"].values()
    return [
        (f"In each of the {stop['resumed_starts']} cases, at least {stop['fewest_such_polls']} polls", 1,
         "signs of a stop"),
        (f"The totals add up to ${exploratory['spending_usd']['main runs']:.2f}", 1, "main runs"),
        (f"which served {unplaced} of the 40 jobs", 1, "jobs without a data centre"),
        (f"All {conduct['polls']:,} worker polls succeeded", 1, "worker polls"),
        ("up to three at a time", 1, "workers listed at once"),
        (f"{least} to {most} different ones over a run, of which one to three served jobs", 1, "workers"),
        (f"In {own['worker_started_within_3_s']} of the {exploratory['billing_rule']['worker_runs']} worker runs, "
         f"the reported worker start came {own['range_of_these_s'][0]:.1f} to {own['range_of_these_s'][1]:.1f} s "
         f"after the request. In the other four it took {', '.join(late[:3])} and {late[3]} s", 1,
         "from the request to the worker start"),
        (f"the runs used {hosts['all']} hosts: {hosts['by_group']['e2']} in E2, {hosts['by_group']['e3']} in E3 and "
         f"{hosts['by_group']['e4']} in E4, with {hosts['in_both_a40_groups']} of them in both A40 groups", 1, "hosts"),
        (f"Over all {conduct['jobs']} jobs, the pick-up on the program's clock came {clock[0]:.2f} to {clock[2]:.2f} s "
         f"(median {clock[1]:.2f} s) after", 1, "clocks"),
        (f"{uptimes['older']} of {uptimes['rows']:,} uptimes were older, {uptimes['older_during_a_job']} of them "
         "during a job", 1, "uptimes older than 45 s"),
        ("Every idle time was within 0.8 s of its target", 1, "idle times"),
        (f"the same formula matches only {exploratory['from_reported_wait']['matched']} and is too high for all "
         f"{exploratory['from_reported_wait']['too_high']}", 1, "the formula with the reported wait"),
        (f"stopped after {first['jobs']} of 10 jobs", 1, "first pilot run"),
        (f"The bill was ${first['billed_usd']:.4f}. A read {first['first_reading_min_after_deletion']:.0f} "
         f"minutes after the endpoint was deleted showed only part of the GPU time "
         f"({first['first_reading_s']:.2f} of {first['billed_s']:.2f} s)", 1, "first pilot bill"),
        (f"completed all {second['jobs']} jobs", 1, "second pilot run"),
        (f"The bill was ${second['billed_usd']:.4f}", 1, "second pilot bill"),
        (f"({abs(first['rule_against_bill_pct']):.1f}% of the first bill and "
         f"{abs(second['rule_against_bill_pct']):.1f}% of the second)", 1, "pilot bills and the rule"),
        (f"set to zero workers {second['set_to_zero_workers_s_after_last_job']:.1f} s after its last job", 1,
         "end of the second pilot run"),
    ]


def billing_sentences(numbers: dict, exploratory: dict) -> list[tuple]:
    details = exploratory["registered_analysis_details"]
    constants = exploratory["why_bills_missed"]["constants_s"]
    above = details["prediction_above_bill_if_downloads_were_billed_pct"]
    verdicts = {row["name"]: row for row in numbers["C1"]["summary"]}
    within_gpu, fit = verdicts["b within GPU type"], verdicts["b"]["ols"]
    seen = details["worker_start_seen_before_pickup"]
    guessed = exploratory["from_second_formula_to_rule"]["starts_without_a_time_before_pickup"]
    later = exploratory["bill_readings"]["later_h"]
    return [
        ("{} of {} fresh starts and {} of {} resumed ones".format(*seen["fresh starts"], *seen["resumed starts"]), 1,
         "worker starts seen early"),
        (f"For the other {guessed['all']} starts", 1, "worker starts not seen early"),
        (f"the whole wait for {guessed['whole wait used']} of them, a part for {guessed['part of the wait used']} and "
         f"nothing for {guessed['nothing used']}", 1, "how the second formula estimated them"),
        (f"No later read, {later[0]:.0f} to {later[1]:.0f} hours after", 1, "later reads"),
        (f"({fit['n']} groups in all)", 1, "groups of linked hours"),
        (f"This added {details['ends_moved_by_polls_s']:.0f} s in all, on "
         f"{details['endpoints_with_a_moved_end']} endpoints", 1, "ends moved by polls"),
        (f"ran from {constants[0]:.2f} to {constants[-1]:.2f} s. The constant for resumed starts ran from "
         f"{details['resumed_constants_s'][0]:.0f} to {details['resumed_constants_s'][1]:.2f} s", 1,
         "fitted constants"),
        (f"{within_gpu['endpoints_within']} of 12 bills, largest error "
         f"{100 * within_gpu['max_abs_error_frac']:.1f}%", 1, "constants fitted within one GPU type"),
        (f"came to {numbers['C1']['price_scale']['scale']:.4f} times the prediction", 1, "all bills"),
        (f"over the {fit['n']} groups of hourly bills gives a slope of {fit['slope']:.3f} (95% bootstrap "
         f"interval {fit['slope_ci'][0]:.3f} to {fit['slope_ci'][1]:.3f}) and an intercept of "
         f"{fit['intercept']:.1f} s ({fit['intercept_ci'][0]:.1f} to {fit['intercept_ci'][1]:.1f})", 1,
         "regression"),
        ("If the two downloads ({:.0f} and {:.0f} s)".format(*details["downloads_s"]), 1, "downloads"),
        (f"exceed the bills by {above[0]:.0f}% and {above[1]:.1f}%", 1, "downloads if billed"),
    ]


def start_sentences(numbers: dict, exploratory: dict) -> list[tuple]:
    test = exploratory["flashboot_test"]
    delays = exploratory["launch_delays"]
    memory = exploratory["weights_in_memory"]["extra_load_time_a40_s"]
    worker = exploratory["same_worker"]
    hosts, process = exploratory["hosts"], exploratory["first_process"]
    sites, shared = hosts["sites_after_1_min"], hosts["resumed_after_1_min_on_these"]
    first = exploratory["first_images"]
    warm_flux = exploratory["cost_per_image_usd"]["schnell L40S"]["warm_time_s"]
    by_model = {row["model"]: row for row in numbers["C2"]["per_model"]}
    resumed = [f"{by_model[m]['on']['resumed']['k']} of {by_model[m]['on']['resumed']['n']}" for m in MODELS]
    digits, power = f"{test['p_value']:.1e}".split("e-")
    scan = {gpu: [part["median_s"] for row in numbers["startup"] if row["gpu"] == gpu
                  for part in row["components"] if part["name"] == "residency_scan_s"]
            for gpu in ("A40", "L40S")}
    return [
        ("{} of {} against {} of {}, one-sided Fisher exact test, p = {} \\times 10^{{-{}}}".format(
            *test["resumed_with_flashboot"], *test["resumed_without_flashboot"], digits, int(power)), 1,
         "FlashBoot test"),
        ("{}, {}, {} and {} starts resumed with FlashBoot on (FLUX, Krea, HiDream, Qwen), and 0 of 9 each "
         "with it off".format(*resumed), 1, "FlashBoot test by model"),
        (f"within each model, gives p = {numbers['C2']['permutation']['p_value']}", 1, "permutation test"),
        (f"One of the {exploratory['waits']['resumed_starts']} resumed jobs", 1, "resumed within a burst"),
        (f"a median of {delays['median_s']:.1f} s over the {delays['fresh_starts']} fresh starts "
         f"(range {delays['range_s'][0]:.1f} to {delays['range_s'][1]:.1f} s; {delays['above_8_s']} "
         f"above 8 s and {delays['above_10_s']} above 10 s); by group, the medians were "
         f"{delays['median_by_group_s']['e2']:.1f} s in E2, {delays['median_by_group_s']['e3']:.1f} s in E3 and "
         f"{delays['median_by_group_s']['e4']:.1f} s in E4", 1, "launch delay"),
        (f"{process['after_worker_start_s'][0]:.1f} to {process['after_worker_start_s'][2]:.1f} s (median "
         f"{process['after_worker_start_s'][1]:.1f} s) after the reported worker start. The benchmark program followed "
         f"within {process['before_program_start_s'][0]:.2f} to {process['before_program_start_s'][2]:.2f} s", 1,
         "first process in the container"),
        (f"All {sites['e3']['CA-MTL-1']} starts with FlashBoot on ran in Montreal. Of the "
         f"{sum(sites['e2'].values())} with it off, {sites['e2']['CA-MTL-1']} ran there and "
         f"{sites['e2']['EU-SE-1']} in Sweden", 1, "places"),
        (f"On the {hosts['in_both_a40_groups']} hosts that served both groups, {shared['e3'][0]} of "
         f"{shared['e3'][1]} starts resumed with FlashBoot on and {shared['e2'][0]} of {shared['e2'][1]} with it "
         "off", 1, "shared hosts"),
        (f"over the 44 starts with FlashBoot on was {exploratory['waits']['shortest_with_flashboot_s']:.1f} s", 1,
         "shortest wait with FlashBoot"),
        (f"In {first['less_than_1_s_slower']} of {first['fresh_starts']} fresh starts, the first image", 1,
         "first images"),
        (f"took {first['slowest_two_flux_l40s_s'][0]:.1f} and {first['slowest_two_flux_l40s_s'][1]:.1f} s, against "
         f"{warm_flux:.1f} s for a warm one", 1, "slow first images"),
        ("would have cost {:.0f}% more on the L40S for FLUX, not {:.0f}%, and {:.0f}% more for HiDream, not {:.0f}%".format(
            *(value for m in ("schnell", "hidream") for value in (
                first["single_image_l40s_against_a40_with_means_pct"][m],
                exploratory["l40s_against_a40_pct"][m]["fresh_1"]))), 1, "means instead of medians"),
        (f"its median was {min(scan['A40']):.1f} to {max(scan['A40']):.1f} s on the A40 and "
         f"{min(scan['L40S']):.1f} to {max(scan['L40S']):.1f} s on the L40S", 1, "memory check"),
        ("Nineteen A40 starts ({} FLUX, {} Krea, {} HiDream and {} Qwen) found".format(
            *(exploratory["weights_in_memory"]["other_starts_by_model"][m] for m in MODELS)), 1, "weights not in memory"),
        (f"took {memory['hidream']:.1f} (HiDream), {memory['qwen']:.1f} (Qwen), "
         f"{memory['schnell']:.1f} (FLUX) and {memory['krea']:.1f} s (Krea) longer", 1, "extra load time"),
        (f"all {worker['resumed: on the same worker']} resumed starts", 1, "resumed on the same worker"),
        (f"{worker['fresh after 10 or 60 min: on the same worker']} of the "
         f"{worker['fresh after 10 or 60 min: starts']} fresh starts", 1, "fresh on the same worker"),
    ]


def cost_sentences(numbers: dict, exploratory: dict) -> list[tuple]:
    compared = exploratory["l40s_against_a40_pct"]
    table = exploratory["cost_per_image_usd"]
    prices = exploratory["conduct"]["price_per_hour_usd"]
    pauses, hosts = exploratory["pauses"], exploratory["hosts"]["behind_fresh_starts_on_l40s"]
    by_start = {(row["model"], row["gpu"]): row["median_usd_per_image"]
                for row in numbers["cost_per_image"]["by_burst"]["rows"]
                if (row["start_def"], row["regime"], row["burst"]) == ("b", "COLD_CACHED", 1)}
    registered = [100 * (by_start[(m, "L40S")] / by_start[(m, "A40")] - 1) for m in MODELS]
    after_1_min = [compared[m]["fresh_1_after_1_min"] for m in MODELS]

    def more(model: str, images: int) -> str:
        low, high = compared[model][f"fresh_{images}_interval"]
        return f"{compared[model][f'fresh_{images}']:+.0f}% ({low:+.0f} to {high:+.0f}%)"

    def every(images: int) -> str:
        return "; ".join(f"{SHORT_NAMES[model]} {more(model, images)}" for model in MODELS)

    with_pause = "; ".join(
        f"{100 * table[f'{m} A40']['warm_with_pause']:.3f} and {100 * table[f'{m} L40S']['warm_with_pause']:.3f} "
        f"for {SHORT_NAMES[m]}" for m in MODELS)
    return [
        (f"by the price ratio, {prices['L40S'] / prices['A40']:.3f}", 1, "price ratio"),
        ("the cost ratios are {:.2f}, {:.2f}, {:.2f} and {:.2f}".format(
            *(1 + compared[model]["warm"] / 100 for model in MODELS)), 1, "warm cost ratios"),
        (every(1), 1, "single image after a fresh start, with intervals"),
        ("the differences are {:.0f}, {:.0f}, {:.0f} and {:.0f}%".format(*after_1_min), 1,
         "single image, starts after one idle minute"),
        ("under the registered formula, they are {:.0f}, {:.0f}, {:.0f} and {:.0f}%".format(*registered), 1,
         "single image, registered formula"),
        (f"for FLUX and Krea: {more('schnell', 2)} and {more('krea', 2)}", 1, "two images per start"),
        (f"For HiDream it was level, {more('hidream', 2)}, and for Qwen cheaper, {more('qwen', 2)}", 1,
         "two images per start"),
        (every(4), 1, "four images per start"),
        (f"on {hosts['schnell']} host each".replace("on 1 host", "on one host"), 1, "hosts behind the costs"),
        (with_pause, 1, "cost of a further image, pauses included"),
        (f"{pauses['range_s'][0]:.1f} to {pauses['range_s'][1]:.1f} s with a median of {pauses['median_s']:.1f} s", 1,
         "pauses"),
        (f"longer than about {pauses['flux_saving_gone_at_s']:.1f} s", 1, "pause that uses up the saving for FLUX"),
    ]


def rule_sentences(numbers: dict, exploratory: dict) -> list[tuple]:
    rule = exploratory["billing_rule"]
    tests = exploratory["stress_tests"]
    models = exploratory["registered_formulas"]
    shuffled = exploratory["shuffled_launch_delays"]
    hours = exploratory["linked_hours"]
    missed = exploratory["why_bills_missed"]
    change = exploratory["from_second_formula_to_rule"]
    steps, above = list(change["steps"].values()), change["second_formula_above_rule_s"]
    own, clock = exploratory["own_records"], exploratory["second_clock"]
    rest = missed["with_true_delays"]["still_too_high_by_s"]
    whole = exploratory["against_whole_bill"]
    stopped, before = exploratory["stopped_time_with_flashboot"], exploratory["stopping_or_staying_on"]
    closed = sorted(exploratory["conduct"]["endpoint_set_to_zero_workers_s_after_last_job"].values())
    idle = {seconds: tests[f"idle timeout {seconds} s"] for seconds in ("3", "4", "4.5", "6", "7")}
    shortest, longest = exploratory["idle_timeouts_that_fit_s"]
    reported_ends = tests["end from Runpod's reported times"]
    rounded_up = tests["each worker run rounded up"]
    soonest, _, latest = clock["begins_after_worker_start_s"]
    worst = f"{rule['largest_error_pct']:.2f}%"
    worst_registered = max(abs(miss) for miss in models["registered formula"]["miss_pct"].values())
    constants = own["request plus a constant from the other bills"]["constants_s"]
    apart = {s: own[f"request plus {s} s, downloads apart"] for s in ("1", "1.5", "2")}
    medians = before["billed_before_first_image_s"].values()
    one_minute = before["after_1_min_without_flashboot"]
    after_one = one_minute["billed_before_first_image_s"].values()
    return [
        (f"(correlation {missed['correlation_with_miss']:.2f};", 1, "misses against excess delays"),
        (f"the formula matches {missed['with_true_delays']['matched']} of 12 bills, and its largest error falls from "
         f"{worst_registered:.1f}% to {missed['with_true_delays']['largest_error_pct']:.1f}%", 1,
         "registered formula with the true delays"),
        (f"then {rest['in all']:.0f} s too high in all, mainly because of rounding up ({rest['rounding']:.0f} s) and of "
         f"Runpod's execution times, which are longer than the program's own ({rest['reported execution times']:.0f} s)", 1,
         "what remains with the true delays"),
        (f"for all {rule['worker_runs']} worker runs", 1, "worker starts seen"),
        (f"every bill to within {worst}, and all of them together to within "
         f"{math.ceil(100 * abs(whole['all_gpu_charges_against_rule_pct'])) / 100:.2f}%", 1, "the rule"),
        (f"higher on {rule['bills_above_rule']} of 12 endpoints, by {rule['mean_miss_per_worker_run_s']:.1f} s per "
         "worker run", 1, "bills above the rule"),
        ("it is {:.1f} to {:.1f}% too low".format(*whole["below_whole_bill_pct"]), 1, "the rule and the whole bill"),
        (f"the second formula is {above['in all']:.0f} s above the rule. Of these, "
         f"{above['reported execution times']:.0f} s arise", 1, "second formula against the rule"),
        (f"by a median of {change['reported_execution_above_program_s']:.2f} s per job", 1, "execution times"),
        (f"{above['rounding']:.0f} s come from rounding up, and {above['extended ends']:.0f} s from the extension", 1,
         "second formula against the rule"),
        (f"change the sum by only {abs(above['worker starts']):.0f} s", 1, "second formula against the rule"),
        (f"no rounding, {steps[1]['largest_error_pct']:.1f}%; worker start from any poll, "
         f"{steps[2]['largest_error_pct']:.1f}%; no extension, {steps[3]['largest_error_pct']:.1f}%; end of the last "
         f"job from the program's clock, which is the rule, {worst}", 1, "from the second formula to the rule"),
        (f"without rounding still matches {models['registered formula']['matched_without_rounding']}.", 1,
         "registered formula unrounded"),
        (f"begins {soonest:.1f} to {latest:.1f} s after", 1, "second clock, after the worker start"),
        (f"only {clock['bills_matched_from_it']} of the 12 bills would match; counted from the first process in the "
         f"container, {exploratory['first_process']['bills_matched_from_it']}", 1, "bills from other clocks"),
        (f"{own['request plus 1.5 s']['matched']} of 12 bills match. They also do with the median constant of "
         f"the other 11 bills each time, {constants[0]:.1f} to {constants[1]:.1f} s", 1, "counted from the request"),
        (f"all {min(row['matched'] for row in apart.values())} match with each of the three, to within "
         f"{apart['1.5']['largest_error_of_a_match_pct']:.2f}% (1.5 s) or "
         f"{max(row['largest_error_of_a_match_pct'] for row in apart.values()):.1f}% (1 and 2 s)", 1,
         "counted from the request, downloads apart"),
        (f"{hours['groups']} groups of linked hours at the finest", 1, "groups of linked hours"),
        (f"the rule is within {hours['largest_miss_s']:.1f} s", 1, "largest miss in a group"),
        (f"between {hours['per_worker_run_s'][0]:.2f} and +{hours['per_worker_run_s'][1]:.2f} s", 1,
         "miss per worker run"),
        (f"only {idle['3']['matched']}, {idle['4']['matched']} and {idle['7']['matched']} of the 12 bills "
         "match", 1, "idle timeouts that fail"),
        (f"with any value from {math.ceil(10 * shortest) / 10:.1f} to {math.floor(10 * longest) / 10:.1f} s, all 12 do",
         1, "idle timeouts that fit"),
        (f"{idle['4.5']['largest_error_pct']:.1f}% at 4.5 s, {worst} at 5 s and {idle['6']['largest_error_pct']:.1f}% "
         "at 6 s", 1, "largest errors by idle timeout"),
        (f"all {reported_ends['matched']} match and the largest error is "
         f"{reported_ends['largest_error_pct']:.2f}%", 1, "ends from Runpod's reported times"),
        (f"the median is {shuffled['median_matched']:.0f} matches, and all 12 match in "
         f"{round(shuffled['share_with_all_matched'] * shuffled['draws'])} of {shuffled['draws']:,} draws", 1,
         "shuffled launch delays"),
        (f"still matches all {rounded_up['matched']}, but the largest error grows to "
         f"{rounded_up['largest_error_pct']:.2f}%", 1, "rounding up"),
        (f"on {sum(seconds < 5 for seconds in closed)} of the 12 endpoints, the benchmark set the number of "
         f"workers to zero {closed[0]:.1f} to {closed[-2]:.1f} s after the last job", 1, "early closing"),
        (f"each of the {exploratory['billed_milliseconds']['hourly_records']} hourly records", 1, "records"),
        (f"{stopped['hours']:.1f} hours lay between the worker runs of the four endpoints. At the A40's price, that "
         f"time would have cost ${stopped['usd_at_the_gpu_price']:.2f}. The four bills came to "
         f"${stopped['usd_charged_for_the_group']:.2f} in all", 1, "stopped time"),
        (f"billed for {before['range_s'][0]:.0f} to {before['range_s'][1]:.0f} s before its first image "
         f"({before['starts']} starts; medians by model and GPU, {min(medians):.0f} to {max(medians):.0f} s)", 1,
         "billed before the first image"),
        (f"For the {one_minute['starts']} starts after one idle minute without FlashBoot, which the paper uses, these "
         f"medians were {min(after_one):.0f} to {max(after_one):.0f} s", 1, "the same after one idle minute"),
        (f"billed for {before['staying_on_for_one_minute_adds_s']:.0f} s more", 1, "staying on"),
    ]


def problems(latex: str, numbers: dict, exploratory: dict) -> list[str]:
    """Every table row and every sentence that differs from the data."""
    text = plain(latex)
    found = table_problems(latex, numbers, exploratory)
    for group in (runs_and_pilot, billing_sentences, start_sentences, cost_sentences, rule_sentences):
        for words, times, what in group(numbers, exploratory):
            if text.count(words) != times:
                found.append(f"supplement.tex has {words!r} {text.count(words)} times, not {times} ({what})")
    return found

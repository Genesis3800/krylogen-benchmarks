# Deviations from the confirmatory protocol

PROTOCOL.md v1.0 was frozen on 2026-12-11 and tagged `protocol-v1.0`. Its SHA-256 is `179f613c0d9f05f09c41e307a1c6ac82b2e0785d8f9ac886584f622c78592e94`. Every deviation after the freeze is appended here, oldest first, with its date, its reason, the arms and runs it affects, its evidence, and each E2-E4 re-attempt's cause.

## 2026-12-11 (IST): the deposit

The Status paragraph asks that before E2 the owner deposit the frozen file publicly, on Zenodo or OSF, or push the tag. Instead, the frozen PROTOCOL.md (SHA-256 `179f613c0d9f05f09c41e307a1c6ac82b2e0785d8f9ac886584f622c78592e94`) and v0.5, the version under which the first E0 run ran (SHA-256 `668a7567c4fad93e1e6e20719f30a032672b270421b46326edd0f34b60ce884f`), were deposited as the release `protocol-v1.0` of the owner's public GitHub repository krylogen-benchmarks (https://github.com/Genesis3800/krylogen-benchmarks/releases/tag/protocol-v1.0), published 2026-12-11T11:34:35Z (UTC). This repository's own tag was not pushed, because this repository is not public. Reason: the owner chose the venue. Arms and runs affected: none, and no rule changes. Evidence: the copy fetched from the release without credentials hashes to `179f613c0d9f05f09c41e307a1c6ac82b2e0785d8f9ac886584f622c78592e94`.

## 2026-12-17 (IST): the analysis before the owner's review of the audit log

Section 5 places the owner's review of RunPod's audit log for the whole study (step 10) before "Reconcile and analyse" (step 11). The complete analysis was first run on 2026-12-16 (IST), on a copy of this repository and its data, and the paper was drafted from its output. The review had not taken place by then. Reason: the drafting did not wait for it. Arms and runs affected: none. No run followed, and no rule and no analysis code changed. Evidence: the code hash at the freeze equals the one at report time (section 7). The date and the outcome of the review, and the comparison of the final `report` output with the first one, are to be added in an entry below.

## 2026-12-17 (IST): a step of the fit that the text leaves out

3.7 says that the constants of definition (b) are estimated by non-negative least squares. In that fit, the frozen code also takes 0.5 s per worker run off the billed time (`EXPECTED_ROUND_UP_S` in s2zbench/reconcile.py), for the expected effect of rounding each worker run up to a whole second. The text does not say so. The step has been in the code since the commit under which the first E0 run ran (df357a5), and it has not changed. Reason: an omission in the text. Arms and runs affected: none. C1 fails with the step (8 of 12 endpoints within the tolerance) and without it (7 of 12).

## 2026-12-17 (IST): the use of a billing field that the text rules out

3.7 says that the documented bill records have no billed-time field, and that a new field is logged and never used. The bills of every E1 to E4 run carried `timeBilledMs` and `diskSpaceBilledGb`, which RunPod's API reference lists. The harness logged both and uses neither. One exploratory check for the paper, outside this repository, compares `timeBilledMs` with `gpuAmount`. Reason: to see whether RunPod charges whole seconds. Arms and runs affected: none, and no number of the registered analysis depends on it.

## 2026-12-18 (IST): the owner's review of the audit log, and the final report

This closes the entry of 2026-12-17 on the order of the analysis. On 2026-12-18 (IST) the owner exported RunPod's audit log for 9 to 14 December, with the dates as the only filter. It holds 46 entries. 45 of them are the changes that the harness had logged itself: 15 endpoints created, set to 0 workers and deleted. Each agrees with the harness's record in endpoint, name and action, and lies within 1 s of it. The other one is the creation of the study's API key by the owner, on 2026-12-09, before the first run. No entry concerns any other endpoint of the account. Arms and runs affected: none. The export is not published, because it holds the owner's e-mail address and account id. The final `report` was run after this review, with this entry in place. Its numbers are those of the first run of 2026-12-16: reconcile.json is the same file, and numbers.json and tables.md differ from the first ones only in the SHA-256 of this file.

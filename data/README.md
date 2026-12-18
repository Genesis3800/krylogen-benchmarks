# The data

Two pilot runs (E1) and the 12 main runs (E2, E3 and E4) of December 2026. The calibration run (E0) is not included: it made no image, and Runpod charged nothing for it.

| File | Content |
|---|---|
| `runs/<run>/events.jsonl` | The log of one run: one JSON object per line, numbered by `seq` |
| `bills/acct1/<run>--ep0--<time of reading>.json` | One reading of the run's bill from Runpod's API. Each bill was read at least twice: two hours or more after the endpoint was deleted, and again a day or more after it. The first reading of `e1-schnell`, after 53 minutes, is incomplete |
| `bill-fields.csv` | Two fields of every hourly bill record that the export drops (see below) |
| `manifest.json` | The SHA-256 of every file above, `bill-fields.csv` included, and what was dropped or replaced |

A run's name gives its group, its model and the time (UTC) at which it was named, a few seconds before its first event: `e3-krea-20261213T061511Z` is the run of group E3 with Krea 2 Turbo of 13 December 2026, named at 06:15:11.

| Group | GPU | FlashBoot | Idle time before a burst |
|---|---|---|---|
| `e1` | A40 | on | pilot: 1 and 10 minutes |
| `e2` | A40 | off | 1 minute |
| `e3` | A40 | on | 1, 10 and 60 minutes, mixed |
| `e4` | L40S | off | 1 minute |

## Events

Every event has a `type`, the time `t_wall` (seconds since 1970 on the author's computer), the same moment on a clock that never jumps (`t_mono`), and a sequence number (`seq`). These types carry the measurements:

| Type | One per | Main fields |
|---|---|---|
| `run_start` | run | `settings` of the group, `rates` (US dollars per second by GPU type), `code_files` (SHA-256 of the 22 code files that the run used), `protocol_sha256` |
| `gap` | burst | `episode` (the burst), `target_s` and `actual_s` (planned and measured idle time). Burst 0 follows the set-up period of 15 minutes, or an hour in `e3`: it has no `actual_s`, and the paper leaves its start out of the FlashBoot counts |
| `submit` | job | `job_id`, `episode`, `role` (the planned place in the burst: `start` for the first job, `warm` for the others, `noop` for one empty job in `e1-krea`; one `warm` job of `e3-qwen` turned out to be a resumed start), `submit_wall` (time of the request), `prompt_idx`, `seed` |
| `workers` | poll | Runpod's list of the endpoint's workers: `id`, `status`, `startedAt`, `uptimeSeconds`, `dataCenterId`. `t_recv` is the time of the answer. `startedAt` is the time when the worker last started, so the row of a stopped worker still shows its previous run. In these runs only `RUNNING` rows had an `uptimeSeconds`, and in a fresh start only from about the start of the program |
| `job_done` | job | `delay_ms` (Runpod's `delayTime`: the wait), `exec_ms` (Runpod's `executionTime`), `worker_id`, and the program's own `output` |
| `teardown` | run | `steps` with their times; `patch` sets the endpoint to zero workers |

The other types record how the run was conducted: creating, checking and deleting the endpoint, a job's status at each change and otherwise about every 30 s, the running estimate of the cost, and deviations.

`output` in `job_done` has three parts:

| Part | Main fields |
|---|---|
| `proc` | The process that served the job: `boot_id`, `pid` and `proc_start_boot_s` identify it. `proc_start_wall` is its start on its own clock. Also the GPU, the library versions and the image size |
| `startup` | Only for the first job of a process, otherwise null: `phases` of its start, each with `start_wall`, `end_wall` and `dur_s`. `residency.fraction` is the share of the model's weights that the host already held in memory |
| `job` | `pickup_wall` and `end_wall` (seconds since 1970 on the host's clock), `jobs_served_before` (0 for the first job of a process), `generate_s`, `classify_s`, `encode_s`, and the SHA-256 of the image. The images themselves were not kept |

## Codes in place of ids

`ep-`, `wk-`, `job-`, `boot-` and `proc-` followed by ten characters stand for an endpoint, a worker, a job, a boot of a host and a process. The same id always has the same code. The codes are keyed hashes, and the key is not published.

## Bills

Each reading holds the hourly records of one endpoint, under `response.records`. `gpuAmount` is the GPU charge of that hour in US dollars, and `diskAmount` is the charge for the container's disk. Dividing `gpuAmount` by the price per second gives the billed seconds.

The export keeps only fields that the protocol knew. Runpod's records also have `timeBilledMs` (billed time in milliseconds) and `diskSpaceBilledGb`, and `bill-fields.csv` holds both for every record. `latest_read` marks the last reading of each run.

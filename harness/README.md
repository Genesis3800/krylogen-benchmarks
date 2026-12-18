# scale-to-zero-bench

A benchmark of scale-to-zero image-model serving on RunPod Serverless, measured from the
customer's side of the API. It measures four things: what kind of start a job gets after an idle
gap (warm, resumed or cold); how a cold start divides into phases (platform start, imports, CUDA
set-up, GPU identity, model load and classifier load); what a warm image costs on A40 and L40S
GPUs; and how closely a simple per-second billing model reproduces RunPod's hourly invoices.

It runs your existing production images, pinned by digest, on throwaway endpoints that it
creates, measures and deletes itself. Only the container command and the endpoint environment
change (the environment is the allow-list in PROTOCOL section 4), so a small benchmark handler
runs instead of the production one. `PROTOCOL.md` says what is measured and why;
`ARCHITECTURE.md` defines the modules, data formats and commands. This README is the owner's
guide to running the study; where it differs from those two files, they win.

The study has five arms, run one at a time in this order (PROTOCOL section 4):

| Arm | What it does | Cap |
|---|---|---|
| E0 | Lifecycle drill, calibration only: creates an endpoint, verifies it, holds it 900 s without a job, tears it down. Once per account; this study uses one account, so once, with schnell, unless its outcome does not open the arm gates. | $1.00 |
| E1 | Pilot, exploratory: schnell, and Krea for its repeat, on A40, FlashBoot on, 3 episodes (gaps of 60, 60 and 600 s; episode 0 waits 900 s) and a no-op job. | $1.00 |
| E2 | Full starts at a 60 s gap, FlashBoot off, four models on A40. Confirmatory. | $9.50 |
| E3 | Start regimes after 60, 600 and 3,600 s gaps, FlashBoot on, four models on A40. Confirmatory. | $11.50 |
| E4 | As E2, on L40S. Confirmatory. | $14.50 |

The global cap is $25 (the code's ceiling is $30). The expected total is about $12, and E0 expects no charge. E5 is not a
run: it is the bill reads every run gets, at least 2 h and at least 24 h after its deletion.

## Safety model

1. **It never touches production.** The harness only creates, uses and deletes endpoints that it
   created itself and recorded in its own state file.
   - Every endpoint on each account that the bench must leave alone is listed in
     `production_endpoint_ids` in `private/private.toml`. That deny-list is checked before every
     request.
   - The account check refuses to run while the account holds any endpoint that is neither on the
     deny-list nor a bench endpoint (a name starting `s2zb-`), so the list cannot silently go stale.
   - Before every change or deletion, the driver re-reads the endpoint and refuses unless its live
     id and name match the run's state file.
   - Production endpoints are read only from the endpoint list. Their ids, names and worker
     settings are snapshotted before each run and compared after every teardown; any change sets
     a stop-everything marker (`production_changed`).
   - A deletion is proven only by a 404 for an endpoint that was sent a DELETE (the state file
     records each DELETE before it is sent) plus its absence from a complete re-list. A 404 for an
     id that was never sent a DELETE marks it vanished: it counts as alive, and blocks every run,
     until `teardown --run <run> --accept-vanished` proves it gone. An id marked deleted that the
     list still shows blocks `preflight` and `run` until `teardown --run <run>` re-opens it and
     deletes it again.
   - Each run records a salted hash of the account id when it starts, read with the read-only
     call `GET /v2/account`; nothing else from that answer is kept, not even the e-mail address it
     holds. If a later teardown or bill read sees another account, or cannot read the id, nothing
     is confirmed deleted and no budget is released until
     `teardown --run <run> --accept-identity --reason "<text>"` records the current identity,
     which it does only while the account check passes in the same process.
2. **Keys come only from the macOS Keychain.** Each key is a Keychain item that no application can
   read without the Keychain's dialog (Gate 0, item 2). When a bench command shows the dialog,
   click Allow, never Always Allow. A dialog you did not expect means another process asked for
   the key. Keyed commands need your GUI login session, because the dialog can appear only there
   (not over ssh). The launcher starts Python with an empty environment, so no credential, proxy,
   certificate-override, `PYTHON*` or `DYLD_*` variable of your shell reaches the process that
   holds a key, and the driver refuses if one does. Keys are never logged.
3. **No spend without your approval.** `plan` prints an approval token for one run (one arm, one
   model) and stores the approval document that the token hashes. The token binds the arm's plan,
   the model and its image digest, the account, the SHA-256 of `PROTOCOL.md` and of the handler,
   the attempt number, the code hash and the git commit; for E2-E4 also the confirmatory freeze;
   and your `--cannot-run` statements, if any. A token can be used once. `run` refuses unless the
   token matches the current files, every gate holds ("The order of runs and the gates between
   them") and you have recorded reading RunPod's Terms of Service. Then it asks you on `/dev/tty`
   to type the arm, the model and the last 4 characters of the run id. That prompt is an attention
   check, not a security control: only the Keychain dialog is a human gate, and only while no other
   code runs as you. To approve many runs at once, fill in and commit
   `config/standing-approval.toml` (the arms, an amount, a start and an end): `run --standing`
   checks it instead of asking, and every other gate stays (PROTOCOL 5.1).
4. **The spend guard does not use the billing model under test.** It keeps an upper bound on what
   the run is billed, priced at the worst-case rate: the highest serverless price among the GPU
   types in the arm's pools, excluded types included. An allowed type without a serverless price
   stops preflight; an excluded one is recorded and the run goes ahead. The bound is the larger of
   two terms, plus one second of RunPod's rounding per job:
   - jobs: each finished job's delay (less its credit) + execution + idle timeout, plus the open
     job's elapsed time (less its credit) + idle timeout. Credit is the time that worker polls
     prove unbilled: it starts at the `/run` answer, needs a confirming poll 30 s later, and ends
     for good once a worker that may be billing appears. A job whose fate is unknown gets no credit
     and is charged at the full rate until the endpoint's deletion;
   - workers: the possibly-billing rows each worker poll lists, each poll interval counted at the
     larger count of its two ends, plus the time from the last poll until teardown ends. A row is
     possibly billing when it is listed RUNNING, UNHEALTHY or in an unknown status, or when its
     container clock (`startedAt` + `uptimeSeconds`) is up, at most 45 s behind (a row listed
     INITIALIZING counts only while the plan's `bill_initializing` is true, the default). A failed,
     throttled or status-unreliable poll (one that lists more RUNNING rows than `workers.max`)
     counts the maximum.

   Worker polls during teardown count too. When teardown ends, the run logs one last `spend`
   event with `final: true`, and the ledger's observed spend is that figure. Preflight refuses a
   run whose projected worst case plus a reserve for the teardown drain (2 minutes at the
   worst-case rate) does not fit what is left of the arm cap and of the global cap, so nothing is
   created. The run stops (`spend_cap`) when the bound plus that reserve reaches what is left of
   either cap. Before each submit the guard adds the next job's worst case and the same reserve,
   and refuses the job (`admit_denied`) if the total would pass the cap. What is left of each cap
   is recomputed from the ledger before each episode's gap wait and again before its first job,
   because a bill read of an earlier run can change that run's commitment.

   A run also stops (PROTOCOL section 6) when:
   - the balance drops by more than the arm cap + the account's `production_spend_usd_per_h` ×
     the hours since preflight read the balance (`balance_drop`, which also sets a marker);
   - 3 jobs fail in a row (`consecutive_failures`); at once on a refusal, a start-up failure or a
     handler bug (`fatal_failure`), or on a completed output from another handler
     (`handler_mismatch`);
   - a job is still not picked up 480 s (`start_max_s` + 300 s) after its stall clock started,
     at the earlier of the first two polls, at least 40 s apart, that showed a worker awake while
     the job waited (`pickup_stall`); or a worker stays UNHEALTHY for 600 s while a job waits
     (`unhealthy`);
   - 2 starts wait more than 45 minutes for a GPU (`censored_twice`; each such start is cancelled
     and recorded as censored);
   - management throttling blocks worker polls for more than 10 minutes, or RunPod keeps refusing
     the create or a `/run` with 429, or the client keeps holding the create or a `/run` for
     RunPod's rate limit (`throttled`; the stop's detail never calls such a hold a 429);
   - a job's fate becomes unknown: its `/run` answer was lost (`error`), `/status` stopped
     answering (`status_lost`; after the laptop wakes from sleep, only once its reads have also
     failed for 30 s, so the sleep itself never counts), or a cancel failed (`cancel_failed`);
   - a running or unhealthy worker appears on a GPU type outside the allowed set
     (`unexpected_gpu`; a parked row on such a type is only logged as a deviation);
   - a worker never scales down (`no_scale_down`): with no job open, a worker is confirmed awake
     (awake at two polls at least 40 s apart, where awake means listed RUNNING, UNHEALTHY or in an
     unknown status, or listed IDLE with an advancing container clock) more than 5 minutes
     (`scale_down_stop_s`) after the idle timeout + 2 s have passed since the last job ended
     (before the first job, since the endpoint was verified). A worker whose container clock
     RunPod has never shown in the run, listed IDLE, counts as one billing worker from the end of
     the last job once it has stayed IDLE for 150 s (steady IDLE), and fires the same stop after
     300 s. A worker that showed its clock while it ran and is then IDLE without one has scaled
     down: RunPod lists it that way [AD159]. A worker that never scales down bills the whole gap,
     and the run no longer measures a start regime; in E0, a firing is a calibration finding. The rule is off during teardown, which waits for a running worker on purpose;
   - an unacknowledged stop-everything marker is found (`marker`; checked before each episode's
     gap wait, again before its first job, and before E0's hold);
   - or with `verify_failed` (the endpoint read back differs from the request), `create_unknown`
     (a create whose outcome cannot be resolved), `signal` (SIGTERM, SIGHUP or Ctrl-C) or `error`
     (a refused `/run` request, or any other unexpected error).

   After a CUDA fault or CUDA out-of-memory failure the output asks RunPod to refresh the worker,
   and the handler process also exits about 30 s later as a backstop, so the driver holds the
   next submit until 40 s after the faulted job ended (logged as a `cuda_fault_pause` deviation),
   and the next job reaches a new process. A job that still reaches the exiting process fails as
   `process_faulted`, which does not count toward the 3 failures.

   An hour of GPU charges without a job is not a live stop rule: `bills` and preflight find it in
   the bill reads and set a stop-everything marker (`hour_bucket_alarm`), and an hour bucket that
   a marker already covers never sets another. The same reads check each bill against the run's
   observed bound and, from 24 h after the deletion, against a floor ("Stop-everything markers and
   `ack`"). What the rules cannot see is listed in PROTOCOL section 6, "Residual risks"; the bill
   checks and the preview gate expose it before the next run starts.
5. **The process that holds a key runs only the Python standard library.** Keyed commands
   (`preflight`, `run`, `teardown`, `bills`, `status --live`) and `plan` run only through the
   launcher `bin/s2zb`. It runs `/usr/bin/env -i` with only HOME, PATH=/usr/bin:/bin, LANG and
   TERM, and starts the python.org interpreter
   `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12` in isolated mode (`-I -S`),
   with its bytecode cache in a fresh private folder. Before any code of the package runs, it
   refuses a folder other than `__pycache__`, or an importable file other than `.py` (a `.pyc`, an
   extension module), in `s2zbench/` or `handler/`; then it loads the package from its explicit
   path, and the repository is never on the module search path [AD131]. Before it reads a key, the
   driver checks its interpreter, flags, environment
   (no variable but HOME, PATH, LANG, TERM and macOS's `__CF_USER_TEXT_ENCODING`), import
   machinery and the origin of every loaded module, and refuses on any problem. `plan` refuses on
   the same checks, because it establishes code provenance; the other offline commands only warn.
   Only the analysis and figure code loads numpy, scipy or matplotlib. Residual risks: the
   framework's standard library is group-writable (Gate 0, item 8), TLS trusts the framework's CA
   file, and any code running as you can change the repository, the interpreter or the Keychain
   request between the checks and the key read.
6. **Raw data is append-only and private.** It lives in `data/raw/`, `data/bills/` and
   `data/state/`, which git ignores. Ledger, state and `submit_intent` writes are flushed with
   F_FULLFSYNC, so a power loss cannot undo them. Publishable data comes only from the public
   export, which is built from allow-lists, leaves E0 out and must scan clean. After every run,
   copy `data/` and `private/` to separate encrypted storage with a SHA-256 manifest ("After every
   run").
7. **No change is ever retried blindly.** If a create, change or delete times out, its outcome is
   unknown, so the driver re-reads state before doing anything else. Before every `/run` it
   flushes a `submit_intent` event, so a crash leaves a record of every job that may exist.
   Teardown is a loop of "re-read, then do the next missing step", with DELETE retries spaced 10,
   20, 40 and 60 s apart, and it always runs, after errors and interruptions too.
8. **One run at a time.** Runs are serial across arms and accounts. A run counts as active while
   its ledger status is planned or running, while its state lists an endpoint not proven deleted
   or a pending create, or while it is a planned state with no ledger record. `preflight` and `run`
   refuse while any other run is active. The run process holds its run's lock for its whole life;
   `teardown --run`, `bills` and `ack` refuse while that lock is held.

The benchmark handler adds two safeguards of its own inside the worker. It refuses to work if
production or secret variables reach it: it answers every job with a `refused` failure, which
stops the run at once, rather than crash-looping (RunPod bills every restart). And it never
returns the generated image, only its hash and size. It must also run under CPython 3.10, the
oldest interpreter in the images, so `plan` compiles it under a real CPython 3.10 first.

## Running commands

Every command runs as `bin/s2zb <command> [options]`, from any folder: the launcher finds the
repository from its own path.

- **Keyed commands** (`preflight`, `run`, `teardown`, `bills`, `status --live`) and `plan` run only
  this way.
- **The other offline commands** (`init-private`, `ack`, `reconcile`, `report`, `simulate`,
  `status`) may also run under uv, from the repository root, after `uv sync`:

      uv run python -m s2zbench.driver <command> [options]

  The process checks then only warn. Run `report` and `simulate` this way: they draw their figures
  with matplotlib, which the launcher's interpreter lacks (under `bin/s2zb` they write everything
  else and skip the figures).

`--help` after a command lists its options. Global options, every command and its exit statuses
are in "Command reference".

## Setup

- **Interpreters.** Install Python 3.12 from python.org: `bin/s2zb` runs
  `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12` (its `PY` line is the only
  override point). `plan` also needs a real CPython 3.10, the schnell image's interpreter, to
  compile the handler: it uses `[tools] python310` in `private/private.toml` (an absolute path),
  else the newest `$HOME/.local/share/uv/python/cpython-3.10*/bin/python3.10`, where
  `uv python install 3.10` puts one.
- **Analysis and tests.** `uv sync` installs the analysis and test dependencies and creates
  `.venv`. To run the tests: `uv run --offline pytest -q`.
- **Git.** `plan` runs a hardened `/usr/bin/git` (no user or system configuration, no hooks, no
  replace refs) and refuses a repository without a commit, and a dirty tree: tracked changes, or
  untracked files outside `data/` and `private/`. It also compares the code with the commit by
  content: every file under `s2zbench/`, `handler/` and `bin/` that the code hash covers must be
  the commit's blob, byte for byte, and every such file of the commit must exist, so index bits
  (assume-unchanged, skip-worktree), ignore rules, filters and replace refs cannot hide a change
  [AD132].
- **Private config.** `bin/s2zb init-private` writes `private/private.toml` from
  `config/private.example.toml` with a fresh salt (mode 600), and never overwrites an existing
  file. Then fill in the ToS date; per account, the Keychain item names, the endpoint deny-list
  (ids in lower case, as RunPod lists them [AD136]),
  the Docker namespace, the registry credential ids and the two money settings; per model, the
  image reference (`registry/ns/repo:tag@sha256:<digest>`) and its account. Unknown keys are
  errors, so a typo cannot switch a check off.

## Gate 0: before the first billable run

Finish items 1-10 before the first `run`; items 11-13 follow as the study goes on. Each names the
rule behind it.

1. **Terms of Service.** Read RunPod's Terms of Service yourself, then record the date in
   `private/private.toml` as `[tos] read_on = "YYYY-MM-DD"`. Until then `run` refuses (PROTOCOL
   5.2). Only you fill this in.
2. **A dedicated API key per account, in the Keychain.** In the RunPod console, create a key just
   for this benchmark on each account you use; never reuse a production deploy key. Give it only
   the scopes the harness's calls need (PROTOCOL 5.2):

   | Scope | What the harness does with it |
   |---|---|
   | `serverless:read` | lists and reads endpoints, lists their workers |
   | `serverless:write` | creates, changes (PATCH) and deletes its own endpoints |
   | `billing:read` | reads each endpoint's hourly bills and the account balance |
   | `catalog:read` | reads the GPU catalog and its prices |
   | `account:read` | reads the account id (`GET /v2/account`; only a salted hash of it is kept) and the account limits |

   The key must also be allowed to send jobs to the account's serverless endpoints (the job API on
   `api.runpod.ai`: `/run`, `/status` and `/cancel`); grant that as the console names it. It needs
   nothing else: no templates, secrets, registries, tags or pods. Store each key in the login
   Keychain:

       security add-generic-password -s <service> -a <account> -T "" -w

   `<service>` and `<account>` name the item: put the same values under `[accounts.<label>]` as
   `keychain_service` and `keychain_account` (`<account>` is a Keychain field here, not your
   RunPod account). With `-w` last and no value, `security` asks for the key at a hidden prompt,
   so it never appears in shell history. `-T ""` gives the item an empty access list, so no
   application can read it without the Keychain's dialog. When a bench command shows the dialog,
   click Allow, never Always Allow: Always Allow would let any later process of yours read the key
   without asking. A dialog you did not expect means another process asked for the key. An item
   added earlier without `-T ""` keeps its old access list: delete it with
   `security delete-generic-password -s <service> -a <account>` and add it again with the command
   above. If a keyed command says the Keychain refused the item, run it again from a terminal in
   your GUI login session and click Allow.

   Then check by hand that the key is refused for templates. This reads the key from the Keychain
   (click Allow) and passes it to curl on a pipe, never on a command line; it must print 403:

       security find-generic-password -s <service> -a <account> -w | sed 's/^/Authorization: Bearer /' | curl -s -o /dev/null -w '%{http_code}\n' -H @- https://api.runpod.io/v2/templates

3. **List every endpoint.** Put the id of EVERY endpoint on each account in that account's
   `production_endpoint_ids`, not only the production ones. Preflight refuses while any endpoint
   is missing from the list (bench endpoints aside), and it uses the listed ids to prove the key
   belongs to the account you meant.
4. **Accounts, models and E0.** Set `[images.<model>] account` for every model. Krea must run on
   the account that holds its registry credential, because its image cannot be pulled without it.
   This study uses one account for all four models, so the shipped plan's `[arms.E0]` lists
   schnell only, and E0 runs once, with schnell, unless its outcome does not open the arm gates
   (PROTOCOL 4). The code stays general: if the models were spread over several accounts,
   `[arms.E0] models` would list exactly one model of every account that hosts an E1-E4 model, and
   `plan` refuses any other layout.
5. **Money settings and caps.** For each account set `production_reserve_usd` (preflight leaves at
   least this much in the account after the run's worst case and the drain reserve) and
   `production_spend_usd_per_h` (production's own highest normal spending per hour, which the
   balance-drop rule allows for); preflight refuses an account without them. Approve the caps
   (PROTOCOL 4): E0 $1.00, E1 $1.00, E2 $9.50, E3 $11.50, E4 $14.50, and $30 across all arms. They
   are code ceilings: `config/plan.toml` may lower them, never raise them.
6. **Quota and balance.** The sum of every endpoint's maximum workers, production included, plus
   one for the bench endpoint must stay within the account's serverless worker limit, or preflight
   refuses; do not raise a production endpoint's maximum during the study. Top up so that the
   balance covers the $30 ceiling, production's spending over the study and the reserve.
7. **Console check of production settings** (PROTOCOL 1). Check that no production endpoint sets
   `FA_VERSION` or `USE_BF16_ROPE` at endpoint level. If one does, PROTOCOL section 1 needs a
   disclosure before the confirmatory freeze.
8. **Optional: harden the interpreter** (principle 5). Remove group write permission from the
   framework's standard library once, for example with
   `sudo chmod -R g-w /Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12`.
9. **Rehearse offline:** run `simulate` into a fresh folder ("Rehearsing offline with
   `simulate`") and read its report.
10. **Commit.** Pilot runs need a clean committed tree: the token binds the commit, and `plan`
    refuses a dirty tree (PROTOCOL 5.1).
11. **E0 first** (PROTOCOL 4 and 5.3). After it, check by hand in the console that no endpoint,
    template or other resource was left behind, and read `report --calibration` ("The pilot
    review: E0 and E1"). Keep the commit the first E0 run used: PROTOCOL section 7's
    "Confirmatory" subsection is fixed at that version, and its `PROTOCOL.md` goes into the public
    deposit (item 13).
12. **E1, the pilot,** once E0's 2 h bill preview has been read; then its pilot review. E2-E4 then
    wait for E1's settled bill, read at least 24 h after its deletion, and for E0's.
13. **The confirmatory freeze, after E1 and before E2** (PROTOCOL Status line and section 7).
    Decide the freeze decisions (`bill_initializing`, `UPTIME_LAG_S`, a disk term, the pre-stage
    term, and whether a row listed THROTTLED whose clock advances past the idle timeout stops the
    run) from the E0 and E1 records. Record them, and any pilot amendment with its evidence, in
    PROTOCOL section 10, and update its Status line and Author. Commit, tag the commit
    `protocol-v1.0`, and write the file's SHA-256 to `data/PROTOCOL.sha256`, for example with
    `shasum -a 256 PROTOCOL.md | cut -c1-64 > data/PROTOCOL.sha256`. Before E2, deposit the frozen
    file publicly (Zenodo or OSF), next to the version the first E0 run used, or push the tag; the
    harness cannot check a deposit. From then on `PROTOCOL.md` is never edited ("Deviations after
    the freeze: `DEVIATIONS.md`").

## Each run, step by step

### The order of runs and the gates between them

Arms run in the order E0, E1, then, after the confirmatory freeze, E2, E3 and E4. Each of E2-E4
runs once per model, each run on its own new endpoint. A run starts only when:

- **the arm gates hold** (PROTOCOL 6, Budget order and arm gates). E1-E4 need an E0 run on their
  account that completed, or stopped with `no_scale_down` (a calibration finding), and whose
  endpoint was proven deleted with no vanished id; any other E0 outcome needs another E0 run.
  E2-E4 also need the freeze, the latest E1 run completed with a settled bill and no
  `bound_check_failed` marker, and the latest E0 run on the account settled without one;
- **the preview gate holds**: every earlier run with a confirmed deletion has a counted bill read
  made at least 2 h after its last confirmed deletion, or a standing waiver, however long ago it
  ran. For a run with a completed job, a read that returned no bill records does not count. So
  each run starts at least 2 h after the previous run's deletion;
- **no stop-everything marker is unacknowledged**, on any account;
- **no other run is active**, on any account;
- **a failed pilot run is not repeated unchanged**: `plan` and `run` refuse an E1 run while any
  earlier E1 run with the same `PROTOCOL.md` SHA-256 and code hash has a `bound_check_failed` or
  `bill_below_floor` marker, acknowledged or not (for E0, any earlier E0 run on its account). A
  section-10 pilot amendment or a section-10 note naming a documented platform incident (either
  changes the SHA-256), or a harness fix (a new code hash), lifts the refusal; after the freeze,
  only a harness fix can;
- **for E2-E4, the attempt limit and the re-attempt order allow it** ("Re-attempts in E2-E4").

### One run

For one run, here E0 with schnell:

    bin/s2zb plan --arm E0 --model schnell
    bin/s2zb preflight --arm E0 --model schnell
    bin/s2zb run --arm E0 --model schnell --approve <token>

`plan` checks the process, the offline gates, the git tree and the handler's CPython 3.10
compile, then prints the schedule (or E0's hold), the endpoint body with env values redacted, the
projected worst case and expected spend, the teardown-drain reserve, the budget left, the status
of the arm gates and of the preview gate, the freeze status, the commit and code hash, and the
approval token with the exact `run` command. `preflight` is optional: it makes every live check
`run` makes and changes nothing on RunPod. `run` checks the gates again, reads the key, repeats
the live checks and asks you to type the arm, the model and the last 4 characters of the run id
(for run id `e0-schnell-20261207T094512Z`, type `E0 schnell 512Z`). Only then does it create the
endpoint, verify it, run the episodes (E0: the hold) and tear down; teardown always runs, after
errors and on SIGTERM, SIGHUP or Ctrl-C too.

E1-E4 wait 900 s after the endpoint was verified before episode 0 (the pre-stage wait), so the
image pre-pull stays out of the measured starts. `/status` is polled every second while a job
runs. The worker list is polled every 5 s within 2 minutes of a submit (in E0, also within 2
minutes of the verification) and through every gap of at most 120 s between an episode's last job
and the next submit; otherwise slow worker polls come at random intervals of 20 s to 40 s (mean
30 s, seeded from the run id and recorded in `run_start` as `slow_poll_seed`), so the slow cadence
cannot lock onto parked rows that flap with a fixed period (PROTOCOL 5.5).

Run every command in your own terminal, in your GUI login session, and type the confirmation
yourself, or start the run with `--standing` under your standing approval. Keep the Mac awake and the lid open during a run: the driver stops the system from
idling to sleep, but a closed lid can still sleep it, which stretches the idle gaps. The driver
flags every episode that a host sleep or a clock step affected.

### After every run

- **Bills.** Read them with `bin/s2zb bills --run <run_id>` at least 2 h after the run's last
  confirmed deletion (the preview, which the next run waits for), and again at least 24 h after
  it (the settled read; the arm gates need E0's and E1's). Each read is stored raw with its
  SHA-256, checked against the run's bound and, from 24 h on, against the floor, and may set a
  marker.
- **A THROTTLED row whose clock advanced.** When `run` ends, its closing summary lists this run's
  `throttled_advancing` entries, if it has any, with one line of advice: read this run's bill
  before the next run. Each entry is a row listed THROTTLED whose container clock advanced
  between two polls at least 40 s apart while it stayed listed THROTTLED (worker id, first and
  last such poll, and the clock's advance). Such a worker may have kept running, and billing,
  while listed THROTTLED. The spend bound counts it while its clock is up, but no stop rule sees
  it (PROTOCOL 6, Residual risks (a)), so it can use up an arm's cap without stopping the run.
  Before you plan the next run, read this run's bill at least 2 h after its deletion (the preview
  gate waits for that read anyway), look at what it billed next to the bound check that `bills`
  prints, and check with `status` what is left of the arm cap. In E0 and E1 each entry is also a
  pilot finding (PROTOCOL 7) and evidence for the freeze decision on such rows ("The pilot review:
  E0 and E1"). The summary goes to the terminal only, with no event or deviation of its own, and
  shows each worker's raw id, so you can find the worker in the console; for E0 and E1,
  `report --calibration` lists the same entries again, with neutral labels (`worker:1`,
  `worker:2`, ...) in place of the worker ids, in its printout and in `calibration.json`. If the
  summary says `throttled_advancing: not computed (<exception class>)`, the list could not be
  built; the run's outcome and exit status are unchanged.
- **A bill read under an identity mismatch.** If the account identity does not match the one
  recorded at run start (another account, or an account id that cannot be read: see
  `--accept-identity` in "Interrupted runs and unfinished teardowns"), `bills` still reads the
  bill and stores each read, under `data/bills/<account>/identity_mismatch/`, but such a read
  counts for nothing: it does not open the preview gate, settles nothing, never replaces a waiver
  and changes no commitment. It can still set a stop-everything marker from its own amounts (a
  failed bound check, a read below the floor, an hour-bucket alarm). The command says so and
  exits with status 1. Check the console, run
  `bin/s2zb teardown --run <run_id> --accept-identity --reason "<text>"`, then read the bill
  again. Until the identity matches or is accepted, `bills --waive` refuses (exit 2) before any
  bill read.
- **A commitment far above the bill.** Until a run's bill is settled, the run commits at least its
  observed bound, and the bound is cautious by design. In simulation, under a whole-run status
  fallback or a parked row stuck INITIALIZING with an up clock, an E3 run commits about $6.10
  against a bill of about $0.28. `status` prints each run's commitment next to its 2 h bill and
  whether that bill is settled. If an arm's committed spend is far above what it billed, with a
  run of that arm whose bill is read but not settled, wait for that run's 24 h read before the
  next run in that arm: only a settled bill releases a commitment. Otherwise the arm's
  later runs may not fit its cap: in that simulation, E3's second run stopped `spend_cap` and the
  next two were refused for budget.
- **Read earlier runs' bills between runs, not during one.** A marker that such a read sets stops
  the active run at its next marker check (reason `marker`). That stop does not count as an
  attempt, but the run's time and spend are lost.
- **Back up.** Copy `data/` and `private/` to separate encrypted storage with a SHA-256 manifest,
  for example to an encrypted volume:

      dest="/Volumes/<encrypted volume>/s2zb-$(date -u +%Y%m%dT%H%M%SZ)"
      mkdir -p "$dest" && cp -Rp data private "$dest"/
      (cd "$dest" && find data private -type f -print0 | xargs -0 shasum -a 256 > MANIFEST.sha256)

  Write the manifest into the backup, never into the repository (an untracked file outside
  `data/` and `private/` makes `plan` refuse); `shasum -a 256 -c MANIFEST.sha256` in the backup
  folder checks it later. Without the salt in `private/`, the public pseudonyms cannot be
  regenerated. Never restore `ledger.json` by itself, or without the ledger cross-checks that
  `plan`, `preflight` and `run` make: an older ledger could replay a used token. Restore `data/`
  and `private/` together from one backup, then read every run's bill again
  (`bin/s2zb bills --run <run_id>`): the cross-checks also refuse a ledger that lacks a stored
  bill read or a stop-everything marker that the runs' own files hold [AD135]. `git clean -X`
  deletes the whole dataset, because git ignores it.
- **Audit log.** Review RunPod's audit log for the run's time window.
- **After the last run:** `bin/s2zb status --live`, and `bin/s2zb bills --run <run_id>` for every
  run on every account; then a last audit-log review and a last backup.

### The pilot review: E0 and E1

After each E0 run and each E1 run, read `report --calibration` before the next step; after E1,
the Pilot section of `report`'s `tables.md` shows E1's values too. PROTOCOL section 7 ("Pilot
(E1) and calibration (E0)") says what each list means and which entries are pilot findings: the
rows listed THROTTLED whose clock advanced (`throttled_advancing`), the rows seen INITIALIZING with
a `startedAt` (`initializing_started`) and the rows that lost their container clock
(`clock_lost`). `clock_lost` lists every loss, one line per worker id and loss, with its kind: only
`lost_while_live` (the last poll with the clock listed the row RUNNING, IDLE or INITIALIZING with
an advancing clock) is a finding; `stop_pattern` (listed THROTTLED, or the clock frozen, before it
went null) is the routine stop [AD144]. Note each finding with its evidence for the confirmatory
freeze (Gate 0, item 13).
Two more checks:

- **A worker status the harness does not know.** If E0 or E1 stops `no_scale_down` before any job,
  and the run logged a `shape_novelty` deviation that names a worker status (a `deviation` event in
  its `events.jsonl` with `body_type` `worker_row` and the status in `field`; for E0,
  `report --calibration` also lists every status seen), that status is new to the harness. The
  harness treats any status outside the known set (INITIALIZING, IDLE, THROTTLED, RUNNING,
  UNHEALTHY) as awake, which is cautious by design, so a parked row shown in that status can stop
  every later run the same way. Record it and map it as a pilot amendment (PROTOCOL section 10)
  before going on.
- **The process-identity readings.** E1 is the first time the handler's Linux readings (`/proc`,
  CLOCK_BOOTTIME) run on a real worker, and the start labels and definition (b) rest on the
  process start they give (PROTOCOL 3.3, 3.6 and 3.7). Check that every E1 job output carries
  them, none null: `proc.boot_id`, `proc.proc_start_boot_s` and `proc.start_clock` (`boot_s`,
  `uptime_s`), and the same four readings in `job.pickup_identity`. Check also that every pickup
  mismatch has an explanation: `job.pickup_identity.mismatch` is `[]` when every check agreed and
  null when none could run, and a non-empty list marks a restored or cloned process
  (PROTOCOL 3.4), which a FlashBoot restore can explain on a resumed start but not on a warm job.
  A restore (a mismatch naming `boot_id`, `proc_start` or `boot_clock`) on a new-process start is
  priced from the re-read process start, never from the cached one [AD141].
  This prints both for each job of a run:

      uv run python - data/raw/<run_id>/events.jsonl <<'EOF'
      import json, sys
      for line in open(sys.argv[1], encoding="utf-8"):
          event = json.loads(line)
          output = event.get("output") if event.get("type") == "job_done" else None
          if not isinstance(output, dict):
              continue
          proc, job = output.get("proc") or {}, output.get("job") or {}
          start, pickup = proc.get("start_clock") or {}, job.get("pickup_identity") or {}
          readings = [proc.get("boot_id"), proc.get("proc_start_boot_s"), start.get("boot_s"),
                      start.get("uptime_s")]
          readings += [pickup.get(k) for k in ("boot_id", "proc_start_boot_s", "boot_s", "uptime_s")]
          verdict = "a reading is null" if None in readings else "readings present"
          print(event.get("job_seq"), verdict, "mismatch:", pickup.get("mismatch"))
      EOF

  A null reading, or a mismatch that nothing explains, is a pilot finding: fix its cause before the
  freeze, and record it with its evidence in PROTOCOL section 10.

### Re-attempts in E2-E4

Each E2-E4 arm and model gets at most 2 counted attempts; `plan` refuses a third. E0 and E1 have
no attempt limit, only their caps. An E2-E4 attempt that stopped for a listed cause is re-attempted
once, unless its projected worst case no longer fits the caps; the decision never depends on the
attempt's results. The listed causes:

- a harness defect fixed with a `DEVIATIONS.md` entry (PROTOCOL section 10 before the freeze), or
  a documented platform incident;
- a stop whose reason is `censored_twice` (the capacity stop), `throttled`, `pickup_stall`,
  `unhealthy`, `admit_denied`, `spend_cap`, `status_lost` or `marker`;
- a stop with reason `create_unknown` only when the create was proven absent (a stop detail that
  ends with "nothing was created");
- a stop with reason `error` only for a lost `/run` answer (a stop detail that ends with "the /run
  answer was lost").

For an attempt after the first, `plan` prints each earlier attempt's status, stop reason, stop
detail and whether it counts. A run stopped with reason `marker` whose markers all name other runs
does not count toward the limit; attempt numbers keep rising. Name each re-attempt's cause in a
`DEVIATIONS.md` entry, and commit it before `plan`.

Re-attempts come after the arm's first attempts: `plan` refuses an E2-E4 re-attempt while another
model of the arm has no counted attempt, unless that model's first attempt no longer fits the
caps, or you state that it cannot run. Commit the `DEVIATIONS.md` entry that records why it cannot
run first (the clean-tree check covers that commit), then:

    bin/s2zb plan --arm E2 --model qwen --cannot-run krea --reason "<why krea cannot run>"

`plan` prints the statement and does not verify it; the token binds it, `run_start` carries it
and the report lists it. The options come in pairs: the n-th `--reason` belongs to the n-th
`--cannot-run`. `plan` refuses a `--cannot-run` without a non-empty reason of its own, one that
names a model outside the arm or the planned model itself, and any `--cannot-run` for E0 or E1.
`plan` also prints the order in which the owed re-attempts should follow (the order their first
attempts ran). Each is made as soon as its gates allow; one that no longer fits the caps is not
made, and the report lists it (`reattempts_not_made`).

### Stop-everything markers and `ack`

The ledger holds stop-everything markers, set under its lock by: GPU charges in an hour bucket
that overlaps no job and no endpoint's lifecycle window (`hour_bucket_alarm`, found by `bills`,
and by preflight in the last 48 h of each earlier bench endpoint on the account); a balance drop
(`balance_drop`); a change in the production snapshot (`production_changed`); an unfinished
teardown (`teardown_incomplete`); a bill read that bills more than the run's observed bound +
max($0.005, 2% of it) (`bound_check_failed`); and a read at least 24 h after the run's last
confirmed deletion that falls below the floor (`bill_below_floor`). An hour bucket that any marker
already covers, acknowledged or not, never sets another, and each run gets at most one marker of
each of the last two reasons. While any marker is unacknowledged, `plan`, `preflight` and `run`
refuse on every account, and a running run stops at its next marker check. Each new marker also
shows a macOS notification (arm, model and status only).

Check the console first, then acknowledge it:

    bin/s2zb ack --marker <id> --reason "<text>"

For `bound_check_failed` and `bill_below_floor`, write the cause down first and cite it in the
reason: a section-10 pilot amendment before the freeze, a `DEVIATIONS.md` entry after it. An
acknowledged `bound_check_failed` marker still fails the arm gates while its run is the latest E0
or E1 run, and both reasons still block an unchanged repeat of a pilot run.

### When a bill cannot be read: waivers

The preview gate waits for a counted read of every earlier run. When a run's bill cannot be read,
you can waive it:

    bin/s2zb bills --run <run_id> --waive --reason "<text>"

The command reads the bill itself. It records a waiver only when this read fails, at least 2 h
after the run's last confirmed deletion (an error answer, including the harness's own refusal of
a malformed bill; a transport failure; or a throttled read, whether RunPod refused it with 429 or
the client held it for RunPod's rate limit and never sent it), or when, for a run with a completed
job, it returns no bill records at least 24 h after that deletion. An empty read before 24 h is
not a failure (the charges may not have posted yet), so it cannot be waived yet; when no read
qualifies, nothing is recorded and the command says so. It refuses (exit 2) before any read when
the reason is empty, the run has no confirmed deletion, less than 2 h have passed since it, a
waiver of the run still stands, or the run already has a counted read made at least 2 h after the
deletion (the preview gate is then open already). It also refuses (exit 2), before any bill read,
while the account identity does not match ("After every run").

**A bill that stays empty.** For a run with a completed job, a read at least 24 h after the
deletion that returns no records sets the run's `bill_below_floor` marker, which refuses every
later run until you acknowledge it. The way out, in this order: check the console; write the cause
down (a section-10 pilot amendment before the freeze, a `DEVIATIONS.md` entry after it) and commit
it; `ack` the marker, citing it; then `bills --run <run_id> --waive --reason "<text>"`, whose own
read is empty again and qualifies. `bills --waive` does not check that the marker is
acknowledged, but `plan`, `preflight` and `run` refuse until it is.

A waiver:
- opens the preview gate for the deletion it was made after, and only that one: an endpoint
  re-opened and deleted again needs a new read or a new waiver;
- never lowers a commitment: until a counted read replaces it, a run that its own wrap-up
  finalised commits max(projected worst case, observed bound, billed), and a run that its own
  wrap-up did not finalise (a crash, or an unfinished teardown) keeps the worst-case formula;
- never settles the run, so a waived run cannot open the arm gates. A waiver on the latest E1 run
  leaves no room in E1's cap for another E1 run, and the waived run never opens the E2 gate;
  before the freeze, the way forward is a section-10 pilot amendment with its evidence, or a later
  counted read.

The reasons you give to `bills --waive`, `teardown --accept-identity`, `ack` and
`plan --cannot-run` go into the public export. Never put an account, an e-mail address, a person
or an id in them. A reason holding `@` (its full-width or small form included) is refused when you
type it, because the scanner would fail every export of that run on it: type it again without one.

### Interrupted runs and unfinished teardowns

`bin/s2zb teardown --run <run_id>` finishes the teardown of a run whose process died or whose
teardown did not finish; it is safe to repeat. Then `bin/s2zb status --live` shows whether any
bench endpoint is left. A run whose teardown did not finish prints this exact command, sets a
`teardown_incomplete` marker and stays active, blocking every other run, until each of its
endpoints is proven deleted.

- `--accept-vanished`: for an endpoint that answered 404 although no DELETE was sent to it. The
  command accepts it as deleted only after 3 complete lists over at least 10 minutes without it,
  and a second 404 at least 30 s after the first.
- `--accept-identity --reason "<text>"`: after an account-identity mismatch (another account, or a
  key that can no longer read the account id). Check the console first. The command records the
  current identity only while the account check passes in the same process (at least one of the
  account's own deny-listed endpoints is visible, and no other account's), logs your reason, and
  then proves deletion as usual. Once it has recorded that the id cannot be read, a later read
  that succeeds is a mismatch again: run it once more to record the hash.
- A bench endpoint that carries the run's name but that no state file recorded is never adopted:
  the command prints its name; delete it in the console.
- A run that died before its endpoint existed (killed or interrupted after it started, or its
  create proven absent) is closed by the command with nothing more committed: its commitment stops
  growing, and later runs are not blocked by it.
- An unresolved create: RunPod answered the create with an endpoint (201) that the harness refused
  to adopt, for example because RunPod stored the name in a form the harness does not expect. That
  endpoint is never deleted automatically. The run ends with a `teardown_incomplete` marker that
  names it, and the command reports it every time: check it in the console and delete it there,
  `ack` the marker, then run the command again. `bills` never reads that endpoint, and once the
  marker is acknowledged no commitment covers it: check its charges on the console's billing page
  and write them into the `ack` reason (PROTOCOL 6, residual (i)).
- A run whose own final ledger write failed (the console says "could not record the final status
  in the ledger"): its state file already says how it ended, and the command copies that status to
  the ledger, so the run stops counting as active. Until then every later preflight refuses.
- When the endpoint list after a teardown keeps failing, the comparison of your production
  endpoints with the run's snapshot is owed: the run ends with a `teardown_incomplete` marker, and
  the command makes the comparison.
- When the run's events file cannot be repaired or written (a full disk), the command still
  deletes the endpoint, but exits 1: free some space and run it again, so that it records what is
  missing.

### Deviations after the freeze: `DEVIATIONS.md`

Before the confirmatory freeze, PROTOCOL section 10 is the place for pilot amendments. From the
freeze on, `PROTOCOL.md` is never edited: every later deviation (its date, the reason, the arms and
runs affected, and each E2-E4 re-attempt's cause) is appended to `DEVIATIONS.md`, a tracked file at
the repository root. The freeze checks never hash it, but because it is tracked, `plan` refuses
until you commit each entry. The report records its SHA-256 (`code.deviations_sha256` in
`numbers.json`).

### Rehearsing offline with `simulate`

`simulate` runs the whole pipeline against a fake RunPod on a simulated clock: no key, no network,
no spend. One call takes several arms, in the order given, into one folder. After each run it
reads that run's bills once the simulated clock is 2 h past its deletion, so the preview gate and
the bill markers act as in real runs; after the last run it reads every run's bills at +24 h and
ends with one `report` over every run in the folder:

    uv run python -m s2zbench.driver simulate --arm E0,E1,E2,E3,E4 --seed 0 --data-dir "$(mktemp -d)"

Use a fresh folder every time: `simulate` refuses a folder that is not empty and any folder inside
the real `data/`. Without `--data-dir` it makes a fresh temporary folder and prints its path. C2
needs E2 and E3 in one folder, and a confirmatory C1 needs every confirmatory arm. Simulated runs
skip the freeze, arm-gate, provenance, pin and data-folder gates (each `run_start` names them in
`gates_skipped`); a simulated run that a marker or the preview gate refuses is reported as not
run, as a real one would be, and the call then exits 1. Simulated ids come from the seed and the
endpoint's name, and one call's runs take successive random draws, so they never share an id or a
draw. `--scenario NAME` picks a platform variant or a fault ("Simulator scenarios").

**Definition (a) can fail C1 in simulation, and that says nothing about RunPod.** The simulator
bills each worker run from two hidden constants, in definition (b)'s own form: from the process
start − `c_new` for a new process, and from the first pickup − `c_resumed` for a resumed one
(`Scenario` in `tests/fake_runpod.py`). (b) fits those constants, and in the stock scenario C1 (b)
passes. (a) estimates each billed start from the polls instead (the last `startedAt` seen before
pickup, else the first job's delayTime minus its pre-start time), which is not how the simulator
bills, so in simulation C1 (a) passes at some seeds and fails at others. Either result reflects the
simulator's billing model, not RunPod's, and says nothing about RunPod; only real bills can show
how (a) does there [AD150].

## Command reference

Every command is `bin/s2zb <command> [options]`; offline commands may also run as
`uv run python -m s2zbench.driver <command> [options]` from the repository root ("Running
commands"). `--help` after a command lists its options.

Global options, accepted before or after the command:

| Option | Default |
|---|---|
| `--plan PLAN` | `config/plan.toml` |
| `--private PRIVATE` | `private/private.toml` (`simulate`: `tests/fixtures/sim_private.toml`) |
| `--data-dir DATA_DIR` | `data` (`simulate`: a fresh temporary folder) |

Keyed commands accept only `config/plan.toml`, `private/private.toml` and the real `data/` folder,
compared by file identity.

| Command | Key | What it does |
|---|---|---|
| `init-private` | no | writes `private/private.toml` from the template with a fresh salt (mode 600); refuses to overwrite an existing file |
| `plan --arm X --model M [--cannot-run M2 --reason TEXT ...]` | no | the process checks (refusing on any problem), the offline gates, hardened-git provenance and the handler's CPython 3.10 compile and name check (no 3.11+ standard-library name [AD134]); then prints the schedule (or E0's hold), the redacted endpoint body, the projected worst case and expected spend in GPU-seconds (in USD at the worst rate an earlier run recorded; E0 expects 0.0 USD), the drain reserve, the budget left (committed spend now), the arm-gate and preview-gate status, the freeze status, for E2-E4 whether PROTOCOL section 7's Confirmatory subsection differs from the first E0 run's, the commit and code hash, and the approval token with the exact `run` command; stores the approval document in `data/state/approvals/`. Refuses an unchanged repeat of a failed pilot run and an E2-E4 re-attempt before the arm's first attempts. `--cannot-run M2 --reason TEXT` (repeatable, in pairs) states that M2's first attempt cannot run ("Re-attempts in E2-E4"); the reason goes into the public export, and the command prints that rule |
| `preflight --arm X --model M` | yes | the process, file and offline checks of `run` (no approval document; for E2-E4 the freeze files), then every live check: the ToS date, the account identity, the endpoint list and the account check (refusing on leftovers and on ids marked deleted that are still listed), no other active run, the worker quota, the GPU catalog (excluded types, the Blackwell rule, catalog prices printed next to the list prices and refused below half of them), the rates of every priced pool type and the worst-case rate, the spend-rate limit, the projected worst case plus the drain reserve against what is left of the arm and global caps, the balance against `production_reserve_usd`, the hourly bills of earlier bench endpoints over the last 48 h, and the clock offset (within 1.5 s); changes nothing on RunPod and saves no snapshot (it can set a stop-everything marker) |
| `run --arm X --model M --approve TOKEN [--standing]` | yes | refuses unless the token is the unused one for this run and every gate holds; reads the key; repeats preflight's live checks; asks for the typed confirmation on `/dev/tty` (with `--standing`: checks `config/standing-approval.toml` instead, before reading the key too); then creates the endpoint, verifies it, runs the episodes (E0: the hold) and tears down (always: after errors too, and on SIGTERM, SIGHUP or Ctrl-C) |
| `teardown --run RUN_ID [--accept-vanished] [--accept-identity --reason TEXT]` | yes | finishes a run's teardown: checks the account and its identity, resolves an unfinished create by its exact name, re-opens ids marked deleted that the list still shows, and tears down every endpoint not yet proven deleted; safe to repeat. `--accept-vanished` proves vanished ids gone; `--accept-identity` records the current account identity after a mismatch, only while the account check passes; its reason goes into the public export, and the command prints that rule |
| `status [--live]` | only with `--live` | runs, ledger totals and committed spend per arm and overall against the caps, active runs, unacknowledged markers (id, reason, account label, time), vanished ids per run and the runs whose waiver stands; with `--live`, per account in the private config, the account check and the bench endpoints still alive (leftovers flagged) |
| `bills --run RUN_ID [--waive --reason TEXT]` | yes | stores one hourly bill read per endpoint of the run, from 1 h before the run to now, with its SHA-256; records the GPU, total, CPU, disk and fee sums in the ledger (an empty read of a run with a completed job is stored but not recorded; a read made while the account identity does not match is stored under `identity_mismatch/` and counts for nothing: "After every run"); prints the bound check and whether the bill is settled; can set the `bound_check_failed`, `bill_below_floor` and `hour_bucket_alarm` markers. Never sends a PATCH or a DELETE. `--waive --reason TEXT` records a waiver ("When a bill cannot be read: waivers"), and refuses while the account identity does not match; the reason goes into the public export, and the command prints that rule |
| `ack --marker ID --reason TEXT` | no | acknowledges one stop-everything marker, once you have checked the console, and logs `marker_acked`, with your reason, in the marker's run; the reason goes into the public export, and the command prints that rule |
| `reconcile [--arm X]` | no | compares sessions with the stored bills (E0's bill reads left out, as the public export leaves them out [AD147]): without `--arm`, every confirmatory run in the data folder (scope `all`: E2, E3 and E4), written to `data/analysis/reconcile.json`; with `--arm X`, that arm's runs only, a single-arm preview (scope `arm:X`; `arm:E1` is a pilot preview) written to `reconcile-X.json`, and the console says it is a preview. It prints the scope, then one C1 line per start definition: passes, evaluable (or why not), judged endpoints in total and per arm, in-sample endpoints (reported, not judged), endpoints evaluated, the descriptive per-run count, how (b) was cross-fitted (folds and pooled fallbacks), and the crash-restart and unpriced groups left out with what they billed |
| `report [--calibration]` | no | the confirmatory reconcile (scope `all`, the same as `reconcile` without `--arm`) and its C1 summary, then `numbers.json`, `tables.md` and the figures (SVG and PDF) over the same runs, under `data/analysis/`; E0 is left out, its bill reads included [AD147], and E1 appears only in the Pilot section. With `--calibration`, only the calibration summary of the E0 runs and E1's pilot calibration values, printed and written to `calibration.json` |
| `simulate --arm X[,Y...] [--model M] [--scenario NAME] [--seed N] [--data-dir D]` | no | the whole pipeline against the simulated RunPod in `tests/fake_runpod.py` on a simulated clock, for the listed arms in the given order and each arm's models in plan order (only `M` with `--model`): approval documents built in the process (no git), each run, `teardown --run`, a bill read of each run 2 h after its deletion, bills at +24 h for every run, then one `report` over every run in the folder. Never reads a key or touches the network. The folder must be absent or empty and outside `data/`; `--seed` defaults to 0 |

Exit status: 0 success, 1 failed, 2 refused. Per command:

| Command | Exit codes |
|---|---|
| `init-private` | 0 written; 2 refused |
| `plan` | 0 token printed; 2 refused (also a `--cannot-run` without a non-empty `--reason` of its own, for a model outside the arm or the planned model itself, or for E0 or E1) |
| `preflight` | 0 passed; 1 a live check failed; 2 refused before the key |
| `run` | 0 completed; 1 stopped, error, teardown incomplete or preflight failed; 2 refused before the ledger transaction |
| `teardown` | 0 every endpoint proven deleted; 1 not finished (vanished ids left, an own-name leftover, a failed step); 2 refused (lock held, pins, process; `--accept-identity` without a reason, or while `account_guard` refuses) |
| `status` | 0; 1 with `--live` when an account check failed |
| `bills` | 0 stored, no alarm; 1 an alarm, a new marker or a failed read (with `--waive`, the waiver is then recorded; a qualifying empty read counts as failed here), or an account identity that does not match (the read is stored but counts for nothing); 2 refused (lock held, pins, process; an unmet `--waive` precondition: an empty reason, no confirmed deletion, now < d + `BILL_SETTLE_S`, a waiver that still stands, a counted read made at least `BILL_SETTLE_S` after d, or an account identity that does not match) |
| `ack` | 0 acknowledged; 2 refused (unknown or acknowledged id, empty reason, lock held) |
| `reconcile` | 0 written; 1 no sessions; 2 refused (simulate flags) |
| `report` | 0 written; 1 nothing to report (no E0/E1 run for `--calibration`); 2 refused (simulate flags) |
| `simulate` | 0 every simulated run completed; 1 otherwise; 2 refused (data folder, arm list or model) |

Here d is the run's last confirmed deletion, `BILL_SETTLE_S` is 2 h, and `account_guard` is the
account check. A usage error (an unknown option or a missing argument) also exits 2.

For E2-E4, the harness reads the frozen SHA-256 of PROTOCOL.md from the first word of
`data/PROTOCOL.sha256`: the bare 64 hex characters (as Gate 0, item 13 writes them) or the whole
`shasum -a 256 PROTOCOL.md` line.

### Simulator scenarios

`--scenario NAME` picks one of the named scenarios that `tests/fake_runpod.py` defines
(ARCHITECTURE.md, "Named scenarios"):

- mixtures: `default` (the default), `all_cold`, `flashboot_resumes`, `capacity`, `cold_pull`,
  `unhealthy_restart`, `storm_over_resumes` (`flashboot_resumes` under `storm_429`'s storm, which
  leaves a resumed start's gap unobserved);
- one fault each: `create_timeout`, `storm_429`, `burst_5xx`, `cuda_fault`, `startup_failure`,
  `refusal`, `crash_loop`, `excluded_gpu`, `parked_on_excluded`, `unpriced_excluded`,
  `no_scale_down`, `slow_drain`, `ttl_expiry`;
- container clocks and pre-staging: `clock_absent`, `clock_on_parked`, `uptime_lag_60`,
  `prestage_clock`, `prestage_brief_idle`, `prestage_billed_clock`, `prestage_billed_no_clock`,
  `stuck_initializing`, `stuck_initializing_no_clock`, `pull_billed`, `pull_billed_no_clock`,
  `boot_initializing`, `boot_throttled`, `boot_idle`;
- workers that stay up or crash: `no_scale_down_idle`, `no_scale_down_throttled`,
  `no_scale_down_no_clock`, `no_scale_down_idle_no_clock`, `no_scale_down_throttled_no_clock`,
  `keep_alive_idle_no_clock`, `keep_alive_idle_no_clock_300`, `kept_alive_idle_clock`,
  `c_new_high`, `crash_unhealthy_10`, `crash_unhealthy_60`, `crash_running_10`,
  `crash_running_60`, `crash_throttled_10`, `crash_throttled_60`, `crash_flapping_10`,
  `crash_flapping_60`, `crash_throttled_no_clock`;
- status and response shapes: `status_fallback`, `status_fallback_hourly`, `unknown_status`,
  `novel_shapes`, `catalog_paginated`, `date_offset`, `prejob_restore`;
- jobs and teardown: `run_timeout`, `hung_job`, `cancel_ignored`, `patch_4xx`, `patch_5xx`,
  `delete_5xx`, `teardown_unfinished` (meant for `--arm E1` alone), `mixed_outage`, `latency`;
- bills: `disk_charges`, `cpu_fee_charges`, `idle_disk`, `bill_delay_3h`, `empty_bill` (in the
  last two, a run's bill reads leave the preview gate closed, so the call's later runs are refused
  and it exits 1, by design);
- client clock: `clock_step_back`, `sleep_last_job`;
- capacity waits while parked rows rotate with a fixed 30 s period: `capacity_cycle`,
  `censored_cycle`, `capacity_cycle_parked`, `censored_cycle_parked`,
  `capacity_cycle_parked_started`, `censored_cycle_parked_started`;
- the pilot's rows (PROTOCOL section 10): `pilot_rows`, `pilot_rows_cold`, `resume_uptime_carried`,
  and steady IDLE's own case, `keep_alive_idle_absent_300` and `no_scale_down_idle_absent`.

## Data layout and what is private

| Path | Holds | Status |
|---|---|---|
| `bin/s2zb` | the launcher for every command | tracked; part of the code hash |
| `config/plan.toml` | the experiment plan: arms, prompts, GPU pools, pre-registered bounds, global settings | public |
| `config/private.example.toml` | template for the private config | public |
| `DEVIATIONS.md` | every deviation after the confirmatory freeze | tracked; public |
| `private/private.toml` | ToS date, salt, Keychain item names, endpoint deny-lists, Docker namespaces, registry credential ids, money settings, image references | private |
| `private/snapshots/<run_id>.json` | the production endpoint snapshot taken before each run | private |
| `data/raw/<run_id>/events.jsonl` | every observation of one run, one JSON object per line (a torn last line is moved to `events.jsonl.torn` under the run lock) | private |
| `data/raw/<run_id>/api.jsonl` | one line per API attempt: method, path, status, time; never bodies | private |
| `data/bills/<account>/<read_id>.json` | each billing read, the response stored exactly as received, with its SHA-256 | private |
| `data/bills/<account>/identity_mismatch/<read_id>.json` | a billing read made while the account identity did not match the one recorded at run start: the same format plus `"identity_ok": false`, kept for the record; it counts for nothing, and the export leaves it out | private |
| `data/state/runs/<run_id>.json` | the endpoints a run created, sent DELETEs to, deleted or saw vanish, and its account-identity hash: the allow-list | private |
| `data/state/runs/<run_id>.lock` | the run's lock | private |
| `data/state/runs/closed/<run_id>.json` | planned states closed without a ledger record | private |
| `data/state/approvals/<token>.json` | the approval document each token hashes (it holds the private image reference) | private |
| `data/state/ledger.json` | projected, observed and billed spend per run, waivers, used tokens, stop-everything markers and the freeze record | private |
| `data/PROTOCOL.sha256` | the frozen PROTOCOL.md's SHA-256, written at the freeze | local; not committed |
| `data/analysis/` | `numbers.json`, `tables.md`, figures, `reconcile.json` and `calibration.json` | git-ignored; scan before sharing |
| `data/public/` | the sanitised export and its manifest | publishable once the scan is clean |

Never copy the private folders anywhere public: they hold raw RunPod ids that identify your
account. Keep the salt private too, and do not change it once you have published, because a new
salt gives every id a new pseudonym. Back up `data/` and `private/` after every run ("After every
run").

## Reading the outputs

- **`events.jsonl`** lists one event per line in order (`seq`), each with `type`, `t_wall`,
  `t_mono` and `run_id`. The main types are `run_start` (settings, rates, bounds, caps, code hash
  and commit, freeze, `slow_poll_seed`, `cannot_run`, `confirmation`), `endpoint_created`, `endpoint_verified`,
  `gap`, `submit_intent`, `submit`, `submit_refused`, `status`, `job_done` (RunPod's timings plus
  the handler's output), `workers` (every worker poll, failed and throttled ones included),
  `spend`, `deviation`, `marker`, `stop`, `teardown`, `endpoint_deleted`, `recovery_start` and
  `run_end`. A `spend` event carries both terms of the bound, the rounding, the credit and the
  drain reserve, so a refused job can be rebuilt from it; the last one of a run says
  `final: true` and holds the figure after teardown. `teardown --run` writes a `recovery_start`
  event first; every reader then uses only the events before it, except the deletions, the
  markers, the settled-bill floor and the deviation counts. The hour alarm's job windows take a
  deletion only from before it, so the hours between a crash and `teardown --run` stay watched. A `stop` names one reason:
  `spend_cap`, `admit_denied`, `balance_drop`, `consecutive_failures`, `fatal_failure`,
  `unhealthy`, `censored_twice`, `throttled`, `unexpected_gpu`, `no_scale_down`, `verify_failed`,
  `create_unknown`, `signal`, `error`, `pickup_stall`, `status_lost`, `cancel_failed`,
  `handler_mismatch` or `marker`.
- **The handler's output** (schema `s2zb.job.v2`) has four parts: `proc` (which process served
  the job, with its start-up clock reading), `startup` (the start-up phases, on a process's first
  job only), `job` (timings, peak GPU memory, the image's hash, and the process identity re-read
  at pickup, whose `mismatch` list marks a restored or cloned process) and `failure`. `failure` is
  null on success. When set, it names the type (`bad_input`, `refused`, `startup_failed`,
  `cuda_fault`, `cuda_oom`, `process_faulted`, `exception`, `unsupported_kind`, `not_ready` or
  `handler_bug`), the stage and a short message with environment values masked. A failed job
  still shows as completed on RunPod's side, so its timings are kept. A `cuda_fault` or `cuda_oom`
  output also asks RunPod to refresh the worker (`refresh_worker`); the runpod SDK usually removes
  that key before RunPod stores the output.
- **`report`** writes `numbers.json` (schema `s2zb.numbers.v5`), `tables.md` and figures: C1
  (billing accuracy), C2 (FlashBoot), the descriptive tables of PROTOCOL section 7, warm-time
  ECDFs, start-up phase bars and start-regime shares by gap. E0 is left out. E1 appears only in
  the Pilot section: per start, the serving worker's statuses and container-clock fields, each
  window poll's decision, the observed uptime lag and refresh period, THROTTLED rows whose clock
  advanced, rows seen INITIALIZING with a `startedAt`, rows that lost their container clock, the
  bill against the bound, and the warm times marked as pilot values. `numbers.json` also lists
  the plan's pairs that never ran (`not_run`), every run's start time and attempt, the re-attempts
  not made, the `--cannot-run` statements, and the code hashes: at the frozen tag and now, the
  analysis files that changed, the SHA-256 of `DEVIATIONS.md`, every freeze, and the
  Confirmatory-subsection hashes.
  `report --calibration` summarises each E0 run (statuses and fields seen per row, pre-staging
  time, the refresh period of `uptimeSeconds`, THROTTLED rows whose clock advanced, rows seen
  INITIALIZING with a `startedAt`, rows that lost their container clock, any charge and the
  charges inside its lifecycle window, the bill shape, the non-GPU components) and lists every E0
  run that started with its stop reason.
- **C1** is decided per endpoint over its judged bucket groups: |billed − predicted| ≤ max(1% ×
  billed, 1 s × the worker runs in those groups), in seconds at the catalog rate (billed seconds =
  `gpuAmount` ÷ the catalog rate of the GPU type). Only `report`'s reconcile over every E2, E3 and
  E4 endpoint (scope `all`) is the confirmatory C1; E0 and E1 never enter it or any fit, and
  `reconcile --arm X` is a preview and says so.
  - Definition (b), the confirmatory one, is cross-fitted: each endpoint is predicted with
    constants fitted on the bills of the other endpoints. A fold's constant for a start kind (new
    process or resumed) must rest on at least 5 sessions of that kind from at least 2 other
    endpoints; otherwise the fold takes the pooled constant and is marked, and an endpoint whose
    fold is marked for a kind among its own sessions is scored in-sample: reported, not judged.
    Definition (a) has no fitted constant and is descriptive.
  - Bucket groups that hold a crash restart (an UNHEALTHY_RESTART start, or the serving worker
    seen UNHEALTHY), or a session the model cannot price (for example one whose start is
    UNLABELLED), are left out of C1 and of the fit. Both are counted and their billed amount is
    reported, and crash groups are also scored descriptively. With 60 s gaps each E2 or E4
    endpoint is a single bucket group, so one such start takes the whole endpoint out.
  - C1 is not evaluable while any endpoint in scope belongs to a run whose bill is not settled;
    the reason names the endpoint. Otherwise it is evaluable when at least one of E2, E3 and E4
    ran and each of them that ran keeps at least 2 judged endpoints, and it passes when every
    judged endpoint passes (`passes` is null when C1 is not evaluable, with the reasons beside it).
  - Also descriptive: each endpoint's leave-one-endpoint-out influence (for every endpoint in C1's
    scope, judged or not, each C1 verdict recomputed with that endpoint's sessions left out of
    every fold and of the judged set, and whether it flips; the verdicts are (b), (a) scored the
    same way, and the within-GPU check); whether each endpoint's 24 h read revised its 2 h read;
    the fitted price scale; the pooled constants; (b) cross-fitted within each GPU type; the
    per-run check (2 s per worker run, where a bucket group holds a single worker run); an OLS fit
    with bootstrap CIs; and COLD_PULL sessions scored with their pull billed.
- **Start labels** (PROTOCOL 3.6) are WARM, KEPT_ALIVE, RESUMED, PRE_STARTED, COLD_PULL,
  UNHEALTHY_RESTART, COLD_CACHED and UNLABELLED, with the modifiers CAPACITY_WAIT and
  UNEXPLAINED_DELAY. Only successful polls that are not status-unreliable count as evidence. When
  a job's process had served a job before and the gap exceeded the idle timeout + 2 s, the polls
  after the idle timeout + 2 s and before the pickup decide (the window polls): first by the
  serving worker's container clock (a fresh clock past its due stop on a row not listed THROTTLED
  means kept alive; a frozen clock, or any clock on a row listed THROTTLED, means scaled down; a
  resumed container's clock, which lies ahead of the poll, gives no time [AD160]),
  then by a lost clock (scaled down), then by status (RUNNING means kept alive; THROTTLED,
  INITIALIZING, UNHEALTHY or not listed means scaled down; IDLE decides nothing). KEPT_ALIVE needs
  no window poll deciding scaled down and at least one before the submit deciding kept alive; the
  billing model charges such a gap in full, and C2 leaves these starts out. RESUMED needs one
  window poll deciding scaled down. Otherwise the start is UNLABELLED (`scale_down_unobserved`).
  COLD_PULL needs the serving worker INITIALIZING in at least 4 consecutive polls that span 60 s
  and end before the process start. A new process needs polls between submit and pickup to rule
  out a pull or a crash, or it is UNLABELLED too. `numbers.json` counts UNLABELLED jobs by reason
  and arm (`status_unreliable` and `no_pickup` among them), and lists the starts that no worker
  ever picked up next to the CAPACITY_WAIT counts, with their waits as lower bounds.
- **Deviations** (`deviation` events) record what did not go to plan without stopping the run, for
  example `gap_tolerance`, `host_sleep`, `clock_step`, `gpu_outside_allowed` (a parked row on an
  excluded GPU type), `cuda_fault_pause`, `status_unreliable`, `shape_novelty` (a new field or
  worker status in a RunPod answer), `vanished` and `refresh_worker`. Your own commands add some:
  `marker_acked` (from `ack`), `bill_waived` (from `bills --waive`) and `account_mismatch` (from
  `teardown --accept-identity`), each with your reason.

## The public export and the scanner

`uv run python -m s2zbench.sanitize export` reads every `data/raw/<run_id>/events.jsonl`, the
bills, the run state and the ledger, and writes `data/public/`:

- each event is rebuilt from the allow-list of its type, applied at every depth; unknown keys are
  dropped and counted in the manifest, and E0's runs are left out;
- endpoint, worker, job, template, process and boot ids become `<kind>-<10 hex digits>`, an
  HMAC-SHA256 keyed with your salt (for example `ep-3f9c0a12b4`). The same id always gets the same
  pseudonym, so joins still work. `gpu_uuid_hash` is re-keyed with the salt, and `pid1_cmdline`
  keeps only the name of its program;
- approval tokens, body hashes and the endpoint object returned at creation are dropped, and so is
  every file in a run folder other than `events.jsonl`, the API log included;
- image references and digests become model keys; home-folder paths become `<local>/<file name>`;
- the detail of a `balance_drop` stop or marker is a fixed text without amounts (the run records
  it that way, and the amounts are printed on the console only): the account's balance drop
  includes your production spending, and the limit would give away `production_spend_usd_per_h`;
- each bill keeps `read_wall`, `run_id`, `endpoint_ids`, `query` and `response` (now a parsed,
  allow-listed JSON object), with ids pseudonymised, plus `raw_response_sha256`, a salted hash of
  the raw response's hash;
- only counted bill reads are exported: a read made while the account identity did not match
  (stored under `data/bills/<account>/identity_mismatch/`, "After every run") counts for nothing
  and is left out, and so is any other file below `data/bills/` that is not
  `data/bills/<account>/<read>.json`. The manifest counts each such file outside E0 under
  `dropped["bill"]`, as `(read under an identity mismatch)` or `(file outside bills/<account>/)`.
  The export still checks these files like every other stored read, so a bad one stops the export
  (for example one with an endpoint id the harness did not create, a response that does not match
  its hash, or an `identity_ok` that is neither true nor false);
- `manifest.json` (schema `s2zb.public.v3`) records the SHA-256 of every file, the dropped keys
  and files, two facts from outside the exported runs (the exported runs whose bills are settled,
  and the first E0 run's Confirmatory-subsection hash), and `torn`: how many torn event-log tails
  the exported runs have (the `.torn` sidecars and the fragments moved into them, overall and per
  run), counted from the private data, because the sidecars are not exported. With these, `report`
  over the export reproduces `numbers.json` exactly, list order included.

The export refuses, writing nothing, if a deny-listed id appears as a bench id, or if any
endpoint id in the events or bills is not one a run state file records as created by the
harness. Then it scans its own output. If any identifier remains, it writes nothing, leaves an
earlier export untouched, and lists each finding by file, line and kind, with the value masked.
It builds the export inside `data/state/`, which git ignores, so an interrupted export leaves
nothing that git could pick up. Exit status 0 means clean, 1 findings, 2 a usage, configuration
or allow-list problem.

Scan anything else before you share it, such as report tables, figures or notes:

    uv run python -m s2zbench.sanitize scan <file-or-folder> [...]

It flags the values from `private/private.toml` (endpoint ids, registry credential ids, image
references and digests, Docker namespaces, the salt); by pattern, e-mail addresses, home-folder
paths, Cloudflare Worker hostnames, API-key-shaped tokens, RunPod secret references and RunPod
user ids; every raw id recorded in the state files, events and bills; and an `@` in a
`deviation` event's detail or a `run_start` event's `cannot_run` reason, where the reasons you
type into `ack`, `bills --waive`, `teardown --accept-identity` and `plan --cannot-run` go (those
commands refuse such a reason when you type it; in report tables the scan does not look for `@`).

## Licence

The code is under the MIT licence, the text and the data are under CC BY 4.0. See `LICENSE` and
`LICENSE-CC-BY-4.0.md` in the folder above this one.

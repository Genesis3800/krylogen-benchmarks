# Cold starts and the bill

Protocol, data and code for the paper *Cold Starts and the Bill: A Pre-Registered Measurement of Image Generation on Runpod Serverless* ([doi.org/10.5281/zenodo.25345224](https://doi.org/10.5281/zenodo.25345224)).

A serverless GPU platform stops charging once an app's workers have stopped, but the next request may have to wait, and pay, for a cold start. This study measured the wait and the bill on Runpod Serverless from a customer's account: 512 images, four models, two GPU types, December 2026.

## What it found

| Question | Answer |
|---|---|
| Does FlashBoot, Runpod's fast restart, help after a short pause? | Yes. After one idle minute, 14 of 16 starts resumed a stopped worker, against 0 of 36 without FlashBoot. The median wait until work began was 2 s instead of 29 s. After an idle hour, only 2 of 12 resumed. |
| Can a customer work out the bill? | Not with the formula registered in advance. It had to predict every endpoint's GPU charge to within 1%, or 1 s per worker run, and did so for 8 of 12 endpoints. |
| What do the bills follow? | A simpler rule gives all 12 to within 0.3%. It charges the hourly price from the worker start that Runpod reports to the end of the 5 s idle timeout after the last job. It had fitted two pilot bills before, but was not a registered test, so it still needs one on new bills. |
| Is the faster GPU cheaper? | It depends on the images per start. Counting only the work itself, the L40S made images up to 21% cheaper than the A40. By the simpler rule, it would have cost up to 42% more for a single image after a fresh start. |

## What is here

| Path | Content |
|---|---|
| [`paper/`](paper) | The paper, its supplement, and the LaTeX source of both |
| [`PROTOCOL.md`](PROTOCOL.md) | The protocol, frozen and [published](https://github.com/Genesis3800/krylogen-benchmarks/releases/tag/protocol-v1.0) on 11 December 2026, eight hours before the first main run |
| [`data/`](data) | The event logs of the 12 main runs and the 2 pilot runs, and Runpod's bills, described in [`data/README.md`](data/README.md) |
| [`results/`](results) | The output of the registered analysis (start with [`tables.md`](results/tables.md)) and of the exploratory analysis (`exploratory.json`) |
| [`analysis/`](analysis) | The exploratory analysis, the paper's figures, and the check of the numbers in its text |
| [`harness/`](harness) | The program that ran the study, with the registered analysis and [`DEVIATIONS.md`](harness/DEVIATIONS.md) |
| [`protocol-v0.5/`](protocol-v0.5) | The version of the protocol that covered the calibration run and the first pilot run |

## Check the numbers

This needs macOS or Linux (on Windows, WSL), Python 3.12 or later and [uv](https://docs.astral.sh/uv/). It needs no Runpod account and no key.

```sh
uv run --project harness python verify.py
```

The first run downloads NumPy, SciPy and Matplotlib in the versions that the study used. The script then repeats the whole analysis from `data/` in a temporary folder, and compares it with `results/`, with the numbers in the paper, and with its supplement. It reads the LaTeX sources, and does not compare the drawn figures or the PDF files. It takes less than a minute.

To repeat one part and keep its output, work in a copy, because the last two overwrite published files: the registered analysis (written to `data/analysis/`), the exploratory analysis (to `results/exploratory.json`), and the figures and Table 2 (to `paper/`).

```sh
(cd harness && uv run python -m s2zbench.driver report --data-dir ../data)
uv run --project harness python analysis/explore.py
uv run --project harness python analysis/paper_assets.py
```

The first command prints some lines that begin with `warning: process check`. They concern the protection of API keys during a real run, and do not matter here.

## Repeat the study

The operator's guide is [`harness/README.md`](harness/README.md). You need a Runpod account, a Mac (the keys are kept in the macOS Keychain), and container images of your own, because KryloGen's are not part of this release. [`harness/ARCHITECTURE.md`](harness/ARCHITECTURE.md), under "Production modules", describes the two Python modules that an image has to provide. New runs cost money. This one cost $9.00.

## What was changed for publication

- **Data.** Codes replace the ids of endpoints, workers, jobs, hosts and processes. The logs keep only the fields on a fixed list. Three more fields, which no analysis uses, were removed afterwards. `data/manifest.json` names and counts everything that was dropped.
- **Code.** The program is the one that made the 12 main runs and the second pilot run. The first pilot run used an earlier version, which is not included. Every main run recorded the SHA-256 of the code files that it used, and `verify.py` compares them with the files here. Six other files differ from the author's copy in small ways: the licence section of the harness's README, three lines of `ARCHITECTURE.md`, and four test files, where names and example values were made neutral.
- **History.** The author's working repository is not public, so the commit ids in the logs cannot be looked up.

## Licences

The code (`harness/`, `analysis/`, `verify.py`) is under the [MIT licence](LICENSE). The data, the results, the paper and the other texts (files ending in `.md`, also those in `harness/`) are under [CC BY 4.0](LICENSE-CC-BY-4.0.md).

## Use of AI

The author initiated and funded this study, set its limits, approved all runs, shaped and checked the paper, and is responsible for all of it. They used Claude for design, code, runs, analysis and drafting, and Codex for review.

## Citation

Please cite the paper ([doi.org/10.5281/zenodo.25345224](https://doi.org/10.5281/zenodo.25345224)). [`CITATION.cff`](CITATION.cff) holds the details of the paper and of this dataset ([doi.org/10.5281/zenodo.25345329](https://doi.org/10.5281/zenodo.25345329)).

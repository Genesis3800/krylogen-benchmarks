"""Repeat the analysis from the raw data and compare it with the published numbers.

Run:  uv run --project harness python verify.py

It needs no account and no key, and it changes none of the published files. It checks that
  1. every data file is the one that data/manifest.json lists;
  2. both protocols are the published ones, and the code is what every main run recorded;
  3. the registered analysis gives results/numbers.json, reconcile.json and tables.md;
  4. the exploratory analysis gives results/exploratory.json and the rows of the paper's Table 2;
  5. the paper, the tables and sentences of its supplement, and README.md state those numbers.
It does not compare the drawn figures or the PDF files.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.dont_write_bytecode = True

import check_paper  # noqa: E402
import explore  # noqa: E402
import paper_assets  # noqa: E402

PROTOCOL_V1 = "179f613c0d9f05f09c41e307a1c6ac82b2e0785d8f9ac886584f622c78592e94"
PROTOCOL_V05 = "668a7567c4fad93e1e6e20719f30a032672b270421b46326edd0f34b60ce884f"


def sha256(path: Path) -> str | None:
    """The file's SHA-256, or None if there is no such file."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def differences(new, published, where: str = "") -> list[str]:
    """Where two JSON values differ. Numbers may differ by one part in a million, or by 1e-12."""
    if isinstance(new, dict) and isinstance(published, dict):
        if new.keys() != published.keys():
            return [f"{where}: different keys"]
        return [d for key in new for d in differences(new[key], published[key], f"{where}/{key}")]
    if isinstance(new, list) and isinstance(published, list):
        if len(new) != len(published):
            return [f"{where}: different lengths"]
        return [d for i, pair in enumerate(zip(new, published)) for d in differences(*pair, f"{where}/{i}")]
    if isinstance(new, float) or isinstance(published, float):
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (new, published))
        if numbers and math.isclose(new, published, rel_tol=1e-6, abs_tol=1e-12):
            return []
    return [] if new == published else [f"{where}: {new!r} instead of {published!r}"]


def check_data() -> list[str]:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    return [f"data/{entry['path']} has changed or is missing" for entry in manifest["files"]
            if sha256(ROOT / "data" / entry["path"]) != entry["sha256"]]


def check_code() -> list[str]:
    protocols = {"PROTOCOL.md": PROTOCOL_V1, "harness/PROTOCOL.md": PROTOCOL_V1,
                 "protocol-v0.5/PROTOCOL.md": PROTOCOL_V05}
    problems = [f"{path} is not the published protocol" for path, published in protocols.items()
                if sha256(ROOT / path) != published]
    for log in sorted((ROOT / "data" / "runs").glob("e[234]-*/events.jsonl")):
        with open(log) as lines:
            start = json.loads(next(lines))
        if start["protocol_sha256"] != PROTOCOL_V1:
            problems.append(f"{log.parent.name} ran under another protocol")
        for name, recorded in {**start["code_files"], "config/plan.toml": start["plan_sha256"]}.items():
            if sha256(ROOT / "harness" / name) != recorded:
                problems.append(f"harness/{name} is not the file that {log.parent.name} recorded")
    return problems


def check_registered(scratch: Path) -> list[str]:
    data = scratch / "data"
    shutil.copytree(ROOT / "data", data)
    run = subprocess.run(
        [sys.executable, "-B", "-m", "s2zbench.driver", "report", "--data-dir", str(data)],
        cwd=ROOT / "harness", capture_output=True, text=True,
    )
    if run.returncode != 0:
        return [f"the analysis stopped with status {run.returncode}: {run.stderr.strip()[-500:]}"]
    problems = []
    for name in ("numbers.json", "reconcile.json"):
        new = json.loads((data / "analysis" / name).read_text())
        published = json.loads((ROOT / "results" / name).read_text())
        problems += [f"{name}{difference}" for difference in differences(new, published)]
    if (data / "analysis" / "tables.md").read_text() != (ROOT / "results" / "tables.md").read_text():
        problems.append("tables.md differs")
    return problems


def check_exploratory() -> list[str]:
    reconcile = json.loads((ROOT / "results" / "reconcile.json").read_text())
    published = json.loads((ROOT / "results" / "exploratory.json").read_text())
    problems = differences(explore.rounded(explore.compute(ROOT / "data", reconcile)), published)
    if paper_assets.table_2(published) != (ROOT / "paper" / "table2-rows.tex").read_text():
        problems.append("Table 2 of the paper differs")
    return problems


def problems_found_by(check) -> list[str]:
    """What a check reports. A check that cannot finish, for lack of a file, is a problem too."""
    try:
        return check()
    except (OSError, ValueError, LookupError, StopIteration) as error:
        return [f"the check could not finish: {error!r}"]


def main() -> int:
    failed = 0
    with tempfile.TemporaryDirectory() as scratch:
        for title, check in (
            ("Data: every file matches the manifest", check_data),
            ("Protocol and code: as frozen, and as every main run recorded", check_code),
            ("Registered analysis: same numbers from the raw data", lambda: check_registered(Path(scratch))),
            ("Exploratory analysis: same numbers from the raw data", check_exploratory),
            ("Paper, supplement and README: the texts state these numbers",
             check_paper.check),
        ):
            problems = problems_found_by(check)
            failed += bool(problems)
            print(f"{'FAILED' if problems else 'ok':7s}{title}", flush=True)
            for problem in problems[:10]:
                print(f"         {problem}")
            if len(problems) > 10:
                print(f"         and {len(problems) - 10} more")
    print("Everything agrees." if not failed else f"{failed} of 5 checks failed.")
    return min(failed, 1)


if __name__ == "__main__":
    sys.exit(main())

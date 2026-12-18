"""Stub of the production safety module: classify returns the contract's dict shape."""

import os
import sys

# Tests point S2ZB_STUB_IMPORT_LOG at a file to learn which heavy modules the handler imported
# (or tried to import); a refusing process must never reach torch, generator or safety.
if os.environ.get("S2ZB_STUB_IMPORT_LOG"):
    with open(os.environ["S2ZB_STUB_IMPORT_LOG"], "a", encoding="utf-8") as _log:
        _log.write("safety\n")

if "generator" not in sys.modules:
    raise RuntimeError("safety imported before generator: production order broken")


def classify(image):
    return {
        "verdict": "passed",
        "model": "stub/classifier",
        "score": 0.0123,
    }

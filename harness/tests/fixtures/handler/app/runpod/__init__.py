"""Stub of the runpod SDK: serverless.start replays jobs from a file instead of polling RunPod."""

import os

# Tests point S2ZB_STUB_IMPORT_LOG at a file to learn which heavy modules the handler imported
# (or tried to import); a refusing process must never reach torch, generator or safety.
if os.environ.get("S2ZB_STUB_IMPORT_LOG"):
    with open(os.environ["S2ZB_STUB_IMPORT_LOG"], "a", encoding="utf-8") as _log:
        _log.write("runpod\n")

if os.environ.get("S2ZB_STUB_FAIL") == "import_runpod":
    raise ImportError("stub runpod failed to import")

__version__ = "0.0.0+stub"

from . import serverless  # noqa: E402,F401

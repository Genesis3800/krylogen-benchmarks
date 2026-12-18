"""Stub of the production generator module for bench_handler tests. It loads instantly.

It also checks, from the inside, that the handler kept production's import order.

Test switch S2ZB_STUB_FAIL (unset in normal runs): "model_load" fails the import; "generate" makes
generate() raise a CUDA error and "generate_oom" a CUDA out-of-memory error, inside the job, so the
handler's cuda_fault and cuda_oom paths (refresh_worker, process_faulted, the backstop exit) run
end to end through the decoder without a GPU.
"""

import os
import sys

# Tests point S2ZB_STUB_IMPORT_LOG at a file to learn which heavy modules the handler imported
# (or tried to import); a refusing process must never reach torch, generator or safety.
if os.environ.get("S2ZB_STUB_IMPORT_LOG"):
    with open(os.environ["S2ZB_STUB_IMPORT_LOG"], "a", encoding="utf-8") as _log:
        _log.write("generator\n")

if os.environ.get("S2ZB_STUB_FAIL") == "model_load":
    # Real load errors often name the weight path; the handler must mask that env value.
    raise RuntimeError("stub model failed to load from " + os.environ.get("MODEL_DIR", "?"))
for _forbidden in ("handler", "internal_api"):
    if _forbidden in sys.modules:
        raise RuntimeError(_forbidden + " was imported; the benchmark must never import it")
if "runpod" not in sys.modules or "torch" not in sys.modules:
    raise RuntimeError("generator imported before runpod and torch: production order broken")
if "safety" in sys.modules:
    raise RuntimeError("safety imported before generator: production order broken")

MODEL_ID = "stub/model-x"
DISPLAY_NAME = "Stub model"
OUTPUT_SIZE = (64, 32)
WARM_CEILING_S = 1

# The handler must never return image bytes; tests look for this marker in its output.
MARKER = b"STUB-IMAGE-BYTES"


def png_bytes(prompt, seed):
    """What StubImage.save writes; the test recomputes it to check png_sha256 and png_bytes."""
    return b"\x89PNG\r\n\x1a\n" + MARKER + ("%s|%d" % (prompt, seed)).encode("utf-8")


class StubImage:
    def __init__(self, prompt, seed):
        self.prompt = prompt
        self.seed = seed

    def save(self, fp, format=None):
        if format != "PNG":
            raise ValueError("expected format='PNG'")
        fp.write(png_bytes(self.prompt, self.seed))


def generate(prompt, seed):
    fail = os.environ.get("S2ZB_STUB_FAIL")
    if fail == "generate":  # production's is_cuda_fault markers include "illegal memory access"
        raise RuntimeError("CUDA error: an illegal memory access was encountered")
    if fail == "generate_oom":
        import torch  # the stub torch, already imported by the handler

        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    return StubImage(prompt, seed)

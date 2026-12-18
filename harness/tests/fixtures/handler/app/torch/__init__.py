"""Stub of the small torch surface bench_handler uses. No GPU, no real tensors."""

import os

# Tests point S2ZB_STUB_IMPORT_LOG at a file to learn which heavy modules the handler imported
# (or tried to import); a refusing process must never reach torch, generator or safety.
if os.environ.get("S2ZB_STUB_IMPORT_LOG"):
    with open(os.environ["S2ZB_STUB_IMPORT_LOG"], "a", encoding="utf-8") as _log:
        _log.write("torch\n")

__version__ = "0.0.0+stub"

# What str(torch.cuda.get_device_properties(0).uuid) looks like: no "GPU-" prefix.
STUB_GPU_UUID = "0f0e0d0c-0b0a-0908-0706-050403020100"


class _Version:
    cuda = "12.8"


version = _Version()


class OutOfMemoryError(RuntimeError):
    pass


class _Uuid:
    def __str__(self):
        return STUB_GPU_UUID


class _Props:
    name = "Stub GPU 48GB"
    total_memory = 48 * 2**30
    uuid = _Uuid()


class _Cuda:
    OutOfMemoryError = OutOfMemoryError

    def is_available(self):
        return True

    def synchronize(self, device=None):
        return None

    def reset_peak_memory_stats(self, device=None):
        return None

    def max_memory_reserved(self, device=None):
        return int(7.5 * 2**30)

    def get_device_name(self, device=None):
        return _Props.name

    def get_device_properties(self, device):
        return _Props()


cuda = _Cuda()


def zeros(*size, device=None):
    if device != "cuda":
        raise ValueError("expected device='cuda'")
    if os.environ.get("S2ZB_STUB_FAIL") == "cuda_init":
        raise RuntimeError("stub CUDA initialisation failed")
    return [0] * size[0]

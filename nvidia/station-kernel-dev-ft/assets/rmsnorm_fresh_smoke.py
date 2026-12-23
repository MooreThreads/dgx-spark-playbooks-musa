"""Fresh-process native build/load/run smoke used by the version receipt."""

from __future__ import annotations

import json
import os
import sys

_PROCESS_MAPPING = os.environb.get(b"MTHREADS_VISIBLE_DEVICES")


def _validate_inherited_mapping():
    raw = os.environb.get(b"MTHREADS_VISIBLE_DEVICES")
    if raw is None or not raw or len(raw.split(b",")) != 1 or raw.strip() != raw:
        raise RuntimeError("fresh smoke requires one inherited mapping token")
    if raw != _PROCESS_MAPPING:
        raise RuntimeError("fresh smoke mapping bytes changed")
    if os.environ.get("RMSNORM_DEVICE_SELECTOR") not in (None, "musa:0"):
        raise RuntimeError("fresh smoke rejected a fixed device selector")


_validate_inherited_mapping()

import torch
import torch_musa  # noqa: F401

from rmsnorm_kernel import TritonRMSNorm


def main():
    if not torch.musa.is_available() or torch.musa.device_count() != 1:
        raise RuntimeError("fresh process does not expose exactly one MUSA device")
    if torch.musa.current_device() != 0:
        raise RuntimeError("fresh process current device is not logical index 0")
    arch_list_fn = getattr(torch.musa, "get_arch_list", None)
    architecture = list(arch_list_fn()) if arch_list_fn is not None else None
    if architecture is None or "31" not in str(architecture):
        raise RuntimeError(f"fresh process did not expose mp_31 architecture: {architecture!r}")
    device = torch.device("musa", 0)
    x = torch.randn((3, 17), device=device, dtype=torch.float32, requires_grad=True)
    norm = TritonRMSNorm(17, eps=1e-5).to(device=device, dtype=torch.float32)
    y = norm(x)
    y.backward(torch.ones_like(y))
    torch.musa.synchronize()
    if y.device != device or x.grad is None or norm.weight.grad is None:
        raise RuntimeError("fresh native load/run did not produce complete gradients")
    print(
        "FRESH_NATIVE_LOAD_RUN "
        + json.dumps(
            {
                "logical_index": 0,
                "device_count": int(torch.musa.device_count()),
                "mapping": {"present": True, "cardinality_one": True, "unchanged": True},
                "architecture": architecture,
                "output_shape": list(y.shape),
                "gradient_shapes": [list(x.grad.shape), list(norm.weight.grad.shape)],
                "torch_origin": torch.__file__,
                "torch_musa_origin": torch_musa.__file__,
                "python": sys.executable,
                "python_path": os.environ.get("PYTHONPATH", ""),
                "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

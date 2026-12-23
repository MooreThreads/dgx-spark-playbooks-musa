"""Evaluate RMSNorm only through the production public autograd path.

The evaluator is also the common fault-injection entry point.  It exits 86 for
an expected, dedicated diagnostic (a fault was observed) and exits non-zero
with a traceback for an unexpected harness failure.  It never turns a native
or mapping fault into a successful exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys


MAPPING = "MTHREADS_VISIBLE_DEVICES"
FAULT_EXIT = 86
CANARY = -9173.25
GUARD = 19
_PROCESS_MAPPING = os.environb.get(MAPPING.encode())


class ExpectedFault(RuntimeError):
    pass


def _validate_mapping(*, selector_required=True):
    """Validate inherited mapping before importing torch or touching a device."""
    raw = os.environb.get(MAPPING.encode())
    if raw is None:
        raise ExpectedFault("mapping.unset")
    if not raw or b"\x00" in raw or any(not token or token.strip() != token for token in raw.split(b",")):
        raise ExpectedFault("mapping.empty_or_malformed")
    parts = raw.split(b",")
    if raw == b"all":
        raise ExpectedFault("mapping.all")
    if len(parts) != 1:
        raise ExpectedFault("mapping.multi")
    expected = os.environ.get("RMSNORM_EXPECTED_MAPPING_SHA256")
    if expected is not None and not __import__("hmac").compare_digest(
        hashlib.sha256(raw).hexdigest(), expected
    ):
        raise ExpectedFault("mapping.changed")
    if raw != _PROCESS_MAPPING:
        raise ExpectedFault("mapping.changed_within_process")
    selector = os.environ.get("RMSNORM_DEVICE_SELECTOR")
    if selector_required and selector not in (None, "musa:0"):
        raise ExpectedFault("mapping.fixed_selector_forbidden")
    return {"present": True, "cardinality_one": True, "unchanged": True}


def _target_python():
    """Return the exact launcher inherited from the deterministic target."""
    launcher = os.environ.get("RMSNORM_TARGET_PYTHON")
    if not launcher:
        raise RuntimeError("RMSNORM_TARGET_PYTHON is missing")
    return launcher


def _runtime_identity(torch, torch_musa, numpy=None):
    identity = {
        "python": sys.executable,
        "python_path": os.environ.get("PYTHONPATH", ""),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "torch_origin": torch.__file__,
        "torch_musa_origin": torch_musa.__file__,
    }
    if numpy is not None:
        identity["numpy_origin"] = numpy.__file__
    print("RUNTIME_IMPORT_ORIGINS " + json.dumps(identity, sort_keys=True))
    return identity


def _hash_array(value):
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _load_oracle(oracle_dir: pathlib.Path):
    """Verify frozen file and per-array hashes before any native compute."""
    import numpy as np

    manifest = json.loads((oracle_dir / "oracle_manifest.json").read_text())
    cases = {}
    for case in manifest["cases"]:
        path = oracle_dir / case["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != case["arrays"]["file_sha256"]:
            raise RuntimeError(f"frozen oracle file hash mismatch: {path.name}")
        loaded = np.load(path, allow_pickle=False)
        for key, metadata in case["arrays"].items():
            if key == "file_sha256":
                continue
            value = loaded[key]
            if list(value.shape) != metadata["shape"] or str(value.dtype) != metadata["dtype"]:
                raise RuntimeError(f"frozen oracle metadata mismatch: {case['file']}:{key}")
            if _hash_array(value) != metadata["sha256"]:
                raise RuntimeError(f"frozen oracle array hash mismatch: {case['file']}:{key}")
        cases[path.stem] = (case, {key: loaded[key] for key in loaded.files})
    return cases


def _assert_close(actual, expected, *, atol, rtol, label):
    import torch

    actual_cpu = actual.detach().float().cpu()
    expected_cpu = expected.detach().float().cpu()
    if not torch.allclose(actual_cpu, expected_cpu, atol=atol, rtol=rtol):
        delta = (actual_cpu - expected_cpu).abs()
        raise AssertionError(f"{label} mismatch max_abs={delta.nan_to_num().max().item():.6e}")


def _assert_not_close(actual, expected, *, atol, rtol, label):
    import torch

    if torch.allclose(actual.detach().float().cpu(), expected.detach().float().cpu(), atol=atol, rtol=rtol):
        raise AssertionError(f"{label} mutation was not rejected by frozen NumPy oracle")


def _guarded(logical, *, dtype, row_stride, col_stride=1, device):
    import torch

    rows, hidden = logical.shape
    span = (rows - 1) * row_stride + (hidden - 1) * col_stride + 1
    storage = torch.full((GUARD + span + GUARD,), CANARY, device=device, dtype=dtype)
    view = storage[GUARD : GUARD + span].as_strided((rows, hidden), (row_stride, col_stride))
    with torch.no_grad():
        view.copy_(torch.from_numpy(logical).to(device=device, dtype=dtype))
    return storage, view.requires_grad_(True)


def _guarded_weight(logical, *, dtype, device):
    import torch

    storage = torch.full((GUARD + logical.shape[0] + GUARD,), CANARY, device=device, dtype=dtype)
    view = storage[GUARD : GUARD + logical.shape[0]]
    with torch.no_grad():
        view.copy_(torch.from_numpy(logical).to(device=device, dtype=dtype))
    return storage, torch.nn.Parameter(view)


def _guarded_rank3(logical, *, dtype, shape, device):
    import torch

    rows, hidden = logical.shape
    if tuple(shape) != (2, 3, hidden) or rows != 6:
        raise ValueError(f"unsupported frozen rank-3 shape: {shape}")
    span = rows * hidden
    storage = torch.full((GUARD + span + GUARD,), CANARY, device=device, dtype=dtype)
    view = storage[GUARD : GUARD + span].as_strided(tuple(shape), (3 * hidden, hidden, 1))
    with torch.no_grad():
        view.copy_(torch.from_numpy(logical.reshape(shape)).to(device=device, dtype=dtype))
    return storage, view.requires_grad_(True)


def _check_case(case, arrays):
    import torch

    from rmsnorm_kernel import TritonRMSNorm
    import rmsnorm_kernel as kernel

    dtype = torch.bfloat16 if case["dtype"] == "bfloat16" else torch.float32
    device = torch.device("musa", 0)
    rows, hidden = case["rows"], case["hidden"]
    row_stride, col_stride = case["row_stride"], case["col_stride"]
    rank3 = tuple(case["shape"]) != (rows, hidden)
    if rank3:
        input_storage, x = _guarded_rank3(arrays["x"], dtype=dtype, shape=case["shape"], device=device)
        grad_storage, grad_output = _guarded_rank3(arrays["grad_output"], dtype=dtype, shape=case["shape"], device=device)
    else:
        input_storage, x = _guarded(
            arrays["x"], dtype=dtype, row_stride=row_stride, col_stride=col_stride, device=device
        )
        grad_storage, grad_output = _guarded(
            arrays["grad_output"], dtype=dtype, row_stride=row_stride, col_stride=col_stride, device=device
        )
    weight_storage, weight = _guarded_weight(arrays["weight"], dtype=dtype, device=device)
    before = (input_storage.detach().clone(), weight_storage.detach().clone(), grad_storage.detach().clone())
    expected = {key: torch.from_numpy(arrays[key].copy()) for key in ("y", "dx", "dw", "inverse_rms")}

    norm = TritonRMSNorm(hidden, eps=case["epsilon"]).to(device=device, dtype=dtype)
    norm.weight = weight
    y = norm(x)
    if y.device != device or y.grad_fn is None:
        raise AssertionError(f"{case['file']} did not use MUSA autograd public path")
    y.backward(grad_output)
    torch.musa.synchronize()
    for tensor in (x, weight, grad_output, y, x.grad, norm.weight.grad):
        if tensor.device != device or tensor.data_ptr() == 0:
            raise AssertionError(f"{case['file']} tensor escaped logical MUSA device 0")
    expected_y = expected["y"].reshape(tuple(case["shape"])) if rank3 else expected["y"]
    expected_dx = expected["dx"].reshape(tuple(case["shape"])) if rank3 else expected["dx"]
    _assert_close(y, expected_y, atol=2e-5 if dtype is torch.float32 else 2e-2, rtol=2e-5 if dtype is torch.float32 else 2e-2, label=f"{case['file']}.y")
    _assert_close(x.grad, expected_dx, atol=2e-5 if dtype is torch.float32 else 2e-2, rtol=2e-5 if dtype is torch.float32 else 2e-2, label=f"{case['file']}.dx")
    _assert_close(norm.weight.grad, expected["dw"], atol=3e-5 if dtype is torch.float32 else 0.35, rtol=3e-5 if dtype is torch.float32 else 3e-2, label=f"{case['file']}.dw")
    for actual, saved in zip((input_storage, weight_storage, grad_storage), before):
        if not torch.equal(actual, saved):
            raise AssertionError(f"{case['file']} input/weight/upstream buffer or canary changed")

    # Direct calls here are only determinism probes; the correctness result
    # above came through TritonRMSNormFunction and its production dispatcher.
    x2d = x.detach().reshape(-1, hidden)
    grad2d = grad_output.detach().reshape(-1, hidden)
    y0, r0 = kernel._MUSA_EXTENSION.forward(x2d, weight.detach(), float(case["epsilon"]))
    y1, r1 = kernel._MUSA_EXTENSION.forward(x2d, weight.detach(), float(case["epsilon"]))
    dx0, dw0 = kernel._MUSA_EXTENSION.backward(x2d, grad2d, weight.detach(), r0)
    dx1, dw1 = kernel._MUSA_EXTENSION.backward(x2d, grad2d, weight.detach(), r1)
    torch.musa.synchronize()
    for left, right, label in ((y0, y1, "y"), (r0, r1, "inverse_rms"), (dx0, dx1, "dx"), (dw0, dw1, "dw")):
        if not torch.equal(left, right):
            raise AssertionError(f"{case['file']} repeated native {label} is not deterministic")
    return {"case": case["file"], "rows": rows, "hidden": hidden, "dtype": case["dtype"], "row_stride": row_stride, "col_stride": col_stride}


def _evaluate_production(oracle_dir):
    import torch
    import torch_musa
    import numpy

    _runtime_identity(torch, torch_musa, numpy)

    if not torch.musa.is_available() or torch.musa.device_count() != 1 or torch.musa.current_device() != 0:
        raise RuntimeError("MUSA runtime did not expose exactly one logical device 0")
    arch = list(torch.musa.get_arch_list()) if hasattr(torch.musa, "get_arch_list") else []
    if "31" not in str(arch):
        raise RuntimeError(f"MUSA runtime did not expose mp_31 architecture: {arch!r}")
    cases = _load_oracle(oracle_dir)
    results = [_check_case(*cases[name]) for name in ("fp32", "bf16", "column_strided_fp32", "rank3_fp32")]
    print("PUBLIC_MATRIX_PASS " + json.dumps({"mapping": _validate_mapping(), "cases": results, "torch_origin": torch.__file__, "torch_musa_origin": __import__("torch_musa").__file__}, sort_keys=True))


def _evaluate_fault(variant, oracle_dir):
    import torch
    import torch_musa
    import numpy

    _runtime_identity(torch, torch_musa, numpy)

    cases = _load_oracle(oracle_dir)
    case, arrays = cases["fp32"]
    device = torch.device("musa", 0)
    from rmsnorm_kernel import TritonRMSNorm
    import rmsnorm_kernel as kernel
    if variant == "wrong_eps":
        norm = TritonRMSNorm(case["hidden"], eps=case["epsilon"] * 37.0 + 0.125).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            norm.weight.copy_(torch.from_numpy(arrays["weight"]).to(device=device))
        y = norm(torch.from_numpy(arrays["x"]).to(device=device))
        torch.musa.synchronize()
        _assert_not_close(y, torch.from_numpy(arrays["y"]), atol=2e-5, rtol=2e-5, label="wrong_eps.forward")
        raise ExpectedFault("native.wrong_eps")
    if variant == "wrong_device":
        norm = TritonRMSNorm(case["hidden"], eps=case["epsilon"]).to(device=device)
        try:
            kernel._MUSA_EXTENSION = None
            norm.weight = torch.nn.Parameter(torch.ones(case["hidden"], dtype=torch.float32))
            norm(torch.from_numpy(arrays["x"]).to(device=device))
        except Exception as exc:
            raise ExpectedFault("native.wrong_device") from exc
        raise AssertionError("wrong_device unexpectedly computed")
    if variant == "fallback":
        try:
            norm = TritonRMSNorm(case["hidden"], eps=case["epsilon"])
            norm(torch.from_numpy(arrays["x"]))
        except Exception as exc:
            raise ExpectedFault("fallback.forbidden") from exc
        raise AssertionError("CPU fallback unexpectedly computed")
    if variant in {"no_store", "wrong_row"}:
        input_storage, x = _guarded(arrays["x"], dtype=torch.float32, row_stride=case["row_stride"], device=device)
        weight_storage, weight = _guarded_weight(arrays["weight"], dtype=torch.float32, device=device)
        grad_storage, grad_output = _guarded(arrays["grad_output"], dtype=torch.float32, row_stride=case["row_stride"], device=device)
        norm = TritonRMSNorm(case["hidden"], eps=case["epsilon"]).to(device=device, dtype=torch.float32)
        norm.weight = weight
        y = norm(x)
        y.backward(grad_output)
        torch.musa.synchronize()
        expected_y, expected_dx, expected_dw = (torch.from_numpy(arrays[key]) for key in ("y", "dx", "dw"))
        _assert_not_close(y, expected_y, atol=2e-5, rtol=2e-5, label=f"{variant}.forward")
        _assert_not_close(x.grad, expected_dx, atol=2e-5, rtol=2e-5, label=f"{variant}.dx")
        _assert_not_close(norm.weight.grad, expected_dw, atol=2e-5, rtol=2e-5, label=f"{variant}.dw")
        raise ExpectedFault(f"native.{variant}")
    raise ValueError(f"unknown evaluator variant: {variant}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("production", "no_store", "wrong_row", "wrong_eps", "wrong_device", "fallback"))
    parser.add_argument("--oracle-dir", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    try:
        _validate_mapping()
        if args.variant == "production":
            _evaluate_production(args.oracle_dir)
        else:
            _evaluate_fault(args.variant, args.oracle_dir)
    except ExpectedFault as exc:
        print(f"EXPECTED_DIAGNOSTIC {exc}", file=sys.stderr)
        return FAULT_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

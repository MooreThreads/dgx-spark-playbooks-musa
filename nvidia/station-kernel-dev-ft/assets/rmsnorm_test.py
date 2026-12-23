"""Audited native-MUSA RMSNorm correctness and fault-sensitivity checks.

The correctness oracle is a pure NumPy implementation in
``rmsnorm_numpy_oracle.py``.  The custom module is intentionally exercised
through its production autograd Function; direct dispatcher calls are reserved
for determinism and epsilon/device fault tests.
"""

import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch
import torch_musa  # noqa: F401  # registers the production MUSA backend name

import rmsnorm_kernel as kernel
from rmsnorm_numpy_oracle import rmsnorm_forward_backward
from rmsnorm_kernel import TritonRMSNorm


CANARY = -9173.25
GUARD = 19
DEVICE = torch.device("musa", 0)
_MAPPING_ENV = "MTHREADS_VISIBLE_DEVICES"


def _mapping_bytes() -> bytes:
    """Capture the inherited mapping opaquely; never spell or select a token."""
    raw = os.environb.get(_MAPPING_ENV.encode())
    if raw is None or not raw or len(raw.split(b",")) != 1 or raw.strip() != raw or b"\x00" in raw:
        raise RuntimeError(
            f"{_MAPPING_ENV} must be an inherited, non-empty single token; refusing to set it"
        )
    return raw


_PROCESS_MAPPING = _mapping_bytes()


def _mapping_state(raw: bytes):
    return {
        "present": True,
        "cardinality_one": len(raw.split(b",")) == 1,
        "unchanged": raw == _PROCESS_MAPPING,
    }


def _musa_architecture(index: int):
    """Return every architecture identity exposed by this torch_musa build."""
    result = {}
    arch_list = getattr(torch.musa, "get_arch_list", None)
    if arch_list is not None:
        try:
            result["arch_list"] = list(arch_list())
        except Exception as exc:  # pragma: no cover - vendor API variation
            result["arch_list_error"] = type(exc).__name__
    capability = getattr(torch.musa, "get_device_capability", None)
    if capability is not None:
        try:
            result["device_capability"] = list(capability(index))
        except Exception as exc:  # pragma: no cover - vendor API variation
            result["device_capability_error"] = type(exc).__name__
    properties = getattr(torch.musa, "get_device_properties", None)
    if properties is not None:
        try:
            props = properties(index)
            result["property_arch"] = getattr(props, "gcnArchName", None) or getattr(
                props, "arch", None
            )
        except Exception as exc:  # pragma: no cover - vendor API variation
            result["property_error"] = type(exc).__name__
    return result


def _require_assigned_musa():
    """Require the inherited mapping and the actual logical MUSA device 0."""
    mapping = _mapping_bytes()
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable; native gate is inconclusive")
    count = torch.musa.device_count()
    current = torch.musa.current_device()
    if count != 1 or current != 0:
        raise RuntimeError(
            f"expected one logical device at index 0, got count={count} current={current}"
        )
    architecture = _musa_architecture(0)
    if not architecture:
        raise RuntimeError("torch_musa exposed no architecture identity")
    if "31" not in json.dumps(architecture):
        raise RuntimeError(f"expected mp_31 architecture, got {architecture!r}")
    print(
        "MUSA_IDENTITY "
        + json.dumps(
            {
                "logical_index": 0,
                "device_count": count,
                "architecture": architecture,
                "mapping": _mapping_state(mapping),
            },
            sort_keys=True,
        )
    )


def _assert_musa_resident(*tensors):
    for tensor in tensors:
        assert tensor.device.type == "musa" and tensor.device.index == 0
        assert tensor.data_ptr() != 0


def _guarded_input(rows, hidden_size, row_stride, dtype, col_stride=1):
    span = (rows - 1) * row_stride + (hidden_size - 1) * col_stride + 1
    storage = torch.full(
        (GUARD + span + GUARD,), CANARY, device=DEVICE, dtype=dtype
    )
    view = storage[GUARD : GUARD + span].as_strided(
        (rows, hidden_size), (row_stride, col_stride)
    )
    with torch.no_grad():
        view.copy_(torch.randn((rows, hidden_size), device=DEVICE, dtype=dtype))
    return storage, view.requires_grad_(True)


def _guarded_weight(hidden_size, dtype):
    storage = torch.full((GUARD + hidden_size + GUARD,), CANARY, device=DEVICE, dtype=dtype)
    view = storage[GUARD : GUARD + hidden_size]
    with torch.no_grad():
        view.copy_(torch.randn(hidden_size, device=DEVICE, dtype=dtype))
    return storage, torch.nn.Parameter(view)


def _cpu_oracle(x, weight, grad_output, eps):
    dtype = "bfloat16" if weight.dtype == torch.bfloat16 else "float32"
    hidden = x.shape[-1]
    y_np, dx_np, dw_np, _ = rmsnorm_forward_backward(
        x.detach().cpu().float().numpy().reshape(-1, hidden),
        weight.detach().cpu().float().numpy(),
        grad_output.detach().cpu().float().numpy().reshape(-1, hidden),
        eps,
        dtype=dtype,
    )
    # NumPy has no portable BF16 dtype.  The oracle returns float32 values
    # representing the exact BF16 bit patterns, which makes comparisons
    # independent of PyTorch's CPU implementation.
    return tuple(torch.from_numpy(value.copy()) for value in (y_np, dx_np, dw_np))


def _assert_close(actual, expected, *, atol, rtol, label):
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol), (
        f"{label} mismatch: max_abs={(actual - expected).abs().max().item():.4e}"
    )


def _assert_rejected_by_oracle(mutated, expected, *, atol, rtol, label):
    assert not torch.allclose(
        mutated.detach().float().cpu(), expected.detach().float().cpu(), atol=atol, rtol=rtol
    ), f"{label} mutation was not rejected by the independent NumPy oracle"


def _run_isolated_mapping_controls(parent_mapping: bytes):
    """Exercise visibility controls only in children and prove parent bytes stay unchanged."""
    evaluator = pathlib.Path(__file__).with_name("rmsnorm_public_evaluator.py")
    target_python = os.environ.get("RMSNORM_TARGET_PYTHON")
    assert target_python, "RMSNORM_TARGET_PYTHON must point at the exact launcher"
    # The digest is an ephemeral child-comparison secret.  It is never printed
    # or written to evidence; retained mapping evidence contains booleans only.
    parent_digest = hashlib.sha256(parent_mapping).hexdigest()
    inherited_text = parent_mapping.decode("utf-8")
    controls = {
        # These values are deliberately derived or logical; no physical token
        # is embedded in the source or required to have a particular spelling.
        "changed": inherited_text + "_changed",
        "unset": None,
        "empty": "",
        "all": "all",
        "multi": inherited_text + "," + inherited_text,
        "fixed-selector": None,
    }
    expected_diagnostics = {
        "changed": "mapping.changed",
        "unset": "mapping.unset",
        "empty": "mapping.empty_or_malformed",
        "all": "mapping.all",
        "multi": "mapping.multi",
        "fixed-selector": "mapping.fixed_selector_forbidden",
    }
    for control, value in controls.items():
        child_env = dict(os.environ)
        child_env.pop("RMSNORM_DEVICE_SELECTOR", None)
        if control == "unset":
            child_env.pop(_MAPPING_ENV, None)
        elif control != "fixed-selector":
            child_env[_MAPPING_ENV] = value
        else:
            child_env["RMSNORM_DEVICE_SELECTOR"] = "musa:1"
        child_env["RMSNORM_EXPECTED_MAPPING_SHA256"] = parent_digest
        child_env["RMSNORM_ORACLE_DIR"] = os.environ["RMSNORM_ORACLE_DIR"]
        completed = subprocess.run(
            [target_python, "-B", str(evaluator), "production", "--oracle-dir", child_env["RMSNORM_ORACLE_DIR"]],
            env=child_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        print(completed.stdout, end="")
        assert completed.returncode == 86, f"mapping control {control} was not rejected"
        assert f"EXPECTED_DIAGNOSTIC {expected_diagnostics[control]}" in completed.stdout
    assert _mapping_bytes() == parent_mapping, "child mapping controls changed the parent bytes"
    print(
        "MAPPING_PARENT_STATE "
        + json.dumps(
            {**_mapping_state(parent_mapping), "controls_executed": len(controls)},
            sort_keys=True,
        )
    )


@pytest.mark.parametrize(
    "dtype,rows,hidden_size,row_stride,eps,atol,rtol,dw_atol,dw_rtol",
    [
        (torch.float32, 3, 7, 19, 1e-5, 2e-5, 2e-5, 3e-5, 3e-5),
        (torch.bfloat16, 5, 13, 29, 3e-6, 2e-2, 2e-2, 0.35, 3e-2),
    ],
)
def test_native_musa_rmsnorm(dtype, rows, hidden_size, row_stride, eps, atol, rtol, dw_atol, dw_rtol):
    _require_assigned_musa()
    input_storage, x = _guarded_input(rows, hidden_size, row_stride, dtype)
    weight_storage, weight = _guarded_weight(hidden_size, dtype)
    grad_storage = torch.full(
        (GUARD + rows * row_stride + GUARD,), CANARY, device=DEVICE, dtype=dtype
    )
    grad_output = grad_storage[GUARD : GUARD + rows * row_stride].as_strided(
        (rows, hidden_size), (row_stride, 1)
    )
    with torch.no_grad():
        grad_output.copy_(torch.randn((rows, hidden_size), device=DEVICE, dtype=dtype))

    x_before = input_storage.detach().clone()
    weight_before = weight_storage.detach().clone()
    grad_before = grad_storage.detach().clone()
    x_cpu = x.detach().cpu()
    weight_cpu = weight.detach().cpu()
    grad_cpu = grad_output.detach().cpu()
    expected_y, expected_dx, expected_dw = _cpu_oracle(x_cpu, weight_cpu, grad_cpu, eps)

    norm = TritonRMSNorm(hidden_size, eps=eps).to(device=DEVICE, dtype=dtype)
    norm.weight = weight
    y = norm(x)
    assert y.device == DEVICE and y.grad_fn is not None
    y.backward(grad_output)
    torch.musa.synchronize()
    _assert_musa_resident(x, weight, grad_output, y, x.grad, norm.weight.grad)

    _assert_close(y, expected_y, atol=atol, rtol=rtol, label=f"{dtype} forward")
    _assert_close(x.grad, expected_dx, atol=atol, rtol=rtol, label=f"{dtype} input gradient")
    _assert_close(norm.weight.grad, expected_dw, atol=dw_atol, rtol=dw_rtol, label=f"{dtype} weight gradient")
    assert torch.equal(input_storage, x_before), "input or input canary was modified"
    assert torch.equal(weight_storage, weight_before), "weight or weight canary was modified"
    assert torch.equal(grad_storage, grad_before), "grad_output or grad canary was modified"

    native = kernel._MUSA_EXTENSION
    assert native is not None, "production autograd did not load the native dispatcher"
    y_repeat, rnorm_repeat = native.forward(x.detach(), norm.weight.detach(), float(eps))
    y_first, rnorm_first = native.forward(x.detach(), norm.weight.detach(), float(eps))
    dx_repeat, dw_repeat = native.backward(
        x.detach(), grad_output.detach(), norm.weight.detach(), rnorm_repeat
    )
    dx_first, dw_first = native.backward(
        x.detach(), grad_output.detach(), norm.weight.detach(), rnorm_first
    )
    torch.musa.synchronize()
    assert torch.equal(y_repeat, y_first), "repeated native forward is not deterministic"
    assert torch.equal(rnorm_repeat, rnorm_first), "repeated inverse RMS is not deterministic"
    assert torch.equal(dx_repeat, dx_first), "repeated native input gradient is not deterministic"
    assert torch.equal(dw_repeat, dw_first), "repeated native weight gradient is not deterministic"

    # Wrong epsilon is an intentional production-dispatch mutation and must
    # be rejected by the independent full-tensor oracle.
    y_wrong_eps, _ = native.forward(x.detach(), norm.weight.detach(), float(eps * 37.0 + 0.25))
    torch.musa.synchronize()
    _assert_rejected_by_oracle(y_wrong_eps, expected_y, atol=atol, rtol=rtol, label="wrong-epsilon")
    print("DEDICATED_COMPARATOR_FAILURE mutation=wrong_epsilon component=forward_y")

    # A CPU tensor is a real wrong-device mutation; the native dispatcher must
    # reject it instead of silently falling back to a reference implementation.
    with pytest.raises((RuntimeError, NotImplementedError)):
        native.forward(x.detach().cpu(), norm.weight.detach().cpu(), float(eps))
    print("DEDICATED_COMPARATOR_FAILURE mutation=wrong_device component=dispatch")


def test_dynamic_mapping_controls_are_isolated():
    """Changed/unset/empty/all/multi/fixed controls cannot alter the parent."""
    _require_assigned_musa()
    parent_mapping = _mapping_bytes()
    _run_isolated_mapping_controls(parent_mapping)


@pytest.mark.parametrize("mutation", ["no_store", "wrong_row"])
def test_native_compile_time_mutation_rejected(mutation):
    """Each separately built native fault variant must hit its own comparator."""
    _require_assigned_musa()
    runner = pathlib.Path(__file__).with_name("rmsnorm_mutation_runner.py")
    completed = subprocess.run(
        [os.environ["RMSNORM_TARGET_PYTHON"], "-B", str(runner), mutation],
        env=dict(os.environ),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(completed.stdout, end="")
    assert completed.returncode == 86, f"native mutation {mutation} did not fail closed"
    assert f"EXPECTED_DIAGNOSTIC native.{mutation}" in completed.stdout


@pytest.mark.parametrize("variant", ["wrong_eps", "wrong_device", "fallback"])
def test_public_evaluator_faults(variant):
    """Production, device, and fallback faults use the same public evaluator."""
    oracle_dir = os.environ.get("RMSNORM_ORACLE_DIR")
    assert oracle_dir, "RMSNORM_ORACLE_DIR must point at frozen oracle"
    evaluator = pathlib.Path(__file__).with_name("rmsnorm_public_evaluator.py")
    child_env = dict(os.environ)
    if variant == "wrong_device":
        child_env["RMSNORM_DEVICE_SELECTOR"] = "musa:0"
    completed = subprocess.run(
        [os.environ["RMSNORM_TARGET_PYTHON"], "-B", str(evaluator), variant, "--oracle-dir", oracle_dir],
        env=child_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(completed.stdout, end="")
    assert completed.returncode == 86, f"{variant} was not rejected by evaluator"
    assert f"EXPECTED_DIAGNOSTIC {'fallback.forbidden' if variant == 'fallback' else 'native.' + variant}" in completed.stdout


def test_native_musa_multidimensional_contiguous_shape():
    """The production flattening path also covers ordinary [batch, sequence, hidden]."""
    _require_assigned_musa()
    dtype, shape, eps = torch.float32, (2, 3, 11), 7e-6
    x = torch.randn(shape, device=DEVICE, dtype=dtype, requires_grad=True)
    norm = TritonRMSNorm(shape[-1], eps=eps).to(device=DEVICE, dtype=dtype)
    y = norm(x)
    grad_output = torch.randn_like(y)
    expected_y, expected_dx, expected_dw = _cpu_oracle(
        x.detach().cpu(), norm.weight.detach().cpu(), grad_output.cpu(), eps
    )
    y.backward(grad_output)
    torch.musa.synchronize()
    _assert_close(y, expected_y.view(shape), atol=2e-5, rtol=2e-5, label="3-D forward")
    _assert_close(x.grad, expected_dx.view(shape), atol=2e-5, rtol=2e-5, label="3-D input gradient")
    _assert_close(norm.weight.grad, expected_dw, atol=3e-5, rtol=3e-5, label="3-D weight gradient")


def test_native_musa_column_strided_shape():
    """A non-unit column stride exercises every native pointer stride argument."""
    _require_assigned_musa()
    dtype, rows, hidden_size, row_stride, col_stride, eps = (
        torch.float32,
        4,
        9,
        31,
        2,
        2e-6,
    )
    input_storage, x = _guarded_input(
        rows, hidden_size, row_stride, dtype, col_stride=col_stride
    )
    weight_storage, weight = _guarded_weight(hidden_size, dtype)
    grad_span = (rows - 1) * row_stride + (hidden_size - 1) * col_stride + 1
    grad_storage = torch.full(
        (GUARD + grad_span + GUARD,), CANARY, device=DEVICE, dtype=dtype
    )
    grad_output = grad_storage[GUARD : GUARD + grad_span].as_strided(
        (rows, hidden_size), (row_stride, col_stride)
    )
    with torch.no_grad():
        grad_output.copy_(torch.randn_like(x))
    before = (input_storage.detach().clone(), weight_storage.detach().clone(), grad_storage.detach().clone())
    expected_y, expected_dx, expected_dw = _cpu_oracle(x, weight, grad_output, eps)
    norm = TritonRMSNorm(hidden_size, eps=eps).to(device=DEVICE, dtype=dtype)
    norm.weight = weight
    y = norm(x)
    y.backward(grad_output)
    torch.musa.synchronize()
    _assert_close(y, expected_y, atol=2e-5, rtol=2e-5, label="column-strided forward")
    _assert_close(x.grad, expected_dx, atol=2e-5, rtol=2e-5, label="column-strided input gradient")
    _assert_close(norm.weight.grad, expected_dw, atol=2e-5, rtol=2e-5, label="column-strided weight gradient")
    assert torch.equal(input_storage, before[0]), "column-strided input/canary changed"
    assert torch.equal(weight_storage, before[1]), "column-strided weight/canary changed"
    assert torch.equal(grad_storage, before[2]), "column-strided grad/canary changed"


def test_frozen_numpy_public_path_matrix():
    """The final pytest process also consumes the isolated, hashed oracle."""
    oracle_dir = os.environ.get("RMSNORM_ORACLE_DIR")
    assert oracle_dir, "RMSNORM_ORACLE_DIR must point at the frozen NumPy oracle"
    from rmsnorm_public_evaluator import _evaluate_production

    _evaluate_production(pathlib.Path(oracle_dir))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))

"""Generate the frozen RMSNorm tensors from a NumPy-only child.

The child that runs this module has a PYTHONPATH containing NumPy and this
module only.  It never imports torch, torch_musa, or a GPU library.  The
resulting NPZ files and the per-array hashes are the immutable oracle consumed
by the native public-path evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

from rmsnorm_numpy_oracle import rmsnorm_forward_backward, _quantize


def _case(rng, *, name, rows, hidden, dtype, row_stride, col_stride=1, shape=None):
    x = rng.normal(0.0, 0.9, size=(rows, hidden)).astype(np.float32)
    weight = rng.normal(1.0, 0.25, size=(hidden,)).astype(np.float32)
    grad_output = rng.normal(0.0, 0.8, size=(rows, hidden)).astype(np.float32)
    if dtype == "bfloat16":
        x = _quantize(x, dtype)
        weight = _quantize(weight, dtype)
        grad_output = _quantize(grad_output, dtype)
    epsilon = 1.0e-5 if dtype == "float32" else 3.0e-6
    y, dx, dw, inverse_rms = rmsnorm_forward_backward(
        x, weight, grad_output, epsilon, dtype=dtype
    )
    arrays = {
        "x": x.astype(np.float32),
        "weight": weight.astype(np.float32),
        "grad_output": grad_output.astype(np.float32),
        "y": y.astype(np.float32),
        "dx": dx.astype(np.float32),
        "dw": dw.astype(np.float32),
        "inverse_rms": inverse_rms.astype(np.float32),
    }
    if shape is not None:
        arrays["shape"] = np.asarray(shape, dtype=np.int64)
    path = output_dir / (name + ".npz")
    np.savez_compressed(path, **arrays)
    hashes = {
        key: {
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        for key, value in arrays.items()
    }
    hashes["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "file": path.name,
        "dtype": dtype,
        "rows": rows,
        "hidden": hidden,
        "row_stride": row_stride,
        "col_stride": col_stride,
        "epsilon": epsilon,
        "shape": list(shape) if shape is not None else [rows, hidden],
        "arrays": hashes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    global output_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0x71F78BD8)
    cases = [
        _case(rng, name="fp32", rows=3, hidden=7, dtype="float32", row_stride=19),
        _case(rng, name="bf16", rows=5, hidden=13, dtype="bfloat16", row_stride=29),
        _case(
            rng,
            name="column_strided_fp32",
            rows=4,
            hidden=9,
            dtype="float32",
            row_stride=31,
            col_stride=2,
        ),
        _case(
            rng,
            name="rank3_fp32",
            rows=6,
            hidden=11,
            dtype="float32",
            row_stride=11,
            shape=(2, 3, 11),
        ),
    ]
    report = {"numpy_only": True, "numpy_version": np.__version__, "cases": cases}
    forbidden = sorted(name for name in sys.modules if name == "torch" or name.startswith("torch."))
    forbidden += sorted(name for name in sys.modules if name == "torch_musa" or name.startswith("torch_musa."))
    if forbidden:
        raise RuntimeError(f"NumPy oracle imported forbidden modules: {forbidden}")
    report["python"] = sys.executable
    report["numpy_origin"] = np.__file__
    report["forbidden_modules"] = []
    (output_dir / "oracle_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print("FROZEN_NUMPY_ORACLE_PASS " + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

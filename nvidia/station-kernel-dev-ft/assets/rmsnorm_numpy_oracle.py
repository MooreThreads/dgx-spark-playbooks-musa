"""Independent NumPy RMSNorm oracle.

This module deliberately imports no torch (or MUSA) symbols.  The native gate
executes it from a CPU-only child environment and uses its complete tensors for
forward, input-gradient, and weight-gradient comparisons.
"""

from __future__ import annotations

import numpy as np


def _bf16_round(values: np.ndarray) -> np.ndarray:
    """Round float32 values to BF16 and return the represented float32 values."""
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    return ((bits + rounding) & np.uint32(0xFFFF0000)).view(np.float32)


def _quantize(values: np.ndarray, dtype: str) -> np.ndarray:
    if dtype in {"float32", "fp32", "float"}:
        return np.asarray(values, dtype=np.float32)
    if dtype in {"bfloat16", "bf16"}:
        return _bf16_round(values)
    raise ValueError(f"unsupported oracle dtype: {dtype!r}")


def rmsnorm_forward_backward(
    x: np.ndarray,
    weight: np.ndarray,
    grad_output: np.ndarray,
    epsilon: float,
    *,
    dtype: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(y, dx, dw, inverse_rms)`` for full row-strided logical data.

    Accumulation follows the native kernel: RMS statistics and derivatives are
    FP32, while the normalized value is quantized to the input dtype before the
    weight multiply and dweight product.
    """
    x = np.asarray(x, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    grad_output = np.asarray(grad_output, dtype=np.float32)
    if x.ndim != 2 or grad_output.shape != x.shape or weight.shape != (x.shape[1],):
        raise ValueError("oracle expects [rows, hidden], matching grad_output, and [hidden] weight")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")

    inverse_rms = 1.0 / np.sqrt(np.mean(x * x, axis=1, dtype=np.float32) + np.float32(epsilon))
    x_hat = x * inverse_rms[:, None]
    x_hat_q = _quantize(x_hat, dtype)
    y = _quantize(x_hat_q * weight[None, :], dtype)

    dot = np.sum(grad_output * weight[None, :] * x_hat, axis=1, dtype=np.float32)
    dot /= np.float32(x.shape[1])
    dx = inverse_rms[:, None] * (
        grad_output * weight[None, :] - x_hat * dot[:, None]
    )
    dw = np.sum(grad_output * x_hat_q, axis=0, dtype=np.float32)
    return y, _quantize(dx, dtype), _quantize(dw, dtype), inverse_rms


__all__ = ["rmsnorm_forward_backward"]

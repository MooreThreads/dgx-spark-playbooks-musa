"""Run one compile-time native RMSNorm mutation through production dispatch.

This process is intentionally separate for every mutation.  The loader selects
the requested ``RMSNORM_NATIVE_MUTATION`` variant, while
``TritonRMSNormFunction`` and ``TritonRMSNorm`` remain unchanged.  A successful
exit means a dedicated full-tensor comparator observed the expected fault.
"""

from __future__ import annotations

import os
import pathlib
import sys


def main(mutation: str) -> int:
    if mutation not in {"no_store", "wrong_row"}:
        raise SystemExit(f"unsupported compile-time mutation: {mutation}")
    # Set the compile-time selector before importing torch or the repository
    # module.  The parent gives each invocation its own external build/cache
    # directory, so this is a fresh native object, never a cache mutation.
    os.environ["RMSNORM_NATIVE_MUTATION"] = mutation
    build_root = pathlib.Path(os.environ.get("RMSNORM_MUTATION_BUILD_ROOT", ""))
    if not build_root.is_absolute() or not str(build_root).startswith("/outputs/"):
        raise RuntimeError("mutation build root must be beneath /outputs")
    build_dir = build_root / mutation
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ["RMSNORM_BUILD_DIR"] = str(build_dir)
    from rmsnorm_public_evaluator import main as evaluate

    # The evaluator returns the fault exit code only after the same public
    # production path has reached its independent full-tensor comparator.
    return evaluate(["--oracle-dir", os.environ["RMSNORM_ORACLE_DIR"], mutation])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: rmsnorm_mutation_runner.py no_store|wrong_row")
    raise SystemExit(main(sys.argv[1]))

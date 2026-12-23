"""One-shot child used to audit MUSA visibility controls.

The parent launches this file once per control with a copied environment.  It
never writes a visibility variable, and it reports only a digest of the value
that happened to be inherited in that child.  A malformed control is an
expected observation, not a reason to mutate or repair the parent process.
"""

from __future__ import annotations

import hashlib
import os
import sys


MAPPING_ENV = "MTHREADS_VISIBLE_DEVICES"


def _digest_or_unset():
    raw = os.environb.get(MAPPING_ENV.encode())
    if raw is None:
        return "unset"
    return hashlib.sha256(raw).hexdigest()


def main(control: str) -> int:
    """Fail closed before importing torch for every malformed child mapping."""
    print(f"CONTROL_EXECUTED={control}")
    child_digest = _digest_or_unset()
    expected = os.environ.get("RMSNORM_EXPECTED_MAPPING_SHA256")
    if expected is None:
        print("MAPPING_DIAGNOSTIC missing_parent_digest", file=sys.stderr)
        return 86
    if child_digest != expected:
        print(f"MAPPING_DIAGNOSTIC {control}.mapping_changed", file=sys.stderr)
        return 86
    if control == "fixed-selector" and os.environ.get("RMSNORM_DEVICE_SELECTOR") != "musa:0":
        print("MAPPING_DIAGNOSTIC fixed-selector.forbidden", file=sys.stderr)
        return 86
    if control != "fixed-selector":
        print(f"MAPPING_DIAGNOSTIC {control}.unexpectedly_accepted", file=sys.stderr)
        return 86
    print("MAPPING_DIAGNOSTIC fixed-selector.not_injected", file=sys.stderr)
    return 86


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: rmsnorm_mapping_probe.py CONTROL")
    raise SystemExit(main(sys.argv[1]))

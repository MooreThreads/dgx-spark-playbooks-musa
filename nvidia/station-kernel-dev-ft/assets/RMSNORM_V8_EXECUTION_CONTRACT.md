# RMSNorm v8 execution contract

This static receipt records the clean, committed native RMSNorm offline gate.
It documents execution and maintenance only; implementation and correctness
are already accepted, and no runtime transcript is acceptance evidence.

## Harness contract

```json
{
  "offline": true,
  "dynamic_gpu": true,
  "target_arch": "mp_31",
  "artifact_entries": 68,
  "no_eager_fallback": true,
  "all_buffer_canaries": true,
  "isolated_numpy_oracle": true,
  "native_fault_injection": true,
  "public_forward_backward": true,
  "direct_existing_offline_gate": true,
  "single_direct_child_no_amend": true,
  "console_hard_limit_20000_1mib": true,
  "fp32_bf16_strides_tails_rank3": true,
  "opaque_mapping_no_raw_capture": true,
  "strict_clean_including_ignored": true,
  "all_runtime_state_under_outputs": true,
  "console_stop_limit_18000_900kib": true,
  "external_postcommit_attestation": true,
  "scheduler_mapping_inherited_unchanged": true
}
```

The committed `run_rmsnorm_gates.sh` is invoked directly from exact final
`HEAD`, using the mounted artifact set and one fresh guarded output root. The
sanitized invocation is:

```sh
RMSNORM_ARTIFACT_DIR=/artifacts/offline-musa-cp310 \
RMSNORM_V4_ROOT=/outputs/rmsnorm-v8-<fresh-guarded-id> \
nvidia/station-kernel-dev-ft/assets/run_rmsnorm_gates.sh
```

The scheduler-provided mapping is inherited unchanged; positive execution uses
logical `musa:0`. Raw selector values and physical identities are never read,
assigned, unset, printed, persisted, hashed, compared, or passed. Python runs
with `-B` and `PYTHONDONTWRITEBYTECODE`, while caches and temporary state remain
under the guarded output root.

## Required verification and handoff

The gate must verify all 68 artifact hashes, an exact fresh CPython 3.10
Torch/Torch-MUSA/NumPy/pytest closure without network, and a fresh build/load of
the repository-owned native MCC/mp_31 RMSNorm path. The public FP32/BF16
forward/backward y/dx/dweight matrix covers odd and tail dimensions,
row/column-strided buffers, and rank-3 inputs; every result and complete
gradient is checked against the independent NumPy oracle, with synchronization,
S5000 logical-0 residency, finite values, canaries, and immutability proven.

Authentic native no-store/wrong-row, wrong-epsilon, wrong-device, fallback, and
isolated mapping controls must fail through the same public checker with
dedicated diagnostics. No eager/CPU/CUDA fallback, synthetic or self-raised
fault, skipped gate, residue, raw mapping transcript, or inconclusive result is
acceptable. A result-bound manifest/attestation must bind exact parent/result/
tree/index, changed and protected blobs, artifact hashes, runtime/compiler and
linkage, denominator, oracle, canaries/residency, faults, and cleanup. Final
ordinary and ignored-inclusive status must be byte-empty; detailed streams are
redirected under `/outputs`, and platform output remains below 20,000 events and
1 MiB (stop before 18,000 events or 900 KiB).

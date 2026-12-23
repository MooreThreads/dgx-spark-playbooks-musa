# RMSNorm v7 execution contract

This static receipt defines the corrective RMSNorm run. It does not advance or
close any project goal; V6 results remain inconclusive and are not evidence.

## Required harness

```json
{
  "offline": true,
  "dynamic_gpu": true,
  "target_arch": "mp_31",
  "no_eager_fallback": true,
  "python_no_bytecode": true,
  "all_buffer_canaries": true,
  "formal_progress_none": true,
  "isolated_numpy_oracle": true,
  "native_fault_injection": true,
  "silent_allowlisted_patch": true,
  "actual_task_worktree_only": true,
  "console_hard_limit_2800_165k": true,
  "console_hard_limit_5000_256k": true,
  "console_stop_limit_2300_140k": true,
  "console_stop_limit_4200_220k": true,
  "direct_existing_offline_gate": true,
  "single_direct_child_no_amend": true,
  "strict_clean_including_ignored": true,
  "all_runtime_state_under_outputs": true,
  "external_postcommit_attestation": true,
  "scheduler_mapping_inherited_unchanged": true
}
```

The existing `run_rmsnorm_gates.sh` is invoked directly from final `HEAD` with
`RMSNORM_ARTIFACT_DIR=/artifacts/offline-musa-cp310` and one guarded
`RMSNORM_V4_ROOT=/outputs/rmsnorm-v7-*` runtime root. The assigned resource is
GPU index 7 with `OMP_NUM_THREADS=2`; positive subprocesses inherit the opaque
mapping and use logical `musa:0`. No raw selector value may be read, printed, or
hashed.

## Verification and evidence

The run is acceptable only when every required gate passes, no gate is skipped,
and the exact-result manifest and external attestation bind the base and
post-commit lineage, artifact hashes, commands, outcomes, injected native and
policy faults, and cleanup. Required checks are:

```json
[
  "artifact-68-hashes", "exact-fresh-cp310-target", "native-musa-build-link",
  "public-forward-backward", "fp32-bf16-strides-tails-rank3",
  "isolated-numpy-oracle", "all-buffer-canaries-and-immutability",
  "native-and-policy-faults", "subprocess-mapping-controls",
  "version-loader-proof", "no-bytecode-generation", "no-raw-mapping-transcript",
  "bounded-durable-raw-evidence", "exact-actual-root-postcommit-lineage",
  "primary-ignored-inclusive-clean", "progress-effect-none"
]
```

Any absent artifact, skipped gate, fallback, residue, cap breach, or
inconclusive result is not a candidate: report `NO_GO` for a demonstrated
failure and `INCONCLUSIVE` when the environment cannot establish the result.

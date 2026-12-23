#!/usr/bin/env bash
# Fresh v4 native RMSNorm receipt.  Run from the submitted primary worktree
# with the scheduler-provided mapping inherited and untouched.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V4_ROOT=${RMSNORM_V4_ROOT:-$(cd "${ROOT}/../../../.." && pwd)}
ARTIFACT_DIR=${RMSNORM_ARTIFACT_DIR:-/artifacts/offline-musa-cp310}
TARGET=${RMSNORM_TARGET:-${V4_ROOT}/cp310-target}
EVIDENCE_DIR=${RMSNORM_EVIDENCE_DIR:-${V4_ROOT}/evidence}
PLATFORM_LOG=${EVIDENCE_DIR}/platform_output.log
MAX_LOG_BYTES=$((64 * 1024 * 1024))

case "${V4_ROOT}" in
  /outputs/*) ;;
  *) echo "v4 root is not beneath /outputs" >&2; exit 2 ;;
esac
case "${TARGET}" in
  "${V4_ROOT}"/*) ;;
  *) echo "target escaped v4 root" >&2; exit 2 ;;
esac
case "${EVIDENCE_DIR}" in
  "${V4_ROOT}"/*) ;;
  *) echo "evidence escaped v4 root" >&2; exit 2 ;;
esac
if [[ ! -d "${V4_ROOT}/primary-worktree" || ! -f "${V4_ROOT}/primary-worktree/.git" ]]; then
  echo "fresh primary worktree is missing" >&2
  exit 2
fi
if [[ -e "${TARGET}" ]]; then
  echo "target already exists; refusing a non-fresh CP310 target" >&2
  exit 2
fi
if [[ ! -v MTHREADS_VISIBLE_DEVICES || -z "${MTHREADS_VISIBLE_DEVICES}" ]]; then
  echo "scheduler mapping is missing" >&2
  exit 2
fi
case "${MTHREADS_VISIBLE_DEVICES}" in
  *,*|all) echo "scheduler mapping is not one inherited token" >&2; exit 2 ;;
esac

mkdir -p "${EVIDENCE_DIR}" "${V4_ROOT}/runtime/tmp" "${V4_ROOT}/runtime/xdg-cache" \
  "${V4_ROOT}/runtime/pytest" "${V4_ROOT}/runtime/oracle-only" "${V4_ROOT}/build"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="${V4_ROOT}/runtime/python-pycache"
export PYTHONPATH=
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
export MAX_JOBS=2
export TMPDIR="${V4_ROOT}/runtime/tmp"
export XDG_CACHE_HOME="${V4_ROOT}/runtime/xdg-cache"
export PYTEST_ADDOPTS="-p no:cacheprovider"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset RMSNORM_EXPECTED_MAPPING_SHA256 RMSNORM_DEVICE_SELECTOR RMSNORM_NATIVE_MUTATION
printf 'V4_PLATFORM_BEGIN\n' > "${PLATFORM_LOG}"

emit() {
  local line="$*"
  printf '%s\n' "${line}"
  printf '%s\n' "${line}" >> "${PLATFORM_LOG}"
}

run_phase() {
  local name=$1
  local log=$2
  shift 2
  emit "PHASE ${name} START"
  set +e
  "$@" > "${log}" 2>&1
  local rc=$?
  set -e
  local bytes lines sha
  bytes=$(wc -c < "${log}")
  lines=$(wc -l < "${log}")
  sha=$(sha256sum "${log}" | awk '{print $1}')
  emit "PHASE ${name} END rc=${rc} bytes=${bytes} lines=${lines} sha256=${sha}"
  if (( bytes > MAX_LOG_BYTES )); then
    echo "${name} detailed log exceeded bounded limit" >&2
    return 2
  fi
  if (( rc != 0 )); then
    return "${rc}"
  fi
}

ASSETS="${ROOT}"
OFFLINE_LOG="${EVIDENCE_DIR}/offline_gate.log"
ARTIFACT_LOG="${EVIDENCE_DIR}/artifact_sha256.log"
ORACLE_LOG="${EVIDENCE_DIR}/oracle_generation.log"
TEST_LOG="${EVIDENCE_DIR}/native_tests.log"
FRESH_LOG="${EVIDENCE_DIR}/fresh_load_run.log"
VERSION_LOG="${EVIDENCE_DIR}/version_matrix.log"
TERMINAL_LOG="${EVIDENCE_DIR}/terminal_lineage.log"

run_phase artifact_sha256 "${ARTIFACT_LOG}" bash -c 'cd "$1" && sha256sum -c SHA256SUMS' bash "${ARTIFACT_DIR}"
run_phase offline_bootstrap "${OFFLINE_LOG}" /usr/bin/python3 -B -S "${ASSETS}/rmsnorm_offline_gate.py" \
  --artifact-dir "${ARTIFACT_DIR}" \
  --requirements "${ASSETS}/rmsnorm_requirements_cp310.txt" \
  --target "${TARGET}" --assets "${ASSETS}" --evidence-dir "${EVIDENCE_DIR}" --v4-root "${V4_ROOT}"

ORACLE_ONLY="${V4_ROOT}/runtime/oracle-only"
ln -s "${TARGET}/site-packages/numpy" "${ORACLE_ONLY}/numpy"
ln -s "${TARGET}/site-packages/numpy.libs" "${ORACLE_ONLY}/numpy.libs"
export RMSNORM_ORACLE_DIR="${EVIDENCE_DIR}/oracle"
export RMSNORM_ORACLE_ONLY="${ORACLE_ONLY}"
export RMSNORM_NUMPY_ONLY=1
run_phase oracle_generation "${ORACLE_LOG}" "${TARGET}/bin/python" -B "${ASSETS}/rmsnorm_freeze_oracle.py" --output-dir "${RMSNORM_ORACLE_DIR}"
unset RMSNORM_NUMPY_ONLY RMSNORM_ORACLE_ONLY

mkdir -p "${V4_ROOT}/build/pytest-production" "${V4_ROOT}/build/mutations" \
  "${V4_ROOT}/build/fresh-load"
export RMSNORM_BUILD_DIR="${V4_ROOT}/build/pytest-production"
export RMSNORM_MUTATION_BUILD_ROOT="${V4_ROOT}/build/mutations"
unset RMSNORM_NATIVE_MUTATION
run_phase native_matrix "${TEST_LOG}" bash -c 'cd "$1" && "$2" -B -m pytest -q -s -p no:cacheprovider rmsnorm_test.py' \
  bash "${ASSETS}" "${TARGET}/bin/python"

export RMSNORM_BUILD_DIR="${V4_ROOT}/build/fresh-load"
unset RMSNORM_NATIVE_MUTATION
run_phase fresh_load "${FRESH_LOG}" bash -c 'cd "$1" && "$2" -B rmsnorm_fresh_smoke.py' \
  bash "${ASSETS}" "${TARGET}/bin/python"

export RMSNORM_BUILD_DIR="${V4_ROOT}/build/fresh-load"
run_phase version_loader "${VERSION_LOG}" "${TARGET}/bin/python" -B "${ASSETS}/rmsnorm_version_gate.py" \
  --artifact-dir "${ARTIFACT_DIR}" --target "${TARGET}" --extension-dir "${V4_ROOT}/build" \
  --build-log "${TEST_LOG}" --fresh-log "${FRESH_LOG}" --evidence-dir "${EVIDENCE_DIR}"

run_phase terminal_prepare "${TERMINAL_LOG}" "${TARGET}/bin/python" -B "${ASSETS}/rmsnorm_terminal_gate.py" \
  --repo "${V4_ROOT}/primary-worktree" --evidence-dir "${EVIDENCE_DIR}" --mode prepare

bytecode_files=$(find "${V4_ROOT}" -type f \( -name '*.pyc' -o -name '*.pyo' \) | wc -l)
bytecode_dirs=$(find "${V4_ROOT}" -type d \( -name '__pycache__' -o -name '.pytest_cache' -o -name '.mypy_cache' -o -name '.ruff_cache' \) | wc -l)
printf '{"bytecode_files":%s,"bytecode_cache_dirs":%s,"python_no_bytecode":true,"pytest_cache_disabled":true,"py_compile_invoked":false}\n' \
  "${bytecode_files}" "${bytecode_dirs}" > "${EVIDENCE_DIR}/no_bytecode.json"
if (( bytecode_files != 0 || bytecode_dirs != 0 )); then
  echo "bytecode or cache residue detected before terminal gate" >&2
  exit 2
fi

printf '{"offline":true,"dynamic_gpu":true,"target_arch":"mp_31","no_eager_fallback":true,"python_no_bytecode":true,"all_buffer_canaries":true,"isolated_numpy_oracle":true,"native_fault_injection":true,"one_fresh_cp310_target":true,"bounded_platform_output":true,"primary_worktree_terminal_gate":true,"strict_clean_including_ignored":true,"all_runtime_state_under_outputs":true}\n' \
  > "${EVIDENCE_DIR}/harness_contract.json"
emit "PHASE evidence_prepare END rc=0"
emit "V4_PLATFORM_COMPLETE"

platform_bytes=$(wc -c < "${PLATFORM_LOG}")
platform_lines=$(wc -l < "${PLATFORM_LOG}")
platform_sha=$(sha256sum "${PLATFORM_LOG}" | awk '{print $1}')
if (( platform_bytes > 65536 )); then
  echo "platform summary exceeded bounded limit" >&2
  exit 2
fi
printf '{"platform_output":"platform_output.log","bytes":%s,"lines":%s,"sha256":"%s","truncated":false,"complete_marker":true,"max_bytes":65536}\n' \
  "${platform_bytes}" "${platform_lines}" "${platform_sha}" > "${EVIDENCE_DIR}/bounded_output.json"

MANIFEST="${EVIDENCE_DIR}/evidence_manifest.sha256"
(cd "${EVIDENCE_DIR}" && find . -type f ! -name "$(basename "${MANIFEST}")" -printf '%P\0' | sort -z | xargs -0 -r sha256sum) > "${MANIFEST}"
(cd "${EVIDENCE_DIR}" && sha256sum -c "$(basename "${MANIFEST}")" > /dev/null)

# Final mode emits no output and has the ordinary and ignored-inclusive git
# status subprocesses as its last operations.  A successful return is the
# terminal primary-worktree gate; no cleanup or status command follows it.
"${TARGET}/bin/python" -B "${ASSETS}/rmsnorm_terminal_gate.py" \
  --repo "${V4_ROOT}/primary-worktree" --evidence-dir "${EVIDENCE_DIR}" \
  --manifest "${MANIFEST}" --mode final > /dev/null 2>&1

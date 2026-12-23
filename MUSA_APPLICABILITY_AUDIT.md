# MUSA 5.2.0 applicability and dependency audit

This is a repository-owned scope baseline for the MUSA applicability review.
It is an applicability audit, not a claim that this repository supports MUSA or that any
GPU implementation is correct.

## Decision

**INCONCLUSIVE for a MUSA 5.2.0 adaptation.** No MUSA/HIP/ROCm implementation or dependency
is present in the pinned source, while several CUDA/NVIDIA-bound deploy surfaces and two
repository-owned GPU compute families are present. The assigned resource is CPU-only, the
MUSA runtime is not installed, and dynamic MUSA execution therefore cannot be established.
No GPU probe, CUDA-to-MUSA rename, or MUSA code was added.

The next action is to obtain a vendor-provided MUSA 5.2.0 runtime/container and its exact
PyTorch/Triton integration artifacts, then validate the bounded candidate in §6. If that
runtime does not provide the required Triton backend, the candidate is **NO_GO** for a
Triton port; do not substitute a purportedly equivalent implementation in this audit.

Harness facts: node `MTT S5000 host`; profile `musa-scope-dependency-audit-v1`; runtime target
`musa-5.2.0`; resource `cpu`; one assigned CPU; `OMP_NUM_THREADS=2`; no GPU indices;
`commit_early=true`; `no_fake_port=true`; `audit_inside_queued_task=true`.

## Exact source identity

All census commands below read the queued repository commit, not catalog text:

```text
source commit: 1fb66f059ee427c5a3678b3117ef73aab042b458
source tree:   160cfb370db46171bad2ad5c4aa0b3ee7507a982
source subject: chore: Regenerate all playbooks
source state:  detached HEAD; clean before audit
```

Reproduce the identity and initial state with:

```bash
SOURCE=1fb66f059ee427c5a3678b3117ef73aab042b458
git rev-parse HEAD
git rev-parse HEAD^{tree}
git status --porcelain=v1
```

The audit commit is intentionally separate from that source commit so the source remains
an immutable comparison point.

## Language and build/source census

`git ls-files` reports **993 tracked files** at the source commit. The extension census is:

| Extension/class | Files |
|---|---:|
| `.py` | 118 |
| `.sh` | 99 |
| `.ts` / `.tsx` | 160 / 204 |
| `.js` / `.mjs` | 9 / 6 |
| `.ipynb` | 5 |
| `.yaml` / `.yml` | 47 / 16 |
| `.md` | 154 |
| native GPU/source extensions (`.cu`, `.cuh`, `.hip`, `.cpp`, `.cc`, `.cxx`, `.c`, `.h`, `.hpp`, `.metal`, `.sycl`, `.cl`) | **0** |

The deterministic command used for this table is:

```bash
git ls-files | awk '
  function b(p,n,a){n=split(p,a,"/");return a[n]}
  function e(p,n,a){p=b(p);n=split(p,a,".");return n>1?"." tolower(a[n]):"[no extension]"}
  {c[e($0)]++} END {for (x in c) print c[x] "\t" x}' | sort -k1,1nr -k2,2
```

Build/dependency descriptors at the same commit:

| Descriptor | Count | Exact path census command |
|---|---:|---|
| `requirements*.txt` | 11 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)requirements[^/]*\.txt$'` |
| `pyproject.toml` | 2 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)pyproject\.toml$'` |
| `uv.lock` | 2 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)uv\.lock$'` |
| `package.json` / `package-lock.json` | 4 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)package(-lock)?\.json$'` |
| `Dockerfile*` | 26 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)Dockerfile[^/]*$'` |
| Compose YAML | 16 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)(docker-compose\|compose).*\.ya?ml$'` |
| `Makefile` | 1 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)(Makefile\|makefile)$'` |
| `CMakeLists.txt` | **0** | same command with `CMakeLists\.txt` |
| Ansible config (`ansible.cfg`, `galaxy.yml`, `requirements.yml/yaml`) | **0** | same command with those names |
| role directories (`roles/` or `role/`) | **0** | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)roles?/'` |
| API-catalog endpoint YAML (`endpoint-production/test.yaml`) | 37 | `git ls-tree -r --name-only "$SOURCE" \| rg '(^\|/)endpoint-(production\|test)\.yaml$'` |

The 11 requirement paths are:

```text
nvidia/multi-sparks-through-switch/assets/spark_cluster_setup/requirements.txt
nvidia/single-cell/assets/setup/requirements.txt
nvidia/station-kernel-dev-ft/assets/requirements.txt
nvidia/station-txt2kg/assets/deploy/services/gpu-viz/requirements-remote-webgpu.txt
nvidia/station-txt2kg/assets/deploy/services/gpu-viz/requirements.txt
nvidia/station-txt2kg/assets/deploy/services/sentence-transformers/requirements.txt
nvidia/station-txt2kg/assets/scripts/requirements.txt
nvidia/txt2kg/assets/deploy/services/gpu-viz/requirements-remote-webgpu.txt
nvidia/txt2kg/assets/deploy/services/gpu-viz/requirements.txt
nvidia/txt2kg/assets/deploy/services/sentence-transformers/requirements.txt
nvidia/txt2kg/assets/scripts/requirements.txt
```

There is no Ansible role graph to adapt. The sole lexical `roles:` hit is an embedded
field in `nvidia/vibe-coding/README.md:161`, not an Ansible playbook. Endpoint YAML is
API-catalog metadata, not Ansible.

## GPU API and device-path census

The following counts are lexical searches restricted to executable/source extensions at
the pinned commit. They are evidence of surfaces to review, not proof that every match is
executed. Each path list is sorted and de-duplicated by the command shown.

| Search | Files | Matching lines | Interpretation |
|---|---:|---:|---|
| `torch.cuda` in `.py`/`.sh` | 25 | 106 | CUDA device/runtime calls |
| explicit `cuda` device expressions (`torch.device`, `device=`, `.to`, `.cuda`) | 20 | 38 | hard-coded device selection |
| Triton token in `.py`/`.sh` | 4 | 20 | repository-owned JIT kernel code |
| RAPIDS/CuPy (`cudf`, `cuml`, `cugraph`, `cupy`) | 17 | 124 | GPU-viz/data paths and optional acceleration |
| cuTile/`from cuda` | 2 | 39 | cuTile FMHA tutorial/analysis |
| native CUDA/HIP API or compiler in native/source extensions | 0 | 0 | no native extension migration point |
| MUSA, `torch_musa`, HIP, `hipcc`, ROCm | **0** | **0** | no in-repository MUSA/HIP implementation |

Reproduce the key negative and positive gates:

```bash
SOURCE=1fb66f059ee427c5a3678b3117ef73aab042b458
git grep -I -n -i -E \
  '(^|[^[:alnum:]_])(musa|torch_musa|hip|hipcc|rocm)([^[:alnum:]_]|$)' "$SOURCE" -- \
  '*.py' '*.sh' '*.ts' '*.tsx' '*.js' '*.mjs' '*.cu' '*.cuh' '*.hip' '*.cpp' '*.cc' '*.c' '*.h' '*.hpp'
git grep -I -l -E 'torch\.cuda' "$SOURCE" -- '*.py' '*.sh' | sed 's#^[^:]*:##' | sort -u
git grep -I -l -E '(^|[^[:alnum:]_])triton([^[:alnum:]_]|$)' "$SOURCE" -- '*.py' '*.sh' | sed 's#^[^:]*:##' | sort -u
git grep -I -l -E '(^|[^[:alnum:]_])(cupy|cudf|cuml|cugraph)([^[:alnum:]_]|$)' "$SOURCE" -- '*.py' '*.sh' | sed 's#^[^:]*:##' | sort -u
```

The 25 `torch.cuda` paths are:

```text
nvidia/cutile-kernels/assets/fmha_optimization_tutorial.py
nvidia/cutile-kernels/assets/fmha_scaling_analysis.py
nvidia/dgx-dashboard/assets/jupyter-cell.py
nvidia/pytorch-fine-tune/assets/Llama3_70B_qLoRA_finetuning.py
nvidia/station-kernel-dev-ft/assets/benchmark_kernels.py
nvidia/station-kernel-dev-ft/assets/cross_entropy_test.py
nvidia/station-kernel-dev-ft/assets/finetune_baseline.py
nvidia/station-kernel-dev-ft/assets/finetune_optimized.py
nvidia/station-kernel-dev-ft/assets/profile_baseline.py
nvidia/station-nvfp4-pretraining/assets/pretrain_llama.py
nvidia/station-rec-sys/assets/app.py
nvidia/station-rec-sys/assets/benchmark_retrieval.py
nvidia/station-rec-sys/assets/extract_embeddings.py
nvidia/station-rec-sys/assets/patches/HLLM/trainer.py
nvidia/station-rec-sys/assets/pricing_agent.py
nvidia/station-rec-sys/assets/setup.sh
nvidia/station-rec-sys/assets/train_reranker_lightgbm.py
nvidia/station-txt2kg/assets/deploy/services/vllm/launch_server.sh
nvidia/station-txt2kg/assets/scripts/gnn/arangodb_txt2kg.py
nvidia/station-txt2kg/assets/scripts/gnn/preprocess_data.py
nvidia/station-txt2kg/assets/scripts/gnn/train_test_gnn.py
nvidia/txt2kg/assets/deploy/services/vllm/launch_server.sh
nvidia/txt2kg/assets/scripts/gnn/arangodb_txt2kg.py
nvidia/txt2kg/assets/scripts/gnn/preprocess_data.py
nvidia/txt2kg/assets/scripts/gnn/train_test_gnn.py
```

The four Triton paths are `nvidia/cutile-kernels/assets/fmha_optimization_tutorial.py`,
`nvidia/cutile-kernels/assets/fmha_scaling_analysis.py`,
`nvidia/station-kernel-dev-ft/assets/cross_entropy_kernel.py`, and
`nvidia/station-kernel-dev-ft/assets/rmsnorm_kernel.py`. The 17 RAPIDS/CuPy paths are
the `cvar_utils.py` optional-CuPy path, `station-topic-modeling`'s `run_app.sh` and
`topic_modeling_app.py`, and the corresponding 7 GPU-viz Python/shell files under each
of `nvidia/station-txt2kg` and `nvidia/txt2kg`.

## Dependency disposition

The manifest scan (`git grep -I -i -E 'torch|triton|cudf|cuml|cugraph|cupy|rapids|cuda|cudnn|nccl|cuopt|jax|nvidia[-_]|vllm|tensorrt|llama|onnxruntime-gpu|numba|rapids-singlecell|torch-geometric'` over the 62 descriptor files) finds GPU-related tokens in **47 files / 1,194 lines**. The relevant dispositions are:

| Repository surface | Exact evidence | MUSA disposition |
|---|---|---|
| Kernel-dev candidate | `nvidia/station-kernel-dev-ft/assets/Dockerfile` is `nvcr.io/nvidia/pytorch:26.01-py3` and says the image supplies CUDA/Triton; `assets/requirements.txt` pins `transformers==5.5.0`, `accelerate==1.13.0`, `datasets==4.8.4`, `tabulate==0.9.0` | No MUSA wheel, runtime, or Triton-MUSA backend is declared |
| JAX | `nvidia/jax/assets/Dockerfile`: `nvidia/cuda:13.0.1-runtime-ubuntu24.04`, `jax[cuda13]==0.7.2` | CUDA-only base and extra |
| Portfolio optimization | `nvidia/portfolio-optimization/assets/setup/pyproject.toml` extras `cuml-cu12/cu13==25.10.*`, `cuopt-cu12/cu13==25.10.*`; NVIDIA index `https://pypi.nvidia.com`; `uv.lock` resolves CUDA toolkit 12.9.1/13.0.0 and CUDA Python 12.9.4/13.0.3 | CUDA/RAPIDS wheels cannot be assumed to run on MUSA |
| Single-cell | `nvidia/single-cell/assets/setup/requirements.txt`: `rapids-singlecell==0.13.4`, `numba==0.61.2`; setup invokes `mamba` | No MUSA equivalent declared |
| txt2kg GPU-viz (duplicated trees) | `nvidia/{station-txt2kg,txt2kg}/assets/deploy/services/gpu-viz/requirements*.txt`; comments say `cudf`, `cugraph`, `cuml`, `cupy` come from NVIDIA PyG images; Docker bases are `nvcr.io/nvidia/pyg:25.03/25.05/25.08-py3` | Image-provided NVIDIA/RAPIDS stack, no MUSA path |
| Chatbot lock | `nvidia/multi-agent-chatbot/assets/backend/uv.lock` resolves `torch`, `torchvision`, `triton` and `nvidia-*-cu12` wheels; Compose uses TensorRT-LLM | Transitive CUDA 12 artifacts, not MUSA |
| Comfy/Flux/Nanochat and other NGC playbooks | 13 Dockerfiles use `FROM nvcr.io/nvidia/...`; Comfy explicitly strips `onnxruntime-gpu` for arm64 and installs CPU `onnxruntime` | Deployment images are NVIDIA-specific |

No MUSA package name, repository, wheel URL, or lock entry occurs in any dependency
descriptor. The token-boundary check below returns zero lines (and avoids treating random
lock-file integrity/base64 text as a package name). The scan does not authorize replacing
these dependencies.

```bash
git grep -I -n -i -w -E 'musa|torch_musa|hip|hipcc|rocm' "$SOURCE" -- \
  '*requirements*.txt' '*/pyproject.toml' '*/uv.lock' '*/package.json' \
  '*/package-lock.json' '*/Dockerfile*' '*docker-compose*.yml' '*docker-compose*.yaml' \
  '*compose*.yml' '*compose*.yaml' '*/Makefile'
```

## Deploy-time GPU-stack bindings versus compute code

Deploy-time bindings are separate from repository-owned algorithms:

- 26 Dockerfiles and 16 Compose files are tracked; 13 Dockerfiles start from
  `nvcr.io/nvidia/*` and one from `nvidia/cuda:*`.
- Compose has `driver: nvidia` in **14 files / 21 lines**. Twelve descriptor files contain
  `CUDA_VISIBLE_DEVICES` (14 lines); two contain `NVIDIA_VISIBLE_DEVICES` and two contain
  `NVIDIA_DRIVER_CAPABILITIES`.
- Seven shell launchers pass `--gpus`; 13 shell files call `nvidia-smi`.
- Four Compose files set `OLLAMA_LLM_LIBRARY` (`cuda_v13`), two set
  `CUDA_MANAGED_FORCE_DEVICE_ALLOC`, and two set `PYTORCH_CUDA_ALLOC_CONF`.

These are container/driver/runtime assumptions, not evidence that a MUSA backend exists.
An eventual MUSA deployment review must address image provenance, device injection,
environment variables, NCCL/TensorRT/vLLM/Ollama bindings, and validation commands
independently of any kernel rewrite.

The repository-owned compute code is the 4-file Triton family, the 25-file `torch.cuda`
surface, the 17-file RAPIDS/CuPy surface, and the 2-file cuTile tutorial. Shell network
and container orchestration, endpoint metadata, TypeScript UI code, and CPU fallback
branches are not GPU kernels.

## Bounded next slice (candidate, not implemented here)

The smallest honest production-facing migration candidate is the existing training-kernel demo under
`nvidia/station-kernel-dev-ft/assets/`:

```text
rmsnorm_kernel.py       @triton.jit forward/backward RMSNorm; torch.autograd.Function
cross_entropy_kernel.py @triton.jit online-softmax forward/backward loss
rmsnorm_test.py         ReferenceLlamaRMSNorm forward/backward oracle
cross_entropy_test.py   torch.nn.CrossEntropyLoss forward/backward oracle
benchmark_kernels.py    torch.cuda.Event and peak-memory comparison
profile_baseline.py     torch.profiler and optional kernel replacement
finetune_baseline.py    vanilla LLaMA training path
finetune_optimized.py   monkey-patched Triton training path
Dockerfile              NVIDIA PyTorch/CUDA/Triton base
requirements.txt        transformers, accelerate, datasets, tabulate
```

The exact current device APIs are `torch.cuda.*`, `torch.device("cuda")`,
`device="cuda"`, `.cuda()`, `@triton.jit`, `triton.language as tl`, and
`torch.profiler`. The offline source supplies the PyTorch reference oracles and the
four Python requirements above, but it does **not** supply MUSA 5.2.0 runtime libraries,
`torch_musa`, a MUSA-enabled Triton compiler/backend, a MUSA container, or device-query
tools. Those are prerequisites, not dependencies to invent in this commit.

The current README build/run entry points for this slice are `docker build -t
kernel-dev-ft .`, the documented `docker run ... --gpus '"device=N"' ... kernel-dev-ft`,
then `python rmsnorm_test.py`, `python cross_entropy_test.py`,
`python benchmark_kernels.py`, and `python profile_baseline.py`. They are CUDA/NVIDIA
commands today; the MUSA container's documented build and device-injection command must
replace them after the missing artifacts are supplied. The CPU/PyTorch oracles are the
`ReferenceLlamaRMSNorm` class in `rmsnorm_test.py` and `torch.nn.CrossEntropyLoss` in
`cross_entropy_test.py`; the current test entry points hard-code CUDA tensors, so no CPU
test pass is claimed here.

When those artifacts are supplied, the dynamic validation plan is:

1. Record the vendor's exact MUSA 5.2.0 device/runtime query and package versions; refuse
   to proceed if the runtime or `torch_musa` import is absent.
2. Build/run the candidate in the vendor MUSA container using the container's documented
   device injection (the current `--gpus`/`driver: nvidia` settings are not reusable).
3. Run the RMSNorm and cross-entropy tests against their CPU/PyTorch oracles, covering
   FP32 and BF16 forward, input-gradient, weight-gradient, loss-gradient, and the exact
   tolerances already encoded in the tests.
4. Only after correctness passes, run the benchmark and profile scripts; compare baseline
   and custom results on the same MUSA device and retain logs. A missing Triton backend,
   failed oracle, or unavailable device is **NO_GO**, never a GO.

This plan deliberately does not assert a MUSA device string or vendor command that is
not present in the repository. It also does not claim that a CUDA Triton kernel is portable
to MUSA merely because both are GPU targets.

## Validation performed in this CPU task

Read-only checks run from the pinned worktree:

```text
tracked files: 993
Python AST: 118 files; 1 pre-existing error:
  nvidia/multi-sparks-through-switch/assets/spark_cluster_setup/spark_cluster_setup.py:185
  SyntaxError: f-string: unmatched '['
candidate AST: 8 files; 0 errors
shell syntax: 99 files; bash -n exit 0
JSON: 31 files; jq errors 0
Docker client: 29.5.1; daemon unavailable (no /var/run/docker.sock)
python: absent; python3 is 3.10.12
nvidia-smi: absent; nvcc: absent; ansible-playbook: absent
GPU device nodes: 0
PyYAML/yq parser: absent; YAML execution was not claimed
```

The full Python syntax error is unrelated to the kernel candidate but prevents a whole
repository “all source passes” claim. No Docker build, model download, GPU benchmark,
MUSA import, or dynamic validation was attempted under the CPU-only contract.

## Limitations and hand-off

This document freezes applicability at the exact source commit above. It does not certify
MUSA 5.2.0 compatibility, performance, numerical correctness, container support, or any
whole-project support level. The next task must attach vendor MUSA 5.2.0 artifacts and
re-run the bounded validation plan; until then the correct status remains **INCONCLUSIVE**.

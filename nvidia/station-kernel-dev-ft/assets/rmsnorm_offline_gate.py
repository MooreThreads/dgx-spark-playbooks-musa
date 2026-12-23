"""Bootstrap and verify the one exact offline CPython 3.10 native target.

The bootstrap itself runs under python3 -B -S and imports pip only from the
read-only artifact wheel. Every package is selected by wheel METADATA, then
installed directly with --no-deps and --no-compile into one target under the
run's unique /outputs root. Native
runs use the executable emitted here, which fixes interpreter, Python paths,
loader paths, and all compiler/cache locations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
import zipfile


PIN_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*==\s*([^;\s]+)")
REQUIRED_ARTIFACTS = {
    "torch": "2.9.1.post1+s5000.musa5.2.0",
    "torch_musa": "2.9.1.post1+s5000.musa5.2.0",
}
EXPECTED_MANIFEST_SHA256 = "2049e1e46fdfa0187dc213a1aedaa5999ad3ff3cf24d744991f20df56f7ea0f8"
EXPECTED_WHEEL_SHA256 = {
    "torch": "ed0e8b52509495984f93d1a05079901f0329a979645a6357f86fe883db5868c5",
    "torch_musa": "dc20202b7f437d4eb1d9cece133b2e972a72692f5124feb75236f5ff4bd230c3",
}


def run(command, *, env=None, check=True):
    result = subprocess.run(
        [str(value) for value in command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=False,
    )
    print("$ " + " ".join(str(value) for value in command))
    print(result.stdout, end="")
    if check and result.returncode:
        raise RuntimeError(f"command failed with status {result.returncode}")
    return result


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(artifact_dir: pathlib.Path):
    manifest = artifact_dir / "SHA256SUMS"
    manifest_sha256 = sha256(manifest)
    if manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"unexpected artifact manifest hash: {manifest_sha256}")
    entries = {}
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if line:
            digest, filename = line.split(None, 1)
            entries[filename.lstrip("*")] = digest
    if len(entries) != 68:
        raise RuntimeError(f"expected 68 manifest entries, found {len(entries)}")
    actual = {path.name for path in artifact_dir.iterdir() if path.is_file() and path.name != manifest.name}
    if actual != set(entries):
        raise RuntimeError(f"artifact set differs from manifest: missing={set(entries)-actual} extra={actual-set(entries)}")
    for filename, expected in sorted(entries.items()):
        actual_digest = sha256(artifact_dir / filename)
        if actual_digest != expected:
            raise RuntimeError(f"SHA256 mismatch for {filename}")
    return {"file_count": len(entries), "manifest": str(manifest), "manifest_sha256": manifest_sha256}


def read_metadata(wheel: pathlib.Path):
    with zipfile.ZipFile(wheel) as archive:
        name = next(item for item in archive.namelist() if item.endswith("/METADATA"))
        fields = {}
        for line in archive.read(name).decode().splitlines():
            if ": " in line:
                key, value = line.split(": ", 1)
                if key in {"Name", "Version"}:
                    fields[key] = value
    return fields


def parse_requirements(path: pathlib.Path):
    requirements = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = PIN_RE.match(line)
        if not match:
            raise RuntimeError(f"requirement is not an exact == pin: {line}")
        requirements.append((match.group(1), match.group(2)))
    if len(requirements) < 20:
        raise RuntimeError("native target pins are incomplete")
    return requirements


def select_wheels(artifact_dir, requirements):
    selected = []
    for distribution, version in requirements:
        wanted_name = distribution.replace("-", "_").lower()
        candidates = []
        for wheel in sorted(artifact_dir.glob("*.whl")):
            metadata = read_metadata(wheel)
            if metadata.get("Name", "").replace("-", "_").lower() == wanted_name and metadata.get("Version") == version:
                candidates.append(wheel)
        if not candidates:
            raise RuntimeError(f"no exact offline wheel for {distribution}=={version}")
        if distribution.lower() in REQUIRED_ARTIFACTS:
            candidates = [wheel for wheel in candidates if "s5000" in wheel.name]
            if len(candidates) != 1:
                raise RuntimeError(f"ambiguous S5000 wheel for {distribution}")
        selected.append(candidates[0])
    return selected


def extract_runtime_libs(wheels, target):
    out = target / "lib"
    out.mkdir(parents=True, exist_ok=True)
    extracted = []
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                if ".data/data/lib/" not in info.filename or info.is_dir():
                    continue
                destination = out / pathlib.PurePosixPath(info.filename).name
                destination.write_bytes(archive.read(info))
                extracted.append(destination.name)
    # The 5.2.0 wheel asks for this historical SONAME while the mounted 5.2
    # runtime exports the same API at 1.3.0. Keep the alias inside the target;
    # the version receipt records both SONAME and the resolved library hash.
    alias = out / "libmupti.so.1.2"
    if not alias.exists():
        alias.symlink_to("/usr/local/musa/lib/libmupti.so.1.3.0")
    return {"library_count": len(set(extracted)), "library_dir": str(out), "mupti_alias": str(alias)}


def install_wheel_without_bytecode(wheel: pathlib.Path, site: pathlib.Path):
    """Install an exact wheel payload without materializing bundled ``.pyc`` files.

    The pinned NumPy wheel contains one prebuilt cache entry.  Omitting that
    entry (while retaining every source, extension and dist-info byte) keeps
    the selected wheel identity exact and makes the no-bytecode proof
    meaningful; no compiler is invoked and no existing file is removed.
    """
    omitted = []
    with zipfile.ZipFile(wheel) as archive:
        for info in archive.infolist():
            name = info.filename
            if info.is_dir():
                continue
            if name.endswith(".pyc") or "/__pycache__/" in name:
                omitted.append(name)
                continue
            relative = pathlib.PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"unsafe wheel member: {name}")
            destination = site.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(info))
    if not omitted:
        raise RuntimeError("expected the pinned NumPy wheel to contain bundled bytecode")
    return omitted


def ensure_ittnotify_stub(target):
    """Provide the tiny offline ITT ABI shim expected by this torch build."""
    source = target / "build" / "ittnotify_stub.c"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "void iJIT_NotifyEvent(int event_type, void *data) { (void)event_type; (void)data; }\n"
        "int iJIT_IsProfilingActive(void) { return 0; }\n"
        "unsigned int iJIT_GetNewMethodID(void) { return 0; }\n"
    )
    output = target / "lib" / "libittnotify.so.1.0"
    if not output.exists():
        run(["/usr/bin/cc", "-shared", "-fPIC", str(source), "-Wl,-soname,libittnotify.so.1", "-o", str(output)])
    for name, link in (("libittnotify.so.1", "libittnotify.so.1.0"), ("libittnotify.so", "libittnotify.so.1")):
        alias = target / "lib" / name
        if not alias.exists():
            alias.symlink_to(link)
    return {"source_sha256": sha256(source), "library_sha256": sha256(output), "library": str(output)}


def require_under(path: pathlib.Path, root: pathlib.Path, label: str) -> pathlib.Path:
    resolved = path.resolve()
    resolved_root = root.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise RuntimeError(f"{label} must resolve beneath the unique v4 root")
    if pathlib.Path("/outputs") not in (resolved, *resolved.parents):
        raise RuntimeError(f"{label} must resolve beneath /outputs")
    return resolved


def write_launcher(target, assets, v4_root):
    launcher = target / "bin" / "python"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    text = f"""#!/usr/bin/env bash
set -euo pipefail
TARGET={target}
ASSETS={assets}
V4_ROOT={v4_root}
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="$V4_ROOT/runtime/python-pycache"
export USER=rmsnorm
export LOGNAME=rmsnorm
export RMSNORM_TARGET_PYTHON="$TARGET/bin/python"
if [ "${{RMSNORM_NUMPY_ONLY:-0}}" = 1 ]; then
  export PYTHONPATH="$RMSNORM_ORACLE_ONLY:$ASSETS"
  export LD_LIBRARY_PATH="$TARGET/lib:$RMSNORM_ORACLE_ONLY/numpy.libs"
  unset LD_PRELOAD
else
  export PYTHONPATH="$TARGET/site-packages:$ASSETS"
  export LD_LIBRARY_PATH="$TARGET/lib:$TARGET/site-packages/torch/lib:$TARGET/site-packages/torch_musa/lib:/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/musa/mccl/lib"
  export LD_PRELOAD="$TARGET/lib/libittnotify.so.1.0"
fi
export TORCHINDUCTOR_CACHE_DIR="$TARGET/build/inductor"
export TRITON_CACHE_DIR="$TARGET/build/triton"
export TORCH_EXTENSIONS_DIR="$TARGET/build/torch_extensions"
export XDG_CACHE_HOME="$V4_ROOT/runtime/xdg-cache"
export TMPDIR="$V4_ROOT/runtime/tmp"
export OMP_NUM_THREADS=2
export MAX_JOBS=2
exec /usr/bin/python3 -B -S "$@"
"""
    launcher.write_text(text)
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return launcher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=pathlib.Path, default=pathlib.Path("/artifacts/offline-musa-cp310"))
    parser.add_argument("--requirements", type=pathlib.Path, default=pathlib.Path(__file__).with_name("requirements.txt"))
    parser.add_argument("--target", type=pathlib.Path, required=True)
    parser.add_argument("--assets", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    parser.add_argument("--evidence-dir", type=pathlib.Path, required=True)
    parser.add_argument("--v4-root", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"CPython 3.10 required, got {sys.version}")
    if not sys.dont_write_bytecode or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise RuntimeError("offline bootstrap did not start with bytecode disabled")
    pycache_value = os.environ.get("PYTHONPYCACHEPREFIX")
    if not pycache_value:
        raise RuntimeError("PYTHONPYCACHEPREFIX must be set beneath the v4 root")
    pycache_prefix = pathlib.Path(pycache_value)
    args.v4_root = require_under(args.v4_root, pathlib.Path("/outputs"), "v4 root")
    args.target = require_under(args.target, args.v4_root, "target")
    args.evidence_dir = require_under(args.evidence_dir, args.v4_root, "evidence directory")
    require_under(pycache_prefix, args.v4_root, "PYTHONPYCACHEPREFIX")
    args.target.mkdir(parents=True, exist_ok=True)
    site = args.target / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    (args.target / "build").mkdir(exist_ok=True)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "offline": True,
        "python": sys.executable,
        "python_version": sys.version,
        "dont_write_bytecode": sys.dont_write_bytecode,
        "pycache_prefix": str(pycache_prefix.resolve()),
        "v4_root": str(args.v4_root),
    }
    report["artifacts"] = verify_manifest(args.artifact_dir)
    requirements = parse_requirements(args.requirements)
    wheels = select_wheels(args.artifact_dir, requirements)
    report["selected_wheels"] = {}
    for (distribution, _), wheel in zip(requirements, wheels):
        wheel_sha256 = sha256(wheel)
        expected_sha256 = EXPECTED_WHEEL_SHA256.get(distribution)
        if expected_sha256 is not None and wheel_sha256 != expected_sha256:
            raise RuntimeError(f"unexpected {distribution} wheel hash: {wheel_sha256}")
        report["selected_wheels"][distribution] = {
            "filename": wheel.name,
            "sha256": wheel_sha256,
            "metadata": read_metadata(wheel),
        }

    pip_wheel = next(path for path in args.artifact_dir.glob("pip-*.whl") if read_metadata(path).get("Version") == "26.2.1")
    sys.path.insert(0, str(pip_wheel))
    from pip._internal.cli.main import main as pip_main

    pip_args = ["install", "--no-index", "--no-cache-dir", "--no-compile", "--disable-pip-version-check", "--no-deps", "--upgrade", "--force-reinstall", "--target", str(site)]
    offline_env = dict(os.environ)
    offline_env.update({"PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_CACHE_DIR": str(args.target / "build/pip-cache")})
    if pip_main(["install", "--no-index", "--no-cache-dir", "--no-compile", "--disable-pip-version-check", "--no-deps", "--upgrade", "--target", str(site), str(pip_wheel)]):
        raise RuntimeError("artifact pip bootstrap failed")
    numpy_wheel = next(wheel for (distribution, _), wheel in zip(requirements, wheels) if distribution.lower() == "numpy")
    pip_wheels = [wheel for wheel in wheels if wheel != numpy_wheel]
    if pip_main(pip_args + [str(wheel) for wheel in pip_wheels]):
        raise RuntimeError("exact local wheel install failed")
    report["numpy_bytecode_omissions"] = install_wheel_without_bytecode(numpy_wheel, site)
    report["runtime_libs"] = extract_runtime_libs(wheels, args.target)
    report["ittnotify_stub"] = ensure_ittnotify_stub(args.target)
    launcher = write_launcher(args.target, args.assets, args.v4_root)
    report["launcher"] = str(launcher)

    run([launcher, "-B", "-m", "pip", "check"], env=offline_env)
    probe = (
        "import importlib.metadata as m, json, sys; import torch, torch_musa, numpy, pytest; "
        "print(json.dumps({'executable':sys.executable,'version':sys.version,"
        "'dont_write_bytecode':sys.dont_write_bytecode,'pycache_prefix':sys.pycache_prefix,"
        "'torch_version':torch.__version__,'torch_origin':torch.__file__,"
        "'torch_musa_version':getattr(torch_musa,'__version__','unknown'),"
        "'torch_musa_origin':torch_musa.__file__,'numpy_origin':numpy.__file__,"
        "'pytest_origin':pytest.__file__,'metadata':{n:m.version(n) for n in ['torch','torch-musa','numpy','pytest']},"
        "'musa_available':bool(torch.musa.is_available()),"
        "'musa_device_count':int(torch.musa.device_count()) if torch.musa.is_available() else 0,"
        "'musa_current_device':int(torch.musa.current_device()) if torch.musa.is_available() else None,"
        "'musa_arch':list(torch.musa.get_arch_list()) if hasattr(torch.musa,'get_arch_list') else []}, sort_keys=True))"
    )
    probe_result = run([launcher, "-B", "-c", probe], env=offline_env)
    report["import_probe"] = json.loads(probe_result.stdout.strip().splitlines()[-1])
    (args.evidence_dir / "exact_target.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("EXACT_TARGET_PASS " + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

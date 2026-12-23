"""Mechanically prove the loader, compiler, runtime, and fresh target matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import zipfile


EXPECTED_MANIFEST_SHA256 = "2049e1e46fdfa0187dc213a1aedaa5999ad3ff3cf24d744991f20df56f7ea0f8"
EXPECTED_WHEELS = {
    "torch-2.9.1.post1+s5000.musa5.2.0-cp310-cp310-linux_x86_64.whl": "ed0e8b52509495984f93d1a05079901f0329a979645a6357f86fe883db5868c5",
    "torch_musa-2.9.1.post1+s5000.musa5.2.0-cp310-cp310-linux_x86_64.whl": "dc20202b7f437d4eb1d9cece133b2e972a72692f5124feb75236f5ff4bd230c3",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command, *, env=None, check=True):
    result = subprocess.run([str(x) for x in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, check=False)
    if check and result.returncode:
        raise RuntimeError(f"command failed {command!r}:\\n{result.stdout}")
    return result


def metadata(path):
    with zipfile.ZipFile(path) as archive:
        name = next(item for item in archive.namelist() if item.endswith("/METADATA"))
        fields = {}
        for line in archive.read(name).decode().splitlines():
            if ": " in line:
                key, value = line.split(": ", 1)
                if key in {"Name", "Version", "Requires-Dist"}:
                    fields.setdefault(key, []).append(value)
    return fields


def wheel_report(artifact_dir):
    wanted = []
    for path in sorted(artifact_dir.glob("*.whl")):
        if path.name.startswith(("torch-", "torch_musa-")) and "s5000" in path.name:
            info = metadata(path)
            if "cp310" not in path.name:
                raise RuntimeError(f"selected wheel is not CP310: {path.name}")
            wanted.append({"filename": path.name, "sha256": digest(path), "metadata": info})
    if len(wanted) != 2:
        raise RuntimeError(f"expected exactly two S5000 torch wheels, found {len(wanted)}")
    for item in wanted:
        expected = EXPECTED_WHEELS.get(item["filename"])
        if expected is None or item["sha256"] != expected:
            raise RuntimeError(f"unexpected S5000 wheel identity: {item['filename']}")
    versions = {tuple(item["metadata"].get("Version", [])) for item in wanted}
    if versions != {("2.9.1.post1+s5000.musa5.2.0",)}:
        raise RuntimeError(f"unexpected wheel METADATA versions: {versions}")
    return wanted


def inspect_shared_objects(extension_dir):
    objects = {}
    for path in sorted(extension_dir.rglob("*.so")):
        dynamic = run(["readelf", "-d", path])
        linked = run(["ldd", path])
        sonames = re.findall(r"SONAME[^[]*\[([^\]]+)\]", dynamic.stdout)
        needed = re.findall(r"NEEDED[^[]*\[([^\]]+)\]", dynamic.stdout)
        libraries = {}
        for token in re.findall(r"=>\s+(/[^\s]+)|^\s*(/[^\s]+)", linked.stdout, flags=re.MULTILINE):
            for candidate in token:
                if candidate:
                    resolved = pathlib.Path(candidate)
                    if resolved.is_file():
                        libraries[str(resolved)] = digest(resolved)
        objects[str(path)] = {
            "sha256": digest(path),
            "soname": sonames,
            "needed_sonames": needed,
            "readelf_dynamic": dynamic.stdout,
            "ldd": linked.stdout,
            "linked_library_hashes": libraries,
        }
    if not objects:
        raise RuntimeError(f"no extension shared object in fresh directory {extension_dir}")
    return objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=pathlib.Path, required=True)
    parser.add_argument("--target", type=pathlib.Path, required=True)
    parser.add_argument("--extension-dir", type=pathlib.Path, required=True)
    parser.add_argument("--build-log", type=pathlib.Path, required=True)
    parser.add_argument("--fresh-log", type=pathlib.Path, required=True)
    parser.add_argument("--evidence-dir", type=pathlib.Path, required=True)
    parser.add_argument("--mcc", default="/usr/local/musa/bin/mcc")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"version proof requires CPython 3.10, got {sys.version}")
    if not args.target.is_dir() or not (args.target / "bin" / "python").is_file():
        raise RuntimeError("version proof target launcher is missing")

    report = {
        "python": sys.executable,
        "python_version": sys.version,
        "dont_write_bytecode": sys.dont_write_bytecode,
        "pycache_prefix": sys.pycache_prefix,
        "selected_wheels": wheel_report(args.artifact_dir),
        "target_launcher": str(args.target / "bin" / "python"),
        "build_log_sha256": digest(args.build_log),
        "fresh_log_sha256": digest(args.fresh_log),
    }
    manifest = args.artifact_dir / "SHA256SUMS"
    manifest_hash = digest(manifest)
    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"unexpected artifact manifest hash: {manifest_hash}")
    report["artifact_manifest_sha256"] = manifest_hash
    if "FRESH_NATIVE_LOAD_RUN" not in args.fresh_log.read_text():
        raise RuntimeError("fresh smoke log has no successful load/run marker")
    build_text = args.build_log.read_text()
    if "offload-arch=mp_31" not in build_text or "rmsnorm_musa.so" not in build_text:
        raise RuntimeError("fresh build log does not prove mp_31 native link")
    compiler = run([args.mcc, "--version"])
    if "mcc version 5.3.0" not in compiler.stdout:
        raise RuntimeError("required mcc 5.3.0 identity not present")
    report["compiler"] = {"path": str(args.mcc), "sha256": digest(pathlib.Path(args.mcc)), "version": compiler.stdout}
    version_path = pathlib.Path("/usr/local/musa/version.json")
    runtime = json.loads(version_path.read_text())
    if runtime.get("musa_runtime", {}).get("version") != "5.2.0":
        raise RuntimeError("required MUSA runtime 5.2.0 identity not present")
    report["runtime"] = {"version_json": str(version_path), "sha256": digest(version_path), "components": runtime}
    macros = run([args.mcc, "-dM", "-E", "-x", "c++", "--offload-arch=mp_31", "-"], env=os.environ, check=False)
    if macros.returncode:
        raise RuntimeError("mcc compile macro probe failed")
    report["compile_macros"] = [line for line in macros.stdout.splitlines() if re.search(r"MUSA|MCC|VERSION|ARCH", line, re.I)]
    report["shared_objects"] = inspect_shared_objects(args.extension_dir)

    probe = (
        "import json,sys,torch,torch_musa; "
        "print(json.dumps({'executable':sys.executable,'sys_path':sys.path,"
        "'python_path':__import__('os').environ.get('PYTHONPATH',''),"
        "'ld_library_path':__import__('os').environ.get('LD_LIBRARY_PATH',''),"
        "'torch_origin':torch.__file__,'torch_musa_origin':torch_musa.__file__,"
        "'torch_version':torch.__version__,'torch_musa_version':getattr(torch_musa,'__version__','unknown'),"
        "'available':bool(torch.musa.is_available()),'count':int(torch.musa.device_count()),"
        "'current':int(torch.musa.current_device()),'arch':list(torch.musa.get_arch_list()),"
        "'capability':list(torch.musa.get_device_capability(0))},sort_keys=True))"
    )
    result = run([args.target / "bin" / "python", "-B", "-c", probe], env=os.environ)
    report["fresh_target_import"] = json.loads(result.stdout.strip().splitlines()[-1])
    imported = report["fresh_target_import"]
    if not str(imported["torch_origin"]).startswith(str(args.target / "site-packages")):
        raise RuntimeError("torch import escaped exact target")
    if not str(imported["torch_musa_origin"]).startswith(str(args.target / "site-packages")):
        raise RuntimeError("torch_musa import escaped exact target")
    if not imported["available"] or imported["count"] != 1 or imported["current"] != 0 or "31" not in str(imported["arch"]):
        raise RuntimeError("fresh target MUSA API identity is incomplete")

    # Query the MUSA driver/runtime APIs directly. nvidia-smi is deliberately
    # not used as MUSA evidence.
    api_probe = (
        "import ctypes,json; l=ctypes.CDLL('libmusart.so.5.2.0'); "
        "names=('musaDriverGetVersion','musaRuntimeGetVersion','musaGetDeviceCount'); "
        "out={}; "
        "\nfor n in names:\n f=getattr(l,n); f.argtypes=[ctypes.POINTER(ctypes.c_int)]; f.restype=ctypes.c_int; x=ctypes.c_int(-1); out[n]={'return':f(ctypes.byref(x)),'value':x.value}; "
        "print(json.dumps(out,sort_keys=True))"
    )
    api_result = run([args.target / "bin" / "python", "-B", "-c", api_probe], env=os.environ)
    api_values = json.loads(api_result.stdout.strip().splitlines()[-1])
    if any(item["return"] != 0 for item in api_values.values()):
        raise RuntimeError(f"MUSA driver/runtime API call failed: {api_values}")
    if api_values["musaGetDeviceCount"]["value"] != 1:
        raise RuntimeError(f"MUSA API exposed unexpected device count: {api_values}")
    musart = pathlib.Path("/usr/local/musa/lib/libmusart.so.5.2.0")
    report["musa_driver_api"] = {"library": str(musart), "sha256": digest(musart), "values": api_values}
    # Do not treat nvidia-smi as MUSA evidence and do not record card names or
    # the inherited mapping token.
    headers = {}
    for path in (pathlib.Path("/usr/local/musa/include/musa_bf16.h"), pathlib.Path("/usr/local/musa/include/c10/musa")):
        if path.is_file():
            headers[str(path)] = digest(path)
        elif path.is_dir():
            for item in sorted(path.rglob("*")):
                if item.is_file() and item.suffix in {".h", ".hpp"}:
                    headers[str(item)] = digest(item)
    report["header_hashes"] = headers
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    (args.evidence_dir / "version_matrix.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("VERSION_LOADER_PROOF_PASS " + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

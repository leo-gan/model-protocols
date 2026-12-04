#!/usr/bin/env python3
"""Day-1 learner preflight check: Python, uv, GPU/CUDA health, disk space, and local cache state."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.paths import hf_cache_dir, resolve_data_home


def _run(cmd: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode, out
    except FileNotFoundError:
        return 127, "not found"
    except subprocess.TimeoutExpired:
        return 124, "timed out"


def inspect_environment(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Collect structured environment diagnostics without requiring third-party packages."""
    uv_code, uv_out = _run(["uv", "--version"])
    uv_ok = uv_code == 0

    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 12) and sys.version_info < (3, 13)
    py_detail = py_ver
    if not py_ok and uv_ok:
        p312_code, p312_out = _run(["uv", "python", "find", "3.12"])
        if p312_code == 0 and p312_out:
            py_ok = True
            py_detail = f"host {py_ver}; uv manages 3.12 ({p312_out.splitlines()[0]})"

    home = resolve_data_home()
    home.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(home)
    free_gb = disk.free / (1024**3)
    writable = os.access(home, os.W_OK)

    smi_code, smi_out = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"]
    )
    has_nvidia_smi = smi_code == 0 and bool(smi_out)

    # Probe PyTorch CUDA only if at least one protocol .venv is already created
    torch_cuda_status = "not-checked (run 'uv run python mechanism.py' in any protocol first)"
    torch_cuda_ok: bool | None = None
    for venv_py in sorted(repo_root.glob("protocols/*/*/.venv/bin/python")):
        code, out = _run(
            [
                str(venv_py),
                "-c",
                "import torch; ok = torch.cuda.is_available(); "
                "print('OK:' + (torch.cuda.get_device_name(0) if ok else 'CPU_ONLY'))",
            ],
            timeout=15,
        )
        if code == 0 and "OK:" in out:
            label = out.split("OK:", 1)[1].strip().splitlines()[0]
            torch_cuda_ok = label != "CPU_ONLY"
            torch_cuda_status = label
        else:
            torch_cuda_ok = False
            torch_cuda_status = f"error ({out.splitlines()[-1] if out else code})"
        break

    hf_dir = hf_cache_dir()
    cached_models = sorted(p.name.replace("models--", "").replace("--", "/") for p in hf_dir.glob("models--*"))
    cached_datasets = sorted(p.name.replace("datasets--", "").replace("--", "/") for p in hf_dir.glob("datasets--*"))
    manifest_count = len(list((home / "results").glob("*/*.json"))) if (home / "results").exists() else 0

    return {
        "python_version": py_detail,
        "python_ok": py_ok,
        "uv_ok": uv_ok,
        "uv_version": uv_out if uv_ok else "missing",
        "data_home": str(home),
        "data_home_writable": writable,
        "free_disk_gb": round(free_gb, 1),
        "has_nvidia_smi": has_nvidia_smi,
        "gpu_summary": smi_out.splitlines()[0] if has_nvidia_smi else "none",
        "torch_cuda_ok": torch_cuda_ok,
        "torch_cuda_status": torch_cuda_status,
        "cached_models": cached_models,
        "cached_datasets": cached_datasets,
        "local_manifests": manifest_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify local environment readiness for Model Protocols.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if Python 3.12, uv, or disk checks fail.")
    args = parser.parse_args()

    info = inspect_environment(REPO_ROOT)
    print("Model Protocols — Environment Preflight")
    print("=" * 48)
    print(f"Python 3.12 : {'PASS' if info['python_ok'] else 'WARN'} ({info['python_version']})")
    print(f"uv          : {'PASS' if info['uv_ok'] else 'FAIL'} ({info['uv_version']})")
    print(
        f"Data Home   : {'PASS' if info['data_home_writable'] else 'FAIL'} "
        f"({info['data_home']}, {info['free_disk_gb']} GB free)"
    )
    print(f"GPU Driver  : {'PASS' if info['has_nvidia_smi'] else 'INFO'} ({info['gpu_summary']})")
    print(f"PyTorch CUDA: {info['torch_cuda_status']}")
    print(f"HF Cache    : {len(info['cached_models'])} model(s), {len(info['cached_datasets'])} dataset(s)")
    print(f"Manifests   : {info['local_manifests']} saved run manifest(s)")

    if info["has_nvidia_smi"] and info["torch_cuda_ok"] is False:
        print(
            "\n[!] WARNING: nvidia-smi sees your GPU, but PyTorch cannot initialize CUDA.\n"
            "    On Linux laptops after suspend/resume, reload the NVIDIA UVM module:\n"
            "      sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm\n"
            "    (or reboot if the kernel driver version changed)."
        )

    if float(info["free_disk_gb"]) < 10.0:
        print("\n[!] WARNING: Less than 10 GB free under MODEL_PROTOCOLS_HOME (recommended >= 15 GB for all models).")

    core_ok = bool(info["python_ok"]) and bool(info["uv_ok"]) and bool(info["data_home_writable"])
    print("\nStatus:", "READY" if core_ok else "NEEDS ATTENTION")
    if args.strict and not core_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

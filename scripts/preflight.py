"""Read-only environment probe. No installations or model downloads."""

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    disk = shutil.disk_usage(Path.cwd())
    report = {
        "python": sys.version,
        "interpreter": sys.executable,
        "os": platform.platform(),
        "architecture": platform.machine(),
        "free_disk_gib": round(disk.free / 1024**3, 2),
        "packages": {
            name: version(name)
            for name in ("torch", "transformers", "safetensors", "numpy", "pytest", "ruff")
        },
        "nvidia_smi": None,
        "torch_cuda": None,
    }
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            report["nvidia_smi"] = {
                "returncode": proc.returncode, "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["nvidia_smi"] = {"error": str(exc)}
    if report["packages"]["torch"]:
        try:
            import torch

            available = torch.cuda.is_available()
            report["torch_cuda"] = {
                "available": available,
                "build_cuda": torch.version.cuda,
                "devices": [
                    torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
                ] if available else [],
            }
        except (ImportError, OSError, RuntimeError, AssertionError) as exc:
            report["torch_cuda"] = {"error": str(exc)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

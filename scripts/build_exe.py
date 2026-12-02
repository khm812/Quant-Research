"""Build standalone Windows executable (`Gravity.exe`) using PyInstaller."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def build() -> None:
    root = Path(__file__).resolve().parent.parent
    spec_path = root / "gravity.spec"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
    ]
    if "--clean" in sys.argv:
        cmd.append("--clean")
    cmd.append(str(spec_path))
    print(f"[build_exe] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(root), check=True)

    built_exe = root / "dist" / "Gravity.exe"
    if not built_exe.exists():
        raise FileNotFoundError(f"Expected executable not found at {built_exe}")

    root_exe = root / "Gravity.exe"
    shutil.copy2(built_exe, root_exe)
    size_mb = root_exe.stat().st_size / (1024 * 1024)
    print(f"[build_exe] Success! Created {root_exe} ({size_mb:.1f} MB) and {built_exe}")


if __name__ == "__main__":
    build()

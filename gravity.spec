# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for Gravity standalone Windows executable (Gravity.exe)."""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "src" / "gravity" / "dashboard" / "static"), "gravity/dashboard/static"),
    (str(ROOT / "configs"), "_bundled_defaults/configs"),
    (str(ROOT / ".env.example"), "_bundled_defaults"),
]
datas += collect_data_files("lightgbm")
datas += collect_data_files("certifi")
datas += collect_data_files("pyarrow")

binaries = []
binaries += collect_dynamic_libs("lightgbm")
binaries += collect_dynamic_libs("pyarrow")

hiddenimports = []
hiddenimports += collect_submodules("gravity")
hiddenimports += collect_submodules("uvicorn")
hiddenimports += collect_submodules("rich._unicode_data")
hiddenimports += [m for m in collect_submodules("pyarrow") if not m.startswith("pyarrow.tests")]

excludes = [
    "pytest",
    "_pytest",
    "pyarrow.tests",
    "tkinter",
    "matplotlib",
    "IPython",
    "notebook",
]

a = Analysis(
    [str(ROOT / "scripts" / "entry_exe.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Gravity",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

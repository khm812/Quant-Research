"""Standalone Windows executable entry script for PyInstaller."""

from multiprocessing import freeze_support

from gravity.cli import main

if __name__ == "__main__":
    freeze_support()
    main()

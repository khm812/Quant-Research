"""Unit tests for the interactive launcher and frozen executable environment bootstrap."""

from __future__ import annotations

from pathlib import Path

import pytest

from gravity.launcher import (
    _check_live_credentials,
    _ensure_env_file_for_live,
    run_interactive_launcher,
)


def test_launcher_exits_cleanly_on_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    inputs = iter(["\ufeff0"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    run_interactive_launcher()


def test_live_credentials_check_and_env_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("UPBIT_ACCESS_KEY", raising=False)
    monkeypatch.delenv("UPBIT_SECRET_KEY", raising=False)
    monkeypatch.setenv("UPBIT_LIVE_TRADING", "false")

    ok, missing = _check_live_credentials()
    assert ok is False
    assert len(missing) == 3

    env_path = _ensure_env_file_for_live()
    assert env_path.exists()
    assert "UPBIT_LIVE_TRADING=false" in env_path.read_text(encoding="utf-8")

    env_path.write_text(
        "UPBIT_ACCESS_KEY=test_key\n"
        "UPBIT_SECRET_KEY=test_secret\n"
        "UPBIT_LIVE_TRADING=true\n",
        encoding="utf-8",
    )
    ok2, missing2 = _check_live_credentials()
    assert ok2 is True
    assert missing2 == []

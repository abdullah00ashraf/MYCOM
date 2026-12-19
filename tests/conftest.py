"""Pytest configuration ensuring deterministic MYCOM workspace resolution."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_EXECUTION_MODE", "cascade")
    monkeypatch.setenv("SPECULATIVE_PREFETCH_ENABLED", "true")
    monkeypatch.setenv("JITTER_BUFFER_COMPENSATION_MS", "45")
    monkeypatch.setenv("BARGE_IN_THRESHOLD", "0.72")
    monkeypatch.setenv("BACKCHANNEL_MAX_MS", "380")

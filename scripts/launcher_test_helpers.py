# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path

_CLIENT_IO_LIMIT_SECONDS = 5.0


def _require_bash(case: unittest.TestCase) -> str:
    bash = shutil.which("bash")
    case.assertIsNotNone(bash)
    assert bash is not None
    return bash


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _clean_env(
    drop_keys: set[str], extra: dict[str, str] | None = None
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in drop_keys}
    if extra is not None:
        env.update(extra)
    return env


def _run_bash(
    bash: str, script: Path, args: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [bash, str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=_CLIENT_IO_LIMIT_SECONDS,
        check=False,
    )

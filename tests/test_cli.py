"""Exercise both installed entry points from outside the source tree."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from libkt import __version__


@pytest.mark.parametrize("entrypoint", ["module", "console"])
@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_installed_cli(entrypoint, flag, tmp_path):
    if entrypoint == "module":
        command = [sys.executable, "-m", "libkt"]
    else:
        name = "libkt.exe" if os.name == "nt" else "libkt"
        command = [str(Path(sys.executable).parent / name)]
    result = subprocess.run(
        [*command, flag], cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    if flag == "--version":
        assert result.stdout.strip().endswith(__version__)
    else:
        assert "--config" in result.stdout
        assert "--offline" in result.stdout
        assert "--eval-code-gen" not in result.stdout
        assert "--generate-only" not in result.stdout


def test_help_does_not_load_experiment_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from libkt.cli import main
try:
    main(["--help"])
except SystemExit as exc:
    assert exc.code == 0
assert "torch" not in sys.modules
assert "transformers" not in sys.modules
assert "libkt.main" not in sys.modules
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("flag", ["--eval-code-gen", "--generate-only"])
def test_removed_generation_flags_fail_before_running_pipeline(tmp_path, flag):
    result = subprocess.run(
        [sys.executable, "-m", "libkt", flag],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert f"unrecognized arguments: {flag}" in result.stderr


@pytest.mark.parametrize(
    "module",
    [
        "libkt.analysis.find_wrong_rubric_prediction",
        "libkt.analysis.compute_skill_rubric_correlation",
    ],
)
def test_analysis_cli_help(module, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout

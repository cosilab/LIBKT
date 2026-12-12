"""Small, local subset of the FalconCode ``cs110.autograder`` helpers.

The original course package is not distributed with FalconCode.  The question
templates in this repository only need a few of its helpers: run a submission
with supplied ``input`` values, compare numeric output, compare output lines,
and check whether a source file compiles.

Student programs are always run in a child process.  This keeps calls to
``sys.exit`` and ordinary runtime failures out of the grading process and lets
the caller impose a hard timeout.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

DEFAULT_TIMEOUT_SECONDS = 10.0
NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


def _configured_timeout(timeout_seconds: float | None) -> float:
    if timeout_seconds is not None:
        return timeout_seconds
    configured = os.environ.get("CS110_RUN_TIMEOUT_SECONDS")
    if configured is None:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        return float(configured)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
    """Best-effort termination of a student process and its children."""

    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _student_process_command(path: Path, inputs: list[Any]) -> list[str]:
    return [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--run-student",
        str(path),
        json.dumps(inputs, ensure_ascii=False),
    ]


def run_script(
    filename: str | os.PathLike[str],
    inputs: Iterable[Any] | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, str]:
    """Run ``filename`` using ``inputs`` as successive answers to ``input``.

    Input prompts are intentionally suppressed, matching the behavior expected
    by the FalconCode graders.  The return value is ``(stdout, error_message)``;
    a successful run has an empty error message.
    """

    path = Path(filename).resolve()
    if not path.is_file():
        return "", f"Submission file not found: {path}"

    values = list(inputs or [])
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    popen_kwargs: dict[str, Any] = {
        "cwd": path.parent,
        "env": environment,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    process = subprocess.Popen(_student_process_command(path, values), **popen_kwargs)
    try:
        stdout, stderr = process.communicate(
            timeout=_configured_timeout(timeout_seconds)
        )
    except subprocess.TimeoutExpired:
        _kill_process_tree(process)
        stdout, stderr = process.communicate()
        message = stderr.rstrip()
        if message:
            message += "\n"
        message += "Execution timed out."
        return stdout, message

    if process.returncode == 0:
        return stdout, ""
    message = stderr.strip() or f"Submission exited with status {process.returncode}."
    return stdout, message


def _numeric_values(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if not isinstance(value, str):
        return []
    result: list[float] = []
    for match in NUMBER_PATTERN.finditer(value):
        try:
            result.append(float(match.group(0)))
        except ValueError:
            continue
    return result


def equals(actual: Any, expected: Any, delta: float = 0.01) -> bool:
    """Compare values, accepting numeric text within ``delta`` of expected.

    Course submissions often print a label together with their numeric answer.
    When ``expected`` is numeric, every numeric token in the output is checked
    and the comparison succeeds if one token matches.
    """

    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, (int, float)):
        expected_number = float(expected)
        return any(
            math.isclose(value, expected_number, rel_tol=0.0, abs_tol=delta)
            for value in _numeric_values(actual)
        )
    return str(actual).strip() == str(expected).strip()


def compare_strings(actual: Iterable[Any], expected: Iterable[Any]) -> int:
    """Return the number of equal corresponding strings."""

    return sum(
        str(actual_value).rstrip() == str(expected_value).rstrip()
        for actual_value, expected_value in zip(actual, expected)
    )


def code_compiles(filename: str | os.PathLike[str]) -> bool:
    """Return whether ``filename`` parses and compiles as Python source."""

    path = Path(filename)
    try:
        source = path.read_text(encoding="utf-8")
        compile(source, path.name, "exec")
    except (OSError, SyntaxError, UnicodeError, ValueError):
        return False
    return True


def _run_student(path_text: str, inputs_json: str) -> int:
    """Child-process entry point used by :func:`run_script`."""

    import builtins
    import runpy

    path = Path(path_text).resolve()
    values = iter(json.loads(inputs_json))

    def supplied_input(_prompt: str = "") -> str:
        try:
            return str(next(values))
        except StopIteration as exc:
            raise EOFError("No more autograder input values are available.") from exc

    builtins.input = supplied_input
    sys.argv = [str(path)]
    sys.path.insert(0, str(path.parent))
    runpy.run_path(str(path), run_name="__main__")
    return 0


# ``from cs110 import autograder`` should expose these module-level helpers.
autograder = sys.modules[__name__]


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--run-student":
    raise SystemExit(_run_student(sys.argv[2], sys.argv[3]))

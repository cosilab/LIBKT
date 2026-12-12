"""Python grading and bytecode compilation for FalconCode submissions.

Question templates are Jinja programs rendered with testcase dictionaries.
The rendered grader and the student's source are placed in a temporary
directory and executed in a subprocess with the local :mod:`cs110` shim.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import marshal
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from typing import Any, Iterable, Mapping
from warnings import warn

from astor import to_source
from jinja2 import Environment, StrictUndefined

RESULT_PATTERN = re.compile(r"^Unit Test Returned:\s*([01])\s*$")
STUDENT_ANSWER = "{{ STUDENT_ANSWER }}"
CS110_PATH = Path(__file__).with_name("cs110.py")
GRAPHICS_GRADER_PATH = Path(__file__).with_name("python_graph_grading.py")


@dataclass(frozen=True)
class TestCase:
    """One input/expected-result pair supplied to a question template."""

    id: str
    input: Any
    expected: Any
    description: str = ""
    skill_ids: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "input": self.input,
            "expected": self.expected,
            "skill_ids": list(self.skill_ids),
        }


@dataclass(frozen=True)
class PythonRunResult:
    """Output from one rendered question grader."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass(frozen=True)
class PythonMachineCodeResult:
    """Result of compiling one submission to a deterministic ``.pyc``."""

    returncode: int
    stdout: str
    stderr: str
    bytecode: bytes


def simple_clean(s):
    try:
        return to_source(ast.parse(s))
    except:
        warn(f"Could not clean code {s}")
        return s


def normalize_testcases(
    testcases: Iterable[Mapping[str, Any] | TestCase],
    question_id: str | None = None,
) -> list[TestCase]:
    """Validate testcase dictionaries and convert them to :class:`TestCase`."""

    normalized: list[TestCase] = []
    for index, testcase in enumerate(testcases):
        if isinstance(testcase, TestCase):
            normalized.append(testcase)
            continue
        if "input" not in testcase:
            raise ValueError(f"Testcase {index} is missing an 'input' field.")
        if "expected" not in testcase:
            raise ValueError(f"Testcase {index} is missing an 'expected' field.")
        default_prefix = f"r_{question_id[2:]}" if question_id else "testcase"
        normalized.append(
            TestCase(
                id=str(testcase.get("id", f"{default_prefix}_{index}")),
                input=testcase["input"],
                expected=testcase["expected"],
                description=str(testcase.get("description", "")),
                skill_ids=tuple(int(value) for value in testcase.get("skill_ids", [])),
            )
        )
    return normalized


def render_template(template: str, testcases: Iterable[TestCase]) -> str:
    """Render a FalconCode question template with strict Jinja variables."""

    environment = Environment(
        autoescape=False,
        keep_trailing_newline=True,
        undefined=StrictUndefined,
    )
    values = [testcase.as_dict() for testcase in testcases]
    return environment.from_string(template).render(TESTCASES=values)


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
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


def run_command(
    command: list[str],
    cwd: Path,
    timeout_seconds: float,
    environment: Mapping[str, str] | None = None,
) -> PythonRunResult:
    """Run a command with a timeout that also terminates child processes."""

    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": dict(environment) if environment is not None else None,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    process = subprocess.Popen(command, **popen_kwargs)
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        _kill_process_tree(process)
        stdout, stderr = process.communicate()
        return PythonRunResult(124, stdout, stderr or "Execution timed out.", True)
    return PythonRunResult(process.returncode, stdout, stderr)


def extract_testcase_scores(stdout: str, expected_count: int) -> list[int]:
    """Extract the grader's result lines, padding missing results with zeroes."""

    scores = [
        int(match.group(1))
        for line in stdout.splitlines()
        if (match := RESULT_PATTERN.fullmatch(line.strip()))
    ]
    if len(scores) < expected_count:
        scores.extend([0] * (expected_count - len(scores)))
    return scores[:expected_count]


def _without_location_metadata(code: types.CodeType) -> types.CodeType:
    """Remove source locations while retaining executable Python bytecode."""

    constants = tuple(
        (
            _without_location_metadata(value)
            if isinstance(value, types.CodeType)
            else value
        )
        for value in code.co_consts
    )
    return code.replace(
        co_consts=constants,
        co_filename="<submission>",
        co_firstlineno=1,
        co_linetable=b"",
    )


def compile_python_bytecode(
    source: str,
    filename: str = "submission.py",
    optimize: int = 0,
) -> bytes:
    """Compile source into a deterministic, executable timestamp-based pyc.

    The 16-byte header contains the running interpreter's magic number and
    zeroed timestamp/size fields.  Removing filenames and line tables makes the
    artifact suitable for machine-code deduplication rather than source-level
    deduplication.
    """

    with warnings.catch_warnings():
        # Invalid escape sequences and similar issues are warnings, not compile
        # failures.  Thousands of historical submissions contain them.
        warnings.simplefilter("ignore", SyntaxWarning)
        code = compile(
            source,
            filename,
            "exec",
            dont_inherit=True,
            optimize=optimize,
        )
    code = _without_location_metadata(code)
    header = importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, 0, 0)
    return header + marshal.dumps(code)


class PythonGradingEngine:
    """Render, execute, grade, and compile one FalconCode question."""

    def __init__(
        self,
        template: str,
        testcases: Iterable[Mapping[str, Any] | TestCase],
        question_id: str,
        timeout_seconds: float = 30,
        student_timeout_seconds: float = 3,
        python_cmd: str = sys.executable,
    ) -> None:
        self.template = template
        self.question_id = question_id
        self.testcases = normalize_testcases(testcases, question_id)
        self.timeout_seconds = timeout_seconds
        self.student_timeout_seconds = student_timeout_seconds
        self.python_cmd = python_cmd
        self.submission_filename = (
            question_id.removeprefix("q_4_") + ".py"
            if question_id.startswith("q_4_")
            else question_id.removeprefix("q_") + ".py"
        )

    def generate_code(self, student_answer: str = "") -> str:
        """Render the testcases; support legacy inline-answer placeholders."""

        template = self.template.replace(STUDENT_ANSWER, student_answer)
        return render_template(template, self.testcases)

    def compile_and_run(self, student_answer: str) -> PythonRunResult:
        grader_source = self.generate_code(student_answer)
        with tempfile.TemporaryDirectory(prefix="falcon_python_") as directory:
            workdir = Path(directory)
            (workdir / self.submission_filename).write_text(
                student_answer, encoding="utf-8"
            )
            grader_path = workdir / "question_grader.py"
            grader_path.write_text(grader_source, encoding="utf-8")
            copy2(CS110_PATH, workdir / "cs110.py")
            copy2(GRAPHICS_GRADER_PATH, workdir / GRAPHICS_GRADER_PATH.name)

            environment = os.environ.copy()
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            environment["CS110_RUN_TIMEOUT_SECONDS"] = str(self.student_timeout_seconds)
            return run_command(
                [self.python_cmd, "-B", str(grader_path)],
                workdir,
                self.timeout_seconds,
                environment,
            )

    def compile_machine_code(
        self,
        student_answer: str,
        optimize: int = 0,
    ) -> PythonMachineCodeResult:
        """Compile the student source without executing or importing it."""

        try:
            bytecode = compile_python_bytecode(
                student_answer,
                filename=self.submission_filename,
                optimize=optimize,
            )
        except (SyntaxError, TypeError, ValueError) as error:
            return PythonMachineCodeResult(1, "", str(error), b"")
        return PythonMachineCodeResult(0, "", "", bytecode)

    def evaluate(self, student_answer: str) -> dict[str, Any]:
        result = self.compile_and_run(student_answer)
        scores = extract_testcase_scores(result.stdout, len(self.testcases))
        if result.returncode != 0:
            scores = [0] * len(self.testcases)
        score = sum(scores) / len(scores) if scores else 0.0
        return {
            "score": score,
            "testcases": scores,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "timed_out": result.timed_out,
        }


def load_engine_from_paths(
    template_path: str | Path,
    testcases_path: str | Path,
    question_id: str | None = None,
    **kwargs: Any,
) -> PythonGradingEngine:
    template_path = Path(template_path)
    testcases_path = Path(testcases_path)
    resolved_id = question_id or template_path.stem
    template = template_path.read_text(encoding="utf-8")
    testcases = json.loads(testcases_path.read_text(encoding="utf-8"))
    if not isinstance(testcases, list):
        raise ValueError(f"Testcases must be a JSON list: {testcases_path}")
    return PythonGradingEngine(template, testcases, resolved_id, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade one FalconCode answer.")
    parser.add_argument("template", help="Question-template Python file.")
    parser.add_argument("answer", help="Student-answer Python file.")
    parser.add_argument("--testcases", required=True, help="Testcase JSON file.")
    parser.add_argument("--question-id")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--student-timeout", type=float, default=3)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    engine = load_engine_from_paths(
        args.template,
        args.testcases,
        question_id=args.question_id,
        timeout_seconds=args.timeout,
        student_timeout_seconds=args.student_timeout,
        python_cmd=args.python,
    )
    answer = Path(args.answer).read_text(encoding="utf-8")
    print(json.dumps(engine.evaluate(answer), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

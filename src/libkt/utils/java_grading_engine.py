"""Java grading engine for the CSEDMv3 question templates.

The templates in ``question_template`` are small Java programs with a
Jinja-like testcase loop. This module renders one template with a student's
method body, compiles it with ``javac``, runs it with ``java``, and returns the
program output plus a reproduced testcase score vector.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

LOOP_START = "{% for TEST in TESTCASES %}"
LOOP_END = "{% endfor %}"
STUDENT_ANSWER = "{{ STUDENT_ANSWER }}"
TEST_INPUT_PATTERN = re.compile(r"\{\{\s*TEST\.input\s*\}\}")
TEST_EXPECTED_PATTERN = re.compile(r"\{\{\s*TEST\.expected\s*\}\}")
CLASS_PATTERN = re.compile(r"\bpublic\s+class\s+([A-Za-z_][A-Za-z0-9_]*)\b")
DESCRIPTION_PATTERN = re.compile(
    r"input=(?P<input>.*?)\s*(?:\u2192|->)\s*expected=(?P<expected>.*)$"
)
JAVA_MODIFIERS = {
    "abstract",
    "final",
    "native",
    "private",
    "protected",
    "public",
    "static",
    "strictfp",
    "synchronized",
}


@dataclass(frozen=True)
class TestCase:
    """A Java expression testcase rendered into the question template."""

    input: str
    expected: str
    description: str = ""
    index: int | None = None

    @property
    def input_inner(self) -> str:
        return strip_outer_parentheses(self.input)

    @property
    def input_call(self) -> str:
        return self.input if self.input.startswith("(") else f"({self.input})"


@dataclass
class JavaRunResult:
    """Output from compiling and running one rendered Java submission."""

    returncode: int
    stdout: str
    stderr: str
    compile_returncode: int
    compile_stdout: str
    compile_stderr: str
    timed_out: bool = False


@dataclass
class JavaMachineCodeResult:
    """Output from compiling one rendered Java submission into class files."""

    returncode: int
    stdout: str
    stderr: str
    class_files: dict[str, bytes]
    timed_out: bool = False


def kill_process_tree(pid: int) -> None:
    """Best-effort kill for a process and any children it started."""

    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_command(
    command: list[str],
    cwd: Path,
    timeout_seconds: float,
) -> subprocess.CompletedProcess[str]:
    """Run a command with a hard timeout that tears down child processes too."""

    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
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
    except subprocess.TimeoutExpired as exc:
        kill_process_tree(process.pid)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(
            exc.cmd,
            exc.timeout,
            output=stdout,
            stderr=stderr,
        ) from exc

    return subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout,
        stderr,
    )


def strip_outer_parentheses(value: str) -> str:
    """Remove one balanced outer parenthesis pair from a Java expression list."""

    value = value.strip()
    if not (value.startswith("(") and value.endswith(")")):
        return value

    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(value):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0 and index != len(value) - 1:
                return value

    return value[1:-1].strip() if depth == 0 else value


def is_java_identifier_start(char: str) -> bool:
    return char == "_" or char == "$" or char.isalpha()


def is_java_identifier_part(char: str) -> bool:
    return char == "_" or char == "$" or char.isalnum()


def build_java_code_mask(source: str) -> list[bool]:
    """Return positions that are Java code, excluding comments and literals."""

    mask = [True] * len(source)
    index = 0
    while index < len(source):
        char = source[index]
        next_char = source[index + 1] if index + 1 < len(source) else ""

        if char == "/" and next_char == "/":
            mask[index] = False
            mask[index + 1] = False
            index += 2
            while index < len(source) and source[index] not in "\r\n":
                mask[index] = False
                index += 1
            continue

        if char == "/" and next_char == "*":
            mask[index] = False
            mask[index + 1] = False
            index += 2
            while index < len(source):
                mask[index] = False
                if (
                    source[index] == "*"
                    and index + 1 < len(source)
                    and source[index + 1] == "/"
                ):
                    mask[index + 1] = False
                    index += 2
                    break
                index += 1
            continue

        if source.startswith('"""', index):
            for offset in range(3):
                mask[index + offset] = False
            index += 3
            while index < len(source):
                mask[index] = False
                if source.startswith('"""', index):
                    if index + 1 < len(source):
                        mask[index + 1] = False
                    if index + 2 < len(source):
                        mask[index + 2] = False
                    index += 3
                    break
                index += 1
            continue

        if char in {'"', "'"}:
            quote = char
            mask[index] = False
            index += 1
            escaped = False
            while index < len(source):
                mask[index] = False
                if escaped:
                    escaped = False
                elif source[index] == "\\":
                    escaped = True
                elif source[index] == quote:
                    index += 1
                    break
                index += 1
            continue

        index += 1

    return mask


def iter_java_code_tokens(
    source: str,
    code_mask: list[bool],
) -> Iterable[tuple[str, str, int, int]]:
    """Yield simple Java tokens from code positions only."""

    index = 0
    while index < len(source):
        char = source[index]
        if not code_mask[index] or char.isspace():
            index += 1
            continue

        if is_java_identifier_start(char):
            start = index
            index += 1
            while (
                index < len(source)
                and code_mask[index]
                and is_java_identifier_part(source[index])
            ):
                index += 1
            yield ("identifier", source[start:index], start, index)
            continue

        yield ("symbol", char, index, index + 1)
        index += 1


def find_matching_java_delimiter(
    source: str,
    code_mask: list[bool],
    start: int,
    open_char: str,
    close_char: str,
) -> int | None:
    """Find a matching Java delimiter while ignoring comments and literals."""

    depth = 0
    for index in range(start, len(source)):
        if not code_mask[index]:
            continue
        if source[index] == open_char:
            depth += 1
        elif source[index] == close_char:
            depth -= 1
            if depth == 0:
                return index
    return None


def find_java_method_body_start(
    source: str,
    code_mask: list[bool],
    start: int,
) -> int | None:
    """Find the opening brace for a method after its parameter list."""

    for index in range(start, len(source)):
        if not code_mask[index]:
            continue
        if source[index] == "{":
            return index
        if source[index] == ";":
            return None
    return None


def java_method_header_start(
    tokens: list[tuple[str, str, int, int]],
    void_token_index: int,
) -> int:
    """Move from the ``void`` token back over Java method modifiers."""

    start_token_index = void_token_index
    index = void_token_index - 1

    if index >= 0 and tokens[index][1] == ">":
        depth = 0
        while index >= 0:
            if tokens[index][1] == ">":
                depth += 1
            elif tokens[index][1] == "<":
                depth -= 1
                if depth == 0:
                    start_token_index = index
                    index -= 1
                    break
            index -= 1

    while (
        index >= 0
        and tokens[index][0] == "identifier"
        and tokens[index][1] in JAVA_MODIFIERS
    ):
        start_token_index = index
        index -= 1

    if index >= 1 and tokens[index - 1][1] == "@":
        start_token_index = index - 1

    return tokens[start_token_index][2]


def expand_java_member_removal_range(
    source: str,
    start: int,
    end: int,
) -> tuple[int, int]:
    """Expand a member-removal range over surrounding blank indentation."""

    line_start = source.rfind("\n", 0, start) + 1
    if source[line_start:start].strip() == "":
        start = line_start

    while start > 0:
        previous_line_end = start - 1
        if source[previous_line_end] == "\n":
            previous_line_end -= 1
        previous_line_start = source.rfind("\n", 0, previous_line_end + 1) + 1
        previous_line = source[previous_line_start : previous_line_end + 1].strip()
        if not previous_line.startswith("@"):
            break
        start = previous_line_start

    while end < len(source) and source[end] in " \t\r":
        end += 1
    if end < len(source) and source[end] == "\n":
        end += 1

    return start, end


def remove_java_main_methods(source: str) -> str:
    """Remove submitted Java ``main`` methods so templates own execution."""

    code_mask = build_java_code_mask(source)
    tokens = list(iter_java_code_tokens(source, code_mask))
    removal_ranges: list[tuple[int, int]] = []

    for index, token in enumerate(tokens):
        token_kind, token_value, _, _ = token
        if token_kind != "identifier" or token_value != "main":
            continue
        if index == 0 or tokens[index - 1][1] != "void":
            continue
        if index + 1 >= len(tokens) or tokens[index + 1][1] != "(":
            continue

        parameters_start = tokens[index + 1][2]
        parameters_end = find_matching_java_delimiter(
            source,
            code_mask,
            parameters_start,
            "(",
            ")",
        )
        if parameters_end is None:
            continue

        body_start = find_java_method_body_start(source, code_mask, parameters_end + 1)
        if body_start is None:
            continue

        body_end = find_matching_java_delimiter(
            source,
            code_mask,
            body_start,
            "{",
            "}",
        )
        if body_end is None:
            continue

        header_start = java_method_header_start(tokens, index - 1)
        removal_ranges.append(
            expand_java_member_removal_range(source, header_start, body_end + 1)
        )

    if not removal_ranges:
        return source

    chunks: list[str] = []
    previous_end = 0
    for start, end in sorted(removal_ranges):
        if start < previous_end:
            continue
        chunks.append(source[previous_end:start])
        previous_end = end
    chunks.append(source[previous_end:])
    return "".join(chunks)


def normalize_java_literal(value: str) -> str:
    """Normalize dataset literals that are valid concepts but not Java tokens."""

    stripped = value.strip()
    if stripped == "True":
        return "true"
    if stripped == "False":
        return "false"
    return stripped


def parse_testcase_description(description: str, index: int | None = None) -> TestCase:
    """Parse ``Test case N: input=(...) -> expected=...`` from dataset.json."""

    match = DESCRIPTION_PATTERN.search(description)
    if not match:
        raise ValueError(f"Could not parse testcase description: {description!r}")

    return TestCase(
        input=match.group("input").strip(),
        expected=normalize_java_literal(match.group("expected")),
        description=description,
        index=index,
    )


def normalize_testcases(
    testcases: Iterable[dict[str, Any] | TestCase],
    question_id: str | None = None,
) -> list[TestCase]:
    """Convert rubric/testcase dictionaries into ``TestCase`` objects."""

    normalized: list[TestCase] = []
    for index, testcase in enumerate(testcases):
        if isinstance(testcase, TestCase):
            normalized.append(testcase)
            continue

        if "description" in testcase and (
            "input" not in testcase or "expected" not in testcase
        ):
            normalized.append(
                parse_testcase_description(testcase["description"], index)
            )
            continue

        if "input" not in testcase:
            raise ValueError(f"Testcase {index} is missing an 'input' field.")

        expected = testcase.get("expected", testcase.get("output"))
        if expected is None:
            raise ValueError(f"Testcase {index} is missing an expected/output field.")

        normalized.append(
            TestCase(
                input=str(testcase["input"]).strip(),
                expected=normalize_java_literal(str(expected)),
                description=str(testcase.get("description", "")),
                index=index,
            )
        )

    return normalized


def testcases_from_question(question: dict[str, Any]) -> list[TestCase]:
    """Build Java testcases from one ``questions`` entry in dataset.json."""

    return normalize_testcases(question.get("rubrics", []), question_id=question["id"])


def extract_class_name(template: str) -> str:
    match = CLASS_PATTERN.search(template)
    if not match:
        raise ValueError("Question template does not contain a public Java class.")
    return match.group(1)


def render_testcase_body(body: str, testcase: TestCase) -> str:
    """Render a single testcase loop body.

    Most templates wrap ``TEST.input`` in method-call parentheses, but q_1
    leaves the opening parenthesis inside the testcase data. Render both forms.
    """

    rendered = re.sub(
        r"\(\s*\{\{\s*TEST\.input\s*\}\}\s*\)",
        f"({testcase.input_inner})",
        body,
    )
    rendered = re.sub(
        r"\{\{\s*TEST\.input\s*\}\}\s*\)",
        testcase.input_call,
        rendered,
    )
    rendered = TEST_INPUT_PATTERN.sub(testcase.input_call, rendered)
    rendered = TEST_EXPECTED_PATTERN.sub(testcase.expected, rendered)
    return rendered


def render_safe_testcase_body(body: str, testcase: TestCase) -> str:
    rendered = render_testcase_body(body, testcase)
    return (
        "\n    try {"
        f"{rendered}"
        "\n    } catch (Throwable throwable) {"
        "\n        System.out.println(0);"
        "\n    }\n"
    )


def extract_printed_scores(stdout: str, expected_count: int) -> list[int]:
    """Extract the template's printed 0/1 testcase lines from stdout."""

    scores: list[int] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped in {"0", "1"}:
            scores.append(int(stripped))
            if len(scores) == expected_count:
                break

    if len(scores) < expected_count:
        scores.extend([0] * (expected_count - len(scores)))
    return scores[:expected_count]


class JavaGradingEngine:
    """Compile and run a rendered CSEDMv3 Java question template."""

    def __init__(
        self,
        template: str,
        testcases: Iterable[dict[str, Any] | TestCase],
        question_id: str | None = None,
        timeout_seconds: float = 15,
        compile_timeout_seconds: float = 10,
        javac_cmd: str = "javac",
        java_cmd: str = "java",
    ) -> None:
        self.template = template
        self.question_id = question_id or extract_class_name(template)
        self.testcases = normalize_testcases(testcases, question_id=self.question_id)
        self.timeout_seconds = timeout_seconds
        self.compile_timeout_seconds = compile_timeout_seconds
        self.javac_cmd = javac_cmd
        self.java_cmd = java_cmd
        self.class_name = extract_class_name(template)

    def generate_code(self, student_answer: str) -> str:
        student_answer = remove_java_main_methods(student_answer)
        code = self.template.replace(STUDENT_ANSWER, student_answer)

        start = code.find(LOOP_START)
        end = code.find(LOOP_END)
        if start == -1 or end == -1 or end < start:
            raise ValueError("Question template is missing the TESTCASES loop.")

        prefix = code[:start]
        loop_body = code[start + len(LOOP_START) : end]
        suffix = code[end + len(LOOP_END) :]
        rendered_tests = "".join(
            render_safe_testcase_body(loop_body, testcase)
            for testcase in self.testcases
        )
        return prefix + rendered_tests + suffix

    def compile_and_run(self, student_answer: str) -> JavaRunResult:
        code = self.generate_code(student_answer)

        with tempfile.TemporaryDirectory(prefix="csedmv3_java_") as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            source_file = temp_dir / f"{self.class_name}.java"
            source_file.write_text(code, encoding="utf-8")

            try:
                compile_result = run_command(
                    [self.javac_cmd, str(source_file)],
                    temp_dir,
                    self.compile_timeout_seconds,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Could not find {self.javac_cmd!r}. Install a JDK and make "
                    "sure javac is on PATH."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                return JavaRunResult(
                    returncode=124,
                    stdout="",
                    stderr="",
                    compile_returncode=124,
                    compile_stdout=exc.stdout or "",
                    compile_stderr=exc.stderr or "Compilation timed out.",
                    timed_out=True,
                )

            if compile_result.returncode != 0:
                return JavaRunResult(
                    returncode=compile_result.returncode,
                    stdout="",
                    stderr="",
                    compile_returncode=compile_result.returncode,
                    compile_stdout=compile_result.stdout,
                    compile_stderr=compile_result.stderr,
                )

            try:
                run_result = run_command(
                    [self.java_cmd, "-cp", str(temp_dir), self.class_name],
                    temp_dir,
                    self.timeout_seconds,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Could not find {self.java_cmd!r}. Install a JDK/JRE and make "
                    "sure java is on PATH."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                return JavaRunResult(
                    returncode=124,
                    stdout=exc.stdout or "",
                    stderr=exc.stderr or "Execution timed out.",
                    compile_returncode=0,
                    compile_stdout=compile_result.stdout,
                    compile_stderr=compile_result.stderr,
                    timed_out=True,
                )

        return JavaRunResult(
            returncode=run_result.returncode,
            stdout=run_result.stdout,
            stderr=run_result.stderr,
            compile_returncode=compile_result.returncode,
            compile_stdout=compile_result.stdout,
            compile_stderr=compile_result.stderr,
        )

    def compile_machine_code(
        self,
        student_answer: str,
        javac_options: Iterable[str] | None = None,
    ) -> JavaMachineCodeResult:
        """Compile a rendered submission and return emitted JVM class files."""

        code = self.generate_code(student_answer)
        options = list(javac_options or [])

        with tempfile.TemporaryDirectory(prefix="csedmv3_java_") as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            source_file = temp_dir / f"{self.class_name}.java"
            source_file.write_text(code, encoding="utf-8")

            try:
                compile_result = run_command(
                    [self.javac_cmd, *options, str(source_file)],
                    temp_dir,
                    self.compile_timeout_seconds,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Could not find {self.javac_cmd!r}. Install a JDK and make "
                    "sure javac is on PATH."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                return JavaMachineCodeResult(
                    returncode=124,
                    stdout=exc.stdout or "",
                    stderr=exc.stderr or "Compilation timed out.",
                    class_files={},
                    timed_out=True,
                )

            if compile_result.returncode != 0:
                return JavaMachineCodeResult(
                    returncode=compile_result.returncode,
                    stdout=compile_result.stdout,
                    stderr=compile_result.stderr,
                    class_files={},
                )

            class_files = {
                class_file.relative_to(temp_dir).as_posix(): class_file.read_bytes()
                for class_file in sorted(temp_dir.rglob("*.class"))
            }
            return JavaMachineCodeResult(
                returncode=compile_result.returncode,
                stdout=compile_result.stdout,
                stderr=compile_result.stderr,
                class_files=class_files,
            )

    def evaluate(self, student_answer: str) -> dict[str, Any]:
        """Return stdout and the reproduced 0/1 testcase score vector."""

        result = self.compile_and_run(student_answer)
        testcase_scores = extract_printed_scores(result.stdout, len(self.testcases))
        if result.compile_returncode != 0:
            testcase_scores = [0] * len(self.testcases)

        score = sum(testcase_scores) / len(testcase_scores) if testcase_scores else 0.0
        return {
            "score": score,
            "testcases": testcase_scores,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "compile_returncode": result.compile_returncode,
            "compile_stdout": result.compile_stdout,
            "compile_stderr": result.compile_stderr,
            "timed_out": result.timed_out,
        }


def load_engine_from_paths(
    template_path: str | Path,
    testcases_path: str | Path | None = None,
    question_id: str | None = None,
    **kwargs: Any,
) -> JavaGradingEngine:
    template = Path(template_path).read_text(encoding="utf-8")
    if testcases_path is None:
        testcases: list[TestCase] = []
    else:
        raw = json.loads(Path(testcases_path).read_text(encoding="utf-8"))
        testcases = normalize_testcases(raw, question_id=question_id)
    return JavaGradingEngine(template, testcases, question_id=question_id, **kwargs)


def require_java_tools(javac_cmd: str = "javac", java_cmd: str = "java") -> None:
    missing = [cmd for cmd in (javac_cmd, java_cmd) if shutil.which(cmd) is None]
    if missing:
        raise RuntimeError(
            "Missing Java tool(s) on PATH: "
            + ", ".join(missing)
            + ". Install a JDK before running the grader."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one CSEDMv3 Java grading case.")
    parser.add_argument("template", help="Path to a question_template/q_XX.java file.")
    parser.add_argument("answer", help="Path to a Java student answer text file.")
    parser.add_argument(
        "--testcases",
        required=True,
        help="JSON file containing testcase dictionaries or rubric dictionaries.",
    )
    parser.add_argument("--question-id", help="Question id, e.g. q_1.")
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--compile-timeout", type=float, default=10)
    parser.add_argument("--javac", default="javac")
    parser.add_argument("--java", default="java")
    args = parser.parse_args()

    engine = load_engine_from_paths(
        args.template,
        args.testcases,
        question_id=args.question_id,
        timeout_seconds=args.timeout,
        compile_timeout_seconds=args.compile_timeout,
        javac_cmd=args.javac,
        java_cmd=args.java,
    )
    answer = Path(args.answer).read_text(encoding="utf-8")
    result = engine.evaluate(answer)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

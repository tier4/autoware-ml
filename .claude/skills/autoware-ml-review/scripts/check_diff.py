# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Flag the autoware-ml rule violations that ruff does not catch on the added lines of a diff."""

import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field

TEST_DOC_HEADINGS = ("Input:", "Expected:", "Check:")
LINE_RULES: list[tuple[str, re.Pattern[str], str, bool]] = [
    # (rule id, pattern, message, also applies in tests)
    ("TYPE2", re.compile(r"\bAny\b"), "Any in a type, use a concrete type or dataclass", False),
    ("READ1", re.compile(r"def .*\*\*?(kwargs|args)\b"), "**kwargs/*args in a signature", False),
    ("READ3", re.compile(r"\b(getattr|hasattr)\("), "getattr/hasattr duck typing", False),
    ("READ3", re.compile(r"^\s*del\s"), "del statement", False),
    ("READ3", re.compile(r"\[None\]"), "tensor[None] indexing, use unsqueeze", False),
    ("READ5", re.compile(r"\bTYPE_CHECKING\b"), "TYPE_CHECKING import block", True),
    ("ERR2", re.compile(r"#\s*type:\s*ignore"), "type: ignore", True),
    (
        "PERF1",
        re.compile(r"\.view\((?!(np|numpy|torch)\.|dtype)"),
        ".view(), prefer reshape",
        False,
    ),
]


@dataclass
class AddedFile:
    """One file of a unified diff with its added lines."""

    path: str
    is_new: bool = False
    lines: list[tuple[int, str]] = field(default_factory=list)


def parse_diff(diff_text: str) -> Iterator[AddedFile]:
    """Yield every file of a unified diff with its added lines and their new line numbers."""
    current: AddedFile | None = None
    line_number = 0
    pending_new = False
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git"):
            if current is not None:
                yield current
            current = None
            pending_new = False
        elif raw.startswith("+++ "):
            path = raw[4:].removeprefix("b/")
            current = None if path == "/dev/null" else AddedFile(path)
        elif raw.startswith("--- ") and current is None:
            pending_new = raw == "--- /dev/null"
        elif raw.startswith("@@") and current is not None:
            current.is_new = current.is_new or pending_new
            hunk_start = re.search(r"\+(\d+)", raw)
            line_number = int(hunk_start.group(1)) if hunk_start else 0
        elif current is not None and raw.startswith("+"):
            current.lines.append((line_number, raw[1:]))
            line_number += 1
        elif current is not None and not raw.startswith("-"):
            line_number += 1
    if current is not None:
        yield current


def check_python_file(added: AddedFile) -> Iterator[str]:
    """Yield the findings of one added or changed Python file."""
    is_test = "/tests/" in added.path
    for number, text in added.lines:
        for rule_id, pattern, message, in_tests in LINE_RULES:
            if (in_tests or not is_test) and pattern.search(text):
                yield f"{added.path}:{number}: {rule_id} {message}: {text.strip()[:80]}"
    if not added.is_new:
        return
    if added.path.endswith("__init__.py"):
        code = [text for _, text in added.lines if text.strip() and not text.startswith("#")]
        if len(code) > 1:
            yield f"{added.path}:1: READ5 __init__.py holds code, keep it empty"
        return
    if added.path.startswith("autoware_ml/configs/"):
        yield f"{added.path}:1: ARCH1 Python file under configs/"
    if is_test and added.path.rsplit("/", 1)[-1].startswith("test_"):
        yield from check_test_file(added)


def check_test_file(added: AddedFile) -> Iterator[str]:
    """Yield the findings specific to a new test file."""
    body = "\n".join(text for _, text in added.lines)
    if "unittest.TestCase" not in body:
        yield f"{added.path}:1: TEST2 new test file without unittest.TestCase"
    tests = [number for number, text in added.lines if re.match(r"\s*def test_", text)]
    missing = []
    for start, end in zip(tests, tests[1:] + [sys.maxsize]):
        chunk = "\n".join(text for number, text in added.lines if start <= number < end)
        if not all(heading in chunk for heading in TEST_DOC_HEADINGS):
            missing.append(start)
    if missing:
        lines = ", ".join(str(start) for start in missing)
        yield (
            f"{added.path}:{missing[0]}: TEST3 {len(missing)} of {len(tests)} tests without"
            f" Input/Expected/Check docstring (lines {lines})"
        )


def check_location(added: AddedFile) -> Iterator[str]:
    """Yield placement findings that hold for any file type."""
    name = added.path.rsplit("/", 1)[-1]
    if added.is_new and name.startswith("test_") and "/tests/" not in added.path:
        yield f"{added.path}:1: TEST1 test outside <package>/tests/"


def main() -> int:
    """Read a diff from stdin, or diff the checkout against origin/main, and write findings."""
    if sys.stdin.isatty():
        diff_text = subprocess.run(
            ["git", "diff", "origin/main...HEAD"], capture_output=True, text=True, check=True
        ).stdout
    else:
        diff_text = sys.stdin.read()
    findings: list[str] = []
    for added in parse_diff(diff_text):
        findings.extend(check_location(added))
        if added.path.endswith(".py"):
            findings.extend(check_python_file(added))
    sys.stdout.write("\n".join(findings) + "\n" if findings else "no mechanical findings\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

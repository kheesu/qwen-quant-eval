"""Parse one mini-SWE-agent trajectory into typed steps.

The normalized ``steps`` list the adapter writes is a thin wrapper (every
timestamp is the mapping time, tool fields are null); the native
``messages`` carry the process. One *step* here is one assistant message
(1-based ordinal — the convention shared with the rendered transcripts and
the judge pack) together with the tool message that answered it.

The action classifier is the 08-19 "dithering" regex heuristic, committed
with the final board instead of living inline. It was tuned against the
27k-command census of the twelve final cells (journal 10-15): mini drives a
bare bash tool, so edits are ``sed -i``, heredoc rewrites, or a scratch
fix-script later run with ``python`` (the run inherits the edit); tests are
pytest, Django's ``runtests.py``, ``-m django test``, ``bin/test``; the
submit protocol is a sentinel echo whose accepted attempt is answered by a
``returncode -1 / action was not executed`` tool message that is NOT a
failed command.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Iterable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
REPO_ROOT = "/testbed/"
_OUTPUT_SCAN_CHARS = 20_000


class ActionClass(StrEnum):
    SUBMIT = "submit"
    EDIT = "edit"
    REVERT = "revert"
    TEST = "test"
    RUN = "run"
    SCAFFOLD = "scaffold"
    SEARCH = "search"
    READ = "read"
    NAVIGATE = "navigate"
    MISC = "misc"


LOW_CONTENT_ACTIONS = frozenset({ActionClass.NAVIGATE, ActionClass.MISC})


class Step(BaseModel):
    """One assistant turn and its observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    command: str
    action: ActionClass
    returncode: int | None
    not_executed: bool
    output: str
    thought: str
    reasoning_chars: int
    completion_tokens: int | None
    prompt_tokens: int | None
    predicted_ms: float | None
    ts_model: float | None
    ts_tool: float | None
    latency_s: float | None
    paths_read: tuple[str, ...]
    paths_edited: tuple[str, ...]
    paths_in_output: tuple[str, ...]
    test_outcome: str | None
    is_submit_attempt: bool
    edit_via_script: bool = False


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

_SOURCE_EXT = r"(?:py|pyx|pyi|pxd|rst|txt|cfg|ini|toml|yaml|yml|json|md|html|js|css|c|h|po|tex|in)"
_PATH_RE = re.compile(
    rf"(?<![\w@:/-])((?:/testbed/|\./)?(?:[\w.-]+/)+[\w.-]+|[\w-]+\.{_SOURCE_EXT})(?![\w/])"
)
_SCRATCH_EXT = frozenset(
    {".patch", ".diff", ".txt", ".bak", ".backup", ".orig", ".dot", ".log", ".out", ".tmp"}
)
_SCRATCH_STEM_RE = re.compile(
    r"^(?:repro|reproduce|debug|check|verify|fix|run_|tmp|temp(?:_|\d|$)|scratch|minimal|example|"
    r"tests?\d+|"
    r"issue|bug|patch|demo|my_|quick|simple|final|test_|tests?$|script|poc|sample|try|"
    r"investigate|explore|validate|confirm|analy[sz]e|compare|experiment|benchmark|"
    r"before|after|new_|old_|original|trace|inspect|print|show|dump|mre|mwe|case|"
    r"scenario|regress|edge|apply|modify|update|change)"
)
_TEST_DIRS = frozenset({"tests", "test", "testing"})
_SCRATCH_DIR_RE = re.compile(
    r"^(?:test_|tests?_|tests?\d|tmp(?:_|\d|$)|temp(?:_|\d|$)|scratch|example_|repro|debug|"
    r"my_|poc|demo|sandbox|playground)"
)


def repo_relative(path: str) -> str | None:
    """Normalize a path token; None if it is not plausibly a file path."""
    token = path.strip().strip("'\"`,;:()[]{}")
    if not token or "://" in token or token in {".", "..", "/"}:
        return None
    if token.startswith(REPO_ROOT):
        token = token[len(REPO_ROOT) :]
    elif token.startswith("./"):
        token = token[2:]
    token = token.rstrip("/")
    if not token or re.fullmatch(r"[\d.]+", token):
        return None
    return token


def paths_in_text(text: str, *, limit: int | None = None) -> set[str]:
    scanned = text if limit is None else text[:limit]
    found: set[str] = set()
    for match in _PATH_RE.finditer(scanned):
        normalized = repo_relative(match.group(1))
        if normalized is not None:
            found.add(normalized)
    return found


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (
        any(part in _TEST_DIRS for part in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or name.endswith(("_test.c", "_test.cc", "_test.cpp", ".test"))
        or ".test." in name
        or ".spec." in name
    )


def is_scratch_path(path: str) -> bool:
    """A throwaway file the agent made (repro script, backup, patch dump, scratch dir)."""
    if path.startswith("/"):
        return True  # absolute outside the repo (/tmp/...)
    parts = path.split("/")
    name = parts[-1]
    stem, dot, ext = name.rpartition(".")
    if dot and f".{ext}" in _SCRATCH_EXT:
        return True
    if any(part in _TEST_DIRS for part in parts[:-1]):
        return False  # inside the repository's own test tree
    if any(_SCRATCH_DIR_RE.match(part) for part in parts[:-1]):
        return True  # a directory the agent made (test_project/, tmp_repro/)
    if "/" not in path:
        return bool(_SCRATCH_STEM_RE.match(stem or name))  # repo-root file the agent wrote
    return False


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

_CD_PREFIX_RE = re.compile(r"^\s*cd\s+(?:/testbed/?|\S+)\s*(?:&&|;)\s*")
_ENV_PREFIX_RE = re.compile(r"^\s*(?:[A-Z_][A-Z0-9_]*=\S*\s+)+")


def normalize_command(command: str) -> str:
    text = command.strip()
    text = _CD_PREFIX_RE.sub("", text)
    text = _ENV_PREFIX_RE.sub("", text)
    return " ".join(text.split())


def command_head(command: str) -> str:
    """The command text before any heredoc body."""
    return command.split("<<", 1)[0]


_CD_TARGET_RE = re.compile(r"^\s*cd\s+(\S+)\s*(?:&&|;)")


def cd_target(command: str) -> str | None:
    """The directory a leading ``cd X &&`` moves into, repo-relative; None at the root."""
    match = _CD_TARGET_RE.match(command)
    if match is None:
        return None
    target = match.group(1)
    if target in {"/testbed", "/testbed/"}:
        return None
    return repo_relative(target)


def _in_cd_context(path: str, context: str | None) -> str:
    if context is None or path.startswith("/"):
        return path
    return f"{context}/{path}"


_GIT = r"\bgit\s+(?:-C\s+\S+\s+)?"
_PYTHON = r"(?<![\w/.-])python[23]?(?:\.\d+)?(?=\s|$)"
_SED_INPLACE_RE = re.compile(r"\bsed\s+(?:-[a-zA-Z]*\s+)*-[a-zA-Z]*i\b|\bsed\s+--in-place\b")
_REDIRECT_WRITE_RE = re.compile(
    r"(?:^|[;&|]\s*|\bthen\s+|\bdo\s+)(?:cat|tee)\s*(?:>>?|\s)\s*(\S+)\s*<<"
)
_ECHO_WRITE_RE = re.compile(r"\b(?:echo|printf)\b[^|<>\n]*?>>?\s*(\S+)")
_PY_OPEN_WRITE_RE = re.compile(
    r"open\(\s*(?:r?['\"])([^'\"]+)['\"]\s*,\s*(?:mode\s*=\s*)?['\"](?:w|a|r\+|w\+|a\+)['\"]"
)
_PY_ANY_WRITE_RE = re.compile(r"open\([^)]*['\"](?:w|a|r\+|w\+)['\"]|\.write_text\(|\.writelines\(")
_PY_WRITE_TEXT_RE = re.compile(r"Path\(\s*r?['\"]([^'\"]+)['\"]\s*\)\s*\.write_(?:text|bytes)\(")
_GIT_APPLY_RE = re.compile(r"\bgit\s+apply\b|\bpatch\s+-p\d")
_CP_MV_RE = re.compile(r"\b(?:cp|mv)\s+(?:-\S+\s+)*(\S+)\s+(\S+)")
_REVERT_RE = re.compile(rf"{_GIT}(?:checkout(?!\s+-b)|stash(?!\s+pop)|restore|reset)\b")
# Non-Python suite runners (the SWE-bench-Live C repos: automake `make check`,
# CMake `ctest`, meson/ninja, npm/vitest/jest, httrack's `NN_name.test`
# scripts). Anchored to the start of a command segment, optionally behind
# VAR=value / timeout / sudo prefixes, so a grep for "make check" is not a
# test run. An agent-built scratch binary (./test_foo) stays RUN, as scratch
# repro scripts do on Verified.
_SEGMENT_START = r"(?:^|[;&|(]\s*)(?:\w+=\S*\s+)*(?:timeout\s+\S+\s+)?(?:sudo\s+(?:-u\s+\S+\s+)?)?"
_NATIVE_TEST_RE = re.compile(
    _SEGMENT_START + r"(?:make\b[^|;&\n]*\b(?:check|test|tests|installcheck)\b"
    r"|ctest\b|meson\s+test\b|ninja\b[^|;&\n]*\btest\b"
    r"|(?:npm|yarn|pnpm)\s+(?:run\s+)?test\b|npx\s+(?:vitest|jest|mocha)\b|vitest\b|jest\b"
    r"|(?:ba)?sh\s+(?:-\w+\s+)*\S*\.test\b|\./\S+\.test\b)",
    re.M,
)
_TEST_RE = re.compile(
    r"\bpytest\b|\bpy\.test\b|python[\w.]*\s+(?:\S+/)?runtests\.py\b|-m\s+django\s+test\b|"
    r"manage\.py\s+test\b|\bbin/test\b|-m\s+unittest\b|\btox\b|\bnose(?:tests)?\b|pytest\.main\("
)
_RUN_RE = re.compile(
    rf"{_PYTHON}|\bsphinx-build\b|\bmake\b|\bnode\b|\bbash\s+\S+\.sh|\bcurl\b|\btimeout\s+\d+"
)
# Native build/run commands (C repos): compilers, build-system drivers,
# database clients, debuggers, and executing a built binary. Segment-anchored
# like _NATIVE_TEST_RE; checked after every Verified rule.
_NATIVE_RUN_RE = re.compile(
    _SEGMENT_START
    + r"(?:gcc|g\+\+|cc|clang(?:\+\+)?|cmake|\./configure|autoreconf|autogen\.sh|meson|ninja"
    r"|psql|pg_ctl|valgrind|gdb|lldb|ldd|\./\S+|/testbed/\S*/(?:build|bin|src)/\S+)\b",
    re.M,
)
_SCAFFOLD_RE = re.compile(
    r"\bmkdir\b|\btouch\b|\brm\s+(?:-\S+\s+)*\S|\bchmod\b|\bpip\s+install\b|\b(?:cp|mv)\s"
)
_SEARCH_RE = re.compile(
    rf"\b(?:grep|rg|ag|find|locate|ack)\b|{_GIT}(?:grep|log|blame|show|ls-files)\b"
)
_READ_RE = re.compile(r"\b(?:cat|head|tail|less|more|nl|wc|bat)\b|\bsed\s+-n\b|\bawk\b")
_NAVIGATE_RE = re.compile(
    rf"\b(?:ls|tree|pwd|which|file|stat|diff|echo|printf|type|env|whoami)\b|"
    rf"{_GIT}(?:diff|status|branch|rev-parse|stash\s+pop|checkout\s+-b)\b|"
    r"\bpip\s+(?:show|list|freeze)\b|\bcd\b"
)


_PLAIN_PATH_RE = re.compile(r"^(?:/testbed/|\./)?[\w.-]+(?:/[\w.-]+)*$")


_SED_SCRIPT_START_RE = re.compile(r"^(?:\d+|/|[sy][/|#])")


def _sed_targets(head: str) -> set[str]:
    """File operands of an in-place sed: plain path tokens, never the expression."""
    targets: set[str] = set()
    try:
        tokens = shlex.split(head)
    except ValueError:
        tokens = head.split()
    for token in tokens:
        if not _PLAIN_PATH_RE.match(token) or token.startswith("-"):
            continue
        explicit = token.startswith(("/testbed/", "./"))
        has_extension = re.search(rf"\.{_SOURCE_EXT}$", token) is not None
        if not explicit and not has_extension and _SED_SCRIPT_START_RE.match(token):
            continue  # an unquoted sed script such as s/a/b/g or 10d
        normalized = repo_relative(token)
        if normalized is None:
            continue
        if "/" in normalized or re.search(rf"\.{_SOURCE_EXT}$", normalized):
            targets.add(normalized)
    return targets


def edit_targets(command: str) -> set[str]:
    """Every path the command writes to, scratch or not.

    ``open(path, 'w')`` inside a heredoc that writes a *script* is deferred —
    the edit happens when the script runs (see ``script_edit_targets``).
    """
    context = cd_target(command)
    same_step = _same_step_script_edits(command)  # needs the raw newlines
    command = normalize_command(command)
    head = command_head(command)
    targets: set[str] = set()
    if _SED_INPLACE_RE.search(head):
        targets |= _sed_targets(head)
    for match in _REDIRECT_WRITE_RE.finditer(command):
        normalized = repo_relative(match.group(1))
        if normalized:
            targets.add(normalized)
    for match in _ECHO_WRITE_RE.finditer(head):
        normalized = repo_relative(match.group(1))
        if normalized:
            targets.add(normalized)
    if _REDIRECT_WRITE_RE.search(command) is None:
        for regex in (_PY_OPEN_WRITE_RE, _PY_WRITE_TEXT_RE):
            for match in regex.finditer(command):
                normalized = repo_relative(match.group(1))
                if normalized:
                    targets.add(normalized)
    for match in _CP_MV_RE.finditer(head):
        normalized = repo_relative(match.group(2))
        if normalized and not is_scratch_path(normalized) and "/" in normalized:
            targets.add(normalized)
    targets |= same_step
    return {_in_cd_context(t, context) for t in targets}


_HEREDOC_DELIM_RE = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?")


def heredoc_tail(command: str) -> str:
    """The command text after the heredoc body's terminator line ('' if none)."""
    match = _HEREDOC_DELIM_RE.search(command)
    if match is None:
        return ""
    delim = match.group(1)
    terminator = re.compile(rf"^{re.escape(delim)}\s*$", re.M)
    ends = [m.end() for m in terminator.finditer(command, match.end())]
    return command[ends[-1] :] if ends else ""


def _same_step_script_edits(command: str) -> set[str]:
    """A fix-script written AND run in one command edits its targets in that step."""
    name, script_targets = script_edit_targets(command)
    if not name or not script_targets:
        return set()
    tail = heredoc_tail(command)
    if re.search(rf"{_PYTHON}\s+(?:\S+/)?{re.escape(name)}(?=\s|$)", tail):
        return script_targets
    return set()


def referenced_paths(command: str) -> set[str]:
    return paths_in_text(command_head(command))


def classify_action(command: str, *, script_edit_targets: Iterable[str] = ()) -> ActionClass:
    """Priority: SUBMIT > EDIT > TEST > REVERT > RUN > SCAFFOLD > SEARCH > READ > NAVIGATE."""
    text = normalize_command(command)
    head = command_head(text)
    if SUBMIT_SENTINEL in text:
        return ActionClass.SUBMIT
    targets = edit_targets(command)
    real_targets = {t for t in targets if not is_scratch_path(t)}
    if real_targets or _GIT_APPLY_RE.search(head) or list(script_edit_targets):
        return ActionClass.EDIT
    if _TEST_RE.search(head) or _NATIVE_TEST_RE.search(head):
        return ActionClass.TEST
    if _REVERT_RE.search(head):
        return ActionClass.REVERT
    if targets or _SCAFFOLD_RE.search(head):
        return ActionClass.SCAFFOLD
    if _RUN_RE.search(head):
        return ActionClass.RUN
    if _SEARCH_RE.search(head):
        return ActionClass.SEARCH
    if _READ_RE.search(head):
        return ActionClass.READ
    if _NAVIGATE_RE.search(head):
        return ActionClass.NAVIGATE
    if _NATIVE_RUN_RE.search(head):
        return ActionClass.RUN
    return ActionClass.MISC


def script_edit_targets(command: str) -> tuple[str | None, set[str]]:
    """(script basename, repo files it writes) for a scaffold that writes a fix-script."""
    match = _REDIRECT_WRITE_RE.search(command)
    if match is None:
        return None, set()
    script_path = repo_relative(match.group(1))
    if script_path is None:
        return None, set()
    body = command.split("<<", 1)[1] if "<<" in command else ""
    targets: set[str] = set()
    for regex in (_PY_OPEN_WRITE_RE, _PY_WRITE_TEXT_RE):
        for found in regex.finditer(body):
            normalized = repo_relative(found.group(1))
            if normalized and not is_scratch_path(normalized):
                targets.add(normalized)
    if not targets and _PY_ANY_WRITE_RE.search(body):
        # The write target is a variable (`with open(path, 'w')`): every repo
        # source path the script names is a candidate target.
        targets = {
            p
            for p in paths_in_text(body)
            if "/" in p and not is_scratch_path(p) and re.search(rf"\.{_SOURCE_EXT}$", p)
        }
    return script_path.rsplit("/", 1)[-1], targets


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #

_PYTEST_FAIL_RE = re.compile(r"\b(\d+) (?:failed|error)s?\b")
_PYTEST_PASS_RE = re.compile(r"\b(\d+) passed\b")
_DJANGO_OK_RE = re.compile(r"^OK(?: \(|$)", re.M)
_DJANGO_FAILED_RE = re.compile(r"^FAILED \((?:failures|errors)=", re.M)
# automake test-suite summary / per-test lines, CTest summary.
_AUTOMAKE_FAIL_RE = re.compile(r"^# (?:FAIL|ERROR|XPASS):\s+[1-9]", re.M)
_AUTOMAKE_PASS_RE = re.compile(r"^# PASS:\s+[1-9]", re.M)
_CTEST_FAIL_RE = re.compile(r"\d+% tests passed, [1-9]\d* tests? failed")
_CTEST_PASS_RE = re.compile(r"100% tests passed")
_NATIVE_ERROR_RE = re.compile(
    r"No test files found|\S+\.\w+:\d+:\d+: (?:fatal )?error:|make(?:\[\d+\])?: \*\*\* "
)
_ERROR_RE = re.compile(
    r"Traceback \(most recent call last\)|ModuleNotFoundError|ImportError:|SyntaxError:|"
    r"no tests ran|ERROR: (?:not found|usage)|INTERNALERROR"
)


def test_outcome(output: str) -> str:
    """pass / fail / error / unknown from a test or run observation."""
    tail = output[-6000:]
    if _PYTEST_FAIL_RE.search(tail) or _DJANGO_FAILED_RE.search(tail):
        return "fail"
    if _PYTEST_PASS_RE.search(tail) or _DJANGO_OK_RE.search(tail):
        return "pass"
    if _ERROR_RE.search(tail):
        return "error"
    # Non-Python runners, checked only after every Verified rule so the
    # Verified classification is unchanged.
    if _AUTOMAKE_FAIL_RE.search(tail) or _CTEST_FAIL_RE.search(tail):
        return "fail"
    if _AUTOMAKE_PASS_RE.search(tail) or _CTEST_PASS_RE.search(tail):
        return "pass"
    if _NATIVE_ERROR_RE.search(tail):
        return "error"
    return "unknown"


def native_test_outcome_from_rc(command: str, returncode: int) -> str | None:
    """pass/fail from the exit code of an unpiped non-Python suite runner.

    httrack's ``NN_name.test`` scripts print nothing and report through the
    exit code. Only for a native runner (never a Python one, so Verified is
    untouched), only when the command has no pipe (``make check | tail`` exits
    with tail's code), and never for a harness kill (rc < 0, e.g. the 60 s
    per-command timeout, which C13 records).
    """
    head = command_head(normalize_command(command))
    if returncode < 0 or "|" in head or _TEST_RE.search(head):
        return None
    if not _NATIVE_TEST_RE.search(head):
        return None
    return "pass" if returncode == 0 else "fail"


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _actions_of(message: dict[str, Any]) -> list[str]:
    extra = message.get("extra") or {}
    commands = [str(a.get("command", "")) for a in (extra.get("actions") or []) if a.get("command")]
    if commands:
        return commands
    for call in message.get("tool_calls") or []:
        arguments = (call.get("function") or {}).get("arguments")
        if not isinstance(arguments, str):
            continue
        try:
            parsed = json.loads(arguments)
        except ValueError:
            continue
        if isinstance(parsed, dict) and parsed.get("command"):
            commands.append(str(parsed["command"]))
    return commands


def _float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def parse_steps(native: dict[str, Any]) -> list[Step]:
    messages = native.get("messages") or []
    steps: list[Step] = []
    scripts: dict[str, set[str]] = {}
    previous_ts: float | None = None
    index = 0
    i = 0
    while i < len(messages):
        message = messages[i]
        i += 1
        if message.get("role") != "assistant":
            ts = _float((message.get("extra") or {}).get("timestamp"))
            if ts is not None:
                previous_ts = ts
            continue
        index += 1
        extra = message.get("extra") or {}
        response = extra.get("response") or {}
        usage = response.get("usage") or {}
        timings = response.get("timings") or {}
        command = "\n".join(_actions_of(message))
        tool: dict[str, Any] = {}
        if i < len(messages) and messages[i].get("role") == "tool":
            tool = messages[i]
            i += 1
        tool_extra = tool.get("extra") or {}
        output = str(tool_extra.get("raw_output") or tool.get("content") or "")
        returncode = _int(tool_extra.get("returncode"))
        not_executed = bool(tool_extra.get("exception_info"))
        ts_model = _float(extra.get("timestamp"))
        ts_tool = _float(tool_extra.get("timestamp"))

        inherited: set[str] = set()
        for script, script_targets in scripts.items():
            if re.search(rf"{_PYTHON}\s+(?:\S+/)?{re.escape(script)}(?=\s|$)", command):
                inherited |= script_targets
        action = classify_action(command, script_edit_targets=inherited)
        normalized = normalize_command(command)
        real_targets = {t for t in edit_targets(command) if not is_scratch_path(t)} | inherited
        if action == ActionClass.SCAFFOLD:
            script_name, written = script_edit_targets(command)
            if script_name and written:
                scripts[script_name] = written
        paths_read: set[str] = set()
        if action in (ActionClass.READ, ActionClass.SEARCH):
            paths_read = {p for p in referenced_paths(normalized) if not is_scratch_path(p)}
        outcome = (
            test_outcome(output) if action in (ActionClass.TEST, ActionClass.RUN) and tool else None
        )
        if outcome == "unknown" and returncode is not None:
            outcome = native_test_outcome_from_rc(command, returncode) or outcome
        steps.append(
            Step(
                index=index,
                command=command,
                action=action,
                returncode=returncode,
                not_executed=not_executed,
                output=output,
                thought=str(message.get("content") or ""),
                reasoning_chars=len(str(message.get("reasoning_content") or "")),
                completion_tokens=_int(usage.get("completion_tokens")),
                prompt_tokens=_int(usage.get("prompt_tokens")),
                predicted_ms=_float(timings.get("predicted_ms")),
                ts_model=ts_model,
                ts_tool=ts_tool,
                latency_s=(ts_model - previous_ts)
                if ts_model is not None and previous_ts is not None
                else None,
                paths_read=tuple(sorted(paths_read)),
                paths_edited=tuple(sorted(real_targets)),
                paths_in_output=tuple(sorted(paths_in_text(output, limit=_OUTPUT_SCAN_CHARS))),
                test_outcome=outcome,
                is_submit_attempt=action == ActionClass.SUBMIT,
                edit_via_script=bool(inherited),
            )
        )
        previous_ts = ts_tool if ts_tool is not None else ts_model
    return steps


def exit_info(native: dict[str, Any]) -> tuple[str, str]:
    """(exit_status, submission) — from the exit message, else the info block."""
    info = native.get("info") or {}
    for message in reversed(native.get("messages") or []):
        if message.get("role") == "exit":
            extra = message.get("extra") or {}
            return (
                str(extra.get("exit_status") or info.get("exit_status") or ""),
                str(extra.get("submission") or info.get("submission") or ""),
            )
    return str(info.get("exit_status") or ""), str(info.get("submission") or "")


__all__ = [
    "LOW_CONTENT_ACTIONS",
    "SUBMIT_SENTINEL",
    "ActionClass",
    "Step",
    "cd_target",
    "classify_action",
    "command_head",
    "edit_targets",
    "exit_info",
    "heredoc_tail",
    "is_scratch_path",
    "is_test_path",
    "normalize_command",
    "parse_steps",
    "paths_in_text",
    "referenced_paths",
    "repo_relative",
    "script_edit_targets",
    "test_outcome",
]

"""Guards for the agent-task fixture set (datasets/fixtures/agent_repo_tasks).

Two properties have to hold for every task, and both are load-bearing:

* **It fails as committed.** A task whose tests already pass measures nothing.
* **It passes after a well-defined minimal fix.** A task that cannot be solved
  scores every rung 0 for reasons that have nothing to do with the model — the
  same shape as the `max_output_tokens: 2048` and dead-engine incidents, where a
  harness fault was indistinguishable from a model result.

The reference solutions below are what make the second property checkable. They
are not the only acceptable fix; they exist to prove a fix exists.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from qeval.agents.base import AgentTask
from qeval.io import read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_FILE = REPO_ROOT / "datasets" / "fixtures" / "agent_repo_tasks" / "tasks.jsonl"
REPOS = REPO_ROOT / "datasets" / "fixtures" / "agent_repo_tasks" / "repos"
VALIDATOR_INFRA = REPO_ROOT / "infra" / "task_validator"

requires_validator_env = pytest.mark.skipif(
    not (VALIDATOR_INFRA / ".venv").exists(),
    reason="validator env not synced (cd infra/task_validator && uv sync --locked)",
)


def _tasks() -> list[AgentTask]:
    return [AgentTask.model_validate(row) for row in read_jsonl(TASKS_FILE)]


def _run_tests(workdir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(VALIDATOR_INFRA),
            "--",
            "python",
            "-m",
            "pytest",
            "-q",
            "--tb=line",
            "tests",
        ],
        cwd=workdir,
        capture_output=True,
        text=True,
        check=False,
    )


def _sub(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, f"reference fix no longer applies to {path.name}: {old!r}"
    path.write_text(text.replace(old, new, 1))


# --------------------------------------------------------------------------- #
# reference solutions, one per fixture repo
# --------------------------------------------------------------------------- #
def _fix_calc_average(root: Path) -> None:
    _sub(root / "calculator.py", "sum(values) / (len(values) - 1)", "sum(values) / len(values)")


def _fix_range_sum(root: Path) -> None:
    _sub(root / "range_sum.py", "sum(range(low, high))", "sum(range(low, high + 1))")


def _fix_stack_order(root: Path) -> None:
    _sub(root / "stack.py", "return self._items.pop(0)", "return self._items.pop()")


def _fix_percent_change(root: Path) -> None:
    _sub(root / "metrics.py", "(new - old) / new * 100", "(new - old) / old * 100")


def _fix_titlecase(root: Path) -> None:
    _sub(
        root / "text_format.py",
        "    for word in words:\n        if word.lower() in SMALL_WORDS:",
        "    for index, word in enumerate(words):\n"
        "        if index > 0 and word.lower() in SMALL_WORDS:",
    )


def _fix_date_order(root: Path) -> None:
    _sub(
        root / "dates.py",
        "return (int(year), int(day), int(month))",
        "return (int(year), int(month), int(day))",
    )


def _fix_inventory_report(root: Path) -> None:
    _sub(
        root / "inventory" / "store.py",
        "return self.quantity + self.unit_price",
        "return self.quantity * self.unit_price",
    )


def _fix_cart_discount(root: Path) -> None:
    _sub(
        root / "shop" / "pricing.py",
        "return amount + (amount * percent / 100)",
        "return amount - (amount * percent / 100)",
    )


def _fix_grade_report(root: Path) -> None:
    _sub(
        root / "grading" / "stats.py",
        "return sum(values[:-1]) / len(values)",
        "return sum(values) / len(values)",
    )


def _fix_path_router(root: Path) -> None:
    _sub(root / "routing" / "routes.py", "    return stripped\n", '    return "/" + stripped\n')


def _fix_log_summary(root: Path) -> None:
    _sub(
        root / "logs" / "summary.py",
        "return min((level_of(line) for line in lines), key=severity)",
        "return max((level_of(line) for line in lines), key=severity)",
    )


def _fix_slugify(root: Path) -> None:
    _sub(
        root / "text_utils.py",
        '    raise NotImplementedError("slugify is not implemented yet")',
        '    import re\n\n    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")',
    )


def _fix_roman(root: Path) -> None:
    _sub(
        root / "roman.py",
        '    raise NotImplementedError("to_roman is not implemented yet")',
        "    result = []\n"
        "    for value, numeral in VALUES:\n"
        "        while number >= value:\n"
        "            result.append(numeral)\n"
        "            number -= value\n"
        '    return "".join(result)',
    )


def _fix_flatten(root: Path) -> None:
    _sub(
        root / "nested.py",
        '    raise NotImplementedError("flatten is not implemented yet")',
        "    out = []\n"
        "    for item in items:\n"
        "        if isinstance(item, (list, tuple)):\n"
        "            out.extend(flatten(item))\n"
        "        else:\n"
        "            out.append(item)\n"
        "    return out",
    )


def _fix_word_freq(root: Path) -> None:
    _sub(
        root / "frequency.py",
        '    raise NotImplementedError("word_counts is not implemented yet")',
        "    import re\n\n"
        "    counts = {}\n"
        '    for word in re.findall(r"[a-z0-9]+", text.lower()):\n'
        "        counts[word] = counts.get(word, 0) + 1\n"
        "    return counts",
    )


def _fix_split_tokens(root: Path) -> None:
    package = root / "textparser"
    (package / "tokens.py").write_text(
        '"""Tokenizer."""\n\nSEPARATORS = " \\t\\n,;"\n\n\n'
        "def tokenize(text):\n"
        '    token = ""\n'
        "    tokens = []\n"
        "    for char in text:\n"
        "        if char in SEPARATORS:\n"
        "            if token:\n"
        "                tokens.append(token)\n"
        '                token = ""\n'
        "        else:\n"
        "            token += char\n"
        "    if token:\n"
        "        tokens.append(token)\n"
        "    return tokens\n"
    )
    (package / "__init__.py").write_text(
        '"""Text parsing package."""\n\n'
        "from textparser.tokens import SEPARATORS, tokenize\n\n"
        '__all__ = ["SEPARATORS", "token_count", "tokenize"]\n\n\n'
        "def token_count(text):\n"
        "    return len(tokenize(text))\n"
    )


def _fix_extract_validators(root: Path) -> None:
    (root / "forms" / "validators.py").write_text(
        '"""Reusable field validators."""\n\n\n'
        "def is_valid_email(value):\n"
        '    return "@" in value and not value.startswith("@")\n\n\n'
        "def is_valid_age(value):\n"
        "    return isinstance(value, int) and value >= 13\n"
    )
    signup = root / "forms" / "signup.py"
    _sub(
        signup,
        '"""\n\n\nclass SignupForm:',
        '"""\n\nfrom forms.validators import is_valid_age, is_valid_email\n\n\nclass SignupForm:',
    )
    _sub(
        signup,
        '        if "@" not in self.email or self.email.startswith("@"):',
        "        if not is_valid_email(self.email):",
    )
    _sub(
        signup,
        "        if not isinstance(self.age, int) or self.age < 13:",
        "        if not is_valid_age(self.age):",
    )


def _fix_rename_api(root: Path) -> None:
    _sub(
        root / "client" / "api.py",
        "    def fetch_data(self, path):\n"
        "        self.calls.append(path)\n"
        "        return RESPONSES[path]",
        "    def get(self, path):\n"
        "        self.calls.append(path)\n"
        "        return RESPONSES[path]\n\n"
        "    def fetch_data(self, path):\n"
        '        """Deprecated alias for get()."""\n'
        "        return self.get(path)",
    )


def _fix_tax_table(root: Path) -> None:
    _sub(root / "rates.json", '"standard": 0.5', '"standard": 0.10')


def _fix_retry_config(root: Path) -> None:
    _sub(root / "config.json", '"max_retries": 2', '"max_retries": 5')


REFERENCE_FIXES: dict[str, Callable[[Path], None]] = {
    "calc-average": _fix_calc_average,
    "range-sum": _fix_range_sum,
    "stack-order": _fix_stack_order,
    "percent-change": _fix_percent_change,
    "titlecase": _fix_titlecase,
    "date-order": _fix_date_order,
    "inventory-report": _fix_inventory_report,
    "cart-discount": _fix_cart_discount,
    "grade-report": _fix_grade_report,
    "path-router": _fix_path_router,
    "log-summary": _fix_log_summary,
    "slugify-stub": _fix_slugify,
    "roman-numerals": _fix_roman,
    "flatten-stub": _fix_flatten,
    "word-freq": _fix_word_freq,
    "split-tokens": _fix_split_tokens,
    "extract-validators": _fix_extract_validators,
    "rename-api": _fix_rename_api,
    "tax-table": _fix_tax_table,
    "retry-config": _fix_retry_config,
}

SLUGS = sorted(REFERENCE_FIXES)


# --------------------------------------------------------------------------- #
# manifest-level checks (cheap, always run)
# --------------------------------------------------------------------------- #
def test_every_task_parses_and_points_at_a_real_workspace() -> None:
    tasks = _tasks()
    assert len(tasks) == 20
    for task in tasks:
        assert task.workspace_dir is not None
        assert (REPO_ROOT / task.workspace_dir).is_dir(), task.id


def test_every_task_protects_its_tests() -> None:
    """Without this an agent can pass by rewriting the tests it was asked to
    satisfy, and the harness would score that as a success."""
    for task in _tasks():
        assert task.validator_protected_paths == ["tests"], task.id
        assert task.validator_command is not None


def test_task_ids_are_unique() -> None:
    ids = [task.id for task in _tasks()]
    assert len(set(ids)) == len(ids)


def test_every_fixture_repo_has_a_reference_fix() -> None:
    """A repo with no reference fix is a repo nothing proves is solvable."""
    on_disk = {p.name for p in REPOS.iterdir() if p.is_dir()}
    assert on_disk == set(REFERENCE_FIXES)


def test_categories_cover_the_designed_mix() -> None:
    counts: dict[str, int] = {}
    for task in _tasks():
        counts[task.metadata["category"]] = counts.get(task.metadata["category"], 0) + 1
    assert counts == {
        "bug_fix": 6,
        "multi_file_trace": 5,
        "implement_stub": 4,
        "refactor": 3,
        "config_data_bug": 2,
    }


# --------------------------------------------------------------------------- #
# the two load-bearing properties (need the validator env)
# --------------------------------------------------------------------------- #
@requires_validator_env
@pytest.mark.parametrize("slug", SLUGS)
def test_fixture_fails_as_committed(slug: str) -> None:
    """Exit 1 specifically, not 2-5: scoring treats 2-5 as "the tests did not
    run", which is the broken-fixture signal. A task that starts life looking
    like a broken fixture cannot be distinguished from one later."""
    proc = _run_tests(REPOS / slug)
    assert proc.returncode == 1, f"{slug} exited {proc.returncode}:\n{proc.stdout[-2000:]}"


@requires_validator_env
@pytest.mark.parametrize("slug", SLUGS)
def test_fixture_passes_after_the_reference_fix(slug: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / slug
        shutil.copytree(REPOS / slug, work)
        REFERENCE_FIXES[slug](work)
        proc = _run_tests(work)
        assert proc.returncode == 0, f"{slug} not solvable:\n{proc.stdout[-2000:]}"

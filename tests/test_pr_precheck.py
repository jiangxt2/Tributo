"""Contracts for the repository PR precheck script."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[1]
PRECHECK_PATH = ROOT / "scripts" / "pr-precheck.py"
COMPONENT_VERSIONS = ROOT / "tests" / "integrations" / "component-versions.env"
COMPONENT_VERSIONS_RELATIVE = "tests/integrations/component-versions.env"


def _load_precheck() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tributo_pr_precheck", PRECHECK_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_component_contract(root: Path, content: str) -> None:
    destination = root / COMPONENT_VERSIONS_RELATIVE
    destination.parent.mkdir(parents=True)
    destination.write_text(content)


def test_public_component_version_contract_is_allowed(tmp_path: Path) -> None:
    precheck = _load_precheck()
    _write_component_contract(tmp_path, COMPONENT_VERSIONS.read_text())

    assert precheck.check_hygiene(str(tmp_path), [COMPONENT_VERSIONS_RELATIVE]) == []


def test_component_contract_with_unexpected_key_is_rejected(tmp_path: Path) -> None:
    precheck = _load_precheck()
    content = COMPONENT_VERSIONS.read_text() + "\nAWS_SECRET_ACCESS_KEY=not-a-secret\n"
    _write_component_contract(tmp_path, content)

    issues = precheck.check_hygiene(str(tmp_path), [COMPONENT_VERSIONS_RELATIVE])

    assert any("Suspicious file" in issue for issue in issues)


def test_unrelated_env_file_remains_rejected(tmp_path: Path) -> None:
    precheck = _load_precheck()
    relative_path = "tests/integrations/local.env"
    destination = tmp_path / relative_path
    destination.parent.mkdir(parents=True)
    destination.write_text("PUBLIC_VERSION=1.0\n")

    issues = precheck.check_hygiene(str(tmp_path), [relative_path])

    assert any("Suspicious file" in issue for issue in issues)


def test_ci_test_policy_audit_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    precheck = _load_precheck()
    planner = tmp_path / "scripts" / "ci_test_plan.py"
    planner.parent.mkdir(parents=True)
    planner.write_text("raise SystemExit(1)\n")
    commands: list[list[str]] = []

    def fail_audit(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            1,
            stdout="",
            stderr="suite exceeds budget",
        )

    monkeypatch.setattr(precheck.subprocess, "run", fail_audit)

    issues = precheck.check_ci_test_policy(str(tmp_path))

    assert issues == ["FAIL: CI test policy audit failed:\nsuite exceeds budget"]
    assert commands == [
        [
            precheck.sys.executable,
            str(planner),
            "--root",
            str(tmp_path),
            "audit",
        ]
    ]


@pytest.mark.parametrize("flag", ["--skip-tests", "--allow-network"])
def test_removed_options_are_rejected(flag: str) -> None:
    result = subprocess.run(
        [sys.executable, str(PRECHECK_PATH), flag], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr


def test_sensitive_warning_does_not_repeat_value() -> None:
    precheck = _load_precheck()
    sample = "example-sensitive-value"
    issues = precheck._check_hardcoded_sensitive(
        "src/example.py", ["token" + f' = "{sample}"']
    )
    assert issues == ["WARN: src/example.py:1: potential credential detected"]
    assert sample not in "".join(issues)


def test_missing_merge_base_fails(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    precheck = _load_precheck()
    with pytest.raises(RuntimeError, match="cannot determine a Git merge base"):
        precheck.get_changed_files(str(tmp_path))


def test_untracked_source_is_checked_for_suppressions(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    precheck = _load_precheck()
    path = tmp_path / "src" / "new.py"
    path.parent.mkdir()
    path.write_text("value = 1  # type:" + " ignore\n")
    issues = precheck.check_suppressions(str(tmp_path), ["src/new.py"])
    assert len(issues) == 1
    assert issues[0].startswith("FAIL: src/new.py:1:")


def test_static_tool_unavailable_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    precheck = _load_precheck()

    def unavailable(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("uv unavailable")

    monkeypatch.setattr(precheck, "run_project_command", unavailable)
    issues = precheck.check_format_lint(str(ROOT), ["src/tributo/cli.py"])
    assert len(issues) == 3
    assert all(issue.startswith("FAIL:") for issue in issues)


def test_stale_api_reference_fails_static_docs_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    precheck = _load_precheck()
    diagnostic = (
        "ERROR: docs/reference/api/algorithms-training.md: generated API page is stale"
    )

    def fail_docs(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert command == [sys.executable, "tools/check_docs.py", "--static-only"]
        assert kwargs["cwd"] == str(tmp_path)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=diagnostic)

    monkeypatch.setattr(precheck.subprocess, "run", fail_docs)

    assert precheck.check_docs_contracts(str(tmp_path)) == [
        f"FAIL: static documentation checks failed:\n{diagnostic}"
    ]


def test_api_stability_precheck_reuses_inventory_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    precheck = _load_precheck()
    diagnostic = "TuneIntermediateReporting: source=@alpha vs STABILITY_MAP=@beta"

    def fail_inventory(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert command[:3] == [sys.executable, "-m", "pytest"]
        assert command[-1] == "tests/test_stability_inventory.py"
        assert kwargs["cwd"] == str(tmp_path)
        return subprocess.CompletedProcess(command, 1, stdout=diagnostic, stderr="")

    monkeypatch.setattr(precheck.subprocess, "run", fail_inventory)

    assert precheck.check_api_stability(str(tmp_path)) == [
        f"FAIL: API stability inventory failed:\n{diagnostic}"
    ]


def test_spelling_reports_the_word_before_the_build_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    precheck = _load_precheck()
    monkeypatch.delenv("SPHINXBUILD", raising=False)
    diagnostic = "docs/guide.md:27: : Spell check: unpartitioned"

    def fail_spelling(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert command == [
            "make",
            "spelling",
            "SPHINXBUILD=.docs-venv/bin/sphinx-build",
        ]
        assert kwargs["cwd"] == str(tmp_path)
        return subprocess.CompletedProcess(
            command, 2, stdout=diagnostic + "\nprogress" * 50, stderr="Error 1"
        )

    monkeypatch.setattr(precheck.subprocess, "run", fail_spelling)
    issues = precheck.check_docs_spelling(str(tmp_path))
    assert len(issues) == 1
    assert issues[0].startswith("FAIL:")
    assert diagnostic in issues[0]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(FileNotFoundError("make unavailable"), id="missing-tool"),
        pytest.param(subprocess.TimeoutExpired("make spelling", 120), id="timeout"),
    ],
)
def test_spelling_cannot_run_fails(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    precheck = _load_precheck()

    def unavailable(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(precheck.subprocess, "run", unavailable)
    issues = precheck.check_docs_spelling(str(ROOT))
    assert issues == [f"FAIL: documentation spelling check could not run: {error}"]


@pytest.mark.parametrize(
    ("failing_check", "changed_path"),
    [
        ("check_ci_test_policy", "src/example.py"),
        ("check_docs_contracts", "src/example.py"),
        ("check_api_stability", "src/example.py"),
        ("check_docs_spelling", "src/tributo/cli.py"),
    ],
)
def test_main_reports_static_checks_and_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failing_check: str,
    changed_path: str,
) -> None:
    precheck = _load_precheck()
    monkeypatch.setattr(precheck.sys, "argv", ["precheck", "--worktree", str(ROOT)])
    monkeypatch.setattr(precheck, "get_changed_files", lambda root: [changed_path])
    for name in (
        "check_format_lint",
        "check_dependency_resolution",
        "check_ci_test_policy",
        "check_docs_contracts",
        "check_api_stability",
        "check_docs_spelling",
        "check_python_safety",
        "check_suppressions",
        "check_commit_messages",
        "check_hygiene",
    ):
        monkeypatch.setattr(precheck, name, lambda *args: [])
    monkeypatch.setattr(
        precheck, failing_check, lambda root: ["FAIL: injected failure"]
    )
    with pytest.raises(SystemExit) as exit_info:
        precheck.main()
    assert exit_info.value.code == 1
    output = capsys.readouterr().out
    assert "FAIL: injected failure" in output
    assert "Static documentation contracts:" in output
    assert "API stability inventory:" in output
    if failing_check == "check_docs_spelling":
        assert "Documentation spelling: ISSUES" in output
    else:
        assert "Documentation spelling" not in output
    assert "Functional tests not run." in output


@pytest.mark.parametrize(
    "changed_path",
    [
        "docs/example.md",
        "docs/spelling_wordlist.txt",
        "docs/conf.py",
        "Makefile",
        "src/tributo/cli.py",
    ],
)
def test_main_succeeds_when_static_checks_pass(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changed_path: str,
) -> None:
    precheck = _load_precheck()
    monkeypatch.setattr(precheck.sys, "argv", ["precheck", "--worktree", str(ROOT)])
    monkeypatch.setattr(precheck, "get_changed_files", lambda root: [changed_path])
    for name in (
        "check_format_lint",
        "check_docs_contracts",
        "check_api_stability",
        "check_docs_spelling",
        "check_dependency_resolution",
        "check_ci_test_policy",
        "check_python_safety",
        "check_suppressions",
        "check_commit_messages",
        "check_hygiene",
    ):
        monkeypatch.setattr(precheck, name, lambda *args: [])
    precheck.main()
    output = capsys.readouterr().out
    assert "Static documentation contracts: PASS" in output
    assert "API stability inventory: PASS" in output
    assert "Documentation spelling: PASS" in output
    assert "RESULT: 0 error(s), 0 warning(s). Functional tests not run." in output
    assert "Public API:" not in output

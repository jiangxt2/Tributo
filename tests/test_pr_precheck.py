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
        precheck.resolve_base(str(tmp_path))


def test_untracked_source_is_checked_for_suppressions(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    precheck = _load_precheck()
    path = tmp_path / "src" / "new.py"
    path.parent.mkdir()
    path.write_text("value = 1  # type:" + " ignore\n")
    issues = precheck.check_suppressions(str(tmp_path), ["src/new.py"], "HEAD")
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


@pytest.mark.parametrize(
    ("paths", "check_server"),
    [
        (["pyproject.toml"], True),
        (["server/pyproject.toml"], True),
        (["server/uv.lock"], True),
        (["pyproject.toml", "server/uv.lock"], True),
        (["uv.lock", "docs/guide.md"], False),
    ],
)
def test_dependency_checks_select_server_lock(
    paths: list[str], check_server: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    precheck = _load_precheck()
    commands = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(precheck.subprocess, "run", run)
    assert precheck.check_dependency_resolution(str(ROOT), paths) == []
    expected = [["uv", "lock", "--check", "--offline"]]
    if check_server:
        expected.append(["uv", "lock", "--project", "server", "--check", "--offline"])
    assert commands == expected


def test_stale_server_lock_fails_precheck(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    precheck = _load_precheck()
    check_locks = precheck.check_dependency_resolution
    _stub_static_checks(precheck, monkeypatch)
    monkeypatch.setattr(precheck, "check_dependency_resolution", check_locks)
    monkeypatch.setattr(precheck, "check_ci_test_policy", lambda *args: [])
    monkeypatch.setattr(sys, "argv", ["precheck", "--worktree", str(ROOT)])
    monkeypatch.setattr(precheck, "resolve_base", lambda *args: "HEAD")
    monkeypatch.setattr(
        precheck, "get_changed_files", lambda *args: (["pyproject.toml"], [])
    )

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "--project" in command:
            return subprocess.CompletedProcess(command, 1, "", "lock needs updating")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(precheck.subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        precheck.main()
    assert exc.value.code == 1
    assert (
        "FAIL: server/uv.lock check failed:\nlock needs updating"
        in capsys.readouterr().out
    )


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


def _stub_static_checks(precheck: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "check_format_lint",
        "check_dependency_resolution",
        "check_docs_contracts",
        "check_docs_spelling",
        "check_python_safety",
        "check_suppressions",
        "check_commit_messages",
        "check_hygiene",
    ):
        monkeypatch.setattr(precheck, name, lambda *args: [])


@pytest.mark.parametrize(
    ("failing_check", "changed_path"),
    [
        ("check_ci_test_policy", "src/example.py"),
        ("check_docs_contracts", "src/example.py"),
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
    monkeypatch.setattr(precheck, "resolve_base", lambda root, target: "HEAD")
    monkeypatch.setattr(
        precheck, "get_changed_files", lambda root, base: ([changed_path], [])
    )
    _stub_static_checks(precheck, monkeypatch)
    monkeypatch.setattr(precheck, "check_ci_test_policy", lambda *args: [])
    monkeypatch.setattr(
        precheck, failing_check, lambda *args: ["FAIL: injected failure"]
    )
    with pytest.raises(SystemExit) as exit_info:
        precheck.main()
    assert exit_info.value.code == 1
    output = capsys.readouterr().out
    assert "FAIL: injected failure" in output
    assert "Static documentation contracts:" in output
    assert "API stability inventory:" not in output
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
    monkeypatch.setattr(precheck, "resolve_base", lambda root, target: "HEAD")
    monkeypatch.setattr(
        precheck, "get_changed_files", lambda root, base: ([changed_path], [])
    )
    _stub_static_checks(precheck, monkeypatch)
    monkeypatch.setattr(precheck, "check_ci_test_policy", lambda *args: [])
    precheck.main()
    output = capsys.readouterr().out
    assert "Static documentation contracts: PASS" in output
    assert "Documentation spelling: PASS" in output
    assert "RESULT: 0 error(s), 0 warning(s). Functional tests not run." in output
    assert "Public API:" not in output


def test_paths_include_removed_and_untracked_files(tmp_path: Path) -> None:
    precheck = _load_precheck()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    source = tmp_path / "uv.lock"
    source.write_text("initial")
    git("add", "uv.lock")
    tree = git("write-tree")
    source.rename(tmp_path / "new name")
    (tmp_path / "staged").write_text("new")
    git("add", "staged")
    paths, _ = precheck.get_changed_files(str(tmp_path), tree)
    assert paths == [
        "new name",
        "staged",
        "uv.lock",
    ]


@pytest.mark.parametrize("working", ["original", "further edits"])
def test_staged_and_unstaged_versions_are_reported(
    tmp_path: Path,
    working: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    precheck = _load_precheck()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    lock = tmp_path / "uv.lock"
    lock.write_text("original")
    subprocess.run(["git", "add", "uv.lock"], cwd=tmp_path, check=True)
    tree = subprocess.check_output(
        ["git", "write-tree"], cwd=tmp_path, text=True
    ).strip()
    lock.write_text("staged")
    subprocess.run(["git", "add", "uv.lock"], cwd=tmp_path, check=True)
    lock.write_text(working)
    (tmp_path / "pyproject.toml").write_text("")
    paths, mixed = precheck.get_changed_files(str(tmp_path), tree)
    assert paths == ["pyproject.toml", "uv.lock"]
    assert mixed == ["uv.lock"]

    monkeypatch.setattr(sys, "argv", ["precheck", "--worktree", str(tmp_path)])
    monkeypatch.setattr(precheck, "resolve_base", lambda root, target: tree)
    _stub_static_checks(precheck, monkeypatch)
    monkeypatch.setattr(precheck, "check_ci_test_policy", lambda *args: [])
    precheck.main()
    output = capsys.readouterr().out
    assert "staged versions of: uv.lock" in output
    assert "0 error(s), 1 warning(s)" in output


def test_explicit_base_never_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    precheck = _load_precheck()
    calls = []

    def missing(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(precheck.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="merge base"):
        precheck.resolve_base(str(ROOT), "origin/release")
    assert len(calls) == 1
    assert "origin/release^{commit}" in calls[0]


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["docs/guide.md"], []),
        (
            [
                "src/tributo/algorithms/builtin/new/descriptor.py",
                "src/tributo/algorithms/api/distribution.py",
            ],
            ["WORKER_TEST"],
        ),
        (["src/tributo/integrations/algorithm_inputs/ingestion.py"], ["INPUT_TEST"]),
        (["pyproject.toml", "uv.lock"], ["CPU_TEST", "WORKER_TEST"]),
        (
            [
                "docker/tributo-runtime/cpu-py313/profile.json",
                "tools/generate_cpu_profile.py",
            ],
            ["CPU_TEST"],
        ),
    ],
)
def test_focused_selection(paths: list[str], expected: list[str]) -> None:
    precheck = _load_precheck()
    assert precheck.focused_tests(paths) == sorted(
        getattr(precheck, name) for name in expected
    )


def test_worker_check_requires_current_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    precheck = _load_precheck()
    from importlib.metadata import Distribution

    monkeypatch.setattr(
        precheck, "distribution", lambda name: Distribution.at(tmp_path)
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project.entry-points."tributo.algorithms"]\nnew = "new:descriptor"\n'
    )
    monkeypatch.setattr(
        precheck.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected pytest")
    )
    assert (
        "stale algorithm entry points"
        in precheck.check_focused(str(tmp_path), [precheck.WORKER_TEST])[0]
    )


def test_focused_main_reports_plan_and_propagates_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    precheck = _load_precheck()
    monkeypatch.setattr(
        sys,
        "argv",
        ["precheck", "--worktree", str(ROOT), "--focused", "--base", "origin/master"],
    )
    monkeypatch.setattr(precheck, "resolve_base", lambda root, target: target)
    paths = ["uv.lock", "docker/tributo-runtime/cpu/removed"]
    monkeypatch.setattr(
        precheck,
        "get_changed_files",
        lambda root, base: (paths if base == "origin/master" else [], []),
    )
    _stub_static_checks(precheck, monkeypatch)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "plan" in command:
            assert command[-2:] == [f"--changed-path={path}" for path in paths]
            return subprocess.CompletedProcess(
                command, 0, '{"selected":{"ci_fast":["unit"]}}'
            )
        assert command == [sys.executable, "-m", "pytest", "-q", precheck.CPU_TEST]
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(precheck.subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        precheck.main()
    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert "ci_fast: unit" in output
    assert "FAIL: focused pytest exited with status 1" in output


def test_input_check_rejects_another_checkout(tmp_path: Path) -> None:
    precheck = _load_precheck()
    issues = precheck.check_focused(str(tmp_path), [precheck.INPUT_TEST])
    assert "synced development environment" in issues[0]

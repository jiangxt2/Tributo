#!/usr/bin/env python3
"""Run Tributo's local PR checks.

Validate static documentation contracts. Check spelling when
documentation inputs change. Use --focused for selected offline regressions and a CI plan.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path

DEFAULT_WORKTREE = None  # Auto-detect from git

# Run repository checks from the locked project environment. ``uvx`` is
# intentionally not used: it creates a separate tool environment and may
# access PyPI even when the project is already provisioned.
UV_RUN = ("uv", "run", "--locked", "--no-sync", "--offline")

MERGE_CONFLICT_MARKER_PATTERN = re.compile(
    r"^(<<<<<<<|=======|>>>>>>>)(?:[ \t].*)?\r?$", re.MULTILINE
)

PUBLIC_ENV_CONTRACTS: dict[str, frozenset[str]] = {
    "tests/integrations/component-versions.env": frozenset(
        {
            "PYTHON_VERSION",
            "RAY_VERSION",
            "RAY_IMAGE",
            "UV_VERSION",
            "MINIO_RELEASE",
            "MINIO_IMAGE",
            "POSTGRES_VERSION",
            "POSTGRES_IMAGE",
            "BOTO3_VERSION",
            "BOTOCORE_VERSION",
            "XGBOOST_VERSION",
            "ONNX_VERSION",
            "ONNXRUNTIME_VERSION",
            "ONNXMLTOOLS_VERSION",
            "TORCH_VERSION",
            "TRANSFORMERS_VERSION",
            "PYARROW_VERSION",
            "PANDAS_VERSION",
        }
    )
}
PUBLIC_ENV_VALUE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")

# =============================================================================
# Utilities
# =============================================================================


def detect_worktree() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def read_file(path: str) -> str:
    with open(path) as f:
        return f.read()


def run_project_command(
    root: str,
    args: list[str],
    *,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command from the locked, already-synced project environment."""
    return subprocess.run(
        [*UV_RUN, *args],
        capture_output=True,
        text=True,
        cwd=root,
        timeout=timeout,
    )


def resolve_base(root: str, target: str | None = None) -> str:
    """Find a usable merge base or fail instead of checking an incomplete diff."""
    defaults = (
        "upstream/main",
        "upstream/master",
        "origin/main",
        "origin/master",
        "main",
        "master",
    )
    for base in (target,) if target is not None else defaults:
        check = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"],
            capture_output=True,
            text=True,
            cwd=root,
        )
        if check.returncode:
            continue
        result = subprocess.run(
            ["git", "merge-base", check.stdout.strip(), "HEAD"],
            capture_output=True,
            text=True,
            cwd=root,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise RuntimeError("cannot determine a Git merge base for the PR checks")


def get_changed_files(root: str, base: str) -> tuple[list[str], list[str]]:
    """Return cumulative paths and staged files with different working copies."""

    def paths(*args: str) -> set[str]:
        output = subprocess.check_output(["git", *args], text=True, cwd=root)
        return set(output.split("\0")) - {""}

    diff = ("diff", "--name-only", "-z", "--no-renames")
    changed = paths(*diff, base, "--")
    untracked = paths("ls-files", "-z", "--others", "--exclude-standard")
    staged = paths(*diff, "--cached", "--")
    # A later edit can restore the base content and hide a staged change.
    # A staged deletion followed by a new copy appears as an untracked file.
    mixed = staged & (paths(*diff, "--") | untracked) if staged else set()
    return sorted(changed | untracked | mixed), sorted(mixed)


def get_diff_added_lines(root: str, rel_path: str, base: str) -> list[tuple[int, str]]:
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", rel_path],
        capture_output=True,
        text=True,
        cwd=root,
    )
    if tracked.returncode not in (0, 1):
        raise RuntimeError(f"cannot determine Git tracking state for {rel_path}")
    if tracked.returncode != 0:
        return list(enumerate(read_file(os.path.join(root, rel_path)).splitlines(), 1))

    result = subprocess.run(
        ["git", "diff", base, "--", rel_path],
        capture_output=True,
        text=True,
        cwd=root,
        check=True,
    )
    added = []
    current_lineno = 0
    for line in result.stdout.splitlines():
        if line.startswith("@@"):
            match = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line)
            if match:
                current_lineno = int(match.group(1)) - 1
        elif line.startswith(("---", "+++")):
            continue
        elif line.startswith("+"):
            current_lineno += 1
            added.append((current_lineno, line[1:]))
        elif not line.startswith("-"):
            current_lineno += 1
    return added


# =============================================================================
# Layer 0: Format & Lint
# =============================================================================


def check_format_lint(root: str, changed_files: list[str]) -> list[str]:
    py_files = [
        os.path.join(root, path)
        for path in changed_files
        if path.endswith(".py")
        and not path.startswith("src/tributo/serving/proto/inference_pb2")
    ]
    if not py_files:
        return []
    issues = []
    for label, command in (
        ("ruff format", ["ruff", "format", "--check", *py_files]),
        ("ruff check", ["ruff", "check", *py_files]),
        ("mypy", ["mypy", "src/tributo"]),
    ):
        try:
            result = run_project_command(root, command, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            issues.append(f"FAIL: {label} could not run: {exc}")
            continue
        if result.returncode:
            issues.append(f"FAIL: {label} failed:\n{_command_output_tail(result)}")
    return issues


def check_dependency_resolution(root: str, paths: list[str]) -> list[str]:
    checks = [("uv.lock", ["uv", "lock"])]
    if {"pyproject.toml", "server/pyproject.toml", "server/uv.lock"}.intersection(
        paths
    ):
        # Server locks the local SDK, including its optional dependency metadata.
        checks.append(("server/uv.lock", ["uv", "lock", "--project", "server"]))

    issues = []
    for lock, command in checks:
        try:
            result = subprocess.run(
                [*command, "--check", "--offline"],
                capture_output=True,
                text=True,
                cwd=root,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            issues.append(f"FAIL: {lock} check could not run: {exc}")
            continue
        if result.returncode:
            issues.append(f"FAIL: {lock} check failed:\n{_command_output_tail(result)}")
    return issues


def _command_output_tail(result: subprocess.CompletedProcess[str]) -> str:
    return "\n".join(
        "\n".join(part for part in (result.stdout, result.stderr) if part).splitlines()[
            -40:
        ]
    )


def _affects_docs_spelling(path: str) -> bool:
    return (
        path
        in {
            "Makefile",
            "requirements-doc.in",
            "requirements-doc.lock",
            "docs/conf.py",
            "docs/spelling_wordlist.txt",
            # docs/cli.md renders the Click command definitions from this module.
            "src/tributo/cli.py",
        }
        or (path.startswith("docs/") and path.endswith(".md"))
        or (path.startswith("docs/_ext/") and path.endswith(".py"))
    )


def _check_static_command(root: str, label: str, args: list[str]) -> list[str]:
    try:
        result = subprocess.run(
            [sys.executable, *args],
            capture_output=True,
            text=True,
            cwd=root,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"FAIL: {label} could not run: {exc}"]
    if result.returncode:
        return [f"FAIL: {label} failed:\n{_command_output_tail(result)}"]
    return []


def check_docs_contracts(root: str) -> list[str]:
    """Run CI's static docs checks without importing optional frameworks."""
    return _check_static_command(
        root, "static documentation checks", ["tools/check_docs.py", "--static-only"]
    )


def check_docs_spelling(root: str) -> list[str]:
    """Run the same spelling target as CI using the prepared docs environment."""
    sphinx = os.environ.get("SPHINXBUILD") or ".docs-venv/bin/sphinx-build"
    try:
        result = subprocess.run(
            ["make", "spelling", f"SPHINXBUILD={sphinx}"],
            capture_output=True,
            text=True,
            cwd=root,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"FAIL: documentation spelling check could not run: {exc}"]
    if result.returncode == 0:
        return []
    # Sphinx can print the offending word long before the final build summary.
    output = f"{result.stdout}\n{result.stderr}"
    errors = [line for line in output.splitlines() if "Spell check:" in line]
    detail = "\n".join(errors) or _command_output_tail(result)
    return [f"FAIL: documentation spelling check failed:\n{detail}"]


# =============================================================================
# Layer 0.75: CI Test Policy
# =============================================================================


def check_ci_test_policy(root: str, paths: list[str] | None = None) -> list[str]:
    """Fail closed when the declarative CI inventory or workflow drifts."""
    planner = os.path.join(root, "scripts", "ci_test_plan.py")
    if not os.path.isfile(planner):
        return ["FAIL: scripts/ci_test_plan.py is missing"]
    command = [sys.executable, planner, "--root", root]
    if paths:
        # The planner audits the inventory before selecting suites.
        command.extend(["plan", "--event", "pull_request", "--mode", "pr"])
        command.extend(f"--changed-path={path}" for path in paths)
    else:
        command.append("audit")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=root,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"FAIL: CI test policy audit could not run: {exc}"]
    if result.returncode == 0:
        if paths:
            selected = json.loads(result.stdout)["selected"]
            print("CI plan (not executed):")
            for tier, suites in selected.items():
                if suites:
                    print(f"  {tier}: {', '.join(suites)}")
        return []
    return ["FAIL: CI test policy audit failed:\n" + _command_output_tail(result)]


# =============================================================================
# Layer 2: Python Safety
# =============================================================================


def check_python_safety(root: str, changed_files: list[str], base: str) -> list[str]:
    issues = []
    for rel_path in changed_files:
        if not rel_path.endswith(".py"):
            continue
        full_path = os.path.join(root, rel_path)
        if not os.path.exists(full_path):
            continue
        issues.extend(
            _check_hardcoded_sensitive(rel_path, read_file(full_path).splitlines())
        )
        if rel_path != "scripts/pr-precheck.py":
            issues.extend(_check_internal_references(rel_path, root, base))
    return issues


def _check_hardcoded_sensitive(rel_path: str, lines: list[str]) -> list[str]:
    """Detect hardcoded IPs, tokens, internal hostnames in new code."""
    issues = []

    patterns = [
        (r"https?://172\.(1[6-9]|2\d|3[01])\.\d+\.\d+", "internal Docker IP"),
        (
            r"(password|passwd|token|secret|api_key)\s*=\s*[\"'][^\"']{8,}[\"']",
            "potential credential",
        ),
    ]

    for i, line in enumerate(lines):
        for pattern, desc in patterns:
            if re.search(pattern, line):
                issues.append(f"WARN: {rel_path}:{i + 1}: {desc} detected")

    return issues


def _check_internal_references(rel_path: str, root: str, base: str) -> list[str]:
    """Flag KNOVA / ChinaMobile references in added lines."""
    issues = []

    added = get_diff_added_lines(root, rel_path, base)

    # Only check added lines (not whole-file scan for pre-existing references)
    for lineno, line_text in added:
        if re.search(r"\bKNOVA\b", line_text, re.IGNORECASE):
            issues.append(
                f"FAIL: {rel_path}:{lineno}: 'KNOVA' reference in new code — "
                f"use 'TRIBUTO' instead"
            )
        if re.search(r"ChinaMobile|中国移动", line_text):
            issues.append(f"WARN: {rel_path}:{lineno}: internal reference in new code")

    return issues


# =============================================================================
# Layer 2.5: Warning Suppressions
# =============================================================================

# Zero-tolerance scope (governance boundary, ~/GitHub/plans/tributo-suppression-cleanup.md):
# no line-level suppression comments in new code. `# pragma: no cover` is
# excluded (kept as coverage policy, not an alert suppression).
#
# Known heuristic limitation: lines whose string literals contain suppression
# words inside string literals may false-positive; review such hits
# manually. This regex is the precise version of the CI plan-two grep.
SUPPRESSION_PATTERN = re.compile(r"# (type: ignore|mypy: ignore|pyright: ignore|noqa)")


def check_suppressions(root: str, changed_files: list[str], base: str) -> list[str]:
    """Reject new warning-suppression comments in added lines.

    Mirrors the CI diff-scope check (plan item P1-a): scans only added lines of
    changed files under src/ and tests/ (docs are out of scope), so pre-existing
    suppressions do not block unrelated PRs. Once legacy suppressions are
    cleaned up, a --full mode can switch this to a whole-repo grep (CI plan
    item one).
    """
    issues = []
    for rel_path in changed_files:
        if not rel_path.endswith(".py"):
            continue
        if not (rel_path.startswith("src/") or rel_path.startswith("tests/")):
            continue
        for lineno, content in get_diff_added_lines(root, rel_path, base):
            if SUPPRESSION_PATTERN.search(content):
                issues.append(
                    f"FAIL: {rel_path}:{lineno}: new warning suppression "
                    f"comment {content.strip()!r} — remove it; use "
                    f"config-level exclusions (per-file-ignores) instead"
                )
    return issues


# =============================================================================
# Layer 3: Commit Message Validation
# =============================================================================


def check_commit_messages(root: str, base: str) -> list[str]:
    issues = []

    result = subprocess.run(
        [
            "git",
            "log",
            "--format=%H",
            "--reverse",
            "--first-parent",
            "--no-merges",
            f"{base}..HEAD",
        ],
        capture_output=True,
        text=True,
        cwd=root,
        check=True,
    )
    for commit_hash in result.stdout.splitlines():
        result = subprocess.run(
            ["git", "log", "--format=%B", "-1", commit_hash],
            capture_output=True,
            text=True,
            cwd=root,
            check=True,
        )
        msg = result.stdout
        short = commit_hash[:10]
        first_line = msg.strip().split("\n")[0]

        # 3a: Signed-off-by
        if "Signed-off-by: jiangxt2" not in msg:
            issues.append(
                f"FAIL: Commit {short} missing "
                f"'Signed-off-by: jiangxt2 <jiangxt2@vip.qq.com>'"
            )

        # 3b: format check — accept [component] or Conventional Commits
        if not re.match(
            r"^(feat|fix|chore|perf|refactor|docs|test|ci|build|style|revert)"
            r"(\([a-z0-9_-]+\))?[!]?: ",
            first_line,
        ) and not re.match(
            r"^\[[a-zA-Z0-9_-]+\] ",
            first_line,
        ):
            issues.append(f"WARN: Commit {short} message format: {first_line[:80]}")

    return issues


# =============================================================================
# Layer 4: General Hygiene
# =============================================================================


def check_hygiene(root: str, changed_files: list[str]) -> list[str]:
    issues = []

    SUSPICIOUS = [
        (r"\.DS_Store$", "macOS metadata file"),
        (r"\.idea/", "IDE config directory"),
        (r"\.vscode/", "IDE config directory"),
        (r"\.iml$", "IDE module file"),
        (r"\.class$", "compiled Java class"),
        (r"\.pyc$", "compiled Python bytecode"),
        (r"\b__pycache__/", "Python cache directory"),
        (r"\.so$", "compiled C extension"),
        (r"\.env$", "environment file (possibly with secrets)"),
        (r"\.env\.backend$", "backend environment file"),
        (r"^CLAUDE\.md$", "AI instructions file"),
        (r"^htmlcov/", "coverage HTML report"),
        (r"\.coverage$", "coverage data file"),
    ]

    for f in changed_files:
        for pattern, desc in SUSPICIOUS:
            if re.search(pattern, f):
                if _is_safe_public_env_contract(root, f):
                    continue
                issues.append(
                    f"FAIL: Suspicious file ({desc}) should not be committed: {f}"
                )

        full_path = os.path.join(root, f)
        if not os.path.exists(full_path):
            continue

        # Merge conflict markers. Match only marker lines so ordinary strings
        # and comments containing these tokens do not produce false positives.
        content = read_file(full_path)
        markers = sorted(
            {
                match.group(1)
                for match in MERGE_CONFLICT_MARKER_PATTERN.finditer(content)
            }
        )
        if markers:
            issues.append(f"FAIL: Merge conflict markers {markers} found in: {f}")

        # Large files (>500KB)
        size = os.path.getsize(full_path)
        if size > 500_000:
            issues.append(f"WARN: Large file ({size / 1_000_000:.1f}MB): {f}")

    return issues


def _is_safe_public_env_contract(root: str, relative_path: str) -> bool:
    """Return whether a checked-in env contract contains only public pins."""
    expected_keys = PUBLIC_ENV_CONTRACTS.get(relative_path)
    if expected_keys is None:
        return False

    full_path = os.path.join(root, relative_path)
    if not os.path.isfile(full_path):
        return False

    observed_keys: set[str] = set()
    for raw_line in read_file(full_path).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if (
            separator != "="
            or key not in expected_keys
            or key in observed_keys
            or PUBLIC_ENV_VALUE_PATTERN.fullmatch(value) is None
        ):
            return False
        observed_keys.add(key)

    return observed_keys == expected_keys


WORKER_TEST = "tests/algorithms/builtin/test_worker_coverage.py"
INPUT_TEST = "tests/algorithms/test_ingestion_input_bridge.py"
CPU_TEST = "tests/tools/test_cpu_profile.py"


def focused_tests(paths: list[str]) -> list[str]:
    """Select each offline regression at most once, including for removed paths."""
    tests = set()
    for path in paths:
        if path in {
            WORKER_TEST,
            "pyproject.toml",
            "src/tributo/algorithms/api/distribution.py",
        } or path.startswith("src/tributo/algorithms/builtin/"):
            tests.add(WORKER_TEST)
        if path == INPUT_TEST or path.startswith(
            (
                "src/tributo/integrations/algorithm_inputs/",
                "src/tributo/algorithms/input/",
            )
        ):
            tests.add(INPUT_TEST)
        if path in {
            CPU_TEST,
            "pyproject.toml",
            "uv.lock",
            "tools/generate_cpu_profile.py",
            "tools/host_uv_export.py",
        } or path.startswith(
            ("docker/tributo-runtime/cpu/", "docker/tributo-runtime/cpu-py313/")
        ):
            tests.add(CPU_TEST)
    return sorted(tests)


def check_focused(root: str, tests: list[str]) -> list[str]:
    """Use the same interpreter for registration discovery and pytest."""
    if WORKER_TEST in tests:
        group = "tributo.algorithms"
        project = tomllib.loads((Path(root) / "pyproject.toml").read_text())["project"]
        expected = project.get("entry-points", {}).get(group, {})
        try:
            entries = distribution("tributo").entry_points.select(group=group)
        except PackageNotFoundError:
            return ["FAIL: Tributo is not installed. Run uv sync --locked --extra dev."]
        if not expected or {e.name: e.value for e in entries} != expected:
            return [
                "FAIL: stale algorithm entry points. Run uv sync --locked --extra dev."
            ]
    if WORKER_TEST in tests or INPUT_TEST in tests:
        spec = find_spec("tributo")
        source = Path(root) / "src/tributo/__init__.py"
        if (
            not spec
            or not spec.origin
            or Path(spec.origin).resolve() != source.resolve()
        ):
            return [
                "FAIL: run the focused check from this checkout's synced development environment."
            ]
    print("Focused tests:", ", ".join(tests), flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *tests], cwd=root, timeout=120
    )
    if result.returncode:
        return [f"FAIL: focused pytest exited with status {result.returncode}"]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Tributo PR checks")
    parser.add_argument(
        "--worktree", default=DEFAULT_WORKTREE, help="Tributo worktree path"
    )
    parser.add_argument("--base", help="Target branch or commit for the merge base")
    parser.add_argument(
        "--focused",
        action="store_true",
        help="Show the CI plan and run affected offline regressions",
    )
    args = parser.parse_args()
    root = args.worktree or detect_worktree()
    if root is None or not os.path.exists(os.path.join(root, "pyproject.toml")):
        print("ERROR: cannot find a Tributo worktree", file=sys.stderr)
        sys.exit(1)
    try:
        root = os.path.abspath(root)
        base = resolve_base(root, args.base)
        paths, mixed = get_changed_files(root, base)
        changed_files = [
            path for path in paths if os.path.isfile(os.path.join(root, path))
        ]
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: cannot determine changed files: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Worktree: {root}\nMerge base: {base}\nChanged: {len(paths)} files")
    if not paths:
        print("No changed files detected.")
        return
    checks = [
        ("Format and lint", lambda: check_format_lint(root, changed_files)),
        ("Dependency lock", lambda: check_dependency_resolution(root, paths)),
        (
            "CI test policy",
            lambda: check_ci_test_policy(root, paths if args.focused else None),
        ),
        ("Static documentation contracts", lambda: check_docs_contracts(root)),
        ("Python safety", lambda: check_python_safety(root, changed_files, base)),
        ("Suppressions", lambda: check_suppressions(root, changed_files, base)),
        ("Commit messages", lambda: check_commit_messages(root, base)),
        ("File hygiene", lambda: check_hygiene(root, changed_files)),
    ]
    if any(_affects_docs_spelling(path) for path in paths):
        checks.append(("Documentation spelling", lambda: check_docs_spelling(root)))
    if args.focused:
        tests = focused_tests(paths)
        if tests:
            checks.append(("Focused regressions", lambda: check_focused(root, tests)))
        else:
            print("Focused regressions: not triggered")
    issues = []
    if mixed:
        warning = (
            "WARN: checks use working files, not the staged versions of: "
            + ", ".join(mixed)
            + ". Recheck the intended contents before committing."
        )
        print(warning)
        issues.append(warning)
    try:
        for label, check in checks:
            result = check()
            issues.extend(result)
            print(f"{label}: {'PASS' if not result else 'ISSUES'}")
            for issue in result:
                print(f"  {issue}")
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"ERROR: check could not complete: {exc}", file=sys.stderr)
        sys.exit(1)
    errors = sum(issue.startswith("FAIL") for issue in issues)
    warnings = sum(issue.startswith("WARN") for issue in issues)
    suffix = "" if args.focused else " Functional tests not run."
    print(f"RESULT: {errors} error(s), {warnings} warning(s).{suffix}")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()

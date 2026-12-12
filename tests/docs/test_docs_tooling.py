"""Unit tests for documentation-specific tooling."""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest
import yaml

import tools.generate_public_api_reference as public_api_generator
from tools.check_docs import (
    autodoc_targets,
    click_directive,
    command_paths,
    resolve_target,
    root_toctree_targets,
    validate_api_reference,
    validate_doc_code,
    validate_mock_inventory,
    validate_navigation,
    validate_publication_metadata,
    validate_python_examples,
    validate_ray_writing_style,
    validate_repository_examples,
    validate_support_matrix,
    validate_system_landscape_svg,
)
from tools.generate_public_api_reference import (
    build_inventory,
    check_pages,
    component_for,
)
from tributo.util.annotations import DeveloperAPI, PublicAPI

pytestmark = pytest.mark.integration

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "docs" / "_ext"))
stability = importlib.import_module("stability")


def test_autodoc_targets_preserve_source_order() -> None:
    text = """
```{autoclass} tributo.JobConfig
```
```{autofunction} tributo.exporting.export
```
"""
    assert autodoc_targets(text) == (
        "tributo.JobConfig",
        "tributo.exporting.export",
    )


def test_click_directive_requires_explicit_full_tree_options() -> None:
    text = """
```{click} tributo.cli:main
:prog: tributo
:nested: full
```
"""
    assert click_directive(text) == (
        "tributo.cli:main",
        {"prog": "tributo", "nested": "full"},
    )


def test_root_toctree_targets_preserve_titled_entry_order() -> None:
    text = """
```{toctree}
:hidden:
:maxdepth: 4

Overview <overview/index>
Getting Started <quickstart>
Installation <installation>
```
"""
    assert root_toctree_targets(text) == (
        "overview/index",
        "quickstart",
        "installation",
    )


def test_repository_navigation_matches_ray_style_contract() -> None:
    assert validate_navigation(REPOSITORY_ROOT / "docs") == []


@pytest.mark.parametrize(
    ("kind", "slug", "identifier", "expected"),
    [
        pytest.param("branch", "latest", "master", 0, id="development"),
        pytest.param("branch", "latest", "origin/master", 0, id="remote-master"),
        pytest.param("branch", "releases-2.0.0", "releases/2.0.0", 0, id="release"),
        pytest.param("branch", "releases-2.1.0", "releases/2.0.0", 183, id="mismatch"),
        pytest.param(
            "branch", "releases-2.0.0rc1", "releases/2.0.0rc1", 183, id="prerelease"
        ),
        pytest.param("branch", "latest", "feature/test", 183, id="wrong-latest"),
        pytest.param("tag", "tributo-2.0.0", "tributo-2.0.0", 183, id="tag"),
        pytest.param("external", "123", "123", 183, id="preview"),
    ],
)
def test_read_the_docs_publishes_latest_and_release_branches(
    kind: str, slug: str, identifier: str, expected: int
) -> None:
    configuration = yaml.safe_load(
        (REPOSITORY_ROOT / ".readthedocs.yaml").read_text(encoding="utf-8")
    )
    guard = configuration["build"]["jobs"]["post_checkout"][0]
    # Read the Docs wraps the command in single quotes before Docker splits it.
    result = subprocess.run(
        shlex.split(f"/bin/sh -c '{guard}'"),
        env={
            **os.environ,
            "READTHEDOCS_VERSION_TYPE": kind,
            "READTHEDOCS_VERSION": slug,
            "READTHEDOCS_GIT_IDENTIFIER": identifier,
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    assert result.returncode == expected, result.stderr


@pytest.mark.parametrize(
    ("tag", "accepted"),
    [
        ("tributo-2.0.0", True),
        ("tributo-2.1.0rc1", False),
        ("master", False),
        ("unrelated-2.0.0", False),
    ],
)
def test_documentation_mirror_accepts_only_release_tags(
    tag: str, accepted: bool
) -> None:
    workflow = yaml.load(
        (REPOSITORY_ROOT / ".github/workflows/docs-deploy.yml").read_text(
            encoding="utf-8"
        ),
        Loader=yaml.BaseLoader,
    )
    assert workflow["on"]["push"] == {"tags": ["tributo-*"]}
    build = workflow["jobs"]["build"]
    assert build["if"] == "github.ref_type == 'tag'"
    sphinx = next(
        step
        for step in build["steps"]
        if step.get("name") == "Build strict Sphinx site"
    )
    assert sphinx["env"]["TRIBUTO_DOCS_VERSION"] == "${{ github.ref_name }}"
    guard = next(
        step["run"]
        for step in build["steps"]
        if step.get("name") == "Require a formal release tag"
    )
    result = subprocess.run(
        ["bash", "-c", guard],
        env={**os.environ, "RELEASE_TAG": tag},
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert (result.returncode == 0) is accepted


def test_repository_doc_code_compiles() -> None:
    assert validate_doc_code(REPOSITORY_ROOT / "docs") == []


def test_repository_cluster_examples_compile() -> None:
    assert validate_repository_examples(REPOSITORY_ROOT) == []


def test_repository_headings_match_ray_style_contract() -> None:
    assert validate_ray_writing_style(REPOSITORY_ROOT / "docs") == []


def test_generated_public_api_reference_covers_source_inventory() -> None:
    inventory = build_inventory()

    assert inventory
    assert len({symbol.target for symbol in inventory}) == len(inventory)
    assert all(
        not symbol.module.startswith("tributo.streaming") for symbol in inventory
    )
    assert all(
        "tributo.streaming" not in page
        for page in public_api_generator.expected_pages(inventory).values()
    )
    assert {component_for(symbol) for symbol in inventory} == {
        "algorithms-training",
        "core",
        "data",
        "extensions",
        "inference-serving",
        "model-lifecycle",
    }
    assert all(
        page.endswith("\n") and not page.endswith("\n\n")
        for page in public_api_generator.expected_pages(inventory).values()
    )
    assert check_pages(inventory) == []


def test_public_api_inventory_classifies_exceptions_by_base_class() -> None:
    tree = ast.parse(
        """class BrokerError:
    pass

class ActualError(Exception):
    pass
"""
    )
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]

    assert [public_api_generator._is_exception_class(node) for node in classes] == [
        False,
        True,
    ]


def test_api_reference_validation_reuses_source_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = public_api_generator.build_inventory
    calls = 0

    def counting_build_inventory(
        source_root: Path = public_api_generator.SOURCE_ROOT,
    ) -> tuple[public_api_generator.PublicSymbol, ...]:
        nonlocal calls
        calls += 1
        return original(source_root)

    monkeypatch.setattr(
        public_api_generator,
        "build_inventory",
        counting_build_inventory,
    )

    assert validate_api_reference(REPOSITORY_ROOT / "docs", import_objects=False) == []
    assert calls == 1


def test_resolve_target_imports_longest_module_prefix() -> None:
    assert resolve_target("pathlib.Path") is Path


def test_mock_inventory_is_sorted_and_third_party_only() -> None:
    assert validate_mock_inventory() == []


def test_stability_extension_handles_every_contract_level() -> None:
    @PublicAPI(stability="stable")
    class StableAPI:
        pass

    @PublicAPI(stability="beta")
    def beta_api() -> None:
        pass

    @PublicAPI(stability="alpha")
    def alpha_api() -> None:
        pass

    @DeveloperAPI
    def developer_api() -> None:
        pass

    def unannotated() -> None:
        pass

    assert stability.get_object_stability(StableAPI) == "stable"
    assert stability.get_object_stability(beta_api) == "beta"
    assert stability.get_object_stability(alpha_api) == "alpha"
    assert stability.get_object_stability(developer_api) == "developer"
    assert stability.get_object_stability(unannotated) == "developer"


def test_stability_extension_only_marks_top_level_objects() -> None:
    @PublicAPI(stability="stable")
    class StableAPI:
        pass

    lines = ["Existing documentation."]
    stability.add_stability_to_docstring(
        None, "class", "example.StableAPI", StableAPI, None, lines
    )
    assert ":::{admonition} Stable API" in lines
    assert ":class: tributo-stability tributo-stability-stable" in lines

    method_lines = ["Method documentation."]
    stability.add_stability_to_docstring(
        None, "method", "example.StableAPI.method", object(), None, method_lines
    )
    assert method_lines == ["Method documentation."]


def test_command_paths_walk_nested_click_groups() -> None:
    @click.group()
    def cli() -> None:
        """Test command."""

    @cli.group()
    def serve() -> None:
        """Serve commands."""

    @serve.command()
    def start() -> None:
        """Start serving."""

    assert command_paths(cli) == ("tributo serve", "tributo serve start")


def test_python_example_validation_supports_explicit_pseudocode(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    (docs_root / "valid.md").write_text(
        "```python\nvalue = 1\n```\n",
        encoding="utf-8",
    )
    (docs_root / "pseudocode.md").write_text(
        "<!-- docs-check: skip-python -->\n"
        "```python\nProvider.open(Source) -> Handle\n```\n",
        encoding="utf-8",
    )
    assert validate_python_examples(docs_root) == []


def test_repository_example_validation_rejects_invalid_python(
    tmp_path: Path,
) -> None:
    examples_root = tmp_path / "examples"
    examples_root.mkdir()
    (examples_root / "invalid.py").write_text(
        "if True print('invalid')\n",
        encoding="utf-8",
    )

    errors = validate_repository_examples(tmp_path)

    assert len(errors) == 1
    assert "invalid repository example" in errors[0]


def test_publication_metadata_matches_project_documentation_url(
    tmp_path: Path,
) -> None:
    documentation_url = "https://docs.example.test/"
    docs_root = tmp_path / "docs"
    static_root = docs_root / "_static"
    static_root.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'name = "example"\n'
        "[project.urls]\n"
        f'Documentation = "{documentation_url}"\n',
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        f"[Docs]({documentation_url})\n"
        f"[Quickstart]({documentation_url}page/getting-started/quickstart/)\n"
        f"[Support]({documentation_url}page/reference/support-matrix/)\n",
        encoding="utf-8",
    )
    versions_path = static_root / "versions.json"
    versions_path.write_text(
        json.dumps(
            [
                {
                    "name": "2.1.0",
                    "version": "tributo-2.1.0",
                    "url": f"{documentation_url}en/releases-2.1.0/",
                },
                {
                    "name": "2.0.0",
                    "version": "tributo-2.0.0",
                    "url": f"{documentation_url}en/tributo-2.0.0/",
                },
            ]
        ),
        encoding="utf-8",
    )

    assert validate_publication_metadata(docs_root) == []

    versions_path.write_text(
        json.dumps(
            [
                {
                    "name": "2.0.0",
                    "version": "tributo-2.0.0",
                    "url": "https://stale.example.test/",
                },
                {
                    "name": "2.1.0",
                    "version": "tributo-2.1.0",
                    "url": f"{documentation_url}en/releases-2.0.0/",
                },
                {"version": "latest", "url": f"{documentation_url}en/latest/"},
            ]
        ),
        encoding="utf-8",
    )
    errors = validate_publication_metadata(docs_root)
    assert sum("invalid URL" in error for error in errors) == 2
    assert any("invalid release version 'latest'" in error for error in errors)


def test_publication_metadata_supports_matching_release_source_tag(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    static_root = docs_root / "_static"
    static_root.mkdir(parents=True)
    base = "https://github.com/jiangxt2/Tributo/blob/tributo-2.0.0/docs/"
    project = tmp_path / "pyproject.toml"
    project.write_text(
        '[project]\nname="tributo"\nversion="2.0.0"\n[project.urls]\n'
        'Repository="https://github.com/jiangxt2/tributo"\n'
        f'Documentation="{base}index.md"\n',
        encoding="utf-8",
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        f"{base}index.md\n{base}getting-started/quickstart.md\n"
        f"{base}reference/support-matrix.md\n",
        encoding="utf-8",
    )
    versions = static_root / "versions.json"
    versions.write_text(
        json.dumps(
            [
                {
                    "version": "tributo-2.0.0",
                    "url": "https://tributo.readthedocs.io/en/tributo-2.0.0/",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert validate_publication_metadata(docs_root) == []
    project.write_text(
        project.read_text().replace('version="2.0.0"', 'version="2.1.0"'),
        encoding="utf-8",
    )
    assert any(
        "tag does not match" in error
        for error in validate_publication_metadata(docs_root)
    )
    project.write_text(
        project.read_text()
        .replace('version="2.1.0"', 'version="2.0.0"')
        .replace('jiangxt2/tributo"', 'other/tributo"'),
        encoding="utf-8",
    )
    assert any(
        "repository does not match" in error
        for error in validate_publication_metadata(docs_root)
    )


def _load_docs_conf(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
) -> dict[str, Any]:
    for name in (
        "GITHUB_EVENT_NAME",
        "GITHUB_REF_NAME",
        "READTHEDOCS_CANONICAL_URL",
        "READTHEDOCS_GIT_IDENTIFIER",
        "READTHEDOCS_LANGUAGE",
        "READTHEDOCS_VERSION",
        "READTHEDOCS_VERSION_TYPE",
        "TRIBUTO_DOCS_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return runpy.run_path(str(REPOSITORY_ROOT / "docs" / "conf.py"))


def test_docs_conf_uses_editable_branch_and_canonical_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _load_docs_conf(
        monkeypatch,
        {
            "READTHEDOCS_GIT_IDENTIFIER": "docs/example",
            "READTHEDOCS_VERSION_TYPE": "branch",
            "READTHEDOCS_VERSION": "latest",
        },
    )

    documentation_url = config["documentation_url"]
    assert documentation_url == "https://tributo.readthedocs.io/"
    assert config["html_baseurl"] == documentation_url
    assert config["html_context"]["github_version"] == "docs/example"
    assert config["html_theme_options"]["use_edit_page_button"] is True
    assert "tributo-versions" in config["html_theme_options"]["navbar_persistent"]
    assert config["html_context"]["current_release"] == "latest"
    assert config["html_title"] == "Tributo Development"
    assert any(
        entry["version"] == "releases-2.0.0"
        for entry in config["html_context"]["release_versions"]
    )


def test_docs_conf_maps_read_the_docs_chinese_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _load_docs_conf(monkeypatch, {"READTHEDOCS_LANGUAGE": "zh-cn"})

    assert config["language"] == "zh_CN"
    assert config["locale_dirs"] == ["locale"]


def test_pages_uses_the_validated_release_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    read_text = Path.read_text
    project_file = REPOSITORY_ROOT / "pyproject.toml"

    def release_metadata(path: Path, *args: Any, **kwargs: Any) -> str:
        content = read_text(path, *args, **kwargs)
        if path == project_file:
            return re.sub(
                r'(?m)^version = "[^"]+"$', 'version = "2.1.0"', content, count=1
            )
        return content

    monkeypatch.setattr(Path, "read_text", release_metadata)
    config = _load_docs_conf(monkeypatch, {"TRIBUTO_DOCS_VERSION": "tributo-2.1.0"})
    assert config["html_context"]["current_release"] == "releases-2.1.0"
    assert any(
        entry["version"] == "releases-2.1.0"
        for entry in config["html_context"]["release_versions"]
    )


def test_pages_rejects_a_tag_that_does_not_match_package_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="Pages tag"):
        _load_docs_conf(monkeypatch, {"TRIBUTO_DOCS_VERSION": "tributo-99.0.0"})


def test_release_branch_must_match_package_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="does not match"):
        _load_docs_conf(monkeypatch, {"READTHEDOCS_VERSION": "releases-99.0.0"})


def test_documentation_environment_indexes_chinese_terms() -> None:
    # Sphinx silently omits Chinese terms when its optional tokenizer is absent.
    # Use the same warning policy as the standalone Sphinx build.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sphinx.search.zh import SearchChinese\n"
            'terms = set(SearchChinese({}).split("模型训练与推理"))\n'
            'assert {"模型", "训练", "推理"}.issubset(terms), terms\n',
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("language", "page_uri", "expected"),
    [
        pytest.param("en", "", "zh/", id="english-home"),
        pytest.param("zh_CN", "", "../", id="chinese-home"),
        pytest.param(
            "en",
            "how-to/training/",
            "../../zh/how-to/training/",
            id="english-nested-page",
        ),
        pytest.param(
            "zh_CN",
            "how-to/training/",
            "../../../how-to/training/",
            id="chinese-nested-page",
        ),
    ],
)
def test_docs_language_links_and_nested_page_sections(
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    page_uri: str,
    expected: str,
) -> None:
    config = _load_docs_conf(monkeypatch, {})
    context = {
        "toc": '<ul><li><a href="#">Title</a><ul><li><a href="#step">Step</a></li></ul></li></ul>',
        "generate_toctree_html": lambda *args, **kwargs: (
            '<ul><li class="current"><a href="parent/">Group</a>'
            '<ul><li class="current"><a href="#">Page</a></li></ul></li></ul>'
        ),
    }
    app = SimpleNamespace(
        config=SimpleNamespace(language=language),
        builder=SimpleNamespace(get_target_uri=lambda name: page_uri),
    )
    config["add_page_context"](app, "page", "page.html", context, None)

    assert context["language_switch_href"] == expected
    navigation = context["site_navigation"]
    current = navigation.select("li.current")[-1]
    assert current.select_one(":scope > .tributo-page-sections a")["href"] == "#step"
    assert (
        navigation.select("li.current")[0].select_one(":scope > .tributo-page-sections")
        is None
    )


def test_docs_navigation_expands_all_sections_on_quickstart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _load_docs_conf(monkeypatch, {})
    options: dict[str, Any] = {}

    def render_tree(kind: str, **kwargs: Any) -> str:
        options.update(kwargs)
        return (
            '<ul><li class="toctree-l1"><a href="getting-started/">Getting started</a>'
            '<details><ul><li class="toctree-l2"><a href="getting-started/installation/">Install</a>'
            '<details><ul><li><a href="getting-started/quickstart/">Quickstart</a></li>'
            "</ul></details></li></ul></details></li></ul>"
        )

    context = {
        "toc": '<ul><li><a href="#">Getting started</a><ul><li><a href="#prepare-the-environment">Prepare</a></li></ul></li></ul>',
        "generate_toctree_html": render_tree,
    }
    app = SimpleNamespace(
        config=SimpleNamespace(language="en"),
        builder=SimpleNamespace(get_target_uri=lambda name: ""),
    )
    config["add_page_context"](app, "index", "page.html", context, None)

    navigation = context["site_navigation"]
    assert options["collapse"] is False
    assert options["maxdepth"] == 0
    assert len(navigation.select("details")) == 2
    assert all(details.has_attr("open") for details in navigation.select("details"))
    assert navigation.select_one("li.toctree-l1.current.active")
    assert (
        navigation.select_one(".tributo-page-sections a")["href"]
        == "#prepare-the-environment"
    )


def test_chinese_canonical_url_uses_the_same_release_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _load_docs_conf(monkeypatch, {})
    runtime = SimpleNamespace(
        language="zh_CN",
        html_baseurl="https://tributo.readthedocs.io/en/tributo-2.0.0/",
        html_context={},
    )
    config["configure_locale"](None, runtime)

    assert runtime.html_baseurl == "https://tributo.readthedocs.io/en/tributo-2.0.0/zh/"
    assert runtime.html_context["canonical_url"] == runtime.html_baseurl


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        pytest.param(
            {},
            "https://tributo.readthedocs.io/",
            id="local-fallback",
        ),
        pytest.param(
            {
                "READTHEDOCS_CANONICAL_URL": (
                    "https://tributo.readthedocs.io/en/tributo-2.0.0/"
                ),
                "READTHEDOCS_VERSION": "latest",
            },
            "https://tributo.readthedocs.io/en/tributo-2.0.0/",
            id="rtd-canonical",
        ),
    ],
)
def test_docs_conf_canonical_url_is_independent_of_legacy_manifest(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    expected: str,
) -> None:
    manifest = REPOSITORY_ROOT / "docs" / "_static" / "versions.json"
    read_text = Path.read_text

    def read_without_manifest(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == manifest:
            raise FileNotFoundError(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_without_manifest)
    config = _load_docs_conf(monkeypatch, environment)

    assert config["html_baseurl"] == expected
    assert config["html_context"]["canonical_url"] == expected


@pytest.mark.parametrize(
    "environment",
    [
        {
            "READTHEDOCS_GIT_IDENTIFIER": "123",
            "READTHEDOCS_VERSION_TYPE": "external",
        },
        {
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_REF_NAME": "feature/pr-preview",
        },
    ],
)
def test_docs_conf_disables_edit_button_for_pull_request_previews(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
) -> None:
    config = _load_docs_conf(monkeypatch, environment)

    assert config["html_theme_options"]["use_edit_page_button"] is False


def test_ray_style_validation_ignores_code_and_rejects_numbered_title_case(
    tmp_path: Path,
) -> None:
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    path = docs_root / "guide.md"
    path.write_text(
        "# API Reference\n\n## 1. Setup\n\n```python\n# 2. Code Comment\n```\n",
        encoding="utf-8",
    )

    errors = validate_ray_writing_style(docs_root)

    assert any("sentence case" in error for error in errors)
    assert any("numeric prefix" in error for error in errors)
    assert all("Code Comment" not in error for error in errors)


def test_repository_system_landscape_svg_matches_contract() -> None:
    path = REPOSITORY_ROOT / "docs" / "images" / "tributo-system-landscape.svg"
    assert validate_system_landscape_svg(path) == []


def test_system_landscape_svg_validation_rejects_unsafe_and_inaccessible_svg(
    tmp_path: Path,
) -> None:
    path = tmp_path / "landscape.svg"
    path.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"
  role="img" aria-labelledby="title">
  <title id="title">\u67b6\u6784</title>
  <desc id="description">Description</desc>
  <style>
    @import "https://example.com/theme.css";
    .unsafe { fill: url(https://example.com/fill.svg); }
    @media (max-width: 9px) { .narrow { display: block; } }
  </style>
  <g class="desktop"><rect class="boundary"/></g>
  <g class="narrow"/>
  <foreignObject/>
  <script>javascript:alert(1)</script>
  <image href="https://example.com/external.png"/>
</svg>
""",
        encoding="utf-8",
    )

    errors = validate_system_landscape_svg(path)

    assert any("CJK characters" in error for error in errors)
    assert any("CSS @import" in error for error in errors)
    assert any("SVG CSS resource" in error for error in errors)
    assert any("desc id must appear in aria-labelledby" in error for error in errors)
    assert any("forbidden SVG element foreignObject" in error for error in errors)
    assert any("forbidden SVG element script" in error for error in errors)
    assert any("internal fragments" in error for error in errors)
    assert any(
        "narrow layout must show the framework boundary" in error for error in errors
    )
    assert any("forced-colors theme" in error for error in errors)


def test_system_landscape_svg_validation_rejects_malformed_xml(
    tmp_path: Path,
) -> None:
    path = tmp_path / "landscape.svg"
    path.write_text("<svg>", encoding="utf-8")

    assert any(
        "malformed SVG XML" in error for error in validate_system_landscape_svg(path)
    )


def test_system_landscape_svg_validation_accepts_nested_media_query_variants(
    tmp_path: Path,
) -> None:
    path = tmp_path / "landscape.svg"
    path.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"
  role="img" aria-labelledby="title description">
  <title id="title">Landscape</title>
  <desc id="description">Description</desc>
  <defs>
    <style>
      @MeDiA(max-width : 9px) { .narrow { display: block; } }
      @MEDIA ( forced-colors : ACTIVE ) { text { fill: CanvasText; } }
    </style>
  </defs>
  <g class="desktop"><rect class="boundary"/></g>
  <g class="narrow"><rect class="boundary"/></g>
</svg>
""",
        encoding="utf-8",
    )

    assert validate_system_landscape_svg(path) == []


def test_system_landscape_svg_validation_ignores_media_queries_in_comments(
    tmp_path: Path,
) -> None:
    path = tmp_path / "landscape.svg"
    path.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"
  role="img" aria-labelledby="title description">
  <title id="title">Landscape</title>
  <desc id="description">Description</desc>
  <style>
    /* @media (max-width: 9px) and @media (forced-colors: active) */
  </style>
  <g class="desktop"><rect class="boundary"/></g>
  <g class="narrow"><rect class="boundary"/></g>
</svg>
""",
        encoding="utf-8",
    )

    errors = validate_system_landscape_svg(path)

    assert any("narrow-screen media query" in error for error in errors)
    assert any("forced-colors theme" in error for error in errors)


def test_static_support_matrix_validation_rejects_duplicate_markers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "support-matrix.md"
    path.write_text(
        "<!-- BEGIN GENERATED: TRIBUTO ALGORITHM SUPPORT -->\n"
        "<!-- BEGIN GENERATED: TRIBUTO ALGORITHM SUPPORT -->\n"
        "<!-- END GENERATED: TRIBUTO ALGORITHM SUPPORT -->\n",
        encoding="utf-8",
    )

    errors = validate_support_matrix(path, compare_snapshot=False)

    assert len(errors) == 1
    assert "found begin=2, end=1" in errors[0]

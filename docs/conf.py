"""Sphinx configuration for the Tributo documentation."""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import tomllib
from pathlib import Path

from bs4 import BeautifulSoup
from sphinx.util.osutil import relative_uri

DOCS_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = DOCS_DIR.parent

sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(DOCS_DIR / "_ext"))

DOC_MOCK_IMPORTS = importlib.import_module("mock_imports").DOC_MOCK_IMPORTS

project_metadata = tomllib.loads(
    (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
)["project"]

project = "Tributo"
author = "Tributo Contributors"
copyright = "2026, Tributo Contributors"
release = str(project_metadata["version"])
version = release
language = "zh_CN" if os.environ.get("READTHEDOCS_LANGUAGE") == "zh-cn" else "en"
locale_dirs = ["locale"]
gettext_compact = False
documentation_url = "https://tributo.readthedocs.io/"
build_commit = (
    os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")
    or os.environ.get("GITHUB_SHA")
    or os.environ.get("TRIBUTO_DOCS_COMMIT")
    or "local"
)
is_external_preview = (
    os.environ.get("READTHEDOCS_VERSION_TYPE") == "external"
    or os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
)
github_version = (
    os.environ.get("READTHEDOCS_GIT_IDENTIFIER")
    or os.environ.get("GITHUB_REF_NAME")
    or "master"
)

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_click",
    "sphinxcontrib.spelling",
    "stability",
]

source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", ".DS_Store", "Thumbs.db"]
templates_path = ["_templates"]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
]
myst_heading_anchors = 3

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}
autodoc_preserve_defaults = True
autoclass_content = "class"

# The RTD and lightweight CI environments import Tributo source code with
# third-party runtime packages mocked. The real-import CI job disables all
# mocks and repeats the strict build in the locked project environment.
use_real_imports = os.environ.get("SPHINX_REAL_IMPORTS") == "1"
autodoc_mock_imports = [] if use_real_imports else list(DOC_MOCK_IMPORTS)
sphinx_click_mock_imports = autodoc_mock_imports

skip_intersphinx = os.environ.get("TRIBUTO_DOCS_SKIP_INTERSPHINX") == "1"
inventory_dir = os.environ.get("TRIBUTO_DOCS_INVENTORY_DIR")
intersphinx_targets = {
    "python": "https://docs.python.org/3",
    "pydantic": "https://pydantic.dev/docs/validation/latest",
}
intersphinx_mapping = (
    {}
    if skip_intersphinx
    else {
        name: (
            target,
            str(REPOSITORY_ROOT / inventory_dir / f"{name}.inv")
            if inventory_dir
            else None,
        )
        for name, target in intersphinx_targets.items()
    }
)
intersphinx_timeout = 30

nitpicky = True
nitpick_ignore_regex = [
    (
        "py:class",
        r"(?:numpy|pandas|pyarrow|ray|torch|xgboost)(?:\..*)?",
    ),
    (
        "py:obj",
        r"(?:numpy|pandas|pyarrow|ray|torch|xgboost)(?:\..*)?",
    ),
]

html_theme = "pydata_sphinx_theme"
is_development = os.environ.get("READTHEDOCS_VERSION") == "latest"
html_title = "Tributo Development" if is_development else f"Tributo {version}"
html_baseurl = os.environ.get(
    "READTHEDOCS_CANONICAL_URL",
    documentation_url,
)
html_logo = "images/tributo-favicon.svg"
html_favicon = "images/tributo-favicon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = [("tributo.js", {"defer": "defer"})]
html_show_sourcelink = False
html_theme_options = {
    "logo": {"text": "Tributo"},
    "navigation_with_keys": True,
    "navigation_depth": 4,
    "show_toc_level": 2,
    "use_edit_page_button": not is_external_preview,
    "navbar_center": [],
    "navbar_persistent": ["tributo-versions", "language-switcher", "search-button"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": [],
    "footer_start": ["copyright"],
    "footer_end": ["build-metadata"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/jiangxt2/tributo",
            "icon": "fa-brands fa-github",
        }
    ],
}
html_sidebars = {
    "**": ["sidebar-toggle", "main-sidebar"],
}
html_context = {
    "build_commit": build_commit,
    "canonical_url": html_baseurl,
    "display_github": True,
    "github_user": "jiangxt2",
    "github_repo": "tributo",
    "github_version": github_version,
    "doc_path": "docs",
}
try:
    legacy_versions = json.loads((DOCS_DIR / "_static" / "versions.json").read_text())
except FileNotFoundError:
    legacy_versions = []
release_versions = [
    {
        "name": item["name"],
        "version": f"releases-{match.group(1)}",
        "url": f"{documentation_url}en/releases-{match.group(1)}/",
    }
    for item in legacy_versions
    if (match := re.fullmatch(r"tributo-(\d+\.\d+\.\d+)", item["version"]))
]
current_release = os.environ.get("READTHEDOCS_VERSION") or os.environ.get(
    "TRIBUTO_DOCS_VERSION", ""
)
tag = re.fullmatch(r"tributo-(\d+\.\d+\.\d+)", current_release)
if tag:
    if os.environ.get("TRIBUTO_DOCS_VERSION") and release != tag.group(1):
        raise ValueError(f"Pages tag {tag.group(1)} does not match {release}")
    current_release = f"releases-{tag.group(1)}"
if not re.fullmatch(r"releases-\d+\.\d+\.\d+|latest", current_release):
    current_release = (
        f"releases-{release}" if re.fullmatch(r"\d+\.\d+\.\d+", release) else "latest"
    )
if current_release.startswith("releases-"):
    selected_version = current_release.removeprefix("releases-")
    if os.environ.get("READTHEDOCS_VERSION", "").startswith("releases-"):
        if release != selected_version:
            raise ValueError(
                f"Documentation version {selected_version} does not match {release}"
            )
if (
    current_release
    and not any(item["version"] == current_release for item in release_versions)
    and current_release != "latest"
):
    release_versions.insert(
        0,
        {
            "name": current_release.removeprefix("releases-"),
            "version": current_release,
            "url": f"{documentation_url}en/{current_release}/",
        },
    )
html_context.update(release_versions=release_versions, current_release=current_release)

linkcheck_anchors = False
linkcheck_retries = 2
linkcheck_timeout = 10
linkcheck_ignore = [
    r"http://127\.0\.0\.1(?::\d+)?(?:/.*)?",
    r"http://localhost(?::\d+)?(?:/.*)?",
]

spelling_lang = "en_US"
spelling_word_list_filename = "spelling_wordlist.txt"
spelling_show_suggestions = False
spelling_exclude_patterns = ["reference/api/*.md"]


def configure_locale(app, config):
    """Keep both language trees under one versioned documentation origin."""
    del app
    if config.language == "zh_CN" and config.html_baseurl:
        config.html_baseurl = config.html_baseurl.rstrip("/") + "/zh/"
    if config.language == "zh_CN" and is_development:
        config.html_title = "Tributo 开发版"
    config.html_context["canonical_url"] = config.html_baseurl


def add_page_context(app, pagename, templatename, context, doctree):
    """Link counterpart pages and nest active page sections in the left nav."""
    del templatename, doctree
    page_uri = app.builder.get_target_uri(pagename)
    chinese = app.config.language == "zh_CN"
    current_uri = f"zh/{page_uri}" if chinese else page_uri
    target_uri = page_uri if chinese else f"zh/{page_uri}"
    context["language_switch_href"] = relative_uri(current_uri, target_uri)
    context["language_switch_lang"] = "en" if chinese else "zh-CN"
    context["language_switch_label"] = "English" if chinese else "简体中文"
    context["version_switch_label"] = "选择版本" if chinese else "Select version"
    context["development_label"] = "开发版" if chinese else "Development"
    context["navigation_label"] = "文档导航" if chinese else "Documentation"

    navigation = BeautifulSoup(
        str(
            context["generate_toctree_html"](
                "sidebar",
                show_nav_level=8,
                startdepth=0,
                maxdepth=0,
                collapse=False,
                includehidden=True,
                titles_only=True,
            )
        ),
        "html.parser",
    )
    for details in navigation.select("details"):
        details["open"] = "open"
    current_entries = navigation.select("li.current")
    if pagename == "index" and not current_entries:
        first_entry = navigation.select_one("li.toctree-l1")
        if first_entry is not None:
            first_entry["class"] = [*first_entry.get("class", []), "current", "active"]
            current_entries = [first_entry]
    sections = BeautifulSoup(context.get("toc", ""), "html.parser").select_one(
        "ul > li > ul"
    )
    if current_entries and sections is not None:
        sections["class"] = ["nav", "tributo-page-sections"]
        current_entries[-1].append(sections)
    context["site_navigation"] = navigation


def setup(app):
    app.connect("config-inited", configure_locale)
    app.connect("html-page-context", add_page_context, priority=600)

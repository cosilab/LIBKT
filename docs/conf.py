"""Sphinx configuration for the LIBKT documentation."""

import os
from pathlib import Path
import sys

# Only the lightweight configuration and schema modules are autodocumented.
# Building the docs does not require installing the ML/LLM dependencies.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from libkt import __version__

project = "LIBKT"
author = "LIBKT contributors"
copyright = "2026, LIBKT contributors"
release = __version__
version = release
language = "en"

extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = ["_build", ".DS_Store", "Thumbs.db"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_preserve_defaults = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True
python_display_short_literal_types = True

html_theme = "pydata_sphinx_theme"
html_title = f"LIBKT {release} documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/logo.svg"
html_baseurl = os.environ.get("DOCS_SITE_URL", "")
html_theme_options = {
    "logo": {"text": "LIBKT"},
    "show_nav_level": 2,
    "navigation_depth": 3,
    "show_toc_level": 2,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}
html_sidebars = {"index": [], "**": ["sidebar-nav-bs"]}

# GitHub supplies these values in CI; no repository name is baked into the site.
repository = os.environ.get("GITHUB_REPOSITORY")
if repository:
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    html_theme_options["github_url"] = f"{server}/{repository}"

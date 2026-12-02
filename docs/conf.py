"""Sphinx configuration for eqhazard (MyST-NB, sphinx-book-theme). Built with -W in CI."""

import importlib.metadata

project = "eq-hazard"
author = "eqhazard contributors"
copyright = "2026, eqhazard contributors"
release = importlib.metadata.version("eqhazard")

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
]
source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "jupyter_execute", ".jupyter_cache", "dev/PROGRESS_TEMPLATE.md", "**/.ipynb_checkpoints"]
# Napoleon turns the words of "Array of shape (...)" return types into Python cross-references, and
# several classes define a `shape` attribute, so "shape" is ambiguous. Only that ambiguity category is
# suppressed (docs/decisions/tooling.md); all other warnings stay errors under -W.
suppress_warnings = ["ref.python"]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "substitution"]
myst_heading_anchors = 3
# Book chapters are notebooks executed in place with saved outputs; the site never executes them.
nb_execution_mode = "off"
nb_execution_raise_on_error = True
nb_merge_streams = True

# MathJax 3, pinned to an exact release so the book renders the same everywhere.
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "undoc-members": False}

# Copy-button: strip prompts so copied cells run as-is.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

html_theme = "sphinx_book_theme"
html_title = "eq-hazard"
html_static_path = ["_static"]
html_theme_options = {
    "repository_url": "https://github.com/phylas-integrity/eq-hazard",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_issues_button": True,
    "use_source_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "home_page_in_toc": True,
    "show_navbar_depth": 1,
    "show_toc_level": 2,
    "toc_title": "Contents",
}

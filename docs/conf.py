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
# Book chapters are notebooks committed with saved outputs. The build re-executes them through the jupyter cache,
# so the rendered outputs are always produced by the code in the repository, and a failing cell fails the build.
nb_execution_mode = "cache"
nb_execution_raise_on_error = True
nb_execution_timeout = 300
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
html_title = "eq-hazard: differentiable seismic hazard"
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
    "launch_buttons": {
        "binderhub_url": "https://mybinder.org",
        "colab_url": "https://colab.research.google.com",
        "notebook_interface": "jupyterlab",
    },
    "home_page_in_toc": True,
    "show_navbar_depth": 1,
    "show_toc_level": 2,
    "toc_title": "Contents",
}


# Some module docstrings use a plain-text "Governing equations" layout whose maths (for example `|a|`, `a^2`) is not
# valid reST. Those module docstrings are shown as a literal block after their first paragraph, and bars in other
# docstrings are escaped so `|a|` is not read as a substitution reference.
_LITERAL_MODULES = {"eqhazard.testing.fixtures", "eqhazard.testing.invariants"}


def _fix_docstring(app, what, name, obj, options, lines):
    """Make plain-text docstring layouts safe for reST (runs for every autodoc object)."""
    if what == "module" and name in _LITERAL_MODULES:
        head = []
        for i, line in enumerate(lines):
            if not line.strip() and head:
                body = lines[i + 1 :]
                lines[:] = [*head, "", "Details (plain text)::", ""] + ["    " + b if b.strip() else "" for b in body]
                return
            head.append(line)
        return
    if what != "module":
        lines[:] = [ln.replace("|", chr(92) + "|") for ln in lines]


def setup(app):
    """Register the docstring hook."""
    app.connect("autodoc-process-docstring", _fix_docstring)

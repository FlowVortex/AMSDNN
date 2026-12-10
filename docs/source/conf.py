# Configuration file for the Sphinx documentation builder.

from datetime import date
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib

matplotlib.use("agg")
matplotlib.rcParams["savefig.dpi"] = 100
matplotlib.rcParams["figure.max_open_warning"] = 40

project = "AMSDNN"
author = "whenxuan"
copyright = f"2025-{date.today().year}, {author}"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    release = version("amsdnn")
except PackageNotFoundError:
    release = "0.0.1"
version = release

extensions = [
    "sphinx_copybutton",
    "sphinx.ext.duration",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
]

autosectionlabel_prefix_document = True
autosummary_generate = True

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_custom_sections = [("Arguments", "params_style")]

autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "undoc-members": False,
    "private-members": False,
    "special-members": False,
}
autodoc_typehints = "description"

sphinx_gallery_conf = {
    "examples_dirs": "../../examples/python",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"\.py$",
    "ignore_pattern": r"__init__\.py",
    "nested_sections": False,
    "download_all_examples": True,
    "reset_modules": ("matplotlib",),
    "abort_on_example_error": False,
    "min_reported_time": 1,
    "matplotlib_animations": False,
}
if os.environ.get("AMSDNN_DOC_SKIP_GALLERY") == "1":
    sphinx_gallery_conf["plot_gallery"] = False

templates_path = []
source_suffix = {".rst": "restructuredtext"}
language = "en"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/logo.png"
html_favicon = "_static/logo.png"
html_css_files = ["theme_overrides.css", "custom.css"]
# MathJax 4 pulls font pieces from a CDN. That request fails here and then
# every formula stays as raw TeX. Ship the MathJax 3 SVG bundle instead.
mathjax_path = "mathjax/tex-svg.js"
mathjax3_config = {
    "tex": {
        "inlineMath": [[r"\(", r"\)"]],
        "displayMath": [[r"\[", r"\]"]],
    },
    "svg": {"fontCache": "global"},
}
html_title = "AMSDNN"
html_show_sourcelink = False
html_sidebars = {
    "index": [],
    "API/*": [],
    "auto_examples/index": [],
    "auto_examples/*/index": [],
}

html_theme_options = {
    "announcement": "",
    "logo": {
        "image_light": "_static/logo.png",
        "image_dark": "_static/logo.png",
        "text": "AMSDNN",
        "alt_text": "AMSDNN",
    },
    "header_links_before_dropdown": 6,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/FlowVortex/AMSDNN",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
    ],
    "navbar_align": "content",
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "secondary_sidebar_items": {
        "**": ["page-toc", "sourcelink"],
    },
    "show_toc_level": 4,
    "collapse_navigation": True,
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
    "pygments_light_style": "xcode",
    "pygments_dark_style": "monokai",
    "show_prev_next": False,
    "show_nav_level": 1,
    "back_to_top_button": True,
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

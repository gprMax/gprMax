# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

project = "gprMax"
copyright = f'2015-{time.strftime("%Y")}, The University of Edinburgh, United Kingdom. gprMax authors and contributors'
author = "Antonis Giannopoulos, Craig Warren, Iraklis Giannakis, John Hartley, and Nathan Mannall"
with (ROOT / "gprMax/_version.py").open(encoding="utf-8") as fd:
    version = re.search(r'^__version__\s*=\s*[\'"]([^\'"]*)[\'"]', fd.read(), re.MULTILINE).group(1)

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.mathjax",
    "sphinx.ext.autodoc",
    "sphinx.ext.imgconverter",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
]

autodoc_mock_imports = [
    "h5py",
    "humanize",
    "mpi4py_fft",
    "mpi4py",
    "psutil",
    "terminaltables",
    "tqdm",
    "gprMax.cython",
]

# Figure numbering
numfig = True

templates_path = ["_templates"]
try:
    import reframe  # noqa: F401
except ImportError:
    # ReFrame imports the POSIX-only grp module, so its guide and API reference
    # pages cannot be built on Windows. Leave them out of builds there.
    exclude_patterns = [
        "reframe_test_suite.rst",
        "developer_reference/reframe_tests.tests.*",
    ]
    # index.rst and testing.rst link to the excluded page.
    suppress_warnings = ["toc.excluded", "ref.doc"]
else:
    exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["css/feature_guides.css"]

# The User Guide is served from more than one domain. Read the Docs passes the
# address of the canonical one to the build, and each page then names its copy
# there as the one for search engines to index. Unset in local builds.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")

# -- Options for LaTeX and PDF output ----------------------------------------

# XeLaTeX handles the Unicode symbols, names, and mathematical text used
# throughout the User Guide more reliably than pdfLaTeX.
latex_engine = "xelatex"
latex_documents = [
    ("index", "gprMax.tex", "gprMax User Guide", author, "manual"),
]
latex_elements = {
    "papersize": "a4paper",
}
latex_show_urls = "footnote"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

project = "AIUQ"
author = "Jacopo Grassi"
release = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # supporto Google/NumPy docstring
    "support_matrix",
]

exclude_patterns = ["_build"]

html_theme = "sphinx_rtd_theme"
html_title = "AIUQ · Weather & climate experiments"
html_short_title = "AIUQ"
html_static_path = ["_static"]
# Brand fonts (docs/brand/README.md); offline the system sans-serif takes over.
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Outfit:wght@600;700&family=Figtree:wght@400;600&family=DM+Mono:wght@400;500&display=swap",
    "aiuq.css",
]
html_logo = "../brand/logo/aiuq-mark-on-dark.svg"
html_favicon = "../brand/logo/aiuq-icon.svg"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 2,
    "style_nav_header_background": "#14213d",
    "logo_only": False,
}
html_show_sourcelink = False
html_show_sphinx = False

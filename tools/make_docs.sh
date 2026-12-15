#!/usr/bin/env bash
# Regenerate the HTML API documentation in doc/ with Doxygen:
#   doc/env/html/index.html     Python code (env/), from .doxy/Doxyfile_env
#   doc/unity/html/index.html   Unity C# scripts (Capstone/Assets/Scripts), from .doxy/Doxyfile_Unity
# doc/index.html links the two and is not generated.
# Needs doxygen (1.9 or later) and graphviz (dot) for the class diagrams:
#   Ubuntu: sudo apt install doxygen graphviz    macOS: brew install doxygen graphviz
# Usage (from anywhere): bash tools/make_docs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v doxygen > /dev/null || { echo "doxygen not found (sudo apt install doxygen graphviz)"; exit 1; }
rm -rf doc/env doc/unity
mkdir -p doc
doxygen .doxy/Doxyfile_env
doxygen .doxy/Doxyfile_Unity
echo "Docs written: doc/index.html, doc/env/html/index.html, doc/unity/html/index.html"

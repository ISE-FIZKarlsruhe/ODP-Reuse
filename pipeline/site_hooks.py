"""MkDocs hooks of the documentation site (mkdocs.yml: hooks).

Material's privacy plugin finds external links in a page's HTML with a regular
expression and prints every tag it finds again through an XML parser. It does
not skip inline scripts: in ontoink's inlined script, a JavaScript string such
as '<a href="https://github.com/.../v' + v + '" ...>' spans a line break, which
the printed tag turned into "&#10;". The script then stopped with a SyntaxError
and no graph was drawn on the patterns page.

on_post_page runs after ontoink has inlined its script (priority 0) and before
the privacy plugin (priority -50). Inside inline scripts it writes the "//" that
follows href= or src= as "\\/\\/": in a JavaScript or JSON string "\\/" is "/",
so the script does the same, and the privacy plugin's expression finds nothing.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from mkdocs.plugins import event_priority

# an inline script: no src attribute
INLINE_SCRIPT = re.compile(r"(<script(?![^>]*\bsrc=)[^>]*>)(.*?)(</script>)", re.S | re.I)
# href= or src=, a quote (escaped or not), an optional scheme, then "//"
EXTERNAL_URL = re.compile(r"""((?:href|src)=\\?['"]?(?:https?:)?)//""", re.I)


@event_priority(-40)
def on_post_page(output: str, page=None, config=None, **kwargs) -> str:
    def protect(m: re.Match) -> str:
        return m.group(1) + EXTERNAL_URL.sub(r"\1\\/\\/", m.group(2)) + m.group(3)
    return INLINE_SCRIPT.sub(protect, output)


def check(page: Path) -> list[str]:
    """The inline scripts of a built page that do not parse (node --check);
    data blocks such as type="application/json" are not scripts."""
    problems = []
    html = Path(page).read_text(encoding="utf-8")
    for i, m in enumerate(INLINE_SCRIPT.finditer(html)):
        kind = re.search(r"\btype=[\"']?([^\"'\s>]+)", m.group(1))
        if kind and kind.group(1).lower() not in ("text/javascript", "module"):
            continue
        fd, path = tempfile.mkstemp(suffix=".js")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(m.group(2))
            r = subprocess.run(["node", "--check", path], capture_output=True, text=True)
        finally:
            os.unlink(path)
        if r.returncode:
            lines = [line.strip() for line in r.stderr.splitlines() if line.strip()]
            why = next((line for line in lines if "Error" in line), "does not parse")
            problems.append(f"inline script {i}: {why}")
    return problems


if __name__ == "__main__":
    # python pipeline/site_hooks.py check site/patterns/index.html [more pages]
    if len(sys.argv) < 3 or sys.argv[1] != "check":
        sys.exit("usage: site_hooks.py check <built page> ...")
    found = [f"{page}: {p}" for page in sys.argv[2:] for p in check(Path(page))]
    for line in found:
        print(f"::error::{line}")
    sys.exit(1 if found else 0)

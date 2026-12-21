"""The site's MkDocs hooks: inline scripts survive Material's privacy plugin."""
import re
from pathlib import Path

import site_hooks

REPO = Path(__file__).resolve().parents[2]
# Material 9.8.3, plugins/privacy/plugin.py (_parse_html): every match is parsed as XML
# and printed again, inline scripts included; a JavaScript string holding an external
# <a href="https://..."> across a line break lost the break to "&#10;"
PRIVACY = re.compile(r"<(?:(?:a|link|image)[^>]+href|(?:script|img)[^>]+src)=['\"]?(?:https?:)?//[^>]+>",
                     re.I | re.M)

PAGE = """<p><a href="https://example.org/doc">a real link</a></p>
<script src="https://cdn.example/lib.js"></script>
<script>
  function tag(v) {
    return '<a class="ov-version" href="https://github.com/o/r/releases/tag/v' + v +
      '" target="_blank" rel="noopener">OntoInk ' + v + '</a>';
  }
  var doi = "<a href=\\"https://doi.org/" + d + "\\">doi</a>", img = '<img src="//cdn.example/x.png">';
</script>
<script type="application/json">{"url": "<a href='https://e.example/p'>p</a>"}</script>
"""


def scripts(html):
    return re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)


def test_inline_scripts_hold_no_link_for_the_privacy_plugin():
    out = site_hooks.on_post_page(PAGE, page=None, config=None)
    assert all(not PRIVACY.search(s) for s in scripts(out))
    assert 'href="https:\\/\\/github.com/o/r/releases/tag/v\' + v +\n' in out    # same JS, line break kept
    assert '<a href="https://example.org/doc">' in out                            # the page's own links stay
    assert '<script src="https://cdn.example/lib.js"></script>' in out           # and its script tags


def test_the_hook_runs_after_ontoink_and_before_the_privacy_plugin():
    import yaml
    assert getattr(site_hooks.on_post_page, "mkdocs_priority", None) == -40    # ontoink 0, privacy -50
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert "pipeline/site_hooks.py" in cfg.get("hooks", [])


def test_the_check_names_an_inline_script_that_does_not_parse(tmp_path):
    import shutil
    import pytest
    if not shutil.which("node"):
        pytest.skip("node not found")
    good = tmp_path / "good.html"
    good.write_text('<script>var a = 1 && 2;</script><script type="application/json">{"x": 1}</script>',
                    encoding="utf-8")
    broken = tmp_path / "broken.html"
    broken.write_text("<script>var s = '<a href=\"x' + v +&#10;  '\">';</script>", encoding="utf-8")
    assert site_hooks.check(good) == []
    problems = site_hooks.check(broken)
    assert len(problems) == 1 and problems[0].startswith("inline script 0")


def test_the_pages_workflow_checks_the_inline_scripts_after_the_build():
    wf = (REPO / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert wf.index("mkdocs build --strict") < wf.index("site_hooks.py check site/patterns/index.html")

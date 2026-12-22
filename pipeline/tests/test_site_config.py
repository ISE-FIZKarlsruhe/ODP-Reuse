"""The site's configuration and its Pages workflow."""
import ast
import re
import sys
from pathlib import Path

import pytest
import yaml

import publish_harvest

REPO = Path(__file__).resolve().parents[2]
MK = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
WF = (REPO / ".github/workflows/pages.yml").read_text(encoding="utf-8")


class MkDocsLoader(yaml.SafeLoader):
    """yaml.SafeLoader that reads a tag it does not know (!relative, !!python/name,
    !!python/object/apply) as None, and !ENV as MkDocs does when no variable is set.
    YAML's own tags and merge keys keep SafeLoader's constructors: a constructor for
    the exact tag comes before any multi-constructor."""


def env_default(loader, node):
    """!ENV [VAR, ..., default] as MkDocs reads it when no VAR is set: the last item, read
    in full. A scalar !ENV VAR, or a list that holds only a name, has no default: None."""
    if isinstance(node, yaml.SequenceNode) and len(node.value) > 1:
        return loader.construct_object(node.value[-1], deep=True)
    return None


MkDocsLoader.add_multi_constructor("", lambda loader, suffix, node: None)
MkDocsLoader.add_constructor("!ENV", env_default)


def mkdocs_config(text=MK):
    return yaml.load(text, Loader=MkDocsLoader)


def instant_navigation_on(text):
    """Whether a mkdocs.yml text turns Material's navigation.instant on. Read as YAML,
    so neither a trailing comment nor a flow list hides it."""
    features = (mkdocs_config(text).get("theme") or {}).get("features") or []
    return "navigation.instant" in features


def guard_step():
    """The Pages workflow's navigation.instant guard step."""
    return next(s for s in yaml.safe_load(WF)["jobs"]["build"]["steps"]
                if s.get("name") == "Graphs need full page loads")


def guard_fires(text, tmp_path):
    """Whether the Pages workflow's guard step stops the build on this mkdocs.yml text."""
    import subprocess
    step = guard_step()
    assert step.get("shell") == "python", "the guard reads mkdocs.yml line by line, not as YAML"
    (tmp_path / "mkdocs.yml").write_text(text, encoding="utf-8")
    run = subprocess.run([sys.executable, "-I", "-c", step["run"]], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode in (0, 1) and not run.stderr, run.stderr
    return run.returncode == 1 and "::error::navigation.instant is on" in run.stdout


def test_instant_navigation_is_off_while_ontoink_is_on():
    # ontoink mounts graphs on DOMContentLoaded only, so a graph on a page
    # reached by an in-site click was never drawn (ontoboard made the same call)
    assert re.search(r"^\s*-\s*ontoink\b", MK, re.M)
    assert not instant_navigation_on(MK)


# tags that MkDocs reads and YAML's safe loader does not: !ENV, !relative and Python's
# (Material's docs set toc's slugify with !!python/object/apply)
TAGGED = """\
site_url: !ENV [SITE_URL, 'https://example.org/']
theme:
  name: material
  features:
    - navigation.tabs
markdown_extensions:
  - toc:
      slugify: !!python/object/apply:pymdownx.slugs.slugify
        kwds:
          case: lower
  - pymdownx.snippets:
      base_path: !relative $config_dir
"""


@pytest.mark.parametrize("text, on", [
    ("theme:\n  features:\n    - navigation.instant\n", True),
    ("theme:\n  features:\n    - navigation.instant  # graphs need full page loads\n", True),
    ("theme:\n  features: [navigation.tabs, navigation.instant]\n", True),
    ("theme:\n  features:\n    - 'navigation.instant'\n", True),
    ("theme:\n  features:\n    - navigation.tabs\n    # - navigation.instant\n", False),
    (MK, False),
    (MK.replace("    - navigation.top\n", "    - navigation.top\n    - navigation.instant   # on again\n"), True),
    (TAGGED, False),
    (TAGGED.replace("    - navigation.tabs\n", "    - navigation.tabs\n    - navigation.instant\n"), True),
    ("extra:\n  base: &base\n    features: [navigation.instant]\ntheme:\n  <<: *base\n  name: material\n", True),
    ("theme:\n  features: !!seq\n    - !!str navigation.instant\n", True),
    ("theme:\n  features: !ENV [FEATURES, [navigation.instant]]\n", True),
    ("theme:\n  features:\n    - navigation.tabs\n    - !ENV [INSTANT, navigation.instant]\n", True),
    ("theme:\n  features: !ENV [FEATURES, [navigation.tabs]]\n", False),
    ("theme:\n  features: !ENV FEATURES\n", False),
    ("theme:\n  features: !ENV [navigation.instant]\n", False),         # a variable's name, no default
], ids=["plain", "trailing-comment", "flow-list", "quoted", "commented-out", "mkdocs.yml", "mkdocs.yml-on",
        "mkdocs-tags", "mkdocs-tags-on", "merge-key", "standard-tags",
        "env-default", "env-item", "env-default-off", "env-scalar", "env-no-default"])
def test_the_instant_navigation_checks_read_the_features_as_yaml(text, on, tmp_path):
    # a line regex missed a trailing comment and a flow list; the test and the
    # workflow's guard read theme.features as YAML. A tag that only MkDocs knows
    # must not stop them, and YAML's own tags and merge keys still count, as does
    # the default of !ENV [VAR, ..., default], which MkDocs uses when no VAR is set.
    assert instant_navigation_on(text) is on
    assert guard_fires(text, tmp_path) is on


def test_fonts_and_scripts_are_served_from_the_site():
    assert re.search(r"^\s*-\s*privacy\b", MK, re.M)


def test_the_pages_workflow_pins_guards_and_watches_the_new_inputs():
    assert not re.search(r"^\s*release:", WF, re.M)       # never fired: workflow-token releases
    assert "pip install -r pipeline/requirements-site.txt" in WF
    assert "navigation.instant" in WF                     # the guard step
    for p in ("scholar/input/*.csv", "pipeline/out/dates/**", "pipeline/site_*.py",
              "pipeline/requirements-site.txt", "pipeline/publish_harvest.py",
              "pipeline/zenodo_publish.py"):
        assert f"'{p}'" in WF, p


def test_graphs_are_built_without_reasoning():
    # OWL-RL inferences in DUL's graph took 23 s and are not part of the release
    assert WF.count("ONTOINK_REASONER: none") >= 2        # generate and build steps


def test_site_requirements_are_pinned():
    pins = publish_harvest.read_pins(REPO / "pipeline/requirements-site.txt")
    assert pins["mkdocs-material"] == "9.8.3" and pins["rdflib"] == "7.6.0"
    assert pins["ontoink"] == "0.9.0"                      # deref switch, destroy(), members


def test_every_site_requirement_is_pinned():
    # a new release could change the site between two builds of one commit. requests
    # came only through mkdocs-material, yet site_graphs.py downloads corpus.zip with it
    lines = (REPO / "pipeline/requirements-site.txt").read_text(encoding="utf-8").splitlines()
    reqs = [r for r in (ln.split("#", 1)[0].strip() for ln in lines) if r]
    assert reqs and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[^\]]*\])?==\d+(\.\d+)*", r) for r in reqs), reqs
    assert "requests" in publish_harvest.read_pins(REPO / "pipeline/requirements-site.txt")


# what the site's own Python imports directly, by the name pip installs it under
SITE_IMPORTS = {"requests": "requests",     # site_graphs.py downloads corpus.zip with it
                "yaml": "pyyaml",           # the workflow's navigation.instant guard
                "mkdocs": "mkdocs",         # pipeline/site_hooks.py
                "rdflib": "rdflib", "ontoink": "ontoink"}
# the pipeline's part of the site: the files pages.yml runs (the hook included) and the pipeline modules
# they use; publish_harvest.py's release-only imports (build_release, hash_corpus) are left out
SITE_CODE = ("gen_site.py", "site_*.py", "publish_harvest.py", "zenodo_publish.py", "odpqual/*.py", "odpstats/*.py")


def imported_modules(source):
    """The top-level modules a Python source imports (relative imports left out)."""
    tops = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            tops.add(node.module.split(".")[0])
    return tops


def test_what_the_site_imports_directly_is_pinned():
    # a package that comes only through another one's requirements moves with that
    # one's releases: PyYAML and mkdocs came only through mkdocs-material and ontoink
    pipeline = REPO / "pipeline"
    sources = [f.read_text(encoding="utf-8") for pat in SITE_CODE for f in pipeline.glob(pat)]
    own = {f.stem for f in pipeline.glob("*.py")} | {"odpqual", "odpstats"}
    found = set().union(*map(imported_modules, sources + [guard_step()["run"]]))
    found -= set(sys.stdlib_module_names) | own
    assert found == set(SITE_IMPORTS), found ^ set(SITE_IMPORTS)
    pins = publish_harvest.read_pins(REPO / "pipeline/requirements-site.txt")
    assert [d for d in SITE_IMPORTS.values() if d not in pins] == []


def pip_installs(workflow):
    """The arguments of every pip install in a workflow's run steps, continued lines joined."""
    wf = yaml.safe_load((REPO / ".github/workflows" / workflow).read_text(encoding="utf-8"))
    runs = "\n".join(s.get("run", "") for job in wf["jobs"].values() for s in job.get("steps", []))
    return [args.split() for args in re.findall(r"pip install (.*)", runs.replace("\\\n", " "))]


REQUESTS = re.compile(r"requests(?![\w.-])")     # the name itself: not requests-toolbelt or requests_oauthlib


def test_only_requests_itself_counts_as_requests():
    # requests-toolbelt or requests_oauthlib on the same pip line is another package
    args = ["requests==2.34.2", "requests[socks]==2.34.2", "requests-toolbelt==1.0.0", "requests_oauthlib==2.0.0"]
    assert [a for a in args if REQUESTS.match(a)] == ["requests==2.34.2", "requests[socks]==2.34.2"]


@pytest.mark.parametrize("workflow", ["release.yml", "publish-release.yml"])
def test_the_release_workflows_install_the_requests_the_site_pins(workflow):
    # both name requests on their pip line; without a pin they install its newest
    # release, since requirements.txt asks only for >=2.31.0
    pinned = publish_harvest.read_pins(REPO / "pipeline/requirements-site.txt")["requests"]
    named = [a for args in pip_installs(workflow) for a in args if REQUESTS.match(a)]
    assert named == [f"requests=={pinned}"], named


def test_the_d3_script_is_pinned():
    # d3@7 follows every new 7.x release; the privacy plugin downloads it at build time
    d3 = [u for u in mkdocs_config()["extra_javascript"] if "/d3@" in u]
    assert len(d3) == 1 and re.search(r"/d3@\d+\.\d+\.\d+/", d3[0]), d3


def test_the_workflow_builds_graphs_before_the_pages():
    assert WF.index("site_graphs.py build") < WF.index("gen_site.py --release")
    assert "site_graphs.py md5 --release release-iri >> \"$GITHUB_OUTPUT\"" in WF
    assert "key: corpus-zip-${{ steps.corpus.outputs.md5 }}" in WF
    for p in ("pipeline/odpqual/**", "pipeline/odpstats/**"):
        assert f"'{p}'" in WF, p


def test_the_built_graphs_are_not_committed():
    import shutil
    import subprocess

    import site_graphs
    if not shutil.which("git"):
        import pytest
        pytest.skip("git not found")
    staged = f"docs/{site_graphs.STAGING}/graphs/hosts/github/x.json"     # a build's output until it succeeds
    for f in ("docs/graphs/hosts/github/x.json", "docs/graphs/patterns/DUL.json", "docs/data/viewer.json", staged):
        assert subprocess.run(["git", "check-ignore", "-q", f], cwd=REPO).returncode == 0, f


def test_ontoink_sends_nothing_to_other_sites_and_the_viewer_is_loaded():
    import yaml
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    plugin = next(p["ontoink"] for p in cfg["plugins"] if isinstance(p, dict) and "ontoink" in p)
    assert (plugin["deref"], plugin["browser_reasoning"]) == ("false", "false")
    assert "javascripts/viewer.js" in cfg["extra_javascript"]


GRAPH_FREEZE = re.compile(r"pip freeze \| grep -iE '([^']+)' > (\S+)")


def graph_freeze():
    """(pattern, file): the Pages workflow's one pip freeze keeps the lines that match the
    pattern (grep -iE: case is ignored) in the file that the graphs' cache key hashes."""
    runs = "\n".join(s.get("run", "") for s in yaml.safe_load(WF)["jobs"]["build"]["steps"])
    found = GRAPH_FREEZE.findall(runs)
    assert runs.count("pip freeze") == len(found) == 1, (
        "the graphs' key must hash pip freeze through a filter: the whole freeze changes with "
        "every release of certifi, babel and the like, and each change rebuilt every graph")
    return found[0]


GRAPH_TTL = """@prefix ex: <http://example.org/o#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:A a owl:Class ; rdfs:label "A"@en . ex:B a owl:Class ; rdfs:subClassOf ex:A .
ex:p a owl:ObjectProperty ; rdfs:domain ex:A ; rdfs:range ex:B .
"""
# draws GRAPH_TTL as the Pages workflow's build draws a graph, after importing what build()
# imports, and prints the installed distributions this loaded (not those of the interpreter's
# start-up), named as pip freeze names them
DRAW = """\
import importlib.metadata as md, json, sys
from pathlib import Path
before = set(sys.modules)
sys.path.insert(0, sys.argv[1])
import odpqual.entities, odpstats.rq_stats, publish_harvest, site_graphs, site_rdf, site_stats
graph = site_graphs.graph_json(sys.stdin.read(), Path(sys.argv[2]))
names = md.packages_distributions()
loaded = {d for m in set(sys.modules) - before for d in names.get(m.split(".")[0], [])}
print(json.dumps({"nodes": len(graph["nodes"]),
                  "loaded": sorted(f"{d}=={md.version(d)}" for d in loaded),
                  "installed": sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions())}))
"""


def test_the_graphs_key_holds_what_a_graph_build_loads(tmp_path):
    # a release of certifi or babel changed the key and rebuilt every graph (about 20
    # minutes, and corpus.zip from Zenodo): the key holds the installed versions of what a
    # graph build loads, and only those. A real draw shows what that is, so a new
    # dependency of ontoink or rdflib fails here instead of leaving stale graphs. The
    # download is left out: corpus.zip is checked by md5 and size.
    pytest.importorskip("ontoink")
    import json
    import subprocess
    pattern, _ = graph_freeze()
    run = subprocess.run([sys.executable, "-I", "-B", "-c", DRAW, str(REPO / "pipeline"), str(tmp_path)],
                         input=GRAPH_TTL, capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    drawn = json.loads(run.stdout.splitlines()[-1])
    assert drawn["nodes"] and any(d.lower().startswith("ontoink==") for d in drawn["loaded"]), drawn["loaded"]
    kept = {d for d in drawn["installed"] if re.search(pattern, d, re.I)}      # as grep reads a line
    assert sorted(set(drawn["loaded"]) - kept) == [], "loaded by a graph build, missing from the key"
    assert sorted(kept - set(drawn["loaded"])) == [], "in the key, not loaded by a graph build"


def test_the_graphs_are_rebuilt_only_when_what_they_come_from_changes():
    # building all graphs takes ~20 minutes: a docs-only push reuses them, and asks
    # nothing of Zenodo (the md5 step, the zip's cache and the build run on a miss only).
    # ontoink leaves its own dependencies unpinned, so the key also holds the exact Python
    # and the installed versions of what a graph build loads: the install comes before the look-up.
    wf = yaml.safe_load(WF)                                   # the workflow stays valid YAML
    steps = wf["jobs"]["build"]["steps"]

    def at(found, what):
        hits = [i for i, s in enumerate(steps) if found(s)]
        assert len(hits) == 1, f"{what}: steps {hits}"
        return hits[0]

    graphs = at(lambda s: s.get("id") == "graphs", "the graphs' cache")
    key = steps[graphs]["with"]["key"]
    assert key.startswith("graphs-") and "steps.corpus.outputs.md5" not in key
    for f in ("pipeline/site_graphs.py", "pipeline/site_rdf.py", "pipeline/site_stats.py", "pipeline/odpqual/**",
              "pipeline/odpstats/**", "pipeline/publish_harvest.py", "pipeline/requirements-site.txt",
              "docs/patterns/*.ttl", "release-iri/MANIFEST.csv", "release-iri/provenance.csv",
              "release-iri/archive.json", "release-iri/views/**", "release-iri/evidence/**"):
        assert f"'{f}'" in key, f
    python = at(lambda s: s.get("uses", "").startswith("actions/setup-python@"), "setup-python")
    py = steps[python].get("id")
    assert py and f"steps.{py}.outputs.python-version" in key, f"no exact Python version in {key}"
    install = at(lambda s: "pip install -r pipeline/requirements-site.txt" in s.get("run", ""), "the install")
    freeze = at(lambda s: "pip freeze" in s.get("run", ""), "pip freeze")
    env = graph_freeze()[1]
    assert not env.startswith(("/", "~", "$")), env                # hashFiles reads only the workspace
    assert f"hashFiles('{env}')" in key, f"no hash of the installed versions in {key}"
    assert ((install, steps[install]["run"].index("pip install -r"))
            < (freeze, steps[freeze]["run"].index("pip freeze")) < (graphs, 0))
    guard = at(lambda s: s.get("name") == "Graphs need full page loads", "the navigation.instant guard")
    corpus = at(lambda s: s.get("id") == "corpus", "the md5 step")
    zip_cache = at(lambda s: str((s.get("with") or {}).get("key", "")).startswith("corpus-zip-"), "the zip's cache")
    build = at(lambda s: "site_graphs.py build" in s.get("run", ""), "the graphs' build")
    pages = at(lambda s: "gen_site.py --release" in s.get("run", ""), "gen_site")
    site = at(lambda s: "mkdocs build --strict" in s.get("run", ""), "mkdocs")
    scripts = at(lambda s: s.get("name") == "Inline scripts parse", "the inline scripts' check")
    upload = at(lambda s: s.get("uses", "").startswith("actions/upload-pages-artifact@"), "the upload")
    assert python < install < guard < graphs < corpus < zip_cache < build < pages < site < scripts < upload
    assert wf["jobs"]["deploy"]["needs"] == "build"
    miss = "steps.graphs.outputs.cache-hit != 'true'"
    for i in (corpus, zip_cache, build):
        assert steps[i].get("if") == miss, steps[i]


def test_deep_links_survive_scrolling():
    # Material's navigation.tracking rewrites the hash with the heading in view after
    # every scroll, which replaced #ontology=... within a second
    import yaml
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert "navigation.tracking" not in cfg["theme"]["features"]

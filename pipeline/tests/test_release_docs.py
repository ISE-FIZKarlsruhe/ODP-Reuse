"""The release documentation states what v2.0.0 is and how to check it.

write_release_readme.py writes release-iri/README.md and zenodo.json, and
build_release.write_view writes the README of every view; both are published
with each version, so a stale sentence in a template is published again every
quarter. These tests pin what went stale up to v1.4.0: use-case numbers of
v1.2.0 written into the template, a reproduce recipe whose commands no longer
accept their options, a G2 stated as a namespace test, and a licence sentence
that says the third-party files are not redistributed.
"""
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import build_release
import write_release_readme as wrr

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "release-iri"
TABLES = ["MANIFEST.csv", "README.md", "dataset_statistics.csv", "gate_summary.csv"]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("release")
    for f in TABLES:
        shutil.copy(RELEASE / f, out / f)
    wrr.main(["--release", str(out), "--keep-hashed-note"])
    return ((out / "README.md").read_text(encoding="utf-8"),
            json.loads((out / "zenodo.json").read_text(encoding="utf-8")))


def folded(text: str) -> str:
    return " ".join(text.split())


def test_no_use_case_result_is_written_into_the_template(generated):
    readme, zenodo = generated
    for stale in ("0.805", "0.729", "0.874", "0.453", "0.321", "83 wins"):
        assert stale not in readme and stale not in zenodo["description"], stale
    assert "use-cases/odp-recommendation/" in readme
    assert "use-cases/odp-extraction/" in readme


def test_g2_is_stated_as_the_gate_applies_it(generated):
    text = folded(generated[0])
    assert "pattern-library namespace" not in text
    assert "declares a pattern's ontology IRI" in text


def test_the_layout_names_every_published_file(generated):
    readme = generated[0]
    for entry in ("history.csv", "archive.json", "additions/", "changes/", "evidence/",
                  "provenance.csv", "THIRD_PARTY.md"):
        assert entry in readme, entry
    assert "relative to the dataset directory" not in readme
    assert "`n_label_entities`" in readme


def test_the_licence_says_the_corpus_is_third_party(generated):
    readme, zenodo = generated
    assert "not redistributed here" not in readme
    assert "own upstream licence" in folded(readme)
    assert "provenance.csv gives the source and licence" in folded(zenodo["description"])


ISSUES = "https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues"


def test_the_twin_and_removal_requests_are_stated(generated):
    """The authors' licence decision: CC BY-ND files are in corpus/ but not in the
    twin, the twin's SA/GPL copies are adaptations under their own licences, and a
    rights holder can ask for a file to be removed."""
    readme, zenodo = (folded(t) for t in (generated[0], generated[1]["description"]))
    for text in (readme, zenodo):
        assert ISSUES in text
        assert "CC BY-ND" in text and "licence_exclusions.csv" in text
        assert "adaptations under" in text
    assert "The same holds for their IRI-hashed copies" not in readme


def shell_blocks(text: str) -> list[str]:
    """The bodies of the fenced code blocks that are not Python."""
    blocks, body, lang = [], None, ""
    for line in text.splitlines():
        if line.startswith("```"):
            if body is None:
                body, lang = [], line[3:].strip()
            else:
                if lang != "python":
                    blocks.append("\n".join(body) + "\n")
                body = None
        elif body is not None:
            body.append(line)
    return blocks


def code_commands(text: str) -> list[list[str]]:
    """Every `python <script>.py ...` command in the fenced shell blocks."""
    cmds = []
    for block in shell_blocks(text):
        block = re.sub(r"\s*[\\`]\n\s*", " ", block)          # line continuations
        for line in block.splitlines():
            line = line.split(" #", 1)[0].strip()
            if line.startswith("python") and ".py" in line:
                toks = shlex.split(line.replace("<", "_").replace(">", "_"))
                toks = [t for t in toks[1:] if t != "-I"]
                cmds.append(toks)
    return cmds


def check_options(cmds: list[list[str]], cwd: Path) -> list[str]:
    bad = []
    for toks in cmds:
        script = cwd / toks[0]
        if not script.is_file():
            bad.append(f"{toks[0]}: no such script")
            continue
        sub = [toks[1]] if len(toks) > 1 and re.fullmatch(r"[a-z][a-z-]*", toks[1]) else []
        help_ = subprocess.run([sys.executable, str(script), *sub, "--help"], cwd=cwd,
                               capture_output=True, text=True, timeout=300).stdout
        for opt in (t.split("=", 1)[0] for t in toks[1:] if t.startswith("--")):
            if opt not in help_:
                bad.append(f"{' '.join(toks[:1] + sub)}: {opt} is not an option")
    return bad


def test_every_reproduce_command_runs_with_these_options(generated):
    cmds = code_commands(generated[0])
    assert any(c[0] == "pipeline/verify_reproduction.py" for c in cmds)
    assert check_options(cmds, ROOT) == []


@pytest.fixture(params=["reuse", "complete"])
def view_readme(request, tmp_path):
    build_release.write_view(tmp_path, "github", request.param, [], [], eol="\n")
    return (tmp_path / "README.md").read_text(encoding="utf-8")


def test_a_view_readme_claims_no_paper_number_and_names_real_commands(view_readme):
    text = folded(view_readme)
    assert "reported in the paper" not in text
    assert "--out ../release" not in text
    assert check_options(code_commands(view_readme), ROOT) == []
    assert "`../../validate_release.py`" in text

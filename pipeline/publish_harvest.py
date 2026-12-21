#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
publish_harvest.py -- turn a merged harvest into a new, fully recorded version.

publish-release.yml runs this unattended after every harvest that added
something, so it carries the checks a reviewer would have made:

  check         the update only ADDS: every released MANIFEST row, view pair,
                view ontology and audit record is still there, byte for byte,
                and every new MANIFEST row is one merge_harvest.py reported
  version       the next minor version, from CITATION.cff
  latest        the newest Zenodo version of the concept
  fetch         download that version's corpus.zip and corpus-hashed.zip,
                check their MD5 against Zenodo, unpack them
  environment   record Python, libexpat, rdflib, pyparsing and html5rdf, and
                refuse an environment the release is not built in (decision
                D1: libexpat 2.11.0 or later or not three numbers, html5rdf
                importable, rdflib or pyparsing other than
                pipeline/requirements-reproduce.txt pins); a Python other than
                3.11.18 is a warning
  add-files     copy the added ontologies into the unpacked corpus; refuses if
                any is already there or does not match its recorded hash
  exclusions    the added files whose recorded licence (provenance.csv,
                license_spdx) or own licence statement (license_in_file) allows
                no adaptations (decision D5), for hash_corpus.py --exclude;
                refuses if the licence of an added file is not known, and names
                the files whose licence provenance.csv could not determine.
                --added may be a release's MANIFEST.csv: the server lists
                v2.0.0's exclusions that way
  merge-hashed  merge the twin of the added files into corpus-hashed/: their
                files, the rows of format_map.csv, hash_failures.csv,
                licence_exclusions.csv and dropped_statements.csv in the twin's
                order, and a README.md for the merged tree; refuses twins built
                in different environments or holding the same file
  zip           re-pack a tree with the archive's layout (<prefix>/<portion>/...)
  record        write the version down: CITATION.cff, CHANGELOG.md,
                release-iri/history.csv, release-iri/archive.json,
                release-iri/additions/v<version>.csv and the release notes

history.csv holds one row per version (counts per view, what the version
added, its DOI); the site's changelog page draws the dataset's evolution from
it. archive.json names the Zenodo record and git tag of the newest version;
reproduce.yml checks that pair. Every file written here ends its lines with LF.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from odpqual.gate import main_ontology_file, sha256  # noqa: E402

VIEWS = ("github-reuse", "github-complete", "noOBO-reuse", "noOBO-complete",
         "OBO-reuse", "OBO-complete")
HISTORY_COLUMNS = (["version", "date", "tag", "zenodo_record", "doi", "discovered", "kept"]
                   + [f"{v}_{m}" for v in VIEWS for m in ("ontologies", "pairs")]
                   + ["added_ontologies", "added_kept", "added_pairs", "harvest_run", "summary"])
ZENODO = "https://zenodo.org"
ARCHIVE_FILES = ("corpus.zip", "corpus-hashed.zip")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def append_summary(path: Path, text: str) -> None:
    """Append ``text`` to a job summary ($GITHUB_STEP_SUMMARY), LF line ends
    like every file this module writes."""
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def num(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


# -------------------------------------------------------------------- check

def _table_rows(path: Path) -> Counter:
    return Counter(tuple(sorted(r.items())) for r in read_csv(path)) if path.is_file() else Counter()


def check_additive(old: Path, new: Path, added: set[tuple[str, str]]) -> list[str]:
    """Problems that make the update more than an addition; [] if none."""
    problems: list[str] = []
    o = {(r["dataset"], r["ontology_id"]): r for r in read_csv(old / "MANIFEST.csv")}
    n = {(r["dataset"], r["ontology_id"]): r for r in read_csv(new / "MANIFEST.csv")}
    for k, r in o.items():
        if k not in n:
            problems.append(f"MANIFEST.csv: release row {k[0]}/{k[1]} is missing")
        elif n[k] != r:
            diff = sorted(c for c in r if r[c] != n[k].get(c))
            problems.append(f"MANIFEST.csv: release row {k[0]}/{k[1]} changed ({', '.join(diff)})")
    for k in sorted(set(n) - set(o) - added):
        problems.append(f"MANIFEST.csv: {k[0]}/{k[1]} is new but the merge did not report it")
    for k in sorted(added - set(n)):
        problems.append(f"MANIFEST.csv: the merge reported {k[0]}/{k[1]} but it is absent")
    lower: dict[tuple[str, str], str] = {}
    for ds, oid in sorted(n, key=lambda k: (k not in o, k)):   # released ids first
        first = lower.setdefault((ds, oid.lower()), oid)
        if first != oid:
            problems.append(f"MANIFEST.csv: {ds}/{oid} differs only in letter case from "
                            f"{ds}/{first}; Windows and macOS cannot unpack both directories")

    # The row tables must keep every released row. statistics.csv and
    # top_patterns.csv are summaries recomputed from them and change by design.
    tables = sorted(p.relative_to(old) for p in list(old.glob("views/*/pairs.csv"))
                    + list(old.glob("views/*/ontologies.csv"))
                    + list(old.glob("audit/removed_*.csv")))
    for rel in tables:
        before, after = _table_rows(old / rel), _table_rows(new / rel)
        lost = before - after
        if lost:
            example = dict(next(iter(lost))).get("ontology_id", "?")
            problems.append(f"{rel.as_posix()}: {sum(lost.values())} release row(s) missing or "
                            f"changed (e.g. {example})")
        if rel.parts[0] == "views" and rel.name in ("pairs.csv", "ontologies.csv"):
            ds = rel.parts[1].split("-")[0]
            extra = {dict(t).get("ontology_id") or "" for t in after - before}
            stray = sorted(e for e in extra if (ds, e) not in added)
            if stray:
                problems.append(f"{rel.as_posix()}: rows for {stray[0]} and {len(stray) - 1} other "
                                "ontologies the merge did not add")
    return problems


# ------------------------------------------------------------------ version

def next_minor(version: str) -> str:
    major, minor, _patch = (int(x) for x in version.lstrip("v").split("."))
    return f"{major}.{minor + 1}.0"


def citation_version(text: str) -> str:
    m = re.search(r"^version:\s*['\"]?([0-9.]+)", text, re.M)
    if not m:
        raise ValueError("CITATION.cff has no version")
    return m.group(1)


def set_citation(text: str, version: str, date: str) -> str:
    text = re.sub(r"^version:.*$", f"version: {version}", text, count=1, flags=re.M)
    return re.sub(r"^date-released:.*$", f"date-released: '{date}'", text, count=1, flags=re.M)


# ------------------------------------------------------- history, changelog

def from_where(origin: str, date: str) -> str:
    """Where a version's additions came from: the harvest of its date, unless the run
    that merged them names another origin (origin.txt beside added.csv, or --origin),
    as for v2.1.0's Paper & Repository ontologies, which were found by reading papers."""
    return f"from {origin}" if origin else f"from the harvest of {date}"


def history_row(release: Path, *, version: str, date: str, tag: str, record: str, doi: str,
                previous: dict, added: list[dict], harvest_run: str, summary: str = "",
                origin: str = "") -> dict:
    rows = read_csv(release / "MANIFEST.csv")
    stats = {r["dataset"]: r for r in read_csv(release / "dataset_statistics.csv")}
    row = {"version": version, "date": date, "tag": tag, "zenodo_record": record, "doi": doi,
           "discovered": len(rows), "kept": sum(1 for r in rows if not r["drop_reason"])}
    for v in VIEWS:
        s = stats.get(v, {})
        row[f"{v}_ontologies"] = num(s.get("n_ontologies"))
        row[f"{v}_pairs"] = num(s.get("n_pairs"))
    kept = sum(1 for r in added if not r.get("drop_reason"))
    pairs = sum(row[f"{v}_pairs"] - num(previous[f"{v}_pairs"]) for v in VIEWS
                if v.endswith("-reuse") and previous.get(f"{v}_pairs"))
    row.update({"added_ontologies": len(added), "added_kept": kept, "added_pairs": pairs,
                "harvest_run": harvest_run,
                "summary": summary or (f"+{_n(kept, 'gate-passing ontology', 'gate-passing ontologies')}, "
                                       f"+{_n(pairs, 'pair', 'pairs')} {from_where(origin, date)}")})
    return row


UNRELEASED = "## Unreleased"


def split_unreleased(text: str) -> tuple[str, str]:
    """CHANGELOG text without its "## Unreleased" section, and that section's body.

    The section holds what changed on main by hand since the last version -- a
    correction to released rows, say -- and becomes part of the next version.
    """
    lines = text.split("\n")
    i = next((n for n, line in enumerate(lines) if line.strip() == UNRELEASED), None)
    if i is None:
        return text, ""
    j = next((n for n in range(i + 1, len(lines)) if lines[n].startswith("## ")), len(lines))
    return "\n".join(lines[:i] + lines[j:]), "\n".join(lines[i + 1:j]).strip()


def unreleased_note(changelog: Path | None) -> str:
    if changelog is None or not changelog.is_file():
        return ""
    return split_unreleased(changelog.read_text(encoding="utf-8"))[1]


def released_changes(tag_manifest: Path, manifest: Path) -> list[tuple[tuple[str, str], list[str]]]:
    """Released rows that differ from the previous version's MANIFEST.csv, with the columns."""
    now = {(r["dataset"], r["ontology_id"]): r for r in read_csv(manifest)}
    out = []
    for r in read_csv(tag_manifest):
        k = (r["dataset"], r["ontology_id"])
        if k not in now:
            out.append((k, ["(row removed)"]))
        elif now[k] != r:
            out.append((k, sorted(c for c in r if r[c] != now[k].get(c))))
    return out


def changelog_entry(row: dict, previous: dict, also: str = "", origin: str = "") -> str:
    v, date = row["version"], row["date"]
    added, kept, pairs = (num(row["added_ontologies"]), num(row["added_kept"]),
                          num(row["added_pairs"]))
    L = [f"## v{v} — {date}", "",
         f"**+{_n(kept, 'ontology', 'ontologies')} · "
         f"+{_n(pairs, 'ontology–pattern pair', 'ontology–pattern pairs')}** in the quality-gated "
         f"views, {from_where(origin, date)}"
         + (f" ([workflow run]({row['harvest_run']}))" if row.get("harvest_run") else "") + ". "
         f"{_n(added, 'ontology was', 'ontologies were')} added to the corpus; {kept:,} "
         f"{'passes' if kept == 1 else 'pass'} the quality gate and the other {added - kept:,} "
         f"{'is' if added - kept == 1 else 'are'} kept with the rule that excluded "
         f"{'it' if added - kept == 1 else 'them'}.", "",
         "No ontology, file or verdict of an earlier version was removed or changed.", "",
         "| view | ontologies | pairs |", "|---|---:|---:|"]
    for view in VIEWS:
        a, b = num(previous.get(f"{view}_ontologies")), num(row.get(f"{view}_ontologies"))
        c, d = num(previous.get(f"{view}_pairs")), num(row.get(f"{view}_pairs"))
        if previous.get(f"{view}_ontologies") and (a, c) != (b, d):
            L.append(f"| `{view}` | {a} → {b} ({b - a:+d}) | {c} → {d} ({d - c:+d}) |")
    if also:
        L += ["", "**Also in this version:**", "", also]
    L += ["", f"Zenodo: [{row['doi']}](https://doi.org/{row['doi']}) · added ontologies: "
              f"`release-iri/additions/v{v}.csv`", ""]
    return "\n".join(L)


def prepend_changelog(path: Path, entry: str) -> None:
    """Put ``entry`` above the older versions; the Unreleased section is now in it."""
    text = path.read_text(encoding="utf-8") if path.is_file() else "# Changelog\n"
    text = split_unreleased(text)[0]
    i = text.find("\n## ")
    text = (text[:i + 1] + entry + "\n" + text[i + 1:]) if i >= 0 else text.rstrip("\n") + "\n\n" + entry
    path.write_text(text, encoding="utf-8", newline="\n")


def _n(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


def release_notes(row: dict, also: str = "", origin: str = "") -> str:
    """Plain-text version notes, for Zenodo and the commit and tag messages."""
    v, kept = row["version"], num(row["added_kept"])
    text = (f"Version {v} adds {_n(num(row['added_ontologies']), 'ontology', 'ontologies')} "
            f"to the corpus {from_where(origin, row['date'])} ({row['harvest_run']}); "
            f"{kept:,} {'passes' if kept == 1 else 'pass'} the quality gate, adding "
            f"{_n(num(row['added_pairs']), 'ontology-pattern pair', 'ontology-pattern pairs')} "
            "to the views. No ontology, file or verdict of an earlier version was removed or "
            f"changed. The added ontologies are listed in release-iri/additions/v{v}.csv.")
    return text + (f"\n\nAlso in this version: {also}" if also else "")


# -------------------------------------------------------------- environment
#
# Decision D1 (14 Dec 2026): every gate, audit and twin step runs with a
# libexpat before 2.11.0. From 2.11.0 on, libexpat reads RDF/XML names (XML 1.0
# Fifth Edition) that earlier versions reject, so a file the release records as
# G1 (NHK) would parse. With html5rdf importable, rdflib rewrites rdf:HTML
# literals and the twin's bytes differ. The workflows pin python-version
# PINNED_PYTHON, whose builds bundle libexpat 2.9.0, and run `environment`
# before they gate or hash. A libexpat version that is not three numbers cannot
# be compared with EXPAT_LIMIT and is refused too; another Python is only a
# warning (the twin's README records it, and merge-hashed compares it).

EXPAT_LIMIT = (2, 11, 0)
PINNED_PYTHON = "3.11.18"


def build_environment() -> dict:
    """The versions the twin's README records (hash_corpus.build_environment):
    python, rdflib, pyparsing, libexpat (without "expat_") and html5rdf ("" when
    it cannot be imported)."""
    import hash_corpus
    return hash_corpus.build_environment()


def read_pins(path: Path) -> dict[str, str]:
    """The ``name==version`` lines of a requirements file, by lower-case name."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, version = line.split("#", 1)[0].partition("==")
        if sep:
            pins[name.strip().lower()] = version.strip()
    return pins


def _expat_numbers(version: str) -> tuple[int, int, int] | None:
    """libexpat's version as three numbers (2.9.0 -> (2, 9, 0)); None for
    anything else, which the guard cannot compare with EXPAT_LIMIT."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version or "")
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def _installed(name: str) -> str | None:
    import importlib.metadata
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_problems(env: dict, pins: dict | None = None) -> list[str]:
    """Why ``env`` (build_environment()) is not the environment the release is
    built in; [] if it is. ``pins`` (read_pins) must be the installed versions."""
    problems = []
    expat = _expat_numbers(env["libexpat"])
    if expat is None:
        problems.append(
            f"libexpat {env['libexpat']!r} (pyexpat.EXPAT_VERSION without 'expat_') is not a "
            "version of three numbers, so it cannot be checked against 2.11.0 (decision D1). "
            f"Use python-version '{PINNED_PYTHON}', which bundles libexpat 2.9.0.")
    elif expat >= EXPAT_LIMIT:
        problems.append(
            f"libexpat {env['libexpat']} is 2.11.0 or later: it reads RDF/XML names (XML 1.0 "
            "Fifth Edition) that earlier versions reject, so a file the release records as G1 "
            f"would parse (decision D1). Use python-version '{PINNED_PYTHON}', which bundles "
            "libexpat 2.9.0.")
    if env.get("html5rdf"):
        problems.append(
            f"html5rdf {env['html5rdf']} can be imported: rdflib then rewrites rdf:HTML literals, "
            "so the twin would not be the release's. Install pipeline/requirements-reproduce.txt "
            "without it.")
    for name, want in (pins or {}).items():
        got = env[name] if name in env else _installed(name)
        if got != want:
            problems.append(f"{name} {got or 'absent'} is installed, but the release pins {want} "
                            "(pipeline/requirements-reproduce.txt)")
    return problems


def environment_warnings(env: dict) -> list[str]:
    """What a person should know about ``env`` that does not stop the job: a
    Python other than PINNED_PYTHON (libexpat, which decides the gate, is
    checked on its own)."""
    if env["python"] == PINNED_PYTHON:
        return []
    return [f"Python {env['python']} is not {PINNED_PYTHON}, the version the workflows pin: "
            "the twin's README records it, and merge-hashed merges only twins that record "
            "the same one"]


def environment_report(env: dict, problems: list[str], warnings: list[str] | None = None) -> str:
    """The job summary's record of the environment (Markdown)."""
    h5 = f"{env['html5rdf']} (importable)" if env.get("html5rdf") else "not importable"
    L = ["### Build environment", "",
         f"- Python {env['python']}",
         f"- libexpat {env['libexpat']} (`pyexpat.EXPAT_VERSION`; the release needs one "
         "before 2.11.0, decision D1)",
         f"- rdflib {env['rdflib']}",
         f"- pyparsing {env['pyparsing']}",
         f"- html5rdf: {h5}", ""]
    if warnings:
        L += ["**Warning:**", ""] + [f"- {w}" for w in warnings] + [""]
    if problems:
        L += ["**This is not the release's environment; nothing is gated or hashed:**", ""]
        L += [f"- {p}" for p in problems] + [""]
    return "\n".join(L)


def cmd_environment(a) -> int:
    env = build_environment()
    problems = environment_problems(env, read_pins(a.pins) if a.pins else None)
    warnings = environment_warnings(env)
    text = environment_report(env, problems, warnings)
    print(text)
    if a.summary:
        append_summary(a.summary, text + "\n")
    for w in warnings:
        print(f"::warning::{w}")
    for p in problems:
        print(f"::error::{p}")
    return 1 if problems else 0


# ------------------------------------------------------- licence exclusions
#
# Hashing adapts a file, so a file whose licence allows no adaptations stays out
# of the twin (hash_corpus.py --exclude; licence_exclusions.csv lists it). An
# addition's licence is known at publish time from the provenance.csv the
# harvest built. Decision D5 (14 Dec 2026, a conservative rule): a file is left
# out when its recorded licence (license_spdx: its repository's, or else the one
# the file states) OR its own licence statement (license_in_file) allows no
# adaptations. licence_exclusions.csv then gives the recorded licence with
# NO_ADAPTATIONS, or, when only the file's own statement allows none, that
# statement as recorded with NO_ADAPTATIONS_IN_FILE. On v2.0.0 that is 15 files:
# the 13 CC BY-ND 3.0 files, and fair-workflows_openpredict_plex_tbox_0.1.1 and
# 0.1.2, which state CC BY-NC-ND 3.0 in a repository under CC BY 4.0. An
# addition whose licence is not known stops the publication. One case the rule
# cannot decide: a licence build_provenance.py could not determine (license_spdx
# NOASSERTION: a statement it could not identify, a repository that is gone, a
# Paper and Repository file that states none; THIRD_PARTY.md) and no statement
# in the file that allows no adaptations. Such a file is hashed, as v2.0.0
# hashes such files, and named in the job summary for a person to look at.

# a licence without the right to adapt: an SPDX id (CC-BY-ND-3.0,
# CC-BY-NC-ND-4.0), a Creative Commons URL (by-nd, by-nc-nd, by-nd-nc) or name
RX_NO_ADAPTATIONS = re.compile(r"by[-_ ](?:nc[-_ ])?nd(?![a-z])|no[-_ ]?deriv", re.I)
NO_ADAPTATIONS = "the licence allows no adaptations, and hashing adapts the file"
NO_ADAPTATIONS_IN_FILE = ("the file's own licence statement allows no adaptations, and hashing "
                          "adapts the file")
EXCLUSION_COLUMNS = ["path", "licence", "reason"]          # hash_corpus.py --exclude
UNDETERMINED = "NOASSERTION"     # build_provenance.py: a licence it could not determine


def no_adaptations(licence: str) -> bool:
    """Whether ``licence`` (an SPDX id, a URL or a name) allows no adaptations."""
    return bool(RX_NO_ADAPTATIONS.search(licence or ""))


def twin_order(path: str) -> tuple[str, ...]:
    """The twin's order of files (hash_corpus.rdf_files): a path's components
    compared as strings, POSIX's order on every OS."""
    return tuple(path.split("/"))


def _with_files(added: list[dict]) -> list[dict]:
    """The added rows with a file to hash, in the twin's order (an added row
    without a file has nothing to hash)."""
    return sorted((r for r in added if r.get("content_sha256")),
                  key=lambda r: twin_order(r["path"]))


def licence_exclusions(added: list[dict], provenance: list[dict]) -> tuple[list[dict], list[str]]:
    """The added files that stay out of the twin for their licence (decision
    D5: the recorded licence, license_spdx, or the file's own statement,
    license_in_file, allows no adaptations), as rows for hash_corpus.py
    --exclude in the twin's order, and the added files whose licence
    provenance.csv does not give."""
    lic = {(r["dataset"], r["ontology_id"]): r for r in provenance}
    rows, problems = [], []
    for r in _with_files(added):
        where = f"{r['dataset']}/{r['ontology_id']}"
        p = lic.get((r["dataset"], r["ontology_id"]))
        spdx = (p or {}).get("license_spdx") or ""
        stated = (p or {}).get("license_in_file") or ""
        if p is None:
            problems.append(f"{where}: provenance.csv has no row for it")
        elif not spdx:
            problems.append(f"{where}: provenance.csv gives it no licence")
        elif p.get("license_source") == "github_repository_not_fetched":
            problems.append(f"{where}: the harvest could not ask the GitHub API for the licence "
                            f"of its repository {p.get('repository') or ''} "
                            "(license_source github_repository_not_fetched)")
        elif no_adaptations(spdx):
            rows.append({"path": r["path"], "licence": spdx, "reason": NO_ADAPTATIONS})
        elif no_adaptations(stated):
            rows.append({"path": r["path"], "licence": stated, "reason": NO_ADAPTATIONS_IN_FILE})
    return rows, problems


def undetermined_licences(added: list[dict], provenance: list[dict]) -> list[dict]:
    """The added files the rule hashes although provenance.csv could not
    determine their licence (license_spdx NOASSERTION), in the twin's order,
    with license_source and license_in_file: hashed, as v2.0.0 hashes such
    files, and named for a person to look at. (Asked once licence_exclusions
    found every licence known.)"""
    lic = {(r["dataset"], r["ontology_id"]): r for r in provenance}
    out = []
    for r in _with_files(added):
        p = lic.get((r["dataset"], r["ontology_id"])) or {}
        stated = p.get("license_in_file") or ""
        if p.get("license_spdx") == UNDETERMINED and not no_adaptations(stated):
            out.append({"path": r["path"], "license_source": p.get("license_source") or "",
                        "license_in_file": stated.strip()})
    return out


def cmd_exclusions(a) -> int:
    added, provenance = read_csv(a.added), read_csv(a.provenance)
    rows, problems = licence_exclusions(added, provenance)
    for x in problems:
        print(f"::error::{x}")
    if problems:
        print(f"::error::the licence of {len(problems)} added file(s) is not known, so hashing "
              "could adapt a file whose licence allows no adaptations; nothing is published. "
              "Re-run the harvest's build job: build_provenance.py asks the GitHub API again "
              "about every repository its licence cache lacks.")
        return 1
    write_csv(a.out, rows, EXCLUSION_COLUMNS)
    n = sum(1 for r in added if r.get("content_sha256"))
    text = (f"{len(rows)} of {n} file(s) left out of the twin for their licence (decision D5: "
            "the recorded licence or the file's own statement allows no adaptations)"
            + "".join(f"\n- `{r['path']}`: {r['licence']}"
                      + (", the file's own statement" if r["reason"] == NO_ADAPTATIONS_IN_FILE
                         else "") for r in rows))
    unread = undetermined_licences(added, provenance)
    if unread:
        print(f"::warning::{len(unread)} file(s) are hashed although provenance.csv could not "
              f"determine their licence (license_spdx {UNDETERMINED}), so the rule cannot tell "
              "whether it allows adaptations; they are listed in this output and in the job "
              "summary. Look at them before the next version.")
        text += (f"\n\n{len(unread)} file(s) are hashed although provenance.csv could not "
                 f"determine their licence (license_spdx {UNDETERMINED}), as v2.0.0 hashes such "
                 "files; look at them before the next version (license_source, and the file's "
                 "own statement if any):"
                 + "".join(f"\n- `{u['path']}`: {u['license_source']}"
                           + (f", the file states {u['license_in_file']}"
                              if u["license_in_file"] else "") for u in unread))
    print(text)
    if a.summary:
        append_summary(a.summary, text + "\n\n")
    return 0


# ------------------------------------------------------------------- corpus

def add_files(additions: Path, corpus: Path, rows: list[dict]) -> list[str]:
    """Copy the added ontologies into the corpus; nothing is copied on a problem."""
    problems = []
    for r in rows:
        ds, oid = r["dataset"], r["ontology_id"]
        src, dst = additions / ds / oid, corpus / ds / oid
        if not src.is_dir():
            problems.append(f"{ds}/{oid}: missing from the additions")
            continue
        if dst.exists():
            problems.append(f"{ds}/{oid}: already in the archived corpus")
            continue
        main = main_ontology_file(src)
        got = sha256(main) if main is not None else ""
        if got != (r.get("content_sha256") or ""):
            problems.append(f"{ds}/{oid}: file hash {got[:12] or 'none'} does not match the "
                            f"recorded {r.get('content_sha256', '')[:12]}")
    if not problems:
        for r in rows:
            shutil.copytree(additions / r["dataset"] / r["ontology_id"],
                            corpus / r["dataset"] / r["ontology_id"])
    return problems


# The twin's side tables (hash_corpus.py writes them at the twin's top level,
# LF, files named relative to the corpus with forward slashes), each with the
# column that names a plain file; their rows follow the twin's order, the
# statements left out (CONTRACT of 14 Dec 2026) then by reason.
SIDE_TABLES = {"format_map.csv": "file_plain", "hash_failures.csv": "file",
               "licence_exclusions.csv": "path", "dropped_statements.csv": "file"}
SIDE_FILES = (*SIDE_TABLES, "README.md")
# every column that names a file; a twin written on Windows by other code used
# backslashes there (the archived format_map.csv up to v1.4.0), and the merged
# tables use forward slashes on every OS
PATH_COLUMNS = {"format_map.csv": ("file_hashed", "file_plain"), "hash_failures.csv": ("file",),
                "licence_exclusions.csv": ("path",), "dropped_statements.csv": ("file",)}
RX_BUILT = re.compile(
    r"This tree was built with Python (?P<python>\S+), rdflib (?P<rdflib>\S+), "
    r"pyparsing (?P<pyparsing>.+?) and libexpat (?P<libexpat>\S+) \(`pyexpat\.EXPAT_VERSION`\), "
    r"(?:without html5rdf|with html5rdf (?P<html5rdf>.+?) installed)\.")


class TwinMergeError(Exception):
    """The twin of the additions cannot be merged into the archived twin."""


def readme_environment(text: str) -> dict | None:
    """The environment a twin's README.md records (hash_corpus.readme): python,
    rdflib, pyparsing, libexpat and html5rdf ("" without it); None if it records
    none, as the twins up to v1.4.0 do."""
    m = RX_BUILT.search(" ".join(text.split()))
    return {k: v or "" for k, v in m.groupdict().items()} if m else None


def environment_text(env: dict) -> str:
    h5 = f"html5rdf {env['html5rdf']}" if env.get("html5rdf") else "without html5rdf"
    return (f"Python {env['python']}, rdflib {env['rdflib']}, pyparsing {env['pyparsing']}, "
            f"libexpat {env['libexpat']}, {h5}")


def _table(path: Path) -> tuple[list[str], list[list[str]]]:
    """A side table's header and rows ([] and [] if absent), each field as
    written, except that the columns naming a file (PATH_COLUMNS) get forward
    slashes."""
    if not path.is_file():
        return [], []
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return [], []
    header, body = rows[0], rows[1:]
    named = [header.index(c) for c in PATH_COLUMNS.get(path.name, ()) if c in header]
    for r in body:
        for i in named:
            if i < len(r):
                r[i] = r[i].replace("\\", "/")
    return header, body


def _twin_environment(root: Path, which: str, problems: list[str]) -> dict | None:
    readme = root / "README.md"
    env = readme_environment(readme.read_text(encoding="utf-8")) if readme.is_file() else None
    if env is None:
        problems.append(f"{which}'s README.md records no build environment (Python, rdflib, "
                        "pyparsing, libexpat): it was built before v2.0.0 or by other code, and "
                        "the merged twin's README could not say what it was built with")
    return env


def merge_hashed(new: Path, hashed: Path) -> dict:
    """Merge a hash_corpus.py twin of the added files (``new``) into the archived
    twin (``hashed``), so that ``hashed`` becomes the twin of the merged corpus:
    its files and those of ``new``; each side table with the rows of both in the
    twin's order; and a README (hash_corpus.readme) whose counts describe the
    merged tree. Both twins must record the same build environment, and no file
    may be in both. Nothing is written when anything is wrong (TwinMergeError).
    Returns the numbers of files and rows added.

    Files are walked, tested and copied through build_release.longpath, as
    hash_corpus.py walks the corpus: on Windows without LongPathsEnabled,
    pathlib's is_file() and exists() are False for a path of 260 characters or
    more, and corpus-hashed/<source>/<id>/<id>.nt gets that long."""
    import hash_corpus
    from build_release import longpath

    new_root, root = Path(longpath(new)), Path(longpath(hashed))
    problems: list[str] = []
    env = _twin_environment(root, "the archived twin", problems)
    env_new = _twin_environment(new_root, "the additions' twin", problems)
    if env and env_new and env != env_new:
        problems.append(f"the archived twin was built with {environment_text(env)}, the "
                        f"additions' twin with {environment_text(env_new)}: a twin built in two "
                        "environments is not the one its README describes (decision D1). Hash "
                        "the additions in the archived twin's environment")
    files = []
    for src in sorted((p for p in new_root.rglob("*") if p.is_file()),
                      key=lambda p: p.relative_to(new_root).parts):
        rel = src.relative_to(new_root)
        if len(rel.parts) > 1:
            files.append(rel)
        elif rel.name not in SIDE_FILES:
            problems.append(f"{rel.name}: not a file of a twin's top level")
    clash = [r.as_posix() for r in files if (root / r).exists()]
    if clash:
        problems.append(f"{len(clash)} file(s) of the additions' twin are in the archived twin "
                        f"already: {', '.join(clash[:5])}")
    tables = {}
    for name, col in SIDE_TABLES.items():
        (h_old, old_rows), (h_new, new_rows) = _table(root / name), _table(new_root / name)
        if h_old and h_new and h_old != h_new:
            problems.append(f"{name}: the archived twin's columns are {','.join(h_old)}, the "
                            f"additions' {','.join(h_new)}")
            continue
        tables[name] = (h_old or h_new, old_rows, new_rows)

    def listed(i: int) -> set[str]:      # the plain files a twin accounts for
        out = set()
        for name in ("format_map.csv", "licence_exclusions.csv"):
            header, *rows = tables.get(name, ([], [], []))
            if header:
                c = header.index(SIDE_TABLES[name])
                out |= {r[c] for r in rows[i]}
        return out
    both = sorted(listed(0) & listed(1), key=twin_order)
    if both:
        problems.append(f"{len(both)} plain file(s) are accounted for by both twins: "
                        f"{', '.join(both[:5])}")
    if problems:
        raise TwinMergeError("; ".join(problems))

    for rel in files:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(new_root / rel, dst)
    merged = {}
    for name, (header, old_rows, new_rows) in tables.items():
        if not header:
            continue
        c = header.index(SIDE_TABLES[name])
        why = header.index("reason") if name == "dropped_statements.csv" else None
        rows = sorted(old_rows + new_rows,
                      key=lambda r: (twin_order(r[c]), r[why] if why is not None else ""))
        merged[name] = [dict(zip(header, r)) for r in rows]
        if rows or name == "format_map.csv":
            with (root / name).open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(header)
                w.writerows(rows)

    nts = {p.relative_to(root).as_posix(): p for p in root.rglob("*.nt")
           if p.is_file() and len(p.relative_to(root).parts) > 1}
    n_statements = n_odp = 0
    for p in nts.values():
        n, mentions = hash_corpus.scan_nt(p)
        n_statements += n
        n_odp += mentions
    fmap = merged.get("format_map.csv", [])
    dropped: dict[str, tuple[int, int]] = {}
    for r in merged.get("dropped_statements.csv", []):
        n, f = dropped.get(r["reason"], (0, 0))
        dropped[r["reason"]] = (n + int(r["statements"]), f + 1)
    name = hashed.name
    text = hash_corpus.readme(
        name, name.removesuffix("-hashed") or name, n_hashed=len(nts), n_files=len(fmap),
        n_statements=n_statements, n_failed=len(merged.get("hash_failures.csv", [])),
        excluded=merged.get("licence_exclusions.csv", []), dropped=dropped, n_odp=n_odp,
        largest=max((int(r["bytes_plain"]) for r in fmap if r["file_hashed"] in nts), default=0),
        env=env)
    (root / "README.md").write_text(text, encoding="utf-8", newline="\n")
    return {"files": len(files),
            **{name: len(tables[name][2]) for name in SIDE_TABLES if name in tables}}


def zip_tree(root: Path, prefix: str, out: Path) -> None:
    """Pack ``root`` as ``prefix/...``: each directory entry, then its files,
    then its subdirectories, all sorted -- the layout of the archived zips.
    Walked through build_release.longpath, as merge_hashed walks: on Windows a
    plain walk passes over files whose path is 260 characters or more."""
    from build_release import longpath
    root = Path(longpath(root))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def walk(d: Path, arc: str) -> None:
            zf.write(d, arc + "/")
            kids = sorted(d.iterdir(), key=lambda p: p.name)
            for f in (k for k in kids if k.is_file()):
                zf.write(f, f"{arc}/{f.name}")
            for sub in (k for k in kids if k.is_dir()):
                walk(sub, f"{arc}/{sub.name}")
        walk(root, prefix)


RETRY_WAITS = (10, 30)       # seconds before the second and the third try


def record_files(record: str, get=None, headers: dict | None = None,
                 sleep=None) -> dict[str, dict]:
    """The files of a published Zenodo record: key -> size (bytes), md5 (hex,
    "" when absent) and download url, from ``/api/records/<record>``. A read
    only; Zenodo may block an unnamed client, so the request names this one
    unless ``headers`` says otherwise.

    A connection error, a timeout, 429 and 5xx are retried twice (10 s, then
    30 s) before they raise: every Pages build reads the record, and a blip at
    Zenodo should not leave the site on the previous release. Any other error
    answer (a missing record, a refused client) raises at once."""
    import time

    import requests
    from zenodo_publish import HEADERS, ok
    get = get or requests.get
    sleep = sleep or time.sleep
    url = f"{ZENODO}/api/records/{record}"
    last = len(RETRY_WAITS)
    for attempt in range(last + 1):
        try:
            r = get(url, headers=headers or HEADERS, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == last:
                raise
            sleep(RETRY_WAITS[attempt])
            continue
        if (r.status_code == 429 or r.status_code >= 500) and attempt < last:
            sleep(RETRY_WAITS[attempt])
            continue
        meta = ok(r)            # raises on any other error answer, and on the last 429/5xx
        break
    out = {}
    for f in meta.json().get("files", []):
        checksum = f.get("checksum") or ""
        out[f["key"]] = {"size": int(f.get("size") or 0),
                         "md5": checksum.split(":", 1)[1] if checksum.startswith("md5:") else "",
                         "url": (f.get("links") or {}).get("self", "")}
    return out


def download_checked(url: str, dest: Path, md5: str, get, headers: dict,
                     size: int | None = None) -> None:
    """Stream ``url`` into ``dest``, checking its md5 (and its size when given).

    The bytes go to ``<dest>.part`` first and become ``dest`` only once they
    match: a wrong or cut-off download raises (ValueError for a mismatch) and
    leaves neither file behind."""
    from zenodo_publish import ok
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    digest, n = hashlib.md5(), 0
    try:
        with get(url, stream=True, headers=headers, timeout=600) as r:
            ok(r)
            with part.open("wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
                    digest.update(chunk)
                    n += len(chunk)
        if digest.hexdigest() != md5:
            raise ValueError(f"{dest.name}: md5 {digest.hexdigest()} != Zenodo's {md5}")
        if size is not None and n != size:
            raise ValueError(f"{dest.name}: size {n} != Zenodo's {size}")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)


def fetch(record: str, out: Path, get=None) -> dict[str, Path]:
    """Download the record's archive files, check their MD5, unpack them."""
    import requests
    from zenodo_publish import HEADERS, ok     # Zenodo may block an unnamed client
    get = get or requests.get
    meta = ok(get(f"{ZENODO}/api/records/{record}", headers=HEADERS, timeout=60))
    files = {f["key"]: f for f in meta.json()["files"]}
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for key in ARCHIVE_FILES:
        if key not in files:
            raise FileNotFoundError(f"record {record} has no {key}")
        dest = out / key
        want = files[key]["checksum"].split(":", 1)[1]
        download_checked(files[key]["links"]["self"], dest, want, get, HEADERS)
        with zipfile.ZipFile(dest) as zf:
            zf.extractall(out)
        got[key] = dest
        print(f"[OK] {key} md5 {want} verified and unpacked")
    return got


# -------------------------------------------------------------------- main

def origin_of(a) -> str:
    """--origin, else the first line of origin.txt beside the added list (written by the
    run that merged a non-harvest addition, e.g. add-paper-repository.yml), else ""."""
    if a.origin.strip():
        return a.origin.strip()
    p = Path(a.added).parent / "origin.txt"
    if p.is_file():
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        return lines[0].strip() if lines else ""
    return ""


def cmd_notes(a) -> None:
    """The version notes, before the Zenodo draft (and so the DOI) exists."""
    history = read_csv(a.release / "history.csv")
    origin = origin_of(a)
    row = history_row(a.release, version=a.version, date=a.date, tag=f"v{a.version}",
                      record="", doi="", previous=history[-1] if history else {},
                      added=read_csv(a.added), harvest_run=a.harvest_run, origin=origin)
    notes = release_notes(row, unreleased_note(a.changelog), origin=origin)
    a.out.write_text(notes + "\n", encoding="utf-8", newline="\n")
    print(notes)


def cmd_corrections(a) -> int:
    """Released rows changed since the previous version must be stated in CHANGELOG.md."""
    changes = released_changes(a.tag_manifest, a.manifest)
    for (ds, oid), cols in changes:
        print(f"changed since the previous version: {ds}/{oid} ({', '.join(cols)})")
    if changes and not unreleased_note(a.changelog):
        print(f"::error::{len(changes)} released rows differ from the previous version and "
              f"CHANGELOG.md has no '{UNRELEASED}' section saying what was corrected and why.")
        return 1
    return 0


def cmd_record(a) -> None:
    rel = a.release
    history = read_csv(rel / "history.csv")
    previous = history[-1] if history else {}
    draft = json.loads(a.draft.read_text(encoding="utf-8"))
    added = read_csv(a.added)
    origin = origin_of(a)
    row = history_row(rel, version=a.version, date=a.date, tag=f"v{a.version}",
                      record=str(draft["draft_id"]), doi=draft["doi"], previous=previous,
                      added=added, harvest_run=a.harvest_run, origin=origin)
    entry = changelog_entry(row, previous, unreleased_note(a.changelog), origin=origin)
    write_csv(rel / "history.csv", history + [row], HISTORY_COLUMNS)
    write_csv(rel / "additions" / f"v{a.version}.csv", added, list(added[0]) if added else [])
    archive = {"zenodo_record": str(draft["draft_id"]), "doi": draft["doi"],
               "release_tag": f"v{a.version}", "concept": str(draft.get("concept", ""))}
    (rel / "archive.json").write_text(json.dumps(archive, indent=1) + "\n", encoding="utf-8",
                                      newline="\n")
    a.citation.write_text(set_citation(a.citation.read_text(encoding="utf-8"), a.version, a.date),
                          encoding="utf-8", newline="\n")
    prepend_changelog(a.changelog, entry)
    a.notes_out.write_text(entry, encoding="utf-8", newline="\n")     # the GitHub Release body
    print(f"[OK] v{a.version} recorded: +{row['added_kept']} ontologies, +{row['added_pairs']} pairs")


ORIGIN_HELP = ("where the additions came from, e.g. 'the review of the WOP 2025 and 2026 proceedings'; default: origin.txt beside --added, else 'the harvest of <date>'")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--added", type=Path, required=True)
    p = sub.add_parser("version")
    p.add_argument("--citation", type=Path, required=True)
    p = sub.add_parser("latest")
    p.add_argument("--concept", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--record", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("add-files")
    p.add_argument("--additions", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--added", type=Path, required=True)
    p = sub.add_parser("merge-hashed")
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--into", type=Path, required=True)
    p = sub.add_parser("zip")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("notes")
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--added", type=Path, required=True)
    p.add_argument("--harvest-run", default="")
    p.add_argument("--origin", default="", help=ORIGIN_HELP)
    p.add_argument("--changelog", type=Path, help="its Unreleased section joins the notes")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("corrections")
    p.add_argument("--tag-manifest", type=Path, required=True,
                   help="MANIFEST.csv of the previous version")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--changelog", type=Path, required=True)
    p = sub.add_parser("record")
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--citation", type=Path, required=True)
    p.add_argument("--changelog", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--date", required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--added", type=Path, required=True)
    p.add_argument("--harvest-run", default="")
    p.add_argument("--origin", default="", help=ORIGIN_HELP)
    p.add_argument("--notes-out", type=Path, required=True)
    p = sub.add_parser("exclusions")
    p.add_argument("--added", type=Path, required=True,
                   help="the added rows (merge_harvest.py's added.csv), or a release's "
                        "MANIFEST.csv for every file of it; rows without content_sha256 "
                        "have no file and are skipped")
    p.add_argument("--provenance", type=Path, required=True,
                   help="the provenance.csv with the added rows (the harvest's release update)")
    p.add_argument("--out", type=Path, required=True, help="CSV for hash_corpus.py --exclude")
    p.add_argument("--summary", type=Path, help="append the list here ($GITHUB_STEP_SUMMARY)")
    p = sub.add_parser("environment")
    p.add_argument("--pins", type=Path,
                   help="requirements file whose name==version lines must be installed")
    p.add_argument("--summary", type=Path, help="append the record here ($GITHUB_STEP_SUMMARY)")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        added = {(r["dataset"], r["ontology_id"]) for r in read_csv(a.added)}
        problems = check_additive(a.old, a.new, added)
        for x in problems:
            print(f"::error::{x}")
        if problems:
            return 1
        print(f"[OK] the update only adds: {len(added)} ontologies, every release row unchanged")
    elif a.cmd == "version":
        print(next_minor(citation_version(a.citation.read_text(encoding="utf-8"))))
    elif a.cmd == "latest":
        import zenodo_publish
        print(zenodo_publish.latest_version_id(ZENODO, "", int(a.concept)))
    elif a.cmd == "fetch":
        fetch(a.record, a.out)
    elif a.cmd == "add-files":
        problems = add_files(a.additions, a.corpus, read_csv(a.added))
        for x in problems:
            print(f"::error::{x}")
        if problems:
            return 1
        print(f"[OK] added files copied into {a.corpus}")
    elif a.cmd == "merge-hashed":
        try:
            added = merge_hashed(a.new, a.into)
        except TwinMergeError as exc:
            print(f"::error::the twin of the additions was not merged: {exc}")
            return 1
        print(f"[OK] hashed additions merged into {a.into}: " + ", ".join(
            f"{n} {what}" for what, n in added.items()) + "; README.md regenerated")
    elif a.cmd == "zip":
        zip_tree(a.root, a.prefix, a.out)
        print(f"[OK] {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")
    elif a.cmd == "notes":
        cmd_notes(a)
    elif a.cmd == "corrections":
        return cmd_corrections(a)
    elif a.cmd == "record":
        cmd_record(a)
    elif a.cmd == "environment":
        return cmd_environment(a)
    elif a.cmd == "exclusions":
        return cmd_exclusions(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

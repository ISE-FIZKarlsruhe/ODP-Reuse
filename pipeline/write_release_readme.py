#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
write_release_readme.py -- generate the release's top-level README, Zenodo
metadata and validator, with the statistics table filled in from the actual
built datasets (so the documentation cannot drift from the data).

    python write_release_readme.py --release ../release-iri
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import textwrap
from collections import Counter
from pathlib import Path

VALIDATOR = '''#!/usr/bin/env python3
"""
validate_release.py -- check this release is internally consistent.

Run it after downloading; it needs only the Python standard library.

    python validate_release.py

Checks:
  1. every view's pairs.csv and ontologies.csv agree on the ontology set
  2. statistics.csv matches what pairs.csv actually contains
  3. every *-complete view is a subset of its *-reuse sibling
  4. every ontology_id in a view resolves to a directory under corpus/
  5. every pattern_file in a view resolves to a file under corpus/
  6. MANIFEST.csv accounts for every ontology, and its kept set matches the views
     (every kept ontology is in a view, every ontology of a view is kept)
  7. corpus-hashed/, if present, is a finished twin of the corpus: it holds
     format_map.csv and README.md, and no dropped_statements.journal or *.part
     file (left by a run that was killed or is still going); its README.md
     records the versions it was built with, as hash_corpus.py does from
     v2.0.0 on (a twin hashed by older code keeps the statements decisions D2
     and D4 leave out); every RDF file of corpus/ has its .nt, a row in
     hash_failures.csv, or a row in licence_exclusions.csv (left out under its
     licence), and no file has both its .nt and a row in hash_failures.csv;
     every file below corpus-hashed/'s top level has its source in corpus/,
     and every row of hash_failures.csv names an RDF file of corpus/; no file
     the gate parsed (MANIFEST.csv: a main file, or a pattern file of a folder
     past G1 that pattern_errors does not name) is among the failures, and
     every file it could not parse (the file of a G1_parse row, a pattern file
     named in pattern_errors) is among them or left out under its licence; the
     main file of every ontology whose recorded licence or own licence
     statement (provenance.csv: license_spdx, license_in_file) allows no
     adaptations is left out and listed in licence_exclusions.csv, and every
     row there names such a file, with the reason and the licence that leave
     it out (decision D5: the recorded licence when it allows no adaptations,
     else the file's own statement); every file listed there is in corpus/ and
     not in corpus-hashed/; and every row of dropped_statements.csv
     (statements the twin leaves out) names a file of corpus-hashed/ with
     forward slashes, once per reason, with the reason cpann or not_rdf and a
     positive count, the rows in the twin's order (by the components of the
     path, then by reason) and the file with LF line ends
  8. provenance.csv has exactly one row per MANIFEST.csv row, and every table
     in evidence/ names only released ontologies, with their released
     verdicts, and (pairs_evidence.csv) only the pairs the views release

Exits non-zero if any check fails.
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
VIEWS = HERE / "views"
RDF = (".owl", ".ttl", ".rdf", ".xml", ".nt", ".n3", ".trig", ".jsonld")
BS = chr(92)   # a backslash: write_release_readme.py writes this file from a string
errors, warnings = [], []


def read(p):
    if not p.is_file():
        return None
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def files_under(root):
    """The files below root, as relative forward-slash paths. On Windows the
    walk goes through the extended-length prefix: a plain walk silently skips
    paths over 260 characters, and a corpus-hashed/ path is longer than its
    corpus/ source by the directory's name."""
    base = root.resolve()
    if sys.platform == "win32" and not str(base).startswith(BS * 2):
        base = Path(BS * 2 + "?" + BS + str(base))
    return {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}


def hashed_name(plain):
    """hash_corpus.py's output name for a corpus file: the same path, .nt."""
    return PurePosixPath(plain).with_suffix(".nt").as_posix()


# why the twin leaves a statement out (dropped_statements.csv): it uses an IRI of
# the CPANN vocabulary, or RDF does not allow it (a literal subject, or a
# predicate that is not an IRI)
DROP_REASONS = ("cpann", "not_rdf")

# a licence without the right to adapt: an SPDX id (CC-BY-ND-3.0,
# CC-BY-NC-ND-4.0), a Creative Commons URL (by-nd, by-nc-nd, by-nd-nc) or name.
# A copy of pipeline/publish_harvest.py's RX_NO_ADAPTATIONS: this file needs
# only the standard library. Hashing adapts a file, so the twin leaves out the
# main file of an ontology whose recorded licence (provenance.csv,
# license_spdx) or own licence statement (license_in_file) is one (decision D5).
RX_NO_ADAPTATIONS = re.compile(r"by[-_ ](?:nc[-_ ])?nd(?![a-z])|no[-_ ]?deriv", re.I)
# The reasons licence_exclusions.csv gives (copies of publish_harvest.py's
# NO_ADAPTATIONS and NO_ADAPTATIONS_IN_FILE)
NO_ADAPTATIONS = "the licence allows no adaptations, and hashing adapts the file"
NO_ADAPTATIONS_IN_FILE = ("the file's own licence statement allows no adaptations, and hashing "
                          "adapts the file")


def no_adaptations(licence):
    """Whether ``licence`` (an SPDX id, a URL or a name) allows no adaptations."""
    return bool(RX_NO_ADAPTATIONS.search(licence or ""))


def no_adaptation_files(man, prov):
    """The main files (MANIFEST.csv path) of the ontologies whose recorded
    licence or own licence statement (provenance.csv) allows no adaptations,
    each with the licence and the reason its row of licence_exclusions.csv
    gives, as publish_harvest.py's licence_exclusions writes them and
    hash_corpus.py copies them (without the white space around): the recorded
    licence (license_spdx) and NO_ADAPTATIONS when it allows none, else the
    file's own statement (license_in_file) and NO_ADAPTATIONS_IN_FILE."""
    lic = {(r.get("dataset", ""), r.get("ontology_id", "")): r for r in prov}
    out = {}
    for r in man:
        p = lic.get((r.get("dataset", ""), r.get("ontology_id", ""))) or {}
        path = (r.get("path") or "").replace(BS, "/")
        spdx, stated = p.get("license_spdx") or "", p.get("license_in_file") or ""
        if path.count("/") < 2:
            continue
        if no_adaptations(spdx):
            out[path] = (spdx.strip(), NO_ADAPTATIONS)
        elif no_adaptations(stated):
            out[path] = (stated.strip(), NO_ADAPTATIONS_IN_FILE)
    return out


# The sentence of the twin's README.md in which hash_corpus.py records the
# versions it hashed with, which it writes from v2.0.0 on: the code that also
# leaves out every statement that uses an IRI of CPANN and every statement RDF
# does not allow (decisions D2 and D4). A twin whose README lacks it was hashed
# by older code and keeps them. A copy of publish_harvest.py's RX_BUILT, matched
# against the README's text with its white space joined, as there.
RX_BUILT = re.compile(
    r"This tree was built with Python (?P<python>\\S+), rdflib (?P<rdflib>\\S+), "
    r"pyparsing (?P<pyparsing>.+?) and libexpat (?P<libexpat>\\S+) \\(`pyexpat\\.EXPAT_VERSION`\\), "
    r"(?:without html5rdf|with html5rdf (?P<html5rdf>.+?) installed)\\.")


def pattern_error_files(r):
    """The pattern files a MANIFEST.csv row names in pattern_errors, as paths
    relative to corpus/: each error is "<file>: <message>", the errors are
    joined by " ; " and the column is cut at 1000 characters."""
    out = []
    for piece in (r.get("pattern_errors") or "").split(" ; "):
        name, sep, _message = piece.partition(": ")
        if sep and "/" not in name and BS not in name and name.lower().endswith(RDF):
            out.append(f"{r.get('dataset', '')}/{r.get('ontology_id', '')}/patterns/{name}")
    return out


def unparsed_by_gate(man):
    """The files the gate could not parse: the file of a G1_parse row (a
    NoOntologyFile or SizeLimitExceeded row names no parse failure) and every
    pattern file a row's pattern_errors names."""
    out = set()
    for r in man:
        path = (r.get("path") or "").replace(BS, "/")
        if ((r.get("drop_reason") or "").startswith("G1_parse")
                and r.get("parsed") not in ("NoOntologyFile", "SizeLimitExceeded")
                and path.count("/") >= 2):
            out.add(path)
        out.update(pattern_error_files(r))
    return out


def parsed_patterns(man, plain):
    """The pattern files the gate parsed: every RDF file of <dataset>/<id>/patterns/
    of a folder past G1 that the row's pattern_errors does not name. A row whose
    pattern_errors names fewer files than n_pattern_errors (the column is cut)
    is left out: which of its files the gate parsed is not known."""
    by_dir = {}
    for f in plain:
        parts = f.split("/")
        if len(parts) == 4 and parts[2] == "patterns":
            by_dir.setdefault((parts[0], parts[1]), set()).add(f)
    out = set()
    for r in man:
        if (r.get("drop_reason") or "").startswith("G1_parse"):
            continue
        named = pattern_error_files(r)
        n = r.get("n_pattern_errors") or "0"
        if n.isdigit() and len(named) < int(n):
            continue
        out |= by_dir.get((r.get("dataset", ""), r.get("ontology_id", "")), set()) - set(named)
    return out


def check_dropped(rows, have, raw):
    """dropped_statements.csv: one row per (file, reason), for a file of the
    twin, with a reason of DROP_REASONS and a positive count. hash_corpus.py
    writes it with LF line ends, the paths relative to corpus/ with forward
    slashes, and the rows in the twin's order: by the components of the path,
    compared as strings, then by reason. ``raw`` is the file's bytes."""
    seen, bad, top, prev, unordered = set(), [], [], None, False
    if bytes((13, 10)) in raw:
        top.append("CRLF line ends (the twin writes LF)")
    for r in rows:
        name = r.get("file") or ""
        f = name.replace(BS, "/")
        why, n = r.get("reason") or "", r.get("statements") or ""
        if BS in name:
            bad.append(f"{name}: a backslash in the path (the twin writes forward slashes)")
        # the first row out of the twin's order (a second row for the same
        # file and reason is reported below)
        key = (f.split("/"), why)
        if prev is not None and key < prev[0] and not unordered:
            unordered = True
            top.append(f"{f} ({why}) comes after {prev[1]}: the rows are not in the "
                       f"twin's order (by the components of the path, then by reason)")
        prev = (key, f"{f} ({why})")
        if not f or hashed_name(f) not in have:
            bad.append(f"{f or '(no file)'}: not in corpus-hashed/")
        if why not in DROP_REASONS:
            bad.append(f"{f}: reason {why or '(none)'} is not one of {', '.join(DROP_REASONS)}")
        if not (n.isdigit() and int(n) > 0):
            bad.append(f"{f}: {n or '(no count)'} statements")
        if (f, why) in seen:
            bad.append(f"{f}: a second row for {why}")
        seen.add((f, why))
    bad = top + bad
    if bad:
        errors.append(f"corpus-hashed/dropped_statements.csv: {len(bad)} problem(s): "
                      f"{'; '.join(bad[:5])}")
    return sum(int(r["statements"]) for r in rows if (r.get("statements") or "").isdigit())


def check_exclusions(rows, d5, plain, excluded, have):
    """Decision D5 against licence_exclusions.csv (``rows``), both ways: the
    main file of every ontology whose recorded licence or own licence
    statement allows no adaptations is left out and listed, and every row
    names such a file, with the reason and the licence that leave it out.
    ``d5`` maps each such file to that licence and reason
    (no_adaptation_files), ``excluded`` holds the files the rows name, ``plain``
    the RDF files of corpus/ and ``have`` the files of the twin."""
    kept_in = sorted(f for f in d5.keys() & plain if f not in excluded or hashed_name(f) in have)
    if kept_in:
        errors.append(f"corpus-hashed/: {len(kept_in)} main file(s) whose recorded licence or "
                      f"own licence statement (provenance.csv: license_spdx, license_in_file) "
                      f"allows no adaptations are not left out of the twin (hashed, or not "
                      f"listed in licence_exclusions.csv): {', '.join(kept_in[:5])}")
    other, why, which = [], [], []
    for r in rows:
        f = (r.get("path") or "").replace(BS, "/")
        if f not in plain:          # reported as a file not in corpus/
            continue
        licence, reason = r.get("licence") or "", r.get("reason") or ""
        if f not in d5:
            other.append(f)
        elif reason != d5[f][1]:
            why.append(f"{f} ({reason or 'no reason'})")
        elif licence != d5[f][0]:
            which.append(f"{f} ({licence or 'no licence'}, not {d5[f][0]})")
    if other:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(other)} file(s) listed that "
                      f"decision D5 does not leave out (it leaves out the main file of an "
                      f"ontology whose recorded licence or own licence statement, in "
                      f"provenance.csv, allows no adaptations): {', '.join(other[:5])}")
    if why:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(why)} row(s) give another "
                      f"reason than decision D5's ('{NO_ADAPTATIONS}' when the recorded licence, "
                      f"license_spdx, allows no adaptations, else '{NO_ADAPTATIONS_IN_FILE}'): "
                      f"{', '.join(why[:5])}")
    if which:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(which)} row(s) give another "
                      f"licence than the one that leaves the file out (provenance.csv: "
                      f"license_spdx for the first reason, license_in_file for the second): "
                      f"{', '.join(which[:5])}")


def check_hashed(hashed):
    plain = {f for f in files_under(CORPUS) if f.lower().endswith(RDF)}
    every = files_under(hashed)
    # format_map.csv, hash_failures.csv, licence_exclusions.csv,
    # dropped_statements.csv and README.md sit at the top level; every file
    # below it is a hashed file. Every run of hash_corpus.py writes
    # format_map.csv and README.md at its end; a run killed or still going
    # leaves the journal of its walk and the *.part files it writes before
    # moving them into place.
    for name in ("format_map.csv", "README.md"):
        if name not in every:
            errors.append(f"corpus-hashed/{name} is missing: every run of hash_corpus.py "
                          f"writes it at its end")
    if "dropped_statements.journal" in every:
        errors.append("corpus-hashed/dropped_statements.journal: the journal of a walk that "
                      "did not finish (hash_corpus.py deletes it when the twin is done)")
    readme = hashed / "README.md"
    if readme.is_file() and not RX_BUILT.search(
            " ".join(readme.read_text(encoding="utf-8", errors="replace").split())):
        errors.append("corpus-hashed/README.md does not record the versions the twin was built "
                      "with ('This tree was built with Python ..., rdflib ..., pyparsing ... and "
                      "libexpat ...'), which hash_corpus.py writes from v2.0.0 on: the twin was "
                      "hashed by older code, which keeps the statements decisions D2 and D4 "
                      "leave out (those that use an IRI of CPANN, and those RDF does not allow)")
    unfinished = sorted(f for f in every if f.endswith(".part"))
    if unfinished:
        errors.append(f"corpus-hashed/: {len(unfinished)} unfinished file(s) (*.part) of a run "
                      f"of hash_corpus.py that was killed or is still going: "
                      f"{', '.join(unfinished[:5])}")
    have = {f for f in every if "/" in f and not f.endswith(".part")}
    fails = read(hashed / "hash_failures.csv") or []
    # relative to the corpus; with backslashes up to v1.4.0
    failed = {r["file"].replace(BS, "/") for r in fails}
    # files left out on purpose: their licence forbids the modified copy
    exclusions = read(hashed / "licence_exclusions.csv") or []
    excluded = {r["path"].replace(BS, "/") for r in exclusions}

    def listed(f):
        return f in failed or any(x.endswith("/" + f) for x in failed)

    missing = sorted(f for f in plain
                     if hashed_name(f) not in have and not listed(f) and f not in excluded)
    # a twin must not both hash a file and list it as a failure: a row added to
    # hash_failures.csv while the file's .nt stays in the twin
    both = sorted(f for f in plain if hashed_name(f) in have and listed(f))
    extra = sorted(have - {hashed_name(f) for f in plain})
    unknown = sorted(excluded - plain)
    still = sorted(f for f in excluded & plain if hashed_name(f) in have)
    # every failure is a file of corpus/, named relative to it
    junk = sorted(failed - plain)
    if junk:
        errors.append(f"corpus-hashed/hash_failures.csv: {len(junk)} row(s) name no RDF file "
                      f"of corpus/: {', '.join(junk[:5])}")
    if unknown:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(unknown)} file(s) "
                      f"not in corpus/: {', '.join(unknown[:5])}")
    if still:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(still)} file(s) left "
                      f"out under their licence are in the twin: {', '.join(still[:5])}")
    # a file the gate parsed is parseable, so the twin must hold it (MANIFEST
    # paths are relative to corpus/ from v2.0.0 on): a main file it parsed, and
    # a pattern file of a folder past G1 that pattern_errors does not name
    man = read(HERE / "MANIFEST.csv") or []
    parsed = {r["path"].replace(BS, "/") for r in man if r.get("parsed") == "ok" and r.get("path")}
    lost = sorted(failed & (parsed | parsed_patterns(man, plain)))
    # and a file of corpus/ the gate could not parse is not parseable, so
    # hash_failures.csv must list it (unless its licence left it out): a twin
    # that hashed it was built by a parser that reads more than the gate's
    # (libexpat 2.11.0 and later read names earlier versions reject)
    unparsed = sorted(f for f in unparsed_by_gate(man)
                      if f in plain and not listed(f) and f not in excluded)
    if unparsed:
        errors.append(f"corpus-hashed/: {len(unparsed)} file(s) the gate could not parse "
                      f"(MANIFEST.csv) are not listed in hash_failures.csv or "
                      f"licence_exclusions.csv: {', '.join(unparsed[:5])}")
    # decision D5, both ways (check_exclusions), from the licences in provenance.csv
    prov = read(HERE / "provenance.csv")
    if prov is not None:
        check_exclusions(exclusions, no_adaptation_files(man, prov), plain, excluded, have)
    elif exclusions:
        warnings.append(f"corpus-hashed/licence_exclusions.csv: its {len(exclusions)} row(s) are "
                        f"not checked against decision D5, which reads the licences in "
                        f"provenance.csv, and provenance.csv is absent")
    dropped = read(hashed / "dropped_statements.csv")
    if missing:
        errors.append(f"corpus-hashed/: {len(missing)} file(s) of corpus/ neither hashed "
                      f"nor listed in hash_failures.csv: {', '.join(missing[:5])}")
    if both:
        errors.append(f"corpus-hashed/: {len(both)} file(s) listed in hash_failures.csv are "
                      f"hashed too: {', '.join(both[:5])}")
    if extra:
        errors.append(f"corpus-hashed/: {len(extra)} file(s) with no source in corpus/: "
                      f"{', '.join(extra[:5])}")
    if lost:
        errors.append(f"corpus-hashed/: {len(lost)} file(s) the gate parsed are listed in "
                      f"hash_failures.csv, so the twin lacks them: {', '.join(lost[:5])}")
    if fails:
        warnings.append(f"corpus-hashed/: {len(fails)} file(s) could not be hashed "
                        f"(see hash_failures.csv); these are unparseable in "
                        f"the plain corpus too")
    left_out = ""
    if dropped is not None:
        n = check_dropped(dropped, have, (hashed / "dropped_statements.csv").read_bytes())
        left_out = (f"; {n} statement(s) of {len({r.get('file') for r in dropped})} "
                    f"hashed file(s) left out (dropped_statements.csv)")
    print(f"corpus-hashed/: {len(have)} hashed files for {len(plain)} RDF files of corpus/, "
          f"{len(fails)} listed in hash_failures.csv, {len(excluded)} file(s) left out "
          f"under their licence (licence_exclusions.csv)" + left_out)


def keys(rows):
    return [(r.get("dataset", ""), r.get("ontology_id", "")) for r in rows]


def label(k):
    return "/".join(k[:2]) + (f" ({k[2]})" if len(k) > 2 else "")


def verdict(r):
    return r["drop_reason"].split(":", 1)[0] if r.get("drop_reason") else "KEPT"


def check_provenance(man):
    """One row per MANIFEST.csv row: the source and licence of every corpus file."""
    prov = read(HERE / "provenance.csv")
    if prov is None:
        warnings.append("provenance.csv is absent: the source and licence of the "
                        "corpus files are not recorded in this copy")
        return
    count, want = Counter(keys(prov)), set(keys(man))
    for what, ks in (("row(s) for no MANIFEST.csv row", set(count) - want),
                     ("MANIFEST.csv row(s) without a row", want - set(count)),
                     ("ontologies with more than one row", {k for k, n in count.items() if n > 1})):
        if ks:
            errors.append(f"provenance.csv: {len(ks)} {what}: "
                          f"{', '.join(label(k) for k in sorted(ks)[:5])}")
    print(f"provenance.csv: {len(prov)} rows for {len(want)} MANIFEST.csv rows")


def check_evidence(man, pairs):
    """evidence/ (owl:imports and full-library matches, evidence only) describes
    released rows only, with their released verdicts, and released pairs only."""
    ev = HERE / "evidence"
    if not ev.is_dir():
        return
    released = {k: verdict(r) for k, r in zip(keys(man), man)}
    n = 0
    for f in sorted(ev.glob("*.csv")):
        rows = read(f) or []
        if not rows or "ontology_id" not in rows[0]:
            continue
        n += len(rows)
        ks = keys(rows)
        unknown = {k for k in ks if k not in released}
        other = {k + (r["verdict"],) for k, r in zip(ks, rows)
                 if k in released and r.get("verdict") and r["verdict"] != released[k]}
        unpaired = set()
        if f.name == "pairs_evidence.csv":
            unpaired = {k + (r.get("pattern", ""),) for k, r in zip(ks, rows)
                        if k in released and k + (r.get("pattern", ""),) not in pairs}
        for what, bad in (("ontologies not in MANIFEST.csv", unknown),
                          ("row(s) with another verdict than MANIFEST.csv", other),
                          ("pair(s) no view releases", unpaired)):
            if bad:
                errors.append(f"evidence/{f.name}: {len(bad)} {what}: "
                              f"{', '.join(label(k) for k in sorted(bad)[:5])}")
    print(f"evidence/: {n} rows, about released ontologies and pairs only")


def check_view(d):
    name = d.name
    pairs, ontos, stats = (read(d / "pairs.csv"), read(d / "ontologies.csv"),
                           read(d / "statistics.csv"))
    if pairs is None or ontos is None:
        errors.append(f"{name}: missing pairs.csv or ontologies.csv")
        return None

    pair_ids = {r["ontology_id"] for r in pairs}
    onto_ids = {r["ontology_id"] for r in ontos}
    if pair_ids != onto_ids:
        errors.append(f"{name}: pairs.csv and ontologies.csv disagree "
                      f"(+{len(pair_ids - onto_ids)} / -{len(onto_ids - pair_ids)})")

    if stats:
        s = stats[0]
        if int(s["n_ontologies"]) != len(onto_ids):
            errors.append(f"{name}: statistics says n_ontologies="
                          f"{s['n_ontologies']}, ontologies.csv has {len(onto_ids)}")
        if int(s["n_pairs"]) != len(pairs):
            errors.append(f"{name}: statistics says n_pairs={s['n_pairs']}, "
                          f"pairs.csv has {len(pairs)}")
        n_complete = sum(1 for r in pairs if r.get("complete_reuse") == "1")
        if int(s["n_complete_pairs"]) != n_complete:
            errors.append(f"{name}: statistics n_complete_pairs="
                          f"{s['n_complete_pairs']}, pairs.csv has {n_complete}")

    # The files live once, under corpus/. A view that names an ontology or a
    # pattern the corpus does not contain is the failure mode that matters most:
    # it makes the tables unusable while every count still looks right.
    if CORPUS.is_dir():
        missing_dirs = missing_pats = 0
        for r in pairs:
            # Paths in pairs.csv are relative to THIS view directory
            # ("../../corpus/<portion>/<id>"), so a view stays self-describing
            # wherever the release is unpacked.
            od = r.get("ontology_dir")
            if od and not (d / od).is_dir():
                missing_dirs += 1
            pf = r.get("pattern_file", "")
            if pf and not pf.startswith("(") and not (d / pf).is_file():
                missing_pats += 1
        if missing_dirs:
            errors.append(f"{name}: {missing_dirs} ontology_dir value(s) "
                          f"do not resolve")
        if missing_pats:
            errors.append(f"{name}: {missing_pats} pattern_file value(s) "
                          f"do not resolve")
    else:
        warnings.append("corpus/ is absent -- tables validated, files not "
                        "(download the corpus archive to check them)")

    portion = name.rsplit("-", 1)[0]
    return {"name": name, "n_ontologies": len(onto_ids), "n_pairs": len(pairs),
            "ids": onto_ids,
            "pairs": {(portion, r["ontology_id"], r.get("pattern", "")) for r in pairs}}


def main():
    if not VIEWS.is_dir():
        print("[ERROR] no views/ directory -- is this a release root?")
        sys.exit(1)

    print("view                        ontologies    pairs")
    print("-" * 52)
    built = {}
    for d in sorted(VIEWS.iterdir()):
        if not d.is_dir():
            continue
        r = check_view(d)
        if r:
            built[r["name"]] = r
            print(f"{r['name']:26s} {r['n_ontologies']:>10d} {r['n_pairs']:>8d}")

    for name, r in built.items():
        if name.endswith("-complete"):
            sib = built.get(name.replace("-complete", "-reuse"))
            if sib:
                extra = r["ids"] - sib["ids"]
                if extra:
                    errors.append(f"{name}: {len(extra)} ontologies absent from "
                                  f"its -reuse sibling")

    man = read(HERE / "MANIFEST.csv")
    if man is None:
        errors.append("MANIFEST.csv is missing")
    else:
        kept = {r["ontology_id"] for r in man if not r["drop_reason"]}
        union = set().union(*(r["ids"] for r in built.values())) if built else set()
        if union - kept:
            errors.append(f"{len(union - kept)} ontologies appear in a view but "
                          f"are marked dropped in MANIFEST.csv")
        if kept - union:
            errors.append(f"{len(kept - union)} ontologies are kept in MANIFEST.csv "
                          f"but appear in no view: {', '.join(sorted(kept - union)[:5])}")
        print(f"\\nMANIFEST.csv: {len(man)} ontologies considered, {len(kept)} kept; "
              f"{len(union)} appear in at least one view")
        check_provenance(man)
        check_evidence(man, set().union(*(r["pairs"] for r in built.values())))

    hashed = HERE / "corpus-hashed"
    if hashed.is_dir() and CORPUS.is_dir():
        check_hashed(hashed)

    print()
    for w in warnings:
        print(f"[WARN]  {w}")
    for e in errors:
        print(f"[ERROR] {e}")
    if errors:
        print(f"\\nFAILED: {len(errors)} error(s)")
        sys.exit(1)
    print(f"OK: {len(built)} views validated, no errors"
          + (f", {len(warnings)} warning(s)" if warnings else ""))


if __name__ == "__main__":
    main()
'''

README = """\
# ODP-Reuse: a quality-gated benchmark of ontology design pattern reuse

Ontologies that verifiably reuse Ontology Design Patterns (ODPs): one unfiltered
corpus, six quality-gated views over it, an IRI-anonymised twin of the corpus, the
ontology-to-pattern mapping, per-view statistics, and the complete record of how
the corpus was filtered.

Every ontology here survived a documented quality gate. Most candidates did not:
of **@@DISCOVERED@@** ontologies discovered, **@@KEPT@@** (@@PCTKEPT@@%) are usable.
That attrition is itself a finding, and `MANIFEST.csv` records the reason for
every exclusion.

## The six views

@@TABLE@@

`*-reuse` — every gated ontology with at least one verified reused pattern entity.
`*-complete` — the subset where at least one pattern is reused *in full*.

@@HASHED@@

## Versions

Every version is a Zenodo version under the concept DOI and a git tag of the
source repository. `history.csv` has one row per version, with its counts and its
DOI, and `archive.json` names the Zenodo record and the git tag of this version.

- A **minor** version only adds: the new ontologies that a scheduled GitHub
  harvest or a review of papers and repositories found, listed in
  `additions/v<version>.csv`. No row, file or verdict of an earlier version
  changes. `evidence/` is not extended: it describes the ontologies of the last
  major version.
- A **major** version changes the gate and re-gates every ontology of the
  previous version: `changes/v<version>.csv` lists every ontology whose verdict
  or pairs changed, with the cause.

`CHANGELOG.md` in the source repository describes each version.

## Layout

```
release-iri/
├── README.md                  this file
├── MANIFEST.csv               EVERY ontology considered, kept or dropped, with the reason
├── FILTERS.md                 the gate in full: every rule, threshold and count
├── gate_summary.csv/.md       attrition per rule, per portion
├── dataset_statistics.csv     the six views side by side
├── history.csv                one row per version: counts, DOI, what it added
├── archive.json               the Zenodo record and git tag of this version
├── provenance.csv             source and licence of every corpus file
├── validate_release.py        self-check (stdlib only)
├── zenodo.json                deposition metadata
├── additions/v<version>.csv   the ontologies each minor version added
├── changes/v<version>.csv     what each major version changed, and why
├── audit/
│   ├── audit_summary.csv      independent re-derivation of every removal
│   └── removed_<rule>.csv     the evidence, per rule
├── evidence/                  owl:imports and full-library matches (evidence only;
│                              the gate does not use them)
├── corpus/                    THE FILES, shared by all six views (corpus.zip)
│   └── <portion>/<id>/
│       ├── <id>.owl               the ontology
│       └── patterns/*.owl         the patterns it reuses
├── corpus-hashed/             IRI-anonymised twin of corpus/ (corpus-hashed.zip)
└── views/<portion>-<level>/
    ├── README.md              this view's description
    ├── pairs.csv              WHICH PATTERN BELONGS TO WHICH ONTOLOGY
    ├── ontologies.csv         per-ontology metadata
    ├── statistics.csv/.md     this view's numbers
    └── top_patterns.csv       most reused patterns here
```

The six views are **tables, not copies**: every one of them points into the single
`corpus/` tree, so the deposition holds one copy of each file.

## Start here: `pairs.csv`

The ontology-to-pattern relation, one row per (ontology, pattern):

| Column | Meaning |
|---|---|
| `ontology_id` | the ontology's id |
| `ontology_dir` | its directory, **relative to this view directory** |
| `pattern` | pattern stem (file name without extension) |
| `pattern_file` | path to the pattern file, relative to the view directory |
| `n_pattern_entities` | entities declared by the pattern |
| `n_reused_entities` | of those, how many occur in the ontology |
| `coverage_pct` | `100 * n_reused / n_pattern_entities` |
| `complete_reuse` | 1 if every pattern entity occurs in the ontology |
| `n_label_entities` | entities added by a human-confirmed label match (0 in this exact-IRI release) |

## Using it in code

Load the mapping and the files with nothing but the standard library plus rdflib:

```python
import csv
from pathlib import Path
from rdflib import Graph

view = Path("views/github-complete")

# 1. which pattern belongs to which ontology
with (view / "pairs.csv").open(encoding="utf-8") as fh:
    pairs = list(csv.DictReader(fh))

# 2. group patterns by ontology
from collections import defaultdict
by_onto = defaultdict(list)
for r in pairs:
    by_onto[r["ontology_id"]].append(r)

# 3. load one ontology and the patterns it reuses
oid = next(iter(by_onto))
# paths in pairs.csv are relative to the view directory
onto_dir = view / by_onto[oid][0]["ontology_dir"]
onto = Graph().parse(next(p for p in onto_dir.glob("*") if p.suffix in
                          (".owl", ".ttl", ".rdf", ".xml")))
for r in by_onto[oid]:
    pattern = Graph().parse(view / r["pattern_file"])
    print(oid, "reuses", r["pattern"],
          f'{r["coverage_pct"]}% ({r["n_reused_entities"]}/{r["n_pattern_entities"]})')
```

### Ground truth for a detection or extraction task

For each ontology, the ground-truth pattern instances are the pattern entities
that occur in it. Compute them as the gate and the use cases do, with the source
repository's `pipeline/` on the path:

```python
import sys; sys.path.insert(0, "pipeline")
from odpqual.entities import collect_entities, parse_graph, strip_annotations

g, _ = parse_graph(onto_path); g, _ = strip_annotations(g)
host = set(collect_entities(g, wide=True))

gt = {}
for r in by_onto[oid]:
    pg, _ = parse_graph(view / r["pattern_file"])
    pg, _ = strip_annotations(pg)
    pents = set(collect_entities(pg, wide=True))
    gt[r["pattern"]] = host & pents      # the instance to be recovered
```

Three conventions matter and are not optional if you want comparable numbers:
entity sets use the **WIDE** definition; IRIs of the `xsd:`, `rdf:`, `rdfs:` and
`owl:` vocabularies are **not entities**; and **annotation vocabularies are
stripped from both sides** (SKOS, DC, DCTERMS, CPANN, VANN, FOAF, …). All three
are implemented in `pipeline/odpqual/entities.py`.

### Worked examples

Two runnable use cases ship with the source repository. Each folder's README
gives the commands for this version, and its `CAVEATS.md` says which of its
numbers may be cited; no result is restated here.

- **ODP recommendation** — `use-cases/odp-recommendation/`. Given an ontology,
  recommend the ODPs it should reuse; recommenders built on the reuse relation are
  compared with ones that read only the pattern documentation, under
  repository-grouped cross-validation.
- **Automatic ODP extraction** — `use-cases/odp-extraction/`. Embeds each
  ontology (OWL2Vec\\*, RDF2Vec), clusters its entities, and scores the clusters
  against the ground truth above, on the plain and on the IRI-anonymised corpus.

## How the gate works

Each ontology is attributed to the **first** rule it fails, so the columns of
`gate_summary.md` partition the discovered total exactly.

| Rule | Test | Removed | Why |
|---|---|---:|---|
@@GATEROWS@@

`FILTERS.md` states each rule in full, with its threshold, its sub-reasons, and how
sensitive the corpus is to it.

@@G1@@

@@PARSER@@

**G2 is the one that changes the numbers.** The complete-reuse set published with
v1.0.0 (49 ontologies) contained 14 verbatim copies of `bag.owl`, `list.owl`,
`agentrole.owl`, `persons.owl`, `timeindexedsituation.owl` and others, matched
against the patterns they *are*. Up to v1.4.0, test (a) never fired, because the
gate read the ontology IRI after removing the ontology header; from v2.0.0 on it
does, and `changes/v2.0.0.csv` lists every ontology it removed (cause `G2(a)`).
The shrinkage is the correction, not a loss.

## Reproducing this release

From the source repository at the tag `archive.json` names, with this
deposition's `corpus.zip`:

```bash
# a Python whose libexpat is older than 2.11.0, such as CPython 3.11.18
# (check: python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)")
pip install -r pipeline/requirements-reproduce.txt
unzip -q corpus.zip -d archive

# 1. every archived file is the one the gate hashed
python pipeline/verify_reproduction.py hashes --manifest release-iri/MANIFEST.csv \\
    --corpus archive/corpus

# 2. the gate, re-run on the archive, gives MANIFEST.csv
#    (build_manifest.py reads <root>/github_dataset, <root>/noOBO and <root>/OBO)
mkdir regate-root
ln -s "$PWD/archive/corpus/github" regate-root/github_dataset
ln -s "$PWD/archive/corpus/noOBO" regate-root/noOBO
ln -s "$PWD/archive/corpus/OBO" regate-root/OBO
python pipeline/build_manifest.py --data-root regate-root --out regate --max-mb 100
python pipeline/verify_reproduction.py compare --release release-iri/MANIFEST.csv \\
    --regated regate/MANIFEST.csv --additions release-iri/additions

# 3. the views, the statistics and the manifest agree with the corpus
ln -s "$PWD/archive/corpus" release-iri/corpus
python release-iri/validate_release.py
```

`.github/workflows/reproduce.yml` runs these steps every month against the newest
archived version. `--max-mb 100` skips re-parsing the few files above 100 MB (a
hosted runner has too little memory for noOBO/cco); step 1 still checks them, and
`--max-mb 0` re-parses everything. The gate is deterministic: the same files in
the same environment (the versions of Python, libexpat, rdflib and pyparsing; see
*Parser version* above) give the same rows of `MANIFEST.csv`
(`verify_reproduction.py compare` ignores their order). In an unpacked
deposition, `python validate_release.py` runs step 3 on its own.

Major versions are built by `pipeline/rebuild_release.py`, which re-gates every
file of the previous version; minor versions by `pipeline/merge_harvest.py` and
`pipeline/publish_harvest.py`, which `.github/workflows/harvest.yml` (a GitHub
harvest) or `add-paper-repository.yml` (a reviewed list of ontologies, which
`pipeline/stage_pr_additions.py` downloads) and then `publish-release.yml` run.
`pipeline/README.md` describes every step, including the research-question
statistics (`pipeline/run_rq_stats.py`). The use cases fix their random seeds;
each one's `CAVEATS.md` says which of its numbers reproduce exactly.

The corpus itself is a snapshot — discovery queries live APIs (GitHub, Google,
BioPortal, MatPortal, LOV), so re-harvesting will not reproduce it. The
reproducible artefact is this archived deposition, not a re-run of the
harvester.

## Licence and citation

The tables, views, statistics and documentation are **CC BY 4.0**. Code: **MIT**
(see `LICENSE` in the source repository). The ontology files and pattern files in
`corpus/` are third-party files, redistributed as they were found; each keeps its
own upstream licence, and many state none. `provenance.csv` gives the source and
licence of every corpus file, and `THIRD_PARTY.md` in the source repository
summarises them.

`corpus-hashed/` replaces every IRI of these files with a hash, so its copies are
adaptations. Its copies of files under a share-alike licence (CC BY-SA) or the GPL
are adaptations under those licences, not under CC BY 4.0. A file whose recorded
licence (`provenance.csv`, column `license_spdx`) or own licence statement
(`license_in_file`) allows no adaptations, such as CC BY-ND or CC BY-NC-ND, is in
`corpus/` unchanged and left out of `corpus-hashed/`;
`corpus-hashed/licence_exclusions.csv` lists each one, with its licence and the
reason.

A rights holder who wants a file removed can open an issue at
https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues, naming the file by its
`dataset` and `ontology_id`.

Cite the version you used by its version DOI (`archive.json`, `history.csv`); the
concept DOI, **10.5281/zenodo.17751740**, always resolves to the newest version.
Machine-readable metadata is in `CITATION.cff` in the source repository. The
accompanying paper is under review; its citation will be added once it is
accepted.
"""


HASHED_NOTE_START = "`corpus-hashed/` is the IRI-anonymised twin"


def existing_hashed_note(readme: Path) -> str:
    """The README's current paragraph about corpus-hashed/, or "" if none."""
    if not readme.is_file():
        return ""
    for line in readme.read_text(encoding="utf-8").splitlines():
        if line.startswith(HASHED_NOTE_START):
            return line
    return ""


def existing_paragraph(readme: Path, start: str) -> str:
    """The README's current paragraph that starts with ``start``, its lines as
    they are, or "" if none."""
    if not readme.is_file():
        return ""
    for para in readme.read_text(encoding="utf-8").split("\n\n"):
        if para.startswith(start):
            return para.strip("\n")
    return ""


def wrap(text: str) -> str:
    """A generated paragraph, wrapped like the rest of the README."""
    return textwrap.fill(text, width=84, break_long_words=False, break_on_hyphens=False)


def count(n: int, noun: str) -> str:
    """``n`` and ``noun``, plural unless ``n`` is 1: "1 file", "9 statements"."""
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


# ------------------------------------------------- what G1 removes, and why
#
# Counted from the release at hand, never written in: the generator also runs
# for the minor versions (harvest.yml or add-paper-repository.yml, then
# publish-release.yml), whose MANIFEST.csv grows. The paragraph on the files
# that do not parse needs the twin (its hash_failures.csv names the pattern
# files of the folders G1 removes, which the gate does not read) and, for their
# kinds, the corpus; the build jobs of harvest.yml and add-paper-repository.yml
# have neither, so with --keep-hashed-note they keep the paragraph the last
# full run (publish-release.yml) wrote, as they keep the twin's.

G1_NOTE_START = "**What G1 removes.**"
FAILURES_NOTE_START = "**Files that do not parse.**"
NHK = ("github", "nakamura196_portal_pro_NHK")   # G1 only with libexpat before 2.11.0
NO_PARSE_FAILURE = ("NoOntologyFile", "SizeLimitExceeded")   # G1 rows that parsed nothing
OWL_NS = "http://www.w3.org/2002/07/owl#"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RX_XML_SKIP = re.compile(r"<\?.*?\?>|<!--.*?-->|<!DOCTYPE(?:[^\[>]|\[.*?\])*>", re.S)
RX_XML_ROOT = re.compile(r"<([A-Za-z_][\w.\-]*(?::[\w.\-]+)?)(\s[^>]*)?/?>", re.S)
RX_XMLNS = re.compile(r"""xmlns(?::([\w.\-]+))?\s*=\s*["']([^"']*)["']""")


def is_g1(r: dict) -> bool:
    return (r.get("drop_reason") or "").startswith("G1_parse")


def g1_failures(mrows: list[dict]) -> set[str]:
    """The ontology files G1 could not parse (paths relative to corpus/)."""
    return {(r.get("path") or "").replace("\\", "/") for r in mrows
            if is_g1(r) and r.get("parsed") not in NO_PARSE_FAILURE}


def g1_note(mrows: list[dict]) -> str:
    """'What G1 removes', counted from MANIFEST.csv's rows."""
    g1 = [r for r in mrows if is_g1(r)]
    n_none = sum(1 for r in g1 if r.get("parsed") == "NoOntologyFile")
    n_size = sum(1 for r in g1 if r.get("parsed") == "SizeLimitExceeded")
    n_pe = sum(int(r.get("n_pattern_errors") or 0) for r in mrows if not is_g1(r))
    kinds = [f"{len(g1) - n_none - n_size:,} whose file does not parse",
             f"{n_none:,} with no RDF file"]
    if n_size:
        kinds.append(f"{n_size:,} whose file is above the size limit the gate ran with "
                     f"(`SizeLimitExceeded`)")
    nhk = any((r.get("dataset"), r.get("ontology_id")) == NHK
              and r.get("parsed") not in NO_PARSE_FAILURE for r in g1)
    return wrap(
        f"{G1_NOTE_START} G1 removes an ontology folder whose ontology file rdflib "
        f"cannot parse, and one that holds no RDF file (`parsed` is `NoOntologyFile` in "
        f"`MANIFEST.csv`): in this version {count(len(g1), 'folder')}, "
        f"{', '.join(kinds[:-1])} and {kinds[-1]}. A file that does not parse is an OWL "
        f"ontology in a syntax rdflib does not read (OWL/XML, functional or Manchester "
        f"syntax), a file that is not RDF, RDF inside a Markdown or JSON wrapper, or "
        f"malformed RDF; `error_detail` gives the parser's message."
        + (f" With libexpat before 2.11.0, the file of `{NHK[0]}/{NHK[1]}` does not "
           f"parse (*Parser version*, below)." if nhk else "")
        + f" A pattern file that does not parse removes no folder: the gate names it in "
          f"its folder's `pattern_errors` ({count(n_pe, 'file')} in this version), and "
          f"reads no pattern file of a folder G1 removes.")


def failure_class(head: bytes) -> str:
    """What a file that does not parse is, by its first bytes (no parser):
    "owl/xml", "functional" or "manchester" (an OWL syntax rdflib does not
    read), "wrapped" (RDF in a Markdown code fence or a JSON string),
    "malformed" (RDF/XML, Turtle or N-Triples that does not parse) or
    "not rdf"."""
    t = head.decode("utf-8", "replace").lstrip("\ufeff \t\r\n")
    if t.startswith(("```", "{")):
        low = t.lower()
        return ("wrapped" if any(m in low for m in ("<?xml", "rdf:rdf", "@prefix", "owl:"))
                else "not rdf")
    if re.match(r"<[A-Za-z][\w+.\-]*://", t):      # an IRI term: Turtle or N-Triples
        return "malformed"
    if t.startswith("<"):
        root = RX_XML_ROOT.search(RX_XML_SKIP.sub("", t))
        if not root:
            return "not rdf"
        prefix, _, local = root.group(1).rpartition(":")
        ns = dict(RX_XMLNS.findall(root.group(2) or "")).get(prefix, "")
        if local == "Ontology" and ns == OWL_NS:
            return "owl/xml"
        return "malformed" if ns in (RDF_NS, OWL_NS) else "not rdf"
    text = "\n".join(ln for ln in t.splitlines() if not ln.lstrip().startswith("#")).lstrip()
    if text.startswith(("Prefix(", "Ontology(")):
        return "functional"
    if text.startswith(("Prefix:", "Ontology:")):
        return "manchester"
    if re.match(r"@prefix|@base|prefix\s|base\s", text, re.I):
        return "malformed"
    return "not rdf"


def first_bytes(path: Path, n: int = 1 << 16) -> bytes:
    """The first ``n`` bytes of ``path``; on Windows through the extended-length
    prefix, as a corpus path can be longer than 260 characters."""
    p = str(path.resolve())
    if sys.platform == "win32" and not p.startswith("\\\\"):
        p = "\\\\?\\" + p
    with open(p, "rb") as fh:
        return fh.read(n)


def failures_note(rel: Path, mrows: list[dict]) -> str:
    """The paragraph on the files of corpus/ that do not parse: those the twin
    lists in hash_failures.csv and those it leaves out for their licence that G1
    could not parse; sorted by kind when corpus/ is here."""
    hashed = rel / "corpus-hashed"
    failed = {(r.get("file") or "").replace("\\", "/")
              for r in read_rows(hashed / "hash_failures.csv") or []}
    left_out = {(r.get("path") or "").replace("\\", "/")
                for r in read_rows(hashed / "licence_exclusions.csv") or []} & g1_failures(mrows)
    files = failed | left_out
    g1_dirs = {(r.get("dataset"), r.get("ontology_id")) for r in mrows if is_g1(r)}
    pats = [f.split("/") for f in files if len(f.split("/")) == 4 and f.split("/")[2] == "patterns"]
    in_g1 = sum(1 for p in pats if tuple(p[:2]) in g1_dirs)
    text = (f"{FAILURES_NOTE_START} {count(len(files), 'file')} of `corpus/` do not parse, "
            f"{count(len(files) - len(pats), 'ontology file')} and "
            f"{count(len(pats), 'pattern file')}"
            + (f": {len(pats) - in_g1:,} in folders past G1, which name them in "
               f"`pattern_errors`, and {in_g1:,} in folders G1 removes, whose pattern files "
               f"the gate does not read" if pats else "")
            + ". The IRI-anonymised twin cannot hash them either: "
              "`corpus-hashed/hash_failures.csv` lists them"
            + (f", apart from {count(len(left_out), 'file')} left out of the twin for "
               f"{'its' if len(left_out) == 1 else 'their'} licence (`licence_exclusions.csv`)"
               if left_out else "") + ".")
    corpus = rel / "corpus"
    if corpus.is_dir():
        kinds: Counter = Counter()
        for f in sorted(files):
            try:
                kinds[failure_class(first_bytes(corpus / f))] += 1
            except OSError:          # the validator names a row without its file
                continue
        owl = kinds["owl/xml"] + kinds["functional"] + kinds["manchester"]
        text += (f" By their first bytes, {owl:,} are OWL ontologies in a syntax rdflib does "
                 f"not read, OWL/XML ({kinds['owl/xml']:,}), functional syntax "
                 f"({kinds['functional']:,}) or Manchester syntax ({kinds['manchester']:,}); "
                 f"{kinds['not rdf']:,} are not RDF; {kinds['wrapped']:,} are RDF inside "
                 f"Markdown or JSON wrappers; and {kinds['malformed']:,} are malformed RDF.")
    return wrap(text)


# ---------------------------------------------------------- parser version
#
# Decision D1 (14 Dec 2026) pins the versions every gate, audit, rebuild and
# twin step of v2.0.0 runs with. A pin is a plan, not a record: the README
# states the versions that built the tables, evidence/ and the twin only as a
# record in the release gives them (rebuild_release.py's summary,
# evidence/summary.json, the twin's README), and names none where there is no
# record.

ENV_KEYS = ("python", "libexpat", "rdflib", "pyparsing", "html5rdf")
ENV_NEEDED = ("python", "libexpat", "rdflib", "pyparsing")   # html5rdf is "" when absent
RX_SUMMARY = re.compile(r"v(\d+)\.(\d+)\.(\d+)-summary\.json")


def recorded_environment(env) -> dict | None:
    """The versions of ENV_KEYS a record gives, as hash_corpus.py records them:
    libexpat without "expat_" (pyexpat.EXPAT_VERSION's form), html5rdf "" when
    it was not installed (None in verify_reproduction.build_environment). None
    when ``env`` is not a dict or lacks one of ENV_NEEDED: an empty or partial
    record is no record."""
    if not isinstance(env, dict):
        return None
    rec = {k: str(env.get(k) or "") for k in ENV_KEYS}
    rec["libexpat"] = rec["libexpat"].removeprefix("expat_")
    return rec if all(rec[k] for k in ENV_NEEDED) else None


def summary_environment(rel: Path) -> tuple[str, dict] | None:
    """(version, environment) of the newest rebuild_release.py summary the
    release holds (v<version>-summary.json, at its top level or in changes/,
    with an "environment" key), or None; None too when that summary's record
    is empty or partial (recorded_environment): no older summary speaks for
    the newest tables."""
    found = []
    for p in [*rel.glob("v*-summary.json"), *(rel / "changes").glob("v*-summary.json")]:
        m = RX_SUMMARY.fullmatch(p.name)
        try:
            env = json.loads(p.read_text(encoding="utf-8")).get("environment") if m else None
        except (OSError, ValueError, AttributeError):
            env = None
        if isinstance(env, dict):
            found.append((tuple(int(x) for x in m.groups()), env))
    if not found:
        return None
    version, env = max(found, key=lambda x: x[0])
    rec = recorded_environment(env)
    return (".".join(map(str, version)), rec) if rec else None


def evidence_environment(rel: Path) -> dict | None:
    """The versions evidence/summary.json records (its "environment", which
    evidence_imports.py writes from v2.0.0 on; recorded_environment), or None."""
    try:
        summary = json.loads((rel / "evidence" / "summary.json").read_text(encoding="utf-8"))
        env = summary.get("environment")
    except (OSError, ValueError, AttributeError):
        return None
    return recorded_environment(env)


def twin_readme(hashed: Path) -> str | None:
    """The text of the twin's README.md, None when there is none or it cannot
    be read (not a file, not UTF-8)."""
    try:
        return (hashed / "README.md").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def twin_environment(text: str) -> dict | None:
    """The versions the text of a twin's README.md records ('This tree was
    built with ...', publish_harvest.readme_environment; recorded_environment),
    or None."""
    import publish_harvest       # imports rdflib; only needed when the twin is here
    env = publish_harvest.readme_environment(text)
    return recorded_environment(env) if env else None


def versions(env: dict) -> str:
    """A record's versions as the README names them: Python (as the records
    name it; none says which implementation ran), libexpat, rdflib and
    pyparsing, and html5rdf among them when it was installed ("with Python
    ..., with html5rdf ..." said "with" twice)."""
    named = [f"Python {env['python']}", f"libexpat {env['libexpat']}", f"rdflib {env['rdflib']}",
             f"pyparsing {env['pyparsing']}"]
    if env.get("html5rdf"):
        return f"{', '.join(named)} and html5rdf {env['html5rdf']}"
    return f"{', '.join(named[:-1])} and {named[-1]}, without html5rdf"


def built_with(rel: Path, summary: tuple[str, dict] | None) -> str:
    """Which versions built the tables and evidence/, each only as its record
    in the release gives them (``summary``, summary_environment's;
    evidence_environment), "" with no record at all. Versions are named once:
    a clause built with the versions of the clause before it says "the same
    versions". The twin's versions are said in the twin's own paragraph
    (twin_note), which --keep-hashed-note keeps when the twin is absent: here
    the next run without the twin would drop them."""
    clauses = []      # (what was built, its versions, how its record is named)
    if summary:
        version, env = summary
        clauses.append((f"`pipeline/rebuild_release.py` rebuilt v{version}'s `MANIFEST.csv`, "
                        f"`views/`, `dataset_statistics.csv`, `gate_summary.csv`/`.md`, "
                        f"`audit/` and `changes/v{version}.csv`", env, ""))
    evidence = evidence_environment(rel)
    if evidence:
        clauses.append(("`pipeline/evidence_imports.py` recomputed `evidence/`", evidence,
                        " (its `summary.json` records them)"))
    said, before = [], None
    for what, env, record in clauses:
        how = "the same versions" if env == before else versions(env)
        said.append(f"{what} with {how}{record}")
        before = env
    if not said:
        return ""
    if summary and len(said) > 1:      # the tables' clause holds commas of its own
        return f"{said[0]}; {said[1]}."
    return f"{said[0]}."


def parser_note(rel: Path) -> str:
    """'Parser version': what libexpat 2.11.0 changes, and the versions that
    built the tables and evidence/ as the release's records give them
    (built_with)."""
    summary = summary_environment(rel)
    built = built_with(rel, summary)
    # the version the tables' clause names, by name: once the clause on
    # evidence/ follows it, "after it" could be read as evidence/
    after = f"v{summary[0]}" if summary else "v2.0.0"
    return wrap(
        "**Parser version.** Whether a file passes G1 also depends on the XML parser "
        "beneath rdflib: rdflib reads RDF/XML through Python's `pyexpat`, so the libexpat "
        "that Python uses decides which element names are well-formed. "
        + (f"{built} " if built else "")
        + f"The minor versions after {after} gate "
        "and hash their additions with the Python, rdflib and pyparsing the workflows "
        "pin, and stop if libexpat is 2.11.0 or later or html5rdf is installed "
        "(`pipeline/publish_harvest.py environment`). libexpat 2.11.0 and later accept "
        "the larger set of name characters of XML 1.0 (Fifth Edition); with them exactly "
        "one row of v2.0.0's `MANIFEST.csv` differs: `github/nakamura196_portal_pro_NHK`, "
        "an element name of which holds the full-width parentheses U+FF08 and U+FF09, "
        "parses (869 triples) and is dropped at G4 instead of G1, so GitHub's G1 and G4 "
        "counts read 423 and 1,659 instead of 424 and 1,658. No kept ontology, pair or "
        "view changes. To see which libexpat your Python uses, run "
        '`python -c "import pyexpat; print(pyexpat.EXPAT_VERSION)"`.')


def read_rows(path: Path) -> list[dict] | None:
    """The rows of the CSV file at ``path``, None if there is no such file."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def left_out(dropped: list[dict], reason: str) -> str:
    """"<n> statements in <m> files": what dropped_statements.csv's rows say the
    twin left out for ``reason``."""
    rows = [r for r in dropped if r.get("reason") == reason]
    n = sum(int(r["statements"]) for r in rows if (r.get("statements") or "").isdigit())
    return f"{count(n, 'statement')} in {count(len({r.get('file') for r in rows}), 'file')}"


def nt_files(root: Path) -> list[Path]:
    """The .nt files below ``root``. On Windows the walk goes through the
    extended-length prefix: a plain walk fails on a directory whose path is
    over 260 characters, and v1.3.0's and v1.4.0's ontology ids take some
    corpus-hashed/ paths past that."""
    base = os.path.abspath(root)
    if sys.platform == "win32" and not base.startswith("\\\\"):
        base = "\\\\?\\" + base
    return sorted(p for p in Path(base).rglob("*.nt") if p.is_file())


def odp_mentions(files: list[Path]) -> int:
    """How many of the twin's .nt ``files`` mention ontologydesignpatterns.org,
    in any letter case (hash_corpus.scan_nt reads each file). No vocabulary the
    twin leaves readable is an ODP one and every other IRI is hashed, so each
    such mention is in literal text."""
    if not files:
        return 0
    import hash_corpus      # imports rdflib; only needed when the twin is here
    return sum(1 for f in files if hash_corpus.scan_nt(f)[1])


def files_left_out(excluded: list[dict] | None) -> str:
    """The sentence about the files of corpus/ the twin leaves out for their
    licence (decision D5), "" if licence_exclusions.csv lists none: how many,
    then how many by reason and licence in the words of the twin's own README
    (hash_corpus.licence_left_out: the recorded licence, then the file's own
    licence statement, then any other wording, each group in name order, a
    licence by its short name, hash_corpus.licence_name)."""
    if not excluded:
        return ""
    import hash_corpus      # imports rdflib; only needed when the twin is here
    by_licence, by_statement = hash_corpus.EXCLUDED_BY_LICENCE, hash_corpus.EXCLUDED_BY_STATEMENT
    groups: dict[str, Counter] = {by_licence: Counter(), by_statement: Counter(), "": Counter()}
    for r in excluded:
        reason = r.get("reason") or ""
        groups[reason if reason in groups else ""][
            hash_corpus.licence_name(r.get("licence") or "")] += 1
    clauses = []
    for reason, names in groups.items():
        for name, n in sorted(names.items()):
            if reason == by_licence:
                clauses.append(f"{n:,} under {name} by {'its' if n == 1 else 'their'} "
                               "recorded licence")
            elif reason == by_statement:
                clauses.append(f"{n:,} whose own licence statement is {name}")
            else:
                clauses.append(f"{n:,} under {name}")
    listed = ", ".join(clauses[:-1]) + " and " + clauses[-1] if len(clauses) > 1 else clauses[0]
    one = len({name for names in groups.values() for name in names}) == 1
    n = len(excluded)
    return (f" {count(n, 'file')} of `corpus/` {'is' if n == 1 else 'are'} not in it "
            f"(`corpus-hashed/licence_exclusions.csv`): {listed}; hashing adapts a file, and "
            f"{'this licence allows' if one else 'these licences allow'} no adaptations.")


def twin_note(nfiles: int, dropped: list[dict] | None, n_odp: int = 0,
              excluded: list[dict] | None = None, built: dict | None = None) -> str:
    """The README's paragraph about corpus-hashed/, on one line (as
    existing_hashed_note reads it back): what the twin hashes, keeps and leaves
    out (decisions D2, D4 and D5 of v2.0.0), with the counts of the twin at
    hand. ``dropped`` holds the rows of the twin's dropped_statements.csv, None
    when it has none: hash_corpus.py writes it only when it leaves a statement
    out. ``n_odp`` counts the twin's files whose literal text mentions
    ontologydesignpatterns.org (odp_mentions); ``excluded`` holds the rows of
    its licence_exclusions.csv; ``built`` the versions its README.md records
    (twin_environment), named only when it records them. They are said here,
    not under Parser version, because --keep-hashed-note keeps this paragraph
    when the twin is absent."""
    by = (f" `pipeline/hash_corpus.py` built it with {versions(built)} (its `README.md` "
          f"records them)." if built else "")
    hint = (f"though literal text in {count(n_odp, 'file')} still mentions "
            f"ontologydesignpatterns.org" if n_odp else
            "and no literal text mentions ontologydesignpatterns.org")
    if dropped is None:
        cpann = not_rdf = ""
        listed = "; no file of this twin has either kind"
    else:
        cpann = f" ({left_out(dropped, 'cpann')})"
        not_rdf = f" ({left_out(dropped, 'not_rdf')})"
        listed = "; `corpus-hashed/dropped_statements.csv` lists them per file"
    return (
        f"{HASHED_NOTE_START} of `corpus/`: {count(nfiles, 'file')} with every "
        f"identifier hashed. Every IRI, as subject, predicate or object and as the "
        f"datatype of a literal, is replaced by a deterministic hash, except those of "
        f"the language's own vocabularies (RDF, RDFS, OWL, XSD, XML) and of the "
        f"annotation vocabularies the gate strips. Literal text is not hashed, but "
        f"rdflib writes a typed literal of a datatype it knows in its normalised form "
        f"(`\"1\"^^xsd:boolean` as `\"true\"^^xsd:boolean`), so its text can differ from "
        f"the source's. Two "
        f"kinds of statement are left out: every statement that uses an IRI of CPANN, "
        f"the annotation schema of ontologydesignpatterns.org{cpann}, and every "
        f"statement RDF does not allow, such as a literal as subject or a predicate "
        f"that is not an IRI{not_rdf}{listed}.{files_left_out(excluded)} Use **hashed "
        f"to evaluate** a detection "
        f"method — no identifier names an ODP namespace, {hint} — and **plain to "
        f"inspect or curate**.{by} Its files "
        f"are N-Triples whatever the original serialisation was; `format_map.csv` "
        f"records what each one was, and directory names are left unhashed so the tree "
        f"still aligns with `MANIFEST.csv`.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, type=Path)
    ap.add_argument("--keep-hashed-note", action="store_true",
                    help="when corpus-hashed/ is absent (it is a Zenodo-only file "
                         "tree, so it is absent in CI), keep the README's existing "
                         "paragraph about it instead of describing it as missing")
    args = ap.parse_args(argv)
    rel = args.release

    stats_path = rel / "dataset_statistics.csv"
    rows = []
    if stats_path.is_file():
        with stats_path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

    lines = ["| Dataset | Ontologies | Pairs | Distinct patterns | Fully reused pairs |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| `{r['dataset']}` | {r['n_ontologies']} | {r['n_pairs']} "
                     f"| {r['n_distinct_patterns']} | {r['n_complete_pairs']} |")
    table = "\n".join(lines)

    n_discovered = n_kept = 0
    mrows: list[dict] = []
    man = rel / "MANIFEST.csv"
    if man.is_file():
        with man.open(encoding="utf-8") as fh:
            mrows = list(csv.DictReader(fh))
        n_discovered = len(mrows)
        n_kept = sum(1 for r in mrows if not r["drop_reason"])

    # Per-rule attrition, read from the release rather than written by hand: a
    # gate table with hard-coded counts is the first thing to go stale after a
    # re-gate, and it is the table readers trust most.
    gsum = rel / "gate_summary.csv"
    counts: dict[str, int] = {}
    per_portion = []
    if gsum.is_file():
        with gsum.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                per_portion.append(
                    f"{r['dataset']} {r['discovered']} → "
                    f"{r['kept_reuse']}")
                for k, v in r.items():
                    if k.startswith("dropped_"):
                        counts[k] = counts.get(k, 0) + int(v or 0)
    GATE = [
        ("G1", "parses as RDF", "dropped_G1_parse",
         "an unparseable file cannot be analysed"),
        ("G2", "**is not itself a copy of a pattern**: it is removed if (a) it "
         "declares a pattern's ontology IRI as its own (one in "
         "`pipeline/odpqual/pattern_catalogue.csv`, or one its own pattern files "
         "declare), (b) it is byte-identical to one of its patterns, or (c) its "
         "entity set equals a pattern's",
         "dropped_G2_pattern_copy",
         "a 100%-reuse criterion is *tautological* on a file that **is** the pattern"),
        ("G3", "is not a byte-identical duplicate of another ontology",
         "dropped_G3_duplicate",
         "forks and mirrors inflate counts and leak across train/test splits"),
        ("G4", "contributes at least **1** entity of its own, beyond its patterns",
         "dropped_G4_substantive",
         "an ontology that adds nothing to its patterns is an aggregation of them, "
         "not a reusing ontology; every ontology dropped here contributes exactly "
         "zero"),
        ("G5", "has ≥1 pattern with a non-empty entity overlap",
         "dropped_G5_has_gt",
         "no overlap means no reuse signal and nothing to score against"),
        ("G6", "has ≥1 pattern reused *in full* (the `*-complete` views only)",
         "dropped_G6_complete_reuse",
         "applied *after* G1–G5, so it cannot be satisfied by a pattern copy"),
    ]
    gate_rows = "\n".join(
        f"| **{code}** | {test} | {counts.get(key, 0):,} | {why} |"
        for code, test, key, why in GATE)

    hashed = rel / "corpus-hashed"
    kept_note = (existing_hashed_note(rel / "README.md")
                 if args.keep_hashed_note and not hashed.is_dir() else "")
    if kept_note:
        hashed_note = kept_note
    elif hashed.is_dir():
        nts = nt_files(hashed)
        readme = twin_readme(hashed)     # no claim about a twin whose README cannot be read
        hashed_note = twin_note(len(nts), read_rows(hashed / "dropped_statements.csv"),
                                odp_mentions(nts), read_rows(hashed / "licence_exclusions.csv"),
                                twin_environment(readme) if readme is not None else None)
    else:
        hashed_note = (
            "An IRI-anonymised twin of the corpus can be built with "
            "`python pipeline/hash_corpus.py --corpus <release>/corpus`; it is not "
            "included in this deposition.")
    if hashed.is_dir():
        failures = failures_note(rel, mrows)
    elif args.keep_hashed_note:
        failures = existing_paragraph(rel / "README.md", FAILURES_NOTE_START)
    else:
        failures = ""

    body = README
    tokens = (
        ("@@TABLE@@", table),
        ("@@DISCOVERED@@", f"{n_discovered:,}"),
        ("@@KEPT@@", f"{n_kept:,}"),
        ("@@PCTKEPT@@",
         f"{100.0 * n_kept / n_discovered:.1f}" if n_discovered else "0"),
        ("@@GATEROWS@@", gate_rows),
        ("@@HASHED@@", hashed_note),
        ("@@G1@@", g1_note(mrows) + (f"\n\n{failures}" if failures else "")),
        ("@@PARSER@@", parser_note(rel)))
    for token, value in tokens:
        body = body.replace(token, value)
    leftover = [tok for tok, _ in tokens if tok in body]
    assert not leftover, f"unsubstituted placeholders: {leftover}"
    # LF on every OS, like the release tables
    (rel / "README.md").write_text(body, encoding="utf-8", newline="\n")
    print(f"[OK] {rel / 'README.md'}")

    (rel / "validate_release.py").write_text(VALIDATOR, encoding="utf-8", newline="\n")
    print(f"[OK] {rel / 'validate_release.py'}")

    zenodo = {
        "title": "ODP-Reuse: a quality-gated benchmark of Ontology Design Pattern reuse",
        "upload_type": "dataset",
        "access_right": "open",
        "license": "cc-by-4.0",
        "description": (
            f"Ontologies that verifiably reuse Ontology Design Patterns (ODPs): "
            f"one unfiltered corpus of {n_discovered:,} discovered ontologies, "
            f"six quality-gated views over it ({n_kept:,} ontologies pass the "
            f"gate), an IRI-anonymised twin of the corpus, the "
            f"ontology-to-pattern mapping with per-pair coverage, per-view "
            f"statistics, and the complete record of how the corpus was "
            f"filtered.\n\n"
            f"Every ontology carries a gate verdict and, where it was excluded, "
            f"the rule and the evidence for the exclusion, so any rule can be "
            f"disputed and re-run rather than taken on trust. The gate removes "
            f"files that are themselves copies of a pattern (which make a "
            f"100%-reuse criterion tautological), byte-identical duplicates, "
            f"ontologies that contribute no entity of their own, and ontologies "
            f"with no pattern overlap to score against. FILTERS.md states each "
            f"rule with its threshold and counts; audit/ holds an independent "
            f"re-derivation of all removals, and validate_release.py checks an "
            f"unpacked copy for internal consistency.\n\n"
            f"Also included: a reproducible six-stage pipeline "
            f"(discover, repair, normalise, gate, audit, publish); the source "
            f"repository adds two worked use cases, ODP recommendation and "
            f"automatic ODP extraction, each with its own protocol, statistics "
            f"and caveats.\n\n"
            f"Licences: the tables, views, statistics and documentation are "
            f"CC BY 4.0. The ontology files and pattern files in the corpus and "
            f"its IRI-anonymised twin are third-party files, redistributed under "
            f"their own upstream licences; many state none. provenance.csv gives "
            f"the source and licence of every corpus file. The twin's copies are "
            f"adaptations: those of files under a share-alike licence (CC BY-SA) "
            f"or the GPL are adaptations under those licences, and a file whose "
            f"recorded licence or own licence statement (both in provenance.csv) "
            f"allows no adaptations, such as CC BY-ND or CC BY-NC-ND, is in the "
            f"corpus but not in the twin (corpus-hashed/licence_exclusions.csv "
            f"lists each one, with its licence and the reason).\n\n"
            f"A rights holder who wants a file removed can open an issue at "
            f"https://github.com/ISE-FIZKarlsruhe/ODP-Reuse/issues, naming the "
            f"file by its dataset and ontology_id."),
        "keywords": ["ontology design patterns", "ontology reuse", "benchmark",
                     "knowledge graphs", "semantic web", "OWL", "data quality",
                     "reproducibility"],
        "creators": [
            {"name": "Norouzi, Ebrahim",
             "affiliation": "FIZ Karlsruhe -- Leibniz Institute for Information "
                            "Infrastructure",
             "orcid": "0000-0002-2691-6995"},
            {"name": "Hertling, Sven",
             "affiliation": "FIZ Karlsruhe / University of Mannheim",
             "orcid": "0000-0003-0333-5888"},
            {"name": "Waitelonis, Jörg", "affiliation": "FIZ Karlsruhe",
             "orcid": "0000-0001-7192-7143"},
            {"name": "Sack, Harald",
             "affiliation": "FIZ Karlsruhe / Karlsruhe Institute of Technology",
             "orcid": "0000-0001-7069-9804"},
        ],
    }
    (rel / "zenodo.json").write_text(json.dumps(zenodo, indent=2,
                                                ensure_ascii=False) + "\n",
                                     encoding="utf-8", newline="\n")
    print(f"[OK] {rel / 'zenodo.json'}")


if __name__ == "__main__":
    main()

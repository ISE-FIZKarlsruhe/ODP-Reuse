#!/usr/bin/env python3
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
    r"This tree was built with Python (?P<python>\S+), rdflib (?P<rdflib>\S+), "
    r"pyparsing (?P<pyparsing>.+?) and libexpat (?P<libexpat>\S+) \(`pyexpat\.EXPAT_VERSION`\), "
    r"(?:without html5rdf|with html5rdf (?P<html5rdf>.+?) installed)\.")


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
        print(f"\nMANIFEST.csv: {len(man)} ontologies considered, {len(kept)} kept; "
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
        print(f"\nFAILED: {len(errors)} error(s)")
        sys.exit(1)
    print(f"OK: {len(built)} views validated, no errors"
          + (f", {len(warnings)} warning(s)" if warnings else ""))


if __name__ == "__main__":
    main()

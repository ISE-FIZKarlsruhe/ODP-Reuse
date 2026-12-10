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
  7. corpus-hashed/, if present, holds exactly the corpus's files: every RDF
     file of corpus/ has its .nt, a row in hash_failures.csv, or a row in
     licence_exclusions.csv (left out under its licence); every file below
     corpus-hashed/'s top level has its source in corpus/; no file the gate
     parsed (MANIFEST.csv) is among the failures; and every file listed in
     licence_exclusions.csv is in corpus/ and not in corpus-hashed/
  8. provenance.csv has exactly one row per MANIFEST.csv row, and every table
     in evidence/ names only released ontologies, with their released
     verdicts, and (pairs_evidence.csv) only the pairs the views release

Exits non-zero if any check fails.
"""
import csv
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


def check_hashed(hashed):
    plain = {f for f in files_under(CORPUS) if f.lower().endswith(RDF)}
    # format_map.csv, hash_failures.csv, licence_exclusions.csv and README.md sit
    # at the top level; every file below it is a hashed file
    have = {f for f in files_under(hashed) if "/" in f}
    fails = read(hashed / "hash_failures.csv") or []
    # relative to the corpus; with backslashes up to v1.4.0
    failed = {r["file"].replace(BS, "/") for r in fails}
    # files left out on purpose: their licence forbids the modified copy
    excluded = {r["path"].replace(BS, "/")
                for r in read(hashed / "licence_exclusions.csv") or []}

    def listed(f):
        return f in failed or any(x.endswith("/" + f) for x in failed)

    missing = sorted(f for f in plain
                     if hashed_name(f) not in have and not listed(f) and f not in excluded)
    extra = sorted(have - {hashed_name(f) for f in plain})
    unknown = sorted(excluded - plain)
    still = sorted(f for f in excluded & plain if hashed_name(f) in have)
    if unknown:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(unknown)} file(s) "
                      f"not in corpus/: {', '.join(unknown[:5])}")
    if still:
        errors.append(f"corpus-hashed/licence_exclusions.csv: {len(still)} file(s) left "
                      f"out under their licence are in the twin: {', '.join(still[:5])}")
    # a file the gate parsed is parseable, so the twin must hold it (MANIFEST
    # paths are relative to corpus/ from v2.0.0 on)
    man = read(HERE / "MANIFEST.csv") or []
    parsed = {r["path"].replace(BS, "/") for r in man if r.get("parsed") == "ok" and r.get("path")}
    lost = sorted(failed & parsed)
    if missing:
        errors.append(f"corpus-hashed/: {len(missing)} file(s) of corpus/ neither hashed "
                      f"nor listed in hash_failures.csv: {', '.join(missing[:5])}")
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
    print(f"corpus-hashed/: {len(have)} hashed files for {len(plain)} RDF files of corpus/, "
          f"{len(fails)} listed in hash_failures.csv, {len(excluded)} file(s) left out "
          f"under their licence (licence_exclusions.csv)")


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

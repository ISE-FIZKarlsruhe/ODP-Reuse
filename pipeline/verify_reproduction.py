#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_reproduction.py -- check that the archived corpus reproduces MANIFEST.csv.

This is the reproducibility claim the resource can actually test: not that a
re-harvest finds the same ontologies (it queries live APIs, so it cannot), but
that the archived corpus, run through the released gate, yields the released
verdicts. ``.github/workflows/reproduce.yml`` runs both checks below against the
corpus downloaded from Zenodo.

  hashes   every ontology file in the archive is byte-identical to the file the
           gate hashed (content_sha256). Cheap, covers all ontologies,
           including the few too large to re-parse on a hosted runner.

               python verify_reproduction.py hashes \\
                   --manifest ../release-iri/MANIFEST.csv --corpus ../release-iri/corpus

  compare  a re-run of build_manifest.py gives the released row for every
           ontology. ``error_detail`` and ``pattern_errors`` (the parser's
           messages, whose wording depends on the parser) are not compared;
           ``parsed`` still carries the error type and ``n_pattern_errors`` the
           number of pattern files that failed to parse. ``path`` is compared
           when the release writes it relative to the corpus
           (``<dataset>/<id>/<file>``, from v2.0.0 on); a release that wrote
           absolute paths (up to v1.4.0) named the machine that gated it, so
           its paths are not compared. Rows the re-run skipped with --max-mb
           are listed, not failed: their hash check stands in for them.

               python verify_reproduction.py compare \\
                   --release ../release-iri/MANIFEST.csv --regated out/MANIFEST.csv \\
                   --additions ../release-iri/additions

           With --additions, the re-run is gated in the order the release was
           built. Each version after v1.2.0 added ontologies and gated them
           against the ontologies already published (merge_harvest.py), so a
           new copy of a published file is a duplicate of the published row
           even when its id sorts first. Gating the whole archive at once would
           keep the smallest id instead. The replay gates the ontologies no
           additions/v*.csv lists, then each version's additions in version
           order, with merge_harvest.regate -- the code that published them.
           A row skipped for size enters the replay as its released row (its
           file is hash-verified), so the duplicates of a large file still
           point at it.

           A major version (X.0.0) changes the gate: it re-gates every row of
           the archive in exactly this order (rebuild_release.py) and adds no
           ontology, so it is the base the later versions are gated against,
           and the quarterly additions after it are replayed on top of it. An
           additions file of a major version is therefore not replayed: the
           base's own order is that of the versions before it.

           With --corrected (main's MANIFEST.csv), a released row the re-run
           does not reproduce is listed, not failed, when main already holds
           exactly the values the re-run gives: a correction made after the
           release and published with the next version. publish-release.yml
           does not publish such a change unless CHANGELOG.md states it. A row
           where main differs from the re-run as well still fails.

Both exit non-zero on any discrepancy and can append a Markdown summary to
--summary (e.g. $GITHUB_STEP_SUMMARY).
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from odpqual.gate import main_ontology_file, sha256  # noqa: E402

# The parser's messages: their wording depends on the parser, and up to v1.4.0
# they named files by absolute path. parsed and n_pattern_errors still carry
# what they report.
MACHINE_SPECIFIC = {"error_detail", "pattern_errors"}
SIZE_SKIP = "G1_parse:SizeLimitExceeded"

Key = tuple[str, str]


def load(p: Path) -> tuple[list[str], dict[Key, dict]]:
    with p.open(encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        rows = {(r["dataset"], r["ontology_id"]): r for r in rd}
        return list(rd.fieldnames or []), rows


@dataclass
class CompareResult:
    datasets: list[str]
    n_identical: int = 0
    mismatches: list[tuple[Key, list[str]]] = field(default_factory=list)
    missing: list[Key] = field(default_factory=list)
    extra: list[Key] = field(default_factory=list)
    size_skipped: list[Key] = field(default_factory=list)
    replayed: list[tuple[str, int]] = field(default_factory=list)  # (version, rows)
    corrected: list[tuple[Key, list[str]]] = field(default_factory=list)
    not_compared: list[str] = field(default_factory=lambda: sorted(MACHINE_SPECIFIC))

    @property
    def ok(self) -> bool:
        return not (self.mismatches or self.missing or self.extra)


def build_environment() -> dict:
    """What decides a verdict besides the gate's code and the files: the Python,
    rdflib and the parsers under it. rdflib reads RDF/XML through pyexpat, and
    libexpat 2.11.0 and later accept element names (XML 1.0 Fifth Edition) that
    earlier versions reject, so one file of v2.0.0 parses with one and not with
    the other. html5rdf, when installed, changes how rdflib reads rdf:HTML
    literals ("html5rdf": its version, or None when it is not installed)."""
    import importlib.metadata
    import platform
    import pyexpat

    def installed(dist: str) -> str | None:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {"python": platform.python_version(), "rdflib": installed("rdflib"),
            "pyparsing": installed("pyparsing"), "libexpat": pyexpat.EXPAT_VERSION,
            "html5rdf": installed("html5rdf"), "system": platform.system()}


def _version(name: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in name.split("."))


def is_major(version: str) -> bool:
    """X.0.0: a version that changed the gate and re-gated the whole archive."""
    parts = version.lstrip("v").split(".")
    return len(parts) == 3 and parts[0].isdigit() and parts[1:] == ["0", "0"]


def path_is_relative(r: dict) -> bool:
    """The row's path is relative to the corpus: <dataset>/<id>[/<file>]."""
    p, here = r.get("path") or "", f"{r['dataset']}/{r['ontology_id']}"
    return p == here or p.startswith(here + "/")


def not_compared(release_rows) -> set[str]:
    """Columns a re-run on another machine cannot reproduce (module doc)."""
    rows = list(release_rows)
    return MACHINE_SPECIFIC | (set() if rows and all(path_is_relative(r) for r in rows)
                               else {"path"})


def load_additions(directory: Path) -> list[tuple[str, set[Key]]]:
    """The ontologies each version added, oldest version first."""
    if not directory.is_dir():
        return []
    out = []
    for f in directory.glob("v*.csv"):
        out.append((f.stem[1:], set(load(f)[1])))
    return sorted(out, key=lambda v: _version(v[0]))


def replay(regated: dict[Key, dict], release: dict[Key, dict],
           versions: list[tuple[str, set[Key]]], min_own_entities: int = 1
           ) -> tuple[dict[Key, dict], list[tuple[str, int]]]:
    """Gate the re-run's rows in the order the release was built (module doc)."""
    import merge_harvest  # the code that published every version after the first

    rows = {k: release[k] if r.get("drop_reason", "").startswith(SIZE_SKIP) and k in release
            else r for k, r in regated.items()}
    # A major version re-gated the archive in this very order and added nothing:
    # it is the base of the versions after it, not one more step.
    versions = [(v, keys) for v, keys in versions if not is_major(v)]
    later = set().union(*(keys for _v, keys in versions))
    base = [r for k, r in rows.items() if k not in later]
    done = merge_harvest.regate(base, [], min_own_entities)
    counts = [("base", len(done))]
    for version, keys in versions:
        added = merge_harvest.regate([rows[k] for k in keys if k in rows], done, min_own_entities)
        done += added
        counts.append((version, len(added)))
    return {(r["dataset"], r["ontology_id"]): r for r in done}, counts


def compare_manifests(release: Path, regated: Path, additions: Path | None = None,
                      corrected: Path | None = None) -> CompareResult:
    rel_cols, rel = load(release)
    new_cols, raw = load(regated)
    fixed = load(corrected)[1] if corrected is not None else {}
    datasets = sorted({ds for ds, _ in raw})
    rel = {k: r for k, r in rel.items() if k[0] in set(datasets)}
    skip = not_compared(rel.values())
    cols = [c for c in rel_cols if c in set(new_cols) and c not in skip]

    res = CompareResult(datasets=datasets, not_compared=sorted(skip))
    new = raw
    if additions is not None:
        new, res.replayed = replay(raw, rel, load_additions(additions))
    res.missing = sorted(set(rel) - set(new))
    res.extra = sorted(set(new) - set(rel))
    for k in sorted(set(rel) & set(new)):
        if raw[k].get("drop_reason", "").startswith(SIZE_SKIP):
            res.size_skipped.append(k)
            continue
        diff = [c for c in cols if (rel[k].get(c) or "") != (new[k].get(c) or "")]
        if not diff:
            res.n_identical += 1
        elif k in fixed and all((fixed[k].get(c) or "") == (new[k].get(c) or "") for c in cols):
            res.corrected.append((k, diff))
        else:
            res.mismatches.append((k, diff))
    return res


@dataclass
class HashResult:
    n_verified: int = 0
    mismatched: list[Key] = field(default_factory=list)
    missing: list[Key] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.mismatched or self.missing)


def verify_hashes(manifest: Path, corpus: Path) -> HashResult:
    _cols, rows = load(manifest)
    res = HashResult()
    for (ds, oid), r in sorted(rows.items()):
        d = corpus / ds / oid
        if not d.is_dir():
            res.missing.append((ds, oid))
            continue
        main = main_ontology_file(d)
        want = r.get("content_sha256") or ""
        got = sha256(main) if main is not None else ""
        if got == want:
            res.n_verified += 1
        else:
            res.mismatched.append((ds, oid))
    return res


# ---------------------------------------------------------------- reporting

def _list(title: str, keys, limit: int = 30) -> list[str]:
    keys = list(keys)
    if not keys:
        return []
    out = [f"**{title}** ({len(keys)}):", ""]
    out += [f"- `{ds}/{oid}`" for ds, oid in keys[:limit]]
    if len(keys) > limit:
        out.append(f"- ... and {len(keys) - limit} more")
    return out + [""]


def environment_line(env: dict) -> str:
    """build_environment()'s record as a report line: "Python 3.11.18, rdflib
    7.6.0, pyparsing 3.0.9, libexpat 2.9.0, without html5rdf (Linux)"."""
    h5 = f"html5rdf {env['html5rdf']}" if env.get("html5rdf") else "without html5rdf"
    return (f"Python {env['python']}, rdflib {env['rdflib']}, pyparsing {env['pyparsing']}, "
            f"libexpat {str(env['libexpat']).removeprefix('expat_')}, {h5} ({env['system']})")


def report_compare(res: CompareResult, env: dict | None = None) -> str:
    """The Markdown report of a comparison; with ``env`` (build_environment())
    it names the versions it ran with, which a re-run in the same environment
    shares: whether a file passes G1 depends on libexpat."""
    total = (res.n_identical + len(res.mismatches) + len(res.size_skipped)
             + len(res.corrected))
    L = [f"### Gate re-run vs released MANIFEST.csv ({', '.join(res.datasets)})", "",
         f"- identical rows: **{res.n_identical} of {total}**",
         f"- skipped for size (hash-verified only): {len(res.size_skipped)}"]
    if env:
        L.append(f"- compared with {environment_line(env)}; G1 depends on libexpat "
                 f"(README, *Parser version*)")
    if res.corrected:
        L.append(f"- corrected on main since this release, as the re-run gives them: "
                 f"{len(res.corrected)}")
    L += [f"- differing: {len(res.mismatches)} | missing from re-run: {len(res.missing)} | "
          f"not in release: {len(res.extra)}", ""]
    if res.replayed:
        steps = ", then ".join(f"{n} {'first' if v == 'base' else 'added in v' + v}"
                               for v, n in res.replayed)
        L += [f"Gated in version order, as the release was built: {steps}.", ""]
    L += ["Not compared: " + ", ".join(f"`{c}`" for c in res.not_compared)
          + " (parser messages" + ("; this release's paths name the machine that gated it"
                                   if "path" in res.not_compared else "") + ").", ""]
    if res.mismatches:
        L += ["**Differing rows** (first 30):", ""]
        L += [f"- `{ds}/{oid}`: {', '.join(cols)}" for (ds, oid), cols in res.mismatches[:30]]
        L.append("")
    if res.corrected:
        L += ["**Corrected on main since this release** (first 30). The released value "
              "was wrong; main's MANIFEST.csv holds the value the re-run gives, and the "
              "next version publishes it (CHANGELOG.md):", ""]
        L += [f"- `{ds}/{oid}`: {', '.join(cols)}" for (ds, oid), cols in res.corrected[:30]]
        L.append("")
    L += _list("Skipped for size", res.size_skipped)
    L += _list("Missing from re-run", res.missing)
    L += _list("Not in release", res.extra)
    L.append("**PASS**" if res.ok else "**FAIL**")
    return "\n".join(L) + "\n"


def report_hashes(res: HashResult, n_rows: int) -> str:
    L = ["### Archived corpus vs content_sha256", "",
         f"- byte-identical ontology files: **{res.n_verified} of {n_rows}**",
         f"- altered: {len(res.mismatched)} | missing from archive: {len(res.missing)}", ""]
    L += _list("Altered", res.mismatched)
    L += _list("Missing from archive", res.missing)
    L.append("**PASS**" if res.ok else "**FAIL**")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hashes")
    h.add_argument("--manifest", required=True, type=Path)
    h.add_argument("--corpus", required=True, type=Path,
                   help="release layout: <corpus>/<dataset>/<ontology_id>/")
    c = sub.add_parser("compare")
    c.add_argument("--release", required=True, type=Path)
    c.add_argument("--regated", required=True, type=Path)
    c.add_argument("--additions", type=Path,
                   help="the release's additions/ directory: replay the versions in "
                        "order (see above); absent directory = gate all at once")
    c.add_argument("--corrected", type=Path,
                   help="main's MANIFEST.csv: a released row that differs from the re-run "
                        "is listed, not failed, when main holds exactly the re-run's values")
    for p in (h, c):
        p.add_argument("--summary", type=Path, help="append the Markdown report here")
    a = ap.parse_args(argv)

    if a.cmd == "hashes":
        res = verify_hashes(a.manifest, a.corpus)
        text = report_hashes(res, len(load(a.manifest)[1]))
    else:
        res = compare_manifests(a.release, a.regated, a.additions, a.corrected)
        text = report_compare(res, build_environment())
    print(text)
    if a.summary:
        with a.summary.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    sys.exit(0 if res.ok else 1)


if __name__ == "__main__":
    main()

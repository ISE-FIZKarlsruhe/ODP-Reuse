#!/usr/bin/env python3
"""
build_provenance.py -- where every released ontology file came from, and its licence.

Review item M11. One row per MANIFEST row (provenance.csv):

  GitHub      The download that wrote the file. The original build (v1.0.0-
              v1.2.0, 1,887 ids) logged it in github_dataset/download_log.csv;
              each monthly harvest logs the ids it added (v1.3.0, v1.4.0) in
              its run's artifact, which GitHub deletes after a while -- hence
              this file. One folder can be written by several URLs (one per
              pattern the file matched, or two files with the same name): the
              builder kept the last, and the logged byte count picks it out.
              The URL is a commit-pinned blob URL.
  Paper & Repo, DOS-DP
              No download was recorded: the source is the version IRI, else
              the ontology IRI, the file declares. A row added to a published
              release from a reviewed list of downloads (stage_pr_additions.py;
              v2.1.0 on) records that download instead (--pr-sources: source_basis
              download_list, content_check against the listed sha256).

content_check: sha256 (the bytes equal those of the source snapshot -- the
original build's github_dataset.zip, the P&R zip, or the harvest's own
manifest -- and, for GitHub, the logged download size), size (only the logged
size matches), modified (the file differs from every logged download: it was
converted after downloading), no_file (the corpus holds no ontology file for the
row: its download failed, and the gate drops it at G1), unverified.

retrieved_at: a harvest's download step (UTC date); for the original build,
--original-date, the date of its snapshot (github_dataset.zip, every entry
2025-10-30), so the download happened on or before it; for P&R/DOS-DP, the
date of the collection snapshot's entry with the file's bytes (its file's
modification time when the zip was made: the file was saved by then), the
folder's latest entry if the file was changed since, a later snapshot's entry
if the collection lacks the folder, "" if no snapshot has the bytes.

Licence: the repository's, from the GitHub API (gh api repos/<owner>/<repo>,
one call per repository, cached in --licence-cache); where it has none or is
gone, the licence the file declares in its first 256 KB (dcterms:license and
the like, mapped to SPDX); "NONE" when neither states one, "NOASSERTION" when
undetermined.

    python pipeline/build_provenance.py --release release-iri --corpus <corpus root> \\
        --original-log <MultiSource_server>/github_dataset/download_log.csv --original-date 2025-10-30 \\
        [--original-snapshot github_dataset.zip] [--pr-snapshot Ontologies_reusingODPs.zip ...] \\
        --harvest v1.3.0 42466505380 2026-11-08 <harvest-1 artifact dir> \\
        --harvest v1.4.0 46741498180 2026-12-01 <harvest-2 artifact dir> \\
        --licence-cache licences.json [--fetch-licences] --out release-iri/provenance.csv

A quarterly version only adds rows, and the logs and snapshots the earlier rows
came from are not on the runner. --previous keeps every row of the released
provenance.csv as it is (a row whose ontology the MANIFEST no longer lists is
left out) and builds rows only for the MANIFEST rows it lacks; --harvest-added
names the harvest that added them by merge_harvest.py's added.csv, before the
version has a number. --corpus then needs only the added ontologies, and
--fetch-licences asks the API only about repositories not in the cache
(harvest.yml does this, with a read-only token):

    python pipeline/build_provenance.py --release release-iri --corpus harvest/corpus-additions \\
        --previous release-iri/provenance.csv \\
        --harvest-added harvest/merge/added.csv <run id> <date> harvest \\
        --licence-cache pipeline/out/provenance/licences.json --fetch-licences \\
        --out release-iri/provenance.csv
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse

RDF_SUFFIXES = (".owl", ".ttl", ".rdf", ".xml", ".n3", ".nt", ".trig", ".jsonld")
HEADER_BYTES = 256 * 1024
COLUMNS = ["dataset", "ontology_id", "source_kind", "repository", "source_url", "commit_sha",
           "path_in_repo", "retrieved_at", "harvest_run", "license_spdx", "license_source",
           "source_basis", "content_check", "license_in_file"]
KIND = {"noOBO": "paper_and_repository", "OBO": "dosdp_obo"}
RX_GITHUB = re.compile(r"^https?://(?:github\.com/([^/]+)/([^/]+)/blob|raw\.githubusercontent\.com/([^/]+)/([^/]+))/([^/]+)/(.+)$")
RX_SIZE = re.compile(r"^downloaded \((\d+) bytes\)")
RX_LICENCE = re.compile(
    r"""<(?:[\w.\-]+:)?licen[cs]e\b[^>]*?rdf:resource\s*=\s*["']([^"']+)["']"""             # RDF/XML resource
    r"""|<(?:[\w.\-]+:)?licen[cs]e\b(?:\s[^>]*?)?(?<!/)>\s*([^<\s][^<]*?)\s*<"""              # RDF/XML text
    r"""|(?:\b[\w.\-]*:licen[cs]e\b|<[^>\s]*[/#]licen[cs]e>)\s+(?:<([^>\s]+)>|"([^"]+)")"""   # Turtle, functional
    r"""|<AnnotationProperty\s+(?:abbreviatedIRI|IRI)\s*=\s*["'][^"']*licen[cs]e["']\s*/>\s*"""
    r"""<(?:Literal|IRI)\b[^>]*>\s*([^<\s][^<]*?)\s*<""", re.I)                               # OWL/XML
RX_CC_SHORT = re.compile(r"\b(?:cc|creative\s+commons)[\s\-]+(by(?:[\s\-]+(?:sa|nc|nd)\b)*)[\s\-]+(\d)(?:\.(\d))?")
RX_CC_WORDS = re.compile(r"creative\s+commons\s+attribution((?:[\s\-]+(?:non[\s\-]?commercial|share[\s\-]?alike|"
                         r"no[\s\-]?deriv(?:ative)?s))*)[\s\-]+(\d)\.(\d)")
RX_ONTOLOGY = re.compile(
    r"""<(?:owl:)?Ontology\b[^>]*?rdf:about\s*=\s*["']([^"']*)["']"""                   # RDF/XML, owl: or default ns
    r"""|rdf:about\s*=\s*["']([^"']+)["']\s*>\s*<rdf:type\s+rdf:resource\s*=\s*["'][^"']*[#;]Ontology["']"""
    r"""|<([^>\s]+)>\s+(?:a|rdf:type)\s+owl:Ontology"""                                 # Turtle
    r"""|\bontologyIRI\s*=\s*["']([^"']+)["']|\bOntology\(\s*<([^>\s]+)>""")           # OWL/XML, functional
RX_BASE = re.compile(r"""xml:base\s*=\s*["']([^"']+)["']""")
RX_VERSION = re.compile(r"""owl:versionIRI\s+rdf:resource\s*=\s*["']([^"']+)["']|owl:versionIRI\s+<([^>\s]+)>"""
                        r"""|\bversionIRI\s*=\s*["']([^"']+)["']|\bOntology\(\s*<[^>\s]+>\s*<([^>\s]+)>""")
SPDX_TABLE = (("creativecommons.org/publicdomain/zero/1.0", "CC0-1.0"), ("opensource.org/licenses/mit", "MIT"),
              ("apache.org/licenses/license-2.0", "Apache-2.0"), ("licence/apache_2_0", "Apache-2.0"),
              ("licences/a21_ccby40", "CC-BY-4.0"), ("licences/a31_ccbysa40", "CC-BY-SA-4.0"),
              ("rdflicense/cc-by4.0", "CC-BY-4.0"), ("opendatacommons.org/licenses/by/1", "ODC-By-1.0"),
              ("opendatacommons.org/licenses/odbl", "ODbL-1.0"),
              ("w3.org/consortium/legal/2015/copyright-software-and-document", "W3C-20150513"),
              ("w3.org/consortium/legal/2002/copyright-software-20021231", "W3C"),
              ("omg.org/techprocess/ab/specificationmetadata/mitlicense", "MIT"))


def sha256_file(path, opener=open) -> str:
    h = hashlib.sha256()
    with opener(path, "r" if opener is not open else "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_label(label: str) -> str:
    """Exactly MultiSource/build_github_dataset.py::sanitize_label (which imports requests)."""
    s = (label or "").strip().replace("/", "_").replace("\\", "_")
    s = re.sub(r"[^A-Za-z0-9._+\-]", "_", s)
    return re.sub(r"_+", "_", s).strip("_.") or "unknown"


def builder_id(match_label: str, url: str) -> str:
    """The folder the GitHub builder writes a search hit to: owner_repo_<file stem>, both sanitised."""
    stem = os.path.splitext(os.path.basename((urlparse(url).path or url).rstrip("/")))[0]
    return f"{sanitize_label(match_label)}_{sanitize_label(stem or 'unknown')}"


def spdx_of(value: str) -> str:
    """The SPDX id of a licence URL or name ("CC BY-SA 4.0"), or "" if it is not one we recognise."""
    u = value.strip().lower().rstrip("/")
    m = re.search(r"creativecommons\.org/licenses/([a-z\-]+)/(\d)(?:\.(\d))?", u)
    if m:
        return f"CC-{m.group(1).upper()}-{m.group(2)}.{m.group(3) or '0'}"
    m = re.search(r"spdx\.org/licenses/([\w.\-+]+?)(?:\.html|\.json)?$", value.strip().rstrip("/"))
    if m:
        return m.group(1)
    hit = next((spdx for key, spdx in SPDX_TABLE if key in u), "")
    if hit or "/" in u:                              # a URL we do not know names no licence
        return hit
    m = RX_CC_SHORT.search(u)
    if m:
        terms = "-".join(m.group(1).replace("-", " ").split()).upper()
        return f"CC-{terms}-{m.group(2)}.{m.group(3) or '0'}"
    m = RX_CC_WORDS.search(u)
    if m:
        terms = "".join("-" + {"n": "NC", "s": "SA"}.get(w[0], "ND")
                        for w in re.findall(r"non[\s\-]?commercial|share[\s\-]?alike|no[\s\-]?deriv\w*", m.group(1)))
        return f"CC-BY{terms}-{m.group(2)}.{m.group(3)}"
    if re.search(r"\bcc[\s\-]?(?:0|zero)\b", u):
        return "CC0-1.0"
    if re.search(r"\bapache\b[\w\s,\-]*?\b2(?:\.0)?\b", u):
        return "Apache-2.0"
    return "MIT" if re.search(r"\bmit\b", u) else ""


def licence_in_text(text: str) -> tuple[str, str]:
    """(SPDX id or "", the URL or name it gives) of the first licence statement
    (dcterms:license, cc:license, ...): a resource, or a literal in RDF/XML,
    Turtle, OWL/XML or functional syntax. Declaring the property is no statement."""
    m = RX_LICENCE.search(text)
    if not m:
        return "", ""
    value = " ".join(next(g for g in m.groups() if g).split())[:200]
    return spdx_of(value), value


def header(path) -> str:
    with open(path, "rb") as fh:
        return fh.read(HEADER_BYTES).decode("utf-8", "ignore")


def first_iri(rx, text: str, base: str = "") -> str:
    """The first web IRI rx captures; an empty or "#" one is the document's xml:base."""
    for m in rx.finditer(text):
        iri = next(g for g in m.groups() if g is not None)
        iri = base if iri in ("", "#") else iri
        if iri.lower().startswith(("http://", "https://")):
            return iri
    return ""


def ontology_iri_in_text(text: str) -> str:
    """The ontology IRI a file's header declares (owl:Ontology), "" if none is found."""
    base = RX_BASE.search(text)
    return first_iri(RX_ONTOLOGY, text, base.group(1) if base else "")


def github_parts(url: str) -> tuple[str, str, str]:
    """(owner/repo, commit SHA or "", path) of a GitHub blob or raw URL."""
    m = RX_GITHUB.match(url or "")
    if not m:
        return "", "", ""
    owner, repo = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    ref = m.group(5)
    return f"{owner}/{repo}", ref if re.fullmatch(r"[0-9a-f]{40}", ref) else "", unquote(m.group(6))


def read_log(path) -> dict:
    """{ontology id: [(url, owner/repo, size of a fresh download or None, status)]} in log order."""
    out = defaultdict(list)
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            m = RX_SIZE.match(r.get("message") or "")
            out[r["sanitized_label"]].append((r["url"], r["match_label"], int(m.group(1)) if m else None,
                                              r["status"]))
    return out


def choose(entries: list, size) -> tuple:
    """(url, repo, check, basis): the last fresh download whose size equals the
    archived file's, else the last one that downloaded, else the last attempt."""
    fresh = [e for e in entries if e[3] == "ok" and e[2] is not None]
    hit = [e for e in fresh if size is not None and e[2] == size]
    if hit:
        return hit[-1][0], hit[-1][1], "size", "download_log"
    if fresh:
        return fresh[-1][0], fresh[-1][1], "modified" if size is not None else "no_file", "download_log"
    ok = [e for e in entries if e[3] == "ok"]
    if ok:
        return ok[-1][0], ok[-1][1], "unverified" if size is not None else "no_file", "download_log"
    return entries[-1][0], entries[-1][1], "no_file" if size is None else "unverified", "download_log_failed"


def snapshot_index(path, sizes: dict) -> dict:
    """{folder: {"shas": {sha256: member date}, "date": latest member date}} of a
    dataset zip's files (.../<folder>/<file>, pattern files left out). A member's
    date is its file's modification time when the zip was made. Only a member as
    large as the corpus file can equal it, so only those are hashed (streamed: the
    zips hold files of up to 1.1 GB)."""
    out = defaultdict(lambda: {"shas": {}, "date": ""})
    if not path:
        return out
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            parts = i.filename.rstrip("/").split("/")
            if i.is_dir() or len(parts) < 3 or parts[-2] == "patterns":
                continue
            folder, date = out[parts[-2]], "%04d-%02d-%02d" % i.date_time[:3]
            folder["date"] = max(folder["date"], date)
            if i.file_size == sizes.get(parts[-2]):
                folder["shas"][sha256_file(i, z.open)] = date
    return out


def fetch_repository(repo: str) -> dict:
    """One read-only GitHub API call (gh api repos/<owner>/<repo>)."""
    p = subprocess.run(["gh", "api", f"repos/{repo}"], capture_output=True, text=True, encoding="utf-8")
    when = dt.date.today().isoformat()
    if p.returncode != 0:
        status = next((int(c) for c in re.findall(r"HTTP (\d{3})", p.stderr)), 0)
        return {"status": status, "fetched": when}
    d = json.loads(p.stdout)
    lic = d.get("license") or {}
    return {"status": 200, "full_name": d.get("full_name"), "license_spdx": lic.get("spdx_id"),
            "license_name": lic.get("name"), "archived": d.get("archived"), "fetched": when}


def licence(dataset: str, api, in_file: tuple) -> tuple[str, str]:
    spdx, url = in_file
    from_file = (spdx or "NOASSERTION", "file_header") if url else None
    if dataset != "github":
        return from_file or ("NOASSERTION", "none_in_file")
    if api is None:
        return "NOASSERTION", "github_repository_not_fetched"
    if api.get("status") != 200:
        return from_file or ("NOASSERTION", "github_repository_unavailable")
    if api.get("license_spdx") and api["license_spdx"] != "NOASSERTION":
        return api["license_spdx"], "github_repository"
    if from_file:
        return from_file
    return ("NOASSERTION", "github_repository_unrecognised") if api.get("license_spdx") else ("NONE", "none_found")


def read_rows(path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main_file(d: Path, oid: str):
    """The ontology file of the folder ``d``: the one named after the folder,
    else the first RDF file; None if there is none. Files are taken in the
    gate's order (odpqual.gate.name_order: names compared case-insensitively,
    ties by the name), so that the choice is the same on every OS."""
    files = sorted((p for p in d.iterdir() if p.is_file() and p.suffix.lower() in RDF_SUFFIXES),
                   key=lambda p: (p.name.lower(), p.name)) if d.is_dir() else []
    return next((p for p in files if p.stem == oid), files[0] if files else None)


def build(a, skip=frozenset()) -> list[dict]:
    """Rows for the MANIFEST rows whose (dataset, ontology_id) is not in ``skip``."""
    rel = Path(a.release)
    manifest = [m for m in read_rows(rel / "MANIFEST.csv") if (m["dataset"], m["ontology_id"]) not in skip]
    added = {}
    harvests = ([(rel / "additions" / f"{version}.csv", run, date, folder)
                 for version, run, date, folder in a.harvest]
                + [tuple(h) for h in getattr(a, "harvest_added", None) or []])
    for p, run, date, folder in harvests:
        ids = [r["ontology_id"] for r in read_rows(p) if r["dataset"] == "github"]
        shas = {r["ontology_id"]: r["content_sha256"] for r in read_rows(Path(folder) / "out" / "MANIFEST.csv")}
        log = read_log(Path(folder) / "github_dataset" / "download_log.csv")
        added.update({i: (run, date, log, shas) for i in ids})
    original = read_log(a.original_log) if a.original_log else {}
    mains = {}
    for m in manifest:
        main = main_file(Path(a.corpus) / m["dataset"] / m["ontology_id"], m["ontology_id"])
        mains[m["dataset"], m["ontology_id"]] = main if main is not None and m["content_sha256"] else None
    sizes = lambda github: {oid: p.stat().st_size for (ds, oid), p in mains.items()  # noqa: E731
                            if p is not None and (ds == "github") == github}
    github_snap = snapshot_index(a.original_snapshot, sizes(True))
    pr_snaps = [snapshot_index(z, sizes(False)) for z in a.pr_snapshot]
    pr_sources = {(r["dataset"], r["ontology_id"]): {"url": r["url"].strip(),
                                                    "sha256": r["sha256"].strip().lower()}
                  for p in getattr(a, "pr_sources", None) or [] for r in read_rows(p)}
    rows = []
    for m in manifest:
        ds, oid = m["dataset"], m["ontology_id"]
        main = mains[ds, oid]
        size = main.stat().st_size if main is not None else None
        text = header(main) if main is not None else ""
        row = {"dataset": ds, "ontology_id": oid, "source_kind": KIND.get(ds, ""), "harvest_run": "", "retrieved_at": ""}
        lic_file = licence_in_text(text)
        if ds == "github":
            run, date, log, shas = added.get(oid, ("", a.original_date or "", original, {}))
            entries = log.get(oid, [])
            if not entries:
                rows.append({**row, "source_basis": "", "content_check": "unverified" if size else "no_file",
                             "_repo": "", "_lic": lic_file})
                continue
            url, repo, check, basis = choose(entries, size)
            confirmed = (shas.get(oid) == m["content_sha256"] if run
                         else oid in github_snap and m["content_sha256"] in github_snap[oid]["shas"])
            if check == "size" and confirmed:
                check = "sha256"
            repository, commit, path = github_parts(url)
            row.update(source_kind="github_search_harvest" if run else "github_search_original",
                       repository=repository or repo, source_url=url, commit_sha=commit, path_in_repo=path,
                       retrieved_at=date, harvest_run=run, source_basis=basis, content_check=check)
        else:
            # the first snapshot is the collection: a file it holds under other bytes was changed since
            # (converted, say); one it lacks is checked against the later snapshots
            sha, first = m["content_sha256"], pr_snaps[0] if pr_snaps else {}
            if oid in first:
                check = "sha256" if sha in first[oid]["shas"] else "modified"
                when = first[oid]["shas"].get(sha, first[oid]["date"])
            else:
                when = next((idx[oid]["shas"][sha] for idx in pr_snaps[1:]
                             if oid in idx and sha in idx[oid]["shas"]), "")
                check = "sha256" if when else ("unverified" if size else "no_file")
            listed = pr_sources.get((ds, oid))
            if listed:
                # fetched by stage_pr_additions.py from a reviewed, commit-pinned download
                url, basis = listed["url"], "download_list"
                if main is not None:
                    check = "sha256" if sha and sha == listed["sha256"] else "modified"
            else:
                declared = next((i for i in m.get("declared_iris", "").split(";") if i.startswith("http")), "")
                version = first_iri(RX_VERSION, text)
                url = version or declared or ontology_iri_in_text(text)
                basis = ("version_iri" if version else "ontology_iri") if url else ""
            repository, commit, path = github_parts(url)
            row.update(repository=repository, source_url=url, commit_sha=commit, path_in_repo=path, retrieved_at=when,
                       source_basis=basis, content_check=check)
        rows.append({**row, "_repo": row.get("repository", ""), "_lic": lic_file})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="folder with MANIFEST.csv and additions/")
    ap.add_argument("--corpus", required=True, help="root with <dataset>/<ontology_id>/")
    ap.add_argument("--original-log", help="the original build's download_log.csv (required without --previous)")
    ap.add_argument("--original-date", help="date of the original build's snapshot (required without --previous)")
    ap.add_argument("--original-snapshot", default=None, help="github_dataset.zip of the original build")
    ap.add_argument("--pr-snapshot", action="append", default=[], metavar="ZIP",
                    help="an Ontologies_reusingODPs.zip (Paper & Repo, DOS-DP), oldest first: "
                         "the first is the collection")
    ap.add_argument("--harvest", nargs=4, action="append", default=[], metavar=("VERSION", "RUN", "DATE", "DIR"),
                    help="a harvest: the version it added, its run id, the date of its download step, "
                         "and its artifact folder (github_dataset/download_log.csv, out/MANIFEST.csv)")
    ap.add_argument("--harvest-added", nargs=4, action="append", default=[], metavar=("CSV", "RUN", "DATE", "DIR"),
                    help="a harvest not yet published as a version: merge_harvest.py's added.csv, then as "
                         "--harvest")
    ap.add_argument("--pr-sources", action="append", default=[], metavar="CSV",
                    help="a list of Paper & Repository / DOS-DP downloads (stage_pr_additions.py: dataset, "
                         "ontology_id, url, sha256): a listed row's source is its download "
                         "(source_basis download_list), checked against the listed sha256")
    ap.add_argument("--previous", help="the released provenance.csv: its rows are kept as they are, and "
                                       "only MANIFEST rows it lacks are built")
    ap.add_argument("--licence-cache", required=True, help="JSON: owner/repo -> GitHub API answer")
    ap.add_argument("--fetch-licences", action="store_true", help="ask the GitHub API for uncached repositories")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.previous and not (a.original_log and a.original_date):
        ap.error("--original-log and --original-date are required without --previous")
    keys = {(m["dataset"], m["ontology_id"]) for m in read_rows(Path(a.release) / "MANIFEST.csv")}
    released = read_rows(a.previous) if a.previous else []
    kept = [r for r in released if (r["dataset"], r["ontology_id"]) in keys]
    rows = build(a, skip=frozenset((r["dataset"], r["ontology_id"]) for r in kept))
    cache_path = Path(a.licence_cache)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    repos = sorted({r["_repo"] for r in rows if r["_repo"]})
    if a.fetch_licences:
        for repo in repos:
            if repo not in cache:
                answer = fetch_repository(repo)
                if answer.get("status") in (200, 404, 451):    # rate limits and errors are asked again
                    cache[repo] = answer
                    cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    for r in rows:
        repo = r.pop("_repo")
        r["license_spdx"], r["license_source"] = licence(r["dataset"], cache.get(repo) if r["dataset"] == "github" else None,
                                                         r["_lic"])
        spdx, url = r.pop("_lic")
        r["license_in_file"] = spdx or url             # an unmapped statement is kept as the URL it gives
    if a.previous:
        print(f"{len(kept)} rows kept from {a.previous}, {len(rows)} built, "
              f"{len(released) - len(kept)} left out (no longer in MANIFEST.csv)")
        rows = kept + rows
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["dataset"], r["ontology_id"])))
    coverage = {ds: {c: sum(1 for r in rows if r["dataset"] == ds and r.get(c)) for c in COLUMNS[2:]}
                | {"rows": sum(1 for r in rows if r["dataset"] == ds)} for ds in sorted({r["dataset"] for r in rows})}
    print(json.dumps({"rows": len(rows), "repositories": len(repos), "coverage": coverage,
                      "content_check": Counter(f"{r['dataset']}|{r['content_check']}" for r in rows),
                      "license_source": Counter(f"{r['dataset']}|{r['license_source']}" for r in rows)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

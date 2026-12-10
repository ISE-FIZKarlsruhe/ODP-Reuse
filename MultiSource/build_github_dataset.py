#!/usr/bin/env python3
"""Download every GitHub hit of the discovery CSV and attach its pattern's file.

The attached file is the library file that DECLARES the searched pattern IRI as
its ontology IRI (pattern_files.py); up to v1.4.0 it was the shortest file whose
text merely mentioned the IRI, which attached examples and importing patterns
(AgentRole/ex1.owl, Bag/bag.owl) in place of the pattern.

It is saved as patterns/<label><suffix>. Two IRIs searched under one label can
resolve to different files (a quarterly harvest searches the library's HEAD), and
two labels can differ only in case (one file name on Windows and macOS): the
first file keeps the label's name and a different one is kept beside it as
<label>-<8 hex digits of the IRI's sha256><suffix> (attach_pattern_file). Up to
v2.0.0 the second copy overwrote the first without a word.
"""
import argparse, csv, hashlib, os, re, shutil, sys, time
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse
import requests

from pattern_files import build_library_index, norm_iri, select_pattern_file

UA = "odp-github-dataset/1.1"
TIMEOUT = 60
RETRY = 3
SLEEP_BETWEEN = 0.8
RAW_HOST = "raw.githubusercontent.com"

def log(msg: str):
    print(msg, file=sys.stderr, flush=True)

def sanitize_label(label: str) -> str:
    s = (label or "").strip().replace("/", "_").replace("\\", "_")
    s = re.sub(r"[^A-Za-z0-9._+\-]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_.")
    return s or "unknown"

def guess_ext(url_path: str, details: str) -> str:
    for s in (url_path, details or ""):
        m = re.search(r'\.([A-Za-z0-9]{2,6})(?:$|[?#])', s)
        if m:
            ext = m.group(1).lower()
            if ext in ("owl", "ttl", "rdf", "xml", "nt", "trig"):
                return "." + ext
    return ".owl"

def github_blob_to_raw(u: str) -> Optional[str]:
    m = re.match(r"^https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.*)$", u)
    if m:
        owner, repo, ref, path = m.groups()
        return f"https://{RAW_HOST}/{owner}/{repo}/{ref}/{path}"
    return None

def ensure_unique_path(base: Path) -> Path:
    if not base.exists():
        return base
    stem, suffix, parent = base.stem, base.suffix, base.parent
    i = 2
    while True:
        cand = parent / f"{stem}-{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1

def iri_tag(iri: str) -> str:
    """8 hex digits of the sha256 of the normalised IRI: the same IRI always
    gets the same tag, whatever the order of the discovery file."""
    return hashlib.sha256(norm_iri(iri).encode("utf-8")).hexdigest()[:8]


def attach_pattern_file(hit: Path, patt_dir: Path, label: str, iri: str) -> Tuple[str, str]:
    """Copy the pattern file ``hit`` into ``patt_dir``; return (its name there, a note).

    The name is <label><suffix>. If another row of the same ontology already put
    a DIFFERENT file under that name -- compared case-insensitively, as Windows
    and macOS compare names -- this one is kept beside it as
    <label>-<iri_tag(iri)><suffix> and the note says so ("label_collision").
    A file already there with the same bytes is not copied again.

    Why keep both rather than stop: the harvest runs unattended every quarter,
    and the clash comes from a third-party library the run cannot change.
    Stopping would lose the whole quarter's harvest for one label; overwriting
    (up to v2.0.0) silently measured one IRI's ontology against another IRI's
    file. Both files are kept under names that the same IRI always gets, the
    gate sees two patterns, and download_log.csv names the clash.
    """
    patt_dir.mkdir(parents=True, exist_ok=True)
    suffix = hit.suffix.lower() or ".owl"
    plain = f"{sanitize_label(label)}{suffix}"
    present = {p.name.casefold(): p for p in patt_dir.iterdir() if p.is_file()}
    data = hit.read_bytes()
    there = present.get(plain.casefold())
    if there is None:
        shutil.copy2(hit, patt_dir / plain)
        return plain, ""
    if there.read_bytes() == data:
        return there.name, ""
    alt = f"{sanitize_label(label)}-{iri_tag(iri)}{suffix}"
    note = f"label_collision: {there.name} holds another file; attached as {alt}"
    other = present.get(alt.casefold())
    if other is not None:
        if other.read_bytes() == data:
            return other.name, note
        raise RuntimeError(f"{alt} already holds another file")   # an 8-digit tag clash
    shutil.copy2(hit, patt_dir / alt)
    return alt, note


def download_file(url: str, out_path: Path) -> Tuple[bool, str, Optional[str]]:
    session = requests.Session()
    session.headers.update({"User-Agent": UA})
    u = github_blob_to_raw(url) or url
    last_err = ""
    for attempt in range(1, RETRY + 1):
        try:
            r = session.get(u, timeout=TIMEOUT, allow_redirects=True)
            if r.status_code in (429, 403):
                last_err = f"{r.status_code} {r.reason}"
                time.sleep(2 * attempt); continue
            if r.status_code != 200:
                last_err = f"{r.status_code} {r.reason}"
                time.sleep(attempt); continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(r.content)
            return True, f"downloaded ({len(r.content)} bytes)", str(out_path)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(attempt)
    return False, last_err, None

# Owners whose files are never harvested, each with its reason (owner,reason).
EXCLUDED_OWNERS_CSV = Path(__file__).resolve().with_name("excluded_owners.csv")
RX_GITHUB_OWNER = re.compile(
    r"^https?://(?:www\.)?(?:github\.com|raw\.githubusercontent\.com)/([^/?#]+)/", re.I)


def github_owner(url: str) -> Optional[str]:
    """The owner in a github.com/<owner>/... or raw.githubusercontent.com/<owner>/... URL."""
    m = RX_GITHUB_OWNER.match((url or "").strip())
    return m.group(1) if m else None


def load_excluded_owners(path: Path = EXCLUDED_OWNERS_CSV) -> dict:
    """{owner, lower case: reason}. GitHub owner names are case-insensitive."""
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["owner"].strip().casefold(): (r.get("reason") or "").strip()
                for r in csv.DictReader(fh) if (r.get("owner") or "").strip()}


def rows_from_excluded_owners(rows, owners: Optional[dict] = None) -> list:
    """The GitHub rows (of MANIFEST.csv, say) whose files come from an excluded owner.

    A folder is named sanitize_label("<owner>/<repo>") + "_" + file stem, and a
    GitHub owner name holds only letters, digits and hyphens, so the owner is the
    ontology_id up to its first underscore.
    """
    owners = load_excluded_owners() if owners is None else owners
    owners = {o.casefold() for o in owners}
    return [r for r in rows
            if r.get("dataset") == "github" and "_" in r["ontology_id"]
            and r["ontology_id"].split("_", 1)[0].casefold() in owners]


def url_filename_stem(url_or_path: str, fallback: str = "unknown") -> str:
    p = urlparse(url_or_path).path or url_or_path
    name = os.path.basename(p.rstrip("/")) or ""
    if not name:
        return fallback
    stem, _ = os.path.splitext(name)
    return sanitize_label(stem or fallback)

def main():
    ap = argparse.ArgumentParser(description="Build local dataset from GitHub reuse CSV.")
    ap.add_argument("--csv", required=True, help="Path to report/github.csv")
    ap.add_argument("--out-dir", default="github_dataset", help="Root output directory")
    ap.add_argument("--patterns-repo", required=True, help="Local patterns-repository path")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--excluded-owners", type=Path, default=EXCLUDED_OWNERS_CSV,
                    help="CSV (owner,reason) of GitHub owners whose files are skipped")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_root = Path(args.out_dir)
    patt_repo = Path(args.patterns_repo)
    if not csv_path.is_file():
        log(f"[!] CSV not found: {csv_path}"); sys.exit(1)
    out_root.mkdir(parents=True, exist_ok=True)

    # The same ontology file is listed once per pattern it matched (4,828 rows,
    # 2,881 files in the release harvest), and every row needs a pattern lookup:
    # index the pattern repository once and download each file once.
    pattern_index = build_library_index([patt_repo])
    excluded = load_excluded_owners(args.excluded_owners)
    downloaded: dict = {}   # url -> (msg, saved_path) for successful downloads

    log_path = out_root / "download_log.csv"
    with open(csv_path, newline="", encoding="utf-8") as fin, \
         open(log_path, "w", newline="", encoding="utf-8") as flog:

        reader = csv.DictReader(fin)
        logwriter = csv.DictWriter(flog, fieldnames=[
            "pattern_label","pattern_iri","match_label","sanitized_label",
            "url","saved_as","pattern_files_copied","status","message"
        ])
        logwriter.writeheader()

        n = 0
        for row in reader:
            if (row.get("source") or "").lower() != "github":
                continue

            pattern_label = (row.get("pattern_label") or "").strip()
            pattern_iri   = (row.get("pattern_iri") or "").strip()
            match_label   = (row.get("match_label") or "").strip()
            url           = (row.get("url") or "").strip()
            details       = (row.get("details") or "").strip()
            if not url:
                continue

            # --- SKIP files from an excluded owner (excluded_owners.csv)
            owner = github_owner(url)
            if owner and owner.casefold() in excluded:
                log(f"[SKIP] excluded owner {owner} ({excluded[owner.casefold()]}) → skipping {url}")
                continue

            # --- Build directory name and file stem
            match_part   = sanitize_label(match_label)
            file_stem    = url_filename_stem(url, fallback="unknown")

            # --- SKIP if <url filename stem> == <pattern_label> (case-insensitive)
            if file_stem.lower() == sanitize_label(pattern_label).lower():
                log(f"[SKIP] pattern_label == ontology stem ({pattern_label}) → skipping {url}")
                continue

            folder_name  = f"{match_part}_{file_stem}"
            repo_dir     = out_root / folder_name
            patt_dir     = repo_dir / "patterns"
            repo_dir.mkdir(parents=True, exist_ok=True)
            patt_dir.mkdir(parents=True, exist_ok=True)

            # --- Download ontology file (once per URL; a failed one is retried)
            ext = guess_ext(url, details)
            target = repo_dir / f"{folder_name}{ext}"
            fresh = url not in downloaded
            if fresh:
                ok, msg, saved_path = download_file(url, target)
                if ok:
                    downloaded[url] = (msg, saved_path)
            else:
                ok = True
                msg, saved_path = downloaded[url]
                msg = f"already downloaded this run | {msg}"

            # --- Copy the pattern's file: the library file declaring the IRI
            copied = 0
            hit = select_pattern_file(pattern_index, pattern_iri, pattern_label)
            if hit is not None:
                try:
                    _name, note = attach_pattern_file(hit, patt_dir, pattern_label, pattern_iri)
                    copied = 1
                    if note:
                        log(f"[pattern] {folder_name}: {note} ({pattern_iri})")
                        msg += f" | {note}"
                except Exception as e:
                    log(f"[copy] failed {hit} -> {patt_dir}: {e}")
                    msg += f" | copy_error: {e}"
            else:
                log(f"[pattern] no library file declares {pattern_iri} ({pattern_label}); "
                    f"nothing attached to {folder_name}")
                msg += " | pattern_not_found_in_repo"

            logwriter.writerow({
                "pattern_label": pattern_label,
                "pattern_iri": pattern_iri,
                "match_label": match_label,
                "sanitized_label": folder_name,
                "url": url,
                "saved_as": saved_path or "",
                "pattern_files_copied": copied,
                "status": "ok" if ok else "error",
                "message": msg
            })

            n += 1
            if args.limit and n >= args.limit:
                break
            if fresh:
                time.sleep(SLEEP_BETWEEN)

    log(f"[✓] Done. Log written to: {log_path}")
    log(f"[i] Dataset root: {out_root}")

if __name__ == "__main__":
    main()

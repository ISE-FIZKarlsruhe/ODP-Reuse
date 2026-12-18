#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zenodo_publish.py -- publish a new VERSION of an existing Zenodo record,
preserving its concept DOI.

WHY NOT THE GITHUB INTEGRATION
------------------------------
Zenodo's one-click GitHub integration mints a NEW concept DOI the first time it
sees a release. Record 17751741 was deposited manually, so letting the
integration take over would strand v1 under a different concept DOI and split the
citation record in two. The REST API can add versions to the existing concept
instead, which is what this script does:

    POST /api/deposit/depositions/{id}/actions/newversion
    -> new draft, same concept DOI, fresh version DOI

The concept DOI (`10.5281/zenodo.<concept>`) always resolves to the newest
version and is what the paper should cite. Each version also gets its own DOI for
exact reproducibility.

VERSIONING POLICY (see --version)
---------------------------------
    vMAJOR.MINOR.PATCH

    MAJOR  the gate changed in a way that moves ontologies between kept and
           dropped, or a dataset view changed definition. Results computed on
           the previous MAJOR are not comparable.
    MINOR  new ontologies or pairs from a harvest; gate unchanged. Previous
           results remain valid on their subset.
    PATCH  corrections that do not change membership -- repaired files,
           metadata, documentation.

The quarterly harvest publishes MINOR bumps (publish-release.yml). A gate change
is always MAJOR and is made by a human.

STEPS
-----
A new version starts as a copy of the previous one. Its metadata is KEPT
(communities, related identifiers and everything else zenodo.json does not
name); only the fields zenodo.json names, plus version, publication date and
notes, are replaced. Its inherited files are cleared. The unattended workflow
runs the steps one at a time, so the version's DOI is known (the draft reserves
it) before anything is public, and the draft is discarded if a later step fails:

    open      new-version draft, metadata set, DOI reserved  (--draft-json)
    upload    files into the draft's bucket; stops unless the draft then holds
              exactly these files, with their MD5s
    publish   irreversible: the version and its DOI go live
    discard   delete an unpublished draft
    all       open + upload (+ publish with --publish); the default

Usage
-----
    export ZENODO_TOKEN=...
    python zenodo_publish.py --concept 17751740 --version v1.3.0 \\
        --files corpus.zip corpus-hashed.zip --metadata release-iri/zenodo.json

    python zenodo_publish.py --step open --concept 17751740 --version v1.3.0 \\
        --metadata release-iri/zenodo.json --notes-file notes.txt --draft-json draft.json
    python zenodo_publish.py --step upload  --draft-id 99 --files corpus.zip ...
    python zenodo_publish.py --step publish --draft-id 99

    python zenodo_publish.py ... --dry-run     # validate without depositing
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:  # pragma: no cover
    sys.exit("pip install requests")

SANDBOX = "https://sandbox.zenodo.org"
PROD = "https://zenodo.org"
# Zenodo asks automated clients for "a clear and identifiable User-Agent" and may
# rate-limit or block generic ones such as python-requests' default
# (developers.zenodo.org, "Rate limiting"). With that default, the dry run of
# 18 Dec 2026 got 403 Forbidden on the anonymous concept lookup from a GitHub
# runner. Every request to Zenodo names this client.
USER_AGENT = "ODP-Reuse-release/1.0 (+https://github.com/ISE-FIZKarlsruhe/ODP-Reuse)"
HEADERS = {"User-Agent": USER_AGENT}


def auth(token: str) -> dict:
    """The headers of a request made with the token. Zenodo recommends sending it
    in the Authorization header rather than as the access_token parameter
    (developers.zenodo.org, "Using access tokens"): then no URL holds it, so no
    error message or traceback that names a URL shows it."""
    return {**HEADERS, "Authorization": f"Bearer {token}"}


def api(base: str, path: str) -> str:
    return f"{base}/api{path}"


def say(r) -> None:
    """Print what an error answer says: a block page from Zenodo names a Reference
    ID to quote when asking its support. The page's markup is dropped, and a body
    that cannot be read does not hide the status."""
    try:
        body = str(getattr(r, "text", "") or "")
    except Exception as exc:  # noqa: BLE001 -- e.g. a streamed body that breaks off
        body = f"(the answer is unreadable: {type(exc).__name__})"
    text = " ".join(re.sub(r"(?is)<(script|style)\b.*?</\1\s*>|<[^>]*>", " ", body).split())
    ref = re.search(r"Reference ID\W*([\w-]+)", text, re.I)
    print(f"Zenodo answered HTTP {r.status_code}: {text[:300]}"
          + (f" [Reference ID {ref.group(1)}]" if ref else ""), file=sys.stderr, flush=True)


def ok(r):
    """``r.raise_for_status()``, after printing what an error answer says."""
    if r.status_code >= 400:
        say(r)
    r.raise_for_status()
    return r


def latest_version_id(base: str, token: str, concept: int) -> int:
    """Resolve a concept id to the id of its most recent version.

    Zenodo answers /records/<concept> with the newest version (a redirect,
    which requests follows), so that record's ``id`` is the answer.
    ``links.latest`` is not: it ends in ``/versions/latest``.
    """
    r = ok(requests.get(api(base, f"/records/{concept}"), headers=HEADERS, timeout=60))
    return int(r.json()["id"])


def merged_metadata(inherited: dict, overrides: dict, version: str,
                    notes: str = "", today: str = "") -> dict:
    """The new version's metadata: the previous version's, with ``overrides``
    and the version fields replaced. The previous version's DOI is dropped;
    the draft reserves its own."""
    meta = {k: v for k, v in inherited.items() if k not in ("doi", "prereserve_doi")}
    meta.update(overrides)
    meta["version"] = version.lstrip("v")
    meta["publication_date"] = today or dt.date.today().isoformat()
    if notes:
        meta["notes"] = notes
    meta.setdefault("upload_type", "dataset")
    meta.setdefault("access_right", "open")
    meta.setdefault("license", "cc-by-4.0")
    meta["prereserve_doi"] = True
    return meta


def open_draft(base: str, token: str, concept: int, overrides: dict, version: str,
               notes: str = "", today: str = "") -> dict:
    """Open a new-version draft with its metadata set and no files."""
    latest = latest_version_id(base, token, concept)
    r = ok(requests.post(api(base, f"/deposit/depositions/{latest}/actions/newversion"),
                         headers=auth(token), timeout=120))
    draft_id = int(r.json()["links"]["latest_draft"].rstrip("/").rsplit("/", 1)[-1])

    r = ok(requests.get(api(base, f"/deposit/depositions/{draft_id}"), headers=auth(token),
                        timeout=60))
    draft = r.json()
    for f in draft.get("files", []):
        ok(requests.delete(api(base, f"/deposit/depositions/{draft_id}/files/{f['id']}"),
                           headers=auth(token), timeout=120))

    meta = merged_metadata(draft.get("metadata", {}), overrides, version, notes, today)
    r = ok(requests.put(api(base, f"/deposit/depositions/{draft_id}"),
                        json={"metadata": meta}, headers=auth(token), timeout=60))
    reserved = r.json().get("metadata", {}).get("prereserve_doi") or {}
    doi = reserved.get("doi") if isinstance(reserved, dict) else None
    return {"draft_id": draft_id,
            # Zenodo names a version's DOI after its record id.
            "doi": doi or f"10.5281/zenodo.{draft_id}",
            "url": draft.get("links", {}).get("html", f"{base}/deposit/{draft_id}"),
            "concept": concept}


# Answers to an upload that mean it failed on the server: Zenodo's nginx answered
# 500 to the upload of corpus.zip in the dry run of 18 Dec 2026, and zenodo-rdm
# answers 400 to a failure it handles while storing an upload, such as a storage
# error or a body cut short (site/zenodo_rdm/legacy/upload.py). Its other 400s
# (file too large, over quota, empty file) cannot apply to the release's files.
# An upload into the draft's bucket replaces a file of the same name, and one
# that fails attaches nothing, so it can be made again. A refusal the server
# sends before it has read the whole body, closing the connection, reaches the
# client as a broken connection and is retried as one.
RETRY = (400, 500, 502, 503, 504)
# (connect, read) seconds: a stalled upload raises, and is made again, after a
# minute without progress, or a quarter of an hour without an answer once the file
# is sent. With no timeout it would hang the job until GitHub cancels it, and a
# cancelled job does not discard its draft.
UPLOAD_TIMEOUT = (60, 900)


def upload(base: str, token: str, draft_id: int, files: list[Path], tries: int = 3,
           pause: float = 60) -> None:
    """Upload through the bucket API (no 100 MB form limit), then ``check_files``.
    An upload that the server fails (``RETRY``) or whose connection breaks or
    stalls is made again, ``tries`` times in all, ``pause`` seconds apart; any
    other error stops at once."""
    r = ok(requests.get(api(base, f"/deposit/depositions/{draft_id}"), headers=auth(token),
                        timeout=60))
    bucket = r.json()["links"]["bucket"]
    for f in files:
        for attempt in range(1, tries + 1):
            print(f"uploading {f.name} ({f.stat().st_size / 1e6:.1f} MB) ...", flush=True)
            try:
                with f.open("rb") as fh:
                    r = requests.put(f"{bucket}/{f.name}", data=fh, headers=auth(token),
                                     timeout=UPLOAD_TIMEOUT)
            except OSError as exc:  # requests' connection errors and timeouts are OSErrors
                if attempt == tries:
                    raise
                print(f"the upload broke off: {type(exc).__name__}: {exc}", file=sys.stderr,
                      flush=True)
            else:
                if r.status_code not in RETRY or attempt == tries:
                    ok(r)
                    break
                say(r)
            print(f"attempt {attempt} of {tries} failed; trying again in {pause:.0f} s",
                  flush=True)
            time.sleep(pause)
    check_files(base, token, draft_id, files)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_files(base: str, token: str, draft_id: int, files: list[Path]) -> None:
    """Stop unless the draft holds exactly ``files``, each with its MD5. An answer
    of 201 to an upload says that a file was stored, not that it is this file; the
    draft's file list is what will be published."""
    r = ok(requests.get(api(base, f"/deposit/depositions/{draft_id}"), headers=auth(token),
                        timeout=60))
    held = {e.get("filename"): e for e in r.json().get("files") or []}
    wrong = []
    for f in files:
        e = held.pop(f.name, None)
        if e is None:
            wrong.append(f"{f.name}: not in the draft")
            continue
        md5 = md5_of(f)
        if e.get("checksum") != md5:   # the deposit API gives the MD5 as bare hex
            wrong.append(f"{f.name}: the draft holds {e.get('filesize')} bytes, MD5 "
                         f"{e.get('checksum')}; the file has {f.stat().st_size} bytes, MD5 {md5}")
    wrong += [f"{name}: in the draft, but not among the files uploaded" for name in held]
    if wrong:
        raise RuntimeError("the draft does not hold the files uploaded:\n  " + "\n  ".join(wrong))
    print(f"the draft holds the {len(files)} file(s) uploaded; their MD5s match", flush=True)


def publish(base: str, token: str, draft_id: int) -> str:
    """Publish the draft -- irreversible. Returns the version DOI."""
    r = ok(requests.post(api(base, f"/deposit/depositions/{draft_id}/actions/publish"),
                         headers=auth(token), timeout=300))
    return r.json()["doi"]


def discard(base: str, token: str, draft_id: int) -> None:
    """Delete an unpublished draft."""
    ok(requests.delete(api(base, f"/deposit/depositions/{draft_id}"),
                       headers=auth(token), timeout=120))


NEEDS = {"all": ("concept", "version", "files"), "open": ("concept", "version"),
         "upload": ("draft_id", "files"), "publish": ("draft_id",),
         "discard": ("draft_id",)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="all", choices=tuple(NEEDS))
    ap.add_argument("--concept", type=int, help="concept record id, e.g. 17751740")
    ap.add_argument("--version", help="vMAJOR.MINOR.PATCH")
    ap.add_argument("--files", nargs="+", type=Path, default=[])
    ap.add_argument("--metadata", type=Path,
                    help="zenodo.json with title/creators/description/keywords")
    ap.add_argument("--notes-file", type=Path, help="version notes (Zenodo 'notes')")
    ap.add_argument("--draft-id", type=int, help="the draft, for upload/publish/discard")
    ap.add_argument("--draft-json", type=Path,
                    help="open/all: write {draft_id, doi, url, concept} here")
    ap.add_argument("--sandbox", action="store_true",
                    help="deposit to sandbox.zenodo.org (test first!)")
    ap.add_argument("--publish", action="store_true",
                    help="step all: publish immediately; otherwise leave a draft")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    base = SANDBOX if args.sandbox else PROD
    # a secret saved with a trailing newline would make requests refuse the header
    # and print it, token and all, in its error message
    token = os.environ.get("ZENODO_TOKEN", "").strip()
    if not token and not args.dry_run:
        sys.exit("ZENODO_TOKEN is not set")
    missing = [f"--{n.replace('_', '-')}" for n in NEEDS[args.step] if not getattr(args, n)]
    if missing:
        sys.exit(f"--step {args.step} needs {' '.join(missing)}")
    absent = [f for f in args.files if not f.is_file()]
    if absent:
        sys.exit(f"missing files: {absent}")
    for f in args.files:
        print(f"   {f.name:44s} {f.stat().st_size / 1e6:9.1f} MB")

    overrides = (json.loads(args.metadata.read_text(encoding="utf-8"))
                 if args.metadata and args.metadata.is_file() else {})
    notes = (args.notes_file.read_text(encoding="utf-8").strip()
             if args.notes_file and args.notes_file.is_file() else "")

    if args.dry_run:
        print("\n[dry run] metadata that would be sent:")
        print(json.dumps(merged_metadata({}, overrides, args.version or "v0", notes),
                         indent=2, ensure_ascii=False)[:1200])
        return

    if args.step in ("all", "open"):
        draft = open_draft(base, token, args.concept, overrides, args.version, notes)
        print(f"draft {draft['draft_id']} opened, DOI reserved: {draft['doi']}")
        if args.draft_json:
            args.draft_json.write_text(json.dumps(draft, indent=1) + "\n", encoding="utf-8")
        args.draft_id = draft["draft_id"]
    if args.step in ("all", "upload"):
        upload(base, token, args.draft_id, args.files)
    if args.step == "publish" or (args.step == "all" and args.publish):
        print(f"\nPUBLISHED  version DOI: {publish(base, token, args.draft_id)}")
    elif args.step == "discard":
        discard(base, token, args.draft_id)
        print(f"draft {args.draft_id} discarded")
    elif args.step == "all":
        print(f"\nDRAFT ready for review: {base}/deposit/{args.draft_id}")
        print("publish it with --step publish --draft-id, or from the web UI")


if __name__ == "__main__":
    main()

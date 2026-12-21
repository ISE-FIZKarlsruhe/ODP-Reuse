"""Dates of the kept ontologies of a release, for the site's Timeline page.

For each kept file, two dates and what each is based on:

* **first date**: when the ontology first appeared. GitHub: the author date of
  the oldest commit under the file's current path (``github_first_commit``).
  Paper & Repository: the year of its paper (``paper_year``), else the earliest
  dated version in the file (``file_date``), both only for rows the
  maintainers accepted in ``scholar/input/pr_years.csv`` (``checked``); else the GitHub method when
  the file comes from raw.githubusercontent.com. DOS-DP: none (their creation
  years were not collected).
* **version date**: the date of the version the release holds. GitHub: the
  newest commit that changed the file as of the pinned commit
  (``github_last_change``; ``github_default_branch`` when the pinned commit is
  gone; ``github_pinned_commit`` when the path is not at that commit). DOS-DP: the release in the source URL
  (``obo_release``). Paper & Repository: a pinned commit, a date in the URL
  (``url_date``) or the latest date written in the file (``file_version_date``,
  accepted rows only).

The GitHub API answers carry the names, emails and logins of commit authors.
Only dates, SHAs and statuses are kept: in the table, in its README and in
the cache of answers (which lives outside the repository).

One table for all versions: rows are keyed by (dataset, ontology_id,
content_sha256), so a later release adds rows, and a row already dated with
status ``ok`` is reused without a request.

    GITHUB_TOKEN=... python pipeline/date_ontologies.py --release release-iri \\
        --pr-years scholar/input/pr_years.csv --out pipeline/out/dates --cache <dir>

The token is read from the environment and never printed or stored.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

API = "https://api.github.com"
COLUMNS = ["dataset", "ontology_id", "content_sha256", "first_date", "first_basis", "version_date",
           "version_basis", "repository", "path_in_repo", "pinned_sha", "pinned_author_date",
           "pinned_committer_date", "first_sha", "first_author_date", "first_committer_date",
           "first_commit_renamed", "n_commits_on_path", "repo_status",
           "is_fork", "repo_created_at", "row_status", "collected_at"]
SHA_RX = re.compile(r"[0-9a-f]{40}")
RAW_RX = re.compile(r"https?://raw\.githubusercontent\.com/([^/]+)/([^/]+)/([^/]+)/(.+)")
OBO_RX = re.compile(r"/releases/(\d{4}-\d{2}-\d{2})/")
DATE_RX = re.compile(r"(?<!\d)(\d{4})[-/](\d{2})[-/](\d{2})(?!\d)")
REPO_STATE = {404: "gone", 403: "private_or_blocked", 451: "private_or_blocked", 409: "empty"}
MAX_RATE_WAITS = 5
MAX_SERVER_RETRIES = 3


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- the API

def reduce_commit(c: dict) -> dict:
    """A commit as kept: its SHA and its two dates, nothing about people."""
    cm = c.get("commit") or {}
    return {"sha": c.get("sha", ""),
            "author_date": ((cm.get("author") or {}).get("date") or "")[:10],
            "committer_date": ((cm.get("committer") or {}).get("date") or "")[:10]}


def reduce_repo(r: dict, repo: str) -> dict:
    """A repository as kept: whether it now answers under another name, whether
    it is a fork, and when it was made. Its current name is not kept: it starts
    with the owner's login, which for a moved repository is a new one."""
    return {"renamed": (r.get("full_name") or "").lower() != repo.lower(), "fork": bool(r.get("fork")),
            "created_at": (r.get("created_at") or "")[:10]}


class Api:
    """GET requests to the GitHub REST API, with parameters always in the query
    string (paths hold spaces, "&" and non-ASCII), waits on the rate limit,
    retries on server errors, and a cache of reduced answers so an interrupted
    run resumes where it stopped."""

    def __init__(self, token: str | None, cache: Path, get=None, sleep=None, now=None,
                 user_agent: str = "dates-collector/1.0"):
        import requests
        self.get = get or requests.get
        self.sleep = sleep or time.sleep
        self.now = now or time.time
        self.cache = Path(cache)
        self.headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                        "User-Agent": user_agent}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.requests_made = 0

    def _cache_file(self, kind: str, path: str, params: dict | None) -> Path:
        key = json.dumps([kind, path, sorted((params or {}).items())], default=str)
        return self.cache / (hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")

    def call(self, path: str, params: dict | None = None, reduce=None, kind: str = "") -> tuple[int, Any]:
        """(status, reduced answer or None). ``kind`` names the reduction, so two
        reductions of one URL keep separate cache entries."""
        f = self._cache_file(kind, path, params)
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            return d["status"], d["data"]
        waits = retries = 0
        while True:
            r = self.get(API + path, params=params, headers=self.headers, timeout=60)
            self.requests_made += 1
            st = r.status_code
            h = r.headers or {}
            if st in (403, 429) and (h.get("X-RateLimit-Remaining") == "0" or h.get("Retry-After")):
                if waits >= MAX_RATE_WAITS:
                    raise RuntimeError(f"rate limit: gave up after {waits} waits at {path}")
                delay = (float(h["Retry-After"]) if h.get("Retry-After")
                         else max(1.0, float(h.get("X-RateLimit-Reset", 0)) - self.now() + 1))
                self.sleep(delay)
                waits += 1
                continue
            if st >= 500 and retries < MAX_SERVER_RETRIES:
                retries += 1
                self.sleep(2 ** retries)
                continue
            break
        if st == 401 or st >= 500:
            # an expired token or a server that kept failing: recording the answer would
            # turn it into data that later runs reuse; the cache lets a re-run resume
            raise RuntimeError(f"GitHub API answered {st} for {path}; nothing was recorded")
        data = reduce(r.json()) if st == 200 and reduce is not None else None
        if st < 500:
            self.cache.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"status": st, "data": data}), encoding="utf-8")
        return st, data


def history(api: Api, repo: str, path: str, sha: str | None = None) -> list[dict]:
    """The commits that touched ``path``, newest first, reachable from ``sha``
    (a SHA or a branch; None: the default branch). Pages of 100 until a short
    or empty page: the Link header's rel="last" is wrong for path filters."""
    out, page = [], 1
    while True:
        params = {"path": path, "per_page": 100, "page": page}
        if sha:
            params["sha"] = sha
        st, data = api.call(f"/repos/{repo}/commits", params,
                            reduce=lambda js: [reduce_commit(c) for c in js], kind="history")
        if st != 200 and page > 1:
            raise RuntimeError(f"GitHub API answered {st} for page {page} of {repo} {path}")
        if st != 200 or not data:
            return out
        out += data
        if len(data) < 100:
            return out
        page += 1


def pinned_commit(api: Api, repo: str, sha: str) -> dict | None:
    """The pinned commit's dates; None when it is gone (422) or unreadable."""
    st, data = api.call(f"/repos/{repo}/commits/{sha}", reduce=reduce_commit, kind="commit")
    return data if st == 200 else None


def renamed_at(api: Api, repo: str, sha: str, path: str) -> str:
    """Whether the commit that first has ``path`` renamed it from another path:
    "yes", "no", or "" when the commit's file list does not say (it is
    truncated for very large commits). Renames are flagged, not followed."""
    def reduce(c: dict) -> dict:
        return {"status": next((f.get("status", "") for f in c.get("files", [])
                                if f.get("filename") == path), "")}
    st, data = api.call(f"/repos/{repo}/commits/{sha}", reduce=reduce, kind=f"files:{path}")
    if st != 200 or not data["status"]:
        return ""
    return "yes" if data["status"] == "renamed" else "no"


def repo_facts(api: Api, repo: str) -> dict:
    st, data = api.call(f"/repos/{repo}", reduce=lambda js: reduce_repo(js, repo), kind="repo")
    if st == 200:
        return {"repo_status": "renamed" if data["renamed"] else "ok",
                "is_fork": data["fork"], "repo_created_at": data["created_at"]}
    return {"repo_status": REPO_STATE.get(st, f"http_{st}"), "is_fork": "", "repo_created_at": ""}


def github_dates(api: Api, repo: str, path: str, sha: str | None) -> dict:
    """The GitHub columns of one file, with its first and version dates."""
    row: dict[str, Any] = {"repository": repo, "path_in_repo": path, "pinned_sha": sha or ""}
    row.update(repo_facts(api, repo))
    if row["repo_status"] not in ("ok", "renamed"):
        row["row_status"] = "repo_unavailable"
        return row
    status, pinned = "ok", None
    at_sha = bool(sha and SHA_RX.fullmatch(sha))
    if at_sha:
        pinned = pinned_commit(api, repo, sha)
    if at_sha and pinned is None:
        status = "pinned_commit_gone"
        commits = history(api, repo, path, None)
    else:
        commits = history(api, repo, path, sha or None)
        if not commits and sha:
            status = "path_not_at_sha"
            commits = history(api, repo, path, None)
    if pinned:
        row.update(pinned_author_date=pinned["author_date"], pinned_committer_date=pinned["committer_date"])
    if commits and status == "ok" and at_sha:
        # the version the release holds: the newest commit that changed the file as of
        # the pinned commit; the pinned commit itself is mostly the repository's last
        # commit before the harvest. (A branch is read as it is now, so it gives none.)
        row.update(version_date=commits[0]["author_date"], version_basis="github_last_change")
    elif commits and status == "pinned_commit_gone":
        row.update(version_date=commits[0]["author_date"], version_basis="github_default_branch")
    elif pinned:
        row.update(version_date=pinned["author_date"], version_basis="github_pinned_commit")
    if commits:
        first = commits[-1]
        row.update(first_sha=first["sha"], first_author_date=first["author_date"],
                   first_committer_date=first["committer_date"], first_date=first["author_date"],
                   first_basis="github_first_commit", n_commits_on_path=len(commits),
                   first_commit_renamed=renamed_at(api, repo, first["sha"], path))
    elif status == "ok":
        status = "path_not_found"
    row["row_status"] = status
    return row


# ---------------------------------------------------------------- one row

def parse_raw_url(url: str) -> tuple[str, str, str] | None:
    """raw.githubusercontent.com/<owner>/<repo>/<ref>/<path> -> (owner/repo, ref, path)."""
    m = RAW_RX.match(url or "")
    return (f"{m[1]}/{m[2]}", m[3], m[4]) if m else None


def obo_release(url: str) -> str:
    m = OBO_RX.search(url or "")
    return m[1] if m else ""


def url_date(url: str) -> str:
    for m in DATE_RX.finditer(url or ""):
        try:
            return datetime.date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        except ValueError:
            continue
    return ""


def date_row(api: Api, kept: dict, prov: dict, pr: dict | None, collected_at: str) -> dict:
    """The table row of one kept file (``pr``: its row of pr_years.csv, if any)."""
    ds = kept["dataset"]
    row = {c: "" for c in COLUMNS}
    row.update(dataset=ds, ontology_id=kept["ontology_id"], content_sha256=kept.get("content_sha256", ""),
               collected_at=collected_at, first_basis="none", version_basis="none")
    if ds == "github":
        row.update(github_dates(api, prov.get("repository", ""), prov.get("path_in_repo", ""),
                                prov.get("commit_sha", "")))
        return row
    if ds == "OBO":
        d = obo_release(prov.get("source_url", ""))
        row.update(version_date=d, version_basis="obo_release" if d else "none", row_status="not_github")
        return row
    # Paper & Repository: the curated table counts only where the maintainers accepted a row
    pr = pr or {}
    checked = (pr.get("checked") or "").strip().lower() == "yes"
    paper_year = (pr.get("paper_year") or "").strip() if checked else ""
    file_date = (pr.get("file_date") or "").strip() if checked else ""
    # the version held is no older than the latest date written in the file
    file_version_date = (pr.get("file_version_date") or "").strip() if checked else ""
    raw = parse_raw_url(prov.get("source_url", ""))
    gh = github_dates(api, raw[0], raw[2], raw[1]) if raw else {}
    for k in ("repository", "path_in_repo", "pinned_sha", "pinned_author_date", "pinned_committer_date",
              "first_sha", "first_author_date", "first_committer_date", "first_commit_renamed",
              "n_commits_on_path", "repo_status", "is_fork", "repo_created_at"):
        if k in gh:
            row[k] = gh[k]
    if paper_year:
        row.update(first_date=paper_year, first_basis="paper_year")
    elif file_date:
        row.update(first_date=file_date, first_basis="file_date")
    elif gh.get("first_date"):
        row.update(first_date=gh["first_date"], first_basis="github_first_commit")
    ud = url_date(prov.get("source_url", ""))
    if gh.get("version_basis") in ("github_last_change", "github_pinned_commit"):
        row.update(version_date=gh["version_date"], version_basis=gh["version_basis"])
    elif ud:
        row.update(version_date=ud, version_basis="url_date")
    elif file_version_date:
        row.update(version_date=file_version_date, version_basis="file_version_date")
    row["row_status"] = gh.get("row_status", "no_repository")
    return row


# ---------------------------------------------------------------- the table

def collect(release: Path, pr_years: Path, api: Api, previous: list[dict], collected_at: str) -> list[dict]:
    """One row per kept file of the release, sorted. A GitHub row already
    dated with status ok for the same file content is reused as it is."""
    release = Path(release)
    kept = [r for r in read_csv(release / "MANIFEST.csv") if not r.get("drop_reason")]
    prov = {(r["dataset"], r["ontology_id"]): r for r in read_csv(release / "provenance.csv")}
    pr = ({(r["dataset"], r["ontology_id"]): r for r in read_csv(pr_years)}
          if pr_years and Path(pr_years).is_file() else {})
    prev = {(r["dataset"], r["ontology_id"], r["content_sha256"]): r for r in previous}
    rows = []
    for k in sorted(kept, key=lambda r: (r["dataset"], r["ontology_id"])):
        key = (k["dataset"], k["ontology_id"], k.get("content_sha256", ""))
        old = prev.get(key)
        if old is not None and k["dataset"] == "github" and old.get("row_status") == "ok":
            rows.append({c: old.get(c, "") for c in COLUMNS})
            continue
        rows.append(date_row(api, k, prov.get(key[:2], {}), pr.get(key[:2]), collected_at))
    return rows


README = """# Dates of the kept ontologies

`ontology_dates.csv` gives, for each kept file of the releases it was run on,
when the ontology first appeared and the date of the version the release holds,
with what each date is based on. It is written by `pipeline/date_ontologies.py`
and is **not yet part of a release**; the site's Timeline page says so.

## Method

* **GitHub** (`github_first_commit`, `github_last_change`): the file's history
  in the GitHub API (`GET /repos/{{repository}}/commits` with `path` and `sha`),
  read from the commit the release pinned. The first date is the author date of
  the oldest commit under the file's current path; a file renamed inside its
  repository is flagged (`first_commit_renamed`), not followed, and forks are
  flagged (`is_fork`), not corrected. The version date is the author date of the
  newest commit that changed the file as of the pinned commit (the pinned commit is
  mostly the repository's last commit before the harvest); when that commit is gone,
  the newest commit on the default branch (`github_default_branch`); when the path is
  not at that commit, the pinned commit itself (`github_pinned_commit`).
* **Paper & Repository** (`paper_year`, `file_date`, `url_date`, `file_version_date`):
  the first date is the year of the ontology's paper, else the earliest date written
  in the file; the version date is a date in the source URL, else the latest date
  written in the file. Both come from `scholar/input/pr_years.csv`, and only rows the
  maintainers accepted there (`checked` = yes) count. Files served from GitHub also
  get the GitHub method.
* **DOS-DP** (`obo_release`): the release date in the source URL. Their creation
  years were not collected, so they have no first date.

A first date from GitHub says when the file first appeared under its current path,
not when a pattern was added to it.

The GitHub API's answers name commit authors; the table, this README and the
collector's cache keep only dates, SHAs and statuses.

## This run

* Collected: {collected_at}, for release {release}.
* Requests to the GitHub API in this run: {requests}. Answers already in the
  collector's cache (outside the repository) are not requested again.
* Rows of this run: {n_rows}.

Rows by status (`row_status`):

{status_table}

Rows by the basis of their first date (`first_basis`):

{basis_table}
"""


def _md_counts(rows: list[dict], key: str) -> str:
    c = Counter((r["dataset"], str(r.get(key, "")) or "(empty)") for r in rows)
    lines = ["| Dataset | Value | Rows |", "|---|---|---:|"]
    lines += [f"| {ds} | `{v}` | {n} |" for (ds, v), n in sorted(c.items())]
    return "\n".join(lines)


def write_outputs(rows: list[dict], out: Path, meta: dict) -> None:
    """Merge ``rows`` into out/ontology_dates.csv (rows of other file contents
    stay) and write out/README.md for this run."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "ontology_dates.csv"
    new = {(r["dataset"], r["ontology_id"], r["content_sha256"]) for r in rows}
    keep = ([r for r in read_csv(table) if (r["dataset"], r["ontology_id"], r["content_sha256"]) not in new]
            if table.is_file() else [])
    allrows = sorted(keep + rows, key=lambda r: (r["dataset"], r["ontology_id"], r["content_sha256"]))
    with open(table, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
    (out / "README.md").write_text(README.format(
        collected_at=meta.get("collected_at", ""), release=meta.get("release", ""),
        requests=meta.get("requests", 0), n_rows=len(rows),
        status_table=_md_counts(rows, "row_status"), basis_table=_md_counts(rows, "first_basis")),
        encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", type=Path, default=Path("release-iri"))
    ap.add_argument("--pr-years", type=Path, default=Path("scholar/input/pr_years.csv"))
    ap.add_argument("--out", type=Path, default=Path("pipeline/out/dates"))
    ap.add_argument("--cache", type=Path, required=True,
                    help="folder for the reduced API answers; keep it outside the repository")
    ap.add_argument("--user-agent", default="dates-collector/1.0")
    a = ap.parse_args(argv)
    api = Api(os.environ.get("GITHUB_TOKEN"), a.cache, user_agent=a.user_agent)
    table = a.out / "ontology_dates.csv"
    previous = read_csv(table) if table.is_file() else []
    archive = json.loads((a.release / "archive.json").read_text(encoding="utf-8"))
    collected_at = datetime.date.today().isoformat()
    rows = collect(a.release, a.pr_years, api, previous, collected_at)
    write_outputs(rows, a.out, {"collected_at": collected_at, "release": archive.get("release_tag", ""),
                                "requests": api.requests_made})
    status = Counter((r["dataset"], r["row_status"]) for r in rows)
    print(f"[OK] {len(rows)} rows, {api.requests_made} requests to the GitHub API")
    for (ds, st), n in sorted(status.items()):
        print(f"     {ds:6} {st:20} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

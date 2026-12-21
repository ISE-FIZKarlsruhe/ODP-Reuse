"""The dates collector: offline, against a fake GitHub API.

The fake answers carry the personal fields the real API returns (commit
author names and emails, logins). The collector must keep dates and SHAs only.
"""
import csv
import json
from pathlib import Path

import pytest

import date_ontologies as do

NAME, EMAIL, LOGIN = "Jane Doe", "jane@example.org", "janedoe"


class Resp:
    def __init__(self, status, data=None, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}

    def json(self):
        return self._data


def commit(sha, date, files=None):
    c = {"sha": sha,
         "commit": {"author": {"name": NAME, "email": EMAIL, "date": date + "T10:00:00Z"},
                    "committer": {"name": NAME, "email": EMAIL, "date": date + "T11:00:00Z"}},
         "author": {"login": LOGIN}, "committer": {"login": LOGIN}}
    if files is not None:
        c["files"] = files
    return c


class FakeGitHub:
    """Answers like api.github.com for /repos/o/r, /repos/o/r/commits and
    /repos/o/r/commits/<sha>; ``queue`` forces the next answers."""

    def __init__(self):
        self.repos, self.histories, self.commits = {}, {}, {}
        self.calls, self.queue = [], []

    def __call__(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        if self.queue:
            return self.queue.pop(0)
        parts = url.split("api.github.com", 1)[1].strip("/").split("/")
        repo = f"{parts[1]}/{parts[2]}"
        status, data = self.repos.get(repo, (404, {"message": "Not Found"}))
        if len(parts) == 3 or status != 200:
            return Resp(status, data)
        if len(parts) == 4:
            p = params or {}
            hist = self.histories.get((repo, p.get("path"), p.get("sha")), [])
            per, page = int(p.get("per_page", 30)), int(p.get("page", 1))
            # a Link header that lies about the last page, as the real one does for path filters
            return Resp(200, hist[(page - 1) * per: page * per], {"Link": '<https://x?page=1>; rel="last"'})
        st, c = self.commits.get((repo, parts[4]), (422, {"message": "No commit found for SHA"}))
        return Resp(st, c)


SHA = "a" * 40


def repo_ok(fake, repo="o/r", full_name=None, fork=False):
    fake.repos[repo] = (200, {"full_name": full_name or repo, "fork": fork,
                              "created_at": "2019-05-01T00:00:00Z",
                              "owner": {"login": LOGIN}})


def api(tmp_path, fake, **kw):
    return do.Api(token="t0ken", cache=tmp_path / "cache", get=fake, sleep=kw.get("sleep", lambda s: None),
                  now=kw.get("now", lambda: 1000.0))


def test_history_pages_until_a_short_page(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.histories[("o/r", "x.owl", SHA)] = [commit(f"{i:040x}", f"2020-01-{1 + i % 28:02d}") for i in range(150)]
    commits = do.history(api(tmp_path, fake), "o/r", "x.owl", SHA)
    assert len(commits) == 150
    hist_calls = [c for c in fake.calls if c[0].endswith("/commits")]
    assert [c[1]["page"] for c in hist_calls] == [1, 2] and all(c[1]["per_page"] == 100 for c in hist_calls)


def test_path_and_sha_go_in_query_parameters(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.histories[("o/r", "a b/&x.owl", SHA)] = [commit(SHA, "2021-03-04")]
    do.history(api(tmp_path, fake), "o/r", "a b/&x.owl", SHA)
    url, params, _ = fake.calls[-1]
    assert url == "https://api.github.com/repos/o/r/commits"
    assert params["path"] == "a b/&x.owl" and params["sha"] == SHA


def github_row(tmp_path, fake, sha=SHA, path="x.owl"):
    kept = {"dataset": "github", "ontology_id": "o1", "content_sha256": "c" * 64, "drop_reason": ""}
    prov = {"dataset": "github", "ontology_id": "o1", "repository": "o/r", "commit_sha": sha,
            "path_in_repo": path, "source_url": ""}
    a = api(tmp_path, fake)
    return do.date_row(a, kept, prov, None, "2026-12-22"), a


def test_a_complete_github_row(tmp_path):
    fake = FakeGitHub(); repo_ok(fake, fork=True)
    fake.histories[("o/r", "x.owl", SHA)] = [commit(SHA, "2024-08-01"), commit("b" * 40, "2020-07-17")]
    fake.commits[("o/r", SHA)] = (200, commit(SHA, "2024-08-01"))
    fake.commits[("o/r", "b" * 40)] = (200, commit("b" * 40, "2020-07-17",
                                                   files=[{"filename": "x.owl", "status": "added"}]))
    row, _ = github_row(tmp_path, fake)
    assert (row["first_date"], row["first_basis"]) == ("2020-07-17", "github_first_commit")
    assert (row["version_date"], row["version_basis"]) == ("2024-08-01", "github_last_change")
    assert (row["n_commits_on_path"], row["first_commit_renamed"], row["row_status"]) == (2, "no", "ok")
    assert (row["is_fork"], row["repo_created_at"], row["repo_status"]) == (True, "2019-05-01", "ok")


def test_the_version_date_is_the_files_last_change_at_the_pinned_commit(tmp_path):
    # the release pins the repository's newest commit at harvest time; the file last changed earlier
    fake = FakeGitHub(); repo_ok(fake)
    fake.commits[("o/r", SHA)] = (200, commit(SHA, "2025-06-01"))
    fake.histories[("o/r", "x.owl", SHA)] = [commit("c" * 40, "2021-03-04"), commit("b" * 40, "2019-02-02")]
    row, _ = github_row(tmp_path, fake)
    assert (row["version_date"], row["version_basis"]) == ("2021-03-04", "github_last_change")
    assert (row["pinned_author_date"], row["first_date"], row["row_status"]) == ("2025-06-01", "2019-02-02", "ok")


def test_empty_history_at_the_pinned_sha_is_retried_without_it(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.commits[("o/r", SHA)] = (200, commit(SHA, "2024-08-01"))
    fake.histories[("o/r", "x.owl", None)] = [commit("b" * 40, "2022-02-02")]
    row, _ = github_row(tmp_path, fake)
    assert row["row_status"] == "path_not_at_sha" and row["first_date"] == "2022-02-02"


def test_a_vanished_pinned_commit_falls_back_to_the_default_branch(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.histories[("o/r", "x.owl", None)] = [commit("d" * 40, "2025-05-05"), commit("b" * 40, "2021-01-01")]
    row, _ = github_row(tmp_path, fake)                     # commits/<SHA> answers 422
    assert row["row_status"] == "pinned_commit_gone"
    assert (row["version_date"], row["version_basis"]) == ("2025-05-05", "github_default_branch")
    assert row["first_date"] == "2021-01-01"


@pytest.mark.parametrize("status,state", [(404, "gone"), (403, "private_or_blocked"),
                                          (451, "private_or_blocked"), (409, "empty")])
def test_repository_states(tmp_path, status, state):
    fake = FakeGitHub()
    fake.repos["o/r"] = (status, {"message": "x"})
    row, _ = github_row(tmp_path, fake)
    assert (row["repo_status"], row["row_status"]) == (state, "repo_unavailable")
    assert row["first_date"] == "" and row["version_date"] == ""


def test_rate_limit_waits_as_the_headers_say(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    slept = []
    fake.queue = [Resp(403, {"message": "API rate limit exceeded"},
                       {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1005"})]
    a = api(tmp_path, fake, sleep=slept.append, now=lambda: 1000.0)
    status, data = a.call("/repos/o/r", reduce=lambda js: do.reduce_repo(js, "o/r"), kind="repo")
    assert status == 200 and data == {"renamed": False, "fork": False, "created_at": "2019-05-01"}
    assert slept and slept[0] >= 5


def test_server_errors_are_retried(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.queue = [Resp(502, {})]
    a = api(tmp_path, fake)
    assert a.call("/repos/o/r", reduce=lambda js: do.reduce_repo(js, "o/r"), kind="repo")[0] == 200
    assert a.requests_made == 2


def test_a_renamed_repository_is_flagged_without_its_new_owner(tmp_path):
    # the API's full_name starts with the (new) owner's login, which provenance.csv does not hold
    fake = FakeGitHub(); repo_ok(fake, full_name=f"{LOGIN}/r2")
    row, _ = github_row(tmp_path, fake)
    assert row["repo_status"] == "renamed" and "repo_full_name_now" not in do.COLUMNS
    assert not [v for v in row.values() if LOGIN in str(v)]
    assert not [f.name for f in (tmp_path / "cache").iterdir() if LOGIN in f.read_text(encoding="utf-8")]


def test_a_server_error_after_the_retries_stops_the_collection(tmp_path):
    # a truncated answer would become a wrong date that later runs reuse as it is
    fake = FakeGitHub(); repo_ok(fake)
    fake.queue = [Resp(502, {}) for _ in range(do.MAX_SERVER_RETRIES + 1)]
    a = api(tmp_path, fake)
    with pytest.raises(RuntimeError, match="502"):
        a.call("/repos/o/r", reduce=lambda js: do.reduce_repo(js, "o/r"), kind="repo")
    assert not (tmp_path / "cache").exists() or not list((tmp_path / "cache").iterdir())


def test_an_unauthorised_answer_stops_the_collection(tmp_path):
    # an expired token: nothing is recorded or cached, so a re-run with a good token asks again
    fake = FakeGitHub(); repo_ok(fake)
    fake.queue = [Resp(401, {"message": "Bad credentials"})]
    a = api(tmp_path, fake)
    with pytest.raises(RuntimeError, match="401"):
        a.call("/repos/o/r", reduce=lambda js: do.reduce_repo(js, "o/r"), kind="repo")
    assert not (tmp_path / "cache").exists() or not list((tmp_path / "cache").iterdir())


def test_a_failed_later_page_stops_the_history(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.histories[("o/r", "x.owl", SHA)] = [commit(f"{i:040x}", "2020-01-01") for i in range(150)]

    def flaky(url, params=None, headers=None, timeout=None):
        if (params or {}).get("page") == 2:
            return Resp(502, {})
        return fake(url, params=params, headers=headers, timeout=timeout)

    with pytest.raises(RuntimeError, match="502"):
        do.history(api(tmp_path, flaky), "o/r", "x.owl", SHA)


def test_a_rename_at_the_first_commit_is_flagged(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.histories[("o/r", "x.owl", SHA)] = [commit(SHA, "2024-08-01")]
    fake.commits[("o/r", SHA)] = (200, commit(SHA, "2024-08-01",
                                              files=[{"filename": "x.owl", "status": "renamed",
                                                      "previous_filename": "old.owl"}]))
    row, _ = github_row(tmp_path, fake)
    assert row["first_commit_renamed"] == "yes"


def test_no_personal_data_reaches_the_table_readme_or_cache(tmp_path):
    fake = FakeGitHub(); repo_ok(fake)
    fake.histories[("o/r", "x.owl", SHA)] = [commit(SHA, "2024-08-01")]
    fake.commits[("o/r", SHA)] = (200, commit(SHA, "2024-08-01", files=[{"filename": "x.owl", "status": "added"}]))
    row, a = github_row(tmp_path, fake)
    do.write_outputs([row], tmp_path / "out", {"collected_at": "2026-12-22", "requests": a.requests_made,
                                                 "release": "v2.1.0"})
    for f in list((tmp_path / "out").iterdir()) + list((tmp_path / "cache").iterdir()):
        text = f.read_text(encoding="utf-8")
        assert NAME not in text and EMAIL not in text and LOGIN not in text, f.name
        assert "t0ken" not in text, f.name


def test_obo_release_date_from_the_source_url(tmp_path):
    kept = {"dataset": "OBO", "ontology_id": "cl", "content_sha256": "c" * 64, "drop_reason": ""}
    prov = {"dataset": "OBO", "ontology_id": "cl", "repository": "", "commit_sha": "", "path_in_repo": "",
            "source_url": "http://purl.obolibrary.org/obo/cl/releases/2025-07-30/cl.owl"}
    row = do.date_row(api(tmp_path, FakeGitHub()), kept, prov, None, "2026-12-22")
    assert (row["version_date"], row["version_basis"]) == ("2025-07-30", "obo_release")
    assert row["first_basis"] == "none" and row["row_status"] == "not_github"


def pr_row(tmp_path, checked, source_url="http://example.org/pwo/2017-06-01"):
    kept = {"dataset": "noOBO", "ontology_id": "pwo", "content_sha256": "c" * 64, "drop_reason": ""}
    prov = {"dataset": "noOBO", "ontology_id": "pwo", "repository": "", "commit_sha": "", "path_in_repo": "",
            "source_url": source_url}
    pr = {"paper_year": "2014", "file_date": "2017-06-01", "checked": checked}
    return do.date_row(api(tmp_path, FakeGitHub()), kept, prov, pr, "2026-12-22")


def test_paper_years_count_only_when_checked(tmp_path):
    assert pr_row(tmp_path, "no")["first_basis"] == "none"
    row = pr_row(tmp_path, "yes")
    assert (row["first_date"], row["first_basis"]) == ("2014", "paper_year")
    assert (row["version_date"], row["version_basis"]) == ("2017-06-01", "url_date")
    assert row["row_status"] == "no_repository"


def test_paper_rows_without_a_url_date_take_the_latest_date_in_the_file(tmp_path):
    # the earliest date in a file (its creation) is not the date of the version the release holds
    kept = {"dataset": "noOBO", "ontology_id": "BCI", "content_sha256": "c" * 64, "drop_reason": ""}
    prov = {"dataset": "noOBO", "ontology_id": "BCI", "repository": "", "commit_sha": "", "path_in_repo": "",
            "source_url": "https://w3id.org/BCI-ontology"}
    pr = {"paper_year": "2014", "file_date": "2014-03-27", "file_version_date": "2018-06-07", "checked": "yes"}
    row = do.date_row(api(tmp_path, FakeGitHub()), kept, prov, pr, "2026-12-22")
    assert (row["first_date"], row["first_basis"]) == ("2014", "paper_year")
    assert (row["version_date"], row["version_basis"]) == ("2018-06-07", "file_version_date")
    pr.pop("file_version_date")
    row = do.date_row(api(tmp_path, FakeGitHub()), kept, prov, pr, "2026-12-22")
    assert (row["version_date"], row["version_basis"]) == ("", "none")


def test_raw_github_urls_of_paper_rows_use_the_github_method():
    assert do.parse_raw_url("https://raw.githubusercontent.com/o/r/main/x/y.owl") == ("o/r", "main", "x/y.owl")
    assert do.parse_raw_url("http://example.org/x.owl") is None


def test_known_rows_are_reused_without_requests(tmp_path):
    rel = tmp_path / "rel"; rel.mkdir()
    with open(rel / "MANIFEST.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["dataset", "ontology_id", "content_sha256", "drop_reason"])
        w.writeheader(); w.writerow({"dataset": "github", "ontology_id": "o1", "content_sha256": "c" * 64,
                                     "drop_reason": ""})
    with open(rel / "provenance.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["dataset", "ontology_id", "repository", "commit_sha", "path_in_repo",
                                "source_url"])
        w.writeheader(); w.writerow({"dataset": "github", "ontology_id": "o1", "repository": "o/r",
                                     "commit_sha": SHA, "path_in_repo": "x.owl", "source_url": ""})
    previous = [dict({c: "" for c in do.COLUMNS}, dataset="github", ontology_id="o1",
                     content_sha256="c" * 64, row_status="ok", first_date="2020-01-01")]
    fake = FakeGitHub()
    a = api(tmp_path, fake)
    rows = do.collect(rel, tmp_path / "none.csv", a, previous, "2026-12-22")
    assert a.requests_made == 0 and rows[0]["first_date"] == "2020-01-01"


def test_one_row_per_kept_file(tmp_path):
    rel = tmp_path / "rel"; rel.mkdir()
    rows = [("OBO", "cl", ""), ("OBO", "go", ""), ("OBO", "zz", "G1_parse"), ("OBO", "hp", "")]
    with open(rel / "MANIFEST.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["dataset", "ontology_id", "content_sha256", "drop_reason"])
        w.writeheader()
        for ds, oid, drop in rows:
            w.writerow({"dataset": ds, "ontology_id": oid, "content_sha256": oid * 8, "drop_reason": drop})
    with open(rel / "provenance.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["dataset", "ontology_id", "repository", "commit_sha", "path_in_repo",
                                "source_url"])
        w.writeheader()
        for ds, oid, _ in rows:
            w.writerow({"dataset": ds, "ontology_id": oid, "repository": "", "commit_sha": "",
                        "path_in_repo": "", "source_url": f"http://purl.obolibrary.org/obo/{oid}/releases/2025-01-0{len(oid)}/x.owl"})
    out = do.collect(rel, tmp_path / "none.csv", api(tmp_path, FakeGitHub()), [], "2026-12-22")
    assert [r["ontology_id"] for r in out] == ["cl", "go", "hp"]

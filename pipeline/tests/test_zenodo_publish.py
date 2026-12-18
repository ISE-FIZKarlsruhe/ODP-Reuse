"""zenodo_publish: a new Zenodo version under the existing concept DOI.

The publish workflow runs it unattended, in steps: open a draft (which reserves
the version's DOI, so the DOI can be written into the files and the git tag
before anything is public), upload, then publish -- or discard the draft if
anything before the publish fails. These tests run it against a fake Zenodo.
"""
import hashlib
import re

import pytest
import requests

import zenodo_publish as zp

BASE = "https://zenodo.example"
INHERITED = {
    "title": "old title", "description": "old", "version": "1.2.0",
    "doi": "10.5281/zenodo.21808321", "upload_type": "dataset",
    "communities": [{"identifier": "nfdi-matwerk"}],
    "related_identifiers": [{"identifier": "10.1/paper", "relation": "isSupplementTo"}],
    "creators": [{"name": "Norouzi, Ebrahim"}],
}


def md5(body: bytes) -> str:
    return hashlib.md5(body).hexdigest()


def make(tmp_path, name, content):
    (tmp_path / name).write_bytes(content)
    return tmp_path / name


class Resp:
    def __init__(self, body=None, status=200):
        self.body, self.status_code = body or {}, status

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:   # as requests does: an HTTPError, which is an OSError
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeZenodo:
    """Stands in for the requests module, with one draft (99) and its bucket (b1);
    records every call. The bucket keeps what each upload sent, and the draft lists
    its files as Zenodo's legacy API does: filename, filesize and MD5 checksum."""

    def __init__(self, reserve=True, inherited=True):
        self.calls, self.reserve, self.metadata = [], reserve, None
        self.headers, self.params, self.timeouts, self.sent = [], [], [], []
        # a new version's draft starts with the previous version's files
        self.files = ({"f1": ("corpus.zip", b"v1"),
                       "f2": ("odp-reuse-metadata-v1.2.0.tar.gz", b"v1")} if inherited else {})

    def _log(self, method, url, headers=None, params=None, timeout=None, **kw):
        path = url.replace(BASE, "")
        self.calls.append((method, path, kw))
        self.headers.append((method, path, headers))
        self.params.append((method, path, params))
        self.timeouts.append((method, path, timeout))

    def listing(self):
        return [{"id": fid, "filename": name, "filesize": len(body), "checksum": md5(body),
                 "links": {}} for fid, (name, body) in self.files.items()]

    def get(self, url, params=None, timeout=None, headers=None):
        self._log("GET", url, headers, params, timeout)
        if url.endswith("/api/records/17751740"):        # concept -> newest version
            return Resp({"id": 21808321, "links": {
                "latest": f"{BASE}/api/records/21808321/versions/latest"}})
        if url.endswith("/api/deposit/depositions/99"):
            return Resp({"id": 99, "files": self.listing(),
                         "links": {"bucket": f"{BASE}/api/files/b1",
                                   "html": f"{BASE}/deposit/99"},
                         "metadata": dict(INHERITED)})
        return Resp(status=404)

    def post(self, url, params=None, timeout=None, headers=None):
        self._log("POST", url, headers, params, timeout)
        if url.endswith("/depositions/21808321/actions/newversion"):
            return Resp({"links": {"latest_draft": f"{BASE}/api/deposit/depositions/99"}})
        if url.endswith("/depositions/99/actions/publish"):
            return Resp({"doi": "10.5281/zenodo.99", "conceptdoi": "10.5281/zenodo.17751740"})
        return Resp(status=404)

    def put(self, url, params=None, json=None, data=None, timeout=None, headers=None):
        name = url.rsplit("/", 1)[-1]
        self._log("PUT", url, headers, params, timeout, json=json, name=name)
        if url.endswith("/depositions/99"):
            self.metadata = json["metadata"]
            md = dict(json["metadata"])
            if self.reserve:
                md["prereserve_doi"] = {"doi": "10.5281/zenodo.99", "recid": 99}
            return Resp({"id": 99, "metadata": md})
        if "/files/b1/" in url:
            body = data.read() if hasattr(data, "read") else bytes(data or b"")
            self.sent.append((name, body))       # what this attempt sent
            return self.bucket_put(name, body)
        return Resp()

    def bucket_put(self, name, body):
        """Zenodo stores the file under its name, replacing a file of that name."""
        self.files = {k: v for k, v in self.files.items() if v[0] != name}
        self.files[f"id-{name}"] = (name, body)
        return Resp({"key": name, "size": len(body), "checksum": f"md5:{md5(body)}"}, 201)

    def delete(self, url, params=None, timeout=None, headers=None):
        self._log("DELETE", url, headers, params, timeout)
        if "/files/" in url:
            self.files.pop(url.rsplit("/", 1)[-1], None)
        return Resp(status=204)


@pytest.fixture
def fake(monkeypatch):
    z = FakeZenodo()
    monkeypatch.setattr(zp, "requests", z)
    return z


@pytest.fixture
def draft(monkeypatch):
    """A draft whose inherited files open_draft has cleared."""
    z = FakeZenodo(inherited=False)
    monkeypatch.setattr(zp, "requests", z)
    return z


@pytest.fixture
def slept(monkeypatch):
    """The pauses between attempts, recorded instead of slept."""
    pauses = []
    monkeypatch.setattr(zp.time, "sleep", pauses.append)
    return pauses


def test_the_newest_version_is_found_through_the_concept_record(fake):
    # Zenodo answers /records/<concept> with the newest version; its links.latest
    # ends in "/versions/latest", which the old code tried to read as an id.
    assert zp.latest_version_id(BASE, "t", 17751740) == 21808321


def test_a_new_version_keeps_the_inherited_metadata(fake):
    draft = zp.open_draft(BASE, "t", 17751740,
                          overrides={"title": "ODP-Reuse", "description": "new"},
                          version="v1.3.0", notes="Adds 80 ontologies.", today="2026-12-01")

    md = fake.metadata
    assert md["communities"] == INHERITED["communities"]
    assert md["related_identifiers"] == INHERITED["related_identifiers"]
    assert "doi" not in md
    assert (md["title"], md["description"]) == ("ODP-Reuse", "new")
    assert (md["version"], md["publication_date"], md["notes"]) == (
        "1.3.0", "2026-12-01", "Adds 80 ontologies.")
    assert draft == {"draft_id": 99, "doi": "10.5281/zenodo.99",
                     "url": f"{BASE}/deposit/99", "concept": 17751740}


def test_files_inherited_from_the_previous_version_are_cleared(fake):
    zp.open_draft(BASE, "t", 17751740, overrides={}, version="v1.3.0", today="2026-12-01")

    deleted = [u for m, u, _ in fake.calls if m == "DELETE"]
    assert deleted == ["/api/deposit/depositions/99/files/f1",
                       "/api/deposit/depositions/99/files/f2"]


def test_without_a_reserved_doi_the_record_id_names_it(monkeypatch):
    z = FakeZenodo(reserve=False)
    monkeypatch.setattr(zp, "requests", z)

    draft = zp.open_draft(BASE, "t", 17751740, overrides={}, version="1.3.0", today="2026-12-01")

    assert draft["doi"] == "10.5281/zenodo.99"


def test_upload_puts_each_file_into_the_draft_bucket(draft, tmp_path, slept):
    files = [make(tmp_path, "corpus.zip", b"corpus bytes"),
             make(tmp_path, "corpus-hashed.zip", b"hashed bytes")]

    zp.upload(BASE, "t", 99, files)

    assert draft.sent == [("corpus.zip", b"corpus bytes"), ("corpus-hashed.zip", b"hashed bytes")]
    assert slept == []


def test_publish_returns_the_version_doi_and_discard_deletes_the_draft(fake):
    assert zp.publish(BASE, "t", 99) == "10.5281/zenodo.99"

    zp.discard(BASE, "t", 99)

    assert ("DELETE", "/api/deposit/depositions/99", {}) in fake.calls


def test_every_request_names_the_client(fake, tmp_path, slept):
    # Zenodo asks automated clients for a clear, identifiable User-Agent and may
    # rate-limit or block generic ones such as python-requests' default
    # (developers.zenodo.org, "Rate limiting"); the dry run of 18 Dec 2026 got
    # 403 Forbidden on the anonymous concept lookup from a GitHub runner.
    zp.latest_version_id(BASE, "", 17751740)
    zp.open_draft(BASE, "t", 17751740, overrides={}, version="v1.3.0", today="2026-12-01")
    zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"x")])
    zp.publish(BASE, "t", 99)
    zp.discard(BASE, "t", 99)

    agents = [(h or {}).get("User-Agent", "") for _, _, h in fake.headers]
    assert len(agents) == len(fake.calls) == 12   # 1 + open 6 + upload 3 + 1 + 1
    assert all(a.startswith("ODP-Reuse-release/") for a in agents), agents
    assert set(agents) == {zp.USER_AGENT}
    assert re.fullmatch(r"ODP-Reuse-release/\S+ \(\+https://github\.com/ISE-FIZKarlsruhe/ODP-Reuse\)",
                        zp.USER_AGENT)


def test_the_token_travels_in_a_header_never_in_a_url(fake, tmp_path, slept):
    # Zenodo recommends the Authorization header ("Using access tokens"); a token
    # in the URL shows in every error message and traceback that names the URL
    zp.open_draft(BASE, "s3cr3t", 17751740, overrides={}, version="v1.3.0", today="2026-12-01")
    zp.upload(BASE, "s3cr3t", 99, [make(tmp_path, "corpus.zip", b"x")])
    zp.publish(BASE, "s3cr3t", 99)
    zp.discard(BASE, "s3cr3t", 99)

    for (method, path, params), (_, _, headers) in zip(fake.params, fake.headers):
        assert "s3cr3t" not in path + repr(params), (method, path, params)
        if path == "/api/records/17751740":        # the public concept lookup
            assert "Authorization" not in (headers or {})
        else:
            assert (headers or {}).get("Authorization") == "Bearer s3cr3t", (method, path)
    assert len(fake.params) == 11                  # open 6 + upload 3 + 1 + 1


def test_no_request_waits_forever(fake, tmp_path, slept):
    # with no timeout a stalled upload would hang the job until GitHub cancels it,
    # and a cancelled job keeps its draft; a stall that raises is tried again
    zp.open_draft(BASE, "t", 17751740, overrides={}, version="v1.3.0", today="2026-12-01")
    zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"x")])
    zp.publish(BASE, "t", 99)
    zp.discard(BASE, "t", 99)

    for method, path, t in fake.timeouts:
        # a number or a (connect, read) pair: None in either place waits for ever,
        # and requests rejects a list
        parts = t if type(t) is tuple else (t,)
        assert len(parts) in (1, 2), (method, path, t)
        assert all(type(p) in (int, float) and p > 0 for p in parts), (method, path, t)
    # the upload: a minute without progress while sending, a quarter of an hour
    # for the answer once the file is sent
    assert [t for _, path, t in fake.timeouts if "/files/b1/" in path] == [(60, 900)]


def test_a_token_read_with_a_line_break_is_used_without_it(draft, tmp_path, slept, monkeypatch):
    # a secret saved with a trailing newline: requests refuses such a header and
    # prints it, token and all, in its error message
    monkeypatch.setenv("ZENODO_TOKEN", "s3cr3t\n")

    zp.main(["--step", "upload", "--draft-id", "99",
             "--files", str(make(tmp_path, "corpus.zip", b"x"))])

    assert {(h or {}).get("Authorization") for _, _, h in draft.headers} == {"Bearer s3cr3t"}


def test_an_error_answer_is_shown_with_its_text(monkeypatch, capsys):
    # Zenodo's block page names a Reference ID to quote when asking support: the
    # page's markup is dropped, and the ID is found even far into the page.
    page = ("<!DOCTYPE html><html><head><style>" + "p{margin:0}" * 60 + "</style>"
            "<title>Access blocked</title></head><body><h1>You are being blocked</h1>\n"
            "<p>" + "Too many requests from your address. " * 10 + "</p>"
            "<p>Reference ID: 7f3a-91c2</p></body></html>")

    class Blocked(FakeZenodo):
        def get(self, url, params=None, timeout=None, headers=None):
            r = Resp(status=403)
            r.text = page
            return r

    monkeypatch.setattr(zp, "requests", Blocked())
    with pytest.raises(requests.HTTPError):
        zp.latest_version_id(BASE, "", 17751740)

    err = capsys.readouterr().err
    assert "HTTP 403" in err and "Access blocked You are being blocked" in err
    assert "<" not in err and "margin" not in err
    assert "Reference ID 7f3a-91c2" in err


def test_an_unreadable_error_answer_still_raises_the_http_error(monkeypatch, capsys):
    # e.g. a streamed error body that breaks off: the status must still be reported
    class Broken(Resp):
        @property
        def text(self):
            raise OSError("connection broken")

    class Failing(FakeZenodo):
        def get(self, url, params=None, timeout=None, headers=None):
            return Broken(status=503)

    monkeypatch.setattr(zp, "requests", Failing())
    with pytest.raises(requests.HTTPError, match="HTTP 503"):
        zp.latest_version_id(BASE, "", 17751740)

    err = capsys.readouterr().err
    assert "HTTP 503" in err and "unreadable" in err


class FlakyBucket(FakeZenodo):
    """The bucket answers ``status`` to the first ``fails`` uploads of each file and
    keeps nothing of them."""

    def __init__(self, fails, status=500):
        super().__init__(inherited=False)
        self.fails, self.status, self.seen = fails, status, {}

    def bucket_put(self, name, body):
        self.seen[name] = self.seen.get(name, 0) + 1
        if self.seen[name] <= self.fails:
            return Resp(status=self.status)
        return super().bucket_put(name, body)


class Breaking(FakeZenodo):
    """The connection of the first ``breaks`` uploads breaks off (or stalls)."""

    def __init__(self, breaks, error=ConnectionResetError):
        super().__init__(inherited=False)
        self.breaks, self.error = breaks, error

    def bucket_put(self, name, body):
        if self.breaks:
            self.breaks -= 1
            raise self.error("connection reset by peer")
        return super().bucket_put(name, body)


@pytest.mark.parametrize("status", [400, 500, 502, 503, 504])
def test_an_upload_the_server_fails_is_tried_again(monkeypatch, tmp_path, slept, capsys, status):
    # Zenodo's nginx answered 500 to the upload of corpus.zip in the dry run of
    # 18 Dec 2026, and zenodo-rdm answers a failure it handles while storing an
    # upload with 400; a PUT into the bucket replaces the file, so it can be repeated
    z = FlakyBucket(fails=1, status=status)
    monkeypatch.setattr(zp, "requests", z)
    corpus, hashed = b"corpus bytes", b"hashed bytes"

    zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", corpus),
                              make(tmp_path, "corpus-hashed.zip", hashed)])

    # every attempt sent the whole file, not what an earlier attempt left unread
    assert z.sent == [("corpus.zip", corpus)] * 2 + [("corpus-hashed.zip", hashed)] * 2
    assert slept == [60, 60]
    assert f"HTTP {status}" in capsys.readouterr().err


def test_each_file_has_three_tries_of_its_own(monkeypatch, tmp_path, slept):
    z = FlakyBucket(fails=2)
    monkeypatch.setattr(zp, "requests", z)

    zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"corpus bytes"),
                              make(tmp_path, "corpus-hashed.zip", b"hashed bytes")])

    assert [name for name, _ in z.sent] == ["corpus.zip"] * 3 + ["corpus-hashed.zip"] * 3
    assert slept == [60] * 4


def test_a_file_of_several_blocks_is_checked_whole(draft, tmp_path, slept):
    body = bytes(range(256)) * (3 * 4096) + b"7 bytes"     # 3 MiB and 7 bytes

    zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", body)])

    assert zp.md5_of(tmp_path / "corpus.zip") == md5(body)


def test_an_upload_stops_after_three_tries(monkeypatch, tmp_path, slept):
    z = FlakyBucket(fails=5)
    monkeypatch.setattr(zp, "requests", z)

    with pytest.raises(requests.HTTPError, match="HTTP 500"):
        zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"x")])

    assert len(z.sent) == 3 and slept == [60, 60]


def test_an_upload_the_server_refuses_is_not_tried_again(monkeypatch, tmp_path, slept):
    # requests' HTTPError is an OSError too: a refusal must not count as a broken
    # connection
    class Refusing(FakeZenodo):
        def bucket_put(self, name, body):
            return Resp(status=403)

    z = Refusing(inherited=False)
    monkeypatch.setattr(zp, "requests", z)

    with pytest.raises(requests.HTTPError, match="HTTP 403"):
        zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"x")])

    assert len(z.sent) == 1 and slept == []


@pytest.mark.parametrize("error", [ConnectionResetError, requests.ConnectionError,
                                   requests.ReadTimeout])
def test_an_upload_whose_connection_breaks_or_stalls_is_tried_again(
        monkeypatch, tmp_path, slept, capsys, error):
    z = Breaking(breaks=1, error=error)
    monkeypatch.setattr(zp, "requests", z)

    zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"corpus bytes")])

    assert z.sent == [("corpus.zip", b"corpus bytes")] * 2
    assert slept == [60]
    assert error.__name__ in capsys.readouterr().err


def test_an_upload_whose_connection_breaks_every_time_stops_with_the_error(
        monkeypatch, tmp_path, slept):
    z = Breaking(breaks=5)
    monkeypatch.setattr(zp, "requests", z)

    with pytest.raises(ConnectionResetError):
        zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"x")])

    assert len(z.sent) == 3 and slept == [60, 60]


@pytest.mark.parametrize("held", [lambda body: body[:-1],    # cut short
                                  lambda body: body[::-1],   # as long, other bytes
                                  None],                     # not there at all
                         ids=["short", "altered", "missing"])
def test_an_upload_is_checked_against_what_the_draft_holds(monkeypatch, tmp_path, slept, held):
    # an answer of 201 says that a file was stored, not that it is this file
    class Lossy(FakeZenodo):
        def bucket_put(self, name, body):
            if held is None:
                return Resp({"key": name}, 201)
            return super().bucket_put(name, held(body))

    monkeypatch.setattr(zp, "requests", Lossy(inherited=False))

    with pytest.raises(RuntimeError, match="corpus.zip"):
        zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"corpus bytes")])


def test_a_file_left_in_the_draft_is_caught(fake, tmp_path, slept):
    # it would be published with the new files: here the previous version's
    # metadata archive, which open_draft did not clear
    with pytest.raises(RuntimeError, match=r"odp-reuse-metadata-v1\.2\.0\.tar\.gz"):
        zp.upload(BASE, "t", 99, [make(tmp_path, "corpus.zip", b"corpus bytes")])

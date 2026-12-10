"""build_provenance.py --previous: provenance.csv for a quarterly version.

A quarterly harvest only adds ontologies, and the logs and snapshots the
earlier rows were built from (the original build's download log, the P&R
zips, the artifacts of earlier harvests) are not on the runner. So an update
keeps every row of the released provenance.csv as it is, builds rows only for
the ontologies the harvest added (from that harvest's own download log and
manifest, and the added files), and asks the GitHub API only about
repositories the licence cache does not hold yet.
"""
import csv
import json

import pytest

import build_provenance as bp
from test_build_provenance import LOG_COLUMNS, fx, log_row, run, write_csv  # noqa: F401  (fixture)

NEW_URL = "https://github.com/delta/new/blob/6666666666666666666666666666666666666666/onto/new.owl"
NEW_ID = "delta_new_new"


def read(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture()
def update(fx):  # noqa: F811
    """The released provenance.csv, then a harvest that adds one ontology."""
    run(fx)
    previous = fx["tmp"] / "provenance.csv"
    rows = read(previous)
    # a released row is kept as released, not recomputed from today's inputs
    rows[0]["license_spdx"] = "AS-RELEASED"
    # and a released row whose ontology the release no longer has is not kept
    rows.append({**rows[-1], "ontology_id": "zz_gone_row"})
    with previous.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=bp.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    additions = fx["tmp"] / "corpus-additions"
    f = additions / "github" / NEW_ID / f"{NEW_ID}.owl"
    f.parent.mkdir(parents=True)
    f.write_text('<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
                 ' xmlns:owl="http://www.w3.org/2002/07/owl#">\n'
                 '<owl:Ontology rdf:about="http://ex.org/new"/>\n</rdf:RDF>\n', encoding="utf-8", newline="\n")
    sha = bp.sha256_file(f)
    manifest = read(fx["release"] / "MANIFEST.csv")
    manifest.append({**manifest[0], "ontology_id": NEW_ID, "dataset": "github", "content_sha256": sha})
    write_csv(fx["release"] / "MANIFEST.csv", list(manifest[0]), [list(r.values()) for r in manifest])

    harvest = fx["tmp"] / "harvest-3"
    write_csv(harvest / "github_dataset" / "download_log.csv", LOG_COLUMNS,
              [log_row(NEW_ID, "delta/new", NEW_URL, f.stat().st_size)])
    write_csv(harvest / "out" / "MANIFEST.csv", ["ontology_id", "dataset", "content_sha256"],
              [[NEW_ID, "github", sha]])
    added = harvest / "merge" / "added.csv"
    write_csv(added, ["dataset", "ontology_id"], [["github", NEW_ID]])
    return {**fx, "previous": previous, "additions": additions, "harvest3": harvest, "added": added}


def run_update(u, *extra):
    out = u["tmp"] / "provenance-new.csv"
    rc = bp.main(["--release", str(u["release"]), "--corpus", str(u["additions"]),
                  "--previous", str(u["previous"]),
                  "--harvest-added", str(u["added"]), "49000000000", "2027-01-01", str(u["harvest3"]),
                  "--licence-cache", str(u["cache"]), "--out", str(out), *extra])
    assert rc == 0
    return read(out)


def test_an_update_keeps_the_released_rows_and_adds_the_new_ones(update):
    rows = run_update(update)
    released = {(r["dataset"], r["ontology_id"]): r for r in read(update["previous"])}
    got = {(r["dataset"], r["ontology_id"]): r for r in rows}

    manifest = {(r["dataset"], r["ontology_id"]) for r in read(update["release"] / "MANIFEST.csv")}
    assert set(got) == manifest                                  # one row per MANIFEST row, no more
    assert ("noOBO", "zz_gone_row") not in got and ("OBO", "zz_gone_row") not in got
    for k in manifest - {("github", NEW_ID)}:
        assert got[k] == released[k]                             # as released, byte for byte
    assert "AS-RELEASED" in {r["license_spdx"] for r in rows}
    new = got[("github", NEW_ID)]
    assert new["source_kind"] == "github_search_harvest"
    assert new["harvest_run"] == "49000000000"
    assert new["retrieved_at"] == "2027-01-01"
    assert new["source_url"] == NEW_URL
    assert new["content_check"] == "sha256"
    assert [(r["dataset"], r["ontology_id"]) for r in rows] == sorted(got)


def test_an_update_asks_the_api_only_about_repositories_not_cached(update, monkeypatch):
    calls = []

    def fake(repo):
        calls.append(repo)
        return {"status": 200, "full_name": repo, "license_spdx": "Apache-2.0"}

    monkeypatch.setattr(bp, "fetch_repository", fake)
    rows = run_update(update, "--fetch-licences")

    assert calls == ["delta/new"]
    new = next(r for r in rows if r["ontology_id"] == NEW_ID)
    assert (new["license_spdx"], new["license_source"]) == ("Apache-2.0", "github_repository")
    assert "delta/new" in json.loads(update["cache"].read_text(encoding="utf-8"))


def test_a_full_build_still_needs_the_original_download_log(fx, capsys):  # noqa: F811
    with pytest.raises(SystemExit):
        bp.main(["--release", str(fx["release"]), "--corpus", str(fx["corpus"]),
                 "--licence-cache", str(fx["cache"]), "--out", str(fx["tmp"] / "p.csv")])
    assert "--original-log" in capsys.readouterr().err

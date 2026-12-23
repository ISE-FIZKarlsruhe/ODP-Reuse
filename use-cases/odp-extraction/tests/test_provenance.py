"""extractbench/provenance.py: path-free run metadata (review C-4, M11).

Every metadata file the UC1 tools write (gt_meta, run_meta, score_meta, the
Ławrynowicz mining stats) is committed or archived with the raw outputs on the
GitHub release, so it must name its inputs by file name and SHA-256, never by
a local path, and it must say which code produced it: the commit, whether the
working tree differed from it, and a digest of the code files actually used.
"""
import hashlib

from conftest import REPO, USECASE

from extractbench import provenance as P


def test_file_ref_names_a_file_by_name_and_content(tmp_path):
    f = tmp_path / "deep" / "gt_hosts.jsonl"
    f.parent.mkdir()
    f.write_bytes(b"abc\n")
    ref = P.file_ref(f)
    assert ref == {"name": "gt_hosts.jsonl",
                   "sha256": hashlib.sha256(b"abc\n").hexdigest()}
    assert P.file_ref(tmp_path / "missing.csv") == {"name": "missing.csv",
                                                    "sha256": ""}


def test_absolute_paths_are_found_anywhere_in_a_metadata_object():
    meta = {"release": "release-iri", "gt": "benchmark/uc1/v2.0.0",
            "a": "C:\\Users\\someone\\corpus", "b": ["ok", "/home/runner/x"],
            "c": {"d": "file:///C:/tmp/v140/corpus/x.owl#A",
                  "e": "C:/odp200/plain", "f": 3, "g": None},
            "argv": ["run_uc1.py", "--out", "results/uc1-v200-plain"]}
    found = P.absolute_paths_in(meta)
    assert sorted(found) == sorted([
        "C:\\Users\\someone\\corpus", "/home/runner/x",
        "file:///C:/tmp/v140/corpus/x.owl#A", "C:/odp200/plain"])
    assert P.absolute_paths_in({"x": "http://www.mydata.org/abc",
                                "y": "noOBO/o2/o2.ttl", "z": "a:b"}) == []


def test_argv_keeps_repository_paths_relative_and_drops_the_rest():
    argv = [str(USECASE / "tools" / "run_uc1.py"), "--population",
            str(USECASE / "benchmark" / "uc1" / "gt_hosts.jsonl"),
            "--corpus-root", "C:\\odp200\\hashed", "--variant", "hashed",
            "--out", "results/uc1-v200-hashed"]
    out = P.sanitize_argv(argv, REPO)
    assert out == ["use-cases/odp-extraction/tools/run_uc1.py", "--population",
                   "use-cases/odp-extraction/benchmark/uc1/gt_hosts.jsonl",
                   "--corpus-root", ".../hashed", "--variant", "hashed",
                   "--out", "results/uc1-v200-hashed"]
    assert P.absolute_paths_in(out) == []


# A path is a Windows drive or UNC path, or a POSIX path, by its form, not by
# the OS that writes the metadata. Read by the host's os.path, "C:\odp200\hashed"
# was a relative name on Linux: kept whole, or placed under the repository when
# the tool ran inside it (the test above failed on Linux).
def test_argv_reads_windows_and_posix_paths_alike_on_every_os():
    win = P.sanitize_argv(["C:\\srv\\repo\\tools\\x.py", "D:/data/corpus/hashed",
                           "\\\\host\\share\\hashed", "/home/runner/hashed"], "C:\\srv\\repo")
    posix = P.sanitize_argv(["/srv/repo/tools/x.py", "/data/corpus/hashed",
                             "C:\\odp200\\hashed", "\\\\host\\share\\hashed"], "/srv/repo")
    assert win == posix == ["tools/x.py", ".../hashed", ".../hashed", ".../hashed"]


def test_rel_to_gives_the_same_answer_on_every_os():
    assert P.rel_to("C:\\srv\\repo\\release-iri", "C:\\srv\\repo") == "release-iri"
    assert P.rel_to("c:/SRV/repo/Tools/X.py", "C:\\srv\\repo") == "Tools/X.py"
    assert P.rel_to("/srv/repo/release-iri", "/srv/repo") == "release-iri"
    # a path of one form is never inside a folder of the other
    assert P.rel_to("/srv/repo/x", "C:\\srv\\repo") is None
    assert P.rel_to("C:\\srv\\repo\\x", "/srv/repo") is None


def test_a_token_that_holds_a_path_is_not_a_repository_path(monkeypatch):
    # rel_to read such a token as a name in the working folder: run inside the
    # repository, the token was kept, machine path and all
    monkeypatch.chdir(REPO)
    out = P.sanitize_argv(["file:///C:/odp200/hashed", "--corpus-root=/home/runner/hashed"], REPO)
    assert out[0] == ".../hashed"
    assert P.absolute_paths_in(out) == []


def test_git_state_records_the_commit_and_a_dirty_flag(tmp_path):
    st = P.git_state(REPO)
    assert len(st["commit"]) == 40 and isinstance(st["dirty"], bool)
    assert P.absolute_paths_in(st) == []
    none = P.git_state(tmp_path)          # not a repository
    assert none["commit"] == "" and none["dirty"] is None


def test_code_digest_changes_with_any_code_file(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\n")
    b.write_text("y = 2\n")
    d1 = P.code_digest([a, b], tmp_path)
    assert d1 == P.code_digest([b, a], tmp_path)          # order-free
    b.write_text("y = 3\n")
    assert P.code_digest([a, b], tmp_path)["sha256"] != d1["sha256"]
    assert d1["n_files"] == 2 and P.absolute_paths_in(d1) == []


def test_code_digest_is_that_of_the_text_git_stores(tmp_path):
    # a Windows checkout (core.autocrlf) has CRLF where git stores LF: the
    # digest must be the same on both, or no Windows run matches its commit
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    lf.mkdir()
    crlf.mkdir()
    (lf / "a.py").write_bytes(b"x = 1\ny = 2\n")
    (crlf / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert P.code_digest([lf / "a.py"], lf) == P.code_digest([crlf / "a.py"], crlf)
    (crlf / "a.py").write_bytes(b"x = 1\r\ny = 3\r\n")
    assert P.code_digest([lf / "a.py"], lf) != P.code_digest([crlf / "a.py"], crlf)


# ------------------------------------------- machine paths in IRIs (C-7 item 4)
def test_file_iris_that_carry_a_machine_path_are_found():
    iris = [
        "http://example.org/o1#A",                                # fine
        "file:///C:/tmp/v140/corpus/github/x/x.ttl#B",            # drive letter
        "file:///home/runner/work/ODP-Reuse/corpus/x.owl#C",      # CI home
        "file:///c/Users/someone/corpus/x.owl#D",                 # Git Bash form
        "file:///data/ontologies/corpus/github/x/x.owl#E",        # under the root
        "file:///odp-reuse/github/x/x.ttl#F",                     # a fixed base
        "urn:odp-reuse:github/x/x.ttl#G",                         # a fixed base
    ]
    bad = P.machine_path_iris(iris, roots=["/data/ontologies/corpus"])
    assert bad == iris[1:5]


def test_a_root_given_with_backslashes_or_another_case_is_still_found():
    iri = "file:///D:/Work/Corpus%20v2/github/x/x.owl#A"
    assert P.machine_path_iris([iri], roots=["d:\\work\\corpus v2"]) == [iri]
    assert P.redact(iri, roots=["d:\\work\\corpus v2"]) == \
        "file:///<corpus-root>/github/x/x.owl#A"


# ------------------------------------- what pack_uc1.py may publish (C-4)
def test_machine_paths_are_found_in_text_and_iris_but_a_fixed_base_passes():
    obj = {
        "error": r"parse_error: BadSyntax: at C:\tmp\v2\corpus\github\x.owl",
        "detail": ["see /home/runner/work/x.ttl", "github/x/x.ttl line 3"],
        "entities": ["http://example.org/o#A",
                     "file:///odp-reuse/corpus/github/x/x.ttl#Local",
                     "file:///C:/Users/someone/corpus/github/x/x.ttl#B",
                     "http://www.mydata.org/2b9f0c"],
        "note": "resolved against file:///odp-reuse/corpus/noOBO/y/y.owl",
        "bad_note": "resolved against file:///home/someone/corpus/y.owl#C",
    }
    found = P.machine_paths_in(obj)
    assert sorted(found) == sorted([
        r"parse_error: BadSyntax: at C:\tmp\v2\corpus\github\x.owl",
        "see /home/runner/work/x.ttl",
        "file:///C:/Users/someone/corpus/github/x/x.ttl#B",
        "resolved against file:///home/someone/corpus/y.owl#C"])


def test_a_run_tree_digest_covers_the_files_the_scorer_reads(tmp_path):
    run = tmp_path / "uc1-run"
    (run / "onto" / "github").mkdir(parents=True)
    (run / "onto" / "github" / "a.json").write_text('{"x": 1}')
    (run / "run_meta.json").write_text("{}")
    d1 = P.run_tree_digest(run)
    assert d1["name"] == "uc1-run" and d1["n_files"] == 2
    (run / "onto" / "github" / "a.tmp123").write_text("partial")   # ignored
    (run / "notes.txt").write_text("not read by the scorer")         # ignored
    assert P.run_tree_digest(run) == d1
    (run / "onto" / "github" / "a.json").write_text('{"x": 2}')
    assert P.run_tree_digest(run)["sha256"] != d1["sha256"]
    assert [f.name for f in P.run_tree_files(run)] == ["a.json",
                                                       "run_meta.json"]

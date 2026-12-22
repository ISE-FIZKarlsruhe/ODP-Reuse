"""tools/pack_uc1.py: the raw UC1 outputs as one deterministic tar.gz (review C-4).

The run_uc1.py trees and the run_method_eval.py predictions are not committed;
they go to the GitHub release of the version as one archive, whose SHA-256
score_uc1.py records (``--raw-archive``).  So the archive must publish no
machine path, a reader must be able to tie every archived file to the number
it produced, and packing the same outputs twice must give the same bytes:
member names relative to one root and sorted; fixed times, owners and modes; a
gzip header without a file name or a time.
"""
import gzip
import hashlib
import json
import os
import shutil
import tarfile

import pytest

import pack_uc1
from extractbench import provenance as P

ROOT = "uc1-v2.0.0-raw"
ENTS = ["http://example.org/o#A", "http://example.org/o#B"]
DEGENERATE = ("all_in_one", "singletons")
METHODS = ("all_in_one", "connected_components", "singletons", "law_ap",
           "law_cfp")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _run_tree(src, variant, ents=ENTS):
    run = src / f"uc1-v200-{variant}"
    for ds, oid in (("github", "o1"), ("noOBO", "p1")):
        rec = {"schema": 2, "dataset": ds, "ontology_id": oid,
               "variant": variant, "main_file": f"{ds}/{oid}/{oid}.ttl",
               "entities": ents, "embedders": {}, "error": "",
               "timing": {"total": 1.0}}
        key = hashlib.sha1(oid.encode("utf-8")).hexdigest()[:16]
        _write(run / "onto" / ds / f"{key}.json",
               json.dumps(rec, separators=(",", ":")))
    _write(run / "run_meta.json", json.dumps(
        {"tool": "run_uc1.py", "variant": variant, "corpus_root": variant},
        indent=2))
    return run


def _methods_dir(src, variant):
    d = src / f"uc1-v200-methods-{variant}"
    lines = [json.dumps({"corpus": variant, "dataset": "github",
                         "ontology": "o1", "method": m, "n_entities": 2,
                         "n_clusters": 1, "scored": True,
                         "clusters": [ENTS]}) for m in METHODS]
    _write(d / "predictions.jsonl", "\n".join(lines) + "\n")
    _write(d / "run_meta.json", json.dumps({"tool": "run_method_eval.py",
                                            "corpus": variant}))
    _write(d / "lawrynowicz_mining_stats.json",
           json.dumps({"min_support": 7, "hit_max_size": 0}))
    _write(d / "methods_skipped.csv", "dataset,ontology,reason,detail\n"
           "github,o9,parse_error,BadSyntax: github/o9/o9.ttl line 3\n")
    _write(d / "methods_results.csv", "legacy matched F1\n")       # not packed
    _write(d / "methods_per_ontology.jsonl", "{}\n")                # not packed
    return d


def _sources(src):
    return {"run_hashed": _run_tree(src, "hashed"),
            "run_plain": _run_tree(src, "plain"),
            "methods_hashed": _methods_dir(src, "hashed"),
            "methods_plain": _methods_dir(src, "plain")}


def _args(s):
    return ["--run", f"hashed={s['run_hashed']}",
            "--run", f"plain={s['run_plain']}",
            "--methods", f"hashed={s['methods_hashed']}",
            "--methods", f"plain={s['methods_plain']}"]


def _pack(out, *args):
    return pack_uc1.main(["--out", str(out), *args])


@pytest.fixture
def packed(tmp_path):
    s = _sources(tmp_path / "src")
    out = tmp_path / "packed" / f"{ROOT}.tar.gz"
    assert _pack(out, *_args(s)) == 0
    return s, out


def _read(tf, name):
    return tf.extractfile(f"{ROOT}/{name}").read()


# ----------------------------------------------------------------- layout
def test_members_are_relative_to_one_root_and_sorted(packed):
    s, out = packed
    with tarfile.open(out, "r:gz") as tf:
        names = tf.getnames()
    assert names == sorted(names)
    assert all(n.startswith(f"{ROOT}/") for n in names)
    for n in names:
        parts = n.split("/")
        assert "\\" not in n and ":" not in n and ".." not in parts
    rel = {n[len(ROOT) + 1:] for n in names}
    for v in ("hashed", "plain"):
        assert {f"uc1-v200-{v}/run_meta.json",
                f"uc1-v200-methods-{v}/predictions.jsonl",
                f"uc1-v200-methods-{v}/run_meta.json",
                f"uc1-v200-methods-{v}/lawrynowicz_mining_stats.json",
                f"uc1-v200-methods-{v}/methods_skipped.csv"} <= rel
        assert len([r for r in rel
                    if r.startswith(f"uc1-v200-{v}/onto/")]) == 2
    assert {"SHA256SUMS", "pack_meta.json"} <= rel
    # what the scorer never reads is not published
    assert not any(r.endswith(("methods_results.csv",
                               "methods_per_ontology.jsonl")) for r in rel)


def test_member_times_owners_and_modes_are_fixed(tmp_path, packed):
    _s, out = packed
    with tarfile.open(out, "r:gz") as tf:
        for m in tf.getmembers():
            assert m.isfile() and m.mode == 0o644 and m.mtime == 0
            assert (m.uid, m.gid, m.uname, m.gname) == (0, 0, "", "")
    raw = out.read_bytes()
    assert raw[:2] == b"\x1f\x8b"
    assert raw[3] & 0x08 == 0                 # no file name in the header
    assert raw[4:8] == b"\x00\x00\x00\x00"    # no time in the header
    s = _sources(tmp_path / "src2")
    out2 = tmp_path / "packed2" / "x.tar.gz"
    assert _pack(out2, *_args(s), "--root", ROOT, "--mtime", "1767225600") == 0
    with tarfile.open(out2, "r:gz") as tf:
        assert {m.mtime for m in tf.getmembers()} == {1767225600}
    assert gzip.open(out2).read()             # a valid gzip stream


def test_packing_twice_gives_the_same_bytes_whatever_the_file_times(
        tmp_path, packed):
    s, out = packed
    # the same outputs, copied in reverse order to another place, with other
    # file times
    src2 = tmp_path / "elsewhere" / "deeper"
    files = sorted(p for d in s.values() for p in d.rglob("*") if p.is_file())
    for i, f in enumerate(reversed(files)):
        rel = f.relative_to(tmp_path / "src")
        dst = src2 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dst)
        os.utime(dst, (1_000_000 + i, 1_000_000 + i))
    s2 = {k: src2 / v.name for k, v in s.items()}
    out2 = tmp_path / "again" / f"{ROOT}.tar.gz"
    assert _pack(out2, *_args(s2)) == 0
    assert out2.read_bytes() == out.read_bytes()


# ----------------------------------------------------- traceability
def test_predictions_drop_the_degenerate_partitions_and_keep_their_source(
        tmp_path, packed):
    import score_uc1
    s, out = packed
    src = s["methods_hashed"] / "predictions.jsonl"
    with tarfile.open(out, "r:gz") as tf:
        meta = json.loads(_read(tf, "pack_meta.json"))
        arch = _read(tf, "uc1-v200-methods-hashed/predictions.jsonl")
    kept = [ln for ln in src.read_text(encoding="utf-8").splitlines()
            if json.loads(ln)["method"] not in DEGENERATE]
    assert arch.decode("utf-8").splitlines() == kept          # byte for byte
    assert [json.loads(ln)["method"] for ln in kept] == [
        "connected_components", "law_ap", "law_cfp"]
    entry = next(i for i in meta["inputs"]
                 if i["name"] == "uc1-v200-methods-hashed")
    assert entry["kind"] == "methods" and entry["variant"] == "hashed"
    pred = entry["predictions"]
    # score_meta.json names the scored file by the source hash
    assert pred["source"] == P.file_ref(src)
    assert pred["archived_sha256"] == hashlib.sha256(arch).hexdigest()
    assert pred["n_dropped"] == 2
    assert pred["dropped_methods"] == list(DEGENERATE)
    # the scorer reads the same predictions from either file
    x = tmp_path / "x.jsonl"
    x.write_bytes(arch)
    assert score_uc1.load_methods([x]) == score_uc1.load_methods([src])


def test_the_run_trees_are_archived_unchanged_and_listed(tmp_path, packed):
    s, out = packed
    x = tmp_path / "extracted"
    with tarfile.open(out, "r:gz") as tf:
        tf.extractall(x)
        meta = json.loads(_read(tf, "pack_meta.json"))
        sums = _read(tf, "SHA256SUMS").decode("utf-8").splitlines()
        names = tf.getnames()
    for v in ("hashed", "plain"):
        name = f"uc1-v200-{v}"
        # the digest score_meta.json records for the scored run tree
        assert P.run_tree_digest(x / ROOT / name) == \
            P.run_tree_digest(s[f"run_{v}"])
        entry = next(i for i in meta["inputs"] if i["name"] == name)
        assert entry["kind"] == "run" and entry["variant"] == v
        assert entry["tree"] == P.run_tree_digest(s[f"run_{v}"])
    listed = {}
    for ln in sums:
        sha, rel = ln.split("  ", 1)
        listed[rel] = sha
        assert hashlib.sha256((x / ROOT / rel).read_bytes()).hexdigest() == sha
    assert set(listed) == {n[len(ROOT) + 1:] for n in names} - {"SHA256SUMS"}
    assert list(listed) == sorted(listed)


def test_pack_meta_records_the_code_and_no_machine_path(packed):
    _s, out = packed
    with tarfile.open(out, "r:gz") as tf:
        meta = json.loads(_read(tf, "pack_meta.json"))
        texts = [tf.extractfile(m).read().decode("utf-8")
                 for m in tf.getmembers()]
    assert meta["tool"] == "pack_uc1.py" and meta["archive_root"] == ROOT
    assert len(meta["code"]["commit"]) == 40
    assert isinstance(meta["code"]["dirty"], bool)
    assert P.absolute_paths_in(meta) == []
    tmp = str(out.parent.parent)
    assert not any(tmp in t or tmp.replace("\\", "/") in t for t in texts)


# ------------------------------------------------------------- refusals
def _poison_run_meta(s):
    p = s["run_hashed"] / "run_meta.json"
    p.write_text(json.dumps({"corpus_root": "C:\\Users\\someone\\corpus"}))
    return "run_meta.json"


def _poison_entity(s):
    for p in (s["run_plain"] / "onto").rglob("*.json"):
        rec = json.loads(p.read_text())
        rec["entities"] = rec["entities"] + [
            "file:///C:/Users/someone/corpus/github/o1/o1.ttl#X"]
        p.write_text(json.dumps(rec))
        return p.name


def _poison_skipped(s):
    p = s["methods_plain"] / "methods_skipped.csv"
    p.write_text("dataset,ontology,reason,detail\ngithub,o9,parse_error,"
                 "BadSyntax at C:\\tmp\\v2\\corpus\\github\\o9\\o9.ttl\n")
    return "methods_skipped.csv"


def _poison_prediction(s):
    p = s["methods_hashed"] / "predictions.jsonl"
    rec = {"corpus": "hashed", "dataset": "github", "ontology": "o1",
           "method": "namespace", "clusters": [["file:///home/someone/x#A"]]}
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec) + "\n")
    return "predictions.jsonl"


def _poison_stats(s):
    p = s["methods_hashed"] / "lawrynowicz_mining_stats.json"
    p.write_text(json.dumps({"forests_from": "/home/runner/work/x"}))
    return "lawrynowicz_mining_stats.json"


@pytest.mark.parametrize("poison", [_poison_run_meta, _poison_entity,
                                    _poison_skipped, _poison_prediction,
                                    _poison_stats])
def test_a_machine_path_anywhere_is_refused_and_nothing_is_written(
        tmp_path, capsys, poison):
    s = _sources(tmp_path / "src")
    where = poison(s)
    out = tmp_path / "packed" / f"{ROOT}.tar.gz"
    assert _pack(out, *_args(s)) == 1
    assert not out.exists()
    assert not out.parent.exists() or list(out.parent.iterdir()) == []
    said = capsys.readouterr().out
    assert "[REFUSED]" in said and where in said


def test_entities_on_the_fixed_corpus_base_are_not_machine_paths(tmp_path):
    src = tmp_path / "src"
    s = {"run_plain": _run_tree(src, "plain", ents=ENTS + [
        "file:///odp-reuse/corpus/github/o1/o1.ttl#Local"])}
    out = tmp_path / "packed" / f"{ROOT}.tar.gz"
    assert _pack(out, "--run", f"plain={s['run_plain']}") == 0


def test_unfinished_records_are_not_packed(tmp_path):
    s = _sources(tmp_path / "src")
    (s["run_plain"] / "onto" / "github" / "0123abcd.tmp4242").write_text("{")
    out = tmp_path / "packed" / f"{ROOT}.tar.gz"
    assert _pack(out, *_args(s)) == 0
    with tarfile.open(out, "r:gz") as tf:
        assert not any(".tmp" in n for n in tf.getnames())


@pytest.mark.parametrize("bad", [
    "same_name", "no_onto", "no_predictions", "bad_variant", "bad_suffix",
    "nothing"])
def test_inputs_that_collide_or_are_incomplete_are_refused(tmp_path, bad):
    s = _sources(tmp_path / "src")
    out = tmp_path / "packed" / f"{ROOT}.tar.gz"
    args = _args(s)
    if bad == "same_name":
        other = tmp_path / "other" / s["run_plain"].name
        shutil.copytree(s["run_plain"], other)
        args += ["--run", f"hashed={other}"]
    elif bad == "no_onto":
        shutil.rmtree(s["run_plain"] / "onto")
    elif bad == "no_predictions":
        (s["methods_plain"] / "predictions.jsonl").unlink()
    elif bad == "bad_variant":
        args += ["--run", f"label={s['run_plain']}"]
    elif bad == "bad_suffix":
        out = tmp_path / "packed" / f"{ROOT}.zip"
    elif bad == "nothing":
        args = []
    with pytest.raises(SystemExit):
        _pack(out, *args)
    assert not out.exists()

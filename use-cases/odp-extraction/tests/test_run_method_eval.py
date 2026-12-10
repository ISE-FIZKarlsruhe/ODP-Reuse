"""tools/run_method_eval.py pins the same environment as run_uc1.py.

Asprino et al.'s step 1 runs SPARQL over an rdflib store and the Lawrynowicz
forest iterates one, so their output order depends on PYTHONHASHSEED.
"""
import json
import os
import subprocess
import sys

from conftest import USECASE
from test_make_gt import O1, PA, _write


def test_reference_runner_pins_the_environment_and_records_it(tmp_path):
    corpus = tmp_path / "mini"
    _write(corpus / "o1" / "o1.ttl", O1)
    _write(corpus / "o1" / "patterns" / "agentrole.ttl", PA)
    env = dict(os.environ, PYTHONHASHSEED="5")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.pop(k, None)
    r = subprocess.run(
        [sys.executable, str(USECASE / "tools" / "run_method_eval.py"),
         "--corpus", str(corpus), "--out", str(tmp_path / "out"),
         "--methods", "all_in_one", "namespace", "connected_components"],
        capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert meta["env"] == {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
                           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    assert (tmp_path / "out" / "predictions.jsonl").is_file()


def test_reference_runner_records_its_inputs_and_keeps_a_linked_root(tmp_path):
    from conftest import dir_link
    corpus = tmp_path / "mini"
    _write(corpus / "o1" / "o1.ttl", O1)
    short = dir_link(tmp_path / "short", corpus)
    r = subprocess.run(
        [sys.executable, str(USECASE / "tools" / "run_method_eval.py"),
         "--corpus", str(short), "--out", str(tmp_path / "out"),
         "--methods", "all_in_one"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert meta["inputs"]["corpus"] == "short"       # by name, never the path
    preds = (tmp_path / "out" / "predictions.jsonl").read_text(encoding="utf-8")
    assert '"ontology": "o1"' in preds                  # read through the link


def test_reference_runner_meta_is_path_free_and_records_the_code_state(
        tmp_path):
    # Review C-4: run_meta.json is archived with the predictions.
    from extractbench.provenance import absolute_paths_in
    corpus = tmp_path / "mini"
    _write(corpus / "o1" / "o1.ttl", O1)
    r = subprocess.run(
        [sys.executable, str(USECASE / "tools" / "run_method_eval.py"),
         "--corpus", str(corpus), "--out", str(tmp_path / "out"),
         "--methods", "all_in_one"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tmp_path / "out" / "run_meta.json").read_text())
    assert absolute_paths_in(meta) == []
    assert str(tmp_path) not in json.dumps(meta)
    assert len(meta["code"]["commit"]) == 40
    assert isinstance(meta["code"]["dirty"], bool)

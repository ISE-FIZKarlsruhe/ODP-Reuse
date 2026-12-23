#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uc1_precision_recall.py -- the precision and recall behind the UC1 F1 scores.

score_uc1.py writes three F1 per row of the UC1 table: the matched-pair F1 as
published (mf1_legacy), the same with unmatched blocks and instances counted
as 0 (mf1_penalised), and CEAF-e (ceaf_f1).  extractbench/metrics.py computes
a precision and a recall on the way to each of them; this tool writes those
out, from the raw outputs the committed scores were computed from.

Inputs
    --raw FILE          the tar.gz of the raw per-ontology outputs
                        (pack_uc1.py; on the GitHub release of the version).
                        Read as data: the files score_uc1.py reads are
                        unpacked for the run and removed at its end.
    --scores DIR        the score tables score_uc1.py wrote from that
                        archive: per_ontology.csv, summary.csv and
                        score_meta.json (default: stats/uc1-v210).  The
                        parameters of the run -- datasets, reps, min_size,
                        n_boot -- are read from score_meta.json.
    --gt DIR            the frozen ground truth (default: benchmark/uc1/
                        v2.1.0)
    --groups [DATASET=]FILE
                        the repository groups, as for score_uc1.py (default:
                        ../odp-recommendation/groups/v2.1.0/groups.csv)
    --out DIR           where the files go (default: --scores)
    --tmp DIR           where the folder for the unpacked files is made
                        (default: the system's temporary folder)
    --per-ontology      also write precision_recall_per_ontology.csv

What is written, per ontology and view, for every row of summary.csv except
E:oracle and E:grid_null.  The matched-pair columns come from the matching
that gives the row's F1 (one block per instance, maximising the sum of the
pairs' F1); the precision of a pair is |instance & block| / |block|, its
recall |instance & block| / |instance|, blocks cut down to the host's
entities:

  mp_penalised    sum of the matched pairs' precision / predicted blocks
  mr_penalised    sum of the matched pairs' recall / ground-truth instances
  mp_legacy,      the same two sums / matched pairs, which are min(blocks,
  mr_legacy       instances): the published matched-pair metric
  ceaf_p, ceaf_r  CEAF-e: the sum of phi over its own matching / blocks, and
                  / instances

Three things to know when reading them:
  * No block, precision 0.  A row that predicts no block in an ontology (no
    prediction, a failed run, noise only, nothing mined) scores 0 in all six
    columns there -- the convention of metrics.py, where the precision would
    be 0/0 -- and stays in the mean.  ``n_no_block`` counts those ontologies
    and ``mp_penalised_with_block`` is the mean precision over the others.
  * The matched-pair F1 is not the harmonic mean of the two columns beside
    it: it is the mean of the pairs' F1.  Only ceaf_f1 is 2PR/(P+R) of
    ceaf_p and ceaf_r, per ontology.
  * Ties.  When two blocks have the same F1 against an instance, either
    matching gives the F1 of the table, with a different precision and
    recall.  The values are those of the matching the scorer computed: the
    solver keeps the first block in the scorer's order, which is the order
    of the prediction for the method rows and of the cluster labels for the
    embedding and random rows.

How it is computed
    No row is defined here.  The tool calls score_uc1.score_ontology for
    every (variant, ontology), so the universe, the views, the configuration
    selected by silhouette, the random draws and their seeds are score_uc1's.
    While it does, score_uc1 sees extractbench.metrics through ``_Metrics``:
    the two scorers return, beside the four metrics, the precision and recall
    that metrics.matched_f1 and metrics.ceaf_e give for the same blocks, and
    fail if the F1 those give is not the scorer's.  E:random_k and
    E:random_sizes are therefore means over the draws, as their F1 is.

    E:oracle and E:grid_null are left out.  score_uc1.py takes for them, per
    metric, the best grid configuration, so their F1 values belong to
    different configurations and no one precision and recall is behind them.
    They are scored and checked, and not written.

THE COMMITTED SCORES ARE REPRODUCED FIRST
    The archive, the ground truth and the groups must be the files
    score_meta.json records (SHA-256).  Every row score_ontology returns,
    oracle and grid-null rows included, is compared with per_ontology.csv:
    ari, ceaf_f1, mf1_legacy and mf1_penalised as numbers (the CSV holds the
    full float, so the largest absolute difference must be 0), n_pred, n_gt,
    n_entities, config and abstained as text, and neither side may have a
    row the other lacks.  The lines must be the rows of summary.csv, over as
    many ontologies.  Otherwise nothing is written and the exit status is 1.

Outputs (--out)
    precision_recall.csv
                  one line per variant, dataset, view and row, in the order
                  of summary.csv: n, n_groups, n_no_block; the mean over the
                  ontologies of the six columns; mp_penalised_with_block;
                  and for mp_penalised and mr_penalised the 95% percentile
                  bootstrap interval over the groups (<column>_gci_lo,
                  <column>_gci_hi), as score_uc1.summarise computes gci_lo
                  and gci_hi: whole groups resampled n_boot times, seed
                  nulls.stable_seed("boot", variant, dataset, view, row,
                  column).
    precision_recall_meta.json
                  the inputs by name and SHA-256, the parameters, the result
                  of the check, the row counts, the digest of both tables
                  and the code state as score_uc1.py records it (commit,
                  dirty flag, digest of the code files).  No path and no
                  date: a rerun on the same inputs and code gives the same
                  bytes.
    precision_recall_per_ontology.csv   (with --per-ontology)
                  the six columns, n_pred and n_gt per variant, dataset,
                  view, ontology and row.  The meta file names this table by
                  its digest whether or not it is written.

Usage
-----
    python -I tools/uc1_precision_recall.py \
        --raw results/uc1-v2.1.0-raw.tar.gz --workers 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
_USECASE = _TOOLS.parent
for _p in (_USECASE, _TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extractbench import metrics as M  # noqa: E402
from extractbench import nulls  # noqa: E402
from extractbench import provenance as P  # noqa: E402
from extractbench import stats as S  # noqa: E402
import score_uc1 as SU  # noqa: E402

SCORES = _USECASE / "stats" / "uc1-v210"
GT_DIR = _USECASE / "benchmark" / "uc1" / "v2.1.0"
GROUPS = (_USECASE.parent / "odp-recommendation" / "groups" / "v2.1.0"
          / "groups.csv")
SCORE_FILES = ("per_ontology.csv", "summary.csv", "score_meta.json")
COLUMNS = {
    "mp_penalised": "sum of the matched pairs' precision / predicted blocks",
    "mr_penalised": "sum of the matched pairs' recall / ground-truth "
                    "instances",
    "mp_legacy": "sum of the matched pairs' precision / matched pairs",
    "mr_legacy": "sum of the matched pairs' recall / matched pairs",
    "ceaf_p": "CEAF-e: sum of phi over its matching / predicted blocks",
    "ceaf_r": "CEAF-e: sum of phi over its matching / ground-truth instances",
}
PR_METRICS = tuple(COLUMNS)
WITH_INTERVAL = ("mp_penalised", "mr_penalised")
LEFT_OUT = (":oracle", ":grid_null")
LEFT_OUT_WHY = ("score_uc1.py takes the best grid configuration per metric: "
                "the F1 values of such a row belong to different "
                "configurations, so no one precision and recall is behind "
                "them (scored and checked, not written)")
CELL_COLS = ("variant", "dataset", "view", "row")
KEY_COLS = ("variant", "dataset", "view", "ontology_id", "row")
SUMMARY_COLS = [*CELL_COLS, "n", "n_groups", "n_no_block",
                "mp_penalised", "mp_penalised_gci_lo", "mp_penalised_gci_hi",
                "mr_penalised", "mr_penalised_gci_lo", "mr_penalised_gci_hi",
                "mp_penalised_with_block", "mp_legacy", "mr_legacy",
                "ceaf_p", "ceaf_r"]
PER_COLS = [*KEY_COLS, *PR_METRICS, "n_pred", "n_gt"]
# the columns of per_ontology.csv that are compared as text
CHECK_TEXT = ("n_pred", "n_gt", "n_entities", "config", "abstained")
OUT_SUMMARY = "precision_recall.csv"
OUT_PER = "precision_recall_per_ontology.csv"
OUT_META = "precision_recall_meta.json"


# ---------------------------------------------------------------- scoring
def _with_pr(scores: dict, clusters: list, gt) -> dict:
    """``scores`` -- what the scorer returns for one prediction -- with the
    precision and recall of the same prediction.

    ``clusters`` are the predicted blocks inside the universe, in the order
    of the scorer's columns.  metrics.matched_f1 and metrics.ceaf_e return
    precision, recall and F1 of one matching each; their F1 must be the F1
    the scorer returned, or the two are not about the same matching."""
    mf, ce = M.matched_f1(clusters, gt), M.ceaf_e(clusters, gt)
    if (ce["f1"], mf["legacy_f1"], mf["penalised_f1"], mf["n_pred"]) != (
            scores["ceaf_f1"], scores["mf1_legacy"], scores["mf1_penalised"],
            scores["n_pred"]):
        raise RuntimeError(
            "precision and recall are not those of the scored matching: "
            "metrics.matched_f1 / ceaf_e and the scorer disagree on the F1 "
            "of one prediction")
    return {**scores,
            "mp_penalised": mf["penalised_precision"],
            "mr_penalised": mf["penalised_recall"],
            "mp_legacy": mf["legacy_precision"],
            "mr_legacy": mf["legacy_recall"],
            "ceaf_p": ce["precision"], "ceaf_r": ce["recall"]}


def score_partition(entities, clusters, gt) -> dict:
    """metrics.score_partition, with the precision and recall (PR_METRICS)
    of the same blocks: restricted to the universe, in the given order."""
    entities = list(entities)
    return _with_pr(M.score_partition(entities, clusters, gt),
                    M.restrict(clusters, entities), gt)


class LabelScorer(M.LabelScorer):
    """metrics.LabelScorer, with the precision and recall (PR_METRICS) of
    the same label vector.

    The blocks are given to metrics.matched_f1 and metrics.ceaf_e as entity
    sets in increasing order of their label, which is the order of the
    scorer's own columns: where two blocks tie for an instance, the solver
    then keeps the same one (tests/test_uc1_precision_recall.py)."""

    def __init__(self, entities, gt):
        super().__init__(entities, gt)
        self.entities, self.gt = list(entities), gt

    def score(self, labels) -> dict:
        blocks = nulls.clusters_from_labels(self.entities, labels)
        return _with_pr(super().score(labels),
                        [blocks[k] for k in sorted(blocks)], self.gt)


class _Metrics:
    """extractbench.metrics as score_uc1 sees it while this tool scores.

    score_uc1 reaches its metrics through its module global ``M``: the names
    of the metrics, the two scorers and the view filter.  Here the scorers
    are this module's, so every score carries PR_METRICS as well, and those
    names are in METRICS, so score_ontology builds its rows for them as it
    does for the F1: the selected configuration, the mean over the draws of
    a random row.  Everything else is the module itself."""

    METRICS = M.METRICS + PR_METRICS
    LabelScorer = LabelScorer
    score_partition = staticmethod(score_partition)

    def __getattr__(self, name):
        return getattr(M, name)


def score_task(task: dict) -> list[dict]:
    """score_uc1.score_ontology for one (variant, ontology) -- its rows, both
    views -- with PR_METRICS in every row.  score_uc1 is left as it was."""
    seen, SU.M = SU.M, _Metrics()
    try:
        rows, _alignment = SU.score_ontology(task)
    finally:
        SU.M = seen
    return rows


def _scored(tasks: list[dict], workers: int):
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(score_task, tasks, chunksize=4)
    else:
        yield from map(score_task, tasks)


# ---------------------------------------------------------------- the check
def inputs_as_scored(scored: dict, raw: dict, gt_files: dict,
                     group_refs: list[dict]) -> tuple[dict, list[str]]:
    """Whether the archive, the ground truth and the groups are the files
    score_meta.json records (None where it records none), and what differs."""
    same, problems = {}, []
    want = (scored.get("raw_archive") or {}).get("sha256")
    same["raw_archive"] = (want == raw["sha256"]) if want else None
    if same["raw_archive"] is False:
        problems.append(f"--raw {raw['name']} is not the archive "
                        f"score_meta.json records (sha256 "
                        f"{raw['sha256'][:12]}..., scored {want[:12]}...)")
    want = (scored.get("gt") or {}).get("files")
    same["gt"] = (want == gt_files) if want else None
    if same["gt"] is False:
        odd = sorted(f for f in gt_files if want.get(f) != gt_files[f])
        problems.append(f"--gt: {', '.join(odd)} differ from the ground "
                        f"truth score_meta.json records")
    want = sorted(g["sha256"] for g in scored.get("groups") or [])
    same["groups"] = (want == sorted(g["sha256"] for g in group_refs)
                      if want else None)
    if same["groups"] is False:
        problems.append("--groups: not the groups score_meta.json records")
    return same, problems


def check_scores(per: list[dict], path: Path) -> dict:
    """The recomputed rows against the committed per_ontology.csv.

    Every row of either side must be in the other.  The four metrics are
    compared as numbers -- the CSV holds the full float, so the largest
    absolute difference must be 0 -- and n_pred, n_gt, n_entities, config and
    abstained as the text score_uc1.py writes."""
    def key(r):
        return tuple(r[c] for c in KEY_COLS)

    with path.open(encoding="utf-8", newline="") as fh:
        lines = list(csv.DictReader(fh))
    committed = {key(r): r for r in lines}
    mine = {key(r): r for r in per}
    only_file = sorted(set(committed) - set(mine))
    only_mine = sorted(set(mine) - set(committed))
    diffs = [f"{'/'.join(k)}: in {path.name}, not recomputed"
             for k in only_file]
    diffs += [f"{'/'.join(k)}: recomputed, not in {path.name}"
              for k in only_mine]
    if len(committed) != len(lines) or len(mine) != len(per):
        diffs.append(f"{path.name}: a row is given twice")
    worst, n_text, n_rows = 0.0, 0, 0
    for k in sorted(set(committed) & set(mine)):
        c, r = committed[k], mine[k]
        n_rows += 1
        for m in M.METRICS:
            try:
                d = abs(float(c[m]) - float(r[m]))
            except ValueError:
                d = float("inf")
            if not d == 0.0:                     # also true for a NaN
                worst = max(worst, float("inf") if d != d else d)
                diffs.append(f"{'/'.join(k)}: {m} is {c[m]} in {path.name}, "
                             f"recomputed {r[m]!r}")
        for col in CHECK_TEXT:
            if str(r[col]) != c[col]:
                n_text += 1
                diffs.append(f"{'/'.join(k)}: {col} is {c[col]!r} in "
                             f"{path.name}, recomputed {str(r[col])!r}")
    return {"file": path.name, "columns": list(M.METRICS), "n_rows": n_rows,
            "n_values": n_rows * len(M.METRICS), "max_abs_diff": worst,
            "n_rows_only_in_file": len(only_file),
            "n_rows_only_recomputed": len(only_mine),
            "other_columns": list(CHECK_TEXT), "n_other_differences": n_text,
            "passed": not diffs, "differences": diffs[:10]}


def check_rows(lines: list[dict], path: Path) -> dict:
    """The lines against summary.csv: one for every row it has, the rows of
    LEFT_OUT aside, over as many ontologies."""
    with path.open(encoding="utf-8", newline="") as fh:
        want = {tuple(r[c] for c in CELL_COLS): r["n"]
                for r in csv.DictReader(fh)}
    kept = {k: n for k, n in want.items() if not k[3].endswith(LEFT_OUT)}
    got = {tuple(ln[c] for c in CELL_COLS): str(ln["n"]) for ln in lines}
    diffs = [f"{'/'.join(k)}: in {path.name}, no line"
             for k in sorted(set(kept) - set(got))]
    diffs += [f"{'/'.join(k)}: a line, not in {path.name}"
              for k in sorted(set(got) - set(kept))]
    diffs += [f"{'/'.join(k)}: n is {kept[k]} in {path.name}, {got[k]} here"
              for k in sorted(set(kept) & set(got)) if kept[k] != got[k]]
    return {"file": path.name, "n_rows": len(want),
            "n_left_out": len(want) - len(kept), "n_lines": len(lines),
            "passed": not diffs, "differences": diffs[:10]}


# ---------------------------------------------------------------- aggregation
def summarise(per: list[dict], groups: dict, n_boot: int) -> list[dict]:
    """One line per variant, dataset, view and row, in the order of
    summary.csv: the mean over the ontologies of each of PR_METRICS, and for
    the penalised precision and recall the 95% bootstrap interval over the
    groups, resampled as score_uc1.summarise resamples them for gci_lo and
    gci_hi -- the ontologies in the same order, whole groups drawn, the same
    resample count, the seed of the row and the column.

    ``n_no_block`` counts the ontologies in which the row predicts no block;
    their precision is 0 and they are in the mean.
    ``mp_penalised_with_block`` is the mean over the other ontologies."""
    out = []
    for (variant, ds, view, row), rs in sorted(
            SU._cells(per).items(),
            key=lambda kv: (kv[0][0], kv[0][1], kv[0][2],
                            SU.row_rank(kv[0][3]))):
        grp = [groups[(ds, r["ontology_id"])] for r in rs]
        blocks = [int(r["n_pred"]) for r in rs]
        mean, gci = {}, {}
        for m in PR_METRICS:
            x = [float(r[m]) for r in rs]
            mean[m] = float(np.mean(x))
            if m in WITH_INTERVAL:
                seed = nulls.stable_seed("boot", variant, ds, view, row, m)
                gci[m] = S.boot_ci(x, n_boot=n_boot, seed=seed, groups=grp)
        with_block = [float(r["mp_penalised"]) for r, k in zip(rs, blocks)
                      if k > 0]
        line = {"variant": variant, "dataset": ds, "view": view, "row": row,
                "n": len(rs), "n_groups": len(set(grp)),
                "n_no_block": blocks.count(0)}
        for m in WITH_INTERVAL:
            line.update({m: mean[m], f"{m}_gci_lo": gci[m][0],
                         f"{m}_gci_hi": gci[m][1]})
        line["mp_penalised_with_block"] = (float(np.mean(with_block))
                                           if with_block else "")
        line.update({m: mean[m] for m in PR_METRICS if m not in WITH_INTERVAL})
        out.append(line)
    return out


# ---------------------------------------------------------------- the archive
def unpack(archive: Path, dest: Path) -> tuple[dict, dict]:
    """The files score_uc1.py reads, from the archive into ``dest``: the
    per-ontology records of every run and every predictions.jsonl.

    Returns ({variant: run folder}, {variant: [predictions files]}), tied to
    their variant by the archive's pack_meta.json.  The archive is read as
    data: a member that is not a regular file, or whose name would leave
    ``dest``, refuses the whole archive before anything is written."""
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if (not m.isreg() or "\\" in m.name or ":" in m.name
                    or any(p in ("", ".", "..") for p in m.name.split("/"))):
                raise SystemExit(f"--raw {archive.name}: {m.name!r} is not a "
                                 f"regular file inside the archive's folder")
        metas = [m for m in members if m.name.count("/") == 1
                 and m.name.endswith("/pack_meta.json")]
        if len(metas) != 1:
            raise SystemExit(f"--raw {archive.name}: not a pack_uc1.py "
                             f"archive (no <root>/pack_meta.json)")
        root = metas[0].name.split("/")[0]
        with tf.extractfile(metas[0]) as fh:
            inputs = json.loads(fh.read().decode("utf-8"))["inputs"]
        runs: dict = {}
        methods: dict = {}
        for i in inputs:
            name = i.get("name")
            if (not isinstance(name, str) or name in ("", ".", "..")
                    or any(c in name for c in "/\\:")):
                raise SystemExit(f"--raw {archive.name}: pack_meta.json names "
                                 f"a folder {name!r} that is not a plain name "
                                 f"inside the archive's folder")
            if i["kind"] == "run":
                if i["variant"] in runs:
                    raise SystemExit(f"--raw {archive.name}: two runs of the "
                                     f"{i['variant']} corpus")
                runs[i["variant"]] = dest / root / i["name"]
            elif i["kind"] == "methods":
                methods.setdefault(i["variant"], []).append(
                    dest / root / i["name"] / "predictions.jsonl")
        records = {d.name for d in runs.values()}
        predictions = {p.parent.name for ps in methods.values() for p in ps}
        for m in members:
            parts = m.name.split("/")
            if parts[0] != root or len(parts) < 3:
                continue
            if not ((parts[1] in records and parts[2] == "onto"
                     and m.name.endswith(".json"))
                    or (parts[1] in predictions
                        and parts[2:] == ["predictions.jsonl"])):
                continue
            out = dest.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, out.open("wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)
    return runs, methods


# ---------------------------------------------------------------- main
def _csv_bytes(rows: list[dict], cols: list[str]) -> bytes:
    """The table as score_uc1.py writes its tables: UTF-8, LF, full floats."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n",
                       extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _table_ref(data: bytes, n_rows: int) -> dict:
    return {"n_rows": n_rows,
            "sha256": hashlib.sha256(data).hexdigest()}


def _code_state() -> dict:
    """Commit, dirty flag and a digest of the code that ran: the files
    provenance.py lists for this tool and for score_uc1.py, whose rows it
    recomputes."""
    repo = _USECASE.parent.parent
    files: set = set()
    for tool in ("uc1_precision_recall.py", "score_uc1.py"):
        files |= set(P.uc1_code_files(repo, tool))
    return {**P.git_state(repo),
            "code_sha256": P.code_digest(sorted(files), repo)}


def _stop(tag: str, problems: list[str]) -> int:
    for msg in problems:
        print(f"[{tag}] {msg}", flush=True)
    print(f"[{tag}] nothing was written.", flush=True)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True,
                    help="the tar.gz of the raw outputs (pack_uc1.py)")
    ap.add_argument("--scores", type=Path, default=SCORES,
                    help="per_ontology.csv, summary.csv and score_meta.json "
                         "of that archive (default: stats/uc1-v210)")
    ap.add_argument("--gt", type=Path, default=GT_DIR)
    ap.add_argument("--groups", action="append", default=None,
                    help="[DATASET=]FILE; UC2's groups/<release>/groups.csv")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: --scores")
    ap.add_argument("--tmp", type=Path, default=None,
                    help="where the archive's files are unpacked for the run")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--per-ontology", action="store_true",
                    help=f"also write {OUT_PER}")
    args = ap.parse_args(argv)
    if not args.raw.is_file():
        ap.error(f"--raw: no such file: {args.raw.name}")
    scores = Path(os.path.abspath(args.scores))
    out_dir = Path(os.path.abspath(args.out)) if args.out else scores
    gt_dir = Path(os.path.abspath(args.gt))
    for f in SCORE_FILES:
        if not (scores / f).is_file():
            ap.error(f"--scores {scores.name}: no {f}")
    scored = json.loads((scores / "score_meta.json").read_text(encoding="utf-8"))
    datasets, reps, min_size, n_boot = (scored[k] for k in (
        "datasets", "reps", "min_size", "n_boot"))

    # 1. the inputs must be those the committed scores were computed from
    raw = P.file_ref(args.raw)
    gt_files = {f: P.sha256_file(gt_dir / f) for f in SU.GT_FILES}
    groups, group_refs = SU.load_groups(args.groups or [str(GROUPS)])
    same, problems = inputs_as_scored(scored, raw, gt_files, group_refs)
    if problems:
        return _stop("REFUSED", problems)
    for what, ok in same.items():
        if ok is None:
            print(f"[WARNING] score_meta.json records no {what}: only the "
                  f"check of the scores ties this input to them", flush=True)
    hosts = SU.load_gt(gt_dir)
    keys = [k for k in sorted(hosts) if k[0] in datasets and hosts[k]["gt"]]
    missing = [f"{d}/{o}" for d, o in keys if (d, o) not in groups]
    if missing:
        raise SystemExit(f"--groups: {len(missing)} scored ontologies have "
                         f"no group (first: {', '.join(missing[:5])})")

    # 2. score_uc1's rows, with the precision and recall in each
    if args.tmp:
        args.tmp.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="uc1-precision-recall-", dir=args.tmp))
    try:
        runs, meths = unpack(args.raw, tmp)
        loaded = {v: SU.load_methods(ps) for v, ps in meths.items()}
        tasks = []
        for variant, run_dir in sorted(runs.items()):
            idx = SU.index_run(run_dir)
            meth, extra = loaded.get(variant, (None, []))
            for key in keys:
                tasks.append({"variant": variant, "key": key,
                              "entities": hosts[key]["entities"],
                              "gt": hosts[key]["gt"], "run_path": idx.get(key),
                              "methods": (meth.get(key, {}) if meth is not None
                                          else None),
                              "extra_rows": extra,
                              "reps": reps, "min_size": min_size})
        per = []
        for i, rows in enumerate(_scored(tasks, args.workers), 1):
            per.extend(rows)
            if i % 100 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} (variant, ontology) scored",
                      flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    per.sort(key=lambda r: (r["variant"], r["dataset"], r["view"],
                            r["ontology_id"], SU.row_rank(r["row"])))

    # 3. the committed scores are reproduced, or nothing is written
    check = check_scores(per, scores / "per_ontology.csv")
    if not check["passed"]:
        return _stop("FAILED", check["differences"] + [
            f"the raw outputs do not reproduce {scores.name}/"
            f"{check['file']}: largest difference {check['max_abs_diff']!r} "
            f"over {check['n_values']} values, "
            f"{check['n_other_differences']} other fields, "
            f"{check['n_rows_only_in_file']} rows only in the file, "
            f"{check['n_rows_only_recomputed']} only recomputed"])
    kept = [r for r in per if not r["row"].endswith(LEFT_OUT)]
    lines = summarise(kept, groups, n_boot)
    rows_check = check_rows(lines, scores / "summary.csv")
    if not rows_check["passed"]:
        return _stop("FAILED", rows_check["differences"] + [
            f"the lines are not the rows of {scores.name}/"
            f"{rows_check['file']}"])

    # 4. the tables, and what they were made from
    table = _csv_bytes(lines, SUMMARY_COLS)
    per_table = _csv_bytes(kept, PER_COLS)
    for c in (check, rows_check):
        del c["differences"]
    meta = {
        "tool": "uc1_precision_recall.py",
        "raw_archive": raw,
        "scores": {"dir": scores.name,
                   "files": {f: P.sha256_file(scores / f)
                             for f in SCORE_FILES}},
        "gt": {"dir": gt_dir.name, "files": gt_files},
        "groups": group_refs,
        "inputs_as_scored": same,
        "datasets": datasets, "reps": reps, "min_size": min_size,
        "n_boot": n_boot,
        "n_tasks": len(tasks),
        "columns": COLUMNS,
        "intervals": {
            "columns": list(WITH_INTERVAL), "level": 0.95,
            "resampled": "groups", "n_boot": n_boot,
            "seed": 'extractbench.nulls.stable_seed("boot", variant, '
                    'dataset, view, row, column)'},
        "rows": {**rows_check, "left_out": list(LEFT_OUT),
                 "why_left_out": LEFT_OUT_WHY},
        "check": check,
        "code": _code_state(),
        "outputs": {OUT_SUMMARY: _table_ref(table, len(lines)),
                    OUT_PER: {**_table_ref(per_table, len(kept)),
                              "written": "with --per-ontology"}},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUT_SUMMARY).write_bytes(table)
    if args.per_ontology:
        (out_dir / OUT_PER).write_bytes(per_table)
    (out_dir / OUT_META).write_bytes(
        (json.dumps(meta, indent=2) + "\n").encode("utf-8"))
    print(f"[OK] {len(tasks)} (variant, ontology) scored; {check['n_rows']} "
          f"rows of {check['file']} reproduced (largest difference "
          f"{check['max_abs_diff']!r}); {len(lines)} lines -> {out_dir.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

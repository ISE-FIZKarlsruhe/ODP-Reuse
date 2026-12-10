#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_table.py -- the paper's UC2 table (Table 9) for both datasets, rendered
from ``reco_headline.csv`` (tools/make_stats.py), so no number is typed in.

Rows are grouped by what each recommender may see: no information, the
pattern documentation only, or the ODP-Reuse reuse matrix as well. Columns per
dataset: MAP, its 95% cluster-bootstrap CI (CV groups resampled), P@1. The
header carries each dataset's n and number of CV groups, read from the data.

    python tools/make_table.py --stats-dir C:\\tmp\\uc2_dev\\v140\\stats

Writes ``table_uc2.tex`` / ``table_uc2.md`` for the headline (view ``all``,
mask ``query``) and ``table_uc2_<view>_<mask>.md`` for every other variant.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

BS = "\\"
EOL = BS + BS

GROUPS = [
    ("No information", [("random", "Random ranking")]),
    ("Pattern documentation only",
     [("doc2vec", "Doc2Vec content matching$^{" + BS + "dagger}$"),
      ("embed_item", "Embedding retrieval")]),
    ("With the ODP-Reuse reuse matrix",
     [("popularity", "Popularity prior"),
      ("embed_knn", "CF (embedding similarity)"),
      ("cf_jaccard", "CF (Jaccard)")]),
]
DATASETS = [("github", "GitHub"), ("noOBO", "Paper " + BS + "& Repo")]


def read_headline(stats_dir: Path) -> list[dict]:
    with (stats_dir / "reco_headline.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _cells(rows: list[dict], view: str, mask: str) -> tuple[dict, dict]:
    """({(dataset, backend): row}, {dataset: (n, n_groups)})."""
    cell, size = {}, {}
    for r in rows:
        if r["view"] == view and r["mask"] == mask:
            cell[(r["dataset"], r["recommender"])] = r
            size.setdefault(r["dataset"], (int(r["n"]), int(r["n_groups"])))
    return cell, size


def _best(cell: dict, ds: str, col: str) -> float | None:
    vals = [float(r[col]) for (d, _b), r in cell.items() if d == ds]
    return max(vals) if vals else None


def render_tex(rows: list[dict], view: str = "all", mask: str = "query") -> str:
    cell, size = _cells(rows, view, mask)
    dsets = [(k, lab) for k, lab in DATASETS if k in size]
    ncol = 1 + 3 * len(dsets)
    spec = "l" + "".join("|clc" for _ in dsets)
    out = [BS + "begin{tabular}{" + spec + "}", BS + "toprule"]
    head = ["& " + BS + "multicolumn{3}{c" + ("|" if i < len(dsets) - 1 else "") + "}{"
            + BS + "textbf{" + lab + "} ($n = " + str(size[k][0]) + "$, "
            + str(size[k][1]) + " groups)}" for i, (k, lab) in enumerate(dsets)]
    out.append(" ".join(head) + " " + EOL)
    out.append("".join(BS + "cmidrule(lr){" + f"{2 + 3 * i}-{4 + 3 * i}" + "}"
                       for i in range(len(dsets))))
    out.append(BS + "textbf{Recommender}" + "".join(
        " & " + BS + "textbf{MAP} & " + BS + "textbf{95" + BS + "% CI} & "
        + BS + "textbf{P@1}" for _ in dsets) + " " + EOL)
    for gname, members in GROUPS:
        out.append(BS + "midrule")
        out.append(BS + "multicolumn{" + str(ncol) + "}{l}{" + BS + "emph{" + BS
                   + "textbf{" + gname + "}}} " + EOL + " " + BS + "midrule")
        for b, label in members:
            line = label
            for k, _lab in dsets:
                r = cell.get((k, b))
                if r is None:
                    line += " & -- & -- & --"
                    continue
                m, p1 = float(r["map"]), float(r["p_at_1"])
                ms = f"{m:.3f}"
                ps = f"{p1:.3f}"
                if m == _best(cell, k, "map"):
                    ms = BS + "textbf{" + ms + "}"
                if p1 == _best(cell, k, "p_at_1"):
                    ps = BS + "textbf{" + ps + "}"
                ci = f"$[{float(r['cluster_ci_lo']):.3f}, {float(r['cluster_ci_hi']):.3f}]$"
                line += f" & {ms} & {ci} & {ps}"
            out.append(line + " " + EOL)
    out += [BS + "bottomrule", BS + "end{tabular}", ""]
    return "\n".join(out)


def render_md(rows: list[dict], view: str = "all", mask: str = "query") -> str:
    cell, size = _cells(rows, view, mask)
    dsets = [(k, lab.replace(BS + "&", "&")) for k, lab in DATASETS if k in size]
    head = "| Recommender | " + " | ".join(
        f"{lab} MAP (n={size[k][0]}, {size[k][1]} groups) | 95% cluster CI | P@1"
        for k, lab in dsets) + " |"
    out = [f"View `{view}`, mask `{mask}`.", "", head,
           "|---|" + "---|---|---|" * len(dsets)]
    for gname, members in GROUPS:
        out.append(f"| *{gname}* |" + " |" * (3 * len(dsets)))
        for b, label in members:
            label = label.replace("$^{" + BS + "dagger}$", " (dagger)")
            line = f"| {label} |"
            for k, _lab in dsets:
                r = cell.get((k, b))
                if r is None:
                    line += " -- | -- | -- |"
                else:
                    line += (f" {float(r['map']):.3f} | [{float(r['cluster_ci_lo']):.3f},"
                             f" {float(r['cluster_ci_hi']):.3f}] | {float(r['p_at_1']):.3f} |")
            out.append(line)
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: --stats-dir")
    ap.add_argument("--view", default="all")
    ap.add_argument("--mask", default="query")
    args = ap.parse_args(argv)
    rows = read_headline(args.stats_dir)
    out = args.out_dir or args.stats_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_uc2.tex").write_text(render_tex(rows, args.view, args.mask), encoding="utf-8")
    (out / "table_uc2.md").write_text(render_md(rows, args.view, args.mask), encoding="utf-8")
    for view, mask in sorted({(r["view"], r["mask"]) for r in rows}):
        if (view, mask) != (args.view, args.mask):
            (out / f"table_uc2_{view}_{mask}.md").write_text(
                render_md(rows, view, mask), encoding="utf-8")
    print(f"[OK] {out / 'table_uc2.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

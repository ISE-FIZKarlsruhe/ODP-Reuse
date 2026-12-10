"""RQ3 from OWL API measurements: construct groups, pair comparison, driver.

Expected values are worked out by hand. The driver is exercised with a stand-in
for the Java tool (a small Python script following the same protocol: one TSV
row per file, exit 3 after a timeout row, any other non-zero exit = crash).
"""
import csv
import json
import os
import sys
import textwrap
from collections import Counter
from pathlib import Path

import pytest

import run_rq_stats
from odpstats import owlapi
from odpstats.owlapi import (
    COMPARISON_COLUMNS,
    CONSTRUCT_GROUPS,
    HOST_COLUMNS,
    PAIR_COLUMNS,
    SUBSUMES,
    TSV_COLUMNS,
    beyond,
    closure,
    compare,
    compare_raw,
    group_additions,
    kinds_added,
    measure_files,
    owlapi_files,
    read_metrics,
    rq3_tables,
    run_owlapi,
)

# Construct names of OWL API 5.5.1 (org.semanticweb.owlapi.util.Construct).
OWLAPI_CONSTRUCTS = {
    "ROLE_DOMAIN_RANGE", "ATOMIC_NEGATION", "CONCEPT_COMPLEX_NEGATION", "CONCEPT_UNION",
    "CONCEPT_INTERSECTION", "UNIVERSAL_RESTRICTION", "LIMITED_EXISTENTIAL",
    "FULL_EXISTENTIAL", "ROLE_HIERARCHY", "ROLE_TRANSITIVE", "ROLE_REFLEXIVITY_CHAINS",
    "ROLE_COMPLEX", "NOMINALS", "ROLE_INVERSE", "F", "N", "Q", "D",
}


def test_every_owlapi_construct_falls_in_exactly_one_group():
    members = [c for g in CONSTRUCT_GROUPS.values() for c in g]
    assert sorted(members) == sorted(OWLAPI_CONSTRUCTS)


def test_subsumption_is_the_owlapi_construct_relation():
    # Construct.includedConstructs of OWL API 5.5.1 (javap): E > LIMEXIST,
    # Rr > H, +; R > Rr, H, +; N > F; Q > N, F. Nothing else subsumes anything.
    assert SUBSUMES == {
        "FULL_EXISTENTIAL": {"LIMITED_EXISTENTIAL"},
        "ROLE_REFLEXIVITY_CHAINS": {"ROLE_HIERARCHY", "ROLE_TRANSITIVE"},
        "ROLE_COMPLEX": {"ROLE_REFLEXIVITY_CHAINS", "ROLE_HIERARCHY", "ROLE_TRANSITIVE"},
        "N": {"F"},
        "Q": {"N", "F"},
    }
    assert closure({"Q"}) == {"Q", "N", "F"}
    assert closure({"ROLE_COMPLEX", "D"}) == {"ROLE_COMPLEX", "ROLE_REFLEXIVITY_CHAINS",
                                             "ROLE_HIERARCHY", "ROLE_TRANSITIVE", "D"}
    assert closure(set()) == set()


def test_beyond_ignores_constructs_the_other_side_subsumes():
    # a functional property is no addition to a pattern with cardinality
    assert beyond({"F", "UNIVERSAL_RESTRICTION"}, {"N"}) == {"UNIVERSAL_RESTRICTION"}
    # qualified cardinality is an addition to a pattern with plain cardinality
    assert beyond({"Q"}, {"N", "F"}) == {"Q"}
    assert beyond({"LIMITED_EXISTENTIAL"}, {"FULL_EXISTENTIAL"}) == set()


def test_raw_compare_is_plain_set_inclusion():
    base = {"CONCEPT_INTERSECTION", "FULL_EXISTENTIAL"}
    assert compare_raw(base, set(base)) == "same"
    assert compare_raw(base | {"UNIVERSAL_RESTRICTION"}, base) == "adds"
    assert compare_raw({"CONCEPT_INTERSECTION"}, base) == "fewer"
    assert compare_raw({"CONCEPT_INTERSECTION", "Q"},
                       {"CONCEPT_INTERSECTION", "F"}) == "incomparable"


def test_compare_is_subsumption_aware():
    # Q covers F: the pattern has nothing the host cannot express, the host adds Q
    assert compare({"CONCEPT_INTERSECTION", "Q"}, {"CONCEPT_INTERSECTION", "F"}) == "adds"
    # N on the host side is covered by the pattern's Q
    assert compare({"N"}, {"Q"}) == "fewer"
    assert compare({"F", "N"}, {"N"}) == "same"
    assert compare({"CONCEPT_UNION"}, {"CONCEPT_INTERSECTION"}) == "incomparable"


def test_kinds_added_are_the_groups_of_what_no_reused_pattern_covers():
    # an EL pattern (conjunction, existentials) and a host adding union and
    # negation: Boolean construction IS added, although the pattern has a
    # Boolean construct (the v1.x caption's group test would say no)
    host = {"CONCEPT_INTERSECTION", "CONCEPT_UNION", "CONCEPT_COMPLEX_NEGATION",
            "FULL_EXISTENTIAL", "F"}
    assert kinds_added(host, {"CONCEPT_INTERSECTION", "FULL_EXISTENTIAL", "Q"}) == {"boolean"}
    assert group_additions(host, {"CONCEPT_INTERSECTION", "FULL_EXISTENTIAL", "Q"}) == (
        {"functional"}, {"boolean", "functional"})


def test_functional_properties_and_cardinality_are_separate_groups():
    assert group_additions({"F"}, {"Q"}) == ({"functional"}, {"functional"})
    assert group_additions({"Q"}, {"F"}) == ({"cardinality"}, {"cardinality"})
    new_groups, groups_with_new = group_additions({"Q", "F"}, {"N"})
    assert new_groups == {"functional"}
    assert groups_with_new == {"cardinality", "functional"}
    # with subsumption, F next to Q on the host adds only the cardinality kind
    assert kinds_added({"Q", "F"}, {"N"}) == {"cardinality"}


def m(sha, constructs="", status="ok", langs="ALC", el="false", dl="true", **extra):
    row = {"sha256": sha, "status": status, "constructs": constructs,
           "dl_languages": langs, "dl_name": "", "n_logical_axioms": 3,
           "n_relative_iri_axioms": 0}
    for prof in ("owl2_el", "owl2_ql", "owl2_rl", "owl2_dl"):
        v = el if prof == "owl2_el" else dl if prof == "owl2_dl" else "false"
        for suffix in ("", "_ignoring_undeclared", "_ignoring_decl_iri"):
            row[prof + suffix] = v
    row.update(extra)
    return row


PAIRS = [
    {"dataset": "github", "ontology": "A", "pattern": "p1", "n_reused": 2, "pattern_sha256": "s1"},
    {"dataset": "github", "ontology": "A", "pattern": "p2", "n_reused": 1, "pattern_sha256": "s2"},
    {"dataset": "github", "ontology": "B", "pattern": "p1", "n_reused": 1, "pattern_sha256": "s1"},
    {"dataset": "github", "ontology": "B", "pattern": "p3", "n_reused": 0, "pattern_sha256": "s3"},
    {"dataset": "github", "ontology": "C", "pattern": "p1", "n_reused": 4, "pattern_sha256": "s1"},
    {"dataset": "github", "ontology": "D", "pattern": "p1", "n_reused": 1, "pattern_sha256": "s1"},
    {"dataset": "github", "ontology": "D", "pattern": "p4", "n_reused": 2, "pattern_sha256": "s4"},
    {"dataset": "github", "ontology": "E", "pattern": "p5", "n_reused": 1, "pattern_sha256": "s5"},
]
PER_ONTO = [
    {"dataset": "github", "ontology": "A", "main_sha256": "hA"},
    {"dataset": "github", "ontology": "B", "main_sha256": "hB"},
    {"dataset": "github", "ontology": "C", "main_sha256": "hC"},
    {"dataset": "github", "ontology": "D", "main_sha256": "hD"},
    {"dataset": "github", "ontology": "E", "main_sha256": "hE"},
]
METRICS = {
    "hA": m("hA", "CONCEPT_INTERSECTION|FULL_EXISTENTIAL|UNIVERSAL_RESTRICTION|N", langs="ALCN"),
    "hB": m("hB", status="oom", langs=""),
    # hC was not measured (outside a sample)
    "hD": m("hD", "CONCEPT_INTERSECTION|FULL_EXISTENTIAL", langs="EL", el="true"),
    "s1": m("s1", "CONCEPT_INTERSECTION|FULL_EXISTENTIAL", langs="EL", el="true"),
    "s2": m("s2", "CONCEPT_INTERSECTION|FULL_EXISTENTIAL|UNIVERSAL_RESTRICTION|F",
            langs="ALCF"),
    "s4": m("s4", status="error", langs=""),
    # E: a functional property under a pattern with plain cardinality
    "hE": m("hE", "F", langs="ALCF"),
    "s5": m("s5", "N", langs="ALCN"),
}


def table(t, name, ds="github"):
    return [r for r in t[name] if r["dataset"] == ds]


def test_each_host_is_compared_with_the_union_of_its_reused_patterns():
    t = rq3_tables(PAIRS, PER_ONTO, METRICS)
    hosts = {r["ontology"]: r for r in table(t, "rq3_hosts")}
    a = hosts["A"]
    # union(p1, p2) = {∩, ∃, ∀, F}; host A = {∩, ∃, ∀, N}: N covers F, and no
    # pattern construct covers N, so A adds cardinality to its patterns
    assert (a["comparison"], a["constructs_beyond_patterns"],
            a["constructs_patterns_beyond_host"], a["kinds_added"]) == (
        "adds", "N", "", "cardinality")
    assert a["patterns_constructs"] == (
        "CONCEPT_INTERSECTION|F|FULL_EXISTENTIAL|UNIVERSAL_RESTRICTION")
    assert (a["n_reused_patterns"], a["n_patterns_measured"]) == (2, 2)
    # B: the host itself failed; C: not measured; D: one pattern failed, so its
    # union is unknown and D is not compared
    assert (hosts["B"]["comparison"], hosts["B"]["host_status"]) == ("failed", "oom")
    assert hosts["C"]["comparison"] == "not_measured"
    assert (hosts["D"]["comparison"], hosts["D"]["n_patterns_failed"],
            hosts["D"]["pattern_failures"]) == ("failed", 1, "p4:error")
    # E: N covers F, F does not cover N
    assert (hosts["E"]["comparison"], hosts["E"]["constructs_patterns_beyond_host"],
            hosts["E"]["kinds_added"]) == ("fewer", "N", "")


def test_rq3_comparison_counts_hosts_and_keeps_the_per_pair_view_apart():
    t = rq3_tables(PAIRS, PER_ONTO, METRICS)
    (c,) = table(t, "rq3_comparison")
    assert c["unit"] == "ontology"
    assert (c["n_hosts"], c["n_hosts_compared"], c["n_hosts_failed"],
            c["n_hosts_not_measured"], c["hosts_measured"]) == (5, 2, 2, 1, "2 of 5")
    assert c["failure_statuses"] == "host:oom=1;pattern:error=1"
    assert (c["n_adds"], c["pct_adds"], c["n_fewer"], c["n_host_beyond_patterns"],
            c["pct_host_beyond_patterns"]) == (1, 50.0, 1, 1, 50.0)
    # per reused pair, compared on both sides: A-p1 (host adds ∀ and N),
    # A-p2 (host adds N; F is covered by N), D-p1 (same), E-p5 (fewer)
    assert (c["n_pairs_compared"], c["n_pairs_beyond_pattern"],
            c["pct_pairs_beyond_pattern"]) == (4, 2, 50.0)
    # raw, untrimmed sets (the v1.x analogue): E-p5's F counts as beyond N
    assert (c["n_pairs_beyond_pattern_raw"], c["pct_pairs_beyond_pattern_raw"]) == (3, 75.0)


def test_rq3_groups_give_one_kind_added_value_per_group_and_keep_the_raw_ones():
    t = rq3_tables(PAIRS, PER_ONTO, METRICS)
    g = {r["group"]: r for r in table(t, "rq3_groups")}
    card, func = g["cardinality"], g["functional"]
    # compared hosts A and E; A adds N to patterns without cardinality
    assert (card["unit"], card["n_hosts_compared"], card["n_host_has"],
            card["n_patterns_have"], card["n_kind_added"], card["pct_kind_added"]) == (
        "compared host", 2, 1, 1, 1, 50.0)
    # E's F is covered by its pattern's N: no functional kind added anywhere
    assert (func["n_host_has"], func["n_patterns_have"], func["n_kind_added"]) == (1, 1, 0)
    # CSV-only definitions against the union: group-level and raw construct-level
    # both count E's F as an addition
    assert (func["n_group_added"], func["n_construct_added"]) == (1, 1)
    assert (card["n_group_added"], card["n_construct_added"]) == (1, 1)
    assert g["universal"]["n_kind_added"] == 0


def test_the_explicit_column_lists_are_the_keys_of_every_row():
    t = rq3_tables(PAIRS, PER_ONTO, METRICS)
    assert set(t) == set(owlapi.TABLE_COLUMNS)
    for name, rows in t.items():
        assert rows, name
        for r in rows:
            assert list(r) == owlapi.TABLE_COLUMNS[name], name


def test_rq3_pairs_record_both_comparisons_per_pair():
    t = rq3_tables(PAIRS, PER_ONTO, METRICS)
    rows = {(r["ontology"], r["pattern"]): r for r in t["rq3_pairs"]}
    assert (rows[("A", "p1")]["comparison"], rows[("A", "p1")]["constructs_added"]) == (
        "adds", "N|UNIVERSAL_RESTRICTION")
    assert (rows[("A", "p2")]["comparison"], rows[("A", "p2")]["comparison_raw"],
            rows[("A", "p2")]["constructs_missing_raw"]) == ("adds", "incomparable", "F")
    assert rows[("B", "p1")]["comparison"] == "failed"
    assert rows[("C", "p1")]["comparison"] == "not_measured"
    assert ("B", "p3") not in rows


def test_rq3_profiles_count_hosts_once_patterns_per_pair_and_per_distinct_file():
    t = rq3_tables(PAIRS, PER_ONTO, METRICS)
    p = {r["side"]: r for r in table(t, "rq3_profiles")}
    # hosts measured ok: A, D, E (B failed, C not measured)
    assert (p["host"]["unit"], p["host"]["n"], p["host"]["n_failed"],
            p["host"]["n_not_measured"], p["host"]["n_owl2_el"]) == ("ontology", 3, 1, 1, 1)
    # patterns of reused pairs: s1 x4, s2, s5 ok; s4 error
    assert (p["pattern"]["unit"], p["pattern"]["n"], p["pattern"]["n_failed"],
            p["pattern"]["n_owl2_el"], p["pattern"]["pct_owl2_el"]) == (
        "reused pair", 6, 1, 4, 66.67)
    # each distinct pattern file once: s1, s2, s5 ok; s4 failed
    assert (p["pattern_distinct"]["unit"], p["pattern_distinct"]["n"],
            p["pattern_distinct"]["n_failed"], p["pattern_distinct"]["pct_owl2_el"]) == (
        "distinct pattern file", 3, 1, 33.33)
    assert p["pattern"]["dl_languages_mode"] == "EL"


FAKE_TOOL = textwrap.dedent('''
    import sys
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    cols = {cols!r}
    paths = [l.strip() for l in open(args["--list"], encoding="utf-8") if l.strip()]
    out = open(args["--out"], "a", encoding="utf-8", newline="")
    if out.tell() == 0:
        out.write("\\t".join(cols) + "\\n")
    for p in paths:
        row = dict.fromkeys(cols, "")
        row["path"] = p
        if "CRASH" in p and not p.endswith(".seen"):
            sys.exit(137)                       # dies without a row
        row["status"] = "timeout" if "HANG" in p else "ok"
        out.write("\\t".join(row[c] for c in cols) + "\\n")
        out.flush()
        if "HANG" in p:
            sys.exit(3)
''')


def test_driver_restarts_after_a_timeout_and_after_a_crash(tmp_path):
    tool = tmp_path / "fake_tool.py"
    tool.write_text(FAKE_TOOL.format(cols=list(TSV_COLUMNS)), encoding="utf-8")
    paths = [str(tmp_path / n) for n in ("a.owl", "HANG.owl", "b.owl", "CRASH.owl", "c.owl")]
    out = tmp_path / "metrics.tsv"

    run_owlapi(paths, out, [sys.executable, "-I", str(tool)], timeout_s=30, max_mb=0)

    rows = read_metrics(out)
    assert [rows[p]["status"] for p in paths] == ["ok", "timeout", "ok", "crashed", "ok"]


def test_driver_has_relative_paths_resolved_against_the_base(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "github").mkdir(parents=True)
    (corpus / "github" / "a.owl").write_text("x", encoding="utf-8")
    tool = tmp_path / "fake_tool.py"
    tool.write_text(textwrap.dedent('''
        import os, sys
        args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
        cols = {cols!r}
        base = args.get("--base", "")
        out = open(args["--out"], "a", encoding="utf-8", newline="")
        if out.tell() == 0:
            out.write("\\t".join(cols) + "\\n")
        for p in [l.strip() for l in open(args["--list"], encoding="utf-8") if l.strip()]:
            row = dict.fromkeys(cols, "")
            row["path"] = p
            row["status"] = "ok" if os.path.isfile(os.path.join(base, p)) else "not_found"
            out.write("\\t".join(row[c] for c in cols) + "\\n")
    ''').format(cols=list(TSV_COLUMNS)), encoding="utf-8")
    out = tmp_path / "metrics.tsv"

    run_owlapi(["github/a.owl"], out, [sys.executable, "-I", str(tool)], timeout_s=30,
               max_mb=0, base=corpus)

    assert read_metrics(out)["github/a.owl"]["status"] == "ok"


def test_driver_resumes_without_measuring_a_file_twice(tmp_path):
    tool = tmp_path / "fake_tool.py"
    tool.write_text(FAKE_TOOL.format(cols=list(TSV_COLUMNS)), encoding="utf-8")
    out = tmp_path / "metrics.tsv"
    first = [str(tmp_path / "a.owl")]
    run_owlapi(first, out, [sys.executable, "-I", str(tool)], timeout_s=30, max_mb=0)

    run_owlapi(first + [str(tmp_path / "b.owl")], out,
               [sys.executable, "-I", str(tool)], timeout_s=30, max_mb=0)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3          # header, a, b


METRICS_JAVA = (Path(__file__).resolve().parents[1] / "owlapi-metrics" / "src" / "main"
                / "java" / "org" / "odpreuse" / "owlapimetrics" / "Metrics.java")


def test_tsv_columns_are_the_tools_columns_in_order():
    src = METRICS_JAVA.read_text(encoding="utf-8")
    block = src[src.index("COLUMNS = Collections.unmodifiableList("):]
    block = block[:block.index("));")]
    import re
    assert list(TSV_COLUMNS) == re.findall(r'"([a-z0-9_]+)"', block)


def test_a_tsv_from_an_older_tool_is_refused_not_misread(tmp_path):
    old = tmp_path / "metrics.tsv"
    cols = [c for c in TSV_COLUMNS if "decl_iri" not in c]
    old.write_text("\t".join(cols) + "\n" + "\t".join("x" for _ in cols) + "\n",
                   encoding="utf-8")
    with pytest.raises(ValueError, match="older owlapi-metrics"):
        read_metrics(old)


SETTINGS = {"xmx": "1g", "timeout_s": "30", "annotations_loaded": "true"}


def test_a_crash_is_recorded_with_size_heap_and_timeout(tmp_path):
    tool = tmp_path / "fake_tool.py"
    tool.write_text(FAKE_TOOL.format(cols=list(TSV_COLUMNS)), encoding="utf-8")
    crash = tmp_path / "CRASH.owl"
    crash.write_text("x" * 123, encoding="utf-8")
    out = tmp_path / "metrics.tsv"

    run_owlapi([str(crash)], out, [sys.executable, "-I", str(tool)], timeout_s=30, max_mb=0,
               settings=SETTINGS)

    row = read_metrics(out)[str(crash)]
    assert (row["status"], row["size_bytes"], row["xmx"], row["timeout_s"]) == (
        "crashed", "123", "1g", "30")


# A stand-in that logs every invocation, measures in order, fails with oom on
# files named OOM* (unless it runs with a larger heap) and HUGE* (at any heap)
# and dies without a row on files named CRASH*, all unless --no-annotations is
# given, and writes skipped_size for files named BIG* (as the tool does above a
# declared --max-mb). Its heap is 2g unless "--fake-xmx X" comes first (the
# heap retry's command); the row records it, as the tool records its -Xmx.
LOGGING_TOOL = textwrap.dedent('''
    import os, sys
    argv = sys.argv[1:]
    noann = "--no-annotations" in argv
    argv = [a for a in argv if a != "--no-annotations"]
    args = dict(zip(argv[0::2], argv[1::2]))
    xmx = args.get("--fake-xmx", "2g")
    cols = {cols!r}
    paths = [l.strip() for l in open(args["--list"], encoding="utf-8") if l.strip()]
    with open({log!r}, "a", encoding="utf-8") as log:
        log.write(("xmx=" + xmx + " " if "--fake-xmx" in args else "")
                  + ("noann " if noann else "") + " ".join(paths) + "\\n")
    out = open(args["--out"], "a", encoding="utf-8", newline="")
    if out.tell() == 0:
        out.write("\\t".join(cols) + "\\n")
    for p in paths:
        row = dict.fromkeys(cols, "")
        row.update(path=p, xmx=xmx, timeout_s=args["--timeout-s"],
                   annotations_loaded="false" if noann else "true")
        name = os.path.basename(p)
        if name.startswith("CRASH") and not noann:
            sys.exit(137)                       # dies without a row
        if name.startswith("BIG"):
            row["status"] = "skipped_size"
        elif name.startswith("OOM") and not noann and xmx == "2g":
            row["status"] = "oom"
        elif name.startswith("HUGE") and not noann:
            row["status"] = "oom"
        else:
            row["status"] = "ok"
        out.write("\\t".join(row[c] for c in cols) + "\\n")
        out.flush()
        if row["status"] == "oom":
            sys.exit(4)
''')


def _logging_tool(tmp_path):
    tool, log = tmp_path / "logging_tool.py", tmp_path / "calls.log"
    tool.write_text(LOGGING_TOOL.format(cols=list(TSV_COLUMNS), log=str(log)),
                    encoding="utf-8")
    return [sys.executable, "-I", str(tool)], log


def _files(tmp_path, spec):
    """spec: (role, name, size) -> owlapi_files rows with paths relative to tmp_path."""
    out = []
    for role, name, size in spec:
        (tmp_path / name).write_text("x" * size, encoding="utf-8")
        out.append({"role": role, "dataset": "OBO", "ontology": "o", "pattern": "",
                    "path": name, "sha256": name, "measured_as": name})
    return out


def test_one_host_per_jvm_smallest_first_after_one_batch_of_patterns(tmp_path):
    cmd, log = _logging_tool(tmp_path)
    files = _files(tmp_path, [("host", "h_big.owl", 300), ("pattern", "p1.owl", 5),
                              ("host", "h_small.owl", 10), ("pattern", "p2.owl", 7),
                              ("host", "h_mid.owl", 100)])
    out = tmp_path / "m.tsv"

    measure_files(files, out, cmd, timeout_s=3600, base=tmp_path, settings=SETTINGS,
                  one_host_per_jvm=True)

    assert log.read_text(encoding="utf-8").splitlines() == [
        "p1.owl p2.owl", "h_small.owl", "h_mid.owl", "h_big.owl"]
    assert {r["status"] for r in read_metrics(out).values()} == {"ok"}


def test_retry_without_annotations_is_flagged_and_keeps_the_first_status(tmp_path):
    cmd, log = _logging_tool(tmp_path)
    files = _files(tmp_path, [("host", "OOM_host.owl", 50), ("host", "BIG_host.owl", 99),
                              ("pattern", "p.owl", 5)])
    out = tmp_path / "m.tsv"

    measure_files(files, out, cmd, timeout_s=3600, base=tmp_path, settings=SETTINGS,
                  one_host_per_jvm=True, retry_without_annotations=True)

    rows = read_metrics(out)
    oom = rows["OOM_host.owl"]
    assert (oom["status"], oom["annotations_loaded"], oom["attempts"]) == ("ok", "false",
                                                                          "oom|ok")
    # never attempted above the declared size limit: not retried, not relabelled
    assert (rows["BIG_host.owl"]["status"], rows["BIG_host.owl"]["attempts"]) == (
        "skipped_size", "skipped_size")
    assert log.read_text(encoding="utf-8").splitlines()[-1] == "noann OOM_host.owl"
    # the TSV keeps both rows of the retried file, in order
    lines = [ln.split("\t") for ln in out.read_text(encoding="utf-8").splitlines()[1:]]
    assert [ln[1] for ln in lines if ln[0] == "OOM_host.owl"] == ["oom", "ok"]


def test_without_the_retry_a_failure_keeps_its_real_status(tmp_path):
    cmd, _log = _logging_tool(tmp_path)
    files = _files(tmp_path, [("host", "OOM_host.owl", 50)])
    out = tmp_path / "m.tsv"

    measure_files(files, out, cmd, timeout_s=3600, base=tmp_path, settings=SETTINGS,
                  one_host_per_jvm=True)

    row = read_metrics(out)["OOM_host.owl"]
    assert (row["status"], row["xmx"], row["timeout_s"], row["annotations_loaded"]) == (
        "oom", "2g", "3600", "true")


def test_retry_with_more_heap_is_labelled_and_keeps_the_first_status(tmp_path):
    cmd, log = _logging_tool(tmp_path)
    files = _files(tmp_path, [("host", "OOM_host.owl", 50), ("host", "BIG_host.owl", 99),
                              ("pattern", "p.owl", 5)])
    out = tmp_path / "m.tsv"

    measure_files(files, out, cmd, timeout_s=3600, base=tmp_path, settings=SETTINGS,
                  one_host_per_jvm=True, retry_cmd=cmd + ["--fake-xmx", "64g"],
                  retry_xmx="64g")

    rows = read_metrics(out)
    oom = rows["OOM_host.owl"]
    # the retry's row wins and says its heap; the failed row stays, with its own
    assert (oom["status"], oom["xmx"], oom["annotations_loaded"], oom["attempts"]) == (
        "ok", "64g", "true", "oom|ok")
    assert oom["_history"][0]["xmx"] == "2g"
    assert (rows["BIG_host.owl"]["status"], rows["BIG_host.owl"]["attempts"]) == (
        "skipped_size", "skipped_size")
    assert log.read_text(encoding="utf-8").splitlines() == [
        "p.owl", "OOM_host.owl", "BIG_host.owl", "xmx=64g OOM_host.owl"]


def test_the_heap_retry_comes_first_and_the_retry_without_annotations_uses_its_heap(
        tmp_path):
    cmd, log = _logging_tool(tmp_path)
    files = _files(tmp_path, [("host", "HUGE_host.owl", 80), ("host", "OOM_host.owl", 50),
                              ("pattern", "p.owl", 5)])
    out = tmp_path / "m.tsv"

    measure_files(files, out, cmd, timeout_s=3600, base=tmp_path, settings=SETTINGS,
                  one_host_per_jvm=True, retry_without_annotations=True,
                  retry_cmd=cmd + ["--fake-xmx", "64g"], retry_xmx="64g")

    rows = read_metrics(out)
    assert (rows["OOM_host.owl"]["attempts"], rows["OOM_host.owl"]["xmx"],
            rows["OOM_host.owl"]["annotations_loaded"]) == ("oom|ok", "64g", "true")
    assert (rows["HUGE_host.owl"]["attempts"], rows["HUGE_host.owl"]["xmx"],
            rows["HUGE_host.owl"]["annotations_loaded"]) == ("oom|oom|ok", "64g", "false")
    assert log.read_text(encoding="utf-8").splitlines() == [
        "p.owl", "OOM_host.owl", "HUGE_host.owl",
        "xmx=64g OOM_host.owl", "xmx=64g HUGE_host.owl", "xmx=64g noann HUGE_host.owl"]


def test_a_file_whose_jvm_dies_is_settled_once_whatever_the_pass_accepts(tmp_path):
    # A pass whose ``done`` accepts no row (say, a JVM that reports another heap
    # than the one asked for) must still end: the crashed row settles the file.
    cmd, _log = _logging_tool(tmp_path)
    _files(tmp_path, [("host", "CRASH_host.owl", 40), ("host", "ok_host.owl", 30)])
    out = tmp_path / "m.tsv"
    code = (f"import sys; sys.path.insert(0, {str(Path(owlapi.__file__).parents[1])!r})\n"
            "from pathlib import Path\n"
            "from odpstats.owlapi import run_owlapi\n"
            f"run_owlapi(['CRASH_host.owl', 'ok_host.owl'], Path({str(out)!r}), {cmd!r},\n"
            f"           base=Path({str(tmp_path)!r}), done=lambda row: row['path'] != 'CRASH_host.owl')\n")
    import subprocess
    try:
        subprocess.run([sys.executable, "-I", "-c", code], timeout=120, check=True,
                       capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        pytest.fail("run_owlapi did not end: the crashed file was retried forever")
    rows = read_metrics(out)
    assert (rows["CRASH_host.owl"]["attempts"], rows["ok_host.owl"]["status"]) == (
        "crashed", "ok")


def test_a_crash_in_the_heap_retry_is_recorded_with_the_retry_heap(tmp_path):
    cmd, _log = _logging_tool(tmp_path)
    files = _files(tmp_path, [("host", "CRASH_host.owl", 40)])
    out = tmp_path / "m.tsv"

    measure_files(files, out, cmd, timeout_s=3600, base=tmp_path, settings=SETTINGS,
                  one_host_per_jvm=True, retry_cmd=cmd + ["--fake-xmx", "64g"],
                  retry_xmx="64g")

    row = read_metrics(out)["CRASH_host.owl"]
    assert (row["status"], row["xmx"], row["attempts"], row["size_bytes"]) == (
        "crashed", "64g", "crashed|crashed", "40")
    assert row["_history"][0]["xmx"] == "1g"            # SETTINGS of the first pass


JAR = os.environ.get("OWLAPI_METRICS_JAR", "")


@pytest.mark.skipif(not JAR or not Path(JAR).is_file(),
                    reason="set OWLAPI_METRICS_JAR to the built owlapi-metrics jar")
def test_real_tool_end_to_end(tmp_path):
    f = tmp_path / "o.ttl"
    f.write_text("@prefix : <http://ex.org/o#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                 "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
                 ":p a owl:ObjectProperty ; rdfs:subPropertyOf :q . :q a owl:ObjectProperty .\n",
                 encoding="utf-8")
    out = tmp_path / "m.tsv"

    run_owlapi([str(f)], out, ["java", "-Xmx512m", "-jar", JAR], timeout_s=120, max_mb=0)

    row = read_metrics(out)[str(f)]
    assert row["status"] == "ok"
    assert "ROLE_HIERARCHY" in row["constructs"].split("|")


@pytest.mark.skipif(not JAR or not Path(JAR).is_file(),
                    reason="set OWLAPI_METRICS_JAR to the built owlapi-metrics jar")
def test_real_tool_records_an_oom_under_a_tiny_heap_with_size_heap_and_timeout(tmp_path):
    big = tmp_path / "big.ttl"
    with big.open("w", encoding="utf-8") as fh:
        fh.write("@prefix : <http://ex.org/big#> .\n"
                 "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                 "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n")
        for i in range(150_000):
            fh.write(f":C{i} a owl:Class ; rdfs:subClassOf :C{i // 2} , "
                     f"[ a owl:Restriction ; owl:onProperty :p{i % 50} ; "
                     f"owl:someValuesFrom :C{i // 3} ] .\n")
    small = tmp_path / "small.ttl"
    small.write_text("@prefix : <http://ex.org/s#> . @prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                     ":A a owl:Class .\n", encoding="utf-8")
    out = tmp_path / "m.tsv"

    run_owlapi(["big.ttl", "small.ttl"], out, ["java", f"-Xmx{TINY_HEAP}", "-jar", JAR],
               timeout_s=600, max_mb=0, base=tmp_path,
               settings={"xmx": TINY_HEAP, "timeout_s": "600"})

    rows = read_metrics(out)
    assert (rows["big.ttl"]["status"], rows["big.ttl"]["xmx"],
            rows["big.ttl"]["timeout_s"], rows["big.ttl"]["size_bytes"]) == (
        "oom", TINY_HEAP, "600", str(big.stat().st_size))
    # the next file starts in a fresh JVM and is measured
    assert rows["small.ttl"]["status"] == "ok"


TINY_HEAP = "64m"


# ----------------------------------------------------------------------
# which files are measured, and the CLI
# ----------------------------------------------------------------------

def _onto(o, ds="github"):
    return {"dataset": ds, "ontology": o, "main_file": f"{ds}/{o}/{o}.ttl",
            "main_sha256": "h" + o}


def _pair(o, pat, sha, n, ds="github"):
    return {"dataset": ds, "ontology": o, "pattern": pat,
            "pattern_file": f"{ds}/{o}/patterns/{pat}.ttl", "pattern_sha256": sha,
            "n_reused": n}


def test_owlapi_files_are_hosts_and_reused_patterns_measured_once_per_hash():
    per_onto = [_onto(o) for o in ("A", "B", "C")]
    pairs = [_pair("A", "p1", "s1", 2), _pair("B", "p1", "s1", 1),
             _pair("B", "p3", "s3", 0), _pair("C", "p1", "s1", 1)]

    files = owlapi_files(pairs, per_onto)

    assert sorted((f["role"], f["ontology"], f["pattern"]) for f in files) == [
        ("host", "A", ""), ("host", "B", ""), ("host", "C", ""),
        ("pattern", "A", "p1"), ("pattern", "B", "p1"), ("pattern", "C", "p1")]
    # paths relative to the corpus, as in pairs.csv: no local paths in the outputs
    assert {f["measured_as"] for f in files if f["sha256"] == "s1"} == {
        "github/A/patterns/p1.ttl"}


def test_owlapi_sample_is_per_dataset_seeded_and_keeps_the_hosts_patterns():
    per_onto = [_onto(o) for o in ("A", "B", "C")] + [_onto(o, "noOBO") for o in ("N1", "N2")]
    pairs = [_pair("A", "p1", "s1", 2), _pair("B", "p1", "s1", 1), _pair("C", "p2", "s2", 1),
             _pair("N1", "p1", "s1", 1, "noOBO"), _pair("N2", "p4", "s4", 3, "noOBO")]

    some = owlapi_files(pairs, per_onto, sample=2, seed=7)

    hosts = [(f["dataset"], f["ontology"]) for f in some if f["role"] == "host"]
    assert Counter(ds for ds, _ in hosts) == {"github": 2, "noOBO": 2}
    assert {(f["dataset"], f["ontology"]) for f in some} == set(hosts)
    assert some == owlapi_files(pairs, per_onto, sample=2, seed=7)


TTL = """@prefix p: <http://pat.example/p#> .
@prefix h: <http://host.example/h#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""
# host: the pattern's existential plus a universal restriction of its own
HOST = TTL + """
<http://host.example/h> a owl:Ontology .
p:Agent a owl:Class . p:rel a owl:ObjectProperty . h:B a owl:Class .
h:A a owl:Class ; rdfs:subClassOf p:Agent ,
    [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom p:Agent ] ,
    [ a owl:Restriction ; owl:onProperty p:rel ; owl:allValuesFrom h:B ] .
"""
PATTERN = TTL + """
<http://pat.example/pa.owl> a owl:Ontology .
p:Agent a owl:Class . p:rel a owl:ObjectProperty .
p:Person a owl:Class ; rdfs:subClassOf p:Agent ,
    [ a owl:Restriction ; owl:onProperty p:rel ; owl:someValuesFrom p:Agent ] .
"""


def _tiny_release(tmp_path):
    corpus = tmp_path / "corpus"
    for rel, text in (("github/h1/h1.ttl", HOST), ("github/h1/patterns/pa.ttl", PATTERN)):
        (corpus / rel).parent.mkdir(parents=True, exist_ok=True)
        (corpus / rel).write_text(text, encoding="utf-8")
    man = tmp_path / "MANIFEST.csv"
    with man.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "dataset", "path", "drop_reason"])
        w.writerow(["h1", "github", "unused", ""])
    return man, corpus


def _rows(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_cli_rebuilds_rq3_from_saved_measurements(tmp_path):
    man, corpus = _tiny_release(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    assert run_rq_stats.main(["--manifest", str(man), "--corpus", str(corpus),
                              "--out", str(first)]) == 0
    assert json.loads((first / "summary.json").read_text(encoding="utf-8"))[
        "rq3"]["status"].startswith("not computed")
    # what a run with --owlapi-jar saves beside the row-level CSVs
    host = _rows(first / "per_ontology.csv")[0]
    pair = _rows(first / "pairs.csv")[0]
    hp, pp = host["main_file"], pair["pattern_file"]
    with (first / "owlapi_files.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["role", "dataset", "ontology", "pattern", "path", "sha256", "measured_as"])
        w.writerow(["host", "github", "h1", "", hp, host["main_sha256"], hp])
        w.writerow(["pattern", "github", "h1", "pa", pp, pair["pattern_sha256"], pp])
    with (first / "owlapi_metrics.tsv").open("w", newline="", encoding="utf-8") as fh:
        fh.write("\t".join(TSV_COLUMNS) + "\n")
        for path, constructs in ((hp, "FULL_EXISTENTIAL|UNIVERSAL_RESTRICTION"),
                                 (pp, "FULL_EXISTENTIAL")):
            row = dict.fromkeys(TSV_COLUMNS, "")
            row.update(path=path, status="ok", constructs=constructs, owlapi_version="5.5.1")
            fh.write("\t".join(row[c] for c in TSV_COLUMNS) + "\n")

    rc = run_rq_stats.main(["--rows-from", str(first), "--out", str(second)])

    assert rc == 0
    s = json.loads((second / "summary.json").read_text(encoding="utf-8"))
    assert s["rq3"]["github"]["comparison"]["n_adds"] == 1
    assert s["rq3"]["github"]["groups"]["universal"]["n_kind_added"] == 1
    assert s["rq3"]["github"]["comparison"]["hosts_measured"] == "1 of 1"
    assert s["meta"]["owlapi"]["status_counts"] == {"ok": 2}
    assert [(r["pattern"], r["comparison"]) for r in _rows(second / "rq3_pairs.csv")] == [
        ("pa", "adds")]
    # the merged directory is complete in itself: it can feed a further --rows-from
    assert len(_rows(second / "owlapi_files.csv")) == 2
    assert set(read_metrics(second / "owlapi_metrics.tsv")) == {hp, pp}


@pytest.mark.skipif(not JAR or not Path(JAR).is_file(),
                    reason="set OWLAPI_METRICS_JAR to the built owlapi-metrics jar")
def test_real_tool_through_the_cli(tmp_path):
    man, corpus = _tiny_release(tmp_path)
    out = tmp_path / "out"

    rc = run_rq_stats.main(["--manifest", str(man), "--corpus", str(corpus), "--out", str(out),
                            "--owlapi-jar", JAR, "--owlapi-xmx", "512m",
                            "--owlapi-timeout", "120"])

    assert rc == 0
    [row] = _rows(out / "rq3_pairs.csv")
    assert (row["comparison"], row["constructs_added"]) == ("adds", "UNIVERSAL_RESTRICTION")
    rel = {"github/h1/h1.ttl", "github/h1/patterns/pa.ttl"}
    assert {r["path"] for r in _rows(out / "owlapi_files.csv")} == rel
    assert set(read_metrics(out / "owlapi_metrics.tsv")) == rel


# ----------------------------------------------------------------------
# the CLI runs the tool: its settings, one host per JVM, merges, paths
# ----------------------------------------------------------------------

PATTERN_B = TTL + """
<http://pat.example/pb.owl> a owl:Ontology .
p:rel a owl:ObjectProperty .
"""


def _release(tmp_path, hosts, patterns=(("pa", PATTERN),)):
    """hosts: (dataset, ontology id, host text); every host gets ``patterns``."""
    corpus = tmp_path / "corpus"
    for ds, oid, text in hosts:
        files = [(f"{ds}/{oid}/{oid}.ttl", text)]
        files += [(f"{ds}/{oid}/patterns/{name}.ttl", pt) for name, pt in patterns]
        for rel, body in files:
            (corpus / rel).parent.mkdir(parents=True, exist_ok=True)
            (corpus / rel).write_text(body, encoding="utf-8")
    man = tmp_path / "MANIFEST.csv"
    with man.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ontology_id", "dataset", "path", "drop_reason"])
        for ds, oid, _text in hosts:
            w.writerow([oid, ds, "unused", ""])
    return man, corpus


@pytest.fixture
def fake_jar(tmp_path, monkeypatch):
    """A jar file the CLI is pointed at, run as the logging stand-in (with the
    heap retry's heap when one is asked for)."""
    cmd, log = _logging_tool(tmp_path)
    monkeypatch.setattr(owlapi, "tool_command",
                        lambda args, xmx=None: cmd + (["--fake-xmx", xmx] if xmx else []))
    jar = tmp_path / "build" / "owlapi-metrics-1.1.0-all.jar"
    jar.parent.mkdir()
    jar.write_bytes(b"stand-in")
    return jar, log


def _local_spellings(*roots):
    out = set()
    for r in roots:
        s = str(Path(r).resolve())
        out |= {s, s.replace("\\", "/"), s.replace("\\", "\\\\"), Path(r).as_posix()}
    return out


def _assert_no_local_paths(out, *roots):
    bad = _local_spellings(*roots)
    for f in sorted(out.iterdir()):
        text = f.read_text(encoding="utf-8")
        found = [s for s in bad if s in text]
        assert not found, (f.name, found)


def test_the_tool_runs_as_java_with_the_heap_cap():
    args = run_rq_stats.parse_args(["--manifest", "m.csv", "--corpus", "c", "--out", "y",
                                    "--owlapi-jar", "t/owlapi-metrics-1.1.0-all.jar",
                                    "--owlapi-xmx", "16g"])
    assert owlapi.tool_command(args) == [
        "java", "-Xmx16g", "-jar", str(Path("t/owlapi-metrics-1.1.0-all.jar"))]


def test_the_heap_retry_runs_java_with_its_own_heap_cap():
    args = run_rq_stats.parse_args(["--manifest", "m.csv", "--corpus", "c", "--out", "y",
                                    "--owlapi-jar", "t/owlapi-metrics-1.1.0-all.jar",
                                    "--owlapi-xmx", "16g", "--owlapi-retry-xmx", "64g"])
    assert args.owlapi_retry_xmx == "64g"
    assert owlapi.tool_command(args, args.owlapi_retry_xmx) == [
        "java", "-Xmx64g", "-jar", str(Path("t/owlapi-metrics-1.1.0-all.jar"))]


@pytest.mark.parametrize("extra", [
    ["--owlapi-jar", "t.jar", "--owlapi-xmx", "16g", "--owlapi-retry-xmx", "16g"],
    ["--owlapi-jar", "t.jar", "--owlapi-xmx", "16g", "--owlapi-retry-xmx", "8g"],
    ["--owlapi-jar", "t.jar", "--owlapi-xmx", "1g", "--owlapi-retry-xmx", "512m"],
    ["--owlapi-jar", "t.jar", "--owlapi-retry-xmx", "lots"],
    ["--owlapi-retry-xmx", "64g"],                       # nothing is measured
])
def test_a_heap_retry_needs_the_jar_and_a_larger_heap(extra, capsys):
    with pytest.raises(SystemExit):
        run_rq_stats.parse_args(["--manifest", "m.csv", "--corpus", "c", "--out", "y",
                                 *extra])
    err = capsys.readouterr().err
    assert "error: --owlapi-retry-xmx" in err and "unrecognized" not in err, err


def test_a_heap_retry_in_megabytes_above_the_heap_is_accepted():
    args = run_rq_stats.parse_args(["--manifest", "m.csv", "--corpus", "c", "--out", "y",
                                    "--owlapi-jar", "t.jar", "--owlapi-xmx", "1g",
                                    "--owlapi-retry-xmx", "2048m"])
    assert args.owlapi_retry_xmx == "2048m"


def test_cli_heap_retry_is_labelled_per_host_and_kept_by_a_merge(tmp_path, fake_jar):
    jar, log = fake_jar
    man, corpus = _release(tmp_path, [("OBO", "OOMhost", HOST + "#" + "x" * 50 + "\n"),
                                      ("OBO", "small", HOST)])
    out, merged = tmp_path / "out", tmp_path / "merged"

    rc = run_rq_stats.main(["--manifest", str(man), "--corpus", str(corpus),
                            "--out", str(out), "--owlapi-jar", str(jar),
                            "--owlapi-xmx", "16g", "--owlapi-timeout", "3600",
                            "--owlapi-one-host-per-jvm", "--owlapi-retry-xmx", "64g"])

    assert rc == 0
    assert log.read_text(encoding="utf-8").splitlines()[-1] == (
        "xmx=64g OBO/OOMhost/OOMhost.ttl")
    hosts = {r["ontology"]: r for r in _rows(out / "rq3_hosts.csv")}
    assert (hosts["OOMhost"]["host_status"], hosts["OOMhost"]["host_xmx"],
            hosts["OOMhost"]["host_attempts"], hosts["OOMhost"]["host_annotations_loaded"]
            ) == ("ok", "64g", "oom|ok", "true")
    assert (hosts["small"]["host_xmx"], hosts["small"]["host_attempts"]) == ("2g", "ok")
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (s["meta"]["owlapi"]["xmx"], s["meta"]["owlapi"]["retry_xmx"]) == ("16g", "64g")
    by_host = {h["ontology"]: h for h in s["rq3"]["OBO"]["hosts"]}
    assert (by_host["OOMhost"]["host_xmx"], by_host["OOMhost"]["host_attempts"]) == (
        "64g", "oom|ok")

    assert run_rq_stats.main(["--rows-from", str(out), "--out", str(merged)]) == 0
    m = json.loads((merged / "summary.json").read_text(encoding="utf-8"))
    assert [(x["source"], x["xmx"], x["retry_xmx"]) for x in m["meta"]["owlapi"]["sources"]] == [
        ("out", "16g", "64g")]
    assert {r["ontology"]: r["host_attempts"] for r in _rows(merged / "rq3_hosts.csv")} == {
        "OOMhost": "oom|ok", "small": "ok"}


def test_cli_measures_one_host_per_jvm_smallest_first_and_records_its_settings(
        tmp_path, fake_jar):
    jar, log = fake_jar
    man, corpus = _release(tmp_path, [("OBO", "big", HOST + "#" + "x" * 500 + "\n"),
                                      ("OBO", "CRASHmid", HOST + "#" + "x" * 200 + "\n"),
                                      ("OBO", "small", HOST)])
    out = tmp_path / "out"

    rc = run_rq_stats.main(["--manifest", str(man), "--corpus", str(corpus),
                            "--out", str(out), "--owlapi-jar", str(jar),
                            "--owlapi-xmx", "16g", "--owlapi-timeout", "3600",
                            "--owlapi-one-host-per-jvm", "--owlapi-retry-without-annotations"])

    assert rc == 0
    # the pattern files in one JVM, then each host alone, smallest first, then
    # the retry of the host whose JVM died, without annotation axioms
    assert log.read_text(encoding="utf-8").splitlines() == [
        "OBO/big/patterns/pa.ttl", "OBO/small/small.ttl", "OBO/CRASHmid/CRASHmid.ttl",
        "OBO/big/big.ttl", "noann OBO/CRASHmid/CRASHmid.ttl"]
    crashed = read_metrics(out / "owlapi_metrics.tsv")["OBO/CRASHmid/CRASHmid.ttl"]
    first = crashed["_history"][0]
    size = (corpus / "OBO" / "CRASHmid" / "CRASHmid.ttl").stat().st_size
    assert (first["status"], first["xmx"], first["timeout_s"], first["size_bytes"],
            first["annotations_loaded"]) == ("crashed", "16g", "3600", str(size), "true")
    hosts = {r["ontology"]: r for r in _rows(out / "rq3_hosts.csv")}
    assert (hosts["CRASHmid"]["host_status"], hosts["CRASHmid"]["host_attempts"],
            hosts["CRASHmid"]["host_annotations_loaded"]) == ("ok", "crashed|ok", "false")
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    o = s["meta"]["owlapi"]
    assert {k: o[k] for k in ("jar", "xmx", "timeout_s", "max_mb", "sample", "seed",
                              "one_host_per_jvm", "retry_without_annotations")} == {
        "jar": "owlapi-metrics-1.1.0-all.jar", "xmx": "16g", "timeout_s": 3600,
        "max_mb": 0.0, "sample": 0, "seed": 42, "one_host_per_jvm": True,
        "retry_without_annotations": True}
    assert s["rq3"]["OBO"]["comparison"]["hosts_measured"] == "3 of 3"
    assert [h["ontology"] for h in s["rq3"]["OBO"]["hosts"]] == ["CRASHmid", "big", "small"]
    _assert_no_local_paths(out, tmp_path)


def test_rows_from_keeps_each_source_runs_settings_and_names_no_paths(tmp_path, fake_jar):
    jar, _log = fake_jar
    man, corpus = _release(tmp_path, [("github", "g1", HOST), ("OBO", "o1", HOST + "# o\n")])
    a, b, ab, abc = (tmp_path / "parts" / n for n in ("a", "b", "ab", "abc"))
    common = ["--manifest", str(man), "--corpus", str(corpus), "--owlapi-jar", str(jar)]
    assert run_rq_stats.main(common + ["--datasets", "github", "--out", str(a)]) == 0
    assert run_rq_stats.main(common + ["--datasets", "OBO", "--out", str(b),
                                       "--owlapi-xmx", "16g", "--owlapi-timeout", "3600",
                                       "--owlapi-max-mb", "900", "--owlapi-sample", "1",
                                       "--owlapi-seed", "7", "--owlapi-one-host-per-jvm"]) == 0

    assert run_rq_stats.main(["--rows-from", str(a), str(b), "--out", str(ab)]) == 0
    assert run_rq_stats.main(["--rows-from", str(ab), "--out", str(abc)]) == 0

    want = [("a", "3g", 300, 0.0, 0, 42, False), ("b", "16g", 3600, 900.0, 1, 7, True)]
    for d, prefix in ((ab, ""), (abc, "ab/")):
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        src = s["meta"]["owlapi"]["sources"]
        assert [(x["source"], x["xmx"], x["timeout_s"], x["max_mb"], x["sample"],
                 x["seed"], x["one_host_per_jvm"]) for x in src] == [
            (prefix + w[0], *w[1:]) for w in want], d.name
        assert [x["jar"] for x in src] == ["owlapi-metrics-1.1.0-all.jar"] * 2
        assert [(x["source"], x["datasets"], x["manifest"]) for x in s["meta"]["sources"]] == [
            (prefix + "a", ["github"], "MANIFEST.csv"), (prefix + "b", ["OBO"], "MANIFEST.csv")]
        assert s["rq3"]["github"]["comparison"]["hosts_measured"] == "1 of 1"
        assert s["rq3"]["OBO"]["comparison"]["hosts_measured"] == "1 of 1"
    assert json.loads((ab / "summary.json").read_text(encoding="utf-8"))[
        "meta"]["rows_from"] == ["a", "b"]
    for d in (a, b, ab, abc):
        _assert_no_local_paths(d, tmp_path)


def test_rows_from_does_not_measure(tmp_path, fake_jar):
    jar, _log = fake_jar
    with pytest.raises(SystemExit):
        run_rq_stats.main(["--rows-from", str(tmp_path / "a"), "--out", str(tmp_path / "b"),
                           "--owlapi-jar", str(jar)])


def _header(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return next(csv.reader(fh))


def test_rq3_csvs_have_their_columns_when_the_first_pair_is_not_measured(tmp_path):
    man, corpus = _release(tmp_path, [("github", "h1", HOST)],
                           patterns=(("pa", PATTERN), ("pb", PATTERN_B)))
    first, second = tmp_path / "first", tmp_path / "second"
    assert run_rq_stats.main(["--manifest", str(man), "--corpus", str(corpus),
                              "--out", str(first)]) == 0
    host = _rows(first / "per_ontology.csv")[0]
    pairs = {r["pattern"]: r for r in _rows(first / "pairs.csv")}
    assert [r["pattern"] for r in _rows(first / "pairs.csv")] == ["pa", "pb"]
    hp, pa, pb = host["main_file"], pairs["pa"]["pattern_file"], pairs["pb"]["pattern_file"]
    with (first / "owlapi_files.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["role", "dataset", "ontology", "pattern", "path", "sha256", "measured_as"])
        w.writerow(["host", "github", "h1", "", hp, host["main_sha256"], hp])
        w.writerow(["pattern", "github", "h1", "pa", pa, pairs["pa"]["pattern_sha256"], pa])
        w.writerow(["pattern", "github", "h1", "pb", pb, pairs["pb"]["pattern_sha256"], pb])
    with (first / "owlapi_metrics.tsv").open("w", newline="", encoding="utf-8") as fh:
        fh.write("\t".join(TSV_COLUMNS) + "\n")
        for path in (hp, pb):               # pa (the first pair) has no measurement
            row = dict.fromkeys(TSV_COLUMNS, "")
            row.update(path=path, status="ok", constructs="FULL_EXISTENTIAL")
            fh.write("\t".join(row[c] for c in TSV_COLUMNS) + "\n")

    assert run_rq_stats.main(["--rows-from", str(first), "--out", str(second)]) == 0

    assert _header(second / "rq3_pairs.csv") == PAIR_COLUMNS
    assert [(r["pattern"], r["comparison"]) for r in _rows(second / "rq3_pairs.csv")] == [
        ("pa", "not_measured"), ("pb", "same")]
    assert _header(second / "rq3_hosts.csv") == HOST_COLUMNS
    assert _rows(second / "rq3_hosts.csv")[0]["comparison"] == "not_measured"
    assert _header(second / "rq3_comparison.csv") == COMPARISON_COLUMNS


def test_rq3_csvs_keep_their_header_when_no_pair_is_reused(tmp_path, fake_jar):
    jar, _log = fake_jar
    lone = TTL + "<http://host.example/l> a owl:Ontology . h:Z a owl:Class .\n"
    man, corpus = _release(tmp_path, [("github", "lone", lone)])
    out = tmp_path / "out"

    rc = run_rq_stats.main(["--manifest", str(man), "--corpus", str(corpus), "--out", str(out),
                            "--population", "all", "--owlapi-jar", str(jar)])

    assert rc == 0
    for name, cols in (("rq3_pairs", PAIR_COLUMNS), ("rq3_hosts", HOST_COLUMNS),
                       ("rq3_comparison", COMPARISON_COLUMNS)):
        assert _header(out / f"{name}.csv") == cols, name
        assert _rows(out / f"{name}.csv") == [], name
    for name in ("rq3_groups", "rq3_profiles", "rq3_by_pattern"):
        assert _header(out / f"{name}.csv") == owlapi.TABLE_COLUMNS[name], name


# ----------------------------------------------------------------------
# the output files: one list, which .gitignore re-includes by name
# ----------------------------------------------------------------------

def test_a_run_writes_exactly_the_listed_output_files(tmp_path, fake_jar):
    jar, _log = fake_jar
    man, corpus = _release(tmp_path, [("github", "g1", HOST)])
    plain, measured, merged = (tmp_path / n for n in ("plain", "measured", "merged"))
    common = ["--manifest", str(man), "--corpus", str(corpus)]

    assert run_rq_stats.main(common + ["--out", str(plain)]) == 0
    assert run_rq_stats.main(common + ["--out", str(measured), "--owlapi-jar", str(jar)]) == 0
    assert run_rq_stats.main(["--rows-from", str(measured), "--out", str(merged)]) == 0

    listed = run_rq_stats.OUTPUT_FILES
    assert len(set(listed)) == len(listed)
    assert set(run_rq_stats.RQ3_FILES) < set(listed)
    for d in (measured, merged):
        assert sorted(p.name for p in d.iterdir()) == sorted(listed), d.name
    assert sorted(p.name for p in plain.iterdir()) == sorted(
        set(listed) - set(run_rq_stats.RQ3_FILES))
    # the usage text names every one of them
    assert [n for n in listed if n not in run_rq_stats.__doc__] == []


# ----------------------------------------------------------------------
# a host the rdflib analysis could not read is one of the "n" of "k of n"
# ----------------------------------------------------------------------

def test_a_host_the_analysis_could_not_read_counts_in_k_of_n_and_has_its_row():
    # e.g. a DOS-DP giant left unparsed under --max-mb: one of the dataset's
    # hosts all the same, so RQ3 says "2 of 6", not "2 of 5"
    skipped = [{"dataset": "github", "ontology": "Z", "reason": "size_limit",
                "detail": "415236096 bytes > 100.0 MB"}]

    t = rq3_tables(PAIRS, PER_ONTO, METRICS, skipped)

    (c,) = table(t, "rq3_comparison")
    assert (c["n_hosts"], c["n_hosts_compared"], c["n_hosts_not_measured"],
            c["n_hosts_not_analysed"], c["hosts_measured"]) == (6, 2, 1, 1, "2 of 6")
    assert c["failure_statuses"] == "host:oom=1;not_analysed:size_limit=1;pattern:error=1"
    assert c["pct_host_beyond_patterns"] == 50.0          # still over compared hosts
    z = {r["ontology"]: r for r in table(t, "rq3_hosts")}["Z"]
    assert (z["comparison"], z["host_status"], z["host_error"]) == (
        "not_analysed", "", "size_limit: 415236096 bytes > 100.0 MB")
    for name, rows in t.items():
        for r in rows:
            assert list(r) == owlapi.TABLE_COLUMNS[name], name


def test_a_dosdp_host_skipped_in_its_own_run_is_counted_after_the_merge(tmp_path, fake_jar):
    jar, _log = fake_jar
    man, corpus = _release(tmp_path, [("OBO", "small", HOST),
                                      ("OBO", "giant", HOST + "#" + "x" * 500 + "\n")])
    a, b, ab = (tmp_path / "runs" / n for n in ("small", "giant", "merged"))
    common = ["--manifest", str(man), "--corpus", str(corpus), "--datasets", "OBO",
              "--owlapi-jar", str(jar), "--owlapi-one-host-per-jvm"]
    assert run_rq_stats.main(common + ["--ontologies", "small", "--out", str(a)]) == 0
    # the giant's file is above the analysis limit: an expected skip (exit 0)
    assert run_rq_stats.main(common + ["--ontologies", "giant", "--max-mb", "0.0004",
                                       "--out", str(b)]) == 0

    assert run_rq_stats.main(["--rows-from", str(a), str(b), "--out", str(ab)]) == 0

    s = json.loads((ab / "summary.json").read_text(encoding="utf-8"))
    assert s["counts"]["OBO"] == {"n_manifest_rows": 2, "n_analysed": 1, "n_skipped": 1}
    assert s["rq3"]["OBO"]["comparison"]["hosts_measured"] == "1 of 2"
    assert [(h["ontology"], h["comparison"]) for h in s["rq3"]["OBO"]["hosts"]] == [
        ("giant", "not_analysed"), ("small", "same")]     # the stand-in: no constructs
    assert s["rq3"]["OBO"]["hosts"][0]["host_error"].startswith("size_limit: ")

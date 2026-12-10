"""
RQ3: where the logical complexity of an ODP-reusing ontology comes from,
measured with the OWL API instead of the v1.x rdflib labeller (dl_label).

Measurement (pipeline/owlapi-metrics 1.1.0, OWL API 5.5.1; TSV_COLUMNS)
    Every host file and every pattern file of a reused pair is loaded on its
    own, unstripped; owl:imports are never followed or mapped (CAVEATS.md).
    Per file: the DLExpressivityChecker's DL name and minimal languages, its
    construct set BEFORE trimming (``constructs``), axiom and entity counts,
    and OWL 2 EL/QL/RL/DL membership three ways:
      primary              owl2_*_ignoring_decl_iri: ignores UseOfUndeclared*,
                           UseOfNonAbsoluteIRI and every violation raised by an
                           axiom that names a relative IRI. Those axioms (the
                           <script xmlns=""/> artefact of 68 P&R files) are
                           removed before constructs and languages are taken
                           and counted in n_relative_iri_axioms.
      strict               owl2_*: isInProfile() on the file as loaded
      ignoring_undeclared  owl2_*_ignoring_undeclared: the v1.4.0-preview rule
    Each row also says what it ran under: xmx, timeout_s, annotations_loaded.
    Files are measured once per content hash. A failure is a row too, with
    its real status: error | timeout | oom | crashed; skipped_size only for a
    file never attempted because it is above a declared --owlapi-max-mb.

Construct groups (CONSTRUCT_GROUPS), over the checker's construct names
    boolean          CONCEPT_INTERSECTION, CONCEPT_UNION, CONCEPT_COMPLEX_NEGATION,
                     ATOMIC_NEGATION
    existential      FULL_EXISTENTIAL, LIMITED_EXISTENTIAL
    universal        UNIVERSAL_RESTRICTION
    cardinality      N (unqualified), Q (qualified) cardinality restrictions
    functional       F (functional / inverse-functional properties)
    nominals         NOMINALS (oneOf, hasValue with an individual, same-as)
    role_hierarchy   ROLE_HIERARCHY (subPropertyOf, equivalent properties)
    role_inverse     ROLE_INVERSE (inverseOf, inverse property expressions,
                     symmetric and inverse-functional properties)
    role_transitive  ROLE_TRANSITIVE
    role_complex     ROLE_REFLEXIVITY_CHAINS, ROLE_COMPLEX (chains, reflexive,
                     irreflexive, asymmetric, disjoint properties, hasSelf)
    domain_range     ROLE_DOMAIN_RANGE
    datatypes        D (data properties, literals, datatypes)
    The checker's own encodings apply: owl:oneOf also adds CONCEPT_UNION,
    disjoint classes count as CONCEPT_COMPLEX_NEGATION, an object hasValue also
    adds FULL_EXISTENTIAL, a data allValuesFrom adds only D, and keys (HasKey)
    and class equivalence are not constructs at all. Functional properties and
    cardinality restrictions are separate groups on purpose: the v1.x "Card."
    column mixed them, and then argued from a label that mapped one onto the other.

Subsumption (SUBSUMES, ``closure``, ``beyond``)
    OWL API's own Construct.includedConstructs: FULL_EXISTENTIAL covers
    LIMITED_EXISTENTIAL; ROLE_REFLEXIVITY_CHAINS covers ROLE_HIERARCHY and
    ROLE_TRANSITIVE; ROLE_COMPLEX covers those three; N covers F; Q covers N
    and F. A construct one side uses is no addition when the other side uses
    a construct that covers it.

The comparison (unit: ontology; rq3_hosts, rq3_comparison; ``compare``)
    Each host against the UNION of the construct sets of all its reused
    patterns, subsumption-aware:
    same          neither side uses a construct the other cannot express
    adds          the host uses a construct no reused pattern uses or covers,
                  and the patterns use nothing the host cannot express
    fewer         the reverse
    incomparable  each side has a construct the other cannot express
    failed        the host or a reused pattern was measured, not ok
    not_measured  the host or a reused pattern has no measurement
    not_analysed  the rdflib analysis could not read the host (skipped.csv,
                  e.g. a DOS-DP giant under --max-mb); still one of the n
    Shares are over compared hosts; ``hosts_measured`` says "k of n".
    adds + incomparable is the host "beyond its patterns" (the analogue of
    v1.x's "More expr.", now per host against the union).

Kind of construct added (rq3_groups; ``kinds_added``)
    pct_kind_added   the share of compared hosts that use a construct of the
                     group which no reused pattern uses or covers: THE one
                     reported value per group. The definitions v1.x used are
                     kept in the CSV only, named as such (group_added,
                     construct_added, pairs_construct_added_raw).

Per reused pair (rq3_pairs, rq3_by_pattern; CSV only)
    The host against each pattern alone, subsumption-aware, and by plain set
    inclusion (``compare_raw``, the comparison with v1.x).

Running the tool (``measure_files``)
    Default: one batch per run, the tool restarted after each failure.
    --owlapi-one-host-per-jvm (DOS-DP): the pattern files in one JVM, then
    each host file in a JVM of its own, smallest first.
    --owlapi-retry-xmx X: each file whose status is oom, timeout or crashed
    is measured once more, as loaded, in a JVM of its own with the larger
    heap X; the new row records xmx X and the first row stays (``attempts``:
    "oom|ok"; rq3_hosts host_xmx and host_attempts).
    --owlapi-retry-without-annotations: each file whose status is (still)
    oom, timeout or crashed is measured once more without its annotation
    axioms (with the heap retry's heap when one was given); the row says
    annotations_loaded=false and the first row stays.
    Merges (--rows-from): ``merge_metrics`` keeps every row; summary.json
    keeps each source run's settings (``source_settings``).
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

CONSTRUCT_GROUPS: dict[str, frozenset[str]] = {
    "boolean": frozenset({"CONCEPT_INTERSECTION", "CONCEPT_UNION",
                          "CONCEPT_COMPLEX_NEGATION", "ATOMIC_NEGATION"}),
    "existential": frozenset({"FULL_EXISTENTIAL", "LIMITED_EXISTENTIAL"}),
    "universal": frozenset({"UNIVERSAL_RESTRICTION"}),
    "cardinality": frozenset({"N", "Q"}),
    "functional": frozenset({"F"}),
    "nominals": frozenset({"NOMINALS"}),
    "role_hierarchy": frozenset({"ROLE_HIERARCHY"}),
    "role_inverse": frozenset({"ROLE_INVERSE"}),
    "role_transitive": frozenset({"ROLE_TRANSITIVE"}),
    "role_complex": frozenset({"ROLE_REFLEXIVITY_CHAINS", "ROLE_COMPLEX"}),
    "domain_range": frozenset({"ROLE_DOMAIN_RANGE"}),
    "datatypes": frozenset({"D"}),
}
GROUP_OF: dict[str, str] = {c: g for g, cs in CONSTRUCT_GROUPS.items() for c in cs}

# Output columns of the Java tool (Metrics.COLUMNS of owlapi-metrics 1.1.0),
# in order; a test keeps the two lists equal.
TSV_COLUMNS: tuple[str, ...] = (
    "path", "status", "error", "format", "load_ms", "size_bytes",
    "dl_name", "dl_languages", "constructs", "constructs_trimmed",
    "owl2_el", "owl2_ql", "owl2_rl", "owl2_dl",
    "owl2_el_ignoring_undeclared", "owl2_ql_ignoring_undeclared",
    "owl2_rl_ignoring_undeclared", "owl2_dl_ignoring_undeclared",
    "owl2_el_ignoring_decl_iri", "owl2_ql_ignoring_decl_iri",
    "owl2_rl_ignoring_decl_iri", "owl2_dl_ignoring_decl_iri",
    "n_relative_iri_axioms", "dl_violation_types",
    "n_axioms", "n_logical_axioms", "n_classes", "n_object_properties",
    "n_data_properties", "n_individuals", "n_imports_declared",
    "xmx", "timeout_s", "annotations_loaded", "owlapi_version", "tool_version",
)
# Columns a TSV must have to be read: older tools (1.0.0) wrote no primary
# profile columns and no run settings, and reading them would give 0 % silently.
REQUIRED_TSV_COLUMNS: tuple[str, ...] = (
    "owl2_dl_ignoring_decl_iri", "n_relative_iri_axioms", "xmx", "timeout_s",
    "annotations_loaded")
# Statuses of an attempted measurement that failed; the only ones retried
# without annotation axioms. skipped_size (never attempted) is not one of them.
RETRY_STATUSES = frozenset({"oom", "timeout", "crashed"})
PROFILES = ("owl2_el", "owl2_ql", "owl2_rl", "owl2_dl")
COMPARISONS = ("adds", "same", "fewer", "incomparable")
EXIT_TIMEOUT, EXIT_OOM = 3, 4


# OWL API 5.5.1 ``Construct.includedConstructs`` (read with javap): the
# constructs each construct subsumes, i.e. can express. ``Construct.trim``
# uses exactly this relation to name a DL; nothing else subsumes anything.
SUBSUMES: dict[str, frozenset[str]] = {
    "FULL_EXISTENTIAL": frozenset({"LIMITED_EXISTENTIAL"}),
    "ROLE_REFLEXIVITY_CHAINS": frozenset({"ROLE_HIERARCHY", "ROLE_TRANSITIVE"}),
    "ROLE_COMPLEX": frozenset({"ROLE_REFLEXIVITY_CHAINS", "ROLE_HIERARCHY",
                               "ROLE_TRANSITIVE"}),
    "N": frozenset({"F"}),
    "Q": frozenset({"N", "F"}),
}


def constructs_of(m: dict) -> set[str]:
    return set(filter(None, str(m.get("constructs", "")).split("|")))


def groups_of(constructs: set[str]) -> set[str]:
    return {GROUP_OF[c] for c in constructs if c in GROUP_OF}


def closure(constructs) -> set[str]:
    """``constructs`` plus every construct one of them subsumes (``SUBSUMES``,
    transitively): what a side can express."""
    out = set(constructs)
    stack = list(out)
    while stack:
        for d in SUBSUMES.get(stack.pop(), ()):
            if d not in out:
                out.add(d)
                stack.append(d)
    return out


def beyond(a, b) -> set[str]:
    """Constructs of ``a`` that ``b`` neither uses nor subsumes."""
    cb = closure(b)
    return {c for c in a if c not in cb}


def _classify(a_beyond: bool, b_beyond: bool) -> str:
    if not a_beyond and not b_beyond:
        return "same"
    if a_beyond and not b_beyond:
        return "adds"
    if b_beyond and not a_beyond:
        return "fewer"
    return "incomparable"


def compare(host, pattern) -> str:
    """same | adds | fewer | incomparable, subsumption-aware: ``adds`` when the
    host uses a construct the pattern side neither uses nor subsumes, and the
    pattern side uses nothing the host cannot express (``beyond``)."""
    return _classify(bool(beyond(host, pattern)), bool(beyond(pattern, host)))


def compare_raw(host, pattern) -> str:
    """The same classes by plain inclusion of the untrimmed construct sets (no
    subsumption): kept for the comparison with v1.x only."""
    h, p = set(host), set(pattern)
    return _classify(bool(h - p), bool(p - h))


def kinds_added(host, patterns) -> set[str]:
    """Groups in which the host uses a construct that no reused pattern uses or
    subsumes: the RQ3 "kind of construct added"."""
    return groups_of(beyond(host, patterns))


def group_additions(host: set[str], pattern: set[str]) -> tuple[set[str], set[str]]:
    """The two definitions RQ3 no longer reports as primary (CSV only):
    (groups the host uses and the pattern side lacks entirely, the v1.x
    caption's definition; groups of the constructs the host uses and the
    pattern side lacks, untrimmed and without subsumption, what v1.x computed)."""
    return (groups_of(set(host)) - groups_of(set(pattern)),
            {GROUP_OF[c] for c in set(host) - set(pattern) if c in GROUP_OF})


def _true(v) -> bool:
    return str(v).strip().lower() == "true"


def _pct(n: float, d: float) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def _dist(values: list[str], k: int = 6) -> tuple[str, str]:
    c = Counter(v for v in values if v)
    if not c:
        return "", ""
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[0][0], ";".join(f"{v}={n}" for v, n in ranked[:k])


def _status(m: dict | None) -> str:
    return "" if m is None else str(m.get("status", ""))


def _join(xs) -> str:
    return "|".join(sorted(xs))


# ----------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------

# rq3_hosts.csv, one row per ontology with at least one reused pattern.
HOST_COLUMNS: list[str] = [
    "dataset", "ontology", "host_file", "host_size_bytes", "host_status", "host_error",
    "host_xmx", "host_timeout_s", "host_load_ms", "host_annotations_loaded",
    "host_attempts", "n_reused_patterns", "n_patterns_measured", "n_patterns_failed",
    "n_patterns_not_measured", "pattern_failures", "comparison",
    "constructs_beyond_patterns", "constructs_patterns_beyond_host", "kinds_added",
    "groups_added", "groups_with_added_constructs", "host_constructs",
    "patterns_constructs", "host_dl_languages", "host_n_logical_axioms",
    "host_n_relative_iri_axioms", "host_profiles", "host_profiles_strict",
]
# rq3_pairs.csv, one row per reused (ontology, pattern) pair.
PAIR_COLUMNS: list[str] = [
    "dataset", "ontology", "pattern", "host_status", "pattern_status",
    "comparison", "constructs_added", "constructs_missing",
    "comparison_raw", "constructs_added_raw", "constructs_missing_raw",
    "groups_added", "groups_with_added_constructs",
    "host_constructs", "pattern_constructs", "host_dl_languages",
    "pattern_dl_languages", "host_n_logical_axioms", "pattern_n_logical_axioms",
]
COMPARISON_COLUMNS: list[str] = [
    "dataset", "unit", "n_hosts", "n_hosts_compared", "n_hosts_failed",
    "n_hosts_not_measured", "n_hosts_not_analysed", "hosts_measured", "failure_statuses",
    *[f"{k}_{c}" for c in COMPARISONS for k in ("n", "pct")],
    "n_host_beyond_patterns", "pct_host_beyond_patterns",
    "n_reused_pairs", "n_pairs_compared", "n_pairs_beyond_pattern",
    "pct_pairs_beyond_pattern", "n_pairs_beyond_pattern_raw",
    "pct_pairs_beyond_pattern_raw",
]
GROUP_COLUMNS: list[str] = [
    "dataset", "group", "constructs", "unit", "n_hosts_compared",
    "n_host_has", "pct_host_has", "n_patterns_have", "pct_patterns_have",
    "n_kind_added", "pct_kind_added", "n_group_added", "pct_group_added",
    "n_construct_added", "pct_construct_added", "n_pairs_compared",
    "n_pairs_construct_added_raw", "pct_pairs_construct_added_raw",
]
BY_PATTERN_COLUMNS: list[str] = [
    "dataset", "pattern", "unit", "n_reused_pairs", "n_pairs_compared",
    *[f"n_{c}" for c in COMPARISONS],
    "pattern_dl_languages_mode", "host_dl_languages_mode",
]
PROFILE_SHORT = {"owl2_el": "EL", "owl2_ql": "QL", "owl2_rl": "RL", "owl2_dl": "DL"}
# Profile membership columns of the tool, by rule. "primary" is reported.
PROFILE_RULES: dict[str, str] = {
    "primary": "_ignoring_decl_iri",
    "strict": "",
    "ignoring_undeclared": "_ignoring_undeclared",
}
PROFILE_COLUMNS: list[str] = [
    "dataset", "side", "unit", "n", "n_failed", "n_not_measured",
    "n_with_relative_iri_axioms",
    *[f"{k}_{prof if rule == 'primary' else f'{prof}_{rule}'}"
      for prof in PROFILES for rule in PROFILE_RULES for k in ("n", "pct")],
    "dl_languages_mode", "dl_languages_dist",
]
# Every RQ3 table is written with its own column list, so that a table whose
# first row is not_measured, or that has no row at all, keeps its header.
TABLE_COLUMNS: dict[str, list[str]] = {
    "rq3_hosts": HOST_COLUMNS, "rq3_pairs": PAIR_COLUMNS,
    "rq3_comparison": COMPARISON_COLUMNS, "rq3_groups": GROUP_COLUMNS,
    "rq3_profiles": PROFILE_COLUMNS, "rq3_by_pattern": BY_PATTERN_COLUMNS,
}


def _profiles_in(m: dict, rule: str) -> str:
    suffix = PROFILE_RULES[rule]
    return "|".join(PROFILE_SHORT[p] for p in PROFILES if _true(m.get(p + suffix)))


def rq3_tables(pairs: list[dict], per_onto: list[dict],
               metrics: dict[str, dict], skipped: list[dict] = ()) -> dict[str, list[dict]]:
    """RQ3 tables from row-level data and per-file metrics keyed by sha256.

    ``skipped`` are the rows of skipped.csv: selected manifest rows the rdflib
    analysis could not read (a DOS-DP giant left out under --max-mb, say).
    With --population gated (the paper's) each of them reuses a pattern (G5),
    so each is one of its dataset's RQ3 hosts: never measured, never compared,
    but counted in ``n_hosts`` and listed in rq3_hosts as ``not_analysed``.

    rq3_hosts (unit: ontology with at least one reused pattern, plus each
        host not analysed; HOST_COLUMNS)
        host_file, host_size_bytes, host_status, host_error, host_xmx,
        host_timeout_s, host_load_ms, host_annotations_loaded, host_attempts
            the host measurement as the tool recorded it: path relative to the
            corpus, size, ok | error | timeout | oom | skipped_size | crashed,
            message, the -Xmx and per-file timeout it ran under, load time,
            "false" for a retry without annotation axioms, and the statuses of
            every attempt in order (e.g. "oom|ok")
        n_reused_patterns, n_patterns_measured, n_patterns_failed,
        n_patterns_not_measured, pattern_failures ("pattern:status;...")
        comparison
            the host against the UNION of the construct sets of all its reused
            patterns, subsumption-aware (``compare``): same | adds | fewer |
            incomparable; failed when the host or a reused pattern was measured
            but not ok; not_measured when the host or a reused pattern has no
            measurement; not_analysed when the rdflib analysis could not read
            the host (host_error: "<skip reason>: <detail>"). A host is
            compared only with every reused pattern known.
        constructs_beyond_patterns       host constructs no reused pattern uses
                                         or subsumes (``beyond``)
        constructs_patterns_beyond_host  pattern constructs the host neither
                                         uses nor subsumes
        kinds_added                      the groups of constructs_beyond_patterns
                                         (``kinds_added``): the reported "kind"
        groups_added, groups_with_added_constructs
                                         ``group_additions`` against the union
                                         (CSV only: group-level / raw)
        host_constructs, patterns_constructs
                                         untrimmed sets; patterns_* is the union
        host_dl_languages, host_n_logical_axioms, host_n_relative_iri_axioms
        host_profiles, host_profiles_strict
                                         OWL 2 profiles the file is in ("EL|DL"),
                                         under the primary rule and strictly
                                         (``_profiles``)
    rq3_pairs (unit: reused pair; PAIR_COLUMNS) -- row-level evidence for the
        per-pair view and for the comparison with v1.x
        comparison, constructs_added, constructs_missing
            the host against this one pattern, subsumption-aware
        comparison_raw, constructs_added_raw, constructs_missing_raw
            the same by plain inclusion of untrimmed sets (``compare_raw``)
        groups_added, groups_with_added_constructs
            ``group_additions`` against this pattern (raw, the v1.x analogue)
        host_/pattern_constructs, _dl_languages, _n_logical_axioms
        comparison is failed / not_measured as for hosts, per side.
    rq3_comparison (unit: ontology; COMPARISON_COLUMNS), per dataset
        n_hosts, n_hosts_compared, n_hosts_failed, n_hosts_not_measured,
        n_hosts_not_analysed (in n_hosts), hosts_measured ("k of n": compared
            of n_hosts), failure_statuses ("host:oom=1;not_analysed:size_limit=1;
            pattern:error=2": the failed host's own status, else each failed
            reused pattern; and the skip reason of each host not analysed)
        n_/pct_ adds, same, fewer, incomparable over compared hosts
        n_/pct_host_beyond_patterns   adds + incomparable: the host uses at least
            one construct that none of its reused patterns uses or subsumes
            (the "More expr." column, now per host against the union)
        n_reused_pairs, n_pairs_compared, n_/pct_pairs_beyond_pattern
            per reused pair against its own pattern, subsumption-aware
        n_/pct_pairs_beyond_pattern_raw
            per pair by plain set inclusion: the analogue of v1.x's "More expr."
    rq3_groups (unit: compared host), per dataset and CONSTRUCT_GROUPS group
        n_hosts_compared, n_/pct_host_has (the host uses the group),
        n_/pct_patterns_have (the union of its reused patterns uses the group),
        n_/pct_kind_added   the host uses a construct of this group that no
                            reused pattern uses or subsumes. THE reported value.
        n_/pct_group_added  CSV only: the host uses the group, the union none of it
        n_/pct_construct_added
                            CSV only: the host uses a construct of the group the
                            union lacks, untrimmed, no subsumption
        n_pairs_compared, n_/pct_pairs_construct_added_raw
                            CSV only: per reused pair against its own pattern,
                            raw: what v1.x computed (with dl_label's sets)
    rq3_profiles (see ``_profiles``) and rq3_by_pattern (unit: reused pair; per
        pattern name, the per-pair subsumption-aware comparison and the modes of
        both sides' dl_languages).
    """
    host_of = {(o["dataset"], o["ontology"]): o for o in per_onto}
    reused = [p for p in pairs if int(p["n_reused"]) > 0]
    by_host: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in reused:
        by_host[(p["dataset"], p["ontology"])].append(p)

    pair_rows = []
    for p in reused:
        o = host_of.get((p["dataset"], p["ontology"]))
        hm = metrics.get(o["main_sha256"]) if o else None
        pair_rows.append(_pair_row(p, hm, metrics.get(p["pattern_sha256"])))
    host_rows = [_host_row(ds, onto, host_of.get((ds, onto)), ps, metrics)
                 for (ds, onto), ps in sorted(by_host.items())]
    for s in skipped:
        row = dict.fromkeys(HOST_COLUMNS, "")
        row.update({"dataset": s["dataset"], "ontology": s["ontology"],
                    "n_reused_patterns": 0, "n_patterns_measured": 0,
                    "n_patterns_failed": 0, "n_patterns_not_measured": 0,
                    "comparison": "not_analysed",
                    "host_error": f"{s['reason']}: {s.get('detail', '')}".rstrip(": ")})
        host_rows.append(row)
    host_rows.sort(key=lambda r: (r["dataset"], r["ontology"]))

    hosts_by_ds, pairs_by_ds = defaultdict(list), defaultdict(list)
    for r in host_rows:
        hosts_by_ds[r["dataset"]].append(r)
    for r in pair_rows:
        pairs_by_ds[r["dataset"]].append(r)

    comparison, groups, by_pattern = [], [], []
    for ds in sorted(hosts_by_ds):
        hs, ps = hosts_by_ds[ds], pairs_by_ds[ds]
        done = [r for r in hs if r["comparison"] in COMPARISONS]
        failed = [r for r in hs if r["comparison"] == "failed"]
        n = len(done)
        not_analysed = [r for r in hs if r["comparison"] == "not_analysed"]
        fail_status: Counter = Counter()
        for r in failed:
            if r["host_status"] != "ok":
                fail_status[f"host:{r['host_status']}"] += 1
            else:
                for item in filter(None, r["pattern_failures"].split(";")):
                    fail_status[f"pattern:{item.rsplit(':', 1)[1]}"] += 1
        for r in not_analysed:
            fail_status[f"not_analysed:{r['host_error'].split(':', 1)[0]}"] += 1
        c = Counter(r["comparison"] for r in done)
        pdone = [r for r in ps if r["comparison"] in COMPARISONS]
        n_pb = sum(1 for r in pdone if r["comparison"] in ("adds", "incomparable"))
        n_pbr = sum(1 for r in pdone if r["comparison_raw"] in ("adds", "incomparable"))
        row = {"dataset": ds, "unit": "ontology", "n_hosts": len(hs),
               "n_hosts_compared": n, "n_hosts_failed": len(failed),
               "n_hosts_not_measured": sum(1 for r in hs
                                           if r["comparison"] == "not_measured"),
               "n_hosts_not_analysed": len(not_analysed),
               "hosts_measured": f"{n} of {len(hs)}",
               "failure_statuses": ";".join(f"{k}={v}"
                                            for k, v in sorted(fail_status.items()))}
        for k in COMPARISONS:
            row[f"n_{k}"] = c[k]
            row[f"pct_{k}"] = _pct(c[k], n)
        row["n_host_beyond_patterns"] = c["adds"] + c["incomparable"]
        row["pct_host_beyond_patterns"] = _pct(c["adds"] + c["incomparable"], n)
        row.update({"n_reused_pairs": len(ps), "n_pairs_compared": len(pdone),
                    "n_pairs_beyond_pattern": n_pb,
                    "pct_pairs_beyond_pattern": _pct(n_pb, len(pdone)),
                    "n_pairs_beyond_pattern_raw": n_pbr,
                    "pct_pairs_beyond_pattern_raw": _pct(n_pbr, len(pdone))})
        comparison.append(row)

        for g, members in CONSTRUCT_GROUPS.items():
            def has(r, col):
                return bool(set(r[col].split("|")) & members)

            def flagged(r, col):
                return g in r[col].split("|")
            hh = sum(1 for r in done if has(r, "host_constructs"))
            ph = sum(1 for r in done if has(r, "patterns_constructs"))
            ka = sum(1 for r in done if flagged(r, "kinds_added"))
            ga = sum(1 for r in done if flagged(r, "groups_added"))
            ca = sum(1 for r in done if flagged(r, "groups_with_added_constructs"))
            pca = sum(1 for r in pdone if flagged(r, "groups_with_added_constructs"))
            groups.append({
                "dataset": ds, "group": g, "constructs": _join(members),
                "unit": "compared host", "n_hosts_compared": n,
                "n_host_has": hh, "pct_host_has": _pct(hh, n),
                "n_patterns_have": ph, "pct_patterns_have": _pct(ph, n),
                "n_kind_added": ka, "pct_kind_added": _pct(ka, n),
                "n_group_added": ga, "pct_group_added": _pct(ga, n),
                "n_construct_added": ca, "pct_construct_added": _pct(ca, n),
                "n_pairs_compared": len(pdone),
                "n_pairs_construct_added_raw": pca,
                "pct_pairs_construct_added_raw": _pct(pca, len(pdone)),
            })

        per_pattern = defaultdict(list)
        for r in ps:
            per_pattern[r["pattern"]].append(r)
        for pat, rs in sorted(per_pattern.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            d = [r for r in rs if r["comparison"] in COMPARISONS]
            cc = Counter(r["comparison"] for r in d)
            by_pattern.append({
                "dataset": ds, "pattern": pat, "unit": "reused pair",
                "n_reused_pairs": len(rs), "n_pairs_compared": len(d),
                **{f"n_{k}": cc[k] for k in COMPARISONS},
                "pattern_dl_languages_mode": _dist([r["pattern_dl_languages"] for r in d])[0],
                "host_dl_languages_mode": _dist([r["host_dl_languages"] for r in d])[0],
            })

    return {"rq3_hosts": host_rows, "rq3_pairs": pair_rows, "rq3_comparison": comparison,
            "rq3_groups": groups, "rq3_profiles": _profiles(reused, per_onto, metrics),
            "rq3_by_pattern": by_pattern}


def _pair_row(p: dict, hm: dict | None, pm: dict | None) -> dict:
    row = dict.fromkeys(PAIR_COLUMNS, "")
    row.update({"dataset": p["dataset"], "ontology": p["ontology"], "pattern": p["pattern"],
                "host_status": _status(hm), "pattern_status": _status(pm)})
    if hm is None or pm is None:
        row["comparison"] = "not_measured"
    elif hm["status"] != "ok" or pm["status"] != "ok":
        row["comparison"] = "failed"
    else:
        hc, pc = constructs_of(hm), constructs_of(pm)
        new_groups, groups_with_new = group_additions(hc, pc)
        row.update({
            "comparison": compare(hc, pc),
            "constructs_added": _join(beyond(hc, pc)),
            "constructs_missing": _join(beyond(pc, hc)),
            "comparison_raw": compare_raw(hc, pc),
            "constructs_added_raw": _join(hc - pc),
            "constructs_missing_raw": _join(pc - hc),
            "groups_added": _join(new_groups),
            "groups_with_added_constructs": _join(groups_with_new),
            "host_constructs": _join(hc), "pattern_constructs": _join(pc),
            "host_dl_languages": hm.get("dl_languages", ""),
            "pattern_dl_languages": pm.get("dl_languages", ""),
            "host_n_logical_axioms": hm.get("n_logical_axioms", ""),
            "pattern_n_logical_axioms": pm.get("n_logical_axioms", ""),
        })
    return row


def _host_row(ds: str, onto: str, o: dict | None, ps: list[dict],
              metrics: dict[str, dict]) -> dict:
    hm = metrics.get(o["main_sha256"]) if o else None
    pms = [(p["pattern"], metrics.get(p["pattern_sha256"])) for p in ps]
    ok = [m for _n, m in pms if m is not None and m["status"] == "ok"]
    failed = [(n, m["status"]) for n, m in pms if m is not None and m["status"] != "ok"]
    missing = [n for n, m in pms if m is None]
    row = dict.fromkeys(HOST_COLUMNS, "")
    row.update({
        "dataset": ds, "ontology": onto, "host_file": o.get("main_file", "") if o else "",
        "n_reused_patterns": len(ps), "n_patterns_measured": len(ok),
        "n_patterns_failed": len(failed), "n_patterns_not_measured": len(missing),
        "pattern_failures": ";".join(f"{n}:{s}" for n, s in sorted(failed)),
    })
    if hm is not None:
        row.update({
            "host_size_bytes": hm.get("size_bytes", ""), "host_status": hm["status"],
            "host_error": hm.get("error", ""), "host_xmx": hm.get("xmx", ""),
            "host_timeout_s": hm.get("timeout_s", ""), "host_load_ms": hm.get("load_ms", ""),
            "host_annotations_loaded": hm.get("annotations_loaded", ""),
            "host_attempts": hm.get("attempts", "") or hm["status"],
        })
    if hm is None:
        row["comparison"] = "not_measured"
    elif hm["status"] != "ok":
        row["comparison"] = "failed"
    elif missing:
        row["comparison"] = "not_measured"
    elif failed:
        row["comparison"] = "failed"
    else:
        hc = constructs_of(hm)
        union: set[str] = set()
        for m in ok:
            union |= constructs_of(m)
        new_groups, groups_with_new = group_additions(hc, union)
        row.update({
            "comparison": compare(hc, union),
            "constructs_beyond_patterns": _join(beyond(hc, union)),
            "constructs_patterns_beyond_host": _join(beyond(union, hc)),
            "kinds_added": _join(kinds_added(hc, union)),
            "groups_added": _join(new_groups),
            "groups_with_added_constructs": _join(groups_with_new),
            "host_constructs": _join(hc), "patterns_constructs": _join(union),
        })
    if hm is not None and hm["status"] == "ok":
        row.update({
            "host_dl_languages": hm.get("dl_languages", ""),
            "host_n_logical_axioms": hm.get("n_logical_axioms", ""),
            "host_n_relative_iri_axioms": hm.get("n_relative_iri_axioms", ""),
            "host_profiles": _profiles_in(hm, "primary"),
            "host_profiles_strict": _profiles_in(hm, "strict"),
        })
    return row


def _profiles(reused, per_onto, metrics) -> list[dict]:
    """OWL 2 profile membership and DL languages per side. Columns:

    side, unit   host (unit: ontology, each analysed host once);
                 pattern (unit: reused pair: a pattern counts once per pair, so
                 DUL, reused in a third of the GitHub pairs, dominates);
                 pattern_distinct (unit: distinct pattern file, by sha256, over
                 the reused pairs: each pattern file counts once)
    n, n_failed, n_not_measured
                 measured ok; measured with another status; no measurement
    n_with_relative_iri_axioms
                 measured files with axioms naming a relative IRI (the
                 <script xmlns=""/> artefact; see the tool's README)
    n_/pct_<profile>   PRIMARY: membership ignoring declaration and IRI-syntax
                 violations: UseOfUndeclared*, UseOfNonAbsoluteIRI, and every
                 violation raised by an axiom that names a relative IRI (those
                 axioms are also left out of the construct sets). Neither
                 changes which constructs a file uses.
    n_/pct_<profile>_strict      the OWL API's isInProfile(), file as loaded
    n_/pct_<profile>_ignoring_undeclared
                 ignoring UseOfUndeclared* only (the v1.4.0-preview column)
    dl_languages_mode, dl_languages_dist   minimal DL languages (top 6)
    Profiles are owl2_el, owl2_ql, owl2_rl, owl2_dl; imports are never loaded.
    """
    sides: dict[tuple[str, str], list] = defaultdict(list)
    for o in per_onto:
        sides[(o["dataset"], "host")].append(metrics.get(o["main_sha256"]))
    distinct: dict[str, dict[str, dict | None]] = defaultdict(dict)
    for p in reused:
        m = metrics.get(p["pattern_sha256"])
        sides[(p["dataset"], "pattern")].append(m)
        distinct[p["dataset"]].setdefault(p["pattern_sha256"], m)
    for ds, ms in distinct.items():
        sides[(ds, "pattern_distinct")] = list(ms.values())
    units = {"host": "ontology", "pattern": "reused pair",
             "pattern_distinct": "distinct pattern file"}
    order = {"host": 0, "pattern": 1, "pattern_distinct": 2}
    out = []
    for (ds, side), ms in sorted(sides.items(), key=lambda kv: (kv[0][0], order[kv[0][1]])):
        ok = [m for m in ms if m and m["status"] == "ok"]
        row = {"dataset": ds, "side": side, "unit": units[side],
               "n": len(ok), "n_failed": sum(1 for m in ms if m and m["status"] != "ok"),
               "n_not_measured": sum(1 for m in ms if not m),
               "n_with_relative_iri_axioms": sum(
                   1 for m in ok if int(m.get("n_relative_iri_axioms") or 0) > 0)}
        for prof in PROFILES:
            for rule, suffix in PROFILE_RULES.items():
                col = prof if rule == "primary" else f"{prof}_{rule}"
                k = sum(1 for m in ok if _true(m.get(prof + suffix)))
                row[f"n_{col}"] = k
                row[f"pct_{col}"] = _pct(k, len(ok))
        mode, dist = _dist([m.get("dl_languages", "") for m in ok])
        row["dl_languages_mode"], row["dl_languages_dist"] = mode, dist
        out.append(row)
    return out


def summarise(tables: dict[str, list[dict]]) -> dict:
    """The RQ3 part of summary.json, per dataset: comparison (rq3_comparison,
    unit ontology, with hosts_measured "k of n"), groups (pct_kind_added is the
    reported value; the other two definitions are named as such), profiles
    (per side), top_patterns (rq3_by_pattern, first 10) and, for datasets with
    at most SUMMARY_MAX_HOSTS hosts (DOS-DP: 8), one row per host, hosts not
    analysed included (comparison not_analysed, the reason in host_error)."""
    out: dict[str, dict] = {}
    for r in tables.get("rq3_comparison", []):
        out.setdefault(r["dataset"], {})["comparison"] = {
            k: v for k, v in r.items() if k != "dataset"}
    for r in tables.get("rq3_groups", []):
        out.setdefault(r["dataset"], {}).setdefault("groups", {})[r["group"]] = {
            k: r[k] for k in ("pct_kind_added", "n_kind_added", "n_hosts_compared",
                              "pct_host_has", "pct_patterns_have",
                              "pct_group_added", "pct_construct_added",
                              "pct_pairs_construct_added_raw")}
    for r in tables.get("rq3_profiles", []):
        out.setdefault(r["dataset"], {}).setdefault("profiles", {})[r["side"]] = {
            k: v for k, v in r.items() if k not in ("dataset", "side")}
    for r in tables.get("rq3_by_pattern", []):
        tops = out.setdefault(r["dataset"], {}).setdefault("top_patterns", [])
        if len(tops) < 10:
            tops.append({k: v for k, v in r.items() if k != "dataset"})
    hosts: dict[str, list[dict]] = defaultdict(list)
    for r in tables.get("rq3_hosts", []):
        hosts[r["dataset"]].append(r)
    for ds, rs in hosts.items():
        if len(rs) <= SUMMARY_MAX_HOSTS:
            out.setdefault(ds, {})["hosts"] = [
                {k: r[k] for k in ("ontology", "host_size_bytes", "host_status", "host_error",
                                   "host_xmx", "host_timeout_s", "host_annotations_loaded",
                                   "host_attempts", "comparison", "kinds_added",
                                   "host_dl_languages", "host_profiles")} for r in rs]
    return out


SUMMARY_MAX_HOSTS = 25


# ----------------------------------------------------------------------
# running the Java tool
# ----------------------------------------------------------------------

def read_metrics(tsv: Path) -> dict[str, dict]:
    """The tool's TSV by path. A later row for a path wins; the earlier ones are
    kept under ``_history`` (not a column), and ``attempts`` lists the statuses
    of all of them in order ("oom|ok"). Raises ValueError for a TSV written by
    an older tool (``REQUIRED_TSV_COLUMNS``)."""
    tsv = Path(tsv)
    if not tsv.is_file():
        return {}
    out: dict[str, dict] = {}
    with tsv.open(encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(rd, None)
        if not header:
            return {}
        missing = [c for c in REQUIRED_TSV_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{tsv.name} was written by an older owlapi-metrics (no "
                             f"column {missing[0]}): re-measure with the current tool")
        for cells in rd:
            if len(cells) != len(header):
                continue                      # a line cut short by a dying JVM
            row = dict(zip(header, cells))
            _add_row(out, row)
    return out


def _add_row(rows: dict[str, dict], row: dict) -> None:
    """Add ``row`` to ``rows`` (by path): it wins, the earlier rows become history."""
    path = row["path"]
    prev = rows.get(path)
    history = []
    if prev is not None:
        history = prev.get("_history", []) + [
            {k: v for k, v in prev.items() if k not in ("_history", "attempts")}]
    row = {k: v for k, v in row.items() if k not in ("_history", "attempts")}
    row["_history"] = history
    row["attempts"] = "|".join([h.get("status", "") for h in history] + [row.get("status", "")])
    rows[path] = row


def merge_metrics(*sources: dict[str, dict]) -> dict[str, dict]:
    """Union of measurements by path; for a path in several, the later source
    wins and every earlier row is kept as history."""
    out: dict[str, dict] = {}
    for rows in sources:
        for r in rows.values():
            for h in r.get("_history", []):
                _add_row(out, h)
            _add_row(out, r)
    return out


def write_metrics(tsv: Path, rows: dict[str, dict]) -> None:
    """Write measurements (as read by read_metrics) as the tool's TSV, each
    path's earlier attempts first, so that reading it back gives the same."""
    with Path(tsv).open("w", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(TSV_COLUMNS) + "\n")
        for r in rows.values():
            for h in r.get("_history", []) + [r]:
                fh.write("\t".join(str(h.get(c, "")) for c in TSV_COLUMNS) + "\n")


def _append_row(tsv: Path, path: str, status: str, error: str,
                extra: dict | None = None) -> None:
    new = not tsv.is_file() or tsv.stat().st_size == 0
    with tsv.open("a", encoding="utf-8", newline="") as fh:
        if new:
            fh.write("\t".join(TSV_COLUMNS) + "\n")
        row = dict.fromkeys(TSV_COLUMNS, "")
        row.update({k: str(v) for k, v in (extra or {}).items() if k in row})
        row.update(path=path, status=status,
                   error=" ".join(error.split())[:300])
        fh.write("\t".join(row[c] for c in TSV_COLUMNS) + "\n")


def _size(path: str, base: Path | None) -> str:
    try:
        return str((Path(base) / path if base is not None else Path(path)).stat().st_size)
    except OSError:
        return ""


def run_owlapi(paths: list[str], out: Path, cmd: list[str], timeout_s: int = 300,
               max_mb: float = 0.0, progress=None, base: Path | None = None,
               settings: dict | None = None, extra_args: list[str] | None = None,
               done=None) -> None:
    """Measure every path with the tool, restarting it after a timeout, an
    out-of-memory exit or a crash, until every path has a row in ``out``.

    Paths that already have a row (an earlier run) are not measured again;
    ``done(row)`` can narrow that (the retry pass: only rows loaded without
    annotations count). With ``base``, the paths are relative to it (the tool's
    --base) and are recorded as given. A path during which the JVM died
    without writing a row gets status ``crashed`` with its size and the run's
    ``settings`` (xmx, timeout_s, annotations_loaded), and the error's tail
    with the corpus location removed. ``extra_args`` go to the tool
    (``--no-annotations``)."""
    out = Path(out)
    done = done or (lambda row: True)
    todo = list(dict.fromkeys(paths))
    lst = out.with_name(out.stem + "_todo.txt")
    # A path this call recorded as crashed is settled for this pass, whatever
    # ``done`` accepts: otherwise a pass whose ``done`` rejects the crashed row
    # (a JVM reporting another heap than the one asked for) retries it forever.
    settled: set[str] = set()

    def measured():
        rows = read_metrics(out)
        return {p for p in todo if p in settled or (p in rows and done(rows[p]))}

    while True:
        remaining = [p for p in todo if p not in measured()]
        if not remaining:
            break
        lst.write_text("\n".join(remaining) + "\n", encoding="utf-8")
        if progress:
            progress(f"  owlapi-metrics: {len(remaining)} files to measure")
        try:
            proc = subprocess.run(
                cmd + ["--list", str(lst), "--out", str(out), "--timeout-s", str(timeout_s),
                       "--max-mb", str(max_mb)]
                + (["--base", str(base)] if base is not None else [])
                + list(extra_args or []),
                capture_output=True, text=True,
                timeout=(timeout_s + 60) * len(remaining) + 120)
            rc, err = proc.returncode, (proc.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            rc, err = -1, "the tool did not finish in time"
        now = measured()
        still = [p for p in remaining if p not in now]
        if not still:
            break
        if rc == 0:
            raise RuntimeError(f"owlapi-metrics exited 0 without measuring {still[0]}")
        if rc in (EXIT_TIMEOUT, EXIT_OOM) and len(still) < len(remaining):
            continue                          # the tool wrote the culprit's row
        if base is not None:
            err = err.replace(str(Path(base).resolve()), "").replace(str(base), "")
        _append_row(out, still[0], "crashed", f"exit status {rc}: {err}",
                    {**(settings or {}), "size_bytes": _size(still[0], base)})
        settled.add(still[0])
    if lst.exists():
        lst.unlink()


def measure_files(files: list[dict], out: Path, cmd: list[str], timeout_s: int = 300,
                  max_mb: float = 0.0, base: Path | None = None,
                  settings: dict | None = None, one_host_per_jvm: bool = False,
                  retry_without_annotations: bool = False, progress=None,
                  retry_cmd: list[str] | None = None, retry_xmx: str | None = None) -> None:
    """Measure the representatives (``measured_as``) of ``files`` (owlapi_files rows).

    Default: one batch, with the tool restarted after each failure.
    ``one_host_per_jvm`` (the DOS-DP mode): the pattern files in one batch,
    then every host file in a JVM of its own, smallest file first, so that a
    giant never shares a heap and the most hosts are measured if a run is cut.
    ``retry_cmd`` / ``retry_xmx`` (the heap retry): afterwards, every file whose
    status is oom, timeout or crashed is measured once more, as loaded, in a JVM
    of its own started with ``retry_cmd`` (the tool with the larger heap
    ``retry_xmx``). Its new row records that heap (xmx) and its first row stays.
    ``retry_without_annotations``: then every file whose status is (still) oom,
    timeout or crashed is measured once more in a JVM of its own without its
    annotation axioms (tool --no-annotations), with the heap retry's command
    when one was given. Its new row says annotations_loaded=false.
    Every retried file keeps all its rows in the TSV, so that ``attempts``
    reads e.g. "oom|ok" or "oom|oom|ok". skipped_size (never attempted under a
    declared --max-mb) is never retried or relabelled."""
    role: dict[str, str] = {}
    for f in files:
        if f["role"] == "host" or f["measured_as"] not in role:
            role[f["measured_as"]] = f["role"]
    reps = sorted(role)
    kw = dict(timeout_s=timeout_s, max_mb=max_mb, progress=progress, base=base)
    run_settings = {**(settings or {}), "annotations_loaded": "true"}
    if not one_host_per_jvm:
        run_owlapi(reps, out, cmd, settings=run_settings, **kw)
    else:
        patterns = [r for r in reps if role[r] != "host"]
        if patterns:
            run_owlapi(patterns, out, cmd, settings=run_settings, **kw)
        hosts = sorted((r for r in reps if role[r] == "host"),
                       key=lambda r: (int(_size(r, base) or 0), r))
        for h in hosts:
            run_owlapi([h], out, cmd, settings=run_settings, **kw)

    def failed_now() -> list[str]:
        rows = read_metrics(out)
        failed = [r for r in reps if r in rows and rows[r]["status"] in RETRY_STATUSES]
        return sorted(failed, key=lambda r: (int(_size(r, base) or 0), r))

    last_cmd, last_settings = cmd, dict(settings or {})
    if retry_cmd is not None:
        last_cmd = retry_cmd
        last_settings = {**last_settings, "xmx": retry_xmx or ""}
        for r in failed_now():
            run_owlapi([r], out, retry_cmd,
                       settings={**last_settings, "annotations_loaded": "true"},
                       done=lambda row: row.get("xmx") == (retry_xmx or ""), **kw)
    if retry_without_annotations:
        for r in failed_now():
            run_owlapi([r], out, last_cmd,
                       settings={**last_settings, "annotations_loaded": "false"},
                       extra_args=["--no-annotations"],
                       done=lambda row: row.get("annotations_loaded") == "false", **kw)


def owlapi_files(pairs: list[dict], per_onto: list[dict],
                 sample: int = 0, seed: int = 42) -> list[dict]:
    """Hosts (all, or a seeded sample of ``sample`` hosts per dataset) and the
    pattern files of their reused pairs, with content hashes and paths relative
    to the corpus (as in pairs.csv). Files with the same hash are measured once,
    as the first such file (``measured_as``)."""
    by_ds: dict[str, list[str]] = defaultdict(list)
    for o in per_onto:
        by_ds[o["dataset"]].append(o["ontology"])
    chosen: set[tuple[str, str]] = set()
    for ds, ids in sorted(by_ds.items()):
        ids = sorted(ids)
        if sample and sample < len(ids):
            ids = random.Random(f"{seed}:{ds}").sample(ids, sample)
        chosen.update((ds, i) for i in ids)
    files = []
    for o in per_onto:
        if (o["dataset"], o["ontology"]) in chosen:
            files.append({"role": "host", "dataset": o["dataset"], "ontology": o["ontology"],
                          "pattern": "", "path": o["main_file"],
                          "sha256": o["main_sha256"]})
    for p in pairs:
        if int(p["n_reused"]) > 0 and (p["dataset"], p["ontology"]) in chosen:
            files.append({"role": "pattern", "dataset": p["dataset"],
                          "ontology": p["ontology"], "pattern": p["pattern"],
                          "path": p["pattern_file"],
                          "sha256": p["pattern_sha256"]})
    first: dict[str, str] = {}
    for f in files:
        first.setdefault(f["sha256"], f["path"])
    for f in files:
        f["measured_as"] = first[f["sha256"]]
    return files


FILE_COLUMNS = ["role", "dataset", "ontology", "pattern", "path", "sha256", "measured_as"]


def metrics_by_sha(files: list[dict], rows: dict[str, dict]) -> dict[str, dict]:
    return {f["sha256"]: rows[f["measured_as"]] for f in files if f["measured_as"] in rows}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("RQ3 (OWL API, pipeline/owlapi-metrics)")
    g.add_argument("--owlapi-jar", type=Path, default=None,
                   help="the built tool (target/owlapi-metrics-1.1.0-all.jar); "
                        "without it RQ3 is not computed. Not with --rows-from: "
                        "measure in the runs that produce the rows, then merge them")
    g.add_argument("--java", default="java", help="Java 11+ executable")
    g.add_argument("--owlapi-xmx", default="3g",
                   help="heap cap of each JVM (GitHub, noOBO: 3g; DOS-DP: 16g)")
    g.add_argument("--owlapi-timeout", type=int, default=300,
                   help="seconds per file before it is recorded as timeout "
                        "(GitHub, noOBO: 300; DOS-DP: 3600)")
    g.add_argument("--owlapi-max-mb", type=float, default=0.0,
                   help="do not attempt files larger than this; they are recorded as "
                        "skipped_size, with the limit (0 = no limit, the default)")
    g.add_argument("--owlapi-one-host-per-jvm", action="store_true",
                   help="the DOS-DP mode: the pattern files in one JVM, then every "
                        "host file in a JVM of its own, smallest first")
    g.add_argument("--owlapi-retry-xmx", default=None, metavar="XMX",
                   help="measure each file whose status is oom, timeout or crashed "
                        "once more, as loaded, in a JVM of its own with this larger "
                        "heap (e.g. 64g); the new row records it and the first one is "
                        "kept (attempts 'oom|ok'). Before the retry without annotations")
    g.add_argument("--owlapi-retry-without-annotations", action="store_true",
                   help="measure each file whose status is (still) oom, timeout or "
                        "crashed once more without its annotation axioms; the new row "
                        "says annotations_loaded=false and the first one is kept")
    g.add_argument("--owlapi-sample", type=int, default=0,
                   help="measure only this many hosts per dataset (seeded sample) "
                        "and the patterns they reuse; 0 = all")
    g.add_argument("--owlapi-seed", type=int, default=42)


def tool_command(args, xmx: str | None = None) -> list[str]:
    """How the tool is started: ``java -Xmx<--owlapi-xmx> -jar <--owlapi-jar>``,
    or with the heap ``xmx`` (the heap retry's, --owlapi-retry-xmx)."""
    return [args.java, f"-Xmx{xmx or args.owlapi_xmx}", "-jar", str(args.owlapi_jar)]


_HEAP_UNITS = {"": 1 / 2 ** 20, "k": 1 / 2 ** 10, "m": 1, "g": 2 ** 10, "t": 2 ** 20}


def heap_mib(value: str) -> float | None:
    """A JVM heap size as -Xmx takes it ("16g", "512m", "1048576k", bytes) in
    MiB; None when it is not one."""
    v = str(value).strip().lower()
    unit = v[-1:] if v[-1:] in ("k", "m", "g", "t") else ""
    digits = v[:-1] if unit else v
    if not digits.isdigit():
        return None
    return int(digits) * _HEAP_UNITS[unit]


def check_arguments(ap: argparse.ArgumentParser, args) -> None:
    """Refuse a heap retry that cannot help: without the jar, or not larger."""
    if args.owlapi_retry_xmx is None:
        return
    if args.owlapi_jar is None:
        ap.error("--owlapi-retry-xmx retries measurements of this run: it needs "
                 "--owlapi-jar")
    hi, lo = heap_mib(args.owlapi_retry_xmx), heap_mib(args.owlapi_xmx)
    if hi is None or lo is None or hi <= lo:
        ap.error(f"--owlapi-retry-xmx {args.owlapi_retry_xmx} must be a heap size "
                 f"(e.g. 64g) larger than --owlapi-xmx {args.owlapi_xmx}")


# The run settings recorded in summary.json (meta.owlapi): with --rows-from,
# once per source run (meta.owlapi.sources), sources of sources flattened.
RUN_SETTINGS = ("jar", "tool_version", "owlapi_version", "xmx", "timeout_s", "max_mb",
                "sample", "seed", "one_host_per_jvm", "retry_xmx",
                "retry_without_annotations")


def _source_meta(d: Path) -> dict:
    s = Path(d) / "summary.json"
    if not s.is_file():
        return {}
    import json
    return json.loads(s.read_text(encoding="utf-8")).get("meta", {})


def source_settings(dirs: list[Path], section: str | None, keys: tuple[str, ...]
                    ) -> list[dict]:
    """The settings of every run behind ``dirs`` (earlier output directories),
    read from their summary.json: ``meta[section]`` (``meta`` itself when
    ``section`` is None), one dict per run with ``keys`` (None when unknown).
    A directory that is itself a merge contributes the runs it was merged
    from, labelled "<directory>/<source>". Labels are directory names only."""
    out = []
    for d in dirs:
        meta = _source_meta(d)
        m = meta if section is None else (meta.get(section) or {})
        if m.get("sources"):
            out += [{**x, "source": f"{Path(d).name}/{x['source']}"} for x in m["sources"]]
        else:
            out.append({"source": Path(d).name, **{k: m.get(k) for k in keys}})
    return out


def run_from_args(args, pairs: list[dict], per_onto: list[dict],
                  skipped: list[dict] = ()) -> dict | None:
    """RQ3 tables for run_rq_stats, or None when RQ3 is not requested.
    ``skipped``: the rows the analysis could not read (``rq3_tables``).

    With --owlapi-jar: measures the files of ``owlapi_files`` with the tool
    (``measure_files``) and records the run's settings in the meta (the jar by
    file name only). With --rows-from: the union of the earlier measurements
    (``merge_metrics``) and each source run's settings (``source_settings``)."""
    from .rq_stats import read_csv, write_csv
    if args.rows_from:
        files, parts = [], []
        for d in args.rows_from:
            files += read_csv(Path(d) / "owlapi_files.csv")
            parts.append(read_metrics(Path(d) / "owlapi_metrics.tsv"))
        if not files:
            return None
        rows = merge_metrics(*parts)
        write_csv(args.out / "owlapi_files.csv", files, FILE_COLUMNS)
        write_metrics(args.out / "owlapi_metrics.tsv", rows)
        meta: dict = {"sources": source_settings(args.rows_from, "owlapi", RUN_SETTINGS)}
    elif args.owlapi_jar is None:
        return None
    else:
        files = owlapi_files(pairs, per_onto, args.owlapi_sample, args.owlapi_seed)
        write_csv(args.out / "owlapi_files.csv", files, FILE_COLUMNS)
        tsv = args.out / "owlapi_metrics.tsv"
        measure_files(files, tsv, tool_command(args), timeout_s=args.owlapi_timeout,
                      max_mb=args.owlapi_max_mb, base=Path(args.corpus).resolve(),
                      settings={"xmx": args.owlapi_xmx,
                                "timeout_s": str(args.owlapi_timeout)},
                      one_host_per_jvm=args.owlapi_one_host_per_jvm,
                      retry_without_annotations=args.owlapi_retry_without_annotations,
                      retry_cmd=(tool_command(args, args.owlapi_retry_xmx)
                                 if args.owlapi_retry_xmx else None),
                      retry_xmx=args.owlapi_retry_xmx, progress=print)
        rows = read_metrics(tsv)
        meta = {"jar": Path(args.owlapi_jar).name, "xmx": args.owlapi_xmx,
                "timeout_s": args.owlapi_timeout, "max_mb": args.owlapi_max_mb,
                "sample": args.owlapi_sample, "seed": args.owlapi_seed,
                "one_host_per_jvm": bool(args.owlapi_one_host_per_jvm),
                "retry_xmx": args.owlapi_retry_xmx,
                "retry_without_annotations": bool(args.owlapi_retry_without_annotations)}
    measured = metrics_by_sha(files, rows)
    meta.update({
        "n_files": len(files), "n_distinct_files": len({f["sha256"] for f in files}),
        "status_counts": dict(Counter(m["status"] for m in measured.values())),
        "owlapi_version": next((m["owlapi_version"] for m in measured.values()
                                if m.get("owlapi_version")), ""),
        "tool_version": next((m["tool_version"] for m in measured.values()
                              if m.get("tool_version")), ""),
    })
    return {"tables": rq3_tables(pairs, per_onto, measured, skipped), "meta": meta}

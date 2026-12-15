"""recobench._shared_utils: the label ground truth is the same in every process.

_structurally_coherent, the vendored copy of PatternMiner's guard that
odpqual.gtmodes.structurally_coherent adapts, keeps the largest connected
component of the label-matched host entities. It met the components in the
iteration order of a set of str, an order that follows PYTHONHASHSEED, which
Python draws afresh for every process: of two equally large components, the
one kept changed from run to run (10 of the 71 approved label pairs of v2.0.0
tie). It now meets them in sorted IRI order, as gtmodes does, so the tie goes
to the component that holds the smallest IRI, and the two copies agree.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

UC = Path(__file__).resolve().parents[1]             # use-cases/odp-recommendation
PIPELINE = UC.parents[1] / "pipeline"

# two components of two entities each: Agent-Place and Event-Role; in IRI
# order Agent < Event < Place < Role, so the smallest IRI and the largest are
# in different components
IRIS = ["http://ex.org/o#Agent", "http://ex.org/o#Place",
        "http://ex.org/o#Event", "http://ex.org/o#Role"]

CHILD = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from rdflib import Graph, URIRef
from odpqual.gtmodes import structurally_coherent
from recobench._shared_utils import _structurally_coherent
a, b, c, d = (URIRef(i) for i in json.loads(sys.argv[3]))
g = Graph()
g.add((a, URIRef("http://ex.org/o#rel"), b))
g.add((c, URIRef("http://ex.org/o#rel"), d))
iris = {str(a), str(b), str(c), str(d)}
print(json.dumps([sorted(_structurally_coherent(g, iris)), sorted(structurally_coherent(g, iris))]))
"""


def test_a_tie_between_components_goes_to_the_smallest_iri_under_any_hash_seed():
    # Not -I or -E: either would make the child ignore PYTHONHASHSEED. Over
    # seeds 0-7, iterating the set gives either component.
    seeds = range(8)
    procs = [subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(UC), str(PIPELINE),
                               json.dumps(IRIS)],
                              env={**os.environ, "PYTHONHASHSEED": str(s)},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for s in seeds]
    results = {}
    for s, p in zip(seeds, procs):
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        results[s] = tuple(tuple(r) for r in json.loads(out))

    agent_place = ("http://ex.org/o#Agent", "http://ex.org/o#Place")
    assert set(results.values()) == {(agent_place, agent_place)}, results

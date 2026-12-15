"""odpqual.gtmodes: the label mode's ground truth is the same in every process.

structurally_coherent keeps the largest connected component of the
label-matched host entities. When two components share the largest size, the
one met first wins, and it met them in the iteration order of a set of str:
an order that depends on PYTHONHASHSEED, which Python draws afresh for every
process and every multiprocessing worker. The iri+label track could then
change from run to run. A tie now goes to the component that holds the
smallest IRI. The smallest IRI (Agent) and the largest (Role) are in
different components, so a tie given to the largest IRI fails the test too.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]

# two components of two entities each: Agent-Place and Event-Role; in IRI
# order Agent < Event < Place < Role
IRIS = ["http://ex.org/o#Agent", "http://ex.org/o#Place",
        "http://ex.org/o#Event", "http://ex.org/o#Role"]

CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
from rdflib import Graph, URIRef
from odpqual.gtmodes import structurally_coherent
a, b, c, d = (URIRef(i) for i in json.loads(sys.argv[2]))
g = Graph()
g.add((a, URIRef("http://ex.org/o#rel"), b))
g.add((c, URIRef("http://ex.org/o#rel"), d))
print(json.dumps(sorted(structurally_coherent(g, {str(a), str(b), str(c), str(d)}))))
"""


def test_a_tie_between_components_goes_to_the_smallest_iri_under_any_hash_seed():
    # Not -I or -E: either would make the child ignore PYTHONHASHSEED. Over
    # seeds 0-7, iterating the set gives either component.
    seeds = range(8)
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(PIPELINE), json.dumps(IRIS)],
                              env={**os.environ, "PYTHONHASHSEED": str(s)},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for s in seeds]
    results = {}
    for s, p in zip(seeds, procs):
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        results[s] = tuple(json.loads(out))

    assert set(results.values()) == {("http://ex.org/o#Agent", "http://ex.org/o#Place")}, results

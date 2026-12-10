"""The environment every UC1 run is pinned to, and the re-exec that enforces it.

``PYTHONHASHSEED`` must be fixed before the interpreter starts and the thread
counts before numpy / scikit-learn load, so a runner that finds anything else
re-runs itself in a child process with the pinned values instead of trusting
the caller.  Import this module before anything heavy.

* ``PYTHONHASHSEED=0``: the embedders no longer depend on it (they get a
  canonical triple order, see ``canonical.py``), but Asprino et al.'s community
  detection and the Lawrynowicz forest still iterate rdflib stores.
* ``OMP/MKL/OPENBLAS_NUM_THREADS=1``: identical K-Means results either way,
  but several processes with default OpenMP pools oversubscribe the CPU
  (K-Means took 31 s instead of 3.5 s on a 58-entity ontology).

The check is on the *effective* hash seed: ``python -I`` (recommended for runs
over downloaded files) implies ``-E``, which makes the interpreter ignore
``PYTHONHASHSEED`` even when it is set.  The child therefore keeps the safe
parts of isolated mode (``-s``: no user site-packages, ``-P``: no script or
working directory on ``sys.path``) but honours the pinned environment.
"""

from __future__ import annotations

import os
import subprocess
import sys

PINNED = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
          "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
_GUARD = "UC1_PINNED_REEXEC"


def is_pinned() -> bool:
    return (all(os.environ.get(k) == v for k, v in PINNED.items())
            and sys.flags.hash_randomization == 0
            and not sys.flags.ignore_environment)


def reexec_if_unpinned() -> int | None:
    """Exit code of a pinned child run of this script, or None if already pinned."""
    if is_pinned():
        return None
    if os.environ.get(_GUARD):
        raise RuntimeError("re-executed with a pinned environment but the "
                           "interpreter still does not honour it")
    flags = []
    if sys.flags.no_user_site:
        flags.append("-s")
    if getattr(sys.flags, "safe_path", False):
        flags.append("-P")
    env = dict(os.environ, **PINNED, **{_GUARD: "1"})
    return subprocess.call([sys.executable, *flags, *sys.argv], env=env)


def pinned_env() -> dict[str, str | None]:
    return {k: os.environ.get(k) for k in PINNED}


def interpreter_flags() -> dict:
    return {"hash_randomization": sys.flags.hash_randomization,
            "isolated_flags": bool(sys.flags.no_user_site
                                   and getattr(sys.flags, "safe_path", False))}

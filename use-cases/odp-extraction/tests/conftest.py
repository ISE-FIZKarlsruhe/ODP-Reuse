"""Test configuration for the UC1 (automatic ODP extraction) use case.

The use case imports its own package (``extractbench``), the shared pipeline
(``odpqual``, ``build_release``, ``hash_corpus``) and its tools as top-level
modules, exactly as the runners do.
"""
import sys
from pathlib import Path

USECASE = Path(__file__).resolve().parents[1]
REPO = USECASE.parent.parent
for p in (USECASE, USECASE / "tools", REPO / "pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def dir_link(link: Path, target: Path) -> Path:
    """Make ``link`` a directory link to ``target``: a symlink, or on Windows
    without that privilege a junction.  Skips the test if neither works.

    Windows corpora are reached through short links (``C:/tmp/...``) because
    the tools skip paths longer than 260 characters; a runner that resolves
    the link walks the long path again."""
    import os

    import pytest
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        except Exception:  # noqa: BLE001
            pytest.skip("cannot create a directory link here")
    return link

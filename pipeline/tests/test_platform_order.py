"""The same files give the same tables on every OS.

pathlib compares Windows paths without regard to case and POSIX paths with it,
and a folder lists its entries in whatever order its file system keeps (name
order on NTFS, hash order on ext4). The v2.0.0 tables were built on Windows; the
server rebuild and the quarterly workflows run on Linux. Every order the gate
takes from a folder is therefore Windows' pathlib order -- names compared
case-insensitively, ties broken by the name -- on every OS
(odpqual.gate.name_order).

The tests below see a folder as POSIX does, in memory (posix_tree), so that they
fail on Windows too when an order depends on the OS.
"""
from pathlib import PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import build_manifest
import build_provenance
import rebuild_release as rr
from odpqual import gate


def posix_tree(files: dict[str, int]) -> PurePosixPath:
    """The root of an in-memory folder tree whose paths compare as POSIX's do,
    case-sensitively, whatever OS runs the test. ``files`` maps each file's path
    ("o/patterns/a.owl") to its size, in the order a listing returns them; a
    folder is listed where its first file is."""
    folders = {"/".join(f.split("/")[:i]) for f in files for i in range(1, f.count("/") + 1)}

    class Node(PurePosixPath):
        def _key(self) -> str:
            return "/".join(self.parts[1:])

        def is_dir(self) -> bool:
            return self._key() in folders or self._key() == ""

        def is_file(self) -> bool:
            return self._key() in files

        def stat(self):
            return SimpleNamespace(st_size=files[self._key()])

        def iterdir(self):
            prefix = self._key() + "/" if self._key() else ""
            children: list[str] = []
            for f in files:
                if f.startswith(prefix):
                    child = f[len(prefix):].split("/", 1)[0]
                    if child not in children:
                        children.append(child)
            return (self / c for c in children)

    return Node("/")


NAMES = ["B.owl", "a.owl", "C.owl", "_x.owl", "Ab.owl", "A_b.owl"]


def windows_order(names: list[str]) -> list[str]:
    """How Windows' pathlib sorts these names in one folder."""
    return [p.name for p in sorted(PureWindowsPath("C:/o/patterns") / n for n in names)]


# ------------------------------------------------------------- the order

def test_name_order_is_windows_pathlib_order_for_posix_and_windows_paths():
    want = windows_order(NAMES)
    assert want == ["_x.owl", "a.owl", "A_b.owl", "Ab.owl", "B.owl", "C.owl"]
    for folder in (PurePosixPath("/o/patterns"), PureWindowsPath("C:/o/patterns")):
        assert [p.name for p in sorted((folder / n for n in NAMES), key=gate.name_order)] == want


def test_names_equal_but_for_case_are_ordered_by_name():
    # only POSIX can hold both in one folder
    paths = [PurePosixPath("/o") / n for n in ("a.owl", "A.owl")]
    assert [p.name for p in sorted(paths, key=gate.name_order)] == ["A.owl", "a.owl"]


# ------------------------------------------------------ the gate's folders

def test_pattern_files_come_in_windows_order_on_posix():
    tree = posix_tree({**{f"o/patterns/{n}": 1 for n in ("B.owl", "a.owl", "C.owl", "notes.txt")},
                       "o/o.owl": 1})
    assert [p.name for p in gate.pattern_files(tree / "o")] == ["a.owl", "B.owl", "C.owl"]


def test_pattern_files_on_disk_come_in_name_order(tmp_path):
    (tmp_path / "patterns").mkdir()
    for n in ("B.owl", "a.owl", "C.owl"):
        (tmp_path / "patterns" / n).write_text("x", encoding="utf-8")
    assert [p.name for p in gate.pattern_files(tmp_path)] == ["a.owl", "B.owl", "C.owl"]


def test_a_size_tie_between_main_file_candidates_goes_to_the_first_in_name_order():
    # no file is named after the folder, so the largest is the main file; two
    # are equally large, and the listing gives b.owl first
    tree = posix_tree({"o/b.owl": 5, "o/a.ttl": 5, "o/c.owl": 3})
    assert gate.main_ontology_file(tree / "o").name == "a.ttl"


def test_files_named_after_the_folder_are_told_apart_by_suffix_then_name():
    tree = posix_tree({"o/o.ttl": 1, "o/o.owl": 1, "o/o.OWL": 1})
    assert gate.main_ontology_file(tree / "o").name == "o.OWL"


# ------------------------------------------------------ the corpus folders

CORPUS = {"github/B_x/B_x.owl": 1, "github/a_y/a_y.owl": 1,
          "noOBO/Zeta/Zeta.owl": 1, "noOBO/alpha/alpha.owl": 1}


def test_build_manifest_lists_the_ontologies_in_windows_order_on_posix():
    # MANIFEST.csv rows come in this order (up to v1.2.0 it was built on Windows)
    tree = posix_tree(CORPUS)
    assert [p.name for p in build_manifest.ontology_dirs(tree / "github")] == ["a_y", "B_x"]
    assert [p.name for p in build_manifest.ontology_dirs(tree / "noOBO")] == ["alpha", "Zeta"]


def test_rebuild_release_lists_the_corpus_in_windows_order_on_posix():
    assert list(rr.corpus_dirs(posix_tree(CORPUS))) == [
        ("github", "a_y"), ("github", "B_x"), ("noOBO", "alpha"), ("noOBO", "Zeta")]


def test_provenance_reads_the_first_file_in_windows_order_on_posix():
    # no file is named after the folder: the first one is read
    tree = posix_tree({"o/B.owl": 1, "o/a.owl": 1})
    assert build_provenance.main_file(tree / "o", "o").name == "a.owl"

"""Path-free run metadata, and the machine-path check on ground-truth IRIs.

The UC1 metadata files (``gt_meta.json``, ``run_meta.json``,
``score_meta.json``, ``lawrynowicz_mining_stats.json``) are committed with the
score tables or archived with the raw outputs on the GitHub release (review
item C-4).  So they name an input by **file name and SHA-256**, never by where
it lay on the machine that ran the tool, and they say which code produced
them: the commit, whether the code differed from that commit (``dirty``), and
a digest of the code files actually used, which pins the code even when it
was dirty.

``absolute_paths_in`` finds any string that holds an absolute local path, so a
test (and ``pack_uc1.py``) can refuse metadata that would publish one -- a path
under ``C:\\Users\\<name>`` publishes a user name.

``machine_path_iris`` is the same guard for the ground truth itself.  A
relative IRI (``rdf:about="#X"`` without ``xml:base``) is resolved against the
location the parser was given; if that is the file's absolute path, the
"entity" is ``file:///C:/.../corpus/github/<id>/<id>.owl#X`` and the frozen
ground truth would carry the machine path (review C-7 item 4: 78 such IRIs in
7 v1.4.0 hosts).  ``make_gt.py`` refuses those IRIs.  An IRI resolved against
a fixed, machine-independent base passes, whatever its scheme.
"""

from __future__ import annotations

import hashlib
import ntpath
import os
import posixpath
import re
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import unquote

# Code whose state decides a UC1 number: the use case's own code and the
# pipeline modules it imports (entity definition, gate, hash, datasets).
CODE_PATHS = ("use-cases/odp-extraction/tools",
              "use-cases/odp-extraction/extractbench",
              "use-cases/odp-extraction/third_party",
              "pipeline/odpqual", "pipeline/build_release.py",
              "pipeline/hash_corpus.py", "pipeline/build_manifest.py")

_TOP = r"(?:home|users|root|tmp|mnt|var|opt|srv|media|private|runner|workspace|[a-z])"
# An absolute local path inside a metadata string: a drive letter, a UNC share,
# any file: URI, or a POSIX path under a machine-specific top directory.
_ABS = re.compile(r"(?i)(?:^|[\s\"'=(,;])(?:[a-z]:[\\/]|\\\\[^\\\s]|file:/|/"
                  + _TOP + r"/)")
# A file: IRI whose path starts like a local absolute path.
_FILE_LOCAL = re.compile(r"(?i)^file:(?://[^/]*)?/+(?:[a-z](?::|%3a|\|)|"
                         + _TOP + r"/)")
# A Windows path: a drive, a UNC share, or rooted on the current drive.
_WINDOWS = re.compile(r"(?i)^(?:[a-z]:[\\/]|\\)")


# ------------------------------------------------------------------ files
def sha256_file(path) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_ref(path) -> dict:
    """``{"name": <file name>, "sha256": <content hash or "">}``."""
    return {"name": Path(path).name, "sha256": sha256_file(path)}


def _flavour(p: str):
    """The path module of an absolute path, by its form and not by the OS this
    runs on: ntpath for a Windows path, posixpath for a POSIX one; None for
    anything else."""
    if _WINDOWS.match(p):
        return ntpath
    if p.startswith("/"):
        return posixpath
    return None


def _norm(p: str):
    """``(path module, p made absolute)``: a path in the other OS's form is
    only normalised, never read as a name in the working folder; anything else
    is made absolute by os.path."""
    mod = _flavour(p)
    if mod is None or mod is os.path:
        return os.path, os.path.abspath(p)
    return mod, mod.normpath(p)


def rel_to(path, base) -> str | None:
    """``path`` as a POSIX path relative to ``base``, or None if outside it.
    A Windows path is never inside a POSIX folder, nor the other way round,
    on any OS."""
    (mod, a), (bmod, b) = _norm(str(path)), _norm(str(base))
    if mod is not bmod:
        return None
    na, nb = mod.normcase(a), mod.normcase(b)
    if na == nb:
        return "."
    if not na.startswith(nb.rstrip("\\/") + mod.sep):
        return None
    pure = PureWindowsPath if mod is ntpath else PurePosixPath
    return pure(mod.relpath(a, b)).as_posix()


def sanitize_argv(argv, repo) -> list[str]:
    """argv with every absolute path made repository-relative, or cut to
    ``.../<name>`` when it lies outside the repository. A Windows drive or UNC
    path and a POSIX path are read by their form on every OS, so metadata
    written on either names no machine path. A token that only holds a path
    (``file:///...``, ``--opt=/...``) is cut to ``.../<name>``."""
    out = []
    for tok in argv:
        s = str(tok)
        mod = _flavour(s)
        if mod is not None or _ABS.search(s):
            rel = rel_to(s, repo) if mod is not None else None
            if rel is None:
                if mod is None:
                    name = re.split(r"[\\/]", s.rstrip("\\/"))[-1]
                else:
                    name = mod.basename(s.rstrip("\\/" if mod is ntpath else "/"))
                rel = f".../{name or '<path>'}"
            out.append(rel)
        else:
            out.append(s)
    return out


def absolute_paths_in(obj) -> list[str]:
    """Every string in a JSON-like object (keys and values) holding an
    absolute local path."""
    found: list[str] = []

    def walk(x):
        if isinstance(x, str):
            if _ABS.search(x):
                found.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v)
    walk(obj)
    return found


# ------------------------------------------------------------------ code
def git_state(repo, paths=CODE_PATHS) -> dict:
    """The commit, and whether the code paths differ from it (modified or
    untracked files).  ``dirty`` is None outside a git working tree."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args],
                              capture_output=True, text=True, timeout=60)
    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            raise RuntimeError(head.stderr)
        status = git("status", "--porcelain", "--", *paths)
        if status.returncode != 0:
            raise RuntimeError(status.stderr)
    except Exception:  # noqa: BLE001 -- no git, or not a repository
        return {"commit": "", "dirty": None, "n_dirty_paths": 0,
                "dirty_paths": []}
    lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    dirty = sorted(ln[3:].strip().strip('"') for ln in lines)
    return {"commit": head.stdout.strip(), "dirty": bool(lines),
            "n_dirty_paths": len(dirty), "dirty_paths": dirty[:50]}


def code_digest(files, base) -> dict:
    """SHA-256 over (relative path, content hash) of each file, order-free.

    A file is hashed with CRLF read as LF, the form git stores, so that a
    Windows checkout (core.autocrlf) and an LF checkout of one commit give
    the same digest."""
    rows = []
    for f in files:
        rel = rel_to(f, base) or Path(f).name
        text = Path(f).read_bytes().replace(b"\r\n", b"\n")
        rows.append(f"{rel}\t{hashlib.sha256(text).hexdigest()}")
    rows.sort()
    h = hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()
    return {"sha256": h, "n_files": len(rows)}


def uc1_code_files(repo, tool: str) -> list[Path]:
    """The files a UC1 tool's output depends on: the tool, ``extractbench``,
    the vendored third-party code, and the pipeline modules it imports."""
    repo = Path(repo)
    uc = repo / "use-cases" / "odp-extraction"
    files = [uc / "tools" / tool]
    for sub in ("extractbench", "third_party"):
        files += [p for p in (uc / sub).rglob("*.py")
                  if "__pycache__" not in p.parts]
    files += sorted((repo / "pipeline" / "odpqual").glob("*.py"))
    files += sorted((repo / "pipeline" / "odpqual").glob("*.csv"))
    files += [repo / "pipeline" / f for f in
              ("build_release.py", "hash_corpus.py", "build_manifest.py")]
    return sorted({p for p in files if p.is_file()})


def code_state(repo, tool: str) -> dict:
    """What a metadata file records about the code: commit, dirty flag and a
    digest of the files the tool depends on."""
    return {**git_state(repo),
            "code_sha256": code_digest(uc1_code_files(repo, tool), repo)}


# ------------------------------------------------------------------ IRIs
def _root_forms(roots) -> list[str]:
    forms = set()
    for r in roots or ():
        r = str(r)
        for v in (r, os.path.abspath(r), os.path.realpath(r)):
            v = v.replace("\\", "/").rstrip("/").lower()
            if len(v) > 3:                 # never "c:" or "/"
                forms.add(v)
    return sorted(forms, key=len, reverse=True)


def machine_path_iris(iris, roots=()) -> list[str]:
    """The ``file:`` IRIs that carry a machine path: one that contains a given
    corpus root, or starts like a local absolute path (drive letter, a home or
    temp directory).  Order of ``iris`` is kept."""
    forms = _root_forms(roots)
    bad = []
    for iri in iris:
        s = str(iri)
        if not s[:5].lower() == "file:":
            continue
        low = unquote(s).replace("\\", "/").lower()
        if _FILE_LOCAL.search(s) or any(f in low for f in forms):
            bad.append(s)
    return bad


_ABS_PATH = re.compile(r"(?i)(?:^|[\s\"'=(,;])(?:[a-z]:[\\/]|\\\\[^\\\s]|/"
                       + _TOP + r"/)")
_FILE_URI = re.compile(r"(?i)file:[^\s\"'<>(){}\[\],;]*")


def machine_paths_in(obj, roots=()) -> list[str]:
    """Every string of a JSON-like object (keys and values) that holds a
    machine path: an absolute local path, or a ``file:`` IRI that carries one
    (``machine_path_iris``).  Unlike ``absolute_paths_in``, which is for
    metadata, a ``file:`` IRI on the fixed, machine-independent corpus base
    passes: odpqual resolves the plain corpus's relative IRIs to
    ``file:///odp-reuse/corpus/...``, and such IRIs are entities of the
    ground truth and of every prediction (``pack_uc1.py``)."""
    found: list[str] = []

    def bad(s: str) -> bool:
        return bool(_ABS_PATH.search(s)) or bool(
            "file:" in s.lower()
            and machine_path_iris(_FILE_URI.findall(s), roots))

    def walk(x):
        if isinstance(x, str):
            if bad(x):
                found.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v)
    walk(obj)
    return found


# ------------------------------------------------------------ run trees
def run_tree_files(run_dir) -> list[Path]:
    """The files of a ``run_uc1.py`` output that ``score_uc1.py`` reads: the
    per-ontology records and ``run_meta.json``.  An unfinished atomic write
    (``<key>.tmp<pid>``) is not one of them."""
    run_dir = Path(run_dir)
    files = sorted((run_dir / "onto").rglob("*.json"))
    return files + [f for f in (run_dir / "run_meta.json",) if f.is_file()]


def run_tree_digest(run_dir) -> dict:
    """A run tree by folder name and one digest of the files the scorer
    reads, as ``score_meta.json`` and ``pack_meta.json`` record it."""
    return {"name": Path(run_dir).name,
            **code_digest(run_tree_files(run_dir), run_dir)}


def redact(iri: str, roots=()) -> str:
    """The IRI with its machine path replaced, for an error report."""
    s = unquote(str(iri)).replace("\\", "/")
    low = s.lower()
    for f in _root_forms(roots):
        i = low.find(f)
        if i >= 0:
            head = s[:i]
            if not head.endswith("/"):
                head += "/"
            return head + "<corpus-root>" + s[i + len(f):]
    path, frag = (s.split("#", 1) + [""])[:2]
    tail = "/".join(path.rstrip("/").split("/")[-2:])
    return "file:///<local-path>/" + tail + (f"#{frag}" if frag else "")

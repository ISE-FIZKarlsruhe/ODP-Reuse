"""Every third-party package the v2.0.0 UC1 code imports is in requirements.txt.

The authors run the v2.0.0 preview and final run on a server, in a fresh
environment built from ``requirements.txt`` alone.  A module that happens to
be installed on the machine that wrote the code (because another project put
it there) imports fine there and fails on the server with ModuleNotFoundError,
after the environment has been declared ready.

The test follows the imports -- at any depth, inside functions too -- from
the five v2.0.0 tools and the tests through every local module they reach
(``extractbench``, ``third_party``, the tools, ``pipeline``), and checks that
each top-level module that is neither local nor in the standard library is a
requirement.  An import guarded by ``try: ... except ImportError`` (or a
broader exception) is optional and need not be one.
"""
import ast
import re
import sys
from pathlib import Path

USECASE = Path(__file__).resolve().parents[1]
REPO = USECASE.parent.parent
# Where the runners and conftest.py put local code on sys.path, in order.
ROOTS = (USECASE, USECASE / "tools", REPO / "pipeline", USECASE / "tests")
ENTRY = ([USECASE / "tools" / f"{t}.py" for t in
          ("make_gt", "run_uc1", "run_method_eval", "pack_uc1", "score_uc1")]
         + sorted((USECASE / "tests").glob("*.py")))
# Import name -> distribution name, where they differ.
DIST = {"sklearn": "scikit-learn"}
_OPTIONAL_EXC = {"ImportError", "ModuleNotFoundError", "Exception",
                 "BaseException"}


def _guards_import(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    if t is None:
        return True
    names = t.elts if isinstance(t, ast.Tuple) else [t]
    return any(isinstance(n, ast.Name) and n.id in _OPTIONAL_EXC
               for n in names)


def _imports(path: Path):
    """(module, level, names, optional) for every import in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []

    def visit(node, optional):
        if isinstance(node, ast.Try):
            guarded = optional or any(_guards_import(h) for h in node.handlers)
            for child in node.body:
                visit(child, guarded)
            for child in node.handlers + node.orelse + node.finalbody:
                visit(child, optional)
            return
        if isinstance(node, ast.Import):
            for a in node.names:
                found.append((a.name, 0, [], optional))
        elif isinstance(node, ast.ImportFrom):
            found.append((node.module or "", node.level,
                          [a.name for a in node.names], optional))
        for child in ast.iter_child_nodes(node):
            visit(child, optional)

    visit(tree, False)
    return found


def _module_file(base: Path, dotted: str) -> Path | None:
    p = base.joinpath(*dotted.split(".")) if dotted else base
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    return None


def _local(dotted: str) -> list[Path]:
    """The files of a dotted module (and its parent packages) under ROOTS."""
    for root in ROOTS:
        parts = dotted.split(".")
        files = [_module_file(root, ".".join(parts[:i]))
                 for i in range(1, len(parts) + 1)]
        if files[0] is not None:
            return [f for f in files if f is not None]
    return []


def third_party_imports() -> dict[str, bool]:
    """Top-level third-party module -> True if every import of it is
    optional."""
    seen: set[Path] = set()
    todo = list(ENTRY)
    out: dict[str, bool] = {}
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for module, level, names, optional in _imports(f):
            if level:                         # relative: inside a package
                base = f.parent
                for _ in range(level - 1):
                    base = base.parent
                targets = [_module_file(base, module)] if module else []
                targets += [_module_file(base, f"{module}.{n}" if module else n)
                            for n in names]
                todo += [t for t in targets if t is not None]
                continue
            top = module.split(".")[0]
            local = _local(module)
            if local:
                todo += local
                todo += [t for n in names
                         for t in [_module_file(local[-1].parent, n)
                                   if local[-1].name == "__init__.py" else None]
                         if t is not None]
                continue
            if top in sys.stdlib_module_names or not top:
                continue
            out[top] = out.get(top, True) and optional
    return out


def requirement_names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0]
        names.add(name.lower().replace("_", "-"))
    return names


def test_the_import_walk_reaches_the_local_modules():
    """The walk follows the code the server runs, not just the entry files."""
    mods = third_party_imports()
    for expected in ("rdflib", "numpy", "sklearn", "gensim"):
        assert expected in mods, expected


def test_every_required_third_party_import_is_a_requirement():
    declared = requirement_names(USECASE / "requirements.txt")
    needed = sorted(m for m, optional in third_party_imports().items()
                    if not optional)
    missing = [m for m in needed
               if DIST.get(m, m).lower().replace("_", "-") not in declared]
    assert not missing, (
        f"imported by the UC1 code but not in requirements.txt: {missing}; "
        f"a fresh environment built from it fails with ModuleNotFoundError")

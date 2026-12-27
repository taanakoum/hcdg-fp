"""Every name that a module of this package takes from another one exists. A job on the cluster would otherwise find out after hours."""

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FILES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "wp13_evidence").rglob("*.py"))


def missing(text, package):
    """[(line, "module.name")] of attributes of modules of this package that do not exist. Names that a function binds again are left out."""
    tree, modules, out = ast.parse(text), {}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("wp13_evidence")):
            base = importlib.util.resolve_name("." * n.level + (n.module or ""), package) if n.level else n.module
            parent = importlib.import_module(base)
            for a in n.names:
                try:
                    found = importlib.import_module(f"{base}.{a.name}")
                except ModuleNotFoundError:
                    found = None
                    if not hasattr(parent, a.name):
                        out.append((n.lineno, f"{base}.{a.name}"))
                if found is not None and not callable(getattr(parent, a.name, None)):
                    modules.setdefault(a.asname or a.name, set()).add(found)
    bound = {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in (*n.args, *n.kwonlyargs, *n.posonlyargs)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in modules and n.value.id not in bound:
            if not any(hasattr(m, n.attr) for m in modules[n.value.id]):
                out.append((n.lineno, f"{n.value.id}.{n.attr}"))
    return out


@pytest.mark.parametrize("path", FILES)
def test_every_name_of_another_module_exists(path):
    package = ".".join(Path(path).parts[:-1])
    assert missing((ROOT / path).read_text(encoding="utf-8"), package) == []


def test_a_lost_function_is_found():
    assert missing("from . import evaluate\nevaluate.forecast_everything(1)\nevaluate.compare", "wp13_evidence") == [(2, "evaluate.forecast_everything")]
    assert missing("from .evaluate import nothing_like_it", "wp13_evidence") == [(1, "wp13_evidence.evaluate.nothing_like_it")]

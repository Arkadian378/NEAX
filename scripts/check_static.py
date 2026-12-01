#!/usr/bin/env python3
"""Static consistency checks that need neither PyTorch nor Avalanche (pure ``ast`` / ``symtable``).

    python scripts/check_static.py            # exit status 1 if anything is found

What it checks, over every ``*.py`` of the repository:

1. every file compiles;
2. no undefined global names (a typo or a missing import in code paths that are rarely executed);
3. ``from neax.x import name`` / ``from .x import name`` / ``x.name`` refer to names that exist in the
   target module;
4. calls to functions and classes defined in this repository pass existing keyword arguments and an
   acceptable number of positional arguments;
5. ``cfg.<field>`` / ``self.cfg.<field>`` only use fields (or methods) of ``NEAXConfig``;
6. every ``NEAXConfig`` field that is read somewhere is also defined (and, as an information line,
   which fields are never read - candidates for deletion).

It is a safety net for code paths that cannot be unit-tested without PyTorch; it does not replace
running ``python scripts/pipeline.py smoke``.
"""
from __future__ import annotations

import ast
import builtins
import sys
import symtable
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
PKG = "neax"
SKIP_DIRS = {"__pycache__", ".git", "results", "results_dev", "analysis", "data", "build", "dist"}
MODULE_DUNDERS = {"__name__", "__file__", "__doc__", "__package__", "__spec__", "__path__", "__builtins__",
                  "__class__"}


def py_files() -> List[Path]:
    """The project's own sources only: top-level scripts + neax/, scripts/, tests/.
    (A virtual environment created inside the project folder, e.g. ``.venv``, must never be scanned.)"""
    files = list(ROOT.glob("*.py"))
    for d in (PKG, "scripts", "tests"):
        files += (ROOT / d).rglob("*.py")
    return sorted(p for p in set(files) if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS))


def module_name(path: Path) -> Optional[str]:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[0] == PKG:
        return ".".join(parts if parts[-1] != "__init__" else parts[:-1])
    return None


# ---------------------------------------------------------------------------- module facts
class ModuleInfo:
    def __init__(self, path: Path):
        self.path = path
        self.source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, filename=str(path))
        self.defs: Dict[str, ast.AST] = {}          # top-level functions / classes
        self.names: Set[str] = set()                # everything bound at module level
        for node in self.tree.body:
            self._collect(node)

    def _collect(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.defs[node.name] = node
            self.names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                self.names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        self.names.add(n.id)
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt):
                    self._collect(child)
            for h in getattr(node, "handlers", []):
                for child in h.body:
                    self._collect(child)


def signature(node: ast.AST) -> Optional[Tuple[List[str], int, bool, bool, Set[str]]]:
    """(positional names, number of required positionals, has *args, has **kwargs, keyword-only names)."""
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        decorated_dc = any((isinstance(d, ast.Name) and d.id == "dataclass") or
                           (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "dataclass")
                           for d in node.decorator_list)
        if init is not None:
            pos, req, va, vk, kwo = signature(init)
            return pos[1:], max(0, req - 1), va, vk, kwo         # drop self
        if decorated_dc:
            fields = [n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
            req = sum(1 for n in node.body if isinstance(n, ast.AnnAssign) and n.value is None)
            return fields, req, False, False, set()
        return None                                               # inherited / unknown constructor
    a = node.args                                                 # type: ignore[attr-defined]
    pos = [x.arg for x in a.posonlyargs + a.args]
    req = len(pos) - len(a.defaults)
    return pos, req, a.vararg is not None, a.kwarg is not None, {x.arg for x in a.kwonlyargs}


# ------------------------------------------------------------------------------ the checks
def check_compile(files: List[Path]) -> List[str]:
    errs = []
    for f in files:
        try:
            compile(f.read_text(encoding="utf-8"), str(f), "exec")          # no .pyc is written
        except SyntaxError as e:
            errs.append(f"{f.relative_to(ROOT)}:{e.lineno}: does not compile: {e.msg}")
        except UnicodeDecodeError as e:
            errs.append(f"{f.relative_to(ROOT)}: not valid UTF-8 ({e.reason} at byte {e.start}); re-save it as UTF-8")
    return errs


def check_undefined(info: ModuleInfo) -> List[str]:
    errs: List[str] = []
    top = symtable.symtable(info.source, str(info.path), "exec")
    module_names = set(info.names) | MODULE_DUNDERS
    # names declared ``global`` and assigned inside functions also exist at module level
    def walk_globals(t):
        for s in t.get_symbols():
            if s.is_declared_global() and s.is_assigned():
                module_names.add(s.get_name())
        for c in t.get_children():
            walk_globals(c)
    walk_globals(top)
    known = module_names | set(dir(builtins))

    def walk(t):
        for s in t.get_symbols():
            if t.get_type() != "module" and s.is_global() and s.is_referenced() and s.get_name() not in known:
                errs.append(f"{info.path.relative_to(ROOT)}: undefined name {s.get_name()!r} in {t.get_name()}()")
        for c in t.get_children():
            walk(c)
    walk(top)
    for s in top.get_symbols():                                     # module-level uses
        if s.is_referenced() and not (s.is_assigned() or s.is_imported() or s.is_namespace()) and s.get_name() not in known:
            errs.append(f"{info.path.relative_to(ROOT)}: undefined module-level name {s.get_name()!r}")
    return sorted(set(errs))


def resolve_import(cur_mod: Optional[str], node: ast.ImportFrom) -> Optional[str]:
    if node.level == 0:
        return node.module
    if cur_mod is None:
        return None
    parts = cur_mod.split(".")
    base = parts[: len(parts) - node.level] if not cur_mod.endswith("__init__") else parts
    # for a module neax.x, '.' means package neax
    base = parts[:-node.level] if node.level >= 1 else parts
    return ".".join(base + ([node.module] if node.module else []))


def check_imports_and_calls(mods: Dict[str, ModuleInfo], infos: Dict[Path, ModuleInfo]) -> List[str]:
    errs: List[str] = []
    for path, info in infos.items():
        cur = module_name(path)
        rel = path.relative_to(ROOT)
        alias_mod: Dict[str, str] = {}                  # local alias -> repo module name
        func_src: Dict[str, Tuple[str, str]] = {}      # local name -> (module, original name)
        for node in ast.walk(info.tree):
            if isinstance(node, ast.ImportFrom):
                target = resolve_import(cur, node) if (node.level or (node.module or "").startswith(PKG)) else None
                if target is None or not (target == PKG or target.startswith(PKG + ".")):
                    continue
                for a in node.names:
                    local = a.asname or a.name
                    sub = f"{target}.{a.name}"
                    if sub in mods:                       # 'from . import arch' style
                        alias_mod[local] = sub
                    elif target in mods:
                        if a.name != "*" and a.name not in mods[target].names:
                            errs.append(f"{rel}:{node.lineno}: cannot import {a.name!r} from {target}")
                        else:
                            func_src[local] = (target, a.name)
                    elif target != PKG:
                        errs.append(f"{rel}:{node.lineno}: unknown module {target}")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith(PKG + ".") and a.name in mods:
                        alias_mod[a.asname or a.name.split(".")[0]] = a.name
        # attribute access module.name and calls
        for node in ast.walk(info.tree):
            callee: Optional[Tuple[str, str]] = None
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias_mod:
                m = alias_mod[node.value.id]
                if node.attr not in mods[m].names and not node.attr.startswith("__"):
                    errs.append(f"{rel}:{node.lineno}: module {m} has no attribute {node.attr!r}")
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if isinstance(f, ast.Name):
                if f.id in func_src:
                    callee = func_src[f.id]
                elif f.id in info.defs and not _shadowed(info, f.id):
                    callee = (cur or "", f.id)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in alias_mod:
                callee = (alias_mod[f.value.id], f.attr)
            if callee is None:
                continue
            m, name = callee
            target_info = mods.get(m) if m else info
            if m == (cur or ""):
                target_info = info
            if target_info is None or name not in target_info.defs:
                continue
            sig = signature(target_info.defs[name])
            if sig is None:
                continue
            pos, req, has_va, has_vk, kwo = sig
            if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                continue
            n_pos = len(node.args)
            if n_pos > len(pos) and not has_va:
                errs.append(f"{rel}:{node.lineno}: {name}() takes at most {len(pos)} positional arguments, got {n_pos}")
            kw = [k.arg for k in node.keywords]
            for k in kw:
                if k not in pos[n_pos:] and k not in kwo and not has_vk:
                    why = "is also given positionally" if k in pos[:n_pos] else "is not a parameter"
                    errs.append(f"{rel}:{node.lineno}: {name}() keyword {k!r} {why}")
            supplied = set(pos[:n_pos]) | set(kw)
            for p in pos[:req]:
                if p not in supplied and not has_vk:
                    errs.append(f"{rel}:{node.lineno}: {name}() missing required argument {p!r}")
    return sorted(set(errs))


def _shadowed(info: ModuleInfo, name: str) -> bool:
    """True if ``name`` is rebound by an import at module level (then the def is not what is called)."""
    for n in info.tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name) == name for a in n.names):
                return True
    return False


def check_cfg_fields(infos: Dict[Path, ModuleInfo]) -> Tuple[List[str], Set[str], Set[str]]:
    cfg_path = ROOT / PKG / "config.py"
    info = infos[cfg_path]
    cls = info.defs["NEAXConfig"]
    fields = {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    methods = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef,))}
    errs, used = [], set()
    for path, inf in infos.items():
        rel = path.relative_to(ROOT)
        for node in ast.walk(inf.tree):
            if not isinstance(node, ast.Attribute):
                continue
            v = node.value
            is_cfg = (isinstance(v, ast.Name) and v.id in ("cfg", "config")) or \
                     (isinstance(v, ast.Attribute) and v.attr in ("cfg", "config") and isinstance(v.value, ast.Name)
                      and v.value.id == "self")
            if not is_cfg:
                continue
            if node.attr in fields:
                used.add(node.attr)
            elif node.attr not in methods and not node.attr.startswith("__"):
                errs.append(f"{rel}:{node.lineno}: NEAXConfig has no field {node.attr!r}")
    return errs, fields, used


def main() -> int:
    files = py_files()
    errors = check_compile(files)
    if errors:
        print("\n".join(errors))
        return 1
    infos = {f: ModuleInfo(f) for f in files}
    mods = {module_name(f): i for f, i in infos.items() if module_name(f)}
    for info in infos.values():
        errors += check_undefined(info)
    errors += check_imports_and_calls(mods, infos)
    cfg_errs, fields, used = check_cfg_fields(infos)
    errors += cfg_errs
    unused = sorted(fields - used)
    print(f"checked {len(files)} files, {len(mods)} package modules, {len(fields)} config fields")
    if unused:
        print(f"info: config fields never read through cfg.<name>: {', '.join(unused)}")
    if errors:
        print("\nPROBLEMS:")
        print("\n".join(errors))
        return 1
    print("no problems found")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Reading and writing result files, and merging configuration files (torch-free).

Result file: ``<root>/<benchmark>/<method>_seed<k>.json`` (see ``run_benchmark.py`` for the schema).
Configuration file (JSON), all sections optional::

    {"all":        {"lambda_replay": 2.0},            # every method, every benchmark
     "benchmarks": {"pmnist_mlp": {"dropout": 0.1}},  # one benchmark
     "methods":    {"replay": {"lambda_replay": 4.0}, # one method (typically written by tune.py)
                    "derpp":  {"der_alpha": 0.3, "der_beta": 1.0}}}
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np


def normalize(v: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python, tuples -> lists, paths -> str."""
    if isinstance(v, (Path,)):
        return str(v)
    if isinstance(v, np.generic):
        return normalize(v.item())
    if isinstance(v, np.ndarray):
        return normalize(v.tolist())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (list, tuple)):
        return [normalize(x) for x in v]
    if isinstance(v, dict):
        return {str(k): normalize(x) for k, x in v.items()}
    if hasattr(v, "item") and callable(v.item) and not isinstance(v, (str, bytes)):
        try:
            return normalize(v.item())
        except Exception:
            return str(v)
    return v


def atomic_json(path, obj) -> None:
    """Write ``obj`` as JSON through a temporary file so an interrupted run never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(normalize(obj), indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_results(root, benchmark: Optional[str] = None) -> Iterator[Dict]:
    """All result files under ``root`` (optionally one benchmark), skipping manifests."""
    root = Path(root)
    pattern = f"{benchmark}/*_seed*.json" if benchmark else "*/*_seed*.json"
    for p in sorted(root.glob(pattern)):
        try:
            r = load_json(p)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "R" in r and "method" in r:
            r["_path"] = str(p)
            yield r


def load_config_file(path: Optional[str]) -> Dict[str, Dict]:
    if not path:
        return {"all": {}, "benchmarks": {}, "methods": {}}
    d = load_json(path)
    unknown = set(d) - {"all", "benchmarks", "methods", "note"}
    if unknown:
        raise KeyError(f"unknown sections in {path}: {sorted(unknown)}")
    return {"all": d.get("all", {}), "benchmarks": d.get("benchmarks", {}), "methods": d.get("methods", {})}


def parse_set_args(items: List[str]) -> Dict[str, Any]:
    """['probe_steps=20', 'block_variant=zero_gate'] -> {'probe_steps': 20, 'block_variant': 'zero_gate'}."""
    out: Dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v
    return out

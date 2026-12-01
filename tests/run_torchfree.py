#!/usr/bin/env python3
"""Minimal test runner for the modules that do not need PyTorch (no pytest required).

    python tests/run_torchfree.py            # runs tests/test_*.py that do not import torch

Files whose name appears in TORCH_TESTS are skipped here and run with pytest on a machine with
PyTorch (``pytest -q tests``), or with this runner and ``--with-torch`` (no pytest needed).
"""
import importlib
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

TORCH_TESTS = {p.stem for p in (ROOT / "tests").glob("test_torch_*.py")}


def main() -> int:
    with_torch = "--with-torch" in sys.argv
    failed = passed = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if path.stem in TORCH_TESTS and not with_torch:
            print(f"SKIP  {path.name} (needs torch)")
            continue
        mod = importlib.import_module(path.stem)
        for name in sorted(dir(mod)):
            if not name.startswith("test_") or not callable(getattr(mod, name)):
                continue
            t0 = time.time()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"ok    {path.stem}::{name} ({time.time() - t0:.2f}s)")
            except Exception:
                failed += 1
                print(f"FAIL  {path.stem}::{name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

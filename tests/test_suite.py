"""run_suite command construction (no torch, nothing is executed)."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_suite  # noqa: E402
from neax import methods as M  # noqa: E402
from neax import protocol as P  # noqa: E402


def _args(**kw):
    base = dict(experiment=["all"], benchmarks=None, methods=None, skip_native=False, seeds=["0-1"], out=Path("r"),
                data_root=Path("d"), device="cpu", config=None, set_args=[], num_workers=0)
    base.update(kw)
    return SimpleNamespace(**base)


def _split(cmd):
    i, j = cmd.index("--methods"), cmd.index("--seeds")
    return cmd[cmd.index("--benchmark") + 1], cmd[i + 1:j], cmd[j + 1:cmd.index("--out")]


def test_native_rows_only_where_the_avalanche_stream_is_used():
    for cmd in run_suite.commands(_args()):
        bench, methods, _ = _split(cmd)
        native = [m for m in methods if M.get(m).family == "native"]
        assert not native or bench in P.NATIVE_BENCHMARKS, (bench, native)
    assert not any(M.get(m).family == "native" for c in run_suite.commands(_args(skip_native=True))
                   for m in _split(c)[1])


def test_every_experiment_produces_valid_commands_with_the_requested_seeds():
    cmds = run_suite.commands(_args(seeds=["3", "5-6"]))
    assert cmds
    for c in cmds:
        bench, methods, seeds = _split(c)
        assert bench in P.BENCHMARKS and all(m in M.METHODS for m in methods)
        assert seeds == ["3", "5", "6"] and "--resume" in c


def test_smoke_uses_a_development_seed_and_the_synthetic_benchmark():
    cmds = run_suite.commands(_args(experiment=["smoke"], seeds=None))
    assert len(cmds) == 1
    bench, methods, seeds = _split(cmds[0])
    assert bench == "synthetic" and seeds == ["30"] and "neax" in methods


def test_seed_parsing():
    assert run_suite.parse_seeds(["0-3", "7", "9,10", "2"]) == [0, 1, 2, 3, 7, 9, 10]


def test_e6_commands_run_the_kz_methods_on_the_paper_benchmarks():
    cmds = run_suite.commands(_args(experiment=["e6_verifier2"], seeds=["0-2"]))
    assert [_split(c)[0] for c in cmds] == list(P.PAPER_BENCHMARKS)
    for c in cmds:
        _, methods, seeds = _split(c)
        assert "neax_kz" in methods and "kz_random_exact" in methods and seeds == ["0", "1", "2"]

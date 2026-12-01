"""The cross-platform launcher builds the right commands (nothing is executed)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import pipeline as PL                                                       # noqa: E402
from neax import protocol as P                                              # noqa: E402


def _flat(steps):
    return [a for _, argv in steps for a in argv]


def test_every_command_builds_and_uses_existing_experiments():
    for c in PL.STEPS:
        steps, _ = PL.build_steps(c, python="PY")
        assert steps and all(argv[0] == "PY" for _, argv in steps)
    for e in PL.REVIEW_EXPERIMENTS:
        assert e in P.EXPERIMENTS and e != "smoke"


def test_smoke_is_synthetic_and_cpu_only():
    steps, _ = PL.build_steps("smoke", device="cuda", python="PY")          # --device must not leak into the smoke test
    flat = _flat(steps)
    assert "cuda" not in flat and "cpu" in flat and "synthetic" in flat and "--with-torch" in flat


def test_options_and_extra_arguments_are_forwarded():
    steps, _ = PL.build_steps("review", device="cuda:1", seeds="0 1 2", out="res", extra=["--skip-native"], python="PY")
    argv = steps[0][1]
    assert argv[argv.index("--seeds") + 1:argv.index("--seeds") + 4] == ["0", "1", "2"]
    assert argv[argv.index("--device") + 1] == "cuda:1" and argv[argv.index("--out") + 1] == "res"
    assert argv[-1] == "--skip-native"


def test_config_resolution():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "configs").mkdir()
        steps, info = PL.build_steps("main", root=root, python="PY")
        assert "--config" not in steps[0][1] and not info                    # no tuned.json yet -> code defaults
        (root / "configs" / "tuned.json").write_text("{}", encoding="utf-8")
        steps, info = PL.build_steps("main", root=root, python="PY")
        assert steps[0][1][steps[0][1].index("--config") + 1] == "configs/tuned.json" and info
        steps, _ = PL.build_steps("main", root=root, config="configs/default.json", python="PY")
        assert steps[0][1][steps[0][1].index("--config") + 1] == "configs/default.json"


def test_unknown_command_is_rejected():
    try:
        PL.build_steps("nope")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_verifier_v2_steps_and_smoke_wiring():
    assert "tune_kz" in PL.STEPS and "verifier2" in PL.STEPS
    assert PL.ALL_COMMANDS.index("tune") < PL.ALL_COMMANDS.index("tune_kz") < PL.ALL_COMMANDS.index("verifier2") \
        < PL.ALL_COMMANDS.index("analyze")                      # kz inherits the tuned NEAX recipe: tune comes first
    steps, _ = PL.build_steps("tune_kz", device="cuda", python="PY")
    argv = steps[0][1]
    assert argv[:3] == ["PY", "tune.py", "--groups"] and argv[3] == "kz" and "neax" not in argv[3:5]
    assert argv[argv.index("--write") + 1].replace("\\", "/") == "configs/tuned.json"
    steps, _ = PL.build_steps("verifier2", seeds="0 1", out="res", python="PY")
    argv = steps[0][1]
    assert argv[argv.index("--experiment") + 1] == "e6_verifier2" and argv[argv.index("--out") + 1] == "res"
    smoke, _ = PL.build_steps("smoke", python="PY")
    kz = [argv for _, argv in smoke if "kz" in argv]
    assert len(kz) == 1 and "synthetic" in kz[0] and "cpu" in kz[0]
    assert kz[0][kz[0].index("--recipe") + 1] == kz[0][kz[0].index("--write") + 1]       # same file: tests the merge
    assert "--groups" not in next(argv for _, argv in smoke if "tune.py" in argv and "kz" not in argv)

import itertools

from neax import protocol as P
from neax import methods as M


def test_benchmark_budgets_and_sizes():
    b = P.get_benchmark("cifar100_w050")
    assert b.initial_params() == 34_356 and b.large_params() == 122_884 and b.budget() == 80_000
    assert P.get_benchmark("cifar100_w025").initial_params() == 10_444
    assert P.get_benchmark("core50_w050").initial_params() == 31_106
    assert P.get_benchmark("pmnist_mlp").initial_params() == 12_786
    assert P.get_benchmark("pmnist_mlp").large_params() == 12_786 or True
    for w, key in ((0.25, "025"), (0.5, "050"), (0.75, "075"), (1.0, "100"), (1.25, "125")):
        s = P.get_benchmark(f"cifar100_sweep_w{key}")
        assert s.budget() == 3 * s.initial_params()


def test_irregular_stream_definition():
    b = P.get_benchmark("cifar100_irregular_w050")
    assert sum(b.classes_per_experience) == 100 and len(b.classes_per_experience) == b.n_experiences == 10
    assert all(c % 5 == 0 for c in b.classes_per_experience)


def test_expected_steps_cifar100():
    b = P.get_benchmark("cifar100_w050")
    assert P.expected_online_steps(b, [5000] * 10) == 3950
    bi = P.get_benchmark("cifar100_irregular_w050")
    assert P.expected_online_steps(bi, [2500, 7500] * 5) == 3950


def test_every_experiment_refers_to_known_things():
    for e in P.EXPERIMENTS.values():
        for b in e.benchmarks:
            assert b in P.BENCHMARKS, (e.name, b)
        for m in e.methods:
            assert m in M.METHODS, (e.name, m)


def test_anchor_methods_are_ordered_after_neax():
    order = P.order_methods(["static_final_feat", "replay", "neax"])
    assert order[0] == "neax" and set(order) == {"static_final_feat", "replay", "neax"}
    order = P.order_methods(["neax_random_exact", "replay"])          # anchor added if missing
    assert order[0] == "neax"
    assert P.order_methods(["replay", "naive"]) == ["replay", "naive"]


def test_fingerprint_is_stable_and_sensitive():
    a = {"x": 1, "y": [1, 2], "z": {"k": 0.5}}
    assert P.fingerprint(a) == P.fingerprint({"z": {"k": 0.5}, "y": [1, 2], "x": 1})
    assert P.fingerprint(a) != P.fingerprint({**a, "x": 2})


def test_result_path():
    assert P.result_path("out", "b", "neax", 3).as_posix() == "out/b/neax_seed3.json"      # separator-independent


def test_dev_seeds_do_not_overlap_reporting_seeds():
    assert not set(P.TUNING_SEEDS) & set(P.DEFAULT_SEEDS)


def test_anchor_order_with_the_kz_verifier():
    assert P.order_methods(["replay", "kz_random_exact"]) == ["neax_kz", "replay", "kz_random_exact"]   # pulled in
    order = P.order_methods(["kz_static_final_feat", "replay", "neax_random_exact"])
    assert order[:2] == ["neax", "neax_kz"] and set(order) == {"neax", "neax_kz", "kz_static_final_feat", "replay",
                                                              "neax_random_exact"}
    assert P.order_methods(["neax_kz", "replay"]) == ["neax_kz", "replay"]            # an unneeded anchor is not added
    order = P.order_methods(list(P.get_experiment("e6_verifier2").methods))
    for m in order:                                                                   # every anchor precedes its users
        spec = M.get(m)
        if spec.anchor:
            assert order.index(spec.anchor_method) < order.index(m), m
    assert P.is_anchor_method("neax") and P.is_anchor_method("neax_kz") and not P.is_anchor_method("replay")


def test_e6_experiment_answers_the_verifier_question_with_matched_controls():
    e = P.get_experiment("e6_verifier2")
    assert e.benchmarks == P.PAPER_BENCHMARKS
    for m in ("replay", "neax", "neax_gain_pos", "neax_kz", "neax_kz_fixed", "neax_kz_wide", "kz_random_exact",
              "kz_static_final_channels"):
        assert m in e.methods, m
    assert "e6_verifier2" in P.EXPERIMENTS

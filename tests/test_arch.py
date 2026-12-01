"""The analytic parameter counts must reproduce every size quoted in the paper."""
from neax import arch

CIFAR = (3, 32, 32)
CORE = (3, 128, 128)
MNIST = (1, 28, 28)


def test_paper_sizes():
    assert arch.initial_params("cnn", 100, CIFAR, 0.5) == 34_356      # replay / NEAX start (the preprint says 34,365: typo)
    assert arch.initial_params("cnn", 100, CIFAR, 1.0) == 122_884     # static large
    assert arch.initial_params("cnn", 100, CIFAR, 0.25) == 10_444
    assert arch.initial_params("cnn", 50, CORE, 0.5) == 31_106
    assert arch.initial_params("cnn", 50, CORE, 1.0) == 116_434
    assert arch.initial_params("mlp", 10, MNIST, 0.0625) == 12_786
    assert arch.initial_params("mlp", 10, MNIST, 0.25) == 52_650      # "static large" MLP: hidden 64 / 32


def test_pmnist_large_is_hidden_64_32():
    # the paper's "large" MLP has hidden widths 64 and 32
    assert arch.mlp_dims(0.25) == (64, 32)
    assert arch.mlp_params(64, 32, 10, 784) == 52_650


def test_block_sizes():
    # d = feature dimension: 64 (w=0.5), 32 (w=0.25), 8 (Permuted MNIST); m = 8
    assert arch.block_params(64, 8, "zero_out") == 1_224
    assert arch.block_params(32, 8, "zero_out") == 616
    assert arch.block_params(8, 8, "zero_out") == 160
    assert arch.block_params(64, 8, "zero_gate") == 1_225
    assert arch.block_params(64, 8, "identity") == 0


def test_sweep_sizes_monotone():
    sizes = [arch.initial_params("cnn", 100, CIFAR, w) for w in (0.25, 0.5, 0.75, 1.0, 1.25)]
    assert sizes == sorted(sizes) and len(set(sizes)) == 5


def test_static_matching_is_close():
    base = arch.initial_params("cnn", 100, CIFAR, 0.5)
    for extra in (0, 1_224, 6 * 1_224, 30_000):
        target = base + extra
        for shape in arch.STATIC_SHAPES:
            m = arch.match_static("cnn", target, 100, CIFAR, 0.5, 128, shape)
            assert abs(m["params"] - target) / target < 0.005, (shape, m, target)
            assert m["params"] == arch.cnn_params(m["channels"], m["feat"], 100)


def test_static_matching_widens_only():
    c0, f0 = arch.cnn_dims(0.5)
    base = arch.initial_params("cnn", 100, CIFAR, 0.5)
    m = arch.match_static("cnn", base, 100, CIFAR, 0.5, 128, "channels")
    assert (m["channels"], m["feat"]) == (c0, f0) and m["params"] == base       # no growth -> same net
    m = arch.match_static("cnn", base + 7 * 1_224, 100, CIFAR, 0.5, 128, "channels")
    assert m["channels"] > c0 and m["feat"] >= f0
    m = arch.match_static("cnn", base + 7 * 1_224, 100, CIFAR, 0.5, 128, "feat")
    assert m["channels"] == c0 and m["feat"] > f0
    try:
        arch.match_static("cnn", base - 1, 100, CIFAR, 0.5, 128, "feat")
    except ValueError:
        pass
    else:
        raise AssertionError("shrinking below the base network must be refused")


def test_static_matching_mlp():
    base = arch.initial_params("mlp", 10, MNIST, 0.0625)
    for shape in arch.STATIC_SHAPES:
        m = arch.match_static("mlp", base + 708, 10, MNIST, 0.0625, 128, shape)
        assert abs(m["params"] - (base + 708)) / (base + 708) < 0.005, (shape, m)


def test_round_to_is_bankers_rounding_like_the_original():
    assert arch.round_to(16.0) == 16 and arch.round_to(8.0) == 8 and arch.round_to(0.1) == 4


def test_uniform_static_mlp_does_not_squeeze_the_feature_layer():
    """Regression: an extra hidden unit costs ~800 parameters in the MLP, which used to be compensated by shrinking
    the feature layer to 4 units (Permuted MNIST, static_final_uniform collapsed on some seeds)."""
    c0, f0 = arch.mlp_dims(0.0625)
    base = arch.initial_params("mlp", 10, MNIST, 0.0625)
    for extra in range(0, 12):
        m = arch.match_static("mlp", base + 160 * extra, 10, MNIST, 0.0625, 128, "uniform")
        assert m["feat"] >= 0.75 * f0 * m["channels"] / c0, (extra, m)
        assert abs(m["params"] - (base + 160 * extra)) / (base + 160 * extra) < 0.005, (extra, m)


def test_uniform_static_cnn_is_unchanged_on_the_paper_benchmarks():
    # sizes reached by NEAX in the preprint's runs: P0 + n * 1,224 (w = 0.5); results already computed with them
    base = arch.initial_params("cnn", 100, CIFAR, 0.5)
    assert arch.match_static("cnn", base + 6 * 1_224, 100, CIFAR, 0.5, 128, "uniform")["channels"] == 18

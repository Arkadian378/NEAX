"""Architecture, parameter counts and growth blocks (needs PyTorch; run with the torch tests)."""
import torch

from neax import arch
from neax.blocks import make_block
from neax.config import NEAXConfig
from neax.model import build_model
from neax.protocol import BENCHMARKS, get_benchmark
from neax.utils import count_flops, count_params


def _cfg(b, **kw):
    base = dict(backbone=b.backbone, feat_dim=b.feat_dim, backbone_width_mult=b.width)
    return NEAXConfig(**{**base, **kw})                      # keyword arguments override the benchmark's values


def test_built_networks_have_the_analytic_parameter_count():
    for key, b in BENCHMARKS.items():
        m = build_model(_cfg(b), b.input_shape, b.n_classes)
        assert count_params(m) == b.initial_params(), key


def test_sizes_reported_in_the_paper():
    expected = {"cifar100_w050": 34_356, "cifar100_w025": 10_444, "core50_w050": 31_106, "pmnist_mlp": 12_786}
    for key, n in expected.items():
        b = get_benchmark(key)
        assert count_params(build_model(_cfg(b), b.input_shape, b.n_classes)) == n, key
    b = get_benchmark("cifar100_w050")
    large = build_model(_cfg(b, backbone_width_mult=1.0), b.input_shape, b.n_classes)
    assert count_params(large) == 122_884


def test_static_networks_of_neax_final_size():
    b = get_benchmark("cifar100_w050")
    for shape in ("uniform", "channels", "feat"):
        dims = arch.match_static("cnn", 41_000, b.n_classes, b.input_shape, b.width, b.feat_dim, shape)
        m = build_model(_cfg(b, channels=dims["channels"], feat=dims["feat"]), b.input_shape, b.n_classes)
        assert count_params(m) == dims["params"], shape
        assert abs(dims["params"] - 41_000) / 41_000 < 0.01, shape


def test_block_parameter_counts_and_gate_is_a_buffer():
    d, m = 64, 8
    assert count_params(make_block("zero_out", d, m)) == arch.block_params(d, m, "zero_out") == 1224
    assert count_params(make_block("zero_gate", d, m)) == arch.block_params(d, m, "zero_gate") == 1225
    assert count_params(make_block("identity", d, m)) == 0
    blk = make_block("zero_out", d, m)
    assert "gate" not in dict(blk.named_parameters()) and "gate" in blk.state_dict()


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    b = get_benchmark("synthetic")
    return build_model(_cfg(b), b.input_shape, b.n_classes), b


def test_zero_out_and_zero_gate_preserve_the_function():
    for variant in ("zero_out", "zero_gate", "identity"):
        model, b = _tiny_model()
        model.eval()
        x = torch.randn(16, *b.input_shape)
        before = model(x).detach()
        model.add_block(make_block(variant, model.feat_dim, 8, 0.1))
        model.eval()
        assert torch.allclose(model(x), before, atol=1e-6), variant


def test_ungated_standard_init_is_not_function_preserving():
    model, b = _tiny_model()
    model.eval()
    x = torch.randn(16, *b.input_shape)
    before = model(x).detach()
    model.add_block(make_block("ungated", model.feat_dim, 8, 0.1))
    model.eval()
    assert not torch.allclose(model(x), before, atol=1e-4)


def test_first_step_gradients_explain_the_choice_of_zero_out():
    x = torch.randn(32, 3, 32, 32)
    y = torch.randint(0, 6, (32,))
    for variant in ("zero_out", "zero_gate"):
        model, _ = _tiny_model()
        model.eval()
        blk = make_block(variant, model.feat_dim, 8, 0.0)
        model.add_block(blk)
        torch.nn.functional.cross_entropy(model(x), y).backward()
        g_out = blk.mlp_out.weight.grad.abs().sum().item()
        g_in = blk.mlp_in.weight.grad.abs().sum().item()
        if variant == "zero_out":      # W2 = 0: W2 learns immediately, W1 gets exactly zero gradient
            assert g_out > 0 and g_in == 0.0
        else:                          # gate = 0: only the gate learns at the first step
            assert blk.gate.grad.abs().item() > 0 and g_out == 0.0 and g_in == 0.0


def test_inference_flops_of_a_block_match_the_closed_form():
    model, b = _tiny_model()
    f0 = count_flops(model, b.input_shape)
    model.add_block(make_block("zero_out", model.feat_dim, 8, 0.1))
    f1 = count_flops(model, b.input_shape)
    assert abs((f1 - f0) - arch.block_flops(model.feat_dim, 8)) < 1e-6

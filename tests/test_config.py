import json

from neax.config import NEAXConfig, make_config


def test_defaults_are_the_selected_configuration():
    c = NEAXConfig()
    assert (c.lambda_replay, c.beta_kd, c.gamma_repr) == (2.0, 0.5, 0.5)
    assert (c.tau_high, c.tau_low, c.q_consecutive, c.cooldown_checkpoints) == (0.6, 0.25, 2, 5)
    assert (c.probe_steps, c.probe_min_gain, c.probe_old_tolerance) == (40, -0.01, 0.02)
    assert (c.growth_width, c.consolidation_steps, c.adaptation_steps) == (8, 100, 50)
    assert (c.w_u, c.w_d, c.memory_size, c.replay_batch) == (0.5, 0.5, 1000, 64)
    assert c.block_variant == "zero_out" and c.max_expansions is None


def test_roundtrip_json():
    c = make_config(schedule_steps=(10, 20), channels=18, feat=65, max_params=80000)
    d = json.loads(json.dumps(c.to_dict()))
    assert NEAXConfig.from_dict(d) == c


def test_unknown_key_rejected():
    try:
        NEAXConfig.from_dict({"nonsense": 1})
    except KeyError:
        return
    raise AssertionError


def _bad(**kw):
    try:
        make_config(**kw)
    except ValueError:
        return True
    return False


def test_validation():
    assert _bad(block_variant="memory")
    assert _bad(tau_high=0.2, tau_low=0.3)
    assert _bad(probe_val_fraction=1.0)
    assert _bad(uncertainty_signal="none", use_drift=False)
    assert _bad(verifier_policy="random_exact")                      # counts missing
    assert _bad(verifier_policy="random_bernoulli")
    assert not _bad(verifier_policy="random_exact", random_n_accept=2, random_n_proposals=5)
    assert not _bad(verifier_policy="random_bernoulli", random_p=0.4)
    assert _bad(block_init="gradmax", block_variant="identity")
    assert _bad(trigger="schedule", schedule_steps=(0,))
    assert not _bad(enable_expansion=False, uncertainty_signal="none", use_drift=False)


def test_verifier_v2_options_default_to_the_paper_behaviour():
    c = NEAXConfig()
    assert (c.probe_z, c.probe_max_steps, c.verifier_policy) == (0.0, 0, "kappa")
    assert not _bad(verifier_policy="kappa_z", probe_z=1.0, probe_max_steps=160)
    assert not _bad(verifier_policy="kappa_z")                           # z = 0, fixed horizon: the kappa rule
    assert _bad(verifier_policy="kappa", probe_z=1.0)                    # the options belong to kappa_z only
    assert _bad(verifier_policy="always", probe_max_steps=160)
    assert _bad(verifier_policy="kappa_z", probe_z=-0.5)
    assert _bad(verifier_policy="kappa_z", probe_steps=40, probe_max_steps=20)   # a horizon shorter than the first one
    assert not _bad(verifier_policy="kappa_z", probe_steps=40, probe_max_steps=40)

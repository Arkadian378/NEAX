"""Configuration of one NEAX run (torch-free).

Only options that matter for the method described in the paper are kept. Defaults are the
*selected* configuration of the paper (Table 1); the development-time candidate names used in the
first preprint are gone. Everything that changes between methods/controls is expressed through
this dataclass so that a result file is fully described by ``result["config"]``.

Naming (paper -> field)
-----------------------
lambda_R  -> lambda_replay      weight of the replay CE (online loss and consolidation loss)
lambda_KD -> beta_kd            weight of the distillation term in the consolidation loss
lambda_r  -> gamma_repr         weight of the representation-matching term
lambda_1  -> probe_min_gain     acceptance threshold on kappa
lambda_2  -> probe_old_tolerance  tolerated replay-validation degradation
m         -> growth_width       bottleneck width of the residual block
r         -> probe_steps        updates of each counterfactual branch
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Optional, Tuple

BLOCK_VARIANTS = ("zero_out", "zero_gate", "ungated", "identity")
BLOCK_INITS = ("zero_out_default", "gradmax")
TRIGGERS = ("controller", "schedule")
UNCERTAINTY_SIGNALS = ("bald", "entropy", "none")
VERIFIER_POLICIES = ("kappa", "always", "random_exact", "random_bernoulli", "kappa_z", "kappa_adaptive")
SEQUENTIAL_POLICIES = ("kappa_z", "kappa_adaptive")
# Options added after code version 2.0. At their default they are left out of the run fingerprint, so results
# computed before the options existed stay valid (see ``resolve.run_fingerprint``).
FIELDS_ADDED_AFTER_2_0 = ("probe_z", "probe_max_steps", "probe_horizon_step", "probe_progress_tol", "probe_patience",
                          "probe_dedup_by_id")


@dataclass
class NEAXConfig:
    # ------------------------------------------------------------------ model
    backbone: str = "cnn"                    # "cnn" (CIFAR/CORe50) | "mlp" (Permuted MNIST)
    feat_dim: int = 128                      # feature size at width multiplier 1.0
    backbone_width_mult: float = 0.5
    channels: Optional[int] = None           # explicit CNN stage-1 channels / MLP hidden units
    feat: Optional[int] = None               # explicit feature dimension (overrides the multiplier)
    dropout: float = 0.2                     # dropout before the classifier (also the MC-dropout source)

    # ---------------------------------------------------------- online training
    optimizer: str = "adam"
    lr: float = 1e-3
    replay_batch: int = 64
    lambda_replay: float = 2.0
    memory_size: int = 1000
    warmup_steps: int = 200                  # no checkpoint before this many online updates
    recent_batches: int = 50                 # window of "recent" batches kept for the probe/consolidation
    probe_size: int = 256                    # reservoir subset used for the CKA drift

    # ---------------------------------------------------------------- Stage I: detect
    enable_expansion: bool = True
    trigger: str = "controller"              # "controller" (NEAX) | "schedule" (pre-computed steps)
    schedule_steps: Tuple[int, ...] = ()
    checkpoint_every: int = 50
    mc_samples: int = 8
    u_every: int = 5
    u_window: int = 20
    uncertainty_signal: str = "bald"
    use_drift: bool = True
    w_u: float = 0.5
    w_d: float = 0.5
    ema_rho: float = 0.7
    norm_momentum: float = 0.98
    norm_warmup: int = 5
    norm_abs_floor: float = 0.02
    norm_rel_floor: float = 0.1
    z_clip: float = 5.0
    tau_high: float = 0.6
    tau_low: float = 0.25
    q_consecutive: int = 2
    cooldown_checkpoints: int = 5

    # --------------------------------------------------------------- Stage II: verify
    verifier_policy: str = "kappa"
    probe_steps: int = 40                    # r
    probe_lr: Optional[float] = None         # None -> lr_new
    probe_val_fraction: float = 0.40
    probe_recent_limit: int = 256
    probe_replay_limit: int = 256
    probe_new_weight: float = 0.5            # alpha
    probe_old_weight: float = 0.5            # 1 - alpha
    probe_min_gain: float = -0.01            # lambda_1
    probe_old_tolerance: float = 0.02        # lambda_2
    probe_retention_veto: bool = True
    # Evidence-based verifier ``verifier_policy="kappa_z"`` (neax/acceptance.py): accept only if
    # kappa - probe_z * SE(kappa) > probe_min_gain. With probe_z = 0 it is the plain kappa rule.
    # probe_max_steps > probe_steps lets the probe continue (r -> 2r -> 4r ... -> probe_max_steps) while the
    # decision is still unresolved; 0 keeps the fixed horizon r. Both are used by "kappa_z" only.
    probe_z: float = 0.0
    probe_max_steps: int = 0
    # Adaptive-horizon verifier ``verifier_policy="kappa_adaptive"`` (MCTS-inspired, docs/VERIFIER_ADAPTIVE.md):
    # the probe starts at probe_steps and is extended by probe_horizon_step updates at a time, up to probe_max_steps,
    # as long as the candidate keeps WIDENING its advantage (kappa grows by more than probe_progress_tol per extension;
    # probe_patience extensions without progress = saturation). Accept as soon as kappa - probe_z*SE > probe_min_gain
    # ("resolved"); saturation without resolution or reaching the cap = reject.
    probe_horizon_step: int = 0
    probe_progress_tol: float = 0.0
    probe_patience: int = 1
    # The reservoir is updated online, so it contains the very same samples as the "recent" window.
    # With dedup=False (behaviour of the first preprint) a held-out recent sample can be in the
    # replay *training* split. dedup=True removes exact duplicates from the replay pool first.
    probe_dedup_sources: bool = True
    # With several epochs per experience and data augmentation the reservoir holds OTHER augmented copies of the
    # recent images (different bytes), which the byte-level dedup cannot see. probe_dedup_by_id=True tracks a
    # stream identifier per image and removes every reservoir copy of a recent image from the replay pool.
    probe_dedup_by_id: bool = False
    probe_unfreeze_last: int = 1             # backbone stages trainable in BOTH branches
    probe_preserve_optimizer_state: bool = True
    probe_always_run: bool = False           # run (and log) the probe even if the policy ignores it
    # Random-acceptance controls (see neax/acceptance.py). Filled in by the suite from the
    # NEAX run with the same seed.
    random_n_accept: Optional[int] = None
    random_n_proposals: Optional[int] = None
    random_p: Optional[float] = None
    random_seed_offset: int = 7919

    # ---------------------------------------------------------- Stage III: budget + grow
    block_variant: str = "zero_out"
    block_init: str = "zero_out_default"     # "gradmax": data-dependent fan-in (GradMax-style), fan-out still 0
    growth_width: int = 8                    # m
    block_dropout: float = 0.1
    max_params: Optional[int] = None         # P_max
    max_flops: Optional[float] = None        # F_max
    max_expansions: Optional[int] = None     # None: the budget is the only cap

    # ------------------------------------------------------------ Stage IV: consolidate
    consolidation_steps: int = 100
    adaptation_steps: int = 50
    unfreeze_last: int = 1
    lr_new: float = 1e-3
    lr_old_ratio: float = 0.1
    n_consolidation_samples: int = 32        # |C|: random reservoir subset added to the replay loss
    beta_kd: float = 0.5
    gamma_repr: float = 0.5
    temperature: float = 2.0
    repr_proj_dim: int = 64

    # ------------------------------------------------ other baselines (not part of NEAX itself)
    der_alpha: float = 0.3                   # DER / DER++: weight of the logit-matching (MSE) term
    der_beta: float = 0.5                    # DER++: weight of the CE term on the second replay batch
    ewc_lambda: float = 0.4
    lwf_alpha: float = 1.0
    lwf_temperature: float = 2.0
    den_initial_neurons: int = 16
    den_growth_neurons: int = 16
    den_train_acc_threshold: float = 0.6
    den_sparse: float = 1e-4
    der_expand_sparse: float = 1e-4

    # -------------------------------------------------------------------- misc
    device: str = "cpu"
    seed: int = 0
    deterministic: bool = True

    # ------------------------------------------------------------------ helpers
    def validate(self) -> "NEAXConfig":
        if self.backbone not in ("cnn", "mlp"):
            raise ValueError("backbone must be 'cnn' or 'mlp'")
        if self.block_variant not in BLOCK_VARIANTS:
            raise ValueError(f"block_variant must be in {BLOCK_VARIANTS}")
        if self.block_init not in BLOCK_INITS:
            raise ValueError(f"block_init must be in {BLOCK_INITS}")
        if self.block_init == "gradmax" and self.block_variant not in ("zero_out", "zero_gate", "ungated"):
            raise ValueError("gradmax initialisation needs a residual block")
        if self.trigger not in TRIGGERS:
            raise ValueError(f"trigger must be in {TRIGGERS}")
        if self.uncertainty_signal not in UNCERTAINTY_SIGNALS:
            raise ValueError(f"uncertainty_signal must be in {UNCERTAINTY_SIGNALS}")
        if self.verifier_policy not in VERIFIER_POLICIES:
            raise ValueError(f"verifier_policy must be in {VERIFIER_POLICIES}")
        if self.enable_expansion and self.trigger == "controller":
            if self.uncertainty_signal == "none" and not self.use_drift:
                raise ValueError("the detector needs at least one of BALD/entropy or CKA drift")
        if self.tau_high <= self.tau_low:
            raise ValueError("hysteresis needs tau_high > tau_low")
        if not 0.0 < self.probe_val_fraction < 1.0:
            raise ValueError("probe_val_fraction must be in (0, 1)")
        if self.probe_steps < 1 or self.growth_width < 1:
            raise ValueError("probe_steps and growth_width must be >= 1")
        if self.probe_recent_limit < 2 or self.probe_replay_limit < 2:
            raise ValueError("probe pools need at least 2 samples")
        if min(self.probe_new_weight, self.probe_old_weight) < 0 or self.probe_new_weight + self.probe_old_weight <= 0:
            raise ValueError("probe weights must be nonnegative and not both zero")
        if self.probe_old_tolerance < 0:
            raise ValueError("probe_old_tolerance must be >= 0")
        if self.probe_z < 0:
            raise ValueError("probe_z must be >= 0")
        if self.probe_max_steps != 0 and self.probe_max_steps < self.probe_steps:
            raise ValueError("probe_max_steps must be 0 (fixed horizon) or >= probe_steps")
        if self.verifier_policy not in SEQUENTIAL_POLICIES and (self.probe_z != 0 or self.probe_max_steps != 0):
            raise ValueError("probe_z and probe_max_steps are only used by verifier_policy='kappa_z'/'kappa_adaptive'")
        if self.verifier_policy != "kappa_adaptive" and (
                self.probe_horizon_step != 0 or self.probe_progress_tol != 0.0 or self.probe_patience != 1):
            raise ValueError("probe_horizon_step, probe_progress_tol and probe_patience are only used by "
                             "verifier_policy='kappa_adaptive'")
        if self.verifier_policy == "kappa_adaptive":
            if self.probe_horizon_step < 1:
                raise ValueError("kappa_adaptive needs probe_horizon_step >= 1")
            if self.probe_max_steps <= self.probe_steps:
                raise ValueError("kappa_adaptive needs probe_max_steps > probe_steps (the cap of the horizon)")
            if self.probe_patience < 1 or self.probe_progress_tol < 0:
                raise ValueError("kappa_adaptive needs probe_patience >= 1 and probe_progress_tol >= 0")
        if self.consolidation_steps < 1 or self.adaptation_steps < 0:
            raise ValueError("consolidation_steps >= 1 and adaptation_steps >= 0 are required")
        if self.trigger == "schedule" and any(s <= 0 for s in self.schedule_steps):
            raise ValueError("schedule_steps must be positive")
        if self.verifier_policy == "random_exact" and self.trigger == "controller" and self.enable_expansion:
            if self.random_n_accept is None or self.random_n_proposals is None:
                raise ValueError("random_exact needs random_n_accept and random_n_proposals")
        if self.verifier_policy == "random_bernoulli" and self.trigger == "controller" and self.enable_expansion:
            if self.random_p is None:
                raise ValueError("random_bernoulli needs random_p")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NEAXConfig":
        """Rebuild a config from ``to_dict()``/JSON output (lists become tuples, unknown keys error)."""
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise KeyError(f"unknown config keys: {sorted(extra)}")
        kw = dict(d)
        if "schedule_steps" in kw and kw["schedule_steps"] is not None:
            kw["schedule_steps"] = tuple(int(s) for s in kw["schedule_steps"])
        return cls(**kw)

    def with_(self, **overrides) -> "NEAXConfig":
        return replace(self, **overrides).validate()


def make_config(**overrides) -> NEAXConfig:
    """``NEAXConfig`` with overrides, validated."""
    return replace(NEAXConfig(), **overrides).validate()

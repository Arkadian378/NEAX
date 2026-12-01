"""Registry of the compared methods and controls (torch-free).

A method is a small, auditable recipe: *which learner family* runs it and *which config overrides*
it applies on top of the benchmark's common configuration. Every method of one table is run by the
same code path, with the same optimiser, batch size, epochs, replay buffer and seeds; the only
differences are the ones written here.

Families
--------
``internal``  :class:`neax.trainer.NEAXTrainer` (covers Naive, Replay, static nets, NEAX and all
              growth controls: the controller, the acceptance policy, the schedule and the block
              variant are config options of this one class)
``der``       :class:`neax.baselines.DERTrainer`, an in-house Dark Experience Replay / DER++ on the
              *same* online reservoir (logits stored at insertion time)
``adapter``   :class:`neax.baselines.AdaptedGrowthTrainer` (DEN-style / DER-expand-style compact
              adaptations; NOT the original algorithms)
``native``    Avalanche strategies (EWC, LwF, and the Avalanche versions of DER/DER++ used in the
              first preprint). Different training loop and memory dynamics; reference rows only.

Methods that need the NEAX run of the *same seed* (``anchor=True``) are executed after it: the
anchor supplies the final parameter count (static nets of NEAX's final size), the number of
expansions (count-matched controls) or the proposal/acceptance counts (random acceptance).
``anchor_method`` names that run: ``neax`` for the controls of the paper, ``neax_kz`` for the controls of
the evidence-based verifier (verifier v2), so every control is matched to the method it is compared with.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from . import arch


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str
    doc: str
    overrides: Mapping[str, Any] = field(default_factory=dict)
    anchor: bool = False
    anchor_method: str = "neax"  # which method's run of the same seed supplies the matching quantities
    follows: str = ""           # config-file 'methods' section of another method applied before the method's own
    derive: str = ""            # how the anchor result is used, see ``derive_overrides``
    schedule: str = "none"      # "none" | "even_fixed" | "even_matched" | "random_matched"
    schedule_count: int = 3     # used by "even_fixed"
    large: bool = False         # uses the benchmark's "large" width (static_large)


_NO_GROWTH = {"enable_expansion": False}
_SCHEDULED = {"trigger": "schedule", "verifier_policy": "always"}   # verifier unused when scheduled
# verifier v2 (docs/VERIFIER_V2.md): accept iff kappa - z*SE > min_gain, probe continued 40 -> 80 -> 160 while
# unresolved. z and min_gain below are only the untuned starting point; tune.py --groups kz selects them.
_KZ = {"verifier_policy": "kappa_z", "probe_z": 1.0, "probe_min_gain": 0.0, "probe_max_steps": 160}
# adaptive-horizon verifier (docs/VERIFIER_ADAPTIVE.md): horizon 40 -> 60 -> ... -> 200 while kappa keeps growing,
# accept when kappa - z*SE > min_gain, reject on saturation or at the cap. z and min_gain are the untuned starting
# point; tune.py --groups adaptive selects them on the development split.
_ADAPTIVE = {"verifier_policy": "kappa_adaptive", "probe_z": 1.0, "probe_min_gain": 0.0, "probe_steps": 40,
             "probe_horizon_step": 20, "probe_max_steps": 200, "probe_progress_tol": 0.0, "probe_patience": 1}

METHODS: Dict[str, MethodSpec] = {m.name: m for m in [
    # ---------------------------------------------------------------- non-growing baselines
    MethodSpec("naive", "internal", "Fine-tuning on the stream, no replay.",
               {**_NO_GROWTH, "lambda_replay": 0.0, "memory_size": 0}),
    MethodSpec("replay", "internal", "Online reservoir replay, fixed capacity (lambda_replay from the config).",
               _NO_GROWTH),
    MethodSpec("replay_lam1", "internal", "Replay with lambda_replay = 1 (the replay weight of the first preprint).",
               {**_NO_GROWTH, "lambda_replay": 1.0}),
    MethodSpec("static_large", "internal", "Replay with a 3x wider static network (width multiplier 1.0).",
               _NO_GROWTH, large=True),
    # static networks with the parameter count NEAX reached at the end of the SAME seed
    MethodSpec("static_final_uniform", "internal",
               "Replay, static net sized to NEAX's final parameters (stage width and feature size scaled together).",
               _NO_GROWTH, anchor=True, derive="static_uniform"),
    MethodSpec("static_final_channels", "internal",
               "Replay, static net sized to NEAX's final parameters (wider conv stages / first layer).",
               _NO_GROWTH, anchor=True, derive="static_channels"),
    MethodSpec("static_final_feat", "internal",
               "Replay, static net sized to NEAX's final parameters (wider feature layer).",
               _NO_GROWTH, anchor=True, derive="static_feat"),

    # ------------------------------------------------------------------------------ NEAX
    MethodSpec("neax", "internal", "Detect -> kappa verifier -> budget -> grow (zero-output block, m = 8).", {}),
    MethodSpec("neax_gain0", "internal", "NEAX with acceptance threshold lambda_1 = 0 instead of -0.01.",
               {"probe_min_gain": 0.0}),
    MethodSpec("neax_gain_pos", "internal", "NEAX with acceptance threshold lambda_1 = +0.01.",
               {"probe_min_gain": 0.01}),
    MethodSpec("neax_no_dedup", "internal",
               "NEAX with the probe pools of the first preprint (replay pool may contain the recent samples).",
               {"probe_dedup_sources": False}),
    MethodSpec("neax_zero_gate", "internal", "NEAX with a zero-gate residual block (gate initialised at 0).",
               {"block_variant": "zero_gate"}),
    MethodSpec("neax_gradmax", "internal",
               "NEAX with a GradMax-style data-dependent fan-in initialisation (fan-out still zero).",
               {"block_init": "gradmax"}),

    # ------------------------------------------------ verifier v2 (evidence-based acceptance)
    MethodSpec("neax_kz", "internal",
               "NEAX with the evidence-based verifier: accept iff kappa - z*SE > min_gain, probe horizon "
               "40 -> 80 -> 160 while unresolved (unresolved = reject).", _KZ),
    MethodSpec("neax_kz_fixed", "internal",
               "As neax_kz but with the fixed horizon of the paper (isolates the z-rule from the longer probe).",
               {**_KZ, "probe_max_steps": 0}, follows="neax_kz"),
    MethodSpec("neax_kz_wide", "internal",
               "As neax_kz with wider validation pools (up to 1024 recent / 1000 replay samples instead of 256).",
               {**_KZ, "probe_recent_limit": 1024, "probe_replay_limit": 1000}, follows="neax_kz"),
    MethodSpec("kz_random_exact", "internal",
               "Detector + RANDOM acceptance with exactly the number of expansions of neax_kz (same seed).",
               {"verifier_policy": "random_exact"}, anchor=True, anchor_method="neax_kz", derive="random_exact"),
    MethodSpec("kz_static_final_channels", "internal",
               "Replay, static net sized to neax_kz's final parameters (wider conv stages / first layer).",
               _NO_GROWTH, anchor=True, anchor_method="neax_kz", derive="static_channels", follows="replay"),
    MethodSpec("kz_static_final_feat", "internal",
               "Replay, static net sized to neax_kz's final parameters (wider feature layer).",
               _NO_GROWTH, anchor=True, anchor_method="neax_kz", derive="static_feat", follows="replay"),

    # ------------------------------------- adaptive-horizon verifier (MCTS-inspired progressive probe)
    MethodSpec("neax_adaptive", "internal",
               "NEAX with the adaptive-horizon verifier: probe extended 40 -> 60 -> ... -> 200 updates while kappa "
               "keeps growing; accept iff kappa - z*SE > min_gain, reject on saturation or at the cap.", _ADAPTIVE),
    MethodSpec("neax_adaptive_z0", "internal",
               "As neax_adaptive with z = 0 (point estimate must clear min_gain): isolates the interval from the "
               "progressive horizon (untuned: it does not inherit the tuned z).", {**_ADAPTIVE, "probe_z": 0.0}),
    MethodSpec("neax_adaptive_iddedup", "internal",
               "As neax_adaptive with probe pools made disjoint by image identity (no augmented copy of a recent "
               "image in the replay pool).", {**_ADAPTIVE, "probe_dedup_by_id": True}, follows="neax_adaptive"),
    MethodSpec("adaptive_random_exact", "internal",
               "Detector + RANDOM acceptance with exactly the number of expansions of neax_adaptive (same seed).",
               {"verifier_policy": "random_exact"}, anchor=True, anchor_method="neax_adaptive", derive="random_exact"),
    MethodSpec("adaptive_random_matched", "internal",
               "Randomly timed expansions (no detector), count equal to neax_adaptive's (same seed).",
               _SCHEDULED, anchor=True, anchor_method="neax_adaptive", derive="count", schedule="random_matched"),
    MethodSpec("adaptive_static_final_channels", "internal",
               "Replay, static net sized to neax_adaptive's final parameters (wider conv stages / first layer).",
               _NO_GROWTH, anchor=True, anchor_method="neax_adaptive", derive="static_channels", follows="replay"),
    MethodSpec("adaptive_static_final_feat", "internal",
               "Replay, static net sized to neax_adaptive's final parameters (wider feature layer).",
               _NO_GROWTH, anchor=True, anchor_method="neax_adaptive", derive="static_feat", follows="replay"),

    # ----------------------------------------------- controls for the verifier (same detector)
    MethodSpec("neax_detector_only", "internal", "Detector only: every proposal is accepted (no verifier).",
               {"verifier_policy": "always"}),
    MethodSpec("neax_random_exact", "internal",
               "Detector + RANDOM acceptance with exactly the number of expansions of NEAX (same seed).",
               {"verifier_policy": "random_exact"}, anchor=True, derive="random_exact"),
    MethodSpec("neax_random_bernoulli", "internal",
               "Detector + random acceptance with probability equal to NEAX's acceptance rate (same seed).",
               {"verifier_policy": "random_bernoulli"}, anchor=True, derive="random_bernoulli"),

    # ------------------------------------------- calendar controls (same operator and consolidation)
    MethodSpec("scheduled3", "internal",
               "Three expansions at 25/50/75% of the stream, same block and consolidation as NEAX.",
               _SCHEDULED, schedule="even_fixed", schedule_count=3),
    MethodSpec("scheduled_legacy", "internal",
               "Scheduled growth of the first preprint: zero-gate block of width 32, three expansions.",
               {**_SCHEDULED, "block_variant": "zero_gate", "growth_width": 32},
               schedule="even_fixed", schedule_count=3),
    MethodSpec("scheduled_matched", "internal",
               "Evenly spaced expansions, count equal to NEAX's (same seed).",
               _SCHEDULED, anchor=True, derive="count", schedule="even_matched"),
    MethodSpec("random_matched", "internal",
               "Randomly timed expansions, count equal to NEAX's (same seed).",
               _SCHEDULED, anchor=True, derive="count", schedule="random_matched"),
    MethodSpec("headonly_matched", "internal",
               "Extra-compute control: identity block (no new parameters) at evenly spaced steps, count = NEAX's.",
               {**_SCHEDULED, "block_variant": "identity"}, anchor=True, derive="count",
               schedule="even_matched"),

    # ---------------------------------------------------------------- other published baselines
    MethodSpec("der", "der", "Dark Experience Replay (in-house, same reservoir, logits stored at insertion).",
               {**_NO_GROWTH, "der_beta": 0.0}),
    MethodSpec("derpp", "der", "DER++ (in-house): DER plus a CE term on a second replay batch.",
               _NO_GROWTH),
    MethodSpec("den_style", "adapter", "DEN-inspired compact-CNN adaptation (non-canonical)."),
    MethodSpec("der_expand_style", "adapter", "DER-inspired expandable-backbone adaptation (non-canonical)."),
    MethodSpec("ewc", "native", "Avalanche EWC (reference row)."),
    MethodSpec("lwf", "native", "Avalanche LwF (reference row)."),
    MethodSpec("der_native", "native", "Avalanche DER as in the first preprint (buffer filled at experience ends).",
               {"der_alpha": 0.1, "der_beta": 0.0}),
    MethodSpec("derpp_native", "native", "Avalanche DER++ as in the first preprint.",
               {"der_alpha": 0.1, "der_beta": 0.5}),
]}


def get(name: str) -> MethodSpec:
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; known: {sorted(METHODS)}")
    return METHODS[name]


def derive_overrides(spec: MethodSpec, kind: str, n_classes: int, input_shape, width_mult: float,
                     feat_dim: int, anchor_summary: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Config overrides that depend on the anchor (NEAX, same seed) result.

    ``anchor_summary`` is ``result["summary"]`` of the NEAX run. Counts are never invented: if the
    anchor is missing this raises, because silently falling back to a default would break the
    matching the control exists for.
    """
    if not spec.anchor:
        return {}
    if anchor_summary is None:
        raise RuntimeError(f"{spec.name} needs the NEAX run of the same seed (run 'neax' first)")
    d = spec.derive
    if d.startswith("static_"):
        shape = d.split("_", 1)[1]
        target = int(anchor_summary["params_final"])
        dims = arch.match_static(kind, target, n_classes, input_shape, width_mult, feat_dim, shape)
        return {"channels": dims["channels"], "feat": dims["feat"]}
    if d == "count":
        return {"_schedule_count": int(anchor_summary["n_expansions"])}
    if d == "random_exact":
        return {"random_n_accept": int(anchor_summary["n_expansions"]),
                "random_n_proposals": int(anchor_summary["n_proposals"])}
    if d == "random_bernoulli":
        n = int(anchor_summary["n_proposals"])
        return {"random_p": (int(anchor_summary["n_policy_accepted"]) / n) if n > 0 else 0.0}
    raise ValueError(f"unknown derivation {d!r}")

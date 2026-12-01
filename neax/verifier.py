"""Stage II: the matched counterfactual capacity probe.

From the SAME snapshot, two temporary branches train for exactly ``r`` updates on the same data:

    f_fix   the current architecture            (continued optimisation)
    f_grow  the same architecture + one new block (the candidate)

kappa = alpha * kappa_rec + (1 - alpha) * kappa_rep, with kappa_s = CE(f_fix; V_s) - CE(f_grow; V_s)
on held-out validation partitions V_rec (recent stream) and V_rep (reservoir). Both branches share
the classifier and the last backbone stage as trainable parameters, inherit the optimiser moments of
the deployed model, and train with dropout and BatchNorm in eval mode (deterministic, no BN update).

What kappa is, and is not
-------------------------
kappa is a *short-horizon contrast between two optimisation paths*. Because the candidate block
adds parameters to a function that is identical at initialisation, kappa is close to 0 by
construction when the block is zero-output and the horizon is short, and its sign is dominated by
noise in the validation losses unless the capacity deficit is large. The suite therefore records,
next to every kappa, the standard error of the paired per-sample loss difference (``kappa_se``) and
``kappa_z = kappa / kappa_se``; see ``analyze.py --verifier`` and the random-acceptance controls.

Sequential horizon (verifier v2)
--------------------------------
With ``cfg.probe_max_steps > cfg.probe_steps`` the two branches keep training after the first
evaluation at ``r`` updates and are evaluated again at ``2r, 4r, ... , probe_max_steps`` until
``stop_fn(result)`` says the decision is determined (see ``acceptance.KappaZRule.can_stop``; no ``stop_fn``
means "always run to the last horizon"). The
optimisation is deterministic and evaluation never changes the models, so the result at horizon ``h`` is
bit-identical to a fresh probe run with ``probe_steps = h`` and the extra work is only the extra updates.
Without ``probe_max_steps`` (the default) the code path is the fixed-horizon probe of the paper.
With ``cfg.probe_horizon_step > 0`` (adaptive-horizon verifier, ``kappa_adaptive``) the horizons are
``r, r + s, r + 2s, ..., probe_max_steps`` instead of doubling. For sequential probes the traces of kappa, its SE,
kappa_replay and the grown branch's validation losses *so far* are put into the result before ``stop_fn`` is
called, so a stopping rule can look at the progress of the search, not only at the last evaluation.
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .acceptance import probe_checkpoints
from .growth_init import gradmax_fanin
from .utils import eval_mode, per_sample_ce


# ------------------------------------------------------------------------------- data pools
def probe_pools(recent: List[Tuple[torch.Tensor, torch.Tensor]], mem, cfg, t: int,
                recent_ids: Optional[List[torch.Tensor]] = None):
    """Recent / replay pools of the probe, built without touching the memory's RNG.

    recent : the last minibatches (list of (x, y)); only the last ``probe_recent_limit`` samples count.
    replay : ``probe_replay_limit`` reservoir samples drawn with a generator seeded by (seed, t).
    With ``probe_dedup_sources`` exact duplicates of recent samples are removed from the replay pool
    (the reservoir holds the stream, so a held-out recent sample may otherwise be a replay-train
    sample). With ``probe_dedup_by_id`` and stream identifiers (``recent_ids``, one tensor per recent batch, and
    the ids stored in the memory) every reservoir copy of a recent IMAGE is removed, including copies stored in an
    earlier epoch with a different augmentation (the byte-level dedup cannot see those).
    Returns (rx, ry, ox, oy, n_removed).
    """
    mx, my = mem.get_all()
    mids = mem.get_ids() if hasattr(mem, "get_ids") else None
    rid = None
    if recent:
        rx = torch.cat([b[0] for b in recent], dim=0)
        ry = torch.cat([b[1] for b in recent], dim=0)
        if recent_ids is not None and len(recent_ids) == len(recent):
            rid = torch.cat([i.to(rx.device) for i in recent_ids], dim=0)
        if len(rx) > cfg.probe_recent_limit:
            rx, ry = rx[-cfg.probe_recent_limit:], ry[-cfg.probe_recent_limit:]
            rid = rid[-cfg.probe_recent_limit:] if rid is not None else None
    else:
        rx, ry = mx[:0], my[:0]

    n = min(int(cfg.probe_replay_limit), len(mx))
    if n > 0:
        g = torch.Generator(device="cpu").manual_seed(int(cfg.seed + 1009 * t + 17))
        idx = torch.randperm(len(mx), generator=g)[:n].to(mx.device)
        ox, oy = mx[idx], my[idx]
        oid = mids[idx] if mids is not None else None
    else:
        ox, oy = mx[:0], my[:0]
        oid = None

    removed = 0
    use_ids = (getattr(cfg, "probe_dedup_by_id", False) and rid is not None and oid is not None
               and bool((rid >= 0).all()) and len(ox) > 0)
    if use_ids:
        keep_mask = ~torch.isin(oid, rid.to(oid.device)) | (oid < 0)
        removed = int((~keep_mask).sum())
        ox, oy = ox[keep_mask], oy[keep_mask]
    if cfg.probe_dedup_sources and len(rx) and len(ox):      # exact byte duplicates (also after the id dedup)
        def digests(x):
            a = x.detach().contiguous().cpu().numpy()
            return [hashlib.blake2b(a[i].tobytes(), digest_size=16).digest() for i in range(len(a))]
        seen = set(digests(rx))
        keep = [i for i, h in enumerate(digests(ox)) if h not in seen]
        removed += len(ox) - len(keep)
        if keep:
            ii = torch.as_tensor(keep, dtype=torch.long, device=ox.device)
            ox, oy = ox[ii], oy[ii]
        else:
            ox, oy = ox[:0], oy[:0]
    return rx, ry, ox, oy, removed


def split_source(x: torch.Tensor, y: torch.Tensor, val_fraction: float, seed: int):
    """Deterministic source-local train/validation split (at least one item on each side if n >= 2)."""
    n = len(x)
    if n <= 1:
        return (x, y), (x, y)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(n, generator=g).to(x.device)
    n_val = min(n - 1, max(1, int(round(n * float(val_fraction)))))
    va, tr = perm[:n_val], perm[n_val:]
    return (x[tr], y[tr]), (x[va], y[va])


# ------------------------------------------------------------------------ optimiser moments
def _copy_optimizer_state(src_model, src_opt, dst_model, dst_opt) -> None:
    """Copy Adam/SGD moments of the parameters that both models share (matched by name).

    Candidate-only parameters start with an empty state, so both branches begin from the same
    snapshot *and* the same optimiser history on every shared parameter.
    """
    if src_opt is None:
        return
    src = dict(src_model.named_parameters())
    in_opt = {p for g in dst_opt.param_groups for p in g["params"]}
    for name, p in dst_model.named_parameters():
        sp = src.get(name)
        if p not in in_opt or sp is None or sp not in src_opt.state:
            continue
        copied = {}
        for k, v in src_opt.state[sp].items():
            if torch.is_tensor(v):
                # both models live on the same device: clone in place (a 0-d 'step' tensor must stay where
                # the optimiser created it, i.e. on the CPU for the default non-capturable Adam)
                if v.ndim == 0 or tuple(v.shape) == tuple(p.shape):
                    copied[k] = v.detach().clone()
            else:
                copied[k] = copy.deepcopy(v)
        if copied:
            dst_opt.state[p] = copied


def _se(d: torch.Tensor) -> float:
    """Standard error of the mean of per-sample differences (nan if fewer than 2 samples)."""
    n = len(d)
    return float(d.std(unbiased=True) / math.sqrt(n)) if n >= 2 else float("nan")


# ------------------------------------------------------------------------------- the probe
def counterfactual_probe(model, block, rx, ry, ox, oy, cfg, source_optimizer=None, seed: int = 0,
                         gradmax: bool = False,
                         stop_fn: Optional[Callable[[Dict], bool]] = None) -> Dict[str, float]:
    """Run the matched probe and return kappa, its parts and diagnostics. ``model`` is not modified.

    ``stop_fn`` (only relevant when ``cfg.probe_max_steps > cfg.probe_steps``) is called with the result at each
    horizon before the last and returns True when the decision is already determined; without it the probe always
    runs to ``probe_max_steps``. ``result["steps"]`` is the number of updates actually run by each branch.
    """
    if len(rx) == 0 and len(ox) == 0:
        raise ValueError("the probe needs recent and/or replay samples")
    (rn_x, rn_y), (rv_x, rv_y) = split_source(rx, ry, cfg.probe_val_fraction, seed + 11)
    (on_x, on_y), (ov_x, ov_y) = split_source(ox, oy, cfg.probe_val_fraction, seed + 29)

    base = copy.deepcopy(model)
    grow = copy.deepcopy(model)
    block = copy.deepcopy(block).to(next(grow.parameters()).device)
    if gradmax:                                              # data-dependent fan-in on TRAIN data only
        tx = torch.cat([t for t in (rn_x, on_x) if len(t)], dim=0)
        ty = torch.cat([t for t in (rn_y, on_y) if len(t)], dim=0)
        gradmax_fanin(grow, block, tx, ty)
    grow.add_block(block)

    # deterministic short optimisation: dropout and BatchNorm statistics are frozen, gradients flow
    for m in (base, grow):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        for p in m.head.parameters():
            p.requires_grad_(True)
        stages = m.backbone.stages()
        r = max(0, min(int(cfg.probe_unfreeze_last), len(stages)))
        for st in (stages[-r:] if r > 0 else []):
            for p in st.parameters():
                p.requires_grad_(True)
    for p in block.parameters():
        p.requires_grad_(True)

    lr = cfg.probe_lr or cfg.lr_new

    def make_opt(m):
        params = [p for p in m.parameters() if p.requires_grad]
        if cfg.optimizer == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9)
        return torch.optim.Adam(params, lr=lr)

    opt_b, opt_g = make_opt(base), make_opt(grow)
    if cfg.probe_preserve_optimizer_state:
        _copy_optimizer_state(model, source_optimizer, base, opt_b)
        _copy_optimizer_state(model, source_optimizer, grow, opt_g)

    def train_loss(m):
        parts = []
        if len(rn_x):
            parts.append(F.cross_entropy(m(rn_x), rn_y))
        if len(on_x):
            parts.append(float(cfg.lambda_replay) * F.cross_entropy(m(on_x), on_y))
        return sum(parts)

    ce0_rec = per_sample_ce(model, rv_x, rv_y) if len(rv_x) else rv_x.new_zeros(0)
    ce0_rep = per_sample_ce(model, ov_x, ov_y) if len(ov_x) else ov_x.new_zeros(0)

    def evaluate(done: int) -> Dict[str, float]:
        """kappa and its parts after ``done`` updates of both branches (does not modify any model)."""
        out: Dict[str, float] = {}
        gains = {}
        for tag, vx, vy, ce0 in (("recent", rv_x, rv_y, ce0_rec), ("replay", ov_x, ov_y, ce0_rep)):
            if len(vx) == 0:
                gains[tag] = None
                continue
            cb, cg = per_sample_ce(base, vx, vy), per_sample_ce(grow, vx, vy)
            gains[tag] = (cb - cg)
            out[f"loss0_{tag}"] = float(ce0.mean())
            out[f"loss_fix_{tag}"] = float(cb.mean())
            out[f"loss_grow_{tag}"] = float(cg.mean())
            out[f"n_val_{tag}"] = int(len(vx))
        out["n_train_recent"] = int(len(rn_x))
        out["n_train_replay"] = int(len(on_x))

        wr = float(cfg.probe_new_weight) if gains["recent"] is not None else 0.0
        wo = float(cfg.probe_old_weight) if gains["replay"] is not None else 0.0
        z = wr + wo
        if z <= 0:
            raise ValueError("the probe has no validation source")
        wr, wo = wr / z, wo / z
        kr = float(gains["recent"].mean()) if wr > 0 else 0.0
        ko = float(gains["replay"].mean()) if wo > 0 else 0.0
        se_r = _se(gains["recent"]) if wr > 0 else 0.0
        se_o = _se(gains["replay"]) if wo > 0 else 0.0
        kappa = wr * kr + wo * ko
        se = (math.sqrt((wr * se_r) ** 2 + (wo * se_o) ** 2)
              if not (math.isnan(se_r) or math.isnan(se_o)) else float("nan"))
        out.update({
            "kappa": float(kappa), "kappa_recent": kr, "kappa_replay": ko,
            "kappa_se": float(se), "kappa_recent_se": float(se_r), "kappa_replay_se": float(se_o),
            "kappa_z": float(kappa / se) if se and not math.isnan(se) and se > 0 else float("nan"),
            "weight_recent": wr, "weight_replay": wo, "steps": int(done),
        })
        return out

    horizons = probe_checkpoints(int(cfg.probe_steps), int(getattr(cfg, "probe_max_steps", 0)),
                                 int(getattr(cfg, "probe_horizon_step", 0)))
    done = 0
    trace: List[Dict[str, float]] = []
    out: Dict[str, float] = {}
    for hi, horizon in enumerate(horizons):
        while done < horizon:
            for m, opt in ((base, opt_b), (grow, opt_g)):
                loss = train_loss(m)
                opt.zero_grad()
                loss.backward()
                opt.step()
            done += 1
        out = evaluate(done)
        lg = [out.get(f"loss_grow_{s}") for s in ("recent", "replay")]
        lf = [out.get(f"loss_fix_{s}") for s in ("recent", "replay")]
        trace.append({"steps": done, "kappa": out["kappa"], "kappa_se": out["kappa_se"],
                      "kappa_replay": out["kappa_replay"],
                      "loss_grow": float(sum(v for v in lg if v is not None)),
                      "loss_fix": float(sum(v for v in lf if v is not None))})
        if len(horizons) > 1:                      # only recorded when the horizon is sequential
            out["horizons"] = [t["steps"] for t in trace]
            out["kappa_trace"] = [t["kappa"] for t in trace]
            out["se_trace"] = [t["kappa_se"] for t in trace]
            out["kappa_replay_trace"] = [t["kappa_replay"] for t in trace]
            out["loss_grow_trace"] = [t["loss_grow"] for t in trace]
            out["loss_fix_trace"] = [t["loss_fix"] for t in trace]
            out["max_steps"] = int(horizons[-1])
        if hi == len(horizons) - 1 or (stop_fn is not None and stop_fn(out)):
            break
    return out

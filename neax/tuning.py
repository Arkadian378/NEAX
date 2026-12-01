"""Hyper-parameter selection on a DEVELOPMENT split (torch-free logic; ``tune.py`` is the CLI).

Protocol
--------
* Data: a stratified 10% hold-out of the TRAINING set of Split CIFAR-100 with the width-0.25 network and
  P_max = 30,000 (the development setting of Appendix A.2 of the paper; ``--benchmark cifar100_w050`` tunes on
  the main benchmark instead). The official test data are never used for selection.
* Seeds: 30-32 (``protocol.TUNING_SEEDS``), disjoint from the reporting seeds 0-9.
* One selection criterion for every method, the utility of the first preprint::

      S = 0.5 * final_acc + 0.5 * average_acc - 0.2 * forgetting - 0.1 * params_final / P_max

  (accuracies in %). The size term only matters between candidates that end at different sizes.
* Candidate grids: NEAX 18 predeclared candidates (``configs/neax_candidates.json``), Replay 4,
  DER 4, DER++ 6. The budgets are NOT equal and the report says so; the baselines' grids cover the
  hyper-parameters their authors tune (replay weight, alpha, beta).
* Group ``kz`` (verifier v2, ``docs/VERIFIER_V2.md``): the legacy-equivalent rule plus 9 (z, min_gain) pairs of the
  evidence-based rule with the sequential probe. It inherits the NEAX recipe already selected in ``configs/tuned.json``
  (section ``all``), so it must be tuned AFTER ``neax``, in a separate invocation of ``tune.py``.
* Outputs: ``configs/tuned.json`` (read by ``--config``; new selections are MERGED into an existing file, groups
  that were not re-tuned keep their previous selection) and a leaderboard per group.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import NEAXConfig
from .protocol import TUNING_SEEDS, get_benchmark
from .results import iter_results, load_json

TUNING_BENCHMARK = "cifar100_w025"       # as in Appendix A.2 of the paper: width 0.25, P_max = 30,000
DEV_FRACTION = 0.1
GROUPS = ("replay", "der", "derpp", "neax", "kz", "adaptive")
DEFAULT_GROUPS = ("replay", "der", "derpp", "neax")      # 'kz'/'adaptive' need the NEAX recipe: separate runs
RECIPE_GROUPS = ("kz", "adaptive")                      # verifier groups that inherit the selected NEAX recipe
# methods that are 'Replay on a different network' and therefore follow the tuned Replay weight
REPLAY_FAMILY = ("replay", "static_large", "static_final_uniform", "static_final_channels", "static_final_feat")
# (kz_static_final_* follow the 'replay' section and neax_kz_fixed / neax_kz_wide follow 'neax_kz' through
#  MethodSpec.follows, so tuned files written before verifier v2 keep working.)
KZ_LEGACY = "legacy_equivalent"
# options that are part of the PROTOCOL or the architecture, never tuned per method
PROTOCOL_KEYS = ("memory_size", "backbone", "backbone_width_mult", "channels", "feat", "feat_dim", "device", "seed",
                 "optimizer", "lr", "replay_batch", "trigger", "schedule_steps", "enable_expansion",
                 "verifier_policy", "max_params", "max_flops", "block_variant", "block_init")


def utility(metrics: Dict, summary: Dict, max_params: float) -> float:
    fin, auc, forget = (100.0 * float(metrics[k]) for k in ("final_accuracy", "average_accuracy", "forgetting"))
    return 0.5 * fin + 0.5 * auc - 0.2 * forget - 0.1 * float(summary["params_final"]) / float(max_params)


# ------------------------------------------------------------------------------- candidates
def baseline_grids() -> Dict[str, Dict[str, Dict]]:
    return {
        "replay": {f"lambda{v}": {"lambda_replay": v} for v in (0.5, 1.0, 2.0, 4.0)},
        "der": {f"alpha{a}": {"der_alpha": a} for a in (0.1, 0.3, 0.5, 1.0)},
        "derpp": {f"alpha{a}_beta{b}": {"der_alpha": a, "der_beta": b} for a in (0.1, 0.3, 0.5) for b in (0.5, 1.0)},
    }


def load_neax_candidates(path) -> Dict[str, Dict]:
    """Read and validate ``configs/neax_candidates.json``."""
    obj = load_json(path)
    cands = obj.get("candidates")
    if not isinstance(cands, dict) or "default" not in cands or cands["default"] != {}:
        raise ValueError("the candidate file must contain 'default': {} (the untouched default configuration)")
    base = NEAXConfig()
    fields = set(base.to_dict())
    for name, ov in cands.items():
        if not name or "/" in name or "\\" in name:
            raise ValueError(f"unsafe candidate name {name!r}")
        bad = sorted(set(ov) - fields)
        if bad:
            raise ValueError(f"candidate {name}: unknown option(s) {bad}")
        forbidden = sorted(set(ov) & set(PROTOCOL_KEYS))
        if forbidden:
            raise ValueError(f"candidate {name}: {forbidden} belong to the protocol, not to the tuned recipe")
        base.with_(**ov).validate()
    return cands


def kz_grid() -> Dict[str, Dict]:
    """Candidates of the evidence-based verifier. The first one is the paper's rule written as ``kappa_z``
    (z = 0, fixed horizon, threshold -0.01): it must reproduce ``neax`` and anchors the comparison."""
    g: Dict[str, Dict] = {KZ_LEGACY: {"probe_z": 0.0, "probe_min_gain": -0.01, "probe_max_steps": 0}}
    for z in (0.5, 1.0, 2.0):
        for d in (0.0, 0.005, 0.01):
            g[f"z{z}_gain{d}"] = {"probe_z": z, "probe_min_gain": d}
    return g


def adaptive_grid() -> Dict[str, Dict]:
    """Candidates of the adaptive-horizon verifier (z, min_gain, cap). The first one is the reference: z = 0,
    min_gain = -0.01 (the paper's threshold) with the progressive horizon, i.e. "the paper's rule + longer probes"."""
    g: Dict[str, Dict] = {"paper_threshold": {"probe_z": 0.0, "probe_min_gain": -0.01}}
    for z in (0.5, 1.0, 2.0):
        for d in (0.0, 0.005):
            g[f"z{z}_gain{d}"] = {"probe_z": z, "probe_min_gain": d}
    g["z1.0_gain0.0_cap120"] = {"probe_z": 1.0, "probe_min_gain": 0.0, "probe_max_steps": 120}
    g["z1.0_gain0.0_patience2"] = {"probe_z": 1.0, "probe_min_gain": 0.0, "probe_patience": 2}
    return g


def grids(neax_candidates: Dict[str, Dict]) -> Dict[str, Dict[str, Dict]]:
    g = baseline_grids()
    g["neax"] = dict(neax_candidates)
    g["kz"] = kz_grid()
    g["adaptive"] = adaptive_grid()
    return g


def method_of(group: str) -> str:
    """The method used to evaluate a group."""
    return {"kz": "neax_kz", "adaptive": "neax_adaptive"}.get(group, group)


def recipe_of(tuned: Optional[Dict]) -> Dict:
    """The NEAX recipe (section ``all``) of a tuned-config dict; ``{}`` when there is none."""
    return dict((tuned or {}).get("all", {}))


def config_file_for(group: str, overrides: Dict, recipe: Optional[Dict] = None) -> Dict:
    """The ``--config`` JSON that evaluates one candidate of one group.

    ``recipe`` (kz only) is the selected NEAX recipe, applied to every method of the run like in the reporting runs.
    """
    if group == "neax":
        return {"all": dict(overrides)}
    if group in RECIPE_GROUPS:
        return {"all": dict(recipe or {}), "methods": {method_of(group): dict(overrides)}}
    return {"methods": {method_of(group): dict(overrides)}}


# ------------------------------------------------------------------------------- collecting
def collect(group_dir, group: str, candidates: Iterable[str], seeds: Sequence[int] = TUNING_SEEDS,
            benchmark: str = TUNING_BENCHMARK) -> Dict[str, Dict[int, Dict]]:
    """results[candidate][seed] -> result dict. Raises if a result was NOT produced on the dev split."""
    out: Dict[str, Dict[int, Dict]] = {}
    for cand in candidates:
        rs = {}
        for r in iter_results(Path(group_dir) / cand, benchmark):
            if r["method"] != method_of(group) or int(r["seed"]) not in seeds:
                continue
            if not (r.get("protocol") or {}).get("dev_fraction"):
                raise ValueError(f"{r['_path']} was not produced on the development split; "
                                 "never select hyper-parameters on test data")
            rs[int(r["seed"])] = r
        out[cand] = rs
    return out


def missing(results: Dict[str, Dict[int, Dict]], seeds: Sequence[int] = TUNING_SEEDS) -> List[str]:
    return [f"{c}/seed{s}" for c, rs in results.items() for s in seeds if s not in rs]


def leaderboard(results: Dict[str, Dict[int, Dict]], max_params: float, reference: str) -> pd.DataFrame:
    """One row per candidate, sorted by (-score, params, name); deltas are paired by seed vs ``reference``."""
    scores = {c: {s: utility(r["metrics"], r["summary"], max_params) for s, r in rs.items()}
              for c, rs in results.items() if rs}
    ref = scores.get(reference, {})
    rows = []
    for c, rs in results.items():
        if not rs:
            continue
        seeds = sorted(rs)
        d = [scores[c][s] - ref[s] for s in seeds if s in ref]
        rows.append({
            "candidate": c, "seeds": len(seeds),
            "score": float(np.mean([scores[c][s] for s in seeds])),
            "score_sd": float(np.std([scores[c][s] for s in seeds], ddof=1)) if len(seeds) > 1 else float("nan"),
            "delta_vs_" + reference: float(np.mean(d)) if d else float("nan"),
            "seed_wins_vs_" + reference: int(sum(x > 0 for x in d)) if d else 0,
            "final_acc": 100 * float(np.mean([rs[s]["metrics"]["final_accuracy"] for s in seeds])),
            "avg_acc": 100 * float(np.mean([rs[s]["metrics"]["average_accuracy"] for s in seeds])),
            "forgetting": 100 * float(np.mean([rs[s]["metrics"]["forgetting"] for s in seeds])),
            "expansions": float(np.mean([rs[s]["summary"].get("n_expansions") or 0 for s in seeds])),
            "params": float(np.mean([rs[s]["summary"]["params_final"] for s in seeds])),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["score", "params", "candidate"], ascending=[False, True, True]).reset_index(drop=True)


# ------------------------------------------------------------------------------- tuned.json
def tuned_config(selection: Dict[str, Dict], note: str = "") -> Dict:
    """Assemble the file read by ``--config`` from the selected overrides of each group.

    * ``neax`` -> section 'all' (the NEAX recipe is shared by every growth variant and control);
    * ``replay`` -> every 'Replay on another network' method (static_large, static_final_*);
    * ``der`` / ``derpp`` -> the in-house DER / DER++ rows;
    * ``kz`` -> ``neax_kz`` (the variants ``neax_kz_fixed`` / ``neax_kz_wide`` follow it, see ``MethodSpec.follows``).
    """
    out: Dict = {"note": note, "all": {}, "methods": {}}
    for group, ov in selection.items():
        if group == "neax":
            out["all"].update(ov)
        elif group == "replay":
            for m in REPLAY_FAMILY:
                out["methods"].setdefault(m, {}).update(ov)
        else:
            out["methods"].setdefault(method_of(group), {}).update(ov)
    if not out["all"]:
        del out["all"]
    return out


def touched_methods(groups: Iterable[str]) -> List[str]:
    """Entries of the ``methods`` section that the selection of ``groups`` writes."""
    out: List[str] = []
    for g in groups:
        out += list(REPLAY_FAMILY) if g == "replay" else [] if g == "neax" else [method_of(g)]
    return out


def merge_tuned(existing: Optional[Dict], selection: Dict[str, Dict], note: str = "") -> Dict:
    """``tuned_config(selection)`` merged into an existing tuned file.

    Groups in ``selection`` REPLACE their previous entries (a re-tuned group that now selects the defaults must not
    keep stale overrides); every other entry of ``existing`` is preserved, so ``--groups kz`` does not erase the
    Replay / DER / NEAX selections made earlier.
    """
    existing = existing or {}
    new = tuned_config(selection, note)
    out: Dict = {"note": note or existing.get("note", ""), "all": {}, "methods": {}}
    if "neax" not in selection:
        out["all"] = dict(existing.get("all", {}))
    out["all"].update(new.get("all", {}))
    touched = set(touched_methods(selection))
    for m, ov in existing.get("methods", {}).items():
        if m not in touched:
            out["methods"][m] = dict(ov)
    out["methods"].update(new["methods"])
    if existing.get("benchmarks"):
        out["benchmarks"] = existing["benchmarks"]
    if not out["all"]:
        del out["all"]
    return out


def max_params_of(benchmark: str = TUNING_BENCHMARK) -> int:
    return get_benchmark(benchmark).budget()

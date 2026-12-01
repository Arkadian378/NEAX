# NEAX — counterfactual capacity verification for adaptive neural expansion

Code for *NEAX: Counterfactual Capacity Verification for Adaptive Neural Expansion in Continual Learning*
(Ottiglio & Scardapane), reorganised for the revision of the preprint: one common protocol for every method,
controls that isolate what the verifier contributes, paired statistics, and a suite that runs every experiment
requested in the review (`docs/EXPERIMENTS.md`).

> **Version 2.1** (December 2026): full code review run with PyTorch on CPU (155 tests pass, synthetic smoke pipeline
> passes), opt-in id-based probe dedup, matching tables for the count-matched controls, adaptive-horizon verifier. See
> `docs/FIXES.md` §G. Results computed with 2.0 keep their fingerprints.
>
> **Status of 2.0.** This is a rewrite of the previous suite, written without access to PyTorch. What *was* run: 96 torch-free
> tests (architecture/parameter arithmetic, schedules, acceptance policies, detector state machine, metrics,
> statistics, configuration resolution, run fingerprints, analysis and tuning logic, suite command construction),
> byte-compilation, and a static consistency checker (`scripts/check_static.py`: undefined names, imports, call
> signatures, config fields). What was **not** run: everything that imports `torch` or Avalanche — models, trainer,
> verifier, consolidation, data, runners — and the PyTorch tests in `tests/test_torch_*.py`.
> **Run `python scripts/pipeline.py smoke` before anything else**; if a test fails, the failure message points at the
> function.

## Quick start

Works the same on Windows (PowerShell), macOS and Linux — no bash needed. Activate your virtual environment first.

```bash
pip install -r requirements.txt
python scripts/pipeline.py smoke      # static checks, tests, a synthetic end-to-end run of every method, tuning, analysis
python scripts/pipeline.py tune       # development-split selection -> configs/tuned.json   (docs/EXPERIMENTS.md, point 2)
python scripts/pipeline.py main       # main table, 10 seeds
python scripts/pipeline.py review     # the professor's experiments e1..e5 + width sweep
python scripts/pipeline.py tune_kz    # evidence-based verifier (docs/VERIFIER_V2.md): (z, min_gain) on the dev split, after tune
python scripts/pipeline.py verifier2  # experiment e6: the evidence-based verifier vs neax / gain_pos / random / static
python scripts/pipeline.py tune_adaptive  # adaptive-horizon verifier (docs/VERIFIER_ADAPTIVE.md): (z, min_gain, cap)
python scripts/pipeline.py adaptive   # experiment e7: adaptive-horizon verifier vs neax / random / static
python scripts/pipeline.py analyze    # analysis/report.md, CSV/LaTeX tables, forest and Pareto plots
python scripts/pipeline.py all        # tune -> tune_kz -> main -> review -> verifier2 -> analyze
```

Options: `--device auto|cpu|cuda|cuda:1`, `--seeds 0-9`, `--out results`, `--config <file>`, `--dry-run` (print the commands);
anything else is forwarded (`python scripts/pipeline.py review --skip-native`). On Linux/macOS the `scripts/*.sh` files are
thin wrappers around the same launcher and read the environment variables `DEVICE`, `SEEDS`, `OUT`, `CONFIG`, `PYTHON`.
`CONFIG` (default: `configs/tuned.json` if it exists). Everything is resumable.

## The method in one paragraph

A stream of minibatches updates a compact network with an online replay loss
(`CE(current) + λ_R·CE(reservoir)`). Every 50 updates a **detector** combines BALD uncertainty (MC-dropout on the incoming
batch) and CKA drift of the penultimate features against an anchor, normalises them online, and proposes growth when the
score stays above τ_high for q checkpoints. A **verifier** copies the current snapshot twice and trains both copies for
r = 40 full-batch updates on recent + replayed data — one unchanged, one with an extra zero-output residual block — and
measures κ, the held-out loss reduction of the grown copy (recent and replay parts); growth is accepted if
κ > λ₁ and κ_rep ≥ λ₂. A hard **budget** (parameters, optionally FLOPs) can veto it. On acceptance the block is inserted
into the deployed network and **consolidated** (100 updates with frozen backbone, 50 with the last stage unfrozen at 0.1×
LR, with distillation and representation matching against the pre-insertion teacher). All probes and monitoring run in an
isolated RNG context, so a rejected proposal leaves the run bit-identical to one that never made it.

## Layout

```
neax/                    library
  config.py              NEAXConfig (defaults = the selected configuration of the paper) + validation
  arch.py                analytic parameter / FLOP counts, static-network matching (torch-free)
  protocol.py            benchmarks, experiments (E1..E6, main, sweep), seeds, fingerprints (torch-free)
  methods.py             registry of methods and controls, anchor-derived configuration (torch-free)
  resolve.py             benchmark + method + config files + anchor run -> one NEAXConfig (torch-free)
  detector.py            running normaliser, hysteresis/persistence/cooldown state machine (torch-free)
  acceptance.py          kappa rule, evidence rule kappa_z, always, random-exact, random-Bernoulli (torch-free)
  schedules.py           growth steps of the calendar controls (torch-free)
  metrics.py, stats.py   accuracy / forgetting; paired tests, bootstrap CI, Holm (torch-free)
  analysis.py, tuning.py tables, verdicts, verifier diagnostics; development-split selection (torch-free)
  blocks.py model.py     residual block variants; backbone -> blocks -> classifier
  signals.py             BALD, linear CKA
  verifier.py            probe pools (deduplicated), matched counterfactual probe, kappa and its standard error
  consolidation.py       two-phase consolidation with KD and representation matching
  growth_init.py         GradMax-style fan-in initialisation (variant)
  memory.py              reservoir (RNG-preserving probe sets)
  trainer.py             NEAXTrainer: detect -> verify -> budget -> grow -> consolidate; also all controls
  baselines.py           in-house online DER/DER++, DEN-/DER-style adaptations
  native.py              Avalanche EWC / LwF / DER / DER++ (reference rows)
  data.py runner.py      streams (Avalanche, irregular, Permuted MNIST, synthetic), dev split; one run -> result dict
run_benchmark.py         several methods x seeds on one benchmark (fingerprint-based resume)
run_suite.py             experiments of docs/EXPERIMENTS.md
tune.py                  development-split selection -> configs/tuned.json
analyze.py               tables, paired statistics, verifier diagnostics, plots (no torch needed)
configs/                 default.json (explicit defaults), neax_candidates.json (tuning grid), tuned.json (generated)
scripts/                 pipeline.py (cross-platform launcher), *.sh wrappers, check_static.py
tests/                   torch-free tests (python tests/run_torchfree.py) and PyTorch tests (--with-torch / pytest)
docs/                    FIXES.md, EXPERIMENTS.md, VERIFIER_V2.md, PAPER_NOTES.md, related_work.bib
```

## Benchmarks

| key | description | network | classes | exp. | epochs | P_max | buffer |
|---|---|---|---|---|---|---|---|
| `cifar100_w050` | Split CIFAR-100 | CNN w = 0.5, 34,356 params | 100 | 10 | 5 | 80,000 | 1000 |
| `cifar100_irregular_w050` | CIFAR-100, experiences of 5/15 classes | same | 100 | 10 | 5 | 80,000 | 1000 |
| `core50_w050` | CORe50 NC (128×128) | CNN w = 0.5, 31,106 | 50 | 9 | 1 | 80,000 | 1000 |
| `pmnist_mlp` | Permuted MNIST (domain-IL) | MLP, 12,786 | 10 | 10 | 1 | 45,000 | 1000 |
| `cifar100_w025` | Split CIFAR-100 | CNN w = 0.25, 10,444 | 100 | 10 | 5 | 30,000 | 1000 |
| `cifar10_w050` | Split CIFAR-10 (new) | CNN w = 0.5, 28,506 | 10 | 5 | 5 | 3·P₀ | 1000 |
| `cifar100_w050_m5000` | Split CIFAR-100, buffer 5000 (new) | CNN w = 0.5 | 100 | 10 | 5 | 80,000 | 5000 |
| `cifar100_w100` | Split CIFAR-100, wider start (new) | CNN w = 1.0, 122,884 | 100 | 10 | 5 | 3·P₀ | 1000 |
| `cifar100_sweep_w{025,050,075,100,125}` | width study, P_max = 3·P₀ | | | | | | |
| `synthetic` | wiring check only (random prototypes) | | | | | | |

Adam, lr 10⁻³, minibatch 64, replay minibatch 64. `python run_suite.py --list` prints each experiment with its
methods.

## Methods and controls

`python run_suite.py --list` and `neax/methods.py` are the source of truth; short version:

* **non-growing:** `naive`, `replay`, `replay_lam1` (λ_R = 1 of the preprint), `static_large` (3× wider);
* **static at NEAX's final size (same seed):** `static_final_uniform|channels|feat`;
* **NEAX and variants:** `neax`, `neax_gain0|gain_pos` (threshold), `neax_no_dedup` (probe pools of the preprint),
  `neax_zero_gate`, `neax_gradmax`;
* **verifier controls (same detector):** `neax_detector_only`, `neax_random_exact`, `neax_random_bernoulli`;
* **evidence-based verifier (v2, not yet evaluated, `docs/VERIFIER_V2.md`):** `neax_kz`, `neax_kz_fixed`, `neax_kz_wide`,
  with their own matched controls `kz_random_exact`, `kz_static_final_channels|feat` (anchored on `neax_kz`);
* **adaptive-horizon verifier (MCTS-inspired, not yet evaluated, `docs/VERIFIER_ADAPTIVE.md`):** `neax_adaptive`,
  `neax_adaptive_z0`, `neax_adaptive_iddedup`, with matched controls `adaptive_random_exact`, `adaptive_random_matched`,
  `adaptive_static_final_channels|feat` (anchored on `neax_adaptive`);
* **calendar controls:** `scheduled3`, `scheduled_legacy` (the preprint's), `scheduled_matched`, `random_matched`,
  `headonly_matched` (extra compute, no extra parameters);
* **other published baselines:** in-house online `der`, `derpp`; non-canonical `den_style`, `der_expand_style`;
  Avalanche reference rows `ewc`, `lwf`, `der_native`, `derpp_native` (CIFAR-100 only).

Methods that depend on NEAX's run of the same seed are executed after it; their configuration is derived from NEAX's
`summary` (never guessed), and their fingerprint includes NEAX's. (`kz_*` controls depend on the `neax_kz` run instead.)

## Configuration


`NEAXConfig` (`neax/config.py`) holds every option; a result file stores the complete resolved config. Precedence, low
to high: code defaults < benchmark < config-file `all` < config-file `benchmarks` < method recipe < config-file `methods`
< values derived from the NEAX run < `--set key=value`.

```bash
python run_benchmark.py --benchmark cifar100_w050 --methods neax --seeds 0 --set probe_steps=20 --set growth_width=16
python run_benchmark.py --benchmark pmnist_mlp --methods replay neax --config configs/default.json
```

## Results and analysis

`results/<benchmark>/<method>_seed<k>.json` holds the accuracy matrix, metrics, a summary (parameters, FLOPs, update
counts, proposals/acceptances), every expansion event, every κ measurement (with standard error) and the detector log.
`analyze.py` never re-runs anything: it reads these files. Accuracies are in %, differences in percentage points,
"reference minus method", paired by seed; the *verdict* column is `inconclusive` unless the Holm-adjusted exact
permutation p value is below 0.05 and the bootstrap interval excludes zero.

## Tests

```bash
python tests/run_torchfree.py             # no PyTorch needed
python tests/run_torchfree.py --with-torch  # + PyTorch tests (models, probe, every method on synthetic data)
python scripts/check_static.py            # undefined names, imports, call signatures, config fields
pytest -q tests                           # alternative runner
```

## Reproducibility

Seeds fix the class order and the initialisation; deterministic kernels are requested by default
(`deterministic=True`; on GPU a few operations can still differ, they only warn). Reporting seeds are 0–9; seeds 30–32
are for tuning: `tune.py` refuses 0–9, and development-split runs are flagged and excluded by `analyze.py` unless
`--include-dev` is given.

## License / citation

MIT (`LICENSE`); `CITATION.cff`.

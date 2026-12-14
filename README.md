# NEAX: Counterfactual Capacity Verification for Adaptive Neural Expansion in Continual Learning

**Gabriele Ottiglio and Simone Scardapane** · Sapienza University of Rome

NEAX studies when a continual learner should add parameters rather than keep training at its current size. It operates on nonstationary data streams without task identifiers and under a hard parameter budget.

## Method

Uncertainty and representation drift trigger a test, not an expansion. Starting from the same model snapshot, NEAX trains two temporary branches on the same data for the same number of updates: one keeps the current architecture; the other adds a zero-output residual block. NEAX discards both probes and expands the deployed model only if the held-out loss criteria are met and the new block fits the budget.

## Results in the manuscript

Across five settings (three Split CIFAR-100 settings, CORe50 NC, and Permuted MNIST), NEAX improves mean continual-learning accuracy by **1.4–5.0 percentage points** over the fixed-capacity replay baseline and outperforms scheduled growth on that metric in all five settings (Table 2; five seeds). The larger static reference still achieves higher mean accuracy. The verifier measures short-horizon benefit, not whether growth will pay off over the full stream.

## Run the code

From the repository root, in an active Python environment:

```bash
python -m pip install -r requirements.txt
python scripts/pipeline.py smoke
```

The smoke test checks the pipeline on synthetic data and runs on CPU. To list the available experiments and run the current main suite with the repository's explicit default configuration:

```bash
python run_suite.py --list
python scripts/pipeline.py main --config configs/default.json --seeds 0-4
python scripts/pipeline.py analyze
```

The current suite includes additional controls; these commands run the current protocol, not an exact reproduction of Table 2.

## Citation and license

Please cite Ottiglio and Scardapane, *NEAX: Counterfactual Capacity Verification for Adaptive Neural Expansion in Continual Learning*. See [CITATION.cff](CITATION.cff). The code is released under the [MIT License](LICENSE).

# Opportunities and limitations of explaining quantum machine learning

Companion code to reproduce the experiments and figures of the paper
**"Opportunities and limitations of explaining quantum machine learning."**
The paper introduces two explanation methods designed for parameterized quantum
circuit (PQC) classifiers — **Taylor-∞** and **Quantum Layer-wise Relevance
Propagation (QLRP)** — and benchmarks them against standard XAI methods.

## Overview

We compare QLRP against standard XAI methods (Taylor-1, Taylor-∞, Shapley values, gradient-based attributions from Zennit/captum) on three tasks:

- **p-orbitals classification** — 3-class problem over synthetic orbital data
- **d-orbitals classification** — multi-class problem with more components
- **MNIST digit pairs** — binary classification on PCA-reduced MNIST

A neural-network baseline is included for the MNIST experiment.

## Repository structure

```
code/                   # All source modules (PQC training, QLRP, explanation methods, plotting helpers)
scripts/                # run_pipeline.py — one-command end-to-end reproduction
data/                   # Generated datasets, intermediate results, and constants (created on first run)
plots/                  # Generated figures (created on first run)
1_data_generation/      # Notebooks that train PQCs / NNs and produce intermediate data
2_analysis/             # Notebooks that compute explanations (Taylor, Shapley, QLRP, gradients)
3_plots/                # Notebooks that turn results into heatmaps and the paper figures
4_additional_notebooks/ # Validation of the method's math (g(k,l) derivatives; root points & conservation)
```

## Installation

Tested with **Python 3.11**; the environment is managed with [uv](https://docs.astral.sh/uv/).

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the environment from the pinned lockfile (dependencies + project modules)
uv sync
```

Then run anything with `uv run`, e.g. `uv run python scripts/run_pipeline.py`. (Non-uv users: in a Python 3.11 environment, `pip install -e .` to install the dependencies and project modules.)

Reproducing the figures requires a working LaTeX installation.

## Reproducing the paper

To run everything end-to-end with one command (stages with existing cached
artifacts are skipped; see `--help` for stage selection and `--force`):

```bash
uv run python scripts/run_pipeline.py
```

For a full from-scratch reproduction, add `--clean`, which **deletes all contents
of `data/` and `plots/`** (after a confirmation prompt) and then reruns every stage:

```bash
uv run python scripts/run_pipeline.py --clean
```

A clean-slate run takes roughly 40 minutes on an Apple M4 Max MacBook Pro. The
MNIST hyperparameter sweep (~15 min) and the entanglement sweep (~11 min)
dominate that time; everything else is minutes or seconds.

Equivalently, run the notebooks in numbered order. The ordering matters for two reasons: the
sweep notebooks **write** the best hyperparameters (`n_layers`, `n_components`)
to `data/constants.yaml`, which every downstream notebook **reads**; and
intermediate artifacts (trained weights, experiment pickles, explanation
archives) are cached under `data/` and consumed by later steps. All randomness
derives from a single master seed (`SEED = 53173`) set in each notebook.

1. **`1_data_generation/`** — training and sweeps:
   - `hyperparameter_sweep_p_orbitals.ipynb` / `hyperparameter_sweep_d_orbitals.ipynb` — train PQCs across layer counts (5 repetitions each), write the best `n_layers` to `constants.yaml` and the weights to `data/<orb>-orbitals/hyperparameter_sweep/`.
   - `hyperparameter_sweep_mnist.ipynb` — grid search over (layers, PCA components) ∈ {2,…,7}² with 3 repetitions for the MNIST 0-vs-1 task; the largest sweep and the single most time-consuming stage.
   - `neural_network_mnist_train.ipynb` — classical NN baseline on the same PCA inputs (PyTorch Lightning).
   - `entanglement_approximation-error_sweep.ipynb` — conservation of Taylor-1/Taylor-∞/QLRP/Shapley vs. circuit entanglement; produces the data behind the paper's entanglement figure (Figure 4).
2. **`2_analysis/`** — explanation generation:
   - `explanation_{p,d}_orbitals_pqc.ipynb` and `explanation_mnist_pqc.ipynb` — compute all explanations (QLRP, Taylor-1/∞, Shapley values, gradient-based) for the trained PQCs and save `pqc_all_explanations.npz` to `data/<dataset>/xai_results/`.
   - `neural_network_mnist_explain_and_heatmaps.ipynb` — attributions for the NN baseline (cached after the first run).
3. **`3_plots/`** — figures:
   - `heatmaps_{p,d}_orbitals.ipynb` and `heatmaps_mnist.ipynb` — relevance heat-maps and diagnostic checks from the cached explanation archives.
   - `plots_paper.ipynb` and `plots_appendix.ipynb` — assemble the final paper figures into `plots/paper/`.
4. **`4_additional_notebooks/`** — optional validation of the method's mathematical claims: `validate_analytical_vs_ad.ipynb` cross-checks the paper's closed-form g(k,l) expressions against the autodiff pipeline, and `validate_root_points_and_conservation.ipynb` confirms Algorithm E.1 finds the closest density-zeroing root points and that QLRP conserves the output to machine precision.

## Citation

If you use this code, please cite the paper:

> E. Gil-Fuster, J. R. Naujoks, G. Montavon, T. Wiegand, W. Samek, and J. Eisert,
> *Opportunities and limitations of explaining quantum machine learning*,
> arXiv:2412.14753 (2024).

```bibtex
@misc{gilfuster2024opportunities,
  title         = {Opportunities and limitations of explaining quantum machine learning},
  author        = {Gil-Fuster, Elies and Naujoks, Jonas R. and Montavon, Gr\'egoire and Wiegand, Thomas and Samek, Wojciech and Eisert, Jens},
  year          = {2024},
  eprint        = {2412.14753},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2412.14753}
}
```

> **Note:** the paper is currently under submission; this preprint reference will be updated with the published version when available.

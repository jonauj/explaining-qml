#!/usr/bin/env python
"""Execute the paper pipeline end-to-end by running the notebooks headlessly.

Stages run in dependency order. A stage is skipped when its key artifacts
already exist; use --force to re-run anyway. Notebooks are executed in place
(their saved outputs update, exactly like a manual run).

Examples:
    uv run python scripts/run_pipeline.py --list
    uv run python scripts/run_pipeline.py                      # run whatever is missing
    uv run python scripts/run_pipeline.py --clean              # wipe data/ + plots/, full rerun
    uv run python scripts/run_pipeline.py --only figures --force
    uv run python scripts/run_pipeline.py --force explain_p explain_d
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent


def constants():
    path = REPO / "data" / "constants.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def fmt(template):
    c = constants()
    try:
        return template.format(
            p_layers=c["p_orbitals"]["n_layers"],
            d_layers=c["d_orbitals"]["n_layers"],
            m_layers=c["mnist"]["n_layers"],
            m_comp=c["mnist"]["n_components"],
        )
    except KeyError:
        return None  # constants not written yet -> treat artifact as missing


# stage -> (notebooks, key artifacts that mark the stage as done)
STAGES = {
    "sweep_p": (
        ["1_data_generation/hyperparameter_sweep_p_orbitals.ipynb"],
        ["data/p-orbitals/hyperparameter_sweep/pqc_training_results_components.csv"],
    ),
    "sweep_d": (
        ["1_data_generation/hyperparameter_sweep_d_orbitals.ipynb"],
        ["data/d-orbitals/hyperparameter_sweep/pqc_training_results_components.csv"],
    ),
    "sweep_mnist": (
        ["1_data_generation/hyperparameter_sweep_mnist.ipynb"],
        ["data/MNIST/0_1/hyperparameter_sweep/pqc_hyperparameter_sweep_results.csv"],
    ),
    "nn_train": (
        ["1_data_generation/neural_network_mnist_train.ipynb"],
        ["data/MNIST/0_1/NN/nn_model_n{m_comp}_0_1.pt"],
    ),
    "entanglement": (
        ["1_data_generation/entanglement_approximation-error_sweep.ipynb"],
        ["data/entanglement_sweep/entanglement_sweep_aggregated.csv"],
    ),
    "explain_p": (
        ["2_analysis/explanation_p_orbitals_pqc.ipynb"],
        ["data/p-orbitals/xai_results/pqc_all_explanations.npz"],
    ),
    "explain_d": (
        ["2_analysis/explanation_d_orbitals_pqc.ipynb"],
        ["data/d-orbitals/xai_results/pqc_all_explanations.npz"],
    ),
    "explain_mnist": (
        ["2_analysis/explanation_mnist_pqc.ipynb"],
        ["data/MNIST/0_1/xai_results/pqc_all_explanations.npz"],
    ),
    "explain_nn": (
        ["2_analysis/neural_network_mnist_explain_and_heatmaps.ipynb"],
        ["data/MNIST/0_1/NN/xai_results/nn_all_attributions.npz"],
    ),
    "heatmaps_p": (
        ["3_plots/heatmaps_p_orbitals.ipynb"],
        ["plots/p-orbitals/xai_results/QLRP_heatmap.png"],
    ),
    "heatmaps_d": (
        ["3_plots/heatmaps_d_orbitals.ipynb"],
        ["plots/d-orbitals/xai_results/QLRP_heatmap.png"],
    ),
    "heatmaps_mnist": (
        ["3_plots/heatmaps_mnist.ipynb"],
        ["plots/MNIST/0_1/mnist_mean_pixel_relevances.png"],
    ),
    "figures": (
        ["3_plots/plots_paper.ipynb", "3_plots/plots_appendix.ipynb"],
        ["plots/paper/mnist_heatmaps.pdf", "plots/paper/hyperparameter_sweep.pdf"],
    ),
    "validate": (
        ["4_additional_notebooks/validate_analytical_vs_ad.ipynb",
         "4_additional_notebooks/validate_root_points_and_conservation.ipynb"],
        [],  # cross-check only, no artifacts: runs only via --only/--force
    ),
}


def artifacts_present(stage):
    notebooks, artifacts = STAGES[stage]
    if not artifacts:
        return True
    for template in artifacts:
        resolved = fmt(template)
        if resolved is None or not (REPO / resolved).exists():
            return False
    return True


def run_notebook(nb_relpath):
    nb = REPO / nb_relpath
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook", "--execute", "--inplace",
        "--ExecutePreprocessor.timeout=-1",
        "--KernelManager.transport=ipc",
        nb.name,
    ]
    result = subprocess.run(cmd, cwd=nb.parent)
    if result.returncode != 0:
        sys.exit(f"FAILED: {nb_relpath} (see output above); pipeline stopped.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show stages and their status")
    parser.add_argument("--only", nargs="+", metavar="STAGE", help="restrict to these stages")
    parser.add_argument("--force", nargs="*", metavar="STAGE",
                        help="re-run these stages even if artifacts exist "
                             "(no argument = force all selected stages)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without executing")
    parser.add_argument("--clean", action="store_true",
                        help="delete all contents of data/ and plots/ first, for a full "
                             "clean-slate rerun (prompts for confirmation)")
    args = parser.parse_args()

    unknown = set(args.only or []) - set(STAGES) | set(args.force or []) - set(STAGES)
    if unknown:
        sys.exit(f"Unknown stage(s): {', '.join(sorted(unknown))}. Use --list.")

    selected = args.only or list(STAGES)
    forced = set(STAGES) if args.force == [] else set(args.force or [])

    if args.list:
        for stage in STAGES:
            status = "done" if artifacts_present(stage) else "MISSING"
            print(f"  {stage:16s} {status}")
        return

    if args.clean:
        if args.dry_run:
            print("[clean] would delete all contents of data/ and plots/")
        else:
            resp = input("Delete ALL contents of data/ and plots/ for a clean-slate rerun? [y/N] ")
            if resp.strip().lower() not in ("y", "yes"):
                sys.exit("Aborted.")
            for d in (REPO / "data", REPO / "plots"):
                if d.exists():
                    for child in d.iterdir():
                        if child.is_dir():
                            shutil.rmtree(child)
                        else:
                            child.unlink()
                d.mkdir(exist_ok=True)
                print(f"[clean] emptied {d.name}/")

    for stage in STAGES:
        if stage not in selected:
            continue
        if stage == "validate" and not (args.only or stage in forced):
            continue
        if stage not in forced and artifacts_present(stage):
            print(f"[skip] {stage} (artifacts present)")
            continue
        notebooks, _ = STAGES[stage]
        for nb in notebooks:
            print(f"[run ] {stage}: {nb}", flush=True)
            if not args.dry_run:
                t0 = time.time()
                run_notebook(nb)
                print(f"       done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

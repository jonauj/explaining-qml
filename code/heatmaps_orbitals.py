import numpy as np
import matplotlib.pyplot as plt

import os

from class_OrbitalsExperiment import OrbitalsExperiment


def heatmaps_orbitals_RGB(
        experiment: OrbitalsExperiment,
        explanation_results: dict,
        plot_dir = None,
        verbose = False
):
    """
    Plot heatmaps of the explanations for the PQC model in RGB format.
    
    Args:
        experiment: The OrbitalsExperiment instance containing the data and model information.
        explanation_results: A dictionary containing the generated explanations for each method.
        plot_dir: Directory to save the generated heatmaps. If None, heatmaps will not be saved.
        verbose: If True, print additional information during processing.
    """
    if verbose:
        print("\n" + "="*80)
        print("GENERATING HEATMAPS OF EXPLANATIONS IN RGB FORMAT")
        print("="*80)

    # Method names for plotting
    explanation_names = ['Shapley values', "Taylor-1", "Taylor-infty", "QLRP"]
    explanation_keys = ['shapley_values', 'to_relevances', 'tf_relevances', 'qlrp_relevances']

    for (explanation_name, explanation_key) in zip(explanation_names,
                                                   explanation_keys):
        explanations_0_1 = np.abs(explanation_results[explanation_key])
        explanations_0_1 /= np.max(explanations_0_1)
        heatmap_orbitals_RGB(
            experiment=experiment,
            indices = explanation_results['random_indices'],
            explanations=explanations_0_1,
            explanation_name=explanation_name,
            plot_dir=plot_dir,
            verbose=verbose
        )

def heatmap_orbitals_RGB(
        experiment: OrbitalsExperiment,
        indices,
        explanations,
        explanation_name,
        plot_dir,
        verbose = False
):
    """
    Plot a heatmap of the explanations for the PQC model in RGB format.
    
    Args:
        experiment: The OrbitalsExperiment instance containing the data and model information.
        indices: The indices of the samples for which explanations were generated.
        explanations: The explanations to be visualized, normalized to [0, 1].
        explanation_name: The name of the explanation method (for labeling).
        plot_dir: Directory to save the generated heatmap. If None, heatmap will not be saved.
        verbose: If True, print additional information during processing.
    """
    if verbose:
        print(f"Visualizing {explanation_name} explanations in RGB format.")

    data = experiment.data

    fig = plt.figure(figsize=(10,10))
    fig.suptitle(f"{experiment.orb}-orbitals {explanation_name} explanations")
    
    ax = fig.add_subplot(2, 2, 1, projection='3d')
    for (i, indices_class) in enumerate(indices):
        ax.scatter(
            data['X_combined'][indices_class,0],
            data['X_combined'][indices_class,1],
            data['X_combined'][indices_class,2],
            c = explanations[i],
        )
    ax.set_title("All classes")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    for (i, indices_class) in enumerate(indices):
        ax = fig.add_subplot(2, 2, i+2, projection='3d')
        ax.scatter(
            data['X_combined'][indices_class, 0],
            data['X_combined'][indices_class, 1],
            data['X_combined'][indices_class, 2],
            c = explanations[i]
        )
        ax.set_title(f"Class {i}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    plt.tight_layout()

    if plot_dir is not None:
        save_path = os.path.join(plot_dir, f"{explanation_name}_heatmap.png")
        plt.savefig(save_path)
        if verbose:
            print(f"Saved heatmap to {save_path}")
    
    vmin = np.min(data['X_combined'][:])
    vmax = np.max(data['X_combined'][:])

    for (i, indices_class) in enumerate(indices):
        fig = plt.figure(figsize=(10,10))
        fig.suptitle(f"{experiment.orb}-orbitals Class {i}, {explanation_name} explanations")
        
        ax = fig.add_subplot(2, 2, 1, projection='3d')
        ax.scatter(
            data['X_combined'][indices_class,0],
            data['X_combined'][indices_class,1],
            data['X_combined'][indices_class,2],
            c = explanations[i],
        )
        ax.set_title("3d view")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.set_zlim(vmin, vmax)

        ax = fig.add_subplot(2, 2, 2)
        ax.scatter(
            data['X_combined'][indices_class,1],
            data['X_combined'][indices_class,2],
            c = explanations[i],
        )
        ax.set_title("Side (YZ) view")
        ax.set_xlabel("y")
        ax.set_ylabel("z")
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.grid()

        ax = fig.add_subplot(2, 2, 3)
        ax.scatter(
            data['X_combined'][indices_class,0],
            data['X_combined'][indices_class,2],
            c = explanations[i],
        )
        ax.set_title("Front (XZ) view")
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.grid()

        ax = fig.add_subplot(2, 2, 4)
        ax.scatter(
            data['X_combined'][indices_class,0],
            data['X_combined'][indices_class,1],
            c = explanations[i],
        )
        ax.set_title("Top (XY) view")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.grid()

        plt.tight_layout()
        if plot_dir is not None:
            plt.savefig(f"{plot_dir}/pqc_{explanation_name}_class{i}_RGB.png", dpi=300, bbox_inches='tight')
            if verbose:
                print(f"Saved heatmap to {plot_dir}/pqc_{explanation_name}_class{i}_RGB.png")
        else:
            if verbose:
                print("No plot directory provided, heatmap not saved.")
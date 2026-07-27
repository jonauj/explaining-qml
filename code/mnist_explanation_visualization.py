import explanation_visualization as _ev


def visualize_explanations(explanation_results, n_components, plot_dir, method_names=None, verbose=False):
    """MNIST preset of the shared overview plot (see explanation_visualization.py)."""
    return _ev.visualize_explanations(
        explanation_results, n_components, plot_dir,
        method_names=method_names,
        component_labels=[f'PC{i + 1}' for i in range(n_components)],
        component_axis_label='PCA Components',
        importance_log_scale=False,
        verbose=verbose,
    )

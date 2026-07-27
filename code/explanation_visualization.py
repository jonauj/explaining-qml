import matplotlib.pyplot as plt
import numpy as np


_DEFAULT_METHOD_KEYS = {
    'Taylor One': 'to_relevances',
    'Taylor Infinity': 'tf_relevances',
    'Shapley Values': 'shapley_values',
    'QLRP': 'qlrp_relevances',
}

_ALL_METHOD_KEYS = {
    **_DEFAULT_METHOD_KEYS,
    'Gradient': 'gradient',
    'Gradient x Input': 'gradient_x_input',
    'Integrated Gradients': 'integrated_gradients',
    'SmoothGrad': 'smoothgrad',
}

_ERROR_KEYS = {
    'Taylor One': 'to_rel_errors',
    'Taylor Infinity': 'tf_rel_errors',
    'QLRP': 'rel_approx_err_qlrp',
    'Shapley Values': 'shapley_rel_errors',
}


def visualize_explanations(explanation_results, n_components, plot_dir, method_names=None,
                           component_labels=None, component_axis_label='Data Components',
                           importance_log_scale=False, verbose=False):
    """
    Visualize the explanations generated for the PQC model.

    Layout: row 0 shows mean |relevance| per method (bars per class), rows
    1..n_classes show per-sample heatmaps for each class, and the bottom row
    shows aggregate error / importance / correlation panels.

    Args:
        explanation_results: Dictionary of saved explanation arrays. Each
            method array has shape (n_classes, n_samples, n_components).
        n_components: Number of input components.
        plot_dir: Directory to save the figure into.
        method_names: Methods to plot (column order). Defaults to the four
            main methods.
        component_labels: Tick labels for the components (default: indices).
        component_axis_label: Axis label for the component dimension.
        importance_log_scale: If True, log-scale the component-importance panel.
        verbose: If True, print a short summary at the end.
    """
    if method_names is None:
        method_names = list(_DEFAULT_METHOD_KEYS.keys())
    if component_labels is None:
        component_labels = [str(i) for i in range(n_components)]

    methods_data = [explanation_results[_ALL_METHOD_KEYS[name]] for name in method_names]
    n_methods = len(method_names)
    n_classes = methods_data[0].shape[0]

    n_rows = 1 + n_classes + 1  # bars + per-class heatmaps + analysis
    fig, axes = plt.subplots(n_rows, n_methods, figsize=(5 * n_methods, 4 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    if n_methods == 1:
        axes = axes[:, None]

    class_colors = plt.get_cmap('tab10').colors

    # Row 0: bar plot of mean |relevance| per component, grouped by class.
    bar_width = 0.8 / n_classes
    for col, (method_name, method_data) in enumerate(zip(method_names, methods_data)):
        ax = axes[0, col]
        x_pos = np.arange(n_components)
        for cls in range(n_classes):
            mean_cls = np.mean(np.abs(method_data[cls]), axis=0)
            offset = (cls - (n_classes - 1) / 2) * bar_width
            ax.bar(x_pos + offset, mean_cls, bar_width,
                   label=f'Class {cls}', color=class_colors[cls % len(class_colors)], alpha=0.85)
        ax.set_title(f'{method_name} - Mean |Relevance|')
        ax.set_xlabel(component_axis_label)
        ax.set_ylabel('Mean |Relevance|')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(component_labels)
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Rows 1..n_classes: per-class sample heatmaps.
    max_samples_shown = 50
    for cls in range(n_classes):
        row = 1 + cls
        for col, (method_name, method_data) in enumerate(zip(method_names, methods_data)):
            ax = axes[row, col]
            data_to_plot = method_data[cls][:max_samples_shown].T
            vmax = np.max(np.abs(data_to_plot)) if data_to_plot.size else 1.0
            vmin = -vmax if vmax > 0 else -1.0
            im = ax.imshow(data_to_plot, aspect='auto', cmap='RdBu_r',
                           interpolation='nearest', vmin=vmin, vmax=vmax)
            ax.set_title(f'{method_name} - Class {cls} Samples')
            ax.set_xlabel('Sample Index')
            ax.set_ylabel(component_axis_label)
            ax.set_yticks(range(n_components))
            ax.set_yticklabels(component_labels)
            plt.colorbar(im, ax=ax, shrink=0.8)

    # Bottom row: aggregate analysis (errors, importance, correlation).
    analysis_row = 1 + n_classes

    # Panel 0: mean approximation errors. Methods without saved error arrays
    # are silently skipped.
    ax = axes[analysis_row, 0]
    error_methods = [m for m in method_names if m in _ERROR_KEYS and _ERROR_KEYS[m] in explanation_results]
    error_values = [float(np.mean(explanation_results[_ERROR_KEYS[m]])) for m in error_methods]
    if error_values:
        colors = [class_colors[i % len(class_colors)] for i in range(len(error_methods))]
        bars = ax.bar(error_methods, error_values, color=colors, alpha=0.8)
        for bar, val in zip(bars, error_values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                    f'{val:.2e}', ha='center', va='bottom', fontsize=9)
    ax.set_title('Mean Approximation Errors')
    ax.set_ylabel('Mean Relative Error')
    ax.set_yscale('log')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(True, alpha=0.3)

    # Panel 1: component importance per method, averaged across classes.
    ax = axes[analysis_row, 1]
    importance_scores = {}
    for method_name, method_data in zip(method_names, methods_data):
        per_class = [np.mean(np.abs(method_data[c]), axis=0) for c in range(n_classes)]
        importance_scores[method_name] = np.mean(per_class, axis=0)

    x_pos = np.arange(n_components)
    width = 0.8 / n_methods
    for i, (method_name, importance) in enumerate(importance_scores.items()):
        offset = (i - (n_methods - 1) / 2) * width
        ax.bar(x_pos + offset, importance, width, label=method_name,
               color=class_colors[i % len(class_colors)], alpha=0.85)
    ax.set_title('Component Importance by Method')
    ax.set_xlabel(component_axis_label)
    ax.set_ylabel('Mean Importance')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(component_labels)
    ax.legend()
    if importance_log_scale:
        ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Panel 2: method correlation matrix (all classes flattened).
    ax = axes[analysis_row, 2]
    method_vectors = []
    for method_data in methods_data:
        method_vectors.append(np.concatenate([method_data[c].flatten() for c in range(n_classes)]))
    correlation_matrix = np.corrcoef(method_vectors)
    im = ax.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_title('Method Correlation Matrix')
    ax.set_xticks(range(n_methods))
    ax.set_yticks(range(n_methods))
    ax.set_xticklabels(method_names, rotation=45, ha='right')
    ax.set_yticklabels(method_names)
    for i in range(n_methods):
        for j in range(n_methods):
            ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                    ha='center', va='center', color='black', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Panel 3+: leave any remaining columns in the analysis row blank.
    for col in range(3, n_methods):
        axes[analysis_row, col].axis('off')

    plt.tight_layout()
    plt.savefig(f"{plot_dir}/pqc_explanation_overview.png",
                dpi=300, bbox_inches='tight')
    plt.show()

    if verbose:
        print(f"\nXAI summary:")
        print(f"   Samples per class: {explanation_results['preds'].shape[1]}")
        print(f"   Methods compared: {n_methods}")
        for method, value in zip(error_methods, error_values):
            print(f"   {method} mean rel. error: {value:.6f}")
        print(f"\nComponent importance rankings (top 3):")
        for method_name, importance in importance_scores.items():
            ranking = np.argsort(importance)[::-1]
            print(f"   {method_name}: {[component_labels[i] for i in ranking[:3]]}")
        print(f"\nSaved to: {plot_dir}")

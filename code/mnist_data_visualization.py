import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_mnist_digits_analysis(digits_data, save_path=None):
    """Plot analysis of mnist digits data and PCA results."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    digit_pair = digits_data['digit_pair']
    (y0, y1) = digit_pair
    
    # Plot 1: Sample original digit images (28x28) — row 0 has 3 slots
    sample_indices = np.random.choice(len(digits_data['original_data']), 3, replace=False)
    for col, idx in enumerate(sample_indices):
        img = digits_data['original_data'][idx].reshape(28, 28)
        label = digits_data['y_combined'][idx]
        digits = np.where(label == 0, y0, y1)

        axes[0, col].imshow(img, cmap='gray', interpolation='nearest')
        axes[0, col].set_title(f'Digit {digits}')
        axes[0, col].axis('off')
    
    # Plot 2: PCA explained variance
    axes[1, 0].bar(range(1, len(digits_data['explained_variance_ratio']) + 1), 
                   digits_data['explained_variance_ratio'])
    axes[1, 0].set_xlabel('Principal Component')
    axes[1, 0].set_ylabel('Explained Variance Ratio')
    axes[1, 0].set_title(f'PCA Explained Variance\n(Total: {digits_data["explained_variance_ratio"].sum():.3f})')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 3: Cumulative explained variance
    cumsum = np.cumsum(digits_data['explained_variance_ratio'])
    axes[1, 1].plot(range(1, len(cumsum) + 1), cumsum, 'bo-')
    axes[1, 1].axhline(y=0.95, color='r', linestyle='--', label='95% variance')
    axes[1, 1].set_xlabel('Number of Components')
    axes[1, 1].set_ylabel('Cumulative Explained Variance')
    axes[1, 1].set_title('Cumulative PCA Variance')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 4: Class distribution
    unique, counts = np.unique(digits_data['y_combined'], return_counts=True)
    axes[1, 2].bar([f'Digit {y0}', f'Digit {y1}'], counts, color=['blue', 'orange'], alpha=0.7)
    axes[1, 2].set_ylabel('Number of Samples')
    axes[1, 2].set_title('Class Distribution')
    axes[1, 2].grid(True, alpha=0.3)

    # PCA feature distributions
    X_pca_0 = digits_data['X_combined_final'][digits_data['y_combined'] == 0]
    X_pca_1 = digits_data['X_combined_final'][digits_data['y_combined'] == 1]

    axes[2, 0].hist(X_pca_0[:, 0], alpha=0.7, label=f'Digit {y0}', bins=20, color='blue')
    axes[2, 0].hist(X_pca_1[:, 0], alpha=0.7, label=f'Digit {y1}', bins=20, color='red')
    axes[2, 0].set_title('PCA Component 1 Distribution')
    axes[2, 0].set_xlabel('Component 1 Value')
    axes[2, 0].set_ylabel('Frequency')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].hist(X_pca_0[:, 1], alpha=0.7, label=f'Digit {y0}', bins=20, color='blue')
    axes[2, 1].hist(X_pca_1[:, 1], alpha=0.7, label=f'Digit {y1}', bins=20, color='red')
    axes[2, 1].set_title('PCA Component 2 Distribution')
    axes[2, 1].set_xlabel('Component 2 Value')
    axes[2, 1].set_ylabel('Frequency')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)

    # 2D PCA scatter plot
    axes[2, 2].scatter(X_pca_0[:, 0], X_pca_0[:, 1], alpha=0.6, label=f'Digit {y0}', color='blue')
    axes[2, 2].scatter(X_pca_1[:, 0], X_pca_1[:, 1], alpha=0.6, label=f'Digit {y1}', color='red')
    axes[2, 2].set_title('First 2 PCA Components')
    axes[2, 2].set_xlabel('Component 1')
    axes[2, 2].set_ylabel('Component 2')
    axes[2, 2].legend()
    axes[2, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_training_results_grid(df_agg, components_range, layers_range, save_path=None):
    """Plot training results comparing different parameter values."""
    
    num_experiments = len(components_range) * len(layers_range)
    palette = sns.color_palette("hsv", num_experiments)
    
    line_styles = {
        1: "-", 2: "--", 3: "-.", 4: ":", 5: (0, (3, 5, 1, 5, 1, 5)),
        6: (0, (5, 1)), 7: (0, (1, 5)), 8: (0, (3, 1, 1, 1))
    }
    
    fig, axes = plt.subplots(ncols=2, figsize=(16, 5))

    for idc, comp_val in enumerate(components_range):
        for idl, layer_val in enumerate(layers_range):
            color = palette[idc * len(layers_range) + idl]
            df = df_agg[(df_agg['n_components'] == comp_val) & (df_agg['n_layers'] == layer_val)]
            linestyle = line_styles.get((idc+idl)%8, "-")
        
            if not df.empty:
                axes[0].plot(df['epoch'], df[('train_cost')], 
                            linestyle=linestyle, color=color, linewidth=2, label=f'n_components={comp_val}, n_layers={layer_val}')
                axes[1].plot(df['epoch'], df[('train_acc')], 
                            linestyle=linestyle, color=color, linewidth=2, label=f'n_components={comp_val}, n_layers={layer_val}')
    
    axes[0].set_title(f'Training Cost vs n_components and n_layers', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Cost')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title(f'Training Accuracy vs n_components and n_layers', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_accuracy_results_grid(df_agg, components_range, layers_range, save_path=None):
    """Plot training and validation accuracy curves."""
    palette = sns.color_palette("hsv", len(components_range) * len(layers_range))
    
    line_styles = {
        1: "-", 2: "--", 3: "-.", 4: ":", 5: (0, (3, 5, 1, 5, 1, 5)),
        6: (0, (5, 1)), 7: (0, (1, 5)), 8: (0, (3, 1, 1, 1))
    }
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for idc, comp_val in enumerate(components_range):
        for idl, layer_val in enumerate(layers_range):
            df = df_agg[(df_agg['n_components'] == comp_val) & (df_agg['n_layers'] == layer_val)]
            if not df.empty:
                color = palette[idc * len(layers_range) + idl]
                linestyle = line_styles.get((comp_val+layer_val)%8, "-")

                # Training accuracy (solid line)
                ax.plot(df['epoch'], df[('train_acc')],
                       color=color, linewidth=2, linestyle=linestyle,
                       label=f'Train n_components={comp_val}, n_layers={layer_val}')
                # Validation accuracy (dashed line)
                ax.plot(df['epoch'], df[('val_acc')],
                       color=color, linewidth=2, linestyle='--',
                       label=f'Val n_components={comp_val}, n_layers={layer_val}')
    
    ax.set_title(f'Training & Validation Accuracy vs n_components and n_layers', fontsize=14)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def analyze_final_performance_grid(df, components_range, layers_range, n_repetitions, save_path=None):
    """Analyze and visualize final performance."""
    final_results = []
    
    for comp_val in components_range:
        for layer_val in layers_range:
            for rep in range(n_repetitions):
                subset = df[(df['n_components'] == comp_val) & (df['n_layers'] == layer_val) & (df['repetition'] == rep)]
                if not subset.empty:
                    final_row = subset.iloc[-1]
                    final_results.append({
                        'n_components': comp_val,
                        'n_layers': layer_val,
                    'final_val_acc': float(final_row['val_acc']),
                    'final_train_acc': float(final_row['train_acc']),
                    'repetition': rep
                })
    
    final_df = pd.DataFrame(final_results)
    
    # Box plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.boxplot(data=final_df, x='n_components', y='final_val_acc', ax=axes[0])
    axes[0].set_title(f'Final Validation Accuracy vs n_components')
    axes[0].grid(True, alpha=0.3)
    
    sns.boxplot(data=final_df, x='n_layers', y='final_train_acc', ax=axes[1])
    axes[1].set_title(f'Final Training Accuracy vs n_layers')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Summary statistics
    print(f"\nHYPERPARAMETER SWEEP SUMMARY:")
    print("=" * 60)
    # Report on both n_components and n_layers
    summary = final_df.groupby('n_components')['final_val_acc'].agg(['mean', 'std'])
    for param_val in final_df['n_components'].unique():
        if param_val in summary.index:
            mean_acc = summary.loc[param_val, 'mean']
            std_acc = summary.loc[param_val, 'std']
            print(f"n_components = {param_val}: {mean_acc:.3f} ± {std_acc:.3f}")

    # Also report on n_layers
    summary = final_df.groupby('n_layers')['final_train_acc'].agg(['mean', 'std'])
    for param_val in final_df['n_layers'].unique():
        if param_val in summary.index:
            mean_acc = summary.loc[param_val, 'mean']
            std_acc = summary.loc[param_val, 'std']
            print(f"n_layers = {param_val}: {mean_acc:.3f} ± {std_acc:.3f}")

    # Give best overall configuration based on validation accuracy
    best_overall = final_df.groupby(['n_components', 'n_layers'])['final_val_acc'].mean().idxmax()
    best_overall_score = final_df.groupby(['n_components', 'n_layers'])['final_val_acc'].mean().max()
    print(f"\nBest overall configuration: n_components={best_overall[0]}, n_layers={best_overall[1]} (val_acc: {best_overall_score:.3f})")
    
    return final_df

def validation_performance_grid(df, components_range, layers_range, save_path=None):
    """Analyze and visualize final performance."""

    # reduce to the final epoch of each run, then average over repetitions
    # (the statistic the title claims and the sweep selection uses)
    final_df = df.sort_values('epoch').groupby(
        ['n_components', 'n_layers', 'repetition'], as_index=False).tail(1)
    performance_grid = np.array([[final_df[(final_df['n_components'] == comp_val) & (final_df['n_layers'] == layer_val)]['val_acc'].mean()
                                  for comp_val in components_range] for layer_val in layers_range])
    
    plt.imshow(performance_grid, cmap='viridis', origin='lower', aspect='auto')
    plt.colorbar(label='Average Final Validation Accuracy')
    plt.xlabel('n_components')
    plt.ylabel('n_layers')
    plt.title('Average Final Validation Accuracy Heatmap')
    plt.xticks(ticks=range(len(components_range)), labels=components_range)
    plt.yticks(ticks=range(len(layers_range)), labels=layers_range)
    
    for row in range(performance_grid.shape[0]):
        for col in range(performance_grid.shape[1]):
            acc = performance_grid[row, col]
            if not np.isnan(acc):
                plt.text(col, row, f"{acc:.3f}", ha='center', va='center', color='white' if acc < 0.5 else 'black')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
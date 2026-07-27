import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_training_results(df_agg, param_values, param_name='n_layers', save_path=None):
    """Plot training results comparing different parameter values."""
    palette = sns.color_palette("hsv", len(param_values))
    
    line_styles = {
        1: "-", 2: "--", 3: "-.", 4: ":", 5: (0, (3, 5, 1, 5, 1, 5)),
        6: (0, (5, 1)), 7: (0, (1, 5)), 8: (0, (3, 1, 1, 1))
    }
    
    fig, axes = plt.subplots(ncols=2, figsize=(16, 5))
    
    for idx, param_val in enumerate(param_values):
        color = palette[idx]
        df = df_agg[df_agg[param_name] == param_val]
        linestyle = line_styles.get(param_val, "-")
        
        if not df.empty:
            axes[0].plot(df['epoch'], df[('train_cost', 'mean')], 
                        linestyle=linestyle, color=color, linewidth=2, label=f'{param_name}={param_val}')
            axes[1].plot(df['epoch'], df[('train_acc', 'mean')], 
                        linestyle=linestyle, color=color, linewidth=2, label=f'{param_name}={param_val}')
    
    axes[0].set_title(f'Training Cost vs {param_name}', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Cost')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title(f'Training Accuracy vs {param_name}', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_accuracy_results(df_agg, param_values, param_name='n_layers', save_path=None):
    """Plot training and validation accuracy curves."""
    palette = sns.color_palette("hsv", len(param_values))
    
    line_styles = {
        1: "-", 2: "--", 3: "-.", 4: ":", 5: (0, (3, 5, 1, 5, 1, 5)),
        6: (0, (5, 1)), 7: (0, (1, 5)), 8: (0, (3, 1, 1, 1))
    }
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for idx, param_val in enumerate(param_values):
        df = df_agg[df_agg[param_name] == param_val]
        if not df.empty:
            color = palette[idx]
            linestyle = line_styles.get(param_val, "-")
            
            # Training accuracy (solid line)
            ax.plot(df['epoch'], df[('train_acc', 'mean')], 
                   color=color, linewidth=2, linestyle=linestyle,
                   label=f'Train {param_name}={param_val}')
            # Validation accuracy (dashed line)
            ax.plot(df['epoch'], df[('val_acc', 'mean')], 
                   color=color, linewidth=2, linestyle='--',
                   label=f'Val {param_name}={param_val}')
    
    ax.set_title(f'Training & Validation Accuracy vs {param_name}', fontsize=14)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def analyze_final_performance(df, param_values, param_name, n_repetitions, base_dir):
    """Analyze and visualize final performance."""
    final_results = []
    
    for param_val in param_values:
        for rep in range(n_repetitions):
            subset = df[(df[param_name] == param_val) & (df['repetition'] == rep)]
            if not subset.empty:
                final_row = subset.iloc[-1]
                final_results.append({
                    param_name: param_val,
                    'final_val_acc': float(final_row['val_acc']),
                    'final_train_acc': float(final_row['train_acc']),
                    'repetition': rep
                })
    
    final_df = pd.DataFrame(final_results)
    
    # Box plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    sns.boxplot(data=final_df, x=param_name, y='final_val_acc', ax=axes[0])
    axes[0].set_title(f'Final Validation Accuracy vs {param_name}')
    axes[0].grid(True, alpha=0.3)
    
    sns.boxplot(data=final_df, x=param_name, y='final_train_acc', ax=axes[1])
    axes[1].set_title(f'Final Training Accuracy vs {param_name}')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{base_dir}/pqc_final_performance_{param_name}.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Summary statistics
    print(f"\n{param_name.upper()} SWEEP SUMMARY:")
    print("=" * 60)
    summary = final_df.groupby(param_name)['final_val_acc'].agg(['mean', 'std'])
    for param_val in param_values:
        if param_val in summary.index:
            mean_acc = summary.loc[param_val, 'mean']
            std_acc = summary.loc[param_val, 'std']
            print(f"{param_name.upper()} = {param_val}: {mean_acc:.3f} ± {std_acc:.3f}")
    
    # Best configuration
    best_param = final_df.groupby(param_name)['final_val_acc'].mean().idxmax()
    best_score = final_df.groupby(param_name)['final_val_acc'].mean().max()
    print(f"\nBest {param_name}: {best_param} (avg val_acc: {best_score:.3f})")
    
    return final_df
import numpy as np
import torch

from tqdm import tqdm

from generate_xai_mnist import XAIAnalyzer
from heatmaps_mnist import project_attribution_to_pixels, test_mask_single_method
from neural_network_mnist_train import MNISTDigitsClassifier
from typing import List
from torch.nn import functional as F
import matplotlib.pyplot as plt

def test_mask_all_methods(sample_idx: int, model: MNISTDigitsClassifier,
                          data_dict: dict, methods: List[str] = None, full_inverse: bool = True,
                          tol: float = 1e-8,
                          verbose: bool = False):
    """
    Test attribution mask for a single sample using all available methods.
        Args:
                sample_idx: index of the sample in the combined dataset to test
                model: trained MNISTDigitsClassifier model
                data_dict: dictionary with data and preprocessing objects
                methods: list of attribution methods to test
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for zero attribution check
                verbose: if True, print progress messages
        Returns:
                None, raises AssertionError if any test fails.
    """
    if methods is None:
        methods = ['gradient_x_input', 'integrated_gradients', 'lrp', 'kernel_shap', 'shapley']

    X_test = torch.FloatTensor(data_dict['X_test'])
    y_test = data_dict['y_test']
    (y0, y1) = data_dict['digit_pair']

    if sample_idx >= len(X_test):
        raise ValueError(f"sample_idx {sample_idx} is out of bounds for test set of size {len(X_test)}")
    
    sample_input = X_test[sample_idx:sample_idx+1]  # Shape (1, n_components)
    true_label = y_test[sample_idx]

    # Get model prediction
    with torch.no_grad():
        output = model(sample_input)
        predicted_class = output.argmax(dim=1).item()
        prediction_probs = F.softmax(output, dim=1).squeeze().numpy()

    # Initialize XAI analyzer
    xai_analyzer = XAIAnalyzer(model, data_dict)

    # Compute attributions
    if verbose:
        print(f"Computing attributions for sample {sample_idx}...")
        print(f"True label: {true_label}, Predicted: {predicted_class}")
        print(f"Prediction probabilities: {prediction_probs}")

    attributions_pca_scaled = xai_analyzer.compute_all_attributions(sample_input, predicted_class, methods, verbose=verbose)
    
    # Original image reconstruction (full inverse for data values)
    input_pca_scaled = data_dict['X_test'][sample_idx]  # PCA MaxAbs space
    input_pixels_unscaled_original = data_dict['X_test_original'][sample_idx]

    for method, attr_pca_scaled in attributions_pca_scaled.items():
        if verbose:
            print(f"Testing mask for method: {method}")
        
        test_mask_single_method(
            attr_pca_scaled.flatten(),
            input_pca_scaled,
            input_pixels_unscaled_original,
            data_dict,
            full_inverse=full_inverse,
            tol=tol
        )
        
        if verbose:
            print(f"✅ Mask test passed for method: {method}")

def test_conservation_single_method(
        output: np.ndarray,
        attribution_pca_scaled: np.ndarray,
        datum_pca_scaled: np.ndarray,
        datum_pixels: np.ndarray,
        data_dict: dict,
        full_inverse: bool = True,
        tol: float = 1e-8
        ):
        """
        Test conservation property for a single attribution method on one sample.
        Args.
                output: (2,) model output logits for the sample
                attribution_pca_scaled: (n_components,) attribution on MaxAbs-scaled PCA inputs (model input space)
                datum_pca_scaled: (n_components,) input representation on MaxAbs-scaled PCA space
                datum_pixels: (784,) original pixel-space input (flattened 28x28)
                data_dict: dictionary with 'pca', 'pca_scaler'
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for conservation check
        Returns:
                approximation_error: (2,) difference between sum of attributions and output value in PCA and pixel spaces.
        """
        approximation_error = np.zeros(2, dtype=float)
        # Compute model output for the predicted class
        predicted_class = np.argmax(output)
        output_value = output[predicted_class]

        # Check conservativity in PCA space
        total_relevance = np.sum(attribution_pca_scaled)
        if np.abs(total_relevance - output_value) > tol:
                approximation_error[0] = total_relevance - output_value
        
        # Check conservativity in pixel space
        pixel_attr = project_attribution_to_pixels(
            attribution_pca_scaled,
            datum_pca_scaled,
            datum_pixels,
            data_dict,
            full_inverse=full_inverse
            )
        total_relevance = np.sum(pixel_attr)
        if np.abs(total_relevance - output_value) > tol:
                approximation_error[1] = total_relevance - output_value
        return approximation_error

def test_conservation_all_methods(sample_idx: int, model: MNISTDigitsClassifier,
                          data_dict: dict, methods: List[str] = None, full_inverse: bool = True,
                          tol: float = 1e-8,
                          verbose: bool = False):
        """
        Test conservation property for all attribution methods on a single sample.
        Args:
                sample_idx: index of the sample in the combined dataset to test
                model: trained MNISTDigitsClassifier model
                data_dict: dictionary with data and preprocessing objects
                methods: list of attribution methods to test
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for conservation check
                verbose: if True, print progress messages
        Returns:
                approximation_error: dict mapping method names to (2,) difference between sum of attributions and output value in PCA and pixel spaces.
        """
        if methods is None:
                methods = ['gradient_x_input', 'integrated_gradients', 'lrp', 'kernel_shap', 'shapley']

        X_test = torch.FloatTensor(data_dict['X_test'])
        y_test = data_dict['y_test']
        (y0, y1) = data_dict['digit_pair']

        if sample_idx >= len(X_test):
                raise ValueError(f"sample_idx {sample_idx} is out of bounds for test set of size {len(X_test)}")
        
        sample_input = X_test[sample_idx:sample_idx+1]  # Shape (1, n_components)
        true_label = y_test[sample_idx]

        # Get model prediction
        with torch.no_grad():
                output = model(sample_input)
                predicted_class = output.argmax(dim=1).item()
                prediction_probs = F.softmax(output, dim=1).squeeze().numpy()

        # Initialize XAI analyzer
        xai_analyzer = XAIAnalyzer(model, data_dict)

        # Compute attributions
        if verbose:
                print(f"Computing attributions for sample {sample_idx}...")
                print(f"True label: {true_label}, Predicted: {predicted_class}")
                print(f"Prediction probabilities: {prediction_probs}")

        attributions_pca_scaled = xai_analyzer.compute_all_attributions(sample_input, predicted_class, methods, verbose=verbose)
        
        # Original image reconstruction (full inverse for data values)
        input_pca_scaled = data_dict['X_test'][sample_idx]  # PCA MaxAbs space
        input_pixels_unscaled_original = data_dict['X_test_original'][sample_idx]

        approximation_error = {}

        for method, attr_pca_scaled in attributions_pca_scaled.items():
                if verbose:
                        print(f"Testing conservation for method: {method}")
                
                approximation_error[method] = test_conservation_single_method(
                        output[0],
                        attr_pca_scaled.flatten().numpy(),
                        input_pca_scaled,
                        input_pixels_unscaled_original,
                        data_dict,
                        full_inverse=full_inverse,
                        tol=tol
                )
                
                if verbose:
                        if approximation_error[method][0] == 0 and approximation_error[method][1] == 0:
                                print(f"✅ Conservation test passed for method: {method}")
                        else:
                                print(f"❌ Conservation test failed for method: {method} --> PCA space error: {approximation_error[method][0]}, Pixel space error: {approximation_error[method][1]}")
        
        return approximation_error

def visualize_sample_attributions(
          sample_idx: int, model: MNISTDigitsClassifier,
          data_dict: dict, methods: List[str] = None,
          plot_dir: str = None,
          verbose: bool = False, full_inverse: bool = True):
    """
    Visualize attributions for a single sample using all available methods.
    full_inverse controls whether the full inverse preprocessing chain is applied when
    mapping attributions back to pixel space.
    """
    if methods is None:
        methods = ['gradient_x_input', 'integrated_gradients', 'lrp', 'kernel_shap', 'shapley']

    # Get sample data
    X_test = torch.FloatTensor(data_dict['X_test'])
    y_test = data_dict['y_test']
    (y0,y1) = data_dict['digit_pair']

    if sample_idx >= len(X_test):
        print(f"Sample index {sample_idx} out of range (max: {len(X_test)-1})")
        return

    sample_input = X_test[sample_idx:sample_idx+1]  # Keep batch dimension
    true_label = y_test[sample_idx]

    # Get model prediction
    with torch.no_grad():
        output = model(sample_input)
        predicted_class = output.argmax(dim=1).item()
        prediction_probs = F.softmax(output, dim=1).squeeze().numpy()

    # Initialize XAI analyzer
    xai_analyzer = XAIAnalyzer(model, data_dict)

    # Compute attributions
    if verbose:
        print(f"Computing attributions for sample {sample_idx}...")
        print(f"True label: {true_label}, Predicted: {predicted_class}")
        print(f"Prediction probabilities: {prediction_probs}")

    attributions = xai_analyzer.compute_all_attributions(sample_input, predicted_class, methods, verbose=verbose)

    # Original image reconstruction (full inverse for data values)
    input_pca_scaled = data_dict['X_test'][sample_idx]  # PCA MaxAbs space
    input_pca_unscaled = data_dict['pca_scaler'].inverse_transform(input_pca_scaled.reshape(1, -1)).flatten()
    input_pixels_reconstructed = data_dict['pca'].inverse_transform(input_pca_unscaled.reshape(1, -1)).flatten()
    input_pixels_unscaled_original = data_dict['X_test_original'][sample_idx]
    input_image_original = input_pixels_unscaled_original.reshape(28, 28)
    input_image_reconstructed = input_pixels_reconstructed.reshape(28, 28)


    # Create visualization
    n_methods = len(methods)
    fig, axes = plt.subplots(4, n_methods + 1, figsize=(4 * (n_methods + 1), 16))

    # ---------------------------------------------------------------
    # ROW 0: PCA Components
    # ---------------------------------------------------------------
    pca_components = data_dict['pca'].components_
    for i in range(min(n_methods+1, len(pca_components))):
        ax = axes[0, i]
        ax.imshow(pca_components[i].reshape(28,28), cmap='gray', interpolation='nearest')
        ax.set_title(f'PC {i}')
        ax.axis('off')

    # ---------------------------------------------------------------
    # ROW 1: PCA relevance + original PCA representation
    # ---------------------------------------------------------------
    orig_pca = input_pca_scaled
    axes[1, 0].bar(range(len(orig_pca)), orig_pca)
    axes[1, 0].set_title(f'Original PCA\nTrue:{true_label}, Pred:{predicted_class}')

    for j, method in enumerate(methods):
        if method in attributions:
            attr = attributions[method].squeeze().numpy()
            axes[1, j+1].bar(range(len(attr)), attr)
            axes[1, j+1].set_title(f'{method}\nPCA Relevance')
        # axes[1, j+1].set_xticks([])


     # ---------------------------------------------------------------
    # ROW 2–3: Pixel relevance
    # ---------------------------------------------------------------
    im0 = axes[2, 0].imshow(input_image_original, cmap='gray', interpolation='nearest')
    plt.colorbar(im0, ax=axes[2,0])
    axes[2, 0].set_title(f'Original\nTrue: {true_label}, Pred: {predicted_class}')
    axes[2, 0].axis('off')
        # elif row == 3:
        #     axes[row, 0].set_title(f'Probabilities:\n[{prediction_probs[0]:.3f}, {prediction_probs[1]:.3f}]')
    im1 = axes[3, 0].imshow(input_image_reconstructed, cmap='gray', interpolation='nearest')
    plt.colorbar(im1, ax=axes[3,0])
    axes[3, 0].set_title('Reconstructed from PCA')
    axes[3, 0].axis('off')

    # Plot attributions
    for idx, method in enumerate(methods):
        if method in attributions:
            attr = attributions[method].squeeze().numpy()  # (n_components,)

            # Transform attribution back to pixel space (full inverse by default)
            attr_pixels = project_attribution_to_pixels(attr, input_pca_scaled, input_pixels_unscaled_original, data_dict, full_inverse=full_inverse)
            vmax = np.max(np.abs(attr_pixels))
            vmin = -vmax

            # Row 1: Raw attribution heatmap
            im1 = axes[2, idx + 1].imshow(attr_pixels, cmap='RdBu_r', interpolation='nearest', vmax=vmax, vmin=vmin)
            axes[2, idx + 1].set_title(f'{method.replace("_", " ").title()}\nPixel Attribution')
            axes[2, idx + 1].axis('off')
            plt.colorbar(im1, ax=axes[2, idx + 1], fraction=0.046, pad=0.04)

            # Row 3: Attribution overlay
            axes[3, idx + 1].imshow(input_image_original, cmap='gray', alpha=0.7, interpolation='nearest')
            im3 = axes[3, idx + 1].imshow(attr_pixels, cmap='RdBu_r', alpha=0.55, interpolation='nearest', vmax=vmax, vmin=vmin)
            axes[3, idx + 1].set_title(f'{method.replace("_", " ").title()}\nOverlay')
            axes[3, idx + 1].axis('off')
            plt.colorbar(im3, ax=axes[3, idx + 1], fraction=0.046, pad=0.04)

            if verbose:
                print(f"{method} attribution stats (model space): mean={attr.mean():.4f}, std={attr.std():.4f}, range=[{attr.min():.4f},{attr.max():.4f}]")
                print(f"{method} attribution stats (pixel space): mean={attr_pixels.mean():.4f}, std={attr_pixels.std():.4f}, range=[{attr_pixels.min():.4f},{attr_pixels.max():.4f}]")
        else:
            for row in range(4):
                axes[row, idx + 1].text(0.5, 0.5, f'{method}\nFailed', ha='center', va='center', transform=axes[row, idx + 1].transAxes)
                axes[row, idx + 1].axis('off')

    plt.tight_layout()

    plt.savefig(f"{plot_dir}/summary_sample_{sample_idx}.png")
    plt.show()

    return attributions



def provide_random_samples(n_samples: int,
                           results: dict,
                           verbose: bool = False
                           ):

    # Analyze specific samples - let's look at some correctly and incorrectly classified examples
    data_dict = results['data_dict']
    test_preds = results['test_predictions']
    test_targets = results['test_targets']

    # Find some interesting samples
    correct_predictions = test_preds == test_targets
    incorrect_predictions = ~correct_predictions

    if verbose:
        print(f"Total test samples: {len(test_preds)}")
        print(f"Correct predictions: {np.sum(correct_predictions)} ({np.mean(correct_predictions):.3f})")
        print(f"Incorrect predictions: {np.sum(incorrect_predictions)} ({np.mean(incorrect_predictions):.3f})")

    # Find examples of each type
    correct_indices = np.where(correct_predictions)[0]
    incorrect_indices = np.where(incorrect_predictions)[0]

    # Randomly sample from correct and incorrect indices, for both classes
    correct_class_0 = [idx for idx in correct_indices if test_targets[idx] == 0]
    correct_class_1 = [idx for idx in correct_indices if test_targets[idx] == 1]
    incorrect_class_0 = [idx for idx in incorrect_indices if test_targets[idx] == 0]
    incorrect_class_1 = [idx for idx in incorrect_indices if test_targets[idx] == 1]

    # Select samples to analyze
    samples_to_analyze = []

    # Add a balanced mix of correctly and incorrectly classified samples for each class
    n_correct_0 = min(len(correct_class_0), n_samples // 4)
    n_correct_1 = min(len(correct_class_1), n_samples // 4)
    n_incorrect_0 = min(len(incorrect_class_0), n_samples // 4)
    n_incorrect_1 = min(len(incorrect_class_1), n_samples // 4)

    if verbose:
        print(f"Sampling {n_correct_0} correct class 0, {n_correct_1} correct class 1, {n_incorrect_0} incorrect class 0, {n_incorrect_1} incorrect class 1")

    samples_to_analyze.extend([idx for idx in np.random.choice(correct_class_0, n_correct_0, replace=False)])
    samples_to_analyze.extend([idx for idx in np.random.choice(correct_class_1, n_correct_1, replace=False)])
    samples_to_analyze.extend([idx for idx in np.random.choice(incorrect_class_0, n_incorrect_0, replace=False)])
    samples_to_analyze.extend([idx for idx in np.random.choice(incorrect_class_1, n_incorrect_1, replace=False)])

    if verbose:
        print(f"\nAnalyzing samples: {samples_to_analyze}")

    return samples_to_analyze

def compute_batch_attributions(model: MNISTDigitsClassifier, data_dict: dict, 
                             n_samples_per_class: int = 50, methods: List[str] = None, verbose: bool = False):
    """
    Compute attributions for multiple samples per class and return statistics.
    Uses project_attribution_to_pixels with full inverse preprocessing (MaxAbs -> PCA).
    Also returns average inputs in PCA and pixel spaces, both combined and per class.
    """
    if methods is None:
        methods = ['gradient_x_input', 'integrated_gradients', 'lrp', 'kernel_shap', 'shapley']

    X_test = torch.FloatTensor(data_dict['X_test'])
    y_test = data_dict['y_test']

    # Initialize XAI analyzer
    xai_analyzer = XAIAnalyzer(model, data_dict)

    # Results storage
    results = {
        'attributions_by_class': {0: {}, 1: {}},
        'pixel_attributions_by_class': {0: {}, 1: {}},
        'statistics': {},
        'inputs_by_class': {
            0: {'pca': [], 'pixel': []},
            1: {'pca': [], 'pixel': []}
        },
        'average_inputs': {
            'combined': {'mean_pca': None, 'mean_pixel': None},
            'per_class': {
                0: {'mean_pca': None, 'mean_pixel': None},
                1: {'mean_pca': None, 'mean_pixel': None}
            }
        }
    }

    for method in methods:
        results['attributions_by_class'][0][method] = []
        results['attributions_by_class'][1][method] = []
        results['pixel_attributions_by_class'][0][method] = []
        results['pixel_attributions_by_class'][1][method] = []

    # Get samples for each class
    class_0_indices = np.where(y_test == 0)[0][:n_samples_per_class]
    class_1_indices = np.where(y_test == 1)[0][:n_samples_per_class]

    if verbose:
        print(f"Computing attributions for {len(class_0_indices)} samples from class 0...")
        print(f"Computing attributions for {len(class_1_indices)} samples from class 1...")

    # Process each class
    for class_idx, indices in enumerate([class_0_indices, class_1_indices]):
        if verbose:
            print(f"\nProcessing Class {class_idx}...")

        progress_bar = tqdm(indices, desc=f"Class {class_idx}") if verbose else indices
        for sample_idx in progress_bar:
            sample_input = X_test[sample_idx:sample_idx+1]
            sample_input_pixels = data_dict['X_test_original'][sample_idx]  # Pixel space

            # Track model inputs used for attribution aggregation.
            results['inputs_by_class'][class_idx]['pca'].append(sample_input.squeeze(0).numpy())
            results['inputs_by_class'][class_idx]['pixel'].append(sample_input_pixels)

            # Explain the true class, matching the PQC pipeline's convention
            # for class-averaged attributions
            sample_attributions = xai_analyzer.compute_all_attributions(
                sample_input, class_idx, methods, verbose=False
            )

            # Store results
            for method in methods:
                if method in sample_attributions:
                    attr_pca_scaled = sample_attributions[method].squeeze().numpy()  # model input space (MaxAbs-scaled PCA)
                    # Full inverse projection to pixel space
                    attr_pixels = project_attribution_to_pixels(attr_pca_scaled, sample_input, sample_input_pixels, data_dict, full_inverse=True)

                    results['attributions_by_class'][class_idx][method].append(attr_pca_scaled)
                    results['pixel_attributions_by_class'][class_idx][method].append(attr_pixels)

    # Compute average inputs (combined + per class) in PCA and pixel spaces.
    class_0_pca = np.array(results['inputs_by_class'][0]['pca'])
    class_1_pca = np.array(results['inputs_by_class'][1]['pca'])
    class_0_pixel = np.array(results['inputs_by_class'][0]['pixel'])
    class_1_pixel = np.array(results['inputs_by_class'][1]['pixel'])

    if class_0_pca.size > 0:
        results['average_inputs']['per_class'][0]['mean_pca'] = np.mean(class_0_pca, axis=0)
    if class_1_pca.size > 0:
        results['average_inputs']['per_class'][1]['mean_pca'] = np.mean(class_1_pca, axis=0)
    if class_0_pixel.size > 0:
        results['average_inputs']['per_class'][0]['mean_pixel'] = np.mean(class_0_pixel, axis=0)
    if class_1_pixel.size > 0:
        results['average_inputs']['per_class'][1]['mean_pixel'] = np.mean(class_1_pixel, axis=0)

    combined_pca = np.concatenate([arr for arr in [class_0_pca, class_1_pca] if arr.size > 0], axis=0) if (class_0_pca.size > 0 or class_1_pca.size > 0) else np.array([])
    combined_pixel = np.concatenate([arr for arr in [class_0_pixel, class_1_pixel] if arr.size > 0], axis=0) if (class_0_pixel.size > 0 or class_1_pixel.size > 0) else np.array([])

    if combined_pca.size > 0:
        results['average_inputs']['combined']['mean_pca'] = np.mean(combined_pca, axis=0)
    if combined_pixel.size > 0:
        results['average_inputs']['combined']['mean_pixel'] = np.mean(combined_pixel, axis=0)
    
    # Compute statistics
    for method in methods:
        method_stats = {}
        for class_idx in [0, 1]:
            if method in results['attributions_by_class'][class_idx]:
                pca_attrs = np.array(results['attributions_by_class'][class_idx][method])          # (N, n_components)
                pixel_attrs = np.array(results['pixel_attributions_by_class'][class_idx][method])  # (N, 28, 28)

                method_stats[f'class_{class_idx}'] = {
                    'mean_pca': np.mean(pca_attrs, axis=0),
                    'std_pca': np.std(pca_attrs, axis=0),
                    'mean_pixel': np.mean(pixel_attrs, axis=0),
                    'std_pixel': np.std(pixel_attrs, axis=0),
                    'mean_abs_pca': np.mean(np.abs(pca_attrs), axis=0),
                    'mean_abs_pixel': np.mean(np.abs(pixel_attrs), axis=0),
                    'sparsity_pca': np.mean(np.abs(pca_attrs) < 0.01),
                    'sparsity_pixel': np.mean(np.abs(pixel_attrs) < 0.01)
                }
        results['statistics'][method] = method_stats

    return results

def create_attribution_summary_heatmaps(batch_results: dict, n_components: int, plot_dir: str):
    """
    Plot per-method attribution heatmaps: mean, mean-absolute, and aggregate
    statistics (component importance, class differences, method correlation).
    """
    methods = list(batch_results['statistics'].keys())
    n_methods = len(methods)

    N_COMPONENTS = n_components
    
    # 1. Mean Attribution Heatmaps (Raw values)
    print("Creating mean attribution heatmaps...")
    fig, axes = plt.subplots(3, n_methods, figsize=(5 * n_methods, 12))
    
    for i, method in enumerate(methods):
        if method in batch_results['statistics']:
            stats = batch_results['statistics'][method]
            
            # Row 1: Combined (all classes)
            mean_combined = (stats['class_0']['mean_pixel'] + stats['class_1']['mean_pixel']) / 2
            vmax = np.max(np.abs(mean_combined))
            vmin = -vmax
            im1 = axes[0, i].imshow(mean_combined, cmap='RdBu_r', interpolation='nearest', vmin=vmin, vmax=vmax)
            axes[0, i].set_title(f'{method.replace("_", " ").title()}\nMean Attribution (All)')
            axes[0, i].axis('off')
            plt.colorbar(im1, ax=axes[0, i], shrink=0.8)
            
            # Row 2: Class 0
            vmax = np.max(np.abs(stats['class_0']['mean_pixel']))
            vmin = -vmax
            im2 = axes[1, i].imshow(stats['class_0']['mean_pixel'], cmap='RdBu_r', interpolation='nearest', vmin=vmin, vmax=vmax)
            axes[1, i].set_title(f'{method.replace("_", " ").title()}\nMean Attribution (Class 0)')
            axes[1, i].axis('off')
            plt.colorbar(im2, ax=axes[1, i], shrink=0.8)
            
            # Row 3: Class 1
            vmax = np.max(np.abs(stats['class_1']['mean_pixel']))
            vmin = -vmax
            im3 = axes[2, i].imshow(stats['class_1']['mean_pixel'], cmap='RdBu_r', interpolation='nearest', vmin=vmin, vmax=vmax)
            axes[2, i].set_title(f'{method.replace("_", " ").title()}\nMean Attribution (Class 1)')
            axes[2, i].axis('off')
            plt.colorbar(im3, ax=axes[2, i], shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/nn_mean_attribution_heatmaps_{N_COMPONENTS}pca.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Mean Absolute Attribution Heatmaps
    print("Creating mean absolute attribution heatmaps...")
    fig, axes = plt.subplots(3, n_methods, figsize=(5 * n_methods, 12))
    
    for i, method in enumerate(methods):
        if method in batch_results['statistics']:
            stats = batch_results['statistics'][method]
            
            # Row 1: Combined (all classes)
            mean_abs_combined = (stats['class_0']['mean_abs_pixel'] + stats['class_1']['mean_abs_pixel']) / 2
            im1 = axes[0, i].imshow(mean_abs_combined, cmap='Reds', interpolation='nearest')
            axes[0, i].set_title(f'{method.replace("_", " ").title()}\nMean |Attribution| (All)')
            axes[0, i].axis('off')
            plt.colorbar(im1, ax=axes[0, i], shrink=0.8)
            
            # Row 2: Class 0
            im2 = axes[1, i].imshow(stats['class_0']['mean_abs_pixel'], cmap='Reds', interpolation='nearest')
            axes[1, i].set_title(f'{method.replace("_", " ").title()}\nMean |Attribution| (Class 0)')
            axes[1, i].axis('off')
            plt.colorbar(im2, ax=axes[1, i], shrink=0.8)
            
            # Row 3: Class 1
            im3 = axes[2, i].imshow(stats['class_1']['mean_abs_pixel'], cmap='Reds', interpolation='nearest')
            axes[2, i].set_title(f'{method.replace("_", " ").title()}\nMean |Attribution| (Class 1)')
            axes[2, i].axis('off')
            plt.colorbar(im3, ax=axes[2, i], shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/nn_mean_absolute_attribution_heatmaps_{N_COMPONENTS}pca.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Attribution Statistics Comparison
    print("Creating attribution statistics comparison...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Mean absolute attribution per method (PCA space)
    method_means_pca = []
    method_means_pixel = []
    sparsity_pca = []
    sparsity_pixel = []
    
    for method in methods:
        if method in batch_results['statistics']:
            stats = batch_results['statistics'][method]
            
            # Combine class statistics
            pca_mean = (np.mean(np.abs(stats['class_0']['mean_pca'])) + 
                       np.mean(np.abs(stats['class_1']['mean_pca']))) / 2
            pixel_mean = (np.mean(np.abs(stats['class_0']['mean_abs_pixel'])) + 
                         np.mean(np.abs(stats['class_1']['mean_abs_pixel']))) / 2
            
            method_means_pca.append(pca_mean)
            method_means_pixel.append(pixel_mean)
            sparsity_pca.append((stats['class_0']['sparsity_pca'] + stats['class_1']['sparsity_pca']) / 2)
            sparsity_pixel.append((stats['class_0']['sparsity_pixel'] + stats['class_1']['sparsity_pixel']) / 2)
    
    method_labels = [m.replace('_', ' ').title() for m in methods]
    colors = ['blue', 'green', 'red', 'purple', 'yellow'][:len(methods)]
    
    # Plot 1: Mean absolute attribution (PCA space)
    bars = axes[0, 0].bar(method_labels, method_means_pca, color=colors, alpha=0.7)
    axes[0, 0].set_title('Mean |Attribution| (PCA Space)')
    axes[0, 0].set_ylabel('Mean |Attribution|')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, method_means_pca):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 2: Mean absolute attribution (Pixel space)
    bars = axes[0, 1].bar(method_labels, method_means_pixel, color=colors, alpha=0.7)
    axes[0, 1].set_title('Mean |Attribution| (Pixel Space)')
    axes[0, 1].set_ylabel('Mean |Attribution|')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, method_means_pixel):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 3: Sparsity comparison (PCA space)
    bars = axes[0, 2].bar(method_labels, sparsity_pca, color=colors, alpha=0.7)
    axes[0, 2].set_title('Attribution Sparsity (PCA Space)')
    axes[0, 2].set_ylabel('Fraction Near-Zero')
    axes[0, 2].tick_params(axis='x', rotation=45)
    axes[0, 2].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, sparsity_pca):
        height = bar.get_height()
        axes[0, 2].text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 4: Component importance per method (PCA space)
    axes[1, 0].set_title('PCA Component Importance by Method')
    axes[1, 0].set_xlabel('PCA Component')
    axes[1, 0].set_ylabel('Mean |Attribution|')
    
    for i, method in enumerate(methods):
        if method in batch_results['statistics']:
            stats = batch_results['statistics'][method]
            combined_importance = (np.abs(stats['class_0']['mean_pca']) + 
                                 np.abs(stats['class_1']['mean_pca'])) / 2
            axes[1, 0].plot(range(1, len(combined_importance) + 1), combined_importance, 
                          'o-', label=method.replace('_', ' ').title(), color=colors[i])
    
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xticks(range(1, N_COMPONENTS + 1))
    axes[1, 0].set_xticklabels([f'PC{i}' for i in range(1, N_COMPONENTS + 1)])
    
    # Plot 5: Class difference analysis
    axes[1, 1].set_title('Attribution Difference (Class 1 - Class 0)')
    axes[1, 1].set_xlabel('Method')
    axes[1, 1].set_ylabel('Mean Difference')
    
    class_diffs = []
    for method in methods:
        if method in batch_results['statistics']:
            stats = batch_results['statistics'][method]
            diff = np.mean(np.abs(stats['class_1']['mean_pixel'])) - np.mean(np.abs(stats['class_0']['mean_pixel']))
            class_diffs.append(diff)
    
    bars = axes[1, 1].bar(method_labels, class_diffs, color=colors, alpha=0.7)
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Plot 6: Method correlation matrix
    axes[1, 2].set_title('Method Correlation Matrix')
    
    # Compute correlation between methods
    method_vectors = []
    for method in methods:
        if method in batch_results['statistics']:
            stats = batch_results['statistics'][method]
            # Flatten all class data for correlation
            combined = np.concatenate([
                stats['class_0']['mean_pixel'].flatten(),
                stats['class_1']['mean_pixel'].flatten()
            ])
            method_vectors.append(combined)
    
    if len(method_vectors) > 1:
        correlation_matrix = np.corrcoef(method_vectors)
        im = axes[1, 2].imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 2].set_xticks(range(len(method_labels)))
        axes[1, 2].set_yticks(range(len(method_labels)))
        axes[1, 2].set_xticklabels(method_labels, rotation=45)
        axes[1, 2].set_yticklabels(method_labels)
        
        # Add correlation values
        for i in range(len(method_labels)):
            for j in range(len(method_labels)):
                text = axes[1, 2].text(j, i, f'{correlation_matrix[i, j]:.2f}',
                                    ha="center", va="center", color="black", fontsize=10)
        
        plt.colorbar(im, ax=axes[1, 2], shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(f"{plot_dir}/nn_attribution_statistics_analysis_{N_COMPONENTS}pca.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return method_means_pca, method_means_pixel, sparsity_pca
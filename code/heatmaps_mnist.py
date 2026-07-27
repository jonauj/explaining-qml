import numpy as np
from class_MNISTExperiment import MNISTExperiment
import torch
import matplotlib.pyplot as plt
from typing import List

def project_attribution_to_pixels(attribution_pca_scaled: np.ndarray,
                                  datum_pca_scaled: np.ndarray,
                                  datum_pixels: np.ndarray,
                                  ex: MNISTExperiment, full_inverse: bool = True):
    """
    Map an attribution vector defined on MaxAbs-scaled PCA features back to original pixel space (28x28).

    Forward preprocessing:
        X_orig --(PCA)--> X_pca --(MaxAbsScaler)--> X_pca_scaled

    Given attribution R_z on X_pca_scaled:
        R_pca      = R_z * scale_maxabs
        R_orig   = components_.T @ R_pca

    Args:
        attribution_pca_scaled: (n_components,) attribution in MaxAbs-scaled PCA space
        datum_pca_scaled: (n_components,) input representation on MaxAbs-scaled PCA space
        datum_pixels: (784,) original pixel-space input (flattened 28x28)
        ex: MNISTExperiment instance whose ex.data contains 'pca' and 'pca_scaler',
            or such a data dict directly (as used by the NN pipeline)
        full_inverse: if False uses approximate shortcut (components_.T @ attribution)
    Returns:
        (28,28) ndarray pixel attribution
    """
    data = ex.data if hasattr(ex, 'data') else ex

    # handle torch tensors
    if not isinstance(datum_pca_scaled, np.ndarray):
        datum_pca_scaled = datum_pca_scaled.detach().cpu().numpy()
    datum_pca_scaled = np.ravel(datum_pca_scaled)
    if not isinstance(datum_pixels, np.ndarray):
        datum_pixels = datum_pixels.detach().cpu().numpy()
    datum_pixels = np.ravel(datum_pixels)

    datum_pca_unscaled = data['pca_scaler'].inverse_transform(datum_pca_scaled.reshape(1, -1)).flatten()

    pca = data['pca']
    if not full_inverse:
        approx = pca.components_.T @ attribution_pca_scaled
        return approx.reshape(28, 28)
    
    # 1. Undo MaxAbs scaling via chain rule (multiply by scale_)
    pca_scaler = data['pca_scaler'] # pca_scaler.scale_.shape == (n_components,)
    R_pca = attribution_pca_scaled * pca_scaler.scale_

    # 2. Compute stable R(z)/z
    eps = 1e-12
    safe_z = np.where(np.abs(datum_pca_unscaled) < eps, 0.0, datum_pca_unscaled)
    R_pca_div_z = R_pca / safe_z
    R_pca_div_z = np.nan_to_num(R_pca_div_z, nan=0.0, posinf=0.0, neginf=0.0)

    # 3. Propagate through PCA (components_: shape (n_components, n_original_features))
    # Need gradient w.r.t. standardized original features (X_scaled)
    R_scaled = pca.components_.T @ R_pca_div_z # shape (784,)
    R_orig = datum_pixels * R_scaled  # elementwise multiplication

    return R_orig.reshape(28, 28)

def test_mask_single_method(
        attribution_pca_scaled: np.ndarray,
        datum_pca_scaled: np.ndarray,
        datum_pixels: np.ndarray,
        ex: MNISTExperiment,
        full_inverse: bool = True,
        tol: float = 1e-8):
    """
    Make sure attributions projected on pixels are 0 for pixels that are 0 in the original image.
        Args:
                attribution_pca_scaled: (n_components,) attribution on MaxAbs-scaled PCA inputs (model input space)
                datum_pca_scaled: (n_components,) input representation on MaxAbs-scaled PCA space
                datum_pixels: (784,) original pixel-space input (flattened 28x28)
                ex: MNISTExperiment (or a data dict with 'pca'/'pca_scaler'),
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for zero attribution check
        Returns:
                None, raises AssertionError if test fails.
    """
    pixel_attr = project_attribution_to_pixels(
        attribution_pca_scaled,
        datum_pca_scaled,
        datum_pixels,
        ex=ex,
        full_inverse=full_inverse
        )
    pixel_attr = np.ravel(pixel_attr)
    datum_pixels = np.ravel(datum_pixels)
    
    zero_pixel_indices = np.where(datum_pixels == 0)[0]
    if len(zero_pixel_indices) == 0:
        print("No zero pixels in the original image to test.")
        return

    # Check that attributions for zero pixels are also zero (within tolerance)
    for idx in zero_pixel_indices:
        attr_value = pixel_attr[idx]
        assert np.abs(attr_value) < tol, f"Attribution for zero pixel at centered index {idx} is not zero: {attr_value}"

def test_mask_all_methods(random_sample_idx: int, random_class_idx: int,
                          explanation_results: dict,
                          ex: MNISTExperiment,
                          methods: list[str] = None, full_inverse: bool = True,
                          tol: float = 1e-8,
                          verbose: bool = False):
    """
    Test attribution mask for a single sample using all available methods.
        Args:
                random_sample_idx: index of the sample in the combined dataset to test
                random_class_idx: index of the class in the digit pair to test
                explanation_results: dictionary with computed attributions for all methods
                ex: MNISTExperiment,
                methods: list of attribution methods to test
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for zero attribution check
                verbose: if True, print progress messages
        Returns:
                None, raises AssertionError if any test fails.
    """
    if methods is None:
        methods = ['taylor_one', 'taylor_infinity', 'shapley', 'qlrp', 'grad x input', 'integrated_gradients']
    random_indices = explanation_results['random_indices']
    methods_key_map = {
        'taylor_one': 'to_relevances',
        'taylor_infinity': 'tf_relevances',
        'shapley': 'shapley_values',
        'qlrp': 'qlrp_relevances',
        'grad x input': 'gradient_x_input',
        'integrated_gradients': 'integrated_gradients',
    }
    data_dict = ex.data

    # Validation
    if not (0 <= random_class_idx < ex.num_classes):
        raise ValueError('random_class_idx out of range')
    if random_class_idx >= random_indices.shape[0]:
        raise ValueError('random_indices class dimension mismatch')
    if not (0 <= random_sample_idx < random_indices.shape[1]):
        raise IndexError('random_sample_idx out of range for provided random_indices')

    X_combined_final = torch.FloatTensor(data_dict['X_combined_final'])

    random_indices = explanation_results['random_indices']
    sample_idx = random_indices[random_class_idx][random_sample_idx]

    if sample_idx >= len(X_combined_final):
        raise ValueError(f"sample_idx {sample_idx} is out of bounds for combined dataset of size {len(X_combined_final)}")
    
    # Original image reconstruction (full inverse for data values)
    input_pca_scaled = data_dict['X_combined_final'][sample_idx]  # PCA MaxAbs space
    input_pixels_original = data_dict['original_data'][sample_idx]

    for method in methods:
        if verbose:
            print(f"Testing mask for method: {method}")
        method_name = methods_key_map[method]
        attribution_pca_scaled = explanation_results[method_name][random_class_idx, random_sample_idx]
        test_mask_single_method(
            attribution_pca_scaled,
            input_pca_scaled,
            input_pixels_original,
            ex=ex,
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
        ex: MNISTExperiment,
        target_class: int,
        full_inverse: bool = True,
        tol: float = 1e-8):
    """
        Test conservation property for a single attribution method on one sample.
        Args:
                output: (n_classes,) model output vector for the sample
                attribution_pca_scaled: (n_components,) attribution on MaxAbs-scaled PCA inputs (model input space)
                datum_pca_scaled: (n_components,) input representation on MaxAbs-scaled PCA space
                datum_pixels: (784,) original pixel-space input (flattened 28x28)
                ex: MNISTExperiment,
                target_class: class index the attribution was computed for; the
                    attribution sum is compared against output[target_class]
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for zero attribution check
        Returns:
                approximation_error: (2,) difference between sum of attributions and output value in PCA and pixel spaces.
    """
    approximation_error = np.zeros(2, dtype=float)
    # Compare against the output of the class the attribution targets
    # (not argmax: for misclassified samples these differ).
    output_value = output[target_class]

    # Check conservativity in PCA space
    total_relevance = np.sum(attribution_pca_scaled)
    if np.abs(total_relevance - output_value) > tol:
        approximation_error[0] = total_relevance - output_value
    
    # Check conservativity in pixel space
    pixel_attr = project_attribution_to_pixels(
        attribution_pca_scaled,
        datum_pca_scaled,
        datum_pixels,
        ex=ex,
        full_inverse=full_inverse
        )
    total_relevance = np.sum(pixel_attr)
    if np.abs(total_relevance - output_value) > tol:
        approximation_error[1] = total_relevance - output_value
    return approximation_error

def test_conservation_all_methods(
        random_sample_idx: int,
        random_class_idx: int,
        explanation_results: dict,
        ex: MNISTExperiment,
        methods: list[str] = None,
        full_inverse: bool = True,
        tol: float = 1e-8,
        verbose: bool = False
    ):
    """
    Test conservation property for all attribution methods on a single sample.
        Args:
                random_sample_idx: index of the sample in the combined dataset to test
                random_class_idx: index of the class in the digit pair to test
                explanation_results: dictionary with computed attributions for all methods
                ex: MNISTExperiment,
                methods: list of attribution methods to test
                full_inverse: if False, use legacy shortcut components_.T @ attribution (skips rescaling)
                tol: tolerance for zero attribution check
                verbose: if True, print progress messages
        Returns:
                approximation_error: dict mapping method names to (2,) difference between sum of attributions and output value in PCA and pixel spaces.
    """
    if methods is None:
        methods = ['taylor_one', 'taylor_infinity', 'shapley', 'qlrp', 'grad x input', 'integrated_gradients']
    random_indices = explanation_results['random_indices']
    methods_key_map = {
        'taylor_one': 'to_relevances',
        'taylor_infinity': 'tf_relevances',
        'shapley': 'shapley_values',
        'qlrp': 'qlrp_relevances',
        'grad x input': 'gradient_x_input',
        'integrated_gradients': 'integrated_gradients',
    }
    data_dict = ex.data

    # Validation
    if not (0 <= random_class_idx < ex.num_classes):
        raise ValueError('random_class_idx out of range')
    if random_class_idx >= random_indices.shape[0]:
        raise ValueError('random_indices class dimension mismatch')
    if not (0 <= random_sample_idx < random_indices.shape[1]):
        raise IndexError('random_sample_idx out of range for provided random_indices')

    X_combined_final = torch.FloatTensor(data_dict['X_combined_final'])
    y_combined = data_dict['y_combined']
    (y0, y1) = data_dict['digit_pair']

    random_indices = explanation_results['random_indices']
    sample_idx = random_indices[random_class_idx][random_sample_idx]

    if sample_idx >= len(X_combined_final):
        raise ValueError(f"sample_idx {sample_idx} is out of bounds for combined dataset of size {len(X_combined_final)}")
    
    sample_input = X_combined_final[sample_idx:sample_idx+1]  # Shape (1, n_components)
    true_label = y_combined[sample_idx]
    # Get model prediction
    with torch.no_grad():
        output = explanation_results['preds'][random_class_idx, random_sample_idx]
        predicted_class = np.argmax(output)

    if verbose:
        print(f"Computing attributions for sample {sample_idx}...")
        print(f"True label: {true_label}, Predicted: {predicted_class}")
        print(f"Model output: {output}")

    approximation_error = {}
    
    # Original image reconstruction (full inverse for data values)
    input_pca_scaled = data_dict['X_combined_final'][sample_idx]
    input_pixels_unscaled_original = data_dict['original_data'][sample_idx]

    for method in methods:
        if verbose:
            print(f"Testing mask for method: {method}")
        method_name = methods_key_map[method]
        attribution_pca_scaled = explanation_results[method_name][random_class_idx, random_sample_idx]
        approximation_error[method] = test_conservation_single_method(
            output,
            attribution_pca_scaled,
            input_pca_scaled,
            input_pixels_unscaled_original,
            ex=ex,
            target_class=random_class_idx,
            full_inverse=full_inverse,
            tol=tol
        )
        
        if verbose:
            if approximation_error[method][0] == 0:
                print(f"✅ PCA-conservation test passed for method: {method}")
            else:
                print(f"❌ PCA-conservation test failed for method: {method}\n\t--> PCA space error: {approximation_error[method][0]:.2f}")
            if approximation_error[method][1] == 0:
                print(f"✅ Pixel-conservation test passed for method: {method}")
            else:
                print(f"❌ Pixel-conservation test failed for method: {method}\n\t--> Pixel space error: {approximation_error[method][1]:.2f}")

def visualize_single_sample_pqc(
    random_sample_idx: int,
    random_class_idx: int,
    ex: MNISTExperiment,
    explanation_results: dict,
    methods=None,
    xai_dir: str = None,
    full_inverse: bool = True,
    verbose: bool = False,
    save: bool = True,
):
    """
    Visualize attribution methods for a sampled (class, sample) pair mapped to its global dataset index.

    Args:
        random_sample_idx: Position inside the sampled subset for this class.
        random_class_idx: Target class index.
        ex: Experiment instance.
        explanation_results: Dictionary containing attribution results for all methods.
        methods: List of methods to include (default all).
        xai_dir: Directory to save visualizations. If None, visualizations will not be saved.
        full_inverse: Apply full inverse preprocessing when projecting to pixels.
        verbose: Print progress messages.
        save: Save figure.

    Returns:
        Dict[str, np.ndarray]: Pixel-space maps per method.
    """
    if methods is None:
        methods = ['taylor_one', 'taylor_infinity', 'shapley', 'qlrp', 'grad x input', 'integrated_gradients']

    methods_key_map = {
        'taylor_one': 'to_relevances',
        'taylor_infinity': 'tf_relevances',
        'shapley': 'shapley_values',
        'qlrp': 'qlrp_relevances',
        'grad x input': 'gradient_x_input',
        'integrated_gradients': 'integrated_gradients'
    }
    random_indices = explanation_results['random_indices']
    # Validation
    if not (0 <= random_class_idx < ex.num_classes):
        raise ValueError('random_class_idx out of range')
    if random_class_idx >= random_indices.shape[0]:
        raise ValueError('random_indices class dimension mismatch')
    if not (0 <= random_sample_idx < random_indices.shape[1]):
        raise IndexError('random_sample_idx out of range for provided random_indices')

    sample_idx = random_indices[random_class_idx, random_sample_idx]

    data_dict = ex.data

    X_combined_final = torch.FloatTensor(data_dict['X_combined_final'])
    y_combined = data_dict['y_combined']
    (y0, y1) = data_dict['digit_pair']

    sample_input = X_combined_final[sample_idx:sample_idx+1]  # Shape (1, n_components)
    true_label = y_combined[sample_idx]

    # Get model prediction
    with torch.no_grad():
        output = explanation_results['preds'][random_class_idx, random_sample_idx]
        predicted_class = np.argmax(output)

    # Collect model-space attributions
    method_attr = {}
    for method in methods:
        method_name = methods_key_map[method]
        method_attr[method] = explanation_results[method_name][random_class_idx, random_sample_idx]

    input_pca_scaled = sample_input[0]  # PCA MaxAbs space
    input_pca_unscaled = ex.data['pca_scaler'].inverse_transform(input_pca_scaled.reshape(1, -1)).flatten()
    input_pixels_reconstructed = ex.data['pca'].inverse_transform(input_pca_unscaled.reshape(1, -1)).flatten()
    input_pixels_original = data_dict['original_data'][sample_idx]
    input_image_original = input_pixels_original.reshape(28, 28)
    input_image_reconstructed = input_pixels_reconstructed.reshape(28, 28)

    pixel_maps = {}

    # Create visualization
    n_methods = len(methods)
    fig, axes = plt.subplots(4, n_methods + 1, figsize=(4 * (n_methods + 1), 16))

    # Row 0: PCA components

    pca_components = ex.data['pca'].components_
    for i in range(min(n_methods+1,len(pca_components))):
        ax = axes[0, i]
        ax.imshow(pca_components[i].reshape(28, 28), cmap='gray', interpolation='nearest')
        ax.set_title(f"PCA Comp {i}")
        ax.axis('off')

    # Row 1: original PCA representation + PCA relevance

    orig_pca = input_pca_scaled
    axes[1, 0].bar(np.arange(len(orig_pca)), orig_pca)
    axes[1, 0].set_title(f'Original PCA\nTrue:{true_label}, Pred:{predicted_class}')

    for j, method in enumerate(methods):
        attr = method_attr[method]
        axes[1, j + 1].bar(np.arange(len(attr)), attr)
        axes[1, j + 1].set_title(f'{method.replace("_", " ").title()}\nPCA Relevance')

    # Column 1 Rows 2, 3: original and centered images
    im0 = axes[2, 0].imshow(input_image_original, cmap='gray', interpolation='nearest')
    plt.colorbar(im0, ax=axes[2,0])
    axes[2, 0].set_title(f'Original\nTrue: {true_label}, Pred: {predicted_class}')
    axes[2, 0].axis('off')
    im1 = axes[3,0].imshow(input_image_reconstructed, cmap='gray', interpolation='nearest')
    plt.colorbar(im1, ax=axes[3,0])
    axes[3, 0].set_title('Reconstructed image from PCA')
    axes[3, 0].axis('off')

    # Other Columns Rows 2, 3: pixel attributions and overlaps
    for idx, method in enumerate(methods):
        if method in method_attr:
            name = method.replace('_', ' ').title()
            try:
                pixel_map = project_attribution_to_pixels(
                    method_attr[method],
                    input_pca_scaled,
                    input_pixels_original,
                    ex,
                    full_inverse=full_inverse
                )
            except Exception as e:
                import traceback
                print(f"⚠️ Failed to project {name} attribution to pixels: {e}")
                traceback.print_exc()
                pixel_map = np.zeros((28, 28))
            pixel_maps[method] = pixel_map

            abs_max = max(1e-12, np.max(np.abs(pixel_map)))

            im2 = axes[2, idx + 1].imshow(pixel_map, cmap='RdBu_r', vmin=-abs_max, vmax=abs_max, interpolation='nearest')
            axes[2, idx + 1].set_title(f'{name}\nRelevance')
            axes[2, idx + 1].axis('off')
            plt.colorbar(im2, ax=axes[2, idx + 1], fraction=0.046, pad=0.04)

            axes[3, idx + 1].imshow(input_image_original, cmap='gray', alpha=0.7, interpolation='nearest')
            im3 = axes[3, idx + 1].imshow(pixel_map, cmap='RdBu_r', alpha=0.55, vmin=-abs_max, vmax=abs_max, interpolation='nearest')
            axes[3, idx + 1].set_title(f'{name}\nOverlay')
            axes[3, idx + 1].axis('off')
            plt.colorbar(im3, ax=axes[3, idx + 1], fraction=0.046, pad=0.04)

            if verbose:
                print(f"✅ Visualized {name} attribution.")
        else:
            print(f"⚠️ Method {method} not found in attributions.")
            for row in range(4):
                axes[row, idx + 1].text(0.5, 0.5, f'{method}\nFailed', ha='center', va='center', transform=axes[row, idx + 1].transAxes)
                axes[row, idx + 1].axis('off')

    plt.tight_layout()
    if save and xai_dir is not None:
        plt.savefig(f'{xai_dir}/pqc_single_sample_attributions_class{random_class_idx}_sample{random_sample_idx}.png', dpi=300, bbox_inches='tight')
    else:
        plt.show()
    return pixel_maps

def provide_random_samples(n_samples: int,
                           explanation_results: dict,
                           ex: MNISTExperiment,
                           verbose: bool = False):
    """Provide random samples for single-sample analysis, ensuring a mix of correctly and incorrectly classified examples if possible.
    Args:
        n_samples: Total number of samples to provide.
        explanation_results: Dictionary containing model predictions and true labels.
        ex: MNISTExperiment instance with data containing 'y_combined'.
        verbose: If True, print information about the selected samples.
    Returns:
        List of tuples (random_class_idx, random_sample_idx) for the selected samples,
        indexing into the (class, sample) grid of explanation_results arrays.
    """

    # Select samples to analyze
    samples_to_analyze = []
    random_indices = explanation_results['random_indices']
    n_per_class = random_indices.shape[1]
    test_preds = np.argmax(explanation_results['preds'], axis=2).flatten()
    test_targets = np.array([ex.data['y_combined'][sample_idx] for class_idx in range(2) for sample_idx in random_indices[class_idx]])
    correct_indices = np.where(test_preds == test_targets)[0].tolist()
    incorrect_indices = np.where(test_preds != test_targets)[0].tolist()

    # Try to include a balanced mix of correctly and incorrectly classified samples for each class
    if verbose:
        print(f"Total samples: {len(test_preds)}, Correct: {len(correct_indices)}, Incorrect: {len(incorrect_indices)}")

    correct_class_0 = [idx for idx in correct_indices if test_targets[idx] == 0]
    correct_class_1 = [idx for idx in correct_indices if test_targets[idx] == 1]
    incorrect_class_0 = [idx for idx in incorrect_indices if test_targets[idx] == 0]
    incorrect_class_1 = [idx for idx in incorrect_indices if test_targets[idx] == 1]

    n_correct_0 = min(len(correct_class_0), n_samples // 4)
    n_correct_1 = min(len(correct_class_1), n_samples // 4)
    n_incorrect_0 = min(len(incorrect_class_0), n_samples // 4)
    n_incorrect_1 = min(len(incorrect_class_1), n_samples // 4)

    if verbose:
        print("Actual number of samples to analyze:")
        print(f"  Class 0 (correct): {n_correct_0}")
        print(f"  Class 1 (correct): {n_correct_1}")
        print(f"  Class 0 (incorrect): {n_incorrect_0}")
        print(f"  Class 1 (incorrect): {n_incorrect_1}")
        print(f"  Total: {n_correct_0 + n_correct_1 + n_incorrect_0 + n_incorrect_1}")
    samples_to_analyze.extend([idx for idx in np.random.choice(correct_class_0, n_correct_0, replace=False)])
    samples_to_analyze.extend([idx for idx in np.random.choice(correct_class_1, n_correct_1, replace=False)])
    samples_to_analyze.extend([idx for idx in np.random.choice(incorrect_class_0, n_incorrect_0, replace=False)])
    samples_to_analyze.extend([idx for idx in np.random.choice(incorrect_class_1, n_incorrect_1, replace=False)])

    # Convert flat indices (positions in the flattened (2, n_per_class) grid)
    # into (class_idx, sample_idx) tuples as documented.
    samples_to_analyze = [(int(idx) // n_per_class, int(idx) % n_per_class) for idx in samples_to_analyze]

    if verbose:
        print(f"\nAnalyzing samples (class_idx, sample_idx): {samples_to_analyze}")

    return samples_to_analyze

def compute_batch_pqc_attribution_stats(ex: MNISTExperiment,
                                        explanation_results: dict,
                                        methods: List = ['taylor_one', 'taylor_infinity', 'shapley', 'qlrp', 'grad x input', 'integrated_gradients'],
                                        verbose: bool = True):
    """Compute aggregate statistics over provided methods.

    Shapes expected:
        explanation_results[method]: [class, sample, feature]
    """
    if methods is None:
        methods = ['taylor_one', 'taylor_infinity', 'shapley', 'qlrp', 'grad x input', 'integrated_gradients']

    methods_key_map = {
        'taylor_one': 'to_relevances',
        'taylor_infinity': 'tf_relevances',
        'shapley': 'shapley_values',
        'qlrp': 'qlrp_relevances',
        'grad x input': 'gradient_x_input',
        'integrated_gradients': 'integrated_gradients',
    }

    random_indices = explanation_results['random_indices']
    data_dict = ex.data
    X_combined_final = data_dict['X_combined_final']
    y_combined = data_dict['y_combined']

    # Results storage
    results = {
        'attributions_by_class': {0: {}, 1: {}},
        'pixel_attributions_by_class': {0: {}, 1: {}},
        'statistics': {}
    }

    for method in methods:
        results['attributions_by_class'][0][method] = []
        results['attributions_by_class'][1][method] = []
        results['pixel_attributions_by_class'][0][method] = []
        results['pixel_attributions_by_class'][1][method] = []

    for method in methods:
        for cls in range(ex.num_classes):
            for random_sample_idx in range(len(random_indices[cls])):
                sample_idx = random_indices[cls][random_sample_idx]
                datum_pca_scaled = X_combined_final[sample_idx]
                datum_pixels_unscaled = data_dict['original_data'][sample_idx]
                method_name = methods_key_map[method]
                attr_pca_scaled = explanation_results[method_name][cls][random_sample_idx]
                attr_pixels = project_attribution_to_pixels(
                    attr_pca_scaled,
                    datum_pca_scaled,
                    datum_pixels_unscaled,
                    ex=ex
                )
                results['attributions_by_class'][cls][method].append(attr_pca_scaled)
                results['pixel_attributions_by_class'][cls][method].append(attr_pixels)

        method_stats = {}
        for class_idx in [0,1]:
            if method in results['attributions_by_class'][class_idx]:
                pca_attrs = np.array(results['attributions_by_class'][class_idx][method])
                pixel_attrs = np.array(results['pixel_attributions_by_class'][class_idx][method])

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

def plot_pqc_batch_heatmaps(ex: MNISTExperiment, results: dict, plot_dir: str):

    methods = list(results['statistics'].keys())
    n_methods = len(methods)

    n_components = ex.data['pca'].n_components_

    # 1. Mean Attribution Heatmaps (Raw values)
    print("Creating mean attribution heatmaps...")
    fig, axes = plt.subplots(3, n_methods, figsize=(5*n_methods, 12))

    for i, method in enumerate(methods):
        stats = results['statistics'][method]

        # Row 1: Combined (all classes)
        mean_combined = (stats['class_0']['mean_pixel'] + stats['class_1']['mean_pixel']) / 2
        vmax = np.max(np.abs(mean_combined))
        vmin = -vmax
        im1 = axes[0,i].imshow(mean_combined, cmap='RdBu_r', interpolation='nearest', vmin=vmin, vmax=vmax)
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
    plt.savefig(f"{plot_dir}/mnist_mean_pixel_relevances.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 2. Mean Absolute Attribution Heatmaps
    print("Creating mean absolute attribution heatmaps...")
    fig, axes = plt.subplots(3, n_methods, figsize=(5 * n_methods, 12))
    
    for i, method in enumerate(methods):
        stats = results['statistics'][method]
            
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
    plt.savefig(f"{plot_dir}/mnist_mean_pixel_absolute_relevances.png", dpi=300, bbox_inches='tight')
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
        stats = results['statistics'][method]
        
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
    colors = ['blue', 'green', 'red', 'purple', 'yellow', 'orange', 'black', 'brown'][:len(methods)]
    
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
        stats = results['statistics'][method]
        combined_importance = (np.abs(stats['class_0']['mean_pca']) + 
                                np.abs(stats['class_1']['mean_pca'])) / 2
        axes[1, 0].plot(range(1, len(combined_importance) + 1), combined_importance, 
                        'o-', label=method.replace('_', ' ').title(), color=colors[i])
    
    N_COMPONENTS = n_components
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
        stats = results['statistics'][method]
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
        stats = results['statistics'][method]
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
    plt.savefig(f"{plot_dir}/mnist_relevance_statistics_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()

    return method_means_pca, method_means_pixel, sparsity_pca
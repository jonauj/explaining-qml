import numpy as np
from tqdm import tqdm
import torch

import qlrp
import explanation_methods as em
from class_OrbitalsExperiment import OrbitalsExperiment

def generate_xqml_all(ex: OrbitalsExperiment, xai_dir, samples_per_class=200, verbose=False):
    """
    Generate explanations for the PQC model using various methods, including QLRP.
    
    Args:
        ex: An instance of OrbitalsExperiment containing the data and model.
        xai_dir: Directory to save the generated explanations.
        samples_per_class: Number of samples to generate explanations for each class.
        verbose: Whether to print detailed progress information.
    Returns:
        A dictionary containing the generated explanations for each method.
    """

    ex.compute_root_points()
    ex.save_file(ex.root_points, "root_points.npy", xai_dir=xai_dir)
    if verbose:
        print("✅ Computed and saved root points")

    # Get the PyTorch models for captum/shapley
    pytorch_model = ex.get_pytorch_model()
    pytorch_model_batched = ex.get_pytorch_model_batched()
    if verbose:
        print("✅ PyTorch models created")

    # Initialize the QLRP model
    qlrp_model = qlrp.qlrp(ex)
    if verbose:
        print("✅ QLRP model initialized")
        print("Computing QLRP root points...")
    qlrp_model.compute_root_points_alg1()
    ex.save_file(qlrp_model.root_points, "qlrp_root_points_alg1.npy", xai_dir=xai_dir)
    root_points_alg1 = ex.load_file("qlrp_root_points_alg1.npy", xai_dir=xai_dir)
    if verbose:
        print("✅ Computed and saved QLRP root points")
    
    # Sample random indices for each class
    n_samples_per_class = min(samples_per_class, *(len(np.where(ex.classes == c)[0]) for c in np.unique(ex.classes)))
    random_indices = ex.sample_class_indices(n_samples_per_class)
    if verbose:
        print(f"Sampled {n_samples_per_class} indices from each class")

    # Initialize arrays to store the relevances/attributions/approximations for each method
    tf_relevances = np.zeros((*random_indices.shape, ex.X.shape[1]))
    tf_approximations = np.zeros(random_indices.shape)

    to_relevances = np.zeros((*random_indices.shape, ex.X.shape[1])) # Taylor one
    to_approximations = np.zeros(random_indices.shape) # Taylor one

    shapley_rels = np.zeros((*random_indices.shape, ex.X.shape[1]))
    qlrp_rels = np.zeros((*random_indices.shape, ex.X.shape[1]))
    qlrp_rel_approx_err_arr = np.zeros(random_indices.shape)
    # common float64 reference output f_i(x) for all methods' approximation errors
    # (QLRP's matrix-representation output, which matches PennyLane's <Z_i> at float64)
    f_ref = np.zeros(random_indices.shape)
    preds = np.zeros((*random_indices.shape, ex.preds.shape[0]))

    # We look at gradient, gradient x input, integrated gradients, and smoothgrad
    nr_of_zennit_rels = 4
    zennit_rels = np.zeros(
        (nr_of_zennit_rels, *random_indices.shape, ex.X.shape[1])
    )  # shape: (4, n_classes, n_samples, n_components), same layout as the MNIST pipeline

    if verbose:
        print(f"Initialized arrays for explanations")
        print(f"   Taylor relevances shape: {to_relevances.shape}")
        print(f"   Shapley values shape: {shapley_rels.shape}")
        print(f"   QLRP relevances shape: {qlrp_rels.shape}")

    # Create tensors once (float64 inputs keep the exact-Shapley path at full precision)
    ex_X_tensor = torch.tensor(np.asarray(ex.X, dtype=np.float64))
    ex_classes_tensor = torch.tensor(np.asarray(ex.classes))

    # Shapley baseline: data mean (explicit; same convention as the MNIST pipeline)
    baseline = em.compute_sv_baseline(ex, sv_baseline='mean')

    # Loop over the classes
    for i, class_samples in enumerate(random_indices):
        if verbose:
            print(f"\nProcessing Class {i} ({len(class_samples)} samples)...")
        
        # Some results can be computed in batch
        preds[i] = ex.preds[:, class_samples].T
        
        # Generate Taylor one relevance (first-order approximation)
        if verbose:
            print("   Computing Taylor One relevances...")
        to_relevance, to_approximation = em.generate_taylor_one_relevance(
            ex, ex.X[class_samples], ex.root_points[:, class_samples], i
        )
        to_relevances[i] = to_relevance
        to_approximations[i] = to_approximation
        
        # Generate Taylor infinity relevance (Fourier-based)
        if verbose:
            print("   Computing Taylor Infinity relevances...")
        tf_relevance, tf_approximation = em.generate_taylor_infinity_relevance(
            ex, ex.X[class_samples], ex.root_points[:, class_samples], i
        )
        tf_relevances[i] = tf_relevance
        tf_approximations[i] = tf_approximation
        
        # Generate Shapley values
        if verbose:
            print("   Computing Shapley values...")
        shapley_rels[i] = em.generate_shapley_values(
            pytorch_model_batched, ex_X_tensor[class_samples],
            baselines=torch.tensor(np.asarray(baseline, dtype=np.float64)),
            target=i, show_progress=True
        )
        
        # Loop over the samples for methods that need individual computation
        if verbose:
            print("   Computing QLRP and Zennit relevances...")
        for j, idx in enumerate(tqdm(class_samples, desc=f"Individual samples Class {i}")):
            # Compute QLRP relevances
            qlrp_rel_alg1, conservativity, qlrp_alg1_output = qlrp_model.compute_all_classes_relevances(
                ex.X[idx], root_points_alg1[idx], ex.thetas
            )
            
            qlrp_rel_approx_err_arr[i, j] = 1 - conservativity[i]
            qlrp_rels[i, j] = qlrp_rel_alg1[i]
            f_ref[i, j] = qlrp_alg1_output[i]
            
            # Compute Zennit relevances (gradient-based methods)
            grad, gxi, ig, sg = em.calculate_zennit_relevances(pytorch_model, ex_X_tensor, ex_classes_tensor, idx)
            zennit_rels[0, i, j] = grad
            zennit_rels[1, i, j] = gxi
            zennit_rels[2, i, j] = ig
            zennit_rels[3, i, j] = sg

    if verbose:
        print("\n✅ All explanations computed successfully!")

    
    # Shapley completeness: sum of SVs approximates f(x) - f(baseline)
    shapley_baseline = ex.pqc(np.asarray(baseline, dtype=np.float64).flatten(),
                              np.asarray(ex.thetas, dtype=np.float64))
    shapley_approximations = shapley_rels.sum(axis=2) + np.array(shapley_baseline)[:, None]

    # All approximation errors are measured against the same float64 reference
    preds_to_approximate = f_ref
    taylor_one_rel_errors = np.abs((preds_to_approximate - to_approximations) / (np.abs(preds_to_approximate) + 1e-10))
    taylor_fourier_rel_errors = np.abs((preds_to_approximate - tf_approximations) / (np.abs(preds_to_approximate) + 1e-10))
    shapley_rel_errors = np.abs((preds_to_approximate - shapley_approximations) / (np.abs(preds_to_approximate) + 1e-10))

    # Save all results
    if verbose:
        print("\nSaving explanation results...")
    explanation_results = {
        "random_indices": random_indices,
        "shapley_values": shapley_rels,
        "shapley_rel_errors": shapley_rel_errors,
        "to_relevances": to_relevances,
        "to_approximations": to_approximations,
        "to_rel_errors": taylor_one_rel_errors,
        "tf_relevances": tf_relevances,
        "tf_approximations": tf_approximations,
        "tf_rel_errors": taylor_fourier_rel_errors,
        "qlrp_relevances": qlrp_rels,
        "rel_approx_err_qlrp": qlrp_rel_approx_err_arr,
        "gradient": zennit_rels[0],
        "gradient_x_input": zennit_rels[1],
        "integrated_gradients": zennit_rels[2],
        "smoothgrad": zennit_rels[3],
        "preds": preds,
    }

    # Save as numpy archive
    np.savez(f"{xai_dir}/pqc_all_explanations.npz", **explanation_results)
    if verbose:
        print(f"✅ All explanation results saved to {xai_dir}/pqc_all_explanations.npz")

        print(f"\nExplanation Summary:")
        print(f"   Samples per class: {n_samples_per_class}")
        print(f"   Taylor One mean error: {np.mean(taylor_one_rel_errors):.6f}")
        print(f"   Taylor Fourier mean error: {np.mean(taylor_fourier_rel_errors):.6f}")
        print(f"   QLRP mean approximation error: {np.mean(qlrp_rel_approx_err_arr):.6f}")

        print("\nXAI explanation generation complete.")

    return explanation_results
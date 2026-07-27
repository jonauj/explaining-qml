import numpy as np
import torch

import zennit.attribution as zattrib
from zennit.composites import EpsilonPlus
from captum.attr import ShapleyValues, KernelShap


class TRelevance:
    """
    Implements Taylor Relevance.
    This class provides functionalities to compute T-terms, h-approximations, gradients, and Hessians.
    """

    def __init__(self, pqc, thetas):
        """
        Initializes the TRelevance class with a given PQC, playable indices, and parameters.

        Args:
            pqc (function): The parameterized quantum circuit function.
            thetas (numpy.ndarray): Parameters (angles) for the quantum gates in the PQC.
        """
        self.pqc = pqc
        self.thetas = thetas
        self.grads = None

    def T_term(self, x_i, x_i_tilde, df_di, d2f_d2i):
        """
        Computes the T-term used in T-Relevance calculations.

        Args:
            x_i (numpy.ndarray): The original value of the i-th parameter.
            x_i_tilde (numpy.ndarray): The corresponding root point value of the i-th parameter.
            df_di (numpy.ndarray): The derivative of the function with respect to the i-th parameter.
            d2f_d2i (numpy.ndarray): The second derivative (diagonal of Hessian) of the function with respect to the i-th parameter.

        Returns:
            np.ndarray: The T-term for each parameter. Dimensionality is len(x_i) (or len(x_i_tilde) for that matter).
        """
        return np.sin(x_i - x_i_tilde) * df_di + (1 - np.cos(x_i - x_i_tilde)) * d2f_d2i

    def h_approx(self, x, x_tilde, grad, hess):
        """
        Approximates the h-vector using the T-terms for each parameter.

        Args:
            x (numpy.ndarray): Original parameter values.
            x_tilde (numpy.ndarray): Root points.
            grad (numpy.ndarray): Gradient of the function at x.
            hess (numpy.ndarray): Hessian (second derivatives) of the function at x.

        Returns:
            numpy.ndarray: Approximated h-vector.
        """
        h_vec = self.T_term(x, x_tilde, grad, hess)
        return h_vec.sum(axis=1)


def generate_taylor_infinity_relevance(experiment, x, root_points, class_index):
    """
    Generates Taylor infinity relevance for a given experiment and data point.

    Args:
        experiment (Experiment): The experiment object.
        x (numpy.ndarray): The data points for which to compute the relevance.
        root_points (numpy.ndarray): The class-dependent root points corresponding to the data points.
        class_index (int): The index of the class for which to compute the relevance.
    Returns:
        numpy.ndarray: The computed relevance.
        numpy.ndarray: The approximation resulting from the taylor decomposition.
    """

    grads = experiment.compute_gradients(root_points[class_index])[class_index]
    hess_diags = experiment.compute_diag_hessians(root_points[class_index])[class_index]

    taylor_fourier = TRelevance(experiment.pqc, experiment.thetas)
    relevance = taylor_fourier.T_term(x, root_points[class_index], grads, hess_diags)
    approximation = relevance.sum(axis=1)
    return relevance, approximation


def generate_taylor_one_relevance(experiment, x, root_points, class_index):
    """
    Generates Taylor one relevance for a given experiment and data point.

    Args:
        experiment (Experiment): The experiment object.
        x (numpy.ndarray): The data points for which to compute the relevance.
        root_points (numpy.ndarray): The class-dependent root points corresponding to the data points.
        class_index (int): The index of the class for which to compute the relevance.
    Returns:
        numpy.ndarray: The computed relevance.
        numpy.ndarray: The approximation resulting from the taylor decomposition.
    """
    grads = experiment.compute_gradients(root_points[class_index])[class_index]

    taylor_one = grads * (x - root_points[class_index])
    approximation = taylor_one.sum(axis=1)
    return taylor_one, approximation


def generate_zennit_attribution(
    model,
    input_data,
    nr_of_classes,
    attributor_type="Gradient",
    use_composite=False,
    target_class_index=None,
    normalize=False,
    **kwargs
):
    """
    Generate an attribution for a PyTorch model using Zennit.

    Args:
        model: The PyTorch model to attribute.
        input_data: The input data for which to compute the attribution.
        attributor_type: Type of attributor to use ('Gradient', 'IntegratedGradients', etc.).
        use_composite: Whether to use a composite (EpsilonPlus) with the attributor.
        target_class_index: Optional index of the target class for attribution.
        normalize: Whether to normalize the relevance values.
        nr_of_classes: Number of classes in the model.

    Returns:
        The computed relevance.
    """
    attributor_class = getattr(zattrib, attributor_type)
    composite = EpsilonPlus() if use_composite else None

    target = (
        torch.eye(nr_of_classes)[target_class_index]
        if target_class_index is not None
        else None
    )

    with attributor_class(model, composite, **kwargs) as attributor:
        args = (input_data.clone().detach().to(torch.float32),) + (
            (target,) if target is not None else ()
        )
        output, relevance = attributor(*args)

    if normalize:
        relevance = relevance / max(abs(relevance))

    return relevance


def calculate_zennit_relevances(pytorch_model, X, Y, idx):
    """
    Calculate Zennit relevances for a given PyTorch model and data point.
    Args:
        pytorch_model: The PyTorch model.
        X: The input data.
        Y: The output labels.
        idx: The index of the data point for which to compute the relevances.
    Returns:
        Tuple of relevances (gradient, relevance times input, integrated gradients, smooth grad).
    """
    nr_of_classes = len(np.unique(Y))
    relevance_grad = generate_zennit_attribution(
        pytorch_model,
        X[idx],
        target_class_index=int(Y[idx]),
        normalize=False,
        nr_of_classes=nr_of_classes,
    )

    rel_grad_times_input = relevance_grad * X[idx]

    relevance_integrated_grad = generate_zennit_attribution(
        pytorch_model,
        X[idx],
        target_class_index=int(Y[idx]),
        normalize=False,
        nr_of_classes=nr_of_classes,
        attributor_type="IntegratedGradients",
        n_iter=20,
    )

    relevance_smooth_grad = generate_zennit_attribution(
        pytorch_model,
        X[idx],
        target_class_index=int(Y[idx]),
        normalize=False,
        nr_of_classes=nr_of_classes,
        attributor_type="SmoothGrad",
    )

    return (
        relevance_grad,
        rel_grad_times_input,
        relevance_integrated_grad,
        relevance_smooth_grad,
    )


def compute_sv_baseline(ex, sv_baseline='mean'):
    """Return the Shapley-value baseline.

    'mean': (1, d) global data mean (the baseline used by the pipelines).
    'class_mean': (n_classes, d) array; row c is the mean input of class c
        ("average input within the class"). Available but not used by default.
    'zero': (1, d) zeros.
    'rootpoints': the experiment's numerically found root points.
    """
    allowed_baselines = {'mean', 'class_mean', 'rootpoints', 'zero'}

    if sv_baseline not in allowed_baselines:
        raise ValueError(f"Unknown sv_baseline: '{sv_baseline}'. "
                         f"Allowed values are: {allowed_baselines}")

    if sv_baseline == 'mean':
        mean_vec = ex.X.mean(axis=0, keepdims=True)
        baseline = mean_vec
    elif sv_baseline == 'class_mean':
        X = np.asarray(ex.X)
        classes = np.asarray(ex.classes)
        baseline = np.stack([X[classes == c].mean(axis=0) for c in np.unique(classes)])
    elif sv_baseline == 'zero':
        baseline = np.zeros((1, ex.X.shape[1]))
    elif sv_baseline == 'rootpoints':
        baseline = ex.root_points
    else:
        raise ValueError(f"Unknown sv-baseline: {sv_baseline}")
    return baseline

def generate_shapley_values(
    model,
    input_data,
    target=None,
    baselines=None,
    feature_mask=None,
    **kwargs,
):
    """
    Exact Shapley values wrapper.

    Args:
        model: PyTorch model or callable forward function.
        input_data: Tensor or tuple of Tensors for which to compute attributions.
        target: Class index (int) or tensor of indices for classification; or None for scalar outputs.
        baselines: Tensor/tuple used as the reference value(s) to replace features when "absent".
        feature_mask: Tensor grouping features (e.g., group pixels into superpixels or columns into fields).
        **kwargs: Passed to .attribute (e.g., n_samples, perturbations_per_eval, show_progress=True).

    Returns:
        attributions with same shape as input_data (unless return_input_shape=False is set).
    """
    sv = ShapleyValues(model)
    # NOTE: captum accumulates attributions in a hardcoded float32 buffer
    # (shapley_value.py: dtype=torch.float), so even with a float64 model and
    # inputs the returned SVs carry ~1e-9 relative completeness error.
    attr = sv.attribute(
        input_data,
        baselines=baselines,
        target=target,
        feature_mask=feature_mask,
        **kwargs,
    )
    return attr


def generate_kernel_shap_values(
    model,
    input_data,
    target=None,
    baselines=None,
    feature_mask=None,
    n_samples=2048,
    **kwargs,
):
    """
    Kernel SHAP wrapper.

    Args:
        model: PyTorch model or callable forward function.
        input_data: Tensor or tuple of Tensors.
        target: Class index (int) or tensor of indices; or None for scalar outputs.
        baselines: Required reference(s) for masking features.
        feature_mask: Optional grouping of features.
        n_samples: Number of coalition samples (trade speed/variance).
        **kwargs: Passed to .attribute (e.g., additional_forward_args, show_progress=True).

    Returns:
        Attributions with same shape as input_data (unless return_input_shape=False is set).
    """
    ks = KernelShap(model)
    attr = ks.attribute(
        input_data,
        baselines=baselines,
        target=target,
        feature_mask=feature_mask,
        n_samples=n_samples,
        **kwargs,
    )
    return attr
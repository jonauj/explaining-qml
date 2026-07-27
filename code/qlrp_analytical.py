"""
Analytical reference implementation of the QLRP encoding-rule derivatives.

The live pipeline (``qlrp.py``) computes the Taylor terms via JAX autodiff on
``density_complex`` with derivative caching in ``_cached_derivs``. The
functions in this module compute the *same* quantities (per-feature first and
second derivatives of the data-encoded density matrix, root-point validation)
directly from the closed-form expression

    g(k, l) = i^(3|k|+|l|) * prod_j ( delta_{k_j,l_j}
                                       + cos(x_j - pi/2 * (delta_{k_j,1} + delta_{l_j,1})) )

derived in the paper appendix (Eq. for g(k,l), with rho = G / 2^d).

They are kept as a *reference* implementation because:

- they are a 1-to-1 translation of the paper math (the AD path is equivalent
  but obscures the connection), and
- they enable a direct cross-check against the AD pipeline (see
  ``4_additional_notebooks/validate_analytical_vs_ad.ipynb``).

Nothing in the live pipeline (live notebooks, ``qlrp.qlrp`` class,
``generate_xqml_*``) imports from this module. Touching code here cannot
affect paper figures; it only affects users who explicitly opt in.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pennylane as qml
from tqdm import tqdm

from qlrp import encoding_op, generate_bit_strings


def parity(bits):
    """Compute the parity (Hamming weight) of a bit string."""
    return np.sum(bits, axis=-1)


def kron_delta(i, j):
    return np.where(i == j, 1, 0)


def kron_delta_vectorized(i, j):
    """Vectorized Kronecker delta (jax-compatible counterpart of kron_delta_vectorized_np)."""
    return jnp.equal(i, j).astype(int)


@jax.jit
def g_vectorized_jit(k_vec, l_vec, x_vec):
    k_vec, l_vec, x_vec = jnp.asarray(k_vec), jnp.asarray(l_vec), jnp.asarray(x_vec)

    # Vectorized computation of Kronecker deltas
    part1 = kron_delta_vectorized(k_vec, l_vec)
    part2 = jnp.cos(x_vec - jnp.pi / 2 * (
            kron_delta_vectorized(k_vec, jnp.ones_like(l_vec)) + kron_delta_vectorized(l_vec,
                                                                                       jnp.ones_like(l_vec))))

    # Resulting vector for each combination of k, l, and x
    return part1 + part2


def kron_delta_vectorized_np(i, j):
    """Vectorized Kronecker delta function for arrays i and j."""
    return np.equal(i, j).astype(int)


def g_vectorized(k_vec, l_vec, x_vec):
    k_vec, l_vec, x_vec = np.asarray(k_vec), np.asarray(l_vec), np.asarray(x_vec)

    # Vectorized computation of Kronecker deltas
    part1 = kron_delta_vectorized_np(k_vec, l_vec)
    part2 = np.cos(x_vec - np.pi / 2 * (
            kron_delta_vectorized_np(k_vec, np.ones_like(l_vec)) + kron_delta_vectorized_np(l_vec,
                                                                                            np.ones_like(l_vec))))

    # Resulting vector for each combination of k, l, and x
    return part1 + part2


def compute_g_matrix(dim, x):
    """
    Compute the matrix of products of g_vec for all combinations of k and l bit strings.

    Args:
        dim (int): The number of qubits / dimension of the bit strings.
        x (np.ndarray): The input vector, size should match `dim`.

    Returns:
        np.ndarray: A matrix where each entry corresponds to the product of g_vec for one combination of k and l.
    """
    # Generate all possible bit strings for k and l
    bit_strings = generate_bit_strings(dim)

    # Initialize the matrix to store the results
    g_matrix = np.zeros((2 ** dim, 2 ** dim), dtype=np.complex128)

    # Iterate over all combinations of k and l
    for i, k in enumerate(bit_strings):
        for j, l in enumerate(bit_strings):
            # Compute g_vec for the current combination of k and l
            g_vec = g_vectorized(k, l, x)

            # Compute the parity of k_vec and l_vec
            parity_k = parity(k)
            parity_l = parity(l)

            factor_parity = 1j ** (3 * parity_k + parity_l)

            # Compute the product of elements in g_vec and store it in the matrix
            g_matrix[i, j] = np.prod(g_vec) * factor_parity

    return g_matrix


def compute_g_matrix_from_rootpoint(x_root):
    """
    Compute matrix representation of the density matrix corresponding to the root point of the data encoding.

    Args:
        x_root (np.ndarray): The input vector, size should match `dim`.

    Returns:
        np.ndarray: A matrix where each entry corresponds to the product of g_vec for one combination of k and l.
    """
    dim = x_root.shape[-1]
    # Generate all possible bit strings for k and l
    bit_strings = generate_bit_strings(dim)

    # Initialize the matrix to store the results
    g_matrix = np.zeros((2 ** dim, 2 ** dim), dtype=np.complex128)

    # Iterate over all combinations of k and l
    for i, k in enumerate(bit_strings):
        for j, l in enumerate(bit_strings):
            # Compute g_vec for the current combination of k and l
            g_vec = g_vectorized(k, l, x_root[i, j])

            # Compute the parity of k_vec and l_vec
            parity_k = parity(k)
            parity_l = parity(l)

            factor_parity = 1j ** (3 * parity_k + parity_l)

            # Compute the product of elements in g_vec and store it in the matrix
            g_matrix[i, j] = np.prod(g_vec) * factor_parity

    return g_matrix


def validate_root_points(root_points, tolerance=1e-5):
    """
    Loops through all root points, checks for non-zero elements in the G matrix,
    and returns the indices of root points where non-zero elements exist,
    along with the corresponding G matrices and masks.

    Parameters:
    root_points (list or np.ndarray): List or array of root points.
    tolerance (float): The tolerance level to consider an element close to zero. Default is 1e-5.

    Returns:
    np.array: Indices of root points where the G matrix has non-zero elements.
    np.array: Array of G matrices corresponding to the root points with non-zero elements.
    np.array: Array of masks showing where non-zero elements are found.
    """
    non_zero_indices = []
    non_zero_g_matrices = []  # To store the G matrices with non-zero elements
    non_zero_masks = []       # To store the masks where non-zero elements are found

    for i, root_point in enumerate(tqdm(root_points, desc="Validating root points")):
        # Compute the G matrix from the current root point (normalised by 1/2^dim
        # so the entries match rho = G/2^d).
        dim = root_point.shape[-1]
        g_matrix = compute_g_matrix_from_rootpoint(root_point) / (2 ** dim)

        # Find the elements in the G matrix that are NOT close to zero
        mask = ~np.isclose(g_matrix, 0, atol=tolerance)

        # If there are any non-zero elements, save the index, the G matrix, and the mask
        if np.any(mask):  # Check if there's any True value in the mask
            non_zero_indices.append(i)
            non_zero_g_matrices.append(g_matrix)
            non_zero_masks.append(mask)

    # Convert lists to NumPy arrays
    non_zero_g_matrices = np.array(non_zero_g_matrices)
    non_zero_masks = np.array(non_zero_masks, dtype=bool)

    print(f"Number of root points with non-zero elements: {len(non_zero_indices)}")

    return np.asarray(non_zero_indices), non_zero_g_matrices, non_zero_masks


def get_encoded_matrix(input, rho_initial=None, n_qubits=None):
    """
    Build the data-encoded density matrix for a specific input.

    :return: complex ndarray of shape (2**n_qubits, 2**n_qubits) — the
        density matrix U(input) @ rho_initial @ U(input)^dagger.
    """
    # NOTE: we don't need to build the entire matrix, right?
    # We only care about the first column / row.
    matrix_encoding = qml.matrix(encoding_op)
    if n_qubits is None:
        n_qubits = len(input)
    if rho_initial is None:
        rho_initial = np.zeros((2 ** n_qubits, 2 ** n_qubits))
        rho_initial[0, 0] = 1
    return matrix_encoding(input) @ rho_initial @ matrix_encoding(input).conj().T


def compute_g_matrix_gradient(dim, x_mat, bit_strings=None, deriv_idx=0):
    """
    Compute the matrix of products of g_vec for all combinations of k and l bit strings,
    for a specific derivative index.

    Args:
        dim (int): The number of qubits / dimension of the bit strings.
        x_mat (np.ndarray): The input vector, size should match the g_matrix_shape (one datapoint for each bitstring combination)
        bit_strings (list): List of all bit strings.
        deriv_idx (int): Index for which the derivative is computed.

    Returns:
        np.ndarray: A matrix where each entry corresponds to the product of g_vec for one combination of k and l.
    """
    # Initialize the matrix to store the results
    g_matrix = np.zeros((2 ** dim, 2 ** dim), dtype=np.complex128)

    if bit_strings is None:
        # Generate all possible bit strings for k and l
        bit_strings = generate_bit_strings(dim)

    # Iterate over all combinations of k and l
    for i, k in enumerate(bit_strings):
        for j, l in enumerate(bit_strings):
            x_cur = x_mat[i, j]
            # Compute g_vec for the current combination of k and l
            g_vec = g_vectorized(k, l, x_cur)

            # Compute the parity of k_vec and l_vec.
            # NOTE: "parity" here means the Hamming weight (number of 1s),
            # not parity in the strict mod-2 sense.
            parity_k = parity(k)
            parity_l = parity(l)

            factor_parity = 1j ** (3 * parity_k + parity_l)

            # Modify the g_vec for derivative computation
            g_vec[deriv_idx] = -np.sin(
                x_cur[deriv_idx] - np.pi / 2 * (kron_delta(k[deriv_idx], 1) + kron_delta(l[deriv_idx], 1)))

            # Compute the product of elements in g_vec and store it in the matrix
            result = np.prod(g_vec) * factor_parity

            g_matrix[i, j] = result

    return g_matrix


def compute_g_matrix_jacobian(dim, x_mat):
    """
    Compute g_matrix for all derivatives indices from 0 to dim-1, returning a NumPy array.

    Args:
        dim (int): The number of qubits / dimension of the bit strings.
        x_mat (np.ndarray): The input vector, size should match the g_matrix_shape (one datapoint for each bitstring combination)

    Returns:
        np.ndarray: A 3D array where each "page" corresponds to the g_matrix for a specific derivative index.
    """
    # Generate all possible bit strings once
    bit_strings = generate_bit_strings(dim)

    # Dimensional factor (rho = G / 2^dim)
    factor_dim = 1 / 2 ** dim

    # Initialize the NumPy array to store matrices for each derivative index
    g_matrices = np.zeros((2 ** dim, 2 ** dim, dim), dtype=np.complex128)

    # Iterate over all derivative indices
    for deriv_idx in range(dim):
        g_matrix = compute_g_matrix_gradient(dim, x_mat, bit_strings, deriv_idx)
        g_matrices[:, :, deriv_idx] = g_matrix

    return g_matrices * factor_dim


def compute_g_matrix_hessian_dim(dim, x_mat, bit_strings=None, deriv_idx=0):
    """
    Compute the diagonal Hessian of g(k,l) along direction deriv_idx, for all
    (k, l) bit-string combinations.

    Derived analytically from g(k, l) = i^(3|k|+|l|) * prod_j g_j(x_j)
    (see paper appendix Eq. for g(k,l)). Each per-position factor
    g_j(x_j) = delta_{k_j,l_j} + cos(x_j - pi/2 * (delta_{k_j,1} + delta_{l_j,1}))
    has second derivative d2g_j/dx_j^2 = delta_{k_j,l_j} - g_j (the cos term
    flips sign on second differentiation; the constant delta term has zero
    second derivative). Hence

        d2g/dx_d^2 = i^(3|k|+|l|) * (delta_{k_d,l_d} - g_d) * prod_{j != d} g_j.

    We obtain this by computing g_vec, overwriting the deriv_idx-th factor
    with its second derivative, then taking the product. Same idiom as
    compute_g_matrix_gradient — no division, no epsilon guard needed.

    Args:
        dim (int): The number of qubits / dimension of the bit strings.
        x_mat (np.ndarray): The input vector, size should match the g_matrix_shape (one datapoint for each bitstring combination)
        bit_strings (list, optional): Precomputed list of all bit strings.
        deriv_idx (int): Component d w.r.t. which the second derivative is taken.

    Returns:
        np.ndarray: (2**dim, 2**dim) matrix whose (i, j) entry is d2g(k_i, l_j)/dx_{deriv_idx}^2.
    """
    if bit_strings is None:
        # Generate all possible bit strings for k and l
        bit_strings = generate_bit_strings(dim)

    # Initialize the matrix to store the results
    hessian_g_matrix = np.zeros((2 ** dim, 2 ** dim), dtype=np.complex128)

    # Iterate over all combinations of k and l
    for i, k in enumerate(bit_strings):
        for j, l in enumerate(bit_strings):
            x_cur = x_mat[i, j]
            # Compute g_vec for the current combination of k and l
            g_vec = g_vectorized(k, l, x_cur)

            # Compute the parity of k_vec and l_vec.
            # NOTE: "parity" here means the Hamming weight (number of 1s),
            # not parity in the strict mod-2 sense.
            parity_k = parity(k)
            parity_l = parity(l)
            factor_parity = 1j ** (3 * parity_k + parity_l)

            # Replace the deriv_idx-th factor by d2g_d/dx_d^2 = delta - g_d,
            # then take the product (same idiom as compute_g_matrix_gradient).
            g_vec[deriv_idx] = kron_delta(k[deriv_idx], l[deriv_idx]) - g_vec[deriv_idx]

            hessian_g_matrix[i, j] = np.prod(g_vec) * factor_parity

    return hessian_g_matrix


def compute_g_matrix_hessian(dim, x_mat):
    """
    Compute diagonal entries of the hessian g_matrix for all derivatives indices from 0 to dim-1, returning a NumPy array.

    Args:
        dim (int): The number of qubits / dimension of the bit strings.
        x_mat (np.ndarray): The input vector, size should match the g_matrix_shape (one datapoint for each bitstring combination)

    Returns:
        np.ndarray: A 3D array where each "page" corresponds to the g_matrix for a specific derivative index.
    """
    # Generate all possible bit strings once
    bit_strings = generate_bit_strings(dim)

    # Dimensional factor (rho = G / 2^dim)
    factor_dim = 1 / 2 ** dim

    # Initialize the NumPy array to store matrices for each derivative index
    g_matrices = np.zeros((2 ** dim, 2 ** dim, dim), dtype=np.complex128)

    # Iterate over all derivative indices
    for deriv_idx in range(dim):
        g_matrix = compute_g_matrix_hessian_dim(dim, x_mat, bit_strings, deriv_idx)
        g_matrices[:, :, deriv_idx] = g_matrix

    return g_matrices * factor_dim


# write test to check if output from matrix approximations is the same as the output from the pqc
def validate_result(pqc_output, mat_approx_output):
    """
    Validate the output from the matrix approximation method against the output from the PQC.
    Args:
        pqc_output (np.ndarray): The output from the PQC.
        mat_approx_output (np.ndarray): The output from the matrix approximation method.
    Returns:
        bool: True if the outputs are the same, False otherwise.
    """
    assert np.allclose(pqc_output, mat_approx_output, rtol=1e-3, atol=1e-3), "Outputs do not match within the specified tolerances."

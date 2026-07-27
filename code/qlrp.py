import jax
import os
# Control JAX 64-bit mode via environment variable to avoid unconditional
# global side effects on import. Default is to enable x64 to preserve
# existing behavior; set QLRP_JAX_ENABLE_X64 to "0" or "false" to disable.
_qlrp_jax_enable_x64 = os.environ.get("QLRP_JAX_ENABLE_X64", "1")
if _qlrp_jax_enable_x64.lower() not in ("0", "false"):
    jax.config.update("jax_enable_x64", True)
import numpy as np
import pennylane as qml
import jax.numpy as jnp
from itertools import product
from tqdm import tqdm
from functools import lru_cache

def complex_to_real_matrix(U):
    """Realification map M: complex (H, H) matrix -> real (2H, 2H) block form.

    M(U) = [[Re(U), -Im(U)], [Im(U), Re(U)]] — the same map used in the paper
    appendix (around the A(x) construction) to turn the complex density rho
    into the real-valued matrix A on which the linear/encoding rules act.
    """
    R, I = np.real(U), np.imag(U)
    top = np.concatenate([R, -I], axis=1)
    bottom = np.concatenate([I, R], axis=1)
    return np.concatenate([top, bottom], axis=0)

def encoding_op(x):
    return qml.broadcast(qml.RX, wires=range(len(x)), pattern="single", parameters=x)


def trainable_op(weights, total_qubits):
    return qml.StronglyEntanglingLayers(weights=weights, wires=range(total_qubits))

@jax.jit
def density_complex(x: jnp.ndarray) -> jnp.ndarray:
    n = x.shape[0]
    dev = qml.device('default.qubit', wires=n)
    @qml.qnode(dev, interface='jax')
    def state_fn(z):
        for i, val in enumerate(z):
            qml.RX(val, wires=i)
        return qml.state()  # complex state vector
    psi = state_fn(x)
    rho = jnp.outer(psi, jnp.conj(psi))  # (2^n, 2^n)
    return rho  

def density_complex_derivatives(x: jnp.ndarray):
    jac = jax.jacfwd(density_complex)(x)                # (H,H,d)
    hfull = jax.jacfwd(jax.jacfwd(density_complex))(x)  # (H,H,d,d)
    hdiag = jnp.diagonal(hfull, axis1=-2, axis2=-1)      # (H,H,d)
    return jac, hdiag

# Optional memoization: many (i,j) root points may share identical x_tilde vectors.
# Hash via bytes to reduce recomputation cost.
@lru_cache(maxsize=4096)
def _cached_derivs(x_tilde_bytes: bytes):
    x_tilde = jnp.frombuffer(x_tilde_bytes, dtype=jnp.float64)
    # length d inferred
    jac, hdiag = density_complex_derivatives(x_tilde)
    return np.array(jac), np.array(hdiag)

def get_derivs_cached(x_tilde: jnp.ndarray):
    return _cached_derivs(np.asarray(np.real(x_tilde), dtype=np.float64).tobytes())

def taylor_fourier_vec(x: jnp.ndarray, x_tilde: jnp.ndarray, jac_ij: jnp.ndarray, hdiag_ij: jnp.ndarray) -> jnp.complex128:
    # x, x_tilde: (d,) real
    # jac_ij, hdiag_ij: (d,) complex
    delta = x - x_tilde
    term = jnp.sin(delta) * jac_ij + (1.0 - jnp.cos(delta)) * hdiag_ij
    return term

def tf_density_terms_single(x: jnp.ndarray, root_points_ij: jnp.ndarray):
    """Return per-feature Taylor terms tensor T (H, H, d).

    The Taylor approximation of the density matrix is rho_tf = T.sum(axis=-1),
    available to callers in one line if needed.
    """
    H = root_points_ij.shape[0]
    d = root_points_ij.shape[-1]
    # Accumulate terms directly (loop over entries to reuse derivative caching)
    T = jnp.zeros((H, H, d), dtype=jnp.complex128)
    for i in range(H):
        for j in range(H):
            xt = root_points_ij[i, j]
            jac, hdiag = get_derivs_cached(xt)  # full (H,H,d)
            # pick entry (i,j)
            jac_ij = jac[i, j]    # (d,)
            hdiag_ij = hdiag[i, j]
            terms_ij = taylor_fourier_vec(x, xt, jac_ij, hdiag_ij)  # (d,)
            T = T.at[i, j].set(terms_ij)
    return T

def construct_pauli_z_operator(qubit_index, total_qubits):
    # Define PauliZ and identity matrices
    pauli_z = np.array([[1, 0], [0, -1]])
    identity = np.eye(2)
    # Start with an identity matrix for the first qubit
    operator = identity if qubit_index > 0 else pauli_z

    # Loop over the remaining qubits
    for i in range(1, total_qubits):
        # Apply PauliZ at the specific qubit index
        if i == qubit_index:
            operator = np.kron(operator, pauli_z)
        else:
            operator = np.kron(operator, identity)

    return operator


def compute_operator_with_trainable(qubit_index, thetas, total_qubits):
    # Construct the full operator for the specific qubit
    full_operator = construct_pauli_z_operator(qubit_index, total_qubits=total_qubits)

    # Get the matrix for the trainable gates
    matrix_trainable = qml.matrix(trainable_op)
    trainable_matrix = matrix_trainable(thetas, total_qubits)

    # Compute the effective operator matrix
    effective_operator = trainable_matrix.conj().T @ full_operator @ trainable_matrix

    return effective_operator


def generate_bit_strings(n):
    """Generate all possible bit strings of length n."""
    return np.array(list(product([0, 1], repeat=n)))


def check_mth_bits_pairs(bitstring_pairs, m):
    """Check whether the m-th bits of the bitstring pairs are:
    - both 0
    - at least one is set (either 1 or both 1)
    """
    # Extract the m-th bit from both bitstrings in the pair
    mth_bits_first = bitstring_pairs[:, :, 0, m]  # m-th bit from first bitstring in pair
    mth_bits_second = bitstring_pairs[:, :, 1, m]  # m-th bit from second bitstring in pair

    # Condition 1: Both bits are 0
    both_zero = (mth_bits_first == 0) & (mth_bits_second == 0)

    # Condition 2: At least one bit is set (logical OR)
    one_is_set = (mth_bits_first == 1) | (mth_bits_second == 1)

    return both_zero, one_is_set

def build_related_vectors(x):
    # Candidate sort keys per root grid (paper App. E, Algorithm 1):
    # column 0: distance of x_m to the 0-grid -> x itself,
    # column 1: distance to the -pi grid -> x + pi,
    # column 2: distance to the +pi grid -> x - pi.
    dim = x.shape[0]
    ones = np.ones(dim)
    x1 = x
    x2 = x + np.pi * ones
    x3 = x - np.pi * ones
    return np.vstack([x1, x2, x3]).T


def sort_related_matrix(x_matrix):
    """
    Sorts a matrix by the absolute values of its elements and returns the sorted (m, n) indices.

    Args:
        x_matrix (np.ndarray): The input matrix to be sorted by absolute values.

    Returns:
        np.ndarray: An array of (m, n) indices of elements sorted by their absolute values.
    """
    # Flatten the matrix
    flat_matrix = x_matrix.flatten()

    # Get the indices that would sort the flattened matrix by absolute values
    sorted_indices = np.argsort(np.abs(flat_matrix))

    # Map flat indices to (m, n) positions
    sorted_mn_indices = np.unravel_index(sorted_indices, x_matrix.shape)

    # Convert to an array of (m, n) tuples and transpose for correct shape
    mn_array = np.array(sorted_mn_indices).T

    # Create a sorted matrix (optional)
    sorted_matrix_by_abs = flat_matrix[sorted_indices].reshape(x_matrix.shape)

    return mn_array, sorted_matrix_by_abs


def update_root_points_with_mask(root_points_arr, mask_with_mth_bit_condition, x_tilde_ij, n_dims=None):
    """
    Update entries of root_points_arr with x_tilde_ij where the entries are not yet set and meet the mth bit condition.

    Args:
        root_points_arr (np.ndarray): The array of root points with shape (2^n_dims, 2^n_dims, n_dims).
        mask_with_mth_bit_condition (np.ndarray): Array of indices meeting the mth bit condition with shape (N, 2).
        x_tilde_ij (np.ndarray): The vector to set at the specified positions, with shape (6,).
        n_dims (int): data dimensionality

    Returns:
        None; updates root_points_arr in place.
    """
    if n_dims is None:
        n_dims = len(x_tilde_ij)
    
    assert root_points_arr.shape == (2**n_dims, 2**n_dims, n_dims), (
        f"root_points_arr shape mismatch: got {root_points_arr.shape}, "
        f"expected ({2**n_dims}, {2**n_dims}, {n_dims})"
    )

    # Actually, it should be the entries of root_point_arr which are set to None, as this means they are not set
    is_none_vector = np.all(root_points_arr == np.array([None] * n_dims), axis=-1)

    # Combine the masks to find where both conditions are met
    combined_condition = np.logical_and(is_none_vector, mask_with_mth_bit_condition)

    # Update the root points accordingly
    root_points_arr[combined_condition] = x_tilde_ij



class qlrp:
    def __init__(self, experiment):
        self.experiment = experiment
        self.X = experiment.X
        self.dim = self.X.shape[1]
        self.n_classes = experiment.num_classes
        self.root_points = np.zeros((self.X.shape[0], 2 ** self.dim, 2 ** self.dim, self.dim),
                                    dtype=complex)  # initialize arr to keep track of different rootpoints for idx i,j

        # compute the bitstring pairs and indices
        bit_strings = generate_bit_strings(self.dim)
        self.bit_strings = bit_strings
        num_bitstrings = len(bit_strings)
        self.bitstring_pairs = np.array(list(product(bit_strings, repeat=2))).reshape(num_bitstrings, num_bitstrings, 2,
                                                                                      self.dim)
        self.debug = False

    def root_point_algorithm1(self, x):
        assert self.dim == x.shape[0], (
            f"input dim mismatch: x has shape {x.shape}, expected first dim {self.dim}"
        )
        root_points_arr = np.full((2 ** self.dim, 2 ** self.dim, self.dim), None, dtype=object)
        x_matrix = build_related_vectors(x)

        mn_array, sorted_matrix_by_abs = sort_related_matrix(x_matrix)

        # Walk the grid candidates from closest to farthest (Algorithm 1 in the
        # paper appendix). Each entry of the root-point array receives the first
        # -- and therefore closest -- candidate that is a valid root for it
        # (update_root_points_with_mask only fills entries that are still unset).
        unset_template = np.array([None] * self.dim)
        for cur_mn_elem in mn_array:
            x_tilde_ij, mask_with_mth_bit_condition = self.perform_loop(cur_mn_elem, x)
            update_root_points_with_mask(root_points_arr, mask_with_mth_bit_condition, x_tilde_ij)
            # Early stopping: all entries have a root point assigned.
            if not np.any(np.all(root_points_arr == unset_template, axis=-1)):
                break
        return root_points_arr

    def perform_loop(self, cur_mn_elem, x_ij):
        assert self.dim == x_ij.shape[0], (
            f"input dim mismatch: x_ij has shape {x_ij.shape}, expected first dim {self.dim}"
        )
        x_tilde_ij = np.zeros(self.dim, dtype=complex)
        for k in range(self.dim):  # build the root point: differs from x only in component cur_mn_elem[0]
            if k != cur_mn_elem[0]:
                x_tilde_ij[k] = x_ij[k]
            else:
                if cur_mn_elem[1] == 0:
                    x_tilde_ij[k] = 0
                elif cur_mn_elem[1] == 1:
                    x_tilde_ij[k] = -np.pi
                elif cur_mn_elem[1] == 2:
                    x_tilde_ij[k] = np.pi

        # now reverse the map to find the i,j for which this is a root point
        both_zero, one_is_set = check_mth_bits_pairs(self.bitstring_pairs, cur_mn_elem[0])
        if cur_mn_elem[1] == 0:  # if n=1
            # then find the bitstring pairs for which at least on of the mth bits is set
            mask_with_mth_bit_condition = one_is_set
            if self.debug:
                print(f"current mn element is {cur_mn_elem}, finding bitstring pairs with mth bit set")

        else:  # if n=2 or n=3
            mask_with_mth_bit_condition = both_zero
            if self.debug:
                print(f"current mn element is {cur_mn_elem}, finding bitstring pairs with both mth bits not set")
        return x_tilde_ij, mask_with_mth_bit_condition  # return the root point as well as the indices for which this is a root point

    def compute_root_points_alg1(self):
        """
        Compute the root points for each data point using Algorithm 1.
        """
        for idx, x in enumerate(tqdm(self.X, desc="Computing root points using Algorithm 1")):
            root_points_arr = self.root_point_algorithm1(x)
            self.root_points[idx] = root_points_arr

    def compute_all_classes_relevances(self, cur_input, cur_root_point, thetas):
        """
        Compute the relevances for all classes for a specific input and root point.
        Args:
            cur_input (np.ndarray): The input data point.
            cur_root_point (np.ndarray): The root point for the input data point.
            thetas (np.ndarray): The trainable parameters.
        Returns:
            relevances (np.ndarray): The computed relevance. Shape (C, d) where C is the number of classes and d is the input dimension.
            conservativites (np.ndarray): 1 - The relative approximation error. Shape (C,).
            real_outputs (np.ndarray): The real output of the PQC, computed using its matrix representation. Shape (C,).
        """
        # float64 throughout: the derivative side is already cast (get_derivs_cached);
        # float32 inputs would otherwise cap conservation at ~1e-8 absolute
        # (root points are stored complex128 with zero imaginary part)
        cur_input = jnp.asarray(cur_input, dtype=jnp.float64)
        cur_root_point = jnp.asarray(jnp.real(cur_root_point), dtype=jnp.float64)
        thetas = jnp.asarray(thetas, dtype=jnp.float64)

        dim = self.dim

        # 1) Per-feature Taylor terms (complex)
        T_complex = tf_density_terms_single(cur_input, cur_root_point)  # (H, H, d)

        # 2) Realify the terms (the density itself is realified separately below)
        T_real = complex_to_real_matrix(T_complex)             # (2H, 2H, d)

        # 3) True encoded density (exact) for output target
        rho_exact_complex = density_complex(cur_input)
        rho_exact_real = complex_to_real_matrix(rho_exact_complex)  # (2H,2H)

        # 4) Observables (per class), realified
        observable_matrices = jnp.stack(
            [complex_to_real_matrix(compute_operator_with_trainable(c, thetas, total_qubits=dim)) for c in range(self.n_classes)],
            axis=0
        )  # (C, 2H, 2H), real

        # 5) Build R_A_all (numerator) and true outputs per class
        # Using exact density in numerators (consistent with original R_f); factor 1/2 as before
        A_rho_exact = rho_exact_real               # (2H,2H)
        R_A_all = 0.5 * A_rho_exact[None, :, :] * observable_matrices  # (C, 2H, 2H)
        true_outputs = jnp.sum(R_A_all, axis=(1, 2))                    # (C,)

        # 6) Relevance distribution using TF terms
        # Safe per-class fractions with TF denominator; shape (C,2H,2H)
        denom = A_rho_exact[None, :, :]                                   # broadcast (C,2H,2H)
        fraction_all = jnp.where(denom != 0.0, R_A_all / denom, 0.0)   # (C,2H,2H)

        # Per-class feature relevances: (C,d)
        # Sum over matrix indices (i,j), keep k
        R_k_all = jnp.einsum('ijk,cij->ck', T_real, fraction_all)      # (C,d), relevances for each class and input dim
        R_sum_all = jnp.sum(R_k_all, axis=-1)                          # (C,) approximation of output using QLRP

        abs_err = jnp.abs(R_sum_all - true_outputs)                     # (C,)
        eps = 1e-10
        rel_err = abs_err / (jnp.abs(true_outputs) + eps)               # (C,)
        conservativities = 1.0 - rel_err
        relevances = R_k_all
        return relevances, conservativities, true_outputs

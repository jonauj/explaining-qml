import os
import pickle
import numpy as np
import jax
import jax.numpy as jnp
import optax
import torch
import pennylane as qml
from tqdm import tqdm

from multi_observable_PQC import create_pqc_for_ncomponents
import utils


class BaseExperiment:
    """
    Shared experiment logic for the PQC classification tasks (orbitals, MNIST):
    data/weights bookkeeping, evaluation, root-point search, derivative helpers,
    and PyTorch wrappers used by QLRP and the other explanation methods.

    Subclasses provide the dataset- and path-specific pieces:
        _X_KEY                  key of the model-input matrix in the data dict
        _load_data()            build the dataset dict
        _weights_dir()          directory passed to load_best_weights (or None)
        _weights_filename()     weights file name inside that directory
        _default_weights_path() fallback path when no directory is given
        _init_state()           constructor-identity dict stored in pickles
        _restore_init(init)     restore identity attributes from that dict
    """

    def __init__(self, n_components, n_layers, base_dir=None, verbose=False):
        self.n_components = n_components
        self.n_layers = n_layers
        self.base_dir = base_dir
        self.verbose = verbose

        # Load data
        self.data = self._load_data()
        self.X = self.data[self._X_KEY]
        self.classes = self.data['y_combined']
        self.num_classes = len(np.unique(self.classes))

        # Create PQC
        self.pqc, self.observables, self.device = create_pqc_for_ncomponents(
            self.n_components, n_classes=self.num_classes)

        # Load or train weights
        self.load_best_weights(self._weights_dir())

        # Compute predictions for all data
        self.evaluate()

        print(f"✅ {type(self).__name__} initialized: {len(self.X)} samples, {self.n_components} components")

    #### Persistence ####

    def save_experiment(self, file_path, include_data=True, verbose=False):
        """
        Save the current experiment instance to a single file.

        Args:
            file_path (str): Path to the output pickle file.
            include_data (bool): Whether to persist full `self.data`.
                                 Set to False for smaller files.
            verbose (bool): Whether to print additional information during saving.
        """
        state = {
            "init": self._init_state(),
            "thetas": np.array(self.thetas) if hasattr(self, "thetas") else None,
            "preds": np.array(self.preds) if hasattr(self, "preds") else None,
            "accuracy": float(self.accuracy) if hasattr(self, "accuracy") else None,
            "root_points": np.array(self.root_points) if hasattr(self, "root_points") else None,
            "data": self.data if include_data else None,
        }

        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(file_path, "wb") as f:
            pickle.dump(state, f)

        if verbose:
            print(f"✅ Experiment saved to {file_path}")

    @classmethod
    def load_experiment(cls, file_path, verbose=False):
        """
        Load an experiment instance from a file created by `save_experiment`.

        Args:
            file_path (str): Path to the saved pickle file.
            verbose (bool): Whether to print additional information during loading.
        Returns:
            BaseExperiment subclass instance: Restored experiment.
        """
        with open(file_path, "rb") as f:
            state = pickle.load(f)

        init = state.get("init", {})
        obj = cls.__new__(cls)
        obj._restore_init(init)

        # Restore or rebuild data
        data = state.get("data", None)
        if data is None:
            data = obj._load_data()
        obj.data = data
        obj.X = obj.data[cls._X_KEY]
        obj.classes = obj.data["y_combined"]
        obj.num_classes = len(np.unique(obj.classes))

        # Recreate PQC runtime objects
        obj.pqc, obj.observables, obj.device = create_pqc_for_ncomponents(
            obj.n_components, n_classes=obj.num_classes
        )

        # Restore trained weights and derived attributes
        thetas = state.get("thetas", None)
        if thetas is None:
            obj.load_best_weights(obj._weights_dir())
        else:
            obj.thetas = jnp.array(thetas)

        preds = state.get("preds", None)
        if preds is None:
            obj.evaluate()
        else:
            obj.preds = jnp.array(preds)
            obj.accuracy = state.get("accuracy", None)
            if obj.accuracy is None:
                predicted_classes = utils.predict_class(obj.preds.T)
                obj.accuracy = utils.accuracies(predicted_classes, obj.classes)

        root_points = state.get("root_points", None)
        if root_points is not None:
            obj.root_points = np.array(root_points)

        if verbose:
            print(f"✅ Loaded experiment from {file_path}")
        return obj

    def load_best_weights(self, base_dir=None):
        """Load the pre-trained weights for this configuration; raise if they are missing."""
        if base_dir is not None:
            weights_path = os.path.join(base_dir, self._weights_filename())
        else:
            weights_path = self._default_weights_path()
        print(f"Attempting to load pre-trained PQC weights from: {weights_path}")
        try:
            self.thetas = jnp.load(weights_path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"No pre-trained PQC weights found at: {weights_path}\n"
                "Run the corresponding hyperparameter-sweep notebook (or "
                "scripts/run_pipeline.py) first, and pass base_dir pointing at the "
                "sweep configuration directory, e.g. "
                "data/<dataset>/hyperparameter_sweep/<config>/."
            ) from None
        print(f"✅ Loaded pre-trained PQC weights from components sweep")
        print(f"Using {self.n_layers} layers and {self.n_components} components")
        print(f"Shape of loaded weights: {self.thetas.shape}")

    #### Evaluation ####

    def compute_out(self, inputs, weights):
        """Computes the output of the corresponding label in the qnn"""
        out = lambda inputs, weights: self.pqc(inputs, weights)
        return jax.vmap(out, in_axes=(0, None), out_axes=0)(
            inputs, weights
        )

    def evaluate(self):
        """
        Evaluate the model on the dataset loaded into the class.

        This method uses the internally stored data and the trained thetas to
        evaluate the model, returning the predictions.

        Returns:
            numpy.ndarray: The model's predictions for the loaded dataset.
        """
        if self.X is None:
            raise ValueError("No X loaded. Please load the data first.")
        if self.thetas is None:
            raise ValueError("Thetas not set. Please train or load the thetas first.")

        outputs = jnp.array(self.compute_out(self.X, self.thetas))
        self.preds = outputs
        predicted_classes = utils.predict_class(self.preds.T)
        self.accuracy = utils.accuracies(predicted_classes, self.classes)

        if self.verbose:
            print(f"Accuracy: {self.accuracy:.3f}")

        return outputs

    #### Root point search methods ####

    def compute_out_batch(self, inputs, weights):
        # Vectorize the pqc over inputs
        return jnp.array(jax.vmap(lambda input: self.pqc(input, weights))(inputs))

    def batch_loss_fn(self, inputs, weights, output_dim, targets):
        outputs = self.compute_out_batch(inputs, weights).T
        # Focusing on the specific output dimension for each input
        selected_outputs = outputs[:, output_dim]
        return jnp.mean((selected_outputs - targets) ** 2)

    def optimize_batch_inputs(self, initial_inputs, weights, output_dim, targets, n_iters=100, learning_rate=0.01):
        grad_batch_loss_fn = jax.jit(jax.grad(self.batch_loss_fn, argnums=0))
        inputs_var = initial_inputs
        optimizer = optax.adam(learning_rate)
        opt_state = optimizer.init(inputs_var)

        for _ in tqdm(range(n_iters), desc="Finding root points using gradient descent"):
            grads = grad_batch_loss_fn(inputs_var, weights, output_dim, targets)
            updates, opt_state = optimizer.update(grads, opt_state, inputs_var)
            inputs_var = optax.apply_updates(inputs_var, updates)

        return inputs_var

    def compute_root_points(self):
        """Compute root points for the dataset."""

        # Target values for the specific output dimension (e.g., zeros)
        targets = jnp.zeros(self.X.shape[0])

        full_root_points = np.zeros(shape=np.unique(self.classes).shape + self.X.shape)

        for out_dim in range(self.num_classes):
            full_root_points[out_dim] = self.optimize_batch_inputs(self.X, self.thetas, out_dim, targets, n_iters=500,
                                                                   learning_rate=0.01)

        self.root_points = full_root_points
        return full_root_points

    def sample_class_indices(self, n_samples_per_class):
        """Sample random indices from each class."""
        random_indices = []
        for class_id in range(self.num_classes):
            class_indices = np.where(self.classes == class_id)[0]
            if len(class_indices) >= n_samples_per_class:
                sampled = np.random.choice(class_indices, n_samples_per_class, replace=False)
            else:
                sampled = class_indices
            random_indices.append(sampled)
        return np.array(random_indices)

    #### File helpers ####

    def save_file(self, data, filename, xai_dir):
        """Save data to file with PQC approach structure."""
        os.makedirs(xai_dir, exist_ok=True)
        save_path = f"{xai_dir}/{filename}"
        np.save(save_path, data)

    def load_file(self, filename, xai_dir):
        """Load data from file with PQC approach structure."""
        load_path = f"{xai_dir}/{filename}"
        return np.load(load_path)

    #### Derivative helpers ####

    def compute_gradients(self, data):
        """
        Computes the gradient array for the given dataset.

        Returns:
            numpy.ndarray: Array of gradients for each data point.
        """

        # Compute the Jacobian of the circuit output with respect to inputs
        jac_fn = jax.jit(jax.jacfwd(self.pqc, argnums=0))
        batch_jac_fn = jax.jit(jax.vmap(jac_fn, in_axes=(0, None), out_axes=0))
        grads_batch = jnp.array(batch_jac_fn(data, self.thetas, ))
        return grads_batch

    def compute_diag_hessians(self, data):
        """
        Computes the diagonal Hessian array for the given dataset.

        Returns:
            numpy.ndarray: Array composed of the diagonals of the Hessian for each data point.
        """

        hessian_fn = jax.jit(jax.hessian(self.pqc, argnums=0))
        batch_hessian_fn = jax.jit(jax.vmap(hessian_fn, in_axes=(0, None), out_axes=0))
        hess_batch = jnp.array(batch_hessian_fn(data, self.thetas, ))
        return np.diagonal(hess_batch, axis1=2, axis2=3)

    #### PyTorch wrappers ####

    def get_pytorch_model(self):
        """
        Builds a PyTorch model from the given PQC and parameters.

        Returns:
            torch.nn.Sequential: The PyTorch model.
        """
        shapes = {"weights": self.thetas.shape}
        init_method = {
            "weights": torch.tensor(np.array(self.thetas)),
        }
        pqc_clone, _, _ = create_pqc_for_ncomponents(self.n_components, n_classes=self.num_classes)
        qlayer = qml.qnn.TorchLayer(pqc_clone, shapes, init_method)
        model = torch.nn.Sequential(qlayer)

        return model

    def get_pytorch_model_batched(self):
        """
        Builds a batched PyTorch model from the given PQC and parameters.

        Returns:
            torch.nn.Sequential: The PyTorch model.
        """

        # Define the compute_out function
        def compute_out_torch(inputs, weights):
            out = lambda input, weight: self.pqc(input, weight)
            return torch.stack(torch.vmap(out, in_dims=(0, None))(inputs, weights)).T

        # Define a PyTorch layer using the vmapped function from earlier
        class pqc_pytorch(torch.nn.Module):
            def __init__(self, thetas):
                super().__init__()
                # float64 so the exact-Shapley path is not capped at float32 precision
                self.thetas = torch.tensor(np.asarray(thetas, dtype=np.float64))

            def forward(self, inputs):
                return compute_out_torch(inputs, self.thetas)

        # Append the custom module to the sequential model
        model = torch.nn.Sequential(pqc_pytorch(self.thetas))

        return model

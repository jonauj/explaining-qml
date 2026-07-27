from class_BaseExperiment import BaseExperiment
from get_mnist_data import get_mnist_data


class MNISTExperiment(BaseExperiment):
    """
    Experiment class for the PCA-reduced MNIST digit-pair task; shared logic
    (evaluation, root points, derivatives, persistence, PyTorch wrappers)
    lives in BaseExperiment.

    data_seed makes the filtering/split/PCA reproducible (None draws fresh).
    """

    _X_KEY = 'X_combined_final'

    def __init__(self, n_components=4, digit_pair=(0, 1), n_layers=3, base_dir=None, verbose=False, data_seed=None):
        self.digit_pair = digit_pair
        self.data_seed = data_seed
        super().__init__(n_components=n_components, n_layers=n_layers,
                         base_dir=base_dir, verbose=verbose)

    def _load_data(self):
        return get_mnist_data(n_components=self.n_components, digit_pair=self.digit_pair,
                              random_state=self.data_seed, verbose=self.verbose)

    def _weights_dir(self):
        if self.base_dir is None:
            return None
        return f"{self.base_dir}/hyperparameter_sweep/layers_{self.n_layers}_components_{self.n_components}"

    def _weights_filename(self):
        return "pqc_weights_rep_0.npy"

    def _default_weights_path(self):
        (y0, y1) = self.digit_pair
        return f"MNIST/{y0}_{y1}/pqc_approach/layers_{self.n_layers}_components_{self.n_components}/pqc_weights_rep_0.npy"

    def _init_state(self):
        return {
            "n_components": self.n_components,
            "n_layers": self.n_layers,
            "digit_pair": getattr(self, "digit_pair", (0, 1)),
            "base_dir": getattr(self, "base_dir", None),
            "verbose": getattr(self, "verbose", False),
            "data_seed": getattr(self, "data_seed", None),
        }

    def _restore_init(self, init):
        self.n_components = init.get("n_components", 4)
        self.n_layers = init.get("n_layers", 3)
        self.digit_pair = init.get("digit_pair", (0, 1))
        self.base_dir = init.get("base_dir", None)
        self.verbose = init.get("verbose", False)
        self.data_seed = init.get("data_seed", None)

from class_BaseExperiment import BaseExperiment
from get_orbitals_data import get_orbitals_data


class OrbitalsExperiment(BaseExperiment):
    """
    Experiment class for the p-/d-orbitals datasets; shared logic (evaluation,
    root points, derivatives, persistence, PyTorch wrappers) lives in
    BaseExperiment.

    data_seed makes the generated dataset reproducible (None draws fresh data).
    """

    _X_KEY = 'X_combined'

    def __init__(self, n_components=3, n_layers=3, orb="p", base_dir=None, verbose=False, data_seed=None):
        self.orb = orb
        self.data_seed = data_seed
        super().__init__(n_components=n_components, n_layers=n_layers,
                         base_dir=base_dir, verbose=verbose)

    def _load_data(self):
        return get_orbitals_data(n_components=self.n_components, orb=self.orb,
                                 seed=self.data_seed, verbose=False)

    def _weights_dir(self):
        return self.base_dir

    def _weights_filename(self):
        return f"pqc_weights_comp{self.n_components}_rep0.npy"

    def _default_weights_path(self):
        return f"{self.orb}_orbitals-task/pqc_approach/components_{self.n_components}/pqc_weights_comp{self.n_components}_rep0.npy"

    def _init_state(self):
        return {
            "n_components": self.n_components,
            "n_layers": self.n_layers,
            "orb": getattr(self, "orb", "p"),
            "base_dir": getattr(self, "base_dir", None),
            "verbose": getattr(self, "verbose", False),
            "data_seed": getattr(self, "data_seed", None),
        }

    def _restore_init(self, init):
        self.n_components = init.get("n_components", 3)
        self.n_layers = init.get("n_layers", 3)
        self.orb = init.get("orb", "p")
        self.base_dir = init.get("base_dir", None)
        self.verbose = init.get("verbose", False)
        # Old pickles predate data_seed; None reproduces their (entropy-seeded) behavior.
        self.data_seed = init.get("data_seed", None)

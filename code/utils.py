import numpy as np
import jax.numpy as jnp
import os
import random
import yaml
import pandas as pd

from typing import Optional, Iterable, Dict, Any, Union

def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs. JAX uses explicit keys and is not affected."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

def predict_class(prediction):
    return np.argmax(prediction, axis=1)


def accuracies(predicted_classes, ground_truth_classes):
    return np.mean(predicted_classes == ground_truth_classes)


def save_thetas_checkpoint(thetas, n_layers, rep, layer_map='', folder="hyperparameter_sweep"):
    if not os.path.exists(folder):
        os.makedirs(folder)
    filename = os.path.join(folder, f"thetas_{layer_map}_layers{n_layers}_rep{rep}.npy")
    jnp.save(filename, thetas)


def load_thetas_checkpoint(n_layers, rep, layer_map='', folder="hyperparameter_sweep"):
    filename = os.path.join(folder, f"thetas_{layer_map}_layers{n_layers}_rep{rep}.npy")
    if os.path.exists(filename):
        return jnp.load(filename)
    print(f"Checkpoint file {filename} not found.")
    return None


_CONSTANTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'constants.yaml')


def _load_constants() -> dict:
    """Return the constants dict, or {} if the file doesn't exist yet."""
    if not os.path.exists(_CONSTANTS_PATH):
        return {}
    with open(_CONSTANTS_PATH, 'r') as f:
        return yaml.safe_load(f) or {}


def _to_native(value):
    """Unwrap numpy/jax scalars to plain Python so yaml.safe_dump accepts them."""
    try:
        return value.item()
    except (AttributeError, ValueError):
        return value


def update_constants(experiment, variable, new_value):
    """Set constants.yaml[experiment][variable] = new_value.

    Creates the file or the experiment section if missing.
    experiment: 'p_orbitals' | 'd_orbitals' | 'mnist'.
    """
    data = _load_constants()
    data.setdefault(experiment, {})[variable] = _to_native(new_value)
    os.makedirs(os.path.dirname(_CONSTANTS_PATH), exist_ok=True)
    with open(_CONSTANTS_PATH, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def get_constants(experiment, variable):
    """Read constants.yaml[experiment][variable].

    Raises ValueError if the file, experiment section, or variable is missing.
    experiment: 'p_orbitals' | 'd_orbitals' | 'mnist'.
    """
    data = _load_constants()
    if experiment not in data:
        raise ValueError(f"Experiment {experiment!r} not found in {_CONSTANTS_PATH}")
    if variable not in data[experiment]:
        raise ValueError(
            f"Variable {variable!r} not found under experiment {experiment!r} "
            f"in {_CONSTANTS_PATH}"
        )
    return data[experiment][variable]

def load_npz_dict(
    filepath: str,
    expected_keys: Optional[Iterable[str]] = None,
    convert_scalars: bool = True,
    allow_pickle: bool = True,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Load a .npz file saved via np.savez(...) into a regular Python dictionary.

    Parameters
    ----------
    filepath : str
        Path to the .npz file.
    expected_keys : Optional[Iterable[str]]
        If provided, validates that these keys exist in the file.
    convert_scalars : bool
        If True, converts 0-d numpy arrays to Python scalars.
    allow_pickle : bool
        If True, allows loading pickled objects (use with caution).
    verbose : bool
        If True, prints additional information during loading.

    Returns
    -------
    dict
        Dictionary containing all stored arrays/objects.
    """
    if verbose:
        print(f"📂 Loading data from {filepath}...")
        if allow_pickle:
            print("⚠️  Warning: allow_pickle=True can be a security risk if loading untrusted files.")
    with np.load(filepath, allow_pickle=allow_pickle) as data:
        result = {}

        for key in data.files:
            value = data[key]

            # Convert 0-d arrays to Python scalars (optional)
            if convert_scalars and isinstance(value, np.ndarray) and value.ndim == 0:
                value = value.item()

            result[key] = value

    # Optional validation
    if expected_keys is not None:
        missing = set(expected_keys) - set(result.keys())
        if missing:
            raise KeyError(
                f"Missing expected keys in {filepath}: {missing}"
            )
    if verbose:
        print(f"✅ Loaded data from {filepath} with keys: {list(result.keys())}")

    return result


def load_all_results_from_csv(
    filepath: str,
    group_cols: Optional[Iterable[str]] = None,
    sort_col: Optional[str] = "epoch",
    verbose: bool = False,
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """
    Load sweep results from CSV and reconstruct `all_results`.

    Parameters
    ----------
    filepath : str
        Path to the CSV file saved from a hyperparameter sweep.
    group_cols : Optional[Iterable[str]]
        Columns that identify one run (one entry in the original all_results list).
        If None, a default set is inferred from available columns.
    sort_col : Optional[str]
        Column used to sort each run, typically "epoch".
    verbose : bool
        If True, prints a short summary.

    Returns
    -------
    tuple[list[pd.DataFrame], pd.DataFrame]
        (all_results, results_df)
    """
    results_df = pd.read_csv(filepath)

    if group_cols is None:
        preferred_group_cols = [
            "n_components",
            "n_layers",
            "repetition",
            "experiment_type",
            "approach",
        ]
        group_cols = [c for c in preferred_group_cols if c in results_df.columns]
        if "repetition" in results_df.columns:
            # A run must be uniquely identified by repetition and at least one sweep axis.
            if "n_layers" in results_df.columns or "n_components" in results_df.columns:
                pass
            else:
                group_cols = ["repetition"]

    group_cols = list(group_cols)
    required_cols = set(group_cols)
    missing = required_cols - set(results_df.columns)
    if missing:
        raise KeyError(f"Missing grouping columns in {filepath}: {missing}")
    if not group_cols:
        raise ValueError(
            "Could not infer grouping columns. Pass `group_cols` explicitly."
        )

    all_results = []
    for _, run_df in results_df.groupby(group_cols, sort=False):
        if sort_col is not None and sort_col in run_df.columns:
            run_df = run_df.sort_values(sort_col)
        all_results.append(run_df.reset_index(drop=True))

    if verbose:
        print(f"Loaded {len(all_results)} runs from {filepath}")
        print(f"Grouping columns: {group_cols}")
        print(f"Total rows: {len(results_df)}")

    return all_results, results_df


def save_nn_attributions_to_npz(
    batch_results: Dict[str, Any],
    filepath: str,
    verbose: bool = False
) -> None:
    """
    Save neural network batch attribution results to a numpy archive file.
    
    Flattens the nested structure:
    - attributions_by_class[class][method] (list of arrays) -> attributions_{class}_{method}
    - pixel_attributions_by_class[class][method] (list of arrays) -> pixel_attr_{class}_{method}
    - statistics[method][class_idx] (dict) -> stats_{method}_{class_idx}_{stat_key}
    
    Parameters
    ----------
    batch_results : Dict[str, Any]
        Output from compute_batch_attributions() containing attributions, pixel_attributions, and statistics.
    filepath : str
        Path where .npz file will be saved.
    verbose : bool
        If True, prints information about saved arrays.
    """
    save_dict = {}
    
    # Save attribution arrays (PCA space)
    if 'attributions_by_class' in batch_results:
        for class_idx in [0, 1]:
            for method, attr_list in batch_results['attributions_by_class'].get(class_idx, {}).items():
                if attr_list:
                    key = f"attributions_class{class_idx}_{method}"
                    save_dict[key] = np.array(attr_list)
    
    # Save pixel attribution arrays
    if 'pixel_attributions_by_class' in batch_results:
        for class_idx in [0, 1]:
            for method, attr_list in batch_results['pixel_attributions_by_class'].get(class_idx, {}).items():
                if attr_list:
                    key = f"pixel_attr_class{class_idx}_{method}"
                    save_dict[key] = np.array(attr_list)
    
    # Save statistics (flattened); scalars (e.g. sparsity) are stored as 0-d arrays
    if 'statistics' in batch_results:
        for method, class_stats in batch_results['statistics'].items():
            for class_key, stats_dict in class_stats.items():
                for stat_name, stat_value in stats_dict.items():
                    if isinstance(stat_value, (np.ndarray, list, float, int, np.floating, np.integer)):
                        key = f"stats_{method}_{class_key}_{stat_name}"
                        save_dict[key] = np.array(stat_value)
    
    # Save metadata
    save_dict['_methods'] = np.array(list(batch_results.get('statistics', {}).keys()), dtype=object)
    save_dict['_n_samples_per_class'] = np.array(
        len(next(iter(batch_results['attributions_by_class'].get(0, {}).values()), []))
    )
    
    np.savez(filepath, **save_dict)
    
    if verbose:
        print(f"✅ Neural network attributions saved to {filepath}")
        print(f"   Total keys saved: {len(save_dict)}")
        print(f"   Methods: {', '.join(batch_results.get('statistics', {}).keys())}")


def load_nn_attributions_from_npz(
    filepath: str,
    restore_structure: bool = True,
    verbose: bool = False
) -> Union[Dict[str, Any], tuple]:
    """
    Load neural network attribution results from a numpy archive file.
    
    Parameters
    ----------
    filepath : str
        Path to the saved .npz file.
    restore_structure : bool
        If True, reconstructs the original nested dict[class][method][arrays] structure.
        If False, returns the flattened dictionary.
    verbose : bool
        If True, prints information about loaded data.
    
    Returns
    -------
    Union[Dict[str, Any], tuple]
        If restore_structure=True:
            Batch results dict with structure:
            {'attributions_by_class': {0: {method: array, ...}, 1: {...}},
             'pixel_attributions_by_class': {0: {...}, 1: {...}},
             'statistics': {method: {class_0: {...}, class_1: {...}}, ...}}
        
        If restore_structure=False:
            Tuple of (reconstructed_dict, flat_dict) where flat_dict is the raw npz data.
    """
    with np.load(filepath, allow_pickle=True) as data:
        flat_dict = {key: data[key] for key in data.files}
    
    if not restore_structure:
        if verbose:
            print(f"Loaded {len(flat_dict)} arrays from {filepath}")
        return flat_dict
    
    # Reconstruct nested structure
    batch_results = {
        'attributions_by_class': {0: {}, 1: {}},
        'pixel_attributions_by_class': {0: {}, 1: {}},
        'statistics': {}
    }
    
    methods = set()
    
    # Restore attributions
    for key, value in flat_dict.items():
        if key.startswith('attributions_class'):
            parts = key.split('_', 2)
            if len(parts) >= 3:
                class_idx = int(parts[1][-1])
                method = parts[2]
                batch_results['attributions_by_class'][class_idx][method] = value
                methods.add(method)
        
        elif key.startswith('pixel_attr_class'):
            parts = key.split('_', 3)
            if len(parts) >= 4:
                class_idx = int(parts[2][5])
                method = '_'.join(parts[3:])
                batch_results['pixel_attributions_by_class'][class_idx][method] = value
                methods.add(method)
        
        elif key.startswith('stats_'):
            # stats_{method}_class_{idx}_{stat_name}: method and stat_name can
            # contain underscores themselves, so naive split('_') garbles them.
            # Anchor the parse on the literal '_class_<digit>' marker instead.
            body = key[len('stats_'):]
            method, sep, rest = body.partition('_class_')
            if sep and rest and rest[0].isdigit():
                class_idx_str, _, stat_name = rest.partition('_')
                class_key = f'class_{class_idx_str}'
                if method not in batch_results['statistics']:
                    batch_results['statistics'][method] = {}
                if class_key not in batch_results['statistics'][method]:
                    batch_results['statistics'][method][class_key] = {}
                batch_results['statistics'][method][class_key][stat_name] = value
                methods.add(method)
    
    if verbose:
        print(f"✅ Loaded neural network attributions from {filepath}")
        print(f"   Methods: {', '.join(sorted(methods))}")
        print(f"   Classes: 0, 1")
    
    return batch_results
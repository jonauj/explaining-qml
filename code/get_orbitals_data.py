import itertools

import numpy as np
import jax.numpy as jnp
from sklearn.model_selection import train_test_split

def generate_gaussian_blob(n_samples, n_components, mean, covariance, seed=None):
    """
    Generate samples from a Gaussian distribution.
    Args.
        n_samples (int): number of samples to generate
        n_components (int): dimensionality of the data
        mean (array float): center of the Gaussian
        covariance (array array float): covariance matrix of the Gaussian
        seed (int): fix randomness
    Returns
        samples (array array float): generated samples
    """

    # NOTE: callers in this codebase always pass diagonal covariance;
    # multivariate_normal is used here for generality.
    np.random.seed(seed)

    if len(mean) != n_components:
        raise ValueError("The provided mean doesn't have the right dimensions")
    if len(covariance) != n_components or (np.shape(covariance) != (n_components, n_components)):
        raise ValueError("The provided covariance doesn't have the right dimensions")
    
    samples = np.random.multivariate_normal(
        mean=mean,
        cov=covariance,
        size=n_samples,
    )

    return samples

def generate_mirrored_gaussian_blobs(
        n_samples, n_components, mean, covariance, seed=None
):
    """
    Generate samples from two Gaussian distributions with opposite means.
    Args.
        n_samples (int): number of samples to generate
        n_components (int): dimensionality of the data
        mean (array float): center of the Gaussian
        covariance (array array float): covariance matrix of the Gaussian
        seed (int): fix randomness
    Returns
        samples (array array float): generated samples
    """
    np.random.seed(seed)

    mean_op = -1. * mean

    n_samples_mean = n_samples // 2
    n_samples_op = n_samples - n_samples_mean

    samples_mean = generate_gaussian_blob(
        n_samples=n_samples_mean,
        n_components=n_components,
        mean=mean,
        covariance=covariance,
        seed=seed
    )
    if seed is not None:
        seed += 1
    samples_op = generate_gaussian_blob(
        n_samples=n_samples_op,
        n_components=n_components,
        mean=mean_op,
        covariance=covariance,
        seed=seed
    )

    samples = np.concatenate([samples_mean, samples_op])
    return samples

def generate_planar_gaussian_blobs(
        n_samples, n_components, mean, covariance, plane=[0,1], seed=None
):
    """
    Generate samples from Gaussian distributions arranged in a plane
    Args.
        n_samples (int): number of samples to generate
        n_components (int): dimensionality of the data
        mean (array int:): center of the Gaussian
        covariance (array array int): covariance matrix of the Gaussian
        plane (array int): pair of dimensions that define a plane
        seed (int): fix randomness
    Returns
        samples (array array float): generated samples
    """

    np.random.seed(seed)

    if len(plane) != 2:
        raise ValueError("plane must contain exactly two indices")
    mean_pp = mean.copy()
    mean_pm = mean.copy()
    mean_pm[plane[1]] *= -1.
    mean_mp = mean.copy()
    mean_mp[plane[0]] *= -1.
    mean_mm = mean_pm.copy()
    mean_mm[plane[0]] *= -1.

    n_samples_pp = n_samples // 4
    n_samples_pm = n_samples // 4
    n_samples_mp = n_samples // 4
    n_samples_mm = n_samples - 3 * (n_samples // 4)

    samples_pp = generate_gaussian_blob(
        n_samples=n_samples_pp,
        n_components=n_components,
        mean=mean_pp,
        covariance=covariance,
        seed=seed
    )
    if seed is not None:
        seed += 1
    samples_pm = generate_gaussian_blob(
        n_samples=n_samples_pm,
        n_components=n_components,
        mean=mean_pm,
        covariance=covariance,
        seed=seed
    )
    if seed is not None:
        seed += 1
    samples_mp = generate_gaussian_blob(
        n_samples=n_samples_mp,
        n_components=n_components,
        mean=mean_mp,
        covariance=covariance,
        seed=seed
    )
    if seed is not None:
        seed += 1
    samples_mm = generate_gaussian_blob(
        n_samples=n_samples_mm,
        n_components=n_components,
        mean=mean_mm,
        covariance=covariance,
        seed=seed
    )

    samples = np.concatenate([samples_pp,samples_pm,samples_mp,samples_mm])

    return samples

def generate_p_orbitals_dataset(
        n_samples, n_components=3, seed=None, verbose=False
):
    """
    Generate data-set for p-orbitals task.
    Args.
        n_samples (int): total number of samples
        n_components (int): dimensionality of the data
        seed (int): fix randomness
        verbose (bool): increase output verbosity
    Return
        X (array array float): feature matrix
        y (array int): vector of labels
    """
    if verbose:
        print("Generating data-set for p-orbitals")
        print("Data dimension = number of classes = ", n_components)

    # redundant, but for clarity
    n_classes = n_components
    
    np.random.seed(seed)

    n_samples_classes = [n_samples // n_classes] * n_classes
    delta = n_samples - sum(n_samples_classes)
    for i in range(delta):
        n_samples_classes[i] += 1
    
    y = np.concatenate([[i] * n_samples_classes[i] for i in range(n_classes)])
    # for each class, the mean is a one-hot encoded unit vector (centroids at +-1,
    # mirrored below)
    mean_classes = np.eye(n_components, dtype=float)
    # isotropic covariance with per-component variance 1/20
    covariance = np.eye(n_components, dtype=float) / 20.

    X = np.empty(shape=(n_samples, n_components))
    currently_filled = 0
    for i in range(n_classes):
        filling = currently_filled + n_samples_classes[i]
        X[currently_filled:filling] = generate_mirrored_gaussian_blobs(
            n_samples=n_samples_classes[i],
            n_components=n_components,
            mean=mean_classes[i],
            covariance=covariance,
            seed=seed
        )
        if seed is not None:
            seed += 2  # the mirrored generator consumes seeds (s, s+1)
        currently_filled = filling
    
    if verbose:
        print("Class: number of samples")
        print("=" * 25)
        for i in range(n_classes):
            print(str(i)+": "+str(n_samples_classes[i]))
        print("total number of samples: ", len(y))

    return X, y

def generate_d_orbitals_dataset(
        n_samples, n_components=3, seed=None, verbose=False
):
    """
    Generate data-set for d-orbitals task.
    Args.
        n_samples (int): total number of samples
        n_components (int): dimensionality of the data
        seed (int): fix randomness
        verbose (bool): increase output verbosity
    Return
        X (array array float): feature matrix
        y (array int): vector of labels
    """
    # n_classes = binom(n_components, 2)
    n_classes =  n_components * (n_components - 1) // 2
    if verbose:
        print("Generating data-set for d-orbitals")
        print("Data dimension = ", n_components)
        print("Number of classes = ", n_classes)

    np.random.seed(seed)

    n_samples_classes = [n_samples // n_classes] * n_classes
    delta = n_samples - sum(n_samples_classes)
    for i in range(delta):
        n_samples_classes[i] += 1
    
    y = np.concatenate([[i] * n_samples_classes[i] for i in range(n_classes)])

    # each class is specified by a plane specified by two components
    planes_classes = list(itertools.combinations(range(n_components), 2))

    # for each class, the mean is a vector with 0s everywhere except
    # for the two indices specifying the plane, where it's 1 / sqrt(2)
    mean_classes = np.zeros(shape=(n_classes,n_components), dtype=float)
    for (i, (x1, x2)) in enumerate(planes_classes):
        mean_classes[i][x1] = 1.
        mean_classes[i][x2] = 1.

    # isotropic covariance with per-component variance 1/20
    covariance = np.eye(n_components, dtype=float) / 20.

    X = np.empty(shape=(n_samples, n_components))
    currently_filled = 0
    for i in range(n_classes):
        filling = currently_filled + n_samples_classes[i]
        X[currently_filled:filling] = generate_planar_gaussian_blobs(
            n_samples=n_samples_classes[i],
            n_components=n_components,
            mean=mean_classes[i],
            covariance=covariance,
            plane=planes_classes[i],
            seed=seed
        )
        if seed is not None:
            seed += 4  # the planar generator consumes seeds (s, ..., s+3)
        currently_filled = filling
    
    if verbose:
        print("Class, plane, number of samples")
        print("=" * 31)
        for i in range(n_classes):
            print(str(i)+" "+str(planes_classes[i])+" :"+str(n_samples_classes[i]))
        print("total number of samples: ", len(y))

    return X, y

def get_orbitals_data(
        n_components=3, n_samples=999, test_size = 0.2, orb = "p", seed=None, verbose=True
):
    """
    Load p-orbital dataset, process it for training and testing
    Args.
        n_components (int): Data dimensionality
        n_samples (int): total number of data
        test_size (float): fraction of data that should not be used for training
        orb (str): choice between "p" and "d" orbitals
        seed (int): fix randomness
        verbose (bool): increase output verbosity
    Returns
        data (dict): Dictionary containing train/test splits and metadata
    """
    # Generate samples (seed makes the dataset itself reproducible, not just the split)
    if orb == "p":
        X, y = generate_p_orbitals_dataset(
            n_samples=n_samples, n_components=n_components, seed=seed, verbose=False
        )
    elif orb == "d":
        X, y = generate_d_orbitals_dataset(
            n_samples=n_samples, n_components=n_components, seed=seed, verbose=False
        )
    else:
        raise ValueError(f"Unsupported orbital type: {orb!r}. Expected 'p' or 'd'.")

    classes_unique = jnp.unique(y)
    if verbose:
        print(f"Class distribution")
        for class_unique in classes_unique:
            print(f"{class_unique}s = {np.sum(y==class_unique)}")

    # train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Convert to JAX arrays
    X_train = jnp.array(X_train)
    X_test = jnp.array(X_test)
    y_train = jnp.array(y_train)
    y_test = jnp.array(y_test)
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_combined': X,
        'y_combined': y,
        'n_components': n_components,
        'classes_unique': classes_unique
    }
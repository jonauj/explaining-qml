import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MaxAbsScaler
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms

def get_mnist_data(
    n_components=8,
    digit_pair=(0,1),
    balance_dataset=True,
    random_state=None,
    verbose=True,
    data_root=None
):
    """
    Load mnist dataset, filter for two digits, apply preprocessing pipeline.
    
    Args:
        n_components (int): Number of PCA components
        digit_pair (tuple): Digits to be compared
        balance_dataset (bool): Balance the dataset between classes
        random_state (int | None): Random seed (None draws a fresh split/balance)
        verbose (bool): Print processing information
        data_root (str | None): Directory used by torchvision to store/load MNIST.
            If None, defaults to <repo>/data independent of current working directory.
    
    Returns:
        dict: Dictionary containing train/test splits and metadata
    """
    # Resolve dataset root path independent of current working directory
    if data_root is None:
        data_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    os.makedirs(data_root, exist_ok=True)

    # Load MNIST dataset
    transform = transforms.ToTensor()
    mnist = datasets.MNIST(root=data_root, train=True, download=True, transform=transform)

    # Convert to numpy (N, 784)
    X = mnist.data.numpy().astype(np.float32) / 255.0
    X = X.reshape(X.shape[0], -1)
    y = mnist.targets.numpy().astype(int)

    (y0, y1) = digit_pair
    
    # Filter for digit_pair
    mask = (y == y0) | (y == y1)
    X_filtered = X[mask]
    y_filtered_digit_pair = y[mask]
    y_filtered = np.where(y_filtered_digit_pair == y0, 0, 1)
    
    if verbose:
        print(f"Original dataset: {X.shape[0]} samples")
        print(f"Filtered dataset ({y0}s and {y1}s): {X_filtered.shape[0]} samples")
        print(f"Class distribution: {y0}s={np.sum(y_filtered==0)}, {y1}s={np.sum(y_filtered==1)}")
    
    # Balance dataset if requested
    if balance_dataset:
        n_class_0 = np.sum(y_filtered == 0)
        n_class_1 = np.sum(y_filtered == 1)
        min_samples = min(n_class_0, n_class_1)
        
        # Get indices for each class
        idx_0 = np.where(y_filtered == 0)[0]
        idx_1 = np.where(y_filtered == 1)[0]
        
        # Randomly sample equal numbers from each class
        np.random.seed(random_state)
        selected_idx_0 = np.random.choice(idx_0, min_samples, replace=False)
        selected_idx_1 = np.random.choice(idx_1, min_samples, replace=False)
        
        # Combine indices
        selected_indices = np.concatenate([selected_idx_0, selected_idx_1])
        X_filtered = X_filtered[selected_indices]
        y_filtered = y_filtered[selected_indices]
        
        if verbose:
            print(f"Balanced dataset: {len(X_filtered)} samples ({min_samples} per class)")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered, y_filtered, test_size=0.2, random_state=random_state, stratify=y_filtered
    )
    
    # Apply PCA
    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    X_combined_pca = pca.transform(X_filtered)
    
    if verbose:
        print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
        print(f"Total explained variance: {pca.explained_variance_ratio_.sum():.3f}")
    
    # Apply MaxAbsScaler after PCA for scaling to [-1, 1] without shifting
    pca_scaler = MaxAbsScaler()
    X_train_pca_scaled = pca_scaler.fit_transform(X_train_pca)
    X_test_pca_scaled = pca_scaler.transform(X_test_pca)
    X_combined_pca_scaled = pca_scaler.transform(X_combined_pca)
    
    return {
        'X_train': X_train_pca_scaled,
        'X_test': X_test_pca_scaled,
        'X_train_original': X_train,
        'X_test_original': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_combined_final': X_combined_pca_scaled,
        'y_combined': y_filtered,
        'pca': pca,
        'pca_scaler': pca_scaler,
        'n_components': n_components,
        'digit_pair': digit_pair,
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'original_data': X_filtered  # Keep original 28x28 pixel data for visualization
    }
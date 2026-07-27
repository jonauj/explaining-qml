import pennylane as qml
import jax
import jax.numpy as jnp
import optax
import numpy as np
import pandas as pd
from tqdm import tqdm

def encoding_wo_scaling(inputs):
    """Encode classical data into quantum circuit via RX rotations."""
    for i, inp in enumerate(inputs):
        qml.RX(inp, wires=i)

def create_pqc_for_ncomponents(n_components, n_classes=None):
    """
    Create a PQC function for a specific number of components and classes.
    
    Args:
        n_components (int): data dimensionality
        n_classes (int): number of classes
    
    Returns:
        tuple: (pqc_function, observables, device)
    """
    # Create device with appropriate number of wires
    device = qml.device("default.qubit", wires=n_components)

    # Make sure n_classes is valid
    if n_classes is None:
        n_classes = n_components

    if n_components < n_classes:
        raise ValueError("n_components should be >= n_classes.")
    
    # Create observables for the first NUM_CLASSES qubits
    obs_list = []
    for i in range(n_classes):
        obs_list.append(qml.PauliZ(i))
    
    @qml.qnode(device)
    def pqc_n_components(inputs, weights):
        encoding_wo_scaling(inputs)
        qml.StronglyEntanglingLayers(weights=weights, wires=range(n_components))
        return [qml.expval(obs) for obs in obs_list]
    
    return pqc_n_components, obs_list, device

def train_pqc_ncomponents(X_train, Y_train, X_val, Y_val, n_components, n_classes=None, n_epochs=100, n_layers=5, batch_size=0, seed=0):
    """
    Train PQC with a specific number of components and classes.
    
    Args:
        X_train, Y_train: Training data and labels
        X_val, Y_val: Validation data and labels  
        n_components (int): data dimensionality
        n_classes (int): number of classes
        n_epochs: Number of training epochs
        n_layers: Number of PQC layers
        batch_size: Batch size (0 for full batch)
        seed: Random seed
    
    Returns:
        tuple: (trained_weights, training_metrics)
    """
    # Create PQC for this number of components
    pqc_func, observables, device = create_pqc_for_ncomponents(n_components, n_classes)
    
    @jax.jit
    def compute_out(inputs, thetas):
        """Computes the output of the corresponding label in the qnn"""
        out = lambda input, thetas: pqc_func(input, thetas)
        result = jax.vmap(out, in_axes=(0, None), out_axes=0)(inputs, thetas)
        # Convert to array and transpose to ensure shape is (batch_size, n_classes) instead of (n_classes, batch_size)
        return jnp.transpose(jnp.array(result))
    
    @jax.jit
    def softmax(x):
        e_x = jax.nn.softmax(x, axis=1)
        return e_x
    
    @jax.jit
    def compute_accuracy(thetas, inputs, labels):
        """Computes the accuracy over the provided inputs and labels"""
        outputs = jnp.array(compute_out(inputs, thetas))
        predicted_classes = jnp.argmax(outputs, axis=1, keepdims=False)
        accuracy = jnp.mean(predicted_classes == labels)
        return accuracy
    
    @jax.jit
    def categorical_cross_entropy_loss(predictions, targets):
        """Computes the categorical cross-entropy loss."""
        predictions = softmax(predictions)
        num_classes = predictions.shape[1]
        one_hot_targets = jax.nn.one_hot(targets, num_classes)
        return -jnp.mean(jnp.sum(one_hot_targets * jnp.log(predictions + 1e-10), axis=1))
    
    @jax.jit
    def compute_cost(thetas, inputs, labels):
        """Computes the cost over the provided inputs and labels."""
        predictions = compute_out(inputs, thetas)
        predictions = jnp.array(predictions)
        cost = categorical_cross_entropy_loss(predictions, labels)
        return cost
    
    # Initialize weights and optimizer
    shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_components)
    np.random.seed(seed)
    thetas = np.random.random(size=shape)
    cosine_decay_scheduler = optax.cosine_decay_schedule(init_value=.1, decay_steps=n_epochs, alpha=0.95)
    optimizer = optax.adam(learning_rate=cosine_decay_scheduler)
    opt_state = optimizer.init(thetas)
    value_and_grad = jax.jit(jax.value_and_grad(lambda thetas, X, Y: compute_cost(thetas, X, Y), argnums=0))
    
    # Prepare for tracking metrics
    metrics = {
        "train_cost": [],
        "train_acc": [],
        "val_acc": [],
        'epoch': []
    }
    
    for epoch in tqdm(range(n_epochs), desc=f"Training n_components={n_components}"):
        # Batch processing (optional)
        if batch_size > 0 and batch_size < len(X_train):
            indices = jax.random.choice(jax.random.PRNGKey(epoch), len(X_train), shape=(batch_size,), replace=False)
            X_batch, Y_batch = X_train[indices], Y_train[indices]
        else:
            X_batch, Y_batch = X_train, Y_train
        
        # Compute cost and gradients
        epoch_cost, grads = value_and_grad(thetas, X_batch, Y_batch)
        updates, opt_state = optimizer.update(grads, opt_state)
        thetas = optax.apply_updates(thetas, updates)
        
        # Update metrics
        metrics["train_cost"].append(float(epoch_cost))
        train_acc = compute_accuracy(thetas, X_batch, Y_batch)
        metrics["train_acc"].append(float(train_acc))
        metrics['epoch'].append(epoch + 1)
        
        # Calculate and save validation accuracy
        val_acc = compute_accuracy(thetas, X_val, Y_val)
        metrics["val_acc"].append(float(val_acc))
    
    return thetas, pd.DataFrame(metrics)

def train_pqc(X_train, Y_train, X_val, Y_val, n_epochs=200, n_layers=3, batch_size=0, seed=0, n_components=None, n_classes=None):
    """
    Train a PQC using JAX-jitted functions for optimal performance.
    
    Args:
        X_train, Y_train: Training data
        X_val, Y_val: Validation data
        n_epochs (int): Number of training epochs
        n_layers (int): Number of circuit layers
        batch_size (int): Batch size (0 = full batch)
        seed (int): Random seed
        n_components (int): Number of components (if None, use data shape)
    
    Returns:
        tuple: (final_weights, training_metrics)
    """
    # Determine n_components from data if not provided
    if n_components is None:
        n_components = X_train.shape[1]

    if n_classes is None:
        n_classes = len(np.unique(Y_train))
    
    # Use the train_pqc_ncomponents function which works correctly
    return train_pqc_ncomponents(X_train, Y_train, X_val, Y_val, n_components, n_classes, n_epochs, n_layers, batch_size, seed)
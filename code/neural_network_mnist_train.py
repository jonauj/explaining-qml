import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from get_mnist_data import get_mnist_data
from typing import Optional, Tuple
from torch.utils.data import DataLoader, TensorDataset, random_split
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
import os
import json
import utils

class MNISTDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for MNIST digits data with PCA preprocessing.
    """
    
    def __init__(self, n_components: int = 6,
                 digit_pair = (0,1), batch_size: int = 32,
                 val_split: float = 0.2, num_workers: int = 15,
                 balance_dataset: bool = True, *, random_state: int):
        super().__init__()
        self.n_components = n_components
        self.digit_pair = digit_pair
        self.batch_size = batch_size
        self.val_split = val_split
        self.num_workers = num_workers
        self.balance_dataset = balance_dataset
        self.random_state = random_state
        
        # Will be populated in setup()
        self.data_dict = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
    def setup(self, stage: Optional[str] = None):
        """Setup train/validation/test datasets."""
        if self.data_dict is None:
            # Load and preprocess data
            self.data_dict = get_mnist_data(
                n_components=self.n_components,
                digit_pair = self.digit_pair,
                balance_dataset=self.balance_dataset,
                random_state=self.random_state,
                verbose=False
            )
        
        if stage == "fit" or stage is None:
            # Convert to tensors
            X_train_tensor = torch.FloatTensor(self.data_dict['X_train'])
            y_train_tensor = torch.LongTensor(self.data_dict['y_train'])
            
            # Create full training dataset
            full_train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            
            # Split into train and validation
            train_size = int((1 - self.val_split) * len(full_train_dataset))
            val_size = len(full_train_dataset) - train_size
            
            self.train_dataset, self.val_dataset = random_split(
                full_train_dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(self.random_state)
            )
            
        if stage == "test" or stage is None:
            # Test dataset
            X_test_tensor = torch.FloatTensor(self.data_dict['X_test'])
            y_test_tensor = torch.LongTensor(self.data_dict['y_test'])
            self.test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True if self.num_workers > 0 else False
        )

class MNISTDigitsClassifier(pl.LightningModule):
    """
    PyTorch Lightning module for MNIST digits binary classification.
    """
    
    def __init__(self, input_dim: int = 6,
                 hidden_dims: list = [64, 32], 
                 learning_rate: float = 0.001, dropout_rate: float = 0.2):
        super().__init__()
        self.save_hyperparameters()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        
        # Build network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer (2 classes: 0 vs 1)
        layers.append(nn.Linear(prev_dim, 2))
        
        self.network = nn.Sequential(*layers)
        
        # Metrics storage
        self.train_accuracy = []
        self.val_accuracy = []
        self.test_predictions = []
        self.test_targets = []
        
    def forward(self, x):
        return self.network(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == y).float() / len(y)
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == y).float() / len(y)
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        
        return {'val_loss': loss, 'val_acc': acc}
    
    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        
        # Get predictions and probabilities
        preds = torch.argmax(logits, dim=1)
        probs = F.softmax(logits, dim=1)
        acc = torch.sum(preds == y).float() / len(y)
        
        # Store predictions for later analysis
        self.test_predictions.extend(preds.cpu().numpy())
        self.test_targets.extend(y.cpu().numpy())
        
        # Log metrics
        self.log('test_loss', loss)
        self.log('test_acc', acc)
        
        return {'test_loss': loss, 'test_acc': acc, 'predictions': preds, 'probabilities': probs}
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler,
            'monitor': 'val_loss'
        }
    
    def get_test_results(self):
        """Return test predictions and targets for analysis."""
        return np.array(self.test_predictions), np.array(self.test_targets)
    
    def save_model(self, file_path: str, verbose: bool = False) -> None:
        """
        Save the model state dict to a file.
        
        Args:
            file_path: Path to save the model.
            verbose: Whether to print confirmation message.
        """
        os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
        torch.save(self.state_dict(), file_path)
        if verbose:
            print(f"✅ Model saved to {file_path}")
    
    @classmethod
    def load_model(cls, file_path: str, input_dim: int = None, hidden_dims: list = None, 
                   learning_rate: float = 0.001, dropout_rate: float = 0.2, verbose: bool = False):
        """
        Load a saved model from file.
        
        Args:
            file_path: Path to the saved model weights.
            input_dim: Input dimension. If None, will infer from state_dict.
            hidden_dims: List of hidden layer dimensions. Must match the saved model architecture.
            learning_rate: Learning rate for optimizer.
            dropout_rate: Dropout rate for model.
            verbose: Whether to print confirmation message.
        
        Returns:
            MNISTDigitsClassifier: Model with loaded weights.
        """
        state_dict = torch.load(file_path, map_location='cpu', weights_only=True)
        
        # Infer input_dim from state dict if not provided
        if input_dim is None:
            for key in state_dict.keys():
                if 'network.0.weight' in key:
                    input_dim = state_dict[key].shape[1]
                    break
            if input_dim is None:
                raise ValueError("Could not infer input_dim from saved model. Please provide it explicitly.")
        
        # Infer hidden_dims from state dict structure if not provided
        if hidden_dims is None:
            hidden_dims = []
            layer_idx = 0
            while True:
                weight_key = f'network.{layer_idx}.weight'
                if weight_key not in state_dict:
                    break
                # Get output dimension of this layer
                out_dim = state_dict[weight_key].shape[0]
                # Check if this is the final output layer (shape should be [2, ...])
                if out_dim == 2:
                    break
                hidden_dims.append(out_dim)
                layer_idx += 3  # Skip to next linear layer (ReLU and Dropout in between)
            
            if not hidden_dims:
                hidden_dims = [64, 32]  # Fallback default
        
        model = cls(input_dim=input_dim, hidden_dims=hidden_dims, learning_rate=learning_rate, dropout_rate=dropout_rate)
        model.load_state_dict(state_dict)
        
        if verbose:
            print(f"✅ Model loaded from {file_path}")
            print(f"   Input dim: {input_dim}, Hidden dims: {hidden_dims}")
        
        return model
    

def train_model(n_components: int,
                digit_pair: tuple,
                hidden_dims: list = [64, 32],
                max_epochs: int = 50, patience: int = 10,
                learning_rate: float = 0.001, batch_size: int = 32,
                base_dir: str = None,
                verbose: bool = True, *, random_state: int) -> Tuple[MNISTDigitsClassifier, dict]:
    """
    Train a model with specific configuration.
    
    Returns:
        Tuple of (trained_model, results_dict)
    """
    if verbose:
        print(f"Training model with {n_components} PCA components...")
    
    # Create data module
    data_module = MNISTDataModule(
        n_components=n_components, 
        digit_pair=digit_pair,
        batch_size=batch_size,
        val_split=0.2,
        num_workers=4,  # DataLoader worker count; set to 0 if you hit multiprocessing issues
        random_state=random_state
    )
    
    # Create model
    model = MNISTDigitsClassifier(
        input_dim=n_components,
        hidden_dims=hidden_dims,
        learning_rate=learning_rate,
        dropout_rate=0.2
    )
    
    (y0, y1) = digit_pair
    # Create output directory with NN-specific structure
    if base_dir is None:
        raise ValueError("base_dir must be provided to save model and logs.")
    os.makedirs(f"{base_dir}/lightning_logs", exist_ok=True)
    os.makedirs(f"{base_dir}/checkpoints", exist_ok=True)
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{base_dir}/checkpoints",
        filename=f"nn_mnist_n{n_components}_{{epoch:02d}}_{{val_acc:.3f}}",
        monitor='val_acc',
        mode='max',
        save_top_k=1,
        verbose=verbose
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        verbose=verbose,
        mode='min'
    )
    
    # Setup logger
    logger = CSVLogger(
        save_dir=f"{base_dir}/lightning_logs",
        name=f"nn_n_components_{n_components}"
    )
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        enable_progress_bar=verbose,
        enable_model_summary=verbose,
        accelerator='cpu',  # Use CPU for consistency
        deterministic=True
    )
    
    # Train model
    trainer.fit(model, data_module)
    
    # Test model
    test_results = trainer.test(model, data_module, verbose=verbose)
    
    # Get predictions for analysis
    test_preds, test_targets = model.get_test_results()
    
    # Compile results
    results = {
        'n_components': n_components,
        'digit_pair': digit_pair,
        'hidden_dims': hidden_dims,
        'final_val_acc': checkpoint_callback.best_model_score.item(),
        'test_acc': test_results[0]['test_acc'],
        'test_loss': test_results[0]['test_loss'],
        'test_predictions': test_preds,
        'test_targets': test_targets,
        'model_path': checkpoint_callback.best_model_path,
        'explained_variance': data_module.data_dict['explained_variance_ratio'].sum(),
        'data_dict': data_module.data_dict  # Store for later use
    }
    
    if verbose:
        print(f"✅ Training completed!")
        print(f"   Best validation accuracy: {results['final_val_acc']:.4f}")
        print(f"   Test accuracy: {results['test_acc']:.4f}")
        print(f"   Explained variance: {results['explained_variance']:.3f}")
        print(f"   Model saved to: {results['model_path']}")
    
    return model, results


# ============================================================================
# Helper Functions for Saving and Loading Results
# ============================================================================

def save_results(results: dict, file_path: str, include_data_dict: bool = False, verbose: bool = False) -> None:
    """
    Save training results to an npz file.
    
    Args:
        results: Dictionary containing training results.
        file_path: Path to save results (should end with .npz).
        include_data_dict: Whether to include the large data_dict in saved results.
        verbose: Whether to print confirmation message.
    """
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    
    # Create a copy to avoid modifying original
    results_to_save = results.copy()
    
    # Optionally remove data_dict if it's too large
    if not include_data_dict and 'data_dict' in results_to_save:
        del results_to_save['data_dict']
    
    # np.savez handles numpy arrays and lists automatically, but convert tuples to lists
    results_to_save_flat = {}
    for key, value in results_to_save.items():
        if isinstance(value, tuple):
            results_to_save_flat[key] = np.array(value)
        else:
            results_to_save_flat[key] = value
    
    np.savez(file_path, **results_to_save_flat)
    
    if verbose:
        print(f"✅ Results saved to {file_path}")


def load_results(file_path: str, verbose: bool = False) -> dict:
    """
    Load training results from an npz file, using utils.load_npz_dict.
    
    Args:
        file_path: Path to the saved results file.
        verbose: Whether to print confirmation message.
    
    Returns:
        dict: Dictionary containing training results with all keys restored.
    """
    results = utils.load_npz_dict(file_path, convert_scalars=True, verbose=verbose)
    
    if verbose:
        print(f"✅ Results loaded from {file_path}")
    
    return results


def save_results_summary(results: dict, file_path: str, verbose: bool = False) -> None:
    """
    Save a human-readable summary of results to a JSON file.
    
    Args:
        results: Dictionary containing training results.
        file_path: Path to save summary (should end with .json).
        verbose: Whether to print confirmation message.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    summary = {
        'n_components': results['n_components'],
        'digit_pair': results['digit_pair'],
        'hidden_dims': results['hidden_dims'],
        'final_val_acc': float(results['final_val_acc']),
        'test_acc': float(results['test_acc']),
        'test_loss': float(results['test_loss']),
        'explained_variance': float(results['explained_variance']),
        'model_path': results['model_path'],
    }
    
    with open(file_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    if verbose:
        print(f"✅ Results summary saved to {file_path}")


def load_results_summary(file_path: str, verbose: bool = False) -> dict:
    """
    Load a results summary from a JSON file.
    
    Args:
        file_path: Path to the saved summary file.
        verbose: Whether to print confirmation message.
    
    Returns:
        dict: Dictionary containing results summary.
    """
    with open(file_path, 'r') as f:
        summary = json.load(f)
    
    if verbose:
        print(f"✅ Results summary loaded from {file_path}")
    
    return summary


def save_model_and_results(model: MNISTDigitsClassifier, 
                          results: dict,
                          model_dir: str,
                          include_data_dict: bool = True,
                          verbose: bool = True) -> dict:
    """
    Save the model weights, results .npz, and JSON summary to model_dir.

    Args:
        model: The trained model.
        results: The results dictionary.
        model_dir: Directory to save all files.
        include_data_dict: Whether to include the large data_dict.
        verbose: Whether to print confirmation messages.
    
    Returns:
        dict: Paths to saved files.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    n_comp = results['n_components']
    y0, y1 = results['digit_pair']
    
    model_path = os.path.join(model_dir, f"nn_model_n{n_comp}_{y0}_{y1}.pt")
    results_path = os.path.join(model_dir, f"nn_results_n{n_comp}_{y0}_{y1}.npz")
    summary_path = os.path.join(model_dir, f"nn_results_summary_n{n_comp}_{y0}_{y1}.json")
    
    model.save_model(model_path, verbose=verbose)
    save_results(results, results_path, include_data_dict=include_data_dict, verbose=verbose)
    save_results_summary(results, summary_path, verbose=verbose)
    
    paths = {
        'model': model_path,
        'results': results_path,
        'summary': summary_path
    }
    
    if verbose:
        print(f"\n✅ All files saved to {model_dir}")
        for key, path in paths.items():
            print(f"   {key}: {path}")
    
    return paths


def load_model_and_results(model_dir: str,
                          n_components: int,
                          digit_pair: tuple,
                          hidden_dims: list = None,
                          verbose: bool = True) -> Tuple[MNISTDigitsClassifier, dict]:
    """
    Load the model weights and results .npz from model_dir.

    Args:
        model_dir: Directory containing saved files.
        n_components: Number of PCA components (for model instantiation).
        digit_pair: Digit pair (for filename construction).
        hidden_dims: Hidden layer dimensions (must match saved model).
        verbose: Whether to print confirmation messages.
    
    Returns:
        Tuple of (loaded_model, results_dict)
    """
    if hidden_dims is None:
        hidden_dims = [64, 32]
    
    y0, y1 = digit_pair
    
    model_path = os.path.join(model_dir, f"nn_model_n{n_components}_{y0}_{y1}.pt")
    results_path = os.path.join(model_dir, f"nn_results_n{n_components}_{y0}_{y1}.npz")
    
    model = MNISTDigitsClassifier.load_model(model_path, input_dim=n_components, hidden_dims=hidden_dims, verbose=verbose)
    results = load_results(results_path, verbose=verbose)
    
    if verbose:
        print(f"\n✅ Model and results loaded from {model_dir}")
        print(f"   Validation accuracy: {results['final_val_acc']:.4f}")
        print(f"   Test accuracy: {results['test_acc']:.4f}")
    
    return model, results
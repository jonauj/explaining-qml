import torch
from typing import List

from zennit.composites import LayerMapComposite
from zennit.rules import Epsilon, Pass
from zennit.types import Activation, Linear as AnyLinear
from captum.attr import ShapleyValueSampling, KernelShap

from neural_network_mnist_train import MNISTDigitsClassifier


class XAIAnalyzer:
    """
    PyTorch model attribution wrapper providing gradient-x-input, integrated
    gradients, LRP, KernelSHAP, and Shapley sampling via Zennit and Captum.
    """
    
    def __init__(self, model: MNISTDigitsClassifier, data_dict: dict):
        self.model = model
        self.data_dict = data_dict
        self.model.eval()
        
        # Store preprocessing objects for inverse transformation
        self.pca = data_dict['pca']
        self.pca_scaler = data_dict['pca_scaler']
        
        print(f"✅ XAI Analyzer initialized for model with {model.input_dim} input features")
    
    def compute_gradient_x_input(self, inputs: torch.Tensor, target_class: int = None):
        """Compute gradient x input."""
        inputs.requires_grad_(True)
        
        outputs = self.model(inputs)
        if target_class is None:
            target_class = outputs.argmax(dim=1)
        
        # Get gradients w.r.t. inputs for the target class
        gradients = torch.autograd.grad(
            outputs=outputs[range(len(outputs)), target_class].sum(),
            inputs=inputs,
            create_graph=False,
            retain_graph=False
        )[0]
        
        return (gradients * inputs).detach()
    
    def compute_integrated_gradients(self, inputs: torch.Tensor, target_class: int = None, 
                                   steps: int = 50, baseline: torch.Tensor = None):
        """Compute integrated gradients."""
        if baseline is None:
            baseline = torch.zeros_like(inputs)
        
        if target_class is None:
            outputs = self.model(inputs)
            target_class = outputs.argmax(dim=1)
        
        # Generate interpolated inputs
        alphas = torch.linspace(0, 1, steps).view(-1, 1, 1)
        interpolated = baseline + alphas * (inputs - baseline)
        
        gradients = []
        for i in range(steps):
            interp_input = interpolated[i].requires_grad_(True)
            output = self.model(interp_input)
            
            grad = torch.autograd.grad(
                outputs=output[range(len(output)), target_class].sum(),
                inputs=interp_input,
                create_graph=False,
                retain_graph=False
            )[0]
            gradients.append(grad)
        
        # Average gradients and scale by input difference
        avg_gradients = torch.stack(gradients).mean(dim=0)
        integrated_grads = (inputs - baseline) * avg_gradients
        
        return integrated_grads.detach()
    
    def compute_lrp_attributions(self, inputs: torch.Tensor, target_class: int = None):
        """Compute LRP attributions using Zennit."""
        # Plain epsilon-LRP on every linear layer (activations pass relevance through)
        composite = LayerMapComposite(layer_map=[(Activation, Pass()), (AnyLinear, Epsilon())])
        
        if target_class is None:
            outputs = self.model(inputs)
            target_class = outputs.argmax(dim=1)
        
        with composite.context(self.model) as modified_model:
            inputs_grad = inputs.clone().detach().requires_grad_(True)
            outputs = modified_model(inputs_grad)
            
            # Create target tensor
            target_output = outputs[range(len(outputs)), target_class].sum()
            
            # Compute LRP attributions
            attributions = torch.autograd.grad(
                outputs=target_output,
                inputs=inputs_grad,
                create_graph=False,
                retain_graph=False
            )[0]
        
        return attributions.detach()
    
    def compute_shapley_values(self, inputs: torch.Tensor, target_class: int = None,
                             n_samples: int = 100):
        """Compute Shapley values using Captum's sampling approximation."""
        if target_class is None:
            outputs = self.model(inputs)
            target_class = outputs.argmax(dim=1).item()

        shapley = ShapleyValueSampling(self.model)
        attributions = shapley.attribute(inputs, target=target_class, n_samples=n_samples)
        return attributions.detach()


    def compute_kernel_shap_values(self,
        inputs: torch.Tensor,
        target_class: int = None,
        n_samples: int = 100,
        baselines: torch.Tensor = None,
        feature_mask: torch.Tensor = None,
        perturbations_per_eval: int = 1,
        ):
        """
        Compute Kernel SHAP attributions using Captum.
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        inputs = inputs.to(device)

        # Infer target class if needed
        with torch.no_grad():
            outputs = self.model(inputs)
            # Multi-class (B, C, ...) => choose class for each sample if target_class is None.
            # Captum's `attribute` accepts a single int target or a tensor of per-sample targets.
            if outputs.dim() >= 2 and outputs.shape[1] > 1:
                if target_class is None:
                    target = outputs.argmax(dim=1)  # shape (B,)
                else:
                    target = torch.full((inputs.shape[0],), int(target_class), device=device)
            else:
                # Single-output (binary/regression): target is ignored by Captum but keep a placeholder
                target = None

        # Prepare baselines
        if baselines is None:
            if inputs.shape[0] > 1:
                # Batch mean as baseline
                baselines = inputs.mean(dim=0, keepdim=True).to(device)
            else:
                baselines = torch.zeros_like(inputs, device=device)

        # Prepare feature_mask (optional). If provided, must be same shape as inputs
        # with integer IDs [0..num_features-1]. If None, Captum treats each element separately.
        if feature_mask is not None:
            feature_mask = feature_mask.to(device)

        explainer = KernelShap(self.model)

        # Run attribution
        # Notes:
        # - n_samples controls SHAP coalition sampling (tradeoff accuracy/speed).
        # - perturbations_per_eval can speed up by batching perturbed evaluations.
        attributions = explainer.attribute(
            inputs=inputs,
            baselines=baselines,
            target=target if target is not None else None,
            n_samples=int(n_samples),
            feature_mask=feature_mask,
            perturbations_per_eval=int(perturbations_per_eval),
        )

        return attributions.detach()
    
    
    def compute_all_attributions(self, inputs: torch.Tensor, target_class: int = None, 
                               methods: List[str] = None, verbose: bool = False):
        """Compute attributions using all available methods."""
        if methods is None:
            methods = ['gradient_x_input', 'integrated_gradients', 'lrp', 'kernel_shap', 'shapley']
        
        results = {}
        
        for method in methods:
            if verbose:
                print(f"Computing {method}...")
            
            try:
                if method == 'gradient_x_input':
                    results[method] = self.compute_gradient_x_input(inputs, target_class)
                elif method == 'integrated_gradients':
                    results[method] = self.compute_integrated_gradients(inputs, target_class)
                elif method == 'lrp':
                    results[method] = self.compute_lrp_attributions(inputs, target_class)
                elif method == 'shapley':
                    results[method] = self.compute_shapley_values(inputs, target_class)
                elif method == 'kernel_shap':
                    results[method] = self.compute_kernel_shap_values(inputs, target_class)
                else:
                    if verbose:
                        print(f"Unknown method: {method}")
                    continue
                
                if verbose:
                    print(f"✅ {method} completed")
                
            except Exception as e:
                import traceback
                print(f"❌ {method} failed: {e}")
                traceback.print_exc()
                results[method] = torch.zeros_like(inputs)
        
        return results
"""
Utility functions for ICRC Diffusion Fine-tuning
Contains helper functions for training, evaluation, and model management.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
import json
import wandb
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import hashlib
import pickle
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class EMAModel:
    """Exponential Moving Average model wrapper"""
    
    def __init__(
        self,
        parameters,
        decay: float = 0.9999,
        use_num_updates: bool = True,
        inv_gamma: float = 1.0,
        power: float = 2/3
    ):
        """
        Args:
            parameters: Model parameters to track
            decay: EMA decay rate
            use_num_updates: Whether to use number of updates for decay calculation
            inv_gamma: Inverse gamma parameter for decay calculation
            power: Power parameter for decay calculation
        """
        self.decay = decay
        self.use_num_updates = use_num_updates
        self.inv_gamma = inv_gamma
        self.power = power
        self.num_updates = 0
        
        # Store shadow parameters
        self.shadow_params = []
        for param in parameters:
            if param.requires_grad:
                self.shadow_params.append(param.clone().detach())
            else:
                self.shadow_params.append(None)
                
    def get_decay(self, num_updates: int) -> float:
        """Calculate decay rate based on number of updates"""
        if self.use_num_updates:
            value = (1 + num_updates) / (10 + num_updates)
            return 1 - (1 - self.decay) * value ** self.power
        else:
            return self.decay
            
    def step(self, parameters):
        """Update EMA parameters"""
        self.num_updates += 1
        decay = self.get_decay(self.num_updates)
        
        for param, shadow_param in zip(parameters, self.shadow_params):
            if param.requires_grad and shadow_param is not None:
                shadow_param.sub_((1 - decay) * (shadow_param - param))
                
    def copy_to(self, parameters):
        """Copy EMA parameters to model"""
        for param, shadow_param in zip(parameters, self.shadow_params):
            if param.requires_grad and shadow_param is not None:
                param.data.copy_(shadow_param.data)
                
    def store(self, parameters):
        """Store current model parameters"""
        self.stored_params = []
        for param in parameters:
            if param.requires_grad:
                self.stored_params.append(param.clone().detach())
            else:
                self.stored_params.append(None)
                
    def restore(self, parameters):
        """Restore stored parameters"""
        for param, stored_param in zip(parameters, self.stored_params):
            if param.requires_grad and stored_param is not None:
                param.data.copy_(stored_param.data)

def compute_snr(noise_scheduler, timesteps):
    """
    Computes SNR as per https://github.com/TiankaiHang/Min-SNR-Diffusion-Training/blob/521b624bd70c67cee4bdf49225915f5945a872e3/guided_diffusion/gaussian_diffusion.py#L847-L849
    """
    alphas_cumprod = noise_scheduler.alphas_cumprod
    sqrt_alphas_cumprod = alphas_cumprod**0.5
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod) ** 0.5
    
    # Expand the tensors to broadcast with the timesteps
    sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
    while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]
        
    sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
    while len(sqrt_one_minus_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[..., None]
        
    snr = (sqrt_alphas_cumprod / sqrt_one_minus_alphas_cumprod) ** 2
    return snr

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    loss: float,
    save_path: Union[str, Path],
    extra_data: Optional[Dict] = None
):
    """Save training checkpoint"""
    
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
        'timestamp': datetime.now().isoformat()
    }
    
    if extra_data:
        checkpoint.update(extra_data)
        
    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved at step {step} to {save_path}")

def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    checkpoint_path: Union[str, Path]
) -> Dict:
    """Load training checkpoint"""
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    logger.info(f"Checkpoint loaded from {checkpoint_path} at step {checkpoint['step']}")
    
    return {
        'step': checkpoint['step'],
        'loss': checkpoint['loss'],
        'timestamp': checkpoint.get('timestamp', 'unknown')
    }

def create_image_grid(images: List[Image.Image], rows: int, cols: int, img_size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """Create a grid of images"""
    
    # Resize images if needed
    resized_images = []
    for img in images:
        if img.size != img_size:
            img = img.resize(img_size, Image.Resampling.LANCZOS)
        resized_images.append(img)
    
    # Create grid
    grid_width = cols * img_size[0]
    grid_height = rows * img_size[1]
    grid = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    
    for i, img in enumerate(resized_images[:rows * cols]):
        row = i // cols
        col = i % cols
        x = col * img_size[0]
        y = row * img_size[1]
        grid.paste(img, (x, y))
        
    return grid

def add_text_to_image(image: Image.Image, text: str, position: str = "bottom") -> Image.Image:
    """Add text caption to an image"""
    
    # Create a copy of the image
    img_with_text = image.copy()
    draw = ImageDraw.Draw(img_with_text)
    
    # Try to use a better font
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except:
            font = ImageFont.load_default()
    
    # Get text size
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Calculate position
    img_width, img_height = img_with_text.size
    if position == "bottom":
        x = (img_width - text_width) // 2
        y = img_height - text_height - 10
    elif position == "top":
        x = (img_width - text_width) // 2
        y = 10
    else:
        x = 10
        y = 10
    
    # Add background rectangle
    padding = 5
    draw.rectangle(
        [x - padding, y - padding, x + text_width + padding, y + text_height + padding],
        fill=(0, 0, 0, 128)
    )
    
    # Add text
    draw.text((x, y), text, fill=(255, 255, 255), font=font)
    
    return img_with_text

def log_validation_images(
    images: List[Image.Image],
    prompts: List[str],
    step: int,
    project_name: str,
    save_locally: bool = True,
    local_save_dir: str = "./validation_images"
):
    """Log validation images to wandb and optionally save locally"""
    
    # Create grid with captions
    captioned_images = []
    for img, prompt in zip(images, prompts):
        # Truncate long prompts
        truncated_prompt = prompt[:50] + "..." if len(prompt) > 50 else prompt
        captioned_img = add_text_to_image(img, truncated_prompt)
        captioned_images.append(captioned_img)
    
    # Create grid
    rows = 2
    cols = (len(captioned_images) + 1) // 2
    grid = create_image_grid(captioned_images, rows, cols)
    
    # Log to wandb
    if wandb.run is not None:
        wandb.log({
            "validation_images": wandb.Image(grid, caption=f"Step {step}"),
            "step": step
        })
    
    # Save locally
    if save_locally:
        save_dir = Path(local_save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save grid
        grid_path = save_dir / f"validation_grid_step_{step}.png"
        grid.save(grid_path)
        
        # Save individual images
        for i, (img, prompt) in enumerate(zip(images, prompts)):
            img_path = save_dir / f"validation_step_{step}_img_{i}.png"
            img.save(img_path)
            
            # Save prompt
            prompt_path = save_dir / f"validation_step_{step}_prompt_{i}.txt"
            with open(prompt_path, 'w') as f:
                f.write(prompt)

def calculate_model_size(model: nn.Module) -> Dict[str, Any]:
    """Calculate model size and parameter counts"""
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calculate model size in MB
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_size + buffer_size) / (1024 ** 2)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'frozen_parameters': total_params - trainable_params,
        'model_size_mb': model_size_mb,
        'model_size_gb': model_size_mb / 1024
    }

def plot_training_metrics(metrics_file: str, save_path: Optional[str] = None):
    """Plot training metrics from logged data"""
    
    # Load metrics
    with open(metrics_file, 'r') as f:
        metrics = [json.loads(line) for line in f]
    
    # Extract data
    steps = [m['step'] for m in metrics if 'step' in m]
    losses = [m['loss'] for m in metrics if 'loss' in m]
    learning_rates = [m['lr'] for m in metrics if 'lr' in m]
    
    # Create plots
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Loss plot
    axes[0].plot(steps, losses, label='Training Loss', color='blue', alpha=0.7)
    axes[0].set_xlabel('Training Steps')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss Over Time')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Learning rate plot
    axes[1].plot(steps, learning_rates, label='Learning Rate', color='red', alpha=0.7)
    axes[1].set_xlabel('Training Steps')
    axes[1].set_ylabel('Learning Rate')
    axes[1].set_title('Learning Rate Schedule')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def create_dataset_hash(dataset_path: str, config: Dict) -> str:
    """Create a hash for dataset and configuration for caching"""
    
    # Create a string representation of the configuration
    config_str = json.dumps(config, sort_keys=True)
    
    # Combine with dataset path
    combined_str = f"{dataset_path}_{config_str}"
    
    # Create hash
    return hashlib.md5(combined_str.encode()).hexdigest()

def cache_dataset_processing(cache_dir: str, dataset_hash: str, data: Any):
    """Cache processed dataset"""
    
    cache_path = Path(cache_dir) / f"dataset_{dataset_hash}.pkl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)
    
    logger.info(f"Dataset cached to {cache_path}")

def load_cached_dataset(cache_dir: str, dataset_hash: str) -> Optional[Any]:
    """Load cached dataset if it exists"""
    
    cache_path = Path(cache_dir) / f"dataset_{dataset_hash}.pkl"
    
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        logger.info(f"Loaded cached dataset from {cache_path}")
        return data
    
    return None

def setup_logging(log_file: Optional[str] = None, level: int = logging.INFO):
    """Setup logging configuration"""
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)
    
    # Setup file handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

def get_gpu_memory_usage() -> Dict[str, float]:
    """Get GPU memory usage statistics"""
    
    if not torch.cuda.is_available():
        return {}
    
    device_count = torch.cuda.device_count()
    memory_stats = {}
    
    for i in range(device_count):
        torch.cuda.set_device(i)
        allocated = torch.cuda.memory_allocated(i) / (1024 ** 3)  # GB
        reserved = torch.cuda.memory_reserved(i) / (1024 ** 3)   # GB
        total = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)  # GB
        
        memory_stats[f'gpu_{i}'] = {
            'allocated_gb': allocated,
            'reserved_gb': reserved,
            'total_gb': total,
            'utilization_%': (allocated / total) * 100
        }
    
    return memory_stats

def clear_gpu_memory():
    """Clear GPU memory cache"""
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("GPU memory cache cleared")

def set_random_seed(seed: int):
    """Set random seed for reproducibility"""
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed}")

def format_time(seconds: float) -> str:
    """Format time in seconds to human readable format"""
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"

def estimate_training_time(
    total_steps: int,
    steps_completed: int,
    elapsed_time: float
) -> str:
    """Estimate remaining training time"""
    
    if steps_completed == 0:
        return "Unknown"
    
    avg_time_per_step = elapsed_time / steps_completed
    remaining_steps = total_steps - steps_completed
    estimated_remaining = remaining_steps * avg_time_per_step
    
    return format_time(estimated_remaining)

class TrainingProgressTracker:
    """Track training progress and provide estimates"""
    
    def __init__(self, total_steps: int):
        self.total_steps = total_steps
        self.start_time = datetime.now()
        self.step_times = []
        self.losses = []
        
    def update(self, step: int, loss: float):
        """Update progress tracking"""
        
        current_time = datetime.now()
        self.step_times.append(current_time)
        self.losses.append(loss)
        
        # Keep only recent step times for better estimates
        if len(self.step_times) > 100:
            self.step_times = self.step_times[-100:]
            self.losses = self.losses[-100:]
    
    def get_progress_info(self, current_step: int) -> Dict[str, Any]:
        """Get current progress information"""
        
        current_time = datetime.now()
        elapsed_time = (current_time - self.start_time).total_seconds()
        
        progress_percentage = (current_step / self.total_steps) * 100
        
        info = {
            'current_step': current_step,
            'total_steps': self.total_steps,
            'progress_percentage': progress_percentage,
            'elapsed_time': format_time(elapsed_time),
            'estimated_remaining': estimate_training_time(
                self.total_steps, current_step, elapsed_time
            )
        }
        
        if self.losses:
            info['current_loss'] = self.losses[-1]
            info['avg_loss_last_10'] = np.mean(self.losses[-10:])
            
        return info

def main():
    """Test utility functions"""
    
    # Test EMA
    dummy_params = [torch.randn(10, 10, requires_grad=True)]
    ema = EMAModel(dummy_params)
    
    # Simulate training steps
    for step in range(10):
        # Simulate parameter updates
        dummy_params[0].data += torch.randn_like(dummy_params[0]) * 0.01
        ema.step(dummy_params)
        
    print("EMA test completed")
    
    # Test progress tracker
    tracker = TrainingProgressTracker(1000)
    for step in range(10):
        tracker.update(step, np.random.random())
        
    progress = tracker.get_progress_info(10)
    print(f"Progress info: {progress}")
    
    # Test model size calculation
    model = torch.nn.Linear(100, 10)
    size_info = calculate_model_size(model)
    print(f"Model size info: {size_info}")

if __name__ == "__main__":
    main()

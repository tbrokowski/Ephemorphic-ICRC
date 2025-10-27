"""
Training Configuration Classes for ICRC Diffusion Fine-tuning
Contains configuration classes for different model training scenarios.
"""

import yaml
from dataclasses import dataclass, field
from typing import Optional, List, Union, Dict, Any
from pathlib import Path
import torch

@dataclass
class BaseTrainingConfig:
    """Base configuration class with common training parameters"""
    
    # Model and data
    pretrained_model_name_or_path: str = "runwayml/stable-diffusion-v1-5"
    resolution: int = 512
    train_batch_size: int = 4
    val_batch_size: int = 4
    
    # Training parameters
    num_train_epochs: int = 10
    learning_rate: float = 5e-6
    gradient_accumulation_steps: int = 1
    max_grad_norm: Optional[float] = 1.0
    
    # Optimizer settings
    use_8bit_adam: bool = False
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_weight_decay: float = 1e-2
    adam_epsilon: float = 1e-8
    
    # Learning rate scheduler
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 500
    
    # Logging and saving
    output_dir: str = "./outputs"
    logging_dir: Optional[str] = None
    logging_steps: int = 50
    save_steps: int = 1000
    validation_steps: int = 500
    
    # Hardware and performance
    mixed_precision: str = "fp16"  # "no", "fp16", "bf16"
    dataloader_num_workers: int = 4
    
    # Tracking
    logger: str = "wandb"  # "wandb", "tensorboard", None
    tracker_project_name: str = "icrc-diffusion-finetuning"
    
    # EMA settings
    use_ema: bool = True
    ema_decay: float = 0.9999
    ema_inv_gamma: float = 1.0
    ema_power: float = 0.75
    
    # SNR gamma for loss weighting
    snr_gamma: Optional[float] = 5.0
    
    # Validation
    validation_prompts: List[str] = field(default_factory=lambda: [
        "A medical scene in a hospital",
        "Healthcare workers in action",
        "Medical equipment and devices",
        "A patient consultation room"
    ])
    validation_image_log_steps: int = 1000
    
    def __post_init__(self):
        """Post-initialization setup"""
        if self.logging_dir is None:
            self.logging_dir = Path(self.output_dir) / "logs"
            
        # Ensure output directories exist
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.logging_dir).mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, output_path: Union[str, Path]):
        """Save configuration to YAML file"""
        with open(output_path, 'w') as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)
    
    def update(self, **kwargs):
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration parameter: {key}")

@dataclass
class StableDiffusionConfig(BaseTrainingConfig):
    """Configuration for Stable Diffusion fine-tuning"""
    
    # Stable Diffusion specific parameters
    pretrained_model_name_or_path: str = "runwayml/stable-diffusion-v1-5"
    
    # Training specifics
    train_text_encoder: bool = False
    text_encoder_lr: Optional[float] = None
    
    # Loss and conditioning
    noise_offset: float = 0.0
    input_perturbation: float = 0.0
    
    # Safety and filtering
    enable_nsfw_filter: bool = True
    
    # Memory optimization
    enable_xformers_memory_efficient_attention: bool = True
    gradient_checkpointing: bool = True
    
    # Validation settings
    validation_num_inference_steps: int = 25
    validation_guidance_scale: float = 7.5
    
    # Model specific validation prompts
    validation_prompts: List[str] = field(default_factory=lambda: [
        "A detailed medical illustration showing anatomy",
        "A modern hospital room with medical equipment",
        "Healthcare professionals in surgical scrubs",
        "A medical consultation between doctor and patient",
        "Advanced medical technology and devices",
        "A clean and organized medical laboratory"
    ])

@dataclass
class MitsuaConfig(BaseTrainingConfig):
    """Configuration for Mitsua diffusion model fine-tuning"""
    
    # Mitsua specific parameters
    pretrained_model_name_or_path: str = "Mitsua/mitsua-diffusion-one"
    
    # Training specifics
    train_text_encoder: bool = True  # Mitsua often benefits from text encoder training
    text_encoder_lr: float = 1e-6  # Usually lower than UNet LR
    
    # Mitsua-specific conditioning
    use_style_conditioning: bool = True
    style_consistency_weight: float = 0.1
    
    # Enhanced training parameters for Mitsua
    learning_rate: float = 1e-5  # Often need higher LR for Mitsua
    gradient_accumulation_steps: int = 2
    
    # Validation settings tuned for Mitsua
    validation_num_inference_steps: int = 30
    validation_guidance_scale: float = 6.0
    validation_eta: float = 0.0
    
    # Mitsua tends to work better with these EMA settings
    ema_decay: float = 0.995
    
    # Model specific validation prompts for artistic style
    validation_prompts: List[str] = field(default_factory=lambda: [
        "A beautiful medical illustration in artistic style",
        "An aesthetic view of a modern medical facility",
        "Artistic rendering of healthcare workers",
        "A stylized medical consultation scene",
        "Beautiful medical equipment design",
        "Artistic interpretation of medical procedures"
    ])

@dataclass
class DataConfig:
    """Configuration for data processing and loading"""
    
    # Dataset parameters
    dataset_name: str = "tbrokowski/icrc-images"
    dataset_config_name: Optional[str] = None
    cache_dir: Optional[str] = "./cache"
    
    # Image processing
    image_column: str = "image"
    caption_column: str = "caption"
    resolution: int = 512
    center_crop: bool = True
    random_flip: bool = True
    
    # Data filtering and quality
    min_caption_length: int = 5
    max_caption_length: int = 200
    image_quality_threshold: float = 0.1
    aspect_ratio_threshold: float = 3.0
    
    # Data splits
    train_split: str = "train"
    validation_split: Optional[str] = None
    validation_split_percentage: float = 0.1
    
    # Data loading
    dataloader_num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    
    # Augmentation settings
    enable_augmentation: bool = True
    color_jitter_strength: float = 0.1
    gaussian_noise_prob: float = 0.1
    motion_blur_prob: float = 0.05
    
    # Caption generation settings
    caption_model: str = "swiss-ai/Apertus-8B-Instruct-2509"
    generate_captions: bool = True
    caption_prompt_template: str = "Describe this image in detail, focusing on the medical or healthcare aspects:"
    max_caption_generation_length: int = 150
    
    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

@dataclass
class RCPConfig:
    """Configuration for RCP cluster deployment"""
    
    # RCP specific settings
    job_name: str = "icrc-diffusion-training"
    image: str = "registry.rcp.epfl.ch/multimeditron/basic:latest"
    
    # Resource allocation
    gpu_count: int = 1
    gpu_type: str = "h100"  # "h100", "a100", "v100"
    cpu_count: int = 8
    memory: str = "32Gi"
    
    # Storage
    pvc_name: str = "light-scratch"
    mount_path: str = "/mloscratch"
    
    # Environment variables
    nas_home: str = "/mloscratch/users/$GASPAR"
    hf_api_key_file: str = "/mloscratch/users/$GASPAR/keys/hf_key.txt"
    wandb_api_key_file: str = "/mloscratch/users/$GASPAR/keys/wandb_key.txt"
    gitconfig_path: str = "/mloscratch/users/$GASPAR/.gitconfig"
    git_credentials_path: str = "/mloscratch/users/$GASPAR/.git-credentials"
    vscode_config_path: str = "/mloscratch/users/$GASPAR/.vscode-server"
    
    # Job settings
    backoff_limit: int = 0
    run_as_gid: int = 84257
    node_pool: str = "h100"
    large_shm: bool = True
    
    # Timeout and restart policy
    active_deadline_seconds: Optional[int] = None  # No timeout
    restart_policy: str = "Never"

@dataclass
class InferenceConfig:
    """Configuration for inference and evaluation"""
    
    # Model settings
    model_path: str = "./outputs/final_model"
    device: str = "auto"  # "auto", "cuda", "cpu"
    torch_dtype: str = "float16"  # "float16", "float32"
    
    # Generation parameters
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512
    num_images_per_prompt: int = 1
    eta: float = 0.0
    
    # Batch processing
    batch_size: int = 4
    enable_attention_slicing: bool = True
    enable_sequential_cpu_offload: bool = False
    
    # Safety
    enable_safety_checker: bool = False
    
    # Output settings
    output_format: str = "png"  # "png", "jpg"
    output_quality: int = 95  # For JPEG
    
    # Evaluation prompts
    evaluation_prompts: List[str] = field(default_factory=lambda: [
        "A medical professional examining a patient",
        "Modern medical equipment in a hospital room",
        "A surgical procedure in an operating room",
        "Healthcare workers collaborating in a clinic",
        "Medical research being conducted in a laboratory",
        "A patient consultation with a doctor",
        "Emergency medical response team in action",
        "Medical imaging and diagnostic equipment"
    ])

def create_config_from_template(config_type: str, **overrides) -> Union[StableDiffusionConfig, MitsuaConfig, DataConfig]:
    """Create configuration from template with overrides"""
    
    config_classes = {
        "stable_diffusion": StableDiffusionConfig,
        "mitsua": MitsuaConfig,
        "data": DataConfig,
        "rcp": RCPConfig,
        "inference": InferenceConfig
    }
    
    if config_type not in config_classes:
        raise ValueError(f"Unknown config type: {config_type}. Available: {list(config_classes.keys())}")
    
    config_class = config_classes[config_type]
    config = config_class()
    
    # Apply overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            print(f"Warning: Unknown parameter '{key}' for {config_type} config")
    
    return config

def save_all_configs(output_dir: str):
    """Save all default configurations to files"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create training configs directory
    training_configs_dir = output_path / "training_configs"
    training_configs_dir.mkdir(exist_ok=True)
    
    # Save all configurations
    configs = {
        "stable_diffusion_config.yaml": StableDiffusionConfig(),
        "mitsua_config.yaml": MitsuaConfig(),
        "data_config.yaml": DataConfig(),
        "rcp_config.yaml": RCPConfig(),
        "inference_config.yaml": InferenceConfig()
    }
    
    for filename, config in configs.items():
        if "training" in filename.lower() or filename.startswith(("stable", "mitsua")):
            save_path = training_configs_dir / filename
        else:
            save_path = output_path / filename
            
        config.to_yaml(save_path)
        print(f"Saved {filename} to {save_path}")

def main():
    """Example usage and testing"""
    
    # Create configurations
    sd_config = StableDiffusionConfig()
    mitsua_config = MitsuaConfig()
    data_config = DataConfig()
    
    # Save configurations
    save_all_configs("./config")
    
    # Test loading
    loaded_config = StableDiffusionConfig.from_yaml("./config/training_configs/stable_diffusion_config.yaml")
    print(f"Loaded config with learning rate: {loaded_config.learning_rate}")
    
    # Test config creation with overrides
    custom_config = create_config_from_template(
        "stable_diffusion",
        learning_rate=1e-5,
        num_train_epochs=20,
        validation_prompts=["Custom prompt 1", "Custom prompt 2"]
    )
    print(f"Custom config learning rate: {custom_config.learning_rate}")

if __name__ == "__main__":
    main()

"""
Mitsua Diffusion Model Fine-tuning Trainer
Specialized trainer for Mitsua diffusion models
"""

import os
import json
import math
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import wandb

from transformers import (
    CLIPTextModel, 
    CLIPTokenizer,
    get_scheduler
)

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler
)

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed

from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb

# Local imports
from dataset_loader import DiffusionDataset, DataProcessor

logger = get_logger(__name__)

class MitsuaTrainer:
    """
    Specialized trainer for Mitsua diffusion models
    """
    
    def __init__(
        self,
        model_name: str = "Mitsua/mitsua-diffusion-one",
        output_dir: str = "./models/mitsua_finetuned",
        cache_dir: str = "./models/cache",
        use_lora: bool = True,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        resolution: int = 512,  # Mitsua models typically use 512
        batch_size: int = 2,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 5e-6,  # Lower LR for Mitsua
        num_epochs: int = 50,
        mixed_precision: str = "fp16",
        gradient_checkpointing: bool = True,
        max_grad_norm: float = 1.0,
        save_steps: int = 250,
        logging_steps: int = 10,
        validation_steps: int = 50,
        seed: int = 42,
        enable_cpu_offload: bool = False
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.cache_dir = cache_dir
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        
        # Training parameters - optimized for Mitsua
        self.resolution = resolution
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.mixed_precision = mixed_precision
        self.gradient_checkpointing = gradient_checkpointing
        self.max_grad_norm = max_grad_norm
        self.enable_cpu_offload = enable_cpu_offload
        
        # Logging and saving
        self.save_steps = save_steps
        self.logging_steps = logging_steps
        self.validation_steps = validation_steps
        self.seed = seed
        
        # Model components
        self.tokenizer = None
        self.text_encoder = None
        self.vae = None
        self.unet = None
        self.noise_scheduler = None
        
        # Training components
        self.accelerator = None
        self.optimizer = None
        self.lr_scheduler = None
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Mitsua-specific configurations
        self.mitsua_config = {
            "guidance_scale": 7.5,
            "num_inference_steps": 20,
            "eta": 0.0,
            "clip_skip": 1
        }
    
    def setup_accelerator(self):
        """Setup accelerator for distributed training"""
        logging_dir = os.path.join(self.output_dir, "logs")
        
        accelerator_project_config = ProjectConfiguration(
            project_dir=self.output_dir,
            logging_dir=logging_dir
        )
        
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            log_with="wandb",
            project_config=accelerator_project_config,
        )
        
        # Set seed for reproducibility
        set_seed(self.seed)
        
        logger.info(f"Accelerator device: {self.accelerator.device}")
        logger.info(f"Number of processes: {self.accelerator.num_processes}")
        logger.info(f"Mixed precision: {self.accelerator.mixed_precision}")
    
    def load_models(self):
        """Load Mitsua model components"""
        logger.info(f"Loading Mitsua models from {self.model_name}")
        
        try:
            # Load the full pipeline first to get all components
            pipeline = StableDiffusionPipeline.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                torch_dtype=torch.float16 if self.mixed_precision == "fp16" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            # Extract components
            self.tokenizer = pipeline.tokenizer
            self.text_encoder = pipeline.text_encoder
            self.vae = pipeline.vae
            self.unet = pipeline.unet
            self.noise_scheduler = pipeline.scheduler
            
            # Clean up pipeline
            del pipeline
            torch.cuda.empty_cache()
            
        except Exception as e:
            logger.error(f"Error loading Mitsua model: {e}")
            logger.info("Falling back to Stable Diffusion components...")
            
            # Fallback to standard SD components if Mitsua model fails
            base_model = "runwayml/stable-diffusion-v1-5"
            
            self.tokenizer = CLIPTokenizer.from_pretrained(
                base_model, subfolder="tokenizer", cache_dir=self.cache_dir
            )
            
            self.text_encoder = CLIPTextModel.from_pretrained(
                base_model, subfolder="text_encoder", cache_dir=self.cache_dir,
                torch_dtype=torch.float16 if self.mixed_precision == "fp16" else torch.float32
            )
            
            self.vae = AutoencoderKL.from_pretrained(
                base_model, subfolder="vae", cache_dir=self.cache_dir,
                torch_dtype=torch.float16 if self.mixed_precision == "fp16" else torch.float32
            )
            
            self.unet = UNet2DConditionModel.from_pretrained(
                base_model, subfolder="unet", cache_dir=self.cache_dir
            )
            
            self.noise_scheduler = DDPMScheduler.from_pretrained(
                base_model, subfolder="scheduler", cache_dir=self.cache_dir
            )
        
        # Apply optimizations
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        
        # Enable memory efficient attention
        if hasattr(self.unet, "enable_memory_efficient_attention"):
            self.unet.enable_memory_efficient_attention()
        
        # Enable gradient checkpointing if specified
        if self.gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
        
        # Enable CPU offload for memory efficiency
        if self.enable_cpu_offload:
            self.text_encoder.to("cpu")
            self.vae.to("cpu")
        
        logger.info("✅ Mitsua models loaded successfully")
        
        # Print model information
        unet_params = sum(p.numel() for p in self.unet.parameters())
        logger.info(f"UNet parameters: {unet_params:,}")
    
    def setup_lora_mitsua(self):
        """Setup LoRA specifically optimized for Mitsua models"""
        if not self.use_lora:
            return
        
        logger.info("Setting up LoRA for Mitsua fine-tuning...")
        
        # Mitsua-optimized LoRA configuration
        lora_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=[
                # Standard attention modules
                "to_k", "to_q", "to_v", "to_out.0",
                # Cross-attention modules
                "proj_in", "proj_out",
                # Feed-forward modules
                "ff.net.0.proj", "ff.net.2",
                # Additional modules for better fine-tuning
                "conv1", "conv2", "conv_shortcut"
            ],
            init_lora_weights="gaussian",
            bias="none"
        )
        
        # Apply LoRA to UNet
        self.unet = get_peft_model(self.unet, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.unet.parameters())
        
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable ratio: {100 * trainable_params / total_params:.2f}%")
    
    def setup_optimizer_mitsua(self, train_dataloader):
        """Setup optimizer specifically for Mitsua training"""
        # Get parameters to optimize
        if self.use_lora:
            params_to_optimize = [p for p in self.unet.parameters() if p.requires_grad]
        else:
            params_to_optimize = self.unet.parameters()
        
        # Use AdamW with Mitsua-optimized settings
        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            lr=self.learning_rate,
            betas=(0.9, 0.95),  # Slightly different betas for stability
            weight_decay=0.01,
            eps=1e-08
        )
        
        # Calculate total training steps
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / self.gradient_accumulation_steps
        )
        max_train_steps = self.num_epochs * num_update_steps_per_epoch
        
        # Use cosine annealing with warm restarts for Mitsua
        self.lr_scheduler = get_scheduler(
            "cosine_with_restarts",
            optimizer=self.optimizer,
            num_warmup_steps=100,  # Shorter warmup for Mitsua
            num_training_steps=max_train_steps,
            num_cycles=2  # Restart twice during training
        )
        
        logger.info(f"Total training steps: {max_train_steps}")
        logger.info(f"Learning rate: {self.learning_rate}")
    
    def mitsua_loss_function(
        self, 
        model_pred: torch.Tensor, 
        target: torch.Tensor, 
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """
        Mitsua-specific loss function with adaptive weighting
        """
        # Basic MSE loss
        mse_loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
        
        # Apply timestep-dependent weighting (give more weight to important timesteps)
        # Mitsua models benefit from focusing on middle timesteps
        timestep_weights = 1.0 + 0.5 * torch.sin(
            2 * math.pi * timesteps.float() / self.noise_scheduler.config.num_train_timesteps
        )
        timestep_weights = timestep_weights.view(-1, 1, 1, 1)
        
        # Apply weighting
        weighted_loss = mse_loss * timestep_weights
        
        return weighted_loss.mean()
    
    def training_step_mitsua(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Mitsua-specific training step"""
        # Move to device
        images = batch["image"].to(self.accelerator.device)
        
        # Encode images to latent space
        if self.enable_cpu_offload:
            self.vae.to(self.accelerator.device)
        
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        if self.enable_cpu_offload:
            self.vae.to("cpu")
        
        # Sample noise with Mitsua-specific scheduling
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        
        # Use Mitsua-optimized timestep sampling
        # Focus more on middle timesteps where the model learns best
        timesteps = torch.randint(
            100, self.noise_scheduler.config.num_train_timesteps - 100,
            (bsz,), device=latents.device
        ).long()
        
        # Add noise to latents
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        
        # Encode text prompts
        if self.enable_cpu_offload:
            self.text_encoder.to(self.accelerator.device)
        
        if isinstance(batch["caption"], list):
            # Batch of captions
            encoder_hidden_states = []
            for caption in batch["caption"]:
                text_emb = self.encode_prompt_mitsua(caption)
                encoder_hidden_states.append(text_emb)
            encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        else:
            # Single caption
            encoder_hidden_states = self.encode_prompt_mitsua(batch["caption"])
        
        if self.enable_cpu_offload:
            self.text_encoder.to("cpu")
        
        # Predict noise
        model_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False
        )[0]
        
        # Compute Mitsua-specific loss
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            target = noise  # Default to epsilon prediction
        
        loss = self.mitsua_loss_function(model_pred, target, timesteps)
        
        return loss
    
    def encode_prompt_mitsua(self, prompt: str) -> torch.Tensor:
        """Mitsua-specific prompt encoding with optimizations"""
        # Tokenize with Mitsua-specific settings
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            text_embeddings = self.text_encoder(
                text_inputs.input_ids.to(self.accelerator.device)
            )[0]
        
        return text_embeddings
    
    def generate_mitsua_samples(
        self, 
        prompts: List[str], 
        num_inference_steps: int = 20
    ) -> List[Image.Image]:
        """Generate sample images using Mitsua-specific settings"""
        # Create pipeline with current model state
        pipeline = StableDiffusionPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            unet=self.accelerator.unwrap_model(self.unet),
            scheduler=EulerDiscreteScheduler.from_config(self.noise_scheduler.config),
            safety_checker=None,
            requires_safety_checker=False
        )
        
        pipeline = pipeline.to(self.accelerator.device)
        pipeline.set_progress_bar_config(disable=True)
        
        # Enable memory efficient attention for inference
        if hasattr(pipeline.unet, "enable_memory_efficient_attention"):
            pipeline.unet.enable_memory_efficient_attention()
        
        images = []
        with torch.no_grad():
            for prompt in prompts:
                image = pipeline(
                    prompt=prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=self.mitsua_config["guidance_scale"],
                    eta=self.mitsua_config["eta"],
                    height=self.resolution,
                    width=self.resolution
                ).images[0]
                images.append(image)
        
        return images
    
    def train(
        self, 
        train_dataset: DiffusionDataset,
        val_dataset: Optional[DiffusionDataset] = None,
        resume_from_checkpoint: Optional[str] = None
    ):
        """Main training loop for Mitsua models"""
        # Setup accelerator
        self.setup_accelerator()
        
        # Initialize wandb
        if self.accelerator.is_main_process:
            wandb.init(
                project="mitsua-finetuning",
                name=f"mitsua-{os.path.basename(self.model_name)}-{self.resolution}",
                config={
                    "model_name": self.model_name,
                    "resolution": self.resolution,
                    "batch_size": self.batch_size,
                    "learning_rate": self.learning_rate,
                    "num_epochs": self.num_epochs,
                    "use_lora": self.use_lora,
                    "lora_rank": self.lora_rank,
                    "lora_alpha": self.lora_alpha,
                    "mitsua_config": self.mitsua_config
                }
            )
        
        # Load models
        self.load_models()
        
        # Setup LoRA
        self.setup_lora_mitsua()
        
        # Create data loaders
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,  # Reduced for Mitsua
            pin_memory=True
        )
        
        val_dataloader = None
        if val_dataset:
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=1,
                pin_memory=True
            )
        
        # Setup optimizer and scheduler
        self.setup_optimizer_mitsua(train_dataloader)
        
        # Prepare for distributed training
        self.unet, self.optimizer, train_dataloader, self.lr_scheduler = self.accelerator.prepare(
            self.unet, self.optimizer, train_dataloader, self.lr_scheduler
        )
        
        # Training loop
        global_step = 0
        
        logger.info("***** Running Mitsua training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num Epochs = {self.num_epochs}")
        logger.info(f"  Instantaneous batch size per device = {self.batch_size}")
        logger.info(f"  Gradient Accumulation steps = {self.gradient_accumulation_steps}")
        
        for epoch in range(self.num_epochs):
            self.unet.train()
            
            for step, batch in enumerate(train_dataloader):
                with self.accelerator.accumulate(self.unet):
                    # Forward pass
                    loss = self.training_step_mitsua(batch)
                    
                    # Backward pass
                    self.accelerator.backward(loss)
                    
                    # Gradient clipping
                    if self.max_grad_norm > 0:
                        self.accelerator.clip_grad_norm_(self.unet.parameters(), self.max_grad_norm)
                    
                    # Optimizer step
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                # Logging
                if global_step % self.logging_steps == 0:
                    logs = {
                        "train/loss": loss.detach().item(),
                        "train/lr": self.lr_scheduler.get_last_lr()[0],
                        "train/epoch": epoch
                    }
                    
                    if self.accelerator.is_main_process:
                        wandb.log(logs, step=global_step)
                    
                    logger.info(f"Step {global_step}: Loss = {loss.detach().item():.4f}")
                
                # Validation
                if val_dataloader and global_step % self.validation_steps == 0:
                    val_loss = self.validation_step_mitsua(val_dataloader, global_step)
                    logger.info(f"Validation loss: {val_loss:.4f}")
                
                # Save checkpoint
                if global_step % self.save_steps == 0:
                    self.save_mitsua_model(global_step)
                
                global_step += 1
        
        # Save final model
        self.save_mitsua_model(global_step)
        
        logger.info("Mitsua training completed!")
    
    def validation_step_mitsua(self, val_dataloader, step: int):
        """Mitsua-specific validation step"""
        logger.info(f"Running Mitsua validation at step {step}")
        
        self.unet.eval()
        
        # Calculate validation loss
        val_losses = []
        with torch.no_grad():
            for val_batch in val_dataloader:
                val_loss = self.training_step_mitsua(val_batch)
                val_losses.append(val_loss.item())
        
        avg_val_loss = np.mean(val_losses)
        
        # Generate sample images with Mitsua-specific prompts
        sample_prompts = [
            "A serene landscape with mountains and water",
            "A character in anime style with detailed clothing",
            "A futuristic cityscape at sunset"
        ]
        
        generated_images = self.generate_mitsua_samples(sample_prompts)
        
        # Log to wandb
        if self.accelerator.is_main_process:
            wandb.log({
                "validation/loss": avg_val_loss,
                "validation/samples": [wandb.Image(img, caption=prompt) 
                                     for img, prompt in zip(generated_images, sample_prompts)]
            }, step=step)
        
        self.unet.train()
        
        return avg_val_loss
    
    def save_mitsua_model(self, step: int):
        """Save Mitsua model checkpoint"""
        save_path = os.path.join(self.output_dir, f"mitsua-checkpoint-{step}")
        os.makedirs(save_path, exist_ok=True)
        
        if self.use_lora:
            # Save LoRA weights
            self.accelerator.unwrap_model(self.unet).save_pretrained(save_path)
            
            # Save Mitsua-specific config
            mitsua_config_path = os.path.join(save_path, "mitsua_config.json")
            with open(mitsua_config_path, 'w') as f:
                json.dump(self.mitsua_config, f, indent=2)
        else:
            # Save full pipeline
            pipeline = StableDiffusionPipeline(
                vae=self.vae,
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                unet=self.accelerator.unwrap_model(self.unet),
                scheduler=self.noise_scheduler,
                safety_checker=None,
                requires_safety_checker=False
            )
            pipeline.save_pretrained(save_path)
        
        logger.info(f"Mitsua model saved at {save_path}")

def main():
    """Main training function for Mitsua"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to processed dataset")
    parser.add_argument("--model_name", type=str, default="Mitsua/mitsua-diffusion-one")
    parser.add_argument("--output_dir", type=str, default="./models/mitsua_finetuned")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--enable_cpu_offload", action="store_true", default=False)
    
    args = parser.parse_args()
    
    # Load dataset
    data_processor = DataProcessor()
    
    # For now, create dummy data - replace with actual data loading
    from PIL import Image
    images = [Image.new("RGB", (args.resolution, args.resolution), color="blue") for _ in range(50)]
    captions = [f"Mitsua sample caption {i}" for i in range(50)]
    
    train_dataset, val_dataset = data_processor.create_training_dataset(
        images, captions, image_size=(args.resolution, args.resolution)
    )
    
    # Create trainer
    trainer = MitsuaTrainer(
        model_name=args.model_name,
        output_dir=args.output_dir,
        resolution=args.resolution,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        use_lora=args.use_lora,
        enable_cpu_offload=args.enable_cpu_offload
    )
    
    # Start training
    trainer.train(train_dataset, val_dataset)

if __name__ == "__main__":
    main()

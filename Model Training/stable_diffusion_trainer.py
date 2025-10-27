"""
Stable Diffusion Fine-tuning Trainer
Implements LoRA and full fine-tuning for Stable Diffusion models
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

from diffusers.optimization import get_scheduler as get_diffusers_scheduler
from diffusers.utils import check_min_version
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed

from peft import LoraConfig, get_peft_model, TaskType
import bitsandbytes as bnb

# Local imports
from dataset_loader import DiffusionDataset, DataProcessor

# Check diffusers version
check_min_version("0.21.0")

logger = get_logger(__name__)

class StableDiffusionTrainer:
    """
    Trainer for fine-tuning Stable Diffusion models
    """
    
    def __init__(
        self,
        model_name: str = "stabilityai/stable-diffusion-xl-base-1.0",
        output_dir: str = "./models/sd_finetuned",
        cache_dir: str = "./models/cache",
        use_lora: bool = True,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        resolution: int = 1024,
        batch_size: int = 1,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 1e-5,
        num_epochs: int = 100,
        mixed_precision: str = "fp16",
        gradient_checkpointing: bool = True,
        max_grad_norm: float = 1.0,
        save_steps: int = 500,
        logging_steps: int = 10,
        validation_steps: int = 100,
        seed: int = 42
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.cache_dir = cache_dir
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        
        # Training parameters
        self.resolution = resolution
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.mixed_precision = mixed_precision
        self.gradient_checkpointing = gradient_checkpointing
        self.max_grad_norm = max_grad_norm
        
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
        """Load all model components"""
        logger.info(f"Loading models from {self.model_name}")
        
        # Load tokenizer and text encoder
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.model_name,
            subfolder="tokenizer",
            cache_dir=self.cache_dir
        )
        
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.model_name,
            subfolder="text_encoder",
            cache_dir=self.cache_dir,
            torch_dtype=torch.float16 if self.mixed_precision == "fp16" else torch.float32
        )
        
        # Load VAE
        self.vae = AutoencoderKL.from_pretrained(
            self.model_name,
            subfolder="vae",
            cache_dir=self.cache_dir,
            torch_dtype=torch.float16 if self.mixed_precision == "fp16" else torch.float32
        )
        
        # Load UNet
        self.unet = UNet2DConditionModel.from_pretrained(
            self.model_name,
            subfolder="unet",
            cache_dir=self.cache_dir
        )
        
        # Load noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            self.model_name,
            subfolder="scheduler",
            cache_dir=self.cache_dir
        )
        
        # Freeze VAE and text encoder
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        
        # Enable gradient checkpointing if specified
        if self.gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
        
        logger.info("✅ Models loaded successfully")
    
    def setup_lora(self):
        """Setup LoRA for efficient fine-tuning"""
        if not self.use_lora:
            return
        
        logger.info("Setting up LoRA fine-tuning...")
        
        # Define LoRA configuration
        lora_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=[
                "to_k", "to_q", "to_v", "to_out.0",
                "proj_in", "proj_out",
                "ff.net.0.proj", "ff.net.2"
            ],
            init_lora_weights="gaussian"
        )
        
        # Apply LoRA to UNet
        self.unet = get_peft_model(self.unet, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.unet.parameters())
        
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable ratio: {100 * trainable_params / total_params:.2f}%")
    
    def setup_optimizer_and_scheduler(self, train_dataloader):
        """Setup optimizer and learning rate scheduler"""
        # Use AdamW optimizer
        if self.use_lora:
            # Only optimize LoRA parameters
            params_to_optimize = [p for p in self.unet.parameters() if p.requires_grad]
        else:
            # Optimize all UNet parameters
            params_to_optimize = self.unet.parameters()
        
        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            lr=self.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            eps=1e-08
        )
        
        # Calculate total training steps
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / self.gradient_accumulation_steps
        )
        max_train_steps = self.num_epochs * num_update_steps_per_epoch
        
        # Setup learning rate scheduler
        self.lr_scheduler = get_scheduler(
            "cosine",
            optimizer=self.optimizer,
            num_warmup_steps=500,
            num_training_steps=max_train_steps
        )
        
        logger.info(f"Total training steps: {max_train_steps}")
        logger.info(f"Learning rate: {self.learning_rate}")
    
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """Encode text prompt to embeddings"""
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
    
    def training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Single training step"""
        # Move to device
        images = batch["image"].to(self.accelerator.device)
        
        # Encode images to latent space
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        # Sample noise
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        
        # Sample random timesteps
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (bsz,), device=latents.device
        ).long()
        
        # Add noise to latents
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        
        # Encode text prompts
        if isinstance(batch["caption"], list):
            # Batch of captions
            encoder_hidden_states = []
            for caption in batch["caption"]:
                text_emb = self.encode_prompt(caption)
                encoder_hidden_states.append(text_emb)
            encoder_hidden_states = torch.cat(encoder_hidden_states, dim=0)
        else:
            # Single caption
            encoder_hidden_states = self.encode_prompt(batch["caption"])
        
        # Predict noise
        model_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False
        )[0]
        
        # Compute loss
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction type {self.noise_scheduler.config.prediction_type}")
        
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        
        return loss
    
    def validation_step(self, val_dataloader, step: int):
        """Run validation and generate sample images"""
        logger.info(f"Running validation at step {step}")
        
        self.unet.eval()
        
        # Calculate validation loss
        val_losses = []
        with torch.no_grad():
            for val_batch in val_dataloader:
                val_loss = self.training_step(val_batch)
                val_losses.append(val_loss.item())
        
        avg_val_loss = np.mean(val_losses)
        
        # Generate sample images
        sample_prompts = [
            "A beautiful landscape painting",
            "A modern building with glass windows",
            "A person walking in a park"
        ]
        
        generated_images = self.generate_images(sample_prompts)
        
        # Log to wandb
        if self.accelerator.is_main_process:
            wandb.log({
                "validation/loss": avg_val_loss,
                "validation/samples": [wandb.Image(img, caption=prompt) 
                                     for img, prompt in zip(generated_images, sample_prompts)]
            }, step=step)
        
        self.unet.train()
        
        return avg_val_loss
    
    def generate_images(self, prompts: List[str], num_inference_steps: int = 20) -> List[Image.Image]:
        """Generate images for validation"""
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
        
        images = []
        with torch.no_grad():
            for prompt in prompts:
                image = pipeline(
                    prompt=prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=7.5,
                    height=self.resolution,
                    width=self.resolution
                ).images[0]
                images.append(image)
        
        return images
    
    def save_model(self, step: int):
        """Save model checkpoint"""
        save_path = os.path.join(self.output_dir, f"checkpoint-{step}")
        os.makedirs(save_path, exist_ok=True)
        
        if self.use_lora:
            # Save LoRA weights
            self.accelerator.unwrap_model(self.unet).save_pretrained(save_path)
        else:
            # Save full model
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
        
        logger.info(f"Model saved at {save_path}")
    
    def train(
        self, 
        train_dataset: DiffusionDataset,
        val_dataset: Optional[DiffusionDataset] = None,
        resume_from_checkpoint: Optional[str] = None
    ):
        """Main training loop"""
        # Setup accelerator
        self.setup_accelerator()
        
        # Initialize wandb
        if self.accelerator.is_main_process:
            wandb.init(
                project="diffusion-finetuning",
                name=f"sd-{os.path.basename(self.model_name)}-{self.resolution}",
                config={
                    "model_name": self.model_name,
                    "resolution": self.resolution,
                    "batch_size": self.batch_size,
                    "learning_rate": self.learning_rate,
                    "num_epochs": self.num_epochs,
                    "use_lora": self.use_lora,
                    "lora_rank": self.lora_rank,
                    "lora_alpha": self.lora_alpha
                }
            )
        
        # Load models
        self.load_models()
        
        # Setup LoRA if enabled
        self.setup_lora()
        
        # Create data loaders
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        val_dataloader = None
        if val_dataset:
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True
            )
        
        # Setup optimizer and scheduler
        self.setup_optimizer_and_scheduler(train_dataloader)
        
        # Prepare for distributed training
        self.unet, self.optimizer, train_dataloader, self.lr_scheduler = self.accelerator.prepare(
            self.unet, self.optimizer, train_dataloader, self.lr_scheduler
        )
        
        # Training loop
        global_step = 0
        
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num Epochs = {self.num_epochs}")
        logger.info(f"  Instantaneous batch size per device = {self.batch_size}")
        logger.info(f"  Gradient Accumulation steps = {self.gradient_accumulation_steps}")
        
        for epoch in range(self.num_epochs):
            self.unet.train()
            
            for step, batch in enumerate(train_dataloader):
                with self.accelerator.accumulate(self.unet):
                    # Forward pass
                    loss = self.training_step(batch)
                    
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
                    val_loss = self.validation_step(val_dataloader, global_step)
                    logger.info(f"Validation loss: {val_loss:.4f}")
                
                # Save checkpoint
                if global_step % self.save_steps == 0:
                    self.save_model(global_step)
                
                global_step += 1
        
        # Save final model
        self.save_model(global_step)
        
        logger.info("Training completed!")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to processed dataset")
    parser.add_argument("--model_name", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--output_dir", type=str, default="./models/sd_finetuned")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--use_lora", action="store_true", default=True)
    
    args = parser.parse_args()
    
    # Load dataset
    data_processor = DataProcessor()
    
    # For now, create dummy data - replace with actual data loading
    from PIL import Image
    images = [Image.new("RGB", (args.resolution, args.resolution), color="red") for _ in range(100)]
    captions = [f"Sample caption {i}" for i in range(100)]
    
    train_dataset, val_dataset = data_processor.create_training_dataset(
        images, captions, image_size=(args.resolution, args.resolution)
    )
    
    # Create trainer
    trainer = StableDiffusionTrainer(
        model_name=args.model_name,
        output_dir=args.output_dir,
        resolution=args.resolution,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        use_lora=args.use_lora
    )
    
    # Start training
    trainer.train(train_dataset, val_dataset)

if __name__ == "__main__":
    main()

"""
Complete Diffusion Fine-tuning Pipeline
Orchestrates the entire process from data loading to model training
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time

import torch
import wandb
from huggingface_hub import login
from datasets import load_dataset

# Local imports
from dataset_loader import DataProcessor, ICRCImagesDataset
from caption_generator import ApertusCaptionGenerator, VisionCaptionGenerator
from stable_diffusion_trainer import StableDiffusionTrainer
from mitsua_trainer import MitsuaTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class DiffusionPipeline:
    """
    Complete pipeline for diffusion model fine-tuning
    """
    
    def __init__(
        self,
        config_file: Optional[str] = None,
        **kwargs
    ):
        # Load configuration
        self.config = self.load_config(config_file, **kwargs)
        
        # Setup directories
        self.setup_directories()
        
        # Initialize components
        self.data_processor = None
        self.caption_generator = None
        self.dataset = None
        self.captions = None
        self.images = None
        
        # Authentication
        self.setup_authentication()
        
        logger.info("🚀 Diffusion Fine-tuning Pipeline initialized")
        logger.info(f"Configuration: {json.dumps(self.config, indent=2)}")
    
    def load_config(self, config_file: Optional[str] = None, **kwargs) -> Dict:
        """Load configuration from file and command line arguments"""
        # Default configuration
        default_config = {
            # Data configuration
            "dataset_name": "tbrokowski/icrc-images",
            "cache_dir": "./data/cache",
            "output_dir": "./data/processed",
            
            # Caption generation
            "caption_model": "swiss-ai/Apertus-8B-Instruct-2509",
            "caption_type": "training",
            "use_existing_captions": False,
            "enhance_captions": True,
            
            # Model training
            "models_to_train": ["stable_diffusion", "mitsua"],
            "sd_model": "stabilityai/stable-diffusion-xl-base-1.0",
            "mitsua_model": "Mitsua/mitsua-diffusion-one",
            
            # Training parameters
            "resolution": 1024,
            "batch_size": 2,
            "gradient_accumulation_steps": 4,
            "num_epochs": 50,
            "learning_rate": 1e-5,
            "use_lora": True,
            "lora_rank": 16,
            "lora_alpha": 32,
            
            # Infrastructure
            "mixed_precision": "fp16",
            "gradient_checkpointing": True,
            "enable_cpu_offload": False,
            "num_workers": 4,
            
            # Logging and saving
            "save_steps": 500,
            "logging_steps": 10,
            "validation_steps": 100,
            "project_name": "diffusion-finetuning",
            
            # Environment
            "seed": 42,
            "hf_token_file": None,
            "wandb_token_file": None
        }
        
        # Load from config file if provided
        if config_file and os.path.exists(config_file):
            with open(config_file, 'r') as f:
                file_config = json.load(f)
            default_config.update(file_config)
        
        # Override with command line arguments
        default_config.update(kwargs)
        
        return default_config
    
    def setup_directories(self):
        """Create necessary directories"""
        directories = [
            self.config["cache_dir"],
            self.config["output_dir"],
            "./models/trained_models",
            "./models/checkpoints",
            "./logs",
            "./outputs"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        
        logger.info("📁 Directories created successfully")
    
    def setup_authentication(self):
        """Setup authentication for HuggingFace and Wandb"""
        # HuggingFace authentication
        hf_token = None
        if self.config.get("hf_token_file"):
            try:
                with open(self.config["hf_token_file"], 'r') as f:
                    hf_token = f.read().strip()
                login(token=hf_token)
                logger.info("✅ HuggingFace authentication successful")
            except Exception as e:
                logger.warning(f"HuggingFace authentication failed: {e}")
        
        # Wandb authentication
        if self.config.get("wandb_token_file"):
            try:
                with open(self.config["wandb_token_file"], 'r') as f:
                    wandb_token = f.read().strip()
                wandb.login(key=wandb_token)
                logger.info("✅ Wandb authentication successful")
            except Exception as e:
                logger.warning(f"Wandb authentication failed: {e}")
    
    def step_1_load_dataset(self) -> Tuple[List, List]:
        """Step 1: Load and explore the dataset"""
        logger.info("📊 Step 1: Loading dataset...")
        
        # Initialize data processor
        self.data_processor = DataProcessor(
            dataset_name=self.config["dataset_name"],
            cache_dir=self.config["cache_dir"],
            output_dir=self.config["output_dir"],
            hf_token=self.config.get("hf_token")
        )
        
        # Load and explore dataset
        dataset = self.data_processor.load_and_explore_dataset()
        
        # Prepare data for processing
        prepared_data = self.data_processor.prepare_for_caption_generation(dataset)
        
        # Extract images and existing captions
        images = [item["image"] for item in prepared_data]
        existing_captions = [item["existing_caption"] for item in prepared_data]
        
        logger.info(f"✅ Dataset loaded: {len(images)} images")
        logger.info(f"Existing captions: {sum(1 for c in existing_captions if c)}")
        
        self.images = images
        self.dataset = dataset
        
        return images, existing_captions
    
    def step_2_generate_captions(self, images: List, existing_captions: List) -> List[str]:
        """Step 2: Generate captions using Apertus model"""
        logger.info("🤖 Step 2: Generating captions...")
        
        # Check if we should use existing captions
        if self.config["use_existing_captions"] and any(existing_captions):
            logger.info("Using existing captions where available")
            captions = []
            
            for i, existing in enumerate(existing_captions):
                if existing and len(existing.strip()) > 10:
                    captions.append(existing.strip())
                else:
                    captions.append(f"Image {i}: Needs caption generation")
            
            # Only generate captions for missing ones
            missing_indices = [i for i, c in enumerate(captions) if "Needs caption generation" in c]
            
            if missing_indices:
                logger.info(f"Generating captions for {len(missing_indices)} missing captions")
                
                # Initialize caption generator
                self.caption_generator = ApertusCaptionGenerator(
                    model_name=self.config["caption_model"],
                    cache_dir=self.config["cache_dir"]
                )
                
                # Generate missing captions
                missing_images = [images[i] for i in missing_indices]
                generated_captions = self.caption_generator.process_dataset_batch(
                    missing_images,
                    prompt_type=self.config["caption_type"],
                    output_file=os.path.join(self.config["output_dir"], "generated_captions.json")
                )
                
                # Update captions list
                for idx, caption in zip(missing_indices, generated_captions):
                    captions[idx] = caption
            
        else:
            # Generate captions for all images
            logger.info("Generating captions for all images")
            
            # Initialize caption generator
            self.caption_generator = ApertusCaptionGenerator(
                model_name=self.config["caption_model"],
                cache_dir=self.config["cache_dir"]
            )
            
            # Generate captions
            captions = self.caption_generator.process_dataset_batch(
                images,
                prompt_type=self.config["caption_type"],
                output_file=os.path.join(self.config["output_dir"], "generated_captions.json")
            )
        
        # Enhance captions if requested
        if self.config["enhance_captions"]:
            logger.info("🎨 Enhancing captions...")
            captions = self.enhance_captions(captions)
        
        # Save processed dataset
        self.data_processor.save_processed_data(
            images, captions, "final_dataset.json"
        )
        
        logger.info(f"✅ Caption generation complete: {len(captions)} captions")
        
        self.captions = captions
        return captions
    
    def enhance_captions(self, captions: List[str]) -> List[str]:
        """Enhance captions with additional descriptive elements"""
        enhanced_captions = []
        
        for caption in captions:
            # Add training-specific enhancements
            enhanced = caption
            
            # Add style descriptors if not present
            style_keywords = ["style", "artistic", "painted", "drawn", "photography"]
            if not any(keyword in enhanced.lower() for keyword in style_keywords):
                enhanced += ", high quality digital art style"
            
            # Add composition keywords
            composition_keywords = ["composition", "framing", "perspective"]
            if not any(keyword in enhanced.lower() for keyword in composition_keywords):
                enhanced += ", well-composed"
            
            # Ensure proper capitalization and punctuation
            enhanced = enhanced.strip()
            if not enhanced.endswith('.'):
                enhanced += '.'
            
            enhanced_captions.append(enhanced)
        
        return enhanced_captions
    
    def step_3_prepare_training_data(self, images: List, captions: List) -> Tuple:
        """Step 3: Prepare training and validation datasets"""
        logger.info("📚 Step 3: Preparing training data...")
        
        # Create training datasets for different resolutions
        datasets = {}
        
        # Stable Diffusion dataset (high resolution)
        sd_resolution = self.config["resolution"]
        sd_train_dataset, sd_val_dataset = self.data_processor.create_training_dataset(
            images, captions, 
            image_size=(sd_resolution, sd_resolution),
            train_split=0.9
        )
        
        datasets["stable_diffusion"] = {
            "train": sd_train_dataset,
            "val": sd_val_dataset,
            "resolution": sd_resolution
        }
        
        # Mitsua dataset (typically 512x512)
        mitsua_resolution = 512
        mitsua_train_dataset, mitsua_val_dataset = self.data_processor.create_training_dataset(
            images, captions,
            image_size=(mitsua_resolution, mitsua_resolution),
            train_split=0.9
        )
        
        datasets["mitsua"] = {
            "train": mitsua_train_dataset,
            "val": mitsua_val_dataset,
            "resolution": mitsua_resolution
        }
        
        logger.info("✅ Training data prepared")
        logger.info(f"SD dataset: {len(sd_train_dataset)} train, {len(sd_val_dataset)} val")
        logger.info(f"Mitsua dataset: {len(mitsua_train_dataset)} train, {len(mitsua_val_dataset)} val")
        
        return datasets
    
    def step_4_train_models(self, datasets: Dict):
        """Step 4: Train the diffusion models"""
        logger.info("🏋️ Step 4: Training models...")
        
        models_to_train = self.config["models_to_train"]
        
        # Train Stable Diffusion model
        if "stable_diffusion" in models_to_train:
            logger.info("Training Stable Diffusion model...")
            
            sd_trainer = StableDiffusionTrainer(
                model_name=self.config["sd_model"],
                output_dir="./models/sd_finetuned",
                cache_dir=self.config["cache_dir"],
                use_lora=self.config["use_lora"],
                lora_rank=self.config["lora_rank"],
                lora_alpha=self.config["lora_alpha"],
                resolution=datasets["stable_diffusion"]["resolution"],
                batch_size=self.config["batch_size"],
                gradient_accumulation_steps=self.config["gradient_accumulation_steps"],
                learning_rate=self.config["learning_rate"],
                num_epochs=self.config["num_epochs"],
                mixed_precision=self.config["mixed_precision"],
                gradient_checkpointing=self.config["gradient_checkpointing"],
                save_steps=self.config["save_steps"],
                logging_steps=self.config["logging_steps"],
                validation_steps=self.config["validation_steps"],
                seed=self.config["seed"]
            )
            
            try:
                sd_trainer.train(
                    datasets["stable_diffusion"]["train"],
                    datasets["stable_diffusion"]["val"]
                )
                logger.info("✅ Stable Diffusion training completed")
            except Exception as e:
                logger.error(f"❌ Stable Diffusion training failed: {e}")
        
        # Train Mitsua model
        if "mitsua" in models_to_train:
            logger.info("Training Mitsua model...")
            
            mitsua_trainer = MitsuaTrainer(
                model_name=self.config["mitsua_model"],
                output_dir="./models/mitsua_finetuned",
                cache_dir=self.config["cache_dir"],
                use_lora=self.config["use_lora"],
                lora_rank=self.config["lora_rank"],
                lora_alpha=self.config["lora_alpha"],
                resolution=datasets["mitsua"]["resolution"],
                batch_size=self.config["batch_size"],
                gradient_accumulation_steps=self.config["gradient_accumulation_steps"],
                learning_rate=self.config["learning_rate"] * 0.5,  # Lower LR for Mitsua
                num_epochs=self.config["num_epochs"],
                mixed_precision=self.config["mixed_precision"],
                gradient_checkpointing=self.config["gradient_checkpointing"],
                enable_cpu_offload=self.config["enable_cpu_offload"],
                save_steps=self.config["save_steps"],
                logging_steps=self.config["logging_steps"],
                validation_steps=self.config["validation_steps"],
                seed=self.config["seed"]
            )
            
            try:
                mitsua_trainer.train(
                    datasets["mitsua"]["train"],
                    datasets["mitsua"]["val"]
                )
                logger.info("✅ Mitsua training completed")
            except Exception as e:
                logger.error(f"❌ Mitsua training failed: {e}")
    
    def step_5_setup_inference(self):
        """Step 5: Setup inference capabilities"""
        logger.info("🔮 Step 5: Setting up inference...")
        
        # Create inference configuration
        inference_config = {
            "models": {
                "stable_diffusion": {
                    "path": "./models/sd_finetuned",
                    "type": "stable_diffusion",
                    "resolution": self.config["resolution"]
                },
                "mitsua": {
                    "path": "./models/mitsua_finetuned", 
                    "type": "mitsua",
                    "resolution": 512
                }
            },
            "default_settings": {
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "num_images_per_prompt": 1
            }
        }
        
        # Save inference configuration
        config_path = "./models/inference_config.json"
        with open(config_path, 'w') as f:
            json.dump(inference_config, f, indent=2)
        
        logger.info(f"✅ Inference configuration saved to {config_path}")
    
    def run_complete_pipeline(self):
        """Run the complete pipeline"""
        start_time = time.time()
        
        try:
            logger.info("🚀 Starting complete diffusion fine-tuning pipeline...")
            
            # Step 1: Load dataset
            images, existing_captions = self.step_1_load_dataset()
            
            # Step 2: Generate captions
            captions = self.step_2_generate_captions(images, existing_captions)
            
            # Step 3: Prepare training data
            datasets = self.step_3_prepare_training_data(images, captions)
            
            # Step 4: Train models
            self.step_4_train_models(datasets)
            
            # Step 5: Setup inference
            self.step_5_setup_inference()
            
            # Pipeline completed
            total_time = time.time() - start_time
            logger.info(f"🎉 Pipeline completed successfully in {total_time/3600:.2f} hours!")
            
            # Create summary report
            self.create_summary_report(total_time)
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}")
            raise
    
    def create_summary_report(self, total_time: float):
        """Create a summary report of the pipeline run"""
        report = {
            "pipeline_completion_time": f"{total_time/3600:.2f} hours",
            "dataset_info": {
                "name": self.config["dataset_name"],
                "total_images": len(self.images) if self.images else 0,
                "total_captions": len(self.captions) if self.captions else 0
            },
            "models_trained": self.config["models_to_train"],
            "training_config": {
                "resolution": self.config["resolution"],
                "epochs": self.config["num_epochs"],
                "batch_size": self.config["batch_size"],
                "learning_rate": self.config["learning_rate"],
                "use_lora": self.config["use_lora"]
            },
            "output_locations": {
                "sd_model": "./models/sd_finetuned",
                "mitsua_model": "./models/mitsua_finetuned",
                "processed_data": self.config["output_dir"],
                "inference_config": "./models/inference_config.json"
            },
            "next_steps": [
                "Use the inference pipeline to generate images",
                "Fine-tune further with additional data",
                "Deploy models for production use"
            ]
        }
        
        # Save report
        report_path = "./outputs/pipeline_summary.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"📋 Summary report saved to {report_path}")
        
        # Print summary
        print("\n" + "="*50)
        print("🎉 PIPELINE COMPLETION SUMMARY")
        print("="*50)
        print(f"⏱️  Total time: {total_time/3600:.2f} hours")
        print(f"📊 Dataset: {report['dataset_info']['total_images']} images")
        print(f"🤖 Models trained: {', '.join(self.config['models_to_train'])}")
        print(f"💾 Models saved to: ./models/")
        print(f"📋 Full report: {report_path}")
        print("="*50)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Diffusion Fine-tuning Pipeline")
    
    # Configuration
    parser.add_argument("--config", type=str, help="Configuration file path")
    
    # Data arguments
    parser.add_argument("--dataset_name", type=str, default="tbrokowski/icrc-images")
    parser.add_argument("--cache_dir", type=str, default="./data/cache")
    parser.add_argument("--output_dir", type=str, default="./data/processed")
    
    # Model arguments
    parser.add_argument("--caption_model", type=str, default="swiss-ai/Apertus-8B-Instruct-2509")
    parser.add_argument("--sd_model", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--mitsua_model", type=str, default="Mitsua/mitsua-diffusion-one")
    parser.add_argument("--models_to_train", nargs="+", default=["stable_diffusion", "mitsua"])
    
    # Training arguments
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--use_lora", action="store_true", default=True)
    
    # Infrastructure arguments
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--enable_cpu_offload", action="store_true", default=False)
    
    # Environment arguments
    parser.add_argument("--hf_token_file", type=str, help="Path to HuggingFace token file")
    parser.add_argument("--wandb_token_file", type=str, help="Path to Wandb token file")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = DiffusionPipeline(
        config_file=args.config,
        **vars(args)
    )
    
    # Run pipeline
    pipeline.run_complete_pipeline()

if __name__ == "__main__":
    main()

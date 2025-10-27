"""
Dataset Loader for Diffusion Fine-tuning Pipeline
Handles loading and preprocessing of the icrc-images dataset
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from datasets import load_dataset, Dataset as HFDataset
from transformers import CLIPProcessor, CLIPModel
import numpy as np

class ICRCImagesDataset:
    """
    Handler for the tbrokowski/icrc-images dataset
    """
    
    def __init__(
        self, 
        dataset_name: str = "tbrokowski/icrc-images",
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None
    ):
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir or "./data/cache"
        self.hf_token = hf_token
        self.dataset = None
        self.metadata = {}
        
    def load_dataset(self, split: str = "train") -> HFDataset:
        """Load the dataset from Hugging Face"""
        try:
            print(f"Loading dataset: {self.dataset_name}")
            
            # Set up Hugging Face token if provided
            if self.hf_token:
                from huggingface_hub import login
                login(token=self.hf_token)
            
            # Load dataset
            self.dataset = load_dataset(
                self.dataset_name, 
                split=split,
                cache_dir=self.cache_dir
            )
            
            print(f"Dataset loaded successfully!")
            print(f"Number of images: {len(self.dataset)}")
            print(f"Features: {self.dataset.features}")
            
            return self.dataset
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            raise
    
    def explore_dataset(self) -> Dict:
        """Explore the dataset structure and content"""
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")
        
        exploration = {
            "total_samples": len(self.dataset),
            "features": list(self.dataset.features.keys()),
            "column_types": {col: str(self.dataset.features[col]) for col in self.dataset.features},
        }
        
        # Sample a few examples
        sample_size = min(5, len(self.dataset))
        samples = []
        
        for i in range(sample_size):
            sample = self.dataset[i]
            sample_info = {}
            
            for key, value in sample.items():
                if isinstance(value, Image.Image):
                    sample_info[key] = {
                        "type": "PIL.Image",
                        "size": value.size,
                        "mode": value.mode
                    }
                else:
                    sample_info[key] = {
                        "type": str(type(value)),
                        "value": str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                    }
            
            samples.append(sample_info)
        
        exploration["samples"] = samples
        
        # Check for existing captions/text
        if "text" in self.dataset.features:
            exploration["has_existing_captions"] = True
            caption_lengths = [len(str(item["text"])) for item in self.dataset]
            exploration["caption_stats"] = {
                "avg_length": np.mean(caption_lengths),
                "min_length": np.min(caption_lengths),
                "max_length": np.max(caption_lengths)
            }
        else:
            exploration["has_existing_captions"] = False
        
        return exploration
    
    def save_exploration_report(self, output_path: str = "./data/dataset_exploration.json"):
        """Save dataset exploration report"""
        exploration = self.explore_dataset()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(exploration, f, indent=2, default=str)
        
        print(f"Exploration report saved to: {output_path}")
        return exploration

class DiffusionDataset(Dataset):
    """
    PyTorch Dataset for diffusion model training
    """
    
    def __init__(
        self,
        images: List[Image.Image],
        captions: List[str],
        image_size: Tuple[int, int] = (512, 512),
        center_crop: bool = True
    ):
        self.images = images
        self.captions = captions
        self.image_size = image_size
        self.center_crop = center_crop
        
        assert len(images) == len(captions), "Number of images and captions must match"
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        caption = self.captions[idx]
        
        # Preprocess image
        image = self.preprocess_image(image)
        
        return {
            "image": image,
            "caption": caption,
            "input_ids": caption  # Will be tokenized by the trainer
        }
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for diffusion training"""
        # Convert to RGB if necessary
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Resize image
        if self.center_crop:
            # Center crop to square
            min_dim = min(image.size)
            left = (image.width - min_dim) // 2
            top = (image.height - min_dim) // 2
            right = left + min_dim
            bottom = top + min_dim
            image = image.crop((left, top, right, bottom))
        
        # Resize to target size
        image = image.resize(self.image_size, Image.LANCZOS)
        
        # Convert to tensor and normalize to [-1, 1]
        image_array = np.array(image).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        image_tensor = 2.0 * image_tensor - 1.0
        
        return image_tensor

class DataProcessor:
    """
    Main data processing class that combines dataset loading and caption generation
    """
    
    def __init__(
        self,
        dataset_name: str = "tbrokowski/icrc-images",
        cache_dir: str = "./data/cache",
        output_dir: str = "./data/processed",
        hf_token: Optional[str] = None
    ):
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir
        self.output_dir = output_dir
        self.hf_token = hf_token
        
        # Initialize dataset loader
        self.dataset_loader = ICRCImagesDataset(
            dataset_name=dataset_name,
            cache_dir=cache_dir,
            hf_token=hf_token
        )
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def load_and_explore_dataset(self) -> HFDataset:
        """Load dataset and create exploration report"""
        print("Loading and exploring dataset...")
        
        # Load dataset
        dataset = self.dataset_loader.load_dataset()
        
        # Create exploration report
        exploration = self.dataset_loader.save_exploration_report(
            os.path.join(self.output_dir, "dataset_exploration.json")
        )
        
        print("\nDataset Exploration Summary:")
        print(f"Total samples: {exploration['total_samples']}")
        print(f"Features: {exploration['features']}")
        print(f"Has existing captions: {exploration.get('has_existing_captions', False)}")
        
        return dataset
    
    def prepare_for_caption_generation(self, dataset: HFDataset) -> List[Dict]:
        """Prepare dataset for caption generation"""
        print("Preparing data for caption generation...")
        
        prepared_data = []
        
        for i, item in enumerate(dataset):
            # Extract image
            if "image" in item:
                image = item["image"]
            elif "img" in item:
                image = item["img"]
            else:
                # Find the first PIL Image in the item
                image = None
                for key, value in item.items():
                    if isinstance(value, Image.Image):
                        image = value
                        break
                
                if image is None:
                    print(f"Warning: No image found in item {i}")
                    continue
            
            # Check for existing caption
            existing_caption = None
            for text_field in ["text", "caption", "description", "label"]:
                if text_field in item and item[text_field]:
                    existing_caption = str(item[text_field])
                    break
            
            prepared_item = {
                "index": i,
                "image": image,
                "existing_caption": existing_caption,
                "filename": f"image_{i:06d}.jpg"
            }
            
            prepared_data.append(prepared_item)
        
        print(f"Prepared {len(prepared_data)} items for caption generation")
        return prepared_data
    
    def create_training_dataset(
        self, 
        images: List[Image.Image], 
        captions: List[str],
        image_size: Tuple[int, int] = (1024, 1024),
        train_split: float = 0.9
    ) -> Tuple[DiffusionDataset, DiffusionDataset]:
        """Create training and validation datasets"""
        print(f"Creating training datasets with {len(images)} image-caption pairs...")
        
        # Shuffle and split data
        indices = np.random.permutation(len(images))
        split_idx = int(len(images) * train_split)
        
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        # Create training dataset
        train_images = [images[i] for i in train_indices]
        train_captions = [captions[i] for i in train_indices]
        train_dataset = DiffusionDataset(
            images=train_images,
            captions=train_captions,
            image_size=image_size
        )
        
        # Create validation dataset
        val_images = [images[i] for i in val_indices]
        val_captions = [captions[i] for i in val_indices]
        val_dataset = DiffusionDataset(
            images=val_images,
            captions=val_captions,
            image_size=image_size
        )
        
        print(f"Training set: {len(train_dataset)} samples")
        print(f"Validation set: {len(val_dataset)} samples")
        
        return train_dataset, val_dataset
    
    def save_processed_data(
        self, 
        images: List[Image.Image], 
        captions: List[str],
        filename: str = "processed_dataset.json"
    ):
        """Save processed dataset with captions"""
        output_path = os.path.join(self.output_dir, filename)
        
        # Save images and create metadata
        images_dir = os.path.join(self.output_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        
        dataset_metadata = []
        
        for i, (image, caption) in enumerate(zip(images, captions)):
            # Save image
            image_filename = f"image_{i:06d}.jpg"
            image_path = os.path.join(images_dir, image_filename)
            
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(image_path, "JPEG", quality=95)
            
            # Add to metadata
            dataset_metadata.append({
                "index": i,
                "image_path": image_path,
                "image_filename": image_filename,
                "caption": caption,
                "image_size": image.size
            })
        
        # Save metadata
        with open(output_path, 'w') as f:
            json.dump(dataset_metadata, f, indent=2)
        
        print(f"Processed dataset saved to: {output_path}")
        print(f"Images saved to: {images_dir}")
        
        return dataset_metadata

# Usage example and testing
if __name__ == "__main__":
    # Test the data loading pipeline
    processor = DataProcessor()
    
    # Load and explore dataset
    dataset = processor.load_and_explore_dataset()
    
    # Prepare for caption generation
    prepared_data = processor.prepare_for_caption_generation(dataset)
    
    print(f"\nDataset preparation complete!")
    print(f"Ready for caption generation with {len(prepared_data)} items")

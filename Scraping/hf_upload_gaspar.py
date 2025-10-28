#!/usr/bin/env python3
"""
Upload ICRC Dataset to Hugging Face Hub
Updated for GASPAR/RCP environment
"""

import os
import sys
import json
import argparse
from pathlib import Path
from huggingface_hub import HfApi, login
import time

class HuggingFaceUploader:
    """
    Upload scraped ICRC data to Hugging Face Hub with GASPAR integration
    """
    
    def __init__(self, gaspar_user: str = None):
        self.gaspar_user = gaspar_user or os.getenv("GASPAR_USER", "unknown")
        self.api = None
        self.token = None
        
        print(f"🤗 HuggingFace Uploader initialized for user: {self.gaspar_user}")
    
    def get_hf_token(self) -> str:
        """Get HuggingFace token from various sources"""
        # Try environment variable first
        token = os.getenv('HF_TOKEN')
        if token:
            print("✅ Using HF_TOKEN from environment")
            return token
        
        # Try GASPAR keys directory
        gaspar_keys_dir = f"/mnt/light/scratch/users/{self.gaspar_user}/keys"
        hf_key_file = os.path.join(gaspar_keys_dir, "hf_key.txt")
        
        if os.path.exists(hf_key_file):
            try:
                with open(hf_key_file, 'r') as f:
                    token = f.read().strip()
                if token:
                    print(f"✅ Using HF token from {hf_key_file}")
                    return token
            except Exception as e:
                print(f"⚠️ Error reading HF token file: {e}")
        
        # Try current directory
        local_token_file = "./hf_token.txt"
        if os.path.exists(local_token_file):
            try:
                with open(local_token_file, 'r') as f:
                    token = f.read().strip()
                if token:
                    print(f"✅ Using HF token from {local_token_file}")
                    return token
            except Exception as e:
                print(f"⚠️ Error reading local token file: {e}")
        
        # No token found
        print("❌ No HuggingFace token found!")
        print("Please set one of:")
        print(f"  - Environment variable: export HF_TOKEN=your_token")
        print(f"  - GASPAR keys file: {hf_key_file}")
        print(f"  - Local file: {local_token_file}")
        print("Get your token from: https://huggingface.co/settings/tokens")
        
        return None
    
    def authenticate(self) -> bool:
        """Authenticate with HuggingFace Hub"""
        self.token = self.get_hf_token()
        if not self.token:
            return False
        
        try:
            # Login to HuggingFace
            login(token=self.token, add_to_git_credential=True)
            
            # Initialize API
            self.api = HfApi(token=self.token)
            
            # Test authentication
            user_info = self.api.whoami()
            print(f"✅ Successfully authenticated as: {user_info['name']}")
            
            return True
            
        except Exception as e:
            print(f"❌ Authentication failed: {e}")
            return False
    
    def validate_dataset_structure(self, dataset_path: str) -> bool:
        """Validate that the dataset has the expected structure"""
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset path does not exist: {dataset_path}")
            return False
        
        required_files = []
        required_dirs = ["images"]
        
        # Check for data files (at least one should exist)
        data_files = ["dataset.jsonl", "icrc_photos.jsonl", "icrc_photos_consolidated.jsonl"]
        data_file_found = False
        
        for data_file in data_files:
            if os.path.exists(os.path.join(dataset_path, data_file)):
                data_file_found = True
                print(f"✅ Found data file: {data_file}")
                break
        
        if not data_file_found:
            print(f"❌ No data files found. Expected one of: {data_files}")
            return False
        
        # Check for images directory
        images_dir = os.path.join(dataset_path, "images")
        if not os.path.exists(images_dir):
            print(f"❌ Images directory not found: {images_dir}")
            return False
        
        # Count images
        image_files = [f for f in os.listdir(images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        print(f"✅ Found {len(image_files)} image files")
        
        if len(image_files) == 0:
            print("⚠️ No image files found in images directory")
        
        return True
    
    def create_dataset_card(self, dataset_path: str, repo_name: str) -> str:
        """Create a README.md dataset card"""
        # Try to read existing metadata
        metadata = {}
        metadata_file = os.path.join(dataset_path, "metadata.json")
        if os.path.exists(metadata_file):
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
            except Exception:
                pass
        
        # Count records and images
        num_records = 0
        data_files = ["dataset.jsonl", "icrc_photos.jsonl", "icrc_photos_consolidated.jsonl"]
        for data_file in data_files:
            data_path = os.path.join(dataset_path, data_file)
            if os.path.exists(data_path):
                try:
                    with open(data_path, 'r') as f:
                        num_records = sum(1 for line in f if line.strip())
                    break
                except Exception:
                    continue
        
        images_dir = os.path.join(dataset_path, "images")
        num_images = 0
        if os.path.exists(images_dir):
            num_images = len([f for f in os.listdir(images_dir) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        
        # Create dataset card content
        card_content = f"""---
license: other
task_categories:
- text-to-image
language:
- en
tags:
- historical-images
- icrc
- humanitarian
- diffusion-training
- computer-vision
size_categories:
- {self._get_size_category(num_records)}
---

# ICRC Historical Archives Dataset

This dataset contains historical images from the International Committee of the Red Cross (ICRC) archives, 
scraped and processed for diffusion model fine-tuning.

## Dataset Details

- **Total Records**: {num_records:,}
- **Total Images**: {num_images:,}
- **Source**: [ICRC Audio-Visual Archives](https://avarchives.icrc.org)
- **Scraped by**: {self.gaspar_user}
- **Scraped date**: {time.strftime('%Y-%m-%d')}
- **Purpose**: Fine-tuning diffusion models for humanitarian/historical image generation

## Dataset Structure

```
├── images/              # Image files (JPG format, typically 1920px max dimension)
├── dataset.jsonl        # Main dataset records (HuggingFace format)
├── metadata.json        # Dataset metadata
└── README.md           # This file
```

## Data Fields

Each record contains:
- `image_path`: Path to the image file
- `caption`: Original caption from ICRC archives
- `caption_for_training`: Enhanced caption optimized for diffusion training
- `reference`: ICRC reference number
- `date`: Date of the image
- `country_region`: Geographic location
- `photographer`: Photographer name (when available)
- `keywords`: Subject keywords
- `description`: Detailed description
- `width`: Image width in pixels
- `height`: Image height in pixels

## Usage

### Loading the Dataset

```python
from datasets import Dataset
import json

# Load dataset
records = []
with open("dataset.jsonl", "r") as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

dataset = Dataset.from_list(records)
```

### For Diffusion Training

```python
from PIL import Image
import os

def load_image_and_caption(record):
    image_path = record["image_path"]
    image = Image.open(image_path)
    caption = record["caption_for_training"]
    return image, caption

# Example usage
record = records[0]
image, caption = load_image_and_caption(record)
```

## License and Usage

This dataset is derived from ICRC Audio-Visual Archives. Please respect the original copyright and usage restrictions:

- **Non-commercial research use** is generally permitted
- **Commercial use** requires permission from ICRC
- **Attribution** should reference both ICRC and this dataset
- Some images may have **publication restrictions** - check individual records

## Citation

If you use this dataset, please cite:

```bibtex
@dataset{{icrc_historical_images,
  title={{ICRC Historical Archives Dataset}},
  author={{{self.gaspar_user}}},
  year={{2025}},
  publisher={{Hugging Face}},
  url={{https://huggingface.co/datasets/{repo_name}}}
}}
```

## Contact

For questions about this dataset or access to additional ICRC archival materials, 
please contact the ICRC Audio-Visual Archives.

## Acknowledgments

- **ICRC Audio-Visual Archives** for maintaining this invaluable historical collection
- **EPFL** for computational resources
- **Hugging Face** for dataset hosting infrastructure
"""

        # Save dataset card
        readme_path = os.path.join(dataset_path, "README.md")
        with open(readme_path, 'w') as f:
            f.write(card_content)
        
        print(f"✅ Created dataset card: {readme_path}")
        return readme_path
    
    def _get_size_category(self, num_records: int) -> str:
        """Get HuggingFace size category based on number of records"""
        if num_records < 1000:
            return "n<1K"
        elif num_records < 10000:
            return "1K<n<10K"
        elif num_records < 100000:
            return "10K<n<100K"
        elif num_records < 1000000:
            return "100K<n<1M"
        else:
            return "n>1M"
    
    def upload_dataset(
        self, 
        dataset_path: str, 
        repo_name: str = None,
        private: bool = False,
        commit_message: str = None
    ) -> bool:
        """Upload dataset to HuggingFace Hub"""
        
        # Validate dataset
        if not self.validate_dataset_structure(dataset_path):
            return False
        
        # Authenticate
        if not self.authenticate():
            return False
        
        # Generate repo name if not provided
        if not repo_name:
            repo_name = f"{self.gaspar_user}/icrc-images"
        
        # Ensure repo name format
        if "/" not in repo_name:
            repo_name = f"{self.gaspar_user}/{repo_name}"
        
        # Create dataset card
        self.create_dataset_card(dataset_path, repo_name)
        
        # Set commit message
        if not commit_message:
            commit_message = f"ICRC Historical Images Dataset - uploaded {time.strftime('%Y-%m-%d %H:%M:%S')}"
        
        try:
            print(f"🚀 Starting upload to {repo_name}...")
            print(f"Dataset path: {dataset_path}")
            print(f"Private: {private}")
            
            # Check if repo exists, create if not
            try:
                repo_info = self.api.repo_info(repo_id=repo_name, repo_type="dataset")
                print(f"✅ Repository exists: {repo_info.id}")
            except Exception:
                print(f"🆕 Creating new repository: {repo_name}")
                self.api.create_repo(
                    repo_id=repo_name,
                    repo_type="dataset",
                    private=private,
                    exist_ok=True
                )
            
            # Upload using large folder upload for efficiency
            print("📤 Uploading dataset files...")
            self.api.upload_large_folder(
                folder_path=dataset_path,
                repo_id=repo_name,
                repo_type="dataset",
                commit_message=commit_message,
                ignore_patterns=[
                    "*.log",
                    "*.tmp",
                    "__pycache__/",
                    "*.pyc",
                    ".DS_Store",
                    "worker_output_*/"
                ]
            )
            
            print(f"✅ Successfully uploaded dataset!")
            print(f"📁 Repository: https://huggingface.co/datasets/{repo_name}")
            
            return True
            
        except Exception as e:
            print(f"❌ Upload failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def upload_from_scraped_data(
        self, 
        scraped_output_dir: str,
        repo_name: str = None,
        **kwargs
    ) -> bool:
        """Upload directly from scraper output directory"""
        
        # Look for HuggingFace formatted data
        hf_dataset_dir = os.path.join(scraped_output_dir, "hf_dataset")
        
        if os.path.exists(hf_dataset_dir):
            print(f"✅ Found HuggingFace dataset directory: {hf_dataset_dir}")
            return self.upload_dataset(hf_dataset_dir, repo_name, **kwargs)
        
        # Check if scraped_output_dir itself has the right structure
        elif self.validate_dataset_structure(scraped_output_dir):
            print(f"✅ Using scraped output directory directly: {scraped_output_dir}")
            return self.upload_dataset(scraped_output_dir, repo_name, **kwargs)
        
        else:
            print(f"❌ No valid dataset found in {scraped_output_dir}")
            print("Expected either:")
            print(f"  - {hf_dataset_dir} (HuggingFace formatted)")
            print(f"  - {scraped_output_dir} with images/ and data files")
            return False

def main():
    """Main function for command line usage"""
    parser = argparse.ArgumentParser(description="Upload ICRC dataset to HuggingFace Hub")
    parser.add_argument("dataset_path", help="Path to dataset directory")
    parser.add_argument("--repo_name", help="HuggingFace repository name (default: gaspar_user/icrc-images)")
    parser.add_argument("--gaspar_user", help="GASPAR username")
    parser.add_argument("--private", action="store_true", help="Create private repository")
    parser.add_argument("--commit_message", help="Custom commit message")
    parser.add_argument("--from_scraped", action="store_true", 
                       help="Upload from scraper output directory")
    
    args = parser.parse_args()
    
    # Initialize uploader
    uploader = HuggingFaceUploader(gaspar_user=args.gaspar_user)
    
    # Upload dataset
    if args.from_scraped:
        success = uploader.upload_from_scraped_data(
            scraped_output_dir=args.dataset_path,
            repo_name=args.repo_name,
            private=args.private,
            commit_message=args.commit_message
        )
    else:
        success = uploader.upload_dataset(
            dataset_path=args.dataset_path,
            repo_name=args.repo_name,
            private=args.private,
            commit_message=args.commit_message
        )
    
    if success:
        print("🎉 Upload completed successfully!")
        sys.exit(0)
    else:
        print("❌ Upload failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()

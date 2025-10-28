"""
Enhanced Dataset Loader with ICRC Scraping Fallback
Integrates scraping capabilities into the diffusion fine-tuning pipeline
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

# Import our scraping infrastructure
from icrc_data_scraper import ICRCDataScraper

class EnhancedDataProcessor:
    """
    Enhanced data processor with scraping fallback capabilities
    """
    
    def __init__(
        self, 
        dataset_name: str = "tbrokowski/icrc-images",
        cache_dir: str = "./data/cache",
        output_dir: str = "./data/processed",
        hf_token: Optional[str] = None,
        enable_scraping_fallback: bool = True,
        gaspar_user: Optional[str] = None
    ):
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir
        self.output_dir = output_dir
        self.hf_token = hf_token
        self.enable_scraping_fallback = enable_scraping_fallback
        self.gaspar_user = gaspar_user or os.getenv("GASPAR_USER", "unknown")
        
        # Initialize scraper if fallback is enabled
        self.scraper = None
        if enable_scraping_fallback:
            scraper_output_dir = os.path.join(output_dir, "scraped_icrc")
            self.scraper = ICRCDataScraper(
                output_dir=scraper_output_dir,
                gaspar_user=self.gaspar_user
            )
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"🔧 Enhanced Data Processor initialized")
        print(f"Dataset: {dataset_name}")
        print(f"Scraping fallback: {enable_scraping_fallback}")
        print(f"GASPAR User: {self.gaspar_user}")
    
    def try_load_hf_dataset(self, split: str = "train", max_retries: int = 2) -> Optional[HFDataset]:
        """Try to load dataset from HuggingFace with retries"""
        print(f"📥 Attempting to load dataset from HuggingFace: {self.dataset_name}")
        
        for attempt in range(max_retries):
            try:
                # Set up Hugging Face token if provided
                if self.hf_token:
                    from huggingface_hub import login
                    login(token=self.hf_token)
                
                # Load dataset
                dataset = load_dataset(
                    self.dataset_name, 
                    split=split,
                    cache_dir=self.cache_dir,
                    trust_remote_code=True
                )
                
                print(f"✅ Successfully loaded dataset from HuggingFace!")
                print(f"Number of samples: {len(dataset)}")
                print(f"Features: {dataset.features}")
                
                return dataset
                
            except Exception as e:
                print(f"❌ Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    print(f"🔄 Retrying in 5 seconds...")
                    import time
                    time.sleep(5)
        
        print(f"❌ Failed to load dataset from HuggingFace after {max_retries} attempts")
        return None
    
    def check_local_scraped_data(self) -> Optional[str]:
        """Check if locally scraped data is available"""
        if not self.scraper:
            return None
        
        scraped_dir = self.scraper.output_dir
        
        # Check for consolidated data
        consolidated_jsonl = os.path.join(scraped_dir, "icrc_photos_consolidated.jsonl")
        if os.path.exists(consolidated_jsonl):
            print(f"✅ Found consolidated scraped data: {consolidated_jsonl}")
            return scraped_dir
        
        # Check for regular data files
        data_files = ["icrc_photos.jsonl", "dataset.jsonl"]
        for data_file in data_files:
            data_path = os.path.join(scraped_dir, data_file)
            if os.path.exists(data_path):
                print(f"✅ Found scraped data: {data_path}")
                return scraped_dir
        
        # Check for HuggingFace format
        hf_dataset_dir = os.path.join(scraped_dir, "hf_dataset")
        if os.path.exists(hf_dataset_dir):
            dataset_jsonl = os.path.join(hf_dataset_dir, "dataset.jsonl")
            if os.path.exists(dataset_jsonl):
                print(f"✅ Found HuggingFace formatted data: {hf_dataset_dir}")
                return hf_dataset_dir
        
        print(f"📂 No existing scraped data found in {scraped_dir}")
        return None
    
    def load_from_scraped_data(self, scraped_dir: str) -> Optional[List[Dict]]:
        """Load data from scraped directory"""
        print(f"📂 Loading data from scraped directory: {scraped_dir}")
        
        # Try different data file formats
        data_files = [
            "icrc_photos_consolidated.jsonl",
            "dataset.jsonl", 
            "icrc_photos.jsonl"
        ]
        
        for data_file in data_files:
            data_path = os.path.join(scraped_dir, data_file)
            if os.path.exists(data_path):
                try:
                    records = []
                    with open(data_path, 'r') as f:
                        for line_num, line in enumerate(f, 1):
                            if line.strip():
                                try:
                                    record = json.loads(line.strip())
                                    records.append(record)
                                except json.JSONDecodeError as e:
                                    print(f"⚠️ Invalid JSON on line {line_num}: {e}")
                                    continue
                    
                    if records:
                        print(f"✅ Loaded {len(records)} records from {data_file}")
                        return records
                        
                except Exception as e:
                    print(f"❌ Error reading {data_file}: {e}")
                    continue
        
        print(f"❌ No valid data files found in {scraped_dir}")
        return None
    
    def convert_scraped_to_hf_format(self, scraped_records: List[Dict]) -> List[Dict]:
        """Convert scraped records to HuggingFace dataset format"""
        print("🔄 Converting scraped data to HuggingFace format...")
        
        converted_records = []
        
        for record in scraped_records:
            # Create HuggingFace compatible record
            hf_record = {
                "image": None,  # Will be loaded as PIL Image
                "image_path": record.get("image_path", ""),
                "text": record.get("caption_for_training", record.get("caption", "")),
                "caption": record.get("caption", ""),
                "caption_for_training": record.get("caption_for_training", ""),
                "reference": record.get("reference", ""),
                "date": record.get("date", ""),
                "country_region": record.get("country_region", ""),
                "photographer": record.get("photographer", ""),
                "keywords": record.get("keywords", ""),
                "description": record.get("description", ""),
                "width": record.get("actual_width", record.get("width", 0)),
                "height": record.get("actual_height", record.get("height", 0))
            }
            
            # Load image if path exists
            image_path = record.get("image_path")
            if image_path and os.path.exists(image_path):
                try:
                    image = Image.open(image_path)
                    hf_record["image"] = image
                except Exception as e:
                    print(f"⚠️ Failed to load image {image_path}: {e}")
                    continue
            else:
                print(f"⚠️ Image not found: {image_path}")
                continue
            
            converted_records.append(hf_record)
        
        print(f"✅ Converted {len(converted_records)} records to HuggingFace format")
        return converted_records
    
    def trigger_scraping(
        self, 
        start_page: int = 1, 
        end_page: int = 100, 
        use_parallel: bool = True
    ) -> bool:
        """Trigger data scraping as fallback"""
        if not self.scraper:
            print("❌ Scraper not initialized")
            return False
        
        print(f"🕸️ Starting data scraping as fallback")
        print(f"Page range: {start_page} - {end_page}")
        print(f"Parallel: {use_parallel}")
        
        # Check dependencies first
        if not self.scraper.check_dependencies():
            print("❌ Scraping dependencies not available")
            return False
        
        # Run scraping
        try:
            if use_parallel and (end_page - start_page + 1) > 50:
                success = self.scraper.scrape_parallel(
                    start_page=start_page,
                    end_page=end_page,
                    keep_restricted=True,
                    size_px=1920
                )
            else:
                success = self.scraper.scrape_single_page(
                    start_page=start_page,
                    end_page=end_page,
                    keep_restricted=True,
                    size_px=1920
                )
            
            if success:
                # Convert to HuggingFace format
                hf_dataset_dir = self.scraper.convert_to_huggingface_format()
                if hf_dataset_dir:
                    print(f"✅ Scraping completed and converted to HF format")
                    return True
            
            return False
            
        except Exception as e:
            print(f"❌ Scraping failed: {e}")
            return False
    
    def load_dataset_with_fallback(
        self, 
        split: str = "train",
        enable_scraping: bool = None,
        scraping_pages: Tuple[int, int] = (1, 100)
    ) -> Optional[List[Dict]]:
        """
        Load dataset with automatic fallback to scraping
        
        Returns:
            List of records in HuggingFace format, or None if all methods fail
        """
        if enable_scraping is None:
            enable_scraping = self.enable_scraping_fallback
        
        print(f"📊 Loading dataset with fallback strategy")
        print(f"Primary: HuggingFace ({self.dataset_name})")
        print(f"Fallback: Local scraping ({enable_scraping})")
        
        # Strategy 1: Try HuggingFace first
        hf_dataset = self.try_load_hf_dataset(split)
        if hf_dataset is not None:
            # Convert HF dataset to our format
            records = []
            for item in hf_dataset:
                record = dict(item)
                records.append(record)
            return records
        
        # Strategy 2: Check for existing scraped data
        if enable_scraping:
            scraped_dir = self.check_local_scraped_data()
            if scraped_dir:
                scraped_records = self.load_from_scraped_data(scraped_dir)
                if scraped_records:
                    return self.convert_scraped_to_hf_format(scraped_records)
        
        # Strategy 3: Trigger fresh scraping
        if enable_scraping:
            print("🔄 No existing data found, triggering fresh scraping...")
            start_page, end_page = scraping_pages
            
            scraping_success = self.trigger_scraping(
                start_page=start_page,
                end_page=end_page,
                use_parallel=True
            )
            
            if scraping_success:
                # Try to load the freshly scraped data
                scraped_dir = self.check_local_scraped_data()
                if scraped_dir:
                    scraped_records = self.load_from_scraped_data(scraped_dir)
                    if scraped_records:
                        return self.convert_scraped_to_hf_format(scraped_records)
        
        # All strategies failed
        print("❌ All data loading strategies failed")
        print("Available options:")
        print("1. Fix HuggingFace dataset access")
        print("2. Run scraping manually with submit_scraping_job.sh")
        print("3. Provide alternative dataset path")
        
        return None
    
    def save_dataset_summary(self, records: List[Dict], output_path: str = None):
        """Save a summary of the loaded dataset"""
        if not records:
            print("⚠️ No records to summarize")
            return
        
        if output_path is None:
            output_path = os.path.join(self.output_dir, "dataset_summary.json")
        
        # Calculate statistics
        total_records = len(records)
        
        # Count valid images
        valid_images = sum(1 for r in records if r.get("image") is not None)
        
        # Text statistics
        captions = [r.get("text", r.get("caption", "")) for r in records]
        caption_lengths = [len(caption) for caption in captions if caption]
        
        # Geographic distribution
        countries = {}
        for record in records:
            country = record.get("country_region", "Unknown")
            countries[country] = countries.get(country, 0) + 1
        
        # Create summary
        summary = {
            "dataset_name": self.dataset_name,
            "generated_at": pd.Timestamp.now().isoformat(),
            "total_records": total_records,
            "valid_images": valid_images,
            "image_validity_rate": valid_images / total_records if total_records > 0 else 0,
            "caption_statistics": {
                "total_with_captions": len(caption_lengths),
                "avg_caption_length": np.mean(caption_lengths) if caption_lengths else 0,
                "min_caption_length": np.min(caption_lengths) if caption_lengths else 0,
                "max_caption_length": np.max(caption_lengths) if caption_lengths else 0
            },
            "geographic_distribution": dict(sorted(countries.items(), key=lambda x: x[1], reverse=True)[:20]),
            "data_source": "huggingface" if "huggingface" in str(self.dataset_name) else "scraped"
        }
        
        # Save summary
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📊 Dataset summary saved to: {output_path}")
        
        # Print key statistics
        print(f"\n📊 Dataset Summary:")
        print(f"Total records: {total_records:,}")
        print(f"Valid images: {valid_images:,} ({summary['image_validity_rate']:.1%})")
        print(f"Average caption length: {summary['caption_statistics']['avg_caption_length']:.1f} chars")
        print(f"Top 5 countries: {list(summary['geographic_distribution'].keys())[:5]}")
        
        return summary

# Convenience function for the main pipeline
def load_icrc_dataset_with_fallback(
    dataset_name: str = "tbrokowski/icrc-images",
    cache_dir: str = "./data/cache", 
    output_dir: str = "./data/processed",
    hf_token: Optional[str] = None,
    enable_scraping: bool = True,
    scraping_pages: Tuple[int, int] = (1, 200),
    gaspar_user: Optional[str] = None
) -> Tuple[Optional[List[Dict]], Optional[Dict]]:
    """
    Convenience function to load ICRC dataset with fallback
    
    Returns:
        Tuple of (records, summary) or (None, None) if failed
    """
    processor = EnhancedDataProcessor(
        dataset_name=dataset_name,
        cache_dir=cache_dir,
        output_dir=output_dir,
        hf_token=hf_token,
        enable_scraping_fallback=enable_scraping,
        gaspar_user=gaspar_user
    )
    
    records = processor.load_dataset_with_fallback(
        enable_scraping=enable_scraping,
        scraping_pages=scraping_pages
    )
    
    if records:
        summary = processor.save_dataset_summary(records)
        return records, summary
    else:
        return None, None

# Testing function
if __name__ == "__main__":
    # Test the enhanced data processor
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default="tbrokowski/icrc-images")
    parser.add_argument("--enable_scraping", action="store_true", default=True)
    parser.add_argument("--scraping_start", type=int, default=1)
    parser.add_argument("--scraping_end", type=int, default=50)
    parser.add_argument("--gaspar_user")
    
    args = parser.parse_args()
    
    records, summary = load_icrc_dataset_with_fallback(
        dataset_name=args.dataset_name,
        enable_scraping=args.enable_scraping,
        scraping_pages=(args.scraping_start, args.scraping_end),
        gaspar_user=args.gaspar_user
    )
    
    if records:
        print(f"✅ Successfully loaded {len(records)} records")
    else:
        print("❌ Failed to load dataset")

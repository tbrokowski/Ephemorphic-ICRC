#!/usr/bin/env python3
"""
Integrated ICRC Data Scraper for Diffusion Fine-tuning Pipeline
Combines the original scraper functionality with pipeline integration
"""

import os, re, time, json, csv, argparse, hashlib
from urllib.parse import urlencode, urljoin, urlsplit, parse_qsl
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_fixed
from PIL import Image
from io import BytesIO
import subprocess
import sys
from pathlib import Path

# Selenium imports for robust pagination
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.keys import Keys

# ICRC Archive constants
BASE = "https://avarchives.icrc.org"
ADVANCED = f"{BASE}/Search/AdvancedSearch"
REBOUND = f"{BASE}/Search/ReboundSearch"
DETAIL_RE = re.compile(r"^/Picture/\d+$")
MEDIA_PREFIX = "https://media.avarchives.icrc.org/imagepublic/"
DEFAULT_SIZE = 1920
MEDIA_RE = re.compile(r"https?://media\.avarchives\.icrc\.org/.+?\.JPG$", re.I)

# Field labels for parsing
LABELS = [
    "Reference", "Date", "Country/Region", "Caption", "Photographer",
    "Keyword", "Person appearing", "Confidentiality level",
    "Publication restrictions", "Copyright", "Description",
    "Original material", "Resolution", "Orientation", "Colour/B&W"
]

HEADERS = {
    "User-Agent": "ICRC-Research-Scraper (diffusion-training; contact: research@epfl.ch)",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

def extract_fields_from_text(page_text: str) -> dict:
    """Parse fields by scanning the visible text and slicing each label's block"""
    text = page_text.replace("\r", "")
    out = {}
    positions = []
    for lab in LABELS:
        m = re.search(rf"(^|\n)\s*{re.escape(lab)}\s*:\s*", text, flags=re.IGNORECASE)
        if m:
            positions.append((m.start(), lab))
    positions.sort()
    positions.append((len(text), "__END__"))
    for i in range(len(positions)-1):
        start, lab = positions[i]
        end, _ = positions[i+1]
        block = text[start:end]
        block = re.sub(rf"^.*?{re.escape(lab)}\s*:\s*", "", block, flags=re.IGNORECASE|re.DOTALL)
        val = _norm(block)
        out[lab] = val
    return out

class ICRCDataScraper:
    """
    Integrated ICRC data scraper for the diffusion fine-tuning pipeline
    """
    
    def __init__(
        self,
        output_dir: str = "./data/scraped_icrc",
        gaspar_user: str = None,
        use_selenium: bool = True,
        headless: bool = True,
        workers: int = 6,
        sleep_between_requests: float = 1.0
    ):
        self.output_dir = output_dir
        self.gaspar_user = gaspar_user or os.getenv("GASPAR_USER", "unknown")
        self.use_selenium = use_selenium
        self.headless = headless
        self.workers = workers
        self.sleep = sleep_between_requests
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/images", exist_ok=True)
        os.makedirs(f"{output_dir}/metadata", exist_ok=True)
        
        print(f"🕸️ ICRC Data Scraper initialized")
        print(f"Output directory: {output_dir}")
        print(f"GASPAR User: {self.gaspar_user}")
        print(f"Using Selenium: {use_selenium}")
        print(f"Workers: {workers}")
    
    def check_dependencies(self) -> bool:
        """Check if all required dependencies are available"""
        try:
            import selenium
            from selenium import webdriver
            print("✅ Selenium available")
        except ImportError:
            print("❌ Selenium not available - install with: pip install selenium")
            return False
        
        try:
            import requests
            from bs4 import BeautifulSoup
            print("✅ Web scraping dependencies available")
        except ImportError:
            print("❌ Missing web scraping dependencies")
            return False
        
        # Check if Chrome/Chromium is available
        try:
            from selenium.webdriver.chrome.options import Options
            opts = Options()
            opts.add_argument("--headless=new")
            opts.add_argument("--no-sandbox")
            driver = webdriver.Chrome(options=opts)
            driver.quit()
            print("✅ Chrome WebDriver available")
            return True
        except Exception as e:
            print(f"❌ Chrome WebDriver not available: {e}")
            print("Install ChromeDriver or use system package manager")
            return False
    
    def scrape_single_page(
        self, 
        start_page: int = 1, 
        end_page: int = 10,
        keep_restricted: bool = True,
        size_px: int = 1920
    ) -> bool:
        """Scrape a single page range using the original scraper logic"""
        
        # Copy the original scraper.py to our working directory
        scraper_path = os.path.join(self.output_dir, "scraper.py")
        
        # Copy original scraper content
        original_scraper = "/mnt/user-data/uploads/scraper.py"
        if os.path.exists(original_scraper):
            import shutil
            shutil.copy(original_scraper, scraper_path)
        else:
            print("❌ Original scraper.py not found")
            return False
        
        # Build command
        cmd = [
            sys.executable, scraper_path,
            "--start_page", str(start_page),
            "--end_page", str(end_page),
            "--sleep", str(self.sleep),
            "--out_dir", self.output_dir,
            "--size_px", str(size_px)
        ]
        
        if self.use_selenium:
            cmd.append("--selenium")
        
        if keep_restricted:
            cmd.append("--keep_restricted")
        
        if self.headless:
            # headless is default, no flag needed
            pass
        else:
            cmd.append("--no_headless")
        
        print(f"🚀 Running scraper command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            
            if result.returncode == 0:
                print("✅ Scraping completed successfully")
                return True
            else:
                print(f"❌ Scraping failed with return code {result.returncode}")
                print(f"STDOUT: {result.stdout}")
                print(f"STDERR: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print("❌ Scraping timed out after 1 hour")
            return False
        except Exception as e:
            print(f"❌ Scraping failed with exception: {e}")
            return False
    
    def scrape_parallel(
        self,
        start_page: int = 1,
        end_page: int = 3811,
        keep_restricted: bool = True,
        size_px: int = 1920
    ) -> bool:
        """Scrape using parallel workers"""
        
        # Copy necessary files to working directory
        scraper_path = os.path.join(self.output_dir, "scraper.py")
        launcher_path = os.path.join(self.output_dir, "launch_selenium_workers.py")
        
        # Copy files
        import shutil
        for src, dst in [
            ("/mnt/user-data/uploads/scraper.py", scraper_path),
            ("/mnt/user-data/uploads/launch_selenium_workers.py", launcher_path)
        ]:
            if os.path.exists(src):
                shutil.copy(src, dst)
            else:
                print(f"❌ Required file not found: {src}")
                return False
        
        # Build parallel scraping command
        cmd = [
            sys.executable, launcher_path,
            "--workers", str(self.workers),
            "--start", str(start_page),
            "--end", str(end_page),
            "--out_root", f"{self.output_dir}/worker_output",
            "--sleep", str(self.sleep),
            "--scraper", scraper_path
        ]
        
        if keep_restricted:
            cmd.append("--keep_restricted")
        
        if not self.headless:
            cmd.append("--no_headless")
        
        print(f"🚀 Running parallel scraper: {' '.join(cmd)}")
        
        try:
            # Run with real-time output
            process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # Stream output in real-time
            for line in process.stdout:
                print(line.rstrip())
            
            process.wait()
            
            if process.returncode == 0:
                print("✅ Parallel scraping completed successfully")
                # Consolidate worker outputs
                self.consolidate_worker_outputs()
                return True
            else:
                print(f"❌ Parallel scraping failed with return code {process.returncode}")
                return False
                
        except Exception as e:
            print(f"❌ Parallel scraping failed: {e}")
            return False
    
    def consolidate_worker_outputs(self):
        """Consolidate outputs from multiple workers into single files"""
        print("🔄 Consolidating worker outputs...")
        
        worker_dirs = [d for d in os.listdir(self.output_dir) 
                      if d.startswith("worker_output_w") and os.path.isdir(os.path.join(self.output_dir, d))]
        
        if not worker_dirs:
            print("⚠️ No worker output directories found")
            return
        
        # Consolidate JSONL files
        all_records = []
        consolidated_jsonl = os.path.join(self.output_dir, "icrc_photos_consolidated.jsonl")
        
        for worker_dir in worker_dirs:
            worker_path = os.path.join(self.output_dir, worker_dir)
            jsonl_path = os.path.join(worker_path, "icrc_photos.jsonl")
            
            if os.path.exists(jsonl_path):
                with open(jsonl_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            try:
                                record = json.loads(line.strip())
                                all_records.append(record)
                            except json.JSONDecodeError:
                                continue
        
        # Remove duplicates based on reference
        seen_refs = set()
        unique_records = []
        for record in all_records:
            ref = record.get("reference")
            if ref and ref not in seen_refs:
                seen_refs.add(ref)
                unique_records.append(record)
            elif not ref:
                unique_records.append(record)
        
        # Save consolidated JSONL
        with open(consolidated_jsonl, 'w') as f:
            for record in unique_records:
                f.write(json.dumps(record) + '\n')
        
        print(f"✅ Consolidated {len(unique_records)} unique records to {consolidated_jsonl}")
        
        # Consolidate images to main images directory
        main_images_dir = os.path.join(self.output_dir, "images")
        moved_count = 0
        
        for worker_dir in worker_dirs:
            worker_images_dir = os.path.join(self.output_dir, worker_dir, "images")
            if os.path.exists(worker_images_dir):
                for img_file in os.listdir(worker_images_dir):
                    src_path = os.path.join(worker_images_dir, img_file)
                    dst_path = os.path.join(main_images_dir, img_file)
                    
                    if os.path.isfile(src_path) and not os.path.exists(dst_path):
                        import shutil
                        shutil.move(src_path, dst_path)
                        moved_count += 1
        
        print(f"✅ Moved {moved_count} images to main directory")
        
        # Create summary statistics
        self.create_scraping_summary(unique_records)
    
    def create_scraping_summary(self, records: list):
        """Create a summary report of scraped data"""
        summary = {
            "scraping_completed": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_records": len(records),
            "gaspar_user": self.gaspar_user,
            "scraping_method": "selenium_parallel" if self.use_selenium else "requests",
            "workers_used": self.workers,
            "statistics": {}
        }
        
        # Calculate statistics
        if records:
            countries = {}
            photographers = {}
            years = {}
            
            for record in records:
                # Country statistics
                country = record.get("country_region", "Unknown")
                countries[country] = countries.get(country, 0) + 1
                
                # Photographer statistics
                photographer = record.get("photographer", "Unknown")
                photographers[photographer] = photographers.get(photographer, 0) + 1
                
                # Year statistics (extract from date)
                date_str = record.get("date", "")
                year_match = re.search(r'\b(19|20)\d{2}\b', date_str)
                if year_match:
                    year = year_match.group()
                    years[year] = years.get(year, 0) + 1
            
            summary["statistics"] = {
                "top_countries": dict(sorted(countries.items(), key=lambda x: x[1], reverse=True)[:10]),
                "top_photographers": dict(sorted(photographers.items(), key=lambda x: x[1], reverse=True)[:10]),
                "year_distribution": dict(sorted(years.items())),
                "total_countries": len(countries),
                "total_photographers": len(photographers),
                "date_range": f"{min(years.keys()) if years else 'Unknown'} - {max(years.keys()) if years else 'Unknown'}"
            }
        
        # Save summary
        summary_path = os.path.join(self.output_dir, "scraping_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📊 Scraping summary saved to {summary_path}")
        
        # Print key statistics
        print("\n📊 Scraping Summary:")
        print(f"Total records: {summary['total_records']}")
        if summary["statistics"]:
            print(f"Countries covered: {summary['statistics']['total_countries']}")
            print(f"Photographers: {summary['statistics']['total_photographers']}")
            print(f"Date range: {summary['statistics']['date_range']}")
    
    def convert_to_huggingface_format(self) -> str:
        """Convert scraped data to Hugging Face dataset format"""
        print("🔄 Converting to Hugging Face dataset format...")
        
        # Read consolidated data
        consolidated_jsonl = os.path.join(self.output_dir, "icrc_photos_consolidated.jsonl")
        if not os.path.exists(consolidated_jsonl):
            print("❌ No consolidated data found. Run scraping first.")
            return None
        
        # Create HF dataset directory
        hf_dataset_dir = os.path.join(self.output_dir, "hf_dataset")
        os.makedirs(hf_dataset_dir, exist_ok=True)
        os.makedirs(f"{hf_dataset_dir}/images", exist_ok=True)
        
        # Process records for HF format
        hf_records = []
        images_dir = os.path.join(self.output_dir, "images")
        
        with open(consolidated_jsonl, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line.strip())
                        
                        # Create HF-compatible record
                        hf_record = {
                            "image_path": record.get("image_path", ""),
                            "caption": record.get("caption", ""),
                            "caption_for_training": record.get("caption_for_training", ""),
                            "reference": record.get("reference", ""),
                            "date": record.get("date", ""),
                            "country_region": record.get("country_region", ""),
                            "photographer": record.get("photographer", ""),
                            "keywords": record.get("keywords", ""),
                            "description": record.get("description", ""),
                            "width": record.get("actual_width", 0),
                            "height": record.get("actual_height", 0)
                        }
                        
                        # Copy image to HF dataset directory
                        original_image_path = record.get("image_path", "")
                        if original_image_path and os.path.exists(original_image_path):
                            import shutil
                            image_filename = os.path.basename(original_image_path)
                            hf_image_path = os.path.join(hf_dataset_dir, "images", image_filename)
                            
                            if not os.path.exists(hf_image_path):
                                shutil.copy2(original_image_path, hf_image_path)
                            
                            hf_record["image_path"] = f"images/{image_filename}"
                        
                        hf_records.append(hf_record)
                        
                    except json.JSONDecodeError:
                        continue
        
        # Save HF dataset metadata
        hf_metadata = {
            "dataset_name": "icrc-images-scraped",
            "description": "ICRC Historical Archives - Images scraped for diffusion model training",
            "source": "https://avarchives.icrc.org",
            "scraped_by": self.gaspar_user,
            "scraped_date": time.strftime("%Y-%m-%d"),
            "total_images": len(hf_records),
            "license": "Research use - respect ICRC copyright",
            "features": {
                "image_path": "string",
                "caption": "string", 
                "caption_for_training": "string",
                "reference": "string",
                "date": "string",
                "country_region": "string",
                "photographer": "string",
                "keywords": "string",
                "description": "string",
                "width": "integer",
                "height": "integer"
            }
        }
        
        # Save dataset files
        with open(f"{hf_dataset_dir}/metadata.json", 'w') as f:
            json.dump(hf_metadata, f, indent=2)
        
        with open(f"{hf_dataset_dir}/dataset.jsonl", 'w') as f:
            for record in hf_records:
                f.write(json.dumps(record) + '\n')
        
        print(f"✅ HuggingFace dataset created: {hf_dataset_dir}")
        print(f"Total records: {len(hf_records)}")
        
        return hf_dataset_dir
    
    def upload_to_huggingface(self, hf_dataset_dir: str, repo_name: str = None) -> bool:
        """Upload dataset to Hugging Face Hub"""
        try:
            from huggingface_hub import HfApi
        except ImportError:
            print("❌ huggingface_hub not installed. Install with: pip install huggingface_hub")
            return False
        
        if not hf_dataset_dir or not os.path.exists(hf_dataset_dir):
            print("❌ HuggingFace dataset directory not found")
            return False
        
        # Get HF token
        token = os.getenv('HF_TOKEN')
        if not token:
            # Try to read from GASPAR keys directory
            gaspar_keys_dir = f"/mnt/light/scratch/users/{self.gaspar_user}/keys"
            hf_key_file = os.path.join(gaspar_keys_dir, "hf_key.txt")
            
            if os.path.exists(hf_key_file):
                with open(hf_key_file, 'r') as f:
                    token = f.read().strip()
            else:
                print("❌ No HuggingFace token found. Set HF_TOKEN or add to keys/hf_key.txt")
                return False
        
        # Initialize API
        api = HfApi(token=token)
        
        # Create repo name
        if not repo_name:
            repo_name = f"{self.gaspar_user}/icrc-images-scraped"
        
        try:
            print(f"🚀 Uploading dataset to {repo_name}...")
            
            # Upload the dataset
            api.upload_large_folder(
                folder_path=hf_dataset_dir,
                repo_id=repo_name,
                repo_type="dataset",
                commit_message=f"ICRC Images Dataset - scraped on {time.strftime('%Y-%m-%d')}"
            )
            
            print(f"✅ Successfully uploaded dataset to Hugging Face Hub!")
            print(f"📁 Repository: https://huggingface.co/datasets/{repo_name}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error uploading dataset: {e}")
            return False

def main():
    """Main function for standalone usage"""
    parser = argparse.ArgumentParser(description="ICRC Data Scraper for Diffusion Training")
    parser.add_argument("--output_dir", default="./data/scraped_icrc", help="Output directory")
    parser.add_argument("--gaspar_user", help="GASPAR username")
    parser.add_argument("--start_page", type=int, default=1, help="Start page")
    parser.add_argument("--end_page", type=int, default=100, help="End page")
    parser.add_argument("--workers", type=int, default=6, help="Number of parallel workers")
    parser.add_argument("--sleep", type=float, default=1.0, help="Sleep between requests")
    parser.add_argument("--no_selenium", action="store_true", help="Don't use Selenium")
    parser.add_argument("--no_headless", action="store_true", help="Show browser windows")
    parser.add_argument("--single_worker", action="store_true", help="Use single worker instead of parallel")
    parser.add_argument("--keep_restricted", action="store_true", default=True, help="Keep restricted images")
    parser.add_argument("--size_px", type=int, default=1920, help="Image size preference")
    parser.add_argument("--upload_to_hf", action="store_true", help="Upload to HuggingFace after scraping")
    parser.add_argument("--hf_repo_name", help="HuggingFace repo name")
    parser.add_argument("--check_deps", action="store_true", help="Check dependencies and exit")
    
    args = parser.parse_args()
    
    # Initialize scraper
    scraper = ICRCDataScraper(
        output_dir=args.output_dir,
        gaspar_user=args.gaspar_user,
        use_selenium=not args.no_selenium,
        headless=not args.no_headless,
        workers=args.workers,
        sleep_between_requests=args.sleep
    )
    
    # Check dependencies
    if args.check_deps:
        deps_ok = scraper.check_dependencies()
        sys.exit(0 if deps_ok else 1)
    
    # Run scraping
    if args.single_worker:
        success = scraper.scrape_single_page(
            start_page=args.start_page,
            end_page=args.end_page,
            keep_restricted=args.keep_restricted,
            size_px=args.size_px
        )
    else:
        success = scraper.scrape_parallel(
            start_page=args.start_page,
            end_page=args.end_page,
            keep_restricted=args.keep_restricted,
            size_px=args.size_px
        )
    
    if not success:
        print("❌ Scraping failed")
        sys.exit(1)
    
    # Convert to HuggingFace format
    hf_dataset_dir = scraper.convert_to_huggingface_format()
    
    # Upload to HuggingFace if requested
    if args.upload_to_hf and hf_dataset_dir:
        upload_success = scraper.upload_to_huggingface(hf_dataset_dir, args.hf_repo_name)
        if not upload_success:
            print("❌ Upload to HuggingFace failed")
            sys.exit(1)
    
    print("🎉 ICRC data scraping completed successfully!")

if __name__ == "__main__":
    main()

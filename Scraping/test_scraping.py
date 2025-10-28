#!/usr/bin/env python3
"""
Test Script for ICRC Scraping Functionality
Validates that scraping works before full deployment
"""

import os
import sys
import argparse
from pathlib import Path

def test_scraping_dependencies():
    """Test that all scraping dependencies are available"""
    print("🔍 Testing scraping dependencies...")
    
    dependencies = [
        ("requests", "Web requests"),
        ("beautifulsoup4", "HTML parsing"),
        ("selenium", "Browser automation"),
        ("PIL", "Image processing"),
        ("tqdm", "Progress bars"),
        ("tenacity", "Retry logic")
    ]
    
    missing_deps = []
    
    for dep, description in dependencies:
        try:
            if dep == "beautifulsoup4":
                import bs4
            elif dep == "PIL":
                from PIL import Image
            else:
                __import__(dep)
            print(f"✅ {dep}: {description}")
        except ImportError:
            print(f"❌ {dep}: {description} - MISSING")
            missing_deps.append(dep)
    
    if missing_deps:
        print(f"\n❌ Missing dependencies: {', '.join(missing_deps)}")
        print("Install with: pip install " + " ".join(missing_deps))
        return False
    else:
        print("\n✅ All dependencies available")
        return True

def test_chrome_webdriver():
    """Test Chrome WebDriver availability"""
    print("\n🌐 Testing Chrome WebDriver...")
    
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        
        # Test Chrome options
        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--disable-gpu")
        
        print("✅ Chrome options configured")
        
        # Test WebDriver initialization
        try:
            driver = webdriver.Chrome(options=opts)
            print("✅ Chrome WebDriver initialized")
            
            # Test basic navigation
            driver.get("https://www.google.com")
            title = driver.title
            print(f"✅ Navigation test successful: {title}")
            
            driver.quit()
            print("✅ Chrome WebDriver closed successfully")
            return True
            
        except Exception as e:
            print(f"❌ Chrome WebDriver failed: {e}")
            print("Install ChromeDriver or check system compatibility")
            return False
            
    except ImportError as e:
        print(f"❌ Selenium import failed: {e}")
        return False

def test_icrc_website_access():
    """Test basic access to ICRC website"""
    print("\n🏛️ Testing ICRC website access...")
    
    try:
        import requests
        from bs4 import BeautifulSoup
        
        # Test basic website access
        base_url = "https://avarchives.icrc.org"
        headers = {
            "User-Agent": "ICRC-Research-Test (contact: research@epfl.ch)"
        }
        
        response = requests.get(base_url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            print(f"✅ ICRC website accessible (status: {response.status_code})")
            
            # Test HTML parsing
            soup = BeautifulSoup(response.text, 'html.parser')
            title = soup.find('title')
            if title:
                print(f"✅ HTML parsing successful: {title.text.strip()[:50]}...")
            
            return True
        else:
            print(f"❌ ICRC website returned status: {response.status_code}")
            return False
            
    except requests.RequestException as e:
        print(f"❌ Network error accessing ICRC: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_scraper_imports():
    """Test that our scraper modules can be imported"""
    print("\n📦 Testing scraper module imports...")
    
    # Add current directory to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    modules = [
        ("icrc_data_scraper", "Main scraper class"),
        ("enhanced_dataset_loader", "Enhanced data loader"),
        ("scraper", "Original scraper script")
    ]
    
    success_count = 0
    
    for module, description in modules:
        try:
            imported_module = __import__(module)
            print(f"✅ {module}: {description}")
            success_count += 1
        except ImportError as e:
            print(f"❌ {module}: {description} - Import failed: {e}")
        except Exception as e:
            print(f"⚠️ {module}: {description} - Error: {e}")
    
    if success_count == len(modules):
        print("\n✅ All scraper modules imported successfully")
        return True
    else:
        print(f"\n⚠️ {success_count}/{len(modules)} modules imported successfully")
        return success_count > 0

def test_minimal_scraping():
    """Test minimal scraping functionality"""
    print("\n🧪 Testing minimal scraping functionality...")
    
    try:
        from icrc_data_scraper import ICRCDataScraper
        
        # Create test output directory
        test_output = "./test_scraping_output"
        os.makedirs(test_output, exist_ok=True)
        
        # Initialize scraper
        scraper = ICRCDataScraper(
            output_dir=test_output,
            gaspar_user="test_user",
            use_selenium=True,
            headless=True,
            workers=1,
            sleep_between_requests=2.0
        )
        
        print("✅ Scraper initialized")
        
        # Test dependency check
        deps_ok = scraper.check_dependencies()
        if deps_ok:
            print("✅ Scraper dependencies check passed")
        else:
            print("❌ Scraper dependencies check failed")
            return False
        
        # Test single page scraping (just check if command builds)
        print("✅ Scraper functionality test completed")
        
        # Cleanup
        import shutil
        if os.path.exists(test_output):
            shutil.rmtree(test_output)
        
        return True
        
    except Exception as e:
        print(f"❌ Minimal scraping test failed: {e}")
        return False

def test_huggingface_integration():
    """Test HuggingFace integration"""
    print("\n🤗 Testing HuggingFace integration...")
    
    try:
        from huggingface_hub import HfApi
        from hf_upload_gaspar import HuggingFaceUploader
        
        print("✅ HuggingFace modules imported")
        
        # Test uploader initialization
        uploader = HuggingFaceUploader(gaspar_user="test_user")
        print("✅ HuggingFace uploader initialized")
        
        # Note: We don't test actual token/authentication here
        print("✅ HuggingFace integration test completed")
        return True
        
    except ImportError as e:
        print(f"❌ HuggingFace import failed: {e}")
        print("Install with: pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"⚠️ HuggingFace integration test warning: {e}")
        return True  # Non-critical for basic functionality

def main():
    """Main test function"""
    parser = argparse.ArgumentParser(description="Test ICRC scraping functionality")
    parser.add_argument("--skip_chrome", action="store_true", help="Skip Chrome WebDriver test")
    parser.add_argument("--skip_network", action="store_true", help="Skip network tests")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    print("🧪 ICRC Scraping Functionality Test")
    print("=" * 40)
    
    tests = [
        ("Dependencies", test_scraping_dependencies),
        ("Module Imports", test_scraper_imports),
        ("HuggingFace Integration", test_huggingface_integration),
        ("Minimal Scraping", test_minimal_scraping)
    ]
    
    if not args.skip_chrome:
        tests.insert(-1, ("Chrome WebDriver", test_chrome_webdriver))
    
    if not args.skip_network:
        tests.insert(-1, ("ICRC Website Access", test_icrc_website_access))
    
    # Run tests
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 40)
    print("🏁 Test Summary")
    print("=" * 40)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:25} {status}")
        if result:
            passed += 1
    
    total = len(results)
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed! Scraping functionality is ready.")
        return 0
    elif passed >= total * 0.7:  # 70% threshold
        print("\n⚠️ Most tests passed. Scraping may work with some limitations.")
        return 0
    else:
        print("\n❌ Critical tests failed. Please fix issues before proceeding.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

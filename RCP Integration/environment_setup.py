#!/usr/bin/env python3
"""
Environment Setup Script for ICRC Diffusion Fine-tuning Pipeline
Handles conda environment creation, package installation, and system dependencies.
"""

import os
import sys
import subprocess
import logging
from pathlib import Path
from typing import Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnvironmentSetup:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.env_name = "icrc-diffusion"
        self.python_version = "3.10"
        
    def run_command(self, command: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run shell command and return result"""
        logger.info(f"Running: {command}")
        try:
            result = subprocess.run(
                command, 
                shell=True, 
                capture_output=True, 
                text=True, 
                check=check
            )
            if result.stdout:
                logger.info(f"Output: {result.stdout.strip()}")
            return result
        except subprocess.CalledProcessError as e:
            logger.error(f"Command failed: {e}")
            logger.error(f"Error output: {e.stderr}")
            raise
            
    def check_conda_installed(self) -> bool:
        """Check if conda is installed"""
        try:
            result = self.run_command("conda --version", check=False)
            return result.returncode == 0
        except:
            return False
            
    def check_environment_exists(self) -> bool:
        """Check if conda environment already exists"""
        try:
            result = self.run_command(f"conda env list | grep {self.env_name}", check=False)
            return self.env_name in result.stdout
        except:
            return False
            
    def create_conda_environment(self):
        """Create conda environment with required Python version"""
        if self.check_environment_exists():
            logger.info(f"Environment '{self.env_name}' already exists")
            response = input("Do you want to recreate it? (y/n): ")
            if response.lower() == 'y':
                logger.info(f"Removing existing environment '{self.env_name}'")
                self.run_command(f"conda env remove -n {self.env_name}")
            else:
                logger.info("Using existing environment")
                return
                
        logger.info(f"Creating conda environment '{self.env_name}' with Python {self.python_version}")
        self.run_command(f"conda create -n {self.env_name} python={self.python_version} -y")
        
    def install_pytorch(self):
        """Install PyTorch with CUDA support"""
        logger.info("Installing PyTorch with CUDA support")
        # Use conda for PyTorch installation for better CUDA compatibility
        pytorch_command = (
            f"conda run -n {self.env_name} conda install "
            "pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y"
        )
        self.run_command(pytorch_command)
        
    def install_requirements(self):
        """Install Python packages from requirements.txt"""
        requirements_file = self.project_root / "requirements.txt"
        if not requirements_file.exists():
            logger.error(f"requirements.txt not found at {requirements_file}")
            return
            
        logger.info("Installing packages from requirements.txt")
        self.run_command(
            f"conda run -n {self.env_name} pip install -r {requirements_file}"
        )
        
    def install_additional_packages(self):
        """Install additional packages that might not be in requirements.txt"""
        additional_packages = [
            "xformers",  # For memory-efficient attention
            "bitsandbytes",  # For 8-bit optimization
            "flash-attn --no-build-isolation",  # For flash attention
        ]
        
        for package in additional_packages:
            try:
                logger.info(f"Installing {package}")
                self.run_command(
                    f"conda run -n {self.env_name} pip install {package}",
                    check=False
                )
            except subprocess.CalledProcessError:
                logger.warning(f"Failed to install {package}, continuing...")
                
    def verify_installation(self):
        """Verify that key packages are installed correctly"""
        logger.info("Verifying installation...")
        
        verification_script = """
import torch
import transformers
import diffusers
import datasets
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA devices: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")
print(f"Transformers version: {transformers.__version__}")
print(f"Diffusers version: {diffusers.__version__}")
print(f"Datasets version: {datasets.__version__}")
print("All packages imported successfully!")
"""
        
        try:
            self.run_command(
                f'conda run -n {self.env_name} python -c "{verification_script}"'
            )
            logger.info("✅ Installation verification successful!")
        except subprocess.CalledProcessError:
            logger.error("❌ Installation verification failed!")
            
    def setup_jupyter_kernel(self):
        """Setup Jupyter kernel for the environment"""
        logger.info("Setting up Jupyter kernel")
        try:
            self.run_command(
                f"conda run -n {self.env_name} pip install ipykernel"
            )
            self.run_command(
                f"conda run -n {self.env_name} python -m ipykernel install "
                f"--user --name {self.env_name} --display-name 'Python (ICRC Diffusion)'"
            )
        except subprocess.CalledProcessError:
            logger.warning("Failed to setup Jupyter kernel")
            
    def create_activation_script(self):
        """Create convenience script for activating environment"""
        activate_script = self.project_root / "activate_env.sh"
        script_content = f"""#!/bin/bash
# Activate the ICRC diffusion environment
echo "Activating {self.env_name} environment..."
conda activate {self.env_name}
echo "Environment activated! You can now run the training scripts."
echo "To deactivate, run: conda deactivate"
"""
        
        with open(activate_script, 'w') as f:
            f.write(script_content)
        os.chmod(activate_script, 0o755)
        logger.info(f"Created activation script: {activate_script}")
        
    def run_full_setup(self):
        """Run the complete environment setup"""
        logger.info("Starting environment setup for ICRC Diffusion Fine-tuning")
        
        if not self.check_conda_installed():
            logger.error("Conda is not installed. Please install Miniconda or Anaconda first.")
            logger.error("Download from: https://docs.conda.io/en/latest/miniconda.html")
            sys.exit(1)
            
        try:
            self.create_conda_environment()
            self.install_pytorch()
            self.install_requirements()
            self.install_additional_packages()
            self.setup_jupyter_kernel()
            self.create_activation_script()
            self.verify_installation()
            
            logger.info("🎉 Environment setup completed successfully!")
            logger.info(f"To activate the environment, run: conda activate {self.env_name}")
            logger.info(f"Or use the convenience script: ./activate_env.sh")
            
        except Exception as e:
            logger.error(f"Environment setup failed: {e}")
            sys.exit(1)

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Setup environment for ICRC diffusion fine-tuning")
    parser.add_argument(
        "--project-root", 
        type=str, 
        default=".", 
        help="Project root directory"
    )
    parser.add_argument(
        "--env-name",
        type=str,
        default="icrc-diffusion",
        help="Name for conda environment"
    )
    
    args = parser.parse_args()
    
    setup = EnvironmentSetup(args.project_root)
    if args.env_name != "icrc-diffusion":
        setup.env_name = args.env_name
        
    setup.run_full_setup()

if __name__ == "__main__":
    main()

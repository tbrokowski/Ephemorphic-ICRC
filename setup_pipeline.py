#!/usr/bin/env python3
"""
Complete setup and orchestration script for the diffusion fine-tuning pipeline.
Handles data preparation, caption generation, training, and inference setup.
"""

import os
import sys
import argparse
import logging
import subprocess
import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PipelineOrchestrator:
    """
    Orchestrates the complete diffusion fine-tuning pipeline.
    """
    
    def __init__(self, config_file: str, output_dir: str = "./pipeline_output"):
        self.config_file = config_file
        self.output_dir = Path(output_dir)
        self.config = self._load_config()
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Pipeline directories
        self.data_dir = self.output_dir / "data"
        self.models_dir = self.output_dir / "models"
        self.logs_dir = self.output_dir / "logs"
        self.inference_dir = self.output_dir / "inference"
        
        for dir_path in [self.data_dir, self.models_dir, self.logs_dir, self.inference_dir]:
            dir_path.mkdir(exist_ok=True)
        
        # Pipeline state
        self.state_file = self.output_dir / "pipeline_state.json"
        self.state = self._load_state()
        
        logger.info(f"Pipeline initialized with output directory: {self.output_dir}")
    
    def _load_config(self) -> Dict:
        """Load pipeline configuration."""
        with open(self.config_file, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _load_state(self) -> Dict:
        """Load pipeline state."""
        if self.state_file.exists():
            with open(self.state_file, 'r') as f:
                return json.load(f)
        return {
            "completed_steps": [],
            "current_step": None,
            "start_time": None,
            "step_times": {},
            "errors": []
        }
    
    def _save_state(self):
        """Save pipeline state."""
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)
    
    def _mark_step_complete(self, step_name: str):
        """Mark a step as completed."""
        if step_name not in self.state["completed_steps"]:
            self.state["completed_steps"].append(step_name)
        self.state["step_times"][step_name] = datetime.now().isoformat()
        self._save_state()
        logger.info(f"✅ Step completed: {step_name}")
    
    def _mark_step_start(self, step_name: str):
        """Mark a step as started."""
        self.state["current_step"] = step_name
        if not self.state["start_time"]:
            self.state["start_time"] = datetime.now().isoformat()
        self._save_state()
        logger.info(f"🚀 Starting step: {step_name}")
    
    def _run_command(self, cmd: List[str], cwd: Optional[str] = None) -> Tuple[bool, str]:
        """Run a shell command and return success status and output."""
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True
            )
            return True, result.stdout
        except subprocess.CalledProcessError as e:
            error_msg = f"Command failed: {' '.join(cmd)}\nError: {e.stderr}"
            logger.error(error_msg)
            self.state["errors"].append({
                "step": self.state["current_step"],
                "command": " ".join(cmd),
                "error": e.stderr,
                "timestamp": datetime.now().isoformat()
            })
            self._save_state()
            return False, error_msg
    
    def step_1_setup_environment(self) -> bool:
        """Step 1: Setup environment and install dependencies."""
        step_name = "setup_environment"
        if step_name in self.state["completed_steps"]:
            logger.info(f"⏭️ Skipping {step_name} (already completed)")
            return True
        
        self._mark_step_start(step_name)
        
        logger.info("📦 Installing Python dependencies...")
        
        # Install requirements
        success, output = self._run_command([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        
        if not success:
            logger.error("Failed to install dependencies")
            return False
        
        # Verify GPU availability
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
                logger.info(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            else:
                logger.warning("⚠️ No GPU available, training will be slower")
        except ImportError:
            logger.error("PyTorch not properly installed")
            return False
        
        self._mark_step_complete(step_name)
        return True
    
    def step_2_prepare_data(self) -> bool:
        """Step 2: Load and prepare dataset."""
        step_name = "prepare_data"
        if step_name in self.state["completed_steps"]:
            logger.info(f"⏭️ Skipping {step_name} (already completed)")
            return True
        
        self._mark_step_start(step_name)
        
        dataset_config = self.config.get("data", {})
        dataset_name = dataset_config.get("dataset_name", "tbrokowski/icrc-images")
        
        logger.info(f"📊 Loading dataset: {dataset_name}")
        
        # Load and inspect dataset
        cmd = [
            sys.executable, "-c",
            f"""
import sys
sys.path.append('.')
from data.dataset_loader import ICRCDatasetLoader
import json

loader = ICRCDatasetLoader(dataset_name='{dataset_name}')
dataset = loader.load_dataset()
info = loader.inspect_dataset()

with open('{self.data_dir}/dataset_info.json', 'w') as f:
    json.dump(info, f, indent=2)

print(f"Dataset loaded: {{info['num_samples']}} samples")
"""
        ]
        
        success, output = self._run_command(cmd)
        if not success:
            return False
        
        logger.info(output.strip())
        
        self._mark_step_complete(step_name)
        return True
    
    def step_3_generate_captions(self) -> bool:
        """Step 3: Generate captions using Apertus model."""
        step_name = "generate_captions"
        if step_name in self.state["completed_steps"]:
            logger.info(f"⏭️ Skipping {step_name} (already completed)")
            return True
        
        self._mark_step_start(step_name)
        
        caption_config = self.config.get("caption_generation", {})
        dataset_name = self.config.get("data", {}).get("dataset_name", "tbrokowski/icrc-images")
        style = caption_config.get("style", "detailed")
        
        logger.info(f"🤖 Generating captions with style: {style}")
        
        cmd = [
            sys.executable, "scripts/run_caption_generation.py",
            "--dataset_name", dataset_name,
            "--output_dir", str(self.data_dir),
            "--caption_style", style,
            "--save_dataset",
            "--save_images"
        ]
        
        # Add optional parameters
        if caption_config.get("load_in_4bit", False):
            cmd.append("--load_in_4bit")
        
        if "max_new_tokens" in caption_config:
            cmd.extend(["--max_new_tokens", str(caption_config["max_new_tokens"])])
        
        if "temperature" in caption_config:
            cmd.extend(["--temperature", str(caption_config["temperature"])])
        
        success, output = self._run_command(cmd)
        if not success:
            return False
        
        self._mark_step_complete(step_name)
        return True
    
    def step_4_train_models(self) -> bool:
        """Step 4: Train diffusion models."""
        step_name = "train_models"
        if step_name in self.state["completed_steps"]:
            logger.info(f"⏭️ Skipping {step_name} (already completed)")
            return True
        
        self._mark_step_start(step_name)
        
        training_config = self.config.get("training", {})
        models_to_train = training_config.get("models", ["stable_diffusion"])
        
        for model_type in models_to_train:
            logger.info(f"🎯 Training {model_type} model...")
            
            # Get config file for this model type
            if model_type == "stable_diffusion":
                config_file = "config/training_configs/stable_diffusion_config.yaml"
            elif model_type == "mitsua":
                config_file = "config/training_configs/mitsua_config.yaml"
            else:
                logger.error(f"Unknown model type: {model_type}")
                return False
            
            # Update config with custom output directory
            with open(config_file, 'r') as f:
                model_config = yaml.safe_load(f)
            
            # Update paths
            model_output_dir = self.models_dir / f"{model_type}_model"
            model_config["training"]["output_dir"] = str(model_output_dir)
            model_config["logging"]["logging_dir"] = str(self.logs_dir / model_type)
            
            # Update dataset path if we have processed data
            processed_dataset_path = self.data_dir / "icrc_with_captions"
            if processed_dataset_path.exists():
                model_config["data"]["dataset_path"] = str(processed_dataset_path)
            
            # Save updated config
            temp_config_file = self.output_dir / f"{model_type}_config.yaml"
            with open(temp_config_file, 'w') as f:
                yaml.dump(model_config, f, default_flow_style=False)
            
            # Run training
            cmd = [
                sys.executable, "scripts/run_training.py",
                "--config", str(temp_config_file),
                "--model_type", model_type
            ]
            
            # Add training overrides
            if "epochs" in training_config:
                cmd.extend(["--epochs", str(training_config["epochs"])])
            
            if "batch_size" in training_config:
                cmd.extend(["--batch_size", str(training_config["batch_size"])])
            
            if "learning_rate" in training_config:
                cmd.extend(["--learning_rate", str(training_config["learning_rate"])])
            
            success, output = self._run_command(cmd)
            if not success:
                logger.error(f"Training failed for {model_type}")
                return False
            
            logger.info(f"✅ {model_type} training completed")
        
        self._mark_step_complete(step_name)
        return True
    
    def step_5_setup_inference(self) -> bool:
        """Step 5: Setup inference pipelines."""
        step_name = "setup_inference"
        if step_name in self.state["completed_steps"]:
            logger.info(f"⏭️ Skipping {step_name} (already completed)")
            return True
        
        self._mark_step_start(step_name)
        
        logger.info("🔧 Setting up inference pipelines...")
        
        # Find trained models
        model_dirs = list(self.models_dir.glob("*_model"))
        
        if not model_dirs:
            logger.error("No trained models found")
            return False
        
        # Create inference scripts for each model
        for model_dir in model_dirs:
            model_name = model_dir.name.replace("_model", "")
            final_model_path = model_dir / "final_model"
            
            if not final_model_path.exists():
                logger.warning(f"Final model not found for {model_name}")
                continue
            
            # Create inference script
            script_content = f"""#!/bin/bash
# Inference script for {model_name} model

python scripts/run_inference.py \\
    --model_path "{final_model_path}" \\
    --output_dir "{self.inference_dir}/{model_name}_outputs" \\
    "$@"
"""
            
            script_path = self.inference_dir / f"inference_{model_name}.sh"
            with open(script_path, 'w') as f:
                f.write(script_content)
            
            # Make executable
            script_path.chmod(0o755)
            
            # Create Gradio launch script
            gradio_script = f"""#!/bin/bash
# Gradio interface for {model_name} model

python inference/gradio_app.py \\
    --model_path "{final_model_path}" \\
    --port 7860 \\
    --share \\
    "$@"
"""
            
            gradio_script_path = self.inference_dir / f"gradio_{model_name}.sh"
            with open(gradio_script_path, 'w') as f:
                f.write(gradio_script)
            
            gradio_script_path.chmod(0o755)
            
            logger.info(f"✅ Inference setup completed for {model_name}")
        
        # Create master inference script
        master_script = f"""#!/bin/bash
# Master inference script - launches Gradio interface for the first available model

SCRIPT_DIR="$( cd "$( dirname "${{BASH_SOURCE[0]}}" )" &> /dev/null && pwd )"

# Find the first available Gradio script
GRADIO_SCRIPT=$(find "$SCRIPT_DIR" -name "gradio_*.sh" | head -1)

if [ -z "$GRADIO_SCRIPT" ]; then
    echo "No trained models found for inference"
    exit 1
fi

echo "Launching inference interface..."
exec "$GRADIO_SCRIPT" "$@"
"""
        
        master_script_path = self.inference_dir / "launch_interface.sh"
        with open(master_script_path, 'w') as f:
            f.write(master_script)
        
        master_script_path.chmod(0o755)
        
        self._mark_step_complete(step_name)
        return True
    
    def step_6_generate_report(self) -> bool:
        """Step 6: Generate final report."""
        step_name = "generate_report"
        if step_name in self.state["completed_steps"]:
            logger.info(f"⏭️ Skipping {step_name} (already completed)")
            return True
        
        self._mark_step_start(step_name)
        
        logger.info("📋 Generating pipeline report...")
        
        # Collect information
        report = {
            "pipeline_summary": {
                "start_time": self.state["start_time"],
                "completion_time": datetime.now().isoformat(),
                "completed_steps": self.state["completed_steps"],
                "total_duration": None,
                "errors": self.state["errors"]
            },
            "configuration": self.config,
            "outputs": {
                "data_directory": str(self.data_dir),
                "models_directory": str(self.models_dir),
                "inference_directory": str(self.inference_dir),
                "logs_directory": str(self.logs_dir)
            },
            "trained_models": [],
            "inference_commands": []
        }
        
        # Calculate duration
        if self.state["start_time"]:
            start_time = datetime.fromisoformat(self.state["start_time"])
            end_time = datetime.now()
            duration = end_time - start_time
            report["pipeline_summary"]["total_duration"] = str(duration)
        
        # Find trained models
        for model_dir in self.models_dir.glob("*_model"):
            model_info = {
                "name": model_dir.name.replace("_model", ""),
                "path": str(model_dir),
                "final_model_path": str(model_dir / "final_model"),
                "exists": (model_dir / "final_model").exists()
            }
            report["trained_models"].append(model_info)
        
        # Find inference scripts
        for script in self.inference_dir.glob("*.sh"):
            report["inference_commands"].append(str(script))
        
        # Save report
        report_path = self.output_dir / "pipeline_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Create human-readable summary
        summary_lines = [
            "# Diffusion Fine-tuning Pipeline Report",
            "",
            f"**Start Time:** {report['pipeline_summary']['start_time']}",
            f"**Completion Time:** {report['pipeline_summary']['completion_time']}",
            f"**Total Duration:** {report['pipeline_summary']['total_duration']}",
            "",
            "## Completed Steps",
            "",
        ]
        
        for step in report["pipeline_summary"]["completed_steps"]:
            summary_lines.append(f"- ✅ {step}")
        
        if report["pipeline_summary"]["errors"]:
            summary_lines.extend([
                "",
                "## Errors",
                "",
            ])
            for error in report["pipeline_summary"]["errors"]:
                summary_lines.append(f"- ❌ {error['step']}: {error['error']}")
        
        summary_lines.extend([
            "",
            "## Trained Models",
            "",
        ])
        
        for model in report["trained_models"]:
            status = "✅" if model["exists"] else "❌"
            summary_lines.append(f"- {status} {model['name']}: `{model['final_model_path']}`")
        
        summary_lines.extend([
            "",
            "## Quick Start",
            "",
            "### Launch Web Interface",
            "```bash",
            f"cd {self.output_dir}",
            "./inference/launch_interface.sh",
            "```",
            "",
            "### Command Line Inference",
            "```bash",
            f"cd {self.output_dir}",
            "./inference/inference_*.sh --prompt 'Your prompt here'",
            "```",
            "",
            "## Directory Structure",
            "",
            f"- **Data:** `{self.data_dir}`",
            f"- **Models:** `{self.models_dir}`",
            f"- **Inference:** `{self.inference_dir}`",
            f"- **Logs:** `{self.logs_dir}`",
        ])
        
        summary_path = self.output_dir / "README.md"
        with open(summary_path, 'w') as f:
            f.write("\n".join(summary_lines))
        
        logger.info(f"📋 Report generated: {report_path}")
        logger.info(f"📋 Summary created: {summary_path}")
        
        self._mark_step_complete(step_name)
        return True
    
    def run_pipeline(self, steps: Optional[List[str]] = None) -> bool:
        """Run the complete pipeline or specific steps."""
        
        all_steps = [
            ("setup_environment", self.step_1_setup_environment),
            ("prepare_data", self.step_2_prepare_data),
            ("generate_captions", self.step_3_generate_captions),
            ("train_models", self.step_4_train_models),
            ("setup_inference", self.step_5_setup_inference),
            ("generate_report", self.step_6_generate_report),
        ]
        
        # Filter steps if specific ones requested
        if steps:
            all_steps = [(name, func) for name, func in all_steps if name in steps]
        
        logger.info(f"🚀 Running pipeline with {len(all_steps)} steps")
        
        for step_name, step_func in all_steps:
            logger.info(f"📍 Processing step: {step_name}")
            
            try:
                success = step_func()
                if not success:
                    logger.error(f"❌ Step failed: {step_name}")
                    return False
            except Exception as e:
                logger.error(f"❌ Step crashed: {step_name} - {e}")
                self.state["errors"].append({
                    "step": step_name,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
                self._save_state()
                return False
        
        logger.info("🎉 Pipeline completed successfully!")
        return True

def main():
    parser = argparse.ArgumentParser(description="Run the complete diffusion fine-tuning pipeline")
    
    parser.add_argument("--config", type=str, required=True, help="Pipeline configuration YAML file")
    parser.add_argument("--output_dir", type=str, default="./pipeline_output", help="Output directory")
    parser.add_argument("--steps", type=str, nargs="+", help="Specific steps to run")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--dry_run", action="store_true", help="Validate configuration only")
    
    args = parser.parse_args()
    
    # Validate config file
    if not os.path.exists(args.config):
        logger.error(f"Configuration file not found: {args.config}")
        sys.exit(1)
    
    try:
        # Create orchestrator
        orchestrator = PipelineOrchestrator(args.config, args.output_dir)
        
        if args.dry_run:
            logger.info("✅ Configuration validated. Pipeline ready to run.")
            return
        
        # Run pipeline
        success = orchestrator.run_pipeline(args.steps)
        
        if success:
            logger.info("🎉 Pipeline completed successfully!")
            logger.info(f"📁 Results available in: {args.output_dir}")
            logger.info(f"🚀 Launch interface: {args.output_dir}/inference/launch_interface.sh")
        else:
            logger.error("❌ Pipeline failed. Check logs for details.")
            sys.exit(1)
    
    except Exception as e:
        logger.error(f"Pipeline crashed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

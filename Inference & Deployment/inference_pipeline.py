"""
Inference Pipeline for Fine-tuned Diffusion Models
Provides easy interface for generating images with trained models
"""

import os
import json
import torch
from typing import List, Optional, Dict, Union, Tuple
from pathlib import Path

import numpy as np
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
    DDIMScheduler
)
from peft import PeftModel
import gradio as gr

class InferencePipeline:
    """
    Unified inference pipeline for multiple trained diffusion models
    """
    
    def __init__(
        self,
        config_path: str = "./models/inference_config.json",
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config_path = config_path
        self.config = self.load_config()
        
        # Initialize model storage
        self.models = {}
        self.current_model = None
        
        print(f"🚀 Inference Pipeline initialized on {self.device}")
        print(f"Available models: {list(self.config['models'].keys())}")
    
    def load_config(self) -> Dict:
        """Load inference configuration"""
        try:
            with open(self.config_path, 'r') as f:
                config = json.load(f)
            return config
        except FileNotFoundError:
            print(f"⚠️ Config file not found: {self.config_path}")
            return self.get_default_config()
        except Exception as e:
            print(f"❌ Error loading config: {e}")
            return self.get_default_config()
    
    def get_default_config(self) -> Dict:
        """Get default configuration if config file is missing"""
        return {
            "models": {
                "stable_diffusion": {
                    "path": "./models/sd_finetuned",
                    "type": "stable_diffusion",
                    "resolution": 1024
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
    
    def load_model(self, model_name: str) -> bool:
        """Load a specific model"""
        if model_name in self.models:
            self.current_model = model_name
            print(f"✅ Switched to {model_name}")
            return True
        
        if model_name not in self.config["models"]:
            print(f"❌ Model {model_name} not found in config")
            return False
        
        model_config = self.config["models"][model_name]
        model_path = model_config["path"]
        
        try:
            print(f"🔄 Loading {model_name} from {model_path}...")
            
            # Check if model exists
            if not os.path.exists(model_path):
                print(f"❌ Model path does not exist: {model_path}")
                return False
            
            # Load the model based on type
            if model_config["type"] in ["stable_diffusion", "mitsua"]:
                pipeline = self.load_diffusion_model(model_path, model_config)
            else:
                print(f"❌ Unknown model type: {model_config['type']}")
                return False
            
            if pipeline is None:
                return False
            
            # Store the model
            self.models[model_name] = {
                "pipeline": pipeline,
                "config": model_config
            }
            
            self.current_model = model_name
            print(f"✅ {model_name} loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading {model_name}: {e}")
            return False
    
    def load_diffusion_model(self, model_path: str, model_config: Dict):
        """Load a diffusion model (Stable Diffusion or Mitsua)"""
        try:
            # Check if it's a LoRA model or full model
            if os.path.exists(os.path.join(model_path, "adapter_config.json")):
                # LoRA model - need to load base model and apply LoRA
                return self.load_lora_model(model_path, model_config)
            else:
                # Full model
                return self.load_full_model(model_path, model_config)
        except Exception as e:
            print(f"Error loading diffusion model: {e}")
            return None
    
    def load_lora_model(self, lora_path: str, model_config: Dict):
        """Load LoRA fine-tuned model"""
        try:
            # Determine base model
            if model_config["type"] == "stable_diffusion":
                base_model = "stabilityai/stable-diffusion-xl-base-1.0"
            elif model_config["type"] == "mitsua":
                base_model = "Mitsua/mitsua-diffusion-one"
            else:
                base_model = "runwayml/stable-diffusion-v1-5"
            
            print(f"Loading base model: {base_model}")
            
            # Load base pipeline
            pipeline = StableDiffusionPipeline.from_pretrained(
                base_model,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            # Load and apply LoRA weights
            print(f"Applying LoRA weights from: {lora_path}")
            pipeline.unet = PeftModel.from_pretrained(pipeline.unet, lora_path)
            
            # Move to device
            pipeline = pipeline.to(self.device)
            
            # Enable memory efficient attention
            if hasattr(pipeline.unet, "enable_memory_efficient_attention"):
                pipeline.unet.enable_memory_efficient_attention()
            
            return pipeline
            
        except Exception as e:
            print(f"Error loading LoRA model: {e}")
            return None
    
    def load_full_model(self, model_path: str, model_config: Dict):
        """Load full fine-tuned model"""
        try:
            pipeline = StableDiffusionPipeline.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            # Move to device
            pipeline = pipeline.to(self.device)
            
            # Enable memory efficient attention
            if hasattr(pipeline.unet, "enable_memory_efficient_attention"):
                pipeline.unet.enable_memory_efficient_attention()
            
            return pipeline
            
        except Exception as e:
            print(f"Error loading full model: {e}")
            return None
    
    def generate_image(
        self,
        prompt: str,
        model_name: Optional[str] = None,
        negative_prompt: str = "",
        width: Optional[int] = None,
        height: Optional[int] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
        scheduler: str = "euler"
    ) -> List[Image.Image]:
        """Generate images using the specified model"""
        
        # Use current model if none specified
        if model_name is None:
            model_name = self.current_model
        
        if model_name is None:
            raise ValueError("No model loaded. Please load a model first.")
        
        # Load model if not already loaded
        if model_name not in self.models:
            if not self.load_model(model_name):
                raise ValueError(f"Failed to load model: {model_name}")
        
        # Get model and config
        model_info = self.models[model_name]
        pipeline = model_info["pipeline"]
        model_config = model_info["config"]
        
        # Set dimensions
        if width is None or height is None:
            default_resolution = model_config.get("resolution", 512)
            width = width or default_resolution
            height = height or default_resolution
        
        # Set scheduler
        self.set_scheduler(pipeline, scheduler)
        
        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        # Generate images
        try:
            print(f"🎨 Generating {num_images_per_prompt} image(s) with {model_name}")
            print(f"Prompt: {prompt}")
            print(f"Size: {width}x{height}, Steps: {num_inference_steps}, Guidance: {guidance_scale}")
            
            with torch.autocast(self.device):
                result = pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt if negative_prompt else None,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    num_images_per_prompt=num_images_per_prompt
                )
            
            images = result.images
            print(f"✅ Generated {len(images)} image(s)")
            
            return images
            
        except Exception as e:
            print(f"❌ Error generating image: {e}")
            raise
    
    def set_scheduler(self, pipeline, scheduler_name: str):
        """Set the scheduler for the pipeline"""
        scheduler_map = {
            "euler": EulerDiscreteScheduler,
            "dpm": DPMSolverMultistepScheduler,
            "ddim": DDIMScheduler
        }
        
        if scheduler_name in scheduler_map:
            scheduler_class = scheduler_map[scheduler_name]
            pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config)
    
    def batch_generate(
        self,
        prompts: List[str],
        model_name: Optional[str] = None,
        **generation_kwargs
    ) -> List[List[Image.Image]]:
        """Generate images for multiple prompts"""
        results = []
        
        for i, prompt in enumerate(prompts):
            print(f"Processing prompt {i+1}/{len(prompts)}: {prompt[:50]}...")
            
            try:
                images = self.generate_image(prompt, model_name, **generation_kwargs)
                results.append(images)
            except Exception as e:
                print(f"Error with prompt {i+1}: {e}")
                results.append([])
        
        return results
    
    def compare_models(
        self,
        prompt: str,
        models: Optional[List[str]] = None,
        **generation_kwargs
    ) -> Dict[str, List[Image.Image]]:
        """Generate the same prompt with different models for comparison"""
        if models is None:
            models = list(self.config["models"].keys())
        
        results = {}
        
        for model_name in models:
            if model_name in self.config["models"]:
                try:
                    print(f"Generating with {model_name}...")
                    images = self.generate_image(prompt, model_name, **generation_kwargs)
                    results[model_name] = images
                except Exception as e:
                    print(f"Error with {model_name}: {e}")
                    results[model_name] = []
        
        return results
    
    def get_available_models(self) -> List[str]:
        """Get list of available models"""
        return list(self.config["models"].keys())
    
    def get_model_info(self, model_name: str) -> Dict:
        """Get information about a specific model"""
        if model_name in self.config["models"]:
            return self.config["models"][model_name]
        return {}

class GradioInterface:
    """
    Gradio web interface for the inference pipeline
    """
    
    def __init__(self, inference_pipeline: InferencePipeline):
        self.pipeline = inference_pipeline
    
    def create_interface(self):
        """Create Gradio interface"""
        
        def generate_wrapper(
            prompt, negative_prompt, model_name, width, height,
            num_steps, guidance_scale, seed, scheduler
        ):
            try:
                # Handle seed
                if seed == -1:
                    seed = None
                
                images = self.pipeline.generate_image(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    model_name=model_name,
                    width=width,
                    height=height,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    seed=seed,
                    scheduler=scheduler
                )
                
                return images[0] if images else None
                
            except Exception as e:
                return f"Error: {str(e)}"
        
        def compare_wrapper(prompt, negative_prompt, width, height, num_steps, guidance_scale, seed):
            try:
                if seed == -1:
                    seed = None
                
                results = self.pipeline.compare_models(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_steps,
                    guidance_scale=guidance_scale,
                    seed=seed
                )
                
                # Return first image from each model
                comparison_images = []
                model_names = []
                
                for model_name, images in results.items():
                    if images:
                        comparison_images.append(images[0])
                        model_names.append(model_name)
                
                return comparison_images, f"Models: {', '.join(model_names)}"
                
            except Exception as e:
                return [], f"Error: {str(e)}"
        
        # Get available models
        available_models = self.pipeline.get_available_models()
        
        with gr.Blocks(title="Fine-tuned Diffusion Models") as interface:
            gr.Markdown("# Fine-tuned Diffusion Models Inference")
            gr.Markdown("Generate images using your fine-tuned Stable Diffusion and Mitsua models")
            
            with gr.Tab("Single Generation"):
                with gr.Row():
                    with gr.Column():
                        prompt_input = gr.Textbox(
                            label="Prompt",
                            placeholder="Describe the image you want to generate...",
                            lines=3
                        )
                        negative_prompt_input = gr.Textbox(
                            label="Negative Prompt",
                            placeholder="What you don't want in the image...",
                            lines=2
                        )
                        
                        model_dropdown = gr.Dropdown(
                            choices=available_models,
                            value=available_models[0] if available_models else None,
                            label="Model"
                        )
                        
                        with gr.Row():
                            width_slider = gr.Slider(256, 1024, 512, step=64, label="Width")
                            height_slider = gr.Slider(256, 1024, 512, step=64, label="Height")
                        
                        with gr.Row():
                            steps_slider = gr.Slider(10, 50, 20, step=1, label="Inference Steps")
                            guidance_slider = gr.Slider(1.0, 20.0, 7.5, step=0.1, label="Guidance Scale")
                        
                        with gr.Row():
                            seed_input = gr.Number(value=-1, label="Seed (-1 for random)")
                            scheduler_dropdown = gr.Dropdown(
                                choices=["euler", "dpm", "ddim"],
                                value="euler",
                                label="Scheduler"
                            )
                        
                        generate_btn = gr.Button("Generate", variant="primary")
                    
                    with gr.Column():
                        output_image = gr.Image(label="Generated Image")
                
                generate_btn.click(
                    fn=generate_wrapper,
                    inputs=[
                        prompt_input, negative_prompt_input, model_dropdown,
                        width_slider, height_slider, steps_slider, guidance_slider,
                        seed_input, scheduler_dropdown
                    ],
                    outputs=output_image
                )
            
            with gr.Tab("Model Comparison"):
                with gr.Row():
                    with gr.Column():
                        compare_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="Prompt to compare across models...",
                            lines=3
                        )
                        compare_negative = gr.Textbox(
                            label="Negative Prompt",
                            lines=2
                        )
                        
                        with gr.Row():
                            compare_width = gr.Slider(256, 1024, 512, step=64, label="Width")
                            compare_height = gr.Slider(256, 1024, 512, step=64, label="Height")
                        
                        with gr.Row():
                            compare_steps = gr.Slider(10, 50, 20, step=1, label="Steps")
                            compare_guidance = gr.Slider(1.0, 20.0, 7.5, step=0.1, label="Guidance")
                        
                        compare_seed = gr.Number(value=-1, label="Seed (-1 for random)")
                        compare_btn = gr.Button("Compare Models", variant="primary")
                    
                    with gr.Column():
                        comparison_gallery = gr.Gallery(label="Model Comparison")
                        comparison_info = gr.Textbox(label="Model Info", interactive=False)
                
                compare_btn.click(
                    fn=compare_wrapper,
                    inputs=[
                        compare_prompt, compare_negative, compare_width, compare_height,
                        compare_steps, compare_guidance, compare_seed
                    ],
                    outputs=[comparison_gallery, comparison_info]
                )
            
            # Examples
            gr.Markdown("## Example Prompts")
            examples = [
                "A beautiful landscape painting in the style of your dataset",
                "A modern building with glass windows, architectural photography",
                "A person walking in a park, golden hour lighting",
                "Abstract art with vibrant colors and geometric shapes"
            ]
            
            for example in examples:
                gr.Examples(
                    examples=[[example]],
                    inputs=[prompt_input],
                    label=f"Example: {example[:30]}..."
                )
        
        return interface
    
    def launch(self, **kwargs):
        """Launch the Gradio interface"""
        interface = self.create_interface()
        return interface.launch(**kwargs)

def main():
    """Main function for inference"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Diffusion Model Inference")
    parser.add_argument("--config", type=str, default="./models/inference_config.json")
    parser.add_argument("--model", type=str, help="Model to load initially")
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio interface")
    parser.add_argument("--port", type=int, default=7860, help="Gradio port")
    parser.add_argument("--share", action="store_true", help="Share Gradio interface")
    
    # Generation arguments
    parser.add_argument("--prompt", type=str, help="Prompt for image generation")
    parser.add_argument("--output", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--num_images", type=int, default=1, help="Number of images to generate")
    
    args = parser.parse_args()
    
    # Create inference pipeline
    pipeline = InferencePipeline(config_path=args.config)
    
    # Load initial model
    if args.model:
        pipeline.load_model(args.model)
    
    if args.gradio:
        # Launch Gradio interface
        interface = GradioInterface(pipeline)
        interface.launch(server_port=args.port, share=args.share)
    
    elif args.prompt:
        # Generate image from command line
        if not pipeline.current_model:
            # Load first available model
            available_models = pipeline.get_available_models()
            if available_models:
                pipeline.load_model(available_models[0])
            else:
                print("❌ No models available")
                return
        
        # Generate images
        images = pipeline.generate_image(
            prompt=args.prompt,
            num_images_per_prompt=args.num_images
        )
        
        # Save images
        os.makedirs(args.output, exist_ok=True)
        for i, image in enumerate(images):
            output_path = os.path.join(args.output, f"generated_{i+1}.png")
            image.save(output_path)
            print(f"💾 Saved: {output_path}")
    
    else:
        print("Use --gradio for web interface or --prompt for CLI generation")

if __name__ == "__main__":
    main()

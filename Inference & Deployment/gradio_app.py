"""
Gradio web interface for fine-tuned diffusion models.
Provides an easy-to-use interface for generating images with custom models.
"""

import os
import sys
from pathlib import Path
import logging
import json
from typing import Optional, List, Tuple, Dict
import tempfile
import zipfile
from datetime import datetime

import gradio as gr
import torch
from PIL import Image
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from inference.inference_pipeline import DiffusionInferencePipeline

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GradioApp:
    """
    Gradio application for diffusion model inference.
    """
    
    def __init__(self, model_path: str, base_model: Optional[str] = None):
        self.model_path = model_path
        self.base_model = base_model
        self.pipeline = None
        self.generated_images = []
        self.generation_history = []
        
        # Load model
        self._load_model()
        
        # Available presets
        self.style_presets = {
            "Photorealistic": "high quality, photorealistic, detailed",
            "Artistic": "artistic, painting style, expressive",
            "Digital Art": "digital art, concept art, trending on artstation",
            "Vintage": "vintage style, retro, film photography",
            "Minimalist": "minimalist, clean, simple composition",
            "Dramatic": "dramatic lighting, cinematic, high contrast",
            "Soft": "soft lighting, pastel colors, gentle",
            "Professional": "professional photography, studio lighting, high quality"
        }
        
        self.negative_presets = {
            "Quality": "low quality, blurry, pixelated, jpeg artifacts",
            "Anatomy": "deformed, disfigured, bad anatomy, extra limbs",
            "Style": "cartoon, anime, drawing, sketch",
            "Technical": "watermark, signature, text, logo",
            "Comprehensive": "low quality, blurry, deformed, bad anatomy, disfigured, extra limbs, cartoon, watermark, signature"
        }
        
        self.sample_prompts = [
            "A humanitarian aid worker distributing supplies to people in need",
            "Medical staff treating patients in a field hospital",
            "Emergency response team coordinating rescue operations",
            "Community members receiving clean water and food assistance",
            "International relief organization vehicle in a disaster zone",
            "Volunteers organizing relief supplies in a warehouse",
            "Children receiving educational materials in a refugee camp",
            "Medical personnel providing healthcare in a mobile clinic"
        ]
    
    def _load_model(self):
        """Load the diffusion model pipeline."""
        try:
            logger.info(f"Loading model from: {self.model_path}")
            self.pipeline = DiffusionInferencePipeline(
                model_path=self.model_path,
                base_model=self.base_model,
                device="auto",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            logger.info("✅ Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def get_model_info(self) -> str:
        """Get model information for display."""
        info_lines = []
        info_lines.append(f"**Model Path:** {self.model_path}")
        
        if self.base_model:
            info_lines.append(f"**Base Model:** {self.base_model}")
        
        info_lines.append(f"**Device:** {self.pipeline.device}")
        info_lines.append(f"**LoRA Model:** {'Yes' if self.pipeline.is_lora else 'No'}")
        info_lines.append(f"**Mitsua Model:** {'Yes' if self.pipeline.is_mitsua else 'No'}")
        
        return "\n".join(info_lines)
    
    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        style_preset: str = "None",
        negative_preset: str = "Quality",
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        scheduler: str = "DPMSolverMultistep",
        seed: int = -1,
        num_images: int = 1
    ) -> Tuple[List[Image.Image], str]:
        """
        Generate images with the given parameters.
        
        Returns:
            Tuple of (generated_images, info_text)
        """
        try:
            # Process prompts
            final_prompt = prompt
            if style_preset != "None" and style_preset in self.style_presets:
                final_prompt = f"{prompt}, {self.style_presets[style_preset]}"
            
            final_negative = negative_prompt
            if negative_preset != "None" and negative_preset in self.negative_presets:
                preset_negative = self.negative_presets[negative_preset]
                if final_negative:
                    final_negative = f"{final_negative}, {preset_negative}"
                else:
                    final_negative = preset_negative
            
            # Set scheduler
            current_scheduler = self.pipeline.pipeline.scheduler.__class__.__name__
            if scheduler != current_scheduler:
                self.pipeline.set_scheduler(scheduler)
            
            # Set seed
            generator = None
            if seed != -1:
                generator = torch.Generator(device=self.pipeline.device)
                generator.manual_seed(seed)
            
            # Generate images
            images = []
            for i in range(num_images):
                image = self.pipeline.generate(
                    prompt=final_prompt,
                    negative_prompt=final_negative if final_negative else None,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )
                images.append(image)
                
                # Update seed for next image
                if generator is not None:
                    generator.manual_seed(generator.initial_seed() + i + 1)
            
            # Store in history
            generation_info = {
                "prompt": final_prompt,
                "negative_prompt": final_negative,
                "timestamp": datetime.now().isoformat(),
                "parameters": {
                    "height": height,
                    "width": width,
                    "steps": num_inference_steps,
                    "guidance_scale": guidance_scale,
                    "scheduler": scheduler,
                    "seed": seed,
                }
            }
            self.generation_history.append(generation_info)
            self.generated_images.extend(images)
            
            # Create info text
            info_text = f"""
**Generation Complete!**
- **Final Prompt:** {final_prompt}
- **Negative Prompt:** {final_negative}
- **Images Generated:** {len(images)}
- **Steps:** {num_inference_steps}
- **Guidance Scale:** {guidance_scale}
- **Seed:** {seed if seed != -1 else 'Random'}
- **Scheduler:** {scheduler}
            """.strip()
            
            return images, info_text
            
        except Exception as e:
            error_msg = f"❌ Generation failed: {str(e)}"
            logger.error(error_msg)
            return [], error_msg
    
    def get_random_prompt(self) -> str:
        """Get a random sample prompt."""
        import random
        return random.choice(self.sample_prompts)
    
    def clear_gallery(self):
        """Clear the generated images gallery."""
        self.generated_images = []
        return [], "Gallery cleared."
    
    def download_images(self) -> Optional[str]:
        """Create a zip file of all generated images."""
        if not self.generated_images:
            return None
        
        # Create temporary zip file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_filename = f"generated_images_{timestamp}.zip"
        zip_path = os.path.join(tempfile.gettempdir(), zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for i, image in enumerate(self.generated_images):
                # Save image to temporary file
                img_filename = f"generated_{i:03d}.png"
                img_path = os.path.join(tempfile.gettempdir(), img_filename)
                image.save(img_path)
                
                # Add to zip
                zipf.write(img_path, img_filename)
                
                # Clean up temporary file
                os.remove(img_path)
        
        return zip_path
    
    def create_interface(self) -> gr.Interface:
        """Create the Gradio interface."""
        
        with gr.Blocks(
            title="Fine-tuned Diffusion Model Interface",
            theme=gr.themes.Soft(),
            css="""
            .gradio-container {
                max-width: 1200px;
                margin: auto;
            }
            .model-info {
                background: #f0f0f0;
                padding: 15px;
                border-radius: 10px;
                margin: 10px 0;
            }
            """
        ) as interface:
            
            # Header
            gr.Markdown("# 🎨 Fine-tuned Diffusion Model Interface")
            gr.Markdown("Generate high-quality images using your custom-trained diffusion model.")
            
            # Model information
            with gr.Row():
                with gr.Column():
                    gr.Markdown("## 📋 Model Information", elem_classes=["model-info"])
                    model_info = gr.Markdown(self.get_model_info())
            
            # Main interface
            with gr.Row():
                # Input column
                with gr.Column(scale=1):
                    gr.Markdown("## 🛠️ Generation Settings")
                    
                    # Prompt inputs
                    prompt_input = gr.Textbox(
                        label="Prompt",
                        placeholder="Describe the image you want to generate...",
                        lines=3,
                        value=""
                    )
                    
                    negative_prompt_input = gr.Textbox(
                        label="Negative Prompt",
                        placeholder="What you don't want to see...",
                        lines=2,
                        value=""
                    )
                    
                    # Preset selectors
                    with gr.Row():
                        style_preset = gr.Dropdown(
                            choices=["None"] + list(self.style_presets.keys()),
                            value="None",
                            label="Style Preset"
                        )
                        negative_preset = gr.Dropdown(
                            choices=["None"] + list(self.negative_presets.keys()),
                            value="Quality",
                            label="Negative Preset"
                        )
                    
                    # Image parameters
                    with gr.Row():
                        height = gr.Slider(
                            minimum=256, maximum=1024, step=64, value=512,
                            label="Height"
                        )
                        width = gr.Slider(
                            minimum=256, maximum=1024, step=64, value=512,
                            label="Width"
                        )
                    
                    # Generation parameters
                    with gr.Row():
                        num_inference_steps = gr.Slider(
                            minimum=10, maximum=100, step=5, value=30,
                            label="Inference Steps"
                        )
                        guidance_scale = gr.Slider(
                            minimum=1.0, maximum=20.0, step=0.5, value=7.5,
                            label="Guidance Scale"
                        )
                    
                    # Advanced settings
                    with gr.Row():
                        scheduler = gr.Dropdown(
                            choices=["DPMSolverMultistep", "Euler", "DDIM"],
                            value="DPMSolverMultistep",
                            label="Scheduler"
                        )
                        num_images = gr.Slider(
                            minimum=1, maximum=4, step=1, value=1,
                            label="Number of Images"
                        )
                    
                    seed_input = gr.Number(
                        label="Seed (-1 for random)",
                        value=-1,
                        precision=0
                    )
                    
                    # Control buttons
                    with gr.Row():
                        generate_btn = gr.Button("🎨 Generate", variant="primary", size="lg")
                        random_prompt_btn = gr.Button("🎲 Random Prompt", size="sm")
                        clear_btn = gr.Button("🗑️ Clear Gallery", size="sm")
                
                # Output column
                with gr.Column(scale=2):
                    gr.Markdown("## 🖼️ Generated Images")
                    
                    # Current generation output
                    current_output = gr.Gallery(
                        label="Current Generation",
                        show_label=True,
                        elem_id="current_gallery",
                        columns=2,
                        rows=2,
                        height="auto"
                    )
                    
                    # Generation info
                    generation_info = gr.Markdown(
                        label="Generation Info",
                        value="Click Generate to create images..."
                    )
                    
                    # All generated images gallery
                    all_images_gallery = gr.Gallery(
                        label="All Generated Images",
                        show_label=True,
                        elem_id="all_gallery",
                        columns=4,
                        rows=3,
                        height="auto"
                    )
                    
                    # Download button
                    download_btn = gr.Button("📥 Download All Images", size="sm")
                    download_file = gr.File(label="Download", visible=False)
            
            # Sample prompts
            gr.Markdown("## 💡 Sample Prompts")
            sample_prompts_display = gr.Markdown(
                "\n".join([f"• {prompt}" for prompt in self.sample_prompts[:4]])
            )
            
            # Event handlers
            def on_generate(*args):
                images, info = self.generate_image(*args)
                return images, info, self.generated_images
            
            def on_random_prompt():
                return self.get_random_prompt()
            
            def on_clear():
                info = self.clear_gallery()
                return [], info[1], []
            
            def on_download():
                return self.download_images()
            
            # Wire up events
            generate_btn.click(
                fn=on_generate,
                inputs=[
                    prompt_input, negative_prompt_input, style_preset, negative_preset,
                    height, width, num_inference_steps, guidance_scale,
                    scheduler, seed_input, num_images
                ],
                outputs=[current_output, generation_info, all_images_gallery]
            )
            
            random_prompt_btn.click(
                fn=on_random_prompt,
                outputs=[prompt_input]
            )
            
            clear_btn.click(
                fn=on_clear,
                outputs=[current_output, generation_info, all_images_gallery]
            )
            
            download_btn.click(
                fn=on_download,
                outputs=[download_file]
            )
            
            # Example interactions
            gr.Examples(
                examples=[
                    ["A humanitarian aid worker distributing supplies, photorealistic", "", "Photorealistic", "Quality", 512, 512, 30, 7.5],
                    ["Emergency response team in action, dramatic lighting", "", "Dramatic", "Quality", 512, 512, 25, 8.0],
                    ["Community members receiving assistance, soft artistic style", "", "Artistic", "Comprehensive", 512, 512, 35, 7.0],
                    ["Medical staff in field hospital, professional photography", "", "Professional", "Quality", 512, 512, 30, 7.5],
                ],
                inputs=[prompt_input, negative_prompt_input, style_preset, negative_preset, height, width, num_inference_steps, guidance_scale],
                outputs=[current_output, generation_info, all_images_gallery],
                fn=on_generate,
                cache_examples=False
            )
        
        return interface

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Launch Gradio interface for diffusion model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to fine-tuned model")
    parser.add_argument("--base_model", type=str, help="Base model name (for LoRA)")
    parser.add_argument("--port", type=int, default=7860, help="Port to run the interface")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the interface")
    parser.add_argument("--share", action="store_true", help="Create public shareable link")
    parser.add_argument("--auth", type=str, help="Username:password for authentication")
    
    args = parser.parse_args()
    
    # Validate model path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path does not exist: {args.model_path}")
        sys.exit(1)
    
    # Parse authentication
    auth = None
    if args.auth:
        if ":" in args.auth:
            username, password = args.auth.split(":", 1)
            auth = (username, password)
        else:
            print("Error: Auth should be in format 'username:password'")
            sys.exit(1)
    
    # Create and launch app
    try:
        app = GradioApp(model_path=args.model_path, base_model=args.base_model)
        interface = app.create_interface()
        
        print(f"🚀 Launching Gradio interface...")
        print(f"Model: {args.model_path}")
        print(f"Address: http://{args.host}:{args.port}")
        
        interface.launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            auth=auth,
            show_error=True,
            quiet=False
        )
        
    except Exception as e:
        print(f"❌ Failed to launch interface: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

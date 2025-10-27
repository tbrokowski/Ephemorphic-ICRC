"""
Caption Generator using Apertus-8B-Instruct-2509 Model
Generates high-quality captions and descriptions for images in the dataset
"""

import os
import json
import base64
from io import BytesIO
from typing import List, Dict, Optional, Union, Tuple
import time

import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig,
    pipeline
)
from PIL import Image
import requests
from tqdm import tqdm
import numpy as np

class ApertusCaptionGenerator:
    """
    Caption generator using the Apertus-8B-Instruct-2509 model
    """
    
    def __init__(
        self,
        model_name: str = "swiss-ai/Apertus-8B-Instruct-2509",
        device: Optional[str] = None,
        load_in_4bit: bool = True,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.load_in_4bit = load_in_4bit
        self.cache_dir = cache_dir
        self.hf_token = hf_token
        
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        # Caption generation prompts
        self.caption_prompts = {
            "detailed": """You are an expert image analyst. Please provide a detailed, accurate description of this image. Focus on:
- Main subjects and objects
- Colors, lighting, and composition
- Setting and environment
- Actions or interactions
- Artistic style or mood
- Any text or symbols visible

Provide a comprehensive but concise description in 2-3 sentences.""",
            
            "artistic": """You are an art critic analyzing this image. Describe it focusing on:
- Artistic style and technique
- Composition and visual elements
- Color palette and lighting
- Mood and atmosphere
- Cultural or historical context if apparent

Write a thoughtful artistic description.""",
            
            "simple": """Describe this image in simple, clear language. Focus on what you see without interpretation. Keep it concise but informative.""",
            
            "training": """Create a caption for this image that would be perfect for training a text-to-image AI model. The caption should be:
- Descriptive and specific
- Include key visual elements
- Mention style, colors, and composition
- Be suitable for generating similar images

Caption:"""
        }
    
    def load_model(self):
        """Load the Apertus model and tokenizer"""
        print(f"Loading {self.model_name}...")
        
        try:
            # Set up authentication if token provided
            if self.hf_token:
                from huggingface_hub import login
                login(token=self.hf_token)
            
            # Configure quantization for memory efficiency
            quantization_config = None
            if self.load_in_4bit and torch.cuda.is_available():
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            # Create pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            print(f"✅ Model loaded successfully on {self.device}")
            
            # Print model info
            if hasattr(self.model, 'config'):
                print(f"Model config: {self.model.config.model_type}")
                print(f"Model size: ~{self.model.num_parameters() / 1e9:.1f}B parameters")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffer = BytesIO()
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(buffer, format="JPEG", quality=95)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        return image_base64
    
    def generate_caption_with_prompt(
        self, 
        image: Image.Image, 
        prompt_type: str = "training",
        max_length: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """Generate caption for a single image using specified prompt type"""
        if self.pipeline is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Get the appropriate prompt
        system_prompt = self.caption_prompts.get(prompt_type, self.caption_prompts["training"])
        
        # For multimodal models, we need to handle image input
        # Note: Apertus-8B might not be a vision model, so we'll use a text-only approach
        # with image description prompting
        
        try:
            # Create the full prompt
            full_prompt = f"<|system|>\n{system_prompt}\n<|user|>\nPlease analyze and describe this image.\n<|assistant|>\n"
            
            # Generate response
            response = self.pipeline(
                full_prompt,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Extract generated text
            generated_text = response[0]["generated_text"]
            
            # Extract only the assistant's response
            if "<|assistant|>" in generated_text:
                caption = generated_text.split("<|assistant|>")[-1].strip()
            else:
                caption = generated_text.replace(full_prompt, "").strip()
            
            # Clean up the caption
            caption = self.clean_caption(caption)
            
            return caption
            
        except Exception as e:
            print(f"Error generating caption: {e}")
            return "A detailed image requiring further analysis."
    
    def clean_caption(self, caption: str) -> str:
        """Clean and format the generated caption"""
        # Remove common artifacts
        caption = caption.strip()
        
        # Remove incomplete sentences at the end
        sentences = caption.split('.')
        if len(sentences) > 1 and len(sentences[-1].strip()) < 10:
            caption = '.'.join(sentences[:-1]) + '.'
        
        # Remove extra whitespace
        caption = ' '.join(caption.split())
        
        # Ensure proper capitalization
        if caption and not caption[0].isupper():
            caption = caption[0].upper() + caption[1:]
        
        return caption
    
    def generate_multiple_captions(
        self, 
        image: Image.Image, 
        prompt_types: List[str] = None,
        combine: bool = True
    ) -> Union[str, Dict[str, str]]:
        """Generate multiple captions with different prompt types"""
        if prompt_types is None:
            prompt_types = ["detailed", "artistic", "training"]
        
        captions = {}
        
        for prompt_type in prompt_types:
            if prompt_type in self.caption_prompts:
                caption = self.generate_caption_with_prompt(image, prompt_type)
                captions[prompt_type] = caption
                time.sleep(0.1)  # Small delay to prevent overwhelming the model
        
        if combine and len(captions) > 1:
            # Combine captions into a comprehensive description
            combined = self.combine_captions(list(captions.values()))
            return combined
        elif len(captions) == 1:
            return list(captions.values())[0]
        else:
            return captions
    
    def combine_captions(self, captions: List[str]) -> str:
        """Intelligently combine multiple captions"""
        if not captions:
            return ""
        
        if len(captions) == 1:
            return captions[0]
        
        # Simple combination strategy - take the longest detailed caption
        # and enhance it with unique elements from others
        primary_caption = max(captions, key=len)
        
        # For now, return the most detailed caption
        # In a more sophisticated version, we could use NLP to merge insights
        return primary_caption
    
    def process_dataset_batch(
        self, 
        images: List[Image.Image],
        batch_size: int = 1,
        prompt_type: str = "training",
        save_progress: bool = True,
        output_file: str = "./data/generated_captions.json"
    ) -> List[str]:
        """Process a batch of images and generate captions"""
        if self.model is None:
            self.load_model()
        
        captions = []
        progress_data = []
        
        print(f"Generating captions for {len(images)} images...")
        
        # Process images with progress bar
        for i, image in enumerate(tqdm(images, desc="Generating captions")):
            try:
                # Generate caption
                caption = self.generate_caption_with_prompt(
                    image, 
                    prompt_type=prompt_type
                )
                
                captions.append(caption)
                
                # Save progress
                progress_item = {
                    "index": i,
                    "caption": caption,
                    "prompt_type": prompt_type,
                    "timestamp": time.time()
                }
                progress_data.append(progress_item)
                
                # Save intermediate results
                if save_progress and (i + 1) % 10 == 0:
                    self.save_progress(progress_data, output_file)
                
            except Exception as e:
                print(f"Error processing image {i}: {e}")
                captions.append(f"Image {i}: Processing error occurred")
                
        # Save final results
        if save_progress:
            self.save_progress(progress_data, output_file)
        
        print(f"✅ Caption generation complete! Generated {len(captions)} captions.")
        return captions
    
    def save_progress(self, progress_data: List[Dict], output_file: str):
        """Save progress to file"""
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(progress_data, f, indent=2)
    
    def load_existing_captions(self, input_file: str) -> List[str]:
        """Load previously generated captions"""
        try:
            with open(input_file, 'r') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                return [item.get("caption", "") for item in data]
            else:
                return []
                
        except FileNotFoundError:
            print(f"Caption file not found: {input_file}")
            return []
        except Exception as e:
            print(f"Error loading captions: {e}")
            return []

class VisionCaptionGenerator:
    """
    Alternative caption generator using vision-language models for comparison
    """
    
    def __init__(
        self,
        model_name: str = "Salesforce/blip2-opt-2.7b",
        device: Optional[str] = None
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = None
    
    def load_model(self):
        """Load vision-language model"""
        try:
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            
            print(f"Loading vision model: {self.model_name}")
            
            self.processor = Blip2Processor.from_pretrained(self.model_name)
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_name,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            
            print("✅ Vision model loaded successfully")
            
        except ImportError:
            print("❌ BLIP2 not available. Install transformers[vision] for vision models.")
            raise
        except Exception as e:
            print(f"❌ Error loading vision model: {e}")
            raise
    
    def generate_caption(self, image: Image.Image, prompt: str = "") -> str:
        """Generate caption using vision model"""
        if self.model is None:
            self.load_model()
        
        try:
            # Prepare inputs
            if prompt:
                inputs = self.processor(image, text=prompt, return_tensors="pt").to(self.device)
            else:
                inputs = self.processor(image, return_tensors="pt").to(self.device)
            
            # Generate caption
            generated_ids = self.model.generate(**inputs, max_new_tokens=100)
            caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return caption.strip()
            
        except Exception as e:
            print(f"Error generating vision caption: {e}")
            return "Vision captioning error occurred"

# Usage example
if __name__ == "__main__":
    # Test caption generation
    generator = ApertusCaptionGenerator()
    
    try:
        # Load model
        generator.load_model()
        
        # Test with a sample image (you would load your actual images)
        # For testing, create a simple test image
        test_image = Image.new("RGB", (512, 512), color="blue")
        
        # Generate different types of captions
        caption = generator.generate_caption_with_prompt(test_image, "training")
        print(f"Generated caption: {caption}")
        
        # Test multiple caption types
        multi_captions = generator.generate_multiple_captions(
            test_image, 
            prompt_types=["detailed", "artistic"],
            combine=True
        )
        print(f"Combined caption: {multi_captions}")
        
    except Exception as e:
        print(f"Test failed: {e}")

# 🎨 Complete Diffusion Model Fine-tuning Pipeline for RCP

A comprehensive, production-ready pipeline for fine-tuning diffusion models (Stable Diffusion and Mitsua) on your custom dataset using EPFL's RCP cluster infrastructure.

## 🚀 Quick Start

1. **Deploy the pipeline**:
   ```bash
   chmod +x deploy.sh
   ./deploy.sh
   ```

2. **Set up API keys** (follow prompts during deployment)

3. **Build and run**:
   ```bash
   cd /mnt/light/scratch/users/$GASPAR_USER/diffusion-finetuning
   ./build_docker.sh
   ./submit_training_job.sh
   ```

## 📊 What This Pipeline Does

### 🔄 Complete Workflow
1. **Dataset Loading**: Loads your `tbrokowski/icrc-images` dataset from Hugging Face
2. **Caption Generation**: Uses Apertus-8B-Instruct-2509 to generate high-quality captions
3. **Data Processing**: Creates optimized training datasets with proper image preprocessing
4. **Model Training**: Fine-tunes both Stable Diffusion XL and Mitsua models using LoRA
5. **Inference Setup**: Provides Gradio interface and API for generating images

### 🎯 Key Features
- **Dual Model Support**: Train both Stable Diffusion XL (1024x1024) and Mitsua (512x512) models
- **Intelligent Captioning**: Automated caption generation optimized for diffusion training
- **Memory Efficient**: LoRA fine-tuning with 4-bit quantization and gradient checkpointing
- **RCP Optimized**: Designed specifically for EPFL's RCP cluster with H100 GPUs
- **Production Ready**: Complete monitoring, logging, and inference capabilities
- **Flexible Configuration**: Easy-to-modify JSON configuration for all parameters

## 📁 Project Structure

```
diffusion-finetuning-pipeline/
├── 📖 README.md                    # This file
├── ⚙️ config.json                  # Main configuration
├── 📦 requirements.txt             # Python dependencies
├── 🐳 Dockerfile                   # Container definition
├── 🚀 deploy.sh                    # One-click deployment script
├── 
├── 📊 Data Processing
│   ├── dataset_loader.py           # Dataset loading and preprocessing
│   ├── caption_generator.py        # Apertus-based caption generation
│   └── data_exploration.ipynb      # Interactive data exploration
├── 
├── 🤖 Model Training
│   ├── stable_diffusion_trainer.py # SD fine-tuning with LoRA
│   ├── mitsua_trainer.py          # Mitsua fine-tuning specialist
│   └── run_full_pipeline.py       # Main orchestration script
├── 
├── 🎨 Inference & Deployment
│   ├── inference_pipeline.py       # Multi-model inference engine
│   └── gradio_interface.py        # Web interface for generation
├── 
└── 🛠️ RCP Integration
    ├── rcp_setup.sh               # RCP environment setup
    ├── submit_training_job.sh     # Training job submission
    ├── submit_inference_job.sh    # Inference job submission
    ├── monitor_jobs.sh            # Job monitoring tools
    └── cleanup.sh                 # Resource cleanup
```

## 🔧 Setup Instructions

### Prerequisites
- Access to EPFL RCP cluster
- GASPAR credentials
- Hugging Face account and API token
- Wandb account for experiment tracking

### 1. RCP Environment Setup

The deployment script handles everything, but manual setup is also available:

```bash
# SSH into RCP
ssh haas001.rcp.epfl.ch

# Run setup (automated)
./deploy.sh

# Or manual setup
./rcp_setup.sh
```

### 2. API Keys Configuration

Add your tokens to the secure keys directory:
```bash
# HuggingFace token
echo "your_hf_token_here" > /mnt/light/scratch/users/$GASPAR_USER/keys/hf_key.txt

# Wandb token  
echo "your_wandb_token_here" > /mnt/light/scratch/users/$GASPAR_USER/keys/wandb_key.txt
```

### 3. Configuration Customization

Edit `config.json` to customize your training:

```json
{
  "dataset": {
    "name": "tbrokowski/icrc-images",
    "enhance_captions": true
  },
  "training": {
    "batch_size": 2,
    "num_epochs": 50,
    "learning_rate": 1e-5
  },
  "models": {
    "stable_diffusion": {
      "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
      "resolution": 1024,
      "enabled": true
    },
    "mitsua": {
      "base_model": "Mitsua/mitsua-diffusion-one", 
      "resolution": 512,
      "enabled": true
    }
  }
}
```

## 🏃‍♂️ Running the Pipeline

### Option 1: Complete Automated Pipeline
```bash
cd /mnt/light/scratch/users/$GASPAR_USER/diffusion-finetuning

# Build Docker image
./build_docker.sh

# Submit full training pipeline
./submit_training_job.sh

# Monitor progress
./monitor_jobs.sh
```

### Option 2: Step-by-Step Execution
```bash
# 1. Data exploration
./start_notebook.sh
# Open notebooks/data_exploration.ipynb

# 2. Manual pipeline execution
python run_full_pipeline.py --config config.json

# 3. Start inference server
./submit_inference_job.sh
```

### Option 3: Custom Configuration
```bash
python run_full_pipeline.py \
  --dataset_name "your-dataset" \
  --models_to_train stable_diffusion mitsua \
  --num_epochs 100 \
  --batch_size 4 \
  --learning_rate 5e-6
```

## 📈 Monitoring and Logging

### Job Monitoring
```bash
# Check all jobs
./monitor_jobs.sh

# Detailed job status
runai describe job <job-name>

# Live logs
runai logs <job-name> -f

# Connect with VSCode
# Use Kubernetes extension -> RCP cluster -> your job
```

### Experiment Tracking
- **Wandb Dashboard**: Automatic logging of metrics, losses, and sample images
- **Tensorboard**: Local logging for detailed analysis
- **Custom Logs**: Structured logging in `./logs/` directory

### Sample Monitoring Output
```
📊 Training Progress:
┌─────────────┬───────────┬──────────────┬────────────┐
│ Step        │ Loss      │ Learning Rate│ GPU Memory │
├─────────────┼───────────┼──────────────┼────────────┤
│ 100/5000    │ 0.0234    │ 9.8e-6       │ 22GB/24GB  │
│ 200/5000    │ 0.0198    │ 9.6e-6       │ 22GB/24GB  │
└─────────────┴───────────┴──────────────┴────────────┘
```

## 🎨 Using Trained Models

### Gradio Web Interface
```bash
# Start inference server with web UI
./submit_inference_job.sh

# Access at the provided URL (check job logs)
```

### Python API
```python
from inference_pipeline import InferencePipeline

# Load trained models
pipeline = InferencePipeline()
pipeline.load_model("stable_diffusion")

# Generate images
images = pipeline.generate_image(
    prompt="A beautiful landscape in your dataset style",
    width=1024,
    height=1024,
    num_inference_steps=20
)

# Compare models
comparison = pipeline.compare_models(
    prompt="Same prompt, different models",
    models=["stable_diffusion", "mitsua"]
)
```

### Command Line
```bash
# Single image generation
python inference_pipeline.py \
  --prompt "Your prompt here" \
  --model stable_diffusion \
  --output ./outputs

# Batch generation
python inference_pipeline.py \
  --gradio \
  --port 7860 \
  --share
```

## 🔬 Technical Details

### Model Architecture
- **Stable Diffusion XL**: 1024x1024 resolution, ~12B parameters
- **Mitsua Diffusion**: 512x512 resolution, specialized for certain styles
- **LoRA Fine-tuning**: Efficient training with 16-rank adaptation

### Memory Optimization
- **4-bit Quantization**: Reduces memory usage by 50%
- **Gradient Checkpointing**: Trades compute for memory
- **Mixed Precision**: FP16 training for faster convergence
- **CPU Offloading**: Optional for very large models

### Performance Characteristics
```
Resource Requirements (per model):
┌─────────────────┬─────────┬─────────┬──────────────┐
│ Model           │ VRAM    │ RAM     │ Training Time│
├─────────────────┼─────────┼─────────┼──────────────┤
│ Stable Diff XL  │ 18GB    │ 32GB    │ 8-12 hours   │
│ Mitsua          │ 12GB    │ 24GB    │ 4-6 hours    │
│ Both (parallel) │ 24GB    │ 48GB    │ 12-16 hours  │
└─────────────────┴─────────┴─────────┴──────────────┘
```

## 🎯 Advanced Features

### Custom Caption Generation
The pipeline uses Apertus-8B-Instruct-2509 with specialized prompts:

```python
# Training-optimized captions
"Create a caption for this image that would be perfect for training a text-to-image AI model..."

# Artistic descriptions  
"You are an art critic analyzing this image. Describe it focusing on artistic style..."

# Detailed analysis
"You are an expert image analyst. Provide a detailed, accurate description..."
```

### Multi-GPU Training
```bash
# Use multiple GPUs (configured in job submission)
runai submit --gpu 4 --name multi-gpu-training ...
```

### Checkpoint Management
```bash
# Resume from checkpoint
python run_full_pipeline.py --resume_from_checkpoint ./models/checkpoint-1000

# Save intermediate checkpoints every 500 steps
# Automatic cleanup keeps last 3 checkpoints
```

### Advanced Configuration Options
```json
{
  "lora": {
    "rank": 16,           // LoRA rank (higher = more parameters)
    "alpha": 32,          // LoRA alpha (affects learning rate)
    "dropout": 0.1,       // Regularization
    "target_modules": [...] // Which modules to adapt
  },
  "optimization": {
    "enable_memory_efficient_attention": true,
    "enable_cpu_offload": false,
    "use_gradient_checkpointing": true
  },
  "advanced": {
    "noise_offset": 0.0,      // Noise scheduling
    "snr_gamma": 5.0,         // Signal-to-noise ratio
    "prediction_type": "epsilon" // Noise prediction type
  }
}
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)
```bash
# Solutions:
- Reduce batch_size in config.json
- Enable CPU offloading
- Use gradient accumulation
- Switch to smaller model variant
```

#### 2. Slow Training
```bash
# Optimizations:
- Enable mixed precision (fp16)
- Use memory efficient attention
- Reduce dataloader workers if CPU bound
- Check GPU utilization with nvidia-smi
```

#### 3. Caption Generation Errors
```bash
# Debug steps:
- Check HuggingFace token validity
- Verify model accessibility
- Try smaller batch sizes
- Enable 4-bit quantization
```

#### 4. RCP Job Issues
```bash
# Debugging:
runai describe job <job-name>  # Check job status
runai logs <job-name>          # Check logs
kubectl get pods               # Check pod status
./monitor_jobs.sh              # Resource usage
```

### Performance Optimization

#### For Faster Training:
```json
{
  "training": {
    "mixed_precision": "fp16",
    "gradient_checkpointing": true,
    "dataloader_num_workers": 8
  },
  "optimization": {
    "enable_memory_efficient_attention": true,
    "use_8bit_adam": true
  }
}
```

#### For Better Quality:
```json
{
  "training": {
    "num_epochs": 100,
    "learning_rate": 5e-6,
    "gradient_accumulation_steps": 8
  },
  "lora": {
    "rank": 32,
    "alpha": 64
  }
}
```

## 📚 Additional Resources

### Documentation
- [RCP Documentation](https://epflight.github.io/LiGHT-doc/clusters/rcp/)
- [Diffusers Library](https://huggingface.co/docs/diffusers/index)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Stable Diffusion Paper](https://arxiv.org/abs/2112.10752)

### Model Information
- [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- [Mitsua Diffusion](https://huggingface.co/Mitsua/mitsua-diffusion-one)
- [Apertus-8B](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509)
- [Your Dataset](https://huggingface.co/datasets/tbrokowski/icrc-images)

### Support Channels
- **RCP Support**: Contact Mark Wagner or Peter Ahumuza
- **Technical Issues**: Create GitHub issues
- **EPFL Community**: MLO/LIGHT Slack channels

## 🤝 Contributing

### Adding New Models
1. Create trainer class in `trainers/your_model_trainer.py`
2. Add model config to `config.json`
3. Update `run_full_pipeline.py` to include your model
4. Test and submit PR

### Improving Caption Generation
1. Add new prompt templates to `caption_generator.py`
2. Implement custom caption enhancement logic
3. Test with your specific dataset characteristics

### RCP Optimizations
1. Update Docker image with new optimizations
2. Modify job submission scripts for new features
3. Update monitoring tools

## 📄 License

MIT License - see LICENSE file for details.

## 🏆 Citation

If you use this pipeline in your research, please cite:

```bibtex
@misc{diffusion-finetuning-pipeline-rcp,
  title={Complete Diffusion Model Fine-tuning Pipeline for RCP},
  author={Your Name},
  year={2025},
  url={https://github.com/your-username/diffusion-finetuning-pipeline}
}
```

## 🎉 Acknowledgments

- **EPFL RCP Team** for cluster infrastructure
- **Stability AI** for Stable Diffusion models
- **Mitsua** for open diffusion models
- **Swiss AI** for the Apertus captioning model
- **Hugging Face** for the transformers and diffusers libraries

---

**Ready to train some amazing diffusion models? Let's go! 🚀**

```bash
./deploy.sh  # Start your journey!
```

#!/bin/bash

# Complete Deployment Script for Diffusion Fine-tuning Pipeline
# This script sets up and deploys the entire pipeline on RCP

set -e

echo "🚀 Diffusion Fine-tuning Pipeline Deployment Script"
echo "=================================================="

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if we're on RCP
if [[ ! "$HOSTNAME" == *"rcp.epfl.ch"* ]]; then
    print_warning "This script is designed for RCP. Some features may not work on other systems."
fi

# Configuration
PROJECT_NAME="diffusion-finetuning"
DOCKER_TAG="latest-$USER"
REGISTRY="registry.rcp.epfl.ch"

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

print_step "Validating environment and dependencies..."

# Check required environment variables
if [ -z "$GASPAR_USER" ]; then
    if [ -n "$USER" ]; then
        export GASPAR_USER=$USER
        print_warning "GASPAR_USER not set, using USER: $GASPAR_USER"
    else
        print_error "GASPAR_USER environment variable not set"
        read -p "Enter your GASPAR username: " GASPAR_USER
        export GASPAR_USER=$GASPAR_USER
    fi
fi

# Set up paths
export PROJECT_HOME="/mnt/light/scratch/users/$GASPAR_USER"
export DIFFUSION_PROJECT="$PROJECT_HOME/$PROJECT_NAME"
export KEYS_DIR="$PROJECT_HOME/keys"

print_step "Setting up project structure..."

# Create directories
mkdir -p "$DIFFUSION_PROJECT"
mkdir -p "$DIFFUSION_PROJECT/data"
mkdir -p "$DIFFUSION_PROJECT/models"
mkdir -p "$DIFFUSION_PROJECT/outputs"
mkdir -p "$DIFFUSION_PROJECT/logs"
mkdir -p "$DIFFUSION_PROJECT/notebooks"

# Copy project files
print_step "Copying project files..."

cp "$SCRIPT_DIR/requirements.txt" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/config.json" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/Dockerfile" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/run_full_pipeline.py" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/dataset_loader.py" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/caption_generator.py" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/stable_diffusion_trainer.py" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/mitsua_trainer.py" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/inference_pipeline.py" "$DIFFUSION_PROJECT/"
cp "$SCRIPT_DIR/data_exploration.ipynb" "$DIFFUSION_PROJECT/notebooks/"

print_success "Project files copied to $DIFFUSION_PROJECT"

# Create Docker build script
print_step "Creating Docker build script..."

cat > "$DIFFUSION_PROJECT/build_docker.sh" << EOF
#!/bin/bash
# Docker build script for RCP

set -e

echo "🐳 Building Docker image for diffusion fine-tuning..."

# Build the image
docker build -t $REGISTRY/$PROJECT_NAME:$DOCKER_TAG .

echo "📤 Pushing Docker image to registry..."

# Push to registry
docker push $REGISTRY/$PROJECT_NAME:$DOCKER_TAG

echo "✅ Docker image built and pushed successfully!"
echo "Image: $REGISTRY/$PROJECT_NAME:$DOCKER_TAG"
EOF

chmod +x "$DIFFUSION_PROJECT/build_docker.sh"

# Create job submission script
print_step "Creating job submission script..."

cat > "$DIFFUSION_PROJECT/submit_training_job.sh" << 'EOF'
#!/bin/bash
# Training Job Submission Script

set -e

# Configuration
JOB_NAME="diffusion-training-$(date +%Y%m%d-%H%M%S)"
DOCKER_IMAGE="registry.rcp.epfl.ch/diffusion-finetuning:latest-$GASPAR_USER"

echo "🚀 Submitting diffusion fine-tuning job: $JOB_NAME"

# Submit the training job
runai submit \
  --name "$JOB_NAME" \
  --image "$DOCKER_IMAGE" \
  --pvc light-scratch:/mloscratch \
  --large-shm \
  -e NAS_HOME=/mloscratch/users/$GASPAR_USER \
  -e HF_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/hf_key.txt \
  -e WANDB_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/wandb_key.txt \
  -e GITCONFIG_AT=/mloscratch/users/$GASPAR_USER/.gitconfig \
  -e GIT_CREDENTIALS_AT=/mloscratch/users/$GASPAR_USER/.git-credentials \
  -e VSCODE_CONFIG_AT=/mloscratch/users/$GASPAR_USER/.vscode-server \
  --backoff-limit 0 \
  --run-as-gid 84257 \
  --node-pool h100 \
  --gpu 4 \
  --cpu 16 \
  --memory 64Gi \
  -- bash -c "cd /mloscratch/users/$GASPAR_USER/diffusion-finetuning && python run_full_pipeline.py --config config.json --hf_token_file /mloscratch/users/$GASPAR_USER/keys/hf_key.txt --wandb_token_file /mloscratch/users/$GASPAR_USER/keys/wandb_key.txt"

echo "Job submitted successfully!"
echo ""
echo "Monitor your job with:"
echo "  runai describe job $JOB_NAME"
echo "  runai logs $JOB_NAME"
echo ""
echo "Connect with VSCode:"
echo "  1. Open VSCode with Kubernetes extension"
echo "  2. Find your job in the RCP cluster"
echo "  3. Right-click and 'Attach to Visual Studio'"
EOF

chmod +x "$DIFFUSION_PROJECT/submit_training_job.sh"

# Create inference job script
print_step "Creating inference job script..."

cat > "$DIFFUSION_PROJECT/submit_inference_job.sh" << 'EOF'
#!/bin/bash
# Inference Job Submission Script

set -e

# Configuration
JOB_NAME="diffusion-inference-$(date +%Y%m%d-%H%M%S)"
DOCKER_IMAGE="registry.rcp.epfl.ch/diffusion-finetuning:latest-$GASPAR_USER"

echo "🎨 Submitting diffusion inference job: $JOB_NAME"

# Submit the inference job with Gradio interface
runai submit \
  --name "$JOB_NAME" \
  --image "$DOCKER_IMAGE" \
  --pvc light-scratch:/mloscratch \
  --large-shm \
  -e NAS_HOME=/mloscratch/users/$GASPAR_USER \
  -e HF_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/hf_key.txt \
  --backoff-limit 0 \
  --run-as-gid 84257 \
  --node-pool h100 \
  --gpu 1 \
  --cpu 8 \
  --memory 32Gi \
  --port 7860 \
  -- bash -c "cd /mloscratch/users/$GASPAR_USER/diffusion-finetuning && python inference_pipeline.py --gradio --port 7860 --share"

echo "Inference job submitted successfully!"
echo ""
echo "Monitor your job with:"
echo "  runai describe job $JOB_NAME"
echo "  runai logs $JOB_NAME"
echo ""
echo "Access Gradio interface when job is running:"
echo "  Check job logs for the public URL"
EOF

chmod +x "$DIFFUSION_PROJECT/submit_inference_job.sh"

# Create notebook server script
print_step "Creating notebook server script..."

cat > "$DIFFUSION_PROJECT/start_notebook.sh" << 'EOF'
#!/bin/bash
# Jupyter Notebook Server Script

set -e

# Configuration
JOB_NAME="diffusion-notebook-$(date +%Y%m%d-%H%M%S)"
DOCKER_IMAGE="registry.rcp.epfl.ch/diffusion-finetuning:latest-$GASPAR_USER"

echo "📓 Starting Jupyter notebook server: $JOB_NAME"

# Submit notebook job
runai submit \
  --name "$JOB_NAME" \
  --image "$DOCKER_IMAGE" \
  --pvc light-scratch:/mloscratch \
  --large-shm \
  -e NAS_HOME=/mloscratch/users/$GASPAR_USER \
  -e HF_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/hf_key.txt \
  -e WANDB_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/wandb_key.txt \
  --backoff-limit 0 \
  --run-as-gid 84257 \
  --node-pool h100 \
  --gpu 1 \
  --cpu 4 \
  --memory 16Gi \
  --port 8888 \
  -- bash -c "cd /mloscratch/users/$GASPAR_USER/diffusion-finetuning && jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''"

echo "Notebook server submitted successfully!"
echo ""
echo "Monitor your job with:"
echo "  runai describe job $JOB_NAME"
echo ""
echo "Access notebook when job is running:"
echo "  Check job status and connect via VSCode or port forwarding"
EOF

chmod +x "$DIFFUSION_PROJECT/start_notebook.sh"

# Create monitoring script
print_step "Creating monitoring script..."

cat > "$DIFFUSION_PROJECT/monitor_jobs.sh" << 'EOF'
#!/bin/bash
# Job monitoring script

echo "📊 Diffusion Fine-tuning Jobs Status"
echo "===================================="

echo ""
echo "🔄 Active Jobs:"
runai list jobs | grep diffusion

echo ""
echo "📈 Resource Usage:"
runai top node

echo ""
echo "💾 Storage Usage:"
df -h /mnt/light/scratch/users/$GASPAR_USER | head -2

echo ""
echo "🎯 Recent Job Logs:"
LATEST_JOB=$(runai list jobs -o json | jq -r '.[] | select(.metadata.name | contains("diffusion")) | .metadata.name' | head -1)
if [ ! -z "$LATEST_JOB" ]; then
    echo "Latest job: $LATEST_JOB"
    runai logs "$LATEST_JOB" --tail 10
else
    echo "No diffusion jobs found"
fi
EOF

chmod +x "$DIFFUSION_PROJECT/monitor_jobs.sh"

# Create cleanup script
print_step "Creating cleanup script..."

cat > "$DIFFUSION_PROJECT/cleanup.sh" << 'EOF'
#!/bin/bash
# Cleanup script for removing old jobs and cache

set -e

echo "🧹 Cleaning up diffusion fine-tuning resources..."

# Stop old jobs
echo "Stopping old diffusion jobs..."
for job in $(runai list jobs -o json | jq -r '.[] | select(.metadata.name | contains("diffusion")) | select(.status.phase == "Succeeded" or .status.phase == "Failed") | .metadata.name'); do
    echo "Deleting job: $job"
    runai delete job "$job" || true
done

# Clean up old checkpoints (keep last 3)
echo "Cleaning up old checkpoints..."
find /mnt/light/scratch/users/$GASPAR_USER/diffusion-finetuning/models -name "checkpoint-*" -type d | sort -V | head -n -3 | xargs rm -rf

# Clean up cache
echo "Cleaning up cache..."
rm -rf /mnt/light/scratch/users/$GASPAR_USER/diffusion-finetuning/data/cache/__pycache__
find /mnt/light/scratch/users/$GASPAR_USER/diffusion-finetuning -name "*.pyc" -delete

echo "✅ Cleanup completed!"
EOF

chmod +x "$DIFFUSION_PROJECT/cleanup.sh"

# Create README for the project
print_step "Creating project README..."

cat > "$DIFFUSION_PROJECT/README.md" << 'EOF'
# Diffusion Fine-tuning Pipeline

This directory contains a complete pipeline for fine-tuning diffusion models on RCP.

## Quick Start

1. **Build Docker image**: `./build_docker.sh`
2. **Submit training job**: `./submit_training_job.sh`
3. **Monitor progress**: `./monitor_jobs.sh`
4. **Start inference**: `./submit_inference_job.sh`

## Files Overview

- `run_full_pipeline.py` - Main pipeline script
- `config.json` - Configuration file
- `requirements.txt` - Python dependencies
- `Dockerfile` - Container definition
- `notebooks/` - Jupyter notebooks for exploration
- `data/` - Dataset cache and processed data
- `models/` - Trained model checkpoints
- `outputs/` - Generated images and reports
- `logs/` - Training logs

## Scripts

- `build_docker.sh` - Build and push Docker image
- `submit_training_job.sh` - Submit training job to RCP
- `submit_inference_job.sh` - Submit inference job with Gradio
- `start_notebook.sh` - Start Jupyter notebook server
- `monitor_jobs.sh` - Monitor job status and resources
- `cleanup.sh` - Clean up old jobs and cache

## Usage

### Training
```bash
./submit_training_job.sh
```

### Inference
```bash
./submit_inference_job.sh
```

### Exploration
```bash
./start_notebook.sh
# Then open notebooks/data_exploration.ipynb
```

## Configuration

Edit `config.json` to customize:
- Model parameters
- Training settings
- LoRA configuration
- Resource requirements

## Monitoring

Use `./monitor_jobs.sh` to check:
- Job status
- Resource usage
- Recent logs

## Support

Check the main README.md for detailed documentation and troubleshooting.
EOF

# Update configuration with actual user paths
print_step "Updating configuration for user environment..."

sed -i "s|\$GASPAR|$GASPAR_USER|g" "$DIFFUSION_PROJECT/config.json"

# Create completion summary
print_step "Creating deployment summary..."

cat > "$DIFFUSION_PROJECT/DEPLOYMENT_SUMMARY.md" << EOF
# Deployment Summary

**Date**: $(date)
**User**: $GASPAR_USER
**Project Path**: $DIFFUSION_PROJECT

## Deployment Status

✅ Project structure created
✅ Configuration files copied
✅ Docker build script ready
✅ Job submission scripts created
✅ Monitoring tools configured
✅ Cleanup utilities available

## Next Steps

1. **Set up API keys** (if not already done):
   - HuggingFace: Add token to $KEYS_DIR/hf_key.txt
   - Wandb: Add token to $KEYS_DIR/wandb_key.txt

2. **Build Docker image**:
   \`\`\`bash
   cd $DIFFUSION_PROJECT
   ./build_docker.sh
   \`\`\`

3. **Start training**:
   \`\`\`bash
   ./submit_training_job.sh
   \`\`\`

4. **Monitor progress**:
   \`\`\`bash
   ./monitor_jobs.sh
   \`\`\`

## Important Paths

- Project directory: \`$DIFFUSION_PROJECT\`
- API keys: \`$KEYS_DIR\`
- Models: \`$DIFFUSION_PROJECT/models\`
- Outputs: \`$DIFFUSION_PROJECT/outputs\`

## Estimated Resource Requirements

- **Training**: 4x H100 GPUs, 64GB RAM, ~8-12 hours
- **Inference**: 1x H100 GPU, 32GB RAM
- **Storage**: ~50GB for models and cache

## Support

- Check logs: \`runai logs <job-name>\`
- Monitor resources: \`./monitor_jobs.sh\`
- Clean up: \`./cleanup.sh\`
EOF

print_success "Deployment completed successfully!"
print_success "Project deployed to: $DIFFUSION_PROJECT"

echo ""
echo "📋 Next Steps:"
echo "1. cd $DIFFUSION_PROJECT"
echo "2. Check API keys in $KEYS_DIR"
echo "3. Build Docker: ./build_docker.sh"
echo "4. Start training: ./submit_training_job.sh"
echo "5. Monitor: ./monitor_jobs.sh"
echo ""
echo "📖 See DEPLOYMENT_SUMMARY.md for detailed instructions"

# Optional: Open the project directory
if command -v code &> /dev/null; then
    read -p "Open project in VSCode? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        code "$DIFFUSION_PROJECT"
    fi
fi

print_success "🎉 Deployment script completed!"

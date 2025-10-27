#!/bin/bash

# RCP Environment Setup Script for Diffusion Fine-tuning Pipeline
# This script sets up the complete environment for running diffusion model fine-tuning on RCP

set -e

echo "🚀 Starting RCP Environment Setup for Diffusion Fine-tuning Pipeline"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running on RCP
if [[ ! "$HOSTNAME" == *"rcp.epfl.ch"* ]]; then
    print_warning "This script is designed to run on RCP cluster. Proceeding with local setup..."
fi

# 1. Environment Variables Setup
print_status "Setting up environment variables..."

# Check if GASPAR_USER is set
if [ -z "$GASPAR_USER" ]; then
    read -p "Enter your GASPAR username: " GASPAR_USER
    export GASPAR_USER=$GASPAR_USER
fi

# Set up paths
export PROJECT_HOME="/mnt/light/scratch/users/$GASPAR_USER"
export KEYS_DIR="$PROJECT_HOME/keys"
export DIFFUSION_PROJECT="$PROJECT_HOME/diffusion-finetuning"

print_status "Environment variables set:"
echo "  - GASPAR_USER: $GASPAR_USER"
echo "  - PROJECT_HOME: $PROJECT_HOME" 
echo "  - KEYS_DIR: $KEYS_DIR"
echo "  - DIFFUSION_PROJECT: $DIFFUSION_PROJECT"

# 2. Create directory structure
print_status "Creating directory structure..."

mkdir -p "$PROJECT_HOME"
mkdir -p "$KEYS_DIR"
mkdir -p "$DIFFUSION_PROJECT"
mkdir -p "$PROJECT_HOME/.vscode-server"

# Set proper permissions
chmod 700 "$KEYS_DIR"

# 3. Setup API Keys (if not already done)
setup_api_keys() {
    print_status "Setting up API keys..."
    
    # Hugging Face API Key
    if [ ! -f "$KEYS_DIR/hf_key.txt" ]; then
        touch "$KEYS_DIR/hf_key.txt"
        print_warning "Please add your Hugging Face API key to: $KEYS_DIR/hf_key.txt"
        print_warning "Get your token from: https://huggingface.co/settings/tokens"
        read -p "Press enter after adding your HF token..."
    else
        print_status "Hugging Face API key already configured"
    fi
    
    # Wandb API Key
    if [ ! -f "$KEYS_DIR/wandb_key.txt" ]; then
        touch "$KEYS_DIR/wandb_key.txt"
        print_warning "Please add your Wandb API key to: $KEYS_DIR/wandb_key.txt"
        print_warning "Get your token from: https://wandb.ai/settings"
        read -p "Press enter after adding your Wandb token..."
    else
        print_status "Wandb API key already configured"
    fi
}

setup_api_keys

# 4. Git Configuration
setup_git_config() {
    print_status "Setting up Git configuration..."
    
    export HOME="$PROJECT_HOME"
    
    if [ ! -f "$PROJECT_HOME/.gitconfig" ]; then
        print_warning "Git not configured. Please provide your details:"
        read -p "Enter your GitHub username: " GITHUB_USERNAME
        read -p "Enter your email: " GITHUB_EMAIL
        
        git config --global user.name "$GITHUB_USERNAME"
        git config --global user.email "$GITHUB_EMAIL"
        git config --global credential.helper store
        
        print_warning "Please create a Personal Access Token at: https://github.com/settings/tokens"
        print_warning "Give it full permissions and use it when prompted for password during git operations"
    else
        print_status "Git configuration already exists"
    fi
}

setup_git_config

# 5. Python Environment Setup
setup_python_env() {
    print_status "Setting up Python environment..."
    
    # Create virtual environment if it doesn't exist
    if [ ! -d "$DIFFUSION_PROJECT/venv" ]; then
        python3 -m venv "$DIFFUSION_PROJECT/venv"
    fi
    
    # Activate virtual environment
    source "$DIFFUSION_PROJECT/venv/bin/activate"
    
    # Upgrade pip
    pip install --upgrade pip
    
    print_status "Python environment ready at: $DIFFUSION_PROJECT/venv"
}

# 6. Install Project Dependencies
install_dependencies() {
    print_status "Installing project dependencies..."
    
    source "$DIFFUSION_PROJECT/venv/bin/activate"
    
    # Install core dependencies
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install transformers diffusers accelerate
    pip install datasets pillow numpy pandas
    pip install wandb tensorboard
    pip install gradio streamlit
    pip install peft bitsandbytes
    pip install xformers --index-url https://download.pytorch.org/whl/cu118
    
    print_status "Dependencies installed successfully"
}

# 7. Clone or setup project repository
setup_project_repo() {
    print_status "Setting up project repository..."
    
    cd "$PROJECT_HOME"
    
    if [ ! -d "$DIFFUSION_PROJECT/.git" ]; then
        print_status "Initializing new git repository..."
        cd "$DIFFUSION_PROJECT"
        git init
        
        # Create basic project structure
        mkdir -p data training inference scripts notebooks setup/docker
        mkdir -p training/config training/utils
        mkdir -p models/trained_models models/checkpoints
        mkdir -p logs outputs
        
        print_status "Project structure created"
    else
        print_status "Git repository already exists"
    fi
}

# 8. Create configuration files
create_configs() {
    print_status "Creating configuration files..."
    
    # Create environment configuration
    cat > "$DIFFUSION_PROJECT/.env" << EOF
# Environment Configuration
GASPAR_USER=$GASPAR_USER
PROJECT_HOME=$PROJECT_HOME
KEYS_DIR=$KEYS_DIR
DIFFUSION_PROJECT=$DIFFUSION_PROJECT

# Model Configuration
HF_DATASET_NAME=tbrokowski/icrc-images
CAPTION_MODEL=swiss-ai/Apertus-8B-Instruct-2509
SD_BASE_MODEL=stabilityai/stable-diffusion-xl-base-1.0
MITSUA_BASE_MODEL=Mitsua/mitsua-diffusion-one

# Training Configuration
BATCH_SIZE=4
LEARNING_RATE=1e-5
NUM_EPOCHS=100
RESOLUTION=1024
GRADIENT_ACCUMULATION_STEPS=4

# Paths
MODELS_DIR=$DIFFUSION_PROJECT/models
OUTPUTS_DIR=$DIFFUSION_PROJECT/outputs
LOGS_DIR=$DIFFUSION_PROJECT/logs
EOF

    print_status "Environment configuration created at: $DIFFUSION_PROJECT/.env"
}

# 9. Test environment
test_environment() {
    print_status "Testing environment setup..."
    
    source "$DIFFUSION_PROJECT/venv/bin/activate"
    
    # Test Python imports
    python3 -c "
import torch
import transformers
import diffusers
import datasets
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ Transformers: {transformers.__version__}')
print(f'✅ Diffusers: {diffusers.__version__}')
print(f'✅ Datasets: {datasets.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✅ CUDA devices: {torch.cuda.device_count()}')
"
    
    # Test API keys
    if [ -s "$KEYS_DIR/hf_key.txt" ]; then
        print_status "✅ Hugging Face API key configured"
    else
        print_error "❌ Hugging Face API key missing"
    fi
    
    if [ -s "$KEYS_DIR/wandb_key.txt" ]; then
        print_status "✅ Wandb API key configured"
    else
        print_error "❌ Wandb API key missing"
    fi
}

# 10. Create runai job submission script
create_job_script() {
    print_status "Creating job submission script..."
    
    cat > "$DIFFUSION_PROJECT/submit_job.sh" << 'EOF'
#!/bin/bash

# Job submission script for diffusion fine-tuning pipeline

# Configuration
JOB_NAME="diffusion-finetuning-$(date +%Y%m%d-%H%M%S)"
DOCKER_IMAGE="registry.rcp.epfl.ch/multimeditron/basic:latest-$GASPAR"

# Submit the job
runai submit \
  --name "$JOB_NAME" \
  --image "$DOCKER_IMAGE" \
  --pvc light-scratch:/mloscratch \
  --large-shm \
  -e NAS_HOME=/mloscratch/users/$GASPAR \
  -e HF_API_KEY_FILE_AT=/mloscratch/users/$GASPAR/keys/hf_key.txt \
  -e WANDB_API_KEY_FILE_AT=/mloscratch/users/$GASPAR/keys/wandb_key.txt \
  -e GITCONFIG_AT=/mloscratch/users/$GASPAR/.gitconfig \
  -e GIT_CREDENTIALS_AT=/mloscratch/users/$GASPAR/.git-credentials \
  -e VSCODE_CONFIG_AT=/mloscratch/users/$GASPAR/.vscode-server \
  --backoff-limit 0 \
  --run-as-gid 84257 \
  --node-pool h100 \
  --gpu 4 \
  -- bash -c "cd /mloscratch/users/$GASPAR/diffusion-finetuning && source venv/bin/activate && python scripts/run_full_pipeline.py"

echo "Job submitted: $JOB_NAME"
echo "Monitor with: runai describe job $JOB_NAME"
echo "View logs with: runai logs $JOB_NAME"
echo "Connect with VSCode using the Kubernetes extension"
EOF

    chmod +x "$DIFFUSION_PROJECT/submit_job.sh"
    print_status "Job submission script created at: $DIFFUSION_PROJECT/submit_job.sh"
}

# Main execution
main() {
    print_status "Starting setup process..."
    
    setup_python_env
    install_dependencies
    setup_project_repo
    create_configs
    create_job_script
    test_environment
    
    print_status "🎉 RCP Environment Setup Complete!"
    print_status ""
    print_status "Next steps:"
    print_status "1. Copy your project files to: $DIFFUSION_PROJECT"
    print_status "2. Verify API keys are set in: $KEYS_DIR"
    print_status "3. Submit job with: cd $DIFFUSION_PROJECT && ./submit_job.sh"
    print_status "4. Monitor job with: runai list jobs"
    print_status ""
    print_status "Environment details:"
    print_status "- Project directory: $DIFFUSION_PROJECT"
    print_status "- Virtual environment: $DIFFUSION_PROJECT/venv"
    print_status "- Configuration file: $DIFFUSION_PROJECT/.env"
    print_status "- Job script: $DIFFUSION_PROJECT/submit_job.sh"
}

# Run main function
main

#!/bin/bash

# Credentials Setup Script for ICRC Diffusion Fine-tuning Pipeline
# This script helps set up all necessary API keys and credentials for RCP

set -e  # Exit on any error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default paths
GASPAR_USER=${GASPAR_USER:-$(whoami)}
SCRATCH_PATH="/mnt/light/scratch/users/$GASPAR_USER"
KEYS_PATH="$SCRATCH_PATH/keys"

echo -e "${BLUE}ICRC Diffusion Pipeline - Credentials Setup${NC}"
echo "=============================================="
echo ""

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

# Check if we're on RCP
check_rcp_environment() {
    if [[ ! -d "/mnt/light/scratch" ]]; then
        print_error "This script should be run on the RCP cluster"
        print_error "Please SSH to haas001.rcp.epfl.ch first"
        exit 1
    fi
}

# Create keys directory with proper permissions
setup_keys_directory() {
    print_status "Setting up keys directory..."
    
    if [[ ! -d "$SCRATCH_PATH" ]]; then
        print_error "Scratch directory not found: $SCRATCH_PATH"
        print_error "Please check your GASPAR username and cluster access"
        exit 1
    fi
    
    mkdir -p "$KEYS_PATH"
    chmod 700 "$KEYS_PATH"
    
    print_status "Keys directory created at: $KEYS_PATH"
}

# Setup Hugging Face credentials
setup_huggingface() {
    print_status "Setting up Hugging Face credentials..."
    
    HF_KEY_FILE="$KEYS_PATH/hf_key.txt"
    
    if [[ -f "$HF_KEY_FILE" ]] && [[ -s "$HF_KEY_FILE" ]]; then
        print_warning "Hugging Face key already exists"
        read -p "Do you want to update it? (y/N): " update_hf
        if [[ ! "$update_hf" =~ ^[Yy]$ ]]; then
            print_status "Skipping Hugging Face setup"
            return
        fi
    fi
    
    echo ""
    echo "To get your Hugging Face token:"
    echo "1. Go to https://huggingface.co/settings/tokens"
    echo "2. Create a new token with 'Write' permissions"
    echo "3. Copy the token"
    echo ""
    
    read -p "Enter your Hugging Face token: " -s hf_token
    echo ""
    
    if [[ -z "$hf_token" ]]; then
        print_error "No token provided"
        return 1
    fi
    
    echo "$hf_token" > "$HF_KEY_FILE"
    chmod 600 "$HF_KEY_FILE"
    
    print_status "Hugging Face token saved"
    
    # Test the token
    print_status "Testing Hugging Face authentication..."
    if command -v python3 &> /dev/null; then
        python3 -c "
import requests
token = open('$HF_KEY_FILE').read().strip()
response = requests.get('https://huggingface.co/api/whoami', headers={'Authorization': f'Bearer {token}'})
if response.status_code == 200:
    print('✅ Hugging Face authentication successful')
    print(f'Logged in as: {response.json().get(\"name\", \"unknown\")}')
else:
    print('❌ Hugging Face authentication failed')
    print(f'Status: {response.status_code}')
" 2>/dev/null || print_warning "Could not test HF authentication (python not available)"
    fi
}

# Setup Weights & Biases credentials
setup_wandb() {
    print_status "Setting up Weights & Biases credentials..."
    
    WANDB_KEY_FILE="$KEYS_PATH/wandb_key.txt"
    
    if [[ -f "$WANDB_KEY_FILE" ]] && [[ -s "$WANDB_KEY_FILE" ]]; then
        print_warning "WandB key already exists"
        read -p "Do you want to update it? (y/N): " update_wandb
        if [[ ! "$update_wandb" =~ ^[Yy]$ ]]; then
            print_status "Skipping WandB setup"
            return
        fi
    fi
    
    echo ""
    echo "To get your Weights & Biases API key:"
    echo "1. Go to https://wandb.ai/settings"
    echo "2. Scroll down to 'API keys' section"
    echo "3. Copy your API key"
    echo ""
    
    read -p "Enter your WandB API key: " -s wandb_key
    echo ""
    
    if [[ -z "$wandb_key" ]]; then
        print_error "No API key provided"
        return 1
    fi
    
    echo "$wandb_key" > "$WANDB_KEY_FILE"
    chmod 600 "$WANDB_KEY_FILE"
    
    print_status "WandB API key saved"
}

# Setup GitHub credentials
setup_github() {
    print_status "Setting up GitHub credentials..."
    
    # Set HOME environment variable
    export HOME="$SCRATCH_PATH"
    
    # Configure git credential helper
    git config --global credential.helper store
    
    # Get user information
    read -p "Enter your GitHub username: " github_username
    read -p "Enter your email address: " github_email
    
    # Configure git identity
    git config --global user.name "$github_username"
    git config --global user.email "$github_email"
    
    print_status "Git identity configured"
    print_status "Username: $github_username"
    print_status "Email: $github_email"
    
    echo ""
    echo "To complete GitHub setup:"
    echo "1. Go to https://github.com/settings/tokens"
    echo "2. Generate new token (classic)"
    echo "3. Give it all permissions"
    echo "4. When you first clone/push a repo, use the token as your password"
    echo ""
    
    print_status "GitHub credentials configured"
}

# Setup SSH keys for RCP
setup_ssh_keys() {
    print_status "Setting up SSH keys..."
    
    SSH_DIR="$SCRATCH_PATH/.ssh"
    mkdir -p "$SSH_DIR"
    chmod 700 "$SSH_DIR"
    
    SSH_KEY_FILE="$SSH_DIR/id_rsa"
    
    if [[ -f "$SSH_KEY_FILE" ]]; then
        print_warning "SSH key already exists"
        read -p "Do you want to generate a new one? (y/N): " generate_new
        if [[ ! "$generate_new" =~ ^[Yy]$ ]]; then
            print_status "Skipping SSH key generation"
            return
        fi
    fi
    
    read -p "Enter your email for SSH key: " ssh_email
    
    ssh-keygen -t rsa -b 4096 -C "$ssh_email" -f "$SSH_KEY_FILE" -N ""
    chmod 600 "$SSH_KEY_FILE"
    chmod 644 "$SSH_KEY_FILE.pub"
    
    print_status "SSH key generated"
    echo ""
    echo "Your public key (add this to GitHub/GitLab):"
    echo "============================================"
    cat "$SSH_KEY_FILE.pub"
    echo "============================================"
    echo ""
}

# Create environment file
create_env_file() {
    print_status "Creating environment configuration file..."
    
    ENV_FILE="$SCRATCH_PATH/.env"
    
    cat > "$ENV_FILE" << EOF
# ICRC Diffusion Pipeline Environment Variables
GASPAR_USER=$GASPAR_USER
SCRATCH_PATH=$SCRATCH_PATH
KEYS_PATH=$KEYS_PATH

# API Key file paths
HF_API_KEY_FILE_AT=$KEYS_PATH/hf_key.txt
WANDB_API_KEY_FILE_AT=$KEYS_PATH/wandb_key.txt

# Git configuration paths
GITCONFIG_AT=$SCRATCH_PATH/.gitconfig
GIT_CREDENTIALS_AT=$SCRATCH_PATH/.git-credentials

# VSCode configuration
VSCODE_CONFIG_AT=$SCRATCH_PATH/.vscode-server

# Home directory for containers
NAS_HOME=$SCRATCH_PATH
EOF
    
    chmod 600 "$ENV_FILE"
    print_status "Environment file created: $ENV_FILE"
}

# Create convenience script for loading environment
create_load_script() {
    print_status "Creating environment loader script..."
    
    LOAD_SCRIPT="$SCRATCH_PATH/load_env.sh"
    
    cat > "$LOAD_SCRIPT" << 'EOF'
#!/bin/bash
# Load environment variables for ICRC Diffusion Pipeline

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [[ -f "$ENV_FILE" ]]; then
    export $(grep -v '^#' "$ENV_FILE" | xargs)
    echo "Environment loaded from $ENV_FILE"
else
    echo "Warning: Environment file not found at $ENV_FILE"
fi

# Load API keys if available
if [[ -f "$HF_API_KEY_FILE_AT" ]]; then
    export HF_TOKEN=$(cat "$HF_API_KEY_FILE_AT")
fi

if [[ -f "$WANDB_API_KEY_FILE_AT" ]]; then
    export WANDB_API_KEY=$(cat "$WANDB_API_KEY_FILE_AT")
fi

echo "ICRC Diffusion environment ready!"
EOF
    
    chmod +x "$LOAD_SCRIPT"
    print_status "Environment loader created: $LOAD_SCRIPT"
}

# Display setup summary
display_summary() {
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  Credentials Setup Complete!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "Files created:"
    echo "  • Environment config: $SCRATCH_PATH/.env"
    echo "  • Environment loader: $SCRATCH_PATH/load_env.sh"
    echo "  • Keys directory: $KEYS_PATH"
    echo ""
    echo "To use these credentials in your containers:"
    echo "  source $SCRATCH_PATH/load_env.sh"
    echo ""
    echo "Your RCP job commands should include:"
    echo "  -e NAS_HOME=$SCRATCH_PATH"
    echo "  -e HF_API_KEY_FILE_AT=$KEYS_PATH/hf_key.txt"
    echo "  -e WANDB_API_KEY_FILE_AT=$KEYS_PATH/wandb_key.txt"
    echo "  -e GITCONFIG_AT=$SCRATCH_PATH/.gitconfig"
    echo "  -e GIT_CREDENTIALS_AT=$SCRATCH_PATH/.git-credentials"
    echo "  -e VSCODE_CONFIG_AT=$SCRATCH_PATH/.vscode-server"
    echo ""
}

# Main execution
main() {
    echo "GASPAR Username: $GASPAR_USER"
    echo "Scratch Path: $SCRATCH_PATH"
    echo ""
    
    check_rcp_environment
    setup_keys_directory
    
    echo ""
    echo "Which credentials would you like to set up?"
    echo "1) All credentials (recommended)"
    echo "2) Hugging Face only"
    echo "3) Weights & Biases only"
    echo "4) GitHub only"
    echo "5) SSH keys only"
    echo ""
    
    read -p "Enter your choice (1-5): " choice
    
    case $choice in
        1)
            setup_huggingface
            setup_wandb
            setup_github
            setup_ssh_keys
            ;;
        2)
            setup_huggingface
            ;;
        3)
            setup_wandb
            ;;
        4)
            setup_github
            ;;
        5)
            setup_ssh_keys
            ;;
        *)
            print_error "Invalid choice"
            exit 1
            ;;
    esac
    
    create_env_file
    create_load_script
    display_summary
}

# Run main function
main "$@"

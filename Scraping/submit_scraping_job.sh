#!/bin/bash

# RCP Job Submission Script for ICRC Data Scraping
# Scrapes ICRC archives data in parallel on RCP cluster

set -e

echo "🕸️ ICRC Data Scraping Job for RCP"
echo "================================"

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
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

# Default configuration
JOB_NAME="icrc-scraping-$(date +%Y%m%d-%H%M%S)"
DOCKER_IMAGE="registry.rcp.epfl.ch/diffusion-finetuning:latest-$GASPAR_USER"
START_PAGE=1
END_PAGE=3811
WORKERS=12
SLEEP=1.2
KEEP_RESTRICTED=true
UPLOAD_TO_HF=false
DRY_RUN=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --job_name)
            JOB_NAME="$2"
            shift 2
            ;;
        --docker_image)
            DOCKER_IMAGE="$2"
            shift 2
            ;;
        --start_page)
            START_PAGE="$2"
            shift 2
            ;;
        --end_page)
            END_PAGE="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --sleep)
            SLEEP="$2"
            shift 2
            ;;
        --no_restricted)
            KEEP_RESTRICTED=false
            shift
            ;;
        --upload_to_hf)
            UPLOAD_TO_HF=true
            shift
            ;;
        --dry_run)
            DRY_RUN=true
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --job_name NAME       Job name (default: icrc-scraping-TIMESTAMP)"
            echo "  --docker_image IMAGE  Docker image to use"
            echo "  --start_page NUM      Start page (default: 1)"
            echo "  --end_page NUM        End page (default: 3811)"
            echo "  --workers NUM         Number of parallel workers (default: 12)"
            echo "  --sleep FLOAT         Sleep between requests (default: 1.2)"
            echo "  --no_restricted       Don't include restricted images"
            echo "  --upload_to_hf        Upload to HuggingFace after scraping"
            echo "  --dry_run             Show command without submitting"
            echo "  --help                Show this help"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Validate GASPAR_USER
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
PROJECT_HOME="/mnt/light/scratch/users/$GASPAR_USER"
DIFFUSION_PROJECT="$PROJECT_HOME/diffusion-finetuning"
OUTPUT_DIR="$DIFFUSION_PROJECT/data/scraped_icrc"

print_info "Configuration:"
print_info "  Job Name: $JOB_NAME"
print_info "  GASPAR User: $GASPAR_USER"
print_info "  Docker Image: $DOCKER_IMAGE"
print_info "  Page Range: $START_PAGE - $END_PAGE"
print_info "  Workers: $WORKERS"
print_info "  Sleep: $SLEEP seconds"
print_info "  Keep Restricted: $KEEP_RESTRICTED"
print_info "  Upload to HF: $UPLOAD_TO_HF"
print_info "  Output Directory: $OUTPUT_DIR"

# Check if required directories exist
if [ ! -d "$PROJECT_HOME" ]; then
    print_error "Project home directory not found: $PROJECT_HOME"
    print_error "Please run the deployment script first"
    exit 1
fi

if [ ! -d "$DIFFUSION_PROJECT" ]; then
    print_error "Diffusion project directory not found: $DIFFUSION_PROJECT"
    print_error "Please run the deployment script first"
    exit 1
fi

# Check for HuggingFace token if uploading
if [ "$UPLOAD_TO_HF" = true ]; then
    HF_KEY_FILE="$PROJECT_HOME/keys/hf_key.txt"
    if [ ! -f "$HF_KEY_FILE" ]; then
        print_warning "HuggingFace token not found at $HF_KEY_FILE"
        print_warning "Upload to HF may fail"
    else
        print_success "HuggingFace token found"
    fi
fi

# Build scraping command
SCRAPING_CMD="cd $DIFFUSION_PROJECT && python icrc_data_scraper.py"
SCRAPING_CMD="$SCRAPING_CMD --output_dir $OUTPUT_DIR"
SCRAPING_CMD="$SCRAPING_CMD --gaspar_user $GASPAR_USER"
SCRAPING_CMD="$SCRAPING_CMD --start_page $START_PAGE"
SCRAPING_CMD="$SCRAPING_CMD --end_page $END_PAGE"
SCRAPING_CMD="$SCRAPING_CMD --workers $WORKERS"
SCRAPING_CMD="$SCRAPING_CMD --sleep $SLEEP"

if [ "$KEEP_RESTRICTED" = true ]; then
    SCRAPING_CMD="$SCRAPING_CMD --keep_restricted"
fi

if [ "$UPLOAD_TO_HF" = true ]; then
    SCRAPING_CMD="$SCRAPING_CMD --upload_to_hf"
    SCRAPING_CMD="$SCRAPING_CMD --hf_repo_name $GASPAR_USER/icrc-images-scraped"
fi

# Build runai command
RUNAI_CMD="runai submit"
RUNAI_CMD="$RUNAI_CMD --name $JOB_NAME"
RUNAI_CMD="$RUNAI_CMD --image $DOCKER_IMAGE"
RUNAI_CMD="$RUNAI_CMD --pvc light-scratch:/mloscratch"
RUNAI_CMD="$RUNAI_CMD --large-shm"
RUNAI_CMD="$RUNAI_CMD -e NAS_HOME=/mloscratch/users/$GASPAR_USER"
RUNAI_CMD="$RUNAI_CMD -e HF_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/hf_key.txt"
RUNAI_CMD="$RUNAI_CMD -e WANDB_API_KEY_FILE_AT=/mloscratch/users/$GASPAR_USER/keys/wandb_key.txt"
RUNAI_CMD="$RUNAI_CMD -e GITCONFIG_AT=/mloscratch/users/$GASPAR_USER/.gitconfig"
RUNAI_CMD="$RUNAI_CMD -e GIT_CREDENTIALS_AT=/mloscratch/users/$GASPAR_USER/.git-credentials"
RUNAI_CMD="$RUNAI_CMD -e VSCODE_CONFIG_AT=/mloscratch/users/$GASPAR_USER/.vscode-server"
RUNAI_CMD="$RUNAI_CMD --backoff-limit 0"
RUNAI_CMD="$RUNAI_CMD --run-as-gid 84257"
RUNAI_CMD="$RUNAI_CMD --node-pool h100"

# Resource allocation based on number of workers
if [ "$WORKERS" -le 6 ]; then
    RUNAI_CMD="$RUNAI_CMD --gpu 1 --cpu 8 --memory 32Gi"
elif [ "$WORKERS" -le 12 ]; then
    RUNAI_CMD="$RUNAI_CMD --gpu 2 --cpu 16 --memory 64Gi"
else
    RUNAI_CMD="$RUNAI_CMD --gpu 4 --cpu 32 --memory 128Gi"
fi

# Add the command
RUNAI_CMD="$RUNAI_CMD -- bash -c \"$SCRAPING_CMD\""

print_info "Full command:"
echo "$RUNAI_CMD"

if [ "$DRY_RUN" = true ]; then
    print_warning "Dry run mode - command not submitted"
    exit 0
fi

# Submit the job
print_info "Submitting scraping job..."

if eval "$RUNAI_CMD"; then
    print_success "Job submitted successfully!"
    print_success "Job name: $JOB_NAME"
    echo ""
    print_info "Monitor your job with:"
    echo "  runai describe job $JOB_NAME"
    echo "  runai logs $JOB_NAME -f"
    echo ""
    print_info "Connect with VSCode:"
    echo "  1. Open VSCode with Kubernetes extension"
    echo "  2. Find your job in the RCP cluster"
    echo "  3. Right-click and 'Attach to Visual Studio'"
    echo ""
    print_info "Expected completion time: $(echo "scale=1; ($END_PAGE - $START_PAGE + 1) * 30 / $WORKERS / 3600" | bc -l) hours"
    print_info "Output will be saved to: $OUTPUT_DIR"
    
    if [ "$UPLOAD_TO_HF" = true ]; then
        print_info "Dataset will be uploaded to: https://huggingface.co/datasets/$GASPAR_USER/icrc-images-scraped"
    fi
else
    print_error "Failed to submit job"
    exit 1
fi

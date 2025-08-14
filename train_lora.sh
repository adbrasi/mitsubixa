#!/bin/bash
# WAN LoRA Trainer - Quick Command-Line Interface
# Simplified shell script to run the complete LoRA training pipeline

set -e  # Exit on any error

# Default values - edit these as needed
DEFAULT_PRESET="wan21_1b"
WORKSPACE_DIR="/workspace"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Help function
show_help() {
    cat << EOF
WAN LoRA Trainer - Quick Command-Line Interface

USAGE:
    ./train_lora.sh <project_name> [dataset_url] [preset]

ARGUMENTS:
    project_name    Name for your LoRA project (required)
    dataset_url     URL to dataset ZIP file (optional)
    preset          Training preset from wan_config.toml (default: $DEFAULT_PRESET)

AVAILABLE PRESETS:
    wan22_single    WAN 2.2 single DiT model
    wan22_dual      WAN 2.2 dual DiT models
    wan21_1b        WAN 2.1 1.3B T2V model (default)
    lowvram         Low VRAM configuration
    test            Quick testing preset

EXAMPLES:
    # Complete pipeline with dataset
    ./train_lora.sh myproject "https://hf.co/datasets/user/data/resolve/main/videos.zip"
    
    # Quick training with custom preset
    ./train_lora.sh myproject "" wan22_single
    
    # Just training (assuming dataset already exists)
    ./train_lora.sh myproject

ENVIRONMENT:
    HF_TOKEN        Hugging Face API token (required)

REQUIREMENTS:
    - ffmpeg installed: apt-get install -y ffmpeg
    - Python dependencies: pip install -r requirements.txt
    - CUDA-compatible GPU for training

EOF
}

# Check if help requested
if [[ "$1" == "-h" || "$1" == "--help" || "$1" == "help" ]]; then
    show_help
    exit 0
fi

# Check arguments
if [[ $# -lt 1 ]]; then
    log_error "Project name is required!"
    echo
    show_help
    exit 1
fi

PROJECT_NAME="$1"
DATASET_URL="${2:-}"
PRESET="${3:-$DEFAULT_PRESET}"

# Validate project name
if [[ ! "$PROJECT_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
    log_error "Invalid project name. Use only letters, numbers, underscore and hyphen."
    exit 1
fi

log_info "Starting WAN LoRA training pipeline..."
log_info "Project: $PROJECT_NAME"
log_info "Preset: $PRESET"
if [[ -n "$DATASET_URL" ]]; then
    log_info "Dataset: $DATASET_URL"
else
    log_info "Dataset: Using existing data or manual upload required"
fi

# Check dependencies
log_info "Checking system dependencies..."

# Check Python
if ! command -v python3 &> /dev/null; then
    log_error "Python 3 not found. Please install Python 3.11+"
    exit 1
fi

# Check ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    log_error "ffmpeg not found. Please install: apt-get install -y ffmpeg"
    exit 1
fi

# Check git
if ! command -v git &> /dev/null; then
    log_error "git not found. Please install git"
    exit 1
fi

# Check HF token
if [[ -z "$HF_TOKEN" ]]; then
    log_error "HF_TOKEN environment variable not set"
    log_error "Please set: export HF_TOKEN='your_token_here'"
    exit 1
fi

log_success "All dependencies found"

# Create workspace if needed
if [[ ! -d "$WORKSPACE_DIR" ]]; then
    log_info "Creating workspace directory: $WORKSPACE_DIR"
    mkdir -p "$WORKSPACE_DIR"
fi

# Change to script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check required files
REQUIRED_FILES=(
    "models_download.py"
    "project.py"
    "downloader.py"
    "process_videos.py"
    "musubi_install.py"
    "wan_trainer.py"
    "hf_uploader.py"
    "wan_config.toml"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$file" ]]; then
        log_error "Required file not found: $file"
        exit 1
    fi
done

log_success "All required files found"

# Build maestro command
MAESTRO_CMD=(
    "python3" "maestro.py" "$PROJECT_NAME"
    "--preset" "$PRESET"
)

if [[ -n "$DATASET_URL" ]]; then
    MAESTRO_CMD+=("--dataset-url" "$DATASET_URL")
fi

# Ask user for confirmation
echo
log_info "Ready to start training pipeline with the following configuration:"
echo "  Project Name: $PROJECT_NAME"
echo "  Preset: $PRESET"
echo "  Dataset URL: ${DATASET_URL:-"(none - manual upload required)"}"
echo "  Workspace: $WORKSPACE_DIR"
echo
read -p "Continue? (y/N) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    log_info "Cancelled by user"
    exit 0
fi

# Execute the maestro script
log_info "Executing maestro script..."
echo "Command: ${MAESTRO_CMD[*]}"
echo

if "${MAESTRO_CMD[@]}"; then
    echo
    log_success "🎉 LoRA training pipeline completed successfully!"
    log_success "Check your results in: $WORKSPACE_DIR/projects/$PROJECT_NAME/output/"
    echo
    log_info "Next steps:"
    echo "  1. Test your LoRA model"
    echo "  2. Check the uploaded model on Hugging Face"
    echo "  3. Download and use in your preferred inference tool"
else
    echo
    log_error "Pipeline failed. Check the error messages above."
    exit 1
fi
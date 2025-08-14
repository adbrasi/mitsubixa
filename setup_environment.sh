#!/bin/bash
# WAN LoRA Trainer - Environment Setup Script
# Helps set up the environment on Ubuntu 22.04 systems

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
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

log_header() {
    echo -e "${PURPLE}$1${NC}"
}

# Print header
echo -e "${PURPLE}╔══════════════════════════════════════════╗${NC}"
echo -e "${PURPLE}║       WAN LoRA Trainer Setup            ║${NC}"
echo -e "${PURPLE}║   Environment Configuration Script      ║${NC}"
echo -e "${PURPLE}╚══════════════════════════════════════════╝${NC}"
echo

# Check if we're on Ubuntu
if [[ -f /etc/os-release ]]; then
    . /etc/os-release
    if [[ "$ID" != "ubuntu" ]]; then
        log_warning "This script is designed for Ubuntu. Your system: $PRETTY_NAME"
        log_info "Commands may need adjustment for your distribution."
        echo
    fi
fi

# Check for sudo access
log_header "🔐 Checking sudo access..."
if sudo -n true 2>/dev/null; then
    log_success "Sudo access confirmed"
else
    log_info "This script may require sudo for installing system packages"
    echo "Please enter your password when prompted."
fi
echo

# 1. System Package Installation
log_header "📦 Installing system dependencies..."

# Update package list
log_info "Updating package list..."
sudo apt-get update

# Install essential packages
PACKAGES="ffmpeg git python3 python3-pip curl wget"
log_info "Installing packages: $PACKAGES"

for package in $PACKAGES; do
    if dpkg -l | grep -q "^ii  $package "; then
        log_success "$package is already installed"
    else
        log_info "Installing $package..."
        sudo apt-get install -y $package
        if [[ $? -eq 0 ]]; then
            log_success "$package installed successfully"
        else
            log_error "Failed to install $package"
            exit 1
        fi
    fi
done

echo

# 2. Python Dependencies
log_header "🐍 Installing Python dependencies..."

if [[ -f "requirements.txt" ]]; then
    log_info "Installing Python packages from requirements.txt..."
    pip3 install -r requirements.txt
    if [[ $? -eq 0 ]]; then
        log_success "Python dependencies installed"
    else
        log_error "Failed to install Python dependencies"
        exit 1
    fi
else
    log_warning "requirements.txt not found"
    log_info "Installing essential packages manually..."
    pip3 install gradio requests tqdm huggingface_hub toml
fi

echo

# 3. HF Token Setup
log_header "🔑 Hugging Face Token Setup..."

# Check if token is already set
if python3 -c "from env_helper import get_hf_token; exit(0 if get_hf_token() else 1)" 2>/dev/null; then
    log_success "HF_TOKEN is already configured"
    TOKEN=$(python3 -c "from env_helper import get_hf_token; token=get_hf_token(); print(f'{token[:10]}...{token[-4:]}' if token else 'None')" 2>/dev/null || echo "configured")
    log_info "Current token: $TOKEN"
else
    log_info "HF_TOKEN not found. Let's set it up."
    echo
    echo "You need a Hugging Face token to download models and datasets."
    echo "Get your token from: ${BLUE}https://huggingface.co/settings/tokens${NC}"
    echo
    
    read -p "Do you want to set up your HF token now? (y/N): " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo
        echo "Please enter your Hugging Face token:"
        echo "It should start with 'hf_' and be about 37 characters long"
        read -s -p "HF_TOKEN: " HF_TOKEN
        echo
        
        if [[ -n "$HF_TOKEN" && "$HF_TOKEN" =~ ^hf_.+ ]]; then
            # Option 1: Add to .bashrc (persistent)
            echo
            echo "Choose how to save your token:"
            echo "1. Add to ~/.bashrc (recommended - persistent across sessions)"
            echo "2. Create .env file (local to this project)"
            echo "3. Set for current session only (temporary)"
            
            read -p "Choose option (1-3): " -n 1 -r
            echo
            
            case $REPLY in
                1)
                    # Add to .bashrc
                    if ! grep -q "HF_TOKEN" ~/.bashrc; then
                        echo "export HF_TOKEN=\"$HF_TOKEN\"" >> ~/.bashrc
                        log_success "HF_TOKEN added to ~/.bashrc"
                        log_info "Run 'source ~/.bashrc' or restart your terminal"
                    else
                        log_warning "HF_TOKEN already exists in ~/.bashrc"
                        log_info "You may need to update it manually"
                    fi
                    ;;
                2)
                    # Create .env file
                    echo "HF_TOKEN=$HF_TOKEN" > .env
                    log_success "HF_TOKEN saved to .env file"
                    ;;
                3)
                    # Set for current session
                    export HF_TOKEN="$HF_TOKEN"
                    log_success "HF_TOKEN set for current session"
                    log_warning "This will be lost when you close the terminal"
                    ;;
                *)
                    log_error "Invalid option"
                    exit 1
                    ;;
            esac
        else
            log_error "Invalid token format. Should start with 'hf_'"
            log_info "You can set it up later using one of these methods:"
            echo "  1. export HF_TOKEN='your_token'"
            echo "  2. echo 'HF_TOKEN=your_token' > .env"
            echo "  3. echo 'export HF_TOKEN=\"your_token\"' >> ~/.bashrc"
        fi
    else
        log_info "Skipping HF token setup. You can set it up later."
        log_info "Methods to set up later:"
        echo "  1. export HF_TOKEN='your_token'"
        echo "  2. echo 'HF_TOKEN=your_token' > .env"
        echo "  3. echo 'export HF_TOKEN=\"your_token\"' >> ~/.bashrc"
    fi
fi

echo

# 4. Workspace Setup
log_header "📁 Workspace Setup..."

WORKSPACE_DIR="/workspace"
if [[ -d "$WORKSPACE_DIR" ]]; then
    log_success "Workspace directory already exists: $WORKSPACE_DIR"
else
    log_info "Creating workspace directory: $WORKSPACE_DIR"
    sudo mkdir -p "$WORKSPACE_DIR"
    sudo chown $USER:$USER "$WORKSPACE_DIR"
    log_success "Workspace created: $WORKSPACE_DIR"
fi

# Create subdirectories
for subdir in "projects" "models"; do
    if [[ ! -d "$WORKSPACE_DIR/$subdir" ]]; then
        mkdir -p "$WORKSPACE_DIR/$subdir"
        log_success "Created $WORKSPACE_DIR/$subdir"
    fi
done

echo

# 5. Verify Installation
log_header "✅ Verifying installation..."

# Run environment check
if [[ -f "env_helper.py" ]]; then
    log_info "Running comprehensive environment check..."
    python3 env_helper.py
else
    log_warning "env_helper.py not found, running basic checks..."
    
    # Basic checks
    echo
    log_info "System verification:"
    
    # Python
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version)
        log_success "Python: $PYTHON_VERSION"
    else
        log_error "Python 3 not found"
    fi
    
    # FFmpeg
    if command -v ffmpeg &> /dev/null; then
        log_success "FFmpeg: Available"
    else
        log_error "FFmpeg not found"
    fi
    
    # Git
    if command -v git &> /dev/null; then
        GIT_VERSION=$(git --version)
        log_success "Git: $GIT_VERSION"
    else
        log_error "Git not found"
    fi
    
    # HF Token
    if [[ -n "$HF_TOKEN" ]] || [[ -f ".env" ]]; then
        log_success "HF_TOKEN: Configured"
    else
        log_warning "HF_TOKEN: Not set"
    fi
fi

echo

# 6. Final Instructions
log_header "🎉 Setup Complete!"

echo "Your WAN LoRA Trainer environment is ready!"
echo
log_info "Next steps:"
echo "  1. If you added HF_TOKEN to ~/.bashrc, run: ${YELLOW}source ~/.bashrc${NC}"
echo "  2. Test the system: ${YELLOW}python3 env_helper.py${NC}"
echo "  3. Start training with one of these interfaces:"
echo "     • Interactive CLI: ${YELLOW}python3 interactive_cli.py${NC}"
echo "     • Web GUI: ${YELLOW}python3 gui.py${NC}"
echo "     • Quick script: ${YELLOW}./train_lora.sh project_name dataset_url${NC}"
echo
log_success "Happy training! 🚀"
# Essential Commands for WAN LoRA Trainer

## System Setup
```bash
# Install system dependencies
apt-get update && apt-get install -y ffmpeg git python3 python3-pip

# Install Python dependencies
pip install -r requirements.txt

# Set Hugging Face token
export HF_TOKEN="your_hf_token_here"
```

## Complete Training Pipeline
```bash
# 1. Download base models
python models_download.py

# 2. Create project structure
python project.py <project_name>

# 3. Download dataset (if needed)
python downloader.py <dataset_url> --ox /workspace/projects/<project_name>/videos --extract

# 4. Process videos and generate captions
python process_videos.py /workspace/projects/<project_name>/videos

# 5. Install musubi-tuner
python musubi_install.py

# 6. Train LoRA model
python wan_trainer.py <preset> /workspace/projects/<project_name>/dataset.toml --output-dir /workspace/projects/<project_name>/output

# 7. Upload to Hugging Face
python hf_uploader.py <project_name>
```

## Individual Component Commands
```bash
# Quick training (testing)
python wan_trainer.py test /workspace/projects/<project>/dataset.toml --only-train

# Cache only (for memory management)
python wan_trainer.py <preset> <dataset> --only-cache-latents
python wan_trainer.py <preset> <dataset> --only-cache-text

# Custom dataset TOML
python create_dataset_toml.py --save-dir /workspace/projects/<project> --project <project>
```

## Available Presets (wan_config.toml)
- `wan22_single`: WAN 2.2 single DiT model
- `wan22_dual`: WAN 2.2 dual DiT models  
- `wan21_1b`: WAN 2.1 1.3B T2V model
- `lowvram`: Low VRAM configuration
- `test`: Quick testing preset

## Common Troubleshooting
```bash
# Check CUDA
nvidia-smi

# Verify musubi installation
python -c "import musubi_tuner; print(musubi_tuner.__file__)"

# Test ffmpeg
ffmpeg -version
```
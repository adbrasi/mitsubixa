# WAN LoRA Trainer - Project Overview

## Purpose
This is a LoRA (Low-Rank Adaptation) training pipeline for WAN (World of Video Generation) models. The project provides a complete workflow to:
- Download and prepare video datasets
- Process videos and generate captions
- Train LoRA models using Musubi-tuner
- Upload trained models to Hugging Face Hub

## Tech Stack
- **Language**: Python 3.11+
- **Key Dependencies**: 
  - huggingface_hub (for model/dataset downloads)
  - requests, tqdm (utilities)
  - accelerate (for distributed training)
  - musubi-tuner (LoRA training framework)
- **External Tools**: 
  - ffmpeg (video processing)
  - git (repository management)
  - CUDA (GPU acceleration)

## Pipeline Steps
1. **models_download.py** - Download base models
2. **project.py** - Initialize project structure
3. **downloader.py** - Download datasets
4. **process_videos.py** - Process videos and generate captions
5. **create_dataset_toml.py** - Create dataset configuration (optional)
6. **musubi_install.py** - Install training framework
7. **wan_trainer.py** - Run LoRA training
8. **hf_uploader.py** - Upload results to Hugging Face

## Directory Structure
```
/workspace/
├── models/           # Base models
├── projects/         # Individual training projects
│   └── <project>/
│       ├── videos/   # Source videos
│       ├── cache/    # Training cache
│       ├── output/   # Training outputs
│       └── files/    # Misc files
└── musubi-tuner/     # Training framework
```
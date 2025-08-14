# System Requirements and Dependencies

## System Dependencies (apt/yum)
```bash
# Essential for video processing
apt-get update && apt-get install -y ffmpeg

# Git for repository management
apt-get install -y git

# Python 3.11+ (usually pre-installed)
apt-get install -y python3 python3-pip
```

## Python Dependencies (requirements.txt)
```
requests>=2.31.0
tqdm>=4.66.0
urllib3>=2.0.0
huggingface_hub[cli]>=0.23.0
hf_transfer>=0.1.6
```

## Additional Python Dependencies (installed via scripts)
- **musubi-tuner**: Installed via `musubi_install.py`
- **accelerate**: Installed with musubi-tuner
- **opencv-python**: Fallback for video processing
- **transformers, diffusers, safetensors**: ML frameworks

## Hardware Requirements
- **GPU**: CUDA-compatible GPU with sufficient VRAM
- **Storage**: Sufficient space for models (~10-50GB) and datasets
- **Memory**: 16GB+ RAM recommended

## Environment Variables
- `HF_TOKEN`: Hugging Face API token for downloads/uploads
- `MUSUBI_DIR`: Custom musubi-tuner installation directory (optional)

## Note on ffmpeg
The `process_videos.py` script requires ffmpeg for video frame extraction. If not available, it falls back to OpenCV, but ffmpeg is strongly recommended for better performance and compatibility.
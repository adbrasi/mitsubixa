#!/usr/bin/env python3
"""
Environment Helper - Load environment variables from multiple sources
"""

import os
from pathlib import Path
from typing import Optional

def load_env_file(env_file: str = ".env") -> dict:
    """Load environment variables from .env file"""
    env_vars = {}
    env_path = Path(env_file)
    
    if env_path.exists():
        try:
            with open(env_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        key = key.strip()
                        value = value.strip().strip('"\'')
                        env_vars[key] = value
        except Exception as e:
            print(f"Warning: Could not load {env_file}: {e}")
    
    return env_vars

def get_hf_token() -> Optional[str]:
    """Get HF token from multiple sources with priority order"""
    
    # Priority 1: Environment variable
    token = os.getenv("HF_TOKEN")
    if token and token.strip() and not token.startswith("hf_your"):
        return token.strip()
    
    # Priority 2: Alternative environment variables
    alt_vars = ["HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
    for var in alt_vars:
        token = os.getenv(var)
        if token and token.strip() and not token.startswith("hf_your"):
            return token.strip()
    
    # Priority 3: .env file
    env_vars = load_env_file()
    token = env_vars.get("HF_TOKEN")
    if token and token.strip() and not token.startswith("hf_your"):
        return token.strip()
    
    # Priority 4: Alternative .env file names
    for env_file in [".env.local", "config.env", "tokens.env"]:
        env_vars = load_env_file(env_file)
        token = env_vars.get("HF_TOKEN")
        if token and token.strip() and not token.startswith("hf_your"):
            return token.strip()
    
    return None

def setup_hf_token() -> bool:
    """Setup HF token and return True if successful"""
    token = get_hf_token()
    
    if token:
        # Set in current environment if not already set
        if not os.getenv("HF_TOKEN"):
            os.environ["HF_TOKEN"] = token
        print("✅ HF_TOKEN loaded successfully")
        return True
    else:
        print("❌ HF_TOKEN not found")
        print("\nPlease set your Hugging Face token using one of these methods:")
        print("1. Environment variable:")
        print("   export HF_TOKEN='hf_your_actual_token'")
        print("\n2. Create a .env file with:")
        print("   echo 'HF_TOKEN=hf_your_actual_token' > .env")
        print("\n3. Add to ~/.bashrc for persistence:")
        print("   echo 'export HF_TOKEN=\"hf_your_actual_token\"' >> ~/.bashrc")
        print("   source ~/.bashrc")
        print("\nGet your token from: https://huggingface.co/settings/tokens")
        return False

def check_system_env() -> dict:
    """Check system environment and return status"""
    import subprocess
    
    status = {
        "hf_token": bool(get_hf_token()),
        "ffmpeg": False,
        "git": False,
        "python": False,
        "nvidia_gpu": False
    }
    
    # Check ffmpeg
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        status["ffmpeg"] = True
    except:
        pass
    
    # Check git
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
        status["git"] = True
    except:
        pass
    
    # Check python
    try:
        subprocess.run(["python3", "--version"], capture_output=True, check=True)
        status["python"] = True
    except:
        pass
    
    # Check NVIDIA GPU
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, check=True)
        if "NVIDIA" in result.stdout.decode():
            status["nvidia_gpu"] = True
    except:
        pass
    
    return status

if __name__ == "__main__":
    print("🔧 Environment Check")
    print("=" * 50)
    
    # Setup HF token
    setup_hf_token()
    
    # Check system
    status = check_system_env()
    
    print(f"\n📊 System Status:")
    print(f"  HF Token: {'✅' if status['hf_token'] else '❌'}")
    print(f"  FFmpeg: {'✅' if status['ffmpeg'] else '❌'}")
    print(f"  Git: {'✅' if status['git'] else '❌'}")
    print(f"  Python 3: {'✅' if status['python'] else '❌'}")
    print(f"  NVIDIA GPU: {'✅' if status['nvidia_gpu'] else '❌'}")
    
    if all(status.values()):
        print(f"\n🎉 All systems ready!")
    else:
        print(f"\n⚠️ Some dependencies missing. Check the ❌ items above.")
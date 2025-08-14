#!/usr/bin/env python3
"""
WAN LoRA Trainer Maestro - Master Orchestration Script
Executes the complete LoRA training pipeline with minimal user input.
"""

import argparse
import os
import sys
import subprocess
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import environment helper
from env_helper import setup_hf_token, check_system_env

# Shared variables - configurable paths and settings
WORKSPACE_DIR = Path("/workspace")
PROJECTS_DIR = WORKSPACE_DIR / "projects"
MODELS_DIR = WORKSPACE_DIR / "models"
MUSUBI_DIR = WORKSPACE_DIR / "musubi-tuner"

# Default settings
DEFAULT_PRESET = "wan21_1b"
DEFAULT_IMAGE_FORMAT = "jpeg"
DEFAULT_OUTPUT_NAME = "lora"

class MaestroLogger:
    """Simple logger for the maestro script"""
    
    @staticmethod
    def info(msg):
        print(f"[MAESTRO] {msg}")
    
    @staticmethod
    def error(msg):
        print(f"[ERROR] {msg}", file=sys.stderr)
    
    @staticmethod
    def step(step_num, total_steps, msg):
        print(f"[STEP {step_num}/{total_steps}] {msg}")

class MaestroOrchestrator:
    """Main orchestrator for the WAN LoRA training pipeline"""
    
    def __init__(self, project_name: str, dataset_url: str = None, preset: str = DEFAULT_PRESET, 
                 concurrent_downloads: bool = True, skip_models_download: bool = False,
                 skip_dataset_download: bool = False, skip_processing: bool = False,
                 skip_training: bool = False, skip_upload: bool = False):
        self.project_name = project_name
        self.dataset_url = dataset_url
        self.preset = preset
        self.concurrent_downloads = concurrent_downloads
        
        # Skip flags for reruns
        self.skip_models_download = skip_models_download
        self.skip_dataset_download = skip_dataset_download
        self.skip_processing = skip_processing
        self.skip_training = skip_training
        self.skip_upload = skip_upload
        
        # Derived paths
        self.project_dir = PROJECTS_DIR / project_name
        self.videos_dir = self.project_dir / "videos"
        self.output_dir = self.project_dir / "output"
        self.dataset_toml = self.project_dir / "dataset.toml"
        
        self.logger = MaestroLogger()

    def run_command(self, cmd: list, step_name: str = "", capture_output: bool = False):
        """Run a command and handle errors"""
        cmd_str = " ".join(cmd)
        if step_name:
            self.logger.info(f"{step_name}: {cmd_str}")
        
        try:
            if capture_output:
                result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                return result.stdout.strip()
            else:
                subprocess.run(cmd, check=True)
                return None
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Command failed: {cmd_str}")
            if hasattr(e, 'stderr') and e.stderr:
                self.logger.error(f"Error output: {e.stderr}")
            raise

    def check_dependencies(self):
        """Check system dependencies"""
        self.logger.info("Checking system dependencies...")
        
        # Setup HF token from multiple sources
        if not setup_hf_token():
            sys.exit(1)
        
        # Check other dependencies
        status = check_system_env()
        
        if not status["ffmpeg"]:
            self.logger.error("✗ ffmpeg not found. Please install:")
            self.logger.error("  Ubuntu/Debian: apt-get install -y ffmpeg")
            self.logger.error("  CentOS/RHEL: yum install -y ffmpeg")
            sys.exit(1)
        self.logger.info("✓ ffmpeg found")
        
        if not status["git"]:
            self.logger.error("✗ git not found. Please install git")
            sys.exit(1)
        self.logger.info("✓ git found")
        
        if status["nvidia_gpu"]:
            self.logger.info("✓ NVIDIA GPU detected")
        else:
            self.logger.info("⚠ No NVIDIA GPU detected (CPU training will be very slow)")

    def step1_download_models(self):
        """Step 1: Download base models"""
        if self.skip_models_download:
            self.logger.step(1, 8, "Skipping models download")
            return
        
        self.logger.step(1, 8, "Downloading base models")
        self.run_command(["python", "models_download.py"], "Models download")

    def step2_create_project(self):
        """Step 2: Create project structure"""
        self.logger.step(2, 8, f"Creating project structure for '{self.project_name}'")
        videos_path = self.run_command(
            ["python", "project.py", self.project_name], 
            "Project creation", 
            capture_output=True
        )
        self.logger.info(f"Videos directory: {videos_path}")
        return videos_path

    def step3_download_dataset(self):
        """Step 3: Download dataset (if URL provided)"""
        if self.skip_dataset_download or not self.dataset_url:
            self.logger.step(3, 8, "Skipping dataset download")
            return
        
        self.logger.step(3, 8, f"Downloading dataset from {self.dataset_url}")
        self.run_command([
            "python", "downloader.py", self.dataset_url,
            "--ox", str(self.videos_dir),
            "--extract"
        ], "Dataset download")

    def step4_process_videos(self):
        """Step 4: Process videos and generate captions"""
        if self.skip_processing:
            self.logger.step(4, 8, "Skipping video processing")
            return
        
        self.logger.step(4, 8, "Processing videos and generating captions")
        self.run_command([
            "python", "process_videos.py", 
            str(self.videos_dir),
            "--image-format", DEFAULT_IMAGE_FORMAT
        ], "Video processing")

    def step5_install_musubi(self):
        """Step 5: Install musubi-tuner"""
        self.logger.step(5, 8, "Installing musubi-tuner")
        self.run_command(["python", "musubi_install.py"], "Musubi installation")

    def step6_train_model(self):
        """Step 6: Train LoRA model"""
        if self.skip_training:
            self.logger.step(6, 8, "Skipping training")
            return
        
        self.logger.step(6, 8, f"Training LoRA model with preset '{self.preset}'")
        self.run_command([
            "python", "wan_trainer.py", 
            self.preset,
            str(self.dataset_toml),
            "--output-dir", str(self.output_dir),
            "--output-name", DEFAULT_OUTPUT_NAME
        ], "LoRA training")

    def step7_upload_model(self):
        """Step 7: Upload to Hugging Face"""
        if self.skip_upload:
            self.logger.step(7, 8, "Skipping upload")
            return
        
        self.logger.step(7, 8, "Uploading to Hugging Face Hub")
        self.run_command([
            "python", "hf_uploader.py", self.project_name
        ], "HF upload")

    def step8_cleanup(self):
        """Step 8: Optional cleanup"""
        self.logger.step(8, 8, "Pipeline completed successfully!")
        self.logger.info(f"✓ Project: {self.project_name}")
        self.logger.info(f"✓ Output directory: {self.output_dir}")
        self.logger.info(f"✓ LoRA model: {self.output_dir}/{DEFAULT_OUTPUT_NAME}.safetensors")

    def run_concurrent_downloads(self):
        """Run model and dataset downloads concurrently"""
        if self.skip_models_download and (self.skip_dataset_download or not self.dataset_url):
            return
        
        self.logger.info("Starting concurrent downloads...")
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = []
            
            if not self.skip_models_download:
                futures.append(executor.submit(self.step1_download_models))
            
            if not self.skip_dataset_download and self.dataset_url:
                # Need to create project first for dataset download
                self.step2_create_project()
                futures.append(executor.submit(self.step3_download_dataset))
            
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    self.logger.error(f"Download failed: {e}")
                    raise

    def execute_pipeline(self):
        """Execute the complete pipeline"""
        start_time = time.time()
        
        try:
            # Check dependencies first
            self.check_dependencies()
            
            if self.concurrent_downloads:
                # Run downloads concurrently
                self.run_concurrent_downloads()
                
                # If we didn't create project during concurrent downloads, do it now
                if self.skip_dataset_download or not self.dataset_url:
                    self.step2_create_project()
            else:
                # Run sequentially
                self.step1_download_models()
                self.step2_create_project()
                self.step3_download_dataset()
            
            # Continue with sequential steps
            self.step4_process_videos()
            self.step5_install_musubi()
            self.step6_train_model()
            self.step7_upload_model()
            self.step8_cleanup()
            
            duration = time.time() - start_time
            self.logger.info(f"🎉 Pipeline completed in {duration:.1f} seconds!")
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="WAN LoRA Trainer Maestro - Master orchestration script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Complete pipeline with dataset
  python maestro.py myproject --dataset-url "https://hf.co/datasets/user/data/resolve/main/videos.zip"
  
  # Quick training with preset
  python maestro.py myproject --preset wan22_single --skip-models-download
  
  # Rerun just training
  python maestro.py myproject --skip-models-download --skip-dataset-download --skip-processing
        """
    )
    
    # Required arguments
    parser.add_argument("project_name", help="Name of the project to create/train")
    
    # Optional arguments
    parser.add_argument("--dataset-url", help="URL to dataset ZIP file")
    parser.add_argument("--preset", default=DEFAULT_PRESET, 
                       help=f"Training preset from wan_config.toml (default: {DEFAULT_PRESET})")
    
    # Execution options
    parser.add_argument("--no-concurrent", action="store_true", 
                       help="Disable concurrent downloads (run sequentially)")
    
    # Skip options for reruns
    parser.add_argument("--skip-models-download", action="store_true",
                       help="Skip downloading base models")
    parser.add_argument("--skip-dataset-download", action="store_true",
                       help="Skip downloading dataset")
    parser.add_argument("--skip-processing", action="store_true",
                       help="Skip video processing and captioning")
    parser.add_argument("--skip-training", action="store_true",
                       help="Skip LoRA training")
    parser.add_argument("--skip-upload", action="store_true",
                       help="Skip uploading to Hugging Face")
    
    args = parser.parse_args()
    
    # Create orchestrator
    orchestrator = MaestroOrchestrator(
        project_name=args.project_name,
        dataset_url=args.dataset_url,
        preset=args.preset,
        concurrent_downloads=not args.no_concurrent,
        skip_models_download=args.skip_models_download,
        skip_dataset_download=args.skip_dataset_download,
        skip_processing=args.skip_processing,
        skip_training=args.skip_training,
        skip_upload=args.skip_upload
    )
    
    # Execute pipeline
    orchestrator.execute_pipeline()

if __name__ == "__main__":
    main()
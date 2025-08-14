#!/usr/bin/env python3
"""
WAN LoRA Trainer GUI - Gradio Web Interface
A user-friendly web interface for the WAN LoRA training pipeline.
"""

import gradio as gr
import subprocess
import threading
import time
import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import toml

# Import our orchestrator
from maestro import MaestroOrchestrator, MaestroLogger
from env_helper import setup_hf_token, get_hf_token, check_system_env

# Configuration
WORKSPACE_DIR = Path("/workspace")
PROJECTS_DIR = WORKSPACE_DIR / "projects"
CONFIG_FILE = "wan_config.toml"

class TrainingGUI:
    """Gradio GUI for WAN LoRA Training Pipeline"""
    
    def __init__(self):
        self.logger = MaestroLogger()
        self.current_process = None
        self.training_logs = []
        
        # Load available presets
        self.presets = self.load_presets()
        
    def load_presets(self) -> List[str]:
        """Load available presets from config file"""
        try:
            if Path(CONFIG_FILE).exists():
                config = toml.load(CONFIG_FILE)
                return list(config.keys())
            else:
                return ["wan21_1b", "wan22_single", "wan22_dual", "lowvram", "test"]
        except Exception as e:
            self.logger.error(f"Failed to load presets: {e}")
            return ["wan21_1b", "wan22_single", "wan22_dual", "lowvram", "test"]
    
    def get_project_list(self) -> List[str]:
        """Get list of existing projects"""
        try:
            if PROJECTS_DIR.exists():
                return [p.name for p in PROJECTS_DIR.iterdir() if p.is_dir()]
            return []
        except Exception:
            return []
    
    def get_preset_choices_with_details(self) -> List[tuple]:
        """Get preset choices with detailed descriptions - loads fresh from TOML"""
        # Always reload presets from file to get latest
        current_presets = self.load_presets()
        
        if not current_presets:
            return [
                ("wan21_1b - WAN 2.1 T2V 1.3B (Recommended)", "wan21_1b"),
                ("wan22_single - WAN 2.2 Single DiT", "wan22_single"), 
                ("wan22_dual - WAN 2.2 Dual DiT (Advanced)", "wan22_dual"),
                ("lowvram - Low VRAM Optimized", "lowvram"),
                ("test - Quick Test (2 epochs)", "test")
            ]
        
        choices = []
        for preset_name in current_presets:
            details = self.get_preset_summary(preset_name)
            choices.append((f"{preset_name} - {details}", preset_name))
        
        return choices
    
    def get_preset_summary(self, preset_name: str) -> str:
        """Get a short summary of a preset - always loads fresh from TOML"""
        try:
            if Path("wan_config.toml").exists():
                # Always reload to get latest changes
                config = toml.load("wan_config.toml")
                preset = config.get(preset_name, {})
                
                if preset:
                    version = preset.get('wan_version', '?')
                    mode = preset.get('mode', 'unknown')
                    epochs = preset.get('epochs', '?')
                    lr = preset.get('lr', '?')
                    lora_dim = preset.get('lora_dim', '?')
                    
                    return f"WAN {version} {mode.upper()}, {epochs}ep, lr={lr}, dim={lora_dim}"
            
        except Exception:
            pass
        
        # Fallback descriptions
        descriptions = {
            "wan21_1b": "WAN 2.1 T2V, 16ep, lr=2e-4, dim=32 (Recommended)",
            "wan22_single": "WAN 2.2 I2V Single, 16ep, lr=2e-4, dim=32",
            "wan22_dual": "WAN 2.2 I2V Dual, 16ep, lr=2e-4, dim=32 (Advanced)",
            "lowvram": "WAN 2.2 I2V, 16ep, lr=1e-4, dim=16 (Low VRAM)",
            "test": "WAN 2.2 I2V, 2ep, lr=5e-4, dim=16 (Quick Test)"
        }
        
        return descriptions.get(preset_name, "Custom configuration")
    
    def get_preset_details(self, preset_name: str) -> str:
        """Get detailed information about a preset - always loads fresh from TOML"""
        if not preset_name:
            return ""
        
        try:
            if Path("wan_config.toml").exists():
                # Always reload to get latest changes
                config = toml.load("wan_config.toml")
                preset = config.get(preset_name, {})
                
                if preset:
                    details = [f"📋 Preset: {preset_name}"]
                    details.append(f"🤖 Model: WAN {preset.get('wan_version', '?')} {preset.get('mode', 'unknown').upper()}")
                    
                    if preset.get('dual_dit'):
                        details.append(f"🧠 Architecture: Dual DiT (Advanced)")
                    else:
                        details.append(f"🧠 Architecture: Single DiT")
                    
                    details.append(f"🎯 Training:")
                    details.append(f"  • Epochs: {preset.get('epochs', '?')}")
                    details.append(f"  • Learning Rate: {preset.get('lr', '?')}")
                    details.append(f"  • LoRA Dimension: {preset.get('lora_dim', '?')}")
                    details.append(f"  • Precision: {preset.get('precision', 'bf16')}")
                    details.append(f"  • Optimizer: {preset.get('optimizer', 'adamw8bit')}")
                    details.append(f"  • Text Batch Size: {preset.get('text_batch_size', '16')}")
                    details.append(f"  • Save Every: {preset.get('save_every', '1')} epochs")
                    
                    # VRAM optimizations
                    vram_opts = []
                    if preset.get('fp8_t5'):
                        vram_opts.append("FP8 T5")
                    if preset.get('grad_checkpoint'):
                        vram_opts.append("Gradient Checkpointing")
                    if preset.get('vae_cache_cpu'):
                        vram_opts.append("VAE CPU Cache")
                    if vram_opts:
                        details.append(f"💾 VRAM Optimizations: {', '.join(vram_opts)}")
                    
                    # Estimate training time
                    details.append(f"⏱️ Estimated Training Time:")
                    epochs = preset.get('epochs', 16)
                    if epochs <= 2:
                        details.append(f"  • ~10-30 minutes (test)")
                    elif epochs <= 8:
                        details.append(f"  • ~1-3 hours")
                    elif epochs <= 16:
                        details.append(f"  • ~2-6 hours")
                    else:
                        details.append(f"  • ~{epochs//8}-{epochs//4} hours")
                    
                    # Best for recommendation
                    if preset_name == "wan21_1b":
                        details.append(f"💡 Best for: Beginners, balanced quality/speed")
                    elif preset_name == "test":
                        details.append(f"💡 Best for: Testing setup, quick experiments")
                    elif "lowvram" in preset_name:
                        details.append(f"💡 Best for: GPUs with limited VRAM")
                    elif "dual" in preset_name:
                        details.append(f"💡 Best for: Advanced users, highest quality")
                    else:
                        details.append(f"💡 Best for: High quality training")
                    
                    return "\n".join(details)
        except Exception as e:
            pass
        
        # Fallback detailed descriptions
        fallback_details = {
            "wan21_1b": """📋 Preset: wan21_1b
🤖 Model: WAN 2.1 T2V (Text-to-Video)
🧠 Architecture: Single DiT (1.3B parameters)
🎯 Training:
  • Epochs: 16
  • Learning Rate: 2e-4  
  • LoRA Dimension: 32
  • Precision: bf16
  • Optimizer: adamw8bit
⏱️ Training Time: ~2-4 hours
💡 Best for: Beginners, balanced quality/speed""",

            "wan22_single": """📋 Preset: wan22_single  
🤖 Model: WAN 2.2 I2V (Image-to-Video)
🧠 Architecture: Single DiT (14B parameters)
🎯 Training:
  • Epochs: 16
  • Learning Rate: 2e-4
  • LoRA Dimension: 32  
  • Precision: bf16
  • Optimizer: adamw8bit
⏱️ Training Time: ~3-5 hours
💡 Best for: High quality, single model""",

            "wan22_dual": """📋 Preset: wan22_dual
🤖 Model: WAN 2.2 I2V (Image-to-Video) 
🧠 Architecture: Dual DiT (Low + High Noise)
🎯 Training:
  • Epochs: 16
  • Learning Rate: 2e-4
  • LoRA Dimension: 32
  • Precision: bf16
  • Optimizer: adamw8bit
⏱️ Training Time: ~4-8 hours
💡 Best for: Advanced users, highest quality""",

            "lowvram": """📋 Preset: lowvram
🤖 Model: WAN 2.2 I2V (Image-to-Video)
🧠 Architecture: Single DiT (14B parameters)
🎯 Training:
  • Epochs: 16
  • Learning Rate: 1e-4 (conservative)
  • LoRA Dimension: 16 (smaller)
  • Precision: fp16
  • Optimizer: adamw8bit
💾 VRAM Optimizations: FP8 T5, Gradient checkpointing
⏱️ Training Time: ~3-6 hours (slower but uses less VRAM)
💡 Best for: GPUs with 8GB or less VRAM""",

            "test": """📋 Preset: test
🤖 Model: WAN 2.2 I2V (Image-to-Video)
🧠 Architecture: Single DiT (14B parameters)
🎯 Training:
  • Epochs: 2 (quick test)
  • Learning Rate: 5e-4 (faster)
  • LoRA Dimension: 16
  • Precision: bf16
  • Optimizer: adamw8bit
⏱️ Training Time: ~15-30 minutes
💡 Best for: Testing setup, quick experiments"""
        }
        
        return fallback_details.get(preset_name, f"Custom preset: {preset_name}")
    
    def get_project_info(self, project_name: str) -> str:
        """Get information about an existing project"""
        if not project_name:
            return ""
        
        project_path = PROJECTS_DIR / project_name
        if not project_path.exists():
            return f"Project '{project_name}' does not exist."
        
        info_lines = [f"📁 Project: {project_name}"]
        
        # Check directories
        subdirs = ["videos", "cache", "output", "files"]
        for subdir in subdirs:
            subdir_path = project_path / subdir
            if subdir_path.exists():
                count = len(list(subdir_path.iterdir())) if subdir_path.is_dir() else 0
                info_lines.append(f"  {subdir}/: {count} items")
            else:
                info_lines.append(f"  {subdir}/: missing")
        
        # Check for dataset.toml
        dataset_toml = project_path / "dataset.toml"
        if dataset_toml.exists():
            info_lines.append("  ✓ dataset.toml exists")
        else:
            info_lines.append("  ✗ dataset.toml missing")
        
        # Check for trained models
        output_dir = project_path / "output"
        if output_dir.exists():
            safetensors_files = list(output_dir.glob("*.safetensors"))
            if safetensors_files:
                info_lines.append(f"  🎯 {len(safetensors_files)} trained models found")
                for model in safetensors_files[:3]:  # Show first 3
                    info_lines.append(f"    - {model.name}")
                if len(safetensors_files) > 3:
                    info_lines.append(f"    ... and {len(safetensors_files) - 3} more")
            else:
                info_lines.append("  📦 No trained models found")
        
        return "\n".join(info_lines)
    
    def run_quick_pipeline(
        self,
        project_name: str,
        dataset_url: str, 
        preset: str,
        progress=gr.Progress()
    ) -> Tuple[str, str]:
        """Run the quick training pipeline"""
        return self.run_pipeline(
            project_name=project_name,
            dataset_url=dataset_url,
            preset=preset,
            concurrent_downloads=True,
            skip_models=False,
            skip_dataset=False,
            skip_processing=False,
            skip_training=False,
            skip_upload=False,
            progress=progress
        )
    
    def run_advanced_pipeline(
        self,
        project_name: str,
        dataset_url: str,
        preset: str,
        learning_rate: str,
        epochs: int,
        lora_dim: int,
        text_batch_size: int,
        save_every: int,
        output_name: str,
        precision: str,
        optimizer: str,
        fp8_t5: bool,
        grad_checkpoint: bool,
        concurrent_downloads: bool,
        skip_models: bool,
        skip_dataset: bool,
        skip_processing: bool,
        skip_training: bool,
        skip_upload: bool,
        custom_args: str,
        train_args: str,
        cache_latents_args: str,
        cache_text_args: str,
        progress=gr.Progress()
    ) -> Tuple[str, str]:
        """Run advanced training with custom parameters"""
        
        # Create custom preset if parameters differ from defaults or custom args are provided
        custom_preset_name = None
        has_custom_args = (custom_args.strip() or train_args.strip() or 
                          cache_latents_args.strip() or cache_text_args.strip())
        
        if (learning_rate != "2e-4" or epochs != 16 or lora_dim != 32 or 
            text_batch_size != 16 or save_every != 1 or 
            precision != "bf16" or optimizer != "adamw8bit" or 
            fp8_t5 or grad_checkpoint or has_custom_args):
            
            custom_preset_name = self.create_custom_preset(
                project_name, preset, learning_rate, epochs, lora_dim,
                text_batch_size, save_every, precision, optimizer, 
                fp8_t5, grad_checkpoint, custom_args, train_args,
                cache_latents_args, cache_text_args
            )
        
        # Use custom preset if created, otherwise use selected preset
        final_preset = custom_preset_name if custom_preset_name else preset
        
        return self.run_pipeline(
            project_name=project_name,
            dataset_url=dataset_url,
            preset=final_preset,
            concurrent_downloads=concurrent_downloads,
            skip_models=skip_models,
            skip_dataset=skip_dataset,
            skip_processing=skip_processing,
            skip_training=skip_training,
            skip_upload=skip_upload,
            progress=progress,
            output_name=output_name
        )
    
    def create_custom_preset(self, project_name: str, base_preset: str, 
                           learning_rate: str, epochs: int, lora_dim: int,
                           text_batch_size: int, save_every: int, 
                           precision: str, optimizer: str,
                           fp8_t5: bool, grad_checkpoint: bool,
                           custom_args: str, train_args: str,
                           cache_latents_args: str, cache_text_args: str) -> str:
        """Create a custom training preset"""
        import toml
        
        # Load base preset configuration
        base_config = {}
        if Path("wan_config.toml").exists():
            try:
                all_presets = toml.load("wan_config.toml")
                base_config = all_presets.get(base_preset, {})
            except:
                pass
        
        # Create custom preset name
        custom_preset_name = f"custom_{project_name}"
        
        # Build custom configuration
        custom_config = {
            custom_preset_name: {
                # Inherit base configuration
                **base_config,
                
                # Override with custom parameters
                "lr": learning_rate,
                "epochs": epochs,
                "lora_dim": lora_dim,
                "text_batch_size": text_batch_size,
                "save_every": save_every,
                "precision": precision,
                "optimizer": optimizer,
                "fp8_t5": fp8_t5,
                "grad_checkpoint": grad_checkpoint,
            }
        }
        
        # Add custom args if provided
        preset_config = custom_config[custom_preset_name]
        if custom_args.strip():
            preset_config["args"] = custom_args.strip()
        if train_args.strip():
            preset_config["train_args"] = train_args.strip()
        if cache_latents_args.strip():
            preset_config["cache_latents_args"] = cache_latents_args.strip()
        if cache_text_args.strip():
            preset_config["cache_text_args"] = cache_text_args.strip()
        
        # Save custom preset
        custom_file = f"custom_preset_{project_name}.toml"
        try:
            with open(custom_file, 'w') as f:
                toml.dump(custom_config, f)
            return custom_preset_name
        except Exception as e:
            self.logger.error(f"Failed to create custom preset: {e}")
            return base_preset
    
    def run_pipeline(
        self, 
        project_name: str, 
        dataset_url: str, 
        preset: str,
        concurrent_downloads: bool,
        skip_models: bool,
        skip_dataset: bool, 
        skip_processing: bool,
        skip_training: bool,
        skip_upload: bool,
        progress=gr.Progress(),
        output_name: str = "lora"
    ) -> Tuple[str, str]:
        """Run the training pipeline with progress tracking"""
        
        if not project_name.strip():
            return "❌ Error: Project name is required", ""
        
        project_name = project_name.strip()
        dataset_url = dataset_url.strip() if dataset_url else None
        
        # Validate project name
        if not project_name.replace("_", "").replace("-", "").isalnum():
            return "❌ Error: Project name must contain only letters, numbers, underscore, and hyphen", ""
        
        # Check HF token
        if not get_hf_token():
            return "❌ Error: HF_TOKEN not found. Please set it in environment variables or .env file", ""
        
        try:
            progress(0, desc="Initializing...")
            
            # Create orchestrator
            orchestrator = MaestroOrchestrator(
                project_name=project_name,
                dataset_url=dataset_url,
                preset=preset,
                concurrent_downloads=concurrent_downloads,
                skip_models_download=skip_models,
                skip_dataset_download=skip_dataset,
                skip_processing=skip_processing,
                skip_training=skip_training,
                skip_upload=skip_upload
            )
            
            # Track progress through steps
            total_steps = 8
            current_step = 0
            
            def update_progress(step_name: str):
                nonlocal current_step
                current_step += 1
                progress(current_step / total_steps, desc=f"Step {current_step}/{total_steps}: {step_name}")
            
            # Run dependency check
            update_progress("Checking dependencies")
            orchestrator.check_dependencies()
            
            # Execute pipeline with progress updates
            if orchestrator.concurrent_downloads:
                update_progress("Concurrent downloads")
                orchestrator.run_concurrent_downloads()
                if orchestrator.skip_dataset_download or not orchestrator.dataset_url:
                    update_progress("Creating project")
                    orchestrator.step2_create_project()
            else:
                update_progress("Downloading models")
                orchestrator.step1_download_models()
                update_progress("Creating project")
                orchestrator.step2_create_project()
                update_progress("Downloading dataset")
                orchestrator.step3_download_dataset()
            
            update_progress("Processing videos")
            orchestrator.step4_process_videos()
            
            update_progress("Installing musubi")
            orchestrator.step5_install_musubi()
            
            update_progress("Training model")
            orchestrator.step6_train_model()
            
            update_progress("Uploading to HF")
            orchestrator.step7_upload_model()
            
            update_progress("Completing")
            orchestrator.step8_cleanup()
            
            progress(1.0, desc="✅ Pipeline completed!")
            
            # Get final project info
            project_info = self.get_project_info(project_name)
            
            return f"🎉 Training pipeline completed successfully!\n\nProject: {project_name}\nPreset: {preset}\nOutput: /workspace/projects/{project_name}/output/", project_info
            
        except Exception as e:
            progress(1.0, desc="❌ Pipeline failed")
            return f"❌ Pipeline failed: {str(e)}", ""
    
    def run_individual_script(self, script_name: str, args: str) -> str:
        """Run an individual script with arguments"""
        try:
            cmd = ["python", script_name] + args.split() if args else ["python", script_name]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                return f"✅ {script_name} completed successfully\n\nOutput:\n{result.stdout}"
            else:
                return f"❌ {script_name} failed\n\nError:\n{result.stderr}"
        except subprocess.TimeoutExpired:
            return f"⏰ {script_name} timed out (5 minutes limit)"
        except Exception as e:
            return f"❌ Error running {script_name}: {str(e)}"
    
    def check_system_status(self) -> str:
        """Check system dependencies and status"""
        status_lines = ["🔧 System Status Check\n"]
        
        # Use environment helper for comprehensive check
        status = check_system_env()
        
        # Python
        if status["python"]:
            try:
                result = subprocess.run(["python3", "--version"], capture_output=True, text=True)
                status_lines.append(f"✅ Python: {result.stdout.strip()}")
            except:
                status_lines.append("✅ Python: Available")
        else:
            status_lines.append("❌ Python: Not found")
        
        # FFmpeg
        if status["ffmpeg"]:
            try:
                result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
                version = result.stdout.split('\n')[0]
                status_lines.append(f"✅ FFmpeg: {version}")
            except:
                status_lines.append("✅ FFmpeg: Available")
        else:
            status_lines.append("❌ FFmpeg: Not found")
            status_lines.append("    📝 Install with: apt-get install -y ffmpeg")
        
        # Git
        if status["git"]:
            try:
                result = subprocess.run(["git", "--version"], capture_output=True, text=True)
                status_lines.append(f"✅ Git: {result.stdout.strip()}")
            except:
                status_lines.append("✅ Git: Available")
        else:
            status_lines.append("❌ Git: Not found")
        
        # HF Token
        token = get_hf_token()
        if token:
            status_lines.append("✅ HF_TOKEN: Found and loaded")
            if token.startswith("hf_"):
                status_lines.append(f"    🔑 Token: {token[:10]}...{token[-4:]}")
        else:
            status_lines.append("❌ HF_TOKEN: Not found")
            status_lines.append("    📝 Solutions:")
            status_lines.append("      1. export HF_TOKEN='hf_your_token'")
            status_lines.append("      2. Create .env file: echo 'HF_TOKEN=hf_your_token' > .env")
            status_lines.append("      3. Add to ~/.bashrc for persistence")
            status_lines.append("    🌐 Get token: https://huggingface.co/settings/tokens")
        
        # Workspace
        if WORKSPACE_DIR.exists():
            status_lines.append(f"✅ Workspace: {WORKSPACE_DIR}")
        else:
            status_lines.append(f"⚠️ Workspace: {WORKSPACE_DIR} (will be created)")
        
        # GPU
        if status["nvidia_gpu"]:
            try:
                result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
                gpu_lines = [line for line in result.stdout.split('\n') if 'MiB' in line and 'C' in line]
                if gpu_lines:
                    status_lines.append("✅ GPU: NVIDIA GPU detected")
                    for line in gpu_lines[:2]:  # Show first 2 GPUs
                        if '|' in line:
                            parts = line.split('|')
                            if len(parts) >= 3:
                                memory_part = parts[2].strip()
                                status_lines.append(f"    {memory_part}")
                else:
                    status_lines.append("✅ GPU: NVIDIA drivers available")
            except:
                status_lines.append("✅ GPU: NVIDIA GPU available")
        else:
            status_lines.append("⚠️ GPU: No NVIDIA GPU detected")
            status_lines.append("    📝 Training will be very slow on CPU")
        
        # Overall status
        critical_items = [status["hf_token"], status["ffmpeg"], status["git"], status["python"]]
        if all(critical_items):
            status_lines.append(f"\n🎉 System ready for training!")
        else:
            status_lines.append(f"\n⚠️ Please fix the ❌ items above before training")
        
        return "\n".join(status_lines)
    
    def create_interface(self):
        """Create and return the Gradio interface"""
        
        with gr.Blocks(
            title="WAN LoRA Trainer",
            theme=gr.themes.Soft(),
            css="""
            .main-container { max-width: 1200px; margin: 0 auto; }
            .status-box { background-color: #f8f9fa; padding: 15px; border-radius: 8px; }
            .error-box { background-color: #fff5f5; border: 1px solid #fed7d7; padding: 15px; border-radius: 8px; }
            .success-box { background-color: #f0fff4; border: 1px solid #9ae6b4; padding: 15px; border-radius: 8px; }
            """
        ) as demo:
            
            gr.Markdown("""
            # 🚀 WAN LoRA Trainer GUI
            
            **Complete LoRA training pipeline for WAN (World of Video Generation) models**
            
            Train custom LoRA models with a user-friendly web interface.
            """)
            
            with gr.Tabs():
                # Quick Training Tab
                with gr.Tab("⚡ Quick Training", id="quick"):
                    gr.Markdown("""
                    ### 🚀 Quick LoRA Training
                    **Get started fast with minimal configuration**
                    """)
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            # Essential inputs only
                            quick_project_name = gr.Textbox(
                                label="Project Name",
                                placeholder="my_lora_project",
                            )
                            
                            quick_dataset_url = gr.Textbox(
                                label="Dataset URL",
                                placeholder="https://huggingface.co/datasets/user/data/resolve/main/videos.zip",
                            )
                            
                            quick_preset = gr.Dropdown(
                                label="Training Preset",
                                choices=self.get_preset_choices_with_details(),
                                value="wan21_1b",
                            )
                            
                            preset_details = gr.Textbox(
                                label="Preset Details",
                                lines=6,
                                interactive=False,
                                value=self.get_preset_details("wan21_1b"),
                                show_copy_button=True
                            )
                            
                            refresh_presets_btn = gr.Button(
                                "🔄 Refresh Presets", 
                                size="sm"
                            )
                            
                            quick_run_btn = gr.Button(
                                "🚀 Start Quick Training",
                                variant="primary",
                                size="lg"
                            )
                        
                        with gr.Column(scale=1):
                            gr.Markdown("### 📊 Training Status")
                            
                            quick_project_info = gr.Textbox(
                                label="Project Information",
                                lines=8,
                                interactive=False,
                                show_copy_button=True
                            )
                            
                            quick_existing_projects = gr.Dropdown(
                                label="Load Existing Project",
                                choices=self.get_project_list(),
                                interactive=True,
                            )
                    
                    quick_output = gr.Textbox(
                        label="Training Progress",
                        lines=6,
                        interactive=False,
                        show_copy_button=True
                    )
                
                # Advanced Training Tab  
                with gr.Tab("🎛️ Advanced Training", id="advanced"):
                    gr.Markdown("""
                    ### 🎛️ Advanced LoRA Training
                    **Full control over training parameters**
                    """)
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            gr.Markdown("### 📋 Project Configuration")
                            
                            project_name = gr.Textbox(
                                label="Project Name",
                                placeholder="my_advanced_lora",
                            )
                            
                            dataset_url = gr.Textbox(
                                label="Dataset URL (Optional)",
                                placeholder="https://huggingface.co/datasets/user/data/resolve/main/videos.zip",
                            )
                            
                            preset = gr.Dropdown(
                                label="Base Preset",
                                choices=self.get_preset_choices_with_details(),
                                value="wan21_1b",
                            )
                            
                            advanced_preset_details = gr.Textbox(
                                label="Preset Details",
                                lines=4,
                                interactive=False,
                                value=self.get_preset_details("wan21_1b"),
                                show_copy_button=True
                            )
                            
                            gr.Markdown("### 🧠 Training Parameters")
                            
                            with gr.Row():
                                learning_rate = gr.Textbox(
                                    label="Learning Rate",
                                    value="2e-4",
                                )
                                
                                epochs = gr.Slider(
                                    label="Epochs",
                                    minimum=1,
                                    maximum=50,
                                    value=16,
                                    step=1,
                                )
                            
                            with gr.Row():
                                lora_dim = gr.Slider(
                                    label="LoRA Dimension",
                                    minimum=4,
                                    maximum=256,
                                    value=32,
                                    step=4,
                                )
                                
                                text_batch_size = gr.Slider(
                                    label="Text Batch Size",
                                    minimum=1,
                                    maximum=32,
                                    value=16,
                                    step=1,
                                )
                            
                            with gr.Row():
                                save_every = gr.Slider(
                                    label="Save Every N Epochs",
                                    minimum=1,
                                    maximum=10,
                                    value=1,
                                    step=1,
                                )
                                
                                output_name = gr.Textbox(
                                    label="Output Name",
                                    value="lora",
                                )
                            
                            gr.Markdown("### ⚙️ Advanced Options")
                            
                            with gr.Row():
                                precision = gr.Dropdown(
                                    label="Training Precision",
                                    choices=["bf16", "fp16", "fp32"],
                                    value="bf16",
                                )
                                
                                optimizer = gr.Dropdown(
                                    label="Optimizer",
                                    choices=["adamw8bit", "adamw", "lion", "prodigy"],
                                    value="adamw8bit",
                                )
                            
                            with gr.Row():
                                fp8_t5 = gr.Checkbox(
                                    label="FP8 T5 Encoding",
                                    value=False,
                                )
                                
                                grad_checkpoint = gr.Checkbox(
                                    label="Gradient Checkpointing",
                                    value=False,
                                )
                                
                                concurrent_downloads = gr.Checkbox(
                                    label="Concurrent Downloads",
                                    value=True,
                                )
                            
                            with gr.Accordion("🔧 Custom Arguments (Advanced)", open=False):
                                gr.Markdown("""
                                **Custom Args Support** - Add your own command-line arguments:
                                - **General Args**: Applied to training phase
                                - **Train Args**: Specific training arguments (overrides general)
                                - **Cache Latents Args**: For latent caching phase
                                - **Cache Text Args**: For text encoder caching phase
                                """)
                                
                                with gr.Row():
                                    custom_args = gr.Textbox(
                                        label="General Args",
                                        placeholder='--xformers --enable_bucket --noise_offset 0.1',
                                        lines=2
                                    )
                                    
                                    train_args = gr.Textbox(
                                        label="Train Args",
                                        placeholder='--adaptive_noise_scale 0.00357 --multires_noise_iterations 10',
                                        lines=2
                                    )
                                
                                with gr.Row():
                                    cache_latents_args = gr.Textbox(
                                        label="Cache Latents Args",
                                        placeholder='--flip_aug --color_aug --random_crop',
                                        lines=2
                                    )
                                    
                                    cache_text_args = gr.Textbox(
                                        label="Cache Text Args", 
                                        placeholder='--max_token_length 225 --batch_size 8',
                                        lines=2
                                    )
                            
                            with gr.Accordion("🔄 Skip Options (for reruns)", open=False):
                                with gr.Row():
                                    skip_models = gr.Checkbox(
                                        label="Skip Models Download",
                                        value=False
                                    )
                                    
                                    skip_dataset = gr.Checkbox(
                                        label="Skip Dataset Download", 
                                        value=False
                                    )
                                    
                                    skip_processing = gr.Checkbox(
                                        label="Skip Video Processing",
                                        value=False
                                    )
                                
                                with gr.Row():
                                    skip_training = gr.Checkbox(
                                        label="Skip Training",
                                        value=False
                                    )
                                    
                                    skip_upload = gr.Checkbox(
                                        label="Skip Upload",
                                        value=False
                                    )
                            
                            run_btn = gr.Button(
                                "🚀 Start Advanced Training",
                                variant="primary",
                                size="lg"
                            )
                        
                        with gr.Column(scale=1):
                            gr.Markdown("### 📊 Project Status")
                            
                            project_info = gr.Textbox(
                                label="Project Information",
                                lines=12,
                                max_lines=15,
                                interactive=False,
                                show_copy_button=True
                            )
                            
                            refresh_btn = gr.Button("🔄 Refresh Project List", size="sm")
                            
                            existing_projects = gr.Dropdown(
                                label="Existing Projects",
                                choices=self.get_project_list(),
                                interactive=True,
                            )
                    
                    output_status = gr.Textbox(
                        label="Training Output",
                        lines=8,
                        max_lines=20,
                        interactive=False,
                        show_copy_button=True
                    )
                
                # Individual Scripts Tab
                with gr.Tab("🔧 Individual Scripts", id="scripts"):
                    gr.Markdown("### Run Individual Pipeline Scripts")
                    
                    with gr.Row():
                        with gr.Column():
                            script_choice = gr.Dropdown(
                                label="Select Script",
                                choices=[
                                    "models_download.py",
                                    "project.py", 
                                    "downloader.py",
                                    "process_videos.py",
                                    "create_dataset_toml.py",
                                    "musubi_install.py",
                                    "wan_trainer.py",
                                    "hf_uploader.py"
                                ],
                                value="models_download.py"
                            )
                            
                            script_args = gr.Textbox(
                                label="Arguments",
                                placeholder="Enter command line arguments",
                            )
                            
                            run_script_btn = gr.Button("▶️ Run Script", variant="secondary")
                        
                        with gr.Column():
                            script_output = gr.Textbox(
                                label="Script Output",
                                lines=10,
                                max_lines=20,
                                interactive=False,
                                show_copy_button=True
                            )
                
                # System Status Tab
                with gr.Tab("🔧 System Status", id="status"):
                    gr.Markdown("### System Dependencies and Status")
                    
                    with gr.Row():
                        check_status_btn = gr.Button("🔍 Check System Status", variant="secondary")
                        status_output = gr.Textbox(
                            label="System Status",
                            lines=15,
                            max_lines=25,
                            interactive=False,
                            show_copy_button=True,
                            value=self.check_system_status()
                        )
                
                # Help Tab
                with gr.Tab("❓ Help", id="help"):
                    gr.Markdown("""
                    ### 📚 WAN LoRA Trainer Help
                    
                    #### 🚀 Quick Start
                    1. **Set HF Token**: `export HF_TOKEN="your_huggingface_token"`
                    2. **Install Dependencies**: `pip install -r requirements.txt`
                    3. **Install FFmpeg**: `apt-get install -y ffmpeg`
                    4. **Enter Project Name**: Choose a unique name for your LoRA
                    5. **Add Dataset URL**: Paste a link to your training videos (ZIP format)
                    6. **Select Preset**: Choose training configuration
                    7. **Click Start**: Let the pipeline run!
                    
                    #### 🎛️ Available Presets
                    
                    | Preset | Model | Architecture | Epochs | VRAM | Training Time | Best For |
                    |--------|-------|--------------|--------|------|---------------|----------|
                    | **wan21_1b** | WAN 2.1 T2V | Single DiT (1.3B) | 16 | ~8GB | 2-4 hours | **Beginners** |
                    | **wan22_single** | WAN 2.2 I2V | Single DiT (14B) | 16 | ~12GB | 3-5 hours | High Quality |
                    | **wan22_dual** | WAN 2.2 I2V | Dual DiT (14B×2) | 16 | ~16GB | 4-8 hours | **Advanced** |
                    | **lowvram** | WAN 2.2 I2V | Single DiT (14B) | 16 | ~6GB | 3-6 hours | **Low VRAM** |
                    | **test** | WAN 2.2 I2V | Single DiT (14B) | 2 | ~12GB | 15-30 min | **Testing** |
                    
                    **Model Types:**
                    - **T2V**: Text-to-Video (generates video from text prompts)
                    - **I2V**: Image-to-Video (generates video from input image + text)
                    
                    #### 🔄 Skip Options
                    Use skip options for **reruns** when you want to continue from a specific step:
                    - Skip Models Download: If you already have base models
                    - Skip Dataset Download: If your videos are already in place
                    - Skip Video Processing: If videos are already processed and captioned
                    - Skip Training: To only upload existing models
                    - Skip Upload: To train without uploading to Hugging Face
                    
                    #### 📁 Project Structure
                    ```
                    /workspace/projects/your_project/
                    ├── videos/          # Source videos
                    ├── cache/           # Training cache
                    ├── output/          # LoRA models (.safetensors)
                    ├── files/           # Misc files
                    └── dataset.toml     # Training configuration
                    ```
                    
                    #### 🐛 Troubleshooting
                    - **FFmpeg not found**: Install with `apt-get install -y ffmpeg`
                    - **HF_TOKEN error**: Set environment variable with your token
                    - **GPU memory issues**: Use 'lowvram' preset
                    - **Import errors**: Install musubi-tuner: `python musubi_install.py`
                    
                    #### 📝 Command Line Alternative
                    You can also use the command line:
                    ```bash
                    # Complete pipeline
                    python maestro.py myproject --dataset-url "https://..." --preset wan21_1b
                    
                    # Quick shell script
                    ./train_lora.sh myproject "https://dataset-url.zip" wan21_1b
                    ```
                    
                    #### 🌐 Resources
                    - **Hugging Face Hub**: Upload and share your trained models
                    - **WAN Models**: Various sizes and capabilities available
                    - **LoRA**: Efficient fine-tuning technique for large models
                    """)
            
            # Event handlers
            
            # Quick Training Tab Events
            quick_run_btn.click(
                fn=self.run_quick_pipeline,
                inputs=[quick_project_name, quick_dataset_url, quick_preset],
                outputs=[quick_output, quick_project_info],
                show_progress=True
            )
            
            quick_existing_projects.change(
                fn=self.get_project_info,
                inputs=[quick_existing_projects],
                outputs=[quick_project_info]
            )
            
            quick_project_name.change(
                fn=self.get_project_info,
                inputs=[quick_project_name],
                outputs=[quick_project_info]
            )
            
            quick_preset.change(
                fn=self.get_preset_details,
                inputs=[quick_preset],
                outputs=[preset_details]
            )
            
            refresh_presets_btn.click(
                fn=lambda: (
                    gr.Dropdown(choices=self.get_preset_choices_with_details()),
                    self.get_preset_details("wan21_1b")
                ),
                outputs=[quick_preset, preset_details]
            )
            
            # Advanced Training Tab Events
            run_btn.click(
                fn=self.run_advanced_pipeline,
                inputs=[
                    project_name, dataset_url, preset, learning_rate, epochs,
                    lora_dim, text_batch_size, save_every, output_name,
                    precision, optimizer, fp8_t5, grad_checkpoint,
                    concurrent_downloads, skip_models, skip_dataset, 
                    skip_processing, skip_training, skip_upload,
                    custom_args, train_args, cache_latents_args, cache_text_args
                ],
                outputs=[output_status, project_info],
                show_progress=True
            )
            
            refresh_btn.click(
                fn=lambda: gr.Dropdown(choices=self.get_project_list()),
                outputs=[existing_projects]
            )
            
            existing_projects.change(
                fn=self.get_project_info,
                inputs=[existing_projects],
                outputs=[project_info]
            )
            
            project_name.change(
                fn=self.get_project_info,
                inputs=[project_name],
                outputs=[project_info]
            )
            
            preset.change(
                fn=self.get_preset_details,
                inputs=[preset],
                outputs=[advanced_preset_details]
            )
            
            # Individual Scripts Tab Events
            run_script_btn.click(
                fn=self.run_individual_script,
                inputs=[script_choice, script_args],
                outputs=[script_output]
            )
            
            # System Status Tab Events
            check_status_btn.click(
                fn=self.check_system_status,
                outputs=[status_output]
            )
        
        return demo

def main():
    """Launch the GUI"""
    gui = TrainingGUI()
    demo = gui.create_interface()
    
    # Launch with appropriate settings
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,       # Default Gradio port
        share=False,            # Set to True to create public link
        show_error=True,        # Show errors in interface
        quiet=False             # Show startup messages
    )

if __name__ == "__main__":
    main()
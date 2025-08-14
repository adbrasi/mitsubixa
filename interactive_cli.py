#!/usr/bin/env python3
"""
WAN LoRA Trainer - Interactive Command Line Interface
Enhanced interactive CLI with comprehensive input collection and validation.
"""

import os
import sys
import subprocess
import re
from pathlib import Path
from typing import Optional, Dict, Any, List
import toml

# Import our orchestrator and environment helper
from maestro import MaestroOrchestrator, MaestroLogger
from env_helper import setup_hf_token, get_hf_token, check_system_env

class Colors:
    """ANSI color codes for terminal output"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'

class InteractiveCLI:
    """Interactive command-line interface for WAN LoRA training"""
    
    def __init__(self):
        self.logger = MaestroLogger()
        self.config = {}
        self.presets = self.load_presets()
        
    def load_presets(self) -> Dict[str, Dict]:
        """Load available presets from config file"""
        try:
            if Path("wan_config.toml").exists():
                return toml.load("wan_config.toml")
            return {}
        except Exception as e:
            self.logger.error(f"Failed to load presets: {e}")
            return {}
    
    def print_header(self):
        """Print application header"""
        print(f"\n{Colors.CYAN}{'='*70}")
        print(f"{Colors.BOLD}🚀 WAN LoRA Trainer - Interactive CLI{Colors.END}")
        print(f"{Colors.CYAN}{'='*70}{Colors.END}\n")
        
        print(f"{Colors.BLUE}Complete LoRA training pipeline for WAN models{Colors.END}")
        print(f"{Colors.YELLOW}Configure your training with guided prompts{Colors.END}\n")
    
    def print_section(self, title: str):
        """Print section header"""
        print(f"\n{Colors.HEADER}{Colors.BOLD}📋 {title}{Colors.END}")
        print(f"{Colors.HEADER}{'-' * (len(title) + 4)}{Colors.END}")
    
    def get_input(self, prompt: str, default: str = "", required: bool = True, 
                  validator=None, options: List[str] = None) -> str:
        """Get user input with validation"""
        while True:
            if default:
                display_prompt = f"{Colors.CYAN}{prompt}{Colors.END} [{Colors.YELLOW}{default}{Colors.END}]: "
            else:
                display_prompt = f"{Colors.CYAN}{prompt}{Colors.END}: "
            
            if options:
                print(f"  {Colors.BLUE}Options: {', '.join(options)}{Colors.END}")
            
            try:
                value = input(display_prompt).strip()
                
                if not value and default:
                    value = default
                
                if not value and required:
                    print(f"  {Colors.RED}❌ This field is required{Colors.END}")
                    continue
                
                if validator and value:
                    if not validator(value):
                        continue
                
                if options and value and value not in options:
                    print(f"  {Colors.RED}❌ Please choose from: {', '.join(options)}{Colors.END}")
                    continue
                
                return value
                
            except KeyboardInterrupt:
                print(f"\n{Colors.YELLOW}👋 Goodbye!{Colors.END}")
                sys.exit(0)
            except EOFError:
                print(f"\n{Colors.YELLOW}👋 Goodbye!{Colors.END}")
                sys.exit(0)
    
    def get_yes_no(self, prompt: str, default: bool = False) -> bool:
        """Get yes/no input"""
        default_str = "Y/n" if default else "y/N"
        while True:
            response = self.get_input(f"{prompt} ({default_str})", 
                                    "y" if default else "n", 
                                    required=False)
            
            if response.lower() in ['y', 'yes', 'true', '1']:
                return True
            elif response.lower() in ['n', 'no', 'false', '0']:
                return False
            elif response == "":
                return default
            else:
                print(f"  {Colors.RED}❌ Please enter y/yes or n/no{Colors.END}")
    
    def validate_project_name(self, name: str) -> bool:
        """Validate project name"""
        if not re.match(r'^[A-Za-z0-9_-]+$', name):
            print(f"  {Colors.RED}❌ Use only letters, numbers, underscore, and hyphen{Colors.END}")
            return False
        if len(name) < 2:
            print(f"  {Colors.RED}❌ Project name must be at least 2 characters{Colors.END}")
            return False
        if len(name) > 50:
            print(f"  {Colors.RED}❌ Project name must be less than 50 characters{Colors.END}")
            return False
        return True
    
    def validate_url(self, url: str) -> bool:
        """Validate URL format"""
        if not url:
            return True  # Optional field
        
        url_pattern = re.compile(
            r'^https?://'  # http:// or https://
            r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # domain...
            r'localhost|'  # localhost...
            r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
            r'(?::\d+)?'  # optional port
            r'(?:/?|[/?]\S+)$', re.IGNORECASE)
        
        if not url_pattern.match(url):
            print(f"  {Colors.RED}❌ Please enter a valid URL (http:// or https://){Colors.END}")
            return False
        return True
    
    def validate_number(self, value: str, min_val: float = None, max_val: float = None) -> bool:
        """Validate numeric input"""
        try:
            num = float(value)
            if min_val is not None and num < min_val:
                print(f"  {Colors.RED}❌ Value must be at least {min_val}{Colors.END}")
                return False
            if max_val is not None and num > max_val:
                print(f"  {Colors.RED}❌ Value must be at most {max_val}{Colors.END}")
                return False
            return True
        except ValueError:
            print(f"  {Colors.RED}❌ Please enter a valid number{Colors.END}")
            return False
    
    def collect_basic_config(self):
        """Collect basic training configuration"""
        self.print_section("Basic Configuration")
        
        # Project name
        self.config['project_name'] = self.get_input(
            "Project Name", 
            validator=self.validate_project_name
        )
        
        # Dataset URL
        self.config['dataset_url'] = self.get_input(
            "Dataset URL (ZIP file with videos)",
            default="",
            required=False,
            validator=self.validate_url
        )
        
        # Training preset - always reload fresh from file
        current_presets = self.load_presets()
        preset_options = list(current_presets.keys()) if current_presets else [
            "wan21_1b", "wan22_single", "wan22_dual", "lowvram", "test"
        ]
        
        print(f"\n{Colors.BLUE}Available presets:{Colors.END}")
        for i, preset in enumerate(preset_options, 1):
            preset_info = current_presets.get(preset, {})
            
            # Get detailed info
            version = preset_info.get('wan_version', '?')
            mode = preset_info.get('mode', 'unknown').upper()
            epochs = preset_info.get('epochs', '?')
            lr = preset_info.get('lr', '?')
            lora_dim = preset_info.get('lora_dim', '?')
            
            # Create description
            if preset_info:
                desc = f"WAN {version} {mode}, {epochs}ep, lr={lr}, dim={lora_dim}"
            else:
                # Fallback descriptions
                fallback_descs = {
                    "wan21_1b": "WAN 2.1 T2V, 16ep, lr=2e-4, dim=32 (Recommended)",
                    "wan22_single": "WAN 2.2 I2V Single, 16ep, lr=2e-4, dim=32",
                    "wan22_dual": "WAN 2.2 I2V Dual, 16ep, lr=2e-4, dim=32 (Advanced)",
                    "lowvram": "WAN 2.2 I2V, 16ep, lr=1e-4, dim=16 (Low VRAM)",
                    "test": "WAN 2.2 I2V, 2ep, lr=5e-4, dim=16 (Quick Test)"
                }
                desc = fallback_descs.get(preset, "Custom configuration")
            
            print(f"  {Colors.YELLOW}{i}.{Colors.END} {Colors.BOLD}{preset}{Colors.END}")
            print(f"      {Colors.CYAN}{desc}{Colors.END}")
        
        self.config['preset'] = self.get_input(
            "Training Preset",
            default="wan21_1b",
            options=preset_options
        )
    
    def collect_training_params(self):
        """Collect detailed training parameters"""
        self.print_section("Training Parameters")
        
        preset_config = self.presets.get(self.config['preset'], {})
        
        # Learning rate
        default_lr = preset_config.get('lr', '2e-4')
        self.config['learning_rate'] = self.get_input(
            "Learning Rate",
            default=str(default_lr),
            validator=lambda x: self.validate_number(x, 1e-6, 1e-2)
        )
        
        # Epochs
        default_epochs = preset_config.get('epochs', 16)
        self.config['epochs'] = self.get_input(
            "Number of Epochs",
            default=str(default_epochs),
            validator=lambda x: self.validate_number(x, 1, 100)
        )
        
        # LoRA dimension
        default_lora_dim = preset_config.get('lora_dim', 32)
        self.config['lora_dim'] = self.get_input(
            "LoRA Dimension (higher = more parameters)",
            default=str(default_lora_dim),
            validator=lambda x: self.validate_number(x, 4, 256)
        )
        
        # Batch size for text caching
        default_batch_size = preset_config.get('text_batch_size', 16)
        self.config['text_batch_size'] = self.get_input(
            "Text Encoding Batch Size",
            default=str(default_batch_size),
            validator=lambda x: self.validate_number(x, 1, 64)
        )
        
        # Save frequency
        default_save_every = preset_config.get('save_every', 1)
        self.config['save_every'] = self.get_input(
            "Save Checkpoint Every N Epochs",
            default=str(default_save_every),
            validator=lambda x: self.validate_number(x, 1, 10)
        )
    
    def collect_advanced_options(self):
        """Collect advanced training options"""
        self.print_section("Advanced Options")
        
        preset_config = self.presets.get(self.config['preset'], {})
        
        # Precision
        precision_options = ["bf16", "fp16", "fp32"]
        default_precision = preset_config.get('precision', 'bf16')
        self.config['precision'] = self.get_input(
            "Training Precision",
            default=default_precision,
            options=precision_options
        )
        
        # Optimizer
        optimizer_options = ["adamw8bit", "adamw", "lion", "prodigy"]
        default_optimizer = preset_config.get('optimizer', 'adamw8bit')
        self.config['optimizer'] = self.get_input(
            "Optimizer",
            default=default_optimizer,
            options=optimizer_options
        )
        
        # Enable FP8 for T5
        self.config['fp8_t5'] = self.get_yes_no(
            "Enable FP8 for T5 (saves VRAM)", 
            default=preset_config.get('fp8_t5', False)
        )
        
        # Enable gradient checkpointing
        self.config['grad_checkpoint'] = self.get_yes_no(
            "Enable Gradient Checkpointing (saves VRAM)",
            default=preset_config.get('grad_checkpoint', False)
        )
        
        # Custom output name
        self.config['output_name'] = self.get_input(
            "Output Model Name",
            default="lora",
            required=False
        )
    
    def collect_execution_options(self):
        """Collect execution and skip options"""
        self.print_section("Execution Options")
        
        # Concurrent downloads
        self.config['concurrent_downloads'] = self.get_yes_no(
            "Enable Concurrent Downloads (faster)", 
            default=True
        )
        
        # Skip options
        print(f"\n{Colors.BLUE}Skip Options (for reruns):{Colors.END}")
        
        self.config['skip_models_download'] = self.get_yes_no(
            "Skip Models Download", default=False
        )
        
        self.config['skip_dataset_download'] = self.get_yes_no(
            "Skip Dataset Download", default=False
        )
        
        self.config['skip_processing'] = self.get_yes_no(
            "Skip Video Processing", default=False
        )
        
        self.config['skip_training'] = self.get_yes_no(
            "Skip Training", default=False
        )
        
        self.config['skip_upload'] = self.get_yes_no(
            "Skip Upload to Hugging Face", default=False
        )
    
    def show_configuration_summary(self):
        """Display configuration summary"""
        self.print_section("Configuration Summary")
        
        print(f"{Colors.BOLD}Project:{Colors.END} {self.config['project_name']}")
        print(f"{Colors.BOLD}Preset:{Colors.END} {self.config['preset']}")
        print(f"{Colors.BOLD}Dataset:{Colors.END} {self.config['dataset_url'] or 'Manual upload required'}")
        
        print(f"\n{Colors.BOLD}Training Parameters:{Colors.END}")
        print(f"  Learning Rate: {self.config['learning_rate']}")
        print(f"  Epochs: {self.config['epochs']}")
        print(f"  LoRA Dimension: {self.config['lora_dim']}")
        print(f"  Text Batch Size: {self.config['text_batch_size']}")
        print(f"  Save Every: {self.config['save_every']} epochs")
        
        print(f"\n{Colors.BOLD}Advanced Options:{Colors.END}")
        print(f"  Precision: {self.config['precision']}")
        print(f"  Optimizer: {self.config['optimizer']}")
        print(f"  FP8 T5: {'Yes' if self.config['fp8_t5'] else 'No'}")
        print(f"  Gradient Checkpointing: {'Yes' if self.config['grad_checkpoint'] else 'No'}")
        print(f"  Output Name: {self.config['output_name']}")
        
        print(f"\n{Colors.BOLD}Execution:{Colors.END}")
        print(f"  Concurrent Downloads: {'Yes' if self.config['concurrent_downloads'] else 'No'}")
        
        skip_items = []
        if self.config['skip_models_download']: skip_items.append("Models")
        if self.config['skip_dataset_download']: skip_items.append("Dataset")
        if self.config['skip_processing']: skip_items.append("Processing")
        if self.config['skip_training']: skip_items.append("Training")
        if self.config['skip_upload']: skip_items.append("Upload")
        
        if skip_items:
            print(f"  Skipping: {', '.join(skip_items)}")
        else:
            print(f"  Running: Complete pipeline")
    
    def check_dependencies(self) -> bool:
        """Check system dependencies"""
        self.print_section("System Check")
        
        # Setup HF token from multiple sources
        token_ok = setup_hf_token()
        
        # Check system status
        status = check_system_env()
        
        # Report status with colors
        if status["hf_token"]:
            token = get_hf_token()
            print(f"  {Colors.GREEN}✓{Colors.END} HF_TOKEN found")
            if token and token.startswith("hf_"):
                print(f"    {Colors.BLUE}Token: {token[:10]}...{token[-4:]}{Colors.END}")
        else:
            print(f"  {Colors.RED}✗{Colors.END} HF_TOKEN not found")
            print(f"    {Colors.YELLOW}Solutions:{Colors.END}")
            print(f"      1. export HF_TOKEN='hf_your_token'")
            print(f"      2. Create .env file: echo 'HF_TOKEN=hf_your_token' > .env")
            print(f"      3. Run setup script: ./setup_environment.sh")
        
        if status["ffmpeg"]:
            print(f"  {Colors.GREEN}✓{Colors.END} ffmpeg found")
        else:
            print(f"  {Colors.RED}✗{Colors.END} ffmpeg not found")
            print(f"    {Colors.YELLOW}Install: apt-get install -y ffmpeg{Colors.END}")
        
        if status["git"]:
            print(f"  {Colors.GREEN}✓{Colors.END} git found")
        else:
            print(f"  {Colors.RED}✗{Colors.END} git not found")
        
        if status["python"]:
            print(f"  {Colors.GREEN}✓{Colors.END} python3 found")
        else:
            print(f"  {Colors.RED}✗{Colors.END} python3 not found")
        
        if status["nvidia_gpu"]:
            print(f"  {Colors.GREEN}✓{Colors.END} NVIDIA GPU detected")
        else:
            print(f"  {Colors.YELLOW}⚠{Colors.END} No NVIDIA GPU (training will be slow)")
        
        # Check critical dependencies
        critical_ok = status["hf_token"] and status["ffmpeg"] and status["git"] and status["python"]
        
        if critical_ok:
            print(f"\n  {Colors.GREEN}🎉 System ready for training!{Colors.END}")
        else:
            print(f"\n  {Colors.RED}❌ Please fix the issues above before continuing{Colors.END}")
            print(f"  {Colors.BLUE}💡 Tip: Run './setup_environment.sh' for automated setup{Colors.END}")
        
        return critical_ok
    
    def create_custom_preset(self) -> str:
        """Create a custom preset file with user configuration"""
        custom_preset_name = f"custom_{self.config['project_name']}"
        
        # Build custom preset configuration
        custom_config = {
            custom_preset_name: {
                "task": "i2v-A14B",  # Default task
                "wan_version": "2.1",  # Default version
                "mode": "i2v",
                "dual_dit": False,
                
                # Models (use defaults)
                "vae": "wan_vae",
                "t5": "t5_umt5-xxl",
                "dit": "wan2.1_t2v_1.3B" if "21" in self.config['preset'] else "wan2.2_i2v_low_noise_14B_fp16",
                
                # Cache settings
                "cache_latents": True,
                "cache_text": True,
                "text_batch_size": int(self.config['text_batch_size']),
                
                # Training parameters
                "lora_dim": int(self.config['lora_dim']),
                "lr": self.config['learning_rate'],
                "epochs": int(self.config['epochs']),
                "save_every": int(self.config['save_every']),
                "precision": self.config['precision'],
                "optimizer": self.config['optimizer'],
                
                # Advanced options
                "fp8_t5": self.config['fp8_t5'],
                "grad_checkpoint": self.config['grad_checkpoint'],
                "flow_shift": 3.0,  # Default value
            }
        }
        
        # Write custom preset to file
        custom_preset_file = f"custom_preset_{self.config['project_name']}.toml"
        try:
            with open(custom_preset_file, 'w') as f:
                toml.dump(custom_config, f)
            print(f"  {Colors.GREEN}✓{Colors.END} Custom preset saved to {custom_preset_file}")
            return custom_preset_name
        except Exception as e:
            print(f"  {Colors.YELLOW}⚠{Colors.END} Could not save custom preset: {e}")
            return self.config['preset']
    
    def execute_pipeline(self):
        """Execute the training pipeline"""
        self.print_section("Pipeline Execution")
        
        if not self.check_dependencies():
            print(f"\n{Colors.RED}❌ Please fix dependency issues before continuing{Colors.END}")
            return False
        
        # Create custom preset if we have custom parameters
        preset_to_use = self.config['preset']
        if (self.config['learning_rate'] != '2e-4' or 
            int(self.config['epochs']) != 16 or 
            int(self.config['lora_dim']) != 32):
            preset_to_use = self.create_custom_preset()
        
        print(f"\n{Colors.BLUE}🚀 Starting training pipeline...{Colors.END}")
        
        try:
            # Create orchestrator with collected configuration
            orchestrator = MaestroOrchestrator(
                project_name=self.config['project_name'],
                dataset_url=self.config['dataset_url'] if self.config['dataset_url'] else None,
                preset=preset_to_use,
                concurrent_downloads=self.config['concurrent_downloads'],
                skip_models_download=self.config['skip_models_download'],
                skip_dataset_download=self.config['skip_dataset_download'],
                skip_processing=self.config['skip_processing'],
                skip_training=self.config['skip_training'],
                skip_upload=self.config['skip_upload']
            )
            
            # Execute pipeline
            orchestrator.execute_pipeline()
            
            print(f"\n{Colors.GREEN}🎉 Training pipeline completed successfully!{Colors.END}")
            print(f"{Colors.BOLD}Project:{Colors.END} {self.config['project_name']}")
            print(f"{Colors.BOLD}Output:{Colors.END} /workspace/projects/{self.config['project_name']}/output/{self.config['output_name']}.safetensors")
            
            return True
            
        except Exception as e:
            print(f"\n{Colors.RED}❌ Pipeline failed: {e}{Colors.END}")
            return False
    
    def run(self):
        """Main interactive flow"""
        self.print_header()
        
        try:
            # Collect configuration
            self.collect_basic_config()
            self.collect_training_params()
            self.collect_advanced_options()
            self.collect_execution_options()
            
            # Show summary and confirm
            self.show_configuration_summary()
            
            print()
            if not self.get_yes_no("Continue with training?", default=True):
                print(f"{Colors.YELLOW}👋 Training cancelled{Colors.END}")
                return
            
            # Execute pipeline
            success = self.execute_pipeline()
            
            if success:
                print(f"\n{Colors.GREEN}✨ All done! Your LoRA model is ready.{Colors.END}")
            else:
                print(f"\n{Colors.RED}💥 Training failed. Check the errors above.{Colors.END}")
                
        except KeyboardInterrupt:
            print(f"\n{Colors.YELLOW}👋 Goodbye!{Colors.END}")
        except Exception as e:
            print(f"\n{Colors.RED}❌ Unexpected error: {e}{Colors.END}")

def main():
    """Entry point"""
    cli = InteractiveCLI()
    cli.run()

if __name__ == "__main__":
    main()
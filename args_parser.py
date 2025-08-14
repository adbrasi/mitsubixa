#!/usr/bin/env python3
"""
Enhanced Args Parser for WAN LoRA Trainer
Handles custom arguments from TOML files with deduplication and precedence rules.
"""

import shlex
import re
from typing import List, Dict, Any, Tuple, Set


class CustomArgsParser:
    """Parser for custom arguments with conflict resolution"""
    
    def __init__(self):
        # Define known arguments that can be overridden
        self.known_args = {
            # Training args
            '--learning_rate', '--lr', '--max_train_epochs', '--epochs',
            '--save_every_n_epochs', '--optimizer_type', '--network_dim',
            '--discrete_flow_shift', '--timestep_sampling', '--seed',
            '--mixed_precision', '--task', '--output_dir', '--output_name',
            '--dataset_config', '--dit', '--dit_high_noise',
            
            # Cache latents args
            '--vae', '--i2v', '--clip', '--vae-cache-cpu',
            
            # Cache text args
            '--t5', '--batch_size', '--fp8-t5',
            
            # Flags
            '--fp8_base', '--gradient_checkpointing', '--sdpa'
        }
        
        # Argument aliases (different names for same function)
        self.arg_aliases = {
            '--lr': '--learning_rate',
            '--epochs': '--max_train_epochs',
        }
    
    def parse_custom_args(self, args_string: str) -> List[str]:
        """Parse custom arguments string into list, handling quotes and escapes"""
        if not args_string or not args_string.strip():
            return []
        
        try:
            # Use shlex to properly handle quoted strings and escapes
            return shlex.split(args_string.strip())
        except ValueError as e:
            print(f"⚠️ Warning: Failed to parse custom args '{args_string}': {e}")
            # Fallback to simple split
            return args_string.strip().split()
    
    def normalize_arg_name(self, arg: str) -> str:
        """Normalize argument name to handle aliases"""
        if arg in self.arg_aliases:
            return self.arg_aliases[arg]
        return arg
    
    def extract_arg_pairs(self, args_list: List[str]) -> Dict[str, str]:
        """Extract argument name-value pairs from list"""
        arg_pairs = {}
        i = 0
        while i < len(args_list):
            arg = args_list[i]
            
            if arg.startswith('--'):
                normalized_arg = self.normalize_arg_name(arg)
                
                # Check if it's a flag (no value) or has a value
                if i + 1 < len(args_list) and not args_list[i + 1].startswith('--'):
                    # Has value
                    arg_pairs[normalized_arg] = args_list[i + 1]
                    i += 2
                else:
                    # Flag without value
                    arg_pairs[normalized_arg] = None
                    i += 1
            else:
                # Positional argument or orphaned value, skip
                i += 1
        
        return arg_pairs
    
    def detect_conflicts(self, preset_args: Dict[str, Any], custom_args: Dict[str, str]) -> List[str]:
        """Detect conflicts between preset values and custom args"""
        conflicts = []
        
        for custom_arg, custom_value in custom_args.items():
            normalized_arg = self.normalize_arg_name(custom_arg)
            
            if normalized_arg in self.known_args:
                # This is a known argument that might conflict
                conflicts.append(f"Custom arg '{custom_arg}={custom_value}' may override preset settings")
        
        return conflicts
    
    def merge_args(self, preset_args: List[str], custom_args_string: str, 
                   precedence: str = "preset") -> Tuple[List[str], List[str]]:
        """
        Merge preset args with custom args, handling conflicts
        
        Args:
            preset_args: List of preset-generated arguments
            custom_args_string: Custom arguments string from TOML
            precedence: "preset" (preset wins) or "custom" (custom wins)
            
        Returns:
            Tuple of (merged_args, warnings)
        """
        warnings = []
        
        # Parse custom args
        custom_args_list = self.parse_custom_args(custom_args_string)
        if not custom_args_list:
            return preset_args, warnings
        
        # Extract argument pairs from both preset and custom
        preset_pairs = self.extract_arg_pairs(preset_args)
        custom_pairs = self.extract_arg_pairs(custom_args_list)
        
        # Detect conflicts
        conflicts = self.detect_conflicts(preset_pairs, custom_pairs)
        warnings.extend(conflicts)
        
        # Build final argument list based on precedence
        final_pairs = preset_pairs.copy()
        
        for custom_arg, custom_value in custom_pairs.items():
            normalized_arg = self.normalize_arg_name(custom_arg)
            
            if normalized_arg in final_pairs:
                if precedence == "custom":
                    final_pairs[normalized_arg] = custom_value
                    warnings.append(f"Custom arg '{custom_arg}' overrode preset value")
                else:
                    warnings.append(f"Preset value kept for '{normalized_arg}', ignoring custom '{custom_arg}'")
            else:
                final_pairs[normalized_arg] = custom_value
        
        # Convert back to argument list
        merged_args = []
        for arg_name, arg_value in final_pairs.items():
            merged_args.append(arg_name)
            if arg_value is not None:
                merged_args.append(str(arg_value))
        
        return merged_args, warnings
    
    def get_args_for_phase(self, preset: Dict[str, Any], phase: str) -> str:
        """
        Get custom arguments for a specific phase
        
        Args:
            preset: TOML preset configuration
            phase: "train", "cache_latents", "cache_text"
            
        Returns:
            Custom args string for the phase
        """
        # Phase-specific args take precedence over general args
        phase_key = f"{phase}_args"
        
        if phase_key in preset and preset[phase_key]:
            return preset[phase_key]
        elif "args" in preset and preset["args"]:
            # Fallback to general args for training phase only
            if phase == "train":
                return preset["args"]
        
        return ""
    
    def print_args_info(self, phase: str, original_args: List[str], 
                       custom_args_string: str, final_args: List[str], 
                       warnings: List[str]):
        """Print information about argument processing"""
        if custom_args_string:
            print(f"🔧 Custom args for {phase}: {custom_args_string}")
            
            if warnings:
                print(f"⚠️ Warnings:")
                for warning in warnings:
                    print(f"   - {warning}")
            
            print(f"📝 Final command length: {len(final_args)} arguments")
        else:
            print(f"📝 Using standard args for {phase}")


def test_args_parser():
    """Test the args parser functionality"""
    parser = CustomArgsParser()
    
    # Test cases
    test_cases = [
        {
            "custom_args": "--learning_rate 1e-5 --epochs 20 --new_flag",
            "preset_args": ["--learning_rate", "2e-4", "--optimizer_type", "adamw8bit"],
            "expected_conflicts": True
        },
        {
            "custom_args": "--custom_param value --another_flag",
            "preset_args": ["--learning_rate", "2e-4"],
            "expected_conflicts": False
        },
        {
            "custom_args": '--quoted_param "value with spaces" --flag',
            "preset_args": [],
            "expected_conflicts": False
        }
    ]
    
    print("🧪 Testing CustomArgsParser...")
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_case['custom_args']}")
        
        merged_args, warnings = parser.merge_args(
            test_case["preset_args"], 
            test_case["custom_args"],
            precedence="custom"
        )
        
        print(f"   Merged: {merged_args}")
        print(f"   Warnings: {len(warnings)} found")
        
        if test_case["expected_conflicts"] and not warnings:
            print("   ❌ Expected conflicts but none found")
        elif not test_case["expected_conflicts"] and warnings:
            print("   ❌ Unexpected conflicts found")
        else:
            print("   ✅ Test passed")


if __name__ == "__main__":
    test_args_parser()
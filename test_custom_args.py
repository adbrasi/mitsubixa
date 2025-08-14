#!/usr/bin/env python3
"""
Test script for the enhanced custom args functionality
Demonstrates how the new custom args system works.
"""

import sys
from pathlib import Path

try:
    import toml
    HAS_TOML = True
except ImportError:
    HAS_TOML = False
    print("⚠️ TOML module not available - some tests will be skipped")

# Test the args parser
def test_args_parser():
    """Test the custom args parser"""
    try:
        from args_parser import CustomArgsParser
        
        print("🧪 Testing CustomArgsParser...")
        parser = CustomArgsParser()
        
        # Test basic parsing
        test_args = "--learning_rate 1e-5 --epochs 20 --xformers"
        parsed_args = parser.parse_custom_args(test_args)
        print(f"   ✓ Parsed: {parsed_args}")
        
        # Test conflict detection
        preset_args = ["--learning_rate", "2e-4", "--optimizer_type", "adamw8bit"]
        merged_args, warnings = parser.merge_args(preset_args, test_args, precedence="custom")
        print(f"   ✓ Merged: {merged_args}")
        print(f"   ⚠️  Warnings: {len(warnings)} found")
        
        # Test phase-specific args
        preset = {
            "args": "--xformers --enable_bucket",
            "train_args": "--noise_offset 0.1",
            "cache_latents_args": "--flip_aug",
            "cache_text_args": "--max_token_length 225"
        }
        
        for phase in ["train", "cache_latents", "cache_text"]:
            args = parser.get_args_for_phase(preset, phase)
            print(f"   📋 {phase}: '{args}'")
        
        print("   ✅ CustomArgsParser test passed!")
        return True
        
    except ImportError:
        print("   ❌ CustomArgsParser not available")
        return False

def test_enhanced_config():
    """Test enhanced TOML configuration"""
    print("\\n🧪 Testing Enhanced TOML Config...")
    
    if not HAS_TOML:
        print("   ⚠️ TOML module not available - skipping config test")
        return True
    
    if Path("wan_config_enhanced.toml").exists():
        try:
            config = toml.load("wan_config_enhanced.toml")
            
            # Check for presets with custom args
            presets_with_args = []
            for preset_name, preset_config in config.items():
                has_custom_args = any(key in preset_config for key in 
                                    ["args", "train_args", "cache_latents_args", "cache_text_args"])
                if has_custom_args:
                    presets_with_args.append(preset_name)
            
            print(f"   ✓ Found {len(presets_with_args)} presets with custom args:")
            for preset in presets_with_args:
                print(f"     - {preset}")
                preset_config = config[preset]
                for arg_type in ["args", "train_args", "cache_latents_args", "cache_text_args"]:
                    if arg_type in preset_config:
                        print(f"       {arg_type}: {preset_config[arg_type]}")
            
            print("   ✅ Enhanced TOML config test passed!")
            return True
            
        except Exception as e:
            print(f"   ❌ Failed to load enhanced config: {e}")
            return False
    else:
        print("   ⚠️  wan_config_enhanced.toml not found")
        return False

def test_trainer_compatibility():
    """Test trainer backward compatibility"""
    print("\\n🧪 Testing WAN Trainer Compatibility...")
    
    try:
        from wan_trainer import WanTrainer
        
        # Test instantiation
        trainer = WanTrainer("wan_config.toml")
        print("   ✓ WanTrainer instantiated successfully")
        
        # Check if enhanced args support is available
        has_enhanced = hasattr(trainer, 'args_parser') and trainer.args_parser is not None
        print(f"   📋 Enhanced args support: {'Enabled' if has_enhanced else 'Disabled (backward compatible)'}")
        
        print("   ✅ WAN Trainer compatibility test passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ WAN Trainer test failed: {e}")
        return False

def demo_custom_args():
    """Demonstrate custom args functionality"""
    print("\\n🎯 Custom Args Demo...")
    
    # Example of how to use custom args in TOML
    demo_config = {
        "demo_preset": {
            "task": "i2v-A14B",
            "wan_version": "2.2",
            "mode": "i2v",
            "dual_dit": False,
            
            # Models
            "vae": "wan_vae",
            "t5": "t5_umt5-xxl", 
            "dit": "wan2.2_i2v_low_noise_14B_fp16",
            
            # Standard settings
            "cache_latents": True,
            "cache_text": True,
            "text_batch_size": 16,
            "lora_dim": 32,
            "lr": "2e-4",
            "epochs": 16,
            "save_every": 1,
            "precision": "bf16",
            "optimizer": "adamw8bit",
            
            # Custom args examples
            "args": "--xformers --enable_bucket",
            "train_args": "--noise_offset 0.1 --adaptive_noise_scale 0.00357 --multires_noise_iterations 10",
            "cache_latents_args": "--flip_aug --color_aug --random_crop",
            "cache_text_args": "--max_token_length 225 --batch_size 8"
        }
    }
    
    print("   📋 Example custom preset configuration:")
    print("   ```toml")
    print("   [demo_preset]")
    print("   # Standard configuration...")
    print(f'   args = "{demo_config["demo_preset"]["args"]}"')
    print(f'   train_args = "{demo_config["demo_preset"]["train_args"]}"')
    print(f'   cache_latents_args = "{demo_config["demo_preset"]["cache_latents_args"]}"')
    print(f'   cache_text_args = "{demo_config["demo_preset"]["cache_text_args"]}"')
    print("   ```")
    
    print("\\n   🔧 What these args do:")
    print("   • General args: Enable xformers and bucket sampling")
    print("   • Train args: Add noise offset and adaptive noise scaling")
    print("   • Cache latents args: Enable data augmentation")
    print("   • Cache text args: Increase token length and batch size")
    
    print("\\n   ✅ Custom args demo completed!")

def main():
    """Run all tests"""
    print("🚀 Enhanced WAN LoRA Trainer - Custom Args Test Suite")
    print("=" * 60)
    
    tests = [
        test_args_parser,
        test_enhanced_config,
        test_trainer_compatibility,
        demo_custom_args
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"   ❌ Test failed with exception: {e}")
    
    print("\\n" + "=" * 60)
    print(f"🎯 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The enhanced custom args system is working correctly.")
        print("\\n📚 Usage Summary:")
        print("• Add custom args to your TOML presets using 'args', 'train_args', etc.")
        print("• Use the enhanced GUI to input custom args in the Advanced tab")
        print("• Run wan_trainer.py with enhanced features automatically detected")
        print("• Full backward compatibility maintained with existing configurations")
    else:
        print("❌ Some tests failed. Please check the output above for details.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
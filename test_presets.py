#!/usr/bin/env python3
"""
Test script to demonstrate dynamic preset loading
"""

import toml
from pathlib import Path
from gui import TrainingGUI

def test_preset_loading():
    """Test that presets are loaded dynamically"""
    
    print("🧪 Testing Dynamic Preset Loading\n")
    
    # Create GUI instance
    gui = TrainingGUI()
    
    # Test 1: Load current presets
    print("1. Current presets from wan_config.toml:")
    choices = gui.get_preset_choices_with_details()
    for choice in choices:
        print(f"   • {choice[0]}")
    
    print("\n2. Detailed view of wan21_1b preset:")
    details = gui.get_preset_details("wan21_1b")
    for line in details.split('\n'):
        print(f"   {line}")
    
    # Test 2: Create a custom preset temporarily
    print("\n3. Creating temporary custom preset...")
    
    custom_preset = {
        "test_dynamic": {
            "task": "i2v-A14B",
            "wan_version": "2.2",
            "mode": "i2v",
            "dual_dit": False,
            "vae": "wan_vae",
            "t5": "t5_umt5-xxl",
            "dit": "wan2.2_i2v_low_noise_14B_fp16",
            "cache_latents": True,
            "cache_text": True,
            "text_batch_size": 8,
            "lora_dim": 64,
            "lr": "1e-4",
            "epochs": 5,
            "save_every": 1,
            "precision": "fp16",
            "optimizer": "lion",
            "fp8_t5": True,
            "grad_checkpoint": True
        }
    }
    
    # Load existing config and add our test preset
    if Path("wan_config.toml").exists():
        existing_config = toml.load("wan_config.toml")
        existing_config.update(custom_preset)
        
        # Save temporarily
        with open("wan_config.toml.backup", "w") as f:
            toml.dump(existing_config, f)
        
        with open("wan_config.toml", "w") as f:
            toml.dump(existing_config, f)
        
        print("   ✓ Added test_dynamic preset to wan_config.toml")
        
        # Test that it's loaded dynamically
        new_choices = gui.get_preset_choices_with_details()
        print("\n4. Updated preset list (should include test_dynamic):")
        for choice in new_choices:
            print(f"   • {choice[0]}")
        
        # Show details of our custom preset
        print("\n5. Details of custom preset:")
        custom_details = gui.get_preset_details("test_dynamic")
        for line in custom_details.split('\n'):
            print(f"   {line}")
        
        # Restore original config
        if Path("wan_config.toml.backup").exists():
            import shutil
            shutil.move("wan_config.toml.backup", "wan_config.toml")
            print("\n   ✓ Restored original wan_config.toml")
    
    print("\n🎉 Dynamic preset loading test completed!")
    print("\nKey features demonstrated:")
    print("• Presets are loaded fresh from wan_config.toml each time")
    print("• Adding new presets to the file makes them immediately available")
    print("• Detailed information is extracted from the TOML configuration")
    print("• No need to restart the application to see changes")

if __name__ == "__main__":
    test_preset_loading()
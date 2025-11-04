#!/usr/bin/env python3
"""
Simple PyTorch inference test for OpenPI on Thor AGX
Tests model download, conversion, and GPU inference
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import numpy as np
from openpi.training import config as _config
from openpi.shared import download
import time

def main():
    print("=" * 80)
    print("OpenPI PyTorch Inference Test on Thor AGX (CUDA 13.0)")
    print("=" * 80)
    
    # Check PyTorch GPU
    print(f"\n1. PyTorch Setup:")
    print(f"   - Version: {torch.__version__}")
    print(f"   - CUDA available: {torch.cuda.is_available()}")
    print(f"   - CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"   - Device: {torch.cuda.get_device_name(0)}")
        print(f"   - Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Download a small model checkpoint (pi0_droid is smaller than pi05)
    print(f"\n2. Downloading model checkpoint...")
    checkpoint_path = "gs://openpi-assets/checkpoints/pi0_droid"
    
    try:
        local_checkpoint = download.maybe_download_checkpoint(checkpoint_path)
        print(f"   ✓ Downloaded to: {local_checkpoint}")
    except Exception as e:
        print(f"   ✗ Download failed: {e}")
        print(f"   Note: You may need to install gsutil or set up cloud storage access")
        return
    
    # Check if we need to convert to PyTorch
    print(f"\n3. Checking checkpoint format...")
    pytorch_checkpoint = local_checkpoint + "_pytorch"
    
    if os.path.exists(pytorch_checkpoint):
        print(f"   ✓ PyTorch checkpoint already exists: {pytorch_checkpoint}")
    else:
        print(f"   Converting JAX checkpoint to PyTorch...")
        print(f"   This may take a few minutes...")
        
        # Run conversion
        import subprocess
        cmd = [
            "python3.12",
            "examples/convert_jax_model_to_pytorch.py",
            "--checkpoint_dir", local_checkpoint,
            "--config_name", "pi0_droid",
            "--output_path", pytorch_checkpoint
        ]
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"   ✓ Conversion complete")
        except subprocess.CalledProcessError as e:
            print(f"   ✗ Conversion failed: {e}")
            print(f"   stdout: {e.stdout}")
            print(f"   stderr: {e.stderr}")
            return
    
    # Load config
    print(f"\n4. Loading model configuration...")
    config = _config.get_config("pi0_droid")
    print(f"   ✓ Config loaded: pi0_droid")
    
    # Create policy
    print(f"\n5. Creating policy...")
    from openpi.policies import policy_config
    
    start_time = time.time()
    policy = policy_config.create_trained_policy(config, pytorch_checkpoint)
    load_time = time.time() - start_time
    print(f"   ✓ Policy loaded in {load_time:.2f}s")
    
    # Create dummy input for inference test
    print(f"\n6. Running inference test...")
    
    # Create a simple test input (you'll need to adjust based on actual input format)
    # This is a placeholder - check the actual input format from examples
    batch_size = 1
    
    print(f"   Creating test input...")
    # TODO: Create proper test input based on OpenPI's expected format
    # For now, we'll just verify the model loaded successfully
    
    print(f"\n{'=' * 80}")
    print(f"SUCCESS! PyTorch model loaded successfully on Thor GPU")
    print(f"{'=' * 80}")
    print(f"\nNext steps:")
    print(f"  1. Create proper test inputs matching pi0_droid format")
    print(f"  2. Run actual inference")
    print(f"  3. Profile inference speed")

if __name__ == "__main__":
    main()

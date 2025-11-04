#!/usr/bin/env python3
"""
Test real OpenPI PyTorch model inference after successful conversion.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time
import torch
import pathlib
import numpy as np

# Import OpenPI components
from openpi.training import config as _config
from openpi.policies import droid_policy
from openpi.models_pytorch import pi0_pytorch
import safetensors


def main():
    print("=" * 80)
    print("Real OpenPI PyTorch Model Test - Converted Weights")
    print("=" * 80)
    
    # Check PyTorch setup
    print(f"\nPyTorch Setup:")
    print(f"  Version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Paths
    config_name = "pi0_droid"
    pytorch_checkpoint = "/home/thor/.cache/openpi/openpi-assets/checkpoints/pi0_droid_pytorch"
    
    print(f"\n[1/5] Loading config: {config_name}")
    config = _config.get_config(config_name)
    model_config = config.model
    print(f"  Model config: {model_config}")
    
    print(f"\n[2/5] Loading PyTorch model...")
    try:
        # Create model instance
        model = pi0_pytorch.PI0Pytorch(model_config)
        
        # Load converted weights
        model_path = pathlib.Path(pytorch_checkpoint) / "model.safetensors" 
        state_dict = safetensors.torch.load_file(str(model_path))
        
        # Load state dict
        model.load_state_dict(state_dict, strict=False)
        
        # Move to GPU and set to eval mode
        if torch.cuda.is_available():
            model = model.to("cuda")
        model.eval()
        
        # Get model size info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"  ✓ Model loaded successfully!")
        print(f"  Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
        print(f"  Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.1f}M)")
        
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n[3/5] Creating DROID example...")
    try:
        example = droid_policy.make_droid_example()
        print(f"  ✓ Example created")
        print(f"  Example keys: {list(example.keys())}")
        
        # Print shapes for all available keys
        for key, value in example.items():
            if hasattr(value, 'shape'):
                print(f"  {key} shape: {value.shape}")
            elif isinstance(value, (list, tuple)):
                print(f"  {key} length: {len(value)}")
                if len(value) > 0 and hasattr(value[0], 'shape'):
                    print(f"    First item shape: {value[0].shape}")
            else:
                print(f"  {key}: {type(value)} - {value}")
                
    except Exception as e:
        print(f"  ✗ Example creation failed: {e}")
        import traceback  
        traceback.print_exc()
        return
    
    print(f"\n[4/5] Preparing inputs for model...")
    try:
        # Convert to PyTorch tensors and move to GPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Process images from the DROID example structure
        images = []
        image_keys = [k for k in example.keys() if 'image' in k]
        print(f"  Found image keys: {image_keys}")
        
        for img_key in image_keys:
            img = example[img_key]  # (H, W, C)
            # Convert to (C, H, W) and normalize
            img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            images.append(img_tensor.to(device))
        
        # Stack images into batch
        batch_images = torch.stack(images).unsqueeze(0)  # (1, num_images, C, H, W)
        
        # Process joint state (combine joint positions and gripper)
        joint_pos = example['observation/joint_position']  # (7,)
        gripper_pos = example['observation/gripper_position']  # (1,)
        full_state = torch.from_numpy(np.concatenate([joint_pos, gripper_pos])).float().to(device).unsqueeze(0)  # (1, 8)
        
        # For the prompt, we'll need proper tokenization later, but for now create dummy tokens
        prompt_text = example['prompt']
        prompt_tokens = torch.zeros((1, 48), dtype=torch.long, device=device)  # max_token_len=48
        
        print(f"  ✓ Inputs prepared")
        print(f"  Batch images: {batch_images.shape}")
        print(f"  Full state: {full_state.shape}")  
        print(f"  Prompt text: '{prompt_text}'")
        print(f"  Prompt tokens: {prompt_tokens.shape}")
        
    except Exception as e:
        print(f"  ✗ Input preparation failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n[5/5] Running real model inference...")
    
    try:
        # Warm-up run
        print(f"  Running warm-up...")
        with torch.no_grad():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Note: We need to figure out the exact input format for PI0Pytorch
            # Let's try a simple forward pass first
            dummy_input = {
                'images': batch_images,
                'joint_positions': joint_positions,
                'prompt_tokens': prompt_tokens
            }
            
            # For now, let's just see what the model expects
            print(f"  Model class: {model.__class__.__name__}")
            print(f"  Model forward signature: {model.forward.__code__.co_varnames}")
            
    except Exception as e:
        print(f"  ✗ Model introspection failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n" + "=" * 80)
    print("Real model loaded successfully!")
    print("Next step: Determine exact input format for PI0Pytorch.forward()")
    print("=" * 80)


if __name__ == "__main__":
    main()
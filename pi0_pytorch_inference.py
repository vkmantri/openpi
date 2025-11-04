#!/usr/bin/env python3
"""
OpenPI PyTorch inference script for profiling on Thor AGX.
Based on examples/inference.ipynb but using PyTorch instead of JAX
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time
import torch

from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.policies import droid_policy
from openpi.shared import download


def main():
    print("=" * 80)
    print("OpenPI PyTorch Inference - Thor AGX Profiling")
    print("=" * 80)
    
    # Check PyTorch setup
    print(f"\nPyTorch Setup:")
    print(f"  Version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Configuration - using pi0_droid (not pi0_fast which doesn't have PyTorch support)
    config_name = "pi0_droid"
    checkpoint_path = f"gs://openpi-assets/checkpoints/{config_name}"
    pytorch_checkpoint_path = None  # Will be set after conversion
    
    print(f"\n[1/6] Loading config: {config_name}")
    config = _config.get_config(config_name)
    print(f"  Config loaded: {type(config).__name__}")
    
    print(f"\n[2/6] Downloading checkpoint: {checkpoint_path}")
    try:
        checkpoint_dir = download.maybe_download(checkpoint_path)
        print(f"  Checkpoint dir: {checkpoint_dir}")
    except Exception as e:
        print(f"  Error downloading: {e}")
        print(f"  Trying to use cached checkpoint...")
        import pathlib
        cache_dir = pathlib.Path.home() / ".cache" / "openpi" / "checkpoints" / config_name
        if cache_dir.exists():
            checkpoint_dir = cache_dir
            print(f"  Using cached: {checkpoint_dir}")
        else:
            print(f"  No cached checkpoint found. Please check network/gsutil setup.")
            return
    
    # Check if PyTorch version exists, if not convert
    pytorch_checkpoint = str(checkpoint_dir) + "_pytorch"
    
    print(f"\n[3/6] Checking for PyTorch checkpoint...")
    import pathlib
    if pathlib.Path(pytorch_checkpoint).exists():
        print(f"  ✓ PyTorch checkpoint exists: {pytorch_checkpoint}")
    else:
        print(f"  Converting JAX checkpoint to PyTorch...")
        print(f"  This may take several minutes on first run...")
        
        import subprocess
        cmd = [
            "python3.12",
            "examples/convert_jax_model_to_pytorch.py",
            "--checkpoint_dir", str(checkpoint_dir),
            "--config_name", config_name,
            "--output_path", pytorch_checkpoint
        ]
        
        try:
            print(f"  Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"  ✓ Conversion complete!")
            if result.stdout:
                print(f"  Output: {result.stdout[-500:]}")  # Last 500 chars
        except subprocess.CalledProcessError as e:
            print(f"  ✗ Conversion failed!")
            print(f"  Error: {e}")
            if e.stdout:
                print(f"  stdout: {e.stdout[-1000:]}")
            if e.stderr:
                print(f"  stderr: {e.stderr[-1000:]}")
            return
    
    print(f"\n[4/6] Creating trained policy...")
    start_time = time.time()
    try:
        policy = policy_config.create_trained_policy(config, pytorch_checkpoint)
        load_time = time.time() - start_time
        print(f"  Policy loaded in {load_time:.2f} seconds")
        print(f"  Policy type: {type(policy).__name__}")
    except Exception as e:
        print(f"  Error creating policy: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n[5/6] Running inference on dummy DROID example...")
    # Create a dummy example (DROID format)
    try:
        example = droid_policy.make_droid_example()
        print(f"  Example created")
    except Exception as e:
        print(f"  Error creating example: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Warm-up run
    print(f"  Running warm-up inference...")
    try:
        _ = policy.infer(example)
        print(f"  ✓ Warm-up complete")
    except Exception as e:
        print(f"  ✗ Warm-up failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Timed inference runs
    num_runs = 10
    print(f"\n  Running {num_runs} timed inference iterations...")
    
    inference_times = []
    for i in range(num_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start_time = time.time()
        result = policy.infer(example)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        inference_time = time.time() - start_time
        inference_times.append(inference_time)
        print(f"    Run {i+1}/{num_runs}: {inference_time*1000:.2f} ms")
    
    # Statistics
    avg_time = sum(inference_times) / len(inference_times)
    min_time = min(inference_times)
    max_time = max(inference_times)
    
    print(f"\n[6/6] Results:")
    print(f"  Actions shape: {result['actions'].shape}")
    try:
        print(f"  Actions dtype: {result['actions'].dtype}")
        if hasattr(result['actions'], 'device'):
            print(f"  Actions device: {result['actions'].device}")
    except:
        pass
    
    print(f"\n  Inference Performance:")
    print(f"    Average: {avg_time*1000:.2f} ms ({avg_time:.4f} s)")
    print(f"    Min:     {min_time*1000:.2f} ms")
    print(f"    Max:     {max_time*1000:.2f} ms")
    print(f"    Throughput: {1.0/avg_time:.2f} inferences/sec")
    
    # GPU Memory info
    if torch.cuda.is_available():
        print(f"\n  GPU Memory Usage:")
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"    Allocated: {allocated:.2f} GB")
        print(f"    Reserved:  {reserved:.2f} GB")
        print(f"    Total:     {total:.2f} GB")
        print(f"    Free:      {total - allocated:.2f} GB")
    
    # Cleanup
    print(f"\n[Cleanup] Deleting policy to free memory...")
    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print("\n" + "=" * 80)
    print("Inference profiling complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

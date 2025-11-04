#!/usr/bin/env python3
"""
Test real OpenPI inference using the full policy infrastructure.
This should work with the converted PyTorch model.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time

# Import OpenPI components
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.policies import droid_policy


def main():
    print("=" * 80)
    print("Real OpenPI PyTorch Policy Test - Full Infrastructure")
    print("=" * 80)
    
    # Configuration
    config_name = "pi0_droid"
    pytorch_checkpoint = "/home/thor/.cache/openpi/openpi-assets/checkpoints/pi0_droid_pytorch"
    
    print(f"\n[1/4] Loading config: {config_name}")
    config = _config.get_config(config_name)
    print(f"  Config loaded: {type(config).__name__}")
    
    print(f"\n[2/4] Creating trained policy...")
    start_time = time.time()
    try:
        policy = policy_config.create_trained_policy(
            config, 
            pytorch_checkpoint,
            pytorch_device="cuda"  # Force CUDA usage
        )
        load_time = time.time() - start_time
        print(f"  ✓ Policy created in {load_time:.2f} seconds")
        print(f"  Policy type: {type(policy).__name__}")
        print(f"  Is PyTorch: {policy.is_pytorch}")
        print(f"  Device: {policy.pytorch_device}")
    except Exception as e:
        print(f"  ✗ Policy creation failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n[3/4] Creating DROID example...")
    try:
        example = droid_policy.make_droid_example()
        print(f"  ✓ Example created")
        print(f"  Example keys: {list(example.keys())}")
    except Exception as e:
        print(f"  ✗ Example creation failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n[4/4] Running inference...")
    try:
        # Warm-up run
        print(f"  Running warm-up inference...")
        start_time = time.time()
        result = policy.infer(example)
        warmup_time = time.time() - start_time
        print(f"  ✓ Warm-up complete in {warmup_time*1000:.2f} ms")
        
        # Timed inference runs
        num_runs = 10
        print(f"  Running {num_runs} timed inference iterations...")
        
        inference_times = []
        for i in range(num_runs):            
            start_time = time.time()
            result = policy.infer(example)
            inference_time = time.time() - start_time
            inference_times.append(inference_time)
            print(f"    Run {i+1}/{num_runs}: {inference_time*1000:.2f} ms")
        
        # Statistics
        avg_time = sum(inference_times) / len(inference_times)
        min_time = min(inference_times)
        max_time = max(inference_times)
        
        print(f"\n  Results:")
        print(f"    Actions shape: {result['actions'].shape}")
        print(f"    Actions type: {type(result['actions'])}")
        
        print(f"\n  Inference Performance:")
        print(f"    Average: {avg_time*1000:.2f} ms ({avg_time:.4f} s)")
        print(f"    Min:     {min_time*1000:.2f} ms")
        print(f"    Max:     {max_time*1000:.2f} ms")
        print(f"    Throughput: {1.0/avg_time:.2f} inferences/sec")
        
        # Check if it's actually running on GPU
        try:
            import torch
            if torch.cuda.is_available():
                print(f"\n  GPU Memory Usage:")
                allocated = torch.cuda.memory_allocated(0) / 1024**3
                reserved = torch.cuda.memory_reserved(0) / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                print(f"    Allocated: {allocated:.2f} GB")
                print(f"    Reserved:  {reserved:.2f} GB")
                print(f"    Total:     {total:.2f} GB")
        except:
            pass
        
    except Exception as e:
        print(f"  ✗ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n" + "=" * 80)
    print("🎉 SUCCESS! Real OpenPI PyTorch model working with converted weights!")
    print("=" * 80)


if __name__ == "__main__":
    main()
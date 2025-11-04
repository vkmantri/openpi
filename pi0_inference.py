#!/usr/bin/env python3
"""
OpenPI inference script for profiling on Thor AGX.
Based on examples/inference.ipynb
"""
import time
import jax
import jax.numpy as jnp

from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.policies import droid_policy
from openpi.shared import download


def main():
    print("=" * 80)
    print("OpenPI Inference Script - Thor AGX Profiling")
    print("=" * 80)
    
    # Configuration
    config_name = "pi0_fast_droid"
    checkpoint_path = f"gs://openpi-assets/checkpoints/{config_name}"
    
    print(f"\n[1/5] Loading config: {config_name}")
    config = _config.get_config(config_name)
    print(f"Config loaded: {type(config).__name__}")
    
    print(f"\n[2/5] Downloading checkpoint: {checkpoint_path}")
    checkpoint_dir = download.maybe_download(checkpoint_path)
    print(f"Checkpoint dir: {checkpoint_dir}")
    
    print(f"\n[3/5] Creating trained policy...")
    start_time = time.time()
    policy = policy_config.create_trained_policy(config, checkpoint_dir)
    load_time = time.time() - start_time
    print(f"Policy created in {load_time:.2f} seconds")
    print(f"Policy type: {type(policy).__name__}")
    
    print(f"\n[4/5] Running inference on dummy DROID example...")
    # Create a dummy example (DROID format)
    example = droid_policy.make_droid_example()
    
    # Warm-up run
    print("Running warm-up inference...")
    _ = policy.infer(example)
    
    # Timed inference runs
    num_runs = 10
    print(f"Running {num_runs} timed inference iterations...")
    
    inference_times = []
    for i in range(num_runs):
        start_time = time.time()
        result = policy.infer(example)
        inference_time = time.time() - start_time
        inference_times.append(inference_time)
        print(f"  Run {i+1}/{num_runs}: {inference_time*1000:.2f} ms")
    
    # Statistics
    avg_time = sum(inference_times) / len(inference_times)
    min_time = min(inference_times)
    max_time = max(inference_times)
    
    print(f"\n[5/5] Results:")
    print(f"Actions shape: {result['actions'].shape}")
    print(f"Actions dtype: {result['actions'].dtype}")
    print(f"\nInference Performance:")
    print(f"  Average: {avg_time*1000:.2f} ms")
    print(f"  Min:     {min_time*1000:.2f} ms")
    print(f"  Max:     {max_time*1000:.2f} ms")
    print(f"  Throughput: {1.0/avg_time:.2f} inferences/sec")
    
    # JAX device info
    print(f"\nJAX Device Info:")
    devices = jax.devices()
    for device in devices:
        print(f"  {device}")
    
    # Memory info (if available)
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        print(f"\nGPU Memory Usage:")
        print(f"  Used:  {info.used / 1024**3:.2f} GB")
        print(f"  Total: {info.total / 1024**3:.2f} GB")
        print(f"  Free:  {info.free / 1024**3:.2f} GB")
        pynvml.nvmlShutdown()
    except Exception as e:
        print(f"\nGPU memory info not available: {e}")
    
    # Cleanup
    print(f"\n[Cleanup] Deleting policy to free memory...")
    del policy
    
    print("\n" + "=" * 80)
    print("Inference profiling complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

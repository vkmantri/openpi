#!/usr/bin/env python3
"""
Simple PyTorch DROID Policy Benchmark - Direct comparison to JAX performance
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time
import torch
import safetensors.torch
from pathlib import Path

# OpenPI imports
from openpi.training import config as _config
from openpi.models_pytorch import pi0_pytorch

def main():
    print("="*80)
    print("PyTorch DROID Policy Benchmark - Thor AGX CUDA 13.0")
    print("="*80)
    
    # Model loading phase
    print("\n[1/3] Loading PyTorch pi0_droid model...")
    model_start = time.time()
    
    config = _config.get_config("pi0_droid")
    model = pi0_pytorch.PI0Pytorch(config.model)
    
    checkpoint_dir = "/home/thor/.cache/openpi/openpi-assets/checkpoints/pi0_droid_pytorch"
    state_dict = safetensors.torch.load_file(f"{checkpoint_dir}/model.safetensors")
    
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    model = model.cuda()
    model.eval()
    
    model_load_time = time.time() - model_start
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  ✅ Model loaded in {model_load_time:.2f} seconds")
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Missing keys: {len(missing_keys)}")
    
    # Create dummy observation
    print("\n[2/3] Creating dummy observation...")
    
    class SimpleObservation:
        def __init__(self):
            batch_size = 1
            self.images = {
                'base_0_rgb': torch.randn(batch_size, 3, 224, 224, device='cuda'),
                'left_wrist_0_rgb': torch.randn(batch_size, 3, 224, 224, device='cuda'),
                'right_wrist_0_rgb': torch.randn(batch_size, 3, 224, 224, device='cuda'),
            }
            self.image_masks = {k: torch.ones(batch_size, dtype=torch.bool, device='cuda') for k in self.images}
            self.state = torch.randn(batch_size, 32, device='cuda')
            self.tokenized_prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device='cuda')
            self.tokenized_prompt_mask = torch.ones(batch_size, 8, dtype=torch.bool, device='cuda')
            self.token_ar_mask = None
            self.token_loss_mask = None
    
    observation = SimpleObservation()
    actions = torch.randn(1, 10, 32, device='cuda')
    
    print(f"  ✅ Observation created")
    print(f"  State shape: {observation.state.shape}")
    print(f"  Actions shape: {actions.shape}")
    print(f"  Image keys: {list(observation.images.keys())}")
    
    # Benchmark inference
    print("\n[3/3] Running inference benchmark...")
    
    # Warmup
    with torch.no_grad():
        _ = model(observation, actions)
    
    # Benchmark 10 inferences like your test
    num_inferences = 10
    inference_times = []
    
    total_start = time.time()
    
    for i in range(num_inferences):
        with torch.no_grad():
            torch.cuda.synchronize()
            start = time.time()
            result = model(observation, actions)
            torch.cuda.synchronize()
            end = time.time()
            
            inference_time = end - start
            inference_times.append(inference_time)
            print(f"  Inference {i+1:2d}/10: {inference_time*1000:6.2f} ms")
    
    total_time = time.time() - total_start
    avg_inference = sum(inference_times) / len(inference_times)
    
    # Results
    print("\n" + "="*80)
    print("🚀 PyTorch DROID Policy Results (Thor AGX + CUDA 13.0)")
    print("="*80)
    print(f"Model loading time:     {model_load_time:.2f} s")
    print(f"Total inference time:   {total_time:.2f} s")
    print(f"Average inference time: {avg_inference*1000:.2f} ms")
    print(f"Min inference time:     {min(inference_times)*1000:.2f} ms")
    print(f"Max inference time:     {max(inference_times)*1000:.2f} ms")
    print(f"Throughput:             {1.0/avg_inference:.2f} inferences/sec")
    
    # GPU Memory
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    print(f"GPU Memory Allocated:   {allocated:.2f} GB")
    print(f"GPU Memory Reserved:    {reserved:.2f} GB")
    print("="*80)
    
    # Comparison with your JAX results
    print("\n📊 COMPARISON WITH YOUR JAX RESULTS:")
    print("="*80)
    print("Your JAX (CUDA 12.2):     1520.70 ms average")
    print(f"Our PyTorch (CUDA 13.0):  {avg_inference*1000:.2f} ms average")
    print(f"Speedup:                  {1520.70/(avg_inference*1000):.1f}x faster")
    print(f"Throughput improvement:   {(1.0/avg_inference)/(1000/1520.70):.1f}x higher")
    print("="*80)

if __name__ == "__main__":
    main()
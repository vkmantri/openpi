#!/usr/bin/env python3
"""
Real robot trajectory profiling for OpenPI on Thor AGX
Uses actual example generators from OpenPI policy modules
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
import time
import torch
import numpy as np
from typing import Dict, List

# Add OpenPI to path
sys.path.insert(0, '/home/thor/venkat/openpi/src')

from openpi.policies import droid_policy, aloha_policy, libero_policy


def profile_example_generator(
    name: str,
    example_fn,
    num_runs: int = 100
) -> Dict:
    """Profile an example generator function"""
    
    print(f"\n{'='*80}")
    print(f"Profiling: {name}")
    print(f"{'='*80}")
    
    # Generate first example to inspect
    example = example_fn()
    
    print(f"\nExample Structure:")
    for key, value in example.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, dict):
            print(f"  {key}: dict with {len(value)} items")
            for subkey, subval in value.items():
                if isinstance(subval, np.ndarray):
                    print(f"    {subkey}: shape={subval.shape}, dtype={subval.dtype}")
                else:
                    print(f"    {subkey}: {type(subval).__name__}")
        else:
            print(f"  {key}: {type(value).__name__} = {value if not isinstance(value, str) or len(value) < 50 else value[:47] + '...'}")
    
    # Calculate sizes
    total_bytes = 0
    image_bytes = 0
    state_bytes = 0
    
    for key, value in example.items():
        if isinstance(value, np.ndarray):
            size = value.nbytes
            total_bytes += size
            if 'image' in key.lower():
                image_bytes += size
            elif 'state' in key.lower() or 'position' in key.lower():
                state_bytes += size
        elif isinstance(value, dict):
            for subval in value.values():
                if isinstance(subval, np.ndarray):
                    size = subval.nbytes
                    total_bytes += size
                    if 'image' in key.lower() or 'rgb' in key.lower() or 'cam' in key.lower():
                        image_bytes += size
                    else:
                        state_bytes += size
    
    print(f"\nData Sizes:")
    print(f"  Images: {image_bytes / 1024:.1f} KB")
    print(f"  State:  {state_bytes / 1024:.1f} KB")
    print(f"  Total:  {total_bytes / 1024:.1f} KB")
    
    # Profile generation time
    print(f"\nProfiling {num_runs} generations...")
    
    times = []
    for i in range(num_runs):
        start = time.time()
        _ = example_fn()
        elapsed = time.time() - start
        times.append(elapsed)
        
        if (i + 1) % 20 == 0:
            avg = sum(times[-20:]) / 20
            print(f"  Runs {i-18:3d}-{i+1:3d}: {avg*1000:.3f} ms avg")
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    print(f"\nGeneration Performance:")
    print(f"  Average: {avg_time*1000:.3f} ms")
    print(f"  Min:     {min_time*1000:.3f} ms")
    print(f"  Max:     {max_time*1000:.3f} ms")
    print(f"  Rate:    {1.0/avg_time:.1f} examples/sec")
    
    return {
        "name": name,
        "avg_time_ms": avg_time * 1000,
        "throughput": 1.0 / avg_time,
        "image_kb": image_bytes / 1024,
        "state_kb": state_bytes / 1024,
        "total_kb": total_bytes / 1024,
        "example": example
    }


def analyze_pytorch_preprocessing(example: Dict, name: str):
    """Analyze PyTorch preprocessing time for real examples"""
    
    print(f"\n{'='*80}")
    print(f"PyTorch Preprocessing Analysis: {name}")
    print(f"{'='*80}")
    
    device = torch.device("cuda")
    
    # Convert images to PyTorch tensors
    images_to_convert = []
    
    # Handle different example formats
    if "observation/exterior_image_1_left" in example:  # DROID format
        images_to_convert = [
            example["observation/exterior_image_1_left"],
            example["observation/wrist_image_left"]
        ]
    elif "images" in example:  # ALOHA format
        images_to_convert = list(example["images"].values())
    elif "observation/image_primary" in example:  # LIBERO format
        images_to_convert = [example["observation/image_primary"]]
    
    print(f"\nFound {len(images_to_convert)} images to process")
    
    # Profile CPU -> GPU transfer
    print(f"\nProfiling CPU -> GPU transfer...")
    
    transfer_times = []
    for _ in range(50):
        tensors = []
        start = time.time()
        
        for img in images_to_convert:
            # Convert to tensor (H, W, C) -> (C, H, W)
            tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            tensor = tensor.to(device)
            tensors.append(tensor)
        
        torch.cuda.synchronize()
        elapsed = time.time() - start
        transfer_times.append(elapsed)
    
    avg_transfer = sum(transfer_times) / len(transfer_times)
    print(f"  Average transfer time: {avg_transfer*1000:.3f} ms")
    print(f"  Transfer rate: {1.0/avg_transfer:.1f} transfers/sec")
    
    # Profile normalization + augmentation
    print(f"\nProfiling normalization + augmentation...")
    
    # Keep tensors on GPU for augmentation test
    gpu_tensors = [torch.from_numpy(img).permute(2, 0, 1).float().to(device) / 255.0 
                   for img in images_to_convert]
    
    aug_times = []
    for _ in range(50):
        start = time.time()
        
        # Simulate common augmentations
        augmented = []
        for tensor in gpu_tensors:
            # Normalize
            normalized = (tensor - 0.5) / 0.5
            
            # Simulate resize (if needed)
            if normalized.shape[-1] != 224 or normalized.shape[-2] != 224:
                normalized = torch.nn.functional.interpolate(
                    normalized.unsqueeze(0), 
                    size=(224, 224), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
            
            augmented.append(normalized)
        
        torch.cuda.synchronize()
        elapsed = time.time() - start
        aug_times.append(elapsed)
    
    avg_aug = sum(aug_times) / len(aug_times)
    print(f"  Average augmentation time: {avg_aug*1000:.3f} ms")
    print(f"  Augmentation rate: {1.0/avg_aug:.1f} ops/sec")
    
    total_preprocess = avg_transfer + avg_aug
    print(f"\nTotal Preprocessing Time:")
    print(f"  {total_preprocess*1000:.3f} ms ({avg_transfer*1000:.3f} ms transfer + {avg_aug*1000:.3f} ms aug)")
    print(f"  Overhead: ~{total_preprocess/0.109*100:.1f}% of inference time (vs 109ms baseline)")
    
    return {
        "transfer_ms": avg_transfer * 1000,
        "augmentation_ms": avg_aug * 1000,
        "total_preprocess_ms": total_preprocess * 1000
    }


def main():
    print("=" * 80)
    print("Real Robot Trajectory Profiling on Thor AGX")
    print("=" * 80)
    
    print(f"\nSystem Info:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Test all example generators
    generators = [
        ("DROID (table-top manipulation)", droid_policy.make_droid_example),
        ("ALOHA (bi-manual manipulation)", aloha_policy.make_aloha_example),
        ("LIBERO (benchmark tasks)", libero_policy.make_libero_example),
    ]
    
    results = []
    
    for name, gen_fn in generators:
        try:
            result = profile_example_generator(name, gen_fn, num_runs=100)
            results.append(result)
        except Exception as e:
            print(f"\n✗ Error profiling {name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Analyze PyTorch preprocessing for each
    preprocess_results = {}
    for result in results:
        try:
            preprocess_results[result["name"]] = analyze_pytorch_preprocessing(
                result["example"], 
                result["name"]
            )
        except Exception as e:
            print(f"\n✗ Error analyzing preprocessing for {result['name']}: {e}")
    
    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY: Real Robot Trajectory Generation")
    print("=" * 80)
    
    print(f"\n{'Platform':<35} {'Gen Time':<12} {'Throughput':<15} {'Images':<12} {'Total Data':<12}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['name']:<35} {r['avg_time_ms']:>10.3f} ms "
              f"{r['throughput']:>13.1f}/s "
              f"{r['image_kb']:>10.1f} KB "
              f"{r['total_kb']:>10.1f} KB")
    
    if preprocess_results:
        print("\n" + "=" * 80)
        print("SUMMARY: PyTorch Preprocessing Overhead")
        print("=" * 80)
        
        print(f"\n{'Platform':<35} {'Transfer':<12} {'Augment':<12} {'Total':<12} {'% of Inf':<12}")
        print("-" * 80)
        
        for name, pr in preprocess_results.items():
            pct = pr['total_preprocess_ms'] / 109.0 * 100  # vs baseline 109ms inference
            print(f"{name:<35} {pr['transfer_ms']:>10.3f} ms "
                  f"{pr['augmentation_ms']:>10.3f} ms "
                  f"{pr['total_preprocess_ms']:>10.3f} ms "
                  f"{pct:>10.1f}%")
    
    print("\n" + "=" * 80)
    print("Key Findings:")
    print("=" * 80)
    
    if results:
        fastest = min(results, key=lambda x: x['avg_time_ms'])
        largest_data = max(results, key=lambda x: x['total_kb'])
        
        print(f"  Fastest generation: {fastest['name']} - {fastest['avg_time_ms']:.3f} ms")
        print(f"  Largest data: {largest_data['name']} - {largest_data['total_kb']:.1f} KB")
        
        if preprocess_results:
            avg_preprocess = sum(pr['total_preprocess_ms'] for pr in preprocess_results.values()) / len(preprocess_results)
            print(f"  Average preprocessing: {avg_preprocess:.3f} ms (~{avg_preprocess/109*100:.1f}% of inference)")
            print(f"  End-to-end latency estimate: ~{109 + avg_preprocess:.1f} ms (inference + preprocessing)")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

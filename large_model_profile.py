#!/usr/bin/env python3
"""
Large Model and Image Size Profiling for Thor AGX
Tests larger VLA models and higher resolution images
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time
import torch
import torch.nn as nn
from typing import Dict, List

class LargeVLAModel(nn.Module):
    """Large VLA model for stress testing Thor GPU"""
    def __init__(self, hidden_size=4096, num_layers=24, action_dim=32, action_horizon=10, image_size=224):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.image_size = image_size
        
        # Larger vision encoder with higher resolution support
        self.vision_encoder = nn.Sequential(
            # Initial conv layers
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=5),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Middle conv layers
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(),
            
            nn.Conv2d(384, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Adaptive pooling to fixed size
            nn.AdaptiveAvgPool2d((14, 14)),
            nn.Flatten(),
            nn.Linear(512 * 14 * 14, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_size * 2, hidden_size)
        )
        
        # Large Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=32,  # More attention heads
            dim_feedforward=hidden_size * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Action decoder with more capacity
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim * action_horizon)
        )
    
    def forward(self, images, tokens):
        batch_size = images.shape[0]
        vision_features = self.vision_encoder(images).unsqueeze(1)
        combined_features = torch.cat([tokens, vision_features], dim=1)
        transformed = self.transformer(combined_features)
        actions = self.action_head(transformed[:, -1, :])
        return actions.reshape(batch_size, self.action_horizon, self.action_dim)


def profile_large_config(
    model_name: str,
    hidden_size: int,
    num_layers: int,
    batch_size: int,
    seq_len: int,
    image_size: int,
    device: str = "cuda",
    num_runs: int = 20
) -> Dict:
    """Profile a large model configuration"""
    
    action_dim = 32
    action_horizon = 10
    
    print(f"\n{'='*80}")
    print(f"Testing: {model_name}")
    print(f"  Hidden: {hidden_size}, Layers: {num_layers}, Batch: {batch_size}")
    print(f"  Seq: {seq_len}, Image: {image_size}x{image_size}")
    
    try:
        # Create model
        model = LargeVLAModel(hidden_size, num_layers, action_dim, action_horizon, image_size)
        model = model.to(device)
        model.eval()
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {total_params / 1e6:.1f}M ({total_params / 1e9:.2f}B)")
        
        # Create inputs
        images = torch.randn(batch_size, 3, image_size, image_size, device=device)
        tokens = torch.randn(batch_size, seq_len, hidden_size, device=device)
        
        input_size_gb = (images.element_size() * images.nelement() + 
                        tokens.element_size() * tokens.nelement()) / 1024**3
        print(f"  Input size: {input_size_gb:.3f} GB")
        
        # Warm-up
        print(f"  Warming up...", end=" ", flush=True)
        with torch.no_grad():
            _ = model(images, tokens)
        torch.cuda.synchronize()
        print("done")
        
        # Profile
        print(f"  Profiling {num_runs} runs...", end=" ", flush=True)
        inference_times = []
        with torch.no_grad():
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = time.time()
                _ = model(images, tokens)
                torch.cuda.synchronize()
                inference_times.append(time.time() - start)
        print("done")
        
        avg_time = sum(inference_times) / len(inference_times)
        min_time = min(inference_times)
        max_time = max(inference_times)
        
        # Memory
        allocated_gb = torch.cuda.memory_allocated(0) / 1024**3
        reserved_gb = torch.cuda.memory_reserved(0) / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"  ✓ Avg: {avg_time*1000:.2f} ms, Min: {min_time*1000:.2f} ms, Max: {max_time*1000:.2f} ms")
        print(f"  ✓ Memory: {allocated_gb:.2f} GB allocated, {reserved_gb:.2f} GB reserved ({allocated_gb/total_gb*100:.1f}%)")
        print(f"  ✓ Throughput: {batch_size/avg_time:.2f} samples/sec")
        
        # Cleanup
        del model, images, tokens
        torch.cuda.empty_cache()
        
        return {
            "model_name": model_name,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "image_size": image_size,
            "total_params_m": total_params / 1e6,
            "total_params_b": total_params / 1e9,
            "avg_time_ms": avg_time * 1000,
            "min_time_ms": min_time * 1000,
            "max_time_ms": max_time * 1000,
            "throughput": batch_size / avg_time,
            "memory_gb": allocated_gb,
            "memory_percent": allocated_gb / total_gb * 100,
            "success": True
        }
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  ✗ OUT OF MEMORY")
            torch.cuda.empty_cache()
            return {
                "model_name": model_name,
                "success": False,
                "error": "OOM"
            }
        else:
            print(f"  ✗ ERROR: {e}")
            raise


def main():
    print("=" * 100)
    print("LARGE MODEL AND HIGH RESOLUTION IMAGE PROFILING - Thor AGX")
    print("=" * 100)
    
    print(f"\nSystem Info:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  Total Memory: {total_mem_gb:.1f} GB")
    
    # Test configurations - progressively larger
    configs = [
        # Baseline - previously tested
        ("Baseline π₀-small (224px)", 2048, 12, 1, 256, 224),
        
        # Higher resolution images
        ("π₀-small @ 448px", 2048, 12, 1, 256, 448),
        ("π₀-small @ 512px", 2048, 12, 1, 256, 512),
        ("π₀-small @ 640px", 2048, 12, 1, 256, 640),
        ("π₀-small @ 1024px", 2048, 12, 1, 256, 1024),
        
        # Larger models (similar to GPT-2 Large / PaliGemma 3B)
        ("Large-3B (224px)", 4096, 24, 1, 256, 224),
        ("Large-3B @ 448px", 4096, 24, 1, 256, 448),
        ("Large-3B @ 512px", 4096, 24, 1, 256, 512),
        
        # Huge models (similar to GPT-3 / PaliGemma 7B+)
        ("XLarge-7B (224px)", 6144, 32, 1, 256, 224),
        ("XLarge-7B @ 448px", 6144, 32, 1, 256, 448),
        
        # Ultra-large (10B+ params)
        ("XXLarge-10B (224px)", 8192, 40, 1, 256, 224),
        ("XXLarge-10B @ 448px", 8192, 40, 1, 256, 448),
        
        # Batch size scaling with large models
        ("Large-3B batch=2", 4096, 24, 2, 256, 224),
        ("Large-3B batch=4", 4096, 24, 4, 256, 224),
        ("Large-3B batch=8", 4096, 24, 8, 256, 224),
        
        # Extreme config - largest we can try
        ("EXTREME (224px)", 10240, 48, 1, 256, 224),
        ("EXTREME @ 448px", 10240, 48, 1, 256, 448),
    ]
    
    results = []
    
    print(f"\nStarting profiling tests...")
    print("=" * 100)
    
    for config in configs:
        result = profile_large_config(*config)
        if result.get("success", False):
            results.append(result)
    
    # Print summary table
    print("\n" + "=" * 100)
    print("PROFILING SUMMARY - SUCCESSFUL CONFIGURATIONS")
    print("=" * 100)
    
    successful_results = [r for r in results if r.get("success", False)]
    
    if successful_results:
        print(f"\n{'Model':<30} {'Params':<12} {'Img':<10} {'Time (ms)':<12} "
              f"{'Throughput':<15} {'Memory':<15}")
        print("-" * 100)
        
        for r in successful_results:
            params_str = f"{r['total_params_b']:.2f}B" if r['total_params_b'] >= 1 else f"{r['total_params_m']:.0f}M"
            print(f"{r['model_name']:<30} {params_str:<12} {r['image_size']}px{'':<6} "
                  f"{r['avg_time_ms']:>11.2f} {r['throughput']:>13.2f}/s "
                  f"{r['memory_gb']:>8.2f}GB ({r['memory_percent']:>4.1f}%)")
    
    # Analysis
    print("\n" + "=" * 100)
    print("ANALYSIS")
    print("=" * 100)
    
    if successful_results:
        # Largest model
        largest = max(successful_results, key=lambda x: x['total_params_b'])
        print(f"\nLargest model tested:")
        print(f"  {largest['model_name']}: {largest['total_params_b']:.2f}B params")
        print(f"  Performance: {largest['avg_time_ms']:.2f} ms/inference")
        print(f"  Memory: {largest['memory_gb']:.2f} GB ({largest['memory_percent']:.1f}% of {total_mem_gb:.1f} GB)")
        
        # Fastest large model
        large_models = [r for r in successful_results if r['total_params_b'] >= 1.0]
        if large_models:
            fastest_large = min(large_models, key=lambda x: x['avg_time_ms'])
            print(f"\nFastest 1B+ param model:")
            print(f"  {fastest_large['model_name']}: {fastest_large['avg_time_ms']:.2f} ms")
        
        # Highest resolution
        highest_res = max(successful_results, key=lambda x: x['image_size'])
        print(f"\nHighest resolution tested:")
        print(f"  {highest_res['model_name']}: {highest_res['image_size']}x{highest_res['image_size']}px")
        print(f"  Performance: {highest_res['avg_time_ms']:.2f} ms/inference")
        
        # Memory efficiency
        print(f"\nMemory utilization:")
        max_mem = max(successful_results, key=lambda x: x['memory_gb'])
        print(f"  Peak: {max_mem['memory_gb']:.2f} GB ({max_mem['memory_percent']:.1f}%)")
        print(f"  Headroom: {total_mem_gb - max_mem['memory_gb']:.1f} GB remaining")
        
        # Image size impact
        same_model_diff_res = {}
        for r in successful_results:
            base_name = r['model_name'].split('@')[0].split('batch')[0].strip()
            if base_name not in same_model_diff_res:
                same_model_diff_res[base_name] = []
            same_model_diff_res[base_name].append(r)
        
        for base_name, configs in same_model_diff_res.items():
            if len(configs) > 1:
                configs_sorted = sorted(configs, key=lambda x: x['image_size'])
                print(f"\nImage size scaling for {base_name}:")
                for cfg in configs_sorted:
                    print(f"  {cfg['image_size']:4d}px: {cfg['avg_time_ms']:6.2f} ms "
                          f"({cfg['memory_gb']:.2f} GB)")
    
    print("\n" + "=" * 100)
    print("Profiling complete!")
    print("=" * 100)


if __name__ == "__main__":
    main()

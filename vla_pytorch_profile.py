#!/usr/bin/env python3
"""
Minimal PyTorch profiling test for Thor AGX
Tests basic model operations without full OpenPI checkpoint conversion
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time
import torch
import torch.nn as nn

class SimpleVisionLanguageActionModel(nn.Module):
    """Simplified VLA model for profiling"""
    def __init__(self, hidden_size=2048, action_dim=32, action_horizon=10):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        
        # Vision encoder (simplified)
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, hidden_size)
        )
        
        # Transformer layers (simplified)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=16,
            dim_feedforward=hidden_size * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=12)
        
        # Action decoder
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim * action_horizon)
        )
    
    def forward(self, images, tokens):
        # Process images
        batch_size = images.shape[0]
        vision_features = self.vision_encoder(images)
        vision_features = vision_features.unsqueeze(1)  # Add sequence dimension
        
        # Combine with tokens (text features)
        combined_features = torch.cat([tokens, vision_features], dim=1)
        
        # Transformer
        transformed = self.transformer(combined_features)
        
        # Action prediction
        actions = self.action_head(transformed[:, -1, :])  # Use last token
        actions = actions.reshape(batch_size, self.action_horizon, self.action_dim)
        
        return actions


def profile_model(device="cuda"):
    """Profile the VLA model on Thor GPU"""
    print("=" * 80)
    print("VLA Model Profiling on Thor AGX")
    print("=" * 80)
    
    # Model parameters (similar to π₀)
    hidden_size = 2048
    action_dim = 32  # DROID has 32-dim actions (2 arms × 7 DOF + grippers)
    action_horizon = 10
    batch_size = 1
    seq_len = 256  # Token sequence length
    image_size = 224
    
    print(f"\nModel Configuration:")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Action dim: {action_dim}")
    print(f"  Action horizon: {action_horizon}")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Image size: {image_size}x{image_size}")
    
    # Create model
    print(f"\nCreating model...")
    model = SimpleVisionLanguageActionModel(hidden_size, action_dim, action_horizon)
    model = model.to(device)
    model.eval()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params / 1e6:.1f}M")
    
    # Create dummy inputs
    print(f"\nCreating dummy inputs...")
    images = torch.randn(batch_size, 3, image_size, image_size, device=device)
    tokens = torch.randn(batch_size, seq_len, hidden_size, device=device)
    
    # Warm-up
    print(f"\nWarm-up run...")
    with torch.no_grad():
        _ = model(images, tokens)
    torch.cuda.synchronize()
    
    # Profiling runs
    num_runs = 20
    print(f"\nRunning {num_runs} profiling iterations...")
    
    inference_times = []
    
    with torch.no_grad():
        for i in range(num_runs):
            torch.cuda.synchronize()
            start = time.time()
            
            actions = model(images, tokens)
            
            torch.cuda.synchronize()
            elapsed = time.time() - start
            inference_times.append(elapsed)
            
            if (i + 1) % 5 == 0:
                print(f"  Runs {i-3:2d}-{i+1:2d}: {sum(inference_times[-5:]) / 5 * 1000:.2f} ms avg")
    
    # Statistics
    avg_time = sum(inference_times) / len(inference_times)
    min_time = min(inference_times)
    max_time = max(inference_times)
    std_time = (sum((t - avg_time) ** 2 for t in inference_times) / len(inference_times)) ** 0.5
    
    print(f"\n" + "=" * 80)
    print(f"Profiling Results:")
    print(f"=" * 80)
    print(f"  Average:    {avg_time * 1000:.2f} ms ({avg_time:.4f} s)")
    print(f"  Min:        {min_time * 1000:.2f} ms")
    print(f"  Max:        {max_time * 1000:.2f} ms")
    print(f"  Std Dev:    {std_time * 1000:.2f} ms")
    print(f"  Throughput: {1.0 / avg_time:.2f} inferences/sec")
    print(f"  Output shape: {actions.shape}")
    
    # GPU Memory
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    print(f"\nGPU Memory Usage:")
    print(f"  Allocated: {allocated:.2f} GB ({allocated/total*100:.1f}%)")
    print(f"  Reserved:  {reserved:.2f} GB ({reserved/total*100:.1f}%)")
    print(f"  Total:     {total:.2f} GB")
    
    # Cleanup
    del model, images, tokens, actions
    torch.cuda.empty_cache()
    
    print("\n" + "=" * 80)
    print("Profiling complete!")
    print("=" * 80)


if __name__ == "__main__":
    # Check PyTorch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")
        profile_model("cuda")
    else:
        print("CUDA not available!")
        exit(1)

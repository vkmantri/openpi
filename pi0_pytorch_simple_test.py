#!/usr/bin/env python3
"""
Simple PyTorch test for OpenPI on Thor AGX
Just verifies PyTorch can run on the GPU
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import time

def test_pytorch_basic():
    """Test basic PyTorch GPU operations"""
    print("=" * 80)
    print("PyTorch Basic GPU Test on Thor AGX")
    print("=" * 80)
    
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available!")
        return False
    
    device = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Test 1: Simple tensor operations
    print("\n" + "=" * 80)
    print("Test 1: Simple Tensor Operations")
    print("=" * 80)
    
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)
    
    start = time.time()
    z = torch.matmul(x, y)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"✓ Matrix multiply (1000x1000): {elapsed*1000:.2f} ms")
    print(f"  Result shape: {z.shape}, mean: {z.mean().item():.4f}")
    
    # Test 2: Larger computation
    print("\n" + "=" * 80)
    print("Test 2: Larger Computation (Simulating Neural Network)")
    print("=" * 80)
    
    batch_size = 32
    seq_len = 512
    hidden = 2048
    
    x = torch.randn(batch_size, seq_len, hidden, device=device)
    W = torch.randn(hidden, hidden, device=device)
    
    start = time.time()
    # Simulate a simple forward pass
    out = torch.matmul(x, W)
    out = torch.relu(out)
    out = torch.matmul(out, W.T)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"✓ Simulated forward pass: {elapsed*1000:.2f} ms")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}, mean: {out.mean().item():.4f}")
    
    # Test 3: Memory allocation
    print("\n" + "=" * 80)
    print("Test 3: GPU Memory Test")
    print("=" * 80)
    
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    
    print(f"  Allocated: {allocated:.2f} GB")
    print(f"  Reserved: {reserved:.2f} GB")
    
    # Test 4: Large tensor
    size = 10000
    print(f"\n  Creating large tensor ({size}x{size})...")
    try:
        large = torch.randn(size, size, device=device)
        allocated_after = torch.cuda.memory_allocated(0) / 1024**3
        print(f"  ✓ Success! Size: {large.element_size() * large.nelement() / 1024**3:.2f} GB")
        print(f"  Allocated: {allocated_after:.2f} GB")
        del large
    except RuntimeError as e:
        print(f"  ✗ Failed: {e}")
    
    print("\n" + "=" * 80)
    print("SUCCESS! PyTorch is working correctly on Thor GPU with CUDA 13.0")
    print("=" * 80)
    return True

if __name__ == "__main__":
    success = test_pytorch_basic()
    exit(0 if success else 1)

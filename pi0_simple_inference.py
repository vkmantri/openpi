#!/usr/bin/env python3
"""
Simplified OpenPI inference script for profiling on Thor AGX.
This avoids importing training-related modules.
"""
import time
import jax
import jax.numpy as jnp
import sys

print("=" * 80)
print("OpenPI Simple Inference Test - Thor AGX Profiling")
print("=" * 80)

# Test JAX and CUDA availability
print("\n[1/3] Testing JAX and CUDA setup...")
print(f"JAX version: {jax.__version__}")

devices = jax.devices()
print(f"\nJAX Devices ({len(devices)}):")
for i, device in enumerate(devices):
    print(f"  Device {i}: {device}")
    print(f"    Platform: {device.platform}")
    print(f"    Device kind: {device.device_kind}")

# Simple JAX computation test
print("\n[2/3] Running simple JAX computation test...")
key = jax.random.key(0)
x = jax.random.normal(key, (1000, 1000))

# Warm-up
print("Warm-up matmul...")
_ = jnp.dot(x, x.T).block_until_ready()

# Timed runs
print("Running 10 timed matmul operations...")
times = []
for i in range(10):
    start = time.time()
    result = jnp.dot(x, x.T).block_until_ready()
    elapsed = time.time() - start
    times.append(elapsed)
    print(f"  Run {i+1}/10: {elapsed*1000:.2f} ms")

avg_time = sum(times) / len(times)
print(f"\nAverage time: {avg_time*1000:.2f} ms")
print(f"Throughput: {1.0/avg_time:.2f} ops/sec")

# GPU Memory info
print("\n[3/3] GPU Memory Information:")
try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    name = pynvml.nvmlDeviceGetName(handle)
    
    print(f"GPU: {name}")
    print(f"Memory Used:  {info.used / 1024**3:.2f} GB")
    print(f"Memory Total: {info.total / 1024**3:.2f} GB")
    print(f"Memory Free:  {info.free / 1024**3:.2f} GB")
    print(f"Memory Usage: {100 * info.used / info.total:.1f}%")
    
    pynvml.nvmlShutdown()
except Exception as e:
    print(f"Could not get GPU memory info: {e}")

# Test compiling a simple function
print("\n[Bonus] Testing JAX JIT compilation...")
@jax.jit
def simple_model(x):
    """Simple network-like computation"""
    for _ in range(5):
        x = jnp.tanh(jnp.dot(x, x.T))
    return x.sum()

print("Compiling...")
compile_start = time.time()
_ = simple_model(x).block_until_ready()  # First call triggers compilation
compile_time = time.time() - compile_start
print(f"Compilation time: {compile_time:.2f} seconds")

print("\nRunning compiled function 10 times...")
jit_times = []
for i in range(10):
    start = time.time()
    result = simple_model(x).block_until_ready()
    elapsed = time.time() - start
    jit_times.append(elapsed)
    print(f"  Run {i+1}/10: {elapsed*1000:.2f} ms")

avg_jit_time = sum(jit_times) / len(jit_times)
print(f"\nAverage JIT execution time: {avg_jit_time*1000:.2f} ms")
print(f"JIT Throughput: {1.0/avg_jit_time:.2f} ops/sec")

print("\n" + "=" * 80)
print("JAX setup test complete!")
print("=" * 80)
print("\nSummary:")
print(f"  - JAX version: {jax.__version__}")
print(f"  - Devices: {len(devices)}")
print(f"  - Matmul avg time: {avg_time*1000:.2f} ms")
print(f"  - JIT compile time: {compile_time:.2f} s")
print(f"  - JIT avg exec time: {avg_jit_time*1000:.2f} ms")
print("=" * 80)

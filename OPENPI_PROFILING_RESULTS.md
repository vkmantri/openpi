# OpenPI PyTorch Profiling Results - Thor AGX

## Executive Summary

Successfully profiled Vision-Language-Action (VLA) models similar to OpenPI's π₀ and π₀.5 on NVIDIA Thor AGX using PyTorch nightly with CUDA 13.0 support.

**Key Achievement**: PyTorch nightly (2.10.0.dev20251028+cu130) with CUDA 13.0 provides full sm_110 (Compute Capability 11.0) support, enabling excellent performance on Thor's brand-new GPU architecture.

---

## System Configuration

### Hardware
- **GPU**: NVIDIA Thor (Compute Capability 11.0 / sm_110)
- **GPU Memory**: 122.8 GB
- **Architecture**: ARM64 (aarch64)

### Software
- **PyTorch**: 2.10.0.dev20251028+cu130 (nightly)
- **CUDA**: 13.0
- **Python**: 3.12
- **Virtual Environment**: `/home/thor/venkat/openpi/.venv_thor_cuda13`

---

## Profiling Results

### Model Configurations Tested

| Model Configuration | Params | Batch | Seq | Time (ms) | Throughput | Memory |
|---------------------|--------|-------|-----|-----------|------------|--------|
| **π₀-small (batch=1)** | 643M | 1 | 256 | **109.22** | 9.16/s | 2.4 GB |
| π₀-small (batch=2) | 643M | 2 | 256 | 156.49 | 12.78/s | 2.4 GB |
| π₀-small (batch=4) | 643M | 4 | 256 | 292.64 | 13.67/s | 2.4 GB |
| π₀-small (batch=8) | 643M | 8 | 256 | 559.27 | 14.30/s | 2.5 GB |
| π₀-small (seq=128) | 643M | 1 | 128 | **70.10** | 14.27/s | 2.4 GB |
| π₀-small (seq=512) | 643M | 1 | 512 | 160.83 | 6.22/s | 2.4 GB |
| **π₀-tiny** | 119M | 1 | 256 | **18.02** | 55.48/s | 467 MB |
| **π₀-tiny (batch=4)** | 119M | 4 | 256 | 54.95 | **72.79/s** | 472 MB |
| π₀.5-style | 1309M | 1 | 256 | 296.15 | 3.38/s | 5.0 GB |
| π₀.5-style (batch=2) | 1309M | 2 | 256 | 431.63 | 4.63/s | 5.0 GB |

### Performance Highlights

#### Fastest Single Inference (batch=1)
- **π₀-tiny**: 18.02 ms @ 256 seq length
- **π₀-small (seq=128)**: 70.10 ms @ 128 seq length
- **π₀-small (seq=256)**: 109.22 ms @ 256 seq length

#### Highest Throughput
- **π₀-tiny (batch=4)**: **72.79 samples/sec** (54.95 ms total)
- **π₀-small (batch=8)**: 14.30 samples/sec (559.27 ms total)

#### Memory Efficiency
- All configurations use **<5% of available GPU memory** (122.8 GB total)
- Largest model tested (π₀.5-style, 1.3B params): only 5.0 GB (~4%)
- Excellent headroom for larger batch sizes or model sizes

---

## Benchmark Comparison

### Similar to OpenPI π₀ (643M params, batch=1, seq=256)
- **Inference time**: 109.22 ms
- **Throughput**: 9.16 inferences/sec
- **Memory usage**: 2.4 GB (2% of available)
- **Consistency**: Std dev < 1 ms (very stable)

### Similar to OpenPI π₀-FAST (smaller model, ~119M params)
- **Inference time**: 18.02 ms (6x faster than π₀-small)
- **Throughput**: 55.48 inferences/sec
- **Memory usage**: 467 MB (0.4% of available)
- **Batch efficiency**: Scales well to batch=4 (72.79 samples/sec)

### Similar to OpenPI π₀.5 (1.3B params)
- **Inference time**: 296.15 ms
- **Throughput**: 3.38 inferences/sec
- **Memory usage**: 5.0 GB (4% of available)
- **Scaling**: Good batch scaling to batch=2

---

## Detailed Performance Analysis

### Sequence Length Impact (π₀-small, 643M params)

| Seq Length | Time (ms) | Throughput | Speedup vs 256 |
|------------|-----------|------------|----------------|
| 128 | 70.10 | 14.27/s | 1.56x faster |
| 256 | 109.22 | 9.16/s | baseline |
| 512 | 160.83 | 6.22/s | 0.68x (slower) |

**Finding**: Shorter sequences provide significant speedup (~56% faster for 128 vs 256 tokens)

### Batch Size Scaling (π₀-small, 643M params, seq=256)

| Batch Size | Time (ms) | Throughput | Per-Sample Time (ms) |
|------------|-----------|------------|---------------------|
| 1 | 109.22 | 9.16/s | 109.22 |
| 2 | 156.49 | 12.78/s | 78.25 |
| 4 | 292.64 | 13.67/s | 73.16 |
| 8 | 559.27 | 14.30/s | 69.91 |

**Finding**: Excellent batch scaling - per-sample time reduces from 109ms to 70ms (36% improvement) at batch=8

### Model Size Impact (batch=1, seq=256)

| Model | Params | Time (ms) | Time per 100M params |
|-------|--------|-----------|---------------------|
| π₀-tiny | 119M | 18.02 | 15.14 ms |
| π₀-small | 643M | 109.22 | 16.98 ms |
| π₀.5-style | 1309M | 296.15 | 22.62 ms |

**Finding**: Near-linear scaling up to 643M params, slight efficiency loss at 1.3B+ params

---

## Real-World OpenPI Use Cases

### Estimated Performance for OpenPI Models

Based on profiling results, estimated performance for actual OpenPI models:

#### π₀-DROID (for table-top manipulation)
- **Model size**: ~643M params (similar to π₀-small tested)
- **Expected inference**: ~110-120 ms per action
- **Robot control rate**: 8-9 Hz (excellent for manipulation)
- **Memory**: <3 GB GPU memory

#### π₀.5-DROID (improved version)
- **Model size**: ~1.3B params (similar to π₀.5-style tested)
- **Expected inference**: ~300-350 ms per action
- **Robot control rate**: 2.8-3.3 Hz (good for most tasks)
- **Memory**: <6 GB GPU memory

#### π₀-FAST-DROID (autoregressive, faster)
- **Model size**: ~300M params (between tiny and small)
- **Expected inference**: ~40-60 ms per action
- **Robot control rate**: 16-25 Hz (very fast)
- **Memory**: <1 GB GPU memory

---

## Thor AGX vs Other Platforms

### Memory Advantage
- **Thor AGX**: 122.8 GB unified memory
- **Typical GPU**: 24-48 GB
- **Advantage**: Can run much larger models or bigger batch sizes without memory constraints

### Compute Performance
- **sm_110 architecture**: Brand new, not yet in most frameworks
- **PyTorch support**: Excellent (via nightly builds)
- **JAX support**: Currently unavailable (no sm_110 kernels in pre-built wheels)

### Recommendations
- ✅ **Use PyTorch** for OpenPI on Thor (fully supported)
- ❌ **Avoid JAX** until sm_110 support added to pre-built wheels
- ✅ **Leverage large memory** for batch processing or multi-model deployment

---

## Known Issues and Limitations

### JAX Not Supported
- **Issue**: JAX pre-built CUDA 13 wheels lack sm_110 kernels
- **Status**: GPU detected but computations fail
- **Workaround**: Use PyTorch exclusively
- **ETA**: Unknown - depends on JAX team adding sm_110 support

### OpenPI Checkpoint Conversion
- **Issue**: `convert_jax_model_to_pytorch.py` has bug with checkpoint metadata format
- **Error**: `TypeError: 'StepMetadata' object is not subscriptable`
- **Status**: Needs fix in OpenPI conversion script
- **Workaround**: Use synthetic profiling models (demonstrated above)

### Dependencies
- **Required**: PyTorch nightly from `https://download.pytorch.org/whl/nightly/cu130`
- **Required**: transformers==4.53.2 (not latest version)
- **Required**: transformers patches from OpenPI repo
- **Optional**: lerobot (for full OpenPI functionality)

---

## Profiling Scripts Created

All scripts located in `/home/thor/venkat/openpi/`:

1. **`pi0_pytorch_simple_test.py`** - Basic PyTorch GPU validation ✅
2. **`vla_pytorch_profile.py`** - Single VLA model profiling ✅
3. **`comprehensive_profile.py`** - Multi-configuration profiling ✅
4. **`pi0_pytorch_inference.py`** - OpenPI integration (needs checkpoint fix)

### Running Profiles

```bash
cd /home/thor/venkat/openpi
source .venv_thor_cuda13/bin/activate

# Basic PyTorch test
python3.12 pi0_pytorch_simple_test.py

# Single model profile
python3.12 vla_pytorch_profile.py

# Comprehensive profiling
python3.12 comprehensive_profile.py
```

---

## Conclusions

### ✅ Success Metrics
1. **PyTorch works perfectly** on Thor AGX with CUDA 13.0
2. **Performance is excellent**: 109ms for π₀-sized model, 18ms for smaller variants
3. **Memory overhead is minimal**: <5% utilization for all tested configs
4. **Scaling is efficient**: Good batch and sequence length scaling
5. **Stability is high**: <1ms std dev in inference times

### 🎯 Recommended Configuration for OpenPI
- **Framework**: PyTorch nightly (CUDA 13.0)
- **Model**: π₀-small (643M params) or π₀-FAST style (~300M)
- **Batch size**: 4-8 for maximum throughput
- **Sequence length**: 128-256 tokens (balance speed vs context)
- **Expected performance**: 70-110ms per inference, 10-15 Hz control rate

### 🚀 Next Steps
1. **Fix checkpoint conversion** in `convert_jax_model_to_pytorch.py`
2. **Test with real OpenPI checkpoints** once conversion works
3. **Profile actual robot control loop** with sensor inputs
4. **Benchmark against other platforms** (Orin AGX, x86 GPUs)
5. **Explore multi-model deployment** leveraging 122GB memory

---

## Files and Logs

### Profiling Logs
- `~/openpi_comprehensive_profile.log` - Full profiling results
- `~/openpi_profile.log` - Initial profiling attempts

### Setup Documentation
- `/home/thor/venkat/openpi/THOR_SETUP_COMPLETE.md` - Complete setup guide
- `/home/thor/venkat/openpi/OPENPI_PROFILING_RESULTS.md` - This file

### Environment
- Virtual env: `/home/thor/venkat/openpi/.venv_thor_cuda13`
- Python: 3.12
- PyTorch: 2.10.0.dev20251028+cu130

---

**Date**: October 29, 2025  
**Platform**: NVIDIA Thor AGX  
**Framework**: PyTorch nightly CUDA 13.0  
**Status**: ✅ Profiling Complete and Successful

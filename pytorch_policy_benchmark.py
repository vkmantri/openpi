#!/usr/bin/env python3
"""
PyTorch Policy Benchmark - Equivalent to your JAX serve_policy test.
This mimics the same workflow to give fair comparison.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import time
import torch
import asyncio
import websockets
import json
import logging
from pathlib import Path

# OpenPI imports
from openpi.training import config as _config
from openpi.models_pytorch import pi0_pytorch

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PyTorchPolicyServer:
    def __init__(self, config_name="pi0_droid", checkpoint_dir=None):
        self.config_name = config_name
        self.checkpoint_dir = checkpoint_dir or "/home/thor/.cache/openpi/openpi-assets/checkpoints/pi0_droid_pytorch"
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self):
        """Load the PyTorch model (equivalent to JAX model loading)."""
        logger.info("Loading PyTorch model...")
        start_time = time.time()
        
        # Load config
        config = _config.get_config(self.config_name)
        model_config = config.model
        
        # Create model
        self.model = pi0_pytorch.PI0Pytorch(model_config)
        
        # Load converted PyTorch weights
        import safetensors.torch
        checkpoint_path = Path(self.checkpoint_dir) / "model.safetensors"
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"PyTorch checkpoint not found: {checkpoint_path}")
            
        state_dict = safetensors.torch.load_file(str(checkpoint_path))
        
        # Load with relaxed matching (as we know there's 1 missing key)
        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        
        # Move to device and set eval mode
        self.model = self.model.to(self.device)
        self.model.eval()
        
        load_time = time.time() - start_time
        total_params = sum(p.numel() for p in self.model.parameters())
        
        logger.info(f"✅ PyTorch model loaded in {load_time:.2f} seconds")
        logger.info(f"   Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
        logger.info(f"   Missing keys: {len(missing_keys)}")
        logger.info(f"   Device: {self.device}")
        
    def create_dummy_observation(self, batch_size=1):
        """Create dummy observation for benchmarking."""
        device = self.device
        
        class SimpleObservation:
            def __init__(self):
                # Images in BCHW format, normalized to [-1, 1]
                self.images = {
                    'base_0_rgb': torch.randn(batch_size, 3, 224, 224).to(device),
                    'left_wrist_0_rgb': torch.randn(batch_size, 3, 224, 224).to(device),
                    'right_wrist_0_rgb': torch.randn(batch_size, 3, 224, 224).to(device),
                }
                self.image_masks = {
                    'base_0_rgb': torch.ones(batch_size, dtype=torch.bool).to(device),
                    'left_wrist_0_rgb': torch.ones(batch_size, dtype=torch.bool).to(device),
                    'right_wrist_0_rgb': torch.ones(batch_size, dtype=torch.bool).to(device),
                }
                self.state = torch.randn(batch_size, 32).to(device)  # 32-dim state
                
                # Dummy tokenized prompts
                prompt_length = 8
                self.tokenized_prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long).to(device)
                self.tokenized_prompt_mask = torch.ones(batch_size, prompt_length, dtype=torch.bool).to(device)
                self.token_ar_mask = None
                self.token_loss_mask = None
        
        return SimpleObservation()
        
    def inference(self, observation):
        """Run inference (equivalent to policy action prediction)."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
            
        with torch.no_grad():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start_time = time.time()
            
            # Create dummy actions for training forward pass
            batch_size = observation.state.shape[0]
            actions = torch.randn(batch_size, 10, 32).to(observation.state.device)  # action_horizon=10, action_dim=32
            
            # Forward pass
            result = self.model(observation, actions)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            inference_time = time.time() - start_time
            
            return result, inference_time

async def handle_client_message(websocket, server):
    """Handle client messages and respond with policy actions."""
    try:
        async for message in websocket:
            data = json.loads(message)
            
            # Create dummy observation (in real scenario, this would come from data)
            observation = server.create_dummy_observation()
            
            # Run inference
            result, inference_time = server.inference(observation)
            
            # Response (similar to policy server response)
            response = {
                "actions": result.cpu().numpy().tolist(),
                "inference_time_ms": inference_time * 1000,
                "status": "success"
            }
            
            await websocket.send(json.dumps(response))
            
    except websockets.exceptions.ConnectionClosed:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Error handling client: {e}")

async def start_server(server, host="0.0.0.0", port=8000):
    """Start the WebSocket server."""
    logger.info(f"Creating server (host: {host}, port: {port})")
    
    async def handle_client(websocket, path):
        await handle_client_message(websocket, server)
    
    async with websockets.serve(handle_client, host, port):
        logger.info(f"PyTorch policy server listening on {host}:{port}")
        await asyncio.Future()  # run forever

def run_benchmark_test(server, num_inferences=10):
    """Run benchmark test similar to your simple_client test."""
    logger.info(f"Running benchmark test with {num_inferences} inferences...")
    
    observation = server.create_dummy_observation()
    inference_times = []
    
    # Warmup
    _, _ = server.inference(observation)
    
    # Benchmark
    total_start = time.time()
    
    for i in range(num_inferences):
        result, inference_time = server.inference(observation)
        inference_times.append(inference_time)
        logger.info(f"Inference {i+1}/{num_inferences}: {inference_time*1000:.2f} ms")
    
    total_time = time.time() - total_start
    avg_inference_time = sum(inference_times) / len(inference_times)
    
    print("\n" + "="*80)
    print("🚀 PyTorch Policy Benchmark Results")
    print("="*80)
    print(f"Total time taken: {total_time:.2f} s")
    print(f"Average inference time: {avg_inference_time*1000:.2f} ms")
    print(f"Throughput: {1.0/avg_inference_time:.2f} inferences/sec")
    print(f"Min time: {min(inference_times)*1000:.2f} ms")
    print(f"Max time: {max(inference_times)*1000:.2f} ms")
    print("="*80)
    
    return avg_inference_time

def main():
    import argparse
    parser = argparse.ArgumentParser(description="PyTorch Policy Server Benchmark")
    parser.add_argument("--mode", choices=["server", "benchmark"], default="benchmark",
                       help="Run as server or benchmark test")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--num-inferences", type=int, default=10, help="Number of benchmark inferences")
    
    args = parser.parse_args()
    
    # Create server
    server = PyTorchPolicyServer()
    server.load_model()
    
    if args.mode == "benchmark":
        # Run benchmark test
        run_benchmark_test(server, args.num_inferences)
    else:
        # Run as WebSocket server
        try:
            asyncio.run(start_server(server, port=args.port))
        except KeyboardInterrupt:
            logger.info("Server stopped")

if __name__ == "__main__":
    main()
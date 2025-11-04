#!/usr/bin/env python3
"""Debug script to inspect checkpoint metadata structure"""

import orbax.checkpoint as ocp
import pathlib

def debug_metadata():
    checkpoint_dir = "/home/thor/.cache/openpi/openpi-assets/checkpoints/pi0_droid"
    params_path = pathlib.Path(checkpoint_dir) / "params"
    
    print(f"Checking metadata at: {params_path}")
    
    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        
        print(f"Metadata type: {type(metadata)}")
        print(f"Metadata: {metadata}")
        
        # Try to access attributes
        if hasattr(metadata, '__dict__'):
            print(f"Metadata attributes: {metadata.__dict__}")
        
        # Try different approaches to get the actual structure
        try:
            print(f"Dir: {dir(metadata)}")
        except:
            pass
            
        # Try to get the actual tree structure without the metadata wrapper
        try:
            # This might work for orbax checkpoints
            tree_metadata = ckptr.tree_metadata(params_path)
            print(f"Tree metadata type: {type(tree_metadata)}")
            print(f"Tree metadata: {tree_metadata}")
        except Exception as e:
            print(f"tree_metadata failed: {e}")

if __name__ == "__main__":
    debug_metadata()
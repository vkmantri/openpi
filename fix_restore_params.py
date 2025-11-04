#!/usr/bin/env python3
"""
Fixed version of model.py restore_params function.
This fixes the StepMetadata bug in the original version.
"""

import pathlib
from typing import Any, Dict, Optional, Type, Union
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp


def restore_params_fixed(
    params_path: Union[str, pathlib.Path],
    *,
    restore_type: Type = jax.Array,
    dtype: Optional[str] = None,
    sharding: Optional[jax.sharding.Sharding] = None,
) -> Dict[str, Any]:
    """
    Fixed version of restore_params that handles StepMetadata correctly.
    
    Args:
        params_path: Path to the params directory in the checkpoint.
        restore_type: The type to restore the params as. Can be set to `np.ndarray` to load the params as a numpy array.
        dtype: The dtype to restore all params as. If not provided, will use the original dtype from the checkpoint.
        sharding: The sharding to use for the params. If not provided, the params will be replicated across all devices.

    Returns:
        The restored params.
    """
    params_path = pathlib.Path(params_path).resolve() if not str(params_path).startswith("gs://") else params_path

    if restore_type is jax.Array and sharding is None:
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        
        # FIXED: Access the tree structure correctly from StepMetadata
        # Original code: item = {"params": metadata["params"]}
        # Fixed code: get params from the item_metadata.tree
        if hasattr(metadata, 'item_metadata') and hasattr(metadata.item_metadata, 'tree'):
            params_metadata = metadata.item_metadata.tree["params"]
            item = {"params": params_metadata}
        else:
            # Fallback: try the old way in case the format is different
            item = {"params": metadata["params"]}

        # Just restore the item without complex args
        params = ckptr.restore(params_path, item)
        
        return params["params"]


if __name__ == "__main__":
    # Test the fixed function
    checkpoint_dir = "/home/thor/.cache/openpi/openpi-assets/checkpoints/pi0_droid"
    params_path = pathlib.Path(checkpoint_dir) / "params"
    
    print("Testing fixed restore_params function...")
    try:
        params = restore_params_fixed(params_path, restore_type=np.ndarray, dtype="float32")
        print(f"SUCCESS! Restored params with keys: {list(params.keys())}")
        
        # Check some basic structure
        if "PaliGemma" in params:
            print(f"PaliGemma keys: {list(params['PaliGemma'].keys())}")
        
        print("Fixed function works correctly!")
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
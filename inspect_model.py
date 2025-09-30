#!/usr/bin/env python3

import safetensors
import os
from pathlib import Path
import numpy as np

# Find the model file
cache_dir = Path.home() / ".cache/huggingface/hub"
model_dir = cache_dir / "models--microsoft--bitnet-b1.58-2B-4T"

# Find the latest snapshot
snapshots = list(model_dir.glob("snapshots/*"))
if snapshots:
    latest_snapshot = max(snapshots, key=os.path.getctime)
    model_file = latest_snapshot / "model.safetensors"
    
    if model_file.exists():
        print(f"Loading model from: {model_file}")
        
        # Load the safetensors file - use 'pt' framework instead of 'numpy'
        tensors = safetensors.safe_open(str(model_file), framework="pt")
            
        print("\nModel structure:")
        keys = list(tensors.keys())
        
        # Look for lm_head
        lm_head_keys = [k for k in keys if 'lm_head' in k]
        print(f"\nLM Head keys: {lm_head_keys}")
        
        # Group by layer type
        attention_keys = [k for k in keys if 'self_attn' in k]
        mlp_keys = [k for k in keys if 'mlp' in k]
        other_keys = [k for k in keys if 'self_attn' not in k and 'mlp' not in k]
        
        print("\nAttention layers (first few):")
        for key in sorted(attention_keys)[:10]:
            tensor = tensors.get_tensor(key)
            print(f"  {key}: shape={list(tensor.shape)}, dtype={tensor.dtype}")
            
        print("\nMLP layers (first few):")
        for key in sorted(mlp_keys)[:6]:
            tensor = tensors.get_tensor(key)
            print(f"  {key}: shape={list(tensor.shape)}, dtype={tensor.dtype}")
            
        print("\nOther layers:")
        for key in sorted(other_keys):
            tensor = tensors.get_tensor(key)
            print(f"  {key}: shape={list(tensor.shape)}, dtype={tensor.dtype}")
            
    else:
        print(f"Model file not found: {model_file}")
else:
    print("No snapshots found")
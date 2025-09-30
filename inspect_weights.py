#!/usr/bin/env python3

import safetensors
from safetensors import safe_open
import os
from pathlib import Path

# Find the model file
cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
model_dirs = list(cache_dir.glob("models--microsoft--bitnet-b1.58-2B-4T*"))

if not model_dirs:
    print("Model not found in cache")
    exit(1)

model_dir = model_dirs[0] / "snapshots"
snapshot_dirs = list(model_dir.glob("*"))
if not snapshot_dirs:
    print("No snapshots found")
    exit(1)

weights_file = snapshot_dirs[0] / "model.safetensors"

if not weights_file.exists():
    print(f"Weights file not found: {weights_file}")
    exit(1)

print(f"Inspecting weights from: {weights_file}")
print("=" * 60)

with safe_open(weights_file, framework="pt", device="cpu") as f:
    keys = f.keys()
    print(f"Total tensors: {len(keys)}")
    print("\nTensor names and shapes:")
    print("-" * 40)
    
    for key in sorted(keys):
        tensor = f.get_tensor(key)
        print(f"{key:<50} {list(tensor.shape)}")
        
    # Look for patterns
    print("\n" + "=" * 60)
    print("ANALYSIS:")
    print("=" * 60)
    
    # Group by layer type
    embed_keys = [k for k in keys if "embed" in k]
    attn_keys = [k for k in keys if "attn" in k]
    mlp_keys = [k for k in keys if "mlp" in k]
    norm_keys = [k for k in keys if "norm" in k]
    
    print(f"\nEmbedding layers: {len(embed_keys)}")
    for k in embed_keys:
        print(f"  {k}")
        
    print(f"\nAttention layers: {len(attn_keys)}")
    for k in sorted(attn_keys)[:5]:  # Show first 5
        print(f"  {k}")
    if len(attn_keys) > 5:
        print(f"  ... and {len(attn_keys) - 5} more")
        
    print(f"\nMLP layers: {len(mlp_keys)}")
    for k in sorted(mlp_keys)[:5]:  # Show first 5
        print(f"  {k}")
    if len(mlp_keys) > 5:
        print(f"  ... and {len(mlp_keys) - 5} more")
        
    print(f"\nNorm layers: {len(norm_keys)}")
    for k in sorted(norm_keys)[:5]:  # Show first 5
        print(f"  {k}")
    if len(norm_keys) > 5:
        print(f"  ... and {len(norm_keys) - 5} more")
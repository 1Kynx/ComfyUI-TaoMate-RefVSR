"""Convert the paired TaoMate-RefVSR 1550-raw adapter to a MiniMax H3 LoRA.

Usage: python convert_adapter.py adapter.safetensors output.safetensors
Requires torch and safetensors. Runs on CPU and never overwrites an existing file.
"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file


RANK = 128
# (out_features, in_features) of the fused projections in H3-Ref2VA.
PROJECTIONS = {
    "attn.qkv_proj": (21504, 5376),
    "attn.out_proj": (5376, 7168),
    "mlp.fc1": (28672, 5376),
    "mlp.fc2": (5376, 14336),
}


def targets():
    for stack, count in (("blocks", 50), ("token_refiner.blocks", 2)):
        for i in range(count):
            for layer, shape in PROJECTIONS.items():
                yield f"{stack}.{i}.{layer}", shape


def convert(source: Path, destination: Path):
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    if destination.suffix.lower() != ".safetensors":
        raise ValueError("Output must have a .safetensors extension")
    weights = {}
    with safe_open(source, framework="pt", device="cpu") as src:
        metadata = src.metadata() or {}
        if metadata.get("release") != "1550-raw":
            raise ValueError("Expected the TaoMate-RefVSR 1550-raw release")
        expected = {name + suffix for name, _ in targets() for suffix in (".lora_a", ".lora_b")}
        if set(src.keys()) != expected:
            raise ValueError("Expected exactly 416 original adapter tensors, including the token refiner")
        for name, (rows, cols) in targets():
            a, b = src.get_tensor(name + ".lora_a"), src.get_tensor(name + ".lora_b")
            if a.shape != (RANK, cols) or b.shape != (rows, RANK) or a.dtype != torch.float32 or b.dtype != torch.float32:
                raise ValueError(f"{name}: expected FP32 matrices ({RANK}, {cols}) and ({rows}, {RANK})")
            prefix = "diffusion_model." + name
            weights[prefix + ".lora_down.weight"] = a
            weights[prefix + ".lora_up.weight"] = b
            # The release applies B(A(x)) at unit strength, so alpha / rank = 1.
            weights[prefix + ".alpha"] = torch.tensor(float(RANK), dtype=torch.float32)

    metadata.update(format="pt", base_model="MiniMax-H3 Ref2VA", source="TaoLiveAIGC/TaoMate-RefVSR")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "adapter.part"
        save_file(weights, staged, metadata=metadata)
        with safe_open(staged, framework="pt", device="cpu") as result:
            if set(result.keys()) != set(weights) or result.metadata() != metadata:
                raise ValueError("Output keys or metadata changed during serialization")
            for key, original in weights.items():
                saved = result.get_tensor(key)
                if saved.dtype != original.dtype or not torch.equal(saved.view(torch.int32), original.view(torch.int32)):
                    raise ValueError(f"{key}: bitwise verification failed")
        del saved  # release the memory map before moving the file on Windows
        if os.name == "nt":
            staged.rename(destination)  # fails if destination exists on Windows
        else:
            os.link(staged, destination)  # atomic, no overwrite
    print(f"Verified 416 FP32 matrices and 208 alpha values in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)

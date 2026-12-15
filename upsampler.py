"""Use TaoMate's spatial residual and scale embedding with the ComfyUI H3 resizer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils
import folder_paths
from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler
from comfy.ldm.minimax.vae import LATENTS_MEAN, LATENTS_STD


class _SpatialResidual(nn.Module):
    def __init__(self, width, operations):
        super().__init__()
        self.depthwise = operations.Conv3d(
            width, width, (1, 3, 3), padding=(0, 1, 1), groups=width
        )
        self.pointwise = operations.Conv3d(width, width, 1)

    def forward(self, x):
        # Both convolutions have temporal extent 1. No halo is necessary.
        for part in x.split(16, dim=2):
            part.add_(self.pointwise(F.silu(self.depthwise(part.contiguous()))))
        return x


def _conv(layer, x):
    """Keep clip-wide normalization. Tile only 3x3x3 convolutions with a one-frame halo."""
    frames = x.shape[2]
    if frames < 96 or x.shape[-2] < 128:
        return layer(x)
    out = None
    for start in range(0, frames, 24):
        stop = min(start + 24, frames)
        first = max(0, start - 1)
        tile = layer(x[:, :, first:stop + 1].contiguous())
        if out is None:
            out = tile.new_empty(x.shape[0], layer.out_channels, *x.shape[2:])
        out[:, :, start:stop].copy_(tile[:, :, start - first:stop - first])
        del tile
    return out


class _TaoMateUpsampler(MiniMaxH3LatentUpscaler):
    def __init__(self):
        ops = comfy.ops.disable_weight_init
        super().__init__(in_channels=24, channels=512, in_blocks=12, out_blocks=12,
                         temporal_kernel=5, dtype=torch.float32, operations=ops)
        self.spatial_residual = _SpatialResidual(512, ops)

    def memory_required(self, shape, size):
        # Reserve space for full-clip GroupNorm in FP32, mixed-precision
        # activations and cuDNN workspace, in addition to the model weights.
        pixels = max(math.prod(shape[2:]), math.prod(size))
        return shape[0] * self.conv_in.out_channels * pixels * 16 + 512 * 1024**2

    def run_blocks(self, blocks, x, emb):
        # Use the original unfused order of operations. The native fused
        # path folds modulation into GroupNorm before mixed-precision rounding.
        for block in blocks:
            if hasattr(block, "dwconv"):
                h = F.silu(block.norm(x.float()), inplace=True)
                x.add_(block.pwconv(block.dwconv(h)))
            else:
                h = F.silu(block.in_layers[0](x.float()), inplace=True)
                h = _conv(block.in_layers[2], h)
                scale, shift = block.emb_layers(emb)[:, :, None, None, None].chunk(2, 1)
                h = block.out_norm(h.float()).mul_(1 + scale).add_(shift)
                x.add_(_conv(block.out_layers[2], F.silu(h, inplace=True)))
            del h
        return x

    @torch.inference_mode()
    def forward(self, x, size):
        if x.ndim != 5 or x.shape[1] != 24:
            raise ValueError("TaoMate-RefVSR expects a MiniMax H3 video latent [B,24,T,H,W].")
        if tuple(x.shape[2:]) == tuple(size):
            return x
        scale = math.sqrt(math.prod(size[-2:]) / math.prod(x.shape[-2:]))
        # H3 VAE outputs are already normalized. Training used a second affine.
        x = x.float()
        mean = x.new_tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
        std = x.new_tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
        x = (x - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
            emb = self.embed(x.new_tensor([[scale - 1]])).expand(x.shape[0], -1)
            x = self.run_blocks(self.in_blocks, _conv(self.conv_in, x), emb)
            x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
            x = self.run_blocks(self.out_blocks, self.spatial_residual(x), emb)
            x = _conv(self.conv_out, F.silu(self.norm_out(x.float()), inplace=True))
        return x.float() * std + mean


class TaoMateUpsamplerLoader:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("LATENT_UPSCALE_MODEL",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": (folder_paths.get_filename_list("latent_upscale_models"),)}}

    def load(self, model_name):
        path = folder_paths.get_full_path_or_raise("latent_upscale_models", model_name)
        state = comfy.utils.load_torch_file(path, safe_load=True)
        if (len(state) != 326 or "spatial_residual.depthwise.weight" not in state
                or any(t.dtype != torch.float32 for t in state.values())):
            raise ValueError("Select TaoMate-RefVSR-upsampler.safetensors (326 FP32 tensors, spatial residual).")
        with torch.device("meta"):
            model = _TaoMateUpsampler()
        model.load_state_dict(state, strict=True, assign=True)
        model.eval().requires_grad_(False)
        mm.archive_model_dtypes(model)
        patcher = comfy.model_patcher.CoreModelPatcher(
            model, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device(),
            fast_disk=comfy.storage.state_dict_fast_disk(state),
        )
        return (patcher,)

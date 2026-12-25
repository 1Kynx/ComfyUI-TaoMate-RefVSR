"""Source alignment and reference conditioning using ComfyUI's native H3 VAEs and CLIP."""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from comfy.nested_tensor import NestedTensor
from . import media


def _resize(image, size):
    pixels = image[0, ..., :3].detach().cpu().mul(255).round().clamp(0, 255).byte().numpy()
    result = Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(result)).float().div_(255).unsqueeze(0)


def _prefix(image, vae, info, width, height):
    x, y, w, h = info["crop_xywh"]
    ih, iw = image.shape[1:3]
    ratio = min(w / iw, h / ih)
    rw, rh = max(1, round(iw * ratio)), max(1, round(ih * ratio))
    left, top = x + (w - rw) // 2, y + (h - rh) // 2
    rgb = _resize(image, (rw, rh)).movedim(-1, 1)
    rgb = F.pad(rgb, (left, width - rw - left, top, height - rh - top), mode="replicate")
    return vae.encode(rgb.movedim(1, -1).expand(5, -1, -1, -1))


class TaoMateVSRPrepare:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("LATENT", "INT", "INT", "TAOMATE_VIDEO_INFO")
    RETURN_NAMES = ("samples", "width", "height", "info")
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        size = ("INT", {"default": 0, "min": 0, "max": 16384, "step": 2,
                        "tooltip": "Final center crop in pixels. 0 uses the input size multiplied by scale."})
        return {"required": {
            "video": ("VIDEO",), "vae": ("VAE",), "audio_vae": ("VAE",),
            "scale": ("INT", {"default": 2, "min": 2, "max": 4}),
            "output_width": size, "output_height": size,
        }, "optional": {"hd_first_frame": ("IMAGE", {"tooltip": "Only for a matching HD opening frame."})}}

    def encode(self, video, vae, audio_vae, scale, output_width, output_height, hd_first_frame=None):
        frames, pcm, info = media.prepare(video, scale, output_width, output_height)
        n, h, w, _ = frames.shape
        width, height = w * scale, h * scale
        z = vae.encode(frames)
        del frames
        if tuple(z.shape) != (1, 24, 2 + 5 * ((n - 5) // 17), h // 16, w // 16):
            raise ValueError(f"Expected MiniMax H3 video VAE on the 17k+5 grid, got {tuple(z.shape)}.")
        data = {"taomate_size": (width, height)}
        if hd_first_frame is not None:
            data["taomate_prefix"] = _prefix(hd_first_frame, vae, info, width, height)
        ticks = round(n * 40 / 24)
        audio = audio_vae.encode(pcm.movedim(1, -1))
        if tuple(audio.shape[:3]) != (1, 32, 2):
            raise ValueError("Select the MiniMax H3 stereo audio VAE.")
        audio = F.pad(audio[..., :ticks], (0, max(0, ticks - audio.shape[-1])))
        data["samples"] = NestedTensor((z, audio))
        return data, width, height, info


class TaoMateVSRLatentPrepare:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "prepare"
    DESCRIPTION = "Use before or after native H3 latent upscale. H3 Sampling Inputs encodes the optional HD frame at the final size."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}, "optional": {
            "hd_first_frame": ("IMAGE", {"tooltip": "Matching opening image. Only the first image is used."}),
            "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE. Required only with hd_first_frame."}),
        }}

    def prepare(self, samples, hd_first_frame=None, vae=None):
        latent = samples["samples"]
        if latent.is_nested:
            video, audio = latent.unbind()
            if audio.ndim != 4 or audio.shape[:3] != (1, 32, 2):
                raise ValueError("Expected a single MiniMax H3 stereo audio latent.")
        else:
            video = latent
        if video.ndim != 5 or video.shape[:2] != (1, 24):
            raise ValueError("Expected a single MiniMax H3 video latent [1, 24, T, H, W].")
        t, h, w = video.shape[2:]
        if t < 2 or (t - 2) % 5 or min(h, w) < 1:
            raise ValueError("Use H3 video on the 17k+5 frame grid.")
        data = samples.copy()
        # A previous pass may have left a mask or a prefix at a different resolution.
        data.pop("noise_mask", None)
        data.pop("taomate_prefix", None)
        data.pop("taomate_size", None)
        data.pop("taomate_pending_hd", None)
        if not latent.is_nested:
            frames = 5 + 17 * ((t - 2) // 5)
            audio = video.new_zeros((1, 32, 2, round(frames * 40 / media.FPS)))
            data["samples"] = NestedTensor((video, audio))
        if hd_first_frame is not None:
            if vae is None:
                raise ValueError("Connect the H3 video VAE to encode hd_first_frame.")
            # Native H3 upscale copies metadata but resizes only the video tensor.
            data["taomate_pending_hd"] = (hd_first_frame[:1].clone(), vae)
        return (data,)


class TaoMateVSRConditioning:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    DEFAULT_PROMPT = (
        "Restore natural detail and clarity. Preserve the original content, style, framing, "
        "lighting, colors and motion. Use any reference images only for details that match "
        "the scene. Keep textures stable across frames without introducing new elements."
    )
    REFERENCES = tuple(f"reference_{i}" for i in range(1, 10))
    DEFAULT_EDGE = 768
    MIN_EDGE, MAX_EDGE, ALIGNMENT = 512, 2048, 32

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",), "vae": ("VAE",),
            "prompt": ("STRING", {"multiline": True, "default": cls.DEFAULT_PROMPT}),
        }, "optional": {
            **{name: ("IMAGE",) for name in cls.REFERENCES},
            "short_edge": ("INT", {
                "default": cls.DEFAULT_EDGE, "min": cls.MIN_EDGE, "max": cls.MAX_EDGE,
                "step": cls.ALIGNMENT,
                "tooltip": "普通参考图的短边像素数。长边按比例对齐到 32 的倍数。不会改变高清首帧或输出视频尺寸。",
            }),
        }}

    def encode(self, clip, vae, prompt, short_edge=DEFAULT_EDGE, **kwargs):
        if not self.MIN_EDGE <= short_edge <= self.MAX_EDGE or short_edge % self.ALIGNMENT:
            raise ValueError("short_edge must be a multiple of 32 between 512 and 2048.")
        items, refs = [], []
        for name in self.REFERENCES:
            image = kwargs.get(name)
            if image is None:
                continue
            h, w = image.shape[1:3]
            grid = self.ALIGNMENT
            size = tuple(round(side * short_edge / min(h, w) / grid) * grid for side in (w, h))
            resized = _resize(image, size)
            items.append({"type": "image", "data": resized})
            z = vae.encode(resized)
            refs.append(dict(kind="image", latent_h=z.shape[-2], latent_w=z.shape[-1], latent=z))
        if not prompt.strip() and not items:
            raise ValueError("Enter a description or connect at least one reference image.")
        tokens = clip.tokenize(prompt, minimax_ref_items=items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if refs:
            cond = [[emb, {**meta, "minimax_refs": refs}] for emb, meta in cond]
        return (cond,)


class TaoMateVSRFinish:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "finish"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "info": ("TAOMATE_VIDEO_INFO",)}}

    def finish(self, images, info):
        return (media.finish(images, info),)

"""Inputs for native BasicGuider + KSamplerSelect + SamplerCustomAdvanced."""

import torch
import comfy.patcher_extension as pe
from comfy.nested_tensor import NestedTensor
from comfy.ldm.minimax import model as h3

MAX_STEPS = 4


def schedule(steps, sigma):
    if not isinstance(steps, int) or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Choose an integer from 1 to {MAX_STEPS} for steps.")
    if not 0 < sigma <= 1:
        raise ValueError("Choose a starting sigma in (0, 1].")
    clock = torch.linspace(sigma / (12 - 11 * sigma), 0, steps + 1, dtype=torch.float32)
    values = 12 * clock / (1 + 11 * clock)
    values[0], values[-1] = sigma, 0
    return values


class PackedNoise:
    def __init__(self, seed):
        self.seed = seed

    def generate_noise(self, latent):
        video, audio = latent["samples"].unbind()
        _, c, t, h, w = video.shape
        # RefVSR draws rows AFTER patch packing. The same seed on BCTHW is different.
        rows = torch.randn((t * (h // 2) * (w // 2), 4 * c), dtype=torch.float32,
                           generator=torch.Generator(device="cpu").manual_seed(self.seed))
        return NestedTensor((h3.unpatchify_video(rows, t, h // 2, w // 2, c),
                             torch.zeros_like(audio, device="cpu")))


def _reference_latents(refs, target_t, seed):
    result = []
    for ref in refs:
        z = ref["latent"].float()
        if ref["kind"] != "image" or z.shape[:3] != (1, 24, 1):
            raise ValueError("TaoMate accepts image references. Use the H3 Reference Conditioning node.")
        noise = torch.randn((1, 24, target_t + len(refs), *z.shape[-2:]),
                            generator=torch.Generator(device="cpu").manual_seed(seed),
                            dtype=torch.float32)[:, :, :1]
        aug = z.new_tensor(0.999)
        result.append(aug * z + (1 - aug) * noise.to(z.device))
    return result


def _reference_layout(text_len, t, h, w, ticks, refs, prefix, tile_layout=None):
    layout = h3.PackedLayout(text_len, t + (2 if prefix else 0), h, w, ticks, refs=refs)
    if prefix:
        # The opening five frames occupy two read-only latent planes. Restart
        # the generated clip's 1/4/4/4/4 grid after that prefix.
        first = layout.segments[-1][0]
        offset = 2 * (h // 2) * (w // 2)
        pos = layout.position_ids
        pos[first + offset:, 0] = pos[first:-offset, 0].clone() + 5 * 40 / 24
        pos[layout.audio_pos, 0] += 5 * 40 / 24
    # Arbor supplies full-canvas coordinates, but RefVSR owns the time axis.
    # Its native-packing fallback may omit the tile layout altogether.
    if tile_layout is not None and tile_layout.signature[1:] == (t, h, w, ticks):
        rows = (h // 2) * (w // 2)
        start = tile_layout.segments[-1][0]
        grid = tile_layout.position_ids[start:start + rows, 1:]
        video_pos = layout.position_ids[layout.segments[-1][0]:, 1:]
        video_pos.view(-1, rows, 2).copy_(grid)  # includes the two HD planes
        if ticks:
            layout.position_ids[layout.audio_pos, 1:] = tile_layout.position_ids[tile_layout.audio_pos[-2 * ticks:], 1:]
    return layout


class _References:
    """Local MODEL patch only for RefVSR's two different reference clocks.

    Reuse Comfy's H3 projections, blocks, attention, offloading and output head.
    No changes to the base model or to other workflows.
    """
    def __init__(self, hd, seed):
        self.hd = hd
        self.seed = seed

    def __call__(self, executor, x, timestep, context, transformer_options, **kwargs):
        payload = kwargs["minimax_payload"]
        refs = payload.get("refs") or []
        if not refs and self.hd is None:
            return executor(x, timestep, context, transformer_options, **kwargs)
        net = executor.class_obj
        video, audio = x
        _, c, t, h, w = video.shape
        prefix = self.hd
        hd = prefix is not None
        tile = transformer_options.get("arbor_h3_tile")
        if hd and tile is not None:
            y0, y1, x0, x1 = tile
            prefix = prefix[..., y0:y1, x0:x1]
        layout = _reference_layout(context.shape[1], t, h, w, audio.shape[-1], refs, hd,
                                   payload.get("layout") if tile is not None else None)
        payload = {**payload, "visual_cond_noise_aug": 1.0,
                   "cond_video_latents": _reference_latents(refs, t, self.seed)}
        if hd:
            video = torch.cat((prefix.to(device=video.device), video), dim=2)
        transformer_options["minimax_h3_layout"] = layout
        tokens = net._embed_and_pack(video, audio, context, layout, payload, transformer_options)
        sigma = timestep.flatten()[0].float() / 1000
        vtime = float(1 - sigma)
        rtime = max(vtime, 0.999)
        times = sorted({vtime, 1.0, rtime} if refs else {vtime, 1.0})
        v, clean = times.index(vtime), times.index(1.0)
        segments = []
        for a, b, kind in layout.segments:
            if kind == "text":
                tags = payload.get("text_token_tags")
                if tags is None:
                    segments.append((a, b, 3 * v + 1))
                else:
                    segments.extend(h3._tag_runs(a, b, 3 * v, tags))
            elif kind == "ref_img":
                segments.append((a, b, 3 * times.index(rtime)))
            elif kind == "audio":
                segments.append((a, b, 3 * clean + 2))
            elif kind == "video":
                if hd:
                    stop = a + 2 * (h // 2) * (w // 2)
                    segments.append((a, stop, 3 * clean))
                    a = stop
                segments.append((a, b, 3 * v))
                target = (a, b, v)
        t_emb = net._time_embedding(times, video.device, context.dtype)
        tokens = net._run_blocks(tokens, t_emb, segments, layout, transformer_options)
        # Single-head Ref2VA. Skip the unused audio output projection.
        rows, = net.final_layer(tokens, t_emb, target, None, sigma, None, ([1.0, 0.0],))
        velocity = h3.unpatchify_video(rows, t, h // 2, w // 2, c)
        return [-velocity.to(video.dtype), torch.zeros_like(audio)]


class TaoMateVSRScheduler:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "get_sigmas"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "steps": ("INT", {
                "default": 2, "min": 1, "max": MAX_STEPS,
                "display_name": "steps (3–4 experimental)",
                "tooltip": "The official schedule supports 1 or 2 steps. Steps 3 and 4 are experimental.\n"
                           "官方支持 1、2 步，默认 2 步。3、4 步为实验性选项。",
            }),
            "sigma": ("FLOAT", {"default": 0.5, "min": 0.001, "max": 1.0, "step": 0.001}),
        }}

    def get_sigmas(self, steps, sigma):
        return (schedule(steps, sigma),)


class TaoMateVSRSampling:
    CATEGORY = "TaoMate-RefVSR"
    RETURN_TYPES = ("MODEL", "LATENT", "NOISE", "SIGMAS")
    RETURN_NAMES = ("model", "samples", "noise", "sigmas")
    FUNCTION = "prepare"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "samples": ("LATENT",),
            **TaoMateVSRScheduler.INPUT_TYPES()["required"],
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff,
                              "control_after_generate": True}),
        }}

    def prepare(self, model, samples, steps, sigma, seed):
        net = model.get_model_object("diffusion_model")
        if not isinstance(net, h3.MiniMaxH3Model) or net.audio_latents_dim != 32 or net.final_layer.pdd_steps != 1:
            raise ValueError("Select the base MiniMax H3 Ref2VA model with the TaoMate LoRA.")
        if not samples["samples"].is_nested:
            raise ValueError("Connect the H3 AV latent from TaoMate Video Encode through the native H3 upscaler.")
        video, audio = samples["samples"].unbind()
        w, h = video.shape[-1] * 16, video.shape[-2] * 16
        if (w, h) != samples.get("taomate_size", (w, h)):
            raise ValueError("Use both padded width and height outputs from TaoMate Video Encode.")
        if min(w, h) < 32 or w % 32 or h % 32:
            raise ValueError("Final H3 sampling width and height must be multiples of 32.")
        samples = samples.copy()
        pending = samples.pop("taomate_pending_hd", None)
        if pending is not None:
            from .video import _prefix

            image, vae = pending
            prefix = _prefix(image, vae, {"crop_xywh": (0, 0, w, h)}, w, h)
            if tuple(prefix.shape) != (1, 24, 2, h // 16, w // 16):
                raise ValueError("Select the MiniMax H3 video VAE for hd_first_frame.")
            samples.update(taomate_prefix=prefix, taomate_size=(w, h))
        # The built-in H3 inpainting path pins unmasked audio to t=1 at every step.
        masks = NestedTensor((torch.ones_like(video[:, :1]), torch.zeros_like(audio[:, :1])))
        patcher = model.clone()
        patcher.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "taomate_refvsr",
                                     _References(samples.get("taomate_prefix"), seed))
        samples["noise_mask"] = masks
        return patcher, samples, PackedNoise(seed), schedule(steps, sigma)

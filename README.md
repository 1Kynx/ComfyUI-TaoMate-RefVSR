# ComfyUI-TaoMate-RefVSR

Upscale video in ComfyUI with [TaoMate-RefVSR](https://github.com/TaoLiveAIGC/TaoMate-RefVSR). Keep your favorite 480p take and use reference photos to guide a two-step upscale to 2K.

Powered by MiniMax H3. The plugin runs in your existing ComfyUI environment without Diffusers or changes to ComfyUI's source code.

**[Download the LoRAs and latent upsampler on Hugging Face](https://huggingface.co/Denoche/ComfyUI-TaoMate-RefVSR)** · **[Download the 2× example workflow](https://raw.githubusercontent.com/1Kynx/ComfyUI-TaoMate-RefVSR/main/example_workflows/TaoMate-H3-2x-Auto.json)**

## Installation

The example uses ComfyUI 0.49.0 and comfy-kitchen 0.2.44. Run this command from the ComfyUI root directory.

```bash
git clone https://github.com/1Kynx/ComfyUI-TaoMate-RefVSR.git custom_nodes/ComfyUI-TaoMate-RefVSR
```

Follow the [file placement guide](https://huggingface.co/Denoche/ComfyUI-TaoMate-RefVSR#download-both-files) to install **one LoRA** and the shared `TaoMate-RefVSR-upsampler.safetensors`. Restart ComfyUI and refresh your browser.

## Choose a LoRA

The 2× example pairs [`TaoMate-RefVSR-1550-raw-PCA-r16.safetensors`](https://huggingface.co/Denoche/ComfyUI-TaoMate-RefVSR/resolve/main/TaoMate-RefVSR-1550-raw-PCA-r16.safetensors) with [MiniMax H3 Ref2VA Pruned INT8 ConvRot](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors). Keep the diffusion model's `weight_dtype` at `default` and the LoRA strength at `1.0`.

| LoRA | When to use it | ComfyUI loader |
| --- | --- | --- |
| **PCA r16** · 155 MB · BF16 | The example's INT8 ConvRot checkpoint. This experimental rank-16 LoRA includes a correction for the BF16 merge and INT8 requantization used by that checkpoint. | **Load LoRA** (model only, `LoraLoaderModelOnly`) |
| **Original 1550-raw** · 2.48 GB · FP32 | The full rank-128 adapter, with the original learned matrices intact. Choose it for Bypass or as the starting point for other compatible H3 Ref2VA weights. | **Load LoRA** (model only) or **Load LoRA (Bypass, Model Only)** (`LoraLoaderBypassModelOnly`) |

Use only one version at a time. For Bypass, replace the example's LoRA node with the model-only Bypass node, select the original `TaoMate-RefVSR-1550-raw-ComfyUI.safetensors`, and reconnect it between **Load Diffusion Model** and **Model Attention Backend**. Bypass applies the update separately and can be slower.

## Run the 2× workflow

1. Drag [TaoMate-H3-2x-Auto.json](example_workflows/TaoMate-H3-2x-Auto.json) onto the canvas and select your source video.
2. Load an image for `reference_1`. To run with video alone, select its **Load Image** node and press **Ctrl+B** to bypass it.
3. Keep the default prompt or describe the details you want to restore. Click **Run**.

The workflow doubles both dimensions, so a 1280 × 720 clip becomes 2560 × 1440. It saves the result to `ComfyUI/output/video` at 24 fps and preserves the source audio. Silent clips stay silent.

## Reference images

The example has three image inputs wired in advance. Select any **Load Image** node and press **Ctrl+B** to toggle it.

| Input | Default | What to use |
| --- | --- | --- |
| `reference_1` | Enabled | A clear view of the subject or a detail you want to recover. |
| `reference_2` | Bypassed | A second angle or a close-up of a texture, logo, or other detail. |
| `hd_first_frame` | Bypassed | A higher-resolution version of the opening frame with the same pose, framing, and camera angle. |

Connect more images to the next available reference input, up to nine in total. Prompt labels follow the order of active inputs, skipping empty and bypassed slots. With two references enabled, you can specify which details to take from each one.

> Restore the fabric texture from `<Picture 1>` and the stitching from `<Picture 2>`. Keep the original motion and lighting.

The HD first frame guides the opening without replacing it or adding frames. It has no picture number and does not count toward the nine-image limit.

`short_edge` sets the shorter side of each numbered reference image. It defaults to 768 pixels and accepts 512–2048 in steps of 32. The HD first frame and output resolution are unaffected.

## Inference notes

The example uses the default 2 Euler steps, an initial sigma of 0.5, and a fixed seed of 42. In **TaoMate · H3 Sampling Inputs**, set `steps` to 1 or 2 for the official settings. **3 and 4 steps are experimental** and use the same noise schedule with more Euler updates.

The plugin processes the full clip at once, so longer clips require more memory. If VRAM is limited, try a short clip first and reduce `short_edge` to 512 when using reference images.

See [NOTICE](NOTICE) for credits and third-party licenses.

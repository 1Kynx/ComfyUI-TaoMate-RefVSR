# ComfyUI-TaoMate-RefVSR

Native ComfyUI nodes for reference-guided video super-resolution with [TaoMate-RefVSR](https://github.com/TaoLiveAIGC/TaoMate-RefVSR). Powered by MiniMax H3.

在 ComfyUI 中使用普通参考图或高清首帧辅助视频超分辨率。仓库提供 [2× 示例工作流](example_workflows/TaoMate-H3-2x-Auto.json) 和 [LoRA 转换工具](tools/convert_adapter.py)，不含模型权重。

使用 ComfyUI 的 Ref2VA 模型、Qwen3-VL、视频与音频 VAE、原生 LoRA 加载器、H3 潜空间放大节点和 Euler 采样器。此目录提供放大模型加载、视频对齐、参考条件、采样输入和还原原声等节点。无需安装官方推理环境、Diffusers 或另一个 Python 环境。未改动 ComfyUI 源码。

## 安装

示例使用 ComfyUI 0.49.0 和 comfy-kitchen 0.2.44。请使用支持 MiniMax H3、模型注意力后端和模型稀疏注意力的 ComfyUI 版本。在 `ComfyUI` 根目录执行

```bash
git clone https://github.com/1Kynx/ComfyUI-TaoMate-RefVSR.git custom_nodes/ComfyUI-TaoMate-RefVSR
```

### 准备权重

从 [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main) 下载 Ref2VA 主模型、文本编码器和两个 VAE，按下表放入 `ComfyUI/models`。已有对应权重可以直接复用。

| 目录 | 示例使用的文件 |
|---|---|
| `diffusion_models/` | [minimax_h3_ref2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| `text_encoders/` | [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| `vae/` | [minimax_h3_video_vae_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| `vae/` | [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |

另需 [TaoMate-RefVSR](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/main) 的 **1550-raw** 配对权重。

1. 将 [upsampler.safetensors](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/blob/main/upsampler.safetensors) 保存为 `models/latent_upscale_models/TaoMate-RefVSR-upsampler.safetensors`，保留原始 FP32 格式。
2. 将 [adapter.safetensors](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/blob/main/adapter.safetensors) 暂存到 `ComfyUI` 根目录。在该目录使用 ComfyUI 的 Python 环境执行一次转换。已有转换版 LoRA 可跳过这一步。

```bash
python custom_nodes/ComfyUI-TaoMate-RefVSR/tools/convert_adapter.py adapter.safetensors "models/loras/minimax h3/TaoMate-RefVSR-1550-raw-ComfyUI.safetensors"
```

Windows 便携版可将命令开头的 `python` 换为 `..\python_embeded\python.exe`。脚本使用 CPU 转换并逐个校验张量，保留原始文件，目标文件已存在时会停止。

## 开始使用

重启 ComfyUI 并刷新浏览器，将 [TaoMate-H3-2x-Auto.json](example_workflows/TaoMate-H3-2x-Auto.json) 拖到画布。选择源视频和参考图 1，即可使用通用提示词运行。若文件名、子目录或系统路径分隔符不同，请在对应加载器里重新选择权重。输出默认保存在 `ComfyUI/output/video`。

示例按原片宽高放大两倍，1280×720 得到 2560×1440。视频编码节点的 `scale` 为 2，最终宽高均填 0，保留原生潜空间放大节点的宽高连线。

三张图均已接线。参考图 1 默认启用，参考图 2 和高清首帧默认旁路。选中对应的「加载图像」节点按 **Ctrl+B** 即可切换旁路。要只用视频，旁路参考图 1 即可。

## 首帧和普通参考图

- **高清首帧**　官方 `hd_reference` 对应视频编码节点的 `hd_first_frame`。选择与原视频第 0 帧姿态、机位、构图一致的高清图。它不占用提示词中的图片编号。图像会先等比缩放、延展边缘，重复五帧，编码为两个只读潜帧并为目标音视频平移时间坐标。首帧条件不参与去噪，成片不额外增加五帧，也不会直接替换第 0 帧。
- **普通参考图**　「提示词与参考图」预接了 `reference_1` 和 `reference_2`，还可继续接图，最多 9 张。提示词中的 `<Picture 1>`、`<Picture 2>` 按已启用的普通参考图顺序连续编号，跳过旁路节点和空口。每个接口只取输入图像批次的第一张。
- **参考图短边**　`short_edge` 默认 768 像素，可在 512 到 2048 之间按 32 调节。每张普通参考图等比缩放，长边取最接近的 32 的倍数。这个值不改变高清首帧或输出视频的分辨率。多图和大尺寸会增加显存占用，建议先从 512 或 768 试起。旧工作流省略此参数时沿用 768。
- **一图两用**　高清首帧同时也是全片的外观参考时，可以把同一张图分别连到 `hd_first_frame` 与 `reference_1`，这时提示词才使用 `<Picture 1>`。普通参考图与前缀可同时使用，也都可留空。

## 可选的 Arbor 分块精修

使用支持传递分块坐标的 [ComfyUI-Arbor](https://github.com/1Kynx/ComfyUI-Arbor)（`b2473d6` 或更新版本）。将原本接入 BasicGuider 的模型先接到「MiniMax H3 分块精修」，再把分块节点的模型输出接到 BasicGuider。采样器的潜空间、噪声、步进序列及参考图连线保持原样。

高清首帧在潜空间中按块裁剪，普通参考图保留完整画面。分块沿用整幅画面的空间坐标和 TaoMate 的首帧时间偏移。横纵均设为 0 时自动分块，短片或小画面可能整帧运行。横纵均设为 1 时关闭分块。未使用 Arbor 的工作流无需改动。

## 模型与节点

CLIP 类型选择 `minimax`。模型依次经过原生「LoRA 加载器（仅模型）」`LoraLoaderModelOnly`（强度 1）、「模型注意力后端」`comfy kitchen attention` 和「模型稀疏注意力」`spark-attn`，再进入 TaoMate 采样参数节点。示例保留率 20%，起止进度 0.2 到 1.0，条件策略 `exact_kv_and_rows`。序列短于 12,288 个 token 时使用密集注意力。硬件不支持时，可切换到 `pytorch attention` 并旁路稀疏注意力节点。

原始 adapter 中的 416 个 FP32 矩阵全部保留，208 个模块的 rank 和 alpha 均为 128。若需重新转换，使用 [tools/convert_adapter.py](tools/convert_adapter.py)，传入原始 adapter 路径和新的 .safetensors 路径。脚本会拒绝覆盖已有文件。

放大器通过 `TaoMateUpsamplerLoader` 输出标准 `LATENT_UPSCALE_MODEL`，连接原生 `MiniMaxH3LatentUpscaleWithModel`。TaoMate 在三线性插值与输出残差块之间增加了带 SiLU 的空间残差支路。ComfyUI 0.49.0 的通用加载器不包含这条支路，丢弃四个额外权重会改变结果。此处严格加载全部 326 个张量。

## 推理与限制

依据 [发布配置](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/blob/main/config.json) 和 [官方采样实现](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/blob/473f0d997fa844d999a633397bc6ea0a0796e4b2/h3vsr/engine.py)，使用 1550-raw 配对权重、24 fps、Euler 两步、起始 σ 0.5、seed 42。时间偏移 12，默认 σ 序列为 0.5 → 0.324324 → 0。采用 BasicGuider 单分支，使用官方打包顺序生成噪声，音频不去噪。无声输入以静音做条件，保存时不添加音轨。

原始文件按时间戳抽取 24 fps，已裁剪或内存中的 VIDEO 使用 ComfyUI 提供的帧率。空间补齐至 128 的倍数，尾帧补齐至 17k+5，解码后移除填充。视频整段参与采样，显存和内存开销随时长增长。建议 16 GB 显存先用短片测试。量化主干、编码器和原生 VAE 的数值可能与官方原精度推理不同。

日常使用无需克隆上游代码库。开发者如需对照上游实现，可将 `COMFYUI_ROOT` 与 `TAOMATE_ROOT` 分别设为 ComfyUI 目录和上游源码目录，在插件目录使用 ComfyUI 的 Python 运行 `python -m unittest discover -s tests -v`。相关协议及来源见 [NOTICE](NOTICE) 和 [上游说明](https://github.com/TaoLiveAIGC/TaoMate-RefVSR)。

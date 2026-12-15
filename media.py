"""Adapt ComfyUI VIDEO to the temporal, spatial and audio grids used by RefVSR."""

from bisect import bisect_left
from fractions import Fraction
import math

import av
import numpy as np
import torch
from comfy_api.latest import InputImpl, Types


FPS = 24
SAMPLE_RATE = 32000


def _nearest(times, target):
    i = bisect_left(times, target)
    if i == 0 or i == len(times):
        return min(i, len(times) - 1)
    return i if times[i] - target <= target - times[i - 1] + 1e-9 else i - 1


def _read_file(source):
    # Keep presentation timestamps for variable-rate sources. Convert to RGB24
    # only once, without an intermediate encode or an external FFmpeg process.
    frames, times, chunks = [], [], []
    with av.open(source) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        streams = [stream]
        if container.streams.audio:
            track = container.streams.audio[0]
            streams.append(track)
            layout = {1: "mono", 6: "5.1"}.get(track.channels, "stereo")
            resampler = av.AudioResampler(format="fltp", layout=layout)
        dt = 1.0 / float(stream.average_rate or FPS)
        for frame in container.decode(*streams):
            if isinstance(frame, av.AudioFrame):
                chunks.extend(part.to_ndarray() for part in resampler.resample(frame))
                continue
            frames.append(frame.to_ndarray(format="rgb24"))
            # ffprobe prints timestamps to microsecond precision.
            times.append(round(frame.time, 6) if frame.pts is not None else (times[-1] + dt if times else 0))
            last_duration = getattr(frame, "duration", 0)
        if not frames:
            raise ValueError("The source video has no decodable frames.")
        if stream.duration:
            duration = round(float(stream.duration * stream.time_base), 6)
        else:
            tail = round(float(last_duration * stream.time_base), 6) if last_duration else (
                times[-1] - times[-2] if len(times) > 1 else 1 / FPS)
            duration = times[-1] - times[0] + tail
        audio = None
        if container.streams.audio:
            chunks.extend(part.to_ndarray() for part in resampler.resample(None))
            if chunks:
                audio = {"waveform": torch.from_numpy(np.concatenate(chunks, axis=1))[None],
                         "sample_rate": track.rate}
    return frames, times, duration, audio


def _read(video):
    # A trimmed or cropped video can point at the unmodified original. Let
    # ComfyUI apply those edits, just as it does for in-memory components.
    if (isinstance(video, InputImpl.VideoFromFile)
            and not any(video.get_active_trim_window())
            and video.get_active_crop_rect() is None):
        return _read_file(video.get_stream_source())
    parts = video.get_components()
    frames = parts.images[..., :3].detach().cpu()
    if len(frames) == 0:
        raise ValueError("The source video has no frames.")
    fps = float(parts.frame_rate)
    return frames, [i / fps for i in range(len(frames))], len(frames) / fps, parts.audio


def _audio(audio, count, padded_count):
    # The model hears 32 kHz stereo s16 PCM. Keep the original sample rate
    # and channels for the final mux, including an absent track for silent clips.
    samples = torch.zeros((1, 2, round(padded_count * SAMPLE_RATE / FPS)), dtype=torch.float32)
    if audio is None or not audio["waveform"].numel():
        return samples, None
    rate = int(audio["sample_rate"])
    waveform = audio["waveform"][0].detach().to(device="cpu", dtype=torch.float32)
    layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(waveform.shape[0])
    if layout is None:
        waveform, layout = waveform[:2], "stereo"
    original = {"waveform": waveform[None, :, :round(count * rate / FPS)], "sample_rate": rate}
    frame = av.AudioFrame.from_ndarray(waveform.contiguous().numpy(), format="fltp", layout=layout)
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="s16p", layout="stereo", rate=SAMPLE_RATE)
    blocks = resampler.resample(frame) + resampler.resample(None)
    if blocks:
        pcm = np.concatenate([part.to_ndarray() for part in blocks], axis=1)
        length = min(round(count * SAMPLE_RATE / FPS), pcm.shape[1])
        samples[0, :, :length] = torch.from_numpy(pcm[:, :length]).float() / 32768
    return samples, original


def prepare(video, scale=3, output_width=0, output_height=0):
    """Return padded THWC float RGB, stereo waveform [1,2,L], and finish metadata."""
    if scale not in (2, 3, 4):
        raise ValueError("RefVSR scale must be 2, 3 or 4.")
    frames, times, duration, audio = _read(video)
    h, w = frames[0].shape[:2]
    ow = output_width or scale * w // 2 * 2
    oh = output_height or scale * h // 2 * 2
    if min(ow, oh) < 2 or ow % 2 or oh % 2:
        raise ValueError("Output dimensions must be even and positive, or 0 for automatic sizing.")
    cw, ch = (128 * math.ceil(max(src, dst / scale) / 128) for src, dst in ((w, ow), (h, oh)))
    left, top = (cw - w) // 2, (ch - h) // 2
    pads = ((top, ch - h - top), (left, cw - w - left), (0, 0))
    count = max(1, round(duration * FPS))
    padded_count = count + (5 - count) % 17
    pixels = np.empty((padded_count, ch, cw, 3), dtype=np.float32)
    for i in range(count):
        frame = frames[_nearest(times, times[0] + i / FPS)]
        if torch.is_tensor(frame):
            pixels[i] = np.pad(frame.float().numpy(), pads, mode="edge")
            pixels[i].clip(0, 1, out=pixels[i])
        else:
            pixels[i] = np.pad(frame, pads, mode="edge")
            pixels[i] /= 255
    pixels[count:] = pixels[count - 1]
    audio32, original = _audio(audio, count, padded_count)
    info = {"frame_count": count, "audio": original,
            "crop_xywh": ((cw * scale - ow) // 2, (ch * scale - oh) // 2, ow, oh)}
    return torch.from_numpy(pixels), audio32, info


def finish(images, info):
    """Remove only the alignment padding and remux the source audio at 24 fps."""
    x, y, w, h = info["crop_xywh"]
    count = info["frame_count"]
    if len(images) < count or images.shape[1] < y + h or images.shape[2] < x + w:
        raise ValueError("Decoded video is too small for the requested RefVSR crop. Check the upscale size.")
    return InputImpl.VideoFromComponents(Types.VideoComponents(
        images=images[:count, y:y + h, x:x + w, :3], frame_rate=Fraction(FPS), audio=info["audio"]))

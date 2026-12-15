"""Use the ComfyUI interpreter with COMFYUI_ROOT set to its source directory."""

from fractions import Fraction
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


def _import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.getenv("COMFYUI_ROOT"), "requires ComfyUI")
class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ["COMFYUI_ROOT"])
        cls.impl = _import_file("taomate_media", Path(__file__).resolve().parents[1] / "media.py")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(os.environ["COMFYUI_ROOT"])

    def test_silent_tensor_clip(self):
        import torch
        from comfy_api.latest import InputImpl, Types

        frames = torch.rand(3, 70, 130, 3)
        video = InputImpl.VideoFromComponents(Types.VideoComponents(images=frames, frame_rate=Fraction(12)))
        images, audio32, info = self.impl.prepare(video, 2)
        self.assertEqual(images.shape, (22, 128, 256, 3))
        self.assertEqual(audio32.shape, (1, 2, round(22 * 32000 / 24)))
        self.assertFalse(audio32.any())
        self.assertEqual(info, {"frame_count": 6, "crop_xywh": (126, 58, 260, 140), "audio": None})
        # Ties go to the following frame. The final frame fills the temporal padding.
        torch.testing.assert_close(images[:6, 29:99, 63:193], frames[[0, 1, 1, 2, 2, 2]])
        torch.testing.assert_close(images[-1, 0, 0], frames[-1, 0, 0])
        torch.testing.assert_close(images[0, -1, -1], frames[0, -1, -1])
        result = self.impl.finish(images.repeat_interleave(2, 1).repeat_interleave(2, 2), info)
        data = result.get_components()
        self.assertEqual(data.images.shape, (6, 140, 260, 3))
        self.assertEqual(data.frame_rate, 24)
        self.assertIsNone(data.audio)
        with self.assertRaises(ValueError):
            self.impl.prepare(video, 2, 257, 144)

    @unittest.skipUnless(os.getenv("TAOMATE_ROOT") and shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "requires official TaoMate code, FFmpeg and ffprobe")
    def test_vfr_and_audio_against_official(self):
        import numpy as np
        from comfy_api.latest import InputImpl

        ref = _import_file("official_media", Path(os.environ["TAOMATE_ROOT"]) / "h3vsr" / "media.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vfr.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=128x72:duration=1:rate=30", "-f", "lavfi", "-i",
                "sine=frequency=1100:sample_rate=44100:duration=1",
                "-vf", r"select=not(mod(n\,4))*lt(t\,0.5)+gte(t\,0.5)",
                "-fps_mode", "vfr", "-c:v", "libx264", "-c:a", "aac", str(path),
            ], check=True)
            expected = ref.prepare_media(path, work_dir=Path(tmp), scale=3, output_wh=(360, 200))
            images, audio32, info = self.impl.prepare(InputImpl.VideoFromFile(str(path)), 3, 360, 200)
            self.assertEqual(info["crop_xywh"], expected.crop_xywh)
            self.assertEqual(info["frame_count"], expected.frame_count)
            self.assertEqual(info["audio"]["sample_rate"], 44100)
            np.testing.assert_array_equal(images.numpy(), np.load(expected.pixels_path) / np.float32(255))
            pcm = np.fromfile(expected.pcm_path, dtype="<i2").reshape(-1, 2).T
            np.testing.assert_allclose(audio32[0].numpy(), pcm / 32768, atol=1 / 32768, rtol=0)
            output = self.impl.finish(images.repeat_interleave(3, 1).repeat_interleave(3, 2), info)
            saved = Path(tmp) / "output.mp4"
            output.save_to(str(saved))
            restored = InputImpl.VideoFromFile(str(saved))
            self.assertEqual(restored.get_dimensions(), (360, 200))
            self.assertEqual(restored.get_frame_count(), expected.frame_count)
            self.assertEqual(restored.get_frame_rate(), 24)
            self.assertIsNotNone(restored.get_components().audio)


if __name__ == "__main__":
    unittest.main()

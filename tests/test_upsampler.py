"""Set COMFYUI_ROOT and TAOMATE_ROOT to the respective source directories.

Run with the ComfyUI interpreter. The GPU test needs the original upsampler
in ComfyUI's latent_upscale_models folder. No model is downloaded.
"""

import importlib.util
import os
from pathlib import Path
import sys
import unittest


def _import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.getenv("COMFYUI_ROOT"), "requires ComfyUI")
class UpsamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ["COMFYUI_ROOT"])
        cls.impl = _import_file("taomate_upsampler", Path(__file__).resolve().parents[1] / "upsampler.py")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(os.environ["COMFYUI_ROOT"])

    def test_strict_layout(self):
        import torch

        with torch.device("meta"):
            state = self.impl._TaoMateUpsampler().state_dict()
        self.assertEqual(len(state), 326)
        self.assertEqual(state["spatial_residual.depthwise.weight"].shape, (512, 1, 1, 3, 3))
        self.assertEqual(state["spatial_residual.pointwise.weight"].shape, (512, 512, 1, 1, 1))

    def test_conv_halo(self):
        import torch

        with torch.inference_mode():
            conv = torch.nn.Conv3d(2, 3, 3, padding=1)
            x = torch.randn(1, 2, 97, 128, 4)
            torch.testing.assert_close(self.impl._conv(conv, x), conv(x))

    @unittest.skipUnless(os.getenv("TAOMATE_ROOT"), "requires official TaoMate source")
    def test_native_node_matches_official(self):
        import torch
        import comfy.model_management as mm
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16 CUDA")
        official = _import_file("reference", Path(os.environ["TAOMATE_ROOT"]) / "h3vsr" / "upscaler.py")
        config = dict(latents_mean=self.impl.LATENTS_MEAN, latents_std=self.impl.LATENTS_STD)
        rng = torch.Generator().manual_seed(42)
        with torch.inference_mode():
            model, = self.impl.TaoMateUpsamplerLoader().load("TaoMate-RefVSR-upsampler.safetensors")
            ref = official.LatentUpscaler(model.model.state_dict(), config).eval().cuda()
            try:
                for t, h, w, oh, ow in [(3, 6, 8, 12, 16), (1, 4, 6, 10, 16), (17, 6, 8, 12, 16)]:
                    with self.subTest(frames=t):
                        x = torch.randn(1, 24, t, h, w, generator=rng)
                        expected = ref(x.cuda(), (t, oh, ow)).cpu()
                        out = MiniMaxH3LatentUpscaleWithModel.execute(
                            model, {"samples": x}, ow * 16, oh * 16
                        )[0]["samples"]
                        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
            finally:
                mm.unload_all_models()


if __name__ == "__main__":
    unittest.main()

"""Exercise the reference ports with CPU images and stand-ins for Qwen and H3 VAE."""

import importlib
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock


@unittest.skipUnless(os.getenv("COMFYUI_ROOT"), "requires ComfyUI")
class ConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ["COMFYUI_ROOT"])
        cls.addClassCleanup(sys.path.remove, os.environ["COMFYUI_ROOT"])
        # Allow video.py's relative media import without loading a diffusion model.
        package = ModuleType("taomate_conditioning_tests")
        package.__path__ = [str(Path(__file__).resolve().parents[1])]
        sys.modules[package.__name__] = package
        for suffix in ("", ".media", ".video"):
            cls.addClassCleanup(sys.modules.pop, package.__name__ + suffix, None)
        cls.video = importlib.import_module(package.__name__ + ".video")
        cls.node = cls.video.TaoMateVSRConditioning()

    def test_v1_ports(self):
        schema = self.node.INPUT_TYPES()
        self.assertEqual(self.node.FUNCTION, "encode")
        self.assertEqual(self.node.RETURN_TYPES, ("CONDITIONING",))
        self.assertEqual(set(schema["required"]), {"clip", "vae", "prompt"})
        optional = schema["optional"]
        refs = [key for key in optional if key.startswith("reference_")]
        self.assertEqual(refs, [f"reference_{i}" for i in range(1, 10)])
        self.assertTrue(all(optional[key][0] == "IMAGE" for key in refs))
        kind, params = optional["short_edge"]
        self.assertEqual(kind, "INT")
        self.assertEqual([params[k] for k in ("default", "min", "max", "step")], [768, 512, 2048, 32])

    def _check_inputs(self, indices, **settings):
        import torch

        # Deliberately submit references in reverse order. A unique gray value
        # in each image identifies its port after the real Lanczos resize.
        inputs = {}
        for i in reversed(indices):
            h, w = (13, 17) if i % 2 else (17, 13)
            inputs[f"reference_{i}"] = torch.full((1, h, w, 3), i / 255)
        vae, clip = Mock(), Mock()
        latents = []

        def encode(image):
            h, w = image.shape[1:3]
            latent = torch.zeros(1, 24, 1, h // 16, w // 16)
            latents.append(latent)
            return latent

        vae.encode.side_effect = encode
        prompt = "Restore the original motion."
        embedding = object()
        clip.encode_from_tokens_scheduled.return_value = [[embedding, {"tag": 7}]]
        cond, = self.node.encode(clip, vae, prompt, **settings, **inputs)
        clip.tokenize.assert_called_once()
        self.assertEqual(clip.tokenize.call_args.args, (prompt,))
        items = clip.tokenize.call_args.kwargs["minimax_ref_items"]
        clip.encode_from_tokens_scheduled.assert_called_once_with(clip.tokenize.return_value)
        self.assertIs(cond[0][0], embedding)
        self.assertEqual(cond[0][1]["tag"], 7)
        refs = cond[0][1].get("minimax_refs", [])
        self.assertEqual(len(items), len(indices))
        self.assertEqual(len(refs), len(indices))
        self.assertEqual(vae.encode.call_count, len(indices))
        edge = settings.get("short_edge", 768)
        long_edge = 32 * round(edge * 17 / 13 / 32)
        for j, i in enumerate(indices):
            item, ref = items[j], refs[j]
            self.assertEqual((item["type"], ref["kind"]), ("image", "image"))
            image = item["data"]
            self.assertIs(image, vae.encode.call_args_list[j].args[0])
            self.assertEqual(round(image[0, 0, 0, 0].item() * 255), i)
            h, w = (edge, long_edge) if i % 2 else (long_edge, edge)
            self.assertEqual(image.shape, (1, h, w, 3))
            self.assertEqual((ref["latent_h"], ref["latent_w"]), (h // 16, w // 16))
            self.assertIs(ref["latent"], latents[j])

    def test_legacy_and_nine_inputs(self):
        # Omit short_edge exactly as older four-port workflows do.
        for n in (0, 1, 4, 9):
            with self.subTest(count=n):
                self._check_inputs(range(1, n + 1))

    def test_sparse_ports_and_sizes(self):
        self._check_inputs([2, 5, 9], reference_3=None, short_edge=512)
        self._check_inputs([4], short_edge=800)
        self._check_inputs([1], short_edge=2048)

    def test_invalid_short_edge(self):
        import torch

        for value in (480, 513, 767, 2047, 2080):
            with self.subTest(short_edge=value), self.assertRaises(ValueError):
                self.node.encode(Mock(), Mock(), "Restore", short_edge=value,
                                 reference_1=torch.zeros(1, 8, 8, 3))


if __name__ == "__main__":
    unittest.main()

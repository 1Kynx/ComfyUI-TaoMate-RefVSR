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
        for suffix in ("", ".media", ".video", ".sampling"):
            cls.addClassCleanup(sys.modules.pop, package.__name__ + suffix, None)
        cls.video = importlib.import_module(package.__name__ + ".video")
        cls.sampling = importlib.import_module(package.__name__ + ".sampling")
        cls.node = cls.video.TaoMateVSRConditioning()

    def test_second_pass_reuses_av(self):
        import torch
        node = self.video.TaoMateVSRLatentPrepare()
        video = torch.randn(1, 24, 7, 4, 6)
        audio = torch.randn(1, 32, 2, 37)
        latent = self.video.NestedTensor((video, audio))
        source = dict(samples=latent, noise_mask=True, taomate_prefix=True, taomate_size=(48, 32))
        vae = Mock()
        result, = node.prepare(source, vae=vae)
        vae.encode.assert_not_called()
        self.assertIs(result["samples"], latent)
        self.assertNotIn("taomate_size", result)
        self.assertNotIn("taomate_prefix", result)
        self.assertNotIn("noise_mask", result)
        self.assertTrue(source["taomate_prefix"])

    def test_second_pass_video_only_and_prefix(self):
        import torch
        node = self.video.TaoMateVSRLatentPrepare()
        video = torch.randn(1, 24, 12, 4, 6)
        source = dict(samples=video)
        image = torch.ones(1, 32, 32, 3)
        with self.assertRaisesRegex(ValueError, "VAE"):
            node.prepare(source, image)
        vae = Mock()
        vae.encode.return_value = torch.ones(1, 24, 2, 4, 6)
        result, = node.prepare(source, image, vae)
        frames, audio = result["samples"].unbind()
        self.assertIs(frames, video)
        self.assertEqual(tuple(audio.shape), (1, 32, 2, 65))
        self.assertEqual(audio.count_nonzero().item(), 0)
        vae.encode.assert_not_called()
        self.assertNotIn("taomate_prefix", result)
        for invalid in (video[:, :, :1], video[..., :0], video[:, :16]):
            with self.assertRaises(ValueError):
                node.prepare(dict(samples=invalid))

    def test_second_pass_order(self):
        import torch
        prepare = self.video.TaoMateVSRLatentPrepare().prepare
        sampling = self.sampling.TaoMateVSRSampling().prepare
        model = Mock()
        net = Mock(spec=self.sampling.h3.MiniMaxH3Model)
        net.audio_latents_dim = 32
        net.final_layer = Mock(pdd_steps=1)
        model.get_model_object.return_value = net
        source = dict(samples=torch.randn(1, 24, 7, 3, 4))
        large = torch.randn(1, 24, 7, 6, 8)
        image = torch.rand(1, 96, 128, 3)
        vae = Mock()
        vae.encode.return_value = torch.ones(1, 24, 2, 6, 8)
        for hd in (image, None):
            before, = prepare(source, hd, vae)
            with self.assertRaisesRegex(ValueError, "multiples of 32"):
                sampling(model, before, 2, 0.5, 42)
            audio = before["samples"].unbind()[1]
            upscaled = self.video.NestedTensor((large, audio))
            after, = prepare(dict(samples=upscaled), hd, vae)
            for data in (dict(before, samples=upscaled), after):
                vae.reset_mock()
                _, result, _, _ = sampling(model, data, 2, 0.5, 42)
                self.assertNotIn("taomate_pending_hd", result)
                mask, sound = result["noise_mask"].unbind()
                self.assertTrue(mask.all())
                self.assertFalse(sound.any())
                self.assertIs(result["samples"], upscaled)
                if hd is None:
                    vae.encode.assert_not_called()
                else:
                    vae.encode.assert_called_once()
                    self.assertEqual(tuple(vae.encode.call_args.args[0].shape), (5, 96, 128, 3))
                    self.assertIs(result["taomate_prefix"], vae.encode.return_value)
                    self.assertEqual(result["taomate_size"], (128, 96))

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

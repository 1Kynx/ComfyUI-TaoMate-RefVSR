"""Exercise Arbor and TaoMate together on CPU, without loading diffusion weights."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock


@unittest.skipUnless(os.getenv("COMFYUI_ROOT"), "requires ComfyUI")
class ArborTileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["COMFYUI_ROOT"])
        arbor = root / "custom_nodes" / "ComfyUI-Arbor"
        if not (arbor / "arbor" / "nodes_sampling.py").is_file():
            raise unittest.SkipTest("requires ComfyUI-Arbor")
        for path in (root, arbor):
            sys.path.insert(0, str(path))
            cls.addClassCleanup(sys.path.remove, str(path))
        from arbor import nodes_sampling
        cls.tiles = nodes_sampling
        path = Path(__file__).resolve().parents[1] / "sampling.py"
        spec = importlib.util.spec_from_file_location("taomate_tiles", path)
        cls.impl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.impl)

    def test_reference_positions_and_hd_crop(self):
        for grid, hd, images in ((2, True, 2), (2, True, 0), (2, False, 2), (1, True, 2)):
            with self.subTest(grid=grid, hd=hd, images=images):
                self.check_tiles(grid, hd, images)

    def test_native_layout_fallback_still_crops_hd(self):
        self.check_tiles(2, True, 1, fallback=True)

    def check_tiles(self, grid, hd, images, fallback=False):
        import torch
        from comfy.utils import pack_latents, unpack_latents

        t, h, w, ticks = 7, 16, 24, 37
        video = torch.randn(1, 24, t, h, w)
        audio = torch.randn(1, 32, 2, ticks)
        prefix = torch.randn(1, 24, 2, h, w) if hd else None
        refs = [dict(kind="image", latent_h=6, latent_w=8, latent=torch.randn(1, 24, 1, 6, 8))
                for _ in range(images)]
        full = self.impl._reference_layout(9, t, h, w, ticks, refs, hd)
        patch = self.impl._References(prefix, 42)
        x, shapes = pack_latents([video, audio])
        conds = dict(latent_shapes=shapes, c_crossattn=torch.zeros(1, 9, 8),
                     minimax_payload=dict(refs=refs, cond_video_latents=[r["latent"] for r in refs]))
        seen = set()

        def apply(z, timestep, latent_shapes, c_crossattn, minimax_payload, transformer_options=None):
            opts = transformer_options or {}
            box = opts.get("arbor_h3_tile", (0, h, 0, w))
            y0, y1, x0, x1 = box
            seen.add(box)
            v, a = unpack_latents(z, latent_shapes)
            executor = Mock()
            net = executor.class_obj
            net.final_layer.return_value = (-self.impl.h3.patchify_video(v),)
            if fallback:
                minimax_payload = {k: val for k, val in minimax_payload.items() if k != "layout"}
            out = patch(executor, (v, a), timestep, c_crossattn, opts, minimax_payload=minimax_payload)
            packed, sound, _, layout, payload, _ = net._embed_and_pack.call_args.args
            expected = torch.cat((prefix[..., y0:y1, x0:x1], v), dim=2) if hd else v
            torch.testing.assert_close(packed, expected)
            torch.testing.assert_close(sound, audio)
            self.assertEqual(len(payload["cond_video_latents"]), images)
            if not fallback:
                for (i, j, kind), (lo, hi, _) in zip(layout.segments, full.segments, strict=True):
                    pos = full.position_ids[lo:hi]
                    if kind == "video":
                        pos = pos.view(-1, h // 2, w // 2, 3)[:, y0//2:y1//2, x0//2:x1//2]
                    torch.testing.assert_close(layout.position_ids[i:j], pos.reshape(-1, 3))
            return pack_latents(out)[0]

        wrapper = self.tiles.make_wrapper(grid, grid, 4, 4)
        result = wrapper(apply, dict(input=x, timestep=torch.tensor([500.]), c=conds))
        self.assertEqual(len(seen), grid * grid)
        v, a = unpack_latents(result, shapes)
        torch.testing.assert_close(v, video)
        torch.testing.assert_close(a, torch.zeros_like(audio))

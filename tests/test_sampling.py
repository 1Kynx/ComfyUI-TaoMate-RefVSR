"""CPU comparisons with the upstream engine. Set COMFYUI_ROOT and TAOMATE_ROOT."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest


class _ZeroVelocity:
    """Keep the upstream packer and Euler loop, replacing only the learned model."""

    def refine_prompt_embeds(self, embeds, *args, **kwargs):
        return embeds

    def build_rope_cache(self, positions, **kwargs):
        return positions

    def __call__(self, x, img_pos_for_infer_output_info, **kwargs):
        return x[0, img_pos_for_infer_output_info["position_ids"]].zero_(), None


def _clip(t, h, w, ticks, refs, prefix):
    import torch

    geom = dict(video_latent_t=t, video_latent_h=h, video_latent_w=w, audio_latent_t=ticks)
    shared = dict(text_hidden=torch.zeros(9, 8), text_tags=torch.ones(9, dtype=torch.long),
                  ref_blocks=refs, condition_rows=torch.empty(0, 96), audio_rows=torch.zeros(ticks * 2, 32),
                  hd_anchor_rows=torch.zeros(h * w // 2, 96) if prefix else None)
    return geom, shared


@unittest.skipUnless(os.getenv("COMFYUI_ROOT") and os.getenv("TAOMATE_ROOT"),
                     "requires ComfyUI and official TaoMate code")
class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        roots = [os.environ["COMFYUI_ROOT"], os.environ["TAOMATE_ROOT"]]
        sys.path[:0] = roots
        for root in roots:
            cls.addClassCleanup(sys.path.remove, root)
        from h3vsr import engine
        from digitalhuman_h3.model import condition_noise

        cls.engine = engine
        cls.cond = condition_noise
        path = Path(__file__).resolve().parents[1] / "sampling.py"
        spec = importlib.util.spec_from_file_location("taomate_sampling", path)
        cls.impl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.impl)

    def test_schedule(self):
        for steps in (1, 2):
            for sigma in (0.001, 0.25, 0.5, 0.7, 1.0):
                with self.subTest(steps=steps, sigma=sigma):
                    self.assertEqual(self.impl.schedule(steps, sigma).tolist(),
                                     self.engine.sigma_schedule(sigma, steps))
        for steps, sigma in ((0, 0.5), (5, 0.5), (2.5, 0.5), (1, 0), (2, 1.01)):
            with self.assertRaises(ValueError):
                self.impl.schedule(steps, sigma)

    def test_standalone_scheduler(self):
        node = self.impl.TaoMateVSRScheduler()
        self.assertEqual(list(node.INPUT_TYPES()["required"]), ["steps", "sigma"])
        self.assertEqual(node.RETURN_TYPES, ("SIGMAS",))
        for steps in range(1, 5):
            for sigma in (0.001, 0.5, 0.8, 1.0):
                values, = getattr(node, node.FUNCTION)(steps, sigma)
                self.assertEqual(values.tolist(), self.impl.schedule(steps, sigma).tolist())

    def test_steps_input(self):
        kind, options = self.impl.TaoMateVSRSampling.INPUT_TYPES()["required"]["steps"]
        self.assertEqual(kind, "INT")
        self.assertEqual((options["min"], options["default"], options["max"]), (1, 2, 4))
        self.assertIn("experimental", options["display_name"].lower())

    def test_experimental_schedules(self):
        import torch

        # At sigma 0.5 the unshifted clock starts at 1/13.
        for steps, expected in (
            (3, [0.5, 24 / 61, 6 / 25, 0.0]),
            (4, [0.5, 36 / 85, 12 / 37, 4 / 21, 0.0]),
        ):
            with self.subTest(steps=steps):
                torch.testing.assert_close(self.impl.schedule(steps, 0.5), torch.tensor(expected))

    def test_packed_noise(self):
        import torch

        for t, h, w, ticks, seed in ((2, 6, 8, 8, 42), (7, 8, 6, 37, 0), (12, 4, 6, 65, 1234567)):
            with self.subTest(seed=seed):
                geom, shared = _clip(t, h, w, ticks, [], False)
                video = torch.zeros(1, 24, t, h, w)
                audio = torch.ones(1, 32, 2, ticks)
                # With sigma=1 and zero predicted velocity the official loop
                # returns exactly the initial noise in BCTHW layout.
                expected = self.engine.denoise_latents(
                    _ZeroVelocity(), video, shared, geom, torch.device("cpu"), None,
                    sigma=1.0, steps=1, seed=seed)
                latent = {"samples": self.impl.NestedTensor((video, audio))}
                noise, silent = self.impl.PackedNoise(seed).generate_noise(latent).unbind()
                torch.testing.assert_close(noise, expected, atol=0, rtol=0)
                torch.testing.assert_close(silent, torch.zeros_like(audio), atol=0, rtol=0)

    def test_reference_latents(self):
        import torch

        rng = torch.Generator().manual_seed(7)
        refs = [dict(kind="image", latent=torch.randn(1, 24, 1, h, w, generator=rng))
                for h, w in [(6, 8), (8, 6), (4, 4)] * 3]
        for n in (0, 1, 2, 4, 9):
            with self.subTest(references=n):
                actual = self.impl._reference_latents(refs[:n], 12, 42)
                self.assertEqual(len(actual), n)
                for ref, latent in zip(refs, actual):
                    z = ref["latent"]
                    expected = self.cond.minimax_h3_imgvid_cond_noise_aug_rows(
                        self.engine.minimax_h3_patchify_video_latent(z, patch_size=(1, 2, 2)),
                        condition_shapes=[z.shape[2:]], target_latent_t=12, imgvid_cond_num_frames=n,
                        generator=torch.Generator().manual_seed(42), noise_aug=0.999)
                    torch.testing.assert_close(self.impl.h3.patchify_video(latent), expected, atol=0, rtol=0)

    def test_reference_layout(self):
        import torch

        images = [dict(kind="image", latent_h=h, latent_w=w) for h, w in ((6, 8), (8, 4), (4, 6)) * 3]
        for n in (0, 1, 2, 4, 9):
            refs = images[:n]
            for prefix in (False, True):
                with self.subTest(references=len(refs), prefix=prefix):
                    geom, shared = _clip(12, 8, 10, 65, refs, prefix)
                    official = self.engine.FullClipBranch(
                        _ZeroVelocity(), shared, geom, torch.device("cpu"), None)
                    branch = official.branch
                    layout = self.impl._reference_layout(9, 12, 8, 10, 65, refs, prefix)
                    # The multi-GPU packer pads to 64 rows. Compare all active
                    # rows at the float32 precision used to construct RoPE.
                    used = branch.static_kwargs["packed_seq_params"]["max_seqlen_q"]
                    self.assertEqual(layout.seq_len, used)
                    torch.testing.assert_close(layout.position_ids.float(), branch.img_position_ids_host[:used],
                                               atol=0, rtol=0)
                    self.assertTrue(torch.equal(layout.img_pos, branch.img_pos))
                    self.assertTrue(torch.equal(layout.audio_pos, branch.audio_pos))
                    first, stop, _ = layout.segments[-1]
                    target = first + (2 * 4 * 5 if prefix else 0)
                    if prefix:
                        self.assertTrue(torch.equal(torch.arange(first, target), official.clean_positions))
                    self.assertTrue(torch.equal(torch.arange(target, stop), branch.img_target_seq_idx))


if __name__ == "__main__":
    unittest.main()

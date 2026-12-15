"""CPU tests with synthetic inputs and a small randomly initialized U-Net."""

import unittest

import numpy as np
import torch
from diffusers import DDIMScheduler, UNet2DConditionModel
from PIL import Image

from attention import transfer_pass
from hir import hir
from lsr import refine_attention
from sampling import denoise_step, gate


class TestFSPR(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.mask = torch.zeros(1, 1, 8, 8)
        self.mask[:, :, 2:6, 2:6] = 1

    def test_attention(self):
        q, k, v = torch.randn(3, 1, 2, 64, 8)
        base = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        fg = self.mask.flatten().bool()
        edited = refine_attention(q, k, v, self.mask)
        self.assertTrue(torch.equal(edited[:, :, ~fg], base[:, :, ~fg]))
        self.assertFalse(torch.equal(edited[:, :, fg], base[:, :, fg]))
        for mask in (self.mask * 0, torch.ones_like(self.mask)):
            torch.testing.assert_close(refine_attention(q, k, v, mask), base)

    def test_gate(self):
        self.assertEqual([i for i in range(20) if gate(i)], list(range(12, 18)))
        self.assertAlmostEqual(gate(12), 0.015)
        self.assertAlmostEqual(gate(17), gate(12))
        self.assertEqual(gate(14, strength=0), 0)

    def test_sampling(self):
        unet = UNet2DConditionModel(
            sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(16,), down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",), cross_attention_dim=8,
            attention_head_dim=2, norm_num_groups=4,
        ).eval()
        scheduler = DDIMScheduler()
        scheduler.set_timesteps(20)
        original = unet.attn_processors
        latents = torch.randn(1, 4, 8, 8)
        cond = {"encoder_hidden_states": torch.randn(1, 4, 8)}
        neg = {"encoder_hidden_states": torch.zeros(1, 4, 8)}

        def run(index, strength):
            return denoise_step(unet, scheduler, latents, scheduler.timesteps[index],
                                index, cond, neg, self.mask, grids=(8,), strength=strength)

        torch.testing.assert_close(run(11, 0.3), run(11, 0))
        self.assertFalse(torch.allclose(run(14, 0.3), run(14, 0)))
        self.assertEqual(unet.attn_processors, original)
        with self.assertRaises(RuntimeError):
            with transfer_pass(unet, self.mask):
                raise RuntimeError("interrupted pass")
        self.assertEqual(unet.attn_processors, original)

    def test_hir(self):
        gen = Image.new("RGB", (32, 32), (128, 128, 128))
        paste = Image.fromarray(((np.indices((32, 32)).sum(0) % 2) * 255).astype("uint8"))
        mask = Image.new("L", gen.size, 255)
        np.testing.assert_array_equal(hir(gen, paste, mask, alpha_r=0), gen)
        self.assertFalse(np.array_equal(hir(gen, paste, mask), gen))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

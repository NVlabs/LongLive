import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from pipeline.causal_diffusion_inference import CausalDiffusionInferencePipeline
from utils.config import wan_default_config


class _RecordingGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.local_attn_size = 4
        self.model.rope_method = "linear"
        self.model.original_seq_len = None
        self.clean_starts = []

    def forward(self, noisy_image_or_video, timestep, current_start, kv_cache, **kwargs):
        history = kv_cache[0]["v"]
        prior = history[:, current_start - 1].mean() if current_start else 0.0
        if torch.all(timestep == 0):
            self.clean_starts.append(current_start)
            history[:, current_start].fill_(noisy_image_or_video.mean())
        return torch.ones_like(noisy_image_or_video) * (prior + 0.5), None


class FinalCacheTest(unittest.TestCase):
    def test_only_skip_clean_forward_for_completed_last_block(self):
        config = OmegaConf.create({
            "model_kwargs": {"local_attn_size": 4},
            "image_or_video_shape": [1, 3, 1, 2, 2],
            "inference": {"sampling_steps": 1},
        })
        dimensions = {"num_transformer_blocks": 1, "num_heads": 1, "head_dim": 2}
        generator = _RecordingGenerator()
        noise = torch.arange(12, dtype=torch.float32).reshape(1, 3, 1, 2, 2)
        with patch.dict(wan_default_config, {"Wan2.2-TI2V-5B": dimensions}):
            pipe = CausalDiffusionInferencePipeline(
                config, device="cpu", generator=generator,
                text_encoder=lambda text_prompts: {"prompt_embeds": torch.zeros(len(text_prompts), 1)},
                vae=torch.nn.Identity(),
            )
            for scale, branches in [(1.0, 1), (3.0, 2)]:
                with self.subTest(scale=scale):
                    pipe.guidance_scale = scale
                    def generate(count, **kwargs):
                        generator.clean_starts.clear()
                        return pipe.inference(noise[:, :count], [["A"] * count], return_latents=True, **kwargs)

                    prefix = generate(2)
                    self.assertEqual(generator.clean_starts, [0] * branches + [1] * branches)
                    self.assertTrue(torch.equal(prefix, generate(2, skip_final_cache_update=True)))
                    self.assertEqual(generator.clean_starts, [0] * branches)
                    reference = generate(3)
                    self.assertTrue(torch.equal(reference[:, :2], prefix))
                    self.assertTrue(torch.equal(reference, generate(3, skip_final_cache_update=True)))
                    self.assertEqual(generator.clean_starts, [0] * branches + [1] * branches)
                    generate(1, skip_final_cache_update=True)
                    self.assertEqual(generator.clean_starts, [])

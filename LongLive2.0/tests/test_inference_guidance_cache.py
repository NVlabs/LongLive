import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from pipeline.causal_diffusion_inference import CausalDiffusionInferencePipeline
from pipeline import causal_diffusion_inference_sp as sp
from utils.config import wan_default_config


class _Generator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.local_attn_size = 2
        self.model.rope_method = "linear"
        self.model.original_seq_len = None

    def forward(self, noisy_image_or_video, conditional_dict, crossattn_cache, **kwargs):
        entry = crossattn_cache[0]
        if not entry["is_init"]:
            entry["v"].fill_(conditional_dict["prompt_embeds"].item())
            entry["is_init"] = True
        return torch.ones_like(noisy_image_or_video) * entry["v"].flatten()[0], None


def _encode(text_prompts):
    return {"prompt_embeds": torch.tensor([len(prompt) for prompt in text_prompts])}


class GuidanceCacheTest(unittest.TestCase):
    def test_switch_guidance_on_reused_pipeline(self):
        self._check_guidance_switch(CausalDiffusionInferencePipeline, num_heads=1)

    def test_switch_guidance_on_reused_sp_pipeline(self):
        with patch.object(sp, "is_sp_enabled", return_value=True), \
             patch.object(sp, "get_sp_world_size", return_value=4):
            self._check_guidance_switch(sp.CausalDiffusionInferencePipelineSP, num_heads=4)

    def _check_guidance_switch(self, pipeline_cls, num_heads):
        config = OmegaConf.create({
            "model_kwargs": {"local_attn_size": 2},
            "image_or_video_shape": [1, 2, 1, 2, 2],
            "inference": {"sampling_steps": 1},
        })
        dimensions = {"num_transformer_blocks": 1, "num_heads": num_heads, "head_dim": 2}
        noise = torch.zeros(*config.image_or_video_shape)
        with patch.dict(wan_default_config, {"Wan2.2-TI2V-5B": dimensions}):
            pipe = pipeline_cls(
                config, device="cpu", generator=_Generator(), text_encoder=_encode,
                vae=torch.nn.Identity(),
            )
            outputs = []
            for scale in (1.0, 3.0, 3.0, 1.0, 1.0):
                pipe.guidance_scale = scale
                result = pipe.inference(noise, [["A", "BB"]], return_latents=True)
                with self.subTest(scale=scale, request=len(outputs)):
                    self.assertEqual(len(pipe.kv_cache_pos), 1)
                    self.assertEqual(pipe.kv_cache_pos[0]["k"].shape[2], 1)
                    self.assertEqual(len(pipe.crossattn_cache_pos), 1)
                    self.assertEqual(len(pipe.kv_cache_neg), int(scale != 1.0))
                    self.assertEqual(len(pipe.crossattn_cache_neg), int(scale != 1.0))
                    self.assertFalse(torch.equal(result[:, 0], result[:, 1]))
                outputs.append(result)
        self.assertTrue(torch.equal(outputs[0], outputs[3]))
        self.assertTrue(torch.equal(outputs[1], outputs[2]))
        self.assertTrue(torch.equal(outputs[0], outputs[4]))
        self.assertFalse(torch.equal(outputs[0], outputs[2]))


if __name__ == "__main__":
    unittest.main()

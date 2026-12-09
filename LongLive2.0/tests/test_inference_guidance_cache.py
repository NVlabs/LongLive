import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from pipeline.causal_diffusion_inference import CausalDiffusionInferencePipeline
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
        config = OmegaConf.create({
            "model_kwargs": {"local_attn_size": 2},
            "image_or_video_shape": [1, 2, 1, 2, 2],
            "inference": {"sampling_steps": 1},
        })
        dimensions = {"num_transformer_blocks": 1, "num_heads": 1, "head_dim": 2}
        noise = torch.zeros(*config.image_or_video_shape)
        with patch.dict(wan_default_config, {"Wan2.2-TI2V-5B": dimensions}):
            pipe = CausalDiffusionInferencePipeline(
                config, device="cpu", generator=_Generator(), text_encoder=_encode,
                vae=torch.nn.Identity(),
            )
            outputs = []
            for scale in (1.0, 1.0, 3.0, 3.0, 1.0):
                pipe.guidance_scale = scale
                result = pipe.inference(noise, [["A", "BB"]], return_latents=True)
                with self.subTest(scale=scale, request=len(outputs)):
                    self.assertEqual(len(pipe.kv_cache_pos), 1)
                    self.assertEqual(len(pipe.crossattn_cache_pos), 1)
                    self.assertEqual(len(pipe.kv_cache_neg), int(scale != 1.0))
                    self.assertEqual(len(pipe.crossattn_cache_neg), int(scale != 1.0))
                    self.assertFalse(torch.equal(result[:, 0], result[:, 1]))
                outputs.append(result)
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.equal(outputs[2], outputs[3]))
        self.assertTrue(torch.equal(outputs[0], outputs[4]))
        self.assertFalse(torch.equal(outputs[0], outputs[2]))


if __name__ == "__main__":
    unittest.main()

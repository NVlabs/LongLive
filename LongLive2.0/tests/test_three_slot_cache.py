from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from pipeline.causal_diffusion_inference import CausalDiffusionInferencePipeline
from utils.config import wan_default_config
from utils.dataset import DEFAULT_SCENE_CUT_PREFIX
from wan_5b.modules import causal_model


class _Generator(torch.nn.Module):
    """Run one real self-attention layer and the usual deferred layer updates."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.local_attn_size = 32
        self.model.rope_method = "linear"
        self.model.original_seq_len = None
        self.model.layer = causal_model.CausalWanSelfAttention(
            dim=4, num_heads=1, local_attn_size=32, sink_size=8, qk_norm=False,
        )
        for name in ("q", "k", "v", "o"):
            setattr(self.model.layer, name, torch.nn.Identity())

    def forward(self, noisy_image_or_video, conditional_dict, kv_cache, current_start, **kwargs):
        x = noisy_image_or_video.flatten(2) + conditional_dict["prompt_embeds"].item() / 100
        output, update = self.model.layer(
            x, seq_lens=None, grid_sizes=torch.tensor([[8, 1, 1]]),
            freqs=None, block_mask=None, kv_cache=kv_cache[0], current_start=current_start,
        )
        causal_model.CausalWanModel._apply_cache_updates(self.model, kv_cache, [(0, update)])
        return output.reshape_as(noisy_image_or_video), None


def _encode(text_prompts):
    return {"prompt_embeds": torch.tensor([len(text) for text in text_prompts])}


@torch.inference_mode()
def test_evictions_and_shot_switches_on_reused_pipeline():
    config = OmegaConf.create({
        "image_or_video_shape": [1, 128, 1, 2, 2],
        "model_kwargs": {"local_attn_size": 32}, "num_frame_per_block": 8,
        "inference": {"multi_shot_sink": True, "sink_size": 8, "sampling_steps": 2,
                      "three_slot_cache": True},
    })
    dims = {"num_transformer_blocks": 1, "num_heads": 1, "head_dim": 4}
    noise = torch.randn(*config.image_or_video_shape, generator=torch.Generator().manual_seed(37))
    noise = noise.to(torch.bfloat16)
    prompts = ["A" * block for block in range(1, 17)]
    for block in (2, 4, 9, 13):
        prompts[block - 1] = DEFAULT_SCENE_CUT_PREFIX + prompts[block - 1]

    with patch.dict(wan_default_config, {"Wan2.2-TI2V-5B": dims}):
        pipe = CausalDiffusionInferencePipeline(
            config, device="cpu", generator=_Generator(), text_encoder=_encode,
            vae=torch.nn.Identity(),
        )
        def run(scale):
            windows = []

            def attention(q, k, v):
                windows.append((k.clone(), v.clone()))
                return v.mean(dim=1, keepdim=True).expand_as(q)

            pipe.guidance_scale = scale
            with patch.dict(causal_model._CURRENT_GRID_META, {}, clear=True), \
                 patch.object(causal_model, "causal_rope_apply", side_effect=lambda x, *a, **kw: x), \
                 patch.object(causal_model, "attention", side_effect=attention):
                latents = pipe.inference(noise, [prompts], return_latents=True)
            return latents, windows

        pipe.three_slot_cache = False
        expected, reference = run(1.0)
        assert pipe.kv_cache_pos[0]["k"].shape[1] == 32
        pipe.three_slot_cache = True
        for scale in (1.0, 3.0, 1.0):
            actual, windows = run(scale)
            if scale == 3.0:
                assert pipe.kv_cache_pos[0]["k"].shape[1] == 32
                assert pipe.kv_cache_neg[0]["v"].shape[1] == 32
                continue
            assert pipe.kv_cache_pos[0]["k"].shape[1] == 24
            assert torch.equal(actual, expected)
            assert len(windows) == len(reference) == 16 * 3
            for (k, v), (expected_k, expected_v) in zip(windows, reference):
                assert torch.equal(k, expected_k)
                assert torch.equal(v, expected_v)

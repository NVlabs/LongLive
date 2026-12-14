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
        assert kwargs.get("cache_write_only", False) == kv_cache[0].get("clean_write", False)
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


@torch.inference_mode()
def test_final_layer_clean_write_matches_full_pass(monkeypatch):
    """Compare every cache page after each write and consume it on the next read."""
    from copy import deepcopy
    from unittest.mock import Mock

    # A small real two-layer model; use portable attention and RoPE on CPU.
    def attention(q, k, v, **kwargs):
        weights = (q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2))
        return (weights.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2)

    monkeypatch.setattr(causal_model, "attention", attention)
    monkeypatch.setattr(causal_model, "flash_attention", attention)
    monkeypatch.setattr(causal_model, "_TRITON_ADALN_ENABLED", False)
    monkeypatch.setattr(causal_model, "_TRITON_ROPE_ENABLED", False)
    monkeypatch.setattr(causal_model, "_FREQS_I_CACHE_ENABLED", False)
    monkeypatch.setattr(causal_model, "_CURRENT_GRID_META", {})
    generator = torch.Generator().manual_seed(73)
    model = causal_model.CausalWanModel(
        dim=12, ffn_dim=24, freq_dim=8, num_heads=1, num_layers=2,
        text_dim=4, text_len=3, in_dim=2, out_dim=2, local_attn_size=32,
        num_frame_per_block=8, sink_size=8,
    ).eval()
    # The default output head starts at zero, which would mask a bad cache read.
    model.head.head.weight.normal_(generator=generator)
    for block in model.blocks:
        block.self_attn.max_attention_size = 32
        block.self_attn.global_sink_size = 8
    reference = [
        dict(k=torch.zeros(1, 24, 1, 12), v=torch.zeros(1, 24, 1, 12),
             global_end_index=torch.tensor(0), local_end_index=torch.tensor(0),
             pinned_start=torch.tensor(-1), pinned_len=torch.tensor(0))
        for _ in model.blocks
    ]
    candidate = deepcopy(reference)
    head = Mock(wraps=model.head.forward)
    final_q = Mock(wraps=model.blocks[-1].self_attn.q.forward)
    monkeypatch.setattr(model.head, "forward", head)
    monkeypatch.setattr(model.blocks[-1].self_attn.q, "forward", final_q)
    context = torch.randn(1, 3, 4, generator=generator)

    for chunk in range(12):
        for clean in (False, True):
            latent = torch.randn(1, 2, 8, 2, 2, generator=generator)
            kwargs = dict(t=torch.full((1, 8), 0 if clean else 937),
                          context=context, seq_len=8, current_start=8 * chunk,
                          crossattn_cache=[None, None])
            for pages in (reference, candidate):
                for page in pages:
                    page.update(clean_write=clean, scene_cut=(chunk == 4))
            expected = model(latent, kv_cache=reference, **kwargs)
            head.reset_mock()
            final_q.reset_mock()
            actual = model(latent, kv_cache=candidate, cache_write_only=clean, **kwargs)
            if clean:
                assert actual is None
                head.assert_not_called()
                final_q.assert_not_called()
            else:
                assert torch.equal(actual, expected)
            for ref, got in zip(reference, candidate):
                for key in ("k", "v", "global_end_index", "local_end_index",
                            "pinned_start", "pinned_len"):
                    assert torch.equal(ref[key], got[key]), (chunk, clean, key)
                if clean and chunk == 4:
                    for page in (ref, got):
                        page["pinned_start"].fill_(24)
                        page["pinned_len"].fill_(8)

"""Numerical checks of the cached listener against the plain full-sequence forward pass (needs GPU + weights)."""

import pytest
import torch
from PIL import Image

from sivlm.vlm import PROMPTS, VLM

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def vlm_and_images():
    torch.manual_seed(0)
    vlm = VLM("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", lora_r=8)
    vlm.model.eval()
    imgs = [Image.effect_noise((96, 96), 60 + 20 * i).convert("RGB") for i in range(4)]
    return vlm, vlm.prep(imgs, PROMPTS["short"])


def test_batched_sampling_shapes(vlm_and_images):
    vlm, pre = vlm_and_images
    caps = vlm.sample_batched(pre, 3, max_new_tokens=12)
    assert len(caps) == 12 and all(1 <= len(c) <= 12 for c in caps)


def test_cached_scoring_matches_full_forward(vlm_and_images):
    vlm, pre = vlm_and_images
    caps = vlm.sample_batched(pre, 2, max_new_tokens=12)
    n, b = len(caps), len(pre)
    with vlm.base_ctx():
        lps = vlm.token_logprobs(
            pre, [j for _ in range(n) for j in range(b)], [c for c in caps for _ in range(b)], bs=16
        )
        slow = torch.stack([x.sum() for x in lps]).view(n, b).float().cpu()
        fast, kept = vlm.score_cached(pre, caps, keep_tokens=[(i, i // 2) for i in range(n)])
    assert (fast - slow).abs().max() < 0.5  # bf16 noise only
    assert len(kept) == n


def test_two_stage_scores_only_candidates(vlm_and_images):
    vlm, pre = vlm_and_images
    caps = vlm.sample_batched(pre, 2, max_new_tokens=12)
    cands = [[i // 2, (i // 2 + 1) % len(pre)] for i in range(len(caps))]
    L, _ = vlm.score_cached(pre, caps, cands=cands)
    scored = torch.isfinite(L)
    assert scored.sum() == 2 * len(caps)
    assert all(scored[i, j] for i, cs in enumerate(cands) for j in cs)

"""
Research Problem D — multimodal content understanding.

A real production encoder would run a vision-language model (CLIP/SigLIP)
over sampled frames, a speech model (Whisper) over the audio track, and a
text model over the caption/hashtags, then fuse the three into one vector.
I don't have raw video bytes to run those models on here, so this module
is split into two honest halves:

  1. `extract_modalities(video)` — a feature extractor that stands in for
     the frozen upstream models. It's clearly marked as a stand-in: swap
     its three methods for real CLIP / Whisper / text-embedding calls and
     nothing downstream changes, because...
  2. `GatedMultimodalFusion` — is a *real*, trained `nn.Module`. It takes
     the three modality vectors and learns how to weight/combine them with
     a gating mechanism (Arevalo et al., 2017), not a fixed average. This
     is the part that matters for this research problem, and it's fully
     independent of where the modality vectors came from.

Training signal: near-duplicate videos (`video.near_duplicate_group`) must
end up close together in fused-embedding space, and videos from different
categories must end up far apart. That's a direct, checkable proxy for "do
you actually understand what's in this video" — it's also exactly the
signal Research Problem C (repetition detection) needs, so D and C are
trained together here on purpose.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit.data.schema import EMBED_DIM, Video

VISUAL_DIM = 24
AUDIO_DIM = 16
TEXT_DIM = 12


def extract_modalities(video: Video, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    """Stand-in for CLIP(frames) / Whisper(audio) / text-embedding(caption).

    Each modality is generated as the video's true content embedding
    projected into a modality-specific subspace plus modality-specific
    noise, so modalities partially agree (as real modalities do: the audio
    of a cooking video correlates with its visuals) but aren't identical —
    the fusion network has to do real work.
    """
    base = video.content_embedding
    visual = np.tile(base, VISUAL_DIM // EMBED_DIM + 1)[:VISUAL_DIM] + rng.normal(scale=0.25, size=VISUAL_DIM)
    audio = np.tile(base, AUDIO_DIM // EMBED_DIM + 1)[:AUDIO_DIM] + rng.normal(scale=0.4, size=AUDIO_DIM)
    text = np.tile(base, TEXT_DIM // EMBED_DIM + 1)[:TEXT_DIM] + rng.normal(scale=0.5, size=TEXT_DIM)
    return {
        "visual": torch.tensor(visual, dtype=torch.float32),
        "audio": torch.tensor(audio, dtype=torch.float32),
        "text": torch.tensor(text, dtype=torch.float32),
    }


class GatedMultimodalFusion(nn.Module):
    """Learns *how much to trust* each modality per-video, then fuses.

    Reference: Arevalo et al., "Gated Multimodal Units for Information
    Fusion" (ICLR Workshop 2017). Each modality is projected into the
    shared embedding space; a small gate network looks at all three
    projections and outputs a softmax weight per modality; the output is
    the gate-weighted sum. This beats naive concatenation when modalities
    are noisy or sometimes missing (e.g. a silent video has no useful
    audio signal, and the gate should learn to down-weight it).
    """

    def __init__(self, out_dim: int = EMBED_DIM):
        super().__init__()
        self.proj_visual = nn.Linear(VISUAL_DIM, out_dim)
        self.proj_audio = nn.Linear(AUDIO_DIM, out_dim)
        self.proj_text = nn.Linear(TEXT_DIM, out_dim)
        self.gate = nn.Sequential(
            nn.Linear(out_dim * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, visual: torch.Tensor, audio: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        v = torch.tanh(self.proj_visual(visual))
        a = torch.tanh(self.proj_audio(audio))
        t = torch.tanh(self.proj_text(text))
        gate_logits = self.gate(torch.cat([v, a, t], dim=-1))
        weights = F.softmax(gate_logits, dim=-1)  # (batch, 3)
        fused = weights[..., 0:1] * v + weights[..., 1:2] * a + weights[..., 2:3] * t
        return self.out_norm(fused), weights


def contrastive_duplicate_loss(
    fused: torch.Tensor, group_ids: torch.Tensor, categories: torch.Tensor, temperature: float = 0.2
) -> torch.Tensor:
    """InfoNCE-style loss: same near-duplicate group -> pull together,
    different category -> push apart. Same category / different group is
    left unconstrained (related but not identical content is fine).
    """
    fused = F.normalize(fused, dim=-1)
    sim = fused @ fused.T / temperature
    n = fused.size(0)
    same_group = group_ids.unsqueeze(0) == group_ids.unsqueeze(1)
    same_cat = categories.unsqueeze(0) == categories.unsqueeze(1)
    diff_cat = ~same_cat
    mask_self = torch.eye(n, dtype=torch.bool, device=fused.device)

    exp_sim = torch.exp(sim)
    exp_sim = exp_sim.masked_fill(mask_self, 0.0)

    pos_mask = same_group & ~mask_self
    denom_mask = (~mask_self)  # all others are the softmax denominator

    pos = (exp_sim * pos_mask).sum(dim=1)
    denom = (exp_sim * denom_mask).sum(dim=1) + 1e-9
    has_pos = pos_mask.any(dim=1)
    loss_pos = -torch.log((pos + 1e-9) / denom)[has_pos].mean() if has_pos.any() else torch.tensor(0.0)

    # Cross-category repulsion: push similarity of different-category pairs toward 0,
    # so the embedding space stays organized by topic (needed for intent/cold-start
    # clustering downstream, not just duplicate detection).
    diff_cat_sim = sim.masked_fill(~diff_cat, 0.0) * temperature  # back to raw cosine scale
    loss_repel = diff_cat_sim.clamp(min=0).pow(2).sum() / (diff_cat.sum() + 1e-9)

    return loss_pos + 0.1 * loss_repel

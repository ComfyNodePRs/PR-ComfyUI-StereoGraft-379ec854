"""
Stereo view composition, ported verbatim from upstream
``stereograft/core/video_io.py`` (MIT):

  * ``side_by_side``: [left | right] along the width.
  * ``anaglyph``: red-cyan; R from the left view, G and B from the right view.

Works on comfy IMAGE tensors ``(..., H, W, 3)`` (float [0,1], usually
``(F,H,W,3)``). No ComfyUI source is modified.
"""
from __future__ import annotations

import torch

__all__ = ["side_by_side", "anaglyph"]


def side_by_side(left, right):
    """[left | right] along the width (cross-eyed viewing: swap the arguments)."""
    l = torch.as_tensor(left)
    r = torch.as_tensor(right)
    if l.shape != r.shape:
        raise ValueError(f"left/right shapes differ: {tuple(l.shape)} vs {tuple(r.shape)}")
    # upstream: np.concatenate([left, right], axis=2) on (F,H,W,3); W is dim -2
    return torch.cat([l, r], dim=-2)


def anaglyph(left, right):
    """Red-cyan anaglyph: red channel from the left view, green and blue from the right."""
    l = torch.as_tensor(left)
    r = torch.as_tensor(right)
    if l.shape != r.shape:
        raise ValueError(f"left/right shapes differ: {tuple(l.shape)} vs {tuple(r.shape)}")
    # upstream: np.stack([left[...,0], right[...,1], right[...,2]], axis=-1)
    out = torch.empty_like(l)
    out[..., 0] = l[..., 0]
    out[..., 1] = r[..., 1]
    out[..., 2] = r[..., 2]
    return out

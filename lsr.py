"""Low-frequency structural refinement of projected self-attention heads."""

import math

import torch
import torch.nn.functional as F


def lowpass(delta, factor=2):
    """Bilinear downsampling and upsampling of [batch, heads, tokens, width]."""
    batch, heads, tokens, width = delta.shape
    side = math.isqrt(tokens)
    if side * side != tokens or not 1 <= factor <= side:
        raise ValueError("Expected a square token grid and a valid reduction factor")
    grid = delta.transpose(2, 3).reshape(batch, heads * width, side, side)
    small = F.interpolate(grid, size=side // factor, mode="bilinear", align_corners=False)
    smooth = F.interpolate(small, size=side, mode="bilinear", align_corners=False)
    return smooth.reshape(batch, heads, width, tokens).transpose(2, 3)


def refine_attention(q, k, v, mask, factor=2):
    """Edit one conditional sample. The mask is [1, 1, H, W] in [0, 1]."""
    if q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Expected matching Q, K, V of shape [1, heads, tokens, width]")
    side = math.isqrt(q.shape[2])
    if side * side != q.shape[2] or mask.ndim != 4 or mask.shape[:2] != (1, 1):
        raise ValueError("Expected square tokens and a [1, 1, H, W] mask")
    mask = mask.to(device=q.device, dtype=torch.float32)
    fg = F.interpolate(mask, size=side, mode="nearest").flatten() > 0.5
    base = F.scaled_dot_product_attention(q, k, v)
    if not fg.any() or (~fg).sum() < 8:
        return base

    # Restrict foreground queries to background keys and values.
    transfer = F.scaled_dot_product_attention(q[:, :, fg], k[:, :, ~fg], v[:, :, ~fg])
    delta = torch.zeros_like(base)
    delta[:, :, fg] = transfer - base[:, :, fg]
    # Reapply the mask so smoothing cannot edit background tokens.
    return base + lowpass(delta, factor) * fg.view(1, 1, -1, 1)

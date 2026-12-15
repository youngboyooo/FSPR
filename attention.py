"""Temporary LSR processors for standard Diffusers SD decoder self-attention."""

from contextlib import contextmanager
from math import isqrt

from lsr import refine_attention


class LSRProcessor:
    def __init__(self, original, mask, grids, factor):
        self.original = original
        self.mask = mask
        self.grids = grids
        self.factor = factor

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, **kwargs):
        n = hidden_states.shape[1]
        if (encoder_hidden_states is not None or attention_mask is not None
                or hidden_states.ndim != 3 or isqrt(n) not in self.grids or isqrt(n)**2 != n):
            return self.original(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                                 attention_mask=attention_mask, temb=temb, **kwargs)

        residual = hidden_states
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        def project(layer):
            x = layer(hidden_states)
            return x.reshape(x.shape[0], n, attn.heads, -1).transpose(1, 2)

        q, k, v = map(project, (attn.to_q, attn.to_k, attn.to_v))
        heads = refine_attention(q, k, v, self.mask, self.factor)
        out = heads.transpose(1, 2).reshape(1, n, -1)
        out = attn.to_out[1](attn.to_out[0](out))
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


@contextmanager
def transfer_pass(unet, mask, grids=(16, 32), factor=2):
    """Enable LSR for one conditional forward pass, restoring processors on exit."""
    saved = []
    try:
        for name, layer in unet.named_modules():
            if name.startswith("up_blocks.") and name.endswith(".attn1"):
                saved.append((layer, layer.processor))
                layer.set_processor(LSRProcessor(layer.processor, mask, grids, factor))
        if not saved:
            raise ValueError("No decoder self-attention layers found")
        yield
    finally:
        for layer, original in saved:
            layer.set_processor(original)

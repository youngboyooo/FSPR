"""FSPR guidance for one image, with separate conditional and unconditional inputs."""

import math

import torch

from attention import transfer_pass


def gate(index, strength=0.3, start=12, span=5):
    """Use the zero-based loop index, not the scheduler's noise timestep."""
    if span <= 0:
        raise ValueError("span must be positive")
    if not start <= index <= start + span:
        return 0.0
    position = (index - start) / span
    return strength * max(0.05, math.sin(math.pi * position))


@torch.no_grad()
def denoise_step(unet, scheduler, latents, timestep, index, conditional, unconditional,
                 mask, *, cfg=5.0, strength=0.3, start=12, span=5, grids=(16, 32),
                 factor=2, **step_kwargs):
    """Run one scheduler update. Both conditioning dictionaries contain U-Net kwargs."""
    if latents.shape[0] != 1:
        raise ValueError("Expected a single composite latent")
    model_input = scheduler.scale_model_input(latents, timestep)
    negative = unet(model_input, timestep, **unconditional).sample
    base = unet(model_input, timestep, **conditional).sample
    weight = gate(index, strength, start, span)
    if weight:
        with transfer_pass(unet, mask, grids, factor):
            edited = unet(model_input, timestep, **conditional).sample
        base = base + weight * (edited - base)
    prediction = negative + cfg * (base - negative)
    return scheduler.step(prediction, timestep, latents, **step_kwargs).prev_sample

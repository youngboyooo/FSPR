# FSPR

**Frequency-Specific Progressive Refinement for Training-Free Cross-Domain Image Composition**

FSPR refines cross-domain image composites in two stages. During denoising,
low-frequency structural refinement (LSR) transfers background appearance to
foreground tokens. After decoding, high-frequency image restoration (HIR)
adds detail from the original foreground.

| File | Role |
| --- | --- |
| [lsr.py](lsr.py) | Background-only attention and masked bilinear filtering |
| [attention.py](attention.py) | Temporary Diffusers decoder self-attention processors |
| [sampling.py](sampling.py) | Temporal gate, conditional prediction fusion and classifier-free guidance |
| [hir.py](hir.py) | Pixel-space detail restoration and command-line interface |
| [test_fspr.py](test_fspr.py) | CPU tests with synthetic inputs and a small random U-Net |

## Run the tests

From the repository root, run the following commands. No pretrained weights
or datasets are needed for these tests.

```bash
python -m pip install -r requirements.txt
python test_fspr.py -v
```

## Integrate LSR into a denoising loop

This release provides the refinement modules. Supply the pretrained model,
inversion, latent composition, conditioning and decoding from your own
pipeline. The example assumes one square image, standard Diffusers SD
attention processors, and a scheduler already configured for 20 steps.

```python
from sampling import denoise_step

# latents is the composed latent at the start of the refinement window.
# mask is a [1, 1, H, W] float tensor with 1 on the placed foreground.
conditional = {"encoder_hidden_states": prompt_embeds}
unconditional = {"encoder_hidden_states": negative_prompt_embeds}
for i, t in enumerate(scheduler.timesteps[12:], start=12):
    latents = denoise_step(
        unet, scheduler, latents, t, i, conditional, unconditional, mask,
        cfg=5.0, strength=0.3, grids=(16, 32), factor=2,
    )
```

For a multistep solver, preserve the scheduler history from the earlier
steps. Each conditioning dictionary describes one sample. The implementation
runs the unconditional and conditional evaluations separately and adds one
edited conditional pass at zero-based indices 12 through 17. Setting
`strength=0` disables LSR. The context manager temporarily changes the U-Net
processors, so avoid concurrent calls on the same U-Net.

For SDXL, use `grids=(32, 64)` and supply the model-specific
`added_cond_kwargs` in both dictionaries. Configure the scheduler and
guidance scale for your backbone.

## Run HIR

Install NumPy and Pillow, then run the script with three aligned images of the same size.

```bash
python -m pip install numpy Pillow
python hir.py generated.png paste.png mask.png restored.png
```

- `generated.png` is the decoded composite before restoration.
- `paste.png` is the original foreground pasted onto the background at its target position.
- `mask.png` is a grayscale mask with a white foreground and a black background.
- `restored.png` is the output RGB image.

The defaults for 512 × 512 images are a Gaussian radius of 2 pixels for detail
extraction, a mask feathering radius of 1.5 pixels, and a restoration strength
of 0.6. Use `--alpha 0` to reproduce the unmodified generated image.

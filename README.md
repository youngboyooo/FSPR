# FSPR

**Frequency-Specific Progressive Refinement for Training-Free Cross-Domain Image Composition**

This initial release contains the high-frequency image restoration (HIR) module.
HIR restores fine foreground detail after image generation. It extracts a
high-frequency residual from the direct-paste image and adds it to the
generated composite through a softened foreground mask.

The diffusion sampling pipeline and low-frequency structural refinement (LSR)
module are not included in this release.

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

"""High-frequency image restoration (HIR) for FSPR."""

import argparse

import numpy as np
from PIL import Image, ImageFilter


def hir(gen, paste, mask, sigma=2.0, alpha_r=0.6, feather=1.5):
    """Restore detail in an aligned composite. Inputs and output are PIL images."""
    if gen.size != paste.size or gen.size != mask.size:
        raise ValueError("The composite, direct paste and mask must have the same size.")

    generated = np.asarray(gen.convert("RGB"), dtype=np.float32)
    source = paste.convert("RGB")
    smooth = source.filter(ImageFilter.GaussianBlur(sigma))
    residual = np.asarray(source, dtype=np.float32) - np.asarray(smooth, dtype=np.float32)

    soft_mask = mask.convert("L").filter(ImageFilter.GaussianBlur(feather))
    weights = np.asarray(soft_mask, dtype=np.float32)[..., None] / 255.0
    result = generated + alpha_r * weights * residual
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated", help="Decoded composite")
    parser.add_argument("paste", help="Aligned direct-paste image")
    parser.add_argument("mask", help="Foreground mask (white foreground)")
    parser.add_argument("output", help="Output image path")
    parser.add_argument("--alpha", type=float, default=0.6, help="Restoration strength")
    args = parser.parse_args()

    with Image.open(args.generated) as gen, Image.open(args.paste) as paste, Image.open(
        args.mask
    ) as mask:
        hir(gen, paste, mask, alpha_r=args.alpha).save(args.output)


if __name__ == "__main__":
    main()

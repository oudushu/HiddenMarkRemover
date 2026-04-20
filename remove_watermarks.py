# MIT License
#
# Copyright (c) 2024 HiddenMarkRemover Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Usage: python remove_watermarks.py <image> [options]

"""Hidden Watermark Remover - Applies a multi-stage pipeline to neutralise
hidden watermarks in images: grayscale conversion, brightness randomisation,
micro-mosaic tiling, and blind watermark re-encoding with a decoy payload.
"""

import argparse
import os
import sys
import uuid

from typing import Optional

import numpy as np
from PIL import Image, ImageFilter


# ---------------------------------------------------------------------------
# Stage 1 – Grayscale conversion
# ---------------------------------------------------------------------------

def apply_grayscale(img: Image.Image) -> Image.Image:
    """Convert *img* to luminance-only while preserving any alpha channel.

    RGB  → RGB with equal R/G/B (grayscale-equivalent) so the output mode
           remains RGB (e.g. for JPEG compatibility).
    RGBA → RGBA with equal R/G/B luminance values; alpha channel preserved.
    Other modes are returned unchanged.
    """
    if img.mode == "RGBA":
        r, g, b, a = img.split()
        luminance = Image.merge("RGB", (r, g, b)).convert("L")
        gray_rgb = luminance.convert("RGB")
        gray_r, gray_g, gray_b = gray_rgb.split()
        return Image.merge("RGBA", (gray_r, gray_g, gray_b, a))
    elif img.mode == "RGB":
        luminance = img.convert("L")
        return luminance.convert("RGB")
    else:
        return img


# ---------------------------------------------------------------------------
# Stage 2 – Brightness randomisation
# ---------------------------------------------------------------------------

def apply_brightness_jitter(img: Image.Image, delta: int = 15) -> Image.Image:
    """Apply per-pixel uniform noise in [-delta, +delta] clamped to [0, 255].

    Works on RGB and RGBA images (noise is applied only to RGB channels;
    alpha is preserved for RGBA).
    """
    arr = np.array(img, dtype=np.int16)
    if img.mode == "RGBA":
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3:4]
        noise = np.random.randint(-delta, delta + 1, size=rgb.shape, dtype=np.int16)
        rgb_jittered = np.clip(rgb + noise, 0, 255).astype(np.uint8)
        result = np.concatenate([rgb_jittered, alpha.astype(np.uint8)], axis=2)
        return Image.fromarray(result, mode="RGBA")
    else:
        noise = np.random.randint(-delta, delta + 1, size=arr.shape, dtype=np.int16)
        jittered = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(jittered, mode=img.mode)


# ---------------------------------------------------------------------------
# Stage 3 – Micro-mosaic
# ---------------------------------------------------------------------------

def apply_micro_mosaic(img: Image.Image, tile: int = 8) -> Image.Image:
    """Divide *img* into non-overlapping *tile* × *tile* blocks, apply a mild
    Gaussian blur to each, and re-composite into a full-size output image.

    Edge tiles (when dimensions are not multiples of *tile*) are handled
    correctly and produce an output with identical dimensions to the input.
    """
    output = img.copy()
    width, height = img.size
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            right = min(left + tile, width)
            bottom = min(top + tile, height)
            box = (left, top, right, bottom)
            region = img.crop(box)
            blurred = region.filter(ImageFilter.GaussianBlur(radius=1))
            output.paste(blurred, box)
    return output


# ---------------------------------------------------------------------------
# Stage 4 – Blind watermark re-encode
# ---------------------------------------------------------------------------

def apply_blind_rewrite(img: Image.Image, decoy: str) -> Image.Image:
    """Embed *decoy* text into *img* using the blind-watermark library.

    If the library is unavailable a warning is emitted to stderr and the
    original image is returned unchanged (pipeline continues).
    """
    try:
        from blind_watermark import WaterMark  # type: ignore
    except ImportError:
        print(
            "blind-watermark package not found; skipping re-encode stage",
            file=sys.stderr,
        )
        return img

    import tempfile

    # blind-watermark operates on file paths, so use temp files.
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_in:
        tmp_in_path = tmp_in.name
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_out:
        tmp_out_path = tmp_out.name

    try:
        # Save the current image (convert RGBA→RGB if needed; preserve copy).
        has_alpha = img.mode == "RGBA"
        if has_alpha:
            alpha = img.split()[3]
            img_for_wm = img.convert("RGB")
        else:
            img_for_wm = img.convert("RGB") if img.mode != "RGB" else img
            alpha = None

        img_for_wm.save(tmp_in_path, format="PNG")

        bwm = WaterMark(password_img=1, password_wm=1)
        bwm.read_img(tmp_in_path)
        bwm.read_wm(decoy, mode="str")
        bwm.embed(tmp_out_path)

        result_rgb = Image.open(tmp_out_path).convert("RGB")

        if has_alpha and alpha is not None:
            r, g, b = result_rgb.split()
            result = Image.merge("RGBA", (r, g, b, alpha))
        else:
            result = result_rgb
    finally:
        for p in (tmp_in_path, tmp_out_path):
            try:
                os.unlink(p)
            except OSError:
                pass

    return result


def _extract_blind_watermark(image_path: str, wm_length: int) -> str:
    """Extract a previously embedded blind watermark from *image_path*."""
    from blind_watermark import WaterMark  # type: ignore

    bwm = WaterMark(password_img=1, password_wm=1)
    wm_text = bwm.extract(image_path, wm_shape=wm_length, mode="str")
    return wm_text


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------

def remove_watermarks(
    image_path: str,
    output_path: str,
    *,
    grayscale: bool = True,
    brightness_jitter: bool = True,
    brightness_delta: int = 15,
    mosaic: bool = True,
    mosaic_tile: int = 8,
    blind_rewrite: bool = True,
    decoy_text: Optional[str] = None,
    verify_decoy: bool = False,
) -> None:
    """Run the full removal pipeline on *image_path* and write to *output_path*.

    Stages run in order: grayscale → brightness jitter → micro-mosaic →
    blind rewrite.  Any stage can be disabled individually via the *_*
    keyword flags.
    """
    img = Image.open(image_path)

    # Resolve output path default (<stem>_cleaned.<ext> beside input).
    if not output_path:
        base, ext = os.path.splitext(image_path)
        output_path = f"{base}_cleaned{ext}"

    stages_applied = []

    if grayscale:
        img = apply_grayscale(img)
        stages_applied.append("grayscale")

    if brightness_jitter:
        img = apply_brightness_jitter(img, delta=brightness_delta)
        stages_applied.append("brightness-jitter")

    if mosaic:
        img = apply_micro_mosaic(img, tile=mosaic_tile)
        stages_applied.append("micro-mosaic")

    if blind_rewrite:
        if decoy_text is None:
            decoy_text = str(uuid.uuid4())
            print(f"Generated decoy payload: {decoy_text}")
        img = apply_blind_rewrite(img, decoy=decoy_text)
        stages_applied.append("blind-rewrite")

    # Save output, preserving PNG for images with alpha.
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    save_kwargs: dict = {}
    if output_path.lower().endswith((".jpg", ".jpeg")) and img.mode == "RGBA":
        img = img.convert("RGB")
    img.save(output_path, **save_kwargs)

    # Optional verification.
    if verify_decoy and blind_rewrite and decoy_text:
        try:
            extracted = _extract_blind_watermark(output_path, len(decoy_text))
            if extracted == decoy_text:
                print("Decoy watermark verified")
            else:
                print(
                    f"Decoy watermark verification failed (extracted: {extracted!r})",
                    file=sys.stderr,
                )
        except Exception:
            print(
                "blind-watermark package not found; skipping re-encode stage",
                file=sys.stderr,
            )

    stages_str = ", ".join(stages_applied) if stages_applied else "none"
    print(f"Input:   {image_path}")
    print(f"Output:  {output_path}")
    print(f"Stages:  {stages_str}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Remove hidden watermarks from an image using a multi-stage pipeline."
        )
    )
    parser.add_argument("image", help="Path to the input image file.")
    parser.add_argument(
        "--output",
        default="",
        metavar="PATH",
        help=(
            "Output file path. Defaults to <input_stem>_cleaned.<ext> "
            "in the same directory as the input."
        ),
    )

    # Stage toggles
    gs = parser.add_mutually_exclusive_group()
    gs.add_argument(
        "--grayscale",
        dest="grayscale",
        action="store_true",
        default=True,
        help="Enable grayscale conversion stage (default: on).",
    )
    gs.add_argument(
        "--no-grayscale",
        dest="grayscale",
        action="store_false",
        help="Disable grayscale conversion stage.",
    )

    parser.add_argument(
        "--brightness-delta",
        type=int,
        default=15,
        metavar="N",
        help="Max brightness perturbation per pixel (default: 15).",
    )
    bj = parser.add_mutually_exclusive_group()
    bj.add_argument(
        "--no-brightness-jitter",
        dest="brightness_jitter",
        action="store_false",
        default=False,
        help="Disable brightness randomisation stage.",
    )
    bj.add_argument(
        "--brightness-jitter",
        dest="brightness_jitter",
        action="store_true",
        default=True,
        help="Enable brightness randomisation stage (default: on).",
    )
    # Correct the default after mutual exclusion wiring
    parser.set_defaults(brightness_jitter=True)

    parser.add_argument(
        "--mosaic-tile",
        type=int,
        default=8,
        metavar="N",
        help="Tile size in pixels for the micro-mosaic stage (default: 8).",
    )
    mm = parser.add_mutually_exclusive_group()
    mm.add_argument(
        "--no-mosaic",
        dest="mosaic",
        action="store_false",
        help="Disable micro-mosaic stage.",
    )
    mm.add_argument(
        "--mosaic",
        dest="mosaic",
        action="store_true",
        help="Enable micro-mosaic stage (default: on).",
    )
    parser.set_defaults(mosaic=True)

    parser.add_argument(
        "--decoy-text",
        default=None,
        metavar="TEXT",
        help="Decoy payload to embed via blind watermark. Defaults to a random UUID.",
    )
    bwr = parser.add_mutually_exclusive_group()
    bwr.add_argument(
        "--no-blind-rewrite",
        dest="blind_rewrite",
        action="store_false",
        help="Disable blind watermark re-encode stage.",
    )
    bwr.add_argument(
        "--blind-rewrite",
        dest="blind_rewrite",
        action="store_true",
        help="Enable blind watermark re-encode stage (default: on).",
    )
    parser.set_defaults(blind_rewrite=True)

    parser.add_argument(
        "--verify-decoy",
        action="store_true",
        default=False,
        help="After embedding, attempt to extract and verify the decoy payload.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    remove_watermarks(
        image_path=args.image,
        output_path=args.output,
        grayscale=args.grayscale,
        brightness_jitter=args.brightness_jitter,
        brightness_delta=args.brightness_delta,
        mosaic=args.mosaic,
        mosaic_tile=args.mosaic_tile,
        blind_rewrite=args.blind_rewrite,
        decoy_text=args.decoy_text,
        verify_decoy=args.verify_decoy,
    )


if __name__ == "__main__":
    main()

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

# Usage: python reveal_watermarks.py <image> [--output <dir>]

"""Hidden Watermark Revealer - Detects and visualizes hidden watermarks in images
using multiple techniques: LSB steganography, frequency domain analysis,
Error Level Analysis (ELA), metadata extraction, and color channel analysis.
"""

import argparse
import io
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ExifTags
from scipy.fft import dctn


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _get_monospace_font(size=14):
    """Return a monospace TrueType font at *size* pt, or the PIL default."""
    candidates = [
        # macOS
        "/Library/Fonts/Courier New.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Monaco.ttf",
        # Linux
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
        # Windows
        "C:/Windows/Fonts/cour.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    # Fallback – try newer Pillow API first, then old
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _is_jpeg(img, image_path):
    fmt = (getattr(img, 'format', '') or '').upper()
    if fmt in ('JPEG', 'JPG'):
        return True
    if image_path:
        return os.path.splitext(image_path)[1].lower() in ('.jpg', '.jpeg')
    return False


def _is_png(img, image_path):
    fmt = (getattr(img, 'format', '') or '').upper()
    if fmt == 'PNG':
        return True
    if image_path:
        return os.path.splitext(image_path)[1].lower() == '.png'
    return False


# ---------------------------------------------------------------------------
# Module 2 – LSB steganography detection
# ---------------------------------------------------------------------------

def analyze_lsb(img, output_dir, image_path=None):
    """Extract and visualize LSB bit-planes for each channel."""
    written = []

    if _is_jpeg(img, image_path):
        print("Warning: LSB analysis on JPEG may be unreliable due to lossy compression")

    # Ensure we work with RGB or RGBA
    if img.mode == 'RGBA':
        work = img
        channel_names = ['R', 'G', 'B', 'A']
    else:
        work = img.convert('RGB')
        channel_names = ['R', 'G', 'B']

    arr = np.array(work)
    channels = [arr[:, :, i] for i in range(len(channel_names))]

    # Bit-planes 0–3 for each channel
    for ch_name, ch_data in zip(channel_names, channels):
        for bit in range(4):
            plane = ((ch_data >> bit) & 1) * 255
            out_path = os.path.join(output_dir, f'lsb_{ch_name}_bit{bit}.png')
            Image.fromarray(plane.astype(np.uint8)).save(out_path)
            written.append(out_path)

    # Bit-0 distribution histogram per channel
    fig, axes = plt.subplots(1, len(channel_names), figsize=(4 * len(channel_names), 4))
    if len(channel_names) == 1:
        axes = [axes]
    for ax, ch_name, ch_data in zip(axes, channel_names, channels):
        bit0 = (ch_data >> 0) & 1
        zeros = int(np.sum(bit0 == 0))
        ones = int(np.sum(bit0 == 1))
        ax.bar([0, 1], [zeros, ones], color=['steelblue', 'tomato'])
        ax.set_title(f'Channel {ch_name} bit0')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['0', '1'])
        ax.set_ylabel('Pixel Count')
    plt.tight_layout()
    dist_path = os.path.join(output_dir, 'lsb_distribution.png')
    plt.savefig(dist_path, dpi=100)
    plt.close()
    written.append(dist_path)

    return written


# ---------------------------------------------------------------------------
# Module 3 – Frequency domain analysis
# ---------------------------------------------------------------------------

def analyze_frequency(img, output_dir):
    """DFT magnitude/phase, DCT heatmap, and optional DWT sub-bands."""
    written = []

    gray = np.array(img.convert('L'), dtype=np.float64)

    # --- DFT ---
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    # Log magnitude spectrum
    magnitude = np.log1p(np.abs(fshift))
    mag_norm = _norm_to_uint8(magnitude)
    mag_path = os.path.join(output_dir, 'freq_dft_magnitude.png')
    Image.fromarray(mag_norm).save(mag_path)
    written.append(mag_path)

    # Phase spectrum
    phase = np.angle(fshift)
    phase_norm = _norm_to_uint8(phase)
    phase_path = os.path.join(output_dir, 'freq_dft_phase.png')
    Image.fromarray(phase_norm).save(phase_path)
    written.append(phase_path)

    # --- DCT ---
    dct_coeff = dctn(gray, norm='ortho')
    dct_log = np.log1p(np.abs(dct_coeff))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(dct_log, cmap='hot', aspect='auto')
    ax.set_title('DCT Coefficient Heatmap')
    ax.axis('off')
    plt.tight_layout()
    dct_path = os.path.join(output_dir, 'freq_dct_heatmap.png')
    plt.savefig(dct_path, dpi=100)
    plt.close()
    written.append(dct_path)

    # --- DWT (optional) ---
    try:
        import pywt
        cA, (cH, cV, cD) = pywt.dwt2(gray, 'haar')
        for name, band in zip(['LL', 'LH', 'HL', 'HH'], [cA, cH, cV, cD]):
            band_norm = _norm_to_uint8(band)
            out_path = os.path.join(output_dir, f'freq_dwt_{name}.png')
            Image.fromarray(band_norm).save(out_path)
            written.append(out_path)
    except ImportError:
        print("Warning: PyWavelets not installed, skipping DWT analysis")

    return written


def _norm_to_uint8(arr):
    """Normalize a float array to [0, 255] uint8."""
    a_min, a_max = arr.min(), arr.max()
    if a_max - a_min < 1e-10:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - a_min) / (a_max - a_min) * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Module 4 – ELA (Error Level Analysis)
# ---------------------------------------------------------------------------

def analyze_ela(img, output_dir, quality=95, image_path=None):
    """Compute ELA diff and produce a heatmap overlay."""
    written = []

    if _is_png(img, image_path):
        print("Note: ELA is designed for JPEG; results on PNG are for reference only")

    rgb_img = img.convert('RGB')
    original_arr = np.array(rgb_img, dtype=np.float64)

    # Re-compress to JPEG in memory (no temp files)
    buf = io.BytesIO()
    rgb_img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    recompressed_arr = np.array(Image.open(buf).convert('RGB'), dtype=np.float64)

    # Absolute difference amplified ×10
    diff = np.clip(np.abs(original_arr - recompressed_arr) * 10, 0, 255).astype(np.uint8)
    ela_path = os.path.join(output_dir, 'ela_result.png')
    Image.fromarray(diff).save(ela_path)
    written.append(ela_path)

    # Heatmap overlay
    diff_gray = np.mean(diff.astype(np.float64), axis=2)
    diff_norm = diff_gray / (diff_gray.max() + 1e-10)
    colormap = plt.get_cmap('hot')
    heatmap_rgb = (colormap(diff_norm)[:, :, :3] * 255).astype(np.uint8)
    orig_uint8 = np.array(rgb_img, dtype=np.uint8)
    overlay = (0.5 * orig_uint8 + 0.5 * heatmap_rgb).astype(np.uint8)
    overlay_path = os.path.join(output_dir, 'ela_heatmap_overlay.png')
    Image.fromarray(overlay).save(overlay_path)
    written.append(overlay_path)

    return written


# ---------------------------------------------------------------------------
# Module 5 – Metadata extraction
# ---------------------------------------------------------------------------

def analyze_metadata(img, image_path, output_dir):
    """Extract EXIF / PNG text chunks and render as metadata_summary.png."""
    written = []
    lines = []

    # EXIF
    lines.append("=== EXIF Metadata ===")
    try:
        exif_data = img._getexif()
        if exif_data:
            for tag_id, value in sorted(exif_data.items()):
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if isinstance(value, bytes):
                    str_value = value.decode('utf-8', errors='replace')
                else:
                    str_value = str(value)
                lines.append(f"{tag_name}: {str_value}")
        else:
            lines.append("No EXIF data found")
    except Exception:
        lines.append("No EXIF data found")

    # PNG text chunks
    if _is_png(img, image_path):
        lines.append("")
        lines.append("=== PNG Text Chunks ===")
        has_text = False
        for key, value in (getattr(img, 'info', None) or {}).items():
            if isinstance(value, str):
                lines.append(f"{key}: {value}")
                has_text = True
        if not has_text:
            lines.append("No PNG text chunks found")

    # General image info
    lines.append("")
    lines.append("=== Image Info ===")
    lines.append(f"Format: {img.format}")
    lines.append(f"Mode: {img.mode}")
    lines.append(f"Size: {img.size[0]}x{img.size[1]}")

    # Truncate lines to ≤ 80 characters
    processed = []
    for line in lines:
        if len(line) > 80:
            processed.append(line[:77] + '...')
        else:
            processed.append(line)

    # Write metadata.txt
    txt_path = os.path.join(output_dir, 'metadata.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(processed))
    written.append(txt_path)

    # Render as PNG
    font = _get_monospace_font(14)
    # Measure a reference character to compute layout
    try:
        bbox = font.getbbox('W')
        ch_w = bbox[2] - bbox[0]
        ch_h = bbox[3] - bbox[1]
    except AttributeError:
        ch_w, ch_h = 8, 12
    line_height = ch_h + 4
    padding = 10
    img_width = 80 * ch_w + 2 * padding
    img_height = len(processed) * line_height + 2 * padding

    text_img = Image.new('RGB', (max(img_width, 200), max(img_height, 40)), color=(255, 255, 255))
    draw = ImageDraw.Draw(text_img)
    y = padding
    for line in processed:
        draw.text((padding, y), line, fill=(0, 0, 0), font=font)
        y += line_height

    png_path = os.path.join(output_dir, 'metadata_summary.png')
    text_img.save(png_path)
    written.append(png_path)

    return written


# ---------------------------------------------------------------------------
# Module 6 – Color channel analysis
# ---------------------------------------------------------------------------

def analyze_color_channels(img, output_dir):
    """Separate RGB(A), HSV, Lab channels and apply CLAHE enhancement."""
    written = []

    # RGB(A) channel separation
    if img.mode == 'RGBA':
        arr = np.array(img)
        channel_names = ['R', 'G', 'B', 'A']
    else:
        arr = np.array(img.convert('RGB'))
        channel_names = ['R', 'G', 'B']

    channels = [arr[:, :, i] for i in range(len(channel_names))]
    for ch_name, ch_data in zip(channel_names, channels):
        out_path = os.path.join(output_dir, f'channel_{ch_name}.png')
        Image.fromarray(ch_data).save(out_path)
        written.append(out_path)

    # HSV (OpenCV BGR → HSV)
    rgb_arr = arr[:, :, :3]  # drop alpha for cv2
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_names = ['H', 'S', 'V']
    for i, ch_name in enumerate(hsv_names):
        ch_data = hsv[:, :, i]
        # OpenCV H is 0-179; scale to 0-255 for consistent grayscale output
        if ch_name == 'H':
            ch_data = (ch_data.astype(np.float32) / 179.0 * 255).astype(np.uint8)
        out_path = os.path.join(output_dir, f'channel_{ch_name}.png')
        Image.fromarray(ch_data).save(out_path)
        written.append(out_path)

    # CIE Lab (OpenCV BGR → Lab)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    lab_names = ['Lab_L', 'Lab_a', 'Lab_b']
    for i, ch_name in enumerate(lab_names):
        ch_data = lab[:, :, i]
        out_path = os.path.join(output_dir, f'channel_{ch_name}.png')
        Image.fromarray(ch_data).save(out_path)
        written.append(out_path)

    # CLAHE enhancement for every channel collected above
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for ch_name, ch_data in zip(channel_names, channels):
        enhanced = clahe.apply(ch_data)
        out_path = os.path.join(output_dir, f'channel_enhanced_{ch_name}.png')
        Image.fromarray(enhanced).save(out_path)
        written.append(out_path)

    for i, ch_name in enumerate(hsv_names):
        ch_data = hsv[:, :, i]
        if ch_name == 'H':
            ch_data = (ch_data.astype(np.float32) / 179.0 * 255).astype(np.uint8)
        enhanced = clahe.apply(ch_data)
        out_path = os.path.join(output_dir, f'channel_enhanced_{ch_name}.png')
        Image.fromarray(enhanced).save(out_path)
        written.append(out_path)

    for i, ch_name in enumerate(lab_names):
        ch_data = lab[:, :, i]
        enhanced = clahe.apply(ch_data)
        out_path = os.path.join(output_dir, f'channel_enhanced_{ch_name}.png')
        Image.fromarray(enhanced).save(out_path)
        written.append(out_path)

    return written


# ---------------------------------------------------------------------------
# Module 7 – Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Reveal hidden watermarks in images using multiple detection techniques.'
    )
    parser.add_argument('image_path', help='Path to the input image file')
    parser.add_argument(
        '--output', '-o', default=None,
        help='Output directory (default: <image_name>_watermarks/)'
    )
    args = parser.parse_args()

    # --- Input validation ---
    if not os.path.exists(args.image_path):
        print(f"Error: File not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    try:
        img = Image.open(args.image_path)
        img.load()
    except Exception:
        print("Error: Unsupported image format", file=sys.stderr)
        sys.exit(1)

    # --- Output directory ---
    if args.output:
        output_dir = os.path.normpath(args.output)
    else:
        base_name = os.path.splitext(os.path.basename(args.image_path))[0]
        output_dir = f"{base_name}_watermarks"
    os.makedirs(output_dir, exist_ok=True)

    # --- Run analysis modules ---
    modules = [
        ('LSB Steganography',    lambda: analyze_lsb(img, output_dir, args.image_path)),
        ('Frequency Domain',     lambda: analyze_frequency(img, output_dir)),
        ('ELA Analysis',         lambda: analyze_ela(img, output_dir, image_path=args.image_path)),
        ('Metadata Extraction',  lambda: analyze_metadata(img, args.image_path, output_dir)),
        ('Color Channel Analysis', lambda: analyze_color_channels(img, output_dir)),
    ]

    all_files = []
    for module_name, module_func in modules:
        try:
            files = module_func()
            all_files.extend(files)
            file_names = [os.path.basename(f) for f in files]
            print(f"[{module_name}] 完成，输出: {', '.join(file_names)}")
        except Exception as exc:
            print(f"Warning: {module_name} failed: {exc}")

    print(f"\nDone. {len(all_files)} files written to {output_dir}/")


if __name__ == '__main__':
    main()

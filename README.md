# HiddenMarkRemover

A Python toolkit for **detecting** and **neutralizing** hidden watermarks embedded in images.

## Features

### `reveal_watermarks.py` — Detection & Visualization

Analyzes an image for hidden watermarks using five independent techniques and produces a visual report:

| Technique | What it detects |
|---|---|
| LSB steganography | Data hidden in the least-significant bits of pixel channels |
| Frequency-domain analysis | DCT/DFT anomalies characteristic of frequency-domain watermarks |
| Error Level Analysis (ELA) | Compression artifacts that reveal tampered or embedded regions |
| Metadata extraction | Hidden payload in EXIF / XMP / IPTC metadata fields |
| Color channel analysis | Per-channel statistical anomalies indicating channel-encoded marks |

### `remove_watermarks.py` — Removal Pipeline

Applies a configurable multi-stage pipeline to neutralize hidden watermarks:

1. **Grayscale conversion** — strips all color-channel-encoded watermarks
2. **Brightness randomization** — per-block luminance perturbations to disrupt luminance-domain marks
3. **Micro-mosaic tiling** — sub-tile pixel shuffling / blurring to break spatial watermark coherence
4. **Blind watermark re-encoding** — overwrites any existing frequency-domain watermark with a decoy payload using [`blind-watermark`](https://github.com/guofei9987/blind_watermark)

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/HiddenMarkRemover.git
cd HiddenMarkRemover

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Detect watermarks

```bash
python reveal_watermarks.py <image> [--output <output_dir>]
```

**Arguments**

| Argument | Description |
|---|---|
| `image` | Path to the input image (JPEG, PNG, etc.) |
| `--output` | Directory where the analysis report is saved (default: `<image_stem>_watermarks/`) |

**Example**

```bash
python reveal_watermarks.py photo.png --output ./analysis
```

### Remove watermarks

```bash
python remove_watermarks.py <image> [options]
```

**Arguments**

| Argument | Default | Description |
|---|---|---|
| `image` | — | Path to the input image |
| `--output` | `<stem>_removed.<ext>` | Output file path |
| `--no-grayscale` | off | Skip grayscale conversion stage |
| `--no-brightness` | off | Skip brightness randomization stage |
| `--no-mosaic` | off | Skip micro-mosaic stage |
| `--no-blindwm` | off | Skip blind watermark re-encoding stage |
| `--seed` | random | RNG seed for reproducible perturbations |

**Example**

```bash
python remove_watermarks.py photo.png --output photo_clean.png
```

## Output

- **`reveal_watermarks.py`** saves a multi-panel PNG report inside `<image_stem>_watermarks/`
- **`remove_watermarks.py`** saves the processed image to the specified output path

## Requirements

See [requirements.txt](requirements.txt):

```
Pillow
numpy
scipy
opencv-python
matplotlib
PyWavelets
blind-watermark
```

## Running Tests

```bash
pytest test_remove_watermarks.py -v
```

## Project Structure

```
HiddenMarkRemover/
├── remove_watermarks.py      # Watermark removal pipeline
├── reveal_watermarks.py      # Watermark detection & visualization
├── test_remove_watermarks.py # Unit tests for the removal pipeline
├── requirements.txt
└── openspec/                 # Design specs and change history
```

## License

MIT © 2024 HiddenMarkRemover Contributors

"""
Batch resize images to a fixed width, then center-crop to a target height.

Workflow:
- Resize each image to target_width (preserving aspect ratio)
- If the resized height >= target_height: center-crop vertically to target_height
- If the resized height < target_height: pad with gray (centered) to reach target_height

Usage:
  python resize_and_crop.py --input <file_or_folder> [--output <out_folder>] \
    [--width 780] [--height 482] [--pad | --no-pad]

Examples:
  # Directory input
  python resize_and_crop.py --input ./photos
  python resize_and_crop.py --input ./photos --output ./processed --width 780 --height 482
  python resize_and_crop.py --input ./photos --no-pad

  # Single file input
  python resize_and_crop.py --input ./photos/sample.jpg

Notes:
- Supported formats by default: jpg, jpeg, png, webp, bmp, tiff, tif
- EXIF orientation is respected.
- If an image ends up shorter than target_height after resizing to target_width,
  it will be padded with middle-gray to reach the target height (use --no-pad to disable).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image, ImageOps


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def find_image_files(input_dir: Path) -> List[Path]:
    return [
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def resize_to_width(image: Image.Image, target_width: int) -> Image.Image:
    original_width, original_height = image.size
    if original_width == 0 or original_height == 0:
        raise ValueError("Image has invalid dimensions (0).")

    if original_width == target_width:
        return image

    scale = target_width / float(original_width)
    target_height = max(1, int(round(original_height * scale)))
    return image.resize((target_width, target_height), Image.Resampling.LANCZOS)


def center_crop_height(image: Image.Image, target_height: int) -> Tuple[Image.Image, bool]:
    width, height = image.size
    if height < target_height:
        # Not tall enough to crop. Signal caller to handle padding.
        return image, False

    if height == target_height:
        return image, True

    top = max(0, (height - target_height) // 2)
    bottom = top + target_height
    return image.crop((0, top, width, bottom)), True


def ensure_mode_for_saving(image: Image.Image, suffix: str) -> Image.Image:
    # Convert to RGB when saving JPEG-like formats
    if suffix.lower() in {".jpg", ".jpeg"} and image.mode not in ("RGB", "L"):
        return image.convert("RGB")
    return image


def _gray_for_mode(mode: str):
    # Choose a middle-gray appropriate for the image mode
    if mode == "L":
        return 128
    if mode == "LA":
        return (128, 255)
    if mode == "RGB":
        return (128, 128, 128)
    if mode == "RGBA":
        return (128, 128, 128, 255)
    # Fallback for other modes: use RGB
    return (128, 128, 128)


def pad_to_height(image: Image.Image, target_height: int) -> Image.Image:
    width, height = image.size
    if height >= target_height:
        return image

    # Prefer to preserve mode where feasible; otherwise convert to RGB
    mode = image.mode if image.mode in ("RGB", "RGBA", "L", "LA") else "RGB"
    background_color = _gray_for_mode(mode)
    canvas = Image.new(mode, (width, target_height), background_color)

    # Vertical centering
    top = max(0, (target_height - height) // 2)

    # If image modes mismatch, convert the pasted image to canvas mode
    paste_image = image if image.mode == mode else image.convert(mode)

    # Use alpha as mask where available
    mask = paste_image.split()[-1] if mode in ("RGBA", "LA") else None
    canvas.paste(paste_image, (0, top), mask=mask)
    return canvas


def process_image_file(
    source_path: Path,
    destination_dir: Path,
    target_width: int,
    target_height: int,
    enable_padding: bool,
) -> None:
    try:
        with Image.open(source_path) as img_raw:
            img = ImageOps.exif_transpose(img_raw)

            resized = resize_to_width(img, target_width)
            prepared: Image.Image
            action: str

            if resized.size[1] < target_height and enable_padding:
                prepared = pad_to_height(resized, target_height)
                action = "resized+padded to height"
            else:
                cropped, did_crop = center_crop_height(resized, target_height)
                prepared = cropped
                if did_crop and resized.size[1] > target_height:
                    action = "resized+center-cropped"
                elif did_crop:
                    action = "resized (exact height)"
                else:
                    action = "resized"

            output_path = destination_dir / source_path.name
            output_path.parent.mkdir(parents=True, exist_ok=True)

            final_image = ensure_mode_for_saving(prepared, output_path.suffix)

            save_params = {}
            if output_path.suffix.lower() in {".jpg", ".jpeg"}:
                save_params.update({"quality": 90, "optimize": True, "progressive": True})

            final_image.save(output_path, **save_params)
            print(f"OK  {action:28} -> {output_path}")

    except Exception as exc:  # noqa: BLE001 - we want to keep going for batch processing
        print(f"ERR Failed processing '{source_path}': {exc}")


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resize images to width and center-crop height.")
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input path: a directory (process all images) or a single image file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (defaults to <input>/out_780x482 or matching widthxheight)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=780,
        help="Target width in pixels (default: 780)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=482,
        help="Target height in pixels for vertical center-crop (default: 482)",
    )
    pad_group = parser.add_mutually_exclusive_group()
    pad_group.add_argument(
        "--pad",
        dest="pad",
        action="store_true",
        help="Enable padding when image height is shorter than target height (default)",
    )
    pad_group.add_argument(
        "--no-pad",
        dest="pad",
        action="store_false",
        help="Disable padding; images shorter than target height will not be padded",
    )
    parser.set_defaults(pad=True)
    return parser.parse_args(list(argv))


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)

    input_path: Path = args.input
    if not input_path.exists():
        print(f"Input path not found: {input_path}")
        return 2

    # Determine file list and output directory
    if input_path.is_dir():
        image_files = find_image_files(input_path)
        if args.output is None:
            output_dir = input_path / f"out_{args.width}x{args.height}"
        else:
            output_dir = args.output
        input_label = str(input_path)
    else:
        # Single file
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            print(f"Unsupported file type: {input_path.suffix}")
            return 2
        image_files = [input_path]
        if args.output is None:
            output_dir = input_path.parent / f"out_{args.width}x{args.height}"
        else:
            output_dir = args.output
        input_label = str(input_path)

    if not image_files:
        print("No images found to process.")
        return 0

    print(
        f"Processing {len(image_files)} image(s) from '{input_label}' to '{output_dir}' "
        f"-> width={args.width}, crop-height={args.height}, padding={'on' if args.pad else 'off'}"
    )

    for image_path in image_files:
        process_image_file(
            source_path=image_path,
            destination_dir=output_dir,
            target_width=args.width,
            target_height=args.height,
            enable_padding=args.pad,
        )

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))



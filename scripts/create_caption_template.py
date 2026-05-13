"""Create a TSV caption template for an image folder."""

from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create caption template TSV.")
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--output", default="captions.tsv", type=Path)
    args = parser.parse_args()

    image_paths = [
        path
        for path in sorted(args.image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    with args.output.open("w", encoding="utf-8") as output_file:
        for image_path in image_paths:
            output_file.write(f"{image_path.name}\t[write caption here]\n")

    print(f"Wrote {len(image_paths)} rows to {args.output}")


if __name__ == "__main__":
    main()

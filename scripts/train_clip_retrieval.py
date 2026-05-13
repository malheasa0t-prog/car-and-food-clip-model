"""Fine-tune CLIP on an image-caption dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


class ImageCaptionDataset(Dataset):
    def __init__(self, image_dir: Path, captions_path: Path, processor: CLIPProcessor):
        self.image_dir = image_dir
        self.processor = processor
        self.rows = []

        with captions_path.open("r", encoding="utf-8") as captions_file:
            for line in captions_file:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                filename, caption = line.split("\t", 1)
                image_path = image_dir / filename
                if image_path.exists() and caption.strip():
                    self.rows.append((image_path, caption.strip()))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, caption = self.rows[index]
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(
            text=caption,
            images=image,
            return_tensors="pt",
            padding=False,
            truncation=True,
        )
        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
        }


def collate_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["input_ids"] for item in batch],
        batch_first=True,
        padding_value=0,
    )
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [item["attention_mask"] for item in batch],
        batch_first=True,
        padding_value=0,
    )
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CLIP retrieval.")
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--captions", required=True, type=Path)
    parser.add_argument("--output-dir", default="clip_finetuned", type=Path)
    parser.add_argument("--base-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(args.base_model)
    model = CLIPModel.from_pretrained(args.base_model).to(device)

    dataset = ImageCaptionDataset(args.image_dir, args.captions, processor)
    if len(dataset) == 0:
        raise ValueError("No valid image-caption rows found.")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch, return_loss=True)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}: loss={average_loss:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Interactive CLIP demo for image-to-text and text-to-image search."""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_images(image_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch a CLIP Gradio demo.")
    parser.add_argument("--model-dir", default=".", type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model_dir).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_dir)
    model.eval()

    image_paths = load_images(args.image_dir)
    image_embeddings = []

    with torch.no_grad():
        for image_path in image_paths:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)
            features = model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
            image_embeddings.append(features)

    if image_embeddings:
        image_matrix = torch.cat(image_embeddings, dim=0)
    else:
        image_matrix = torch.empty(0, model.config.projection_dim).to(device)

    def image_to_text(image: Image.Image, labels_text: str) -> str:
        if image is None:
            return "No image provided."

        labels = [
            label.strip()
            for label in labels_text.split(",")
            if label.strip()
        ] or ["car", "food", "house", "person", "object"]

        inputs = processor(
            text=labels,
            images=image.convert("RGB"),
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = outputs.logits_per_image.softmax(dim=1)[0]

        ranked = sorted(
            zip(labels, probabilities.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        return "\n".join(
            f"{index}. {label}: {score * 100:.2f}%"
            for index, (label, score) in enumerate(ranked, start=1)
        )

    def text_to_image(query: str):
        if not query:
            return "No query provided.", None
        if image_matrix.numel() == 0:
            return "No indexed images found.", None

        inputs = processor(text=[query], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarities = text_features @ image_matrix.T

        best_index = int(similarities.argmax().item())
        best_score = float(similarities[0, best_index].item())
        best_path = image_paths[best_index]
        return (
            f"Best match: {best_path.name}\nSimilarity: {best_score:.4f}",
            Image.open(best_path).convert("RGB"),
        )

    with gr.Blocks() as demo:
        gr.Markdown("# CLIP Image Search Demo")
        with gr.Tab("Image to Text"):
            image_input = gr.Image(type="pil", label="Image")
            labels_input = gr.Textbox(
                label="Candidate labels",
                placeholder="car, food, house, person",
            )
            image_output = gr.Textbox(label="Ranked labels", lines=8)
            gr.Button("Analyze").click(
                image_to_text,
                inputs=[image_input, labels_input],
                outputs=image_output,
            )

        with gr.Tab("Text to Image"):
            query_input = gr.Textbox(label="Search query")
            search_output = gr.Textbox(label="Result", lines=3)
            output_image = gr.Image(label="Best matching image")
            gr.Button("Search").click(
                text_to_image,
                inputs=query_input,
                outputs=[search_output, output_image],
            )

    demo.launch()


if __name__ == "__main__":
    main()

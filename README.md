# Car and Food CLIP Model

Fine-tuned CLIP image-text retrieval project for matching images and natural
language descriptions across visual categories such as cars, food, and related
objects. The repository includes saved Hugging Face model artifacts and
reusable scripts for caption preparation, training, and interactive search.

## What This Project Demonstrates

- Fine-tuning a CLIP model with manually curated image captions.
- Running image-to-text classification against candidate labels.
- Running text-to-image search over an indexed image folder.
- Packaging a trained model with reusable inference tooling.

## Repository Structure

```text
config.json                 Model configuration
model.safetensors           Saved model weights
preprocessor_config.json    Image preprocessing configuration
tokenizer*.json             Tokenizer configuration and vocabulary
scripts/                    Caption, training, and demo utilities
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Caption Format

Training expects a tab-separated captions file:

```text
image_001.jpg    a car: red sports car on a street
image_002.jpg    food: pizza with cheese and vegetables
```

Create a starter file from an image folder:

```bash
python scripts/create_caption_template.py --image-dir dataset/images --output captions.tsv
```

## Train

```bash
python scripts/train_clip_retrieval.py --image-dir dataset/images --captions captions.tsv --output-dir clip_finetuned
```

## Run Demo

```bash
python scripts/gradio_clip_demo.py --model-dir . --image-dir dataset/images
```

## Notes

The old scratch text files were replaced with reusable Python scripts so the
project is easier for reviewers to understand and run. If the model is updated,
commit the scripts, configs, and evaluation notes; consider publishing large
weights through GitHub Releases or a model registry for a cleaner repository.

# Car and Food CLIP Model

A CLIP model fine-tuned for image-text retrieval on a small, manually curated
dataset of about 200 car and food images with hand-written captions. The
repository contains the saved Hugging Face model files, the training script,
and a Gradio demo for image-to-text and text-to-image search.

Built during my AI & Computer Vision internship at RAID (Oct 2025 – Jan 2026).

## What It Does

- Fine-tunes a pretrained CLIP model (`openai/clip-vit-base-patch32` by default)
  on image-caption pairs with the standard contrastive loss.
- Image to text: ranks a list of candidate labels for an uploaded image.
- Text to image: finds the closest image in a local folder for a text query.

## Repository Structure

```text
config.json                 Model configuration (CLIP ViT-B/32)
model.safetensors           Fine-tuned weights (stored with Git LFS)
preprocessor_config.json    Image preprocessing configuration
tokenizer*.json, vocab.json, merges.txt, special_tokens_map.json
                            Tokenizer files
scripts/
  create_caption_template.py  Create a caption TSV for an image folder
  train_clip_retrieval.py     Fine-tune CLIP on image-caption pairs
  gradio_clip_demo.py         Launch the Gradio search demo
```

The training images are not included in this repository.

## Setup

The weights file is stored with Git LFS, so install Git LFS before cloning or
pull the weights afterwards:

```bash
git lfs install
git clone https://github.com/malheasa0t-prog/car-and-food-clip-model.git
cd car-and-food-clip-model
git lfs pull
```

Create an environment and install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Caption Format

Training expects a tab-separated file with one `filename<TAB>caption` row per
image:

```text
image_001.jpg	a red sports car parked on a street
image_002.jpg	a pizza with cheese and vegetables
```

Create a starter file from an image folder, then replace each
`[write caption here]` entry with a real caption:

```bash
python scripts/create_caption_template.py --image-dir dataset/images --output captions.tsv
```

## Train

```bash
python scripts/train_clip_retrieval.py --image-dir dataset/images --captions captions.tsv --output-dir clip_finetuned
```

Optional flags: `--base-model` (default `openai/clip-vit-base-patch32`),
`--epochs` (default 10), `--batch-size` (default 8), and `--learning-rate`
(default 5e-6).

## Run the Demo

Use the model files in this repository (`--model-dir .`) or your own trained
output folder, and point `--image-dir` at a folder of images to search:

```bash
python scripts/gradio_clip_demo.py --model-dir . --image-dir dataset/images
```

## Limitations

- The dataset is small (about 200 images), so the model is a learning project,
  not a general-purpose classifier.
- There is no held-out benchmark or reported accuracy yet.
- Training images are not published, so results cannot be reproduced exactly
  from this repository alone.

# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "numpy==2.3.5", "pandas==2.2.3", "Pillow==12.3.0", "matplotlib==3.10.7", "scikit-learn==1.8.0",
#   "torch==2.9.1", "torchvision==0.24.1", "transformers==4.57.3", "torchmetrics==1.8.2",
#   "tensorboard==2.20.0", "torchviz==0.0.3", "nltk==3.9.2",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchvision = { index = "pytorch-cpu" }
# ///
"""Runs the notebook's own cells on 80 drawn pictures of colored shapes, on the CPU.

Flickr8k needs a Kaggle account, so this demo draws its own pictures and writes captions.txt
in the same format. The notebook's code runs unchanged except for 4 settings, listed in CHANGES.
"""
import json
import os
import pathlib
import random
import tempfile
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from PIL import Image, ImageDraw

NOTEBOOK = pathlib.Path(__file__).resolve().parent / "Caption Generation Project.ipynb"
COLORS = {"red": (210, 40, 40), "green": (40, 150, 70), "blue": (40, 80, 200)}
SHAPES = ["circle", "square", "triangle"]
PICTURES = 80
# The first words of each code cell to run, in notebook order. The cells that only show a sample
# or draw the network, and the optional hyperparameter search, are left out.
CELLS = [
    "# Standard libraries", "# Define the paths", "# Set a seed value", "# Initialize a dictionary",
    "class ResizePadTransform", "# Mean and standard", "# Initialize the GPT-2 tokenizer", "# Get unique image",
    "class CustomImageDataset", "# Initialize the train, eval, and test", "# Define the batch size",
    "def get_cnn_model", "class PositionalEncoding", "class TransformerDecoder", "# Initialize the CrossEntropyLoss",
    "# Define the number of epochs", "def create_mask", "def train(", "# Define model hyperparameters",
    "train(model", "PATH =", "def eval_collate",
]
# The only settings that differ from the notebook: folders, 1 process for loading, a smaller
# decoder and more passes over far fewer pictures.
CHANGES = {
    "# Define the paths": [("/kaggle/input/flickr8k/Images", "Images"), ("/kaggle/input/flickr8k/captions.txt", "captions.txt"), ("/kaggle/working", ".")],
    "# Define the batch size": [("num_workers=4", "num_workers=0")],
    "# Define model hyperparameters": [("NUM_LAYER = 7", "NUM_LAYER = 2"), ("num_epochs = 2", "num_epochs = 6")],
}


def draw_pictures(folder):
    """Draws the pictures and writes captions.txt in the Flickr8k format."""
    rng = random.Random(7)
    (folder / "Images").mkdir()
    rows = ["image,caption"]
    for i in range(PICTURES):
        color, shape = rng.choice(list(COLORS)), rng.choice(SHAPES)
        picture = Image.new("RGB", (300, 200), (245, 245, 240))
        size, x, y = rng.randint(80, 130), rng.randint(10, 150), rng.randint(10, 60)
        box, pen = (x, y, x + size, y + size), ImageDraw.Draw(picture)
        if shape == "circle":
            pen.ellipse(box, fill=COLORS[color])
        elif shape == "square":
            pen.rectangle(box, fill=COLORS[color])
        else:
            pen.polygon([(x + size // 2, y), (x, y + size), (x + size, y + size)], fill=COLORS[color])
        picture.save(folder / "Images" / f"{i:03}.jpg")
        rows.append(f"{i:03}.jpg,A {color} {shape} on a white wall.")
    (folder / "captions.txt").write_text("\n".join(rows) + "\n")


def main():
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    scope = {"__name__": "notebook"}
    began = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        draw_pictures(pathlib.Path(folder))
        for start in CELLS:
            found = [cell for cell in cells if cell.startswith(start)]
            if len(found) != 1:
                raise SystemExit(f"FAILED: {len(found)} notebook cells start with {start!r}, expected 1")
            cell = found[0]
            for old, new in CHANGES.get(start, []):
                if old not in cell:
                    raise SystemExit(f"FAILED: the notebook no longer has the setting {old!r}")
                cell = cell.replace(old, new)
            exec(compile(cell, start, "exec"), scope)
        os.chdir(NOTEBOOK.parent)
    results = scope["pred_results"]
    print("New pictures, never shown while learning:")
    right = 0
    for name, caption, truth in zip(results["image_name"], scope["predictions"], results["references"]):
        right += caption.strip() == truth.strip()
        print(f"  {name}: {caption.strip()!r} (true: {truth.strip()!r})")
    first, last = scope["train_losses"][0], scope["train_losses"][-1]
    print(f"Training loss {first:.2f} -> {last:.2f}; {right} of {len(results['image_name'])} captions exactly right; {time.monotonic() - began:.0f} s")
    if last > first / 2:
        raise SystemExit("FAILED: the training loss did not halve")
    print("OK: the notebook's model trained on the drawn pictures and wrote a caption for each new one")


if __name__ == "__main__":
    main()

# File: features.py
# Purpose of this file: Extract and cache frozen image features (ResNet-18, DINO or DINOv2) for every manifest image,
# with a runtime projection so a slow CPU run stops early. The cache is read by fewshot.py.

# Input: data/processed/manifest.csv and the images it lists.
# Output: research_next/cache/<encoder>.npz and .json (or results/benchmark_<encoder>.json with --benchmark).

# Block: imports
# Standard library, PyTorch, Pillow and the shared helpers.
import argparse
import time
import numpy as np
import torch
from PIL import Image
from common import ROOT, BASE, rows, save, digest, Budget

# Block: main
# Load the encoder, embed the images in batches and save the features.
def main():
    # Block: arguments
    # Encoder, device, batch size, minute budget and a 16-image benchmark switch.
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["resnet18", "dino", "dinov2"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--minutes", type=float, default=25)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data, budget = rows(), Budget(args.minutes)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime first")
    # Block: encoder setup
    # Build the chosen encoder and its image preprocessing.
    if args.encoder == "resnet18":
        from torchvision.models import resnet18, ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        transform = weights.transforms()
        encode = lambda images: torch.stack([transform(im) for im in images]).to(args.device)
        model_id = "torchvision/resnet18/IMAGENET1K_V1"
    else:
        from transformers import AutoImageProcessor, AutoModel
        model_id = {"dino": "facebook/dino-vits16", "dinov2": "facebook/dinov2-small"}[args.encoder]
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id)
        encode = lambda images: processor(images=images, return_tensors="pt").to(args.device)
    # Block: extraction loop
    # Embed the images batch by batch, stopping if the projected CPU time exceeds the budget.
    model.to(args.device).eval()
    outputs, started = [], time.monotonic()
    count = min(16, len(data)) if args.benchmark else len(data)
    with torch.inference_mode():
        for start in range(0, count, args.batch):
            budget.check()
            images = []
            for r in data[start:min(start + args.batch, count)]:
                with Image.open(ROOT / r["path"]) as image:
                    images.append(image.convert("RGB"))
            inputs = encode(images)
            vector = model(inputs) if args.encoder == "resnet18" else model(**inputs).last_hidden_state[:, 0]
            outputs.append(vector.cpu().numpy())
            elapsed = time.monotonic() - started
            projected = elapsed * len(data) / min(start + args.batch, count)
            if projected > args.minutes * 60 and args.device == "cpu" and not args.benchmark:
                raise TimeoutError(f"Projected extraction {projected / 60:.1f} minutes; use Colab GPU")
    elapsed = time.monotonic() - started
    # Block: save
    # Record runtime details and write the feature cache (or the benchmark file).
    info = {"encoder": args.encoder, "model_id": model_id, "images_processed": count, "elapsed_seconds": elapsed, "projected_full_minutes": elapsed * len(data) / count / 60, "device": args.device, "torch": torch.__version__, "manifest_sha256": digest(ROOT / "data/processed/manifest.csv"), "includes_model_download_time": False}
    if args.benchmark:
        save(BASE / f"results/benchmark_{args.encoder}.json", info)
    else:
        folder = BASE / "cache"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{args.encoder}.npz", x=np.concatenate(outputs), paths=np.array([r["path"] for r in data]))
        save(folder / f"{args.encoder}.json", info)
    print(info)

if __name__ == "__main__":
    main()

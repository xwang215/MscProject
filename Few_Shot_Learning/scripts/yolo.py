# File: yolo.py
# Purpose of this file: Train a small YOLO classifier on the same support sets as the feature methods and evaluate it on
# the test split. Detection mode is refused unless a real box-labelled dataset is given.

# Input: the manifest, protocols via common.support and (for detection) a YOLO dataset YAML.
# Output: research_next/results/yolo_<task>_k<K>_seed<S>/ and an exported dataset under cache/.

# Block: imports
# Standard library and the shared helpers.
import argparse
import json
import shutil
import time
from pathlib import Path
from common import ROOT, BASE, rows, support, evaluate, record, save

# Block: main
# Parse options, train the YOLO model and record the test predictions.
def main():
    # Block: arguments
    # Task, model, shots, seed, epochs, device, minute budget and a one-epoch smoke test.
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classify", "detect"], default="classify")
    parser.add_argument("--model", default=None)
    parser.add_argument("--detect-data", type=Path)
    parser.add_argument("--shots", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--minutes", type=float, default=25)
    parser.add_argument("--smoke", action="store_true", help="Train one epoch and verify checkpoint reload without evaluating test images")
    args = parser.parse_args()
    from ultralytics import YOLO
    folder = BASE / f"results/yolo_{args.task}_k{args.shots}_seed{args.seed}"
    if args.smoke:
        args.epochs = 1
        folder = BASE / f"results/yolo_smoke_k{args.shots}_seed{args.seed}"
    # Block: detection branch
    # Only runs with a real box dataset, because severity labels are not boxes.
    if args.task == "detect":
        if args.detect_data is None or not args.detect_data.exists():
            raise ValueError("Detection requires a real box-labelled YOLO dataset YAML; severity labels are not boxes")
        network = YOLO(args.model or "yolo11n.pt")
        network.train(data=str(args.detect_data.resolve()), epochs=args.epochs, device=args.device, batch=4, workers=0, imgsz=640, project=str(folder), name="train", exist_ok=False, time=args.minutes / 60)
        save(folder / "detection_note.json", {"task": "object detection", "data": str(args.detect_data), "severity_comparable": False, "test_evaluation": "Run model.val with split=test only after model selection; inspect dataset labels and patient grouping first"})
        return
    # Block: dataset export
    # Copy the support and validation images into the folder layout YOLO expects, never reusing an old export.
    data = rows()
    selected = support(data, args.shots, args.seed)
    dataset = BASE / f"cache/yolo_k{args.shots}_seed{args.seed}"
    if args.smoke:
        dataset = BASE / f"cache/yolo_smoke_k{args.shots}_seed{args.seed}"
    if dataset.exists():
        raise FileExistsError("Dataset export already exists; use a fresh seed or inspect it before reuse")
    val = [r for r in data if r["split"] == "val"]
    test = [r for r in data if r["split"] == "test"]
    for split, members in [("train", selected), ("val", val)]:
        for r in members:
            target = dataset / split / r["grade"] / Path(r["path"]).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / r["path"], target)
    save(dataset / "support.json", {"paths": [r["path"] for r in selected], "seed": args.seed, "shots": args.shots})
    # Block: training
    # Train the classifier; a callback stops a CPU run whose projected time exceeds the budget.
    network = YOLO(args.model or "yolo11n-cls.pt")
    started = time.monotonic()
    def monitor(trainer):
        elapsed = time.monotonic() - started
        projected = elapsed / (trainer.epoch + 1) * args.epochs
        if (args.device == "cpu" and projected > args.minutes * 60) or elapsed > args.minutes * 60:
            trainer.stop = True
            save(folder / "runtime_warning.json", {"projected_minutes": projected / 60, "action": "incomplete local run: repeat on Colab GPU", "requested_epochs": args.epochs})
    network.add_callback("on_train_epoch_end", monitor)
    network.train(data=str(dataset.resolve()), epochs=args.epochs, device=args.device, batch=4, workers=0, imgsz=224, project=str(folder), name="train", exist_ok=False, seed=args.seed, deterministic=True, optimizer="AdamW", lr0=0.001, patience=8, cache=False, auto_augment=None, erasing=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.1, fliplr=0.5, flipud=0.0, plots=False)
    if (folder / "runtime_warning.json").exists():
        raise TimeoutError("CPU run stopped after runtime projection; do not treat it as a completed comparison")
    # Block: evaluation
    # Reload the best checkpoint and predict the test images (or finish after the smoke check).
    best = YOLO(str(folder / "train/weights/best.pt"))
    if args.smoke:
        output = best.predict(str(ROOT / val[0]["path"]), device=args.device, verbose=False)[0]
        save(folder / "smoke_check.json", {"status": "passed", "epochs": 1, "checkpoint_reloaded": True, "test_evaluated": False, "val_prediction_dimension": len(output.probs.data), "seconds": time.monotonic() - started})
        return
    predictions = []
    for r in test:
        output = best.predict(str(ROOT / r["path"]), device=args.device, verbose=False)[0]
        predictions.append(int(best.names[output.probs.top1]) - 1)
    result = {"encoder": "yolo11n-cls", "method": "yolo_classification", "shots": args.shots, "seed": args.seed, "support_paths": [r["path"] for r in selected], "support_images": len(selected), "validation_images": len(val), "requested_epochs": args.epochs, "train_seconds": time.monotonic() - started, "image_transform": "Ultralytics classification defaults; not identical to frozen encoder transforms", **evaluate(test, predictions)}
    record(folder, result, test, predictions)

if __name__ == "__main__":
    main()

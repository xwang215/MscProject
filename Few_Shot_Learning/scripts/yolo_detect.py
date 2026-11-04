# =====================================================================================
# File / 文件: yolo_detect.py
# EN: Purpose of this file: YOLO as an object detector, in two tasks.
#       polyp - detect polyps in Kvasir-SEG (public, 1,000 images with boxes). This repeats the ablation of the
#               polyp paper on public data: plain YOLOv5s, + CFA, + CFA + coordinate attention, + P-C3. The paper's
#               own dataset is private, and its numbers cannot be compared directly.
#       uc    - UC grading as detection. HyperKvasir has no lesion boxes, so each image gets one weak box around
#               the visible mucosa, labelled with its Mayo grade. The grade of the most confident box is the prediction.
# 中文：本文件的作用：把 YOLO 用作目标检测器，包含两个任务。
#       polyp —— 在 Kvasir-SEG（公开，1000 张带框图像）上检测息肉。这是在公开数据上重复息肉论文的消融实验：普通 YOLOv5s、
#               加 CFA、加 CFA 和坐标注意力、再加 P-C3。论文自己的数据集不公开，其数字无法直接比较。
#       uc    —— 把 UC 分级当作检测。HyperKvasir 没有病灶框，因此每张图像围绕可见黏膜生成一个弱框，并标上其 Mayo 等级。
#               置信度最高的框的等级就是预测结果。
# EN: Example:  python scripts/yolo_detect.py --task polyp --variant cfa_ca
# 中文：示例：  python scripts/yolo_detect.py --task polyp --variant cfa_ca
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, files, downloads, arrays, images, scikit-learn grouping, Ultralytics and shared helpers.
# 中文：命令行参数、文件、下载、数组、图像、scikit-learn 分组、Ultralytics 和共用工具函数。
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
import zipfile

import numpy as np
import yaml
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from common import load_manifest, pick_device, save_json
from metric_common import ROOT, save_run
from prepare_dataset import UnionFind, difference_hash
from semantic_yolo import enhance_detection_model
from yolo_classify import WEIGHTS

# --- Block: constants / 代码块：常量 ---
# EN: Dataset address and folders; run results stay in data/ because they are large.
# 中文：数据集地址和文件夹；运行结果较大，因此放在 data/ 中。
KVASIR_SEG_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
KVASIR_SEG_SHA256 = "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7"
RUNS = ROOT / "data" / "yolo_runs"


# --- Block: variant-aware trainer / 代码块：支持变体的训练器 ---
# EN: After the pretrained weights are loaded into YOLOv5s, the new parts are added.
# 中文：把预训练权重加载到 YOLOv5s 之后，再加入新部件。
class SemanticTrainer(DetectionTrainer):
    variant = "baseline"

    def get_model(self, cfg=None, weights=None, verbose=True):
        return enhance_detection_model(super().get_model(cfg, weights, verbose), self.variant)


# --- Block: dataset preparation / 代码块：数据集准备 ---
# EN: Write images and label files in the folder layout that YOLO expects.
# 中文：按 YOLO 要求的文件夹结构写出图像和标签文件。
def write_sample(root, subset, name, image_path, labels):
    (root / "images" / subset).mkdir(parents=True, exist_ok=True)
    (root / "labels" / subset).mkdir(parents=True, exist_ok=True)
    shutil.copy(image_path, root / "images" / subset / f"{name}.jpg")
    (root / "labels" / subset / f"{name}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


def write_yaml(root, names):
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump({"path": str(root), "train": "images/train", "val": "images/val", "test": "images/test", "names": dict(enumerate(names))}), encoding="utf-8")
    return path


def prepare_polyp():
    root = ROOT / "data" / "yolo_polyp"
    if (root / "data.yaml").exists():
        return root / "data.yaml"
    archive, source = ROOT / "data" / "raw" / "kvasir-seg.zip", ROOT / "data" / "kvasir-seg"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(KVASIR_SEG_URL, archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == KVASIR_SEG_SHA256, "Kvasir-SEG archive differs from the expected file"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(source)
    boxes = json.loads(next(source.rglob("kavsir_bboxes.json")).read_text(encoding="utf-8"))
    names = sorted(boxes)
    folder = next(source.rglob("images"))
    hashes = [difference_hash(Image.open(folder / f"{n}.jpg")) for n in names]
    uf = UnionFind(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if bin(hashes[i] ^ hashes[j]).count("1") <= 6:
                uf.union(i, j)
    groups = np.array([uf.find(i) for i in range(len(names))])
    index = np.arange(len(names))
    train, rest = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(index, groups=groups))
    val, test = next(GroupShuffleSplit(1, test_size=0.5, random_state=42).split(rest, groups=groups[rest]))
    subset_of = {**{i: "train" for i in train}, **{rest[i]: "val" for i in val}, **{rest[i]: "test" for i in test}}
    for i, n in enumerate(names):
        h, w = boxes[n]["height"], boxes[n]["width"]
        labels = [f"0 {(b['xmin'] + b['xmax']) / 2 / w:.6f} {(b['ymin'] + b['ymax']) / 2 / h:.6f} {(b['xmax'] - b['xmin']) / w:.6f} {(b['ymax'] - b['ymin']) / h:.6f}" for b in boxes[n]["bbox"]]
        write_sample(root, subset_of[i], n, folder / f"{n}.jpg", labels)
    print({s: list(subset_of.values()).count(s) for s in ["train", "val", "test"]}, "groups", len(set(groups)), flush=True)
    return write_yaml(root, ["polyp"])


def mucosa_box(path, threshold=25):
    grey = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    rows = np.where((grey > threshold).mean(1) > 0.2)[0]
    cols = np.where((grey > threshold).mean(0) > 0.2)[0]
    h, w = grey.shape
    x0, x1, y0, y1 = cols[0] / w, (cols[-1] + 1) / w, rows[0] / h, (rows[-1] + 1) / h
    return f"{(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"


def prepare_uc():
    root = ROOT / "data" / "yolo_uc"
    if (root / "data.yaml").exists():
        return root / "data.yaml"
    rows, classes = load_manifest("three")
    for r in rows:
        path = ROOT / r["path"]
        write_sample(root, r["split"], path.stem, path, [f"{r['label']} {mucosa_box(path)}"])
    return write_yaml(root, [f"mayo{c}" for c in classes])


# --- Block: evaluation of UC grading by detection / 代码块：通过检测评估 UC 分级 ---
# EN: For each test image, the strongest confidence per grade becomes that grade's score.
# 中文：对每张测试图像，以每个等级的最高置信度作为该等级的得分。
def grade_by_detection(model, imgsz, device):
    rows, classes = load_manifest("three")
    rows_test = [r for r in rows if r["split"] == "test"]
    probs, empty = np.zeros((len(rows_test), 3)), 0
    for i, r in enumerate(rows_test):
        boxes = model.predict(ROOT / r["path"], imgsz=imgsz, conf=0.001, max_det=30, device=device, verbose=False)[0].boxes
        for cls, conf in zip(boxes.cls.cpu().numpy().astype(int), boxes.conf.cpu().numpy()):
            probs[i, cls] = max(probs[i, cls], conf)
        if probs[i].sum() == 0:
            probs[i, 1], empty = 1.0, empty + 1
    return rows_test, np.array([r["label"] for r in rows_test]), probs / probs.sum(1, keepdims=True), classes, empty


def main():
    # --- Block: options / 代码块：命令行参数 ---
    # EN: Task, ablation variant and training length. SGD, learning rate 0.01, momentum 0.9 and batch 16 follow
    #     the polyp paper; 30 epochs instead of its 200 keep the run practical on a free GPU.
    # 中文：任务、消融变体和训练长度。SGD、学习率 0.01、动量 0.9、批大小 16 依照息肉论文；
    #     用 30 轮代替论文的 200 轮，使其在免费 GPU 上可行。
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["polyp", "uc"], required=True)
    ap.add_argument("--variant", default="baseline", choices=["baseline", "cfa", "cfa_ca", "cfa_ca_pc3"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda.")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    device = pick_device(args.device)
    yolo_device = 0 if device.type == "cuda" else "cpu"

    # --- Block: training / 代码块：训练 ---
    # EN: Hue is never changed for UC grading, because redness is a sign of inflammation. Mosaic is used for polyps
    #     as in the paper, but not for UC, where one image must keep one grade.
    # 中文：UC 分级中从不改变色调，因为发红是炎症的征象。息肉任务与论文一样使用 Mosaic；UC 任务不使用，因为一张图像必须保持一个等级。
    data = prepare_polyp() if args.task == "polyp" else prepare_uc()
    name = f"{args.task}_{args.variant}"
    augment = {"mosaic": 1.0, "flipud": 0.5, "hsv_h": 0.0} if args.task == "polyp" else {"mosaic": 0.0, "mixup": 0.0, "flipud": 0.5, "degrees": 15.0, "scale": 0.25, "translate": 0.1, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.1, "erasing": 0.0}
    SemanticTrainer.variant = args.variant
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS / "yolov5su.pt"))
    start = time.time()
    model.train(trainer=SemanticTrainer, data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, optimizer="SGD", lr0=0.01, momentum=0.9, seed=42, device=yolo_device, workers=args.workers, project=str(RUNS), name=name, exist_ok=True, verbose=False, plots=True, **augment)
    minutes = round((time.time() - start) / 60, 2)

    # --- Block: testing and saving / 代码块：测试与保存 ---
    # EN: Evaluate the best epoch once on the untouched test subset and keep the small result files.
    # 中文：在未使用过的测试子集上评估最佳轮次一次，并保留较小的结果文件。
    best = YOLO(str(RUNS / name / "weights" / "best.pt"))
    out = ROOT / "results" / "yolo_detect" / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(RUNS / name / "results.csv", out / "history.csv")
    test = best.val(data=str(data), split="test", imgsz=args.imgsz, batch=args.batch, device=yolo_device, workers=args.workers, project=str(RUNS), name=f"{name}_test", exist_ok=True, verbose=False, plots=True)
    if (RUNS / f"{name}_test" / "val_batch0_pred.jpg").exists():
        shutil.copy(RUNS / f"{name}_test" / "val_batch0_pred.jpg", out / "test_predictions_example.jpg")
    p, r = float(test.box.mp), float(test.box.mr)
    n_params = round(sum(x.numel() for x in best.model.parameters()) / 1e6, 2)
    save_json({"name": name, "task": args.task, "variant": args.variant, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "map50": float(test.box.map50), "map50_95": float(test.box.map), "parameters_millions": n_params, "train_minutes": minutes, "epochs": args.epochs, "imgsz": args.imgsz, "device": str(device)}, out / "metrics.json")
    if args.task == "uc":
        rows_test, y_test, probs, classes, empty = grade_by_detection(best, args.imgsz, yolo_device)
        save_run("yolo_detect_three", f"yolov5s_weakbox_{args.variant}", "YOLO", "yolov5su.pt", rows_test, y_test, probs, classes, group=f"yolov5s_weakbox_{args.variant}", best_val_macro_f1=None, images_without_box=empty, train_minutes=minutes, parameters_millions=n_params, device=str(device))


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

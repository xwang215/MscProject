# =====================================================================================
# File / 文件: yolo_classify.py
# EN: Purpose of this file: grade UC images with YOLO networks, using the same split and training protocol
#     as the earlier classifiers. Variants: YOLO classification models (YOLO11n, YOLO11s, YOLOv8s), a YOLOv5s
#     backbone alone, with the parts of the polyp paper ("semantic"), with the head of the bowel-sound paper
#     ("listen"), and backbones pre-trained on polyp detection in colonoscopy images ("polyp").
# 中文：本文件的作用：用 YOLO 网络对 UC 图像分级，使用与之前分类模型相同的划分和训练方案。变体包括：YOLO 分类模型
#     （YOLO11n、YOLO11s、YOLOv8s）、单独的 YOLOv5s 主干、加入息肉论文部件（"semantic"）、加入肠鸣音论文网络头（"listen"），
#     以及在结肠镜息肉检测上预训练的主干（"polyp"）。
# EN: Example:  python scripts/yolo_classify.py --variant yolo11s_cls --lr 5e-4
# 中文：示例：  python scripts/yolo_classify.py --variant yolo11s_cls --lr 5e-4
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, folders, PyTorch, the Ultralytics package and the shared helpers.
# 中文：命令行参数、文件夹、PyTorch、Ultralytics 软件包和共用工具函数。
import argparse
import os

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import ClassificationModel

from common import pick_device
from metric_common import ROOT, fit_image_classifier, save_run
from semantic_yolo import YoloBackboneClassifier

# --- Block: constants / 代码块：常量 ---
# EN: Where weights are stored, the model variants, and the input scaling that YOLO models were trained with.
# 中文：权重的存放位置、模型变体，以及 YOLO 模型训练时使用的输入缩放。
WEIGHTS = ROOT / "data" / "yolo_weights"
POLYP_BEST = ROOT / "data" / "yolo_runs" / "polyp_baseline" / "weights" / "best.pt"
CLS_MODELS = {"yolo11n_cls": "yolo11n-cls.pt", "yolo11s_cls": "yolo11s-cls.pt", "yolov8s_cls": "yolov8s-cls.pt"}
BACKBONE_VARIANTS = {
    "yolov5s_plain": (False, False, False),
    "yolov5s_semantic": (False, True, False),
    "yolov5s_listen": (False, False, True),
    "yolov5s_semantic_listen": (False, True, True),
    "yolov5s_polyp_plain": (True, False, False),
    "yolov5s_polyp_semantic": (True, True, False),
}
MEAN, STD = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)


# --- Block: model builders / 代码块：模型构建 ---
# EN: Load pretrained weights into the weights folder and put a three-grade output on the model.
# 中文：把预训练权重下载到权重文件夹，并给模型换上三等级输出。
def load_yolo(filename):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    here = os.getcwd()
    os.chdir(WEIGHTS)
    model = YOLO(filename).model
    os.chdir(here)
    return model


class ClsWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out[1] if isinstance(out, tuple) else out

    def parts(self):
        head = list(self.model.model[-1].linear.parameters())
        ids = {id(p) for p in head}
        return [p for p in self.model.parameters() if id(p) not in ids], head


def build(variant):
    if variant in CLS_MODELS:
        base = load_yolo(CLS_MODELS[variant])
        ClassificationModel.reshape_outputs(base, 3)
        for p in base.parameters():
            p.requires_grad = True
        return ClsWrapper(base), CLS_MODELS[variant]
    use_polyp, semantic, listen = BACKBONE_VARIANTS[variant]
    if use_polyp:
        source, base = "Kvasir-SEG polyp detection (yolo_detect.py)", YOLO(str(POLYP_BEST)).model
    else:
        source, base = "yolov5su.pt (COCO)", load_yolo("yolov5su.pt")
    return YoloBackboneClassifier(base, 3, semantic=semantic, listen=listen), source


def main():
    # --- Block: options / 代码块：命令行参数 ---
    # EN: Which variant, which learning rate and where to run.
    # 中文：哪个变体、哪个学习率、在哪里运行。
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(CLS_MODELS) + list(BACKBONE_VARIANTS))
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda.")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)

    # --- Block: training and saving / 代码块：训练与保存 ---
    # EN: Train with the shared protocol. Two results are saved: the usual single resize, and the mean over five
    #     overlapping windows, an image version of the overlapping audio windows of the bowel-sound paper.
    # 中文：用共用方案训练。保存两种结果：通常的单次缩放，以及五个重叠窗口的平均值（相当于肠鸣音论文中重叠音频窗口的图像版本）。
    model, source = build(args.variant)
    model.to(device)
    body, head = model.parts()
    out = fit_image_classifier(model, body, head, MEAN, STD, args.lr, device, epochs=args.epochs)
    n_params = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    info = {"source": source, "lr": args.lr, "best_val_macro_f1": out["best_val_macro_f1"], "train_minutes": out["train_minutes"], "epochs_run": out["epochs_run"], "parameters_millions": n_params, "device": str(device)}
    name = f"{args.variant}_lr{args.lr:g}"
    save_run("yolo_three", name, "YOLO", args.variant, out["rows_test"], out["y_test"], out["probs"], out["classes"], group=args.variant, history=out["history"], **info)
    save_run("yolo_three", f"{name}_windows", "YOLO", args.variant, out["rows_test"], out["y_test"], out["windows"], out["classes"], group=f"{args.variant}_windows", secondary=True, **info)


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

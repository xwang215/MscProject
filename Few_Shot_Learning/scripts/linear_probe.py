# =====================================================================================
# File / 文件: linear_probe.py
# EN: Purpose of this file: a cheap second way to compare models. The pretrained network is
#     frozen (not trained); it only turns each image into a feature vector, and a simple
#     logistic regression learns the Mayo grade from those vectors. This shows how useful each
#     model's "off-the-shelf" features are, separately from fine-tuning.
# 中文：本文件的作用：一种低成本的第二种模型比较方法。预训练网络被冻结（不训练），只负责把每张图像
#     转换成特征向量，再用简单的逻辑回归从这些向量学习 Mayo 等级。它反映各模型“现成”特征的有用程度，
#     与微调结果相互独立。
# EN: Example:  python scripts/linear_probe.py --model google/vit-base-patch16-224 --name vit_base --family ViT
# 中文：示例：  python scripts/linear_probe.py --model google/vit-base-patch16-224 --name vit_base --family ViT
# EN: On a computer with an NVIDIA GPU (e.g. Google Colab) the default --device auto uses the GPU.
# 中文：在有 NVIDIA GPU 的电脑上（如 Google Colab），默认的 --device auto 会使用 GPU。
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Arrays, PyTorch, scikit-learn classifier tools, Hugging Face loaders and shared helpers.
# 中文：数组、PyTorch、scikit-learn 分类工具、Hugging Face 加载器与共用工具。
import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

from common import ROOT, build_transforms, compute_metrics, load_images, load_manifest, pick_device, save_json, set_seed


# --- Block: feature extraction / 代码块：特征提取 ---
# EN: Pass all images through the frozen backbone and keep one summary vector per image.
# 中文：让所有图像通过冻结的主干网络，每张图像保留一个汇总向量。
def features(model, cache, rows, tf):
    out = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            x = torch.stack([tf(cache[r["path"]]) for r in rows[i:i + 32]])
            o = model(pixel_values=x.to(device))
            if getattr(o, "pooler_output", None) is not None and model.config.model_type not in ("vit", "deit"):
                f = o.pooler_output.flatten(1)
            else:
                f = o.last_hidden_state[:, 0]
            out.append(f.cpu().numpy())
    return np.concatenate(out)


def main():
    # --- Block: options and data / 代码块：参数与数据 ---
    # EN: Read the options, the fixed split and the images; load the frozen backbone.
    # 中文：读取参数、固定划分和图像；加载冻结的主干网络。
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--family", default="")
    ap.add_argument("--task", choices=["three", "six"], default="three")
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda.")
    args = ap.parse_args()
    set_seed(42)
    torch.set_num_threads(2)
    rows, classes = load_manifest(args.task)
    proc = AutoImageProcessor.from_pretrained(args.model)
    _, tf = build_transforms(224, proc.image_mean, proc.image_std)
    cache = load_images(rows, 224)
    model = AutoModel.from_pretrained(args.model).eval()
    model.to(pick_device(args.device))

    # --- Block: features and labels / 代码块：特征与标签 ---
    # EN: Compute features once for every image and line them up with labels and split names.
    # 中文：为每张图像计算一次特征，并与标签和划分名称一一对应。
    x = features(model, cache, rows, tf)
    y = np.array([r["label"] for r in rows])
    s = np.array([r["split"] for r in rows])

    # --- Block: choose regularisation on validation / 代码块：在验证集上选择正则化强度 ---
    # EN: Try four strengths, train on the training set, keep the one with the best validation macro-F1.
    # 中文：尝试四种强度，在训练集上训练，保留验证集宏平均 F1 最好的一种。
    best = None
    for c in [0.001, 0.01, 0.1, 1.0]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
        clf.fit(x[s == "train"], y[s == "train"])
        f1 = compute_metrics(y[s == "val"], clf.predict(x[s == "val"]), classes, n_boot=0)["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, c, clf)

    # --- Block: test and save / 代码块：测试与保存 ---
    # EN: Score the chosen classifier once on the test set and save the metrics.
    # 中文：在测试集上对所选分类器评估一次，并保存指标。
    m = compute_metrics(y[s == "test"], best[2].predict(x[s == "test"]), classes)
    m.update({"name": args.name, "family": args.family, "model": args.model, "protocol": "linear_probe", "C": best[1], "best_val_macro_f1": best[0], "classes": classes, "feature_dim": int(x.shape[1])})
    save_json(m, ROOT / "results" / f"linear_probe_{args.task}" / args.name / "metrics.json")
    print(args.name, {k: round(m[k], 3) for k in ["accuracy", "macro_f1", "qwk"]})


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

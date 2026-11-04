# =====================================================================================
# File / 文件: metric_common.py
# EN: Purpose of this file: shared tools for the follow-up study (few-shot learning, Siamese
#     networks, DINO and YOLO): the list of backbones, a feature cache, unified saving of results,
#     and one image-classifier training loop that follows exactly the protocol of train_classifier.py,
#     so that new models stay comparable with the earlier CNNs and Vision Transformers.
# 中文：本文件的作用：后续研究（少样本学习、孪生网络、DINO 和 YOLO）的共用工具：主干网络列表、特征缓存、
#     统一的结果保存，以及一个与 train_classifier.py 方案完全相同的图像分类训练循环，
#     使新模型能够与之前的 CNN 和视觉 Transformer 直接比较。
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Standard tools, arrays, deep learning, Hugging Face loaders and the helpers of the first study.
# 中文：标准工具、数组、深度学习、Hugging Face 加载器以及第一阶段研究的工具函数。
import copy
import csv
import math
import time
import warnings

import numpy as np
import torch
from torchvision import transforms as T
from transformers import AutoImageProcessor, AutoModel

from common import ROOT, UCDataset, build_transforms, class_weights, compute_metrics, load_images, load_manifest, pick_device, save_json, set_seed

warnings.filterwarnings("ignore", message="Mean of empty slice")

# --- Block: constants / 代码块：常量 ---
# EN: Short names of the frozen backbones, the models whose token 0 is the image summary, and the cache folder.
# 中文：冻结主干网络的简称、以第 0 个词元作为图像汇总的模型类型，以及缓存文件夹。
BACKBONES = {
    "resnet50": "microsoft/resnet-50",
    "swin_tiny": "microsoft/swin-tiny-patch4-window7-224",
    "dino_vits16": "facebook/dino-vits16",
    "dino_vitb16": "facebook/dino-vitb16",
    "dinov2_small": "facebook/dinov2-small",
    "dinov2_base": "facebook/dinov2-base",
    "dino_vits16_ssl": "facebook/dino-vits16",
}
TOKEN_MODELS = {"vit", "deit", "dinov2"}
CACHE = ROOT / "data" / "feature_cache"
SSL_WEIGHTS = ROOT / "data" / "dino_ssl" / "dino_vits16_ssl.pt"


# --- Block: pooling and freezing / 代码块：池化与冻结 ---
# EN: Turn a model output into one vector per image, and unfreeze only the last blocks of a backbone.
# 中文：把模型输出变成每张图像一个向量，并只解冻主干网络的最后几个模块。
def pooled(model, x):
    out = model(pixel_values=x)
    if model.config.model_type in TOKEN_MODELS:
        tokens = out.last_hidden_state
        return tokens[:, 0], tokens[:, 1:].mean(1)
    vec = out.pooler_output.flatten(1)
    return vec, vec


def unfreeze_last_blocks(model, n):
    for p in model.parameters():
        p.requires_grad = False
    main = next(m for m in model.modules() if isinstance(m, torch.nn.ModuleList))
    blocks = list(main)[-n:]
    if hasattr(model, "layernorm"):
        blocks.append(model.layernorm)
    for block in blocks:
        for p in block.parameters():
            p.requires_grad = True
    return blocks


# --- Block: feature cache / 代码块：特征缓存 ---
# EN: Pass every UC image through a frozen backbone once and store the vectors, so that later
#     experiments on the features take seconds instead of minutes.
# 中文：让每张 UC 图像通过冻结的主干网络一次并保存向量，之后基于特征的实验只需几秒而不是几分钟。
def extract_features(name, device="auto", batch=32, threads=6):
    path = CACHE / f"{name}.npz"
    if path.exists():
        return path
    torch.set_num_threads(threads)
    dev = pick_device(device)
    rows, _ = load_manifest("six")
    proc = AutoImageProcessor.from_pretrained(BACKBONES[name])
    _, tf = build_transforms(224, proc.image_mean, proc.image_std)
    model = AutoModel.from_pretrained(BACKBONES[name]).eval()
    if name.endswith("_ssl"):
        model.load_state_dict(torch.load(SSL_WEIGHTS, map_location="cpu"))
    model.to(dev)
    cache = load_images(rows, 224)
    cls_list, mean_list, start = [], [], time.time()
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            x = torch.stack([tf(cache[r["path"]]) for r in rows[i:i + batch]]).to(dev)
            a, b = pooled(model, x)
            cls_list.append(a.cpu().numpy())
            mean_list.append(b.cpu().numpy())
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, paths=np.array([r["path"] for r in rows]), cls=np.concatenate(cls_list), mean=np.concatenate(mean_list))
    print(f"features {name}: {time.time() - start:.0f} s on {dev}", flush=True)
    return path


def load_features(name, task="three", pool="cls"):
    data = np.load(extract_features(name))
    index = {p: i for i, p in enumerate(data["paths"])}
    rows, classes = load_manifest(task)
    take = [index[r["path"]] for r in rows]
    x = data["cls"][take]
    if pool == "clsmean":
        x = np.concatenate([x, data["mean"][take]], 1)
    y = np.array([r["label"] for r in rows])
    split = np.array([r["split"] for r in rows])
    return x, y, split, rows, classes


def normalize_features(x, train_mask):
    x = x - x[train_mask].mean(0, keepdims=True)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def by_class(y, mask, n_classes=3):
    return [np.where(mask & (y == c))[0] for c in range(n_classes)]


# --- Block: saving results / 代码块：保存结果 ---
# EN: Write metrics and per-image predictions in the same format as train_classifier.py.
# 中文：以与 train_classifier.py 相同的格式写出指标和每张图像的预测。
def save_run(folder, name, family, model_id, rows_test, y_test, probs, classes, **extra):
    metrics = compute_metrics(y_test, probs.argmax(1), classes)
    metrics.update({"name": name, "family": family, "model": model_id, "task": "three", "classes": classes, **extra})
    out = ROOT / "results" / folder / name
    save_json(metrics, out / "metrics.json")
    with open(out / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred"] + [f"p_{c}" for c in classes])
        for r, t, p in zip(rows_test, y_test, probs):
            w.writerow([r["path"], classes[t], classes[int(p.argmax())]] + [round(float(v), 4) for v in p])
    print(name, {k: round(metrics[k], 3) for k in ["accuracy", "macro_f1", "qwk"]}, flush=True)
    return metrics


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --- Block: the shared training protocol / 代码块：共用的训练方案 ---
# EN: The same recipe as the first study: at most 8 epochs, patience 3, AdamW with a 10x faster head,
#     one warm-up epoch plus cosine decay, class-weighted cross-entropy with label smoothing 0.1,
#     gradient clipping at 1.0, and selection of the best epoch by validation macro-F1.
# 中文：与第一阶段相同的方案：最多 8 轮、耐心 3、分类头学习率为 10 倍的 AdamW、一轮预热加余弦衰减、
#     带标签平滑 0.1 的类别加权交叉熵、梯度裁剪 1.0，并按验证集宏平均 F1 选择最佳轮次。
def predict_probs(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    return np.concatenate(probs)


def window_probs(model, rows, cache, size, mean, std, device):
    norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    five = T.FiveCrop(size)
    model.eval()
    out = []
    with torch.no_grad():
        for r in rows:
            x = torch.stack([norm(c) for c in five(cache[r["path"]])]).to(device)
            out.append(torch.softmax(model(x), 1).mean(0).cpu().numpy())
    return np.stack(out)


def fit_image_classifier(model, body_params, head_params, mean, std, lr, device, task="three", epochs=8, patience=3, batch_size=16, image_size=224, seed=42):
    set_seed(seed)
    rows, classes = load_manifest(task)
    split = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    cache = load_images(rows, image_size + 32)
    t_train, t_eval = build_transforms(image_size, mean, std)
    train = torch.utils.data.DataLoader(UCDataset(split["train"], cache, t_train), batch_size=batch_size, shuffle=True)
    val = torch.utils.data.DataLoader(UCDataset(split["val"], cache, t_eval), batch_size=32)
    test = torch.utils.data.DataLoader(UCDataset(split["test"], cache, t_eval), batch_size=32)
    opt = torch.optim.AdamW([{"params": body_params, "lr": lr}, {"params": head_params, "lr": lr * 10}], weight_decay=0.05)
    steps, warm = epochs * len(train), len(train)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    weights = class_weights([r["label"] for r in split["train"]], len(classes)).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    y_val = np.array([r["label"] for r in split["val"]])
    best, best_f1, wait, history, start = None, -1.0, 0, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in train:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(body_params + head_params, 1.0)
            opt.step()
            sched.step()
            total, seen = total + loss.item() * len(y), seen + len(y)
        m = compute_metrics(y_val, predict_probs(model, val, device).argmax(1), classes, n_boot=0)
        history.append({"epoch": epoch, "train_loss": round(total / seen, 4), "val_acc": round(m["accuracy"], 4), "val_macro_f1": round(m["macro_f1"], 4), "val_qwk": round(m["qwk"], 4), "minutes": round((time.time() - start) / 60, 2)})
        print(history[-1], flush=True)
        if m["macro_f1"] > best_f1:
            best_f1, best, wait = m["macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best)
    y_test = np.array([r["label"] for r in split["test"]])
    return {"rows_test": split["test"], "y_test": y_test, "probs": predict_probs(model, test, device), "windows": window_probs(model, split["test"], cache, image_size, mean, std, device),
            "classes": classes, "history": history, "best_val_macro_f1": best_f1, "train_minutes": round((time.time() - start) / 60, 2), "epochs_run": len(history)}

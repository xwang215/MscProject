# =====================================================================================
# File / 文件: dino_study.py
# EN: Purpose of this file: everything about DINO (self-distillation with no labels), in four modes.
#       probe     - frozen DINO / DINOv2 features with logistic regression, kNN and nearest centroid;
#       finetune  - train only the last blocks of a DINO backbone with the shared protocol (GPU);
#       ssl       - continue DINO self-supervised training on endoscopy images without labels (GPU);
#       attention - figure of where the DINO model looks in one image per grade.
# 中文：本文件的作用：与 DINO（无标签自蒸馏）有关的全部实验，分四种模式。
#       probe     —— 冻结的 DINO / DINOv2 特征，配合逻辑回归、kNN 和最近质心；
#       finetune  —— 用共用方案只训练 DINO 主干的最后几个模块（需要 GPU）；
#       ssl       —— 在不用标签的内镜图像上继续进行 DINO 自监督训练（需要 GPU）；
#       attention —— 绘制 DINO 模型在每个等级一张图像中关注位置的图。
# EN: Example:  python scripts/dino_study.py --mode probe
# 中文：示例：  python scripts/dino_study.py --mode probe
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, tables, arrays, plotting, PyTorch, scikit-learn and the shared helpers.
# 中文：命令行参数、表格、数组、作图、PyTorch、scikit-learn 和共用工具函数。
import argparse
import copy
import csv
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from transformers import AutoImageProcessor, AutoModel

from common import build_transforms, compute_metrics, load_images, load_manifest, pick_device, set_seed
from metric_common import BACKBONES, ROOT, SSL_WEIGHTS, extract_features, fit_image_classifier, load_features, normalize_features, pooled, save_run, unfreeze_last_blocks, write_table

# --- Block: constants / 代码块：常量 ---
# EN: The DINO family compared here.
# 中文：这里比较的 DINO 系列模型。
DINO_MODELS = ["dino_vits16", "dino_vitb16", "dinov2_small", "dinov2_base"]


def f1_of(y, pred):
    return compute_metrics(y, pred, ["1", "2", "3"], n_boot=0)["macro_f1"]


# --- Block: mode probe / 代码块：probe 模式 ---
# EN: Three simple classifiers on frozen features; all settings are chosen on the validation set.
# 中文：冻结特征上的三个简单分类器；所有设置都在验证集上选择。
def run_probe(name, pool):
    x_raw, y, split, rows, classes = load_features(name, pool=pool)
    tr, va, te = split == "train", split == "val", split == "test"
    rows_test = [r for r, s in zip(rows, split) if s == "test"]
    tag = f"{name}_{pool}"
    model_id = BACKBONES[name]
    best = None
    for c in [0.001, 0.01, 0.1, 1.0]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000)).fit(x_raw[tr], y[tr])
        f1 = f1_of(y[va], clf.predict(x_raw[va]))
        if best is None or f1 > best[0]:
            best = (f1, c, clf)
    save_run("dino_three", f"{tag}_logreg", "DINO", model_id, rows_test, y[te], best[2].predict_proba(x_raw[te]), classes, method="logreg", C=best[1], best_val_macro_f1=best[0], group=f"{tag}_logreg", feature_dim=int(x_raw.shape[1]))
    if pool != "cls":
        return
    x = normalize_features(x_raw, tr)
    centres = np.stack([x[tr][y[tr] == c].mean(0) for c in range(3)])
    prob = lambda z: np.exp(-10 * ((z[:, None] - centres[None]) ** 2).sum(-1))
    norm = lambda p: p / p.sum(1, keepdims=True)
    save_run("dino_three", f"{tag}_centroid", "DINO", model_id, rows_test, y[te], norm(prob(x[te])), classes, method="centroid", best_val_macro_f1=f1_of(y[va], prob(x[va]).argmax(1)), group=f"{tag}_centroid")
    sims_val, sims_test = x[va] @ x[tr].T, x[te] @ x[tr].T
    votes = lambda s, k: np.stack([(y[tr][np.argsort(-s, 1)[:, :k]] == c).mean(1) for c in range(3)], 1)
    k_best = max([1, 3, 5, 9, 15, 25], key=lambda k: f1_of(y[va], votes(sims_val, k).argmax(1)))
    save_run("dino_three", f"{tag}_knn", "DINO", model_id, rows_test, y[te], votes(sims_test, k_best), classes, method=f"knn_k{k_best}", best_val_macro_f1=f1_of(y[va], votes(sims_val, k_best).argmax(1)), group=f"{tag}_knn")


# --- Block: mode finetune / 代码块：finetune 模式 ---
# EN: In the first study, fully fine-tuning DINOv2 was unstable. Here only the last blocks learn,
#     with the same protocol as the other classifiers.
# 中文：第一阶段中完整微调 DINOv2 并不稳定。这里只训练最后几个模块，并使用与其他分类模型相同的方案。
class DinoClassifier(nn.Module):
    def __init__(self, name, unfreeze):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(BACKBONES[name])
        unfreeze_last_blocks(self.backbone, unfreeze)
        self.head = nn.Linear(self.backbone.config.hidden_size, 3)

    def forward(self, x):
        return self.head(pooled(self.backbone, x)[0])


def run_finetune(args):
    device = pick_device(args.device)
    proc = AutoImageProcessor.from_pretrained(BACKBONES[args.model])
    model = DinoClassifier(args.model, args.unfreeze).to(device)
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    out = fit_image_classifier(model, body, list(model.head.parameters()), proc.image_mean, proc.image_std, args.lr, device, epochs=args.epochs)
    group = f"{args.model}_ft{args.unfreeze}"
    save_run("dino_three", f"{group}_lr{args.lr:g}", "DINO", BACKBONES[args.model], out["rows_test"], out["y_test"], out["probs"], out["classes"], group=group, method=f"finetune_last_{args.unfreeze}", lr=args.lr, best_val_macro_f1=out["best_val_macro_f1"], train_minutes=out["train_minutes"], epochs_run=out["epochs_run"], device=str(device), history=out["history"])


# --- Block: mode ssl / 代码块：ssl 模式 ---
# EN: A compact version of DINO (Caron et al., 2021): a student and a slowly following teacher see different
#     crops of the same unlabelled image, and the student learns to match the teacher. Only training images
#     are used: HyperKvasir validation/test images and their Kvasir-VQA near-copies stay out.
# 中文：DINO（Caron 等，2021）的精简实现：学生网络和缓慢跟随的教师网络看到同一张无标签图像的不同裁剪，学生学习匹配教师。
#     只使用训练图像：HyperKvasir 的验证/测试图像及其在 Kvasir-VQA 中的近似副本都被排除。
class DinoHead(nn.Module):
    def __init__(self, dim, out=4096, hidden=1024, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, bottleneck))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, out, bias=False))

    def forward(self, x):
        return self.last(F.normalize(self.mlp(x), dim=-1))


class MultiCrop(torch.utils.data.Dataset):
    def __init__(self, images, n_local, mean, std):
        self.images = images
        self.n_local = n_local
        common = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(brightness=0.1, contrast=0.1), T.ToTensor(), T.Normalize(mean, std)]
        self.big = T.Compose([T.RandomResizedCrop(224, scale=(0.4, 1.0))] + common)
        self.small = T.Compose([T.RandomResizedCrop(96, scale=(0.05, 0.4))] + common)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        return [self.big(im), self.big(im)] + [self.small(im) for _ in range(self.n_local)]


def ssl_images():
    rows, _ = load_manifest("six")
    out = [{"path": r["path"]} for r in rows if r["split"] == "train"]
    with open(ROOT / "data" / "processed" / "kvasir_vqa_uc_qa.csv", encoding="utf-8") as f:
        out += [{"path": p} for p in sorted({r["path"] for r in csv.DictReader(f)})]
    return out


def run_ssl(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    model_id = BACKBONES["dino_vits16"]
    proc = AutoImageProcessor.from_pretrained(model_id)
    rows = ssl_images()
    cache = load_images(rows, 256)
    data = MultiCrop([cache[r["path"]] for r in rows], args.n_local, proc.image_mean, proc.image_std)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2 if device.type == "cuda" else 0)
    s_body = AutoModel.from_pretrained(model_id).to(device)
    s_head = DinoHead(s_body.config.hidden_size).to(device)
    t_body, t_head = copy.deepcopy(s_body).eval(), copy.deepcopy(s_head).eval()
    for p in list(t_body.parameters()) + list(t_head.parameters()):
        p.requires_grad = False
    opt = torch.optim.AdamW([{"params": s_body.parameters(), "lr": args.lr}, {"params": s_head.parameters(), "lr": args.lr * 10}], weight_decay=0.04)
    center = torch.zeros(1, 4096, device=device)
    total_steps, step, history, start = args.epochs * len(loader), 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        s_body.train()
        losses = []
        for views in loader:
            views = [v.to(device) for v in views]
            with torch.no_grad():
                t_out = [t_head(pooled(t_body, v)[0]) for v in views[:2]]
            s_out = [s_head(s_body(pixel_values=v, interpolate_pos_encoding=True).last_hidden_state[:, 0]) for v in views]
            targets = [torch.softmax((t - center) / 0.04, 1) for t in t_out]
            loss, pairs = 0.0, 0
            for i, target in enumerate(targets):
                for j, out in enumerate(s_out):
                    if i != j:
                        loss, pairs = loss - (target * F.log_softmax(out / 0.1, 1)).sum(1).mean(), pairs + 1
            loss = loss / pairs
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(s_body.parameters()) + list(s_head.parameters()), 3.0)
            opt.step()
            momentum = 1 - 0.004 * (math.cos(math.pi * step / total_steps) + 1) / 2
            with torch.no_grad():
                for a, b in zip(list(t_body.parameters()) + list(t_head.parameters()), list(s_body.parameters()) + list(s_head.parameters())):
                    a.mul_(momentum).add_(b.detach(), alpha=1 - momentum)
                center = 0.9 * center + 0.1 * torch.cat(t_out).mean(0, keepdim=True)
            losses.append(loss.item())
            step += 1
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "minutes": round((time.time() - start) / 60, 2)})
        print(history[-1], flush=True)
    SSL_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t_body.state_dict(), SSL_WEIGHTS)
    write_table(ROOT / "results" / "dino_three" / "ssl_history.csv", history)
    extract_features("dino_vits16_ssl", device=args.device)
    run_probe("dino_vits16_ssl", "cls")


# --- Block: mode attention / 代码块：attention 模式 ---
# EN: DINO's class token attention often highlights meaningful regions without any labels.
#     The figure uses training images only, and darkens the parts that receive little attention.
# 中文：即使没有标签，DINO 类别词元的注意力也常常突出有意义的区域。
#     该图只使用训练图像，并把注意力较低的部分调暗。
def run_attention():
    model_id = BACKBONES["dino_vits16"]
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, attn_implementation="eager").eval()
    _, tf = build_transforms(224, proc.image_mean, proc.image_std)
    rows, classes = load_manifest("three")
    picks = [next(r for r in rows if r["split"] == "train" and r["label"] == c) for c in range(3)]
    cache = load_images(picks, 224)
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.6), facecolor="#fcfcfb")
    for col, r in enumerate(picks):
        with torch.no_grad():
            out = model(pixel_values=tf(cache[r["path"]]).unsqueeze(0), output_attentions=True)
        att = out.attentions[-1][0, :, 0, 1:].mean(0).reshape(14, 14)
        att = F.interpolate(att[None, None], size=(224, 224), mode="bilinear")[0, 0].numpy()
        att = (att - att.min()) / (att.max() - att.min())
        img = np.asarray(cache[r["path"]], dtype=np.float32) / 255
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"Mayo {classes[col]}", color="#0b0b0b", fontsize=11)
        axes[1, col].imshow(img * (0.2 + 0.8 * att[..., None]))
    for ax in axes.ravel():
        ax.axis("off")
    fig.text(0.5, 0.01, "Top: training image. Bottom: same image, darker where DINO ViT-S/16 pays less attention.", ha="center", color="#52514e", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ROOT / "results" / "dino_attention_examples.png", dpi=150)


def main():
    # --- Block: options / 代码块：命令行参数 ---
    # EN: The mode plus the settings used by each mode.
    # 中文：模式以及各模式使用的设置。
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "finetune", "ssl", "attention"], required=True)
    ap.add_argument("--model", default="dinov2_small", choices=DINO_MODELS)
    ap.add_argument("--unfreeze", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-local", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda.")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    # --- Block: dispatch / 代码块：分派 ---
    # EN: Run the selected mode.
    # 中文：运行选定的模式。
    if args.mode == "probe":
        for name in DINO_MODELS:
            for pool in ["cls", "clsmean"]:
                run_probe(name, pool)
    elif args.mode == "finetune":
        run_finetune(args)
    elif args.mode == "ssl":
        run_ssl(args)
    else:
        run_attention()


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

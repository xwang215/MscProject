# =====================================================================================
# File / 文件: metric_e2e.py
# EN: Purpose of this file: end-to-end versions of the few-shot and Siamese ideas. Instead of keeping the
#     backbone frozen, the last block(s) are trained on endoscopy images with augmentation. "protonet" learns
#     from class prototypes inside each batch; "siamese" learns from all image pairs with the ordinal
#     contrastive loss. Needs a GPU in practice (use the Colab notebook).
# 中文：本文件的作用：少样本和孪生思路的端到端版本。主干网络不再完全冻结，而是用带增强的内镜图像训练其最后的模块。
#     "protonet" 从每批数据内的类别原型学习；"siamese" 用有序对比损失从所有图像对学习。实际上需要 GPU（请使用 Colab 笔记本）。
# EN: Example:  python scripts/metric_e2e.py --method protonet --backbone dinov2_small --unfreeze 2
# 中文：示例：  python scripts/metric_e2e.py --method protonet --backbone dinov2_small --unfreeze 2
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, arrays, PyTorch, Hugging Face loaders and the shared helpers.
# 中文：命令行参数、数组、PyTorch、Hugging Face 加载器和共用工具函数。
import argparse
import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModel

from common import build_transforms, compute_metrics, load_images, load_manifest, pick_device, set_seed
from metric_common import BACKBONES, pooled, save_run, unfreeze_last_blocks


# --- Block: the embedding network / 代码块：嵌入网络 ---
# EN: A partly trainable backbone followed by a small head; embeddings have length 1.
# 中文：部分可训练的主干网络加一个小型网络头；嵌入的长度为 1。
class Embedder(nn.Module):
    def __init__(self, backbone, unfreeze):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(BACKBONES[backbone])
        self.blocks = unfreeze_last_blocks(self.backbone, unfreeze)
        with torch.no_grad():
            dim = pooled(self.backbone.eval(), torch.zeros(1, 3, 224, 224))[0].shape[1]
        self.head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 128))

    def training_mode(self):
        self.eval()
        self.head.train()
        for block in self.blocks:
            block.train()

    def forward(self, x):
        return F.normalize(self.head(pooled(self.backbone, x)[0]), dim=1)


# --- Block: the two losses / 代码块：两种损失 ---
# EN: Batches hold m images of each grade in a known order, which makes both losses short.
# 中文：每批按已知顺序包含每个等级 m 张图像，因此两种损失都很简短。
def squared_distances(a, b):
    return ((a[:, None] - b[None]) ** 2).sum(-1)


def proto_loss(z, m, device):
    half = m // 2
    protos = torch.stack([z[c * m:c * m + half].mean(0) for c in range(3)])
    query = torch.cat([z[c * m + half:(c + 1) * m] for c in range(3)])
    target = torch.arange(3, device=device).repeat_interleave(m - half)
    return F.cross_entropy(-10 * squared_distances(query, protos), target)


def siamese_loss(z, y):
    d2 = squared_distances(z, z)
    d = (d2 + 1e-8).sqrt()
    gap = (y[:, None] - y[None]).abs().float()
    same = gap == 0
    off = ~torch.eye(len(y), dtype=torch.bool, device=y.device)
    return (same * d2 + (~same) * F.relu(0.7 * gap - d) ** 2)[off].mean()


# --- Block: embedding and prediction / 代码块：嵌入与预测 ---
# EN: Embed a whole split with the evaluation transform and classify by the nearest training prototype.
# 中文：用评估变换嵌入整个划分，并按最近的训练原型分类。
def embed(model, rows, cache, tf, device, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            out.append(model(torch.stack([tf(cache[r["path"]]) for r in rows[i:i + batch]]).to(device)).cpu())
    return torch.cat(out)


def proto_probs(z_train, y_train, z):
    protos = torch.stack([z_train[y_train == c].mean(0) for c in range(3)])
    return torch.softmax(-10 * squared_distances(z, protos), 1).numpy()


def main():
    # --- Block: options and data / 代码块：参数与数据 ---
    # EN: Method, backbone, number of unfrozen blocks and training settings; then the fixed split.
    # 中文：方法、主干网络、解冻模块数和训练设置；然后读取固定划分。
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["protonet", "siamese"], required=True)
    ap.add_argument("--backbone", default="dinov2_small", choices=[k for k in BACKBONES if not k.endswith("_ssl")])
    ap.add_argument("--unfreeze", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    rows, classes = load_manifest("three")
    split = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    labels = {s: torch.tensor([r["label"] for r in split[s]]) for s in split}
    groups = [[r for r in split["train"] if r["label"] == c] for c in range(3)]
    proc = AutoImageProcessor.from_pretrained(BACKBONES[args.backbone])
    t_train, t_eval = build_transforms(224, proc.image_mean, proc.image_std)
    cache = load_images(rows, 256)

    # --- Block: model and optimizer / 代码块：模型与优化器 ---
    # EN: Only unfrozen blocks and the new head receive updates; the head learns 50 times faster.
    # 中文：只有解冻的模块和新的网络头会更新；网络头的学习速度是 50 倍。
    model = Embedder(args.backbone, args.unfreeze).to(device)
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": model.head.parameters(), "lr": args.lr * 50}], weight_decay=0.05)
    target = torch.arange(3, device=device).repeat_interleave(args.per_class)
    steps = max(1, len(split["train"]) // (3 * args.per_class))

    # --- Block: training loop / 代码块：训练循环 ---
    # EN: After each epoch the prototypes are rebuilt from all training images and scored on the validation set.
    # 中文：每轮结束后，用全部训练图像重建原型，并在验证集上评分。
    best, best_f1, wait, history, start = None, -1.0, 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for _ in range(steps):
            model.training_mode()
            picks = [r for g in groups for r in rng.choice(g, size=args.per_class, replace=False)]
            z = model(torch.stack([t_train(cache[r["path"]]) for r in picks]).to(device))
            loss = proto_loss(z, args.per_class, device) if args.method == "protonet" else siamese_loss(z, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(body + list(model.head.parameters()), 1.0)
            opt.step()
            total += loss.item()
        z_train = embed(model, split["train"], cache, t_eval, device)
        probs = proto_probs(z_train, labels["train"], embed(model, split["val"], cache, t_eval, device))
        m = compute_metrics(labels["val"].numpy(), probs.argmax(1), classes, n_boot=0)
        history.append({"epoch": epoch, "loss": round(total / steps, 4), "val_acc": round(m["accuracy"], 4), "val_macro_f1": round(m["macro_f1"], 4), "minutes": round((time.time() - start) / 60, 2)})
        print(history[-1], flush=True)
        if m["macro_f1"] > best_f1:
            best_f1, best, wait = m["macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break

    # --- Block: test evaluation / 代码块：测试评估 ---
    # EN: Restore the best epoch and predict the 156 test images once.
    # 中文：恢复最佳轮次，并对 156 张测试图像预测一次。
    model.load_state_dict(best)
    z_train = embed(model, split["train"], cache, t_eval, device)
    probs = proto_probs(z_train, labels["train"], embed(model, split["test"], cache, t_eval, device))
    name = f"{args.backbone}_{args.method}_e2e{args.unfreeze}"
    family = "Few-shot" if args.method == "protonet" else "Siamese"
    save_run("metric_e2e_three", name, family, BACKBONES[args.backbone], split["test"], labels["test"].numpy(), probs, classes, group=name, method=args.method, best_val_macro_f1=best_f1, epochs_run=len(history), train_minutes=round((time.time() - start) / 60, 2), device=str(device), history=history, settings=vars(args))


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

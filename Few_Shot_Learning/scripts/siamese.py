# =====================================================================================
# File / 文件: siamese.py
# EN: Purpose of this file: a Siamese neural network on frozen backbone features. Two images pass through
#     the same small network; the loss pulls images of the same Mayo grade together and pushes different
#     grades apart. Three losses are compared: contrastive, triplet, and an ordinal contrastive loss whose
#     margin grows with the distance between grades (grade 1 vs 3 must be further apart than 1 vs 2).
#     New images are classified by the nearest grade prototype or by k-nearest neighbours.
# 中文：本文件的作用：在冻结主干特征上构建孪生神经网络。两张图像通过同一个小型网络；损失函数使相同 Mayo 等级的
#     图像靠近、不同等级的图像分开。比较三种损失：对比损失、三元组损失，以及边距随等级差增大的有序对比损失
#     （1 级与 3 级的距离必须大于 1 级与 2 级）。新图像按最近的等级原型或 k 近邻分类。
# EN: Example:  python scripts/siamese.py --backbones dinov2_small --losses ordinal
# 中文：示例：  python scripts/siamese.py --backbones dinov2_small --losses ordinal
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, tables, arrays, PyTorch and the shared helpers.
# 中文：命令行参数、表格、数组、PyTorch 和共用工具函数。
import argparse
import copy
import csv

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import compute_metrics, set_seed
from metric_common import BACKBONES, ROOT, by_class, load_features, normalize_features, save_run


# --- Block: the twin network / 代码块：孪生网络 ---
# EN: The same weights process both images; outputs have length 1, so distances lie between 0 and 2.
# 中文：两张图像由同一组权重处理；输出长度为 1，因此距离在 0 到 2 之间。
class SiameseHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


# --- Block: pair sampling and losses / 代码块：图像对采样与损失函数 ---
# EN: Each sample has an anchor, a positive of the same grade and a negative of another grade.
# 中文：每个样本包含一个锚点、一个相同等级的正样本和一个不同等级的负样本。
def sample_triplets(groups, batch, rng):
    classes = rng.integers(0, 3, batch)
    others = (classes + rng.integers(1, 3, batch)) % 3
    a = np.array([rng.choice(groups[c]) for c in classes])
    p = np.array([rng.choice(groups[c]) for c in classes])
    n = np.array([rng.choice(groups[c]) for c in others])
    return a, p, n, torch.tensor(np.abs(classes - others), dtype=torch.float32)


def pair_loss(kind, za, zp, zn, grade_gap):
    dp, dn = (za - zp).norm(dim=1), (za - zn).norm(dim=1)
    if kind == "triplet":
        return F.relu(dp - dn + 0.3).mean()
    margin = 0.7 * grade_gap if kind == "ordinal" else torch.ones_like(grade_gap)
    return (dp ** 2 + F.relu(margin - dn) ** 2).mean()


def conflict_paths():
    out = set()
    with open(ROOT / "data" / "processed" / "similar_pairs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["grade_a"] != r["grade_b"]:
                out.update([r["a"], r["b"]])
    return out


# --- Block: classifying with the embedding / 代码块：用嵌入进行分类 ---
# EN: The network only learns distances; these two rules turn distances into grades.
# 中文：网络只学习距离；下面两条规则把距离变成等级。
def proto_probs(z_train, y_train, z):
    protos = torch.stack([z_train[y_train == c].mean(0) for c in range(3)])
    return torch.softmax(-torch.cdist(z, protos) ** 2 / 0.1, 1).numpy()


def knn_probs(z_train, y_train, z, k):
    idx = torch.cdist(z, z_train).topk(k, largest=False).indices
    votes = F.one_hot(y_train[idx], 3).float().sum(1)
    return (votes / k).numpy()


def f1_of(y, probs):
    return compute_metrics(y, probs.argmax(1), ["1", "2", "3"], n_boot=0)["macro_f1"]


def train(kind, x, y, groups, val_idx, train_idx, epochs, seed):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    net = SiameseHead(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_f1, history = None, -1.0, []
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for _ in range(40):
            a, p, n, gap = sample_triplets(groups, 64, rng)
            loss = pair_loss(kind, net(x[a]), net(x[p]), net(x[n]), gap)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        net.eval()
        with torch.no_grad():
            f1 = f1_of(y[val_idx].numpy(), proto_probs(net(x[train_idx]), y[train_idx], net(x[val_idx])))
        history.append({"epoch": epoch, "loss": round(total / 40, 4), "val_macro_f1": round(f1, 4)})
        if f1 > best_f1:
            best_f1, best = f1, copy.deepcopy(net.state_dict())
    net.load_state_dict(best)
    return net.eval(), best_f1, history


def main():
    # --- Block: options / 代码块：命令行参数 ---
    # EN: Backbones, losses, length of training and the optional removal of conflicting images.
    # 中文：主干网络、损失函数、训练长度，以及是否移除标签冲突的图像。
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["resnet50", "swin_tiny", "dino_vits16", "dinov2_small"], choices=list(BACKBONES))
    ap.add_argument("--losses", nargs="+", default=["contrastive", "triplet", "ordinal"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    conflicts = conflict_paths()

    # --- Block: experiments / 代码块：实验 ---
    # EN: Every backbone with every loss, once on all training images and once without the images
    #     from conflicting near-duplicate pairs. The rule (prototype or kNN) is chosen on validation data.
    # 中文：每个主干网络与每种损失组合，一次使用全部训练图像，一次去掉等级冲突的近似重复图像。
    #     分类规则（原型或 kNN）在验证集上选择。
    for backbone in args.backbones:
        x_raw, y_np, split, rows, classes = load_features(backbone)
        x = torch.tensor(normalize_features(x_raw, split == "train"))
        y = torch.tensor(y_np)
        val_idx, test_idx = np.where(split == "val")[0], np.where(split == "test")[0]
        rows_test = [rows[i] for i in test_idx]
        keep = np.array([r["path"] not in conflicts for r in rows])
        for kind in args.losses:
            for suffix, mask in [("", split == "train"), ("_noconflict", (split == "train") & keep)]:
                train_idx = np.where(mask)[0]
                net, val_f1, history = train(kind, x, y, by_class(y_np, mask), val_idx, train_idx, args.epochs, args.seed)
                with torch.no_grad():
                    z_tr, z_val, z_te = net(x[train_idx]), net(x[val_idx]), net(x[test_idx])
                k_best = max([1, 3, 5, 9, 15, 25], key=lambda k: f1_of(y_np[val_idx], knn_probs(z_tr, y[train_idx], z_val, k)))
                name = f"{backbone}_{kind}{suffix}"
                extra = {"loss": kind, "group": name, "n_train": len(train_idx), "history": history}
                save_run("siamese_three", f"{name}_proto", "Siamese", BACKBONES[backbone], rows_test, y_np[test_idx], proto_probs(z_tr, y[train_idx], z_te), classes, best_val_macro_f1=f1_of(y_np[val_idx], proto_probs(z_tr, y[train_idx], z_val)), rule="prototype", **extra)
                save_run("siamese_three", f"{name}_knn", "Siamese", BACKBONES[backbone], rows_test, y_np[test_idx], knn_probs(z_tr, y[train_idx], z_te, k_best), classes, best_val_macro_f1=f1_of(y_np[val_idx], knn_probs(z_tr, y[train_idx], z_val, k_best)), rule=f"knn_k{k_best}", **extra)


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

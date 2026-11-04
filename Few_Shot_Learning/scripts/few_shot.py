# =====================================================================================
# File / 文件: few_shot.py
# EN: Purpose of this file: few-shot learning on frozen backbone features. For each number of labelled
#     images per grade (K = 1, 3, 5, ...) it repeatedly draws a small "support set" from the training
#     images and predicts the same 156 test images. Methods: nearest centroid and logistic regression
#     (use only the K labels), and Prototypical, Matching and Relation networks (small heads trained
#     in episodes on the training images). It also runs a 5-fold group cross-validation.
# 中文：本文件的作用：在冻结主干特征上做少样本学习。对每个等级的标注图像数（K = 1、3、5……），反复从训练
#     图像中抽取一个小的"支持集"，并预测同样的 156 张测试图像。方法包括：最近质心和逻辑回归（只使用这 K 个标注），
#     以及原型网络、匹配网络和关系网络（用训练图像按任务片段训练的小型网络头）。另外还运行 5 折按组交叉验证。
# EN: Example:  python scripts/few_shot.py --backbones dinov2_small swin_tiny
# 中文：示例：  python scripts/few_shot.py --backbones dinov2_small swin_tiny
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Options, arrays, PyTorch, scikit-learn tools and the shared helpers.
# 中文：命令行参数、数组、PyTorch、scikit-learn 工具和共用工具函数。
import argparse
import copy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F

from common import compute_metrics, set_seed
from metric_common import BACKBONES, ROOT, by_class, load_features, normalize_features, save_run, write_table

# --- Block: constants / 代码块：常量 ---
# EN: Methods that train a small head; K = 0 stands for "all training images".
# 中文：需要训练小型网络头的方法；K = 0 表示"全部训练图像"。
HEAD_METHODS = ["protonet", "matching", "relation"]
ALL = 0


# --- Block: the small network head / 代码块：小型网络头 ---
# EN: A two-layer embedding used by all three meta-learning methods; the Relation network adds a scorer.
# 中文：三种元学习方法共用的两层嵌入网络；关系网络另外增加一个打分器。
class Head(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128))
        self.relation = nn.Sequential(nn.Linear(256, 128), nn.LeakyReLU(0.1), nn.Linear(128, 1))


def class_means(z, y, n=3):
    return torch.stack([z[y == c].mean(0) for c in range(n)])


def scores(method, head, xs, ys, xq):
    if method == "centroid":
        return -10 * torch.cdist(xq, class_means(xs, ys)) ** 2
    zs, zq = head.embed(xs), head.embed(xq)
    if method == "protonet":
        return -torch.cdist(zq, class_means(zs, ys)) ** 2
    if method == "matching":
        att = torch.softmax(10 * F.normalize(zq, dim=1) @ F.normalize(zs, dim=1).T, 1)
        return torch.log(torch.stack([att[:, ys == c].sum(1) for c in range(3)], 1) + 1e-8)
    protos = F.normalize(class_means(zs, ys), dim=1)
    zq = F.normalize(zq, dim=1)
    pairs = torch.cat([zq.unsqueeze(1).expand(-1, 3, -1), protos.unsqueeze(0).expand(len(zq), -1, -1)], 2)
    return head.relation(pairs).squeeze(-1)


def draw_support(groups, k, rng):
    if k == ALL:
        return np.concatenate(groups)
    return np.concatenate([rng.choice(g, size=k, replace=False) for g in groups])


def macro_f1(y_true, logits):
    return compute_metrics(y_true, logits.argmax(1), ["1", "2", "3"], n_boot=0)


# --- Block: episodic meta-training / 代码块：按任务片段的元训练 ---
# EN: Each episode imitates a small test: K support and 10 query images per grade from the training set.
#     The head is kept at the step with the best validation macro-F1.
# 中文：每个任务片段模拟一次小测试：从训练集中每个等级抽 K 张支持图像和 10 张查询图像。
#     保留验证集宏平均 F1 最好时的网络头。
def meta_train(method, x, y, groups, val_idx, k, episodes, seed):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    head = Head(x.shape[1])
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    train_k = 20 if k == ALL else k
    best, best_f1 = None, -1.0
    for step in range(1, episodes + 1):
        head.train()
        support, query = [], []
        for g in groups:
            picked = rng.choice(g, size=min(train_k + 10, len(g)), replace=False)
            support.append(picked[:train_k])
            query.append(picked[train_k:])
        s, q = np.concatenate(support), np.concatenate(query)
        loss = F.cross_entropy(scores(method, head, x[s], y[s], x[q]), y[q])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            head.eval()
            with torch.no_grad():
                f1s = []
                for _ in range(5):
                    s = draw_support(groups, k, rng)
                    f1s.append(macro_f1(y[val_idx].numpy(), scores(method, head, x[s], y[s], x[val_idx]).numpy())["macro_f1"])
            if np.mean(f1s) > best_f1:
                best_f1, best = float(np.mean(f1s)), copy.deepcopy(head.state_dict())
    head.load_state_dict(best)
    return head.eval(), best_f1


# --- Block: evaluation over repeated support draws / 代码块：多次抽取支持集的评估 ---
# EN: The result of few-shot learning depends on which images were drawn, so the mean and the
#     standard deviation over many draws are reported.
# 中文：少样本学习的结果取决于抽到了哪些图像，因此报告多次抽取的均值和标准差。
def summarize(records, backbone, method, k):
    row = {"backbone": backbone, "method": method, "shot": "all" if k == ALL else k, "draws": len(records)}
    for key in ["accuracy", "macro_f1", "qwk"]:
        values = [r[key] for r in records]
        row[f"{key}_mean"], row[f"{key}_sd"] = round(float(np.mean(values)), 4), round(float(np.std(values)), 4)
    return row


def evaluate_head(method, head, x, y, groups, test_idx, k, draws, seed):
    rng = np.random.default_rng(seed + 1000)
    records, probs = [], None
    with torch.no_grad():
        for _ in range(1 if k == ALL else draws):
            s = draw_support(groups, k, rng)
            logits = scores(method, head, x[s], y[s], x[test_idx])
            probs = torch.softmax(logits, 1).numpy()
            records.append(macro_f1(y[test_idx].numpy(), probs))
    return records, probs


def evaluate_logreg(x, y, groups, val_idx, test_idx, k, draws, seed):
    rng = np.random.default_rng(seed + 1000)
    records = []
    x_np, y_np = x.numpy(), y.numpy()
    for _ in range(1 if k == ALL else draws):
        s = draw_support(groups, k, rng)
        fits = [LogisticRegression(C=c, class_weight="balanced", max_iter=2000).fit(x_np[s], y_np[s]) for c in [1, 10, 100]]
        best = max(fits, key=lambda m: macro_f1(y_np[val_idx], m.predict_proba(x_np[val_idx]))["macro_f1"])
        records.append(macro_f1(y_np[test_idx], best.predict_proba(x_np[test_idx])))
    return records


# --- Block: strict few-shot test / 代码块：严格的少样本测试 ---
# EN: The heads above learned from episodes over ALL training labels, and only their test-time support set is small.
#     This test is stricter: a prototypical head may train only on the K labelled images per grade that exist in the run.
# 中文：上面的网络头是从覆盖全部训练标签的任务片段中学习的，只有测试时的支持集很小。
#     这里的测试更严格：原型网络头在每次运行中只能用存在的每等级 K 张标注图像训练。
def strict_protonet(x, y, groups, test_idx, k, draws, episodes, seed):
    rng = np.random.default_rng(seed + 1000)
    records = []
    for draw in range(draws):
        set_seed(seed + draw)
        pool = [rng.choice(g, size=k, replace=False) for g in groups]
        head = Head(x.shape[1])
        opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
        head.train()
        for _ in range(episodes):
            parts = [rng.permutation(g) for g in pool]
            s = np.concatenate([g[:max(1, k // 2)] for g in parts])
            q = np.concatenate([g[max(1, k // 2):] for g in parts])
            loss = F.cross_entropy(scores("protonet", head, x[s], y[s], x[q]), y[q])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            s = np.concatenate(pool)
            records.append(macro_f1(y[test_idx].numpy(), scores("protonet", head, x[s], y[s], x[test_idx]).numpy()))
    return records


# --- Block: group cross-validation / 代码块：按组交叉验证 ---
# EN: The first study had one split only. Frozen features are cheap, so all 777 images can take
#     turns as test data; near-duplicate groups stay together.
# 中文：第一阶段只有一个划分。冻结特征计算很便宜，因此 777 张图像都可以轮流作为测试数据；近似重复的组不会被拆开。
def cross_validate(backbone, x_raw, y, rows, seed):
    groups = np.array([r["group"] for r in rows])
    records = {"centroid": [], "logreg": []}
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(x_raw, y, groups):
        mask = np.zeros(len(y), dtype=bool)
        mask[tr] = True
        x = normalize_features(x_raw, mask)
        centres = np.stack([x[tr][y[tr] == c].mean(0) for c in range(3)])
        d = ((x[te, None] - centres[None]) ** 2).sum(-1)
        records["centroid"].append(macro_f1(y[te], -d))
        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=2000).fit(x[tr], y[tr])
        records["logreg"].append(macro_f1(y[te], clf.predict_proba(x[te])))
    return [summarize(v, backbone, f"{k}_5fold_cv", ALL) for k, v in records.items()]


def main():
    # --- Block: options / 代码块：命令行参数 ---
    # EN: Which backbones, which K values, how many support draws and episodes.
    # 中文：使用哪些主干网络、哪些 K 值、抽取多少次支持集、训练多少个任务片段。
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["resnet50", "swin_tiny", "dino_vits16", "dinov2_small"], choices=list(BACKBONES))
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 3, 5, 10, 20, 40, ALL])
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--strict-draws", type=int, default=10)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    # --- Block: experiments / 代码块：实验 ---
    # EN: For every backbone and K: test every method, keep the K-shot table, and save full predictions
    #     for K = all so that they can enter the significance tests.
    # 中文：对每个主干网络和 K 值测试所有方法，保存 K-shot 表格；并保存 K = 全部时的完整预测，以便进入显著性检验。
    table, cv_rows = [], []
    for backbone in args.backbones:
        x_raw, y_np, split, rows, classes = load_features(backbone)
        cv_rows += cross_validate(backbone, x_raw, y_np, rows, args.seed)
        x = torch.tensor(normalize_features(x_raw, split == "train"))
        y = torch.tensor(y_np)
        groups = by_class(y_np, split == "train")
        val_idx, test_idx = np.where(split == "val")[0], np.where(split == "test")[0]
        rows_test = [rows[i] for i in test_idx]
        for k in args.shots:
            records, probs = evaluate_head("centroid", None, x, y, groups, test_idx, k, args.draws, args.seed)
            table.append(summarize(records, backbone, "centroid", k))
            if k == ALL:
                save_run("few_shot_three", f"{backbone}_centroid", "Few-shot", BACKBONES[backbone], rows_test, y_np[test_idx], probs, classes, method="centroid", group=f"{backbone}_centroid", best_val_macro_f1=macro_f1(y_np[val_idx], scores("centroid", None, x[draw_support(groups, ALL, None)], y[draw_support(groups, ALL, None)], x[val_idx]).numpy())["macro_f1"], labels_used="all training")
            table.append(summarize(evaluate_logreg(x, y, groups, val_idx, test_idx, k, args.draws, args.seed), backbone, "logreg", k))
            if k not in (ALL, 1):
                table.append(summarize(strict_protonet(x, y, groups, test_idx, k, args.strict_draws, 200, args.seed), backbone, "protonet_strict", k))
            for method in HEAD_METHODS:
                head, val_f1 = meta_train(method, x, y, groups, val_idx, k, args.episodes, args.seed)
                records, probs = evaluate_head(method, head, x, y, groups, test_idx, k, args.draws, args.seed)
                table.append(summarize(records, backbone, method, k))
                if k == ALL:
                    save_run("few_shot_three", f"{backbone}_{method}", "Few-shot", BACKBONES[backbone], rows_test, y_np[test_idx], probs, classes, method=method, group=f"{backbone}_{method}", best_val_macro_f1=val_f1, labels_used="all training")
        print(backbone, "done", flush=True)
        write_table(ROOT / "results" / "few_shot_three" / "kshot_curves.csv", table)
        write_table(ROOT / "results" / "few_shot_three" / "cross_validation.csv", cv_rows)


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

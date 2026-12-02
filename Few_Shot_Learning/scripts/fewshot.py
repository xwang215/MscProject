# File: fewshot.py
# Purpose of this file: Compare three few-shot methods on cached features: class prototypes, logistic regression and a
# shared-weight Siamese metric head, for each shot count and support-set seed.
# Results are summarised by summarize.py.

# Input: research_next/cache/<encoder>.npz/.json and the manifest.
# Output: research_next/results/<encoder>_<method>_k<K>_seed<S>/ (metrics, predictions, history).

# Block: imports
# Standard library, PyTorch, scikit-learn and the shared helpers.
import argparse
import copy
import json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from common import ROOT, BASE, rows, support, metrics, evaluate, record, save, digest, Budget

# Block: Siamese model
# A small projection network and a head that scores whether two feature vectors share a grade.
class Siamese(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.project = torch.nn.Sequential(torch.nn.Linear(dimension, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32))
        self.compare = torch.nn.Linear(32, 1)
    def forward(self, left, right):
        return self.compare(torch.abs(self.project(left) - self.project(right))).squeeze(-1)

# Block: pair sampling
# Draw a balanced batch of same-grade and different-grade index pairs from the support labels.
def pair_batch(y, rng, size=96):
    left, right, same = [], [], []
    for i in range(size):
        a, b = rng.integers(0, 3), rng.integers(0, 3)
        if i % 2 == 0:
            indices = rng.choice(np.flatnonzero(y == a), 2, replace=False)
        else:
            b = (a + rng.integers(1, 3)) % 3
            indices = [rng.choice(np.flatnonzero(y == a)), rng.choice(np.flatnonzero(y == b))]
        left.append(indices[0])
        right.append(indices[1])
        same.append(float(i % 2 == 0))
    return left, right, torch.tensor(same)

# Block: Siamese prediction
# Score each query against every support item and pick the grade with the highest mean score.
def siamese_predict(model, x, sx, sy):
    model.eval()
    scores = []
    with torch.no_grad():
        for q in x:
            pair_scores = model(q.expand_as(sx), sx)
            scores.append([float(pair_scores[sy == c].mean()) for c in range(3)])
    return np.asarray(scores).argmax(1)

# Block: Siamese training
# Train on sampled pairs and keep the weights with the best validation macro F1.
def fit_siamese(sx, sy, vx, vy, seed, steps, budget):
    torch.manual_seed(seed)
    model = Siamese(sx.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng, best, best_f1, history = np.random.default_rng(seed), None, -1.0, []
    for step in range(1, steps + 1):
        budget.check()
        model.train()
        a, b, target = pair_batch(sy.numpy(), rng)
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(sx[a], sx[b]), target)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps:
            score = metrics(vy, siamese_predict(model, vx, sx, sy))["macro_f1"]
            history.append({"step": step, "loss": float(loss.detach()), "val_macro_f1": score})
            if score > best_f1:
                best_f1, best = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return model, history

# Block: main
# For every shot count, seed and method: fit on the support set and evaluate on the test split.
def main():
    # Block: arguments
    # Encoder, shot counts, seeds, methods, training steps and minute budget.
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True, choices=["resnet18", "dino", "dinov2"])
    parser.add_argument("--shots", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--methods", nargs="+", choices=["prototype", "logistic", "siamese"], default=["prototype", "logistic", "siamese"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--minutes", type=float, default=25)
    args = parser.parse_args()
    if min(args.shots) < 2 or args.steps < 1:
        raise ValueError("Use at least two shots and one training step")
    torch.set_num_threads(2)
    data, budget = rows(), Budget(args.minutes)
    # Block: feature cache
    # Load the cached features and refuse a cache that no longer matches the manifest.
    cache = np.load(BASE / f"cache/{args.encoder}.npz", allow_pickle=False)
    meta = json.loads((BASE / f"cache/{args.encoder}.json").read_text())
    if cache["paths"].tolist() != [r["path"] for r in data] or meta["manifest_sha256"] != digest(ROOT / "data/processed/manifest.csv"):
        raise ValueError("Stale feature cache: regenerate it")
    x = cache["x"].astype(np.float32)
    lookup = {r["path"]: i for i, r in enumerate(data)}
    val, test = [[r for r in data if r["split"] == s] for s in ["val", "test"]]
    vy = np.array([r["label"] for r in val])
    # Block: run loop
    # Standardise features on the support set, then run each method.
    for shots in args.shots:
        for seed in args.seeds:
            selected = support(data, shots, seed)
            idx = [lookup[r["path"]] for r in selected]
            sy = np.array([r["label"] for r in selected])
            scale = StandardScaler().fit(x[idx])
            sx, vx, tx = [scale.transform(a).astype(np.float32) for a in [x[idx], x[[lookup[r["path"]] for r in val]], x[[lookup[r["path"]] for r in test]]]]
            for method in args.methods:
                budget.check()
                folder = BASE / f"results/{args.encoder}_{method}_k{shots}_seed{seed}"
                history, settings = [], {}
                # Block: methods
                # Prototype: nearest class centre; logistic: C chosen on validation macro F1; Siamese: pair training.
                if method == "prototype":
                    raw = normalize(x)
                    centres = normalize(np.stack([raw[np.array(idx)[sy == c]].mean(0) for c in range(3)]))
                    pred = (raw[[lookup[r["path"]] for r in test]] @ centres.T).argmax(1)
                elif method == "logistic":
                    candidates = []
                    for c in [0.01, 0.1, 1.0]:
                        model = LogisticRegression(C=c, max_iter=1000, random_state=seed).fit(sx, sy)
                        candidates.append((metrics(vy, model.predict(vx))["macro_f1"], c, model))
                    _, c, model = max(candidates, key=lambda item: item[0])
                    settings["selected_C"] = c
                    pred = model.predict(tx)
                else:
                    tensors = [torch.tensor(a) for a in [sx, sy, vx, tx]]
                    model, history = fit_siamese(tensors[0], tensors[1], tensors[2], vy, seed, args.steps, budget)
                    pred = siamese_predict(model, tensors[3], tensors[0], tensors[1])
                    folder.mkdir(parents=True, exist_ok=True)
                    torch.save({"state_dict": model.state_dict(), "scaler_mean": scale.mean_.tolist(), "scaler_scale": scale.scale_.tolist(), "support_features": sx.tolist(), "support_labels": sy.tolist(), "encoder": meta}, folder / "siamese.pt")
                result = {"encoder": args.encoder, "method": method, "shots": shots, "seed": seed, "support_images": len(selected), "support_paths": [r["path"] for r in selected], "validation_images": len(val), "protocol": "same-class low-label adaptation; not unseen-class meta-learning", "settings": settings, **evaluate(test, pred)}
                record(folder, result, test, pred)
                save(folder / "history.json", history)
                print(args.encoder, method, shots, seed, result["accuracy"])

if __name__ == "__main__":
    main()

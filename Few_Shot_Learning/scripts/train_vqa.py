# =====================================================================================
# File / 文件: train_vqa.py
# EN: Purpose of this file: treat severity grading as Visual Question Answering (VQA). The
#     ViLT model from Hugging Face reads an endoscopy image together with a written question
#     ("what is the mayo endoscopic score ...?") and picks an answer ("1", "2" or "3").
#     Three question sets can be used for training:
#       main    - only the grading question (closest to plain classification);
#       ordinal - adds yes/no questions "is the mayo score 2 or higher?" and "is the mayo score 3?";
#       kvasir  - ordinal + ulcerative colitis images and questions from Kvasir-VQA
#                 (colour, location, text, box artefact, ...), which have no Mayo grade.
#     Evaluation always asks only the grading question on the same test images as the classifiers.
# 中文：本文件的作用：把严重程度分级当作视觉问答（VQA）任务。Hugging Face 的 ViLT 模型同时读取一张
#     内镜图像和一个文字问题（“这处溃疡性结肠炎的 Mayo 内镜评分是多少？”），并选出答案（“1”“2”或“3”）。
#     训练时可以使用三种问题集合：
#       main    —— 只问分级问题（最接近普通分类）；
#       ordinal —— 增加是/否问题“Mayo 评分是否 ≥ 2？”和“Mayo 评分是否为 3？”；
#       kvasir  —— 在 ordinal 基础上加入 Kvasir-VQA 中的溃疡性结肠炎图像及其问题
#                 （颜色、位置、文字、黑/绿框伪影等），这些图像没有 Mayo 等级。
#     评估时只对与分类模型相同的测试图像提问分级问题。
# EN: Example:  python scripts/train_vqa.py --mode ordinal
# 中文：示例：  python scripts/train_vqa.py --mode ordinal
# EN: On a computer with an NVIDIA GPU (e.g. Google Colab) the default --device auto uses the GPU.
# 中文：在有 NVIDIA GPU 的电脑上（如 Google Colab），默认的 --device auto 会使用 GPU。
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Standard tools, PyTorch, the ViLT classes from Hugging Face and shared helpers.
# 中文：标准工具、PyTorch、Hugging Face 的 ViLT 类以及共用工具。
import argparse
import copy
import csv
import math
import random
import time
from collections import defaultdict

import numpy as np
import torch
from torchvision import transforms as T
from transformers import ViltConfig, ViltForQuestionAnswering, ViltProcessor

from common import ROOT, compute_metrics, load_images, load_manifest, pick_device, save_json, set_seed

# --- Block: the evaluated question / 代码块：用于评估的问题 ---
# EN: The single grading question asked of every test image.
# 中文：对每张测试图像提出的唯一分级问题。
MAIN_Q = "what is the mayo endoscopic score of the ulcerative colitis?"


# --- Block: question builders / 代码块：问题构建 ---
# EN: Create helper questions from the grade, and read the optional Kvasir-VQA question table.
# 中文：根据等级生成辅助问题，并读取可选的 Kvasir-VQA 问题表。
def ordinal_questions(grade):
    g = int(grade)
    return [("is the mayo score 2 or higher?", "yes" if g >= 2 else "no"),
            ("is the mayo score 3?", "yes" if g == 3 else "no")]


def load_kvasir(path):
    qa = defaultdict(list)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                qa[r["path"]].append((r["question"].lower(), r["answer"].lower()))
    return qa


# --- Block: sample builder / 代码块：样本构建 ---
# EN: Turn images into (image, question, answer) training triples for one epoch.
# 中文：为一轮训练把图像转换成（图像，问题，答案）三元组。
def build_samples(rows, mode, kvasir, rng, train, kvasir_per_epoch=300):
    samples = []
    if train and mode == "kvasir":
        for path, qa in rng.sample(sorted(kvasir.items()), min(kvasir_per_epoch, len(kvasir))):
            samples.append((path, *rng.choice(qa)))
    for r in rows:
        samples.append((r["path"], MAIN_Q, r["grade"]))
        if not train or mode == "main":
            continue
        extra = ordinal_questions(r["grade"])
        samples.append((r["path"], *rng.choice(extra)))
    return samples


# --- Block: model input and forward pass / 代码块：模型输入与前向计算 ---
# EN: Convert triples into tensors (pixels + tokenised text) and run ViLT on them.
# 中文：把三元组转换成张量（像素 + 分词后的文本），并用 ViLT 计算。
def encode(processor, cache, batch, tf, answer_to_id, device):
    images = torch.stack([tf(cache[p]) for p, _, _ in batch])
    text = processor.tokenizer([q for _, q, _ in batch], padding="max_length", truncation=True, max_length=40, return_tensors="pt")
    target = torch.tensor([answer_to_id[a] for _, _, a in batch])
    return images.to(device), text.to(device), target.to(device)


def forward(model, images, text):
    mask = torch.ones(images.shape[0], images.shape[2], images.shape[3], dtype=torch.long, device=images.device)
    return model(input_ids=text["input_ids"], attention_mask=text["attention_mask"], token_type_ids=text["token_type_ids"], pixel_values=images, pixel_mask=mask).logits


# --- Block: grade prediction / 代码块：等级预测 ---
# EN: Ask the grading question for each image and keep only the three grade answers.
# 中文：对每张图像提出分级问题，只保留三个等级答案。
def predict_grades(model, processor, cache, rows, tf, answer_to_id, grades, bs=16):
    model.eval()
    device = next(model.parameters()).device
    grade_ids = [answer_to_id[g] for g in grades]
    probs = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            batch = [(r["path"], MAIN_Q, r["grade"]) for r in rows[i:i + bs]]
            images, text, _ = encode(processor, cache, batch, tf, answer_to_id, device)
            logits = forward(model, images, text)[:, grade_ids]
            probs.append(torch.softmax(logits, 1).cpu().numpy())
    return np.concatenate(probs)


def main():
    # --- Block: command-line options / 代码块：命令行参数 ---
    # EN: Question mode and training hyper-parameters.
    # 中文：问题模式与训练超参数。
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dandelin/vilt-b32-finetuned-vqa")
    ap.add_argument("--mode", choices=["main", "ordinal", "kvasir"], default="kvasir")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--kvasir-per-epoch", type=int, default=300)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--image-size", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto (GPU if available), cpu or cuda.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # --- Block: data / 代码块：数据 ---
    # EN: Same 3-class images and split as the classifiers, plus Kvasir-VQA pairs in "kvasir" mode.
    # 中文：与分类模型相同的三分类图像和划分；在 "kvasir" 模式下再加上 Kvasir-VQA 问答对。
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    rows, grades = load_manifest("three")
    split = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    kvasir = load_kvasir(ROOT / "data" / "processed" / "kvasir_vqa_uc_qa.csv") if args.mode == "kvasir" else {}
    if args.mode == "kvasir" and not kvasir:
        print("Warning: kvasir_vqa_uc_qa.csv not found; mode 'kvasir' equals 'ordinal'.")

    # --- Block: answer vocabulary and model / 代码块：答案词表与模型 ---
    # EN: Collect every possible answer, then load ViLT and give it a new answer layer of that size.
    # 中文：收集所有可能的答案，然后加载 ViLT 并为其换上对应大小的新答案层。
    answers = sorted(set(grades) | {"yes", "no"} | {a for qa in kvasir.values() for _, a in qa})
    answer_to_id = {a: i for i, a in enumerate(answers)}
    processor = ViltProcessor.from_pretrained(args.model)
    config = ViltConfig.from_pretrained(args.model, num_labels=len(answers), id2label=dict(enumerate(answers)), label2id=answer_to_id)
    model = ViltForQuestionAnswering.from_pretrained(args.model, config=config, ignore_mismatched_sizes=True)
    device = pick_device(args.device)
    model.to(device)

    # --- Block: image pipelines / 代码块：图像处理流程 ---
    # EN: Cache all images and define light training augmentation and a fixed evaluation resize.
    # 中文：缓存全部图像，并定义轻度训练增强和固定的评估缩放。
    mean, std = processor.image_processor.image_mean, processor.image_processor.image_std
    cache = load_images(rows + [{"path": p} for p in kvasir], args.image_size + 32)
    tf_train = T.Compose([T.RandomResizedCrop(args.image_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ToTensor(), T.Normalize(mean, std)])
    tf_eval = T.Compose([T.Resize((args.image_size, args.image_size)), T.ToTensor(), T.Normalize(mean, std)])

    # --- Block: optimiser, schedule and loss / 代码块：优化器、调度与损失 ---
    # EN: Same recipe as the classifiers: AdamW, warm-up + cosine, class-weighted label-smoothed cross-entropy.
    # 中文：与分类模型相同的方案：AdamW、预热加余弦、类别加权并带标签平滑的交叉熵。
    head = [p for n, p in model.named_parameters() if "classifier" in n]
    body = [p for n, p in model.named_parameters() if "classifier" not in n]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=0.05)
    per_epoch = math.ceil(len(build_samples(split["train"], args.mode, kvasir, random.Random(0), True, args.kvasir_per_epoch)) / args.batch_size)
    total, warm = args.epochs * per_epoch, per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    counts = np.bincount([grades.index(r["grade"]) for r in split["train"]], minlength=3)
    w = torch.ones(len(answers))
    for g, c in zip(grades, counts):
        w[answer_to_id[g]] = counts.sum() / (3 * c)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=0.1)

    # --- Block: training loop with early stopping / 代码块：带提前停止的训练循环 ---
    # EN: Each epoch draws fresh questions, trains, then checks grading performance on the validation set.
    # 中文：每轮重新抽取问题并训练，然后在验证集上检查分级表现。
    best, best_key, history, wait, start = None, (-1.0,), [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        samples = build_samples(split["train"], args.mode, kvasir, rng, True, args.kvasir_per_epoch)
        rng.shuffle(samples)
        run_loss = 0.0
        for i in range(0, len(samples), args.batch_size):
            images, text, target = encode(processor, cache, samples[i:i + args.batch_size], tf_train, answer_to_id, device)
            loss = loss_fn(forward(model, images, text), target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item() * len(target)
        p_val = predict_grades(model, processor, cache, split["val"], tf_eval, answer_to_id, grades)
        y_val = np.array([grades.index(r["grade"]) for r in split["val"]])
        m = compute_metrics(y_val, p_val.argmax(1), grades, n_boot=0)
        history.append({"epoch": epoch, "train_loss": round(run_loss / len(samples), 4), "val_acc": round(m["accuracy"], 4), "val_macro_f1": round(m["macro_f1"], 4), "val_qwk": round(m["qwk"], 4), "minutes": round((time.time() - start) / 60, 1)})
        print(history[-1], flush=True)
        if (m["macro_f1"],) > best_key:
            best_key, best, wait = (m["macro_f1"],), copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break

    # --- Block: test evaluation / 代码块：测试评估 ---
    # EN: Restore the best weights and ask the grading question once for every test image.
    # 中文：恢复最佳权重，对每张测试图像提出一次分级问题。
    model.load_state_dict(best)
    p_test = predict_grades(model, processor, cache, split["test"], tf_eval, answer_to_id, grades)
    y_test = np.array([grades.index(r["grade"]) for r in split["test"]])
    metrics = compute_metrics(y_test, p_test.argmax(1), grades)
    name = f"vilt_vqa_{args.mode}"
    metrics.update({"model": args.model, "name": name, "family": "VQA", "task": "three", "classes": grades, "mode": args.mode,
                    "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "epochs_run": len(history),
                    "train_minutes": round((time.time() - start) / 60, 1), "best_val_macro_f1": best_key[0], "answer_vocabulary": answers, "device": str(device),
                    "kvasir_vqa_images": len(kvasir), "kvasir_vqa_qa_pairs": sum(len(v) for v in kvasir.values()), "settings": vars(args)})

    # --- Block: save results / 代码块：保存结果 ---
    # EN: Write metrics, the learning curve and per-image answers to results/three/vilt_vqa_<mode>/.
    # 中文：把指标、学习曲线和每张图像的回答写入 results/three/vilt_vqa_<模式>/。
    out = ROOT / "results" / "three" / name
    save_json(metrics, out / "metrics.json")
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        wr.writeheader()
        wr.writerows(history)
    with open(out / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["path", "true", "pred"] + [f"p_{g}" for g in grades])
        for r, t, p in zip(split["test"], y_test, p_test):
            wr.writerow([r["path"], grades[t], grades[int(p.argmax())]] + [round(float(v), 4) for v in p])
    print({k: metrics[k] for k in ["accuracy", "macro_f1", "qwk", "mae_grade", "train_minutes"]}, flush=True)


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

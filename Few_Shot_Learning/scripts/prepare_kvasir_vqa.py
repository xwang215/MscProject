# =====================================================================================
# File / 文件: prepare_kvasir_vqa.py
# EN: Purpose of this file: unpack the ulcerative colitis part of Kvasir-VQA (images + question/
#     answer pairs), keep the questions that describe what is visible in a UC image, and check
#     whether any Kvasir-VQA image is a copy of a HyperKvasir image (which would leak test data).
#     The output table is used by train_vqa.py in "kvasir" mode.
# 中文：本文件的作用：解压 Kvasir-VQA 中的溃疡性结肠炎部分（图像 + 问答对），保留描述 UC 图像可见内容
#     的问题，并检查是否有 Kvasir-VQA 图像与 HyperKvasir 图像重复（重复会泄漏测试数据）。
#     输出表格供 train_vqa.py 的 "kvasir" 模式使用。
# EN: Input: data/raw/kvasir-vqa-uc*.tar containing images/<img_id>.jpg and kvasir_vqa_uc.json.
# 中文：输入：data/raw/kvasir-vqa-uc*.tar，其中包含 images/<图像ID>.jpg 和 kvasir_vqa_uc.json。
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Tools for archives, tables, JSON, counting, arrays and images.
# 中文：用于压缩包、表格、JSON、计数、数组和图像的工具。
import csv
import json
import tarfile
from collections import Counter

import numpy as np
from PIL import Image

from common import ROOT

# --- Block: questions to keep / 代码块：保留的问题 ---
# EN: Kvasir-VQA asks about 20 questions per image; for UC images most are always "none"
#     (polyps, instruments ...), so only the informative ones are kept.
# 中文：Kvasir-VQA 每张图像约有 20 个问题；对 UC 图像来说大多数恒为 "none"（息肉、器械等），因此只保留有信息量的问题。
KEEP = {
    "is there text?", "is there a green/black box artefact?", "is this finding easy to detect?",
    "what color is the abnormality? if more than one separate with ;", "where in the image is the abnormality?",
    "how many findings are present?",
}


# --- Block: perceptual hash / 代码块：感知哈希 ---
# EN: A 128-bit fingerprint that stays the same when an image is resized or re-compressed.
# 中文：一个 128 位指纹，图像被缩放或重新压缩后基本保持不变。
def dual_dhash(im):
    rgb = im.convert("RGB")
    lum = np.array([0.299, 0.587, 0.114])
    h = np.asarray(rgb.resize((9, 8), Image.Resampling.BOX), dtype=np.float32) @ lum
    v = np.asarray(rgb.resize((8, 9), Image.Resampling.BOX), dtype=np.float32) @ lum
    return np.concatenate([(h[:, 1:] > h[:, :-1]).ravel(), (v[1:] > v[:-1]).ravel()]).astype(np.uint8)


def main():
    # --- Block: safe extraction / 代码块：安全解压 ---
    # EN: Unpack every part of the archive, refusing any path that tries to escape the target folder.
    # 中文：解压压缩包的每个分卷，拒绝任何试图跳出目标文件夹的路径。
    out_dir = ROOT / "data" / "kvasir-vqa-uc"
    for archive in sorted((ROOT / "data" / "raw").glob("kvasir-vqa-uc*.tar")):
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                name = member.name.replace("\\", "/")
                if member.isfile() and ".." not in name and not name.startswith("/"):
                    target = out_dir / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(tar.extractfile(member).read())
    data = json.loads((out_dir / "kvasir_vqa_uc.json").read_text(encoding="utf-8"))

    # --- Block: overlap check with HyperKvasir / 代码块：与 HyperKvasir 的重叠检查 ---
    # EN: Compare every Kvasir-VQA image with every HyperKvasir image; a tiny hash distance means the
    #     same picture appears in both datasets. Copies of validation/test images must not be used for
    #     training, otherwise the test set would leak into training.
    # 中文：将每张 Kvasir-VQA 图像与每张 HyperKvasir 图像比较；哈希距离很小说明同一张图出现在两个数据集中。
    #     与验证集/测试集图像重复的图像不能用于训练，否则测试集会泄漏到训练中。
    images = sorted({r[0] for r in data["qa"]})
    present = [i for i in images if (out_dir / "images" / f"{i}.jpg").exists()]
    with open(ROOT / "data" / "processed" / "manifest.csv", encoding="utf-8") as f:
        hk_rows = list(csv.DictReader(f))
    hk = np.stack([dual_dhash(Image.open(ROOT / r["path"])) for r in hk_rows])
    kv = np.stack([dual_dhash(Image.open(out_dir / "images" / f"{i}.jpg")) for i in present])
    dist = (kv[:, None, :] != hk[None, :, :]).sum(-1)
    nearest, nearest_idx = dist.min(1), dist.argmin(1)
    copy_of = {i: hk_rows[j] for i, d, j in zip(present, nearest, nearest_idx) if d <= 10}
    blocked = {i for i, r in copy_of.items() if r["split"] in ("val", "test")}

    # --- Block: filter question/answer pairs / 代码块：筛选问答对 ---
    # EN: Keep informative questions for downloaded, non-blocked images, and save them as a CSV.
    # 中文：保留已下载且未被排除图像的有用问题，并保存为 CSV。
    allowed = set(present) - blocked
    rows = []
    for img_id, q, a in data["qa"]:
        if q.lower() in KEEP and img_id in allowed:
            rows.append({"path": f"data/kvasir-vqa-uc/images/{img_id}.jpg", "img_id": img_id, "question": q.lower(), "answer": a.lower().strip()})
    with open(ROOT / "data" / "processed" / "kvasir_vqa_uc_qa.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "img_id", "question", "answer"])
        w.writeheader()
        w.writerows(rows)

    # --- Block: summary / 代码块：汇总 ---
    # EN: Save counts, question/answer statistics, image sizes and the overlap result.
    # 中文：保存数量、问答统计、图像尺寸以及重叠检查结果。
    summary = {"kvasir_vqa_uc_images": len(images), "downloaded": len(present), "qa_rows_kept": len(rows),
               "questions": Counter(r["question"] for r in rows), "top_answers": {q: Counter(r["answer"] for r in rows if r["question"] == q).most_common(6) for q in KEEP},
               "image_sizes": Counter(Image.open(out_dir / "images" / f"{i}.jpg").size for i in present[:200]).most_common(3),
               "near_copies_of_hyperkvasir": len(copy_of), "near_copies_by_split": Counter(r["split"] for r in copy_of.values()),
               "near_copy_grades": Counter(r["grade"] for r in copy_of.values()), "excluded_val_test_copies": len(blocked), "images_used": len(allowed)}
    summary["image_sizes"] = [[list(s), n] for s, n in summary["image_sizes"]]
    (ROOT / "data" / "processed" / "kvasir_vqa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly.
# 中文：只有直接运行本文件时才执行 main()。
if __name__ == "__main__":
    main()

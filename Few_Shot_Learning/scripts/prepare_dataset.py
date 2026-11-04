# =====================================================================================
# File / 文件: prepare_dataset.py
# EN: Purpose of this file: extract the 851 ulcerative colitis (UC) images from the
#     HyperKvasir archive, check that every image is intact, find duplicate and
#     near-duplicate frames, and create one fixed, leakage-free train/validation/test split.
# 中文：本文件的作用：从 HyperKvasir 压缩包中提取 851 张溃疡性结肠炎（UC）图像，检查每张图像
#     是否完好，找出重复与近似重复的画面，并生成一个固定且无数据泄漏的训练/验证/测试划分。
# EN: Run it with:  python scripts/prepare_dataset.py
# 中文：运行方式：  python scripts/prepare_dataset.py
# =====================================================================================

# --- Block: imports / 代码块：导入 ---
# EN: Load the standard-library and third-party tools this file needs.
# 中文：载入本文件需要的标准库和第三方工具。
import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

# --- Block: constants / 代码块：常量 ---
# EN: Fixed values shared by the whole script: folders, label names and archive locations.
# 中文：整个脚本共用的固定值：文件夹、标签名称和压缩包位置。
ROOT = Path(__file__).resolve().parents[1]
GRADES = ["0-1", "1", "1-2", "2", "2-3", "3"]
DEFAULT_ZIPS = [ROOT / "data" / "raw" / "hyper-kvasir-ulcerative-colitis.zip", ROOT / "hyper-kvasir-ulcerative-colitis.zip"]


# --- Block: helper functions / 代码块：辅助函数 ---
# EN: Small reusable functions: a byte fingerprint and a perceptual fingerprint.
# 中文：可复用的小函数：字节指纹和感知指纹。
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def difference_hash(image, size=8):
    grey = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(grey, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


# --- Block: union-find grouping / 代码块：并查集分组 ---
# EN: A classic "union-find" structure that merges similar images into connected groups,
#     so that every member of a group can later be placed in the same split.
# 中文：经典的“并查集”结构，把相似图像合并成连通的组，之后同组的所有图像会被放进同一个划分。
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def main():
    # --- Block: command-line options / 代码块：命令行参数 ---
    # EN: Let the user change the archive path, the near-duplicate threshold and the random seed.
    # 中文：允许用户修改压缩包路径、近似重复阈值和随机种子。
    parser = argparse.ArgumentParser(description="Extract, audit and split the HyperKvasir UC images.")
    parser.add_argument("--zip", type=Path, default=None, help="Path to hyper-kvasir-ulcerative-colitis.zip or the full labelled archive.")
    parser.add_argument("--hash-threshold", type=int, default=6, help="Max Hamming distance treated as near-duplicate.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Block: locate the archive and output folders / 代码块：定位压缩包与输出文件夹 ---
    # EN: Find the downloaded archive and prepare the folders that will receive the results.
    # 中文：找到下载的压缩包，并准备存放结果的文件夹。
    archive = args.zip or next((p for p in DEFAULT_ZIPS if p.exists()), None)
    if archive is None:
        raise SystemExit("Archive not found. Put hyper-kvasir-ulcerative-colitis.zip in data/raw/.")

    image_dir = ROOT / "data" / "hyper-kvasir-uc"
    processed_dir = ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # --- Block: extract and audit every UC image / 代码块：提取并审核每张 UC 图像 ---
    # EN: Verify the archive's checksums, copy each UC image out unchanged, confirm it decodes,
    #     and record its size, average colour and fingerprints.
    # 中文：校验压缩包的校验和，原样复制每张 UC 图像，确认能正常解码，并记录尺寸、平均颜色和指纹。
    rows = []
    with zipfile.ZipFile(archive) as zf:
        broken = zf.testzip()
        if broken is not None:
            raise SystemExit(f"Corrupted member in archive: {broken}")
        for info in zf.infolist():
            name = info.filename
            if name.endswith("image-labels.csv") or name.endswith("license.txt"):
                (image_dir).mkdir(parents=True, exist_ok=True)
                (image_dir / Path(name).name).write_bytes(zf.read(info))
                continue
            if "ulcerative-colitis-grade-" not in name or not name.lower().endswith(".jpg"):
                continue
            folder = Path(name).parent.name
            grade = folder.replace("ulcerative-colitis-grade-", "")
            if grade not in GRADES:
                raise SystemExit(f"Unknown grade folder: {folder}")
            data = zf.read(info)
            target = image_dir / f"grade-{grade}" / Path(name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            with Image.open(target) as im:
                im = im.convert("RGB")
                arr = np.asarray(im, dtype=np.float32)
                rows.append({
                    "path": target.relative_to(ROOT).as_posix(),
                    "file": target.name,
                    "grade": grade,
                    "width": im.width,
                    "height": im.height,
                    "mean_r": round(float(arr[..., 0].mean()), 2),
                    "mean_g": round(float(arr[..., 1].mean()), 2),
                    "mean_b": round(float(arr[..., 2].mean()), 2),
                    "sha256": sha256_bytes(data),
                    "dhash": difference_hash(im),
                })

    counts = Counter(r["grade"] for r in rows)
    print("Images per grade:", dict(sorted(counts.items())))

    # --- Block: find exact and near duplicates / 代码块：查找完全重复与近似重复 ---
    # EN: Compare every pair of images; pairs with identical bytes or very similar perceptual
    #     hashes (e.g. neighbouring video frames) are joined into one group and logged for review.
    # 中文：比较每一对图像；字节相同或感知哈希非常接近（如相邻视频帧）的图像对被合并为同一组，并记录以供复核。
    uf = UnionFind(len(rows))
    similar_pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            same_bytes = rows[i]["sha256"] == rows[j]["sha256"]
            distance = bin(rows[i]["dhash"] ^ rows[j]["dhash"]).count("1")
            if same_bytes or distance <= args.hash_threshold:
                uf.union(i, j)
                similar_pairs.append({"a": rows[i]["path"], "b": rows[j]["path"], "grade_a": rows[i]["grade"], "grade_b": rows[j]["grade"], "hamming": distance, "identical_bytes": same_bytes})
    for idx, r in enumerate(rows):
        r["group"] = uf.find(idx)

    # --- Block: stratified, group-aware split / 代码块：分层且按组划分 ---
    # EN: Cut the data into five folds that keep the grade proportions and never split a group;
    #     fold 0 becomes the test set, fold 1 the validation set and folds 2-4 the training set.
    # 中文：把数据切成五折，保持各等级比例且不拆分同一组；第 0 折为测试集，第 1 折为验证集，第 2–4 折为训练集。
    labels = [GRADES.index(r["grade"]) for r in rows]
    groups = [r["group"] for r in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_of = np.zeros(len(rows), dtype=int)
    for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
        fold_of[test_idx] = fold
    split_names = {0: "test", 1: "val"}
    for idx, r in enumerate(rows):
        r["split"] = split_names.get(int(fold_of[idx]), "train")

    # --- Block: write the manifest and the review list / 代码块：写出清单与复核列表 ---
    # EN: Save one row per image (used by every training script) and the list of similar pairs.
    # 中文：保存每张图像一行的清单（所有训练脚本都会使用）以及相似图像对列表。
    fields = ["path", "file", "grade", "split", "group", "width", "height", "mean_r", "mean_g", "mean_b", "sha256", "dhash"]
    with open(processed_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in sorted(rows, key=lambda x: x["path"]):
            writer.writerow({**r, "dhash": f"{r['dhash']:016x}"})
    with open(processed_dir / "similar_pairs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["a", "b", "grade_a", "grade_b", "hamming", "identical_bytes"])
        writer.writeheader()
        writer.writerows(similar_pairs)

    # --- Block: audit summary / 代码块：审核汇总 ---
    # EN: Store the key facts about the data (counts, sizes, duplicates, split balance) in one JSON file.
    # 中文：把数据的关键信息（数量、尺寸、重复情况、划分平衡）保存到一个 JSON 文件中。
    summary = {"archive": str(archive.name), "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
               "images": len(rows), "per_grade": dict(sorted(counts.items())),
               "similar_pairs": len(similar_pairs), "groups": len(set(groups)),
               "label_conflicts_in_pairs": sum(p["grade_a"] != p["grade_b"] for p in similar_pairs),
               "split_counts": {s: dict(sorted(Counter(r["grade"] for r in rows if r["split"] == s).items())) for s in ["train", "val", "test"]},
               "width_range": [min(r["width"] for r in rows), max(r["width"] for r in rows)],
               "height_range": [min(r["height"] for r in rows), max(r["height"] for r in rows)],
               "mean_red_by_grade": {g: round(float(np.mean([r["mean_r"] for r in rows if r["grade"] == g])), 2) for g in GRADES},
               "seed": args.seed, "hash_threshold": args.hash_threshold}
    (processed_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


# --- Block: script entry / 代码块：脚本入口 ---
# EN: Run main() only when this file is executed directly, not when it is imported.
# 中文：只有直接运行本文件时才执行 main()，被导入时不执行。
if __name__ == "__main__":
    main()

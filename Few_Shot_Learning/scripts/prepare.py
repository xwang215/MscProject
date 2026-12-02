# File: prepare.py
# Purpose of this file: Restore the exact manifest images from the HyperKvasir archive (without regenerating the split),
# verify every image hash, and write the support-set protocols and a data check file.
# The protocols are read by fewshot.py and yolo.py through common.support.

# Input: data/processed/manifest.csv and data/raw/hyper-kvasir-labeled-images.zip (or --archive).
# Output: research_next/protocols/k<K>_seed<S>.json and research_next/results/data_check.json.

# Block: imports
# Standard library and the shared helpers.
import argparse
import csv
import hashlib
import zipfile
from pathlib import Path
from common import ROOT, BASE, rows, support, save, digest

# Block: main
# Restore missing images, verify hashes, then write the protocols and the data check.
def main():
    # Block: arguments
    # Optional path of the archive that holds the original images.
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/hyper-kvasir-labeled-images.zip")
    args = parser.parse_args()
    # Block: restore missing images
    # Copy only the images missing on disk, after checking the archive bytes against the manifest hash.
    with (ROOT / "data/processed/manifest.csv").open(encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    missing = [r for r in all_rows if not (ROOT / r["path"]).exists()]
    if missing:
        with zipfile.ZipFile(args.archive) as archive:
            index = {}
            for name in archive.namelist():
                index.setdefault(Path(name).name, []).append(name)
            for r in missing:
                candidates = index.get(r["file"], [])
                if len(candidates) != 1:
                    raise ValueError(f"Archive filename is missing or ambiguous: {r['file']}")
                data = archive.read(candidates[0])
                if hashlib.sha256(data).hexdigest() != r["sha256"]:
                    raise ValueError(f"Archive bytes do not match committed manifest: {r['file']}")
                target = (ROOT / r["path"]).resolve()
                if not target.is_relative_to((ROOT / "data").resolve()):
                    raise ValueError("Unsafe image destination")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    # Block: integrity check
    # Every image on disk must match its recorded hash.
    for r in all_rows:
        if digest(ROOT / r["path"]) != r["sha256"]:
            raise ValueError(f"Image integrity mismatch: {r['path']}")
    # Block: protocols and data check
    # Sample the nine support sets (5, 10, 20 shots; seeds 42-44) and save them with the split counts.
    data = rows()
    counts = {s: {str(c + 1): sum(r["split"] == s and r["label"] == c for r in data) for c in range(3)} for s in ["train", "val", "test"]}
    for shots in [5, 10, 20]:
        for seed in [42, 43, 44]:
            selected = support(data, shots, seed)
            save(BASE / f"protocols/k{shots}_seed{seed}.json", {"shots_per_class": shots, "seed": seed, "manifest_sha256": digest(ROOT / "data/processed/manifest.csv"), "support_paths": [r["path"] for r in selected], "support_groups": [r["group"] for r in selected]})
    save(BASE / "results/data_check.json", {"images_verified": len(all_rows), "definite_grade_images": len(data), "split_counts": counts, "restored_images": len(missing), "split_regenerated": False, "patient_independence_known": False})
    print(counts)

if __name__ == "__main__":
    main()

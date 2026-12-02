# File: cloud_job.py
# Purpose of this file: Run the remaining YOLO grid on a dedicated Colab GPU runtime: unpack the transfer zip safely,
# verify inputs, skip verified runs, run yolo.py for each missing setting and keep a recovery archive.
# Its results are merged with the local results by summarize.py.

# Input: /content/uc_project_c.zip (made by bundle.py) on a Colab runtime with a GPU.
# Output: research_next/results/ on the runtime, cloud_progress.json, logs and a recovery zip.

# Block: imports
# Standard library only; PyTorch is imported inside main.
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# Block: constants
# Project marker and the list of (shots, seed) runs still to do.
OWNER = "uc-severity-project-c"
PENDING = [(k, seed) for k in [5, 10, 20] for seed in [42, 43, 44] if (k, seed) != (10, 42)]

# Block: hashing and JSON
# Streamed SHA-256 of a file, and an atomic JSON writer.
def fingerprint(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)

# Block: bundle recovery
# Unpack the zip into the working folder, refusing unsafe members or a folder owned by another project.
def recover_bundle(root, archive):
    root = root.resolve()
    marker = root / ".project-owner.json"
    archive_hash = fingerprint(archive)
    if root.exists() and any(root.iterdir()):
        if not marker.exists():
            raise RuntimeError("Nonempty destination has no project marker; refusing to change it")
        owner = json.loads(marker.read_text(encoding="utf-8"))
        if owner.get("owner") != OWNER or owner.get("archive_sha256") != archive_hash:
            raise RuntimeError("Destination belongs to another project or bundle")
    with zipfile.ZipFile(archive) as source:
        entries = []
        for entry in source.infolist():
            destination = (root / entry.filename).resolve()
            if not destination.is_relative_to(root) or "\\" in entry.filename:
                raise ValueError("Unsafe archive member")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are not accepted")
            if not entry.is_dir():
                entries.append((entry, destination))
        root.mkdir(parents=True, exist_ok=True)
        write_json(marker, {"owner": OWNER, "archive_sha256": archive_hash})
        for entry, destination in entries:
            content = source.read(entry)
            if destination.exists():
                if fingerprint(destination) != hashlib.sha256(content).hexdigest():
                    raise RuntimeError(f"Existing bundle member differs: {entry.filename}")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
    return root

# Block: run verification
# Decide whether an existing run folder is complete and matches the expected protocol.
def completed_run(folder, shots, seed, manifest_hash, expected_support, test_count):
    if not folder.exists():
        return False
    required = [folder / "metrics.json", folder / "predictions.csv", folder / "train/weights/best.pt"]
    if not all(p.is_file() for p in required):
        raise RuntimeError(f"Incomplete existing run needs inspection before retry: {folder.name}")
    result = json.loads(required[0].read_text(encoding="utf-8"))
    expected = {"encoder": "yolo11n-cls", "method": "yolo_classification", "shots": shots, "seed": seed, "manifest_sha256": manifest_hash, "support_paths": expected_support}
    if any(result.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Existing result has a different protocol: {folder.name}")
    with required[1].open(encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    if len(predictions) != test_count or any(r["predicted_grade"] not in ["1", "2", "3"] for r in predictions):
        raise RuntimeError("Existing prediction table is incomplete or invalid")
    return True

# Block: recovery archive
# Zip the results folder so progress survives a runtime reset.
def preserve(root):
    results = root / "research_next/results"
    if not results.exists():
        return
    archive = Path(shutil.make_archive("/content/uc_project_c_results", "zip", root, "research_next/results"))
    write_json(Path("/content/uc_project_c_recovery.json"), {"archive": archive.name, "sha256": fingerprint(archive), "bytes": archive.stat().st_size, "utc": datetime.now(timezone.utc).isoformat()})
    print("Recovery archive: /content/uc_project_c_results.zip", flush=True)

# Block: command runner
# Run a command, copying its output to the screen and a log file.
def run_command(command, root, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(line, end="", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"Command failed with exit code {code}; inspect {log.name}")

# Block: main
# Check the runtime, verify inputs, then run every pending setting under a lock file.
def main():
    root = Path("/content/uc_project_c")
    archive = Path("/content/uc_project_c.zip")
    if not sys.platform.startswith("linux") or not Path("/content").is_dir():
        raise RuntimeError("Run this job on the project's dedicated Colab runtime")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU runtime is required; this job does not fall back to the laptop CPU")
    recover_bundle(root, archive)
    lock = root / ".cloud-job.lock"
    try:
        with lock.open("x", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
    except FileExistsError as error:
        raise RuntimeError("A prior job lock exists; verify that no project job is running before recovery") from error
    results = root / "research_next/results"
    try:
        specification = importlib.util.spec_from_file_location("uc_project_c_common", root / "research_next/code/common.py")
        common = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(common)
        data = common.rows()
        manifest_hash = fingerprint(root / "data/processed/manifest.csv")
        for row in data:
            if fingerprint(root / row["path"]) != row["sha256"]:
                raise ValueError("Input image does not match the recorded manifest")
        packages = ["torch", "torchvision", "ultralytics", "transformers", "numpy", "scikit-learn", "pillow"]
        environment = {"python": platform.python_version(), "device": torch.cuda.get_device_name(0), "packages": {name: importlib.metadata.version(name) for name in packages}, "execution": "Colab CLI", "utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": manifest_hash}
        write_json(results / "environment_colab_cli.json", environment)
        finished = []
        for shots, seed in PENDING:
            folder = results / f"yolo_classify_k{shots}_seed{seed}"
            expected_support = [r["path"] for r in common.support(data, shots, seed)]
            test_count = sum(r["split"] == "test" for r in data)
            if completed_run(folder, shots, seed, manifest_hash, expected_support, test_count):
                print(f"Verified completed run; skipping K={shots}, seed={seed}", flush=True)
            else:
                print(f"Starting K={shots}, seed={seed}", flush=True)
                command = [sys.executable, "research_next/code/yolo.py", "--shots", str(shots), "--seed", str(seed), "--device", "0", "--epochs", "30", "--minutes", "25"]
                run_command(command, root, results / f"cloud_logs/yolo_k{shots}_seed{seed}.txt")
                completed_run(folder, shots, seed, manifest_hash, expected_support, test_count)
                value = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
                value["execution_environment"] = environment
                write_json(folder / "metrics.json", value)
            finished.append({"shots": shots, "seed": seed})
            write_json(results / "cloud_progress.json", {"status": "running", "verified_completed": finished, "planned_runs": len(PENDING)})
            preserve(root)
        run_command([sys.executable, "research_next/code/summarize.py"], root, results / "cloud_logs/summary.txt")
        write_json(results / "cloud_progress.json", {"status": "completed", "verified_completed": finished, "planned_runs": len(PENDING), "note": "Merge with the preserved local results before drawing a full-grid comparison"})
    except Exception as error:
        write_json(results / "cloud_failure.json", {"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        try:
            preserve(root)
        finally:
            lock.unlink()

if __name__ == "__main__":
    main()

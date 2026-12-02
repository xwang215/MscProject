# File: bundle.py
# Purpose of this file: Build the small private zip that is uploaded to Colab: the images in the manifest, the code, the
# requirements and the manifest. The zip is kept out of Git.

# Input: the manifest images, research_next/code/*.py, requirements.txt and manifest.csv.
# Output: research_next/colab_transfer.zip.

# Block: imports
# Archive tool and the shared helpers.
import zipfile
from common import ROOT, BASE, rows

# Block: collect files
# List every file to ship and stop if one is missing (prepare.py restores the images).
def main():
    data = rows()
    sources = [ROOT / r["path"] for r in data]
    sources += list((BASE / "code").glob("*.py"))
    sources += list((BASE / "code_annotated").glob("*.py"))
    sources += [BASE / "requirements.txt", ROOT / "data/processed/manifest.csv"]
    missing = [str(p) for p in sources if not p.exists()]
    if missing:
        raise FileNotFoundError("Run prepare.py first: " + missing[0])
    # Block: write archive
    # Store each file under its path relative to the project root.
    with zipfile.ZipFile(BASE / "colab_transfer.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sources:
            archive.write(p, p.relative_to(ROOT).as_posix())
    print("Upload research_next/colab_transfer.zip to your private Drive; keep it out of Git")

if __name__ == "__main__":
    main()

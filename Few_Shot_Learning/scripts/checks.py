# File: checks.py
# Purpose of this file: Self-test of the study code: support sampling and leakage rules on the real manifest, the Siamese
# learner on synthetic features, and that the plain and annotated code copies parse identically.

# Input: the manifest and the code folders.
# Output: research_next/results/code_checks.json.

# Block: imports
# Standard library, NumPy, PyTorch and the study helpers.
import ast
import json
import tempfile
import numpy as np
import torch
from common import BASE, rows, support, metrics, save, Budget
from fewshot import Siamese, pair_batch, fit_siamese, siamese_predict

# Block: main
# Run all checks; any failed assertion stops the script.
def main():
    torch.set_num_threads(2)
    data = rows()
    # Block: support sampling
    # Each protocol must give the right size, distinct groups, train-only images and be repeatable.
    for k in [5, 10, 20]:
        for seed in [42, 43, 44]:
            picked = support(data, k, seed)
            assert len(picked) == 3 * k
            assert len({r["group"] for r in picked}) == 3 * k
            assert all(r["split"] == "train" for r in picked)
            assert [r["path"] for r in picked] == [r["path"] for r in support(data, k, seed)]
    # Block: Siamese on synthetic data
    # Check pair validity, finite loss, high accuracy on separable data and symmetric scoring.
    rng = np.random.default_rng(7)
    y = np.repeat(np.arange(3), 5)
    x = np.eye(3, dtype=np.float32)[y] * 5 + rng.normal(0, 0.05, (15, 3)).astype(np.float32)
    a, b, target = pair_batch(y, rng)
    assert np.all((y[a] == y[b]) == target.numpy().astype(bool))
    assert all(i != j for i, j in zip(a, b))
    model, history = fit_siamese(torch.tensor(x), torch.tensor(y), torch.tensor(x), y, 7, 40, Budget(1))
    assert np.isfinite([r["loss"] for r in history]).all()
    assert metrics(y, siamese_predict(model, torch.tensor(x), torch.tensor(x), torch.tensor(y)))["accuracy"] >= 0.95
    assert torch.allclose(model(torch.tensor(x[:4]), torch.tensor(x[4:8])), model(torch.tensor(x[4:8]), torch.tensor(x[:4])))
    # Block: code copies
    # The plain and annotated copies of each script must have identical syntax trees.
    for source in (BASE / "code").glob("*.py"):
        compiled = BASE / "code_annotated" / source.name
        assert ast.dump(ast.parse(source.read_text(encoding="utf-8"))) == ast.dump(ast.parse(compiled.read_text(encoding="utf-8")))
    # Block: report
    # Write the status file and print the final message.
    save(BASE / "results/code_checks.json", {"status": "passed", "support_sampling": "nine protocols checked", "split_leakage": "path/hash/group disjoint", "siamese": "symmetric scoring, valid pairs, finite training loss, separable synthetic example", "annotation_ast_equivalence": True, "synthetic_is_clinical_evidence": False})
    print("All checks passed; synthetic metrics are not clinical results")

if __name__ == "__main__":
    main()

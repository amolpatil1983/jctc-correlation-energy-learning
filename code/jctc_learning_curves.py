"""Generate Figure 1 learning curve data using the JCTC protocol.

Cells A/B: MolecularKRR (standard molecular validation)
Cells C/D: PairwiseKRR  (molecule_balanced, reconstructed_molecular_mae,
                          max_diag=2000, max_offdiag=5000)

Split: 80/10/10 fractional, seed 17
Subsetting: first n_train molecules from shuffled train pool (same seed 17)
Reference: pair_sum_ref in kcal/mol (= CCSD(T) pair sum)

Overwrites workspace/results/learning_curve_{dataset}.csv for each dataset
so that figures.py figure1_combined() picks up the JCTC-protocol data.

Usage:
    conda run -n implicit_ml python jctc_learning_curves.py
"""

from __future__ import annotations

import csv
import random
import re
import time
from pathlib import Path

import numpy as np

from loader import HARTREE_TO_KCAL, load_dataset
from models import MolecularKRR, PairwiseKRR

SEED        = 17
TRAIN_SIZES = [50, 100, 200, 400, 800]
CELLS       = ["A", "B", "C", "D"]
MAX_DIAG    = 2000
MAX_OFFDIAG = 5000

RESULTS_DIR = Path(__file__).resolve().parent / "workspace" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def split_molecules(molecules, train_frac=0.8, val_frac=0.1, seed=SEED):
    rng = random.Random(seed)
    shuffled = list(molecules)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def pred_ecorr(cell, model, test):
    if cell == "B":
        mp2 = np.array([m.pair_sum_mp2 * HARTREE_TO_KCAL for m in test])
        return model.predict(test) + mp2
    return model.predict(test)


def run_dataset(dataset: str) -> None:
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset}")
    print(f"{'='*60}")

    if dataset in {"ethane", "propane", "methane"}:
        print(f"Loading alkanes, filtering to {dataset}...")
        all_mols = load_dataset("alkanes")
        molecules = [m for m in all_mols if re.sub(r"_\d+$", "", m.mol_id) == dataset]
    else:
        print(f"Loading {dataset}...")
        molecules = load_dataset(dataset)

    print(f"  Total: {len(molecules)} molecules")
    train_full, val, test = split_molecules(molecules)
    print(f"  Split: train_pool={len(train_full)}, val={len(val)}, test={len(test)}")

    true_ecorr = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in test])

    rows: list[dict] = []

    for n_train in TRAIN_SIZES:
        if n_train > len(train_full):
            print(f"  Skipping n_train={n_train}: only {len(train_full)} training molecules")
            break

        rng = random.Random(SEED)
        train_sub = list(train_full)
        rng.shuffle(train_sub)
        train_sub = train_sub[:n_train]

        print(f"\n  --- n_train = {n_train} ---")
        for cell in CELLS:
            t0 = time.time()

            if cell in ("A", "B"):
                model = MolecularKRR(cell=cell)
            else:
                model = PairwiseKRR(
                    cell=cell,
                    max_diag=MAX_DIAG,
                    max_offdiag=MAX_OFFDIAG,
                    rng_seed=SEED,
                    sampling_policy="molecule_balanced",
                    selection_objective="reconstructed_molecular_mae",
                )

            model.fit(train_sub, val)
            preds = pred_ecorr(cell, model, test)
            mae   = float(np.mean(np.abs(preds - true_ecorr)))
            elapsed = time.time() - t0

            print(f"    Cell {cell}: MAE = {mae:.6f} kcal/mol  ({elapsed:.1f}s)")
            rows.append({
                "dataset":      dataset,
                "cell":         cell,
                "n_train":      n_train,
                "mae_kcal_mol": round(mae, 6),
                "time_s":       round(elapsed, 2),
            })

    out = RESULTS_DIR / f"learning_curve_{dataset}.csv"
    fieldnames = ["dataset", "cell", "n_train", "mae_kcal_mol", "time_s"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n  Wrote {out}")


def main() -> None:
    t_total = time.time()
    for dataset in ["water", "ethane", "propane", "alkanes"]:
        run_dataset(dataset)
    elapsed = time.time() - t_total
    print(f"\nAll datasets done in {elapsed/60:.1f} min.")
    print("Now regenerate Figure 1 with:")
    print("  conda run -n implicit_ml python figures.py --fig 1")


if __name__ == "__main__":
    main()

"""Six-cell ethane parity figure for JCTC manuscript (single fixed split, diagnostic).

Protocol
--------
- Ethane only (loaded from alkanes dataset, filtered by mol_id prefix)
- Seed 17, 800 train / 100 val / 100 test
- One run only, no repeated seeds

Cell protocols (matching jctc_benchmarks.py):
  A/B : MolecularKRR — default hyperparameters
  C/D : PairwiseKRR  — molecule_balanced, reconstructed_molecular_mae,
                       max_diag=2000, max_offdiag=5000
  E/F : LatentKRR    — w_off_grid=[1.0]

Outputs
-------
  workspace/results/jctc/ethane_parity_six_cells.csv
  workspace/results/jctc/ethane_parity_six_cells_mae.csv
  workspace/figures/jctc/ethane_parity_six_cells.{pdf,png}
"""

from __future__ import annotations

import random
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from latent_models import LatentKRR
from loader import HARTREE_TO_KCAL, load_dataset
from models import MolecularKRR, PairwiseKRR

SEED = 17
MAX_DIAG    = 2000
MAX_OFFDIAG = 5000

RESULTS_DIR = Path(__file__).resolve().parent / "workspace" / "results" / "jctc"
FIGURES_DIR = Path(__file__).resolve().parent / "workspace" / "figures" / "jctc"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CELL_COLORS = {
    "A": "#d62728", "B": "#ff7f0e",
    "C": "#1f77b4", "D": "#2ca02c",
    "E": "#9467bd", "F": "#8c564b",
}
CELL_LABELS = {
    "A": "A — mol, direct",
    "B": "B — mol, MP2 residual",
    "C": "C — pair, MP2 residual",
    "D": "D — pair, direct",
    "E": "E — latent, direct",
    "F": "F — latent, MP2 residual",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _species_of(mol) -> str:
    return re.sub(r"_\d+$", "", mol.mol_id)


def _pred_ecorr(cell: str, model, test) -> np.ndarray:
    """Return per-molecule ecorr predictions [kcal/mol] for any cell type."""
    if cell == "A":
        return model.predict(test)
    if cell == "B":
        mp2 = np.array([m.pair_sum_mp2 * HARTREE_TO_KCAL for m in test])
        return model.predict(test) + mp2
    # C, D, E, F — their predict() already returns ecorr
    return model.predict(test)


def run() -> None:
    print("Loading ethane molecules from alkanes dataset...")
    alkane_mols = load_dataset("alkanes")
    ethane_mols = [m for m in alkane_mols if _species_of(m) == "ethane"]
    print(f"  Ethane molecules: {len(ethane_mols)}")

    rng = random.Random(SEED)
    shuffled = list(ethane_mols)
    rng.shuffle(shuffled)
    train = shuffled[:800]
    val   = shuffled[800:900]
    test  = shuffled[900:]
    print(f"  Split: train={len(train)}, val={len(val)}, test={len(test)}")

    true_ecorr = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in test])

    rows_pred: list[dict] = []
    rows_mae:  list[dict] = []

    for cell in ["A", "B", "C", "D", "E", "F"]:
        t0 = time.time()
        print(f"\n  Cell {cell}...", end=" ", flush=True)

        if cell in ("A", "B"):
            model = MolecularKRR(cell=cell)
        elif cell in ("C", "D"):
            model = PairwiseKRR(
                cell=cell,
                max_diag=MAX_DIAG,
                max_offdiag=MAX_OFFDIAG,
                rng_seed=SEED,
                sampling_policy="molecule_balanced",
                selection_objective="reconstructed_molecular_mae",
            )
        else:
            model = LatentKRR(cell=cell, w_off_grid=[1.0], rng_seed=SEED)

        model.fit(train, val)
        pred = _pred_ecorr(cell, model, test)
        mae  = float(np.mean(np.abs(pred - true_ecorr)))

        print(f"MAE = {mae:.4f} kcal/mol  ({time.time()-t0:.1f}s)")

        rows_mae.append({"cell": cell, "mae_kcal_mol": round(mae, 6)})
        for mol, p, r in zip(test, pred, true_ecorr):
            rows_pred.append({
                "cell": cell,
                "mol_id": mol.mol_id,
                "pred_ecorr": round(float(p), 6),
                "ref_ecorr":  round(float(r), 6),
                "error":      round(float(p - r), 6),
            })

    # --- Save CSVs -------------------------------------------------------
    pred_path = RESULTS_DIR / "ethane_parity_six_cells.csv"
    mae_path  = RESULTS_DIR / "ethane_parity_six_cells_mae.csv"

    import csv
    def _write(path, fieldnames, rows):
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader(); w.writerows(rows)
        print(f"  Wrote {path}")

    _write(pred_path, ["cell", "mol_id", "pred_ecorr", "ref_ecorr", "error"], rows_pred)
    _write(mae_path,  ["cell", "mae_kcal_mol"], rows_mae)

    # --- Figure ----------------------------------------------------------
    mae_lookup = {r["cell"]: r["mae_kcal_mol"] for r in rows_mae}

    # Shared axis limits from true_ecorr
    lo = float(true_ecorr.min()) - 0.5
    hi = float(true_ecorr.max()) + 0.5

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), sharex=True, sharey=True)
    cells_ordered = [["A", "B", "C"], ["D", "E", "F"]]

    for row_i, row_cells in enumerate(cells_ordered):
        for col_j, cell in enumerate(row_cells):
            ax = axes[row_i][col_j]
            cell_preds = [(r["ref_ecorr"], r["pred_ecorr"])
                          for r in rows_pred if r["cell"] == cell]
            refs  = np.array([x[0] for x in cell_preds])
            preds = np.array([x[1] for x in cell_preds])

            ax.scatter(refs, preds, s=14, alpha=0.65,
                       color=CELL_COLORS[cell], edgecolors="none", zorder=3)
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.9, alpha=0.5)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")

            mae_val = mae_lookup[cell]
            title = f"Cell {CELL_LABELS[cell]}\nMAE = {mae_val:.4f} kcal/mol"
            ax.set_title(title, fontsize=8.5)

            if col_j == 0:
                ax.set_ylabel(r"Predicted $\mathcal{E}_\mathrm{corr}$ / kcal mol$^{-1}$",
                               fontsize=9)
            if row_i == 1:
                ax.set_xlabel(r"Reference $\mathcal{E}_\mathrm{corr}$ / kcal mol$^{-1}$",
                               fontsize=9)

    fig.suptitle(
        "Six-cell ethane parity (seed 17, 800/100/100 split, JCTC protocol)",
        fontsize=10, y=1.01,
    )
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"ethane_parity_six_cells.{ext}"
        fig.savefig(out)
        print(f"  Saved {out}")

    plt.close(fig)
    print("\nDone.")


if __name__ == "__main__":
    run()

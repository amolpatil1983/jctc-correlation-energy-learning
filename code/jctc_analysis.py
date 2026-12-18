"""Target-variance analysis and reference-energy audit for JCTC.

Analyses
--------
integrity   Dataset integrity report for all publication datasets.
target_variance   Statistics on pair_sum_ref, pair_sum_mp2, pair_sum_delta
                  at molecular and pair level for all relevant species.
reference_audit   Pair-sum vs total CCSD(T)-HF energy comparison.

CLI
---
    python jctc_analysis.py --run integrity
    python jctc_analysis.py --run target_variance
    python jctc_analysis.py --run reference_audit
    python jctc_analysis.py --run all
    python jctc_analysis.py --run target_variance --debug   # fast subset
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import scipy.stats

from loader import HARTREE_TO_KCAL, Molecule, audit_dataset, load_dataset

RESULTS_DIR = Path(__file__).resolve().parent / "workspace" / "results" / "jctc"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Wrote {path}")


def _species_of(mol: Molecule) -> str:
    return re.sub(r"_\d+$", "", mol.mol_id)


def _compute_stats(values: np.ndarray, ddof: int = 1) -> dict:
    """Univariate statistics for a 1-D array."""
    if len(values) == 0:
        return {}
    q25, q75 = np.percentile(values, [25, 75])
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=ddof)),
        "var": float(np.var(values, ddof=ddof)),
        "iqr": float(q75 - q25),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "ddof": ddof,
    }


def _compute_regression(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson r and least-squares slope/intercept of y on x."""
    if len(x) < 2:
        return {"pearson_r": float("nan"), "slope": float("nan"), "intercept": float("nan")}
    r, _ = scipy.stats.pearsonr(x, y)
    slope, intercept, *_ = scipy.stats.linregress(x, y)
    return {"pearson_r": float(r), "slope": float(slope), "intercept": float(intercept)}


def _r_var(ref: np.ndarray, delta: np.ndarray, ddof: int = 1) -> float:
    """R_var = 1 - Var(delta) / Var(ref).

    Returns float (can be negative if delta is more variable than ref).
    """
    var_ref = float(np.var(ref, ddof=ddof))
    if var_ref == 0:
        return float("nan")
    var_delta = float(np.var(delta, ddof=ddof))
    return 1.0 - var_delta / var_ref


# ---------------------------------------------------------------------------
# 1. Integrity
# ---------------------------------------------------------------------------

def run_integrity(datasets: list[str] | None = None, verbose: bool = True) -> None:
    """Run integrity audit for each publication dataset and print summary."""
    if datasets is None:
        datasets = ["water", "alkanes"]

    all_clean = True
    for name in datasets:
        print(f"\n--- Auditing '{name}' ---")
        report = audit_dataset(name)
        print(report.summary())
        if not report.is_clean():
            all_clean = False

    if all_clean:
        print("\nAll datasets: CLEAN")
    else:
        print("\nWarning: integrity issues found — see above.")


# ---------------------------------------------------------------------------
# 2. Target-variance analysis
# ---------------------------------------------------------------------------

def _molecular_variance_rows(
    molecules: list[Molecule],
    group_label: str,
    dataset_label: str,
) -> list[dict]:
    """Compute molecular-level variance statistics for one group."""
    if not molecules:
        return []

    ref  = np.array([m.pair_sum_ref   * HARTREE_TO_KCAL for m in molecules])
    mp2  = np.array([m.pair_sum_mp2   * HARTREE_TO_KCAL for m in molecules])
    delta = np.array([m.pair_sum_delta * HARTREE_TO_KCAL for m in molecules])

    rows = []
    for label, values in [("pair_sum_ref", ref), ("pair_sum_mp2", mp2), ("pair_sum_delta", delta)]:
        row = {"dataset": dataset_label, "group": group_label, "quantity": label, "level": "molecular"}
        row.update(_compute_stats(values))
        rows.append(row)

    # Cross-quantity statistics
    reg = _compute_regression(mp2, ref)
    rv = _r_var(ref, delta)
    rows.append({
        "dataset": dataset_label, "group": group_label, "quantity": "regression_mp2_vs_ref",
        "level": "molecular", "count": len(molecules),
        "pearson_r": reg["pearson_r"], "slope": reg["slope"], "intercept": reg["intercept"],
        "r_var": rv,
        "mean": float("nan"), "std": float("nan"), "var": float("nan"),
        "iqr": float("nan"), "min": float("nan"), "max": float("nan"), "ddof": 1,
    })
    return rows


def _pair_variance_rows(
    molecules: list[Molecule],
    group_label: str,
    dataset_label: str,
    pair_class: str,  # 'diagonal' or 'offdiagonal'
) -> list[dict]:
    """Compute pair-level variance statistics (pooled, with note on weighting).

    Two summaries:
    - pair_pooled: all pairs pooled across molecules (contribution-weighted)
    - mol_averaged: statistics per molecule then averaged (molecule-weighted)
    """
    if not molecules:
        return []

    ref_parts, mp2_parts, delta_parts = [], [], []
    per_mol_stats = []  # for molecule-weighted summary

    for mol in molecules:
        if pair_class == "diagonal":
            ref_p  = mol.pair_e_diag_ref  * HARTREE_TO_KCAL if mol.pair_e_diag_ref  is not None else None
            mp2_p  = mol.pair_e_diag_mp2  * HARTREE_TO_KCAL
        else:
            ref_p  = mol.pair_e_offdiag_ref * HARTREE_TO_KCAL if mol.pair_e_offdiag_ref is not None else None
            mp2_p  = mol.pair_e_offdiag_mp2 * HARTREE_TO_KCAL

        if ref_p is None:
            continue

        delta_p = ref_p - mp2_p
        ref_parts.append(ref_p)
        mp2_parts.append(mp2_p)
        delta_parts.append(delta_p)

        # Per-molecule statistics
        for label, vals in [("pair_sum_ref", ref_p), ("pair_sum_mp2", mp2_p), ("pair_sum_delta", delta_p)]:
            s = _compute_stats(vals)
            s["mol_id"] = mol.mol_id
            s["quantity"] = label
            per_mol_stats.append(s)

    if not ref_parts:
        return []

    ref_pool   = np.concatenate(ref_parts)
    mp2_pool   = np.concatenate(mp2_parts)
    delta_pool = np.concatenate(delta_parts)

    rows = []
    for label, pool in [("pair_sum_ref", ref_pool), ("pair_sum_mp2", mp2_pool),
                         ("pair_sum_delta", delta_pool)]:
        row = {
            "dataset": dataset_label, "group": group_label, "quantity": label,
            "level": f"{pair_class}_pair_pooled",
            "weighting": "contribution",
        }
        row.update(_compute_stats(pool))
        rows.append(row)

    # R_var pooled
    rv = _r_var(ref_pool, delta_pool)
    reg = _compute_regression(mp2_pool, ref_pool)
    rows.append({
        "dataset": dataset_label, "group": group_label, "quantity": "regression_mp2_vs_ref",
        "level": f"{pair_class}_pair_pooled", "weighting": "contribution",
        "count": len(ref_pool), "r_var": rv,
        "pearson_r": reg["pearson_r"], "slope": reg["slope"], "intercept": reg["intercept"],
        "mean": float("nan"), "std": float("nan"), "var": float("nan"),
        "iqr": float("nan"), "min": float("nan"), "max": float("nan"), "ddof": 1,
    })

    # Molecule-averaged summary (mean of per-molecule R_var)
    mol_rvars = []
    mol_refs   = [s for s in per_mol_stats if s["quantity"] == "pair_sum_ref"]
    mol_deltas = [s for s in per_mol_stats if s["quantity"] == "pair_sum_delta"]
    mol_pair_ref   = {s["mol_id"]: s for s in mol_refs}
    mol_pair_delta = {s["mol_id"]: s for s in mol_deltas}
    for mol_id in mol_pair_ref:
        vr = mol_pair_ref[mol_id].get("var", 0)
        vd = mol_pair_delta.get(mol_id, {}).get("var", 0)
        if vr and vr > 0:
            mol_rvars.append(1.0 - vd / vr)
    if mol_rvars:
        rows.append({
            "dataset": dataset_label, "group": group_label,
            "quantity": "r_var_mol_averaged",
            "level": f"{pair_class}_pair_mol_averaged", "weighting": "molecule",
            "count": len(mol_rvars), "mean": float(np.mean(mol_rvars)),
            "std": float(np.std(mol_rvars, ddof=1)) if len(mol_rvars) > 1 else 0.0,
            "var": float(np.var(mol_rvars, ddof=1)) if len(mol_rvars) > 1 else 0.0,
            "min": float(np.min(mol_rvars)), "max": float(np.max(mol_rvars)),
            "iqr": float(np.nan), "ddof": 1,
            "r_var": float(np.mean(mol_rvars)),
            "pearson_r": float("nan"), "slope": float("nan"), "intercept": float("nan"),
        })
    return rows


def run_target_variance(debug: bool = False) -> None:
    """Compute and save target-variance analysis tables.

    Outputs
    -------
    workspace/results/jctc/target_variance_molecular.csv
    workspace/results/jctc/target_variance_pairs.csv
    workspace/results/jctc/target_regression.csv
    """
    print("Loading datasets for target-variance analysis ...")
    water_mols = load_dataset("water")
    alkane_mols = load_dataset("alkanes")
    if debug:
        water_mols = water_mols[:50]
        alkane_mols = alkane_mols[:100]

    # Group alkanes by species
    by_species: dict[str, list[Molecule]] = {}
    for mol in alkane_mols:
        sp = _species_of(mol)
        by_species.setdefault(sp, []).append(mol)

    mol_rows: list[dict] = []
    pair_rows: list[dict] = []
    reg_rows: list[dict] = []

    # Water
    print("  Computing water molecular statistics ...")
    mol_rows.extend(_molecular_variance_rows(water_mols, "water", "water"))
    for pair_class in ("diagonal", "offdiagonal"):
        pair_rows.extend(_pair_variance_rows(water_mols, "water", "water", pair_class))

    # Per alkane species
    alkane_species = ["methane", "ethane", "propane", "butane", "isobutane"]
    for sp in alkane_species:
        mols = by_species.get(sp, [])
        print(f"  Computing {sp} molecular statistics ({len(mols)} molecules) ...")
        mol_rows.extend(_molecular_variance_rows(mols, sp, "alkanes"))
        for pair_class in ("diagonal", "offdiagonal"):
            pair_rows.extend(_pair_variance_rows(mols, sp, "alkanes", pair_class))

    # All alkanes combined
    print(f"  Computing mixed-alkane statistics ({len(alkane_mols)} molecules) ...")
    mol_rows.extend(_molecular_variance_rows(alkane_mols, "all_alkanes", "alkanes"))
    for pair_class in ("diagonal", "offdiagonal"):
        pair_rows.extend(_pair_variance_rows(alkane_mols, "all_alkanes", "alkanes", pair_class))

    # Regression rows (pulled from mol_rows entries with quantity==regression_mp2_vs_ref)
    reg_fields = ["dataset", "group", "quantity", "level", "count",
                  "pearson_r", "slope", "intercept", "r_var"]
    reg_rows = [
        {k: r.get(k, float("nan")) for k in reg_fields}
        for r in mol_rows + pair_rows
        if r.get("quantity") in ("regression_mp2_vs_ref", "r_var_mol_averaged")
    ]

    # Filter out regression rows from mol_rows/pair_rows for the clean CSV
    mol_rows_clean = [r for r in mol_rows if r.get("quantity") != "regression_mp2_vs_ref"]
    pair_rows_clean = [r for r in pair_rows if r.get("quantity") not in
                       ("regression_mp2_vs_ref", "r_var_mol_averaged")]

    mol_fields = ["dataset", "group", "quantity", "level", "count",
                  "mean", "std", "var", "iqr", "min", "max", "ddof"]
    pair_fields = ["dataset", "group", "quantity", "level", "weighting", "count",
                   "mean", "std", "var", "iqr", "min", "max", "ddof"]

    _write_csv(RESULTS_DIR / "target_variance_molecular.csv", mol_fields, mol_rows_clean)
    _write_csv(RESULTS_DIR / "target_variance_pairs.csv", pair_fields, pair_rows_clean)
    _write_csv(RESULTS_DIR / "target_regression.csv", reg_fields, reg_rows)
    print("Target-variance analysis complete.")


# ---------------------------------------------------------------------------
# 3. Reference energy audit
# ---------------------------------------------------------------------------

def run_reference_audit(debug: bool = False) -> None:
    """Compute pair_sum_ref vs total CCSD(T)-HF energy audit.

    Outputs
    -------
    workspace/results/jctc/reference_audit_per_geometry.csv
    workspace/results/jctc/reference_audit_summary.csv
    """
    print("Loading datasets for reference-energy audit ...")
    water_mols = load_dataset("water")
    alkane_mols = load_dataset("alkanes")
    if debug:
        water_mols = water_mols[:30]
        alkane_mols = alkane_mols[:50]

    all_mols = [("water", "water", m) for m in water_mols]
    for mol in alkane_mols:
        sp = _species_of(mol)
        all_mols.append(("alkanes", sp, mol))

    per_geom_rows = []
    for dataset, species, mol in all_mols:
        if mol.e_ref is None:
            continue
        pair_sum_ref_kcal = mol.pair_sum_ref * HARTREE_TO_KCAL
        total_corr_kcal   = mol.e_corr       * HARTREE_TO_KCAL
        delta_ref_kcal    = pair_sum_ref_kcal - total_corr_kcal

        per_geom_rows.append({
            "dataset": dataset,
            "species": species,
            "mol_id": mol.mol_id,
            "n_occ": mol.n_occ,
            "pair_sum_ref_kcal": round(pair_sum_ref_kcal, 8),
            "total_corr_kcal": round(total_corr_kcal, 8),
            "delta_ref_kcal": round(delta_ref_kcal, 8),
        })

    per_geom_fields = ["dataset", "species", "mol_id", "n_occ",
                       "pair_sum_ref_kcal", "total_corr_kcal", "delta_ref_kcal"]
    _write_csv(RESULTS_DIR / "reference_audit_per_geometry.csv", per_geom_fields, per_geom_rows)

    # Summary statistics
    import pandas as pd
    df = pd.DataFrame(per_geom_rows)
    summary_rows = []

    def _summary_group(sub_df, dataset, species):
        if len(sub_df) == 0:
            return
        delta = sub_df["delta_ref_kcal"].values
        ref   = sub_df["pair_sum_ref_kcal"].values
        corr  = sub_df["total_corr_kcal"].values
        reg   = _compute_regression(ref, corr)
        row = {
            "dataset": dataset,
            "species": species,
            "count": len(sub_df),
            "mean_delta": float(np.mean(delta)),
            "std_delta": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
            "mae_delta": float(np.mean(np.abs(delta))),
            "rmse_delta": float(np.sqrt(np.mean(delta**2))),
            "min_delta": float(np.min(delta)),
            "max_delta": float(np.max(delta)),
            "max_abs_delta": float(np.max(np.abs(delta))),
            "pearson_r_pairvstotal": reg["pearson_r"],
            "slope": reg["slope"],
            "intercept": reg["intercept"],
            "corr_with_nocc": float(scipy.stats.pearsonr(sub_df["n_occ"].values, delta)[0])
            if len(delta) > 1 else float("nan"),
            "corr_with_pairsum": float(scipy.stats.pearsonr(ref, delta)[0])
            if len(delta) > 1 else float("nan"),
        }
        summary_rows.append(row)

    # Overall
    _summary_group(df, "all", "all")
    # Per dataset
    for ds in df["dataset"].unique():
        _summary_group(df[df["dataset"] == ds], ds, "all")
    # Per species
    for sp in sorted(df["species"].unique()):
        sub = df[df["species"] == sp]
        _summary_group(sub, sub["dataset"].iloc[0], sp)

    summary_fields = ["dataset", "species", "count",
                      "mean_delta", "std_delta", "mae_delta", "rmse_delta",
                      "min_delta", "max_delta", "max_abs_delta",
                      "pearson_r_pairvstotal", "slope", "intercept",
                      "corr_with_nocc", "corr_with_pairsum"]
    _write_csv(RESULTS_DIR / "reference_audit_summary.csv", summary_fields, summary_rows)
    print("Reference-energy audit complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--run",
        choices=["integrity", "target_variance", "reference_audit", "all"],
        default="all",
    )
    p.add_argument("--debug", action="store_true",
                   help="Use a small data subset to test code paths quickly.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.run in ("integrity", "all"):
        run_integrity(["water", "alkanes"])
    if args.run in ("target_variance", "all"):
        run_target_variance(debug=args.debug)
    if args.run in ("reference_audit", "all"):
        run_reference_audit(debug=args.debug)
    return 0


if __name__ == "__main__":
    sys.exit(main())

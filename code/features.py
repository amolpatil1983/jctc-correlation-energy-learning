"""Feature assembly for the four benchmark cells.

Cells A, B — molecule-level: sum-pool all pair features into one vector.
Cells C, D — pair-level: return stacked pair features and corresponding targets.

All targets are returned in kcal/mol.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from loader import HARTREE_TO_KCAL, Molecule

CellName = Literal["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# Molecule-level (Cells A and B)
# ---------------------------------------------------------------------------

def molecule_features(mol: Molecule) -> np.ndarray:
    """Sum-pool diagonal and off-diagonal pair features into one vector.

    Returns a vector of length 709 + 811 = 1520.
    Sum pooling preserves size extensivity at the feature level
    and is the natural molecule-level representation.
    """
    diag_sum = mol.feat_diag.sum(axis=0)       # (709,)
    offdiag_sum = mol.feat_offdiag.sum(axis=0) # (811,)
    return np.concatenate([diag_sum, offdiag_sum])  # (1520,)


def molecule_target(mol: Molecule, cell: CellName) -> float:
    """Return the molecular-level target for Cells A or B [kcal/mol].

    Both cells use the VALENCE correlation energy (pair_sum) as the target,
    matching the original MOB-ML definition and ensuring a fair cross-cell
    comparison. The all-electron energy.dat values are NOT used as targets
    because they include core correlation excluded from the pair energies.

    Cell A: pair_sum_ref  (valence CCSD(T) correlation energy)
    Cell B: pair_sum_delta = pair_sum_ref - pair_sum_mp2  (valence MP2 residual)
    """
    if cell == "A":
        return mol.pair_sum_ref * HARTREE_TO_KCAL
    if cell == "B":
        return mol.pair_sum_delta * HARTREE_TO_KCAL
    raise ValueError(f"molecule_target called for pair-level cell '{cell}'")


def build_molecule_dataset(
    molecules: list[Molecule],
    cell: CellName,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) for Cells A or B.

    Returns
    -------
    X : (n_mol, 1520)
    y : (n_mol,)  in kcal/mol
    """
    X = np.stack([molecule_features(m) for m in molecules])
    y = np.array([molecule_target(m, cell) for m in molecules])
    return X, y


# ---------------------------------------------------------------------------
# Pair-level (Cells C and D)
# ---------------------------------------------------------------------------

def pair_targets(mol: Molecule, cell: CellName) -> tuple[np.ndarray, np.ndarray]:
    """Return (diag_targets, offdiag_targets) for one molecule [kcal/mol].

    Cell C: CCSD(T) pair energy - MP2 pair energy  (the pair-level residual)
    Cell D: CCSD(T) pair energy directly
    """
    if cell == "D":
        t_diag = mol.pair_e_diag_ref * HARTREE_TO_KCAL
        t_offdiag = mol.pair_e_offdiag_ref * HARTREE_TO_KCAL
    elif cell == "C":
        t_diag = (mol.pair_e_diag_ref - mol.pair_e_diag_mp2) * HARTREE_TO_KCAL
        t_offdiag = (mol.pair_e_offdiag_ref - mol.pair_e_offdiag_mp2) * HARTREE_TO_KCAL
    else:
        raise ValueError(f"pair_targets called for molecule-level cell '{cell}'")
    return t_diag, t_offdiag


def build_pair_dataset(
    molecules: list[Molecule],
    cell: CellName,
    max_diag: int = 2000,
    max_offdiag: int = 5000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build stacked pair-level (X, y) arrays for Cells C or D.

    SAMPLING POLICY: GLOBAL (pooled uniform sampling).
    All pairs from all molecules are pooled into one flat list.  If the
    total exceeds the budget, a uniform random subsample is drawn from the
    pooled list.  Larger molecules contribute more candidate pairs in
    proportion to their pair count.

    For explicit molecule-balanced or species-balanced sampling, use
    sampling.sample_pairs() with policy='molecule_balanced' or
    'species_balanced'.

    Parameters
    ----------
    molecules : list of Molecule
    cell : 'C' or 'D'
    max_diag : int
        Maximum number of diagonal pairs in the training set.
    max_offdiag : int
        Maximum number of off-diagonal pairs in the training set.
    rng : numpy Generator, optional
        For reproducibility.

    Returns
    -------
    X_diag : (n_diag, 709)
    y_diag : (n_diag,)
    X_offdiag : (n_offdiag, 811)
    y_offdiag : (n_offdiag,)
    """
    if rng is None:
        rng = np.random.default_rng(17)

    all_feat_diag: list[np.ndarray] = []
    all_feat_offdiag: list[np.ndarray] = []
    all_y_diag: list[np.ndarray] = []
    all_y_offdiag: list[np.ndarray] = []

    for mol in molecules:
        t_diag, t_offdiag = pair_targets(mol, cell)
        all_feat_diag.append(mol.feat_diag)
        all_feat_offdiag.append(mol.feat_offdiag)
        all_y_diag.append(t_diag)
        all_y_offdiag.append(t_offdiag)

    X_diag = np.concatenate(all_feat_diag, axis=0)
    y_diag = np.concatenate(all_y_diag, axis=0)
    X_offdiag = np.concatenate(all_feat_offdiag, axis=0)
    y_offdiag = np.concatenate(all_y_offdiag, axis=0)

    # Subsample if over budget
    if len(y_diag) > max_diag:
        idx = rng.choice(len(y_diag), size=max_diag, replace=False)
        X_diag, y_diag = X_diag[idx], y_diag[idx]

    if len(y_offdiag) > max_offdiag:
        idx = rng.choice(len(y_offdiag), size=max_offdiag, replace=False)
        X_offdiag, y_offdiag = X_offdiag[idx], y_offdiag[idx]

    return X_diag, y_diag, X_offdiag, y_offdiag


def molecule_prediction_from_pairs(
    mol: Molecule,
    pred_diag: np.ndarray,
    pred_offdiag: np.ndarray,
    cell: CellName,
) -> float:
    """Reconstruct molecular energy prediction from pair predictions [kcal/mol].

    For Cell D: prediction is the sum of pair energy predictions.
    For Cell C: prediction is sum(pair_mp2) + sum(pair_residual_predictions),
                where sum(pair_mp2) is computed from the stored MP2 pair labels.
    """
    pair_sum = float(pred_diag.sum() + pred_offdiag.sum())
    if cell == "D":
        return pair_sum
    # Cell C: add back the MP2 baseline at pair level
    mp2_sum = (
        mol.pair_e_diag_mp2.sum() + mol.pair_e_offdiag_mp2.sum()
    ) * HARTREE_TO_KCAL
    return pair_sum + mp2_sum

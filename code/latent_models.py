"""Latent pair-additive kernel models — Cells E and F.

Cell E: targets pair_sum_ref.
Cell F: targets pair_sum_delta; MP2 pair sum is restored at prediction.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse as sp_sparse
from sklearn.preprocessing import StandardScaler

from loader import HARTREE_TO_KCAL, Molecule

_ALPHA_GRID = [1e-6, 1e-5, 1e-4, 1e-3]
_GAMMA_MULTIPLIERS = [0.25, 0.5, 1.0, 2.0, 4.0]
_W_OFF_GRID_PRIMARY = [1.0]
_W_OFF_GRID_SENSITIVITY = [0.25, 0.5, 1.0, 2.0, 4.0]
_BLOCK_SIZE = 512


def _build_membership_matrix(mol_idx: np.ndarray, n_mol: int, n_total: int) -> sp_sparse.csr_matrix:
    rows = mol_idx
    cols = np.arange(n_total)
    data = np.ones(n_total, dtype=np.float64)
    return sp_sparse.csr_matrix((data, (rows, cols)), shape=(n_mol, n_total))


def _compute_molecular_kernels(
    X_rows: np.ndarray,
    mol_idx_rows: np.ndarray,
    n_mol_rows: int,
    X_cols: np.ndarray,
    mol_idx_cols: np.ndarray,
    n_mol_cols: int,
    gamma_values: list[float],
    block_size: int = _BLOCK_SIZE,
) -> dict[float, np.ndarray]:
    n_total_rows = len(X_rows)
    n_total_cols = len(X_cols)
    M_cols = _build_membership_matrix(mol_idx_cols, n_mol_cols, n_total_cols)
    sq_norms_rows = np.einsum("ij,ij->i", X_rows, X_rows)
    sq_norms_cols = np.einsum("ij,ij->i", X_cols, X_cols)
    K_mols = {g: np.zeros((n_mol_rows, n_mol_cols), dtype=np.float64) for g in gamma_values}

    for i_start in range(0, n_total_rows, block_size):
        i_end = min(i_start + block_size, n_total_rows)
        X_block = X_rows[i_start:i_end]
        mol_block = mol_idx_rows[i_start:i_end]
        D2 = (sq_norms_rows[i_start:i_end, None]
              - 2.0 * (X_block @ X_cols.T)
              + sq_norms_cols[None, :])
        np.maximum(D2, 0.0, out=D2)

        for gamma in gamma_values:
            K_block = np.exp(-gamma * D2)
            aggregated = K_block @ M_cols.T
            np.add.at(K_mols[gamma], mol_block, aggregated)

    return K_mols


def _concat_environments(molecules: list[Molecule], mode: str) -> tuple[np.ndarray, np.ndarray]:
    parts = []
    mol_indices = []
    for i, mol in enumerate(molecules):
        arr = mol.feat_diag if mode == "diag" else mol.feat_offdiag
        parts.append(arr)
        mol_indices.append(np.full(len(arr), i, dtype=np.int32))

    if not parts:
        d = 709 if mode == "diag" else 811
        return np.empty((0, d)), np.empty(0, dtype=np.int32)

    X = np.concatenate(parts, axis=0)
    mol_idx = np.concatenate(mol_indices)
    return X, mol_idx


@dataclass
class LatentFitMetadata:
    alpha: float
    gamma_mult_diag: float
    gamma_mult_off: float
    w_off: float
    val_mae: float
    n_train_mol: int
    n_total_diag: int
    n_total_off: int
    gram_build_time_s: float
    solve_time_s: float
    cell: str


@dataclass
class LatentKRR:
    """Cells E and F — latent pair-additive kernel model."""

    cell: str
    w_off_grid: list[float] = field(default_factory=lambda: list(_W_OFF_GRID_PRIMARY))
    rng_seed: int = 17

    scaler_diag: StandardScaler = field(default_factory=StandardScaler)
    scaler_offdiag: StandardScaler = field(default_factory=StandardScaler)
    coefficients: Optional[np.ndarray] = field(default=None)
    train_molecules: Optional[list[Molecule]] = field(default=None)
    metadata: Optional[LatentFitMetadata] = field(default=None)

    _K_diag_train: dict[float, np.ndarray] = field(default_factory=dict)
    _K_off_train: dict[float, np.ndarray] = field(default_factory=dict)
    _X_diag_std: Optional[np.ndarray] = field(default=None)
    _mol_idx_diag: Optional[np.ndarray] = field(default=None)
    _X_off_std: Optional[np.ndarray] = field(default=None)
    _mol_idx_off: Optional[np.ndarray] = field(default=None)
    _n_train: int = field(default=0)
    _best_alpha: float = field(default=1e-4)
    _best_gamma_d: float = field(default=1.0)
    _best_gamma_o: float = field(default=1.0)
    _best_w_off: float = field(default=1.0)

    def _make_targets(self, molecules: list[Molecule]) -> np.ndarray:
        if self.cell == "E":
            return np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in molecules])
        return np.array([m.pair_sum_delta * HARTREE_TO_KCAL for m in molecules])

    def _restore_mp2(self, raw_pred: np.ndarray, molecules: list[Molecule]) -> np.ndarray:
        if self.cell == "E":
            return raw_pred
        mp2 = np.array([m.pair_sum_mp2 * HARTREE_TO_KCAL for m in molecules])
        return raw_pred + mp2

    def fit(self, train: list[Molecule], val: list[Molecule]) -> None:
        t0 = time.time()
        n_train = len(train)
        self._n_train = n_train
        self.train_molecules = list(train)

        y_train = self._make_targets(train)
        y_val   = self._make_targets(val)

        X_diag_raw, mol_idx_d = _concat_environments(train, "diag")
        X_off_raw,  mol_idx_o = _concat_environments(train, "offdiag")

        self.scaler_diag.fit(X_diag_raw)
        self.scaler_offdiag.fit(X_off_raw)

        X_diag_std = self.scaler_diag.transform(X_diag_raw)
        X_off_std  = self.scaler_offdiag.transform(X_off_raw)

        self._X_diag_std = X_diag_std
        self._mol_idx_diag = mol_idx_d
        self._X_off_std  = X_off_std
        self._mol_idx_off = mol_idx_o

        n_d = X_diag_std.shape[1]
        n_o = X_off_std.shape[1]
        gamma_values_d = [c / n_d for c in _GAMMA_MULTIPLIERS]
        gamma_values_o = [c / n_o for c in _GAMMA_MULTIPLIERS]

        t_gram = time.time()
        K_diag_train = _compute_molecular_kernels(
            X_diag_std, mol_idx_d, n_train,
            X_diag_std, mol_idx_d, n_train,
            gamma_values_d,
        )
        K_off_train = _compute_molecular_kernels(
            X_off_std, mol_idx_o, n_train,
            X_off_std, mol_idx_o, n_train,
            gamma_values_o,
        )
        for g in gamma_values_d:
            K = K_diag_train[g]
            K_diag_train[g] = (K + K.T) * 0.5
        for g in gamma_values_o:
            K = K_off_train[g]
            K_off_train[g] = (K + K.T) * 0.5
        self._K_diag_train = K_diag_train
        self._K_off_train  = K_off_train
        gram_time = time.time() - t_gram

        X_diag_val_raw, mol_idx_d_val = _concat_environments(val, "diag")
        X_off_val_raw,  mol_idx_o_val = _concat_environments(val, "offdiag")
        X_diag_val_std = self.scaler_diag.transform(X_diag_val_raw)
        X_off_val_std  = self.scaler_offdiag.transform(X_off_val_raw)
        n_val = len(val)

        K_diag_val = _compute_molecular_kernels(
            X_diag_val_std, mol_idx_d_val, n_val,
            X_diag_std,     mol_idx_d,     n_train,
            gamma_values_d,
        )
        K_off_val = _compute_molecular_kernels(
            X_off_val_std,  mol_idx_o_val, n_val,
            X_off_std,      mol_idx_o,     n_train,
            gamma_values_o,
        )

        t_solve = time.time()
        best_mae = np.inf
        best_alpha = _ALPHA_GRID[0]
        best_gd = gamma_values_d[0]
        best_go = gamma_values_o[0]
        best_wo = self.w_off_grid[0]
        best_c_d = _GAMMA_MULTIPLIERS[0]
        best_c_o = _GAMMA_MULTIPLIERS[0]

        for alpha, (c_d, gd), (c_o, go), w_off in itertools.product(
            _ALPHA_GRID,
            zip(_GAMMA_MULTIPLIERS, gamma_values_d),
            zip(_GAMMA_MULTIPLIERS, gamma_values_o),
            self.w_off_grid,
        ):
            K_train = K_diag_train[gd] + w_off * K_off_train[go]
            K_val_tr = K_diag_val[gd] + w_off * K_off_val[go]

            try:
                K_reg = K_train + alpha * np.eye(n_train)
                coeffs = np.linalg.solve(K_reg, y_train)
            except np.linalg.LinAlgError:
                continue

            pred_val_raw = K_val_tr @ coeffs
            pred_val = self._restore_mp2(pred_val_raw, val)
            true_val = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in val])
            mae = float(np.mean(np.abs(pred_val - true_val)))

            better = mae < best_mae - 1e-15
            if not better and np.isclose(mae, best_mae, rtol=1e-12):
                better = (alpha > best_alpha
                          or (alpha == best_alpha and c_d < best_c_d)
                          or (alpha == best_alpha and c_d == best_c_d and c_o < best_c_o))
            if better:
                best_mae = mae
                best_alpha = alpha
                best_gd = gd
                best_go = go
                best_wo = w_off
                best_c_d = c_d
                best_c_o = c_o

        K_best = K_diag_train[best_gd] + best_wo * K_off_train[best_go]
        self.coefficients = np.linalg.solve(K_best + best_alpha * np.eye(n_train), y_train)
        solve_time = time.time() - t_solve

        self._best_alpha = best_alpha
        self._best_gamma_d = best_gd
        self._best_gamma_o = best_go
        self._best_w_off = best_wo

        self.metadata = LatentFitMetadata(
            alpha=best_alpha,
            gamma_mult_diag=best_c_d,
            gamma_mult_off=best_c_o,
            w_off=best_wo,
            val_mae=best_mae,
            n_train_mol=n_train,
            n_total_diag=len(X_diag_std),
            n_total_off=len(X_off_std),
            gram_build_time_s=gram_time,
            solve_time_s=solve_time,
            cell=self.cell,
        )

    def predict(self, molecules: list[Molecule]) -> np.ndarray:
        X_diag_raw, mol_idx_d = _concat_environments(molecules, "diag")
        X_off_raw,  mol_idx_o = _concat_environments(molecules, "offdiag")
        X_diag_std = self.scaler_diag.transform(X_diag_raw)
        X_off_std  = self.scaler_offdiag.transform(X_off_raw)
        n_test = len(molecules)
        n_train = self._n_train

        K_diag_test = _compute_molecular_kernels(
            X_diag_std,       mol_idx_d,          n_test,
            self._X_diag_std, self._mol_idx_diag, n_train,
            [self._best_gamma_d],
        )[self._best_gamma_d]

        K_off_test = _compute_molecular_kernels(
            X_off_std,       mol_idx_o,          n_test,
            self._X_off_std, self._mol_idx_off,  n_train,
            [self._best_gamma_o],
        )[self._best_gamma_o]

        K_test = K_diag_test + self._best_w_off * K_off_test
        raw_pred = K_test @ self.coefficients
        return self._restore_mp2(raw_pred, molecules)

    def mae_ecorr(self, molecules: list[Molecule]) -> float:
        pred = self.predict(molecules)
        true = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in molecules])
        return float(np.mean(np.abs(pred - true)))

"""KRR models for all four benchmark cells.

Cell A — MolecularKRR, target = valence E_corr  (pair_sum_ref)
Cell B — MolecularKRR, target = valence delta    (pair_sum_delta = pair_sum_ref - pair_sum_mp2)
Cell C — PairwiseKRR,  target = pair CCSD(T) - pair MP2  (per pair)
Cell D — PairwiseKRR,  target = pair CCSD(T)             (per pair)

All cells use kernel ridge regression (KRR) with an RBF kernel, matching
the spirit of the original MOB-ML implementation. Features are standardised
(zero mean, unit variance) before fitting. Hyperparameters are selected by
grid search on a held-out validation set identically for all four cells —
no cell-specific tuning is performed.

For pair-level cells (C, D), training pools pairs from all training molecules
with a random subsample budget (max_diag=2000, max_offdiag=5000) to keep the
KRR kernel matrix tractable. Prediction sums pair estimates per molecule.

Selection objectives for Cells C/D:
  pair_mae                 — select diagonal and off-diagonal models independently
                             by pair-level validation MAE (original behaviour)
  reconstructed_molecular_mae — cache all candidate predictions, then select the
                             diagonal/off-diagonal combination that minimises the
                             reconstructed molecular validation MAE (preferred for
                             manuscript because it aligns with the reported metric)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

from features import (
    CellName,
    build_molecule_dataset,
    molecule_features,
    molecule_prediction_from_pairs,
    pair_targets,
)
from loader import HARTREE_TO_KCAL, Molecule
from sampling import PairSample, sample_pairs

_ALPHA_GRID = [1e-6, 1e-5, 1e-4, 1e-3]
_GAMMA_MULTIPLIERS = [0.25, 0.5, 1.0, 2.0, 4.0]

SelectionObjective = Literal["pair_mae", "reconstructed_molecular_mae"]
SamplingPolicy = Literal["global", "molecule_balanced", "species_balanced"]


@dataclass
class FitMetadata:
    alpha: float
    gamma: float
    gamma_multiplier: float
    val_mae: float
    n_train: int
    selection_objective: str


def _fit_krr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scaler: StandardScaler,
) -> tuple[KernelRidge, FitMetadata]:
    """Grid-search KRR hyperparameters on validation MAE; return model + metadata."""
    X_tr = scaler.transform(X_train)
    X_v  = scaler.transform(X_val)

    n_features = X_tr.shape[1]
    gamma_grid = [c / n_features for c in _GAMMA_MULTIPLIERS]

    best_mae = np.inf
    best_model: Optional[KernelRidge] = None
    best_alpha = _ALPHA_GRID[0]
    best_gamma = gamma_grid[0]
    best_c = _GAMMA_MULTIPLIERS[0]

    for (alpha, (c, gamma)) in itertools.product(
        _ALPHA_GRID, zip(_GAMMA_MULTIPLIERS, gamma_grid)
    ):
        model = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
        model.fit(X_tr, y_train)
        mae = float(np.mean(np.abs(model.predict(X_v) - y_val)))
        if mae < best_mae or (
            np.isclose(mae, best_mae, rtol=1e-12)
            and (alpha > best_alpha or (alpha == best_alpha and c < best_c))
        ):
            best_mae = mae
            best_model = model
            best_alpha = alpha
            best_gamma = gamma
            best_c = c

    metadata = FitMetadata(
        alpha=best_alpha,
        gamma=best_gamma,
        gamma_multiplier=best_c,
        val_mae=best_mae,
        n_train=len(y_train),
        selection_objective="pair_mae",
    )
    return best_model, metadata


@dataclass
class MolecularKRR:
    """KRR at molecule level for Cells A and B."""

    cell: CellName
    scaler: StandardScaler = field(default_factory=StandardScaler)
    model: Optional[KernelRidge] = field(default=None)
    metadata: Optional[FitMetadata] = field(default=None)

    def fit(self, train: list[Molecule], val: list[Molecule]) -> None:
        X_train, y_train = build_molecule_dataset(train, self.cell)
        X_val,   y_val   = build_molecule_dataset(val,   self.cell)
        self.scaler.fit(X_train)
        self.model, self.metadata = _fit_krr(X_train, y_train, X_val, y_val, self.scaler)

    def predict(self, molecules: list[Molecule]) -> np.ndarray:
        X = np.stack([molecule_features(m) for m in molecules])
        return self.model.predict(self.scaler.transform(X))

    def mae_ecorr(self, molecules: list[Molecule]) -> float:
        pred_target = self.predict(molecules)
        true_ecorr  = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in molecules])

        if self.cell == "A":
            pred_ecorr = pred_target
        else:
            mp2 = np.array([m.pair_sum_mp2 * HARTREE_TO_KCAL for m in molecules])
            pred_ecorr = pred_target + mp2

        return float(np.mean(np.abs(pred_ecorr - true_ecorr)))


@dataclass
class PairwiseKRR:
    """KRR at pair level for Cells C and D."""

    cell: CellName
    max_diag: int = 2000
    max_offdiag: int = 5000
    rng_seed: int = 17
    sampling_policy: SamplingPolicy = "global"
    selection_objective: SelectionObjective = "pair_mae"

    scaler_diag: StandardScaler = field(default_factory=StandardScaler)
    scaler_offdiag: StandardScaler = field(default_factory=StandardScaler)
    model_diag: Optional[KernelRidge] = field(default=None)
    model_offdiag: Optional[KernelRidge] = field(default=None)
    metadata_diag: Optional[FitMetadata] = field(default=None)
    metadata_offdiag: Optional[FitMetadata] = field(default=None)
    pair_sample: Optional[PairSample] = field(default=None)

    def fit(self, train: list[Molecule], val: list[Molecule]) -> None:
        rng = np.random.default_rng(self.rng_seed)
        ps = sample_pairs(
            train, self.cell,
            max_diag=self.max_diag, max_offdiag=self.max_offdiag,
            policy=self.sampling_policy, rng=rng, seed=self.rng_seed,
        )
        self.pair_sample = ps
        self.scaler_diag.fit(ps.X_diag)
        self.scaler_offdiag.fit(ps.X_offdiag)

        if self.selection_objective == "pair_mae":
            self._fit_pair_mae(ps, val, rng)
        else:
            self._fit_molecular_mae(ps, val)

    def _fit_pair_mae(
        self,
        ps: PairSample,
        val: list[Molecule],
        rng: np.random.Generator,
    ) -> None:
        """Original protocol: select diag and offdiag models independently."""
        val_rng = np.random.default_rng(self.rng_seed + 1)
        ps_val = sample_pairs(
            val, self.cell,
            max_diag=100_000, max_offdiag=200_000,
            policy="global", rng=val_rng,
        )

        self.model_diag, self.metadata_diag = _fit_krr(
            ps.X_diag, ps.y_diag,
            ps_val.X_diag, ps_val.y_diag,
            self.scaler_diag,
        )
        self.model_offdiag, self.metadata_offdiag = _fit_krr(
            ps.X_offdiag, ps.y_offdiag,
            ps_val.X_offdiag, ps_val.y_offdiag,
            self.scaler_offdiag,
        )
        if self.metadata_diag:
            self.metadata_diag.selection_objective = "pair_mae"
        if self.metadata_offdiag:
            self.metadata_offdiag.selection_objective = "pair_mae"

    def _fit_molecular_mae(
        self,
        ps: PairSample,
        val: list[Molecule],
    ) -> None:
        """Select diagonal/off-diagonal candidates by reconstructed molecular MAE."""
        n_features_d = ps.X_diag.shape[1]
        n_features_o = ps.X_offdiag.shape[1]
        gamma_grid_d = [c / n_features_d for c in _GAMMA_MULTIPLIERS]
        gamma_grid_o = [c / n_features_o for c in _GAMMA_MULTIPLIERS]

        true_mol_ecorr = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in val])
        mp2_mol = np.array([m.pair_sum_mp2 * HARTREE_TO_KCAL for m in val])

        val_X_diag_parts, val_mol_idx_diag = [], []
        val_X_off_parts,  val_mol_idx_off  = [], []
        for i, mol in enumerate(val):
            val_X_diag_parts.append(self.scaler_diag.transform(mol.feat_diag))
            val_mol_idx_diag.extend([i] * mol.n_occ)
            val_X_off_parts.append(self.scaler_offdiag.transform(mol.feat_offdiag))
            val_mol_idx_off.extend([i] * mol.n_pairs)

        X_val_d = np.concatenate(val_X_diag_parts)
        X_val_o = np.concatenate(val_X_off_parts)
        mol_idx_d = np.array(val_mol_idx_diag)
        mol_idx_o = np.array(val_mol_idx_off)
        n_val = len(val)

        def _sum_per_mol(preds: np.ndarray, mol_idx: np.ndarray) -> np.ndarray:
            sums = np.zeros(n_val)
            np.add.at(sums, mol_idx, preds)
            return sums

        candidates_d: list[tuple[float, float, float, KernelRidge, np.ndarray]] = []
        X_dtr = self.scaler_diag.transform(ps.X_diag)
        D2_val_d = euclidean_distances(X_val_d, X_dtr, squared=True)

        for c, gamma in zip(_GAMMA_MULTIPLIERS, gamma_grid_d):
            K_val_d = np.exp(-gamma * D2_val_d)
            for alpha in _ALPHA_GRID:
                m_d = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
                m_d.fit(X_dtr, ps.y_diag)
                val_sums = _sum_per_mol(K_val_d @ m_d.dual_coef_.ravel(), mol_idx_d)
                candidates_d.append((alpha, c, gamma, m_d, val_sums))

        candidates_o: list[tuple[float, float, float, KernelRidge, np.ndarray]] = []
        X_otr = self.scaler_offdiag.transform(ps.X_offdiag)
        D2_val_o = euclidean_distances(X_val_o, X_otr, squared=True)

        for c, gamma in zip(_GAMMA_MULTIPLIERS, gamma_grid_o):
            K_val_o = np.exp(-gamma * D2_val_o)
            for alpha in _ALPHA_GRID:
                m_o = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
                m_o.fit(X_otr, ps.y_offdiag)
                val_sums = _sum_per_mol(K_val_o @ m_o.dual_coef_.ravel(), mol_idx_o)
                candidates_o.append((alpha, c, gamma, m_o, val_sums))

        best_mae = np.inf
        best_d_idx = 0
        best_o_idx = 0

        for i_d, (alpha_d, c_d, gamma_d, _, sums_d) in enumerate(candidates_d):
            for i_o, (alpha_o, c_o, gamma_o, _, sums_o) in enumerate(candidates_o):
                mol_pred = sums_d + sums_o
                if self.cell == "C":
                    mol_pred = mol_pred + mp2_mol
                mae = float(np.mean(np.abs(mol_pred - true_mol_ecorr)))

                if (mae < best_mae - 1e-15) or (
                    np.isclose(mae, best_mae, rtol=1e-12) and (
                        alpha_d > candidates_d[best_d_idx][0]
                        or (alpha_d == candidates_d[best_d_idx][0] and
                            alpha_o > candidates_o[best_o_idx][0])
                        or (alpha_d == candidates_d[best_d_idx][0] and
                            alpha_o == candidates_o[best_o_idx][0] and
                            c_d < candidates_d[best_d_idx][1])
                    )
                ):
                    best_mae = mae
                    best_d_idx = i_d
                    best_o_idx = i_o

        best_alpha_d, best_c_d, best_gamma_d, best_model_d, _ = candidates_d[best_d_idx]
        best_alpha_o, best_c_o, best_gamma_o, best_model_o, _ = candidates_o[best_o_idx]

        y_val_d = np.concatenate([pair_targets(m, self.cell)[0] for m in val])
        y_val_o = np.concatenate([pair_targets(m, self.cell)[1] for m in val])
        pair_mae_d = float(np.mean(np.abs(best_model_d.predict(X_val_d) - y_val_d)))
        pair_mae_o = float(np.mean(np.abs(best_model_o.predict(X_val_o) - y_val_o)))

        self.model_diag = best_model_d
        self.model_offdiag = best_model_o
        self.metadata_diag = FitMetadata(
            alpha=best_alpha_d, gamma=best_gamma_d, gamma_multiplier=best_c_d,
            val_mae=pair_mae_d, n_train=len(ps.y_diag),
            selection_objective="reconstructed_molecular_mae",
        )
        self.metadata_offdiag = FitMetadata(
            alpha=best_alpha_o, gamma=best_gamma_o, gamma_multiplier=best_c_o,
            val_mae=pair_mae_o, n_train=len(ps.y_offdiag),
            selection_objective="reconstructed_molecular_mae",
        )
        self.metadata_diag.val_mae_molecular = best_mae  # type: ignore[attr-defined]

    def predict_molecule(self, mol: Molecule) -> float:
        X_d = self.scaler_diag.transform(mol.feat_diag)
        X_o = self.scaler_offdiag.transform(mol.feat_offdiag)
        return molecule_prediction_from_pairs(
            mol,
            self.model_diag.predict(X_d),
            self.model_offdiag.predict(X_o),
            self.cell,
        )

    def predict(self, molecules: list[Molecule]) -> np.ndarray:
        return np.array([self.predict_molecule(m) for m in molecules])

    def mae_ecorr(self, molecules: list[Molecule]) -> float:
        pred = self.predict(molecules)
        true = np.array([m.pair_sum_ref * HARTREE_TO_KCAL for m in molecules])
        return float(np.mean(np.abs(pred - true)))


def make_cell(cell: CellName, **kwargs) -> MolecularKRR | PairwiseKRR:
    if cell in ("A", "B"):
        return MolecularKRR(cell=cell, **kwargs)
    if cell in ("C", "D"):
        return PairwiseKRR(cell=cell, **kwargs)
    raise ValueError(f"Unknown cell '{cell}'. Use A, B, C, or D.")

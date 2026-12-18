"""Data loader for all Miller-group MOB-ML datasets.

Handles the four extracted datasets:
  water/     — 1000 water geometries, HF/MP2/CCSD/CCSD(T)/cc-pVTZ
  alkanes/   — ~2300 alkane geometries, same levels
  qm7b_T/   — 7211 organic molecules, features at cc-pVTZ, CCSD(T) at cc-pVDZ
  gdb13_T/  — ~6000 geometries, HF/MP2/cc-pVTZ only

Key normalization: all energies stored in Hartree; converted to kcal/mol
at the point of target construction in features.py.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.io

HARTREE_TO_KCAL = 627.509474

DATA_ROOT = Path(__file__).resolve().parent / "workspace" / "data" / "data"

_DATASET_CONFIG: dict[str, dict] = {
    "water": {
        "path": DATA_ROOT / "water",
        "feat_dir": "feature",
        "feat_key_diag": "features_diag_ccpVTZ",
        "feat_key_offdiag": "features_offdiag_ccpVTZ",
        "ref_level": "ccsdt",
        "ref_basis": "ccpVTZ",
        "energy_cols": ["hf_tz", "mp2_tz", "ccsd_tz", "ccsdt_tz"],
    },
    "alkanes": {
        "path": DATA_ROOT / "alkanes",
        "feat_dir": "feature",
        "feat_key_diag": "features_diag_ccpVTZ",
        "feat_key_offdiag": "features_offdiag_ccpVTZ",
        "ref_level": "ccsdt",
        "ref_basis": "ccpVTZ",
        "energy_cols": ["hf_tz", "mp2_tz", "ccsd_tz", "ccsdt_tz"],
    },
    "qm7b_T": {
        "path": DATA_ROOT / "qm7b_T",
        "feat_dir": "features",
        "feat_key_diag": "feature_diag_ccpVTZ",
        "feat_key_offdiag": "feature_offdiag_ccpVTZ",
        "ref_level": "ccsdt",
        "ref_basis": "ccpVDZ",
        "energy_cols": ["hf_tz", "hf_dz", "mp2_tz", "ccsdt_dz"],
    },
    "gdb13_T": {
        "path": DATA_ROOT / "gdb13_T",
        "feat_dir": "features",
        "feat_key_diag": "features_diag_ccpVTZ",
        "feat_key_offdiag": "features_offdiag_ccpVTZ",
        "ref_level": None,
        "ref_basis": None,
        "energy_cols": ["hf_tz", "mp2_tz"],
    },
}


@dataclass
class Molecule:
    """One molecule (or geometry) with all features and energy labels."""

    mol_id: str
    dataset: str
    feat_diag: np.ndarray
    feat_offdiag: np.ndarray
    pair_e_diag_mp2: np.ndarray
    pair_e_offdiag_mp2: np.ndarray
    pair_e_diag_ref: Optional[np.ndarray]
    pair_e_offdiag_ref: Optional[np.ndarray]
    e_hf: float
    e_mp2: float
    e_ref: Optional[float]

    @property
    def n_occ(self) -> int:
        return self.feat_diag.shape[0]

    @property
    def n_pairs(self) -> int:
        return self.feat_offdiag.shape[0]

    @property
    def e_corr(self) -> float:
        """All-electron E_corr = E_CCSD(T) - E_HF [Hartree]."""
        if self.e_ref is None:
            raise ValueError(f"No CCSD(T) reference for {self.mol_id} in {self.dataset}")
        return self.e_ref - self.e_hf

    @property
    def e_delta_mp2(self) -> float:
        """All-electron E_CCSD(T) - E_MP2 [Hartree]."""
        if self.e_ref is None:
            raise ValueError(f"No CCSD(T) reference for {self.mol_id} in {self.dataset}")
        return self.e_ref - self.e_mp2

    @property
    def e_corr_mp2(self) -> float:
        """All-electron E_MP2 - E_HF [Hartree]."""
        return self.e_mp2 - self.e_hf

    @property
    def pair_sum_ref(self) -> float:
        """Valence correlation energy = sum of CCSD(T) pair energies [Hartree]."""
        if self.pair_e_diag_ref is None:
            raise ValueError(f"No CCSD(T) pair labels for {self.mol_id}")
        return float(self.pair_e_diag_ref.sum() + self.pair_e_offdiag_ref.sum())

    @property
    def pair_sum_mp2(self) -> float:
        """Valence MP2 correlation energy = sum of MP2 pair energies [Hartree]."""
        return float(self.pair_e_diag_mp2.sum() + self.pair_e_offdiag_mp2.sum())

    @property
    def pair_sum_delta(self) -> float:
        """Valence delta: pair_sum_ref - pair_sum_mp2 [Hartree]."""
        return self.pair_sum_ref - self.pair_sum_mp2


def _load_mat(path: Path, cfg: dict) -> dict:
    """Load a .mat file and return feature arrays and pair energy arrays."""
    mat = scipy.io.loadmat(str(path))

    feat_diag = mat[cfg["feat_key_diag"]].astype(np.float64)
    feat_offdiag = mat[cfg["feat_key_offdiag"]].astype(np.float64)

    pair_e_diag_mp2 = mat["pair_energy_diag_mp2_ccpVTZ"].ravel().astype(np.float64)
    pair_e_offdiag_mp2 = mat["pair_energy_offdiag_mp2_ccpVTZ"].ravel().astype(np.float64)

    if cfg["ref_level"] is not None:
        ref_key_diag = f"pair_energy_diag_{cfg['ref_level']}_{cfg['ref_basis']}"
        ref_key_offdiag = f"pair_energy_offdiag_{cfg['ref_level']}_{cfg['ref_basis']}"
        pair_e_diag_ref = mat[ref_key_diag].ravel().astype(np.float64)
        pair_e_offdiag_ref = mat[ref_key_offdiag].ravel().astype(np.float64)
    else:
        pair_e_diag_ref = None
        pair_e_offdiag_ref = None

    return {
        "feat_diag": feat_diag,
        "feat_offdiag": feat_offdiag,
        "pair_e_diag_mp2": pair_e_diag_mp2,
        "pair_e_offdiag_mp2": pair_e_offdiag_mp2,
        "pair_e_diag_ref": pair_e_diag_ref,
        "pair_e_offdiag_ref": pair_e_offdiag_ref,
    }


def _parse_energy_dat(path: Path, col_names: list[str]) -> dict[str, dict[str, float]]:
    """Parse energy.dat -> {mol_id: {col_name: value}}."""
    result: dict[str, dict[str, float]] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            mol_id = parts[0]
            values = [float(x) for x in parts[1:]]
            result[mol_id] = dict(zip(col_names, values))
    return result


@dataclass
class IntegrityReport:
    """Report from dataset integrity validation."""
    dataset: str
    expected_mat_files: int
    loaded_molecules: int
    skipped_mat_files: list[str] = field(default_factory=list)
    missing_energy_records: list[str] = field(default_factory=list)
    shape_mismatches: list[str] = field(default_factory=list)
    nonfinite_values: list[str] = field(default_factory=list)
    missing_ref_labels: list[str] = field(default_factory=list)
    load_errors: list[str] = field(default_factory=list)

    def is_clean(self) -> bool:
        return (
            not self.skipped_mat_files
            and not self.missing_energy_records
            and not self.shape_mismatches
            and not self.nonfinite_values
            and not self.missing_ref_labels
            and not self.load_errors
        )

    def summary(self) -> str:
        lines = [
            f"Dataset: {self.dataset}",
            f"  .mat files found: {self.expected_mat_files}",
            f"  Molecules loaded: {self.loaded_molecules}",
        ]
        if self.skipped_mat_files:
            lines.append(f"  Skipped (load errors): {len(self.skipped_mat_files)}")
        if self.missing_energy_records:
            lines.append(f"  Missing energy records: {len(self.missing_energy_records)}")
        if self.shape_mismatches:
            lines.append(f"  Shape mismatches: {len(self.shape_mismatches)}")
        if self.nonfinite_values:
            lines.append(f"  Nonfinite values: {len(self.nonfinite_values)}")
        if self.missing_ref_labels:
            lines.append(f"  Missing CCSD(T) labels: {len(self.missing_ref_labels)}")
        lines.append("  Status: CLEAN" if self.is_clean() else "  Status: ISSUES FOUND")
        return "\n".join(lines)


def validate_molecule(mol: Molecule) -> list[str]:
    """Return list of integrity issues for one molecule. Empty means clean."""
    issues = []
    n_occ = mol.feat_diag.shape[0]
    n_pairs_expected = n_occ * (n_occ - 1) // 2

    if len(mol.pair_e_diag_mp2) != n_occ:
        issues.append(f"diag MP2 labels: {len(mol.pair_e_diag_mp2)} != n_occ={n_occ}")
    if mol.pair_e_diag_ref is not None and len(mol.pair_e_diag_ref) != n_occ:
        issues.append(f"diag ref labels: {len(mol.pair_e_diag_ref)} != n_occ={n_occ}")
    n_pairs = mol.feat_offdiag.shape[0]
    if n_pairs != n_pairs_expected:
        issues.append(f"n_offdiag features: {n_pairs} != n_occ*(n_occ-1)/2={n_pairs_expected}")
    if len(mol.pair_e_offdiag_mp2) != n_pairs:
        issues.append(f"offdiag MP2 labels: {len(mol.pair_e_offdiag_mp2)} != {n_pairs}")
    if mol.pair_e_offdiag_ref is not None and len(mol.pair_e_offdiag_ref) != n_pairs:
        issues.append(f"offdiag ref labels: {len(mol.pair_e_offdiag_ref)} != {n_pairs}")

    for arr_name, arr in [
        ("feat_diag", mol.feat_diag),
        ("feat_offdiag", mol.feat_offdiag),
        ("pair_e_diag_mp2", mol.pair_e_diag_mp2),
        ("pair_e_offdiag_mp2", mol.pair_e_offdiag_mp2),
    ]:
        if not np.all(np.isfinite(arr)):
            issues.append(f"nonfinite values in {arr_name}")
    for arr_name, arr in [
        ("pair_e_diag_ref", mol.pair_e_diag_ref),
        ("pair_e_offdiag_ref", mol.pair_e_offdiag_ref),
    ]:
        if arr is not None and not np.all(np.isfinite(arr)):
            issues.append(f"nonfinite values in {arr_name}")
    for scalar_name, val in [("e_hf", mol.e_hf), ("e_mp2", mol.e_mp2)]:
        if not np.isfinite(val):
            issues.append(f"nonfinite {scalar_name}={val}")
    if mol.e_ref is not None and not np.isfinite(mol.e_ref):
        issues.append(f"nonfinite e_ref={mol.e_ref}")

    return issues


def load_dataset(
    name: str,
    max_molecules: Optional[int] = None,
    strict: bool = False,
) -> list[Molecule]:
    """Load a complete dataset by name."""
    if name not in _DATASET_CONFIG:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(_DATASET_CONFIG)}")

    cfg = _DATASET_CONFIG[name]
    dataset_path: Path = cfg["path"]
    feat_dir = dataset_path / cfg["feat_dir"]
    energy_path = dataset_path / "energy.dat"

    energies = _parse_energy_dat(energy_path, cfg["energy_cols"])
    mat_files = sorted(
        p for p in feat_dir.iterdir()
        if p.suffix == ".mat" and not p.name.startswith("._")
    )

    molecules: list[Molecule] = []
    _skipped: list[str] = []
    _missing: list[str] = []
    _errors: list[str] = []

    for mat_path in mat_files:
        if max_molecules is not None and len(molecules) >= max_molecules:
            break
        mol_id = mat_path.stem

        if mol_id not in energies:
            _missing.append(mol_id)
            if strict:
                raise ValueError(f"No energy record for '{mol_id}' in {energy_path}")
            warnings.warn(f"No energy record for '{mol_id}'; skipping.", stacklevel=2)
            continue

        try:
            arrays = _load_mat(mat_path, cfg)
        except Exception as exc:
            _skipped.append(f"{mat_path.name}: {exc}")
            if strict:
                raise RuntimeError(f"Failed to load '{mat_path}': {exc}") from exc
            warnings.warn(f"Failed to load '{mat_path}': {exc}; skipping.", stacklevel=2)
            continue

        e = energies[mol_id]
        e_hf = e.get("hf_tz", e.get("hf_dz", 0.0))
        e_mp2 = e.get("mp2_tz", 0.0)
        e_ref: Optional[float] = e.get("ccsdt_tz") or e.get("ccsdt_dz")

        mol = Molecule(
            mol_id=mol_id,
            dataset=name,
            feat_diag=arrays["feat_diag"],
            feat_offdiag=arrays["feat_offdiag"],
            pair_e_diag_mp2=arrays["pair_e_diag_mp2"],
            pair_e_offdiag_mp2=arrays["pair_e_offdiag_mp2"],
            pair_e_diag_ref=arrays["pair_e_diag_ref"],
            pair_e_offdiag_ref=arrays["pair_e_offdiag_ref"],
            e_hf=e_hf,
            e_mp2=e_mp2,
            e_ref=e_ref,
        )

        issues = validate_molecule(mol)
        if issues:
            msg = f"Molecule '{mol_id}' integrity issues: {'; '.join(issues)}"
            _errors.append(msg)
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)

        molecules.append(mol)

    if _missing or _skipped or _errors:
        msg = (
            f"Dataset '{name}': {len(_missing)} missing energy records, "
            f"{len(_skipped)} load failures, {len(_errors)} integrity issues. "
            f"Loaded {len(molecules)} molecules."
        )
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=2)

    return molecules


def audit_dataset(name: str) -> IntegrityReport:
    """Run a full integrity audit and return an IntegrityReport."""
    if name not in _DATASET_CONFIG:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(_DATASET_CONFIG)}")

    cfg = _DATASET_CONFIG[name]
    dataset_path: Path = cfg["path"]
    feat_dir = dataset_path / cfg["feat_dir"]
    energy_path = dataset_path / "energy.dat"
    energies = _parse_energy_dat(energy_path, cfg["energy_cols"])
    mat_files = sorted(
        p for p in feat_dir.iterdir()
        if p.suffix == ".mat" and not p.name.startswith("._")
    )

    report = IntegrityReport(dataset=name, expected_mat_files=len(mat_files), loaded_molecules=0)

    for mat_path in mat_files:
        mol_id = mat_path.stem
        if mol_id not in energies:
            report.missing_energy_records.append(mol_id)
            continue
        try:
            arrays = _load_mat(mat_path, cfg)
        except Exception as exc:
            report.load_errors.append(f"{mat_path.name}: {exc}")
            report.skipped_mat_files.append(mat_path.name)
            continue

        e = energies[mol_id]
        e_hf = e.get("hf_tz", e.get("hf_dz", 0.0))
        e_mp2 = e.get("mp2_tz", 0.0)
        e_ref: Optional[float] = e.get("ccsdt_tz") or e.get("ccsdt_dz")

        mol = Molecule(
            mol_id=mol_id,
            dataset=name,
            feat_diag=arrays["feat_diag"],
            feat_offdiag=arrays["feat_offdiag"],
            pair_e_diag_mp2=arrays["pair_e_diag_mp2"],
            pair_e_offdiag_mp2=arrays["pair_e_offdiag_mp2"],
            pair_e_diag_ref=arrays["pair_e_diag_ref"],
            pair_e_offdiag_ref=arrays["pair_e_offdiag_ref"],
            e_hf=e_hf,
            e_mp2=e_mp2,
            e_ref=e_ref,
        )

        if cfg["ref_level"] is not None and mol.pair_e_diag_ref is None:
            report.missing_ref_labels.append(mol_id)

        issues = validate_molecule(mol)
        for issue in issues:
            if "nonfinite" in issue:
                report.nonfinite_values.append(f"{mol_id}: {issue}")
            elif "mismatch" in issue or "!=" in issue:
                report.shape_mismatches.append(f"{mol_id}: {issue}")

        report.loaded_molecules += 1

    return report

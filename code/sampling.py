"""Pair sampling policies for explicit pair-supervised training (Cells C and D).

Three policies are implemented:

  global            — pool all pairs from all molecules and sample uniformly.
                      Reproduces the original build_pair_dataset() behavior.
  molecule_balanced — each molecule receives equal expected weight within
                      each pair class (diagonal / off-diagonal).
  species_balanced  — each represented species receives equal expected weight;
                      within a species, weight is distributed equally among
                      its molecules.

All policies return a PairSample dataclass that carries the selected feature
arrays together with full provenance (mol_id, species, pair class, local index,
policy name, seed).

Primary entry point:
    sample_pairs(molecules, cell, max_diag, max_offdiag, policy, rng) -> PairSample
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from features import pair_targets
from loader import Molecule

Policy = Literal["global", "molecule_balanced", "species_balanced"]


# ---------------------------------------------------------------------------
# Provenance container
# ---------------------------------------------------------------------------

@dataclass
class PairSample:
    """Selected pair-level training data with full provenance."""

    # Feature arrays
    X_diag: np.ndarray           # (n_diag, 709)
    y_diag: np.ndarray           # (n_diag,)
    X_offdiag: np.ndarray        # (n_offdiag, 811)
    y_offdiag: np.ndarray        # (n_offdiag,)

    # Provenance (one entry per selected pair)
    mol_id_diag: np.ndarray      # (n_diag,)  str dtype
    mol_id_offdiag: np.ndarray   # (n_offdiag,) str dtype
    species_diag: np.ndarray     # (n_diag,)  str dtype
    species_offdiag: np.ndarray  # (n_offdiag,) str dtype
    local_idx_diag: np.ndarray   # (n_diag,)  int — pair index within molecule
    local_idx_offdiag: np.ndarray  # (n_offdiag,)

    # Sampling metadata
    policy: str
    seed: int
    cell: str
    max_diag: int
    max_offdiag: int

    def composition_diag(self) -> dict[str, float]:
        """Fraction of diagonal pairs from each species."""
        total = len(self.species_diag)
        if total == 0:
            return {}
        unique, counts = np.unique(self.species_diag, return_counts=True)
        return {sp: int(c) / total for sp, c in zip(unique, counts)}

    def composition_offdiag(self) -> dict[str, float]:
        """Fraction of off-diagonal pairs from each species."""
        total = len(self.species_offdiag)
        if total == 0:
            return {}
        unique, counts = np.unique(self.species_offdiag, return_counts=True)
        return {sp: int(c) / total for sp, c in zip(unique, counts)}


def _species_of(mol: Molecule) -> str:
    return re.sub(r"_\d+$", "", mol.mol_id)


# ---------------------------------------------------------------------------
# Allocation helpers
# ---------------------------------------------------------------------------

def _balanced_allocation(n_available: list[int], budget: int, rng: np.random.Generator) -> list[int]:
    """Allocate `budget` items across `n_available` slots with equal expected weight.

    Algorithm:
    1. Allocate floor(budget / n) to every slot.
    2. Cap each allocation at n_available[i].
    3. Redistribute unused capacity iteratively (in randomised order) until budget
       is exhausted or all capacity is used.
    4. Within any remaining fractional budget, distribute the remainder
       reproducibly using the supplied RNG.

    Returns list of final allocations.
    """
    n = len(n_available)
    if n == 0:
        return []
    if budget <= 0:
        return [0] * n

    alloc = [0] * n
    remaining_budget = budget

    # Step 1+2: equal floor allocation capped by availability
    base = remaining_budget // n
    for i in range(n):
        give = min(base, n_available[i])
        alloc[i] = give
        remaining_budget -= give

    # Step 3+4: redistribute unused capacity until budget exhausted
    # Iterate until stable
    changed = True
    while changed and remaining_budget > 0:
        changed = False
        candidates = [i for i in range(n) if alloc[i] < n_available[i]]
        if not candidates:
            break
        order = rng.permutation(len(candidates)).tolist()
        for pos in order:
            i = candidates[pos]
            spare = n_available[i] - alloc[i]
            give = min(spare, 1)  # one at a time for fairness
            if give > 0 and remaining_budget > 0:
                alloc[i] += give
                remaining_budget -= give
                changed = True
            if remaining_budget == 0:
                break

    return alloc


def _group_allocation(group_sizes: list[int], group_budgets: list[int],
                      rng: np.random.Generator) -> list[list[int]]:
    """For each group with a given budget, allocate among members.

    Returns list of allocations per group (each is a list of ints).
    """
    result = []
    for sizes, budget in zip(group_sizes, group_budgets):
        result.append(_balanced_allocation(sizes, budget, rng))
    return result


# ---------------------------------------------------------------------------
# Core sampling functions
# ---------------------------------------------------------------------------

def _pool_all(molecules: list[Molecule], cell: str):
    """Build pooled diag and off-diag arrays with provenance."""
    all_X_d, all_y_d, all_X_o, all_y_o = [], [], [], []
    all_mid_d, all_sp_d, all_li_d = [], [], []
    all_mid_o, all_sp_o, all_li_o = [], [], []

    for mol in molecules:
        sp = _species_of(mol)
        t_d, t_o = pair_targets(mol, cell)

        n_d = len(t_d)
        all_X_d.append(mol.feat_diag)
        all_y_d.append(t_d)
        all_mid_d.extend([mol.mol_id] * n_d)
        all_sp_d.extend([sp] * n_d)
        all_li_d.extend(range(n_d))

        n_o = len(t_o)
        all_X_o.append(mol.feat_offdiag)
        all_y_o.append(t_o)
        all_mid_o.extend([mol.mol_id] * n_o)
        all_sp_o.extend([sp] * n_o)
        all_li_o.extend(range(n_o))

    X_d = np.concatenate(all_X_d, axis=0) if all_X_d else np.empty((0, 709))
    y_d = np.concatenate(all_y_d) if all_y_d else np.empty(0)
    X_o = np.concatenate(all_X_o, axis=0) if all_X_o else np.empty((0, 811))
    y_o = np.concatenate(all_y_o) if all_y_o else np.empty(0)

    return (X_d, y_d, np.array(all_mid_d), np.array(all_sp_d), np.array(all_li_d, dtype=int),
            X_o, y_o, np.array(all_mid_o), np.array(all_sp_o), np.array(all_li_o, dtype=int))


def _sample_global(
    molecules: list[Molecule],
    cell: str,
    max_diag: int,
    max_offdiag: int,
    rng: np.random.Generator,
) -> PairSample:
    """Global pooled sampling — uniform random draw from all pairs."""
    (X_d, y_d, mid_d, sp_d, li_d,
     X_o, y_o, mid_o, sp_o, li_o) = _pool_all(molecules, cell)

    if len(y_d) > max_diag:
        idx = rng.choice(len(y_d), size=max_diag, replace=False)
        X_d, y_d, mid_d, sp_d, li_d = X_d[idx], y_d[idx], mid_d[idx], sp_d[idx], li_d[idx]

    if len(y_o) > max_offdiag:
        idx = rng.choice(len(y_o), size=max_offdiag, replace=False)
        X_o, y_o, mid_o, sp_o, li_o = X_o[idx], y_o[idx], mid_o[idx], sp_o[idx], li_o[idx]

    return PairSample(
        X_diag=X_d, y_diag=y_d, X_offdiag=X_o, y_offdiag=y_o,
        mol_id_diag=mid_d, mol_id_offdiag=mid_o,
        species_diag=sp_d, species_offdiag=sp_o,
        local_idx_diag=li_d, local_idx_offdiag=li_o,
        policy="global", seed=0, cell=cell,
        max_diag=max_diag, max_offdiag=max_offdiag,
    )


def _sample_molecule_balanced(
    molecules: list[Molecule],
    cell: str,
    max_diag: int,
    max_offdiag: int,
    rng: np.random.Generator,
) -> PairSample:
    """Molecule-balanced sampling — equal expected weight per molecule."""
    n_avail_d = [mol.n_occ for mol in molecules]
    n_avail_o = [mol.n_pairs for mol in molecules]

    alloc_d = _balanced_allocation(n_avail_d, max_diag, rng)
    alloc_o = _balanced_allocation(n_avail_o, max_offdiag, rng)

    X_d_parts, y_d_parts, mid_d_parts, sp_d_parts, li_d_parts = [], [], [], [], []
    X_o_parts, y_o_parts, mid_o_parts, sp_o_parts, li_o_parts = [], [], [], [], []

    for mol, nd, no in zip(molecules, alloc_d, alloc_o):
        sp = _species_of(mol)
        t_d, t_o = pair_targets(mol, cell)

        if nd > 0:
            if nd >= mol.n_occ:
                idx_d = np.arange(mol.n_occ)
            else:
                idx_d = rng.choice(mol.n_occ, size=nd, replace=False)
            X_d_parts.append(mol.feat_diag[idx_d])
            y_d_parts.append(t_d[idx_d])
            mid_d_parts.extend([mol.mol_id] * len(idx_d))
            sp_d_parts.extend([sp] * len(idx_d))
            li_d_parts.extend(idx_d.tolist())

        if no > 0:
            if no >= mol.n_pairs:
                idx_o = np.arange(mol.n_pairs)
            else:
                idx_o = rng.choice(mol.n_pairs, size=no, replace=False)
            X_o_parts.append(mol.feat_offdiag[idx_o])
            y_o_parts.append(t_o[idx_o])
            mid_o_parts.extend([mol.mol_id] * len(idx_o))
            sp_o_parts.extend([sp] * len(idx_o))
            li_o_parts.extend(idx_o.tolist())

    X_d = np.concatenate(X_d_parts) if X_d_parts else np.empty((0, 709))
    y_d = np.concatenate(y_d_parts) if y_d_parts else np.empty(0)
    X_o = np.concatenate(X_o_parts) if X_o_parts else np.empty((0, 811))
    y_o = np.concatenate(y_o_parts) if y_o_parts else np.empty(0)

    return PairSample(
        X_diag=X_d, y_diag=y_d, X_offdiag=X_o, y_offdiag=y_o,
        mol_id_diag=np.array(mid_d_parts), mol_id_offdiag=np.array(mid_o_parts),
        species_diag=np.array(sp_d_parts), species_offdiag=np.array(sp_o_parts),
        local_idx_diag=np.array(li_d_parts, dtype=int),
        local_idx_offdiag=np.array(li_o_parts, dtype=int),
        policy="molecule_balanced", seed=0, cell=cell,
        max_diag=max_diag, max_offdiag=max_offdiag,
    )


def _sample_species_balanced(
    molecules: list[Molecule],
    cell: str,
    max_diag: int,
    max_offdiag: int,
    rng: np.random.Generator,
) -> PairSample:
    """Species-balanced sampling — equal expected weight per species."""
    # Group molecules by species
    by_species: dict[str, list[Molecule]] = {}
    for mol in molecules:
        sp = _species_of(mol)
        by_species.setdefault(sp, []).append(mol)

    species_list = sorted(by_species.keys())
    n_species = len(species_list)

    # Allocate budget per species (equal split, rounded)
    sp_avail_d = [sum(m.n_occ for m in by_species[sp]) for sp in species_list]
    sp_avail_o = [sum(m.n_pairs for m in by_species[sp]) for sp in species_list]
    sp_budget_d = _balanced_allocation(sp_avail_d, max_diag, rng)
    sp_budget_o = _balanced_allocation(sp_avail_o, max_offdiag, rng)

    X_d_parts, y_d_parts, mid_d_parts, sp_d_parts, li_d_parts = [], [], [], [], []
    X_o_parts, y_o_parts, mid_o_parts, sp_o_parts, li_o_parts = [], [], [], [], []

    for sp, bud_d, bud_o in zip(species_list, sp_budget_d, sp_budget_o):
        sp_mols = by_species[sp]
        n_avail_d = [m.n_occ for m in sp_mols]
        n_avail_o = [m.n_pairs for m in sp_mols]
        mol_alloc_d = _balanced_allocation(n_avail_d, bud_d, rng)
        mol_alloc_o = _balanced_allocation(n_avail_o, bud_o, rng)

        for mol, nd, no in zip(sp_mols, mol_alloc_d, mol_alloc_o):
            t_d, t_o = pair_targets(mol, cell)

            if nd > 0:
                if nd >= mol.n_occ:
                    idx_d = np.arange(mol.n_occ)
                else:
                    idx_d = rng.choice(mol.n_occ, size=nd, replace=False)
                X_d_parts.append(mol.feat_diag[idx_d])
                y_d_parts.append(t_d[idx_d])
                mid_d_parts.extend([mol.mol_id] * len(idx_d))
                sp_d_parts.extend([sp] * len(idx_d))
                li_d_parts.extend(idx_d.tolist())

            if no > 0:
                if no >= mol.n_pairs:
                    idx_o = np.arange(mol.n_pairs)
                else:
                    idx_o = rng.choice(mol.n_pairs, size=no, replace=False)
                X_o_parts.append(mol.feat_offdiag[idx_o])
                y_o_parts.append(t_o[idx_o])
                mid_o_parts.extend([mol.mol_id] * len(idx_o))
                sp_o_parts.extend([sp] * len(idx_o))
                li_o_parts.extend(idx_o.tolist())

    X_d = np.concatenate(X_d_parts) if X_d_parts else np.empty((0, 709))
    y_d = np.concatenate(y_d_parts) if y_d_parts else np.empty(0)
    X_o = np.concatenate(X_o_parts) if X_o_parts else np.empty((0, 811))
    y_o = np.concatenate(y_o_parts) if y_o_parts else np.empty(0)

    return PairSample(
        X_diag=X_d, y_diag=y_d, X_offdiag=X_o, y_offdiag=y_o,
        mol_id_diag=np.array(mid_d_parts), mol_id_offdiag=np.array(mid_o_parts),
        species_diag=np.array(sp_d_parts), species_offdiag=np.array(sp_o_parts),
        local_idx_diag=np.array(li_d_parts, dtype=int),
        local_idx_offdiag=np.array(li_o_parts, dtype=int),
        policy="species_balanced", seed=0, cell=cell,
        max_diag=max_diag, max_offdiag=max_offdiag,
    )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def sample_pairs(
    molecules: list[Molecule],
    cell: str,
    max_diag: int,
    max_offdiag: int,
    policy: Policy,
    rng: np.random.Generator,
    seed: int = 0,
) -> PairSample:
    """Sample pair-level training data according to the specified policy.

    Parameters
    ----------
    molecules : list of Molecule
        Training molecules from which pairs are sampled.
    cell : str
        'C' (pair residual) or 'D' (pair direct).
    max_diag : int
        Maximum number of diagonal pairs to select.
    max_offdiag : int
        Maximum number of off-diagonal pairs to select.
    policy : str
        One of 'global', 'molecule_balanced', 'species_balanced'.
    rng : numpy Generator
        Seeded RNG for reproducibility.
    seed : int
        Seed value recorded in provenance (rng itself carries the state).

    Returns
    -------
    PairSample
    """
    if policy == "global":
        ps = _sample_global(molecules, cell, max_diag, max_offdiag, rng)
    elif policy == "molecule_balanced":
        ps = _sample_molecule_balanced(molecules, cell, max_diag, max_offdiag, rng)
    elif policy == "species_balanced":
        ps = _sample_species_balanced(molecules, cell, max_diag, max_offdiag, rng)
    else:
        raise ValueError(f"Unknown policy '{policy}'. Choose from 'global', "
                         "'molecule_balanced', 'species_balanced'.")
    ps.seed = seed
    return ps

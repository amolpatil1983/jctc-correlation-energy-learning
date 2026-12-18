# JCTC Correlation-Energy Learning

This repository hosts the submission-ready JCTC manuscript, supporting information, analysis code, generated results, and publication figures for:

**Separating Effects of MP2 Baseline Correction, Pair Additivity, and Pair Supervision in Correlation-Energy Learning**

## Contents

- `code/`: shared configuration and environment specification; full source files are being added
- `reviewer_suggestions.md`: preliminary conflict-screened reviewer suggestions
- `SHA256SUMS.txt`: checksums for the deposition contents

## Current protocol

- Cells A/B: molecular KRR with molecular validation MAE
- Cells C/D: molecule-balanced pair sampling with reconstructed-molecular validation MAE
- Cells E/F: latent pair-additive KRR trained only on molecular totals
- Pair budgets: 2000 diagonal and 5000 off-diagonal contributions
- Repeated-split seeds: 17, 29, 43, 59, and 71
- Reference quantity: archived valence pair-summed CCSD(T) energy

The archived molecular geometries and orbital descriptors are not copied because they are large. The public source is the Miller-group CaltechDATA archive, DOI `10.22002/D1.1177`.

## Reproduction

Create the environment:

```bash
conda env create -f code/environment.yml
conda activate implicit_ml
```

The full source files and generated result tables are maintained in the local deposition bundle while the repository is populated.

## Manuscript compilation

The main manuscript requires the ACS `achemso` LaTeX class. A Tectonic build is sufficient:

```bash
cd manuscript
tectonic JCTC.tex --outdir build
tectonic SI_JCTC.tex --outdir build
```

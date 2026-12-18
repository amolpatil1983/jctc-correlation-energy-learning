"""Shared experimental-design constants for the JCTC workflow."""

from __future__ import annotations

# Current manuscript: five examined seeds, in the order used in the paper.
MANUSCRIPT_SEEDS = (17, 29, 43, 59, 71)

# Bootstrap settings used by the repeated-split contrast table.
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
CONFIDENCE_LEVEL = 95

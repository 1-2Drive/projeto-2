"""
Multicriteria decision making: AHP for the weights of the criteria and TOPSIS for the ranking.

Both follow the procedure of the PLNTDIA lecture "Multi-criteria decision making"
(PLNTDIA-5-multicritério.pdf), whose worked example is reproduced in the tests.

AHP     (Saaty, 1980) The decision maker compares the criteria two by two on Saaty's 1-9
        scale. Each column of that matrix is normalised to sum to one and the weight of a
        criterion is the average of its row. This is the approximation taught in the lecture,
        not the principal eigenvector of the matrix; the two agree when the judgments are
        perfectly consistent. The consistency ratio says whether the judgments contradict
        each other: above 0.1 they may be too inconsistent to be reliable.

TOPSIS  (Hwang and Yoon, 1981) The alternatives are points in the space of the criteria. The
        best alternative is the one closest to the ideal point (the best value seen on every
        criterion) and furthest from the anti-ideal point (the worst value on every criterion).
        The lecture lists three ways to normalise the decision matrix; vector normalisation,
        its first, is the one used here.

Reference: Saaty, T. L. (1980). The Analytic Hierarchy Process. McGraw-Hill, New York.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

# Random index for comparison matrices of 1 to 15 criteria: the average consistency index of
# randomly filled matrices of that size (table of the lecture, derived from Saaty's book).
RANDOM_INDEX = (0.00, 0.00, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48, 1.56, 1.57, 1.59)

# Above this consistency ratio the judgments may be too inconsistent to be reliable.
MAX_CONSISTENCY_RATIO = 0.1


@dataclass(frozen=True)
class AhpResult:
    """Weights of the criteria and the consistency analysis of the judgments they come from."""

    weights: np.ndarray  # one weight per criterion, summing to one
    consistency_measures: np.ndarray  # one per criterion: (A w)_i / w_i; all equal to n for consistent judgments
    lambda_max: float  # the average of the consistency measures
    consistency_index: float  # (lambda_max - n) / (n - 1)
    consistency_ratio: float  # consistency index / random index

    @property
    def consistent(self) -> bool:
        """Whether the consistency ratio is within the accepted limit."""
        return self.consistency_ratio <= MAX_CONSISTENCY_RATIO


def ahp_weights(pairwise: ArrayLike) -> AhpResult:
    """
    Weights of the criteria from a pairwise comparison matrix.

    pairwise[i][j] says how many times more important criterion i is than criterion j, so
    pairwise[j][i] must be its inverse and the diagonal must be one. The values are not
    restricted to Saaty's scale here: any positive reciprocal matrix is accepted.

    Raises ValueError if the matrix is not square, not positive, not reciprocal, or has more
    criteria than the random index table covers.
    """
    matrix = np.asarray(pairwise, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("the pairwise comparison matrix must be square")
    n = matrix.shape[0]
    if n > len(RANDOM_INDEX):
        raise ValueError(f"at most {len(RANDOM_INDEX)} criteria are supported")
    if not np.isfinite(matrix).all() or (matrix <= 0).any() or not np.allclose(matrix * matrix.T, 1.0, rtol=1e-6):
        raise ValueError("comparisons must be positive and reciprocal: pairwise[j][i] = 1 / pairwise[i][j]")

    weights = (matrix / matrix.sum(axis=0)).mean(axis=1)  # normalise the columns, average the rows
    measures = (matrix @ weights) / weights
    lambda_max = float(measures.mean())
    index = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    random_index = RANDOM_INDEX[n - 1]
    ratio = index / random_index if random_index > 0 else 0.0  # one or two criteria cannot be inconsistent
    return AhpResult(weights, measures, lambda_max, float(index), float(ratio))


@dataclass(frozen=True)
class TopsisResult:
    """Outcome of each step of TOPSIS; arrays over alternatives unless said otherwise."""

    closeness: np.ndarray  # relative closeness to the ideal, between 0 (worst) and 1 (best)
    ranking: np.ndarray  # position of each alternative, 1 = best
    distance_to_ideal: np.ndarray
    distance_to_anti_ideal: np.ndarray
    weighted: np.ndarray  # the weighted normalised decision matrix (alternatives x criteria)
    ideal: np.ndarray  # per criterion: the best weighted value among the alternatives
    anti_ideal: np.ndarray  # per criterion: the worst weighted value among the alternatives


def topsis(matrix: ArrayLike, weights: ArrayLike, benefit: ArrayLike) -> TopsisResult:
    """
    Ranks alternatives (rows) on criteria (columns).

    weights   importance of each criterion; rescaled to sum to one
    benefit   True where a larger value is better, False where a smaller value is better

    Alternatives with the same closeness keep the order in which they were given, so the
    ranking is always a permutation of 1..m; compare `closeness` to detect a tie.

    Raises ValueError if the shapes do not match, a weight is negative, all weights are zero,
    or the decision matrix has missing or infinite values.
    """
    values = np.asarray(matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    benefit = np.asarray(benefit, dtype=bool)
    if values.ndim != 2 or weights.ndim != 1 or benefit.ndim != 1 or not values.shape[1] == len(weights) == len(benefit):
        raise ValueError("one weight and one direction are needed for each column of the decision matrix")
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    if not np.isfinite(values).all():
        raise ValueError("the decision matrix has missing or infinite values")
    weights = weights / weights.sum()

    # 1. Normalised decision matrix (vector normalisation). A column of zeros stays zero:
    #    every alternative is equal on it, so it cannot change the ranking.
    norms = np.sqrt((values**2).sum(axis=0))
    normalised = np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)
    # 2. Weighted normalised decision matrix.
    weighted = normalised * weights
    # 3. Ideal and anti-ideal solutions.
    ideal = np.where(benefit, weighted.max(axis=0), weighted.min(axis=0))
    anti_ideal = np.where(benefit, weighted.min(axis=0), weighted.max(axis=0))
    # 4. Separation of each alternative from both (Euclidean distance).
    to_ideal = np.sqrt(((weighted - ideal) ** 2).sum(axis=1))
    to_anti = np.sqrt(((weighted - anti_ideal) ** 2).sum(axis=1))
    # 5. Relative closeness to the ideal (0.5 when all the alternatives are identical).
    total = to_ideal + to_anti
    closeness = np.divide(to_anti, total, out=np.full(len(values), 0.5), where=total > 0)
    # Ranking, best first.
    order = np.argsort(-closeness, kind="stable")
    ranking = np.empty(len(values), dtype=int)
    ranking[order] = np.arange(1, len(values) + 1)
    return TopsisResult(closeness, ranking, to_ideal, to_anti, weighted, ideal, anti_ideal)

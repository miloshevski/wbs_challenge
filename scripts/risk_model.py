"""Small, dependency-light modelling utilities (NumPy only) for interaction-risk baselines.

Logistic regression is fitted with L2-regularised Newton/IRLS steps on standardised
features so coefficients stay interpretable. Metrics are implemented directly to
avoid adding scikit-learn to the project.
"""
import numpy as np


class Standardizer:
    def fit(self, x):
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        return self

    def transform(self, x):
        return (x - self.mean) / self.scale


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticModel:
    """L2-regularised logistic regression with optional per-class balancing."""

    def __init__(self, l2=1.0, max_iter=50, tol=1e-7, balanced=True):
        self.l2, self.max_iter, self.tol, self.balanced = l2, max_iter, tol, balanced

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.scaler = Standardizer().fit(x)
        design = np.column_stack([np.ones(len(x)), self.scaler.transform(x)])
        weights = np.ones(len(y))
        if self.balanced:
            positives = y.sum()
            negatives = len(y) - positives
            if positives and negatives:
                weights = np.where(y == 1, len(y) / (2 * positives), len(y) / (2 * negatives))
        beta = np.zeros(design.shape[1])
        penalty = np.full(design.shape[1], self.l2)
        penalty[0] = 0.0  # do not shrink the intercept
        for _ in range(self.max_iter):
            p = _sigmoid(design @ beta)
            gradient = design.T @ (weights * (p - y)) + penalty * beta
            hessian = (design * (weights * p * (1 - p))[:, None]).T @ design + np.diag(penalty)
            step = np.linalg.solve(hessian, gradient)
            beta -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.intercept_, self.coef_ = beta[0], beta[1:]
        return self

    def decision_function(self, x):
        return self.intercept_ + self.scaler.transform(np.asarray(x, dtype=float)) @ self.coef_

    def predict_proba(self, x):
        return _sigmoid(self.decision_function(x))

    def contributions(self, x):
        """Per-feature additive contributions to the log-odds (standardised scale)."""
        return self.scaler.transform(np.asarray(x, dtype=float)) * self.coef_


def auroc(y, score):
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    positives, negatives = y.sum(), (~y).sum()
    if not positives or not negatives:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    # average ranks for ties
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(score)]])
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + end + 1) / 2.0
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(y, score):
    y = np.asarray(y, dtype=bool)
    if not y.any():
        return float('nan')
    order = np.argsort(-np.asarray(score, dtype=float), kind='mergesort')
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def brier(y, probability):
    y = np.asarray(y, dtype=float)
    return float(np.mean((np.asarray(probability, dtype=float) - y) ** 2))


def assign_folds(keys, folds=5, seed=13):
    """Deterministically assign entity keys (e.g. ingredients) to folds."""
    keys = sorted(set(keys))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    return {keys[index]: int(position % folds) for position, index in enumerate(order)}

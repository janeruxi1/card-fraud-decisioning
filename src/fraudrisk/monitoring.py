"""Phase 6: decay, drift and what can be seen when labels arrive late."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of ``actual`` against ``expected``, on the expected quantile bins.
    Missing values are a bin of their own. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate, > 0.25 large."""
    e = pd.to_numeric(pd.Series(expected), errors="coerce").astype(float)
    a = pd.to_numeric(pd.Series(actual), errors="coerce").astype(float)
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    def dist(x):
        counts = pd.cut(x, edges, include_lowest=True).value_counts(sort=False).to_numpy().astype(float)
        counts = np.r_[counts, x.isna().sum()]
        return np.clip(counts / max(len(x), 1), 1e-6, None)

    pe, pa = dist(e), dist(a)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def label_arrival(n: int, median_days: float, seed: int = 0) -> np.ndarray:
    """Days from payment to chargeback, exponential with the given median."""
    rng = np.random.default_rng(seed)
    return rng.exponential(median_days / np.log(2), n)


def windows(day: np.ndarray, start: int, width: int) -> np.ndarray:
    """Window index for each day from ``start`` (−1 before it). A last window shorter than half
    ``width`` is merged into the one before it, so no window is a sliver of a few days."""
    w = np.where(day >= start, (day - start) // width, -1)
    last = int(day.max())
    n_full = (last - start + 1) // width
    if n_full >= 1 and (last - start + 1) % width < width / 2:
        w = np.where(w >= n_full, n_full - 1, w)
    return w


def recall_draws(score, y, groups, capacity: float, n_boot: int = 300, seed: int = 0) -> np.ndarray:
    """Bootstrap draws of recall at capacity, resampling customers (labels are shared within one).
    Capacity is re-applied to each resample, as a team reviewing that share of payments would."""
    score, y = np.asarray(score, float), np.asarray(y, int)
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(pd.Series(groups))
    idx_by = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).to_numpy()
    out = []
    for _ in range(n_boot):
        idx = np.concatenate(idx_by[rng.integers(0, len(uniq), len(uniq))])
        yy = y[idx]
        if yy.sum() == 0:
            continue
        k = max(1, int(round(capacity * len(idx))))
        top = np.argsort(-score[idx], kind="stable")[:k]
        out.append(yy[top].sum() / yy.sum())
    return np.asarray(out)


REGIMES = ("all labels", "declined dropped", "declined counted as fraud", "control group, reweighted")


def feedback_labels(y, declined, live, regime: str, control=None, control_share: float = 0.05):
    """What a model retrained after launch would learn from, when the live policy declines some payments.

    A declined payment never completes, so it never gets a chargeback: its true label is never seen.
    ``live`` marks payments made while the policy ran, ``declined`` those it declined, and ``control``
    a random ``control_share`` of live payments that bypassed the policy (approved or reviewed as before),
    so they keep their labels even where the policy would have declined. Returns ``(labels, weight, keep)``:

    * ``all labels``: the truth, which no live system has (the benchmark);
    * ``declined dropped``: declined payments left out of training, the usual default;
    * ``declined counted as fraud``: declined payments labelled fraud, the other common shortcut;
    * ``control group, reweighted``: declined payments left out, and control payments the policy would have
      declined weighted by 1 / ``control_share`` so they stand in for the declined ones they represent.
    """
    y = np.asarray(y, int)
    declined = np.asarray(declined, bool) & np.asarray(live, bool)
    weight = np.ones(len(y))
    labels = y.copy()
    if regime == "all labels":
        keep = np.ones(len(y), bool)
    elif regime == "declined dropped":
        keep = ~declined
    elif regime == "declined counted as fraud":
        keep = np.ones(len(y), bool)
        labels = np.where(declined, 1, y)
    elif regime == "control group, reweighted":
        if control is None:
            raise ValueError("the control-group regime needs the control mask")
        control = np.asarray(control, bool) & np.asarray(live, bool)
        keep = ~declined | control
        weight = np.where(declined & control, 1.0 / control_share, 1.0)
    else:
        raise ValueError(f"unknown regime {regime!r}; choose from {REGIMES}")
    return labels, weight, keep


def recall_diff_draws(score_a, score_b, y, groups, capacity: float, n_boot: int = 300, seed: int = 0) -> np.ndarray:
    """Bootstrap draws of recall at capacity of ``score_a`` minus ``score_b`` on the same payments,
    resampling customers jointly so the comparison is paired."""
    a, b, y = np.asarray(score_a, float), np.asarray(score_b, float), np.asarray(y, int)
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(pd.Series(groups))
    idx_by = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).to_numpy()
    out = []
    for _ in range(n_boot):
        idx = np.concatenate(idx_by[rng.integers(0, len(uniq), len(uniq))])
        yy = y[idx]
        if yy.sum() == 0:
            continue
        k = max(1, int(round(capacity * len(idx))))
        ra = yy[np.argsort(-a[idx], kind="stable")[:k]].sum() / yy.sum()
        rb = yy[np.argsort(-b[idx], kind="stable")[:k]].sum() / yy.sum()
        out.append(ra - rb)
    return np.asarray(out)

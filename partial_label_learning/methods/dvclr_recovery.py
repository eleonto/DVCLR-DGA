"""DVCLR candidate-label recovery for DGA partial-label learning.

Implements Sections 2.2–2.4 of the DVCLR-DGA paper with two improvements:

1. Pseudo-anchor construction uses candidate-size==1 samples AND filters
   anchors by a per-fold consensus check — reduce the 15.5% false anchors.
2. Cross-view augmentation uses RELATIVE comparison, not absolute threshold:
   an excluded class is added if its per-view support beats the support of
   AT LEAST ONE candidate class in BOTH views.

Public API:
    recovered_cands = recover_candidates(
        x_train, cands_train,
        k=20, n_folds=5, alpha=0.8,
        tau_anchor=0.8, tau_support_rel=0.0, tau_margin_rel=0.0,
        max_add=1, seed=42,
    )
"""

from __future__ import annotations
import math
from typing import Tuple

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# 2.2  Dual-view feature construction
# ---------------------------------------------------------------------------

def _build_concentration_view(x: np.ndarray) -> np.ndarray:
    logx = np.log1p(x)
    med = np.median(logx, axis=0)
    iqr = np.percentile(logx, 75, axis=0) - np.percentile(logx, 25, axis=0)
    iqr = np.where(iqr > 1e-12, iqr, np.std(logx, axis=0) + 1e-6)
    return ((logx - med) / iqr).astype(np.float32)


def _build_composition_view(x: np.ndarray) -> np.ndarray:
    totals = x.sum(axis=1, keepdims=True)
    totals = np.where(totals > 1e-12, totals, 1.0)
    comp = x / totals
    return np.sqrt(comp).astype(np.float32)


# ---------------------------------------------------------------------------
# kNN graph + locally-scaled row-stochastic propagation matrix (Eq. 6, 7)
# ---------------------------------------------------------------------------

def _mutual_knn(dmat: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    N = dmat.shape[0]
    k_eff = min(k, N - 1)
    idx = np.argsort(dmat, axis=1)[:, 1:1 + k_eff]
    adj = np.zeros((N, N), dtype=bool)
    rows = np.repeat(np.arange(N), k_eff)
    adj[rows, idx.ravel()] = True
    adj = adj & adj.T
    np.fill_diagonal(adj, False)

    sigma = dmat[np.arange(N), idx[:, -1]]
    sigma = np.maximum(sigma, 1e-6)
    s = sigma[:, None] * sigma[None, :] + 1e-6
    w = np.exp(-(dmat ** 2) / (s ** 2))
    w = w * adj
    isolated = w.sum(axis=1) == 0
    w[isolated, isolated] = 1.0
    wsum = w.sum(axis=1, keepdims=True)
    wsum = np.where(wsum > 0, wsum, 1.0)
    return idx, (w / wsum).astype(np.float32)


# ---------------------------------------------------------------------------
# 2.3  Target-fold-masked LGC label propagation
# ---------------------------------------------------------------------------

def _compute_pairwise_distances(x: np.ndarray) -> np.ndarray:
    sq = np.sum(x * x, axis=1, keepdims=True)
    d2 = sq + sq.T - 2 * x @ x.T
    d2 = np.maximum(d2, 0.0)
    return np.sqrt(d2)


def _pseudo_anchor_init(
    cand_mask: np.ndarray,
    train_ids_in_fold: np.ndarray,
    tau_anchor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build initial Y_init with per-class anchor filtering.

    Improved heuristic:
      (a) candidate set size == 1 → unanimous vote → raw anchor candidate;
      (b) per class: if > tau_anchor fraction of (a)'s anchors survive →
          keep; else drop that class' anchors (they are likely false
          positives from the noisy IRM/DTM/DPM outputs).

    This filters out anchors from classes that rarely get unanimous votes
    and thus are more likely wrong.
    """
    N, C = cand_mask.shape
    Y_init = np.zeros((N, C), dtype=np.float32)
    if len(train_ids_in_fold) == 0:
        return Y_init

    ref_cands = cand_mask[train_ids_in_fold]
    cand_sizes = ref_cands.sum(axis=1)
    single_idx = train_ids_in_fold[cand_sizes == 1]

    # Count unanimous anchors per class.
    anchor_cls = np.argmax(cand_mask[single_idx], axis=1)
    per_cls_count = np.zeros(C, dtype=np.int64)
    for c in range(C):
        per_cls_count[c] = int((anchor_cls == c).sum())

    # Per-class acceptance: class c becomes an anchor class only if its
    # unanimous anchor count is >= mean_anchor_count. This keeps frequent
    # classes and filters rare ones (which are more likely false anchors).
    mean_count = per_cls_count.mean() if per_cls_count.sum() > 0 else 0
    keep_classes = per_cls_count >= mean_count * tau_anchor  # keep if >= 80% of mean
    keep_set = set(np.where(keep_classes)[0].tolist())

    for row_idx in single_idx:
        cls = int(np.argmax(cand_mask[row_idx]))
        if cls in keep_set:
            Y_init[row_idx, cls] = 1.0

    return Y_init


def _lgc_closed_form(W: np.ndarray, Y_init: np.ndarray, alpha: float) -> np.ndarray:
    N = W.shape[0]
    I = np.eye(N, dtype=np.float64)
    A = I - alpha * W.astype(np.float64)
    Y_init64 = Y_init.astype(np.float64)
    F = (1.0 - alpha) * np.linalg.solve(A, Y_init64)
    return F.astype(np.float32)


def _propagate_two_views(
    x_train: np.ndarray,
    cand_train: np.ndarray,
    n_folds: int = 5,
    k: int = 20,
    alpha: float = 0.8,
    tau_anchor: float = 0.8,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, C = cand_train.shape
    perm = rng.permutation(N)
    fold_ids = np.empty(N, dtype=int)
    fold_ids[perm] = np.arange(N) % n_folds

    xc = _build_concentration_view(x_train)
    xp = _build_composition_view(x_train)
    dmat_c = _compute_pairwise_distances(xc)
    dmat_p = _compute_pairwise_distances(xp)
    _, Wc = _mutual_knn(dmat_c, k)
    _, Wp = _mutual_knn(dmat_p, k)

    F_all = np.zeros((N, C, 2), dtype=np.float32)
    for f in range(n_folds):
        target_mask = fold_ids == f
        target_idx = np.where(target_mask)[0]
        ref_idx = np.where(~target_mask)[0]
        Y_init = _pseudo_anchor_init(cand_train, ref_idx, tau_anchor, rng)
        Fc = _lgc_closed_form(Wc, Y_init, alpha)
        Fp = _lgc_closed_form(Wp, Y_init, alpha)
        F_all[target_idx, :, 0] = Fc[target_idx]
        F_all[target_idx, :, 1] = Fp[target_idx]
    return F_all


# ---------------------------------------------------------------------------
# 2.4  Cross-view consistency augmentation (RELATIVE comparison)
# ---------------------------------------------------------------------------

def _augment_candidates_relative(
    cand_train: np.ndarray,
    F_all: np.ndarray,
    tau_support_rel: float = 0.0,
    tau_margin_rel: float = 0.0,
    tau_vol: float = 0.005,
    max_add: int = 2,
) -> np.ndarray:
    """Add-only candidate recovery using RELATIVE support comparisons.

    For each excluded class e of sample i:
      (1) volume check: both views must have total support >= tau_vol.
      (2) support check: e's min-view-support must exceed the
          MINIMUM support seen among the current candidate classes —
          i.e. e must be at least as credible as the weakest class
          already in the candidate set. tau_support_rel adds an extra
          margin on top.
      (3) margin check: e must beat every included class by at least
          tau_margin_rel in AT LEAST ONE view (relaxed — original paper
          required both views; that's too strict).

    This is more data-adaptive than absolute thresholds.
    """
    N, C, _ = F_all.shape
    recovered = cand_train.copy()

    for i in range(N):
        cand_mask_vec = cand_train[i] > 0.5
        included = np.where(cand_mask_vec)[0]
        excluded = np.where(~cand_mask_vec)[0]
        if len(excluded) == 0 or len(included) == 0:
            continue

        # Volume check: per-view total support must be non-trivial.
        s_v = F_all[i].sum(axis=0)  # (2,)
        if not (s_v >= tau_vol).all():
            continue

        # Per-view class distribution normalised by volume (makes
        # per-view comparisons fair even when volumes differ).
        p_v = F_all[i] / s_v[None, :]  # (C, 2)

        # Baseline: min support among INCLUDED classes per view.
        included_supp = p_v[included, :]  # (|incl|, 2)
        min_included_per_view = included_supp.min(axis=0)  # (2,)

        best_score = -np.inf
        best_cls = None
        best_candidates = []

        for c in excluded:
            min_support = p_v[c, :].min()
            # Condition (2): c is better than the weakest included class
            #                 in BOTH views.
            if not (p_v[c, :] >= min_included_per_view).all():
                continue
            if min_support < tau_support_rel:
                continue

            # Condition (3): c must beat EVERY included class by
            #                tau_margin_rel in AT LEAST ONE view.
            margins_to_all = []
            for c_inc in included:
                m = (p_v[c, :] - p_v[c_inc, :]).max()  # best view
                margins_to_all.append(float(m))
            min_margin = min(margins_to_all) if margins_to_all else 1.0
            if min_margin < tau_margin_rel:
                continue

            best_candidates.append(c)

        if best_candidates:
            # Score each candidate by mean support across views.
            scores = [p_v[c, :].mean() for c in best_candidates]
            order = np.argsort(-np.array(scores))
            for j in range(min(max_add, len(order))):
                recovered[i, best_candidates[order[j]]] = 1.0

    return recovered


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def recover_candidates(
    x_train: np.ndarray,
    cand_train: np.ndarray,
    *,
    k: int = 20,
    n_folds: int = 5,
    alpha: float = 0.8,
    tau_anchor: float = 0.8,
    tau_support_rel: float = 0.0,
    tau_margin_rel: float = 0.0,
    tau_vol: float = 0.005,
    max_add: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Run DVCLR candidate recovery and return recovered candidate mask.

    Returns (N, C) float32, elementwise >= input (add-only).
    """
    if x_train.shape[0] == 0:
        return cand_train.astype(np.float32)
    F_all = _propagate_two_views(
        x_train.astype(np.float32),
        cand_train.astype(np.float32),
        n_folds=n_folds, k=k, alpha=alpha,
        tau_anchor=tau_anchor, seed=seed,
    )
    return _augment_candidates_relative(
        cand_train.astype(np.float32),
        F_all,
        tau_support_rel=tau_support_rel,
        tau_margin_rel=tau_margin_rel,
        tau_vol=tau_vol,
        max_add=max_add,
    )


# ---------------------------------------------------------------------------
# Paper-specific feature construction, support propagation and augmentation
# ---------------------------------------------------------------------------

_PAPER_VARIANTS = {"full", "concentration", "composition", "no_mask", "no_gate"}


def paper_features(x_train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Fit on raw five-gas training records and return 10D arrays in input order.

    The first five columns are concentration features; the last five are
    square-root compositions (all zeros for a zero-total record).
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    gas_scale = np.ones(5)
    for j, gas in enumerate(x_train.T):
        positive = gas[gas > 0]
        if positive.size:
            gas_scale[j] = np.median(positive)

    log_train = np.log1p(x_train / gas_scale)
    center = np.zeros(5)
    spread = np.ones(5)
    if len(log_train):
        low, center, high = np.percentile(log_train, [25, 50, 75], axis=0)
        spread = np.where(high > low, high - low, 1.0)

    features = []
    for x in (x_train, *others):
        x = np.asarray(x, dtype=np.float64)
        concentration = (np.log1p(x / gas_scale) - center) / spread
        total = x.sum(axis=1, keepdims=True)
        composition = np.divide(x, total, out=np.zeros_like(x), where=total > 0)
        features.append(np.concatenate((concentration, np.sqrt(composition)), axis=1))
    return tuple(features)


def _paper_transition(features: np.ndarray, k: int) -> csr_matrix:
    n = len(features)
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        return diags(np.ones(n), shape=(n, n), format="csr")

    distances = cdist(features, features)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k_eff]
    node_ids = np.arange(n)
    sigma = distances[node_ids, neighbors[:, -1]]
    directed = csr_matrix(
        (np.ones(n * k_eff, dtype=bool), (np.repeat(node_ids, k_eff), neighbors.ravel())),
        shape=(n, n),
    )
    rows, cols = directed.multiply(directed.T).nonzero()
    weights = np.exp(-distances[rows, cols] ** 2 / (sigma[rows] * sigma[cols] + 1e-12))
    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    isolated = degree == 0
    graph = graph + diags(isolated.astype(float), format="csr")
    degree[isolated] = 1.0
    return (diags(1.0 / degree, format="csr") @ graph).tocsr()


def _paper_anchors(
    rules: np.ndarray,
    node_rules: np.ndarray,
    consistent: np.ndarray,
    reference: np.ndarray,
    inverse: np.ndarray,
) -> np.ndarray:
    # Compare source patterns on all original reference records, including
    # duplicates that will not themselves be allowed to become anchors.
    _, sources = np.unique(rules[reference[inverse]].T, axis=0, return_index=True)
    ids = np.flatnonzero(reference & consistent)
    votes = node_rules[ids][:, sources]
    counts = (votes[:, :, None] == np.arange(7)).sum(axis=1)
    winners = counts.argmax(axis=1)
    agreeing = counts[np.arange(len(ids)), winners]
    valid = counts.sum(axis=1)
    accepted = (agreeing >= 2) & (5 * agreeing >= 4 * valid)
    z = np.zeros((len(node_rules), 7))
    z[ids[accepted], winners[accepted]] = 1.0
    return z


def _paper_diffuse(transition: csr_matrix, z: np.ndarray) -> np.ndarray:
    scores = np.zeros_like(z)
    if not np.any(z):
        return scores
    restart = 0.2 * z
    while True:
        updated = 0.8 * (transition @ scores) + restart
        if np.max(np.abs(updated - scores)) <= 1e-12:
            return updated
        scores = updated


def paper_support(
    x: np.ndarray,
    rules: np.ndarray,
    *,
    k: int = 15,
    folds: int = 5,
    seed: int = 42,
    variant: str = "full",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized support and raw masses from raw five-gas records.

    Returns (scores, masses) of shapes (views, n, 7) and (views, n).
    With both views, concentration is first. A single-view variant returns
    exactly one view. Composition support is zero for zero-total records.
    """
    if variant not in _PAPER_VARIANTS:
        raise ValueError(f"unknown paper variant: {variant!r}")
    if k < 1 or folds < 1:
        raise ValueError("k and folds must be positive")
    x = np.asarray(x)
    rules = np.asarray(rules)
    nodes, first, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    _, features = paper_features(x, nodes)
    n = len(nodes)

    views = []
    if variant != "composition":
        views.append((np.ones(n, dtype=bool), features[:, :5]))
    if variant != "concentration":
        active = np.any(nodes > 0, axis=1)
        views.append((active, features[active, 5:]))
    transitions = [_paper_transition(values, k) for _, values in views]
    raw = np.zeros((len(views), n, 7))

    if n:
        node_rules = rules[first]
        consistent = np.ones(n, dtype=bool)
        np.logical_and.at(consistent, inverse, np.all(rules == node_rules[inverse], axis=1))
        fold_ids = np.empty(n, dtype=int)
        fold_ids[np.random.default_rng(seed).permutation(n)] = np.arange(n) % folds
        targets = (np.ones(n, dtype=bool),) if variant == "no_mask" else (
            fold_ids == f for f in range(min(n, folds))
        )
        for target in targets:
            reference = np.ones(n, dtype=bool) if variant == "no_mask" else ~target
            z = _paper_anchors(rules, node_rules, consistent, reference, inverse)
            for v, ((active, _), transition) in enumerate(zip(views, transitions)):
                propagated = _paper_diffuse(transition, z[active])
                raw[v, target & active] = propagated[target[active]]

    raw = raw[:, inverse, :]
    masses = raw.sum(axis=2)
    scores = np.divide(raw, masses[..., None], out=np.zeros_like(raw), where=masses[..., None] > 0)
    return scores, masses


def paper_augment(
    candidates: np.ndarray,
    support: tuple[np.ndarray, np.ndarray],
    *,
    tau_s: float = 0.6,
    variant: str = "full",
) -> np.ndarray:
    """Add at most one class to each row, without modifying the input mask."""
    if variant not in _PAPER_VARIANTS:
        raise ValueError(f"unknown paper variant: {variant!r}")
    scores, masses = support
    if variant == "no_gate":
        scores = scores.mean(axis=0, keepdims=True)

    recovered = np.array(candidates, copy=True)
    for i in np.flatnonzero(masses.min(axis=0) >= 0.05):
        by_view = scores[:, i, :]
        winners = by_view.argmax(axis=1)
        # A class with a positive lead must be the winner in every used view.
        c = winners[0]
        if recovered[i, c] > 0.5 or not np.all(winners == c):
            continue
        strength = by_view[:, c]
        strongest_other = np.where(np.arange(7) == c, -np.inf, by_view).max(axis=1)
        lead = (strength - strongest_other).min()
        if strength.min() >= tau_s and lead >= 0.2 - 4 * np.finfo(float).eps:
            recovered[i, c] = 1
    return recovered

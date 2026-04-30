from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import special

from .types import Array
from .utils import matlab_round


def geometric_median(
    X: ArrayLike,
    tol: Optional[float] = None,
    y: Optional[ArrayLike] = None,
    max_iter: Optional[int] = None,
) -> Array:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2D [observations, variables].")
    if X_arr.shape[0] == 0:
        raise ValueError("X must contain at least one observation.")

    if tol is None:
        tol = 1e-5
    if max_iter is None:
        max_iter = 500
    if y is None:
        y_curr = np.median(X_arr, axis=0)
    else:
        y_curr = np.asarray(y, dtype=np.float64)

    eps = np.finfo(np.float64).eps
    for _ in range(int(max_iter)):
        diffs = X_arr - y_curr
        dists = np.linalg.norm(diffs, axis=1)
        nonzeros = dists > eps

        if not np.any(nonzeros):
            return np.asarray(y_curr, dtype=np.float64)

        inv_dists = 1.0 / dists[nonzeros]
        T = np.sum(X_arr[nonzeros] * inv_dists[:, None], axis=0) / np.sum(inv_dists)

        zero_count = int(X_arr.shape[0] - np.count_nonzero(nonzeros))
        if zero_count == 0:
            y_new = T
        else:
            R = (T - y_curr) * np.sum(inv_dists)
            r = np.linalg.norm(R)
            if r == 0.0:
                y_new = np.asarray(y_curr, dtype=np.float64)
            else:
                rinv = zero_count / r
                y_new = max(0.0, 1.0 - rinv) * T + min(1.0, rinv) * y_curr

        denom = np.linalg.norm(y_new)
        if denom == 0.0:
            if np.linalg.norm(y_new - y_curr) < tol:
                y_curr = y_new
                break
        else:
            if np.linalg.norm(y_new - y_curr) / denom < tol:
                y_curr = y_new
                break
        y_curr = y_new

    return np.asarray(y_curr, dtype=np.float64)


def block_geometric_median(X: ArrayLike, blocksize: Optional[int] = None, *args: Any) -> Array:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2D [observations, variables].")
    if blocksize is None:
        blocksize = 1
    if blocksize < 1:
        raise ValueError("blocksize must be at least 1.")
    if blocksize > 1:
        o, v = X_arr.shape
        r = o % blocksize
        b = (o - r) // blocksize
        if r > 0:
            head = X_arr[: (o - r), :].reshape(blocksize, b * v, order="F").sum(axis=0).reshape(b, v, order="F")
            tail = X_arr[(o - r) :, :].sum(axis=0, keepdims=True) * (blocksize / r)
            X_arr = np.vstack([head, tail])
        else:
            X_arr = X_arr.reshape(blocksize, b * v, order="F").sum(axis=0).reshape(b, v, order="F")
    return geometric_median(X_arr, *args) / float(blocksize)


def fit_eeg_distribution(
    X: ArrayLike,
    min_clean_fraction: Optional[float] = None,
    max_dropout_fraction: Optional[float] = None,
    quants: Optional[Sequence[float]] = None,
    step_sizes: Optional[Sequence[float]] = None,
    beta: Optional[Sequence[float]] = None,
) -> Tuple[float, float, float, float]:
    X_arr = np.asarray(X, dtype=np.float64).reshape(-1)
    if X_arr.size < 2:
        raise ValueError("Need at least two samples to fit the EEG distribution.")

    if min_clean_fraction is None:
        min_clean_fraction = 0.25
    if max_dropout_fraction is None:
        max_dropout_fraction = 0.1
    if quants is None:
        quants = (0.022, 0.6)
    if step_sizes is None:
        step_sizes = (0.01, 0.01)
    if beta is None:
        beta = np.arange(1.7, 3.5 + 1e-12, 0.15)

    quants_arr = np.asarray(quants, dtype=np.float64).reshape(-1)
    step_arr = np.asarray(step_sizes, dtype=np.float64).reshape(-1)
    beta_arr = np.asarray(beta, dtype=np.float64).reshape(-1)

    if quants_arr.size != 2:
        raise ValueError("Fit quantiles must be a 2-element vector.")
    if np.any((quants_arr < 0) | (quants_arr > 1)):
        raise ValueError("Unreasonable fit quantiles.")
    if np.any((step_arr < 0.0001) | (step_arr > 0.1)):
        raise ValueError("Unreasonable step sizes.")
    if np.any((beta_arr >= 7) | (beta_arr <= 1)):
        raise ValueError("Unreasonable shape range.")

    X_arr = np.sort(X_arr)
    n = X_arr.size

    zbounds = []
    rescales = []
    for b in beta_arr:
        signed = np.sign(quants_arr - 0.5) * (2.0 * quants_arr - 1.0)
        bounds = np.sign(quants_arr - 0.5) * np.power(special.gammaincinv(1.0 / b, signed), 1.0 / b)
        zbounds.append(bounds)
        rescales.append(b / (2.0 * math.gamma(1.0 / b)))

    lower_min = float(np.min(quants_arr))
    max_width = float(np.diff(quants_arr).item())
    min_width = float(min_clean_fraction * max_width)

    lower_grid = np.arange(lower_min, lower_min + max_dropout_fraction + step_arr[0] / 2.0, step_arr[0], dtype=np.float64)
    row_count = int(matlab_round(n * max_width))
    base_rows = np.arange(row_count, dtype=np.int64)[:, None]
    start_cols = matlab_round(n * lower_grid).astype(np.int64)[None, :]
    sample_idx = base_rows + start_cols
    sample_idx = np.clip(sample_idx, 0, n - 1)
    X_mat = X_arr[sample_idx]
    X1 = X_mat[0, :].copy()
    X_mat = X_mat - X1[None, :]

    opt_val = np.inf
    opt_beta = None
    opt_bounds = None
    opt_lu = None

    widths = np.arange(max_width, min_width - step_arr[1] / 2.0, -step_arr[1], dtype=np.float64)
    for width in widths:
        m = int(matlab_round(n * width))
        if m <= 1:
            continue
        nbins = int(matlab_round(3.0 * np.log2(1.0 + m / 2.0)))
        if nbins < 1:
            continue
        denom = X_mat[m - 1, :].copy()
        denom[denom == 0] = np.finfo(np.float64).tiny
        H = X_mat[:m, :] * (nbins / denom[None, :])
        bin_idx = np.floor(H).astype(np.int64)
        bin_idx = np.clip(bin_idx, 0, nbins)
        logq = np.empty((nbins + 1, H.shape[1]), dtype=np.float64)
        for col in range(H.shape[1]):
            counts = np.bincount(bin_idx[:, col], minlength=nbins + 1)
            logq[:, col] = np.log(counts + 0.01)

        for beta_idx, b in enumerate(beta_arr):
            bounds = zbounds[beta_idx]
            x = bounds[0] + (np.arange(0.5, nbins, 1.0) / nbins) * (bounds[1] - bounds[0])
            p = np.exp(-np.abs(x) ** b) * rescales[beta_idx]
            p = p / np.sum(p)
            kl = np.sum(p[:, None] * (np.log(p)[:, None] - logq[:-1, :]), axis=0) + np.log(m)
            idx = int(np.argmin(kl))
            min_val = float(kl[idx])
            if min_val < opt_val:
                opt_val = min_val
                opt_beta = float(b)
                opt_bounds = bounds.copy()
                opt_lu = np.array([X1[idx], X1[idx] + X_mat[m - 1, idx]], dtype=np.float64)

    if opt_beta is None or opt_bounds is None or opt_lu is None:
        raise RuntimeError("Failed to fit EEG distribution.")

    alpha = float((opt_lu[1] - opt_lu[0]) / np.diff(opt_bounds).item())
    mu = float(opt_lu[0] - opt_bounds[0] * alpha)
    beta_out = float(opt_beta)
    sig = float(np.sqrt((alpha**2) * math.gamma(3.0 / beta_out) / math.gamma(1.0 / beta_out)))
    return mu, sig, alpha, beta_out


def moving_average(N: int, X: ArrayLike, Zi: Optional[ArrayLike] = None) -> Tuple[Array, Array]:
    if N < 1:
        raise ValueError("N must be at least 1.")

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2D [channels, samples].")

    if Zi is None:
        Zi_arr = np.zeros((X_arr.shape[0], N), dtype=np.float64)
    else:
        Zi_arr = np.asarray(Zi, dtype=np.float64)
    Y = np.concatenate([Zi_arr, X_arr], axis=1)
    M = Y.shape[1]
    idx_lo = np.arange(0, M - N, dtype=np.int64)
    idx_hi = np.arange(N, M, dtype=np.int64)
    idx = np.empty(2 * (M - N), dtype=np.int64)
    idx[0::2] = idx_lo
    idx[1::2] = idx_hi
    signs = np.empty(2 * (M - N), dtype=np.float64)
    signs[0::2] = -1.0 / N
    signs[1::2] = 1.0 / N
    X_ma = np.cumsum(Y[:, idx] * signs[None, :], axis=1)[:, 1::2]
    Zf = np.concatenate([-(X_ma[:, [-1]] * N - Y[:, [M - N]]), Y[:, (M - N + 1) :]], axis=1)
    return np.asarray(X_ma, dtype=np.float64), np.asarray(Zf, dtype=np.float64)


__all__ = [
    "block_geometric_median",
    "fit_eeg_distribution",
    "geometric_median",
    "moving_average",
]

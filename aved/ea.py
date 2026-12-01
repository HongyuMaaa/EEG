"""Label-free Euclidean Alignment (EA) and Mirror-Equivariant Euclidean Alignment (SymEA) for CAR-referenced EEG.

Because Common Average Reference (CAR) enforces ``1^T X = 0``, the channel covariance ``R = E[X X^T]`` has rank at
most ``C - 1`` (nullspace spanned by the all-ones vector ``1``). Computing ``R^{-1/2}`` naively amplifies floating-point
round-off in the CAR nullspace by ~1e7.

This module computes the whitener strictly on the ``(C - 1)``-dimensional zero-mean CAR subspace:
  * ``ea_whitener(X)``: standard label-free Euclidean Alignment on the CAR subspace (with small shrinkage ``reg``).
  * ``sym_ea_whitener(X, ch_names)``: Mirror-Equivariant Euclidean Alignment using ``R_sym = 0.5 * (R + M R M^T)``.
    Because ``M`` is an orthogonal involution fixing ``1``, ``W_sym`` commutes with ``M`` exactly:
    ``W_sym @ (M @ x) == M @ (W_sym @ x)``, aligning cross-subject spatial covariance without leaking symmetric common
    visual responses into the antisymmetric lateralisation stream ``(x - M x) / 2``.
  * ``sym_zscore(X, ch_names)``: diagonal mirror-symmetric per-channel normalisation (homologous L/R pairs share the
    pooled RMS ``sqrt(0.5 * (sd_L^2 + sd_R^2))``), fixing asymmetric per-channel z-scoring.
"""

from __future__ import annotations

import numpy as np

from .models.lrmoe import MIRROR_PAIRS, mirror_index


def _car_projector(n_channels: int) -> np.ndarray:
    return np.eye(n_channels, dtype=np.float64) - np.ones((n_channels, n_channels), dtype=np.float64) / n_channels


def _cov_trials(X: np.ndarray) -> np.ndarray:
    """Mean spatial covariance (C, C) over trials and time after removing per-channel DC offset."""
    Xc = X.astype(np.float64) - X.mean(axis=(0, 2), keepdims=True)
    # Re-project onto CAR subspace to eliminate float32 drift
    P = _car_projector(X.shape[1])
    Xc = np.einsum("ij,njt->nit", P, Xc)
    return np.einsum("nct,ndt->cd", Xc, Xc) / (Xc.shape[0] * Xc.shape[2])


def _inv_sqrt_car(R: np.ndarray, reg: float = 0.01) -> np.ndarray:
    """Inverse square root of covariance ``R`` restricted to the ``(C - 1)``-dimensional CAR subspace."""
    C = R.shape[0]
    P = _car_projector(C)
    R_car = P @ R @ P
    scale = np.trace(R_car) / max(C - 1, 1)
    if scale <= 1e-15:
        return P.astype(np.float32)
    R_reg = (1.0 - reg) * R_car + reg * scale * P
    evals, evecs = np.linalg.eigh(R_reg)
    # Drop the single CAR null mode (eigenvalue ~ 0 along the all-ones vector)
    ones = np.ones(C, dtype=np.float64) / np.sqrt(C)
    null_idx = int(np.argmax(np.abs(evecs.T @ ones)))
    inv_sqrt = np.zeros(C, dtype=np.float64)
    for k in range(C):
        if k != null_idx and evals[k] > 1e-10 * scale:
            inv_sqrt[k] = 1.0 / np.sqrt(evals[k])
    W = (evecs * inv_sqrt[None, :]) @ evecs.T
    W = P @ W @ P
    return W.astype(np.float32)


def ea_whitener(X_ref: np.ndarray, reg: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(W, mean)`` from reference unlabelled trials ``X_ref`` (N, C, T); apply as ``W @ (X - mean[:, None])``."""
    mean = X_ref.mean(axis=(0, 2)).astype(np.float32)
    W = _inv_sqrt_car(_cov_trials(X_ref), reg=reg)
    return W, mean


def sym_ea_whitener(X_ref: np.ndarray, ch_names: list[str], reg: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Mirror-equivariant EA whitener ``(W_sym, mean_sym)`` commuting identically with the mirror permutation ``M``."""
    m = mirror_index(ch_names)
    mu_raw = X_ref.mean(axis=(0, 2)).astype(np.float64)
    mean_sym = (0.5 * (mu_raw + mu_raw[m])).astype(np.float32)
    R = _cov_trials(X_ref)
    R_sym = 0.5 * (R + R[np.ix_(m, m)])
    W_sym = _inv_sqrt_car(R_sym, reg=reg)
    return W_sym, mean_sym


def apply_ea(X: np.ndarray, W: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Apply spatial whitener ``W`` (C, C) and channel offset ``mean`` (C,) to trials ``X`` (N, C, T)."""
    Xc = X.astype(np.float32) - mean[None, :, None]
    return np.einsum("cd,ndt->nct", W, Xc).astype(np.float32)


def sym_channel_stats(X_ref: np.ndarray, ch_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Mirror-symmetric per-channel mean and RMS std: each mirror pair (L, R) shares pooled mean and pooled variance."""
    m = mirror_index(ch_names)
    mu = X_ref.mean(axis=(0, 2)).astype(np.float64)
    var = X_ref.var(axis=(0, 2)).astype(np.float64)
    mu_sym = 0.5 * (mu + mu[m])
    sd_sym = np.sqrt(0.5 * (var + var[m])).clip(min=1e-6)
    return mu_sym.astype(np.float32), sd_sym.astype(np.float32)

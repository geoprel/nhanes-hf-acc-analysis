"""Butterworth filtering and ENMO / SVM / MAD window reducers (mg)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from acc_io import FS

G_TO_MG = 1000.0
WINDOW_SECS = (5, 60, 360)  # 5 s, 1 min, 6 min
SED_MG = 45.8 # 16.7 for HF from Dibben GO 2020
MVPA_MG = 100 # 43.6 for HF from Dibben GO 2020
PERCENTILES = [70, 75, 80, 85, 90, 95, 99, 100]


def butter_sos(order: int = 4, cutoff_hz: float = 5.0, fs: float = FS):
    return butter(order, cutoff_hz, btype="low", fs=fs, output="sos")


def filter_xyz(xyz: np.ndarray, sos=None) -> np.ndarray:
    """Low-pass filter each axis on contiguous finite runs (NaN-safe)."""
    if sos is None:
        sos = butter_sos()
    out = np.full_like(xyz, np.nan, dtype=np.float32)
    finite = np.isfinite(xyz).all(axis=1)
    if not finite.any():
        return out
    # Contiguous True runs
    padded = np.concatenate([[False], finite, [False]])
    edges = np.diff(padded.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        # sosfiltfilt needs length > padlen (~3 * (2*order+1) for order-4 SOS)
        if e - s < 32:
            out[s:e] = xyz[s:e]
            continue
        for ax in range(3):
            out[s:e, ax] = sosfiltfilt(sos, xyz[s:e, ax].astype(np.float64)).astype(np.float32)
    return out


def vector_magnitude_mg(xyz: np.ndarray) -> np.ndarray:
    """Euclidean norm in milligravity. NaN if any axis is NaN."""
    vm = G_TO_MG * np.sqrt(np.sum(xyz.astype(np.float64) ** 2, axis=1))
    bad = ~np.isfinite(xyz).all(axis=1)
    vm[bad] = np.nan
    return vm


def window_metrics(vm_mg: np.ndarray, window_sec: int, fs: int = FS) -> dict[str, np.ndarray]:
    """Non-overlapping midnight-aligned windows. Compute on finite samples; NaN if none."""
    n_win = int(window_sec * fs)
    n = (len(vm_mg) // n_win) * n_win
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return {
            "enmo": empty,
            "svm": empty,
            "mad": empty,
            "n_valid_samples": empty.astype(np.int32),
        }
    reshaped = vm_mg[:n].reshape(-1, n_win)
    valid = np.isfinite(reshaped)
    n_valid = valid.sum(axis=1).astype(np.int32)
    # Mean of max(vm-1000, 0); SVM mean |vm-1000|; MAD mean |vm - mean(vm)|
    import warnings

    with np.errstate(invalid="ignore", divide="ignore"):
        vm = reshaped.copy()
        enmo_samp = np.where(valid, np.maximum(vm - G_TO_MG, 0.0), np.nan)
        svm_samp = np.where(valid, np.abs(vm - G_TO_MG), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            enmo = np.nanmean(enmo_samp, axis=1)
            svm = np.nanmean(svm_samp, axis=1)
            mean_vm = np.nanmean(np.where(valid, vm, np.nan), axis=1, keepdims=True)
            mad_samp = np.where(valid, np.abs(vm - mean_vm), np.nan)
            mad = np.nanmean(mad_samp, axis=1)
    none = n_valid == 0
    enmo[none] = np.nan
    svm[none] = np.nan
    mad[none] = np.nan
    return {
        "enmo": enmo.astype(np.float64),
        "svm": svm.astype(np.float64),
        "mad": mad.astype(np.float64),
        "n_valid_samples": n_valid,
    }


def apply_sample_mask(xyz: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = xyz.copy()
    out[~keep] = np.nan
    return out

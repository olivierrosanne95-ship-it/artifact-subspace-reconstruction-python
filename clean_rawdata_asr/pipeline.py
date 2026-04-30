from __future__ import annotations

import copy
import math
import warnings
from collections.abc import MutableMapping
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg

from .filtering import _default_yulewalk_filter, _lfilter_channels
from .statistics import block_geometric_median, fit_eeg_distribution, moving_average
from .types import ASRNotImplementedError, ASRSignal, Array
from .utils import _ensure_signal, _signal_get, _signal_set, hlp_memfree, matlab_round


def _validate_srate(srate: float) -> float:
    srate = float(srate)
    if srate <= 0:
        raise ValueError("srate must be positive.")
    return srate


def _validate_window_overlap(window_overlap: float) -> float:
    window_overlap = float(window_overlap)
    if not 0 <= window_overlap < 1:
        raise ValueError("window_overlap must be in the range [0, 1).")
    return window_overlap


def _normalize_max_bad_channels(max_bad_channels: float, n_channels: int) -> int:
    if 0 < max_bad_channels < 1:
        max_bad_channels = float(matlab_round(n_channels * max_bad_channels))
    max_bad_channels_int = int(max_bad_channels)
    if not 0 <= max_bad_channels_int < n_channels:
        raise ValueError("max_bad_channels must resolve to an integer in [0, n_channels - 1].")
    return max_bad_channels_int


def _normalize_maxdims(maxdims: float, n_channels: int) -> int:
    if maxdims < 1:
        maxdims = float(matlab_round(n_channels * maxdims))
    maxdims_int = int(maxdims)
    if not 0 <= maxdims_int <= n_channels:
        raise ValueError("maxdims must resolve to an integer in [0, n_channels].")
    return maxdims_int


def clean_windows(
    signal_obj: Union[ASRSignal, MutableMapping[str, Any], Any],
    max_bad_channels: Optional[float] = None,
    zthresholds: Optional[Sequence[float]] = None,
    window_len: Optional[float] = None,
    window_overlap: Optional[float] = None,
    max_dropout_fraction: Optional[float] = None,
    min_clean_fraction: Optional[float] = None,
    truncate_quant: Optional[Sequence[float]] = None,
    step_sizes: Optional[Sequence[float]] = None,
    shape_range: Optional[Sequence[float]] = None,
) -> Tuple[Any, NDArray[np.bool_]]:
    sig = _ensure_signal(signal_obj)
    if max_bad_channels is None:
        max_bad_channels = 0.2
    if zthresholds is None:
        zthresholds = (-3.5, 5.0)
    if window_len is None:
        window_len = 1.0
    if window_overlap is None:
        window_overlap = 0.66
    if max_dropout_fraction is None:
        max_dropout_fraction = 0.1
    if min_clean_fraction is None:
        min_clean_fraction = 0.25
    if truncate_quant is None:
        truncate_quant = (0.022, 0.6)
    if step_sizes is None:
        step_sizes = (0.01, 0.01)
    if shape_range is None:
        shape_range = np.arange(1.7, 3.5 + 1e-12, 0.15)

    data = np.asarray(_signal_get(sig, "data"), dtype=np.float64)
    srate = _validate_srate(_signal_get(sig, "srate"))
    C, S = data.shape
    max_bad_channels_int = _normalize_max_bad_channels(float(max_bad_channels), C)

    N = int(matlab_round(float(window_len) * srate))
    if N <= 0 or S <= N:
        raise ValueError("Not enough data for clean_windows.")
    window_overlap = _validate_window_overlap(float(window_overlap))
    step = N * (1.0 - window_overlap)
    if step <= 0:
        raise ValueError("window_overlap produces a non-positive window step.")

    wnd = np.arange(0, N, dtype=np.int64)
    offsets = matlab_round(np.arange(0.0, S - N, step, dtype=np.float64)).astype(np.int64)
    if offsets.size == 0:
        raise ValueError("No windows available for clean_windows.")

    wz = np.empty((C, offsets.size), dtype=np.float64)
    for c in range(C - 1, -1, -1):
        channel_power = data[c, :] ** 2
        windows = channel_power[offsets[None, :] + wnd[:, None]]
        channel_rms = np.sqrt(np.sum(windows, axis=0) / N)
        mu, sig_est, _, _ = fit_eeg_distribution(
            channel_rms,
            min_clean_fraction,
            max_dropout_fraction,
            truncate_quant,
            step_sizes,
            shape_range,
        )
        wz[c, :] = (channel_rms - mu) / sig_est

    swz = np.sort(wz, axis=0)
    remove_mask = np.zeros(swz.shape[1], dtype=bool)
    zthr = np.asarray(zthresholds, dtype=np.float64)
    if np.max(zthr) > 0:
        remove_mask[swz[C - 1 - max_bad_channels_int, :] > np.max(zthr)] = True
    if np.min(zthr) < 0:
        remove_mask[swz[max_bad_channels_int, :] < np.min(zthr)] = True

    removed_windows = np.flatnonzero(remove_mask)
    sample_mask = np.ones(S, dtype=bool)
    if removed_windows.size:
        removed_samples = offsets[removed_windows][None, :] + wnd[:, None]
        sample_mask[removed_samples.ravel(order="F")] = False

    data_kept = data[:, sample_mask]
    _signal_set(sig, "data", data_kept)
    _signal_set(sig, "pnts", int(data_kept.shape[1]))
    xmin = float(_signal_get(sig, "xmin", 0.0))
    _signal_set(sig, "xmax", xmin + (data_kept.shape[1] - 1) / srate if data_kept.shape[1] else xmin)
    for name in ("event", "urevent", "epoch", "icaact", "reject", "stats", "specdata", "specicaact"):
        if _signal_get(sig, name) is not None:
            _signal_set(sig, name, [])

    etc = _signal_get(sig, "etc", {})
    if not isinstance(etc, MutableMapping):
        etc = dict(etc)
    existing_mask = etc.get("clean_sample_mask")
    if existing_mask is not None:
        existing_mask = np.asarray(existing_mask).astype(bool)
        one_inds = np.flatnonzero(existing_mask)
        if len(one_inds) == len(sample_mask):
            existing_mask[one_inds] = sample_mask
            etc["clean_sample_mask"] = existing_mask
        else:
            etc["clean_sample_mask"] = sample_mask
    else:
        etc["clean_sample_mask"] = sample_mask
    _signal_set(sig, "etc", etc)

    return sig, sample_mask


def asr_calibrate(
    X: ArrayLike,
    srate: float,
    cutoff: Optional[float] = None,
    blocksize: Optional[int] = None,
    B: Optional[ArrayLike] = None,
    A: Optional[ArrayLike] = None,
    window_len: Optional[float] = None,
    window_overlap: Optional[float] = None,
    max_dropout_fraction: Optional[float] = None,
    min_clean_fraction: Optional[float] = None,
    maxmem: Optional[float] = None,
) -> Dict[str, Any]:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError("X must be 2D [channels, samples].")
    C, S = X_arr.shape
    srate = _validate_srate(srate)

    if cutoff is None:
        cutoff = 5.0
    cutoff = float(cutoff)
    if blocksize is None:
        blocksize = 10
    if blocksize < 1:
        raise ValueError("blocksize must be at least 1.")
    if maxmem is None:
        maxmem = hlp_memfree() / (2**21)
    blocksize = max(int(blocksize), int(math.ceil((C * C * S * 8 * 3 * 2) / (float(maxmem) * (2**21)))))

    if A is None or B is None:
        B_arr, A_arr = _default_yulewalk_filter(srate)
    else:
        B_arr = np.asarray(B, dtype=np.float64)
        A_arr = np.asarray(A, dtype=np.float64)

    if window_len is None:
        window_len = 0.5
    if window_overlap is None:
        window_overlap = 0.66
    if max_dropout_fraction is None:
        max_dropout_fraction = 0.1
    if min_clean_fraction is None:
        min_clean_fraction = 0.25

    window_overlap = _validate_window_overlap(float(window_overlap))
    X_arr = X_arr.copy()
    X_arr[~np.isfinite(X_arr)] = 0.0

    X_filt, iirstate = _lfilter_channels(B_arr, A_arr, X_arr)
    X_work = X_filt.T
    if not np.isfinite(X_work).all():
        raise ValueError(
            "The IIR filter diverged on your data. Try a more conservative filter or remove bad sections/channels first."
        )

    U = np.zeros((len(range(1, S + 1, blocksize)), C * C), dtype=np.float64)
    for k in range(1, blocksize + 1):
        range_1based = np.arange(k, S + k, blocksize, dtype=np.int64)
        range_1based = np.minimum(S, range_1based)
        idx = range_1based - 1
        xr = X_work[idx, :]
        term = (xr[:, :, None] * xr[:, None, :]).reshape(U.shape[0], C * C)
        U += term

    med = block_geometric_median(U / blocksize)
    if np.isnan(med[0]) and U.shape[1] == 1:
        med = np.median(U, axis=0)
    M = np.real(linalg.sqrtm(med.reshape(C, C)))

    N = int(matlab_round(float(window_len) * srate))
    if S < N:
        raise ValueError("Not enough reference data. Try changing the BurstCriterionRefTolerances parameters.")

    _evals, V = np.linalg.eigh(M)
    X_proj = np.abs(X_work @ V)
    mu = np.zeros(C, dtype=np.float64)
    sig = np.zeros(C, dtype=np.float64)
    offset_step = N * (1.0 - window_overlap)
    if offset_step <= 0:
        raise ValueError("window_overlap produces a non-positive window step.")
    offsets = matlab_round(np.arange(0.0, S - N, offset_step, dtype=np.float64)).astype(np.int64)
    if offsets.size == 0:
        raise ValueError("Not enough reference data. Try changing the BurstCriterionRefTolerances parameters.")
    wnd = np.arange(0, N, dtype=np.int64)
    for c in range(C - 1, -1, -1):
        rms = X_proj[:, c] ** 2
        rms = np.sqrt(np.sum(rms[offsets[None, :] + wnd[:, None]], axis=0) / N)
        if rms.size == 1:
            raise ValueError("Not enough reference data. Try changing the BurstCriterionRefTolerances parameters.")
        mu[c], sig[c], _, _ = fit_eeg_distribution(rms, min_clean_fraction, max_dropout_fraction)
    T = np.diag(mu + cutoff * sig) @ V.T

    return {
        "M": np.asarray(M, dtype=np.float64),
        "T": np.asarray(T, dtype=np.float64),
        "B": B_arr,
        "A": A_arr,
        "cov": None,
        "carry": None,
        "iir": iirstate,
        "last_R": None,
        "last_trivial": True,
    }


def asr_process(
    data: ArrayLike,
    srate: float,
    state: Dict[str, Any],
    windowlen: Optional[float] = None,
    lookahead: Optional[float] = None,
    stepsize: Optional[int] = None,
    maxdims: Optional[float] = None,
    maxmem: Optional[float] = None,
    usegpu: Optional[bool] = None,
) -> Tuple[Array, Dict[str, Any]]:
    data_arr = np.asarray(data, dtype=np.float64)
    if data_arr.ndim != 2:
        raise ValueError("data must be 2D [channels, samples].")
    srate = _validate_srate(srate)

    if windowlen is None:
        windowlen = 0.5
    windowlen = max(float(windowlen), 1.5 * data_arr.shape[0] / srate)
    if lookahead is None:
        lookahead = windowlen / 2.0
    if stepsize is None:
        stepsize = 32
    if stepsize < 1:
        raise ValueError("stepsize must be at least 1.")
    if maxdims is None:
        maxdims = 0.66
    if usegpu is None:
        usegpu = False
    if usegpu:
        warnings.warn("usegpu=True was requested, but this translation currently runs on CPU.")
    if maxmem is None:
        maxmem = hlp_memfree() / (2**21)
    if data_arr.size == 0:
        return data_arr, state

    state_out = copy.deepcopy(state)
    C, S = data_arr.shape
    maxdims_int = _normalize_maxdims(float(maxdims), C)
    N = int(matlab_round(windowlen * srate))
    P = int(matlab_round(float(lookahead) * srate))
    T = np.asarray(state_out["T"], dtype=np.float64)
    M = np.asarray(state_out["M"], dtype=np.float64)
    A = np.asarray(state_out["A"], dtype=np.float64)
    B = np.asarray(state_out["B"], dtype=np.float64)

    carry = state_out.get("carry")
    if carry is None or (isinstance(carry, np.ndarray) and carry.size == 0):
        if P > 0:
            idx = np.mod(np.arange(P + 1, 1, -1, dtype=np.int64) - 1, S)
            carry = np.repeat((2.0 * data_arr[:, [0]]), P, axis=1) - data_arr[:, idx]
        else:
            carry = np.zeros((C, 0), dtype=np.float64)
        state_out["carry"] = carry
    else:
        carry = np.asarray(carry, dtype=np.float64)

    data_work = np.concatenate([carry, data_arr], axis=1)
    data_work[~np.isfinite(data_work)] = 0.0

    if maxmem * 1024 * 1024 - C * C * P * 8 * 3 < 0:
        maxmem = hlp_memfree() / (2**21)
        if maxmem * 1024 * 1024 - C * C * P * 8 * 3 < 0:
            raise MemoryError("Not enough memory")

    denom = maxmem * 1024 * 1024 - C * C * P * 8 * 3
    splits = int(math.ceil((C * C * S * 8 * 8 + C * C * 8 * S / stepsize + C * S * 8 * 2 + S * 8 * 5) / denom))
    splits = min(max(splits, 1), 10000)

    for i in range(1, splits + 1):
        start = 1 + math.floor((i - 1) * S / splits)
        stop = min(S, math.floor(i * S / splits))
        range_1based = np.arange(start, stop + 1, dtype=np.int64)
        if range_1based.size == 0:
            continue
        idx_stats = range_1based + P - 1
        X, state_out["iir"] = _lfilter_channels(B, A, data_work[:, idx_stats], state_out.get("iir"))
        Xcov, state_out["cov"] = moving_average(
            N,
            (X[None, :, :] * X[:, None, :]).reshape(C * C, -1),
            state_out.get("cov"),
        )
        update_at = np.minimum(np.arange(stepsize, Xcov.shape[1] + stepsize, stepsize, dtype=np.int64), Xcov.shape[1])
        if state_out.get("last_R") is None:
            update_at = np.r_[1, update_at]
            state_out["last_R"] = np.eye(C, dtype=np.float64)
        Xcov = Xcov[:, update_at - 1].reshape(C, C, -1)

        last_n = 0
        for j in range(Xcov.shape[2]):
            D, V = np.linalg.eigh(Xcov[:, :, j])
            order = np.argsort(D)
            D = D[order]
            V = V[:, order]
            thresh = np.sum((T @ V) ** 2, axis=0)
            keep = (D < thresh) | ((np.arange(1, C + 1) < (C - maxdims_int)))
            trivial = bool(np.all(keep))
            if not trivial:
                scaled = (V.T @ M) * keep[:, None]
                R = np.real(M @ np.linalg.pinv(scaled) @ V.T)
            else:
                R = np.eye(C, dtype=np.float64)

            n = int(update_at[j])
            if (not trivial) or (not bool(state_out.get("last_trivial", True))):
                subrange_1based = range_1based[last_n:n]
                if subrange_1based.size:
                    sub_idx = subrange_1based - 1
                    blend = (1.0 - np.cos(np.pi * np.arange(1, (n - last_n) + 1, dtype=np.float64) / (n - last_n))) / 2.0
                    data_work[:, sub_idx] = (blend[None, :] * (R @ data_work[:, sub_idx])) + (
                        (1.0 - blend)[None, :] * (np.asarray(state_out["last_R"]) @ data_work[:, sub_idx])
                    )
            last_n = n
            state_out["last_R"] = R
            state_out["last_trivial"] = trivial

    if P > 0:
        state_out["carry"] = np.concatenate([np.asarray(state_out["carry"]), data_work[:, -P:]], axis=1)[:, -P:]
        outdata = data_work[:, :-P]
    else:
        state_out["carry"] = np.zeros((C, 0), dtype=np.float64)
        outdata = data_work
    return np.asarray(outdata, dtype=np.float64), state_out


def clean_asr(
    signal_obj: Union[ASRSignal, MutableMapping[str, Any], Any],
    cutoff: Optional[float] = None,
    windowlen: Optional[float] = None,
    stepsize: Optional[int] = None,
    maxdims: Optional[float] = None,
    ref_maxbadchannels: Optional[Union[float, str, Any]] = None,
    ref_tolerances: Optional[Union[Sequence[float], str]] = None,
    ref_wndlen: Optional[Union[float, str]] = None,
    usegpu: Optional[bool] = None,
    useriemannian: Optional[bool] = None,
    maxmem: Optional[float] = None,
) -> Any:
    sig = _ensure_signal(signal_obj)

    if cutoff is None:
        cutoff = 5.0
    if windowlen is None:
        windowlen = max(0.5, 1.5 * int(_signal_get(sig, "nbchan")) / float(_signal_get(sig, "srate")))
    if stepsize is None:
        stepsize = None
    if maxdims is None:
        maxdims = 0.66
    if ref_maxbadchannels is None:
        ref_maxbadchannels = 0.075
    if ref_tolerances is None:
        ref_tolerances = (-3.5, 5.5)
    if ref_wndlen is None:
        ref_wndlen = 1.0
    if usegpu is None:
        usegpu = False
    if maxmem is None:
        maxmem = 64.0
    if useriemannian is None:
        useriemannian = False
    if useriemannian:
        raise ASRNotImplementedError(
            "This first translation step ports the standard ASR path. The Riemannian path (asr_calibrate_r/asr_process_r) is not included yet."
        )

    data = np.asarray(_signal_get(sig, "data"), dtype=np.float64)
    _signal_set(sig, "data", data)

    if (
        isinstance(ref_maxbadchannels, (int, float, np.floating))
        and isinstance(ref_tolerances, (tuple, list, np.ndarray))
        and isinstance(ref_wndlen, (int, float, np.floating))
    ):
        try:
            ref_section, _ = clean_windows(sig, float(ref_maxbadchannels), ref_tolerances, float(ref_wndlen))
        except Exception as exc:
            warnings.warn(
                "Falling back to using the entire data for calibration because automatic calibration-section extraction failed: "
                + str(exc)
            )
            ref_section = sig
    elif ref_maxbadchannels == "off" or ref_tolerances == "off" or ref_wndlen == "off":
        ref_section = sig
    elif hasattr(ref_maxbadchannels, "data") and hasattr(ref_maxbadchannels, "srate"):
        ref_section = _ensure_signal(ref_maxbadchannels)
    elif isinstance(ref_maxbadchannels, MutableMapping) and all(k in ref_maxbadchannels for k in ("data", "srate")):
        ref_section = _ensure_signal(ref_maxbadchannels)
    elif isinstance(ref_maxbadchannels, str):
        raise ValueError(
            "Passing the name of a workspace variable is a MATLAB feature and is not supported in this Python translation. "
            "Pass the calibration signal object directly or use 'off'."
        )
    else:
        raise ValueError("Unsupported value for argument ref_maxbadchannels.")

    state = asr_calibrate(
        _signal_get(ref_section, "data"),
        _signal_get(ref_section, "srate"),
        cutoff,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        maxmem,
    )

    if stepsize is None:
        stepsize = int(math.floor(float(_signal_get(sig, "srate")) * float(windowlen) / 2.0))

    half_window = int(matlab_round(float(windowlen) / 2.0 * float(_signal_get(sig, "srate"))))
    tail_idx = np.arange(data.shape[1] - 2, data.shape[1] - half_window - 2, -1, dtype=np.int64)
    tail_idx = np.clip(tail_idx, 0, data.shape[1] - 1)
    sig_extrap = np.concatenate([data, 2.0 * data[:, [-1]] - data[:, tail_idx]], axis=1)

    cleaned, state = asr_process(
        sig_extrap,
        float(_signal_get(sig, "srate")),
        state,
        windowlen,
        float(windowlen) / 2.0,
        stepsize,
        maxdims,
        maxmem,
        usegpu,
    )
    carry_len = np.asarray(state["carry"]).shape[1]
    if carry_len > 0:
        cleaned = cleaned[:, carry_len:]
    _signal_set(sig, "data", cleaned)
    _signal_set(sig, "pnts", int(cleaned.shape[1]))
    xmin = float(_signal_get(sig, "xmin", 0.0))
    xmax = xmin + (cleaned.shape[1] - 1) / float(_signal_get(sig, "srate")) if cleaned.shape[1] else xmin
    _signal_set(sig, "xmax", xmax)
    return sig


__all__ = ["asr_calibrate", "asr_process", "clean_asr", "clean_windows"]

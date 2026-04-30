from __future__ import annotations

import copy
from collections.abc import MutableMapping
from typing import Any, Union

import numpy as np
from numpy.typing import ArrayLike

from .types import ASRSignal, Array


def matlab_round(x: Union[float, ArrayLike]) -> Union[int, Array]:
    """MATLAB-compatible round-half-away-from-zero."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.sign(arr) * np.floor(np.abs(arr) + 0.5)
    if np.isscalar(x):
        return int(out.item())
    return out.astype(np.int64)


def _clone_signal(signal_obj: Any) -> Any:
    return copy.deepcopy(signal_obj)


def _signal_get(signal_obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(signal_obj, MutableMapping):
        return signal_obj.get(name, default)
    return getattr(signal_obj, name, default)


def _signal_set(signal_obj: Any, name: str, value: Any) -> None:
    if isinstance(signal_obj, MutableMapping):
        signal_obj[name] = value
    else:
        setattr(signal_obj, name, value)


def _ensure_signal(signal_obj: Union[ASRSignal, MutableMapping[str, Any], Any]) -> Any:
    sig = _clone_signal(signal_obj)
    data = np.asarray(_signal_get(sig, "data"), dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("signal.data must be a 2D array shaped [channels, samples].")
    _signal_set(sig, "data", data)
    _signal_set(sig, "srate", float(_signal_get(sig, "srate")))
    if _signal_get(sig, "nbchan") is None:
        _signal_set(sig, "nbchan", int(data.shape[0]))
    if _signal_get(sig, "pnts") is None:
        _signal_set(sig, "pnts", int(data.shape[1]))
    if _signal_get(sig, "xmin") is None:
        _signal_set(sig, "xmin", 0.0)
    if _signal_get(sig, "xmax") is None:
        xmin = float(_signal_get(sig, "xmin", 0.0))
        xmax = xmin + (data.shape[1] - 1) / float(_signal_get(sig, "srate"))
        _signal_set(sig, "xmax", xmax)
    if _signal_get(sig, "etc") is None:
        _signal_set(sig, "etc", {})
    return sig


def hlp_memfree() -> float:
    """Best-effort free physical memory in bytes."""
    try:
        import psutil

        return float(psutil.virtual_memory().available)
    except Exception:
        return 1_000_000.0


__all__ = [
    "hlp_memfree",
    "matlab_round",
    "_clone_signal",
    "_ensure_signal",
    "_signal_get",
    "_signal_set",
]

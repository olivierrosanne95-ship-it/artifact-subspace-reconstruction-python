from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from .types import Array


_PRECOMPUTED_YULEWALK_COEFFS: Dict[int, Tuple[Sequence[float], Sequence[float]]] = {
    100: (
        [0.9314233528641650, -1.0023683814963549, -0.4125359862018213, 0.7631567476327510, 0.4160430392910331, -0.6549131038692215, -0.0372583518046807, 0.1916268458752655, 0.0462411971592346],
        [1.0000000000000000, -0.4544220180303844, -1.0007038682936749, 0.5374925521337940, 0.4905013360991340, -0.4861062879351137, -0.1995986490699414, 0.1830048420730026, 0.0457678549234644],
    ),
    128: (
        [1.1027301639165037, -2.0025621813611867, 0.8942119516481342, 0.1549979524226999, 0.0192366904488084, 0.1782897770278735, -0.5280306696498717, 0.2913540603407520, -0.0262209802526358],
        [1.0000000000000000, -1.1042042046423233, -0.3319558528606542, 0.5802946221107337, -0.0010360013915635, 0.0382167091925086, -0.2609928034425362, 0.0298719057761086, 0.0935044692959187],
    ),
    200: (
        [1.4489483325802353, -2.6692514764802775, 2.0813970620731115, -0.9736678877049534, 0.1054605060352928, -0.1889101692314626, 0.6111331636592364, -0.3616483013075088, 0.1834313060776763],
        [1.0000000000000000, -0.9913236099393967, 0.3159563145469344, -0.0708347481677557, -0.0558793822071149, -0.2539619026478943, 0.2473056615251193, -0.0420478437473110, 0.0077455718334464],
    ),
    256: (
        [1.7587013141770287, -4.3267624394458641, 5.7999880031015953, -6.2396625463547508, 5.3768079046882207, -3.7938218893374835, 2.1649108095226470, -0.8591392569863763, 0.2569361125627988],
        [1.0000000000000000, -1.7008039639301735, 1.9232830391058724, -2.0826929726929797, 1.5982638742557307, -1.0735854183930011, 0.5679719225652651, -0.1886181499768189, 0.0572954115997261],
    ),
    300: (
        [1.9153920676433143, -5.7748421104926795, 9.1864764859103936, -10.7350356619363630, 9.6423672437729007, -6.6181939699544277, 3.4219421494177711, -1.2622976569994351, 0.2968423019363821],
        [1.0000000000000000, -2.3143703322055491, 3.2222567327379434, -3.6030527704320621, 2.9645154844073698, -1.8842615840684735, 0.9222455868758080, -0.3103251703648485, 0.0634586449896364],
    ),
    500: (
        [2.3133520086975823, -11.9471223009159130, 29.1067166493384340, -43.7550171007238190, 44.3385767452216370, -30.9965523846388000, 14.6209883020737190, -4.2743412400311449, 0.5982553583777899],
        [1.0000000000000000, -4.6893329084452580, 10.5989986701080210, -14.9691518101365230, 14.3320358399731820, -9.4924317069169977, 4.2425899618982656, -1.1715600975178280, 0.1538048427717476],
    ),
    512: (
        [2.3275475636130865, -12.2166478485960430, 30.1632789058248850, -45.8009842020820410, 46.7261263011068880, -32.7796858196767220, 15.4623349612560630, -4.5019779685307473, 0.6242733481676324],
        [1.0000000000000000, -4.7827378944258703, 10.9780696236622980, -15.6795187888195360, 15.1281978667576310, -10.0632079834518220, 4.5014690636505614, -1.2394100873286753, 0.1614727510688058],
    ),
}


def _default_yulewalk_filter(srate: float) -> Tuple[Array, Array]:
    yulewalk_fn = getattr(signal, "yulewalk", None)
    if callable(yulewalk_fn):
        freqvals = np.array([0, 2, 3, 13, 16, 40, min(80, srate / 2 - 1)], dtype=np.float64) * 2.0 / srate
        freqvals = np.r_[freqvals, 1.0]
        amps = np.array([3, 0.75, 0.33, 0.33, 1, 1, 3, 3], dtype=np.float64)
        if srate < 80:
            freqvals = np.delete(freqvals, -2)
            amps = np.delete(amps, -1)
        try:
            return yulewalk_fn(8, freqvals, amps)
        except TypeError:
            pass

    key = int(round(float(srate)))
    if key in _PRECOMPUTED_YULEWALK_COEFFS:
        b, a = _PRECOMPUTED_YULEWALK_COEFFS[key]
        return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)

    nearest_key = min(_PRECOMPUTED_YULEWALK_COEFFS, key=lambda supported: abs(float(srate) - supported))
    nearest_rel_error = abs(float(srate) - float(nearest_key)) / float(nearest_key)
    if nearest_rel_error <= 0.03:
        warnings.warn(
            f"scipy.signal.yulewalk is unavailable; using the precomputed {nearest_key} Hz spectral filter "
            f"as a fallback for {float(srate):.3f} Hz.",
            RuntimeWarning,
            stacklevel=2,
        )
        b, a = _PRECOMPUTED_YULEWALK_COEFFS[nearest_key]
        return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)

    raise ValueError(
        "The yulewalk() function is unavailable and there is no precomputed spectral filter for this sampling rate. "
        "Use one of 100, 128, 200, 256, 300, 500, 512 Hz, provide B and A explicitly, or resample first."
    )


def _zero_lfilter_state(b: Array, a: Array, n_channels: int) -> Array:
    order = max(len(a), len(b)) - 1
    if order <= 0:
        return np.zeros((n_channels, 0), dtype=np.float64)
    return np.zeros((n_channels, order), dtype=np.float64)


def _lfilter_channels(b: Array, a: Array, x: Array, zi: Optional[Array] = None) -> Tuple[Array, Array]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must have shape [channels, samples].")
    if zi is None:
        zi_use = _zero_lfilter_state(np.asarray(b), np.asarray(a), x.shape[0])
    else:
        zi_use = np.asarray(zi, dtype=np.float64)
    y, zf = signal.lfilter(np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64), x, axis=1, zi=zi_use)
    return np.asarray(y, dtype=np.float64), np.asarray(zf, dtype=np.float64)


__all__ = ["_default_yulewalk_filter", "_lfilter_channels", "_zero_lfilter_state"]

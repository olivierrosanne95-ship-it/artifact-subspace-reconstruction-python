from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


@dataclass
class ASRSignal:
    """Minimal Python analogue of the EEGLAB signal struct used by clean_asr."""

    data: Array
    srate: float
    nbchan: Optional[int] = None
    chanlocs: Any = None
    etc: Dict[str, Any] = field(default_factory=dict)
    xmin: float = 0.0
    xmax: Optional[float] = None
    pnts: Optional[int] = None
    event: list = field(default_factory=list)
    urevent: list = field(default_factory=list)
    epoch: list = field(default_factory=list)
    icaact: list = field(default_factory=list)
    reject: list = field(default_factory=list)
    stats: list = field(default_factory=list)
    specdata: list = field(default_factory=list)
    specicaact: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim != 2:
            raise ValueError("signal.data must be a 2D array shaped [channels, samples].")
        if self.nbchan is None:
            self.nbchan = int(self.data.shape[0])
        if self.pnts is None:
            self.pnts = int(self.data.shape[1])
        if self.xmax is None:
            self.xmax = self.xmin + (self.pnts - 1) / float(self.srate)


class ASRNotImplementedError(NotImplementedError):
    pass


__all__ = ["ASRSignal", "ASRNotImplementedError", "Array"]

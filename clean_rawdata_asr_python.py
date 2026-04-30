"""Compatibility wrapper for the modular clean_rawdata ASR translation."""

from clean_rawdata_asr import (
    ASRNotImplementedError,
    ASRSignal,
    asr_calibrate,
    asr_process,
    block_geometric_median,
    clean_asr,
    clean_windows,
    fit_eeg_distribution,
    geometric_median,
    hlp_memfree,
    matlab_round,
    moving_average,
)
from clean_rawdata_asr.cli import main

__all__ = [
    "ASRSignal",
    "ASRNotImplementedError",
    "asr_calibrate",
    "asr_process",
    "clean_asr",
    "clean_windows",
    "fit_eeg_distribution",
    "moving_average",
    "block_geometric_median",
    "geometric_median",
    "matlab_round",
    "hlp_memfree",
]


if __name__ == "__main__":
    raise SystemExit(main())

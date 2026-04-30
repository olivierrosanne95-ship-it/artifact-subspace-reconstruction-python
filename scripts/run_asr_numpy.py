from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean_rawdata_asr import ASRSignal, clean_asr


def _load_matrix(path: Path) -> np.ndarray:
    matrix = np.load(path)
    if matrix.ndim != 2:
        raise ValueError(f"{path} must contain a 2D array shaped [channels, samples].")
    return np.asarray(matrix, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the clean_rawdata ASR translation on a NumPy array.")
    parser.add_argument("--input", required=True, type=Path, help="Input .npy file shaped [channels, samples].")
    parser.add_argument("--srate", required=True, type=float, help="Sampling rate in Hz.")
    parser.add_argument("--output", required=True, type=Path, help="Output .npy file for the cleaned data.")
    parser.add_argument("--reference", type=Path, help="Optional clean reference .npy file shaped [channels, samples].")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--windowlen", type=float)
    parser.add_argument("--stepsize", type=int)
    parser.add_argument("--maxdims", type=float, default=0.66)
    parser.add_argument("--ref-max-bad-channels", type=float, default=0.075)
    parser.add_argument("--ref-window-len", type=float, default=1.0)
    parser.add_argument(
        "--ref-tolerances",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(-3.5, 5.5),
        help="Robust z-score tolerances used when auto-selecting calibration data.",
    )
    parser.add_argument(
        "--disable-auto-reference",
        action="store_true",
        help="Use the entire recording for calibration when --reference is not provided.",
    )
    args = parser.parse_args()

    if args.reference is not None and args.disable_auto_reference:
        parser.error("--reference and --disable-auto-reference cannot be used together.")

    data = _load_matrix(args.input)
    signal = ASRSignal(data=data, srate=args.srate)

    if args.reference is not None:
        reference_data = _load_matrix(args.reference)
        reference_arg = ASRSignal(data=reference_data, srate=args.srate)
        ref_tolerances = args.ref_tolerances
        ref_window_len = args.ref_window_len
    elif args.disable_auto_reference:
        reference_arg = "off"
        ref_tolerances = "off"
        ref_window_len = "off"
    else:
        reference_arg = args.ref_max_bad_channels
        ref_tolerances = tuple(args.ref_tolerances)
        ref_window_len = args.ref_window_len

    cleaned = clean_asr(
        signal,
        cutoff=args.cutoff,
        windowlen=args.windowlen,
        stepsize=args.stepsize,
        maxdims=args.maxdims,
        ref_maxbadchannels=reference_arg,
        ref_tolerances=ref_tolerances,
        ref_wndlen=ref_window_len,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, cleaned.data)
    print(f"wrote cleaned data to {args.output}")
    print(f"shape: {cleaned.data.shape}, srate: {cleaned.srate}")


if __name__ == "__main__":
    main()

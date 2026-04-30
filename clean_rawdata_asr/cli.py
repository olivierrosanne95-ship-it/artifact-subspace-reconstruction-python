from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .pipeline import asr_calibrate, asr_process, clean_asr, clean_windows
from .types import ASRSignal


@dataclass
class SmokeTestResult:
    clean_window_fraction: float
    full_chunk_delta: float
    full_shape: tuple[int, int]
    clean_asr_shape: tuple[int, int]


def _load_matrix(path: Path) -> np.ndarray:
    matrix = np.load(path)
    if matrix.ndim != 2:
        raise ValueError(f"{path} must contain a 2D array shaped [channels, samples].")
    return np.asarray(matrix, dtype=np.float64)


def _build_synthetic_signal(channels: int, srate: float, seconds: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if channels < 1:
        raise ValueError("channels must be at least 1.")
    if srate <= 0:
        raise ValueError("srate must be positive.")

    samples = int(round(seconds * srate))
    if samples < int(round(8 * srate)):
        raise ValueError("seconds must be large enough to build a clean reference segment.")

    rng = np.random.default_rng(seed)
    time = np.arange(samples, dtype=np.float64) / srate

    background = 0.03 * rng.standard_normal((channels, samples))
    background += 0.01 * np.sin(2 * np.pi * 10.0 * time)[None, :]
    background += 0.005 * np.sin(2 * np.pi * 22.0 * time)[None, :]

    reference = background[:, : int(round(6 * srate))].copy()
    data = background.copy()

    burst_specs = [
        (int(round(7.0 * srate)), int(round(7.4 * srate)), slice(0, max(1, channels // 3)), 1.0),
        (int(round(11.0 * srate)), int(round(11.5 * srate)), slice(max(0, channels // 3), max(1, 2 * channels // 3)), 0.8),
        (int(round(15.0 * srate)), int(round(15.2 * srate)), slice(0, channels), 1.5),
    ]
    for start, stop, channel_slice, amplitude in burst_specs:
        if stop <= samples:
            width = stop - start
            envelope = np.hanning(max(width, 2))
            data[channel_slice, start:stop] += amplitude * envelope[:width]

    return reference, data


def run_smoke_test(channels: int, srate: float, seconds: float, seed: int, chunk_size: int) -> SmokeTestResult:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")

    reference, data = _build_synthetic_signal(channels, srate, seconds, seed)

    _clean_section, mask = clean_windows(ASRSignal(data=data, srate=srate))
    state_full = asr_calibrate(reference, srate)
    cleaned_full, _state_full = asr_process(data, srate, state_full)

    state_chunked = asr_calibrate(reference, srate)
    chunked_pieces = []
    for start in range(0, data.shape[1], chunk_size):
        stop = min(start + chunk_size, data.shape[1])
        cleaned_chunk, state_chunked = asr_process(data[:, start:stop], srate, state_chunked)
        chunked_pieces.append(cleaned_chunk)
    cleaned_chunked = np.concatenate(chunked_pieces, axis=1)

    clean_signal = clean_asr(
        ASRSignal(data=data, srate=srate),
        ref_maxbadchannels=ASRSignal(data=reference, srate=srate),
    )

    if cleaned_full.shape != data.shape:
        raise RuntimeError(f"Single-pass output shape {cleaned_full.shape} does not match input shape {data.shape}.")
    if cleaned_chunked.shape != data.shape:
        raise RuntimeError(f"Chunked output shape {cleaned_chunked.shape} does not match input shape {data.shape}.")
    if clean_signal.data.shape != data.shape:
        raise RuntimeError(f"clean_asr output shape {clean_signal.data.shape} does not match input shape {data.shape}.")
    if not np.isfinite(cleaned_full).all():
        raise RuntimeError("Single-pass output contains non-finite values.")
    if not np.isfinite(cleaned_chunked).all():
        raise RuntimeError("Chunked output contains non-finite values.")
    if not np.isfinite(clean_signal.data).all():
        raise RuntimeError("clean_asr output contains non-finite values.")

    return SmokeTestResult(
        clean_window_fraction=float(mask.mean()),
        full_chunk_delta=float(np.max(np.abs(cleaned_full - cleaned_chunked))),
        full_shape=tuple(cleaned_full.shape),
        clean_asr_shape=tuple(clean_signal.data.shape),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Command-line interface for the clean_rawdata ASR Python translation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    clean_parser = subparsers.add_parser(
        "clean",
        help="Clean a NumPy array stored as [channels, samples].",
    )
    clean_parser.add_argument("--input", required=True, type=Path, help="Input .npy file shaped [channels, samples].")
    clean_parser.add_argument("--srate", required=True, type=float, help="Sampling rate in Hz.")
    clean_parser.add_argument("--output", required=True, type=Path, help="Output .npy file for the cleaned data.")
    clean_parser.add_argument("--reference", type=Path, help="Optional clean reference .npy file shaped [channels, samples].")
    clean_parser.add_argument("--cutoff", type=float, default=5.0)
    clean_parser.add_argument("--windowlen", type=float)
    clean_parser.add_argument("--stepsize", type=int)
    clean_parser.add_argument("--maxdims", type=float, default=0.66)
    clean_parser.add_argument("--ref-max-bad-channels", type=float, default=0.075)
    clean_parser.add_argument("--ref-window-len", type=float, default=1.0)
    clean_parser.add_argument(
        "--ref-tolerances",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(-3.5, 5.5),
        help="Robust z-score tolerances used when auto-selecting calibration data.",
    )
    clean_parser.add_argument(
        "--disable-auto-reference",
        action="store_true",
        help="Use the entire recording for calibration when --reference is not provided.",
    )

    smoke_parser = subparsers.add_parser(
        "smoke-test",
        help="Run a synthetic end-to-end validation of the ASR pipeline.",
    )
    smoke_parser.add_argument("--channels", type=int, default=8)
    smoke_parser.add_argument("--srate", type=float, default=256.0)
    smoke_parser.add_argument("--seconds", type=float, default=20.0)
    smoke_parser.add_argument("--seed", type=int, default=7)
    smoke_parser.add_argument("--chunk-size", type=int, default=256)

    return parser


def _run_clean_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.reference is not None and args.disable_auto_reference:
        parser.error("--reference and --disable-auto-reference cannot be used together.")

    data = _load_matrix(args.input)
    signal = ASRSignal(data=data, srate=args.srate)

    if args.reference is not None:
        reference_data = _load_matrix(args.reference)
        if reference_data.shape[0] != data.shape[0]:
            raise ValueError("reference data must have the same number of channels as input data.")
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
    return 0


def _run_smoke_command(args: argparse.Namespace) -> int:
    result = run_smoke_test(args.channels, args.srate, args.seconds, args.seed, args.chunk_size)
    print(f"clean_windows kept {result.clean_window_fraction:.3f} of samples")
    print(f"single-pass shape: {result.full_shape}")
    print(f"clean_asr shape: {result.clean_asr_shape}")
    print(f"max |single-pass - chunked|: {result.full_chunk_delta:.6e}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "clean":
        return _run_clean_command(args, parser)
    if args.command == "smoke-test":
        return _run_smoke_command(args)

    parser.error(f"Unsupported command: {args.command}")
    return 2


__all__ = ["SmokeTestResult", "build_parser", "main", "run_smoke_test"]

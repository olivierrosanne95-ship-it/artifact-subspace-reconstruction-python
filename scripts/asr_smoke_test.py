from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean_rawdata_asr import ASRSignal, asr_calibrate, asr_process, clean_asr, clean_windows


@dataclass
class SmokeTestResult:
    clean_window_fraction: float
    full_chunk_delta: float
    full_shape: tuple[int, int]
    clean_asr_shape: tuple[int, int]


def _build_synthetic_signal(channels: int, srate: float, seconds: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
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
    reference, data = _build_synthetic_signal(channels, srate, seconds, seed)

    clean_section, mask = clean_windows(ASRSignal(data=data, srate=srate))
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a synthetic smoke test for the clean_rawdata ASR translation.")
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--srate", type=float, default=256.0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args()

    result = run_smoke_test(args.channels, args.srate, args.seconds, args.seed, args.chunk_size)
    print(f"clean_windows kept {result.clean_window_fraction:.3f} of samples")
    print(f"single-pass shape: {result.full_shape}")
    print(f"clean_asr shape: {result.clean_asr_shape}")
    print(f"max |single-pass - chunked|: {result.full_chunk_delta:.6e}")


if __name__ == "__main__":
    main()

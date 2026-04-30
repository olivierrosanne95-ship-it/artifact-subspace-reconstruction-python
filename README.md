# clean_rawdata ASR (Python)

Python port of the standard `clean_rawdata` Artifact Subspace Reconstruction (ASR) path from the original MATLAB implementation for EEG-style signals.

This Python port was generated entirely by ChatGPT 5.5 and should be treated as an experimental translation. It has not yet been validated for numerical parity with the original MATLAB implementation.

The repository now includes a package-level CLI, so it can be used either as a Python module or bundled into a standalone desktop/command-line app.

## What is included

- `clean_windows`
- `asr_calibrate`
- `asr_process`
- `clean_asr`
- helper routines used by the standard ASR path

Current limits:

- CPU-only execution
- the Riemannian ASR branch is not implemented
- numerical parity against MATLAB still needs side-by-side regression data

## Requirements

- Python 3.12 or newer
- `numpy`
- `scipy`

Optional for app builds:

- `pyinstaller`

## Install

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy pyinstaller
```

## Input format

The CLI expects NumPy `.npy` files shaped as:

```text
[channels, samples]
```

Example:

```python
import numpy as np

data = np.random.randn(8, 4096)
np.save("input.npy", data)
```

## CLI usage

Run the package directly:

```bash
python -m clean_rawdata_asr --help
```

### Clean a recording

```bash
python -m clean_rawdata_asr clean \
  --input input.npy \
  --srate 256 \
  --output cleaned.npy
```

With an explicit clean reference segment:

```bash
python -m clean_rawdata_asr clean \
  --input input.npy \
  --reference reference.npy \
  --srate 256 \
  --output cleaned.npy
```

Use the whole recording as calibration data instead of auto-selecting a clean section:

```bash
python -m clean_rawdata_asr clean \
  --input input.npy \
  --srate 256 \
  --output cleaned.npy \
  --disable-auto-reference
```

Useful tuning flags:

- `--cutoff`
- `--windowlen`
- `--stepsize`
- `--maxdims`
- `--ref-max-bad-channels`
- `--ref-window-len`
- `--ref-tolerances LOW HIGH`

### Run the smoke test

```bash
python -m clean_rawdata_asr smoke-test
```

This generates synthetic data, runs `clean_windows`, `asr_calibrate`, `asr_process`, and `clean_asr`, and checks that output shapes and values are sane.

## Build a standalone app

The CLI entrypoint lives at `clean_rawdata_asr/__main__.py`, which makes it straightforward to package with PyInstaller.

Build a one-file executable from the repository root:

```bash
pyinstaller --name clean-rawdata-asr --onefile clean_rawdata_asr/__main__.py
```

Output:

- Linux/macOS: `dist/clean-rawdata-asr`
- Windows: `dist/clean-rawdata-asr.exe`

After the build, run the executable the same way as the Python CLI:

```bash
./dist/clean-rawdata-asr --help
./dist/clean-rawdata-asr clean --input input.npy --srate 256 --output cleaned.npy
```

## Compatibility entrypoint

`clean_rawdata_asr_python.py` still re-exports the library API for existing imports and now also forwards script execution to the same CLI.

## License and upstream attribution

This project is a Python translation of the standard Artifact Subspace Reconstruction (ASR) path from the MATLAB `clean_rawdata` EEGLAB plug-in.

Upstream reference:

- `sccn/clean_rawdata`: https://github.com/sccn/clean_rawdata

The upstream `clean_rawdata` repository is distributed under the GNU General Public License v3.0 at the repository level. The ASR core MATLAB files, including `asr_calibrate.m` and `asr_process.m`, also include a University of California copyright notice for The Regents of the University of California. That notice grants permission to copy, modify, and distribute the software and documentation for educational, research, and non-profit purposes, while commercial use requires permission from the University of California Technology Transfer Office.

Keep the upstream copyright and license notices with any translated or derived implementation files. Review the upstream license files and source-file notices before redistribution or commercial use. This README is not legal advice.

## Disclaimer

This project is provided as-is, without any warranty or guarantee of correctness, safety, fitness for a particular purpose, or compatibility with the original MATLAB implementation. The Python port was generated entirely by ChatGPT 5.5 and may contain translation errors, numerical differences, implementation mistakes, or incomplete behavior.

Use this software at your own risk. The maintainer of this repository is not responsible for any damage, data loss, incorrect scientific results, clinical misuse, operational failure, legal issue, or other consequence arising from the use, modification, distribution, or interpretation of this project.

This software is intended for research and experimentation only. It should not be used for medical, diagnostic, safety-critical, production, or commercial purposes without independent expert review, validation against the original MATLAB implementation, and appropriate legal/license review.

## Repository notes

- `clean_rawdata_asr/`: package implementation
- `scripts/run_asr_numpy.py`: older direct CLI helper
- `scripts/asr_smoke_test.py`: older smoke-test helper

For new usage, prefer `python -m clean_rawdata_asr ...` because it is the app-friendly entrypoint.

# itkInvertTransform

[![Build](https://img.shields.io/github/actions/workflow/status/ningfei/itkInvertTransform/build.yml?branch=main&label=build&style=for-the-badge)](https://github.com/ningfei/itkInvertTransform/actions/workflows/build.yml)
[![Release](https://img.shields.io/github/v/release/ningfei/itkInvertTransform?style=for-the-badge)](https://github.com/ningfei/itkInvertTransform/releases)
[![License](https://img.shields.io/github/license/ningfei/itkInvertTransform?style=for-the-badge)](LICENSE)

Lightweight, standalone C++ CLI tool built on minimal static ITK to invert 3D ITK transforms (`.nii`, `.nii.gz`, `.h5`, `.tfm`, `.mat`) onto an arbitrary reference volume grid.

Designed as a drop-in, dependency-free replacement for Slicer's `Inverse()` + `ConvertToGridTransform()` workflow (e.g., `ea_slicer_invert_transform` in Lead-DBS).

## Usage

```bash
itkInvertTransform \
  -i <input_transform> \
  -r <reference_volume> \
  -o <output_transform> \
  [--float | --double] \
  [--tolerance 1e-3] \
  [--max-iter 500] \
  [--threads 0] \
  [-v]
```

- **Supported inputs**: `.nii`, `.nii.gz` (ITK displacement field), `.h5` (single or `CompositeTransform`), `.tfm`, `.mat`.
- **Supported outputs**: `.nii`, `.nii.gz` (ITK displacement field, `float32` by default) and `.h5` (`DisplacementFieldTransform`).

## Build

### Option 1: SuperBuild (default, downloads & builds minimal static ITK automatically)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build/itkInvertTransform-build --output-on-failure
```

### Option 2: Reuse an existing ITK build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DITK_INVERT_SUPERBUILD=OFF \
  -DITK_DIR=/path/to/ITK-install/lib/cmake/ITK-5.4
cmake --build build
ctest --test-dir build --output-on-failure
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

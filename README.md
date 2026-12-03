# itkInvertTransform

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

- **Supported inputs**: `.nii`, `.nii.gz` (5D ITK displacement field), `.h5` (single or `CompositeTransform`), `.tfm`, `.mat`.
- **Supported outputs**: `.nii`, `.nii.gz` (5D ITK displacement field, `float32` by default) and `.h5` (`DisplacementFieldTransform`).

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

MIT

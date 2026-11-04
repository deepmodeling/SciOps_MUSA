# SciOps_MUSA

SciOps_MUSA is a small scientific-computing operator library with a stable C API and a C++ API. It provides:

- CPU reference implementations of matrix multiplication and AXPY.
- Optional native MUSA operators implemented with the MATE source tree: FP16/BF16 GEMM and FP32 AXPY.
- CMake build, test, and installation support.
- C++ and Python examples for checking the library.

## Requirements

### CPU build

- CMake 3.18 or newer
- A C++17 compiler

### MUSA build

In addition to the CPU requirements:

- Moore Threads MUSA SDK, including `mcc`, MUSA runtime, and muDNN
- Initialized MATE submodules, including `mutlass`
- A supported MUSA device for running the device tests

## Get the source

Clone the repository and initialize the MATE submodule and its nested submodules:

```bash
git clone https://github.com/deepmodeling/SciOps_MUSA.git
cd SciOps_MUSA
git submodule update --init --recursive
git -C 3rdparty/mate submodule update --init --recursive
```

If `mutlass` is stored elsewhere, pass its location with `-DSCIOPS_MUTLASS_ROOT=/path/to/mutlass` during configuration.

## Build the CPU version

Configure and build in a separate directory:

```bash
cmake -S . -B build
cmake --build build -j
```

This produces `build/libsciops.so` and the C++ sample `build/sciops_gemm_sample`.

## Test and run the CPU version

Run the unit test through CTest:

```bash
ctest --test-dir build --output-on-failure
```

Run the C++ sample:

```bash
./build/sciops_gemm_sample
```

The sample multiplies two 2x2 matrices and prints the resulting rows.

## Build the MUSA version

Set `SCIOPS_TVM_FFI_ROOT` to the `tvm_ffi` package directory. By default, CMake looks for `mutlass` under `3rdparty/mate/3rdparty/mutlass`:

```bash
cmake -S . -B build_musa \
  -DSCIOPS_ENABLE_MUSA=ON \
  -DSCIOPS_TVM_FFI_ROOT=/path/to/tvm_ffi
cmake --build build_musa -j
```

For a non-default `mutlass` location:

```bash
cmake -S . -B build_musa \
  -DSCIOPS_ENABLE_MUSA=ON \
  -DSCIOPS_MUTLASS_ROOT=/path/to/mutlass \
  -DSCIOPS_TVM_FFI_ROOT=/path/to/tvm_ffi
cmake --build build_musa -j
```

Run the native MUSA test on a machine with an available device:

```bash
ctest --test-dir build_musa --output-on-failure
./build_musa/sciops_musa_ut
```

The test reports the detected MUSA device and checks FP16 GEMM, BF16 GEMM, and FP32 AXPY.

## Install

Install the library and public headers under a chosen prefix:

```bash
cmake --install build --prefix /path/to/prefix
```

Use `build_musa` instead of `build` when installing the MUSA-enabled library:

```bash
cmake --install build_musa --prefix /path/to/prefix
```

The installation places the shared library under `lib/` and headers under `include/`.

## Python MUSA example

The Python example uses TorchMUSA only to allocate device tensors and calls the same C functions exported by `libsciops.so`. It requires a working PyTorch and TorchMUSA installation, plus a MUSA build of SciOps_MUSA.

```bash
python samples/mate_gemm.py
```

By default, the script loads `build_musa/libsciops.so`. To use another library path:

```bash
SCIOPS_LIBRARY=/path/to/libsciops.so python samples/mate_gemm.py
```

## C++ API

The C++ interface is declared in [`include/sciops/operators.hpp`](include/sciops/operators.hpp). It provides:

- `sciops::Matrix`, a row-major matrix container.
- `sciops::gemm`, which multiplies two compatible host matrices.
- `sciops::axpy`, which computes `alpha * x + y` for host `double` vectors.
- `sciops::version`, which returns the library version string.

Link a C++ application against the installed or build-tree library and add the public include directory. For example:

```bash
c++ -std=c++17 -Iinclude your_app.cpp \
  -Lbuild -Wl,-rpath,$PWD/build -lsciops -o your_app
```

The repository sample in [`samples/gemm.cpp`](samples/gemm.cpp) exercises the C++ matrix API:

```bash
./build/sciops_gemm_sample
```

## C API

The public C header is [`include/sciops/sciops_c.h`](include/sciops/sciops_c.h). It contains:

- Host matrix handles and host `sciops_gemm`.
- Host FP64 `sciops_axpy`.
- Device-pointer `sciops_gemm_musa`, which computes `out[M,N] = A[M,K] @ B[N,K].T` for FP16 or BF16 data.
- Device-pointer `sciops_axpy_musa`, which computes `out[i] = alpha * x[i] + y[i]` for FP32 data.

For the MUSA functions, return code `0` means success, `-1` means invalid arguments, `-2` means a device execution error, and `-3` means the library was built without MUSA support.

## Project layout

```text
include/sciops/       Public C and C++ headers
src/                  CPU and optional MUSA implementations
tests/                CPU and MUSA tests
samples/              C++ and Python examples
3rdparty/mate/        MATE Git submodule
```

## License

SciOps_MUSA is licensed under the [MIT License](LICENSE).
Third-party dependencies retain their respective licenses and copyright notices.

# sciops-musa

本仓库提供 C ABI 的 GEMM 和 AXPY。`src/` 中的 GPU 算子不依赖 Torch：GEMM 调用 `3rdparty/mate` 的 C++ GEMM 辅助代码，AXPY 使用原生 MUSA kernel。MATE 源码保持原样。

## 构建

CPU 参考实现可直接构建：

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

构建 GPU 算子需要 MUSA SDK、MATE 的 `mutlass` 子模块和 `tvm_ffi` 的 C++ 头文件及动态库：

```bash
git submodule update --init --recursive
git -C 3rdparty/mate submodule update --init --recursive
cmake -S . -B build_musa -DSCIOPS_ENABLE_MUSA=ON \
  -DSCIOPS_TVM_FFI_ROOT=/path/to/tvm_ffi
cmake --build build_musa -j
ctest --test-dir build_musa --output-on-failure
./build_musa/sciops_musa_ut
```

若 `mutlass` 源码位于其他路径，可设置 `-DSCIOPS_MUTLASS_ROOT=/path/to/mutlass`。GPU 构建的 `libsciops.so` 使用 MATE 源码中的 GEMM 逻辑，并动态依赖 MUSA runtime、muDNN 和 `tvm_ffi`；没有独立的 `libmate.so` 可以链接。

## C 接口

公共头文件为 `include/sciops/sciops_c.h`。GPU 接口接收设备指针：`sciops_gemm_musa` 计算连续的 FP16/BF16 `A[M,K] @ B[N,K].T`，`sciops_axpy_musa` 计算 FP32 `out = alpha * x + y`。返回值 `0` 表示成功，`-1` 表示参数错误，`-2` 表示设备执行错误；关闭 GPU 构建时返回 `-3`。

`sciops_musa_ut` 完全使用原生 MUSA API，打印设备信息并验证两个算子。`samples/mate_gemm.py` 只在 demo 中使用 TorchMUSA 分配测试张量，也调用同一个 `libsciops.so` C 接口：

```bash
python samples/mate_gemm.py
```

可通过 `SCIOPS_LIBRARY=/path/to/libsciops.so` 指定动态库路径。安装命令：`cmake --install build_musa --prefix <prefix>`。

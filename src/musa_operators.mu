#include "gemm_mudnn_utils.hpp"

#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "sciops/sciops_c.h"

namespace {

__global__ void axpy_kernel(float alpha, const float* x, const float* y, float* out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = alpha * x[i] + y[i];
}

}  // namespace

extern "C" int sciops_gemm_musa(const void* a, const void* b, void* out,
                                size_t m, size_t n, size_t k, sciops_dtype_t dtype) {
  if (!a || !b || !out || !m || !n || !k ||
      (dtype != SCIOPS_FLOAT16 && dtype != SCIOPS_BFLOAT16) ||
      m > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      n > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      k > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      m > static_cast<size_t>(std::numeric_limits<int64_t>::max()) / k ||
      n > static_cast<size_t>(std::numeric_limits<int64_t>::max()) / k ||
      m > static_cast<size_t>(std::numeric_limits<int64_t>::max()) / n) return -1;

  try {
    int device = 0;
    if (musaGetDevice(&device) != musaSuccess) return -2;
    const DLDataType dl_dtype = dtype == SCIOPS_FLOAT16 ? dl_float16 : dl_bfloat16;
    auto a_tensor = make_mudnn_tensor(const_cast<void*>(a), dl_dtype,
                                      {1, static_cast<int64_t>(m), static_cast<int64_t>(k)},
                                      {static_cast<int64_t>(m * k), static_cast<int64_t>(k), 1});
    auto b_tensor = make_mudnn_tensor(const_cast<void*>(b), dl_dtype,
                                      {1, static_cast<int64_t>(n), static_cast<int64_t>(k)},
                                      {static_cast<int64_t>(n * k), static_cast<int64_t>(k), 1});
    auto out_tensor = make_mudnn_tensor(out, dl_dtype,
                                        {1, static_cast<int64_t>(m), static_cast<int64_t>(n)},
                                        {static_cast<int64_t>(m * n), static_cast<int64_t>(n), 1});
    musa::dnn::Handle handle(device);
    mate::gemm::mudnn::init_mudnn_handle(handle, nullptr);
    mate::gemm::mudnn::run_mudnn_lt_matmul(handle, out_tensor, a_tensor, b_tensor,
        musa::dnn::Tensor{}, false, TensorMajor::K, TensorMajor::K,
        musa::dnn::MatMulLtParam{});
    return 0;
  } catch (...) {
    return -2;
  }
}

extern "C" int sciops_axpy_musa(float alpha, const float* x, const float* y,
                                float* out, size_t n) {
  if ((!x || !y || !out) && n) return -1;
  if (!n) return 0;
  constexpr size_t threads = 256;
  const size_t blocks = (n - 1) / threads + 1;
  if (blocks > static_cast<size_t>(std::numeric_limits<unsigned>::max())) return -1;
  axpy_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads)>>>(alpha, x, y, out, n);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

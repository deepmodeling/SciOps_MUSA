#include <musa_runtime.h>

#include <array>
#include <cstdint>
#include <iostream>

#include "sciops/sciops_c.h"

namespace {

struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(size_t bytes) { if (musaMalloc(&ptr, bytes) != musaSuccess) throw 1; }
  ~Buffer() { if (ptr) musaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

bool gemm_case(sciops_dtype_t dtype, const std::array<uint16_t, 4>& a,
               const std::array<uint16_t, 4>& b, const std::array<uint16_t, 4>& expected) {
  Buffer d_a(sizeof(a)), d_b(sizeof(b)), d_out(sizeof(expected));
  if (musaMemcpy(d_a.ptr, a.data(), sizeof(a), musaMemcpyHostToDevice) != musaSuccess ||
      musaMemcpy(d_b.ptr, b.data(), sizeof(b), musaMemcpyHostToDevice) != musaSuccess) return false;
  if (sciops_gemm_musa(d_a.ptr, d_b.ptr, d_out.ptr, 2, 2, 2, dtype) != 0) return false;
  std::array<uint16_t, 4> actual{};
  return musaMemcpy(actual.data(), d_out.ptr, sizeof(actual), musaMemcpyDeviceToHost) == musaSuccess &&
         actual == expected;
}

bool axpy_case() {
  const std::array<float, 3> x{1, 2, 3}, y{4, 5, 6}, expected{6, 9, 12};
  Buffer d_x(sizeof(x)), d_y(sizeof(y)), d_out(sizeof(expected));
  if (musaMemcpy(d_x.ptr, x.data(), sizeof(x), musaMemcpyHostToDevice) != musaSuccess ||
      musaMemcpy(d_y.ptr, y.data(), sizeof(y), musaMemcpyHostToDevice) != musaSuccess) return false;
  if (sciops_axpy_musa(2.0f, static_cast<float*>(d_x.ptr), static_cast<float*>(d_y.ptr),
                       static_cast<float*>(d_out.ptr), x.size()) != 0) return false;
  std::array<float, 3> actual{};
  return musaMemcpy(actual.data(), d_out.ptr, sizeof(actual), musaMemcpyDeviceToHost) == musaSuccess &&
         actual == expected;
}

}  // namespace

int main() {
  try {
    int device = 0, count = 0;
    musaDeviceProp properties{};
    if (musaGetDeviceCount(&count) != musaSuccess || count == 0 ||
        musaGetDevice(&device) != musaSuccess ||
        musaGetDeviceProperties(&properties, device) != musaSuccess) return 1;
    std::cout << "MUSA devices: " << count << "; selected: " << device
              << "; name: " << properties.name << '\n';
    const bool fp16 = gemm_case(SCIOPS_FLOAT16,
        {0x3c00, 0x4000, 0x4200, 0x4400}, {0x4500, 0x4600, 0x4700, 0x4800},
        {0x4c40, 0x4dc0, 0x50e0, 0x52a0});
    const bool bf16 = gemm_case(SCIOPS_BFLOAT16,
        {0x3f80, 0x4000, 0x4040, 0x4080}, {0x40a0, 0x40c0, 0x40e0, 0x4100},
        {0x4188, 0x41b8, 0x421c, 0x4254});
    const bool axpy = axpy_case();
    std::cout << "GEMM FP16: " << (fp16 ? "PASS" : "FAIL") << '\n'
              << "GEMM BF16: " << (bf16 ? "PASS" : "FAIL") << '\n'
              << "AXPY FP32: " << (axpy ? "PASS" : "FAIL") << '\n';
    return fp16 && bf16 && axpy ? 0 : 1;
  } catch (...) {
    return 1;
  }
}

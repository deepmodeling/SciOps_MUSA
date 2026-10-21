#pragma once
#include <cstddef>
#include <vector>
namespace sciops {

/// Return the linked sciops-musa library version (for example, "0.1.0").
const char* version() noexcept;
struct Matrix { std::size_t rows{}, cols{}; std::vector<double> values; Matrix(std::size_t r, std::size_t c, double value = 0.0); double& operator()(std::size_t row, std::size_t col); double operator()(std::size_t row, std::size_t col) const; };
Matrix gemm(const Matrix& a, const Matrix& b);
std::vector<double> axpy(double alpha, const std::vector<double>& x, const std::vector<double>& y);
}  // namespace sciops

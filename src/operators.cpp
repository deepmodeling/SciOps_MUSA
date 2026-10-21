#include "sciops/operators.hpp"
#include <stdexcept>
#include "sciops/sciops_c.h"
namespace sciops {
const char* version() noexcept { return SCIOPS_VERSION_STRING; }
Matrix::Matrix(std::size_t r, std::size_t c, double value) : rows(r), cols(c), values(r*c, value) {}
double& Matrix::operator()(std::size_t row, std::size_t col) { return values.at(row*cols+col); }
double Matrix::operator()(std::size_t row, std::size_t col) const { return values.at(row*cols+col); }
Matrix gemm(const Matrix& a, const Matrix& b) { if (a.cols != b.rows) throw std::invalid_argument("gemm: incompatible matrix dimensions"); Matrix result(a.rows,b.cols); for (std::size_t i=0;i<a.rows;++i) for (std::size_t k=0;k<a.cols;++k) for (std::size_t j=0;j<b.cols;++j) result(i,j)+=a(i,k)*b(k,j); return result; }
std::vector<double> axpy(double alpha, const std::vector<double>& x, const std::vector<double>& y) { if (x.size()!=y.size()) throw std::invalid_argument("axpy: vectors must have equal length"); std::vector<double> r(x.size()); for (std::size_t i=0;i<x.size();++i) r[i]=alpha*x[i]+y[i]; return r; }
} // namespace sciops

struct sciops_matrix { sciops::Matrix value; sciops_matrix(size_t r, size_t c) : value(r, c) {} };
extern "C" const char* sciops_version(void) { return SCIOPS_VERSION_STRING; }
extern "C" sciops_matrix_t* sciops_matrix_create(size_t r, size_t c) { try { return new sciops_matrix(r, c); } catch (...) { return nullptr; } }
extern "C" void sciops_matrix_destroy(sciops_matrix_t* m) { delete m; }
extern "C" int sciops_matrix_set(sciops_matrix_t* m, size_t r, size_t c, double v) { if (!m || r >= m->value.rows || c >= m->value.cols) return -1; m->value(r,c)=v; return 0; }
extern "C" int sciops_matrix_get(const sciops_matrix_t* m, size_t r, size_t c, double* v) { if (!m || !v || r >= m->value.rows || c >= m->value.cols) return -1; *v=m->value(r,c); return 0; }
extern "C" sciops_matrix_t* sciops_gemm(const sciops_matrix_t* a, const sciops_matrix_t* b) { if (!a || !b || a->value.cols != b->value.rows) return nullptr; try { auto* out=new sciops_matrix(a->value.rows,b->value.cols); out->value=sciops::gemm(a->value,b->value); return out; } catch (...) { return nullptr; } }
extern "C" int sciops_axpy(double alpha, const double* x, const double* y, double* out, size_t n) { if ((!x || !y || !out) && n) return -1; for (size_t i=0;i<n;++i) out[i]=alpha*x[i]+y[i]; return 0; }

#ifndef SCIOPS_ENABLE_MUSA
extern "C" int sciops_gemm_musa(const void*, const void*, void*, size_t, size_t, size_t, sciops_dtype_t) { return -3; }
extern "C" int sciops_axpy_musa(float, const float*, const float*, float*, size_t) { return -3; }
#endif

#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct sciops_matrix sciops_matrix_t;
const char* sciops_version(void);
sciops_matrix_t* sciops_matrix_create(size_t rows, size_t cols);
void sciops_matrix_destroy(sciops_matrix_t* matrix);
int sciops_matrix_set(sciops_matrix_t* matrix, size_t row, size_t col, double value);
int sciops_matrix_get(const sciops_matrix_t* matrix, size_t row, size_t col, double* value);
sciops_matrix_t* sciops_gemm(const sciops_matrix_t* a, const sciops_matrix_t* b);
int sciops_axpy(double alpha, const double* x, const double* y, double* out, size_t size);

/* Device pointers; A[M,K] @ B[N,K].T -> out[M,N]. Returns 0 on success. */
typedef enum sciops_dtype { SCIOPS_FLOAT16 = 0, SCIOPS_BFLOAT16 = 1 } sciops_dtype_t;
int sciops_gemm_musa(const void* a, const void* b, void* out,
                     size_t m, size_t n, size_t k, sciops_dtype_t dtype);
/* Device pointers; out[i] = alpha * x[i] + y[i]. Returns 0 on success. */
int sciops_axpy_musa(float alpha, const float* x, const float* y, float* out, size_t size);
#ifdef __cplusplus
}
#endif

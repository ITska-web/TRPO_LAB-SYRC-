#ifndef SYRC_H
#define SYRC_H

#include <stddef.h>
#include <cblas.h>

#ifdef __cplusplus
extern "C"
{
#endif

    void cblas_ssyrc(enum CBLAS_ORDER Order, enum CBLAS_UPLO Uplo,
                     enum CBLAS_TRANSPOSE Trans, int N, int K,
                     float alpha, const float *A, int lda,
                     float beta, float *C, int ldc);

    void cblas_dsyrc(enum CBLAS_ORDER Order, enum CBLAS_UPLO Uplo,
                     enum CBLAS_TRANSPOSE Trans, int N, int K,
                     double alpha, const double *A, int lda,
                     double beta, double *C, int ldc);

#ifdef __cplusplus
}
#endif

#endif
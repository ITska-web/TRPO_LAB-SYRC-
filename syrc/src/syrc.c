#include "../include/syrc.h"
#include <string.h>
#include <stddef.h>

/* Индексация в зависимости от порядка хранения */
#define IDX_C(ld, i, j) ((order == CblasRowMajor) ? (i) * (ld) + (j) : (i) + (j) * (ld))
#define IDX_A(ld, i, j) ((order == CblasRowMajor) ? (i) * (ld) + (j) : (i) + (j) * (ld))

/* ==================== Реализация для float ==================== */
void cblas_ssyrc(enum CBLAS_ORDER Order, enum CBLAS_UPLO Uplo,
                 enum CBLAS_TRANSPOSE Trans, int N, int K,
                 float alpha, const float *A, int lda,
                 float beta, float *C, int ldc)
{

    if (N <= 0 || K <= 0)
        return;

    int i, j, k;
    enum CBLAS_ORDER order = Order;

    // Создаем временную матрицу для результата умножения
    float *temp = malloc(N * N * sizeof(float));
    if (!temp)
        return;

    // Вычисляем A * A^T или A^T * A
    if (Trans == CblasNoTrans)
    {
        // A размером N×K
        for (i = 0; i < N; i++)
        {
            for (j = 0; j < N; j++)
            {
                float sum = 0.0f;
                for (k = 0; k < K; k++)
                {
                    int idx_a_ik = IDX_A(lda, i, k);
                    int idx_a_jk = IDX_A(lda, j, k);
                    sum += A[idx_a_ik] * A[idx_a_jk];
                }
                temp[i * N + j] = sum;
            }
        }
    }
    else
    {
        // A размером K×N
        for (i = 0; i < N; i++)
        {
            for (j = 0; j < N; j++)
            {
                float sum = 0.0f;
                for (k = 0; k < K; k++)
                {
                    int idx_a_ki = IDX_A(lda, k, i);
                    int idx_a_kj = IDX_A(lda, k, j);
                    sum += A[idx_a_ki] * A[idx_a_kj];
                }
                temp[i * N + j] = sum;
            }
        }
    }

    // Обновляем C с учетом beta
    for (j = 0; j < N; j++)
    {
        for (i = 0; i < N; i++)
        {
            int idx_c = IDX_C(ldc, i, j);
            if (beta == 0.0f)
            {
                C[idx_c] = alpha * temp[i * N + j];
            }
            else
            {
                C[idx_c] = beta * C[idx_c] + alpha * temp[i * N + j];
            }
        }
    }

    free(temp);
}

/* ==================== Реализация для double ==================== */
void cblas_dsyrc(enum CBLAS_ORDER Order, enum CBLAS_UPLO Uplo,
                 enum CBLAS_TRANSPOSE Trans, int N, int K,
                 double alpha, const double *A, int lda,
                 double beta, double *C, int ldc)
{

    if (N <= 0 || K <= 0)
        return;

    int i, j, k;
    enum CBLAS_ORDER order = Order;

    double *temp = malloc(N * N * sizeof(double));
    if (!temp)
        return;

    if (Trans == CblasNoTrans)
    {
        for (i = 0; i < N; i++)
        {
            for (j = 0; j < N; j++)
            {
                double sum = 0.0;
                for (k = 0; k < K; k++)
                {
                    int idx_a_ik = IDX_A(lda, i, k);
                    int idx_a_jk = IDX_A(lda, j, k);
                    sum += A[idx_a_ik] * A[idx_a_jk];
                }
                temp[i * N + j] = sum;
            }
        }
    }
    else
    {
        for (i = 0; i < N; i++)
        {
            for (j = 0; j < N; j++)
            {
                double sum = 0.0;
                for (k = 0; k < K; k++)
                {
                    int idx_a_ki = IDX_A(lda, k, i);
                    int idx_a_kj = IDX_A(lda, k, j);
                    sum += A[idx_a_ki] * A[idx_a_kj];
                }
                temp[i * N + j] = sum;
            }
        }
    }

    for (j = 0; j < N; j++)
    {
        for (i = 0; i < N; i++)
        {
            int idx_c = IDX_C(ldc, i, j);
            if (beta == 0.0)
            {
                C[idx_c] = alpha * temp[i * N + j];
            }
            else
            {
                C[idx_c] = beta * C[idx_c] + alpha * temp[i * N + j];
            }
        }
    }

    free(temp);
}
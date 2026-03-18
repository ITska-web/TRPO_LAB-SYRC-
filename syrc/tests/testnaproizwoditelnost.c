#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include "../include/syrc.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define NUM_RUNS 10
#define WARMUP_RUNS 2
#define N_SIZE 1000
#define K_SIZE 500

volatile double g_sum = 0.0;
int threads[] = {1, 2, 3};
int num_thread_configs = 3;

double get_wall_time()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1000000.0;
}

void init_matrix(double *A, int rows, int cols, int lda)
{
    for (int j = 0; j < cols; j++)
        for (int i = 0; i < rows; i++)
            A[i + j * lda] = (double)((i + j) % 100 + 1) / 100.0;
}

void use_results(double *C, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n * n; i += 100)
        sum += C[i];
    g_sum += sum;
}

double run_test_my_syrc(int N, int K, int num_threads)
{
    double *A = (double *)malloc(N * K * sizeof(double));
    double *C = (double *)malloc(N * N * sizeof(double));
    double alpha = 1.0, beta = 0.0, start, end;

    if (!A || !C)
    {
        free(A);
        free(C);
        return -1;
    }

    init_matrix(A, N, K, K);
    init_matrix(C, N, N, N);

#ifdef _OPENMP
    omp_set_num_threads(num_threads);
#endif

    for (int warm = 0; warm < WARMUP_RUNS; warm++)
    {
        cblas_dsyrc(CblasColMajor, CblasUpper, CblasNoTrans, N, K,
                    alpha, A, K, beta, C, N);
        use_results(C, N);
    }

    start = get_wall_time();
    cblas_dsyrc(CblasColMajor, CblasUpper, CblasNoTrans, N, K,
                alpha, A, K, beta, C, N);
    end = get_wall_time();

    use_results(C, N);
    free(A);
    free(C);
    return end - start;
}

double run_test_openblas_syrk(int N, int K, int num_threads)
{
    double *A = (double *)malloc(N * K * sizeof(double));
    double *C = (double *)malloc(N * N * sizeof(double));
    double alpha = 1.0, beta = 0.0, start, end;
    int lda = N;

    if (!A || !C)
    {
        free(A);
        free(C);
        return -1;
    }

    init_matrix(A, N, K, lda);
    init_matrix(C, N, N, N);
    openblas_set_num_threads(num_threads);

    for (int warm = 0; warm < WARMUP_RUNS; warm++)
    {
        cblas_dsyrk(CblasColMajor, CblasUpper, CblasNoTrans, N, K,
                    alpha, A, lda, beta, C, N);
        use_results(C, N);
    }

    start = get_wall_time();
    cblas_dsyrk(CblasColMajor, CblasUpper, CblasNoTrans, N, K,
                alpha, A, lda, beta, C, N);
    end = get_wall_time();

    use_results(C, N);
    free(A);
    free(C);
    return end - start;
}

double geometric_mean(double *values, int n)
{
    double log_sum = 0.0;
    int valid = 0;
    for (int i = 0; i < n; i++)
        if (values[i] > 0)
        {
            log_sum += log(values[i]);
            valid++;
        }
    return valid ? exp(log_sum / valid) : 0.0;
}

int main()
{
    double my_avg[3] = {0}, obl_avg[3] = {0}, geo_means[3] = {0};
    double all_ratios[30];
    int ratio_count = 0;

    // Только размер массивов
    printf("N = %d, K = %d\n\n", N_SIZE, K_SIZE);

    for (int t = 0; t < num_thread_configs; t++)
    {
        int num_threads = threads[t];
        double my_times[NUM_RUNS], obl_times[NUM_RUNS], ratios[NUM_RUNS];

        for (int run = 0; run < NUM_RUNS; run++)
        {
            my_times[run] = run_test_my_syrc(N_SIZE, K_SIZE, num_threads);
            obl_times[run] = run_test_openblas_syrk(N_SIZE, K_SIZE, num_threads);

            if (my_times[run] > 0 && obl_times[run] > 0)
            {
                ratios[run] = (obl_times[run] / my_times[run]) * 100.0;
                all_ratios[ratio_count++] = ratios[run];
            }
        }

        double sum_my = 0, sum_obl = 0;
        for (int r = 0; r < NUM_RUNS; r++)
        {
            sum_my += my_times[r];
            sum_obl += obl_times[r];
        }
        my_avg[t] = sum_my / NUM_RUNS;
        obl_avg[t] = sum_obl / NUM_RUNS;
        geo_means[t] = geometric_mean(ratios, NUM_RUNS);
    }

    printf("+------------+---------------------+---------------------+---------------------+\n");
    printf("| Threads    | My SYRC (s)         | OpenBLAS SYRK (s)   | Performance Ratio   |\n");
    printf("+------------+---------------------+---------------------+---------------------+\n");

    for (int t = 0; t < num_thread_configs; t++)
    {
        printf("| %2d         | %19.3f | %19.3f | %19.2f%% |\n",
               threads[t], my_avg[t], obl_avg[t], geo_means[t]);
    }

    printf("+------------+---------------------+---------------------+---------------------+\n");

    double overall_geo = geometric_mean(all_ratios, ratio_count);
    printf("\nOverall geometric mean: %.2f%%\n", overall_geo);

    return 0;
}
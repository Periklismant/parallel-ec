/*
 * Sequential Event Calculus inference in pure C.
 *
 * Two implementations:
 *   - sequential_ec_scalar:  single FVP per time-point (1 byte per step)
 *   - sequential_ec_matrix:  C*C FVPs per time-point (C*C bytes per step)
 *
 * Compile with auto-vectorization explicitly disabled (see Makefile) so the
 * generated code uses only scalar instructions. This gives a baseline for
 * comparison against JAX implementations that use SIMD and/or GPU parallelism.
 *
 * Boolean values are stored as uint8_t {0, 1}.
 * Time is the leading (slowest-varying) axis throughout.
 *
 * Build:   make
 * Run:     ./bench
 */

#define _POSIX_C_SOURCE 200809L   /* expose clock_gettime under -std=c11 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/* ==========================================================================
 * Scalar case
 *
 * h[t] = iota[t-1] OR (h[t-1] AND NOT tau[t-1])
 *
 * iota, tau: arrays of length N
 * h: output array of length N
 * h0, iota0, tau0: scalar boundary values for t = 1
 * ========================================================================== */
static void sequential_ec_scalar(const uint8_t *iota,
                                 const uint8_t *tau,
                                 uint8_t *h,
                                 size_t N,
                                 uint8_t h0,
                                 uint8_t iota0,
                                 uint8_t tau0)
{
    /* t = 1 (Python index 0): uses boundary values */
    uint8_t i_prev  = iota0;
    uint8_t nt_prev = (uint8_t)(1u - tau0);   /* nu_tau[0] */
    uint8_t h_prev  = h0;

    h[0] = (uint8_t)(i_prev | (h_prev & nt_prev));

    /* t >= 2: uses previous time-point's values */
    for (size_t t = 1; t < N; t++) {
        i_prev  = iota[t - 1];
        nt_prev = (uint8_t)(1u - tau[t - 1]);
        h_prev  = h[t - 1];
        h[t]    = (uint8_t)(i_prev | (h_prev & nt_prev));
    }
}

/* ==========================================================================
 * Matrix case
 *
 * Each time-point holds a C*C Boolean array. Operations are elementwise.
 * Memory layout: time-major. iota[t * C*C + i*C + j] is iota at time t, cell (i,j).
 * ========================================================================== */
static void sequential_ec_matrix(const uint8_t *iota,
                                 const uint8_t *tau,
                                 uint8_t *h,
                                 size_t N,
                                 size_t C,
                                 const uint8_t *h0,
                                 const uint8_t *iota0,
                                 const uint8_t *tau0)
{
    const size_t step = C * C;

    /* t = 1: uses boundary values */
    for (size_t k = 0; k < step; k++) {
        uint8_t i_prev  = iota0[k];
        uint8_t nt_prev = (uint8_t)(1u - tau0[k]);
        uint8_t h_prev  = h0[k];
        h[k] = (uint8_t)(i_prev | (h_prev & nt_prev));
    }

    /* t >= 2 */
    for (size_t t = 1; t < N; t++) {
        const uint8_t *iota_prev = &iota[(t - 1) * step];
        const uint8_t *tau_prev  = &tau [(t - 1) * step];
        const uint8_t *h_prev    = &h   [(t - 1) * step];
        uint8_t       *h_curr    = &h   [t       * step];

        for (size_t k = 0; k < step; k++) {
            uint8_t i_prev  = iota_prev[k];
            uint8_t nt_prev = (uint8_t)(1u - tau_prev[k]);
            uint8_t hp      = h_prev[k];
            h_curr[k] = (uint8_t)(i_prev | (hp & nt_prev));
        }
    }
}

/* ==========================================================================
 * RNG: simple linear-congruential, deterministic per seed.
 * Not high-quality but enough for benchmarking with sparse Boolean data.
 * ========================================================================== */
static uint64_t rng_state;

static void rng_seed(uint64_t s) { rng_state = s ? s : 1; }

static uint32_t rng_next(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

/* Returns 1 with probability ~p_x100/100, else 0. */
static uint8_t rng_bernoulli(int p_x100) {
    return (uint8_t)((rng_next() % 100) < (uint32_t)p_x100);
}

static void fill_random(uint8_t *arr, size_t n, int p_x100) {
    for (size_t i = 0; i < n; i++) arr[i] = rng_bernoulli(p_x100);
}

/* ==========================================================================
 * Timing
 * ========================================================================== */
static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Comparator for sorting doubles ascending. */
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median(double *xs, int n) {
    qsort(xs, n, sizeof(double), cmp_double);
    return xs[n / 2];
}

/* ==========================================================================
 * Correctness check: Table 1 of the manuscript.
 * iota = [1,0,0,1,0,1,0,0], tau = [0,0,1,0,0,0,1,0]
 * expected h = [0,1,1,0,1,1,1,0]
 * ========================================================================== */
static int correctness_check(void) {
    uint8_t iota[8]   = {1,0,0,1,0,1,0,0};
    uint8_t tau[8]    = {0,0,1,0,0,0,1,0};
    uint8_t expected[8] = {0,1,1,0,1,1,1,0};
    uint8_t h[8];

    sequential_ec_scalar(iota, tau, h, 8, 0, 0, 0);

    for (size_t i = 0; i < 8; i++) {
        if (h[i] != expected[i]) {
            printf("FAIL at position %zu: got %u, expected %u\n",
                   i, h[i], expected[i]);
            return 0;
        }
    }
    return 1;
}

/* ==========================================================================
 * Benchmark a function with warmup + median over repeats.
 * ========================================================================== */
typedef void (*scalar_fn)(const uint8_t *, const uint8_t *, uint8_t *,
                          size_t, uint8_t, uint8_t, uint8_t);

typedef void (*matrix_fn)(const uint8_t *, const uint8_t *, uint8_t *,
                          size_t, size_t,
                          const uint8_t *, const uint8_t *, const uint8_t *);

static double bench_scalar(scalar_fn fn,
                           const uint8_t *iota, const uint8_t *tau,
                           uint8_t *h, size_t N,
                           int n_warmup, int n_repeat)
{
    /* Warm-up */
    for (int i = 0; i < n_warmup; i++) fn(iota, tau, h, N, 0, 0, 0);

    double *timings = (double *)malloc(sizeof(double) * (size_t)n_repeat);
    for (int i = 0; i < n_repeat; i++) {
        double t0 = now_seconds();
        fn(iota, tau, h, N, 0, 0, 0);
        timings[i] = now_seconds() - t0;
    }
    double m = median(timings, n_repeat);
    free(timings);
    return m;
}

static double bench_matrix(matrix_fn fn,
                           const uint8_t *iota, const uint8_t *tau,
                           uint8_t *h, size_t N, size_t C,
                           const uint8_t *zeros,
                           int n_warmup, int n_repeat)
{
    for (int i = 0; i < n_warmup; i++)
        fn(iota, tau, h, N, C, zeros, zeros, zeros);

    double *timings = (double *)malloc(sizeof(double) * (size_t)n_repeat);
    for (int i = 0; i < n_repeat; i++) {
        double t0 = now_seconds();
        fn(iota, tau, h, N, C, zeros, zeros, zeros);
        timings[i] = now_seconds() - t0;
    }
    double m = median(timings, n_repeat);
    free(timings);
    return m;
}

/* ==========================================================================
 * Main: correctness + benchmark sweep.
 * ========================================================================== */
int main(void) {
    printf("=== Correctness (scalar, Table 1) ===\n");
    if (correctness_check()) {
        printf("  PASS\n\n");
    } else {
        printf("  FAIL\n\n");
        return 1;
    }

    /* Scalar benchmark over a range of N */
    printf("=== Scalar benchmark (C = 1, single FVP) ===\n");
    printf("  %7s  %12s  %15s\n", "log2_N", "N", "time (ms)");
    printf("  %7s  %12s  %15s\n", "-------", "------------", "---------------");

    int scalar_log2_N[] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
    for (size_t k = 0; k < sizeof(scalar_log2_N) / sizeof(int); k++) {
        int log2_N = scalar_log2_N[k];
        size_t N = (size_t)1 << log2_N;

        uint8_t *iota = (uint8_t *)malloc(N);
        uint8_t *tau  = (uint8_t *)malloc(N);
        uint8_t *h    = (uint8_t *)malloc(N);

        rng_seed(42);
        fill_random(iota, N, 10);
        fill_random(tau,  N, 10);

        double t = bench_scalar(sequential_ec_scalar, iota, tau, h, N, 3, 11);

        printf("  %7d  %12zu  %15.4f\n", log2_N, N, t * 1e3);

        free(iota); free(tau); free(h);
    }
    printf("\n");

    /* Matrix benchmark over a range of (C, N) */
    printf("=== Matrix benchmark ===\n");
    printf("  %7s  %7s  %12s  %15s\n", "log2_C", "log2_N", "N", "time (ms)");
    printf("  %7s  %7s  %12s  %15s\n", "-------", "-------", "------------", "---------------");

    struct { int log2_C; int log2_N_min; int log2_N_max; } configs[] = {
        { 1, 0, 28 },   /* C = 2 */
        { 2, 0, 26 },   /* C = 4 */
        { 3, 0, 24 },   /* C = 8 */
        { 4, 0, 22 },   /* C = 16 */
        { 5, 0, 20 },   /* C = 32 */
        { 6, 0, 18 },   /* C = 64 */
        { 7, 0, 16 },   /* C = 128 */
        { 8, 0, 14 },   /* C = 256 */
        { 9, 0, 12 },   /* C = 512 */
        { 10, 0, 10 },   /* C = 1024 */
        { 11, 0, 8 },   /* C = 2048 */
        { 12, 0, 6 },   /* C = 4096 */
        { 13, 0, 4 },   /* C = 8192 */
        { 14, 0, 2 },   /* C = 16384 */
    };

    for (size_t c = 0; c < sizeof(configs) / sizeof(configs[0]); c++) {
        int log2_C = configs[c].log2_C;
        size_t C = (size_t)1 << log2_C;
        size_t step = C * C;

        uint8_t *zeros = (uint8_t *)calloc(step, 1);

        for (int log2_N = configs[c].log2_N_min;
             log2_N <= configs[c].log2_N_max;
             log2_N += 2) {
            size_t N = (size_t)1 << log2_N;
            size_t total = N * step;

            uint8_t *iota = (uint8_t *)malloc(total);
            uint8_t *tau  = (uint8_t *)malloc(total);
            uint8_t *h    = (uint8_t *)malloc(total);
            if (!iota || !tau || !h) {
                printf("  alloc failed at log2_N=%d, log2_C=%d (skipping)\n",
                       log2_N, log2_C);
                free(iota); free(tau); free(h);
                break;
            }

            rng_seed(42);
            fill_random(iota, total, 10);
            fill_random(tau,  total, 10);

            double t = bench_matrix(sequential_ec_matrix, iota, tau, h,
                                    N, C, zeros, 2, 7);

            printf("  %7d  %7d  %12zu  %15.4f\n",
                   log2_C, log2_N, N, t * 1e3);

            free(iota); free(tau); free(h);
        }
        free(zeros);
        printf("\n");
    }

    return 0;
}


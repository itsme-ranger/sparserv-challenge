/*
 * challenge_v3.c — RV-Sparse LFX Summer 2026 Coding Challenge (RVV Edition)
 *
 * Three implementations of sparse_multiply:
 *
 *   sparse_multiply      — baseline (required by challenge)
 *   sparse_multiply_opt  — 4-wide unrolled scalar + dual accumulators
 *   sparse_multiply_rvv  — RVV SpMV using vluxei32.v indexed gather
 *
 * The RVV implementation directly solves the bottleneck the challenge names:
 * "The gather x[col_indices[k]] is the canonical performance bottleneck —
 *  non-contiguous loads defeat the hardware prefetcher. On RISC-V with the V
 *  extension, vluxei32.v provides a pipelineable hardware gather."
 *
 * Build (native — RVV path compiles out, falls back to scalar):
 *   gcc -Wall -Wextra -O2 -std=c11 -lm -o run_v3 challenge_v3.c && ./run_v3
 *
 * Build (riscv64 with V extension):
 *   riscv64-linux-gnu-gcc -Wall -Wextra -O2 -std=c11 -static -lm \
 *       -march=rv64gcv -o run_v3.rv challenge_v3.c
 *   qemu-riscv64 -cpu rv64,v=true,vlen=256 ./run_v3.rv
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#if defined(__riscv_vector)
#  include <riscv_vector.h>
#endif

/* ── Cycle counter ──────────────────────────────────────────────────────── */
#if defined(__riscv)
static inline unsigned long long rdcycle(void)
{
    unsigned long long c;
    __asm__ volatile("rdcycle %0" : "=r"(c));
    return c;
}
#endif

/* ── sparse_multiply — baseline (required by challenge) ─────────────────── */
void sparse_multiply(
    int            rows,
    int            cols,
    const double  *A,
    const double  *x,
    int           *out_nnz,
    double        *values,
    int           *col_indices,
    int           *row_ptrs,
    double        *y)
{
    int nnz = 0;
    for (int i = 0; i < rows; ++i) {
        const double *row = A + (size_t)i * cols;
        row_ptrs[i] = nnz;
        for (int j = 0; j < cols; ++j) {
            double v = row[j];
            if (v != 0.0) { values[nnz] = v; col_indices[nnz++] = j; }
        }
    }
    row_ptrs[rows] = nnz;
    *out_nnz = nnz;

    for (int i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (int k = row_ptrs[i]; k < row_ptrs[i+1]; ++k)
            sum += values[k] * x[col_indices[k]];
        y[i] = sum;
    }
}

/* ── sparse_multiply_opt — 4-wide scalar unroll + dual accumulators ──────── */
void sparse_multiply_opt(
    int            rows,
    int            cols,
    const double  *A,
    const double  *x,
    int           *out_nnz,
    double        *values,
    int           *col_indices,
    int           *row_ptrs,
    double        *y)
{
    int nnz = 0;
    for (int i = 0; i < rows; ++i) {
        const double *row = A + (size_t)i * cols;
        row_ptrs[i] = nnz;
        int j = 0;
        for (; j + 4 <= cols; j += 4) {
            double v0=row[j], v1=row[j+1], v2=row[j+2], v3=row[j+3];
            if (v0!=0.0){values[nnz]=v0; col_indices[nnz++]=j;  }
            if (v1!=0.0){values[nnz]=v1; col_indices[nnz++]=j+1;}
            if (v2!=0.0){values[nnz]=v2; col_indices[nnz++]=j+2;}
            if (v3!=0.0){values[nnz]=v3; col_indices[nnz++]=j+3;}
        }
        for (; j < cols; ++j) {
            double v = row[j];
            if (v != 0.0) { values[nnz]=v; col_indices[nnz++]=j; }
        }
    }
    row_ptrs[rows] = nnz;
    *out_nnz = nnz;

    for (int i = 0; i < rows; ++i) {
        int           start = row_ptrs[i];
        int           n     = row_ptrs[i+1] - start;
        const double *vp    = values      + start;
        const int    *cp    = col_indices + start;
        double s0 = 0.0, s1 = 0.0;
        int k = 0;
        for (; k + 4 <= n; k += 4, vp += 4, cp += 4) {
            s0 += vp[0]*x[cp[0]] + vp[1]*x[cp[1]];
            s1 += vp[2]*x[cp[2]] + vp[3]*x[cp[3]];
        }
        for (; k < n; ++k, ++vp, ++cp) s0 += *vp * x[*cp];
        y[i] = s0 + s1;
    }
}

/* ── sparse_multiply_rvv — RVV SpMV with vluxei32.v ─────────────────────────
 *
 * Phase 1 (CSR extraction): scalar — the bottleneck is Phase 2 only.
 *
 * Phase 2 (SpMV): the scalar inner loop
 *
 *   sum += values[k] * x[col_indices[k]]   ← one irregular load per FMA
 *
 * becomes the RVV sequence (vl elements per iteration at VLEN=256, m4 → 16):
 *
 *   vval  = vle64(values+k, vl)             contiguous values load
 *   vcol  = vle32(col_indices+k, vl)        32-bit column indices
 *   voff  = vmul(vcol, 8, vl)              byte offsets = col × sizeof(double)
 *   vx    = vluxei32(x, voff, vl)           indexed gather ← key instruction
 *   vacc  = vfmacc_tu(vacc, vval, vx, vl)  fused multiply-accumulate
 *                                            _tu: tail-undisturbed, preserves
 *                                            vacc[vl..vl_max-1] across loop
 *                                            iterations with varying vl
 *   ...
 *   vsum  = vfredusum(vacc, 0, vl_max)      one horizontal reduction per row
 *
 * LMUL and index type relationship (RVV spec §3.4.2):
 *   data:  SEW=64, LMUL=m4  → vfloat64m4_t   (16 doubles  at VLEN=256)
 *   index: EEW=32, EMUL=m2  → vuint32m2_t     (16 uint32s  at VLEN=256)
 *   EMUL = LMUL × (EEW / SEW) = m4 × (32/64) = m2
 *
 * On non-RVV builds the Phase 2 falls back to scalar.
 */
void sparse_multiply_rvv(
    int            rows,
    int            cols,
    const double  *A,
    const double  *x,
    int           *out_nnz,
    double        *values,
    int           *col_indices,
    int           *row_ptrs,
    double        *y)
{
    /* Phase 1: scalar CSR extraction (same as baseline) */
    int nnz = 0;
    for (int i = 0; i < rows; ++i) {
        const double *row = A + (size_t)i * cols;
        row_ptrs[i] = nnz;
        for (int j = 0; j < cols; ++j) {
            double v = row[j];
            if (v != 0.0) { values[nnz] = v; col_indices[nnz++] = j; }
        }
    }
    row_ptrs[rows] = nnz;
    *out_nnz = nnz;

    /* Phase 2: SpMV */
#if defined(__riscv_vector)

    /* vl_max: maximum elements per register group (m4, SEW=64). */
    size_t vl_max = __riscv_vsetvlmax_e64m4();

    for (int i = 0; i < rows; ++i) {
        int           n  = row_ptrs[i+1] - row_ptrs[i];
        const double *vp = values      + row_ptrs[i];
        const int    *cp = col_indices + row_ptrs[i];

        /*
         * Accumulator: vl_max lanes, all 0.0.
         * Each lane accumulates partial products from different chunks.
         * Final horizontal reduction sums all lanes into one scalar.
         */
        vfloat64m4_t vacc = __riscv_vfmv_v_f_f64m4(0.0, vl_max);

        for (int k = 0; k < n; ) {
            size_t vl = __riscv_vsetvl_e64m4((size_t)(n - k));

            /* Contiguous load of vl non-zero values */
            vfloat64m4_t vval = __riscv_vle64_v_f64m4(vp + k, vl);

            /* Load vl 32-bit column indices */
            vuint32m2_t vcol = __riscv_vle32_v_u32m2(
                                   (const unsigned int *)(cp + k), vl);

            /*
             * Convert column indices to byte offsets for vluxei32:
             *   byte_offset = col_index × sizeof(double) = col_index × 8
             */
            vuint32m2_t voff = __riscv_vmul_vx_u32m2(vcol, 8u, vl);

            /*
             * vluxei32.v — indexed gather:
             *   vx[j] = *(double *)((char *)x + voff[j])
             *          = x[col_indices[k+j]]
             * This is the hardware gather that replaces the scalar
             * irregular-access loop and can be pipelined by the hardware.
             */
            vfloat64m4_t vx = __riscv_vluxei32_v_f64m4(x, voff, vl);

            /*
             * vfmacc.vv (tail-undisturbed):
             *   vacc[j] += vval[j] * vx[j]  for j in [0, vl)
             *   vacc[j] unchanged             for j in [vl, vl_max)
             *
             * _tu is critical: without it, tail elements are clobbered
             * (tail-agnostic sets them to all-1s = NaN for f64) on each
             * iteration with a varying vl, corrupting the accumulator.
             */
            vacc = __riscv_vfmacc_vv_f64m4_tu(vacc, vval, vx, vl);

            k += (int)vl;
        }

        /* One horizontal reduction per row across all vl_max lanes */
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vsum  = __riscv_vfredusum_vs_f64m4_f64m1(vacc, vzero, vl_max);
        y[i] = __riscv_vfmv_f_s_f64m1_f64(vsum);
    }

#else   /* non-RVV scalar fallback */

    for (int i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (int k = row_ptrs[i]; k < row_ptrs[i+1]; ++k)
            sum += values[k] * x[col_indices[k]];
        y[i] = sum;
    }

#endif  /* __riscv_vector */
}

/* ── Timing helper ──────────────────────────────────────────────────────── */

static long wall_ns(struct timespec a, struct timespec b)
{
    return (b.tv_sec - a.tv_sec) * 1000000000L + (b.tv_nsec - a.tv_nsec);
}

/* ── Edge-case suite ────────────────────────────────────────────────────── */

static int check_vec(const char *label,
                     const double *got, const double *ref, int n)
{
    for (int i = 0; i < n; ++i) {
        double err = fabs(got[i] - ref[i]);
        double tol = 1e-10 + 1e-10 * fabs(ref[i]);
        if (err > tol) {
            printf("  FAIL %-32s y[%d]=%.6g want %.6g\n",
                   label, i, got[i], ref[i]);
            return 0;
        }
    }
    printf("  PASS %s\n", label);
    return 1;
}

#define EDGE_MAX 16
static int test_edge_cases(void)
{
    printf("── Edge cases ────────────────────────────────────────────────\n");
    double val[EDGE_MAX*EDGE_MAX], y[EDGE_MAX];
    int    ci[EDGE_MAX*EDGE_MAX], rp[EDGE_MAX+1];
    int    nnz, ok = 1;

#define CASE(label, M, N, A, xv, want) do {                                 \
    sparse_multiply    (M,N,A,xv,&nnz,val,ci,rp,y);                        \
    ok &= check_vec(label " (base)", y, want, M);                           \
    sparse_multiply_opt(M,N,A,xv,&nnz,val,ci,rp,y);                        \
    ok &= check_vec(label " (opt) ", y, want, M);                           \
    sparse_multiply_rvv(M,N,A,xv,&nnz,val,ci,rp,y);                        \
    ok &= check_vec(label " (rvv) ", y, want, M);                           \
} while(0)

    { double A[]={0},     xv[]={9},      w[]={0};     CASE("1x1 zero",     1,1,A,xv,w); }
    { double A[]={3},     xv[]={4},      w[]={12};    CASE("1x1 value",    1,1,A,xv,w); }
    { double A[]={1,0,0, 0,1,0, 0,0,1}, xv[]={2,5,-3}, w[]={2,5,-3};
      CASE("3x3 identity", 3,3,A,xv,w); }
    { double A[9]={0},    xv[]={1,2,3},  w[]={0,0,0}; CASE("3x3 zero A",  3,3,A,xv,w); }
    { double A[]={0,2,0,0, 0,0,0,5, 3,0,0,0}, xv[]={10,20,30,40};
      double w[]={40,200,30};           CASE("3x4 gather",   3,4,A,xv,w); }
    { double A[]={1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1}, xv[]={1,2,3,4};
      double w[]={10,10,10,10};         CASE("4x4 dense",    4,4,A,xv,w); }

#undef CASE
    return ok;
}

/* ── Stress test + benchmark ────────────────────────────────────────────── */

static int test_stress(void)
{
    printf("\n── Stress + benchmark (10 000 iters) ────────────────────────\n");
    srand((unsigned)time(NULL));

    const int N = 10000;
    int    passed_b = 0, passed_o = 0, passed_r = 0;
    double gf_sum_b = 0.0, gf_sum_o = 0.0, gf_sum_r = 0.0;
#if defined(__riscv)
    unsigned long long cy_sum_b = 0, cy_sum_o = 0, cy_sum_r = 0;
#endif

    for (int iter = 0; iter < N; ++iter) {
        int    rows    = rand() % 41 + 5;
        int    cols    = rand() % 41 + 5;
        double density = 0.05 + (rand() / (double)RAND_MAX) * 0.35;
        size_t msz     = (size_t)rows * cols;

        double *A    = calloc(msz,      sizeof(double));
        double *vals = malloc(msz     * sizeof(double));
        int    *ci   = malloc(msz     * sizeof(int));
        int    *rp   = malloc((rows+1)* sizeof(int));
        double *xv   = malloc(cols    * sizeof(double));
        double *yb   = malloc(rows    * sizeof(double));
        double *yo   = malloc(rows    * sizeof(double));
        double *yr   = malloc(rows    * sizeof(double));
        double *yref = calloc(rows,     sizeof(double));

        for (size_t i = 0; i < msz; ++i)
            if ((rand()/(double)RAND_MAX) < density)
                A[i] = (rand()/(double)RAND_MAX)*20.0 - 10.0;
        for (int i = 0; i < cols; ++i)
            xv[i] = (rand()/(double)RAND_MAX)*20.0 - 10.0;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                yref[i] += A[(size_t)i*cols+j] * xv[j];

        int nnz = 0;
        struct timespec t0, t1;

        /* baseline */
        clock_gettime(CLOCK_MONOTONIC, &t0);
#if defined(__riscv)
        unsigned long long cy0 = rdcycle();
#endif
        sparse_multiply(rows, cols, A, xv, &nnz, vals, ci, rp, yb);
#if defined(__riscv)
        cy_sum_b += rdcycle() - cy0;
#endif
        clock_gettime(CLOCK_MONOTONIC, &t1);
        long ns_b = wall_ns(t0, t1);
        double gf_b = (ns_b > 0) ? (2.0*nnz)/ns_b : 0.0;
        gf_sum_b += gf_b;

        /* optimised scalar */
        clock_gettime(CLOCK_MONOTONIC, &t0);
#if defined(__riscv)
        cy0 = rdcycle();
#endif
        sparse_multiply_opt(rows, cols, A, xv, &nnz, vals, ci, rp, yo);
#if defined(__riscv)
        cy_sum_o += rdcycle() - cy0;
#endif
        clock_gettime(CLOCK_MONOTONIC, &t1);
        long ns_o = wall_ns(t0, t1);
        double gf_o = (ns_o > 0) ? (2.0*nnz)/ns_o : 0.0;
        gf_sum_o += gf_o;

        /* RVV */
        clock_gettime(CLOCK_MONOTONIC, &t0);
#if defined(__riscv)
        cy0 = rdcycle();
#endif
        sparse_multiply_rvv(rows, cols, A, xv, &nnz, vals, ci, rp, yr);
#if defined(__riscv)
        cy_sum_r += rdcycle() - cy0;
#endif
        clock_gettime(CLOCK_MONOTONIC, &t1);
        long ns_r = wall_ns(t0, t1);
        double gf_r = (ns_r > 0) ? (2.0*nnz)/ns_r : 0.0;
        gf_sum_r += gf_r;

        /* correctness */
        int ok_b=1, ok_o=1, ok_r=1;
        for (int i = 0; i < rows; ++i) {
            double tol = 1e-7 + 1e-7*fabs(yref[i]);
            if (fabs(yb[i]-yref[i]) > tol) ok_b = 0;
            if (fabs(yo[i]-yref[i]) > tol) ok_o = 0;
            if (fabs(yr[i]-yref[i]) > tol) ok_r = 0;
        }
        if (ok_b) ++passed_b;
        if (ok_o) ++passed_o;
        if (ok_r) ++passed_r;

        if (iter < 5 || (iter+1) % 1000 == 0)
            printf("Iter %5d [%3d×%3d d=%.2f nnz=%4d]"
                   " base=%4ldns(%.3fG) opt=%4ldns(%.3fG) rvv=%4ldns(%.3fG)"
                   " %s/%s/%s\n",
                   iter, rows, cols, density, nnz,
                   ns_b, gf_b, ns_o, gf_o, ns_r, gf_r,
                   ok_b?"P":"F", ok_o?"P":"F", ok_r?"P":"F");

        free(A); free(vals); free(ci); free(rp);
        free(xv); free(yb); free(yo); free(yr); free(yref);
    }

    double avg_b = gf_sum_b / N;
    double avg_o = gf_sum_o / N;
    double avg_r = gf_sum_r / N;

    printf("\n── Summary ───────────────────────────────────────────────────\n");

    printf("%-12s  %d/%d passed  avg %6.3f GFLOP/s", "baseline",  passed_b, N, avg_b);
#if defined(__riscv)
    printf("  avg %llu cycles", cy_sum_b / N);
#endif
    printf("\n");

    printf("%-12s  %d/%d passed  avg %6.3f GFLOP/s", "opt-scalar", passed_o, N, avg_o);
#if defined(__riscv)
    printf("  avg %llu cycles", cy_sum_o / N);
#endif
    printf("\n");

    printf("%-12s  %d/%d passed  avg %6.3f GFLOP/s", "rvv-gather", passed_r, N, avg_r);
#if defined(__riscv)
    printf("  avg %llu cycles", cy_sum_r / N);
#endif
    printf("\n");

    if (avg_b > 0.0) {
        printf("opt speedup   %.2fx  |  rvv speedup  %.2fx\n",
               avg_o / avg_b, avg_r / avg_b);
#if defined(__riscv)
        if (cy_sum_b > 0)
            printf("opt cy-ratio  %.2fx  |  rvv cy-ratio %.2fx\n",
                   (double)cy_sum_b / cy_sum_o,
                   (double)cy_sum_b / cy_sum_r);
#endif
    }

    return (passed_b == N) && (passed_o == N) && (passed_r == N);
}

int main(void)
{
#if defined(__riscv_vector)
    printf("RVV enabled (vluxei32.v gather active)\n\n");
#else
    printf("RVV not available — rvv path uses scalar fallback\n\n");
#endif

    int ok = test_edge_cases();
    ok    &= test_stress();
    printf("\n%s\n", ok ? "All tests passed!" : "Some tests FAILED.");
    return ok ? 0 : 1;
}

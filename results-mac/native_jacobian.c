/* Fused coefficient derivative of log(det g), matching enrich.fit_enriched.
   Build on macOS: xcrun clang -std=c11 -O3 -fno-fast-math -ffp-contract=off
                   -arch arm64 -dynamiclib native_jacobian.c -o native_jacobian.dylib */
#include <dispatch/dispatch.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { double re, im; } complex_pair;
typedef struct {
    size_t points, coeffs, dim;
    const complex_pair *const *features;
    const int8_t *imag_sign;
    const double *inv1, *inv2;
    const complex_pair *const *p_left, *const *p_right;
    const complex_pair *const *second, *const *fourth;
    const complex_pair *inverse_metric;
    double *out;
} jacobian_job;

/* NumPy 2.5.5 on arm64 fuses the first product in these two components.
   All other arithmetic uses the build's -ffp-contract=off setting. */
static inline complex_pair multiply(complex_pair x, complex_pair y) {
    return (complex_pair){fma(x.re, y.re, -x.im*y.im), fma(x.re, y.im, x.im*y.re)};
}

static inline complex_pair entry(const complex_pair *arr, size_t col, int sign) {
    return (complex_pair){arr[col].re, sign * arr[col].im};
}

static void run_point_block(void *context, size_t block) {
    const jacobian_job *job = context;
    const size_t dim = job->dim, side = dim + 1, cols = job->coeffs;
    size_t end = (block + 1) * 4;
    if (end > job->points) end = job->points;
    for (size_t row = block * 4; row < end; ++row) {
        size_t base = row * cols;
        double *out = job->out + base;
        const double inv1 = job->inv1[row], inv2 = job->inv2[row];
        const complex_pair *f0 = job->features[0] + base;
        for (size_t col = 0; col < cols; ++col) out[col] = 0.;
        for (size_t i = 0; i < dim; ++i) {
            for (size_t b = 0; b < dim; ++b) {
                const size_t pair = i*dim + b, left = (i+1)*side, right = b+1;
                const complex_pair *first = job->features[left + right] + base;
                const complex_pair *fa = job->features[left] + base;
                const complex_pair *fb = job->features[right] + base;
                const int s1 = job->imag_sign[left+right], sa = job->imag_sign[left];
                const int sb = job->imag_sign[right];
                const complex_pair pa = job->p_left[i][row], pb = job->p_right[b][row];
                const complex_pair s2 = job->second[pair][row], s4 = job->fourth[pair][row];
                const complex_pair gi = job->inverse_metric[(row*dim + b)*dim + i];
                for (size_t col = 0; col < cols; ++col) {
                    const complex_pair f = entry(first, col, s1);
                    const complex_pair t2 = multiply(s2, f0[col]);
                    const complex_pair x = multiply(entry(fa, col, sa), pb);
                    const complex_pair y = multiply(pa, entry(fb, col, sb));
                    const complex_pair t4 = multiply(s4, f0[col]);
                    const double re = ((f.re*inv1 - t2.re) - (x.re+y.re)*inv2) + t4.re;
                    const double im = ((f.im*inv1 - t2.im) - (x.im+y.im)*inv2) + t4.im;
                    out[col] += fma(gi.re, re, -gi.im*im);
                }
            }
        }
    }
}

void coefficient_jacobian(size_t points, size_t coeffs, size_t dim,
                          const complex_pair *const *features, const int8_t *imag_sign,
                          const double *inv1, const double *inv2,
                          const complex_pair *const *p_left, const complex_pair *const *p_right,
                          const complex_pair *const *second, const complex_pair *const *fourth,
                          const complex_pair *inverse_metric, double *out) {
    jacobian_job job = {points, coeffs, dim, features, imag_sign, inv1, inv2, p_left,
                        p_right, second, fourth, inverse_metric, out};
    dispatch_apply_f((points + 3) / 4,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, run_point_block);
}

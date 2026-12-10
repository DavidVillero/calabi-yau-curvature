/* Build on this Mac with
 * clang -arch arm64 -O3 -ffp-contract=off -dynamiclib native_features.c -o native_features.dylib
 */
#include <dispatch/dispatch.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { double real, imag; } complex128;
typedef struct { int32_t left, right; } member;

typedef struct {
    size_t n_monomials, n_orbits;
    int reuse_conjugate;
    const size_t *offsets;
    const member *members;
    const complex128 *left, *right;
    complex128 *output;
} feature_job;

static void fill_point(void *context, size_t row) {
    const feature_job *job = context;
    const complex128 *left = job->left + row * job->n_monomials;
    const complex128 *right = job->right + row * job->n_monomials;
    complex128 *out = job->output + row * job->n_orbits;
    for (size_t orbit = 0; orbit < job->n_orbits; ++orbit) {
        double re = 0.0, im = 0.0;
        for (size_t i = job->offsets[orbit]; i < job->offsets[orbit + 1]; ++i) {
            const member m = job->members[i];
            const complex128 l = left[m.left], r = right[m.right];
            /* Match native arm64 NumPy's fused complex128 multiply, leaving
             * addition to the orbit sum as a separate operation. */
            re += fma(l.real, r.real, l.imag * r.imag);
            im += job->reuse_conjugate
                ? fma(l.imag, r.real, -l.real * r.imag)
                : fma(-l.real, r.imag, l.imag * r.real);
        }
        out[orbit] = (complex128){re, im};
    }
}

void orbit_features(size_t n_points, size_t n_monomials, size_t n_orbits, int reuse_conjugate,
                    const size_t *offsets, const member *members,
                    const complex128 *left, const complex128 *right, complex128 *output) {
    feature_job job = {n_monomials, n_orbits, reuse_conjugate, offsets, members, left, right, output};
    dispatch_apply_f(n_points, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     &job, fill_point);
}

/* Blocked sums of binary64 products, with no reassociation or reduced
 * precision. Lanes along j are independent outputs. Each output sees only
 * products and additions with its own k in increasing order.
 */
#include <stddef.h>
#include <float.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "binary64 expressions required"
#endif
#ifdef __FAST_MATH__
#error "do not use fast math"
#endif

#define MR 6
#define NR 8
#define NC 96
#define KC 128

static inline int smaller(int a, int b) { return a < b ? a : b; }

static inline void kernel(int l, int n, int t, const double *a,
                          const double *b, double *restrict c) {
    double x[MR][NR];
    for (int i=0; i<MR; ++i)
        for (int j=0; j<NR; ++j)
            x[i][j] = c[i*n+j];
    for (int k=0; k<t; ++k)
        for (int i=0; i<MR; ++i)
            for (int j=0; j<NR; ++j)
                x[i][j] += a[i*l+k]*b[k*NC+j];
    for (int i=0; i<MR; ++i)
        for (int j=0; j<NR; ++j)
            c[i*n+j] = x[i][j];
}

static inline void part(int m, int l, int n, int w, int t,
                        const double *a, const double *b, double *restrict c) {
    for (int i=0; i<m; i+=MR)
        for (int j=0; j<w; j+=NR) {
            if (i+MR<=m && j+NR<=w) {
                kernel(l, n, t, a+(size_t)i*l, b+j, c+(size_t)i*n+j);
            } else {
                int end = smaller(j+NR, w);
                for (int h=i; h<smaller(i+MR, m); ++h) {
                    double *d = c+(size_t)h*n;
                    for (int k=0; k<t; ++k)
                        for (int q=j; q<end; ++q)
                            d[q] += a[(size_t)h*l+k]*b[k*NC+q];
                }
            }
        }
}

/* C is initially zero. Independent threads own disjoint output tiles. */
void product(int m, int l, int n, int groups, const long long *ia, const long long *ib,
             const double *a, const double *b, double *restrict c, int id, int threads) {
    double buf[KC*NC];
    int span = (n+NC-1)/NC;
    int stride = groups*span >= threads ? m : MR*((m+threads*MR-1)/(threads*MR));
    int strips = (m+stride-1)/stride;
    for (int h=id; h<groups*span*strips; h+=threads) {
        int group = h/(span*strips);
        int first = ((h/strips)%span)*NC;
        int row = (h%strips)*stride;
        int count = smaller(stride, m-row);
        int w = smaller(NC, n-first);
        const double *x = a+ia[group]+(size_t)row*l;
        const double *y = b+ib[group]+first;
        double *z = c+((size_t)group*m+row)*n+first;
        for (int k=0; k<l; k+=KC) {
            int t = smaller(KC, l-k);
            for (int i=0; i<t; ++i)
                for (int j=0; j<w; ++j)
                    buf[i*NC+j] = y[(size_t)(i+k)*n+j];
            part(count, l, n, w, t, x+k, buf, z);
        }
    }
}

/* Adjacent lower bands L[i,i-j] are stored at columns j=0,...,4.
 * Two independent real components use the same diagonal block.
 */
void forward(int m, int n, int k, int r, const double *L, const double *v,
             double *restrict y, int id, int threads) {
    for (int h=id; h<m*2*n; h+=threads) {
        int b = (h/(2*n))*n+h%n;
        for (int i=0; i<k; ++i) {
            const double *a = L+((size_t)b*k+i)*5;
            const double *x = v+((size_t)h*k+i)*r;
            double *z = y+((size_t)h*k+i)*r;
            for (int p=0; p<r; ++p)
                z[p] = x[p];
            for (int j=1; j<=smaller(4,i); ++j)
                for (int p=0; p<r; ++p)
                    z[p] -= a[j]*z[p-j*r];
            for (int p=0; p<r; ++p)
                z[p] /= a[0];
        }
    }
}

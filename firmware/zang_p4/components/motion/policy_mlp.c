/* policy_mlp.c - see policy_mlp.h. */
#include "policy_mlp.h"

#include <math.h>
#include <stddef.h>

#ifdef ZANG_MLP_USE_DSPM
#include "dspm_mult.h"
#endif

void mlp_matvec(const float *w, const float *x, float *y, int n_out, int n_in)
{
#ifdef ZANG_MLP_USE_DSPM
    dspm_mult_f32(w, x, y, n_out, n_in, 1); /* A (m x n) * B (n x k) = C (m x k), here k = 1 */
#else
    for (int o = 0; o < n_out; o++)
    {
        const float *row = w + (size_t)o * n_in;
        float acc = 0.0f;
        for (int i = 0; i < n_in; i++)
            acc += row[i] * x[i];
        y[o] = acc;
    }
#endif
}

void mlp_elu(float *v, int n)
{
    for (int i = 0; i < n; i++)
    {
        if (v[i] < 0.0f) v[i] = expf(v[i]) - 1.0f;
    }
}

int policy_mlp_forward(const mlp_layer_t *layers, int n_layers, const float *in, float *buf_a, float *buf_b, float *out)
{
    if (!layers || n_layers < 1 || !in || !buf_a || !buf_b || !out) return -1;
    const float *x = in;
    for (int l = 0; l < n_layers; l++)
    {
        const mlp_layer_t *L = &layers[l];
        if (L->n_in < 1 || L->n_out < 1 || !L->w) return -1;
        if (l > 0 && layers[l - 1].n_out != L->n_in) return -1;
        const int last = l == n_layers - 1;
        float *y = last ? out : ((l & 1) ? buf_b : buf_a);
        mlp_matvec(L->w, x, y, L->n_out, L->n_in);
        if (L->b)
        {
            for (int o = 0; o < L->n_out; o++)
                y[o] += L->b[o];
        }
        if (!last) mlp_elu(y, L->n_out);
        x = y;
    }
    return 0;
}

/* mlp_test.c - policy MLP maths: a hand-computed net and a random net against a double-precision reference.
 * Built twice: with the plain C matrix-vector product and with ZANG_MLP_USE_DSPM (calling convention of dspm_mult_f32).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "policy_mlp.h"

static int fails;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                                      \
            fails++;                                                                                                   \
        }                                                                                                              \
    } while (0)

static void test_hand(void)
{
    /* x = [1, -2]; h = W1 x + b1 = [1, -2, 3.5]; elu -> [1, exp(-2) - 1, 3.5]; y = W2 h + b2 */
    static const float w1[] = {1, 0, 0, 1, 1, -1}, b1[] = {0, 0, 0.5f};
    static const float w2[] = {0.5f, 1, -1}, b2[] = {0.1f};
    const mlp_layer_t net[2] = {{w1, b1, 2, 3}, {w2, b2, 3, 1}};
    const float x[2] = {1, -2};
    float a[3], b[3], y[1];
    CHECK(policy_mlp_forward(net, 2, x, a, b, y) == 0);
    const double want = 0.5 * 1.0 + 1.0 * (exp(-2.0) - 1.0) - 3.5 + 0.1;
    CHECK(fabs((double)y[0] - want) < 1e-5);
    CHECK(fabs((double)y[0] - (-3.7646647)) < 1e-5);
}

static void test_random(void)
{
    enum
    {
        IN = 5,
        H1 = 16,
        H2 = 12,
        OUT = 4
    };
    static float w1[H1 * IN], b1[H1], w2[H2 * H1], b2[H2], w3[OUT * H2], b3[OUT];
    srand(7);
    float *all[] = {w1, b1, w2, b2, w3, b3};
    int len[] = {H1 * IN, H1, H2 * H1, H2, OUT * H2, OUT};
    for (int k = 0; k < 6; k++)
    {
        for (int i = 0; i < len[k]; i++)
            all[k][i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
    const mlp_layer_t net[3] = {{w1, b1, IN, H1}, {w2, b2, H1, H2}, {w3, b3, H2, OUT}};
    float x[IN], a[H1], b[H1], y[OUT];
    for (int t = 0; t < 20; t++)
    {
        for (int i = 0; i < IN; i++)
            x[i] = (float)rand() / RAND_MAX * 4.0f - 2.0f;
        CHECK(policy_mlp_forward(net, 3, x, a, b, y) == 0);
        double h1[H1], h2[H2];
        for (int o = 0; o < H1; o++)
        {
            double s = b1[o];
            for (int i = 0; i < IN; i++)
                s += (double)w1[o * IN + i] * x[i];
            h1[o] = s < 0 ? exp(s) - 1 : s;
        }
        for (int o = 0; o < H2; o++)
        {
            double s = b2[o];
            for (int i = 0; i < H1; i++)
                s += (double)w2[o * H1 + i] * h1[i];
            h2[o] = s < 0 ? exp(s) - 1 : s;
        }
        for (int o = 0; o < OUT; o++)
        {
            double s = b3[o];
            for (int i = 0; i < H2; i++)
                s += (double)w3[o * H2 + i] * h2[i];
            CHECK(fabs((double)y[o] - s) < 1e-4);
        }
    }
}

static void test_bad_args(void)
{
    static const float w[] = {1, 2}, b[] = {0};
    const mlp_layer_t ok[1] = {{w, b, 2, 1}};
    const mlp_layer_t bad[2] = {{w, b, 2, 1}, {w, b, 3, 1}}; /* 1 output feeds 3 inputs */
    float x[2] = {1, 1}, a[2], c[2], y[1];
    CHECK(policy_mlp_forward(ok, 1, x, a, c, y) == 0 && fabsf(y[0] - 3.0f) < 1e-6f);
    CHECK(policy_mlp_forward(bad, 2, x, a, c, y) == -1);
    CHECK(policy_mlp_forward(NULL, 1, x, a, c, y) == -1);
}

int main(void)
{
    test_hand();
    test_random();
    test_bad_args();
    printf(fails ? "mlp: %d FAILED\n" : "mlp: all passed\n", fails);
    return fails ? 1 : 0;
}

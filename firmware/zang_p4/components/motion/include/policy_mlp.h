/*
 * policy_mlp.h - dense MLP forward pass for a learned policy (pure C; the matrix-vector product runs on the P4's
 * PIE SIMD unit through esp-dsp when ZANG_MLP_USE_DSPM is defined, CONFIG_ZANG_MOTION_POLICY_MLP does that).
 * Same network convention as ai_stack/rl/export/p4/zang_policy.c: ELU on hidden layers, linear output, weights
 * row-major [n_out][n_in]. About 25k multiply-accumulates for the planned 3x128 policy, per 20 ms control step.
 * No policy ships yet and the control loop does not call this. The maths is checked on the host (test_host/mlp_test.c).
 */
#pragma once

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        const float *w; /* n_out x n_in, row-major */
        const float *b; /* n_out */
        int n_in, n_out;
    } mlp_layer_t;

    /* y = W x (W is n_out x n_in row-major, x has n_in entries). One call per layer: dspm_mult_f32(W, x, y, n_out,
     * n_in, 1). */
    void mlp_matvec(const float *w, const float *x, float *y, int n_out, int n_in);

    /* ELU, in place. */
    void mlp_elu(float *v, int n);

    /*
     * out = layers[n-1](elu(... layers[0](in) ...)). buf_a and buf_b are scratch, each as large as the widest hidden
     * layer; out holds layers[n-1].n_out values. Returns 0, or -1 on a bad argument / mismatched layer sizes.
     */
    int policy_mlp_forward(const mlp_layer_t *layers, int n_layers, const float *in, float *buf_a, float *buf_b,
                           float *out);

#ifdef __cplusplus
}
#endif

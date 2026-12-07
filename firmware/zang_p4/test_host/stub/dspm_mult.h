/* Host stand-in for esp-dsp's dspm_mult.h: the same signature and meaning, plain loops. */
#pragma once

static inline int dspm_mult_f32(const float *A, const float *B, float *C, int m, int n, int k)
{
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < k; j++)
        {
            float acc = 0.0f;
            for (int t = 0; t < n; t++)
                acc += A[i * n + t] * B[t * k + j];
            C[i * k + j] = acc;
        }
    }
    return 0;
}

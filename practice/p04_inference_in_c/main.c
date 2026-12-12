/* Test harness for P04 (given; you do not need to change it). */
#include <math.h>
#include <stdio.h>
#include <time.h>
#include "nn.h"
#include "model_weights.h"
#include "test_data.h"

static double now_us(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(void) {
    float out[N_OUT];
    int correct = 0; float worst = 0.0f;
    for (int i = 0; i < N_TEST; i++) {
        nn_forward(&TEST_X[i * N_IN], out);
        int best = 0;
        for (int j = 0; j < N_OUT; j++) {
            float d = fabsf(out[j] - PY_OUT[i * N_OUT + j]);
            if (d > worst) worst = d;
            if (out[j] > out[best]) best = j;
        }
        correct += (best == TEST_Y[i]);
    }
    const int reps = 20000;
    volatile float sink = 0;
    double t0 = now_us();
    for (int r = 0; r < reps; r++) { nn_forward(&TEST_X[(r % N_TEST) * N_IN], out); sink += out[0]; }
    double us = (now_us() - t0) / reps;

    long n_w = (long)N_H1 * N_IN + N_H1 + (long)N_H2 * N_H1 + N_H2 + (long)N_OUT * N_H2 + N_OUT;
    long macs = (long)N_H1 * N_IN + (long)N_H2 * N_H1 + (long)N_OUT * N_H2;
    printf("C vs Python: max difference in any output = %.2e  %s\n", worst,
           worst < 1e-4f ? "(MATCH)" : "(MISMATCH - check nn.c)");
    printf("accuracy on %d test images: %.1f%%\n", N_TEST, 100.0 * correct / N_TEST);
    printf("time per inference: %.2f us   (%ld MACs -> %.2f GMAC/s)\n", us, macs, macs / us / 1e3);
    printf("weights: %ld floats = %ld bytes (Flash on an MCU)\n", n_w, n_w * 4);
    printf("activation buffers: %d floats = %d bytes (RAM)\n", N_H1 + N_H2 + N_OUT, 4 * (N_H1 + N_H2 + N_OUT));
    return worst < 1e-4f ? 0 : 1;
}

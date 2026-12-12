#pragma once
/* The network, in C. You implement these three functions in nn.c */

/* sigma(z) = 1 / (1 + e^-z) */
float nn_sigmoid(float z);

/* One fully connected layer: out[j] = sigmoid( sum_k W[j*n_in + k] * in[k] + b[j] ),  j = 0 .. n_out-1 */
void nn_dense(const float *in, int n_in, const float *W, const float *b, int n_out, float *out);

/* The whole 784 -> 16 -> 16 -> 10 network. x: 784 pixels (0..1), out: 10 activations */
void nn_forward(const float *x, float *out);

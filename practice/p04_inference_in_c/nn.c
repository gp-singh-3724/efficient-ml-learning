/* P04 - YOUR network in C.  Fill in the three TODOs, then:   make run
 *
 * Embedded rules of the game:
 *   - no malloc: every buffer is a fixed-size array (on the stack or static)
 *   - count what you use: how many bytes of weights? how many bytes of activation buffers?
 */
#include <math.h>
#include "nn.h"
#include "model_weights.h"

float nn_sigmoid(float z) {
    /* TODO: use expf() (the float version of exp) */
    (void)z;
    return 0.0f;
}

void nn_dense(const float *in, int n_in, const float *W, const float *b, int n_out, float *out) {
    /* TODO: two nested loops. The inner loop is the MAC:  acc += W[j * n_in + k] * in[k]; */
    (void)in; (void)n_in; (void)W; (void)b; (void)n_out; (void)out;
}

void nn_forward(const float *x, float *out) {
    /* TODO: declare two buffers h1[N_H1], h2[N_H2], then call nn_dense three times:
     *       x -> h1 (W1, b1),  h1 -> h2 (W2, b2),  h2 -> out (W3, b3)                      */
    (void)x; (void)out;
}

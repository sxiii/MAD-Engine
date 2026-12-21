// Q4_0 {f16 d; u8 q[16]} = 18 B per 32 weights (AR3: the teacher MTP sidecar's weights);
// y = d · (q − 8). ggml's SPLIT layout (ggml-quants.c dequantize_row_q4_0 / the generic dot):
// byte j holds weight j in its low nibble and weight j + 16 in its high nibble — not two
// adjacent weights. Unit = 32 weights = one block.
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
float unit_dot(uint64_t ra, uint u) {
    U8Buf b = U8Buf(ra + uint64_t(18u) * u);
    uint w0 = uint(b.v[0]) | (uint(b.v[1]) << 8) | (uint(b.v[2]) << 16) | (uint(b.v[3]) << 24);
    float d = unpackHalf2x16(w0).x;
    uint e0 = (32u * u) >> 2;
    float s = 0.0;
    // x4 reads 4 consecutive activations: iterations 0..3 take the low nibbles of bytes 4i..4i+3
    // (weights 4i..4i+3), iterations 4..7 the high nibbles of the same four bytes (weights
    // 16 + 4i..19 + 4i). The unrolled loop folds `j` and `sh` to constants.
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        vec4 xl = x4(e0 + i);
        uint j = 2u + 4u * (i & 3u);        // the group's first qs byte
        uint sh = (i >= 4u) ? 4u : 0u;      // high nibble for the block's second half
        vec4 q = vec4(
            float((uint(b.v[j]) >> sh) & 15u),
            float((uint(b.v[j + 1u]) >> sh) & 15u),
            float((uint(b.v[j + 2u]) >> sh) & 15u),
            float((uint(b.v[j + 3u]) >> sh) & 15u));
        s += dot(q - vec4(8.0), xl);
    }
    return d * s;
}
#include "unit_percol.glsl"
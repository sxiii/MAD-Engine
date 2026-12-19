// MAD-FWSP affine AQ unit decoder for the matvec skeleton (inc/matvec.glsl).
// Unit = 16 consecutive weights (u32 code words × 16·bits/32). K = p.units·16;
// gs derived from p.row_bytes exactly as in inc/w16_aq.glsl. AQ_BITS is
// specialization constant 6 (COLZ took 5 in matvec.glsl).
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
layout(constant_id = 6) const uint AQ_BITS = 4;

float aq_bf(uint h) {
    return uintBitsToFloat(h << 16);
}

float unit_dot(uint64_t ra, uint u) {
    uint K = p.units * 16u;
    uint woff = K * AQ_BITS / 8u;
    uint groups = (p.row_bytes - woff) / 4u;
    uint gs = K / groups;
    uint gi = (u * 16u) / gs;
    float s = aq_bf(W16(ra + woff + 2u * gi).v[0]);
    float b = aq_bf(W16(ra + woff + 2u * groups + 2u * gi).v[0]);
    // 16 weights per unit = 16·bits/8 = 2·bits BYTES (W32/base are byte-addressed)
    uint64_t base = ra + uint64_t(2u * AQ_BITS) * u;
    float sd = 0.0;
    float xs = 0.0;
// Runtime branch on the specialization constant (the preprocessor cannot see
// spec constants — `#if AQ_BITS == 8` silently compiled the AQ2 path for ALL
// types). The compiler dead-code-eliminates per specialization.
    if (AQ_BITS == 8u) {
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        vec4 xl = x4(4u * u + i);
        uint w = W32(base + 4u * i).v[0];
        vec4 q = vec4(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u),
                      float((w >> 24) & 255u));
        sd += dot(q, xl);
        xs += xl.x + xl.y + xl.z + xl.w;
    }
    } else if (AQ_BITS == 4u) {
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        vec4 xl = x4(4u * u + i);
        // nibble-индексы 4i..4i+3; слово = 8 нимблов → слово i/2, первый нимбл в слове на 4·(4i%8)
        uint w = W32(base + 4u * (i / 2u)).v[0];
        uint sh = 4u * ((4u * i) % 8u);
        vec4 q = vec4(float((w >> sh) & 15u), float((w >> (sh + 4u)) & 15u),
                      float((w >> (sh + 8u)) & 15u), float((w >> (sh + 12u)) & 15u));
        sd += dot(q, xl);
        xs += xl.x + xl.y + xl.z + xl.w;
    }
    } else {
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        vec4 xl = x4(4u * u + i);
        uint w = W32(base).v[0];
        uint n0 = 4u * i;
        vec4 q = vec4(float((w >> (2u * n0)) & 3u), float((w >> (2u * (n0 + 1u))) & 3u),
                      float((w >> (2u * (n0 + 2u))) & 3u), float((w >> (2u * (n0 + 3u))) & 3u));
        sd += dot(q, xl);
        xs += xl.x + xl.y + xl.z + xl.w;
    }
    }
    return s * sd + b * xs;
}
#include "unit_percol.glsl"
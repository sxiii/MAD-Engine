// MAD-FWSP affine AQ unit decoder for the fused HC mixer skeletons (inc/hc_down.glsl,
// inc/hc_up.glsl): the includer declares x4c(c, i), ud[NCOL], NCOL, and defines
// AQ_HC_BITS (2 | 4 | 8) BEFORE including this file.
// Unit = 16 consecutive weights = 16·AQ_HC_BITS/8 code BYTES. K = p.units · 16;
// gs is derived from p.row_bytes exactly as in kernels/w16_aq.glsl and
// inc/unit_aq.glsl (codes | scales[groups × bf16] | biases[groups × bf16]).
// The arithmetic matches inc/unit_aq.glsl (mv_aq) term for term: sd = Σ q·x and
// xs = Σ x over the unit's 16 weights, then ud[c] = scale·sd + bias·xs.
#include "wbuf.glsl"
#ifndef AQ_HC_BITS
#error "unit_aq_hc: define AQ_HC_BITS before including"
#endif
float aq_bf(uint h) {
    return uintBitsToFloat(h << 16);
}
void unit_dots(uint64_t ra, uint u) {
    uint K = p.units * 16u;
    uint woff = K * AQ_HC_BITS / 8u;
    uint groups = (p.row_bytes - woff) / 4u;
    uint gs = K / groups;
    uint gi = (u * 16u) / gs;
    float sc = aq_bf(W16(ra + woff + 2u * gi).v[0]);
    float bi = aq_bf(W16(ra + woff + 2u * groups + 2u * gi).v[0]);
    uint64_t base = ra + uint64_t(2u * AQ_HC_BITS) * u;
    float r[NCOL];
    // x4c takes a VEC4 index (element / 4) in both skeletons — cf. xbase4 = k0/4 in
    // inc/hc_down.glsl and the 16u + 8b + g (≤ 63) indexing of inc/unit_q8_0.glsl.
    [[unroll]] for (uint c = 0u; c < NCOL; c++) {
        float sd = 0.0, xs = 0.0;
#if AQ_HC_BITS == 8
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            vec4 xl = x4c(c, 4u * u + i);
            uint w = W32(base + 4u * i).v[0];
            vec4 q = vec4(float(w & 255u), float((w >> 8) & 255u),
                          float((w >> 16) & 255u), float((w >> 24) & 255u));
            sd += dot(q, xl);
            xs += xl.x + xl.y + xl.z + xl.w;
        }
#elif AQ_HC_BITS == 4
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            vec4 xl = x4c(c, 4u * u + i);
            // 4 nimbels per i; one u32 holds 8 nimblels → word i/2, first nimble at 4·((4i) % 8)
            uint w = W32(base + 4u * (i / 2u)).v[0];
            uint sh = 4u * ((4u * i) % 8u);
            vec4 q = vec4(float((w >> sh) & 15u), float((w >> (sh + 4u)) & 15u),
                          float((w >> (sh + 8u)) & 15u), float((w >> (sh + 12u)) & 15u));
            sd += dot(q, xl);
            xs += xl.x + xl.y + xl.z + xl.w;
        }
#else
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            vec4 xl = x4c(c, 4u * u + i);
            uint w = W32(base).v[0];
            uint n0 = 4u * i;
            vec4 q = vec4(float((w >> (2u * n0)) & 3u), float((w >> (2u * (n0 + 1u))) & 3u),
                          float((w >> (2u * (n0 + 2u))) & 3u), float((w >> (2u * (n0 + 3u))) & 3u));
            sd += dot(q, xl);
            xs += xl.x + xl.y + xl.z + xl.w;
        }
#endif
        r[c] = sc * sd + bi * xs;
    }
    [[unroll]] for (uint c = 0u; c < NCOL; c++) ud[c] = r[c];
}
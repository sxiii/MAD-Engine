// MAD-FWSP affine AQ decode (E2): 16 columns of one row into wq[16].
// The includer must define AQ_BITS (2|4|8) and AQ_K (an expression for the row's K,
// e.g. `p.kg * 16u` for dq.glsl or `p.K` for gemm_exp.glsl); `p.row_bytes` must be visible.
// Row layout (MFAQ composite, see oqe-conv gguf_write):
//   [codes: K·AQ_BITS/8 B, u32 words, codes low-bit-first]
//   [scales: groups × bf16][biases: groups × bf16],  groups = K/gs
// gs is derived from row_bytes: row_bytes − K·bits/8 = 4·K/gs. Since gs ∈ {32,64,128}
// and 16 columns are 16-aligned, all 16 columns of a group step share one scale/bias.
#ifndef AQ_BITS
#error "w16_aq: define AQ_BITS before including"
#endif
#ifndef AQ_K
#error "w16_aq: define AQ_K before including"
#endif

uint aq_scales_off() {
    return (AQ_K) * AQ_BITS / 8u;
}

uint aq_groups() {
    return (p.row_bytes - aq_scales_off()) / 4u;
}

float aq_scale(uint64_t ra, uint gi) {
    return uintBitsToFloat(uint(W16(ra + uint64_t(aq_scales_off()) + 2u * gi).v[0]) << 16);
}

float aq_bias(uint64_t ra, uint gi) {
    return uintBitsToFloat(
        uint(W16(ra + uint64_t(aq_scales_off()) + 2u * aq_groups() + 2u * gi).v[0]) << 16
    );
}

#if AQ_BITS == 8
void w16(uint64_t ra, uint g) {
    uint gs = (AQ_K) / aq_groups();
    uint gi = (g * 16u) / gs;
    float s = aq_scale(ra, gi);
    float b = aq_bias(ra, gi);
    uint64_t base = ra + uint64_t(16u * g);
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint w = W32(base + 4u * j).v[0];
        [[unroll]] for (uint t = 0u; t < 4u; t++) {
            wq[4u * j + t] = s * float((w >> (8u * t)) & 255u) + b;
        }
    }
}
#elif AQ_BITS == 4
void w16(uint64_t ra, uint g) {
    uint gs = (AQ_K) / aq_groups();
    uint gi = (g * 16u) / gs;
    float s = aq_scale(ra, gi);
    float b = aq_bias(ra, gi);
    uint64_t base = ra + uint64_t(8u * g);
    [[unroll]] for (uint j = 0u; j < 2u; j++) {
        uint w = W32(base + 4u * j).v[0];
        [[unroll]] for (uint t = 0u; t < 8u; t++) {
            wq[8u * j + t] = s * float((w >> (4u * t)) & 15u) + b;
        }
    }
}
#else
void w16(uint64_t ra, uint g) {
    uint gs = (AQ_K) / aq_groups();
    uint gi = (g * 16u) / gs;
    float s = aq_scale(ra, gi);
    float b = aq_bias(ra, gi);
    uint w = W32(ra + uint64_t(4u * g)).v[0];
    [[unroll]] for (uint t = 0u; t < 16u; t++) {
        wq[t] = s * float((w >> (2u * t)) & 3u) + b;
    }
}
#endif
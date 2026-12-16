#include "kquant.glsl"
shared float red[8];
float wg_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (subgroupElect()) red[gl_SubgroupID] = v;
    barrier();
    float t = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; i++) t += red[i];
    return t;
}
float q5k(uint64_t row, uint i) {
    uint sb = i >> 8, j = i & 255u;
    U8Buf b = U8Buf(row + uint64_t(sb) * 176ul);
    uint w0 = uint(b.v[0]) | (uint(b.v[1]) << 8) | (uint(b.v[2]) << 16) | (uint(b.v[3]) << 24);
    vec2 dm = unpackHalf2x16(w0);
    uint sc[3];
    [[unroll]] for (uint k = 0u; k < 3u; k++) {
        uint o = 4u + 4u * k;
        sc[k] = uint(b.v[o]) | (uint(b.v[o + 1u]) << 8) | (uint(b.v[o + 2u]) << 16) | (uint(b.v[o + 3u]) << 24);
    }
    uint P = j >> 6, hf = (j >> 5) & 1u, l = j & 31u;
    uint qs = uint(b.v[48u + 32u * P + l]), qh = uint(b.v[16u + l]);
    uint q = (hf == 0u ? (qs & 15u) : (qs >> 4)) | (((qh >> (2u * P + hf)) & 1u) << 4);
    uvec2 sm = scale_min_k4(2u * P + hf, sc);
    precise float d1 = dm.x * float(sm.x);
    precise float m1 = dm.y * float(sm.y);
    precise float y = d1 * float(q) - m1;
    return y;
}
// MAD-FWSP: AQ (MFAQ) embedding row decoder, same layout as embed_aq.comp:
// [codes: 2048*bits/8 B][scales: groups x bf16][biases: groups x bf16], value = scale*q + bias.
uint mtp_bytes(uint64_t a, uint n) {
    U8Buf b = U8Buf(a);
    uint v = 0;
    [[unroll]] for (uint i = 0; i < n; i++) v |= uint(b.v[i]) << (8u * i);
    return v;
}
float emb_aq(uint64_t row, uint i, uint row_bytes, uint bits) {
    uint wbytes = 2048u * bits / 8u;
    uint groups = (row_bytes - wbytes) / 4u;
    uint g = i / (2048u / groups);
    uint sb = mtp_bytes(row + wbytes + 2u * g, 2);
    uint bb = mtp_bytes(row + wbytes + 4u * groups + 2u * g, 2);
    float s = uintBitsToFloat(sb << 16);
    float b = uintBitsToFloat(bb << 16);
    float q;
    if (bits == 8u) {
        q = float(mtp_bytes(row + i, 1));
    } else if (bits == 4u) {
        uint w = mtp_bytes(row + 4u * (i / 8u), 4);
        q = float((w >> (4u * (i % 8u))) & 15u);
    } else {
        uint w = mtp_bytes(row + 4u * (i / 16u), 4);
        q = float((w >> (2u * (i % 16u))) & 3u);
    }
    return s * q + b;
}
// emb_bits: 0 = Q5_K (rows of 1408 B), else AQ bits (2/4/8) with rows of row_bytes.
float emb_val(uint64_t row, uint i, uint row_bytes, uint emb_bits) {
    return emb_bits != 0u ? emb_aq(row, i, row_bytes, emb_bits) : q5k(row, i);
}
// MAD-FWSP fault guard: the token id may come from the step buffer or the previous draft's sampler
// output, neither is trusted; an out-of-range id decodes row 0 instead of reading out of bounds
// (a garbage draft is rejected by verification, an out-of-bounds read resets the card).
uint emb_tok(uint raw, uint rows) {
    return raw < rows ? raw : 0u;
}

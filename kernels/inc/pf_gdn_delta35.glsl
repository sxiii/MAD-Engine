// Prefill GDN delta rule of the `qwen35` dense path (TODO AR2): `pf_gdn_delta.glsl` at the AREX-2
// geometry — rank 48, 48 value heads, 10240-float conv-output tokens, 6144-float outputs. The
// tokens of a chunk in sequence on the state in registers, same formula as `gdn_delta.comp`.
// Grid (4, heads): y = value head j, x = block of 32 rows; 4 waves × 8 rows, a row = 32 lanes ×
// vec4. Each row of the state is read once, updated n times and written once.
//   beta = sigmoid(ba[j]);  decay = exp(softplus(ba[rank + j] + dt_bias[j]) · a[j])
//   s = decay · S_r;  d = (v_r − s·k) · beta;  S_r = s + k d;  o_r = (S_r · q) / sqrt(128)
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 128) in;
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4Buf { vec4 v[]; };
layout(push_constant, scalar) uniform P {
    V4Buf s;        // f32[48 × 128 × 128]
    V4Buf qkv;      // f32[T][qs × 4]: conv output q | k | v
    F32Buf ba;      // f32[T][ba_stride]
    F32Buf dt_bias; // f32[48]
    F32Buf a;       // f32[48]
    F32Buf o;       // out f32[T][os × 4], 16-byte aligned
    uint n;         // tokens that advance the state
    uint ba_stride;
    uint n_all;     // tokens of the chunk: o of the padding n .. n_all is zeroed
    uint rank;      // the alpha logits stand at ba[ba_stride · t + rank + j] (48)
    uint qs;        // vec4 per conv-output token (2560 = 10240 floats)
    uint os;        // vec4 per output token (1536 = 6144 floats)
    uint pad;
} p;
void main() {
    uint j = gl_WorkGroupID.y, h = j % 16u, lane = gl_SubgroupInvocationID;
    uint r0 = gl_WorkGroupID.x * 32u + gl_SubgroupID * 8u;
    uint idx0 = (j * 128u + r0) * 32u + lane;
    vec4 s[8];
    [[unroll]] for (uint rr = 0u; rr < 8u; rr++) s[rr] = p.s.v[idx0 + 32u * rr];
    // v stands behind the q | k block (4096 floats) of every conv-output token; the same lookahead
    // schedule as `pf_gdn_delta.glsl`: token t + 1's inputs load while token t computes.
    V4Buf vv = V4Buf(uint64_t(p.qkv) + 4096u * 4u);
    V4Buf ov = V4Buf(uint64_t(p.o));
    uint vo = (j * 128u + r0) / 4u;
    #define LOAD(t) \
        nb = p.ba.v[p.ba_stride * (t) + j]; \
        na = p.ba.v[p.ba_stride * (t) + p.rank + j]; \
        nq = p.qkv.v[p.qs * (t) + h * 32u + lane]; \
        nk = p.qkv.v[p.qs * (t) + 512u + h * 32u + lane]; \
        nv0 = vv.v[p.qs * (t) + vo]; \
        nv1 = vv.v[p.qs * (t) + vo + 1u];
    float nb, na, dtb = p.dt_bias.v[j], aj = p.a.v[j];
    vec4 nq, nk, nv0, nv1;
    LOAD(0u)
    for (uint t = 0u; t < p.n; t++) {
        float cb = nb, ca = na;
        vec4 q = nq, k = nk;
        float v[8] = float[8](nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w);
        uint tn = min(t + 1u, p.n - 1u);
        LOAD(tn)
        float beta = 1.0 / (1.0 + exp(-cb));
        float sx = ca + dtb;
        float sp = sx > 20.0 ? sx : log(1.0 + exp(sx));
        float decay = exp(sp * aj);
        float ov8[8];
        [[unroll]] for (uint rr = 0u; rr < 8u; rr++) {
            vec4 x = s[rr] * decay;
            float kv = subgroupAdd(dot(x, k));
            float d = (v[rr] - kv) * beta;
            x += k * d;
            s[rr] = x;
            ov8[rr] = subgroupAdd(dot(x, q)) * (1.0 / sqrt(128.0));
        }
        if (lane == 0u) {
            ov.v[p.os * t + vo] = vec4(ov8[0], ov8[1], ov8[2], ov8[3]);
            ov.v[p.os * t + vo + 1u] = vec4(ov8[4], ov8[5], ov8[6], ov8[7]);
        }
    }
    [[unroll]] for (uint rr = 0u; rr < 8u; rr++) p.s.v[idx0 + 32u * rr] = s[rr];
    if (lane == 0u) {
        for (uint t = p.n; t < p.n_all; t++) {
            ov.v[p.os * t + vo] = vec4(0.0);
            ov.v[p.os * t + vo + 1u] = vec4(0.0);
        }
    }
}
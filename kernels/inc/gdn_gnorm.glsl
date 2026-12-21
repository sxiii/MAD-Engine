// GDN gated RMS norm per value head: y = rms_norm(o_j, eps) · gamma · sigmoid(z). 32 workgroups × 128 threads.
// Verify window (TODO 6.3): grid y = column; o / y [col][4096], z of column c at z + c · zs floats.
// If st_qkv != 0 the threads also copy this window's delta-rule inputs (qkv [col][8192], ba [col][64]) to
// the layer's store for the next window's lazy commit (gdn_delta_win.comp has finished reading the old ones).
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#ifdef TUNE_GNORM
// Each consecutive set of four wave32 subgroups normalizes one head.
layout(local_size_x_id = 0) in;
layout(constant_id = 0) const uint WG = 128u;
#else
layout(local_size_x = 128) in;
#endif
layout(push_constant, scalar) uniform P {
    F32Buf o;      // f32[4096]
    F32Buf z;      // f32[4096]
    F32Buf gamma;  // f32[128]
    F32Buf y;      // f32[4096]
    float eps;
    uint zs;
    F32Buf qkv;
    F32Buf ba;
    F32Buf st_qkv;
    F32Buf st_ba;
    // qwen35 dense (TODO AR2): the o / y floats per column (4096 for the defaults, 6144 for
    // AREX-2). The step's single column ignores it.
    uint os;
} p;
#ifdef TUNE_GNORM
shared float part[WG / 32u];
#define DIM (k & 127u)
#else
shared float part[4];
#define DIM gl_LocalInvocationIndex
#endif
// qwen35moe (TODO QM3): 1 = the output gate is silu(z) = z · sigmoid(z) instead of sigmoid(z).
layout(constant_id = 1) const uint SILU = 0;
void main() {
    uint k = gl_GlobalInvocationID.x, col = gl_WorkGroupID.y;
    float v = p.o.v[p.os * col + k];
    float ss = subgroupAdd(v * v);
    if (subgroupElect()) part[gl_SubgroupID] = ss;
    barrier();
#ifdef TUNE_GNORM
    uint base = gl_SubgroupID & ~3u;
    float tot = part[base] + part[base + 1u] + part[base + 2u] + part[base + 3u];
#else
    float tot = part[0] + part[1] + part[2] + part[3];
#endif
    float sc = 1.0 / sqrt(tot / 128.0 + p.eps);
    float zz = p.z.v[p.zs * col + k];
    float gate = SILU != 0u ? zz / (1.0 + exp(-zz)) : 1.0 / (1.0 + exp(-zz));
    p.y.v[p.os * col + k] = v * sc * p.gamma.v[DIM] * gate;
    if (uint64_t(p.st_qkv) != 0ul) {
        p.st_qkv.v[8192u * col + k] = p.qkv.v[8192u * col + k];
        p.st_qkv.v[8192u * col + 4096u + k] = p.qkv.v[8192u * col + 4096u + k];
        if (k < 64u) p.st_ba.v[64u * col + k] = p.ba.v[64u * col + k];
    }
}

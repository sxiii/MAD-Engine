// MoE routing for one token: softmax over 256 router logits, top-8 (largest logit first, lower index on
// ties; softmax is monotonic so this is the order of the probabilities), weights = p / max(sum p_sel, 2^-14).
// One workgroup of 256 threads (8 waves), thread i = expert i. Workgroup c handles column c of a verify
// window (TODO 6.3): logits [c][256], ids [c][8], wts [c][8], columns back to back.
// `k` (MAD_MOE_K, 1..=8, default 8): ranks >= k are NOT routed — sentinel ids and zero weights
// renormalised over the first k, so the routed kernels read fewer expert bytes. Consumers must drop
// sentinel slots explicitly (the mvr/lora kernels check e >= 256 before collect_slots, which would
// otherwise match a sentinel against itself and read row 0xFFFFFFFF); the host heat/distinct helpers
// skip ids outside 0..255. A measurement knob, not a shipping configuration: k < 8 changes the model
// (and the MTP head's acceptance). k = 8 is byte-for-byte old.
#include "common.glsl"
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    F32Buf logits; // f32[256]
    U32Buf ids;    // u32[8] selected experts, best first
    F32Buf wts;    // f32[8] normalised weights
    uint k;        // routed-expert count in effect (1..=8)
} p;
shared float red[8];
shared uint redu[8];
shared float psel[8];
float group_max(float v) {
    v = subgroupMax(v);
    barrier();
    if (subgroupElect()) red[gl_SubgroupID] = v;
    barrier();
    float m = red[0];
    for (uint i = 1u; i < 8u; i++) m = max(m, red[i]);
    return m;
}
float group_sum(float v) {
    v = subgroupAdd(v);
    barrier();
    if (subgroupElect()) red[gl_SubgroupID] = v;
    barrier();
    float s = 0.0;
    for (uint i = 0u; i < 8u; i++) s += red[i];
    return s;
}
uint group_min_u(uint v) {
    v = subgroupMin(v);
    barrier();
    if (subgroupElect()) redu[gl_SubgroupID] = v;
    barrier();
    uint m = redu[0];
    for (uint i = 1u; i < 8u; i++) m = min(m, redu[i]);
    return m;
}
#ifdef TUNE_ROUTE
#include "route_candidates.glsl"
#endif
void main() {
    uint i = gl_LocalInvocationIndex;
    uint c = gl_WorkGroupID.x;
    float l = p.logits.v[256u * c + i];
    float mx = group_max(l);
    float e = exp(l - mx);
    float s = group_sum(e);
    float pr = e / s;
#ifdef TUNE_ROUTE
    choose(i, c, l, pr);
#else
    bool taken = false;
    for (uint n = 0u; n < 8u; n++) {
        float v = taken ? -1.0 / 0.0 : l;
        float m = group_max(v);
        uint who = group_min_u(v == m && !taken ? i : 0xffffffffu);
        if (i == who) {
            taken = true;
            p.ids.v[8u * c + n] = i;
            psel[n] = pr;
        }
    }
#endif
    barrier();
    if (i < 8u) {
        if (i >= p.k) p.ids.v[8u * c + i] = 0xffffffffu;
        float sum = 0.0;
        for (uint n = 0u; n < p.k; n++) sum += psel[n];
        p.wts.v[8u * c + i] = (i < p.k) ? psel[i] / max(sum, 6.1035156e-5) : 0.0;
    }
}

// MetalFX Multi Frame Generation. MIT License, see LICENSE.

#include <metal_stdlib>
using namespace metal;

struct Projection {
    float2 scale, jitter;
    float phase;
    uint reversed;
};

vertex float4 triangle(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
}

// Motion in input pixels, and depth on its own. The visibility tests need only
// depth, so they fetch two bytes. A negative depth marks an unusable vector.
// Both are attachments: Metal cannot compress a texture with shader writes.
struct Field {
    half2 motion [[color(0)]];
    half depth [[color(1)]];
};

// Store both owners on the input grid. Use the actual input resolution to
// convert MetalFX pixel motion to UVs, even when the colour is upscaled.
template <typename D> inline Field projectSamples(texture2d<float, access::read> motion,
                    D depth, device atomic_uint *owners, constant Projection &p, uint2 xy, uint2 size) {
    float2 v = motion.read(xy).xy * p.scale;
    float z = float4(depth.read(xy)).r;
    if (!p.reversed) z = 1 - z;
    if (!(all(abs(v) < float2(size)) && z >= 0 && z <= 1)) return {0, -1};
    // A positive half sorts by its representation. Nearest depth wins at
    // crossings, even when a narrow object lies between both silhouettes.
    uint key = (uint(as_type<ushort>(half(z))) >> 3) << 21;
    key |= xy.y * size.x + xy.x + 1;
    for (uint side = 0; side < 2; ++side) {
        float t = side ? p.phase : 1 - p.phase;
        uint2 dst = uint2(int2(xy) + int2(floor(0.5f + v * t - p.jitter)));
        // Both phases of a cell are adjacent, resolve always reads the pair.
        if (all(dst < size))
            atomic_fetch_max_explicit(owners + (dst.y * size.x + dst.x) * 2 + side,
                                      key, memory_order_relaxed);
    }
    return {half2(v), half(z)};
}

fragment Field project(float4 position [[position]],
                    texture2d<float, access::read> motion [[texture(0)]],
                    texture2d<float, access::read> depth [[texture(1)]],
                    device atomic_uint *owners [[buffer(0)]],
                    constant Projection &p [[buffer(1)]], constant uint2 &size [[buffer(2)]]) {
    return projectSamples(motion, depth, owners, p, uint2(position.xy), size);
}

fragment Field projectDepth(float4 position [[position]],
                    texture2d<float, access::read> motion [[texture(0)]],
                    depth2d<float, access::read> depth [[texture(1)]],
                    device atomic_uint *owners [[buffer(0)]],
                    constant Projection &p [[buffer(1)]], constant uint2 &size [[buffer(2)]]) {
    return projectSamples(motion, depth, owners, p, uint2(position.xy), size);
}

constexpr sampler linearUV(coord::normalized, filter::linear, address::clamp_to_edge);
constexpr sampler nearestUV(coord::normalized, filter::nearest, address::clamp_to_edge);
inline bool inside(float2 uv) { return all(uv >= 0) && all(uv < 1); }
inline bool sameLayer(half a, half b) { return abs(a-b) <= max(0.00006h, max(a,b) * 0.18h); }

struct Resolve {
    float2 jitter, lastJitter;
    float phase;
    uint ui;
};

struct Inputs {
    texture2d<half> old [[texture(0)]], now [[texture(1)]];
    texture2d<half, access::read> mid [[texture(2)]], raw [[texture(3)]], ui [[texture(4)]];
    texture2d<half> motion [[texture(5)]], depth [[texture(6)]];
    texture2d<half> lastMotion [[texture(7)]], lastDepth [[texture(8)]];
};

inline half4 reconstruct(float2 uv, uint2 xy, float t, uint owner, uint2 size, float2 inv,
                         constant Resolve &p, thread const Inputs &in) {
    // At disocclusions the previous surface may be the only sample of a
    // background. Use the farther endpoint to seed a missing projection.
    half2 motion;
    half z;
    if (owner) {
        uint index = (owner & 0x1fffffu) - 1;
        uint2 from(index % size.x, index / size.x);
        motion = in.motion.read(from).xy;
        z = in.depth.read(from).x;
    } else {
        float2 here = uv + inv * p.jitter, before = uv + inv * p.lastJitter;
        z = max(in.depth.sample(nearestUV, here).x, 0.h);
        half h = max(in.lastDepth.sample(nearestUV, before).x, 0.h);
        if (h < z) { z = h; motion = in.lastMotion.sample(nearestUV, before).xy; }
        else motion = in.motion.sample(nearestUV, here).xy;
    }
    float2 v = float2(motion) * inv;
    float2 a = uv + t*v, b = uv - (1-t)*v;
    half prev = in.lastDepth.sample(nearestUV, a + inv * p.lastJitter).x;
    half cur = in.depth.sample(nearestUV, b + inv * p.jitter).x;
    bool fromA = inside(a) && prev >= 0 && sameLayer(prev, z);
    bool fromB = inside(b) && cur >= 0 && sameLayer(cur, z);
    // A zero in w indicates that the MetalFX midpoint already includes
    // the UI. Never composite a translucent pixel twice on a fallback.
    if (!fromA && !fromB) return half4(in.mid.read(xy).rgb,0);
    half3 left = in.old.sample(linearUV, a).rgb, right = in.now.sample(linearUV, b).rgb;
    if (fromA != fromB) return half4(fromA ? left : right,1);
    // Bias conflicting samples towards the closer time. Never sample a
    // neighbouring HUD pixel to recover detail from a MetalFX midpoint.
    half3 gap = abs(left-right);
    half disagree = smoothstep(0.055h, 0.32h, max(max(gap.r,gap.g),gap.b));
    return half4(mix(left, right, mix(half(t), half(t > .5f), disagree)),1);
}

// The clean midpoint is kept with the pair: red and green in their own target,
// blue in the unused alpha of the early phase. All bits survive, in HDR too.
struct Pair {
    half4 early [[color(0)]], late [[color(1)]];
    half2 clean [[color(2)]];
};

fragment Pair resolve(float4 position [[position]], Inputs in,
                    device const uint2 *owners [[buffer(0)]], constant Resolve &p [[buffer(1)]]) {
    uint2 xy = uint2(position.xy);
    float2 uv = position.xy / float2(in.mid.get_width(), in.mid.get_height());
    uint2 size(in.motion.get_width(), in.motion.get_height());
    uint2 cell = uint2(uv * float2(size));
    uint2 owner = owners[cell.y * size.x + cell.x];
    float2 inv = 1.0f / float2(size);
    half4 a = reconstruct(uv, xy, p.phase, owner.x, size, inv, p, in);
    half4 b = reconstruct(uv, xy, 1-p.phase, owner.y, size, inv, p, in);
    if (p.ui) {
        half4 overlay = in.ui.read(xy);
        if (a.w) a.rgb = a.rgb * (1-overlay.a) + overlay.rgb;
        if (b.w) b.rgb = b.rgb * (1-overlay.a) + overlay.rgb;
    }
    half3 clean = in.raw.read(xy).rgb;
    return {half4(a.rgb,clean.b), half4(b.rgb,1), clean.rg};
}

// One-step differences across the scene can come from SDR dithering after
// MetalFX. Copying all of them as HUD would repeat the midpoint in both inserts.
// Count small changes and how many of those affect several channels at once.
inline uint2 ditherVotes(half3 delta) {
    bool3 changed = delta != 0.h;
    bool tiny = any(changed) && all(delta < 1.5h / 255.h);
    return uint2(tiny, tiny && any(changed & changed.yzx));
}

fragment half4 composite(float4 position [[position]],
                        texture2d<half, access::read> phase [[texture(0)]],
                        texture2d<half, access::read> base [[texture(1)]],
                        texture2d<half, access::read> final [[texture(2)]],
                        texture2d<half, access::write> late [[texture(3)]],
                        constant uint &sdr [[buffer(0)]]) {
    uint2 xy = uint2(position.xy);
    half4 overlay = final.read(xy), early = phase.read(xy);
    half3 clean = half3(base.read(xy).rg, early.a);
    bool hud = any(clean != overlay.rgb);
    if (sdr) {
        uint2 votes = ditherVotes(abs(overlay.rgb - clean));
#if MFG_SIMD_REDUCTIONS
        uint2 total = simd_sum(votes);
#else
        // Apple5/6 support quad shuffles. Each lane checks one pixel of
        // each 2x2 quad in an 8x4 tile, then shares its counts with the others.
        uint2 origin = xy & ~uint2(7, 3);
        uint2 end = min(origin + uint2(8, 4), uint2(final.get_width(), final.get_height()));
        uint2 total = 0;
        for (uint y = origin.y + (xy.y & 1); y < end.y; y += 2)
            for (uint x = origin.x + (xy.x & 1); x < end.x; x += 2) {
                uint2 p(x, y);
                half3 ref = half3(base.read(p).rg, phase.read(p).a);
                total += ditherVotes(abs(final.read(p).rgb - ref));
            }
        total += quad_shuffle_xor(total, 1);
        total += quad_shuffle_xor(total, 2);
#endif
        // Leave isolated one-step changes and all larger HUD changes intact.
        if (votes.x && total.x >= 8 && total.y) hud = false;
    }
    // The second phase already contains its reconstructed colour. Patch
    // only the HUD pixels while the app still owns the original midpoint.
    if (hud) {
        late.write(overlay,xy);
        return overlay;
    }
    return half4(early.rgb,1);
}

// For apps whose final HDR10 pass maps linear BT.709 to BT.2020, then to PQ.
// Apply it after reconstruction, including to the reference used to detect HUD.
// BT.2087 matrix and BT.2100 inverse EOTF. Keep the powers in float precision.
inline half3 hdr10(half3 rgb, float white) {
    float3 c = float3(rgb);
    float3 wide = float3(dot(c, float3(.627404f, .329283f, .043313f)),
                         dot(c, float3(.069097f, .919540f, .011363f)),
                         dot(c, float3(.016392f, .088013f, .895595f)));
    float3 l = pow(saturate(wide * (white / 10000.f)), 2610.f / 16384.f);
    return half3(pow((.8359375f + 18.8515625f*l) / (1.f + 18.6875f*l), 2523.f / 32.f));
}

struct HDRVertex {
    float4 position [[position]];
    float white [[flat]];
};

// Match the active paper white directly from the two versions of the same
// midpoint. It can change while the app runs. Sample away from the screen
// edges and use a majority vote over 10-nit steps from 100 to 500 nits.
// This runs on the three vertices of a single triangle, with no CPU readback.
vertex HDRVertex hdrTriangle(uint id [[vertex_id]],
                             texture2d<half, access::read> phase [[texture(0)]],
                             texture2d<half, access::read> base [[texture(1)]],
                             texture2d<half, access::read> final [[texture(2)]]) {
    uint2 size(final.get_width(), final.get_height());
    float white = 0;
    int votes = 0;
    for (uint i = 0; i < 16; ++i) {
        uint2 xy = (uint2(i % 4, i / 4) + 1) * size / 5;
        float3 rgb = float3(half3(base.read(xy).rg, phase.read(xy).a));
        float green = dot(rgb, float3(.069097f, .919540f, .011363f));
        float code = final.read(xy).g;
        if (green < .0001f || code <= 0 || code >= 1) continue;
        float p = pow(code, 32.f / 2523.f);
        float nits = 10000.f * pow(max(0.f, p - .8359375f) / (18.8515625f - 18.6875f*p), 16384.f / 2610.f);
        float estimate = round((nits/green) * .1f) * 10.f;
        if (estimate < 100 || estimate > 500) continue;
        if (!votes) white = estimate;
        votes += estimate == white ? 1 : -1;
    }
    return {float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1), votes ? white : 0};
}

// The app owns both the real frame and the midpoint. Convert only our
// two linear inserts. Larger differences in the final midpoint belong to the
// HUD or a fade. Keep those pixels verbatim at their final screen location.
fragment half4 hdrComposite(HDRVertex in [[stage_in]],
                            texture2d<half, access::read> phase [[texture(0)]],
                            texture2d<half, access::read> base [[texture(1)]],
                            texture2d<half, access::read> final [[texture(2)]],
                            texture2d<half, access::read_write> late [[texture(3)]]) {
    uint2 xy = uint2(in.position.xy);
    half4 overlay = final.read(xy), early = phase.read(xy);
    half3 clean = hdr10(half3(base.read(xy).rg, early.a), in.white);
    if (!in.white || any(abs(overlay.rgb - clean) > 1.h / 2048.h)) {
        late.write(overlay, xy);
        return overlay;
    }
    half3 last = late.read(xy).rgb;
    late.write(half4(hdr10(last, in.white), 1), xy);
    return half4(hdr10(early.rgb, in.white), 1);
}

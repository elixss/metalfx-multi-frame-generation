#include <metal_stdlib>
using namespace metal;

// A panning checkerboard, a ball, a slanted card and a thin post, each with its
// own motion. Everything is analytic, so any point in time can be rendered as
// ground truth for a generated frame.
struct Scene { float2 size; float time, step; };
struct Hit { float3 color; float depth; float2 speed; };

vertex float4 fullscreen(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
}
static Hit trace(float2 p, constant Scene &s) {
    float unit = s.size.y / 720;
    p /= unit;
    float width = s.size.x / unit, t = s.time;
    float2 pan(220, 0);
    float2 q = p + pan * t;
    float2 cell = floor(q / 60);
    Hit h = {mix(float3(.10,.13,.24), float3(.20,.32,.55), fmod(cell.x + cell.y, 2.f) == 0 ? 1 : 0), .1, -pan};
    float swing = 1.6;
    float2 center(width * .5 + width * .3 * sin(t * swing), 380 + 60 * cos(t * swing * 1.3));
    float2 centerSpeed(width * .3 * swing * cos(t * swing), -60 * swing * 1.3 * sin(t * swing * 1.3));
    float2 card(width * .5 - width * .28 * sin(t * 1.1), 250);
    float2 d = p - card;
    if (abs(d.x) + abs(d.y) * .5 < 120)
        h = {float3(.95, .45 + .2 * (fmod(floor(d.y / 16), 2.f)), .15), .4, float2(-width * .28 * 1.1 * cos(t * 1.1), 0)};
    d = p - center;
    if (length(d) < 90)
        h = {mix(float3(.1,.85,.75), float3(.95), step(0.f, sin(d.x * .13) * sin(d.y * .13))), .6, centerSpeed};
    float post = fmod(width * .15 + 420 * t, width);
    if (abs(p.x - post) < 4 && p.y > 90 && p.y < 640) h = {float3(1,.9,.2), .9, float2(420, 0)};
    h.speed *= unit;
    return h;
}
fragment float4 color(float4 pos [[position]], constant Scene &s [[buffer(0)]]) {
    return float4(trace(pos.xy, s).color, 1);
}
// Half resolution, like the input of a MetalFX upscaler. Motion points from the
// current position to the previous one, in pixels of this smaller target.
struct Guides { float depth [[color(0)]]; float2 motion [[color(1)]]; };
fragment Guides guides(float4 pos [[position]], constant Scene &s [[buffer(0)]]) {
    Hit h = trace(pos.xy * 2, s);
    return {h.depth, -h.speed * s.step * .5};
}
// Drawn over the finished image in the lower left corner. It must not move.
fragment float4 hud(float4 pos [[position]], constant uint &factor [[buffer(0)]]) {
    float2 p = pos.xy - 24;
    int bar = int(p.x) / 44;
    if (p.x < 0 || p.y < 0 || p.y > 44 || p.x > 176 || int(p.x) % 44 > 34) discard_fragment();
    return bar < int(factor) ? float4(.2,1,.6,1) : float4(.12,.14,.16,1);
}

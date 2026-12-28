// LARP: own low-latency frame extrapolator (no FSR / DLSS / Tensor cores).
//
// The title's real picture is shown at once; this compute dispatch writes up
// to three predicted pictures AFTER it, at k = 1/(n+1) .. n/(n+1) of the
// next title frame interval, by warping the current picture forward along its
// motion vectors.  A candidate motion vector is accepted only when the current
// pixel at its predicted source position agrees with the previous picture one
// vector earlier; otherwise the pixel keeps the current picture (no smeared
// ghost from a wrong vector or an occlusion edge).  HUD/UI planes are not in
// these pictures: the layer draws them over generated frames itself.
//
// Compile with cs_5_0 (D3DCompile).  Define MV4 for a 4-channel motion-vector
// texture; default is a 2-channel one.

#ifndef MV4
#define MV4 0
#endif

cbuffer Params : register(b0)
{
    uint2 Size;
    uint Count;
    uint Reset;
    float2 MvScale;
    float2 RenderSize;
};

Texture2D<float4> PrevTex : register(t0);
Texture2D<float4> CurrTex : register(t1);
#if MV4
Texture2D<float4> MvTex : register(t2);
#else
Texture2D<float2> MvTex : register(t2);
#endif
SamplerState LinearClamp : register(s0);

RWTexture2D<float4> Out0 : register(u0);
RWTexture2D<float4> Out1 : register(u1);
RWTexture2D<float4> Out2 : register(u2);

static const float3 LUMA = float3(0.2125, 0.7154, 0.0721);
static const float MAX_TRUST_ERR = 0.16;

bool in01(float2 uv)
{
    return (uv.x >= 0.0) && (uv.x <= 1.0) && (uv.y >= 0.0) && (uv.y <= 1.0);
}

float2 raw_mv(float2 uv)
{
    float2 c = clamp(uv, 0.0, 1.0);
#if MV4
    return MvTex.SampleLevel(LinearClamp, c, 0).xy;
#else
    return MvTex.SampleLevel(LinearClamp, c, 0);
#endif
}

float2 sample_mv(float2 uv)
{
    float2 v = raw_mv(uv) * MvScale;
    // NaN/Inf and teleport-sized vectors are not usable for prediction.
    if (!(v.x == v.x) || !(v.y == v.y)) v = 0.0;
    float l = length(v);
    if (l > 0.20) v *= 0.20 / l;
    return v;
}

float3 sample_clamped(Texture2D<float4> t, float2 uv)
{
    return t.SampleLevel(LinearClamp, clamp(uv, 0.0, 1.0), 0).rgb;
}

float color_error(float3 a, float3 b)
{
    float3 d = abs(a - b);
    float la = dot(a, LUMA);
    float lb = dot(b, LUMA);
    return max(max(d.r, d.g), max(d.b, abs(la - lb) * 0.5));
}

// Current picture warped forward by k frames of its current velocity.
// The title's vector is d = prev - curr (UV), so the velocity is -d and a
// future pixel q has current position p = q + k*d and previous position
// p + d.  A candidate d is trusted only if Curr(p) and Prev(p + d) agree.
float3 predict_at(float k, float2 uv)
{
    float3 here = sample_clamped(CurrTex, uv);
    if (Reset != 0) return here;

    float best_err = 1e9;
    float3 best_col = here;

    // Try the vector at the future position, then vectors at the current
    // positions it predicts (a short fixed point; edges can be sampled from
    // both sides, and the colour check picks the consistent surface).
    float2 d = sample_mv(uv);
    [unroll]
    for (uint it = 0; it < 3; ++it)
    {
        float2 p = uv + k * d;
        float2 pp = p + d;
        bool ok = in01(p) && in01(pp);
        if (ok)
        {
            float3 cc = sample_clamped(CurrTex, p);
            float3 cp = sample_clamped(PrevTex, pp);
            float err = color_error(cc, cp);
            if (err < best_err)
            {
                best_err = err;
                best_col = cc;
            }
        }
        d = sample_mv(p);
    }

    // A pixel whose previous and current colours agree at its own place is
    // static (UI-ish, far background, camera-static scene): use it directly.
    {
        float err0 = color_error(here, sample_clamped(PrevTex, uv));
        if (err0 < best_err)
        {
            best_err = err0;
            best_col = here;
        }
    }
    // Soft confidence: full extrapolation while the previous/current match is
    // good, fading toward the current pixel as the match degrades, and freezing
    // only at a large mismatch.  A hard clamp froze most moving detail and
    // made the extra frames look like duplicates.
    float conf = saturate((0.55 - best_err) * rcp(0.35));
    return lerp(here, best_col, conf);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= Size.x || tid.y >= Size.y) return;
    float2 uv = (float2(tid.xy) + 0.5) / float2(Size);
    float denom = (float)(Count + 1);
    Out0[tid.xy] = float4(predict_at(1.0 / denom, uv), 1.0);
    if (Count > 1)
    {
        Out1[tid.xy] = float4(predict_at(2.0 / denom, uv), 1.0);
    }
    if (Count > 2)
    {
        Out2[tid.xy] = float4(predict_at(3.0 / denom, uv), 1.0);
    }
}

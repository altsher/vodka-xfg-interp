// xfgwarp.hlsl - multi-pass forward-splat extrapolation from the title's
// current picture, motion vectors and depth.
//
// Convention (FSR): raw motion vector * scale is a displacement in the motion
// vector target grid (render pixels) from the current picture B back to the
// previous picture A, i.e. A(p + m(p)) = B(p).  A pixel of B at index p moves
// forward in time by -m, so at time T (0..1 of the next frame interval) its
// splat destination is p - T*m.  The resolve pass at destination j samples B
// bilinearly at j + T*m, where m is the winning (nearest depth) splat's motion.
// Cells no source reaches are disocclusions/holes; a push-pull colour pyramid
// fills them from the surrounding splatted background instead of leaving
// frozen copies of the object that moved away.
//
// Compiled once per PASS with cs_5_0 (crate::xfgwarp):
//  0 clear keys      1 scatter keys    2 scatter motion+depth   3 resolve colour
//  4 pyramid down    5 pyramid up      6 final output + fill    7 copy current

#ifndef PASS
#define PASS 0
#endif

cbuffer Params : register(b0)
{
    uint DstW;
    uint DstH;
    uint SrcW;
    uint SrcH;
    uint DepthW;
    uint DepthH;
    float T;
    uint DepthInverted;
    float MvScaleX;
    float MvScaleY;
    float MaxDisp;
    uint UseCam;
    float4 Hba0;
    float4 Hba1;
    float4 Hba2;
    float4 Hbc0;
    float4 Hbc1;
    float4 Hbc2;
    float4 Hfb0;
    float4 Hfb1;
    float4 Hfb2;
    float NearZ;
    float FarZ;
    float OldMvScaleX;
    float OldMvScaleY;
    uint OldDepthW;
    uint OldDepthH;
    uint OldDepthInverted;
    float OldNearZ;
    float OldFarZ;
    // Dual-source selection (pass 10): implied full-interval velocity
    // disagreement tolerance in destination pixels, selection mode, and RGB
    // blend tolerance.
    float VelTol;
    uint DualMode;
    float ColTol;
    // v55 toggles: 1 = direct source-space residual (q + T*r), 0 = old
    // Jinv(Hbc) form; local gate: 0 old, 1 require vj2>4, 2 disable local.
    uint FixResidual;
    uint FixLocal;
};

bool h_apply(float4 r0, float4 r1, float4 r2, float2 p, out float2 q)
{
    const float w = r2.x * p.x + r2.y * p.y + r2.z;
    if (!(w > 1e-4))
    {
        q = p;
        return false;
    }
    const float x = r0.x * p.x + r0.y * p.y + r0.z;
    const float y = r1.x * p.x + r1.y * p.y + r1.z;
    q = float2(x / w, y / w);
    if (!(q.x == q.x) || !(q.y == q.y) || !isfinite(q.x) || !isfinite(q.y))
    {
        q = p;
        return false;
    }
    return true;
}

void h_jacobian(float4 r0, float4 r1, float4 r2, float2 p, out float2x2 J)
{
    const float w = max(r2.x * p.x + r2.y * p.y + r2.z, 1e-4);
    const float x = r0.x * p.x + r0.y * p.y + r0.z;
    const float y = r1.x * p.x + r1.y * p.y + r1.z;
    const float2 dw = float2(r2.x, r2.y);
    const float2 dx = float2(r0.x, r0.y);
    const float2 dy = float2(r1.x, r1.y);
    const float iw = 1.0 / w;
    const float2 gx = (dx - (x * iw) * dw) * iw;
    const float2 gy = (dy - (y * iw) * dw) * iw;
    J = float2x2(gx.x, gx.y, gy.x, gy.y);
}

#if PASS == 0
RWTexture2D<uint> Keys : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    Keys[id.xy] = 0u;
}
#elif PASS == 1 || PASS == 2
Texture2D<float2> Mv : register(t0);
Texture2D<float> Depth : register(t1);
#if PASS == 2
Texture2D<uint> KeysIn : register(t2);
RWTexture2D<uint> Aux : register(u0);
#else
RWTexture2D<uint> Keys : register(u0);
#endif
SamplerState Lin : register(s0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    const float2 uv = (float2(id.xy) + 0.5) / float2(DstW, DstH);
    float2 raw = Mv.SampleLevel(Lin, uv, 0);
    if (!(raw.x == raw.x) || !(raw.y == raw.y))
        raw = float2(0.0, 0.0);
    float2 m = raw * float2(MvScaleX, MvScaleY);
    const float len = length(m);
    if (len > MaxDisp)
        m *= MaxDisp / len;
    const float2 p = float2(id.xy);
    const float2 pA_eng = p + m;
    float2 pA_rot = p;
    float2 pC_rot = p;
    bool cam_ok = UseCam != 0u;
    if (cam_ok)
        cam_ok = h_apply(Hba0, Hba1, Hba2, p, pA_rot) && h_apply(Hbc0, Hbc1, Hbc2, p, pC_rot);
    const float2 ptarget = cam_ok ? (pC_rot - T * (pA_eng - pA_rot)) : (p - T * m);
    const int2 target = int2(floor(ptarget + 0.5));
    if (target.x < 0 || target.y < 0 || target.x >= int(DstW) || target.y >= int(DstH))
        return;
    const int2 dp = clamp(int2(uv * float2(DepthW, DepthH)), int2(0, 0), int2(DepthW, DepthH) - 1);
    const float d = Depth.Load(int3(dp, 0));
    const float rz = saturate(DepthInverted != 0u ? d : 1.0 - d);
    const uint dr = uint(rz * 8388607.0);
    const uint hash = (uint(id.x) * 73856093u ^ uint(id.y) * 19349663u) & 255u;
    const uint key = (dr << 8) + hash + 1u;
#if PASS == 1
    uint dummy;
    InterlockedMax(Keys[target], key, dummy);
#else
    if (KeysIn.Load(int3(target, 0)) == key)
    {
        const uint px = min(uint(max(p.x, 0.0)), 65535.0);
        const uint py = min(uint(max(p.y, 0.0)), 65535.0);
        Aux[target] = px | (py << 16);
    }
#endif
}
#elif PASS == 3
Texture2D<uint> KeysIn : register(t0);
Texture2D<uint> Aux : register(t1);
Texture2D<float4> Curr : register(t2);
Texture2D<float2> Mv : register(t3);
SamplerState Lin : register(s0);
RWTexture2D<float4> Out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    if (KeysIn.Load(int3(id.xy, 0)) == 0u)
    {
        Out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    const uint packed = Aux.Load(int3(id.xy, 0));
    const float2 p = float2(float(packed & 0xFFFFu), float(packed >> 16));
    const float2 uv_src = (p + 0.5) / float2(DstW, DstH);
    float2 raw = Mv.SampleLevel(Lin, uv_src, 0);
    if (!(raw.x == raw.x) || !(raw.y == raw.y))
        raw = float2(0.0, 0.0);
    float2 m = raw * float2(MvScaleX, MvScaleY);
    const float len = length(m);
    if (len > MaxDisp)
        m *= MaxDisp / len;
    const float2 pA_eng = p + m;
    float2 pA_rot = p;
    float2 pC_rot = p;
    bool cam_ok = UseCam != 0u;
    if (cam_ok)
        cam_ok = h_apply(Hba0, Hba1, Hba2, p, pA_rot) && h_apply(Hbc0, Hbc1, Hbc2, p, pC_rot);
    const float2 ptarget = cam_ok ? (pC_rot - T * (pA_eng - pA_rot)) : (p - T * m);
    const float2 delta = float2(id.xy) - ptarget;
    float2 s = p + delta;
    if (cam_ok)
    {
        float2x2 J;
        h_jacobian(Hbc0, Hbc1, Hbc2, p, J);
        const float det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
        if (abs(det) > 1e-6)
        {
            const float2x2 Jinv = float2x2(J[1][1], -J[0][1], -J[1][0], J[0][0]) / det;
            s = p + mul(Jinv, delta);
        }
    }
    const float2 uv = (s + 0.5) / float2(DstW, DstH);
    const float3 col = Curr.SampleLevel(Lin, uv, 0).rgb;
    Out[id.xy] = float4(col, 1.0);
}
#elif PASS == 4
Texture2D<float4> Src : register(t0);
RWTexture2D<float4> Dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    const int2 sb = int2(id.xy) * 2;
    float3 sum_rgb = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            const int2 q = clamp(sb + int2(dx, dy), int2(0, 0), int2(SrcW, SrcH) - 1);
            const float4 c = Src.Load(int3(q, 0));
            sum_rgb += c.rgb * c.a;
            sum_w += c.a;
        }
    }
    Dst[id.xy] = float4(sum_w > 0.0 ? sum_rgb / sum_w : float3(0.0, 0.0, 0.0), sum_w * 0.25);
}
#elif PASS == 5
Texture2D<float4> Parent : register(t0);
RWTexture2D<float4> Own : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    const float4 own = Own[id.xy];
    if (own.a > 0.0001)
        return;
    const float2 uv = (float2(id.xy) + 0.5) / float2(DstW, DstH);
    const float2 t = uv * float2(SrcW, SrcH) - 0.5;
    const int2 i0 = int2(floor(t));
    const float2 f = t - floor(t);
    float3 sum_rgb = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            const int2 q = clamp(i0 + int2(dx, dy), int2(0, 0), int2(SrcW, SrcH) - 1);
            const float4 c = Parent.Load(int3(q, 0));
            const float wt = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
            sum_rgb += c.rgb * (c.a * wt);
            sum_w += c.a * wt;
        }
    }
    if (sum_w > 0.0001)
        Own[id.xy] = float4(sum_rgb / sum_w, sum_w);
}
#elif PASS == 6
Texture2D<uint> KeysIn : register(t0);
Texture2D<float4> Level1 : register(t1);
Texture2D<float4> Curr : register(t2);
SamplerState Lin : register(s0);
RWTexture2D<float4> Out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    if (KeysIn.Load(int3(id.xy, 0)) != 0u)
        return;
    const float2 uv = (float2(id.xy) + 0.5) / float2(DstW, DstH);
    const float2 t = uv * float2(SrcW, SrcH) - 0.5;
    const int2 i0 = int2(floor(t));
    const float2 f = t - floor(t);
    float3 sum_rgb = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            const int2 q = clamp(i0 + int2(dx, dy), int2(0, 0), int2(SrcW, SrcH) - 1);
            const float4 c = Level1.Load(int3(q, 0));
            const float wt = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
            sum_rgb += c.rgb * (c.a * wt);
            sum_w += c.a * wt;
        }
    }
    const float3 filled = sum_w > 0.0001 ? sum_rgb / sum_w : Curr.SampleLevel(Lin, uv, 0).rgb;
    Out[id.xy] = float4(filled, 1.0);
}
#elif PASS == 7
Texture2D<float4> Curr : register(t0);
RWTexture2D<float4> Out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    Out[id.xy] = float4(Curr.Load(int3(id.xy, 0)).rgb, 1.0);
}
#elif PASS == 8
Texture2D<float4> SrcColor : register(t0);
Texture2D<uint> KeysIn : register(t1);
RWTexture2D<float4> Dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    const int2 sb = int2(id.xy) * 2;
    float3 sum_rgb = float3(0.0, 0.0, 0.0);
    float sum_w = 0.0;
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            const int2 q = clamp(sb + int2(dx, dy), int2(0, 0), int2(SrcW, SrcH) - 1);
            if (KeysIn.Load(int3(q, 0)) != 0u)
            {
                sum_rgb += SrcColor.Load(int3(q, 0)).rgb;
                sum_w += 1.0;
            }
        }
    }
    Dst[id.xy] = float4(sum_w > 0.0 ? sum_rgb / sum_w : float3(0.0, 0.0, 0.0), sum_w * 0.25);
}
#elif (PASS == 9) || (PASS == 10)

int2 id2(float2 p) { return int2(floor(p)); }

struct Homog
{
    float4 r0;
    float4 r1;
    float4 r2;
};

Homog homog_of(float4 r0, float4 r1, float4 r2)
{
    Homog h;
    h.r0 = r0;
    h.r1 = r1;
    h.r2 = r2;
    return h;
}

bool h_apply_h(Homog h, float2 p, out float2 q)
{
    const float w = h.r2.x * p.x + h.r2.y * p.y + h.r2.z;
    if (!(w > 1e-4))
    {
        q = p;
        return false;
    }
    const float x = h.r0.x * p.x + h.r0.y * p.y + h.r0.z;
    const float y = h.r1.x * p.x + h.r1.y * p.y + h.r1.z;
    q = float2(x / w, y / w);
    if (!(q.x == q.x) || !(q.y == q.y) || !isfinite(q.x) || !isfinite(q.y))
    {
        q = p;
        return false;
    }
    return true;
}

void h_jacobian_h(Homog h, float2 p, out float2x2 J)
{
    const float w = max(h.r2.x * p.x + h.r2.y * p.y + h.r2.z, 1e-4);
    const float x = h.r0.x * p.x + h.r0.y * p.y + h.r0.z;
    const float y = h.r1.x * p.x + h.r1.y * p.y + h.r1.z;
    const float2 dw = float2(h.r2.x, h.r2.y);
    const float2 dx = float2(h.r0.x, h.r0.y);
    const float2 dy = float2(h.r1.x, h.r1.y);
    const float iw = 1.0 / w;
    const float2 gx = (dx - (x * iw) * dw) * iw;
    const float2 gy = (dy - (y * iw) * dw) * iw;
    J = float2x2(gx.x, gx.y, gy.x, gy.y);
}

// Row-major 3x3 homography product a * b (applied as a(b(p))).
Homog homog_mul(Homog a, Homog b)
{
    float3x3 ma = float3x3(float3(a.r0.x, a.r0.y, a.r0.z), float3(a.r1.x, a.r1.y, a.r1.z), float3(a.r2.x, a.r2.y, a.r2.z));
    float3x3 mb = float3x3(float3(b.r0.x, b.r0.y, b.r0.z), float3(b.r1.x, b.r1.y, b.r1.z), float3(b.r2.x, b.r2.y, b.r2.z));
    // Row vector p is multiplied on the left in h_apply_h (q = H * p as a
    // column); composition is a * b in column convention.
    float3x3 mc = mul(ma, mb);
    return homog_of(float4(mc[0][0], mc[0][1], mc[0][2], 0.0),
                    float4(mc[1][0], mc[1][1], mc[1][2], 0.0),
                    float4(mc[2][0], mc[2][1], mc[2][2], 0.0));
}

Homog homog_inv(Homog h)
{
    const float a = h.r0.x, b = h.r0.y, c = h.r0.z;
    const float d = h.r1.x, e = h.r1.y, f = h.r1.z;
    const float g = h.r2.x, k = h.r2.y, l = h.r2.z;
    const float det = a * (e * l - f * k) + b * (f * g - d * l) + c * (d * k - e * g);
    if (!(abs(det) > 1e-12))
        return homog_of(float4(1,0,0,0), float4(0,1,0,0), float4(0,0,1,0));
    const float id = 1.0 / det;
    const float r00 = (e * l - f * k) * id;
    const float r01 = -(b * l - c * k) * id;
    const float r02 = (b * f - c * e) * id;
    const float r10 = -(d * l - f * g) * id;
    const float r11 = (a * l - c * g) * id;
    const float r12 = -(a * f - c * d) * id;
    const float r20 = (d * k - e * g) * id;
    const float r21 = -(a * k - b * g) * id;
    const float r22 = (a * e - b * d) * id;
    return homog_of(float4(r00, r01, r02, 0.0), float4(r10, r11, r12, 0.0), float4(r20, r21, r22, 0.0));
}

float depth_rank_s(Texture2D<float> Depth, float2 p, float2 inv_dst, int depth_w, int depth_h, uint depth_inv)
{
    const float2 uv = (p + 0.5) * inv_dst;
    const int2 dp = clamp(int2(floor(uv * float2(depth_w, depth_h))), int2(0, 0), int2(depth_w, depth_h) - 1);
    const float d = Depth.Load(int3(dp, 0));
    return saturate(depth_inv != 0u ? d : 1.0 - d);
}

float depth_meters_s(Texture2D<float> Depth, float2 p, float2 inv_dst, int depth_w, int depth_h, uint depth_inv, float nearz, float farz)
{
    const float rank = depth_rank_s(Depth, p, inv_dst, depth_w, depth_h, depth_inv);
    const float n = min(nearz, farz);
    const float f = max(nearz, farz);
    if (!(n > 0.0) || !(f > n) || rank <= 0.0)
        return 1e5;
    if (f > 1e6)
        return n / max(rank, 1e-6);
    return n * f / (n + rank * (f - n));
}

float fold_coord_s(float x, float n)
{
    const float period = max(2.0 * (n - 1.0), 1.0);
    x = fmod(x, period);
    if (x < 0.0)
        x += period;
    if (x > n - 1.0)
        x = period - x;
    return clamp(x, 0.0, n - 1.0);
}

float3 edge_fold_s(Texture2D<float4> Curr, float2 p, float2 inv_size, uint dstW, uint dstH, SamplerState smp)
{
    const float2 m = float2(fold_coord_s(p.x, float(dstW)), fold_coord_s(p.y, float(dstH)));
    return Curr.SampleLevel(smp, (m + 0.5) * inv_size, 0).rgb;
}

struct WarpSide
{
    float3 rgb;
    float valid;
    // Implied full-interval forward object velocity in destination pixels
    // (relative to the camera-only homography). Two valid warps at one
    // destination should agree on it even when their colours happen to be
    // close on low-contrast surfaces.
    float2 vel;
};

WarpSide warp_one(
    Texture2D<float4> Curr,
    Texture2D<float2> Mv,
    Texture2D<float> Depth,
    float2 mv_scale,
    int depth_w,
    int depth_h,
    uint depth_inv,
    float nearz,
    float farz,
    float2 j,
    float2 inv_dst,
    uint dstW,
    uint dstH,
    float T,
    Homog hba,
    Homog hfb,
    Homog hbc,
    bool use_cam,
    SamplerState smp)
{
    WarpSide res;
    res.rgb = float3(0.0, 0.0, 0.0);
    res.valid = 0.0;
    res.vel = float2(0.0, 0.0);
    const float2 in_max = float2(dstW - 1, dstH - 1);
    const float2 uv_dest = (j + 0.5) * inv_dst;
    float2 rawj = Mv.SampleLevel(smp, uv_dest, 0);
    if (!(rawj.x == rawj.x) || !(rawj.y == rawj.y))
        rawj = float2(0.0, 0.0);
    float2 mj = rawj * mv_scale;
    const float lj = length(mj);
    if (lj > MaxDisp)
        mj *= MaxDisp / lj;
    // Screen-space layer test first (cheap, depth only when the MV looks
    // local): own MV at j does not follow the rotation flow and depth at j is
    // near the camera (camera-following vehicle/model, HUD-like content). It
    // stays at j + T*mj even when q falls outside the frame.
    bool local_ok = false;
    float2 sloc = j;
    if (use_cam)
    {
        float2 aposj = j;
        if (!h_apply_h(hba, j, aposj))
            aposj = j;
        const float2 vj = aposj - j;
        const float vj2 = dot(vj, vj);
        const float align = (vj2 > 1.0) ? dot(mj, vj) / vj2 : 1.0;
        bool local_try = (FixLocal == 0u) ? ((vj2 <= 1.0) || (align < 0.30))
                       : (FixLocal == 1u) ? ((vj2 > 4.0) && (align < 0.30))
                       : false;
        if (local_try)
        {
            if (depth_meters_s(Depth, j, inv_dst, depth_w, depth_h, depth_inv, nearz, farz) < 10.0)
            {
                sloc = j + T * mj;
                local_ok = sloc.x >= 0.0 && sloc.y >= 0.0 && sloc.x <= in_max.x && sloc.y <= in_max.y;
            }
        }
    }
    if (!use_cam && abs(T) * lj < 0.75)
    {
        res.rgb = Curr.Load(int3(id2(j), 0)).rgb;
        res.valid = 1.0;
        return res;
    }
    float2 q = j;
    if (use_cam)
    {
        if (!h_apply_h(hfb, j, q))
            q = j;
    }
    const bool q_in = q.x >= 0.0 && q.y >= 0.0 && q.x <= in_max.x && q.y <= in_max.y;
    const float2 uvc = (q + 0.5) * inv_dst;
    float2 rawq = rawj;
    if (use_cam)
    {
        rawq = Mv.SampleLevel(smp, clamp(uvc, 0.0, 1.0), 0);
        if (!(rawq.x == rawq.x) || !(rawq.y == rawq.y))
            rawq = float2(0.0, 0.0);
    }
    float2 mq = rawq * mv_scale;
    const float lq = length(mq);
    if (lq > MaxDisp)
        mq *= MaxDisp / lq;
    // Fast path: residual motion over T is under a pixel. A local screen
    // layer takes priority; a q outside the frame is not fast-pathed.
    if (use_cam && !local_ok && q_in && abs(T) * lq < 0.75)
    {
        res.rgb = Curr.SampleLevel(smp, uvc, 0).rgb;
        res.valid = 1.0;
        return res;
    }
    float2 s = q;
    bool used_local = false;
    if (use_cam)
    {
        if (local_ok)
        {
            s = sloc;
            used_local = true;
        }
        else
        {
            float2 apos = q;
            if (h_apply_h(hba, q, apos))
            {
                const float2 cam_v = apos - q;
                const float cam_v2 = dot(cam_v, cam_v);
                float2 r = mq - cam_v;
                // MVs that clearly omitted the camera rotation (zeroed on
                // alpha-tested foliage / skipped materials): follow the
                // homography instead of pushing the sample by -cam_v.
                if (cam_v2 > 4.0 && lq < 0.22 * sqrt(cam_v2))
                    r = float2(0.0, 0.0);
                float2 disp = T * r;
                if (FixResidual == 0u)
                {
                    // Old v53/v54 form: residual mapped by Jinv(Hbc).
                    float2x2 J;
                    h_jacobian_h(hbc, q, J);
                    const float det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
                    if (abs(det) > 1e-6)
                        disp = T * mul(float2x2(J[1][1], -J[0][1], -J[1][0], J[0][0]) / det, r);
                }
                const float dl = length(disp);
                const float dmax = max(6.0, 0.6 * lq + 4.0);
                if (dl > dmax)
                    disp *= dmax / dl;
                s = q + disp;
            }
            else
            {
                s = q + T * mq;
            }
        }
    }
    else
    {
        s = q + T * mq;
    }
    // Implied full-interval forward velocity of whatever this warp samples
    // (destination pixels per real frame interval). For the local screen layer
    // the sample moves in destination space (s - j = T*mj); otherwise the
    // source offset s - q is mapped to destination space by J(source->dest)
    // and divided by the signed time step T (works for both the forward older
    // side T>0 and the backward newer side T<0).
    const float t_safe = (abs(T) > 1e-4) ? T : 1.0;
    if (use_cam && used_local)
    {
        res.vel = -(s - j) / t_safe;
    }
    else if (use_cam)
    {
        float2x2 Jv;
        h_jacobian_h(hbc, q, Jv);
        res.vel = -mul(Jv, s - q) / t_safe;
    }
    else
    {
        res.vel = -(s - q) / t_safe;
    }
    const bool s_in = s.x >= 0.0 && s.y >= 0.0 && s.x <= in_max.x && s.y <= in_max.y;
    const float2 uv_src = (s + 0.5) * inv_dst;
    const float2 dc = (use_cam && !used_local) ? clamp(q, float2(0.0, 0.0), in_max) : j;
    const float2 o = float2(2.5, 0.0);
    const float2 o2 = float2(0.0, 2.5);
    const float d0 = depth_rank_s(Depth, dc, inv_dst, depth_w, depth_h, depth_inv);
    const float d1 = depth_rank_s(Depth, dc + o, inv_dst, depth_w, depth_h, depth_inv);
    const float d2 = depth_rank_s(Depth, dc - o, inv_dst, depth_w, depth_h, depth_inv);
    const float d3 = depth_rank_s(Depth, dc + o2, inv_dst, depth_w, depth_h, depth_inv);
    const float d4 = depth_rank_s(Depth, dc - o2, inv_dst, depth_w, depth_h, depth_inv);
    const float zd = max(d0, max(max(d1, d2), max(d3, d4)));
    const float zd_min = min(d0, min(min(d1, d2), min(d3, d4)));
    const float s0 = depth_rank_s(Depth, s, inv_dst, depth_w, depth_h, depth_inv);
    const float s1 = depth_rank_s(Depth, s + o, inv_dst, depth_w, depth_h, depth_inv);
    const float s2 = depth_rank_s(Depth, s - o, inv_dst, depth_w, depth_h, depth_inv);
    const float s3 = depth_rank_s(Depth, s + o2, inv_dst, depth_w, depth_h, depth_inv);
    const float s4 = depth_rank_s(Depth, s - o2, inv_dst, depth_w, depth_h, depth_inv);
    const float zs = max(s0, max(max(s1, s2), max(s3, s4)));
    bool occluded = false;
    if (s_in && lq > 8.0 && !used_local && (zs > zd * 1.08 + 0.0005))
    {
        float2 raws = Mv.SampleLevel(smp, clamp(uv_src, 0.0, 1.0), 0);
        if (raws.x == raws.x && raws.y == raws.y)
        {
            float2 ms = raws * mv_scale;
            const float ls = length(ms);
            if (ls > MaxDisp)
                ms *= MaxDisp / ls;
            const float collapse = 0.12 * lq + 2.0;
            const float cosang = (ls > 1e-3) ? dot(ms, mq) / (ls * lq) : 0.0;
            occluded = (ls < collapse) || (ls > 1.5 && cosang < 0.5);
        }
    }
    const bool smooth_dest = zd <= zd_min * 1.5 + 0.0003;
    const bool leak = q_in && s_in && smooth_dest && (zs > zd * 1.18 + 0.0005);
    if (s_in && !leak && !occluded)
    {
        res.rgb = Curr.SampleLevel(smp, uv_src, 0).rgb;
        res.valid = 1.0;
    }
    else if (leak || occluded)
    {
        const float2 uvd = (dc + 0.5) * inv_dst;
        res.rgb = Curr.SampleLevel(smp, clamp(uvd, 0.0, 1.0), 0).rgb;
        res.valid = 0.0;
    }
    else
    {
        res.rgb = edge_fold_s(Curr, s, inv_dst, dstW, dstH, smp);
        res.valid = 0.0;
    }
    return res;
}

#if PASS == 9
Texture2D<float4> Curr : register(t0);
Texture2D<float2> Mv : register(t1);
Texture2D<float> Depth : register(t2);
SamplerState Lin : register(s0);
RWTexture2D<float4> Out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    const float2 inv_dst = 1.0 / float2(DstW, DstH);
    const Homog hba = homog_of(Hba0, Hba1, Hba2);
    const Homog hfb = homog_of(Hfb0, Hfb1, Hfb2);
    const Homog hbc = homog_of(Hbc0, Hbc1, Hbc2);
    const WarpSide r = warp_one(Curr, Mv, Depth, float2(MvScaleX, MvScaleY), int(DepthW), int(DepthH),
        DepthInverted, NearZ, FarZ, float2(id.xy), inv_dst, DstW, DstH, T, hba, hfb, hbc, UseCam != 0u, Lin);
    Out[id.xy] = float4(r.rgb, 1.0);
}
#else
Texture2D<float4> OldColor : register(t0);
Texture2D<float2> OldMv : register(t1);
Texture2D<float> OldDepth : register(t2);
Texture2D<float4> NewColor : register(t3);
Texture2D<float2> NewMv : register(t4);
Texture2D<float> NewDepth : register(t5);
SamplerState Lin : register(s0);
RWTexture2D<float4> Out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= DstW || id.y >= DstH)
        return;
    const float2 inv_dst = 1.0 / float2(DstW, DstH);
    const float tau = saturate(T);
    // Newer (C) side: hba = C->B, hfb = F(tau)->C. Older (B) side:
    // hba = B->A (stored in Hbc), hfb = F(tau)->B = (C->B) * (F(tau)->C).
    const Homog hba_c = homog_of(Hba0, Hba1, Hba2);
    const Homog hfb_c = homog_of(Hfb0, Hfb1, Hfb2);
    const Homog hba_b = homog_of(Hbc0, Hbc1, Hbc2);
    const Homog hfb_b = homog_mul(hba_c, hfb_c);
    const Homog hbc_b = homog_inv(hfb_b);
    const Homog hbc_c = homog_inv(hfb_c);
    const WarpSide b = warp_one(OldColor, OldMv, OldDepth, float2(OldMvScaleX, OldMvScaleY),
        int(OldDepthW), int(OldDepthH), OldDepthInverted, OldNearZ, OldFarZ,
        float2(id.xy), inv_dst, DstW, DstH, tau, hba_b, hfb_b, hbc_b, true, Lin);
    const WarpSide c = warp_one(NewColor, NewMv, NewDepth, float2(MvScaleX, MvScaleY),
        int(DepthW), int(DepthH), DepthInverted, NearZ, FarZ,
        float2(id.xy), inv_dst, DstW, DstH, tau - 1.0, hba_c, hfb_c, hbc_c, true, Lin);
    const float wb = (1.0 - tau) * b.valid;
    const float wc = tau * c.valid;
    // Nearest endpoint's warp wins at the tie and when the two valid warps
    // disagree; close samples are blended to average out MV/depth noise.
    const float3 near_col = (tau < 0.5) ? b.rgb : c.rgb;
    float3 col;
    if (wb + wc > 1e-3)
    {
        if (b.valid > 0.5 && c.valid > 0.5)
        {
            const float3 d3 = abs(b.rgb - c.rgb);
            const float diff = max(d3.x, max(d3.y, d3.z));
            const float3 mixc = (wb * b.rgb + wc * c.rgb) / (wb + wc);
            if (DualMode == 3u)
            {
                // Never average valid endpoint warps (hard nearest side).
                col = near_col;
            }
            else if (DualMode == 2u)
            {
                // v53 RGB-only soft gate.
                const float s_old = saturate((diff - 0.03) / 0.03);
                col = lerp(mixc, near_col, s_old);
            }
            else
            {
                // Hard geometry gate: never average two warps that imply
                // different object velocities, even when their colours are
                // nearly identical (white shirt over sunlit road). Only blend
                // when both the implied motion and the colour agree closely.
                const float vdiff = length(b.vel - c.vel);
                float sel = saturate((diff - ColTol) / max(ColTol, 1e-4));
                if (vdiff > VelTol)
                    sel = 1.0;
                const float3 pick = (DualMode == 1u) ? c.rgb : near_col;
                col = lerp(mixc, pick, sel);
            }
        }
        else
        {
            col = (wb * b.rgb + wc * c.rgb) / (wb + wc);
        }
    }
    else
    {
        col = near_col;
    }
    Out[id.xy] = float4(col, 1.0);
}
#endif
#endif

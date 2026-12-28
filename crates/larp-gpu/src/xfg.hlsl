// xfg.hlsl - image-based frame extrapolation for VODKA (crate::xfg).
//
// Predicts frames AFTER the current picture B using only the two final
// presented pictures (A = previous, B = current): no title depth, no title
// motion vectors, no FSR frame-generation dispatch. A dense flow A->B is
// estimated with a coarse-to-fine pyramidal Lucas-Kanade solver; each predicted
// picture at time t (0..1 of the following interval) forward-warps B and
// validates every sample against A (colour agreement) so a wrong vector falls
// back to B(q) instead of smearing a ghost.
//
// Compile per pass with XFG_PASS / XFG_LEV / XFG_REV defines (cs_5_1).
//   XFG_PASS 0: luma full -> quarter (4x4 box) for A and B
//   XFG_PASS 1: luma downsample 2x2 (XFG_LEV = 1..3)
//   XFG_PASS 2: clear coarsest flow (flow0 level 3)
//   XFG_PASS 3: upsample flow from level+1 to level (XFG_LEV = 0..2, XFG_REV)
//   XFG_PASS 4: Lucas-Kanade iteration at level (XFG_LEV = 0..3, XFG_REV)
//   XFG_PASS 5: resolve/extrapolate one output (OutIdx)

#ifndef XFG_PASS
#define XFG_PASS 0
#endif
#ifndef XFG_LEV
#define XFG_LEV 0
#endif
#ifndef XFG_REV
#define XFG_REV 0
#endif

cbuffer Params : register(b0)
{
    uint SizeX;
    uint SizeY;
    uint FlowW;
    uint FlowH;
    float T;
    float MaxDisp;
    uint OutIdx;
    uint ResetFlag;
    float ErrLo;
    float ErrHi;
    float StaticLo;
    float StaticHi;
    float FlowTol;
    float EdgePx;
    float Pad0;
    float Pad1;
};

Texture2D<float4> AFull : register(t0);
Texture2D<float4> BFull : register(t1);

Texture2D<float> LumaA0 : register(t2);
Texture2D<float> LumaA1 : register(t3);
Texture2D<float> LumaA2 : register(t4);
Texture2D<float> LumaA3 : register(t5);
Texture2D<float> LumaB0 : register(t6);
Texture2D<float> LumaB1 : register(t7);
Texture2D<float> LumaB2 : register(t8);
Texture2D<float> LumaB3 : register(t9);

Texture2D<float2> Flow0L0 : register(t10);
Texture2D<float2> Flow0L1 : register(t11);
Texture2D<float2> Flow0L2 : register(t12);
Texture2D<float2> Flow0L3 : register(t13);
Texture2D<float2> Flow1L0 : register(t14);
Texture2D<float2> Flow1L1 : register(t15);
Texture2D<float2> Flow1L2 : register(t16);
Texture2D<float2> Flow1L3 : register(t17);

RWTexture2D<float> LumaA0W : register(u0);
RWTexture2D<float> LumaA1W : register(u1);
RWTexture2D<float> LumaA2W : register(u2);
RWTexture2D<float> LumaA3W : register(u3);
RWTexture2D<float> LumaB0W : register(u4);
RWTexture2D<float> LumaB1W : register(u5);
RWTexture2D<float> LumaB2W : register(u6);
RWTexture2D<float> LumaB3W : register(u7);

RWTexture2D<float2> Flow0L0W : register(u8);
RWTexture2D<float2> Flow0L1W : register(u9);
RWTexture2D<float2> Flow0L2W : register(u10);
RWTexture2D<float2> Flow0L3W : register(u11);
RWTexture2D<float2> Flow1L0W : register(u12);
RWTexture2D<float2> Flow1L1W : register(u13);
RWTexture2D<float2> Flow1L2W : register(u14);
RWTexture2D<float2> Flow1L3W : register(u15);

RWTexture2D<float4> Out0 : register(u16);
RWTexture2D<float4> Out1 : register(u17);
RWTexture2D<float4> Out2 : register(u18);
RWTexture2D<float4> Out3 : register(u19);

SamplerState Lin : register(s0);

// ---- per-variant texture aliases -------------------------------------------
#if XFG_PASS == 1
 #if XFG_LEV == 1
  #define LSrcA LumaA0
  #define LSrcB LumaB0
  #define LDstA LumaA1W
  #define LDstB LumaB1W
 #elif XFG_LEV == 2
  #define LSrcA LumaA1
  #define LSrcB LumaB1
  #define LDstA LumaA2W
  #define LDstB LumaB2W
 #else
  #define LSrcA LumaA2
  #define LSrcB LumaB2
  #define LDstA LumaA3W
  #define LDstB LumaB3W
 #endif
#endif

#if XFG_PASS == 3
 #if XFG_LEV == 0
  #if XFG_REV == 0
   #define FSrc Flow0L1
   #define FDst Flow0L0W
  #else
   #define FSrc Flow1L1
   #define FDst Flow0L0W
  #endif
 #elif XFG_LEV == 1
  #if XFG_REV == 0
   #define FSrc Flow0L2
   #define FDst Flow0L1W
  #else
   #define FSrc Flow1L2
   #define FDst Flow0L1W
  #endif
 #else
  #if XFG_REV == 0
   #define FSrc Flow0L3
   #define FDst Flow0L2W
  #else
   #define FSrc Flow1L3
   #define FDst Flow0L2W
  #endif
 #endif
#endif

#if XFG_PASS == 4
 #if XFG_LEV == 0
  #define LKSrcA LumaA0
  #define LKSrcB LumaB0
  #if XFG_REV == 0
   #define LKIn Flow0L0
   #define LKOut Flow1L0W
  #else
   #define LKIn Flow1L0
   #define LKOut Flow0L0W
  #endif
  #define LKMAXSTEP 0.50
  #define LKR 1
 #elif XFG_LEV == 1
  #define LKSrcA LumaA1
  #define LKSrcB LumaB1
  #if XFG_REV == 0
   #define LKIn Flow0L1
   #define LKOut Flow1L1W
  #else
   #define LKIn Flow1L1
   #define LKOut Flow0L1W
  #endif
  #define LKMAXSTEP 0.90
  #define LKR 1
 #elif XFG_LEV == 2
  #define LKSrcA LumaA2
  #define LKSrcB LumaB2
  #if XFG_REV == 0
   #define LKIn Flow0L2
   #define LKOut Flow1L2W
  #else
   #define LKIn Flow1L2
   #define LKOut Flow0L2W
  #endif
  #define LKMAXSTEP 1.50
  #define LKR 2
 #else
  #define LKSrcA LumaA3
  #define LKSrcB LumaB3
  #if XFG_REV == 0
   #define LKIn Flow0L3
   #define LKOut Flow1L3W
  #else
   #define LKIn Flow1L3
   #define LKOut Flow0L3W
  #endif
  #define LKMAXSTEP 2.50
  #define LKR 2
 #endif
#endif

float luma_of(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float color_error(float3 a, float3 b)
{
    const float3 d = abs(a - b);
    const float la = luma_of(a);
    const float lb = luma_of(b);
    return max(max(d.r, d.g), max(d.b, 0.5 * abs(la - lb)));
}

#if XFG_PASS == 0
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    LumaA0W.GetDimensions(w, h);
    if (id.x >= w || id.y >= h)
        return;
    const int2 base = int2(id.xy) * 4;
    float sa = 0.0;
    float sb = 0.0;
    [unroll] for (int dy = 0; dy < 4; ++dy)
    {
        [unroll] for (int dx = 0; dx < 4; ++dx)
        {
            int2 q = base + int2(dx, dy);
            q = clamp(q, int2(0, 0), int2(int(SizeX) - 1, int(SizeY) - 1));
            sa += luma_of(AFull.Load(int3(q, 0)).rgb);
            sb += luma_of(BFull.Load(int3(q, 0)).rgb);
        }
    }
    LumaA0W[id.xy] = sa * (1.0 / 16.0);
    LumaB0W[id.xy] = sb * (1.0 / 16.0);
}
#elif XFG_PASS == 1
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    LDstA.GetDimensions(w, h);
    if (id.x >= w || id.y >= h)
        return;
    uint sw, sh;
    LSrcA.GetDimensions(sw, sh);
    const int2 base = int2(id.xy) * 2;
    const int2 lim = int2(int(sw) - 1, int(sh) - 1);
    float sa = 0.0;
    float sb = 0.0;
    [unroll] for (int dy = 0; dy < 2; ++dy)
    {
        [unroll] for (int dx = 0; dx < 2; ++dx)
        {
            const int2 q = clamp(base + int2(dx, dy), int2(0, 0), lim);
            sa += LSrcA.Load(int3(q, 0));
            sb += LSrcB.Load(int3(q, 0));
        }
    }
    LDstA[id.xy] = sa * 0.25;
    LDstB[id.xy] = sb * 0.25;
}
#elif XFG_PASS == 2
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    Flow0L3W.GetDimensions(w, h);
    if (id.x >= w || id.y >= h)
        return;
    Flow0L3W[id.xy] = float2(0.0, 0.0);
}
#elif XFG_PASS == 3
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    FDst.GetDimensions(w, h);
    if (id.x >= w || id.y >= h)
        return;
    const float2 uv = (float2(id.xy) + 0.5) / float2(w, h);
    FDst[id.xy] = FSrc.SampleLevel(Lin, uv, 0) * 2.0;
}
#elif XFG_PASS == 4
// One Gauss-Newton / Lucas-Kanade update of d at this level, with B(q) fixed
// and A sampled at (q + offset - d): d minimizes (A(q-d) - B(q))^2.
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    LKIn.GetDimensions(w, h);
    if (id.x >= w || id.y >= h)
        return;
    const int2 ip = int2(id.xy);
    const float2 dim = float2(w, h);
    const float2 q = float2(ip) + 0.5;
    float2 d = LKIn.Load(int3(ip, 0));
    if (!(d.x == d.x) || !(d.y == d.y))
        d = float2(0.0, 0.0);

    float a = 0.0;
    float b = 0.0;
    float c = 0.0;
    float r0 = 0.0;
    float r1 = 0.0;
    [unroll] for (int j = -LKR; j <= LKR; ++j)
    {
        [unroll] for (int i = -LKR; i <= LKR; ++i)
        {
            const float2 off = float2(i, j);
            const float2 qb = q + off;
            const float2 qa = qb - d;
            const float lb = LKSrcB.SampleLevel(Lin, qb / dim, 0);
            const float la = LKSrcA.SampleLevel(Lin, qa / dim, 0);
            const float lx = 0.5 * (LKSrcA.SampleLevel(Lin, (qa + float2(1.0, 0.0)) / dim, 0)
                                  - LKSrcA.SampleLevel(Lin, (qa - float2(1.0, 0.0)) / dim, 0));
            const float ly = 0.5 * (LKSrcA.SampleLevel(Lin, (qa + float2(0.0, 1.0)) / dim, 0)
                                  - LKSrcA.SampleLevel(Lin, (qa - float2(0.0, 1.0)) / dim, 0));
            const float r = la - lb;
            const float wt = 1.0;
            a += wt * lx * lx;
            b += wt * lx * ly;
            c += wt * ly * ly;
            r0 += wt * lx * r;
            r1 += wt * ly * r;
        }
    }
    const float lam = 0.0004;
    a += lam;
    c += lam;
    float det = a * c - b * b;
    if (det < 1e-12)
        det = 1e-12;
    float2 delta = float2(c * r0 - b * r1, a * r1 - b * r0) / det;
    const float dl = length(delta);
    const float maxs = LKMAXSTEP;
    if (dl > maxs)
        delta *= maxs / dl;
    d += delta;
    if (!(d.x == d.x) || !(d.y == d.y))
        d = float2(0.0, 0.0);
    const float dlen = length(d);
    if (dlen > 128.0)
        d *= 128.0 / dlen;
    LKOut[ip] = d;
}
#elif XFG_PASS == 5
// Extrapolate B to time T using the final flow (level 0 = quarter res, grid
// pixels to full-res pixels) and validate the source against A.
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= SizeX || id.y >= SizeY)
        return;
    const int2 ip = int2(id.xy);
    const float2 sz = float2(SizeX, SizeY);
    const float2 c = float2(ip) + 0.5;
    const float3 a0 = AFull.Load(int3(ip, 0)).rgb;
    const float3 b0 = BFull.Load(int3(ip, 0)).rgb;
    const float2 fscale = float2(float(SizeX) / float(FlowW), float(SizeY) / float(FlowH));
    float3 col = b0;

    if (ResetFlag == 0u)
    {
        const float2 v0 = Flow1L0.SampleLevel(Lin, c / sz, 0) * fscale;
        float2 v = v0;
        float vl = length(v);
        if (vl > 0.25)
        {
            if (vl > MaxDisp)
            {
                v *= MaxDisp / vl;
                vl = MaxDisp;
            }
            float2 p = c - T * v;
            // one fixed-point refinement of the source position in B
            float2 v1 = Flow1L0.SampleLevel(Lin, clamp(p / sz, 0.0, 1.0), 0) * fscale;
            if (v1.x == v1.x && v1.y == v1.y)
            {
                float l1 = length(v1);
                if (l1 > MaxDisp)
                    v1 *= MaxDisp / l1;
                p = c - T * v1;
                v = v1;
            }
            if (all(p >= float2(0.0, 0.0)) && all(p < sz))
            {
                const float2 vland = Flow1L0.SampleLevel(Lin, clamp(p / sz, 0.0, 1.0), 0) * fscale;
                float3 cb = BFull.SampleLevel(Lin, p / sz, 0).rgb;
                const float2 pa = p - v;
                if (all(pa >= float2(0.0, 0.0)) && all(pa < sz))
                {
                    if (vland.x == vland.x && vland.y == vland.y)
                    {
                        const float lv = length(vland);
                        const float2 vlandc = (lv > MaxDisp) ? vland * (MaxDisp / lv) : vland;
                        const float tol = max(FlowTol, 0.25 * length(v));
                        const float agree = 1.0 - smoothstep(tol, tol * 2.0, length(vlandc - v));
                        const float3 ca = AFull.SampleLevel(Lin, pa / sz, 0).rgb;
                        const float e = color_error(cb, ca);
                        float conf = saturate((ErrHi - e) / max(ErrHi - ErrLo, 1e-4));
                        conf *= agree;
                        const float2 ed = min(p, sz - p);
                        const float ef = saturate(min(ed.x, ed.y) / max(EdgePx, 1.0));
                        conf *= smoothstep(0.0, 1.0, ef);
                        col = lerp(b0, cb, conf);
                    }
                }
            }
        }
        // Static in-picture UI/text: identical at the same place in A and B.
        const float d0 = color_error(a0, b0);
        const float st = 1.0 - smoothstep(StaticLo, StaticHi, d0);
        col = lerp(col, b0, st);
    }

    const float4 outc = float4(saturate(col), 1.0);
    if (OutIdx == 0u)
        Out0[ip] = outc;
    else if (OutIdx == 1u)
        Out1[ip] = outc;
    else if (OutIdx == 2u)
        Out2[ip] = outc;
    else
        Out3[ip] = outc;
}
#else
[numthreads(1, 1, 1)] void main() {}
#endif

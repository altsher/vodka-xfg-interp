// host_trace.hlsli - the software ray test of the tier-1.0 shadow replacements.
//
// One ray test for the four programs that still traced a structure on this GPU: the distant
// shadow mask (a1b20bc47e3c9597, e8c962358d862e3f, 17829ac71aab4e8d, afeea48bbb9913ad), the
// irradiance cache's shadow trace (f607780aa8e502d0), the mixed shadow pass
// (0873f80dd84a3c5c) and the collision query (caf96a3229145fa6). No RayQuery: a plain
// depth-first walk of the host's software BVH through a ByteAddressBuffer.
//
// THE TREE is the one `rt-local\patch.diff` binds and the one builder publishes
// (`crate::rt::SLOT_BVH`, `set_sw_bvh`), byte for byte as `rt_local_trace.hlsli` states it - one
// builder serves the local atlas' seven programs and these seven, so the two must agree:
//
//   t247 space1  ByteAddressBuffer   the software BVH
//     0   uint  magic 'SWBV' 0x56425753; anything else (no tree built) -> every ray misses
//     4   uint  node count
//     8   uint  index count (triangles)
//     12  uint  node base, bytes (32-aligned)
//     16  uint  index base, bytes
//     20  uint  instance base, bytes
//     24  uint  instance count
//     28  uint  root node index
//   node, 32 bytes at node base + 32 i:
//     float3 lo; float3 hi; uint child_or_first; uint count_or_right
//       count_or_right == 0: inner, children child_or_first and child_or_first + 1
//       count_or_right  > 0: leaf, triangles child_or_first .. + count_or_right
//   triangle id, 8 bytes at index base + 8 k: uint2 { instance, triangle }
//     `instance` indexes the instance records; `triangle` is the triangle's index in that
//     instance's copy of the positions pool, over all of the copy's geometries.
//   instance record, 16 bytes at instance base + 16 i:
//     uint copy;          the pool offset of the instance's copy (0xFFFFFFFF: none)
//     uint instance_id;   the title instance descriptor's InstanceID (its +48, 24 bits)
//     uint contribution;  its InstanceContributionToHitGroupIndex (its +52, 24 bits)
//     uint reserved;      below
//
// u254 space1  RWByteAddressBuffer  the positions pool (crate::rt::SLOT_POOL), per copy:
//     dword 0 the copy's geometry count G (1..64), dwords 1..G the first triangle of each
//     geometry, dword G + 1 the total, 36 bytes a triangle from byte 4 (G + 2): its three
//     float3, world space. `rt_local_pool_triangle` / `rt_local_pool_geometry` are the same
//     reads as here; the geometry index and the primitive are derived from that header.
//
// THE ONE FIELD THIS FILE ADDS to the shared instance record, in its reserved dword:
//
//     +12  uint  mask | (instance_flags << 8)     0: not written by the builder
//
// `mask` is the instance mask DXR tests against a ray's mask (0 means "no filtering": 0xFF);
// `instance_flags` are D3D12_RAYTRACING_INSTANCE_FLAG_* (bit 0 cull disable, bit 1 front
// counter-clockwise, bit 2 force opaque, bit 3 force non-opaque). RT-LOCAL leaves the dword 0
// and its shader never reads it, so the extension costs that fix nothing and its builder may
// keep writing 0. With 0 this file behaves exactly as RT-LOCAL's: no mask filtering, no cull
// disable, no forced opacity.
//
// OPACITY. The shared record carries no geometry flags, so a triangle is not known to be opaque
// except where the instance forces it (bit 2). Every other triangle is offered as a candidate
// and the program's own candidate body - the console's alpha/record test - decides; that is the
// same policy as RT-LOCAL's five alpha-tested programs, and the reason the seven programs'
// bodies are run here rather than an invented opacity rule. A body that rejects leaves the ray
// free to go on, which is the console's own decision for a candidate; where the console would
// have auto-committed opaque geometry before the body, this offers it instead. If a capture
// shows leaks, the builder setting FORCE_OPAQUE on an instance restores the auto-commit for it.
//
// NOT a DXR emulation: this is only as much of RayQuery as these seven programs use -
// ACCEPT_FIRST_HIT_AND_END_SEARCH, CULL_BACK_FACING_TRIANGLES, CULL_FRONT_FACING_TRIANGLES,
// CULL_NON_OPAQUE, the instance mask, a closest-hit search, non-opaque candidates with a
// commit, and the committed t / barycentrics / instance / contribution / geometry / primitive.

#ifndef HOST_TRACE_HLSLI
#define HOST_TRACE_HLSLI

ByteAddressBuffer host_bvh : register(t247, space1);
RWByteAddressBuffer host_pool : register(u254, space1);

static const uint HOST_MAGIC = 0x56425753u;
static const uint HOST_NO_COPY = 0xFFFFFFFFu;

// The traversal's bounds. 32 frames of stack is RT-LOCAL's; the visit cap is the console's own
// 0xFFFF (its walk ends a lane with nothing committed past 0xFFFF passes) rather than RT-LOCAL's
// 512, because the distant and GI rays are far-field. Past either bound the ray misses.
static const uint HOST_STACK = 32u;
static const uint HOST_VISITS = 0xFFFFu;
static const float HOST_TINY = 1e-20f;

// D3D12_RAYTRACING_INSTANCE_FLAG_* as the reserved dword carries them.
static const uint HOST_INST_CULL_DISABLE = 1u;
static const uint HOST_INST_FRONT_CCW = 2u;
static const uint HOST_INST_FORCE_OPAQUE = 4u;
static const uint HOST_INST_FORCE_NON_OPAQUE = 8u;

// Ray flags: the compiler's own values, so a call site's numbers keep their meaning.
static const uint HOST_RAY_FLAG_FORCE_OPAQUE = RAY_FLAG_FORCE_OPAQUE;
static const uint HOST_RAY_FLAG_ACCEPT_FIRST = RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
static const uint HOST_RAY_FLAG_CULL_BACK = RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
static const uint HOST_RAY_FLAG_CULL_FRONT = RAY_FLAG_CULL_FRONT_FACING_TRIANGLES;
static const uint HOST_RAY_FLAG_CULL_NON_OPAQUE = RAY_FLAG_CULL_NON_OPAQUE;
static const uint HOST_RAY_FLAG_SKIP_PROCEDURAL = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;

// A hit of this test: `inst` is the instance *record* index (not D3D12's InstanceID), `prim` the
// triangle's index in the instance's pool copy. Same shape and meanings as RT-LOCAL's HostHit.
struct HostHit
{
    float t;
    uint inst;
    uint prim;
    float2 bary;
};

struct HostInstance
{
    uint copy;
    uint instance_id;
    uint contribution;
    uint mask;
    uint flags;
};

struct HostNodeT
{
    float3 lo;
    float3 hi;
    uint first;
    uint count;
};

struct HostTree
{
    uint node_base;
    uint index_base;
    uint inst_base;
    uint root;
    bool ok;
};

struct HostRay
{
    float3 o;
    float3 d;
    float3 inv;
    float tmin;
    float tmax;
};

HostTree host_tree(ByteAddressBuffer bvh)
{
    HostTree t;
    uint4 head = bvh.Load4(0u);
    t.ok = (head.x == HOST_MAGIC) && (head.y != 0u);
    t.node_base = bvh.Load(12u);
    t.index_base = bvh.Load(16u);
    t.inst_base = bvh.Load(20u);
    t.root = bvh.Load(28u);
    return t;
}

HostInstance host_instance_at(ByteAddressBuffer bvh, uint base, uint i)
{
    HostInstance h;
    uint4 r = bvh.Load4(base + 16u * i);
    h.copy = r.x;
    h.instance_id = r.y & 0xFFFFFFu;
    h.contribution = r.z & 0xFFFFFFu;
    uint extra = r.w;
    uint m = extra & 0xFFu;
    h.mask = (m == 0u) ? 0xFFu : m;
    h.flags = (extra >> 8u) & 0xFFu;
    return h;
}

HostInstance host_instance(uint i)
{
    return host_instance_at(host_bvh, host_bvh.Load(20u), i);
}

// The three vertices of triangle `tri` in the copy at pool offset `copy`. False where the copy
// is absent or its header is not one (the same validation as RT-LOCAL's), which is how a pool
// that is not there reads: no triangle, every ray misses.
bool host_pool_triangle(uint copy, uint tri, out float3 v0, out float3 v1, out float3 v2)
{
    v0 = float3(0.0f, 0.0f, 0.0f);
    v1 = v0;
    v2 = v0;
    if (copy == HOST_NO_COPY)
    {
        return false;
    }
    uint geometries = host_pool.Load(copy);
    if ((geometries == 0u) || (geometries > 64u))
    {
        return false;
    }
    uint total = host_pool.Load(copy + 4u + 4u * geometries);
    if (tri >= total)
    {
        return false;
    }
    uint at = copy + 4u * (geometries + 2u) + 36u * tri;
    v0 = asfloat(host_pool.Load3(at));
    v1 = asfloat(host_pool.Load3(at + 12u));
    v2 = asfloat(host_pool.Load3(at + 24u));
    return true;
}

// The geometry a triangle of the copy belongs to, and its index within it (DXR's GeometryIndex
// and PrimitiveIndex, which the candidate bodies address their material records by).
void host_pool_geometry(uint copy, uint tri, out uint geometry, out uint prim)
{
    geometry = 0u;
    prim = tri;
    if (copy == HOST_NO_COPY)
    {
        return;
    }
    uint geometries = host_pool.Load(copy);
    if ((geometries == 0u) || (geometries > 64u))
    {
        return;
    }
    uint total = host_pool.Load(copy + 4u + 4u * geometries);
    [loop]
    for (uint k = 0u; k < geometries; ++k)
    {
        uint first = host_pool.Load(copy + 4u + 4u * k);
        uint next = (k + 1u < geometries) ? host_pool.Load(copy + 8u + 4u * k) : total;
        if ((tri >= first) && (tri < next))
        {
            geometry = k;
            prim = tri - first;
            return;
        }
    }
}

// A ray with a reciprocal direction that is never 0, so (lo - o) * inv is finite and the slab
// test decides a parallel axis by its sign. RT-LOCAL's rt_local_make, same constants.
HostRay host_ray(float3 o, float3 d, float tmin, float tmax)
{
    HostRay r;
    r.o = o;
    r.d = d;
    float3 a = abs(d);
    float3 k = float3(a.x < HOST_TINY ? HOST_TINY : a.x,
                      a.y < HOST_TINY ? HOST_TINY : a.y,
                      a.z < HOST_TINY ? HOST_TINY : a.z);
    float3 s = float3(d.x < 0.0f ? -1.0f : 1.0f, d.y < 0.0f ? -1.0f : 1.0f, d.z < 0.0f ? -1.0f : 1.0f);
    r.inv = s / k;
    r.tmin = tmin;
    r.tmax = tmax;
    return r;
}

bool host_box(HostRay r, float3 lo, float3 hi)
{
    float3 a = (lo - r.o) * r.inv;
    float3 b = (hi - r.o) * r.inv;
    float3 n = min(a, b);
    float3 f = max(a, b);
    float enter = max(max(n.x, n.y), max(n.z, r.tmin));
    float exit_t = min(min(f.x, f.y), min(f.z, r.tmax));
    return enter <= exit_t;
}

// Moller-Trumbore. `det` = dot(e1, cross(d, e2)) = -dot(n, d), and D3D12's front face is the one
// with det > 0 - "a positive denominator, a front face" in the console's own cull notes, and the
// test RT-LOCAL's traversal uses. Barycentrics are D3D12's (b1, b2):
// p = (1 - b1 - b2) v0 + b1 v1 + b2 v2.
bool host_tri_hit(HostRay r, float3 v0, float3 v1, float3 v2,
                  out float t, out float2 bary, out float det)
{
    t = 0.0f;
    bary = float2(0.0f, 0.0f);
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 pv = cross(r.d, e2);
    det = dot(e1, pv);
    if (det == 0.0f)
    {
        return false;
    }
    float inv_det = 1.0f / det;
    float3 tv = r.o - v0;
    float u = dot(tv, pv) * inv_det;
    if ((u < 0.0f) || (u > 1.0f))
    {
        return false;
    }
    float3 qv = cross(tv, e1);
    float v = dot(r.d, qv) * inv_det;
    if ((v < 0.0f) || ((u + v) > 1.0f))
    {
        return false;
    }
    float th = dot(e2, qv) * inv_det;
    if ((th < r.tmin) || (th >= r.tmax))
    {
        return false;
    }
    t = th;
    bary = float2(u, v);
    return true;
}

// Whether a face passes the query's cull flags, with the instance's own flags applied first (a
// cull-disabled instance is never culled; a front-counter-clockwise one swaps what "front" is).
bool host_cull_ok(float det, uint flags, uint inst_flags)
{
    if ((inst_flags & HOST_INST_CULL_DISABLE) != 0u)
    {
        return true;
    }
    bool front = det > 0.0f;
    if ((inst_flags & HOST_INST_FRONT_CCW) != 0u)
    {
        front = !front;
    }
    if (front && ((flags & HOST_RAY_FLAG_CULL_FRONT) != 0u))
    {
        return false;
    }
    if (!front && ((flags & HOST_RAY_FLAG_CULL_BACK) != 0u))
    {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// The stateless tests. Two-sided (no culling, no mask): the ABI gives them no flags, and the
// seven programs all go through HostQuery below, which has them. The nearest/first hit is
// `hit.inst` = the instance record index, `hit.prim` = the triangle in its copy.
// ---------------------------------------------------------------------------------------------
bool host_trace_t(ByteAddressBuffer bvh, RWByteAddressBuffer pool, float3 o, float3 d,
                  float tmin, float tmax, out HostHit hit)
{
    hit.t = tmax;
    hit.inst = 0u;
    hit.prim = 0u;
    hit.bary = float2(0.0f, 0.0f);
    float t0 = max(tmin, 0.0f);
    if (!(t0 < tmax) || any(isnan(o)) || any(isnan(d)))
    {
        return false;
    }
    HostTree tree = host_tree(bvh);
    if (!tree.ok)
    {
        return false;
    }
    HostRay ray = host_ray(o, d, t0, tmax);
    uint stk[HOST_STACK];
    uint depth = 1u;
    stk[0] = tree.root;
    uint visits = 0u;
    uint leaf = 0u;
    uint leaf_end = 0u;
    bool found = false;
    [loop]
    while (true)
    {
        if (leaf < leaf_end)
        {
            if (visits >= HOST_VISITS)
            {
                break;
            }
            visits += 1u;
            uint k = leaf;
            leaf = k + 1u;
            uint2 id = bvh.Load2(tree.index_base + 8u * k);
            HostInstance ii = host_instance_at(bvh, tree.inst_base, id.x);
            float3 v0;
            float3 v1;
            float3 v2;
            if (!host_pool_triangle(ii.copy, id.y, v0, v1, v2))
            {
                continue;
            }
            float t;
            float2 bary;
            float det;
            if (!host_tri_hit(ray, v0, v1, v2, t, bary, det))
            {
                continue;
            }
            ray.tmax = t;
            hit.t = t;
            hit.inst = id.x;
            hit.prim = id.y;
            hit.bary = bary;
            found = true;
            continue;
        }
        if (depth == 0u)
        {
            break;
        }
        depth -= 1u;
        uint node = stk[depth];
        if (visits >= HOST_VISITS)
        {
            break;
        }
        visits += 1u;
        uint at = tree.node_base + 32u * node;
        HostNodeT n;
        n.lo = asfloat(bvh.Load3(at));
        n.hi = asfloat(bvh.Load3(at + 12u));
        n.first = bvh.Load(at + 24u);
        n.count = bvh.Load(at + 28u);
        if (!host_box(ray, n.lo, n.hi))
        {
            continue;
        }
        if (n.count == 0u)
        {
            if (depth < HOST_STACK)
            {
                stk[depth] = n.first + 1u;
                depth += 1u;
            }
            if (depth < HOST_STACK)
            {
                stk[depth] = n.first;
                depth += 1u;
            }
        }
        else
        {
            leaf = n.first;
            leaf_end = n.first + n.count;
        }
    }
    return found;
}

bool host_trace(ByteAddressBuffer bvh, RWByteAddressBuffer pool, float3 o, float3 d, float tmax,
                out HostHit hit)
{
    return host_trace_t(bvh, pool, o, d, 0.0f, tmax, hit);
}

bool host_occluded_t(ByteAddressBuffer bvh, RWByteAddressBuffer pool, float3 o, float3 d,
                     float tmin, float tmax)
{
    HostHit h;
    return host_trace_t(bvh, pool, o, d, tmin, tmax, h);
}

bool host_occluded(ByteAddressBuffer bvh, RWByteAddressBuffer pool, float3 o, float3 d, float tmax)
{
    return host_occluded_t(bvh, pool, o, d, 0.0f, tmax);
}

// ---------------------------------------------------------------------------------------------
// HostQuery: the stateful stand-in for RayQuery, as much as the seven programs use. Its members
// carry the DXR names so a call site's Proceed loop is unchanged; only the declaration and the
// TraceRayInline line differ from the refused replacements.
// ---------------------------------------------------------------------------------------------
struct HostQuery
{
    uint flags;
    uint mask;
    float3 o;
    float3 d;
    float3 inv;
    float tmin;
    float tmax;
    float best;
    uint node_base;
    uint index_base;
    uint inst_base;
    uint root;
    bool ok;
    uint stk[HOST_STACK];
    uint depth;
    uint visits;
    bool in_leaf;
    uint leaf;
    uint leaf_end;
    uint node;
    bool done;
    uint status;
    // The current candidate: the id, the instance record and the derived geometry/primitive.
    uint cand_inst;
    uint cand_tri;
    float cand_t;
    float2 cand_bary;
    uint cand_id;
    uint cand_contribution;
    uint cand_geometry;
    uint cand_prim;
    int cand_copy;
    // The committed one.
    uint comm_inst;
    uint comm_tri;
    float comm_t;
    float2 comm_bary;
    uint comm_id;
    uint comm_contribution;
    uint comm_geometry;
    uint comm_prim;
    // The V-buffer's producer reads the committed hit's pool copy and front face, and the
    // instance's object-to-world for its normal (this replacement's two additions).
    uint comm_copy;
    bool cand_front;
    bool comm_front;

    // TraceRayInline: the tree is the host's, so the structure argument is gone and the flags
    // and mask are this query's. `ray.TMin` is clamped to >= 0 as D3D12 clamps it.
    void Trace(uint f, uint m, RayDesc ray)
    {
        flags = f;
        mask = m;
        o = ray.Origin;
        d = ray.Direction;
        tmin = max(ray.TMin, 0.0f);
        tmax = ray.TMax;
        best = tmax;
        inv = host_ray(o, d, tmin, tmax).inv;
        HostTree tree = host_tree(host_bvh);
        ok = tree.ok;
        node_base = tree.node_base;
        index_base = tree.index_base;
        inst_base = tree.inst_base;
        root = tree.root;
        depth = 1u;
        visits = 1u;
        stk[0] = tree.root;
        node = tree.root;
        in_leaf = false;
        leaf = 0u;
        leaf_end = 0u;
        done = false;
        status = 0u;
        cand_inst = 0u;
        cand_tri = 0u;
        cand_t = 0.0f;
        cand_bary = float2(0.0f, 0.0f);
        cand_id = 0u;
        cand_contribution = 0u;
        cand_geometry = 0u;
        cand_prim = 0u;
        cand_copy = -1;
        comm_inst = 0u;
        comm_tri = 0u;
        comm_t = 0.0f;
        comm_bary = float2(0.0f, 0.0f);
        comm_id = 0u;
        comm_contribution = 0u;
        comm_geometry = 0u;
        comm_prim = 0u;
        comm_copy = 0xFFFFFFFFu;
        cand_front = false;
        comm_front = false;
    }

    HostRay CurrentRay()
    {
        HostRay r;
        r.o = o;
        r.d = d;
        r.inv = inv;
        r.tmin = tmin;
        r.tmax = best;
        return r;
    }

    void ResolveCandidate(HostInstance ii)
    {
        cand_id = ii.instance_id;
        cand_contribution = ii.contribution;
        cand_copy = int(ii.copy);
        host_pool_geometry(ii.copy, cand_tri, cand_geometry, cand_prim);
    }

    // The commit a triangle makes without the application (an instance that forces opacity).
    void CommitOpaque()
    {
        comm_inst = cand_inst;
        comm_tri = cand_tri;
        comm_t = cand_t;
        comm_bary = cand_bary;
        comm_id = cand_id;
        comm_contribution = cand_contribution;
        comm_geometry = cand_geometry;
        comm_prim = cand_prim;
        comm_copy = uint(cand_copy);
        comm_front = cand_front;
        best = cand_t;
        status = 1u;
    }

    bool Proceed()
    {
        if (done)
        {
            return false;
        }
        HostRay ray = CurrentRay();
        [loop]
        while (true)
        {
            if (in_leaf)
            {
                [loop]
                while (leaf < leaf_end)
                {
                    if (visits >= HOST_VISITS)
                    {
                        done = true;
                        return false;
                    }
                    visits += 1u;
                    uint k = leaf;
                    leaf = k + 1u;
                    uint2 id = host_bvh.Load2(index_base + 8u * k);
                    HostInstance ii = host_instance_at(host_bvh, inst_base, id.x);
                    if ((ii.mask & mask & 0xFFu) == 0u)
                    {
                        continue;
                    }
                    float3 v0;
                    float3 v1;
                    float3 v2;
                    if (!host_pool_triangle(ii.copy, id.y, v0, v1, v2))
                    {
                        continue;
                    }
                    ray.tmax = best;
                    float t;
                    float2 bary;
                    float det;
                    if (!host_tri_hit(ray, v0, v1, v2, t, bary, det))
                    {
                        continue;
                    }
                    if (!host_cull_ok(det, flags, ii.flags))
                    {
                        continue;
                    }
                    cand_inst = id.x;
                    cand_tri = id.y;
                    cand_t = t;
                    cand_bary = bary;
                    cand_front = det > 0.0f;
                    ResolveCandidate(ii);
                    bool opaque = ((ii.flags & HOST_INST_FORCE_OPAQUE) != 0u)
                        || ((flags & HOST_RAY_FLAG_FORCE_OPAQUE) != 0u);
                    if (((ii.flags & HOST_INST_FORCE_NON_OPAQUE) != 0u))
                    {
                        opaque = false;
                    }
                    if (opaque)
                    {
                        CommitOpaque();
                        if ((flags & HOST_RAY_FLAG_ACCEPT_FIRST) != 0u)
                        {
                            done = true;
                            return false;
                        }
                        continue;
                    }
                    if ((flags & HOST_RAY_FLAG_CULL_NON_OPAQUE) != 0u)
                    {
                        continue;
                    }
                    return true;
                }
                in_leaf = false;
            }
            if (depth == 0u)
            {
                done = true;
                return false;
            }
            depth -= 1u;
            node = stk[depth];
            if ((visits >= HOST_VISITS) || !ok)
            {
                done = true;
                return false;
            }
            visits += 1u;
            uint at = node_base + 32u * node;
            HostNodeT n;
            n.lo = asfloat(host_bvh.Load3(at));
            n.hi = asfloat(host_bvh.Load3(at + 12u));
            n.first = host_bvh.Load(at + 24u);
            n.count = host_bvh.Load(at + 28u);
            ray.tmax = best;
            if (!host_box(ray, n.lo, n.hi))
            {
                continue;
            }
            if (n.count == 0u)
            {
                // Depth-first, left then right: the right child below the left, so the pop
                // above takes the left one first.
                if (depth < HOST_STACK)
                {
                    stk[depth] = n.first + 1u;
                    depth += 1u;
                }
                if (depth < HOST_STACK)
                {
                    stk[depth] = n.first;
                    depth += 1u;
                }
                continue;
            }
            in_leaf = true;
            leaf = n.first;
            leaf_end = n.first + n.count;
        }
    }

    void Abort()
    {
        done = true;
    }

    void CommitNonOpaqueTriangleHit()
    {
        comm_inst = cand_inst;
        comm_tri = cand_tri;
        comm_t = cand_t;
        comm_bary = cand_bary;
        comm_id = cand_id;
        comm_contribution = cand_contribution;
        comm_geometry = cand_geometry;
        comm_prim = cand_prim;
        comm_copy = uint(cand_copy);
        comm_front = cand_front;
        best = cand_t;
        status = 1u;
        if ((flags & HOST_RAY_FLAG_ACCEPT_FIRST) != 0u)
        {
            done = true;
        }
    }

    // The candidate's instance fields, as its body reads them.
    uint CandidateInstanceID() { return cand_id; }
    uint CandidateInstanceContributionToHitGroupIndex() { return cand_contribution; }
    uint CandidateGeometryIndex() { return cand_geometry; }
    uint CandidatePrimitiveIndex() { return cand_prim; }
    uint CandidateInstanceIndex() { return cand_inst; }
    float CandidateTriangleRayT() { return cand_t; }
    float2 CandidateTriangleBarycentrics() { return cand_bary; }
    uint CandidateType() { return 1u; } // CANDIDATE_NON_OPAQUE_TRIANGLE (no geometry flags known)

    uint CommittedStatus() { return status; } // 1 == COMMITTED_TRIANGLE_HIT
    float CommittedRayT() { return comm_t; }
    float2 CommittedTriangleBarycentrics() { return comm_bary; }
    uint CommittedInstanceID() { return comm_id; }
    uint CommittedInstanceContributionToHitGroupIndex() { return comm_contribution; }
    uint CommittedGeometryIndex() { return comm_geometry; }
    uint CommittedPrimitiveIndex() { return comm_prim; }
    uint CommittedInstanceIndex() { return comm_inst; }
    uint CommittedCopy() { return comm_copy; }
    bool CandidateTriangleFrontFace() { return cand_front; }
    bool CommittedTriangleFrontFace() { return comm_front; }
    // This replacement's only extra: the console's normal transform. The layer's tree is in the
    // pool's (bottom-level) space and carries no instance transform, so the transform is the
    // identity here; the hit's instance/primitive/barycentrics are local and unchanged.
    float3x4 CommittedObjectToWorld3x4()
    {
        return float3x4(1.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 1.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 1.0f, 0.0f);
    }
};

#endif

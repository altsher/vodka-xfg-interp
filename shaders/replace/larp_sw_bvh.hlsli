// The layer's software BVH: the traversal a replacement includes when the device has no
// inline ray queries (DXR tier 1.0: a GTX 1660 Super). One RayQuery<> in a container makes
// CreateComputePipelineState fail on such a device, and the dispatch is either dropped or
// falls back to a console walk over structure memory nothing builds. This include is the
// other way: the layer builds its own tree from the triangles it already copies into the
// positions pool, and the shader walks it with plain loads.
//
//   #include "larp_sw_bvh.hlsli"
//   ...
//   HostHit hit;
//   if (host_trace(sw_bvh, sw_pool, origin, direction, tmax, hit)) { ... }
//
// Bindings (the declarations below come with the core):
//
//   ByteAddressBuffer   sw_bvh : register(t247, space1)   the tree
//   RWByteAddressBuffer sw_pool: register(u254, space1)   the positions pool
//
// `t247` is `crate::rt::SLOT_BVH`: a root SRV of the layer's own, *not* one of the four
// structure-view slots `t248..t251`. A root SRV there is a `RaytracingAccelerationStructure`
// to `Plan::of` and to the host's bind, which asks `rt::structure` for a host top level and
// drops the dispatch on a host that cannot make one. `t247` is a slot no title root parameter
// uses (a D3D12 root signature has at most 64) and no other host slot claims (`SLOT_TABLES`
// 252, `SLOT_SHIFTS` 253, `SLOT_MEMORY` 254, `SLOT_STRIDES` 255, the counters `u252`, the
// faults `u253`, the pool `u254`). The layer adds both root views to the interface of the
// replacements it is written for (`shader_replace::SW_TRACE`), so no `.views` file is needed
// (and none may be shipped: a declared structure view would set `Plan::structures`).
//
// The ABI is frozen with the builder (`crates/larp-gpu/src/rt/software.rs`, which writes
// exactly these bytes) and with `<analysis-note>` §4.3:
//
//   header 32 B
//     +0  uint magic 0x56425753 ("SWBV"); anything else: no tree, every ray misses
//     +4  uint node count
//     +8  uint index count (ids)
//     +12 uint node base, bytes (32-aligned)
//     +16 uint index base, bytes
//     +20 uint instance base, bytes
//     +24 uint instance count
//     +28 uint root node index (0)
//   node 32 B at node base + 32 i:
//     float3 lo; float3 hi; uint child_or_first; uint count_or_right;
//       count_or_right == 0: inner, children child_or_first and child_or_first + 1
//       count_or_right  > 0: leaf, ids child_or_first .. child_or_first + count_or_right
//   id 8 B at index base + 8 k: uint2 { instance record index, triangle }
//   instance 16 B at instance base + 16 i:
//     uint copy          the copy's first byte in the pool (0xFFFFFFFF: none)
//     uint instance_id   the title's InstanceID (its +48, low 24 bits)
//     uint contribution  its InstanceContributionToHitGroupIndex (+52, low 24 bits)
//     uint reserved
//
// A triangle resolves through the pool, not duplicated:
//
//   G     = pool.Load(copy)                  // the copy's geometry count (copy is bytes)
//   total = pool.Load(copy + 4 + 4 * G)
//   at    = copy + 4 * (G + 2) + 36 * triangle
//   v0 = asfloat(pool.Load3(at)), v1 = ... + 12, v2 = ... + 24
//
// `copy` is a byte offset (the number `u<SLOT_INSTANCES + k>` holds), and the triangles are in
// geometry order: geometry 0's, then geometry 1's, each in its index buffer's order. The
// positions are the pool's (the bottom level's space, the geometry's Transform3x4 applied);
// the boxes are in the same space. The builder applies no instance transform: the tree is the
// pool's triangles as they lie, so a caller hands `host_trace` a ray in that space.
//
// Traversal: depth-first with the sibling on an explicit stack of `RT_LOCAL_STACK` (32)
// entries, left child first (no distance ordering, `RT_LOCAL_BUDGET` = 512 node visits a ray).
// Past either bound the ray misses -- fully lit, the conservative answer -- and a ray can
// never hang the GPU. `host_trace` returns the closest hit in `[0, tmax)` (both faces culled
// as the console's walks cull: `RT_LOCAL_CULL_BACK` 1, front faces only), `host_trace_t` in
// `[tmin, tmax)`; `host_occluded` is any hit in `[0, tmax)`. `HostHit` is
// `{ float t; uint inst; uint prim; float2 bary; }`, `bary` D3D12's (b1, b2) with
// `p = (1 - b1 - b2) v0 + b1 v1 + b2 v2`, `inst` the instance record's index (not D3D12's
// InstanceID: `host_instance(bvh, inst)` gives the record).
//
// The names below may be set before this include, and map to the core's:
//
//   LARP_SW_BVH_STEPS   the node-visit cap (RT_LOCAL_BUDGET, default 512)
//   LARP_SW_BVH_STACK   the stack's entries (RT_LOCAL_STACK, default 32; the builder never
//                       makes a path longer than 28 nodes, so it cannot overflow)
//
// Moller-Trumbore with inclusive edges; a ray through an edge two triangles share meets both,
// never neither (a shared edge may count twice, never zero times).

#ifndef LARP_SW_BVH_HLSLI
#define LARP_SW_BVH_HLSLI

#ifdef LARP_SW_BVH_STEPS
#define RT_LOCAL_BUDGET LARP_SW_BVH_STEPS
#endif

#ifdef LARP_SW_BVH_STACK
#define RT_LOCAL_STACK LARP_SW_BVH_STACK
#endif

#include "rt_local_trace.hlsli"

#endif // LARP_SW_BVH_HLSLI

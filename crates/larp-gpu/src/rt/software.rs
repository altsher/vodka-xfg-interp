//! The layer's own BVH over the positions' pool: the structure the seven software-traced
//! local shadow atlas programs walk on a device with no inline ray queries.
//!
//! The layout and the traversal are frozen with `<analysis-note>` (`RT-LOCAL.md`
//! §4.3, `shaders/replace/rt_local_trace.hlsli`), whose seven replacements already read this
//! buffer at `t<crate::rt::SLOT_BVH>`; this module is the builder those replacements were
//! waiting for. It writes exactly what `rt_local_trace.hlsli` reads:
//!
//! ```text
//! t<SLOT_BVH> (root SRV), bytes:
//!   0   uint magic        0x56425753 ("SWBV"); anything else: no BVH, every ray misses
//!   4   uint node_count
//!   8   uint index_count  triangles (the id array's entries)
//!   12  uint node_base    bytes, 32-aligned
//!   16  uint index_base   bytes
//!   20  uint instance_base bytes
//!   24  uint instance_count
//!   28  uint root         the root node's index (0)
//! node (32 B at node_base + 32 i):
//!   float3 lo; float3 hi; uint child_or_first; uint count_or_right
//!     count_or_right == 0: inner, children are child_or_first and child_or_first + 1
//!     count_or_right  > 0: leaf, ids child_or_first .. child_or_first + count_or_right
//! id (8 B at index_base + 8 k): uint2 { instance record index, triangle }
//!   `triangle` is the triangle's index in that instance's pool copy, over all its
//!   geometries (the pool's own numbering, see below)
//! instance (16 B at instance_base + 16 i):
//!   uint copy          the copy's first byte in the pool (0xFFFFFFFF: none)
//!   uint instance_id   the title instance descriptor's InstanceID (+48, 24 bits)
//!   uint contribution  its InstanceContributionToHitGroupIndex (+52, 24 bits)
//!   uint reserved
//! ```
//!
//! The boxes are in the pool's own space: the triangles are the bytes the layer copies into
//! the pool, not duplicated and not transformed, and a shader intersects the ray it is given
//! against them (`rt_local_trace.hlsli`). A triangle id resolves through the pool exactly as
//! the layer's copies do:
//!
//! ```text
//! G      = pool.Load(copy)                 // the copy's geometry count (bytes = copy)
//! total  = pool.Load(copy + 4 + 4 * G)     // its triangles
//! v0     = asfloat(pool.Load3(copy + 4 * (G + 2) + 36 * tri))
//! v1     = ... + 12, v2 = ... + 24         // 36 bytes a triangle, 9 dwords
//! ```
//!
//! `copy` is a **byte** offset (the `u<SLOT_INSTANCES + k>` arrays hold the same number), and
//! the triangles are the layer's per-geometry writes in geometry order: geometry 0's
//! triangles, then geometry 1's, and so on, each in its own index buffer's order.
//!
//! # Instance fields (`RT-LOCAL.md` §4.3)
//!
//! Five of the seven programs run their own translated alpha-test body per candidate and read
//! the instance's `InstanceID` and `InstanceContributionToHitGroupIndex` beside the geometry
//! index and primitive (`host_trace_info`). The records above carry both, taken from the
//! title's own 64-byte instance descriptions as the top level was built (`+48` and `+52`, the
//! low 24 bits each). The geometry index and primitive are **not** stored: they follow from
//! the copy's header and the triangle id (`rt_local_pool_geometry` in the include). So all
//! seven alpha-test bodies have what they need, and none degrades to opaque occlusion.
//!
//! # Where the triangles come from
//!
//! Not from title memory. The layer's GPU pass ([`super::TRIANGLES`]) reads the title's vertex
//! and index buffers through the host's *copies* of them (`crate::shadow`), and most of those
//! copies are card-owned: for GTA VI, 98% of the vertices have no CPU side at all (a copy in
//! the card's memory is write-only or not mapped: `Shadow::mapped`, `Shadow::owned`). A CPU
//! decode of the title's addresses therefore fails for those, which is exactly what the first
//! run showed (275,986 of 281,182 triangles "not readable").
//!
//! So the builder reads the **pool**: the render thread copies the pool's ranges into a
//! readback buffer (one `CopyBufferRegion` a bottom level), a worker waits for that submission
//! and decodes the triangles from those bytes ([`decode_copy`]). They are the bytes the
//! shaders read, by construction, and no title address is touched.
//!
//! # Why the builder is the CPU's
//!
//! The topology is the part a GPU build gets wrong silently: a node whose box misses a child
//! drops shadow rays (light leaks) and a path longer than the shader's stack hangs the GPU.
//! Here every step is testable without a device (`cargo test -p larp-gpu --lib`), and the
//! buffer is uploaded like the layer's other tables. The cost is a stutter at a build, not a
//! wrong image; [`MAX_MB`] and the rebuild interval bound it, and the log says what it cost.
//! A GPU build can replace [`build`] later and write the same bytes through a root UAV;
//! nothing a shader sees changes.

use std::sync::atomic::{AtomicU64, Ordering};

/// "SWBV" as the buffer holds it: the bytes `53 57 42 56`, read as a uint.
pub(crate) const MAGIC: u32 = 0x5642_5753;
/// The header's bytes.
pub(crate) const HEADER_BYTES: u64 = 32;
/// One node's bytes.
pub(crate) const NODE_BYTES: u64 = 32;
/// One id's bytes: `uint2 { instance, triangle }`.
const ID_BYTES: u64 = 8;
/// One instance record's bytes.
pub(crate) const INSTANCE_BYTES: u64 = 16;
/// Entries of the traversal's stack, the same as `RT_LOCAL_STACK` in the include. [`build`]
/// never makes a path longer than this, so the shader's stack cannot overflow; the include
/// still checks (`it.sp < RT_LOCAL_STACK`) and drops a node rather than write past the end.
pub(crate) const STACK: u32 = 32;
/// Node visits a ray, the same as `RT_LOCAL_BUDGET` in the include: past it the ray misses
/// (fully lit), never a hang.
pub(crate) const BUDGET: u32 = 512;
/// Triangles a leaf may hold before it is split.
const LEAF_MOST: usize = 4;
/// The longest path a built tree has, in nodes (the root's depth is 0), below [`STACK`] so a
/// path's pushes fit: a split at this depth makes a leaf of the range, however many triangles
/// it holds.
const DEPTH_MOST: usize = 28;
const _: () = assert!(DEPTH_MOST < STACK as usize);
const _: () = assert!(BUDGET > 0);

/// The buffer's limit, `LARP_RT_BVH_MB` (MiB, 1 to 4095), default [`MAX_MB`]: over it the
/// build is skipped and the log says so (no buffer bound, so every ray misses and the atlas is
/// written fully lit -- stable, not garbage).
pub(crate) const MAX_MB: u64 = 192;

/// [`max_bytes`] by default.
pub(crate) fn max_bytes() -> u64 {
    let mb = std::env::var("LARP_RT_BVH_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(MAX_MB);
    mb << 20
}

/// How often a top-level build may rebuild the tree, `LARP_RT_BVH_MS` (0 to 600000 ms),
/// default [`EVERY_MS`]. The build runs on a worker thread and only the swap-in is the frame
/// thread's, so this is a staleness bound, not a cost bound: between builds the programs trace
/// the world of up to this long ago, which a shadow mask that accumulates over frames shows
/// as a lag, not as noise.
pub(crate) const EVERY_MS: u64 = 5000;

/// The decoded-triangles cache's limit, `LARP_RT_BVH_CACHE_MB` (MiB, 1 to 4095), default
/// [`CACHE_MB`]: over it the cache is let go and its bottoms decoded again on the next build.
pub(crate) const CACHE_MB: u64 = 256;

/// [`cache_bytes`] by default.
pub(crate) fn cache_bytes() -> u64 {
    let mb = std::env::var("LARP_RT_BVH_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(CACHE_MB);
    mb << 20
}

/// [`every_ms`] by default.
pub(crate) fn every_ms() -> u64 {
    std::env::var("LARP_RT_BVH_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms <= 600_000)
        .unwrap_or(EVERY_MS)
}

/// `LARP_RT_BVH=off` (or `0`, `false`): no tree is built; `t<SLOT_BVH>` binds a null view and
/// every ray misses (the atlas is written fully lit).
pub(crate) fn off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("LARP_RT_BVH").unwrap_or_default();
        let off = matches!(value.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false");
        if off {
            tracing::info!(
                "host ray tracing: LARP_RT_BVH=off, no software BVH is built (t<SLOT_BVH> binds a null view and every \
                 software-traced ray misses)"
            );
        }
        off
    })
}

/// One instance of the top level: its copy and the title's two fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Instance {
    /// The copy's first byte in the pool. [`NONE`] for an instance whose bottom level has no
    /// copy.
    pub copy: u32,
    /// The title instance descriptor's `InstanceID` (its `+48`, low 24 bits).
    pub instance_id: u32,
    /// Its `InstanceContributionToHitGroupIndex` (its `+52`, low 24 bits).
    pub contribution: u32,
}

/// [`Instance::copy`] for an instance whose bottom level has no copy.
pub(crate) const NONE: u32 = u32::MAX;

/// One triangle of the tree, as the builder sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tri {
    pub v: [[f32; 3]; 3],
    /// The id's `instance`: the index of the instance record.
    pub inst: u32,
    /// The id's `triangle`: its index in that instance's pool copy.
    pub prim: u32,
}

/// A built tree, ready to upload.
pub(crate) struct Built {
    pub bytes: Vec<u8>,
    pub nodes: u32,
    pub triangles: u32,
    pub instances: u32,
}

impl Built {
    pub fn mb(&self) -> f64 {
        self.bytes.len() as f64 / (1 << 20) as f64
    }
}

/// A node of the tree under construction.
#[derive(Clone, Copy, Default, Debug)]
struct Node {
    lo: [f32; 3],
    hi: [f32; 3],
    first: u32,
    count: u32,
}

/// The id array's bytes start here.
pub(crate) fn index_at(nodes: u32) -> u64 {
    HEADER_BYTES + NODE_BYTES * u64::from(nodes)
}

/// The instance records' bytes start here.
pub(crate) fn instances_at(nodes: u32, triangles: u32) -> u64 {
    (index_at(nodes) + ID_BYTES * u64::from(triangles)).next_multiple_of(16)
}

/// The bytes a tree of these counts takes.
pub(crate) fn bytes_of(nodes: u32, triangles: u32, instances: u32) -> u64 {
    instances_at(nodes, triangles) + INSTANCE_BYTES * u64::from(instances)
}

/// Grows a box with a point, `None` an empty box.
fn grow(b: Option<([f32; 3], [f32; 3])>, p: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
    Some(match b {
        None => (p, p),
        Some((mut lo, mut hi)) => {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
            (lo, hi)
        }
    })
}

/// A range's box and the box of its triangles' centroids, in one pass.
struct Measured {
    lo: [f32; 3],
    hi: [f32; 3],
    centroid_lo: [f32; 3],
    centroid_hi: [f32; 3],
}

/// [`Measured`] of the triangles `order[range]` names -- **not** `tris[range]`: `order` is
/// the permutation the splits made, and a leaf's ids are `order[range]`, so its box must be
/// measured on exactly those triangles or it would not hold them.
fn measure(order: &[u32], tris: &[Tri], range: std::ops::Range<usize>) -> Option<Measured> {
    let mut boxed = None;
    let mut clo = [f32::INFINITY; 3];
    let mut chi = [f32::NEG_INFINITY; 3];
    for &t in &order[range] {
        let t = &tris[t as usize];
        for v in t.v {
            boxed = grow(boxed, v);
        }
        for i in 0..3 {
            let c = (t.v[0][i] + t.v[1][i] + t.v[2][i]) / 3.0;
            clo[i] = clo[i].min(c);
            chi[i] = chi[i].max(c);
        }
    }
    boxed.map(|(lo, hi)| Measured { lo, hi, centroid_lo: clo, centroid_hi: chi })
}

/// The box of `tris[range]`, padded a hair: the shader's slab test multiplies the same f32
/// coordinates in another order, and a vertex exactly on a node's face must not fall out of it.
fn padded(lo: [f32; 3], hi: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let mut lo = lo;
    let mut hi = hi;
    for i in 0..3 {
        let pad = (hi[i] - lo[i]).abs() * 1e-5 + 1e-4;
        lo[i] -= pad;
        hi[i] += pad;
    }
    (lo, hi)
}

/// The tree of `tris` and the instance records: [`Built`]'s bytes exactly as
/// `rt_local_trace.hlsli` reads them. `instances` are the top level's, in its own order; every
/// `Tri::inst` must name one.
pub(crate) fn build(tris: &[Tri], instances: &[Instance]) -> Built {
    let mut order: Vec<u32> = (0..tris.len() as u32).collect();
    let mut nodes: Vec<Node> = Vec::new();
    if !tris.is_empty() {
        nodes.push(Node::default());
        build_into(&mut nodes, &mut order, tris, 0, 0..tris.len(), 0);
    }
    let triangles = order.len() as u32;
    let nodes_n = nodes.len() as u32;
    let index = index_at(nodes_n);
    let instance_at = instances_at(nodes_n, triangles);
    let mut bytes = vec![0u8; bytes_of(nodes_n, triangles, instances.len() as u32) as usize];
    let put = |bytes: &mut Vec<u8>, at: u64, v: u32| {
        bytes[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    };
    put(&mut bytes, 0, MAGIC);
    put(&mut bytes, 4, nodes_n);
    put(&mut bytes, 8, triangles);
    put(&mut bytes, 12, HEADER_BYTES as u32);
    put(&mut bytes, 16, index as u32);
    put(&mut bytes, 20, instance_at as u32);
    put(&mut bytes, 24, instances.len() as u32);
    put(&mut bytes, 28, 0);
    for (i, n) in nodes.iter().enumerate() {
        let at = HEADER_BYTES + NODE_BYTES * i as u64;
        for (k, v) in n.lo.iter().chain(n.hi.iter()).enumerate() {
            bytes[at as usize + 4 * k..at as usize + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        put(&mut bytes, at + 24, n.first);
        put(&mut bytes, at + 28, n.count);
    }
    for (i, &t) in order.iter().enumerate() {
        let at = index + ID_BYTES * i as u64;
        let t = &tris[t as usize];
        put(&mut bytes, at, t.inst);
        put(&mut bytes, at + 4, t.prim);
    }
    for (i, inst) in instances.iter().enumerate() {
        let at = instance_at + INSTANCE_BYTES * i as u64;
        put(&mut bytes, at, inst.copy);
        put(&mut bytes, at + 4, inst.instance_id);
        put(&mut bytes, at + 8, inst.contribution);
    }
    Built { bytes, nodes: nodes_n, triangles, instances: instances.len() as u32 }
}

/// Fills `slot` with the node of `order[range]` (the permutations of `tris` the leaf order
/// reads), and its descendants. `nodes[slot]` is allocated by the caller; a leaf's ids are
/// `order[range]`, which stays contiguous because the range is only ever cut, never reordered
/// across its halves.
fn build_into(
    nodes: &mut Vec<Node>,
    order: &mut [u32],
    tris: &[Tri],
    slot: usize,
    range: std::ops::Range<usize>,
    depth: usize,
) {
    let Some(measured) = measure(order, tris, range.clone()) else {
        nodes[slot] = Node { lo: [0.0; 3], hi: [0.0; 3], first: range.start as u32, count: 0 };
        return;
    };
    let (lo, hi) = padded(measured.lo, measured.hi);
    let n = range.len();
    let mut split = None;
    if n > LEAF_MOST && depth < DEPTH_MOST {
        // The widest axis of the triangles' centroids, split at the median: balanced by
        // construction (the depth is log2(n / LEAF_MOST) plus a level at most), and the leaves
        // of a split are spatially near each other. Not SAH: a correct tree first.
        let (clo, chi) = (measured.centroid_lo, measured.centroid_hi);
        let axis = (0..3).max_by(|&a, &b| (chi[a] - clo[a]).total_cmp(&(chi[b] - clo[b])));
        if let Some(axis) = axis.filter(|&a| chi[a] > clo[a]) {
            let centroid = |t: u32| {
                let t = &tris[t as usize];
                (t.v[0][axis] + t.v[1][axis] + t.v[2][axis]) / 3.0
            };
            let mid = n / 2;
            order[range.clone()].select_nth_unstable_by(mid, |a, b| centroid(*a).total_cmp(&centroid(*b)));
            let at = range.start + mid;
            debug_assert!(at > range.start && at < range.end);
            split = Some(at);
        }
    }
    let Some(at) = split else {
        nodes[slot] = Node { lo, hi, first: range.start as u32, count: n as u32 };
        return;
    };
    // Both children next to each other, so the ABI's "left and left+1" holds: the left child
    // is the next node, the right one after it. Their subtrees follow.
    let left = nodes.len() as u32;
    nodes.push(Node::default());
    nodes.push(Node::default());
    nodes[slot] = Node { lo, hi, first: left, count: 0 };
    build_into(nodes, order, tris, left as usize, range.start..at, depth + 1);
    build_into(nodes, order, tris, left as usize + 1, at..range.end, depth + 1);
}

/// The deepest path of `built`'s tree (the root's depth is 0): it must stay below [`STACK`].
#[cfg(test)]
pub(crate) fn depth(bytes: &[u8]) -> usize {
    fn walk(bytes: &[u8], node: usize, depth: usize, most: &mut usize) {
        *most = (*most).max(depth);
        let at = HEADER_BYTES as usize + NODE_BYTES as usize * node;
        let count = u32::from_le_bytes(bytes[at + 28..at + 32].try_into().unwrap());
        if count != 0 {
            return;
        }
        let first = u32::from_le_bytes(bytes[at + 24..at + 28].try_into().unwrap()) as usize;
        walk(bytes, first, depth + 1, most);
        walk(bytes, first + 1, depth + 1, most);
    }
    let nodes = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let mut most = 0;
    if nodes > 0 {
        walk(bytes, 0, 0, &mut most);
    }
    most
}

/// Every node's box must hold its children's: the invariant a shadow ray depends on.
#[cfg(test)]
pub(crate) fn check_boxes(bytes: &[u8]) -> Result<(), String> {
    fn read_f3(bytes: &[u8], at: usize) -> [f32; 3] {
        std::array::from_fn(|i| f32::from_le_bytes(bytes[at + 4 * i..at + 4 * i + 4].try_into().unwrap()))
    }
    let nodes = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    for n in 0..nodes {
        let at = HEADER_BYTES as usize + NODE_BYTES as usize * n;
        let (lo, hi) = (read_f3(bytes, at), read_f3(bytes, at + 12));
        let first = u32::from_le_bytes(bytes[at + 24..at + 28].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(bytes[at + 28..at + 32].try_into().unwrap()) as usize;
        if k == 0 {
            if first + 1 >= nodes {
                return Err(format!("node {n}: child {} out of {nodes}", first + 1));
            }
            for c in [first, first + 1] {
                let cat = HEADER_BYTES as usize + NODE_BYTES as usize * c;
                let (clo, chi) = (read_f3(bytes, cat), read_f3(bytes, cat + 12));
                for i in 0..3 {
                    if clo[i] < lo[i] || chi[i] > hi[i] {
                        return Err(format!("node {n} {lo:?}..{hi:?} does not hold child {c} {clo:?}..{chi:?}"));
                    }
                }
            }
        } else if first + k > count {
            return Err(format!("node {n}: leaf {}..{} past {count} ids", first, first + k));
        }
    }
    Ok(())
}

/// The triangles of one pool copy, from the copy's bytes (a readback of the pool): the
/// header's geometry count and total, then 36 bytes a triangle, exactly what
/// `rt_local_pool_triangle` in the include reads. `None` when the header is not a copy's (no
/// copy, a geometry count that is not 1 to 64, a total that does not fit the bytes).
pub(crate) fn decode_copy(bytes: &[u8]) -> Option<Vec<[[f32; 3]; 3]>> {
    let word = |at: usize| -> Option<u32> { Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?)) };
    let geometries = word(0)?;
    if geometries == 0 || geometries > 64 {
        return None;
    }
    let total = word(4 + 4 * geometries as usize)?;
    let at = 4 * (geometries as usize + 2);
    if total > 1 << 26 || at as u64 + 36 * u64::from(total) > bytes.len() as u64 {
        return None;
    }
    let float = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let mut triangles = Vec::with_capacity(total as usize);
    for p in 0..total as usize {
        let o = at + 36 * p;
        triangles.push([
            [float(o), float(o + 4), float(o + 8)],
            [float(o + 12), float(o + 16), float(o + 20)],
            [float(o + 24), float(o + 28), float(o + 32)],
        ]);
    }
    Some(triangles)
}

/// Counts of the builds, for the report: queued for the worker, swapped in, skipped because
/// the geometry was unchanged, skipped because a build was in flight, over the size limit,
/// off, not due yet, and failed.
pub(crate) const B_QUEUED: usize = 0;
pub(crate) const B_SWAPPED: usize = 1;
pub(crate) const B_UNCHANGED: usize = 2;
pub(crate) const B_IN_FLIGHT: usize = 3;
pub(crate) const B_SKIPPED_MEMORY: usize = 4;
pub(crate) const B_SKIPPED_OFF: usize = 5;
pub(crate) const B_SKIPPED_INTERVAL: usize = 6;
pub(crate) const B_FAILED: usize = 7;
pub(crate) static COUNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Adds to a count ([`COUNT`]).
pub(crate) fn counted(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Ordering::Relaxed);
}

/// The counts since the last report.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn counts() -> [u64; 8] {
    COUNT.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// A reference traversal, the same algorithm as `rt_local_trace.hlsli`: for the tests, and to
/// say in the report what the shader does. One nearest hit in `[tmin, tmax)`, both faces
/// culled the way `RT_LOCAL_CULL_BACK` culls (front faces only), the left child first, the
/// sibling on a [`STACK`]-entry stack, and at most [`BUDGET`] node visits; `(hit, node
/// visits)`.
#[cfg(test)]
pub(crate) fn trace(
    bytes: &[u8],
    pool: &[u8],
    o: [f32; 3],
    d: [f32; 3],
    tmin: f32,
    tmax: f32,
) -> (Option<(f32, u32, u32, [f32; 2])>, u32) {
    let nodes = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let node_base = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let index_base = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let inst_base = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let root = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let mut best: Option<(f32, u32, u32, [f32; 2])> = None;
    if nodes == 0 || count == 0 {
        return (None, 0);
    }
    let tiny = |x: f32| if x.abs() < 1e-20 { if x < 0.0 { -1e-20 } else { 1e-20 } } else { x };
    let inv = [1.0 / tiny(d[0]), 1.0 / tiny(d[1]), 1.0 / tiny(d[2])];
    let mut lo_t = tmin.max(0.0);
    let mut hi_t = tmax;
    let slab = |lo: [f32; 3], hi: [f32; 3], lim: f32| -> Option<f32> {
        let mut t0 = lo_t;
        let mut t1 = lim;
        for i in 0..3 {
            let a = (lo[i] - o[i]) * inv[i];
            let b = (hi[i] - o[i]) * inv[i];
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        (t0 <= t1).then_some(t0)
    };
    let read_f3 = |at: usize| -> [f32; 3] {
        std::array::from_fn(|i| f32::from_le_bytes(bytes[at + 4 * i..at + 4 * i + 4].try_into().unwrap()))
    };
    let mut stack = [0u32; STACK as usize];
    let mut sp = 0usize;
    let mut visits = 0u32;
    let mut node = root;
    let mut leaf = 0usize;
    let mut leaf_end = 0usize;
    loop {
        // The next id of the leaf being walked, if any.
        while leaf < leaf_end {
            let at = index_base as usize + ID_BYTES as usize * leaf;
            leaf += 1;
            let inst = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let prim = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
            let copy = u32::from_le_bytes(bytes[inst_base as usize + 16 * inst as usize..][..4].try_into().unwrap());
            if copy == NONE {
                continue;
            }
            let g = u32::from_le_bytes(pool[copy as usize..][..4].try_into().unwrap());
            if g == 0 || g > 64 {
                continue;
            }
            let total = u32::from_le_bytes(pool[copy as usize + 4 + 4 * g as usize..][..4].try_into().unwrap());
            if prim >= total {
                continue;
            }
            let at = copy as usize + 4 * (g as usize + 2) + 36 * prim as usize;
            let v: [[f32; 3]; 3] = std::array::from_fn(|j| {
                std::array::from_fn(|i| f32::from_le_bytes(pool[at + 12 * j + 4 * i..][..4].try_into().unwrap()))
            });
            let lim = best.map_or(hi_t, |b| b.0);
            if let Some((t, u, w)) = hit(o, d, v, tmin.max(0.0), lim) {
                best = Some((t, inst, prim, [u, w]));
            }
        }
        if nodes == 0 {
            break;
        }
        // Visit nodes until one is a leaf the ray meets, or the stack empties. The shader
        // spends a unit of its budget a node.
        loop {
            if visits >= BUDGET {
                return (best, visits);
            }
            visits += 1;
            let at = node_base as usize + NODE_BYTES as usize * node as usize;
            let (lo, hi) = (read_f3(at), read_f3(at + 12));
            let child = u32::from_le_bytes(bytes[at + 24..][..4].try_into().unwrap());
            let k = u32::from_le_bytes(bytes[at + 28..][..4].try_into().unwrap());
            let lim = best.map_or(hi_t, |b| b.0);
            let meets = slab(lo, hi, lim);
            if k > 0 {
                if meets.is_some() {
                    leaf = child as usize;
                    leaf_end = (child + k) as usize;
                    break;
                }
            } else if meets.is_some() {
                if sp < STACK as usize {
                    stack[sp] = child + 1;
                    sp += 1;
                }
                node = child;
                continue;
            }
            if sp == 0 {
                return (best, visits);
            }
            sp -= 1;
            node = stack[sp];
        }
    }
    (best, visits)
}

/// Möller–Trumbore, front faces only (`det > 1e-7`, as `RT_LOCAL_CULL_BACK` has it), `t` in
/// `[tmin, tmax)`; `(t, u, v)`.
#[cfg(test)]
fn hit(o: [f32; 3], d: [f32; 3], v: [[f32; 3]; 3], tmin: f32, tmax: f32) -> Option<(f32, f32, f32)> {
    let e1: [f32; 3] = std::array::from_fn(|i| v[1][i] - v[0][i]);
    let e2: [f32; 3] = std::array::from_fn(|i| v[2][i] - v[0][i]);
    let p: [f32; 3] = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
    let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if det <= 1e-7 {
        return None;
    }
    let inv = 1.0 / det;
    let tv: [f32; 3] = std::array::from_fn(|i| o[i] - v[0][i]);
    let u = (tv[0] * p[0] + tv[1] * p[1] + tv[2] * p[2]) * inv;
    if u < 0.0 || u > 1.0 {
        return None;
    }
    let q: [f32; 3] = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]];
    let w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if w < 0.0 || u + w > 1.0 {
        return None;
    }
    let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    (t >= tmin && t < tmax).then_some((t, u, w))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(v: [[f32; 3]; 3], inst: u32, prim: u32) -> Tri {
        Tri { v, inst, prim }
    }

    fn instance(copy: u32) -> Instance {
        Instance { copy, instance_id: 7, contribution: 3 }
    }

    /// The pool's copy of `tris`, as `TRIANGLES` writes it: G = 1, one first, the total, then
    /// 36 bytes a triangle.
    fn pool(tris: &[[[f32; 3]; 3]]) -> Vec<u8> {
        let mut bytes = vec![0u8; 4 * 3 + 36 * tris.len()];
        bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&0u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&(tris.len() as u32).to_le_bytes());
        for (p, t) in tris.iter().enumerate() {
            for (j, v) in t.iter().enumerate() {
                for (i, x) in v.iter().enumerate() {
                    let at = 12 + 36 * p + 12 * j + 4 * i;
                    bytes[at..at + 4].copy_from_slice(&x.to_le_bytes());
                }
            }
        }
        bytes
    }

    /// A triangle facing +z.
    fn front() -> [[f32; 3]; 3] {
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    }

    #[test]
    fn the_header_and_a_leaf_are_as_the_include_reads_them() {
        let tris = vec![tri(front(), 0, 0)];
        let built = build(&tris, &[instance(0)]);
        let u32at = |at: usize| u32::from_le_bytes(built.bytes[at..at + 4].try_into().unwrap());
        assert_eq!(u32at(0), MAGIC);
        assert_eq!(u32at(4), 1, "one node");
        assert_eq!(u32at(8), 1, "one id");
        assert_eq!(u32at(12), 32, "node base");
        assert_eq!(u32at(16) as u64, index_at(1), "index base");
        assert_eq!(u32at(20) as u64, instances_at(1, 1), "instance base");
        assert_eq!(u32at(24), 1, "one instance");
        assert_eq!(u32at(28), 0, "root");
        // The root is a leaf of one id {0, 0}, and its box holds the triangle.
        let at = HEADER_BYTES as usize;
        assert_eq!(u32at(at + 24), 0);
        assert_eq!(u32at(at + 28), 1);
        let lo: [f32; 3] = std::array::from_fn(|i| f32::from_le_bytes(built.bytes[at + 4 * i..][..4].try_into().unwrap()));
        let hi: [f32; 3] =
            std::array::from_fn(|i| f32::from_le_bytes(built.bytes[at + 12 + 4 * i..][..4].try_into().unwrap()));
        assert!(lo[0] <= 0.0 && lo[1] <= 0.0 && hi[0] >= 1.0 && hi[1] >= 1.0, "{lo:?}..{hi:?}");
        let index = index_at(1) as usize;
        assert_eq!(u32at(index), 0, "instance record 0");
        assert_eq!(u32at(index + 4), 0, "triangle 0");
        let inst = instances_at(1, 1) as usize;
        assert_eq!(u32at(inst), 0, "copy at 0");
        assert_eq!(u32at(inst + 4), 7, "InstanceID");
        assert_eq!(u32at(inst + 8), 3, "contribution");
        check_boxes(&built.bytes).unwrap();
    }

    #[test]
    fn a_pool_copy_decodes_to_the_triangles_the_shader_reads() {
        // A copy of three triangles, as TRIANGLES writes it: G = 1, one first, the total, then
        // 36 bytes a triangle.
        let tris = [front(), [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]], [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]]];
        let copy = pool(&tris);
        let decoded = decode_copy(&copy).expect("a copy's bytes decode");
        assert_eq!(decoded.len(), 3);
        for (d, t) in decoded.iter().zip(tris.iter()) {
            assert_eq!(d, t);
        }
        // Not a copy: no geometries, a geometry count past 64, a total past the bytes.
        let mut wrong = copy.clone();
        wrong[0] = 0;
        assert!(decode_copy(&wrong).is_none());
        let mut wrong = copy.clone();
        wrong[0] = 65;
        assert!(decode_copy(&wrong).is_none());
        assert!(decode_copy(&copy[..copy.len() - 36]).is_none());
        assert!(decode_copy(&[]).is_none());
    }

    #[test]
    fn a_ray_from_outside_hits_the_front_face() {
        let tris = vec![tri(front(), 0, 0)];
        let built = build(&tris, &[instance(0)]);
        let pool = pool(&[front()]);
        let (best, _) = trace(&built.bytes, &pool, [0.2, 0.2, 3.0], [0.0, 0.0, -1.0], 0.0, 100.0);
        let (t, inst, prim, bary) = best.expect("the ray meets the front of the triangle at z = 0");
        assert!((t - 3.0).abs() < 1e-4, "t = {t}");
        assert_eq!((inst, prim), (0, 0));
        assert!((bary[0] - 0.2).abs() < 1e-4 && (bary[1] - 0.2).abs() < 1e-4, "bary = {bary:?}");
        // The same ray from behind is culled (`RT_LOCAL_CULL_BACK`), as the console's walks do.
        let (back, _) = trace(&built.bytes, &pool, [0.2, 0.2, -3.0], [0.0, 0.0, 1.0], 0.0, 100.0);
        assert!(back.is_none(), "a back face is not a hit");
    }

    #[test]
    fn a_ray_that_misses_returns_nothing() {
        let tris = vec![tri(front(), 0, 0)];
        let built = build(&tris, &[instance(0)]);
        let pool = pool(&[front()]);
        let o = [2.0, 2.0, 3.0];
        assert!(trace(&built.bytes, &pool, o, [0.0, 0.0, -1.0], 0.0, 100.0).0.is_none(), "past the box");
        assert!(trace(&built.bytes, &pool, [0.2, 0.2, 3.0], [0.0, 0.0, -1.0], 0.0, 2.0).0.is_none(), "tmax before it");
        assert!(trace(&built.bytes, &pool, [0.2, 0.2, 3.0], [0.0, 0.0, -1.0], 3.5, 100.0).0.is_none(), "tmin past it");
        // An instance whose bottom level has no copy draws nothing.
        let built = build(&tris, &[instance(NONE)]);
        assert!(trace(&built.bytes, &pool, [0.2, 0.2, 3.0], [0.0, 0.0, -1.0], 0.0, 100.0).0.is_none());
        // An empty tree.
        let empty = build(&[], &[]);
        assert_eq!(empty.nodes, 0);
        assert!(trace(&empty.bytes, &[], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0], 0.0, 100.0).0.is_none());
    }

    #[test]
    fn every_leaf_holds_the_triangles_it_names() {
        // Random, world-wide triangles: neighbours in index order are nowhere near each other,
        // which is what makes a box measured on the wrong subset miss its own triangles. (A
        // grid, laid out spatially, hides that: the old decode's test did.)
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 400.0 - 200.0
        };
        let tris: Vec<Tri> = (0..4000)
            .map(|i| {
                let (x, y, z) = (rnd(), rnd(), rnd());
                tri([[x, y, z], [x + rnd() * 0.1, y, z], [x, y + rnd() * 0.1, z]], 0, i)
            })
            .collect();
        let built = build(&tris, &[instance(0)]);
        let node_at = |n: usize| HEADER_BYTES as usize + NODE_BYTES as usize * n;
        let index = index_at(built.nodes) as usize;
        let mut leaves = 0;
        for n in 0..built.nodes as usize {
            let at = node_at(n);
            let first = u32::from_le_bytes(built.bytes[at + 24..][..4].try_into().unwrap()) as usize;
            let k = u32::from_le_bytes(built.bytes[at + 28..][..4].try_into().unwrap()) as usize;
            if k == 0 {
                continue;
            }
            leaves += 1;
            let lo: [f32; 3] =
                std::array::from_fn(|i| f32::from_le_bytes(built.bytes[at + 4 * i..][..4].try_into().unwrap()));
            let hi: [f32; 3] =
                std::array::from_fn(|i| f32::from_le_bytes(built.bytes[at + 12 + 4 * i..][..4].try_into().unwrap()));
            for e in first..first + k {
                let prim = u32::from_le_bytes(built.bytes[index + 8 * e + 4..][..4].try_into().unwrap());
                for v in tris[prim as usize].v {
                    for i in 0..3 {
                        assert!(
                            v[i] >= lo[i] && v[i] <= hi[i],
                            "leaf {n} {lo:?}..{hi:?} does not hold vertex {v:?} of triangle {prim}"
                        );
                    }
                }
            }
        }
        assert!(leaves > 1, "a tree of leaves");
        check_boxes(&built.bytes).unwrap();
        assert!(depth(&built.bytes) <= STACK as usize);
    }

    #[test]
    fn every_node_holds_its_children_and_every_triangle_is_in_one_leaf() {
        let mut tris = Vec::new();
        for i in 0..64 {
            let x = (i % 8) as f32 * 2.0;
            let y = (i / 8) as f32 * 2.0;
            tris.push(tri([[x, y, 0.0], [x + 1.0, y, 0.0], [x, y + 1.0, 0.0]], 0, i));
        }
        let built = build(&tris, &[instance(0)]);
        assert!(built.nodes > 1, "64 triangles split");
        check_boxes(&built.bytes).unwrap();
        assert!(depth(&built.bytes) <= STACK as usize, "a path fits the stack: {}", depth(&built.bytes));
        let index = index_at(built.nodes) as usize;
        let mut seen = vec![0u32; 64];
        for n in 0..built.nodes as usize {
            let at = HEADER_BYTES as usize + NODE_BYTES as usize * n;
            let first = u32::from_le_bytes(built.bytes[at + 24..][..4].try_into().unwrap()) as usize;
            let k = u32::from_le_bytes(built.bytes[at + 28..][..4].try_into().unwrap()) as usize;
            if k == 0 {
                assert!(n + 2 < built.nodes as usize, "inner node {n} has children");
                continue;
            }
            assert!(k <= LEAF_MOST, "leaf {n} holds {k}");
            for e in first..first + k {
                let p = u32::from_le_bytes(built.bytes[index + 8 * e + 4..][..4].try_into().unwrap());
                seen[p as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "each triangle once: {seen:?}");
    }

    #[test]
    #[ignore = "measures a full rebuild (decode, assemble, split) at three sizes; --ignored --nocapture"]
    fn a_rebuild_costs_decode_plus_assemble_plus_split() {
        for n in [281_182u32, 1_000_000, 4_000_000] {
            // A pool copy of `n` triangles, as the readback holds it: G = 1, one first, the
            // total, 36 bytes a triangle.
            let mut copy = vec![0u8; 4 * 3 + 36 * n as usize];
            copy[0..4].copy_from_slice(&1u32.to_le_bytes());
            copy[4..8].copy_from_slice(&0u32.to_le_bytes());
            copy[8..12].copy_from_slice(&n.to_le_bytes());
            let mut seed = 0x9e37_79b9u32;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32) * 4000.0 - 2000.0
            };
            for p in 0..n as usize {
                for v in 0..9 {
                    let at = 12 + 36 * p + 4 * v;
                    copy[at..at + 4].copy_from_slice(&rnd().to_le_bytes());
                }
            }
            let began = std::time::Instant::now();
            let decoded = decode_copy(&copy).expect("the copy decodes");
            let decode = began.elapsed();
            let began = std::time::Instant::now();
            let mut list = Vec::with_capacity(n as usize);
            for (p, v) in decoded.iter().enumerate() {
                list.push(Tri { v: *v, inst: 0, prim: p as u32 });
            }
            let assemble = began.elapsed();
            let began = std::time::Instant::now();
            let built = build(&list, &[instance(0)]);
            let split = began.elapsed();
            println!(
                "triangles {n} readback {:.1} MB: decode {:.0} ms, assemble {:.0} ms, split {:.0} ms, tree {:.1} MB ({} nodes, {} ids, depth {})",
                copy.len() as f64 / (1 << 20) as f64,
                decode.as_secs_f64() * 1000.0,
                assemble.as_secs_f64() * 1000.0,
                split.as_secs_f64() * 1000.0,
                built.mb(),
                built.nodes,
                built.triangles,
                depth(&built.bytes)
            );
        }
    }

    #[test]
    #[ignore = "measures the builder at 1M and 4M triangles; run with --ignored --nocapture"]
    fn the_builder_at_a_million_and_four_million_triangles() {
        // A world's worth of small, spread-out triangles: what a frame's pool holds.
        for n in [1_000_000u32, 4_000_000] {
            let mut seed = 0x1234_5678u32;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32) * 4000.0 - 2000.0
            };
            let tris: Vec<Tri> = (0..n)
                .map(|i| {
                    let (x, y, z) = (rnd(), rnd(), rnd());
                    tri([[x, y, z], [x + 0.5, y, z], [x, y + 0.5, z]], 0, i)
                })
                .collect();
            let instances = vec![instance(0)];
            let began = std::time::Instant::now();
            let built = build(&tris, &instances);
            let ms = began.elapsed().as_secs_f64() * 1000.0;
            println!(
                "triangles {} nodes {} bytes {} ({:.1} MB) in {:.0} ms, depth {}",
                built.triangles,
                built.nodes,
                built.bytes.len(),
                built.mb(),
                ms,
                depth(&built.bytes)
            );
            check_boxes(&built.bytes).unwrap();
        }
    }

    #[test]
    fn the_visit_budget_stops_a_ray_and_never_hangs() {
        // A tree of many nodes; a ray through all of them. The traversal returns what it has
        // when the budget runs out, and always terminates.
        let tris: Vec<Tri> = (0..2000)
            .map(|i| tri([[i as f32, 0.0, 0.0], [i as f32 + 0.5, 0.0, 0.0], [i as f32, 0.5, 0.0]], 0, i))
            .collect();
        let built = build(&tris, &[instance(0)]);
        let copy: Vec<[[f32; 3]; 3]> = tris.iter().map(|t| t.v).collect();
        let (best, visits) = trace(&built.bytes, &pool(&copy), [10.25, 0.25, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0);
        assert!(visits <= BUDGET, "visits {visits}");
        assert!(best.is_some(), "the ray meets triangle 10 before the budget runs out");
        assert_eq!(best.unwrap().2, 10);
    }
}

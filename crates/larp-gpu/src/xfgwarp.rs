//! Forward-splat extrapolator for the XFG presenter.
//!
//! Each predicted picture is made in passes: scatter the current picture's
//! pixels forward along the title's motion vectors (nearest depth wins each
//! destination cell), resolve colour by bilinear sampling the current picture
//! at the winning source position, then fill disocclusion holes with a
//! push-pull colour pyramid built from the splatted pixels.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::dlssfg::Camera;
use crate::host::{compile, transition};

const SOURCE: &str = include_str!("xfgwarp.hlsl");
const HEAPS: usize = 16;
const DESCS: u32 = 512;
const CONSTANTS: usize = 62;
const LEVELS: usize = 5;
const PER_PASS: u32 = 7;
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const AUX_FMT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

pub(crate) struct Frame<'a> {
    pub current: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub depth: &'a ID3D12Resource,
    pub outputs: &'a [ID3D12Resource],
    /// Index of `outputs[0]` in the batch (`k` for the time fraction) and the
    /// batch's total prediction count; lets one batch be submitted in parts
    /// with separate fences while each picture keeps its own time fraction.
    pub first_k: u32,
    pub total: u32,
    /// 0: normal predictions (each output at `(k+1)/(total+1)` of the
    /// predicted next interval). 1: forward half of the interpolation mod (time
    /// `(k+1)/(total+1)` between the current and next real frame). 2: backward
    /// half (time `(k+1)/(total+1) - 1`, negative, from the next real frame
    /// back toward the current one).
    pub interp: u8,
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    /// Grid the title's motion-vector values are in pixels of.
    pub vectors_grid: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
    /// Extrapolation time per unit of `k / (count + 1)`: the planned display
    /// spacing over the wall time between the two input pictures.
    pub time_scale: f32,
    pub camera_prev2: Option<Camera>,
    pub camera_prev: Option<Camera>,
    pub camera_curr: Option<Camera>,
    /// Capture time from camera_prev to camera_curr, and from camera_prev2 to
    /// camera_prev, in ms.
    pub camera_dt_ms: Option<f32>,
    pub camera_dt_prev_ms: Option<f32>,
    /// Near and far plane of the title's projection (depth linearisation).
    pub near: f32,
    pub far: f32,
    /// Skip the pass-9 inverse warp and always use the forward-splat passes
    /// 0..6 (used to test one current-interval motion field for all shots).
    pub force_splat: bool,
}

/// One endpoint of a dual-source interpolation pass.
pub(crate) struct DualSide<'a> {
    pub current: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub depth: &'a ID3D12Resource,
    pub vectors_size: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub depth_inverted: bool,
    pub near: f32,
    pub far: f32,
    /// Rotation homography from this endpoint's camera to the previous real
    /// frame (old side: B->A, new side: C->B).
    pub hba: [f32; 9],
}

/// One output picture of a dual-source interpolation batch.
pub(crate) struct DualShot<'a> {
    pub out: &'a ID3D12Resource,
    /// Content time between old (0) and new (1): outputs at tau = (k+1)/(n+1).
    pub tau: f32,
    /// Rotation homography from the interpolated view F(tau) to the newer
    /// endpoint's camera (the older side's F->B is H_CtoB * H_FtoC in-shader).
    pub hfb_new: [f32; 9],
}

pub(crate) struct DualFrame<'a> {
    pub old: DualSide<'a>,
    pub new: DualSide<'a>,
    pub shots: &'a [DualShot<'a>],
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
}

pub(crate) struct DualHomographies {
    pub hba_old: [f32; 9],
    pub hba_new: [f32; 9],
    pub hfb_new: [f32; 9],
}

/// Homographies for one dual-source interpolation shot at content time tau
/// between camera B (old) and camera C (new), with A the real frame before B.
/// F(tau) is the geodesic camera orientation between B and C; the new side
/// warps from C with (F->C, C->B) and the old side from B with
/// (F->B = C->B * F->C, B->A).
pub(crate) fn dual_homographies(
    cam_a: &Camera,
    cam_b: &Camera,
    cam_c: &Camera,
    size: [u32; 2],
    tau: f32,
    dt_ab: Option<f32>,
    dt_bc: Option<f32>,
    acc_gain: f64,
) -> Option<DualHomographies> {
    let (hba_new, _hbc_new, hfb_new, theta_bc, _acc) =
        camera_homographies(None, cam_b, cam_c, size, tau - 1.0, dt_bc, None, acc_gain)?;
    let (hba_old, _hbc_old, _hfb_old, theta_ab, _acc2) =
        camera_homographies(None, cam_a, cam_b, size, 0.0, dt_ab, None, 0.0)?;
    // Match the single-source per-use rotation gate (backwarp_max_deg): the
    // rotations from B->F (tau of B->C) and C->F ((1-tau) of B->C), and B's
    // reference flow B->A used for the residual at tau, must stay in range.
    let max_deg = f64::from(backwarp_max_deg());
    let tau64 = f64::from(tau.clamp(0.0, 1.0));
    if f64::from(theta_bc) * tau64.max(1.0 - tau64) > max_deg
        || f64::from(theta_ab) * tau64 > max_deg
    {
        return None;
    }
    Some(DualHomographies { hba_old, hba_new, hfb_new })
}

struct HeapSlot {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for HeapSlot {}
unsafe impl Sync for HeapSlot {}

struct Scratch {
    size: [u32; 2],
    format: DXGI_FORMAT,
    keys: ID3D12Resource,
    aux: ID3D12Resource,
    /// levels[i] is pyramid level i + 1 (half resolution per level).
    levels: Vec<ID3D12Resource>,
    /// sizes[0] = output size, sizes[i] = level i size.
    sizes: Vec<[u32; 2]>,
}

impl Scratch {
    fn make(host: &crate::host::Host, size: [u32; 2], format: DXGI_FORMAT) -> Result<Scratch, String> {
        let keys = make_tex(host, &tex_desc(size, DXGI_FORMAT_R32_UINT, true), "keys")?;
        let aux = make_tex(host, &tex_desc(size, DXGI_FORMAT_R32_UINT, true), "aux")?;
        let mut sizes = vec![size];
        let mut levels = Vec::with_capacity(LEVELS);
        for _ in 0..LEVELS {
            let last = *sizes.last().unwrap();
            let next = [(last[0].div_ceil(2)).max(1), (last[1].div_ceil(2)).max(1)];
            sizes.push(next);
            levels.push(make_tex(host, &tex_desc(next, AUX_FMT, true), "level")?);
        }
        Ok(Scratch { size, format, keys, aux, levels, sizes })
    }
}

fn tex_desc(size: [u32; 2], format: DXGI_FORMAT, uav: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    }
}

fn make_tex(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, what: &str) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed resource creation.
    match unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, REST, None, &mut made)
    } {
        Ok(()) => made.ok_or_else(|| format!("{what}: no texture")),
        Err(e) => Err(format!("{what}: {e}")),
    }
}

pub(crate) struct Generator {
    root: ID3D12RootSignature,
    pipelines: Vec<ID3D12PipelineState>,
    heaps: Vec<HeapSlot>,
    step: u32,
    next: AtomicU32,
    scratch: Mutex<Option<Scratch>>,
    said: OnceLock<()>,
    dual_said: OnceLock<()>,
    camera_said: OnceLock<()>,
    cam_frames: AtomicU64,
    cam_ok: AtomicU64,
    cam_reject: AtomicU64,
    cam_accel: AtomicU64,
    cam_local: AtomicU64,
}

// SAFETY: as `HeapSlot`; pipelines and root signature are immutable and the
// scratch resources are guarded by a mutex.
unsafe impl Send for Generator {}
unsafe impl Sync for Generator {}

fn srv_texture(resource: &ID3D12Resource, format: DXGI_FORMAT, cpu: D3D12_CPU_DESCRIPTOR_HANDLE, device: &ID3D12Device) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    // SAFETY: a live resource and a slot of a shader-visible heap; plain view creation.
    unsafe { device.CreateShaderResourceView(resource, Some(&desc), cpu) };
}

fn uav_texture(resource: &ID3D12Resource, format: DXGI_FORMAT, cpu: D3D12_CPU_DESCRIPTOR_HANDLE, device: &ID3D12Device) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    // SAFETY: as above.
    unsafe { device.CreateUnorderedAccessView(resource, None, Some(&desc), cpu) };
}

fn depth_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D24_UNORM_S8_UINT => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        other => other,
    }
}

fn bar(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    from: D3D12_RESOURCE_STATES,
    to: D3D12_RESOURCE_STATES,
) {
    if from != to {
        // SAFETY: live resource with caller-tracked state in the open list.
        unsafe { list.ResourceBarrier(&[transition(res, from, to)]) };
    }
}

const IDENT: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0; 3] }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rotate_vec(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

#[derive(Clone, Copy)]
struct Axes {
    r: [f64; 3],
    u: [f64; 3],
    b: [f64; 3],
}

impl Axes {
    fn list(self) -> [[f64; 3]; 3] {
        [self.r, self.u, self.b]
    }
}

fn axes_of(cam: &Camera) -> Option<(Axes, f64, f64)> {
    let m = cam.matrix;
    let row = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
    let axes = Axes { r: row(0), u: row(1), b: row(2) };
    for v in [axes.r, axes.u, axes.b] {
        if !v.iter().all(|x| x.is_finite()) || (dot3(v, v) - 1.0).abs() > 0.08 {
            return None;
        }
    }
    if dot3(axes.r, axes.u).abs() > 0.08 || dot3(axes.u, axes.b).abs() > 0.08 || dot3(axes.b, axes.r).abs() > 0.08 {
        return None;
    }
    let fov = f64::from(cam.fov_degrees);
    let aspect = f64::from(cam.aspect);
    if !(fov > 5.0 && fov < 170.0 && aspect > 0.1 && aspect < 10.0 && fov.is_finite() && aspect.is_finite()) {
        return None;
    }
    Some((axes, fov, aspect))
}

pub(crate) fn camera_rotation_deg(a: &Camera, b: &Camera) -> Option<f32> {
    let (aa, _, _) = axes_of(a)?;
    let (bb, _, _) = axes_of(b)?;
    let tr = dot3(aa.r, bb.r) + dot3(aa.u, bb.u) + dot3(aa.b, bb.b);
    let c = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    Some(c.acos().to_degrees() as f32)
}

#[allow(clippy::too_many_arguments)]
fn homography(
    from: &Axes,
    to: &Axes,
    from_fov: f64,
    from_aspect: f64,
    to_fov: f64,
    to_aspect: f64,
    size: [u32; 2],
) -> Option<[f32; 9]> {
    let th_f = (from_fov.to_radians() * 0.5).tan();
    let th_t = (to_fov.to_radians() * 0.5).tan();
    if !(th_f.is_finite() && th_t.is_finite() && th_f > 1e-4 && th_t > 1e-4) {
        return None;
    }
    let w = f64::from(size[0]);
    let h = f64::from(size[1]);
    let mray = [
        [(2.0 / w) * th_f * from_aspect, 0.0, (1.0 / w - 1.0) * th_f * from_aspect],
        [0.0, -(2.0 / h) * th_f, (1.0 - 1.0 / h) * th_f],
        [0.0, 0.0, -1.0],
    ];
    let fa = from.list();
    let ta = to.list();
    let mut r = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = dot3(ta[i], fa[j]);
        }
    }
    let mut m = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| r[i][k] * mray[k][j]).sum();
        }
    }
    let sx = 1.0 / (th_t * to_aspect);
    let sy = 1.0 / th_t;
    let cx = w * 0.5 - 0.5;
    let cy = h * 0.5 - 0.5;
    let mut hrows = [[0.0f64; 3]; 3];
    for j in 0..3 {
        hrows[0][j] = (w * 0.5) * sx * m[0][j] - cx * m[2][j];
        hrows[1][j] = -cy * m[2][j] - (h * 0.5) * sy * m[1][j];
        hrows[2][j] = -m[2][j];
    }
    let mut out = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            let v = hrows[i][j];
            if !v.is_finite() {
                return None;
            }
            out[i * 3 + j] = v as f32;
        }
    }
    Some(out)
}

fn cam_acc_gain() -> f64 {
    static GAIN: OnceLock<f64> = OnceLock::new();
    *GAIN.get_or_init(|| {
        std::env::var("LARP_XFG_CAM_ACC")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 1.5)
    })
}

pub(crate) fn backwarp_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_XFG_BACKWARP")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(true)
    })
}

/// Largest predicted rotation (degrees, at the last prediction) that backward
/// warp will cover; beyond it the exposed border band is too wide for edge
/// sampling and the forward-splat (with its hole fill) is used instead.
pub(crate) fn backwarp_max_deg() -> f64 {
    static MAX: OnceLock<f64> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("LARP_XFG_BACKWARP_DEG")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(45.0)
            .clamp(0.0, 80.0)
    })
}

/// Dual-source (pass 10) disagreement policy when both warps are valid:
/// 0 = nearest endpoint's warp on disagreement (default), 1 = newer endpoint's
/// warp (C, current interval) on disagreement, 2 = v53 RGB-only gate.
fn dual_select_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_XFG_DUAL_SELECT").ok().as_deref().map(str::trim) {
        Some("1") | Some("c") | Some("C") | Some("new") => 1,
        Some("2") | Some("old") | Some("v53") => 2,
        Some("3") | Some("hard") | Some("nearest") => 3,
        _ => 0,
    })
}

fn fix_residual() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("LARP_XFG_FIX_RESIDUAL").ok().as_deref().map(str::trim) {
        Some("0") | Some("off") | Some("false") => 0,
        _ => 1,
    })
}

fn fix_local() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("LARP_XFG_FIX_LOCAL").ok().as_deref().map(str::trim) {
        Some("0") | Some("off") => 0,
        Some("2") | Some("disable") => 2,
        _ => 1,
    })
}

/// Max allowed difference between the two warps' implied full-interval object
/// velocities (destination pixels) before they are not blended.
fn dual_vel_tol() -> f32 {
    static TOL: OnceLock<f32> = OnceLock::new();
    *TOL.get_or_init(|| {
        std::env::var("LARP_XFG_DUAL_VEL_TOL")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(2.0)
            .clamp(0.0, 100.0)
    })
}

/// Max allowed per-pixel colour difference for blending the two warps.
fn dual_col_tol() -> f32 {
    static TOL: OnceLock<f32> = OnceLock::new();
    *TOL.get_or_init(|| {
        std::env::var("LARP_XFG_DUAL_COL_TOL")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.02)
            .clamp(0.001, 0.5)
    })
}

/// World rotation vector (axis * angle) taking camera axes `a` to `b`.
fn rot_between(a: &Axes, b: &Axes) -> Option<([f64; 3], f64)> {
    let aa = a.list();
    let bb = b.list();
    let mut rw = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rw[i][j] = (0..3).map(|k| bb[k][i] * aa[k][j]).sum();
        }
    }
    let tr = rw[0][0] + rw[1][1] + rw[2][2];
    let theta = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
    // Fractional-time uses (interpolation halves) only rotate by |t|*theta;
    // allow the full-interval rotation up to ~140 deg so fast pans still get a
    // homography for their small steps. The per-use max_deg check still gates
    // the actual |t|*theta.
    if !theta.is_finite() || theta > 2.45 {
        return None;
    }
    if theta < 1e-6 {
        return Some(([0.0; 3], theta));
    }
    let v = [rw[2][1] - rw[1][2], rw[0][2] - rw[2][0], rw[1][0] - rw[0][1]];
    let n = norm3(v);
    if dot3(n, n) < 0.5 {
        return None;
    }
    Some(([n[0] * theta, n[1] * theta, n[2] * theta], theta))
}

fn axes_rotated(base: &Axes, rv: [f64; 3]) -> Option<Axes> {
    let mag = dot3(rv, rv).sqrt();
    if !mag.is_finite() || mag > 1.5 {
        return None;
    }
    if mag < 1e-9 {
        return Some(*base);
    }
    let axis = [rv[0] / mag, rv[1] / mag, rv[2] / mag];
    Some(Axes {
        r: rotate_vec(base.r, axis, mag),
        u: rotate_vec(base.u, axis, mag),
        b: rotate_vec(base.b, axis, mag),
    })
}

#[allow(clippy::too_many_arguments)]
fn camera_homographies(
    prev2: Option<Camera>,
    prev: &Camera,
    curr: &Camera,
    size: [u32; 2],
    t: f32,
    dt_ms: Option<f32>,
    dt_prev_ms: Option<f32>,
    acc_gain: f64,
) -> Option<([f32; 9], [f32; 9], [f32; 9], f32, f64)> {
    let (a, fov_a, asp_a) = axes_of(prev)?;
    let (b, fov_b, asp_b) = axes_of(curr)?;
    let (rv1, theta) = rot_between(&a, &b)?;
    let tf = f64::from(t);
    let mut rv = [rv1[0] * tf, rv1[1] * tf, rv1[2] * tf];
    let mut accel_deg = 0.0f64;
    if acc_gain > 0.0 {
        if let (Some(p2), Some(dt_cur), Some(dt_prev)) = (prev2, dt_ms, dt_prev_ms) {
        let dt_cur = f64::from(dt_cur) / 1000.0;
        let dt_prev = f64::from(dt_prev) / 1000.0;
        if (0.004..=0.5).contains(&dt_cur) && (0.004..=0.5).contains(&dt_prev) {
            if let Some((p2_axes, _, _)) = axes_of(&p2) {
                if let Some((rv0, _)) = rot_between(&p2_axes, &a) {
                    let inv_cur = 1.0 / dt_cur;
                    let inv_prev = 1.0 / dt_prev;
                    let v0 = [rv0[0] * inv_prev, rv0[1] * inv_prev, rv0[2] * inv_prev];
                    let v1 = [rv1[0] * inv_cur, rv1[1] * inv_cur, rv1[2] * inv_cur];
                    let span = 0.5 * (dt_cur + dt_prev);
                    let tau = tf * dt_cur;
                    let shape = 0.5 * dt_cur * tau + 0.5 * tau * tau;
                    let mut corr = [0.0f64; 3];
                    for i in 0..3 {
                        let acc = (v1[i] - v0[i]) / span;
                        corr[i] = acc * acc_gain * shape;
                    }
                    let base_n = dot3(rv, rv).sqrt();
                    let corr_n = dot3(corr, corr).sqrt();
                    let max_corr = 0.5 * base_n;
                    if corr_n > max_corr && corr_n > 1e-12 {
                        let s = max_corr / corr_n;
                        for c in &mut corr {
                            *c *= s;
                        }
                    }
                    accel_deg = dot3(corr, corr).sqrt().to_degrees();
                    for i in 0..3 {
                        rv[i] += corr[i];
                    }
                }
            }
        }
        }
    }
    let f = axes_rotated(&b, rv)?;
    let fov_f = (fov_b + (fov_b - fov_a) * tf).clamp(5.0, 170.0);
    let hba = homography(&b, &a, fov_b, asp_b, fov_a, asp_a, size)?;
    let hbc = homography(&b, &f, fov_b, asp_b, fov_f, asp_b, size)?;
    let hfb = homography(&f, &b, fov_f, asp_b, fov_b, asp_b, size)?;
    Some((hba, hbc, hfb, theta.to_degrees() as f32, accel_deg))
}

impl Generator {
    pub(crate) fn make() -> Result<Generator, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let root = (|| -> windows::core::Result<ID3D12RootSignature> {
            let srvs = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 6,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let uavs = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: 0,
                            Num32BitValues: CONSTANTS as u32,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &srvs },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &uavs },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let sampler = D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderRegister: 0,
                RegisterSpace: 0,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                ..Default::default()
            };
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            // SAFETY: the description points at live parameters/ranges/sampler;
            // the blob bytes are consumed before it is dropped.
            unsafe {
                let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
                let blob = blob.ok_or_else(windows::core::Error::empty)?;
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                device.CreateRootSignature(0, bytes)
            }
        })()
        .map_err(|e| format!("root signature: {e}"))?;

        let pso = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            };
            // SAFETY: a live root signature and bytecode through the call.
            unsafe { device.CreateComputePipelineState(&desc) }
        };
        let mut pipelines = Vec::with_capacity(11);
        for pass in 0..11usize {
            let source = format!("#define PASS {pass}\n{SOURCE}");
            let code = compile(&source, s!("main"), s!("cs_5_0"))
                .map_err(|e| format!("pass {pass} did not compile: {e}"))?;
            pipelines.push(pso(&code).map_err(|e| format!("pass {pass} pipeline: {e}"))?);
        }

        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let step = unsafe { device.GetDescriptorHandleIncrementSize(kind) };
        let mut heaps = Vec::with_capacity(HEAPS);
        for _ in 0..HEAPS {
            // SAFETY: plain descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: DESCS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .map_err(|e| format!("descriptor heap: {e}"))?;
            // SAFETY: plain handle queries on a live heap.
            let (cpu, gpu) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr as usize,
                    heap.GetGPUDescriptorHandleForHeapStart().ptr,
                )
            };
            heaps.push(HeapSlot { _heap: heap, cpu, gpu });
        }
        Ok(Generator {
            root,
            pipelines,
            heaps,
            step,
            next: AtomicU32::new(0),
            scratch: Mutex::new(None),
            said: OnceLock::new(),
            dual_said: OnceLock::new(),
            camera_said: OnceLock::new(),
            cam_frames: AtomicU64::new(0),
            cam_ok: AtomicU64::new(0),
            cam_reject: AtomicU64::new(0),
            cam_accel: AtomicU64::new(0),
            cam_local: AtomicU64::new(0),
        })
    }

    pub(crate) fn generate(&self, list: &ID3D12GraphicsCommandList, f: &Frame) -> Result<(), String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let part = f.outputs.len();
        let count = f.total as usize;
        let first_k = f.first_k as usize;
        if !(1..=5).contains(&part)
            || !(1..=5).contains(&count)
            || first_k + part > count
            || f.size[0] == 0
            || f.size[1] == 0
        {
            return Err(format!(
                "unusable frame: {part} outputs (first {first_k} of {count}), {}x{}",
                f.size[0], f.size[1]
            ));
        }
        // SAFETY: live textures; plain descriptor queries.
        let vectors_desc = unsafe { f.vectors.GetDesc() };
        let depth_desc = unsafe { f.depth.GetDesc() };
        let df = depth_format(depth_desc.Format);
        let vfmt = vectors_desc.Format;
        let grid = [f.vectors_grid[0].max(1), f.vectors_grid[1].max(1)];
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let sign = std::env::var("LARP_FG_OWN_SIGN").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
        let mv_scale = [
            sign * scale(f.vectors_scale[0]) * f.size[0] as f32 / grid[0] as f32,
            sign * scale(f.vectors_scale[1]) * f.size[1] as f32 / grid[1] as f32,
        ];
        let max_disp = f.size[0] as f32 * 0.5;
        let _ = self.said.get_or_init(|| {
            tracing::info!(
                size = format_args!("{}x{} format {}", f.size[0], f.size[1], f.format.0),
                count,
                vectors = format_args!("{}x{} format {} grid={}x{} -> {:.3}x{:.3} out px/raw", vectors_desc.Width, vectors_desc.Height, vfmt.0, grid[0], grid[1], mv_scale[0], mv_scale[1]),
                depth = format_args!("{}x{} format {} (srv {})", depth_desc.Width, depth_desc.Height, depth_desc.Format.0, df.0),
                levels = LEVELS,
                "XFG forward-splat extrapolator: first dispatch"
            );
        });

        let heap = &self.heaps[(self.next.fetch_add(1, Ordering::Relaxed) as usize) % self.heaps.len()];
        let mut cursor = 0u32;
        let mut record = |pass: usize,
                          constants: [u32; CONSTANTS],
                          srvs: &[(&ID3D12Resource, DXGI_FORMAT)],
                          uav: (&ID3D12Resource, DXGI_FORMAT),
                          dst: [u32; 2]|
         -> Result<(), String> {
            if srvs.len() > 6 || cursor + PER_PASS > DESCS {
                return Err(format!("pass {pass}: descriptor overflow ({}, {cursor})", srvs.len()));
            }
            let base = cursor;
            cursor += PER_PASS;
            for (i, (res, fmt)) in srvs.iter().enumerate() {
                let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: heap.cpu + ((base + i as u32) * self.step) as usize,
                };
                srv_texture(res, *fmt, cpu, device);
            }
            let cpu_u = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.cpu + ((base + 6) * self.step) as usize,
            };
            uav_texture(uav.0, uav.1, cpu_u, device);
            // SAFETY: an open list of ours; live root signature, heap, pipeline
            // and resources with the states the caller set.
            unsafe {
                list.SetComputeRootSignature(&self.root);
                list.SetDescriptorHeaps(&[Some(heap._heap.clone())]);
                list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, constants.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(
                    1,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.gpu + u64::from(base * self.step) },
                );
                list.SetComputeRootDescriptorTable(
                    2,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.gpu + u64::from((base + 6) * self.step) },
                );
                list.SetPipelineState(&self.pipelines[pass]);
                list.Dispatch(dst[0].div_ceil(8), dst[1].div_ceil(8), 1);
                let all_uav = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                };
                list.ResourceBarrier(&[all_uav]);
            }
            Ok(())
        };

        let base_consts = |t: f32,
                          dst: [u32; 2],
                          src: [u32; 2],
                          use_cam: u32,
                          hba: [f32; 9],
                          hbc: [f32; 9],
                          hfb: [f32; 9]|
         -> [u32; CONSTANTS] {
            let mut c = [0u32; CONSTANTS];
            c[0] = dst[0];
            c[1] = dst[1];
            c[2] = src[0];
            c[3] = src[1];
            c[4] = depth_desc.Width as u32;
            c[5] = depth_desc.Height as u32;
            c[6] = t.to_bits();
            c[7] = u32::from(f.depth_inverted);
            c[8] = mv_scale[0].to_bits();
            c[9] = mv_scale[1].to_bits();
            c[10] = max_disp.to_bits();
            c[11] = use_cam;
            for i in 0..3 {
                for j in 0..3 {
                    c[12 + i * 4 + j] = hba[i * 3 + j].to_bits();
                    c[24 + i * 4 + j] = hbc[i * 3 + j].to_bits();
                    c[36 + i * 4 + j] = hfb[i * 3 + j].to_bits();
                }
            }
            c[48] = f.near.to_bits();
            c[49] = f.far.to_bits();
            c
        };

        if f.reset {
            for out in f.outputs.iter() {
                record(
                    7,
                    base_consts(0.0, f.size, [0, 0], 0, IDENT, IDENT, IDENT),
                    &[(f.current, f.format)],
                    (out, f.format),
                    f.size,
                )?;
            }
            return Ok(());
        }

        let time_scale = if f.time_scale.is_finite() { f.time_scale.clamp(0.2, 4.0) } else { 1.0 };
        let interp = f.interp;
        let tf = |k: usize| -> f32 {
            let frac = (k + 1) as f32 / (count + 1) as f32;
            match interp {
                1 => frac,
                2 => frac - 1.0,
                _ => frac * time_scale,
            }
        };
        let acc_gain = cam_acc_gain();
        let mut first_cam: Option<(u32, f32, f64)> = None;
        if backwarp_on() && !f.force_splat {
            let max_deg = backwarp_max_deg();
            let no_cam = f.camera_prev.is_none() || f.camera_curr.is_none();
            // The interp mod's halves (interp 1/2) always run in pass 9: raw
            // MV local warp when the camera pair is missing or unusable
            // (UseCam=0), homography-guided when it is valid. They must never
            // fall through to the forward-splat path (its T can be negative
            // for the backward half).
            let interp_mode = f.interp != 0;
            let mut cams: Vec<(f32, Option<([f32; 9], [f32; 9], [f32; 9], f32, f64)>)> =
                Vec::with_capacity(f.outputs.len());
            let mut all_back = true;
            for idx in 0..part {
                let k = first_k + idx;
                let t = tf(k);
                let mut cam = match (f.camera_prev, f.camera_curr) {
                    (Some(a), Some(b)) => camera_homographies(
                        f.camera_prev2,
                        &a,
                        &b,
                        f.size,
                        t,
                        f.camera_dt_ms,
                        f.camera_dt_prev_ms,
                        acc_gain,
                    ),
                    _ => None,
                };
                if interp_mode {
                    if let Some((_, _, _, theta, _)) = &cam {
                        if (f64::from(*theta) * f64::from(t)).abs() > max_deg {
                            cam = None;
                        }
                    }
                }
                match &cam {
                    Some((_, _, _, theta, _)) if (f64::from(*theta) * f64::from(t)).abs() <= max_deg => {}
                    // No camera pair at all (scripted camera / cutscene): pass 9
                    // supports UseCam=0 with identity homographies and the local
                    // per-pixel MV backward warp. A present-but-unusable pair
                    // still falls back to the forward-splat path as before,
                    // except in the interp mod where it means raw MVs.
                    None if no_cam || interp_mode => {}
                    _ => all_back = false,
                }
                cams.push((t, cam));
            }
            if all_back {
                for (idx, out) in f.outputs.iter().enumerate() {
                    let k = first_k + idx;
                    let (t, cam) = (&cams[idx].0, &cams[idx].1);
                    let (use_cam, hba, hbc, hfb) = match cam {
                        Some((ha, hb, hf, theta, accel)) => {
                            if k == 0 {
                                first_cam = Some((1, *theta, *accel));
                            }
                            if *theta > 0.05 {
                                let _ = self.camera_said.get_or_init(|| {
                                    tracing::info!(
                                        theta_deg = *theta,
                                        time_scale,
                                        accel_deg = *accel,
                                        "XFG back-warp: camera rotation extrapolation active"
                                    )
                                });
                            }
                            (1u32, *ha, *hb, *hf)
                        }
                        None => {
                            if k == 0 {
                                first_cam = Some((0, 0.0, 0.0));
                                self.cam_local.fetch_add(1, Ordering::Relaxed);
                            }
                            (0u32, IDENT, IDENT, IDENT)
                        }
                    };
                    if k == 0 {
                        let n = self.cam_frames.fetch_add(1, Ordering::Relaxed) + 1;
                        if f.camera_prev.is_some() && f.camera_curr.is_some() {
                            if use_cam > 0 {
                                self.cam_ok.fetch_add(1, Ordering::Relaxed);
                            } else {
                                self.cam_reject.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if first_cam.is_some_and(|(u, _, a)| u > 0 && a > 0.0005) {
                            self.cam_accel.fetch_add(1, Ordering::Relaxed);
                        }
                        if n % 160 == 0 {
                            let ok = self.cam_ok.swap(0, Ordering::Relaxed);
                            let rej = self.cam_reject.swap(0, Ordering::Relaxed);
                            let acc = self.cam_accel.swap(0, Ordering::Relaxed);
                            let loc = self.cam_local.swap(0, Ordering::Relaxed);
                            tracing::info!(active = ok, rejected = rej, accel = acc, local = loc, frames = 160, "XFG camera stats");
                        }
                    }
                    record(
                        9,
                        base_consts(*t, f.size, [0, 0], use_cam, hba, hbc, hfb),
                        &[(f.current, f.format), (f.vectors, vfmt), (f.depth, df)],
                        (out, f.format),
                        f.size,
                    )?;
                }
                return Ok(());
            }
        }

        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|s| s.size != f.size || s.format != f.format) {
            *guard = Some(Scratch::make(&host, f.size, f.format)?);
        }
        let scratch = guard.as_ref().unwrap();
        for (idx, out) in f.outputs.iter().enumerate() {
            let k = first_k + idx;
            let t = tf(k);
            let cam = match (f.camera_prev, f.camera_curr) {
                (Some(a), Some(b)) => camera_homographies(
                    f.camera_prev2,
                    &a,
                    &b,
                    f.size,
                    t,
                    f.camera_dt_ms,
                    f.camera_dt_prev_ms,
                    acc_gain,
                ),
                _ => None,
            };
            let (use_cam, hba, hbc, hfb) = match cam {
                Some((ha, hb, hf, theta, accel)) => {
                    if k == 0 {
                        first_cam = Some((1, theta, accel));
                    }
                    if theta > 0.05 {
                        let _ = self.camera_said.get_or_init(|| {
                            tracing::info!(
                                theta_deg = theta,
                                time_scale,
                                accel_deg = accel,
                                "XFG forward-splat: camera rotation extrapolation active"
                            )
                        });
                    }
                    (1u32, ha, hb, hf)
                }
                None => {
                    if k == 0 {
                        first_cam = Some((0, 0.0, 0.0));
                    }
                    (0u32, IDENT, IDENT, IDENT)
                }
            };
            if k == 0 {
                let n = self.cam_frames.fetch_add(1, Ordering::Relaxed) + 1;
                if f.camera_prev.is_some() && f.camera_curr.is_some() {
                    if use_cam > 0 {
                        self.cam_ok.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.cam_reject.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if first_cam.is_some_and(|(u, _, a)| u > 0 && a > 0.0005) {
                    self.cam_accel.fetch_add(1, Ordering::Relaxed);
                }
                if n % 160 == 0 {
                    let ok = self.cam_ok.swap(0, Ordering::Relaxed);
                    let rej = self.cam_reject.swap(0, Ordering::Relaxed);
                    let acc = self.cam_accel.swap(0, Ordering::Relaxed);
                    let loc = self.cam_local.swap(0, Ordering::Relaxed);
                    tracing::info!(active = ok, rejected = rej, accel = acc, local = loc, frames = 160, "XFG camera stats");
                }
            }
            let kc = |dst: [u32; 2], src: [u32; 2]| base_consts(t, dst, src, use_cam, hba, hbc, hfb);
            // Clear keys.
            bar(list, &scratch.keys, REST, UAV);
            record(0, kc(f.size, [0, 0]), &[], (&scratch.keys, DXGI_FORMAT_R32_UINT), f.size)?;
            // Scatter keys: nearest depth wins each destination cell.
            record(
                1,
                kc(f.size, [0, 0]),
                &[(f.vectors, vfmt), (f.depth, df)],
                (&scratch.keys, DXGI_FORMAT_R32_UINT),
                f.size,
            )?;
            bar(list, &scratch.keys, UAV, REST);
            // Scatter the winning source motion and depth.
            bar(list, &scratch.aux, REST, UAV);
            record(
                2,
                kc(f.size, [0, 0]),
                &[(f.vectors, vfmt), (f.depth, df), (&scratch.keys, DXGI_FORMAT_R32_UINT)],
                (&scratch.aux, DXGI_FORMAT_R32_UINT),
                f.size,
            )?;
            bar(list, &scratch.aux, UAV, REST);
            // Resolve colour at destination directly into the output picture.
            record(
                3,
                kc(f.size, [0, 0]),
                &[
                    (&scratch.keys, DXGI_FORMAT_R32_UINT),
                    (&scratch.aux, DXGI_FORMAT_R32_UINT),
                    (f.current, f.format),
                    (f.vectors, vfmt),
                ],
                (out, f.format),
                f.size,
            )?;
            // Downsample from the resolved output with the key mask as validity.
            let dst1 = scratch.sizes[1];
            bar(list, out, UAV, REST);
            bar(list, &scratch.levels[0], REST, UAV);
            record(
                8,
                kc(dst1, f.size),
                &[(out, f.format), (&scratch.keys, DXGI_FORMAT_R32_UINT)],
                (&scratch.levels[0], AUX_FMT),
                dst1,
            )?;
            bar(list, &scratch.levels[0], UAV, REST);
            // Deeper pyramid levels.
            for l in 2..=LEVELS {
                let dst_size = scratch.sizes[l];
                let src_size = scratch.sizes[l - 1];
                let src = &scratch.levels[l - 2];
                bar(list, &scratch.levels[l - 1], REST, UAV);
                record(
                    4,
                    kc(dst_size, src_size),
                    &[(src, AUX_FMT)],
                    (&scratch.levels[l - 1], AUX_FMT),
                    dst_size,
                )?;
                bar(list, &scratch.levels[l - 1], UAV, REST);
            }
            // Upsample fill of invalid cells.
            for l in (1..LEVELS).rev() {
                let sz = scratch.sizes[l];
                let parent_size = scratch.sizes[l + 1];
                let parent = &scratch.levels[l];
                bar(list, &scratch.levels[l - 1], REST, UAV);
                record(
                    5,
                    kc(sz, parent_size),
                    &[(parent, AUX_FMT)],
                    (&scratch.levels[l - 1], AUX_FMT),
                    sz,
                )?;
                bar(list, &scratch.levels[l - 1], UAV, REST);
            }
            // Final output: fill only the hole cells from the pyramid.
            bar(list, out, REST, UAV);
            record(
                6,
                kc(f.size, scratch.sizes[1]),
                &[
                    (&scratch.keys, DXGI_FORMAT_R32_UINT),
                    (&scratch.levels[0], AUX_FMT),
                    (f.current, f.format),
                ],
                (out, f.format),
                f.size,
            )?;
        }
        Ok(())
    }

    /// Dual-source interpolation: for each shot, warp the older picture forward
    /// and the newer picture backward from one shared interpolated camera pose
    /// and blend the two by (1-tau)/tau weighted by per-side validity.
    pub(crate) fn generate_dual(&self, list: &ID3D12GraphicsCommandList, f: &DualFrame) -> Result<(), String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        if f.shots.is_empty() || f.size[0] == 0 || f.size[1] == 0 {
            return Err(format!("unusable dual frame: {} shots {}x{}", f.shots.len(), f.size[0], f.size[1]));
        }
        let old_vectors_desc = unsafe { f.old.vectors.GetDesc() };
        let old_depth_desc = unsafe { f.old.depth.GetDesc() };
        let new_vectors_desc = unsafe { f.new.vectors.GetDesc() };
        let new_depth_desc = unsafe { f.new.depth.GetDesc() };
        let df_old = depth_format(old_depth_desc.Format);
        let df_new = depth_format(new_depth_desc.Format);
        let vfmt_old = old_vectors_desc.Format;
        let vfmt_new = new_vectors_desc.Format;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let sign = std::env::var("LARP_FG_OWN_SIGN").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
        let mv_scale = |grid: [u32; 2], vs: [f32; 2]| -> [f32; 2] {
            let g = [grid[0].max(1), grid[1].max(1)];
            [
                sign * scale(vs[0]) * f.size[0] as f32 / g[0] as f32,
                sign * scale(vs[1]) * f.size[1] as f32 / g[1] as f32,
            ]
        };
        let old_scale = mv_scale(f.old.vectors_size, f.old.vectors_scale);
        let new_scale = mv_scale(f.new.vectors_size, f.new.vectors_scale);
        let max_disp = f.size[0] as f32 * 0.5;
        let mode = dual_select_mode();
        let vel_tol = dual_vel_tol();
        let col_tol = dual_col_tol();
        let fix_res = fix_residual();
        let fix_loc = fix_local();
        let _ = self.dual_said.get_or_init(|| {
            tracing::info!(
                old_scale = ?old_scale,
                new_scale = ?new_scale,
                mode = match mode { 1 => "prefer-new", 2 => "rgb-v53", 3 => "hard-nearest", _ => "nearest" },
                vel_tol,
                col_tol,
                fix_res,
                fix_loc,
                "XFG dual interpolation: first dispatch"
            );
        });
        let heap = &self.heaps[(self.next.fetch_add(1, Ordering::Relaxed) as usize) % self.heaps.len()];
        let mut cursor = 0u32;
        for shot in f.shots.iter() {
            if cursor + PER_PASS > DESCS {
                return Err("dual: descriptor overflow".to_owned());
            }
            let base = cursor;
            cursor += PER_PASS;
            let srvs: [(&ID3D12Resource, DXGI_FORMAT); 6] = [
                (f.old.current, f.format),
                (f.old.vectors, vfmt_old),
                (f.old.depth, df_old),
                (f.new.current, f.format),
                (f.new.vectors, vfmt_new),
                (f.new.depth, df_new),
            ];
            for (i, (res, fmt)) in srvs.iter().enumerate() {
                let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: heap.cpu + ((base + i as u32) * self.step) as usize,
                };
                srv_texture(res, *fmt, cpu, device);
            }
            let cpu_u = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.cpu + ((base + 6) * self.step) as usize,
            };
            uav_texture(shot.out, f.format, cpu_u, device);
            let mut c = [0u32; CONSTANTS];
            c[0] = f.size[0];
            c[1] = f.size[1];
            c[2] = f.size[0];
            c[3] = f.size[1];
            c[4] = new_depth_desc.Width as u32;
            c[5] = new_depth_desc.Height as u32;
            c[6] = shot.tau.to_bits();
            c[7] = u32::from(f.new.depth_inverted);
            c[8] = new_scale[0].to_bits();
            c[9] = new_scale[1].to_bits();
            c[10] = max_disp.to_bits();
            c[11] = 1;
            for i in 0..3 {
                for j in 0..3 {
                    c[12 + i * 4 + j] = f.new.hba[i * 3 + j].to_bits();
                    c[24 + i * 4 + j] = f.old.hba[i * 3 + j].to_bits();
                    c[36 + i * 4 + j] = shot.hfb_new[i * 3 + j].to_bits();
                }
            }
            c[48] = f.new.near.to_bits();
            c[49] = f.new.far.to_bits();
            c[50] = old_scale[0].to_bits();
            c[51] = old_scale[1].to_bits();
            c[52] = old_depth_desc.Width as u32;
            c[53] = old_depth_desc.Height as u32;
            c[54] = u32::from(f.old.depth_inverted);
            c[55] = f.old.near.to_bits();
            c[56] = f.old.far.to_bits();
            c[57] = vel_tol.to_bits();
            c[58] = mode;
            c[59] = col_tol.to_bits();
            c[60] = fix_res;
            c[61] = fix_loc;
            // SAFETY: an open list of ours; live root signature, heap and
            // resources in the states the caller set.
            unsafe {
                list.SetComputeRootSignature(&self.root);
                list.SetDescriptorHeaps(&[Some(heap._heap.clone())]);
                list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, c.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(
                    1,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.gpu + u64::from(base * self.step) },
                );
                list.SetComputeRootDescriptorTable(
                    2,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.gpu + u64::from((base + 6) * self.step) },
                );
                list.SetPipelineState(&self.pipelines[10]);
                list.Dispatch(f.size[0].div_ceil(8), f.size[1].div_ceil(8), 1);
                let all_uav = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                };
                list.ResourceBarrier(&[all_uav]);
            }
        }
        Ok(())
    }
}

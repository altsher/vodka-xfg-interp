//! XFG v4 presentation: dedicated display queue + presenter thread, snapshot
//! ring with shared history, a cheap depth/MV extrapolator run on the graphics
//! queue right behind the real frame's snapshot, and real-frame priority.
//!
//! Why this shape:
//! - the title calls Present on the CPU well before the GPU has finished the
//!   frame, so prediction slots must be timed from when the GPU actually
//!   finishes the real frame, not from the title's CPU Present;
//! - the swap chain lives on a dedicated DISPLAY queue owned by one presenter
//!   thread, so Present never blocks the title and copies never sit behind the
//!   next frame's work on GRAPHICS;
//! - at each title present the title thread records on GRAPHICS a snapshot
//!   list (real picture + over planes into a ring slot, plus shared 2-frame
//!   picture history) and then a generation list (one extrapolation dispatch
//!   into 1-3 outputs), both signalled on our fence, before the title's next
//!   frame work is submitted;
//! - the presenter presents each real frame as soon as its snapshot fence is
//!   reached (preempting any remaining predictions of the previous frame),
//!   then shows predictions at evenly spaced slots from an EMA of the real
//!   frame interval, skipping any whose generation fence is not ready in time.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::Win32::System::Threading::{
    CreateEventW, CreateWaitableTimerExW, GetCurrentThread, SetThreadPriority, SetWaitableTimer,
    WaitForSingleObject, THREAD_PRIORITY_ABOVE_NORMAL,
};

use crate::host::{Host, transition};

const SLOTS: usize = 5;
const MAX_PRED: u32 = 5;

/// F10 mod `xfg_interp_mod`: hold one real frame and generate the pictures
/// between it and the next real frame (forward-from-this half and
/// backward-from-next half) once that next frame is here, instead of
/// extrapolating blind. Adds one real frame of latency; makes frame
/// generation usable at 15-18 fps because no prediction reaches more than half
/// a real interval and the far half comes from the true next picture.
static INTERP_MOD: AtomicBool = AtomicBool::new(true);

pub(crate) fn ask_interp_mod(on: bool) {
    INTERP_MOD.store(on, Ordering::Relaxed);
    tracing::info!(on, "XFG mod interp: one-frame interpolated generation");
}

pub(crate) fn interp_mod_status() -> String {
    if INTERP_MOD.load(Ordering::Relaxed) {
        format!(
            "on (target ~{:.0} pictures/s, one-frame buffer)",
            interp_target()
        )
    } else {
        String::new()
    }
}

fn interp_target() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LARP_XFG_INTERP_TARGET")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(55.0)
            .clamp(15.0, 240.0)
    })
}

/// Predictions per real frame for the interp mod's target output rate
/// (`LARP_XFG_INTERP_TARGET`, default 55 pictures/s): the pictures per real
/// interval are `round(target * interval / 1000)`, so 15-20 fps real gives 3
/// pictures per interval (real + two in-betweens, about 50-60 pictures/s)
/// with a warp horizon of a third of a real interval. Capped by the
/// configured count (`base`).
fn interp_target_predictions(base: u32, interval_ms: f64) -> u32 {
    let target = interp_target();
    let raw = (target * interval_ms / 1000.0)
        .round()
        .clamp(1.0, f64::from(MAX_PRED + 1)) as u32;
    // High-rate mode (target >= 90): avoid an even picture count > 2, which
    // would put a generated picture exactly at the real midpoint (tau = 0.5,
    // horizon 0.5 * interval). Odd counts p in {1, 3, 5} have max horizon
    // (p-1)/(2p) * interval: 0.333 for p=3, 0.4 for p=5 (no midpoint).
    let per = if target >= 90.0 {
        let odd = match raw {
            0 | 1 => 1,
            2 | 3 => 3,
            _ => 5,
        };
        odd.min(base.saturating_add(1))
    } else {
        raw.min(base.saturating_add(1))
    };
    let per = if per > 2 && per % 2 == 0 { per - 1 } else { per };
    per.saturating_sub(1).min(base)
}

/// Whether the interp mod passes camera homographies (UseCam=1) to its
/// forward/backward halves (`LARP_XFG_INTERP_CAM`, default on; 0/off returns
/// to raw motion vectors only). Static world/foliage then follows the camera
/// rotation homography instead of noisy per-pixel MVs, with the residual MV
/// (parallax, moving objects) layered on top.
fn interp_cam_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_XFG_INTERP_CAM")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(true)
    })
}

/// Whether the interp mod blends both endpoints for the midpoint tie
/// (n = 1: tau = 0.5) from one shared interpolated camera pose
/// (`LARP_XFG_INTERP_DUAL`, default on; 0/off returns to the single-source
/// backward warp from the newer real frame).
fn interp_dual_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_XFG_INTERP_DUAL")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(true)
    })
}

/// Experimental v56: instead of pass 10's two inverse warps, generate ALL
/// in-betweens from the newer real frame C through the existing forward-splat
/// passes 0..6 (source C's current B->C motion vectors scattered to tau with
/// depth priority, pull-push hole fill). One motion field for every shot.
/// `LARP_XFG_DUAL_SPLATNEW=1` enables it; off by default.
fn dual_splatnew_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_XFG_DUAL_SPLATNEW")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(false)
    })
}

/// One real frame held for the interpolation mod.
struct HeldFrame {
    slot: usize,
    kept: ID3D12Resource,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    window: [u32; 2],
    format: DXGI_FORMAT,
    present_at: Instant,
    /// Predictions planned for this frame and how many of them are the
    /// forward-from-this-frame half (`k < split`; the rest come from the next
    /// real frame at the next present).
    n: u32,
    split: u32,
    /// Fence of the forward half's generation list (0 if none / deferred).
    fwd_value: u64,
    /// Whether this real frame was the first after a reset/cut (forward
    /// extrapolation must copy the frame instead of warping across the cut).
    reset: bool,
    /// True when all in-betweens are deferred to the next present (dual blend
    /// or single-source fallback) instead of a forward half made now.
    dual: bool,
    /// Camera bundle of this frame's forward half as computed at its own
    /// present (prev2, prev, curr, dt_ms, dt_prev_ms), for the deferred
    /// single-source fallback when the next frame is a reset/invalid camera.
    fwd_prev2: Option<crate::dlssfg::Camera>,
    fwd_prev: Option<crate::dlssfg::Camera>,
    fwd_curr: Option<crate::dlssfg::Camera>,
    fwd_dt: Option<f32>,
    fwd_dt_prev: Option<f32>,
}

/// F10 mod `xfg_low_fps_mod`: when on, a real cadence slower than ~20 fps asks
/// for 4 predictions per frame, and slower than ~16.5 fps for 3 (instead of
/// the configured count). Fewer, shorter-horizon warped pictures per second:
/// less ghosting at low real fps at the cost of fewer pictures per second.
static LOW_FPS_MOD: AtomicBool = AtomicBool::new(false);
static LOW_FPS_LAST_N: AtomicU32 = AtomicU32::new(0);

pub(crate) fn ask_low_fps_mod(on: bool) {
    LOW_FPS_MOD.store(on, Ordering::Relaxed);
    if !on {
        LOW_FPS_LAST_N.store(0, Ordering::Relaxed);
    }
    tracing::info!(on, "XFG mod low_fps: adaptive prediction count");
}

pub(crate) fn low_fps_mod_status() -> String {
    if !LOW_FPS_MOD.load(Ordering::Relaxed) {
        return String::new();
    }
    let n = LOW_FPS_LAST_N.load(Ordering::Relaxed);
    if n == 0 {
        "on".to_owned()
    } else {
        format!("{n} pictures per frame now")
    }
}

/// Caps the prediction count for the low-fps mod from the predicted real
/// interval (ms): under 20 fps (interval over 50 ms) four predictions, under
/// ~16.5 fps (over 61 ms) three; otherwise the configured count.
fn mod_cap(base: u32, interval_ms: f64) -> u32 {
    if !LOW_FPS_MOD.load(Ordering::Relaxed) {
        return base;
    }
    let cap = if interval_ms > 61.0 {
        3
    } else if interval_ms > 50.0 {
        4
    } else {
        MAX_PRED
    };
    base.min(cap)
}

/// Shared read-only state for compute (SRV) and display copy (COPY_SOURCE).
const PICTURE_SRC: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);
const COPY_DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

type Key = (u32, u32, i32);

fn pic_desc(size: [u32; 2], format: DXGI_FORMAT, uav: bool) -> D3D12_RESOURCE_DESC {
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

fn make_tex(host: &Host, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, what: &str) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed resource creation.
    match unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made)
    } {
        Ok(()) => made.or_else(|| {
            tracing::warn!(what, "XFG presenter: a texture could not be made");
            None
        }),
        Err(e) => {
            tracing::warn!(error = %e, what, "XFG presenter: a texture could not be made");
            None
        }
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

struct Slot {
    in_use: bool,
    key: Option<Key>,
    kept: Option<ID3D12Resource>,
    kept_state: D3D12_RESOURCE_STATES,
    generated: Vec<ID3D12Resource>,
    gen_states: Vec<D3D12_RESOURCE_STATES>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    over_key: Vec<(u64, u32, i32, i32)>,
    over_state: D3D12_RESOURCE_STATES,
    inputs: Option<crate::dlssfg::XfgInputs>,
}

impl Slot {
    fn new() -> Slot {
        Slot {
            in_use: false,
            key: None,
            kept: None,
            kept_state: COPY_DEST,
            generated: Vec::new(),
            gen_states: Vec::new(),
            over: Vec::new(),
            over_key: Vec::new(),
            over_state: COPY_DEST,
            inputs: None,
        }
    }
}

struct GfxList {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

struct GfxRing {
    lists: Vec<GfxList>,
}

impl GfxRing {
    fn new() -> GfxRing {
        GfxRing { lists: Vec::new() }
    }

    fn begin(&mut self, host: &Host, fence: &ID3D12Fence) -> Result<usize, String> {
        // SAFETY: our fence.
        let finished = unsafe { fence.GetCompletedValue() };
        let idx = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain allocator/list creation.
                let alloc: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                    .map_err(|e| format!("gfx allocator: {e}"))?;
                // SAFETY: plain closed command list creation.
                let list: ID3D12GraphicsCommandList = unsafe {
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                }
                .map_err(|e| format!("gfx list: {e}"))?;
                // SAFETY: freshly made list; close so Reset works.
                let _ = unsafe { list.Close() };
                self.lists.push(GfxList { alloc, list, sent: 0 });
                self.lists.len() - 1
            }
        };
        let l = &mut self.lists[idx];
        // SAFETY: this slot's previous list has completed.
        unsafe {
            l.alloc.Reset().map_err(|e| format!("gfx allocator reset: {e}"))?;
            l.list.Reset(&l.alloc, None).map_err(|e| format!("gfx list reset: {e}"))?;
        }
        Ok(idx)
    }
}

struct DisplayList {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    held: Vec<ID3D12Resource>,
}

struct DisplayRing {
    lists: Vec<DisplayList>,
}

impl DisplayRing {
    fn new() -> DisplayRing {
        DisplayRing { lists: Vec::new() }
    }

    fn begin(&mut self, host: &Host, fence: &ID3D12Fence) -> Option<usize> {
        // SAFETY: our fence.
        let finished = unsafe { fence.GetCompletedValue() };
        let idx = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain allocator/list creation.
                let alloc: ID3D12CommandAllocator =
                    unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.ok()?;
                let list: ID3D12GraphicsCommandList = unsafe {
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                }
                .ok()?;
                let _ = unsafe { list.Close() };
                self.lists.push(DisplayList { alloc, list, sent: 0, held: Vec::new() });
                self.lists.len() - 1
            }
        };
        let l = &mut self.lists[idx];
        l.held.clear();
        // SAFETY: previous list in this slot completed.
        unsafe {
            l.alloc.Reset().ok()?;
            l.list.Reset(&l.alloc, None).ok()?;
        }
        Some(idx)
    }
}

struct XfgState {
    slots: Vec<Slot>,
    /// Two-frame shared picture history (A = older, B = newer / last frame).
    /// Safe to share across ring slots because all writes (snapshot lists) and
    /// reads (generation lists) run in submission order on GRAPHICS.
    hist_prev: Option<ID3D12Resource>,
    hist_prev_state: D3D12_RESOURCE_STATES,
    hist_last: Option<ID3D12Resource>,
    hist_last_state: D3D12_RESOURCE_STATES,
    hist_key: Option<Key>,
    have_prev_inputs: bool,
    last_present: Option<Instant>,
    pending: VecDeque<Batch>,
    /// Held real frame of the interpolation mod (see [`HeldFrame`]).
    held: Option<HeldFrame>,
    gen_free: Vec<(ID3D12Resource, D3D12_RESOURCE_STATES)>,
    gen_key: Option<Key>,
    cam_prev: Option<(crate::dlssfg::Camera, Instant)>,
    cam_prev2: Option<(crate::dlssfg::Camera, Instant)>,
    predictor: Predictor,
    /// When the last real picture's display copy finished on the card.
    gpu_done: Option<Instant>,
    /// Smoothed spacing of those moments (ms): the real picture's cadence.
    gpu_gap_ms: f64,
    gpu_gaps: u32,
    /// Consecutive non-reset frames with usable inputs and valid dt but no
    /// usable camera pair/rotation (gates the camera-less local-warp fallback).
    cam_missing_streak: u32,
    /// Last reason predictions were off (0 = on), for change-only logging.
    zero_why: u8,
    zero_frames: u64,
    zero_since: Option<Instant>,
    local_active: bool,
}

impl XfgState {
    fn note_gpu_done(&mut self, at: Instant) {
        if let Some(prev) = self.gpu_done {
            let dt = at.saturating_duration_since(prev).as_secs_f64() * 1000.0;
            if (4.0..=250.0).contains(&dt) {
                self.gpu_gap_ms = if self.gpu_gaps == 0 { dt } else { self.gpu_gap_ms * 0.65 + dt * 0.35 };
                self.gpu_gaps = self.gpu_gaps.saturating_add(1);
            }
        }
        self.gpu_done = Some(at);
    }

    fn new() -> XfgState {
        XfgState {
            slots: (0..SLOTS).map(|_| Slot::new()).collect(),
            hist_prev: None,
            hist_prev_state: COPY_DEST,
            hist_last: None,
            hist_last_state: COPY_DEST,
            hist_key: None,
            have_prev_inputs: false,
            last_present: None,
            pending: VecDeque::new(),
            held: None,
            gen_free: Vec::new(),
            gen_key: None,
            cam_prev: None,
            cam_prev2: None,
            predictor: Predictor::new(),
            gpu_done: None,
            gpu_gap_ms: 0.0,
            gpu_gaps: 0,
            cam_missing_streak: 0,
            zero_why: WHY_OK,
            zero_frames: 0,
            zero_since: None,
            local_active: false,
        }
    }
}

const WHY_OK: u8 = 0;
const WHY_PLAIN: u8 = 1;
const WHY_EACH_ZERO: u8 = 2;
const WHY_NO_INPUTS: u8 = 3;
const WHY_DT_INVALID: u8 = 4;
const WHY_CAM_MISSING: u8 = 5;
const WHY_CAM_INVALID: u8 = 6;
const WHY_CAM_HISTORY: u8 = 7;
const WHY_ROT_UNAVAILABLE: u8 = 8;
const WHY_ROT_LARGE: u8 = 9;
const WHY_ALLOC: u8 = 10;

fn why_name(why: u8) -> &'static str {
    match why {
        WHY_OK => "ok",
        WHY_PLAIN => "plain",
        WHY_EACH_ZERO => "each_zero",
        WHY_NO_INPUTS => "no_inputs",
        WHY_DT_INVALID => "dt_invalid",
        WHY_CAM_MISSING => "camera_missing",
        WHY_CAM_INVALID => "camera_invalid",
        WHY_CAM_HISTORY => "camera_history",
        WHY_ROT_UNAVAILABLE => "rotation_unavailable",
        WHY_ROT_LARGE => "rotation_too_large",
        WHY_ALLOC => "no_generated_texture",
        _ => "unknown",
    }
}

struct Batch {
    slot: usize,
    real_value: u64,
    /// Fence values for the two generation submissions (first prediction
    /// alone, then the rest); `gen_rest` is 0 when everything is in the first.
    gen_first: u64,
    gen_rest: u64,
    /// Predictions below this index wait for `gen_first`, the rest for `gen_rest`.
    split: u32,
    n: u32,
    kept: ID3D12Resource,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    generated: Vec<ID3D12Resource>,
    window: [u32; 2],
    format: DXGI_FORMAT,
    /// Planned interval from this real picture to the next one (ms).
    interval_ms: f64,
    /// When the title thread called present for this batch.
    present_at: Instant,
}

impl Batch {
    /// Fence the presenter must wait for before showing prediction `idx`.
    fn gen_for(&self, idx: u32) -> u64 {
        if idx < self.split { self.gen_first } else { self.gen_rest }
    }

    /// Fence after which every texture of the batch is safe to release.
    fn last_gen(&self) -> u64 {
        if self.n == 0 {
            0
        } else if self.gen_rest != 0 {
            self.gen_rest
        } else {
            self.gen_first
        }
    }
}

struct Engine {
    state: Mutex<XfgState>,
    cv: Condvar,
    swap_chain: IDXGISwapChain3,
    gfx_fence: ID3D12Fence,
    display_fence: ID3D12Fence,
    gfx_sent: AtomicU64,
    display_sent: AtomicU64,
    gfx_ring: Mutex<GfxRing>,
    paused: AtomicBool,
    idle: AtomicBool,
    slot_waits: AtomicU64,
    slot_wait_us: AtomicU64,
    slot_drops: AtomicU64,
    slot_peak: AtomicU64,
    lead_sleeps: AtomicU64,
    lead_sleep_us: AtomicU64,
    dual_ok: AtomicU64,
    dual_fb: AtomicU64,
    /// Real snapshot fence value at the front of `state.pending` (0 if empty),
    /// kept lock-free so the presenter's spin does not contend the title's
    /// state lock. Written only while `state` is held.
    pending_front: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; all mutable state is under `state`.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

static ENGINE: OnceLock<Option<&'static Engine>> = OnceLock::new();
static OWN: OnceLock<Result<crate::owngg::Generator, String>> = OnceLock::new();
static WARP: OnceLock<Result<crate::xfgwarp::Generator, String>> = OnceLock::new();
static DUMP_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
static DUMP_BURST: AtomicU64 = AtomicU64::new(0);
const DUMP_RING: u64 = 3;


fn dump_dir() -> Option<&'static std::path::PathBuf> {
    DUMP_DIR
        .get_or_init(|| std::env::var_os("LARP_XFG_DUMP").map(std::path::PathBuf::from))
        .as_ref()
}

struct Predictor {
    alphas: Vec<f64>,
    est: Vec<f64>,
    score: Vec<f64>,
    init: bool,
}

impl Predictor {
    fn new() -> Predictor {
        let alphas = match std::env::var("LARP_XFG_EMA").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
            Some(v) => vec![v.clamp(0.05, 1.0)],
            None => vec![0.15, 0.3, 0.5, 0.75, 1.0],
        };
        let n = alphas.len();
        Predictor { alphas, est: vec![50.0; n], score: vec![5.0; n], init: false }
    }

    fn reset(&mut self) {
        self.init = false;
        for e in &mut self.est {
            *e = 50.0;
        }
        for sc in &mut self.score {
            *sc = 5.0;
        }
    }

    fn predict(&self) -> f64 {
        if !self.init {
            return 50.0;
        }
        let mut sw = 0.0;
        let mut sv = 0.0;
        for i in 0..self.alphas.len() {
            let w = 1.0 / (self.score[i] * self.score[i] + 0.1);
            sw += w;
            sv += w * self.est[i];
        }
        (sv / sw).clamp(12.0, 200.0)
    }

    fn observe(&mut self, dt_ms: f64) -> Option<f64> {
        if !(4.0..=200.0).contains(&dt_ms) {
            return None;
        }
        let prior = if self.init { Some((dt_ms - self.predict()).abs()) } else { None };
        if !self.init {
            for e in &mut self.est {
                *e = dt_ms;
            }
            for sc in &mut self.score {
                *sc = 2.0;
            }
            self.init = true;
            return None;
        }
        for i in 0..self.alphas.len() {
            let e = (dt_ms - self.est[i]).abs();
            self.score[i] = self.score[i] * 0.88 + e * 0.12;
        }
        for i in 0..self.alphas.len() {
            let a = self.alphas[i];
            self.est[i] = self.est[i] * (1.0 - a) + dt_ms * a;
        }
        prior
    }
}

fn use_warp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FG_WARP")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(true)
    })
}

fn own_generator() -> Option<&'static crate::owngg::Generator> {
    let made = OWN.get_or_init(|| {
        let started = Instant::now();
        let g = crate::owngg::Generator::make();
        match &g {
            Ok(_) => tracing::info!(ms = started.elapsed().as_millis() as u64, "XFG presenter: extrapolator compiled"),
            Err(why) => tracing::error!(why = %why, "XFG presenter: extrapolator unavailable"),
        }
        g
    });
    made.as_ref().ok()
}

fn warp_generator() -> Option<&'static crate::xfgwarp::Generator> {
    let made = WARP.get_or_init(|| {
        let started = Instant::now();
        let g = crate::xfgwarp::Generator::make();
        match &g {
            Ok(_) => tracing::info!(ms = started.elapsed().as_millis() as u64, "XFG presenter: depth-MV extrapolator compiled"),
            Err(why) => tracing::error!(why = %why, "XFG presenter: depth-MV extrapolator unavailable"),
        }
        g
    });
    made.as_ref().ok()
}

fn prepare_generators() {
    if use_warp() {
        let _ = warp_generator();
    } else {
        let _ = own_generator();
    }
}

fn engine(host: &Host, swap_chain: &IDXGISwapChain3) -> Option<&'static Engine> {
    let e: &'static Option<&'static Engine> = ENGINE.get_or_init(|| {
        // SAFETY: plain fence creation.
        let gfx_fence: ID3D12Fence = match unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(f) => f,
            Err(e) => {
                tracing::error!(error = %e, "XFG presenter: no fence");
                return None;
            }
        };
        // SAFETY: plain fence creation.
        let display_fence: ID3D12Fence = match unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(f) => f,
            Err(e) => {
                tracing::error!(error = %e, "XFG presenter: no display fence");
                return None;
            }
        };
        let engine: &'static Engine = Box::leak(Box::new(Engine {
            state: Mutex::new(XfgState::new()),
            cv: Condvar::new(),
            swap_chain: swap_chain.clone(),
            gfx_fence,
            display_fence,
            gfx_sent: AtomicU64::new(0),
            display_sent: AtomicU64::new(0),
            gfx_ring: Mutex::new(GfxRing::new()),
            paused: AtomicBool::new(false),
            idle: AtomicBool::new(false),
            slot_waits: AtomicU64::new(0),
            slot_wait_us: AtomicU64::new(0),
            slot_drops: AtomicU64::new(0),
            slot_peak: AtomicU64::new(0),
            lead_sleeps: AtomicU64::new(0),
            lead_sleep_us: AtomicU64::new(0),
            dual_ok: AtomicU64::new(0),
            dual_fb: AtomicU64::new(0),
            pending_front: AtomicU64::new(0),
        }));
        let spawned = std::thread::Builder::new()
            .name("larp-xfg-display".into())
            .spawn(move || presenter_loop(engine));
        if let Err(e) = spawned {
            tracing::error!(error = %e, "XFG presenter: display thread could not start");
            return None;
        }
        Some(engine)
    });
    *e
}

fn ensure_slot(slot: &mut Slot, host: &Host, size: [u32; 2], format: DXGI_FORMAT) -> bool {
    let key = (size[0], size[1], format.0);
    if slot.key == Some(key) && slot.kept.is_some() {
        return true;
    }
    let kd = pic_desc(size, format, false);
    let Some(kept) = make_tex(host, &kd, COPY_DEST, "kept") else { return false };
    slot.kept = Some(kept);
    slot.kept_state = COPY_DEST;
    slot.key = Some(key);
    slot.over_key.clear();
    true
}

/// Takes `n` generated-picture textures for `slot` from the shared pool (or
/// makes them), leaving them in `slot.generated` / `slot.gen_states`.
fn acquire_generated(
    st: &mut XfgState,
    slot_idx: usize,
    host: &Host,
    size: [u32; 2],
    format: DXGI_FORMAT,
    n: u32,
) -> bool {
    let key = (size[0], size[1], format.0);
    if st.gen_key != Some(key) {
        st.gen_free.clear();
        st.gen_key = Some(key);
    }
    let mut made = Vec::with_capacity(n as usize);
    let mut states = Vec::with_capacity(n as usize);
    for _ in 0..n {
        if let Some((t, s)) = st.gen_free.pop() {
            made.push(t);
            states.push(s);
        } else {
            let gd = pic_desc(size, format, true);
            match make_tex(host, &gd, COPY_DEST, "generated") {
                Some(t) => {
                    made.push(t);
                    states.push(COPY_DEST);
                }
                None => {
                    while let (Some(t), Some(s)) = (made.pop(), states.pop()) {
                        st.gen_free.push((t, s));
                    }
                    return false;
                }
            }
        }
    }
    let slot = &mut st.slots[slot_idx];
    slot.generated = made;
    slot.gen_states = states;
    true
}

fn free_slot_state(st: &mut XfgState, slot_idx: usize) {
    let Some(slot) = st.slots.get_mut(slot_idx) else { return };
    slot.in_use = false;
    slot.inputs = None;
    let key = slot.key;
    let textures = std::mem::take(&mut slot.generated);
    let states = std::mem::take(&mut slot.gen_states);
    if st.gen_key.is_some() && st.gen_key == key {
        let mut it = states.into_iter();
        for t in textures {
            let state = it.next().unwrap_or(D3D12_RESOURCE_STATE_COPY_SOURCE);
            st.gen_free.push((t, state));
        }
    }
    // Budget one set per ring slot (scaled by SLOTS): pending interp batches,
    // the held frame and the batch being displayed can all hold generated
    // pictures at once; keeping the pool sized to the slots removes allocation
    // churn under the state lock.
    let in_use: usize = st
        .slots
        .iter()
        .filter(|s| s.in_use)
        .map(|s| s.generated.len())
        .sum();
    let keep_free = (SLOTS * MAX_PRED as usize).saturating_sub(in_use);
    while st.gen_free.len() > keep_free {
        st.gen_free.remove(0);
    }
}

fn ensure_hist(st: &mut XfgState, host: &Host, size: [u32; 2], format: DXGI_FORMAT) -> bool {
    let key = (size[0], size[1], format.0);
    if st.hist_key == Some(key) && st.hist_prev.is_some() && st.hist_last.is_some() {
        return true;
    }
    let kd = pic_desc(size, format, false);
    let Some(prev) = make_tex(host, &kd, COPY_DEST, "history previous") else { return false };
    let Some(last) = make_tex(host, &kd, COPY_DEST, "history last") else { return false };
    st.hist_prev = Some(prev);
    st.hist_last = Some(last);
    st.hist_prev_state = COPY_DEST;
    st.hist_last_state = COPY_DEST;
    st.hist_key = Some(key);
    true
}

fn ensure_over(slot: &mut Slot, host: &Host, over: &[crate::dlssfg::Over], size: [u32; 2]) -> bool {
    let key: Vec<(u64, u32, i32, i32)> = over
        .iter()
        .map(|p| {
            // SAFETY: live plane texture.
            let d = unsafe { p.0.texture.GetDesc() };
            (d.Width, d.Height, d.Format.0, p.1 .0)
        })
        .collect();
    if slot.over_key == key && slot.over.len() == over.len() {
        return true;
    }
    let mut made = Vec::with_capacity(over.len());
    for p in over {
        // SAFETY: live plane texture.
        let mut d = unsafe { p.0.texture.GetDesc() };
        d.Width = u64::from(size[0].max(1));
        d.Height = size[1].max(1);
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Alignment = 0;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let Some(t) = make_tex(host, &d, COPY_DEST, "over plane") else { return false };
        made.push((t, p.1));
    }
    slot.over = made;
    slot.over_key = key;
    slot.over_state = COPY_DEST;
    true
}

fn camera_valid(cam: &crate::dlssfg::Camera, planes: [f32; 2], fov: f32) -> bool {
    if !cam.matrix.iter().flatten().all(|v| v.is_finite()) {
        return false;
    }
    let near = f64::from(cam.near.min(cam.far));
    let far = f64::from(cam.near.max(cam.far));
    let least = f64::from(planes[0].min(planes[1]));
    let most = f64::from(planes[0].max(planes[1]));
    let fov_cam = f64::from(cam.fov_degrees).to_radians();
    let fov_in = f64::from(fov);
    let aspect = f64::from(cam.aspect);
    if !(near > 0.0
        && far > near
        && far.is_finite()
        && fov_cam > 0.01
        && fov_cam < 3.1
        && aspect > 0.1
        && aspect < 10.0
        && fov_in.is_finite())
    {
        return false;
    }
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
    close(near, least) && close(far, most) && close(fov_cam, fov_in)
}

fn max_pred_rot_deg() -> f64 {
    static MAX: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("LARP_XFG_MAXROT")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(70.0)
            .clamp(1.0, 120.0)
    })
}

/// Minimum real-frame interval (ms) before camera-less local MV warp is
/// allowed: keeps 60 fps pause menus / fast scenes real-frame only.
fn cam_local_min_ms() -> f64 {
    static MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("LARP_XFG_CAM_LOCAL_MIN_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(22.0)
            .clamp(0.0, 250.0)
    })
}

/// Predictions per real frame for the camera-less fallback: enough to keep
/// about 132 pictures/s, capped at the configured count (never overdrives a
/// fast scene with 6x of 40-50 fps).
fn cam_local_predictions(max_n: u32, dt_present_ms: Option<f64>) -> u32 {
    let Some(dt) = dt_present_ms.filter(|d| *d > 0.0) else { return max_n };
    let fps = 1000.0 / dt;
    ((132.0 / fps) - 1.0).round().clamp(1.0, f64::from(max_n)) as u32
}

/// Records and submits one generation part (outputs `k0..k1` of a batch of
/// `total`) on the graphics queue and signals `engine.gfx_fence`. Returns the
/// fence value, or None when nothing was submitted (states unchanged).
#[allow(clippy::too_many_arguments)]
fn submit_gen_part(
    host: &Host,
    engine: &Engine,
    warp_gen: Option<&crate::xfgwarp::Generator>,
    own_gen: Option<&crate::owngg::Generator>,
    kept: &ID3D12Resource,
    hist_prev: Option<&ID3D12Resource>,
    inputs: &crate::dlssfg::XfgInputs,
    generated_all: &[ID3D12Resource],
    gen_states: &mut [D3D12_RESOURCE_STATES],
    size: [u32; 2],
    format: DXGI_FORMAT,
    k0: u32,
    k1: u32,
    total: u32,
    interp: u8,
    reset: bool,
    time_scale: f32,
    camera_prev2: Option<crate::dlssfg::Camera>,
    camera_prev: Option<crate::dlssfg::Camera>,
    camera_curr: Option<crate::dlssfg::Camera>,
    camera_dt_ms: Option<f32>,
    camera_dt_prev_ms: Option<f32>,
) -> Option<u64> {
    let len = k1.checked_sub(k0)? as usize;
    if len == 0 || gen_states.len() < k1 as usize {
        return None;
    }
    let outputs: Vec<ID3D12Resource> = generated_all.get(k0 as usize..k1 as usize)?.to_vec();
    if outputs.len() != len {
        return None;
    }
    if warp_gen.is_none() && (interp != 0 || own_gen.is_none() || hist_prev.is_none()) {
        return None;
    }
    let mut ring = engine.gfx_ring.lock().unwrap_or_else(|e| e.into_inner());
    let li = match ring.begin(host, &engine.gfx_fence) {
        Ok(li) => li,
        Err(e) => {
            tracing::warn!(error = %e, "XFG presenter: gen list begin failed");
            return None;
        }
    };
    let list = ring.lists[li].list.clone();
    let mut states = gen_states.to_vec();
    let mut failed = None;
    // SAFETY: open list; outputs live; inputs live until the list has run.
    unsafe {
        for j in 0..len {
            let k = k0 as usize + j;
            bar(&list, &outputs[j], states[k], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        let res = if let Some(g) = warp_gen {
            g.generate(
                &list,
                &crate::xfgwarp::Frame {
                    current: kept,
                    vectors: &inputs.copies.vectors,
                    depth: &inputs.copies.depth,
                    outputs: &outputs,
                    first_k: k0,
                    total,
                    interp,
                    size,
                    format,
                    vectors_grid: inputs.vectors_size,
                    vectors_scale: inputs.vectors_scale,
                    depth_inverted: inputs.depth_inverted,
                    reset,
                    time_scale,
                    camera_prev2,
                    camera_prev,
                    camera_curr,
                    camera_dt_ms,
                    camera_dt_prev_ms,
                    near: inputs.planes[0],
                    far: inputs.planes[1],
                    force_splat: false,
                },
            )
        } else {
            let g = own_gen.expect("generator checked above");
            g.generate(
                &list,
                &crate::owngg::OwnFrame {
                    previous: hist_prev.expect("history checked above"),
                    current: kept,
                    vectors: &inputs.copies.vectors,
                    outputs: &outputs,
                    size,
                    format,
                    vectors_size: inputs.vectors_size,
                    vectors_scale: inputs.vectors_scale,
                    reset,
                },
            )
        };
        if let Err(e) = res {
            failed = Some(e);
        }
        for j in 0..len {
            let k = k0 as usize + j;
            bar(&list, &outputs[j], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            states[k] = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
    }
    let mut closed = true;
    if let Err(e) = unsafe { list.Close() } {
        tracing::warn!(error = %e, "XFG presenter: gen list close failed");
        closed = false;
    }
    if let Some(why) = failed {
        tracing::warn!(why = %why, "XFG presenter: extrapolation dispatch failed");
        return None;
    }
    if !closed {
        return None;
    }
    let v = engine.gfx_sent.load(Relaxed) + 1;
    match host.run_own(&list, &engine.gfx_fence, v) {
        Ok(()) => {
            engine.gfx_sent.fetch_add(1, Relaxed);
            ring.lists[li].sent = v;
            gen_states[..states.len()].copy_from_slice(&states);
            Some(v)
        }
        Err(e) => {
            tracing::warn!(error = %e, "XFG presenter: gen submit failed");
            None
        }
    }
}

/// Records and submits one dual-source interpolation list (older and newer
/// endpoint warped to one shared interpolated camera pose and blended) on the
/// graphics queue. Returns the fence value, or None before submitting the list
/// (caller falls back to single-source interpolation).
#[allow(clippy::too_many_arguments)]
fn submit_gen_dual(
    host: &Host,
    engine: &Engine,
    warp: &crate::xfgwarp::Generator,
    old_kept: &ID3D12Resource,
    old_inputs: &crate::dlssfg::XfgInputs,
    new_kept: &ID3D12Resource,
    new_inputs: &crate::dlssfg::XfgInputs,
    generated_all: &[ID3D12Resource],
    gen_states: &mut [D3D12_RESOURCE_STATES],
    size: [u32; 2],
    format: DXGI_FORMAT,
    n: u32,
    cam_a: Option<crate::dlssfg::Camera>,
    cam_b: Option<crate::dlssfg::Camera>,
    cam_c: Option<crate::dlssfg::Camera>,
    dt_ab: Option<f64>,
    dt_bc: Option<f64>,
) -> Option<u64> {
    let count = n as usize;
    if count == 0 || generated_all.len() < count || gen_states.len() < count {
        return None;
    }
    if dual_splatnew_enabled() {
        static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        let _ = SAID.get_or_init(|| {
            tracing::info!("XFG presenter: new-frame forward-splat interpolation batch (one motion field from C)");
        });
    }
    let outputs: Vec<ID3D12Resource> = generated_all[..count].to_vec();
    let mut shots: Vec<crate::xfgwarp::DualShot> = Vec::with_capacity(count);
    let dual_opt: Option<crate::xfgwarp::DualFrame> = if dual_splatnew_enabled() {
        None
    } else {
        let (ca, cb, cc) = (cam_a?, cam_b?, cam_c?);
        let mut homogs = Vec::with_capacity(count);
        let mut hba_old: Option<[f32; 9]> = None;
        let mut hba_new: Option<[f32; 9]> = None;
        for k in 0..count {
            let tau = (k + 1) as f32 / (count + 1) as f32;
            let h = crate::xfgwarp::dual_homographies(
                &ca,
                &cb,
                &cc,
                size,
                tau,
                dt_ab.map(|v| v as f32),
                dt_bc.map(|v| v as f32),
                0.0,
            )?;
            if hba_old.is_none() {
                hba_old = Some(h.hba_old);
                hba_new = Some(h.hba_new);
            }
            homogs.push((tau, h.hfb_new));
        }
        let hba_old = hba_old?;
        let hba_new = hba_new?;
        for (k, (tau, hfb_new)) in homogs.iter().enumerate() {
            shots.push(crate::xfgwarp::DualShot {
                out: &outputs[k],
                tau: *tau,
                hfb_new: *hfb_new,
            });
        }
        Some(crate::xfgwarp::DualFrame {
            old: crate::xfgwarp::DualSide {
                current: old_kept,
                vectors: &old_inputs.copies.vectors,
                depth: &old_inputs.copies.depth,
                vectors_size: old_inputs.vectors_size,
                vectors_scale: old_inputs.vectors_scale,
                depth_inverted: old_inputs.depth_inverted,
                near: old_inputs.planes[0],
                far: old_inputs.planes[1],
                hba: hba_old,
            },
            new: crate::xfgwarp::DualSide {
                current: new_kept,
                vectors: &new_inputs.copies.vectors,
                depth: &new_inputs.copies.depth,
                vectors_size: new_inputs.vectors_size,
                vectors_scale: new_inputs.vectors_scale,
                depth_inverted: new_inputs.depth_inverted,
                near: new_inputs.planes[0],
                far: new_inputs.planes[1],
                hba: hba_new,
            },
            shots: &shots,
            size,
            format,
        })
    };
    let mut ring = engine.gfx_ring.lock().unwrap_or_else(|e| e.into_inner());
    let li = match ring.begin(host, &engine.gfx_fence) {
        Ok(li) => li,
        Err(e) => {
            tracing::warn!(error = %e, "XFG presenter: dual gen list begin failed");
            return None;
        }
    };
    let list = ring.lists[li].list.clone();
    let mut states = gen_states.to_vec();
    let mut failed = None;
    // SAFETY: open list of ours; outputs live and their states are tracked by
    // the caller; inputs live until the slot is freed after this fence.
    unsafe {
        for j in 0..count {
            bar(&list, &outputs[j], states[j], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            states[j] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
    }
    let gen_res = if let Some(dual) = dual_opt.as_ref() {
        warp.generate_dual(&list, dual)
    } else {
        let frame = crate::xfgwarp::Frame {
            current: new_kept,
            vectors: &new_inputs.copies.vectors,
            depth: &new_inputs.copies.depth,
            outputs: &outputs,
            first_k: 0,
            total: n,
            interp: 2,
            size,
            format,
            vectors_grid: new_inputs.vectors_size,
            vectors_scale: new_inputs.vectors_scale,
            depth_inverted: new_inputs.depth_inverted,
            reset: false,
            time_scale: 1.0,
            camera_prev2: cam_a,
            camera_prev: cam_b,
            camera_curr: cam_c,
            camera_dt_ms: dt_bc.map(|v| v as f32),
            camera_dt_prev_ms: dt_ab.map(|v| v as f32),
            near: new_inputs.planes[0],
            far: new_inputs.planes[1],
            force_splat: true,
        };
        warp.generate(&list, &frame)
    };
    if let Err(e) = gen_res {
        failed = Some(e);
    }
    // SAFETY: as above; close the state transitions even on failure so the
    // list is valid, though it is only submitted when nothing failed.
    unsafe {
        for j in 0..count {
            bar(&list, &outputs[j], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            states[j] = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
    }
    let mut closed = true;
    if let Err(e) = unsafe { list.Close() } {
        tracing::warn!(error = %e, "XFG presenter: dual gen list close failed");
        closed = false;
    }
    if let Some(why) = failed {
        tracing::warn!(why = %why, "XFG presenter: dual interpolation dispatch failed");
        return None;
    }
    if !closed {
        return None;
    }
    let v = engine.gfx_sent.load(Relaxed) + 1;
    match host.run_own(&list, &engine.gfx_fence, v) {
        Ok(()) => {
            engine.gfx_sent.fetch_add(1, Relaxed);
            ring.lists[li].sent = v;
            gen_states[..states.len()].copy_from_slice(&states);
            Some(v)
        }
        Err(e) => {
            tracing::warn!(error = %e, "XFG presenter: dual gen submit failed");
            None
        }
    }
}

fn push_batch(engine: &Engine, st: &mut XfgState, batch: Batch) {
    st.pending.push_back(batch);
    let front = st.pending.front().map(|b| b.real_value).unwrap_or(0);
    engine.pending_front.store(front, std::sync::atomic::Ordering::Release);
}

/// Snapshot + generation for one real title present. Always returns true while
/// XFG is enabled: the presenter owns every present.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[crate::dlssfg::Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    let Some(engine) = engine(host, swap_chain) else { return true };
    let warp_mode = use_warp();
    let each = crate::dlssfg::xfg_wanted_each().min(MAX_PRED);
    let inputs = crate::dlssfg::take_xfg_inputs();
    let now = Instant::now();

    let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
    // Bounded wait: with SLOTS = 5 the interp pipeline (displayed batch, queued
    // batches, held frame, new frame) fits without waiting; if the ring is ever
    // full, do not hold the title's present (and input sampling) for 20 ms.
    let deadline = now + Duration::from_millis(6);
    let mut waited = Duration::ZERO;
    let mut chosen = st.slots.iter().position(|s| !s.in_use);
    while chosen.is_none() && Instant::now() < deadline {
        let before = Instant::now();
        let wait = deadline.saturating_duration_since(before).min(Duration::from_millis(2));
        let (guard, _) = engine
            .cv
            .wait_timeout(st, wait)
            .unwrap_or_else(|e| e.into_inner());
        st = guard;
        waited += before.elapsed();
        chosen = st.slots.iter().position(|s| !s.in_use);
    }
    if waited > Duration::from_micros(500) {
        engine.slot_waits.fetch_add(1, Relaxed);
        engine.slot_wait_us.fetch_add(waited.as_micros().min(u128::from(u64::MAX)) as u64, Relaxed);
    }
    let Some(idx) = chosen else {
        engine.slot_drops.fetch_add(1, Relaxed);
        // Keep the title's real cadence for the predictor: the next present
        // must see one frame interval, not two (a doubled dt would inflate the
        // interval estimate and the next batch's prediction count, piling more
        // batches up behind the full ring).
        st.last_present = Some(now);
        tracing::warn!(
            waited_ms = waited.as_secs_f64() * 1e3,
            "XFG presenter: snapshot ring full, frame had no slot (dropped)"
        );
        return true;
    };
    st.slots[idx].in_use = true;
    {
        let in_use = st.slots.iter().filter(|s| s.in_use).count() as u64;
        engine.slot_peak.fetch_max(in_use, Relaxed);
    }
    if !ensure_slot(&mut st.slots[idx], host, size, format)
        || !ensure_over(&mut st.slots[idx], host, over, size)
        || (!warp_mode && !ensure_hist(&mut st, host, size, format))
    {
        free_slot_state(&mut st, idx);
        drop(st);
        engine.cv.notify_all();
        return true;
    }

    let camera_b = inputs.as_ref().and_then(|i| i.camera);
    let cam_captured = inputs.as_ref().map(|i| i.captured);
    let dt_present_ms = st.last_present.map(|t| now.saturating_duration_since(t).as_secs_f64() * 1000.0);
    let long_gap = st.last_present.is_some_and(|t| now.duration_since(t) > Duration::from_millis(150));
    st.last_present = Some(now);
    if !over.is_empty() {
        static OVER_LOGGED: OnceLock<()> = OnceLock::new();
        OVER_LOGGED.get_or_init(|| {
            // SAFETY: live plane texture.
            let d = unsafe { over[0].0.texture.GetDesc() };
            tracing::info!(
                count = over.len(),
                width = d.Width,
                height = d.Height,
                format = d.Format.0,
                viewed = over[0].1.0,
                size_w = size[0],
                size_h = size[1],
                "XFG presenter: over planes seen"
            );
        });
    }
    let base_usable = !plain && each > 0 && inputs.is_some();
    let reset = !st.have_prev_inputs || long_gap || inputs.as_ref().is_some_and(|i| i.reset);
    // Camera history with the dispatch timestamps of each record.
    let camera_b = match (camera_b, inputs.as_ref()) {
        (Some(c), Some(inp)) if camera_valid(&c, inp.planes, inp.fov) => Some(c),
        _ => None,
    };
    let camera_a = if inputs.is_some() && !reset { st.cam_prev.map(|(c, _)| c) } else { None };
    let camera_dt_ms = match (camera_b, cam_captured, st.cam_prev) {
        (Some(_), Some(tb), Some((_, ta))) if !reset => {
            let dt = tb.saturating_duration_since(ta).as_secs_f64() * 1000.0;
            (4.0..=250.0).contains(&dt).then_some(dt)
        }
        _ => None,
    };
    let camera_dt_prev_ms = if camera_a.is_some() && camera_dt_ms.is_some() {
        match (st.cam_prev, st.cam_prev2) {
            (Some((_, ta)), Some((_, tp))) => {
                let dt = ta.saturating_duration_since(tp).as_secs_f64() * 1000.0;
                (4.0..=250.0).contains(&dt).then_some(dt)
            }
            _ => None,
        }
    } else {
        None
    };
    let camera_prev2 = if camera_dt_prev_ms.is_some() {
        st.cam_prev2.map(|(c, _)| c)
    } else {
        None
    };
    if inputs.is_some() {
        if reset {
            st.cam_prev2 = None;
            st.cam_prev = match (camera_b, cam_captured) {
                (Some(c), Some(t)) => Some((c, t)),
                _ => None,
            };
        } else if let (Some(c), Some(t)) = (camera_b, cam_captured) {
            st.cam_prev2 = st.cam_prev;
            st.cam_prev = Some((c, t));
        } else {
            st.cam_prev2 = None;
            st.cam_prev = None;
        }
    } else {
        st.cam_prev2 = None;
        st.cam_prev = None;
    }
    // One predictor feeds both the display deadlines and the motion time base:
    // the generated pictures are k/(n+1) of the predicted next interval, shown
    // at that time on the wall clock, so their motion must be advanced per
    // millisecond of the interval between the last two real pictures.
    let mut interval_ms = 50.0f64;
    let mut time_scale = 1.0f32;
    let mut dt_ok = false;
    if base_usable && !reset {
        if let Some(dt) = dt_present_ms.filter(|d| (4.0..=200.0).contains(d)) {
            let _ = st.predictor.observe(dt);
            interval_ms = st.predictor.predict().clamp(12.0, 200.0);
            time_scale = (interval_ms / dt).clamp(0.2, 4.0) as f32;
            dt_ok = true;
        } else {
            st.predictor.reset();
        }
    } else {
        st.predictor.reset();
        // A reset frame (camera cut / inputs reset) still has a valid real
        // cadence when this is not a long gap; pacing it with the 50 ms
        // default would make the reset copies' step far too large.
        if base_usable && !long_gap {
            if let Some(dt) = dt_present_ms.filter(|d| (4.0..=200.0).contains(d)) {
                interval_ms = dt.clamp(12.0, 200.0);
            }
        }
    }
    if !(time_scale.is_finite() && time_scale > 0.0) {
        time_scale = 1.0;
    }
    // Full predictions are kept for every camera rotation the homography can
    // extrapolate; only an extreme spin (which would leave almost nothing of
    // the current picture in frame) waits for the real frames instead. When
    // the camera metadata is missing/invalid (scripted camera, cutscene) on
    // slow real frames, fall back to the local per-pixel MV warp (pass 9,
    // UseCam=0) after one real-only warm-up frame so a cut never generates
    // from the old shot.
    let min_local_ms = cam_local_min_ms();
    let slow_for_local =
        dt_present_ms.is_some_and(|d| d >= min_local_ms) && interval_ms >= min_local_ms;
    let raw_cam = inputs.as_ref().and_then(|i| i.camera);
    // Camera rotation between the last two real pictures: drives both the
    // planning gate and the interp mod's adaptive control bypass.
    let cam_rot = if inputs.is_some() && !reset && base_usable {
        match (camera_a, camera_b) {
            (Some(ca), Some(cb)) => crate::xfgwarp::camera_rotation_deg(&ca, &cb),
            _ => None,
        }
    } else {
        None
    };
    let mut n_planned = 0u32;
    let mut local_now = false;
    let mut zero_why = WHY_OK;
    if plain {
        zero_why = WHY_PLAIN;
    } else if each == 0 {
        zero_why = WHY_EACH_ZERO;
    } else if inputs.is_none() {
        zero_why = WHY_NO_INPUTS;
    } else if base_usable {
        let max_n = each.min(MAX_PRED);
        if reset {
            n_planned = mod_cap(max_n, interval_ms);
            st.cam_missing_streak = 0;
        } else if !dt_ok {
            st.cam_missing_streak = 0;
            zero_why = WHY_DT_INVALID;
        } else {
            match cam_rot {
                Some(rot) => {
                    st.cam_missing_streak = 0;
                    let pred = f64::from(rot) * f64::from(time_scale);
                    // Interp mode's forward half only needs fractions up to 0.5
                    // of this interval and ignores time_scale; its backward half
                    // uses the actual next pair (gated per use in the shader).
                    // Gate the 70/80 deg limits on the rotation actually warped.
                    let (gate_rot, gate_pred) = if warp_mode && INTERP_MOD.load(Ordering::Relaxed) {
                        let half = f64::from(rot) * 0.5;
                        (half, half)
                    } else {
                        (f64::from(rot), pred)
                    };
                    if gate_rot <= max_pred_rot_deg() && gate_pred <= 80.0 {
                        n_planned = mod_cap(max_n, interval_ms);
                    } else {
                        zero_why = WHY_ROT_LARGE;
                    }
                }
                None => {
                    st.cam_missing_streak = st.cam_missing_streak.saturating_add(1);
                    if slow_for_local && st.cam_missing_streak >= 2 {
                        n_planned = mod_cap(cam_local_predictions(max_n, dt_present_ms), interval_ms);
                        local_now = true;
                    } else {
                        zero_why = if raw_cam.is_none() {
                            WHY_CAM_MISSING
                        } else if camera_b.is_none() {
                            WHY_CAM_INVALID
                        } else if camera_a.is_none() {
                            WHY_CAM_HISTORY
                        } else {
                            WHY_ROT_UNAVAILABLE
                        };
                    }
                }
            }
        }
    }
    if LOW_FPS_MOD.load(Ordering::Relaxed) && n_planned > 0 {
        LOW_FPS_LAST_N.store(n_planned, Ordering::Relaxed);
    }
    if n_planned > 0 && !acquire_generated(&mut st, idx, host, size, format, n_planned) {
        n_planned = 0;
        local_now = false;
        zero_why = WHY_ALLOC;
    }
    if n_planned == 0 {
        if st.zero_frames == 0 || st.zero_why != zero_why {
            tracing::info!(
                why = why_name(zero_why),
                plain,
                each,
                reset,
                inputs = inputs.is_some(),
                dt_ms = dt_present_ms,
                interval_ms,
                time_scale,
                cam_in = raw_cam.is_some(),
                cam_prev = camera_a.is_some(),
                cam_curr = camera_b.is_some(),
                streak = st.cam_missing_streak,
                "XFG plan: predictions off"
            );
        }
        st.zero_why = zero_why;
        st.zero_frames += 1;
        st.zero_since.get_or_insert_with(Instant::now);
        if st.local_active {
            tracing::info!(
                frames = st.zero_frames,
                ms = st.zero_since.map(|t| t.elapsed().as_secs_f64() * 1e3),
                "XFG plan: local MV predictions off"
            );
            st.local_active = false;
        }
    } else {
        if st.zero_frames > 0 {
            tracing::info!(
                why = why_name(st.zero_why),
                frames = st.zero_frames,
                ms = st.zero_since.map(|t| t.elapsed().as_secs_f64() * 1e3),
                "XFG plan: predictions on"
            );
            st.zero_frames = 0;
            st.zero_since = None;
            st.zero_why = WHY_OK;
        }
        if local_now && !st.local_active {
            tracing::info!(n = n_planned, "XFG plan: local MV predictions on (no camera)");
            st.local_active = true;
        } else if !local_now && st.local_active {
            tracing::info!("XFG plan: local MV predictions off (camera back)");
            st.local_active = false;
        }
    }

    let kept = st.slots[idx].kept.clone().unwrap();
    let generated_all = st.slots[idx].generated.clone();
    let over_res: Vec<ID3D12Resource> = st.slots[idx].over.iter().map(|(t, _)| t.clone()).collect();
    let hist_prev = st.hist_prev.clone();
    let hist_last = st.hist_last.clone();
    let mut kept_state = st.slots[idx].kept_state;
    let mut over_state = st.slots[idx].over_state;
    let mut hist_prev_state = st.hist_prev_state;
    let mut hist_last_state = st.hist_last_state;

    // ---- snapshot list on GRAPHICS -------------------------------------
    let mut v_snap = 0u64;
    {
        let mut ring = engine.gfx_ring.lock().unwrap_or_else(|e| e.into_inner());
        match ring.begin(host, &engine.gfx_fence) {
            Ok(li) => {
                let list = ring.lists[li].list.clone();
                // SAFETY: open list of ours; all resources live and states tracked.
                unsafe {
                    let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
                    for plane in over {
                        let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
                        read.extend(there);
                        unread.extend(from);
                    }
                    crate::barriers::record_textures(&list, &read);
                    // kept <- shown
                    bar(&list, &kept, kept_state, COPY_DEST);
                    list.CopyResource(&kept, &shown.texture);
                    bar(&list, &kept, COPY_DEST, PICTURE_SRC);
                    kept_state = PICTURE_SRC;
                    // history pictures are only read by the owngg fallback
                    if !warp_mode {
                        let hp = hist_prev.as_ref().unwrap();
                        let hl = hist_last.as_ref().unwrap();
                        if hist_last_state == COPY_DEST {
                            bar(&list, hl, COPY_DEST, PICTURE_SRC);
                            hist_last_state = PICTURE_SRC;
                        }
                        bar(&list, hp, hist_prev_state, COPY_DEST);
                        list.CopyResource(hp, hl);
                        bar(&list, hp, COPY_DEST, PICTURE_SRC);
                        hist_prev_state = PICTURE_SRC;
                        bar(&list, hl, hist_last_state, COPY_DEST);
                        list.CopyResource(hl, &kept);
                        bar(&list, hl, COPY_DEST, PICTURE_SRC);
                        hist_last_state = PICTURE_SRC;
                    }
                    // over planes: resample the (up to 4K) UI plane to the output
                    // size once, keeping premultiplied RGBA for the display blend.
                    if !over.is_empty() {
                        for (ours, plane) in over_res.iter().zip(over) {
                            bar(&list, ours, over_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                            let of = unsafe { plane.0.texture.GetDesc() }.Format;
                            if !crate::planes::record(host, &list, ours, size, of, &plane.0.texture, plane.1, false) {
                                static OVER_RESAMPLE_FAILED: AtomicBool = AtomicBool::new(false);
                                if !OVER_RESAMPLE_FAILED.swap(true, Relaxed) {
                                    tracing::warn!("XFG presenter: over plane resample failed");
                                }
                            }
                        }
                        for ours in &over_res {
                            bar(&list, ours, D3D12_RESOURCE_STATE_RENDER_TARGET, OVER_REST);
                        }
                        over_state = OVER_REST;
                    }
                    crate::barriers::record_textures(&list, &unread);
                }
                let mut closed = true;
                if let Err(e) = unsafe { list.Close() } {
                    tracing::warn!(error = %e, "XFG presenter: snapshot list close failed");
                    closed = false;
                }
                if closed {
                    let v = engine.gfx_sent.load(Relaxed) + 1;
                    match host.run_own(&list, &engine.gfx_fence, v) {
                        Ok(()) => {
                            engine.gfx_sent.fetch_add(1, Relaxed);
                            ring.lists[li].sent = v;
                            v_snap = v;
                        }
                        Err(e) => tracing::warn!(error = %e, "XFG presenter: snapshot submit failed"),
                    }
                }
            }
            Err(e) => tracing::warn!(%e, "XFG presenter: no graphics list for snapshot"),
        }
    }
    if v_snap == 0 {
        if let Some(h) = st.held.take() {
            // The held frame cannot be paired with a dropped present: show it
            // forward-only next, or simply release it (rare snapshot failure).
            free_slot_state(&mut st, h.slot);
        }
        free_slot_state(&mut st, idx);
        drop(st);
        engine.cv.notify_all();
        return true;
    }

    // ---- generation / handoff -------------------------------------------
    let slot_inputs = inputs;
    let warp_gen = if warp_mode { warp_generator() } else { None };
    let own_gen = if !warp_mode { own_generator() } else { None };
    let interp_on = warp_mode && INTERP_MOD.load(Ordering::Relaxed);
    let mut n = n_planned;
    if n > 0 && (slot_inputs.is_none() || (warp_gen.is_none() && own_gen.is_none())) {
        n = 0;
    }
    if interp_on && n > 0 {
        // Target output rate (~55 pictures/s): 3 pictures per real interval at
        // 15-20 fps real -> n=2 (one forward, one backward in-between, warp
        // horizon a third of the interval), 4 at ~15 fps and below.
        n = interp_target_predictions(n, interval_ms);
    }
    let over_viewed: Vec<(ID3D12Resource, DXGI_FORMAT)> = over_res
        .iter()
        .zip(st.slots[idx].over.iter())
        .map(|(r, (_, viewed))| (r.clone(), *viewed))
        .collect();

    // Interpolation mod: hold this real frame and generate only its forward
    // half now (times up to half the interval, using this frame's own motion
    // vectors). Its backward half is generated from the next real frame when
    // that arrives, and then its batch is handed to the presenter. The batch's
    // real display waits for THIS (next) frame's snapshot fence: the same event
    // that lets the backward half run, so the cycle is anchored when C's
    // picture is actually ready, not when C's present call happened.
    if interp_on && n > 0 && warp_gen.is_some() {
        let warp_g = warp_gen.unwrap();
        // Camera pair for homography-guided interpolation: B's forward half
        // uses the last two real frames (A -> B, extrapolated forward); B's
        // backward half below uses the next pair (B -> C, extrapolated back
        // from C with a negative T). If either camera is unusable the shader
        // falls back to raw MVs.
        let ic_on = interp_cam_enabled();
        let ic_prev2 = if ic_on { camera_prev2 } else { None };
        let ic_a = if ic_on { camera_a } else { None };
        let ic_b = if ic_on { camera_b } else { None };
        let ic_dt = if ic_on { camera_dt_ms.map(|v| v as f32) } else { None };
        let ic_dt_prev = if ic_on { camera_dt_prev_ms.map(|v| v as f32) } else { None };
        // Ties at tau = 0.5 (n = 1, or the middle of n = 3) go to the backward
        // half from the newer real frame C: its motion vectors and camera pair
        // B->C describe the interval actually being interpolated, instead of
        // extrapolating the previous interval A->B forward from B.
        let split = n / 2;
        let inp = slot_inputs.as_ref().expect("inputs checked above");
        // Push the previous held frame B: its forward half was made at B's
        // present; its backward half is submitted first (right behind this
        // frame's snapshot copy) so it is ready for B's late prediction slots.
        if let Some(prev) = st.held.take() {
            let mut b_n = prev.n;
            let mut b_split = prev.split;
            let mut b_gen_first = prev.fwd_value;
            let mut b_gen_rest = 0u64;
            let held_generated = st.slots[prev.slot].generated.clone();
            let mut gs_b = st.slots[prev.slot].gen_states.clone();
            let prev_inputs = st.slots[prev.slot].inputs.take();
            let shapes_ok = prev.n > 0
                && held_generated.len() >= prev.n as usize
                && gs_b.len() >= prev.n as usize;
            if prev.dual {
                let mut dual_done = false;
                if prev.format != format {
                    // Format change without a drain (rare): never build views
                    // with the wrong format; show B real-only.
                    b_n = 0;
                    b_split = 0;
                    b_gen_first = 0;
                    b_gen_rest = 0;
                } else {
                // All predictions of B's batch are generated now that C is
                // here: both endpoints are warped to one shared interpolated
                // camera pose and blended by their per-side validity.
                if shapes_ok
                    && base_usable
                    && !reset
                    && !prev.reset
                    && ic_on
                    && prev.format == format
                {
                    if let Some(bi) = prev_inputs.as_ref() {
                        if let Some(v) = submit_gen_dual(
                            host,
                            engine,
                            warp_g,
                            &prev.kept,
                            bi,
                            &kept,
                            inp,
                            &held_generated,
                            &mut gs_b,
                            size,
                            format,
                            prev.n,
                            camera_prev2,
                            camera_a,
                            camera_b,
                            camera_dt_prev_ms,
                            camera_dt_ms,
                        ) {
                            st.slots[prev.slot].gen_states = gs_b.clone();
                            b_n = prev.n;
                            b_split = prev.n;
                            b_gen_first = v;
                            b_gen_rest = 0;
                            dual_done = true;
                            engine.dual_ok.fetch_add(1, Relaxed);
                        }
                    }
                }
                if !dual_done {
                    // Fallback single-source halves at C's present: forward
                    // from B with pair A->B (reset copies when B was a reset
                    // frame), backward from C with pair B->C.
                    let mut fwd_v = 0u64;
                    if shapes_ok && prev.split > 0 {
                        if let Some(bi) = prev_inputs.as_ref() {
                            if let Some(v) = submit_gen_part(
                                host,
                                engine,
                                Some(warp_g),
                                None,
                                &prev.kept,
                                None,
                                bi,
                                &held_generated,
                                &mut gs_b,
                                size,
                                format,
                                0,
                                prev.split,
                                prev.n,
                                1,
                                prev.reset,
                                1.0,
                                prev.fwd_prev2,
                                prev.fwd_prev,
                                prev.fwd_curr,
                                prev.fwd_dt,
                                prev.fwd_dt_prev,
                            ) {
                                fwd_v = v;
                            }
                        }
                    }
                    let mut back_v = 0u64;
                    // Only submit the backward half when the forward half the
                    // batch needs was made (or none is needed, split == 0);
                    // otherwise an unwaited generation fence could outlive the
                    // slot (batch would fall back to real-only with no fence).
                    let fwd_ok = prev.split == 0 || fwd_v != 0;
                    if fwd_ok && shapes_ok && prev.split < prev.n && base_usable && !reset {
                        if let Some(v) = submit_gen_part(
                            host,
                            engine,
                            Some(warp_g),
                            None,
                            &kept,
                            None,
                            inp,
                            &held_generated,
                            &mut gs_b,
                            size,
                            format,
                            prev.split,
                            prev.n,
                            prev.n,
                            2,
                            false,
                            1.0,
                            ic_prev2,
                            ic_a,
                            ic_b,
                            ic_dt,
                            ic_dt_prev,
                        ) {
                            back_v = v;
                        }
                    }
                    st.slots[prev.slot].gen_states = gs_b.clone();
                    let b_fwd_ok = prev.n > 0 && (prev.split == 0 || fwd_v != 0);
                    if !b_fwd_ok {
                        b_n = 0;
                        b_split = 0;
                        b_gen_first = 0;
                        b_gen_rest = 0;
                    } else if back_v == 0 {
                        b_n = prev.split;
                        b_split = prev.split;
                        b_gen_first = fwd_v;
                        b_gen_rest = 0;
                    } else {
                        b_n = prev.n;
                        b_split = prev.split;
                        b_gen_first = fwd_v;
                        b_gen_rest = back_v;
                    }
                }
                if !dual_done {
                    engine.dual_fb.fetch_add(1, Relaxed);
                }
                }
            } else {
                // Forward half was made at B's present; submit only the
                // backward half from C now.
                let b_fwd_ok = prev.n > 0 && (prev.split == 0 || b_gen_first != 0);
                if b_fwd_ok && prev.split < prev.n && base_usable && !reset && shapes_ok {
                    if let Some(v) = submit_gen_part(
                        host,
                        engine,
                        Some(warp_g),
                        None,
                        &kept,
                        None,
                        inp,
                        &held_generated,
                        &mut gs_b,
                        size,
                        format,
                        prev.split,
                        prev.n,
                        prev.n,
                        2,
                        false,
                        1.0,
                        ic_prev2,
                        ic_a,
                        ic_b,
                        ic_dt,
                        ic_dt_prev,
                    ) {
                        st.slots[prev.slot].gen_states = gs_b.clone();
                        b_gen_rest = v;
                    }
                }
                if !b_fwd_ok {
                    b_n = 0;
                    b_split = 0;
                    b_gen_first = 0;
                } else if b_gen_rest == 0 {
                    // Cut / unusable next frame: keep only the forward half.
                    b_n = prev.split;
                }
            }
            // Keep the older frame's input copies alive until its slot is
            // freed after the display and generation fences.
            st.slots[prev.slot].inputs = prev_inputs;
            let b_generated: Vec<ID3D12Resource> = st.slots[prev.slot]
                .generated
                .iter()
                .take(b_n as usize)
                .cloned()
                .collect();
            push_batch(
                engine,
                &mut st,
                Batch {
                    slot: prev.slot,
                    real_value: v_snap,
                    gen_first: b_gen_first,
                    gen_rest: b_gen_rest,
                    split: b_split,
                    n: b_n,
                    kept: prev.kept,
                    over: prev.over,
                    generated: b_generated,
                    window: prev.window,
                    format: prev.format,
                    interval_ms,
                    present_at: prev.present_at,
                },
            );
        }
        // Forward half for this frame C, behind B's backward half on the queue
        // (C's own batch only plays at the next present). In dual mode nothing
        // is generated now: all of C's in-betweens are made at the next real
        // present from both C and the next frame.
        let dual_defer = interp_dual_enabled();
        let mut gs = st.slots[idx].gen_states.clone();
        let fwd = if dual_defer || split == 0 {
            Some(0u64)
        } else {
            submit_gen_part(
                host,
                engine,
                Some(warp_g),
                None,
                &kept,
                None,
                inp,
                &generated_all,
                &mut gs,
                size,
                format,
                0,
                split,
                n,
                1,
                reset,
                time_scale,
                ic_prev2,
                ic_a,
                ic_b,
                ic_dt,
                ic_dt_prev,
            )
        };
        if let Some(v_fwd) = fwd {
            st.slots[idx].gen_states = gs;
            {
                let slot = &mut st.slots[idx];
                slot.kept_state = kept_state;
                slot.over_state = over_state;
                slot.inputs = slot_inputs;
            }
            st.hist_prev_state = hist_prev_state;
            st.hist_last_state = hist_last_state;
            st.have_prev_inputs = base_usable;
            st.held = Some(HeldFrame {
                slot: idx,
                kept,
                over: over_viewed,
                window,
                format,
                present_at: now,
                n,
                split,
                fwd_value: v_fwd,
                reset,
                dual: dual_defer,
                fwd_prev2: ic_prev2,
                fwd_prev: ic_a,
                fwd_curr: ic_b,
                fwd_dt: ic_dt,
                fwd_dt_prev: ic_dt_prev,
            });
        } else {
            // Forward half failed: show C as a real-only frame (B above keeps
            // its own half if one was made).
            commit_not_held(&mut st, idx, kept_state, over_state, hist_prev_state, hist_last_state, base_usable, None);
            let batch = Batch {
                slot: idx,
                real_value: v_snap,
                gen_first: 0,
                gen_rest: 0,
                split: 0,
                n: 0,
                kept,
                over: over_viewed,
                generated: Vec::new(),
                window,
                format,
                interval_ms,
                present_at: now,
            };
            push_batch(engine, &mut st, batch);
        }
        drop(st);
        engine.cv.notify_all();
        lead_wait(engine);
        return true;
    }

    // Normal path (interp mod off, or nothing to interpolate on this frame):
    // flush a frame still held by the interp mod as a forward-only batch (its
    // forward predictions are at most half an interval from it), then generate
    // and hand this frame as before.
    if let Some(prev) = st.held.take() {
        push_held_forward_only(engine, &mut st, prev, interval_ms, v_snap);
    }
    let mut gen_first = 0u64;
    let mut gen_rest = 0u64;
    let mut split = 0u32;
    if n > 0 {
        let parts: [(u32, u32); 2] = if warp_gen.is_some() {
            [(0, 1.min(n)), (1.min(n), n)]
        } else {
            [(0, n), (0, 0)]
        };
        let inp = slot_inputs.as_ref().expect("inputs checked above");
        let mut gs = st.slots[idx].gen_states.clone();
        for &(k0, k1) in parts.iter() {
            if k1 <= k0 {
                continue;
            }
            let submitted = submit_gen_part(
                host,
                engine,
                warp_gen,
                own_gen,
                &kept,
                hist_prev.as_ref(),
                inp,
                &generated_all,
                &mut gs,
                size,
                format,
                k0,
                k1,
                n,
                0,
                reset,
                time_scale,
                camera_prev2,
                camera_a,
                camera_b,
                camera_dt_ms.map(|v| v as f32),
                camera_dt_prev_ms.map(|v| v as f32),
            );
            match (k0, submitted) {
                (0, Some(v)) => {
                    gen_first = v;
                    split = k1;
                    st.slots[idx].gen_states = gs.clone();
                }
                (0, None) => {
                    gen_first = 0;
                    gen_rest = 0;
                    split = 0;
                    n = 0;
                    break;
                }
                (_, Some(v)) => {
                    gen_rest = v;
                    st.slots[idx].gen_states = gs.clone();
                }
                (_, None) => {
                    n = split;
                    gen_rest = 0;
                    break;
                }
            }
        }
    }
    let keep_inputs = if n > 0 { slot_inputs } else { None };
    commit_not_held(
        &mut st,
        idx,
        kept_state,
        over_state,
        hist_prev_state,
        hist_last_state,
        base_usable,
        keep_inputs,
    );
    let batch = Batch {
        slot: idx,
        real_value: v_snap,
        gen_first,
        gen_rest,
        split,
        n,
        kept,
        over: over_viewed,
        generated: generated_all.iter().take(n as usize).cloned().collect(),
        window,
        format,
        interval_ms,
        present_at: now,
    };
    push_batch(engine, &mut st, batch);
    drop(st);
    engine.cv.notify_all();
    lead_wait(engine);
    true
}

fn commit_not_held(
    st: &mut XfgState,
    idx: usize,
    kept_state: D3D12_RESOURCE_STATES,
    over_state: D3D12_RESOURCE_STATES,
    hist_prev_state: D3D12_RESOURCE_STATES,
    hist_last_state: D3D12_RESOURCE_STATES,
    base_usable: bool,
    inputs: Option<crate::dlssfg::XfgInputs>,
) {
    let slot = &mut st.slots[idx];
    slot.kept_state = kept_state;
    slot.over_state = over_state;
    slot.inputs = inputs;
    st.hist_prev_state = hist_prev_state;
    st.hist_last_state = hist_last_state;
    st.have_prev_inputs = base_usable;
}

/// Hands a frame held by the interpolation mod to the presenter as a
/// forward-only batch (its forward half was generated at its own present).
fn push_held_forward_only(engine: &Engine, st: &mut XfgState, prev: HeldFrame, interval_ms: f64, gate_value: u64) {
    let fwd_ok = prev.fwd_value != 0 && prev.n > 0 && prev.split > 0;
    let b_n = if fwd_ok { prev.split } else { 0 };
    let b_first = if fwd_ok { prev.fwd_value } else { 0 };
    let b_split = if fwd_ok { prev.split } else { 0 };
    let b_generated: Vec<ID3D12Resource> = st.slots[prev.slot]
        .generated
        .iter()
        .take(b_n as usize)
        .cloned()
        .collect();
    push_batch(
        engine,
        st,
        Batch {
            slot: prev.slot,
            real_value: gate_value,
            gen_first: b_first,
            gen_rest: 0,
            split: b_split,
            n: b_n,
            kept: prev.kept,
            over: prev.over,
            generated: b_generated,
            window: prev.window,
            format: prev.format,
            interval_ms,
            present_at: prev.present_at,
        },
    );
}


/// How many milliseconds before the predicted real completion the title thread is
/// let go from its present (`LARP_XFG_LEAD_MS`, default 20; 0 turns it off).
fn lead_ms() -> f64 {
    static LEAD: OnceLock<f64> = OnceLock::new();
    *LEAD.get_or_init(|| {
        std::env::var("LARP_XFG_LEAD_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(20.0)
            .clamp(0.0, 60.0)
    })
}

/// Holds the title thread at the end of its present so the next frame's input
/// sampling and simulation happen just before the card is free, instead of a
/// whole frame early (the picture reflecting that input then shows ~one frame
/// sooner). The layer's own wait for the card picks up what is left, so the
/// card keeps rendering back-to-back.
fn lead_wait(engine: &Engine) {
    let lead = lead_ms();
    if lead <= 0.0 {
        return;
    }
    let (last, gap) = {
        let st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.gpu_done, st.gpu_gap_ms)
    };
    let (Some(last), true) = (last, gap > 0.0) else { return };
    let predicted = last + Duration::from_secs_f64((gap / 1000.0).clamp(0.004, 0.25));
    let Some(target) = predicted.checked_sub(Duration::from_secs_f64(lead / 1000.0)) else { return };
    let started = Instant::now();
    if target <= started {
        return;
    }
    let target = target.min(started + Duration::from_millis(200));
    loop {
        if engine.paused.load(Relaxed) {
            break;
        }
        let t = Instant::now();
        if t >= target {
            break;
        }
        let rem = target - t;
        if rem > Duration::from_micros(1500) {
            std::thread::sleep((rem - Duration::from_micros(900)).min(Duration::from_millis(2)));
        } else {
            std::hint::spin_loop();
        }
    }
    engine.lead_sleep_us.fetch_add(started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64, Relaxed);
    engine.lead_sleeps.fetch_add(1, Relaxed);
}

struct Active {
    batch: Batch,
    real_sent: bool,
    real_wait: u64,
    real_submit: Option<Instant>,
    real_ready: Option<Instant>,
    gen_lat_recorded: bool,
    step: Duration,
    deadlines: Vec<Instant>,
    horizon: Instant,
    next_pred: u32,
    last_dv: u64,
    dump_burst: Option<u64>,
    dump_decided: bool,
}

impl Active {
    fn new(batch: Batch) -> Active {
        Active {
            batch,
            real_sent: false,
            real_wait: 0,
            real_submit: None,
            real_ready: None,
            gen_lat_recorded: false,
            step: Duration::ZERO,
            deadlines: Vec::new(),
            horizon: Instant::now(),
            next_pred: 0,
            last_dv: 0,
            dump_burst: None,
            dump_decided: false,
        }
    }
}

struct Sleeper {
    timer: Option<HANDLE>,
}

impl Sleeper {
    fn new() -> Sleeper {
        // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x2, TIMER_ALL_ACCESS = 0x1F0003
        let timer = unsafe { CreateWaitableTimerExW(None, PCWSTR::null(), 0x2, 0x1F0003) }.ok();
        if timer.is_none() {
            tracing::debug!("XFG presenter: high-resolution timer unavailable");
        }
        Sleeper { timer }
    }

    fn sleep(&self, dur: Duration) {
        if dur.is_zero() {
            return;
        }
        if let Some(t) = self.timer {
            let ns = dur.as_nanos().min(i64::MAX as u128 * 100);
            let ticks = -((ns / 100).max(1) as i64);
            // SAFETY: our timer handle.
            if unsafe { SetWaitableTimer(t, &ticks, 0, None, None, false) }.is_ok() {
                // SAFETY: our timer handle; wakes when due.
                unsafe { WaitForSingleObject(t, 60_000) };
                return;
            }
        }
        std::thread::sleep(dur.min(Duration::from_millis(1)));
    }
}

struct Meter {
    since: Instant,
    last: Option<Instant>,
    intervals: Vec<u32>,
    gen_lat: Vec<u32>,
    pace_err: Vec<u32>,
    ages: Vec<u32>,
    generated: u64,
    real: u64,
    skipped: u64,
    skipped_late: u64,
    skipped_not_ready: u64,
    preempted: u64,
    ticks: u64,
}

impl Meter {
    fn new() -> Meter {
        Meter {
            since: Instant::now(),
            last: None,
            intervals: Vec::new(),
            gen_lat: Vec::new(),
            pace_err: Vec::new(),
            ages: Vec::new(),
            generated: 0,
            real: 0,
            skipped: 0,
            skipped_late: 0,
            skipped_not_ready: 0,
            preempted: 0,
            ticks: 0,
        }
    }

    fn break_gap(&mut self) {
        self.last = None;
    }

    fn shown(&mut self, generated: bool, now: Instant) {
        if let Some(before) = self.last.replace(now) {
            let us = now.saturating_duration_since(before).as_micros().min(u128::from(u32::MAX)) as u32;
            self.intervals.push(us);
        }
        if generated {
            self.generated += 1;
        } else {
            self.real += 1;
        }
    }

    fn skip(&mut self, n: u32, late: bool) {
        self.skipped += u64::from(n);
        if late {
            self.skipped_late += u64::from(n);
        } else {
            self.skipped_not_ready += u64::from(n);
        }
    }

    fn preempt(&mut self, n: u32) {
        self.preempted += u64::from(n);
    }

    fn gen_lat(&mut self, us: u32) {
        self.gen_lat.push(us);
    }

    fn pace_err(&mut self, ms: f64) {
        self.pace_err.push((ms * 1000.0).clamp(0.0, f64::from(u32::MAX)) as u32);
    }

    /// Title present call -> real picture's display copy done on the card.
    fn age(&mut self, us: u32) {
        self.ages.push(us);
    }

    fn tick(&mut self, now: Instant, engine: &Engine) {
        self.ticks += 1;
        if now.duration_since(self.since) < Duration::from_secs(5) {
            return;
        }
        let total = self.generated + self.real;
        let waits = engine.slot_waits.swap(0, Relaxed);
        let wait_us = engine.slot_wait_us.swap(0, Relaxed);
        let drops = engine.slot_drops.swap(0, Relaxed);
        let peak = engine.slot_peak.swap(0, Relaxed);
        let sleeps = engine.lead_sleeps.swap(0, Relaxed);
        let sleep_us = engine.lead_sleep_us.swap(0, Relaxed);
        let dual_ok = engine.dual_ok.swap(0, Relaxed);
        let dual_fb = engine.dual_fb.swap(0, Relaxed);
        if total > 0 {
            let mut all = std::mem::take(&mut self.intervals);
            let mut lows = std::mem::take(&mut self.gen_lat);
            let mut perr = std::mem::take(&mut self.pace_err);
            let mut ages = std::mem::take(&mut self.ages);
            all.sort_unstable();
            lows.sort_unstable();
            perr.sort_unstable();
            ages.sort_unstable();
            let pct = |v: &[u32], p: f64| -> f64 {
                if v.is_empty() {
                    0.0
                } else {
                    f64::from(v[((v.len() - 1) as f64 * p).round() as usize]) / 1e3
                }
            };
            let med = |v: &[u32]| if v.is_empty() { 0.0 } else { f64::from(v[v.len() / 2]) / 1e3 };
            tracing::info!(
                "XFG shown: {:.1} pics/s ({} gen, {} real, {} skip, {} preempt); interval med {:.1} p95 {:.1} p99 {:.1} max {:.1} ms; gen-ready med {:.1} p95 {:.1} ms; pace-err med {:.1} p95 {:.1} ms; real age med {:.1} p95 {:.1} ms; title sleep {} ({:.1} ms); slot waits {} ({:.1} ms), drops {} (peak {}/{}); skip late {}/not-ready {}; dual {}/{} ok/fallback",
                total as f64 / now.duration_since(self.since).as_secs_f64(),
                self.generated,
                self.real,
                self.skipped,
                self.preempted,
                pct(&all, 0.5),
                pct(&all, 0.95),
                pct(&all, 0.99),
                pct(&all, 1.0),
                med(&lows),
                pct(&lows, 0.95),
                med(&perr),
                pct(&perr, 0.95),
                med(&ages),
                pct(&ages, 0.95),
                sleeps,
                sleep_us as f64 / 1e3,
                waits,
                wait_us as f64 / 1e3,
                drops,
                peak,
                SLOTS,
                self.skipped_late,
                self.skipped_not_ready,
                dual_ok,
                dual_fb
            );
        }
        self.since = now;
        self.intervals.clear();
        self.gen_lat.clear();
        self.pace_err.clear();
        self.ages.clear();
        self.generated = 0;
        self.real = 0;
        self.skipped = 0;
        self.skipped_late = 0;
        self.skipped_not_ready = 0;
        self.preempted = 0;
    }
}

fn wait_display(engine: &Engine, event: Option<HANDLE>, value: u64) -> bool {
    if value == 0 {
        return true;
    }
    loop {
        // SAFETY: our fence.
        if unsafe { engine.display_fence.GetCompletedValue() } >= value {
            return true;
        }
        if engine.paused.load(Relaxed) {
            return false;
        }
        if let Some(ev) = event {
            // SAFETY: valid event, short timeout, then re-check.
            unsafe { WaitForSingleObject(ev, 2) };
        } else {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn display_copy(
    host: &Host,
    engine: &Engine,
    swap: &IDXGISwapChain3,
    ring: &mut DisplayRing,
    wait_value: u64,
    src: &ID3D12Resource,
    over: &[(ID3D12Resource, DXGI_FORMAT)],
    window: [u32; 2],
    format: DXGI_FORMAT,
    kind: u8,
    dump_burst: Option<u64>,
) -> Option<u64> {
    let di = ring.begin(host, &engine.display_fence)?;
    let list = ring.lists[di].list.clone();
    let mut held = Vec::new();
    let mut dump_buf = None;
    // SAFETY: open list of ours; live resources; back buffer only touched on
    // the display queue.
    unsafe {
        let index = swap.GetCurrentBackBufferIndex();
        let back = swap.GetBuffer::<ID3D12Resource>(index).ok()?;
        let mut state = D3D12_RESOURCE_STATE_PRESENT;
        let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
            if *state != next {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            }
        };
        to(&mut state, COPY_DEST);
        list.CopyResource(&back, src);
        if dump_burst.is_some() && dump_dir().is_some() {
            dump_buf = crate::capture::read_back(&host.device, &list, src);
        }
        if !over.is_empty() {
            to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
            for (tex, viewed) in over {
                if !crate::planes::record(host, &list, &back, window, format, tex, *viewed, true) {
                    static OVER_FAILED: AtomicBool = AtomicBool::new(false);
                    if !OVER_FAILED.swap(true, Relaxed) {
                        tracing::warn!("XFG presenter: over plane draw failed");
                    }
                }
            }
        }
        if crate::overlay::shown() {
            to(&mut state, COPY_DEST);
            if let Some(bufs) = crate::overlay::record(host, &list, &back, format, window[0], window[1]) {
                held.extend(bufs);
            }
        }
        to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
        if let Err(e) = list.Close() {
            tracing::warn!(error = %e, "XFG presenter: display list close failed");
            return None;
        }
    }
    ring.lists[di].held = held;
    if wait_value > 0 {
        // SAFETY: queue waits on our fence value.
        let _ = unsafe { host.display_queue().Wait(&engine.gfx_fence, wait_value) };
    }
    let cmd: ID3D12CommandList = list.cast().ok()?;
    // SAFETY: closed list of ours on the display queue.
    unsafe { crate::residency::execute(host.display_queue(), &[Some(cmd)]) };
    let dv = engine.display_sent.fetch_add(1, Relaxed) + 1;
    // SAFETY: queue signal behind the copy list.
    let _ = unsafe { host.display_queue().Signal(&engine.display_fence, dv) };
    let (sync, flags) = crate::host::present_params();
    // SAFETY: our swap chain.
    crate::host::presented(unsafe { swap.Present(sync, flags) });
    ring.lists[di].sent = dv;
    if let Some((buffer, footprint)) = dump_buf {
        loop {
            // SAFETY: our fence.
            if unsafe { engine.display_fence.GetCompletedValue() } >= dv {
                break;
            }
            std::thread::yield_now();
        }
        if let (Some(burst), Some(dir)) = (dump_burst, dump_dir()) {
            let f = footprint.Footprint;
            let mut data = std::ptr::null_mut();
            // SAFETY: the readback copy has completed; map one row range.
            unsafe {
                if buffer.Map(0, None, Some(&mut data)).is_ok() {
                    let len = f.RowPitch as usize * f.Height as usize;
                    let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
                    let bgra = matches!(f.Format, DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB);
                    let tag = match kind { 0 => "real", 1 => "p1", 2 => "p2", _ => "p3" };
                    let name = format!("xfg-{}-{tag}", burst % DUMP_RING);
                    crate::capture::save_in(dir, &name, f.Width, f.Height, f.RowPitch as usize, bgra, rows, false);
                    buffer.Unmap(0, None);
                }
            }
        }
    }
    Some(dv)
}

fn release(engine: &Engine, slot: usize) {
    let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
    free_slot_state(&mut st, slot);
    drop(st);
    engine.cv.notify_all();
}

fn finish_active(engine: &Engine, active: Active) {
    let last_dv = active.last_dv;
    let gen_wait = active.batch.last_gen();
    let mut spins = 0u32;
    loop {
        // SAFETY: our fences.
        let display_done = last_dv == 0 || unsafe { engine.display_fence.GetCompletedValue() } >= last_dv;
        let gen_done = gen_wait == 0 || unsafe { engine.gfx_fence.GetCompletedValue() } >= gen_wait;
        if display_done && gen_done {
            break;
        }
        if spins < 100 {
            std::thread::yield_now();
            spins += 1;
        } else {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
    release(engine, active.batch.slot);
}

fn pending_real_ready(engine: &Engine) -> bool {
    let v = engine.pending_front.load(std::sync::atomic::Ordering::Acquire);
    v > 0 && unsafe { engine.gfx_fence.GetCompletedValue() >= v }
}

fn presenter_loop(engine: &'static Engine) {
    crate::host::frame_thread();
    // SAFETY: plain priority hint on our presenter thread.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    let Some(host) = crate::host::host() else { return };
    prepare_generators();
    let swap = engine.swap_chain.clone();
    let event = unsafe { CreateEventW(None, false, false, None) }.ok();
    let sleeper = Sleeper::new();
    let mut lists = DisplayRing::new();
    let mut meter = Meter::new();
    let mut current: Option<Active> = None;
    let mut prev_ready: Option<Instant> = None;
    // Smoothed wall time of a real picture's display copy (submit -> done);
    // subtracted from the horizon so an early next real picture starts its
    // copy just in time to complete on the sixth grid slot.
    let mut real_copy_ms = 0.0f64;
    let mut next_dump: Option<Instant> = Some(Instant::now() + Duration::from_millis(1500));
    let alphas = {
        let st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
        st.predictor.alphas.clone()
    };
    tracing::info!(alphas = ?alphas, "XFG presenter: pacing predictor");

    loop {
        let now = Instant::now();
        meter.tick(now, engine);

        // Resize drain/pause.
        if engine.paused.load(Relaxed) {
            if let Some(act) = current.take() {
                finish_active(engine, act);
            }
            {
                let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(h) = st.held.take() {
                    free_slot_state(&mut st, h.slot);
                }
                while let Some(b) = st.pending.pop_front() {
                    free_slot_state(&mut st, b.slot);
                }
                engine.pending_front.store(0, std::sync::atomic::Ordering::Release);
                engine.cv.notify_all();
            }
            // Wait for all submitted GPU work (snapshots, generations, displays).
            loop {
                let gfx_sent = engine.gfx_sent.load(Relaxed);
                let display_sent = engine.display_sent.load(Relaxed);
                // SAFETY: our fences.
                let gfx_done = unsafe { engine.gfx_fence.GetCompletedValue() } >= gfx_sent;
                let disp_done = unsafe { engine.display_fence.GetCompletedValue() } >= display_sent;
                if gfx_done && disp_done {
                    break;
                }
                std::thread::yield_now();
            }
            engine.idle.store(true, std::sync::atomic::Ordering::Release);
            engine.cv.notify_all();
            {
                let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
                while engine.paused.load(Relaxed) {
                    let (g, _) = engine
                        .cv
                        .wait_timeout(st, Duration::from_millis(10))
                        .unwrap_or_else(|e| e.into_inner());
                    st = g;
                }
            }
            engine.idle.store(false, std::sync::atomic::Ordering::Release);
            meter.break_gap();
            {
                let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
                st.predictor.reset();
                st.gpu_done = None;
                st.gpu_gap_ms = 0.0;
                st.gpu_gaps = 0;
            }
            prev_ready = None;
            continue;
        }

        if current.is_none() {
            let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
            let popped = st.pending.pop_front();
            let front = st.pending.front().map(|b| b.real_value).unwrap_or(0);
            engine.pending_front.store(front, std::sync::atomic::Ordering::Release);
            if let Some(b) = popped {
                drop(st);
                current = Some(Active::new(b));
            } else {
                let (g, _) = engine
                    .cv
                    .wait_timeout(st, Duration::from_millis(5))
                    .unwrap_or_else(|e| e.into_inner());
                drop(g);
                continue;
            }
        }

        // Once every prediction of this batch has been shown, the batch owns
        // the grid until its horizon slot and the next real picture takes that
        // slot: a real frame arriving early is held to the horizon instead of
        // shortening the sixth interval, while one arriving late finds the
        // horizon already passed and is shown the moment it is ready.
        if current.as_ref().is_some_and(|a| a.batch.n > 0 && a.next_pred >= a.batch.n) {
            let horizon = current.as_ref().unwrap().horizon;
            let lead = Duration::from_secs_f64(real_copy_ms.clamp(0.0, 4.0) / 1000.0);
            let target = horizon.checked_sub(lead).unwrap_or(horizon);
            let now = Instant::now();
            if now < target {
                let rem = target - now;
                if rem > Duration::from_micros(1200) {
                    sleeper.sleep(rem - Duration::from_micros(1000));
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }
            let act = current.take().unwrap();
            finish_active(engine, act);
            continue;
        }

        // 1) Send the real picture's display copy first.
        {
            let act = current.as_mut().unwrap();
            if !act.real_sent {
                if !act.dump_decided && act.batch.n > 0 {
                    act.dump_decided = true;
                    if dump_dir().is_some() {
                        let now = Instant::now();
                        if next_dump.is_none_or(|t| now >= t) {
                            act.dump_burst = Some(DUMP_BURST.fetch_add(1, Relaxed));
                            next_dump = Some(now + Duration::from_secs(2));
                        }
                    }
                }
                let submit_at = Instant::now();
                match display_copy(
                    host,
                    engine,
                    &swap,
                    &mut lists,
                    act.batch.real_value,
                    &act.batch.kept,
                    &act.batch.over,
                    act.batch.window,
                    act.batch.format,
                    0,
                    act.dump_burst,
                ) {
                    Some(dv) => {
                        act.real_sent = true;
                        act.real_submit = Some(submit_at);
                        act.real_wait = dv;
                        act.last_dv = dv;
                        if let Some(ev) = event {
                            // SAFETY: live fence and auto-reset event.
                            let _ = unsafe { engine.display_fence.SetEventOnCompletion(dv, ev) };
                        }
                    }
                    None => {
                        tracing::warn!("XFG presenter: real display copy failed");
                        let act = current.take().unwrap();
                        finish_active(engine, act);
                        continue;
                    }
                }
            }
        }

        // 2) Wait for the real copy to finish on the display queue; arm slots.
        {
            let act = current.as_mut().unwrap();
            if act.real_ready.is_none() {
                if !wait_display(engine, event, act.real_wait) {
                    continue; // paused; drained at loop top
                }
                let now = Instant::now();
                let n = act.batch.n;
                let age_us = now
                    .saturating_duration_since(act.batch.present_at)
                    .as_micros()
                    .min(u128::from(u32::MAX)) as u32;
                meter.age(age_us);
                {
                    let mut st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.note_gpu_done(now);
                }
                if let Some(t0) = act.real_submit {
                    let ms = now.saturating_duration_since(t0).as_secs_f64() * 1000.0;
                    if (0.05..=20.0).contains(&ms) {
                        real_copy_ms = if real_copy_ms <= 0.0 { ms } else { real_copy_ms * 0.7 + ms * 0.3 };
                    }
                }
                act.real_ready = Some(now);
                meter.shown(false, now);
                crate::overlay::perf::input_frame_shown(act.batch.present_at, now);
                if n == 0 {
                    // No predictions on this frame: show the real frame only.
                    // Keep the pacing predictor (present() keeps feeding it).
                    prev_ready = None;
                    let act = current.take().unwrap();
                    finish_active(engine, act);
                    continue;
                }
                let interval_ms = act.batch.interval_ms.clamp(12.0, 200.0);
                if let Some(prev) = prev_ready {
                    let dt_ms = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
                    meter.pace_err((dt_ms - interval_ms).abs());
                }
                prev_ready = Some(now);
                let step = Duration::from_secs_f64(interval_ms / 1000.0 / f64::from(n + 1));
                act.step = step;
                act.horizon = now + Duration::from_secs_f64(interval_ms / 1000.0);
                act.deadlines = (1..=n).map(|k| now + step * k).collect();
            }
        }

        // Record generator completion latency once per batch.
        {
            let act = current.as_mut().unwrap();
            let gv = act.batch.last_gen();
            if !act.gen_lat_recorded && gv != 0 {
                // SAFETY: our fence.
                let done = unsafe { engine.gfx_fence.GetCompletedValue() } >= gv;
                if done {
                    act.gen_lat_recorded = true;
                    if let Some(ready) = act.real_ready {
                        let us = Instant::now().saturating_duration_since(ready).as_micros().min(u128::from(u32::MAX)) as u32;
                        meter.gen_lat(us);
                    }
                }
            }
        }

        // 3) Real-frame priority: if the next real frame's snapshot is already
        //    complete, show it in the next prediction slot and drop the rest.
        //    If a prediction slot is still ahead, wait for that slot first so a
        //    slightly early real frame does not collapse the cadence (a dropped
        //    last prediction used to leave a double-length gap).
        if pending_real_ready(engine) {
            let now = Instant::now();
            if let Some(act) = current.as_ref() {
                if act.next_pred < act.batch.n {
                    let due = act.deadlines[act.next_pred as usize];
                    if now < due {
                        let rem = due - now;
                        if rem > Duration::from_micros(1200) {
                            sleeper.sleep(rem - Duration::from_micros(1000));
                        } else {
                            std::hint::spin_loop();
                        }
                        continue;
                    }
                }
            }
            let act = current.take().unwrap();
            let rem = act.batch.n.saturating_sub(act.next_pred);
            if rem > 0 {
                meter.preempt(rem);
            }
            finish_active(engine, act);
            continue;
        }

        // 4) Prediction slot: wait until due, then show only if ready in time.
        let act = current.as_mut().unwrap();
        let now = Instant::now();
        let due = act.deadlines[act.next_pred as usize];
        if now < due {
            let rem = due - now;
            if rem > Duration::from_micros(1200) {
                // One timer wait to 1 ms before the deadline, then spin. Chunked
                // <=2 ms sleeps accumulated waitable-timer overshoot under load
                // and made the presenter miss the slot's grace window.
                sleeper.sleep(rem - Duration::from_micros(1000));
            } else {
                std::hint::spin_loop();
            }
            continue;
        }
        // Give a slightly-late generator fence a bounded grace window, but
        // never let one slot consume more than one slot of the timeline.
        let max_late = act.step.mul_f32(0.6).max(Duration::from_millis(4)).min(Duration::from_millis(12));
        let limit = due + max_late.min(act.step);
        let gen_value = act.batch.gen_for(act.next_pred);
        // SAFETY: our fence.
        let mut ready = gen_value != 0 && unsafe { engine.gfx_fence.GetCompletedValue() } >= gen_value;
        let mut paused = false;
        if !ready && gen_value != 0 && now <= limit {
            loop {
                if engine.paused.load(Relaxed) {
                    paused = true;
                    break;
                }
                let t = Instant::now();
                if t >= limit {
                    break;
                }
                let rem = limit - t;
                if rem > Duration::from_micros(900) {
                    sleeper.sleep((rem - Duration::from_micros(500)).min(Duration::from_millis(1)));
                } else {
                    std::hint::spin_loop();
                }
                // SAFETY: our fence.
                if unsafe { engine.gfx_fence.GetCompletedValue() } >= gen_value {
                    ready = true;
                    break;
                }
            }
        }
        if paused {
            continue;
        }
        if !ready && gen_value != 0 {
            // Close the race where the fence completed between the last poll
            // and the loop exit.
            // SAFETY: our fence.
            ready = unsafe { engine.gfx_fence.GetCompletedValue() } >= gen_value;
        }
        let now = Instant::now();
        if ready && pending_real_ready(engine) {
            // The next real frame is ready too: give it priority and let step 3
            // preempt immediately.
            continue;
        }
        // A wake overshoot beyond the grace window is still better spent
        // showing the ready prediction late (and re-spacing what remains into
        // the fixed horizon) than skipping it and leaving a double-length gap.
        let show_until = due + act.step + Duration::from_millis(1);
        if ready && now <= show_until {
            let idx = act.next_pred as usize;
            match display_copy(
                host,
                engine,
                &swap,
                &mut lists,
                gen_value,
                &act.batch.generated[idx],
                &act.batch.over,
                act.batch.window,
                act.batch.format,
                (idx + 1) as u8,
                act.dump_burst,
            ) {
                Some(dv) => {
                    act.last_dv = dv;
                    meter.shown(true, now);
                    let late = now.saturating_duration_since(due);
                    if late > Duration::from_millis(1) {
                        // Keep the horizon (the estimate of when the next real
                        // frame arrives) fixed and re-space what remains into
                        // it, as the skip branch does; shifting the horizon
                        // would delay/preempt real frames needlessly.
                        let rem_preds = act.batch.n.saturating_sub(act.next_pred + 1);
                        if rem_preds > 0 {
                            let rem = act.horizon.saturating_duration_since(now);
                            let spacing = rem / (rem_preds + 1);
                            for j in 0..rem_preds {
                                act.deadlines[idx + 1 + j as usize] = now + spacing * (j + 1);
                            }
                        }
                    }
                }
                None => {
                    tracing::warn!("XFG presenter: generated display copy failed");
                    meter.skip(1, false);
                }
            }
        } else {
            meter.skip(1, ready);
            let skipped = act.next_pred as usize;
            let rem_preds = act.batch.n.saturating_sub(act.next_pred + 1);
            if rem_preds > 0 {
                let rem = act.horizon.saturating_duration_since(now);
                let spacing = rem / (rem_preds + 1);
                for j in 0..rem_preds {
                    act.deadlines[skipped + 1 + j as usize] = now + spacing * (j + 1);
                }
            }
        }
        act.next_pred += 1;
        // The batch stays active until its horizon slot; the loop's horizon
        // block finishes it there.
    }
}

/// Drains the presenter before the swap chain's buffers are resized.
pub(crate) fn before_resize() {
    let Some(Some(engine)) = ENGINE.get().copied() else { return };
    engine.paused.store(true, Relaxed);
    {
        let _st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
        engine.cv.notify_all();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if engine.idle.load(std::sync::atomic::Ordering::Acquire) {
            break;
        }
        if Instant::now() >= deadline {
            tracing::warn!("XFG presenter: resize drain timed out");
            break;
        }
        let st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
        let (g, _) = engine
            .cv
            .wait_timeout(st, Duration::from_millis(10))
            .unwrap_or_else(|e| e.into_inner());
        drop(g);
    }
}

/// Resumes the presenter after the swap chain was resized.
pub(crate) fn after_resize() {
    if let Some(Some(engine)) = ENGINE.get().copied() {
        engine.paused.store(false, Relaxed);
        let _st = engine.state.lock().unwrap_or_else(|e| e.into_inner());
        engine.cv.notify_all();
    }
}
